// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/drivers/amdgpu/allocator.h"

#include <stddef.h>
#include <stdint.h>

#include "iree/base/threading/mutex.h"
#include "iree/hal/drivers/amdgpu/access_policy.h"
#include "iree/hal/drivers/amdgpu/buffer.h"
#include "iree/hal/drivers/amdgpu/logical_device.h"
#include "iree/hal/drivers/amdgpu/queue_affinity.h"
#include "iree/hal/drivers/amdgpu/system.h"
#include "iree/hal/drivers/amdgpu/util/topology.h"
#include "iree/hal/drivers/amdgpu/util/vmem.h"

//===----------------------------------------------------------------------===//
// iree_hal_amdgpu_allocator_t
//===----------------------------------------------------------------------===//

#if IREE_TRACING_FEATURES & IREE_TRACING_FEATURE_ALLOCATION_TRACKING
static const char* IREE_HAL_AMDGPU_ALLOCATOR_ID = "iree-hal-amdgpu-unpooled";
#endif  // IREE_TRACING_FEATURE_ALLOCATION_TRACKING

typedef struct iree_hal_amdgpu_allocator_memory_pool_t {
  // HSA memory pool used for allocations.
  hsa_amd_memory_pool_t memory_pool;

  // Allocation sizes submitted to HSA are rounded up to this granule.
  iree_device_size_t allocation_granule;

  // Virtual-memory handle sizes and offsets must be aligned to this granule.
  iree_device_size_t virtual_memory_granule;

  // Base-pointer alignment guaranteed by HSA allocations from |memory_pool|.
  iree_device_size_t allocation_alignment;

  // Maximum single HSA allocation size supported by |memory_pool|.
  iree_device_size_t max_allocation_size;
} iree_hal_amdgpu_allocator_memory_pool_t;

typedef struct iree_hal_amdgpu_allocator_memory_pools_t {
  // Coarse-grained GPU-local pools used for default device-local allocations.
  iree_hal_amdgpu_allocator_memory_pool_t
      device_coarse[IREE_HAL_AMDGPU_MAX_GPU_AGENT];

  // Fine-grained GPU-local pools used only for explicit host-visible requests.
  iree_hal_amdgpu_allocator_memory_pool_t
      device_fine[IREE_HAL_AMDGPU_MAX_GPU_AGENT];

  // Fine-grained host-local pools nearest to each GPU.
  iree_hal_amdgpu_allocator_memory_pool_t
      host_fine[IREE_HAL_AMDGPU_MAX_GPU_AGENT];
} iree_hal_amdgpu_allocator_memory_pools_t;

typedef struct iree_hal_amdgpu_allocator_virtual_memory_mapping_t {
  // Next mapping in the allocator-owned registry.
  struct iree_hal_amdgpu_allocator_virtual_memory_mapping_t* next;

  // Virtual address reservation containing this mapped range.
  iree_hal_buffer_t* virtual_buffer;

  // Physical allocation bound into |virtual_buffer|.
  iree_hal_physical_memory_t* physical_memory;

  // Byte offset in |virtual_buffer| where the mapping begins.
  iree_device_size_t virtual_offset;

  // Byte offset in |physical_memory| where the mapping begins.
  iree_device_size_t physical_offset;

  // Byte length of the mapped range.
  iree_device_size_t size;
} iree_hal_amdgpu_allocator_virtual_memory_mapping_t;

typedef struct iree_hal_amdgpu_allocator_t {
  // HAL resource header for allocator lifetime management.
  iree_hal_resource_t resource;

  // Host allocator used for allocator-owned bookkeeping.
  iree_allocator_t host_allocator;

  // Unowned logical device. Must outlive the allocator.
  iree_hal_amdgpu_logical_device_t* logical_device;

  // Unowned libhsa handle. Must be retained by the owner.
  const iree_hal_amdgpu_libhsa_t* libhsa;

  // Unowned topology used to resolve queue affinity to a physical device.
  const iree_hal_amdgpu_topology_t* topology;

  // Cached HSA memory pool properties used for placement and heap queries.
  iree_hal_amdgpu_allocator_memory_pools_t memory_pools;

  // Protects |virtual_memory_mappings| and physical-memory mapped sizes.
  iree_slim_mutex_t virtual_memory_mutex;

  // Registry of currently mapped HSA virtual-memory ranges.
  iree_hal_amdgpu_allocator_virtual_memory_mapping_t* virtual_memory_mappings;

  IREE_STATISTICS(
      // Aggregate allocation statistics reported through the HAL allocator API.
      iree_hal_allocator_statistics_t statistics;)
} iree_hal_amdgpu_allocator_t;

struct iree_hal_physical_memory_t {
  // Host allocator used to free this wrapper.
  iree_allocator_t host_allocator;

  // Allocator that owns registry synchronization for this handle.
  iree_hal_amdgpu_allocator_t* owner_allocator;

  // HSA virtual-memory allocation handle.
  hsa_amd_vmem_alloc_handle_t memory_handle;

  // Allocated physical memory byte length.
  iree_device_size_t allocation_size;

  // Total mapped byte count protected by the parent allocator registry mutex.
  iree_device_size_t mapped_size;

  // Granule required for mapping this HSA virtual-memory handle.
  iree_device_size_t virtual_memory_granule;

  // HAL memory type exposed by buffers backed by this physical allocation.
  iree_hal_memory_type_t memory_type;
};

typedef struct iree_hal_amdgpu_virtual_buffer_release_data_t {
  // Allocator that created the reservation.
  iree_hal_amdgpu_allocator_t* owner_allocator;

  // Unowned libhsa handle used to release the virtual address range.
  const iree_hal_amdgpu_libhsa_t* libhsa;

  // Base pointer returned by hsa_amd_vmem_address_reserve_align.
  void* base_ptr;

  // Byte length of the virtual address reservation.
  iree_device_size_t reservation_size;

  // Granule used to reserve and validate the virtual address range.
  iree_device_size_t virtual_memory_granule;

  // Host allocator used to release this thunk after buffer destruction.
  iree_allocator_t host_allocator;
} iree_hal_amdgpu_virtual_buffer_release_data_t;

typedef struct iree_hal_amdgpu_allocator_placement_t {
  // HSA memory pool selected for the allocation.
  const iree_hal_amdgpu_allocator_memory_pool_t* memory_pool;

  // Physical device ordinal owning |memory_pool|.
  uint32_t physical_device_ordinal;

  // Resolved HAL memory type exposed by the created buffer.
  iree_hal_memory_type_t memory_type;
} iree_hal_amdgpu_allocator_placement_t;

typedef struct iree_hal_amdgpu_imported_host_release_data_t {
  // Unowned libhsa handle used to unlock the imported host allocation.
  const iree_hal_amdgpu_libhsa_t* libhsa;

  // Unowned logical device used to record the paired unimport event.
  iree_hal_device_t* profile_device;

  // Original host allocation pointer passed to hsa_amd_memory_lock.
  void* host_ptr;

  // Length of the imported host allocation in bytes.
  iree_device_size_t length;

  // HAL memory type bits used to expose the imported buffer.
  iree_hal_memory_type_t memory_type;

  // HAL buffer usage bits used to expose the imported buffer.
  iree_hal_buffer_usage_t buffer_usage;

  // Profiling session id owning |profile_allocation_id|.
  uint64_t profile_session_id;

  // Session-local allocation id for the import/unimport lifecycle.
  uint64_t profile_allocation_id;

  // Session-local physical device ordinal attributed to this import.
  uint32_t profile_physical_device_ordinal;

  // Host allocator used to release this thunk after buffer destruction.
  iree_allocator_t host_allocator;

  // Optional caller callback invoked after HSA has unlocked the host memory.
  iree_hal_buffer_release_callback_t caller_release_callback;
} iree_hal_amdgpu_imported_host_release_data_t;

typedef struct iree_hal_amdgpu_imported_device_release_data_t {
  // Unowned logical device used to record the paired unimport event.
  iree_hal_device_t* profile_device;

  // External HSA device allocation pointer wrapped by the HAL buffer.
  void* device_ptr;

  // Length of the imported device allocation range in bytes.
  iree_device_size_t length;

  // HAL memory type bits used to expose the imported buffer.
  iree_hal_memory_type_t memory_type;

  // HAL buffer usage bits used to expose the imported buffer.
  iree_hal_buffer_usage_t buffer_usage;

  // Profiling session id owning |profile_allocation_id|.
  uint64_t profile_session_id;

  // Session-local allocation id for the import/unimport lifecycle.
  uint64_t profile_allocation_id;

  // Session-local physical device ordinal attributed to this import.
  uint32_t profile_physical_device_ordinal;

  // Host allocator used to release this thunk after buffer destruction.
  iree_allocator_t host_allocator;

  // Optional caller callback invoked when the HAL is done with the pointer.
  iree_hal_buffer_release_callback_t caller_release_callback;
} iree_hal_amdgpu_imported_device_release_data_t;

typedef struct iree_hal_amdgpu_pointer_range_t {
  // Base address at which GPU agents access the ROCr allocation.
  void* agent_base;

  // Size of the ROCr allocation in bytes.
  iree_device_size_t allocation_size;

  // HAL memory type implied by the HSA allocation owner and global flags.
  iree_hal_memory_type_t memory_type;

  // Physical GPU ordinal that owns the allocation.
  uint32_t physical_device_ordinal;
} iree_hal_amdgpu_pointer_range_t;

static const iree_hal_allocator_vtable_t iree_hal_amdgpu_allocator_vtable;

static iree_hal_amdgpu_allocator_t* iree_hal_amdgpu_allocator_cast(
    iree_hal_allocator_t* base_value) {
  IREE_HAL_ASSERT_TYPE(base_value, &iree_hal_amdgpu_allocator_vtable);
  return (iree_hal_amdgpu_allocator_t*)base_value;
}

static iree_status_t iree_hal_amdgpu_allocator_query_pool_properties(
    const iree_hal_amdgpu_libhsa_t* libhsa, hsa_amd_memory_pool_t memory_pool,
    iree_hal_amdgpu_allocator_memory_pool_t* out_pool) {
  memset(out_pool, 0, sizeof(*out_pool));

  bool allocation_allowed = false;
  IREE_RETURN_IF_ERROR(iree_hsa_amd_memory_pool_get_info(
      IREE_LIBHSA(libhsa), memory_pool,
      HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &allocation_allowed));
  if (!allocation_allowed) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "AMDGPU allocator memory pool does not support runtime allocations");
  }

  size_t allocation_granule = 0;
  IREE_RETURN_IF_ERROR(iree_hsa_amd_memory_pool_get_info(
      IREE_LIBHSA(libhsa), memory_pool,
      HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_GRANULE, &allocation_granule));
  if (allocation_granule == 0 ||
      !iree_device_size_is_power_of_two(allocation_granule)) {
    return iree_make_status(
        IREE_STATUS_INTERNAL,
        "invalid HSA runtime allocation granule for an AMDGPU memory pool: "
        "%" PRIhsz,
        (iree_host_size_t)allocation_granule);
  }

  size_t virtual_memory_granule = 0;
  IREE_RETURN_IF_ERROR(iree_hsa_amd_memory_pool_get_info(
      IREE_LIBHSA(libhsa), memory_pool,
      HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_REC_GRANULE,
      &virtual_memory_granule));
  if (virtual_memory_granule == 0 ||
      !iree_device_size_is_power_of_two(virtual_memory_granule)) {
    return iree_make_status(
        IREE_STATUS_INTERNAL,
        "invalid HSA virtual memory granule for an AMDGPU memory pool: "
        "%" PRIhsz,
        (iree_host_size_t)virtual_memory_granule);
  }

  size_t allocation_alignment = 0;
  IREE_RETURN_IF_ERROR(iree_hsa_amd_memory_pool_get_info(
      IREE_LIBHSA(libhsa), memory_pool,
      HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALIGNMENT, &allocation_alignment));
  if (allocation_alignment == 0 ||
      !iree_device_size_is_power_of_two(allocation_alignment)) {
    return iree_make_status(
        IREE_STATUS_INTERNAL,
        "invalid HSA runtime allocation alignment for an AMDGPU memory pool: "
        "%" PRIhsz,
        (iree_host_size_t)allocation_alignment);
  }

  size_t max_allocation_size = 0;
  IREE_RETURN_IF_ERROR(iree_hsa_amd_memory_pool_get_info(
      IREE_LIBHSA(libhsa), memory_pool, HSA_AMD_MEMORY_POOL_INFO_ALLOC_MAX_SIZE,
      &max_allocation_size));
  if (max_allocation_size == 0) {
    return iree_make_status(
        IREE_STATUS_INTERNAL,
        "invalid HSA max allocation size for an AMDGPU memory pool");
  }

  out_pool->memory_pool = memory_pool;
  out_pool->allocation_granule = (iree_device_size_t)allocation_granule;
  out_pool->virtual_memory_granule = (iree_device_size_t)virtual_memory_granule;
  out_pool->allocation_alignment = (iree_device_size_t)allocation_alignment;
  out_pool->max_allocation_size = (iree_device_size_t)max_allocation_size;
  return iree_ok_status();
}

static iree_hal_amdgpu_queue_affinity_domain_t
iree_hal_amdgpu_allocator_queue_affinity_domain(
    const iree_hal_amdgpu_allocator_t* allocator) {
  return (iree_hal_amdgpu_queue_affinity_domain_t){
      .supported_affinity = allocator->logical_device->queue_affinity_mask,
      .physical_device_count = allocator->topology->gpu_agent_count,
      .queue_count_per_physical_device =
          allocator->topology->gpu_agent_queue_count,
  };
}

static bool iree_hal_amdgpu_allocator_select_device_ordinal(
    const iree_hal_amdgpu_allocator_t* allocator,
    iree_hal_queue_affinity_t queue_affinity,
    iree_hal_queue_affinity_t* out_queue_affinity,
    iree_host_size_t* out_device_ordinal) {
  const iree_hal_amdgpu_queue_affinity_domain_t domain =
      iree_hal_amdgpu_allocator_queue_affinity_domain(allocator);
  iree_hal_amdgpu_queue_affinity_resolved_t resolved;
  if (!iree_hal_amdgpu_queue_affinity_try_resolve(domain, queue_affinity,
                                                  &resolved)) {
    return false;
  }
  if (out_queue_affinity) {
    *out_queue_affinity = resolved.queue_affinity;
  }
  *out_device_ordinal = resolved.physical_device_ordinal;
  return true;
}

static iree_status_t iree_hal_amdgpu_allocator_resolve_access_agents(
    const iree_hal_amdgpu_allocator_t* allocator,
    iree_hal_queue_affinity_t queue_affinity,
    iree_hal_amdgpu_access_agent_list_t* out_agent_list) {
  return iree_hal_amdgpu_access_agent_list_resolve(
      allocator->topology,
      iree_hal_amdgpu_allocator_queue_affinity_domain(allocator),
      queue_affinity, out_agent_list);
}

static bool iree_hal_amdgpu_allocator_ranges_overlap(
    iree_device_size_t lhs_offset, iree_device_size_t lhs_size,
    iree_device_size_t rhs_offset, iree_device_size_t rhs_size) {
  const iree_device_size_t lhs_end = lhs_offset + lhs_size;
  const iree_device_size_t rhs_end = rhs_offset + rhs_size;
  return lhs_offset < rhs_end && rhs_offset < lhs_end;
}

static iree_status_t iree_hal_amdgpu_allocator_allocate_virtual_memory_mapping(
    iree_hal_amdgpu_allocator_t* allocator,
    iree_hal_buffer_t* IREE_RESTRICT virtual_buffer,
    iree_device_size_t virtual_offset,
    iree_hal_physical_memory_t* IREE_RESTRICT physical_memory,
    iree_device_size_t physical_offset, iree_device_size_t size,
    iree_hal_amdgpu_allocator_virtual_memory_mapping_t** out_mapping) {
  *out_mapping = NULL;
  iree_hal_amdgpu_allocator_virtual_memory_mapping_t* mapping = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      allocator->host_allocator, sizeof(*mapping), (void**)&mapping));
  mapping->next = NULL;
  mapping->virtual_buffer = virtual_buffer;
  mapping->physical_memory = physical_memory;
  mapping->virtual_offset = virtual_offset;
  mapping->physical_offset = physical_offset;
  mapping->size = size;
  *out_mapping = mapping;
  return iree_ok_status();
}

static bool iree_hal_amdgpu_allocator_has_virtual_memory_mappings_locked(
    iree_hal_amdgpu_allocator_t* allocator, iree_hal_buffer_t* virtual_buffer) {
  for (iree_hal_amdgpu_allocator_virtual_memory_mapping_t* mapping =
           allocator->virtual_memory_mappings;
       mapping; mapping = mapping->next) {
    if (mapping->virtual_buffer == virtual_buffer) {
      return true;
    }
  }
  return false;
}

static iree_status_t
iree_hal_amdgpu_allocator_validate_virtual_memory_range_unmapped_locked(
    iree_hal_amdgpu_allocator_t* allocator, iree_hal_buffer_t* virtual_buffer,
    iree_device_size_t virtual_offset, iree_device_size_t size) {
  for (iree_hal_amdgpu_allocator_virtual_memory_mapping_t* mapping =
           allocator->virtual_memory_mappings;
       mapping; mapping = mapping->next) {
    if (mapping->virtual_buffer != virtual_buffer) {
      continue;
    }
    if (iree_hal_amdgpu_allocator_ranges_overlap(
            virtual_offset, size, mapping->virtual_offset, mapping->size)) {
      return iree_make_status(
          IREE_STATUS_FAILED_PRECONDITION,
          "AMDGPU virtual memory range [%" PRIu64 ", %" PRIu64
          ") overlaps existing mapping [%" PRIu64 ", %" PRIu64 ")",
          (uint64_t)virtual_offset, (uint64_t)(virtual_offset + size),
          (uint64_t)mapping->virtual_offset,
          (uint64_t)(mapping->virtual_offset + mapping->size));
    }
  }
  return iree_ok_status();
}

static iree_status_t
iree_hal_amdgpu_allocator_validate_virtual_memory_range_mapped_locked(
    iree_hal_amdgpu_allocator_t* allocator, iree_hal_buffer_t* virtual_buffer,
    iree_device_size_t virtual_offset, iree_device_size_t size) {
  const iree_device_size_t range_end = virtual_offset + size;
  iree_device_size_t cursor = virtual_offset;
  while (cursor < range_end) {
    const iree_hal_amdgpu_allocator_virtual_memory_mapping_t* covering_mapping =
        NULL;
    for (iree_hal_amdgpu_allocator_virtual_memory_mapping_t* mapping =
             allocator->virtual_memory_mappings;
         mapping; mapping = mapping->next) {
      const iree_device_size_t mapping_end =
          mapping->virtual_offset + mapping->size;
      if (mapping->virtual_buffer == virtual_buffer &&
          mapping->virtual_offset <= cursor && mapping_end > cursor) {
        covering_mapping = mapping;
        break;
      }
    }
    if (!covering_mapping) {
      return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "AMDGPU virtual memory range [%" PRIu64
                              ", %" PRIu64 ") is not fully mapped",
                              (uint64_t)virtual_offset, (uint64_t)range_end);
    }
    const iree_device_size_t mapping_end =
        covering_mapping->virtual_offset + covering_mapping->size;
    cursor = mapping_end < range_end ? mapping_end : range_end;
  }
  return iree_ok_status();
}

static void iree_hal_amdgpu_allocator_insert_virtual_memory_mapping_locked(
    iree_hal_amdgpu_allocator_t* allocator,
    iree_hal_amdgpu_allocator_virtual_memory_mapping_t* mapping) {
  IREE_ASSERT(mapping->physical_memory->mapped_size <=
              IREE_DEVICE_SIZE_MAX - mapping->size);
  mapping->next = allocator->virtual_memory_mappings;
  allocator->virtual_memory_mappings = mapping;
  mapping->physical_memory->mapped_size += mapping->size;
}

static void iree_hal_amdgpu_allocator_remove_virtual_memory_mapping_locked(
    iree_hal_amdgpu_allocator_t* allocator,
    iree_hal_amdgpu_allocator_virtual_memory_mapping_t** mapping_ptr,
    iree_device_size_t remove_begin, iree_device_size_t remove_end,
    iree_hal_amdgpu_allocator_virtual_memory_mapping_t* split_tail_mapping,
    bool* split_tail_mapping_used) {
  iree_hal_amdgpu_allocator_virtual_memory_mapping_t* mapping = *mapping_ptr;
  const iree_device_size_t mapping_begin = mapping->virtual_offset;
  const iree_device_size_t mapping_end =
      mapping->virtual_offset + mapping->size;
  const iree_device_size_t overlap_begin =
      remove_begin > mapping_begin ? remove_begin : mapping_begin;
  const iree_device_size_t overlap_end =
      remove_end < mapping_end ? remove_end : mapping_end;
  const iree_device_size_t overlap_size = overlap_end - overlap_begin;

  IREE_ASSERT(mapping->physical_memory->mapped_size >= overlap_size);
  mapping->physical_memory->mapped_size -= overlap_size;
  if (overlap_begin == mapping_begin && overlap_end == mapping_end) {
    *mapping_ptr = mapping->next;
    iree_allocator_free(allocator->host_allocator, mapping);
  } else if (overlap_begin == mapping_begin) {
    mapping->virtual_offset = overlap_end;
    mapping->physical_offset += overlap_size;
    mapping->size = mapping_end - overlap_end;
    *mapping_ptr = mapping;
  } else if (overlap_end == mapping_end) {
    mapping->size = overlap_begin - mapping_begin;
    *mapping_ptr = mapping;
  } else {
    IREE_ASSERT(split_tail_mapping != NULL);
    IREE_ASSERT(!*split_tail_mapping_used);
    split_tail_mapping->next = mapping->next;
    split_tail_mapping->virtual_buffer = mapping->virtual_buffer;
    split_tail_mapping->physical_memory = mapping->physical_memory;
    split_tail_mapping->virtual_offset = overlap_end;
    split_tail_mapping->physical_offset =
        mapping->physical_offset + (overlap_end - mapping_begin);
    split_tail_mapping->size = mapping_end - overlap_end;
    mapping->size = overlap_begin - mapping_begin;
    mapping->next = split_tail_mapping;
    *split_tail_mapping_used = true;
    *mapping_ptr = mapping;
  }
}

static void iree_hal_amdgpu_allocator_unmap_virtual_memory_range_locked(
    iree_hal_amdgpu_allocator_t* allocator, iree_hal_buffer_t* virtual_buffer,
    iree_device_size_t virtual_offset, iree_device_size_t size,
    iree_hal_amdgpu_allocator_virtual_memory_mapping_t* split_tail_mapping,
    bool* split_tail_mapping_used) {
  const iree_device_size_t range_end = virtual_offset + size;
  iree_hal_amdgpu_allocator_virtual_memory_mapping_t** mapping_ptr =
      &allocator->virtual_memory_mappings;
  while (*mapping_ptr) {
    iree_hal_amdgpu_allocator_virtual_memory_mapping_t* mapping = *mapping_ptr;
    if (mapping->virtual_buffer != virtual_buffer ||
        !iree_hal_amdgpu_allocator_ranges_overlap(
            virtual_offset, size, mapping->virtual_offset, mapping->size)) {
      mapping_ptr = &mapping->next;
      continue;
    }

    iree_hal_amdgpu_allocator_remove_virtual_memory_mapping_locked(
        allocator, mapping_ptr, virtual_offset, range_end, split_tail_mapping,
        split_tail_mapping_used);
    if (*mapping_ptr == mapping) {
      mapping_ptr = &mapping->next;
    }
  }
}

static iree_status_t
iree_hal_amdgpu_allocator_protect_virtual_memory_range_locked(
    iree_hal_amdgpu_allocator_t* allocator,
    iree_hal_amdgpu_virtual_buffer_release_data_t* release_data,
    iree_hal_buffer_t* virtual_buffer, iree_device_size_t virtual_offset,
    iree_device_size_t size, const hsa_amd_memory_access_desc_t* access_descs,
    iree_host_size_t access_desc_count) {
  const iree_device_size_t range_end = virtual_offset + size;
  iree_status_t status = iree_ok_status();
  for (iree_hal_amdgpu_allocator_virtual_memory_mapping_t* mapping =
           allocator->virtual_memory_mappings;
       iree_status_is_ok(status) && mapping; mapping = mapping->next) {
    if (mapping->virtual_buffer != virtual_buffer ||
        !iree_hal_amdgpu_allocator_ranges_overlap(
            virtual_offset, size, mapping->virtual_offset, mapping->size)) {
      continue;
    }

    const iree_device_size_t mapping_end =
        mapping->virtual_offset + mapping->size;
    const iree_device_size_t overlap_begin =
        virtual_offset > mapping->virtual_offset ? virtual_offset
                                                 : mapping->virtual_offset;
    const iree_device_size_t overlap_end =
        range_end < mapping_end ? range_end : mapping_end;
    const iree_device_size_t overlap_size = overlap_end - overlap_begin;
    void* mapped_base_ptr = (uint8_t*)release_data->base_ptr + overlap_begin;
    status = iree_hsa_amd_vmem_set_access(IREE_LIBHSA(allocator->libhsa),
                                          mapped_base_ptr, (size_t)overlap_size,
                                          access_descs, access_desc_count);
  }
  return status;
}

static void iree_hal_amdgpu_allocator_deinitialize_virtual_memory_registry(
    iree_hal_amdgpu_allocator_t* allocator) {
  IREE_ASSERT(allocator->virtual_memory_mappings == NULL);
  iree_hal_amdgpu_allocator_virtual_memory_mapping_t* mapping =
      allocator->virtual_memory_mappings;
  while (mapping) {
    iree_hal_amdgpu_allocator_virtual_memory_mapping_t* next_mapping =
        mapping->next;
    iree_allocator_free(allocator->host_allocator, mapping);
    mapping = next_mapping;
  }
  allocator->virtual_memory_mappings = NULL;
  iree_slim_mutex_deinitialize(&allocator->virtual_memory_mutex);
}

static bool iree_hal_amdgpu_allocator_find_gpu_agent_ordinal(
    const iree_hal_amdgpu_allocator_t* allocator, hsa_agent_t agent,
    iree_host_size_t* out_physical_device_ordinal) {
  for (iree_host_size_t i = 0; i < allocator->topology->gpu_agent_count; ++i) {
    if (allocator->topology->gpu_agents[i].handle == agent.handle) {
      *out_physical_device_ordinal = i;
      return true;
    }
  }
  return false;
}

static bool iree_hal_amdgpu_hsa_pointer_info_has_field(
    const hsa_amd_pointer_info_t* info, iree_host_size_t field_offset,
    iree_host_size_t field_size) {
  return info->size >= field_offset && field_size <= info->size - field_offset;
}

static iree_status_t iree_hal_amdgpu_allocator_query_device_pointer_range(
    const iree_hal_amdgpu_allocator_t* allocator,
    iree_hal_memory_type_t requested_memory_type,
    const iree_hal_external_buffer_t* external_buffer,
    iree_hal_amdgpu_pointer_range_t* out_range) {
  memset(out_range, 0, sizeof(*out_range));
  out_range->physical_device_ordinal = UINT32_MAX;

  if (IREE_UNLIKELY(external_buffer->handle.device_allocation.ptr == 0)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "device allocation import requires a non-null device pointer");
  }
  if (IREE_UNLIKELY(external_buffer->handle.device_allocation.ptr >
                    (uint64_t)UINTPTR_MAX)) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "device allocation pointer exceeds host pointer width");
  }
  if (IREE_UNLIKELY(external_buffer->size == 0)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "device allocation import requires a non-zero "
                            "external resource size");
  }
  if (IREE_UNLIKELY(external_buffer->size > (iree_device_size_t)SIZE_MAX)) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "device allocation import size exceeds HSA pointer-info range");
  }

  const void* device_ptr =
      (const void*)(uintptr_t)external_buffer->handle.device_allocation.ptr;
  hsa_amd_pointer_info_t pointer_info;
  memset(&pointer_info, 0, sizeof(pointer_info));
  pointer_info.size = sizeof(pointer_info);
  IREE_RETURN_IF_ERROR(iree_hsa_amd_pointer_info(
      IREE_LIBHSA(allocator->libhsa), device_ptr, &pointer_info,
      /*alloc=*/NULL, /*num_agents_accessible=*/NULL, /*accessible=*/NULL));

  if (IREE_UNLIKELY(pointer_info.type == HSA_EXT_POINTER_TYPE_UNKNOWN)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "device allocation import pointer is not known to ROCr");
  }
  switch (pointer_info.type) {
    case HSA_EXT_POINTER_TYPE_HSA:
    case HSA_EXT_POINTER_TYPE_HSA_VMEM:
    case HSA_EXT_POINTER_TYPE_IPC:
      break;
    case HSA_EXT_POINTER_TYPE_LOCKED:
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "locked host memory must be imported as HOST_ALLOCATION instead of "
          "DEVICE_ALLOCATION");
    default:
      return iree_make_status(
          IREE_STATUS_UNAVAILABLE,
          "AMDGPU device allocation import does not support HSA pointer type "
          "%d",
          (int)pointer_info.type);
  }

  if (IREE_UNLIKELY(
          !iree_hal_amdgpu_hsa_pointer_info_has_field(
              &pointer_info, offsetof(hsa_amd_pointer_info_t, agentBaseAddress),
              sizeof(pointer_info.agentBaseAddress)) ||
          !iree_hal_amdgpu_hsa_pointer_info_has_field(
              &pointer_info, offsetof(hsa_amd_pointer_info_t, sizeInBytes),
              sizeof(pointer_info.sizeInBytes)) ||
          !iree_hal_amdgpu_hsa_pointer_info_has_field(
              &pointer_info, offsetof(hsa_amd_pointer_info_t, agentOwner),
              sizeof(pointer_info.agentOwner)) ||
          !iree_hal_amdgpu_hsa_pointer_info_has_field(
              &pointer_info, offsetof(hsa_amd_pointer_info_t, global_flags),
              sizeof(pointer_info.global_flags)))) {
    return iree_make_status(
        IREE_STATUS_UNAVAILABLE,
        "ROCr pointer-info result does not include allocation base, size, "
        "owner, and memory-pool flags");
  }

  if (IREE_UNLIKELY(!pointer_info.agentBaseAddress)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "ROCr pointer-info result did not report an agent-visible base "
        "address");
  }
  if (IREE_UNLIKELY(pointer_info.sizeInBytes == 0)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "ROCr pointer-info result reported an empty device allocation");
  }

  iree_host_size_t owner_ordinal = 0;
  if (IREE_UNLIKELY(!iree_hal_amdgpu_allocator_find_gpu_agent_ordinal(
          allocator, pointer_info.agentOwner, &owner_ordinal))) {
    return iree_make_status(
        IREE_STATUS_PERMISSION_DENIED,
        "device allocation is owned by an HSA GPU agent outside the AMDGPU HAL "
        "logical topology");
  }

  const bool fine_grained = iree_any_bit_set(
      pointer_info.global_flags,
      HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED |
          HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_EXTENDED_SCOPE_FINE_GRAINED);
  const bool coarse_grained =
      iree_all_bits_set(pointer_info.global_flags,
                        HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED);
  if (IREE_UNLIKELY(!fine_grained && !coarse_grained)) {
    return iree_make_status(
        IREE_STATUS_UNAVAILABLE,
        "ROCr pointer-info result did not identify a fine- or coarse-grained "
        "device allocation");
  }

  iree_hal_memory_type_t actual_memory_type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL;
  if (fine_grained) {
    actual_memory_type |=
        IREE_HAL_MEMORY_TYPE_HOST_VISIBLE | IREE_HAL_MEMORY_TYPE_HOST_COHERENT;
  }

  const iree_hal_memory_type_t required_memory_type =
      requested_memory_type & ~IREE_HAL_MEMORY_TYPE_OPTIMAL;
  if (IREE_UNLIKELY(iree_any_bit_set(required_memory_type,
                                     IREE_HAL_MEMORY_TYPE_HOST_LOCAL))) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "device allocation import cannot satisfy HOST_LOCAL memory");
  }
  if (IREE_UNLIKELY(
          !iree_all_bits_set(actual_memory_type, required_memory_type))) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "device allocation memory-pool flags do not satisfy the requested HAL "
        "memory type");
  }

  const uintptr_t pointer_value = (uintptr_t)device_ptr;
  const uintptr_t base_value = (uintptr_t)pointer_info.agentBaseAddress;
  const iree_device_size_t allocation_size =
      (iree_device_size_t)pointer_info.sizeInBytes;
  if (IREE_UNLIKELY(pointer_value < base_value)) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "device allocation import pointer is before the ROCr allocation base");
  }
  const iree_device_size_t byte_offset =
      (iree_device_size_t)(pointer_value - base_value);
  if (IREE_UNLIKELY(byte_offset > allocation_size ||
                    external_buffer->size > allocation_size - byte_offset)) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "device allocation import range exceeds the ROCr allocation extent");
  }

  out_range->agent_base = pointer_info.agentBaseAddress;
  out_range->allocation_size = allocation_size;
  out_range->memory_type = actual_memory_type;
  out_range->physical_device_ordinal = (uint32_t)owner_ordinal;
  return iree_ok_status();
}

static bool iree_hal_amdgpu_allocator_resolve_placement(
    iree_hal_amdgpu_allocator_t* allocator, iree_hal_buffer_params_t* params,
    iree_hal_amdgpu_allocator_placement_t* out_placement) {
  memset(out_placement, 0, sizeof(*out_placement));

  iree_host_size_t device_ordinal = 0;
  iree_hal_queue_affinity_t queue_affinity = 0;
  if (!iree_hal_amdgpu_allocator_select_device_ordinal(
          allocator, params->queue_affinity, &queue_affinity,
          &device_ordinal)) {
    return false;
  }
  params->queue_affinity = queue_affinity;

  const iree_hal_memory_type_t requested_type = params->type;
  const iree_hal_memory_type_t required_type =
      requested_type & ~IREE_HAL_MEMORY_TYPE_OPTIMAL;
  const bool requires_host_local =
      iree_all_bits_set(required_type, IREE_HAL_MEMORY_TYPE_HOST_LOCAL);
  const bool requires_host_access = iree_any_bit_set(
      required_type,
      IREE_HAL_MEMORY_TYPE_HOST_VISIBLE | IREE_HAL_MEMORY_TYPE_HOST_COHERENT |
          IREE_HAL_MEMORY_TYPE_HOST_CACHED | IREE_HAL_MEMORY_TYPE_HOST_LOCAL);
  const bool requires_device_local =
      iree_all_bits_set(required_type, IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL);
  const bool prefers_device_local =
      iree_any_bit_set(requested_type, IREE_HAL_MEMORY_TYPE_OPTIMAL) &&
      iree_any_bit_set(required_type, IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE);

  const iree_hal_amdgpu_allocator_memory_pool_t* memory_pool = NULL;
  iree_hal_memory_type_t memory_type = 0;
  // Sharing hints do not affect HSA pool selection.
  const iree_hal_buffer_usage_t sharing_usage =
      IREE_HAL_BUFFER_USAGE_SHARING_REPLICATE |
      IREE_HAL_BUFFER_USAGE_SHARING_CONCURRENT |
      IREE_HAL_BUFFER_USAGE_SHARING_IMMUTABLE;
  iree_hal_buffer_usage_t supported_usage = IREE_HAL_BUFFER_USAGE_TRANSFER |
                                            IREE_HAL_BUFFER_USAGE_DISPATCH |
                                            sharing_usage;
  if (requires_host_local) {
    if (requires_device_local) return false;
    memory_pool = &allocator->memory_pools.host_fine[device_ordinal];
    memory_type =
        IREE_HAL_MEMORY_TYPE_HOST_LOCAL | IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE;
  } else if (requires_host_access &&
             (requires_device_local ||
              (prefers_device_local &&
               allocator->memory_pools.device_fine[device_ordinal]
                   .memory_pool.handle))) {
    memory_pool = &allocator->memory_pools.device_fine[device_ordinal];
    memory_type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL |
                  IREE_HAL_MEMORY_TYPE_HOST_VISIBLE |
                  IREE_HAL_MEMORY_TYPE_HOST_COHERENT;
  } else if (requires_host_access) {
    memory_pool = &allocator->memory_pools.host_fine[device_ordinal];
    memory_type =
        IREE_HAL_MEMORY_TYPE_HOST_LOCAL | IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE;
  } else {
    memory_pool = &allocator->memory_pools.device_coarse[device_ordinal];
    memory_type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL;
  }
  if (!memory_pool->memory_pool.handle) return false;
  if (!iree_all_bits_set(memory_type, required_type)) return false;

  if (iree_any_bit_set(memory_type, IREE_HAL_MEMORY_TYPE_HOST_VISIBLE)) {
    supported_usage |= IREE_HAL_BUFFER_USAGE_MAPPING_SCOPED |
                       IREE_HAL_BUFFER_USAGE_MAPPING_PERSISTENT |
                       IREE_HAL_BUFFER_USAGE_MAPPING_OPTIONAL |
                       IREE_HAL_BUFFER_USAGE_MAPPING_ACCESS_RANDOM |
                       IREE_HAL_BUFFER_USAGE_MAPPING_ACCESS_SEQUENTIAL_WRITE;
  } else {
    const iree_hal_buffer_usage_t mapping_usage =
        IREE_HAL_BUFFER_USAGE_MAPPING_SCOPED |
        IREE_HAL_BUFFER_USAGE_MAPPING_PERSISTENT |
        IREE_HAL_BUFFER_USAGE_MAPPING_ACCESS_RANDOM |
        IREE_HAL_BUFFER_USAGE_MAPPING_ACCESS_SEQUENTIAL_WRITE;
    if (iree_any_bit_set(params->usage, mapping_usage)) {
      if (!iree_all_bits_set(params->usage,
                             IREE_HAL_BUFFER_USAGE_MAPPING_OPTIONAL)) {
        return false;
      }
      params->usage &=
          ~(mapping_usage | IREE_HAL_BUFFER_USAGE_MAPPING_OPTIONAL);
    }
  }
  if (!iree_all_bits_set(supported_usage, params->usage)) return false;

  params->type = memory_type;
  params->usage &= supported_usage;
  out_placement->memory_pool = memory_pool;
  out_placement->physical_device_ordinal = (uint32_t)device_ordinal;
  out_placement->memory_type = memory_type;
  return true;
}

iree_status_t iree_hal_amdgpu_allocator_create(
    iree_hal_amdgpu_logical_device_t* logical_device,
    const iree_hal_amdgpu_libhsa_t* libhsa,
    const iree_hal_amdgpu_topology_t* topology, iree_allocator_t host_allocator,
    iree_hal_allocator_t** out_allocator) {
  IREE_ASSERT_ARGUMENT(logical_device);
  IREE_ASSERT_ARGUMENT(libhsa);
  IREE_ASSERT_ARGUMENT(topology);
  IREE_ASSERT_ARGUMENT(out_allocator);
  IREE_TRACE_ZONE_BEGIN(z0);
  *out_allocator = NULL;

  iree_hal_amdgpu_allocator_t* allocator = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(host_allocator, sizeof(*allocator),
                                (void**)&allocator));
  memset(allocator, 0, sizeof(*allocator));
  iree_hal_resource_initialize(&iree_hal_amdgpu_allocator_vtable,
                               &allocator->resource);
  allocator->host_allocator = host_allocator;
  allocator->logical_device = logical_device;
  allocator->libhsa = libhsa;
  allocator->topology = topology;
  iree_slim_mutex_initialize(&allocator->virtual_memory_mutex);

  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < topology->gpu_agent_count && iree_status_is_ok(status); ++i) {
    hsa_amd_memory_pool_t device_coarse_pool = {0};
    status = iree_hal_amdgpu_find_coarse_global_memory_pool(
        libhsa, topology->gpu_agents[i], &device_coarse_pool);
    if (iree_status_is_ok(status)) {
      status = iree_hal_amdgpu_allocator_query_pool_properties(
          libhsa, device_coarse_pool,
          &allocator->memory_pools.device_coarse[i]);
    }

    hsa_amd_memory_pool_t device_fine_pool = {0};
    if (iree_status_is_ok(status) &&
        !logical_device->suppress_device_fine_memory) {
      bool device_fine_pool_available = false;
      status = iree_hal_amdgpu_query_fine_global_memory_pool(
          libhsa, topology->gpu_agents[i], &device_fine_pool_available,
          &device_fine_pool);
    }
    if (iree_status_is_ok(status) && device_fine_pool.handle) {
      status = iree_hal_amdgpu_allocator_query_pool_properties(
          libhsa, device_fine_pool, &allocator->memory_pools.device_fine[i]);
    }

    if (iree_status_is_ok(status)) {
      const iree_host_size_t host_ordinal = topology->gpu_cpu_map[i];
      status = iree_hal_amdgpu_allocator_query_pool_properties(
          libhsa,
          logical_device->system->host_memory_pools[host_ordinal].fine_pool,
          &allocator->memory_pools.host_fine[i]);
    }
  }

  if (iree_status_is_ok(status)) {
    *out_allocator = (iree_hal_allocator_t*)allocator;
  } else {
    iree_hal_allocator_release((iree_hal_allocator_t*)allocator);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

static void iree_hal_amdgpu_allocator_destroy(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator) {
  iree_hal_amdgpu_allocator_t* allocator =
      iree_hal_amdgpu_allocator_cast(base_allocator);
  iree_allocator_t host_allocator = allocator->host_allocator;
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_hal_amdgpu_allocator_deinitialize_virtual_memory_registry(allocator);
  iree_allocator_free(host_allocator, allocator);

  IREE_TRACE_ZONE_END(z0);
}

static iree_allocator_t iree_hal_amdgpu_allocator_host_allocator(
    const iree_hal_allocator_t* IREE_RESTRICT base_allocator) {
  iree_hal_amdgpu_allocator_t* allocator =
      (iree_hal_amdgpu_allocator_t*)base_allocator;
  return allocator->host_allocator;
}

static iree_status_t iree_hal_amdgpu_allocator_trim(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator) {
  return iree_ok_status();
}

static void iree_hal_amdgpu_allocator_query_statistics(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator,
    iree_hal_allocator_statistics_t* IREE_RESTRICT out_statistics) {
  IREE_STATISTICS({
    iree_hal_amdgpu_allocator_t* allocator =
        iree_hal_amdgpu_allocator_cast(base_allocator);
    memcpy(out_statistics, &allocator->statistics, sizeof(*out_statistics));
  });
}

static iree_device_size_t iree_hal_amdgpu_allocator_min_pool_limit(
    iree_device_size_t lhs, iree_device_size_t rhs) {
  return lhs < rhs ? lhs : rhs;
}

static bool iree_hal_amdgpu_allocator_query_pool_family_limits(
    const iree_hal_amdgpu_allocator_memory_pool_t* pools,
    iree_host_size_t pool_count, iree_device_size_t* out_max_allocation_size,
    iree_device_size_t* out_min_alignment) {
  *out_max_allocation_size = 0;
  *out_min_alignment = 0;
  if (!pools[0].memory_pool.handle) return false;
  iree_device_size_t max_allocation_size = pools[0].max_allocation_size;
  iree_device_size_t min_alignment = pools[0].allocation_alignment;
  for (iree_host_size_t i = 1; i < pool_count; ++i) {
    if (!pools[i].memory_pool.handle) return false;
    max_allocation_size = iree_hal_amdgpu_allocator_min_pool_limit(
        max_allocation_size, pools[i].max_allocation_size);
    min_alignment = iree_hal_amdgpu_allocator_min_pool_limit(
        min_alignment, pools[i].allocation_alignment);
  }
  *out_max_allocation_size = max_allocation_size;
  *out_min_alignment = min_alignment;
  return true;
}

static iree_status_t iree_hal_amdgpu_allocator_query_memory_heaps(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator,
    iree_host_size_t capacity,
    iree_hal_allocator_memory_heap_t* IREE_RESTRICT heaps,
    iree_host_size_t* IREE_RESTRICT out_count) {
  iree_hal_amdgpu_allocator_t* allocator =
      iree_hal_amdgpu_allocator_cast(base_allocator);
  iree_device_size_t device_coarse_max_allocation_size = 0;
  iree_device_size_t device_coarse_min_alignment = 0;
  const bool device_coarse_available =
      iree_hal_amdgpu_allocator_query_pool_family_limits(
          allocator->memory_pools.device_coarse,
          allocator->topology->gpu_agent_count,
          &device_coarse_max_allocation_size, &device_coarse_min_alignment);

  iree_device_size_t device_fine_max_allocation_size = 0;
  iree_device_size_t device_fine_min_alignment = 0;
  const bool device_fine_available =
      iree_hal_amdgpu_allocator_query_pool_family_limits(
          allocator->memory_pools.device_fine,
          allocator->topology->gpu_agent_count,
          &device_fine_max_allocation_size, &device_fine_min_alignment);

  iree_device_size_t host_fine_max_allocation_size = 0;
  iree_device_size_t host_fine_min_alignment = 0;
  const bool host_fine_available =
      iree_hal_amdgpu_allocator_query_pool_family_limits(
          allocator->memory_pools.host_fine,
          allocator->topology->gpu_agent_count, &host_fine_max_allocation_size,
          &host_fine_min_alignment);

  // Sharing hints do not affect HSA pool selection.
  const iree_hal_buffer_usage_t sharing_usage =
      IREE_HAL_BUFFER_USAGE_SHARING_REPLICATE |
      IREE_HAL_BUFFER_USAGE_SHARING_CONCURRENT |
      IREE_HAL_BUFFER_USAGE_SHARING_IMMUTABLE;
  const iree_hal_buffer_usage_t mappable_usage =
      IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_DISPATCH |
      sharing_usage | IREE_HAL_BUFFER_USAGE_MAPPING_SCOPED |
      IREE_HAL_BUFFER_USAGE_MAPPING_PERSISTENT |
      IREE_HAL_BUFFER_USAGE_MAPPING_OPTIONAL |
      IREE_HAL_BUFFER_USAGE_MAPPING_ACCESS_RANDOM |
      IREE_HAL_BUFFER_USAGE_MAPPING_ACCESS_SEQUENTIAL_WRITE;

  iree_hal_allocator_memory_heap_t available_heaps[3] = {0};
  iree_host_size_t heap_count = 0;
  if (device_coarse_available) {
    available_heaps[heap_count++] = (iree_hal_allocator_memory_heap_t){
        .type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL,
        .allowed_usage = IREE_HAL_BUFFER_USAGE_TRANSFER |
                         IREE_HAL_BUFFER_USAGE_DISPATCH | sharing_usage,
        .max_allocation_size = device_coarse_max_allocation_size,
        .min_alignment = device_coarse_min_alignment,
    };
  }
  if (device_fine_available) {
    available_heaps[heap_count++] = (iree_hal_allocator_memory_heap_t){
        .type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL |
                IREE_HAL_MEMORY_TYPE_HOST_VISIBLE |
                IREE_HAL_MEMORY_TYPE_HOST_COHERENT,
        .allowed_usage = mappable_usage,
        .max_allocation_size = device_fine_max_allocation_size,
        .min_alignment = device_fine_min_alignment,
    };
  }
  if (host_fine_available) {
    available_heaps[heap_count++] = (iree_hal_allocator_memory_heap_t){
        .type = IREE_HAL_MEMORY_TYPE_HOST_LOCAL |
                IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE,
        .allowed_usage = mappable_usage,
        .max_allocation_size = host_fine_max_allocation_size,
        .min_alignment = host_fine_min_alignment,
    };
  }

  *out_count = heap_count;
  if (capacity < heap_count) {
    // NOTE: lightweight as this is hit in normal pre-sizing usage.
    return iree_status_from_code(IREE_STATUS_OUT_OF_RANGE);
  }
  memcpy(heaps, available_heaps, heap_count * sizeof(*heaps));

  return iree_ok_status();
}

static iree_hal_buffer_compatibility_t
iree_hal_amdgpu_allocator_query_buffer_compatibility(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator,
    iree_hal_buffer_params_t* IREE_RESTRICT params,
    iree_device_size_t* IREE_RESTRICT allocation_size) {
  iree_hal_amdgpu_allocator_t* allocator =
      iree_hal_amdgpu_allocator_cast(base_allocator);

  iree_hal_amdgpu_allocator_placement_t placement;
  if (!iree_hal_amdgpu_allocator_resolve_placement(allocator, params,
                                                   &placement)) {
    return IREE_HAL_BUFFER_COMPATIBILITY_NONE;
  }
  if (!iree_device_size_is_valid_alignment(params->min_alignment)) {
    return IREE_HAL_BUFFER_COMPATIBILITY_NONE;
  }

  // Guard against 0-byte allocations.
  if (*allocation_size == 0) *allocation_size = 4;

  iree_device_size_t aligned_allocation_size = 0;
  if (!iree_device_size_checked_align(*allocation_size,
                                      placement.memory_pool->allocation_granule,
                                      &aligned_allocation_size)) {
    return IREE_HAL_BUFFER_COMPATIBILITY_NONE;
  }
  *allocation_size = aligned_allocation_size;

  const bool allocation_size_valid =
      aligned_allocation_size <= placement.memory_pool->max_allocation_size;
  const bool allocation_alignment_valid =
      params->min_alignment == 0 ||
      params->min_alignment <= placement.memory_pool->allocation_alignment;

  const bool allocation_compatible =
      allocation_size_valid && allocation_alignment_valid;
  const bool host_allocation_import_compatible =
      allocation_size_valid && allocation_alignment_valid &&
      iree_all_bits_set(params->type,
                        IREE_HAL_MEMORY_TYPE_HOST_LOCAL |
                            IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE) &&
      !iree_all_bits_set(params->type, IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL);
  const bool device_allocation_import_compatible =
      allocation_size_valid && allocation_alignment_valid &&
      iree_all_bits_set(placement.memory_type,
                        IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL);
  const bool device_allocation_export_compatible =
      allocation_compatible &&
      iree_all_bits_set(placement.memory_type,
                        IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL);
  if (!allocation_compatible && !host_allocation_import_compatible &&
      !device_allocation_import_compatible) {
    return IREE_HAL_BUFFER_COMPATIBILITY_NONE;
  }

  iree_hal_buffer_compatibility_t compatibility = 0;
  if (allocation_compatible) {
    compatibility |= IREE_HAL_BUFFER_COMPATIBILITY_ALLOCATABLE;
  }

  if (iree_any_bit_set(params->usage, IREE_HAL_BUFFER_USAGE_TRANSFER)) {
    compatibility |= IREE_HAL_BUFFER_COMPATIBILITY_QUEUE_TRANSFER;
  }
  if (iree_any_bit_set(params->usage, IREE_HAL_BUFFER_USAGE_DISPATCH)) {
    compatibility |= IREE_HAL_BUFFER_COMPATIBILITY_QUEUE_DISPATCH;
  }

  if (host_allocation_import_compatible ||
      device_allocation_import_compatible) {
    compatibility |= IREE_HAL_BUFFER_COMPATIBILITY_IMPORTABLE;
  }
  if (device_allocation_export_compatible) {
    compatibility |= IREE_HAL_BUFFER_COMPATIBILITY_EXPORTABLE;
  }
  if (iree_all_bits_set(placement.memory_type,
                        IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL |
                            IREE_HAL_MEMORY_TYPE_HOST_VISIBLE)) {
    // Fine-grained GPU-local memory exists to support explicit coherent host
    // access, but dispatches should prefer coarse-grained device-local memory.
    // Generic generation helpers use this hint to stage host-produced data
    // through a transfer instead of generating directly into dispatch inputs.
    compatibility |= IREE_HAL_BUFFER_COMPATIBILITY_LOW_PERFORMANCE;
  }

  return compatibility;
}

static void iree_hal_amdgpu_allocator_record_buffer_allocate(
    iree_hal_amdgpu_allocator_t* allocator,
    const iree_hal_amdgpu_allocator_placement_t* memory_placement,
    iree_hal_buffer_params_t params, iree_device_size_t allocation_size,
    void* host_ptr, iree_hal_buffer_t* buffer) {
  uint64_t session_id = 0;
  const uint64_t allocation_id =
      iree_hal_amdgpu_logical_device_allocate_profile_memory_allocation_id(
          (iree_hal_device_t*)allocator->logical_device, &session_id);
  if (allocation_id == 0) {
    return;
  }

  iree_hal_profile_memory_event_t event =
      iree_hal_profile_memory_event_default();
  event.type = IREE_HAL_PROFILE_MEMORY_EVENT_TYPE_BUFFER_ALLOCATE;
  event.allocation_id = allocation_id;
  event.pool_id = memory_placement->memory_pool->memory_pool.handle;
  event.backing_id = (uint64_t)(uintptr_t)host_ptr;
  event.physical_device_ordinal = memory_placement->physical_device_ordinal;
  event.memory_type = memory_placement->memory_type;
  event.buffer_usage = params.usage;
  event.length = allocation_size;
  event.alignment = memory_placement->memory_pool->allocation_alignment;
  if (iree_hal_amdgpu_logical_device_record_profile_memory_event(
          (iree_hal_device_t*)allocator->logical_device, &event)) {
    iree_hal_amdgpu_buffer_set_profile_allocation(
        buffer, session_id, allocation_id, event.pool_id,
        event.physical_device_ordinal, event.alignment);
  }
}

static void iree_hal_amdgpu_allocator_record_buffer_import(
    iree_hal_amdgpu_allocator_t* allocator, iree_hal_buffer_params_t params,
    const iree_hal_external_buffer_t* external_buffer,
    iree_hal_amdgpu_imported_host_release_data_t* release_data) {
  uint64_t session_id = 0;
  const uint64_t allocation_id =
      iree_hal_amdgpu_logical_device_allocate_profile_memory_allocation_id(
          (iree_hal_device_t*)allocator->logical_device, &session_id);
  if (allocation_id == 0) {
    return;
  }

  uint32_t physical_device_ordinal = UINT32_MAX;
  iree_host_size_t selected_device_ordinal = 0;
  if (iree_hal_amdgpu_allocator_select_device_ordinal(
          allocator, params.queue_affinity, /*out_queue_affinity=*/NULL,
          &selected_device_ordinal)) {
    physical_device_ordinal = (uint32_t)selected_device_ordinal;
  }

  iree_hal_profile_memory_event_t event =
      iree_hal_profile_memory_event_default();
  event.type = IREE_HAL_PROFILE_MEMORY_EVENT_TYPE_BUFFER_IMPORT;
  event.flags = IREE_HAL_PROFILE_MEMORY_EVENT_FLAG_EXTERNALLY_OWNED;
  event.allocation_id = allocation_id;
  event.backing_id =
      (uint64_t)(uintptr_t)external_buffer->handle.host_allocation.ptr;
  event.physical_device_ordinal = physical_device_ordinal;
  event.memory_type = params.type;
  event.buffer_usage = params.usage;
  event.length = external_buffer->size;
  event.alignment = 1;
  if (!iree_hal_amdgpu_logical_device_record_profile_memory_event(
          (iree_hal_device_t*)allocator->logical_device, &event)) {
    return;
  }

  release_data->profile_device = (iree_hal_device_t*)allocator->logical_device;
  release_data->length = external_buffer->size;
  release_data->memory_type = params.type;
  release_data->buffer_usage = params.usage;
  release_data->profile_session_id = session_id;
  release_data->profile_allocation_id = allocation_id;
  release_data->profile_physical_device_ordinal = physical_device_ordinal;
}

static void iree_hal_amdgpu_allocator_record_device_buffer_import(
    iree_hal_amdgpu_allocator_t* allocator, iree_hal_memory_type_t memory_type,
    iree_hal_buffer_usage_t buffer_usage, void* device_ptr,
    iree_device_size_t length, uint32_t physical_device_ordinal,
    iree_hal_amdgpu_imported_device_release_data_t* release_data) {
  uint64_t session_id = 0;
  const uint64_t allocation_id =
      iree_hal_amdgpu_logical_device_allocate_profile_memory_allocation_id(
          (iree_hal_device_t*)allocator->logical_device, &session_id);
  if (allocation_id == 0) {
    return;
  }

  iree_hal_profile_memory_event_t event =
      iree_hal_profile_memory_event_default();
  event.type = IREE_HAL_PROFILE_MEMORY_EVENT_TYPE_BUFFER_IMPORT;
  event.flags = IREE_HAL_PROFILE_MEMORY_EVENT_FLAG_EXTERNALLY_OWNED;
  event.allocation_id = allocation_id;
  event.backing_id = (uint64_t)(uintptr_t)device_ptr;
  event.physical_device_ordinal = physical_device_ordinal;
  event.memory_type = memory_type;
  event.buffer_usage = buffer_usage;
  event.length = length;
  event.alignment = 1;
  if (!iree_hal_amdgpu_logical_device_record_profile_memory_event(
          (iree_hal_device_t*)allocator->logical_device, &event)) {
    return;
  }

  release_data->profile_device = (iree_hal_device_t*)allocator->logical_device;
  release_data->length = length;
  release_data->memory_type = memory_type;
  release_data->buffer_usage = buffer_usage;
  release_data->profile_session_id = session_id;
  release_data->profile_allocation_id = allocation_id;
  release_data->profile_physical_device_ordinal = physical_device_ordinal;
}

static iree_status_t iree_hal_amdgpu_allocator_allocate_buffer(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator,
    const iree_hal_buffer_params_t* IREE_RESTRICT params,
    iree_device_size_t allocation_size,
    iree_hal_buffer_t** IREE_RESTRICT out_buffer) {
  iree_hal_amdgpu_allocator_t* allocator =
      iree_hal_amdgpu_allocator_cast(base_allocator);
  const iree_device_size_t byte_length = allocation_size;
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, (int64_t)byte_length);

  // Coerce options into those required by the current device.
  iree_hal_buffer_params_t compat_params = *params;
  iree_hal_amdgpu_allocator_placement_t memory_placement;
  if (!iree_hal_amdgpu_allocator_resolve_placement(allocator, &compat_params,
                                                   &memory_placement)) {
#if IREE_STATUS_MODE
    iree_bitfield_string_temp_t temp0, temp1;
    iree_string_view_t memory_type_str =
        iree_hal_memory_type_format(params->type, &temp0);
    iree_string_view_t usage_str =
        iree_hal_buffer_usage_format(params->usage, &temp1);
    IREE_TRACE_ZONE_END(z0);
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "allocator cannot allocate a buffer with the given parameters; "
        "memory_type=%.*s, usage=%.*s",
        (int)memory_type_str.size, memory_type_str.data, (int)usage_str.size,
        usage_str.data);
#else
    IREE_TRACE_ZONE_END(z0);
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "allocator cannot allocate a buffer with the given parameters");
#endif  // IREE_STATUS_MODE
  }

  if (IREE_UNLIKELY(
          !iree_device_size_is_valid_alignment(params->min_alignment))) {
    IREE_TRACE_ZONE_END(z0);
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "requested AMDGPU allocation alignment %" PRIu64
                            " is not a power-of-two",
                            (uint64_t)params->min_alignment);
  }
  if (IREE_UNLIKELY(params->min_alignment != 0 &&
                    params->min_alignment >
                        memory_placement.memory_pool->allocation_alignment)) {
    IREE_TRACE_ZONE_END(z0);
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "requested AMDGPU allocation alignment %" PRIu64
        " exceeds HSA memory pool alignment %" PRIu64,
        (uint64_t)params->min_alignment,
        (uint64_t)memory_placement.memory_pool->allocation_alignment);
  }

  // Guard against 0-byte allocations and align to the HSA allocation granule.
  if (allocation_size == 0) allocation_size = 4;
  if (!iree_device_size_checked_align(
          allocation_size, memory_placement.memory_pool->allocation_granule,
          &allocation_size)) {
    IREE_TRACE_ZONE_END(z0);
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "allocation size %" PRIdsz
                            " overflows HSA memory pool allocation granule",
                            allocation_size);
  }
  if (IREE_UNLIKELY(allocation_size >
                    memory_placement.memory_pool->max_allocation_size)) {
    IREE_TRACE_ZONE_END(z0);
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "AMDGPU allocation size %" PRIu64
        " exceeds HSA memory pool max allocation size %" PRIu64,
        (uint64_t)allocation_size,
        (uint64_t)memory_placement.memory_pool->max_allocation_size);
  }

  // Allocate from the resolved HSA memory pool.
  void* host_ptr = NULL;
  iree_status_t status = iree_hsa_amd_memory_pool_allocate(
      IREE_LIBHSA(allocator->libhsa), memory_placement.memory_pool->memory_pool,
      (size_t)allocation_size, HSA_AMD_MEMORY_POOL_STANDARD_FLAG, &host_ptr);

  // Grant the physical devices selected by the buffer placement access. A
  // placement of ANY remains intentionally broad within the logical topology,
  // but never expands to all ROCR-visible platform agents.
  iree_hal_amdgpu_access_agent_list_t access_agents;
  if (iree_status_is_ok(status)) {
    status = iree_hal_amdgpu_allocator_resolve_access_agents(
        allocator, compat_params.queue_affinity, &access_agents);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_amdgpu_access_allow_agent_list(allocator->libhsa,
                                                     &access_agents, host_ptr);
  }

  // Wrap in a HAL buffer.
  iree_hal_buffer_t* buffer = NULL;
  if (iree_status_is_ok(status)) {
    const iree_hal_buffer_placement_t buffer_placement = {
        .device = (iree_hal_device_t*)allocator->logical_device,
        .queue_affinity = compat_params.queue_affinity
                              ? compat_params.queue_affinity
                              : IREE_HAL_QUEUE_AFFINITY_ANY,
        .flags = IREE_HAL_BUFFER_PLACEMENT_FLAG_NONE,
    };
    status = iree_hal_amdgpu_buffer_create(
        allocator->libhsa, buffer_placement, memory_placement.memory_type,
        compat_params.access, compat_params.usage, allocation_size, byte_length,
        host_ptr, iree_hal_buffer_release_callback_null(),
        allocator->host_allocator, &buffer);
  }

  if (iree_status_is_ok(status)) {
    IREE_TRACE_ALLOC_NAMED(IREE_HAL_AMDGPU_ALLOCATOR_ID, host_ptr,
                           (iree_host_size_t)allocation_size);
    IREE_STATISTICS(iree_hal_allocator_statistics_record_alloc(
        &allocator->statistics, compat_params.type, allocation_size));
    iree_hal_amdgpu_allocator_record_buffer_allocate(
        allocator, &memory_placement, compat_params, allocation_size, host_ptr,
        buffer);
    *out_buffer = buffer;
  } else {
    if (host_ptr) {
      status = iree_status_join(
          status, iree_hsa_amd_memory_pool_free(IREE_LIBHSA(allocator->libhsa),
                                                host_ptr));
    }
    iree_hal_buffer_release(buffer);
  }

  IREE_TRACE_ZONE_END(z0);
  return status;
}

static void iree_hal_amdgpu_allocator_deallocate_buffer(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator,
    iree_hal_buffer_t* IREE_RESTRICT base_buffer) {
  iree_hal_amdgpu_allocator_t* allocator =
      iree_hal_amdgpu_allocator_cast(base_allocator);
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(
      z0, iree_hal_buffer_allocation_size(base_buffer));

  IREE_STATISTICS(iree_hal_allocator_statistics_record_free(
      &allocator->statistics, iree_hal_buffer_memory_type(base_buffer),
      iree_hal_buffer_allocation_size(base_buffer)));

  // The buffer's destroy method handles freeing the HSA allocation.
  iree_hal_buffer_destroy(base_buffer);
  IREE_TRACE_ZONE_END(z0);
}

static void iree_hal_amdgpu_allocator_release_imported_host(
    void* user_data, iree_hal_buffer_t* buffer) {
  iree_hal_amdgpu_imported_host_release_data_t* data =
      (iree_hal_amdgpu_imported_host_release_data_t*)user_data;
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_hal_amdgpu_hsa_cleanup_assert_success(
      iree_hsa_amd_memory_unlock_raw(data->libhsa, data->host_ptr));
  if (data->profile_allocation_id != 0) {
    iree_hal_profile_memory_event_t event =
        iree_hal_profile_memory_event_default();
    event.type = IREE_HAL_PROFILE_MEMORY_EVENT_TYPE_BUFFER_UNIMPORT;
    event.flags = IREE_HAL_PROFILE_MEMORY_EVENT_FLAG_EXTERNALLY_OWNED;
    event.allocation_id = data->profile_allocation_id;
    event.backing_id = (uint64_t)(uintptr_t)data->host_ptr;
    event.physical_device_ordinal = data->profile_physical_device_ordinal;
    event.memory_type = data->memory_type;
    event.buffer_usage = data->buffer_usage;
    event.length = data->length;
    event.alignment = 1;
    iree_hal_amdgpu_logical_device_record_profile_memory_event_for_session(
        data->profile_device, data->profile_session_id, &event);
  }
  if (data->caller_release_callback.fn) {
    data->caller_release_callback.fn(data->caller_release_callback.user_data,
                                     buffer);
  }
  iree_allocator_free(data->host_allocator, data);
  IREE_TRACE_ZONE_END(z0);
}

static void iree_hal_amdgpu_allocator_release_imported_device(
    void* user_data, iree_hal_buffer_t* buffer) {
  iree_hal_amdgpu_imported_device_release_data_t* data =
      (iree_hal_amdgpu_imported_device_release_data_t*)user_data;
  IREE_TRACE_ZONE_BEGIN(z0);

  if (data->profile_allocation_id != 0) {
    iree_hal_profile_memory_event_t event =
        iree_hal_profile_memory_event_default();
    event.type = IREE_HAL_PROFILE_MEMORY_EVENT_TYPE_BUFFER_UNIMPORT;
    event.flags = IREE_HAL_PROFILE_MEMORY_EVENT_FLAG_EXTERNALLY_OWNED;
    event.allocation_id = data->profile_allocation_id;
    event.backing_id = (uint64_t)(uintptr_t)data->device_ptr;
    event.physical_device_ordinal = data->profile_physical_device_ordinal;
    event.memory_type = data->memory_type;
    event.buffer_usage = data->buffer_usage;
    event.length = data->length;
    event.alignment = 1;
    iree_hal_amdgpu_logical_device_record_profile_memory_event_for_session(
        data->profile_device, data->profile_session_id, &event);
  }
  if (data->caller_release_callback.fn) {
    data->caller_release_callback.fn(data->caller_release_callback.user_data,
                                     buffer);
  }
  iree_allocator_free(data->host_allocator, data);
  IREE_TRACE_ZONE_END(z0);
}

static iree_status_t iree_hal_amdgpu_allocator_import_device_allocation(
    iree_hal_amdgpu_allocator_t* allocator,
    const iree_hal_buffer_params_t* params,
    const iree_hal_external_buffer_t* external_buffer,
    iree_hal_buffer_release_callback_t release_callback,
    iree_hal_buffer_t** out_buffer) {
  if (IREE_UNLIKELY(
          !iree_device_size_is_valid_alignment(params->min_alignment))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "requested AMDGPU import alignment %" PRIu64
                            " is not a power-of-two",
                            (uint64_t)params->min_alignment);
  }
  if (IREE_UNLIKELY(
          params->min_alignment != 0 &&
          (params->min_alignment > IREE_HOST_SIZE_MAX ||
           !iree_host_ptr_has_alignment(
               (void*)(uintptr_t)external_buffer->handle.device_allocation.ptr,
               (iree_host_size_t)params->min_alignment)))) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "device allocation import pointer does not satisfy requested AMDGPU "
        "alignment %" PRIu64,
        (uint64_t)params->min_alignment);
  }

  iree_hal_buffer_params_t compat_params = *params;
  iree_hal_amdgpu_allocator_placement_t memory_placement;
  if (!iree_hal_amdgpu_allocator_resolve_placement(allocator, &compat_params,
                                                   &memory_placement)) {
#if IREE_STATUS_MODE
    iree_bitfield_string_temp_t temp0, temp1;
    iree_string_view_t memory_type_str =
        iree_hal_memory_type_format(params->type, &temp0);
    iree_string_view_t usage_str =
        iree_hal_buffer_usage_format(params->usage, &temp1);
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "allocator cannot import a device allocation with the given "
        "parameters; memory_type=%.*s, usage=%.*s",
        (int)memory_type_str.size, memory_type_str.data, (int)usage_str.size,
        usage_str.data);
#else
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "allocator cannot import a device allocation with the given "
        "parameters");
#endif  // IREE_STATUS_MODE
  }
  (void)memory_placement;

  iree_hal_amdgpu_pointer_range_t pointer_range;
  IREE_RETURN_IF_ERROR(iree_hal_amdgpu_allocator_query_device_pointer_range(
      allocator, compat_params.type, external_buffer, &pointer_range));

  iree_hal_amdgpu_access_agent_list_t access_agents;
  IREE_RETURN_IF_ERROR(iree_hal_amdgpu_allocator_resolve_access_agents(
      allocator, compat_params.queue_affinity, &access_agents));
  IREE_RETURN_IF_ERROR(iree_hal_amdgpu_access_allow_agent_list(
      allocator->libhsa, &access_agents, pointer_range.agent_base));

  iree_hal_amdgpu_imported_device_release_data_t* release_data = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      allocator->host_allocator, sizeof(*release_data), (void**)&release_data));
  memset(release_data, 0, sizeof(*release_data));
  release_data->device_ptr =
      (void*)(uintptr_t)external_buffer->handle.device_allocation.ptr;
  release_data->length = external_buffer->size;
  release_data->memory_type = pointer_range.memory_type;
  release_data->buffer_usage = compat_params.usage;
  release_data->profile_physical_device_ordinal =
      pointer_range.physical_device_ordinal;
  release_data->host_allocator = allocator->host_allocator;
  release_data->caller_release_callback = release_callback;

  iree_hal_buffer_t* buffer = NULL;
  iree_hal_buffer_release_callback_t imported_release_callback = {
      .fn = iree_hal_amdgpu_allocator_release_imported_device,
      .user_data = release_data,
  };
  const iree_hal_buffer_placement_t placement = {
      .device = (iree_hal_device_t*)allocator->logical_device,
      .queue_affinity = compat_params.queue_affinity
                            ? compat_params.queue_affinity
                            : IREE_HAL_QUEUE_AFFINITY_ANY,
      .flags = IREE_HAL_BUFFER_PLACEMENT_FLAG_NONE,
  };
  iree_status_t status = iree_hal_amdgpu_buffer_create(
      allocator->libhsa, placement, pointer_range.memory_type,
      compat_params.access, compat_params.usage, external_buffer->size,
      external_buffer->size,
      (void*)(uintptr_t)external_buffer->handle.device_allocation.ptr,
      imported_release_callback, allocator->host_allocator, &buffer);

  if (iree_status_is_ok(status)) {
    iree_hal_amdgpu_allocator_record_device_buffer_import(
        allocator, pointer_range.memory_type, compat_params.usage,
        (void*)(uintptr_t)external_buffer->handle.device_allocation.ptr,
        external_buffer->size, pointer_range.physical_device_ordinal,
        release_data);
    *out_buffer = buffer;
  } else {
    iree_allocator_free(allocator->host_allocator, release_data);
    iree_hal_buffer_release(buffer);
  }
  return status;
}

static iree_status_t iree_hal_amdgpu_allocator_import_buffer(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator,
    const iree_hal_buffer_params_t* IREE_RESTRICT params,
    iree_hal_external_buffer_t* IREE_RESTRICT external_buffer,
    iree_hal_buffer_release_callback_t release_callback,
    iree_hal_buffer_t** IREE_RESTRICT out_buffer) {
  IREE_ASSERT_ARGUMENT(out_buffer);
  *out_buffer = NULL;
  iree_hal_amdgpu_allocator_t* allocator =
      iree_hal_amdgpu_allocator_cast(base_allocator);

  if (IREE_UNLIKELY(external_buffer->flags !=
                    IREE_HAL_EXTERNAL_BUFFER_FLAG_NONE)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unsupported AMDGPU external buffer flags: 0x%x",
                            external_buffer->flags);
  }

  switch (external_buffer->type) {
    case IREE_HAL_EXTERNAL_BUFFER_TYPE_HOST_ALLOCATION:
      break;
    case IREE_HAL_EXTERNAL_BUFFER_TYPE_DEVICE_ALLOCATION:
      return iree_hal_amdgpu_allocator_import_device_allocation(
          allocator, params, external_buffer, release_callback, out_buffer);
    case IREE_HAL_EXTERNAL_BUFFER_TYPE_OPAQUE_FD:
    case IREE_HAL_EXTERNAL_BUFFER_TYPE_OPAQUE_WIN32:
      return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                              "AMDGPU external buffer type not supported");
    default:
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "invalid AMDGPU external buffer type");
  }

  if (IREE_UNLIKELY(!external_buffer->handle.host_allocation.ptr)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "host allocation import requires a non-null ptr");
  }
  if (IREE_UNLIKELY(
          !iree_device_size_is_valid_alignment(params->min_alignment))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "requested AMDGPU import alignment %" PRIu64
                            " is not a power-of-two",
                            (uint64_t)params->min_alignment);
  }
  if (IREE_UNLIKELY(params->min_alignment != 0 &&
                    (params->min_alignment > IREE_HOST_SIZE_MAX ||
                     !iree_host_ptr_has_alignment(
                         external_buffer->handle.host_allocation.ptr,
                         (iree_host_size_t)params->min_alignment)))) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "host allocation import pointer does not satisfy requested AMDGPU "
        "alignment %" PRIu64,
        (uint64_t)params->min_alignment);
  }
  if (IREE_UNLIKELY(external_buffer->size == 0)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "host allocation import requires a non-zero size");
  }
  if (IREE_UNLIKELY(
          iree_all_bits_set(params->type, IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL))) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "unable to import host allocations as device-local memory");
  }

  iree_hal_buffer_params_t compat_params = *params;
  if (iree_any_bit_set(compat_params.type, IREE_HAL_MEMORY_TYPE_OPTIMAL)) {
    compat_params.type &= ~IREE_HAL_MEMORY_TYPE_OPTIMAL;
    compat_params.type |=
        IREE_HAL_MEMORY_TYPE_HOST_LOCAL | IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE;
  }
  if (!iree_all_bits_set(compat_params.type,
                         IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "host allocation import requires device-visible memory");
  }

  iree_device_size_t allocation_size = external_buffer->size;
  iree_hal_buffer_compatibility_t compatibility =
      iree_hal_amdgpu_allocator_query_buffer_compatibility(
          base_allocator, &compat_params, &allocation_size);
  if (!iree_all_bits_set(compatibility,
                         IREE_HAL_BUFFER_COMPATIBILITY_IMPORTABLE)) {
#if IREE_STATUS_MODE
    iree_bitfield_string_temp_t temp0, temp1, temp2;
    iree_string_view_t memory_type_str =
        iree_hal_memory_type_format(params->type, &temp0);
    iree_string_view_t usage_str =
        iree_hal_buffer_usage_format(params->usage, &temp1);
    iree_string_view_t compatibility_str =
        iree_hal_buffer_compatibility_format(compatibility, &temp2);
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "allocator cannot import a buffer with the given parameters; "
        "memory_type=%.*s, usage=%.*s, compatibility=%.*s",
        (int)memory_type_str.size, memory_type_str.data, (int)usage_str.size,
        usage_str.data, (int)compatibility_str.size, compatibility_str.data);
#else
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "allocator cannot import a buffer with the given parameters");
#endif  // IREE_STATUS_MODE
  }

  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, external_buffer->size);
  void* host_ptr = external_buffer->handle.host_allocation.ptr;
  void* agent_ptr = NULL;
  iree_hal_amdgpu_access_agent_list_t access_agents;
  iree_status_t status = iree_hal_amdgpu_allocator_resolve_access_agents(
      allocator, compat_params.queue_affinity, &access_agents);
  if (iree_status_is_ok(status)) {
    status = iree_hal_amdgpu_access_lock_host_allocation(
        allocator->libhsa, &access_agents, host_ptr, external_buffer->size,
        &agent_ptr);
  }

  iree_hal_amdgpu_imported_host_release_data_t* release_data = NULL;
  if (iree_status_is_ok(status)) {
    status =
        iree_allocator_malloc(allocator->host_allocator, sizeof(*release_data),
                              (void**)&release_data);
    if (iree_status_is_ok(status)) {
      memset(release_data, 0, sizeof(*release_data));
    }
  }

  iree_hal_buffer_t* buffer = NULL;
  if (iree_status_is_ok(status)) {
    release_data->libhsa = allocator->libhsa;
    release_data->host_ptr = host_ptr;
    release_data->length = external_buffer->size;
    release_data->memory_type = compat_params.type;
    release_data->buffer_usage = compat_params.usage;
    release_data->profile_physical_device_ordinal = UINT32_MAX;
    release_data->host_allocator = allocator->host_allocator;
    release_data->caller_release_callback = release_callback;
    iree_hal_buffer_release_callback_t imported_release_callback = {
        .fn = iree_hal_amdgpu_allocator_release_imported_host,
        .user_data = release_data,
    };
    const iree_hal_buffer_placement_t placement = {
        .device = (iree_hal_device_t*)allocator->logical_device,
        .queue_affinity = compat_params.queue_affinity
                              ? compat_params.queue_affinity
                              : IREE_HAL_QUEUE_AFFINITY_ANY,
        .flags = IREE_HAL_BUFFER_PLACEMENT_FLAG_NONE,
    };
    status = iree_hal_amdgpu_buffer_create(
        allocator->libhsa, placement, compat_params.type, compat_params.access,
        compat_params.usage, external_buffer->size, external_buffer->size,
        agent_ptr, imported_release_callback, allocator->host_allocator,
        &buffer);
  }

  if (iree_status_is_ok(status)) {
    iree_hal_amdgpu_allocator_record_buffer_import(
        allocator, compat_params, external_buffer, release_data);
    *out_buffer = buffer;
  } else {
    if (release_data) {
      iree_allocator_free(allocator->host_allocator, release_data);
    }
    if (agent_ptr) {
      status = iree_status_join(
          status,
          iree_hsa_amd_memory_unlock(IREE_LIBHSA(allocator->libhsa), host_ptr));
    }
    iree_hal_buffer_release(buffer);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

static iree_status_t iree_hal_amdgpu_allocator_export_buffer(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator,
    iree_hal_buffer_t* IREE_RESTRICT buffer,
    iree_hal_external_buffer_type_t requested_type,
    iree_hal_external_buffer_flags_t requested_flags,
    iree_hal_external_buffer_t* IREE_RESTRICT out_external_buffer) {
  (void)base_allocator;
  IREE_ASSERT_ARGUMENT(buffer);
  IREE_ASSERT_ARGUMENT(out_external_buffer);
  if (IREE_UNLIKELY(requested_flags != IREE_HAL_EXTERNAL_BUFFER_FLAG_NONE)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unsupported AMDGPU external buffer export flags: "
                            "0x%x",
                            requested_flags);
  }

  iree_hal_buffer_t* allocated_buffer =
      iree_hal_buffer_allocated_buffer(buffer);
  void* base_ptr = iree_hal_amdgpu_buffer_device_pointer(allocated_buffer);
  if (IREE_UNLIKELY(!base_ptr)) {
    return iree_make_status(
        IREE_STATUS_UNAVAILABLE,
        "AMDGPU buffer has no HSA allocation pointer to export");
  }
  const iree_device_size_t byte_offset = iree_hal_buffer_byte_offset(buffer);
  const iree_device_size_t byte_length = iree_hal_buffer_byte_length(buffer);
  void* view_ptr = (uint8_t*)base_ptr + byte_offset;

  memset(out_external_buffer, 0, sizeof(*out_external_buffer));
  out_external_buffer->flags = requested_flags;
  out_external_buffer->type = requested_type;
  out_external_buffer->size = byte_length;

  switch (requested_type) {
    case IREE_HAL_EXTERNAL_BUFFER_TYPE_DEVICE_ALLOCATION: {
      if (IREE_UNLIKELY(
              !iree_all_bits_set(iree_hal_buffer_memory_type(buffer),
                                 IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL))) {
        return iree_make_status(
            IREE_STATUS_UNAVAILABLE,
            "AMDGPU buffer memory type is not supported for export as an "
            "external device allocation");
      }
      out_external_buffer->handle.device_allocation.ptr =
          (uint64_t)(uintptr_t)view_ptr;
      return iree_ok_status();
    }

    case IREE_HAL_EXTERNAL_BUFFER_TYPE_HOST_ALLOCATION: {
      if (IREE_UNLIKELY(!iree_all_bits_set(iree_hal_buffer_memory_type(buffer),
                                           IREE_HAL_MEMORY_TYPE_HOST_LOCAL))) {
        return iree_make_status(
            IREE_STATUS_UNAVAILABLE,
            "AMDGPU buffer memory type is not supported for export as an "
            "external host allocation");
      }
      out_external_buffer->handle.host_allocation.ptr = view_ptr;
      return iree_ok_status();
    }

    case IREE_HAL_EXTERNAL_BUFFER_TYPE_OPAQUE_FD:
    case IREE_HAL_EXTERNAL_BUFFER_TYPE_OPAQUE_WIN32:
      return iree_make_status(
          IREE_STATUS_UNAVAILABLE,
          "AMDGPU buffer export does not support the requested external buffer "
          "type");

    default:
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "invalid AMDGPU external buffer export type");
  }
}

static bool iree_hal_amdgpu_allocator_supports_virtual_memory(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator) {
  (void)base_allocator;
  return true;
}

static iree_device_size_t iree_hal_amdgpu_allocator_max_granule(
    iree_device_size_t lhs, iree_device_size_t rhs) {
  return lhs > rhs ? lhs : rhs;
}

static iree_status_t
iree_hal_amdgpu_allocator_resolve_virtual_memory_reservation_granule(
    iree_hal_amdgpu_allocator_t* allocator,
    iree_hal_queue_affinity_t queue_affinity,
    iree_hal_queue_affinity_t* out_queue_affinity,
    iree_device_size_t* out_virtual_memory_granule) {
  if (!queue_affinity) queue_affinity = IREE_HAL_QUEUE_AFFINITY_ANY;

  const iree_hal_amdgpu_queue_affinity_domain_t domain =
      iree_hal_amdgpu_allocator_queue_affinity_domain(allocator);
  iree_hal_amdgpu_queue_affinity_physical_device_set_t physical_device_set;
  IREE_RETURN_IF_ERROR(iree_hal_amdgpu_queue_affinity_select_physical_devices(
      domain, queue_affinity, &physical_device_set));
  *out_queue_affinity = physical_device_set.queue_affinity;
  iree_device_size_t virtual_memory_granule = 0;
  for (iree_host_size_t device_ordinal = 0;
       device_ordinal < domain.physical_device_count; ++device_ordinal) {
    if (!iree_all_bits_set(physical_device_set.physical_device_mask,
                           ((uint64_t)1) << device_ordinal)) {
      continue;
    }
    const iree_hal_amdgpu_allocator_memory_pool_t* device_coarse =
        &allocator->memory_pools.device_coarse[device_ordinal];
    if (device_coarse->memory_pool.handle) {
      virtual_memory_granule = iree_hal_amdgpu_allocator_max_granule(
          virtual_memory_granule, device_coarse->virtual_memory_granule);
    }
    const iree_hal_amdgpu_allocator_memory_pool_t* device_fine =
        &allocator->memory_pools.device_fine[device_ordinal];
    if (device_fine->memory_pool.handle) {
      virtual_memory_granule = iree_hal_amdgpu_allocator_max_granule(
          virtual_memory_granule, device_fine->virtual_memory_granule);
    }
    const iree_hal_amdgpu_allocator_memory_pool_t* host_fine =
        &allocator->memory_pools.host_fine[device_ordinal];
    if (host_fine->memory_pool.handle) {
      virtual_memory_granule = iree_hal_amdgpu_allocator_max_granule(
          virtual_memory_granule, host_fine->virtual_memory_granule);
    }
  }
  if (virtual_memory_granule == 0) {
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "AMDGPU virtual memory granule is unavailable");
  }

  *out_virtual_memory_granule = virtual_memory_granule;
  return iree_ok_status();
}

static iree_status_t iree_hal_amdgpu_allocator_validate_virtual_memory_range(
    iree_device_size_t offset, iree_device_size_t size,
    iree_device_size_t capacity, iree_device_size_t granule,
    const char* range_name) {
  if (size == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "AMDGPU %s range must be non-zero", range_name);
  }
  if (!iree_device_size_has_alignment(offset, granule) ||
      !iree_device_size_has_alignment(size, granule)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "AMDGPU %s range offset %" PRIu64 " and size %" PRIu64
        " must be aligned to virtual memory granule %" PRIu64,
        range_name, (uint64_t)offset, (uint64_t)size, (uint64_t)granule);
  }
  iree_device_size_t range_end = 0;
  if (!iree_device_size_checked_add(offset, size, &range_end) ||
      range_end > capacity) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "AMDGPU %s range [%" PRIu64 ", %" PRIu64 ") exceeds capacity %" PRIu64,
        range_name, (uint64_t)offset, (uint64_t)range_end, (uint64_t)capacity);
  }
  if (size > (iree_device_size_t)SIZE_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "AMDGPU %s range size %" PRIu64
                            " exceeds HSA size_t capacity",
                            range_name, (uint64_t)size);
  }
  return iree_ok_status();
}

static iree_status_t
iree_hal_amdgpu_allocator_validate_virtual_memory_advice_range(
    iree_device_size_t offset, iree_device_size_t size,
    iree_device_size_t capacity) {
  iree_device_size_t range_end = 0;
  if (!iree_device_size_checked_add(offset, size, &range_end) ||
      range_end > capacity) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "AMDGPU virtual memory advice range [%" PRIu64
                            ", %" PRIu64 ") exceeds reservation size %" PRIu64,
                            (uint64_t)offset, (uint64_t)range_end,
                            (uint64_t)capacity);
  }
  return iree_ok_status();
}

static iree_status_t iree_hal_amdgpu_allocator_translate_vmem_memory_type(
    iree_hal_memory_type_t memory_type,
    hsa_amd_memory_type_t* out_hsa_memory_type) {
  if (iree_all_bits_set(memory_type, IREE_HAL_MEMORY_TYPE_HOST_LOCAL)) {
    *out_hsa_memory_type = MEMORY_TYPE_PINNED;
    return iree_ok_status();
  }
  *out_hsa_memory_type = MEMORY_TYPE_NONE;
  return iree_ok_status();
}

static iree_status_t iree_hal_amdgpu_allocator_translate_memory_protection(
    iree_hal_memory_protection_t protection,
    hsa_access_permission_t* out_permission) {
  switch (protection) {
    case IREE_HAL_MEMORY_PROTECTION_NONE:
      *out_permission = HSA_ACCESS_PERMISSION_NONE;
      return iree_ok_status();
    case IREE_HAL_MEMORY_PROTECTION_READ:
      *out_permission = HSA_ACCESS_PERMISSION_RO;
      return iree_ok_status();
    case IREE_HAL_MEMORY_PROTECTION_WRITE:
      *out_permission = HSA_ACCESS_PERMISSION_WO;
      return iree_ok_status();
    case IREE_HAL_MEMORY_PROTECTION_READ_WRITE:
      *out_permission = HSA_ACCESS_PERMISSION_RW;
      return iree_ok_status();
    default:
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "unsupported AMDGPU virtual memory protection "
                              "flags: 0x%" PRIx64,
                              protection);
  }
}

static iree_status_t iree_hal_amdgpu_allocator_populate_memory_access_descs(
    iree_hal_amdgpu_allocator_t* allocator,
    iree_hal_queue_affinity_t queue_affinity,
    hsa_access_permission_t permission,
    hsa_amd_memory_access_desc_t* access_descs,
    iree_host_size_t* out_access_desc_count) {
  if (!queue_affinity) queue_affinity = IREE_HAL_QUEUE_AFFINITY_ANY;
  iree_hal_amdgpu_access_agent_list_t access_agents;
  IREE_RETURN_IF_ERROR(iree_hal_amdgpu_allocator_resolve_access_agents(
      allocator, queue_affinity, &access_agents));

  for (uint32_t i = 0; i < access_agents.count; ++i) {
    access_descs[i] = (hsa_amd_memory_access_desc_t){
        .agent_handle = access_agents.values[i],
        .permissions = permission,
    };
  }
  *out_access_desc_count = access_agents.count;
  return iree_ok_status();
}

static void iree_hal_amdgpu_allocator_release_virtual_buffer(
    void* user_data, iree_hal_buffer_t* buffer) {
  iree_hal_amdgpu_virtual_buffer_release_data_t* data =
      (iree_hal_amdgpu_virtual_buffer_release_data_t*)user_data;
  IREE_TRACE_ZONE_BEGIN(z0);
  (void)buffer;

  if (data->base_ptr) {
    iree_hal_amdgpu_hsa_cleanup_assert_success(
        iree_hsa_amd_vmem_address_free_raw(data->libhsa, data->base_ptr,
                                           (size_t)data->reservation_size));
  }
  iree_allocator_free(data->host_allocator, data);

  IREE_TRACE_ZONE_END(z0);
}

static iree_status_t iree_hal_amdgpu_allocator_require_virtual_buffer(
    iree_hal_amdgpu_allocator_t* allocator, iree_hal_buffer_t* virtual_buffer,
    iree_hal_amdgpu_virtual_buffer_release_data_t** out_release_data) {
  void* user_data = NULL;
  if (!iree_hal_amdgpu_buffer_matches_release_callback(
          virtual_buffer, iree_hal_amdgpu_allocator_release_virtual_buffer,
          &user_data)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "AMDGPU virtual memory operation requires a "
                            "virtual memory reservation buffer");
  }
  iree_hal_amdgpu_virtual_buffer_release_data_t* release_data =
      (iree_hal_amdgpu_virtual_buffer_release_data_t*)user_data;
  if (release_data->owner_allocator != allocator) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "AMDGPU virtual memory reservation belongs to a "
                            "different allocator");
  }
  *out_release_data = release_data;
  return iree_ok_status();
}

static iree_status_t iree_hal_amdgpu_allocator_virtual_memory_query_granularity(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator,
    iree_hal_buffer_params_t params,
    iree_device_size_t* IREE_RESTRICT out_minimum_page_size,
    iree_device_size_t* IREE_RESTRICT out_recommended_page_size) {
  *out_minimum_page_size = 0;
  *out_recommended_page_size = 0;
  iree_hal_amdgpu_allocator_t* allocator =
      iree_hal_amdgpu_allocator_cast(base_allocator);
  iree_hal_buffer_params_canonicalize(&params);

  iree_hal_queue_affinity_t resolved_queue_affinity = 0;
  iree_device_size_t reservation_granule = 0;
  IREE_RETURN_IF_ERROR(
      iree_hal_amdgpu_allocator_resolve_virtual_memory_reservation_granule(
          allocator, params.queue_affinity, &resolved_queue_affinity,
          &reservation_granule));
  params.queue_affinity = resolved_queue_affinity;

  iree_hal_amdgpu_allocator_placement_t memory_placement;
  if (!iree_hal_amdgpu_allocator_resolve_placement(allocator, &params,
                                                   &memory_placement)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "allocator cannot query AMDGPU virtual memory "
                            "granularity for the given parameters");
  }
  const iree_device_size_t virtual_memory_granule =
      iree_hal_amdgpu_allocator_max_granule(
          reservation_granule,
          memory_placement.memory_pool->virtual_memory_granule);
  if (!iree_device_size_is_valid_alignment(params.min_alignment) ||
      params.min_alignment > virtual_memory_granule) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "requested AMDGPU virtual memory alignment %" PRIu64
                            " exceeds HSA virtual memory granule %" PRIu64,
                            (uint64_t)params.min_alignment,
                            (uint64_t)virtual_memory_granule);
  }

  *out_minimum_page_size = virtual_memory_granule;
  *out_recommended_page_size = virtual_memory_granule;
  return iree_ok_status();
}

static iree_status_t iree_hal_amdgpu_allocator_virtual_memory_reserve(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator,
    iree_hal_queue_affinity_t queue_affinity, iree_device_size_t size,
    iree_hal_buffer_t** IREE_RESTRICT out_virtual_buffer) {
  *out_virtual_buffer = NULL;
  iree_hal_amdgpu_allocator_t* allocator =
      iree_hal_amdgpu_allocator_cast(base_allocator);

  iree_hal_queue_affinity_t resolved_queue_affinity = 0;
  iree_device_size_t virtual_memory_granule = 0;
  IREE_RETURN_IF_ERROR(
      iree_hal_amdgpu_allocator_resolve_virtual_memory_reservation_granule(
          allocator, queue_affinity, &resolved_queue_affinity,
          &virtual_memory_granule));
  IREE_RETURN_IF_ERROR(iree_hal_amdgpu_allocator_validate_virtual_memory_range(
      /*offset=*/0, size, size, virtual_memory_granule, "virtual reservation"));

  void* base_ptr = NULL;
  iree_status_t status = iree_hsa_amd_vmem_address_reserve_align(
      IREE_LIBHSA(allocator->libhsa), &base_ptr, (size_t)size, /*address=*/0,
      virtual_memory_granule, /*flags=*/0);

  iree_hal_amdgpu_virtual_buffer_release_data_t* release_data = NULL;
  if (iree_status_is_ok(status)) {
    status =
        iree_allocator_malloc(allocator->host_allocator, sizeof(*release_data),
                              (void**)&release_data);
  }
  if (iree_status_is_ok(status)) {
    memset(release_data, 0, sizeof(*release_data));
    release_data->owner_allocator = allocator;
    release_data->libhsa = allocator->libhsa;
    release_data->base_ptr = base_ptr;
    release_data->reservation_size = size;
    release_data->virtual_memory_granule = virtual_memory_granule;
    release_data->host_allocator = allocator->host_allocator;
  }

  iree_hal_buffer_t* virtual_buffer = NULL;
  if (iree_status_is_ok(status)) {
    const iree_hal_buffer_placement_t placement = {
        .device = (iree_hal_device_t*)allocator->logical_device,
        .queue_affinity = resolved_queue_affinity ? resolved_queue_affinity
                                                  : IREE_HAL_QUEUE_AFFINITY_ANY,
        .flags = IREE_HAL_BUFFER_PLACEMENT_FLAG_NONE,
    };
    const iree_hal_buffer_release_callback_t release_callback = {
        .fn = iree_hal_amdgpu_allocator_release_virtual_buffer,
        .user_data = release_data,
    };
    status = iree_hal_amdgpu_buffer_create(
        allocator->libhsa, placement, IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL,
        IREE_HAL_MEMORY_ACCESS_ALL,
        IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_DISPATCH, size,
        size, base_ptr, release_callback, allocator->host_allocator,
        &virtual_buffer);
  }

  if (iree_status_is_ok(status)) {
    *out_virtual_buffer = virtual_buffer;
  } else {
    iree_hal_buffer_release(virtual_buffer);
    if (!virtual_buffer) {
      if (base_ptr) {
        status = iree_status_join(status, iree_hsa_amd_vmem_address_free(
                                              IREE_LIBHSA(allocator->libhsa),
                                              base_ptr, (size_t)size));
      }
      iree_allocator_free(allocator->host_allocator, release_data);
    }
  }
  return status;
}

static iree_status_t iree_hal_amdgpu_allocator_virtual_memory_release(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator,
    iree_hal_buffer_t* IREE_RESTRICT virtual_buffer) {
  iree_hal_amdgpu_allocator_t* allocator =
      iree_hal_amdgpu_allocator_cast(base_allocator);
  iree_hal_amdgpu_virtual_buffer_release_data_t* release_data = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_amdgpu_allocator_require_virtual_buffer(
      allocator, virtual_buffer, &release_data));
  (void)release_data;

  iree_slim_mutex_lock(&allocator->virtual_memory_mutex);
  iree_status_t status = iree_ok_status();
  if (iree_hal_amdgpu_allocator_has_virtual_memory_mappings_locked(
          allocator, virtual_buffer)) {
    status = iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "AMDGPU virtual memory reservations must be fully unmapped before "
        "release");
  } else {
    iree_hal_buffer_destroy(virtual_buffer);
  }
  iree_slim_mutex_unlock(&allocator->virtual_memory_mutex);
  return status;
}

static iree_status_t iree_hal_amdgpu_allocator_physical_memory_allocate(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator,
    iree_hal_buffer_params_t params, iree_device_size_t size,
    iree_allocator_t host_allocator,
    iree_hal_physical_memory_t** IREE_RESTRICT out_physical_memory) {
  *out_physical_memory = NULL;
  iree_hal_amdgpu_allocator_t* allocator =
      iree_hal_amdgpu_allocator_cast(base_allocator);
  if (size == 0) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "AMDGPU physical memory allocations must be non-zero");
  }
  if (size > (iree_device_size_t)SIZE_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "AMDGPU physical memory allocation size %" PRIu64
                            " exceeds HSA size_t capacity",
                            (uint64_t)size);
  }

  iree_hal_buffer_params_canonicalize(&params);
  iree_hal_amdgpu_allocator_placement_t memory_placement;
  if (!iree_hal_amdgpu_allocator_resolve_placement(allocator, &params,
                                                   &memory_placement)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "allocator cannot allocate AMDGPU physical memory "
                            "with the given parameters");
  }
  if (!iree_device_size_is_valid_alignment(params.min_alignment) ||
      params.min_alignment >
          memory_placement.memory_pool->virtual_memory_granule) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "requested AMDGPU physical memory alignment %" PRIu64
        " exceeds HSA virtual memory granule %" PRIu64,
        (uint64_t)params.min_alignment,
        (uint64_t)memory_placement.memory_pool->virtual_memory_granule);
  }
  IREE_RETURN_IF_ERROR(iree_hal_amdgpu_allocator_validate_virtual_memory_range(
      /*offset=*/0, size, size,
      memory_placement.memory_pool->virtual_memory_granule,
      "physical allocation"));
  if (size > memory_placement.memory_pool->max_allocation_size) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "AMDGPU physical memory allocation size %" PRIu64
        " exceeds HSA memory pool max allocation size %" PRIu64,
        (uint64_t)size,
        (uint64_t)memory_placement.memory_pool->max_allocation_size);
  }

  hsa_amd_memory_type_t hsa_memory_type = MEMORY_TYPE_NONE;
  IREE_RETURN_IF_ERROR(iree_hal_amdgpu_allocator_translate_vmem_memory_type(
      memory_placement.memory_type, &hsa_memory_type));

  iree_hal_physical_memory_t* physical_memory = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      host_allocator, sizeof(*physical_memory), (void**)&physical_memory));
  memset(physical_memory, 0, sizeof(*physical_memory));
  physical_memory->host_allocator = host_allocator;
  physical_memory->owner_allocator = allocator;
  physical_memory->allocation_size = size;
  physical_memory->virtual_memory_granule =
      memory_placement.memory_pool->virtual_memory_granule;
  physical_memory->memory_type = memory_placement.memory_type;

  iree_status_t status = iree_hsa_amd_vmem_handle_create(
      IREE_LIBHSA(allocator->libhsa), memory_placement.memory_pool->memory_pool,
      (size_t)size, hsa_memory_type, /*flags=*/0,
      &physical_memory->memory_handle);
  if (iree_status_is_ok(status)) {
    IREE_STATISTICS(iree_hal_allocator_statistics_record_alloc(
        &allocator->statistics, physical_memory->memory_type,
        physical_memory->allocation_size));
    *out_physical_memory = physical_memory;
  } else {
    iree_allocator_free(host_allocator, physical_memory);
  }
  return status;
}

static iree_status_t iree_hal_amdgpu_allocator_physical_memory_free(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator,
    iree_hal_physical_memory_t* IREE_RESTRICT physical_memory) {
  iree_hal_amdgpu_allocator_t* allocator =
      iree_hal_amdgpu_allocator_cast(base_allocator);
  if (physical_memory->owner_allocator != allocator) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "AMDGPU physical memory allocation belongs to a "
                            "different allocator");
  }

  iree_slim_mutex_lock(&allocator->virtual_memory_mutex);
  iree_status_t status = iree_ok_status();
  if (physical_memory->mapped_size != 0) {
    status = iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "AMDGPU physical memory allocation still has %" PRIu64 " mapped bytes",
        (uint64_t)physical_memory->mapped_size);
  } else {
    status = iree_hsa_amd_vmem_handle_release(IREE_LIBHSA(allocator->libhsa),
                                              physical_memory->memory_handle);
    if (iree_status_is_ok(status)) {
      IREE_STATISTICS(iree_hal_allocator_statistics_record_free(
          &allocator->statistics, physical_memory->memory_type,
          physical_memory->allocation_size));
      iree_allocator_t host_allocator = physical_memory->host_allocator;
      iree_allocator_free(host_allocator, physical_memory);
    }
  }
  iree_slim_mutex_unlock(&allocator->virtual_memory_mutex);
  return status;
}

static iree_status_t iree_hal_amdgpu_allocator_virtual_memory_map(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator,
    iree_hal_buffer_t* IREE_RESTRICT virtual_buffer,
    iree_device_size_t virtual_offset,
    iree_hal_physical_memory_t* IREE_RESTRICT physical_memory,
    iree_device_size_t physical_offset, iree_device_size_t size) {
  iree_hal_amdgpu_allocator_t* allocator =
      iree_hal_amdgpu_allocator_cast(base_allocator);
  iree_hal_amdgpu_virtual_buffer_release_data_t* release_data = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_amdgpu_allocator_require_virtual_buffer(
      allocator, virtual_buffer, &release_data));
  if (physical_memory->owner_allocator != allocator) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "AMDGPU physical memory allocation belongs to a "
                            "different allocator");
  }

  const iree_device_size_t virtual_memory_granule =
      iree_hal_amdgpu_allocator_max_granule(
          release_data->virtual_memory_granule,
          physical_memory->virtual_memory_granule);
  IREE_RETURN_IF_ERROR(iree_hal_amdgpu_allocator_validate_virtual_memory_range(
      virtual_offset, size, release_data->reservation_size,
      virtual_memory_granule, "virtual map"));
  IREE_RETURN_IF_ERROR(iree_hal_amdgpu_allocator_validate_virtual_memory_range(
      physical_offset, size, physical_memory->allocation_size,
      physical_memory->virtual_memory_granule, "physical map"));
  if (physical_offset > (iree_device_size_t)SIZE_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "AMDGPU physical memory map offset %" PRIu64
                            " exceeds HSA size_t capacity",
                            (uint64_t)physical_offset);
  }

  iree_hal_amdgpu_allocator_virtual_memory_mapping_t* mapping = NULL;
  IREE_RETURN_IF_ERROR(
      iree_hal_amdgpu_allocator_allocate_virtual_memory_mapping(
          allocator, virtual_buffer, virtual_offset, physical_memory,
          physical_offset, size, &mapping));

  void* mapped_base_ptr = (uint8_t*)release_data->base_ptr + virtual_offset;
  iree_slim_mutex_lock(&allocator->virtual_memory_mutex);
  iree_status_t status =
      iree_hal_amdgpu_allocator_validate_virtual_memory_range_unmapped_locked(
          allocator, virtual_buffer, virtual_offset, size);
  if (iree_status_is_ok(status)) {
    status = iree_hsa_amd_vmem_map(
        IREE_LIBHSA(allocator->libhsa), mapped_base_ptr, (size_t)size,
        (size_t)physical_offset, physical_memory->memory_handle, /*flags=*/0);
  }
  if (iree_status_is_ok(status)) {
    iree_hal_amdgpu_allocator_insert_virtual_memory_mapping_locked(allocator,
                                                                   mapping);
    mapping = NULL;
  }
  iree_slim_mutex_unlock(&allocator->virtual_memory_mutex);
  iree_allocator_free(allocator->host_allocator, mapping);
  return status;
}

static iree_status_t iree_hal_amdgpu_allocator_virtual_memory_unmap(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator,
    iree_hal_buffer_t* IREE_RESTRICT virtual_buffer,
    iree_device_size_t virtual_offset, iree_device_size_t size) {
  iree_hal_amdgpu_allocator_t* allocator =
      iree_hal_amdgpu_allocator_cast(base_allocator);
  iree_hal_amdgpu_virtual_buffer_release_data_t* release_data = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_amdgpu_allocator_require_virtual_buffer(
      allocator, virtual_buffer, &release_data));
  IREE_RETURN_IF_ERROR(iree_hal_amdgpu_allocator_validate_virtual_memory_range(
      virtual_offset, size, release_data->reservation_size,
      release_data->virtual_memory_granule, "virtual unmap"));

  iree_hal_amdgpu_allocator_virtual_memory_mapping_t* split_tail_mapping = NULL;
  IREE_RETURN_IF_ERROR(
      iree_hal_amdgpu_allocator_allocate_virtual_memory_mapping(
          allocator, virtual_buffer, virtual_offset, /*physical_memory=*/NULL,
          /*physical_offset=*/0, size, &split_tail_mapping));

  void* mapped_base_ptr = (uint8_t*)release_data->base_ptr + virtual_offset;
  iree_slim_mutex_lock(&allocator->virtual_memory_mutex);
  iree_status_t status =
      iree_hal_amdgpu_allocator_validate_virtual_memory_range_mapped_locked(
          allocator, virtual_buffer, virtual_offset, size);
  if (iree_status_is_ok(status)) {
    status = iree_hsa_amd_vmem_unmap(IREE_LIBHSA(allocator->libhsa),
                                     mapped_base_ptr, (size_t)size);
  }
  bool split_tail_mapping_used = false;
  if (iree_status_is_ok(status)) {
    iree_hal_amdgpu_allocator_unmap_virtual_memory_range_locked(
        allocator, virtual_buffer, virtual_offset, size, split_tail_mapping,
        &split_tail_mapping_used);
  }
  iree_slim_mutex_unlock(&allocator->virtual_memory_mutex);
  if (!split_tail_mapping_used) {
    iree_allocator_free(allocator->host_allocator, split_tail_mapping);
  }
  return status;
}

static iree_status_t iree_hal_amdgpu_allocator_virtual_memory_protect(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator,
    iree_hal_buffer_t* IREE_RESTRICT virtual_buffer,
    iree_device_size_t virtual_offset, iree_device_size_t size,
    iree_hal_queue_affinity_t queue_affinity,
    iree_hal_memory_protection_t protection) {
  iree_hal_amdgpu_allocator_t* allocator =
      iree_hal_amdgpu_allocator_cast(base_allocator);
  iree_hal_amdgpu_virtual_buffer_release_data_t* release_data = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_amdgpu_allocator_require_virtual_buffer(
      allocator, virtual_buffer, &release_data));
  IREE_RETURN_IF_ERROR(iree_hal_amdgpu_allocator_validate_virtual_memory_range(
      virtual_offset, size, release_data->reservation_size,
      release_data->virtual_memory_granule, "virtual protect"));

  hsa_access_permission_t permission = HSA_ACCESS_PERMISSION_NONE;
  IREE_RETURN_IF_ERROR(iree_hal_amdgpu_allocator_translate_memory_protection(
      protection, &permission));
  hsa_amd_memory_access_desc_t access_descs[IREE_HAL_AMDGPU_MAX_CPU_AGENT +
                                            IREE_HAL_AMDGPU_MAX_GPU_AGENT];
  iree_host_size_t access_desc_count = 0;
  IREE_RETURN_IF_ERROR(iree_hal_amdgpu_allocator_populate_memory_access_descs(
      allocator, queue_affinity, permission, access_descs, &access_desc_count));

  iree_slim_mutex_lock(&allocator->virtual_memory_mutex);
  iree_status_t status =
      iree_hal_amdgpu_allocator_validate_virtual_memory_range_mapped_locked(
          allocator, virtual_buffer, virtual_offset, size);
  if (iree_status_is_ok(status)) {
    status = iree_hal_amdgpu_allocator_protect_virtual_memory_range_locked(
        allocator, release_data, virtual_buffer, virtual_offset, size,
        access_descs, access_desc_count);
  }
  iree_slim_mutex_unlock(&allocator->virtual_memory_mutex);
  return status;
}

static iree_status_t iree_hal_amdgpu_allocator_virtual_memory_advise(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator,
    iree_hal_buffer_t* IREE_RESTRICT virtual_buffer,
    iree_device_size_t virtual_offset, iree_device_size_t size,
    iree_hal_queue_affinity_t queue_affinity, iree_hal_memory_advice_t advice) {
  iree_hal_amdgpu_allocator_t* allocator =
      iree_hal_amdgpu_allocator_cast(base_allocator);
  iree_hal_amdgpu_virtual_buffer_release_data_t* release_data = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_amdgpu_allocator_require_virtual_buffer(
      allocator, virtual_buffer, &release_data));
  IREE_RETURN_IF_ERROR(
      iree_hal_amdgpu_allocator_validate_virtual_memory_advice_range(
          virtual_offset, size, release_data->reservation_size));
  (void)queue_affinity;
  (void)advice;
  return iree_ok_status();
}

static const iree_hal_allocator_vtable_t iree_hal_amdgpu_allocator_vtable = {
    .destroy = iree_hal_amdgpu_allocator_destroy,
    .host_allocator = iree_hal_amdgpu_allocator_host_allocator,
    .trim = iree_hal_amdgpu_allocator_trim,
    .query_statistics = iree_hal_amdgpu_allocator_query_statistics,
    .query_memory_heaps = iree_hal_amdgpu_allocator_query_memory_heaps,
    .query_buffer_compatibility =
        iree_hal_amdgpu_allocator_query_buffer_compatibility,
    .allocate_buffer = iree_hal_amdgpu_allocator_allocate_buffer,
    .deallocate_buffer = iree_hal_amdgpu_allocator_deallocate_buffer,
    .import_buffer = iree_hal_amdgpu_allocator_import_buffer,
    .export_buffer = iree_hal_amdgpu_allocator_export_buffer,
    .supports_virtual_memory =
        iree_hal_amdgpu_allocator_supports_virtual_memory,
    .virtual_memory_query_granularity =
        iree_hal_amdgpu_allocator_virtual_memory_query_granularity,
    .virtual_memory_reserve = iree_hal_amdgpu_allocator_virtual_memory_reserve,
    .virtual_memory_release = iree_hal_amdgpu_allocator_virtual_memory_release,
    .physical_memory_allocate =
        iree_hal_amdgpu_allocator_physical_memory_allocate,
    .physical_memory_free = iree_hal_amdgpu_allocator_physical_memory_free,
    .virtual_memory_map = iree_hal_amdgpu_allocator_virtual_memory_map,
    .virtual_memory_unmap = iree_hal_amdgpu_allocator_virtual_memory_unmap,
    .virtual_memory_protect = iree_hal_amdgpu_allocator_virtual_memory_protect,
    .virtual_memory_advise = iree_hal_amdgpu_allocator_virtual_memory_advise,
};
