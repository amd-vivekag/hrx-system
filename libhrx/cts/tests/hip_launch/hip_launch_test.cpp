// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0
//
// HIP compatibility-layer launch tests.
//
// These tests drive the HIP shim (libamdhip64.so) directly, loaded through the
// CTS --hip-library flag, and validate that kernel arguments passed via the
// HIP_LAUNCH_PARAM ("extra") buffer are correctly resolved for the dynamic
// launch entry points:
//   * hipModuleLaunchKernel
//   * hipGraphAddKernelNode
//   * hipGraphKernelNodeSetParams
//   * hipGraphExecKernelNodeSetParams
//
// Each path packs a kernel-argument struct into an "extra" buffer for a
// module-loaded kernel that has reflected pointer bindings. A regression in the
// shim (unconditionally flagging the extra buffer as PRE_PACKED) causes the
// device pointers to be passed through unresolved, so the kernel writes to an
// invalid address and the observable output is never updated. The fix gates the
// PRE_PACKED flag on the absence of binding metadata; with it applied all four
// paths produce out[0] == 107 (in[0] == 7, + 100).
//
// The static hipLaunchKernelGGL path is intentionally not covered here: it
// requires the test itself to be compiled by hipcc as a fat binary that
// registers kernels via __hipRegisterFunction, which does not fit this build.
// That path was fixed separately (see issue #120).

#include <dlfcn.h>

#include <catch2/catch_test_macros.hpp>
#include <string>
#include <vector>

#include "binding/hip/api.h"
#include "hrx_test_fixture.hpp"
#include "libhrx/cts/hip_launch_test_kernels.h"

namespace {

// Function pointers resolved from the HIP shim under test. Only the subset of
// the HIP API needed by these tests is loaded.
struct HipApi {
  bool valid = false;

#define HRX_HIP_FN(name) decltype(&::name) name = nullptr
  HRX_HIP_FN(hipGetDeviceCount);
  HRX_HIP_FN(hipGetDeviceProperties);
  HRX_HIP_FN(hipMalloc);
  HRX_HIP_FN(hipFree);
  HRX_HIP_FN(hipMemset);
  HRX_HIP_FN(hipMemcpy);
  HRX_HIP_FN(hipDeviceSynchronize);
  HRX_HIP_FN(hipModuleLoadData);
  HRX_HIP_FN(hipModuleUnload);
  HRX_HIP_FN(hipModuleGetFunction);
  HRX_HIP_FN(hipModuleLaunchKernel);
  HRX_HIP_FN(hipGraphCreate);
  HRX_HIP_FN(hipGraphAddKernelNode);
  HRX_HIP_FN(hipGraphInstantiate);
  HRX_HIP_FN(hipGraphLaunch);
  HRX_HIP_FN(hipGraphKernelNodeSetParams);
  HRX_HIP_FN(hipGraphExecKernelNodeSetParams);
  HRX_HIP_FN(hipGraphExecDestroy);
  HRX_HIP_FN(hipGraphDestroy);
#undef HRX_HIP_FN
};

const HipApi& load_hip_api() {
  static HipApi api = [] {
    HipApi a;
    if (g_test_hip_library_path.empty()) {
      return a;
    }
    void* handle =
        dlopen(g_test_hip_library_path.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (!handle) {
      return a;
    }
    bool ok = true;
    auto load = [&](const char* name) -> void* {
      void* sym = dlsym(handle, name);
      if (!sym) ok = false;
      return sym;
    };
#define HRX_HIP_LOAD(name) \
  a.name = reinterpret_cast<decltype(a.name)>(load(#name))
    HRX_HIP_LOAD(hipGetDeviceCount);
    HRX_HIP_LOAD(hipGetDeviceProperties);
    HRX_HIP_LOAD(hipMalloc);
    HRX_HIP_LOAD(hipFree);
    HRX_HIP_LOAD(hipMemset);
    HRX_HIP_LOAD(hipMemcpy);
    HRX_HIP_LOAD(hipDeviceSynchronize);
    HRX_HIP_LOAD(hipModuleLoadData);
    HRX_HIP_LOAD(hipModuleUnload);
    HRX_HIP_LOAD(hipModuleGetFunction);
    HRX_HIP_LOAD(hipModuleLaunchKernel);
    HRX_HIP_LOAD(hipGraphCreate);
    HRX_HIP_LOAD(hipGraphAddKernelNode);
    HRX_HIP_LOAD(hipGraphInstantiate);
    HRX_HIP_LOAD(hipGraphLaunch);
    HRX_HIP_LOAD(hipGraphKernelNodeSetParams);
    HRX_HIP_LOAD(hipGraphExecKernelNodeSetParams);
    HRX_HIP_LOAD(hipGraphExecDestroy);
    HRX_HIP_LOAD(hipGraphDestroy);
#undef HRX_HIP_LOAD
    a.valid = ok;
    return a;
  }();
  return api;
}

std::string base_gpu_target(std::string arch) {
  const size_t feature_pos = arch.find(':');
  if (feature_pos != std::string::npos) {
    arch.resize(feature_pos);
  }
  return arch;
}

// Matches on the trailing filename component: iree_c_embed_data(flatten=True)
// keys the table by bare filename, but exact-string matching is kept portable
// against absolute-path keys just in case.
bool toc_name_matches(const char* toc_name, const std::string& filename) {
  if (!toc_name) return false;
  const std::string name(toc_name);
  if (name == filename) return true;
  return name.size() > filename.size() &&
         name.compare(name.size() - filename.size(), filename.size(),
                      filename) == 0 &&
         name[name.size() - filename.size() - 1] == '/';
}

// Selects the checked-in code object for the running GPU architecture, e.g.
// "gfx942" -> "add100_gfx942.co".
const iree_file_toc_t* find_blob(const std::string& arch) {
  const std::string filename = std::string("add100_") + arch + ".co";
  const iree_file_toc_t* toc = hrx_cts_hip_launch_test_kernels_create();
  for (size_t i = 0; i < hrx_cts_hip_launch_test_kernels_size(); ++i) {
    if (toc_name_matches(toc[i].name, filename)) {
      return &toc[i];
    }
  }
  return nullptr;
}

// Owns the device resources and loaded kernel for a single test. On
// construction it records a non-empty skip_reason when the environment cannot
// run the test (no --hip-library, no GPU, or no matching code object).
class HipLaunchContext {
 public:
  static constexpr unsigned long kCount = 1024;
  static constexpr unsigned int kBlock = 256;
  static constexpr unsigned int kGrid = (kCount + kBlock - 1) / kBlock;
  static constexpr float kInputValue = 7.0f;
  static constexpr float kExpected = 107.0f;

  std::string skip_reason;
  const HipApi* api = nullptr;
  hipFunction_t func = nullptr;
  void* in_d = nullptr;
  void* out_d = nullptr;

  HipLaunchContext() {
    api = &load_hip_api();
    if (!api->valid) {
      skip_reason = "HIP shim (--hip-library) unavailable";
      return;
    }
    int device_count = 0;
    if (api->hipGetDeviceCount(&device_count) != hipSuccess ||
        device_count <= 0) {
      skip_reason = "no HIP device available";
      return;
    }
    hipDeviceProp_t props = {};
    if (api->hipGetDeviceProperties(&props, 0) != hipSuccess) {
      skip_reason = "hipGetDeviceProperties failed";
      return;
    }
    const std::string arch = base_gpu_target(props.gcnArchName);
    if (arch.empty() || arch == "unknown") {
      skip_reason = "unknown GPU architecture";
      return;
    }
    const iree_file_toc_t* blob = find_blob(arch);
    if (!blob) {
      skip_reason = "no embedded code object for " + arch;
      return;
    }

    hipModule_t module = nullptr;
    REQUIRE(api->hipModuleLoadData(&module, blob->data) == hipSuccess);
    module_ = module;
    REQUIRE(api->hipModuleGetFunction(&func, module, "add100") == hipSuccess);
    REQUIRE(api->hipMalloc(&in_d, kCount * sizeof(float)) == hipSuccess);
    REQUIRE(api->hipMalloc(&out_d, kCount * sizeof(float)) == hipSuccess);
  }

  ~HipLaunchContext() {
    if (!api || !api->valid) return;
    if (in_d) api->hipFree(in_d);
    if (out_d) api->hipFree(out_d);
    if (module_ && api->hipModuleUnload) api->hipModuleUnload(module_);
  }

  // Reinitializes device buffers: input filled with kInputValue, output zeroed.
  void reset() {
    std::vector<float> host(kCount, kInputValue);
    REQUIRE(api->hipMemcpy(in_d, host.data(), kCount * sizeof(float),
                           hipMemcpyHostToDevice) == hipSuccess);
    REQUIRE(api->hipMemset(out_d, 0, kCount * sizeof(float)) == hipSuccess);
    REQUIRE(api->hipDeviceSynchronize() == hipSuccess);
  }

  float readback() {
    float value = -1.0f;
    REQUIRE(api->hipMemcpy(&value, out_d, sizeof(float),
                           hipMemcpyDeviceToHost) == hipSuccess);
    REQUIRE(api->hipDeviceSynchronize() == hipSuccess);
    return value;
  }

 private:
  hipModule_t module_ = nullptr;
};

// Kernel-argument layout packed into the HIP_LAUNCH_PARAM ("extra") buffer.
struct KernelArgs {
  void* out;
  void* in;
  unsigned long n;
};

}  // namespace

TEST_CASE("hip_extra_module_launch") {
  HipLaunchContext ctx;
  if (!ctx.skip_reason.empty()) {
    SUCCEED("Skipping: " + ctx.skip_reason);
    return;
  }
  ctx.reset();

  KernelArgs args{ctx.out_d, ctx.in_d, HipLaunchContext::kCount};
  size_t args_size = sizeof(args);
  void* config[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args,
                    HIP_LAUNCH_PARAM_BUFFER_SIZE, &args_size,
                    HIP_LAUNCH_PARAM_END};
  REQUIRE(ctx.api->hipModuleLaunchKernel(
              ctx.func, HipLaunchContext::kGrid, 1, 1, HipLaunchContext::kBlock,
              1, 1, 0, nullptr, nullptr, config) == hipSuccess);
  REQUIRE(ctx.api->hipDeviceSynchronize() == hipSuccess);
  REQUIRE(ctx.readback() == HipLaunchContext::kExpected);
}

TEST_CASE("hip_extra_graph_add_kernel_node") {
  HipLaunchContext ctx;
  if (!ctx.skip_reason.empty()) {
    SUCCEED("Skipping: " + ctx.skip_reason);
    return;
  }
  ctx.reset();

  KernelArgs args{ctx.out_d, ctx.in_d, HipLaunchContext::kCount};
  size_t args_size = sizeof(args);
  void* config[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args,
                    HIP_LAUNCH_PARAM_BUFFER_SIZE, &args_size,
                    HIP_LAUNCH_PARAM_END};
  hipKernelNodeParams node_params = {};
  node_params.func = reinterpret_cast<void*>(ctx.func);
  node_params.gridDim = dim3{HipLaunchContext::kGrid, 1, 1};
  node_params.blockDim = dim3{HipLaunchContext::kBlock, 1, 1};
  node_params.extra = config;

  hipGraph_t graph = nullptr;
  REQUIRE(ctx.api->hipGraphCreate(&graph, 0) == hipSuccess);
  hipGraphNode_t node = nullptr;
  REQUIRE(ctx.api->hipGraphAddKernelNode(&node, graph, nullptr, 0,
                                         &node_params) == hipSuccess);
  hipGraphExec_t exec = nullptr;
  REQUIRE(ctx.api->hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) ==
          hipSuccess);
  REQUIRE(ctx.api->hipGraphLaunch(exec, nullptr) == hipSuccess);
  REQUIRE(ctx.api->hipDeviceSynchronize() == hipSuccess);
  REQUIRE(ctx.readback() == HipLaunchContext::kExpected);

  ctx.api->hipGraphExecDestroy(exec);
  ctx.api->hipGraphDestroy(graph);
}

TEST_CASE("hip_extra_graph_kernel_node_set_params") {
  HipLaunchContext ctx;
  if (!ctx.skip_reason.empty()) {
    SUCCEED("Skipping: " + ctx.skip_reason);
    return;
  }
  ctx.reset();

  // Seed the node with array-of-pointers params, then overwrite with an "extra"
  // buffer via hipGraphKernelNodeSetParams before instantiation.
  unsigned long n = HipLaunchContext::kCount;
  void* kernel_params[] = {&ctx.out_d, &ctx.in_d, &n};
  hipKernelNodeParams seed = {};
  seed.func = reinterpret_cast<void*>(ctx.func);
  seed.gridDim = dim3{HipLaunchContext::kGrid, 1, 1};
  seed.blockDim = dim3{HipLaunchContext::kBlock, 1, 1};
  seed.kernelParams = kernel_params;

  hipGraph_t graph = nullptr;
  REQUIRE(ctx.api->hipGraphCreate(&graph, 0) == hipSuccess);
  hipGraphNode_t node = nullptr;
  REQUIRE(ctx.api->hipGraphAddKernelNode(&node, graph, nullptr, 0, &seed) ==
          hipSuccess);

  KernelArgs args{ctx.out_d, ctx.in_d, HipLaunchContext::kCount};
  size_t args_size = sizeof(args);
  void* config[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args,
                    HIP_LAUNCH_PARAM_BUFFER_SIZE, &args_size,
                    HIP_LAUNCH_PARAM_END};
  hipKernelNodeParams updated = {};
  updated.func = reinterpret_cast<void*>(ctx.func);
  updated.gridDim = dim3{HipLaunchContext::kGrid, 1, 1};
  updated.blockDim = dim3{HipLaunchContext::kBlock, 1, 1};
  updated.extra = config;
  REQUIRE(ctx.api->hipGraphKernelNodeSetParams(node, &updated) == hipSuccess);

  hipGraphExec_t exec = nullptr;
  REQUIRE(ctx.api->hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) ==
          hipSuccess);
  REQUIRE(ctx.api->hipGraphLaunch(exec, nullptr) == hipSuccess);
  REQUIRE(ctx.api->hipDeviceSynchronize() == hipSuccess);
  REQUIRE(ctx.readback() == HipLaunchContext::kExpected);

  ctx.api->hipGraphExecDestroy(exec);
  ctx.api->hipGraphDestroy(graph);
}

TEST_CASE("hip_extra_graph_exec_kernel_node_set_params") {
  HipLaunchContext ctx;
  if (!ctx.skip_reason.empty()) {
    SUCCEED("Skipping: " + ctx.skip_reason);
    return;
  }
  ctx.reset();

  // Instantiate with array-of-pointers params, then update the executable graph
  // node with an "extra" buffer via hipGraphExecKernelNodeSetParams.
  unsigned long n = HipLaunchContext::kCount;
  void* kernel_params[] = {&ctx.out_d, &ctx.in_d, &n};
  hipKernelNodeParams seed = {};
  seed.func = reinterpret_cast<void*>(ctx.func);
  seed.gridDim = dim3{HipLaunchContext::kGrid, 1, 1};
  seed.blockDim = dim3{HipLaunchContext::kBlock, 1, 1};
  seed.kernelParams = kernel_params;

  hipGraph_t graph = nullptr;
  REQUIRE(ctx.api->hipGraphCreate(&graph, 0) == hipSuccess);
  hipGraphNode_t node = nullptr;
  REQUIRE(ctx.api->hipGraphAddKernelNode(&node, graph, nullptr, 0, &seed) ==
          hipSuccess);
  hipGraphExec_t exec = nullptr;
  REQUIRE(ctx.api->hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) ==
          hipSuccess);

  KernelArgs args{ctx.out_d, ctx.in_d, HipLaunchContext::kCount};
  size_t args_size = sizeof(args);
  void* config[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args,
                    HIP_LAUNCH_PARAM_BUFFER_SIZE, &args_size,
                    HIP_LAUNCH_PARAM_END};
  hipKernelNodeParams updated = {};
  updated.func = reinterpret_cast<void*>(ctx.func);
  updated.gridDim = dim3{HipLaunchContext::kGrid, 1, 1};
  updated.blockDim = dim3{HipLaunchContext::kBlock, 1, 1};
  updated.extra = config;
  REQUIRE(ctx.api->hipGraphExecKernelNodeSetParams(exec, node, &updated) ==
          hipSuccess);
  REQUIRE(ctx.api->hipGraphLaunch(exec, nullptr) == hipSuccess);
  REQUIRE(ctx.api->hipDeviceSynchronize() == hipSuccess);
  REQUIRE(ctx.readback() == HipLaunchContext::kExpected);

  ctx.api->hipGraphExecDestroy(exec);
  ctx.api->hipGraphDestroy(graph);
}
