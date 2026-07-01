// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0
//
// Source for the pre-built code objects used by hip_launch_test.cpp.
//
// The test must load a kernel compiled with the *standard HIP kernarg ABI*
// (hipcc / clang -x hip): that ABI carries hidden kernel arguments and requires
// the shim to resolve HIP device pointers and synthesize hidden kernargs. Those
// are exactly the steps the pre-packed "extra"-buffer regression skipped. The
// in-tree AMDGPU device-library kernels (compiled -x c with a direct-argument
// ABI) do NOT exercise that path, so they cannot reproduce the bug and are not
// usable here.
//
// Because the build toolchain does not compile HIP device code, the code
// objects are checked in as test assets. Regenerate them (from this directory)
// with:
//
//   hipcc --genco --offload-arch=gfx942 hip_launch_kernels.hip \
//       -o add100_gfx942.co
//   hipcc --genco --offload-arch=gfx1201 hip_launch_kernels.hip \
//       -o add100_gfx1201.co
//
// The set of architectures must cover every GPU exercised by CI (see the
// gpu_linux matrix in .github/workflows/ci_core_linux.yml).

#include <hip/hip_runtime.h>

// out[i] = in[i] + 100 for a grid-stride-free 1-D launch. The kernel reads the
// work-item coordinate builtins (blockIdx/blockDim/threadIdx), which the HIP
// runtime supplies through hidden kernel arguments; together with the two
// pointer parameters this forces the shim to both resolve the device pointers
// and synthesize the hidden kernargs. A launch that flags the "extra" buffer as
// pre-packed skips those steps, so the output never lands in the caller buffer.
extern "C" __global__ void add100(float* out, const float* in,
                                  unsigned long n) {
  unsigned long i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = in[i] + 100.0f;
}
