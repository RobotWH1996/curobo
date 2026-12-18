// SPDX-License-Identifier: Apache-2.0
#include "mesh_prune.h"
#include "cuda_check.h"
#include <cuda_runtime.h>

namespace curobo::robot::detail {
namespace {
__device__ bool empty_box(const MeshGrid& g, float4 p, float4 a, float4 b, float r) {
  // Warp's swept query visits the current point and the two adjacent half segments.
  // A componentwise box enlarged by the active radius encloses all those samples.
  int lo[3], hi[3];
  const float x[] = {p.x, p.y, p.z};
  const float u[] = {a.x, a.y, a.z};
  const float v[] = {b.x, b.y, b.z};
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const float left = 0.5f * (u[k] + x[k]);
    const float right = 0.5f * (v[k] + x[k]);
    const float lower = (fminf(x[k], fminf(left, right)) - r - g.origin[k]) * g.inv_pitch;
    const float upper = (fmaxf(x[k], fmaxf(left, right)) + r - g.origin[k]) * g.inv_pitch;
    if (upper < 0.f || lower >= g.cells[k]) return true;
    lo[k] = __float2int_rd(fmaxf(0.f, lower));
    hi[k] = min(g.cells[k], __float2int_rd(fminf(float(g.cells[k]), upper)) + 1);
  }
  const int dy = g.cells[2] + 1, dx = (g.cells[1] + 1) * dy;
  const auto row = [&](int x, int y) {
    const int* z = g.prefix + x * dx + y * dy;
    return z[hi[2]] - z[lo[2]];
  };
  return row(hi[0],hi[1]) - row(lo[0],hi[1]) == row(hi[0],lo[1]) - row(lo[0],lo[1]);
}

__global__ void filter_mesh(const MeshGrid* index, const float4* input, const float* activation,
                            float4* output, int size) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= size) return;
  float4 s = input[i];
  if (index->prefix && s.w >= 0.f) {
    if (empty_box(*index,s,s,s,s.w + *activation + index->guard)) s.w = -1.f;
  }
  output[i] = s;
}
__global__ void collect_kernel(const MeshGrid* index, const int* meshes, const float4* input,
                               const float* activation, int* queue, float4* scratch,
                               int size, int horizon, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  bool active = false;
  if (i < size) {
    scratch[i] = make_float4(0,0,0,0);
    if (*meshes > 0) {
      const float4 s = input[i];
      const int t = i / count % horizon;
      active = s.w >= 0.f && (!index->prefix ||
          !empty_box(*index, s, t ? input[i-count] : s, t+1 < horizon ? input[i+count] : s,
                     s.w + *activation + index->guard));
    }
  }
  const unsigned mask = __ballot_sync(0xffffffffu, active);
  if (mask) {
    const int lane = threadIdx.x % 32;
    int base = lane == 0 ? atomicAdd(queue, __popc(mask)) : 0;
    base = __shfl_sync(0xffffffffu, base, 0);
    if (active) queue[1 + base + __popc(mask & ((1u << lane)-1))] = i;
  }
}

__global__ void finish_kernel(const float4* scratch, float* costs, float4* gradients,
                              int count, bool overwrite) {
  // Match Warp tile_sum: keep the original sphere order even though the
  // work queue is populated independently by multiple warps.
  __shared__ float partials[32];
  float sum = 0;
  for (int k = threadIdx.x; k < count; k += blockDim.x) {
    const int i = blockIdx.x * count + k;
    const auto c = scratch[i];
    sum += c.x;
    if (overwrite) gradients[i] = make_float4(c.y,c.z,c.w,0);
    else if (c.x > 0.f) {
      auto v = gradients[i];
      gradients[i] = make_float4(v.x+c.y,v.y+c.z,v.z+c.w,v.w);
    }
  }
  for (int d=16; d; d/=2) sum += __shfl_down_sync(0xffffffffu,sum,d);
  if (!(threadIdx.x % 32)) partials[threadIdx.x/32] = sum;
  __syncthreads();
  if (!threadIdx.x) {
    sum = partials[0];
    for (int k=1; k<blockDim.x/32; ++k) sum += partials[k];
    if (overwrite) costs[blockIdx.x] = sum;
    else costs[blockIdx.x] += sum;
  }
}
}  // namespace

void collect_sweeps(CUdeviceptr index, CUdeviceptr mesh_count, CUdeviceptr input, CUdeviceptr activation,
                    CUdeviceptr queue, CUdeviceptr scratch, int states, int horizon, int count, CUstream stream) {
  const int n = states * count;
  const auto s = reinterpret_cast<cudaStream_t>(stream);
  CRR_CUDA_CHECK(cudaMemsetAsync(reinterpret_cast<void*>(queue),0,sizeof(int),s));
  collect_kernel<<<(n+255)/256,256,0,s>>>(reinterpret_cast<const MeshGrid*>(index),
      reinterpret_cast<int*>(mesh_count), reinterpret_cast<float4*>(input),
      reinterpret_cast<float*>(activation), reinterpret_cast<int*>(queue),
      reinterpret_cast<float4*>(scratch),n,horizon,count);
  CRR_CUDA_CHECK(cudaGetLastError());
}

void finish_sweeps(CUdeviceptr scratch, CUdeviceptr costs, CUdeviceptr gradients, int states,
                   int count, int block, bool overwrite, CUstream stream) {
  finish_kernel<<<states,block,0,reinterpret_cast<cudaStream_t>(stream)>>>(
      reinterpret_cast<const float4*>(scratch),reinterpret_cast<float*>(costs),
      reinterpret_cast<float4*>(gradients), count, overwrite);
  CRR_CUDA_CHECK(cudaGetLastError());
}

void prune_mesh_spheres(CUdeviceptr index, CUdeviceptr spheres, CUdeviceptr activation,
                        CUdeviceptr filtered, int states, int count, CUstream stream) {
  const int size = states * count;
  filter_mesh<<<(size+255)/256,256,0,reinterpret_cast<cudaStream_t>(stream)>>>(
      reinterpret_cast<const MeshGrid*>(index), reinterpret_cast<const float4*>(spheres),
      reinterpret_cast<const float*>(activation), reinterpret_cast<float4*>(filtered), size);
  CRR_CUDA_CHECK(cudaGetLastError());
}
}
