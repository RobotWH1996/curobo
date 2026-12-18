// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mesh_prune.h"
#include "robot_runtime.h"
#include "scene_runtime.h"
#include "warp_abi.h"
#include <stdexcept>

namespace curobo::robot::detail {

// IK and discrete validation use horizon 1. Only swept states read the time step.
// Each caller owns its workspace so simultaneous solvers never share a queue.
inline void enqueue_mesh_queries(
    const MeshDeviceView& view, MeshDataWarp data,
    const curobo_robot_runtime::KernelModule& kernel,
    const curobo_robot_runtime::IkKernelManifest& compact,
    const curobo_robot_runtime::DeviceBuffer& queue, CUdeviceptr scratch, CUdeviceptr masks,
    CUdeviceptr input, CUdeviceptr weight, CUdeviceptr activation, CUdeviceptr time_steps,
    CUdeviceptr costs, CUdeviceptr gradients, int states, int horizon, int count,
    int block_dim, bool overwrite, CUstream stream) {
  if (static_cast<size_t>(states) * count >= queue.bytes() / sizeof(int))
    throw std::invalid_argument("Mesh query queue capacity exceeded");
  const int n = states * count;
  collect_sweeps(view.grid, view.count, input, activation, queue.ptr(), scratch, states, horizon, count, stream);
  auto bounds = warp_bounds_1d(n);
  auto spheres = warp_array_1d(input, n, 16);
  auto w = warp_array_1d(weight, 1, 4), eta = warp_array_1d(activation, 1, 4);
  auto dt = warp_array_1d(time_steps, horizon == 1 ? 1 : states / horizon, 4);
  auto mask = warp_array_1d(masks, count, 4);
  auto layer = warp_array_1d(view.obstacle_layers, view.capacity, 4);
  auto work = warp_array_1d(queue.ptr(), n + 1, 4);
  auto out = warp_array_1d(scratch, n, 16);
  auto grid = view.grid;
  const int threads = compact.block_dim;
  kernel.launch((n + threads - 1) / threads, threads, compact.shared_memory, stream,
                {&bounds, &data, &spheres, &w, &eta, &dt, &layer, &mask, &work, &out, &horizon, &count, &grid});
  finish_sweeps(scratch, costs, gradients, states, count, block_dim, overwrite, stream);
}
}  // namespace curobo::robot::detail
