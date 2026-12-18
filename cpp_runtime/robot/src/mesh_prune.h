// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda.h>
#include <cstdint>

namespace curobo::robot::detail {
struct MeshGrid {
  const int* prefix{};
  float origin[3]{};
  float inv_pitch{};
  int cells[3]{};
  float guard{};
};

void prune_mesh_spheres(CUdeviceptr index, CUdeviceptr spheres, CUdeviceptr activation,
                        CUdeviceptr filtered, int states, int count, CUstream stream);
void collect_sweeps(CUdeviceptr index, CUdeviceptr mesh_count, CUdeviceptr input, CUdeviceptr activation,
                    CUdeviceptr queue, CUdeviceptr scratch, int states, int horizon, int count, CUstream stream);
void finish_sweeps(CUdeviceptr scratch, CUdeviceptr costs, CUdeviceptr gradients, int states,
                   int count, int block, bool overwrite, CUstream stream);
}
