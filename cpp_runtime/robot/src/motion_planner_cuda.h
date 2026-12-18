// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace curobo::robot::detail {

// Device-resident pose inputs and outputs used between grasp planning phases.
struct GraspPosePreparation {
  const float* positions;
  const float* quaternions;
  const int32_t* goal_indices;
  int selected_seed;
  int num_tools;
  int num_grasps;
  int approach_axis;
  int lift_axis;
  float approach_offset;
  float lift_offset;
  bool approach_in_tool_frame;
  bool lift_in_tool_frame;
  float* selected_positions;
  float* selected_quaternions;
  float* approach_positions;
  float* approach_quaternions;
  float* lift_positions;
  float* lift_quaternions;
  int32_t* selected_index;
  uint8_t* valid;
};

cudaError_t launch_prepare_grasp_poses(const GraspPosePreparation& request,
                                     cudaStream_t stream);

cudaError_t launch_fit_grasp_attachment(const float* points, int count, const float* position,
                                        const float* quaternion, float voxel_radius,
                                        const int32_t* slots, float* spheres, uint8_t* valid,
                                        cudaStream_t stream);

cudaError_t launch_set_sphere_collision_enabled(
    float* spheres, const float* nominal_spheres, const int32_t* slots,
    int num_slots, bool enabled, cudaStream_t stream);

cudaError_t launch_set_sphere_collision_mask(uint32_t* masks, const int32_t* slots, int num_slots,
                                             uint32_t layers, cudaStream_t stream);

cudaError_t launch_motion_result_metadata(
    const int32_t* trajopt_selected_seed, const uint8_t* rrt_success,
    const int32_t* rrt_iterations, int num_seeds, bool rrt_stage,
    int32_t* selected_seed, uint8_t* used_rrt,
    int32_t* selected_rrt_iterations, cudaStream_t stream);

cudaError_t launch_pose_result_metadata(
    const int32_t* selected_seed, const float* ik_solutions,
    const float* ik_position_error, const float* ik_orientation_error,
    int num_seeds, int num_dof, int planning_attempts,
    float* selected_goal_position, float* position_error,
    float* orientation_error, int32_t* output_selected_seed,
    int32_t* output_planning_attempts, uint8_t* success,
    cudaStream_t stream);

inline constexpr int RRT_EDGE_SUBDIVISIONS = 3;

// Use the coarse row followed by the two interior samples of its incoming edge.
cudaError_t launch_rrt_sample_edges(const float* points, const bool* valid,
                                    int first, int rows, int points_per_edge,
                                    int dof, float* samples, cudaStream_t stream);

// Each accepted coarse row certifies the preceding fine intervals as well.
cudaError_t launch_rrt_reduce_edge_feasibility(
    const float* points, const bool* valid, const uint8_t* violations,
    int first, int rows, int points_per_edge, int dof, float resolution,
    uint8_t* feasible, cudaStream_t stream);

cudaError_t launch_rrt_invert_violations(uint8_t* flags, int count,
                                         cudaStream_t stream);

cudaError_t launch_rrt_setup_shortcuts(
    const float* raw_path, const int32_t* path_count,
    const int32_t* pair_sources, const int32_t* pair_destinations,
    int plans, int dof, int path_capacity, int raw_path_capacity,
    int edge_capacity, int state_capacity, float resolution,
    int32_t* edge_offsets, int32_t* edge_steps, bool* edge_tested,
    int32_t* status, cudaStream_t stream);

}  // namespace curobo::robot::detail
