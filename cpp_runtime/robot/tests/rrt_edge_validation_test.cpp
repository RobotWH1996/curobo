// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

#include "motion_planner_cuda.h"

namespace {

using namespace curobo::robot::detail;

void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template <typename T, size_t N>
class DeviceArray {
 public:
  explicit DeviceArray(const std::array<T, N>& values) {
    check(cudaMalloc(reinterpret_cast<void**>(&pointer_), N * sizeof(T)));
    const auto status =
        cudaMemcpy(pointer_, values.data(), N * sizeof(T), cudaMemcpyHostToDevice);
    if (status != cudaSuccess) {
      cudaFree(pointer_);
      check(status);
    }
  }

  ~DeviceArray() { cudaFree(pointer_); }
  DeviceArray(const DeviceArray&) = delete;
  DeviceArray& operator=(const DeviceArray&) = delete;
  T* data() const { return pointer_; }

  std::array<T, N> read() const {
    std::array<T, N> result{};
    check(cudaMemcpy(result.data(), pointer_, N * sizeof(T), cudaMemcpyDeviceToHost));
    return result;
  }

 private:
  T* pointer_ = nullptr;
};

template <typename T, size_t N>
void expect_equal(const std::array<T, N>& actual, const std::array<T, N>& expected,
                  const char* field) {
  for (size_t i = 0; i < N; ++i) {
    if (actual[i] == expected[i]) continue;
    throw std::runtime_error(std::string(field) + " differs at " + std::to_string(i));
  }
}

void test_edge_chunks() {
  constexpr int DOF = 2;
  constexpr int STRIDE = 4;
  constexpr int FIRST = 1;
  constexpr int ROWS = 6;
  constexpr float RESOLUTION = .008F;
  static_assert(RRT_EDGE_SUBDIVISIONS == 3);
  const DeviceArray<float, 16> q({0.F, 0.F, .018F, -.009F, .030F, .003F, 8.F, 9.F,
                                 1.F, 2.F, 1.027F, 2.F, 1.036F, 2.018F, 1.042F, 2.021F});
  const DeviceArray<bool, 8> line_valid({true, true, true, false, true, true, true, true});
  const DeviceArray<float, ROWS * RRT_EDGE_SUBDIVISIONS * DOF> samples({});
  const DeviceArray<uint8_t, ROWS * RRT_EDGE_SUBDIVISIONS> violations(
      {0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0});
  const DeviceArray<uint8_t, 8> feasible({99, 99, 99, 99, 99, 99, 99, 99});

  check(launch_rrt_sample_edges(q.data(), line_valid.data(), FIRST, ROWS, STRIDE,
                                DOF, samples.data(), nullptr));
  check(launch_rrt_reduce_edge_feasibility(q.data(), line_valid.data(), violations.data(),
                                         FIRST, ROWS, STRIDE, DOF, RESOLUTION,
                                         feasible.data(), nullptr));
  const std::array<float, 36> expected{
      .018F, -.009F, .006F, -.003F, .012F, -.006F,
      .030F, .003F, .022F, -.005F, .026F, -.001F,
      8.F, 9.F, 8.F, 9.F, 8.F, 9.F,
      1.F, 2.F, 1.F, 2.F, 1.F, 2.F,
      1.027F, 2.F, 1.009F, 2.F, 1.018F, 2.F,
      1.036F, 2.018F, 1.030F, 2.006F, 1.033F, 2.012F};
  const auto actual = samples.read();
  for (size_t i = 0; i < expected.size(); ++i) {
    if (!std::isfinite(actual[i]) || std::abs(actual[i] - expected[i]) > 5e-7F)
      throw std::runtime_error("packed sample differs at " + std::to_string(i));
  }
  // Row 2 is rejected by its interior sample, and row 5 by its interval size.
  expect_equal(feasible.read(), std::array<uint8_t, 8>{99, 1, 0, 0, 1, 0, 1, 99},
               "coarse edge feasibility");

  const DeviceArray<uint8_t, 4> flags({0, 1, 7, 0});
  check(launch_rrt_invert_violations(flags.data(), 4, nullptr));
  expect_equal(flags.read(), std::array<uint8_t, 4>{1, 0, 0, 1}, "inverted violations");
}

void test_shortcut_capacity() {
  constexpr int PLANS = 3;
  constexpr int DOF = 2;
  constexpr int PATH_CAPACITY = 4;
  constexpr int RAW_CAPACITY = 5;
  constexpr int EDGES = 5;
  constexpr int STATE_CAPACITY = 15;
  const DeviceArray<float, PLANS * RAW_CAPACITY * DOF> path(
      {0.F, 0.F, .005F, .005F, .016F, .028F, .039F, .030F, 0.F, 0.F,
       -2.F, 0.F, -1.999F, .0005F, -1.983F, .006F, 0.F, 0.F, 0.F, 0.F});
  const DeviceArray<int32_t, PLANS> counts({4, 3, 5});
  const DeviceArray<int32_t, EDGES> sources({0, 0, 1, 0, 2});
  const DeviceArray<int32_t, EDGES> destinations({1, 2, 3, 3, 3});
  const DeviceArray<int32_t, PLANS * EDGES> offsets({});
  const DeviceArray<int32_t, PLANS * EDGES> steps({});
  const DeviceArray<bool, PLANS * EDGES> tested({});
  const DeviceArray<int32_t, PLANS * 5> status({});

  check(launch_rrt_setup_shortcuts(path.data(), counts.data(), sources.data(), destinations.data(),
                                  PLANS, DOF, PATH_CAPACITY, RAW_CAPACITY, EDGES, STATE_CAPACITY,
                                  .008F, offsets.data(), steps.data(), tested.data(), status.data(),
                                  nullptr));
  expect_equal(offsets.read(), std::array<int32_t, 15>{
      0, 0, -1, -1, 3, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1}, "shortcut offsets");
  expect_equal(steps.read(), std::array<int32_t, 15>{
      0, 3, 0, 0, 2, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0}, "shortcut steps");
  expect_equal(tested.read(), std::array<bool, 15>{
      true, true, false, false, true, true, true, false, false, false,
      false, false, false, false, false}, "shortcut tested flags");
  expect_equal(status.read(), std::array<int32_t, 15>{
      0, 5, 3, 2, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 1}, "shortcut plan status");
}

}  // namespace

int main() {
  try {
    int devices = 0;
    const auto status = cudaGetDeviceCount(&devices);
    if (status == cudaErrorNoDevice || (status == cudaSuccess && devices == 0)) return 77;
    check(status);
    test_edge_chunks();
    test_shortcut_capacity();
    std::cout << "RRT edge sampling, feasibility and shortcut capacity passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
