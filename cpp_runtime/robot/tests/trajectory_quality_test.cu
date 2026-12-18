// SPDX-License-Identifier: Apache-2.0
#include "trajectory_timeopt_cuda.h"
#include <cmath>
#include <stdexcept>
#include <cstdio>
using namespace curobo::robot::detail;
static void check(cudaError_t code) {
  if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
struct Data {
  float q[2][6][7], fk[2][6][8][12], times[2], rank[2];
  int16_t joints[8], parents[8], tools[1];
  int32_t counts[2], violations[2];
  uint8_t valid[2], success[2];
  TimeOptOverflowSample report[2];
};
int main() {
  int devices = 0;
  const auto status = cudaGetDeviceCount(&devices);
  if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
      (status == cudaSuccess && devices == 0))
    return 77;
  check(status);
  Data *d = nullptr;
  check(cudaMallocManaged(&d, sizeof(Data)));
  *d = Data{};
  for (int j = 0; j <= 7; ++j) {
    d->parents[j] = j ? j - 1 : 0;
    d->joints[j] = j - 1;
  }
  d->tools[0] = 7;
  for (int s = 0; s < 2; ++s) {
    d->counts[s] = 5;
    d->valid[s] = 1;
    d->times[s] = 2.f;
    for (int t = 0; t < 5; ++t) d->q[s][t][0] = .25f * t;
  }
  const TimeOptGeometry g{
      &d->q[0][0][0], &d->fk[0][0][0][0], d->joints, d->parents, d->tools, 7, 6, 8, 1};
  auto run = [&] {
    check(launch_timeopt_rank(d->valid, d->violations, d->counts, d->valid, d->valid, d->times, g,
                              2, d->success, d->rank, d->report, nullptr));
    check(cudaDeviceSynchronize());
  };
  d->q[0][5][4] = 100.f;
  run();
  if (d->rank[0] != d->rank[1]) return 1;
  d->q[1][2][5] = .7f;
  d->q[0][2][2] = .7f;
  run();
  if (!(d->rank[1] > d->rank[0])) return 2;
  d->q[0][2][2] = d->q[1][2][5] = 0;
  d->fk[0][2][4][3] = .4f;
  run();
  if (!(d->rank[0] > d->rank[1])) return 3;
  d->violations[1] = 1;
  d->times[1] = .01f;
  run();
  if (d->success[1] || !std::isinf(d->rank[1]) || !d->success[0]) return 4;
  d->violations[1] = 0;
  d->counts[1] = 0;
  run();
  if (d->success[1]) return 5;
  d->counts[1] = 5;
  d->times[1] = 3.f;
  run();
  if (!(d->rank[0] < d->rank[1])) return 6;
  float starts[14] = {}, goals[14] = {};
  goals[0] = goals[7] = 1.f;
  float *dev = nullptr;
  check(cudaMallocManaged(&dev, sizeof(float) * 28));
  for (int j = 0; j < 14; ++j) {
    dev[j] = starts[j];
    dev[14 + j] = goals[j];
  }
  for (int s = 0; s < 2; ++s)
    for (int k = 0; k < 6; ++k) d->q[s][k][0] = k / 5.f;
  check(launch_spread_direct_seeds(&d->q[0][0][0], dev, dev + 14, 2, 6, 7, nullptr));
  check(cudaDeviceSynchronize());
  if (d->q[0][2][0] != .4f || d->q[1][2][0] == .4f || d->q[1][5][0] != 1.f) return 7;
  for (int k = 1; k < 6; ++k)
    if (d->q[1][k][0] < d->q[1][k - 1][0]) return 8;
  d->counts[0] = 7;
  run();
  if (d->success[0]) return 9;
  d->counts[0] = 5;
  d->q[0][1][4] = NAN;
  run();
  if (d->success[0] || !d->success[1]) return 10;
  d->q[0][1][4] = 0.f;
  for (int t = 0; t < 5; ++t) d->q[1][t][0] = d->q[0][t][0];
  d->fk[0][2][4][3] = 0.f;
  d->times[1] = d->times[0];
  d->fk[1][2][7][7] = .3f;
  run();
  if (!(d->rank[1] > d->rank[0])) return 11;
  d->fk[1][2][7][7] = 0.f;
  d->fk[1][5][7][7] = NAN;
  run();
  if (d->rank[1] != d->rank[0]) return 12;
  d->fk[1][2][7][7] = NAN;
  run();
  if (d->success[1] || !d->success[0]) return 14;
  // Two moving joints with the same parity must still produce a different
  // spatial path, not just a different clock on the same line.
  dev[16] = dev[23] = 2.f;
  check(launch_spread_direct_seeds(&d->q[0][0][0], dev, dev + 14, 2, 6, 7, nullptr));
  check(cudaDeviceSynchronize());
  if ((d->q[1][2][0] - .4f) * (d->q[1][2][2] - .8f) >= 0.f) return 13;
  check(cudaFree(dev));
  check(cudaFree(d));
  puts("timeopt quality and seed tests passed");
}
