# SPDX-License-Identifier: Apache-2.0
"""Sparse execution of the native Warp half-segment sweep."""
import warp as wp
from curobo._src.geom.collision.wp_sweep_collision_kernel import (
    apply_speed_metric_to_contribution,
    compute_activated_sdf_contribution,
    compute_sweep_jump,
    SWEEP_STEPS,
)
from curobo._src.geom.data.data_mesh import MeshDataWarp
from curobo._src.geom.data.data_obstacle_query import (
    compute_swept_sphere_clearance_lower_bound,
    is_obs_enabled,
    load_obstacle_transform,
)
from curobo._src.util.warp import warp_kernel


@wp.func_native("""
    // Layout mirrors MeshGrid. The source is a closed, axis-aligned voxel union.
    struct Grid { const int* prefix; float origin[3]; float inv_pitch; int cells[3]; float guard; };
    const Grid& g = *reinterpret_cast<const Grid*>(address);
    if (!g.prefix) return 0.f;
    int k[3];
    bool outside = false;
    for (int j=0; j<3; ++j) {
        const float u = (pt[j] - g.origin[j]) * g.inv_pitch;
        if (u < 0.f || u >= g.cells[j]) outside=true;
        k[j] = static_cast<int>(u);
    }
    if (outside) return 1.f;
    const int y = g.cells[2]+1, x = (g.cells[1]+1)*y;
    const int* p = g.prefix+k[0]*x+k[1]*y+k[2];
    const int n = p[x+y+1]-p[x+y]-p[x+1]+p[x]-p[y+1]+p[y]+p[1]-p[0];
    return n ? -1.f : 1.f;
""")
def grid_sign(address: wp.uint64, pt: wp.vec3) -> wp.float32:
    ...


@wp.func_native("""
    return wp::mesh_query_inside_ray_tracing(id, pt);
""")
def exact_sign(id: wp.uint64, pt: wp.vec3) -> float:
    ...


@wp.func
def mesh_distance(obs: MeshDataWarp, grid: wp.uint64, k: int, p: wp.vec3, radius: float, span: float,
                  surface_bound: float):
    dim = wp.vec3(obs.dims[k,0], obs.dims[k,1], obs.dims[k,2])
    reach = wp.max(0.5 * wp.length(dim), radius)
    mesh = obs.mesh_ids[k]
    sign = grid_sign(grid, p)
    # Outside the solid the distance is 1-Lipschitz. A more distant triangle
    # cannot contribute to the current sample or either adjacent half-sweep.
    if sign > 0.0:
        reach = wp.min(reach, radius + span + 1.e-5)
    limit = reach
    if surface_bound > 0.0:
        limit = wp.min(reach, surface_bound)
    hit = wp.mesh_query_point_no_sign(mesh, p, limit)
    # A bound from a surface witness must contain a hit. Recheck with the
    # original radius if floating-point rounding excludes the witness.
    if not hit.result and limit < reach:
        hit = wp.mesh_query_point_no_sign(mesh, p, reach)
    if not hit.result:
        return wp.vec4(reach, 0.0, 0.0, 0.0)
    delta = wp.mesh_eval_position(mesh, hit.face, hit.u, hit.v) - p
    d = wp.length(delta)
    if sign == 0.0 or d < 1.e-5:
        sign = exact_sign(mesh, p)
    grad = wp.vec3(0.0, 0.0, 0.0)
    if d > 1.e-6:
        grad = -delta / d
    return wp.vec4(sign * d, grad[0], grad[1], grad[2])


@wp.func
def half_sweep(obs: MeshDataWarp, grid: wp.uint64, k: int, p: wp.vec3, neighbor: wp.vec3,
               r: float, eta: float, penetration: float, current: wp.vec4):
    result = wp.vec4(0.0, 0.0, 0.0, 0.0)
    segment = neighbor - p
    half = wp.length(segment) * 0.5
    if half > 0.0:
        result += current
        jump = compute_sweep_jump(penetration, r)
        direction = 0.5 / wp.max(half, 0.001) * segment
        for _ in range(SWEEP_STEPS - 1):
            if jump >= half:
                break
            # When the center has contact, the closest surface point is also
            # a witness at every displaced sample, regardless of its sign.
            bound = float(0.0)
            if penetration > 0.0:
                bound = wp.abs(r - penetration) + jump + 1.e-5
            sdf = mesh_distance(obs, grid, k, p + jump * direction, r, half - jump, bound)
            result += compute_activated_sdf_contribution(sdf, r, eta)
            jump += compute_sweep_jump(-sdf[0] + r, r)
    return result


@wp.func_native("""
    // Called by adjacent lanes for the same sphere and obstacle.
    unsigned pair = 3u << (threadIdx.x & 30);
    wp::vec4 other;
    for (int k=0; k<4; ++k)
        other[k] = __shfl_xor_sync(pair, half[k], 1);
    return other;
""")
def peer_half(half: wp.vec4) -> wp.vec4:
    ...


@warp_kernel("compact_mesh_sweep", enable_backward=False, module_options={"fast_math": True})
def compact_mesh_sweep(
    obs: MeshDataWarp,
    spheres: wp.array(dtype=wp.vec4),
    weight: wp.array(dtype=wp.float32),
    activation: wp.array(dtype=wp.float32),
    dt: wp.array(dtype=wp.float32),
    layers: wp.array(dtype=wp.uint32),
    masks: wp.array(dtype=wp.uint32),
    work: wp.array(dtype=wp.int32),
    output: wp.array(dtype=wp.vec4),
    horizon: wp.int32,
    count: wp.int32,
    grid: wp.uint64,
):
    j = wp.tid()
    sparse = work[0] <= spheres.shape[0] / 32
    split = horizon > 1 and sparse
    lane = j % 32
    # Distribute short queues over more warps without changing query order.
    if sparse:
        if lane != 0 and not (split and lane == 1):
            return
        j = j / 32
    if j >= work[0]:
        return
    i = work[j + 1]
    t = (i / count) % horizon
    s = spheres[i]
    p = wp.vec3(s[0], s[1], s[2])
    prev = p
    nxt = p
    if t > 0:
        a = spheres[i - count]
        prev = wp.vec3(a[0], a[1], a[2])
    if t < horizon - 1:
        b = spheres[i + count]
        nxt = wp.vec3(b[0], b[1], b[2])
    eta = activation[0]
    r = s[3] + eta
    rv = wp.vec3(r, r, r)
    lo = wp.min(p, wp.min(0.5 * (prev + p), 0.5 * (nxt + p))) - rv
    hi = wp.max(p, wp.max(0.5 * (prev + p), 0.5 * (nxt + p))) + rv
    total = wp.vec4(0.0, 0.0, 0.0, 0.0)
    for k in range(obs.max_n):
        if not is_obs_enabled(obs, 0, k):
            continue
        if (layers[k] & masks[i % count]) == wp.uint32(0):
            continue
        if compute_swept_sphere_clearance_lower_bound(obs, 0, k, p, lo, hi, r, 0.0) > 0.0:
            continue
        inv = load_obstacle_transform(obs, 0, k)
        x = wp.transform_point(inv, p)
        span = 0.5 * wp.max(wp.length(p-prev), wp.length(nxt-p))
        sdf = mesh_distance(obs, grid, k, x, r, span, 0.0)
        cur = compute_activated_sdf_contribution(sdf, r, eta)
        part = cur
        if split:
            # Missing neighbors are equal to p and contribute zero. Keep
            # (center + previous) + next in lane zero to avoid reassociation.
            neighbor = wp.where(lane == 0, prev, nxt)
            side = half_sweep(obs, grid, k, x, wp.transform_point(inv, neighbor), r, eta, -sdf[0]+r, cur)
            other = peer_half(side)
            part = (cur + side) + other
        else:
            if t > 0:
                part += half_sweep(obs, grid, k, x, wp.transform_point(inv, prev), r, eta, -sdf[0]+r, cur)
            if t < horizon - 1:
                part += half_sweep(obs, grid, k, x, wp.transform_point(inv, nxt), r, eta, -sdf[0]+r, cur)
        if part[0] > 0.0:
            grad = wp.quat_rotate(wp.quat_inverse(wp.transform_get_rotation(inv)),
                                  wp.vec3(part[1],part[2],part[3]))
            total += wp.vec4(part[0],grad[0],grad[1],grad[2])
    result = weight[0] * total
    if total[0] > 0.0:
        result = apply_speed_metric_to_contribution(result, spheres, dt, i, t, horizon, count)
    if not split or lane == 0:
        output[i] = result
