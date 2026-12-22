"""CTF layout and route-independence diagnostics on compiled Quake 1 & Quake 2 maps (BSP29/BSP2/BSP38).

Measures flag-to-flag distance/symmetry, visually independent (LOS-separated) routes
across midfield (0.30..0.70) and base-to-base (0.15..0.85) geodesic bands, sampled
single-vantage midfield chokes, heuristic flag-room exits, flag sightline exposure, and
both hook-off (walk/jump/lift/tele/pad/swim) and hook-on / grapple flag routes on
compiled BSP29/BSP2 (QuakeWorld) and IBSP:38/QBSP:38 (Quake 2 ThreeWave CTF) maps.

    python3 ctfprofile.py map.bsp [more.bsp ...] [--json out.json] [--png out.png | --png-dir figs/] [--no-hook] [--vantage-grid 128]

Treats outputs as design diagnostics, not release gates.
- QuakeWorld (BSP29/BSP2): walk 320 u/s (step 18, jump 44, gaps 128, drops, untriggered
  func_plat lifts, teleporters 0.15 s, push pads, swim 220 u/s) plus uncalibrated kinematic
  grapple swings/climbs anchored to solid or sky (650 u/s pull + 0.35 s latch).
- Quake 2 (IBSP38/QBSP38): walk 300 u/s (step 18, jump 56, drops, func_plat/func_train,
  misc_teleporter & CTF trigger_teleport 0.16 s, trigger_push, swim 150 u/s) plus ThreeWave
  grapple model (650 u/s straight-line hook flight to any non-sky solid surface within 64 u
  of the target, then 650 u/s straight pull; cost = flight_dist / 650 + pull_dist / 650) and
  Q2 CTF tech inventory (`item_tech1..4`, 60 s respawn).
Moving brush entities are omitted from static collision (matching vprofile.py): func_door
brushes count as always open (optimistic for button-locked doors), while standard func_plat
lift climbs are modeled via vprofile.py's shared floor graph (triggered targetname lifts omitted).
"""
import argparse
import heapq
import json
import math
import os
import sys
from collections import Counter, defaultdict, deque

import numpy as np
from numba import njit

import bsp as bspfile
import games
import numba_cache
import trace
import vprofile

_ALLOWED_BSP_FORMATS = (
    bspfile.FORMAT_BSP29,
    bspfile.FORMAT_BSP2,
    bspfile.FORMAT_BSP2RMQ,
    bspfile.FORMAT_IBSP38,
    bspfile.FORMAT_QBSP38,
)

EYE = float(games.QW.eye_height)
BODY = float(games.QW.body_height)
C = vprofile.C

WALK_SPEED = float(games.QW.max_speed)
SWIM_SPEED = 220.0
HOOK_SPEED = 650.0
HOOK_LATCH_S = 0.35
TELE_COST_S = 0.15
HOOK_MIN_RANGE = 96.0
HOOK_MAX_RANGE = 1024.0
LOS_ROUTE_RANGE = 1200.0
VANTAGE_LOS_RANGE = 1500.0

# Quake 2 ThreeWave CTF constants (id-Software/Quake-2 ctf/g_ctf.c:1211-1452,
# ctf/g_ctf.h:84-101, q2pro src/common/pmove/common.c:28-29, games.Q2)
Q2_SWIM_SPEED = float(games.Q2.max_speed) * 0.5                                       # 150.0 u/s (watermult 0.5)
Q2_GRAPPLE_SPEED = 650.0                                                              # CTF_GRAPPLE_SPEED
Q2_GRAPPLE_PULL_SPEED = 650.0                                                         # CTF_GRAPPLE_PULL_SPEED
Q2_GRAPPLE_HANG_DIST = 64.0                                                           # HANG state within 64u
Q2_GRAPPLE_MIN_RANGE = 96.0
Q2_GRAPPLE_MAX_RANGE = 2048.0
Q2_TELE_COST_S = float(games.Q2.entities['misc_teleporter_dest'].hold_ms) / 1000.0    # 0.16 s
Q2_TECH_RESPAWN_S = float(games.Q2.ctf_items['item_tech1'].respawn)                   # 60.0 s
Q2_TECH_CLASSES = ('item_tech1', 'item_tech2', 'item_tech3', 'item_tech4')


def ctf_model(game=games.QW):
    """Return per-game movement, grapple, and CTF entity/item settings."""
    if isinstance(game, str):
        game = games.get_game(game)
    if game.name == 'q2':
        return dict(
            game='q2',
            eye=float(game.eye_height),
            body=float(game.body_height),
            walk_speed=float(game.max_speed),              # 300.0 u/s
            swim_speed=Q2_SWIM_SPEED,                      # 150.0 u/s
            tele_cost_s=Q2_TELE_COST_S,                    # 0.16 s
            hook_model='q2_grapple',
            hook_flight_speed=Q2_GRAPPLE_SPEED,            # 650.0 u/s
            hook_pull_speed=Q2_GRAPPLE_PULL_SPEED,         # 650.0 u/s
            hook_hang_dist=Q2_GRAPPLE_HANG_DIST,           # 64.0 u
            hook_min_range=Q2_GRAPPLE_MIN_RANGE,           # 96.0 u
            hook_max_range=Q2_GRAPPLE_MAX_RANGE,           # 2048.0 u
            tech_respawn_s=Q2_TECH_RESPAWN_S,              # 60.0 s
        )
    return dict(
        game='qw',
        eye=float(game.eye_height),
        body=float(game.body_height),
        walk_speed=float(game.max_speed),                  # 320.0 u/s
        swim_speed=SWIM_SPEED,                             # 220.0 u/s
        tele_cost_s=TELE_COST_S,                           # 0.15 s
        hook_model='qw_latch',
        hook_speed=HOOK_SPEED,                             # 650.0 u/s
        hook_latch_s=HOOK_LATCH_S,                         # 0.35 s
        hook_min_range=HOOK_MIN_RANGE,                     # 96.0 u
        hook_max_range=HOOK_MAX_RANGE,                     # 1024.0 u
    )


# ------------------------------------------------------------------ numba kernels
@njit(cache=True)
def _los_multi(roots0, nplane, nchild, lcont, pn, pd, ax, ay, az, bx, by, bz):
    """True when ray (a -> b) is clear across world hull 0 and all func_wall hull-0 trees."""
    for r0 in roots0:
        if not vprofile._los(r0, nplane, nchild, lcont, pn, pd, ax, ay, az, bx, by, bz):
            return False
    return True


@njit(cache=True)
def _is_anchor_leaf(roots0, nplane, nchild, lcont, pn, pd, x, y, z):
    """True when (x, y, z) lies inside solid (-2) or sky (-6) in world or func_wall hull 0."""
    for r0 in roots0:
        c = vprofile._leaf(r0, nplane, nchild, lcont, pn, pd, x, y, z)
        if c == -2 or c == -6:
            return True
    return False


@njit(cache=True)
def _los_mask_from_point(roots0, nplane, nchild, lcont, pn, pd,
                         vx, vy, vz, P, idx_arr, max_range, eye, body):
    """Boolean mask over idx_arr where (vx, vy, vz+eye) sees P[m]+(0,0,body) within max_range."""
    M = len(idx_arr)
    out = np.zeros(M, np.bool_)
    r2 = max_range * max_range
    ez = vz + eye
    for k in range(M):
        m = idx_arr[k]
        mx, my, mz = P[m, 0], P[m, 1], P[m, 2]
        dx = mx - vx
        dy = my - vy
        dz = mz - vz
        if dx * dx + dy * dy + dz * dz <= r2:
            if _los_multi(roots0, nplane, nchild, lcont, pn, pd,
                          vx, vy, ez, mx, my, mz + body):
                out[k] = True
    return out


@njit(cache=True)
def _los_mask_from_points(roots0, nplane, nchild, lcont, pn, pd,
                          src_pts, P, idx_arr, max_range, eye, body):
    """Boolean mask over idx_arr where ANY point in src_pts sees P[m] within max_range."""
    M = len(idx_arr)
    S = len(src_pts)
    out = np.zeros(M, np.bool_)
    r2 = max_range * max_range
    for k in range(M):
        m = idx_arr[k]
        mx, my, mz = P[m, 0], P[m, 1], P[m, 2]
        tbz = mz + body
        for s in range(S):
            sx, sy, sz = src_pts[s, 0], src_pts[s, 1], src_pts[s, 2]
            dx = mx - sx
            dy = my - sy
            dz = mz - sz
            if dx * dx + dy * dy + dz * dz <= r2:
                if _los_multi(roots0, nplane, nchild, lcont, pn, pd,
                              sx, sy, sz + eye, mx, my, tbz):
                    out[k] = True
                    break
    return out


@njit(cache=True)
def _max_los_to_target(roots0, nplane, nchild, lcont, pn, pd, P, idx_arr, tx, ty, tz, eye, body):
    """Longest 2D distance from any node in idx_arr with direct eye-to-body LOS to (tx, ty, tz)."""
    best = 0.0
    tbz = tz + body
    for k in range(len(idx_arr)):
        m = idx_arr[k]
        mx, my, mz = P[m, 0], P[m, 1], P[m, 2]
        d = math.sqrt((mx - tx) ** 2 + (my - ty) ** 2)
        if d <= best:
            continue
        if _los_multi(roots0, nplane, nchild, lcont, pn, pd,
                      mx, my, mz + eye, tx, ty, tbz):
            best = d
    return best


@njit(cache=True)
def _hull1_clear(roots, cplane, cchild, pn, pd, x1, y1, z1, x2, y2, z2):
    """True when player hull 1 can sweep linearly from p1 to p2 with zero solid hit."""
    for r in roots:
        code, _, _, _, _, _ = vprofile._rcheck_iter(
            r, cplane, cchild, pn, pd, x1, y1, z1, x2, y2, z2
        )
        if code != 0:
            return False
    return True


@njit(cache=True)
def _has_hook_anchor(roots0, nplane, nchild, lcont, pn, pd,
                     ax, ay, az, bx, by, bz, max_range, eye):
    """True when a hook ray from A's eye can latch onto solid (-2) or sky (-6) behind or above B
    within total distance `max_range` from A's eye."""
    ex, ey, ez = ax, ay, az + eye
    # 1. Ray through B+(0,0,48) continuing up to 448u past B, capped at total distance max_range
    tx, ty, tz = bx, by, bz + 48.0
    dx, dy, dz = tx - ex, ty - ey, tz - ez
    L = math.sqrt(dx * dx + dy * dy + dz * dz)
    if 1.0 < L <= max_range and _los_multi(roots0, nplane, nchild, lcont, pn, pd, ex, ey, ez, tx, ty, tz):
        ux, uy, uz = dx / L, dy / L, dz / L
        for step in range(1, 29):
            dist = step * 16.0
            if L + dist > max_range:
                break
            if _is_anchor_leaf(roots0, nplane, nchild, lcont, pn, pd,
                               tx + ux * dist, ty + uy * dist, tz + uz * dist):
                return True
    # 2. Ceiling/wall anchor above B (96..384u above B's floor) visible from A_eye within max_range
    max2 = max_range * max_range
    for h_off in (96.0, 160.0, 256.0, 384.0):
        cz = bz + h_off
        cdx = bx - ex
        cdy = by - ey
        cdz = cz - ez
        if cdx * cdx + cdy * cdy + cdz * cdz > max2:
            continue
        if _is_anchor_leaf(roots0, nplane, nchild, lcont, pn, pd, bx, by, cz):
            # Check ray from A_eye to just below this anchor is unobstructed
            if _los_multi(roots0, nplane, nchild, lcont, pn, pd, ex, ey, ez, bx, by, cz - 16.0):
                return True
    return False


@njit(cache=True)
def _build_hook_edges(roots, cplane, cchild, roots0, nplane, nchild, lcont, pn, pd,
                      P, wp_ids, min_range, max_range, eye):
    """Compute valid grapple swing/climb edges between waypoint floor nodes.
    Keeps up to one longest clear edge per (12 azimuth x 3 vertical) sector per
    source waypoint plus all edges landing on the first two waypoints (the flags),
    bounding graph degree while preserving long swings and vertical climbs."""
    W = len(wp_ids)
    min2 = min_range * min_range
    max2 = max_range * max_range
    out_u = []
    out_v = []
    out_d = []
    # 12 azimuth bins x 3 elevation bins (down < -32, level, up > +32)
    NBINS = 36
    best_v = np.full(NBINS, -1, np.int64)
    best_d = np.zeros(NBINS, np.float64)
    for a in range(W):
        u = wp_ids[a]
        ax, ay, az = P[u, 0], P[u, 1], P[u, 2]
        a_clear = _hull1_clear(roots, cplane, cchild, pn, pd, ax, ay, az + 25.0, ax, ay, az + 40.0)
        if not a_clear:
            continue
        for k in range(NBINS):
            best_v[k] = -1
            best_d[k] = 0.0
        for b in range(W):
            if a == b:
                continue
            v = wp_ids[b]
            bx, by, bz = P[v, 0], P[v, 1], P[v, 2]
            dx = bx - ax
            dy = by - ay
            dz = bz - az
            d2 = dx * dx + dy * dy + dz * dz
            if d2 < min2 or d2 > max2:
                continue
            d = math.sqrt(d2)
            # Determine sector bin
            az_bin = int(math.floor((math.atan2(dy, dx) + math.pi) / (2.0 * math.pi) * 12.0)) % 12
            el_bin = 0 if dz < -32.0 else (2 if dz > 32.0 else 1)
            sec = az_bin * 3 + el_bin
            # Skip expensive traces if a longer valid edge already fills this sector (except flags at b < 2)
            if b >= 2 and d <= best_d[sec]:
                continue
            if not _hull1_clear(roots, cplane, cchild, pn, pd, bx, by, bz + 25.0, bx, by, bz + 40.0):
                continue
            flight_ok = _hull1_clear(roots, cplane, cchild, pn, pd,
                                     ax, ay, az + 40.0, bx, by, bz + 40.0)
            if not flight_ok and dz > 24.0:
                hi_z = bz + 40.0
                if (_hull1_clear(roots, cplane, cchild, pn, pd, ax, ay, az + 25.0, ax, ay, hi_z)
                        and _hull1_clear(roots, cplane, cchild, pn, pd, ax, ay, hi_z, bx, by, hi_z)):
                    flight_ok = True
            if not flight_ok:
                continue
            if not _has_hook_anchor(roots0, nplane, nchild, lcont, pn, pd,
                                    ax, ay, az, bx, by, bz, max_range, eye):
                continue
            if b < 2:
                out_u.append(u)
                out_v.append(v)
                out_d.append(d)
            elif d > best_d[sec]:
                best_d[sec] = d
                best_v[sec] = v
        for k in range(NBINS):
            if best_v[k] >= 0:
                out_u.append(u)
                out_v.append(best_v[k])
                out_d.append(best_d[k])
    return out_u, out_v, out_d


# ------------------------------------------------------------------ Q2 numba kernels
@njit(cache=True)
def _q2_los_clear(
    headnodes, model_origins, node_planes, node_children,
    leaf_firstbrush, leaf_numbrushes, leafbrushes,
    brush_firstside, brush_numsides, brush_contents,
    brushside_planes, brushside_texinfo, texinfo_flags,
    plane_normals, plane_dists, plane_types,
    ax, ay, az, bx, by, bz, contentmask,
):
    """Exact Q2 BSP38 point-trace LOS across world + static submodels."""
    if len(headnodes) == 1:
        _, ss, frac, _, _, _, _, _, _, _, _, _, _ = trace.q2_box_trace(
            headnodes[0], node_planes, node_children,
            leaf_firstbrush, leaf_numbrushes, leafbrushes,
            brush_firstside, brush_numsides, brush_contents,
            brushside_planes, brushside_texinfo, texinfo_flags,
            plane_normals, plane_dists, plane_types,
            ax, ay, az, bx, by, bz,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, contentmask,
        )
    else:
        _, ss, frac, _, _, _, _, _, _, _, _, _, _ = trace.q2_box_trace_multi(
            headnodes, model_origins, node_planes, node_children,
            leaf_firstbrush, leaf_numbrushes, leafbrushes,
            brush_firstside, brush_numsides, brush_contents,
            brushside_planes, brushside_texinfo, texinfo_flags,
            plane_normals, plane_dists, plane_types,
            ax, ay, az, bx, by, bz,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, contentmask,
        )
    return (not ss) and (frac == 1.0)


@njit(cache=True)
def _los_mask_from_point_q2(
    headnodes, model_origins, node_planes, node_children,
    leaf_firstbrush, leaf_numbrushes, leafbrushes,
    brush_firstside, brush_numsides, brush_contents,
    brushside_planes, brushside_texinfo, texinfo_flags,
    plane_normals, plane_dists, plane_types,
    vx, vy, vz, P, idx_arr, max_range, eye, body, contentmask,
):
    """Q2 BSP38 boolean mask over idx_arr where (vx, vy, vz+eye) sees P[m]+(0,0,body)."""
    M = len(idx_arr)
    out = np.zeros(M, np.bool_)
    r2 = max_range * max_range
    ez = vz + eye
    for k in range(M):
        m = idx_arr[k]
        mx, my, mz = P[m, 0], P[m, 1], P[m, 2]
        dx = mx - vx
        dy = my - vy
        dz = mz - vz
        if dx * dx + dy * dy + dz * dz <= r2:
            if _q2_los_clear(
                headnodes, model_origins, node_planes, node_children,
                leaf_firstbrush, leaf_numbrushes, leafbrushes,
                brush_firstside, brush_numsides, brush_contents,
                brushside_planes, brushside_texinfo, texinfo_flags,
                plane_normals, plane_dists, plane_types,
                vx, vy, ez, mx, my, mz + body, contentmask,
            ):
                out[k] = True
    return out


@njit(cache=True)
def _los_mask_from_points_q2(
    headnodes, model_origins, node_planes, node_children,
    leaf_firstbrush, leaf_numbrushes, leafbrushes,
    brush_firstside, brush_numsides, brush_contents,
    brushside_planes, brushside_texinfo, texinfo_flags,
    plane_normals, plane_dists, plane_types,
    src_pts, P, idx_arr, max_range, eye, body, contentmask,
):
    """Q2 BSP38 boolean mask over idx_arr where ANY point in src_pts sees P[m]."""
    M = len(idx_arr)
    S = len(src_pts)
    out = np.zeros(M, np.bool_)
    r2 = max_range * max_range
    for k in range(M):
        m = idx_arr[k]
        mx, my, mz = P[m, 0], P[m, 1], P[m, 2]
        tbz = mz + body
        for s in range(S):
            sx, sy, sz = src_pts[s, 0], src_pts[s, 1], src_pts[s, 2]
            dx = mx - sx
            dy = my - sy
            dz = mz - sz
            if dx * dx + dy * dy + dz * dz <= r2:
                if _q2_los_clear(
                    headnodes, model_origins, node_planes, node_children,
                    leaf_firstbrush, leaf_numbrushes, leafbrushes,
                    brush_firstside, brush_numsides, brush_contents,
                    brushside_planes, brushside_texinfo, texinfo_flags,
                    plane_normals, plane_dists, plane_types,
                    sx, sy, sz + eye, mx, my, tbz, contentmask,
                ):
                    out[k] = True
                    break
    return out


@njit(cache=True)
def _max_los_to_target_q2(
    headnodes, model_origins, node_planes, node_children,
    leaf_firstbrush, leaf_numbrushes, leafbrushes,
    brush_firstside, brush_numsides, brush_contents,
    brushside_planes, brushside_texinfo, texinfo_flags,
    plane_normals, plane_dists, plane_types,
    P, idx_arr, tx, ty, tz, eye, body, contentmask,
):
    """Longest 2D distance from any node in idx_arr with Q2 eye-to-body LOS to (tx, ty, tz)."""
    best = 0.0
    tbz = tz + body
    for k in range(len(idx_arr)):
        m = idx_arr[k]
        mx, my, mz = P[m, 0], P[m, 1], P[m, 2]
        d = math.sqrt((mx - tx) ** 2 + (my - ty) ** 2)
        if d <= best:
            continue
        if _q2_los_clear(
            headnodes, model_origins, node_planes, node_children,
            leaf_firstbrush, leaf_numbrushes, leafbrushes,
            brush_firstside, brush_numsides, brush_contents,
            brushside_planes, brushside_texinfo, texinfo_flags,
            plane_normals, plane_dists, plane_types,
            mx, my, mz + eye, tx, ty, tbz, contentmask,
        ):
            best = d
    return best


@njit(cache=True)
def _q2_box_clear(
    headnodes, model_origins, node_planes, node_children,
    leaf_firstbrush, leaf_numbrushes, leafbrushes,
    brush_firstside, brush_numsides, brush_contents,
    brushside_planes, brushside_texinfo, texinfo_flags,
    plane_normals, plane_dists, plane_types,
    sx, sy, sz, ex, ey, ez, minx, miny, minz, maxx, maxy, maxz, contentmask,
):
    """True when Q2 standing box can sweep linearly from (sx,sy,sz) to (ex,ey,ez) cleanly."""
    if len(headnodes) == 1:
        _, ss, frac, _, _, _, _, _, _, _, _, _, _ = trace.q2_box_trace(
            headnodes[0], node_planes, node_children,
            leaf_firstbrush, leaf_numbrushes, leafbrushes,
            brush_firstside, brush_numsides, brush_contents,
            brushside_planes, brushside_texinfo, texinfo_flags,
            plane_normals, plane_dists, plane_types,
            sx, sy, sz, ex, ey, ez,
            minx, miny, minz, maxx, maxy, maxz, contentmask,
        )
    else:
        _, ss, frac, _, _, _, _, _, _, _, _, _, _ = trace.q2_box_trace_multi(
            headnodes, model_origins, node_planes, node_children,
            leaf_firstbrush, leaf_numbrushes, leafbrushes,
            brush_firstside, brush_numsides, brush_contents,
            brushside_planes, brushside_texinfo, texinfo_flags,
            plane_normals, plane_dists, plane_types,
            sx, sy, sz, ex, ey, ez,
            minx, miny, minz, maxx, maxy, maxz, contentmask,
        )
    return (not ss) and (frac == 1.0)


@njit(cache=True)
def _q2_grapple_flight_dist(
    headnodes, model_origins, node_planes, node_children,
    leaf_firstbrush, leaf_numbrushes, leafbrushes,
    brush_firstside, brush_numsides, brush_contents,
    brushside_planes, brushside_texinfo, texinfo_flags,
    plane_normals, plane_dists, plane_types,
    ax, ay, az, bx, by, bz, max_range, eye, body, hang_dist, hook_mask, surf_sky,
):
    """Return shortest valid Q2 grapple hook flight distance (u) from A's eye to a non-sky
    solid anchor within `hang_dist` (64u) of B's body center `(bx, by, bz + body)`, or -1.0.

    Matches ThreeWave Q2 CTF (`ctf/g_ctf.c:1211-1452`):
    - Hook projectile flies in a straight line (point trace against `MASK_SOLID`).
    - Hitting `SURF_SKY` releases the hook (rejected).
    - Valid anchor must be within `hang_dist` (64u, where grapple enters HANG state) of B.
    """
    ex, ey, ez = ax, ay, az + eye
    tx, ty, tz = bx, by, bz + body
    dx = tx - ex
    dy = ty - ey
    dz = tz - ez
    L = math.sqrt(dx * dx + dy * dy + dz * dz)
    if L <= 1.0 or L > max_range:
        return -1.0

    best_flight = -1.0
    hang2 = (hang_dist + 1e-3) * (hang_dist + 1e-3)
    max_r = max_range + 1e-3
    ux, uy, uz = dx / L, dy / L, dz / L
    ext_len = L + hang_dist
    if ext_len > max_range:
        ext_len = max_range

    # 3 candidate straight-line aim rays from A's eye:
    # 0: through B's torso up to +hang_dist past B (walls, columns, ledge lips)
    # 1: onto B's floor surface (bz - 0.5 pierces floor plane at bz without early flat-floor clip)
    # 2: onto ceiling/overhang directly above B (up to +hang_dist above B's torso; +0.5 pierces exact plane)
    for ray_k in range(3):
        if ray_k == 0:
            rx = ex + ux * ext_len
            ry = ey + uy * ext_len
            rz = ez + uz * ext_len
        elif ray_k == 1:
            rx = bx
            ry = by
            rz = bz - 0.5
        else:
            rx = bx
            ry = by
            rz = tz + hang_dist + 0.5

        if len(headnodes) == 1:
            _, ss, frac, hx, hy, hz, _, _, _, _, _, sflags, _ = trace.q2_box_trace(
                headnodes[0], node_planes, node_children,
                leaf_firstbrush, leaf_numbrushes, leafbrushes,
                brush_firstside, brush_numsides, brush_contents,
                brushside_planes, brushside_texinfo, texinfo_flags,
                plane_normals, plane_dists, plane_types,
                ex, ey, ez, rx, ry, rz,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, hook_mask,
            )
        else:
            _, ss, frac, hx, hy, hz, _, _, _, _, _, sflags, _ = trace.q2_box_trace_multi(
                headnodes, model_origins, node_planes, node_children,
                leaf_firstbrush, leaf_numbrushes, leafbrushes,
                brush_firstside, brush_numsides, brush_contents,
                brushside_planes, brushside_texinfo, texinfo_flags,
                plane_normals, plane_dists, plane_types,
                ex, ey, ez, rx, ry, rz,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, hook_mask,
            )
        if ss or frac >= 1.0:
            continue
        if (sflags & surf_sky) != 0:
            continue
        # Anchor must be within hang_dist (64u) of target B's body center
        hd2 = (hx - tx) ** 2 + (hy - ty) ** 2 + (hz - tz) ** 2
        if hd2 > hang2:
            continue
        fd = math.sqrt((hx - ex) ** 2 + (hy - ey) ** 2 + (hz - ez) ** 2)
        if fd > max_r:
            continue
        if best_flight < 0.0 or fd < best_flight:
            best_flight = fd
    return best_flight


@njit(cache=True)
def _build_hook_edges_q2(
    headnodes, model_origins, node_planes, node_children,
    leaf_firstbrush, leaf_numbrushes, leafbrushes,
    brush_firstside, brush_numsides, brush_contents,
    brushside_planes, brushside_texinfo, texinfo_flags,
    plane_normals, plane_dists, plane_types,
    P, wp_ids, min_range, max_range, eye, body, hang_dist,
    minx, miny, minz, maxx, maxy, maxz, player_mask, hook_mask, surf_sky,
):
    """Compute Q2 ThreeWave grapple edges between waypoint floor nodes.

    Each edge `(u, v, pull_dist, flight_dist)` requires:
    - Clear Q2 standing-box flight path from A to B (straight pull, or vertical climb+over
      when `dz > 24u`).
    - A straight-line hook ray from A's eye hitting a non-sky solid surface within
      `hang_dist` (64u) of B's body center.
    Keeps up to one longest clear edge per (12 azimuth x 3 elevation) sector plus all
    edges landing on the flags (indices 0 and 1).
    """
    W = len(wp_ids)
    min2 = min_range * min_range
    max2 = max_range * max_range
    out_u = []
    out_v = []
    out_pull = []
    out_flight = []
    NBINS = 36
    best_v = np.full(NBINS, -1, np.int64)
    best_pull = np.zeros(NBINS, np.float64)
    best_flight = np.zeros(NBINS, np.float64)

    # Pre-filter waypoint takeoff/landing z offsets (prefer +40u lift, fallback +25u for low ceilings)
    wp_z = np.full(W, -1e9, np.float64)
    for k in range(W):
        idx = wp_ids[k]
        px, py, pz = P[idx, 0], P[idx, 1], P[idx, 2]
        if _q2_box_clear(
            headnodes, model_origins, node_planes, node_children,
            leaf_firstbrush, leaf_numbrushes, leafbrushes,
            brush_firstside, brush_numsides, brush_contents,
            brushside_planes, brushside_texinfo, texinfo_flags,
            plane_normals, plane_dists, plane_types,
            px, py, pz + 25.0, px, py, pz + 40.0,
            minx, miny, minz, maxx, maxy, maxz, player_mask,
        ):
            wp_z[k] = pz + 40.0
        elif _q2_box_clear(
            headnodes, model_origins, node_planes, node_children,
            leaf_firstbrush, leaf_numbrushes, leafbrushes,
            brush_firstside, brush_numsides, brush_contents,
            brushside_planes, brushside_texinfo, texinfo_flags,
            plane_normals, plane_dists, plane_types,
            px, py, pz + 25.0, px, py, pz + 25.0,
            minx, miny, minz, maxx, maxy, maxz, player_mask,
        ):
            wp_z[k] = pz + 25.0

    for a in range(W):
        az_fly = wp_z[a]
        if az_fly < -1e8:
            continue
        u = wp_ids[a]
        ax, ay, az = P[u, 0], P[u, 1], P[u, 2]
        for k in range(NBINS):
            best_v[k] = -1
            best_pull[k] = 0.0
            best_flight[k] = 0.0
        for b in range(W):
            if a == b:
                continue
            bz_fly = wp_z[b]
            if bz_fly < -1e8:
                continue
            v = wp_ids[b]
            bx, by, bz = P[v, 0], P[v, 1], P[v, 2]
            dx = bx - ax
            dy = by - ay
            dz = bz - az
            d2 = dx * dx + dy * dy + dz * dz
            if d2 < min2 or d2 > max2:
                continue
            d = math.sqrt(d2)
            az_bin = int(math.floor((math.atan2(dy, dx) + math.pi) / (2.0 * math.pi) * 12.0)) % 12
            el_bin = 0 if dz < -32.0 else (2 if dz > 32.0 else 1)
            sec = az_bin * 3 + el_bin
            if b >= 2 and d <= best_pull[sec]:
                continue
            flight_d = _q2_grapple_flight_dist(
                headnodes, model_origins, node_planes, node_children,
                leaf_firstbrush, leaf_numbrushes, leafbrushes,
                brush_firstside, brush_numsides, brush_contents,
                brushside_planes, brushside_texinfo, texinfo_flags,
                plane_normals, plane_dists, plane_types,
                ax, ay, az, bx, by, bz, max_range, eye, body, hang_dist, hook_mask, surf_sky,
            )
            if flight_d < 0.0:
                continue
            flight_ok = _q2_box_clear(
                headnodes, model_origins, node_planes, node_children,
                leaf_firstbrush, leaf_numbrushes, leafbrushes,
                brush_firstside, brush_numsides, brush_contents,
                brushside_planes, brushside_texinfo, texinfo_flags,
                plane_normals, plane_dists, plane_types,
                ax, ay, az_fly, bx, by, bz_fly,
                minx, miny, minz, maxx, maxy, maxz, player_mask,
            )
            if not flight_ok and dz > 24.0:
                hi_z = bz_fly
                if (_q2_box_clear(
                    headnodes, model_origins, node_planes, node_children,
                    leaf_firstbrush, leaf_numbrushes, leafbrushes,
                    brush_firstside, brush_numsides, brush_contents,
                    brushside_planes, brushside_texinfo, texinfo_flags,
                    plane_normals, plane_dists, plane_types,
                    ax, ay, az + 25.0, ax, ay, hi_z,
                    minx, miny, minz, maxx, maxy, maxz, player_mask,
                ) and _q2_box_clear(
                    headnodes, model_origins, node_planes, node_children,
                    leaf_firstbrush, leaf_numbrushes, leafbrushes,
                    brush_firstside, brush_numsides, brush_contents,
                    brushside_planes, brushside_texinfo, texinfo_flags,
                    plane_normals, plane_dists, plane_types,
                    ax, ay, hi_z, bx, by, hi_z,
                    minx, miny, minz, maxx, maxy, maxz, player_mask,
                )):
                    flight_ok = True
            if not flight_ok:
                continue
            if b < 2:
                out_u.append(u)
                out_v.append(v)
                out_pull.append(d)
                out_flight.append(flight_d)
            elif d > best_pull[sec]:
                best_pull[sec] = d
                best_flight[sec] = flight_d
                best_v[sec] = v
        for k in range(NBINS):
            if best_v[k] >= 0:
                out_u.append(u)
                out_v.append(best_v[k])
                out_pull.append(best_pull[k])
                out_flight.append(best_flight[k])
    return out_u, out_v, out_pull, out_flight


# ------------------------------------------------------------------ graph helpers
def _dijk_single(adj, start, goal, forbidden=None):
    """Shortest path from start to goal avoiding forbidden node ids (except start/goal)."""
    dist = {start: 0.0}
    prev = {}
    prev_kind = {}
    h = [(0.0, start)]
    while h:
        d, u = heapq.heappop(h)
        if u == goal:
            path = [u]
            kinds = []
            while path[-1] != start:
                kinds.append(prev_kind[path[-1]])
                path.append(prev[path[-1]])
            path.reverse()
            kinds.reverse()
            return d, path, kinds
        if d > dist.get(u, 1e18):
            continue
        for v, c, k in adj[u]:
            if forbidden and v in forbidden and v != goal and v != start:
                continue
            nd = d + c
            if nd < dist.get(v, 1e18):
                dist[v] = nd
                prev[v] = u
                prev_kind[v] = k
                heapq.heappush(h, (nd, v))
    return None, None, None


def _dijk_all(adj, start):
    """Single-source shortest-path distances from start."""
    dist = {start: 0.0}
    h = [(0.0, start)]
    while h:
        d, u = heapq.heappop(h)
        if d > dist.get(u, 1e18):
            continue
        for v, c, _ in adj[u]:
            nd = d + c
            if nd < dist.get(v, 1e18):
                dist[v] = nd
                heapq.heappush(h, (nd, v))
    return dist


def _shell_exit_components(adj_undir, dist, radius, target_node=None, cont_margin=256.0):
    """Return sorted sizes of shell components at `radius` that continue outward.

    Dead-end room corners/alcoves are pruned by requiring each shell component
    to have a path staying outside (`d >= radius - 24`) to `target_node` (when
    reachable) or at least `radius + cont_margin` from the flag.
    """
    outer = {u for u, d in dist.items() if d >= radius - 24.0}
    shell = {u for u, d in dist.items() if radius - 24.0 <= d <= radius + 40.0}
    if not shell:
        return []
    use_target = (target_node is not None) and (target_node in outer)
    far_thresh = radius + cont_margin
    seen = set()
    sizes = []
    for u in shell:
        if u in seen:
            continue
        comp = []
        st = [u]
        seen.add(u)
        while st:
            x = st.pop()
            comp.append(x)
            for v, _ in adj_undir[x]:
                if v in shell and v not in seen:
                    seen.add(v)
                    st.append(v)
        if len(comp) < 3:
            continue
        vis_out = set(comp)
        st_out = list(comp)
        reaches_out = False
        while st_out:
            x = st_out.pop()
            if (use_target and x == target_node) or (not use_target and dist[x] >= far_thresh):
                reaches_out = True
                break
            for v, _ in adj_undir[x]:
                if v in outer and v not in vis_out:
                    vis_out.add(v)
                    st_out.append(v)
        if reaches_out:
            sizes.append(len(comp))
    sizes.sort(reverse=True)
    return sizes


def _count_flag_exits(adj_undir, flag_node, radius=None, target_node=None):
    """Estimate distinct passage exits leaving a flag room via outward-pruned geodesic shells.

    When `radius` is None (default), starts at 384u and advances through (512, 640, 768)
    only while the shell remains a single wide open-room interior (>= 64 cells, wider than
    a ~256u corridor), avoiding undercounting large open flag rooms without chasing
    downstream forks past a narrow single doorway. Pass an explicit `radius` for a fixed-
    radius shell check.
    """
    radii = (384.0, 512.0, 640.0, 768.0) if radius is None else (float(radius),)
    cont_margin = 256.0 if radius is None else min(256.0, max(48.0, 0.4 * float(radius)))
    max_d = None if target_node is not None else (max(radii) + cont_margin + 64.0)

    dist = {flag_node: 0.0}
    h = [(0.0, flag_node)]
    while h:
        d, u = heapq.heappop(h)
        if d > dist[u]:
            continue
        if max_d is not None and d > max_d:
            continue
        for v, c in adj_undir[u]:
            nd = d + c
            if nd < dist.get(v, 1e18) and (max_d is None or nd <= max_d):
                dist[v] = nd
                heapq.heappush(h, (nd, v))

    last_count = 0
    for r in radii:
        sizes = _shell_exit_components(
            adj_undir, dist, r, target_node=target_node, cont_margin=cont_margin
        )
        if not sizes:
            break
        last_count = len(sizes)
        if last_count >= 2:
            return last_count
        # Single component narrower than a wide open room (< 64 cells in a 64u-thick shell):
        # we have already passed through a single doorway/corridor, so stop here.
        if sizes[0] < 64:
            return 1
    return last_count


def _geodesic_progress(adj_undir, f1, f2, N):
    """Harmonic/geodesic progress g in [0, 1] between f1 (0) and f2 (1).
    Works identically on straight, curved, L-shaped, and U-shaped CTF layouts."""
    d1 = _dijk_all(adj_undir, f1)
    d2 = _dijk_all(adj_undir, f2)
    g = np.full(N, -1.0, dtype=np.float64)
    for u in range(N):
        if u in d1 and u in d2:
            denom = d1[u] + d2[u]
            g[u] = 0.5 if denom <= 1e-6 else d1[u] / denom
    return g


def _sample_path_points(P, path, band_set, min_step=48.0):
    """Subsample points along the portion of path inside band_set (always keeping endpoints)."""
    in_band = [n for n in path if n in band_set]
    if not in_band:
        return np.zeros((0, 3), dtype=np.float64)
    kept = [in_band[0]]
    last = P[in_band[0]]
    for n in in_band[1:-1]:
        if np.linalg.norm(P[n] - last) >= min_step:
            kept.append(n)
            last = P[n]
    if in_band[-1] != kept[-1]:
        kept.append(in_band[-1])
    return P[kept]


def analyze_band_routes(adj, f1, f2, P, band_nodes, los_fn_points, los_fn_single,
                        spatial_radius=384.0, max_los_routes=4, max_sp_routes=4,
                        vantage_grid=128.0):
    """Analyze LOS-separated routes, spatially-separated routes, and single-vantage chokes
    within a given geodesic band (e.g. midfield [0.30, 0.70] or full [0.15, 0.85]).

    Single-vantage checks are sampled deterministically across every ~`vantage_grid`-unit
    3D cell in the band plus waypoints along the shortest route (diagnostic sample, not an
    exhaustive proof over every 16u cell).

    los_fn_points(src_pts, band_nodes) -> bool array over band_nodes
    los_fn_single(v_pt, band_nodes) -> bool array over band_nodes
    """
    band_arr = np.asarray(band_nodes, dtype=np.int64)
    band_set = set(int(x) for x in band_arr)

    # 1. Iterative LOS-separated routes
    los_routes = []
    forb = set()
    for _ in range(max_los_routes):
        cost, path, kinds = _dijk_single(adj, f1, f2, forb)
        if cost is None:
            break
        los_routes.append((float(cost), path, kinds))
        src_pts = _sample_path_points(P, path, band_set, min_step=64.0)
        if len(src_pts) == 0 or len(band_arr) == 0:
            break
        mask = los_fn_points(src_pts, band_arr)
        for idx in np.nonzero(mask)[0]:
            forb.add(int(band_arr[idx]))

    # 2. Iterative spatially-separated routes (3D radius exclusion)
    sp_routes = []
    forb_sp = set()
    band_pts = P[band_arr] if len(band_arr) else np.zeros((0, 3))
    r2 = spatial_radius * spatial_radius
    for _ in range(max_sp_routes):
        cost, path, kinds = _dijk_single(adj, f1, f2, forb_sp)
        if cost is None:
            break
        sp_routes.append((float(cost), path, kinds))
        src_pts = _sample_path_points(P, path, band_set, min_step=48.0)
        if len(src_pts) == 0 or len(band_pts) == 0:
            break
        # Chunked distance check to avoid huge peak memory on very large maps
        blocked = np.zeros(len(band_arr), dtype=bool)
        for s0 in range(0, len(src_pts), 64):
            sub = src_pts[s0:s0 + 64]
            d2 = np.min(
                (band_pts[:, None, 0] - sub[None, :, 0]) ** 2
                + (band_pts[:, None, 1] - sub[None, :, 1]) ** 2
                + (band_pts[:, None, 2] - sub[None, :, 2]) ** 2,
                axis=1,
            )
            blocked |= (d2 <= r2)
        for idx in np.nonzero(blocked)[0]:
            forb_sp.add(int(band_arr[idx]))

    # 3. Single-vantage choke test (sampled): test ~20 route-1 points plus every ~128u
    # spatial voxel in the band to check if one standing defender sees every crossing.
    vantage_cuts_all = False
    worst_bypass = None
    worst_vantage_pos = None
    if los_routes and len(band_arr):
        base_cost = los_routes[0][0]
        p1_set = set(los_routes[0][1])
        worst_bypass = base_cost
        p1_band = [n for n in los_routes[0][1] if n in band_set]
        p1_band_arr = np.asarray(p1_band, dtype=np.int64)
        cands = []
        if p1_band:
            stride = max(1, len(p1_band) // 20)
            cands.extend(p1_band[::stride])
        seen_cells = set()
        for n_id in band_arr:
            idx_n = int(n_id)
            cell = (
                int(round(P[idx_n, 0] / vantage_grid)),
                int(round(P[idx_n, 1] / vantage_grid)),
                int(round(P[idx_n, 2] / vantage_grid)),
            )
            if cell not in seen_cells:
                seen_cells.add(cell)
                cands.append(idx_n)
        cands = list(dict.fromkeys(cands))
        for v_id in cands:
            # Cheap exact pre-filter: a vantage that cannot see any node on route 1
            # inside the band cannot block or lengthen route 1, so skip the full band sweep.
            if len(p1_band_arr) == 0 or not np.any(los_fn_single(P[v_id], p1_band_arr)):
                continue
            mask = los_fn_single(P[v_id], band_arr)
            seen_v = set(int(band_arr[idx]) for idx in np.nonzero(mask)[0])
            if not seen_v or seen_v.isdisjoint(p1_set):
                continue
            cv, _, _ = _dijk_single(adj, f1, f2, seen_v)
            if cv is None:
                vantage_cuts_all = True
                worst_bypass = None
                worst_vantage_pos = tuple(round(float(x)) for x in P[v_id])
                break
            if cv > worst_bypass:
                worst_bypass = float(cv)
                worst_vantage_pos = tuple(round(float(x)) for x in P[v_id])

    # 4. Lateral & vertical separation between first two LOS-separated routes
    lat_sep = 0.0
    vert_sep = 0.0
    if len(los_routes) >= 2:
        p1b = [n for n in los_routes[0][1] if n in band_set]
        p2b = [n for n in los_routes[1][1] if n in band_set]
        if p1b and p2b:
            pts1 = P[p1b]
            pts2 = P[p2b]
            # Median 2D distance from each point on route 2 to closest point on route 1
            dxy = np.min(
                np.hypot(pts2[:, None, 0] - pts1[None, :, 0],
                         pts2[:, None, 1] - pts1[None, :, 1]),
                axis=1,
            )
            lat_sep = float(np.median(dxy))
            vert_sep = float(abs(np.median(pts2[:, 2]) - np.median(pts1[:, 2])))

    return dict(
        los_routes=los_routes,
        sp_routes=sp_routes,
        vantage_cuts_all=vantage_cuts_all,
        worst_bypass=worst_bypass,
        worst_vantage_pos=worst_vantage_pos,
        lat_sep=lat_sep,
        vert_sep=vert_sep,
    )


def _find_flag_node(B, cl, P, R_mask):
    """Locate the floor node closest to a CTF flag entity."""
    for e in B.ents:
        if e.get('classname') == cl:
            o = vprofile.origin(e)
            cand = np.nonzero(R_mask)[0]
            if len(cand) == 0:
                cand = np.arange(len(P))
            # Prefer close in XY and near feet height
            dx = P[cand, 0] - o[0]
            dy = P[cand, 1] - o[1]
            dz = np.abs(P[cand, 2] - (o[2] - 16.0))
            near = (np.abs(dx) <= 64.0) & (np.abs(dy) <= 64.0) & (dz <= 96.0)
            if np.any(near):
                sub = cand[near]
                sc = np.hypot(P[sub, 0] - o[0], P[sub, 1] - o[1]) + np.abs(P[sub, 2] - (o[2] - 16.0))
                return int(sub[int(np.argmin(sc))]), o
            d3 = np.linalg.norm(P[cand] - o, axis=1)
            return int(cand[int(np.argmin(d3))]), o
    return None, None


def _build_walk_time_graph(adj_walk, *, walk_speed=WALK_SPEED, swim_speed=SWIM_SPEED,
                           tele_cost_s=TELE_COST_S):
    """Build a time-weighted (seconds) graph for walk/jump/drop/pad, swimming, and teleporters."""
    adj_t = defaultdict(list)
    for u, edges in adj_walk.items():
        for v, c, k in edges:
            if k == 'tele':
                t = tele_cost_s
            elif k == 'swim':
                t = c / swim_speed
            else:
                t = c / walk_speed
            adj_t[u].append((v, t, k))
    return adj_t


def _build_hook_time_graph(adj_walk_t, nodes, P, R_walk, f1, f2,
                           roots, B, roots0, *, cmodel=None):
    """Extend a walk+swim+tele time graph (seconds) with QW grapple hook swings/climbs
    between spatial waypoints."""
    if cmodel is None:
        cmodel = ctf_model(games.QW)
    adj_t = defaultdict(list, {u: list(edges) for u, edges in adj_walk_t.items()})

    # Select waypoints: ~128u spatial stride across all floor nodes (including ledges
    # unreachable on foot so hook-only climbs and hook-gated routes are modeled),
    # with flags always placed first at indices 0 and 1.
    wp_extra = set()
    for n, (i, j, _f) in enumerate(nodes):
        if (i % 8 == 0) and (j % 8 == 0) and n not in (f1, f2):
            wp_extra.add(n)
    wp_ids = np.array([f1, f2] + sorted(wp_extra), dtype=np.int64)

    hu, hv, hd = _build_hook_edges(
        roots, B.cplane, B.cchild, roots0, B.nplane, B.nchild, B.lcont, B.pn, B.pd,
        P, wp_ids, cmodel['hook_min_range'], cmodel['hook_max_range'], float(cmodel['eye']),
    )
    hook_latch_s = float(cmodel['hook_latch_s'])
    hook_speed = float(cmodel['hook_speed'])
    for u, v, d in zip(hu, hv, hd):
        t = hook_latch_s + d / hook_speed
        adj_t[int(u)].append((int(v), t, 'hook'))

    return adj_t, len(hu)


def _build_hook_time_graph_q2(adj_walk_t, nodes, P, f1, f2, B, cmodel):
    """Extend a Q2 walk+swim+tele time graph (seconds) with ThreeWave grapple pull edges.

    Each edge costs `flight_dist / 650 + pull_dist / 650`, where the hook flies in a
    straight line to a non-sky solid surface within 64u of the destination.
    """
    adj_t = defaultdict(list, {u: list(edges) for u, edges in adj_walk_t.items()})
    wp_extra = set()
    for n, (i, j, _f) in enumerate(nodes):
        if (i % 8 == 0) and (j % 8 == 0) and n not in (f1, f2):
            wp_extra.add(n)
    wp_ids = np.array([f1, f2] + sorted(wp_extra), dtype=np.int64)

    tr = B.tracer
    col = tr.col
    sbox = games.Q2.standing_box
    hu, hv, hpull, hflight = _build_hook_edges_q2(
        tr.headnodes, tr.model_origins, col.node_planes, col.node_children,
        col.leaf_firstbrush, col.leaf_numbrushes, col.leafbrushes,
        col.brush_firstside, col.brush_numsides, col.brush_contents,
        col.brushside_planes, col.brushside_texinfo, col.texinfo_flags,
        col.plane_normals, col.plane_dists, col.plane_types,
        P, wp_ids,
        float(cmodel['hook_min_range']), float(cmodel['hook_max_range']),
        float(cmodel['eye']), float(cmodel['body']), float(cmodel['hook_hang_dist']),
        float(sbox.mins[0]), float(sbox.mins[1]), float(sbox.mins[2]),
        float(sbox.maxs[0]), float(sbox.maxs[1]), float(sbox.maxs[2]),
        np.int32(trace.MASK_PLAYERSOLID), np.int32(trace.MASK_SOLID), np.int32(trace.SURF_SKY),
    )
    flight_speed = float(cmodel['hook_flight_speed'])
    pull_speed = float(cmodel['hook_pull_speed'])
    for u, v, dp, df in zip(hu, hv, hpull, hflight):
        t = df / flight_speed + dp / pull_speed
        adj_t[int(u)].append((int(v), t, 'hook'))

    return adj_t, len(hu)


def _bsp_has_ctf_flags(path):
    """Fast BSP entity-lump pre-check so non-CTF maps fail before running vprofile."""
    try:
        entities = bspfile.read_entities(path, allowed=_ALLOWED_BSP_FORMATS)
    except bspfile.UnsupportedBSPVersionError:
        raise
    except bspfile.BSPError:
        return True  # let vprofile.BSP report malformed-file errors
    classes = {e.get('classname') for e in entities}
    return 'item_flag_team1' in classes and 'item_flag_team2' in classes


# ------------------------------------------------------------------ main profile
def ctf_profile(path, name=None, with_hook=True, vantage_grid=128.0):
    """Profile a compiled CTF BSP (BSP29/BSP2/IBSP38/QBSP38) for route topology, flag exposure, and walk/hook travel."""
    if vantage_grid <= 0:
        raise ValueError(f'vantage_grid must be positive, got {vantage_grid}')
    if os.path.isfile(path) and not _bsp_has_ctf_flags(path):
        raise ValueError(f'{path}: missing item_flag_team1 or item_flag_team2')
    name = name or os.path.splitext(os.path.basename(path))[0]
    vp = vprofile.profile(path, name=name, with_navigation=True)
    nav = vp.pop('_navigation')
    draw_d = vp.pop('_draw')
    vp.pop('_check')
    B = nav['bsp']
    is_q2 = bool(getattr(B, 'is_q2', False))
    cmodel = ctf_model(games.Q2 if is_q2 else games.QW)
    eye_h = float(cmodel['eye'])
    body_h = float(cmodel['body'])
    adj_walk = nav['adjacency']
    nodes = draw_d['nodes']
    x0, y0 = draw_d['x0'], draw_d['y0']
    R_init = np.array(draw_d['R'], dtype=bool)
    N = len(nodes)

    P = np.zeros((N, 3), dtype=np.float64)
    for n, (i, j, f) in enumerate(nodes):
        P[n, 0] = x0 + i * C + 8.0
        P[n, 1] = y0 + j * C + 8.0
        P[n, 2] = f

    if is_q2:
        tr = B.tracer
        col = tr.col
        q2_mask = np.int32(trace.MASK_SOLID)
        roots = None
        roots0 = None
    else:
        # Collect hull-1 and hull-0 roots for LOS and hook kernels (swim edges are already in nav)
        m0 = B.models[0]
        roots = [int(m0['h'][1])]
        roots0 = [int(m0['h'][0])]
        for e in B.ents:
            if e.get('classname') == 'func_wall' and vprofile.model_index(e):
                mi = vprofile.model_index(e)
                roots.append(int(B.models[mi]['h'][1]))
                orig_s = e.get('origin', '').strip()
                if not orig_s or all(abs(float(t)) < 1e-6 for t in orig_s.split()[:3]):
                    roots0.append(int(B.models[mi]['h'][0]))
        roots = np.array(roots, np.int64)
        roots0 = np.array(roots0, np.int64)
    swim_edges = int(nav['swim_edges'])

    f1, o1 = _find_flag_node(B, 'item_flag_team1', P, R_init)
    f2, o2 = _find_flag_node(B, 'item_flag_team2', P, R_init)
    if f1 is None or f2 is None:
        raise ValueError(f'{path}: missing item_flag_team1 or item_flag_team2')

    # Walk+swim reachability expanded from flags and spawns
    R_walk = R_init.copy()
    dq = deque(int(x) for x in np.nonzero(R_walk)[0])
    for fn in (f1, f2):
        if not R_walk[fn]:
            R_walk[fn] = True
            dq.append(fn)
    while dq:
        u = dq.popleft()
        for v, _, _ in adj_walk[u]:
            if not R_walk[v]:
                R_walk[v] = True
                dq.append(v)

    # Undirected walk graph (excluding teleporters for exits, including all for geodesic progress)
    adj_u_all = defaultdict(list)
    adj_u_notele = defaultdict(list)
    for u in range(N):
        if not R_walk[u]:
            continue
        for v, c, k in adj_walk[u]:
            if not R_walk[v]:
                continue
            adj_u_all[u].append((v, c, k))
            adj_u_all[v].append((u, c, k))
            if k != 'tele':
                adj_u_notele[u].append((v, c))
                adj_u_notele[v].append((u, c))

    gap2d = float(np.hypot(P[f2, 0] - P[f1, 0], P[f2, 1] - P[f1, 1]))
    gap3d = float(np.linalg.norm(P[f2] - P[f1]))

    L12, path12, _ = _dijk_single(adj_walk, f1, f2)
    L21, path21, _ = _dijk_single(adj_walk, f2, f1)
    walk_connected = (L12 is not None) and (L21 is not None)

    adj_walk_t = _build_walk_time_graph(
        adj_walk,
        walk_speed=cmodel['walk_speed'],
        swim_speed=cmodel['swim_speed'],
        tele_cost_s=cmodel['tele_cost_s'],
    )
    WT12, _, _ = _dijk_single(adj_walk_t, f1, f2)
    WT21, _, _ = _dijk_single(adj_walk_t, f2, f1)

    exits1 = _count_flag_exits(adj_u_notele, f1, target_node=f2)
    exits2 = _count_flag_exits(adj_u_notele, f2, target_node=f1)

    reach_idx = np.nonzero(R_walk)[0].astype(np.int64)
    if is_q2:
        flag1_los = float(_max_los_to_target_q2(
            tr.headnodes, tr.model_origins, col.node_planes, col.node_children,
            col.leaf_firstbrush, col.leaf_numbrushes, col.leafbrushes,
            col.brush_firstside, col.brush_numsides, col.brush_contents,
            col.brushside_planes, col.brushside_texinfo, col.texinfo_flags,
            col.plane_normals, col.plane_dists, col.plane_types,
            P, reach_idx, P[f1, 0], P[f1, 1], P[f1, 2], eye_h, body_h, q2_mask,
        ))
        flag2_los = float(_max_los_to_target_q2(
            tr.headnodes, tr.model_origins, col.node_planes, col.node_children,
            col.leaf_firstbrush, col.leaf_numbrushes, col.leafbrushes,
            col.brush_firstside, col.brush_numsides, col.brush_contents,
            col.brushside_planes, col.brushside_texinfo, col.texinfo_flags,
            col.plane_normals, col.plane_dists, col.plane_types,
            P, reach_idx, P[f2, 0], P[f2, 1], P[f2, 2], eye_h, body_h, q2_mask,
        ))
        flags_mut_los = bool(_q2_los_clear(
            tr.headnodes, tr.model_origins, col.node_planes, col.node_children,
            col.leaf_firstbrush, col.leaf_numbrushes, col.leafbrushes,
            col.brush_firstside, col.brush_numsides, col.brush_contents,
            col.brushside_planes, col.brushside_texinfo, col.texinfo_flags,
            col.plane_normals, col.plane_dists, col.plane_types,
            P[f1, 0], P[f1, 1], P[f1, 2] + eye_h,
            P[f2, 0], P[f2, 1], P[f2, 2] + body_h, q2_mask,
        ))

        def los_pts(src_pts, b_arr):
            return _los_mask_from_points_q2(
                tr.headnodes, tr.model_origins, col.node_planes, col.node_children,
                col.leaf_firstbrush, col.leaf_numbrushes, col.leafbrushes,
                col.brush_firstside, col.brush_numsides, col.brush_contents,
                col.brushside_planes, col.brushside_texinfo, col.texinfo_flags,
                col.plane_normals, col.plane_dists, col.plane_types,
                src_pts, P, b_arr, LOS_ROUTE_RANGE, eye_h, body_h, q2_mask,
            )

        def los_one(v_pt, b_arr):
            return _los_mask_from_point_q2(
                tr.headnodes, tr.model_origins, col.node_planes, col.node_children,
                col.leaf_firstbrush, col.leaf_numbrushes, col.leafbrushes,
                col.brush_firstside, col.brush_numsides, col.brush_contents,
                col.brushside_planes, col.brushside_texinfo, col.texinfo_flags,
                col.plane_normals, col.plane_dists, col.plane_types,
                float(v_pt[0]), float(v_pt[1]), float(v_pt[2]), P, b_arr,
                VANTAGE_LOS_RANGE, eye_h, body_h, q2_mask,
            )
    else:
        flag1_los = float(_max_los_to_target(
            roots0, B.nplane, B.nchild, B.lcont, B.pn, B.pd, P, reach_idx,
            P[f1, 0], P[f1, 1], P[f1, 2], eye_h, body_h,
        ))
        flag2_los = float(_max_los_to_target(
            roots0, B.nplane, B.nchild, B.lcont, B.pn, B.pd, P, reach_idx,
            P[f2, 0], P[f2, 1], P[f2, 2], eye_h, body_h,
        ))
        flags_mut_los = bool(_los_multi(
            roots0, B.nplane, B.nchild, B.lcont, B.pn, B.pd,
            P[f1, 0], P[f1, 1], P[f1, 2] + eye_h,
            P[f2, 0], P[f2, 1], P[f2, 2] + body_h,
        ))

        # Fast numba LOS closures (world + func_wall hull 0; func_door remains open/transparent)
        def los_pts(src_pts, b_arr):
            return _los_mask_from_points(
                roots0, B.nplane, B.nchild, B.lcont, B.pn, B.pd, src_pts, P, b_arr,
                LOS_ROUTE_RANGE, eye_h, body_h,
            )

        def los_one(v_pt, b_arr):
            return _los_mask_from_point(
                roots0, B.nplane, B.nchild, B.lcont, B.pn, B.pd,
                float(v_pt[0]), float(v_pt[1]), float(v_pt[2]), P, b_arr,
                VANTAGE_LOS_RANGE, eye_h, body_h,
            )

    g_walk = _geodesic_progress(adj_u_all, f1, f2, N)
    mid_nodes_walk = np.nonzero(R_walk & (g_walk >= 0.30) & (g_walk <= 0.70))[0]
    full_nodes_walk = np.nonzero(R_walk & (g_walk >= 0.15) & (g_walk <= 0.85))[0]

    # Check if any central-mid node (0.35..0.65) can see either flag
    center_mid = np.nonzero(R_walk & (g_walk >= 0.35) & (g_walk <= 0.65))[0].astype(np.int64)
    if len(center_mid):
        if is_q2:
            mid_sees_f1 = bool(np.any(_los_mask_from_point_q2(
                tr.headnodes, tr.model_origins, col.node_planes, col.node_children,
                col.leaf_firstbrush, col.leaf_numbrushes, col.leafbrushes,
                col.brush_firstside, col.brush_numsides, col.brush_contents,
                col.brushside_planes, col.brushside_texinfo, col.texinfo_flags,
                col.plane_normals, col.plane_dists, col.plane_types,
                P[f1, 0], P[f1, 1], P[f1, 2], P, center_mid, 4096.0, eye_h, body_h, q2_mask,
            )))
            mid_sees_f2 = bool(np.any(_los_mask_from_point_q2(
                tr.headnodes, tr.model_origins, col.node_planes, col.node_children,
                col.leaf_firstbrush, col.leaf_numbrushes, col.leafbrushes,
                col.brush_firstside, col.brush_numsides, col.brush_contents,
                col.brushside_planes, col.brushside_texinfo, col.texinfo_flags,
                col.plane_normals, col.plane_dists, col.plane_types,
                P[f2, 0], P[f2, 1], P[f2, 2], P, center_mid, 4096.0, eye_h, body_h, q2_mask,
            )))
        else:
            mid_sees_f1 = bool(np.any(_los_mask_from_point(
                roots0, B.nplane, B.nchild, B.lcont, B.pn, B.pd,
                P[f1, 0], P[f1, 1], P[f1, 2], P, center_mid, 4096.0, eye_h, body_h,
            )))
            mid_sees_f2 = bool(np.any(_los_mask_from_point(
                roots0, B.nplane, B.nchild, B.lcont, B.pn, B.pd,
                P[f2, 0], P[f2, 1], P[f2, 2], P, center_mid, 4096.0, eye_h, body_h,
            )))
    else:
        mid_sees_f1 = False
        mid_sees_f2 = False

    walk_mid = None
    walk_full = None
    if walk_connected:
        walk_mid = analyze_band_routes(
            adj_walk, f1, f2, P, mid_nodes_walk, los_pts, los_one, vantage_grid=vantage_grid
        )
        walk_full = analyze_band_routes(
            adj_walk, f1, f2, P, full_nodes_walk, los_pts, los_one, vantage_grid=vantage_grid
        )

    # Hook / grapple-assisted analysis
    hook_info = None
    hook_draw = None
    if with_hook:
        if is_q2:
            adj_hook, hook_edge_count = _build_hook_time_graph_q2(
                adj_walk_t, nodes, P, f1, f2, B, cmodel,
            )
        else:
            adj_hook, hook_edge_count = _build_hook_time_graph(
                adj_walk_t, nodes, P, R_walk, f1, f2, roots, B, roots0, cmodel=cmodel,
            )
        T12, hpath12, hkinds12 = _dijk_single(adj_hook, f1, f2)
        T21, hpath21, hkinds21 = _dijk_single(adj_hook, f2, f1)
        hook_connected = (T12 is not None) and (T21 is not None)

        hook_mid = None
        if hook_connected:
            # Geodesic progress on hook graph
            R_hook = np.zeros(N, dtype=bool)
            dqh = deque([f1, f2])
            R_hook[f1] = R_hook[f2] = True
            while dqh:
                u = dqh.popleft()
                for v, _, _ in adj_hook[u]:
                    if not R_hook[v]:
                        R_hook[v] = True
                        dqh.append(v)
            adj_hu = defaultdict(list)
            for u in range(N):
                if not R_hook[u]:
                    continue
                for v, c, k in adj_hook[u]:
                    if R_hook[v]:
                        adj_hu[u].append((v, c, k))
                        adj_hu[v].append((u, c, k))
            g_hook = _geodesic_progress(adj_hu, f1, f2, N)
            mid_nodes_hook = np.nonzero(R_hook & (g_hook >= 0.30) & (g_hook <= 0.70))[0]
            hook_mid = analyze_band_routes(
                adj_hook, f1, f2, P, mid_nodes_hook, los_pts, los_one, vantage_grid=vantage_grid
            )

            def path_len_3d(path, kinds):
                return float(sum(
                    32.0 if kinds[k] == 'tele' else np.linalg.norm(P[path[k + 1]] - P[path[k]])
                    for k in range(len(path) - 1)
                ))

            h1_swings = sum(1 for k in hkinds12 if k == 'hook')
            h1_len = path_len_3d(hpath12, hkinds12)
            hlens = [round(r[0], 1) for r in hook_mid['los_routes']]
            hratios = [round(r[0] / T12, 2) for r in hook_mid['los_routes']] if T12 > 0 else []
            hook_info = dict(
                connected=True,
                unlocks_flags=not walk_connected,
                hook_edges=hook_edge_count,
                f1_to_f2_s=round(T12, 1),
                f2_to_f1_s=round(T21, 1),
                f1_to_f2_units=round(h1_len),
                swings_on_shortest=h1_swings,
                speedup_vs_walk=(round(WT12 / T12, 2) if (walk_connected and WT12 is not None and T12 > 0) else None),
                mid_los_route_count=len(hook_mid['los_routes']),
                mid_los_route_s=hlens,
                mid_los_route_ratios=hratios,
                mid_single_vantage_cuts_all=hook_mid['vantage_cuts_all'],
                mid_single_vantage_bypass_s=(None if hook_mid['worst_bypass'] is None
                                             else round(hook_mid['worst_bypass'], 1)),
                mid_single_vantage_bypass_ratio=(None if (hook_mid['worst_bypass'] is None or T12 <= 0)
                                                 else round(hook_mid['worst_bypass'] / T12, 2)),
            )
            hook_draw = dict(
                R_hook=R_hook,
                los_routes=hook_mid['los_routes'],
                worst_vantage_pos=hook_mid['worst_vantage_pos'],
                vantage_cuts_all=hook_mid['vantage_cuts_all'],
                worst_bypass=hook_mid['worst_bypass'],
            )
        else:
            hook_info = dict(
                connected=False,
                unlocks_flags=False,
                hook_edges=hook_edge_count,
                f1_to_f2_s=None if T12 is None else round(T12, 1),
                f2_to_f1_s=None if T21 is None else round(T21, 1),
            )

    ents = Counter(e.get('classname', '') for e in B.ents)
    title = next((e.get('message', '') for e in B.ents if e.get('classname') == 'worldspawn'), '')
    if is_q2:
        items_dict = dict(
            RL=ents['weapon_rocketlauncher'],
            RG=ents['weapon_railgun'],
            GL=ents['weapon_grenadelauncher'],
            HB=ents['weapon_hyperblaster'],
            CG=ents['weapon_chaingun'],
            BFG=ents['weapon_bfg'],
            BA=ents['item_armor_body'],
            CA=ents['item_armor_combat'],
            JA=ents['item_armor_jacket'],
            MH=ents['item_health_mega'],
            Quad=ents['item_quad'],
            Invuln=ents['item_invulnerability'],
            PShield=ents['item_power_shield'],
            PScreen=ents['item_power_screen'],
            TECH1=ents['item_tech1'],
            TECH2=ents['item_tech2'],
            TECH3=ents['item_tech3'],
            TECH4=ents['item_tech4'],
        )
        tech_counts = {games.Q2.ctf_items[cls].label: ents[cls] for cls in Q2_TECH_CLASSES}
        techs_summary = dict(
            placed=sum(tech_counts.values()),
            respawn_s=cmodel['tech_respawn_s'],
            counts=tech_counts,
        )
        func_doors = ents['func_door'] + ents['func_door_rotating']
    else:
        mh = sum(1 for e in B.ents if e.get('classname') == 'item_health' and (int(e.get('spawnflags', 0)) & 2))
        items_dict = dict(
            RL=ents['weapon_rocketlauncher'], LG=ents['weapon_lightning'],
            GL=ents['weapon_grenadelauncher'], RA=ents['item_armorInv'],
            YA=ents['item_armor2'], GA=ents['item_armor1'], MH=mh,
            Quad=ents['item_artifact_super_damage'],
            Pent=ents['item_artifact_invulnerability'],
            Ring=ents['item_artifact_invisibility'],
        )
        techs_summary = None
        func_doors = ents['func_door']

    walk_summary = dict(
        connected=walk_connected,
        f1_to_f2=None if L12 is None else round(L12),
        f2_to_f1=None if L21 is None else round(L21),
        f1_to_f2_s=None if WT12 is None else round(WT12, 1),
        f2_to_f1_s=None if WT21 is None else round(WT21, 1),
        asymmetry_ratio=(round(max(L12, L21) / max(min(L12, L21), 1.0), 2) if walk_connected else None),
        winding=(round(min(L12, L21) / max(gap2d, 1.0), 2) if walk_connected else None),
    )
    if walk_mid is not None:
        base_L = walk_mid['los_routes'][0][0]
        walk_summary.update(
            mid_los_route_count=len(walk_mid['los_routes']),
            mid_los_route_lens=[round(r[0]) for r in walk_mid['los_routes']],
            mid_los_route_ratios=[round(r[0] / base_L, 2) for r in walk_mid['los_routes']],
            mid_sp384_route_count=len(walk_mid['sp_routes']),
            mid_sp384_route_lens=[round(r[0]) for r in walk_mid['sp_routes']],
            mid_single_vantage_cuts_all=walk_mid['vantage_cuts_all'],
            mid_single_vantage_bypass_L=(None if walk_mid['worst_bypass'] is None
                                         else round(walk_mid['worst_bypass'])),
            mid_single_vantage_bypass_ratio=(None if walk_mid['worst_bypass'] is None
                                             else round(walk_mid['worst_bypass'] / base_L, 2)),
            mid_lat_sep=round(walk_mid['lat_sep']),
            mid_vert_sep=round(walk_mid['vert_sep']),
        )
    if walk_full is not None:
        base_L = walk_full['los_routes'][0][0]
        walk_summary.update(
            full_los_route_count=len(walk_full['los_routes']),
            full_los_route_lens=[round(r[0]) for r in walk_full['los_routes']],
            full_single_vantage_cuts_all=walk_full['vantage_cuts_all'],
            full_single_vantage_bypass_ratio=(None if walk_full['worst_bypass'] is None
                                              else round(walk_full['worst_bypass'] / base_L, 2)),
        )

    res = dict(
        map=name,
        game=cmodel['game'],
        walk_speed=cmodel['walk_speed'],
        title=title,
        # Scale & verticality from vprofile
        floor_area_k=vp['floor_area_k'],
        travel_median=vp['travel_median'],
        travel_p90=vp['travel_p90'],
        eff_levels=vp['eff_levels'],
        dominant_level=vp['dominant_level'],
        stacked_share=vp['stacked_share'],
        overlook_share=vp['overlook_share'],
        cross_level_sight=vp['cross_level_sight'],
        route_vert_per_1000=vp['route_vert_per_1000'],
        angled_walls=vp['angled_walls'],
        teleporters=vp['teleporters'],
        pads=vp['pads'],
        swim_edges=swim_edges,
        func_doors=func_doors,
        func_plats=ents['func_plat'],
        # Spawns & items
        spawns=dict(team1=ents['info_player_team1'], team2=ents['info_player_team2'],
                    dm=ents['info_player_deathmatch']),
        items=items_dict,
        # Flags
        flag_gap_2d=round(gap2d),
        flag_gap_3d=round(gap3d),
        flag_exits=[exits1, exits2],
        flag_max_los=[round(flag1_los), round(flag2_los)],
        flags_mutual_los=flags_mut_los,
        mid_sees_flag=(mid_sees_f1 or mid_sees_f2),
        # Routes
        vantage_grid=(int(vantage_grid) if float(vantage_grid).is_integer() else round(float(vantage_grid), 2)),
        walk=walk_summary,
        hook=hook_info,
    )
    if is_q2:
        res['techs'] = techs_summary
        if res['hook'] is not None:
            res['hook']['model'] = cmodel['hook_model']
    res['_draw'] = dict(
        P=P, R_walk=R_walk, f1=f1, f2=f2,
        walk_mid=walk_mid, hook_draw=hook_draw,
    )
    return res


def format_report(res, vantage_grid=None):
    """Human-readable diagnostic summary for one CTF map."""
    is_q2 = (res.get('game') == 'q2')
    w = res['walk']
    h = res.get('hook')
    vg = res.get('vantage_grid', 128) if vantage_grid is None else vantage_grid
    vg_lbl = f'{int(vg) if float(vg).is_integer() else round(float(vg), 2)}u grid'
    lines = []
    if is_q2:
        lines.append('game: q2')
    lines.append(f"CTF profile of {res['map']}" + (f" ({res['title']})" if res['title'] else '') + ':')
    lines.append(
        f"   scale: travel med {res['travel_median']} (p90 {res['travel_p90']}), "
        f"floor {res['floor_area_k']}k, eff_levels {res['eff_levels']}, "
        f"dom {res['dominant_level']}, stacked {res['stacked_share']}, "
        f"route_vert {res['route_vert_per_1000']}/1000u, teles {res['teleporters']}, pads {res['pads']}"
    )
    sp = res['spawns']
    it = res['items']
    if is_q2:
        techs = res.get('techs') or {}
        tc = techs.get('counts') or {f'TECH{i}': it.get(f'TECH{i}', 0) for i in range(1, 5)}
        t_placed = techs.get('placed', sum(tc.values()))
        t_respawn = int(round(techs.get('respawn_s', Q2_TECH_RESPAWN_S)))
        t_detail = (
            f"TECH1={tc.get('TECH1', 0)} TECH2={tc.get('TECH2', 0)} "
            f"TECH3={tc.get('TECH3', 0)} TECH4={tc.get('TECH4', 0)}"
            if t_placed else '0 placed (runtime dm spawn)'
        )
        lines.append(
            f"   spawns: {sp['team1']}v{sp['team2']} initial + {sp['dm']} dm respawns  |  "
            f"items: RL={it.get('RL', 0)} RG={it.get('RG', 0)} GL={it.get('GL', 0)} "
            f"HB={it.get('HB', 0)} CG={it.get('CG', 0)} BFG={it.get('BFG', 0)} "
            f"BA={it.get('BA', 0)} CA={it.get('CA', 0)} JA={it.get('JA', 0)} "
            f"MH={it.get('MH', 0)} Quad={it.get('Quad', 0)}"
        )
        lines.append(f"   techs: {t_detail} ({t_respawn}s respawn)")
    else:
        lines.append(
            f"   spawns: {sp['team1']}v{sp['team2']} base + {sp['dm']} dm  |  "
            f"items: RL={it['RL']} LG={it['LG']} GL={it['GL']} RA={it['RA']} YA={it['YA']} "
            f"GA={it['GA']} MH={it['MH']} Quad={it['Quad']}"
        )
    lines.append(
        f"   flags: gap {res['flag_gap_2d']}u, exits (shell) {res['flag_exits'][0]}/{res['flag_exits'][1]}, "
        f"max sightline {res['flag_max_los'][0]}u/{res['flag_max_los'][1]}u, "
        f"mutual_los={res['flags_mutual_los']}, mid_sees_flag={res['mid_sees_flag']}"
    )
    if w['connected']:
        mid_v = ('CUTS ALL' if w['mid_single_vantage_cuts_all']
                 else f"bypass {w['mid_single_vantage_bypass_L']}u ({w['mid_single_vantage_bypass_ratio']}x)")
        full_v = ('CUTS ALL' if w['full_single_vantage_cuts_all']
                  else f"bypass {w['full_single_vantage_bypass_ratio']}x")
        lines.append(
            f"   walk (hook off): {w['f1_to_f2']}u ({w['f1_to_f2_s']}s) / {w['f2_to_f1']}u ({w['f2_to_f1_s']}s) "
            f"[asym {w['asymmetry_ratio']}x, winding {w['winding']}x]"
        )
        lines.append(
            f"     midfield (0.30..0.70): {w['mid_los_route_count']} LOS-indep routes {w['mid_los_route_lens']} "
            f"({w['mid_los_route_ratios']}x), {w['mid_sp384_route_count']} spatial-384 routes, "
            f"single-vantage ({vg_lbl}): {mid_v}, sep {w['mid_lat_sep']}u xy / {w['mid_vert_sep']}u z"
        )
        lines.append(
            f"     base-to-base (0.15..0.85): {w['full_los_route_count']} LOS-indep routes {w['full_los_route_lens']}, "
            f"single-vantage ({vg_lbl}): {full_v}"
        )
    else:
        lines.append(
            f"   walk (hook off): DISCONNECTED (f1->f2={w['f1_to_f2']}, f2->f1={w['f2_to_f1']}; "
            f"doors={res['func_doors']}, plats={res['func_plats']})"
        )
    if h is not None:
        hook_lbl = 'grapple (Q2):    ' if is_q2 else 'hook (model):    '
        hook_off_lbl = 'grapple (Q2):    ' if is_q2 else 'hook (hook on):  '
        if h['connected']:
            hv = ('CUTS ALL' if h['mid_single_vantage_cuts_all']
                  else f"bypass {h['mid_single_vantage_bypass_s']}s ({h['mid_single_vantage_bypass_ratio']}x)")
            note = ' [HOOK UNLOCKS FLAGS - check hook-off playability!]' if h['unlocks_flags'] else ''
            sp_txt = f", {h['speedup_vs_walk']}x faster than walk" if h['speedup_vs_walk'] else ''
            lines.append(
                f"   {hook_lbl}{h['f1_to_f2_s']}s / {h['f2_to_f1_s']}s "
                f"({h['f1_to_f2_units']}u, {h['swings_on_shortest']} swings{sp_txt}){note}"
            )
            lines.append(
                f"     midfield (0.30..0.70): {h['mid_los_route_count']} LOS-indep routes {h['mid_los_route_s']}s "
                f"({h['mid_los_route_ratios']}x), single-vantage ({vg_lbl}): {hv}"
            )
        else:
            t12 = 'None' if h['f1_to_f2_s'] is None else f"{h['f1_to_f2_s']}s"
            t21 = 'None' if h['f2_to_f1_s'] is None else f"{h['f2_to_f1_s']}s"
            lines.append(
                f"   {hook_off_lbl}DISCONNECTED (f1->f2={t12}, f2->f1={t21})"
            )
    return '\n'.join(lines)


def draw(res, out):
    """Render two-panel CTF route-independence diagnostic figure (walk vs. hook/grapple)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    is_q2 = (res.get('game') == 'q2')
    walk_speed = float(res.get('walk_speed', games.Q2.max_speed if is_q2 else WALK_SPEED))
    D = res['_draw']
    P = D['P']
    f1, f2 = D['f1'], D['f2']
    R_walk = D['R_walk']
    walk_mid = D['walk_mid']
    hook_draw = D['hook_draw']

    pts_mask = R_walk | (hook_draw['R_hook'] if hook_draw is not None else False)
    pts_xy = P[pts_mask, :2] if np.any(pts_mask) else P[:, :2]
    if len(pts_xy):
        span_x = max(float(pts_xy[:, 0].max() - pts_xy[:, 0].min()), 1.0)
        span_y = max(float(pts_xy[:, 1].max() - pts_xy[:, 1].min()), 1.0)
        aspect = span_y / span_x
    else:
        aspect = 0.65
    panel_w = 8.5
    fig_h = max(3.6, min(7.2, panel_w * aspect + 1.2))

    ncols = 2 if hook_draw is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(panel_w * ncols, fig_h), facecolor='#18191b')
    if ncols == 1:
        axes = [axes]
    colors = ['#ffffff', '#ff55ff', '#00ff88', '#ffaa00']

    # Panel 1: hook-off midfield LOS-independent routes
    ax = axes[0]
    ax.set_facecolor('#0d0d0e')
    ax.scatter(P[R_walk, 0], P[R_walk, 1], c=P[R_walk, 2], cmap='turbo', s=1.0, alpha=0.65, linewidths=0)
    if walk_mid is not None:
        for idx, (cost, path, _kinds) in enumerate(walk_mid['los_routes']):
            pts = P[path]
            ax.plot(pts[:, 0], pts[:, 1], '-', color=colors[idx % len(colors)],
                    lw=2.3 if idx == 0 else 1.7, label=f'LOS #{idx + 1}: {round(cost)}u ({cost / walk_speed:.1f}s)')
        if walk_mid['worst_vantage_pos']:
            vx, vy, _ = walk_mid['worst_vantage_pos']
            vlab = ('worst mid vantage (CUTS ALL)' if walk_mid['vantage_cuts_all']
                    else f"worst mid vantage (bypass {round(walk_mid['worst_bypass'])}u)")
            ax.plot(vx, vy, 'x', color='#ffff00', ms=11, mew=2.4, label=vlab)
    ax.plot(P[f1, 0], P[f1, 1], '*', color='#ff4444', ms=13, mec='white')
    ax.plot(P[f2, 0], P[f2, 1], '*', color='#4488ff', ms=13, mec='white')
    ax.set_aspect('equal')
    ax.tick_params(colors='#888', labelsize=7)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc='best', fontsize=7, facecolor='#222', edgecolor='#555', labelcolor='white')
    w = res['walk']
    wt = (f"Walk (hook off): {w['f1_to_f2']}u | mid LOS-sep={w.get('mid_los_route_count', 0)}"
          if w['connected'] else 'Walk (hook off): DISCONNECTED')
    ax.set_title(wt, color='white', fontsize=9)

    # Panel 2: hook-on / grapple midfield LOS-independent routes
    if hook_draw is not None:
        bx = axes[1]
        bx.set_facecolor('#0d0d0e')
        R_hook = hook_draw['R_hook']
        bx.scatter(P[R_hook, 0], P[R_hook, 1], c=P[R_hook, 2], cmap='turbo', s=1.0, alpha=0.65, linewidths=0)
        for idx, (cost_s, path, kinds) in enumerate(hook_draw['los_routes']):
            col = colors[idx % len(colors)]
            # Draw walk segments solid, hook swings dashed cyan/highlight
            pts = P[path]
            lbl_pref = 'Grapple' if is_q2 else 'Hook'
            bx.plot(pts[:, 0], pts[:, 1], '-', color=col, lw=1.6 if idx > 0 else 2.0,
                    alpha=0.85, label=f'{lbl_pref} LOS #{idx + 1}: {cost_s:.1f}s')
            for k, kd in enumerate(kinds):
                if kd == 'hook':
                    bx.plot([P[path[k], 0], P[path[k + 1], 0]],
                            [P[path[k], 1], P[path[k + 1], 1]],
                            '--', color='#00e5ff' if idx == 0 else col, lw=2.4)
        if hook_draw['worst_vantage_pos']:
            vx, vy, _ = hook_draw['worst_vantage_pos']
            vlab = ('worst mid vantage (CUTS ALL)' if hook_draw['vantage_cuts_all']
                    else f"worst mid vantage (bypass {hook_draw['worst_bypass']:.1f}s)")
            bx.plot(vx, vy, 'x', color='#ffff00', ms=11, mew=2.4, label=vlab)
        bx.plot(P[f1, 0], P[f1, 1], '*', color='#ff4444', ms=13, mec='white')
        bx.plot(P[f2, 0], P[f2, 1], '*', color='#4488ff', ms=13, mec='white')
        bx.set_aspect('equal')
        bx.tick_params(colors='#888', labelsize=7)
        bx.legend(loc='best', fontsize=7, facecolor='#222', edgecolor='#555', labelcolor='white')
        h = res['hook']
        hp_title = 'Grapple (Q2 650/650 u/s)' if is_q2 else 'Hook (hook on)'
        bx.set_title(
            f"{hp_title}: {h['f1_to_f2_s']}s ({h['swings_on_shortest']} swings, cyan dashed) | mid LOS-sep={h['mid_los_route_count']}",
            color='white', fontsize=9,
        )

    game_tag = ' [Q2]' if is_q2 else ''
    fig.suptitle(f"{res['map']}{game_tag} — {res['title']} (midfield geodesic band 0.30..0.70)", color='white', fontsize=10.5)
    plt.tight_layout()
    fig.savefig(out, dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='CTF layout and route-independence diagnostics on BSP29/BSP2/Q2 BSP38 maps.',
        allow_abbrev=False,
    )
    ap.add_argument('maps', nargs='+', help='Compiled BSP29/BSP2/BSP38 map file(s) containing item_flag_team1/2')
    ap.add_argument('--json', dest='json_out', help='Write structured JSON report to path')
    ap.add_argument('--png', dest='png_out', help='Write route-independence diagnostic figure to explicit file path (single map)')
    ap.add_argument('--png-dir', dest='png_dir', help='Write route-independence diagnostic figures to directory')
    ap.add_argument('--no-hook', action='store_true', help='Skip grapple hook route simulation')
    ap.add_argument('--vantage-grid', type=float, default=128.0,
                    help='3D grid spacing in units for single-vantage choke sampling (default: 128)')
    args = ap.parse_args(argv)
    if args.vantage_grid <= 0:
        ap.error('--vantage-grid must be positive')
    if args.png_out and args.png_dir:
        ap.error('--png and --png-dir are mutually exclusive')
    if args.png_out and len(args.maps) != 1:
        ap.error('--png supports a single input map; use --png-dir for multiple maps')

    results = []
    skipped = 0
    for p in args.maps:
        try:
            r = ctf_profile(p, with_hook=not args.no_hook, vantage_grid=args.vantage_grid)
        except ValueError as exc:
            print(f'warning: skipping {exc}', file=sys.stderr)
            skipped += 1
            continue
        if args.png_out or args.png_dir:
            out_png = args.png_out or os.path.join(args.png_dir, r['map'] + '.ctf.png')
            os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
            draw(r, out_png)
        r.pop('_draw')
        print(format_report(r))
        results.append(r)

    if args.json_out:
        with open(args.json_out, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=1)
            f.write('\n')

    if skipped and not results:
        return 1
    return 0


numba_cache.bind_module_caches(globals())


if __name__ == '__main__':
    sys.exit(main())
