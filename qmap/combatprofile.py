"""3D BSP exposure, overlook asymmetry & disengage-time analyzer (BSP29 / Q2 BSP38).

Reuses vprofile.py's compiled-BSP geometry and walkable 16-unit player-hull
floor nodes to measure per-cell combat visibility across all 3D azimuths and
elevations:
  - True 3D combat sightline lengths (replacing 2D axial-only blind spots).
  - Overlook asymmetry: floor area shooting DOWN at a cell (>= 64u above) vs.
    floor area the cell can overlook (>= 64u below), flagging uncountered kill
    boxes and oppressive high-ground perches.
  - Disengage / time-to-cover: minimum walking distance (and time at the game's
    walk speed — 320 u/s in QW, 300 u/s in Q2) from a cell to break LOS from
    its dominant overlooker or cut visible-floor exposure, parameterised per
    game from qmap/games.py weapon numbers (including Q2's hitscan railgun).

Usage:
    python3 qmap/combatprofile.py map.bsp [more.bsp ...] [--ref duel|large|all|q2duel|q2dm|q2all|auto]
        [--instagib] [--json out.json] [--png out.png | --png-dir figs/] [--slices N]
    python3 qmap/combatprofile.py --diff map_b1.bsp map_b2.bsp [--ref duel|large|all|q2duel|q2dm|q2all|auto]
        [--json diff.json] [--png diff.png | --png-dir figs/]

Diagnostics exit 0 by default (advisory); input errors exit 2.
See COMBATPROFILE.md for metric definitions, classic reference bands, and diff mode.
"""
import argparse
from collections import defaultdict
import json
import math
import os
import sys
import time

import numpy as np
from numba import njit, prange

import bsp as bspfile
import games
import numba_cache
import trace
import vprofile

_GAME = games.QW
_ALLOWED_BSP_FORMATS = (
    bspfile.FORMAT_BSP29,
    bspfile.FORMAT_BSP2,
    bspfile.FORMAT_BSP2RMQ,
    bspfile.FORMAT_IBSP38,
    bspfile.FORMAT_QBSP38,
)

C = vprofile.C
EYE = float(_GAME.eye_height)       # 46u above feet
BODY = float(_GAME.body_height)     # 32u above feet (center of 56u player)
WALK_SPEED = _GAME.max_speed        # QuakeWorld sv_maxspeed (u/s)
TELE_COST = 48.0                # 0.15s QW / 0.16s Q2 teleporter hold equivalent in walk units

DEFAULT_OVERLOOK_RANGE = 1200.0
DEFAULT_MAX_SIGHTLINE = 4096.0
DEFAULT_MAX_DISENGAGE = 1536.0
DEFAULT_OVERLOOK_DZ = 64.0
DEFAULT_OVERLOOK_REGION_RADIUS = 192.0  # horizontal neighborhood defining a dominant overlooker ledge
DEFAULT_OVERLOOK_REGION_DZ = 48.0       # max height spread within one overlooker ledge
DEFAULT_SHELTER_AREA_K = 64.0   # <= 64k sq u (~256x256) with no overlooker counts as sheltered cover
DEFAULT_EXPOSURE_CUT_RATIO = 0.50
DEFAULT_KILLBOX_DISENGAGE_S = 0.35
DEFAULT_SAMPLE_CAP = 1400
DEFAULT_MAX_SLICES = 4
DEFAULT_CROSS_ARENA_RATIO = 0.60  # hitscan line >= 60% of arena diagonal counts as cross-arena


DEFAULT_Q2_SLOW_ZONE_DISENGAGE_S = 1.55  # calibrated Q2 slow-zone floor (q2duel/q2dm disengage_p90_s hi = 1.55s)


def combat_model(game=_GAME):
    """Build per-game engagement ranges and time-to-cover parameters.

    Movement and weapon properties (`walk_speed`, `eye_height`, `body_height`,
    `rocket_speed`, `rocket_splash_radius`, `long_hitscan_weapon`/`damage`,
    `short_hitscan_range`) come directly from `qmap/games.py`.

    Under QuakeWorld (LG caps at 600u, 1000 u/s rockets, no unlimited-range lethal hitscan),
    returns the classic-calibrated QW defaults (`calibrated=True`: `overlook_range=1200`,
    `exposure_cut_ratio=0.50`, `shelter_area_k=64`, `shelter_max_sightline=0` [disabled],
    `killbox_disengage_s=0.35`; slow-zone threshold comes from `ref_table['disengage_p90_s']`).

    Under Quake 2, `weapons['rail']` (100 dmg unlimited-range hitscan) makes long sightlines
    and elevated perches deadlier than in QW while slower rockets (650 u/s, 120u splash) and
    slower walk speed (300 u/s) lengthen exposure windows:
      - Derived from `games.Q2`: `walk_speed` (300 u/s), weapon stats, and
        `shelter_max_sightline = 1.5 * rocket.speed` (975u; long rail lanes never count as
        already sheltered even inside narrow corridors with small visible area).
      - Calibrated against the 12 Q2 reference maps in `gallery/profiles/q2_refs.json`
        (`calibrated=True`, pools `q2duel` [n=9] and `q2dm` [n=3]): CLI-overridable
        `overlook_range=2000u`, `exposure_cut_ratio=0.35` (cut visible floor / active
        watchers by >= 65%), and `shelter_area_k=48k` sq u, plus `killbox_disengage_s=0.25s`;
        slow-zone threshold comes from the active Q2 reference table's `disengage_p90_s`.
    """
    if isinstance(game, str):
        game = games.get_game(game)
    rocket = game.weapons.get('rocket')
    rocket_speed = float(rocket.speed) if (rocket and rocket.speed) else 1000.0
    rocket_splash = float(rocket.splash_radius) if rocket else 160.0
    rail = game.weapons.get('rail')
    long_hitscan = rail if (rail is not None and rail.speed is None and rail.range_max is None) else None
    short_hitscan = next(
        (w for w in game.weapons.values() if w.speed is None and w.range_max is not None),
        None,
    )
    if long_hitscan is not None:
        rail_lane_range = round(1.5 * rocket_speed, 1)  # Q2: 1.5 * 650 = 975u
        return dict(
            game=game.name,
            calibrated=True,
            walk_speed=float(game.max_speed),
            eye_height=float(game.eye_height),
            body_height=float(game.body_height),
            overlook_range=2000.0,
            exposure_cut_ratio=0.35,
            shelter_area_k=48.0,
            shelter_max_sightline=rail_lane_range,
            killbox_disengage_s=0.25,
            slow_zone_disengage_s=None,
            rocket_speed=rocket_speed,
            rocket_splash_radius=rocket_splash,
            long_hitscan_weapon=long_hitscan.name,
            long_hitscan_damage=float(long_hitscan.damage),
            short_hitscan_range=float(short_hitscan.range_max) if short_hitscan else None,
        )
    return dict(
        game=game.name,
        calibrated=True,
        walk_speed=float(game.max_speed),
        eye_height=float(game.eye_height),
        body_height=float(game.body_height),
        overlook_range=DEFAULT_OVERLOOK_RANGE,
        exposure_cut_ratio=DEFAULT_EXPOSURE_CUT_RATIO,
        shelter_area_k=DEFAULT_SHELTER_AREA_K,
        shelter_max_sightline=0.0,
        killbox_disengage_s=DEFAULT_KILLBOX_DISENGAGE_S,
        slow_zone_disengage_s=None,
        rocket_speed=rocket_speed,
        rocket_splash_radius=rocket_splash,
        long_hitscan_weapon=None,
        long_hitscan_damage=0.0,
        short_hitscan_range=float(short_hitscan.range_max) if short_hitscan else None,
    )


# ------------------------------------------------------------------ numba kernels
_los_tree_exact = vprofile._los_tree_exact
_los_multi_exact = vprofile._los_multi_exact


@njit(parallel=True, cache=True)
def _rep_overlook_power(roots0, nplane, nchild, lcont, pn, pd,
                        rep_pts, rep_w, overlook_range, overlook_dz, eye, body):
    """Weighted floor area each observer representative can shoot down at (>= overlook_dz below)."""
    M = len(rep_pts)
    power = np.zeros(M, np.float64)
    r2 = overlook_range * overlook_range
    for j in prange(M):
        jx, jy, jz = rep_pts[j, 0], rep_pts[j, 1], rep_pts[j, 2]
        jez = jz + eye
        acc = 0.0
        for k in range(M):
            if k == j:
                continue
            kz = rep_pts[k, 2]
            if jz - kz < overlook_dz:
                continue
            dx = rep_pts[k, 0] - jx
            dy = rep_pts[k, 1] - jy
            if dx * dx + dy * dy > r2:
                continue
            if _los_multi_exact(roots0, nplane, nchild, lcont, pn, pd,
                                jx, jy, jez, rep_pts[k, 0], rep_pts[k, 1], kz + body):
                acc += rep_w[k]
        power[j] = acc
    return power


@njit(parallel=True, cache=True)
def _compute_visibility_metrics(roots0, nplane, nchild, lcont, pn, pd,
                                pts, rep_pts, rep_w, rep_node_idx, rep_power,
                                overlook_range, max_sightline, overlook_dz, eye, body):
    """Per-cell 3D sightlines, exposure, overlook counts, dominant overlooker, and obs_sees matrix."""
    N = len(pts)
    M = len(rep_pts)
    r_ov2 = overlook_range * overlook_range
    r_max2 = max_sightline * max_sightline

    max_sl_3d = np.zeros(N, np.float64)
    max_sl_2d = np.zeros(N, np.float64)
    max_sl_dz = np.zeros(N, np.float64)
    max_sl_tgt = np.full(N, -1, np.int64)
    sl_capped = np.zeros(N, np.uint8)

    exposure_w = np.zeros(N, np.float64)
    overlooked_by_w = np.zeros(N, np.float64)
    overlooks_w = np.zeros(N, np.float64)
    dom_obs = np.full(N, -1, np.int64)
    obs_sees = np.zeros((M, N), np.uint8)

    for i in prange(N):
        ix, iy, iz = pts[i, 0], pts[i, 1], pts[i, 2]
        iez = iz + eye
        ibz = iz + body

        best_d3 = 0.0
        best_d2 = 0.0
        best_dz = 0.0
        best_tgt = -1
        capped_i = False

        exp_acc = 0.0
        ov_by_acc = 0.0
        ov_acc = 0.0
        best_threat = -1.0
        best_dom = -1

        for j in range(M):
            jx, jy, jz = rep_pts[j, 0], rep_pts[j, 1], rep_pts[j, 2]
            dx = jx - ix
            dy = jy - iy
            dz = jz - iz
            d2_sq = dx * dx + dy * dy
            d3_sq = d2_sq + dz * dz
            if d3_sq > r_max2:
                if (not capped_i) or (d3_sq > best_d3 * best_d3):
                    if (_los_multi_exact(roots0, nplane, nchild, lcont, pn, pd,
                                         jx, jy, jz + eye, ix, iy, ibz)
                            or _los_multi_exact(roots0, nplane, nchild, lcont, pn, pd,
                                                ix, iy, iez, jx, jy, jz + body)):
                        best_d3 = math.sqrt(d3_sq)
                        best_d2 = math.sqrt(d2_sq)
                        best_dz = dz
                        best_tgt = rep_node_idx[j]
                        capped_i = True
                continue

            if rep_node_idx[j] == i:
                obs_sees[j, i] = 1
                exp_acc += rep_w[j]
                continue

            j_sees_i = _los_multi_exact(roots0, nplane, nchild, lcont, pn, pd,
                                        jx, jy, jz + eye, ix, iy, ibz)
            if j_sees_i:
                obs_sees[j, i] = 1
                exp_acc += rep_w[j]
                d3 = math.sqrt(d3_sq)
                if d3 > best_d3:
                    best_d3 = d3
                    best_d2 = math.sqrt(d2_sq)
                    best_dz = dz
                    best_tgt = rep_node_idx[j]
                if dz >= overlook_dz and d2_sq <= r_ov2:
                    ov_by_acc += rep_w[j]
                    threat = (rep_power[j] + rep_w[j]) / (d3 + 128.0)
                    if threat > best_threat:
                        best_threat = threat
                        best_dom = j

            # Reverse ray (eye(i) -> body(j)) when i can overlook j or extend max sightline
            need_rev_ov = (-dz >= overlook_dz) and (d2_sq <= r_ov2)
            need_rev_sl = (not j_sees_i) and (d3_sq > best_d3 * best_d3)
            if need_rev_ov or need_rev_sl:
                i_sees_j = _los_multi_exact(roots0, nplane, nchild, lcont, pn, pd,
                                            ix, iy, iez, jx, jy, jz + body)
                if i_sees_j:
                    if need_rev_ov:
                        ov_acc += rep_w[j]
                    if d3_sq > best_d3 * best_d3:
                        best_d3 = math.sqrt(d3_sq)
                        best_d2 = math.sqrt(d2_sq)
                        best_dz = dz
                        best_tgt = rep_node_idx[j]

        max_sl_3d[i] = best_d3
        max_sl_2d[i] = best_d2
        max_sl_dz[i] = best_dz
        max_sl_tgt[i] = best_tgt
        if capped_i:
            sl_capped[i] = 1
        exposure_w[i] = exp_acc
        overlooked_by_w[i] = ov_by_acc
        overlooks_w[i] = ov_acc
        dom_obs[i] = best_dom

    return (max_sl_3d, max_sl_2d, max_sl_dz, max_sl_tgt, sl_capped,
            exposure_w, overlooked_by_w, overlooks_w, dom_obs, obs_sees)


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
    return (not ss) and (frac >= 1.0)


@njit(parallel=True, cache=True)
def _rep_overlook_power_q2(
    headnodes, model_origins, node_planes, node_children,
    leaf_firstbrush, leaf_numbrushes, leafbrushes,
    brush_firstside, brush_numsides, brush_contents,
    brushside_planes, brushside_texinfo, texinfo_flags,
    plane_normals, plane_dists, plane_types,
    rep_pts, rep_w, overlook_range, overlook_dz, eye, body, contentmask,
):
    """Q2 BSP38 weighted floor area each observer representative can shoot down at."""
    M = len(rep_pts)
    power = np.zeros(M, np.float64)
    r2 = overlook_range * overlook_range
    for j in prange(M):
        jx, jy, jz = rep_pts[j, 0], rep_pts[j, 1], rep_pts[j, 2]
        jez = jz + eye
        acc = 0.0
        for k in range(M):
            if k == j:
                continue
            kz = rep_pts[k, 2]
            if jz - kz < overlook_dz:
                continue
            dx = rep_pts[k, 0] - jx
            dy = rep_pts[k, 1] - jy
            if dx * dx + dy * dy > r2:
                continue
            if _q2_los_clear(
                headnodes, model_origins, node_planes, node_children,
                leaf_firstbrush, leaf_numbrushes, leafbrushes,
                brush_firstside, brush_numsides, brush_contents,
                brushside_planes, brushside_texinfo, texinfo_flags,
                plane_normals, plane_dists, plane_types,
                jx, jy, jez, rep_pts[k, 0], rep_pts[k, 1], kz + body, contentmask,
            ):
                acc += rep_w[k]
        power[j] = acc
    return power


@njit(parallel=True, cache=True)
def _compute_visibility_metrics_q2(
    headnodes, model_origins, node_planes, node_children,
    leaf_firstbrush, leaf_numbrushes, leafbrushes,
    brush_firstside, brush_numsides, brush_contents,
    brushside_planes, brushside_texinfo, texinfo_flags,
    plane_normals, plane_dists, plane_types,
    pts, rep_pts, rep_w, rep_node_idx, rep_power,
    overlook_range, max_sightline, overlook_dz, eye, body, contentmask,
):
    """Q2 BSP38 per-cell 3D sightlines, exposure, overlook counts, dominant overlooker, and obs_sees."""
    N = len(pts)
    M = len(rep_pts)
    r_ov2 = overlook_range * overlook_range
    r_max2 = max_sightline * max_sightline

    max_sl_3d = np.zeros(N, np.float64)
    max_sl_2d = np.zeros(N, np.float64)
    max_sl_dz = np.zeros(N, np.float64)
    max_sl_tgt = np.full(N, -1, np.int64)
    sl_capped = np.zeros(N, np.uint8)

    exposure_w = np.zeros(N, np.float64)
    overlooked_by_w = np.zeros(N, np.float64)
    overlooks_w = np.zeros(N, np.float64)
    dom_obs = np.full(N, -1, np.int64)
    obs_sees = np.zeros((M, N), np.uint8)

    for i in prange(N):
        ix, iy, iz = pts[i, 0], pts[i, 1], pts[i, 2]
        iez = iz + eye
        ibz = iz + body

        best_d3 = 0.0
        best_d2 = 0.0
        best_dz = 0.0
        best_tgt = -1
        capped_i = False

        exp_acc = 0.0
        ov_by_acc = 0.0
        ov_acc = 0.0
        best_threat = -1.0
        best_dom = -1

        for j in range(M):
            jx, jy, jz = rep_pts[j, 0], rep_pts[j, 1], rep_pts[j, 2]
            dx = jx - ix
            dy = jy - iy
            dz = jz - iz
            d2_sq = dx * dx + dy * dy
            d3_sq = d2_sq + dz * dz
            if d3_sq > r_max2:
                if (not capped_i) or (d3_sq > best_d3 * best_d3):
                    if (_q2_los_clear(
                            headnodes, model_origins, node_planes, node_children,
                            leaf_firstbrush, leaf_numbrushes, leafbrushes,
                            brush_firstside, brush_numsides, brush_contents,
                            brushside_planes, brushside_texinfo, texinfo_flags,
                            plane_normals, plane_dists, plane_types,
                            jx, jy, jz + eye, ix, iy, ibz, contentmask)
                            or _q2_los_clear(
                                headnodes, model_origins, node_planes, node_children,
                                leaf_firstbrush, leaf_numbrushes, leafbrushes,
                                brush_firstside, brush_numsides, brush_contents,
                                brushside_planes, brushside_texinfo, texinfo_flags,
                                plane_normals, plane_dists, plane_types,
                                ix, iy, iez, jx, jy, jz + body, contentmask)):
                        best_d3 = math.sqrt(d3_sq)
                        best_d2 = math.sqrt(d2_sq)
                        best_dz = dz
                        best_tgt = rep_node_idx[j]
                        capped_i = True
                continue

            if rep_node_idx[j] == i:
                obs_sees[j, i] = 1
                exp_acc += rep_w[j]
                continue

            j_sees_i = _q2_los_clear(
                headnodes, model_origins, node_planes, node_children,
                leaf_firstbrush, leaf_numbrushes, leafbrushes,
                brush_firstside, brush_numsides, brush_contents,
                brushside_planes, brushside_texinfo, texinfo_flags,
                plane_normals, plane_dists, plane_types,
                jx, jy, jz + eye, ix, iy, ibz, contentmask,
            )
            if j_sees_i:
                obs_sees[j, i] = 1
                exp_acc += rep_w[j]
                d3 = math.sqrt(d3_sq)
                if d3 > best_d3:
                    best_d3 = d3
                    best_d2 = math.sqrt(d2_sq)
                    best_dz = dz
                    best_tgt = rep_node_idx[j]
                if dz >= overlook_dz and d2_sq <= r_ov2:
                    ov_by_acc += rep_w[j]
                    threat = (rep_power[j] + rep_w[j]) / (d3 + 128.0)
                    if threat > best_threat:
                        best_threat = threat
                        best_dom = j

            need_rev_ov = (-dz >= overlook_dz) and (d2_sq <= r_ov2)
            need_rev_sl = (not j_sees_i) and (d3_sq > best_d3 * best_d3)
            if need_rev_ov or need_rev_sl:
                i_sees_j = _q2_los_clear(
                    headnodes, model_origins, node_planes, node_children,
                    leaf_firstbrush, leaf_numbrushes, leafbrushes,
                    brush_firstside, brush_numsides, brush_contents,
                    brushside_planes, brushside_texinfo, texinfo_flags,
                    plane_normals, plane_dists, plane_types,
                    ix, iy, iez, jx, jy, jz + body, contentmask,
                )
                if i_sees_j:
                    if need_rev_ov:
                        ov_acc += rep_w[j]
                    if d3_sq > best_d3 * best_d3:
                        best_d3 = math.sqrt(d3_sq)
                        best_d2 = math.sqrt(d2_sq)
                        best_dz = dz
                        best_tgt = rep_node_idx[j]

        max_sl_3d[i] = best_d3
        max_sl_2d[i] = best_d2
        max_sl_dz[i] = best_dz
        max_sl_tgt[i] = best_tgt
        if capped_i:
            sl_capped[i] = 1
        exposure_w[i] = exp_acc
        overlooked_by_w[i] = ov_by_acc
        overlooks_w[i] = ov_acc
        dom_obs[i] = best_dom

    return (max_sl_3d, max_sl_2d, max_sl_dz, max_sl_tgt, sl_capped,
            exposure_w, overlooked_by_w, overlooks_w, dom_obs, obs_sees)


@njit(cache=True)
def _compute_disengage_kernel(indptr, indices, weights, exposure_area, overlooked_by_area, dom_obs,
                              cell_sees, rep_w, rep_z, pts_z, reg_indptr, reg_indices,
                              overlook_dz, shelter_area, max_dist, cell_area,
                              exposure_cut_ratio, max_sl_3d, shelter_max_sl):
    """Per-cell bounded Dijkstra for minimum walk distance to reach real cover:
      - Break LOS from >= 50% of the dominant overlooker's high-ground region AND cut total
        overlooked-by area by >= 50% without stepping into significantly higher exposure (<= 1.15x),
      - Cut total visible-floor exposure area to <= exposure_cut_ratio (0.50 in QW, 0.35 in Q2),
      - Break LOS from active watchers down to <= exposure_cut_ratio without stepping into higher
        exposure (<= 1.15x) or newly overlooked ground, or
      - Reach sheltered ground (not overlooked, exposure <= shelter_area, and when
        shelter_max_sl > 0 [Q2 hitscan railgun], sightline < shelter_max_sl).
    """
    N = len(exposure_area)
    M = len(rep_w)
    out_dist = np.zeros(N, np.float64)
    # 0=already_sheltered, 1=exp_cut, 2=ov_broken, 3=both, 4=capped, 5=reached_shelter
    out_reason = np.zeros(N, np.int8)

    dist = np.empty(N, np.float64)
    stamp = np.zeros(N, np.int64)
    vis_idx = np.empty(M, np.int64)
    dom_idx = np.empty(M, np.int64)
    cur_stamp = 0

    cap = max(4096, N * 2)
    h_d = np.empty(cap, np.float64)
    h_u = np.empty(cap, np.int64)

    for s in range(N):
        ea = exposure_area[s]
        ov_s = overlooked_by_area[s]
        dom = dom_obs[s]
        long_sl_s = (shelter_max_sl > 0.0) and (max_sl_3d[s] >= shelter_max_sl)
        if dom < 0 and ea <= shelter_area and not long_sl_s:
            out_dist[s] = 0.0
            out_reason[s] = 0
            continue
        exp_cut = exposure_cut_ratio * ea
        nv = 0
        for j in range(M):
            if cell_sees[s, j] != 0:
                vis_idx[nv] = j
                nv += 1

        nd = 0
        dom_w_tot = 0.0
        if dom >= 0:
            sz = pts_z[s]
            rs = reg_indptr[dom]
            re = reg_indptr[dom + 1]
            for e in range(rs, re):
                j = reg_indices[e]
                if cell_sees[s, j] != 0 and rep_z[j] - sz >= overlook_dz:
                    dom_idx[nd] = j
                    nd += 1
                    dom_w_tot += rep_w[j]

        cur_stamp += 1
        stamp[s] = cur_stamp
        dist[s] = 0.0
        hsize = 1
        h_d[0] = 0.0
        h_u[0] = s

        found_d = max_dist
        found_r = 4

        while hsize > 0:
            d = h_d[0]
            u = h_u[0]
            hsize -= 1
            if hsize > 0:
                ld = h_d[hsize]
                lu = h_u[hsize]
                pos = 0
                while True:
                    left = 2 * pos + 1
                    if left >= hsize:
                        break
                    right = left + 1
                    sm = right if (right < hsize and h_d[right] < h_d[left]) else left
                    if h_d[sm] < ld:
                        h_d[pos] = h_d[sm]
                        h_u[pos] = h_u[sm]
                        pos = sm
                    else:
                        break
                h_d[pos] = ld
                h_u[pos] = lu

            if stamp[u] != cur_stamp or d > dist[u] + 1e-9:
                continue
            if d > max_dist:
                break

            if u != s:
                broke = False
                rem_dom_checked = False
                rem_dom_ok = False
                if (dom >= 0 and nd > 0
                        and overlooked_by_area[u] <= 0.5 * ov_s
                        and (exposure_area[u] <= ea * 1.15
                             or (dom_obs[u] < 0 and exposure_area[u] <= ea * 1.5))):
                    rem_dom = 0.0
                    for k in range(nd):
                        j = dom_idx[k]
                        if cell_sees[u, j] != 0:
                            rem_dom += rep_w[j]
                    rem_dom_checked = True
                    rem_dom_ok = (rem_dom <= 0.5 * dom_w_tot)
                    if rem_dom_ok:
                        broke = True
                cut = (ea > 0.0) and (exposure_area[u] <= exp_cut)
                sheltered = (
                    (dom_obs[u] < 0)
                    and (exposure_area[u] <= shelter_area)
                    and ((shelter_max_sl <= 0.0) or (max_sl_3d[u] < shelter_max_sl))
                )
                if sheltered and dom >= 0 and nd > 0:
                    if not rem_dom_checked:
                        rem_dom = 0.0
                        for k in range(nd):
                            j = dom_idx[k]
                            if cell_sees[u, j] != 0:
                                rem_dom += rep_w[j]
                        rem_dom_ok = (rem_dom <= 0.5 * dom_w_tot)
                    if not rem_dom_ok:
                        sheltered = False
                if (not (broke or cut or sheltered)
                        and ea > 0.0
                        and exposure_area[u] <= ea * 1.15
                        and (dom >= 0 or dom_obs[u] < 0)):
                    shared = 0.0
                    for k in range(nv):
                        j = vis_idx[k]
                        if cell_sees[u, j] != 0:
                            shared += rep_w[j]
                    if shared * cell_area <= exp_cut:
                        cut = True
                if broke or cut or sheltered:
                    found_d = d
                    if broke and cut:
                        found_r = 3
                    elif broke:
                        found_r = 2
                    elif cut:
                        found_r = 1
                    else:
                        found_r = 5
                    break

            start = indptr[u]
            end = indptr[u + 1]
            for e in range(start, end):
                v = indices[e]
                ndist = d + weights[e]
                if ndist > max_dist:
                    continue
                if stamp[v] != cur_stamp or ndist < dist[v]:
                    stamp[v] = cur_stamp
                    dist[v] = ndist
                    if hsize >= cap:
                        new_cap = cap * 2
                        nd_arr = np.empty(new_cap, np.float64)
                        nu_arr = np.empty(new_cap, np.int64)
                        nd_arr[:cap] = h_d
                        nu_arr[:cap] = h_u
                        h_d = nd_arr
                        h_u = nu_arr
                        cap = new_cap
                    pos = hsize
                    hsize += 1
                    while pos > 0:
                        par = (pos - 1) // 2
                        if ndist < h_d[par]:
                            h_d[pos] = h_d[par]
                            h_u[pos] = h_u[par]
                            pos = par
                        else:
                            break
                    h_d[pos] = ndist
                    h_u[pos] = v

        out_dist[s] = found_d
        out_reason[s] = found_r

    return out_dist, out_reason


def _compute_disengage(indptr, indices, weights, exposure_area, overlooked_by_area, dom_obs,
                       cell_sees, rep_w, rep_z, pts_z, reg_indptr, reg_indices,
                       overlook_dz, shelter_area, max_dist, cell_area,
                       exposure_cut_ratio=DEFAULT_EXPOSURE_CUT_RATIO,
                       max_sl_3d=None, shelter_max_sl=0.0):
    sl_arr = np.zeros(len(exposure_area), np.float64) if max_sl_3d is None else max_sl_3d
    return _compute_disengage_kernel(
        indptr, indices, weights, exposure_area, overlooked_by_area, dom_obs,
        cell_sees, rep_w, rep_z, pts_z, reg_indptr, reg_indices,
        overlook_dz, shelter_area, max_dist, cell_area,
        float(exposure_cut_ratio), sl_arr, float(shelter_max_sl),
    )


def _build_overlook_regions(rep_pts, radius=DEFAULT_OVERLOOK_REGION_RADIUS,
                            dz_max=DEFAULT_OVERLOOK_REGION_DZ):
    """Build CSR adjacency of local high-ground neighborhoods around each observer representative."""
    M = len(rep_pts)
    r2 = radius * radius
    indptr = np.zeros(M + 1, np.int64)
    idx_list = []
    for j in range(M):
        dx = rep_pts[:, 0] - rep_pts[j, 0]
        dy = rep_pts[:, 1] - rep_pts[j, 1]
        dz = np.abs(rep_pts[:, 2] - rep_pts[j, 2])
        nbrs = np.nonzero((dx * dx + dy * dy <= r2) & (dz <= dz_max))[0]
        idx_list.extend(nbrs.tolist())
        indptr[j + 1] = len(idx_list)
    return indptr, np.array(idx_list, np.int64)


# ------------------------------------------------------------------ lightweight walkable floor loader
def load_walkable_floor(path, name=None):
    """Build vprofile's exact reachable 16u walkable floor nodes & movement graph via
    vprofile.build_floor_graph(), skipping passage-width, blind-pocket, and overlook scans."""
    if os.path.isfile(str(path)):
        bspfile.require_version(str(path), allowed=_ALLOWED_BSP_FORMATS)
    G = vprofile.build_floor_graph(str(path))
    name = name or os.path.splitext(os.path.basename(str(path)))[0]
    B = G['bsp']
    game = G.get('game', games.Q2 if B.is_q2 else games.QW)
    x0, y0, nx, ny = G['x0'], G['y0'], G['nx'], G['ny']
    nodes = G['nodes']
    adj = G['adj']
    N_all = G['N']

    reach_ids = np.nonzero(G['R'])[0]
    N = len(reach_ids)
    if N == 0:
        raise ValueError(f'{path}: no reachable floor nodes found from spawns')

    full_to_r = np.full(N_all, -1, np.int64)
    full_to_r[reach_ids] = np.arange(N, dtype=np.int64)
    nodes_reach = [nodes[int(n)] for n in reach_ids]
    pts = np.array([(x0 + gi * C + 8.0, y0 + gj * C + 8.0, float(f)) for gi, gj, f in nodes_reach], np.float64)

    indptr = np.zeros(N + 1, np.int64)
    edge_dst = []
    edge_w = []
    for r_u in range(N):
        for full_v, cost, kind in adj[int(reach_ids[r_u])]:
            r_v = int(full_to_r[full_v])
            if r_v >= 0 and r_v != r_u:
                edge_dst.append(r_v)
                eff_cost = TELE_COST if kind == 'tele' else float(cost)
                edge_w.append(max(eff_cost, 1.0))
        indptr[r_u + 1] = len(edge_dst)

    F = pts[:, 2]
    bands64 = np.floor((F - F.min()) / 64.0).astype(int)
    p = np.bincount(bands64) / len(F)
    p = p[p > 0]
    eff_levels = round(float(np.exp(-(p * np.log(p)).sum())), 2)

    return dict(
        map=name,
        game=game,
        is_q2=bool(B.is_q2),
        bsp=B,
        roots0=G['roots0'],
        x0=float(x0), y0=float(y0), nx=nx, ny=ny,
        nodes_reach=nodes_reach,
        pts=pts,
        indptr=indptr,
        indices=np.array(edge_dst, np.int64),
        weights=np.array(edge_w, np.float64),
        floor_area_k=round(N * C * C / 1000.0),
        eff_levels=eff_levels,
        spawns=len(G['spn']),
    )


# ------------------------------------------------------------------ spatial helpers
def select_representatives(pts, sample_cap=DEFAULT_SAMPLE_CAP):
    """Deterministically bucket reachable 16u floor cells into <= sample_cap area-weighted
    3D representatives so every room and height layer is preserved."""
    N = len(pts)
    if N == 0:
        return np.empty((0, 3), np.float64), np.empty(0, np.float64), np.empty(0, np.int64), 16
    if N <= sample_cap:
        return pts.copy(), np.ones(N, np.float64), np.arange(N, dtype=np.int64), 16

    grid = 32
    for cand in (32, 48, 64, 80, 96, 128, 160, 192, 256):
        bx = np.floor(pts[:, 0] / cand).astype(np.int64)
        by = np.floor(pts[:, 1] / cand).astype(np.int64)
        bz = np.floor(pts[:, 2] / 48.0).astype(np.int64)
        buckets = defaultdict(list)
        for idx in range(N):
            buckets[(int(bx[idx]), int(by[idx]), int(bz[idx]))].append(idx)
        grid = cand
        if len(buckets) <= sample_cap:
            break

    keys = sorted(buckets.keys())
    M = len(keys)
    rep_pts = np.empty((M, 3), np.float64)
    rep_w = np.empty(M, np.float64)
    rep_idx = np.empty(M, np.int64)
    for k, key in enumerate(keys):
        members = buckets[key]
        sub = pts[members]
        mean = sub.mean(axis=0)
        d2 = np.sum((sub - mean) ** 2, axis=1)
        chosen = members[int(np.argmin(d2))]
        rep_pts[k] = pts[chosen]
        rep_w[k] = float(len(members))
        rep_idx[k] = chosen
    return rep_pts, rep_w, rep_idx, grid


def compute_floor_slices(F, max_slices=DEFAULT_MAX_SLICES):
    """Partition reachable floor heights into 1..max_slices natural Z-bands via 1D variance
    minimization (Jenks breaks) over 16u height bins so slice cuts land between storeys."""
    if len(F) == 0:
        return []
    zmin, zmax = float(F.min()), float(F.max())
    if max_slices <= 1 or zmax - zmin < 64.0:
        return [(math.floor(zmin), math.ceil(zmax))]

    b0 = int(math.floor(zmin / 16.0))
    b1 = int(math.floor(zmax / 16.0))
    nb = b1 - b0 + 1
    counts = np.zeros(nb, np.float64)
    zs = np.array([(b0 + k) * 16.0 + 8.0 for k in range(nb)], np.float64)
    idx = np.clip(np.floor(F / 16.0).astype(int) - b0, 0, nb - 1)
    np.add.at(counts, idx, 1.0)

    nz = np.nonzero(counts > 0)[0]
    if len(nz) <= 1:
        return [(math.floor(zmin), math.ceil(zmax))]

    bands64 = np.floor((F - zmin) / 64.0).astype(int)
    p = np.bincount(bands64) / len(F)
    p = p[p > 0]
    eff_lvls = float(np.exp(-(p * np.log(p)).sum()))
    k_target = min(max_slices, len(nz), max(2, min(max_slices, int(round(eff_lvls)))))
    if zmax - zmin < 128.0:
        k_target = min(k_target, 2)

    m = len(nz)
    w = counts[nz]
    v = zs[nz]

    pw = np.concatenate(([0.0], np.cumsum(w)))
    pv = np.concatenate(([0.0], np.cumsum(w * v)))
    pv2 = np.concatenate(([0.0], np.cumsum(w * v * v)))

    def seg_cost(a, b):
        wt = pw[b] - pw[a]
        if wt <= 0:
            return 0.0
        s1 = pv[b] - pv[a]
        s2 = pv2[b] - pv2[a]
        return max(0.0, s2 - (s1 * s1) / wt)

    INF = 1e30
    dp = np.full((k_target + 1, m + 1), INF, np.float64)
    back = np.zeros((k_target + 1, m + 1), np.int64)
    dp[0, 0] = 0.0
    for k in range(1, k_target + 1):
        for j in range(k, m + 1):
            best = INF
            best_i = k - 1
            for i in range(k - 1, j):
                c = dp[k - 1, i] + seg_cost(i, j)
                if c < best:
                    best = c
                    best_i = i
            dp[k, j] = best
            back[k, j] = best_i

    cuts = []
    cur = m
    for k in range(k_target, 0, -1):
        prev = int(back[k, cur])
        cuts.append((prev, cur - 1))
        cur = prev
    cuts.reverse()

    slices = []
    for s_idx, (a, b) in enumerate(cuts):
        lo_bin = nz[a]
        hi_bin = nz[b]
        lo_z = math.floor(zmin) if s_idx == 0 else int((b0 + lo_bin) * 16)
        if s_idx == len(cuts) - 1:
            hi_z = math.ceil(zmax)
        else:
            next_lo_bin = nz[cuts[s_idx + 1][0]]
            mid_z = int(round(((b0 + hi_bin + 1) * 16 + (b0 + next_lo_bin) * 16) / 2.0))
            hi_z = mid_z
        if s_idx > 0:
            lo_z = slices[-1][1]
        slices.append((lo_z, hi_z))
    return slices


def _cluster_cells(indices, nodes_reach, min_cells=8):
    """Connected-component clustering on 8-neighbor 16u columns within +-24u Z."""
    by_col = defaultdict(list)
    idx_set = set()
    for k in indices:
        ki = int(k)
        gi, gj, f = nodes_reach[ki]
        by_col[(gi, gj)].append((float(f), ki))
        idx_set.add(ki)
    seen = set()
    clusters = []
    for start in idx_set:
        if start in seen:
            continue
        comp = []
        st = [start]
        seen.add(start)
        while st:
            u = st.pop()
            comp.append(u)
            ui, uj, uz = nodes_reach[u]
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if di == 0 and dj == 0:
                        continue
                    for vz, v in by_col.get((ui + di, uj + dj), ()):
                        if v not in seen and abs(vz - uz) <= 24.0:
                            seen.add(v)
                            st.append(v)
        if len(comp) >= min_cells:
            clusters.append(comp)
    return clusters


# ------------------------------------------------------------------ reference bands
# Calibrated from gallery/profiles/combat_refs.json (15 classic QW maps: 5 duel + 10 large).
# Each entry: (healthy_lo, healthy_hi, extreme_bound, direction, description)
#   direction='down': lower is safer; > healthy_hi -> HIGH, > extreme_bound -> EXTREME
#   direction='up':   higher (less negative) is safer; < healthy_lo -> HIGH, < extreme_bound -> EXTREME
REFERENCE_DUEL = {
    'sightline_3d_p90':           (936,   1236,  1550,  'down', '90th-pct 3D combat sightline (u)'),
    'sightline_3d_max':           (1176,  1585,  2000,  'down', 'longest 3D combat sightline (u)'),
    'exposure_p90':               (0.246, 0.312, 0.420, 'down', '90th-pct visible-floor exposure share'),
    'overlooked_by_area_k_p90':   (89.3,  177.5, 240.0, 'down', '90th-pct high-ground area shooting down (k sq u)'),
    'overlook_net_p05':           (-0.127, -0.072, -0.180, 'up', '5th-pct overlook asymmetry (kill-box tail)'),
    'overlook_net_p95':           (0.099, 0.135, 0.200, 'down', '95th-pct overlook asymmetry (perch tail)'),
    'killbox_share':              (0.061, 0.211, 0.300, 'down', 'floor share in kill boxes (high overlook + slow disengage)'),
    'perch_share':                (0.036, 0.074, 0.140, 'down', 'floor share on uncountered perches'),
    'disengage_p50_s':            (0.40,  0.49,  0.70,  'down', 'median disengage time to cover (s)'),
    'disengage_p90_s':            (0.89,  1.24,  1.70,  'down', '90th-pct disengage time to cover (s)'),
    'disengage_overlooked_p90_s': (0.84,  1.16,  1.55,  'down', '90th-pct disengage from overlooked floor (s)'),
}

# Ten larger QW classics (skull, bravado, spinev2, ultrav, schloss, cmt4, dm3, e2m2tdm, cmt3, e1m2).
REFERENCE_LARGE = {
    'sightline_3d_p90':           (978,   1310,  1700,  'down', '90th-pct 3D combat sightline (u)'),
    'sightline_3d_max':           (1298,  1888,  2400,  'down', 'longest 3D combat sightline (u)'),
    'exposure_p90':               (0.094, 0.302, 0.400, 'down', '90th-pct visible-floor exposure share'),
    'overlooked_by_area_k_p90':   (62.5,  194.1, 250.0, 'down', '90th-pct high-ground area shooting down (k sq u)'),
    'overlook_net_p05':           (-0.105, -0.022, -0.160, 'up', '5th-pct overlook asymmetry (kill-box tail)'),
    'overlook_net_p95':           (0.027, 0.148, 0.220, 'down', '95th-pct overlook asymmetry (perch tail)'),
    'killbox_share':              (0.018, 0.295, 0.380, 'down', 'floor share in kill boxes (high overlook + slow disengage)'),
    'perch_share':                (0.014, 0.098, 0.160, 'down', 'floor share on uncountered perches'),
    'disengage_p50_s':            (0.37,  0.47,  0.68,  'down', 'median disengage time to cover (s)'),
    'disengage_p90_s':            (0.91,  1.36,  1.95,  'down', '90th-pct disengage time to cover (s)'),
    'disengage_overlooked_p90_s': (0.72,  1.09,  1.75,  'down', '90th-pct disengage from overlooked floor (s)'),
}

REFERENCE_ALL = {
    k: (
        min(REFERENCE_DUEL[k][0], REFERENCE_LARGE[k][0]),
        max(REFERENCE_DUEL[k][1], REFERENCE_LARGE[k][1]),
        (min(REFERENCE_DUEL[k][2], REFERENCE_LARGE[k][2]) if REFERENCE_DUEL[k][3] == 'up'
         else max(REFERENCE_DUEL[k][2], REFERENCE_LARGE[k][2])),
        REFERENCE_DUEL[k][3],
        REFERENCE_DUEL[k][4],
    )
    for k in REFERENCE_DUEL
}

# Nine Quake 2 duel reference maps (q2duel1..8, koldduel1; gallery/profiles/q2_refs.json).
REFERENCE_Q2DUEL = {
    'sightline_3d_p90':           (957,   1528,  1950,  'down', '90th-pct 3D combat sightline (u)'),
    'sightline_3d_max':           (1126,  1765,  2250,  'down', 'longest 3D combat sightline (u)'),
    'exposure_p90':               (0.213, 0.318, 0.430, 'down', '90th-pct visible-floor exposure share'),
    'overlooked_by_area_k_p90':   (78.3,  173.1, 235.0, 'down', '90th-pct high-ground area shooting down (k sq u)'),
    'overlook_net_p05':           (-0.121, -0.037, -0.175, 'up', '5th-pct overlook asymmetry (kill-box tail)'),
    'overlook_net_p95':           (0.059, 0.137, 0.205, 'down', '95th-pct overlook asymmetry (perch tail)'),
    'killbox_share':              (0.048, 0.271, 0.360, 'down', 'floor share in kill boxes (high overlook + slow disengage)'),
    'perch_share':                (0.017, 0.113, 0.180, 'down', 'floor share on uncountered perches'),
    'disengage_p50_s':            (0.28,  0.64,  0.90,  'down', 'median disengage time to cover (s)'),
    'disengage_p90_s':            (1.17,  1.55,  2.15,  'down', '90th-pct disengage time to cover (s)'),
    'disengage_overlooked_p90_s': (0.50,  1.14,  1.65,  'down', '90th-pct disengage from overlooked floor (s)'),
    'rail_sightline_share':       (0.083, 0.686, 0.850, 'down', 'floor share on long rail sightlines (>= 975u)'),
}

# Three Quake 2 DM/TDM reference maps (q2dm1, q2dm3, q2rdm2; gallery/profiles/q2_refs.json).
REFERENCE_Q2DM = {
    'sightline_3d_p90':           (1235,  1391,  1800,  'down', '90th-pct 3D combat sightline (u)'),
    'sightline_3d_max':           (1653,  1946,  2500,  'down', 'longest 3D combat sightline (u)'),
    'exposure_p90':               (0.191, 0.338, 0.450, 'down', '90th-pct visible-floor exposure share'),
    'overlooked_by_area_k_p90':   (58.5,  258.6, 340.0, 'down', '90th-pct high-ground area shooting down (k sq u)'),
    'overlook_net_p05':           (-0.134, -0.048, -0.195, 'up', '5th-pct overlook asymmetry (kill-box tail)'),
    'overlook_net_p95':           (0.063, 0.166, 0.245, 'down', '95th-pct overlook asymmetry (perch tail)'),
    'killbox_share':              (0.048, 0.279, 0.370, 'down', 'floor share in kill boxes (high overlook + slow disengage)'),
    'perch_share':                (0.016, 0.094, 0.160, 'down', 'floor share on uncountered perches'),
    'disengage_p50_s':            (0.50,  0.71,  1.00,  'down', 'median disengage time to cover (s)'),
    'disengage_p90_s':            (1.20,  1.55,  2.15,  'down', '90th-pct disengage time to cover (s)'),
    'disengage_overlooked_p90_s': (0.96,  1.53,  2.15,  'down', '90th-pct disengage from overlooked floor (s)'),
    'rail_sightline_share':       (0.337, 0.574, 0.750, 'down', 'floor share on long rail sightlines (>= 975u)'),
}

REFERENCE_Q2ALL = {
    k: (
        min(REFERENCE_Q2DUEL[k][0], REFERENCE_Q2DM[k][0]),
        max(REFERENCE_Q2DUEL[k][1], REFERENCE_Q2DM[k][1]),
        (min(REFERENCE_Q2DUEL[k][2], REFERENCE_Q2DM[k][2]) if REFERENCE_Q2DUEL[k][3] == 'up'
         else max(REFERENCE_Q2DUEL[k][2], REFERENCE_Q2DM[k][2])),
        REFERENCE_Q2DUEL[k][3],
        REFERENCE_Q2DUEL[k][4],
    )
    for k in REFERENCE_Q2DUEL
}

# Exact worst single-hotspot ceilings across each classic reference pool (matching the
# per-classic 'hotspots' records in gallery/profiles/combat_refs.json and q2_refs.json) so healthy
# references emit zero false spatial kill-box or perch warnings while layouts exceeding them do.
_HOTSPOT_CEILINGS_DUEL = dict(kb_overlooked_k=249.6, kb_area_k=233.5, pc_overlooks_k=370.7, pc_overlooks_share=0.274)
_HOTSPOT_CEILINGS_LARGE = dict(kb_overlooked_k=251.1, kb_area_k=429.8, pc_overlooks_k=598.5, pc_overlooks_share=0.253)
_HOTSPOT_CEILINGS_Q2DUEL = dict(kb_overlooked_k=330.2, kb_area_k=252.7, pc_overlooks_k=451.8, pc_overlooks_share=0.269)
_HOTSPOT_CEILINGS_Q2DM = dict(kb_overlooked_k=394.0, kb_area_k=436.2, pc_overlooks_k=761.9, pc_overlooks_share=0.341)
HOTSPOT_CEILINGS = {
    'duel': _HOTSPOT_CEILINGS_DUEL,
    'large': _HOTSPOT_CEILINGS_LARGE,
    'all': {k: max(_HOTSPOT_CEILINGS_DUEL[k], _HOTSPOT_CEILINGS_LARGE[k]) for k in _HOTSPOT_CEILINGS_DUEL},
    'q2duel': _HOTSPOT_CEILINGS_Q2DUEL,
    'q2dm': _HOTSPOT_CEILINGS_Q2DM,
    'q2all': {k: max(_HOTSPOT_CEILINGS_Q2DUEL[k], _HOTSPOT_CEILINGS_Q2DM[k]) for k in _HOTSPOT_CEILINGS_Q2DUEL},
}

QW_REFS = ('duel', 'large', 'all')
Q2_REFS = ('q2duel', 'q2dm', 'q2all')
VALID_REFS = QW_REFS + Q2_REFS + ('auto',)


def resolve_ref(res_or_loaded, ref=None):
    """Resolve combatprofile --ref pool ('duel', 'large', 'all', 'q2duel', 'q2dm', 'q2all', or 'auto').

    When `ref` is None, defaults to 'q2duel' for Q2 BSP38 and 'duel' for QW.
    With `ref='auto'`, selects 'large'/'duel' on QW (floor_area_k > 1600 -> 'large')
    and 'q2dm'/'q2duel' on Q2 (area >= 3000k, or spawns >= 10 with area >= 1700k,
    or spawns >= 9 with area >= 2000k -> 'q2dm').
    """
    is_q2 = bool(res_or_loaded.get('is_q2')) or (res_or_loaded.get('game') == 'q2')
    if ref is None:
        return 'q2duel' if is_q2 else 'duel'
    if ref == 'auto':
        area_k = res_or_loaded.get('floor_area_k') or 0
        spawns = res_or_loaded.get('spawns') or 0
        if is_q2:
            if (area_k >= 3000
                    or (spawns >= 10 and area_k >= 1700)
                    or (spawns >= 9 and area_k >= 2000)):
                return 'q2dm'
            return 'q2duel'
        return 'large' if area_k > 1600 else 'duel'
    if ref in QW_REFS or ref in Q2_REFS:
        return ref
    raise ValueError(
        f"unknown --ref {ref!r} (expected one of {', '.join(VALID_REFS)})"
    )


def get_reference_table(ref='duel'):
    if ref == 'duel':
        return REFERENCE_DUEL, 'five compact QW classics'
    if ref == 'large':
        return REFERENCE_LARGE, 'ten larger QW classics'
    if ref == 'all':
        return REFERENCE_ALL, 'fifteen classic QW maps'
    if ref == 'q2duel':
        return REFERENCE_Q2DUEL, 'nine Q2 duel reference maps'
    if ref == 'q2dm':
        return REFERENCE_Q2DM, 'three Q2 DM/TDM reference maps'
    if ref == 'q2all':
        return REFERENCE_Q2ALL, 'twelve Q2 reference maps'
    raise ValueError(
        f"unknown --ref {ref!r} (expected 'duel', 'large', 'all', 'q2duel', 'q2dm', or 'q2all')"
    )


def classify_metric(value, spec):
    """Classify value against (healthy_lo, healthy_hi, extreme_bound, direction, desc)."""
    lo, hi, extreme, way, _ = spec
    if way == 'down':
        if value > extreme:
            return 'EXTREME'
        if value > hi:
            return 'HIGH'
        if value < lo:
            return 'LOW'
        return 'ok'
    if value < extreme:
        return 'EXTREME'
    if value < lo:
        return 'HIGH'
    if value > hi:
        return 'LOW'
    return 'ok'


def _grade_against_ref(metrics, killboxes, perches, resolved_ref):
    """Grade summary metrics and top hotspots against a resolved reference pool."""
    ref_table, _ = get_reference_table(resolved_ref)
    verdicts = {
        k: classify_metric(metrics[k], spec)
        for k, spec in ref_table.items()
        if k in metrics
    }
    warnings = []
    for k, v in verdicts.items():
        if v in ('HIGH', 'EXTREME'):
            lo, hi, ext, _way, desc = ref_table[k]
            warnings.append(dict(
                severity=v.lower(),
                metric=k,
                value=metrics[k],
                healthy_band=[lo, hi],
                extreme_bound=ext,
                message=f"{k}={metrics[k]} ({v} vs {resolved_ref} ref {lo}..{hi}): {desc}",
            ))
    hs_ceil = HOTSPOT_CEILINGS[resolved_ref]
    if killboxes:
        kb = killboxes[0]
        if (verdicts.get('killbox_share') in ('HIGH', 'EXTREME')
                or kb['max_overlooked_by_area_k'] > hs_ceil['kb_overlooked_k']
                or kb['area_k'] > hs_ceil['kb_area_k']):
            warnings.append(dict(
                severity='high',
                metric='killbox',
                value=kb['max_overlooked_by_area_k'],
                message=(f"uncountered kill box at {kb['center']} ({kb['area_k']}k sq u): "
                         f"up to {kb['max_overlooked_by_area_k']}k sq u ({int(round(100 * kb['max_overlooked_by']))}% floor) "
                         f"shoots down from above, disengage {kb['mean_disengage_s']}s..{kb['max_disengage_s']}s"
                         + (f" (dom overlooker {kb['dominant_overlooker']})" if kb['dominant_overlooker'] else '')),
            ))
    if perches:
        pc = perches[0]
        if (verdicts.get('perch_share') in ('HIGH', 'EXTREME')
                or pc['max_overlooks_area_k'] > hs_ceil['pc_overlooks_k']
                or pc['max_overlooks'] > hs_ceil['pc_overlooks_share']):
            warnings.append(dict(
                severity='high',
                metric='oppressive-perch',
                value=pc['max_overlooks_area_k'],
                message=(f"oppressive perch at {pc['center']} ({pc['area_k']}k sq u): "
                         f"overlooks up to {pc['max_overlooks_area_k']}k sq u ({int(round(100 * pc['max_overlooks']))}% floor) "
                         f"with {int(round(100 * pc['mean_overlooked_by']))}% counter-overlook"),
            ))
    return verdicts, warnings


def _parse_origin_vec(ent):
    raw = ent.get('origin')
    if not raw:
        return None
    parts = str(raw).split()
    if len(parts) < 3:
        return None
    try:
        return float(parts[0]), float(parts[1]), float(parts[2])
    except ValueError:
        return None


def _build_instagib_report(
    pts, max_sl_3d_raw, max_sl_2d, max_sl_dz, max_sl_tgt, sl_capped,
    B, roots0, is_q2, eff_eye, eff_body, cross_arena_ratio=DEFAULT_CROSS_ARENA_RATIO,
):
    """Build a rail-only Instagib hitscan sightline report from traced 3D LOS data.

    Focuses on the geometry that governs Instagib (1-hit-kill unlimited-range hitscan railgun):
    longest hitscan lines, cross-arena sightlines (>= cross_arena_ratio of arena diagonal),
    long-range rail exposure shares, and spawn-to-spawn instant-rail LOS pairs.
    """
    span_x = float(pts[:, 0].max() - pts[:, 0].min()) if len(pts) else 0.0
    span_y = float(pts[:, 1].max() - pts[:, 1].min()) if len(pts) else 0.0
    span_z = float(pts[:, 2].max() - pts[:, 2].min()) if len(pts) else 0.0
    arena_diag_2d = math.hypot(span_x, span_y)
    arena_diag_3d = math.sqrt(span_x * span_x + span_y * span_y + span_z * span_z)
    thresh_2d = cross_arena_ratio * arena_diag_2d
    thresh_3d = cross_arena_ratio * arena_diag_3d

    dedup_r = min(256.0, 0.25 * max(arena_diag_2d, 1.0))
    longest_lines = []
    order_sl = np.argsort(-max_sl_3d_raw)
    for idx in order_sl:
        L = float(max_sl_3d_raw[idx])
        tgt = int(max_sl_tgt[idx])
        if L <= 0.0 or tgt < 0:
            break
        p1 = pts[idx]
        p2 = pts[tgt]
        dup = False
        for prev in longest_lines:
            q1, q2 = prev['_p1'], prev['_p2']
            if ((np.linalg.norm(p1 - q1) < dedup_r and np.linalg.norm(p2 - q2) < dedup_r)
                    or (np.linalg.norm(p1 - q2) < dedup_r and np.linalg.norm(p2 - q1) < dedup_r)):
                dup = True
                break
        if dup:
            continue
        d2 = float(max_sl_2d[idx])
        dz = float(max_sl_dz[idx])
        elev = math.degrees(math.atan2(abs(dz), max(d2, 1e-6)))
        sr2 = round(d2 / arena_diag_2d, 3) if arena_diag_2d > 1e-6 else 0.0
        sr3 = round(L / arena_diag_3d, 3) if arena_diag_3d > 1e-6 else 0.0
        is_cross = bool(arena_diag_2d > 1e-6 and (d2 >= thresh_2d or L >= thresh_3d))
        longest_lines.append(dict(
            length_3d=round(L),
            length_2d=round(d2),
            dz=round(dz),
            elev_deg=round(elev, 1),
            span_ratio_2d=sr2,
            span_ratio_3d=sr3,
            cross_arena=is_cross,
            capped=bool(sl_capped[idx]),
            start=[round(float(p1[0])), round(float(p1[1])), round(float(p1[2]))],
            end=[round(float(p2[0])), round(float(p2[1])), round(float(p2[2]))],
            _p1=p1, _p2=p2,
        ))
        if len(longest_lines) >= 8:
            break
    for sl in longest_lines:
        sl.pop('_p1', None)
        sl.pop('_p2', None)

    cross_arena_lines = [sl for sl in longest_lines if sl['cross_arena']]
    if arena_diag_2d > 1e-6:
        cross_mask = (max_sl_2d >= thresh_2d) | (max_sl_3d_raw >= thresh_3d)
        cross_share = round(float(cross_mask.mean()), 3)
    else:
        cross_share = 0.0

    # Pairwise spawn-to-spawn hitscan LOS (critical in Instagib: instant spawn-kill lines)
    dm_spawns = []
    for ent in getattr(B, 'ents', ()):
        if ent.get('classname') != 'info_player_deathmatch':
            continue
        org = _parse_origin_vec(ent)
        if org is None:
            continue
        ox, oy, oz = org
        dxy = np.hypot(pts[:, 0] - ox, pts[:, 1] - oy)
        dz_arr = np.abs(pts[:, 2] - (oz - 24.0))
        score = dxy + 0.5 * dz_arr
        best_i = int(np.argmin(score))
        if dxy[best_i] <= 64.0 and dz_arr[best_i] <= 96.0:
            floor_pt = pts[best_i]
            node_idx = best_i
        else:
            floor_pt = np.array([ox, oy, oz - 24.0], dtype=np.float64)
            node_idx = -1
        dm_spawns.append((floor_pt, node_idx))

    if is_q2:
        tr = B.tracer
        col = tr.col
        q2_mask = np.int32(trace.MASK_SOLID)

        def _hitscan_clear(ax, ay, az, bx, by, bz):
            return bool(_q2_los_clear(
                tr.headnodes, tr.model_origins, col.node_planes, col.node_children,
                col.leaf_firstbrush, col.leaf_numbrushes, col.leafbrushes,
                col.brush_firstside, col.brush_numsides, col.brush_contents,
                col.brushside_planes, col.brushside_texinfo, col.texinfo_flags,
                col.plane_normals, col.plane_dists, col.plane_types,
                ax, ay, az, bx, by, bz, q2_mask,
            ))
    else:
        def _hitscan_clear(ax, ay, az, bx, by, bz):
            return bool(_los_multi_exact(
                roots0, B.nplane, B.nchild, B.lcont, B.pn, B.pd,
                ax, ay, az, bx, by, bz,
            ))

    spawn_pairs = []
    exposed_spawn_ids = set()
    for a in range(len(dm_spawns)):
        pa = dm_spawns[a][0]
        for b in range(a + 1, len(dm_spawns)):
            pb = dm_spawns[b][0]
            see_ab = _hitscan_clear(pa[0], pa[1], pa[2] + eff_eye, pb[0], pb[1], pb[2] + eff_body)
            see_ba = _hitscan_clear(pb[0], pb[1], pb[2] + eff_eye, pa[0], pa[1], pa[2] + eff_body)
            if see_ab or see_ba:
                exposed_spawn_ids.add(a)
                exposed_spawn_ids.add(b)
                d2 = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
                dz = float(pb[2] - pa[2])
                d3 = math.hypot(d2, dz)
                sr2 = round(d2 / arena_diag_2d, 3) if arena_diag_2d > 1e-6 else 0.0
                spawn_pairs.append(dict(
                    a=a, b=b,
                    length_3d=round(d3),
                    length_2d=round(d2),
                    dz=round(dz),
                    span_ratio_2d=sr2,
                    cross_arena=bool(arena_diag_2d > 1e-6 and (d2 >= thresh_2d or d3 >= thresh_3d)),
                    start=[round(float(pa[0])), round(float(pa[1])), round(float(pa[2]))],
                    end=[round(float(pb[0])), round(float(pb[1])), round(float(pb[2]))],
                ))
    spawn_pairs.sort(key=lambda p: p['length_3d'], reverse=True)
    snapped_sls = [float(max_sl_3d_raw[idx]) for _, idx in dm_spawns if idx >= 0]
    spawn_max_sl = round(max(snapped_sls)) if snapped_sls else 0

    return dict(
        mode='instagib',
        arena_span_xy=[round(span_x), round(span_y)],
        arena_diag_2d=round(arena_diag_2d),
        arena_diag_3d=round(arena_diag_3d),
        cross_arena_ratio=float(cross_arena_ratio),
        cross_arena_threshold_u=round(thresh_2d),
        cross_arena_share=cross_share,
        cross_arena_count=len(cross_arena_lines),
        max_span_ratio_3d=round(float(max_sl_3d_raw.max()) / arena_diag_3d, 3) if arena_diag_3d > 1e-6 else 0.0,
        rail_sightline_975_share=round(float((max_sl_3d_raw >= 975.0).mean()), 3),
        rail_sightline_1500_share=round(float((max_sl_3d_raw >= 1500.0).mean()), 3),
        longest_hitscan_lines=longest_lines,
        cross_arena_sightlines=cross_arena_lines,
        spawn_sightlines=dict(
            dm_spawns=len(dm_spawns),
            exposed_pairs=len(spawn_pairs),
            exposed_spawns=len(exposed_spawn_ids),
            spawn_max_sightline_3d=spawn_max_sl,
            pairs=spawn_pairs[:8],
        ),
    )


# ------------------------------------------------------------------ core analyzer
def combat_profile(path, name=None, *,
                   overlook_range=None,
                   max_sightline=DEFAULT_MAX_SIGHTLINE,
                   max_disengage=DEFAULT_MAX_DISENGAGE,
                   overlook_dz=DEFAULT_OVERLOOK_DZ,
                   shelter_area_k=None,
                   exposure_cut_ratio=None,
                   shelter_max_sightline=None,
                   sample_cap=DEFAULT_SAMPLE_CAP,
                   max_slices=DEFAULT_MAX_SLICES,
                   ref=None,
                   instagib=False,
                   cross_arena_ratio=DEFAULT_CROSS_ARENA_RATIO):
    """Run 3D combat visibility, overlook asymmetry, and disengage-time analysis on a BSP29/BSP38.

    Pass `instagib=True` to attach a rail-only hitscan sightline report (`res['instagib']`:
    longest hitscan lines, cross-arena sightlines, and spawn-to-spawn rail LOS).
    """
    if ((overlook_range is not None and overlook_range <= 0)
            or max_sightline <= 0 or max_disengage <= 0
            or overlook_dz <= 0
            or (shelter_area_k is not None and shelter_area_k < 0)
            or (exposure_cut_ratio is not None and not (0.0 < exposure_cut_ratio < 1.0))
            or (shelter_max_sightline is not None and shelter_max_sightline < 0)
            or not (0.0 < cross_arena_ratio <= 1.0)
            or sample_cap <= 0 or max_slices <= 0):
        raise ValueError('range, overlook_dz, sample_cap, and max_slices must be positive; shelter_area_k >= 0; 0 < exposure_cut_ratio < 1; 0 < cross_arena_ratio <= 1')
    if ref is not None and ref not in VALID_REFS:
        raise ValueError(f"unknown --ref {ref!r} (expected one of {', '.join(VALID_REFS)})")

    t0 = time.perf_counter()
    loaded = load_walkable_floor(path, name=name)
    B = loaded['bsp']
    game = loaded['game']
    is_q2 = loaded['is_q2']
    resolved_ref = resolve_ref(loaded, ref)
    ref_table, _ = get_reference_table(resolved_ref)
    ref_calibrated = (is_q2 == (resolved_ref in Q2_REFS))
    cmodel = combat_model(game)
    eff_overlook_range = float(cmodel['overlook_range'] if overlook_range is None else overlook_range)
    eff_shelter_area_k = float(cmodel['shelter_area_k'] if shelter_area_k is None else shelter_area_k)
    eff_cut_ratio = float(cmodel['exposure_cut_ratio'] if exposure_cut_ratio is None else exposure_cut_ratio)
    eff_shelter_max_sl = float(cmodel['shelter_max_sightline'] if shelter_max_sightline is None else shelter_max_sightline)
    eff_walk_speed = float(cmodel['walk_speed'])
    eff_eye = float(cmodel['eye_height'])
    eff_body = float(cmodel['body_height'])
    eff_kb_dis_s = float(cmodel['killbox_disengage_s'])

    roots0 = loaded['roots0']
    pts = loaded['pts']
    F = pts[:, 2]
    N = len(pts)
    nodes_reach = loaded['nodes_reach']
    x0, y0, nx, ny = loaded['x0'], loaded['y0'], loaded['nx'], loaded['ny']

    # 3D spatially-stratified area-weighted observer/target sample
    rep_pts, rep_w, rep_node_idx, sample_grid = select_representatives(pts, sample_cap=sample_cap)
    total_w = float(rep_w.sum())
    cell_area = float(C * C)
    total_area = total_w * cell_area

    # 1. Observer overlook power & 2. Full N x M 3D visibility pass
    if is_q2:
        tr = B.tracer
        col = tr.col
        q2_mask = np.int32(trace.MASK_SOLID)
        rep_power = _rep_overlook_power_q2(
            tr.headnodes, tr.model_origins, col.node_planes, col.node_children,
            col.leaf_firstbrush, col.leaf_numbrushes, col.leafbrushes,
            col.brush_firstside, col.brush_numsides, col.brush_contents,
            col.brushside_planes, col.brushside_texinfo, col.texinfo_flags,
            col.plane_normals, col.plane_dists, col.plane_types,
            rep_pts, rep_w, eff_overlook_range, float(overlook_dz),
            eff_eye, eff_body, q2_mask,
        )
        (max_sl_3d_raw, max_sl_2d, max_sl_dz, max_sl_tgt, sl_capped,
         exposure_w, overlooked_by_w, overlooks_w, dom_obs, obs_sees) = _compute_visibility_metrics_q2(
            tr.headnodes, tr.model_origins, col.node_planes, col.node_children,
            col.leaf_firstbrush, col.leaf_numbrushes, col.leafbrushes,
            col.brush_firstside, col.brush_numsides, col.brush_contents,
            col.brushside_planes, col.brushside_texinfo, col.texinfo_flags,
            col.plane_normals, col.plane_dists, col.plane_types,
            pts, rep_pts, rep_w, rep_node_idx, rep_power,
            eff_overlook_range, float(max_sightline), float(overlook_dz),
            eff_eye, eff_body, q2_mask,
        )
    else:
        rep_power = _rep_overlook_power(
            roots0, B.nplane, B.nchild, B.lcont, B.pn, B.pd,
            rep_pts, rep_w, eff_overlook_range, float(overlook_dz),
            eff_eye, eff_body,
        )
        (max_sl_3d_raw, max_sl_2d, max_sl_dz, max_sl_tgt, sl_capped,
         exposure_w, overlooked_by_w, overlooks_w, dom_obs, obs_sees) = _compute_visibility_metrics(
            roots0, B.nplane, B.nchild, B.lcont, B.pn, B.pd,
            pts, rep_pts, rep_w, rep_node_idx, rep_power,
            eff_overlook_range, float(max_sightline), float(overlook_dz),
            eff_eye, eff_body,
        )
    max_sl_3d = np.minimum(max_sl_3d_raw, float(max_sightline))
    sightline_capped_cells = int(sl_capped.sum())

    exposure_area = exposure_w * cell_area
    exposure_share = exposure_w / total_w
    overlooked_by_area_k = overlooked_by_w * cell_area / 1000.0
    overlooks_area_k = overlooks_w * cell_area / 1000.0
    overlooked_by_share = overlooked_by_w / total_w
    overlooks_share = overlooks_w / total_w
    overlook_net = overlooks_share - overlooked_by_share
    overlook_net_area_k = overlooks_area_k - overlooked_by_area_k

    # Effective shelter area capped to 15% of map area so tiny synthetic rooms still test disengage
    eff_shelter_area = min(eff_shelter_area_k * 1000.0, 0.15 * total_area)

    # 3. Per-cell bounded Dijkstra disengage distance/time
    overlooked_by_area = overlooked_by_w * cell_area
    reg_indptr, reg_indices = _build_overlook_regions(rep_pts)
    cell_sees = np.ascontiguousarray(obs_sees.T)
    disengage_dist, disengage_reason = _compute_disengage(
        loaded['indptr'], loaded['indices'], loaded['weights'],
        exposure_area, overlooked_by_area, dom_obs, cell_sees, rep_w,
        np.ascontiguousarray(rep_pts[:, 2]), np.ascontiguousarray(F),
        reg_indptr, reg_indices, float(overlook_dz), eff_shelter_area, float(max_disengage),
        cell_area, eff_cut_ratio, max_sl_3d, eff_shelter_max_sl,
    )
    disengage_time = disengage_dist / eff_walk_speed

    # 4. Aggregate map metrics
    overlooked_mask = overlooked_by_share > 0.0
    exposed_mask = (disengage_reason != 0)
    ov_dis_p90 = float(np.percentile(disengage_time[overlooked_mask], 90)) if np.any(overlooked_mask) else 0.0
    exp_dis_p50 = float(np.percentile(disengage_time[exposed_mask], 50)) if np.any(exposed_mask) else 0.0
    exp_dis_p90 = float(np.percentile(disengage_time[exposed_mask], 90)) if np.any(exposed_mask) else 0.0

    # Scale-invariant + share-aware kill-box & oppressive-perch masks
    killbox_mask = (
        ((overlooked_by_area_k >= 80.0) | (overlooked_by_share >= 0.08))
        & ((overlook_net_area_k <= -50.0) | (overlook_net <= -0.05))
        & (disengage_time >= eff_kb_dis_s)
    )
    perch_mask = (
        ((overlooks_area_k >= 160.0) | (overlooks_share >= 0.15))
        & ((overlook_net_area_k >= 100.0) | (overlook_net >= 0.10))
        & (overlooked_by_area_k <= 25.0)
        & (overlooked_by_share <= 0.025)
    )
    capped_mask = (disengage_reason == 4)

    # 5. Top spatially distinct 3D sightlines (ranked by true traced 3D length)
    top_sightlines = []
    order_sl = np.argsort(-max_sl_3d_raw)
    for idx in order_sl:
        L = float(max_sl_3d_raw[idx])
        tgt = int(max_sl_tgt[idx])
        if L <= 0.0 or tgt < 0:
            break
        p1 = pts[idx]
        p2 = pts[tgt]
        dup = False
        for prev in top_sightlines:
            q1, q2 = prev['_p1'], prev['_p2']
            if ((np.linalg.norm(p1 - q1) < 256.0 and np.linalg.norm(p2 - q2) < 256.0)
                    or (np.linalg.norm(p1 - q2) < 256.0 and np.linalg.norm(p2 - q1) < 256.0)):
                dup = True
                break
        if dup:
            continue
        d2 = float(max_sl_2d[idx])
        dz = float(max_sl_dz[idx])
        elev = math.degrees(math.atan2(abs(dz), max(d2, 1e-6)))
        top_sightlines.append(dict(
            length_3d=round(L),
            length_2d=round(d2),
            dz=round(dz),
            elev_deg=round(elev, 1),
            capped=bool(sl_capped[idx]),
            start=[round(float(p1[0])), round(float(p1[1])), round(float(p1[2]))],
            end=[round(float(p2[0])), round(float(p2[1])), round(float(p2[2]))],
            _p1=p1, _p2=p2,
        ))
        if len(top_sightlines) >= 5:
            break
    for sl in top_sightlines:
        sl.pop('_p1', None)
        sl.pop('_p2', None)

    # 6. Clustered hotspots
    killboxes = []
    for comp in _cluster_cells(np.nonzero(killbox_mask)[0], nodes_reach, min_cells=8):
        sub = pts[comp]
        ov_by = overlooked_by_share[comp]
        ov_by_k = overlooked_by_area_k[comp]
        ov_out = overlooks_share[comp]
        dis = disengage_time[comp]
        worst_local = comp[int(np.argmax(ov_by_k))]
        dom_j = int(dom_obs[worst_local])
        dom_pos = [round(float(v)) for v in rep_pts[dom_j]] if dom_j >= 0 else None
        killboxes.append(dict(
            cells=len(comp),
            area_k=round(len(comp) * C * C / 1000.0, 1),
            center=[round(float(sub[:, 0].mean())), round(float(sub[:, 1].mean())), round(float(sub[:, 2].mean()))],
            bounds=dict(x0=round(float(sub[:, 0].min())), x1=round(float(sub[:, 0].max())),
                        y0=round(float(sub[:, 1].min())), y1=round(float(sub[:, 1].max())),
                        z0=round(float(sub[:, 2].min())), z1=round(float(sub[:, 2].max()))),
            mean_overlooked_by=round(float(ov_by.mean()), 3),
            max_overlooked_by=round(float(ov_by.max()), 3),
            max_overlooked_by_area_k=round(float(ov_by_k.max()), 1),
            mean_overlooks=round(float(ov_out.mean()), 3),
            mean_disengage_s=round(float(dis.mean()), 2),
            max_disengage_s=round(float(dis.max()), 2),
            dominant_overlooker=dom_pos,
        ))
    killboxes.sort(key=lambda c_: (c_['area_k'] * c_['max_overlooked_by_area_k']), reverse=True)
    killboxes = killboxes[:6]

    perches = []
    for comp in _cluster_cells(np.nonzero(perch_mask)[0], nodes_reach, min_cells=6):
        sub = pts[comp]
        ov_out = overlooks_share[comp]
        ov_out_k = overlooks_area_k[comp]
        ov_by = overlooked_by_share[comp]
        perches.append(dict(
            cells=len(comp),
            area_k=round(len(comp) * C * C / 1000.0, 1),
            center=[round(float(sub[:, 0].mean())), round(float(sub[:, 1].mean())), round(float(sub[:, 2].mean()))],
            bounds=dict(x0=round(float(sub[:, 0].min())), x1=round(float(sub[:, 0].max())),
                        y0=round(float(sub[:, 1].min())), y1=round(float(sub[:, 1].max())),
                        z0=round(float(sub[:, 2].min())), z1=round(float(sub[:, 2].max()))),
            mean_overlooks=round(float(ov_out.mean()), 3),
            max_overlooks=round(float(ov_out.max()), 3),
            max_overlooks_area_k=round(float(ov_out_k.max()), 1),
            mean_overlooked_by=round(float(ov_by.mean()), 3),
        ))
    perches.sort(key=lambda c_: (c_['max_overlooks_area_k'], c_['area_k']), reverse=True)
    perches = perches[:6]

    slow_thresh = (
        float(cmodel['slow_zone_disengage_s'])
        if is_q2 and cmodel.get('slow_zone_disengage_s') is not None
        else ref_table['disengage_p90_s'][1]
    )
    slow_mask = (disengage_time >= slow_thresh) & exposed_mask
    slow_zones = []
    for comp in _cluster_cells(np.nonzero(slow_mask)[0], nodes_reach, min_cells=8):
        sub = pts[comp]
        dis = disengage_time[comp]
        exp = exposure_share[comp]
        worst_local = comp[int(np.argmax(dis))]
        dom_j = int(dom_obs[worst_local])
        dom_pos = [round(float(v)) for v in rep_pts[dom_j]] if dom_j >= 0 else None
        slow_zones.append(dict(
            cells=len(comp),
            area_k=round(len(comp) * C * C / 1000.0, 1),
            center=[round(float(sub[:, 0].mean())), round(float(sub[:, 1].mean())), round(float(sub[:, 2].mean()))],
            mean_disengage_s=round(float(dis.mean()), 2),
            max_disengage_s=round(float(dis.max()), 2),
            mean_exposure=round(float(exp.mean()), 3),
            dominant_overlooker=dom_pos,
        ))
    slow_zones.sort(key=lambda c_: (c_['max_disengage_s'], c_['area_k']), reverse=True)
    slow_zones = slow_zones[:6]

    # 7. Floor slices summary
    slices = compute_floor_slices(F, max_slices=max_slices)
    slice_summaries = []
    for s_idx, (zlo, zhi) in enumerate(slices):
        mask = (F >= zlo) & (F <= zhi) if s_idx == len(slices) - 1 else (F >= zlo) & (F < zhi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        slice_summaries.append(dict(
            z_lo=int(zlo), z_hi=int(zhi),
            cells=cnt,
            area_share=round(cnt / N, 3),
            sightline_3d_p90=round(float(np.percentile(max_sl_3d[mask], 90))),
            sightline_3d_max=round(float(max_sl_3d[mask].max())),
            exposure_median=round(float(np.median(exposure_share[mask])), 3),
            overlook_net_mean=round(float(overlook_net[mask].mean()), 3),
            overlook_net_min=round(float(overlook_net[mask].min()), 3),
            overlook_net_max=round(float(overlook_net[mask].max()), 3),
            disengage_p90_s=round(float(np.percentile(disengage_time[mask], 90)), 2),
        ))

    # 8. Core summary metrics
    metrics = dict(
        sightline_3d_p50=round(float(np.median(max_sl_3d))),
        sightline_3d_p90=round(float(np.percentile(max_sl_3d, 90))),
        sightline_3d_max=round(float(max_sl_3d.max())),
        exposure_median=round(float(np.median(exposure_share)), 3),
        exposure_p90=round(float(np.percentile(exposure_share, 90)), 3),
        exposure_area_k_p90=round(float(np.percentile(exposure_area, 90) / 1000.0), 1),
        overlook_share=round(float((overlooks_share > 0.0).mean()), 3),
        overlooked_share=round(float(overlooked_mask.mean()), 3),
        overlooked_by_p90=round(float(np.percentile(overlooked_by_share, 90)), 3),
        overlooks_p90=round(float(np.percentile(overlooks_share, 90)), 3),
        overlooked_by_area_k_p90=round(float(np.percentile(overlooked_by_area_k, 90)), 1),
        overlooks_area_k_p90=round(float(np.percentile(overlooks_area_k, 90)), 1),
        overlook_net_p05=round(float(np.percentile(overlook_net, 5)), 3),
        overlook_net_p95=round(float(np.percentile(overlook_net, 95)), 3),
        overlook_net_area_k_p05=round(float(np.percentile(overlook_net_area_k, 5)), 1),
        overlook_net_area_k_p95=round(float(np.percentile(overlook_net_area_k, 95)), 1),
        killbox_share=round(float(killbox_mask.mean()), 3),
        perch_share=round(float(perch_mask.mean()), 3),
        disengage_p50_u=round(float(np.median(disengage_dist))),
        disengage_p90_u=round(float(np.percentile(disengage_dist, 90))),
        disengage_p50_s=round(float(np.median(disengage_time)), 2),
        disengage_p90_s=round(float(np.percentile(disengage_time, 90)), 2),
        disengage_max_s=round(float(disengage_time.max()), 2),
        disengage_exposed_p50_s=round(exp_dis_p50, 2),
        disengage_exposed_p90_s=round(exp_dis_p90, 2),
        disengage_overlooked_p90_s=round(ov_dis_p90, 2),
        disengage_sheltered_share=round(float((disengage_reason == 0).mean()), 3),
        disengage_uncovered_share=round(float(capped_mask.mean()), 3),
    )
    if eff_shelter_max_sl > 0.0:
        metrics['rail_sightline_share'] = round(float((max_sl_3d >= eff_shelter_max_sl).mean()), 3)

    verdicts, warnings = _grade_against_ref(metrics, killboxes, perches, resolved_ref)

    elapsed = time.perf_counter() - t0
    instagib_report = (
        _build_instagib_report(
            pts, max_sl_3d_raw, max_sl_2d, max_sl_dz, max_sl_tgt, sl_capped,
            B, roots0, is_q2, eff_eye, eff_body, cross_arena_ratio=float(cross_arena_ratio),
        )
        if instagib else None
    )
    res = dict(
        map=loaded['map'],
        game=game.name,
        ref=resolved_ref,
        ref_auto=(ref == 'auto'),
        ref_calibrated=ref_calibrated,
        floor_area_k=loaded['floor_area_k'],
        eff_levels=loaded['eff_levels'],
        spawns=loaded['spawns'],
        reachable_cells=N,
        observer_samples=len(rep_pts),
        sample_grid=sample_grid,
        sightline_capped=bool(sightline_capped_cells > 0),
        sightline_capped_cells=sightline_capped_cells,
        combat_model=dict(
            cmodel,
            overlook_range=eff_overlook_range,
            shelter_area_k=eff_shelter_area_k,
            exposure_cut_ratio=eff_cut_ratio,
            shelter_max_sightline=eff_shelter_max_sl,
        ),
        settings=dict(
            overlook_range=eff_overlook_range,
            max_sightline=float(max_sightline),
            max_disengage=float(max_disengage),
            overlook_dz=float(overlook_dz),
            shelter_area_k=eff_shelter_area_k,
            exposure_cut_ratio=eff_cut_ratio,
            shelter_max_sightline=eff_shelter_max_sl,
            walk_speed=eff_walk_speed,
            sample_cap=int(sample_cap),
            instagib=bool(instagib),
        ),
        metrics=metrics,
        verdicts=verdicts,
        warnings=warnings,
        top_sightlines=top_sightlines,
        killboxes=killboxes,
        perches=perches,
        slow_zones=slow_zones,
        slices=slice_summaries,
        elapsed_s=round(elapsed, 2),
    )
    if instagib_report is not None:
        res['instagib'] = instagib_report
    res['_draw'] = dict(
        x0=x0, y0=y0, nx=nx, ny=ny,
        nodes_reach=nodes_reach,
        pts=pts,
        slices=slices,
        max_sl_3d=max_sl_3d,
        exposure_share=exposure_share,
        overlooked_by_share=overlooked_by_share,
        overlooks_share=overlooks_share,
        overlook_net=overlook_net,
        disengage_time=disengage_time,
        top_sightlines=top_sightlines,
        killboxes=killboxes,
        perches=perches,
        slow_zones=slow_zones,
    )
    return res


# ------------------------------------------------------------------ diff mode
# Per-metric noise floors below which layout diffs report 'unchanged' instead of jitter.
def _diff_tolerance(metric):
    if metric.endswith('_s'):
        return 0.03
    if '_area_k' in metric:
        return 8.0
    if metric.startswith('sightline_3d_') or metric.endswith('_u'):
        return 16.0
    return 0.01


def compare_profiles(before, after, ref=None):
    """Compare two combat_profile() results (_b1 vs _b2) for layout review."""
    g_before = before.get('game', 'qw')
    g_after = after.get('game', 'qw')
    if g_before != g_after:
        raise ValueError(f'combat diffs require matching games (got {g_before!r} vs {g_after!r})')
    is_q2 = (g_after == 'q2')
    if ref is not None:
        ref_name = resolve_ref(after, ref)
    else:
        ref_name = after.get('ref') or before.get('ref') or ('q2duel' if is_q2 else 'duel')
    ref_table, _ = get_reference_table(ref_name)
    ref_calibrated = (is_q2 == (ref_name in Q2_REFS))
    m1, m2 = before['metrics'], after['metrics']
    dir_map = {k: spec[3] for k, spec in ref_table.items()}
    dir_map.setdefault('rail_sightline_share', 'down')

    deltas = {}
    for k in m1:
        if k not in m2:
            continue
        v1, v2 = m1[k], m2[k]
        diff = round(v2 - v1, 4)
        pct = round(100.0 * (v2 - v1) / abs(v1), 1) if abs(v1) > 1e-9 else None
        trend = 'unchanged'
        tol = _diff_tolerance(k)
        if k in ref_table:
            lo, hi, _ext, way, _desc = ref_table[k]
            if way == 'down':
                d1 = max(0.0, v1 - hi)
                d2 = max(0.0, v2 - hi)
                safer = v2 < v1
            else:
                d1 = max(0.0, lo - v1)
                d2 = max(0.0, lo - v2)
                safer = v2 > v1
            if abs(diff) > tol:
                if d2 < d1 - 1e-4:
                    trend = 'improved'
                elif d2 > d1 + 1e-4:
                    trend = 'regressed'
                elif safer:
                    trend = 'tighter'
                else:
                    trend = 'looser'
        else:
            way = dir_map.get(k)
            if way is not None and abs(diff) > tol:
                safer = (v2 < v1) if way == 'down' else (v2 > v1)
                trend = 'tighter' if safer else 'looser'
        deltas[k] = dict(before=v1, after=v2, delta=diff, pct=pct, trend=trend)

    if before.get('ref') == ref_name and 'verdicts' in before and 'warnings' in before:
        b_verdicts, b_warnings = before['verdicts'], before['warnings']
    else:
        b_verdicts, b_warnings = _grade_against_ref(
            m1, before.get('killboxes', ()), before.get('perches', ()), ref_name
        )
    if after.get('ref') == ref_name and 'verdicts' in after and 'warnings' in after:
        a_verdicts, a_warnings = after['verdicts'], after['warnings']
    else:
        a_verdicts, a_warnings = _grade_against_ref(
            m2, after.get('killboxes', ()), after.get('perches', ()), ref_name
        )

    return dict(
        game=g_after,
        ref_calibrated=ref_calibrated,
        before_map=before['map'],
        after_map=after['map'],
        ref=ref_name,
        deltas=deltas,
        before_warnings=len(b_warnings),
        after_warnings=len(a_warnings),
        before_killboxes=len(before['killboxes']),
        after_killboxes=len(after['killboxes']),
        before_perches=len(before['perches']),
        after_perches=len(after['perches']),
        before=dict(map=before['map'], game=g_before, floor_area_k=before['floor_area_k'],
                    metrics=m1, verdicts=b_verdicts, warnings=b_warnings),
        after=dict(map=after['map'], game=g_after, floor_area_k=after['floor_area_k'],
                   metrics=m2, verdicts=a_verdicts, warnings=a_warnings),
    )


def format_instagib_report(res):
    """Format a rail-only Instagib sightline report (longest hitscan lines & cross-arena LOS)."""
    ig = res['instagib']
    m = res['metrics']
    is_q2 = (res.get('game') == 'q2')
    lines = []
    if is_q2:
        lines.append('game: q2')
    lines.append(
        f"instagib rail-only sightline report of {res['map']} ("
        f"{res['floor_area_k']}k sq u, span {ig['arena_span_xy'][0]}x{ig['arena_span_xy'][1]}u, "
        f"diag {ig['arena_diag_2d']}u 2D / {ig['arena_diag_3d']}u 3D, {res['elapsed_s']}s):"
    )
    pct_thr = int(round(100 * ig['cross_arena_ratio']))
    lines.append(
        f"   hitscan sightlines: p50={m['sightline_3d_p50']}u p90={m['sightline_3d_p90']}u "
        f"max={m['sightline_3d_max']}u ({int(round(100 * ig['max_span_ratio_3d']))}% of 3D diag) | "
        f">=975u: {100 * ig['rail_sightline_975_share']:.1f}% | "
        f">=1500u: {100 * ig['rail_sightline_1500_share']:.1f}%"
    )
    lines.append(
        f"   cross-arena (>={pct_thr}% diag = {ig['cross_arena_threshold_u']}u): "
        f"{100 * ig['cross_arena_share']:.1f}% floor ({ig['cross_arena_count']} distinct lines) | "
        f"exposure med={int(round(100 * m['exposure_median']))}% p90={int(round(100 * m['exposure_p90']))}% | "
        f"disengage p50={m['disengage_p50_s']}s p90={m['disengage_p90_s']}s"
    )
    if res.get('sightline_capped'):
        cap_u = int(round(res['settings']['max_sightline']))
        lines.append(
            f"   note: sightline cap hit ({cap_u}u) on {res['sightline_capped_cells']} cells — "
            f"raise --max-sightline to measure full unobstructed rail lines"
        )
    cap_u = int(round(res['settings']['max_sightline']))
    if ig['longest_hitscan_lines']:
        lines.append('   longest hitscan lines:')
        for sl in ig['longest_hitscan_lines'][:5]:
            tags = []
            if sl.get('cross_arena'):
                tags.append('CROSS-ARENA')
            if sl.get('capped'):
                tags.append(f'capped >{cap_u}u')
            suffix = f" [{' | '.join(tags)}]" if tags else ''
            lines.append(
                f"     {sl['length_3d']}u 3D ({sl['length_2d']}u 2D, {int(round(100 * sl['span_ratio_2d']))}% diag, "
                f"dz={sl['dz']:+d}u, {sl['elev_deg']} deg){suffix}: {tuple(sl['start'])} -> {tuple(sl['end'])}"
            )
    if ig['cross_arena_sightlines']:
        lines.append(f"   cross-arena sightlines (>={pct_thr}% of arena diagonal):")
        for sl in ig['cross_arena_sightlines'][:5]:
            lines.append(
                f"     {sl['length_3d']}u 3D ({sl['length_2d']}u 2D, {int(round(100 * sl['span_ratio_2d']))}% diag, "
                f"dz={sl['dz']:+d}u): {tuple(sl['start'])} -> {tuple(sl['end'])}"
            )
    else:
        lines.append(f"   cross-arena sightlines (>={pct_thr}% of arena diagonal): none")
    sp = ig['spawn_sightlines']
    lines.append(
        f"   spawn rail exposure: {sp['exposed_pairs']} mutual-LOS pair(s) across {sp['dm_spawns']} DM spawns "
        f"({sp['exposed_spawns']} exposed spawns, worst spawn hitscan {sp['spawn_max_sightline_3d']}u)"
    )
    for pair in sp['pairs'][:3]:
        tag = ' [CROSS-ARENA]' if pair.get('cross_arena') else ''
        lines.append(
            f"     spawn {pair['a']} <-> spawn {pair['b']}: {pair['length_3d']}u 3D "
            f"({pair['length_2d']}u 2D, {int(round(100 * pair['span_ratio_2d']))}% diag){tag}: "
            f"{tuple(pair['start'])} -> {tuple(pair['end'])}"
        )
    return '\n'.join(lines)


# ------------------------------------------------------------------ formatting
def format_report(res):
    if res.get('instagib'):
        return format_instagib_report(res)
    is_q2 = (res.get('game') == 'q2')
    ref_table, ref_label = get_reference_table(res['ref'])
    auto_suffix = f", auto-selected --ref {res['ref']}" if res.get('ref_auto') else ''
    m = res['metrics']
    lines = []
    if is_q2:
        lines.append('game: q2')
        cm = res.get('combat_model') or combat_model(games.Q2)
        lines.append(
            f"combat profile of {res['map']} (ref: {ref_label}{auto_suffix}; "
            f"{res['floor_area_k']}k sq u, {res['reachable_cells']} cells, "
            f"{res['observer_samples']} obs @{res['sample_grid']}u, {res['elapsed_s']}s):"
        )
        base_cm = combat_model(games.Q2)
        overridden = any(
            abs(float(cm[k]) - float(base_cm[k])) > 1e-9
            for k in ('overlook_range', 'exposure_cut_ratio', 'shelter_area_k', 'shelter_max_sightline')
            if k in cm and cm[k] is not None and base_cm.get(k) is not None
        )
        cfg_label = 'custom settings' if overridden else 'calibrated defaults'
        sl_part = (
            f" & sl < {cm['shelter_max_sightline']:g}u"
            if cm['shelter_max_sightline'] > 0
            else " (no sightline cap)"
        )
        lines.append(
            f"   model: walk {cm['walk_speed']:g} u/s, rocket {cm['rocket_speed']:g} u/s "
            f"({cm['rocket_splash_radius']:g}u splash), rail {cm['long_hitscan_damage']:g} dmg hitscan; "
            f"{cfg_label}: overlook {cm['overlook_range']:g}u, "
            f"cover cut {int(round(100 * (1.0 - cm['exposure_cut_ratio'])))}%, "
            f"shelter <= {cm['shelter_area_k']:g}k{sl_part}"
        )
        for k, (lo, hi, ext, _way, desc) in ref_table.items():
            if k not in m:
                continue
            v = m[k]
            verd = res['verdicts'][k]
            lines.append(f"   {k:27s} {str(v):>7s}   ref {lo}..{hi:<6} (ext {ext:<6})  {verd:7s}  {desc}")
        if 'rail_sightline_share' in m and 'rail_sightline_share' not in ref_table:
            lines.append(
                f"   {'rail_sightline_share':27s} {str(m['rail_sightline_share']):>7s}   "
                f"floor share on long rail sightlines (>= {cm['shelter_max_sightline']:g}u)"
            )
    else:
        lines.append(
            f"combat profile of {res['map']} (ref: {ref_label}{auto_suffix}; "
            f"{res['floor_area_k']}k sq u, {res['reachable_cells']} cells, "
            f"{res['observer_samples']} obs @{res['sample_grid']}u, {res['elapsed_s']}s):"
        )
        for k, (lo, hi, ext, _way, desc) in ref_table.items():
            if k not in m:
                continue
            v = m[k]
            verd = res['verdicts'][k]
            lines.append(f"   {k:27s} {str(v):>7s}   ref {lo}..{hi:<6} (ext {ext:<6})  {verd:7s}  {desc}")
    lines.append(
        f"   summary: sightline p50={m['sightline_3d_p50']}u p90={m['sightline_3d_p90']}u max={m['sightline_3d_max']}u | "
        f"exposure med={int(round(100*m['exposure_median']))}% p90={int(round(100*m['exposure_p90']))}% | "
        f"killbox={100*m['killbox_share']:.1f}% perch={100*m['perch_share']:.1f}% | "
        f"disengage p50={m['disengage_p50_s']}s p90={m['disengage_p90_s']}s ov90={m['disengage_overlooked_p90_s']}s"
    )
    if res.get('sightline_capped'):
        cap_u = int(round(res['settings']['max_sightline']))
        lines.append(
            f"   note: sightline cap hit ({cap_u}u) on {res['sightline_capped_cells']} cells — "
            f"raise --max-sightline to measure full unobstructed lengths"
        )
    if res['top_sightlines']:
        cap_u = int(round(res['settings']['max_sightline']))
        lines.append("   longest 3D sightlines:")
        for sl in res['top_sightlines'][:3]:
            suffix = f' [capped >{cap_u}u]' if sl.get('capped') else ''
            lines.append(
                f"     {sl['length_3d']}u 3D ({sl['length_2d']}u 2D, dz={sl['dz']:+d}u, {sl['elev_deg']} deg){suffix}: "
                f"{tuple(sl['start'])} -> {tuple(sl['end'])}"
            )
    if res['killboxes']:
        lines.append("   kill boxes (high overlook-from-above + slow disengage):")
        for kb in res['killboxes'][:3]:
            ov = f", dom overlooker {tuple(kb['dominant_overlooker'])}" if kb['dominant_overlooker'] else ''
            lines.append(
                f"     at {tuple(kb['center'])} ({kb['area_k']}k sq u): "
                f"shot down by up to {kb['max_overlooked_by_area_k']}k sq u ({int(round(100*kb['max_overlooked_by']))}% floor), "
                f"disengage {kb['mean_disengage_s']}s..{kb['max_disengage_s']}s{ov}"
            )
    if res['perches']:
        lines.append("   oppressive perches (high uncountered overlook):")
        for pc in res['perches'][:3]:
            lines.append(
                f"     at {tuple(pc['center'])} ({pc['area_k']}k sq u): "
                f"overlooks up to {pc['max_overlooks_area_k']}k sq u ({int(round(100*pc['max_overlooks']))}% floor, "
                f"counter-overlook {int(round(100*pc['mean_overlooked_by']))}%)"
            )
    if not res.get('ref_calibrated', True):
        lines.append(
            f"   note: --ref {res['ref']} is a {'QW' if is_q2 else 'Q2'} pool, so these band grades are not "
            f"calibrated for this {'Q2' if is_q2 else 'QW'} map"
        )
    if res['warnings']:
        lines.append("   WARNINGS:")
        for w in res['warnings']:
            lines.append(f"     [{w['severity'].upper()}] {w['message']}")
    else:
        lines.append("   no combat-exposure warnings against reference bands")
    return '\n'.join(lines)


def format_diff_report(diff):
    is_q2 = (diff.get('game') == 'q2')
    ref_table, ref_label = get_reference_table(diff['ref'])
    lines = []
    if is_q2:
        lines.append('game: q2')
    header_ref = f'ref: {ref_label}'
    lines.extend([
        f"combat diff: {diff['before_map']} -> {diff['after_map']} ({header_ref}):",
        f"   warnings: {diff['before_warnings']} -> {diff['after_warnings']} | "
        f"killboxes: {diff['before_killboxes']} -> {diff['after_killboxes']} | "
        f"perches: {diff['before_perches']} -> {diff['after_perches']}",
    ])
    if not diff.get('ref_calibrated', True):
        lines.append(
            f"   note: --ref {diff['ref']} is a {'QW' if is_q2 else 'Q2'} pool, so these band grades are not "
            f"calibrated for this {'Q2' if is_q2 else 'QW'} map"
        )
    metric_keys = list(ref_table.keys()) + (
        ['rail_sightline_share']
        if 'rail_sightline_share' in diff['deltas'] and 'rail_sightline_share' not in ref_table
        else []
    )
    for k in metric_keys:
        if k not in diff['deltas']:
            continue
        d = diff['deltas'][k]
        sign = '+' if d['delta'] > 0 else ''
        pct = f" ({d['pct']:+.1f}%)" if d['pct'] is not None else ''
        lines.append(
            f"   {k:27s} {str(d['before']):>7s} -> {str(d['after']):>7s}  "
            f"[{sign}{d['delta']}{pct}]  {d['trend']}"
        )
    return '\n'.join(lines)


# ------------------------------------------------------------------ heatmaps
def _slice_grid(D, z_lo, z_hi, is_last, values, mode='max'):
    """Rasterize per-cell values into a (ny, nx) array for one Z slice."""
    grid = np.full((D['ny'], D['nx']), np.nan, np.float64)
    F = D['pts'][:, 2]
    mask = (F >= z_lo) & (F <= z_hi) if is_last else (F >= z_lo) & (F < z_hi)
    idxs = np.nonzero(mask)[0]
    nodes = D['nodes_reach']
    for k in idxs:
        gi, gj, _ = nodes[int(k)]
        val = float(values[int(k)])
        cur = grid[gj, gi]
        if math.isnan(cur):
            grid[gj, gi] = val
        elif mode == 'max':
            if val > cur:
                grid[gj, gi] = val
        elif mode == 'absmax':
            if abs(val) > abs(cur):
                grid[gj, gi] = val
    return grid


def _style_world_axes(ax, show_x, show_y):
    """Apply readable world-coordinate ticks and subtle gridlines on dark heatmap panels."""
    from matplotlib.ticker import MaxNLocator

    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.tick_params(
        colors='#999', labelsize=6.5, length=2.5, pad=2,
        labelbottom=show_x, labelleft=show_y,
    )
    ax.grid(color='#ffffff', alpha=0.08, linewidth=0.5, linestyle='--')
    for sp in ax.spines.values():
        sp.set_color('#3a3d42')
        sp.set_linewidth(0.6)


def draw(res, out):
    """Render floor-sliced 3-column combat heatmap PNG (3D sightlines, overlook asymmetry, disengage time)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    D = res['_draw']
    slices = D['slices']
    nrows = max(1, len(slices))
    aspect = D['ny'] / max(D['nx'], 1)
    col_w = 4.6
    row_h = max(2.8, min(4.6, col_w * aspect + 0.5))
    fig, axes = plt.subplots(nrows, 3, figsize=(col_w * 3 + 1.4, row_h * nrows + 1.2),
                             facecolor='#18191b', squeeze=False)

    sl_vmax = max(1200.0, float(np.percentile(D['max_sl_3d'], 99)))
    ov_vlim = max(0.12, float(np.percentile(np.abs(D['overlook_net']), 99)))
    dis_vmax = min(2.5, max(1.2, float(np.percentile(D['disengage_time'], 97))))
    extent = [D['x0'], D['x0'] + D['nx'] * C, D['y0'], D['y0'] + D['ny'] * C]

    m = res['metrics']
    tags = []
    if res.get('game') and res['game'] != 'qw':
        tags.append(res['game'])
    if res.get('instagib'):
        tags.append('instagib')
    game_tag = f" [{' / '.join(tags)}]" if tags else ''
    fig.suptitle(
        f"{res['map']}{game_tag} — 3D Combat Profile  |  sightline p90 {m['sightline_3d_p90']}u (max {m['sightline_3d_max']}u)  |  "
        f"overlook net [{m['overlook_net_p05']:+.2f}, {m['overlook_net_p95']:+.2f}]  |  "
        f"disengage p50 {m['disengage_p50_s']}s / p90 {m['disengage_p90_s']}s\n"
        f"overlays: cyan dashed = longest 3D sightlines  |  yellow x = kill box  |  green ^ = perch  |  cyan o = slow disengage",
        color='white', fontsize=9.2, y=0.992,
    )

    col_titles = [
        '3D Sightline Length (u)',
        'Overlook Asymmetry (-killbox / +perch)',
        'Disengage / Time to Cover (s)',
    ]

    for r_idx, (zlo, zhi) in enumerate(slices):
        is_last = (r_idx == len(slices) - 1)
        g_sl = _slice_grid(D, zlo, zhi, is_last, D['max_sl_3d'], mode='max')
        g_ov = _slice_grid(D, zlo, zhi, is_last, D['overlook_net'], mode='absmax')
        g_ds = _slice_grid(D, zlo, zhi, is_last, D['disengage_time'], mode='max')

        specs = [
            (g_sl, 'inferno', 0.0, sl_vmax),
            (g_ov, 'RdBu', -ov_vlim, ov_vlim),
            (g_ds, 'magma', 0.0, dis_vmax),
        ]
        for c_idx, (g, cmap, vmin, vmax) in enumerate(specs):
            ax = axes[r_idx, c_idx]
            ax.set_facecolor('#0d0d0e')
            im = ax.imshow(g, origin='lower', extent=extent, cmap=cmap,
                           vmin=vmin, vmax=vmax, interpolation='nearest')
            _style_world_axes(ax, show_x=is_last, show_y=(c_idx == 0))
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], color='white', fontsize=9)
            if c_idx == 0:
                ax.set_ylabel(f'y  (z {int(zlo)}..{int(zhi)})', color='#ccc', fontsize=8)
            if is_last:
                ax.set_xlabel('x (world u)', color='#999', fontsize=7.5)
            if c_idx == 0:
                for sl in D['top_sightlines'][:2]:
                    s_z, e_z = sl['start'][2], sl['end'][2]
                    if (zlo <= s_z <= zhi) or (zlo <= e_z <= zhi):
                        ax.plot(
                            [sl['start'][0], sl['end'][0]],
                            [sl['start'][1], sl['end'][1]],
                            '--', color='#00f0ff', lw=1.2, alpha=0.85,
                        )
            elif c_idx == 1:
                for kb in D['killboxes'][:3]:
                    if zlo <= kb['center'][2] <= zhi:
                        ax.plot(kb['center'][0], kb['center'][1],
                                'x', color='#ffff00', ms=7, mew=1.8)
                for pc in D['perches'][:3]:
                    if zlo <= pc['center'][2] <= zhi:
                        ax.plot(pc['center'][0], pc['center'][1],
                                '^', color='#00ff88', ms=6, mec='black', mew=0.6)
            elif c_idx == 2:
                for sz in D['slow_zones'][:3]:
                    if zlo <= sz['center'][2] <= zhi:
                        ax.plot(sz['center'][0], sz['center'][1],
                                'o', mfc='none', mec='#00f0ff', ms=7, mew=1.5)
            cb = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.02)
            cb.ax.tick_params(colors='#bbb', labelsize=7)

    fig_h = row_h * nrows + 1.2
    top_rect = max(0.84, min(0.96, 1.0 - 0.64 / fig_h))
    plt.tight_layout(rect=[0, 0, 1, top_rect])
    fig.savefig(out, dpi=115, facecolor=fig.get_facecolor())
    plt.close(fig)


def draw_diff(before, after, diff, out):
    """Render floor-sliced spatial diff heatmap (_b2 - _b1) on shared 16u world coordinates."""
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.colors import LinearSegmentedColormap
    import matplotlib.pyplot as plt

    diff_cmap = LinearSegmentedColormap.from_list(
        'combat_diff',
        ['#16d96a', '#1b6d41', '#2c3036', '#8d2b2b', '#ff3b30'],
    )

    D1, D2 = before['_draw'], after['_draw']
    x0 = min(D1['x0'], D2['x0'])
    y0 = min(D1['y0'], D2['y0'])
    x1 = max(D1['x0'] + D1['nx'] * C, D2['x0'] + D2['nx'] * C)
    y1 = max(D1['y0'] + D1['ny'] * C, D2['y0'] + D2['ny'] * C)
    nx = int(round((x1 - x0) / C))
    ny = int(round((y1 - y0) / C))
    extent = [x0, x0 + nx * C, y0, y0 + ny * C]

    F_all = np.concatenate([D1['pts'][:, 2], D2['pts'][:, 2]])
    slices = compute_floor_slices(F_all, max_slices=max(len(D1['slices']), len(D2['slices'])))
    nrows = max(1, len(slices))
    aspect = ny / max(nx, 1)
    col_w = 4.6
    row_h = max(2.8, min(4.6, col_w * aspect + 0.5))
    fig, axes = plt.subplots(nrows, 3, figsize=(col_w * 3 + 1.4, row_h * nrows + 1.2),
                             facecolor='#18191b', squeeze=False)

    def raster_shared(D, zlo, zhi, is_last, values, mode='max'):
        g = np.full((ny, nx), np.nan, np.float64)
        F = D['pts'][:, 2]
        mask = (F >= zlo) & (F <= zhi) if is_last else (F >= zlo) & (F < zhi)
        off_i = int(round((D['x0'] - x0) / C))
        off_j = int(round((D['y0'] - y0) / C))
        nodes = D['nodes_reach']
        for k in np.nonzero(mask)[0]:
            gi, gj, _ = nodes[int(k)]
            ci, cj = gi + off_i, gj + off_j
            if 0 <= ci < nx and 0 <= cj < ny:
                val = float(values[int(k)])
                cur = g[cj, ci]
                if math.isnan(cur):
                    g[cj, ci] = val
                elif mode == 'max' and val > cur:
                    g[cj, ci] = val
                elif mode == 'absmax' and abs(val) > abs(cur):
                    g[cj, ci] = val
        return g

    d_sl_all = []
    d_ov_all = []
    d_ds_all = []
    slice_grids = []
    for r_idx, (zlo, zhi) in enumerate(slices):
        is_last = (r_idx == len(slices) - 1)
        g1_sl = raster_shared(D1, zlo, zhi, is_last, D1['max_sl_3d'], 'max')
        g2_sl = raster_shared(D2, zlo, zhi, is_last, D2['max_sl_3d'], 'max')
        g_sl = g2_sl - g1_sl
        g_ov = (np.abs(raster_shared(D2, zlo, zhi, is_last, D2['overlook_net'], 'absmax'))
                - np.abs(raster_shared(D1, zlo, zhi, is_last, D1['overlook_net'], 'absmax')))
        g_ds = (raster_shared(D2, zlo, zhi, is_last, D2['disengage_time'], 'max')
                - raster_shared(D1, zlo, zhi, is_last, D1['disengage_time'], 'max'))

        # Floor present in only one build (cyan = added in after, violet = removed from before)
        added = np.isfinite(g2_sl) & ~np.isfinite(g1_sl)
        removed = np.isfinite(g1_sl) & ~np.isfinite(g2_sl)
        chg_rgba = np.zeros((ny, nx, 4), np.float32)
        chg_rgba[added] = (0.22, 0.74, 0.97, 0.78)
        chg_rgba[removed] = (0.75, 0.52, 0.99, 0.72)

        slice_grids.append((zlo, zhi, g_sl, g_ov, g_ds, chg_rgba))
        if np.any(np.isfinite(g_sl)):
            d_sl_all.append(np.abs(g_sl[np.isfinite(g_sl)]))
        if np.any(np.isfinite(g_ov)):
            d_ov_all.append(np.abs(g_ov[np.isfinite(g_ov)]))
        if np.any(np.isfinite(g_ds)):
            d_ds_all.append(np.abs(g_ds[np.isfinite(g_ds)]))

    v_sl = max(128.0, float(np.percentile(np.concatenate(d_sl_all), 98))) if d_sl_all else 256.0
    v_ov = max(0.05, float(np.percentile(np.concatenate(d_ov_all), 98))) if d_ov_all else 0.15
    v_ds = max(0.25, float(np.percentile(np.concatenate(d_ds_all), 98))) if d_ds_all else 0.50

    dlt = diff['deltas']
    game_tag = f" [{diff['game']}]" if diff.get('game') and diff['game'] != 'qw' else ''
    fig.suptitle(
        f"Combat Diff{game_tag}: {diff['before_map']} -> {diff['after_map']}  |  "
        f"sightline p90 {int(round(dlt['sightline_3d_p90']['delta'])):+d}u  |  "
        f"killbox p05 {dlt['overlook_net_p05']['delta']:+.3f}  |  "
        f"disengage p90 {dlt['disengage_p90_s']['delta']:+.2f}s\n"
        f"green = improved  |  dark slate = unchanged  |  red = worse  |  cyan = added floor  |  violet = removed floor",
        color='white', fontsize=9.2, y=0.992,
    )

    col_titles = [
        'Delta 3D Sightline (u)',
        'Delta |Overlook Asymmetry|',
        'Delta Disengage Time (s)',
    ]
    for r_idx, (zlo, zhi, g_sl, g_ov, g_ds, chg_rgba) in enumerate(slice_grids):
        is_last = (r_idx == len(slice_grids) - 1)
        for c_idx, (g, vlim) in enumerate(((g_sl, v_sl), (g_ov, v_ov), (g_ds, v_ds))):
            ax = axes[r_idx, c_idx]
            ax.set_facecolor('#0d0d0e')
            im = ax.imshow(g, origin='lower', extent=extent, cmap=diff_cmap,
                           vmin=-vlim, vmax=vlim, interpolation='nearest')
            if np.any(chg_rgba[:, :, 3] > 0):
                ax.imshow(chg_rgba, origin='lower', extent=extent, interpolation='nearest')
            _style_world_axes(ax, show_x=is_last, show_y=(c_idx == 0))
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], color='white', fontsize=9)
            if c_idx == 0:
                ax.set_ylabel(f'y  (z {int(zlo)}..{int(zhi)})', color='#ccc', fontsize=8)
            if is_last:
                ax.set_xlabel('x (world u)', color='#999', fontsize=7.5)
            cb = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.02)
            cb.ax.tick_params(colors='#bbb', labelsize=7)

    fig_h = row_h * nrows + 1.2
    top_rect = max(0.84, min(0.96, 1.0 - 0.64 / fig_h))
    plt.tight_layout(rect=[0, 0, 1, top_rect])
    fig.savefig(out, dpi=115, facecolor=fig.get_facecolor())
    plt.close(fig)


# ------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(
        description='3D BSP exposure, overlook asymmetry & disengage-time analyzer.',
        allow_abbrev=False,
    )
    ap.add_argument('maps', nargs='*', help='Compiled BSP29/BSP38 map file(s)')
    ap.add_argument('--diff', nargs='+', metavar='BSP',
                    help='Compare two builds: --diff b1.bsp b2.bsp (or pass b1.bsp --diff b2.bsp)')
    ap.add_argument('--ref', choices=VALID_REFS, default=None,
                    help='Reference pool: duel, large, all (QW); q2duel, q2dm, q2all (Q2); or auto '
                         '(default: duel for QW, q2duel for Q2)')
    ap.add_argument('--json', dest='json_out', help='Write structured JSON report to path')
    ap.add_argument('--png', dest='png_out', help='Write heatmap PNG to explicit file path (single map or diff)')
    ap.add_argument('--png-dir', dest='png_dir', help='Write heatmap PNG(s) into directory')
    ap.add_argument('--slices', type=int, default=DEFAULT_MAX_SLICES,
                    help=f'Maximum floor Z-slices for heatmaps (default: {DEFAULT_MAX_SLICES})')
    ap.add_argument('--overlook-range', type=float, default=None,
                    help='Horizontal range for overlook checks in units (default: per-game; QW 1200, Q2 2000)')
    ap.add_argument('--overlook-dz', type=float, default=DEFAULT_OVERLOOK_DZ,
                    help=f'Minimum vertical elevation delta for overlook checks in units (default: {int(DEFAULT_OVERLOOK_DZ)})')
    ap.add_argument('--max-sightline', type=float, default=DEFAULT_MAX_SIGHTLINE,
                    help=f'Maximum 3D sightline distance in units (default: {int(DEFAULT_MAX_SIGHTLINE)})')
    ap.add_argument('--max-disengage', type=float, default=DEFAULT_MAX_DISENGAGE,
                    help=f'Disengage search cap in walk units (default: {int(DEFAULT_MAX_DISENGAGE)})')
    ap.add_argument('--shelter-area-k', type=float, default=None,
                    help='Visible area (k sq u) below which un-overlooked floor counts as cover (default: per-game; QW 64, Q2 48)')
    ap.add_argument('--exposure-cut-ratio', type=float, default=None,
                    help='Remaining visible-floor / watcher fraction that counts as cover, in (0, 1) (default: per-game; QW 0.50, Q2 0.35)')
    ap.add_argument('--shelter-max-sightline', type=float, default=None,
                    help='Max 3D sightline (u) allowed for sheltered cover; 0 disables (default: per-game; QW 0, Q2 975 = 1.5x rocket speed)')
    ap.add_argument('--sample-cap', type=int, default=DEFAULT_SAMPLE_CAP,
                    help=f'Maximum 3D observer sample buckets (default: {DEFAULT_SAMPLE_CAP})')
    ap.add_argument('--instagib', action='store_true',
                    help='Rail-only Instagib sightline report (longest hitscan lines, cross-arena sightlines, spawn rail LOS)')
    ap.add_argument('--cross-arena-ratio', type=float, default=DEFAULT_CROSS_ARENA_RATIO,
                    help=f'Minimum fraction of arena diagonal for cross-arena sightlines in --instagib (default: {DEFAULT_CROSS_ARENA_RATIO})')
    args = ap.parse_args(argv)

    if args.slices <= 0:
        ap.error('--slices must be positive')
    if args.png_out and args.png_dir:
        ap.error('--png and --png-dir are mutually exclusive')

    common = dict(
        overlook_range=args.overlook_range,
        overlook_dz=args.overlook_dz,
        max_sightline=args.max_sightline,
        max_disengage=args.max_disengage,
        shelter_area_k=args.shelter_area_k,
        exposure_cut_ratio=args.exposure_cut_ratio,
        shelter_max_sightline=args.shelter_max_sightline,
        sample_cap=args.sample_cap,
        max_slices=args.slices,
        ref=args.ref,
        instagib=args.instagib,
        cross_arena_ratio=args.cross_arena_ratio,
    )

    try:
        if args.diff is not None:
            if len(args.diff) == 2 and not args.maps:
                p1, p2 = args.diff
            elif len(args.diff) == 1 and len(args.maps) == 1:
                p1, p2 = args.maps[0], args.diff[0]
            else:
                ap.error('--diff requires exactly two BSP paths (e.g. --diff b1.bsp b2.bsp or b1.bsp --diff b2.bsp)')
            # Grade both builds against one pool: with --ref auto, use the newer build's pool for both
            b2 = combat_profile(p2, **common)
            b1 = combat_profile(p1, **{**common, 'ref': b2['ref']})
            diff = compare_profiles(b1, b2, ref=b2['ref'])
            if args.png_out or args.png_dir:
                out_png = args.png_out or os.path.join(args.png_dir, f"{b1['map']}_vs_{b2['map']}.diff.png")
                os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
                draw_diff(b1, b2, diff, out_png)
            print(format_diff_report(diff))
            if args.json_out:
                with open(args.json_out, 'w', encoding='utf-8') as f:
                    json.dump(diff, f, indent=1)
                    f.write('\n')
            return 0

        if not args.maps:
            ap.error('provide at least one .bsp path or use --diff b1.bsp b2.bsp')
        if args.png_out and len(args.maps) > 1:
            ap.error('--png supports a single input map; use --png-dir for multiple maps')

        results = []
        for p in args.maps:
            res = combat_profile(p, **common)
            if args.png_out or args.png_dir:
                out_png = args.png_out or os.path.join(args.png_dir, res['map'] + '.combat.png')
                os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
                draw(res, out_png)
            res.pop('_draw')
            print(format_report(res))
            results.append(res)

        if args.json_out:
            with open(args.json_out, 'w', encoding='utf-8') as f:
                json.dump(results if len(results) > 1 else results[0], f, indent=1)
                f.write('\n')
        return 0
    except (OSError, ValueError, AssertionError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2


numba_cache.bind_module_caches(globals())


if __name__ == '__main__':
    numba_cache.canonicalize_main_module(globals())
    sys.exit(main())
