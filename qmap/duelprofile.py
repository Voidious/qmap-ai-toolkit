"""Duel spawn vulnerability, recovery, and comeback-loop diagnostics on BSP29 / Q2 BSP38 maps.

Measures duel-specific spawn and control-loop geometry on compiled BSP29 (QuakeWorld)
and IBSP38 / QBSP38 (Quake 2) maps (sharing vprofile.py's player-hull movement graph
and exact LOS raycasting via hull-0 + func_wall in QW or trace.py brush tracing in Q2):
  - Spawn inventory & spacing: info_player_deathmatch count (separate from
    info_player_start), mutual eye-level LOS pairs, 3D spacing, and inter-spawn
    respawn sound exposure (1,000u ATTN_NORM in QW, 1,080u ATTN_IDLE in Q2).
  - Respawn vulnerability (from RA/MH in QW or BA/MH in Q2 control spots): respawn
    3D sound exposure (1,000u ATTN_NORM PHS-gated proxy in QW; 1,080u ATTN_IDLE
    PVS-gated EV_PLAYER_TELEPORT proxy in Q2), direct eye-to-body LOS from top-armor/MH
    and top-armor's dominant overlook, directed interception time, and time-to-LOS.
  - Out-of-control recovery (from each spawn): walk time (320 u/s QW, 300 u/s Q2),
    race margin vs. the control-item holder, and top-armor-overlook path exposure to
    reach a viable weapon, strong weapon, recovery armor (YA/GA in QW, CA/JA in Q2),
    health, and combined weapon + armor.
  - Trailing-player comeback loop: shortest and sheltered (top-armor-overlook-avoiding)
    YA <-> MH (QW) or CA <-> MH (Q2) cycle times, exposure share, and cycle ratio vs.
    RA <-> YA (QW) or BA <-> CA (Q2).

Usage:
    python3 qmap/duelprofile.py map.bsp [more.bsp ...]
        [--no-rj] [--rj-max-z Z] [--rj-max-horiz H]
        [--rj-time-cost S] [--rj-health-cost HP] [--rj-health-weight W]
        [--json out.json] [--png out.png | --png-dir figs/]

Diagnostics exit 0 by default (advisory); input errors exit 2.
See DUELPROFILE.md for metric definitions, classic reference bands, and caveats.
"""
import argparse
import hashlib
import heapq
import json
import math
import os
from pathlib import Path

import numpy as np
from numba import njit

import bsp as bspfile
import games
import itemprofile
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

EYE = float(vprofile.EYE)       # 46u above feet
BODY = float(vprofile.BODY)     # 32u above feet
WALK_SPEED = float(vprofile.WALK_SPEED)  # 320 u/s (QW default)

SOUND_HEAR_DIST = float(itemprofile.SOUND_HEAR_DIST)  # 1000u QW ATTN_NORM linear clip
# Q2 respawn() sets self->s.event = EV_PLAYER_TELEPORT (q2pro src/game/p_client.c:936),
# which plays misc/tele1.wav at ATTN_IDLE = 2 (src/client/entities.c:219):
# dist_mult = 2 * 0.0005 = 0.001, SOUND_FULLVOLUME = 80 -> 80 + 1/0.001 = 1080u
# (src/client/sound/main.c:638,854), PVS-gated as an entity event (src/server/entities.c:619,678).
# (games.Q2.sound_hear_dist = 2080u remains ATTN_NORM for item pickups in itemprofile.py.)
Q2_RESPAWN_HEAR_DIST = 1080.0
SOUND_EDGE_BAND = float(itemprofile.SOUND_EDGE_BAND)  # +/- 100u uncertainty band
LOS_RANGE = 1200.0
RA_LEDGE_RADIUS = 160.0
RA_LEDGE_DZ = 32.0
OVERLOOK_DZ = 64.0

# Shared spawn-flag thresholds (kept identical in qmap/pick_spawns.py --mode duel)
HOT_INTERCEPT_S = 1.0
TRAPPED_ARMOR_S = 4.0
TRAPPED_WEAPON_S = 2.5
TRAPPED_RACE_INTERCEPT_S = 1.5

VIABLE_WEAPONS = frozenset({'RL', 'LG', 'GL', 'SNG', 'SSG'})
STRONG_WEAPONS = frozenset({'RL', 'LG'})
RECOVERY_ARMOR = frozenset({'YA', 'GA'})
HEALTH_KINDS = frozenset({'H15', 'H25', 'MH'})

Q2_VIABLE_WEAPONS = frozenset({'RL', 'RG', 'SSG', 'CG', 'HB', 'GL'})
Q2_STRONG_WEAPONS = frozenset({'RL', 'RG'})
Q2_RECOVERY_ARMOR = frozenset({'CA', 'JA'})
Q2_HEALTH_KINDS = frozenset({'H10', 'H25', 'MH'})


def duel_model(game=games.QW):
    """Return per-game movement, audio, and item-role settings for duelprofile.py."""
    if isinstance(game, str):
        game = games.get_game(game)
    if game.name == 'q2':
        return dict(
            game='q2',
            eye=float(game.eye_height),
            body=float(game.body_height),
            walk_speed=float(game.max_speed),              # 300.0 u/s
            sound_hear_dist=float(game.sound_hear_dist),   # 2080.0 u (ATTN_NORM item pickups)
            respawn_hear_dist=Q2_RESPAWN_HEAR_DIST,        # 1080.0 u (ATTN_IDLE EV_PLAYER_TELEPORT)
            respawn_sound_attn='ATTN_IDLE',
            respawn_sound_gate='PVS-gated',
            sound_edge_band=SOUND_EDGE_BAND,
            top_armor='BA',
            mid_armor='CA',
            low_armor='JA',
            viable_weapons=Q2_VIABLE_WEAPONS,
            strong_weapons=Q2_STRONG_WEAPONS,
            recovery_armor=Q2_RECOVERY_ARMOR,
            health_kinds=Q2_HEALTH_KINDS,
            major_duel_kinds=frozenset({'BA', 'CA', 'MH', 'RL', 'RG'}),
        )
    return dict(
        game='qw',
        eye=float(game.eye_height),
        body=float(game.body_height),
        walk_speed=float(game.max_speed),                  # 320.0 u/s
        sound_hear_dist=float(game.sound_hear_dist),       # 1000.0 u (ATTN_NORM)
        respawn_hear_dist=float(game.sound_hear_dist),     # 1000.0 u (KTX play_teleport ATTN_NORM)
        respawn_sound_attn='ATTN_NORM',
        respawn_sound_gate='PHS-gated',
        sound_edge_band=SOUND_EDGE_BAND,
        top_armor='RA',
        mid_armor='YA',
        low_armor='GA',
        viable_weapons=VIABLE_WEAPONS,
        strong_weapons=STRONG_WEAPONS,
        recovery_armor=RECOVERY_ARMOR,
        health_kinds=HEALTH_KINDS,
        major_duel_kinds=frozenset({'RA', 'YA', 'MH', 'RL'}),
    )


# ------------------------------------------------------------------ reference bands
# Measured across the five classic QuakeWorld duel maps (aerowalk, ztndm3,
# dapak12, naked3, naked4) with this tool (see gallery/profiles/duel_refs.json;
# dm4 is stored separately in that file with role="negative_control" and is
# excluded from these bands).
# Format: metric -> (lo, hi, direction, description)
#   direction: 'range' (inside [lo, hi] ideal), 'up' (higher safer), 'down' (lower faster/safer)
REFERENCE = {
    'dm_spawns':                     (5,     7,     'range', 'info_player_deathmatch count'),
    'spawn_mutual_los_pairs':        (0,     1,     'down',  'DM spawn pairs with mutual eye LOS'),
    'intercept_min_median_s':        (1.89,  2.33,  'range', 'median RA/MH interception time to spawns (s)'),
    'time_to_los_median_s':          (0.0,   1.2,   'range', 'median RA/MH time to gain LOS on spawns (s)'),
    'recovery_weapon_max_s':         (0.87,  2.01,  'down',  'worst-spawn time to a viable weapon (s)'),
    'recovery_armor_max_s':          (1.97,  3.43,  'down',  'worst-spawn time to YA or GA (s)'),
    'weapon_plus_armor_max_s':       (2.06,  3.89,  'down',  'worst-spawn time to viable weapon + YA/GA (s)'),
    'safe_weapon_race_share':        (0.429, 0.833, 'up',    'spawns beating RA/MH to nearest viable weapon'),
    'ya_mh_best_cycle_s':            (2.6,   7.94,  'down',  'fastest YA <-> MH comeback loop cycle (s)'),
    'ya_mh_to_ra_ya_ratio':          (0.3,   1.04,  'down',  'YA <-> MH cycle divided by RA <-> YA cycle'),
}

Q2_DUEL_REFS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'gallery', 'profiles', 'q2_duel_refs.json',
)
Q2_MIN_REF_MAPS = 5
Q2_REFERENCE_METRIC_SPECS = (
    ('dm_spawns',               'range', 'info_player_deathmatch count'),
    ('spawn_mutual_los_pairs',  'down',  'DM spawn pairs with mutual eye LOS'),
    ('intercept_min_median_s',  'range', 'median BA/MH interception time to spawns (s)'),
    ('time_to_los_median_s',    'range', 'median BA/MH time to gain LOS on spawns (s)'),
    ('recovery_weapon_max_s',   'down',  'worst-spawn time to a viable weapon (s)'),
    ('recovery_armor_max_s',    'down',  'worst-spawn time to CA or JA (s)'),
    ('weapon_plus_armor_max_s', 'down',  'worst-spawn time to viable weapon + CA/JA (s)'),
    ('safe_weapon_race_share',  'up',    'spawns beating BA/MH to nearest viable weapon'),
    ('ya_mh_best_cycle_s',      'down',  'fastest CA <-> MH comeback loop cycle (s)'),
    ('ya_mh_to_ra_ya_ratio',    'down',  'CA <-> MH cycle divided by BA <-> CA cycle'),
)
_Q2_DUEL_REFS_CACHE = {}


def load_q2_reference(path=None):
    """Load Q2 duel reference bands from gallery/profiles/q2_duel_refs.json.

    Returns `(ref_table, ref_label)` where `ref_table` maps each metric key with
    at least `Q2_MIN_REF_MAPS` measured non-negative-control maps to
    `(lo, hi, direction, description)`. Sparse metrics with fewer than
    `Q2_MIN_REF_MAPS` maps are omitted so they report `n/a` (sparse) instead of
    grading against an under-sampled band. The JSON's `reference_bands` block is
    an informational summary verified by tests; runtime bands are always derived
    from `maps`.
    """
    ref_path = os.path.abspath(path or Q2_DUEL_REFS_PATH)
    st = os.stat(ref_path)
    cache_key = (ref_path, st.st_mtime_ns, st.st_size)
    cached = _Q2_DUEL_REFS_CACHE.get(cache_key)
    if cached is not None:
        return cached
    with open(ref_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    rows = [m for m in data.get('maps', []) if m.get('role') != 'negative_control']
    if not rows:
        raise ValueError(f'{ref_path}: no Q2 duel reference map entries')
    table = {}
    for metric, direction, desc in Q2_REFERENCE_METRIC_SPECS:
        vals = [r['metrics'][metric] for r in rows if r.get('metrics', {}).get(metric) is not None]
        if len(vals) >= Q2_MIN_REF_MAPS:
            table[metric] = (min(vals), max(vals), direction, desc)
    label = data.get('reference_label') or (
        f"Q2 duel reference band ({', '.join(r['map'] for r in rows)})"
    )
    out = (table, label)
    _Q2_DUEL_REFS_CACHE.clear()
    _Q2_DUEL_REFS_CACHE[cache_key] = out
    return out


# ------------------------------------------------------------------ numba kernels
_los_multi_exact = vprofile._los_multi_exact


@njit(cache=True)
def _los_mask_from_observers(roots0, nplane, nchild, lcont, pn, pd,
                             obs_pts, tgt_pts, max_range, eye_h, body_h):
    """Boolean mask over tgt_pts: True when ANY point in obs_pts sees tgt_pts[k]."""
    M = len(tgt_pts)
    K = len(obs_pts)
    out = np.zeros(M, np.bool_)
    r2 = max_range * max_range
    for m in range(M):
        tx, ty, tz = tgt_pts[m, 0], tgt_pts[m, 1], tgt_pts[m, 2]
        tbz = tz + body_h
        for k in range(K):
            ox, oy, oz = obs_pts[k, 0], obs_pts[k, 1], obs_pts[k, 2]
            dx = tx - ox
            dy = ty - oy
            dz = tz - oz
            if dx * dx + dy * dy + dz * dz <= r2:
                if _los_multi_exact(roots0, nplane, nchild, lcont, pn, pd,
                                    ox, oy, oz + eye_h, tx, ty, tbz):
                    out[m] = True
                    break
    return out


@njit(cache=True)
def _overlook_counts(roots0, nplane, nchild, lcont, pn, pd,
                     cand_pts, floor_pts, max_range, min_dz, eye_h, body_h):
    """Count sampled floor_pts >= min_dz below each candidate within max_range with LOS."""
    K = len(cand_pts)
    M = len(floor_pts)
    counts = np.zeros(K, np.int64)
    r2 = max_range * max_range
    for k in range(K):
        cx, cy, cz = cand_pts[k, 0], cand_pts[k, 1], cand_pts[k, 2]
        cez = cz + eye_h
        acc = 0
        for m in range(M):
            fz = floor_pts[m, 2]
            if cz - fz < min_dz:
                continue
            dx = floor_pts[m, 0] - cx
            dy = floor_pts[m, 1] - cy
            if dx * dx + dy * dy <= r2:
                if _los_multi_exact(roots0, nplane, nchild, lcont, pn, pd,
                                    cx, cy, cez,
                                    floor_pts[m, 0], floor_pts[m, 1], fz + body_h):
                    acc += 1
        counts[k] = acc
    return counts


@njit(cache=True)
def _observers_seeing_target(roots0, nplane, nchild, lcont, pn, pd,
                             obs_pts, tx, ty, tz, max_range, eye_h, body_h):
    """Boolean mask over obs_pts that have eye-to-body LOS to (tx, ty, tz) within max_range."""
    K = len(obs_pts)
    out = np.zeros(K, np.bool_)
    r2 = max_range * max_range
    tbz = tz + body_h
    for k in range(K):
        ox, oy, oz = obs_pts[k, 0], obs_pts[k, 1], obs_pts[k, 2]
        dx = tx - ox
        dy = ty - oy
        dz = tz - oz
        if dx * dx + dy * dy + dz * dz <= r2:
            if _los_multi_exact(roots0, nplane, nchild, lcont, pn, pd,
                                ox, oy, oz + eye_h, tx, ty, tbz):
                out[k] = True
    return out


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


@njit(cache=True)
def _los_mask_from_observers_q2(
    headnodes, model_origins, node_planes, node_children,
    leaf_firstbrush, leaf_numbrushes, leafbrushes,
    brush_firstside, brush_numsides, brush_contents,
    brushside_planes, brushside_texinfo, texinfo_flags,
    plane_normals, plane_dists, plane_types,
    obs_pts, tgt_pts, max_range, eye_h, body_h, contentmask,
):
    """Q2 BSP38 boolean mask over tgt_pts: True when ANY point in obs_pts sees tgt_pts[k]."""
    M = len(tgt_pts)
    K = len(obs_pts)
    out = np.zeros(M, np.bool_)
    r2 = max_range * max_range
    for m in range(M):
        tx, ty, tz = tgt_pts[m, 0], tgt_pts[m, 1], tgt_pts[m, 2]
        tbz = tz + body_h
        for k in range(K):
            ox, oy, oz = obs_pts[k, 0], obs_pts[k, 1], obs_pts[k, 2]
            dx = tx - ox
            dy = ty - oy
            dz = tz - oz
            if dx * dx + dy * dy + dz * dz <= r2:
                if _q2_los_clear(
                    headnodes, model_origins, node_planes, node_children,
                    leaf_firstbrush, leaf_numbrushes, leafbrushes,
                    brush_firstside, brush_numsides, brush_contents,
                    brushside_planes, brushside_texinfo, texinfo_flags,
                    plane_normals, plane_dists, plane_types,
                    ox, oy, oz + eye_h, tx, ty, tbz, contentmask,
                ):
                    out[m] = True
                    break
    return out


@njit(cache=True)
def _overlook_counts_q2(
    headnodes, model_origins, node_planes, node_children,
    leaf_firstbrush, leaf_numbrushes, leafbrushes,
    brush_firstside, brush_numsides, brush_contents,
    brushside_planes, brushside_texinfo, texinfo_flags,
    plane_normals, plane_dists, plane_types,
    cand_pts, floor_pts, max_range, min_dz, eye_h, body_h, contentmask,
):
    """Q2 BSP38 count of sampled floor_pts >= min_dz below each candidate within max_range with LOS."""
    K = len(cand_pts)
    M = len(floor_pts)
    counts = np.zeros(K, np.int64)
    r2 = max_range * max_range
    for k in range(K):
        cx, cy, cz = cand_pts[k, 0], cand_pts[k, 1], cand_pts[k, 2]
        cez = cz + eye_h
        acc = 0
        for m in range(M):
            fz = floor_pts[m, 2]
            if cz - fz < min_dz:
                continue
            dx = floor_pts[m, 0] - cx
            dy = floor_pts[m, 1] - cy
            if dx * dx + dy * dy <= r2:
                if _q2_los_clear(
                    headnodes, model_origins, node_planes, node_children,
                    leaf_firstbrush, leaf_numbrushes, leafbrushes,
                    brush_firstside, brush_numsides, brush_contents,
                    brushside_planes, brushside_texinfo, texinfo_flags,
                    plane_normals, plane_dists, plane_types,
                    cx, cy, cez, floor_pts[m, 0], floor_pts[m, 1], fz + body_h, contentmask,
                ):
                    acc += 1
        counts[k] = acc
    return counts


@njit(cache=True)
def _observers_seeing_target_q2(
    headnodes, model_origins, node_planes, node_children,
    leaf_firstbrush, leaf_numbrushes, leafbrushes,
    brush_firstside, brush_numsides, brush_contents,
    brushside_planes, brushside_texinfo, texinfo_flags,
    plane_normals, plane_dists, plane_types,
    obs_pts, tx, ty, tz, max_range, eye_h, body_h, contentmask,
):
    """Q2 BSP38 boolean mask over obs_pts with eye-to-body LOS to (tx, ty, tz) within max_range."""
    K = len(obs_pts)
    out = np.zeros(K, np.bool_)
    r2 = max_range * max_range
    tbz = tz + body_h
    for k in range(K):
        ox, oy, oz = obs_pts[k, 0], obs_pts[k, 1], obs_pts[k, 2]
        dx = tx - ox
        dy = ty - oy
        dz = tz - oz
        if dx * dx + dy * dy + dz * dz <= r2:
            if _q2_los_clear(
                headnodes, model_origins, node_planes, node_children,
                leaf_firstbrush, leaf_numbrushes, leafbrushes,
                brush_firstside, brush_numsides, brush_contents,
                brushside_planes, brushside_texinfo, texinfo_flags,
                plane_normals, plane_dists, plane_types,
                ox, oy, oz + eye_h, tx, ty, tbz, contentmask,
            ):
                out[k] = True
    return out


# ------------------------------------------------------------------ helpers
def _hull0_roots(bsp):
    """World hull-0 root plus any func_wall submodel hull-0 roots (None for Q2 BSP38)."""
    if getattr(bsp, 'is_q2', False):
        return None
    roots = [int(bsp.models[0]['h'][0])]
    for ent in bsp.ents:
        if ent.get('classname') == 'func_wall' and str(ent.get('model', '')).startswith('*'):
            mi = int(ent['model'][1:])
            if 0 <= mi < len(bsp.models):
                roots.append(int(bsp.models[mi]['h'][0]))
    return np.array(roots, np.int64)


def _los_pair(bsp, roots0, a_xyz, b_xyz, eye_a=EYE, body_b=BODY):
    if getattr(bsp, 'is_q2', False):
        tr = bsp.tracer
        col = tr.col
        return bool(_q2_los_clear(
            tr.headnodes, tr.model_origins, col.node_planes, col.node_children,
            col.leaf_firstbrush, col.leaf_numbrushes, col.leafbrushes,
            col.brush_firstside, col.brush_numsides, col.brush_contents,
            col.brushside_planes, col.brushside_texinfo, col.texinfo_flags,
            col.plane_normals, col.plane_dists, col.plane_types,
            float(a_xyz[0]), float(a_xyz[1]), float(a_xyz[2]) + eye_a,
            float(b_xyz[0]), float(b_xyz[1]), float(b_xyz[2]) + body_b,
            np.int32(trace.MASK_SOLID),
        ))
    return bool(_los_multi_exact(
        roots0, bsp.nplane, bsp.nchild, bsp.lcont, bsp.pn, bsp.pd,
        float(a_xyz[0]), float(a_xyz[1]), float(a_xyz[2]) + eye_a,
        float(b_xyz[0]), float(b_xyz[1]), float(b_xyz[2]) + body_b,
    ))


def _sound_band(dist_3d, sound_hear_dist=SOUND_HEAR_DIST, sound_edge_band=SOUND_EDGE_BAND):
    if dist_3d is None or not math.isfinite(dist_3d):
        return 'unknown'
    if dist_3d < sound_hear_dist - sound_edge_band:
        return f'within {sound_hear_dist:g}u'
    if dist_3d <= sound_hear_dist + sound_edge_band:
        return f'near {sound_hear_dist:g}u clip'
    return f'beyond {sound_hear_dist:g}u'


def _project_spawn(origin_xyz, points, reachable):
    """Project an info_player_deathmatch origin onto its standing floor node."""
    xy = origin_xyz[:2]
    z = float(origin_xyz[2])
    horiz = np.abs(points[:, :2] - xy)
    # Quake spawn origin sits at player center (+24 above feet); allow standard droptofloor slack.
    cands = np.nonzero(reachable & (horiz.max(axis=1) <= 32)
                       & (points[:, 2] <= z + 8) & (points[:, 2] >= z - 96))[0]
    if not len(cands):
        cands = np.nonzero(reachable & (horiz.max(axis=1) <= 64)
                           & (points[:, 2] <= z + 16) & (points[:, 2] >= z - 128))[0]
    if not len(cands):
        return None
    return int(min(cands, key=lambda idx: (
        float(np.linalg.norm(points[idx, :2] - xy)),
        abs(float(points[idx, 2]) - (z - 24.0)),
    )))


def _trace_phys_time(src, dst, dist_prev, adjacency, hp_pen=0.0, walk_speed=WALK_SPEED):
    """Reconstruct shortest path and physical time (stripping synthetic RJ HP penalty)."""
    dists, prev = dist_prev
    if dst not in dists:
        return None, None, 0
    path = [dst]
    while path[-1] != src:
        path.append(prev[path[-1]])
    path.reverse()
    rj_hops = 0
    if hp_pen > 0.0:
        for u, v in zip(path, path[1:]):
            opts = [(cost, kind) for nb, cost, kind in adjacency[u] if nb == v]
            if opts and min(opts)[1] == 'rj':
                rj_hops += 1
    phys_cost = max(0.0, float(dists[dst]) - rj_hops * hp_pen)
    return phys_cost / walk_speed, path, rj_hops


def _build_phys_time_map(src, dist_prev, adjacency, hp_pen=0.0, walk_speed=WALK_SPEED):
    """Map every node in a Dijkstra tree to physical time (s), stripping RJ HP penalties."""
    dists, prev = dist_prev
    if hp_pen <= 0.0:
        return {u: float(d) / walk_speed for u, d in dists.items()}
    rj_hops = {src: 0}
    for node in dists:
        if node in rj_hops:
            continue
        chain = []
        cur = node
        while cur not in rj_hops:
            chain.append(cur)
            cur = prev[cur]
        hops = rj_hops[cur]
        for nxt in reversed(chain):
            p = prev[nxt]
            opts = [(cost, kind) for nb, cost, kind in adjacency[p] if nb == nxt]
            if opts and min(opts)[1] == 'rj':
                hops += 1
            rj_hops[nxt] = hops
    return {u: max(0.0, float(d) - rj_hops[u] * hp_pen) / walk_speed for u, d in dists.items()}


def _sheltered_dijkstra(src, dst, adjacency, exposed_mask, hp_pen=0.0, walk_speed=WALK_SPEED):
    """Shortest path src -> dst avoiding any intermediate node with exposed_mask[n] == True."""
    dist = {src: 0.0}
    prev = {}
    pq = [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if u == dst:
            path = [dst]
            while path[-1] != src:
                path.append(prev[path[-1]])
            path.reverse()
            rj_hops = 0
            if hp_pen > 0.0:
                for a, b in zip(path, path[1:]):
                    opts = [(cost, kind) for nb, cost, kind in adjacency[a] if nb == b]
                    if opts and min(opts)[1] == 'rj':
                        rj_hops += 1
            phys_cost = max(0.0, d - rj_hops * hp_pen)
            return phys_cost / walk_speed, path, rj_hops
        if d > dist.get(u, float('inf')):
            continue
        for v, cost, _kind in adjacency[u]:
            if v != dst and v != src and exposed_mask[v]:
                continue
            nd = d + cost
            if nd < dist.get(v, float('inf')):
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))
    return None, None, 0


def _find_ra_dominant_overlook(ra_node, points, reach_mask, bsp, roots0, eye_h=EYE, body_h=BODY):
    """Find the dominant overlook vantage on RA/BA's connected local ledge.

    Restricts candidates to reachable floor within RA_LEDGE_RADIUS horizontally
    and +/- RA_LEDGE_DZ vertically that has direct eye-to-eye LOS to the top-armor
    stance itself (same room/ledge, not through walls), then picks the vantage
    overlooking the largest sampled floor area >= OVERLOOK_DZ below within LOS_RANGE.
    """
    ra_pt = points[ra_node]
    horiz = np.hypot(points[:, 0] - ra_pt[0], points[:, 1] - ra_pt[1])
    cand_mask = reach_mask & (horiz <= RA_LEDGE_RADIUS) & (np.abs(points[:, 2] - ra_pt[2]) <= RA_LEDGE_DZ)
    cand_all = np.nonzero(cand_mask)[0]
    # Subsample ledge at 32u stride for speed while always keeping ra_node itself
    cand_idx = [ra_node]
    for idx in cand_all:
        idx = int(idx)
        if idx == ra_node:
            continue
        if (int(round(points[idx, 0] - 8)) % 32 == 0) and (int(round(points[idx, 1] - 8)) % 32 == 0):
            if _los_pair(bsp, roots0, ra_pt, points[idx], eye_h, eye_h):
                cand_idx.append(idx)
    cand_arr = np.array(cand_idx, np.int64)
    cand_pts = points[cand_arr]

    reach_idx = np.nonzero(reach_mask)[0]
    stride = max(1, len(reach_idx) // 1500)
    floor_sample = points[reach_idx[::stride]]
    if getattr(bsp, 'is_q2', False):
        tr = bsp.tracer
        col = tr.col
        counts = _overlook_counts_q2(
            tr.headnodes, tr.model_origins, col.node_planes, col.node_children,
            col.leaf_firstbrush, col.leaf_numbrushes, col.leafbrushes,
            col.brush_firstside, col.brush_numsides, col.brush_contents,
            col.brushside_planes, col.brushside_texinfo, col.texinfo_flags,
            col.plane_normals, col.plane_dists, col.plane_types,
            cand_pts, floor_sample, LOS_RANGE, OVERLOOK_DZ, eye_h, body_h,
            np.int32(trace.MASK_SOLID),
        )
    else:
        counts = _overlook_counts(
            roots0, bsp.nplane, bsp.nchild, bsp.lcont, bsp.pn, bsp.pd,
            cand_pts, floor_sample, LOS_RANGE, OVERLOOK_DZ, eye_h, body_h,
        )
    best_k = int(np.argmax(counts))
    best_node = int(cand_arr[best_k])
    overlook_share = float(counts[best_k]) / max(1, len(floor_sample))
    return best_node, round(overlook_share, 4)


def _round_opt(val, ndigits=2):
    return round(float(val), ndigits) if val is not None and math.isfinite(val) else None


def _grade(value, lo, hi, direction):
    if value is None:
        return 'n/a'
    if lo <= value <= hi:
        return 'ok'
    if direction == 'up':
        return 'ok+' if value > hi else 'LOW'
    if direction == 'down':
        return 'ok+' if value < lo else 'HIGH'
    return 'LOW' if value < lo else 'HIGH'


# ------------------------------------------------------------------ core analysis
def prepare(path, *, rj=True, rj_max_z=None,
            rj_max_horiz=None,
            rj_time_cost=None,
            rj_health_cost=None,
            rj_health_weight=None):
    """Load BSP29/BSP2/Q2 BSP38 and build player-hull (+ optional RJ) navigation graph."""
    bspfile.require_version(str(path), allowed=_ALLOWED_BSP_FORMATS)
    return itemprofile.prepare(
        path, inventory_only=False, rj=rj,
        rj_max_z=rj_max_z, rj_max_horiz=rj_max_horiz,
        rj_time_cost=rj_time_cost, rj_health_cost=rj_health_cost,
        rj_health_weight=rj_health_weight,
    )


def analyze(prepared):
    """Run duel spawn vulnerability, recovery, and comeback-loop overlook analysis."""
    bsp = prepared['bsp']
    game = itemprofile._resolve_game(prepared)
    is_q2 = (game.name == 'q2') or bool(getattr(bsp, 'is_q2', False))
    dmodel = duel_model(games.Q2 if is_q2 else games.QW)
    walk_speed = dmodel['walk_speed']
    sound_hear_dist = dmodel['respawn_hear_dist']
    sound_edge_band = dmodel['sound_edge_band']
    eye_h = dmodel['eye']
    body_h = dmodel['body']
    top_armor = dmodel['top_armor']
    mid_armor = dmodel['mid_armor']
    low_armor = dmodel['low_armor']
    viable_weapons = dmodel['viable_weapons']
    strong_weapons = dmodel['strong_weapons']
    recovery_armor = dmodel['recovery_armor']
    health_kinds = dmodel['health_kinds']
    major_duel_kinds = dmodel['major_duel_kinds']

    pts = prepared['points']
    reach = prepared['reachable']
    rj_enabled = bool(prepared.get('rj') and 'adjacency_rj' in prepared['navigation'])
    reach_eff = prepared['reachable_rj'] if rj_enabled else reach
    nav = prepared['navigation']
    adj_walk = nav['adjacency']
    adj_eff = nav['adjacency_rj'] if rj_enabled else adj_walk
    dijk_walk = nav['shortest_paths']
    dijk_eff = nav['shortest_paths_rj'] if rj_enabled else dijk_walk
    hp_pen = (float(nav['rj_config']['health_cost']) * float(nav['rj_config']['health_weight'])
              if rj_enabled else 0.0)
    roots0 = _hull0_roots(bsp)
    q2_mask = np.int32(trace.MASK_SOLID) if is_q2 else None

    # 1. Spawns: count info_player_deathmatch separately from info_player_start
    dm_ents = [e for e in bsp.ents if e.get('classname') == 'info_player_deathmatch']
    start_ents = [e for e in bsp.ents if e.get('classname') == 'info_player_start']
    spawns_raw = []
    unresolved_spawns = []
    for idx, ent in enumerate(dm_ents):
        orig = vprofile.origin(ent)
        node = _project_spawn(orig, pts, reach)
        if node is None and rj_enabled:
            node = _project_spawn(orig, pts, reach_eff)
        if node is None:
            unresolved_spawns.append(dict(id=f'S{idx}', origin=[round(float(x), 1) for x in orig]))
        else:
            spawns_raw.append(dict(
                id=f'S{idx}',
                origin=[round(float(x), 1) for x in orig],
                angle=float(ent.get('angle', 0.0)),
                node=node,
                pos=[round(float(x), 1) for x in pts[node]],
            ))

    # 2. Items & stance projection (walk first, then RJ fallback when enabled)
    items, _excluded = itemprofile.inventory(bsp.ents, game=game)
    inodes_walk = {}
    inodes_eff = {}
    for it in items:
        _proj, node = itemprofile.project(it, prepared)
        if node is not None:
            inodes_walk[it['id']] = node
            inodes_eff[it['id']] = node
        elif rj_enabled:
            _rproj, rnode = itemprofile.project(it, prepared, reachable_mask=reach_eff)
            if rnode is not None:
                inodes_eff[it['id']] = rnode

    ra_items = [it for it in items if it['kind'] == top_armor and it['id'] in inodes_eff]
    mh_items = [it for it in items if it['kind'] == 'MH' and it['id'] in inodes_eff]
    ya_items = [it for it in items if it['kind'] == mid_armor and it['id'] in inodes_eff]
    ga_items = [it for it in items if it['kind'] == low_armor and it['id'] in inodes_eff]
    viable_items = [it for it in items if it['kind'] in viable_weapons and it['id'] in inodes_walk]
    strong_items = [it for it in items if it['kind'] in strong_weapons and it['id'] in inodes_walk]
    rec_armor_items = [it for it in items if it['kind'] in recovery_armor and it['id'] in inodes_walk]
    health_items = [it for it in items if it['kind'] in health_kinds and it['id'] in inodes_walk]

    ra_ids = [it['id'] for it in ra_items]
    mh_ids = [it['id'] for it in mh_items]
    ctrl_ids = ra_ids + mh_ids

    # 3. Top-armor (RA/BA) dominant overlook & full-graph visibility masks
    ra_overlook_info = []
    ra_stance_nodes = [inodes_eff[i] for i in ra_ids]
    ra_overlook_nodes = list(ra_stance_nodes)
    for ra_id in ra_ids:
        ra_node = inodes_eff[ra_id]
        dom_node, ov_share = _find_ra_dominant_overlook(
            ra_node, pts, reach_eff, bsp, roots0, eye_h=eye_h, body_h=body_h,
        )
        if dom_node not in ra_overlook_nodes:
            ra_overlook_nodes.append(dom_node)
        ra_overlook_info.append(dict(
            ra_id=ra_id,
            ra_pos=[round(float(x), 1) for x in pts[ra_node]],
            dom_overlook_pos=[round(float(x), 1) for x in pts[dom_node]],
            dom_overlook_floor_share=ov_share,
            dom_overlook_node=dom_node,
        ))

    N = len(pts)
    if ra_stance_nodes:
        if is_q2:
            tr = bsp.tracer
            col = tr.col
            ra_stance_vis = _los_mask_from_observers_q2(
                tr.headnodes, tr.model_origins, col.node_planes, col.node_children,
                col.leaf_firstbrush, col.leaf_numbrushes, col.leafbrushes,
                col.brush_firstside, col.brush_numsides, col.brush_contents,
                col.brushside_planes, col.brushside_texinfo, col.texinfo_flags,
                col.plane_normals, col.plane_dists, col.plane_types,
                pts[np.array(ra_stance_nodes, np.int64)], pts, LOS_RANGE, eye_h, body_h, q2_mask,
            )
            ra_overlook_vis = _los_mask_from_observers_q2(
                tr.headnodes, tr.model_origins, col.node_planes, col.node_children,
                col.leaf_firstbrush, col.leaf_numbrushes, col.leafbrushes,
                col.brush_firstside, col.brush_numsides, col.brush_contents,
                col.brushside_planes, col.brushside_texinfo, col.texinfo_flags,
                col.plane_normals, col.plane_dists, col.plane_types,
                pts[np.array(ra_overlook_nodes, np.int64)], pts, LOS_RANGE, eye_h, body_h, q2_mask,
            )
        else:
            ra_stance_vis = _los_mask_from_observers(
                roots0, bsp.nplane, bsp.nchild, bsp.lcont, bsp.pn, bsp.pd,
                pts[np.array(ra_stance_nodes, np.int64)], pts, LOS_RANGE, eye_h, body_h,
            )
            ra_overlook_vis = _los_mask_from_observers(
                roots0, bsp.nplane, bsp.nchild, bsp.lcont, bsp.pn, bsp.pd,
                pts[np.array(ra_overlook_nodes, np.int64)], pts, LOS_RANGE, eye_h, body_h,
            )
    else:
        ra_stance_vis = np.zeros(N, np.bool_)
        ra_overlook_vis = np.zeros(N, np.bool_)

    # 4. Precompute shortest paths from control items, mid-armor/MH, and recovery items
    dijk_from_eff = {}
    dijk_from_walk = {}
    ctrl_phys_time = {}
    need_eff = set(ctrl_ids) | {it['id'] for it in ya_items} | {it['id'] for it in mh_items}
    for iid in need_eff:
        if iid in inodes_eff:
            dijk_from_eff[iid] = dijk_eff(inodes_eff[iid])
            if iid in ctrl_ids:
                ctrl_phys_time[iid] = _build_phys_time_map(
                    inodes_eff[iid], dijk_from_eff[iid], adj_eff, hp_pen, walk_speed=walk_speed,
                )
        if iid in inodes_walk:
            dijk_from_walk[iid] = dijk_walk(inodes_walk[iid])

    # Walk shortest paths from viable weapons & recovery armor (for weapon+armor combo)
    rec_walk_dijk = {}
    for it in viable_items + rec_armor_items:
        if it['id'] not in rec_walk_dijk:
            rec_walk_dijk[it['id']] = dijk_walk(inodes_walk[it['id']])

    # 5. Spawn-to-spawn spacing, mutual LOS, sound exposure, and walk time
    spawn_dijk_walk = {sp['id']: dijk_walk(sp['node']) for sp in spawns_raw}
    mut_los_pairs = 0
    sp_d3_list = []
    sp_walk_list = []
    sp_hear_pairs = 0
    sp_ordered_pairs = 0
    for a_i in range(len(spawns_raw)):
        na = spawns_raw[a_i]['node']
        for b_i in range(a_i + 1, len(spawns_raw)):
            nb = spawns_raw[b_i]['node']
            d3 = float(np.linalg.norm(pts[na] - pts[nb]))
            sp_d3_list.append(d3)
            if _los_pair(bsp, roots0, pts[na], pts[nb], eye_h, eye_h):
                mut_los_pairs += 1
        for b_i in range(len(spawns_raw)):
            if a_i == b_i:
                continue
            nb = spawns_raw[b_i]['node']
            sp_ordered_pairs += 1
            if float(np.linalg.norm(pts[na] - pts[nb])) <= sound_hear_dist:
                sp_hear_pairs += 1
            dmap = spawn_dijk_walk[spawns_raw[a_i]['id']][0]
            if nb in dmap:
                sp_walk_list.append(float(dmap[nb]) / walk_speed)

    # 6. Per-spawn vulnerability and out-of-control recovery
    reach_idx = np.nonzero(reach)[0]
    obs_sub_mask = (((np.round(pts[reach_idx, 0] - 8).astype(np.int64)) % 32 == 0)
                    & ((np.round(pts[reach_idx, 1] - 8).astype(np.int64)) % 32 == 0))
    obs_idx = reach_idx[obs_sub_mask]
    if len(obs_idx) == 0:
        obs_idx = reach_idx
    obs_pts = pts[obs_idx]

    spawn_reports = []
    for sp in spawns_raw:
        sn = sp['node']
        spt = pts[sn]

        # Sound & 3D distance to top armor (RA/BA) and MH
        d_ra = min((float(np.linalg.norm(spt - pts[inodes_eff[i]])) for i in ra_ids), default=None)
        d_mh = min((float(np.linalg.norm(spt - pts[inodes_eff[i]])) for i in mh_ids), default=None)
        d_ctrl_vals = [d for d in (d_ra, d_mh) if d is not None]
        d_ctrl = min(d_ctrl_vals) if d_ctrl_vals else None

        audible_ra = (d_ra is not None and d_ra <= sound_hear_dist)
        audible_mh = (d_mh is not None and d_mh <= sound_hear_dist)
        audible_either = (audible_ra or audible_mh)

        # Direct LOS from top-armor stance, top-armor dominant overlook, and MH stance
        los_ra = any(_los_pair(bsp, roots0, pts[inodes_eff[i]], spt, eye_h, body_h) for i in ra_ids)
        los_ra_ov = bool(ra_overlook_vis[sn])
        los_mh = any(_los_pair(bsp, roots0, pts[inodes_eff[i]], spt, eye_h, body_h) for i in mh_ids)

        # Interception time from top armor and MH (effective physical time + walk-only)
        def _best_intercept(id_list):
            best_eff, best_walk = None, None
            for cid in id_list:
                if cid in dijk_from_eff:
                    t_e, _p, _h = _trace_phys_time(
                        inodes_eff[cid], sn, dijk_from_eff[cid], adj_eff, hp_pen, walk_speed=walk_speed,
                    )
                    if t_e is not None and (best_eff is None or t_e < best_eff):
                        best_eff = t_e
                if cid in dijk_from_walk and sn in dijk_from_walk[cid][0]:
                    t_w = float(dijk_from_walk[cid][0][sn]) / walk_speed
                    if best_walk is None or t_w < best_walk:
                        best_walk = t_w
            return best_eff, best_walk

        int_ra_s, int_ra_walk_s = _best_intercept(ra_ids)
        int_mh_s, int_mh_walk_s = _best_intercept(mh_ids)
        int_vals = [t for t in (int_ra_s, int_mh_s) if t is not None]
        int_min_s = min(int_vals) if int_vals else None

        # Time-to-LOS from control spots (minimum travel time to any observer seeing spawn within LOS_RANGE)
        t_los_s = None
        if ctrl_ids and len(obs_idx):
            if is_q2:
                tr = bsp.tracer
                col = tr.col
                see_mask = _observers_seeing_target_q2(
                    tr.headnodes, tr.model_origins, col.node_planes, col.node_children,
                    col.leaf_firstbrush, col.leaf_numbrushes, col.leafbrushes,
                    col.brush_firstside, col.brush_numsides, col.brush_contents,
                    col.brushside_planes, col.brushside_texinfo, col.texinfo_flags,
                    col.plane_normals, col.plane_dists, col.plane_types,
                    obs_pts, float(spt[0]), float(spt[1]), float(spt[2]),
                    LOS_RANGE, eye_h, body_h, q2_mask,
                )
            else:
                see_mask = _observers_seeing_target(
                    roots0, bsp.nplane, bsp.nchild, bsp.lcont, bsp.pn, bsp.pd,
                    obs_pts, float(spt[0]), float(spt[1]), float(spt[2]), LOS_RANGE, eye_h, body_h,
                )
            seeing_nodes = obs_idx[see_mask]
            best_t = float('inf')
            for cid in ctrl_ids:
                if cid not in ctrl_phys_time:
                    continue
                tmap = ctrl_phys_time[cid]
                # Direct LOS from control stance itself -> 0.0s
                if (_los_pair(bsp, roots0, pts[inodes_eff[cid]], spt, eye_h, body_h)
                        and float(np.linalg.norm(pts[inodes_eff[cid]] - spt)) <= LOS_RANGE):
                    best_t = 0.0
                    break
                for onode in seeing_nodes:
                    onode = int(onode)
                    if onode in tmap:
                        t_est = tmap[onode]
                        if t_est < best_t:
                            best_t = t_est
            if math.isfinite(best_t):
                t_los_s = best_t

        # Recovery from spawn (walk-only: freshly spawned player has no RL to rocket-jump!)
        sd_dp = spawn_dijk_walk[sp['id']]
        sd_dist = sd_dp[0]

        def _nearest_recovery(cand_items):
            best = None
            for it in cand_items:
                n_it = inodes_walk[it['id']]
                if n_it in sd_dist:
                    t_s = float(sd_dist[n_it]) / walk_speed
                    if best is None or t_s < best[0]:
                        best = (t_s, it['id'], n_it)
            if best is None:
                return dict(id=None, walk_s=None, race_margin_s=None, exposed_to_ra_overlook=None)
            t_s, iid, n_it = best
            # Controller arrival time at this recovery item
            ctrl_arr = []
            for cid in ctrl_ids:
                if cid in dijk_from_eff:
                    tc, _p, _h = _trace_phys_time(
                        inodes_eff[cid], n_it, dijk_from_eff[cid], adj_eff, hp_pen, walk_speed=walk_speed,
                    )
                    if tc is not None:
                        ctrl_arr.append(tc)
            margin = (min(ctrl_arr) - t_s) if ctrl_arr else None
            _t, path_nodes, _h = _trace_phys_time(sn, n_it, sd_dp, adj_walk, 0.0, walk_speed=walk_speed)
            exp_share = (float(sum(1 for x in path_nodes if ra_overlook_vis[x])) / len(path_nodes)
                         if path_nodes else None)
            return dict(
                id=iid,
                walk_s=_round_opt(t_s),
                race_margin_s=_round_opt(margin),
                exposed_to_ra_overlook=_round_opt(exp_share, 3),
            )

        rec_viable = _nearest_recovery(viable_items)
        rec_strong = _nearest_recovery(strong_items)
        rec_armor = _nearest_recovery(rec_armor_items)
        rec_health = _nearest_recovery(health_items)

        # Combined viable weapon + recovery armor time (in either order)
        combo_best = None
        for w_it in viable_items:
            nw = inodes_walk[w_it['id']]
            if nw not in sd_dist:
                continue
            t_sw = float(sd_dist[nw]) / walk_speed
            wd = rec_walk_dijk[w_it['id']][0]
            for a_it in rec_armor_items:
                na = inodes_walk[a_it['id']]
                if na in wd:
                    tot = t_sw + float(wd[na]) / walk_speed
                    if combo_best is None or tot < combo_best:
                        combo_best = tot
        for a_it in rec_armor_items:
            na = inodes_walk[a_it['id']]
            if na not in sd_dist:
                continue
            t_sa = float(sd_dist[na]) / walk_speed
            ad = rec_walk_dijk[a_it['id']][0]
            for w_it in viable_items:
                nw = inodes_walk[w_it['id']]
                if nw in ad:
                    tot = t_sa + float(ad[nw]) / walk_speed
                    if combo_best is None or tot < combo_best:
                        combo_best = tot

        hot_spawn = bool((int_min_s is not None and int_min_s < HOT_INTERCEPT_S) or los_ra or los_mh)
        trapped_recovery = bool(
            (rec_armor['walk_s'] is not None and rec_armor['walk_s'] > TRAPPED_ARMOR_S)
            or (rec_viable['walk_s'] is not None and rec_viable['walk_s'] > TRAPPED_WEAPON_S)
            or (bool(rec_armor_items) and rec_armor['walk_s'] is None)
            or (bool(viable_items) and rec_viable['walk_s'] is None)
            or (rec_viable['race_margin_s'] is not None and rec_viable['race_margin_s'] < 0.0
                and int_min_s is not None and int_min_s < TRAPPED_RACE_INTERCEPT_S)
        )

        spawn_reports.append(dict(
            id=sp['id'],
            origin=sp['origin'],
            pos=sp['pos'],
            angle=sp['angle'],
            dist_ra_3d=_round_opt(d_ra, 1),
            dist_mh_3d=_round_opt(d_mh, 1),
            min_ctrl_dist_3d=_round_opt(d_ctrl, 1),
            sound_band_ra=_sound_band(d_ra, sound_hear_dist, sound_edge_band),
            sound_band_mh=_sound_band(d_mh, sound_hear_dist, sound_edge_band),
            audible_from_ra=audible_ra,
            audible_from_mh=audible_mh,
            audible_from_either=audible_either,
            direct_los_from_ra=los_ra,
            direct_los_from_ra_overlook=los_ra_ov,
            direct_los_from_mh=los_mh,
            intercept_ra_s=_round_opt(int_ra_s),
            intercept_ra_walk_s=_round_opt(int_ra_walk_s),
            intercept_mh_s=_round_opt(int_mh_s),
            intercept_mh_walk_s=_round_opt(int_mh_walk_s),
            intercept_min_s=_round_opt(int_min_s),
            time_to_los_s=_round_opt(t_los_s),
            recovery_viable_weapon=rec_viable,
            recovery_strong_weapon=rec_strong,
            recovery_armor=rec_armor,
            recovery_health=rec_health,
            weapon_plus_armor_s=_round_opt(combo_best),
            hot_spawn=hot_spawn,
            trapped_recovery=trapped_recovery,
        ))

    # 7. Trailing-player YA/CA + MH comeback loop vs RA/BA holder's dominant overlook
    ya_mh_loops = []
    for ya in ya_items:
        yn = inodes_eff[ya['id']]
        for mh in mh_items:
            mn = inodes_eff[mh['id']]
            t_ym, p_ym, h_ym = _trace_phys_time(
                yn, mn, dijk_from_eff[ya['id']], adj_eff, hp_pen, walk_speed=walk_speed,
            )
            t_my, p_my, h_my = _trace_phys_time(
                mn, yn, dijk_from_eff[mh['id']], adj_eff, hp_pen, walk_speed=walk_speed,
            )
            raw_cyc = (t_ym + t_my) if (t_ym is not None and t_my is not None) else None

            # Walk-only mid-armor <-> MH cycle when both endpoints are walk-connected
            w_ym = (float(dijk_from_walk[ya['id']][0][inodes_walk[mh['id']]]) / walk_speed
                    if (ya['id'] in dijk_from_walk and mh['id'] in inodes_walk
                        and inodes_walk[mh['id']] in dijk_from_walk[ya['id']][0]) else None)
            w_my = (float(dijk_from_walk[mh['id']][0][inodes_walk[ya['id']]]) / walk_speed
                    if (mh['id'] in dijk_from_walk and ya['id'] in inodes_walk
                        and inodes_walk[ya['id']] in dijk_from_walk[mh['id']][0]) else None)
            walk_cyc = (w_ym + w_my) if (w_ym is not None and w_my is not None) else None

            def _exp_frac(path_nodes, mask):
                if not path_nodes:
                    return None
                return float(sum(1 for n in path_nodes if mask[n])) / len(path_nodes)

            exp_ym_st = _exp_frac(p_ym, ra_stance_vis)
            exp_my_st = _exp_frac(p_my, ra_stance_vis)
            exp_ym_ov = _exp_frac(p_ym, ra_overlook_vis)
            exp_my_ov = _exp_frac(p_my, ra_overlook_vis)

            # Sheltered routes avoiding top-armor stance and dominant overlook
            sh_ym_st, p_sh_ym_st, _ = _sheltered_dijkstra(
                yn, mn, adj_eff, ra_stance_vis, hp_pen, walk_speed=walk_speed,
            )
            sh_my_st, p_sh_my_st, _ = _sheltered_dijkstra(
                mn, yn, adj_eff, ra_stance_vis, hp_pen, walk_speed=walk_speed,
            )
            sh_cyc_st = (sh_ym_st + sh_my_st) if (sh_ym_st is not None and sh_my_st is not None) else None

            sh_ym_ov, p_sh_ym_ov, _ = _sheltered_dijkstra(
                yn, mn, adj_eff, ra_overlook_vis, hp_pen, walk_speed=walk_speed,
            )
            sh_my_ov, p_sh_my_ov, _ = _sheltered_dijkstra(
                mn, yn, adj_eff, ra_overlook_vis, hp_pen, walk_speed=walk_speed,
            )
            sh_cyc_ov = (sh_ym_ov + sh_my_ov) if (sh_ym_ov is not None and sh_my_ov is not None) else None

            ya_seen_st = bool(ra_stance_vis[yn])
            mh_seen_st = bool(ra_stance_vis[mn])
            ya_seen_ov = bool(ra_overlook_vis[yn])
            mh_seen_ov = bool(ra_overlook_vis[mn])

            # Compare against RA/BA <-> YA/CA cycle (fastest top armor)
            ra_ya_best = None
            for ra_id in ra_ids:
                rn = inodes_eff[ra_id]
                t_ry, _, _ = _trace_phys_time(
                    rn, yn, dijk_from_eff[ra_id], adj_eff, hp_pen, walk_speed=walk_speed,
                )
                t_yr, _, _ = _trace_phys_time(
                    yn, rn, dijk_from_eff[ya['id']], adj_eff, hp_pen, walk_speed=walk_speed,
                )
                if t_ry is not None and t_yr is not None:
                    tot = t_ry + t_yr
                    if ra_ya_best is None or tot < ra_ya_best:
                        ra_ya_best = tot

            ratio_raw = (raw_cyc / ra_ya_best) if (raw_cyc is not None and ra_ya_best) else None
            ratio_sh_ov = (sh_cyc_ov / ra_ya_best) if (sh_cyc_ov is not None and ra_ya_best) else None

            ya_mh_loops.append(dict(
                ya_id=ya['id'],
                mh_id=mh['id'],
                ya_to_mh_s=_round_opt(t_ym),
                mh_to_ya_s=_round_opt(t_my),
                shortest_cycle_s=_round_opt(raw_cyc),
                walk_cycle_s=_round_opt(walk_cyc),
                rj_hops=int(h_ym + h_my),
                ya_seen_by_ra_stance=ya_seen_st,
                mh_seen_by_ra_stance=mh_seen_st,
                ya_seen_by_ra_overlook=ya_seen_ov,
                mh_seen_by_ra_overlook=mh_seen_ov,
                shortest_exposure_ra_stance=dict(ya_to_mh=_round_opt(exp_ym_st, 3), mh_to_ya=_round_opt(exp_my_st, 3)),
                shortest_exposure_ra_overlook=dict(ya_to_mh=_round_opt(exp_ym_ov, 3), mh_to_ya=_round_opt(exp_my_ov, 3)),
                sheltered_cycle_ra_stance_s=_round_opt(sh_cyc_st),
                sheltered_cycle_ra_overlook_s=_round_opt(sh_cyc_ov),
                sheltered_without_ra_overlook=bool(sh_cyc_ov is not None and not ya_seen_ov and not mh_seen_ov),
                ra_ya_cycle_s=_round_opt(ra_ya_best),
                ya_mh_to_ra_ya_ratio=_round_opt(ratio_raw, 2),
                sheltered_to_ra_ya_ratio=_round_opt(ratio_sh_ov, 2),
                _sheltered_paths=(p_sh_ym_ov, p_sh_my_ov) if sh_cyc_ov is not None else (p_ym, p_my),
            ))

    # 7b. Dual-purpose Quad placement check (off-loop RJ perch vs. major duel items)
    quad_items = [it for it in items if it['kind'] == 'QUAD']
    major_duel_items = [it for it in items if it['kind'] in major_duel_kinds]
    quad_placement = []
    for q in quad_items:
        qid = q['id']
        q_pos = pts[inodes_eff[qid]] if qid in inodes_eff else np.asarray(q['origin'], dtype=float)
        eye_los = {}
        dists_3d = {}
        for maj in major_duel_items:
            mid = maj['id']
            m_pos = pts[inodes_eff[mid]] if mid in inodes_eff else np.asarray(maj['origin'], dtype=float)
            dists_3d[mid] = round(float(np.linalg.norm(q_pos - m_pos)), 1)
            eye_los[mid] = _los_pair(bsp, roots0, q_pos, m_pos, eye_h, eye_h)
        quad_placement.append(dict(
            id=qid,
            pos=[round(float(x), 1) for x in q_pos],
            resolved_walk=(qid in inodes_walk),
            resolved_rj=(qid in inodes_eff),
            rj_only=bool(qid not in inodes_walk and qid in inodes_eff),
            any_eye_los_to_major=any(eye_los.values()),
            eye_los_to_major=eye_los,
            dist_to_major_3d=dists_3d,
            min_dist_to_major_u=min(dists_3d.values()) if dists_3d else None,
            max_dist_to_major_u=max(dists_3d.values()) if dists_3d else None,
        ))

    # 8. Aggregate summary metrics
    n_sp = len(spawn_reports)
    int_mins = [s['intercept_min_s'] for s in spawn_reports if s['intercept_min_s'] is not None]
    t_los_vals = [s['time_to_los_s'] for s in spawn_reports if s['time_to_los_s'] is not None]
    rec_w = [s['recovery_viable_weapon']['walk_s'] for s in spawn_reports if s['recovery_viable_weapon']['walk_s'] is not None]
    rec_sw = [s['recovery_strong_weapon']['walk_s'] for s in spawn_reports if s['recovery_strong_weapon']['walk_s'] is not None]
    rec_a = [s['recovery_armor']['walk_s'] for s in spawn_reports if s['recovery_armor']['walk_s'] is not None]
    rec_h = [s['recovery_health']['walk_s'] for s in spawn_reports if s['recovery_health']['walk_s'] is not None]
    rec_combo = [s['weapon_plus_armor_s'] for s in spawn_reports if s['weapon_plus_armor_s'] is not None]
    raced_spawns = sum(1 for s in spawn_reports
                       if s['recovery_viable_weapon']['race_margin_s'] is not None)
    safe_w_races = sum(1 for s in spawn_reports
                       if s['recovery_viable_weapon']['race_margin_s'] is not None
                       and s['recovery_viable_weapon']['race_margin_s'] > 0.0)
    hear_ra = sum(1 for s in spawn_reports if s['audible_from_ra'])
    hear_mh = sum(1 for s in spawn_reports if s['audible_from_mh'])
    hear_either = sum(1 for s in spawn_reports if s['audible_from_either'])
    direct_los_ctrl = sum(1 for s in spawn_reports if s['direct_los_from_ra'] or s['direct_los_from_mh'])
    direct_los_ra_ov = sum(1 for s in spawn_reports if s['direct_los_from_ra_overlook'])
    hot_count = sum(1 for s in spawn_reports if s['hot_spawn'])
    trapped_count = sum(1 for s in spawn_reports if s['trapped_recovery'])

    fastest_loop = None
    best_sheltered_ov_loop = None
    best_sheltered_st_loop = None
    draw_loop = None
    if ya_mh_loops:
        valid_loops = [lp for lp in ya_mh_loops if lp['shortest_cycle_s'] is not None]
        if valid_loops:
            fastest_loop = min(valid_loops, key=lambda lp: (
                lp['shortest_cycle_s'],
                not lp['sheltered_without_ra_overlook'],
            ))
            sheltered_ov = [lp for lp in valid_loops if lp['sheltered_cycle_ra_overlook_s'] is not None]
            if sheltered_ov:
                best_sheltered_ov_loop = min(sheltered_ov, key=lambda lp: (
                    not lp['sheltered_without_ra_overlook'],
                    lp['sheltered_cycle_ra_overlook_s'],
                ))
            sheltered_st = [lp for lp in valid_loops if lp['sheltered_cycle_ra_stance_s'] is not None]
            if sheltered_st:
                best_sheltered_st_loop = min(sheltered_st, key=lambda lp: lp['sheltered_cycle_ra_stance_s'])
            draw_loop = (
                best_sheltered_ov_loop
                if (best_sheltered_ov_loop and best_sheltered_ov_loop['sheltered_without_ra_overlook'])
                else fastest_loop
            )

    metrics = dict(
        dm_spawns=len(dm_ents),
        resolved_dm_spawns=n_sp,
        info_player_start_count=len(start_ents),
        spawn_mutual_los_pairs=mut_los_pairs,
        spawn_min_3d_u=_round_opt(min(sp_d3_list), 1) if sp_d3_list else None,
        spawn_median_3d_u=_round_opt(float(np.median(sp_d3_list)), 1) if sp_d3_list else None,
        spawn_to_spawn_hear_share=_round_opt(sp_hear_pairs / sp_ordered_pairs, 3) if sp_ordered_pairs else None,
        spawn_to_spawn_walk_median_s=_round_opt(float(np.median(sp_walk_list))) if sp_walk_list else None,
        audible_from_ra_count=hear_ra,
        audible_from_mh_count=hear_mh,
        audible_from_either_count=hear_either,
        audible_from_either_share=_round_opt(hear_either / n_sp, 3) if n_sp else None,
        direct_los_from_ctrl_count=direct_los_ctrl,
        direct_los_from_ra_overlook_count=direct_los_ra_ov,
        hot_spawns_count=hot_count,
        trapped_recovery_count=trapped_count,
        intercept_min_s=_round_opt(min(int_mins)) if int_mins else None,
        intercept_min_median_s=_round_opt(float(np.median(int_mins))) if int_mins else None,
        intercept_min_max_s=_round_opt(max(int_mins)) if int_mins else None,
        time_to_los_min_s=_round_opt(min(t_los_vals)) if t_los_vals else None,
        time_to_los_median_s=_round_opt(float(np.median(t_los_vals))) if t_los_vals else None,
        time_to_los_max_s=_round_opt(max(t_los_vals)) if t_los_vals else None,
        recovery_weapon_median_s=_round_opt(float(np.median(rec_w))) if rec_w else None,
        recovery_weapon_max_s=_round_opt(max(rec_w)) if rec_w else None,
        recovery_strong_weapon_median_s=_round_opt(float(np.median(rec_sw))) if rec_sw else None,
        recovery_strong_weapon_max_s=_round_opt(max(rec_sw)) if rec_sw else None,
        recovery_armor_median_s=_round_opt(float(np.median(rec_a))) if rec_a else None,
        recovery_armor_max_s=_round_opt(max(rec_a)) if rec_a else None,
        recovery_health_median_s=_round_opt(float(np.median(rec_h))) if rec_h else None,
        recovery_health_max_s=_round_opt(max(rec_h)) if rec_h else None,
        weapon_plus_armor_median_s=_round_opt(float(np.median(rec_combo))) if rec_combo else None,
        weapon_plus_armor_max_s=_round_opt(max(rec_combo)) if rec_combo else None,
        safe_weapon_race_count=safe_w_races,
        safe_weapon_race_share=_round_opt(safe_w_races / n_sp, 3) if (n_sp and raced_spawns) else None,
        ya_mh_best_cycle_s=fastest_loop['shortest_cycle_s'] if fastest_loop else None,
        ya_mh_sheltered_overlook_cycle_s=(
            best_sheltered_ov_loop['sheltered_cycle_ra_overlook_s'] if best_sheltered_ov_loop else None
        ),
        ya_mh_sheltered_stance_cycle_s=(
            best_sheltered_st_loop['sheltered_cycle_ra_stance_s'] if best_sheltered_st_loop else None
        ),
        ya_mh_sheltered_available=bool(
            best_sheltered_ov_loop and best_sheltered_ov_loop['sheltered_without_ra_overlook']
        ),
        ya_mh_to_ra_ya_ratio=fastest_loop['ya_mh_to_ra_ya_ratio'] if fastest_loop else None,
        ra_ya_best_cycle_s=fastest_loop['ra_ya_cycle_s'] if fastest_loop else None,
    )

    ref_table = REFERENCE
    ref_label = 'five-classic reference band (aerowalk, ztndm3, dapak12, naked3, naked4)'
    ref_unavailable = None
    if is_q2:
        try:
            ref_table, ref_label = load_q2_reference()
        except FileNotFoundError:
            ref_table = {}
            ref_label = None
            ref_unavailable = Q2_DUEL_REFS_PATH

    if is_q2:
        grades = {}
        for k, _dir, _desc in Q2_REFERENCE_METRIC_SPECS:
            spec = ref_table.get(k)
            grades[k] = _grade(metrics.get(k), spec[0], spec[1], spec[2]) if spec is not None else 'n/a'
    elif ref_table:
        grades = {
            k: _grade(metrics.get(k), lo, hi, direction)
            for k, (lo, hi, direction, _desc) in ref_table.items()
        }
    else:
        grades = {k: 'n/a' for k, _dir, _desc in Q2_REFERENCE_METRIC_SPECS}

    # Strip internal path node lists from JSON-safe copy while keeping them for draw()
    clean_loops = []
    draw_paths = []
    for lp in ya_mh_loops:
        paths = lp.pop('_sheltered_paths', None)
        if lp is draw_loop and paths:
            draw_paths = paths
        clean_loops.append(lp)

    report = dict(
        map=prepared['path'].stem,
        game=dmodel['game'],
        bsp_sha256=prepared['sha256'],
        rj_enabled=rj_enabled,
        walk_speed=walk_speed,
        sound_hear_dist=sound_hear_dist,
        floor_area_k=prepared['profile']['floor_area_k'],
        travel_median=prepared['profile']['travel_median'],
        inventory_counts=itemprofile.supply(items, game=game)['counts'],
        metrics=metrics,
        grades=grades,
        ra_overlooks=[{k: v for k, v in r.items() if k != 'dom_overlook_node'} for r in ra_overlook_info],
        spawns=spawn_reports,
        unresolved_spawns=unresolved_spawns,
        ya_mh_loops=clean_loops,
        quad_placement=quad_placement,
        _ref_table=ref_table,
        _ref_label=ref_label,
        _ref_unavailable=ref_unavailable,
        _draw_meta=dict(
            ra_pos=[pts[inodes_eff[i]].tolist() for i in ra_ids],
            mh_pos=[pts[inodes_eff[i]].tolist() for i in mh_ids],
            ya_pos=[pts[inodes_eff[i]].tolist() for i in [y['id'] for y in ya_items]],
            ga_pos=[pts[inodes_eff[i]].tolist() for i in [g['id'] for g in ga_items]],
            ra_overlook_pos=[r['dom_overlook_pos'] for r in ra_overlook_info],
            ya_mh_paths=[[pts[n].tolist() for n in p] for p in draw_paths if p],
        ),
    )
    return report


def duel_profile(path, *, rj=True, **rj_kwargs):
    """Convenience entry point: prepare + analyze a single BSP29/BSP38 path."""
    prepared = prepare(path, rj=rj, **rj_kwargs)
    return analyze(prepared), prepared


# ------------------------------------------------------------------ reporting
def print_report(report):
    m = report['metrics']
    g = report['grades']
    is_q2 = (report.get('game') == 'q2')
    dmodel = duel_model(games.Q2 if is_q2 else games.QW)
    top_a = dmodel['top_armor']
    mid_a = dmodel['mid_armor']
    low_a = dmodel['low_armor']
    hear_u = int(round(float(report.get('sound_hear_dist', dmodel['respawn_hear_dist']))))
    attn_lbl = dmodel['respawn_sound_attn']
    gate_lbl = dmodel['respawn_sound_gate']

    if is_q2:
        print('game: q2')
    print(f"duel profile of {report['map']} (floor {report['floor_area_k']}k sq u, travel_median {report['travel_median']}, "
          f"rj={'on' if report['rj_enabled'] else 'off'}):")
    print(f"  spawns: {m['dm_spawns']} info_player_deathmatch ({m['resolved_dm_spawns']} resolved, "
          f"{m['info_player_start_count']} info_player_start), "
          f"mutual LOS {m['spawn_mutual_los_pairs']}, "
          f"3D spacing min {m['spawn_min_3d_u']}u / med {m['spawn_median_3d_u']}u, "
          f"inter-spawn <={hear_u}u {round(100 * (m['spawn_to_spawn_hear_share'] or 0))}% (med walk {m['spawn_to_spawn_walk_median_s']}s)")

    ref_table = report.get('_ref_table')
    ref_label = report.get('_ref_label')
    ref_unavailable = report.get('_ref_unavailable')
    if ref_table is None and ref_unavailable is None:
        if is_q2:
            try:
                ref_table, ref_label = load_q2_reference()
            except FileNotFoundError:
                ref_table = {}
                ref_unavailable = Q2_DUEL_REFS_PATH
        else:
            ref_table = REFERENCE
            ref_label = 'five-classic reference band (aerowalk, ztndm3, dapak12, naked3, naked4)'

    if ref_table:
        print(f"  duel metrics vs. {ref_label}:")
        if is_q2:
            for key, _dir, desc in Q2_REFERENCE_METRIC_SPECS:
                val = m.get(key)
                val_str = f"{val:g}" if isinstance(val, (int, float)) else str(val)
                spec = ref_table.get(key)
                if spec is not None:
                    lo, hi, _sdir, sdesc = spec
                    gr = g.get(key, 'n/a')
                    print(f"    {key:28s} {val_str:>7s}   ref {lo:g}..{hi:g}   {gr:4s}  {sdesc}")
                else:
                    print(f"    {key:28s} {val_str:>7s}   ref sparse    n/a   {desc} (<{Q2_MIN_REF_MAPS} ref maps)")
        else:
            for key, (lo, hi, _dir, desc) in ref_table.items():
                val = m.get(key)
                gr = g.get(key, 'n/a')
                val_str = f"{val:g}" if isinstance(val, (int, float)) else str(val)
                print(f"    {key:28s} {val_str:>7s}   ref {lo:g}..{hi:g}   {gr:4s}  {desc}")
    else:
        print(f"  duel metrics (Q2 reference bands unavailable: {ref_unavailable} not found):")
        for key, _dir, desc in Q2_REFERENCE_METRIC_SPECS:
            val = m.get(key)
            val_str = f"{val:g}" if isinstance(val, (int, float)) else str(val)
            print(f"    {key:28s} {val_str:>7s}   ref n/a       n/a   {desc}")

    print(f"  respawn vulnerability from {top_a}/MH ({hear_u}u {attn_lbl} proxy, {gate_lbl}): "
          f"audible {top_a} {m['audible_from_ra_count']}/{m['resolved_dm_spawns']}, "
          f"MH {m['audible_from_mh_count']}/{m['resolved_dm_spawns']}, "
          f"either {m['audible_from_either_count']}/{m['resolved_dm_spawns']} | "
          f"direct LOS ctrl {m['direct_los_from_ctrl_count']}/{m['resolved_dm_spawns']} "
          f"({top_a} overlook {m['direct_los_from_ra_overlook_count']}) | "
          f"intercept min/med/max {m['intercept_min_s']}/{m['intercept_min_median_s']}/{m['intercept_min_max_s']}s | "
          f"time-to-LOS min/med/max {m['time_to_los_min_s']}/{m['time_to_los_median_s']}/{m['time_to_los_max_s']}s")
    print(f"  out-of-control recovery (walk): "
          f"viable weapon med/max {m['recovery_weapon_median_s']}/{m['recovery_weapon_max_s']}s "
          f"(safe race {m['safe_weapon_race_count']}/{m['resolved_dm_spawns']}), "
          f"strong gun med/max {m['recovery_strong_weapon_median_s']}/{m['recovery_strong_weapon_max_s']}s, "
          f"{mid_a}/{low_a} med/max {m['recovery_armor_median_s']}/{m['recovery_armor_max_s']}s, "
          f"weapon+armor med/max {m['weapon_plus_armor_median_s']}/{m['weapon_plus_armor_max_s']}s | "
          f"hot={m['hot_spawns_count']} trapped={m['trapped_recovery_count']}")

    if report['spawns']:
        print("  per-spawn breakdown:")
        for s in report['spawns']:
            vw = s['recovery_viable_weapon']
            ar = s['recovery_armor']
            hp = s['recovery_health']
            flags = []
            if s['hot_spawn']:
                flags.append('HOT')
            if s['trapped_recovery']:
                flags.append('TRAPPED')
            fstr = f" [{' '.join(flags)}]" if flags else ''
            margin_str = f"{vw['race_margin_s']:+.2f}s" if vw['race_margin_s'] is not None else 'n/a'
            print(f"    {s['id']} {tuple(round(x) for x in s['pos'])}: "
                  f"d{top_a}={s['dist_ra_3d']}u dMH={s['dist_mh_3d']}u "
                  f"los({top_a}={s['direct_los_from_ra']},{top_a}ov={s['direct_los_from_ra_overlook']},MH={s['direct_los_from_mh']}) "
                  f"int={s['intercept_min_s']}s tLOS={s['time_to_los_s']}s | "
                  f"weap={vw['id']}({vw['walk_s']}s, race {margin_str}) "
                  f"arm={ar['id']}({ar['walk_s']}s) hp={hp['id']}({hp['walk_s']}s) combo={s['weapon_plus_armor_s']}s{fstr}")

    if report['ya_mh_loops']:
        print(f"  trailing-player {mid_a} + MH comeback loop vs. {top_a} dominant overlook:")
        for ro in report['ra_overlooks']:
            print(f"    {ro['ra_id']} at {tuple(round(x) for x in ro['ra_pos'])}, "
                  f"dominant {top_a} overlook {tuple(round(x) for x in ro['dom_overlook_pos'])} "
                  f"(overlooks {ro['dom_overlook_floor_share'] * 100:.1f}% sampled floor >=64u below)")
        for lp in report['ya_mh_loops']:
            ov_exp = lp['shortest_exposure_ra_overlook']
            st_exp = lp['shortest_exposure_ra_stance']
            sh_ov = f"{lp['sheltered_cycle_ra_overlook_s']}s" if lp['sheltered_cycle_ra_overlook_s'] is not None else 'blocked'
            sh_st = f"{lp['sheltered_cycle_ra_stance_s']}s" if lp['sheltered_cycle_ra_stance_s'] is not None else 'blocked'
            exp_ov_str = (f"{round((ov_exp['ya_to_mh'] or 0) * 100)}%/{round((ov_exp['mh_to_ya'] or 0) * 100)}%"
                          if ov_exp['ya_to_mh'] is not None else 'n/a')
            exp_st_str = (f"{round((st_exp['ya_to_mh'] or 0) * 100)}%/{round((st_exp['mh_to_ya'] or 0) * 100)}%"
                          if st_exp['ya_to_mh'] is not None else 'n/a')
            print(f"    {lp['ya_id']} <-> {lp['mh_id']}: cycle {lp['shortest_cycle_s']}s "
                  f"(walk {lp['walk_cycle_s']}s, {lp['rj_hops']}RJ) vs {top_a}<->{mid_a} {lp['ra_ya_cycle_s']}s "
                  f"(ratio {lp['ya_mh_to_ra_ya_ratio']}x) | "
                  f"{top_a}-overlook exp {exp_ov_str}, sheltered {sh_ov} "
                  f"({top_a}-stance exp {exp_st_str}, sheltered {sh_st}; "
                  f"endpoints seen {mid_a}={lp['ya_seen_by_ra_overlook']} MH={lp['mh_seen_by_ra_overlook']})")


def draw(report, prepared, destination):
    """Render two-panel duel spawn/recovery + comeback-loop overview PNG."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    is_q2 = (report.get('game') == 'q2')
    dmodel = duel_model(games.Q2 if is_q2 else games.QW)
    top_a = dmodel['top_armor']
    mid_a = dmodel['mid_armor']
    low_a = dmodel['low_armor']
    hear_dist = float(report.get('sound_hear_dist', dmodel['respawn_hear_dist']))
    hear_u = int(round(hear_dist))
    walk_u = int(round(float(report.get('walk_speed', dmodel['walk_speed']))))

    fig, axes = plt.subplots(1, 2, figsize=(15, 7), facecolor='#181c22')
    for ax in axes:
        ax.set_facecolor('#252c36')
        ax.tick_params(colors='#c8d0dc', labelsize=8)

    pts = prepared['points'][prepared['reachable']]
    axes[0].scatter(pts[:, 0], pts[:, 1], c=pts[:, 2], cmap='viridis', marker='s', s=3, alpha=0.55)

    meta = report.get('_draw_meta', {})
    # Respawn sound range circles (1000u QW ATTN_NORM / 1080u Q2 ATTN_IDLE) around top armor (RA/BA) and MH
    for p in meta.get('ra_pos', []):
        axes[0].add_patch(Circle((p[0], p[1]), hear_dist, fill=False, ec='#ff6b6b', ls='--', lw=1.0, alpha=0.55))
        axes[0].scatter([p[0]], [p[1]], marker='D', c='#ff5252', s=75, edgecolors='white', lw=0.8, zorder=5, label=top_a)
    for p in meta.get('mh_pos', []):
        axes[0].add_patch(Circle((p[0], p[1]), hear_dist, fill=False, ec='#64b5f6', ls=':', lw=1.0, alpha=0.55))
        axes[0].scatter([p[0]], [p[1]], marker='D', c='#42a5f5', s=75, edgecolors='white', lw=0.8, zorder=5, label='MH')
    for p in meta.get('ya_pos', []):
        axes[0].scatter([p[0]], [p[1]], marker='D', c='#ffd54f', s=65, edgecolors='#181c22', lw=0.8, zorder=5, label=mid_a)
    for p in meta.get('ga_pos', []):
        axes[0].scatter([p[0]], [p[1]], marker='s', c='#66bb6a', s=45, edgecolors='#181c22', lw=0.6, zorder=4, label=low_a)
    for p in meta.get('ra_overlook_pos', []):
        axes[0].scatter([p[0]], [p[1]], marker='*', c='#ff8a65', s=110, edgecolors='white', lw=0.6, zorder=6, label=f'{top_a} overlook')

    # Overlay YA/CA <-> MH path (split large teleporter jumps into dashed connectors)
    for path_pts in meta.get('ya_mh_paths', []):
        arr = np.asarray(path_pts, dtype=float)
        if len(arr) >= 2:
            seg_start = 0
            for idx in range(1, len(arr)):
                if math.hypot(arr[idx, 0] - arr[idx - 1, 0], arr[idx, 1] - arr[idx - 1, 1]) > 96.0:
                    if idx - seg_start >= 2:
                        axes[0].plot(arr[seg_start:idx, 0], arr[seg_start:idx, 1], color='#ffd54f', lw=1.8, alpha=0.85, zorder=4)
                    axes[0].plot(arr[idx - 1:idx + 1, 0], arr[idx - 1:idx + 1, 1], color='#ffd54f', lw=1.1, ls=':', alpha=0.65, zorder=4)
                    seg_start = idx
            if len(arr) - seg_start >= 2:
                axes[0].plot(arr[seg_start:, 0], arr[seg_start:, 1], color='#ffd54f', lw=1.8, alpha=0.85, zorder=4)

    # Deduplicated item legend on left panel
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        seen = {}
        for hnd, lbl in zip(handles, labels):
            seen.setdefault(lbl, hnd)
        axes[0].legend(seen.values(), seen.keys(), loc='lower right',
                       facecolor='#181c22', edgecolor='#445', labelcolor='white', fontsize=7.5)

    # Spawns colored by safety
    for s in report['spawns']:
        col = '#ef5350' if s['trapped_recovery'] else ('#ffa726' if s['hot_spawn'] else '#81c784')
        axes[0].scatter([s['pos'][0]], [s['pos'][1]], marker='o', c=col, s=65, edgecolors='white', lw=0.9, zorder=7)
        axes[0].annotate(s['id'], (s['pos'][0], s['pos'][1]), xytext=(5, 4), textcoords='offset points',
                         color='white', fontsize=8, weight='bold',
                         bbox=dict(fc='#10141acc', ec=col, lw=0.6, pad=1.2), zorder=8)

    axes[0].set_aspect('equal')
    axes[0].set_title(
        f'Spawns (green=ok, orange=hot, red=trapped), {hear_u}u {top_a}/MH rings & {mid_a}<->MH',
        color='white', fontsize=9,
    )

    # Right panel: per-spawn intercept vs recovery bars
    spawns = report['spawns']
    if spawns:
        y_pos = np.arange(len(spawns))
        h = 0.26
        int_v = [s['intercept_min_s'] or 0.0 for s in spawns]
        weap_v = [s['recovery_viable_weapon']['walk_s'] or 0.0 for s in spawns]
        arm_v = [s['recovery_armor']['walk_s'] or 0.0 for s in spawns]
        axes[1].barh(y_pos + h, int_v, h, color='#ef5350', alpha=0.85, label=f'{top_a}/MH intercept (s)')
        axes[1].barh(y_pos, weap_v, h, color='#4fc3f7', alpha=0.85, label='Spawn -> viable weapon (s)')
        axes[1].barh(y_pos - h, arm_v, h, color='#ffd54f', alpha=0.85, label=f'Spawn -> {mid_a}/{low_a} (s)')
        axes[1].set_yticks(y_pos)
        axes[1].set_yticklabels([s['id'] for s in spawns], color='white')
        axes[1].invert_yaxis()
        axes[1].set_xlabel(f'Estimated seconds (walk {walk_u} u/s; RJ-stripped for intercept)', color='white')
        axes[1].legend(facecolor='#181c22', edgecolor='#445', labelcolor='white', fontsize=8)
    m = report['metrics']
    axes[1].set_title(
        f"{mid_a}<->MH {m['ya_mh_best_cycle_s']}s (sh {m['ya_mh_sheltered_overlook_cycle_s']}s) "
        f"vs {top_a}<->{mid_a} {m['ra_ya_best_cycle_s']}s ({m['ya_mh_to_ra_ya_ratio']}x)",
        color='white', fontsize=9,
    )

    game_tag = ' [Q2]' if is_q2 else ''
    fig.suptitle(f"Duel Spawn & Control Profile: {report['map']}{game_tag} ({m['dm_spawns']} DM spawns)", color='white', fontsize=11)
    fig.tight_layout()
    fig.savefig(destination, dpi=110)
    plt.close(fig)


def _strip_private(report):
    return {k: v for k, v in report.items() if not k.startswith('_')}


def main(argv=None):
    source_hashes = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                     for name in ('bsp.py', 'games.py', 'trace.py', 'vprofile.py', 'itemprofile.py', 'duelprofile.py')}
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('maps', type=Path, nargs='+')
    parser.add_argument('--no-rj', action='store_true', help='disable RJ-augmented resolution/routing (walk+lifts only)')
    parser.add_argument('--rj-max-z', type=float, default=None, help='maximum vertical RJ climb in units (default: per-game; QW 240, Q2 ~244.5)')
    parser.add_argument('--rj-max-horiz', type=float, default=None, help='maximum horizontal RJ reach in units (default: 192)')
    parser.add_argument('--rj-time-cost', type=float, default=None, help='extra RJ setup/recovery time penalty in seconds (default: 0.25)')
    parser.add_argument('--rj-health-cost', type=float, default=None, help='self-damage HP per RJ (default: per-game; QW 40, Q2 ~48.7)')
    parser.add_argument('--rj-health-weight', type=float, default=None, help='walk-equivalent distance units per HP spent (default: 4.0)')
    parser.add_argument('--json', type=Path, help='write structured JSON report')
    parser.add_argument('--png', type=Path, help='write PNG figure (single map)')
    parser.add_argument('--png-dir', type=Path, help='write per-map PNG figures')
    args = parser.parse_args(argv)

    if args.png and args.png_dir:
        parser.error('--png and --png-dir are mutually exclusive')
    if args.png and len(args.maps) != 1:
        parser.error('--png requires a single map; use --png-dir for multiple maps')
    if ((args.rj_max_z is not None and args.rj_max_z <= vprofile.JUMP)
            or (args.rj_max_horiz is not None and args.rj_max_horiz <= 0)
            or (args.rj_time_cost is not None and args.rj_time_cost < 0)
            or (args.rj_health_cost is not None and args.rj_health_cost < 0)
            or (args.rj_health_weight is not None and args.rj_health_weight < 0)):
        parser.error('invalid --rj parameters')

    reports = []
    for path in args.maps:
        try:
            rep, prep = duel_profile(
                path, rj=not args.no_rj,
                rj_max_z=args.rj_max_z, rj_max_horiz=args.rj_max_horiz,
                rj_time_cost=args.rj_time_cost, rj_health_cost=args.rj_health_cost,
                rj_health_weight=args.rj_health_weight,
            )
        except (OSError, ValueError, AssertionError) as error:
            parser.error(str(error))
        print_report(rep)
        if args.png:
            args.png.parent.mkdir(parents=True, exist_ok=True)
            draw(rep, prep, args.png)
        elif args.png_dir:
            args.png_dir.mkdir(parents=True, exist_ok=True)
            draw(rep, prep, args.png_dir / f"{path.stem}.duel.png")
        reports.append(_strip_private(rep))

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        out = dict(
            schema_version=1,
            tool_sha256=source_hashes,
            maps=reports,
        )
        args.json.write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')


numba_cache.bind_module_caches(globals())


if __name__ == '__main__':
    main()
