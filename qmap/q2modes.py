"""Quake 2 mode profiles and map validators (Duel, TDM, FFA, RA2, Instagib, Freeze Tag).

Defines per-mode target bands grounded in the Quake 2 reference benchmarks
(`gallery/profiles/q2_refs.json`, `gallery/profiles/q2_duel_refs.json`) and
verified against primary upstream mod sources:

- Duel & TDM: OpenTDM (`packetflinger/opentdm` e8fe97f — match lock, ready-up,
  overtime; vanilla baseq2 entities only, `TDM_MAX_MAP_SPAWNPOINTS = 64`).
- FFA: OpenFFA (`q2pro/openffa` 92e680e — vanilla baseq2 entities only,
  `MAX_SPAWNS = 64`).
- Rocket Arena 2 ("Clan Arena"): OpenRA2 (`packetflinger/openra2` c718a59 —
  integer `arena` key 1..8 on `info_player_intermission` with `message` arena
  name and on `info_player_deathmatch`, optional `worldspawn` `arena`; maps
  without any `arena` key emulate a single arena #1).
- Instagib: rail-only hitscan sightline report via `qmap/combatprofile.py --instagib`.
- Freeze Tag: `dbircsak/freeze-tag-quake2-rerelease` 4ea4325 — thaw spots
  (`MELEE_DISTANCE = 50u`, `3s` thaw beside frozen body, `180s` auto-thaw) and
  off-hand grapple routes (`hook_max_len = 1000u`, `hook_min_len = 40u`,
  `hook_speed = 1000 u/s`, `hook_rpf = 50` at the 2023 re-release `40 Hz` tick
  rate = `2000 u/s` reel-in limit with `(chainlen - angle) * 5` pull
  acceleration, `SURF_SKY` rejected, `MASK_SHOT` point trace).

Usage:
    python3 qmap/q2modes.py map.bsp --mode duel|tdm|ffa|ra2|instagib|freezetag
        [--json out.json]
"""
import argparse
from collections import defaultdict
import heapq
import importlib.util
import json
import math
import os
import statistics
import sys
import time

_QMAP_DIR = os.path.dirname(os.path.abspath(__file__))
if _QMAP_DIR not in sys.path:
    sys.path.insert(0, _QMAP_DIR)

import bsp as bspfile  # noqa: E402
import games  # noqa: E402

HAS_NUMBA = importlib.util.find_spec('numba') is not None
if HAS_NUMBA:
    import numpy as np  # noqa: E402
    from numba import njit, prange  # noqa: E402
    import combatprofile  # noqa: E402
    import ctfprofile  # noqa: E402
    import numba_cache  # noqa: E402
    import trace  # noqa: E402
    import vprofile  # noqa: E402

# ------------------------------------------------------------------ verified mod constants
OPENTDM_MAX_SPAWNS = 64        # packetflinger/opentdm e8fe97f src/g_local.h:410 (TDM_MAX_MAP_SPAWNPOINTS)
OPENFFA_MAX_SPAWNS = 64        # q2pro/openffa 92e680e g_local.h:405 (MAX_SPAWNS)
OPENRA2_MAX_ARENAS = 9         # packetflinger/openra2 c718a59 g_arena.h:24 (arena IDs 1..8)
OPENRA2_MAX_TEAMS = 5          # packetflinger/openra2 c718a59 g_arena.h:25
OPENRA2_MAX_TEAM_PLAYERS = 10  # packetflinger/openra2 c718a59 g_arena.h:26
OPENRA2_MAX_SPAWNS = 64        # packetflinger/openra2 c718a59 g_spawn.c:954

# Freeze Tag constants from dbircsak/freeze-tag-quake2-rerelease 4ea4325
FREEZETAG_THAW_DIST = 50.0          # src/g_local.h:622 (MELEE_DISTANCE = 50), src/g_freeze.cpp:443
FREEZETAG_THAW_DZ_OFFSET = 4.0      # src/g_freeze.cpp:442 ((mins[2] + maxs[2]) * 0.5 = (-24 + 32) / 2 = +4)
FREEZETAG_THAW_TIME_S = 3.0         # src/g_freeze.cpp:455 (3_sec)
FREEZETAG_AUTO_THAW_S = 180.0       # src/g_freeze.cpp:1158 (frozen_time = 180)
FREEZETAG_HOOK_MAX_LEN = 1000.0     # src/g_freeze.cpp:1154 (hook_max_len = 1000)
FREEZETAG_HOOK_MIN_LEN = 40.0       # src/g_freeze.cpp:1156 (hook_min_len = 40)
FREEZETAG_HOOK_SPEED = 1000.0       # src/g_freeze.cpp:1157 (hook_speed = 1000 u/s)
FREEZETAG_HOOK_RPF = 50.0           # src/g_freeze.cpp:1155 (hook_rpf = 50 u/frame)
FREEZETAG_TICK_RATE_HZ = 40.0       # Quake II 2023 re-release server tick rate (FRAME_TIME_S = 25ms)
FREEZETAG_HOOK_PULL_GAIN = 5.0      # src/g_freeze.cpp:930 (force = (chainlen - ent->angle) * 5)
FREEZETAG_HOOK_PULL_SPEED = FREEZETAG_HOOK_RPF * FREEZETAG_TICK_RATE_HZ  # 2000 u/s reel-in limit (= sv_maxvelocity)

_Q2_BSP_FORMATS = (bspfile.FORMAT_IBSP38, bspfile.FORMAT_QBSP38)

MODE_ALIASES = {
    'duel': 'duel',
    '1v1': 'duel',
    '1on1': 'duel',
    'tdm': 'tdm',
    'opentdm': 'tdm',
    'ffa': 'ffa',
    'dm': 'ffa',
    'openffa': 'ffa',
    'ra2': 'ra2',
    'ca': 'ra2',
    'arena': 'ra2',
    'rocketarena': 'ra2',
    'rocket_arena_2': 'ra2',
    'instagib': 'instagib',
    'insta': 'instagib',
    'rail': 'instagib',
    'freezetag': 'freezetag',
    'freeze': 'freezetag',
    'freeze_tag': 'freezetag',
    'ft': 'freezetag',
}

VALID_MODES = ('duel', 'tdm', 'ffa', 'ra2', 'instagib', 'freezetag')

MODE_PROFILES = {
    'duel': {
        'mode': 'duel',
        'label': 'Duel (1v1)',
        'server_mod': 'OpenTDM (packetflinger/opentdm e8fe97f)',
        'rules': 'Match lock, ready-up, overtime (g_overtime / g_tie_mode); vanilla baseq2 entities only (cap 64 spawns).',
        'typical_players': '2 (1v1)',
        'spawn_count': (5, 8),
        'spawn_max_cap': OPENTDM_MAX_SPAWNS,
        'spawn_min_spacing_u': 200,
        'spawn_median_spacing_u': (600, 1250),
        'area_k': (1000, 2200),
        'travel_median_u': (760, 1350),
        'special_entities': 'None (vanilla info_player_deathmatch, info_player_start, info_player_intermission)',
    },
    'tdm': {
        'mode': 'tdm',
        'label': 'TDM (2v2–4v4)',
        'server_mod': 'OpenTDM (packetflinger/opentdm e8fe97f)',
        'rules': 'Match lock, ready-up, overtime (g_overtime / g_tie_mode); vanilla baseq2 entities only (cap 64 spawns).',
        'typical_players': '4–8 (2v2 to 4v4)',
        'spawn_count': (8, 12),
        'spawn_max_cap': OPENTDM_MAX_SPAWNS,
        'spawn_min_spacing_u': 200,
        'spawn_median_spacing_u': (900, 1250),
        'area_k': (1700, 3600),
        'travel_median_u': (1100, 1800),
        'special_entities': 'None (vanilla info_player_deathmatch, info_player_start, info_player_intermission)',
    },
    'ffa': {
        'mode': 'ffa',
        'label': 'FFA',
        'server_mod': 'OpenFFA (q2pro/openffa 92e680e)',
        'rules': 'Telefrag-avoidance & farthest/avoid-two-closest spawn selectors; vanilla baseq2 entities only (cap 64 spawns).',
        'typical_players': '4–12 (small 4–6, full 6–12)',
        'spawn_count': (8, 16),
        'spawn_max_cap': OPENFFA_MAX_SPAWNS,
        'spawn_min_spacing_u': 200,
        'spawn_median_spacing_u': (800, 1250),
        'area_k': (1350, 3600),
        'travel_median_u': (880, 1800),
        'special_entities': 'None (vanilla info_player_deathmatch, info_player_start, info_player_intermission)',
    },
    'ra2': {
        'mode': 'ra2',
        'label': 'Rocket Arena 2 (Clan Arena)',
        'server_mod': 'OpenRA2 (packetflinger/openra2 c718a59)',
        'rules': 'Round-based full loadout, no item control; up to 8 arenas (arena 1..8, MAX_ARENAS=9), 5 teams, 10 players/team; no arena key emulates single arena #1.',
        'typical_players': '2–12 per arena (1v1 to 6v6; cap 10/team)',
        'spawn_count': (8, 12),
        'spawn_max_cap': OPENRA2_MAX_SPAWNS,
        'spawn_min_spacing_u': 256,
        'spawn_median_spacing_u': (800, 1200),
        'area_k': (1200, 2600),
        'travel_median_u': (850, 1350),
        'special_entities': 'Optional integer arena (1..8) + message on info_player_intermission & arena on info_player_deathmatch (optional worldspawn arena); omit for single arena #1',
    },
    'instagib': {
        'mode': 'instagib',
        'label': 'Instagib (Rail-only)',
        'server_mod': 'OpenFFA / OpenTDM instagib server config',
        'rules': '1-hit-kill unlimited-range hitscan railgun, no item control; break cross-arena sightlines and keep 0 mutual-LOS spawn pairs.',
        'typical_players': '4–12 (FFA or 2v2–4v4)',
        'spawn_count': (8, 16),
        'spawn_max_cap': OPENFFA_MAX_SPAWNS,
        'spawn_min_spacing_u': 256,
        'spawn_median_spacing_u': (800, 1200),
        'area_k': (1350, 2700),
        'travel_median_u': (850, 1400),
        'special_entities': 'None (vanilla info_player_deathmatch, info_player_start, info_player_intermission; items ignored)',
    },
    'freezetag': {
        'mode': 'freezetag',
        'label': 'Freeze Tag',
        'server_mod': 'Freeze Tag (dbircsak/freeze-tag-quake2-rerelease 4ea4325)',
        'rules': 'Team freeze-and-thaw (3s thaw within MELEE_DISTANCE=50u, 180s auto-thaw) + off-hand grapple (hook_max_len=1000u, hook_min_len=40u, hook_speed=1000 u/s, hook_rpf=50, SURF_SKY rejected).',
        'typical_players': '4–16 (2v2 to 8v8; freeze.cfg maxclients 20)',
        'spawn_count': (10, 16),
        'spawn_max_cap': OPENFFA_MAX_SPAWNS,
        'spawn_min_spacing_u': 256,
        'spawn_median_spacing_u': (900, 1350),
        'area_k': (1700, 3600),
        'travel_median_u': (1100, 1800),
        'special_entities': 'Vanilla spawns (optional info_player_team1/2 fallback); needs >=64u thaw space (50u melee thaw) and non-sky grapple anchors within 1000u',
    },
}


def normalize_mode(mode):
    if not isinstance(mode, str):
        raise ValueError(f'invalid Q2 mode {mode!r} (expected one of {", ".join(VALID_MODES)})')
    key = mode.strip().lower().replace('-', '_')
    if key not in MODE_ALIASES:
        raise ValueError(f'invalid Q2 mode {mode!r} (expected one of {", ".join(VALID_MODES)})')
    return MODE_ALIASES[key]


def _parse_strict_int(raw):
    if raw is None or isinstance(raw, bool):
        return None, False
    s = str(raw).strip()
    if not s:
        return None, False
    try:
        return int(s), True
    except ValueError:
        return None, False


def _parse_origin(ent):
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


# ------------------------------------------------------------------ stdlib entity validator
def check_mode_entities(ents, mode):
    """Validate Q2 map entity requirements for the selected mode (stdlib-only, no Numba needed).

    Returns a structured dict with `mode`, `problems`, `warnings`, `counts`, and
    mode-specific details (e.g. `ra2` arena table for mode='ra2').
    """
    m = normalize_mode(mode)
    prof = MODE_PROFILES[m]
    problems = []
    warnings = []

    dm_spawns = []
    team1_spawns = []
    team2_spawns = []
    pstarts = []
    intermissions = []
    worldspawn = None
    blasters = 0
    bad_item_sf = 0

    for ent in ents:
        cls = ent.get('classname', '')
        if cls == 'worldspawn' and worldspawn is None:
            worldspawn = ent
        elif cls == 'info_player_deathmatch':
            dm_spawns.append(ent)
        elif cls == 'info_player_team1':
            team1_spawns.append(ent)
        elif cls == 'info_player_team2':
            team2_spawns.append(ent)
        elif cls == 'info_player_start':
            pstarts.append(ent)
        elif cls == 'info_player_intermission':
            intermissions.append(ent)
        elif cls == 'weapon_blaster':
            blasters += 1
        elif cls in games.Q2.items:
            sf_raw = ent.get('spawnflags')
            if sf_raw is not None:
                sf_val, ok = _parse_strict_int(sf_raw)
                if ok and (sf_val & ~games.Q2.entity_filter_spawnflags) != 0:
                    bad_item_sf += 1

    if blasters:
        problems.append(f'weapon_blaster placed {blasters} time(s) (crashes Q2 dedicated server on map load)')
    if bad_item_sf:
        warnings.append(f'{bad_item_sf} Q2 item(s) have non-zero non-filter spawnflags (SpawnItem zeroes them)')
    if not pstarts:
        problems.append('missing info_player_start (required by Yamagi Quake II)')
    if not intermissions:
        warnings.append(
            'missing info_player_intermission (scoreboard/end-of-match camera falls back to '
            'info_player_start, then info_player_deathmatch)'
        )
    if not dm_spawns and not (m == 'freezetag' and team1_spawns and team2_spawns):
        problems.append('no info_player_deathmatch spawns')

    max_cap = prof['spawn_max_cap']
    if len(dm_spawns) > max_cap:
        warnings.append(
            f'{len(dm_spawns)} info_player_deathmatch spawns exceed {prof["server_mod"]} limit of {max_cap} '
            f'(extra spawns are ignored)'
        )

    ra2_info = None
    if m == 'ra2':
        declared = {}
        inter_with_arena = 0
        for idx, ent in enumerate(intermissions):
            if 'arena' not in ent:
                continue
            inter_with_arena += 1
            val, ok = _parse_strict_int(ent.get('arena'))
            msg = str(ent.get('message') or '').strip()
            if not ok or not (1 <= val < OPENRA2_MAX_ARENAS):
                problems.append(
                    f'info_player_intermission #{idx} has invalid arena key {ent.get("arena")!r} '
                    f'(OpenRA2 requires integer 1..{OPENRA2_MAX_ARENAS - 1})'
                )
                continue
            if val in declared:
                problems.append(f'duplicate info_player_intermission for RA2 arena {val}')
            declared[val] = msg
            if not msg:
                problems.append(f'info_player_intermission for RA2 arena {val} missing non-empty message (arena name)')

        spawns_with_arena = [ent for ent in dm_spawns if 'arena' in ent]
        ws_has_arena = (worldspawn is not None and 'arena' in worldspawn)
        any_arena_key = bool(inter_with_arena or spawns_with_arena or ws_has_arena)

        if not any_arena_key:
            # OpenRA2 g_spawn.c:917-946: map with no `arena` key emulates a single arena #1
            map_title = str((worldspawn or {}).get('message') or 'arena 1').strip() or 'arena 1'
            ra2_info = dict(
                variant='single_arena_emulated',
                arena_count=1,
                default_arena=1,
                arenas=[dict(arena=1, message=map_title, dm_spawns=len(dm_spawns))],
            )
            lo_sp, hi_sp = prof['spawn_count']
            if len(dm_spawns) < lo_sp:
                warnings.append(
                    f'single-arena RA2 has {len(dm_spawns)} DM spawn(s) (recommended {lo_sp}..{hi_sp} per arena)'
                )
            elif len(dm_spawns) > hi_sp and len(dm_spawns) <= max_cap:
                warnings.append(
                    f'single-arena RA2 has {len(dm_spawns)} DM spawns (above recommended {lo_sp}..{hi_sp} per arena)'
                )
        else:
            if not declared:
                problems.append(
                    'RA2 arena key used on spawns/worldspawn without any valid info_player_intermission arena entry'
                )
            else:
                actual_nums = sorted(declared)
                expected_nums = list(range(1, len(declared) + 1))
                if actual_nums != expected_nums:
                    problems.append(
                        f'RA2 arena numbers must be contiguous 1..{len(declared)} without gaps '
                        f'(got {actual_nums}; OpenRA2 g_spawn.c loads slots 1..arena_count)'
                    )
            per_arena = {num: 0 for num in declared}
            for s_idx, ent in enumerate(dm_spawns):
                if 'arena' not in ent:
                    problems.append(
                        f'info_player_deathmatch #{s_idx} missing arena key (declared arenas: {sorted(declared)})'
                    )
                    continue
                val, ok = _parse_strict_int(ent.get('arena'))
                if not ok or not (1 <= val < OPENRA2_MAX_ARENAS):
                    problems.append(
                        f'info_player_deathmatch #{s_idx} has invalid arena key {ent.get("arena")!r} '
                        f'(expected integer 1..{OPENRA2_MAX_ARENAS - 1})'
                    )
                elif declared and val not in declared:
                    problems.append(
                        f'info_player_deathmatch #{s_idx} references undeclared RA2 arena {val} '
                        f'(declared: {sorted(declared)})'
                    )
                elif val in per_arena:
                    per_arena[val] += 1

            default_arena = min(declared) if declared else None
            if ws_has_arena:
                wval, wok = _parse_strict_int(worldspawn.get('arena'))
                if not wok or wval not in declared:
                    problems.append(
                        f'worldspawn arena key {worldspawn.get("arena")!r} not in declared arenas {sorted(declared)}'
                    )
                else:
                    default_arena = wval

            arena_rows = []
            lo_sp, hi_sp = prof['spawn_count']
            for num in sorted(declared):
                cnt = per_arena[num]
                arena_rows.append(dict(arena=num, message=declared[num], dm_spawns=cnt))
                if cnt < 2:
                    problems.append(f'RA2 arena {num} ({declared[num]!r}) has only {cnt} DM spawn(s) (need >= 2)')
                elif cnt < lo_sp:
                    warnings.append(
                        f'RA2 arena {num} ({declared[num]!r}) has {cnt} DM spawns (recommended {lo_sp}..{hi_sp})'
                    )
                elif cnt > hi_sp:
                    warnings.append(
                        f'RA2 arena {num} ({declared[num]!r}) has {cnt} DM spawns (above recommended {lo_sp}..{hi_sp})'
                    )
            ra2_info = dict(
                variant='multi_arena_native',
                arena_count=len(declared),
                default_arena=default_arena,
                arenas=arena_rows,
            )
    else:
        lo_sp, hi_sp = prof['spawn_count']
        eff_spawns = len(dm_spawns) if dm_spawns else (len(team1_spawns) + len(team2_spawns))
        if eff_spawns < lo_sp:
            warnings.append(f'{eff_spawns} DM spawns is below recommended {lo_sp}..{hi_sp} for {prof["label"]}')
        elif eff_spawns > hi_sp and len(dm_spawns) <= max_cap:
            warnings.append(f'{eff_spawns} DM spawns is above recommended {lo_sp}..{hi_sp} for {prof["label"]}')

    res = dict(
        mode=m,
        server_mod=prof['server_mod'],
        counts=dict(
            info_player_deathmatch=len(dm_spawns),
            info_player_start=len(pstarts),
            info_player_intermission=len(intermissions),
            info_player_team1=len(team1_spawns),
            info_player_team2=len(team2_spawns),
        ),
        problems=problems,
        warnings=warnings,
    )
    if ra2_info is not None:
        res['ra2'] = ra2_info
    return res


# ------------------------------------------------------------------ Numba Freeze Tag kernel
if HAS_NUMBA:
    @njit(parallel=True, cache=True)
    def _freezetag_thaw_spots_q2(
        headnodes, model_origins, node_planes, node_children,
        leaf_firstbrush, leaf_numbrushes, leafbrushes,
        brush_firstside, brush_numsides, brush_contents,
        brushside_planes, brushside_texinfo, texinfo_flags,
        plane_normals, plane_dists, plane_types,
        pts, cand_indptr, cand_indices,
        body, min_sep, thaw_dist, dz_offset, contentmask,
    ):
        """Count valid Freeze Tag standing thaw spots per reachable Q2 floor cell.

        Matches `dbircsak/freeze-tag-quake2-rerelease` (`src/g_freeze.cpp:441-444`,
        `src/g_local.h:622`):
        - Living teammate bbox center must be within `thaw_dist` (`MELEE_DISTANCE = 50u`)
          of the frozen player's origin: `dz = (fz - tz) - dz_offset` (`dz_offset = 4u`).
        - Standing footprints must not overlap (`max(|dx|, |dy|) >= min_sep = 32u`).
        - Point LOS at body height (`z + body`) must be clear (`MASK_SOLID`) so cells
          behind a thin wall do not count as space to stand next to the frozen body.
        Returns `(thaw_count, single_file)` per cell.
        """
        N = len(pts)
        thaw_count = np.zeros(N, np.int32)
        single_file = np.zeros(N, np.uint8)
        td2 = thaw_dist * thaw_dist

        for i in prange(N):
            ix, iy, iz = pts[i, 0], pts[i, 1], pts[i, 2]
            ibz = iz + body
            cnt = 0
            has_x = False
            has_y = False
            s = cand_indptr[i]
            e = cand_indptr[i + 1]
            for k in range(s, e):
                j = cand_indices[k]
                if j == i:
                    continue
                jx, jy, jz = pts[j, 0], pts[j, 1], pts[j, 2]
                dx = jx - ix
                dy = jy - iy
                adx = abs(dx)
                ady = abs(dy)
                if adx < min_sep and ady < min_sep:
                    continue
                dz = (iz - jz) - dz_offset
                if dx * dx + dy * dy + dz * dz > td2:
                    continue
                if len(headnodes) == 1:
                    _, ss, frac, _, _, _, _, _, _, _, _, _, _ = trace.q2_box_trace(
                        headnodes[0], node_planes, node_children,
                        leaf_firstbrush, leaf_numbrushes, leafbrushes,
                        brush_firstside, brush_numsides, brush_contents,
                        brushside_planes, brushside_texinfo, texinfo_flags,
                        plane_normals, plane_dists, plane_types,
                        ix, iy, ibz, jx, jy, jz + body,
                        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, contentmask,
                    )
                else:
                    _, ss, frac, _, _, _, _, _, _, _, _, _, _ = trace.q2_box_trace_multi(
                        headnodes, model_origins, node_planes, node_children,
                        leaf_firstbrush, leaf_numbrushes, leafbrushes,
                        brush_firstside, brush_numsides, brush_contents,
                        brushside_planes, brushside_texinfo, texinfo_flags,
                        plane_normals, plane_dists, plane_types,
                        ix, iy, ibz, jx, jy, jz + body,
                        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, contentmask,
                    )
                if (not ss) and (frac >= 1.0):
                    cnt += 1
                    if adx >= min_sep:
                        has_x = True
                    if ady >= min_sep:
                        has_y = True
            thaw_count[i] = cnt
            if cnt > 0 and (has_x != has_y):
                single_file[i] = 1
        return thaw_count, single_file


# ------------------------------------------------------------------ compiled BSP38 helpers
def _dijkstra_weighted(adj, start):
    dist = {start: 0.0}
    pq = [(0.0, start)]
    while pq:
        dd, u = heapq.heappop(pq)
        if dd > dist[u] + 1e-9:
            continue
        for v, w in adj.get(u, ()):
            nd = dd + w
            if nd < dist.get(v, math.inf):
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist


def _median_travel_u(adj, node_ids, *, nodes=None, x0=0.0, y0=0.0, cell=None):
    """Deterministic median pairwise walking distance via vprofile's shared travel estimator."""
    ids = sorted({int(u) for u in node_ids})
    if len(ids) < 2:
        return None
    eff_cell = float(vprofile.C if cell is None else cell)
    if nodes is None:
        max_u = max(ids)
        for u, edges in adj.items():
            if int(u) > max_u:
                max_u = int(u)
            for v, _, _ in edges:
                if int(v) > max_u:
                    max_u = int(v)
        n_nodes = max_u + 1
        nodes_arg = [(u, 0, 0.0) for u in range(n_nodes)]
    else:
        nodes_arg = nodes
        n_nodes = len(nodes)
    stats = vprofile.estimate_travel_stats(
        adj, nodes_arg, x0, y0, eff_cell, ids, n_nodes=n_nodes,
    )
    tm = stats['travel_median']
    return round(float(tm), 1) if tm is not None else None


def _snap_spawns_to_nodes(dm_ents, nodes, x0, y0, cell, *, return_unresolved=False):
    coords = [(x0 + gi * cell + 8.0, y0 + gj * cell + 8.0, float(f)) for gi, gj, f in nodes]
    snapped = []
    unresolved = []
    for ent in dm_ents:
        aval, aok = _parse_strict_int(ent.get('arena'))
        org = _parse_origin(ent)
        if org is None:
            unresolved.append(dict(origin=None, arena=aval if aok else None))
            continue
        ox, oy, oz = org
        floor_guess = oz - 24.0
        best_u = -1
        best_score = math.inf
        for u, (nx_, ny_, nz_) in enumerate(coords):
            dxy = math.hypot(nx_ - ox, ny_ - oy)
            if dxy > 64.0:
                continue
            dz = abs(nz_ - floor_guess)
            if dz > 96.0:
                continue
            sc = dxy + 0.5 * dz
            if sc < best_score:
                best_score = sc
                best_u = u
        if best_u >= 0:
            snapped.append(dict(
                node=best_u,
                origin=[round(ox, 1), round(oy, 1), round(oz, 1)],
                floor=coords[best_u],
                arena=aval if aok else None,
            ))
        else:
            unresolved.append(dict(
                origin=[round(ox, 1), round(oy, 1), round(oz, 1)],
                arena=aval if aok else None,
            ))
    if return_unresolved:
        return snapped, unresolved
    return snapped


def _spawn_spacing_stats(spawns_list):
    n = len(spawns_list)
    if n < 2:
        return dict(pairs=0, min_3d_u=None, median_3d_u=None)
    dists = []
    for a in range(n):
        pa = spawns_list[a]['floor']
        for b in range(a + 1, n):
            pb = spawns_list[b]['floor']
            dists.append(math.sqrt((pa[0] - pb[0]) ** 2 + (pa[1] - pb[1]) ** 2 + (pa[2] - pb[2]) ** 2))
    return dict(
        pairs=len(dists),
        min_3d_u=round(min(dists), 1),
        median_3d_u=round(float(statistics.median(dists)), 1),
    )


def _check_freezetag_thaw_spots(B, nodes_reach, pts, spawn_reach_indices):
    """Evaluate Freeze Tag standing thaw-spot space on every reachable Q2 floor cell."""
    N = len(nodes_reach)
    if N == 0:
        return dict(
            thaw_dist_u=FREEZETAG_THAW_DIST,
            thaw_time_s=FREEZETAG_THAW_TIME_S,
            auto_thaw_s=FREEZETAG_AUTO_THAW_S,
            reachable_cells=0,
            thaw_spot_share=0.0,
            no_thaw_spot_cells=0,
            single_file_share=0.0,
            spawns_without_thaw_spot=0,
            no_thaw_clusters=[],
        )

    by_col = defaultdict(list)
    for idx, (gi, gj, _f) in enumerate(nodes_reach):
        by_col[(gi, gj)].append(idx)

    # Exact 16u column offsets covering max(|dx|,|dy|) >= 32 and sqrt(dx^2+dy^2) <= 50
    offsets = []
    for di in range(-3, 4):
        for dj in range(-3, 4):
            if max(abs(di), abs(dj)) >= 2 and (di * di + dj * dj) <= 9:
                offsets.append((di, dj))

    cand_indptr = np.zeros(N + 1, np.int64)
    cand_list = []
    for idx, (gi, gj, _f) in enumerate(nodes_reach):
        for di, dj in offsets:
            nbrs = by_col.get((gi + di, gj + dj))
            if nbrs:
                cand_list.extend(nbrs)
        cand_indptr[idx + 1] = len(cand_list)
    cand_indices = np.array(cand_list, np.int64) if cand_list else np.empty(0, np.int64)

    tr = B.tracer
    col = tr.col
    thaw_count, single_file = _freezetag_thaw_spots_q2(
        tr.headnodes, tr.model_origins, col.node_planes, col.node_children,
        col.leaf_firstbrush, col.leaf_numbrushes, col.leafbrushes,
        col.brush_firstside, col.brush_numsides, col.brush_contents,
        col.brushside_planes, col.brushside_texinfo, col.texinfo_flags,
        col.plane_normals, col.plane_dists, col.plane_types,
        pts, cand_indptr, cand_indices,
        float(games.Q2.body_height), float(games.Q2.standing_box.width),
        float(FREEZETAG_THAW_DIST), float(FREEZETAG_THAW_DZ_OFFSET),
        np.int32(trace.MASK_SOLID),
    )

    no_thaw_idx = np.nonzero(thaw_count == 0)[0]
    thaw_ok_mask = (thaw_count > 0)
    spawns_bad = sum(1 for r_idx in spawn_reach_indices if r_idx >= 0 and thaw_count[r_idx] == 0)

    # Cluster unthawable cells (min_cells=1 because even a 1..4 cell 32x32..48x48 perch traps a frozen player)
    clusters = []
    for comp in combatprofile._cluster_cells(no_thaw_idx, nodes_reach, min_cells=1):
        sub = pts[comp]
        clusters.append(dict(
            cells=len(comp),
            area_k=round(len(comp) * vprofile.C * vprofile.C / 1000.0, 2),
            center=[round(float(sub[:, 0].mean())), round(float(sub[:, 1].mean())), round(float(sub[:, 2].mean()))],
        ))
    clusters.sort(key=lambda c_: c_['cells'], reverse=True)

    return dict(
        thaw_dist_u=FREEZETAG_THAW_DIST,
        thaw_time_s=FREEZETAG_THAW_TIME_S,
        auto_thaw_s=FREEZETAG_AUTO_THAW_S,
        reachable_cells=N,
        thaw_spot_share=round(float(thaw_ok_mask.mean()), 3),
        no_thaw_spot_cells=int(len(no_thaw_idx)),
        single_file_share=round(float(single_file.mean()), 3),
        spawns_without_thaw_spot=int(spawns_bad),
        no_thaw_clusters=clusters[:6],
    )


def freezetag_hook_pull_time(pull_dist, anchor_dist=None):
    """Simulate straight-line Freeze Tag grapple pull time from rest at 40 Hz.

    Follows `dbircsak/freeze-tag-quake2-rerelease` (`src/g_freeze.cpp:877-962`):
    - On attach (`hooktouch`, `:975, :999-1000`), initial chain target `angle = anchor_dist`
      and player velocity is cleared (`!old_hook`).
    - Each 40 Hz re-release server tick (`dt = 0.025s`), `angle` shortens by
      `hook_rpf = 50u` down to `hook_min_len = 40u` (`2000 u/s` reel-in limit), and
      `force = (chainlen - angle) * 5` raises player velocity along the chain up to
      `sv_maxvelocity = 2000 u/s` while cancelling gravity during shrink.
    """
    dist = float(pull_dist)
    if dist <= 0.0:
        return 0.0
    anchor = max(dist, float(anchor_dist)) if anchor_dist is not None else dist
    dt = 1.0 / FREEZETAG_TICK_RATE_HZ
    vmax = float(games.Q2.max_velocity)
    angle = anchor
    pos = 0.0
    vel = 0.0
    t = 0.0
    for _ in range(400):  # 10s safety cap
        if angle > FREEZETAG_HOOK_MIN_LEN:
            angle = max(FREEZETAG_HOOK_MIN_LEN, angle - FREEZETAG_HOOK_RPF)
        chainlen = max(0.0, anchor - pos)
        if chainlen > angle:
            force = (chainlen - angle) * FREEZETAG_HOOK_PULL_GAIN
            if vel < force:
                vel = min(vmax, force)
        if vel > 0.0:
            step = vel * dt
            if pos + step >= dist:
                t += (dist - pos) / vel
                return t
            pos += step
        t += dt
    return t


def _check_freezetag_grapple_routes(B, nodes_reach, pts, adj_reach, spawn_reach_indices):
    """Evaluate Freeze Tag off-hand grapple routes using dbircsak/freeze-tag-quake2-rerelease constants."""
    N = len(nodes_reach)
    if N == 0:
        return dict(
            hook_max_len_u=FREEZETAG_HOOK_MAX_LEN,
            hook_min_len_u=FREEZETAG_HOOK_MIN_LEN,
            hook_speed_u_s=FREEZETAG_HOOK_SPEED,
            hook_rpf=FREEZETAG_HOOK_RPF,
            tick_rate_hz=FREEZETAG_TICK_RATE_HZ,
            hook_pull_speed_u_s=FREEZETAG_HOOK_PULL_SPEED,
            waypoints=0,
            grapple_edges=0,
            max_edge_pull_u=0.0,
            spawn_walk_median_s=None,
            spawn_grapple_median_s=None,
            spawn_walk_max_s=None,
            spawn_grapple_max_s=None,
            grapple_speedup=1.0,
        )

    # Select deterministic spatial waypoints (128u grid) plus every snapped spawn
    valid_spawns = [idx for idx in spawn_reach_indices if 0 <= idx < N]
    seen_wp = set()
    wp_list = []
    # Reserve indices 0..len(valid_spawns)-1 for spawns (note: _build_hook_edges_q2 keeps all edges
    # landing on indices 0 and 1, plus best per 36 angular sectors for all others)
    for idx in valid_spawns:
        if idx not in seen_wp:
            seen_wp.add(idx)
            wp_list.append(idx)

    buckets = {}
    for idx, (gi, gj, f) in enumerate(nodes_reach):
        key = (gi // 8, gj // 8, int(round(f / 48.0)))
        if key not in buckets:
            buckets[key] = idx
    for key in sorted(buckets):
        idx = buckets[key]
        if idx not in seen_wp:
            seen_wp.add(idx)
            wp_list.append(idx)

    wp_arr = np.array(wp_list, np.int64)
    tr = B.tracer
    col = tr.col
    sbox = games.Q2.standing_box
    hu, hv, hp, hf = ctfprofile._build_hook_edges_q2(
        tr.headnodes, tr.model_origins, col.node_planes, col.node_children,
        col.leaf_firstbrush, col.leaf_numbrushes, col.leafbrushes,
        col.brush_firstside, col.brush_numsides, col.brush_contents,
        col.brushside_planes, col.brushside_texinfo, col.texinfo_flags,
        col.plane_normals, col.plane_dists, col.plane_types,
        pts, wp_arr,
        float(FREEZETAG_HOOK_MIN_LEN), float(FREEZETAG_HOOK_MAX_LEN),
        float(games.Q2.eye_height), float(games.Q2.body_height),
        float(FREEZETAG_HOOK_MIN_LEN),
        float(sbox.mins[0]), float(sbox.mins[1]), float(sbox.mins[2]),
        float(sbox.maxs[0]), float(sbox.maxs[1]), float(sbox.maxs[2]),
        np.int32(trace.MASK_PLAYERSOLID), np.int32(trace.MASK_SHOT), np.int32(trace.SURF_SKY),
    )

    walk_speed = float(games.Q2.max_speed)
    cm_q2 = ctfprofile.ctf_model(games.Q2)
    swim_speed = float(cm_q2['swim_speed'])
    tele_cost_s = float(cm_q2['tele_cost_s'])

    adj_walk_s = defaultdict(list)
    for u, edges in adj_reach.items():
        for v, cost, kind in edges:
            if kind == 'tele':
                t_s = tele_cost_s
            elif kind == 'swim':
                t_s = float(cost) / swim_speed
            else:
                t_s = float(cost) / walk_speed
            adj_walk_s[u].append((v, max(t_s, 1e-4)))

    adj_grap_s = defaultdict(list, {u: list(es) for u, es in adj_walk_s.items()})
    for u_i, v_i, pull_d, flight_d in zip(hu, hv, hp, hf):
        t_h = float(flight_d) / FREEZETAG_HOOK_SPEED + freezetag_hook_pull_time(float(pull_d), float(flight_d))
        adj_grap_s[int(u_i)].append((int(v_i), max(t_h, 1e-4)))

    walk_times = []
    grap_times = []
    if len(valid_spawns) >= 2:
        for s_u in valid_spawns:
            dw = _dijkstra_weighted(adj_walk_s, s_u)
            dg = _dijkstra_weighted(adj_grap_s, s_u)
            for s_v in valid_spawns:
                if s_v == s_u:
                    continue
                if s_v in dw:
                    walk_times.append(dw[s_v])
                if s_v in dg:
                    grap_times.append(dg[s_v])

    w_med = round(float(statistics.median(walk_times)), 2) if walk_times else None
    g_med = round(float(statistics.median(grap_times)), 2) if grap_times else None
    w_max = round(float(max(walk_times)), 2) if walk_times else None
    g_max = round(float(max(grap_times)), 2) if grap_times else None
    speedup = round(w_med / g_med, 2) if (w_med and g_med and g_med > 1e-6) else 1.0

    return dict(
        hook_max_len_u=FREEZETAG_HOOK_MAX_LEN,
        hook_min_len_u=FREEZETAG_HOOK_MIN_LEN,
        hook_speed_u_s=FREEZETAG_HOOK_SPEED,
        hook_rpf=FREEZETAG_HOOK_RPF,
        tick_rate_hz=FREEZETAG_TICK_RATE_HZ,
        hook_pull_speed_u_s=FREEZETAG_HOOK_PULL_SPEED,
        waypoints=len(wp_list),
        grapple_edges=len(hu),
        max_edge_pull_u=round(float(max(hp)), 1) if len(hp) else 0.0,
        spawn_walk_median_s=w_med,
        spawn_grapple_median_s=g_med,
        spawn_walk_max_s=w_max,
        spawn_grapple_max_s=g_max,
        grapple_speedup=speedup,
    )


def check_q2_mode(path, *, mode='duel', name=None):
    """Run full Q2 mode profile verification on a compiled Q2 BSP38 (`IBSP:38` / `QBSP:38`)."""
    if not HAS_NUMBA:
        raise RuntimeError('numba is required to analyze compiled Q2 BSP38 maps in q2modes.py')
    m = normalize_mode(mode)
    prof = MODE_PROFILES[m]
    t0 = time.perf_counter()

    if os.path.isfile(str(path)):
        bspfile.require_version(str(path), allowed=_Q2_BSP_FORMATS)
    G = vprofile.build_floor_graph(str(path))
    B = G['bsp']
    if not B.is_q2:
        raise ValueError(f'{path}: q2modes.py requires a Quake 2 BSP38 (IBSP:38 or QBSP:38)')

    map_name = name or os.path.splitext(os.path.basename(str(path)))[0]
    ent_check = check_mode_entities(B.ents, m)
    problems = list(ent_check['problems'])
    warnings = list(ent_check['warnings'])

    nodes = G['nodes']
    adj = G['adj']
    x0, y0 = float(G['x0']), float(G['y0'])
    cell = float(vprofile.C)
    R = G['R']
    reach_ids = np.nonzero(R)[0]
    N_reach = len(reach_ids)
    floor_area_k = round(N_reach * cell * cell / 1000.0)

    full_to_r = np.full(len(nodes), -1, np.int64)
    full_to_r[reach_ids] = np.arange(N_reach, dtype=np.int64)
    nodes_reach = [nodes[int(u)] for u in reach_ids]
    pts_reach = np.array(
        [(x0 + gi * cell + 8.0, y0 + gj * cell + 8.0, float(f)) for gi, gj, f in nodes_reach],
        np.float64,
    ) if N_reach else np.empty((0, 3), np.float64)

    dm_ents = [e for e in B.ents if e.get('classname') == 'info_player_deathmatch']
    snapped_dm, unresolved_dm = _snap_spawns_to_nodes(dm_ents, nodes, x0, y0, cell, return_unresolved=True)
    spawn_spacing = _spawn_spacing_stats(snapped_dm)
    is_ra2_multi = (
        m == 'ra2'
        and ent_check['ra2']['variant'] == 'multi_arena_native'
        and len(ent_check['ra2']['arenas']) > 1
    )

    area_lo, area_hi = prof['area_k']
    med_lo, med_hi = prof['spawn_median_spacing_u']
    trav_lo, trav_hi = prof['travel_median_u']
    travel_median_u = (
        None if is_ra2_multi
        else _median_travel_u(adj, reach_ids, nodes=nodes, x0=x0, y0=y0, cell=cell)
    )
    if not is_ra2_multi:
        if unresolved_dm:
            problems.append(
                f'{len(unresolved_dm)} of {len(dm_ents)} info_player_deathmatch spawn(s) '
                f'could not be resolved onto walkable floor'
            )
        if spawn_spacing['min_3d_u'] is not None and spawn_spacing['min_3d_u'] < prof['spawn_min_spacing_u']:
            warnings.append(
                f"tight spawn spacing: min 3D {spawn_spacing['min_3d_u']}u < {prof['spawn_min_spacing_u']}u "
                f"target for {prof['label']}"
            )
        if spawn_spacing['median_3d_u'] is not None:
            if spawn_spacing['median_3d_u'] < med_lo:
                warnings.append(
                    f"tight median spawn spacing: {spawn_spacing['median_3d_u']}u < {med_lo}..{med_hi}u "
                    f"target for {prof['label']}"
                )
            elif spawn_spacing['median_3d_u'] > med_hi:
                warnings.append(
                    f"wide median spawn spacing: {spawn_spacing['median_3d_u']}u > {med_lo}..{med_hi}u "
                    f"target for {prof['label']}"
                )
        if floor_area_k < area_lo:
            warnings.append(f'floor area {floor_area_k}k sq u below recommended {area_lo}k..{area_hi}k for {prof["label"]}')
        elif floor_area_k > area_hi:
            warnings.append(f'floor area {floor_area_k}k sq u above recommended {area_lo}k..{area_hi}k for {prof["label"]}')
        if travel_median_u is not None:
            if travel_median_u < trav_lo:
                warnings.append(
                    f'median travel {travel_median_u}u below recommended {trav_lo}..{trav_hi}u for {prof["label"]}'
                )
            elif travel_median_u > trav_hi:
                warnings.append(
                    f'median travel {travel_median_u}u above recommended {trav_lo}..{trav_hi}u for {prof["label"]}'
                )

    res = dict(
        map=map_name,
        game='q2',
        mode=m,
        label=prof['label'],
        server_mod=prof['server_mod'],
        floor_area_k=floor_area_k,
        travel_median_u=travel_median_u,
        reachable_cells=N_reach,
        unresolved_spawns=len(unresolved_dm),
        counts=ent_check['counts'],
        spawn_spacing=spawn_spacing,
        targets=dict(
            typical_players=prof['typical_players'],
            spawn_count=list(prof['spawn_count']),
            spawn_min_spacing_u=prof['spawn_min_spacing_u'],
            spawn_median_spacing_u=list(prof['spawn_median_spacing_u']),
            area_k=list(prof['area_k']),
            travel_median_u=list(prof['travel_median_u']),
        ),
        problems=problems,
        warnings=warnings,
    )

    if m == 'ra2':
        ra2_res = dict(ent_check['ra2'])
        # Per-arena area, connectivity & spacing on the full floor graph (supports isolated multi-arena boxes)
        adj_unit = defaultdict(list)
        for u, edges in adj.items():
            for v, cost, kind in edges:
                adj_unit[u].append((v, 48.0 if kind == 'tele' else float(cost)))
        for row in ra2_res['arenas']:
            anum = row['arena']
            if ra2_res['variant'] == 'single_arena_emulated':
                sp_sub = snapped_dm
            else:
                sp_sub = [s for s in snapped_dm if s['arena'] == anum]
            row['resolved_spawns'] = len(sp_sub)
            unresolved_cnt = max(0, row['dm_spawns'] - len(sp_sub))
            row['unresolved_spawns'] = unresolved_cnt
            row['spacing'] = _spawn_spacing_stats(sp_sub)
            arena_cells = set()
            dmaps = []
            for sa in sp_sub:
                dmap = _dijkstra_weighted(adj_unit, sa['node'])
                dmaps.append(dmap)
                arena_cells.update(dmap.keys())
            row['reachable_cells'] = len(arena_cells)
            row['floor_area_k'] = round(len(arena_cells) * cell * cell / 1000.0)
            row['travel_median_u'] = (
                _median_travel_u(adj, arena_cells, nodes=nodes, x0=x0, y0=y0, cell=cell)
                if is_ra2_multi else travel_median_u
            )
            disconnected_pairs = 0
            one_way_spawns = []
            if len(sp_sub) >= 2:
                # Pick the arena's main floor component spawn (most two-way peers, then most incoming spawns)
                twoway_cnt = []
                in_cnt = []
                for i_ in range(len(sp_sub)):
                    ni = sp_sub[i_]['node']
                    tw = sum(1 for j_ in range(len(sp_sub)) if sp_sub[j_]['node'] in dmaps[i_] and ni in dmaps[j_])
                    inc = sum(1 for j_ in range(len(sp_sub)) if ni in dmaps[j_])
                    twoway_cnt.append(tw)
                    in_cnt.append(inc)
                main_idx = max(range(len(sp_sub)), key=lambda i_: (twoway_cnt[i_], in_cnt[i_], len(dmaps[i_])))
                main_node = sp_sub[main_idx]['node']
                for i_, sa in enumerate(sp_sub):
                    if i_ == main_idx:
                        continue
                    can_reach_main = (main_node in dmaps[i_])
                    main_can_reach = (sa['node'] in dmaps[main_idx])
                    if not can_reach_main:
                        disconnected_pairs += 1
                    elif not main_can_reach:
                        one_way_spawns.append(sa['origin'])
            row['disconnected_spawn_pairs'] = disconnected_pairs
            row['one_way_spawns'] = one_way_spawns
            if is_ra2_multi and unresolved_cnt > 0:
                problems.append(
                    f"RA2 arena {anum} ({row['message']!r}): {unresolved_cnt} of {row['dm_spawns']} "
                    f"DM spawn(s) could not be resolved onto walkable floor"
                )
            if disconnected_pairs:
                problems.append(
                    f"RA2 arena {anum} ({row['message']!r}) has {disconnected_pairs} unreachable spawn(s)"
                )
            for ow_org in one_way_spawns:
                warnings.append(
                    f"RA2 arena {anum} ({row['message']!r}): one-way ledge spawn at {tuple(ow_org)} "
                    f"can drop into the arena but cannot be walked back to"
                )
            if is_ra2_multi:
                if row['resolved_spawns'] > 0:
                    if row['floor_area_k'] < area_lo:
                        warnings.append(
                            f"RA2 arena {anum} ({row['message']!r}) floor area {row['floor_area_k']}k sq u "
                            f"below recommended {area_lo}k..{area_hi}k"
                        )
                    elif row['floor_area_k'] > area_hi:
                        warnings.append(
                            f"RA2 arena {anum} ({row['message']!r}) floor area {row['floor_area_k']}k sq u "
                            f"above recommended {area_lo}k..{area_hi}k"
                        )
                    if row['travel_median_u'] is not None:
                        if row['travel_median_u'] < trav_lo:
                            warnings.append(
                                f"RA2 arena {anum} ({row['message']!r}) median travel {row['travel_median_u']}u "
                                f"below recommended {trav_lo}..{trav_hi}u"
                            )
                        elif row['travel_median_u'] > trav_hi:
                            warnings.append(
                                f"RA2 arena {anum} ({row['message']!r}) median travel {row['travel_median_u']}u "
                                f"above recommended {trav_lo}..{trav_hi}u"
                            )
                asp = row['spacing']
                if asp['min_3d_u'] is not None and asp['min_3d_u'] < prof['spawn_min_spacing_u']:
                    warnings.append(
                        f"RA2 arena {anum} ({row['message']!r}) tight spawn spacing: "
                        f"min 3D {asp['min_3d_u']}u < {prof['spawn_min_spacing_u']}u target"
                    )
                if asp['median_3d_u'] is not None:
                    if asp['median_3d_u'] < med_lo:
                        warnings.append(
                            f"RA2 arena {anum} ({row['message']!r}) tight median spawn spacing: "
                            f"{asp['median_3d_u']}u < {med_lo}..{med_hi}u target"
                        )
                    elif asp['median_3d_u'] > med_hi:
                        warnings.append(
                            f"RA2 arena {anum} ({row['message']!r}) wide median spawn spacing: "
                            f"{asp['median_3d_u']}u > {med_lo}..{med_hi}u target"
                        )
        res['ra2'] = ra2_res

    elif m == 'instagib':
        cp_res = combatprofile.combat_profile(str(path), name=map_name, instagib=True)
        cp_res.pop('_draw', None)
        ig = cp_res['instagib']
        res['instagib'] = ig
        res['combat_metrics'] = cp_res['metrics']
        if ig['spawn_sightlines']['exposed_pairs'] > 0:
            warnings.append(
                f"Instagib spawn rail exposure: {ig['spawn_sightlines']['exposed_pairs']} mutual-LOS DM spawn pair(s)"
            )
        if ig['cross_arena_count'] > 0:
            warnings.append(
                f"Instagib cross-arena rail lines: {ig['cross_arena_count']} distinct line(s) "
                f"({100 * ig['cross_arena_share']:.1f}% floor exposed to >= {ig['cross_arena_threshold_u']}u lines)"
            )

    elif m == 'freezetag':
        adj_reach = defaultdict(list)
        for r_u in range(N_reach):
            full_u = int(reach_ids[r_u])
            for full_v, cost, kind in adj[full_u]:
                r_v = int(full_to_r[full_v])
                if r_v >= 0 and r_v != r_u:
                    adj_reach[r_u].append((r_v, float(cost), kind))

        spawn_nodes = [s['node'] for s in snapped_dm]
        if not spawn_nodes:
            team_ents = [e for e in B.ents if e.get('classname') in ('info_player_team1', 'info_player_team2')]
            spawn_nodes = [s['node'] for s in _snap_spawns_to_nodes(team_ents, nodes, x0, y0, cell)]
        spawn_r = [int(full_to_r[u]) for u in spawn_nodes if 0 <= u < len(full_to_r) and full_to_r[u] >= 0]

        thaw = _check_freezetag_thaw_spots(B, nodes_reach, pts_reach, spawn_r)
        grapple = _check_freezetag_grapple_routes(B, nodes_reach, pts_reach, adj_reach, spawn_r)
        res['freezetag'] = dict(thaw=thaw, grapple=grapple)
        if thaw['spawns_without_thaw_spot'] > 0:
            problems.append(
                f"Freeze Tag: {thaw['spawns_without_thaw_spot']} spawn(s) lack clear thaw space within {FREEZETAG_THAW_DIST:g}u"
            )
        if thaw['no_thaw_spot_cells'] > 0:
            warnings.append(
                f"Freeze Tag: {thaw['no_thaw_spot_cells']} reachable cell(s) ({len(thaw['no_thaw_clusters'])} cluster(s)) "
                f"have no standing thaw spot within {FREEZETAG_THAW_DIST:g}u"
            )
        if grapple['grapple_edges'] == 0:
            warnings.append(
                'Freeze Tag: 0 valid grapple edges (check for SURF_SKY surfaces blocking hook anchors within 1000u)'
            )

    res['elapsed_s'] = round(time.perf_counter() - t0, 2)
    return res


def format_report(res):
    is_ra2_multi = (res['mode'] == 'ra2' and res.get('ra2', {}).get('arena_count', 1) > 1)
    area_tgt_txt = (
        f"{res['floor_area_k']}k sq u total (target {res['targets']['area_k'][0]}k..{res['targets']['area_k'][1]}k per arena)"
        if is_ra2_multi
        else f"{res['floor_area_k']}k sq u (target {res['targets']['area_k'][0]}k..{res['targets']['area_k'][1]}k)"
    )
    trav_txt = (
        f" | travel med: {res['travel_median_u']}u (target {res['targets']['travel_median_u'][0]}..{res['targets']['travel_median_u'][1]}u)"
        if res.get('travel_median_u') is not None
        else ''
    )
    lines = [
        'game: q2',
        f"Q2 mode profile [{res['mode']}] of {res['map']} — {res['label']} ({res['elapsed_s']}s):",
        f"   server mod: {res['server_mod']}",
        f"   floor area: {area_tgt_txt}{trav_txt} | "
        f"spawns: {res['counts']['info_player_deathmatch']} DM "
        f"(target {res['targets']['spawn_count'][0]}..{res['targets']['spawn_count'][1]}), "
        f"{res['counts']['info_player_start']} start, {res['counts']['info_player_intermission']} intermission",
    ]
    sp = res['spawn_spacing']
    if sp['min_3d_u'] is not None and not is_ra2_multi:
        lines.append(
            f"   spawn spacing: min 3D {sp['min_3d_u']}u (target >= {res['targets']['spawn_min_spacing_u']}u), "
            f"median 3D {sp['median_3d_u']}u (target {res['targets']['spawn_median_spacing_u'][0]}..{res['targets']['spawn_median_spacing_u'][1]}u)"
        )
    if res['mode'] == 'ra2' and 'ra2' in res:
        ra = res['ra2']
        lines.append(
            f"   RA2 arenas: {ra['arena_count']} ({ra['variant']}, default={ra['default_arena']})"
        )
        for ar in ra['arenas']:
            asp = ar.get('spacing') or {}
            sp_txt = f", min {asp['min_3d_u']}u / med {asp['median_3d_u']}u" if asp.get('min_3d_u') is not None else ''
            area_txt = f", floor {ar['floor_area_k']}k sq u" if 'floor_area_k' in ar else ''
            tr_txt = f", travel {ar['travel_median_u']}u" if ar.get('travel_median_u') is not None else ''
            lines.append(
                f"     arena {ar['arena']} ({ar['message']!r}): {ar['dm_spawns']} DM spawns "
                f"({ar.get('resolved_spawns', ar['dm_spawns'])} resolved{area_txt}{tr_txt}{sp_txt}, "
                f"{ar.get('disconnected_spawn_pairs', 0)} disconnected pairs)"
            )
    elif res['mode'] == 'instagib' and 'instagib' in res:
        ig = res['instagib']
        m = res['combat_metrics']
        lines.append(
            f"   instagib rail sightlines: p50={m['sightline_3d_p50']}u p90={m['sightline_3d_p90']}u "
            f"max={m['sightline_3d_max']}u ({int(round(100 * ig['max_span_ratio_3d']))}% of 3D diag) | "
            f"cross-arena: {ig['cross_arena_count']} lines ({100 * ig['cross_arena_share']:.1f}% floor) | "
            f"spawn LOS pairs: {ig['spawn_sightlines']['exposed_pairs']}"
        )
    elif res['mode'] == 'freezetag' and 'freezetag' in res:
        th = res['freezetag']['thaw']
        gr = res['freezetag']['grapple']
        lines.append(
            f"   freeze tag thaw spots (MELEE_DISTANCE={th['thaw_dist_u']:g}u, {th['thaw_time_s']:g}s thaw): "
            f"{100 * th['thaw_spot_share']:.1f}% floor thawable, {th['no_thaw_spot_cells']} unthawable cell(s), "
            f"{100 * th['single_file_share']:.1f}% single-file, {th['spawns_without_thaw_spot']} spawn(s) blocked"
        )
        for cl in th['no_thaw_clusters'][:3]:
            lines.append(f"     unthawable spot at {tuple(cl['center'])} ({cl['cells']} cells, {cl['area_k']}k sq u)")
        wt = f"{gr['spawn_walk_median_s']}s" if gr['spawn_walk_median_s'] is not None else 'n/a'
        gt = f"{gr['spawn_grapple_median_s']}s" if gr['spawn_grapple_median_s'] is not None else 'n/a'
        lines.append(
            f"   freeze tag grapple (max {gr['hook_max_len_u']:g}u, {gr['hook_speed_u_s']:g} u/s flight, "
            f"{gr['tick_rate_hz']:g} Hz sim up to {gr['hook_pull_speed_u_s']:g} u/s): "
            f"{gr['grapple_edges']} edges over {gr['waypoints']} waypoints | "
            f"spawn median walk {wt} -> grapple {gt} ({gr['grapple_speedup']:.2f}x)"
        )
    if res['problems']:
        lines.append('   PROBLEMS:')
        for p in res['problems']:
            lines.append(f'     - {p}')
    if res['warnings']:
        lines.append('   WARNINGS:')
        for w in res['warnings']:
            lines.append(f'     - {w}')
    if not res['problems'] and not res['warnings']:
        lines.append('   no mode-profile problems or warnings')
    return '\n'.join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Quake 2 mode profile validator (Duel, TDM, FFA, RA2, Instagib, Freeze Tag).',
        allow_abbrev=False,
    )
    ap.add_argument('bsp', help='Compiled Quake 2 BSP38 map (IBSP:38 or QBSP:38)')
    ap.add_argument('--mode', required=True, choices=VALID_MODES,
                    help='Target Q2 gameplay mode')
    ap.add_argument('--json', dest='json_out', default=None,
                    help='Write structured JSON report to path')
    args = ap.parse_args(argv)

    try:
        res = check_q2_mode(args.bsp, mode=args.mode)
        print(format_report(res))
        if args.json_out:
            with open(args.json_out, 'w', encoding='utf-8') as fh:
                json.dump(res, fh, indent=1)
                fh.write('\n')
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2


if HAS_NUMBA:
    numba_cache.bind_module_caches(globals())


if __name__ == '__main__':
    if HAS_NUMBA:
        numba_cache.canonicalize_main_module(globals())
    sys.exit(main())
