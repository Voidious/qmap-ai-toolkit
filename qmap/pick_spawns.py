"""Spawn solver on generator JSON: finds mutually invisible, well-spaced dry-floor spots.

Supports both QuakeWorld (default) and Quake 2 (`game='q2'`, auto-detected via `check.py`'s
`resolve_game`): in Q2 mode enforces `66u` spawn headroom (`+10u` `PutClientInServer` offset),
`64x64` `dmspot` floor-pad footprint clearance, and Q2 physics/audio/item roles in `--mode duel`
(`300 u/s` walk, `1,080u` `ATTN_IDLE` respawn sound, `BA`/`MH` control, `CA`/`JA` recovery armor,
`RL`/`RG`/`SSG`/`CG`/`HB`/`GL` viable weapons, `H10`/`H25`/`MH` health).

Modes:
  --mode max   (default) Maximizes spawn count (up to ~16+) with zero mutual eye-level
               LOS, zone coverage, and minimum spacing (MIND=224, ITEMR=192).
  --mode duel  Selects a classic duel set (default --count 7, matching the 5-7 DM spawns
               of classic duel maps) balancing zero mutual LOS, wide 3D/zone/height spread,
               fast worst-case viable weapon, YA/GA (Q2: CA/JA), and weapon+armor recovery
               (avoiding stranded recovery corners), positive weapon-race margins, and soft
               RA/MH (Q2: BA/MH) LOS / hot-spawn limits matching the five classics (1-3 hot).

Usage:
    python3 qmap/pick_spawns.py map.json
    python3 qmap/pick_spawns.py map.json --mode duel [--count 7] [--min-dist 320] [--json out.json]
"""
import argparse
import contextlib
import heapq
import io
import itertools
import json
import math
import os
import random
import sys

_QMAP_DIR = os.path.dirname(os.path.abspath(__file__))
if _QMAP_DIR not in sys.path:
    sys.path.insert(0, _QMAP_DIR)
import games

WALK_SPEED = float(games.QW.max_speed)       # 320.0 u/s (QW default)
SOUND_HEAR_DIST = float(games.QW.sound_hear_dist)  # 1000.0 u (QW ATTN_NORM)
# Q2 respawn() sets self->s.event = EV_PLAYER_TELEPORT (q2pro src/game/p_client.c:936),
# played at ATTN_IDLE = 2 (src/client/entities.c:219) -> 80 + 1/(2*0.0005) = 1080u
# (src/client/sound/main.c:638,854), aligned with qmap/duelprofile.py Q2_RESPAWN_HEAR_DIST.
Q2_RESPAWN_HEAR_DIST = 1080.0
Q2_SPAWN_Z_OFFSET = 10
Q2_DMSPOT_HALF = 32.0
Q2_DMSPOT_HEIGHT = 8.0
TELE_COST = 48.0  # 0.15s QW / 0.16s Q2 (160 ms hold) teleporter transit equivalent in walk units

# Shared spawn-flag thresholds (kept identical in qmap/duelprofile.py)
HOT_INTERCEPT_S = 1.0
TRAPPED_ARMOR_S = 4.0
TRAPPED_WEAPON_S = 2.5
TRAPPED_COMBO_S = 4.5
TRAPPED_RACE_INTERCEPT_S = 1.5

# Q2 spawn-flag thresholds (+0.4s weapon / +0.5s armor & combo cushion above Q2 duel
# cutoffs 3.1s / 4.4s / 5.1s over dedicated Q2 ceilings 3.05s / 4.36s / 5.05s, matching
# QW's 2.1->2.5s / 3.5->4.0s / 4.0->4.5s margins; kept identical in qmap/duelprofile.py)
Q2_TRAPPED_ARMOR_S = 4.9
Q2_TRAPPED_WEAPON_S = 3.5
Q2_TRAPPED_COMBO_S = 5.6

# Five-classic worst-spawn recovery ceilings (kept identical to duelprofile.REFERENCE)
CLASSIC_WEAPON_MAX_S = 2.01
CLASSIC_ARMOR_MAX_S = 3.43
CLASSIC_COMBO_MAX_S = 3.89

# Dedicated Q2 duel worst-spawn recovery ceilings (max across q2duel1-8 and koldduel1 in
# gallery/profiles/q2_duel_refs.json, excluding q2duel6's 12.78s/12.92s single-CA outliers
# and the 10-spawn multi-mode maps q2dm1/q2rdm2)
Q2_DUEL_WEAPON_MAX_S = 3.05
Q2_DUEL_ARMOR_MAX_S = 4.36
Q2_DUEL_COMBO_MAX_S = 5.05

VIABLE_WEAPON_CLASSES = frozenset({
    'weapon_rocketlauncher',
    'weapon_lightning',
    'weapon_grenadelauncher',
    'weapon_supernailgun',
    'weapon_supershotgun',
})
RECOVERY_ARMOR_CLASSES = frozenset({'item_armor2', 'item_armor1'})

Q2_VIABLE_WEAPON_CLASSES = frozenset({
    'weapon_rocketlauncher',
    'weapon_railgun',
    'weapon_supershotgun',
    'weapon_chaingun',
    'weapon_hyperblaster',
    'weapon_grenadelauncher',
})
Q2_RECOVERY_ARMOR_CLASSES = frozenset({'item_armor_combat', 'item_armor_jacket'})
Q2_HEALTH_CLASSES = frozenset({'item_health', 'item_health_large', 'item_health_mega'})


def duel_model(game=games.QW):
    """Return per-game movement, respawn-audio, and item-role settings for pick_spawns.py."""
    if isinstance(game, str):
        game = games.get_game(game)
    if game.name == 'q2':
        return dict(
            game='q2',
            eye=float(game.eye_height),
            body=float(game.body_height),
            walk_speed=float(game.max_speed),              # 300.0 u/s
            respawn_hear_dist=Q2_RESPAWN_HEAR_DIST,        # 1080.0 u (ATTN_IDLE EV_PLAYER_TELEPORT)
            top_armor_class='item_armor_body',
            top_armor_label='BA',
            recovery_armor_label='CA/JA',
            viable_weapon_classes=Q2_VIABLE_WEAPON_CLASSES,
            recovery_armor_classes=Q2_RECOVERY_ARMOR_CLASSES,
            health_classes=Q2_HEALTH_CLASSES,
            rec_weapon_ceiling_s=Q2_DUEL_WEAPON_MAX_S,     # 3.05s (q2duel7)
            rec_armor_ceiling_s=Q2_DUEL_ARMOR_MAX_S,       # 4.36s (q2duel2)
            rec_combo_ceiling_s=Q2_DUEL_COMBO_MAX_S,       # 5.05s (q2duel4)
            rec_weapon_cutoff_s=3.1,
            rec_armor_cutoff_s=4.4,
            rec_combo_cutoff_s=5.1,
            hot_intercept_s=HOT_INTERCEPT_S,               # 1.0s
            trapped_weapon_s=Q2_TRAPPED_WEAPON_S,          # 3.5s
            trapped_armor_s=Q2_TRAPPED_ARMOR_S,            # 4.9s
            trapped_race_intercept_s=TRAPPED_RACE_INTERCEPT_S,  # 1.5s
            stranded_weapon_s=Q2_TRAPPED_WEAPON_S,         # 3.5s
            stranded_armor_s=Q2_TRAPPED_ARMOR_S,           # 4.9s
            stranded_combo_s=Q2_TRAPPED_COMBO_S,           # 5.6s
        )
    return dict(
        game='qw',
        eye=float(game.eye_height),
        body=float(game.body_height),
        walk_speed=float(game.max_speed),                  # 320.0 u/s
        respawn_hear_dist=float(game.sound_hear_dist),     # 1000.0 u (ATTN_NORM)
        top_armor_class='item_armorInv',
        top_armor_label='RA',
        recovery_armor_label='YA/GA',
        viable_weapon_classes=VIABLE_WEAPON_CLASSES,
        recovery_armor_classes=RECOVERY_ARMOR_CLASSES,
        health_classes=frozenset({'item_health'}),
        rec_weapon_ceiling_s=CLASSIC_WEAPON_MAX_S,         # 2.01s
        rec_armor_ceiling_s=CLASSIC_ARMOR_MAX_S,           # 3.43s
        rec_combo_ceiling_s=CLASSIC_COMBO_MAX_S,           # 3.89s
        rec_weapon_cutoff_s=2.1,
        rec_armor_cutoff_s=3.5,
        rec_combo_cutoff_s=4.0,
        hot_intercept_s=HOT_INTERCEPT_S,                   # 1.0s
        trapped_weapon_s=TRAPPED_WEAPON_S,                 # 2.5s
        trapped_armor_s=TRAPPED_ARMOR_S,                   # 4.0s
        trapped_race_intercept_s=TRAPPED_RACE_INTERCEPT_S, # 1.5s
        stranded_weapon_s=TRAPPED_WEAPON_S,                # 2.5s
        stranded_armor_s=TRAPPED_ARMOR_S,                  # 4.0s
        stranded_combo_s=TRAPPED_COMBO_S,                  # 4.5s
    )


def _resolve_game_spec(g):
    """Return `(game_name, GameSpec)` via check.py's `resolve_game`."""
    resolve = g.get('resolve_game')
    if callable(resolve):
        gname, gspec = resolve(g['d'])
    else:
        gname = 'q2' if (g.get('d', {}).get('game') == 'q2') else 'qw'
        gspec = None
    if gspec is None:
        gspec = games.get_game(gname)
    return gname, gspec


def _load_check_env(json_path):
    """Load check.py via exec() into a clean namespace (preserves check.py exec contract)."""
    old_argv = sys.argv
    g = {}
    try:
        sys.argv = ['check.py', str(json_path)]
        check_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'check.py')
        with contextlib.redirect_stdout(io.StringIO()):
            with open(check_path, 'r', encoding='utf-8') as f:
                exec(f.read(), g)
    finally:
        sys.argv = old_argv
    return g


def _is_major_item(it, is_q2=False):
    """Return True when an item uses the full `item_radius` clearance rather than 96u."""
    cls = it[0]
    flags = it[4] if len(it) > 4 else 0
    if cls.startswith('weapon') or cls == 'item_health_mega':
        return True
    if cls.startswith('item_armor'):
        return (cls != 'item_armor_shard') if is_q2 else True
    return (not is_q2) and bool(flags & 2)


def _parse_misc_teleporter(entry, g=None):
    parser = g.get('_parse_misc_teleporter') if g else None
    if callable(parser):
        return parser(entry)
    if isinstance(entry, dict):
        ox, oy, oz = entry['origin'][:3]
        dest = entry['dest']
        dx, dy, dz = dest[:3]
        ang = dest[3] if len(dest) > 3 else entry.get('angle', 0)
        return float(ox), float(oy), float(oz), float(dx), float(dy), float(dz), float(ang)
    tx, ty, tz, dx, dy, dz = entry[:6]
    ang = entry[6] if len(entry) > 6 else 0
    return float(tx), float(ty), float(tz), float(dx), float(dy), float(dz), float(ang)


def _collect_q2_dmspot_pads(d, g=None):
    """Return `(x, y, z)` centers of all Q2 64x64 dmspot pads from teleporters and destinations."""
    pads = []
    fixture_by_index = {fx['index']: fx for fx in d.get('tele_fixtures', ()) if 'index' in fx}
    for tidx, entry in enumerate(d.get('teleports', ())):
        trect, tfloor, dx, dy, dz = entry[0], entry[1], entry[2], entry[3], entry[4]
        fx = fixture_by_index.get(tidx)
        if fx is not None and fx.get('shape', 'wall') == 'wall' and not fx.get('recess'):
            n_axis = 0 if fx['side'].endswith('x') else 1
            n_sign = -1 if fx['side'].startswith('-') else 1
            pad_n = fx['center'][n_axis] - n_sign * 32
            along_n = fx['center'][1 - n_axis]
            tx, ty = (float(pad_n), float(along_n)) if n_axis == 0 else (float(along_n), float(pad_n))
        else:
            tx, ty = (trect[0] + trect[2]) / 2.0, (trect[1] + trect[3]) / 2.0
        pads.append((tx, ty, float(tfloor)))
        pads.append((float(dx), float(dy), float(dz)))
    for entry in d.get('misc_teleporters', ()):
        tx, ty, tz, dx, dy, dz, _ang = _parse_misc_teleporter(entry, g)
        pads.append((tx, ty, tz))
        pads.append((dx, dy, dz))
    return pads


def _tele_push_too_close(d, x, y, z, *, is_q2=False, pad_centers=()):
    """Return True when `(x, y, z)` is within 96u of a teleporter, push pad, Q2 dmspot pad,
    or a Quake 1 teleporter destination's forward exit runway (96u along `angle`)."""
    if any(
        math.dist((x, y), ((t[0][0] + t[0][2]) / 2, (t[0][1] + t[0][3]) / 2)) < 96
        or math.dist((x, y), (t[2], t[3])) < 96
        for t in d.get('teleports', ()) + d.get('pushes', ())
    ):
        return True
    spawn_head = float(games.Q2.standing_height + Q2_SPAWN_Z_OFFSET) if is_q2 else float(games.QW.standing_height)
    for tr in d.get('triggers', ()):
        if tr.get('classname') != 'trigger_push' or 'rect' not in tr:
            continue
        tkeys = tr.get('keys') or {}
        if int(tkeys.get('spawnflags', 0) or 0) & 2048:  # NOT_DEATHMATCH
            continue
        r = tr['rect']
        # push_volume() shafts have no pad: keep spawns 96u off the centre (as for jumppads) and
        # always outside the brush, at any floor the volume passes (plus 96u off dest at its floor).
        if tr['z0'] < z + spawn_head and tr['z1'] > z and (
                math.dist((x, y), ((r[0] + r[2]) / 2, (r[1] + r[3]) / 2)) < 96
                or (r[0] - 32 < x < r[2] + 32 and r[1] - 32 < y < r[3] + 32)):
            return True
        dest = tr.get('dest')
        if (isinstance(dest, (list, tuple)) and len(dest) >= 3
                and float(dest[2]) < z + spawn_head and z < float(dest[2]) + 56.0
                and math.dist((x, y), (float(dest[0]), float(dest[1]))) < 96):
            return True
    if not is_q2:
        for t in d.get('teleports', ()):
            if len(t) < 6:
                continue
            dx, dy, dz, ang = float(t[2]), float(t[3]), float(t[4]), float(t[5])
            if dz < z + 56.0 and z < dz + 56.0:
                rad = math.radians(ang)
                fx, fy = math.cos(rad), math.sin(rad)
                along = (x - dx) * fx + (y - dy) * fy
                perp = abs(-(x - dx) * fy + (y - dy) * fx)
                if -16.0 < along < 128.0 and perp < 32.0:
                    return True
    if is_q2:
        for px, py, pz in pad_centers:
            if abs(z - pz) < 64 and math.dist((x, y), (px, py)) < 96:
                return True
    return False


def _rect_overlaps(a, b, eps=1e-3):
    return (
        a[0] + eps < b[2] and b[0] + eps < a[2]
        and a[1] + eps < b[3] and b[1] + eps < a[3]
    )


def _slope_clips_box(d, box, z_lo, z_hi):
    for sc in d.get('sloped_ceils', ()):
        sr, s_axis, s_sg, s_zlo, s_zhi, s_topz = sc[:6]
        ov_x0, ov_x1 = max(box[0], sr[0]), min(box[2], sr[2])
        ov_y0, ov_y1 = max(box[1], sr[1]), min(box[3], sr[3])
        if ov_x0 >= ov_x1 - 1e-6 or ov_y0 >= ov_y1 - 1e-6:
            continue
        su0, su1 = (sr[0], sr[2]) if s_axis == 'x' else (sr[1], sr[3])
        ov_u0, ov_u1 = (ov_x0, ov_x1) if s_axis == 'x' else (ov_y0, ov_y1)
        run = su1 - su0
        if run <= 1e-6:
            continue
        if s_sg > 0:
            z_min = s_zlo + (s_zhi - s_zlo) * (ov_u0 - su0) / run
        else:
            z_min = s_zlo + (s_zhi - s_zlo) * (su1 - ov_u1) / run
        if s_topz > z_lo + 0.01 and z_min < z_hi - 0.01:
            return True
    return False


def _poly_hits_box(g, poly, box):
    clip_fn = g.get('poly_clip_area')
    if callable(clip_fn):
        pbox = [(box[0], box[1]), (box[2], box[1]), (box[2], box[3]), (box[0], box[3])]
        return clip_fn(pbox, poly) > 1e-6
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return _rect_overlaps(box, (min(xs), min(ys), max(xs), max(ys)))


def _parse_vec3(val):
    if isinstance(val, (list, tuple)) and len(val) >= 3:
        try:
            return (float(val[0]), float(val[1]), float(val[2]))
        except (TypeError, ValueError):
            return None
    if isinstance(val, str):
        parts = val.split()
        if len(parts) >= 3:
            try:
                return (float(parts[0]), float(parts[1]), float(parts[2]))
            except ValueError:
                return None
    return None


def _mover_swept_boxes(d, mv, g=None, *, is_q2=False, head=56.0):
    """Return `[(rect, z0, z1), ...]` covering a mover's authored, resting, and swept travel bounds."""
    mr = mv.get('rect')
    if not mr or len(mr) < 4:
        return []
    x0, y0, x1, y1 = float(mr[0]), float(mr[1]), float(mr[2]), float(mr[3])
    mz0, mz1 = float(mv.get('z0', 0)), float(mv.get('z1', 0))
    sx, sy, sz = x1 - x0, y1 - y0, mz1 - mz0
    cls = mv.get('classname', '')
    mkeys = mv.get('keys') or {}

    if cls == 'func_door_secret' and 'delta1' in mv and 'delta2' in mv:
        d1x, d1y, d1z = (float(v) for v in mv['delta1'])
        d2x, d2y, d2z = (float(v) for v in mv['delta2'])
        mid = (x0 + d1x, y0 + d1y, x1 + d1x, y1 + d1y)
        mlo, mhi = mz0 + d1z, mz1 + d1z
        return [
            ((min(x0, mid[0]), min(y0, mid[1]), max(x1, mid[2]), max(y1, mid[3])),
             min(mz0, mlo), max(mz1, mhi)),
            ((min(mid[0], mid[0] + d2x), min(mid[1], mid[1] + d2y),
              max(mid[2], mid[2] + d2x), max(mid[3], mid[3] + d2y)),
             min(mlo, mlo + d2z), max(mhi, mhi + d2z)),
        ]

    if cls == 'func_train':
        chain = []
        waypoints_raw = mv.get('waypoints')
        if isinstance(waypoints_raw, (list, tuple)) and waypoints_raw:
            for wp in waypoints_raw:
                if isinstance(wp, dict):
                    wo = _parse_vec3(wp.get('origin'))
                    if wo is not None:
                        chain.append((wo, int(wp.get('spawnflags', 0) or 0)))
                else:
                    wo = _parse_vec3(wp)
                    if wo is not None:
                        chain.append((wo, 0))
        else:
            t0 = (mkeys.get('target') or '').strip()
            if t0:
                idx_fn = g.get('_q2_index_path_corners') if g else None
                if callable(idx_fn):
                    pc_by_name = idx_fn(d)
                else:
                    raw_pc = d.get('path_corners')
                    pc_by_name = {}
                    if isinstance(raw_pc, dict):
                        for k, v in raw_pc.items():
                            if isinstance(v, dict):
                                tn = str(k).strip()
                                if tn:
                                    pc_by_name[tn] = v
                    elif isinstance(raw_pc, (list, tuple)):
                        for pc in raw_pc:
                            if isinstance(pc, dict):
                                tn = str(pc.get('targetname') or '').strip()
                                if tn:
                                    pc_by_name[tn] = pc
                seen = set()
                cur = t0
                while cur and cur not in seen:
                    seen.add(cur)
                    pc = pc_by_name.get(cur)
                    if pc is None:
                        break
                    po = _parse_vec3(pc.get('origin'))
                    if po is None:
                        break
                    chain.append((po, int(pc.get('spawnflags', 0) or 0)))
                    nxt = (pc.get('target') or '').strip()
                    if nxt and nxt in seen:
                        p_close = pc_by_name.get(nxt)
                        p_co = _parse_vec3(p_close.get('origin')) if p_close else None
                        if p_co is not None:
                            chain.append((p_co, int(p_close.get('spawnflags', 0) or 0)))
                        break
                    cur = nxt
        if chain:
            boxes = [((x0, y0, x1, y1), mz0, mz1)]
            for wi in range(len(chain) - 1):
                (ax, ay, az), _sf_a = chain[wi]
                (bx, by, bz), sf_b = chain[wi + 1]
                if sf_b & 1:  # PATH_CORNER_TELEPORT
                    boxes.append(((ax, ay, ax + sx, ay + sy), az, az + sz))
                    boxes.append(((bx, by, bx + sx, by + sy), bz, bz + sz))
                    continue
                boxes.append((
                    (min(ax, bx), min(ay, by), max(ax, bx) + sx, max(ay, by) + sy),
                    min(az, bz), max(az, bz) + sz,
                ))
            if len(chain) == 1:
                (ax, ay, az), _ = chain[0]
                boxes.append(((ax, ay, ax + sx, ay + sy), az, az + sz))
            return boxes

    if cls == 'func_door_rotating' and g is not None:
        rot_fn = g.get('_q2_rotated_sweep_aabb')
        pivot = _parse_vec3(mv.get('origin')) or _parse_vec3(mkeys.get('origin'))
        if callable(rot_fn) and pivot is not None:
            sf_int = int(mkeys.get('spawnflags', 0) or 0)
            rot_axis = 'x' if (sf_int & 64) else ('y' if (sf_int & 128) else 'z')
            dist_deg = float(mkeys.get('distance') or 90.0)
            rot_deg = (-dist_deg) if (sf_int & 2) else dist_deg
            swept, bottom, top = rot_fn((x0, y0, x1, y1), mz0, mz1, pivot, rot_axis, rot_deg)
            return [(swept, bottom, top)]

    delta = mv.get('delta')
    if delta and len(delta) >= 3:
        dx, dy, dz = float(delta[0]), float(delta[1]), float(delta[2])
    else:
        dx, dy, dz = 0.0, 0.0, 0.0
    if cls == 'func_plat':
        if not dz:
            h_raw = float(mkeys.get('height') or 0.0)
            lip = float(mkeys.get('lip') or 8.0)
            travel = h_raw if h_raw > 0 else max(0.0, (sz + (2.0 if is_q2 else 0.0)) - lip)
            dz = -travel
        z_top = max(mz1, mz1 + dz)
        if not (mkeys.get('targetname') or '').strip():
            # Untargeted func_plat starts lowered and sweeps up through its shaft;
            # exclude pit + rider headroom [z_low - thickness, z_high + head].
            z_top += float(head)
        return [((x0, y0, x1, y1), min(mz0, mz0 + dz), z_top)]
    if cls in ('func_door', 'func_button') and not (dx or dy or dz):
        raw_ang = mkeys.get('angle', 0)
        try:
            ang_f = float(raw_ang if raw_ang is not None else 0.0)
        except (TypeError, ValueError):
            ang_f = 0.0
        if ang_f == -1.0:
            vx, vy, vz = 0.0, 0.0, 1.0
        elif ang_f == -2.0:
            vx, vy, vz = 0.0, 0.0, -1.0
        else:
            rad = math.radians(ang_f)
            vx, vy, vz = math.cos(rad), math.sin(rad), 0.0
        default_lip = 4.0 if cls == 'func_button' else 8.0
        lip = float(mkeys.get('lip') or default_lip)
        spread = 2.0 if is_q2 else 0.0
        travel = abs(vx) * (sx + spread) + abs(vy) * (sy + spread) + abs(vz) * (sz + spread) - lip
        if travel > 0:
            dx, dy, dz = vx * travel, vy * travel, vz * travel
    swept = (min(x0, x0 + dx), min(y0, y0 + dy), max(x1, x1 + dx), max(y1, y1 + dy))
    return [(swept, min(mz0, mz0 + dz), max(mz1, mz1 + dz))]


def _collect_mp_mover_and_hurt_boxes(g, d, *, is_q2=False):
    """Precompute active MP mover AABBs and trigger_hurt AABBs for candidate spawn filtering."""
    head = float(games.Q2.standing_height) if is_q2 else float(games.QW.standing_height)
    mover_boxes = []
    for mv in d.get('movers', ()):
        mkeys = mv.get('keys') or {}
        sf = int(mkeys.get('spawnflags', 0) or 0)
        if sf & 2048:  # NOT_DEATHMATCH
            continue
        mover_boxes.extend(_mover_swept_boxes(d, mv, g, is_q2=is_q2, head=head))
    hurt_boxes = []
    parse_dmg = g.get('_parse_trigger_hurt_dmg') if g else None
    for tr in d.get('triggers', ()):
        if tr.get('classname', '') != 'trigger_hurt' or 'rect' not in tr:
            continue
        tkeys = tr.get('keys') or {}
        tsf = int(tkeys.get('spawnflags', 0) or 0)
        if tsf & 2048:  # NOT_DEATHMATCH
            continue
        if is_q2 and (tsf & 1):  # Q2 TRIGGER_HURT START_OFF
            continue
        if callable(parse_dmg):
            dmg = parse_dmg(tkeys.get('dmg'))
        else:
            raw_d = tkeys.get('dmg')
            try:
                dmg = float(raw_d) if raw_d not in (None, '') else 5.0
            except (TypeError, ValueError):
                dmg = 5.0
            if dmg == 0.0:
                dmg = 5.0
        if dmg <= 0.0:
            continue
        hr = tr['rect']
        hurt_boxes.append((
            (float(hr[0]), float(hr[1]), float(hr[2]), float(hr[3])),
            float(tr['z0']),
            float(tr['z1']),
        ))
    return mover_boxes, hurt_boxes


def _spawn_blocked_by_mover_or_hurt(x, y, z, mover_boxes, hurt_boxes, *, is_q2=False, margin=8.0):
    """Return True when a candidate spawn's player hull (+ margin) intersects any MP mover or trigger_hurt."""
    spawn_head = float(games.Q2.standing_height + Q2_SPAWN_Z_OFFSET) if is_q2 else float(games.QW.standing_height)
    hull_box = (x - 16.0 - margin, y - 16.0 - margin, x + 16.0 + margin, y + 16.0 + margin)
    pad_box = (x - Q2_DMSPOT_HALF, y - Q2_DMSPOT_HALF, x + Q2_DMSPOT_HALF, y + Q2_DMSPOT_HALF) if is_q2 else None
    for mr, mz0, mz1 in mover_boxes:
        if mz0 + 1e-3 < z + spawn_head and z + 1e-3 < mz1 and _rect_overlaps(hull_box, mr):
            return True
        if pad_box is not None and mz0 + 1e-3 < z + Q2_DMSPOT_HEIGHT and z + 1e-3 < mz1 and _rect_overlaps(pad_box, mr):
            return True
    zpad = 2.0 + 1e-3
    for hr, hz0, hz1 in hurt_boxes:
        if hz0 - zpad < z + spawn_head and z < hz1 + zpad and _rect_overlaps(hull_box, hr):
            return True
    return False


def _q2_spawn_clearance_ok(g, i, j, x, y, z, pad_centers=()):
    """Verify Q2 66u spawn headroom (+10u PutClientInServer offset) and 64x64 dmspot clearance."""
    d = g['d']
    C = g['C']
    NX, NY = g['NX'], g['NY']
    cols = g['cols']
    air = g['AIR']
    player_air = g.get('PLAYER_AIR', air)
    spawn_head = int(games.Q2.standing_height) + int(g.get('Q2_SPAWN_Z_OFFSET', Q2_SPAWN_Z_OFFSET))

    # 1. Q2 66u spawn headroom over the 32x32 player footprint [x-16, x+16] x [y-16, y+16]
    h_cells = max(1, int(round(16 / C)))
    for di in range(-h_cells, h_cells):
        for dj in range(-h_cells, h_cells):
            ci, cj = i + di, j + dj
            if not (0 <= ci < NX and 0 <= cj < NY):
                return False
            if not any(a == z and b - a >= spawn_head for a, b in player_air[ci][cj]):
                return False

    # 2. Q2 64x64 dmspot floor-pad footprint ([x-32, x+32] x [y-32, y+32], [z, z+8]):
    #    must sit on real solid flat floor in cols/AIR (not a clip-only bridge over a gap).
    p_cells = max(1, int(round(Q2_DMSPOT_HALF / C)))
    for di in range(-p_cells, p_cells):
        for dj in range(-p_cells, p_cells):
            ci, cj = i + di, j + dj
            if not (0 <= ci < NX and 0 <= cj < NY):
                return False
            if not any(b == z and m in (None, 'ledge') for _a, b, m in cols[ci][cj]):
                return False
            if not any(a == z and b - a >= Q2_DMSPOT_HEIGHT for a, b in air[ci][cj]):
                return False

    stand_box = (x - 16.0, y - 16.0, x + 16.0, y + 16.0)
    pad_box = (x - Q2_DMSPOT_HALF, y - Q2_DMSPOT_HALF, x + Q2_DMSPOT_HALF, y + Q2_DMSPOT_HALF)

    if _slope_clips_box(d, stand_box, z, z + spawn_head) or _slope_clips_box(d, pad_box, z, z + Q2_DMSPOT_HEIGHT):
        return False

    for p_entry in d.get('prisms', ()):
        pts, pz0, pz1 = p_entry[0], p_entry[1], p_entry[2]
        if pz0 + 1e-3 < z + spawn_head and z + 1e-3 < pz1 and _poly_hits_box(g, pts, stand_box):
            return False
        if pz0 + 1e-3 < z + Q2_DMSPOT_HEIGHT and z + 1e-3 < pz1 and _poly_hits_box(g, pts, pad_box):
            return False

    for entry in d.get('ramps', ()):
        if not isinstance(entry, (list, tuple)) or len(entry) < 5:
            continue
        rr = entry[0]
        rz0, rz1 = min(float(entry[3]), float(entry[4])), max(float(entry[3]), float(entry[4]))
        if rz0 + 1e-3 < z + Q2_DMSPOT_HEIGHT and z + 1e-3 < rz1 and _rect_overlaps(pad_box, rr):
            return False
        if rz0 + 1e-3 < z + spawn_head and z + 1e-3 < rz1 and _rect_overlaps(stand_box, rr):
            return False

    for dr in d.get('diag_ramps', ()):
        if len(dr) < 7:
            continue
        ax0, ay0, ax1, ay1, w = (float(v) for v in dr[:5])
        rz0, rz1 = min(float(dr[5]), float(dr[6])), max(float(dr[5]), float(dr[6]))
        if not (rz0 + 1e-3 < z + spawn_head and z + 1e-3 < rz1):
            continue
        length = math.hypot(ax1 - ax0, ay1 - ay0)
        if length <= 1e-6:
            continue
        fx, fy = (ax1 - ax0) / length, (ay1 - ay0) / length
        lx, ly = -fy * (w / 2.0), fx * (w / 2.0)
        poly = [
            (ax0 - lx, ay0 - ly),
            (ax1 - lx, ay1 - ly),
            (ax1 + lx, ay1 + ly),
            (ax0 + lx, ay0 + ly),
        ]
        if rz0 + 1e-3 < z + Q2_DMSPOT_HEIGHT and _poly_hits_box(g, poly, pad_box):
            return False
        if _poly_hits_box(g, poly, stand_box):
            return False

    for mv in d.get('movers', ()):
        mkeys = mv.get('keys') or {}
        if int(mkeys.get('spawnflags', 0) or 0) & 2048:
            continue
        for mr, mz0, mz1 in _mover_swept_boxes(d, mv, g, is_q2=True, head=float(games.Q2.standing_height)):
            if mz0 + 1e-3 < z + Q2_DMSPOT_HEIGHT and z + 1e-3 < mz1 and _rect_overlaps(pad_box, mr):
                return False
            if mz0 + 1e-3 < z + spawn_head and z + 1e-3 < mz1 and _rect_overlaps(stand_box, mr):
                return False

    for px, py, pz in pad_centers:
        if (abs(x - px) < 2.0 * Q2_DMSPOT_HALF - 1e-6
                and abs(y - py) < 2.0 * Q2_DMSPOT_HALF - 1e-6
                and abs(z - pz) < Q2_DMSPOT_HEIGHT - 1e-6):
            return False

    return True


def _build_candidates(g, item_radius, *, sort_candidates=False):
    """Collect dry, level, obstacle-free candidate spawn spots from check.py globals."""
    d = g['d']
    C = g['C']
    XMIN, YMIN = g['XMIN'], g['YMIN']
    cols = g['cols']
    water_nodes = g['water_nodes']
    gname, _gspec = _resolve_game_spec(g)
    is_q2 = (gname == 'q2')
    reach = g['bfs'](g['snodes'][0], step=18)
    items_ = d['items']
    theme = d['theme']
    pad_centers = _collect_q2_dmspot_pads(d, g) if is_q2 else ()
    mover_boxes, hurt_boxes = _collect_mp_mover_and_hurt_boxes(g, d, is_q2=is_q2)

    def mat_under(i, j, z):
        return next((m for a, b, m in cols[i][j] if b == z), None)

    cand = []
    nodes_iter = sorted(reach) if sort_candidates else reach
    for (i, j, z) in nodes_iter:
        if i % 2 or j % 2:
            continue
        ok = all(
            (i + di, j + dj, z) in reach
            and (i + di, j + dj, z) not in water_nodes
            and mat_under(i + di, j + dj, z) in (None, 'ledge')
            for di in (-2, -1, 0, 1)
            for dj in (-2, -1, 0, 1)
        )
        if not ok:
            continue
        x, y = XMIN + i * C, YMIN + j * C
        if is_q2 and not _q2_spawn_clearance_ok(g, i, j, x, y, z, pad_centers):
            continue
        if _spawn_blocked_by_mover_or_hurt(x, y, z, mover_boxes, hurt_boxes, is_q2=is_q2):
            continue
        if any(
            math.dist((x, y), it[1:3]) < (item_radius if _is_major_item(it, is_q2=is_q2) else 96)
            and abs(it[3] - z) < 64
            for it in items_
        ):
            continue
        if _tele_push_too_close(d, x, y, z, is_q2=is_q2, pad_centers=pad_centers):
            continue
        cand.append((x, y, z, theme[i][j] or 'passage', (i, j, z)))
    return cand, reach


def _los_fn(g):
    solid_at = g['solid_at']

    def los(a, b, eye_a=46, eye_b=46):
        xa, ya, za = a[0], a[1], a[2] + eye_a
        xb, yb, zb = b[0], b[1], b[2] + eye_b
        n = int(math.dist((xa, ya, za), (xb, yb, zb)) // 4)
        if n <= 1:
            return True
        return all(
            not solid_at(xa + (xb - xa) * t / n, ya + (yb - ya) * t / n, za + (zb - za) * t / n)
            for t in range(1, n)
        )

    return los


def _openness(g, p):
    solid_at = g['solid_at']
    best, ang = -1, 0
    for a in range(0, 360, 45):
        r = 0
        ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
        while r < 800 and not solid_at(p[0] + ca * r, p[1] + sa * r, p[2] + 46):
            r += 16
        if r > best:
            best, ang = r, a
    return ang


def _build_weighted_graph(g, reach):
    """Build directed & reversed weighted floor adjacency over check.py's reachable grid."""
    C = g['C']
    neighbours = g['neighbours']
    fwd = {u: [] for u in reach}
    rev = {u: [] for u in reach}
    for u in reach:
        ui, uj, uz = u
        nbs = list(neighbours(u))
        nb_set = set(nbs)
        # Add 8-way flat diagonals when both cardinal sides are passable (matching routes.py)
        for di, dj in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            m = (ui + di, uj + dj, uz)
            if m in reach and (ui + di, uj, uz) in nb_set and (ui, uj + dj, uz) in nb_set:
                nbs.append(m)
        for v in nbs:
            if v not in reach:
                continue
            di, dj = v[0] - ui, v[1] - uj
            if abs(di) > 4 or abs(dj) > 4:
                w = TELE_COST
            else:
                w = C * math.hypot(di, dj) + abs(v[2] - uz) * 0.5
            fwd[u].append((v, w))
            rev[v].append((u, w))
    return fwd, rev


def _dijkstra(adj, start):
    dist = {start: 0.0}
    pq = [(0.0, start)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, 1e18):
            continue
        for v, w in adj.get(u, ()):
            nd = d + w
            if nd < dist.get(v, 1e18):
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist


def _snap_item_node(g, reach, it):
    """Map a generator JSON item tuple (cls, x, y, z, flags) to its nearest reachable floor node."""
    C, XMIN, YMIN = g['C'], g['XMIN'], g['YMIN']
    ix, iy, iz = float(it[1]), float(it[2]), float(it[3])
    ci = int(round((ix - XMIN) / C))
    cj = int(round((iy - YMIN) / C))
    best = None
    for di in range(-3, 4):
        for dj in range(-3, 4):
            for n in ((ci + di, cj + dj, z) for z in range(int(iz) - 64, int(iz) + 33, 8)):
                if n in reach:
                    score = (math.hypot(di, dj), abs(n[2] - iz))
                    if best is None or score < best[0]:
                        best = (score, n)
    if best is not None:
        return best[1]
    # Fallback: closest reachable node within 64u XY and 96u Z
    for n in reach:
        nx = XMIN + n[0] * C
        ny = YMIN + n[1] * C
        if abs(nx - ix) <= 64 and abs(ny - iy) <= 64 and -96 <= n[2] - iz <= 32:
            score = (math.hypot(nx - ix, ny - iy), abs(n[2] - iz))
            if best is None or score < best[0]:
                best = (score, n)
    return best[1] if best is not None else None


def _item_label(cls, flags=0, game='qw'):
    gname = game.name if hasattr(game, 'name') else str(game).strip().lower()
    if gname in ('q2', 'quake2'):
        if cls in games.Q2.item_kinds:
            return games.Q2.item_kinds[cls]
        if cls in games.Q2.ctf_items:
            return games.Q2.ctf_items[cls].label
        return cls
    if cls == 'item_armorInv':
        return 'RA'
    if cls == 'item_armor2':
        return 'YA'
    if cls == 'item_armor1':
        return 'GA'
    if cls == 'item_health':
        return 'H15' if (flags & 1) else ('MH' if (flags & 2) else 'H25')
    short = {
        'weapon_rocketlauncher': 'RL',
        'weapon_lightning': 'LG',
        'weapon_grenadelauncher': 'GL',
        'weapon_supernailgun': 'SNG',
        'weapon_supershotgun': 'SSG',
    }
    return short.get(cls, cls)


def _evaluate_duel_candidates(g, cand, reach, los):
    """Compute per-candidate duel vulnerability and recovery metrics on check.py's grid."""
    gname, gspec = _resolve_game_spec(g)
    dmodel = duel_model(gspec)
    is_q2 = (gname == 'q2')
    walk_speed = dmodel['walk_speed']
    respawn_hear_dist = dmodel['respawn_hear_dist']
    eye_h = dmodel['eye']
    body_h = dmodel['body']
    top_armor_cls = dmodel['top_armor_class']
    viable_weapon_classes = dmodel['viable_weapon_classes']
    recovery_armor_classes = dmodel['recovery_armor_classes']
    health_classes = dmodel['health_classes']

    fwd, rev = _build_weighted_graph(g, reach)
    items_ = g['d']['items']
    C, XMIN, YMIN = g['C'], g['XMIN'], g['YMIN']

    # Classify items and snap to reachable nodes
    ra_items, mh_items, weap_items, armor_items, health_items = [], [], [], [], []
    for idx, it in enumerate(items_):
        cls, ix, iy, iz = it[0], it[1], it[2], it[3]
        flags = it[4] if len(it) > 4 else 0
        if flags & 2048:
            continue
        node = _snap_item_node(g, reach, it)
        if node is None:
            continue
        pos = (XMIN + node[0] * C, YMIN + node[1] * C, node[2])
        rec = dict(idx=idx, cls=cls, label=_item_label(cls, flags, game=gname), node=node, pos=pos)
        if cls == top_armor_cls:
            ra_items.append(rec)
        elif (cls == 'item_health_mega') if is_q2 else (cls == 'item_health' and (flags & 2) and not (flags & 1)):
            mh_items.append(rec)
        if cls in viable_weapon_classes:
            weap_items.append(rec)
        if cls in recovery_armor_classes:
            armor_items.append(rec)
        if cls in health_classes:
            health_items.append(rec)

    ctrl_items = ra_items + mh_items
    # Forward Dijkstra from top armor (RA/BA) and MH (interception times to candidates & recovery items)
    ctrl_fwd = {r['idx']: _dijkstra(fwd, r['node']) for r in ctrl_items}
    # Reverse Dijkstra from every viable weapon, recovery armor, and health (candidate -> item times)
    weap_rev = {r['idx']: _dijkstra(rev, r['node']) for r in weap_items}
    armor_rev = {r['idx']: _dijkstra(rev, r['node']) for r in armor_items}
    health_rev = {r['idx']: _dijkstra(rev, r['node']) for r in health_items}

    # Forward Dijkstra between viable weapons and recovery armors (for weapon + armor combo time)
    weap_to_best_armor = {}
    if weap_items and armor_items:
        for w in weap_items:
            wf = _dijkstra(fwd, w['node'])
            arr = [wf[a['node']] / walk_speed for a in armor_items if a['node'] in wf]
            weap_to_best_armor[w['idx']] = min(arr) if arr else None
    armor_to_best_weap = {}
    if weap_items and armor_items:
        for a in armor_items:
            af = _dijkstra(fwd, a['node'])
            arr = [af[w['node']] / walk_speed for w in weap_items if w['node'] in af]
            armor_to_best_weap[a['idx']] = min(arr) if arr else None

    # Controller arrival times at each viable weapon (for weapon-race margin)
    ctrl_to_weap = {}
    for w in weap_items:
        arr = [ctrl_fwd[c['idx']][w['node']] / walk_speed
               for c in ctrl_items if w['node'] in ctrl_fwd[c['idx']]]
        ctrl_to_weap[w['idx']] = min(arr) if arr else None

    has_weap = bool(weap_items)
    has_armor = bool(armor_items)
    has_combo = has_weap and has_armor

    metrics = []
    for c in cand:
        cpos = c[:3]
        cnode = c[4]
        d_ra = min((math.dist(cpos, r['pos']) for r in ra_items), default=None)
        d_mh = min((math.dist(cpos, r['pos']) for r in mh_items), default=None)
        los_ra = any(math.dist(cpos, r['pos']) <= 1200.0 and los(r['pos'], cpos, eye_h, body_h) for r in ra_items)
        los_mh = any(math.dist(cpos, r['pos']) <= 1200.0 and los(r['pos'], cpos, eye_h, body_h) for r in mh_items)

        int_ra = min((ctrl_fwd[r['idx']][cnode] / walk_speed for r in ra_items if cnode in ctrl_fwd[r['idx']]), default=None)
        int_mh = min((ctrl_fwd[r['idx']][cnode] / walk_speed for r in mh_items if cnode in ctrl_fwd[r['idx']]), default=None)
        int_vals = [t for t in (int_ra, int_mh) if t is not None]
        int_min = min(int_vals) if int_vals else None

        # Nearest viable weapon & race margin
        best_w = None
        for w in weap_items:
            if cnode in weap_rev[w['idx']]:
                t_w = weap_rev[w['idx']][cnode] / walk_speed
                if best_w is None or t_w < best_w[0]:
                    best_w = (t_w, w)
        if best_w is not None:
            rec_w_s, w_obj = best_w
            rec_w_lbl = w_obj['label']
            cw = ctrl_to_weap[w_obj['idx']]
            w_margin = (cw - rec_w_s) if cw is not None else None
        else:
            rec_w_s, rec_w_lbl, w_margin = None, None, None

        # Nearest recovery armor (YA/GA in QW, CA/JA in Q2)
        best_a = None
        for a in armor_items:
            if cnode in armor_rev[a['idx']]:
                t_a = armor_rev[a['idx']][cnode] / walk_speed
                if best_a is None or t_a < best_a[0]:
                    best_a = (t_a, a['label'])
        rec_a_s, rec_a_lbl = best_a if best_a is not None else (None, None)

        # Combined viable weapon + recovery armor time (in either order)
        combo_s = None
        for w in weap_items:
            wt = weap_to_best_armor.get(w['idx'])
            if wt is not None and cnode in weap_rev[w['idx']]:
                tot = weap_rev[w['idx']][cnode] / walk_speed + wt
                if combo_s is None or tot < combo_s:
                    combo_s = tot
        for a in armor_items:
            at = armor_to_best_weap.get(a['idx'])
            if at is not None and cnode in armor_rev[a['idx']]:
                tot = armor_rev[a['idx']][cnode] / walk_speed + at
                if combo_s is None or tot < combo_s:
                    combo_s = tot

        # Nearest health
        best_h = None
        for h in health_items:
            if cnode in health_rev[h['idx']]:
                t_h = health_rev[h['idx']][cnode] / walk_speed
                if best_h is None or t_h < best_h[0]:
                    best_h = (t_h, h['label'])
        rec_h_s, rec_h_lbl = best_h if best_h is not None else (None, None)

        missing_weap = has_weap and rec_w_s is None
        missing_armor = has_armor and rec_a_s is None
        missing_combo = has_combo and combo_s is None

        hot = bool(los_ra or los_mh or (int_min is not None and int_min < dmodel['hot_intercept_s']))
        stranded = bool(
            missing_armor or missing_weap or missing_combo
            or (rec_a_s is not None and rec_a_s > dmodel['stranded_armor_s'])
            or (rec_w_s is not None and rec_w_s > dmodel['stranded_weapon_s'])
            or (combo_s is not None and combo_s > dmodel['stranded_combo_s'])
        )
        trapped = bool(
            missing_armor or missing_weap
            or (rec_a_s is not None and rec_a_s > dmodel['trapped_armor_s'])
            or (rec_w_s is not None and rec_w_s > dmodel['trapped_weapon_s'])
            or (w_margin is not None and w_margin < 0.0
                and int_min is not None and int_min < dmodel['trapped_race_intercept_s'])
        )

        # Scalar individual quality score (higher = healthier duel spawn).
        # Direct control LOS and hot-spawn pressure are soft penalties (the five classics
        # have 0-3 RA/MH LOS spawns and 1-3 hot spawns), while slow armor and weapon+armor
        # recovery carry stronger weight because those separate dm4 from the classics.
        score = 0.0
        if los_ra or los_mh:
            score -= 1.5
        if int_min is not None:
            if int_min < 0.5:
                score -= 3.0
            elif int_min < dmodel['hot_intercept_s']:
                score -= 1.0
            elif 1.5 <= int_min <= 3.5:
                score += 1.5
            elif int_min > 3.5:
                score += 0.75
        if rec_w_s is not None:
            score += max(-5.0, 2.0 - rec_w_s) * 1.5
        elif missing_weap:
            score -= 7.5
        if w_margin is not None:
            score += 1.5 if w_margin > 0.3 else (-1.5 if w_margin < 0.0 else 0.5)
        if rec_a_s is not None:
            score += max(-6.0, 3.0 - rec_a_s) * 1.5
        elif missing_armor:
            score -= 9.0
        if combo_s is not None:
            score += max(-6.0, 3.8 - combo_s) * 1.2
        elif missing_combo:
            score -= 7.2
        if d_ra is not None and d_ra > respawn_hear_dist:
            score += 0.35

        metrics.append(dict(
            dist_ra_3d=round(d_ra, 1) if d_ra is not None else None,
            dist_mh_3d=round(d_mh, 1) if d_mh is not None else None,
            los_ra=los_ra,
            los_mh=los_mh,
            intercept_ra_s=round(int_ra, 2) if int_ra is not None else None,
            intercept_mh_s=round(int_mh, 2) if int_mh is not None else None,
            intercept_min_s=round(int_min, 2) if int_min is not None else None,
            rec_weapon=rec_w_lbl,
            rec_weapon_s=round(rec_w_s, 2) if rec_w_s is not None else None,
            weapon_race_margin_s=round(w_margin, 2) if w_margin is not None else None,
            rec_armor=rec_a_lbl,
            rec_armor_s=round(rec_a_s, 2) if rec_a_s is not None else None,
            weapon_plus_armor_s=round(combo_s, 2) if combo_s is not None else None,
            rec_health=rec_h_lbl,
            rec_health_s=round(rec_h_s, 2) if rec_h_s is not None else None,
            hot=hot,
            stranded=stranded,
            trapped=trapped,
            score=round(score, 3),
        ))
    return metrics, dict(has_weapon=has_weap, has_armor=has_armor)


def _empty_duel_summary(count, *, dropped_unreachable_recovery=0, recovery_warnings=None):
    return dict(
        target_count=count,
        selected_count=0,
        zones_hit=0,
        min_spacing_3d=0.0,
        direct_los_ctrl=0,
        hot_spawns=0,
        stranded_recovery=0,
        trapped_recovery=0,
        dropped_unreachable_recovery=dropped_unreachable_recovery,
        audible_from_ra=0,
        safe_weapon_race=0,
        intercept_min_s=None,
        rec_weapon_max_s=None,
        rec_armor_max_s=None,
        weapon_plus_armor_max_s=None,
        recovery_warnings=list(recovery_warnings or ()),
    )


def solve_spawns(json_path, *, mode='max', count=7, min_dist=None, item_radius=None, seeds=600):
    """Solve spawn placement on a generator JSON in 'max' or 'duel' mode."""
    if mode not in ('max', 'duel'):
        raise ValueError(f'Unknown mode: {mode!r}')
    if mode == 'duel' and count < 1:
        raise ValueError('--count must be >= 1')

    g = _load_check_env(json_path)
    gname, gspec = _resolve_game_spec(g)
    dmodel = duel_model(gspec)
    respawn_hear_dist = dmodel['respawn_hear_dist']
    rec_arm_label = dmodel['recovery_armor_label']
    if item_radius is None:
        item_radius = int(os.environ.get('ITEMR', 192))
    if min_dist is None:
        default_mind = 320 if mode == 'duel' else 224
        min_dist = int(os.environ.get('MIND', default_mind))

    cand, reach = _build_candidates(g, item_radius, sort_candidates=(mode == 'duel'))
    los = _los_fn(g)
    n = len(cand)
    if n == 0:
        if mode == 'duel':
            return dict(
                mode='duel',
                game=gname,
                walk_speed=dmodel['walk_speed'],
                respawn_hear_dist=respawn_hear_dist,
                count=0,
                candidates=0,
                spawns=[],
                summary=_empty_duel_summary(count),
            )
        return dict(mode=mode, game=gname, count=0, candidates=0, spawns=[], metrics_summary={})

    if mode == 'max':
        conf = [set() for _ in range(n)]
        for a_, b_ in itertools.combinations(range(n), 2):
            if math.dist(cand[a_][:3], cand[b_][:3]) < min_dist or los(cand[a_], cand[b_]):
                conf[a_].add(b_)
                conf[b_].add(a_)
        best = None
        for seed in range(seeds):
            rnd = random.Random(seed)
            alive = set(range(n))
            sel = []
            while alive:
                m = min(len(conf[v] & alive) for v in alive)
                pool = [v for v in alive if len(conf[v] & alive) <= m + 1]
                v = rnd.choice(pool)
                sel.append(v)
                alive -= conf[v] | {v}
            zones_hit = len({cand[v][3] for v in sel})
            dmin = (min(math.dist(cand[a_][:3], cand[b_][:3]) for a_, b_ in itertools.combinations(sel, 2))
                    if len(sel) >= 2 else 0.0)
            key = (len(sel), zones_hit, dmin)
            if best is None or key > best[0]:
                best = (key, sel)
        sel = best[1]
        spawns_out = [
            dict(x=int(cand[v][0]), y=int(cand[v][1]), z=cand[v][2],
                 angle=_openness(g, cand[v]), zone=cand[v][3])
            for v in sel
        ]
        return dict(
            mode='max',
            game=gname,
            best_key=best[0],
            count=len(sel),
            candidates=n,
            spawns=spawns_out,
        )

    # Duel mode: use 64u stride when plenty of candidates exist, and evaluate pairwise LOS
    # lazily with memoization so duel solving stays fast (<2s) even on large arenas.
    cand_64 = [c for c in cand if c[4][0] % 4 == 0 and c[4][1] % 4 == 0]
    if len(cand_64) >= max(48, count * 8):
        cand = cand_64
        n = len(cand)

    cmetrics, avail = _evaluate_duel_candidates(g, cand, reach, los)

    # Drop candidates that cannot walk to any viable weapon or recovery armor present on the
    # map (e.g. one-way pits) so the solver never picks trapped spots just to reach --count.
    keep = [
        i for i, cm in enumerate(cmetrics)
        if not ((avail['has_weapon'] and cm['rec_weapon_s'] is None)
                or (avail['has_armor'] and cm['rec_armor_s'] is None))
    ]
    dropped_unreachable = n - len(keep)
    if dropped_unreachable:
        cand = [cand[i] for i in keep]
        cmetrics = [cmetrics[i] for i in keep]
        n = len(cand)
        if n == 0:
            if avail['has_weapon'] and avail['has_armor']:
                req = f'both a viable weapon and {rec_arm_label}'
            elif avail['has_weapon']:
                req = 'a viable weapon'
            else:
                req = rec_arm_label
            return dict(
                mode='duel',
                game=gname,
                walk_speed=dmodel['walk_speed'],
                respawn_hear_dist=respawn_hear_dist,
                count=0,
                candidates=0,
                spawns=[],
                summary=_empty_duel_summary(
                    count,
                    dropped_unreachable_recovery=dropped_unreachable,
                    recovery_warnings=[
                        f'none of {dropped_unreachable} candidate(s) can walk to {req}'
                    ],
                ),
            )

    conflict_cache = {}

    def conflicts(a_, b_):
        if a_ == b_:
            return True
        pair = (a_, b_) if a_ < b_ else (b_, a_)
        res = conflict_cache.get(pair)
        if res is None:
            res = (math.dist(cand[a_][:3], cand[b_][:3]) < min_dist) or los(cand[a_], cand[b_])
            conflict_cache[pair] = res
        return res

    def compatible(v, chosen):
        return all(not conflicts(v, u) for u in chosen)

    def _set_key(sel):
        k = len(sel)
        stranded_cnt = sum(1 for v in sel if cmetrics[v]['stranded'])
        hot_cnt = sum(1 for v in sel if cmetrics[v]['hot'])
        zones_hit = len({cand[v][3] for v in sel})
        z_levels = len({round(cand[v][2] / 64.0) for v in sel})
        arm_vals = [cmetrics[v]['rec_armor_s'] for v in sel if cmetrics[v]['rec_armor_s'] is not None]
        combo_vals = [cmetrics[v]['weapon_plus_armor_s'] for v in sel if cmetrics[v]['weapon_plus_armor_s'] is not None]
        weap_vals = [cmetrics[v]['rec_weapon_s'] for v in sel if cmetrics[v]['rec_weapon_s'] is not None]
        worst_arm = max(arm_vals) if arm_vals else 0.0
        worst_combo = max(combo_vals) if combo_vals else 0.0
        worst_weap = max(weap_vals) if weap_vals else 0.0
        # Excess above per-game duel ceilings (QW: 3.43/3.89/2.01s -> 3.5/4.0/2.1s;
        # Q2: 4.36/5.05/3.05s -> 4.4/5.1/3.1s)
        rec_ceiling_excess = (
            max(0.0, worst_arm - dmodel['rec_armor_cutoff_s'])
            + max(0.0, worst_combo - dmodel['rec_combo_cutoff_s'])
            + max(0.0, worst_weap - dmodel['rec_weapon_cutoff_s'])
        )
        safe_races = sum(
            1 for v in sel
            if cmetrics[v]['weapon_race_margin_s'] is not None and cmetrics[v]['weapon_race_margin_s'] > 0.0
        )
        dmin = (min(math.dist(cand[a_][:3], cand[b_][:3]) for a_, b_ in itertools.combinations(sel, 2))
                if k >= 2 else 0.0)
        mean_score = sum(cmetrics[v]['score'] for v in sel) / max(1, k)
        # Classics have 1-3 hot spawns (dapak12 1, ztndm3/naked4 2, aerowalk/naked3 3)
        # and 43%-83% winning weapon races; allow up to 3 hot spawns without penalty.
        hot_excess = max(0, hot_cnt - 3)
        min_safe_target = max(1, (k + 1) // 2)
        rec_bonus = -0.6 * worst_arm - 0.5 * worst_combo
        return (
            k,                               # reach requested duel target count (capped at count)
            -stranded_cnt,                   # avoid spawns stranded beyond classic recovery ceilings
            -hot_excess,                     # allow 1-3 hot spawns (classics have 1-3)
            -round(rec_ceiling_excess, 2),   # keep worst-case armor / weapon+armor within classic ceilings
            zones_hit,                       # spread across distinct zones
            z_levels,                        # spread across height tiers
            min(safe_races, min_safe_target),  # at least half beating RA/MH to nearest viable weapon
            round(mean_score + rec_bonus + min(dmin, 800.0) / 200.0, 4),
            round(dmin, 2),
        )

    ranked = sorted(range(n), key=lambda v: -cmetrics[v]['score'])
    duel_seeds = min(seeds, 250)
    best = None
    for seed in range(duel_seeds):
        rnd = random.Random(seed)
        sel = []
        pool = list(ranked)
        while pool and len(sel) < count:
            if seed % 3 == 0:
                # Quality + separation + zone-diversity biased pick
                used_zones = {cand[u][3] for u in sel}
                scored = []
                for v in pool:
                    sep = (min(math.dist(cand[v][:3], cand[u][:3]) for u in sel)
                           if sel else 0.0)
                    zone_bonus = 1.5 if cand[v][3] not in used_zones else 0.0
                    scored.append((cmetrics[v]['score'] + zone_bonus + min(sep, 900.0) / 300.0, v))
                scored.sort(reverse=True)
                top = [v for _, v in scored[:min(8, len(scored))]]
                v = rnd.choice(top)
            elif seed % 3 == 1:
                # Top quality pool with light randomization
                top = pool[:min(12, len(pool))]
                v = rnd.choice(top)
            else:
                # Broad randomized pick to discover independent sets in tighter layouts
                v = rnd.choice(pool)
            sel.append(v)
            pool = [u for u in pool if u != v and not conflicts(u, v)]

        key = _set_key(sel)
        if best is None or key > best[0]:
            best = (key, sel)

    # Local 1-swap polish on the best set (bounded top-120 candidate check for speed)
    sel = list(best[1])
    best_key = best[0]
    polish_pool = ranked[:min(120, n)]
    for _pass in range(3):
        improved = False
        for pos_idx in range(len(sel)):
            others = sel[:pos_idx] + sel[pos_idx + 1:]
            for v in polish_pool:
                if v == sel[pos_idx] or v in others:
                    continue
                if not compatible(v, others):
                    continue
                trial = others + [v]
                tkey = _set_key(trial)
                if tkey > best_key:
                    sel = trial
                    best_key = tkey
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break

    spawns_out = []
    for idx, v in enumerate(sel):
        cm = cmetrics[v]
        spawns_out.append(dict(
            id=f'S{idx}',
            x=int(cand[v][0]),
            y=int(cand[v][1]),
            z=cand[v][2],
            angle=_openness(g, cand[v]),
            zone=cand[v][3],
            duel=cm,
        ))

    dmin = (round(min(math.dist((a['x'], a['y'], a['z']), (b['x'], b['y'], b['z']))
                      for a, b in itertools.combinations(spawns_out, 2)), 1)
            if len(spawns_out) >= 2 else 0.0)
    int_vals = [s['duel']['intercept_min_s'] for s in spawns_out if s['duel']['intercept_min_s'] is not None]
    rw_vals = [s['duel']['rec_weapon_s'] for s in spawns_out if s['duel']['rec_weapon_s'] is not None]
    ra_vals = [s['duel']['rec_armor_s'] for s in spawns_out if s['duel']['rec_armor_s'] is not None]
    combo_vals = [s['duel']['weapon_plus_armor_s'] for s in spawns_out if s['duel']['weapon_plus_armor_s'] is not None]
    rec_weapon_max_s = max(rw_vals) if rw_vals else None
    rec_armor_max_s = max(ra_vals) if ra_vals else None
    weapon_plus_armor_max_s = max(combo_vals) if combo_vals else None
    unreach_w = sum(1 for s in spawns_out if avail['has_weapon'] and s['duel']['rec_weapon_s'] is None)
    unreach_a = sum(1 for s in spawns_out if avail['has_armor'] and s['duel']['rec_armor_s'] is None)
    unreach_c = sum(
        1 for s in spawns_out
        if avail['has_weapon'] and avail['has_armor']
        and s['duel']['weapon_plus_armor_s'] is None
    )
    rec_w_ceil = dmodel['rec_weapon_ceiling_s']
    rec_a_ceil = dmodel['rec_armor_ceiling_s']
    rec_c_ceil = dmodel['rec_combo_ceiling_s']
    recovery_warnings = []
    if unreach_w:
        recovery_warnings.append(f'weapon unreachable ({unreach_w} spawn{"s" if unreach_w != 1 else ""})')
    if rec_weapon_max_s is not None and rec_weapon_max_s > rec_w_ceil:
        recovery_warnings.append(
            f'weapon {rec_weapon_max_s:.2f}s > {rec_w_ceil:.2f}s'
        )
    if unreach_a:
        recovery_warnings.append(f'armor unreachable ({unreach_a} spawn{"s" if unreach_a != 1 else ""})')
    if rec_armor_max_s is not None and rec_armor_max_s > rec_a_ceil:
        recovery_warnings.append(
            f'armor {rec_armor_max_s:.2f}s > {rec_a_ceil:.2f}s'
        )
    if unreach_c:
        recovery_warnings.append(f'weapon+armor unreachable ({unreach_c} spawn{"s" if unreach_c != 1 else ""})')
    if weapon_plus_armor_max_s is not None and weapon_plus_armor_max_s > rec_c_ceil:
        recovery_warnings.append(
            f'weapon+armor {weapon_plus_armor_max_s:.2f}s > {rec_c_ceil:.2f}s'
        )
    summary = dict(
        target_count=count,
        selected_count=len(spawns_out),
        zones_hit=len({s['zone'] for s in spawns_out}),
        min_spacing_3d=dmin,
        direct_los_ctrl=sum(1 for s in spawns_out if s['duel']['los_ra'] or s['duel']['los_mh']),
        hot_spawns=sum(1 for s in spawns_out if s['duel']['hot']),
        stranded_recovery=sum(1 for s in spawns_out if s['duel']['stranded']),
        trapped_recovery=sum(1 for s in spawns_out if s['duel']['trapped']),
        dropped_unreachable_recovery=dropped_unreachable,
        audible_from_ra=sum(1 for s in spawns_out if s['duel']['dist_ra_3d'] is not None and s['duel']['dist_ra_3d'] <= respawn_hear_dist),
        safe_weapon_race=sum(1 for s in spawns_out if s['duel']['weapon_race_margin_s'] is not None and s['duel']['weapon_race_margin_s'] > 0.0),
        intercept_min_s=min(int_vals) if int_vals else None,
        rec_weapon_max_s=rec_weapon_max_s,
        rec_armor_max_s=rec_armor_max_s,
        weapon_plus_armor_max_s=weapon_plus_armor_max_s,
        recovery_warnings=recovery_warnings,
    )
    return dict(
        mode='duel',
        game=gname,
        walk_speed=dmodel['walk_speed'],
        respawn_hear_dist=respawn_hear_dist,
        count=len(spawns_out),
        candidates=n,
        spawns=spawns_out,
        summary=summary,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('json_path', help='generator JSON path')
    parser.add_argument('--mode', choices=('max', 'duel'), default='max',
                        help='max (default, maximize spawns) or duel (5-7 duel-scored spawns)')
    parser.add_argument('--count', type=int, default=7,
                        help='target spawn count in --mode duel (default 7; classics use 5-7 DM spawns)')
    parser.add_argument('--min-dist', type=int, default=None,
                        help='minimum 3D spawn spacing in units (default MIND env or 224 max / 320 duel)')
    parser.add_argument('--item-radius', type=int, default=None,
                        help='minimum horizontal clearance from major items (default ITEMR env or 192)')
    parser.add_argument('--seeds', type=int, default=600,
                        help='random solver trials (default 600)')
    parser.add_argument('--json', dest='out_json', default=None,
                        help='optional JSON output path for selected spawns and diagnostics')
    args = parser.parse_args()

    res = solve_spawns(
        args.json_path,
        mode=args.mode,
        count=args.count,
        min_dist=args.min_dist,
        item_radius=args.item_radius,
        seeds=args.seeds,
    )

    is_q2 = (res.get('game') == 'q2')
    if is_q2:
        print('game: q2')
    if res['mode'] == 'max':
        print('best (count, zones, min spacing):', res.get('best_key'), 'from', res['candidates'], 'candidates')
        for s in res['spawns']:
            print(f"    ({s['x']}, {s['y']}, {s['z']}, {s['angle']}, '{s['zone']}'),")
    else:
        sm = res['summary']
        top_lbl = 'BA' if is_q2 else 'RA'
        rec_arm_lbl = 'CA/JA' if is_q2 else 'YA/GA'
        print(f"duel spawns: {sm['selected_count']}/{sm['target_count']} selected from {res['candidates']} candidates "
              f"(zones {sm['zones_hit']}, min 3D {sm['min_spacing_3d']}u, "
              f"{top_lbl}/MH LOS {sm['direct_los_ctrl']}, hot {sm['hot_spawns']}, "
              f"stranded {sm['stranded_recovery']}, trapped {sm['trapped_recovery']}, "
              f"audible {top_lbl} {sm['audible_from_ra']}/{sm['selected_count']}, "
              f"safe weapon race {sm['safe_weapon_race']}/{sm['selected_count']}, "
              f"max rec weap {sm['rec_weapon_max_s']}s / arm {sm['rec_armor_max_s']}s / combo {sm['weapon_plus_armor_max_s']}s)")
        if sm.get('recovery_warnings'):
            ceil_lbl = 'Q2 duel ceiling' if is_q2 else 'classic duel ceiling'
            print(f"WARNING: worst-spawn recovery exceeds {ceil_lbl} "
                  f"({'; '.join(sm['recovery_warnings'])}; check {rec_arm_lbl}/weapon placement)")
        for s in res['spawns']:
            print(f"    ({s['x']}, {s['y']}, {s['z']}, {s['angle']}, '{s['zone']}'),")
        print("duel per-spawn diagnostics:")
        for s in res['spawns']:
            dm = s['duel']
            m_str = f"{dm['weapon_race_margin_s']:+.2f}s" if dm['weapon_race_margin_s'] is not None else 'n/a'
            dra_str = f"{dm['dist_ra_3d']}u" if dm['dist_ra_3d'] is not None else 'n/a'
            dmh_str = f"{dm['dist_mh_3d']}u" if dm['dist_mh_3d'] is not None else 'n/a'
            print(f"  {s['id']} ({s['x']}, {s['y']}, {s['z']}) [{s['zone']}]: "
                  f"d{top_lbl}={dra_str} dMH={dmh_str} "
                  f"los({top_lbl}={dm['los_ra']},MH={dm['los_mh']}) int={dm['intercept_min_s']}s | "
                  f"weap={dm['rec_weapon']}({dm['rec_weapon_s']}s, race {m_str}) "
                  f"arm={dm['rec_armor']}({dm['rec_armor_s']}s) combo={dm['weapon_plus_armor_s']}s "
                  f"hp={dm['rec_health']}({dm['rec_health_s']}s)")

    if args.out_json:
        with open(args.out_json, 'w', encoding='utf-8') as f:
            json.dump(res, f, indent=2)
            f.write('\n')


if __name__ == '__main__':
    main()
