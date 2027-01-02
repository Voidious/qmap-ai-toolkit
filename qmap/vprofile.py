"""Verticality profile of a compiled Quake map (BSP29 / BSP2 / BSP2rmq or Quake 2 BSP38),
from its collision geometry alone, so any map can be measured the same way - ours and the classics.

    python3 vprofile.py map.bsp [more.bsp ...] [--targets] [--ref duel|large|q2duel|q2dm|auto] [--check] [--min-passage 64]
                        [--mode arena|race|sp] [--race-max-gap 256] [--route-file map.route]
                        [--gravity 800] [--map-json map.json]
                        [--rj] [--rj-max-z 240] [--rj-max-horiz 192] [--rj-time-cost 0.25] [--rj-health-cost 40] [--rj-health-weight 4.0] [--double-jump]
                        [--json out.json] [--png out.png | --png-dir figs/]

--targets prints each measure against the reference range of classic QW or Q2 maps (--ref duel, the QW CLI
default, uses five compact duel/FFA classics; --ref large uses ten larger custom and 4v4 TDM classics;
--ref q2duel and --ref q2dm load the Quake 2 reference ranges from gallery/profiles/q2_refs.json — q2duel
is the Q2 CLI default; --ref auto picks duel/large on QW at travel_median <= 1160, and on Q2 picks q2dm
when travel_median > 1400 or on multi-player Q2 layouts (floor_area_k >= 1700k with spawns >= 10, or
floor_area_k >= 2000k with spawns >= 9), else q2duel), plus advisory shape metrics
(footprint_fill and headroom_p25/p50/p90/ratio, shown as info next to pool ranges, never as pass/fail checks);
--check reports cut-off spawns (scoped per arena on multi-arena OpenRA2 maps), MP spawns overlapping brush movers (lowered func_plat pits/shafts, closed/swept doors, trains, gates, buttons, and Q2 dmspot pads) or active trigger_hurt submodels, one-way traps, narrow passages (where the player fits with less than
--min-passage effective width, default 64 = 32 spare on axial walls), deceptive sub-hull vertical
openings (wide >= 48u gaps in the 38..56u band open in hull 0 but blocked in Q1 hull 1, exempting
freestanding >= ~1:4 ramp tapers), invisible floating CLIP / PLAYERCLIP floors (> 24u over visual air,
checked across hull 0 vs. hull 1 in Q1 and MASK_SOLID vs. MASK_PLAYERSOLID in Q2), blind pockets (floor with one way
in/out, no item/spawn, and depth > opening width, exempting SP secret alcoves and touch
`func_button` alcoves), solid-trapped/wall-clipping items (hull-1
droptofloor/solid + hull-0 box footprint & floor support), push-pad landing misses (comparing each
simulated trigger_push landing against the destination in the companion JSON `pushes`, flagging misses
> 64u away or on another floor), blocked stairs and axial ramps (walking each flight in companion JSON
`stairs` and `ramps` from foot to top and back, flagging no path or detours > 2x (length + 64)), diag_ramp
head & foot walk-continuity (hull-0 edge support across full walkable width plus walk-only foot <-> head graph
continuity on companion JSON `diag_ramps`, unless opted in with `gap_ok=True`), and unreachable items on
the map's REAL player hull:
the authority on connectivity (check.py's grid can't see angled brushes or a 32-wide body on a step edge).
--rj builds an RJ-augmented graph (hull-1 ceiling-checked rocket jumps up to --rj-max-z with configurable
time and health cost) alongside the walk+lift graph, reporting RJ travel/route deltas and high-ground
counterability (walk-only vs. RJ-only counters and control-inversion speed).
build.sh runs both on every build (VPROFILE=0 to skip). The figure (--png / --png-dir) is a height map plus
floor area by height.

What it measures (all on floor a player can stand on and reach from the spawns):
  floor area, footprint, STACKING (floor area / footprint; share of footprint with two floors >= 64 apart),
  height span, EFFECTIVE LEVELS (exp of the entropy of floor area over 64-unit height bands),
  GRADED floor (stairs and ramps), SLOPED floor faces, ANGLED walls (non-axial wall faces),
  OVERLOOKS (share of floor from which you can see floor >= 64 below, within 1200 units),
  CROSS-LEVEL SIGHT (of everything visible from a spot, the share >= 64 above or below it),
  VERTICAL LINKS (stair/ramp runs, drop-off sites, jump-up sites, teleporters, push pads, func_plat lifts),
  ROUTES between the main items: height changed per 1000 units travelled, share of item pairs whose
  shortest route changes level, and how spread out in height the items are,
  SKILL FLOOR: floor reachable only with a rocket jump (or not at all).
Movement model: walk/step 18, standing jump-up 44 (56 in Q2), running gap jumps up to 128, 1-cell and
arena deep horizontal drop-offs (64..512u, blocked across hazard-floor slabs), water swim-outs,
teleporters, push pads (simulated), Q1/Q2 func_plat lifts, Q2 func_train + path_corner edges, optional
Q2 --double-jump (excluded from --check), and optional --rj rocket jumps.
Doors count as open; func_wall counts as solid.
"""
import argparse
import heapq
import json
import math
import os
import sys
from collections import defaultdict, deque

import numpy as np
from numba import njit, prange

import bsp as bspfile
import games
import numba_cache
import trace

_GAME = games.QW

C = 16                     # grid
STEP = _GAME.step_height
JUMP = _GAME.jump_height
RJ = 240
EYE = int(_GAME.eye_height)
BODY = int(_GAME.body_height)
HULL_Z = -_GAME.standing_box.mins[2]      # 24.0u from feet to standing player origin
HULL_TOP = _GAME.standing_box.maxs[2]     # 32.0u from standing player origin to head
HULL_HALF = _GAME.standing_box.width / 2.0  # 16.0u player half-width
HEAD = _GAME.standing_height              # 56.0u standing player height
DECEPTIVE_VOPEN_MIN = 38.0                # sub-hull vertical opening lower bound (above <=32-36u sight windows)
DECEPTIVE_VOPEN_MIN_SPAN = 48.0           # minimum horizontal opening width (>=3 grid cells) to flag as deceptive
FLOATING_CLIP_MAX_GAP = 24.0              # max vertical visual-air gap below a hull-1/PLAYERCLIP floor before flagging
WATERJUMP_HEADROOM_EXTRA = 8.0            # conservative +8u headroom margin (>=64u for 56u hull) over dry swim-out lips
WALK_SPEED = _GAME.max_speed
JUMP_SPEED = 270.0             # vanilla Quake 1 SV_Jump upward velocity (u/s)
GRAVITY = _GAME.gravity
E1M8_GRAVITY = 100.0
SP_FALL_DAMAGE_SPEED = 650.0   # vanilla Quake 1 client.qc 5 HP fall-damage threshold (dry floor)
SP_DROP_NOTE_MIN = 64.0        # report SP drop notes at/above 64u (or water drop >= 32u, or fall damage > 0)
ARENA_DROP_MIN = 64.0          # deep arena horizontal drop-offs begin below level gap drop_lo (64u)
ARENA_DROP_MAX = 512.0         # conservative non-lethal dry drop cap (Q2 p_view.c: 25 HP vs 1437.5u lethal; Q1: 5 HP)
ARENA_DROP_MAX_H = 256.0       # max horizontal reach (16 cardinal / 11 diagonal cells) for arena drop-offs
ARENA_DROP_SPEED_FRAC = 0.8    # conservative run-off speed fraction of game.max_speed (no jump/strafe-jump required)
MAX_VELOCITY = _GAME.max_velocity
PUSH_DEFAULT_SPEED = _GAME.push_default_speed


def _sp_jump_height(g=GRAVITY):
    """Max vertical jump climb (units) at sv_gravity=g (exact JUMP=44 at g=800)."""
    g = float(g)
    if abs(g - GRAVITY) < 1e-6:
        return float(JUMP)
    if g < GRAVITY:
        margin = (JUMP_SPEED * JUMP_SPEED) / (2.0 * GRAVITY) - float(JUMP)
        return max(0.0, (JUMP_SPEED * JUMP_SPEED) / (2.0 * g) - margin)
    return float(JUMP) * (GRAVITY / g)


def _sp_jump_air_time(dz, g=GRAVITY, h_ceil=None):
    """Total air time (s) for a Quake 1 jump (v0=270, sv_gravity=g) to delta-z `dz`,
    modeling Quake's ceiling-clipped upward velocity when headroom `h_ceil` < peak climb."""
    g = float(g)
    h_peak = (JUMP_SPEED * JUMP_SPEED) / (2.0 * g)
    if h_ceil is not None and h_ceil < h_peak:
        if h_ceil < 0.0 or dz > h_ceil + 1e-6:
            return 0.0
        disc_up = JUMP_SPEED * JUMP_SPEED - 2.0 * g * h_ceil
        t_up = (JUMP_SPEED - math.sqrt(disc_up if disc_up > 0.0 else 0.0)) / g
        t_dn = math.sqrt(max(0.0, 2.0 * (h_ceil - dz) / g))
        return t_up + t_dn
    if dz > h_peak + 1e-6:
        return 0.0
    disc = JUMP_SPEED * JUMP_SPEED - 2.0 * g * dz
    return (JUMP_SPEED + math.sqrt(disc if disc > 0.0 else 0.0)) / g


def _sp_max_gap(g=GRAVITY, base_gap=128.0, dz=0.0, h_ceil=None, cap=1024.0):
    """Gravity-scaled horizontal running-gap reach (exact `base_gap` at g=800, dz=0)."""
    g = float(g)
    if abs(g - GRAVITY) < 1e-6 and dz == 0.0 and h_ceil is None:
        return float(base_gap)
    t_ref = 2.0 * JUMP_SPEED / GRAVITY
    t_air = _sp_jump_air_time(dz, g=g, h_ceil=h_ceil)
    if t_air <= 0.0:
        return 0.0
    return min(float(cap), float(base_gap) * (t_air / t_ref))


def _jump_arc_z(f0, f1, u, g=GRAVITY, h_ceil=None):
    """Player feet Z along a Quake 1 jump arc (v0=270, sv_gravity=g) from f0 to f1 at fraction u in [0, 1].
    When `h_ceil` is below peak climb, models Quake's ceiling-clipped upward velocity."""
    g = float(g)
    dz = f1 - f0
    h_peak = (JUMP_SPEED * JUMP_SPEED) / (2.0 * g)
    if h_ceil is not None and h_ceil < h_peak:
        hc = max(0.0, float(h_ceil))
        disc_up = JUMP_SPEED * JUMP_SPEED - 2.0 * g * hc
        t_up = (JUMP_SPEED - math.sqrt(disc_up if disc_up > 0.0 else 0.0)) / g
        t_dn = math.sqrt(max(0.0, 2.0 * max(0.0, hc - dz) / g))
        t_tot = t_up + t_dn
        t = u * t_tot
        if t <= t_up:
            return f0 + JUMP_SPEED * t - 0.5 * g * t * t
        dt = t - t_up
        return f0 + hc - 0.5 * g * dt * dt
    disc = JUMP_SPEED * JUMP_SPEED - 2.0 * g * dz
    t_tot = (JUMP_SPEED + math.sqrt(disc if disc > 0.0 else 0.0)) / g
    t = u * t_tot
    return f0 + JUMP_SPEED * t - 0.5 * g * t * t
DEFAULT_MIN_PASSAGE = 64.0
VALID_MODES = ('arena', 'race', 'sp')
# Vanilla Quake 1 monster catalog: classname -> (bsp_hull, half_xy, hull_height, ent_height, move_type)
# BSP hull-1 clipnodes are 32x32x56 (-16..16, -24..32); hull-2 clipnodes are 64x64x88 (-32..32, -24..64).
# SV_HullForEntity selects hull 2 whenever size[0] > 32 (including monster_dog at 64x64x64).
MONSTER_SPECS = {
    'monster_army':        (1, 16, 56, 64,  'walk'),
    'monster_dog':         (2, 32, 88, 64,  'walk'),
    'monster_ogre':        (2, 32, 88, 88,  'walk'),
    'monster_knight':      (1, 16, 56, 64,  'walk'),
    'monster_hell_knight': (1, 16, 56, 64,  'walk'),
    'monster_enforcer':    (1, 16, 56, 64,  'walk'),
    'monster_demon1':      (2, 32, 88, 88,  'walk'),
    'monster_wizard':      (1, 16, 56, 64,  'fly'),
    'monster_zombie':      (1, 16, 56, 64,  'walk'),
    'monster_tarbaby':     (1, 16, 56, 64,  'walk'),
    'monster_shalrath':    (2, 32, 88, 88,  'walk'),
    'monster_shambler':    (2, 32, 88, 88,  'walk'),
    'monster_fish':        (1, 16, 56, 48,  'swim'),
    'monster_boss':        (2, 32, 88, 280, 'boss'),
    'monster_oldone':      (2, 32, 88, 280, 'boss'),
}
SP_SKILL_BITS = (('easy', 256), ('normal', 512), ('hard', 1024))
SP_NO_USE_CLASSES = frozenset({'trigger_hurt', 'trigger_changelevel', 'trigger_setskill'})
SP_TRIGGER_HURT_DEFAULT_DMG = 5.0   # vanilla QuakeC triggers.qc & Q2 g_trigger.c: if (!self.dmg) self.dmg = 5
SP_TRIGGER_HURT_LETHAL_DMG = 100.0  # lethal threshold for an unarmored 100 HP player
SP_TRIGGER_HURT_Z_PAD = 2.0         # Quake SV_LinkEdict expands player & trigger absbox by 1u each on Z
Q2_TRIGGER_HURT_START_OFF = 1       # Q2 g_trigger.c:SP_trigger_hurt inactive at spawn until triggered
Q2_TRIGGER_HURT_SLOW = 16           # Q2 g_trigger.c:hurt_touch 1.0s repeat interval instead of FRAMETIME (0.1s)
Q2_TRIGGER_HURT_FRAMETIME = 0.1     # Q2 g_trigger.c:hurt_touch default repeat interval (10 Hz)
Q2_TRIGGER_HURT_SLOW_PERIOD = 1.0   # Q2 g_trigger.c:hurt_touch SLOW repeat interval (1 Hz)
SPAWNFLAG_PUSH_ONCE = 1             # Q1 triggers.qc & Q2 g_trigger.c: removed after first touch (not permanent MP route)
SPAWNFLAG_NOT_DEATHMATCH = 2048     # Q1 & Q2 entity filter bit: stripped in deathmatch/arena mode


def _parse_trigger_hurt_dmg(val):
    """Parse trigger_hurt `dmg` matching vanilla QuakeC triggers.qc (`if (!self.dmg) self.dmg = 5`)."""
    if val is None or (isinstance(val, str) and not val.strip()):
        return SP_TRIGGER_HURT_DEFAULT_DMG
    try:
        d = float(val)
    except (TypeError, ValueError):
        return SP_TRIGGER_HURT_DEFAULT_DMG
    if not math.isfinite(d) or d == 0.0:
        return SP_TRIGGER_HURT_DEFAULT_DMG
    return d


def _hull_swept_hits_hurt(x, y, z_floor_lo, z_floor_hi, hurt_boxes):
    """Return matching `dmg` (or None) if hull-1 swept vertically over floor-z [z_floor_lo, z_floor_hi]
    touches any `(box, dmg)` trigger_hurt AABB (including Quake's +/-2u vertical SV_LinkEdict touch margin)."""
    zpad = SP_TRIGGER_HURT_Z_PAD + 1e-3
    for hbox, hdmg in hurt_boxes:
        if (hbox[0] + 1e-3 < x + 16.0 and x - 16.0 < hbox[3] - 1e-3
                and hbox[1] + 1e-3 < y + 16.0 and y - 16.0 < hbox[4] - 1e-3
                and hbox[2] - zpad < z_floor_hi + 56.0 and z_floor_lo < hbox[5] + zpad):
            return hdmg
    return None


def _seg_aabb_intersects(p0, p1, bmin, bmax):
    """True when 3D segment p0->p1 intersects the open interior of AABB [bmin, bmax]."""
    t0, t1 = 0.0, 1.0
    for k in range(3):
        a, b = p0[k], p1[k]
        lo, hi = bmin[k], bmax[k]
        d = b - a
        if abs(d) < 1e-12:
            if not (lo < a < hi):
                return False
        else:
            inv = 1.0 / d
            u0 = (lo - a) * inv
            u1 = (hi - a) * inv
            if u0 > u1:
                u0, u1 = u1, u0
            if u0 > t0:
                t0 = u0
            if u1 < t1:
                t1 = u1
            if t0 >= t1 - 1e-9:
                return False
    return t0 < t1 - 1e-9
DEFAULT_RACE_MAX_GAP = 256.0       # horizontal bhop/pre-strafe gap allowance in --mode race
RACE_BHOP_SPEED = 550.0            # reference bhop pace for race segment time estimates
KTX_MAX_ROUTES = 20
KTX_MAX_ROUTE_NODES = 20
KTX_WEAPON_MODE_NAMES = {1: 'no', 2: 'allowed', 3: '2s'}
KTX_FALSESTART_NAMES = {1: 'no', 2: 'yes'}
KTX_ROUTE_WEAPON_TOKENS = {'raceWeaponNo': 'no', 'raceWeaponAllowed': 'allowed', 'raceWeapon2s': '2s'}
KTX_ROUTE_FALSESTART_TOKENS = {'raceFalseStartNo': 'no', 'raceFalseStartYes': 'yes'}
RACEFLAG_TOUCH_RACEFAIL = 1
RACEFLAG_TOUCH_RACEEND = 2
PAD_MISS_XY = 64.0
PAD_MISS_Z = float(STEP)          # beyond a walkable step (18u) = another floor
DEFAULT_RJ_MAX_Z = float(RJ)
DEFAULT_RJ_MAX_HORIZ = 192.0
DEFAULT_RJ_TIME_COST = 0.25       # seconds of setup/recovery cadence
DEFAULT_RJ_HEALTH_COST = 40.0     # typical unarmored self-damage HP (0 for CA)
DEFAULT_RJ_HEALTH_WEIGHT = 4.0    # walk-equivalent distance units per HP spent

# Item bounding-box conventions from games.py (QW keeps CORNER; Q2 is always centered):
ITEM_CORNER_CLASSES = _GAME.corner_origin_classes
ITEM_CENTER_Z24_PREFIXES = _GAME.center_z24_prefixes


def _item_center_xy(cl, o, game=_GAME):
    """Horizontal center (cx, cy) of an item/weapon entity from its map origin."""
    return game.item_center_xy(cl, o)


def _item_hull1_z(cl, o, game=_GAME):
    """Standing player-origin Z corresponding to an item's bottom plane."""
    return game.item_hull1_z(cl, o[2])


def _is_item_classname(cl, game=_GAME):
    """True iff entity classname is a pickup item/weapon (including Q2 ammo_*)."""
    if game.name == 'q2':
        return cl.startswith(('item_', 'weapon_', 'ammo_'))
    return cl.startswith(('item_', 'weapon_'))


# ------------------------------------------------------------------ BSP
_VPROFILE_MODEL_DTYPE = np.dtype([
    ('mn', '<f4', 3),
    ('mx', '<f4', 3),
    ('o', '<f4', 3),
    ('h', '<i4', 4),
    ('vl', '<i4'),
    ('ff', '<i4'),
    ('nf', '<i4'),
])

_VPROFILE_Q2_MODEL_DTYPE = np.dtype([
    ('mn', '<f4', 3),
    ('mx', '<f4', 3),
    ('o', '<f4', 3),
    ('headnode', '<i4'),
    ('ff', '<i4'),
    ('nf', '<i4'),
])

_Q2_NON_SOLID_FACE_FLAGS = (
    trace.SURF_SKY
    | trace.SURF_WARP
    | trace.SURF_NODRAW
    | trace.SURF_SKIP
    | trace.SURF_HINT
)


class BSP:
    def __init__(self, path):
        raw = bspfile.read_bsp(
            path,
            allowed=(
                bspfile.FORMAT_BSP29,
                bspfile.FORMAT_BSP2,
                bspfile.FORMAT_BSP2RMQ,
                bspfile.FORMAT_IBSP38,
                bspfile.FORMAT_QBSP38,
            ),
        )
        self.bsp = raw
        self.bsp_format = raw.format
        self.is_q2 = raw.spec.is_q2
        self.game = games.Q2 if self.is_q2 else games.QW
        self.ents = raw.entities
        col = raw.collision_arrays()
        self.col = col
        self.tracer = trace.BSPTracer(
            col,
            entities=raw.entities,
            areas=raw.areas if self.is_q2 else None,
            areaportals=raw.areaportals if self.is_q2 else None,
            bsp_file=raw,
        )
        self.pn, self.pd = col.plane_normals, col.plane_dists
        self.nplane, self.nchild = col.node_planes, col.node_children
        self.lcont = col.leaf_contents
        if self.is_q2:
            self.cplane = None
            self.cchild = None
            md = raw.models.view(_VPROFILE_Q2_MODEL_DTYPE)
            names = None
        else:
            self.cplane, self.cchild = col.clipnode_planes, col.clipnode_children
            md = raw.models.view(_VPROFILE_MODEL_DTYPE)
            names = [name.lower() for name in raw.miptex_names()]
        self.models = md
        # faces, for slope / angled-wall shares (world model only)
        fc = raw.faces
        ed = raw.edges
        se = raw.surfedges
        vx = raw.vertices.astype(np.float64)
        ti = raw.texinfo
        self.faces = []
        self.solid_faces = []
        self.model_bounds = []
        for mi in range(len(md)):
            m = md[mi]
            if m['nf'] > 0 and len(fc) > 0 and len(vx) > 0:
                pts = []
                for k in range(m['ff'], m['ff'] + m['nf']):
                    f = fc[k]
                    fe, ne = int(f['firstedge']), int(f['numedges'])
                    idx = [ed[e][0] if e >= 0 else ed[-e][1] for e in se[fe:fe + ne]]
                    if idx:
                        pts.append(vx[idx])
                if pts:
                    P = np.vstack(pts)
                    self.model_bounds.append((P.min(0), P.max(0)))
                else:
                    self.model_bounds.append((m['mn'].astype(np.float64), m['mx'].astype(np.float64)))
            else:
                self.model_bounds.append((m['mn'].astype(np.float64), m['mx'].astype(np.float64)))
        wall_models = [(0, 'world', np.zeros(3, np.float64))]
        for e in self.ents:
            if e.get('classname') == 'func_wall':
                if self.is_q2:
                    flags = trace._parse_spawnflags(e)
                    if (flags & 7) and not (flags & 4):
                        continue
                mi = model_index(e)
                if mi and mi < len(md):
                    m_orig = origin(e) if self.is_q2 else np.zeros(3, np.float64)
                    wall_models.append((mi, f'func_wall*{mi}', m_orig))
        for mi, owner, m_orig in wall_models:
            m = md[mi]
            for k in range(m['ff'], m['ff'] + m['nf']):
                f = fc[k]
                sgn = -1.0 if f['side'] else 1.0
                n = self.pn[f['planenum']] * sgn
                d_pl = float(self.pd[f['planenum']]) * sgn + float(np.dot(n, m_orig))
                ti_idx = int(f['texinfo'])
                if self.is_q2:
                    if 0 <= ti_idx < len(ti):
                        tflags = int(ti[ti_idx]['flags'])
                        tex = ti[ti_idx]['texture'].split(b'\x00', 1)[0].decode('ascii', errors='replace').lower()
                    else:
                        tflags = 0
                        tex = ''
                    if tflags & _Q2_NON_SOLID_FACE_FLAGS:
                        continue
                else:
                    mt_idx = int(ti[ti_idx]['miptex'])
                    tex = names[mt_idx] if 0 <= mt_idx < len(names) else ''
                fe, ne = int(f['firstedge']), int(f['numedges'])
                idx = [ed[e][0] if e >= 0 else ed[-e][1] for e in se[fe:fe + ne]]
                if not idx:
                    continue
                P = vx[idx] + m_orig
                if mi == 0 and len(P) >= 3:
                    a = 0.5 * np.linalg.norm(np.sum(np.cross(P - P[0], np.roll(P, -1, 0) - P[0]), 0))
                    self.faces.append((n, a, tex))
                if abs(n[2]) < 0.7 and len(P) >= 3:
                    self.solid_faces.append((n, d_pl, P.min(0), P.max(0), tex, owner))


parse_ents = bspfile.parse_entities


def _tokenize_ktx_line(line):
    """Tokenize a KTX .route config line respecting quoted strings and // comments."""
    out = []
    i, n = 0, len(line)
    while i < n:
        while i < n and line[i] in ' \t\r\n':
            i += 1
        if i >= n:
            break
        if line[i:i + 2] == '//':
            break
        if line[i] == '"':
            j = i + 1
            while j < n and line[j] != '"':
                j += 1
            out.append(line[i + 1:j])
            i = j + 1
        else:
            j = i
            while j < n and line[j] not in ' \t\r\n"':
                j += 1
            out.append(line[i:j])
            i = j
    return out


def parse_ktx_route(path):
    """Parse a KTX race/routes/<map>.route file into normalized route dicts.

    Node Z coordinates in KTX .route files are player-origin Z (~floor + 24), matching
    race_add_route_node x y z pitch yaw in QW-Group/ktx src/race.c.
    """
    routes = []
    cur = None
    with open(path, 'r', encoding='latin1') as fh:
        for raw_line in fh:
            toks = _tokenize_ktx_line(raw_line)
            if not toks:
                continue
            cmd = toks[0]
            if cmd == 'race_route_add_start':
                cur = dict(name='', desc='', timeout=20.0, weapon_mode='allowed',
                           falsestart='no', nodes=[], origin_coords=True, source='route_file')
            elif cmd == 'race_route_add_end':
                if cur is not None:
                    routes.append(cur)
                    cur = None
            elif cur is not None:
                if cmd == 'race_add_route_node' and len(toks) >= 6:
                    x, y, z, pitch, yaw = (float(v) for v in toks[1:6])
                    cur['nodes'].append((x, y, z, yaw, pitch))
                elif cmd == 'race_set_route_name' and len(toks) >= 3:
                    cur['name'] = toks[1]
                    cur['desc'] = toks[2]
                elif cmd == 'race_set_route_timeout' and len(toks) >= 2:
                    cur['timeout'] = float(toks[1])
                elif cmd == 'race_set_route_weapon_mode' and len(toks) >= 2:
                    cur['weapon_mode'] = KTX_ROUTE_WEAPON_TOKENS.get(toks[1], toks[1])
                elif cmd == 'race_set_route_falsestart_mode' and len(toks) >= 2:
                    cur['falsestart'] = KTX_ROUTE_FALSESTART_TOKENS.get(toks[1], toks[1])
    return routes


def extract_bsp_race_routes(ents):
    """Extract in-BSP KTX race_route_start -> race_route_marker chains (matching KTX race_route_create)."""
    by_targetname = {}
    for e in ents:
        tn = (e.get('targetname') or '').strip()
        if tn and tn not in by_targetname:
            by_targetname[tn] = e
    routes = []
    for e in ents:
        if e.get('classname') != 'race_route_start':
            continue
        name = (e.get('race_route_name') or '').strip()
        desc = (e.get('race_route_description') or '').strip()
        try:
            timeout = float(e.get('race_route_timeout', 20) or 20)
        except ValueError:
            timeout = 20.0
        try:
            wcode = int(float(e.get('race_route_weapon_mode', 2) or 2))
        except ValueError:
            wcode = 0
        try:
            fcode = int(float(e.get('race_route_falsestart_mode', 1) or 1))
        except ValueError:
            fcode = 0
        try:
            yaw = float(e.get('race_route_start_yaw', e.get('angle', 0)) or 0)
        except ValueError:
            yaw = 0.0
        chain = []
        seen_ids = set()
        errors = []
        cur = e
        while cur is not None:
            if id(cur) in seen_ids:
                errors.append('circular race_route_marker chain')
                break
            if len(chain) >= KTX_MAX_ROUTE_NODES:
                errors.append(f'route exceeds KTX limit ({KTX_MAX_ROUTE_NODES} nodes)')
                break
            seen_ids.add(id(cur))
            o = origin(cur)
            chain.append((float(o[0]), float(o[1]), float(o[2]), yaw if len(chain) == 0 else 0.0, 0.0))
            try:
                rflags = int(float(cur.get('race_flags', 0) or 0))
            except ValueError:
                rflags = 0
            tgt = (cur.get('target') or '').strip()
            if (rflags & RACEFLAG_TOUCH_RACEEND) or not tgt:
                break
            nxt = by_targetname.get(tgt)
            if nxt is None:
                errors.append(f'missing target {tgt!r}')
                break
            try:
                nxt_flags = int(float(nxt.get('race_flags', 0) or 0))
            except ValueError:
                nxt_flags = 0
            if nxt.get('classname') != 'race_route_marker' and not (nxt_flags & RACEFLAG_TOUCH_RACEEND):
                errors.append(f"expected race_route_marker for target {tgt!r}, found {nxt.get('classname')!r}")
                break
            cur = nxt
        routes.append(dict(
            name=name or f'bsp_route_{len(routes) + 1}',
            desc=desc,
            timeout=timeout,
            weapon_mode=KTX_WEAPON_MODE_NAMES.get(wcode, str(wcode)),
            falsestart=KTX_FALSESTART_NAMES.get(fcode, str(fcode)),
            nodes=chain,
            origin_coords=True,
            source='bsp_entities',
            parse_errors=errors,
        ))
    return routes


def _load_race_routes(bsp_path, B, map_data=None, route_file=None):
    """Discover race routes from --route-file, BSP entities, sibling <stem>.route, or companion JSON."""
    if route_file is not None:
        return parse_ktx_route(route_file)
    bsp_routes = extract_bsp_race_routes(B.ents)
    if bsp_routes:
        return bsp_routes
    sib = os.path.splitext(str(bsp_path))[0] + '.route'
    if os.path.isfile(sib):
        return parse_ktx_route(sib)
    if map_data and isinstance(map_data.get('race_routes'), list) and map_data['race_routes']:
        out = []
        for idx, rt in enumerate(map_data['race_routes']):
            out.append(dict(
                name=rt.get('name') or f'json_route_{idx + 1}',
                desc=rt.get('desc', ''),
                timeout=float(rt.get('timeout', 60)),
                weapon_mode=rt.get('weapon_mode', 'no'),
                falsestart=rt.get('falsestart', 'no'),
                nodes=[tuple(float(v) for v in pt) for pt in (rt.get('nodes') or [])],
                origin_coords=False,
                source='map_json',
                parse_errors=[],
            ))
        return out
    return []


@njit(cache=True)
def _clip(root, cplane, cchild, pn, pd, x, y, z):
    n = root
    while n >= 0:
        p = cplane[n]
        d = pn[p, 0] * x + pn[p, 1] * y + pn[p, 2] * z - pd[p]
        n = cchild[n, 0] if d >= 0 else cchild[n, 1]
    return n


@njit(cache=True)
def _leaf(root, nplane, nchild, lcont, pn, pd, x, y, z):
    n = root
    while n >= 0:
        p = nplane[n]
        d = pn[p, 0] * x + pn[p, 1] * y + pn[p, 2] * z - pd[p]
        n = nchild[n, 0] if d >= 0 else nchild[n, 1]
    return lcont[-1 - n]


@njit(cache=True)
def _solid1(roots, cplane, cchild, pn, pd, x, y, z):
    """player-hull solid at origin: world or any func_wall"""
    for r in roots:
        if _clip(r, cplane, cchild, pn, pd, x, y, z) == -2:
            return True
    return False


@njit(cache=True)
def _solid0(roots0, nplane, nchild, lcont, pn, pd, x, y, z):
    """hull-0 CONTENTS_SOLID at point: world or any func_wall"""
    for r in roots0:
        if _leaf(r, nplane, nchild, lcont, pn, pd, x, y, z) == -2:
            return True
    return False


@njit(cache=True)
def _scan_with_normals(roots, cplane, cchild, pn, pd, x0, y0, nx, ny, zlo, zhi, min_normal_z=0.7):
    """player origins `(i, j, oz, nx, ny, nz)` per column on Q1 clipnodes (`normal.z >= min_normal_z`)."""
    orgs = np.zeros((len(roots), 3), np.float64)
    return trace.q1_scan_floors_with_normals(
        roots, orgs, cplane, cchild, pn, pd,
        x0, y0, nx, ny, zlo, zhi, np.int32(1), 16.0, min_normal_z,
    )


@njit(cache=True)
def _scan(roots, cplane, cchild, pn, pd, x0, y0, nx, ny, zlo, zhi, min_normal_z=0.7):
    """standable player origins per column: solid just below, empty at the origin (`normal.z >= min_normal_z`)."""
    orgs = np.zeros((len(roots), 3), np.float64)
    return trace.q1_scan_floors(
        roots, orgs, cplane, cchild, pn, pd,
        x0, y0, nx, ny, zlo, zhi, np.int32(1), 16.0, min_normal_z,
    )


@njit(cache=True)
def _los(root, nplane, nchild, lcont, pn, pd, ax, ay, az, bx, by, bz):
    L = math.sqrt((bx - ax) ** 2 + (by - ay) ** 2 + (bz - az) ** 2)
    n = int(L / 8) + 1
    for t in range(1, n):
        f = t / n
        c = _leaf(root, nplane, nchild, lcont, pn, pd, ax + (bx - ax) * f, ay + (by - ay) * f, az + (bz - az) * f)
        if c == -2 or c == -6:
            return False
    return True


@njit(cache=True)
def _overlook_sight_batch(root, nplane, nchild, lcont, pn, pd, P, eye_h=46.0, body_h=32.0):
    """Batch sampled overlook & cross-level sight LOS sweep over sampled floor coords P (M x 3)."""
    m = P.shape[0]
    over = np.zeros(m, np.bool_)
    vis_all = 0
    vis_x = 0
    for a in range(m):
        ax = P[a, 0]
        ay = P[a, 1]
        az = P[a, 2]
        aez = az + eye_h
        for b in range(m):
            if b == a:
                continue
            dx = P[b, 0] - ax
            dy = P[b, 1] - ay
            d = math.hypot(dx, dy)
            if d <= 0.0 or d > 1200.0:
                continue
            if _los(root, nplane, nchild, lcont, pn, pd, ax, ay, aez, P[b, 0], P[b, 1], P[b, 2] + body_h):
                vis_all += 1
                dz = P[b, 2] - az
                if abs(dz) >= 64.0:
                    vis_x += 1
                if dz <= -64.0:
                    over[a] = True
    return over, vis_all, vis_x


@njit(cache=True)
def _headroom_q1_numba(roots0, nplane, nchild, lcont, pn, pd, pts, z_top, min_h, probe_z, contentmask):
    """Exact hull-0 upward floor-to-ceiling clearance for each reachable floor coord in pts (M x 3)."""
    m = pts.shape[0]
    out = np.full(m, -1.0, np.float64)
    nroots = len(roots0)
    for a in range(m):
        ax = pts[a, 0]
        ay = pts[a, 1]
        fz = pts[a, 2]
        sz = fz + probe_z
        ez = z_top if z_top > fz + min_h + 16.0 else fz + min_h + 16.0
        best_frac = 1.0
        any_startsolid = False
        for k in range(nroots):
            allsolid, startsolid, frac, _, _, _, _, _, _, _, _, _, _ = trace._q1_trace_tree(
                roots0[k], nplane, nchild, lcont, True, pn, pd,
                ax, ay, sz, ax, ay, ez, contentmask,
            )
            if allsolid or startsolid:
                any_startsolid = True
                break
            if frac < best_frac:
                best_frac = frac
        if any_startsolid:
            continue
        h = (sz + best_frac * (ez - sz)) - fz
        if h >= min_h:
            out[a] = h
    return out


_RJ_TAG_OFFSETS = tuple(
    (di, dj)
    for di in range(-12, 13)
    for dj in range(-12, 13)
    if di * di + dj * dj <= 144
)


@njit(cache=True)
def _los_tree_exact(root, nplane, nchild, lcont, pn, pd, ax, ay, az, bx, by, bz):
    """Exact iterative hull-0 BSP visibility test for segment a -> b (False on solid -2 or sky -6)."""
    MAXD = 128
    st_num = np.empty(MAXD, np.int64)
    st_x1 = np.empty(MAXD, np.float64)
    st_y1 = np.empty(MAXD, np.float64)
    st_z1 = np.empty(MAXD, np.float64)
    st_x2 = np.empty(MAXD, np.float64)
    st_y2 = np.empty(MAXD, np.float64)
    st_z2 = np.empty(MAXD, np.float64)

    sp = 0
    num = root
    p1x, p1y, p1z = ax, ay, az
    p2x, p2y, p2z = bx, by, bz

    while True:
        while num >= 0:
            p = nplane[num]
            nx = pn[p, 0]
            ny = pn[p, 1]
            nz = pn[p, 2]
            dist = pd[p]
            t1 = nx * p1x + ny * p1y + nz * p1z - dist
            t2 = nx * p2x + ny * p2y + nz * p2z - dist
            if t1 >= 0.0 and t2 >= 0.0:
                num = nchild[num, 0]
                continue
            if t1 < 0.0 and t2 < 0.0:
                num = nchild[num, 1]
                continue
            denom = t1 - t2
            if denom == 0.0:
                num = nchild[num, 0]
                continue
            frac = t1 / denom
            if frac < 0.0:
                frac = 0.0
            elif frac > 1.0:
                frac = 1.0
            mx = p1x + (p2x - p1x) * frac
            my = p1y + (p2y - p1y) * frac
            mz = p1z + (p2z - p1z) * frac
            side = 1 if t1 < 0.0 else 0
            if sp >= MAXD:
                return _los(root, nplane, nchild, lcont, pn, pd, ax, ay, az, bx, by, bz)
            st_num[sp] = nchild[num, 1 - side]
            st_x1[sp] = mx
            st_y1[sp] = my
            st_z1[sp] = mz
            st_x2[sp] = p2x
            st_y2[sp] = p2y
            st_z2[sp] = p2z
            sp += 1
            num = nchild[num, side]
            p2x, p2y, p2z = mx, my, mz

        c = lcont[-1 - num]
        if c == -2 or c == -6:
            return False
        if sp == 0:
            return True
        sp -= 1
        num = st_num[sp]
        p1x = st_x1[sp]
        p1y = st_y1[sp]
        p1z = st_z1[sp]
        p2x = st_x2[sp]
        p2y = st_y2[sp]
        p2z = st_z2[sp]


@njit(cache=True)
def _los_multi_exact(roots0, nplane, nchild, lcont, pn, pd, ax, ay, az, bx, by, bz):
    """Exact hull-0 visibility across world model and all static func_wall submodels."""
    for k in range(len(roots0)):
        if not _los_tree_exact(roots0[k], nplane, nchild, lcont, pn, pd, ax, ay, az, bx, by, bz):
            return False
    return True


@njit(cache=True)
def _filter_los_lower_nodes(roots0, nplane, nchild, lcont, pn, pd, low_pts, rep_pts, max_r2, eye, body):
    """Return mask of lower nodes with eye<->body hull-0 LOS to at least one platform representative."""
    M = len(low_pts)
    K = len(rep_pts)
    keep = np.zeros(M, np.bool_)
    for i in range(M):
        lx, ly, lz = low_pts[i, 0], low_pts[i, 1], low_pts[i, 2]
        lez = lz + eye
        lbz = lz + body
        for j in range(K):
            px, py, pz = rep_pts[j, 0], rep_pts[j, 1], rep_pts[j, 2]
            dx = px - lx
            dy = py - ly
            if dx * dx + dy * dy > max_r2:
                continue
            if (_los_multi_exact(roots0, nplane, nchild, lcont, pn, pd, lx, ly, lez, px, py, pz + body)
                    or _los_multi_exact(roots0, nplane, nchild, lcont, pn, pd, px, py, pz + eye, lx, ly, lbz)):
                keep[i] = True
                break
    return keep


@njit(cache=True)
def _rcheck_iter(root, cplane, cchild, pn, pd, p1x, p1y, p1z, p2x, p2y, p2z):
    """Exact iterative Quake SV_RecursiveHullCheck on one clipnode tree.
    Returns (code, frac, nx, ny, nz, plane_idx):
      0 = all empty, 1 = all solid, 2 = empty->solid hit at frac (normal points into empty).
    """
    MAXD = 256
    st_num = np.empty(MAXD, np.int64)
    st_state = np.empty(MAXD, np.int64)
    st_side = np.empty(MAXD, np.int64)
    st_plane = np.empty(MAXD, np.int64)
    st_f1 = np.empty(MAXD, np.float64)
    st_f2 = np.empty(MAXD, np.float64)
    st_mf = np.empty(MAXD, np.float64)
    st_x1 = np.empty(MAXD, np.float64)
    st_y1 = np.empty(MAXD, np.float64)
    st_z1 = np.empty(MAXD, np.float64)
    st_x2 = np.empty(MAXD, np.float64)
    st_y2 = np.empty(MAXD, np.float64)
    st_z2 = np.empty(MAXD, np.float64)
    st_mx = np.empty(MAXD, np.float64)
    st_my = np.empty(MAXD, np.float64)
    st_mz = np.empty(MAXD, np.float64)

    sp = 0
    st_num[0] = root
    st_state[0] = 0
    st_f1[0] = 0.0
    st_f2[0] = 1.0
    st_x1[0] = p1x
    st_y1[0] = p1y
    st_z1[0] = p1z
    st_x2[0] = p2x
    st_y2[0] = p2y
    st_z2[0] = p2z

    ret_code = 0
    ret_frac = 1.0
    ret_nx = 0.0
    ret_ny = 0.0
    ret_nz = 0.0
    ret_pl = -1

    while sp >= 0:
        state = st_state[sp]
        num = st_num[sp]
        if state == 0:
            if num < 0:
                ret_code = 1 if num == -2 else 0
                ret_frac = 1.0
                ret_pl = -1
                sp -= 1
                continue
            p = cplane[num]
            nx = pn[p, 0]
            ny = pn[p, 1]
            nz = pn[p, 2]
            dist = pd[p]
            t1 = nx * st_x1[sp] + ny * st_y1[sp] + nz * st_z1[sp] - dist
            t2 = nx * st_x2[sp] + ny * st_y2[sp] + nz * st_z2[sp] - dist
            if t1 >= 0.0 and t2 >= 0.0:
                st_num[sp] = cchild[num, 0]
                continue
            if t1 < 0.0 and t2 < 0.0:
                st_num[sp] = cchild[num, 1]
                continue
            eps = 0.03125
            frac = (t1 + eps) / (t1 - t2) if t1 < 0.0 else (t1 - eps) / (t1 - t2)
            if frac < 0.0:
                frac = 0.0
            elif frac > 1.0:
                frac = 1.0
            mf = st_f1[sp] + (st_f2[sp] - st_f1[sp]) * frac
            mx = st_x1[sp] + (st_x2[sp] - st_x1[sp]) * frac
            my = st_y1[sp] + (st_y2[sp] - st_y1[sp]) * frac
            mz = st_z1[sp] + (st_z2[sp] - st_z1[sp]) * frac
            side = 1 if t1 < 0.0 else 0
            st_side[sp] = side
            st_plane[sp] = p
            st_mf[sp] = mf
            st_mx[sp] = mx
            st_my[sp] = my
            st_mz[sp] = mz
            st_state[sp] = 1
            if sp + 1 >= MAXD:
                return 0, 1.0, 0.0, 0.0, 0.0, -1
            c = sp + 1
            st_num[c] = cchild[num, side]
            st_state[c] = 0
            st_f1[c] = st_f1[sp]
            st_f2[c] = mf
            st_x1[c] = st_x1[sp]
            st_y1[c] = st_y1[sp]
            st_z1[c] = st_z1[sp]
            st_x2[c] = mx
            st_y2[c] = my
            st_z2[c] = mz
            sp = c
        elif state == 1:
            if ret_code == 2 or ret_code == 1:
                sp -= 1
                continue
            st_state[sp] = 2
            c = sp + 1
            st_num[c] = cchild[num, 1 - st_side[sp]]
            st_state[c] = 0
            st_f1[c] = st_mf[sp]
            st_f2[c] = st_f2[sp]
            st_x1[c] = st_mx[sp]
            st_y1[c] = st_my[sp]
            st_z1[c] = st_mz[sp]
            st_x2[c] = st_x2[sp]
            st_y2[c] = st_y2[sp]
            st_z2[c] = st_z2[sp]
            sp = c
        else:
            if ret_code == 1:
                p = st_plane[sp]
                sgn = 1.0 if st_side[sp] == 0 else -1.0
                ret_code = 2
                ret_frac = st_mf[sp]
                ret_nx = pn[p, 0] * sgn
                ret_ny = pn[p, 1] * sgn
                ret_nz = pn[p, 2] * sgn
                ret_pl = p
            sp -= 1
    return ret_code, ret_frac, ret_nx, ret_ny, ret_nz, ret_pl


@njit(cache=True)
def _trace_clear1(roots, cplane, cchild, pn, pd, x1, y1, z1, x2, y2, z2):
    """True iff the player hull-1 segment from (x1,y1,z1) to (x2,y2,z2) is completely empty."""
    for r in roots:
        code, _, _, _, _, _ = _rcheck_iter(r, cplane, cchild, pn, pd, x1, y1, z1, x2, y2, z2)
        if code != 0:
            return False
    return True


@njit(cache=True)
def _droptofloor_tree1(root, cplane, cchild, pn, pd, x, y, z1, z2):
    """Exact iterative QuakeWorld SV_RecursiveHullCheck for a vertical drop (x,y,z1)->(x,y,z2)
    on one clipnode tree. Matches PF_droptofloor semantics: starting in solid sets startsolid
    but clears allsolid if the trace reaches empty space before hitting a floor.
    Returns (status, startsolid, frac):
      status: 0 = normal trace (not allsolid), 1 = allsolid across segment,
              -1 = trace stack overflow (result unknown)
      startsolid: True iff the trace entered/started in CONTENTS_SOLID
      frac: impact fraction in [0, 1) on an empty->solid hit, or 1.0 if no impact
    """
    MAXD = 256
    st_num = np.empty(MAXD, np.int64)
    st_f1 = np.empty(MAXD, np.float64)
    st_f2 = np.empty(MAXD, np.float64)
    st_z1 = np.empty(MAXD, np.float64)
    st_z2 = np.empty(MAXD, np.float64)

    sp = 0
    num = root
    p1f = 0.0
    p2f = 1.0
    cz1 = z1
    cz2 = z2
    allsolid = True
    startsolid = False
    eps = 0.03125

    while True:
        while num >= 0:
            p = cplane[num]
            nx = pn[p, 0]
            ny = pn[p, 1]
            nz = pn[p, 2]
            dist = pd[p]
            base = nx * x + ny * y - dist
            t1 = base + nz * cz1
            t2 = base + nz * cz2
            if t1 >= 0.0 and t2 >= 0.0:
                num = cchild[num, 0]
                continue
            if t1 < 0.0 and t2 < 0.0:
                num = cchild[num, 1]
                continue
            frac = (t1 + eps) / (t1 - t2) if t1 < 0.0 else (t1 - eps) / (t1 - t2)
            if frac < 0.0:
                frac = 0.0
            elif frac > 1.0:
                frac = 1.0
            mf = p1f + (p2f - p1f) * frac
            mz = cz1 + (cz2 - cz1) * frac
            side = 1 if t1 < 0.0 else 0
            if sp >= MAXD:
                return -1, startsolid, 1.0
            st_num[sp] = cchild[num, 1 - side]
            st_f1[sp] = mf
            st_f2[sp] = p2f
            st_z1[sp] = mz
            st_z2[sp] = cz2
            sp += 1
            num = cchild[num, side]
            p2f = mf
            cz2 = mz

        if num != -2:
            allsolid = False
        else:
            startsolid = True

        if sp == 0:
            return (1 if allsolid else 0), startsolid, 1.0
        sp -= 1
        far_num = st_num[sp]
        mf = st_f1[sp]
        mz = st_z1[sp]
        if _clip(far_num, cplane, cchild, pn, pd, x, y, mz) != -2:
            num = far_num
            p1f = mf
            p2f = st_f2[sp]
            cz1 = mz
            cz2 = st_z2[sp]
            continue
        if allsolid:
            return 1, startsolid, 1.0
        return 0, startsolid, mf


@njit(cache=True)
def _droptofloor1(roots, cplane, cchild, pn, pd, x, y, z_start, max_drop=256.0):
    """Simulate QuakeWorld PlaceItem() -> droptofloor() in player hull-1 from (x, y, z_start)
    down to z_start - max_drop across world + func_wall models.
    Returns (code, hit_z):
      -1 = trace stack overflow (unknown)
      0 = no solid floor within max_drop (fraction == 1 -> droptofloor fails)
      1 = allsolid across the drop (droptofloor fails)
      2 = landed cleanly at hull-1 origin hit_z (resting box-bottom floor = hit_z - 24.0)
    """
    best_frac = 2.0
    overflow = False
    for r in roots:
        status, _, frac = _droptofloor_tree1(
            r, cplane, cchild, pn, pd, x, y, z_start, z_start - max_drop
        )
        if status == 1:
            return 1, z_start
        if status < 0:
            overflow = True
            continue
        if frac < 1.0 and frac < best_frac:
            best_frac = frac
    if overflow:
        return -1, z_start
    if best_frac < 1.0:
        return 2, z_start - best_frac * max_drop
    return 0, z_start - max_drop


@njit(cache=True)
def _climb_headroom1(roots, cplane, cchild, pn, pd, x, y, z0, max_climb):
    """Maximum clear upward hull-1 travel from (x, y, z0) up to max_climb (-1.0 if start is solid)."""
    best_frac = 1.0
    for r in roots:
        code, frac, _, _, _, _ = _rcheck_iter(r, cplane, cchild, pn, pd, x, y, z0, x, y, z0 + max_climb)
        if code == 1:
            return -1.0
        if code == 2 and frac < best_frac:
            best_frac = frac
    return best_frac * max_climb


@njit(cache=True)
def _sp_gap_arc_clear(roots, cplane, cchild, pn, pd, x, y, f, lx, ly, lf, g_eff, h_ceil, nseg):
    """Verify hull-1 clearance along a gravity-scaled, ceiling-clipped Quake 1 jump arc."""
    z_start = f + 24.5
    z_end = (lf + 24.5) if not _solid1(roots, cplane, cchild, pn, pd, lx, ly, lf + 24.5) else (lf + 24.0)
    dz = lf - f
    h_peak = (270.0 * 270.0) / (2.0 * g_eff)
    clipped = h_ceil < h_peak
    if clipped:
        hc = h_ceil if h_ceil > 0.0 else 0.0
        disc_up = 270.0 * 270.0 - 2.0 * g_eff * hc
        t_up = (270.0 - math.sqrt(disc_up if disc_up > 0.0 else 0.0)) / g_eff
        rem = hc - dz
        t_dn = math.sqrt(2.0 * (rem if rem > 0.0 else 0.0) / g_eff)
        t_tot = t_up + t_dn
    else:
        disc = 270.0 * 270.0 - 2.0 * g_eff * dz
        t_tot = (270.0 + math.sqrt(disc if disc > 0.0 else 0.0)) / g_eff
        t_up = t_tot
        hc = h_peak
    qx0, qy0, qz0 = x, y, z_start
    for seg in range(1, nseg + 1):
        u_s = seg / nseg
        qx1 = x + (lx - x) * u_s
        qy1 = y + (ly - y) * u_s
        if seg == nseg:
            qz1 = z_end
        else:
            t = u_s * t_tot
            if clipped and t > t_up:
                dt = t - t_up
                zf = f + hc - 0.5 * g_eff * dt * dt
            else:
                zf = f + 270.0 * t - 0.5 * g_eff * t * t
            qz1 = zf + 24.5
        if not _trace_clear1(roots, cplane, cchild, pn, pd, qx0, qy0, qz0, qx1, qy1, qz1):
            return False
        qx0, qy0, qz0 = qx1, qy1, qz1
    return True


@njit(cache=True)
def _seg_aabb_overlap(x0, y0, z0, x1, y1, z1, lo0, lo1, lo2, hi0, hi1, hi2):
    """Fraction in [0, 1] of segment (x0,y0,z0)->(x1,y1,z1) inside the open interior of AABB [lo, hi]."""
    dx = x1 - x0
    dy = y1 - y0
    dz = z1 - z0
    t0 = 0.0
    t1 = 1.0
    for k in range(3):
        if k == 0:
            a, d, lo, hi = x0, dx, lo0, hi0
        elif k == 1:
            a, d, lo, hi = y0, dy, lo1, hi1
        else:
            a, d, lo, hi = z0, dz, lo2, hi2
        if abs(d) < 1e-12:
            if not (lo < a < hi):
                return 0.0
        else:
            inv = 1.0 / d
            u0 = (lo - a) * inv
            u1 = (hi - a) * inv
            if u0 > u1:
                u0, u1 = u1, u0
            if u0 > t0:
                t0 = u0
            if u1 < t1:
                t1 = u1
            if t0 >= t1:
                return 0.0
    return t1 - t0 if t1 > t0 else 0.0


@njit(cache=True)
def _seg_aabb_hit_any(x0, y0, z0, x1, y1, z1, hurt_mn, hurt_mx):
    """True when 3D segment (x0,y0,z0)->(x1,y1,z1) intersects the open interior of any AABB."""
    nh = hurt_mn.shape[0]
    for h in range(nh):
        if _seg_aabb_overlap(
            x0, y0, z0, x1, y1, z1,
            hurt_mn[h, 0], hurt_mn[h, 1], hurt_mn[h, 2],
            hurt_mx[h, 0], hurt_mx[h, 1], hurt_mx[h, 2],
        ) > 0.0:
            return True
    return False


@njit(cache=True)
def _q1_check_drop_arcs(roots, cplane, cchild, pn, pd,
                        root0, nplane, nchild, lcont,
                        ray_src, arc_ray, arc_dst, arc_s, arc_band, arc_nseg,
                        hurt_mn, hurt_mx, hull_z, feet_probe):
    """Batch-verify Q1 hull-1 swept descending drop arcs (step 1 cell off rim at takeoff
    height, then sweep v_z0 = 0 parabola z(u) = f - u^2 * drop), suppressing consecutive
    same-height-band cells along a continuous lower floor."""
    n_rays = ray_src.shape[0]
    n_arcs = arc_ray.shape[0]
    ok_mask = np.zeros(n_arcs, np.bool_)
    if n_arcs == 0:
        return ok_mask
    has_hurt = hurt_mn.shape[0] > 0
    ray_z0 = np.full(n_rays, -1e30, np.float64)
    for r in range(n_rays):
        x, y, f, x_off, y_off = ray_src[r, 0], ray_src[r, 1], ray_src[r, 2], ray_src[r, 3], ray_src[r, 4]
        z0 = f + hull_z + 0.5
        if _solid1(roots, cplane, cchild, pn, pd, x, y, z0):
            z0 = f + hull_z
        if _trace_clear1(roots, cplane, cchild, pn, pd, x, y, z0, x_off, y_off, z0):
            if not has_hurt or not _seg_aabb_hit_any(x, y, f, x_off, y_off, f, hurt_mn, hurt_mx):
                ray_z0[r] = z0

    prev_b = np.empty(32, np.int32)
    cur_b = np.empty(32, np.int32)
    prev_n = 0
    cur_n = 0
    last_r = -1
    last_s = -1

    for a in range(n_arcs):
        r = arc_ray[a]
        z0 = ray_z0[r]
        if z0 < -1e20:
            continue
        s = arc_s[a]
        if r != last_r:
            last_r = r
            last_s = s
            prev_n = 0
            cur_n = 0
        elif s != last_s:
            if s == last_s + 1:
                for k in range(cur_n):
                    prev_b[k] = cur_b[k]
                prev_n = cur_n
            else:
                prev_n = 0
            cur_n = 0
            last_s = s

        band = arc_band[a]
        in_prev = False
        for k in range(prev_n):
            if prev_b[k] == band:
                in_prev = True
                break
        if in_prev:
            if cur_n < 32:
                cur_b[cur_n] = band
                cur_n += 1
            continue

        f = ray_src[r, 2]
        x_off = ray_src[r, 3]
        y_off = ray_src[r, 4]
        lx = arc_dst[a, 0]
        ly = arc_dst[a, 1]
        lf = arc_dst[a, 2]
        z_end = lf + hull_z + 0.5
        if _solid1(roots, cplane, cchild, pn, pd, lx, ly, z_end):
            z_end = lf + hull_z
        drop = f - lf
        nseg = arc_nseg[a]
        qx0, qy0, qz0 = x_off, y_off, z0
        hfz0 = f
        arc_ok = True
        for seg in range(1, nseg + 1):
            u_s = seg / nseg
            qx1 = x_off + (lx - x_off) * u_s
            qy1 = y_off + (ly - y_off) * u_s
            if seg == nseg:
                qz1 = z_end
                hfz1 = lf
            else:
                hfz1 = f - (u_s * u_s) * drop
                qz1 = hfz1 + hull_z + 0.5
            if not _trace_clear1(roots, cplane, cchild, pn, pd, qx0, qy0, qz0, qx1, qy1, qz1):
                arc_ok = False
                break
            c = _leaf(root0, nplane, nchild, lcont, pn, pd, qx1, qy1, qz1 - feet_probe)
            if c == -4 or c == -5:
                arc_ok = False
                break
            if has_hurt and _seg_aabb_hit_any(qx0, qy0, hfz0, qx1, qy1, hfz1, hurt_mn, hurt_mx):
                arc_ok = False
                break
            qx0, qy0, qz0 = qx1, qy1, qz1
            hfz0 = hfz1
        if arc_ok:
            ok_mask[a] = True
            if cur_n < 32:
                cur_b[cur_n] = band
                cur_n += 1
    return ok_mask


@njit(cache=True)
def _q2_check_drop_arcs(headnodes, model_origins, node_planes, node_children,
                        leaf_contents, leaf_firstbrush, leaf_numbrushes, leafbrushes,
                        brush_firstside, brush_numsides, brush_contents,
                        brushside_planes, brushside_texinfo, texinfo_flags,
                        plane_normals, plane_dists, plane_types,
                        ray_src, arc_ray, arc_dst, arc_s, arc_band, arc_nseg,
                        hurt_mn, hurt_mx, hurt_dmg, hurt_period, hurt_lethal,
                        walk_speed, gravity, hull_z, feet_probe,
                        bminx, bminy, bminz, bmaxx, bmaxy, bmaxz,
                        contentmask, haz_mask):
    """Batch-verify Q2 swept standing-box descending drop arcs (step 1 cell off rim at takeoff
    height, then sweep v_z0 = 0 parabola z(u) = f - u^2 * drop), suppressing consecutive
    same-height-band cells along a continuous lower floor. Active Q2 trigger_hurt volumes
    accumulate repeat ticks per Q2 g_trigger.c:hurt_touch (0.1s FRAMETIME or 1.0s SLOW)."""
    n_rays = ray_src.shape[0]
    n_arcs = arc_ray.shape[0]
    ok_mask = np.zeros(n_arcs, np.bool_)
    if n_arcs == 0:
        return ok_mask
    single = len(headnodes) == 1
    h0 = headnodes[0]
    nh = hurt_mn.shape[0]
    has_hurt = nh > 0
    hurt_tin = np.zeros(nh if has_hurt else 1, np.float64)
    ray_z0 = np.full(n_rays, -1e30, np.float64)
    for r in range(n_rays):
        x, y, f, x_off, y_off = ray_src[r, 0], ray_src[r, 1], ray_src[r, 2], ray_src[r, 3], ray_src[r, 4]
        z0 = f + hull_z + 0.5
        if single:
            if trace.q2_box_solid(
                h0, node_planes, node_children,
                leaf_firstbrush, leaf_numbrushes, leafbrushes,
                brush_firstside, brush_numsides, brush_contents,
                brushside_planes, plane_normals, plane_dists, plane_types,
                x, y, z0, bminx, bminy, bminz, bmaxx, bmaxy, bmaxz, contentmask,
            ):
                z0 = f + hull_z
            _, ss, frac, _, _, _, _, _, _, _, _, _, _ = trace.q2_box_trace(
                h0, node_planes, node_children,
                leaf_firstbrush, leaf_numbrushes, leafbrushes,
                brush_firstside, brush_numsides, brush_contents,
                brushside_planes, brushside_texinfo, texinfo_flags,
                plane_normals, plane_dists, plane_types,
                x, y, z0, x_off, y_off, z0,
                bminx, bminy, bminz, bmaxx, bmaxy, bmaxz, contentmask,
            )
        else:
            if trace.q2_box_solid_multi(
                headnodes, model_origins, node_planes, node_children,
                leaf_firstbrush, leaf_numbrushes, leafbrushes,
                brush_firstside, brush_numsides, brush_contents,
                brushside_planes, plane_normals, plane_dists, plane_types,
                x, y, z0, bminx, bminy, bminz, bmaxx, bmaxy, bmaxz, contentmask,
            ):
                z0 = f + hull_z
            _, ss, frac, _, _, _, _, _, _, _, _, _, _ = trace.q2_box_trace_multi(
                headnodes, model_origins, node_planes, node_children,
                leaf_firstbrush, leaf_numbrushes, leafbrushes,
                brush_firstside, brush_numsides, brush_contents,
                brushside_planes, brushside_texinfo, texinfo_flags,
                plane_normals, plane_dists, plane_types,
                x, y, z0, x_off, y_off, z0,
                bminx, bminy, bminz, bmaxx, bmaxy, bmaxz, contentmask,
            )
        if not ss and frac >= 1.0:
            rim_lethal = False
            if has_hurt:
                dt_rim = math.hypot(x_off - x, y_off - y) / walk_speed
                rim_dmg = 0.0
                for h in range(nh):
                    ov = _seg_aabb_overlap(
                        x, y, f, x_off, y_off, f,
                        hurt_mn[h, 0], hurt_mn[h, 1], hurt_mn[h, 2],
                        hurt_mx[h, 0], hurt_mx[h, 1], hurt_mx[h, 2],
                    )
                    if ov > 0.0:
                        tin = ov * dt_rim
                        ticks = 1 + int(math.floor(tin / hurt_period[h] + 1e-9))
                        rim_dmg += hurt_dmg[h] * ticks
                if rim_dmg >= hurt_lethal:
                    rim_lethal = True
            if not rim_lethal:
                ray_z0[r] = z0

    prev_b = np.empty(32, np.int32)
    cur_b = np.empty(32, np.int32)
    prev_n = 0
    cur_n = 0
    last_r = -1
    last_s = -1

    for a in range(n_arcs):
        r = arc_ray[a]
        z0 = ray_z0[r]
        if z0 < -1e20:
            continue
        s = arc_s[a]
        if r != last_r:
            last_r = r
            last_s = s
            prev_n = 0
            cur_n = 0
        elif s != last_s:
            if s == last_s + 1:
                for k in range(cur_n):
                    prev_b[k] = cur_b[k]
                prev_n = cur_n
            else:
                prev_n = 0
            cur_n = 0
            last_s = s

        band = arc_band[a]
        in_prev = False
        for k in range(prev_n):
            if prev_b[k] == band:
                in_prev = True
                break
        if in_prev:
            if cur_n < 32:
                cur_b[cur_n] = band
                cur_n += 1
            continue

        f = ray_src[r, 2]
        x_off = ray_src[r, 3]
        y_off = ray_src[r, 4]
        lx = arc_dst[a, 0]
        ly = arc_dst[a, 1]
        lf = arc_dst[a, 2]
        z_end = lf + hull_z + 0.5
        if single:
            if trace.q2_box_solid(
                h0, node_planes, node_children,
                leaf_firstbrush, leaf_numbrushes, leafbrushes,
                brush_firstside, brush_numsides, brush_contents,
                brushside_planes, plane_normals, plane_dists, plane_types,
                lx, ly, z_end, bminx, bminy, bminz, bmaxx, bmaxy, bmaxz, contentmask,
            ):
                z_end = lf + hull_z
        else:
            if trace.q2_box_solid_multi(
                headnodes, model_origins, node_planes, node_children,
                leaf_firstbrush, leaf_numbrushes, leafbrushes,
                brush_firstside, brush_numsides, brush_contents,
                brushside_planes, plane_normals, plane_dists, plane_types,
                lx, ly, z_end, bminx, bminy, bminz, bmaxx, bmaxy, bmaxz, contentmask,
            ):
                z_end = lf + hull_z
        drop = f - lf
        nseg = arc_nseg[a]
        dt_seg = 0.0
        if has_hurt:
            x_src = ray_src[r, 0]
            y_src = ray_src[r, 1]
            dt_rim = math.hypot(x_off - x_src, y_off - y_src) / walk_speed
            dt_seg = math.sqrt(2.0 * drop / gravity) / nseg
            for h in range(nh):
                ov = _seg_aabb_overlap(
                    x_src, y_src, f, x_off, y_off, f,
                    hurt_mn[h, 0], hurt_mn[h, 1], hurt_mn[h, 2],
                    hurt_mx[h, 0], hurt_mx[h, 1], hurt_mx[h, 2],
                )
                hurt_tin[h] = ov * dt_rim
        qx0, qy0, qz0 = x_off, y_off, z0
        hfz0 = f
        arc_ok = True
        for seg in range(1, nseg + 1):
            u_s = seg / nseg
            qx1 = x_off + (lx - x_off) * u_s
            qy1 = y_off + (ly - y_off) * u_s
            if seg == nseg:
                qz1 = z_end
                hfz1 = lf
            else:
                hfz1 = f - (u_s * u_s) * drop
                qz1 = hfz1 + hull_z + 0.5
            if single:
                _, ss, frac, _, _, _, _, _, _, _, _, _, _ = trace.q2_box_trace(
                    h0, node_planes, node_children,
                    leaf_firstbrush, leaf_numbrushes, leafbrushes,
                    brush_firstside, brush_numsides, brush_contents,
                    brushside_planes, brushside_texinfo, texinfo_flags,
                    plane_normals, plane_dists, plane_types,
                    qx0, qy0, qz0, qx1, qy1, qz1,
                    bminx, bminy, bminz, bmaxx, bmaxy, bmaxz, contentmask,
                )
                if ss or frac < 1.0:
                    arc_ok = False
                    break
                c = trace.q2_point_contents(
                    h0, node_planes, node_children, leaf_contents,
                    plane_normals, plane_dists, plane_types,
                    qx1, qy1, qz1 - feet_probe,
                )
            else:
                _, ss, frac, _, _, _, _, _, _, _, _, _, _ = trace.q2_box_trace_multi(
                    headnodes, model_origins, node_planes, node_children,
                    leaf_firstbrush, leaf_numbrushes, leafbrushes,
                    brush_firstside, brush_numsides, brush_contents,
                    brushside_planes, brushside_texinfo, texinfo_flags,
                    plane_normals, plane_dists, plane_types,
                    qx0, qy0, qz0, qx1, qy1, qz1,
                    bminx, bminy, bminz, bmaxx, bmaxy, bmaxz, contentmask,
                )
                if ss or frac < 1.0:
                    arc_ok = False
                    break
                c = trace.q2_point_contents_multi(
                    headnodes, model_origins, node_planes, node_children, leaf_contents,
                    plane_normals, plane_dists, plane_types,
                    qx1, qy1, qz1 - feet_probe,
                )
            if (c & haz_mask) != 0:
                arc_ok = False
                break
            if has_hurt:
                total_dmg = 0.0
                for h in range(nh):
                    ov = _seg_aabb_overlap(
                        qx0, qy0, hfz0, qx1, qy1, hfz1,
                        hurt_mn[h, 0], hurt_mn[h, 1], hurt_mn[h, 2],
                        hurt_mx[h, 0], hurt_mx[h, 1], hurt_mx[h, 2],
                    )
                    if ov > 0.0:
                        hurt_tin[h] += ov * dt_seg
                    tin = hurt_tin[h]
                    if tin > 0.0:
                        ticks = 1 + int(math.floor(tin / hurt_period[h] + 1e-9))
                        total_dmg += hurt_dmg[h] * ticks
                if total_dmg >= hurt_lethal:
                    arc_ok = False
                    break
            qx0, qy0, qz0 = qx1, qy1, qz1
            hfz0 = hfz1
        if arc_ok:
            ok_mask[a] = True
            if cur_n < 32:
                cur_b[cur_n] = band
                cur_n += 1
    return ok_mask


@njit(cache=True)
def _seg_tele_status(x0, y0, z0, x1, y1, z1, tx, ty, tz, tele_mn, tele_mx, tele_dst):
    """Classify hull-1 segment (x0,y0,z0)->(x1,y1,z1) against expanded trigger_teleport AABBs.
    Returns 0 (clear), 1 (cleanly entered landing trigger(s) sharing one destination before any
    other trigger), or -1 (blocked by an intervening or competing reset trigger)."""
    n_tele = tele_mn.shape[0]
    if n_tele == 0:
        return 0
    land_dst = -1
    land_conflict = False
    for k in range(n_tele):
        if (tele_mn[k, 0] < tx < tele_mx[k, 0]
                and tele_mn[k, 1] < ty < tele_mx[k, 1]
                and tele_mn[k, 2] < tz < tele_mx[k, 2]):
            d = tele_dst[k]
            if land_dst == -1:
                land_dst = d
            elif d != land_dst:
                land_conflict = True
    dx = x1 - x0
    dy = y1 - y0
    dz = z1 - z0
    non_land_t = 2.0
    land_t = 2.0
    for k in range(n_tele):
        bx0 = tele_mn[k, 0]
        by0 = tele_mn[k, 1]
        bz0 = tele_mn[k, 2]
        bx1 = tele_mx[k, 0]
        by1 = tele_mx[k, 1]
        bz1 = tele_mx[k, 2]
        is_land = (not land_conflict and land_dst != -1 and tele_dst[k] == land_dst)
        tmin = 0.0
        tmax = 1.0
        if abs(dx) < 1e-12:
            if x0 <= bx0 or x0 >= bx1:
                continue
        else:
            t1 = (bx0 - x0) / dx
            t2 = (bx1 - x0) / dx
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > tmin:
                tmin = t1
            if t2 < tmax:
                tmax = t2
            if tmin >= tmax:
                continue
        if abs(dy) < 1e-12:
            if y0 <= by0 or y0 >= by1:
                continue
        else:
            t1 = (by0 - y0) / dy
            t2 = (by1 - y0) / dy
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > tmin:
                tmin = t1
            if t2 < tmax:
                tmax = t2
            if tmin >= tmax:
                continue
        if abs(dz) < 1e-12:
            if z0 <= bz0 or z0 >= bz1:
                continue
        else:
            t1 = (bz0 - z0) / dz
            t2 = (bz1 - z0) / dz
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > tmin:
                tmin = t1
            if t2 < tmax:
                tmax = t2
            if tmin >= tmax:
                continue
        if is_land:
            if tmin < land_t:
                land_t = tmin
        else:
            if tmin < non_land_t:
                non_land_t = tmin
    if land_t > 1.0:
        return -1 if non_land_t <= 1.0 else 0
    if land_conflict or non_land_t <= land_t + 1e-6:
        return -1
    return 1


@njit(cache=True)
def _rj_arc_clear(roots, cplane, cchild, pn, pd, x1, y1, f1, x2, y2, f2, headroom, hull_z, gravity, tele_mn, tele_mx, tele_dst):
    """Check hull-1 ceiling & obstacle clearance for a rocket jump from (x1,y1,f1) to (x2,y2,f2).
    Tries Path A (steep vertical rise in takeoff column then clear ledge step-over) and falls back
    to Path B (6-segment ballistic parabola under gravity) for outward-arcing launches under lips."""
    z_start = f1 + hull_z + 0.5
    z_end = f2 + hull_z + 0.5
    z_apex = z_end + 4.0
    if headroom >= (z_apex - z_start):
        if (_trace_clear1(roots, cplane, cchild, pn, pd, x1, y1, z_apex, x2, y2, z_apex)
                and _trace_clear1(roots, cplane, cchild, pn, pd, x2, y2, z_apex, x2, y2, z_end)):
            st1 = _seg_tele_status(x1, y1, z_start, x1, y1, z_apex, x2, y2, z_end, tele_mn, tele_mx, tele_dst)
            if st1 == 1:
                return True
            if st1 == 0:
                st2 = _seg_tele_status(x1, y1, z_apex, x2, y2, z_apex, x2, y2, z_end, tele_mn, tele_mx, tele_dst)
                if st2 == 1:
                    return True
                if st2 == 0:
                    if _seg_tele_status(x2, y2, z_apex, x2, y2, z_end, x2, y2, z_end, tele_mn, tele_mx, tele_dst) >= 0:
                        return True
    dz_up = z_apex - z_start
    dz_dn = z_apex - z_end
    if dz_up <= 0.0:
        return False
    t_up = math.sqrt(2.0 * dz_up / gravity)
    t_dn = math.sqrt(2.0 * dz_dn / gravity)
    total_t = t_up + t_dn
    vz0 = gravity * t_up
    px, py, pz = x1, y1, z_start
    nseg = 6
    entered_tele = False
    for seg in range(1, nseg + 1):
        s = seg / nseg
        t = s * total_t
        qx = x1 + (x2 - x1) * s
        qy = y1 + (y2 - y1) * s
        qz = z_start + vz0 * t - 0.5 * gravity * t * t
        if not _trace_clear1(roots, cplane, cchild, pn, pd, px, py, pz, qx, qy, qz):
            return False
        if not entered_tele:
            st = _seg_tele_status(px, py, pz, qx, qy, qz, x2, y2, z_end, tele_mn, tele_mx, tele_dst)
            if st < 0:
                return False
            if st == 1:
                entered_tele = True
        px, py, pz = qx, qy, qz
    return True


@njit(cache=True)
def _build_rj_edges_numba(roots, cplane, cchild, pn, pd,
                          node_i, node_j, node_f, x0, y0, nx, ny,
                          col_start, col_count, col_nodes,
                          rj_max_z, rj_max_horiz, rj_time_cost, rj_health_cost, rj_health_weight,
                          hull_z, jump, gravity, walk_speed,
                          tele_mn, tele_mx, tele_dst):
    """Build hull-1 ceiling-checked rocket-jump climb edges, keeping the minimum-cost feasible
    landing per (16 angular sectors x 8 relative 32u height bands) around each launch node."""
    N = len(node_i)
    r_cells = int(math.ceil(rj_max_horiz / 16.0))
    max_h2 = rj_max_horiz * rj_max_horiz
    fixed_penalty = rj_time_cost * walk_speed + rj_health_cost * rj_health_weight

    # Precompute takeoff headroom once per node
    headroom = np.empty(N, np.float64)
    for u in range(N):
        ux = x0 + node_i[u] * 16.0 + 8.0
        uy = y0 + node_j[u] * 16.0 + 8.0
        headroom[u] = _climb_headroom1(roots, cplane, cchild, pn, pd, ux, uy, node_f[u] + hull_z + 0.5, rj_max_z + 16.0)

    # Offsets sorted by squared distance ascending so closest feasible targets prune distant traces
    max_off = (2 * r_cells + 1) * (2 * r_cells + 1)
    off_di = np.empty(max_off, np.int64)
    off_dj = np.empty(max_off, np.int64)
    off_h = np.empty(max_off, np.float64)
    off_sec = np.empty(max_off, np.int64)
    n_off = 0
    for di in range(-r_cells, r_cells + 1):
        for dj in range(-r_cells, r_cells + 1):
            if di == 0 and dj == 0:
                continue
            h2 = (di * 16.0) ** 2 + (dj * 16.0) ** 2
            if h2 <= max_h2 + 1e-6:
                off_di[n_off] = di
                off_dj[n_off] = dj
                off_h[n_off] = math.sqrt(h2)
                ang = math.atan2(float(dj), float(di))
                if ang < 0.0:
                    ang += 2.0 * math.pi
                sec = int(ang / (2.0 * math.pi) * 16.0)
                if sec >= 16:
                    sec = 15
                off_sec[n_off] = sec
                n_off += 1
    order = np.argsort(off_h[:n_off])
    s_di = off_di[order]
    s_dj = off_dj[order]
    s_h = off_h[order]
    s_sec = off_sec[order]

    out_u = []
    out_v = []
    out_c = []
    best_cost = np.empty((16, 8), np.float64)
    best_node = np.empty((16, 8), np.int64)

    for u in range(N):
        hr = headroom[u]
        if hr < 0.0:
            continue
        ui = node_i[u]
        uj = node_j[u]
        uf = node_f[u]
        ux = x0 + ui * 16.0 + 8.0
        uy = y0 + uj * 16.0 + 8.0
        for s in range(16):
            for b in range(8):
                best_cost[s, b] = 1e18
                best_node[s, b] = -1
        any_found = False
        for oi in range(n_off):
            ti = ui + s_di[oi]
            tj = uj + s_dj[oi]
            if ti < 0 or ti >= nx or tj < 0 or tj >= ny:
                continue
            cell_idx = ti * ny + tj
            cnt = col_count[cell_idx]
            if cnt == 0:
                continue
            start = col_start[cell_idx]
            horiz = s_h[oi]
            sec = s_sec[oi]
            vx = x0 + ti * 16.0 + 8.0
            vy = y0 + tj * 16.0 + 8.0
            for k in range(start, start + cnt):
                v = col_nodes[k]
                dz = node_f[v] - uf
                if dz <= jump or dz > rj_max_z:
                    continue
                band = int((dz - jump) / 32.0)
                if band < 0:
                    band = 0
                elif band > 7:
                    band = 7
                t_up = math.sqrt(2.0 * (dz + 4.0) / gravity)
                t_dn = math.sqrt(2.0 * 4.0 / gravity)
                flight = (t_up + t_dn) * walk_speed
                cost = (horiz if horiz > flight else flight) + fixed_penalty
                if cost >= best_cost[sec, band]:
                    continue
                if _rj_arc_clear(roots, cplane, cchild, pn, pd, ux, uy, uf, vx, vy, node_f[v], hr, hull_z, gravity, tele_mn, tele_mx, tele_dst):
                    best_cost[sec, band] = cost
                    best_node[sec, band] = v
                    any_found = True
        if any_found:
            for s in range(16):
                for b in range(8):
                    if best_node[s, b] >= 0:
                        out_u.append(u)
                        out_v.append(best_node[s, b])
                        out_c.append(best_cost[s, b])
    return out_u, out_v, out_c


@njit(cache=True)
def _trace_wall1(roots, cplane, cchild, pn, pd, x, y, f, dx, dy, maxd, hull_z, step):
    """Trace horizontally along (dx, dy) in player hull 1 from floor f, stepping over
    walkable steps <= step so stair treads do not read as walls."""
    z_base = f + hull_z + 1.0
    z_step = f + hull_z + step + 0.5
    cur_d = 0.0
    z_cur = z_base
    for _ in range(4):
        if cur_d >= maxd:
            return False, maxd, 0.0, 0.0, 0.0, -1
        sx = x + dx * cur_d
        sy = y + dy * cur_d
        ex = x + dx * maxd
        ey = y + dy * maxd
        best_frac = 2.0
        best_nx = 0.0
        best_ny = 0.0
        best_nz = 0.0
        best_p = -1
        for r in roots:
            c, fr, nx, ny, nz, pl = _rcheck_iter(r, cplane, cchild, pn, pd, sx, sy, z_cur, ex, ey, z_cur)
            if c == 2 and fr < best_frac:
                best_frac = fr
                best_nx = nx
                best_ny = ny
                best_nz = nz
                best_p = pl
        if best_p < 0:
            return False, maxd, 0.0, 0.0, 0.0, -1
        hit_d = cur_d + best_frac * (maxd - cur_d)
        if z_cur == z_base:
            px = x + dx * (hit_d + 1.0)
            py = y + dy * (hit_d + 1.0)
            if not _solid1(roots, cplane, cchild, pn, pd, px, py, z_step):
                cur_d = hit_d + 1.0
                z_cur = z_step
                continue
        return True, hit_d, best_nx, best_ny, best_nz, best_p
    return False, maxd, 0.0, 0.0, 0.0, -1


@njit(cache=True)
def _scan_passages_numba(roots, cplane, cchild, pn, pd, xs, ys, fs, max_spare, hull_z, step, hull_half):
    """Probe 8 opposing ray pairs per reachable player-hull node to find pinches where the
    32x32 player fits with < max_spare lateral clearance between two opposing vertical solids."""
    M = len(xs)
    dirs = np.zeros((8, 2), np.float64)
    for a in range(8):
        ang = a * math.pi / 8.0
        dirs[a, 0] = math.cos(ang)
        dirs[a, 1] = math.sin(ang)

    out_idx = []
    out_spare = []
    out_phys = []
    out_h1 = []
    out_h2 = []
    out_n1 = []
    out_n2 = []

    for k in range(M):
        x, y, f = xs[k], ys[k], fs[k]
        best_s = 1e9
        best_phys = 1e9
        best_h1 = (0.0, 0.0)
        best_h2 = (0.0, 0.0)
        best_n1 = (0.0, 0.0)
        best_n2 = (0.0, 0.0)
        found = False
        for a in range(8):
            dx, dy = dirs[a, 0], dirs[a, 1]
            hit1, d1, n1x, n1y, n1z, p1 = _trace_wall1(roots, cplane, cchild, pn, pd, x, y, f, dx, dy, max_spare, hull_z, step)
            if not hit1 or d1 >= max_spare:
                continue
            if abs(n1z) >= 0.7:
                continue
            c1 = -(n1x * dx + n1y * dy)
            if c1 < 0.5:
                continue
            hit2, d2, n2x, n2y, n2z, p2 = _trace_wall1(roots, cplane, cchild, pn, pd, x, y, f, -dx, -dy, max_spare - d1, hull_z, step)
            if not hit2:
                continue
            tot = d1 + d2
            if tot >= max_spare:
                continue
            if abs(n2z) >= 0.7:
                continue
            c2 = n2x * dx + n2y * dy
            if c2 < 0.5:
                continue
            if n1x * n2x + n1y * n2y > -0.5:
                continue
            e1 = hull_half * (abs(n1x) + abs(n1y))
            e2 = hull_half * (abs(n2x) + abs(n2y))
            h1x = x + dx * d1 - n1x * e1
            h1y = y + dy * d1 - n1y * e1
            h2x = x - dx * d2 - n2x * e2
            h2y = y - dy * d2 - n2y * e2
            phys = tot + e1 / c1 + e2 / c2
            if tot < best_s:
                best_s = tot
                best_phys = phys
                best_h1 = (h1x, h1y)
                best_h2 = (h2x, h2y)
                best_n1 = (n1x, n1y)
                best_n2 = (n2x, n2y)
                found = True
        if found:
            out_idx.append(k)
            out_spare.append(best_s)
            out_phys.append(best_phys)
            out_h1.append(best_h1)
            out_h2.append(best_h2)
            out_n1.append(best_n1)
            out_n2.append(best_n2)
    return out_idx, out_spare, out_phys, out_h1, out_h2, out_n1, out_n2


def _scan_passages(roots, cplane, cchild, pn, pd, xs, ys, fs, max_spare,
                   hull_z=None, step=None, hull_half=None):
    """Python wrapper forwarding live game-physics values into the cached numba kernel."""
    return _scan_passages_numba(
        roots, cplane, cchild, pn, pd, xs, ys, fs, max_spare,
        float(HULL_Z) if hull_z is None else float(hull_z),
        float(STEP) if step is None else float(step),
        float(HULL_HALF) if hull_half is None else float(hull_half),
    )


@njit(cache=True)
def _hull0_blocked(roots0, nplane, nchild, lcont, pn, pd, x, y, z):
    """True when hull-0 visual geometry blocks at (x, y, z) (world solid/sky/slime/lava or func_wall solid)."""
    c0 = _leaf(roots0[0], nplane, nchild, lcont, pn, pd, x, y, z)
    if c0 == -2 or c0 == -4 or c0 == -5 or c0 == -6:
        return True
    for k in range(1, len(roots0)):
        if _leaf(roots0[k], nplane, nchild, lcont, pn, pd, x, y, z) == -2:
            return True
    return False


@njit(cache=True)
def _hull0_blocked_cell(roots0, nplane, nchild, lcont, pn, pd, x, y, z):
    """True when hull-0 visual geometry blocks at the 16u cell center or any +/-6.5u axial sub-sample
    (1.5, 8.0, and 14.5u inside each cell). Guarantees walls >6.5u thick (all >=8u) at any offset
    and >3u (>=4u on integer grids) grid-line-straddling partitions; thinner walls/grates strictly
    between sample points (e.g. <=6u at x[2,6] or <=2u at x[-1,1]) can be missed."""
    if _hull0_blocked(roots0, nplane, nchild, lcont, pn, pd, x, y, z):
        return True
    if _hull0_blocked(roots0, nplane, nchild, lcont, pn, pd, x - 6.5, y, z):
        return True
    if _hull0_blocked(roots0, nplane, nchild, lcont, pn, pd, x + 6.5, y, z):
        return True
    if _hull0_blocked(roots0, nplane, nchild, lcont, pn, pd, x, y - 6.5, z):
        return True
    if _hull0_blocked(roots0, nplane, nchild, lcont, pn, pd, x, y + 6.5, z):
        return True
    return False


@njit(cache=True)
def _hull0_cell_is_hazard(root0, nplane, nchild, lcont, pn, pd, x, y, z):
    """True when any of the 5 sub-cell sample points rests in lava (-5) or slime (-4)."""
    c = _leaf(root0, nplane, nchild, lcont, pn, pd, x, y, z)
    if c == -4 or c == -5:
        return True
    c = _leaf(root0, nplane, nchild, lcont, pn, pd, x - 6.5, y, z)
    if c == -4 or c == -5:
        return True
    c = _leaf(root0, nplane, nchild, lcont, pn, pd, x + 6.5, y, z)
    if c == -4 or c == -5:
        return True
    c = _leaf(root0, nplane, nchild, lcont, pn, pd, x, y - 6.5, z)
    if c == -4 or c == -5:
        return True
    c = _leaf(root0, nplane, nchild, lcont, pn, pd, x, y + 6.5, z)
    return c == -4 or c == -5


@njit(cache=True)
def _scan_hull0_spans_numba(roots0, nplane, nchild, lcont, pn, pd, x0, y0, col_ij, zlo, zhi):
    """Scan hull-0 open vertical intervals (EMPTY/WATER) on requested 16u grid columns col_ij (M x 2).
    Uses a 5-point axial sub-cell stencil (center + +/-6.5u, guaranteeing walls >6.5u / >=8u thick
    at any offset and >3u / >=4u grid-line-straddling partitions; thinner walls strictly between
    samples may be missed), and flags intervals resting directly on lava (-5) or slime (-4) so
    hazard surfaces are not treated as walkable sills."""
    M = col_ij.shape[0]
    K = int((zhi - zlo) / 4.0) + 2
    out_i = []
    out_j = []
    out_a = []
    out_b = []
    out_haz = []
    for idx in range(M):
        i = col_ij[idx, 0]
        j = col_ij[idx, 1]
        x = x0 + i * 16.0 + 8.0
        y = y0 + j * 16.0 + 8.0
        prev = True
        in_open = False
        cur_a = 0.0
        for k in range(K):
            z = zlo + k * 4.0
            s = _hull0_blocked_cell(roots0, nplane, nchild, lcont, pn, pd, x, y, z)
            if prev and not s:
                a, b = z - 4.0, z
                for _ in range(7):
                    m = 0.5 * (a + b)
                    if _hull0_blocked_cell(roots0, nplane, nchild, lcont, pn, pd, x, y, m):
                        a = m
                    else:
                        b = m
                cur_a = b
                in_open = True
            elif not prev and s and in_open:
                a, b = z - 4.0, z
                for _ in range(7):
                    m = 0.5 * (a + b)
                    if _hull0_blocked_cell(roots0, nplane, nchild, lcont, pn, pd, x, y, m):
                        b = m
                    else:
                        a = m
                if a - cur_a >= 8.0:
                    is_haz = _hull0_cell_is_hazard(roots0[0], nplane, nchild, lcont, pn, pd, x, y, cur_a - 1.0)
                    out_i.append(i)
                    out_j.append(j)
                    out_a.append(cur_a)
                    out_b.append(a)
                    out_haz.append(1 if is_haz else 0)
                in_open = False
            prev = s
    return out_i, out_j, out_a, out_b, out_haz


@njit(cache=True)
def _solid0_visual_support(roots0, nplane, nchild, lcont, pn, pd, x, y, z):
    """True when hull-0 visual geometry supports (x, y, z): world solid/sky or func_wall/illusionary solid."""
    c0 = _leaf(roots0[0], nplane, nchild, lcont, pn, pd, x, y, z)
    if c0 == -2 or c0 == -6:
        return True
    for k in range(1, len(roots0)):
        if _leaf(roots0[k], nplane, nchild, lcont, pn, pd, x, y, z) == -2:
            return True
    return False


@njit(cache=True)
def _scan_floating_clip_q1_numba(roots0, nplane, nchild, lcont, pn, pd, xs, ys, fs, max_gap, hull_inset):
    """Return indices of reachable Q1 hull-1 floor nodes with no hull-0 visible floor support
    within `max_gap` units below `f` (catches carved-away clipped stairs and invisible floating
    CLIP bridges over open visual air).

    After fast center and coarse 5x5 checks, searches every 2u out to 20u horizontally before
    flagging so angled-pillar hull-1 corner overhangs and thin visible beams/rails pass, while
    ignoring any point still solid above floor height (`f + 1.5`) so side walls never count as
    floor support without misclassifying gently sloped visible ledges."""
    M = len(xs)
    offs = np.array((-hull_inset, -8.0, 0.0, 8.0, hull_inset), dtype=np.float64)
    # Sample every 2u strictly below max_gap plus max_gap + 0.25 so a visible floor
    # sitting exactly max_gap below f (plane boundary d == 0 -> empty in _leaf, plus up to
    # 0.125u bisection slack from _scan) counts as solid, matching strict `> max_gap`.
    n_z = int(max_gap // 2.0)
    if n_z < 0:
        n_z = 0
    z_depths = np.empty(n_z + 1, dtype=np.float64)
    n_zd = 0
    for zi in range(1, n_z + 1):
        dz_v = zi * 2.0
        if dz_v < max_gap:
            z_depths[n_zd] = dz_v
            n_zd += 1
    z_depths[n_zd] = max_gap + 0.25
    n_zd += 1
    out = []
    for k in range(M):
        x = xs[k]
        y = ys[k]
        f = fs[k]
        wall_z = f + 1.5
        # Fast path 1: flat visible floor directly under cell center.
        if _solid0_visual_support(roots0, nplane, nchild, lcont, pn, pd, x, y, f - 1.0):
            continue
        # Fast path 2: stairs(..., clip=True) step directly under center within max_gap.
        hit = False
        for zi in range(n_zd):
            dz = z_depths[zi]
            if _solid0_visual_support(roots0, nplane, nchild, lcont, pn, pd, x, y, f - dz):
                hit = True
                break
        if hit:
            continue
        # Fast path 3: ordinary balcony/ledge overhang at z = f - 1.0 across coarse 5x5 footprint.
        for xi in range(5):
            dx = offs[xi]
            for yi in range(5):
                dy = offs[yi]
                if dx == 0.0 and dy == 0.0:
                    continue
                if (_solid0_visual_support(roots0, nplane, nchild, lcont, pn, pd, x + dx, y + dy, f - 1.0)
                        and not _solid0_visual_support(roots0, nplane, nchild, lcont, pn, pd, x + dx, y + dy, wall_z)):
                    hit = True
                    break
            if hit:
                break
        if hit:
            continue
        # Dense fallback: search every 2u out to 20u horizontally, ignoring points still solid
        # above floor height (walls). Pass 1 checks flat floor height (f - 1.0) for angled
        # pillars/ledges and narrow visible beams; Pass 2 checks lower depths up to max_gap.
        for ix in range(-10, 11):
            px = x + ix * 2.0
            for iy in range(-10, 11):
                py = y + iy * 2.0
                if (_solid0_visual_support(roots0, nplane, nchild, lcont, pn, pd, px, py, f - 1.0)
                        and not _solid0_visual_support(roots0, nplane, nchild, lcont, pn, pd, px, py, wall_z)):
                    hit = True
                    break
            if hit:
                break
        if hit:
            continue
        for ix in range(-10, 11):
            px = x + ix * 2.0
            for iy in range(-10, 11):
                py = y + iy * 2.0
                if _solid0_visual_support(roots0, nplane, nchild, lcont, pn, pd, px, py, wall_z):
                    continue
                for zi in range(n_zd):
                    dz = z_depths[zi]
                    if _solid0_visual_support(roots0, nplane, nchild, lcont, pn, pd, px, py, f - dz):
                        hit = True
                        break
                if hit:
                    break
            if hit:
                break
        if not hit:
            out.append(k)
    return out


@njit(cache=True)
def _scan_floating_clip_q2_numba(
    headnodes, model_origins, node_planes, node_children,
    leaf_firstbrush, leaf_numbrushes, leafbrushes,
    brush_firstside, brush_numsides, brush_contents,
    brushside_planes, brushside_texinfo, texinfo_flags,
    plane_normals, plane_dists, plane_types,
    xs, ys, fs, max_gap, hull_half, xy_ofs, contentmask,
):
    """Return indices of reachable Q2 MASK_PLAYERSOLID floor nodes whose full 32x32 player footprint
    sweeps `> max_gap` units downward through MASK_SOLID without hitting any visible solid/window."""
    M = len(xs)
    out = []
    for k in range(M):
        x = xs[k] + xy_ofs
        y = ys[k] + xy_ofs
        f = fs[k]
        # Sweep 0.25u past max_gap to absorb q2_scan_floors' +DIST_EPSILON floor offset and
        # CM_ClipBoxToBrush's DIST_EPSILON plane margin so an exact max_gap (24u) gap passes.
        allsolid, startsolid, frac, _ex, _ey, _ez, _nx, _ny, _nz, _d, _pl, _sf, _ct = trace.q2_box_trace_multi(
            headnodes, model_origins, node_planes, node_children,
            leaf_firstbrush, leaf_numbrushes, leafbrushes,
            brush_firstside, brush_numsides, brush_contents,
            brushside_planes, brushside_texinfo, texinfo_flags,
            plane_normals, plane_dists, plane_types,
            x, y, f + 1.0,
            x, y, f - max_gap - 0.25,
            -hull_half, -hull_half, 0.0,
            hull_half, hull_half, 1.0,
            contentmask,
        )
        if not allsolid and not startsolid and frac >= 1.0:
            out.append(k)
    return out


def _scan_floating_clip_floors(B, nodes, R, x0, y0, roots0, S0, *, game=None, max_gap=FLOATING_CLIP_MAX_GAP):
    """Detect reachable player-hull walkable floors supported only by invisible CLIP / PLAYERCLIP
    brushes over > `max_gap` units of open visual air (hull 0 in Q1; MASK_SOLID in Q2).

    On Q2, sweeps the full player width (`hull_half = 16.0`) matching `scan_floors`: flush side
    walls still cannot count as floor support because vertical brushes strictly outside the
    standing player box have `d1 == d2 > 0` in `CM_ClipBoxToBrush`, while angled pillars, ledge
    edges, 45-degree ramps, glass (`CONTENTS_WINDOW`), and valid `stairs(..., clip=True)` pass.
    """
    reach_ids = np.nonzero(R)[0]
    if not len(reach_ids):
        return []
    g = (games.Q2 if B.is_q2 else games.QW) if game is None else game
    hull_half = float(g.standing_box.width) / 2.0
    hull_inset = hull_half - 0.25
    rxs = np.array([x0 + nodes[n][0] * C + 8.0 for n in reach_ids], np.float64)
    rys = np.array([y0 + nodes[n][1] * C + 8.0 for n in reach_ids], np.float64)
    rfs = np.array([float(nodes[n][2]) for n in reach_ids], np.float64)

    if B.is_q2:
        col = B.col
        tr = B.tracer
        bad_idx = _scan_floating_clip_q2_numba(
            tr.headnodes, tr.model_origins, col.node_planes, col.node_children,
            col.leaf_firstbrush, col.leaf_numbrushes, col.leafbrushes,
            col.brush_firstside, col.brush_numsides, col.brush_contents,
            col.brushside_planes, col.brushside_texinfo, col.texinfo_flags,
            col.plane_normals, col.plane_dists, col.plane_types,
            rxs, rys, rfs, float(max_gap), hull_half,
            float(trace.Q2_SCAN_XY_OFFSET), np.int32(trace.MASK_SOLID),
        )
    else:
        vis_roots = list(roots0)
        for e in B.ents:
            if e.get('classname') == 'func_illusionary':
                mi = model_index(e)
                if mi and mi < len(B.models):
                    h0 = int(B.models[mi]['h'][0])
                    if h0 not in vis_roots:
                        vis_roots.append(h0)
        vis_roots_arr = np.array(vis_roots, np.int64)
        bad_idx = _scan_floating_clip_q1_numba(
            vis_roots_arr, B.nplane, B.nchild, B.lcont, B.pn, B.pd,
            rxs, rys, rfs, float(max_gap), hull_inset,
        )
    if not len(bad_idx):
        return []

    z_world_min = float(B.models[0]['mn'][2]) - 8.0
    flagged = {}
    by_col = defaultdict(list)
    for ri in bad_idx:
        n_id = int(reach_ids[int(ri)])
        gi, gj, f = nodes[n_id]
        f = float(f)
        cx, cy = float(rxs[int(ri)]), float(rys[int(ri)])
        if B.is_q2:
            tr_drop = B.tracer.box_trace(
                (cx + trace.Q2_SCAN_XY_OFFSET, cy + trace.Q2_SCAN_XY_OFFSET, f + 1.0),
                (cx + trace.Q2_SCAN_XY_OFFSET, cy + trace.Q2_SCAN_XY_OFFSET, z_world_min),
                box=((-hull_half, -hull_half, 0.0), (hull_half, hull_half, 1.0)),
                mask=trace.MASK_SOLID,
            )
            gap = max(float(max_gap), f - float(tr_drop.endpos[2]))
        else:
            gap = float(max_gap)
            z_probe = f - float(max_gap) - 0.5
            while z_probe >= z_world_min:
                if _solid0_visual_support(
                    vis_roots_arr, B.nplane, B.nchild, B.lcont, B.pn, B.pd, cx, cy, z_probe,
                ):
                    gap = max(float(max_gap), f - (z_probe + 0.5))
                    break
                z_probe -= 1.0
            else:
                gap = max(float(max_gap), f - z_world_min)
        gz = round(f)
        key = (int(gi), int(gj), gz)
        prev = flagged.get(key)
        if prev is None or gap > prev[1]:
            flagged[key] = (f, gap)
        if gz not in by_col[(int(gi), int(gj))]:
            by_col[(int(gi), int(gj))].append(gz)

    seen = set()
    comps = []
    for key in sorted(flagged):
        if key in seen:
            continue
        comp = []
        st = [key]
        seen.add(key)
        while st:
            ci, cj, cz = st.pop()
            f_val, g_val = flagged[(ci, cj, cz)]
            comp.append((ci, cj, f_val, g_val))
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    for nz in by_col.get((ci + di, cj + dj), ()):
                        nk = (ci + di, cj + dj, nz)
                        if nk not in seen and abs(nz - cz) <= 24:
                            seen.add(nk)
                            st.append(nk)
        xs_c = [x0 + ci * C for ci, _cj, _fv, _gv in comp]
        ys_c = [y0 + cj * C for _ci, cj, _fv, _gv in comp]
        zs_c = [fv for _ci, _cj, fv, _gv in comp]
        max_g = max(gv for _ci, _cj, _fv, gv in comp)
        comps.append(dict(
            x0=round(min(xs_c)), x1=round(max(xs_c) + C),
            y0=round(min(ys_c)), y1=round(max(ys_c) + C),
            zlo=round(min(zs_c), 1) + 0.0, zhi=round(max(zs_c), 1) + 0.0,
            cells=len(comp),
            area=len(comp) * C * C,
            max_gap=round(max_g, 1) + 0.0,
        ))
    comps.sort(key=lambda c_: (-c_['area'], c_['x0'], c_['y0'], c_['zlo']))
    return comps


def _scan_vertical_openings(B, nodes, R, adj, x0, y0, nx, ny, roots0, S1, LC, *,
                            game=None, min_height=DECEPTIVE_VOPEN_MIN, min_span=DECEPTIVE_VOPEN_MIN_SPAN):
    """Detect wide (>= min_span) sub-hull vertical openings in [min_height, standing_height]
    where hull-0 visual geometry looks passable between reachable floor/water zones but hull 1 blocks.

    Hull-0 sampling uses a 5-point axial sub-cell stencil (1.5 / 8.0 / 14.5u per 16u cell),
    guaranteeing >=8u (>6.5u) walls at any offset and >3u (>=4u) grid-line-straddling partitions;
    thinner walls/grates sitting strictly between sample points (e.g. <=6u inside a cell or <=2u
    centered on a grid line) may be missed. Skipped for games with crouching (e.g. Quake 2's 28u
    ducked box).
    """
    if B.is_q2:
        return []
    g = games.QW if game is None else game
    if g.ducked_box is not None:
        return []
    reach_ids = np.nonzero(R)[0]
    if not len(reach_ids):
        return []

    head_h = float(g.standing_height)
    hull_z = float(-g.standing_box.mins[2])
    jump_h = float(g.jump_height)

    reach_by_col = defaultdict(list)
    water_top_by_node = {}
    for n in reach_ids:
        i, j, f = nodes[n]
        f = float(f)
        reach_by_col[(i, j)].append((int(n), f))
        cx, cy = x0 + i * C + 8.0, y0 + j * C + 8.0
        if LC(cx, cy, f + 8.0) == -3 or LC(cx, cy, f + 32.0) == -3:
            zt = f + 8.0 if LC(cx, cy, f + 8.0) == -3 else f + 32.0
            while zt < f + 512.0 and LC(cx, cy, zt) == -3 and not S1(cx, cy, zt + hull_z):
                zt += 16.0
            water_top_by_node[int(n)] = zt

    # Dilate reachable columns by 8 cells so hull-0 covers adjacent overhangs, jambs, and lintels
    mask = np.zeros((nx, ny), dtype=np.bool_)
    for i, j in reach_by_col:
        if 0 <= i < nx and 0 <= j < ny:
            mask[i, j] = True
    dil = mask.copy()
    for _ in range(8):
        nb = dil.copy()
        nb[1:, :] |= dil[:-1, :]
        nb[:-1, :] |= dil[1:, :]
        nb[:, 1:] |= dil[:, :-1]
        nb[:, :-1] |= dil[:, 1:]
        dil = nb
    ci_arr, cj_arr = np.nonzero(dil)
    if not len(ci_arr):
        return []
    col_ij = np.column_stack((ci_arr, cj_arr)).astype(np.int64)
    m0 = B.models[0]
    zlo = float(m0['mn'][2]) - 8.0
    zhi = float(m0['mx'][2]) + 16.0
    oi, oj, oa, ob, ohaz = _scan_hull0_spans_numba(
        roots0, B.nplane, B.nchild, B.lcont, B.pn, B.pd,
        float(x0), float(y0), col_ij, zlo, zhi,
    )
    H0 = defaultdict(list)
    H0_haz = set()
    for k in range(len(oi)):
        key_c = (int(oi[k]), int(oj[k]))
        s_idx = len(H0[key_c])
        H0[key_c].append((float(oa[k]), float(ob[k])))
        if ohaz[k]:
            H0_haz.add((key_c[0], key_c[1], s_idx))

    def _find_reach_in_col(ci, cj, cur_a, cur_b, open_hi=None):
        for n_id, f in reach_by_col.get((ci, cj), ()):
            if cur_a - 4.0 <= f <= cur_b - 8.0:
                if open_hi is not None and f > open_hi - min_height + 0.5:
                    continue
                return (n_id, ci, cj, f, cur_a, cur_b, water_top_by_node.get(n_id))
        return None

    def find_side_reach(i, j, a, b, di, dj, max_back=2, open_hi=None):
        """Walk up to max_back cells along (di, dj) through open hull-0 space to find a reachable
        hull-1 floor/water node serving (i, j) (checking +/-1 lateral neighbor at jamb walls)."""
        cur_a, cur_b = a, b
        lat_dirs = ((-dj, di), (dj, -di))
        for step_k in range(0, max_back + 1):
            ci, cj = i + step_k * di, j + step_k * dj
            if step_k > 0:
                spans = H0.get((ci, cj))
                if not spans:
                    break
                ov = [(sa, sb) for sa, sb in spans if min(sb, cur_b) - max(sa, cur_a) >= min_height - 0.15]
                if not ov:
                    break
                cur_a, cur_b = max(ov, key=lambda s: min(s[1], cur_b) - max(s[0], cur_a))
            hit = _find_reach_in_col(ci, cj, cur_a, cur_b, open_hi=open_hi)
            if hit is not None:
                return hit
            # At jamb-adjacent cells (8u from a side wall), hull-1 nodes sit 1 cell laterally inward
            for ldi, ldj in lat_dirs:
                li, lj = ci + ldi, cj + ldj
                lspans = H0.get((li, lj))
                if not lspans:
                    continue
                lov = [(sa, sb) for sa, sb in lspans if min(sb, cur_b) - max(sa, cur_a) >= min_height - 0.15]
                if not lov:
                    continue
                la, lb = max(lov, key=lambda s: min(s[1], cur_b) - max(s[0], cur_a))
                hit = _find_reach_in_col(li, lj, la, lb, open_hi=open_hi)
                if hit is not None:
                    return hit
        return None

    def hull1_blocks(iA, jA, iB, jB, z_lo):
        ax, ay = x0 + iA * C + 8.0, y0 + jA * C + 8.0
        bx, by = x0 + iB * C + 8.0, y0 + jB * C + 8.0
        dist = math.hypot(bx - ax, by - ay)
        steps = max(2, int(math.ceil(dist / 8.0)))
        z_test = z_lo + hull_z + 0.5
        for s in range(0, steps + 1):
            t = s / steps
            if S1(ax + (bx - ax) * t, ay + (by - ay) * t, z_test):
                return True
        return False

    def short_hull1_connected(nA, nB, max_hops=3):
        if nA == nB:
            return True
        seen = {nA}
        frontier = [nA]
        for _ in range(max_hops):
            nxt = []
            for u in frontier:
                for v, _cost, kind in adj[u]:
                    if kind in ('tele', 'pad', 'plat'):
                        continue
                    if v == nB:
                        return True
                    if v not in seen:
                        seen.add(v)
                        nxt.append(v)
            frontier = nxt
            if not frontier:
                break
        return False

    def _side_can_reach_sill(f, wt, lo):
        return (lo <= f + jump_h + 0.5) or (wt is not None and lo <= wt + 32.5)

    # 1. Step-lip-to-ceiling-overhang pinches (direct boundary step_d=1 and 16u-inset step_d=2)
    overhang_edges = defaultdict(dict)
    for (i, j), spansA in H0.items():
        for sA_idx, (aA, bA) in enumerate(spansA):
            if bA - aA <= head_h + 0.5 or (i, j, sA_idx) in H0_haz:
                continue
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                i1, j1 = i + di, j + dj
                spans1 = H0.get((i1, j1))
                if not spans1:
                    continue
                pinched_direct = False
                open_mid = False
                for sB_idx, (aB, bB) in enumerate(spans1):
                    if bB - aB <= head_h + 0.5 or (i1, j1, sB_idx) in H0_haz:
                        continue
                    if aA <= aB + 0.5:
                        continue  # visit each higher-floor -> lower-ceiling pair once from the higher side
                    lo = aA
                    hi = min(bA, bB)
                    h = hi - lo
                    if min_height - 0.15 <= h <= head_h + 0.15:
                        pinched_direct = True
                        sA = find_side_reach(i, j, aA, bA, -di, -dj, max_back=2, open_hi=hi)
                        if not sA:
                            continue
                        sB = find_side_reach(i1, j1, aB, bB, di, dj, max_back=2, open_hi=hi)
                        if not sB:
                            continue
                        nA, iA, jA, fA, _, _, wtA = sA
                        nB, iB, jB, fB, _, _, wtB = sB
                        if not (_side_can_reach_sill(fA, wtA, lo) or _side_can_reach_sill(fB, wtB, lo)):
                            continue
                        if not hull1_blocks(iA, jA, iB, jB, lo):
                            continue
                        if short_hull1_connected(nA, nB) or short_hull1_connected(nB, nA):
                            continue
                        axis = 'x' if di else 'y'
                        plane = (x0 + (i + (1 if di > 0 else 0)) * C) if di else (y0 + (j + (1 if dj > 0 else 0)) * C)
                        sidx = j if di else i
                        key = (axis, plane, round(lo / 2.0) * 2.0, round(hi / 2.0) * 2.0)
                        prev_lh = overhang_edges[key].get(sidx)
                        if prev_lh is None or (hi - lo) < (prev_lh[1] - prev_lh[0]):
                            overhang_edges[key][sidx] = (lo, hi)
                    elif hi > aA + head_h + 0.5:
                        open_mid = True
                # 16u-inset overhang within the 32u player hull
                if not pinched_direct and open_mid:
                    i2, j2 = i + 2 * di, j + 2 * dj
                    for s2_idx, (a2, b2) in enumerate(H0.get((i2, j2), ())):
                        if b2 - a2 <= head_h + 0.5 or a2 > aA + 0.5 or (i2, j2, s2_idx) in H0_haz:
                            continue
                        lo = aA
                        hi = min(bA, b2)
                        h = hi - lo
                        if not (min_height - 0.15 <= h <= head_h + 0.15):
                            continue
                        sA = find_side_reach(i, j, aA, bA, -di, -dj, max_back=2, open_hi=hi)
                        if not sA:
                            continue
                        sB = find_side_reach(i2, j2, a2, b2, di, dj, max_back=2, open_hi=hi)
                        if not sB:
                            continue
                        nA, iA, jA, fA, _, _, wtA = sA
                        nB, iB, jB, fB, _, _, wtB = sB
                        if not (_side_can_reach_sill(fA, wtA, lo) or _side_can_reach_sill(fB, wtB, lo)):
                            continue
                        if not hull1_blocks(iA, jA, iB, jB, lo):
                            continue
                        if short_hull1_connected(nA, nB) or short_hull1_connected(nB, nA):
                            continue
                        axis = 'x' if di else 'y'
                        plane = (x0 + (i1 + (1 if di > 0 else 0)) * C) if di else (y0 + (j1 + (1 if dj > 0 else 0)) * C)
                        sidx = j if di else i
                        key = (axis, plane, round(lo / 2.0) * 2.0, round(hi / 2.0) * 2.0)
                        prev_lh = overhang_edges[key].get(sidx)
                        if prev_lh is None or (hi - lo) < (prev_lh[1] - prev_lh[0]):
                            overhang_edges[key][sidx] = (lo, hi)

    findings = []
    for (axis, plane, _blo, _bhi), by_s in sorted(overhang_edges.items()):
        sidxs = sorted(by_s)
        r0 = rp = sidxs[0]
        runs = []
        for idx in sidxs[1:]:
            if idx == rp + 1:
                rp = idx
            else:
                runs.append((r0, rp))
                r0 = rp = idx
        runs.append((r0, rp))
        orig = y0 if axis == 'x' else x0
        for r0, r1 in runs:
            span_w = (r1 - r0 + 1) * C
            if span_w < min_span:
                continue
            los = [by_s[s][0] for s in range(r0, r1 + 1)]
            his = [by_s[s][1] for s in range(r0, r1 + 1)]
            z_lo, z_hi = max(los), min(his)
            clear_h = z_hi - z_lo
            if clear_h < min_height - 0.15 or clear_h > head_h + 0.15:
                continue
            s0, s1 = orig + r0 * C, orig + (r1 + 1) * C
            findings.append(dict(
                kind='overhang',
                axis=axis,
                x0=plane if axis == 'x' else s0,
                x1=plane if axis == 'x' else s1,
                y0=s0 if axis == 'x' else plane,
                y1=s1 if axis == 'x' else plane,
                z0=round(z_lo, 1),
                z1=round(z_hi, 1),
                clearance=round(clear_h, 1),
                span=round(span_w),
            ))

    # 2. Direct sub-hull lintel / soffit / sloped-ceiling passages (38 <= b - a <= 56)
    sub_nodes = {}
    sub_by_col = defaultdict(list)
    for (i, j), spans in H0.items():
        for s_k, (a, b) in enumerate(spans):
            if (i, j, s_k) in H0_haz:
                continue
            if min_height - 0.15 <= b - a <= head_h + 0.15:
                sub_nodes[(i, j, s_k)] = (a, b)
                sub_by_col[(i, j)].append((s_k, a, b))

    # Require a real ramp/stair taper slope (~1:4 = 4u per 16u cell, with quantization
    # slack: 3.75u/cell = 1:4.27) so nearly-flat tilted soffits (e.g. 1:8, 1:16, 1:48)
    # stay flagged. Shared by 1D _trim_taper_ends() and 2D _find_2d_taper_cells().
    min_taper_rate = 3.75

    def _trim_taper_ends(axis, r0, r1, good_rows):
        """Trim any monotonic rising taper / stair-underside tail from either end of a lintel run
        that opens smoothly into a >=32u-wide hull-1-passable (>head_h) passage, while preserving
        any remaining flat >=min_span section (e.g. a wide flat soffit ending in a gentle slope)."""
        clears = {s: good_rows[s][3] - good_rows[s][2] for s in range(r0, r1 + 1)}
        if max(clears.values()) - min(clears.values()) < 3.0:
            return r0, r1

        def _row_clear(s_idx, c0_e, c1_e, ref_lo, ref_hi):
            lo_r = -1e18
            hi_r = 1e18
            for c in range(c0_e, c1_e + 1):
                key_c = (c, s_idx) if axis == 'x' else (s_idx, c)
                spans = H0.get(key_c)
                if not spans:
                    return None
                ov = [(sa, sb) for sa, sb in spans
                      if min(sb, ref_hi) - max(sa, ref_lo) >= 24.0 and abs(sa - ref_lo) <= 18.0]
                if not ov:
                    return None
                sa, sb = max(ov, key=lambda sp: min(sp[1], ref_hi) - max(sp[0], ref_lo))
                if sa > lo_r:
                    lo_r = sa
                if sb < hi_r:
                    hi_r = sb
            return lo_r, hi_r, hi_r - lo_r

        def _opens_smoothly(end_s, step):
            c0_e, c1_e, prev_lo, prev_hi = good_rows[end_s]
            prev_clear = prev_hi - prev_lo
            for k in range(1, 5):
                s_cur = end_s + k * step
                rc = _row_clear(s_cur, c0_e, c1_e, prev_lo, prev_hi)
                if rc is None:
                    return False
                cur_lo, cur_hi, cur_clear = rc
                delta = cur_clear - prev_clear
                if not (0.25 <= delta <= 24.0):
                    return False
                if cur_clear > head_h + 0.15:
                    # Confirm at least 2 cells (32u player width) remain passable past the taper
                    rc2 = _row_clear(s_cur + step, c0_e, c1_e, cur_lo, cur_hi)
                    return rc2 is not None and rc2[2] > head_h + 0.15
                prev_lo, prev_hi, prev_clear = cur_lo, cur_hi, cur_clear
            return False

        # A flat plateau >= min_span wide is a deceptive flat soffit, never a stair tread
        max_tread_cells = max(1, int(min_span // C) - 1)
        min_step_rate = 2.5

        def _trim_from(end_s, other_s, step):
            if not _opens_smoothly(end_s, step):
                return 0
            in_step = -step
            cur = end_s
            trimmed = 0
            best_trimmed = 0
            step_cells = 0
            step_rise = 0.0
            while True:
                c_cur = clears[cur]
                q = cur
                plat_len = 1
                while q != other_s and abs(clears[q + in_step] - c_cur) < 0.25:
                    q += in_step
                    plat_len += 1
                if plat_len > max_tread_cells:
                    break
                if q == other_s:
                    if step_cells > 0 and step_rise >= 3.0 and step_rise >= min_taper_rate * step_cells:
                        best_trimmed = trimmed + plat_len
                    break
                nxt = q + in_step
                drop = c_cur - clears[nxt]
                if not (0.25 <= drop <= 24.0):
                    break
                # If nxt begins a wide flat soffit (> max_tread_cells), cur..q is the final
                # hinge cell/tread meeting that flat soffit; include it without letting its
                # small sub-cell hinge offset dilute an already-validated taper rate.
                nq = nxt
                nplat = 1
                c_nxt = clears[nxt]
                while nq != other_s and abs(clears[nq + in_step] - c_nxt) < 0.25:
                    nq += in_step
                    nplat += 1
                if nplat > max_tread_cells:
                    if step_cells > 0 and step_rise >= 3.0 and step_rise >= min_taper_rate * step_cells:
                        best_trimmed = trimmed + plat_len
                    elif drop >= max(3.0, min_taper_rate * plat_len):
                        best_trimmed = trimmed + plat_len
                    break
                if drop < min_step_rate * plat_len:
                    break
                trimmed += plat_len
                step_cells += plat_len
                step_rise += drop
                if step_rise >= 3.0 and step_rise >= min_taper_rate * step_cells:
                    best_trimmed = trimmed
                cur = nxt
            return best_trimmed

        trim_hi = _trim_from(r1, r0, 1)
        trim_lo = _trim_from(r0, r1, -1)
        return r0 + trim_lo, r1 - trim_hi

    def _find_2d_taper_cells(cmap):
        """Return the set of cells belonging to a smooth 2D under-ramp taper (|grad h| >=
        min_taper_rate = 3.75u/cell, i.e. >= ~1:4 slope at any rotation angle) that rises
        smoothly along +grad into a >=32u-wide passable (>head_h) region without side-stepping
        solid jamb walls or terminating on a sharp downhill open-air lip (keeping flat slabs,
        walled ramps, shallow 1:8/1:16/1:48 soffits, crossing-sloped doorways, and flat+taper
        plateaus flagged)."""
        if len(cmap) < 3:
            return set()

        # Calibration constants for 2D ramp-plane fitting and fringe/hinge recovery:
        # - SIDE_NUDGE: <0.5 cell lateral shift so k=0 stays on (i0, j0) while biasing fractional
        #   ray steps inward away from an open-air diagonal ramp side edge (never across solid).
        # - PLANE_RES_FLOOR / PLANE_RES_RATIO: max 3x3 planar-fit residual max(2.0, 0.45 * gmag);
        #   absorbs BSP/grid quantization on rotated 1:2-1:4 ramps while rejecting vertical ceiling
        #   steps (e.g. 48u->64u) and stepped staircase zigzags (left to _trim_taper_ends).
        # - FRINGE_LAT_PROJ: |proj| <= 0.85 (~58 deg off-perpendicular) selects lateral edge
        #   neighbors across off-axis angles while excluding purely uphill/downhill steps (~1.0).
        # - FRINGE_HI_FLOOR / FRINGE_HI_RATIO: allows clipped diagonal edge cells to read up to
        #   max(4.0, 0.55 * gmag) above the neighbor plane h_exp (and 1.5u below for quantization).
        # - HINGE_DOWN_PROJ: proj < -0.5 (within 60 deg of -u) selects the bottom hinge cell
        #   directly downhill from a validated taper cell without absorbing flat plateau cells.
        SIDE_NUDGE = 0.4
        PLANE_RES_FLOOR = 2.0
        PLANE_RES_RATIO = 0.45
        FRINGE_LAT_PROJ = 0.85
        FRINGE_HI_FLOOR = 4.0
        FRINGE_HI_RATIO = 0.55
        HINGE_DOWN_PROJ = -0.5

        def _match_span(ci, cj, ref_a, ref_b, floor_tol=18.0):
            spans = H0.get((ci, cj))
            if not spans:
                return None
            ref_h = ref_b - ref_a
            best = None
            best_key = None
            for s_idx, (sa, sb) in enumerate(spans):
                if (ci, cj, s_idx) in H0_haz:
                    continue
                if abs(sa - ref_a) > floor_tol:
                    continue
                ov = min(sb, ref_b) - max(sa, ref_a)
                min_ov = min(24.0, max(8.0, 0.5 * min(sb - sa, ref_h)))
                if ov < min_ov:
                    continue
                key = (ov, -abs(sb - ref_b))
                if best_key is None or key > best_key:
                    best_key = key
                    best = (sa, sb)
            return best

        def _fit_grad(i0, j0, a0, b0):
            pts = {(i0, j0): (a0, b0)}
            q = [(i0, j0)]
            while q:
                ci, cj = q.pop(0)
                pa, pb = pts[(ci, cj)]
                ph = pb - pa
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ni, nj = ci + di, cj + dj
                    if (ni, nj) in pts or abs(ni - i0) > 1 or abs(nj - j0) > 1:
                        continue
                    sp = _match_span(ni, nj, pa, pb)
                    if sp is None:
                        continue
                    nh = sp[1] - sp[0]
                    if abs(nh - ph) > 24.0:
                        continue
                    pts[(ni, nj)] = sp
                    q.append((ni, nj))
            if len(pts) < 3:
                return None
            xs = [p[0] - i0 for p in pts]
            ys = [p[1] - j0 for p in pts]
            hs = [sp[1] - sp[0] for sp in pts.values()]
            n = float(len(pts))
            mx = sum(xs) / n
            my = sum(ys) / n
            mh = sum(hs) / n
            sxx = sum((x - mx) ** 2 for x in xs)
            syy = sum((y - my) ** 2 for y in ys)
            sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
            sxh = sum((x - mx) * (h - mh) for x, h in zip(xs, hs))
            syh = sum((y - my) * (h - mh) for y, h in zip(ys, hs))
            det = sxx * syy - sxy * sxy
            if det > 1e-6:
                gx = (syy * sxh - sxy * syh) / det
                gy = (sxx * syh - sxy * sxh) / det
            else:
                if sxx + syy < 1e-6:
                    return None
                if sxx >= syy:
                    gx = sxh / sxx
                    gy = 0.0
                else:
                    gx = 0.0
                    gy = syh / syy
            c_fit = mh - gx * mx - gy * my
            max_res = max(abs(h - (c_fit + gx * x + gy * y)) for x, y, h in zip(xs, ys, hs))
            return gx, gy, max_res

        def _ray_origin(i0, j0, a0, b0, ux, uy):
            # If (i0, j0) is a side-fringe cell with open air on one lateral side and smooth ramp
            # on the other, nudge origin 0.4 cells inward toward the smooth interior (never across solid).
            vx, vy = -uy, ux
            h0 = b0 - a0

            def _side_state(sgn):
                ni, nj = int(round(i0 + sgn * vx)), int(round(j0 + sgn * vy))
                sp = _match_span(ni, nj, a0, b0)
                if sp is None:
                    return 'solid'
                dh = (sp[1] - sp[0]) - h0
                if dh > 24.0:
                    return 'open'
                if abs(dh) <= 24.0:
                    return 'smooth'
                return 'other'

            s_pos = _side_state(1.0)
            s_neg = _side_state(-1.0)
            if s_pos == 'smooth' and s_neg == 'open':
                return i0 + SIDE_NUDGE * vx, j0 + SIDE_NUDGE * vy
            if s_neg == 'smooth' and s_pos == 'open':
                return i0 - SIDE_NUDGE * vx, j0 - SIDE_NUDGE * vy
            return float(i0), float(j0)

        def _recover_quad_cell(px, py, skip_i, skip_j, cur_a, cur_b, floor_tol, accept_h):
            """When a ray step grazes a diagonal ramp side edge into open air, pick the nearest
            cell in the 2x2 quad around (px, py) whose matched span satisfies accept_h."""
            fi, fj = math.floor(px), math.floor(py)
            best = None
            best_d = None
            for ci in (fi, fi + 1):
                for cj in (fj, fj + 1):
                    if ci == skip_i and cj == skip_j:
                        continue
                    sp2 = _match_span(ci, cj, cur_a, cur_b, floor_tol=floor_tol)
                    if sp2 is None:
                        continue
                    h2 = sp2[1] - sp2[0]
                    if accept_h(h2):
                        dist2 = (ci - px) ** 2 + (cj - py) ** 2
                        if best_d is None or dist2 < best_d:
                            best_d = dist2
                            best = (sp2[0], sp2[1], h2)
            return best

        def _check_uphill(ox, oy, a0, b0, ux, uy):
            ds = 1.0 / max(abs(ux), abs(uy))
            step_x, step_y = ux * ds, uy * ds
            max_delta = 24.0 * ds
            floor_tol = 18.0 * ds
            cur_a, cur_b = a0, b0
            cur_h = b0 - a0
            for k in range(1, 10):
                px, py = ox + k * step_x, oy + k * step_y
                ri, rj = int(round(px)), int(round(py))
                sp = _match_span(ri, rj, cur_a, cur_b, floor_tol=floor_tol)
                if sp is None:
                    return False  # solid wall/jamb directly ahead
                h_r = sp[1] - sp[0]
                delta = h_r - cur_h
                chosen = None
                if 0.25 <= delta <= max_delta:
                    chosen = (sp[0], sp[1], h_r)
                elif delta > max_delta:
                    chosen = _recover_quad_cell(
                        px, py, ri, rj, cur_a, cur_b, floor_tol,
                        lambda h2: 0.25 <= h2 - cur_h <= max_delta,
                    )
                if chosen is None:
                    return False
                cur_a, cur_b, cur_h = chosen
                if cur_h > head_h + 0.15:
                    # Confirm >= 32u (>= 2 cells along u) and >= 32u lateral width remain passable
                    px2, py2 = ox + (k + 1) * step_x, oy + (k + 1) * step_y
                    r2i, r2j = int(round(px2)), int(round(py2))
                    sp2 = _match_span(r2i, r2j, cur_a, cur_b, floor_tol=floor_tol)
                    if sp2 is None or (sp2[1] - sp2[0]) <= head_h + 0.15:
                        return False
                    vx, vy = -uy, ux
                    lat_k = [
                        _match_span(
                            int(round(px + sgn * vx)),
                            int(round(py + sgn * vy)),
                            cur_a, cur_b, floor_tol=floor_tol,
                        )
                        for sgn in (1.0, -1.0)
                    ]
                    if all(spl is None for spl in lat_k):
                        return False
                    if any(spl is not None and (spl[1] - spl[0]) > head_h + 0.15 for spl in lat_k):
                        return True
                    for sgn in (1.0, -1.0):
                        li, lj = int(round(px2 + sgn * vx)), int(round(py2 + sgn * vy))
                        spl = _match_span(li, lj, sp2[0], sp2[1], floor_tol=floor_tol)
                        if spl is not None and (spl[1] - spl[0]) > head_h + 0.15:
                            return True
                    return False
            return False

        def _check_downhill(ox, oy, a0, b0, ux, uy):
            ds = 1.0 / max(abs(ux), abs(uy))
            step_x, step_y = ux * ds, uy * ds
            max_delta = 24.0 * ds
            floor_tol = 18.0 * ds
            cur_a, cur_b = a0, b0
            cur_h = b0 - a0
            for k in range(1, 10):
                px, py = ox - k * step_x, oy - k * step_y
                ri, rj = int(round(px)), int(round(py))
                sp = _match_span(ri, rj, cur_a, cur_b, floor_tol=floor_tol)
                if sp is None:
                    return True  # meets solid wall/jamb/floor
                h_r = sp[1] - sp[0]
                if h_r < min_height - 0.15:
                    return True  # continues smoothly below min_height under the ramp
                if h_r > head_h + 0.15 or (h_r - cur_h) > max_delta:
                    recovered = _recover_quad_cell(
                        px, py, ri, rj, cur_a, cur_b, floor_tol,
                        lambda h2: h2 <= cur_h + 0.25 and (cur_h - h2) <= max_delta,
                    )
                    if recovered is None:
                        return False  # sharp open-air cliff on downhill side (e.g. sloped doorway)
                    cur_a, cur_b, cur_h = recovered
                    if cur_h < min_height - 0.15:
                        return True
                    continue
                if cur_h - h_r < 0.25 or (cur_h - h_r) > max_delta:
                    return True  # transitions into a flat plateau (flat+taper hybrid)
                cur_a, cur_b, cur_h = sp[0], sp[1], h_r
            return False

        taper_grads = {}
        for (i0, j0), (a0, b0) in cmap.items():
            fit = _fit_grad(i0, j0, a0, b0)
            if fit is None:
                continue
            gx, gy, max_res = fit
            gmag = math.hypot(gx, gy)
            if gmag < min_taper_rate or max_res > max(PLANE_RES_FLOOR, PLANE_RES_RATIO * gmag):
                continue
            ux, uy = gx / gmag, gy / gmag
            ox, oy = _ray_origin(i0, j0, a0, b0, ux, uy)
            if _check_uphill(ox, oy, a0, b0, ux, uy) and _check_downhill(ox, oy, a0, b0, ux, uy):
                taper_grads[(i0, j0)] = (gx, gy, gmag)

        if not taper_grads:
            return set()

        taper_cells = set(taper_grads)
        # Single-cell side-fringe and slope-hinge recovery anchored strictly to validated taper cells
        for (i0, j0), (a0, b0) in cmap.items():
            if (i0, j0) in taper_cells:
                continue
            h0 = b0 - a0
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nb = (i0 - di, j0 - dj)
                ginfo = taper_grads.get(nb)
                if ginfo is None:
                    continue
                gx, gy, gmag = ginfo
                ux, uy = gx / gmag, gy / gmag
                proj = di * ux + dj * uy
                nb_a, nb_b = cmap[nb]
                nb_h = nb_b - nb_a
                # 1. Open-air side-fringe cell laterally adjacent to a validated taper cell whose
                #    5-point stencil clips the diagonal ramp side edge
                if abs(proj) <= FRINGE_LAT_PROJ:
                    far_sp = _match_span(i0 + di, j0 + dj, a0, b0)
                    if (
                        far_sp is not None
                        and (far_sp[1] - far_sp[0]) > head_h + 0.15
                        and (far_sp[1] - far_sp[0]) - h0 > 24.0
                    ):
                        h_exp = nb_h + gx * di + gy * dj
                        if h_exp - 1.5 <= h0 <= h_exp + max(FRINGE_HI_FLOOR, FRINGE_HI_RATIO * gmag):
                            taper_cells.add((i0, j0))
                            break
                # 2. Slope-hinge cell directly downhill from a validated taper cell, rising into it
                #    at the taper slope while sitting strictly above a flat plateau behind it
                if proj < HINGE_DOWN_PROJ:
                    step_rise = nb_h - h0
                    if min_taper_rate * (-proj) - 0.5 <= step_rise <= 24.0:
                        back_sp = _match_span(i0 + di, j0 + dj, a0, b0)
                        if back_sp is not None and (back_sp[1] - back_sp[0]) < h0 - 0.1:
                            taper_cells.add((i0, j0))
                            break

        return taper_cells

    rem = set(sub_nodes.keys())
    lintel_findings = []
    while rem:
        seed = min(rem)
        comp = {}
        st = [seed]
        rem.remove(seed)
        while st:
            ci, cj, ck = st.pop()
            a1, b1 = sub_nodes[(ci, cj, ck)]
            comp[(ci, cj, ck)] = (a1, b1)
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                for nk, a2, b2 in sub_by_col.get((ci + di, cj + dj), ()):
                    nb = (ci + di, cj + dj, nk)
                    if nb not in rem:
                        continue
                    if min(b1, b2) - max(a1, a2) >= 24.0 and abs(a1 - a2) <= 18.0:
                        rem.remove(nb)
                        st.append(nb)
        # Collapse per-cell to tightest span in this component
        cmap = {}
        for (ci, cj, _ck), (a, b) in comp.items():
            prev = cmap.get((ci, cj))
            if prev is None or (b - a) < (prev[1] - prev[0]):
                cmap[(ci, cj)] = (a, b)

        # Keep 2D taper cells in row runs so find_side_reach still reaches past flanking
        # tapers around flat soffits (e.g. double-tapered J-hybrids and 4-sided bevelled
        # slabs), while excluding taper cells from row clearance/extent and dropping
        # taper-only rows.
        taper_cells = _find_2d_taper_cells(cmap)
        if len(taper_cells) == len(cmap):
            continue

        comp_hits = []
        for axis in ('x', 'y'):
            by_span = defaultdict(list)
            for ci, cj in cmap:
                by_span[cj if axis == 'x' else ci].append(ci if axis == 'x' else cj)
            good_rows = {}
            for sidx, coords in by_span.items():
                coords.sort()
                c0 = cp = coords[0]
                cruns = []
                for c in coords[1:]:
                    if c == cp + 1:
                        cp = c
                    else:
                        cruns.append((c0, cp))
                        c0 = cp = c
                cruns.append((c0, cp))
                for c0, c1 in cruns:
                    if axis == 'x':
                        keep = [c for c in range(c0, c1 + 1) if (c, sidx) not in taper_cells]
                        if not keep:
                            continue
                        run_spans = [cmap[(c, sidx)] for c in keep]
                        a0, b0 = cmap[(c0, sidx)]
                        a1, b1 = cmap[(c1, sidx)]
                        lo = max(s[0] for s in run_spans)
                        hi = min(s[1] for s in run_spans)
                        if not (min_height - 0.15 <= hi - lo <= head_h + 0.15):
                            continue
                        sL = find_side_reach(c0 - 1, sidx, a0, b0, -1, 0, max_back=2, open_hi=hi)
                        sR = find_side_reach(c1 + 1, sidx, a1, b1, 1, 0, max_back=2, open_hi=hi)
                    else:
                        keep = [c for c in range(c0, c1 + 1) if (sidx, c) not in taper_cells]
                        if not keep:
                            continue
                        run_spans = [cmap[(sidx, c)] for c in keep]
                        a0, b0 = cmap[(sidx, c0)]
                        a1, b1 = cmap[(sidx, c1)]
                        lo = max(s[0] for s in run_spans)
                        hi = min(s[1] for s in run_spans)
                        if not (min_height - 0.15 <= hi - lo <= head_h + 0.15):
                            continue
                        sL = find_side_reach(sidx, c0 - 1, a0, b0, 0, -1, max_back=2, open_hi=hi)
                        sR = find_side_reach(sidx, c1 + 1, a1, b1, 0, 1, max_back=2, open_hi=hi)
                    if not sL or not sR:
                        continue
                    nL, iL, jL, fL, _, _, wtL = sL
                    nR, iR, jR, fR, _, _, wtR = sR
                    if not (_side_can_reach_sill(fL, wtL, lo) or _side_can_reach_sill(fR, wtR, lo)):
                        continue
                    if not hull1_blocks(iL, jL, iR, jR, lo):
                        continue
                    if short_hull1_connected(nL, nR) or short_hull1_connected(nR, nL):
                        continue
                    good_rows[sidx] = (keep[0], keep[-1], lo, hi)
                    break
            if not good_rows:
                continue
            sidxs = sorted(good_rows)
            r0 = rp = sidxs[0]
            runs = []
            for idx in sidxs[1:]:
                if idx == rp + 1:
                    rp = idx
                else:
                    runs.append((r0, rp))
                    r0 = rp = idx
            runs.append((r0, rp))
            for r0, r1 in runs:
                span_w = (r1 - r0 + 1) * C
                if span_w < min_span:
                    continue
                r0, r1 = _trim_taper_ends(axis, r0, r1, good_rows)
                span_w = (r1 - r0 + 1) * C
                if r0 > r1 or span_w < min_span:
                    continue
                c0s = [good_rows[s][0] for s in range(r0, r1 + 1)]
                c1s = [good_rows[s][1] for s in range(r0, r1 + 1)]
                los = [good_rows[s][2] for s in range(r0, r1 + 1)]
                his = [good_rows[s][3] for s in range(r0, r1 + 1)]
                z_lo, z_hi = max(los), min(his)
                clear_h = min(his[k] - los[k] for k in range(len(los)))
                if axis == 'x':
                    bx0, bx1 = x0 + min(c0s) * C, x0 + (max(c1s) + 1) * C
                    by0, by1 = y0 + r0 * C, y0 + (r1 + 1) * C
                else:
                    bx0, bx1 = x0 + r0 * C, x0 + (r1 + 1) * C
                    by0, by1 = y0 + min(c0s) * C, y0 + (max(c1s) + 1) * C
                comp_hits.append(dict(
                    kind='lintel',
                    axis=axis,
                    x0=bx0, x1=bx1, y0=by0, y1=by1,
                    z0=round(z_lo, 1), z1=round(z_hi, 1),
                    clearance=round(clear_h, 1),
                    span=round(span_w),
                ))
        comp_hits.sort(key=lambda h: (-h['span'], h['axis'], h['x0'], h['y0']))
        kept = []
        for h in comp_hits:
            if any(
                h['x0'] < o['x1'] and h['x1'] > o['x0']
                and h['y0'] < o['y1'] and h['y1'] > o['y0']
                for o in kept
            ):
                continue
            kept.append(h)
        lintel_findings.extend(kept)

    findings.extend(lintel_findings)
    findings.sort(key=lambda h: (h['clearance'], h['x0'], h['y0'], h['z0'], h['kind']))
    return findings


@njit(cache=True)
def _overlooks_q2_numba(
    headnodes, model_origins, node_planes, node_children,
    leaf_firstbrush, leaf_numbrushes, leafbrushes,
    brush_firstside, brush_numsides, brush_contents,
    brushside_planes, brushside_texinfo, texinfo_flags,
    plane_normals, plane_dists, plane_types,
    pts, eye, body, max_dist, dz_thresh, contentmask,
):
    """Compute overlook mask and cross-level sight counts on Q2 BSP38 using point traces."""
    M = len(pts)
    over = np.zeros(M, np.bool_)
    vis_all = 0
    vis_x = 0
    max_d2 = max_dist * max_dist
    single = len(headnodes) == 1
    h0 = headnodes[0]
    for a in range(M):
        ax, ay, az = pts[a, 0], pts[a, 1], pts[a, 2]
        aez = az + eye
        for b in range(M):
            if a == b:
                continue
            bx, by, bz = pts[b, 0], pts[b, 1], pts[b, 2]
            dx = bx - ax
            dy = by - ay
            if dx * dx + dy * dy > max_d2:
                continue
            if single:
                _, startsolid, frac, _, _, _, _, _, _, _, _, _, _ = trace.q2_box_trace(
                    h0, node_planes, node_children,
                    leaf_firstbrush, leaf_numbrushes, leafbrushes,
                    brush_firstside, brush_numsides, brush_contents,
                    brushside_planes, brushside_texinfo, texinfo_flags,
                    plane_normals, plane_dists, plane_types,
                    ax, ay, aez, bx, by, bz + body,
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, contentmask,
                )
            else:
                _, startsolid, frac, _, _, _, _, _, _, _, _, _, _ = trace.q2_box_trace_multi(
                    headnodes, model_origins, node_planes, node_children,
                    leaf_firstbrush, leaf_numbrushes, leafbrushes,
                    brush_firstside, brush_numsides, brush_contents,
                    brushside_planes, brushside_texinfo, texinfo_flags,
                    plane_normals, plane_dists, plane_types,
                    ax, ay, aez, bx, by, bz + body,
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, contentmask,
                )
            if not startsolid and frac >= 1.0:
                vis_all += 1
                dz = bz - az
                if abs(dz) >= dz_thresh:
                    vis_x += 1
                if dz <= -dz_thresh:
                    over[a] = True
    return over, vis_all, vis_x


@njit(cache=True)
def _headroom_q2_numba(
    headnodes, model_origins, node_planes, node_children,
    leaf_firstbrush, leaf_numbrushes, leafbrushes,
    brush_firstside, brush_numsides, brush_contents,
    brushside_planes, brushside_texinfo, texinfo_flags,
    plane_normals, plane_dists, plane_types,
    pts, z_top, min_h, probe_z, contentmask,
):
    """Exact MASK_SOLID upward floor-to-ceiling clearance for each reachable floor coord in pts (M x 3)."""
    m = pts.shape[0]
    out = np.full(m, -1.0, np.float64)
    single = len(headnodes) == 1
    h0 = headnodes[0]
    for a in range(m):
        ax = pts[a, 0]
        ay = pts[a, 1]
        fz = pts[a, 2]
        sz = fz + probe_z
        ez = z_top if z_top > fz + min_h + 16.0 else fz + min_h + 16.0
        if single:
            allsolid, startsolid, frac, _, _, endz, _, _, _, _, _, _, _ = trace.q2_box_trace(
                h0, node_planes, node_children,
                leaf_firstbrush, leaf_numbrushes, leafbrushes,
                brush_firstside, brush_numsides, brush_contents,
                brushside_planes, brushside_texinfo, texinfo_flags,
                plane_normals, plane_dists, plane_types,
                ax, ay, sz, ax, ay, ez,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, contentmask,
            )
        else:
            allsolid, startsolid, frac, _, _, endz, _, _, _, _, _, _, _ = trace.q2_box_trace_multi(
                headnodes, model_origins, node_planes, node_children,
                leaf_firstbrush, leaf_numbrushes, leafbrushes,
                brush_firstside, brush_numsides, brush_contents,
                brushside_planes, brushside_texinfo, texinfo_flags,
                plane_normals, plane_dists, plane_types,
                ax, ay, sz, ax, ay, ez,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, contentmask,
            )
        if allsolid or startsolid:
            continue
        h = endz - fz
        if h >= min_h:
            out[a] = h
    return out


@njit(cache=True)
def _trace_wall_q2(
    headnodes, model_origins, node_planes, node_children,
    leaf_firstbrush, leaf_numbrushes, leafbrushes,
    brush_firstside, brush_numsides, brush_contents,
    brushside_planes, brushside_texinfo, texinfo_flags,
    plane_normals, plane_dists, plane_types,
    x, y, f, dx, dy, maxd,
    minx, miny, minz, maxx, maxy, maxz,
    hull_z, step, contentmask,
):
    """Trace horizontally along (dx, dy) with the Q2 standing player box from floor f,
    stepping over walkable steps <= step so stair treads do not read as walls."""
    z_base = f + hull_z + 1.0
    z_step = f + hull_z + step + 0.5
    cur_d = 0.0
    z_cur = z_base
    single = len(headnodes) == 1
    h0 = headnodes[0]
    for _ in range(4):
        if cur_d >= maxd:
            return False, maxd, 0.0, 0.0, 0.0, -1
        sx = x + dx * cur_d
        sy = y + dy * cur_d
        ex = x + dx * maxd
        ey = y + dy * maxd
        if single:
            allsolid, startsolid, frac, _, _, _, nx, ny, nz, _, pidx, _, _ = trace.q2_box_trace(
                h0, node_planes, node_children,
                leaf_firstbrush, leaf_numbrushes, leafbrushes,
                brush_firstside, brush_numsides, brush_contents,
                brushside_planes, brushside_texinfo, texinfo_flags,
                plane_normals, plane_dists, plane_types,
                sx, sy, z_cur, ex, ey, z_cur,
                minx, miny, minz, maxx, maxy, maxz, contentmask,
            )
        else:
            allsolid, startsolid, frac, _, _, _, nx, ny, nz, _, pidx, _, _ = trace.q2_box_trace_multi(
                headnodes, model_origins, node_planes, node_children,
                leaf_firstbrush, leaf_numbrushes, leafbrushes,
                brush_firstside, brush_numsides, brush_contents,
                brushside_planes, brushside_texinfo, texinfo_flags,
                plane_normals, plane_dists, plane_types,
                sx, sy, z_cur, ex, ey, z_cur,
                minx, miny, minz, maxx, maxy, maxz, contentmask,
            )
        if allsolid or startsolid or pidx < 0 or frac >= 1.0:
            return False, maxd, 0.0, 0.0, 0.0, -1
        hit_d = cur_d + frac * (maxd - cur_d)
        if z_cur == z_base:
            px = x + dx * (hit_d + 1.0)
            py = y + dy * (hit_d + 1.0)
            if single:
                blocked = trace.q2_box_solid(
                    h0, node_planes, node_children,
                    leaf_firstbrush, leaf_numbrushes, leafbrushes,
                    brush_firstside, brush_numsides, brush_contents,
                    brushside_planes, plane_normals, plane_dists, plane_types,
                    px, py, z_step, minx, miny, minz, maxx, maxy, maxz, contentmask,
                )
            else:
                blocked = trace.q2_box_solid_multi(
                    headnodes, model_origins, node_planes, node_children,
                    leaf_firstbrush, leaf_numbrushes, leafbrushes,
                    brush_firstside, brush_numsides, brush_contents,
                    brushside_planes, plane_normals, plane_dists, plane_types,
                    px, py, z_step, minx, miny, minz, maxx, maxy, maxz, contentmask,
                )
            if not blocked:
                cur_d = hit_d + 1.0
                z_cur = z_step
                continue
        return True, hit_d, nx, ny, nz, int(pidx)
    return False, maxd, 0.0, 0.0, 0.0, -1


@njit(cache=True)
def _scan_passages_q2_numba(
    headnodes, model_origins, node_planes, node_children,
    leaf_firstbrush, leaf_numbrushes, leafbrushes,
    brush_firstside, brush_numsides, brush_contents,
    brushside_planes, brushside_texinfo, texinfo_flags,
    plane_normals, plane_dists, plane_types,
    xs, ys, fs, max_spare,
    minx, miny, minz, maxx, maxy, maxz,
    hull_z, step, hull_half, xy_ofs, contentmask,
):
    """Probe 8 opposing ray pairs per reachable Q2 floor node to find narrow passages."""
    M = len(xs)
    dirs = np.zeros((8, 2), np.float64)
    for a in range(8):
        ang = a * math.pi / 8.0
        dirs[a, 0] = math.cos(ang)
        dirs[a, 1] = math.sin(ang)

    out_idx = []
    out_spare = []
    out_phys = []
    out_h1 = []
    out_h2 = []
    out_n1 = []
    out_n2 = []

    for k in range(M):
        x = xs[k] + xy_ofs
        y = ys[k] + 0.5 * xy_ofs      # unequal offsets: a 45-degree ray never ties on both faces of a corner
        f = fs[k]
        best_s = 1e9
        best_phys = 1e9
        best_h1 = (0.0, 0.0)
        best_h2 = (0.0, 0.0)
        best_n1 = (0.0, 0.0)
        best_n2 = (0.0, 0.0)
        found = False
        for a in range(8):
            dx, dy = dirs[a, 0], dirs[a, 1]
            hit1, d1, n1x, n1y, n1z, p1 = _trace_wall_q2(
                headnodes, model_origins, node_planes, node_children,
                leaf_firstbrush, leaf_numbrushes, leafbrushes,
                brush_firstside, brush_numsides, brush_contents,
                brushside_planes, brushside_texinfo, texinfo_flags,
                plane_normals, plane_dists, plane_types,
                x, y, f, dx, dy, max_spare,
                minx, miny, minz, maxx, maxy, maxz,
                hull_z, step, contentmask,
            )
            if not hit1 or d1 >= max_spare:
                continue
            if abs(n1z) >= 0.7:
                continue
            c1 = -(n1x * dx + n1y * dy)
            if c1 < 0.5:
                continue
            hit2, d2, n2x, n2y, n2z, p2 = _trace_wall_q2(
                headnodes, model_origins, node_planes, node_children,
                leaf_firstbrush, leaf_numbrushes, leafbrushes,
                brush_firstside, brush_numsides, brush_contents,
                brushside_planes, brushside_texinfo, texinfo_flags,
                plane_normals, plane_dists, plane_types,
                x, y, f, -dx, -dy, max_spare - d1,
                minx, miny, minz, maxx, maxy, maxz,
                hull_z, step, contentmask,
            )
            if not hit2:
                continue
            tot = d1 + d2
            if tot >= max_spare:
                continue
            if abs(n2z) >= 0.7:
                continue
            c2 = n2x * dx + n2y * dy
            if c2 < 0.5:
                continue
            if n1x * n2x + n1y * n2y > -0.5:
                continue
            e1 = hull_half * (abs(n1x) + abs(n1y))
            e2 = hull_half * (abs(n2x) + abs(n2y))
            h1x = x + dx * d1 - n1x * e1
            h1y = y + dy * d1 - n1y * e1
            h2x = x - dx * d2 - n2x * e2
            h2y = y - dy * d2 - n2y * e2
            phys = tot + e1 / c1 + e2 / c2
            if tot < best_s:
                best_s = tot
                best_phys = phys
                best_h1 = (h1x, h1y)
                best_h2 = (h2x, h2y)
                best_n1 = (n1x, n1y)
                best_n2 = (n2x, n2y)
                found = True
        if found:
            out_idx.append(k)
            out_spare.append(best_s)
            out_phys.append(best_phys)
            out_h1.append(best_h1)
            out_h2.append(best_h2)
            out_n1.append(best_n1)
            out_n2.append(best_n2)
    return out_idx, out_spare, out_phys, out_h1, out_h2, out_n1, out_n2


def _scan_passages_q2(B, xs, ys, fs, max_spare, game=None):
    """Python wrapper invoking the cached Q2 narrow-passage kernel with games.py dimensions."""
    spec = B.game if game is None else game
    sbox = spec.standing_box
    col = B.col
    tr = B.tracer
    return _scan_passages_q2_numba(
        tr.headnodes, tr.model_origins, col.node_planes, col.node_children,
        col.leaf_firstbrush, col.leaf_numbrushes, col.leafbrushes,
        col.brush_firstside, col.brush_numsides, col.brush_contents,
        col.brushside_planes, col.brushside_texinfo, col.texinfo_flags,
        col.plane_normals, col.plane_dists, col.plane_types,
        xs, ys, fs, float(max_spare),
        float(sbox.mins[0]), float(sbox.mins[1]), float(sbox.mins[2]),
        float(sbox.maxs[0]), float(sbox.maxs[1]), float(sbox.maxs[2]),
        float(-sbox.mins[2]), float(spec.step_height), float(sbox.width / 2.0),
        float(trace.Q2_SCAN_XY_OFFSET), np.int32(trace.MASK_PLAYERSOLID),
    )


@njit(cache=True)
def _trace_clear_q2(
    headnodes, model_origins, node_planes, node_children,
    leaf_firstbrush, leaf_numbrushes, leafbrushes,
    brush_firstside, brush_numsides, brush_contents,
    brushside_planes, brushside_texinfo, texinfo_flags,
    plane_normals, plane_dists, plane_types,
    x0, y0, z0, x1, y1, z1,
    minx, miny, minz, maxx, maxy, maxz, contentmask,
):
    """True when Q2 box trace (x0,y0,z0)->(x1,y1,z1) is unobstructed across world + submodels."""
    if len(headnodes) == 1:
        allsolid, startsolid, frac, _, _, _, _, _, _, _, _, _, _ = trace.q2_box_trace(
            headnodes[0], node_planes, node_children,
            leaf_firstbrush, leaf_numbrushes, leafbrushes,
            brush_firstside, brush_numsides, brush_contents,
            brushside_planes, brushside_texinfo, texinfo_flags,
            plane_normals, plane_dists, plane_types,
            x0, y0, z0, x1, y1, z1,
            minx, miny, minz, maxx, maxy, maxz, contentmask,
        )
    else:
        allsolid, startsolid, frac, _, _, _, _, _, _, _, _, _, _ = trace.q2_box_trace_multi(
            headnodes, model_origins, node_planes, node_children,
            leaf_firstbrush, leaf_numbrushes, leafbrushes,
            brush_firstside, brush_numsides, brush_contents,
            brushside_planes, brushside_texinfo, texinfo_flags,
            plane_normals, plane_dists, plane_types,
            x0, y0, z0, x1, y1, z1,
            minx, miny, minz, maxx, maxy, maxz, contentmask,
        )
    return (not allsolid) and (not startsolid) and frac >= 1.0 - 1e-6


@njit(cache=True)
def _climb_headroom_q2(
    headnodes, model_origins, node_planes, node_children,
    leaf_firstbrush, leaf_numbrushes, leafbrushes,
    brush_firstside, brush_numsides, brush_contents,
    brushside_planes, brushside_texinfo, texinfo_flags,
    plane_normals, plane_dists, plane_types,
    x, y, z0, max_climb,
    minx, miny, minz, maxx, maxy, maxz, contentmask,
):
    """Maximum clear upward Q2 player-box travel from (x, y, z0) up to max_climb (-1.0 if start is solid)."""
    if len(headnodes) == 1:
        allsolid, startsolid, frac, _, _, _, _, _, _, _, _, _, _ = trace.q2_box_trace(
            headnodes[0], node_planes, node_children,
            leaf_firstbrush, leaf_numbrushes, leafbrushes,
            brush_firstside, brush_numsides, brush_contents,
            brushside_planes, brushside_texinfo, texinfo_flags,
            plane_normals, plane_dists, plane_types,
            x, y, z0, x, y, z0 + max_climb,
            minx, miny, minz, maxx, maxy, maxz, contentmask,
        )
    else:
        allsolid, startsolid, frac, _, _, _, _, _, _, _, _, _, _ = trace.q2_box_trace_multi(
            headnodes, model_origins, node_planes, node_children,
            leaf_firstbrush, leaf_numbrushes, leafbrushes,
            brush_firstside, brush_numsides, brush_contents,
            brushside_planes, brushside_texinfo, texinfo_flags,
            plane_normals, plane_dists, plane_types,
            x, y, z0, x, y, z0 + max_climb,
            minx, miny, minz, maxx, maxy, maxz, contentmask,
        )
    if allsolid or startsolid:
        return -1.0
    return frac * max_climb


@njit(cache=True)
def _rj_arc_clear_q2(
    headnodes, model_origins, node_planes, node_children,
    leaf_firstbrush, leaf_numbrushes, leafbrushes,
    brush_firstside, brush_numsides, brush_contents,
    brushside_planes, brushside_texinfo, texinfo_flags,
    plane_normals, plane_dists, plane_types,
    x1, y1, f1, x2, y2, f2, headroom, hull_z, gravity,
    minx, miny, minz, maxx, maxy, maxz, contentmask,
):
    """Check Q2 standing-box ceiling & obstacle clearance for a climb arc from (x1,y1,f1) to (x2,y2,f2).
    Tries Path A (steep vertical rise then clear ledge step-over) and Path B (6-segment parabola)."""
    z_start = f1 + hull_z + 0.5
    z_end = f2 + hull_z + 0.5
    z_apex = z_end + 4.0
    if headroom >= (z_apex - z_start):
        if (_trace_clear_q2(
                headnodes, model_origins, node_planes, node_children,
                leaf_firstbrush, leaf_numbrushes, leafbrushes,
                brush_firstside, brush_numsides, brush_contents,
                brushside_planes, brushside_texinfo, texinfo_flags,
                plane_normals, plane_dists, plane_types,
                x1, y1, z_apex, x2, y2, z_apex,
                minx, miny, minz, maxx, maxy, maxz, contentmask,
            ) and _trace_clear_q2(
                headnodes, model_origins, node_planes, node_children,
                leaf_firstbrush, leaf_numbrushes, leafbrushes,
                brush_firstside, brush_numsides, brush_contents,
                brushside_planes, brushside_texinfo, texinfo_flags,
                plane_normals, plane_dists, plane_types,
                x2, y2, z_apex, x2, y2, z_end,
                minx, miny, minz, maxx, maxy, maxz, contentmask,
            )):
            return True
    dz_up = z_apex - z_start
    dz_dn = z_apex - z_end
    if dz_up <= 0.0:
        return False
    t_up = math.sqrt(2.0 * dz_up / gravity)
    t_dn = math.sqrt(2.0 * dz_dn / gravity)
    total_t = t_up + t_dn
    vz0 = gravity * t_up
    px, py, pz = x1, y1, z_start
    nseg = 6
    for seg in range(1, nseg + 1):
        s = seg / nseg
        t = s * total_t
        qx = x1 + (x2 - x1) * s
        qy = y1 + (y2 - y1) * s
        qz = z_start + vz0 * t - 0.5 * gravity * t * t
        if not _trace_clear_q2(
            headnodes, model_origins, node_planes, node_children,
            leaf_firstbrush, leaf_numbrushes, leafbrushes,
            brush_firstside, brush_numsides, brush_contents,
            brushside_planes, brushside_texinfo, texinfo_flags,
            plane_normals, plane_dists, plane_types,
            px, py, pz, qx, qy, qz,
            minx, miny, minz, maxx, maxy, maxz, contentmask,
        ):
            return False
        px, py, pz = qx, qy, qz
    return True


@njit(cache=True)
def _build_rj_edges_numba_q2(
    headnodes, model_origins, node_planes, node_children,
    leaf_firstbrush, leaf_numbrushes, leafbrushes,
    brush_firstside, brush_numsides, brush_contents,
    brushside_planes, brushside_texinfo, texinfo_flags,
    plane_normals, plane_dists, plane_types,
    node_i, node_j, node_f, x0, y0, nx, ny,
    col_start, col_count, col_nodes,
    rj_max_z, rj_max_horiz, rj_time_cost, rj_health_cost, rj_health_weight,
    hull_z, jump, gravity, walk_speed, xy_ofs,
    minx, miny, minz, maxx, maxy, maxz, contentmask,
):
    """Build Q2 standing-box ceiling-checked rocket-jump climb edges via qmap/trace.py."""
    N = len(node_i)
    r_cells = int(math.ceil(rj_max_horiz / 16.0))
    max_h2 = rj_max_horiz * rj_max_horiz
    fixed_penalty = rj_time_cost * walk_speed + rj_health_cost * rj_health_weight

    headroom = np.empty(N, np.float64)
    for u in range(N):
        ux = x0 + node_i[u] * 16.0 + 8.0 + xy_ofs
        uy = y0 + node_j[u] * 16.0 + 8.0 + xy_ofs
        headroom[u] = _climb_headroom_q2(
            headnodes, model_origins, node_planes, node_children,
            leaf_firstbrush, leaf_numbrushes, leafbrushes,
            brush_firstside, brush_numsides, brush_contents,
            brushside_planes, brushside_texinfo, texinfo_flags,
            plane_normals, plane_dists, plane_types,
            ux, uy, node_f[u] + hull_z + 0.5, rj_max_z + 16.0,
            minx, miny, minz, maxx, maxy, maxz, contentmask,
        )

    max_off = (2 * r_cells + 1) * (2 * r_cells + 1)
    off_di = np.empty(max_off, np.int64)
    off_dj = np.empty(max_off, np.int64)
    off_h = np.empty(max_off, np.float64)
    off_sec = np.empty(max_off, np.int64)
    n_off = 0
    for di in range(-r_cells, r_cells + 1):
        for dj in range(-r_cells, r_cells + 1):
            if di == 0 and dj == 0:
                continue
            h2 = (di * 16.0) ** 2 + (dj * 16.0) ** 2
            if h2 <= max_h2 + 1e-6:
                off_di[n_off] = di
                off_dj[n_off] = dj
                off_h[n_off] = math.sqrt(h2)
                ang = math.atan2(float(dj), float(di))
                if ang < 0.0:
                    ang += 2.0 * math.pi
                sec = int(ang / (2.0 * math.pi) * 16.0)
                if sec >= 16:
                    sec = 15
                off_sec[n_off] = sec
                n_off += 1
    order = np.argsort(off_h[:n_off])
    s_di = off_di[order]
    s_dj = off_dj[order]
    s_h = off_h[order]
    s_sec = off_sec[order]

    out_u = []
    out_v = []
    out_c = []
    best_cost = np.empty((16, 8), np.float64)
    best_node = np.empty((16, 8), np.int64)

    for u in range(N):
        hr = headroom[u]
        if hr < 0.0:
            continue
        ui = node_i[u]
        uj = node_j[u]
        uf = node_f[u]
        ux = x0 + ui * 16.0 + 8.0 + xy_ofs
        uy = y0 + uj * 16.0 + 8.0 + xy_ofs
        for s in range(16):
            for b in range(8):
                best_cost[s, b] = 1e18
                best_node[s, b] = -1
        any_found = False
        for oi in range(n_off):
            ti = ui + s_di[oi]
            tj = uj + s_dj[oi]
            if ti < 0 or ti >= nx or tj < 0 or tj >= ny:
                continue
            cell_idx = ti * ny + tj
            cnt = col_count[cell_idx]
            if cnt == 0:
                continue
            start = col_start[cell_idx]
            horiz = s_h[oi]
            sec = s_sec[oi]
            vx = x0 + ti * 16.0 + 8.0 + xy_ofs
            vy = y0 + tj * 16.0 + 8.0 + xy_ofs
            for k in range(start, start + cnt):
                v = col_nodes[k]
                dz = node_f[v] - uf
                if dz <= jump or dz > rj_max_z:
                    continue
                band = int((dz - jump) / 32.0)
                if band < 0:
                    band = 0
                elif band > 7:
                    band = 7
                t_up = math.sqrt(2.0 * (dz + 4.0) / gravity)
                t_dn = math.sqrt(2.0 * 4.0 / gravity)
                flight = (t_up + t_dn) * walk_speed
                cost = (horiz if horiz > flight else flight) + fixed_penalty
                if cost >= best_cost[sec, band]:
                    continue
                if _rj_arc_clear_q2(
                    headnodes, model_origins, node_planes, node_children,
                    leaf_firstbrush, leaf_numbrushes, leafbrushes,
                    brush_firstside, brush_numsides, brush_contents,
                    brushside_planes, brushside_texinfo, texinfo_flags,
                    plane_normals, plane_dists, plane_types,
                    ux, uy, uf, vx, vy, node_f[v], hr, hull_z, gravity,
                    minx, miny, minz, maxx, maxy, maxz, contentmask,
                ):
                    best_cost[sec, band] = cost
                    best_node[sec, band] = v
                    any_found = True
        if any_found:
            for s in range(16):
                for b in range(8):
                    if best_node[s, b] >= 0:
                        out_u.append(u)
                        out_v.append(best_node[s, b])
                        out_c.append(best_cost[s, b])
    return out_u, out_v, out_c


@njit(cache=True)
def _build_q2_double_jump_edges_numba(
    headnodes, model_origins, node_planes, node_children,
    leaf_firstbrush, leaf_numbrushes, leafbrushes,
    brush_firstside, brush_numsides, brush_contents,
    brushside_planes, brushside_texinfo, texinfo_flags,
    plane_normals, plane_dists, plane_types,
    node_i, node_j, node_f, x0, y0, nx, ny,
    col_start, col_count, col_nodes,
    dj_max_horiz, hull_z, step, jump, v0_j, v_cap, gravity, walk_speed, xy_ofs,
    minx, miny, minz, maxx, maxy, maxz, contentmask,
):
    """Build opt-in Q2 step/crate double-jump climb edges with ceiling checks via qmap/trace.py.

    Matches real Q2 pmove (pmove/template.c:566,690): PM_CatagorizePosition only sets groundentity
    when velocity[2] <= v_cap (180), so risers below h_min = (v0^2 - v_cap^2)/(2*g) (~25.3u) give
    no double-jump bonus. Risers in [h_min, v0^2/(2*g) + step) (~25.3..63.5u) reached via mid-air
    step-up carry bonus = min(v_cap, sqrt(v0^2 - 2*g*max(0, h - step))) into the second jump.
    """
    N = len(node_i)
    r_cells = int(math.ceil(dj_max_horiz / 16.0))
    max_h2 = dj_max_horiz * dj_max_horiz

    max_off = (2 * r_cells + 1) * (2 * r_cells + 1)
    off_di = np.empty(max_off, np.int64)
    off_dj = np.empty(max_off, np.int64)
    off_h = np.empty(max_off, np.float64)
    n_off = 0
    for di in range(-r_cells, r_cells + 1):
        for dj in range(-r_cells, r_cells + 1):
            if di == 0 and dj == 0:
                continue
            h2 = (di * 16.0) ** 2 + (dj * 16.0) ** 2
            if h2 <= max_h2 + 1e-6:
                off_di[n_off] = di
                off_dj[n_off] = dj
                off_h[n_off] = math.sqrt(h2)
                n_off += 1
    order = np.argsort(off_h[:n_off])
    s_di = off_di[order]
    s_dj = off_dj[order]
    s_h = off_h[order]

    h_min = (v0_j * v0_j - v_cap * v_cap) / (2.0 * gravity)
    h_max = (v0_j * v0_j) / (2.0 * gravity) + step
    max_apex = ((v0_j + v_cap) * (v0_j + v_cap)) / (2.0 * gravity)

    out_u = []
    out_v = []
    out_c = []
    for u in range(N):
        ui = node_i[u]
        uj = node_j[u]
        uf = node_f[u]
        ux = x0 + ui * 16.0 + 8.0 + xy_ofs
        uy = y0 + uj * 16.0 + 8.0 + xy_ofs

        # Find best takeoff floor p within jump reach that lands on riser u with 0 < v_z <= v_cap.
        max_dz = 0.0
        for oi in range(n_off):
            pi = ui + s_di[oi]
            pj = uj + s_dj[oi]
            if pi < 0 or pi >= nx or pj < 0 or pj >= ny:
                continue
            cell_idx = pi * ny + pj
            cnt = col_count[cell_idx]
            if cnt == 0:
                continue
            start = col_start[cell_idx]
            px = x0 + pi * 16.0 + 8.0 + xy_ofs
            py = y0 + pj * 16.0 + 8.0 + xy_ofs
            for k in range(start, start + cnt):
                p = col_nodes[k]
                pf = node_f[p]
                h = uf - pf
                if h < h_min - 1e-6 or h >= h_max - 1e-6:
                    continue
                eff_h = h - step
                if eff_h < 0.0:
                    eff_h = 0.0
                rem_v2 = v0_j * v0_j - 2.0 * gravity * eff_h
                if rem_v2 <= 0.0:
                    continue
                bonus = math.sqrt(rem_v2)
                if bonus > v_cap:
                    bonus = v_cap
                v_dj = v0_j + bonus
                h_apex = (v_dj * v_dj) / (2.0 * gravity)
                if h_apex <= max_dz + 1e-6:
                    continue
                hr_p = _climb_headroom_q2(
                    headnodes, model_origins, node_planes, node_children,
                    leaf_firstbrush, leaf_numbrushes, leafbrushes,
                    brush_firstside, brush_numsides, brush_contents,
                    brushside_planes, brushside_texinfo, texinfo_flags,
                    plane_normals, plane_dists, plane_types,
                    px, py, pf + hull_z + 0.5, h + 6.0,
                    minx, miny, minz, maxx, maxy, maxz, contentmask,
                )
                if hr_p < 0.0:
                    continue
                approach_ok = False
                if hr_p >= h + 0.5:
                    if _trace_clear_q2(
                        headnodes, model_origins, node_planes, node_children,
                        leaf_firstbrush, leaf_numbrushes, leafbrushes,
                        brush_firstside, brush_numsides, brush_contents,
                        brushside_planes, brushside_texinfo, texinfo_flags,
                        plane_normals, plane_dists, plane_types,
                        px, py, uf + hull_z + 0.5, ux, uy, uf + hull_z + 0.5,
                        minx, miny, minz, maxx, maxy, maxz, contentmask,
                    ):
                        approach_ok = True
                if not approach_ok:
                    approach_ok = _rj_arc_clear_q2(
                        headnodes, model_origins, node_planes, node_children,
                        leaf_firstbrush, leaf_numbrushes, leafbrushes,
                        brush_firstside, brush_numsides, brush_contents,
                        brushside_planes, brushside_texinfo, texinfo_flags,
                        plane_normals, plane_dists, plane_types,
                        px, py, pf, ux, uy, uf, hr_p, hull_z, gravity,
                        minx, miny, minz, maxx, maxy, maxz, contentmask,
                    )
                if approach_ok:
                    max_dz = h_apex
                    if max_dz >= max_apex - 1e-6:
                        break
            if max_dz >= max_apex - 1e-6:
                break

        if max_dz <= jump:
            continue
        hr = _climb_headroom_q2(
            headnodes, model_origins, node_planes, node_children,
            leaf_firstbrush, leaf_numbrushes, leafbrushes,
            brush_firstside, brush_numsides, brush_contents,
            brushside_planes, brushside_texinfo, texinfo_flags,
            plane_normals, plane_dists, plane_types,
            ux, uy, uf + hull_z + 0.5, max_dz + 16.0,
            minx, miny, minz, maxx, maxy, maxz, contentmask,
        )
        if hr < 0.0:
            continue
        for oi in range(n_off):
            ti = ui + s_di[oi]
            tj = uj + s_dj[oi]
            if ti < 0 or ti >= nx or tj < 0 or tj >= ny:
                continue
            cell_idx = ti * ny + tj
            cnt = col_count[cell_idx]
            if cnt == 0:
                continue
            start = col_start[cell_idx]
            horiz = s_h[oi]
            vx = x0 + ti * 16.0 + 8.0 + xy_ofs
            vy = y0 + tj * 16.0 + 8.0 + xy_ofs
            for k in range(start, start + cnt):
                v = col_nodes[k]
                dz = node_f[v] - uf
                if dz <= jump or dz > max_dz:
                    continue
                if _rj_arc_clear_q2(
                    headnodes, model_origins, node_planes, node_children,
                    leaf_firstbrush, leaf_numbrushes, leafbrushes,
                    brush_firstside, brush_numsides, brush_contents,
                    brushside_planes, brushside_texinfo, texinfo_flags,
                    plane_normals, plane_dists, plane_types,
                    ux, uy, uf, vx, vy, node_f[v], hr, hull_z, gravity,
                    minx, miny, minz, maxx, maxy, maxz, contentmask,
                ):
                    t_up = math.sqrt(2.0 * (dz + 4.0) / gravity)
                    t_dn = math.sqrt(2.0 * 4.0 / gravity)
                    flight = (t_up + t_dn) * walk_speed
                    cost = (horiz if horiz > flight else flight) + 48.0
                    out_u.append(u)
                    out_v.append(v)
                    out_c.append(cost)
    return out_u, out_v, out_c


@njit(cache=True)
def _filter_los_lower_nodes_q2(
    headnodes, model_origins, node_planes, node_children,
    leaf_firstbrush, leaf_numbrushes, leafbrushes,
    brush_firstside, brush_numsides, brush_contents,
    brushside_planes, brushside_texinfo, texinfo_flags,
    plane_normals, plane_dists, plane_types,
    low_pts, rep_pts, max_r2, eye, body, contentmask,
):
    """Q2 BSP38 mask of lower nodes with eye<->body point-trace LOS to at least one platform rep."""
    M = len(low_pts)
    K = len(rep_pts)
    keep = np.zeros(M, np.bool_)
    single = len(headnodes) == 1
    h0 = headnodes[0]
    for i in range(M):
        lx, ly, lz = low_pts[i, 0], low_pts[i, 1], low_pts[i, 2]
        lez = lz + eye
        lbz = lz + body
        for j in range(K):
            px, py, pz = rep_pts[j, 0], rep_pts[j, 1], rep_pts[j, 2]
            dx = px - lx
            dy = py - ly
            if dx * dx + dy * dy > max_r2:
                continue
            if single:
                _, ss1, f1, _, _, _, _, _, _, _, _, _, _ = trace.q2_box_trace(
                    h0, node_planes, node_children,
                    leaf_firstbrush, leaf_numbrushes, leafbrushes,
                    brush_firstside, brush_numsides, brush_contents,
                    brushside_planes, brushside_texinfo, texinfo_flags,
                    plane_normals, plane_dists, plane_types,
                    lx, ly, lez, px, py, pz + body,
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, contentmask,
                )
            else:
                _, ss1, f1, _, _, _, _, _, _, _, _, _, _ = trace.q2_box_trace_multi(
                    headnodes, model_origins, node_planes, node_children,
                    leaf_firstbrush, leaf_numbrushes, leafbrushes,
                    brush_firstside, brush_numsides, brush_contents,
                    brushside_planes, brushside_texinfo, texinfo_flags,
                    plane_normals, plane_dists, plane_types,
                    lx, ly, lez, px, py, pz + body,
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, contentmask,
                )
            if not ss1 and f1 >= 1.0:
                keep[i] = True
                break
            if single:
                _, ss2, f2, _, _, _, _, _, _, _, _, _, _ = trace.q2_box_trace(
                    h0, node_planes, node_children,
                    leaf_firstbrush, leaf_numbrushes, leafbrushes,
                    brush_firstside, brush_numsides, brush_contents,
                    brushside_planes, brushside_texinfo, texinfo_flags,
                    plane_normals, plane_dists, plane_types,
                    px, py, pz + eye, lx, ly, lbz,
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, contentmask,
                )
            else:
                _, ss2, f2, _, _, _, _, _, _, _, _, _, _ = trace.q2_box_trace_multi(
                    headnodes, model_origins, node_planes, node_children,
                    leaf_firstbrush, leaf_numbrushes, leafbrushes,
                    brush_firstside, brush_numsides, brush_contents,
                    brushside_planes, brushside_texinfo, texinfo_flags,
                    plane_normals, plane_dists, plane_types,
                    px, py, pz + eye, lx, ly, lbz,
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, contentmask,
                )
            if not ss2 and f2 >= 1.0:
                keep[i] = True
                break
    return keep


def _q2_accel_move_time(dist, speed, accel, decel):
    """Travel time (seconds) for a Q2 g_func.c mover over `dist` with `speed`, `accel`, `decel`."""
    dist = float(dist)
    speed = max(1e-6, float(speed))
    if dist <= 0.0:
        return 0.0
    if accel is None or decel is None or accel <= 0.0 or decel <= 0.0:
        return dist / speed
    if abs(accel - speed) < 1e-6 and abs(decel - speed) < 1e-6:
        return dist / speed
    d_acc = (speed * speed) / (2.0 * accel)
    d_dec = (speed * speed) / (2.0 * decel)
    if d_acc + d_dec <= dist:
        return speed / accel + speed / decel + (dist - d_acc - d_dec) / speed
    inv = (1.0 / accel) + (1.0 / decel)
    v_peak = math.sqrt(2.0 * dist / inv)
    return v_peak * inv


def _format_normal(nx, ny):
    if abs(nx) > 0.95:
        return '+x' if nx > 0 else '-x'
    if abs(ny) > 0.95:
        return '+y' if ny > 0 else '-y'
    return f'({nx:.1f},{ny:.1f})'


def _identify_solid(B, hx, hy, hz, nx, ny):
    """Best-matching BSP face texture and owner at surface point (hx, hy, hz) with normal (nx, ny)."""
    best = None
    for n, d_pl, mn, mx, tex, owner in B.solid_faces:
        if n[0] * nx + n[1] * ny < 0.9:
            continue
        pdist = abs(n[0] * hx + n[1] * hy + n[2] * hz - d_pl)
        if pdist > 4.0:
            continue
        if (mn[0] - 16 <= hx <= mx[0] + 16 and mn[1] - 16 <= hy <= mx[1] + 16
                and mn[2] - 24 <= hz <= mx[2] + 24):
            cx = 0.5 * (mn[0] + mx[0])
            cy = 0.5 * (mn[1] + mx[1])
            score = (pdist, math.hypot(hx - cx, hy - cy))
            if best is None or score < best[0]:
                best = (score, tex, owner)
    nlab = _format_normal(nx, ny)
    if best is None:
        return f'({round(hx)}, {round(hy)}) [{nlab} solid]'
    _, tex, owner = best
    label = f'{owner}/{tex}' if owner != 'world' else (tex or 'solid')
    return f'({round(hx)}, {round(hy)}) [{nlab} {label}]'


def _bsp_pockets(B, nodes, R, adj_dir, x0, y0, max_opening=512, extra_poi_nodes=()):
    """Find blind pockets on the real player-hull graph: reachable floor with one way in/out,
    no item or spawn, whose geodesic depth from the opening exceeds its physical opening width."""
    game = getattr(B, 'game', _GAME)
    hull_z = -game.standing_box.mins[2]
    player_w = int(game.standing_box.width)
    reach_set = set(int(n) for n in np.nonzero(R)[0])
    if len(reach_set) < 4:
        return []

    adj = defaultdict(set)
    for u in reach_set:
        for v, _, _ in adj_dir[u]:
            if v in reach_set:
                adj[u].add(v)
                adj[v].add(u)

    col_nodes = defaultdict(list)
    for n in reach_set:
        i, j, _ = nodes[n]
        col_nodes[(i, j)].append(n)

    pois = set()
    for n in extra_poi_nodes:
        if n in reach_set:
            pois.add(int(n))

    def mark_near(x, y, z):
        gi, gj = int((x - x0) // C), int((y - y0) // C)
        for di in (-2, -1, 0, 1, 2):
            for dj in (-2, -1, 0, 1, 2):
                for n in col_nodes.get((gi + di, gj + dj), ()):
                    nx = x0 + nodes[n][0] * C + 8
                    ny = y0 + nodes[n][1] * C + 8
                    if abs(nx - x) <= 24 and abs(ny - y) <= 24 and abs(nodes[n][2] - z) <= 32:
                        pois.add(n)

    spawn_classes = set(game.spawn_classes) | ({'info_player_start2'} if not getattr(B, 'is_q2', False) else set())
    for e in B.ents:
        cl = e.get('classname', '')
        if cl in spawn_classes:
            o = origin(e)
            mark_near(o[0], o[1], o[2] - hull_z)
        elif _is_item_classname(cl, game):
            o = origin(e)
            ox, oy = _item_center_xy(cl, o, game)
            iz = _item_hull1_z(cl, o, game)
            if getattr(B, 'is_q2', False):
                drop = _q2_item_drop_trace(B, ox, oy, float(o[2]))
                if not drop.startsolid and drop.fraction < 1.0:
                    iz += drop.endpos[2] - float(o[2])
            mark_near(ox, oy, iz - hull_z)
        elif cl == 'trigger_secret':
            mi = model_index(e)
            if mi is not None and 0 < mi < len(B.models):
                orig = origin(e)
                bmn, bmx = B.model_bounds[mi]
                bx0, by0, bz0 = float(bmn[0] + orig[0]), float(bmn[1] + orig[1]), float(bmn[2] + orig[2])
                bx1, by1, bz1 = float(bmx[0] + orig[0]), float(bmx[1] + orig[1]), float(bmx[2] + orig[2])
                for n in reach_set:
                    nx_, ny_ = x0 + nodes[n][0] * C + 8, y0 + nodes[n][1] * C + 8
                    nf_ = nodes[n][2]
                    if bx0 - 16 <= nx_ <= bx1 + 16 and by0 - 16 <= ny_ <= by1 + 16 and bz0 - 56 < nf_ < bz1:
                        pois.add(n)
        elif cl == 'func_button':
            if float(e.get('health', 0) or 0) > 0:
                continue
            mi = model_index(e)
            if mi is not None and 0 < mi < len(B.models):
                orig = origin(e)
                bmn, bmx = B.model_bounds[mi]
                bx0, by0, bz0 = float(bmn[0] + orig[0]), float(bmn[1] + orig[1]), float(bmn[2] + orig[2])
                bx1, by1, bz1 = float(bmx[0] + orig[0]), float(bmx[1] + orig[1]), float(bmx[2] + orig[2])
                ang = int(round(float(e.get('angle', 0) or 0))) % 360
                if ang == 0:
                    fx0, fy0, fx1, fy1 = bx0 - 32.0, by0 - 8.0, bx0, by1 + 8.0
                elif ang == 180:
                    fx0, fy0, fx1, fy1 = bx1, by0 - 8.0, bx1 + 32.0, by1 + 8.0
                elif ang == 90:
                    fx0, fy0, fx1, fy1 = bx0 - 8.0, by0 - 32.0, bx1 + 8.0, by0
                elif ang == 270:
                    fx0, fy0, fx1, fy1 = bx0 - 8.0, by1, bx1 + 8.0, by1 + 32.0
                else:
                    fx0, fy0, fx1, fy1 = bx0 - 24.0, by0 - 24.0, bx1 + 24.0, by1 + 24.0
                standing_h = float(game.standing_height)
                for n in reach_set:
                    nx_, ny_ = x0 + nodes[n][0] * C + 8, y0 + nodes[n][1] * C + 8
                    nf_ = nodes[n][2]
                    if fx0 <= nx_ <= fx1 and fy0 <= ny_ <= fy1 and bz0 - standing_h <= nf_ <= bz1:
                        pois.add(n)

    def build_strips(axis):
        by_pos = defaultdict(list)
        for n in reach_set:
            i, j, f = nodes[n]
            by_pos[i if axis == 'x' else j].append((j if axis == 'x' else i, n, f))
        runs = defaultdict(list)
        for pos, items in by_pos.items():
            in_pos = {n for _, n, _ in items}
            seen = set()
            for _, n, _ in items:
                if n in seen:
                    continue
                comp, st = [], [n]
                seen.add(n)
                while st:
                    u = st.pop()
                    comp.append(u)
                    for v in adj[u]:
                        if v in in_pos and v not in seen:
                            seen.add(v)
                            st.append(v)
                coords = [nodes[u][1] if axis == 'x' else nodes[u][0] for u in comp]
                lo, hi = min(coords), max(coords)
                if (hi - lo + 1) * C + player_w > max_opening:
                    continue
                z_key = round(min(nodes[u][2] for u in comp) / 16)
                runs[(lo, hi, z_key)].append((pos, comp))
        strips = []
        for (lo, hi, _), plist in runs.items():
            plist.sort(key=lambda x: x[0])
            cur = [plist[0]]
            for item in plist[1:]:
                if item[0] == cur[-1][0] + 1:
                    cur.append(item)
                else:
                    strips.append((axis, lo, hi, cur))
                    cur = [item]
            strips.append((axis, lo, hi, cur))
        return strips

    def test_cut(cut_nodes):
        cut_set = set(cut_nodes)
        nbs = set()
        for c in cut_nodes:
            for m in adj[c]:
                if m not in cut_set:
                    nbs.add(m)
        if len(nbs) < 2:
            return None
        seeds, seen_nb = [], set()
        for u in nbs:
            if u in seen_nb:
                continue
            comp, st = [], [u]
            seen_nb.add(u)
            while st:
                x = st.pop()
                comp.append(x)
                for y in adj[x]:
                    if y in nbs and y not in seen_nb:
                        seen_nb.add(y)
                        st.append(y)
            seeds.append(comp)
        if len(seeds) < 2:
            return None
        queues = [deque(s) for s in seeds]
        owner = {}
        comps = [set(s) for s in seeds]
        for idx, s in enumerate(seeds):
            for x in s:
                owner[x] = idx
        alive = set(range(len(seeds)))
        parent = list(range(len(seeds)))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        finished = []
        while len(alive) > 1:
            for idx in list(alive):
                if idx not in alive:
                    continue
                if not queues[idx]:
                    alive.discard(idx)
                    finished.append(idx)
                    if len(alive) <= 1:
                        break
                    continue
                u = queues[idx].popleft()
                ru = find(idx)
                for v in adj[u]:
                    if v in cut_set:
                        continue
                    ov = owner.get(v)
                    if ov is None:
                        owner[v] = ru
                        comps[ru].add(v)
                        queues[ru].append(v)
                    else:
                        rv = find(ov)
                        if rv != ru:
                            if len(comps[ru]) < len(comps[rv]):
                                ru, rv = rv, ru
                            parent[rv] = ru
                            comps[ru] |= comps[rv]
                            queues[ru].extend(queues[rv])
                            queues[rv].clear()
                            alive.discard(rv)
                            if len(alive) <= 1:
                                break
                if len(alive) <= 1:
                    break
        out = []
        for idx in finished:
            r = find(idx)
            if r not in alive and len(comps[r]) < len(reach_set) // 2:
                out.append(comps[r])
        return out if out else None

    def pocket_depth(sl, comp):
        dist = {c: 0 for c in sl}
        dq = deque(sl)
        maxd = 0
        while dq:
            u = dq.popleft()
            for v in adj[u]:
                if v in comp and v not in dist:
                    dist[v] = dist[u] + 1
                    if dist[v] > maxd:
                        maxd = dist[v]
                    dq.append(v)
        return maxd * C

    pockets = []
    for axis, lo, hi, plist in build_strips('x') + build_strips('y'):
        w_phys = (hi - lo + 1) * C + player_w
        _, mid_sl = plist[len(plist) // 2]
        if not test_cut(mid_sl):
            continue
        for _, sl in plist:
            r2 = test_cut(sl)
            if not r2:
                continue
            for comp in r2:
                if comp & pois:
                    continue
                depth = pocket_depth(sl, comp)
                if depth > w_phys:
                    pockets.append((depth, w_phys, comp))

    pockets.sort(key=lambda x: (len(x[2]), x[0]), reverse=True)
    kept, used = [], set()
    for depth, w_phys, comp in pockets:
        if len(comp & used) > len(comp) * 0.25:
            continue
        xs = [x0 + nodes[n][0] * C for n in comp]
        ys = [y0 + nodes[n][1] * C for n in comp]
        zs = [round(nodes[n][2]) for n in comp]
        kept.append(dict(
            depth=depth, width=w_phys, cells=len(comp),
            x0=min(xs), x1=max(xs) + C, y0=min(ys), y1=max(ys) + C,
            zlo=min(zs), zhi=max(zs),
        ))
        used |= comp
    return kept


# ------------------------------------------------------------------ profile
def model_index(e):
    m = e.get('model', '')
    return int(m[1:]) if m.startswith('*') else None


def origin(e):
    return np.array([float(v) for v in e.get('origin', '0 0 0').split()])


def _add_water_swim_edges(adj, nodes, x0, y0, colof, nid, S1, LC, *,
                          xy_ofs=0.0, is_water=None, step=None, hull_z=None,
                          steep_cols=None, steep_swim_nodes=None):
    """Connect water-submerged floor nodes to adjacent ledges reachable by swimming up."""
    if is_water is None:
        is_water = lambda c: c == -3
    step_h = STEP if step is None else step
    hz = HULL_Z if hull_z is None else hull_z
    in_water = []
    for n, (i, j, f) in enumerate(nodes):
        x, y = x0 + i * C + 8 + xy_ofs, y0 + j * C + 8 + xy_ofs
        if (is_water(LC(x, y, f + 8)) or is_water(LC(x, y, f + 32))
                or (steep_swim_nodes and n in steep_swim_nodes and is_water(LC(x, y, f + 4)))):
            in_water.append(n)
    if not in_water:
        return 0
    added = 0
    D8 = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
    for n in in_water:
        i, j, f = nodes[n]
        x, y = x0 + i * C + 8 + xy_ofs, y0 + j * C + 8 + xy_ofs
        is_st_swim = bool(steep_swim_nodes and n in steep_swim_nodes)
        if is_st_swim and is_water(LC(x, y, f + 4.0)):
            z_top = f + 4.0
        else:
            z_top = f + 8.0 if is_water(LC(x, y, f + 8)) else f + 32.0
        z_prev = z_top
        while z_top < f + 512.0 and is_water(LC(x, y, z_top)) and not S1(x, y, z_top + hz):
            z_prev = z_top
            z_top += 16.0
        if is_st_swim and z_top > z_prev:
            # Refine true waterline (~1u) so unstandable submerged bank cells cannot overshoot
            # the +32u waterjump ceiling by up to 16u and mask a 48u-below-rim pool trap.
            lo_w, hi_w = z_prev, z_top
            for _ in range(4):
                mid_w = 0.5 * (lo_w + hi_w)
                if is_water(LC(x, y, mid_w)) and not S1(x, y, mid_w + hz):
                    lo_w = mid_w
                else:
                    hi_w = mid_w
            z_top = hi_w  # first dry sample (<= 1u above the surface), so exactly 32u below still climbs
        for di, dj in D8:
            fl = colof.get((i + di, j + dj))
            if fl:
                nx_, ny_ = x0 + (i + di) * C + 8 + xy_ofs, y0 + (j + dj) * C + 8 + xy_ofs
                for k, g in enumerate(fl):
                    if f + step_h < g <= z_top + 32.0 and not S1(x, y, g + hz + 1.0) and not S1(nx_, ny_, g + hz + 1.0):
                        if di and dj and (S1(nx_, y, g + hz + 1.0) or S1(x, ny_, g + hz + 1.0)):
                            continue
                        # Climbing out of water onto a dry lip (at or above waterline) uses a
                        # waterjump hop (v_z = 225 in NQ client.qc, 310 in QW pmove.c where
                        # PM_FlyMove restores primal_velocity during waterjumptime, 350 in Q2
                        # pmove.c). Require a conservative +8u safety margin (>= 64u headroom
                        # for the 56u hull) to guard tight off-grid overhangs over dry lips.
                        if not is_water(LC(x, y, g + 1.0)):
                            wj_z = g + hz + WATERJUMP_HEADROOM_EXTRA - 0.5
                            if S1(x, y, wj_z) or S1(nx_, ny_, wj_z):
                                continue
                            if di and dj and (S1(nx_, y, wj_z) or S1(x, ny_, wj_z)):
                                continue
                        m = nid[(i + di, j + dj, k)]
                        cost = C * math.hypot(di, dj) + (g - f) * 1.2
                        adj[n].append((m, cost, 'swim'))
                        added += 1
            if not steep_cols:
                continue
            px1_s = x0 + (i + di) * C + 8 + xy_ofs
            py1_s = y0 + (j + dj) * C + 8 + xy_ofs
            st1 = steep_cols.get((i + di, j + dj))
            bank = lambda st, px_b, py_b: [
                is_water(LC(px_b, py_b, sf + 4.0))
                for sf, _, _, _ in (st or ())
                if f - step_h <= sf <= z_top + 32.0
            ]
            wet1 = bank(st1, px1_s, py1_s)
            dry_run = 0 if any(wet1) else 1
            if not wet1:
                continue
            # Swim up over a submerged or partially emerged steep sloped bank (e.g. a buttress
            # inside a water pool whose water sits below the rim) to a real standable ledge
            # along (di, dj).
            for s in range(2, 17):
                if s > 2:
                    pi_m, pj_m = i + di * (s - 1), j + dj * (s - 1)
                    px_m = x0 + pi_m * C + 8 + xy_ofs
                    py_m = y0 + pj_m * C + 8 + xy_ofs
                    st_mid = steep_cols.get((pi_m, pj_m))
                    wet_m = bank(st_mid, px_m, py_m)
                    dry_run = 0 if any(wet_m) else dry_run + 1
                    if not wet_m or dry_run > 3:  # emerged bank: at most 32u of rise at >45 deg
                        break
                tfl = colof.get((i + di * s, j + dj * s))
                if not tfl:
                    continue
                lx = x0 + (i + di * s) * C + 8 + xy_ofs
                ly = y0 + (j + dj * s) * C + 8 + xy_ofs
                hit_ledge = False
                for k, g in enumerate(tfl):
                    if not (f - step_h <= g <= z_top + 32.0):
                        continue
                    z_chk = max(f, g) + hz + 1.0
                    dry_lip = not is_water(LC(x, y, g + 1.0))
                    wj_z = g + hz + WATERJUMP_HEADROOM_EXTRA - 0.5 if dry_lip else z_chk
                    if S1(x, y, z_chk) or S1(lx, ly, z_chk):
                        continue
                    if dry_lip and (S1(x, y, wj_z) or S1(lx, ly, wj_z)):
                        continue
                    path_ok = True
                    for t in range(1, s + 1):
                        px_ = x0 + (i + di * t) * C + 8 + xy_ofs
                        py_ = y0 + (j + dj * t) * C + 8 + xy_ofs
                        if S1(px_, py_, z_chk) or (dry_lip and S1(px_, py_, wj_z)):
                            path_ok = False
                            break
                        if di and dj:
                            prev_x = x0 + (i + di * (t - 1)) * C + 8 + xy_ofs
                            prev_y = y0 + (j + dj * (t - 1)) * C + 8 + xy_ofs
                            if S1(px_, prev_y, z_chk) or S1(prev_x, py_, z_chk):
                                path_ok = False
                                break
                            if dry_lip and (S1(px_, prev_y, wj_z) or S1(prev_x, py_, wj_z)):
                                path_ok = False
                                break
                    if path_ok:
                        m = nid[(i + di * s, j + dj * s, k)]
                        if m != n:
                            cost = C * math.hypot(di, dj) * s + max(0.0, g - f) * 1.2
                            adj[n].append((m, cost, 'swim'))
                            added += 1
                            hit_ledge = True
                if hit_ledge:
                    break
    return added


def _resolve_sp_gravity(path=None, name=None, gravity=None):
    """Resolve effective vanilla Quake 1 sv_gravity (u/s^2) for SP drop analysis.

    Priority: explicit override (--gravity) > vanilla world.qc `e1m8` (100) > default 800.
    Vanilla progs ignore worldspawn `gravity`/`sv_gravity` keys, so mod gravity requires --gravity.
    """
    if gravity is not None:
        g = float(gravity)
        if not math.isfinite(g) or g <= 0.0:
            raise ValueError(f'gravity must be finite and > 0, got {gravity!r}')
        return g, 'override'
    stems = []
    if path is not None:
        stems.append(os.path.splitext(os.path.basename(str(path)))[0].strip().lower())
    if name:
        stems.append(str(name).strip().lower())
    if 'e1m8' in stems:
        return E1M8_GRAVITY, 'e1m8 default'
    return GRAVITY, 'default'


def _format_sp_drop_note(label, pt_str, drop, land_z, in_water, gravity):
    """Format an informational SP note describing an elevated spawn's vertical drop."""
    v_impact = math.sqrt(2.0 * gravity * max(0.0, drop))
    if in_water:
        return f'{label} at {pt_str} drops {drop:g}u into water onto floor z={land_z:g} (0 fall damage)'
    if v_impact <= SP_FALL_DAMAGE_SPEED:
        return (
            f'{label} at {pt_str} drops {drop:g}u onto floor z={land_z:g} '
            f'(~{v_impact:.0f} u/s at sv_gravity={gravity:g}; 0 fall damage)'
        )
    return (
        f'{label} at {pt_str} drops {drop:g}u onto dry floor z={land_z:g} '
        f'(~{v_impact:.0f} u/s at sv_gravity={gravity:g}; 5 HP Quake 1 fall damage — '
        f'water or lower sv_gravity avoids damage)'
    )


def _hull_overlaps_box(x, y, zo, box):
    """True when hull-1 player box at origin (x, y, zo) strictly overlaps AABB `box`."""
    return (
        box[0] + 1e-3 < x + 16.0 and x - 16.0 < box[3] - 1e-3
        and box[1] + 1e-3 < y + 16.0 and y - 16.0 < box[4] - 1e-3
        and box[2] + 1e-3 < zo + 32.0 and zo - 24.0 < box[5] - 1e-3
    )


def _resolve_bsp_spawn_drop(
    x_, y_, z_, *,
    roots, B, root0, m0, x0, y0,
    colof_, nid_, node_xyz_, N_static,
    node_near_fn,
    door_node_owners=None,
    init_door_boxes=(),
    init_only=True,
    lethal_hurt_boxes=(),
):
    """Resolve an SP spawn at entity origin (x_, y_, z_) to a walkable floor node.

    Standing spawns (within 16u of floor) use the fast path after rejecting spawns deeply
    clipped inside solid/doors, lava/slime, or lethal trigger_hurt volumes. Elevated mid-air
    spawns trace straight down in hull-1 through unobstructed air to the first static floor or
    initial func_door top, rejecting void/clipped/lava/slime/lethal trigger_hurt drops without
    tunneling through solid slabs.
    """
    def _is_blocked_at(zt):
        if _solid1(roots, B.cplane, B.cchild, B.pn, B.pd, x_, y_, zt):
            return True
        if init_only and init_door_boxes and any(_hull_overlaps_box(x_, y_, zt, b) for b in init_door_boxes):
            return True
        return False

    # Vanilla NQ SV_CheckStuck (WinQuake sv_phys.c:783-792) lifts a slightly sunk player up to 17u
    # (`for (z=0 ; z<18 ; z++)`, e.g. spawns straddling a 16u step edge or resting low on an
    # initial func_door top). Treat a spawn as clipped only when hull-1 is solid or overlaps an
    # initial door box at z_ and every step from z_+1 through z_+17.
    z_clear = None
    for dz_u in range(0, 18):
        zt = float(z_) + dz_u
        if not _is_blocked_at(zt):
            z_clear = zt
            break

    n_near = node_near_fn(x_, y_, z_)
    if n_near is not None:
        nf = float(node_xyz_[n_near][2])
        drop_near = (z_ - 24.0) - nf
        if drop_near <= 16.0:
            if z_clear is None:
                return None, dict(kind='clipped', drop=0.0, landing_z=None, in_water=False)
            if _leaf(root0, B.nplane, B.nchild, B.lcont, B.pn, B.pd, x_, y_, z_clear - 20.0) in (-4, -5):
                return None, dict(kind='hazard', drop=0.0, landing_z=None, in_water=False)
            if lethal_hurt_boxes:
                hdmg_ = _hull_swept_hits_hurt(x_, y_, min(z_clear - 24.0, nf), z_clear - 24.0, lethal_hurt_boxes)
                if hdmg_ is not None:
                    return None, dict(kind='hurt', drop=0.0, landing_z=None, in_water=False, dmg=hdmg_)
            return n_near, dict(kind='floor', drop=max(0.0, drop_near), landing_z=nf, in_water=False)

    # Elevated spawn: spawn origin (or SV_CheckStuck-lifted origin) must be in clear hull-1 air
    if z_clear is None:
        return None, dict(kind='clipped', drop=0.0, landing_z=None, in_water=False)
    c_orig = _leaf(root0, B.nplane, B.nchild, B.lcont, B.pn, B.pd, x_, y_, z_clear)
    c_feet = _leaf(root0, B.nplane, B.nchild, B.lcont, B.pn, B.pd, x_, y_, z_clear - 20.0)
    if c_orig in (-4, -5) or c_feet in (-4, -5):
        return None, dict(kind='hazard', drop=0.0, landing_z=None, in_water=False)
    if lethal_hurt_boxes:
        hdmg_s = _hull_swept_hits_hurt(x_, y_, z_clear - 24.0, z_clear - 24.0, lethal_hurt_boxes)
        if hdmg_s is not None:
            return None, dict(kind='hurt', drop=0.0, landing_z=None, in_water=False, dmg=hdmg_s)

    z_door_top = None
    if init_only and init_door_boxes:
        for b in init_door_boxes:
            if (b[0] + 1e-3 < x_ + 16.0 and x_ - 16.0 < b[3] - 1e-3
                    and b[1] + 1e-3 < y_ + 16.0 and y_ - 16.0 < b[4] - 1e-3
                    and b[5] <= z_clear - 24.0 + 1.0):
                if z_door_top is None or b[5] > z_door_top:
                    z_door_top = float(b[5])

    z_min = float(m0['mn'][2]) - 8.0
    z_prev = float(z_clear)
    z_cur = z_prev - 4.0
    hit_solid = False
    z_land_origin = None
    hit_hazard = False

    while z_cur >= z_min - 4.0:
        if z_door_top is not None and (z_cur - 24.0) <= z_door_top:
            z_door_orig = z_door_top + 24.0
            if not _solid1(roots, B.cplane, B.cchild, B.pn, B.pd, x_, y_, z_door_orig):
                z_land_origin = z_door_orig
                hit_solid = True
                break
        if _solid1(roots, B.cplane, B.cchild, B.pn, B.pd, x_, y_, z_cur):
            lo_s, hi_e = z_cur, z_prev
            for _ in range(6):
                mid_z = 0.5 * (lo_s + hi_e)
                if _solid1(roots, B.cplane, B.cchild, B.pn, B.pd, x_, y_, mid_z):
                    lo_s = mid_z
                else:
                    hi_e = mid_z
            z_land_origin = hi_e
            hit_solid = True
            break
        lc_ = _leaf(root0, B.nplane, B.nchild, B.lcont, B.pn, B.pd, x_, y_, z_cur - 20.0)
        if lc_ in (-4, -5):
            hit_hazard = True
        z_prev = z_cur
        z_cur -= 4.0

    if not hit_solid:
        if lethal_hurt_boxes:
            hdmg_v = _hull_swept_hits_hurt(x_, y_, z_min - 24.0, z_clear - 24.0, lethal_hurt_boxes)
            if hdmg_v is not None:
                return None, dict(kind='hurt', drop=max(0.0, (z_ - 24.0) - (z_min - 24.0)), landing_z=None, in_water=False, dmg=hdmg_v)
        return None, dict(kind='void', drop=0.0, landing_z=None, in_water=False)

    z_land_floor = z_land_origin - 24.0
    lc_f4 = _leaf(root0, B.nplane, B.nchild, B.lcont, B.pn, B.pd, x_, y_, z_land_floor + 4.0)
    lc_f24 = _leaf(root0, B.nplane, B.nchild, B.lcont, B.pn, B.pd, x_, y_, z_land_floor + 24.0)
    if hit_hazard or lc_f4 in (-4, -5) or lc_f24 in (-4, -5):
        return None, dict(
            kind='hazard',
            drop=max(0.0, (z_ - 24.0) - z_land_floor),
            landing_z=z_land_floor,
            in_water=False,
        )
    if lethal_hurt_boxes:
        hdmg_d = _hull_swept_hits_hurt(x_, y_, z_land_floor, z_clear - 24.0, lethal_hurt_boxes)
        if hdmg_d is not None:
            return None, dict(
                kind='hurt',
                drop=max(0.0, (z_ - 24.0) - z_land_floor),
                landing_z=z_land_floor,
                in_water=False,
                dmg=hdmg_d,
            )
    # Quake 1 client.qc only cancels fall damage when water is present at landing (not mid-air above)
    in_water = (lc_f4 == -3 or lc_f24 == -3)

    gi0_, gj0_ = int((x_ - x0) // C), int((y_ - y0) // C)
    best_n = None
    best_key = None
    for di_, dj_ in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)):
        fls_ = colof_.get((gi0_ + di_, gj0_ + dj_))
        if not fls_:
            continue
        for k_, nf_ in enumerate(fls_):
            n_ = nid_[(gi0_ + di_, gj0_ + dj_, k_)]
            if (init_only and door_node_owners is not None and n_ >= N_static
                    and not any(ph_ == 'init' for _, ph_ in door_node_owners.get(n_, ()))):
                continue
            dz_ = abs(float(nf_) - z_land_floor)
            if dz_ > STEP:
                continue
            nx_, ny_, _ = node_xyz_[n_]
            zh_ = max(z_land_floor, float(nf_)) + 24.5
            if _solid1(roots, B.cplane, B.cchild, B.pn, B.pd, x_, y_, zh_):
                zh_ = max(z_land_floor, float(nf_)) + 24.0
            if not _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, x_, y_, zh_, nx_, ny_, zh_):
                continue
            ckey = (dz_ > 2.0, math.hypot(nx_ - x_, ny_ - y_), dz_)
            if best_key is None or ckey < best_key:
                best_key = ckey
                best_n = n_

    if best_n is None:
        return None, dict(
            kind='no_floor',
            drop=max(0.0, (z_ - 24.0) - z_land_floor),
            landing_z=z_land_floor,
            in_water=in_water,
        )
    land_z = float(node_xyz_[best_n][2])
    drop_dist = max(0.0, (z_ - 24.0) - land_z)
    return best_n, dict(
        kind='drop' if drop_dist > 1e-6 else 'floor',
        drop=drop_dist,
        landing_z=land_z,
        in_water=in_water,
    )


def _q2_point_mask_solid(tr_inst, x, y, z):
    """Exact Q2 point solidity test against MASK_SOLID (CONTENTS_SOLID | CONTENTS_WINDOW).

    In Q2 BSP38, a non-splitting CONTENTS_WINDOW detail brush ORs CONTENTS_WINDOW into its
    enclosing open leaf's leaf_contents everywhere in that leaf, so testing leaf-level
    `point_contents & MASK_SOLID` falsely reports solid outside the brush. Combine a
    world-only `CONTENTS_SOLID` leaf check (catching brush-free exterior void leaf 0 and
    world solid leaves) with exact zero-size brush containment across world + static
    submodels (`box_solid(..., box='point', mask=MASK_SOLID)`).
    """
    pt = (x, y, z)
    if (tr_inst.point_contents(pt, include_submodels=False) & trace.CONTENTS_SOLID) != 0:
        return True
    return tr_inst.box_solid(pt, box='point', mask=trace.MASK_SOLID)


def build_floor_graph(bsp_or_path, max_gap=128.0, exclusive_tele=False, gated_tele=False,
                      allow_spawn_drop=False, gravity=None, double_jump=False):
    """Build the 16-unit player-hull walkable floor graph and spawn reachability from BSP29/BSP2/BSP2rmq or BSP38.

    Shared by profile() and downstream BSP analyzers (combatprofile.py, etc.) so movement rules
    (walk/step/jump/drop/gap/tele/pad/plat/train/swim) and reachable floor nodes stay identical across tools.
    In arena mode, also models deep horizontal run-off drop-offs (`ARENA_DROP_MIN < f - lf <= ARENA_DROP_MAX`,
    up to `ARENA_DROP_MAX_H` within `ARENA_DROP_SPEED_FRAC * max_speed * sqrt(2 * drop / g)`) by sweeping
    the descending `v_z0 = 0` parabola after stepping 1 cell off a rim ledge so lower rooms/balconies under
    overhanging lintels resolve without clipping walls, ceilings, hazards, or lethal `trigger_hurt` volumes.
    When max_gap > 128 (e.g. --mode race), adds 'momentum_gap' edges up to max_gap units.
    When exclusive_tele is True (race mode), floor inside a trigger_teleport has only its teleport
    edge(s) as outgoing transitions so players cannot walk or jump across a reset zone.
    When gated_tele is True (sp mode), trigger_teleport entities with a targetname are deferred to
    `gated_teles` rather than added unconditionally to `adj`.
    When `gravity` differs from 800 (SP low/high gravity), scales jump height, ceiling-clipped
    arcs, horizontal gap reach, and trigger_push physics while keeping g=800 behavior unchanged.
    When `double_jump` is True on Q2 BSP38, adds opt-in Q2 step/crate double-jump climb edges
    (`kind='double_jump'`, `velocity[2] += 270`, pmove/template.c:690). These edges are off by
    default and excluded from `--check` trap/connectivity checks so they cannot hide one-way traps.
    """
    B = bsp_or_path if isinstance(bsp_or_path, BSP) else BSP(str(bsp_or_path))
    if exclusive_tele and B.is_q2:
        raise NotImplementedError(
            'Race mode (--mode race / exclusive_tele) is not supported on Quake 2 BSP38 '
            '(KTX /race is Quake 1 / QuakeWorld only).'
        )
    if (gated_tele or allow_spawn_drop) and B.is_q2:
        raise NotImplementedError(
            'Single-player mode (--mode sp / gated_tele / allow_spawn_drop) is not supported on Quake 2 BSP38 '
            '(Quake 1 single-player only).'
        )
    game = B.game
    step = game.step_height
    jump = game.jump_height
    sbox = game.standing_box
    hull_z = -sbox.mins[2]
    hull_top = sbox.maxs[2]
    hull_half = sbox.width / 2.0
    head = game.standing_height
    walk_speed = game.max_speed
    g_eff = float(gravity) if gravity is not None else float(game.gravity)
    max_velocity = game.max_velocity
    push_default_speed = game.push_default_speed
    m0 = B.models[0]
    mn, mx = m0['mn'], m0['mx']
    x0, y0 = math.floor(mn[0] / C) * C, math.floor(mn[1] / C) * C
    nx, ny = int(math.ceil((mx[0] - x0) / C)), int(math.ceil((mx[1] - y0) / C))

    if B.is_q2:
        col = B.col
        tr = B.tracer
        roots = tr.headnodes
        roots2 = None
        roots0 = tr.headnodes
        root0 = int(roots[0])
        xy_ofs = trace.Q2_SCAN_XY_OFFSET
        q2_mask_player = np.int32(trace.MASK_PLAYERSOLID)
        bminx, bminy, bminz = float(sbox.mins[0]), float(sbox.mins[1]), float(sbox.mins[2])
        bmaxx, bmaxy, bmaxz = float(sbox.maxs[0]), float(sbox.maxs[1]), float(sbox.maxs[2])
        if len(roots) == 1:
            S1 = lambda x, y, z: bool(trace.q2_box_solid(
                root0, col.node_planes, col.node_children,
                col.leaf_firstbrush, col.leaf_numbrushes, col.leafbrushes,
                col.brush_firstside, col.brush_numsides, col.brush_contents,
                col.brushside_planes, col.plane_normals, col.plane_dists, col.plane_types,
                x, y, z, bminx, bminy, bminz, bmaxx, bmaxy, bmaxz, q2_mask_player,
            ))
            LC = lambda x, y, z: int(trace.q2_point_contents(
                root0, col.node_planes, col.node_children, col.leaf_contents,
                col.plane_normals, col.plane_dists, col.plane_types, x, y, z,
            ))
        else:
            S1 = lambda x, y, z: bool(trace.q2_box_solid_multi(
                roots, tr.model_origins, col.node_planes, col.node_children,
                col.leaf_firstbrush, col.leaf_numbrushes, col.leafbrushes,
                col.brush_firstside, col.brush_numsides, col.brush_contents,
                col.brushside_planes, col.plane_normals, col.plane_dists, col.plane_types,
                x, y, z, bminx, bminy, bminz, bmaxx, bmaxy, bmaxz, q2_mask_player,
            ))
            LC = lambda x, y, z: int(trace.q2_point_contents_multi(
                roots, tr.model_origins, col.node_planes, col.node_children, col.leaf_contents,
                col.plane_normals, col.plane_dists, col.plane_types, x, y, z,
            ))
        S0 = lambda x, y, z: _q2_point_mask_solid(tr, x, y, z)
        is_water = lambda c: (c & trace.CONTENTS_WATER) != 0
        is_hazard = lambda c: (c & (trace.CONTENTS_SLIME | trace.CONTENTS_LAVA)) != 0
        raw = tr.scan_floors(
            float(x0), float(y0), nx, ny, float(mn[2]) - 8.0, float(mx[2]) + 40.0,
            box=sbox, mask=trace.MASK_PLAYERSOLID,
            min_normal_z=0.0, include_normals=True,
        )
    else:
        roots = [int(m0['h'][1])]
        roots2 = [int(m0['h'][2])]
        roots0 = [int(m0['h'][0])]
        for e in B.ents:
            if e.get('classname') == 'func_wall':
                mi = model_index(e)
                if mi and mi < len(B.models):
                    roots.append(int(B.models[mi]['h'][1]))
                    roots2.append(int(B.models[mi]['h'][2]))
                    roots0.append(int(B.models[mi]['h'][0]))
        roots = np.array(roots, np.int64)
        roots2 = np.array(roots2, np.int64)
        roots0 = np.array(roots0, np.int64)
        xy_ofs = 0.0
        S1 = lambda x, y, z: _solid1(roots, B.cplane, B.cchild, B.pn, B.pd, x, y, z)
        root0 = int(m0['h'][0])
        LC = lambda x, y, z: _leaf(root0, B.nplane, B.nchild, B.lcont, B.pn, B.pd, x, y, z)
        S0 = lambda x, y, z: _solid0(roots0, B.nplane, B.nchild, B.lcont, B.pn, B.pd, x, y, z)
        is_water = lambda c: c == -3
        is_hazard = lambda c: c in (-4, -5)
        raw = _scan_with_normals(
            roots, B.cplane, B.cchild, B.pn, B.pd,
            float(x0), float(y0), nx, ny, float(mn[2]) - 8, float(mx[2]) + 40,
            0.0,
        )

    # Unified player-box clear-segment and hit-normal trace helpers for steep slopes,
    # trigger_push, func_plat, and func_train (Q1 clipnodes or Q2 trace.py)
    if B.is_q2:
        def _trace_clear_box(x1_, y1_, z1_, x2_, y2_, z2_):
            return bool(_trace_clear_q2(
                roots, tr.model_origins, col.node_planes, col.node_children,
                col.leaf_firstbrush, col.leaf_numbrushes, col.leafbrushes,
                col.brush_firstside, col.brush_numsides, col.brush_contents,
                col.brushside_planes, col.brushside_texinfo, col.texinfo_flags,
                col.plane_normals, col.plane_dists, col.plane_types,
                float(x1_), float(y1_), float(z1_), float(x2_), float(y2_), float(z2_),
                bminx, bminy, bminz, bmaxx, bmaxy, bmaxz, q2_mask_player,
            ))

        def _trace_hit_normal(x1_, y1_, z1_, x2_, y2_, z2_):
            tr_ = tr.box_trace(
                (float(x1_), float(y1_), float(z1_)),
                (float(x2_), float(y2_), float(z2_)),
                box=sbox, mask=trace.MASK_PLAYERSOLID,
            )
            if tr_.allsolid or tr_.fraction >= 1.0 or tr_.plane_idx < 0:
                return None, None
            return np.array(tr_.plane_normal, float), np.array(tr_.endpos, float)
    else:
        _q1_orgs = np.zeros((len(roots), 3), np.float64)
        _q1_empty_leaf = np.zeros(1, np.int64)

        def _trace_clear_box(x1_, y1_, z1_, x2_, y2_, z2_):
            return bool(_trace_clear1(
                roots, B.cplane, B.cchild, B.pn, B.pd,
                float(x1_), float(y1_), float(z1_), float(x2_), float(y2_), float(z2_),
            ))

        def _trace_hit_normal(x1_, y1_, z1_, x2_, y2_, z2_):
            allsolid, _startsolid, frac, ex, ey, ez, hnx, hny, hnz, _dist, pidx, _sflags, _cont = (
                trace.q1_box_trace_multi(
                    roots, _q1_orgs, B.cplane, B.cchild, _q1_empty_leaf, False, B.pn, B.pd,
                    float(x1_), float(y1_), float(z1_), float(x2_), float(y2_), float(z2_),
                    np.int32(trace.CONTENTS_SOLID),
                )
            )
            if allsolid or frac >= 1.0 or pidx < 0:
                return None, None
            return np.array([hnx, hny, hnz], float), np.array([ex, ey, ez], float)

    def flooded_v_bottom(x_, y_, f_, nx_, ny_, nz_):
        """True if a steep cell beside the crease of a narrow flooded V is waist-deep at the crease.

        On a steep (~76-deg) bank the 16u cell center can sit 32u above the crease 8u away, so
        the center sample alone reads a 56u-deep, 64u-wide V channel as too shallow to swim.
        Bisect the downhill contact and require an opposing rising steep bank (not a flat pool
        floor) so open flat-bottomed pools with low water still trap accurately.
        """
        nh_ = math.hypot(nx_, ny_)
        if nh_ < 1e-6 or nz_ < 1e-6 or not is_water(LC(x_, y_, f_ + 4.0)):
            return False
        ux_, uy_ = nx_ / nh_, ny_ / nh_
        slope_ = nh_ / nz_
        for d_ in range(2, 15, 2):
            px_, py_, pz_ = x_ + ux_ * d_, y_ + uy_ * d_, f_ - d_ * slope_
            if S1(px_, py_, pz_ + hull_z + 1.0):
                lo_, hi_ = float(d_ - 2), float(d_)
                for _ in range(4):
                    mid_ = 0.5 * (lo_ + hi_)
                    if S1(x_ + ux_ * mid_, y_ + uy_ * mid_, f_ - mid_ * slope_ + hull_z + 1.0):
                        hi_ = mid_
                    else:
                        lo_ = mid_
                cx_, cy_, cz_ = x_ + ux_ * lo_, y_ + uy_ * lo_, f_ - lo_ * slope_
                if not is_water(LC(cx_, cy_, cz_ + 24.0)) or is_hazard(LC(cx_, cy_, cz_ + 4.0)):
                    return False
                # An opposing steep bank or wall climbs faster than 45 deg within 20u, even across a
                # flat strip too narrow (< 16u in hull space) to hold a cell center of its own; a
                # flat or walkable (<= 45 deg) pool floor stays below cz_ + t_ + 1.25.
                return any(S1(cx_ + ux_ * t_, cy_ + uy_ * t_, cz_ + hull_z + t_ + 1.25)
                           for t_ in (4.0, 8.0, 12.0, 16.0, 20.0))
        return False

    cols = defaultdict(list)
    steep_swim_keys = set()
    steep_cols = defaultdict(list)
    haz_cols = defaultdict(list)
    haz_raw = []
    all_fl = defaultdict(list)
    feet_probe = hull_z - 4.0
    for i, j, oz, snx, sny, snz in raw:
        x, y = x0 + i * C + 8 + xy_ofs, y0 + j * C + 8 + xy_ofs
        fz = oz - hull_z
        all_fl[(i, j)].append(fz)
        c = LC(x, y, oz - feet_probe)             # contents at the feet
        if is_hazard(c):                          # slime, lava: not floor, but a real solid slab underneath blocks drops
            haz_raw.append((i, j, x, y, fz))
            continue
        # Unstandable steep slope (normal.z < 0.7): slide/low-jump only, never a dry floor node.
        # Keep waist-deep submerged slopes (waterlevel >= 2, >= 24u water above feet) as navigable
        # swim-only nodes so players can swim freely along submerged banks and V-bottom canals
        # without gaining dry standing-jump reach off an unstandable slope.
        if snz < trace.FLOOR_NORMAL_Z:
            if not is_water(LC(x, y, fz + 24.0)) and not flooded_v_bottom(x, y, fz, snx, sny, snz):
                steep_cols[(i, j)].append((fz, float(snx), float(sny), float(snz)))
                continue
            steep_swim_keys.add((i, j, fz))
        cols[(i, j)].append(fz)
    for k_st in steep_cols:
        steep_cols[k_st].sort(key=lambda item: item[0])
    for i, j, x, y, hf in haz_raw:
        # True slab under the pool (not an overhanging shaft lip): require hull-0/MASK_SOLID
        # solid directly under the cell center somewhere between hf and the next scanned floor
        # down in the same column, so deep pools with a solid bottom slab still block drops
        # while slab-free hanging lava shafts (e.g. ctf5 Quad room) remain droppable.
        below = [g for g in all_fl[(i, j)] if g < hf - 0.5]
        if not below:
            continue
        zlo = max(below)
        z = hf - 0.5
        while z > zlo + 1.0:
            if S0(x, y, z):
                haz_cols[(i, j)].append(hf)
                break
            z -= 1.0
    nodes = []
    nid = {}
    colof = {}
    steep_swim_nodes = set()
    for (i, j), fl in cols.items():
        sfl = sorted(fl)
        colof[(i, j)] = sfl
        for k, f in enumerate(sfl):
            nid[(i, j, k)] = len(nodes)
            if (i, j, f) in steep_swim_keys:
                steep_swim_nodes.add(len(nodes))
            nodes.append((i, j, f))
    N = len(nodes)
    F = np.array([n[2] for n in nodes], np.float64)

    def cxy(i, j):
        return x0 + i * C + 8, y0 + j * C + 8

    def cxy_col(i, j):
        return x0 + i * C + 8 + xy_ofs, y0 + j * C + 8 + xy_ofs

    def floor_at(i, j, zmax):
        """highest floor in column (i,j) at or below zmax (feet height)"""
        fl = colof.get((i, j))
        if not fl:
            return None
        best = None
        for k, f in enumerate(fl):
            if f <= zmax + 0.5:
                best = k
        return None if best is None else nid[(i, j, best)]

    def hazard_between(i, j, zlo, zhi):
        """True if an excluded hazard floor (slime/lava solid slab) in column (i,j) lies in (zlo, zhi]."""
        hfl = haz_cols.get((i, j))
        if not hfl:
            return False
        for hf in hfl:
            if zlo < hf <= zhi:
                return True
        return False

    def steep_at(i, j, zmax):
        """Highest unstandable steep slope `(fz, nx, ny, nz)` in column (i, j) at or below `zmax + 0.5`."""
        sfl = steep_cols.get((i, j))
        if not sfl:
            return None
        best = None
        for item in sfl:
            if item[0] <= zmax + 0.5:
                best = item
        return best

    def steep_between(i, j, zlo, zhi):
        """True if an excluded steep slope solid in column (i, j) lies in `(zlo, zhi]`."""
        sfl = steep_cols.get((i, j))
        if not sfl:
            return False
        for sf, _, _, _ in sfl:
            if zlo < sf <= zhi:
                return True
        return False

    def node_near(x, y, z):
        i, j = int((x - x0) // C), int((y - y0) // C)
        for di, dj in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)):
            n = floor_at(i + di, j + dj, z - hull_z + 12)
            if (n is not None and z - hull_z - F[n] < 96
                    and not steep_between(i + di, j + dj, F[n], z - hull_z + 12)):
                return n
        return None

    # --- edges
    adj = defaultdict(list)                # n -> [(m, cost, kind)]
    drops, jumps, graded = set(), set(), set()
    D8 = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
    custom_g = (not B.is_q2) and abs(g_eff - float(game.gravity)) > 1e-6
    jump_h = _sp_jump_height(g_eff) if custom_g else float(jump)
    max_gap_f = float(max_gap)
    race_gap_mode = exclusive_tele or max_gap_f > 128.0
    arena_drop_mode = not race_gap_mode and not gated_tele and not allow_spawn_drop and not custom_g
    max_drop_s = int(math.floor(ARENA_DROP_MAX_H / C))
    drop_speed_max = ARENA_DROP_SPEED_FRAC * float(walk_speed)
    q2_haz_mask = np.int32(trace.CONTENTS_SLIME | trace.CONTENTS_LAVA) if B.is_q2 else np.int32(0)
    lethal_hurt_boxes = []
    q2_hurt_boxes = []
    if arena_drop_mode:
        for _he in B.ents:
            if _he.get('classname') != 'trigger_hurt':
                continue
            _hmi = model_index(_he)
            if _hmi is None or _hmi < 0 or _hmi >= len(B.models):
                continue
            _hsf = trace._parse_spawnflags(_he)
            if _hsf & SPAWNFLAG_NOT_DEATHMATCH:
                continue
            _hdmg = _parse_trigger_hurt_dmg(_he.get('dmg'))
            if B.is_q2:
                # Q2 g_trigger.c: START_OFF (1) starts SOLID_NOT until triggered;
                # active volumes repeat every 0.1s (1.0s with SLOW = 16).
                if (_hsf & Q2_TRIGGER_HURT_START_OFF) or _hdmg <= 0.0:
                    continue
                _hM = B.models[_hmi]
                _hperiod = Q2_TRIGGER_HURT_SLOW_PERIOD if (_hsf & Q2_TRIGGER_HURT_SLOW) else Q2_TRIGGER_HURT_FRAMETIME
                q2_hurt_boxes.append((
                    (float(_hM['mn'][0]) - hull_half, float(_hM['mn'][1]) - hull_half, float(_hM['mn'][2]) - head),
                    (float(_hM['mx'][0]) + hull_half, float(_hM['mx'][1]) + hull_half, float(_hM['mx'][2])),
                    float(_hdmg),
                    float(_hperiod),
                ))
            elif _hdmg >= SP_TRIGGER_HURT_LETHAL_DMG:
                _hM = B.models[_hmi]
                lethal_hurt_boxes.append((
                    (float(_hM['mn'][0]) - hull_half, float(_hM['mn'][1]) - hull_half, float(_hM['mn'][2]) - head),
                    (float(_hM['mx'][0]) + hull_half, float(_hM['mx'][1]) + hull_half, float(_hM['mx'][2])),
                ))
    if race_gap_mode:
        # Hull-1 floor overhangs each 16u-aligned pit edge by 8u (16u total), so a pit of clear
        # width W has center-to-center distance h_dist = W - C, i.e. (s + 1) * C == W.
        max_s = max(0, int(math.floor(max_gap_f / C)) - 1)
    elif custom_g:
        sp_drop_lo = min(512.0, 64.0 * (GRAVITY / g_eff)) if g_eff < GRAVITY else 64.0
        sp_rise_hi = max(8.0, jump_h) if g_eff < GRAVITY else min(8.0, jump_h)
        sp_gap_max_any = _sp_max_gap(g_eff, base_gap=max_gap_f, dz=-sp_drop_lo)
        max_s = max(0, int(math.floor(sp_gap_max_any / C)))
    else:
        max_s = 8
    node_headroom = None
    hr_gap_cache = {}
    hr_cap = max(jump_h, float(JUMP)) + 8.0
    if custom_g and N > 0:
        node_headroom = np.empty(N, np.float64)
        for _n_hr, (_ih, _jh, _fh) in enumerate(nodes):
            _xh, _yh = cxy(_ih, _jh)
            node_headroom[_n_hr] = _climb_headroom1(
                roots, B.cplane, B.cchild, B.pn, B.pd, _xh, _yh, _fh + 24.5, hr_cap
            )
    # Pre-index trigger_teleport volumes and nodes for race mode so gap jumps check mid-air trigger
    # clearance and can take off slightly before a rim trigger without altering arena-mode behavior.
    race_tele_vols = []
    race_tele_nodes = set()
    if exclusive_tele:
        _dest_pre = {
            e.get('targetname'): origin(e)
            for e in B.ents
            if e.get('classname') in ('info_teleport_destination', 'info_notnull', 'info_null') and e.get('targetname')
        }
        for _e in B.ents:
            if _e.get('classname') != 'trigger_teleport' or model_index(_e) is None:
                continue
            _o = _dest_pre.get(_e.get('target'))
            if _o is None:
                continue
            _d = node_near(_o[0], _o[1], _o[2])
            if _d is None:
                continue
            _M = B.models[model_index(_e)]
            race_tele_vols.append((_M, _d))
            for _n, (_i, _j, _f) in enumerate(nodes):
                _x, _y = cxy(_i, _j)
                if (_M['mn'][0] - 16 < _x < _M['mx'][0] + 16
                        and _M['mn'][1] - 16 < _y < _M['mx'][1] + 16
                        and _M['mn'][2] - 56 < _f < _M['mx'][2]):
                    race_tele_nodes.add(_n)
    drop_ray_src = []
    drop_arc_ray = []
    drop_arc_dst = []
    drop_arc_s = []
    drop_arc_band = []
    drop_arc_nseg = []
    drop_arc_meta = []
    for n, (i, j, f) in enumerate(nodes):
        x, y = cxy_col(i, j)
        for di, dj in D8:
            fl = colof.get((i + di, j + dj))
            if not fl:
                continue
            nx_, ny_ = cxy_col(i + di, j + dj)
            h = C * math.hypot(di, dj)
            # walk / step up (stepped position must be clear)
            for k, g in enumerate(fl):
                dz = g - f
                if -step <= dz <= step:
                    if di and dj and (S1(nx_, y, max(f, g) + hull_z + 1) or S1(x, ny_, max(f, g) + hull_z + 1)):
                        continue
                    # v3.1: the whole move happens at the higher of the two heights (step up in place,
                    # or walk on at our height before dropping): a step down into a low tunnel is
                    # blocked while the body still rests on the step above (ctf concept C's trench)
                    if S1(x, y, max(f, g) + hull_z + 1) or S1(nx_, ny_, max(f, g) + hull_z + 1):
                        continue
                    m = nid[(i + di, j + dj, k)]
                    adj[n].append((m, h, 'walk'))
                    if 2 <= abs(dz):
                        graded.add(n)
                elif step < dz <= jump_h and n not in steep_swim_nodes:
                    if not custom_g:
                        can_jump_up = (not S1(x, y, f + hull_z + dz + 4) and not S1(nx_, ny_, g + hull_z))
                    else:
                        zh_j = (g + hull_z + 0.5) if not S1(nx_, ny_, g + hull_z + 0.5) else (g + hull_z)
                        can_jump_up = (
                            node_headroom[n] >= (zh_j - (f + hull_z + 0.5))
                            and not S1(nx_, ny_, g + hull_z)
                            and _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, x, y, zh_j, nx_, ny_, zh_j)
                        )
                    if can_jump_up:
                        m = nid[(i + di, j + dj, k)]
                        adj[n].append((m, h + 32, 'jump'))
                        jumps.add(n)
            # drop: walk off the edge at our height, fall to the first floor below
            # (cannot pass through a solid slab underneath an excluded slime/lava floor or steep solid)
            if not S1(nx_, ny_, f + hull_z + 1):
                m = floor_at(i + di, j + dj, f)
                if (m is not None and F[m] < f - step
                        and not hazard_between(i + di, j + dj, F[m], f + 1.5)
                        and not steep_between(i + di, j + dj, F[m], f + 1.5)):
                    adj[n].append((m, h, 'drop'))
                    if F[m] < f - 40:
                        drops.add(n)
        if steep_cols:
            # 1) One-way downhill slide onto adjacent unstandable steep slope (normal.z < 0.7):
            #    follows the outward horizontal slope normal downhill until landing on a real
            #    standable floor node (works across arena, SP, race, and low-ceiling chutes).
            def _slide_hits_hurt(p0_, p1_):
                for hmn_, hmx_ in lethal_hurt_boxes:
                    if _seg_aabb_intersects(p0_, p1_, hmn_, hmx_):
                        return True
                for hmn_, hmx_, hdmg_, _hper in q2_hurt_boxes:
                    if hdmg_ >= SP_TRIGGER_HURT_LETHAL_DMG and _seg_aabb_intersects(p0_, p1_, hmn_, hmx_):
                        return True
                return False

            slide_dests = set()
            for di, dj in D8:
                si, sj = i + di, j + dj
                st0 = steep_at(si, sj, f + 0.5)
                if st0 is None:
                    continue
                sf0, snx0, sny0, _ = st0
                # If a standable floor already sits between sf0 and f, regular walk/drop handles it.
                m_above = floor_at(si, sj, f + 0.5)
                if m_above is not None and F[m_above] > sf0 + 0.5:
                    continue
                if hazard_between(si, sj, sf0, f + 1.5):
                    continue
                nx_, ny_ = cxy_col(si, sj)
                z_en = max(f, sf0) + hull_z + 1.0
                enter_ok = (
                    not S1(x, y, z_en)
                    and not S1(nx_, ny_, z_en)
                    and (not (di and dj) or (not S1(nx_, y, z_en) and not S1(x, ny_, z_en)))
                )
                if not enter_ok:
                    enter_ok = _trace_clear_box(x, y, f + hull_z + 1.0, nx_, ny_, sf0 + hull_z + 1.0)
                if not enter_ok:
                    continue
                if arena_drop_mode and (lethal_hurt_boxes or q2_hurt_boxes):
                    if _slide_hits_hurt((x, y, f), (nx_, ny_, sf0)):
                        continue
                ci, cj, cz, cnx, cny = si, sj, sf0, snx0, sny0
                cx_s, cy_s = nx_, ny_
                slide_dist = C * math.hypot(di, dj)
                visited_st = {(ci, cj, int(round(cz)))}
                for _step_st in range(64):
                    if exclusive_tele and race_tele_vols:
                        hit_dsts = {
                            dst_ for M_, dst_ in race_tele_vols
                            if (M_['mn'][0] - 16 < cx_s < M_['mx'][0] + 16
                                and M_['mn'][1] - 16 < cy_s < M_['mx'][1] + 16
                                and M_['mn'][2] - 56 < cz < M_['mx'][2])
                        }
                        if hit_dsts:
                            if len(hit_dsts) == 1:
                                td_ = next(iter(hit_dsts))
                                if td_ != n and td_ not in slide_dests:
                                    adj[n].append((td_, 0, 'tele'))
                                    slide_dests.add(td_)
                            break
                    hmag = math.hypot(cnx, cny)
                    if hmag < 1e-6:
                        break
                    ux, uy = cnx / hmag, cny / hmag
                    sdi = 1 if ux > 0.3827 else (-1 if ux < -0.3827 else 0)
                    sdj = 1 if uy > 0.3827 else (-1 if uy < -0.3827 else 0)
                    if sdi == 0 and sdj == 0:
                        break
                    cand_dirs = [(sdi, sdj)]
                    if sdi and sdj:
                        if abs(ux) >= abs(uy):
                            cand_dirs.extend(((sdi, 0), (0, sdj)))
                        else:
                            cand_dirs.extend(((0, sdj), (sdi, 0)))
                    advanced = False
                    for d_i, d_j in cand_dirs:
                        ni, nj = ci + d_i, cj + d_j
                        nx2, ny2 = cxy_col(ni, nj)
                        m_land = floor_at(ni, nj, cz)
                        st_nxt = steep_at(ni, nj, cz)
                        step_d = C * math.hypot(d_i, d_j)
                        if m_land is not None and (st_nxt is None or F[m_land] >= st_nxt[0] - 0.5):
                            lf_ = F[m_land]
                            if hazard_between(ni, nj, lf_, cz + 1.5) or steep_between(ni, nj, lf_, cz + 1.5):
                                continue
                            z_hi_s = cz + hull_z + 1.0
                            z_lo_s = lf_ + hull_z + 0.5
                            clear_land = (
                                _trace_clear_box(cx_s, cy_s, z_hi_s, nx2, ny2, z_hi_s)
                                and (lf_ >= cz - 0.5 or _trace_clear_box(nx2, ny2, z_hi_s, nx2, ny2, z_lo_s))
                            )
                            if not clear_land and cz - lf_ <= 48.0:
                                clear_land = _trace_clear_box(cx_s, cy_s, z_hi_s, nx2, ny2, lf_ + hull_z + 1.0)
                            if not clear_land:
                                continue
                            if arena_drop_mode and (lethal_hurt_boxes or q2_hurt_boxes):
                                if (_slide_hits_hurt((cx_s, cy_s, cz), (nx2, ny2, cz))
                                        or _slide_hits_hurt((nx2, ny2, cz), (nx2, ny2, lf_))):
                                    break
                            if m_land != n and m_land not in slide_dests:
                                adj[n].append((m_land, slide_dist + step_d, 'drop'))
                                slide_dests.add(m_land)
                                if lf_ < f - 40:
                                    drops.add(n)
                            advanced = False
                            break
                        if st_nxt is not None and st_nxt[0] < cz - 0.5:
                            sf_n, snx_n, sny_n, _ = st_nxt
                            if hazard_between(ni, nj, sf_n, cz + 1.5):
                                continue
                            st_key = (ni, nj, int(round(sf_n)))
                            if st_key in visited_st:
                                continue
                            if not _trace_clear_box(cx_s, cy_s, cz + hull_z + 1.0, nx2, ny2, sf_n + hull_z + 1.0):
                                continue
                            if arena_drop_mode and (lethal_hurt_boxes or q2_hurt_boxes):
                                if _slide_hits_hurt((cx_s, cy_s, cz), (nx2, ny2, sf_n)):
                                    break
                            visited_st.add(st_key)
                            ci, cj, cz, cnx, cny = ni, nj, sf_n, snx_n, sny_n
                            cx_s, cy_s = nx2, ny2
                            slide_dist += step_d
                            advanced = True
                            break
                    if not advanced:
                        break
            # 2) Single-jump / step-up onto a low steep-sloped ledge (total rise <= jump_h):
            #    bridges steep cells from a standable floor directly onto a standable top cap,
            #    without ever chaining jumps from unstandable slope surfaces.
            if not (exclusive_tele and n in race_tele_nodes) and n not in steep_swim_nodes:
                for di, dj in D8:
                    fl1 = colof.get((i + di, j + dj))
                    if fl1 and any(f < g1 <= f + jump_h for g1 in fl1):
                        continue
                    st1 = steep_cols.get((i + di, j + dj))
                    if not st1 or not any(f - step <= sf1 <= f + jump_h + 1.0 for sf1, _, _, _ in st1):
                        continue
                    step_h_st = C * math.hypot(di, dj)
                    # A slope steeper than 45.6 deg (normal.z < 0.7) rising <= jump_h spans
                    # strictly < jump_h horizontally; grid discretization along (di, dj) adds
                    # < 2 * step_h_st (up to one partial cell at the foot and one at the crest).
                    max_low_h_dir = (
                        min(max_gap_f, jump_h + 2.0 * step_h_st)
                        if custom_g
                        else (jump_h + 2.0 * step_h_st)
                    )
                    max_s_st = int(math.floor((max_low_h_dir + 1e-6) / step_h_st))
                    if max_s_st < 2:
                        continue
                    max_mid_sf = max(sf1 for sf1, _, _, _ in st1 if f - step <= sf1 <= f + jump_h + 1.0)
                    for s_st in range(2, max_s_st + 1):
                        if s_st > 2:
                            pi_s, pj_s = i + di * (s_st - 1), j + dj * (s_st - 1)
                            fl_p = colof.get((pi_s, pj_s))
                            if fl_p and any(f < gp <= f + jump_h for gp in fl_p):
                                break
                            st_p = steep_cols.get((pi_s, pj_s))
                            if not st_p:
                                break
                            valid_p = [sfp for sfp, _, _, _ in st_p if f - step <= sfp <= f + jump_h + 1.0]
                            if not valid_p:
                                break
                            max_mid_sf = max(max_mid_sf, max(valid_p))
                        ti_s, tj_s = i + di * s_st, j + dj * s_st
                        tfl_s = colof.get((ti_s, tj_s))
                        if not tfl_s:
                            continue
                        lx_s, ly_s = cxy_col(ti_s, tj_s)
                        hit_top = False
                        for k_s, g_s in enumerate(tfl_s):
                            dz_s = g_s - f
                            if not (0.0 < dz_s <= jump_h):
                                continue
                            hit_top = True
                            if max_mid_sf > g_s + 1.0:
                                continue
                            if hazard_between(ti_s, tj_s, g_s, g_s + 1.5) or steep_between(ti_s, tj_s, g_s, g_s + 1.5):
                                continue
                            h_st = step_h_st * s_st
                            if dz_s <= step and s_st == 2:
                                zh_s = g_s + hull_z + 1.0
                                if (not S1(x, y, zh_s) and not S1(lx_s, ly_s, zh_s)
                                        and _trace_clear_box(x, y, zh_s, lx_s, ly_s, zh_s)):
                                    m_s = nid[(ti_s, tj_s, k_s)]
                                    adj[n].append((m_s, h_st, 'walk'))
                                    if 2 <= abs(dz_s):
                                        graded.add(n)
                            else:
                                zh_s = (
                                    (g_s + hull_z + 1.0) if not S1(lx_s, ly_s, g_s + hull_z + 1.0)
                                    else ((g_s + hull_z + 0.5) if not S1(lx_s, ly_s, g_s + hull_z + 0.5)
                                          else (g_s + hull_z))
                                )
                                if not custom_g:
                                    can_jump_st = (
                                        not S1(x, y, f + hull_z + dz_s + 4.0)
                                        and not S1(x, y, zh_s)
                                        and not S1(lx_s, ly_s, g_s + hull_z)
                                        and _trace_clear_box(x, y, zh_s, lx_s, ly_s, zh_s)
                                    )
                                else:
                                    h_reach_st = _sp_max_gap(
                                        g_eff, base_gap=max_gap_f, dz=dz_s, h_ceil=float(node_headroom[n])
                                    )
                                    can_jump_st = (
                                        h_st <= h_reach_st + 1e-6
                                        and node_headroom[n] >= (zh_s - (f + hull_z + 0.5))
                                        and not S1(x, y, zh_s)
                                        and not S1(lx_s, ly_s, g_s + hull_z)
                                        and _trace_clear_box(x, y, zh_s, lx_s, ly_s, zh_s)
                                    )
                                if can_jump_st:
                                    m_s = nid[(ti_s, tj_s, k_s)]
                                    adj[n].append((m_s, h_st + 32.0, 'jump'))
                                    jumps.add(n)
                        if hit_top:
                            break
        # running gap jumps (2..8 cells <= 128u in arena mode; up to max_gap clear pit width in race mode;
        # gravity-scaled with ceiling-clipped parabolic arc clearance in custom-gravity SP mode)
        if exclusive_tele and n in race_tele_nodes:
            continue
        if custom_g and not race_gap_mode:
            if max_s >= 2 and node_headroom[n] >= 0.0:
                h_ceil_takeoff = float(node_headroom[n])
                z_key_n = int(round(f / 8.0))
                for di, dj in D8:
                    step_h = C * math.hypot(di, dj)
                    # Interior flat-floor fast path: walk covers plain adjacent floor at t=1
                    mm1 = floor_at(i + di, j + dj, f + STEP)
                    if mm1 is not None and F[mm1] > f - 24.0:
                        continue
                    h_ceil_min = h_ceil_takeoff
                    # Only the first column past takeoff (within the player hull's own reach at
                    # takeoff) can clip the initial upward jump; downstream low ceilings are
                    # checked by the parabolic arc trace rather than lowering the jump height.
                    pi1, pj1 = i + di, j + dj
                    ck_1 = (pi1, pj1, z_key_n)
                    hr_1 = hr_gap_cache.get(ck_1)
                    if hr_1 is None:
                        px_1, py_1 = cxy(pi1, pj1)
                        if not S1(px_1, py_1, f + 24.5):
                            hr_1 = float(_climb_headroom1(
                                roots, B.cplane, B.cchild, B.pn, B.pd,
                                px_1, py_1, f + 24.5, hr_cap,
                            ))
                        else:
                            hr_1 = -1.0
                        hr_gap_cache[ck_1] = hr_1
                    if hr_1 >= 0.0 and hr_1 < h_ceil_min:
                        h_ceil_min = hr_1
                    max_h_dir = _sp_max_gap(g_eff, base_gap=max_gap_f, dz=-sp_drop_lo, h_ceil=h_ceil_min)
                    seen_land_bands = set()
                    for s in range(2, max_s + 1):
                        h_dist = step_h * s
                        if h_dist > max_h_dir + 1e-6:
                            break
                        if s > 2:
                            pi, pj = i + di * (s - 1), j + dj * (s - 1)
                            mm_p = floor_at(pi, pj, f + STEP)
                            if mm_p is not None and F[mm_p] > f - 24.0:
                                break
                        ti, tj = i + di * s, j + dj * s
                        tfl = colof.get((ti, tj))
                        if not tfl:
                            continue
                        lx, ly = cxy(ti, tj)
                        landed_level = False
                        for k_t, lf in enumerate(tfl):
                            if lf < f - sp_drop_lo or lf > f + sp_rise_hi:
                                continue
                            lband = int(round(lf / 16.0))
                            if lband in seen_land_bands:
                                continue
                            h_reach = _sp_max_gap(g_eff, base_gap=max_gap_f, dz=(lf - f), h_ceil=h_ceil_min)
                            if h_dist > h_reach + 1e-6:
                                continue
                            nseg = max(4, min(10, s))
                            if _sp_gap_arc_clear(
                                roots, B.cplane, B.cchild, B.pn, B.pd,
                                x, y, f, lx, ly, lf, g_eff, h_ceil_min, nseg,
                            ):
                                m = nid[(ti, tj, k_t)]
                                adj[n].append((m, h_dist + 16, 'gap'))
                                seen_land_bands.add(lband)
                                if lf > f - 24.0:
                                    landed_level = True
                        if landed_level:
                            break
            continue
        for di, dj in D8:
            step_h = C * math.hypot(di, dj)
            pre_tele_runway = 0
            if exclusive_tele and race_tele_nodes:
                for k_pre in range(1, 4):
                    mm_pre = floor_at(i + di * k_pre, j + dj * k_pre, f + 32)
                    if mm_pre is not None and mm_pre in race_tele_nodes and F[mm_pre] > f - 24:
                        pre_tele_runway = k_pre
                        break
            for s in range(2, max_s + 1):
                h_dist = step_h * s
                if race_gap_mode:
                    if (s + 1) * step_h > max_gap_f + 1e-6:
                        break
                elif h_dist > max_gap_f:
                    break
                ti, tj = i + di * s, j + dj * s
                is_momentum = h_dist > 128.0
                rise_hi = 32 if is_momentum else 8
                drop_lo = 256 if is_momentum else 64
                m = floor_at(ti, tj, f + rise_hi)
                if (m is None or F[m] < f - drop_lo
                        or hazard_between(ti, tj, F[m], f + rise_hi + 0.5)
                        or steep_between(ti, tj, F[m], f + rise_hi + 0.5)):
                    continue
                lx, ly = cxy(ti, tj)
                lf = F[m]
                land_dests = (
                    {
                        dst_ for M_, dst_ in race_tele_vols
                        if (M_['mn'][0] - 16 < lx < M_['mx'][0] + 16
                            and M_['mn'][1] - 16 < ly < M_['mx'][1] + 16
                            and M_['mn'][2] - 56 < lf < M_['mx'][2])
                    }
                    if exclusive_tele and race_tele_vols else ()
                )
                arc_end = lf
                land_tie = False
                if lf < f and exclusive_tele and race_tele_vols:
                    # On a descending jump, the redirect pass below sends the player to the
                    # highest trigger over the landing column; match its effective destination
                    # and target height so earlier triggers cannot be skipped by matching a
                    # lower floor trigger beneath an overhanging portal.
                    upper_g = next((g for g in colof.get((ti, tj), ()) if g > lf + 0.5), None)
                    z_lim = min(f + 56.0, upper_g) if upper_g is not None else f + 56.0
                    over = [
                        ((M_['mx'][2] > f, min(M_['mx'][2], f)), dst_)
                        for M_, dst_ in race_tele_vols
                        if (M_['mn'][0] - 16 < lx < M_['mx'][0] + 16
                            and M_['mn'][1] - 16 < ly < M_['mx'][1] + 16
                            and M_['mn'][2] < z_lim and M_['mx'][2] > lf)
                    ]
                    if over:
                        top = max(k_ for k_, _ in over)
                        land_dests = {dst_ for k_, dst_ in over if k_ == top}
                        if len(land_dests) != 1:
                            land_tie = True
                        arc_end = top[1]
                # A dry V-ditch up to ~64u wide (<= 48u between cell centers) can be run straight
                # over onto a level or lower deck, so it needs standing headroom only, not jump
                # headroom. Scope steep_cols to the current floor level so steep slopes in other
                # stories or below a flat pit/hazard floor don't relax jump headroom.
                run_over = False
                if steep_cols and not race_gap_mode and h_dist <= 48.0 and f - step <= lf <= f + 1.0:
                    run_over = not S1(lx, ly, max(f, lf) + hull_z + 1.0)
                    if run_over:
                        for t_ro in range(1, s):
                            mi_ro, mj_ro = i + di * t_ro, j + dj * t_ro
                            st_ro = steep_at(mi_ro, mj_ro, f + 1.0)
                            if st_ro is None or hazard_between(mi_ro, mj_ro, st_ro[0], f + 1.5):
                                run_over = False
                                break
                            mm_ro = floor_at(mi_ro, mj_ro, f + 1.0)
                            if mm_ro is not None and F[mm_ro] > st_ro[0] + 0.5:
                                run_over = False
                                break
                gap_head = 1.0 if run_over else 24.0
                entered = False
                ok = True
                hit_block = False
                seen_hazard = False
                post_plain = 0
                for t in range(1, s):
                    mi, mj = i + di * t, j + dj * t
                    px, py = cxy_col(mi, mj)
                    if S1(px, py, f + hull_z + gap_head):
                        ok = False
                        hit_block = True
                        break
                    mm = floor_at(mi, mj, f + rise_hi)
                    is_plain = (mm is not None and F[mm] > f - 24
                                and not (exclusive_tele and mm in race_tele_nodes))
                    if not is_plain:
                        if post_plain > 0:
                            ok = False
                            hit_block = True
                            break
                        seen_hazard = True
                    elif not seen_hazard:
                        if t >= pre_tele_runway:
                            ok = False         # not a gap: plain floor, walk covers it
                            hit_block = True
                            break
                    else:
                        post_plain += 1
                        if post_plain > 2:
                            ok = False
                            break
                    if exclusive_tele and race_tele_vols and not entered:
                        zf = _jump_arc_z(f, arc_end, t / s)
                        hit_land = False
                        for M_, _dst in race_tele_vols:
                            if not (M_['mn'][0] - 16 < px < M_['mx'][0] + 16
                                    and M_['mn'][1] - 16 < py < M_['mx'][1] + 16):
                                continue
                            if not ((M_['mn'][2] < zf + 56.0 and M_['mx'][2] > zf)
                                    or (M_['mn'][2] < f + 56.0 and M_['mx'][2] > f and S1(px, py, zf + 24.0))):
                                continue
                            if _dst in land_dests:
                                hit_land = True
                            else:
                                ok = False
                                break
                        if not ok:
                            break
                        if hit_land:
                            # First trigger touched wins: accept only when every trigger at
                            # the landing spot shares one destination (no competing reset).
                            if len(land_dests) != 1:
                                ok = False
                                break
                            entered = True
                if land_tie or (race_gap_mode and not seen_hazard):
                    ok = False
                if ok:
                    adj[n].append((m, h_dist + 16, 'momentum_gap' if is_momentum else 'gap'))
                if race_gap_mode:
                    # Keep scanning across pit floors (<= f - 24) to reach the far ledge;
                    # when a raised reset trigger rims the far ledge, allow up to 2 extra cells
                    # of landing runway so the jump arc can clear the trigger lip.
                    if hit_block:
                        break
                    if F[m] > f - 24 and m not in race_tele_nodes and (ok or not race_tele_vols or post_plain >= 2):
                        break
                else:
                    break
        if arena_drop_mode:
            # Collect candidate deep horizontal drop-offs (s >= 2, ARENA_DROP_MIN < f - lf <= ARENA_DROP_MAX)
            # for one batched @njit swept-parabola verification pass right after the node loop.
            for di, dj in D8:
                mm1 = floor_at(i + di, j + dj, f + 8.0)
                if mm1 is not None and F[mm1] > f - 24.0:
                    continue
                step_h = C * math.hypot(di, dj)
                ray_id = -1
                for s in range(2, max_drop_s + 1):
                    h_dist = step_h * s
                    if h_dist > ARENA_DROP_MAX_H + 1e-6:
                        break
                    if s > 2:
                        mm_p = floor_at(i + di * (s - 1), j + dj * (s - 1), f + 8.0)
                        if mm_p is not None and F[mm_p] > f - 24.0:
                            break
                    ti, tj = i + di * s, j + dj * s
                    tfl = colof.get((ti, tj))
                    if not tfl:
                        continue
                    h_flight = h_dist - step_h
                    lx = ly = 0.0
                    have_lxy = False
                    for k_t in range(len(tfl) - 1, -1, -1):
                        lf = tfl[k_t]
                        drop = f - lf
                        if drop <= ARENA_DROP_MIN:
                            continue
                        if drop > ARENA_DROP_MAX:
                            break
                        t_fall = math.sqrt(2.0 * drop / g_eff)
                        if h_flight > drop_speed_max * t_fall + 1e-6:
                            continue
                        if ray_id < 0:
                            ray_id = len(drop_ray_src)
                            x_off, y_off = cxy_col(i + di, j + dj)
                            drop_ray_src.append((x, y, f, x_off, y_off))
                        if not have_lxy:
                            lx, ly = cxy_col(ti, tj)
                            have_lxy = True
                        nseg = max(6, min(10, max(s, int(math.ceil(drop / 64.0)))))
                        drop_arc_ray.append(ray_id)
                        drop_arc_dst.append((lx, ly, lf))
                        drop_arc_s.append(s)
                        drop_arc_band.append(int(round(lf / 16.0)))
                        drop_arc_nseg.append(nseg)
                        # Physical fall-time cost: max(h_dist, walk_speed * t_fall).
                        # Note: the legacy 1-cell 'drop' edge in the neighbor loop still charges
                        # step-length `h` without fall time so calibrated route/disengage/duel
                        # baselines stay stable; unifying 1-cell drop costs is left for a follow-up.
                        drop_arc_meta.append((n, nid[(ti, tj, k_t)], max(h_dist, walk_speed * t_fall)))
    if drop_arc_meta:
        _ray_src_arr = np.array(drop_ray_src, np.float64)
        _arc_ray_arr = np.array(drop_arc_ray, np.int32)
        _arc_dst_arr = np.array(drop_arc_dst, np.float64)
        _arc_s_arr = np.array(drop_arc_s, np.int32)
        _arc_band_arr = np.array(drop_arc_band, np.int32)
        _arc_nseg_arr = np.array(drop_arc_nseg, np.int32)
        if B.is_q2:
            if q2_hurt_boxes:
                _hurt_mn_arr = np.array([b0 for b0, _, _, _ in q2_hurt_boxes], np.float64)
                _hurt_mx_arr = np.array([b1 for _, b1, _, _ in q2_hurt_boxes], np.float64)
                _hurt_dmg_arr = np.array([d_ for _, _, d_, _ in q2_hurt_boxes], np.float64)
                _hurt_per_arr = np.array([p_ for _, _, _, p_ in q2_hurt_boxes], np.float64)
            else:
                _hurt_mn_arr = np.empty((0, 3), np.float64)
                _hurt_mx_arr = np.empty((0, 3), np.float64)
                _hurt_dmg_arr = np.empty(0, np.float64)
                _hurt_per_arr = np.empty(0, np.float64)
            _drop_ok = _q2_check_drop_arcs(
                roots, tr.model_origins, col.node_planes, col.node_children,
                col.leaf_contents, col.leaf_firstbrush, col.leaf_numbrushes, col.leafbrushes,
                col.brush_firstside, col.brush_numsides, col.brush_contents,
                col.brushside_planes, col.brushside_texinfo, col.texinfo_flags,
                col.plane_normals, col.plane_dists, col.plane_types,
                _ray_src_arr, _arc_ray_arr, _arc_dst_arr, _arc_s_arr, _arc_band_arr, _arc_nseg_arr,
                _hurt_mn_arr, _hurt_mx_arr, _hurt_dmg_arr, _hurt_per_arr,
                float(SP_TRIGGER_HURT_LETHAL_DMG), float(walk_speed), float(g_eff),
                hull_z, feet_probe,
                bminx, bminy, bminz, bmaxx, bmaxy, bmaxz,
                q2_mask_player, q2_haz_mask,
            )
        else:
            if lethal_hurt_boxes:
                _hurt_mn_arr = np.array([b0 for b0, _ in lethal_hurt_boxes], np.float64)
                _hurt_mx_arr = np.array([b1 for _, b1 in lethal_hurt_boxes], np.float64)
            else:
                _hurt_mn_arr = np.empty((0, 3), np.float64)
                _hurt_mx_arr = np.empty((0, 3), np.float64)
            _drop_ok = _q1_check_drop_arcs(
                roots, B.cplane, B.cchild, B.pn, B.pd,
                root0, B.nplane, B.nchild, B.lcont,
                _ray_src_arr, _arc_ray_arr, _arc_dst_arr, _arc_s_arr, _arc_band_arr, _arc_nseg_arr,
                _hurt_mn_arr, _hurt_mx_arr, hull_z, feet_probe,
            )
        for _a_idx in np.nonzero(_drop_ok)[0]:
            _dn, _dm, _dcost = drop_arc_meta[int(_a_idx)]
            adj[_dn].append((_dm, _dcost, 'drop'))
            drops.add(_dn)
    # teleporters
    tele = 0
    tele_nodes = set()
    tele_vols = []
    gated_teles = []
    dest_classes = game.teleporter_dests + (game.ctf_teleporter_dests if B.is_q2 else ())
    trig_classes = game.teleporter_triggers + (game.ctf_teleporter_triggers if B.is_q2 else ())
    dest = {
        e.get('targetname'): (origin(e), e.get('classname', ''))
        for e in B.ents
        if e.get('classname') in dest_classes and e.get('targetname')
    }
    node_xyz_bg = (
        [(cxy(i_, j_)[0], cxy(i_, j_)[1], float(f_)) for i_, j_, f_ in nodes]
        if allow_spawn_drop else None
    )
    for e in B.ents:
        cl = e.get('classname', '')
        if cl not in trig_classes:
            continue
        dest_info = dest.get(e.get('target'))
        if dest_info is None:
            continue
        o, dest_cl = dest_info
        mi = model_index(e)
        if mi is not None:
            if mi < 0 or mi >= len(B.models):
                continue
            M = B.models[mi]
            t_mn = (float(M['mn'][0]), float(M['mn'][1]), float(M['mn'][2]))
            t_mx = (float(M['mx'][0]), float(M['mx'][1]), float(M['mx'][2]))
        elif B.is_q2 and cl == 'misc_teleporter':
            # Q2 misc_teleporter is a point entity that spawns its own touch trigger box
            # (q2pro g_misc.c:1690-1691: trigger_bbox = (-8,-8,8)..(8,8,24) around origin)
            spec = game.entities.get(cl)
            tb = spec.trigger_bbox if (spec and spec.trigger_bbox is not None) else games.BBox((-8.0, -8.0, 8.0), (8.0, 8.0, 24.0))
            to = origin(e)
            t_mn = (float(to[0] + tb.mins[0]), float(to[1] + tb.mins[1]), float(to[2] + tb.mins[2]))
            t_mx = (float(to[0] + tb.maxs[0]), float(to[1] + tb.maxs[1]), float(to[2] + tb.maxs[2]))
        else:
            continue
        tname = (e.get('targetname') or '').strip()
        if not (gated_tele and tname):
            tele += 1
        # QuakeC info_teleport_destination adds +27u to origin.z at spawn; apply in SP mode
        # (gated_tele) without disturbing saved arena/duel/CTF reference baselines.
        if allow_spawn_drop:
            z_eff_t = float(o[2]) + (27.0 if dest_cl == 'info_teleport_destination' else 0.0)
            d, _tinfo = _resolve_bsp_spawn_drop(
                o[0], o[1], z_eff_t,
                roots=roots, B=B, root0=root0, m0=m0, x0=x0, y0=y0,
                colof_=colof, nid_=nid, node_xyz_=node_xyz_bg, N_static=N,
                node_near_fn=node_near, init_only=False,
            )
        elif gated_tele and dest_cl == 'info_teleport_destination':
            d = node_near(o[0], o[1], o[2] + 27.0)
            if d is None:
                d = node_near(o[0], o[1], o[2])
        else:
            d = node_near(o[0], o[1], o[2])
            if d is None and B.is_q2:
                dspec = game.entities.get(dest_cl)
                dz_ofs = dspec.dest_z_offset if dspec is not None else 0.0
                if dz_ofs:
                    d = node_near(o[0], o[1], o[2] + dz_ofs)
        if d is None:
            continue
        if gated_tele and tname:
            src_g = [
                n for n, (i, j, f) in enumerate(nodes)
                if (t_mn[0] - hull_half <= cxy(i, j)[0] <= t_mx[0] + hull_half
                    and t_mn[1] - hull_half <= cxy(i, j)[1] <= t_mx[1] + hull_half
                    and t_mn[2] - head <= f <= t_mx[2])
            ]
            sf_t = int(float(e.get('spawnflags', 0) or 0))
            gated_teles.append((tname, sf_t, src_g, d))
            continue
        tele_vols.append(({'mn': t_mn, 'mx': t_mx}, d))
        for n, (i, j, f) in enumerate(nodes):
            x, y = cxy(i, j)
            if exclusive_tele:
                in_trig = (t_mn[0] - hull_half < x < t_mx[0] + hull_half
                           and t_mn[1] - hull_half < y < t_mx[1] + hull_half
                           and t_mn[2] - head < f < t_mx[2])
            else:
                in_trig = (t_mn[0] - hull_half <= x <= t_mx[0] + hull_half
                           and t_mn[1] - hull_half <= y <= t_mx[1] + hull_half
                           and t_mn[2] - head <= f <= t_mx[2])
            if in_trig:
                adj[n].append((d, 0, 'tele'))
                if exclusive_tele:
                    tele_nodes.add(n)
    if exclusive_tele and tele_vols:
        # First-trigger precedence on drops and descending gap jumps: an elevated
        # trigger_teleport above a lower floor (dry or trigger-covered) intercepts the fall first.
        for n, (i, j, f) in enumerate(nodes):
            if n in tele_nodes or not adj[n]:
                continue
            new_edges = None
            for idx_e, (m, cost, kind) in enumerate(adj[n]):
                if kind not in ('drop', 'gap', 'momentum_gap') or F[m] >= f:
                    if new_edges is not None:
                        new_edges.append((m, cost, kind))
                    continue
                mi, mj, mf = nodes[m]
                mx_, my_ = cxy(mi, mj)
                upper_g = next((g for g in colof.get((mi, mj), ()) if g > mf + 0.5), None)
                z_lim = min(f + 56.0, upper_g) if upper_g is not None else f + 56.0
                hits = [
                    ((M_['mx'][2] > f, min(M_['mx'][2], f)), d_)
                    for M_, d_ in tele_vols
                    if M_['mn'][0] - 16 < mx_ < M_['mx'][0] + 16
                    and M_['mn'][1] - 16 < my_ < M_['mx'][1] + 16
                    and M_['mn'][2] < z_lim and M_['mx'][2] > mf
                ]
                if hits:
                    first = max(k_ for k_, _ in hits)
                    caught_dests = {d_ for k_, d_ in hits if k_ == first}
                    if len(caught_dests) == 1:
                        if m in tele_nodes and {d_ for d_, _c, k_ in adj[m] if k_ == 'tele'} == caught_dests:
                            if new_edges is not None:
                                new_edges.append((m, cost, kind))
                            continue
                        if new_edges is None:
                            new_edges = list(adj[n][:idx_e])
                        new_edges.append((
                            next(iter(caught_dests)),
                            cost if kind == 'momentum_gap' else 0,
                            'momentum_gap' if kind == 'momentum_gap' else 'tele',
                        ))
                    else:
                        # Competing triggers with different destinations tied at first touch.
                        if new_edges is None:
                            new_edges = list(adj[n][:idx_e])
                elif new_edges is not None:
                    new_edges.append((m, cost, kind))
            if new_edges is not None:
                adj[n] = new_edges
    # push pads: simulate the launch. v3.1: trigger_push sets the velocity on EVERY frame the player
    # touches it, so a tall push volume keeps pushing to its top, and a second push volume on the way
    # (aerowalk's redirect at the top of its lift) takes over; start from standing on the pad.
    # For purely vertical lifts (vx == vy == 0 throughout, e.g. angle=-1 / angles="-90 0 0") with no
    # overhead redirect, also model step-off onto unobstructed bordering ledges at floor <= apex_feet.
    is_sp_mode = bool(gated_tele or allow_spawn_drop)
    pads = 0
    PUSH = []
    skipped_pad_specs = []
    for e in B.ents:
        if e.get('classname') != game.push_trigger or model_index(e) is None:
            continue
        M = B.models[model_index(e)]
        try:
            sp_key = float(e.get('speed') or 0)
        except (TypeError, ValueError):
            sp_key = 0.0
        if sp_key <= 0:
            sp_key = push_default_speed
        # Skip NOT_DEATHMATCH (2048) and PUSH_ONCE (1) in non-SP modes (matching check.py,
        # Q1 triggers.qc, and Q2 g_trigger.c: PUSH_ONCE removes itself on first touch).
        sf = trace._parse_spawnflags(e)
        if not is_sp_mode and (sf & (SPAWNFLAG_PUSH_ONCE | SPAWNFLAG_NOT_DEATHMATCH)):
            cx_s = (M['mn'][0] + M['mx'][0]) / 2
            cy_s = (M['mn'][1] + M['mx'][1]) / 2
            skipped_pad_specs.append(dict(
                mn=(float(M['mn'][0]), float(M['mn'][1]), float(M['mn'][2])),
                mx=(float(M['mx'][0]), float(M['mx'][1]), float(M['mx'][2])),
                center=(float(cx_s), float(cy_s)),
                speed_key=sp_key,
                angles=None,
                src=0,
                land=None,
                land_pos=None,
                status='skipped_spawnflags',
                spawnflags=sf,
            ))
            continue
        pads += 1
        sp = sp_key * 10
        if 'angles' in e:
            parts = [float(v) for v in e['angles'].split()]
            p = parts[0] if len(parts) >= 1 else 0.0
            yw = parts[1] if len(parts) >= 2 else 0.0
            rl = parts[2] if len(parts) >= 3 else 0.0
            # Q1/KTX InitTrigger and Q2 InitTrigger skip SetMovedir when angles == (0, 0, 0),
            # leaving movedir = (0, 0, 0) so the trigger stops the player (use angle=360 for east).
            zero_dir = (p == 0.0 and yw == 0.0 and rl == 0.0)
            if not zero_dir and p == 0.0 and rl == 0.0 and yw in (-1.0, -2.0):
                p, yw = (-90.0, 0.0) if yw == -1.0 else (90.0, 0.0)
        else:
            a = float(e.get('angle', 0) or 0)
            zero_dir = (a == 0.0)
            p, yw = (-90.0, 0.0) if a == -1.0 else (90.0, 0.0) if a == -2.0 else (0.0, a)
        if zero_dir:
            v_push = np.zeros(3, float)
        else:
            pr, yr = math.radians(-p), math.radians(yw)
            v_push = np.clip(np.array([math.cos(pr) * math.cos(yr), math.cos(pr) * math.sin(yr), math.sin(pr)]) * sp, -max_velocity, max_velocity)
        PUSH.append((M, v_push, sp_key, (p, yw)))

    def in_push_idx(pos):
        hit_i = None
        hit_v = None
        for p_i, (M, v0, _sk, _ang) in enumerate(PUSH):
            if (M['mn'][0] - hull_half <= pos[0] <= M['mx'][0] + hull_half and M['mn'][1] - hull_half <= pos[1] <= M['mx'][1] + hull_half
                    and M['mn'][2] - hull_top <= pos[2] <= M['mx'][2] + hull_z):
                hit_i = p_i
                hit_v = v0
        return hit_i, hit_v

    def in_push(pos):
        return in_push_idx(pos)[1]

    # QW (pmove.c) & Q2 (p_move.c) PM_CatagorizePosition: a grounded player stays grounded unless
    # velocity[2] > 180, so grounded starts with 0 <= vz <= 180 slide with floor friction (vz = 0)
    # instead of flying; mid-air entries (no standable floor directly below) apply vz normally.
    # Q2 PM_StepSlideMove also steps up <= STEPSIZE (18u) while airborne; Q1/QW never does.
    push_unground_vz = 180.0
    push_friction = float(game.friction)
    push_stopspeed = float(game.stop_speed)
    push_ground_probe = 0.25 if B.is_q2 else 1.0
    step_f = float(step)

    def _grounded_floor_z(px_, py_, pz_, probe_dn):
        n_g, ep_g = _trace_hit_normal(px_, py_, pz_, px_, py_, pz_ - probe_dn)
        if n_g is not None and n_g[2] >= trace.FLOOR_NORMAL_Z:
            return float(ep_g[2]) if ep_g is not None else float(pz_)
        return None

    def _try_step_up(pos_cur, nxt_p):
        """Try an engine STEPSIZE (18u) step-up from pos_cur toward nxt_p (matching PM_GroundMove
        when grounded and Q2 PM_StepSlideMove when airborne). Returns settled pos or None."""
        px_, py_, pz_ = float(pos_cur[0]), float(pos_cur[1]), float(pos_cur[2])
        nx_, ny_, nz_ = float(nxt_p[0]), float(nxt_p[1]), float(nxt_p[2])
        if S1(px_, py_, pz_ + 0.1):
            return None
        n_up, ep_up = _trace_hit_normal(px_, py_, pz_, px_, py_, pz_ + step_f)
        up_z = float(ep_up[2]) if ep_up is not None else (pz_ + step_f)
        if up_z <= pz_ + 0.1:
            return None
        if S1(nx_, ny_, up_z) or not _trace_clear_box(px_, py_, up_z, nx_, ny_, up_z):
            return None
        n_dn, ep_dn = _trace_hit_normal(nx_, ny_, up_z, nx_, ny_, up_z - step_f)
        if n_dn is None or n_dn[2] < trace.FLOOR_NORMAL_Z or ep_dn is None:
            return None
        if S1(ep_dn[0], ep_dn[1], ep_dn[2]):
            return None
        if (is_hazard(LC(ep_dn[0], ep_dn[1], ep_dn[2] - feet_probe))
                or is_hazard(LC(ep_dn[0], ep_dn[1], ep_dn[2] - hull_z + 1.0))):
            return None
        if ep_dn[2] <= nz_ + 0.1:
            return None
        return np.array([float(ep_dn[0]), float(ep_dn[1]), float(ep_dn[2])], float)

    def _sim_push_launch(sx_, sy_, sz_, init_idx, init_v):
        pos_ = np.array([sx_, sy_, sz_], float)
        v_ = init_v.copy()
        land_ = None
        hit_solid_ = False
        max_pz_ = float(sz_)
        moved_xy_ = False
        touched_ = {init_idx}
        was_airborne_ = False
        for tick_ in range(600):
            pi_hit, pv = in_push_idx(pos_)
            if pv is not None:
                touched_.add(pi_hit)
                v_ = pv.copy()
            if is_hazard(LC(pos_[0], pos_[1], pos_[2] - feet_probe)):
                hit_solid_ = True
                break
            g_z = None
            if v_[2] <= push_unground_vz and not (was_airborne_ and v_[2] < -1.0):
                probe_dn = 1.1 if tick_ == 0 else push_ground_probe
                g_z = _grounded_floor_z(pos_[0], pos_[1], pos_[2], probe_dn)
            if g_z is not None:
                if not S1(pos_[0], pos_[1], g_z):
                    pos_[2] = g_z
                v_[2] = 0.0
                spd = math.hypot(float(v_[0]), float(v_[1]))
                if pv is None:
                    if spd < 1.0:
                        hit_solid_ = True
                        land_ = node_near(pos_[0], pos_[1], pos_[2])
                        break
                    ctrl = push_stopspeed if spd < push_stopspeed else spd
                    new_spd = max(0.0, spd - ctrl * push_friction * 0.01)
                    if new_spd < 1.0:
                        hit_solid_ = True
                        land_ = node_near(pos_[0], pos_[1], pos_[2])
                        break
                    scale = new_spd / spd
                    v_[0] *= scale
                    v_[1] *= scale
                elif spd >= 1.0:
                    ctrl = push_stopspeed if spd < push_stopspeed else spd
                    new_spd = max(0.0, spd - ctrl * push_friction * 0.01)
                    scale = new_spd / spd
                    v_[0] *= scale
                    v_[1] *= scale
                if abs(v_[0]) > 1e-3 or abs(v_[1]) > 1e-3:
                    moved_xy_ = True
                else:
                    # Pure vertical (or zero) push with vz <= 180 while grounded: stays pinned on floor.
                    hit_solid_ = True
                    if pv is None:
                        land_ = node_near(pos_[0], pos_[1], pos_[2])
                    break
                nxt_ = np.array([pos_[0] + v_[0] * 0.01, pos_[1] + v_[1] * 0.01, pos_[2]], float)
                if S1(*nxt_):
                    step_res = _try_step_up(pos_, nxt_)
                    if step_res is not None:
                        pos_ = step_res
                        if pos_[2] > max_pz_:
                            max_pz_ = float(pos_[2])
                        continue
                    if pv is not None:
                        if abs(v_[0]) >= abs(v_[1]) and not S1(nxt_[0], pos_[1], pos_[2]):
                            v_[1] = 0.0
                            pos_[0] = nxt_[0]
                        elif not S1(pos_[0], nxt_[1], pos_[2]):
                            v_[0] = 0.0
                            pos_[1] = nxt_[1]
                        elif not S1(nxt_[0], pos_[1], pos_[2]):
                            v_[1] = 0.0
                            pos_[0] = nxt_[0]
                        else:
                            hit_solid_ = True
                            break
                    else:
                        hit_solid_ = True
                        land_ = node_near(pos_[0], pos_[1], pos_[2])
                        break
                else:
                    pos_ = nxt_
                if pos_[2] > max_pz_:
                    max_pz_ = float(pos_[2])
                continue

            was_airborne_ = True
            v_[2] -= g_eff * 0.01
            if abs(v_[0]) > 1e-3 or abs(v_[1]) > 1e-3:
                moved_xy_ = True
            nxt_ = pos_ + v_ * 0.01
            if S1(*nxt_):
                # Q2-only 18u airborne step-up (PM_StepSlideMove in pmove.c; never in Q1/QW).
                if B.is_q2 and (abs(v_[0]) > 1e-3 or abs(v_[1]) > 1e-3) and (
                        not S1(pos_[0], pos_[1], nxt_[2]) or S1(nxt_[0], nxt_[1], pos_[2])):
                    step_res = _try_step_up(pos_, nxt_)
                    if step_res is not None:
                        pos_ = step_res
                        if pos_[2] > max_pz_:
                            max_pz_ = float(pos_[2])
                        if v_[2] < 0 and in_push(pos_) is None:
                            hit_solid_ = True
                            land_ = node_near(pos_[0], pos_[1], pos_[2])
                            break
                        continue
                if v_[2] < 0 and in_push(nxt_) is None:
                    hit_solid_ = True
                    if is_hazard(LC(pos_[0], pos_[1], pos_[2] - feet_probe)):
                        break
                    n_st, end_p = _trace_hit_normal(pos_[0], pos_[1], pos_[2], nxt_[0], nxt_[1], nxt_[2])
                    s1_down = S1(pos_[0], pos_[1], nxt_[2])
                    if s1_down and (n_st is None or n_st[2] <= 0.0):
                        if n_st is not None:
                            v_ = v_ - 1.01 * min(0.0, float(v_ @ n_st)) * n_st
                        n_st, end_p = _trace_hit_normal(pos_[0], pos_[1], pos_[2], pos_[0], pos_[1], nxt_[2])
                    if n_st is not None and 0.0 < n_st[2] < trace.FLOOR_NORMAL_Z:
                        # Contacted a steep (normal.z < 0.7) slope while falling: keep sliding down
                        # its face to the foot instead of snapping via node_near() across a hazard.
                        vn = float(v_ @ n_st)
                        if vn < 0.0:
                            v_ = v_ - 1.01 * vn * n_st
                        out_p = pos_ + 0.25 * n_st
                        if not S1(*out_p):
                            pos_ = out_p
                        continue
                    if s1_down:
                        hp = end_p if end_p is not None else np.array([pos_[0], pos_[1], nxt_[2]], float)
                        if (is_hazard(LC(hp[0], hp[1], hp[2] - feet_probe))
                                or is_hazard(LC(hp[0], hp[1], hp[2] - hull_z + 1.0))):
                            break
                        land_ = node_near(hp[0], hp[1], pos_[2])
                        break
                    # Vertical-wall contact while falling (s1_down is False): only accept a genuine
                    # ledge-lip graze on the wall's solid side at lip height (never snapping backward
                    # across a narrow lava/slime pool onto an adjacent dry rim, and never stepping up
                    # onto a higher ledge in Q1/QW where airborne step-up does not exist). Otherwise
                    # advance flush to the wall face and drop straight down to its foot.
                    cand_lip = node_near(nxt_[0], nxt_[1], pos_[2])
                    if cand_lip is not None:
                        lx_, ly_ = cxy(nodes[cand_lip][0], nodes[cand_lip][1])
                        lf_ = float(F[cand_lip])
                        feet_cur = float(pos_[2]) - hull_z
                        into_wall = True
                        if n_st is not None and math.hypot(float(n_st[0]), float(n_st[1])) > 0.1:
                            into_wall = ((lx_ - float(pos_[0])) * (-float(n_st[0]))
                                         + (ly_ - float(pos_[1])) * (-float(n_st[1]))) > 0.0
                        if into_wall and feet_cur - 4.0 <= lf_ <= feet_cur + 1e-4:
                            land_ = cand_lip
                            break
                    v_[0] = v_[1] = 0.0
                    if end_p is not None and not S1(end_p[0], end_p[1], nxt_[2]):
                        pos_[0], pos_[1], pos_[2] = end_p[0], end_p[1], nxt_[2]
                    elif (end_p is not None and not S1(end_p[0], end_p[1], end_p[2])
                          and (math.hypot(float(end_p[0]) - float(pos_[0]),
                                          float(end_p[1]) - float(pos_[1])) > 1e-3
                               or float(end_p[2]) < float(pos_[2]) - 1e-4)):
                        pos_ = end_p
                    else:
                        pos_[2] = nxt_[2]
                    continue
                if S1(pos_[0], pos_[1], nxt_[2]):
                    v_[2] = 0.0
                    if pv is not None:
                        if not S1(nxt_[0], nxt_[1], pos_[2]):
                            # A brush pressing the player onto the floor or a ceiling still carries
                            # them along it (matching check.py); the push renews v each frame.
                            pos_[0], pos_[1] = nxt_[0], nxt_[1]
                        elif abs(v_[0]) >= abs(v_[1]) and not S1(nxt_[0], pos_[1], pos_[2]):
                            v_[1] = 0.0
                            pos_[0] = nxt_[0]
                        elif not S1(pos_[0], nxt_[1], pos_[2]):
                            v_[0] = 0.0
                            pos_[1] = nxt_[1]
                        elif not S1(nxt_[0], pos_[1], pos_[2]):
                            v_[1] = 0.0
                            pos_[0] = nxt_[0]
                        else:
                            v_[0] = v_[1] = 0.0
                elif pv is not None:
                    # Slide along and up (or down) the face of a wall or ledge, as the engine's
                    # move does; prefer the larger horizontal component on corner grazes.
                    if abs(v_[0]) >= abs(v_[1]) and not S1(nxt_[0], pos_[1], nxt_[2]):
                        v_[1] = 0.0
                        pos_[0], pos_[2] = nxt_[0], nxt_[2]
                    elif not S1(pos_[0], nxt_[1], nxt_[2]):
                        v_[0] = 0.0
                        pos_[1], pos_[2] = nxt_[1], nxt_[2]
                    elif not S1(nxt_[0], pos_[1], nxt_[2]):
                        v_[1] = 0.0
                        pos_[0], pos_[2] = nxt_[0], nxt_[2]
                    else:
                        v_[0] = v_[1] = 0.0
                        pos_[2] = nxt_[2]
                else:
                    v_[0] = v_[1] = 0.0
                max_pz_ = max(max_pz_, float(pos_[2]))
                continue
            pos_ = nxt_
            if pos_[2] > max_pz_:
                max_pz_ = float(pos_[2])
        return land_, hit_solid_, max_pz_, moved_xy_, touched_

    pad_specs = []
    pad_touched = []
    for p_idx, (M, v0, sp_key, ang) in enumerate(PUSH):
        cx, cy = (M['mn'][0] + M['mx'][0]) / 2, (M['mn'][1] + M['mx'][1]) / 2
        src = [n for n, (i, j, f) in enumerate(nodes) if M['mn'][0] - 8 <= cxy(i, j)[0] <= M['mx'][0] + 8
               and M['mn'][1] - 8 <= cxy(i, j)[1] <= M['mx'][1] + 8 and M['mn'][2] - head <= f <= M['mx'][2]]
        if not src:
            # Trace-verified drop-in fallback for tall shafts inset up to 16u from a bordering ledge
            # (e.g. a push shaft over lava with no walkable bottom floor).
            in_m = hull_half + xy_ofs
            bx0_, by0_, bx1_, by1_ = float(M['mn'][0]), float(M['mn'][1]), float(M['mx'][0]), float(M['mx'][1])
            for n, (i, j, f) in enumerate(nodes):
                if not (M['mn'][2] - head <= f <= M['mx'][2]):
                    continue
                nx_, ny_ = cxy(i, j)
                if not (bx0_ - hull_half - 8 <= nx_ <= bx1_ + hull_half + 8
                        and by0_ - hull_half - 8 <= ny_ <= by1_ + hull_half + 8):
                    continue
                tx_ = max(bx0_ + in_m, min(bx1_ - in_m, nx_)) if (bx1_ - bx0_ >= 2.0 * in_m) else cx
                ty_ = max(by0_ + in_m, min(by1_ - in_m, ny_)) if (by1_ - by0_ >= 2.0 * in_m) else cy
                pz_ = float(f) + hull_z + 0.5
                if not S1(tx_, ty_, pz_) and _trace_clear_box(nx_, ny_, pz_, tx_, ty_, pz_):
                    src.append(n)
        if not src:
            pad_specs.append(dict(
                mn=(float(M['mn'][0]), float(M['mn'][1]), float(M['mn'][2])),
                mx=(float(M['mx'][0]), float(M['mx'][1]), float(M['mx'][2])),
                center=(float(cx), float(cy)),
                speed_key=sp_key,
                angles=ang,
                src=0,
                land=None,
                land_pos=None,
                status='no_source_floor',
            ))
            pad_touched.append(set())
            continue
        f_start = float(min(F[s] for s in src))
        pos = np.array([cx, cy, f_start + hull_z + 1], float)
        if B.is_q2 and S1(*pos):
            # Q2 counts a box flush with a wall as solid; the player rests 1/32 off it
            for ox_, oy_ in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                if not S1(pos[0] + ox_ * xy_ofs, pos[1] + oy_ * xy_ofs, pos[2]):
                    pos[0] += ox_ * xy_ofs
                    pos[1] += oy_ * xy_ofs
                    break
        if S1(*pos):
            # Fallback if geometric trigger center is inside a wall's hull expansion: pick
            # nearest unobstructed source floor cell at f_start (matching check.py).
            start_cands = []
            for s in src:
                if abs(F[s] - f_start) > 0.5:
                    continue
                si_, sj_, _ = nodes[s]
                tx_, ty_ = cxy_col(si_, sj_)
                if not S1(tx_, ty_, pos[2]):
                    start_cands.append((math.hypot(tx_ - cx, ty_ - cy), tx_, ty_))
            if start_cands:
                start_cands.sort()
                pos[0], pos[1] = start_cands[0][1], start_cands[0][2]
        def _upstream_ledge_start(min_f=None):
            """Grounded upstream source cell at floor >= min_f (each at its own z), or None."""
            hspd0 = math.hypot(float(v0[0]), float(v0[1]))
            if hspd0 <= 1e-3:
                return None
            floor_lo = float(M['mn'][2]) - 16.0 if min_f is None else max(float(M['mn'][2]) - 16.0, min_f)
            ux_, uy_ = float(v0[0]) / hspd0, float(v0[1]) / hspd0
            cands = []
            for s in src:
                if F[s] < floor_lo or F[s] < f_start - 0.5:
                    continue
                tx_, ty_ = cxy_col(nodes[s][0], nodes[s][1])
                tz_ = float(F[s]) + hull_z + 1.0
                along = (tx_ - cx) * ux_ + (ty_ - cy) * uy_
                if (along >= -1.0 or S1(tx_, ty_, tz_) or _grounded_floor_z(tx_, ty_, tz_, 2.0) is None
                        or in_push_idx(np.array([tx_, ty_, tz_], float))[1] is None
                        or not _trace_clear_box(tx_, ty_, tz_, cx, cy, tz_)):
                    continue
                lat = round(abs((ty_ - cy) * ux_ - (tx_ - cx) * uy_), 3)
                cands.append((lat, -along, tx_, ty_, tz_))
            return min(cands)[2:] if cands else None

        if not S1(*pos) and _grounded_floor_z(float(pos[0]), float(pos[1]), float(pos[2]), 2.0) is None:
            up_s = _upstream_ledge_start()
            if up_s is not None:
                pos[0], pos[1], pos[2] = up_s
        start_x, start_y, start_z = float(pos[0]), float(pos[1]), float(pos[2])
        start_clear = not S1(start_x, start_y, start_z)
        land, hit_solid, max_pz, moved_xy, touched_pushes = _sim_push_launch(
            start_x, start_y, start_z, p_idx, v0,
        )
        src_set = set(src)
        if v0[2] <= push_unground_vz and (
                land is None or land in src_set
                or (f_start < float(M['mn'][2]) - 16.0 and float(F[land]) <= f_start + step)):
            # Pinned on a trench floor under a gap tunnel: players also enter from the ledge above it.
            up_s = _upstream_ledge_start(min_f=f_start + step + 1e-3)
            if up_s is not None:
                res_u = _sim_push_launch(*up_s, p_idx, v0)
                u_land = res_u[0]
                use_u = (
                    (land is None and u_land is not None)
                    or (land in src_set and u_land is not None and u_land not in src_set)
                    or (land is not None and land not in src_set and u_land is not None
                        and u_land not in src_set and float(F[u_land]) > f_start + step)
                )
                if use_u:
                    start_x, start_y, start_z = up_s
                    start_clear = True
                    land, hit_solid, max_pz, moved_xy, touched_pushes = res_u

        # Multi-offset footprint simulation (CDEFG-252): simulate 4 inset edges/corners across
        # the push footprint so --check catches off-center entries that miss upper redirect brushes
        # or clip eaves/walls.
        offset_launches = []
        if start_clear:
            bx0_o, by0_o = float(M['mn'][0]), float(M['mn'][1])
            bx1_o, by1_o = float(M['mx'][0]), float(M['mx'][1])
            ox_lim = max(0.0, (bx1_o - bx0_o) * 0.5 - hull_half - 0.5)
            oy_lim = max(0.0, (by1_o - by0_o) * 0.5 - hull_half - 0.5)
            cand_offs = []
            if ox_lim > 1.0 and oy_lim > 1.0:
                cand_offs = [
                    (cx - ox_lim, cy - oy_lim), (cx + ox_lim, cy - oy_lim),
                    (cx - ox_lim, cy + oy_lim), (cx + ox_lim, cy + oy_lim),
                ]
            elif ox_lim > 1.0:
                cand_offs = [(cx - ox_lim, cy), (cx + ox_lim, cy)]
            elif oy_lim > 1.0:
                cand_offs = [(cx, cy - oy_lim), (cx, cy + oy_lim)]
            for px_o, py_o in cand_offs:
                if math.hypot(px_o - start_x, py_o - start_y) < 1.0:
                    continue
                if S1(px_o, py_o, start_z) or is_hazard(LC(px_o, py_o, start_z - feet_probe)):
                    continue
                if not _trace_clear_box(start_x, start_y, start_z, px_o, py_o, start_z):
                    continue
                o_land, o_hit, o_max_pz, o_moved, o_touched = _sim_push_launch(
                    px_o, py_o, start_z, p_idx, v0,
                )
                o_land_pos = None
                if o_land is not None:
                    oli, olj, olf = nodes[o_land]
                    olx, oly = cxy(oli, olj)
                    o_land_pos = (float(olx), float(oly), float(olf))
                if not o_moved and o_max_pz - hull_z > f_start + step:
                    o_status = 'vertical_lift'
                elif o_land is not None:
                    o_status = 'landed'
                elif o_hit:
                    o_status = 'no_landing_floor'
                else:
                    o_status = 'no_landing'
                offset_launches.append(dict(
                    offset=(round(float(px_o), 1) + 0.0, round(float(py_o), 1) + 0.0),
                    delta=(round(float(px_o) - start_x, 1) + 0.0, round(float(py_o) - start_y, 1) + 0.0),
                    land_pos=o_land_pos,
                    status=o_status,
                    apex_feet=round(float(o_max_pz) - hull_z, 1) + 0.0,
                    moved_xy=bool(o_moved),
                    touched_pushes=sorted(o_touched),
                ))

        step_off_nodes = []
        step_off_positions = []
        apex_feet = None
        if land is not None and land not in src_set:
            for s in src:
                adj[s].append((land, 64, 'pad'))
        elif (land is None or land in src_set) and not moved_xy and start_clear and max_pz - hull_z > f_start + step:
            # Purely vertical lift (e.g. angle=-1 / angles="-90 0 0") with no horizontal redirect:
            # player rides to apex_feet and can step/air-move onto unobstructed bordering ledges
            # at floor height <= apex_feet (mirroring check.py with exact BSP hull clearance).
            apex_feet = max_pz - hull_z
            bx0, by0 = float(M['mn'][0]), float(M['mn'][1])
            bx1, by1 = float(M['mx'][0]), float(M['mx'][1])
            max_pad_l = 96.0
            li0 = max(0, int(math.floor((bx0 - max_pad_l - x0) / C)))
            li1 = min(nx - 1, int(math.ceil((bx1 + max_pad_l - x0) / C)))
            lj0 = max(0, int(math.floor((by0 - max_pad_l - y0) / C)))
            lj1 = min(ny - 1, int(math.ceil((by1 + max_pad_l - y0) / C)))
            in_margin = hull_half + xy_ofs
            ledge_cands = {}
            for gi in range(li0, li1 + 1):
                lx_c = x0 + gi * C + 8.0
                dx_out = max(0.0, bx0 - lx_c, lx_c - bx1)
                if dx_out > max_pad_l + 1e-6:
                    continue
                for gj in range(lj0, lj1 + 1):
                    fl = colof.get((gi, gj))
                    if not fl:
                        continue
                    ly_c = y0 + gj * C + 8.0
                    dy_out = max(0.0, by0 - ly_c, ly_c - by1)
                    if dy_out > max_pad_l + 1e-6:
                        continue
                    d_out = math.hypot(dx_out, dy_out)
                    lx_, ly_ = cxy_col(gi, gj)
                    for k, lf in enumerate(fl):
                        if lf <= f_start + step or lf > apex_feet + 1e-3:
                            continue
                        excess_z = max(0.0, apex_feet - lf)
                        t_dn = math.sqrt(2.0 * excess_z / max(1.0, g_eff))
                        reach_xy = min(max_pad_l, 32.0 + 150.0 * t_dn)
                        if d_out > reach_xy + 1e-6:
                            continue
                        cand = nid[(gi, gj, k)]
                        pz_land = float(lf) + hull_z + 0.5
                        if S1(start_x, start_y, pz_land):
                            continue
                        target_pts = []
                        if not S1(lx_, ly_, pz_land):
                            target_pts.append((lx_, ly_))
                        else:
                            for ox_ in (0.0, -8.0, 8.0):
                                for oy_ in (0.0, -8.0, 8.0):
                                    if ox_ == 0.0 and oy_ == 0.0:
                                        continue
                                    tx_, ty_ = lx_ + ox_, ly_ + oy_
                                    if not S1(tx_, ty_, pz_land):
                                        target_pts.append((tx_, ty_))
                        if not target_pts:
                            continue
                        ok_step = False
                        for tx_, ty_ in target_pts:
                            px_in = (max(bx0 + in_margin, min(bx1 - in_margin, tx_))
                                     if (bx1 - bx0 >= 2.0 * in_margin) else start_x)
                            py_in = (max(by0 + in_margin, min(by1 - in_margin, ty_))
                                     if (by1 - by0 >= 2.0 * in_margin) else start_y)
                            if (not S1(px_in, py_in, pz_land)
                                    and _trace_clear_box(start_x, start_y, pz_land, px_in, py_in, pz_land)
                                    and _trace_clear_box(px_in, py_in, pz_land, tx_, ty_, pz_land)):
                                ok_step = True
                                break
                            if ((px_in != start_x or py_in != start_y)
                                    and _trace_clear_box(start_x, start_y, pz_land, tx_, ty_, pz_land)):
                                ok_step = True
                                break
                            if apex_feet > lf + 1.0:
                                pz_hi = min(max_pz - 0.1, float(lf) + hull_z + 32.0)
                                if pz_hi > pz_land and not S1(start_x, start_y, pz_hi) and not S1(tx_, ty_, pz_hi):
                                    if (not S1(px_in, py_in, pz_hi)
                                            and _trace_clear_box(start_x, start_y, pz_hi, px_in, py_in, pz_hi)
                                            and _trace_clear_box(px_in, py_in, pz_hi, tx_, ty_, pz_hi)
                                            and _trace_clear_box(tx_, ty_, pz_hi, tx_, ty_, pz_land)):
                                        ok_step = True
                                        break
                                    if ((px_in != start_x or py_in != start_y)
                                            and _trace_clear_box(start_x, start_y, pz_hi, tx_, ty_, pz_hi)
                                            and _trace_clear_box(tx_, ty_, pz_hi, tx_, ty_, pz_land)):
                                        ok_step = True
                                        break
                        if ok_step:
                            ledge_cands[(gi, gj, k)] = cand
            if ledge_cands:
                # Pick one closest representative landing node per 4-connected same-height ledge component.
                by_ij = defaultdict(list)
                for key_l, cn_ in ledge_cands.items():
                    by_ij[(key_l[0], key_l[1])].append((key_l, cn_, F[cn_]))
                seen_l = set()
                for key0 in sorted(ledge_cands):
                    if key0 in seen_l:
                        continue
                    comp_l = []
                    lq = deque([key0])
                    seen_l.add(key0)
                    while lq:
                        uk = lq.popleft()
                        un = ledge_cands[uk]
                        comp_l.append(un)
                        ui_, uj_, _ = uk
                        uf_ = F[un]
                        for di_, dj_ in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                            for vk, vn, vf_ in by_ij.get((ui_ + di_, uj_ + dj_), ()):
                                if vk not in seen_l and abs(vf_ - uf_) <= 0.5:
                                    seen_l.add(vk)
                                    lq.append(vk)
                    rep = min(
                        comp_l,
                        key=lambda n_: math.hypot(cxy(nodes[n_][0], nodes[n_][1])[0] - start_x,
                                                  cxy(nodes[n_][0], nodes[n_][1])[1] - start_y),
                    )
                    step_off_nodes.append(rep)
                    for s in src:
                        if s != rep:
                            adj[s].append((rep, 64, 'pad'))
                step_off_nodes.sort(
                    key=lambda n_: math.hypot(cxy(nodes[n_][0], nodes[n_][1])[0] - start_x,
                                              cxy(nodes[n_][0], nodes[n_][1])[1] - start_y),
                )
                step_off_positions = [
                    (float(cxy(nodes[cn_][0], nodes[cn_][1])[0]),
                     float(cxy(nodes[cn_][0], nodes[cn_][1])[1]),
                     float(nodes[cn_][2]))
                    for cn_ in ledge_cands.values()
                ]

        if step_off_nodes:
            rep0 = step_off_nodes[0]
            li, lj, lf = nodes[rep0]
            lx, ly = cxy(li, lj)
            land = rep0
            land_pos = (float(lx), float(ly), float(lf))
            status = 'vertical_lift'
        elif land is not None:
            li, lj, lf = nodes[land]
            lx, ly = cxy(li, lj)
            land_pos = (float(lx), float(ly), float(lf))
            status = 'landed'
        elif hit_solid:
            land_pos = None
            status = 'no_landing_floor'
        else:
            land_pos = None
            status = 'no_landing'
        pad_spec = dict(
            mn=(float(M['mn'][0]), float(M['mn'][1]), float(M['mn'][2])),
            mx=(float(M['mx'][0]), float(M['mx'][1]), float(M['mx'][2])),
            center=(float(cx), float(cy)),
            speed_key=sp_key,
            angles=ang,
            src=len(src),
            land=land,
            land_pos=land_pos,
            status=status,
            pure_vertical=bool(abs(float(v0[0])) < 1e-3 and abs(float(v0[1])) < 1e-3 and float(v0[2]) > push_unground_vz),
            feeds_redirect=bool(moved_xy and abs(float(v0[0])) < 1e-3 and abs(float(v0[1])) < 1e-3),
            offset_launches=offset_launches,
        )
        pad_spec['start_positions'] = [
            (*map(float, cxy(nodes[s_][0], nodes[s_][1])), float(F[s_])) for s_ in src if F[s_] <= f_start + 0.5
        ]
        if apex_feet is not None:
            pad_spec['apex_feet'] = round(apex_feet, 1) + 0.0
        elif not moved_xy and start_clear and pad_spec['pure_vertical']:
            pad_spec['apex_feet'] = round(max_pz - hull_z, 1) + 0.0
        if step_off_positions:
            pad_spec['step_off_nodes'] = step_off_nodes
            pad_spec['step_off_positions'] = step_off_positions
        pad_specs.append(pad_spec)
        pad_touched.append(touched_pushes)
    # Propagate chained launch trajectories to downstream brushes that have no direct source floor
    # (e.g. an elevated horizontal redirect brush entered from a lower vertical lift shaft).
    for j_idx, spec_j in enumerate(pad_specs):
        feeders = [
            i_idx for i_idx, tset in enumerate(pad_touched)
            if i_idx != j_idx and j_idx in tset and pad_specs[i_idx].get('status') != 'no_source_floor'
        ]
        spec_j['fed_by'] = feeders
        if not feeders or spec_j.get('status') != 'no_source_floor':
            continue
        best_i = max(
            feeders,
            key=lambda i_: (
                bool(pad_specs[i_].get('step_off_positions')) or pad_specs[i_].get('land_pos') is not None,
                pad_specs[i_].get('src', 0),
            ),
        )
        feeder = pad_specs[best_i]
        spec_j['land'] = feeder['land']
        spec_j['land_pos'] = feeder['land_pos']
        spec_j['status'] = feeder['status']
        spec_j['chained_from'] = best_i
        if 'offset_launches' in feeder:
            spec_j['offset_launches'] = feeder['offset_launches']
        if 'apex_feet' in feeder:
            spec_j['apex_feet'] = feeder['apex_feet']
        if 'step_off_nodes' in feeder:
            spec_j['step_off_nodes'] = feeder['step_off_nodes']
            spec_j['step_off_positions'] = feeder['step_off_positions']
    pad_specs.extend(skipped_pad_specs)
    # Lower brushes of the same shaft: ones whose rising column can reach this brush with no solid
    # floor or ceiling in between (a push on another storey does not count). Brushes that never
    # fire outside SP still count, since a chain that starts on one is dead.
    def _shaft_column_clear(spec_i, spec_j):
        (ix0, iy0, iz0), (ix1, iy1, _) = spec_i['mn'], spec_i['mx']
        (jx0, jy0, jz0), (jx1, jy1, _) = spec_j['mn'], spec_j['mx']
        if spec_i is spec_j or iz0 >= jz0 - 1.0:
            return False
        ovx0, ovx1 = max(ix0, jx0), min(ix1, jx1)
        ovy0, ovy1 = max(iy0, jy0), min(iy1, jy1)
        if ovx0 > ovx1 + hull_half or ovy0 > ovy1 + hull_half:
            return False
        starts_i = spec_i.get('start_positions') or ()
        f_i = min(p_[2] for p_ in starts_i) if starts_i else iz0
        z_lo = f_i + hull_z + 1.0
        z_enter_j = jz0 - hull_top + 1.0
        z_segs = [(z_lo, max(z_lo, z_enter_j))]
        if z_enter_j < z_lo - 1e-6:
            z_segs.append((z_enter_j, z_enter_j))
        cx_o, cy_o = (ovx0 + ovx1) * 0.5, (ovy0 + ovy1) * 0.5
        xs = [cx_o]
        ys = [cy_o]
        if xy_ofs > 0.0:
            xs.extend((cx_o + xy_ofs, cx_o - xy_ofs))
            ys.extend((cy_o + xy_ofs, cy_o - xy_ofs))
        if ovx0 <= ovx1 and ovy0 <= ovy1:
            xs.extend((ovx0 - xy_ofs, ovx1 + xy_ofs))
            ys.extend((ovy0 - xy_ofs, ovy1 + xy_ofs))
        for px_ in xs:
            for py_ in ys:
                for za_, zb_ in z_segs:
                    if _trace_clear_box(px_, py_, za_, px_, py_, zb_):
                        return True
        return False

    for spec_j in pad_specs:
        spec_j['shaft_below'] = [
            i_idx for i_idx, spec_i in enumerate(pad_specs)
            if _shaft_column_clear(spec_i, spec_j)
        ]

    def _box_nodes(bx0_, by0_, bx1_, by1_, pad_xy):
        i0 = max(0, int(math.floor((bx0_ - pad_xy - x0) / C)))
        i1 = min(nx - 1, int(math.ceil((bx1_ + pad_xy - x0) / C)))
        j0 = max(0, int(math.floor((by0_ - pad_xy - y0) / C)))
        j1 = min(ny - 1, int(math.ceil((by1_ + pad_xy - y0) / C)))
        out_n = []
        for gi in range(i0, i1 + 1):
            for gj in range(j0, j1 + 1):
                fl = colof.get((gi, gj))
                if not fl:
                    continue
                px_, py_ = cxy_col(gi, gj)
                if bx0_ - pad_xy <= px_ <= bx1_ + pad_xy and by0_ - pad_xy <= py_ <= by1_ + pad_xy:
                    for k, f in enumerate(fl):
                        out_n.append((nid[(gi, gj, k)], px_, py_, f))
        return out_n

    # func_plat lifts: parse submodel bounds (authored raised) + height / bbox travel & speed
    # (Q2 g_func.c defaults: speed=200, accel=500, decel=500, lip=8; Q1 plats.qc: speed=150, lip=8),
    # verify player-box shaft clearance and boarding/landing access, and add upward 'plat' edges.
    plats = 0
    plat_specs = []
    q2_plat_spec = game.movers.get('func_plat') if B.is_q2 else None
    for e in B.ents:
        if e.get('classname') != 'func_plat':
            continue
        mi = model_index(e)
        if mi is None or mi <= 0 or mi >= len(B.models):
            continue
        orig = origin(e)
        bmn, bmx = B.model_bounds[mi]
        bx0, by0, bz0 = float(bmn[0] + orig[0]), float(bmn[1] + orig[1]), float(bmn[2] + orig[2])
        bx1, by1, bz1 = float(bmx[0] + orig[0]), float(bmx[1] + orig[1]), float(bmx[2] + orig[2])
        size_z = bz1 - bz0
        try:
            h_raw = float(e.get('height', 0) or 0)
        except ValueError:
            h_raw = 0.0
        try:
            lip_p = float(e.get('lip', 0) or 0)
        except ValueError:
            lip_p = 0.0
        if lip_p == 0.0:
            lip_p = q2_plat_spec.default_lip if (q2_plat_spec and q2_plat_spec.default_lip is not None) else 8.0
        # Q2 spreads inline brush-model mins/maxs by +/-1 at load time (bsp_template.c:244-248),
        # so SP_func_plat without a `height` key travels (size_z + 2) - lip (g_func.c:512).
        travel = h_raw if h_raw > 0 else ((size_z + (2.0 if B.is_q2 else 0.0)) - lip_p)
        if travel <= step:
            continue
        z_top = bz1
        z_low = z_top - travel
        try:
            speed = float(e.get('speed', 0) or 0)
        except ValueError:
            speed = 0.0
        if speed <= 0:
            speed = q2_plat_spec.default_speed if q2_plat_spec is not None else 150.0
        if B.is_q2:
            try:
                accel = float(e.get('accel', 0) or 0)
            except ValueError:
                accel = 0.0
            try:
                decel = float(e.get('decel', 0) or 0)
            except ValueError:
                decel = 0.0
            if accel <= 0:
                accel = q2_plat_spec.default_accel if (q2_plat_spec and q2_plat_spec.default_accel) else 50.0
            if decel <= 0:
                decel = q2_plat_spec.default_decel if (q2_plat_spec and q2_plat_spec.default_decel) else 50.0
            # SP_func_plat scales speed/accel/decel keys by 0.1 into 10 Hz per-frame units
            # (g_func.c:485-498). When all three match, Move_Calc takes constant-speed
            # Move_Begin (g_func.c:99,115), which uses moveinfo.speed directly as u/s without
            # Think_AccelMove's *10 factor — so the plat crawls at speed * 0.1 u/s.
            # Otherwise Think_AccelMove applies key * 10 u/s^2 (default key 50 -> 500 u/s^2).
            if abs(accel - speed) < 1e-6 and abs(decel - speed) < 1e-6:
                ride_time_s = travel / (speed * 0.1)
            else:
                ride_time_s = _q2_accel_move_time(travel, speed, accel * 10.0, decel * 10.0)
        else:
            accel = None
            decel = None
            ride_time_s = travel / speed
        targetname = (e.get('targetname') or '').strip()
        is_triggered = bool(targetname)
        sf_p = int(float(e.get('spawnflags', 0) or 0))
        cx, cy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
        rider_cands = [(cx, cy)]
        inset_eps = xy_ofs if B.is_q2 else 0.0
        for px in (bx0 + 16.0 + inset_eps, bx1 - 16.0 - inset_eps, bx0, bx1, bx0 - 8.0, bx1 + 8.0):
            if bx0 - 8.0 <= px <= bx1 + 8.0:
                rider_cands.append((px, cy))
        for py in (by0 + 16.0 + inset_eps, by1 - 16.0 - inset_eps, by0, by1, by0 - 8.0, by1 + 8.0):
            if by0 - 8.0 <= py <= by1 + 8.0:
                rider_cands.append((cx, py))
        clear_cols = [
            (px, py) for px, py in rider_cands
            if _trace_clear_box(px, py, z_low + hull_z + 0.5, px, py, z_top + hull_z + 0.5)
        ]
        if not clear_cols:
            spec_b = dict(model=mi, z_low=round(z_low, 1), z_top=round(z_top, 1),
                          travel=round(travel, 1), speed=speed, src=0, dst=0,
                          blocked=True, triggered=is_triggered, spawnflags=sf_p)
            if B.is_q2:
                spec_b.update(accel=accel, decel=decel, lip=lip_p, ride_time_s=round(ride_time_s, 3))
            if is_triggered:
                spec_b['targetname'] = targetname
                spec_b['gated_edges'] = []
            plat_specs.append(spec_b)
            continue

        src = []
        pit_lo = z_low - max(size_z, 32.0) - 8.0
        for n, sx, sy, f in _box_nodes(bx0, by0, bx1, by1, 36.0):
            inside = (bx0 - 4.0 <= sx <= bx1 + 4.0 and by0 - 4.0 <= sy <= by1 + 4.0)
            if inside:
                if not (pit_lo <= f <= z_low + step):
                    continue
            else:
                if not (z_low - step <= f <= z_low + step):
                    continue
            z_step = max(f, z_low) + hull_z + 1.0
            if not _trace_clear_box(sx, sy, f + hull_z + 0.5, sx, sy, z_step):
                continue
            if any(_trace_clear_box(sx, sy, z_step, rx, ry, z_step)
                   for rx, ry in clear_cols):
                src.append((n, sx, sy))

        dst = []
        for pad_xy in (36.0, 64.0):
            for n, dx_, dy_, f in _box_nodes(bx0, by0, bx1, by1, pad_xy):
                if f < z_low + step + 1.0 or not (z_top - 40.0 <= f <= z_top + step):
                    continue
                z_exit = max(z_top, f) + hull_z + 1.0
                if not _trace_clear_box(dx_, dy_, z_exit, dx_, dy_, f + hull_z + 0.5):
                    continue
                if any(_trace_clear_box(rx, ry, z_top + hull_z + 0.5, rx, ry, z_exit)
                       and _trace_clear_box(rx, ry, z_exit, dx_, dy_, z_exit)
                       for rx, ry in clear_cols):
                    dst.append((n, dx_, dy_))
            if dst:
                break

        ride_cost = ride_time_s * walk_speed
        src_ids = [s_n for s_n, _, _ in src]
        dst_ids = [d_n for d_n, _, _ in dst]
        if is_triggered:
            # In Quake plats.qc & Q2 g_func.c, a func_plat with targetname starts raised and disabled
            # until triggered; keep it out of the unconditional graph and expose gated edges.
            gated_e = [
                (s_n, d_n, math.hypot(dx_ - sx, dy_ - sy) + ride_cost)
                for s_n, sx, sy in src for d_n, dx_, dy_ in dst if s_n != d_n
            ]
            pspec = dict(model=mi, z_low=round(z_low, 1), z_top=round(z_top, 1),
                         travel=round(travel, 1), speed=speed, src=0, dst=0,
                         blocked=False, triggered=True, targetname=targetname,
                         spawnflags=sf_p, gated_edges=gated_e,
                         src_nodes=src_ids, dst_nodes=dst_ids, clear_cols=list(clear_cols))
        else:
            if src and dst:
                for s_n, sx, sy in src:
                    for d_n, dx_, dy_ in dst:
                        if s_n != d_n:
                            adj[s_n].append((d_n, math.hypot(dx_ - sx, dy_ - sy) + ride_cost, 'plat'))
                plats += 1
            pspec = dict(model=mi, z_low=round(z_low, 1), z_top=round(z_top, 1),
                         travel=round(travel, 1), speed=speed,
                         src=len(src), dst=len(dst), blocked=False, triggered=False,
                         spawnflags=sf_p, src_nodes=src_ids, dst_nodes=dst_ids, clear_cols=list(clear_cols))
        if B.is_q2:
            pspec.update(accel=accel, decel=decel, lip=lip_p, ride_time_s=round(ride_time_s, 3))
        plat_specs.append(pspec)

    # Q2 func_train + path_corner timed edges (id g_func.c:2149-2495):
    # A train spawns with its absmin at its first path_corner, moves along consecutive path_corner
    # targets at `speed` (default 100 u/s), and dwells `wait` seconds at each corner (wait < 0
    # stops; path_corner spawnflags & 1 teleports immediately to that corner).
    trains = 0
    train_specs = []
    if B.is_q2:
        pc_by_name = {}
        for e in B.ents:
            if e.get('classname') != 'path_corner':
                continue
            tn = (e.get('targetname') or '').strip()
            if not tn or tn in pc_by_name:
                continue
            try:
                pc_wait = float(e.get('wait', 0) or 0)
            except ValueError:
                pc_wait = 0.0
            try:
                pc_sf = int(float(e.get('spawnflags', 0) or 0))
            except ValueError:
                pc_sf = 0
            pc_by_name[tn] = dict(
                name=tn,
                origin=origin(e),
                target=(e.get('target') or '').strip(),
                wait=pc_wait,
                spawnflags=pc_sf,
            )
        q2_train_spec = game.movers.get('func_train')
        for e in B.ents:
            if e.get('classname') != 'func_train':
                continue
            mi = model_index(e)
            if mi is None or mi <= 0 or mi >= len(B.models):
                continue
            bmn, bmx = B.model_bounds[mi]
            sx_t = float(bmx[0] - bmn[0])
            sy_t = float(bmx[1] - bmn[1])
            sz_t = float(bmx[2] - bmn[2])
            try:
                t_speed = float(e.get('speed', 0) or 0)
            except ValueError:
                t_speed = 0.0
            if t_speed <= 0:
                t_speed = q2_train_spec.default_speed if q2_train_spec is not None else 100.0
            try:
                sf_t = int(float(e.get('spawnflags', 0) or 0))
            except ValueError:
                sf_t = 0
            tname = (e.get('targetname') or '').strip()
            # g_func.c:2392-2397: untargeted trains or TRAIN_START_ON (1) start running automatically.
            starts_on = (not tname) or bool(sf_t & 1)
            t_start = (e.get('target') or '').strip()
            if not t_start or t_start not in pc_by_name:
                train_specs.append(dict(
                    model=mi, speed=t_speed, spawnflags=sf_t, targetname=tname or None,
                    triggered=(not starts_on), waypoints=[], legs=0, edges=0, blocked=True,
                ))
                continue
            # Follow the path_corner chain
            chain = []
            seen_pc = {}
            loop_to = None
            cur_name = t_start
            while cur_name:
                if cur_name in seen_pc:
                    loop_to = seen_pc[cur_name]
                    break
                pc = pc_by_name.get(cur_name)
                if pc is None:
                    break
                seen_pc[cur_name] = len(chain)
                chain.append(pc)
                cur_name = pc['target']
            if len(chain) < 2:
                train_specs.append(dict(
                    model=mi, speed=t_speed, spawnflags=sf_t, targetname=tname or None,
                    triggered=(not starts_on), waypoints=[c['name'] for c in chain],
                    legs=0, edges=0, blocked=False,
                ))
                continue

            # Candidate rider positions relative to train absmin (0..sx_t, 0..sy_t)
            rel_cands = [(0.5 * sx_t, 0.5 * sy_t)]
            inset_t = xy_ofs
            for rx_ in (16.0 + inset_t, sx_t - 16.0 - inset_t):
                if 0.0 <= rx_ <= sx_t:
                    rel_cands.append((rx_, 0.5 * sy_t))
            for ry_ in (16.0 + inset_t, sy_t - 16.0 - inset_t):
                if 0.0 <= ry_ <= sy_t:
                    rel_cands.append((0.5 * sx_t, ry_))

            # Evaluate each consecutive leg i -> nxt_i along the chain (including wrap leg if cyclic)
            n_wp = len(chain)
            leg_pairs = [(i_, i_ + 1) for i_ in range(n_wp - 1)]
            if loop_to is not None:
                leg_pairs.append((n_wp - 1, loop_to))

            leg_info = {}  # i_ -> dict(nxt, dist, travel_s, clear_rel, teleport, stop_after)
            for i_, j_ in leg_pairs:
                pa, pb = chain[i_], chain[j_]
                if pb['spawnflags'] & 1:
                    # Teleport path_corner: warps brush instantaneously, no ride edge
                    leg_info[i_] = dict(nxt=j_, dist=0.0, travel_s=0.0, clear_rel=[], teleport=True)
                    continue
                ax, ay, az = float(pa['origin'][0]), float(pa['origin'][1]), float(pa['origin'][2])
                bx, by, bz = float(pb['origin'][0]), float(pb['origin'][1]), float(pb['origin'][2])
                az_top = az + sz_t
                bz_top = bz + sz_t
                dist_l = math.sqrt((bx - ax) ** 2 + (by - ay) ** 2 + (bz - az) ** 2)
                clear_rel = [
                    (rx_, ry_) for rx_, ry_ in rel_cands
                    if _trace_clear_box(
                        ax + rx_, ay + ry_, az_top + hull_z + 0.5,
                        bx + rx_, by + ry_, bz_top + hull_z + 0.5,
                    )
                ]
                leg_info[i_] = dict(
                    nxt=j_,
                    dist=dist_l,
                    travel_s=dist_l / t_speed,
                    clear_rel=clear_rel,
                    teleport=False,
                )

            # Compute boarding (src) and disembarking (dst) floor nodes at each waypoint corner
            wp_src = {}
            wp_dst = {}
            for wi, pc in enumerate(chain):
                px0, py0, pz0 = float(pc['origin'][0]), float(pc['origin'][1]), float(pc['origin'][2])
                px1, py1, pz_top = px0 + sx_t, py0 + sy_t, pz0 + sz_t
                # Check clear rider positions at this corner (from outgoing/incoming clear legs or static check)
                corner_cols = [
                    (px0 + rx_, py0 + ry_) for rx_, ry_ in rel_cands
                    if not S1(px0 + rx_, py0 + ry_, pz_top + hull_z + 0.5)
                ]
                if not corner_cols:
                    wp_src[wi] = []
                    wp_dst[wi] = []
                    continue
                s_list = []
                pit_lo_t = pz_top - max(sz_t, 32.0) - 8.0
                for n, sx_, sy_, f in _box_nodes(px0, py0, px1, py1, 36.0):
                    inside = (px0 - 4.0 <= sx_ <= px1 + 4.0 and py0 - 4.0 <= sy_ <= py1 + 4.0)
                    if inside:
                        if not (pit_lo_t <= f <= pz_top + step):
                            continue
                    else:
                        if not (pz_top - step <= f <= pz_top + step):
                            continue
                    z_step = max(f, pz_top) + hull_z + 1.0
                    if not _trace_clear_box(sx_, sy_, f + hull_z + 0.5, sx_, sy_, z_step):
                        continue
                    if any(_trace_clear_box(sx_, sy_, z_step, rx, ry, z_step) for rx, ry in corner_cols):
                        s_list.append((n, sx_, sy_))
                d_list = []
                for pad_xy in (36.0, 64.0):
                    for n, dx_, dy_, f in _box_nodes(px0, py0, px1, py1, pad_xy):
                        if not (pz_top - 40.0 <= f <= pz_top + step):
                            continue
                        z_exit = max(pz_top, f) + hull_z + 1.0
                        if not _trace_clear_box(dx_, dy_, z_exit, dx_, dy_, f + hull_z + 0.5):
                            continue
                        if any(_trace_clear_box(rx, ry, pz_top + hull_z + 0.5, rx, ry, z_exit)
                               and _trace_clear_box(rx, ry, z_exit, dx_, dy_, z_exit)
                               for rx, ry in corner_cols):
                            d_list.append((n, dx_, dy_))
                    if d_list:
                        break
                wp_src[wi] = s_list
                wp_dst[wi] = d_list

            # Walk reachable waypoint journeys from each boarding corner wi along clear consecutive legs
            train_edge_count = 0
            leg_summaries = []
            for wi in range(n_wp):
                li = leg_info.get(wi)
                if li is None:
                    continue
                leg_summaries.append(dict(
                    src_wp=chain[wi]['name'],
                    dst_wp=chain[li['nxt']]['name'],
                    dist=round(li['dist'], 1),
                    travel_s=round(li['travel_s'], 3),
                    wait_s=round(max(0.0, chain[wi]['wait']), 3),
                    teleport=li['teleport'],
                    blocked=(not li['teleport'] and not li['clear_rel']),
                ))
            if starts_on:
                for start_wi in range(n_wp):
                    if not wp_src.get(start_wi):
                        continue
                    if chain[start_wi]['wait'] < 0:
                        continue
                    cur = start_wi
                    # Boarding wait at start corner (half dwell when stationary > 0)
                    elapsed_s = 0.5 * chain[start_wi]['wait'] if chain[start_wi]['wait'] > 0 else 0.0
                    visited_hops = {start_wi}
                    for _hop in range(n_wp):
                        li = leg_info.get(cur)
                        if li is None or li['teleport'] or not li['clear_rel']:
                            break
                        nxt = li['nxt']
                        elapsed_s += li['travel_s']
                        if nxt != start_wi and wp_dst.get(nxt):
                            ride_cost_t = elapsed_s * walk_speed
                            for s_n, sx_, sy_ in wp_src[start_wi]:
                                for d_n, dx_, dy_ in wp_dst[nxt]:
                                    if s_n != d_n:
                                        adj[s_n].append((d_n, math.hypot(dx_ - sx_, dy_ - sy_) + ride_cost_t, 'train'))
                                        train_edge_count += 1
                        if nxt in visited_hops or chain[nxt]['wait'] < 0:
                            break
                        visited_hops.add(nxt)
                        if chain[nxt]['wait'] > 0:
                            elapsed_s += chain[nxt]['wait']
                        cur = nxt
                if train_edge_count > 0:
                    trains += 1
            any_clear_leg = any(not l_['teleport'] and not l_['blocked'] for l_ in leg_summaries)
            train_specs.append(dict(
                model=mi,
                speed=t_speed,
                spawnflags=sf_t,
                targetname=tname or None,
                triggered=(not starts_on),
                waypoints=[c['name'] for c in chain],
                legs=leg_summaries,
                edges=train_edge_count,
                blocked=(not any_clear_leg),
            ))

    # water swim-up edges (Q1 CONTENTS_WATER == -3 / Q2 CONTENTS_WATER bit)
    swim_edges = _add_water_swim_edges(
        adj, nodes, x0, y0, colof, nid, S1, LC,
        xy_ofs=xy_ofs, is_water=is_water, step=step, hull_z=hull_z,
        steep_cols=steep_cols, steep_swim_nodes=steep_swim_nodes,
    )
    # Opt-in Q2 double-jump edges: velocity[2] += 270 on a step or crate touch (pmove/template.c:566,690),
    # reached via mid-air step-up from a takeoff floor 25.3..63.5u below. Off by default and always
    # excluded from --check so they cannot mask one-way traps.
    double_jump_edges = []
    if double_jump and B.is_q2 and N > 0:
        v0_j = float(game.jump_velocity)
        v_cap = float(game.double_jump_carry_vel)
        if v_cap > 0.0 and ((v0_j + v_cap) ** 2) / (2.0 * g_eff) > float(jump):
            node_i_dj = np.array([nd[0] for nd in nodes], np.int64)
            node_j_dj = np.array([nd[1] for nd in nodes], np.int64)
            node_f_dj = np.array([nd[2] for nd in nodes], np.float64)
            ncells_dj = nx * ny
            cc_dj = np.zeros(ncells_dj, np.int64)
            for u_ in range(N):
                ci_ = node_i_dj[u_] * ny + node_j_dj[u_]
                if 0 <= ci_ < ncells_dj:
                    cc_dj[ci_] += 1
            cs_dj = np.zeros(ncells_dj, np.int64)
            if ncells_dj > 1:
                cs_dj[1:] = np.cumsum(cc_dj[:-1])
            cur_dj = cs_dj.copy()
            cn_dj = np.empty(N, np.int64)
            for u_ in range(N):
                ci_ = node_i_dj[u_] * ny + node_j_dj[u_]
                if 0 <= ci_ < ncells_dj:
                    cn_dj[cur_dj[ci_]] = u_
                    cur_dj[ci_] += 1
            du_arr, dv_arr, dc_arr = _build_q2_double_jump_edges_numba(
                roots, tr.model_origins, col.node_planes, col.node_children,
                col.leaf_firstbrush, col.leaf_numbrushes, col.leafbrushes,
                col.brush_firstside, col.brush_numsides, col.brush_contents,
                col.brushside_planes, col.brushside_texinfo, col.texinfo_flags,
                col.plane_normals, col.plane_dists, col.plane_types,
                node_i_dj, node_j_dj, node_f_dj, float(x0), float(y0), nx, ny,
                cs_dj, cc_dj, cn_dj,
                96.0, float(hull_z), float(step), float(jump), v0_j, v_cap, float(g_eff),
                float(walk_speed), float(xy_ofs),
                bminx, bminy, bminz, bmaxx, bmaxy, bmaxz, q2_mask_player,
            )
            for k_dj in range(len(du_arr)):
                u_dj = int(du_arr[k_dj])
                v_dj = int(dv_arr[k_dj])
                c_dj = float(dc_arr[k_dj])
                adj[u_dj].append((v_dj, c_dj, 'double_jump'))
                double_jump_edges.append((u_dj, v_dj, c_dj))

    if exclusive_tele and tele_nodes:
        for n in tele_nodes:
            adj[n] = [edge for edge in adj[n] if edge[2] == 'tele']
    # spawns
    spn = []
    static_xyz = [(cxy(nodes[n_][0], nodes[n_][1])[0], cxy(nodes[n_][0], nodes[n_][1])[1], float(nodes[n_][2]))
                  for n_ in range(N)] if allow_spawn_drop else None
    spawn_classes = set(game.spawn_classes) | ({'info_player_start2'} if not B.is_q2 else set())
    for e in B.ents:
        if e.get('classname') in spawn_classes:
            o = origin(e)
            if allow_spawn_drop:
                n, _ = _resolve_bsp_spawn_drop(
                    o[0], o[1], o[2],
                    roots=roots, B=B, root0=root0, m0=m0, x0=x0, y0=y0,
                    colof_=colof, nid_=nid, node_xyz_=static_xyz, N_static=N,
                    node_near_fn=node_near, init_only=True,
                )
            else:
                n = node_near(o[0], o[1], o[2])
            if n is not None:
                spn.append(n)

    def bfs(extra=None):
        seen = np.zeros(N, bool)
        dq = deque(spn)
        seen[spn] = True
        while dq:
            n = dq.popleft()
            for m, _, k in adj[n]:
                if not seen[m]:
                    seen[m] = True
                    dq.append(m)
            if extra:
                for m in extra(n):
                    if not seen[m]:
                        seen[m] = True
                        dq.append(m)
        return seen

    R = bfs()
    return dict(
        bsp=B, game=game, tracer=B.tracer,
        roots=roots, roots2=roots2, roots0=roots0, root0=root0, S1=S1, S0=S0, LC=LC, xy_ofs=xy_ofs,
        x0=x0, y0=y0, nx=nx, ny=ny,
        nodes=nodes, nid=nid, colof=colof, steep_cols=steep_cols, N=N, F=F,
        cxy=cxy, floor_at=floor_at, node_near=node_near,
        adj=adj, drops=drops, jumps=jumps, graded=graded,
        tele=tele, tele_nodes=tele_nodes, tele_vols=tele_vols, gated_teles=gated_teles,
        exclusive_tele=exclusive_tele,
        pads=pads, pad_specs=pad_specs,
        plats=plats, plat_specs=plat_specs,
        trains=trains, train_specs=train_specs,
        double_jumps=len(double_jump_edges), double_jump_edges=double_jump_edges,
        swim_edges=swim_edges,
        spn=spn, bfs=bfs, R=R, D8=D8,
    )


DEFAULT_TRAVEL_SOURCE_CAP = 500
_TRAVEL_GRID_CANDIDATES = (
    32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 512, 640, 768, 1024,
)
_TRAVEL_Z_BUCKET = 64.0
_TRAVEL_EXACT_PAIR_LIMIT = 500_000
_TRAVEL_HIST_SCALE = 2.0        # 0.5-unit bin width for large-map streaming quantiles
_TRAVEL_SOURCE_CHUNK = 64


@njit(cache=True)
def _dijkstra_csr_single(indptr, indices, weights, src, n_nodes):
    """Single-source Dijkstra over a CSR adjacency graph (Numba binary heap)."""
    dist = np.full(n_nodes, np.inf, np.float64)
    dist[src] = 0.0
    cap = 64
    h_d = np.empty(cap, np.float64)
    h_u = np.empty(cap, np.int64)
    h_d[0] = 0.0
    h_u[0] = src
    hsize = 1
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
                right = left + 1
                sm = pos
                if left < hsize and h_d[left] < ld:
                    sm = left
                if right < hsize and h_d[right] < (h_d[sm] if sm != pos else ld):
                    sm = right
                if sm == pos:
                    break
                h_d[pos] = h_d[sm]
                h_u[pos] = h_u[sm]
                pos = sm
            h_d[pos] = ld
            h_u[pos] = lu
        if d > dist[u] + 1e-9:
            continue
        start = indptr[u]
        end = indptr[u + 1]
        for e in range(start, end):
            v = indices[e]
            nd = d + weights[e]
            if nd < dist[v]:
                dist[v] = nd
                if hsize >= cap:
                    nc = cap * 2
                    nd_a = np.empty(nc, np.float64)
                    nu_a = np.empty(nc, np.int64)
                    nd_a[:cap] = h_d
                    nu_a[:cap] = h_u
                    h_d = nd_a
                    h_u = nu_a
                    cap = nc
                pos = hsize
                hsize += 1
                while pos > 0:
                    par = (pos - 1) // 2
                    if nd < h_d[par]:
                        h_d[pos] = h_d[par]
                        h_u[pos] = h_u[par]
                        pos = par
                    else:
                        break
                h_d[pos] = nd
                h_u[pos] = v
    return dist


# NOTE: parallel=True initializes Numba's thread pool (matching combatprofile.py / q2modes.py).
# On Linux, multiprocessing callers that invoke vprofile.profile() in the parent should use
# 'spawn' (like tests/run_parallel.py) rather than 'fork()' afterwards.
@njit(parallel=True, cache=True)
def _dijkstra_csr_batch(indptr, indices, weights, sources, targets, n_nodes):
    """Run Dijkstra from each source in parallel and collect distances to all targets."""
    n_src = len(sources)
    n_tgt = len(targets)
    out = np.full((n_src, n_tgt), np.inf, np.float32)
    for si in prange(n_src):
        src = sources[si]
        dist = _dijkstra_csr_single(indptr, indices, weights, src, n_nodes)
        for ti in range(n_tgt):
            tgt = targets[ti]
            if tgt != src:
                out[si, ti] = np.float32(dist[tgt])
    return out


def _adj_to_csr(adj, n_nodes):
    """Pack an adjacency dict u -> [(v, cost, kind), ...] into CSR NumPy arrays."""
    indptr = np.zeros(n_nodes + 1, np.int64)
    dst_list = []
    w_list = []
    for u in range(n_nodes):
        edges = adj.get(u)
        if edges:
            for v, cost, _ in edges:
                dst_list.append(int(v))
                w_list.append(float(cost))
        indptr[u + 1] = len(dst_list)
    indices = np.array(dst_list, np.int64) if dst_list else np.empty(0, np.int64)
    weights = np.array(w_list, np.float64) if w_list else np.empty(0, np.float64)
    return indptr, indices, weights


def _select_travel_sources(nodes, x0, y0, cell, node_ids, source_cap=DEFAULT_TRAVEL_SOURCE_CAP):
    """Deterministically select area-weighted 3D spatially-bucketed travel sources.

    Returns `(src_ids, src_weights, target_ids, grid_size)`. When `len(target_ids) <= source_cap`,
    every target node is its own unit-weight source (exact all-pairs). Otherwise, cells are
    grouped into `(x, y, z)` grid buckets independent of array ordering, and each bucket's
    centroid-nearest node represents that bucket with weight equal to its cell count.
    """
    ids = np.array(sorted({int(u) for u in node_ids}), dtype=np.int64)
    m = len(ids)
    if m == 0:
        return np.empty(0, np.int64), np.empty(0, np.float64), ids, int(cell)
    if m <= source_cap:
        return ids.copy(), np.ones(m, np.float64), ids, int(cell)

    half = 0.5 * float(cell)
    pts = np.empty((m, 3), np.float64)
    for k in range(m):
        gi, gj, f = nodes[int(ids[k])]
        pts[k, 0] = float(x0) + gi * float(cell) + half
        pts[k, 1] = float(y0) + gj * float(cell) + half
        pts[k, 2] = float(f)

    bz = np.floor(pts[:, 2] / _TRAVEL_Z_BUCKET).astype(np.int64)
    grid = _TRAVEL_GRID_CANDIDATES[0]
    buckets = None
    cand = _TRAVEL_GRID_CANDIDATES[0]
    idx_cand = 0
    while True:
        bx = np.floor(pts[:, 0] / float(cand)).astype(np.int64)
        by = np.floor(pts[:, 1] / float(cand)).astype(np.int64)
        b = defaultdict(list)
        for k in range(m):
            b[(int(bx[k]), int(by[k]), int(bz[k]))].append(k)
        grid = cand
        buckets = b
        if len(b) <= source_cap:
            break
        idx_cand += 1
        if idx_cand < len(_TRAVEL_GRID_CANDIDATES):
            cand = _TRAVEL_GRID_CANDIDATES[idx_cand]
        else:
            cand *= 2

    keys = sorted(buckets.keys())
    n_src = len(keys)
    src_ids = np.empty(n_src, np.int64)
    src_weights = np.empty(n_src, np.float64)
    for ki, key in enumerate(keys):
        members = buckets[key]
        sub = pts[members]
        mean = sub.mean(axis=0)
        d2 = np.sum((sub - mean) ** 2, axis=1)
        best_local = min(
            range(len(members)),
            key=lambda j: (float(d2[j]), float(sub[j, 0]), float(sub[j, 1]), float(sub[j, 2])),
        )
        chosen = members[best_local]
        src_ids[ki] = ids[chosen]
        src_weights[ki] = float(len(members))
    return src_ids, src_weights, ids, int(grid)


def _weighted_quantiles_exact(vals_list, wts_list, qs=(0.5, 0.9)):
    """Compute exact weighted quantiles from lists of finite value/weight chunks."""
    if not vals_list:
        return None
    v_all = np.concatenate(vals_list)
    w_all = np.concatenate(wts_list)
    if len(v_all) == 0:
        return None
    order = np.argsort(v_all, kind='quicksort')
    v_s = v_all[order]
    cw = np.cumsum(w_all[order])
    tot = float(cw[-1])
    if tot <= 0.0:
        return None
    out = []
    for q in qs:
        target = q * tot
        idx = int(np.searchsorted(cw, target, side='left'))
        if idx >= len(v_s):
            idx = len(v_s) - 1
        out.append(float(v_s[idx]))
    return out


def _hist_add_chunk(hist, values, weight, scale=_TRAVEL_HIST_SCALE):
    """Accumulate finite values (each with scalar weight) into a dynamically grown histogram."""
    if len(values) == 0:
        return hist
    bins = np.maximum(0, np.rint(values * scale).astype(np.int64))
    max_b = int(bins.max())
    if max_b >= len(hist):
        new_len = max(max_b + 1, max(1024, len(hist) * 2))
        grown = np.zeros(new_len, np.float64)
        grown[:len(hist)] = hist
        hist = grown
    np.add.at(hist, bins, float(weight))
    return hist


def _weighted_quantiles_from_hist(hist, scale=_TRAVEL_HIST_SCALE, qs=(0.5, 0.9)):
    """Extract quantiles from a weighted histogram with bin centers at `b / scale`."""
    if len(hist) == 0:
        return None
    cw = np.cumsum(hist)
    tot = float(cw[-1])
    if tot <= 0.0:
        return None
    out = []
    for q in qs:
        idx = int(np.searchsorted(cw, q * tot, side='left'))
        if idx >= len(hist):
            idx = len(hist) - 1
        out.append(float(idx) / scale)
    return out


def estimate_travel_stats(adj, nodes, x0, y0, cell, node_ids, *,
                          adj_rj=None, source_cap=DEFAULT_TRAVEL_SOURCE_CAP, n_nodes=None):
    """Shared spatially-bucketed, area-weighted multi-source x all-targets travel estimator.

    Used by both `vprofile.py` (including paired `--rj` walk vs. RJ travel) and `q2modes.py`
    (full-map and per-arena RA2 travel) so travel distances stay consistent and stable across
    minor floor-cell changes.

    Returns a dict with:
      `travel_median`, `travel_p90` (float or None if no reachable ordered pairs),
      `sources`, `targets`, `sample_grid`, `has_pairs`,
      and when `adj_rj is not None`:
      `rj_travel_median`, `rj_travel_p90`, `travel_pairs_unlocked`,
      `travel_pairs_unlocked_share`.
    """
    n_tot = int(n_nodes) if n_nodes is not None else len(nodes)
    src_ids, src_w, target_ids, grid_size = _select_travel_sources(
        nodes, x0, y0, cell, node_ids, source_cap=source_cap,
    )
    n_src = len(src_ids)
    n_tgt = len(target_ids)
    if n_src == 0 or n_tgt < 2 or n_tot == 0:
        res = dict(
            travel_median=None, travel_p90=None, has_pairs=False,
            sources=n_src, targets=n_tgt, sample_grid=grid_size,
        )
        if adj_rj is not None:
            res.update(
                rj_travel_median=None, rj_travel_p90=None,
                travel_pairs_unlocked=0, travel_pairs_unlocked_share=0.0,
            )
        return res

    indptr_w, indices_w, weights_w = _adj_to_csr(adj, n_tot)
    if adj_rj is not None:
        indptr_r, indices_r, weights_r = _adj_to_csr(adj_rj, n_tot)
    else:
        indptr_r = indices_r = weights_r = None

    use_exact = (n_src * n_tgt) <= _TRAVEL_EXACT_PAIR_LIMIT
    walk_vals = [] if use_exact else None
    walk_wts = [] if use_exact else None
    walk_hist = np.zeros(8192, np.float64) if not use_exact else None

    rj_vals = [] if (adj_rj is not None and use_exact) else None
    rj_wts = [] if (adj_rj is not None and use_exact) else None
    rj_hist = np.zeros(8192, np.float64) if (adj_rj is not None and not use_exact) else None
    unlocked_pairs = 0
    unlocked_weight = 0.0
    total_ordered_weight = 0.0
    target_set = set(target_ids.tolist())

    for c0 in range(0, n_src, _TRAVEL_SOURCE_CHUNK):
        c1 = min(n_src, c0 + _TRAVEL_SOURCE_CHUNK)
        s_chunk = src_ids[c0:c1]
        w_chunk = src_w[c0:c1]
        mat_w = _dijkstra_csr_batch(indptr_w, indices_w, weights_w, s_chunk, target_ids, n_tot)
        mat_r = (
            _dijkstra_csr_batch(indptr_r, indices_r, weights_r, s_chunk, target_ids, n_tot)
            if adj_rj is not None else None
        )
        for li in range(c1 - c0):
            wi = float(w_chunk[li])
            row_w = mat_w[li]
            fin_w = np.isfinite(row_w)
            if np.any(fin_w):
                vw = row_w[fin_w].astype(np.float64, copy=False)
                if use_exact:
                    walk_vals.append(vw)
                    walk_wts.append(np.full(len(vw), wi, np.float64))
                else:
                    walk_hist = _hist_add_chunk(walk_hist, vw, wi)
            if mat_r is not None:
                src_u = int(s_chunk[li])
                n_other = n_tgt - (1 if src_u in target_set else 0)
                total_ordered_weight += wi * float(n_other)
                row_r = mat_r[li]
                fin_r = np.isfinite(row_r)
                paired = fin_w & fin_r
                if np.any(paired):
                    vr = row_r[paired].astype(np.float64, copy=False)
                    if use_exact:
                        rj_vals.append(vr)
                        rj_wts.append(np.full(len(vr), wi, np.float64))
                    else:
                        rj_hist = _hist_add_chunk(rj_hist, vr, wi)
                unlk_cnt = int(np.count_nonzero((~fin_w) & fin_r))
                if unlk_cnt:
                    unlocked_pairs += unlk_cnt
                    unlocked_weight += wi * float(unlk_cnt)

    wq = (
        _weighted_quantiles_exact(walk_vals, walk_wts)
        if use_exact else _weighted_quantiles_from_hist(walk_hist)
    )
    res = dict(
        travel_median=(wq[0] if wq is not None else None),
        travel_p90=(wq[1] if wq is not None else None),
        has_pairs=(wq is not None),
        sources=n_src,
        targets=n_tgt,
        sample_grid=grid_size,
    )
    if adj_rj is not None:
        rq = (
            _weighted_quantiles_exact(rj_vals, rj_wts)
            if use_exact else _weighted_quantiles_from_hist(rj_hist)
        )
        res.update(
            rj_travel_median=(rq[0] if rq is not None else None),
            rj_travel_p90=(rq[1] if rq is not None else None),
            travel_pairs_unlocked=int(unlocked_pairs),
            travel_pairs_unlocked_share=(
                round(unlocked_weight / total_ordered_weight, 4) if total_ordered_weight > 0.0 else 0.0
            ),
        )
    return res


def _dijkstra(adj, start):
    """Single-source Dijkstra over an adjacency dict n -> [(m, cost, kind)]."""
    dist = {start: 0.0}
    prev = {}
    h = [(0.0, start)]
    while h:
        d, n = heapq.heappop(h)
        if d > dist.get(n, 1e18):
            continue
        for m, c, _ in adj[n]:
            nd = d + c
            if nd < dist.get(m, 1e18):
                dist[m] = nd
                prev[m] = n
                heapq.heappush(h, (nd, m))
    return dist, prev


def _multi_source_dijkstra(rev_adj, sources):
    """Multi-source shortest-path distances over a reverse adjacency list."""
    dist = {}
    h = []
    for s in sources:
        dist[s] = 0.0
        h.append((0.0, s))
    heapq.heapify(h)
    while h:
        d, n = heapq.heappop(h)
        if d > dist.get(n, 1e18):
            continue
        for m, c in rev_adj[n]:
            nd = d + c
            if nd < dist.get(m, 1e18):
                dist[m] = nd
                heapq.heappush(h, (nd, m))
    return dist


def build_rj_graph(G, *, rj_max_z=None, rj_max_horiz=None,
                   rj_time_cost=None, rj_health_cost=None,
                   rj_health_weight=None):
    """Augment a floor graph G with player-box ceiling-checked rocket-jump climb edges.

    When parameters are omitted (`None`), uses game-calibrated defaults from `G['game'].rj_defaults()`
    (QW: max_z=240, max_horiz=192, health_cost=40; Q2: derived from `games.Q2.weapons['rocket']`
    speed=650, splash_damage=120, splash_radius=120, self-damage & knockback, with ceiling checks
    through `qmap/trace.py`).

    Returns a dict with:
      adjacency_rj: merged adjacency (walk+step+jump+drop+gap+tele+pad+plat+train + 'rj' edges)
      rj_edges: list of (u, v, cost)
      rj_launch_nodes: set of launch node indices
      R_rj: boolean reachability mask from spawns on adjacency_rj
      rj_config: dict of RJ parameters used
    """
    B = G['bsp']
    game = G['game']
    defs = game.rj_defaults()
    rj_max_z = float(defs['max_z'] if rj_max_z is None else rj_max_z)
    rj_max_horiz = float(defs['max_horiz'] if rj_max_horiz is None else rj_max_horiz)
    rj_time_cost = float(defs['time_cost_s'] if rj_time_cost is None else rj_time_cost)
    rj_health_cost = float(defs['health_cost'] if rj_health_cost is None else rj_health_cost)
    rj_health_weight = float(defs['health_weight'] if rj_health_weight is None else rj_health_weight)
    jump_lim = float(game.jump_height)
    if rj_max_z <= jump_lim or rj_max_horiz <= 0 or rj_time_cost < 0 or rj_health_cost < 0 or rj_health_weight < 0:
        raise ValueError('invalid RJ routing parameters')
    nodes = G['nodes']
    N = G['N']
    x0, y0, nx, ny = G['x0'], G['y0'], G['nx'], G['ny']
    adj_rj = defaultdict(list)
    for u, edges in G['adj'].items():
        adj_rj[u] = list(edges)

    rj_cfg = dict(
        max_z=rj_max_z,
        max_horiz=rj_max_horiz,
        time_cost_s=rj_time_cost,
        health_cost=rj_health_cost,
        health_weight=rj_health_weight,
    )
    if B.is_q2:
        rj_cfg.update(
            rocket_speed=float(defs['rocket_speed']),
            splash_damage=float(defs['splash_damage']),
            splash_radius=float(defs['splash_radius']),
            self_damage=float(defs['self_damage']),
        )

    if N == 0:
        return dict(
            adjacency_rj=adj_rj, rj_edges=[], rj_launch_nodes=set(),
            R_rj=np.zeros(0, bool),
            rj_config=rj_cfg,
        )

    node_i = np.array([n[0] for n in nodes], np.int64)
    node_j = np.array([n[1] for n in nodes], np.int64)
    node_f = np.array([n[2] for n in nodes], np.float64)
    ncells = nx * ny
    col_count = np.zeros(ncells, np.int64)
    for u in range(N):
        ci = node_i[u] * ny + node_j[u]
        if 0 <= ci < ncells:
            col_count[ci] += 1
    col_start = np.zeros(ncells, np.int64)
    if ncells > 1:
        col_start[1:] = np.cumsum(col_count[:-1])
    col_cursor = col_start.copy()
    col_nodes = np.empty(N, np.int64)
    for u in range(N):
        ci = node_i[u] * ny + node_j[u]
        if 0 <= ci < ncells:
            col_nodes[col_cursor[ci]] = u
            col_cursor[ci] += 1

    if B.is_q2:
        col = B.col
        tr = B.tracer
        sbox = game.standing_box
        hull_z_q2 = float(-sbox.mins[2])
        out_u, out_v, out_c = _build_rj_edges_numba_q2(
            tr.headnodes, tr.model_origins, col.node_planes, col.node_children,
            col.leaf_firstbrush, col.leaf_numbrushes, col.leafbrushes,
            col.brush_firstside, col.brush_numsides, col.brush_contents,
            col.brushside_planes, col.brushside_texinfo, col.texinfo_flags,
            col.plane_normals, col.plane_dists, col.plane_types,
            node_i, node_j, node_f, float(x0), float(y0), nx, ny,
            col_start, col_count, col_nodes,
            rj_max_z, rj_max_horiz,
            rj_time_cost, rj_health_cost, rj_health_weight,
            hull_z_q2, jump_lim, float(game.gravity), float(game.max_speed), float(G['xy_ofs']),
            float(sbox.mins[0]), float(sbox.mins[1]), float(sbox.mins[2]),
            float(sbox.maxs[0]), float(sbox.maxs[1]), float(sbox.maxs[2]),
            np.int32(trace.MASK_PLAYERSOLID),
        )
    else:
        if G.get('exclusive_tele') and G.get('tele_vols'):
            tvols = G['tele_vols']
            tele_mn = np.array(
                [[M_['mn'][0] - 16.0, M_['mn'][1] - 16.0, M_['mn'][2] - 32.0] for M_, _ in tvols],
                np.float64,
            )
            tele_mx = np.array(
                [[M_['mx'][0] + 16.0, M_['mx'][1] + 16.0, M_['mx'][2] + 24.0] for M_, _ in tvols],
                np.float64,
            )
            tele_dst = np.array([int(d_) for _, d_ in tvols], np.int64)
        else:
            tele_mn = np.empty((0, 3), np.float64)
            tele_mx = np.empty((0, 3), np.float64)
            tele_dst = np.empty(0, np.int64)

        out_u, out_v, out_c = _build_rj_edges_numba(
            G['roots'], B.cplane, B.cchild, B.pn, B.pd,
            node_i, node_j, node_f, float(x0), float(y0), nx, ny,
            col_start, col_count, col_nodes,
            rj_max_z, rj_max_horiz,
            rj_time_cost, rj_health_cost, rj_health_weight,
            float(HULL_Z), float(JUMP), float(GRAVITY), float(WALK_SPEED),
            tele_mn, tele_mx, tele_dst,
        )

    rj_edges = []
    rj_launch = set()
    tele_block = G.get('tele_nodes', ()) if G.get('exclusive_tele') else ()
    for k in range(len(out_u)):
        u = int(out_u[k])
        if u in tele_block:
            continue
        v = int(out_v[k])
        c = float(out_c[k])
        adj_rj[u].append((v, c, 'rj'))
        rj_edges.append((u, v, c))
        rj_launch.add(u)

    R_rj = np.zeros(N, bool)
    dq = deque(G['spn'])
    if G['spn']:
        R_rj[G['spn']] = True
    while dq:
        u = dq.popleft()
        for v, _, _ in adj_rj[u]:
            if not R_rj[v]:
                R_rj[v] = True
                dq.append(v)

    return dict(
        adjacency_rj=adj_rj,
        rj_edges=rj_edges,
        rj_launch_nodes=rj_launch,
        R_rj=R_rj,
        rj_config=rj_cfg,
    )


def analyze_high_ground_counterability(G, rj_bundle, *, min_height_above=64.0,
                                       min_platform_area=4096.0, min_lower_area=4096.0,
                                       approach_radius=640.0):
    """Classify upper platforms by walk-only vs. RJ-only counters and control-inversion speed.

    Upper platforms are connected level (non-graded) patches (>= min_platform_area) on the
    reachable floor (walk+lift or RJ-reachable) that overlook >= min_lower_area of lower
    reachable floor (>= min_height_above below, within approach_radius horizontally, and with
    direct hull-0 eye<->body LOS to the platform). Excluding graded cells during segmentation
    prevents stairs and ramps from slicing into stacked fake platforms. For each platform,
    reverse multi-source Dijkstra measures median/min control-inversion time from contesting
    LOS-visible lower ground with and without rocket jumps.
    """
    B = G['bsp']
    nodes = G['nodes']
    F = G['F']
    N = G['N']
    cxy = G['cxy']
    adj_walk = G['adj']
    adj_rj = rj_bundle['adjacency_rj']
    graded = G['graded']
    R_all = G['R'] | rj_bundle['R_rj']
    reach_all = np.nonzero(R_all)[0]
    if not len(reach_all):
        return dict(platforms_total=0, walk_counterable=0, rj_only=0, uncounterable=0,
                    rj_accelerated=0, walk_inversion_median_s=None,
                    rj_inversion_median_s=None, rj_only_inversion_median_s=None,
                    rj_speedup_median_s=None, platforms=[])

    # Build reverse graphs (min-cost edge per directed pair) for fast reverse multi-source Dijkstra
    rev_walk_map = [{} for _ in range(N)]
    rev_rj_map = [{} for _ in range(N)]
    for u in reach_all:
        u = int(u)
        for v, c, _ in adj_walk[u]:
            if R_all[v]:
                prev = rev_walk_map[v].get(u)
                if prev is None or c < prev:
                    rev_walk_map[v][u] = float(c)
        for v, c, _ in adj_rj[u]:
            if R_all[v]:
                prev = rev_rj_map[v].get(u)
                if prev is None or c < prev:
                    rev_rj_map[v][u] = float(c)
    rev_walk = [list(m.items()) for m in rev_walk_map]
    rev_rj = [list(m.items()) for m in rev_rj_map]

    # Segment connected level (non-graded) patches so stair treads and ramps do not slice
    # into stacked fake platforms, then absorb 1-hop same-level top-of-stair rim cells.
    flat_adj = defaultdict(list)
    all_walk_flat = defaultdict(list)
    for u in reach_all:
        u = int(u)
        fu = F[u]
        for v, _, kind in adj_walk[u]:
            if kind == 'walk' and R_all[v] and abs(F[v] - fu) <= 2.0:
                all_walk_flat[u].append(v)
                all_walk_flat[v].append(u)
                if u not in graded and v not in graded:
                    flat_adj[u].append(v)
                    flat_adj[v].append(u)

    min_cells = max(1, int(math.ceil(min_platform_area / (C * C))))
    min_lower_cells = max(1, int(math.ceil(min_lower_area / (C * C))))
    visited = set()
    raw_patches = []
    for n in reach_all:
        n = int(n)
        if n in visited or n in graded:
            continue
        seed_z = F[n]
        comp = []
        dq = deque([n])
        visited.add(n)
        while dq:
            u = dq.popleft()
            comp.append(u)
            for v in flat_adj[u]:
                if v not in visited and abs(F[v] - seed_z) <= 8.0:
                    visited.add(v)
                    dq.append(v)
        if len(comp) >= min_cells:
            raw_patches.append(comp)

    claimed = {u for comp in raw_patches for u in comp}
    expanded_patches = []
    for comp in raw_patches:
        pz = float(np.median(F[comp]))
        extra = []
        for u in comp:
            for v in all_walk_flat[u]:
                if v not in claimed and abs(F[v] - pz) <= 2.0:
                    claimed.add(v)
                    extra.append(v)
        expanded_patches.append(comp + extra)

    all_pts = np.array(
        [(cxy(nodes[n][0], nodes[n][1])[0], cxy(nodes[n][0], nodes[n][1])[1], F[n]) for n in reach_all],
        np.float64,
    )
    all_xy = all_pts[:, :2]
    all_z = all_pts[:, 2]
    max_los_r2 = max(1200.0, approach_radius + 256.0) ** 2

    def _entry_clusters(entry_nodes):
        cells = {(nodes[n][0], nodes[n][1]) for n in entry_nodes}
        seen_c, count = set(), 0
        for c in cells:
            if c in seen_c:
                continue
            count += 1
            st = [c]
            seen_c.add(c)
            while st:
                ci, cj = st.pop()
                for di in (-2, -1, 0, 1, 2):
                    for dj in (-2, -1, 0, 1, 2):
                        q = (ci + di, cj + dj)
                        if q in cells and q not in seen_c:
                            seen_c.add(q)
                            st.append(q)
        return count

    platforms = []
    for comp in expanded_patches:
        comp_set = set(comp)
        pz = float(np.median(F[comp]))
        pts_c = np.array(
            [(cxy(nodes[n][0], nodes[n][1])[0], cxy(nodes[n][0], nodes[n][1])[1], F[n]) for n in comp],
            np.float64,
        )
        xs = pts_c[:, 0]
        ys = pts_c[:, 1]
        px0, px1 = float(xs.min()), float(xs.max())
        py0, py1 = float(ys.min()), float(ys.max())

        # Candidate lower ground within approach_radius of platform footprint
        dx_box = np.maximum(0.0, np.maximum(px0 - all_xy[:, 0], all_xy[:, 0] - px1))
        dy_box = np.maximum(0.0, np.maximum(py0 - all_xy[:, 1], all_xy[:, 1] - py1))
        near_mask = (all_z <= pz - min_height_above) & (dx_box * dx_box + dy_box * dy_box <= approach_radius * approach_radius)
        cand_idx = np.nonzero(near_mask)[0]
        if len(cand_idx) < min_lower_cells:
            continue

        # Pick up to 48 deterministic platform representatives (prioritizing perimeter/rim cells)
        comp_cells = {(nodes[n][0], nodes[n][1]) for n in comp}
        rim_buckets = {}
        int_buckets = {}
        for idx_c, n in enumerate(comp):
            i, j, _ = nodes[n]
            is_rim = any((i + di, j + dj) not in comp_cells for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj)
            if is_rim:
                bk = (i // 2, j // 2)
                if bk not in rim_buckets:
                    rim_buckets[bk] = pts_c[idx_c]
            else:
                bk = (i // 4, j // 4)
                if bk not in int_buckets:
                    int_buckets[bk] = pts_c[idx_c]
        reps = [rim_buckets[k] for k in sorted(rim_buckets)]
        if len(reps) > 48:
            step = len(reps) / 48.0
            reps = [reps[int(k * step)] for k in range(48)]
        if len(reps) < 48 and int_buckets:
            ints = [int_buckets[k] for k in sorted(int_buckets)]
            need = 48 - len(reps)
            if len(ints) > need:
                step = len(ints) / need
                ints = [ints[int(k * step)] for k in range(need)]
            reps.extend(ints)
        rep_pts = np.array(reps, np.float64)

        # Restrict lower ground to nodes with eye<->body LOS to the platform
        game_hg = G['game']
        walk_spd_hg = float(game_hg.max_speed)
        jump_hg = float(game_hg.jump_height)
        eye_hg = float(game_hg.eye_height)
        body_hg = float(game_hg.body_height)
        if B.is_q2:
            col_hg = B.col
            tr_hg = B.tracer
            keep = _filter_los_lower_nodes_q2(
                tr_hg.headnodes, tr_hg.model_origins, col_hg.node_planes, col_hg.node_children,
                col_hg.leaf_firstbrush, col_hg.leaf_numbrushes, col_hg.leafbrushes,
                col_hg.brush_firstside, col_hg.brush_numsides, col_hg.brush_contents,
                col_hg.brushside_planes, col_hg.brushside_texinfo, col_hg.texinfo_flags,
                col_hg.plane_normals, col_hg.plane_dists, col_hg.plane_types,
                all_pts[cand_idx], rep_pts, max_los_r2, eye_hg, body_hg,
                np.int32(trace.MASK_SOLID),
            )
        else:
            keep = _filter_los_lower_nodes(
                G['roots0'], B.nplane, B.nchild, B.lcont, B.pn, B.pd,
                all_pts[cand_idx], rep_pts, max_los_r2, eye_hg, body_hg,
            )
        lower_nodes = reach_all[cand_idx[keep]]
        if len(lower_nodes) < min_lower_cells:
            continue

        dist_walk = _multi_source_dijkstra(rev_walk, comp)
        dist_rj = _multi_source_dijkstra(rev_rj, comp)

        walk_lower = [int(l) for l in lower_nodes if int(l) in dist_walk]
        rj_lower = [int(l) for l in lower_nodes if int(l) in dist_rj]
        w_costs = [dist_walk[l] for l in walk_lower]
        # Pair RJ inversion median on the exact same lower nodes when walk-counterable so
        # unlocking distant previously-unreachable nodes never causes Simpson's paradox.
        r_costs_paired = [dist_rj[l] for l in walk_lower if l in dist_rj]
        r_costs_all = [dist_rj[l] for l in rj_lower]

        w_p50 = float(np.median(w_costs)) / walk_spd_hg if w_costs else None
        w_min = float(min(w_costs)) / walk_spd_hg if w_costs else None
        if r_costs_paired:
            r_p50 = float(np.median(r_costs_paired)) / walk_spd_hg
            r_min = float(min(r_costs_paired)) / walk_spd_hg
        elif r_costs_all:
            r_p50 = float(np.median(r_costs_all)) / walk_spd_hg
            r_min = float(min(r_costs_all)) / walk_spd_hg
        else:
            r_p50 = r_min = None

        # Distinct spatial entry sites into this platform from lower nodes
        walk_entry_nodes = set()
        rj_entry_nodes = set()
        for v in comp:
            for u, _ in rev_walk[v]:
                if u not in comp_set and F[u] <= pz - 4.0:
                    walk_entry_nodes.add(v)
            for u, _ in rev_rj[v]:
                if u not in comp_set and F[u] <= pz - jump_hg:
                    # Check if this is an RJ edge into v
                    if any(nb == v and kind == 'rj' for nb, _, kind in adj_rj[u]):
                        rj_entry_nodes.add(v)

        speedup_s = None
        speedup_pct = None
        if w_p50 is not None and r_p50 is not None:
            speedup_s = max(0.0, w_p50 - r_p50)
            speedup_pct = (100.0 * speedup_s / w_p50) if w_p50 > 0 else 0.0

        if w_p50 is None and r_p50 is None:
            ctype = 'none'
        elif w_p50 is None and r_p50 is not None:
            ctype = 'rj_only'
        elif speedup_s is not None and (speedup_s >= 0.30 or (speedup_pct is not None and speedup_pct >= 10.0)):
            ctype = 'walk+rj'
        else:
            ctype = 'walk'

        platforms.append(dict(
            x=round(float(xs.mean())),
            y=round(float(ys.mean())),
            z=round(pz),
            area_k=round(len(comp) * C * C / 1000.0, 2),
            cells=len(comp),
            contesting_lower_area_k=round(len(lower_nodes) * C * C / 1000.0, 2),
            lower_los_share=round(len(lower_nodes) / len(cand_idx), 3),
            counter_type=ctype,
            walk_reachable_share=round(len(w_costs) / len(lower_nodes), 3),
            rj_reachable_share=round(len(r_costs_all) / len(lower_nodes), 3),
            walk_inversion_p50_s=round(w_p50, 2) if w_p50 is not None else None,
            walk_inversion_min_s=round(w_min, 2) if w_min is not None else None,
            rj_inversion_p50_s=round(r_p50, 2) if r_p50 is not None else None,
            rj_inversion_min_s=round(r_min, 2) if r_min is not None else None,
            rj_speedup_s=round(speedup_s, 2) if speedup_s is not None else None,
            rj_speedup_pct=round(speedup_pct, 1) if speedup_pct is not None else None,
            walk_entries=_entry_clusters(walk_entry_nodes),
            rj_entries=_entry_clusters(rj_entry_nodes),
        ))

    platforms.sort(key=lambda p: (-p['area_k'], -p['z'], p['x'], p['y']))
    paired = [p for p in platforms if p['walk_inversion_p50_s'] is not None and p['rj_inversion_p50_s'] is not None]
    rj_only_p50s = [p['rj_inversion_p50_s'] for p in platforms if p['counter_type'] == 'rj_only' and p['rj_inversion_p50_s'] is not None]
    walk_p50s = [p['walk_inversion_p50_s'] for p in paired]
    rj_paired_p50s = [p['rj_inversion_p50_s'] for p in paired]
    speedups = [p['rj_speedup_s'] for p in paired if p['rj_speedup_s'] is not None]
    return dict(
        platforms_total=len(platforms),
        walk_counterable=sum(1 for p in platforms if p['counter_type'] in ('walk', 'walk+rj')),
        rj_accelerated=sum(1 for p in platforms if p['counter_type'] == 'walk+rj'),
        rj_only=sum(1 for p in platforms if p['counter_type'] == 'rj_only'),
        uncounterable=sum(1 for p in platforms if p['counter_type'] == 'none'),
        walk_inversion_median_s=round(float(np.median(walk_p50s)), 2) if walk_p50s else None,
        rj_inversion_median_s=round(float(np.median(rj_paired_p50s)), 2) if rj_paired_p50s else None,
        rj_only_inversion_median_s=round(float(np.median(rj_only_p50s)), 2) if rj_only_p50s else None,
        rj_speedup_median_s=round(float(np.median(speedups)), 2) if speedups else None,
        platforms=platforms,
    )


def _q2_item_drop_trace(B, cx, cy, oz):
    """Trace a Q2 pickup box downward to its resting height under droptofloor + MOVETYPE_TOSS."""
    end_z = min(oz - 128.0, float(B.models[0]['mn'][2]) - 64.0)
    return B.tracer.box_trace(
        (cx, cy, oz),
        (cx, cy, end_z),
        box=B.game.pickup_box,
        mask=trace.MASK_SOLID,
    )


def _check_items_solid_q2(B):
    """Test every Q2 pickup entity against compiled BSP38 using the centered Q2 pickup box.

    Matches q2pro `droptofloor()` (`src/game/g_items.c:866-885`) plus `MOVETYPE_TOSS`
    settling: sweeps `game.pickup_box` (`-15..-15..-15` to `15..15..15`, centered with
    zero corner shift) downward against `MASK_SOLID` to below world bounds. Starting in
    solid (`startsolid`) causes Q2 to `G_FreeEdict` the item; items >128u above a floor
    continue falling under `MOVETYPE_TOSS` and land normally.
    """
    game = B.game
    pbox = game.pickup_box
    tr_inst = B.tracer
    half_probe = max(0.0, pbox.width / 2.0 - 1.0)
    probe_offsets = (-half_probe, 0.0, half_probe) if half_probe > 0.0 else (0.0,)
    issues = []
    notes = []
    for e in B.ents:
        cl = e.get('classname', '')
        if not _is_item_classname(cl, game):
            continue
        o = origin(e)
        cx, cy = _item_center_xy(cl, o, game)
        oz = float(o[2])
        res = _q2_item_drop_trace(B, cx, cy, oz)
        start_solid = bool(res.startsolid)
        no_floor = (not start_solid) and (res.fraction >= 1.0)
        floor_z = (res.endpos[2] + pbox.mins[2]) if (not start_solid and res.fraction < 1.0) else None
        thin_floor = (
            floor_z is not None
            and not any(
                _q2_point_mask_solid(tr_inst, cx + dx, cy + dy, floor_z - 2.0)
                for dx in probe_offsets
                for dy in probe_offsets
            )
        )
        if start_solid or no_floor:
            reasons = []
            if start_solid:
                if res.allsolid:
                    reasons.append('trapped in solid (Q2 pickup box droptofloor allsolid)')
                else:
                    reasons.append('clips solid (Q2 pickup box droptofloor startsolid)')
            if no_floor:
                reasons.append('no solid floor support underneath (droptofloor fails)')
            if thin_floor:
                reasons.append('rests on <1u solid support (edge or bevel)')
            issues.append(dict(
                classname=cl,
                origin=tuple(int(round(v)) for v in o),
                center=(round(cx, 1), round(cy, 1)),
                hull1_solid=start_solid,
                no_floor=no_floor,
                dropped_through=False,
                thin_floor=thin_floor,
                hull0_hits=0,
                floor_z=None if floor_z is None else round(float(floor_z), 1),
                reasons=reasons,
            ))
        elif thin_floor:
            notes.append(dict(
                classname=cl,
                origin=tuple(int(round(v)) for v in o),
                center=(round(cx, 1), round(cy, 1)),
                hull1_solid=False,
                no_floor=False,
                dropped_through=False,
                thin_floor=True,
                hull0_hits=0,
                floor_z=round(float(floor_z), 1),
                reasons=['rests on <1u solid support (edge or bevel)'],
            ))
    return issues, notes


def _check_items_solid(B, roots, roots0):
    """Test every item_* / weapon_* (and Q2 ammo_*) entity against compiled BSP geometry.

    On Q2 BSP38, dispatches to `_check_items_solid_q2()` using the centered Q2 pickup box.
    On Q1 BSP29, returns (issues, notes):
      issues (hard failures):
        1. Player hull-1 QuakeWorld PlaceItem() -> droptofloor() from (z_h1 + 6u) down 256u:
           allsolid across the drop -> droptofloor() fails and servers remove the item.
        2. No solid hull-1 floor within 256u (fraction == 1.0) -> droptofloor() fails.
        3. Hull-0 solid intervening between authored base_z + 2u and landed floor_z + 2u
           (when floor_z < base_z) -> item embedded in an upper floor/bridge slab drops
           through onto a lower floor instead of resting where authored (hull-0 only;
           items embedded in a hull-1-only clip-brush slab are not flagged).
        4. Hull-0 solid samples across the 32x32 footprint (+/-15u in X/Y, +2/+16/+30u above
           resting floor) -> angled walls/prisms clipping the item's visual/collision box.
      notes (non-failing):
        - droptofloor() succeeded (floor_z is set), but hull-0 has no solid at floor_z - 2u
          across +/-15u (resting on a <1u step/bevel edge or a hull-1-only clip brush).
        - droptofloor() clipnode trace exceeded MAXD depth limit (result unknown).
    """
    if getattr(B, 'is_q2', False):
        return _check_items_solid_q2(B)
    issues = []
    notes = []
    for e in B.ents:
        cl = e.get('classname', '')
        if not cl.startswith(('item_', 'weapon_')):
            continue
        o = origin(e)
        cx, cy = _item_center_xy(cl, o)
        z_h1 = _item_hull1_z(cl, o)
        base_z = z_h1 - HULL_Z
        drop_code, hit_z = _droptofloor1(
            roots, B.cplane, B.cchild, B.pn, B.pd, cx, cy, z_h1 + 6.0, 256.0
        )
        h1_solid = (drop_code == 1)
        floor_z = (hit_z - HULL_Z) if drop_code == 2 else None
        no_floor = (drop_code == 0)
        drop_unknown = (drop_code < 0)
        dropped_through = (
            drop_code == 2
            and floor_z < base_z
            and not _los_multi_exact(
                roots0, B.nplane, B.nchild, B.lcont, B.pn, B.pd,
                cx, cy, base_z + 2.0, cx, cy, floor_z + 2.0,
            )
        )
        thin_floor = (
            drop_code == 2
            and not any(
                _solid0(roots0, B.nplane, B.nchild, B.lcont, B.pn, B.pd, cx + dx, cy + dy, floor_z - 2.0)
                for dx in (-15.0, 0.0, 15.0)
                for dy in (-15.0, 0.0, 15.0)
            )
        )
        z_ref = floor_z if floor_z is not None else base_z
        h0_hits = 0
        for dx in (-15.0, 0.0, 15.0):
            for dy in (-15.0, 0.0, 15.0):
                for dz in (2.0, 16.0, 30.0):
                    if _solid0(roots0, B.nplane, B.nchild, B.lcont, B.pn, B.pd, cx + dx, cy + dy, z_ref + dz):
                        h0_hits += 1
        if h1_solid or no_floor or dropped_through or h0_hits > 0:
            reasons = []
            if h1_solid:
                reasons.append('trapped in hull-1 solid (droptofloor allsolid)')
            if no_floor:
                reasons.append('no solid floor support underneath (droptofloor fails)')
            if dropped_through:
                bz = round(float(base_z), 1) + 0.0
                fz = round(float(floor_z), 1) + 0.0
                drop_u = round(bz - fz, 1) + 0.0
                reasons.append(
                    f'drops through solid slab (authored base z={bz:g}'
                    f' -> landed floor z={fz:g}, {drop_u:g}u drop)'
                )
            if h0_hits > 0:
                reasons.append(f'clips hull-0 solid ({h0_hits}/27 box samples)')
            if thin_floor:
                reasons.append('rests on <1u hull-0 support (edge, bevel, or clip brush)')
            if drop_unknown:
                reasons.append('droptofloor trace exceeded clipnode depth limit (unknown)')
            issues.append(dict(
                classname=cl,
                origin=tuple(int(round(v)) for v in o),
                center=(round(cx, 1), round(cy, 1)),
                hull1_solid=h1_solid,
                no_floor=no_floor,
                dropped_through=dropped_through,
                thin_floor=thin_floor,
                hull0_hits=h0_hits,
                floor_z=None if floor_z is None else round(float(floor_z), 1),
                reasons=reasons,
            ))
        elif thin_floor or drop_unknown:
            note_reasons = []
            if thin_floor:
                note_reasons.append('rests on <1u hull-0 support (edge, bevel, or clip brush)')
            if drop_unknown:
                note_reasons.append('droptofloor trace exceeded clipnode depth limit (unknown)')
            notes.append(dict(
                classname=cl,
                origin=tuple(int(round(v)) for v in o),
                center=(round(cx, 1), round(cy, 1)),
                hull1_solid=False,
                no_floor=False,
                dropped_through=False,
                thin_floor=thin_floor,
                hull0_hits=0,
                floor_z=None if floor_z is None else round(float(floor_z), 1),
                reasons=note_reasons,
            ))
    return issues, notes


def _check_monsters_solid(B, roots, roots2, roots0):
    """Test every monster_* entity against compiled BSP hull-1 (32x32x56) or hull-2 (64x64x88)
    clipnode trees, matching Quake 1 SV_HullForEntity and walkmonster_start_go().

    Skips crucified zombies (spawnflags & 1). Checks:
      - walk monsters: droptofloor from (oz + 1u) down 256u in hull-1 or hull-2 (allsolid,
        no floor within 256u, slab drop-through, lava/slime at resting feet).
      - fly monsters (monster_wizard): hull-1 solid clearance and not in lava/slime.
      - swim monsters (monster_fish): hull-1 solid clearance and inside CONTENTS_WATER (-3).
      - boss monsters (monster_boss, monster_oldone): hull-2 solid clearance (exempt from lava/floor).
      - same-skill monster-vs-monster overlaps and monster-vs-start overlaps.
    """
    if getattr(B, 'is_q2', False) or roots2 is None:
        return [], 0
    issues = []
    root0 = int(roots0[0])
    active = []  # (idx, cl, ox, oy, base_z, half_xy, ent_h, smask)

    # Solid brush movers (func_door, func_plat, func_train, etc.) provide floor support for
    # walk monsters in QuakeC droptofloor(), even though they are excluded from static `roots`.
    path_corners = {
        (e.get('targetname') or '').strip(): origin(e)
        for e in B.ents
        if e.get('classname') == 'path_corner' and (e.get('targetname') or '').strip()
    }
    mover_floor_boxes = []  # (x0, y0, z0, x1, y1, z1)
    for e in B.ents:
        mcl = e.get('classname', '')
        if mcl not in ('func_door', 'func_door_secret', 'func_plat', 'func_train', 'func_bossgate', 'func_episodegate'):
            continue
        mi = model_index(e)
        if mi is None or mi <= 0 or mi >= len(B.models):
            continue
        bmn, bmx = B.model_bounds[mi]
        mo = origin(e)
        bx0_, by0_, bz0_ = float(bmn[0] + mo[0]), float(bmn[1] + mo[1]), float(bmn[2] + mo[2])
        bx1_, by1_, bz1_ = float(bmx[0] + mo[0]), float(bmx[1] + mo[1]), float(bmx[2] + mo[2])
        mover_floor_boxes.append((bx0_, by0_, bz0_, bx1_, by1_, bz1_))
        if mcl == 'func_train':
            pt = path_corners.get((e.get('target') or '').strip())
            if pt is not None:
                # QuakeC func_train_find: setorigin(self, targ.origin - self.mins)
                tx0, ty0, tz0 = float(pt[0]), float(pt[1]), float(pt[2])
                mover_floor_boxes.append((tx0, ty0, tz0, tx0 + (bx1_ - bx0_), ty0 + (by1_ - by0_), tz0 + (bz1_ - bz0_)))
        elif mcl == 'func_plat':
            ht_ = float(e.get('height', 0) or 0)
            travel_ = ht_ if ht_ > 0 else max(0.0, (bz1_ - bz0_) - 8.0)
            if travel_ > 0:
                mover_floor_boxes.append((bx0_, by0_, bz0_ - travel_, bx1_, by1_, bz1_ - travel_))
        elif mcl == 'func_door' and (int(float(e.get('spawnflags', 0) or 0)) & 1):
            ang_ = float(e.get('angle', 0) or 0)
            lip_ = float(e.get('lip', 8) or 8) or 8.0
            if ang_ == -1:
                vx_, vy_, vz_ = 0.0, 0.0, 1.0
            elif ang_ == -2:
                vx_, vy_, vz_ = 0.0, 0.0, -1.0
            else:
                rad_ = math.radians(ang_)
                vx_, vy_, vz_ = math.cos(rad_), math.sin(rad_), 0.0
            travel_ = abs(vx_) * (bx1_ - bx0_) + abs(vy_) * (by1_ - by0_) + abs(vz_) * (bz1_ - bz0_) - lip_
            if travel_ > 0:
                mover_floor_boxes.append((bx0_ + vx_ * travel_, by0_ + vy_ * travel_, bz0_ + vz_ * travel_,
                                          bx1_ + vx_ * travel_, by1_ + vy_ * travel_, bz1_ + vz_ * travel_))

    for idx, e in enumerate(B.ents):
        cl = e.get('classname', '')
        if not cl.startswith('monster_'):
            continue
        sf = int(float(e.get('spawnflags', 0) or 0))
        if cl == 'monster_zombie' and (sf & 1):
            continue  # SPAWN_CRUCIFIED: decorative static entity
        hull, half_xy, hull_h, ent_h, mtype = MONSTER_SPECS.get(cl, (1, 16, 56, 64, 'walk'))
        m_roots = roots2 if hull == 2 else roots
        o = origin(e)
        ox, oy, oz = float(o[0]), float(o[1]), float(o[2])
        base_z = oz - 24.0
        smask = (0 if (sf & 256) else 1) | (0 if (sf & 512) else 2) | (0 if (sf & 1024) else 4)
        active.append((idx, cl, ox, oy, base_z, half_xy, ent_h, smask))

        reasons = []
        hull_solid = False
        no_floor = False
        dropped_through = False
        floor_z = None

        if mtype == 'walk':
            mover_floor_z = None
            for mb in mover_floor_boxes:
                if (ox - half_xy < mb[3] + 1e-6 and ox + half_xy > mb[0] - 1e-6
                        and oy - half_xy < mb[4] + 1e-6 and oy + half_xy > mb[1] - 1e-6
                        and base_z - 256.0 <= mb[5] <= base_z + 1.5):
                    if mover_floor_z is None or mb[5] > mover_floor_z:
                        mover_floor_z = mb[5]
            drop_code, hit_z = _droptofloor1(
                m_roots, B.cplane, B.cchild, B.pn, B.pd, ox, oy, oz + 1.0, 256.0
            )
            if drop_code == 1:
                hull_solid = True
                reasons.append(f'stuck in hull-{hull} solid ({2 * half_xy}x{2 * half_xy}x{hull_h}, droptofloor allsolid)')
            elif drop_code == 0 and mover_floor_z is None:
                no_floor = True
                reasons.append(f'no solid hull-{hull} floor within 256u (droptofloor fails)')
            elif drop_code < 0:
                reasons.append('droptofloor trace exceeded clipnode depth limit')
            else:
                on_mover = False
                if drop_code == 0:
                    floor_z = mover_floor_z
                    on_mover = True
                else:
                    floor_z = hit_z - 24.0
                    if mover_floor_z is not None and mover_floor_z > floor_z:
                        floor_z = mover_floor_z
                        on_mover = True
                if not on_mover and floor_z < base_z - 0.5 and not _los_multi_exact(
                    roots0, B.nplane, B.nchild, B.lcont, B.pn, B.pd,
                    ox, oy, base_z + 2.0, ox, oy, floor_z + 2.0,
                ):
                    dropped_through = True
                    reasons.append(
                        f'drops through solid slab (authored z={base_z:g} -> landed z={floor_z:g})'
                    )
                cont = _leaf(root0, B.nplane, B.nchild, B.lcont, B.pn, B.pd, ox, oy, floor_z + 4.0)
                if cont in (-4, -5):
                    reasons.append('spawns in lava/slime')
        elif mtype == 'fly':
            if _solid1(m_roots, B.cplane, B.cchild, B.pn, B.pd, ox, oy, oz):
                hull_solid = True
                reasons.append(f'stuck in hull-{hull} solid ({2 * half_xy}x{2 * half_xy}x{hull_h})')
            cont = _leaf(root0, B.nplane, B.nchild, B.lcont, B.pn, B.pd, ox, oy, oz)
            if cont in (-4, -5):
                reasons.append('spawns in lava/slime')
        elif mtype == 'swim':
            if _solid1(m_roots, B.cplane, B.cchild, B.pn, B.pd, ox, oy, oz):
                hull_solid = True
                reasons.append(f'stuck in hull-{hull} solid ({2 * half_xy}x{2 * half_xy}x{hull_h})')
            cont = _leaf(root0, B.nplane, B.nchild, B.lcont, B.pn, B.pd, ox, oy, oz)
            if cont != -3:
                reasons.append('swim monster not in water')
        else:  # boss
            if _solid1(m_roots, B.cplane, B.cchild, B.pn, B.pd, ox, oy, oz):
                hull_solid = True
                reasons.append(f'stuck in hull-{hull} solid ({2 * half_xy}x{2 * half_xy}x{hull_h})')

        if reasons:
            issues.append(dict(
                classname=cl,
                origin=(int(round(ox)), int(round(oy)), int(round(oz))),
                hull=hull,
                hull_solid=hull_solid,
                no_floor=no_floor,
                dropped_through=dropped_through,
                floor_z=None if floor_z is None else round(float(floor_z), 1),
                reasons=reasons,
            ))

    # Same-skill monster-vs-monster overlaps
    for a_i in range(len(active)):
        idx1, cl1, x1, y1, z1, hxy1, eh1, sm1 = active[a_i]
        for b_i in range(a_i + 1, len(active)):
            idx2, cl2, x2, y2, z2, hxy2, eh2, sm2 = active[b_i]
            if not (sm1 & sm2):
                continue
            if (abs(x1 - x2) < hxy1 + hxy2 - 1e-6 and abs(y1 - y2) < hxy1 + hxy2 - 1e-6
                    and z1 < z2 + eh2 - 1e-6 and z2 < z1 + eh1 - 1e-6):
                issues.append(dict(
                    classname=cl1,
                    origin=(int(round(x1)), int(round(y1)), int(round(z1 + 24.0))),
                    hull=MONSTER_SPECS.get(cl1, (1,))[0],
                    hull_solid=False, no_floor=False, dropped_through=False, floor_z=None,
                    reasons=[f'overlaps {cl2} at ({int(round(x2))}, {int(round(y2))}, {int(round(z2 + 24.0))}) on shared skill'],
                ))

    # Monster-vs-start overlaps
    for e in B.ents:
        scl = e.get('classname', '')
        if scl not in ('info_player_start', 'info_player_start2', 'info_player_coop'):
            continue
        so = origin(e)
        sx, sy, sz = float(so[0]), float(so[1]), float(so[2]) - 24.0
        for idx1, cl1, x1, y1, z1, hxy1, eh1, sm1 in active:
            if sm1 == 0:
                continue
            if (abs(x1 - sx) < hxy1 + 16.0 - 1e-6 and abs(y1 - sy) < hxy1 + 16.0 - 1e-6
                    and z1 < sz + 56.0 - 1e-6 and sz < z1 + eh1 - 1e-6):
                issues.append(dict(
                    classname=cl1,
                    origin=(int(round(x1)), int(round(y1)), int(round(z1 + 24.0))),
                    hull=MONSTER_SPECS.get(cl1, (1,))[0],
                    hull_solid=False, no_floor=False, dropped_through=False, floor_z=None,
                    reasons=[f'overlaps {scl} at ({int(round(sx))}, {int(round(sy))}, {int(round(sz + 24.0))})'],
                ))

    return issues, len(active)


def _check_spawns_movers_and_hazards(B, spawn_ents, game, *, mode='arena'):
    """Check BSP player spawns against brush movers (closed/resting/swept AABBs and untargeted
    func_plat pit/shafts) and active MP trigger_hurt submodels.

    Static BSP `roots` omit runtime movers (and compile `func_plat` in its raised position), so
    `spawns_off_floor` alone cannot catch MP spawns buried inside lowered lifts, closed doors, or
    hurt triggers. In `--mode sp`, `_sp_resolve_spawn` already models skill-filtered initial doors
    and lethal `trigger_hurt` volumes, so this helper returns `[]` for `mode == 'sp'`.
    """
    if mode == 'sp' or not spawn_ents:
        return []
    is_q2 = bool(getattr(B, 'is_q2', False))
    hull_z = abs(float(game.standing_box.mins[2]))
    head = float(game.standing_box.height)
    spawn_head = head + (10.0 if is_q2 else 0.0)
    spread = 2.0 if is_q2 else 0.0

    # Index path_corner entities for func_train sweep computation
    pc_by_name = {}
    for e in B.ents:
        if e.get('classname') == 'path_corner':
            tn = (e.get('targetname') or '').strip()
            if tn:
                try:
                    pc_sf = int(float(e.get('spawnflags', 0) or 0))
                except ValueError:
                    pc_sf = 0
                pc_by_name[tn] = (origin(e), (e.get('target') or '').strip(), pc_sf)

    def _submodel_aabb(ent):
        mi = model_index(ent)
        if mi is None or mi <= 0 or mi >= len(B.models):
            return None
        bmn, bmx = B.model_bounds[mi]
        mo = origin(ent)
        return (
            float(bmn[0] + mo[0]), float(bmn[1] + mo[1]), float(bmn[2] + mo[2]),
            float(bmx[0] + mo[0]), float(bmx[1] + mo[1]), float(bmx[2] + mo[2]),
        )

    def _rot_sweep_aabb(box, pivot, axis, deg):
        bx0, by0, bz0, bx1, by1, bz1 = box
        px, py, pz = float(pivot[0]), float(pivot[1]), float(pivot[2])
        corners = [
            (cx - px, cy - py, cz - pz)
            for cx in (bx0, bx1) for cy in (by0, by1) for cz in (bz0, bz1)
        ]
        n_steps = max(2, int(math.ceil(abs(deg) / 15.0)) + 1)
        xs, ys, zs = [], [], []
        for step_i in range(n_steps):
            ang = math.radians(deg * step_i / (n_steps - 1))
            ca, sa = math.cos(ang), math.sin(ang)
            for rx, ry, rz in corners:
                if axis == 'x':
                    nx_, ny_, nz_ = rx, ry * ca - rz * sa, ry * sa + rz * ca
                elif axis == 'y':
                    nx_, ny_, nz_ = rx * ca + rz * sa, ry, -rx * sa + rz * ca
                else:
                    nx_, ny_, nz_ = rx * ca - ry * sa, rx * sa + ry * ca, rz
                xs.append(px + nx_)
                ys.append(py + ny_)
                zs.append(pz + nz_)
        return (min(xs), min(ys), min(zs), max(xs), max(ys), max(zs))

    mover_vols = []  # (label, sf, [(x0, y0, z0, x1, y1, z1), ...])
    hurt_vols = []   # (label, sf, dmg, (x0, y0, z0, x1, y1, z1))
    mover_classes = (
        'func_plat', 'func_door', 'func_door_secret', 'func_door_rotating',
        'func_train', 'func_episodegate', 'func_bossgate', 'func_button',
    )
    for eidx, e in enumerate(B.ents):
        mcl = e.get('classname', '')
        if mcl == 'trigger_hurt':
            box = _submodel_aabb(e)
            if box is None:
                continue
            try:
                sf = int(float(e.get('spawnflags', 0) or 0))
            except ValueError:
                sf = 0
            if is_q2 and (sf & Q2_TRIGGER_HURT_START_OFF):
                continue
            dmg = _parse_trigger_hurt_dmg(e.get('dmg'))
            if dmg <= 0.0:
                continue
            hurt_vols.append((f'trigger_hurt #{eidx}', sf, dmg, box))
            continue
        if mcl not in mover_classes:
            continue
        box = _submodel_aabb(e)
        if box is None:
            continue
        try:
            sf = int(float(e.get('spawnflags', 0) or 0))
        except ValueError:
            sf = 0
        bx0, by0, bz0, bx1, by1, bz1 = box
        sx, sy, sz = bx1 - bx0, by1 - by0, bz1 - bz0
        mi = model_index(e)
        label = f'{mcl} *{mi}'
        boxes = [box]

        if mcl == 'func_plat':
            try:
                h_raw = float(e.get('height', 0) or 0)
            except ValueError:
                h_raw = 0.0
            try:
                lip = float(e.get('lip', 0) or 0)
            except ValueError:
                lip = 0.0
            if lip == 0.0:
                lip = 8.0
            travel = h_raw if h_raw > 0 else max(0.0, (sz + spread) - lip)
            z_top = bz1 + (0.0 if (e.get('targetname') or '').strip() else head)
            boxes = [(bx0, by0, bz0 - travel, bx1, by1, z_top)]
        elif mcl in ('func_door', 'func_button'):
            try:
                ang = float(e.get('angle', 0) or 0)
            except ValueError:
                ang = 0.0
            try:
                lip = float(e.get('lip', 0) or 0)
            except ValueError:
                lip = 0.0
            if lip == 0.0:
                lip = 4.0 if mcl == 'func_button' else 8.0
            if ang == -1.0:
                vx, vy, vz = 0.0, 0.0, 1.0
            elif ang == -2.0:
                vx, vy, vz = 0.0, 0.0, -1.0
            else:
                rad = math.radians(ang)
                vx, vy, vz = math.cos(rad), math.sin(rad), 0.0
            travel = abs(vx) * (sx + spread) + abs(vy) * (sy + spread) + abs(vz) * (sz + spread) - lip
            if travel > 0:
                dx, dy, dz = vx * travel, vy * travel, vz * travel
                boxes = [(
                    min(bx0, bx0 + dx), min(by0, by0 + dy), min(bz0, bz0 + dz),
                    max(bx1, bx1 + dx), max(by1, by1 + dy), max(bz1, bz1 + dz),
                )]
        elif mcl == 'func_door_secret':
            try:
                ang = math.radians(float(e.get('angle', 0) or 0))
            except ValueError:
                ang = 0.0
            fx, fy = math.cos(ang), math.sin(ang)
            rx, ry = math.sin(ang), -math.cos(ang)
            sx_e, sy_e, sz_e = sx + spread, sy + spread, sz + spread
            if sf & 4:  # SECRET_1ST_DOWN
                try:
                    t_w = float(e.get('t_width', 0) or 0) if not is_q2 else 0.0
                except ValueError:
                    t_w = 0.0
                w1 = t_w if t_w > 0 else sz_e
                d1x, d1y, d1z = 0.0, 0.0, -w1
            else:
                side_s = -1.0 if (sf & 2) else 1.0  # SECRET_1ST_LEFT
                try:
                    t_w = float(e.get('t_width', 0) or 0) if not is_q2 else 0.0
                except ValueError:
                    t_w = 0.0
                w1 = t_w if t_w > 0 else (abs(rx * sx_e) + abs(ry * sy_e))
                d1x, d1y, d1z = side_s * w1 * rx, side_s * w1 * ry, 0.0
            try:
                t_l = float(e.get('t_length', 0) or 0) if not is_q2 else 0.0
            except ValueError:
                t_l = 0.0
            l2 = t_l if t_l > 0 else (abs(fx * sx_e) + abs(fy * sy_e))
            d2x, d2y, d2z = l2 * fx, l2 * fy, 0.0
            mx0, my0, mz0 = bx0 + d1x, by0 + d1y, bz0 + d1z
            mx1, my1, mz1 = bx1 + d1x, by1 + d1y, bz1 + d1z
            boxes = [
                (min(bx0, mx0), min(by0, my0), min(bz0, mz0), max(bx1, mx1), max(by1, my1), max(bz1, mz1)),
                (min(mx0, mx0 + d2x), min(my0, my0 + d2y), min(mz0, mz0 + d2z),
                 max(mx1, mx1 + d2x), max(my1, my1 + d2y), max(mz1, mz1 + d2z)),
            ]
        elif mcl == 'func_door_rotating':
            rot_axis = 'x' if (sf & 64) else ('y' if (sf & 128) else 'z')
            try:
                dist_deg = float(e.get('distance', 90) or 90)
            except ValueError:
                dist_deg = 90.0
            rot_deg = (-dist_deg) if (sf & 2) else dist_deg
            boxes = [_rot_sweep_aabb(box, origin(e), rot_axis, rot_deg)]
        elif mcl == 'func_train':
            t0 = (e.get('target') or '').strip()
            chain = []
            seen = set()
            cur = t0
            while cur and cur not in seen:
                seen.add(cur)
                pc = pc_by_name.get(cur)
                if pc is None:
                    break
                po, nxt, pc_sf = pc
                chain.append((po, pc_sf))
                if nxt and nxt in seen:
                    p_close = pc_by_name.get(nxt)
                    if p_close is not None:
                        chain.append((p_close[0], p_close[2]))
                    break
                cur = nxt
            for wi in range(len(chain) - 1):
                (ax, ay, az), _sf_a = chain[wi]
                (bx, by, bz), sf_b = chain[wi + 1]
                if sf_b & 1:  # PATH_CORNER_TELEPORT
                    boxes.append((float(ax), float(ay), float(az), float(ax) + sx, float(ay) + sy, float(az) + sz))
                    boxes.append((float(bx), float(by), float(bz), float(bx) + sx, float(by) + sy, float(bz) + sz))
                else:
                    boxes.append((
                        min(float(ax), float(bx)), min(float(ay), float(by)), min(float(az), float(bz)),
                        max(float(ax), float(bx)) + sx, max(float(ay), float(by)) + sy, max(float(az), float(bz)) + sz,
                    ))
            if len(chain) == 1:
                (ax, ay, az), _ = chain[0]
                boxes.append((float(ax), float(ay), float(az), float(ax) + sx, float(ay) + sy, float(az) + sz))

        mover_vols.append((label, sf, boxes))

    if not mover_vols and not hurt_vols:
        return []

    dm_classes = frozenset({
        'info_player_deathmatch', 'info_player_team1', 'info_player_team2',
        'info_player_team1_deathmatch', 'info_player_team2_deathmatch',
    })
    eps = 1e-3
    zpad = SP_TRIGGER_HURT_Z_PAD + eps
    issues = []
    for se in spawn_ents:
        scl = se.get('classname', '')
        o = origin(se)
        ox, oy, oz = float(o[0]), float(o[1]), float(o[2])
        feet_z = oz - hull_z
        is_dm_sp = scl in dm_classes
        # Only Q2 info_player_deathmatch spawns a 64x64 dmspot pad; SP_info_player_team1/2 do not.
        has_dmspot = is_q2 and scl == 'info_player_deathmatch'
        reasons = []
        for label, msf, mboxes in mover_vols:
            if is_dm_sp and (msf & SPAWNFLAG_NOT_DEATHMATCH):
                continue
            if not is_dm_sp and (msf & 1792) == 1792:
                continue
            hull_hit = False
            pad_hit = False
            for mb in mboxes:
                if (mb[0] + eps < ox + 16.0 and ox - 16.0 < mb[3] - eps
                        and mb[1] + eps < oy + 16.0 and oy - 16.0 < mb[4] - eps
                        and mb[2] + eps < feet_z + spawn_head and feet_z + eps < mb[5]):
                    hull_hit = True
                    break
                if (has_dmspot
                        and mb[0] + eps < ox + 32.0 and ox - 32.0 < mb[3] - eps
                        and mb[1] + eps < oy + 32.0 and oy - 32.0 < mb[4] - eps
                        and mb[2] + eps < feet_z + 8.0 and feet_z + eps < mb[5]):
                    pad_hit = True
            if hull_hit:
                reasons.append(f'player hull overlaps {label} rest/swept volume')
            elif pad_hit:
                reasons.append(f'64x64 Q2 dmspot pad overlaps {label} rest/swept volume')
        for hlabel, hsf, hdmg, hb in hurt_vols:
            if is_dm_sp and (hsf & SPAWNFLAG_NOT_DEATHMATCH):
                continue
            if not is_dm_sp and (hsf & 1792) == 1792:
                continue
            if (hb[0] + eps < ox + 16.0 and ox - 16.0 < hb[3] - eps
                    and hb[1] + eps < oy + 16.0 and oy - 16.0 < hb[4] - eps
                    and hb[2] - zpad < feet_z + spawn_head and feet_z < hb[5] + zpad):
                reasons.append(f'overlaps {hlabel} (dmg={hdmg:g})')
        if reasons:
            issues.append(dict(
                classname=scl,
                origin=(int(round(ox)), int(round(oy)), int(round(oz))),
                reasons=reasons,
            ))
    return issues


def _check_bsp_sp_wiring(B):
    """Standalone BSP entity target/targetname lint matching template/_core.py wiring_warnings()."""
    warns = []
    defined = defaultdict(list)     # targetname -> [classname, ...]
    targeted_by = defaultdict(list) # target -> [classname, ...]
    killed_by = defaultdict(list)   # killtarget -> [classname, ...]
    for eidx, e in enumerate(B.ents):
        cl = e.get('classname', '')
        tn = (e.get('targetname') or '').strip()
        tg = (e.get('target') or '').strip()
        kt = (e.get('killtarget') or '').strip()
        if tn:
            defined[tn].append(cl)
        if tg:
            targeted_by[tg].append(cl)
        if kt:
            killed_by[kt].append(cl)
        if tg and kt:
            warns.append(
                f"{cl} #{eidx} sets both target={tg!r} and killtarget={kt!r} "
                f"(vanilla QuakeC SUB_UseTargets returns after killtarget, so target never fires)"
            )
        if cl == 'monster_boss' and not tn:
            warns.append('monster_boss has no targetname (boss_awake only runs when triggered)')

    for tg, srcs in sorted(targeted_by.items()):
        if tg not in defined:
            warns.append(f"dangling target {tg!r} (referenced by {', '.join(sorted(set(srcs)))})")
        else:
            recips = defined[tg]
            if all(r in SP_NO_USE_CLASSES or r.startswith(('item_', 'weapon_')) for r in recips):
                warns.append(
                    f"target {tg!r} only hits entity with no .use handler ({', '.join(sorted(set(recips)))}; use killtarget= to remove)"
                )
    for kt, srcs in sorted(killed_by.items()):
        if kt not in defined:
            warns.append(f"dangling killtarget {kt!r} (referenced by {', '.join(sorted(set(srcs)))})")
    all_refs = set(targeted_by.keys()) | set(killed_by.keys())
    for tn, recips in sorted(defined.items()):
        if tn not in all_refs:
            warns.append(f"unreferenced targetname {tn!r} on {', '.join(sorted(set(recips)))}")
    return warns


def _load_map_json(bsp_path, map_json=None):
    """Load companion generator JSON dict, if available.

    `map_json` may be:
      - False: skip companion JSON lookup
      - dict: already-parsed generator JSON
      - str / os.PathLike: explicit path to generator JSON
      - None: auto-load sibling `<stem>.json` beside `bsp_path` if present and a JSON dict
    """
    if map_json is False:
        return None
    if isinstance(map_json, dict):
        return map_json
    if map_json is not None:
        with open(map_json, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    cand = os.path.splitext(str(bsp_path))[0] + '.json'
    if not os.path.isfile(cand):
        return None
    try:
        with open(cand, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _load_map_pushes(bsp_path, map_json=None):
    """Load intended push-pad entries from generator JSON (`pushes`), if available."""
    data = _load_map_json(bsp_path, map_json=map_json)
    if not data:
        return None
    pushes = data.get('pushes')
    return pushes if isinstance(pushes, list) else None


def _stair_walk_dist(walk_adj, sources, targets):
    """Multi-source Dijkstra shortest walk distance from any source node to any target node."""
    if not sources or not targets:
        return None
    target_set = set(targets)
    dist = {}
    h = []
    for s in sources:
        if s in target_set:
            return 0.0
        if s not in dist:
            dist[s] = 0.0
            h.append((0.0, s))
    heapq.heapify(h)
    while h:
        d, u = heapq.heappop(h)
        if d > dist.get(u, 1e18):
            continue
        if u in target_set:
            return d
        for v, c in walk_adj[u]:
            nd = d + c
            if nd < dist.get(v, 1e18):
                dist[v] = nd
                heapq.heappush(h, (nd, v))
    return None


def _check_stairs(G, json_stairs):
    """Walk each recorded stair in generator JSON `stairs` from foot to top step and back on
    walk-only edges of the player-hull floor graph.

    Returns (blocked, checked_count). A stair is flagged when its foot or top step has no
    walkable player-hull floor at the expected height, when no walk path connects them in either
    direction, or when the shortest walk exceeds 2 * (stair_length + 64).
    """
    if not json_stairs:
        return [], 0
    x0, y0, nx, ny = G['x0'], G['y0'], G['nx'], G['ny']
    colof, nid, cxy = G['colof'], G['nid'], G['cxy']
    walk_adj = [[(m, c) for m, c, k in G['adj'][u] if k == 'walk'] for u in range(G['N'])]

    def _rect_nodes_at_z(rx0, ry0, rx1, ry1, z_target, tol=4.0):
        i0 = max(0, int(math.floor((rx0 - x0) / C)))
        i1 = min(nx - 1, int(math.ceil((rx1 - x0) / C)))
        j0 = max(0, int(math.floor((ry0 - y0) / C)))
        j1 = min(ny - 1, int(math.ceil((ry1 - y0) / C)))
        out = []
        for gi in range(i0, i1 + 1):
            for gj in range(j0, j1 + 1):
                fl = colof.get((gi, gj))
                if not fl:
                    continue
                cx, cy = cxy(gi, gj)
                if rx0 <= cx <= rx1 and ry0 <= cy <= ry1:
                    for k, f in enumerate(fl):
                        if abs(f - z_target) <= tol:
                            out.append(nid[(gi, gj, k)])
        return out

    blocked = []
    checked = 0
    for entry in json_stairs:
        if not isinstance(entry, (list, tuple)) or len(entry) < 4:
            continue
        r = entry[0]
        if not isinstance(r, (list, tuple)) or len(r) != 4:
            continue
        axis = entry[1]
        if axis not in ('x', 'y'):
            continue
        x0s, y0s, x1s, y1s = map(float, r)
        z_from, z_to = float(entry[2]), float(entry[3])
        rev = bool(entry[4]) if len(entry) >= 5 else False
        run = float(entry[5]) if len(entry) >= 6 else 32.0
        stair_len = (x1s - x0s) if axis == 'x' else (y1s - y0s)
        if stair_len <= 0.0 or z_to <= z_from or run <= 0.0:
            continue
        checked += 1
        max_dist = 2.0 * (stair_len + 64.0)
        top_span = min(stair_len, max(run, 32.0))
        if axis == 'x':
            foot_rect = (x1s, y0s, x1s + 32.0, y1s) if rev else (x0s - 32.0, y0s, x0s, y1s)
            step1_rect = (x1s - run, y0s, x1s + 32.0, y1s) if rev else (x0s - 32.0, y0s, x0s + run, y1s)
            top_rect = (x0s, y0s, x0s + top_span, y1s) if rev else (x1s - top_span, y0s, x1s, y1s)
        else:
            foot_rect = (x0s, y1s, x1s, y1s + 32.0) if rev else (x0s, y0s - 32.0, x1s, y0s)
            step1_rect = (x0s, y1s - run, x1s, y1s + 32.0) if rev else (x0s, y0s - 32.0, x1s, y0s + run)
            top_rect = (x0s, y0s, x1s, y0s + top_span) if rev else (x0s, y1s - top_span, x1s, y1s)
        foot_nodes = _rect_nodes_at_z(*foot_rect, z_from)
        if not foot_nodes and z_from + 16.0 < z_to:
            # Side-entered stairs with a 32-deep foot against a wall or opposing stair cannot fit a
            # 32-wide hull center at z_from in foot_rect; start from step 1 (z_from + 16), which
            # still catches blocked step 1 -> step 2 transitions.
            foot_nodes = _rect_nodes_at_z(*step1_rect, z_from + 16.0)
        top_nodes = _rect_nodes_at_z(*top_rect, z_to)
        up_dist = _stair_walk_dist(walk_adj, foot_nodes, top_nodes)
        down_dist = _stair_walk_dist(walk_adj, top_nodes, foot_nodes)
        reasons = []
        if not foot_nodes:
            reasons.append(f'no walkable floor at foot (z={z_from:g})')
        if not top_nodes:
            reasons.append(f'no walkable floor at top step (z={z_to:g})')
        if foot_nodes and top_nodes:
            if up_dist is None:
                reasons.append('no walk path foot -> top')
            elif up_dist > max_dist:
                reasons.append(f'foot -> top {up_dist:.0f}u detour (limit {max_dist:g}u)')
            if down_dist is None:
                reasons.append('no walk path top -> foot')
            elif down_dist > max_dist:
                reasons.append(f'top -> foot {down_dist:.0f}u detour (limit {max_dist:g}u)')
        if reasons:
            blocked.append(dict(
                rect=(round(x0s, 1) + 0.0, round(y0s, 1) + 0.0, round(x1s, 1) + 0.0, round(y1s, 1) + 0.0),
                axis=axis,
                z_from=round(z_from, 1) + 0.0,
                z_to=round(z_to, 1) + 0.0,
                rev=rev,
                run=round(run, 1) + 0.0,
                length=round(stair_len, 1) + 0.0,
                max_dist=round(max_dist, 1) + 0.0,
                up_dist=None if up_dist is None else round(up_dist, 1) + 0.0,
                down_dist=None if down_dist is None else round(down_dist, 1) + 0.0,
                reason='; '.join(reasons),
            ))
    return blocked, checked


def _check_ramps(G, json_ramps):
    """Walk each recorded axial ramp in generator JSON `ramps` from foot to head landing and back
    on walk-only edges of the player-hull floor graph.

    Returns (blocked, checked_count). A ramp is flagged when its foot or head landing has no
    walkable player-hull floor at the expected height, when no walk path connects them in either
    direction, or when the shortest walk exceeds 2 * (ramp_length + 64).
    """
    if not json_ramps:
        return [], 0
    x0, y0, nx, ny = G['x0'], G['y0'], G['nx'], G['ny']
    colof, nid, cxy = G['colof'], G['nid'], G['cxy']
    B = G['bsp']
    game = getattr(B, 'game', _GAME)
    step_f = float(game.step_height)
    walk_adj = [[(m, c) for m, c, k in G['adj'][u] if k == 'walk'] for u in range(G['N'])]

    def _rect_nodes_in_z(rx0, ry0, rx1, ry1, z_lo, z_hi):
        i0 = max(0, int(math.floor((rx0 - x0) / C)))
        i1 = min(nx - 1, int(math.ceil((rx1 - x0) / C)))
        j0 = max(0, int(math.floor((ry0 - y0) / C)))
        j1 = min(ny - 1, int(math.ceil((ry1 - y0) / C)))
        out = []
        for gi in range(i0, i1 + 1):
            for gj in range(j0, j1 + 1):
                fl = colof.get((gi, gj))
                if not fl:
                    continue
                cx, cy = cxy(gi, gj)
                if rx0 <= cx <= rx1 and ry0 <= cy <= ry1:
                    for k, f in enumerate(fl):
                        if z_lo <= f <= z_hi:
                            out.append(nid[(gi, gj, k)])
        return out

    blocked = []
    checked = 0
    for entry in json_ramps:
        if not isinstance(entry, (list, tuple)) or len(entry) < 5:
            continue
        r = entry[0]
        if not isinstance(r, (list, tuple)) or len(r) != 4:
            continue
        axis = entry[1]
        if axis not in ('x', 'y'):
            continue
        sg = float(entry[2])
        if sg == 0.0:
            continue
        x0r, y0r, x1r, y1r = map(float, r)
        z0, z1 = float(entry[3]), float(entry[4])
        ramp_len = (x1r - x0r) if axis == 'x' else (y1r - y0r)
        if ramp_len <= 0.0 or z1 <= z0:
            continue
        checked += 1
        rev = sg < 0.0
        max_dist = 2.0 * (ramp_len + 64.0)
        top_in = min(ramp_len, 32.0)
        if axis == 'x':
            foot_rect = (x1r, y0r, x1r + 32.0, y1r) if rev else (x0r - 32.0, y0r, x0r, y1r)
            head_rect = (x0r - 32.0, y0r, x0r + top_in, y1r) if rev else (x1r - top_in, y0r, x1r + 32.0, y1r)
        else:
            foot_rect = (x0r, y1r, x1r, y1r + 32.0) if rev else (x0r, y0r - 32.0, x1r, y0r)
            head_rect = (x0r, y0r - 32.0, x1r, y0r + top_in) if rev else (x0r, y1r - top_in, x1r, y1r + 32.0)
        foot_nodes = _rect_nodes_in_z(*foot_rect, z0 - 4.0, z0 + 4.0)
        if not foot_nodes:
            # Side-entered steep ramp with a 32-deep foot against a wall: hull centers inside
            # foot_rect may overlap the ramp mouth slightly (z0 .. z0 + STEP).
            foot_nodes = _rect_nodes_in_z(*foot_rect, z0 - 4.0, min(z1, z0 + step_f))
        head_nodes = _rect_nodes_in_z(*head_rect, z1 - 4.0, z1 + 4.0)
        up_dist = _stair_walk_dist(walk_adj, foot_nodes, head_nodes)
        down_dist = _stair_walk_dist(walk_adj, head_nodes, foot_nodes)
        reasons = []
        if not foot_nodes:
            reasons.append(f'no walkable floor at foot (z={z0:g})')
        if not head_nodes:
            reasons.append(f'no walkable floor at top (z={z1:g})')
        if foot_nodes and head_nodes:
            if up_dist is None:
                reasons.append('no walk path foot -> top')
            elif up_dist > max_dist:
                reasons.append(f'foot -> top {up_dist:.0f}u detour (limit {max_dist:g}u)')
            if down_dist is None:
                reasons.append('no walk path top -> foot')
            elif down_dist > max_dist:
                reasons.append(f'top -> foot {down_dist:.0f}u detour (limit {max_dist:g}u)')
        if reasons:
            blocked.append(dict(
                rect=(round(x0r, 1) + 0.0, round(y0r, 1) + 0.0, round(x1r, 1) + 0.0, round(y1r, 1) + 0.0),
                axis=axis,
                dir=(-1 if rev else 1),
                z_from=round(z0, 1) + 0.0,
                z_to=round(z1, 1) + 0.0,
                length=round(ramp_len, 1) + 0.0,
                max_dist=round(max_dist, 1) + 0.0,
                up_dist=None if up_dist is None else round(up_dist, 1) + 0.0,
                down_dist=None if down_dist is None else round(down_dist, 1) + 0.0,
                reason='; '.join(reasons),
            ))
    return blocked, checked


def _check_diag_ramps(G, json_diag_ramps):
    """Verify continuous head & foot floor support and walk-only continuity for each `diag_ramp`
    recorded in companion JSON `diag_ramps`.

    Returns (issues, checked_count). For each ramp (ax0, ay0, ax1, ay1, width, z0, z1, ...):
      1. Hull-0 continuous edge support & player headroom across the walkable span
         u in [-(width/2 - 16), +(width/2 - 16)] just outside the foot (t = -6, z0) and head
         (t = L + 6, z1). When `apron` (tuple index 10) covers an end, checks 6u outside the
         apron's two axis-aligned outer legs instead (requiring at least one leg to be clean)
         so an apron cannot mask a gap between the apron and the deck. Solid obstructions always
         fail; unsupported jump-gaps fail unless `gap_ok=True` (tuple index 9).
      2. Walk-only (`k == 'walk'`, excluding running-jump `'gap'`, `'jump'`, and `'drop'` edges)
         shortest-path connectivity between the foot landing strip (t in [-40, -16] at z0 +/- STEP,
         or [16..40] outside the foot apron's outer legs) and head landing strip (t in [L + 16, L + 40]
         at z1 +/- STEP, or [16..40] outside the head apron's outer legs — strictly outside the 16u
         player-hull overhang of the ramp/apron itself) in both directions, unless `gap_ok=True`.
    """
    if not json_diag_ramps:
        return [], 0
    B = G['bsp']
    game = getattr(B, 'game', _GAME)
    step_f = float(game.step_height)
    head_f = float(game.standing_height)
    hull_half = float(game.standing_box.width / 2.0)
    roots0 = G['roots0']
    S0 = G.get('S0')
    if S0 is None:
        if getattr(B, 'is_q2', False):
            S0 = lambda x, y, z: _q2_point_mask_solid(B.tracer, x, y, z)
        else:
            S0 = lambda x, y, z: _solid0(roots0, B.nplane, B.nchild, B.lcont, B.pn, B.pd, x, y, z)
    x0, y0, nx, ny = G['x0'], G['y0'], G['nx'], G['ny']
    colof, nid, cxy = G['colof'], G['nid'], G['cxy']
    walk_adj = [[(m, c) for m, c, k in G['adj'][u] if k == 'walk'] for u in range(G['N'])]

    def _strip_nodes(ax0, ay0, fx, fy, lx, ly, hw, t0, t1, z_target, tol=step_f):
        corners = [
            (ax0 + fx * t0 - lx * hw, ay0 + fy * t0 - ly * hw),
            (ax0 + fx * t1 - lx * hw, ay0 + fy * t1 - ly * hw),
            (ax0 + fx * t1 + lx * hw, ay0 + fy * t1 + ly * hw),
            (ax0 + fx * t0 + lx * hw, ay0 + fy * t0 + ly * hw),
        ]
        xs = [p[0] for p in corners]
        ys = [p[1] for p in corners]
        i0 = max(0, int(math.floor((min(xs) - x0) / C)))
        i1 = min(nx - 1, int(math.ceil((max(xs) - x0) / C)))
        j0 = max(0, int(math.floor((min(ys) - y0) / C)))
        j1 = min(ny - 1, int(math.ceil((max(ys) - y0) / C)))
        out = []
        for gi in range(i0, i1 + 1):
            for gj in range(j0, j1 + 1):
                fl = colof.get((gi, gj))
                if not fl:
                    continue
                cx, cy = cxy(gi, gj)
                tc = (cx - ax0) * fx + (cy - ay0) * fy
                uc = (cx - ax0) * lx + (cy - ay0) * ly
                if t0 - 1e-6 <= tc <= t1 + 1e-6 and -hw - 1e-6 <= uc <= hw + 1e-6:
                    for k, f in enumerate(fl):
                        if abs(f - z_target) <= tol:
                            out.append(nid[(gi, gj, k)])
        return out

    def _rect_nodes(rx0, ry0, rx1, ry1, z_target, tol=step_f):
        i0 = max(0, int(math.floor((rx0 - x0) / C)))
        i1 = min(nx - 1, int(math.ceil((rx1 - x0) / C)))
        j0 = max(0, int(math.floor((ry0 - y0) / C)))
        j1 = min(ny - 1, int(math.ceil((ry1 - y0) / C)))
        out = []
        for gi in range(i0, i1 + 1):
            for gj in range(j0, j1 + 1):
                fl = colof.get((gi, gj))
                if not fl:
                    continue
                cx, cy = cxy(gi, gj)
                if rx0 - 1e-6 <= cx <= rx1 + 1e-6 and ry0 - 1e-6 <= cy <= ry1 + 1e-6:
                    for k, f in enumerate(fl):
                        if abs(f - z_target) <= tol:
                            out.append(nid[(gi, gj, k)])
        return out

    def _apron_legs(ex, ey, ox, oy, lx, ly, hw):
        p_a = (ex - lx * hw, ey - ly * hw)
        p_b = (ex + lx * hw, ey + ly * hw)
        x_lo, x_hi = min(p_a[0], p_b[0]), max(p_a[0], p_b[0])
        y_lo, y_hi = min(p_a[1], p_b[1]), max(p_a[1], p_b[1])
        sx = 1.0 if ox > 0 else -1.0
        sy = 1.0 if oy > 0 else -1.0
        cx_edge = x_hi if sx > 0 else x_lo
        cy_edge = y_hi if sy > 0 else y_lo
        return (
            ('x', cx_edge, sx, y_lo, y_hi),
            ('y', cy_edge, sy, x_lo, x_hi),
        )

    head_probes = (step_f + 2.0, 0.5 * (step_f + head_f), head_f - 2.0)
    sup_probes = (2.0, 0.5 * (2.0 + step_f), step_f)

    def _sample_edge_support(pts, ze):
        gap_n = blk_n = 0
        for px, py in pts:
            blocked = any(S0(px, py, ze + dz) for dz in head_probes)
            if blocked:
                blk_n += 1
                continue
            supported = any(S0(px, py, ze - dz) for dz in sup_probes)
            if not supported:
                gap_n += 1
        return blk_n, gap_n

    issues = []
    checked = 0
    for entry in json_diag_ramps:
        if not isinstance(entry, (list, tuple)) or len(entry) < 7:
            continue
        ax0, ay0, ax1, ay1, width, z0, z1 = map(float, entry[:7])
        gap_ok = bool(entry[9]) if len(entry) >= 10 else False
        apron = entry[10] if len(entry) >= 11 else None
        dx, dy = ax1 - ax0, ay1 - ay0
        L = math.hypot(dx, dy)
        if L <= 1e-6 or width <= 0.0:
            continue
        checked += 1
        fx, fy = dx / L, dy / L
        lx, ly = -fy, fx
        hw = width / 2.0
        non_axial = abs(fx) > 1e-6 and abs(fy) > 1e-6
        apron_foot = apron in (True, 'foot', 'both') and non_axial
        apron_head = apron in (True, 'head', 'both') and non_axial
        span = max(0.0, hw - hull_half)
        n_s = max(3, int(round(2.0 * span / 16.0)) + 1) if span > 0.0 else 1
        us = [0.0] if n_s == 1 else [-span + 2.0 * span * k / (n_s - 1) for k in range(n_s)]
        reasons = []
        end_specs = (
            ('foot', -6.0, z0, apron_foot, ax0, ay0, -fx, -fy),
            ('head', L + 6.0, z1, apron_head, ax1, ay1, fx, fy),
        )
        for end_name, t_s, ze, has_apron, ex, ey, ox, oy in end_specs:
            if not has_apron:
                pts = [(ax0 + fx * t_s + lx * u, ay0 + fy * t_s + ly * u) for u in us]
                blk_n, gap_n = _sample_edge_support(pts, ze)
                if blk_n:
                    reasons.append(f'{end_name} blocked at z={ze:g} ({blk_n}/{n_s} samples)')
                if gap_n and not gap_ok:
                    reasons.append(f'{end_name} unsupported/gap at z={ze:g} ({gap_n}/{n_s} samples)')
            else:
                leg_clean = False
                leg_errs = []
                for axis, edge_c, sgn, s_lo, s_hi in _apron_legs(ex, ey, ox, oy, lx, ly, hw):
                    pad = min(16.0, 0.25 * (s_hi - s_lo))
                    lo_s, hi_s = s_lo + pad, s_hi - pad
                    n_l = max(3, int(round((hi_s - lo_s) / 16.0)) + 1) if hi_s > lo_s else 1
                    vals = [0.5 * (s_lo + s_hi)] if n_l == 1 else [lo_s + (hi_s - lo_s) * k / (n_l - 1) for k in range(n_l)]
                    if axis == 'x':
                        pts = [(edge_c + sgn * 6.0, v) for v in vals]
                    else:
                        pts = [(v, edge_c + sgn * 6.0) for v in vals]
                    blk_n, gap_n = _sample_edge_support(pts, ze)
                    if blk_n == 0 and (gap_n == 0 or gap_ok):
                        leg_clean = True
                        break
                    parts = []
                    if blk_n:
                        parts.append(f'blocked {blk_n}/{n_l}')
                    if gap_n and not gap_ok:
                        parts.append(f'gap {gap_n}/{n_l}')
                    leg_errs.append(f'{axis}-leg ' + '+'.join(parts))
                if not leg_clean:
                    reasons.append(
                        f'{end_name} apron legs unsupported/blocked at z={ze:g} (' + '; '.join(leg_errs) + ')'
                    )

        up_dist = down_dist = None
        apron_extra = (0.5 * width if apron_foot else 0.0) + (0.5 * width if apron_head else 0.0)
        max_dist = 2.0 * (L + 64.0 + apron_extra)
        if not gap_ok:
            # Sample strictly beyond the 16u hull-1 overhang of the ramp (or apron outer legs) so
            # a node overhanging the ramp/apron edge cannot mask a jump-gap to the landing deck.
            def _apron_landing_nodes(ex, ey, ox, oy, ze):
                nodes_out = []
                for axis, edge_c, sgn, s_lo, s_hi in _apron_legs(ex, ey, ox, oy, lx, ly, hw):
                    if axis == 'x':
                        rx0, rx1 = (edge_c + 16.0, edge_c + 40.0) if sgn > 0 else (edge_c - 40.0, edge_c - 16.0)
                        nodes_out.extend(_rect_nodes(rx0, s_lo, rx1, s_hi, ze))
                    else:
                        ry0, ry1 = (edge_c + 16.0, edge_c + 40.0) if sgn > 0 else (edge_c - 40.0, edge_c - 16.0)
                        nodes_out.extend(_rect_nodes(s_lo, ry0, s_hi, ry1, ze))
                return list(dict.fromkeys(nodes_out))

            foot_nodes = (
                _apron_landing_nodes(ax0, ay0, -fx, -fy, z0)
                if apron_foot else _strip_nodes(ax0, ay0, fx, fy, lx, ly, hw, -40.0, -16.0, z0)
            )
            head_nodes = (
                _apron_landing_nodes(ax1, ay1, fx, fy, z1)
                if apron_head else _strip_nodes(ax0, ay0, fx, fy, lx, ly, hw, L + 16.0, L + 40.0, z1)
            )
            if not foot_nodes:
                reasons.append(f'no walkable floor at foot (z={z0:g})')
            if not head_nodes:
                reasons.append(f'no walkable floor at head (z={z1:g})')
            if foot_nodes and head_nodes:
                up_dist = _stair_walk_dist(walk_adj, foot_nodes, head_nodes)
                down_dist = _stair_walk_dist(walk_adj, head_nodes, foot_nodes)
                if up_dist is None:
                    reasons.append('no walk path foot -> head (gap/jump required)')
                elif up_dist > max_dist:
                    reasons.append(f'foot -> head {up_dist:.0f}u detour (limit {max_dist:g}u)')
                if down_dist is None:
                    reasons.append('no walk path head -> foot (gap/jump required)')
                elif down_dist > max_dist:
                    reasons.append(f'head -> foot {down_dist:.0f}u detour (limit {max_dist:g}u)')

        if reasons:
            issues.append(dict(
                start=(round(ax0, 1) + 0.0, round(ay0, 1) + 0.0),
                end=(round(ax1, 1) + 0.0, round(ay1, 1) + 0.0),
                width=round(width, 1) + 0.0,
                z0=round(z0, 1) + 0.0,
                z1=round(z1, 1) + 0.0,
                length=round(L, 1) + 0.0,
                gap_ok=gap_ok,
                apron=apron,
                max_dist=round(max_dist, 1) + 0.0,
                up_dist=None if up_dist is None else round(up_dist, 1) + 0.0,
                down_dist=None if down_dist is None else round(down_dist, 1) + 0.0,
                reason='; '.join(reasons),
            ))
    return issues, checked


def _check_push_pads(pad_specs, json_pushes, max_xy=PAD_MISS_XY, max_z=PAD_MISS_Z, *, warnings_out=None):
    """Compare each push pad's simulated landing against the intended destination in JSON `pushes`.

    Returns (misses, checked_count). A miss is reported when:
      - no BSP trigger_push matches the JSON pad box,
      - the simulated launch had no walkable landing,
      - the landing is more than `max_xy` (64u) away horizontally, or
      - the landing floor differs from intended `dz` by more than `max_z` (18u = STEP).

    Pads intentionally inactive in non-SP mode (`PUSH_ONCE` / `NOT_DEATHMATCH`) are recorded
    with `skipped=True` as advisory notes and excluded from `checked_count`.
    """
    if not json_pushes:
        return [], 0

    def _dest_only(spec, dx, dy, dz):
        """True when an upper brush of a push chain can only be entered from its destination's side."""
        starts = spec.get('start_positions') or ()
        if not starts or abs(starts[0][2] - dz) > max_z:
            return False
        cx_s, cy_s = spec['center']
        mn_s, mx_s = spec['mn'], spec['mx']
        # Standalone fans, wall vents, and wind tunnels have no push brush below them in the same
        # shaft: their direct launch counts.
        if not spec.get('shaft_below'):
            return False
        dx_c, dy_c = dx - cx_s, dy - cy_s
        if math.hypot(dx_c, dy_c) <= 1.0:
            return all(math.hypot(sx_ - dx, sy_ - dy) <= max_xy for sx_, sy_, _ in starts)
        return (
            all((sx_ - cx_s) * dx_c + (sy_ - cy_s) * dy_c > 1e-3 for sx_, sy_, _ in starts)
            # An angled push onto a straight ledge: the ledge is still all on one side of the brush.
            or (abs(dx_c) >= 0.5 * abs(dy_c) and all((sx_ - cx_s) * dx_c > 1e-3 for sx_, _, _ in starts))
            or (abs(dy_c) >= 0.5 * abs(dx_c) and all((sy_ - cy_s) * dy_c > 1e-3 for _, sy_, _ in starts))
            or (
                all(not (mn_s[0] <= sx_ <= mx_s[0] and mn_s[1] <= sy_ <= mx_s[1]) for sx_, sy_, _ in starts)
                and any(math.hypot(sx_ - dx, sy_ - dy) <= max_xy for sx_, sy_, _ in starts)
            )
        )

    misses = []
    used = set()
    checked = 0
    for entry in json_pushes:
        if not isinstance(entry, (list, tuple)) or len(entry) < 5:
            continue
        r = entry[0]
        if not isinstance(r, (list, tuple)) or len(r) != 4:
            continue
        checked += 1
        z = float(entry[1])
        z1_opt = float(entry[6]) if (len(entry) >= 7 and entry[6] is not None) else None
        dx, dy, dz = float(entry[2]), float(entry[3]), float(entry[4])
        jcx = (float(r[0]) + float(r[2])) / 2.0
        jcy = (float(r[1]) + float(r[3])) / 2.0
        pad_center = (round(jcx, 1) + 0.0, round(jcy, 1) + 0.0, round(z, 1) + 0.0)
        intended = (round(dx, 1) + 0.0, round(dy, 1) + 0.0, round(dz, 1) + 0.0)

        best_idx = None
        best_key = None
        for idx, spec in enumerate(pad_specs):
            if idx in used:
                continue
            dxy = math.hypot(spec['center'][0] - jcx, spec['center'][1] - jcy)
            dz0 = abs(spec['mn'][2] - z)
            dz1 = abs(spec['mx'][2] - z1_opt) if z1_opt is not None else 0.0
            if dxy <= 32.0 and dz0 <= 32.0 and dz1 <= 32.0:
                key = (spec.get('status') == 'skipped_spawnflags', dxy, dz0, dz1)
                if best_key is None or key < best_key:
                    best_key = key
                    best_idx = idx

        if best_idx is None:
            misses.append(dict(
                pad_center=pad_center,
                intended=intended,
                landed=None,
                dist_xy=None,
                dz=None,
                speed_key=None,
                reason='no matching trigger_push entity in BSP',
            ))
            continue

        used.add(best_idx)
        spec = pad_specs[best_idx]
        target_chain_idx = None
        if z1_opt is not None and (_dest_only(spec, dx, dy, dz) or spec.get('chained_from') is not None):
            # Either this brush's own source floor is only on its destination side, or it has no
            # direct source floor and relied on chained_from: judge it by lower chain feeders while
            # ignoring any feeder that is itself only entered from the destination side.
            target_chain_idx = best_idx
            def _fed_err(f_):
                pts = f_.get('step_off_positions') or ([f_['land_pos']] if f_.get('land_pos') else [])
                return min((math.hypot(q[0] - dx, q[1] - dy) + 4.0 * abs(q[2] - dz) for q in pts), default=1e9)
            fed = [pad_specs[f_] for f_ in spec.get('fed_by', ()) if not _dest_only(pad_specs[f_], dx, dy, dz)]
            spec = dict(min(fed, key=_fed_err)) if fed else dict(
                spec, land_pos=None, step_off_positions=None, status='dest_only_source')

        def _check_offsets(spec_obj, *, is_vertical):
            offs = spec_obj.get('offset_launches') or ()
            if not offs:
                return None
            bad_offs = []
            for ol in offs:
                ox_, oy_ = ol['offset']
                dox_, doy_ = ol['delta']
                if is_vertical:
                    if not ol.get('moved_xy'):
                        o_apex = ol.get('apex_feet')
                        if o_apex is None or o_apex < dz - 1e-3:
                            o_apex_s = f'{o_apex:g}' if o_apex is not None else 'none'
                            bad_offs.append((
                                1e6 + abs((o_apex or 0.0) - dz),
                                ol,
                                f'off-center entry at ({ox_:g}, {oy_:g}) only reaches z={o_apex_s} (< intended {dz:g})',
                                None,
                                None,
                            ))
                        continue
                if target_chain_idx is not None and target_chain_idx not in (ol.get('touched_pushes') or ()):
                    olp = ol.get('land_pos')
                    if olp is None or abs(olp[2] - dz) > max_z:
                        bad_offs.append((
                            1e7,
                            ol,
                            f'off-center entry at ({ox_:g}, {oy_:g}) missed upper redirect brush',
                            None,
                            None,
                        ))
                        continue
                olp = ol.get('land_pos')
                if olp is None:
                    bad_offs.append((
                        1e6,
                        ol,
                        f'off-center entry at ({ox_:g}, {oy_:g}) did not land on walkable floor',
                        None,
                        None,
                    ))
                    continue
                olx, oly, olf = olp
                d_raw = math.hypot(olx - dx, oly - dy)
                d_shift = math.hypot(olx - (dx + dox_), oly - (dy + doy_))
                d_eff = min(d_raw, d_shift)
                dz_o = olf - dz
                if abs(dz_o) > max_z or d_eff > max_xy:
                    rs = []
                    if d_eff > max_xy:
                        rs.append(f'{d_eff:.0f}u off target (> {max_xy:g}u)')
                    if abs(dz_o) > max_z:
                        rs.append(f'on another floor (z={olf:g} vs intended {dz:g})')
                    bad_offs.append((
                        (1e5 if abs(dz_o) > max_z else 0.0) + d_eff,
                        ol,
                        f'off-center entry at ({ox_:g}, {oy_:g}): ' + '; '.join(rs),
                        round(d_eff, 1),
                        round(dz_o, 1) + 0.0,
                    ))
            if not bad_offs:
                return None
            bad_offs.sort(key=lambda item: -item[0])
            _sev, worst_ol, worst_msg, w_dxy, w_dz = bad_offs[0]
            prefix = f'{len(bad_offs)}/{len(offs)} off-center entries failed ({worst_msg})'
            w_lp = worst_ol.get('land_pos')
            return dict(
                kind='off_center',
                pad_center=pad_center,
                intended=intended,
                landed=(round(w_lp[0], 1) + 0.0, round(w_lp[1], 1) + 0.0, round(w_lp[2], 1) + 0.0) if w_lp else None,
                dist_xy=w_dxy,
                dz=w_dz,
                speed_key=spec_obj['speed_key'],
                offset=worst_ol['offset'],
                failed_count=len(bad_offs),
                total_offsets=len(offs),
                reasons=[prefix],
            )

        step_off = spec.get('step_off_positions')
        if step_off:
            # Purely vertical lift: passes when any reachable bordering ledge cell covers the
            # intended destination within (max_xy, max_z); otherwise report against the closest
            # reachable ledge cell (preferring cells on the intended floor).
            matched = False
            best_cand = None
            best_c_key = None
            for lx, ly, lf in step_off:
                d_xy = math.hypot(lx - dx, ly - dy)
                dz_e = lf - dz
                if d_xy <= max_xy and abs(dz_e) <= max_z:
                    matched = True
                    break
                ck = (abs(dz_e) > max_z, d_xy, abs(dz_e))
                if best_c_key is None or ck < best_c_key:
                    best_c_key = ck
                    best_cand = (lx, ly, lf, d_xy, dz_e)
            if matched:
                off_warn = _check_offsets(spec, is_vertical=True)
                if off_warn is not None and warnings_out is not None:
                    warnings_out.append(off_warn)
                continue
            lx, ly, lf, dist_xy, dz_err = best_cand
            far_xy = dist_xy > max_xy
            other_floor = abs(dz_err) > max_z
            reasons = []
            if far_xy:
                reasons.append(f'{dist_xy:.0f}u away (> {max_xy:g}u)')
            if other_floor:
                reasons.append(f'on another floor (z={lf:g} vs intended {dz:g})')
            misses.append(dict(
                pad_center=pad_center,
                intended=intended,
                landed=(round(lx, 1) + 0.0, round(ly, 1) + 0.0, round(lf, 1) + 0.0),
                dist_xy=round(dist_xy, 1),
                dz=round(dz_err, 1) + 0.0,
                speed_key=spec['speed_key'],
                reason='; '.join(reasons),
            ))
            continue

        if spec['land_pos'] is None:
            status = spec.get('status')
            skipped = False
            if status == 'skipped_spawnflags':
                sf = int(spec.get('spawnflags') or 0)
                flag_names = []
                if sf & SPAWNFLAG_PUSH_ONCE:
                    flag_names.append('PUSH_ONCE')
                if sf & SPAWNFLAG_NOT_DEATHMATCH:
                    flag_names.append('NOT_DEATHMATCH')
                flag_str = '/'.join(flag_names) or f'spawnflags={sf}'
                reason = f'skipped in non-SP mode ({flag_str})'
                skipped = True
                checked -= 1
            elif status == 'dest_only_source':
                reason = 'only entered from its own destination floor (no lower push delivers a player to it)'
            elif status == 'no_source_floor':
                reason = 'no walkable floor on pad'
            elif status == 'no_landing_floor':
                reason = 'simulated launch did not land on walkable floor'
            else:
                reason = 'simulated launch did not land within 6s'
            miss = dict(
                pad_center=pad_center,
                intended=intended,
                landed=None,
                dist_xy=None,
                dz=None,
                speed_key=spec['speed_key'],
                reason=reason,
            )
            if skipped:
                miss['skipped'] = True
                miss['spawnflags'] = int(spec.get('spawnflags') or 0)
            misses.append(miss)
            continue

        lx, ly, lf = spec['land_pos']
        dist_xy = math.hypot(lx - dx, ly - dy)
        dz_err = lf - dz
        far_xy = dist_xy > max_xy
        other_floor = abs(dz_err) > max_z
        if far_xy or other_floor:
            reasons = []
            if far_xy:
                reasons.append(f'{dist_xy:.0f}u away (> {max_xy:g}u)')
            if other_floor:
                reasons.append(f'on another floor (z={lf:g} vs intended {dz:g})')
            misses.append(dict(
                pad_center=pad_center,
                intended=intended,
                landed=(round(lx, 1) + 0.0, round(ly, 1) + 0.0, round(lf, 1) + 0.0),
                dist_xy=round(dist_xy, 1),
                dz=round(dz_err, 1) + 0.0,
                speed_key=spec['speed_key'],
                reason='; '.join(reasons),
            ))
        else:
            off_warn = _check_offsets(spec, is_vertical=False)
            if off_warn is not None and warnings_out is not None:
                warnings_out.append(off_warn)
    return misses, checked


def _check_push_shaft_warnings(pad_specs):
    """Warn on standalone straight-up (angles=-1) trigger_push shafts lacking a top redirect
    or clean exit margin above z1 (CDEFG-252)."""
    warnings = []
    for spec in pad_specs or ():
        if spec.get('status') in ('skipped_spawnflags', 'no_source_floor'):
            continue
        if not spec.get('pure_vertical') or spec.get('feeds_redirect'):
            continue
        bx0, by0, bz0 = spec['mn']
        bx1, by1, bz1 = spec['mx']
        bw, bd, bh = bx1 - bx0, by1 - by0, bz1 - bz0
        apex_feet = spec.get('apex_feet')
        reasons = []
        exit_margin = None
        if apex_feet is not None:
            exit_margin = round(float(apex_feet) - float(bz1), 1) + 0.0
            if exit_margin < 32.0:
                reasons.append(
                    f'only {exit_margin:g}u exit margin above z1={bz1:g} '
                    f'(apex {apex_feet:g}; ceiling/speed traps players with vx=vy=0 — '
                    f'lower z1 or add a top redirect)'
                )
        snag_zs = set()
        for lx, ly, lf in (spec.get('step_off_positions') or ()):
            if not (bz0 + 48.0 < lf <= bz1 + 1e-3):
                continue
            dx_e = max(0.0, bx0 - (lx + 8.0), (lx - 8.0) - bx1)
            dy_e = max(0.0, by0 - (ly + 8.0), (ly - 8.0) - by1)
            if math.hypot(dx_e, dy_e) < 32.0 - 1e-6:
                snag_zs.add(round(lf, 1) + 0.0)
        if snag_zs:
            zs_s = ', '.join(f'{z_:g}' for z_ in sorted(snag_zs))
            reasons.append(
                f'top z1={bz1:g} overlaps bordering ledge(s) at z={zs_s} (< 32u away; '
                f'trigger_push zeros horizontal velocity and snags walk-offs)'
            )
        if reasons and ((bh >= 128.0 and max(bw, bd) >= 96.0) or max(bw, bd) >= 128.0 or bh >= 192.0):
            reasons.append(
                f'wide/tall standalone angles=-1 shaft ({bw:g}x{bd:g}x{bh:g}u) lacking a top redirect '
                f'(add an upper redirect brush or use a setback angled jumppad)'
            )
        if reasons:
            cx_, cy_ = spec['center']
            warnings.append(dict(
                kind='standalone_shaft',
                pad_center=(round(cx_, 1) + 0.0, round(cy_, 1) + 0.0, round(bz0, 1) + 0.0),
                mn=spec['mn'],
                mx=spec['mx'],
                speed_key=spec['speed_key'],
                exit_margin=exit_margin,
                snag_ledges=sorted(snag_zs),
                reasons=reasons,
            ))
    return warnings


def profile(path, name=None, with_navigation=False, min_passage=DEFAULT_MIN_PASSAGE,
            rj=False, rj_max_z=None, rj_max_horiz=None,
            rj_time_cost=None, rj_health_cost=None,
            rj_health_weight=None, map_json=None,
            mode='arena', race_max_gap=DEFAULT_RACE_MAX_GAP, route_file=None,
            gravity=None, check_only=False, double_jump=False):
    # check_only=True is for callers that only read res['_check'] (and cheap summary fields):
    # overlook/sight/item-route/travel metrics are returned as None and rj_routing /
    # high_ground_counterability are omitted, so size/targets/PNG helpers require check_only=False.
    if mode not in VALID_MODES:
        raise ValueError(f'unknown --mode {mode!r} (expected one of {VALID_MODES})')
    race_max_gap = float(race_max_gap)
    if not math.isfinite(race_max_gap) or race_max_gap < 0.0:
        raise ValueError(f'race_max_gap must be finite and >= 0, got {race_max_gap}')
    B0 = path if isinstance(path, BSP) else BSP(str(path))
    if mode == 'race' and B0.is_q2:
        raise NotImplementedError(
            'Race mode (--mode race) is not supported on Quake 2 BSP38 '
            '(KTX /race is Quake 1 / QuakeWorld only).'
        )
    if mode == 'sp' and B0.is_q2:
        raise NotImplementedError(
            'Single-player mode (--mode sp) is not supported on Quake 2 BSP38 '
            '(Quake 1 single-player only).'
        )
    name = name or os.path.splitext(os.path.basename(str(getattr(path, 'path', path))))[0]
    sp_gravity, _sp_gravity_source = _resolve_sp_gravity(
        path=(None if isinstance(path, BSP) else path), name=name, gravity=gravity,
    )
    G = build_floor_graph(
        B0,
        max_gap=(race_max_gap if mode == 'race' else 128.0),
        exclusive_tele=(mode == 'race'),
        gated_tele=(mode == 'sp'),
        allow_spawn_drop=(mode == 'sp'),
        gravity=(sp_gravity if mode == 'sp' else None),
        double_jump=bool(double_jump),
    )
    B = G['bsp']
    game = B.game
    step = game.step_height
    jump = game.jump_height
    sbox = game.standing_box
    hull_z = -sbox.mins[2]
    hull_half = sbox.width / 2.0
    player_w = sbox.width
    eye = float(game.eye_height)
    body = float(game.body_height)
    roots, roots2, roots0, root0 = G['roots'], G['roots2'], G['roots0'], G['root0']
    x0, y0, nx, ny = G['x0'], G['y0'], G['nx'], G['ny']
    nodes, nid, colof, N, F = G['nodes'], G['nid'], G['colof'], G['N'], G['F']
    cxy, node_near = G['cxy'], G['node_near']
    adj, drops, jumps, graded = G['adj'], G['drops'], G['jumps'], G['graded']
    tele, pads, plats, trains = G['tele'], G['pads'], G['plats'], G['trains']
    spn, bfs, R, D8 = G['spn'], G['bfs'], G['R'], G['D8']

    map_data = _load_map_json(path, map_json=map_json)
    race_routes_raw = _load_race_routes(path, B, map_data=map_data, route_file=route_file) if mode == 'race' else []
    race_route_resolved = []
    race_extra_seeds = []
    if mode == 'race' and race_routes_raw:
        for rt in race_routes_raw:
            origin_coords = bool(rt.get('origin_coords', True))
            rnodes = []
            for nidx, pt in enumerate(rt.get('nodes') or []):
                nlab = 'start' if nidx == 0 else ('finish' if nidx == len(rt['nodes']) - 1 else f'cp{nidx}')
                z_test = float(pt[2]) if origin_coords else float(pt[2]) + 24.0
                rn = node_near(float(pt[0]), float(pt[1]), z_test)
                rnodes.append((nlab, (float(pt[0]), float(pt[1]), z_test - 24.0), rn))
                if rn is not None:
                    race_extra_seeds.append(rn)
            race_route_resolved.append((rt, rnodes))
        # Expand R from spawns + all valid race route nodes so downstream stages stay covered
        # by narrow-passage, item, trap, and pocket checks even across unbridged chained-RJ gaps.
        if race_extra_seeds:
            seen_r = R.copy()
            dq_r = deque()
            for s_ in race_extra_seeds:
                if not seen_r[s_]:
                    seen_r[s_] = True
                    dq_r.append(s_)
            while dq_r:
                u_ = dq_r.popleft()
                for v_, _, _ in adj[u_]:
                    if not seen_r[v_]:
                        seen_r[v_] = True
                        dq_r.append(v_)
            R = seen_r
            G['R'] = R

    rj_bundle = None
    if rj:
        rj_bundle = build_rj_graph(
            G, rj_max_z=rj_max_z, rj_max_horiz=rj_max_horiz,
            rj_time_cost=rj_time_cost, rj_health_cost=rj_health_cost,
            rj_health_weight=rj_health_weight,
        )
        RR = rj_bundle['R_rj']
    else:
        f_max = float(F.max()) if N else -1e9

        def _rj_tag(n):              # legacy skill-floor tag when --rj is off
            i, j, f = nodes[n]
            if f + jump >= f_max:
                return ()
            out = []
            for di, dj in _RJ_TAG_OFFSETS:
                fl = colof.get((i + di, j + dj))
                if not fl:
                    continue
                for k, g in enumerate(fl):
                    if jump < g - f <= RJ:
                        out.append(nid[(i + di, j + dj, k)])
            return out
        RR = bfs(_rj_tag)
        if mode == 'race' and race_extra_seeds:
            RR = RR | R

    # --- v3.1 player-hull check: the compiled map's own collision, a 32x32x56 player, not the grid
    def bfs1(start, graph):
        seen = np.zeros(N, bool)
        seen[start] = True
        dq = deque([start])
        while dq:
            n = dq.popleft()
            for m in graph[n]:
                if not seen[m]:
                    seen[m] = True
                    dq.append(m)
        return seen
    # Double-jump edges are optional and ALWAYS excluded from --check (traps, connectivity,
    # pockets, unreachable items) so they can never hide a one-way trap.
    has_dj = bool(G.get('double_jumps'))
    fwd = {n: [m for m, _, k in adj[n] if k != 'double_jump'] for n in range(N)}
    rev = defaultdict(list)
    for n in range(N):
        for m in fwd[n]:
            rev[m].append(n)
    if has_dj:
        R_check = np.zeros(N, bool)
        dq_chk = deque(spn)
        if spn:
            R_check[spn] = True
        while dq_chk:
            u_c = dq_chk.popleft()
            for v_c in fwd[u_c]:
                if not R_check[v_c]:
                    R_check[v_c] = True
                    dq_chk.append(v_c)
        adj_check = {n: [e for e in adj[n] if e[2] != 'double_jump'] for n in range(N)}
    else:
        R_check = R
        adj_check = adj
    spawn_classes = set(game.spawn_classes) | ({'info_player_start2'} if not B.is_q2 else set())
    spawn_ents = [e for e in B.ents if e.get('classname') in spawn_classes]
    sp_nodes = [(origin(e), node_near(*origin(e)[:3])) for e in spawn_ents]
    spawns_obstructed = _check_spawns_movers_and_hazards(B, spawn_ents, game, mode=mode)
    reach_of = {n: bfs1(n, fwd) for _, n in sp_nodes if n is not None}
    items_clipped, items_notes = _check_items_solid(B, roots, roots0)
    if B.is_q2:
        monsters_clipped, monsters_checked = [], 0
    else:
        monsters_clipped, monsters_checked = _check_monsters_solid(B, roots, roots2, roots0)
    json_pushes = list(map_data.get('pushes')) if (map_data and isinstance(map_data.get('pushes'), list)) else []
    if map_data and isinstance(map_data.get('triggers'), list):
        for tr_ in map_data['triggers']:
            if not isinstance(tr_, dict) or tr_.get('classname') != 'trigger_push':
                continue
            dst_ = tr_.get('dest') if tr_.get('dest') is not None else tr_.get('landing')
            r_ = tr_.get('rect')
            if (isinstance(r_, (list, tuple)) and len(r_) == 4
                    and 'z0' in tr_ and isinstance(dst_, (list, tuple)) and len(dst_) >= 3):
                json_pushes.append([r_, tr_['z0'], dst_[0], dst_[1], dst_[2], 0, tr_.get('z1')])
    json_pushes = json_pushes or None
    json_stairs = map_data.get('stairs') if (map_data and isinstance(map_data.get('stairs'), list)) else None
    json_ramps = map_data.get('ramps') if (map_data and isinstance(map_data.get('ramps'), list)) else None
    json_diag_ramps = map_data.get('diag_ramps') if (map_data and isinstance(map_data.get('diag_ramps'), list)) else None
    pad_offset_warnings = []
    pad_misses, pads_checked = _check_push_pads(
        G['pad_specs'], json_pushes, max_z=float(step), warnings_out=pad_offset_warnings,
    )
    push_warnings = pad_offset_warnings + _check_push_shaft_warnings(G['pad_specs'])
    blocked_stairs, stairs_checked = _check_stairs(G, json_stairs)
    blocked_ramps, ramps_checked = _check_ramps(G, json_ramps)
    diag_ramp_issues, diag_ramps_checked = _check_diag_ramps(G, json_diag_ramps)
    chk = dict(
        mode=mode,
        bsp_format=B.bsp_format,
        race_max_gap=float(race_max_gap) if mode == 'race' else 128.0,
        spawns_off_floor=[tuple(int(v) for v in o) for o, n in sp_nodes if n is None],
        spawns_obstructed=spawns_obstructed,
        spawn_pairs_cut=[],
        trapped=[],
        race_routes=[],
        race_problems=[],
        race_teleporter_issues=[],
        sp_problems=[],
        sp_notes=[],
        sp_gravity=sp_gravity,
        sp_spawn_drops=[],
        sp_wiring_warnings=[],
        sp_exits=0,
        monsters_clipped=monsters_clipped,
        monsters_checked=monsters_checked,
        items_unreached=[],
        items_clipped=items_clipped,
        items_notes=items_notes,
        pad_misses=pad_misses,
        pads_checked=pads_checked,
        push_warnings=push_warnings,
        blocked_stairs=blocked_stairs,
        stairs_checked=stairs_checked,
        blocked_ramps=blocked_ramps,
        ramps_checked=ramps_checked,
        diag_ramp_issues=diag_ramp_issues,
        diag_ramps_checked=diag_ramps_checked,
        narrow_passages=[],
        vertical_openings=[],
        floating_clips=[],
        pockets=[],
        min_passage=float(min_passage),
    )
    extra_poi_nodes = set()
    adj_pockets = adj_check
    if mode == 'race':
        adj_walk = {n: [(m, c, k) for m, c, k in adj[n] if k != 'momentum_gap'] for n in range(N)}
        adj_rj_check = rj_bundle['adjacency_rj'] if rj_bundle is not None else None
        live_goals = set()
        if len(race_route_resolved) > KTX_MAX_ROUTES:
            chk['race_problems'].append(
                f'too many race routes: {len(race_route_resolved)} (KTX limit is {KTX_MAX_ROUTES})'
            )
        for rt, rnodes in race_route_resolved:
            rname = rt.get('name') or 'unnamed'
            for perr in rt.get('parse_errors') or []:
                chk['race_problems'].append(f'route {rname!r}: {perr}')
            if len(rnodes) < 2:
                chk['race_problems'].append(f'route {rname!r}: needs at least 2 nodes (start and finish), got {len(rnodes)}')
            elif len(rnodes) > KTX_MAX_ROUTE_NODES:
                chk['race_problems'].append(f'route {rname!r}: {len(rnodes)} nodes exceeds KTX limit ({KTX_MAX_ROUTE_NODES})')
            for nlab, pt, rn in rnodes:
                if rn is None:
                    chk['race_problems'].append(
                        f'route {rname!r} {nlab} at ({pt[0]:g}, {pt[1]:g}, {pt[2]:g}): not standing on walkable floor'
                    )
                else:
                    extra_poi_nodes.add(rn)
            segs = []
            for k in range(len(rnodes) - 1):
                src_lab, src_pt, src_n = rnodes[k]
                dst_lab, dst_pt, dst_n = rnodes[k + 1]
                straight = math.hypot(dst_pt[0] - src_pt[0], dst_pt[1] - src_pt[1])
                dz_seg = dst_pt[2] - src_pt[2]
                via = 'unreached'
                dist_u = None
                if src_n is not None and dst_n is not None:
                    dw, _ = _dijkstra(adj_walk, src_n)
                    if dst_n in dw:
                        via = 'walk'
                        dist_u = float(dw[dst_n])
                    else:
                        dr, _ = _dijkstra(adj, src_n)
                        if dst_n in dr:
                            via = 'momentum-gap'
                            dist_u = float(dr[dst_n])
                        elif adj_rj_check is not None:
                            drj, _ = _dijkstra(adj_rj_check, src_n)
                            if dst_n in drj:
                                via = 'rj'
                                dist_u = float(drj[dst_n])
                if via == 'unreached':
                    chk['race_problems'].append(
                        f'route {rname!r} segment {src_lab}->{dst_lab} unreachable '
                        f'(max_gap={race_max_gap:g}u, rj={"on" if rj else "off"}, '
                        f'straight {straight:.0f}u, dz={dz_seg:+.0f}u)'
                    )
                    if src_n is not None:
                        live_goals.add(src_n)
                segs.append(dict(
                    src=src_lab, dst=dst_lab, via=via,
                    straight=round(straight), dz=round(dz_seg),
                    dist=round(dist_u) if dist_u is not None else None,
                    walk_s=round(dist_u / WALK_SPEED, 1) if dist_u is not None else None,
                    bhop_s=round(dist_u / RACE_BHOP_SPEED, 1) if dist_u is not None else None,
                ))
            if rnodes and rnodes[-1][2] is not None:
                live_goals.add(rnodes[-1][2])
            chk['race_routes'].append(dict(
                name=rname, desc=rt.get('desc', ''), source=rt.get('source', ''),
                nodes=len(rnodes), weapon_mode=rt.get('weapon_mode', 'no'),
                falsestart=rt.get('falsestart', 'no'), timeout=rt.get('timeout', 60),
                segments=segs,
            ))

        # Directed-liveness trap check: any reachable floor that can reach neither a finish
        # node (or stage-exit before an unbridged segment) nor a reset teleporter leading there.
        rev_live = rev
        if adj_rj_check is not None:
            rev_live = defaultdict(list)
            for u_ in range(N):
                for v_, _, _ in adj_rj_check[u_]:
                    rev_live[v_].append(u_)
        if live_goals:
            live = np.zeros(N, bool)
            dq_l = deque()
            for g_ in live_goals:
                if not live[g_]:
                    live[g_] = True
                    dq_l.append(g_)
            while dq_l:
                u_ = dq_l.popleft()
                for prev_ in rev_live.get(u_, ()):
                    if not live[prev_]:
                        live[prev_] = True
                        dq_l.append(prev_)
        elif reach_of:
            back_of = {n: bfs1(n, rev_live) for n in reach_of}
            main = max(reach_of, key=lambda n: (reach_of[n] & back_of[n]).sum())
            live = back_of[main]
        else:
            live = np.ones(N, bool)

        # Validate all trigger_teleport entities (reset zones / finish teleporters)
        dest_map = {
            e.get('targetname'): origin(e)
            for e in B.ents
            if e.get('classname') in ('info_teleport_destination', 'info_notnull', 'info_null') and e.get('targetname')
        }
        reach_mask = (R | RR) if rj else R
        reach_indices = [int(n_) for n_ in np.nonzero(reach_mask)[0]]
        reach_pts = [(cxy(nodes[n_][0], nodes[n_][1]), float(nodes[n_][2])) for n_ in reach_indices]
        max_fall_horiz = max(race_max_gap, 128.0)

        def _tele_model_reachable(M_):
            mnx, mny, mnz = float(M_['mn'][0]), float(M_['mn'][1]), float(M_['mn'][2])
            mxx, mxy, mxz = float(M_['mx'][0]), float(M_['mx'][1]), float(M_['mx'][2])
            # 1) Fast path: reachable walkable floor node standing directly inside trigger volume.
            for (nx_, ny_), nf in reach_pts:
                if mnx - 16 < nx_ < mxx + 16 and mny - 16 < ny_ < mxy + 16 and mnz - 56 < nf < mxz:
                    return True
            # 2) Fall / jump-in path: player steps, falls, or jumps from reachable floor into
            #    the trigger volume (covers lava/slime pits and mid-air catch triggers).
            cx_, cy_ = 0.5 * (mnx + mxx), 0.5 * (mny + mxy)
            ix0, ix1 = (mnx + 17.0, mxx - 17.0) if (mxx - mnx) > 34.0 else (cx_, cx_)
            iy0, iy1 = (mny + 17.0, mxy - 17.0) if (mxy - mny) > 34.0 else (cy_, cy_)
            cands = []
            lim2 = (max_fall_horiz + 32.0) ** 2
            for (nx_, ny_), nf in reach_pts:
                if nf + JUMP + 56.0 <= mnz:
                    continue
                dx_ = 0.0 if mnx <= nx_ <= mxx else (mnx - nx_ if nx_ < mnx else nx_ - mxx)
                dy_ = 0.0 if mny <= ny_ <= mxy else (mny - ny_ if ny_ < mny else ny_ - mxy)
                d2 = dx_ * dx_ + dy_ * dy_
                if d2 <= lim2:
                    cands.append((d2, nx_, ny_, nf))
            cands.sort()
            for _d2, nx_, ny_, nf in cands[:256]:
                z_start = nf + 24.5
                tx_in = min(max(nx_, ix0), ix1)
                ty_in = min(max(ny_, iy0), iy1)
                tx_cl = min(max(nx_, mnx), mxx)
                ty_cl = min(max(ny_, mny), mxy)
                targets = [(tx_in, ty_in)]
                if (tx_cl, ty_cl) != (tx_in, ty_in):
                    targets.append((tx_cl, ty_cl))
                if (cx_, cy_) not in targets:
                    targets.append((cx_, cy_))
                for tx, ty in targets:
                    if math.hypot(tx - nx_, ty - ny_) > max_fall_horiz + 16.0:
                        continue
                    if mnz - 32.0 < z_start < mxz + 24.0:
                        if _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, nx_, ny_, z_start, tx, ty, z_start):
                            return True
                    elif z_start >= mxz + 24.0:
                        z_enter = mxz + 23.5
                        if (_trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, nx_, ny_, z_start, tx, ty, z_start)
                                and _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, tx, ty, z_start, tx, ty, z_enter)):
                            return True
                    else:
                        z_enter = mnz - 31.5
                        if (z_enter <= nf + 24.0 + JUMP
                                and _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, nx_, ny_, z_start, nx_, ny_, z_enter)
                                and _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, nx_, ny_, z_enter, tx, ty, z_enter)):
                            return True
            return False

        tele_idx = 0
        for e in B.ents:
            if e.get('classname') != 'trigger_teleport' or model_index(e) is None:
                continue
            tgt_name = e.get('target', '')
            o = dest_map.get(tgt_name)
            M = B.models[model_index(e)]
            src_reach = _tele_model_reachable(M)
            if o is None:
                chk['race_teleporter_issues'].append(
                    f'trigger_teleport #{tele_idx} (target={tgt_name!r}): missing destination entity'
                )
            else:
                dn = node_near(o[0], o[1], o[2])
                if dn is None:
                    chk['race_teleporter_issues'].append(
                        f'trigger_teleport #{tele_idx} (target={tgt_name!r}): destination ({o[0]:g}, {o[1]:g}, {o[2]:g}) not on walkable floor'
                    )
                else:
                    extra_poi_nodes.add(dn)
                    if live_goals and not live[dn]:
                        chk['race_teleporter_issues'].append(
                            f'trigger_teleport #{tele_idx} (target={tgt_name!r}): destination ({o[0]:g}, {o[1]:g}, {o[2]:g}) cannot reach course finish'
                        )
            if not src_reach:
                chk['race_teleporter_issues'].append(
                    f'trigger_teleport #{tele_idx} (target={tgt_name!r}): source trigger is unreachable from the course'
                )
            tele_idx += 1

        back = live
    elif mode == 'sp':
        chk['sp_wiring_warnings'] = _check_bsp_sp_wiring(B)
        start_ents = [e for e in B.ents if e.get('classname') == 'info_player_start']
        start2_ents = [e for e in B.ents if e.get('classname') == 'info_player_start2']
        coop_ents = [e for e in B.ents if e.get('classname') == 'info_player_coop']

        N_static = N
        sp_floor_nodes = list(nodes)
        node_xyz = [(cxy(nodes[n][0], nodes[n][1])[0], cxy(nodes[n][0], nodes[n][1])[1], float(nodes[n][2]))
                    for n in range(N_static)]
        sp_colof = {k: list(v) for k, v in colof.items()}
        sp_nid = dict(nid)
        sp_custom_g = abs(sp_gravity - GRAVITY) > 1e-6
        sp_jump_h = _sp_jump_height(sp_gravity) if sp_custom_g else float(JUMP)
        sp_max_gap = _sp_max_gap(sp_gravity, base_gap=128.0) if sp_custom_g else 128.0
        sp_cut_jump_r = min(1024.0, 288.0 * (GRAVITY / sp_gravity)) if sp_custom_g else 288.0
        sp_retract_hop = min(256.0, 64.0 * (GRAVITY / sp_gravity)) if sp_custom_g else 64.0
        sp_door_rise_hi = max(8.0, sp_jump_h) if (sp_custom_g and sp_gravity < GRAVITY) else (min(8.0, sp_jump_h) if sp_custom_g else 8.0)
        sp_door_drop_lo = min(512.0, 64.0 * (GRAVITY / sp_gravity)) if (sp_custom_g and sp_gravity < GRAVITY) else 64.0

        def _bsp_submodel_box(ent):
            mi = model_index(ent)
            if mi is None or mi <= 0 or mi >= len(B.models):
                return None
            orig = origin(ent)
            bmn, bmx = B.model_bounds[mi]
            return (
                float(bmn[0] + orig[0]), float(bmn[1] + orig[1]), float(bmn[2] + orig[2]),
                float(bmx[0] + orig[0]), float(bmx[1] + orig[1]), float(bmx[2] + orig[2]),
            )

        def _bsp_door_delta(box_, ent_):
            ang_ = float(ent_.get('angle', 0) or 0)
            lip_ = float(ent_.get('lip', 8) or 8)
            if lip_ == 0:
                lip_ = 8.0
            if ang_ == -1:
                vx_, vy_, vz_ = 0.0, 0.0, 1.0
            elif ang_ == -2:
                vx_, vy_, vz_ = 0.0, 0.0, -1.0
            else:
                rad_ = math.radians(ang_)
                vx_, vy_, vz_ = math.cos(rad_), math.sin(rad_), 0.0
            sx_, sy_, sz_ = box_[3] - box_[0], box_[4] - box_[1], box_[5] - box_[2]
            travel_ = abs(vx_) * sx_ + abs(vy_) * sy_ + abs(vz_) * sz_ - lip_
            if travel_ <= 0:
                return (0.0, 0.0, 0.0)
            return (vx_ * travel_, vy_ * travel_, vz_ * travel_)

        # First pass over func_door submodels: materialize real walkable floor nodes on door tops
        # (both initial and activated positions) so buttons, items, triggers, lifts, and multi-door
        # bridges/staircases connect to them directly.
        door_node_owners = {}   # node_id (>= N_static) -> [(eidx, 'init'|'act')]
        door_lift_edges = {}    # eidx -> [(u, v), ...] ride edges gated on eidx activation
        door_motion = {}        # eidx -> (pos_init, pos_act, speed, mv_dx, mv_dy, mv_dz, t_move)
        init_door_boxes = []

        def _bsp_door_top_nodes(box_, eidx_, phase_):
            bx0_, by0_, bz0_, bx1_, by1_, bz1_ = box_
            if (bx1_ - bx0_) < 16.0 or (by1_ - by0_) < 16.0:
                return []
            z_top_ = float(bz1_)
            i0_ = max(0, int(math.floor((bx0_ - 12.0 - x0) / C)))
            i1_ = min(nx, int(math.ceil((bx1_ + 12.0 - x0) / C)))
            j0_ = max(0, int(math.floor((by0_ - 12.0 - y0) / C)))
            j1_ = min(ny, int(math.ceil((by1_ + 12.0 - y0) / C)))
            out_list = []
            for gi_ in range(i0_, i1_):
                cx_ = x0 + gi_ * C + 8.0
                if not (bx0_ - 12.0 <= cx_ <= bx1_ + 12.0):
                    continue
                for gj_ in range(j0_, j1_):
                    cy_ = y0 + gj_ * C + 8.0
                    if not (by0_ - 12.0 <= cy_ <= by1_ + 12.0):
                        continue
                    if (_solid1(roots, B.cplane, B.cchild, B.pn, B.pd, cx_, cy_, z_top_ + 25.0)
                            or _leaf(root0, B.nplane, B.nchild, B.lcont, B.pn, B.pd, cx_, cy_, z_top_ + 4.0) in (-4, -5)):
                        continue
                    # Reuse an existing node in this column at the same height if one exists
                    existing = None
                    fls_ = sp_colof.get((gi_, gj_))
                    if fls_:
                        for k_, nf_ in enumerate(fls_):
                            if abs(nf_ - z_top_) <= 2.0:
                                existing = sp_nid[(gi_, gj_, k_)]
                                break
                    if existing is not None:
                        if existing >= N_static:
                            door_node_owners[existing].append((eidx_, phase_))
                        out_list.append((gi_, gj_, existing))
                    else:
                        new_id = len(sp_floor_nodes)
                        sp_floor_nodes.append((gi_, gj_, z_top_))
                        node_xyz.append((cx_, cy_, z_top_))
                        col_l = sp_colof.setdefault((gi_, gj_), [])
                        sp_nid[(gi_, gj_, len(col_l))] = new_id
                        col_l.append(z_top_)
                        door_node_owners[new_id] = [(eidx_, phase_)]
                        out_list.append((gi_, gj_, new_id))
            return out_list

        for eidx, e in enumerate(B.ents):
            if e.get('classname', '') != 'func_door':
                continue
            box = _bsp_submodel_box(e)
            if box is None:
                continue
            sf = int(float(e.get('spawnflags', 0) or 0))
            start_open_ = bool(sf & 1)
            bx0, by0, bz0, bx1, by1, bz1 = box
            ddx, ddy, ddz = _bsp_door_delta(box, e)
            box_moved = (bx0 + ddx, by0 + ddy, bz0 + ddz, bx1 + ddx, by1 + ddy, bz1 + ddz)
            pos_init, pos_act = (box_moved, box) if start_open_ else (box, box_moved)
            dspd = float(e.get('speed', 100) or 100)
            if dspd <= 0:
                dspd = 100.0
            mv_dx = pos_act[0] - pos_init[0]
            mv_dy = pos_act[1] - pos_init[1]
            mv_dz = pos_act[2] - pos_init[2]
            mv_dist = math.sqrt(mv_dx * mv_dx + mv_dy * mv_dy + mv_dz * mv_dz)
            door_motion[eidx] = (pos_init, pos_act, dspd, mv_dx, mv_dy, mv_dz, (mv_dist / dspd) if mv_dist > 1e-6 else 0.0)
            init_door_boxes.append(pos_init)
            init_list = _bsp_door_top_nodes(pos_init, eidx, 'init')
            act_list = _bsp_door_top_nodes(pos_act, eidx, 'act') if (ddx or ddy or ddz) else []
            if (ddx or ddy or ddz) and init_list and act_list:
                move_dx = pos_act[0] - pos_init[0]
                move_dy = pos_act[1] - pos_init[1]
                dgi = int(round(move_dx / C))
                dgj = int(round(move_dy / C))
                act_by_col = {(gi_, gj_): nid_ for gi_, gj_, nid_ in act_list}
                dwait = float(e.get('wait', 3) if e.get('wait') is not None else 3)
                ledges = []
                for gi_, gj_, u_ in init_list:
                    ucx_, ucy_, _ = node_xyz[u_]
                    if not (pos_init[0] <= ucx_ <= pos_init[3] and pos_init[1] <= ucy_ <= pos_init[4]):
                        continue
                    v_ = act_by_col.get((gi_ + dgi, gj_ + dgj))
                    if v_ is not None and v_ != u_:
                        ledges.append((u_, v_))
                        if dwait >= 0:
                            ledges.append((v_, u_))
                if ledges:
                    door_lift_edges[eidx] = ledges

        N_sp = len(sp_floor_nodes)
        door_base_adj = defaultdict(list)
        door_teles = []  # (src nodes, door-floor dest node) of untargeted teleporters
        for u_ in range(N_static, N_sp):
            ui_, uj_, uf_ = sp_floor_nodes[u_]
            ux_, uy_, _ = node_xyz[u_]
            for di_, dj_ in D8:
                ni_, nj_ = ui_ + di_, uj_ + dj_
                fls_ = sp_colof.get((ni_, nj_))
                if not fls_:
                    continue
                nx_, ny_ = x0 + ni_ * C + 8.0, y0 + nj_ * C + 8.0
                h_ = C * math.hypot(di_, dj_)
                for k_, nf_ in enumerate(fls_):
                    v_ = sp_nid[(ni_, nj_, k_)]
                    # u_ (door) -> v_ (static or door)
                    dz_ = nf_ - uf_
                    if -STEP <= dz_ <= STEP:
                        zh_ = max(uf_, nf_) + 25.0
                        if (not (di_ and dj_ and (_solid1(roots, B.cplane, B.cchild, B.pn, B.pd, nx_, uy_, zh_)
                                                  or _solid1(roots, B.cplane, B.cchild, B.pn, B.pd, ux_, ny_, zh_)))
                                and not _solid1(roots, B.cplane, B.cchild, B.pn, B.pd, ux_, uy_, zh_)
                                and not _solid1(roots, B.cplane, B.cchild, B.pn, B.pd, nx_, ny_, zh_)
                                and _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, ux_, uy_, zh_, nx_, ny_, zh_)):
                            door_base_adj[u_].append((v_, h_, 'walk'))
                    elif STEP < dz_ <= sp_jump_h:
                        zh_j = (nf_ + 25.0) if not _solid1(roots, B.cplane, B.cchild, B.pn, B.pd, nx_, ny_, nf_ + 25.0) else (nf_ + 24.0)
                        if not sp_custom_g:
                            j_ok_ = (not _solid1(roots, B.cplane, B.cchild, B.pn, B.pd, ux_, uy_, uf_ + 24.0 + dz_ + 4.0)
                                     and not _solid1(roots, B.cplane, B.cchild, B.pn, B.pd, nx_, ny_, nf_ + 24.0)
                                     and _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, ux_, uy_, nf_ + 25.0, nx_, ny_, nf_ + 25.0))
                        else:
                            j_ok_ = (not _solid1(roots, B.cplane, B.cchild, B.pn, B.pd, nx_, ny_, nf_ + 24.0)
                                     and _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, ux_, uy_, uf_ + 24.5, ux_, uy_, zh_j)
                                     and _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, ux_, uy_, zh_j, nx_, ny_, zh_j))
                        if j_ok_:
                            door_base_adj[u_].append((v_, h_ + 32.0, 'jump'))
                    elif dz_ < -STEP:
                        if (_trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, ux_, uy_, uf_ + 25.0, nx_, ny_, uf_ + 25.0)
                                and _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, nx_, ny_, uf_ + 25.0, nx_, ny_, nf_ + 25.0)):
                            door_base_adj[u_].append((v_, h_, 'drop'))
                    # v_ (static) -> u_ (door); door->door is handled when v_ is visited
                    if v_ < N_static:
                        dz2_ = uf_ - nf_
                        if -STEP <= dz2_ <= STEP:
                            zh_ = max(nf_, uf_) + 25.0
                            if (not (di_ and dj_ and (_solid1(roots, B.cplane, B.cchild, B.pn, B.pd, ux_, ny_, zh_)
                                                      or _solid1(roots, B.cplane, B.cchild, B.pn, B.pd, nx_, uy_, zh_)))
                                    and not _solid1(roots, B.cplane, B.cchild, B.pn, B.pd, nx_, ny_, zh_)
                                    and not _solid1(roots, B.cplane, B.cchild, B.pn, B.pd, ux_, uy_, zh_)
                                    and _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, nx_, ny_, zh_, ux_, uy_, zh_)):
                                door_base_adj[v_].append((u_, h_, 'walk'))
                        elif STEP < dz2_ <= sp_jump_h:
                            zh_j2 = (uf_ + 25.0) if not _solid1(roots, B.cplane, B.cchild, B.pn, B.pd, ux_, uy_, uf_ + 25.0) else (uf_ + 24.0)
                            if not sp_custom_g:
                                j_ok2_ = (not _solid1(roots, B.cplane, B.cchild, B.pn, B.pd, nx_, ny_, nf_ + 24.0 + dz2_ + 4.0)
                                          and not _solid1(roots, B.cplane, B.cchild, B.pn, B.pd, ux_, uy_, uf_ + 24.0)
                                          and _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, nx_, ny_, uf_ + 25.0, ux_, uy_, uf_ + 25.0))
                            else:
                                j_ok2_ = (not _solid1(roots, B.cplane, B.cchild, B.pn, B.pd, ux_, uy_, uf_ + 24.0)
                                          and _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, nx_, ny_, nf_ + 24.5, nx_, ny_, zh_j2)
                                          and _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, nx_, ny_, zh_j2, ux_, uy_, zh_j2))
                            if j_ok2_:
                                door_base_adj[v_].append((u_, h_ + 32.0, 'jump'))
                        elif dz2_ < -STEP:
                            if (_trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, nx_, ny_, nf_ + 25.0, ux_, uy_, nf_ + 25.0)
                                    and _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, ux_, uy_, nf_ + 25.0, ux_, uy_, uf_ + 25.0)):
                                door_base_adj[v_].append((u_, h_, 'drop'))
            # 2-cell cardinal lip-hop across small 16u gaps between door and ledge/door
            for di_, dj_ in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ni2_, nj2_ = ui_ + 2 * di_, uj_ + 2 * dj_
                fls2_ = sp_colof.get((ni2_, nj2_))
                if not fls2_:
                    continue
                nx2_, ny2_ = x0 + ni2_ * C + 8.0, y0 + nj2_ * C + 8.0
                for k_, nf_ in enumerate(fls2_):
                    v_ = sp_nid[(ni2_, nj2_, k_)]
                    if uf_ - sp_door_drop_lo <= nf_ <= uf_ + sp_door_rise_hi:
                        zh_ = max(uf_, nf_) + 25.0
                        if ((nf_ <= uf_ + STEP or _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, ux_, uy_, uf_ + 24.5, ux_, uy_, zh_))
                                and _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, ux_, uy_, zh_, nx2_, ny2_, zh_)
                                and (nf_ >= uf_ - STEP or _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, nx2_, ny2_, zh_, nx2_, ny2_, nf_ + 25.0))):
                            door_base_adj[u_].append((v_, 32.0 + 16.0, 'gap'))
                    if v_ < N_static and uf_ <= nf_ + sp_door_rise_hi:
                        zh_ = max(nf_, uf_) + 25.0
                        if ((uf_ <= nf_ + STEP or _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, nx2_, ny2_, nf_ + 24.5, nx2_, ny2_, zh_))
                                and _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, nx2_, ny2_, zh_, ux_, uy_, zh_)
                                and (uf_ >= nf_ - STEP or _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, ux_, uy_, zh_, ux_, uy_, uf_ + 25.0))):
                            door_base_adj[v_].append((u_, 32.0 + 16.0, 'drop' if uf_ < nf_ - sp_door_drop_lo else 'gap'))

        def _sp_edges_of(u_):
            if u_ < N_static:
                for e_ in adj[u_]:
                    yield e_
            db_ = door_base_adj.get(u_)
            if db_:
                for e_ in db_:
                    yield e_

        def _sp_node_near(x_, y_, z_, init_only=False):
            gi0_, gj0_ = int((x_ - x0) // C), int((y_ - y0) // C)
            for di_, dj_ in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)):
                fls_ = sp_colof.get((gi0_ + di_, gj0_ + dj_))
                if not fls_:
                    continue
                best_k = None
                best_f = -1e18
                for k_, nf_ in enumerate(fls_):
                    n_ = sp_nid[(gi0_ + di_, gj0_ + dj_, k_)]
                    if init_only and n_ >= N_static and not any(ph_ == 'init' for _, ph_ in door_node_owners.get(n_, ())):
                        continue
                    if nf_ <= z_ - 24.0 + 12.0 + 0.5 and nf_ > best_f:
                        best_f = nf_
                        best_k = k_
                if best_k is not None and (z_ - 24.0 - best_f) < 96.0:
                    return sp_nid[(gi0_ + di_, gj0_ + dj_, best_k)]
            return None

        m0_sp = B.models[0]

        # Parse trigger_hurt submodels before resolving SP spawns and teleporter destinations
        # (dmg defaults to 5 per vanilla QuakeC triggers.qc; dmg >= 100 is single-touch lethal;
        # DM-only trigger_hurt with 256|512|1024 all set never spawns in SP).
        hurt_defs = []  # (eidx, box, dmg, tname, sf, lethal)
        for heidx_, he_ in enumerate(B.ents):
            if he_.get('classname', '') != 'trigger_hurt':
                continue
            hbox_ = _bsp_submodel_box(he_)
            if hbox_ is None:
                continue
            hsf_ = int(float(he_.get('spawnflags', 0) or 0))
            if (hsf_ & 1792) == 1792:
                continue
            hdmg_ = _parse_trigger_hurt_dmg(he_.get('dmg'))
            if hdmg_ <= 0.0:
                continue
            htn_ = (he_.get('targetname') or '').strip()
            hurt_defs.append((heidx_, hbox_, hdmg_, htn_, hsf_, hdmg_ >= SP_TRIGGER_HURT_LETHAL_DMG))

        sp_uncond_spawn_hurts = [
            (hb_, hdmg_) for _he, hb_, hdmg_, _htn, hsf_, hleth_ in hurt_defs
            if hleth_ and (hsf_ & 1792) == 0
        ]
        sp_uncond_tele_hurts = [
            (hb_, hdmg_) for _he, hb_, hdmg_, htn_, hsf_, hleth_ in hurt_defs
            if hleth_ and not htn_ and (hsf_ & 1792) == 0
        ]

        def _sp_resolve_spawn(x_, y_, z_, *, init_only=True, lethal_hurt_boxes=None):
            if lethal_hurt_boxes is None:
                lethal_hurt_boxes = sp_uncond_spawn_hurts
            return _resolve_bsp_spawn_drop(
                x_, y_, z_,
                roots=roots, B=B, root0=root0, m0=m0_sp, x0=x0, y0=y0,
                colof_=sp_colof, nid_=sp_nid, node_xyz_=node_xyz, N_static=N_static,
                node_near_fn=lambda px_, py_, pz_: _sp_node_near(px_, py_, pz_, init_only=init_only),
                door_node_owners=door_node_owners,
                init_door_boxes=init_door_boxes,
                init_only=init_only,
                lethal_hurt_boxes=lethal_hurt_boxes,
            )

        def _sp_spawn_fail_msg(label, orig, info):
            pt_str = f'({orig[0]:g}, {orig[1]:g}, {orig[2]:g})'
            kind = info.get('kind')
            if kind == 'clipped':
                return f'{label} at {pt_str} is not standing on walkable floor (clipped inside solid/void)'
            if kind == 'hazard':
                return f'{label} at {pt_str} is not standing on walkable floor (in/drops into lava/slime)'
            if kind == 'hurt':
                dmg_s = f', dmg={info["dmg"]:g}' if info.get('dmg') is not None else ''
                return f'{label} at {pt_str} is not standing on walkable floor (in/drops into lethal trigger_hurt{dmg_s})'
            if kind == 'void':
                return f'{label} at {pt_str} is not standing on walkable floor (drops into void)'
            return f'{label} at {pt_str} is not standing on walkable floor'

        def _record_sp_drop(label, orig, info):
            if info.get('kind') != 'drop':
                return
            drop = float(info.get('drop', 0.0))
            in_water = bool(info.get('in_water', False))
            land_z = float(info.get('landing_z', 0.0))
            v_impact = math.sqrt(2.0 * sp_gravity * max(0.0, drop))
            fall_dmg = 0 if (in_water or v_impact <= SP_FALL_DAMAGE_SPEED) else 5
            chk['sp_spawn_drops'].append(dict(
                label=label,
                origin=(float(orig[0]), float(orig[1]), float(orig[2])),
                landing_z=round(land_z, 1),
                drop=round(drop, 1),
                in_water=in_water,
                gravity=sp_gravity,
                impact_speed=round(v_impact, 1),
                fall_damage=fall_dmg,
            ))
            if drop >= SP_DROP_NOTE_MIN or (in_water and drop >= 32.0) or fall_dmg > 0:
                pt_str = f'({orig[0]:g}, {orig[1]:g}, {orig[2]:g})'
                chk['sp_notes'].append(_format_sp_drop_note(label, pt_str, drop, land_z, in_water, sp_gravity))

        # Resolve info_player_start / info_player_coop / info_player_start2 against static + initial
        # door-top floors, supporting unobstructed vertical drops (e.g. e1m8 low-gravity / water drops)
        # while still rejecting clipped, void, lava/slime, or lethal trigger_hurt spawns.
        chk['spawns_off_floor'] = []
        spn = []
        for e_sp in spawn_ents:
            o_sp = origin(e_sp)
            n_sp, _info_sp = _sp_resolve_spawn(o_sp[0], o_sp[1], o_sp[2], init_only=True)
            if n_sp is None:
                chk['spawns_off_floor'].append(tuple(int(v) for v in o_sp))
            elif n_sp < N_static:
                spn.append(n_sp)

        def _spawn_drop_seg(orig, info):
            if info.get('kind') == 'drop' and info.get('landing_z') is not None:
                z_hi_ = float(orig[2]) - 24.0
                z_lo_ = float(info['landing_z'])
                if z_hi_ > z_lo_ + 1e-6:
                    return (float(orig[0]), float(orig[1]), z_hi_, z_lo_)
            return None

        sp_start_node = None
        sp_start_drop = None
        if not start_ents:
            chk['sp_problems'].append('no info_player_start entity found')
            for e_ in spawn_ents:
                o_ = origin(e_)
                n_, n_info = _sp_resolve_spawn(o_[0], o_[1], o_[2], init_only=True)
                if n_ is not None:
                    sp_start_node = n_
                    sp_start_drop = _spawn_drop_seg(o_, n_info)
                    break
        else:
            so = origin(start_ents[0])
            sp_start_node, s_info = _sp_resolve_spawn(so[0], so[1], so[2], init_only=True)
            if sp_start_node is None:
                chk['sp_problems'].append(_sp_spawn_fail_msg('info_player_start', so, s_info))
            else:
                _record_sp_drop('info_player_start', so, s_info)
                sp_start_drop = _spawn_drop_seg(so, s_info)
                extra_poi_nodes.add(sp_start_node)

        coop_nodes = []
        for cidx, ce in enumerate(coop_ents):
            co = origin(ce)
            cn, c_info = _sp_resolve_spawn(co[0], co[1], co[2], init_only=True)
            if cn is None:
                chk['sp_problems'].append(_sp_spawn_fail_msg(f'info_player_coop #{cidx}', co, c_info))
            else:
                _record_sp_drop(f'info_player_coop #{cidx}', co, c_info)
                coop_nodes.append((cidx, tuple(int(round(v)) for v in co), cn, _spawn_drop_seg(co, c_info)))
                extra_poi_nodes.add(cn)

        start2_nodes = []
        for s2idx, s2e in enumerate(start2_ents):
            s2o = origin(s2e)
            s2n, s2_info = _sp_resolve_spawn(s2o[0], s2o[1], s2o[2], init_only=True)
            if s2n is None:
                chk['sp_problems'].append(_sp_spawn_fail_msg(f'info_player_start2 #{s2idx}', s2o, s2_info))
            else:
                _record_sp_drop(f'info_player_start2 #{s2idx}', s2o, s2_info)
                start2_nodes.append((s2idx, tuple(int(round(v)) for v in s2o), s2n, _spawn_drop_seg(s2o, s2_info)))
                extra_poi_nodes.add(s2n)

        def _box_nodes(box, pad_xy=16.0, pad_z_lo=56.0, pad_z_hi=0.0):
            bx0, by0, bz0, bx1, by1, bz1 = box
            out_n = set()
            i0_ = max(0, int(math.floor((bx0 - pad_xy - x0) / C)))
            i1_ = min(nx, int(math.ceil((bx1 + pad_xy - x0) / C)) + 1)
            j0_ = max(0, int(math.floor((by0 - pad_xy - y0) / C)))
            j1_ = min(ny, int(math.ceil((by1 + pad_xy - y0) / C)) + 1)
            for gi_ in range(i0_, i1_):
                for gj_ in range(j0_, j1_):
                    fls_ = sp_colof.get((gi_, gj_))
                    if not fls_:
                        continue
                    for k_ in range(len(fls_)):
                        n_ = sp_nid[(gi_, gj_, k_)]
                        nx_, ny_, nf_ = node_xyz[n_]
                        if (bx0 - pad_xy <= nx_ <= bx1 + pad_xy and by0 - pad_xy <= ny_ <= by1 + pad_xy
                                and bz0 - pad_z_lo < nf_ < bz1 + pad_z_hi):
                            out_n.add(n_)
            return out_n

        plat_spec_sets = [
            (set(ps_.get('src_nodes', ())), set(ps_.get('dst_nodes', ())),
             float(ps_['z_low']), float(ps_['z_top']), ps_.get('clear_cols', ()))
            for ps_ in G['plat_specs']
            if not ps_.get('blocked') and ps_.get('clear_cols')
        ]

        def _drop_hits_pbox(drop_seg, pmn, pmx):
            sx_, sy_, z_hi_, z_lo_ = drop_seg
            return _seg_aabb_intersects((sx_, sy_, z_hi_), (sx_, sy_, z_lo_), pmn, pmx)

        def _drop_hits_box(drop_seg, box_):
            bx0_, by0_, bz0_, bx1_, by1_, bz1_ = box_
            return _drop_hits_pbox(
                drop_seg,
                (bx0_ - 16.0, by0_ - 16.0, bz0_ - 56.0),
                (bx1_ + 16.0, by1_ + 16.0, bz1_),
            )

        def _bsp_reach_without_touching(boxes, graph_, enter=(), start_n=None, start_drop=None, tele_drop_edges=None):
            """Mask of nodes reachable from start_n (default info_player_start) without touching any trigger volume in `boxes`
            (`enter` nodes also count when the trigger is first touched on them)."""
            st_n = sp_start_node if start_n is None else start_n
            pboxes = [
                ((b0[0] - 16.0, b0[1] - 16.0, b0[2] - 56.0), (b1[0] + 16.0, b1[1] + 16.0, b1[2]))
                for b0, b1 in boxes
            ]
            in_tbox = lambda p: any(
                pmn[0] < p[0] < pmx[0] and pmn[1] < p[1] < pmx[1] and pmn[2] < p[2] < pmx[2]
                for pmn, pmx in pboxes
            )
            seg_hits = lambda p0, p1: any(_seg_aabb_intersects(p0, p1, pmn, pmx) for pmn, pmx in pboxes)
            c_n, c_e, x_a = graph_
            seen_ = np.zeros(N_sp, bool)
            if st_n is None or not pboxes:
                return seen_
            if start_drop is not None:
                s_drops = [start_drop] if (isinstance(start_drop, tuple) and len(start_drop) == 4 and not isinstance(start_drop[0], tuple)) else start_drop
                if any(_drop_hits_pbox(ds_, pmn, pmx) for ds_ in s_drops for pmn, pmx in pboxes):
                    return seen_
            if in_tbox(node_xyz[st_n]):
                seen_[st_n] = st_n in enter
                return seen_

            def _touches(pu, pv):
                z_hi = max(pu[2], pv[2])
                pu2, pm = (pu[0], pu[1], z_hi), (pv[0], pv[1], z_hi)
                return ((pv[2] > pu[2] and seg_hits(pu, pu2))
                        or seg_hits(pu2, pm)
                        or (pv[2] < pu[2] and seg_hits(pm, pv)))

            def _ride_touches(u_, v_, pu, pv):
                # The rider travels inside the plat shaft along clear_cols rather than vertically at pu.
                for s_set, d_set, zl_, zt_, ccols in plat_spec_sets:
                    if u_ in s_set and v_ in d_set:
                        for rx_, ry_ in ccols:
                            if (not _touches(pu, (rx_, ry_, zl_))
                                    and not seg_hits((rx_, ry_, zl_), (rx_, ry_, zt_))
                                    and not _touches((rx_, ry_, zt_), pv)):
                                return False
                return True

            seen_[st_n] = True
            dq_t = deque([st_n])
            while dq_t:
                u_ = dq_t.popleft()
                pu = node_xyz[u_]
                edges_u = [(v_, k_) for v_, _, k_ in _sp_edges_of(u_) if v_ not in c_n and (u_, v_) not in c_e]
                ex_u = x_a.get(u_)
                if ex_u:
                    edges_u.extend((v_, k_) for v_, _, k_ in ex_u if v_ not in c_n)
                for v_, k_ in edges_u:
                    if seen_[v_]:
                        continue
                    pv = node_xyz[v_]
                    if k_ == 'tele' and tele_drop_edges:
                        td_segs = tele_drop_edges.get((u_, v_))
                        if td_segs and any(_drop_hits_pbox(ds_, pmn, pmx) for ds_ in td_segs for pmn, pmx in pboxes):
                            continue
                    if in_tbox(pv):
                        if v_ in enter:
                            seen_[v_] = True  # counted, not expanded
                        continue
                    if k_ != 'tele' and (_ride_touches(u_, v_, pu, pv) if k_ == 'plat' else _touches(pu, pv)):
                        continue
                    seen_[v_] = True
                    dq_t.append(v_)
            return seen_

        def _bsp_trigger_fall_nodes(
            box_, reach_mask, cur_graph_,
            closed_raw=(), plat_rides=(), allow_open_pit=False, hurt_boxes=(),
            allow_runoff_land=False, active_door_nodes=None, runoff_live_mask=None, runoff_pairs_out=None,
        ):
            """Return reachable node indices from which stepping/jumping/falling/riding touches a mid-air trigger."""
            bx0_, by0_, bz0_, bx1_, by1_, bz1_ = box_
            pmin = (bx0_ - 16.0, by0_ - 16.0, bz0_ - 56.0)
            pmax = (bx1_ + 16.0, by1_ + 16.0, bz1_)
            c_nodes_, c_edges_, x_adj_ = cur_graph_
            fall_pad = max(144.0, sp_max_gap + 16.0)
            cx_b = 0.5 * (bx0_ + bx1_)
            cy_b = 0.5 * (by0_ + by1_)

            def _runoff_landing_bsp(tx_, ty_, z_enter_f_, uz_):
                gi_t_ = int((tx_ - x0) // C)
                gj_t_ = int((ty_ - y0) // C)
                col_cands = [(gi_t_, gj_t_)]
                if not sp_colof.get((gi_t_, gj_t_)):
                    for di_c, dj_c in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ni_c, nj_c = gi_t_ + di_c, gj_t_ + dj_c
                        if sp_colof.get((ni_c, nj_c)):
                            nx_c, ny_c = cxy(ni_c, nj_c)
                            if (abs(nx_c - tx_) <= 12.0 and abs(ny_c - ty_) <= 12.0
                                    and bx0_ - 16.0 <= nx_c <= bx1_ + 16.0
                                    and by0_ - 16.0 <= ny_c <= by1_ + 16.0):
                                col_cands.append((ni_c, nj_c))
                for cg_i, cg_j in col_cands:
                    fls_ = sp_colof.get((cg_i, cg_j))
                    if not fls_:
                        continue
                    below_ = sorted(
                        ((float(nf_), sp_nid[(cg_i, cg_j, k_)]) for k_, nf_ in enumerate(fls_) if float(nf_) <= z_enter_f_ + 1.0),
                        reverse=True,
                    )
                    v_land = None
                    nf_l = None
                    for nf_c, n_c in below_:
                        if n_c in door_node_owners:
                            if active_door_nodes is not None:
                                if n_c not in active_door_nodes:
                                    continue
                            elif n_c in c_nodes_:
                                continue
                        v_land = n_c
                        nf_l = nf_c
                        break
                    if v_land is None or nf_l >= uz_ - 1e-6 or v_land in c_nodes_:
                        continue
                    if runoff_live_mask is not None and not runoff_live_mask[v_land]:
                        continue
                    lx_, ly_, _ = node_xyz[v_land]
                    z_ent_c = z_enter_f_ + 24.5
                    z_lnd_c = nf_l + 24.5
                    if not _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, tx_, ty_, z_ent_c, tx_, ty_, z_lnd_c):
                        continue
                    if (abs(lx_ - tx_) > 1e-3 or abs(ly_ - ty_) > 1e-3) and not _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, tx_, ty_, z_lnd_c, lx_, ly_, z_lnd_c):
                        continue
                    if closed_raw and any(_seg_aabb_intersects((tx_, ty_, z_ent_c), (tx_, ty_, z_lnd_c), b0, b1) for b0, b1 in closed_raw):
                        continue
                    if hurt_boxes and any(_seg_aabb_intersects((tx_, ty_, z_enter_f_), (tx_, ty_, nf_l), b0, b1) for b0, b1 in hurt_boxes):
                        continue
                    haz_l = False
                    zs_l = z_enter_f_ + 4.0
                    while zs_l > nf_l + 4.0:
                        if _leaf(root0, B.nplane, B.nchild, B.lcont, B.pn, B.pd, tx_, ty_, zs_l) in (-4, -5):
                            haz_l = True
                            break
                        zs_l -= 16.0
                    if (haz_l
                            or _leaf(root0, B.nplane, B.nchild, B.lcont, B.pn, B.pd, tx_, ty_, nf_l + 4.0) in (-4, -5)
                            or _leaf(root0, B.nplane, B.nchild, B.lcont, B.pn, B.pd, tx_, ty_, nf_l + 24.0) in (-4, -5)):
                        continue
                    return v_land
                return None

            hits = []
            for n_ in np.nonzero(reach_mask)[0]:
                u_ = int(n_)
                ux_, uy_, uz_ = node_xyz[u_]
                if u_ not in x_adj_ and not (bx0_ - fall_pad <= ux_ <= bx1_ + fall_pad and by0_ - fall_pad <= uy_ <= by1_ + fall_pad):
                    continue
                # Jump-up touch directly beneath trigger
                if pmin[0] <= ux_ <= pmax[0] and pmin[1] <= uy_ <= pmax[1] and (bz0_ - 56.0 - sp_jump_h) <= uz_ < bz1_:
                    z_up = min(bz0_ - 31.5, uz_ + 24.0 + sp_jump_h)
                    if (z_up >= uz_ + 24.0
                            and _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, ux_, uy_, uz_ + 24.5, ux_, uy_, z_up)):
                        if (not (closed_raw and any(_seg_aabb_intersects((ux_, uy_, uz_ + 24.5), (ux_, uy_, z_up), b0, b1) for b0, b1 in closed_raw))
                                and not (hurt_boxes and any(_seg_aabb_intersects((ux_, uy_, uz_), (ux_, uy_, z_up - 24.0), b0, b1) for b0, b1 in hurt_boxes))):
                            hits.append(u_)
                            continue
                # Swept drop / gap / upward lift edge from u_ passing through trigger box
                hit_e = False
                for v_, _, k_e in _sp_edges_of(u_):
                    if k_e in ('tele', 'plat') or v_ in c_nodes_ or (u_, v_) in c_edges_:
                        continue
                    vx_, vy_, vz_ = node_xyz[v_]
                    if ((vz_ <= uz_ and (_seg_aabb_intersects((ux_, uy_, uz_), (vx_, vy_, uz_), pmin, pmax)
                                         or _seg_aabb_intersects((vx_, vy_, uz_), (vx_, vy_, vz_), pmin, pmax)))
                            or (vz_ > uz_ and (_seg_aabb_intersects((ux_, uy_, uz_), (ux_, uy_, vz_), pmin, pmax)
                                               or _seg_aabb_intersects((ux_, uy_, vz_), (vx_, vy_, vz_), pmin, pmax)))):
                        hits.append(u_)
                        hit_e = True
                        break
                if not hit_e and u_ in x_adj_:
                    for v_, _, k_e in x_adj_[u_]:
                        if k_e in ('tele', 'plat') or v_ in c_nodes_:
                            continue
                        vx_, vy_, vz_ = node_xyz[v_]
                        if ((vz_ <= uz_ and (_seg_aabb_intersects((ux_, uy_, uz_), (vx_, vy_, uz_), pmin, pmax)
                                             or _seg_aabb_intersects((vx_, vy_, uz_), (vx_, vy_, vz_), pmin, pmax)))
                                or (vz_ > uz_ and (_seg_aabb_intersects((ux_, uy_, uz_), (ux_, uy_, vz_), pmin, pmax)
                                                   or _seg_aabb_intersects((ux_, uy_, vz_), (vx_, vy_, vz_), pmin, pmax)))):
                            hits.append(u_)
                            hit_e = True
                            break
                if hit_e:
                    continue
                # Open-pit fall-in (exits over lava/void) or horizontal run-off drop with landing-floor validation
                if (allow_open_pit or allow_runoff_land) and uz_ >= bz0_ - 56.0:
                    tx0_ = min(max(ux_, bx0_ + 1.0), bx1_ - 1.0) if (bx1_ - bx0_) > 2.0 else cx_b
                    ty0_ = min(max(uy_, by0_ + 1.0), by1_ - 1.0) if (by1_ - by0_) > 2.0 else cy_b
                    t_cands = [(tx0_, ty0_)]
                    if not allow_open_pit and allow_runoff_land and (cx_b != tx0_ or cy_b != ty0_):
                        t_cands.append((cx_b, cy_b))
                    u_hit_r = False
                    for tx_, ty_ in t_cands:
                        dist_h = math.hypot(tx_ - ux_, ty_ - uy_)
                        if not sp_custom_g and dist_h > sp_max_gap:
                            continue
                        z_start = uz_ + 24.5
                        z_enter_f = min(uz_, float(bz1_) - 1.0)
                        if not allow_open_pit and allow_runoff_land and _solid1(roots, B.cplane, B.cchild, B.pn, B.pd, tx_, ty_, z_enter_f + 24.5):
                            for z_try in (min(uz_, float(bz1_) - 56.0), min(uz_, float(bz0_)), min(uz_, float(bz0_) - 24.0), min(uz_, float(bz0_) - 55.0)):
                                if z_try >= float(bz0_) - 55.5 and not _solid1(roots, B.cplane, B.cchild, B.pn, B.pd, tx_, ty_, z_try + 24.5):
                                    z_enter_f = z_try
                                    break
                        z_enter = min(z_start, z_enter_f + 24.5)
                        v_land = None
                        if not allow_open_pit and allow_runoff_land:
                            v_land = _runoff_landing_bsp(tx_, ty_, z_enter_f, uz_)
                            if v_land is None:
                                continue
                        if not sp_custom_g:
                            if dist_h <= sp_max_gap:
                                if (not (closed_raw and (any(_seg_aabb_intersects((ux_, uy_, z_start), (tx_, ty_, z_start), b0, b1) for b0, b1 in closed_raw)
                                                         or any(_seg_aabb_intersects((tx_, ty_, z_start), (tx_, ty_, z_enter), b0, b1) for b0, b1 in closed_raw)))
                                        and not (hurt_boxes and (any(_seg_aabb_intersects((ux_, uy_, uz_), (tx_, ty_, uz_), b0, b1) for b0, b1 in hurt_boxes)
                                                                 or any(_seg_aabb_intersects((tx_, ty_, uz_), (tx_, ty_, z_enter_f), b0, b1) for b0, b1 in hurt_boxes)))
                                        and _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, ux_, uy_, z_start, tx_, ty_, z_start)
                                        and _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, tx_, ty_, z_start, tx_, ty_, z_enter)):
                                    if not u_hit_r:
                                        hits.append(u_)
                                        u_hit_r = True
                                    if v_land is not None and runoff_pairs_out is not None:
                                        runoff_pairs_out.append((u_, v_land))
                                    if allow_open_pit or runoff_pairs_out is None or runoff_live_mask is not None:
                                        break
                        else:
                            hr_u = float(_climb_headroom1(roots, B.cplane, B.cchild, B.pn, B.pd, ux_, uy_, z_start, sp_jump_h + 8.0))
                            if hr_u >= 0.0:
                                # First step (16u) toward the trigger sits within takeoff hull reach and
                                # can clip the initial upward jump; downstream ceilings are checked by the arc.
                                if dist_h > 16.0:
                                    ux1_ = ux_ + (tx_ - ux_) * (16.0 / dist_h)
                                    uy1_ = uy_ + (ty_ - uy_) * (16.0 / dist_h)
                                    if not _solid1(roots, B.cplane, B.cchild, B.pn, B.pd, ux1_, uy1_, z_start):
                                        hr1_ = float(_climb_headroom1(roots, B.cplane, B.cchild, B.pn, B.pd, ux1_, uy1_, z_start, sp_jump_h + 8.0))
                                        if 0.0 <= hr1_ < hr_u:
                                            hr_u = hr1_
                                lf_ent = z_enter_f
                                if allow_open_pit and _solid1(roots, B.cplane, B.cchild, B.pn, B.pd, tx_, ty_, lf_ent + 24.5) and float(bz0_) < lf_ent:
                                    lf_ent = float(bz0_)
                                dz_pit = lf_ent - uz_
                                pit_lim = _sp_max_gap(sp_gravity, base_gap=128.0, dz=dz_pit, h_ceil=hr_u)
                                arc_hit = False
                                if dist_h < 1e-6:
                                    z_ent_c = lf_ent + 24.5
                                    if (not (closed_raw and any(_seg_aabb_intersects((ux_, uy_, z_start), (ux_, uy_, z_ent_c), b0, b1) for b0, b1 in closed_raw))
                                            and not (hurt_boxes and any(_seg_aabb_intersects((ux_, uy_, uz_), (ux_, uy_, lf_ent), b0, b1) for b0, b1 in hurt_boxes))
                                            and _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, ux_, uy_, z_start, ux_, uy_, z_ent_c)):
                                        arc_hit = True
                                else:
                                    nseg_p = max(4, min(16, int(math.ceil(dist_h / 16.0))))
                                    if dist_h <= pit_lim and _sp_gap_arc_clear(
                                        roots, B.cplane, B.cchild, B.pn, B.pd,
                                        ux_, uy_, uz_, tx_, ty_, lf_ent, sp_gravity, hr_u, nseg_p,
                                    ):
                                        if not closed_raw and not hurt_boxes:
                                            arc_hit = True
                                        else:
                                            qx0_, qy0_, qz0_, qf0_ = ux_, uy_, z_start, uz_
                                            clr_d = True
                                            for seg_ in range(1, nseg_p + 1):
                                                u_s = seg_ / nseg_p
                                                qx1_ = ux_ + (tx_ - ux_) * u_s
                                                qy1_ = uy_ + (ty_ - uy_) * u_s
                                                qf1_ = lf_ent if seg_ == nseg_p else _jump_arc_z(uz_, lf_ent, u_s, g=sp_gravity, h_ceil=hr_u)
                                                qz1_ = qf1_ + 24.5
                                                if ((closed_raw and any(_seg_aabb_intersects((qx0_, qy0_, qz0_), (qx1_, qy1_, qz1_), b0, b1) for b0, b1 in closed_raw))
                                                        or (hurt_boxes and any(_seg_aabb_intersects((qx0_, qy0_, qf0_), (qx1_, qy1_, qf1_), b0, b1) for b0, b1 in hurt_boxes))):
                                                    clr_d = False
                                                    break
                                                qx0_, qy0_, qz0_, qf0_ = qx1_, qy1_, qz1_, qf1_
                                            arc_hit = clr_d
                                    if not arc_hit and dz_pit < -1e-6:
                                        # Walk-off drop (no jump, v0_z=0) into a strictly lower pit trigger
                                        t_fall = math.sqrt(2.0 * (-dz_pit) / sp_gravity)
                                        walk_lim = min(1024.0, 128.0 * (t_fall / (2.0 * JUMP_SPEED / GRAVITY)))
                                        if dist_h <= walk_lim:
                                            d_edge = min(16.0, dist_h)
                                            rem_h = dist_h - d_edge
                                            qx0_, qy0_, qz0_, qf0_ = ux_, uy_, z_start, uz_
                                            clr_w = True
                                            for seg_ in range(1, nseg_p + 1):
                                                u_s = seg_ / nseg_p
                                                d_s = dist_h * u_s
                                                qx1_ = ux_ + (tx_ - ux_) * u_s
                                                qy1_ = uy_ + (ty_ - uy_) * u_s
                                                if seg_ == nseg_p:
                                                    zf1_ = lf_ent
                                                elif d_s <= d_edge + 1e-6 or rem_h <= 1e-6:
                                                    zf1_ = uz_
                                                else:
                                                    u_d = (d_s - d_edge) / rem_h
                                                    zf1_ = uz_ + dz_pit * u_d * u_d
                                                qz1_ = zf1_ + 24.5
                                                if ((closed_raw and any(_seg_aabb_intersects((qx0_, qy0_, qz0_), (qx1_, qy1_, qz1_), b0, b1) for b0, b1 in closed_raw))
                                                        or (hurt_boxes and any(_seg_aabb_intersects((qx0_, qy0_, qf0_), (qx1_, qy1_, zf1_), b0, b1) for b0, b1 in hurt_boxes))
                                                        or not _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, qx0_, qy0_, qz0_, qx1_, qy1_, qz1_)):
                                                    clr_w = False
                                                    break
                                                qx0_, qy0_, qz0_, qf0_ = qx1_, qy1_, qz1_, zf1_
                                            arc_hit = clr_w
                                if arc_hit:
                                    if not u_hit_r:
                                        hits.append(u_)
                                        u_hit_r = True
                                    if v_land is not None and runoff_pairs_out is not None:
                                        runoff_pairs_out.append((u_, v_land))
                                    if allow_open_pit or runoff_pairs_out is None or runoff_live_mask is not None:
                                        break
            # Riding an active func_plat vertically through a mid-shaft trigger (even when a closed
            # door flush with the top of the shaft currently blocks stepping off onto top dst nodes).
            for ps_ in plat_rides:
                pz_lo = float(ps_['z_low'])
                pz_hi = float(ps_['z_top'])
                if not (pz_lo <= pmax[2] and pz_hi >= pmin[2]):
                    continue
                r_sn = [sn for sn in ps_.get('src_nodes', ()) if reach_mask[sn]]
                if not r_sn:
                    continue
                z_hit_ = max(pz_lo, min(pz_hi, bz0_))
                for rx_, ry_ in ps_.get('clear_cols', ()):
                    if pmin[0] < rx_ < pmax[0] and pmin[1] < ry_ < pmax[1]:
                        if (not (closed_raw and any(_seg_aabb_intersects((rx_, ry_, pz_lo + 24.5), (rx_, ry_, z_hit_ + 24.5), b0, b1) for b0, b1 in closed_raw))
                                and not (hurt_boxes and any(_seg_aabb_intersects((rx_, ry_, pz_lo), (rx_, ry_, z_hit_), b0, b1) for b0, b1 in hurt_boxes))):
                            hits.extend(r_sn)
                            break
            return hits

        def _bsp_los_from_reach(reach_mask, tx, ty, tz, closed_raw=()):
            r_ids = np.nonzero(reach_mask)[0]
            if not len(r_ids):
                return False
            cands = []
            max_r2 = 2048.0 * 2048.0
            for n in r_ids:
                rx, ry, rf = node_xyz[int(n)]
                rez = rf + EYE
                d2 = (rx - tx) ** 2 + (ry - ty) ** 2 + (rez - tz) ** 2
                if d2 <= max_r2:
                    cands.append((d2, rx, ry, rez))
            if not cands:
                return False
            cands.sort()
            tested = list(cands[:16])
            if len(cands) > 16:
                buckets = {}
                for item in cands[16:]:
                    d2, rx, ry, rez = item
                    ang_s = int(((math.atan2(ry - ty, rx - tx) + math.pi) / (2.0 * math.pi)) * 16.0) & 15
                    dband = min(7, int(math.sqrt(d2) // 256.0))
                    key = (ang_s, dband)
                    pair = buckets.get(key)
                    if pair is None:
                        buckets[key] = [item, item]
                    else:
                        if rez < pair[0][3] or (rez == pair[0][3] and d2 > pair[0][0]):
                            pair[0] = item
                        if rez > pair[1][3] or (rez == pair[1][3] and d2 > pair[1][0]):
                            pair[1] = item
                for lo_c, hi_c in buckets.values():
                    tested.append(lo_c)
                    if hi_c is not lo_c:
                        tested.append(hi_c)
            for _d2, rx, ry, rez in tested:
                if closed_raw and any(_seg_aabb_intersects((rx, ry, rez), (tx, ty, tz), bmin, bmax) for bmin, bmax in closed_raw):
                    continue
                if _los_multi_exact(roots0, B.nplane, B.nchild, B.lcont, B.pn, B.pd, rx, ry, rez, tx, ty, tz):
                    return True
            return False

        def _bsp_button_touch_nodes(box_, stance_, reach_mask, closed_raw=()):
            """Return reachable nodes that can touch `box_` (standing stance, plus ceiling-checked
            gravity-scaled jump-up touch when `sp_jump_h > JUMP`)."""
            bcx_ = 0.5 * (box_[0] + box_[3])
            bcy_ = 0.5 * (box_[1] + box_[4])
            bcz_ = 0.5 * (box_[2] + box_[5])
            hits_ = []
            for n_ in stance_:
                if not reach_mask[n_]:
                    continue
                rx_, ry_, rf_ = node_xyz[n_]
                pz_ = rf_ + 32.0
                if closed_raw and any(_seg_aabb_intersects((rx_, ry_, pz_), (bcx_, bcy_, bcz_), bmin, bmax) for bmin, bmax in closed_raw):
                    continue
                if _los_multi_exact(roots0, B.nplane, B.nchild, B.lcont, B.pn, B.pd, rx_, ry_, pz_, bcx_, bcy_, bcz_):
                    hits_.append(n_)
            if sp_jump_h > float(JUMP) + 1e-6:
                jcands = _box_nodes(box_, pad_xy=48.0, pad_z_lo=56.0 + sp_jump_h, pad_z_hi=32.0) - stance_
                for n_ in jcands:
                    if not reach_mask[n_]:
                        continue
                    rx_, ry_, rf_ = node_xyz[n_]
                    z_up = min(float(box_[2]) - 31.5, rf_ + 24.0 + sp_jump_h)
                    if z_up < rf_ + 24.0:
                        continue
                    if not _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, rx_, ry_, rf_ + 24.5, rx_, ry_, z_up):
                        continue
                    if closed_raw and any(_seg_aabb_intersects((rx_, ry_, rf_ + 24.5), (rx_, ry_, z_up), bmin, bmax) for bmin, bmax in closed_raw):
                        continue
                    pz_j = z_up + 8.0
                    if closed_raw and any(_seg_aabb_intersects((rx_, ry_, pz_j), (bcx_, bcy_, bcz_), bmin, bmax) for bmin, bmax in closed_raw):
                        continue
                    if _los_multi_exact(roots0, B.nplane, B.nchild, B.lcont, B.pn, B.pd, rx_, ry_, pz_j, bcx_, bcy_, bcz_):
                        hits_.append(n_)
            return hits_

        door_defs = []
        door_stay_open = set()  # func_door eidx with wait < 0 and not DOOR_TOGGLE (permanently leave init)
        door_delay = {}
        button_defs = []
        button_delay = {}
        secret_door_boxes = []
        episode_gate_defs = []  # (eidx, box, ep_bits, tn, sf, lbl)
        boss_gate_defs = []     # (eidx, box, tn, sf, lbl)
        exit_triggers = []
        brush_triggers = []
        relay_triggers = []
        btrig_delay = {}
        relay_delay = {}
        counter_delay = {}
        counter_triggers = []
        key_items = []
        wired_items = []
        wired_monsters = []
        monster_teles = []  # (tname, sf, box, dst_node, (ox, oy, oz), tcells)
        triggered_plats = [ps for ps in G['plat_specs'] if ps.get('triggered')]
        untriggered_plats = [
            ps for ps in G['plat_specs']
            if not ps.get('blocked') and not ps.get('triggered') and ps.get('clear_cols')
        ]
        gated_teles = []
        tele_defs = []    # (eidx, tname, sf, box, tcells_sorted, dn_t, dest_drop_t)
        rejected_teles = []  # (eidx, target, tname, sf, box, tcells_sorted, dest_orig, fail_kind)
        shaft_teles = []  # (eidx, tname, sf, box, dst_node, dest_drop) for all trigger_teleport volumes (incl. mid-air)
        sp_tele_dest = {
            e.get('targetname'): (origin(e), e.get('classname'))
            for e in B.ents
            if e.get('classname') in ('info_teleport_destination', 'info_notnull', 'info_null') and e.get('targetname')
        }

        def _sp_resolve_tele_dest(to_, dcls_t_):
            """Resolve an SP teleporter destination (preserving +27u QuakeC offset), falling back to
            unobstructed vertical drop-to-floor resolution while rejecting clipped/hazard/hurt/void targets.
            Returns (dest_node_or_None, drop_seg_or_None, fail_kind_or_None)."""
            z_eff_ = float(to_[2]) + (27.0 if dcls_t_ == 'info_teleport_destination' else 0.0)
            n_near_ = _sp_node_near(to_[0], to_[1], z_eff_, init_only=False)
            if n_near_ is not None and ((z_eff_ - 24.0) - float(node_xyz[n_near_][2])) <= 16.0:
                z_clr_ = None
                for dz_u in range(0, 18):
                    zt_ = z_eff_ + dz_u
                    if not _solid1(roots, B.cplane, B.cchild, B.pn, B.pd, to_[0], to_[1], zt_):
                        z_clr_ = zt_
                        break
                if z_clr_ is None:
                    return None, None, 'clipped'
                if _leaf(root0, B.nplane, B.nchild, B.lcont, B.pn, B.pd, to_[0], to_[1], z_clr_ - 20.0) in (-4, -5):
                    return None, None, 'hazard'
                if (sp_uncond_tele_hurts
                        and _hull_swept_hits_hurt(
                            to_[0], to_[1],
                            min(z_clr_ - 24.0, float(node_xyz[n_near_][2])),
                            z_clr_ - 24.0,
                            sp_uncond_tele_hurts,
                        ) is not None):
                    return None, None, 'hurt'
                return n_near_, None, None
            dn_, tinfo_ = _sp_resolve_spawn(
                to_[0], to_[1], z_eff_, init_only=True, lethal_hurt_boxes=sp_uncond_tele_hurts,
            )
            if dn_ is None:
                return None, None, (tinfo_.get('kind') or 'off_floor')
            return dn_, _spawn_drop_seg((to_[0], to_[1], z_eff_), tinfo_), None

        for eidx, e in enumerate(B.ents):
            cl = e.get('classname', '')
            sf = int(float(e.get('spawnflags', 0) or 0))
            tn = (e.get('targetname') or '').strip()
            tg = (e.get('target') or '').strip()
            kt = (e.get('killtarget') or '').strip()
            hlth = float(e.get('health', 0) or 0)
            if cl in ('func_door', 'func_door_secret'):
                box = _bsp_submodel_box(e)
                if box is None:
                    continue
                bx0, by0, bz0, bx1, by1, bz1 = box
                lbl = f'{cl} #{eidx} at ({bx0:g},{by0:g})..({bx1:g},{by1:g}) z={bz0:g}..{bz1:g}'
                ddel_ = max(0.0, float(e.get('delay', 0) or 0))
                if ddel_ > 0.0:
                    door_delay[eidx] = ddel_
                if cl == 'func_door':
                    key_req = 'silver' if (sf & 16) else ('gold' if (sf & 8) else None)
                    start_open_ = bool(sf & 1)
                    wait_d = float(e.get('wait', 3) if e.get('wait') is not None else 3)
                    if wait_d < 0 and not (sf & 32):
                        door_stay_open.add(eidx)
                    door_defs.append((eidx, cl, box, key_req, tn, hlth, start_open_, False, sf, tg, kt, lbl))
                else:
                    door_defs.append((eidx, cl, box, None, tn, hlth, False, bool(sf & 16), sf, tg, kt, lbl))
                    secret_door_boxes.append(((bx0 - 15.5, by0 - 15.5, bz0 - 55.5), (bx1 + 15.5, by1 + 15.5, bz1 - 0.5)))
            elif cl == 'func_button':
                box = _bsp_submodel_box(e)
                if box is None:
                    continue
                wait = float(e.get('wait', 1) if e.get('wait') is not None else 1)
                bdel_ = max(0.0, float(e.get('delay', 0) or 0))
                if bdel_ > 0.0:
                    button_delay[eidx] = bdel_
                stance = _box_nodes(box, pad_xy=48.0, pad_z_lo=64.0, pad_z_hi=32.0)
                extra_poi_nodes.update(stance)
                button_defs.append((eidx, box, tn, tg, kt, hlth, wait, sf, stance))
            elif cl == 'func_episodegate':
                box = _bsp_submodel_box(e)
                if box is None:
                    continue
                bx0, by0, bz0, bx1, by1, bz1 = box
                lbl = f'{cl} #{eidx} at ({bx0:g},{by0:g})..({bx1:g},{by1:g}) z={bz0:g}..{bz1:g}'
                episode_gate_defs.append((eidx, box, sf & 15, tn, sf, lbl))
            elif cl == 'func_bossgate':
                box = _bsp_submodel_box(e)
                if box is None:
                    continue
                bx0, by0, bz0, bx1, by1, bz1 = box
                lbl = f'{cl} #{eidx} at ({bx0:g},{by0:g})..({bx1:g},{by1:g}) z={bz0:g}..{bz1:g}'
                boss_gate_defs.append((eidx, box, tn, sf, lbl))
                extra_poi_nodes.update(_box_nodes(box, pad_xy=32.0, pad_z_lo=56.0, pad_z_hi=0.0))
            elif cl == 'trigger_changelevel':
                box = _bsp_submodel_box(e)
                if box is None:
                    continue
                ecells = _box_nodes(box, pad_xy=16.0, pad_z_lo=56.0, pad_z_hi=0.0)
                extra_poi_nodes.update(ecells)
                exit_triggers.append((eidx, box, sf, ecells))
            elif cl == 'trigger_setskill':
                box = _bsp_submodel_box(e)
                if box is None:
                    continue
                scells = _box_nodes(box, pad_xy=16.0, pad_z_lo=56.0, pad_z_hi=0.0)
                extra_poi_nodes.update(scells)
            elif cl in ('trigger_once', 'trigger_multiple', 'trigger_secret'):
                box = _bsp_submodel_box(e)
                if box is None:
                    continue
                tcells = _box_nodes(box, pad_xy=16.0, pad_z_lo=56.0, pad_z_hi=0.0)
                if cl == 'trigger_secret':
                    extra_poi_nodes.update(tcells)
                wait = float(e.get('wait', 0.2) if e.get('wait') is not None else 0.2)
                reusable = (cl == 'trigger_multiple' and wait >= 0)
                tdel_ = max(0.0, float(e.get('delay', 0) or 0))
                if tdel_ > 0.0:
                    btrig_delay[eidx] = tdel_
                brush_triggers.append((eidx, cl, box, tn, tg, kt, bool(sf & 1), hlth, reusable, sf, tcells))
            elif cl == 'trigger_relay':
                rdel_ = max(0.0, float(e.get('delay', 0) or 0))
                if rdel_ > 0.0:
                    relay_delay[eidx] = rdel_
                relay_triggers.append((eidx, tn, tg, kt, sf))
            elif cl == 'trigger_counter':
                cdel_ = max(0.0, float(e.get('delay', 0) or 0))
                if cdel_ > 0.0:
                    counter_delay[eidx] = cdel_
                cnt = int(float(e.get('count', 2) or 2))
                if cnt <= 0:
                    cnt = 2
                counter_triggers.append((eidx, tn, tg, kt, cnt, sf, f'trigger_counter #{eidx}'))
            elif cl in ('item_key1', 'item_key2') or (cl.startswith(('item_', 'weapon_')) and (tg or kt)):
                o = origin(e)
                cx_, cy_ = _item_center_xy(cl, o)
                ni = _sp_node_near(cx_, cy_, _item_hull1_z(cl, o))
                icells = {ni} if ni is not None else set()
                if cl == 'item_key1':
                    key_items.append((eidx, 'silver', sf, icells, tg, kt))
                elif cl == 'item_key2':
                    key_items.append((eidx, 'gold', sf, icells, tg, kt))
                else:
                    wired_items.append((eidx, sf, icells, tg, kt))
            elif cl == 'trigger_teleport':
                box = _bsp_submodel_box(e)
                dinfo_t = sp_tele_dest.get(tg)
                if box is not None and dinfo_t is not None:
                    to, dcls_t = dinfo_t
                    z_eff_t = float(to[2]) + (27.0 if dcls_t == 'info_teleport_destination' else 0.0)
                    dn_t, dest_drop_t, fail_kind_t = _sp_resolve_tele_dest(to, dcls_t)
                    tcells_t = _box_nodes(box, pad_xy=16.0, pad_z_lo=56.01, pad_z_hi=0.01)
                    tcells_sorted = sorted(tcells_t)
                    shaft_teles.append((eidx, tn, sf, box, dn_t, dest_drop_t))
                    tele_defs.append((eidx, tn, sf, box, tcells_sorted, dn_t, dest_drop_t, (float(to[0]), float(to[1]), float(to[2])), tg))
                    if dn_t is None:
                        rejected_teles.append((eidx, tg, tn, sf, box, tcells_sorted, (float(to[0]), float(to[1]), float(to[2])), fail_kind_t))
                    if (sf & 1) == 0:  # not PLAYER_ONLY: monsters can teleport in from closets
                        monster_teles.append((tn, sf, box, dn_t, (float(to[0]), float(to[1]), z_eff_t), tcells_t))
                    if dn_t is not None and tcells_t:
                        if tn:
                            gated_teles.append((tn, sf, tcells_sorted, dn_t))
                        elif dn_t >= N_static:
                            for s_t in tcells_t:
                                door_base_adj[s_t].append((dn_t, 0.0, 'tele'))
                            door_teles.append((tcells_sorted, dn_t))
                        else:
                            for s_t in tcells_t:
                                if s_t >= N_static:
                                    door_base_adj[s_t].append((dn_t, 0.0, 'tele'))
            elif cl.startswith('monster_') and (tg or kt):
                if cl == 'monster_zombie' and (sf & 1):
                    continue
                o = origin(e)
                mn = _sp_node_near(o[0], o[1], o[2])
                wired_monsters.append((eidx, cl, float(o[0]), float(o[1]), float(o[2]), tn, tg, kt, sf, mn))

        chk['sp_exits'] = len(exit_triggers)
        if not exit_triggers:
            chk['sp_problems'].append('no trigger_changelevel exit found')

        def _bsp_has_skill_flags():
            sfs = ([x[2] for x in key_items] + [x[1] for x in wired_items]
                   + [x[8] for x in wired_monsters] + [x[8] for x in door_defs]
                   + [x[7] for x in button_defs] + [int(p.get('spawnflags', 0) or 0) for p in triggered_plats]
                   + [x[4] for x in episode_gate_defs] + [x[3] for x in boss_gate_defs]
                   + [x[1] for x in gated_teles] + [x[9] for x in brush_triggers]
                   + [x[4] for x in relay_triggers] + [x[5] for x in counter_triggers]
                   + [x[2] for x in exit_triggers] + [x[4] for x in hurt_defs])
            return any((sf & 1792) != 0 for sf in sfs)

        _long_sp_edges = []
        if sp_max_gap > 128.0:
            for u_l in range(N_sp):
                pu_l = node_xyz[u_l]
                for v_l, _, k_l in _sp_edges_of(u_l):
                    if k_l == 'tele':
                        continue
                    pv_l = node_xyz[v_l]
                    if abs(pv_l[0] - pu_l[0]) > 144.0 or abs(pv_l[1] - pu_l[1]) > 144.0:
                        _long_sp_edges.append((
                            u_l, v_l,
                            min(pu_l[0], pv_l[0]), min(pu_l[1], pv_l[1]), min(pu_l[2], pv_l[2]),
                            max(pu_l[0], pv_l[0]), max(pu_l[1], pv_l[1]), max(pu_l[2], pv_l[2]),
                        ))

        _box_blk_cache = {}
        def _box_blocked(bmin, bmax):
            key = (bmin, bmax)
            hit = _box_blk_cache.get(key)
            if hit is not None:
                return hit
            bnodes = set()
            bedges = set()
            i0_ = max(0, int(math.floor((bmin[0] - x0) / C)))
            i1_ = min(nx, int(math.ceil((bmax[0] - x0) / C)) + 1)
            j0_ = max(0, int(math.floor((bmin[1] - y0) / C)))
            j1_ = min(ny, int(math.ceil((bmax[1] - y0) / C)) + 1)
            for gi_ in range(i0_, i1_):
                for gj_ in range(j0_, j1_):
                    fls_ = sp_colof.get((gi_, gj_))
                    if not fls_:
                        continue
                    for k_ in range(len(fls_)):
                        n_ = sp_nid[(gi_, gj_, k_)]
                        nx_, ny_, nf_v = node_xyz[n_]
                        if bmin[0] < nx_ < bmax[0] and bmin[1] < ny_ < bmax[1] and bmin[2] < nf_v < bmax[2]:
                            bnodes.add(n_)
            # Normal edges originating near the box (within 144u) + any longer low-grav gap edges
            ei0_ = max(0, int(math.floor((bmin[0] - 144.0 - x0) / C)))
            ei1_ = min(nx, int(math.ceil((bmax[0] + 144.0 - x0) / C)) + 1)
            ej0_ = max(0, int(math.floor((bmin[1] - 144.0 - y0) / C)))
            ej1_ = min(ny, int(math.ceil((bmax[1] + 144.0 - y0) / C)) + 1)
            for gi_ in range(ei0_, ei1_):
                for gj_ in range(ej0_, ej1_):
                    fls_ = sp_colof.get((gi_, gj_))
                    if not fls_:
                        continue
                    for k_ in range(len(fls_)):
                        u_ = sp_nid[(gi_, gj_, k_)]
                        if u_ in bnodes:
                            continue
                        pu_ = node_xyz[u_]
                        for v_, _, k_e in _sp_edges_of(u_):
                            if v_ in bnodes or k_e == 'tele':
                                continue
                            pv_ = node_xyz[v_]
                            z_hi = pu_[2] if pu_[2] >= pv_[2] else pv_[2]
                            pu_h = (pu_[0], pu_[1], z_hi)
                            pv_h = (pv_[0], pv_[1], z_hi)
                            if ((pv_[2] > pu_[2] and _seg_aabb_intersects(pu_, pu_h, bmin, bmax))
                                    or _seg_aabb_intersects(pu_h, pv_h, bmin, bmax)
                                    or (pv_[2] < pu_[2] and _seg_aabb_intersects(pv_h, pv_, bmin, bmax))):
                                bedges.add((u_, v_))
            for u_, v_, ex0, ey0, ez0, ex1, ey1, ez1 in _long_sp_edges:
                if u_ in bnodes or v_ in bnodes or (u_, v_) in bedges:
                    continue
                if ex1 < bmin[0] or ex0 > bmax[0] or ey1 < bmin[1] or ey0 > bmax[1] or ez1 < bmin[2] or ez0 > bmax[2]:
                    continue
                pu_ = node_xyz[u_]
                pv_ = node_xyz[v_]
                z_hi = pu_[2] if pu_[2] >= pv_[2] else pv_[2]
                pu_h = (pu_[0], pu_[1], z_hi)
                pv_h = (pv_[0], pv_[1], z_hi)
                if ((pv_[2] > pu_[2] and _seg_aabb_intersects(pu_, pu_h, bmin, bmax))
                        or _seg_aabb_intersects(pu_h, pv_h, bmin, bmax)
                        or (pv_[2] < pu_[2] and _seg_aabb_intersects(pv_h, pv_, bmin, bmax))):
                    bedges.add((u_, v_))
            res_b = (bnodes, bedges)
            _box_blk_cache[key] = res_b
            return res_b

        def _build_sp_graph(closed_boxes, fired_targets, active_plats, active_gteles, active_door_nodes=None, active_lift_adj=None, cut_jump_adj=None, tele_redirects=None, hurt_boxes=(), blocked_tele_pairs=None):
            closed_nodes = set()
            closed_edges = set()
            if active_door_nodes is None:
                active_door_nodes = ()
            for dn_ in door_node_owners:
                if dn_ not in active_door_nodes:
                    closed_nodes.add(dn_)
            for bmin, bmax in closed_boxes:
                bn_, be_ = _box_blocked(bmin, bmax)
                closed_nodes.update(bn_)
                closed_edges.update(be_)
            if blocked_tele_pairs:
                closed_edges.update(blocked_tele_pairs)
            if hurt_boxes and untriggered_plats:
                for ps in untriggered_plats:
                    zl_p, zt_p = float(ps['z_low']), float(ps['z_top'])
                    if all(
                        any(_seg_aabb_intersects((rx_p, ry_p, zl_p), (rx_p, ry_p, zt_p), b0, b1) for b0, b1 in hurt_boxes)
                        for rx_p, ry_p in ps['clear_cols']
                    ):
                        for u_p in ps.get('src_nodes', ()):
                            for v_p in ps.get('dst_nodes', ()):
                                if u_p != v_p:
                                    closed_edges.add((u_p, v_p))
            extra_adj = defaultdict(list)
            for ps in active_plats:
                ptn = ps.get('targetname') or ''
                if ptn and ptn not in fired_targets:
                    continue
                if hurt_boxes and ps.get('clear_cols'):
                    zl_p, zt_p = float(ps['z_low']), float(ps['z_top'])
                    if all(
                        any(_seg_aabb_intersects((rx_p, ry_p, zl_p), (rx_p, ry_p, zt_p), b0, b1) for b0, b1 in hurt_boxes)
                        for rx_p, ry_p in ps['clear_cols']
                    ):
                        continue
                for u, v, cost in (ps.get('gated_edges') or ()):
                    if u not in closed_nodes and v not in closed_nodes:
                        extra_adj[u].append((v, cost, 'plat'))
            def _tele_land(dst_):
                """Where a teleport to dst_ ends up: the floor below when the door floor at dst_ is gone (or None)."""
                if dst_ is None:
                    return None
                if dst_ not in door_node_owners or dst_ in active_door_nodes:
                    return None if dst_ in closed_nodes else dst_
                gi_, gj_, dz_ = sp_floor_nodes[dst_]
                dx_, dy_, _ = node_xyz[dst_]
                fls_ = sp_colof.get((gi_, gj_))
                if not fls_:
                    return None
                below_ = [
                    (nf_, sp_nid[(gi_, gj_, k_)])
                    for k_, nf_ in enumerate(fls_)
                    if nf_ < dz_
                    and not (sp_nid[(gi_, gj_, k_)] in door_node_owners and sp_nid[(gi_, gj_, k_)] not in active_door_nodes)
                ]
                if not below_:
                    return None
                z_, n_ = max(below_)
                if (n_ in closed_nodes
                        or not _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, dx_, dy_, dz_ + 24.5, dx_, dy_, z_ + 24.5)
                        or any(_seg_aabb_intersects((dx_, dy_, dz_), (dx_, dy_, z_), b0, b1) for b0, b1 in closed_boxes)):
                    return None
                return n_

            if tele_redirects:
                for (u_r, old_d), new_d in tele_redirects.items():
                    closed_edges.add((u_r, old_d))
                    if u_r not in closed_nodes and (not blocked_tele_pairs or (u_r, new_d) not in blocked_tele_pairs):
                        land_r = _tele_land(new_d)
                        if land_r is not None:
                            extra_adj[u_r].append((land_r, 0.0, 'tele'))
            for src_d, dst_d in door_teles:
                if dst_d not in active_door_nodes:
                    land_ = _tele_land(dst_d)
                    if land_ is not None:
                        for u in src_d:
                            if (u not in closed_nodes
                                    and (not tele_redirects or (u, dst_d) not in tele_redirects)
                                    and (not blocked_tele_pairs or (u, dst_d) not in blocked_tele_pairs)):
                                extra_adj[u].append((land_, 0.0, 'tele'))
            for tname, _tsf, src_g, dst_g in active_gteles:
                dst_g_raw = dst_g
                dst_g = _tele_land(dst_g) if tname in fired_targets else None
                if dst_g is not None:
                    for u in src_g:
                        if u not in closed_nodes and (not blocked_tele_pairs or (u, dst_g_raw) not in blocked_tele_pairs):
                            extra_adj[u].append((dst_g, 0.0, 'tele'))
            if active_lift_adj:
                for u_, vlist_ in active_lift_adj.items():
                    if u_ in closed_nodes:
                        continue
                    for v_ in vlist_:
                        if v_ not in closed_nodes:
                            extra_adj[u_].append((v_, 16.0, 'door_lift'))
            if cut_jump_adj:
                for u_, vlist_ in cut_jump_adj.items():
                    if u_ in closed_nodes:
                        continue
                    pu_ = node_xyz[u_]
                    for v_ in vlist_:
                        if v_ in closed_nodes:
                            continue
                        if closed_boxes:
                            pv_ = node_xyz[v_]
                            z_hi = pu_[2] if pu_[2] >= pv_[2] else pv_[2]
                            pu_h = (pu_[0], pu_[1], z_hi)
                            pv_h = (pv_[0], pv_[1], z_hi)
                            if any(
                                (pv_[2] > pu_[2] and _seg_aabb_intersects(pu_, pu_h, b0, b1))
                                or _seg_aabb_intersects(pu_h, pv_h, b0, b1)
                                or (pv_[2] < pu_[2] and _seg_aabb_intersects(pv_h, pv_, b0, b1))
                                for b0, b1 in closed_boxes
                            ):
                                continue
                        extra_adj[u_].append((v_, 16.0, 'cut_jump'))
            return closed_nodes, closed_edges, extra_adj

        def _bfs_sp(start_n, sp_graph):
            closed_nodes, closed_edges, extra_adj = sp_graph
            seen = np.zeros(N_sp, bool)
            if start_n is None or start_n in closed_nodes:
                return seen
            seen[start_n] = True
            dq = deque([start_n])
            while dq:
                u = dq.popleft()
                for v, _, _ in _sp_edges_of(u):
                    if not seen[v] and v not in closed_nodes and (u, v) not in closed_edges:
                        seen[v] = True
                        dq.append(v)
                ex_u = extra_adj.get(u)
                if ex_u:
                    for v, _, _ in ex_u:
                        if not seen[v] and v not in closed_nodes:
                            seen[v] = True
                            dq.append(v)
            return seen

        def _resolve_drop_shaft_tele(drop_seg, base_node, active_on_fn, seen_teles=None):
            """Follow an elevated drop through any chained active untargeted trigger_teleport(s) in the shaft.
            Returns (final_landing_node, list_of_traversed_drop_segments)."""
            segs = []
            visited = set() if seen_teles is None else set(seen_teles)
            cur_drop = drop_seg
            cur_node = base_node
            while cur_drop is not None:
                sx_, sy_, z_hi_, z_lo_ = cur_drop
                best_z = None
                best_hit = None
                for teidx_t, tn_t, sf_t, box_t, dst_t, ddrop_t in shaft_teles:
                    if tn_t or not active_on_fn(sf_t):
                        continue
                    if _drop_hits_box(cur_drop, box_t):
                        z_hit = max(z_lo_, min(z_hi_, float(box_t[5])))
                        if best_z is None or z_hit > best_z:
                            best_z = z_hit
                            best_hit = (teidx_t, dst_t, ddrop_t)
                if best_hit is None:
                    segs.append(cur_drop)
                    return cur_node, segs
                teidx_h, dst_h, ddrop_h = best_hit
                if z_hi_ > best_z + 1e-6:
                    segs.append((sx_, sy_, z_hi_, best_z))
                if teidx_h in visited:
                    return None, segs
                visited.add(teidx_h)
                cur_node = dst_h
                cur_drop = ddrop_h
            return cur_node, segs

        def _pt_rect_dist_xy_bsp(px_, py_, rx0_, ry0_, rx1_, ry1_):
            cx_ = rx0_ if px_ < rx0_ else (rx1_ if px_ > rx1_ else px_)
            cy_ = ry0_ if py_ < ry0_ else (ry1_ if py_ > ry1_ else py_)
            return math.hypot(px_ - cx_, py_ - cy_), cx_, cy_

        def _bsp_door_box_at(eidx_d, tau_eff):
            pi_, pa_, _spd, mvx_, mvy_, mvz_, tm_ = door_motion[eidx_d]
            if tau_eff <= 0.0:
                return pi_
            if tm_ <= 1e-9 or tau_eff >= tm_:
                return pa_
            a_ = tau_eff / tm_
            return (pi_[0] + a_ * mvx_, pi_[1] + a_ * mvy_, pi_[2] + a_ * mvz_,
                    pi_[3] + a_ * mvx_, pi_[4] + a_ * mvy_, pi_[5] + a_ * mvz_)

        def _bsp_eval_door_timing(removed_doors, seed_taus, trig_delay_boxes, pre_nodes, graph_,
                                  closed_raw=(), new_graph=None):
            """Unified delay/distance/motion timing check (320 u/s) for removed or wait<0 BSP doors.

            `removed_doors`: {eidx: (mode, dns_set, extra_delay)} where mode is 'kill' or 'retract'.
            Returns `(boardable_eids, cross_landings, crossed_eids)`.
            """
            if not removed_doors or not seed_taus:
                return set(), set(), set()
            all_rem_dns = set()
            node_doors = {}
            for e_, (mode_, dns_, ed_) in removed_doors.items():
                all_rem_dns.update(dns_)
                for dn_ in dns_:
                    node_doors.setdefault(dn_, []).append((e_, mode_, ed_))
            if not all_rem_dns:
                return set(), set(), set()

            c_n, c_e, x_a = graph_
            nc_n = new_graph[0] if new_graph is not None else ()

            # Start-side nodes reachable without using any phase (init or act) or ride edge of removed doors
            rem_all_phase_dns = {
                dn_ for dn_, owners_ in door_node_owners.items()
                if any(op_[0] in removed_doors for op_ in owners_)
            } | all_rem_dns
            rem_lift_pairs = {
                (lu_, lv_) for e_ in removed_doors for lu_, lv_ in door_lift_edges.get(e_, ())
            }
            start_side = set()
            dq_ss = deque()
            if pre_nodes is not None:
                pre_iter = (int(n_) for n_ in np.nonzero(pre_nodes)[0]) if isinstance(pre_nodes, np.ndarray) else pre_nodes
                for pn_ in pre_iter:
                    if pn_ not in rem_all_phase_dns and pn_ not in c_n and pn_ not in start_side:
                        start_side.add(pn_)
                        dq_ss.append(pn_)
            for s_, _t in seed_taus:
                if s_ is not None and s_ not in rem_all_phase_dns and s_ not in c_n and s_ not in start_side:
                    start_side.add(s_)
                    dq_ss.append(s_)
            while dq_ss:
                u_ = dq_ss.popleft()
                for v_, _, _ke in _sp_edges_of(u_):
                    if v_ not in rem_all_phase_dns and v_ not in c_n and (u_, v_) not in c_e and v_ not in start_side and (u_, v_) not in rem_lift_pairs:
                        start_side.add(v_)
                        dq_ss.append(v_)
                ex_u = x_a.get(u_)
                if ex_u:
                    for v_, _, _ke in ex_u:
                        if v_ not in rem_all_phase_dns and v_ not in c_n and v_ not in start_side and (u_, v_) not in rem_lift_pairs:
                            start_side.add(v_)
                            dq_ss.append(v_)

            has_new_ride_dest = {
                e_: (
                    mode_ == 'retract' and e_ in door_lift_edges and e_ in door_motion
                    and any(
                        (e_, 'act') in door_node_owners.get(lv_, ())
                        and lv_ not in all_rem_dns and lv_ not in start_side
                        for _lu, lv_ in door_lift_edges[e_]
                    )
                )
                for e_, (mode_, _dns, _ed) in removed_doors.items()
            }
            tau_limit = max(
                (ed_ + (min(30.0, door_motion[e_][6]) if (mode_ == 'retract' and e_ in door_motion) else 0.0))
                for e_, (mode_, _dns, ed_) in removed_doors.items()
            )
            pad_tboxes = [
                (((b0[0] - 16.0, b0[1] - 16.0, b0[2] - 56.0),
                  (b1[0] + 16.0, b1[1] + 16.0, b1[2])), float(d_b))
                for (b0, b1), d_b in (trig_delay_boxes or ())
            ]

            def _clamp_trig_tau(n_, tau_):
                if not pad_tboxes:
                    return tau_
                px_, py_, pz_ = node_xyz[n_]
                for (b0, b1), d_b in pad_tboxes:
                    if b0[0] < px_ < b1[0] and b0[1] < py_ < b1[1] and b0[2] < pz_ < b1[2]:
                        if -d_b > tau_:
                            tau_ = -d_b
                return tau_

            def _door_z_at(dn_, tau_, e_, mode_, ed_):
                vx_, vy_, vz_ = node_xyz[dn_]
                te_ = tau_ - ed_
                if mode_ == 'kill':
                    return vz_ if te_ <= 1e-9 else None
                if e_ not in door_motion:
                    return vz_ if te_ <= 1e-9 else None
                tm_ = door_motion[e_][6]
                if te_ >= tm_ - 1e-9 and (e_, 'act') not in door_node_owners.get(dn_, ()):
                    return None
                bx0, by0, _bz0, bx1, by1, bz1 = _bsp_door_box_at(e_, te_)
                pxy_ = 12.0 if te_ <= 1e-9 else 0.0
                if not (bx0 - pxy_ <= vx_ <= bx1 + pxy_ and by0 - pxy_ <= vy_ <= by1 + pxy_):
                    return None
                return bz1

            def _support_z(dn_, tau_, uz_prev=None):
                best_z = None
                for e_, mode_, ed_ in node_doors.get(dn_, ()):
                    zt_ = _door_z_at(dn_, tau_, e_, mode_, ed_)
                    if zt_ is None:
                        continue
                    if uz_prev is not None and zt_ > uz_prev + sp_jump_h:
                        continue
                    if best_z is None or zt_ > best_z:
                        best_z = zt_
                return best_z

            def _jclear_t(a_, b_):
                return (
                    not (closed_raw and any(_seg_aabb_intersects(a_, b_, b0, b1) for b0, b1 in closed_raw))
                    and _los_multi_exact(roots0, B.nplane, B.nchild, B.lcont, B.pn, B.pd,
                                         a_[0], a_[1], a_[2], b_[0], b_[1], b_[2])
                )

            def _can_board_moving_door(e_, u_, tau_board):
                pi_, pa_, _spd, mvx_, mvy_, mvz_, _tm = door_motion[e_]
                ux_, uy_, uz_ = node_xyz[u_]
                if abs(mvx_) <= 1e-6 and abs(mvy_) <= 1e-6:
                    bx_ = _bsp_door_box_at(e_, tau_board)
                    return bx_[5] <= uz_ + sp_jump_h
                d0_xy, _, _ = _pt_rect_dist_xy_bsp(ux_, uy_, pi_[0], pi_[1], pi_[3], pi_[4])
                v_j = math.sqrt(2.0 * sp_gravity * sp_jump_h) if sp_jump_h > 0.0 else 0.0
                drop_e = max(0.0, uz_ - min(pi_[5], pa_[5]))
                dt_max = (
                    min(2.0, (v_j + math.sqrt(v_j * v_j + 2.0 * sp_gravity * drop_e)) / sp_gravity)
                    if sp_gravity > 0.0 else 0.0
                )
                for k_ in range(9):
                    dt_ = 0.0 if k_ == 0 else (dt_max * k_ / 8.0)
                    bx0, by0, _bz0, bx1, by1, bz1 = _bsp_door_box_at(e_, tau_board + dt_)
                    if k_ == 0:
                        if bz1 > uz_ + sp_jump_h:
                            continue
                    else:
                        z_arc = uz_ + v_j * dt_ - 0.5 * sp_gravity * dt_ * dt_
                        if bz1 > z_arc:
                            continue
                    dh_, px_, py_ = _pt_rect_dist_xy_bsp(ux_, uy_, bx0, by0, bx1, by1)
                    if dh_ > d0_xy + 24.0 + 320.0 * dt_:
                        continue
                    if dh_ > d0_xy + 8.0:
                        zm_ = max(uz_, bz1) + 32.0
                        if not _jclear_t((ux_, uy_, zm_), (px_, py_, zm_)):
                            continue
                        px_in = min(bx1 - 16.0, max(bx0 + 16.0, px_)) if (bx1 - bx0) >= 32.0 else 0.5 * (bx0 + bx1)
                        py_in = min(by1 - 16.0, max(by0 + 16.0, py_)) if (by1 - by0) >= 32.0 else 0.5 * (by0 + by1)
                        if (_solid1(roots, B.cplane, B.cchild, B.pn, B.pd, px_, py_, bz1 + 25.0)
                                and _solid1(roots, B.cplane, B.cchild, B.pn, B.pd, px_in, py_in, bz1 + 25.0)):
                            continue
                    return True
                return False

            boardable_eids = set()
            cross_landings = set()
            cross_sources = {}
            board_sources = []
            best_tau = {}
            parent_t = {}
            pq_t = []
            h_hop_cc = sp_retract_hop + 16.0
            tried_away_hop = set()

            seed_map = {}
            for s_, t0_ in seed_taus:
                if s_ is None or s_ in c_n:
                    continue
                tc_ = _clamp_trig_tau(s_, float(t0_))
                if s_ not in seed_map or tc_ < seed_map[s_]:
                    seed_map[s_] = tc_
            for s_, t0_ in seed_map.items():
                if s_ in all_rem_dns:
                    for e_, mode_, ed_ in node_doors.get(s_, ()):
                        if has_new_ride_dest.get(e_) and _support_z(s_, t0_) is not None:
                            boardable_eids.add(e_)
                    if _support_z(s_, t0_) is not None and t0_ <= tau_limit:
                        best_tau[(s_, 1)] = t0_
                        heapq.heappush(pq_t, (t0_, s_, 1))
                else:
                    if t0_ <= tau_limit:
                        best_tau[(s_, 0)] = t0_
                        heapq.heappush(pq_t, (t0_, s_, 0))

            hop_land = None
            while pq_t:
                while pq_t:
                    tau_u, u_, cr_ = heapq.heappop(pq_t)
                    if tau_u > best_tau.get((u_, cr_), 1e18) + 1e-9 or tau_u > tau_limit:
                        continue
                    ux_, uy_, uz_ = node_xyz[u_]
                    z_u_eff = _support_z(u_, tau_u) if cr_ == 1 else uz_
                    if cr_ == 1 and z_u_eff is None:
                        continue
                    nbs_t = [
                        v_ for v_, _, k_e in _sp_edges_of(u_)
                        if k_e not in ('tele', 'plat', 'door_lift', 'cut_jump') and v_ not in c_n and (u_, v_) not in c_e
                    ]
                    ex_u = x_a.get(u_)
                    if ex_u:
                        nbs_t.extend(
                            v_ for v_, _, k_e in ex_u
                            if k_e not in ('tele', 'plat', 'door_lift', 'cut_jump') and v_ not in c_n
                        )
                    for v_ in nbs_t:
                        vx_, vy_, vz_ = node_xyz[v_]
                        tau_v = tau_u + math.hypot(vx_ - ux_, vy_ - uy_) / 320.0
                        if v_ in all_rem_dns:
                            if cr_ == 0:
                                for e_, mode_, ed_ in node_doors.get(v_, ()):
                                    if has_new_ride_dest.get(e_) and e_ not in boardable_eids:
                                        if _can_board_moving_door(e_, u_, tau_v - 24.0 / 320.0 - ed_):
                                            boardable_eids.add(e_)
                                            board_sources.append((u_, 0))
                            if tau_v <= tau_limit and _support_z(v_, tau_v, uz_prev=z_u_eff) is not None:
                                if tau_v < best_tau.get((v_, 1), 1e18) - 1e-9:
                                    best_tau[(v_, 1)] = tau_v
                                    parent_t[(v_, 1)] = (u_, cr_)
                                    heapq.heappush(pq_t, (tau_v, v_, 1))
                            elif cr_ == 0:
                                for e_, mode_, ed_ in node_doors.get(v_, ()):
                                    if mode_ != 'retract' or (u_, e_) in tried_away_hop or e_ not in door_motion:
                                        continue
                                    tried_away_hop.add((u_, e_))
                                    for w_ in removed_doors[e_][1]:
                                        wx_, wy_, wz_ = node_xyz[w_]
                                        dh_w = math.hypot(wx_ - ux_, wy_ - uy_)
                                        if dh_w > h_hop_cc + max(0.0, uz_ - wz_):
                                            continue
                                        tau_w = tau_u + dh_w / 320.0
                                        if tau_w > tau_limit:
                                            continue
                                        zw_ = _support_z(w_, tau_w, uz_prev=uz_)
                                        if zw_ is not None and _jclear_t((ux_, uy_, max(uz_, zw_) + 32.0), (wx_, wy_, max(uz_, zw_) + 32.0)):
                                            if tau_w < best_tau.get((w_, 1), 1e18) - 1e-9:
                                                best_tau[(w_, 1)] = tau_w
                                                parent_t[(w_, 1)] = (u_, 0)
                                                heapq.heappush(pq_t, (tau_w, w_, 1))
                        else:
                            if cr_ == 0:
                                tau_v = _clamp_trig_tau(v_, tau_v)
                                if tau_v <= tau_limit and tau_v < best_tau.get((v_, 0), 1e18) - 1e-9:
                                    best_tau[(v_, 0)] = tau_v
                                    parent_t[(v_, 0)] = (u_, 0)
                                    heapq.heappush(pq_t, (tau_v, v_, 0))
                            else:
                                if (z_u_eff >= vz_ - sp_jump_h and v_ not in start_side
                                        and (v_, 0) not in best_tau and v_ not in nc_n):
                                    cross_landings.add(v_)
                                    cross_sources.setdefault(v_, []).append(u_)
                                    # Keep running across intermediate static islands to time later removed segments
                                    tau_v = _clamp_trig_tau(v_, tau_v)
                                    if tau_v <= tau_limit and tau_v < best_tau.get((v_, 0), 1e18) - 1e-9:
                                        best_tau[(v_, 0)] = tau_v
                                        parent_t[(v_, 0)] = (u_, 1)
                                        heapq.heappush(pq_t, (tau_v, v_, 0))

                reached_br = [
                    (u_, tau_u, node_xyz[u_], _support_z(u_, tau_u))
                    for (u_, cr_), tau_u in best_tau.items()
                    if cr_ == 1 and u_ in all_rem_dns
                ]
                reached_br = [(u_, tau_u, q_, zq_) for u_, tau_u, q_, zq_ in reached_br if zq_ is not None]
                if not reached_br:
                    break
                if hop_land is None:
                    hop_land = set()
                    for l_ in all_rem_dns:
                        for v_, _, k_e in _sp_edges_of(l_):
                            if (k_e not in ('tele', 'plat', 'door_lift', 'cut_jump')
                                    and v_ not in c_n and (l_, v_) not in c_e
                                    and v_ not in all_rem_dns and v_ not in start_side
                                    and v_ not in nc_n):
                                hop_land.add(v_)
                        ex_l = x_a.get(l_)
                        if ex_l:
                            for v_, _, k_e in ex_l:
                                if (k_e not in ('tele', 'plat', 'door_lift', 'cut_jump')
                                        and v_ not in c_n and v_ not in all_rem_dns
                                        and v_ not in start_side and v_ not in nc_n):
                                    hop_land.add(v_)
                land_ = {vn_ for vn_ in hop_land if vn_ not in cross_landings and (vn_, 0) not in best_tau}
                if not land_:
                    break
                for vn_ in land_:
                    p_ = node_xyz[vn_]
                    p32 = (p_[0], p_[1], p_[2] + 32.0)
                    cands_ = []
                    for un_, _tu, q_, zq_ in reached_br:
                        if zq_ >= p_[2] - sp_jump_h:
                            dh_ = math.hypot(q_[0] - p_[0], q_[1] - p_[1])
                            if dh_ <= h_hop_cc + max(0.0, zq_ - p_[2]):
                                cands_.append((_tu + dh_ / 320.0, dh_, un_, q_, zq_))
                    cands_.sort()
                    for tau_h, _dh, un_, q_, zq_ in cands_:
                        q32 = (q_[0], q_[1], zq_ + 32.0)
                        if _jclear_t(q32, p32) or (
                            zq_ > p_[2]
                            and _jclear_t(q32, (p_[0], p_[1], zq_ + 32.0))
                            and _jclear_t((p_[0], p_[1], zq_ + 32.0), p32)
                        ):
                            cross_landings.add(vn_)
                            cross_sources.setdefault(vn_, []).append(un_)
                            tau_v = _clamp_trig_tau(vn_, tau_h)
                            if tau_v <= tau_limit and tau_v < best_tau.get((vn_, 0), 1e18) - 1e-9:
                                best_tau[(vn_, 0)] = tau_v
                                parent_t[(vn_, 0)] = (un_, 1)
                                heapq.heappush(pq_t, (tau_v, vn_, 0))
                            break

            crossed_eids = set()
            island_reach_cache = {}
            def _static_reach_from(src_):
                r_ = island_reach_cache.get(src_)
                if r_ is not None:
                    return r_
                r_ = {src_}
                dq_i = deque([src_])
                while dq_i:
                    ui_ = dq_i.popleft()
                    for vi_, _, _ke in _sp_edges_of(ui_):
                        if (vi_ not in rem_all_phase_dns and vi_ not in c_n
                                and (ui_, vi_) not in c_e and vi_ not in r_ and (ui_, vi_) not in rem_lift_pairs):
                            r_.add(vi_)
                            dq_i.append(vi_)
                    ex_i = x_a.get(ui_)
                    if ex_i:
                        for vi_, _, _ke in ex_i:
                            if (vi_ not in rem_all_phase_dns and vi_ not in c_n
                                    and vi_ not in r_ and (ui_, vi_) not in rem_lift_pairs):
                                r_.add(vi_)
                                dq_i.append(vi_)
                island_reach_cache[src_] = r_
                return r_

            def _credit_chain(start_st):
                seen_c = set()
                cur_ = start_st
                while cur_ is not None and cur_ not in seen_c:
                    seen_c.add(cur_)
                    wn_, wcr_ = cur_
                    if wcr_ == 1:
                        tw_ = best_tau.get((wn_, 1))
                        if tw_ is not None:
                            for e_, mode_, ed_ in node_doors.get(wn_, ()):
                                if _door_z_at(wn_, tw_, e_, mode_, ed_) is not None:
                                    crossed_eids.add(e_)
                    cur_ = parent_t.get(cur_)

            for v_land, us_ in cross_sources.items():
                for u_ in us_:
                    # Find the off-bridge entry node for this contiguous bridge run; ignore landings
                    # already reachable statically from that entry (e.g. stepping back onto an island or its pit).
                    cur_ = (u_, 1)
                    seen_r = set()
                    entry_0 = None
                    while cur_ is not None and cur_ not in seen_r:
                        seen_r.add(cur_)
                        if cur_[1] == 0:
                            entry_0 = cur_[0]
                            break
                        cur_ = parent_t.get(cur_)
                    if entry_0 is not None and entry_0 not in start_side:
                        if v_land in _static_reach_from(entry_0):
                            continue
                    _credit_chain((u_, 1))
            for bs_ in board_sources:
                _credit_chain(bs_)

            return boardable_eids, cross_landings, crossed_eids

        def _simulate_sp_bsp(skill_bit, ignore_keys=(), ignore_sources=(), serverflags=0,
                             start_node=None, start_drop=None):
            active_on = lambda sf: skill_bit == 0 or (sf & skill_bit) == 0
            base_start = sp_start_node if start_node is None else start_node
            base_drop = sp_start_drop if start_node is None else start_drop
            sim_start, eff_drops = _resolve_drop_shaft_tele(base_drop, base_start, active_on)
            a_hurts = [h for h in hurt_defs if active_on(h[4])]
            start_hurt_hit = None
            if sim_start is not None:
                # Reject starts hitting any active lethal trigger_hurt at t=0 (skill-specific
                # hurts, or targetname-d hurts on a drop-shaft teleporter landing/drop; at t=0
                # nothing has been killtargeted yet).
                init_lethal_h = [(he_, hb_, hdmg_) for he_, hb_, hdmg_, _htn, _hsf, hleth_ in a_hurts if hleth_]
                if init_lethal_h:
                    sx_0, sy_0, sf_0 = node_xyz[sim_start]
                    for he_, hb_, hdmg_ in init_lethal_h:
                        if (_hull_swept_hits_hurt(sx_0, sy_0, sf_0, sf_0, [(hb_, hdmg_)]) is not None
                                or (eff_drops and any(_drop_hits_box(ds_, hb_) for ds_ in eff_drops))):
                            start_hurt_hit = (he_, hdmg_)
                            sim_start = None
                            eff_drops = []
                            break
            a_keys = [k for k in key_items if active_on(k[2])]
            a_witems = [w for w in wired_items if active_on(w[1])]
            a_wmons = [m for m in wired_monsters if active_on(m[8])]
            a_doors = [dr for dr in door_defs if active_on(dr[8])]
            a_buttons = [b for b in button_defs if active_on(b[7])]
            a_plats = [p for p in triggered_plats if active_on(int(p.get('spawnflags', 0) or 0))]
            a_egates = [eg for eg in episode_gate_defs if active_on(eg[4])]
            a_bgates = [bg for bg in boss_gate_defs if active_on(bg[3])]
            a_gteles = []
            tele_redirects = {}
            a_teles = []  # (eidx, tn, tcells, eff_dst, eff_t_drops)
            tele_drop_edges = {}
            for teidx_, tn_t, sf_t, _tbox, tcells_t, dn_t, ddrop_t, (tx_t, ty_t, _tz_t), _tg_t in tele_defs:
                if not active_on(sf_t):
                    continue
                eff_dst_t, eff_tdrops_t = _resolve_drop_shaft_tele(ddrop_t, dn_t, active_on, seen_teles={teidx_})
                if tcells_t:
                    a_teles.append((teidx_, tn_t, tcells_t, eff_dst_t, eff_tdrops_t))
                    if tn_t:
                        if eff_dst_t is not None:
                            a_gteles.append((tn_t, sf_t, tcells_t, eff_dst_t))
                    else:
                        if dn_t is not None and eff_dst_t != dn_t:
                            for s_t in tcells_t:
                                tele_redirects[(s_t, dn_t)] = eff_dst_t
                        # Suppress any raw static adj 'tele' edge from build_floor_graph that bypassed
                        # an initial func_door trapdoor/bridge (or door clip) under this destination.
                        if dn_t is None or dn_t >= N_static:
                            for s_t in tcells_t:
                                if s_t < N_static:
                                    for old_d, _, k_e in adj[s_t]:
                                        if k_e == 'tele' and old_d != eff_dst_t:
                                            ox_d, oy_d, _ = node_xyz[old_d]
                                            if abs(ox_d - tx_t) <= 32.0 and abs(oy_d - ty_t) <= 32.0:
                                                tele_redirects[(s_t, old_d)] = eff_dst_t
                    if eff_dst_t is not None and eff_tdrops_t:
                        for s_t in tcells_t:
                            tele_drop_edges[(s_t, eff_dst_t)] = eff_tdrops_t
            a_btrigs = [t for t in brush_triggers if active_on(t[9])]
            a_relays = [r for r in relay_triggers if active_on(r[4])]
            a_counters = [c for c in counter_triggers if active_on(c[5])]
            a_exits = [ex for ex in exit_triggers if active_on(ex[2])]

            unlocked_keys = set()
            collected_keys = {'silver': set(), 'gold': set()}
            fired_targets = set()
            killed_targets = set()
            imm_fired_targets = set()
            imm_killed_targets = set()
            target_sources = {}
            target_reusable = {}
            open_doors = set()
            activated_doors = set()
            open_key_groups = {'silver': set(), 'gold': set()}
            player_activated_buttons = set()
            player_activated_triggers = set()

            relay_by_tname = defaultdict(list)
            for reidx_, rtn_, rtg_, rkt_, _rsf in a_relays:
                if rtn_:
                    relay_by_tname[rtn_].append((rtg_, rkt_, relay_delay.get(reidx_, 0.0)))

            def _trigger_effects_timed_bsp(base_delay, tgt_, ktgt_):
                fires_d, kills_d = {}, {}
                pq_e = []
                if ktgt_:
                    kills_d[ktgt_] = base_delay
                if tgt_:
                    fires_d[tgt_] = base_delay
                    heapq.heappush(pq_e, (base_delay, tgt_))
                while pq_e:
                    d_cur, cur_t = heapq.heappop(pq_e)
                    if d_cur > fires_d.get(cur_t, 1e18) + 1e-9:
                        continue
                    for rtg_, rkt_, rdel_ in relay_by_tname.get(cur_t, ()):
                        dn_ = d_cur + rdel_
                        if rkt_ and dn_ < kills_d.get(rkt_, 1e18) - 1e-9:
                            kills_d[rkt_] = dn_
                        if rtg_ and dn_ < fires_d.get(rtg_, 1e18) - 1e-9:
                            fires_d[rtg_] = dn_
                            heapq.heappush(pq_e, (dn_, rtg_))
                return fires_d, kills_d

            kill_trigger_boxes = defaultdict(list)
            fire_trigger_boxes = defaultdict(list)
            for eidx_, _cl, box_, _tn, tg_, kt_, notouch_, hlth_, _reus, _sf, _tc in a_btrigs:
                if notouch_ or hlth_ > 0 or f'trig_{eidx_}' in ignore_sources:
                    continue
                fmap, kmap = _trigger_effects_timed_bsp(btrig_delay.get(eidx_, 0.0), tg_, kt_)
                if kmap or fmap:
                    tbox_ = (box_[:3], box_[3:])
                    for kn_, kd_ in kmap.items():
                        kill_trigger_boxes[kn_].append((eidx_, tbox_, kd_))
                    for fn_, fd_ in fmap.items():
                        fire_trigger_boxes[fn_].append((eidx_, tbox_, fd_))
            kill_prune_sig = {}
            fire_prune_sig = {}

            # Group linked func_door brushes (QuakeC LinkDoors: touching AABBs, neither DOOR_DONT_LINK=4)
            n_ad = len(a_doors)
            d_parent = list(range(n_ad))
            def _dfind_bsp(x_):
                while d_parent[x_] != x_:
                    d_parent[x_] = d_parent[d_parent[x_]]
                    x_ = d_parent[x_]
                return x_
            for i_ in range(n_ad):
                if a_doors[i_][1] != 'func_door' or (a_doors[i_][8] & 4):
                    continue
                b1 = a_doors[i_][2]
                for j_ in range(i_ + 1, n_ad):
                    if a_doors[j_][1] != 'func_door' or (a_doors[j_][8] & 4):
                        continue
                    b2 = a_doors[j_][2]
                    if (b1[0] <= b2[3] + 1e-6 and b2[0] <= b1[3] + 1e-6
                            and b1[1] <= b2[4] + 1e-6 and b2[1] <= b1[4] + 1e-6
                            and b1[2] <= b2[5] + 1e-6 and b2[2] <= b1[5] + 1e-6):
                        ri_, rj_ = _dfind_bsp(i_), _dfind_bsp(j_)
                        if ri_ != rj_:
                            d_parent[rj_] = ri_
            door_groups = {}
            for i_, dr_ in enumerate(a_doors):
                door_groups.setdefault(_dfind_bsp(i_), []).append(dr_)
            door_gid_by_eidx = {}
            group_key_req = {}
            group_tnames = {}
            group_touch_nodes = {}
            group_block_boxes = {}
            for gid, members in door_groups.items():
                gkey = None
                gtn = set()
                tnodes = set()
                bboxes = []
                for dr_ in members:
                    door_gid_by_eidx[dr_[0]] = gid
                    if dr_[3] is not None and gkey is None:
                        gkey = dr_[3]
                    if dr_[4]:
                        gtn.add(dr_[4])
                    bx_ = dr_[2]
                    tnodes.update(_box_nodes(bx_, pad_xy=32.0, pad_z_lo=56.0, pad_z_hi=0.0))
                    bboxes.append(((bx_[0] - 15.5, bx_[1] - 15.5, bx_[2] - 55.5),
                                   (bx_[3] + 15.5, bx_[4] + 15.5, bx_[5] - 0.5)))
                group_key_req[gid] = gkey
                group_tnames[gid] = gtn
                group_touch_nodes[gid] = tnodes
                group_block_boxes[gid] = bboxes

            def _emit_target(src_id, tgt, ktgt, reusable=False, delay=0.0):
                if src_id in ignore_sources:
                    return False
                changed = False
                if tgt:
                    if tgt not in fired_targets:
                        fired_targets.add(tgt)
                        changed = True
                    if delay <= 0.0 and tgt not in imm_fired_targets:
                        imm_fired_targets.add(tgt)
                        changed = True
                    s = target_sources.setdefault(tgt, set())
                    if src_id not in s:
                        s.add(src_id)
                        changed = True
                    if reusable and not target_reusable.get(tgt):
                        target_reusable[tgt] = True
                        changed = True
                if ktgt:
                    if ktgt not in killed_targets:
                        killed_targets.add(ktgt)
                        changed = True
                    if delay <= 0.0 and ktgt not in imm_killed_targets:
                        imm_killed_targets.add(ktgt)
                        changed = True
                return changed

            def _min_key_crossings_bsp(kkind, cur_reach, cur_graph_):
                """0-1 BFS: minimum number of already-open kkind-key door groups crossed from start."""
                og_boxes = [(og, group_block_boxes[og]) for og in open_key_groups[kkind]]
                if not og_boxes or sim_start is None or not cur_reach[sim_start]:
                    return {int(n_): 0 for n_ in np.nonzero(cur_reach)[0]}
                c_nodes_, c_edges_, x_adj_ = cur_graph_
                def _node_groups(n_):
                    nx_, ny_, nf_ = node_xyz[n_]
                    out_g = ()
                    for og, bbs in og_boxes:
                        if any(b0[0] < nx_ < b1[0] and b0[1] < ny_ < b1[1] and b0[2] < nf_ < b1[2] for b0, b1 in bbs):
                            out_g = out_g + (og,)
                    return out_g
                ng_cache = {}
                dist_k = {sim_start: 0}
                dq_01 = deque([sim_start])
                while dq_01:
                    u_ = dq_01.popleft()
                    du = dist_k[u_]
                    gu = ng_cache.get(u_)
                    if gu is None:
                        gu = _node_groups(u_)
                        ng_cache[u_] = gu
                    pu = node_xyz[u_]
                    nbs_ = [v_ for v_, _, _ in _sp_edges_of(u_) if v_ not in c_nodes_ and (u_, v_) not in c_edges_]
                    if u_ in x_adj_:
                        nbs_.extend(v_ for v_, _, _ in x_adj_[u_] if v_ not in c_nodes_)
                    for v_ in nbs_:
                        if not cur_reach[v_]:
                            continue
                        gv = ng_cache.get(v_)
                        if gv is None:
                            gv = _node_groups(v_)
                            ng_cache[v_] = gv
                        pv = node_xyz[v_]
                        w = 0
                        for og, bbs in og_boxes:
                            if og in gu:
                                continue
                            if og in gv or any(_seg_aabb_intersects(pu, pv, b0, b1) for b0, b1 in bbs):
                                w = 1
                                break
                        nd = du + w
                        if nd < dist_k.get(v_, 10 ** 9):
                            dist_k[v_] = nd
                            if w == 0:
                                dq_01.appendleft(v_)
                            else:
                                dq_01.append(v_)
                return dist_k

            def _bsp_seed_taus_from_pre(entries_, pre_mask, graph_):
                """Boundary nodes entering `entries_` from `pre_mask`, each seeded with -delay."""
                c_n, c_e, x_a = graph_
                pad_e = [
                    (((b0[0] - 16.0, b0[1] - 16.0, b0[2] - 56.0),
                      (b1[0] + 16.0, b1[1] + 16.0, b1[2])), float(d_e))
                    for _ei, (b0, b1), d_e in entries_
                ]
                def _entry_delay(u_, v_):
                    pv_ = node_xyz[v_]
                    pu_ = node_xyz[u_] if u_ is not None else None
                    hit_d = []
                    for (b0, b1), d_e in pad_e:
                        if ((b0[0] < pv_[0] < b1[0] and b0[1] < pv_[1] < b1[1] and b0[2] < pv_[2] < b1[2])
                                or (pu_ is not None and _seg_aabb_intersects(pu_, pv_, b0, b1))):
                            hit_d.append(d_e)
                    return min(hit_d) if hit_d else min(d_e for _, d_e in pad_e)
                out_s = []
                pre_ids = np.nonzero(pre_mask)[0]
                if len(pre_ids):
                    for n_ in pre_ids:
                        u_ = int(n_)
                        for v_, _, _ in _sp_edges_of(u_):
                            if v_ not in c_n and (u_, v_) not in c_e and not pre_mask[v_]:
                                out_s.append((v_, -_entry_delay(u_, v_)))
                        ex_u = x_a.get(u_)
                        if ex_u:
                            for v_, _, _ in ex_u:
                                if v_ not in c_n and not pre_mask[v_]:
                                    out_s.append((v_, -_entry_delay(u_, v_)))
                elif sim_start is not None and sim_start not in c_n:
                    out_s.append((sim_start, -_entry_delay(None, sim_start)))
                return out_s

            reach_cur = np.zeros(N_sp, bool)
            active_door_nodes = set()
            active_lift_adj = {}
            reached_door_phases = set()
            barred_phases = set()  # door floors removed before the player can reach them
            barred_runoff_trigs = set()  # non-exit triggers whose run-off-only landings cannot reach the exit
            runoff_only_trigs = {}  # eidx -> set of run-off landing nodes (only when fired solely via run-off)
            cut_floors = {}  # door phase -> nodes usable before a killtarget trigger touched on the door removes it
            cut_jumps = {}  # pre-trigger node -> {solid/surviving landing nodes} jumped to when the bridge vanishes

            def _restart_without(phases_):
                """Forget everything gained by crossing door floors that were gone before they could be reached."""
                barred_phases.update(phases_)
                for st_ in (unlocked_keys, fired_targets, killed_targets, imm_fired_targets, imm_killed_targets,
                            target_sources, target_reusable, open_doors,
                            activated_doors, player_activated_buttons, player_activated_triggers, reached_door_phases,
                            kill_prune_sig, fire_prune_sig, runoff_only_trigs,
                            *collected_keys.values(), *open_key_groups.values()):
                    st_.clear()

            cur_graph = (set(), set(), {})
            active_hurt_boxes = []
            blocked_tele_eidxs = set()
            blocked_tele_pairs = set()
            for _iter in range(64 + 64 * (len(a_doors) + len(a_btrigs))):
                closed_boxes = []
                closed_raw = []
                # Active lethal trigger_hurt volumes block player movement/drops (like lava/slime),
                # but are NOT added to closed_raw because trigger brushes do not block weapon LOS.
                # Widen Z by SP_TRIGGER_HURT_Z_PAD (2u) for Quake's SV_LinkEdict +/-1u absbox growth
                # on player + trigger so flush/<=2u-gap floor & overhead hurts trigger touch, while
                # keeping X/Y at +/-15.5 so walkway cells beside a pit stay open.
                hurt_zpad = SP_TRIGGER_HURT_Z_PAD + 1e-3
                active_hurt_boxes = [
                    ((hb_[0] - 15.5, hb_[1] - 15.5, hb_[2] - (56.0 + hurt_zpad)),
                     (hb_[3] + 15.5, hb_[4] + 15.5, hb_[5] + hurt_zpad))
                    for _he, hb_, _hdmg, htn_, _hsf, hleth_ in a_hurts
                    if hleth_ and not (htn_ and htn_ in killed_targets)
                ]
                if active_hurt_boxes:
                    closed_boxes.extend(active_hurt_boxes)
                # QuakeC hub gates: func_bossgate is solid whenever (serverflags & 15) != 15;
                # func_episodegate is solid whenever (serverflags & ep_bits) != 0.
                if (serverflags & 15) != 15:
                    for _beidx, bbox, btn, _bsf, _blbl in a_bgates:
                        if btn and btn in killed_targets:
                            continue
                        closed_boxes.append(((bbox[0] - 15.5, bbox[1] - 15.5, bbox[2] - 55.5),
                                             (bbox[3] + 15.5, bbox[4] + 15.5, bbox[5] - 0.5)))
                        closed_raw.append(((bbox[0], bbox[1], bbox[2]), (bbox[3], bbox[4], bbox[5])))
                for _eeidx, ebox, ep_bits, etn, _esf, _elbl in a_egates:
                    if ep_bits and (serverflags & ep_bits) != 0:
                        if etn and etn in killed_targets:
                            continue
                        closed_boxes.append(((ebox[0] - 15.5, ebox[1] - 15.5, ebox[2] - 55.5),
                                             (ebox[3] + 15.5, ebox[4] + 15.5, ebox[5] - 0.5)))
                        closed_raw.append(((ebox[0], ebox[1], ebox[2]), (ebox[3], ebox[4], ebox[5])))
                nonfree_key_groups = {'silver': set(), 'gold': set()}
                for gid, gkey in group_key_req.items():
                    if gkey is None:
                        continue
                    members = door_groups[gid]
                    if (group_tnames[gid] & fired_targets) or any(m[6] or (m[4] and m[4] in killed_targets) for m in members):
                        continue
                    nonfree_key_groups[gkey].add(gid)
                prev_open_cnt = len(open_doors)
                prev_act_cnt = len(activated_doors)
                cross_cost_cache = {}
                for dr in a_doors:
                    eidx, cl, box, key_req, tn, hlth, start_open, yes_shoot, _sf, _tg, _kt, _lbl = dr
                    gid = door_gid_by_eidx[eidx]
                    gkey = group_key_req[gid]
                    gtn = group_tnames[gid]
                    is_open = (eidx in open_doors) or start_open
                    is_act = (eidx in activated_doors)
                    if not is_open:
                        if gkey is not None:
                            members = door_groups[gid]
                            # QuakeC door_use() opens a key door without checking/consuming a key
                            # whenever its targetname is fired.
                            trig_open = bool(gtn & fired_targets)
                            free_open = trig_open or any(m[6] or (m[4] and m[4] in killed_targets) for m in members)
                            if free_open:
                                is_open = True
                                if trig_open:
                                    is_act = True
                            elif gid in open_key_groups[gkey]:
                                is_open = True
                                is_act = True
                            elif collected_keys[gkey]:
                                n_keys_have = len(collected_keys[gkey])
                                if n_keys_have >= len(nonfree_key_groups[gkey]):
                                    is_open = True
                                    is_act = True
                                    open_key_groups[gkey].add(gid)
                                elif np.any(reach_cur):
                                    tcells = [n_ for n_ in group_touch_nodes[gid] if reach_cur[n_]]
                                    if tcells:
                                        if gkey not in cross_cost_cache:
                                            cross_cost_cache[gkey] = _min_key_crossings_bsp(gkey, reach_cur, cur_graph)
                                        cc = cross_cost_cache[gkey]
                                        min_prev = min((cc.get(n_, 10 ** 9) for n_ in tcells), default=10 ** 9)
                                        if min_prev + 1 <= n_keys_have:
                                            is_open = True
                                            is_act = True
                                            open_key_groups[gkey].add(gid)
                        elif cl == 'func_door':
                            # QuakeC LinkDoors propagates targetname to the linked door master,
                            # so naming one half locks all touching halves without DOOR_DONT_LINK.
                            if not gtn or (gtn & fired_targets) or (tn and tn in killed_targets):
                                is_open = True
                                is_act = not (tn and tn in killed_targets)
                            elif hlth > 0 and np.any(reach_cur) and _bsp_los_from_reach(
                                reach_cur, 0.5 * (box[0] + box[3]), 0.5 * (box[1] + box[4]), 0.5 * (box[2] + box[5])
                            ):
                                is_open = True
                                is_act = True
                        elif cl == 'func_door_secret':
                            if not tn or yes_shoot or tn in fired_targets or tn in killed_targets:
                                is_open = True
                                is_act = not (tn and tn in killed_targets)
                    elif start_open and not is_act and cl == 'func_door':
                        if tn and tn in killed_targets:
                            is_act = False
                        elif not gtn or (gtn & fired_targets):
                            is_act = True
                        elif hlth > 0 and np.any(reach_cur) and _bsp_los_from_reach(
                            reach_cur, 0.5 * (box[0] + box[3]), 0.5 * (box[1] + box[4]), 0.5 * (box[2] + box[5])
                        ):
                            is_act = True
                        elif gkey is not None and gkey in unlocked_keys:
                            is_act = True
                    if is_open:
                        open_doors.add(eidx)
                        if cl == 'func_door' and not (tn and tn in killed_targets):
                            for m_ in door_groups[gid]:
                                open_doors.add(m_[0])
                    else:
                        closed_boxes.append(((box[0] - 15.5, box[1] - 15.5, box[2] - 55.5),
                                             (box[3] + 15.5, box[4] + 15.5, box[5] - 0.5)))
                        closed_raw.append(((box[0], box[1], box[2]), (box[3], box[4], box[5])))
                    if is_act:
                        activated_doors.add(eidx)
                        if cl == 'func_door':
                            for m_ in door_groups[gid]:
                                if not (m_[4] and m_[4] in killed_targets):
                                    activated_doors.add(m_[0])

                active_door_phases = set()
                active_lift_adj = {}
                for dr in a_doors:
                    eidx = dr[0]
                    tn = dr[4]
                    if tn and tn in killed_targets:
                        defer_k = (
                            tn not in imm_killed_targets
                            and any(ei_ in player_activated_triggers and kd_ > 0.0
                                    for ei_, _, kd_ in kill_trigger_boxes.get(tn, ()))
                        )
                        if (eidx, 'init') in reached_door_phases or defer_k:
                            active_door_phases.add((eidx, 'init'))
                        if (eidx, 'act') in reached_door_phases or (defer_k and eidx in activated_doors):
                            active_door_phases.add((eidx, 'act'))
                        continue
                    gtn_ = group_tnames[door_gid_by_eidx[eidx]]
                    if eidx in door_stay_open and gtn_ and (gtn_ & fired_targets):
                        defer_f = (
                            not (gtn_ & imm_fired_targets)
                            and any(ei_ in player_activated_triggers and fd_ > 0.0
                                    for fn_ in (gtn_ & fired_targets)
                                    for ei_, _, fd_ in fire_trigger_boxes.get(fn_, ()))
                        )
                        if (eidx, 'init') in reached_door_phases or defer_f:
                            active_door_phases.add((eidx, 'init'))
                    else:
                        active_door_phases.add((eidx, 'init'))
                    if eidx in activated_doors:
                        active_door_phases.add((eidx, 'act'))
                active_door_phases -= barred_phases
                for dr in a_doors:
                    eidx = dr[0]
                    if eidx in activated_doors and (eidx, 'init') in active_door_phases:
                        for lu_, lv_ in door_lift_edges.get(eidx, ()):
                            active_lift_adj.setdefault(lu_, []).append(lv_)
                active_door_nodes = {
                    dn_ for dn_, owners_ in door_node_owners.items()
                    if any(op_ in active_door_phases and (op_ not in cut_floors or dn_ in cut_floors[op_]) for op_ in owners_)
                }

                blocked_tele_pairs = set()
                blocked_tele_eidxs = set()
                if active_hurt_boxes:
                    for teidx_b, _tn_b, tcells_b, edst_b, etdrops_b in a_teles:
                        if edst_b is None:
                            continue
                        ex_b, ey_b, ef_b = node_xyz[edst_b]
                        dst_hit_h = any(
                            b0[0] < ex_b < b1[0] and b0[1] < ey_b < b1[1] and b0[2] < ef_b < b1[2]
                            for b0, b1 in active_hurt_boxes
                        )
                        drop_hit_h = bool(
                            etdrops_b and any(
                                _drop_hits_pbox(ds_, b0, b1)
                                for ds_ in etdrops_b for b0, b1 in active_hurt_boxes
                            )
                        )
                        if dst_hit_h or drop_hit_h:
                            blocked_tele_eidxs.add(teidx_b)
                            for s_b in tcells_b:
                                blocked_tele_pairs.add((s_b, edst_b))

                cur_graph = _build_sp_graph(
                    closed_boxes, fired_targets, a_plats, a_gteles,
                    active_door_nodes, active_lift_adj, cut_jumps,
                    tele_redirects=tele_redirects,
                    hurt_boxes=active_hurt_boxes,
                    blocked_tele_pairs=blocked_tele_pairs,
                )
                new_reach = _bfs_sp(sim_start, cur_graph)
                progressed = (int(new_reach.sum()) != int(reach_cur.sum())
                              or len(open_doors) != prev_open_cnt
                              or len(activated_doors) != prev_act_cnt)
                reach_cur = new_reach
                for dn_ in active_door_nodes:
                    if reach_cur[dn_]:
                        for op_ in door_node_owners[dn_]:
                            if op_ in active_door_phases:
                                reached_door_phases.add(op_)

                for eidx, kkind, _sf, icells, tg, kt in a_keys:
                    if any(reach_cur[n] for n in icells):
                        if kkind not in ignore_keys and eidx not in collected_keys[kkind]:
                            collected_keys[kkind].add(eidx)
                            unlocked_keys.add(kkind)
                            progressed = True
                        if _emit_target(f'item_{eidx}', tg, kt):
                            progressed = True
                for eidx, _sf, icells, tg, kt in a_witems:
                    if any(reach_cur[n] for n in icells):
                        if _emit_target(f'item_{eidx}', tg, kt):
                            progressed = True

                for eidx, box, tn, tg, kt, hlth, wait, _sf, stance in a_buttons:
                    bcx, bcy, bcz = 0.5 * (box[0] + box[3]), 0.5 * (box[1] + box[4]), 0.5 * (box[2] + box[5])
                    remote_btn = bool(tn and tn in fired_targets)
                    reachable_btn = remote_btn
                    if not reachable_btn:
                        reachable_btn = bool(_bsp_button_touch_nodes(box, stance, reach_cur, closed_raw=closed_raw))
                    if not reachable_btn and hlth > 0 and np.any(reach_cur):
                        reachable_btn = _bsp_los_from_reach(reach_cur, bcx, bcy, bcz, closed_raw=closed_raw)
                    if reachable_btn:
                        if not remote_btn and (tg or kt):
                            player_activated_buttons.add(eidx)
                        b_del = button_delay.get(eidx, 0.0)
                        if remote_btn and tn not in imm_fired_targets:
                            b_del += 1.0
                        if _emit_target(f'btn_{eidx}', tg, kt, reusable=(wait >= 0), delay=b_del):
                            progressed = True

                active_plat_rides = [
                    ps for ps in G['plat_specs']
                    if (not ps.get('blocked')
                        and active_on(int(ps.get('spawnflags', 0) or 0))
                        and (not ps.get('triggered') or ps.get('targetname') in fired_targets))
                ]
                active_tele_drops = [
                    ds_ for teidx_a, tn_t, tcells_t, _edst, etdrops in a_teles
                    if (teidx_a not in blocked_tele_eidxs and etdrops
                        and (not tn_t or tn_t in fired_targets) and any(reach_cur[n_] for n_ in tcells_t))
                    for ds_ in etdrops
                ]
                active_drops = eff_drops + active_tele_drops if active_tele_drops else eff_drops
                for eidx, cl, box, tn, tg, kt, notouch, hlth, reusable, _sf, tcells in a_btrigs:
                    remote_t = bool(tn and tn in fired_targets)
                    fired_t = remote_t
                    via_runoff_only = False
                    runoff_lands_t = None
                    if not fired_t and not notouch:
                        if any(reach_cur[n] for n in tcells):
                            fired_t = True
                        elif active_drops and any(_drop_hits_box(ds_, box) for ds_ in active_drops):
                            fired_t = True
                        elif np.any(reach_cur):
                            rpairs_t = []
                            fhits_t = _bsp_trigger_fall_nodes(
                                box, reach_cur, cur_graph,
                                closed_raw=closed_raw, plat_rides=active_plat_rides,
                                hurt_boxes=active_hurt_boxes,
                                allow_runoff_land=(eidx not in barred_runoff_trigs),
                                active_door_nodes=active_door_nodes,
                                runoff_pairs_out=rpairs_t,
                            )
                            if fhits_t:
                                fired_t = True
                                runoff_u_t = {u_ for u_, _v in rpairs_t}
                                if not (set(fhits_t) - runoff_u_t):
                                    if not (hlth > 0 and _bsp_los_from_reach(
                                        reach_cur, 0.5 * (box[0] + box[3]), 0.5 * (box[1] + box[4]), 0.5 * (box[2] + box[5]),
                                        closed_raw=closed_raw,
                                    )):
                                        via_runoff_only = True
                                        runoff_lands_t = {v_ for _u, v_ in rpairs_t}
                            elif hlth > 0:
                                fired_t = _bsp_los_from_reach(
                                    reach_cur, 0.5 * (box[0] + box[3]), 0.5 * (box[1] + box[4]), 0.5 * (box[2] + box[5]),
                                    closed_raw=closed_raw,
                                )
                    if fired_t:
                        # Sticky for this pass: a later non-run-off activation may only exist because of
                        # what this trigger itself unlocked (self/relay targetname, path behind its gate).
                        if via_runoff_only and f'trig_{eidx}' not in ignore_sources:
                            runoff_only_trigs.setdefault(eidx, set()).update(runoff_lands_t)
                        if not remote_t and not notouch and (tg or kt):
                            player_activated_triggers.add(eidx)
                        t_del = btrig_delay.get(eidx, 0.0)
                        if remote_t and tn not in imm_fired_targets:
                            t_del += 1.0
                        if _emit_target(f'trig_{eidx}', tg, kt, reusable=reusable, delay=t_del):
                            progressed = True

                for dr in a_doors:
                    eidx, cl, box, key_req, tn, _hlth, start_open, _ys, _sf, tg, kt, _lbl = dr
                    if not (tg or kt):
                        continue
                    if eidx in open_doors:
                        near_d = _box_nodes(box, pad_xy=32.0, pad_z_lo=56.0, pad_z_hi=0.0)
                        if any(reach_cur[n] for n in near_d) or (tn and tn in fired_targets):
                            d_del = door_delay.get(eidx, 0.0)
                            if not any(reach_cur[n] for n in near_d) and tn not in imm_fired_targets:
                                d_del += 1.0
                            if _emit_target(f'door_{eidx}', tg, kt, delay=d_del):
                                progressed = True

                for eidx, cl, mx, my, mz, tn, tg, kt, _sf, mn in a_wmons:
                    if cl == 'monster_boss' and tn and tn not in fired_targets:
                        continue
                    killable = bool(mn is not None and reach_cur[mn])
                    if not killable and np.any(reach_cur):
                        killable = _bsp_los_from_reach(reach_cur, mx, my, mz + 8.0, closed_raw=closed_raw)
                    if not killable and monster_teles and np.any(reach_cur):
                        mspec_ = MONSTER_SPECS.get(cl)
                        m_hxy = float(mspec_[1]) if mspec_ else 16.0
                        m_eh = float(mspec_[3]) if mspec_ else 64.0
                        closet_walk = None
                        for tname_m, tsf_m, tbox_m, dst_m, (tox_m, toy_m, toz_m), tcells_m in monster_teles:
                            if not active_on(tsf_m):
                                continue
                            if tname_m and tname_m not in fired_targets:
                                continue
                            can_enter = (tbox_m[0] - m_hxy <= mx <= tbox_m[3] + m_hxy
                                         and tbox_m[1] - m_hxy <= my <= tbox_m[4] + m_hxy
                                         and tbox_m[2] - m_eh <= (mz - 24.0) <= tbox_m[5])
                            if not can_enter and mn is not None and mn < N_static and tcells_m:
                                if closet_walk is None:
                                    closet_walk = bfs1(mn, fwd)
                                can_enter = any(n_ < N_static and closet_walk[n_] for n_ in tcells_m)
                            if not can_enter:
                                continue
                            if ((dst_m is not None and reach_cur[dst_m])
                                    or _bsp_los_from_reach(reach_cur, tox_m, toy_m, toz_m + 8.0, closed_raw=closed_raw)):
                                killable = True
                                break
                    if killable and _emit_target(f'mon_{eidx}', tg, kt):
                        progressed = True

                for eidx, tn, tg, kt, _sf in a_relays:
                    if tn and tn in fired_targets:
                        r_del = relay_delay.get(eidx, 0.0) + (0.0 if tn in imm_fired_targets else 1.0)
                        if _emit_target(f'relay_{eidx}', tg, kt, reusable=bool(target_reusable.get(tn)), delay=r_del):
                            progressed = True
                for eidx, tn, tg, kt, cnt, _sf, _lbl in a_counters:
                    if not tn:
                        continue
                    srcs = target_sources.get(tn, set())
                    if target_reusable.get(tn) or len(srcs) >= cnt:
                        c_del = counter_delay.get(eidx, 0.0) + (0.0 if tn in imm_fired_targets else 1.0)
                        if _emit_target(f'counter_{eidx}', tg, kt, delay=c_del):
                            progressed = True

                if progressed:
                    continue  # judge removed door floors only once every other route is open

                # A door floor only outlives its killtarget if reachable without touching the killer trigger(s),
                # or crossable within the trigger/relay delay before removal.
                gone_ = set()
                recut_ = False
                if killed_targets and reached_door_phases:
                    for kt_name in killed_targets:
                        kentries = [
                            (eidx_, tbox_, kd_) for eidx_, tbox_, kd_ in kill_trigger_boxes.get(kt_name, ())
                            if eidx_ in player_activated_triggers
                        ]
                        if not kentries:
                            continue
                        ksig = frozenset((eidx_, kd_) for eidx_, _, kd_ in kentries)
                        if kill_prune_sig.get(kt_name) == ksig:
                            continue
                        kill_prune_sig[kt_name] = ksig
                        kd_ = {dr[0] for dr in a_doors if dr[4] == kt_name} & {m_ for m_, _ph in reached_door_phases}
                        if kd_:
                            kd_nodes = {dn_ for dn_ in active_door_nodes if any(op_[0] in kd_ for op_ in door_node_owners[dn_])}
                            pre_ = _bsp_reach_without_touching([tb_ for _, tb_, _ in kentries], cur_graph, enter=kd_nodes, start_n=sim_start, start_drop=eff_drops, tele_drop_edges=tele_drop_edges)
                            keep_ = {op_ for dn_ in active_door_nodes if pre_[dn_] for op_ in door_node_owners[dn_]}
                            lost_ = {dn_ for dn_ in kd_nodes if not pre_[dn_]}
                            unreached_kd = {op_ for op_ in reached_door_phases if op_[0] in kd_ and op_ not in keep_}
                            if (unreached_kd or lost_) and any(kd_d > 0.0 for _, _, kd_d in kentries):
                                rem_map = {
                                    e_: ('kill', {dn_ for dn_ in kd_nodes if any(op_[0] == e_ and op_ in active_door_phases for op_ in door_node_owners[dn_])}, 0.0)
                                    for e_ in kd_
                                }
                                _bm, _cl, crossed_e = _bsp_eval_door_timing(
                                    rem_map, _bsp_seed_taus_from_pre(kentries, pre_, cur_graph),
                                    [(tb_, kd_d) for _, tb_, kd_d in kentries],
                                    pre_, cur_graph, closed_raw=closed_raw,
                                )
                                if crossed_e:
                                    unreached_kd = {op_ for op_ in unreached_kd if op_[0] not in crossed_e}
                                    lost_ = {dn_ for dn_ in lost_ if not any(op_[0] in crossed_e for op_ in door_node_owners[dn_])}
                                    if not unreached_kd and not lost_:
                                        continue
                            gone_ |= unreached_kd
                            # Past a killtarget trigger touched on the door, the floor is gone: drop all
                            # post-trigger bridge cells and add one-way running jumps (288u at g=800,
                            # gravity-scaled, more when dropping) from unobstructed pre-trigger nodes.
                            if lost_ and keep_:
                                c_n_, c_e_, x_a_ = cur_graph
                                land_ = set()
                                for l_ in lost_:
                                    for v_, _, k_e in _sp_edges_of(l_):
                                        if (k_e not in ('tele', 'plat', 'door_lift', 'cut_jump')
                                                and v_ not in c_n_ and (l_, v_) not in c_e_
                                                and v_ not in kd_nodes and not pre_[v_]):
                                            land_.add(v_)
                                    ex_l = x_a_.get(l_)
                                    if ex_l:
                                        for v_, _, k_e in ex_l:
                                            if (k_e not in ('tele', 'plat', 'door_lift', 'cut_jump')
                                                    and v_ not in c_n_ and v_ not in kd_nodes and not pre_[v_]):
                                                land_.add(v_)
                                if land_:
                                    _in_kbox = lambda p_: any(
                                        b0[0] - 16.0 < p_[0] < b1[0] + 16.0 and b0[1] - 16.0 < p_[1] < b1[1] + 16.0
                                        and b0[2] - 56.0 < p_[2] < b1[2] for _, (b0, b1), _ in kentries
                                    )
                                    _jclear = lambda a_, b_: (
                                        not (closed_raw and any(_seg_aabb_intersects(a_, b_, b0, b1) for b0, b1 in closed_raw))
                                        and _los_multi_exact(roots0, B.nplane, B.nchild, B.lcont, B.pn, B.pd,
                                                             a_[0], a_[1], a_[2], b_[0], b_[1], b_[2])
                                    )
                                    land_pts = [(vn_, node_xyz[vn_]) for vn_ in land_]
                                    lx0 = min(p_[0] for _, p_ in land_pts)
                                    lx1 = max(p_[0] for _, p_ in land_pts)
                                    ly0 = min(p_[1] for _, p_ in land_pts)
                                    ly1 = max(p_[1] for _, p_ in land_pts)
                                    lz0 = min(p_[2] for _, p_ in land_pts)
                                    free_ = []
                                    for n_raw in np.nonzero(pre_)[0]:
                                        n_ = int(n_raw)
                                        q_ = node_xyz[n_]
                                        if n_ in kd_nodes and _in_kbox(q_):
                                            continue
                                        if q_[2] < lz0 - sp_jump_h:
                                            continue
                                        max_r = sp_cut_jump_r + max(0.0, q_[2] - lz0)
                                        if lx0 - max_r <= q_[0] <= lx1 + max_r and ly0 - max_r <= q_[1] <= ly1 + max_r:
                                            free_.append((n_, q_))
                                    for vn_, p_ in land_pts:
                                        p32 = (p_[0], p_[1], p_[2] + 32.0)
                                        cands_ = []
                                        for un_, q_ in free_:
                                            if q_[2] >= p_[2] - sp_jump_h:
                                                dh = math.hypot(q_[0] - p_[0], q_[1] - p_[1])
                                                if dh <= sp_cut_jump_r + max(0.0, q_[2] - p_[2]):
                                                    cands_.append((dh, un_, q_))
                                        cands_.sort()
                                        for _dh, un_, q_ in cands_:
                                            q32 = (q_[0], q_[1], q_[2] + 32.0)
                                            if _jclear(q32, p32) or (
                                                q_[2] > p_[2]
                                                and _jclear(q32, (p_[0], p_[1], q_[2] + 32.0))
                                                and _jclear((p_[0], p_[1], q_[2] + 32.0), p32)
                                            ):
                                                jset_ = cut_jumps.setdefault(un_, set())
                                                if vn_ not in jset_:
                                                    jset_.add(vn_)
                                                    recut_ = True
                                                break
                            for op_ in {op_ for dn_ in lost_ for op_ in door_node_owners[dn_]} & keep_:
                                if op_[0] in kd_:
                                    cur_op_nodes = {dn_ for dn_ in kd_nodes if op_ in door_node_owners[dn_]}
                                    new_cut = (cut_floors[op_] if op_ in cut_floors else cur_op_nodes) - lost_
                                    if op_ not in cut_floors or new_cut != cut_floors[op_]:
                                        cut_floors[op_] = new_cut
                                        recut_ = True

                # A wait<0 (non-toggle) door's init floor only outlives its target if reachable before
                # touching the firing trigger(s), or crossable/boardable under unified delay + motion timing.
                if fired_targets and reached_door_phases and door_stay_open:
                    for fn_name in fired_targets:
                        fentries = [
                            (eidx_, tbox_, fd_) for eidx_, tbox_, fd_ in fire_trigger_boxes.get(fn_name, ())
                            if eidx_ in player_activated_triggers
                        ]
                        if not fentries:
                            continue
                        fsig = frozenset((eidx_, fd_) for eidx_, _, fd_ in fentries)
                        if fire_prune_sig.get(fn_name) == fsig:
                            continue
                        fire_prune_sig[fn_name] = fsig
                        fd_ = {
                            dr[0] for dr in a_doors
                            if dr[0] in door_stay_open and fn_name in group_tnames[door_gid_by_eidx[dr[0]]]
                        } & {m_ for m_, ph_ in reached_door_phases if ph_ == 'init'}
                        if not fd_:
                            continue
                        init_dns_by_e = {
                            e_: {dn_ for dn_ in active_door_nodes if (e_, 'init') in door_node_owners[dn_]}
                            for e_ in fd_
                        }
                        groups_by_pre = {}
                        for eidx_f in fd_:
                            idns = init_dns_by_e[eidx_f]
                            pre_e = tuple(
                                (ei_, tb_, td_) for ei_, tb_, td_ in fentries
                                if not any(
                                    tb_[0][0] - 16.0 < node_xyz[dn_][0] < tb_[1][0] + 16.0
                                    and tb_[0][1] - 16.0 < node_xyz[dn_][1] < tb_[1][1] + 16.0
                                    and tb_[0][2] - 56.0 < node_xyz[dn_][2] < tb_[1][2]
                                    for dn_ in idns
                                )
                            )
                            if pre_e:
                                groups_by_pre.setdefault(pre_e, []).append(eidx_f)
                        for pre_e, elist in groups_by_pre.items():
                            pre_ = _bsp_reach_without_touching([tb_ for _, tb_, _ in pre_e], cur_graph, start_n=sim_start, start_drop=eff_drops, tele_drop_edges=tele_drop_edges)
                            unreached_e = [e_ for e_ in elist if not any(pre_[dn_] for dn_ in init_dns_by_e[e_])]
                            if not unreached_e:
                                continue
                            rem_map = {e_: ('retract', init_dns_by_e[e_], 0.0) for e_ in unreached_e}
                            boardable_e, _cl, crossed_e = _bsp_eval_door_timing(
                                rem_map, _bsp_seed_taus_from_pre(pre_e, pre_, cur_graph),
                                [(tb_, td_) for _, tb_, td_ in pre_e],
                                pre_, cur_graph, closed_raw=closed_raw,
                            )
                            for e_ in unreached_e:
                                if e_ not in boardable_e and e_ not in crossed_e:
                                    gone_.add((e_, 'init'))

                if gone_ or recut_:
                    _restart_without(gone_)
                    reach_cur = np.zeros(N_sp, bool)
                    continue
                if a_exits and runoff_only_trigs:
                    chk_plat_rides = [
                        ps for ps in G['plat_specs']
                        if (not ps.get('blocked')
                            and active_on(int(ps.get('spawnflags', 0) or 0))
                            and (not ps.get('triggered') or ps.get('targetname') in fired_targets))
                    ]
                    chk_exits = set()
                    for _eidx, _box, _sf, ecells in a_exits:
                        hit_ex = [n for n in ecells if reach_cur[n]]
                        if not hit_ex and eff_drops and sim_start is not None and any(_drop_hits_box(ds_, _box) for ds_ in eff_drops):
                            hit_ex = [sim_start]
                        if not hit_ex and a_teles:
                            for teidx_x, tn_t, tcells_t, _edst, etdrops in a_teles:
                                if (teidx_x not in blocked_tele_eidxs and etdrops
                                        and (not tn_t or tn_t in fired_targets) and any(_drop_hits_box(ds_, _box) for ds_ in etdrops)):
                                    r_ts = [n_ for n_ in tcells_t if reach_cur[n_]]
                                    if r_ts:
                                        hit_ex.extend(r_ts)
                        if not hit_ex and np.any(reach_cur):
                            hit_ex = _bsp_trigger_fall_nodes(_box, reach_cur, cur_graph, closed_raw=closed_raw, plat_rides=chk_plat_rides, allow_open_pit=True, hurt_boxes=active_hurt_boxes)
                        chk_exits.update(hit_ex)
                    if chk_exits:
                        rev_chk = defaultdict(list)
                        c_nodes_ck, c_edges_ck, x_adj_ck = cur_graph
                        for u_ in np.nonzero(reach_cur)[0]:
                            iu = int(u_)
                            for v_, _, _ in _sp_edges_of(iu):
                                if reach_cur[v_] and v_ not in c_nodes_ck and (iu, v_) not in c_edges_ck:
                                    rev_chk[v_].append(iu)
                            ex_u = x_adj_ck.get(iu)
                            if ex_u:
                                for v_, _, _ in ex_u:
                                    if reach_cur[v_] and v_ not in c_nodes_ck:
                                        rev_chk[v_].append(iu)
                        live_chk = np.zeros(N_sp, bool)
                        dq_lc = deque(chk_exits)
                        for gn_ in chk_exits:
                            live_chk[gn_] = True
                        while dq_lc:
                            u_ = dq_lc.popleft()
                            for prev_ in rev_chk.get(u_, ()):
                                if not live_chk[prev_]:
                                    live_chk[prev_] = True
                                    dq_lc.append(prev_)
                        bad_runoff = {eidx_ for eidx_, lset_ in runoff_only_trigs.items() if not any(live_chk[v_] for v_ in lset_)}
                        if bad_runoff:
                            barred_runoff_trigs.update(bad_runoff)
                            barred_phases.clear()
                            cut_floors.clear()
                            cut_jumps.clear()
                            _restart_without(())
                            reach_cur = np.zeros(N_sp, bool)
                            continue
                break

            exit_reached = set()
            final_plat_rides = [
                ps for ps in G['plat_specs']
                if (not ps.get('blocked')
                    and active_on(int(ps.get('spawnflags', 0) or 0))
                    and (not ps.get('triggered') or ps.get('targetname') in fired_targets))
            ]
            for _eidx, _box, _sf, ecells in a_exits:
                hit_ex = [n for n in ecells if reach_cur[n]]
                if not hit_ex and eff_drops and sim_start is not None and any(_drop_hits_box(ds_, _box) for ds_ in eff_drops):
                    hit_ex = [sim_start]
                if not hit_ex and a_teles:
                    for teidx_x, tn_t, tcells_t, _edst, etdrops in a_teles:
                        if (teidx_x not in blocked_tele_eidxs and etdrops
                                and (not tn_t or tn_t in fired_targets) and any(_drop_hits_box(ds_, _box) for ds_ in etdrops)):
                            r_ts = [n_ for n_ in tcells_t if reach_cur[n_]]
                            if r_ts:
                                hit_ex.extend(r_ts)
                if not hit_ex and np.any(reach_cur):
                    hit_ex = _bsp_trigger_fall_nodes(_box, reach_cur, cur_graph, closed_raw=closed_raw, plat_rides=final_plat_rides, allow_open_pit=True, hurt_boxes=active_hurt_boxes)
                exit_reached.update(hit_ex)

            final_key_groups = {'silver': set(), 'gold': set()}
            for gid, gkey in group_key_req.items():
                if gkey is None:
                    continue
                members = door_groups[gid]
                if (group_tnames[gid] & fired_targets) or any(m[6] or (m[4] and m[4] in killed_targets) for m in members):
                    continue
                final_key_groups[gkey].add(gid)

            return dict(
                reach=reach_cur, graph=cur_graph, closed_boxes=closed_boxes,
                closed_raw=closed_raw, sim_start=sim_start, eff_drops=eff_drops,
                tele_redirects=tele_redirects, tele_drop_edges=tele_drop_edges,
                active_door_nodes=active_door_nodes, active_lift_adj=active_lift_adj,
                unlocked_keys=unlocked_keys, collected_keys=collected_keys,
                key_door_groups=final_key_groups, open_key_groups=open_key_groups,
                door_groups=door_groups, group_touch_nodes=group_touch_nodes,
                reached_door_phases=reached_door_phases,
                door_gid_by_eidx=door_gid_by_eidx,
                group_key_req=group_key_req, group_tnames=group_tnames, fired_targets=fired_targets,
                killed_targets=killed_targets, target_sources=target_sources,
                target_reusable=target_reusable, open_doors=open_doors,
                exit_reached=exit_reached,
                player_activated_buttons=player_activated_buttons,
                player_activated_triggers=player_activated_triggers,
                a_keys=a_keys, a_witems=a_witems, a_wmons=a_wmons,
                a_doors=a_doors, a_buttons=a_buttons,
                a_btrigs=a_btrigs, a_relays=a_relays, a_plats=a_plats,
                a_gteles=a_gteles, a_teles=a_teles,
                a_egates=a_egates, a_bgates=a_bgates,
                a_counters=a_counters, a_exits=a_exits, plat_rides=final_plat_rides,
                a_hurts=a_hurts, active_hurt_boxes=active_hurt_boxes,
                start_hurt_hit=start_hurt_hit, blocked_tele_eidxs=blocked_tele_eidxs,
                blocked_tele_pairs=blocked_tele_pairs,
                serverflags=serverflags,
            )

        def _sp_order_search_bsp(sim, skill_bit, max_states=256, preserve_bridge_floors=()):
            """Bounded event-order / state search on compiled BSP SP graph for:
            1) Multi-key wrong-order stranding (2+ same-color key doors where an optional/early
               door consumes a key needed to reach the exit).
            2) Return-trip stranding after an irreversible one-way bridge removal (killtarget or
               wait<0 target) that tracks player location and permanently removes door phases.
            Returns None when neither condition applies, else a dict with search verdicts.
            """
            sim_start = sim['sim_start']
            if sim_start is None or not sim['a_exits'] or not sim['exit_reached']:
                return None

            a_keys = sim['a_keys']
            a_witems = sim['a_witems']
            a_wmons = sim['a_wmons']
            a_doors = sim['a_doors']
            a_buttons = sim['a_buttons']
            a_btrigs = sim['a_btrigs']
            a_relays = sim['a_relays']
            a_plats = sim['a_plats']
            a_gteles = sim['a_gteles']
            a_teles = sim['a_teles']
            a_egates = sim['a_egates']
            a_bgates = sim['a_bgates']
            a_counters = sim['a_counters']
            a_exits = sim['a_exits']
            a_hurts = sim['a_hurts']
            tele_redirects = sim['tele_redirects']
            tele_drop_edges = sim['tele_drop_edges']
            eff_drops = sim['eff_drops']
            serverflags = sim['serverflags']
            door_groups = sim['door_groups']
            door_gid_by_eidx = sim['door_gid_by_eidx']
            group_key_req = sim['group_key_req']
            group_tnames = sim['group_tnames']
            group_touch_nodes = sim['group_touch_nodes']
            reached_phases = sim['reached_door_phases']
            active_on = lambda sf: skill_bit == 0 or (sf & skill_bit) == 0

            relays_by_tname = defaultdict(list)
            for reidx_, rtn_, rtg_, rkt_, _rsf in a_relays:
                if rtn_:
                    relays_by_tname[rtn_].append((rtg_, rkt_, relay_delay.get(reidx_, 0.0)))
            counter_by_tname = defaultdict(list)
            counter_tnames = set()
            for c_ in a_counters:
                if c_[1]:
                    counter_by_tname[c_[1]].append(c_)
                    counter_tnames.add(c_[1])
            btn_by_tname = defaultdict(list)
            for b_ in a_buttons:
                if b_[2] and (b_[3] or b_[4]):
                    btn_by_tname[b_[2]].append((b_[0], b_[3], b_[4], b_[6] >= 0))
            btrig_by_tname = defaultdict(list)
            for t_ in a_btrigs:
                if t_[3] and (t_[4] or t_[5]):
                    btrig_by_tname[t_[3]].append((t_[0], t_[4], t_[5], t_[8]))
            door_by_tname = defaultdict(list)
            for dr_ in a_doors:
                if dr_[9] or dr_[10]:
                    for tn_d in group_tnames[door_gid_by_eidx[dr_[0]]]:
                        door_by_tname[tn_d].append((dr_[0], dr_[9], dr_[10]))

            def _trans_effects_timed(base_delay, tgt_, ktgt_):
                fires_d, kills_d = {}, {}
                pq_e = []
                if ktgt_:
                    kills_d[ktgt_] = base_delay
                if tgt_:
                    fires_d[tgt_] = base_delay
                    heapq.heappush(pq_e, (base_delay, tgt_))
                while pq_e:
                    d_cur, cur_t = heapq.heappop(pq_e)
                    if d_cur > fires_d.get(cur_t, 1e18) + 1e-9:
                        continue
                    for rtg_, rkt_, rdel_ in relays_by_tname.get(cur_t, ()):
                        dn_ = d_cur + rdel_
                        if rkt_ and dn_ < kills_d.get(rkt_, 1e18) - 1e-9:
                            kills_d[rkt_] = dn_
                        if rtg_ and dn_ < fires_d.get(rtg_, 1e18) - 1e-9:
                            fires_d[rtg_] = dn_
                            heapq.heappush(pq_e, (dn_, rtg_))
                    for ci_, _ctn, ctg_, ckt_, _ccnt, _csf, _clab in counter_by_tname.get(cur_t, ()):
                        dn_ = d_cur + counter_delay.get(ci_, 0.0)
                        if ckt_ and dn_ < kills_d.get(ckt_, 1e18) - 1e-9:
                            kills_d[ckt_] = dn_
                        if ctg_ and dn_ < fires_d.get(ctg_, 1e18) - 1e-9:
                            fires_d[ctg_] = dn_
                            heapq.heappush(pq_e, (dn_, ctg_))
                    for bi_, btg_, bkt_, _breus in btn_by_tname.get(cur_t, ()):
                        dn_ = d_cur + button_delay.get(bi_, 0.0)
                        if bkt_ and dn_ < kills_d.get(bkt_, 1e18) - 1e-9:
                            kills_d[bkt_] = dn_
                        if btg_ and dn_ < fires_d.get(btg_, 1e18) - 1e-9:
                            fires_d[btg_] = dn_
                            heapq.heappush(pq_e, (dn_, btg_))
                    for ti_, ttg_, tkt_, _treus in btrig_by_tname.get(cur_t, ()):
                        dn_ = d_cur + btrig_delay.get(ti_, 0.0)
                        if tkt_ and dn_ < kills_d.get(tkt_, 1e18) - 1e-9:
                            kills_d[tkt_] = dn_
                        if ttg_ and dn_ < fires_d.get(ttg_, 1e18) - 1e-9:
                            fires_d[ttg_] = dn_
                            heapq.heappush(pq_e, (dn_, ttg_))
                    for di_, dtg_, dkt_ in door_by_tname.get(cur_t, ()):
                        dn_ = d_cur + door_delay.get(di_, 0.0)
                        if dkt_ and dn_ < kills_d.get(dkt_, 1e18) - 1e-9:
                            kills_d[dkt_] = dn_
                        if dtg_ and dn_ < fires_d.get(dtg_, 1e18) - 1e-9:
                            fires_d[dtg_] = dn_
                            heapq.heappush(pq_e, (dn_, dtg_))
                return fires_d, kills_d

            imm_fired_all = set()
            imm_killed_all = set()
            for eidx_, _cl, _box, _tn, tg_, kt_, _nt, _hl, _reus, _sf, _tc in a_btrigs:
                if tg_ or kt_:
                    f_, k_ = _trans_effects_timed(btrig_delay.get(eidx_, 0.0), tg_, kt_)
                    imm_fired_all |= f_.keys()
                    imm_killed_all |= k_.keys()
            for be_, _bx, _btn, btg_, bkt_, *_ in a_buttons:
                if btg_ or bkt_:
                    f_, k_ = _trans_effects_timed(button_delay.get(be_, 0.0), btg_, bkt_)
                    imm_fired_all |= f_.keys()
                    imm_killed_all |= k_.keys()
            for _ke, _kk, _ksf, _kc, ktg_, kkt_ in a_keys:
                if ktg_ or kkt_:
                    f_, k_ = _trans_effects_timed(0.0, ktg_, kkt_)
                    imm_fired_all |= f_.keys()
                    imm_killed_all |= k_.keys()
            for _we, _wsf, _wc, wtg_, wkt_ in a_witems:
                if wtg_ or wkt_:
                    f_, k_ = _trans_effects_timed(0.0, wtg_, wkt_)
                    imm_fired_all |= f_.keys()
                    imm_killed_all |= k_.keys()
            for dr_ in a_doors:
                if dr_[9] or dr_[10]:
                    f_, k_ = _trans_effects_timed(door_delay.get(dr_[0], 0.0), dr_[9], dr_[10])
                    imm_fired_all |= f_.keys()
                    imm_killed_all |= k_.keys()
            for _me, _mcl, _mx, _my, _mz, _mtn, mtg_, mkt_, _msf, _mn in a_wmons:
                if mtg_ or mkt_:
                    f_, k_ = _trans_effects_timed(0.0, mtg_, mkt_)
                    imm_fired_all |= f_.keys()
                    imm_killed_all |= k_.keys()

            preserve_set = set(preserve_bridge_floors)
            removable_doors = set()
            removable_kill_tnames = set()
            removable_retract_tnames = set()
            door_by_eidx = {dr_[0]: dr_ for dr_ in a_doors}
            for dr_ in a_doors:
                eidx_ = dr_[0]
                if eidx_ in preserve_set:
                    continue
                tn_ = dr_[4]
                gid_ = door_gid_by_eidx[eidx_]
                gtn_ = group_tnames[gid_]
                has_init_r = (eidx_, 'init') in reached_phases
                has_act_r = (eidx_, 'act') in reached_phases
                is_rem = False
                if (has_init_r or has_act_r) and tn_ and tn_ in imm_killed_all:
                    is_rem = True
                    removable_kill_tnames.add(tn_)
                if has_init_r and eidx_ in door_stay_open and gtn_ and (gtn_ & imm_fired_all):
                    is_rem = True
                    removable_retract_tnames.update(gtn_ & imm_fired_all)
                if has_init_r and eidx_ in door_stay_open and group_key_req[gid_] is not None:
                    is_rem = True
                if is_rem:
                    removable_doors.add(eidx_)

            rel_fire_tnames = set(counter_tnames) | set(removable_retract_tnames)
            for gid_, gtn_ in group_tnames.items():
                rel_fire_tnames |= gtn_
            for ps_ in a_plats:
                if ps_.get('targetname'):
                    rel_fire_tnames.add(ps_['targetname'])
            for _te, tn_t, *_ in a_teles:
                if tn_t:
                    rel_fire_tnames.add(tn_t)
            for b_ in a_buttons:
                if b_[2]:
                    rel_fire_tnames.add(b_[2])
            for t_ in a_btrigs:
                if t_[3]:
                    rel_fire_tnames.add(t_[3])
            for r_ in a_relays:
                if r_[1]:
                    rel_fire_tnames.add(r_[1])
            for m_ in a_wmons:
                if m_[5]:
                    rel_fire_tnames.add(m_[5])
            for m_t in monster_teles:
                if m_t[0]:
                    rel_fire_tnames.add(m_t[0])
            rel_kill_tnames = set(removable_kill_tnames)
            for dr_ in a_doors:
                if dr_[4]:
                    rel_kill_tnames.add(dr_[4])
            for h_ in a_hurts:
                if h_[3]:
                    rel_kill_tnames.add(h_[3])
            for eg_ in a_egates:
                if eg_[3]:
                    rel_kill_tnames.add(eg_[3])
            for bg_ in a_bgates:
                if bg_[2]:
                    rel_kill_tnames.add(bg_[2])

            def _key_rel_sig(itgt_, iktgt_):
                return (
                    itgt_ if (itgt_ and itgt_ in rel_fire_tnames) else '',
                    iktgt_ if (iktgt_ and iktgt_ in rel_kill_tnames) else '',
                )

            multi_sig_cols = {
                kk_ for kk_ in ('silver', 'gold')
                if len({
                    _key_rel_sig(k_[4], k_[5]) for k_ in a_keys
                    if k_[1] == kk_ and k_[0] in sim['collected_keys'][kk_]
                }) >= 2
            }
            # With removable bridges, identically wired keys are not interchangeable: where a key
            # lies decides whether it can still be fetched after a bridge is gone.
            loc_cols = {
                kk_ for kk_ in ('silver', 'gold')
                if removable_doors and len(sim['collected_keys'][kk_]) >= 2
            }
            multi_sig_cols |= loc_cols
            has_multi_key = any(
                len(sim['key_door_groups'][kk]) >= 2 and len(sim['collected_keys'][kk]) >= 1
                for kk in ('silver', 'gold')
            ) or bool(multi_sig_cols)

            if not has_multi_key and not removable_doors and not preserve_set:
                return None

            def _destr_targets(tgt_, ktgt_, base_delay=0.0):
                if not removable_doors or not (tgt_ or ktgt_):
                    return frozenset(), frozenset()
                f_, k_ = _trans_effects_timed(base_delay, tgt_, ktgt_)
                return frozenset(f_.keys() & removable_retract_tnames), frozenset(k_.keys() & removable_kill_tnames)

            destr_btrigs = {}
            destr_buttons = {}
            destr_keys = {}
            destr_witems = {}
            destr_doors = {}
            destr_wmons = {}
            btrig_by_eidx = {t_[0]: t_ for t_ in a_btrigs}
            key_by_eidx = {k_[0]: k_ for k_ in a_keys}
            wmon_by_eidx = {m_[0]: m_ for m_ in a_wmons}
            for t_ in a_btrigs:
                eidx_, _cl, box_, _tn, tg_, kt_, _nt, _hl, _reus, _sf, _tc = t_
                rf_, rk_ = _destr_targets(tg_, kt_, btrig_delay.get(eidx_, 0.0))
                if rf_ or rk_:
                    destr_btrigs[eidx_] = (rf_, rk_, (box_[:3], box_[3:]))
            for b_ in a_buttons:
                rf_, rk_ = _destr_targets(b_[3], b_[4], button_delay.get(b_[0], 0.0))
                if rf_ or rk_:
                    destr_buttons[b_[0]] = (rf_, rk_)
            for k_ in a_keys:
                rf_, rk_ = _destr_targets(k_[4], k_[5])
                if rf_ or rk_:
                    destr_keys[k_[0]] = (rf_, rk_)
            for w_ in a_witems:
                rf_, rk_ = _destr_targets(w_[3], w_[4])
                if rf_ or rk_:
                    destr_witems[w_[0]] = (rf_, rk_)
            for dr_ in a_doors:
                rf_, rk_ = _destr_targets(dr_[9], dr_[10], door_delay.get(dr_[0], 0.0))
                if rf_ or rk_:
                    destr_doors[dr_[0]] = (rf_, rk_)
            for m_ in a_wmons:
                rf_, rk_ = _destr_targets(m_[6], m_[7])
                if rf_ or rk_:
                    destr_wmons[m_[0]] = (rf_, rk_)

            key_color = {k_[0]: k_[1] for k_ in a_keys}
            door_phase_nodes = defaultdict(set)
            for dn_, owners_ in door_node_owners.items():
                for op_ in owners_:
                    door_phase_nodes[op_].add(dn_)

            def _still_destructive(rf_, rk_, fired_, killed_):
                return any(t_ not in fired_ for t_ in rf_) or any(t_ not in killed_ for t_ in rk_)

            def _mask_of(node_set):
                m_ = np.zeros(N_sp, bool)
                for n_ in node_set:
                    m_[n_] = True
                return m_

            def _bsp_los_nodes(node_set, tx_, ty_, tz_, closed_raw=()):
                hits_ = []
                for n_ in node_set:
                    rx_, ry_, rf_ = node_xyz[n_]
                    rez_ = rf_ + EYE
                    if (rx_ - tx_) ** 2 + (ry_ - ty_) ** 2 + (rez_ - tz_) ** 2 > 2048.0 * 2048.0:
                        continue
                    if closed_raw and any(_seg_aabb_intersects((rx_, ry_, rez_), (tx_, ty_, tz_), b0, b1) for b0, b1 in closed_raw):
                        continue
                    if _los_multi_exact(roots0, B.nplane, B.nchild, B.lcont, B.pn, B.pd, rx_, ry_, rez_, tx_, ty_, tz_):
                        hits_.append(n_)
                return hits_

            def _drop_from_vanished_door(dst_, closed_nodes_, closed_boxes_, active_door_nodes_):
                if dst_ is None:
                    return None
                if dst_ not in door_node_owners or dst_ in active_door_nodes_:
                    return None if dst_ in closed_nodes_ else dst_
                gi_, gj_, dz_ = sp_floor_nodes[dst_]
                dx_, dy_, _ = node_xyz[dst_]
                fls_ = sp_colof.get((gi_, gj_))
                if not fls_:
                    return None
                below_ = [
                    (nf_, sp_nid[(gi_, gj_, k_)])
                    for k_, nf_ in enumerate(fls_)
                    if nf_ < dz_
                    and not (sp_nid[(gi_, gj_, k_)] in door_node_owners and sp_nid[(gi_, gj_, k_)] not in active_door_nodes_)
                ]
                if not below_:
                    return None
                z_, n_ = max(below_)
                if (n_ in closed_nodes_
                        or not _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, dx_, dy_, dz_ + 24.5, dx_, dy_, z_ + 24.5)
                        or any(_seg_aabb_intersects((dx_, dy_, dz_), (dx_, dy_, z_), b0, b1) for b0, b1 in closed_boxes_)):
                    return None
                return n_

            def _apply_emit(src_id, tgt_, ktgt_, reusable_, fired_, killed_, csources_, creusable_, allow_destr=True):
                if not allow_destr:
                    if tgt_ and tgt_ in removable_retract_tnames and tgt_ not in fired_:
                        tgt_ = ''
                    if ktgt_ and ktgt_ in removable_kill_tnames and ktgt_ not in killed_:
                        ktgt_ = ''
                changed_ = False
                if tgt_:
                    if tgt_ in rel_fire_tnames and tgt_ not in fired_:
                        fired_.add(tgt_)
                        changed_ = True
                    if tgt_ in counter_tnames:
                        s_ = csources_.setdefault(tgt_, set())
                        if src_id not in s_:
                            s_.add(src_id)
                            changed_ = True
                        if reusable_ and tgt_ not in creusable_:
                            creusable_.add(tgt_)
                            changed_ = True
                if ktgt_ and ktgt_ in rel_kill_tnames and ktgt_ not in killed_:
                    killed_.add(ktgt_)
                    changed_ = True
                if not changed_:
                    return False

                def _prop_one(s_id, eff_tg, eff_kt, reus_p):
                    did_ = False
                    if not allow_destr and ((eff_tg in removable_retract_tnames and eff_tg not in fired_)
                                            or (eff_kt in removable_kill_tnames and eff_kt not in killed_)):
                        return False
                    if eff_tg:
                        if eff_tg in rel_fire_tnames and eff_tg not in fired_:
                            fired_.add(eff_tg)
                            did_ = True
                        if eff_tg in counter_tnames:
                            s_ = csources_.setdefault(eff_tg, set())
                            if s_id not in s_:
                                s_.add(s_id)
                                did_ = True
                            if reus_p and eff_tg not in creusable_:
                                creusable_.add(eff_tg)
                                did_ = True
                    if eff_kt and eff_kt in rel_kill_tnames and eff_kt not in killed_:
                        killed_.add(eff_kt)
                        did_ = True
                    return did_

                prog_ = True
                while prog_:
                    prog_ = False
                    for reidx_, rtn_, rtg_, rkt_, _rsf in a_relays:
                        if rtn_ and rtn_ in fired_:
                            if _prop_one(f'relay_{reidx_}', rtg_, rkt_, rtn_ in creusable_):
                                prog_ = True
                    for ceidx_, ctn_, ctg_, ckt_, ccnt_, _csf, _clab in a_counters:
                        if ctn_ and (ctn_ in creusable_ or len(csources_.get(ctn_, ())) >= ccnt_):
                            if _prop_one(f'counter_{ceidx_}', ctg_, ckt_, False):
                                prog_ = True
                    for btn_t, b_list in btn_by_tname.items():
                        if btn_t in fired_:
                            for bi_, btg_, bkt_, breus_ in b_list:
                                if _prop_one(f'btn_{bi_}', btg_, bkt_, breus_):
                                    prog_ = True
                    for bt_t, t_list in btrig_by_tname.items():
                        if bt_t in fired_:
                            for ti_, ttg_, tkt_, treus_ in t_list:
                                if _prop_one(f'trig_{ti_}', ttg_, tkt_, treus_):
                                    prog_ = True
                    for dr_t, d_list in door_by_tname.items():
                        if dr_t in fired_:
                            for di_, dtg_, dkt_ in d_list:
                                if _prop_one(f'door_{di_}', dtg_, dkt_, False):
                                    prog_ = True
                return True

            def _build_world_graph(fired_, killed_, key_spent_, shoot_open_doors_, fired_destr_trigs_):
                closed_boxes = []
                closed_raw = []
                hurt_zpad = SP_TRIGGER_HURT_Z_PAD + 1e-3
                active_hurt_boxes = [
                    ((hb_[0] - 15.5, hb_[1] - 15.5, hb_[2] - (56.0 + hurt_zpad)),
                     (hb_[3] + 15.5, hb_[4] + 15.5, hb_[5] + hurt_zpad))
                    for _he, hb_, _hdmg, htn_, _hsf, hleth_ in a_hurts
                    if hleth_ and not (htn_ and htn_ in killed_)
                ]
                if active_hurt_boxes:
                    closed_boxes.extend(active_hurt_boxes)
                if (serverflags & 15) != 15:
                    for _beidx, bbox, btn, _bsf, _blbl in a_bgates:
                        if btn and btn in killed_:
                            continue
                        closed_boxes.append(((bbox[0] - 15.5, bbox[1] - 15.5, bbox[2] - 55.5),
                                             (bbox[3] + 15.5, bbox[4] + 15.5, bbox[5] - 0.5)))
                        closed_raw.append(((bbox[0], bbox[1], bbox[2]), (bbox[3], bbox[4], bbox[5])))
                for _eeidx, ebox, ep_bits, etn, _esf, _elbl in a_egates:
                    if ep_bits and (serverflags & ep_bits) != 0:
                        if etn and etn in killed_:
                            continue
                        closed_boxes.append(((ebox[0] - 15.5, ebox[1] - 15.5, ebox[2] - 55.5),
                                             (ebox[3] + 15.5, ebox[4] + 15.5, ebox[5] - 0.5)))
                        closed_raw.append(((ebox[0], ebox[1], ebox[2]), (ebox[3], ebox[4], ebox[5])))

                open_doors = set()
                activated_doors = set()
                for dr_ in a_doors:
                    eidx, cl, box, key_req, tn, hlth, start_open, yes_shoot, _sf, _tg, _kt, _lbl = dr_
                    gid = door_gid_by_eidx[eidx]
                    gkey = group_key_req[gid]
                    gtn = group_tnames[gid]
                    members = door_groups[gid]
                    is_killed = bool(tn and tn in killed_)
                    d_destr = (eidx in destr_doors and _still_destructive(*destr_doors[eidx], fired_, killed_))
                    is_open = start_open
                    is_act = False
                    if not is_open:
                        if gkey is not None:
                            trig_open = bool(gtn & fired_)
                            free_open = trig_open or any(m_[6] or (m_[4] and m_[4] in killed_) for m_ in members)
                            if free_open:
                                is_open = True
                                if trig_open:
                                    is_act = True
                            elif gid in key_spent_:
                                is_open = True
                                is_act = True
                        elif cl == 'func_door':
                            if is_killed:
                                is_open = True
                                is_act = False
                            elif (gtn & fired_) or (not gtn and not d_destr) or (eidx in shoot_open_doors_):
                                is_open = True
                                is_act = True
                        elif cl == 'func_door_secret':
                            if is_killed:
                                is_open = True
                                is_act = False
                            elif (tn and tn in fired_) or ((not tn or yes_shoot) and not d_destr) or (eidx in shoot_open_doors_):
                                is_open = True
                                is_act = True
                    elif start_open and cl == 'func_door':
                        if is_killed:
                            is_act = False
                        elif gkey is not None:
                            if (gtn & fired_) or (gid in key_spent_):
                                is_act = True
                        elif (gtn & fired_) or (not gtn and not d_destr) or (eidx in shoot_open_doors_):
                            is_act = True
                    if is_open:
                        open_doors.add(eidx)
                        if cl == 'func_door' and not is_killed:
                            for m_ in members:
                                open_doors.add(m_[0])
                    if is_act:
                        activated_doors.add(eidx)
                        if cl == 'func_door':
                            for m_ in members:
                                if not (m_[4] and m_[4] in killed_):
                                    activated_doors.add(m_[0])
                for dr_ in a_doors:
                    eidx, box = dr_[0], dr_[2]
                    if eidx not in open_doors:
                        closed_boxes.append(((box[0] - 15.5, box[1] - 15.5, box[2] - 55.5),
                                             (box[3] + 15.5, box[4] + 15.5, box[5] - 0.5)))
                        closed_raw.append(((box[0], box[1], box[2]), (box[3], box[4], box[5])))

                # Strictly non-monotone door floor phases: removed doors STAY removed!
                # Untargeted wait<0 doors (not gtn, no key) stay active like _simulate_sp_bsp.
                active_door_phases = set()
                active_lift_adj = {}
                for dr_ in a_doors:
                    eidx = dr_[0]
                    tn = dr_[4]
                    if eidx in preserve_set:
                        active_door_phases.add((eidx, 'init'))
                        if eidx in activated_doors or ((eidx, 'act') in reached_phases and tn and tn in killed_):
                            active_door_phases.add((eidx, 'act'))
                            for lu_, lv_ in door_lift_edges.get(eidx, ()):
                                active_lift_adj.setdefault(lu_, []).append(lv_)
                        continue
                    if tn and tn in killed_:
                        continue
                    gid = door_gid_by_eidx[eidx]
                    gtn_ = group_tnames[gid]
                    stayed_gone = (
                        eidx in door_stay_open
                        and (bool(gtn_ & fired_) or (group_key_req[gid] is not None and gid in key_spent_))
                    )
                    if not stayed_gone:
                        active_door_phases.add((eidx, 'init'))
                    if eidx in activated_doors:
                        active_door_phases.add((eidx, 'act'))
                        if not stayed_gone:
                            for lu_, lv_ in door_lift_edges.get(eidx, ()):
                                active_lift_adj.setdefault(lu_, []).append(lv_)

                active_door_nodes = {
                    dn_ for dn_, owners_ in door_node_owners.items()
                    if any(op_ in active_door_phases for op_ in owners_)
                }

                blocked_tele_pairs = set()
                blocked_tele_eidxs = set()
                if active_hurt_boxes:
                    for teidx_b, _tn_b, tcells_b, edst_b, etdrops_b in a_teles:
                        if edst_b is None:
                            continue
                        ex_b, ey_b, ef_b = node_xyz[edst_b]
                        dst_hit_h = any(
                            b0[0] < ex_b < b1[0] and b0[1] < ey_b < b1[1] and b0[2] < ef_b < b1[2]
                            for b0, b1 in active_hurt_boxes
                        )
                        drop_hit_h = bool(
                            etdrops_b and any(
                                _drop_hits_pbox(ds_, b0, b1)
                                for ds_ in etdrops_b for b0, b1 in active_hurt_boxes
                            )
                        )
                        if dst_hit_h or drop_hit_h:
                            blocked_tele_eidxs.add(teidx_b)
                            for s_b in tcells_b:
                                blocked_tele_pairs.add((s_b, edst_b))

                graph_w = _build_sp_graph(
                    closed_boxes, fired_, a_plats, a_gteles,
                    active_door_nodes, active_lift_adj, {},
                    tele_redirects=tele_redirects,
                    hurt_boxes=active_hurt_boxes,
                    blocked_tele_pairs=blocked_tele_pairs,
                )

                avoid_tboxes = []
                for eidx_, (rf_, rk_, tbox_) in destr_btrigs.items():
                    if eidx_ in fired_destr_trigs_:
                        continue
                    t_ent = btrig_by_eidx[eidx_]
                    if t_ent[6] or t_ent[7] > 0:  # notouch or shootable
                        continue
                    if _still_destructive(rf_, rk_, fired_, killed_):
                        pmin_ = (tbox_[0][0] - 16.0, tbox_[0][1] - 16.0, tbox_[0][2] - 56.0)
                        pmax_ = (tbox_[1][0] + 16.0, tbox_[1][1] + 16.0, tbox_[1][2])
                        avoid_tboxes.append((eidx_, pmin_, pmax_))

                return (graph_w, closed_boxes, closed_raw, active_hurt_boxes, active_door_phases,
                        active_door_nodes, active_lift_adj, open_doors, activated_doors,
                        blocked_tele_eidxs, avoid_tboxes)

            def _safe_bfs_and_scc(start_n, graph_w, fired_, avoid_tboxes, start_drops=()):
                c_n, c_e, x_a = graph_w
                touched_ = {}
                if start_n is None or start_n in c_n:
                    return set(), set(), {}, {}, touched_
                if start_drops and avoid_tboxes:
                    hit_s = [
                        eidx_ for eidx_, pmn, pmx in avoid_tboxes
                        if any(_drop_hits_pbox(ds_, pmn, pmx) for ds_ in start_drops)
                    ]
                    if hit_s:
                        for eidx_ in hit_s:
                            touched_.setdefault(eidx_, []).append(('drop', start_n, start_n))
                        return set(), set(), {}, {}, touched_
                ps_ = node_xyz[start_n]
                if avoid_tboxes:
                    hit_in = [
                        eidx_ for eidx_, pmn, pmx in avoid_tboxes
                        if pmn[0] < ps_[0] < pmx[0] and pmn[1] < ps_[1] < pmx[1] and pmn[2] < ps_[2] < pmx[2]
                    ]
                    if hit_in:
                        for eidx_ in hit_in:
                            touched_.setdefault(eidx_, []).append(('inside', start_n, start_n))
                        return set(), set(), {}, {}, touched_

                active_plat_sets = [
                    (set(ps_.get('src_nodes', ())), set(ps_.get('dst_nodes', ())),
                     float(ps_['z_low']), float(ps_['z_top']), ps_.get('clear_cols', ()))
                    for ps_ in G['plat_specs']
                    if (not ps_.get('blocked') and ps_.get('clear_cols')
                        and active_on(int(ps_.get('spawnflags', 0) or 0))
                        and (not ps_.get('triggered') or ps_.get('targetname') in fired_))
                ] if avoid_tboxes else ()

                def _edge_hits_box(pu, pv, pmn, pmx):
                    z_hi = max(pu[2], pv[2])
                    pu2, pm = (pu[0], pu[1], z_hi), (pv[0], pv[1], z_hi)
                    return ((pv[2] > pu[2] and _seg_aabb_intersects(pu, pu2, pmn, pmx))
                            or _seg_aabb_intersects(pu2, pm, pmn, pmx)
                            or (pv[2] < pu[2] and _seg_aabb_intersects(pm, pv, pmn, pmx)))

                seen_ = {start_n}
                fwd_adj = {}
                fwd_nontele = {}
                dq_ = deque([start_n])
                while dq_:
                    u_ = dq_.popleft()
                    pu = node_xyz[u_]
                    edges_u = [(v_, k_) for v_, _, k_ in _sp_edges_of(u_) if v_ not in c_n and (u_, v_) not in c_e]
                    ex_u = x_a.get(u_)
                    if ex_u:
                        edges_u.extend((v_, k_) for v_, _, k_ in ex_u if v_ not in c_n)
                    out_u = []
                    out_nt = []
                    for v_, k_e in edges_u:
                        if avoid_tboxes:
                            pv = node_xyz[v_]
                            hit_ts = []
                            if k_e == 'tele' and tele_drop_edges:
                                td_segs = tele_drop_edges.get((u_, v_))
                                if td_segs:
                                    for eidx_, pmn, pmx in avoid_tboxes:
                                        if any(_drop_hits_pbox(ds_, pmn, pmx) for ds_ in td_segs):
                                            hit_ts.append(eidx_)
                            for eidx_, pmn, pmx in avoid_tboxes:
                                if pmn[0] < pv[0] < pmx[0] and pmn[1] < pv[1] < pmx[1] and pmn[2] < pv[2] < pmx[2]:
                                    hit_ts.append(eidx_)
                            if not hit_ts and k_e != 'tele':
                                if k_e == 'plat':
                                    for eidx_, pmn, pmx in avoid_tboxes:
                                        clear_any = False
                                        for s_set, d_set, zl_, zt_, ccols in active_plat_sets:
                                            if u_ in s_set and v_ in d_set:
                                                for rx_, ry_ in ccols:
                                                    if (not _edge_hits_box(pu, (rx_, ry_, zl_), pmn, pmx)
                                                            and not _seg_aabb_intersects((rx_, ry_, zl_), (rx_, ry_, zt_), pmn, pmx)
                                                            and not _edge_hits_box((rx_, ry_, zt_), pv, pmn, pmx)):
                                                        clear_any = True
                                                        break
                                            if clear_any:
                                                break
                                        if not clear_any:
                                            hit_ts.append(eidx_)
                                else:
                                    for eidx_, pmn, pmx in avoid_tboxes:
                                        if _edge_hits_box(pu, pv, pmn, pmx):
                                            hit_ts.append(eidx_)
                            if hit_ts:
                                k_hit = 'tele' if k_e == 'tele' else 'edge'
                                for eidx_ in hit_ts:
                                    touched_.setdefault(eidx_, []).append((k_hit, u_, v_))
                                continue
                        out_u.append(v_)
                        if k_e != 'tele':
                            out_nt.append(v_)
                        if v_ not in seen_:
                            seen_.add(v_)
                            dq_.append(v_)
                    if out_u:
                        fwd_adj[u_] = out_u
                    if out_nt:
                        fwd_nontele[u_] = out_nt

                rev_adj = defaultdict(list)
                for u_, vlist_ in fwd_adj.items():
                    for v_ in vlist_:
                        rev_adj[v_].append(u_)
                scc_ = {start_n}
                dq_r = deque([start_n])
                while dq_r:
                    u_ = dq_r.popleft()
                    for p_ in rev_adj.get(u_, ()):
                        if p_ not in scc_:
                            scc_.add(p_)
                            dq_r.append(p_)
                return seen_, scc_, fwd_adj, fwd_nontele, touched_

            def _held(coll_, spent_, kk_):
                return (sum(1 for ki_ in coll_ if key_color.get(ki_) == kk_)
                        - sum(1 for g_ in spent_ if group_key_req.get(g_) == kk_))

            a_keys_ord = sorted(a_keys, key=lambda k_: (0 if (k_[4] or k_[5]) else 1))

            def _pick_choices(coll_, spent_, scc_, fired_, killed_):
                # {color: {(rel_tgt, rel_ktgt, is_destr, loc_id): eidx}} when holding no key of a multi-signature color
                out_ = {}
                if not scc_ or not multi_sig_cols:
                    return out_
                for kk_ in multi_sig_cols:
                    if _held(coll_, spent_, kk_) > 0:
                        continue
                    sig_ = {}
                    for eidx_, kkind_, _sf_, icells_, itgt_, iktgt_ in a_keys:
                        if kkind_ != kk_ or eidx_ in coll_ or not any(n_ in scc_ for n_ in icells_):
                            continue
                        dk_ = eidx_ in destr_keys and _still_destructive(*destr_keys[eidx_], fired_, killed_)
                        rtg_, rkt_ = _key_rel_sig(itgt_, iktgt_)
                        sig_.setdefault((rtg_, rkt_, dk_, eidx_ if kk_ in loc_cols else -1), eidx_)
                    if sig_:
                        out_[kk_] = sig_
                return out_

            def _close_state(pos_n, collected_, key_spent_, fired_, killed_, csources_, creusable_,
                             shoot_open_, fired_destr_trigs_, is_init=False):
                collected = set(collected_)
                fired = set(fired_)
                killed = set(killed_)
                csources = {k_: set(v_) for k_, v_ in csources_.items()}
                creusable = set(creusable_)
                shoot_open = set(shoot_open_)
                fired_destr_trigs = set(fired_destr_trigs_)
                start_drops = eff_drops if is_init else ()
                keys_ok = False

                for _it in range(64 + 16 * len(a_doors)):
                    (graph_w, closed_boxes, closed_raw, active_hurt_boxes, active_door_phases,
                     active_door_nodes, active_lift_adj, open_doors, activated_doors,
                     blocked_tele_eidxs, avoid_tboxes) = _build_world_graph(
                        fired, killed, key_spent_, shoot_open, fired_destr_trigs,
                    )
                    r_fwd, scc, fwd_adj, fwd_nontele, touched_destr = _safe_bfs_and_scc(
                        pos_n, graph_w, fired, avoid_tboxes, start_drops=start_drops,
                    )
                    scc_mask = _mask_of(scc)
                    progressed = False
                    amb_cols = _pick_choices(collected, key_spent_, scc, fired, killed)
                    for eidx, kkind, _sf, icells, tg, kt in a_keys_ord:
                        if eidx in destr_keys and _still_destructive(*destr_keys[eidx], fired, killed):
                            continue
                        if any(n_ in scc for n_ in icells):
                            if eidx not in collected:
                                if not keys_ok or _held(collected, key_spent_, kkind) > 0 or kkind in amb_cols:
                                    continue
                                collected.add(eidx)
                                progressed = True
                            if _apply_emit(f'item_{eidx}', tg, kt, False, fired, killed, csources, creusable, allow_destr=False):
                                progressed = True
                    for eidx, _sf, icells, tg, kt in a_witems:
                        if eidx in destr_witems and _still_destructive(*destr_witems[eidx], fired, killed):
                            continue
                        if any(n_ in scc for n_ in icells):
                            if _apply_emit(f'item_{eidx}', tg, kt, False, fired, killed, csources, creusable, allow_destr=False):
                                progressed = True
                    for eidx, box, tn, tg, kt, hlth, wait, _sf, stance in a_buttons:
                        if eidx in destr_buttons and _still_destructive(*destr_buttons[eidx], fired, killed):
                            continue
                        bcx, bcy, bcz = 0.5 * (box[0] + box[3]), 0.5 * (box[1] + box[4]), 0.5 * (box[2] + box[5])
                        hit_b = bool(tn and tn in fired)
                        if not hit_b and scc:
                            hit_b = bool(_bsp_button_touch_nodes(box, stance, scc_mask, closed_raw=closed_raw))
                        if not hit_b and hlth > 0 and scc:
                            hit_b = _bsp_los_from_reach(scc_mask, bcx, bcy, bcz, closed_raw=closed_raw)
                        if hit_b:
                            if _apply_emit(f'btn_{eidx}', tg, kt, wait >= 0, fired, killed, csources, creusable, allow_destr=False):
                                progressed = True
                    active_plat_rides = [
                        ps for ps in G['plat_specs']
                        if (not ps.get('blocked')
                            and active_on(int(ps.get('spawnflags', 0) or 0))
                            and (not ps.get('triggered') or ps.get('targetname') in fired))
                    ]
                    active_tele_drops_scc = [
                        ds_ for teidx_a, tn_t, tcells_t, edst_a, etdrops in a_teles
                        if (teidx_a not in blocked_tele_eidxs and etdrops
                            and (not tn_t or tn_t in fired)
                            and any(n_ in scc for n_ in tcells_t) and (edst_a in scc))
                        for ds_ in etdrops
                    ]
                    active_drops_scc = (list(start_drops) + active_tele_drops_scc) if (start_drops and r_fwd) else active_tele_drops_scc
                    for eidx, _cl, box, tn, tg, kt, notouch, hlth, reusable, _sf, tcells in a_btrigs:
                        if eidx in destr_btrigs and _still_destructive(*destr_btrigs[eidx][:2], fired, killed):
                            continue
                        hit_t = bool(tn and tn in fired)
                        if not hit_t and not notouch:
                            if any(n_ in scc for n_ in tcells):
                                hit_t = True
                            elif active_drops_scc and any(_drop_hits_box(ds_, box) for ds_ in active_drops_scc):
                                hit_t = True
                            elif scc:
                                rpairs_s = []
                                fhits_s = _bsp_trigger_fall_nodes(
                                    box, scc_mask, graph_w,
                                    closed_raw=closed_raw, plat_rides=active_plat_rides,
                                    hurt_boxes=active_hurt_boxes,
                                    allow_runoff_land=True, active_door_nodes=active_door_nodes,
                                    runoff_live_mask=scc_mask, runoff_pairs_out=rpairs_s,
                                )
                                if rpairs_s:
                                    hit_t = True
                                elif fhits_s:
                                    pmn_t = (box[0] - 16.0, box[1] - 16.0, box[2] - 56.0)
                                    pmx_t = (box[3] + 16.0, box[4] + 16.0, box[5])
                                    for u_ in scc:
                                        ux_, uy_, uz_ = node_xyz[u_]
                                        if pmn_t[0] <= ux_ <= pmx_t[0] and pmn_t[1] <= uy_ <= pmx_t[1] and (box[2] - 56.0 - sp_jump_h) <= uz_ < box[5]:
                                            hit_t = True
                                            break
                                        for v_ in fwd_nontele.get(u_, ()):
                                            if v_ not in scc:
                                                continue
                                            vx_, vy_, vz_ = node_xyz[v_]
                                            if ((vz_ <= uz_ and (_seg_aabb_intersects((ux_, uy_, uz_), (vx_, vy_, uz_), pmn_t, pmx_t)
                                                                 or _seg_aabb_intersects((vx_, vy_, uz_), (vx_, vy_, vz_), pmn_t, pmx_t)))
                                                    or (vz_ > uz_ and (_seg_aabb_intersects((ux_, uy_, uz_), (ux_, uy_, vz_), pmn_t, pmx_t)
                                                                       or _seg_aabb_intersects((ux_, uy_, vz_), (vx_, vy_, vz_), pmn_t, pmx_t)))):
                                                hit_t = True
                                                break
                                        if hit_t:
                                            break
                        if not hit_t and not notouch and hlth > 0 and scc:
                            hit_t = _bsp_los_from_reach(
                                scc_mask, 0.5 * (box[0] + box[3]), 0.5 * (box[1] + box[4]), 0.5 * (box[2] + box[5]),
                                closed_raw=closed_raw,
                            )
                        if hit_t:
                            if _apply_emit(f'trig_{eidx}', tg, kt, reusable, fired, killed, csources, creusable, allow_destr=False):
                                progressed = True
                    for dr_ in a_doors:
                        eidx, cl, box, key_req, tn, hlth, start_open, _ys, _sf, tg, kt, _lbl = dr_
                        d_destr = (eidx in destr_doors and _still_destructive(*destr_doors[eidx], fired, killed))
                        if d_destr:
                            continue
                        gid = door_gid_by_eidx[eidx]
                        if (eidx not in open_doors or (start_open and eidx not in activated_doors)) and group_key_req[gid] is None and cl == 'func_door' and hlth > 0 and eidx not in shoot_open and scc:
                            if _bsp_los_from_reach(scc_mask, 0.5 * (box[0] + box[3]), 0.5 * (box[1] + box[4]), 0.5 * (box[2] + box[5]), closed_raw=closed_raw):
                                shoot_open.add(eidx)
                                progressed = True
                        if (tg or kt) and eidx in open_doors:
                            near_d = _box_nodes(box, pad_xy=32.0, pad_z_lo=56.0, pad_z_hi=0.0)
                            if (near_d & scc) or (tn and tn in fired):
                                if _apply_emit(f'door_{eidx}', tg, kt, False, fired, killed, csources, creusable, allow_destr=False):
                                    progressed = True
                    for eidx, cl, mx, my, mz, tn, tg, kt, _sf, mn in a_wmons:
                        if eidx in destr_wmons and _still_destructive(*destr_wmons[eidx], fired, killed):
                            continue
                        if cl == 'monster_boss' and tn and tn not in fired:
                            continue
                        killable = bool(mn is not None and mn in scc)
                        if not killable and scc:
                            killable = _bsp_los_from_reach(scc_mask, mx, my, mz + 8.0, closed_raw=closed_raw)
                        if not killable and monster_teles and scc:
                            mspec_ = MONSTER_SPECS.get(cl)
                            m_hxy = float(mspec_[1]) if mspec_ else 16.0
                            m_eh = float(mspec_[3]) if mspec_ else 64.0
                            closet_walk = None
                            for tname_m, tsf_m, tbox_m, dst_m, (tox_m, toy_m, toz_m), tcells_m in monster_teles:
                                if not active_on(tsf_m) or (tname_m and tname_m not in fired):
                                    continue
                                can_enter = (tbox_m[0] - m_hxy <= mx <= tbox_m[3] + m_hxy
                                             and tbox_m[1] - m_hxy <= my <= tbox_m[4] + m_hxy
                                             and tbox_m[2] - m_eh <= (mz - 24.0) <= tbox_m[5])
                                if not can_enter and mn is not None and mn < N_static and tcells_m:
                                    if closet_walk is None:
                                        closet_walk = bfs1(mn, fwd)
                                    can_enter = any(n_ < N_static and closet_walk[n_] for n_ in tcells_m)
                                if not can_enter:
                                    continue
                                if ((dst_m is not None and dst_m in scc)
                                        or _bsp_los_from_reach(scc_mask, tox_m, toy_m, toz_m + 8.0, closed_raw=closed_raw)):
                                    killable = True
                                    break
                        if killable and _apply_emit(f'mon_{eidx}', tg, kt, False, fired, killed, csources, creusable, allow_destr=False):
                            progressed = True
                    if not progressed:
                        if keys_ok:
                            break
                        keys_ok = True
                        continue
                    keys_ok = False

                r_fwd_mask = _mask_of(r_fwd)
                exit_hit = False
                if r_fwd:
                    plat_rides_f = [
                        ps for ps in G['plat_specs']
                        if (not ps.get('blocked')
                            and active_on(int(ps.get('spawnflags', 0) or 0))
                            and (not ps.get('triggered') or ps.get('targetname') in fired))
                    ]
                    for _eidx, _box, _sf, ecells in a_exits:
                        if any(n_ in r_fwd for n_ in ecells):
                            exit_hit = True
                            break
                        if start_drops and any(_drop_hits_box(ds_, _box) for ds_ in start_drops):
                            exit_hit = True
                            break
                        for teidx_x, tn_t, tcells_t, _edst, etdrops in a_teles:
                            if (teidx_x not in blocked_tele_eidxs and etdrops
                                    and (not tn_t or tn_t in fired)
                                    and any(n_ in r_fwd for n_ in tcells_t)
                                    and any(_drop_hits_box(ds_, _box) for ds_ in etdrops)):
                                exit_hit = True
                                break
                        if exit_hit:
                            break
                        if _bsp_trigger_fall_nodes(_box, r_fwd_mask, graph_w, closed_raw=closed_raw, plat_rides=plat_rides_f, allow_open_pit=True, hurt_boxes=active_hurt_boxes):
                            exit_hit = True
                            break

                pos_rep = min(scc) if scc else pos_n
                c_key = tuple(
                    (c_[0], True if (c_[1] in creusable or len(csources.get(c_[1], ())) >= c_[4])
                     else frozenset(csources.get(c_[1], ())))
                    for c_ in a_counters if c_[1]
                )
                state_key = (
                    pos_rep,
                    frozenset(collected),
                    frozenset(key_spent_),
                    frozenset(fired),
                    frozenset(killed),
                    c_key,
                    frozenset(shoot_open),
                    frozenset(fired_destr_trigs),
                )
                return dict(
                    key=state_key, pos=pos_rep,
                    collected=frozenset(collected), key_spent=frozenset(key_spent_),
                    fired=frozenset(fired), killed=frozenset(killed),
                    csources={k_: frozenset(v_) for k_, v_ in csources.items()},
                    creusable=frozenset(creusable), shoot_open=frozenset(shoot_open),
                    fired_destr_trigs=frozenset(fired_destr_trigs),
                    graph=graph_w, closed_boxes=closed_boxes, closed_raw=closed_raw,
                    active_hurt_boxes=active_hurt_boxes,
                    active_door_phases=active_door_phases, active_door_nodes=active_door_nodes,
                    active_lift_adj=active_lift_adj, open_doors=open_doors, activated_doors=activated_doors,
                    blocked_tele_eidxs=blocked_tele_eidxs, avoid_tboxes=avoid_tboxes,
                    r_fwd=r_fwd, r_fwd_mask=r_fwd_mask, scc=scc, scc_mask=scc_mask,
                    fwd_adj=fwd_adj, fwd_nontele=fwd_nontele, touched_destr=touched_destr,
                    reached_exit=exit_hit,
                )

            def _cut_jump_landings_bsp(pre_r_fwd, pre_graph, rem_nodes, tbox_, new_graph, new_closed_raw):
                lost_ = {dn_ for dn_ in rem_nodes if dn_ not in pre_r_fwd}
                if not lost_:
                    return []
                c_n_, c_e_, x_a_ = pre_graph
                nc_n_, _, _ = new_graph
                land_ = set()
                for l_ in lost_:
                    for v_, _, k_e in _sp_edges_of(l_):
                        if (k_e not in ('tele', 'plat', 'door_lift', 'cut_jump')
                                and v_ not in c_n_ and (l_, v_) not in c_e_
                                and v_ not in rem_nodes and v_ not in pre_r_fwd
                                and v_ not in nc_n_):
                            land_.add(v_)
                    ex_l = x_a_.get(l_)
                    if ex_l:
                        for v_, _, k_e in ex_l:
                            if (k_e not in ('tele', 'plat', 'door_lift', 'cut_jump')
                                    and v_ not in c_n_ and v_ not in rem_nodes and v_ not in pre_r_fwd
                                    and v_ not in nc_n_):
                                land_.add(v_)
                if not land_:
                    return []
                b0t, b1t = tbox_
                _in_tb = lambda p_: (
                    b0t[0] - 16.0 < p_[0] < b1t[0] + 16.0
                    and b0t[1] - 16.0 < p_[1] < b1t[1] + 16.0
                    and b0t[2] - 56.0 < p_[2] < b1t[2]
                )
                _jclr = lambda a_, b_: (
                    not (new_closed_raw and any(_seg_aabb_intersects(a_, b_, b0, b1) for b0, b1 in new_closed_raw))
                    and _los_multi_exact(roots0, B.nplane, B.nchild, B.lcont, B.pn, B.pd,
                                         a_[0], a_[1], a_[2], b_[0], b_[1], b_[2])
                )
                land_pts = [(vn_, node_xyz[vn_]) for vn_ in land_]
                lx0 = min(p_[0] for _, p_ in land_pts)
                lx1 = max(p_[0] for _, p_ in land_pts)
                ly0 = min(p_[1] for _, p_ in land_pts)
                ly1 = max(p_[1] for _, p_ in land_pts)
                lz0 = min(p_[2] for _, p_ in land_pts)
                free_ = []
                for n_ in pre_r_fwd:
                    q_ = node_xyz[n_]
                    if n_ in rem_nodes and _in_tb(q_):
                        continue
                    if q_[2] < lz0 - sp_jump_h:
                        continue
                    max_r = sp_cut_jump_r + max(0.0, q_[2] - lz0)
                    if lx0 - max_r <= q_[0] <= lx1 + max_r and ly0 - max_r <= q_[1] <= ly1 + max_r:
                        free_.append((n_, q_))
                out_l = []
                for vn_, p_ in land_pts:
                    p32 = (p_[0], p_[1], p_[2] + 32.0)
                    cands_ = []
                    for un_, q_ in free_:
                        if q_[2] >= p_[2] - sp_jump_h:
                            dh = math.hypot(q_[0] - p_[0], q_[1] - p_[1])
                            if dh <= sp_cut_jump_r + max(0.0, q_[2] - p_[2]):
                                cands_.append((dh, un_, q_))
                    cands_.sort()
                    for _dh, _un, q_ in cands_:
                        q32 = (q_[0], q_[1], q_[2] + 32.0)
                        if _jclr(q32, p32) or (
                            q_[2] > p_[2]
                            and _jclr(q32, (p_[0], p_[1], q_[2] + 32.0))
                            and _jclr((p_[0], p_[1], q_[2] + 32.0), p32)
                        ):
                            out_l.append(vn_)
                            break
                return out_l

            s0 = _close_state(sim_start, (), (), (), (), {}, (), (), (), is_init=True)
            states = {s0['key']: s0}
            edges = defaultdict(list)
            rev_edges = defaultdict(set)
            truncated = set()
            removed_bridge_eids = set()
            dq_s = deque([s0['key']])

            def _emit_post_states(st_cur, edge_kind, edge_meta, cand_nodes, new_collected, new_key_spent,
                                  new_fired, new_killed, new_csources, new_creusable, new_shoot_open,
                                  new_fired_destr, extra_landings=(), board_seeds=None, action_delays=None):
                (new_graph, new_closed_boxes, _cr, _hb, new_phases, new_adn, _ala, _od, _ad, _bt, _av) = _build_world_graph(
                    new_fired, new_killed, new_key_spent, new_shoot_open, new_fired_destr,
                )
                nc_n = new_graph[0]
                newly_gone_phases = st_cur['active_door_phases'] - new_phases
                for e_g, _ph_g in newly_gone_phases:
                    if e_g in removable_doors:
                        removed_bridge_eids.add(e_g)

                lift_landings = []
                timing_cross = set()
                if newly_gone_phases:
                    b_seeds = [s_ for s_ in (cand_nodes if board_seeds is None else board_seeds) if s_ is not None]
                    f_d, k_d = action_delays if action_delays is not None else ({}, {})
                    rem_map = {}
                    for e_g, ph_g in newly_gone_phases:
                        dr_g = door_by_eidx.get(e_g)
                        tn_g = dr_g[4] if dr_g else ''
                        gtn_g = group_tnames[door_gid_by_eidx[e_g]] if e_g in door_gid_by_eidx else ()
                        kd_g = k_d.get(tn_g) if (tn_g and k_d) else None
                        fd_g = (
                            min((f_d[tn_] for tn_ in gtn_g if tn_ in f_d), default=None)
                            if (e_g in door_stay_open and f_d) else None
                        )
                        if edge_kind == 'key_door' and e_g in door_stay_open and door_gid_by_eidx.get(e_g) == edge_meta[1]:
                            fd_g = 0.0 if fd_g is None else min(fd_g, 0.0)
                        if kd_g is not None and (fd_g is None or kd_g <= fd_g):
                            mode_g, del_g = 'kill', kd_g
                        elif fd_g is not None and ph_g == 'init':
                            mode_g, del_g = 'retract', fd_g
                        elif ph_g == 'init' and e_g in door_stay_open and not (tn_g and tn_g in new_killed):
                            mode_g, del_g = 'retract', 0.0
                        else:
                            mode_g, del_g = 'kill', 0.0
                        if ph_g != 'init' and mode_g != 'kill':
                            continue
                        p_dns = door_phase_nodes.get((e_g, ph_g), set()) & st_cur['active_door_nodes']
                        if not p_dns:
                            continue
                        if e_g in rem_map:
                            prev_m, prev_dns, prev_d = rem_map[e_g]
                            rem_map[e_g] = (prev_m, prev_dns | p_dns, min(prev_d, del_g))
                        else:
                            rem_map[e_g] = (mode_g, set(p_dns), del_g)
                    if rem_map and b_seeds:
                        boardable_e, timing_cross, _ce = _bsp_eval_door_timing(
                            rem_map, [(s_, 0.0) for s_ in b_seeds], (), st_cur['r_fwd'],
                            st_cur['graph'], closed_raw=st_cur['closed_raw'], new_graph=new_graph,
                        )
                        for e_b in boardable_e:
                            for _lu, lv_ in door_lift_edges.get(e_b, ()):
                                lift_landings.append(lv_)

                resolved = []
                for cn_ in cand_nodes:
                    if cn_ is None:
                        continue
                    if cn_ not in nc_n:
                        resolved.append(cn_)
                    else:
                        dl_ = _drop_from_vanished_door(cn_, nc_n, new_closed_boxes, new_adn)
                        if dl_ is not None:
                            resolved.append(dl_)
                for el_ in extra_landings:
                    if el_ is not None and el_ not in nc_n:
                        resolved.append(el_)
                for cl_ in timing_cross:
                    if cl_ is not None and cl_ not in nc_n:
                        resolved.append(cl_)
                for ll_ in lift_landings:
                    if ll_ is not None and ll_ not in nc_n:
                        resolved.append(ll_)

                covered = set()
                for rn_ in resolved:
                    if rn_ in covered:
                        continue
                    if len(states) >= max_states:
                        truncated.add(st_cur['key'])
                        return
                    ns_ = _close_state(
                        rn_, new_collected, new_key_spent, new_fired, new_killed,
                        new_csources, new_creusable, new_shoot_open, new_fired_destr,
                    )
                    covered.add(rn_)
                    covered.update(ns_['scc'])
                    nk_ = ns_['key']
                    if nk_ not in states:
                        states[nk_] = ns_
                        dq_s.append(nk_)
                    edges[st_cur['key']].append((edge_kind, edge_meta, nk_))
                    rev_edges[nk_].add(st_cur['key'])

            while dq_s:
                if len(states) >= max_states:
                    truncated.update(dq_s)
                    dq_s.clear()
                    break
                cur_k = dq_s.popleft()
                st = states[cur_k]

                r_fwd = st['r_fwd']
                r_fwd_mask = st['r_fwd_mask']
                scc = st['scc']
                scc_mask = st['scc_mask']

                # 1) Key-consuming door openings within SCC (CDEFG-119; downstream doors are reached via move_oneway)
                if scc:
                    for gid, gkey in group_key_req.items():
                        if gkey is None or gid in st['key_spent']:
                            continue
                        members = door_groups[gid]
                        if any(m_[0] in st['open_doors'] for m_ in members):
                            continue
                        if _held(st['collected'], st['key_spent'], gkey) <= 0:
                            continue
                        t_hit = group_touch_nodes[gid] & scc
                        if not t_hit:
                            continue
                        nf = set(st['fired'])
                        nk = set(st['killed'])
                        ncs = {k_: set(v_) for k_, v_ in st['csources'].items()}
                        ncr = set(st['creusable'])
                        nks = set(st['key_spent']) | {gid}
                        kd_fd, kd_kd = {}, {}
                        for m_ in members:
                            if m_[9] or m_[10]:
                                _apply_emit(f'door_{m_[0]}', m_[9], m_[10], False, nf, nk, ncs, ncr, allow_destr=True)
                                fm_, km_ = _trans_effects_timed(door_delay.get(m_[0], 0.0), m_[9], m_[10])
                                for k__, v__ in fm_.items():
                                    if v__ < kd_fd.get(k__, 1e18):
                                        kd_fd[k__] = v__
                                for k__, v__ in km_.items():
                                    if v__ < kd_kd.get(k__, 1e18):
                                        kd_kd[k__] = v__
                        opens_rem_bridge = any(
                            (m_[0] in removable_doors and m_[0] in door_stay_open)
                            for m_ in members
                        ) or bool((nf - set(st['fired'])) & removable_retract_tnames) or bool((nk - set(st['killed'])) & removable_kill_tnames)
                        cands = sorted(t_hit) if opens_rem_bridge else [st['pos']]
                        _emit_post_states(
                            st, 'key_door', (gkey, gid), cands,
                            st['collected'], nks, nf, nk, ncs, ncr, st['shoot_open'], st['fired_destr_trigs'],
                            board_seeds=t_hit, action_delays=(kd_fd, kd_kd),
                        )

                if st['reached_exit']:
                    continue

                # 1b) Which same-color key to pick up (one held key per color blocks other pickups)
                for kk_p, sig_p in _pick_choices(st['collected'], st['key_spent'], scc, st['fired'], st['killed']).items():
                    for (_rtg, _rkt, pdk_, _ploc), peidx in sig_p.items():
                        if pdk_:
                            continue  # destructive keys handled in 2c
                        ptg_, pkt_ = key_by_eidx[peidx][4], key_by_eidx[peidx][5]
                        nf = set(st['fired'])
                        nk = set(st['killed'])
                        ncs = {k_: set(v_) for k_, v_ in st['csources'].items()}
                        ncr = set(st['creusable'])
                        _apply_emit(f'item_{peidx}', ptg_, pkt_, False, nf, nk, ncs, ncr, allow_destr=False)
                        _emit_post_states(
                            st, 'key_pick', (kk_p, peidx), [st['pos']],
                            st['collected'] | {peidx}, st['key_spent'], nf, nk, ncs, ncr, st['shoot_open'], st['fired_destr_trigs'],
                        )

                # 2) Destructive bridge-removing events (CDEFG-121)
                for eidx_, (rf_, rk_, tbox_) in destr_btrigs.items():
                    if eidx_ in st['fired_destr_trigs'] or not _still_destructive(rf_, rk_, st['fired'], st['killed']):
                        continue
                    t_ent = btrig_by_eidx[eidx_]
                    _ei, _cl, box_, tn_, tg_, kt_, notouch_, hlth_, reus_, _sf, _tc = t_ent
                    touches = st['touched_destr'].get(eidx_, ())
                    cands = []
                    hit_by_touch = False
                    board_s = None
                    if tn_ and tn_ in st['fired']:
                        cands.append(st['pos'])
                        board_s = [st['pos']]
                    if touches:
                        hit_by_touch = True
                        board_s = [v_t for _k, _u, v_t in touches]
                    if not hit_by_touch and not notouch_ and r_fwd:
                        if hlth_ <= 0:
                            plat_rides_s = [
                                ps for ps in G['plat_specs']
                                if (not ps.get('blocked')
                                    and active_on(int(ps.get('spawnflags', 0) or 0))
                                    and (not ps.get('triggered') or ps.get('targetname') in st['fired']))
                            ]
                            rpairs_d = []
                            f_hits = _bsp_trigger_fall_nodes(
                                box_, r_fwd_mask, st['graph'], closed_raw=st['closed_raw'],
                                plat_rides=plat_rides_s, hurt_boxes=st['active_hurt_boxes'],
                                allow_runoff_land=True, active_door_nodes=st['active_door_nodes'],
                                runoff_pairs_out=rpairs_d,
                            )
                            if f_hits:
                                hit_by_touch = True
                                runoff_u_d = {u_ for u_, _v in rpairs_d}
                                direct_d = set(f_hits) - runoff_u_d
                                # Run-off activations leave the player on the landing floor, not the ledge.
                                land_d = sorted(direct_d) + sorted({v_ for _u, v_ in rpairs_d})
                                cands.extend(land_d)
                                board_s = land_d
                        elif hlth_ > 0:
                            tx_, ty_, tz_ = 0.5 * (box_[0] + box_[3]), 0.5 * (box_[1] + box_[4]), 0.5 * (box_[2] + box_[5])
                            cands.extend(_bsp_los_nodes(r_fwd, tx_, ty_, tz_, closed_raw=st['closed_raw']))
                    if not touches and not cands:
                        continue
                    nf = set(st['fired'])
                    nk = set(st['killed'])
                    ncs = {k_: set(v_) for k_, v_ in st['csources'].items()}
                    ncr = set(st['creusable'])
                    nfd = set(st['fired_destr_trigs']) | {eidx_}
                    _apply_emit(f'trig_{eidx_}', tg_, kt_, reus_, nf, nk, ncs, ncr, allow_destr=True)
                    (new_graph, _ncb, new_closed_raw, _hb, new_phases, _adn, _ala, _od, _ad, _bt, _av) = _build_world_graph(
                        nf, nk, st['key_spent'], st['shoot_open'], nfd,
                    )
                    nc_n = new_graph[0]
                    newly_gone = st['active_door_phases'] - new_phases
                    extra_l = []
                    if newly_gone and hit_by_touch:
                        rem_nodes = set()
                        for op_ in newly_gone:
                            rem_nodes.update(door_phase_nodes.get(op_, ()))
                        if rem_nodes:
                            extra_l.extend(_cut_jump_landings_bsp(
                                r_fwd, st['graph'], rem_nodes, tbox_, new_graph, new_closed_raw,
                            ))
                    if touches:
                        cands = list(cands) + [v_t for _k, _u, v_t in touches]
                        if not any(v_t not in nc_n for _k, _u, v_t in touches):
                            for kind_t, u_t, _vt in touches:
                                if kind_t == 'edge' and u_t not in nc_n:
                                    cands.append(u_t)
                    _emit_post_states(
                        st, 'destr_trig', eidx_, cands,
                        st['collected'], st['key_spent'], nf, nk, ncs, ncr, st['shoot_open'], nfd,
                        extra_landings=extra_l, board_seeds=board_s,
                        action_delays=_trans_effects_timed(btrig_delay.get(eidx_, 0.0), tg_, kt_),
                    )

                if r_fwd:
                    for eidx, box, tn, tg, kt, hlth, wait, _sf, stance in a_buttons:
                        if eidx not in destr_buttons or not _still_destructive(*destr_buttons[eidx], st['fired'], st['killed']):
                            continue
                        bcx, bcy, bcz = 0.5 * (box[0] + box[3]), 0.5 * (box[1] + box[4]), 0.5 * (box[2] + box[5])
                        cands = []
                        if tn and tn in st['fired']:
                            cands.append(st['pos'])
                        else:
                            t_b = _bsp_button_touch_nodes(box, stance, r_fwd_mask, closed_raw=st['closed_raw'])
                            if t_b:
                                cands.extend(sorted(set(t_b)))
                            if hlth > 0:
                                cands.extend(_bsp_los_nodes(r_fwd, bcx, bcy, bcz, closed_raw=st['closed_raw']))
                        if not cands:
                            continue
                        nf = set(st['fired'])
                        nk = set(st['killed'])
                        ncs = {k_: set(v_) for k_, v_ in st['csources'].items()}
                        ncr = set(st['creusable'])
                        if not _apply_emit(f'btn_{eidx}', tg, kt, wait >= 0, nf, nk, ncs, ncr, allow_destr=True):
                            continue
                        _emit_post_states(
                            st, 'destr_btn', eidx, cands,
                            st['collected'], st['key_spent'], nf, nk, ncs, ncr, st['shoot_open'], st['fired_destr_trigs'],
                            action_delays=_trans_effects_timed(button_delay.get(eidx, 0.0), tg, kt),
                        )

                    for eidx, kkind, _sf, icells, tg, kt in a_keys:
                        if eidx in st['collected'] or eidx not in destr_keys or not _still_destructive(*destr_keys[eidx], st['fired'], st['killed']):
                            continue
                        if _held(st['collected'], st['key_spent'], kkind) > 0:
                            continue
                        hit_k = [n_ for n_ in icells if n_ in r_fwd]
                        if not hit_k:
                            continue
                        nf = set(st['fired'])
                        nk = set(st['killed'])
                        ncs = {k_: set(v_) for k_, v_ in st['csources'].items()}
                        ncr = set(st['creusable'])
                        nc = set(st['collected']) | {eidx}
                        _apply_emit(f'item_{eidx}', tg, kt, False, nf, nk, ncs, ncr, allow_destr=True)
                        _emit_post_states(
                            st, 'destr_key', eidx, sorted(set(hit_k)),
                            nc, st['key_spent'], nf, nk, ncs, ncr, st['shoot_open'], st['fired_destr_trigs'],
                            action_delays=_trans_effects_timed(0.0, tg, kt),
                        )
                    for eidx, _sf, icells, tg, kt in a_witems:
                        if eidx not in destr_witems or not _still_destructive(*destr_witems[eidx], st['fired'], st['killed']):
                            continue
                        hit_w = [n_ for n_ in icells if n_ in r_fwd]
                        if not hit_w:
                            continue
                        nf = set(st['fired'])
                        nk = set(st['killed'])
                        ncs = {k_: set(v_) for k_, v_ in st['csources'].items()}
                        ncr = set(st['creusable'])
                        if not _apply_emit(f'item_{eidx}', tg, kt, False, nf, nk, ncs, ncr, allow_destr=True):
                            continue
                        _emit_post_states(
                            st, 'destr_item', eidx, sorted(set(hit_w)),
                            st['collected'], st['key_spent'], nf, nk, ncs, ncr, st['shoot_open'], st['fired_destr_trigs'],
                            action_delays=_trans_effects_timed(0.0, tg, kt),
                        )

                    for dr_ in a_doors:
                        eidx, cl, box, key_req, tn, hlth, start_open, yes_shoot, _sf, tg, kt, _lbl = dr_
                        if eidx not in destr_doors or not _still_destructive(*destr_doors[eidx], st['fired'], st['killed']):
                            continue
                        gid = door_gid_by_eidx[eidx]
                        if group_key_req[gid] is not None:
                            continue
                        gtn = group_tnames[gid]
                        remote_open = bool(gtn & st['fired'])
                        can_open = (not gtn) or remote_open or yes_shoot
                        cands = []
                        if remote_open:
                            cands.append(st['pos'])
                        near_d = _box_nodes(box, pad_xy=32.0, pad_z_lo=56.0, pad_z_hi=0.0) & r_fwd
                        if can_open and near_d:
                            cands.extend(sorted(near_d))
                        if hlth > 0 or (cl == 'func_door_secret' and yes_shoot):
                            dcx, dcy, dcz = 0.5 * (box[0] + box[3]), 0.5 * (box[1] + box[4]), 0.5 * (box[2] + box[5])
                            cands.extend(_bsp_los_nodes(r_fwd, dcx, dcy, dcz, closed_raw=st['closed_raw']))
                        if not cands:
                            continue
                        nf = set(st['fired'])
                        nk = set(st['killed'])
                        ncs = {k_: set(v_) for k_, v_ in st['csources'].items()}
                        ncr = set(st['creusable'])
                        nso = set(st['shoot_open']) | {eidx}
                        if not _apply_emit(f'door_{eidx}', tg, kt, False, nf, nk, ncs, ncr, allow_destr=True):
                            continue
                        _emit_post_states(
                            st, 'destr_door', eidx, cands,
                            st['collected'], st['key_spent'], nf, nk, ncs, ncr, nso, st['fired_destr_trigs'],
                            action_delays=_trans_effects_timed(door_delay.get(eidx, 0.0), tg, kt),
                        )

                    for eidx, cl, mx, my, mz, tn, tg, kt, _sf, mn in a_wmons:
                        if eidx not in destr_wmons or not _still_destructive(*destr_wmons[eidx], st['fired'], st['killed']):
                            continue
                        if cl == 'monster_boss' and tn and tn not in st['fired']:
                            continue
                        cands = []
                        if mn is not None and mn in r_fwd:
                            cands.append(mn)
                        cands.extend(_bsp_los_nodes(r_fwd, mx, my, mz + 8.0, closed_raw=st['closed_raw']))
                        if monster_teles:
                            mspec_ = MONSTER_SPECS.get(cl)
                            m_hxy = float(mspec_[1]) if mspec_ else 16.0
                            m_eh = float(mspec_[3]) if mspec_ else 64.0
                            closet_walk = None
                            for tname_m, tsf_m, tbox_m, dst_m, (tox_m, toy_m, toz_m), tcells_m in monster_teles:
                                if not active_on(tsf_m) or (tname_m and tname_m not in st['fired']):
                                    continue
                                can_enter = (tbox_m[0] - m_hxy <= mx <= tbox_m[3] + m_hxy
                                             and tbox_m[1] - m_hxy <= my <= tbox_m[4] + m_hxy
                                             and tbox_m[2] - m_eh <= (mz - 24.0) <= tbox_m[5])
                                if not can_enter and mn is not None and mn < N_static and tcells_m:
                                    if closet_walk is None:
                                        closet_walk = bfs1(mn, fwd)
                                    can_enter = any(n_ < N_static and closet_walk[n_] for n_ in tcells_m)
                                if not can_enter:
                                    continue
                                if dst_m is not None and dst_m in r_fwd:
                                    cands.append(dst_m)
                                cands.extend(_bsp_los_nodes(r_fwd, tox_m, toy_m, toz_m + 8.0, closed_raw=st['closed_raw']))
                        if not cands:
                            continue
                        nf = set(st['fired'])
                        nk = set(st['killed'])
                        ncs = {k_: set(v_) for k_, v_ in st['csources'].items()}
                        ncr = set(st['creusable'])
                        if not _apply_emit(f'mon_{eidx}', tg, kt, False, nf, nk, ncs, ncr, allow_destr=True):
                            continue
                        _emit_post_states(
                            st, 'destr_mon', eidx, cands,
                            st['collected'], st['key_spent'], nf, nk, ncs, ncr, st['shoot_open'], st['fired_destr_trigs'],
                            action_delays=_trans_effects_timed(0.0, tg, kt),
                        )

                # 3) One-way movement into downstream SCCs with objectives
                downstream = r_fwd - scc
                if downstream:
                    down_mask = _mask_of(downstream)
                    interesting = set()
                    for eidx, _kk, _sf, icells, _tg, _kt in a_keys:
                        if eidx not in st['collected']:
                            interesting.update(n_ for n_ in icells if n_ in downstream)
                    for eidx, _sf, icells, tg, kt in a_witems:
                        if (tg and tg in rel_fire_tnames and tg not in st['fired']) or (kt and kt in rel_kill_tnames and kt not in st['killed']) or (tg in counter_tnames):
                            interesting.update(n_ for n_ in icells if n_ in downstream)
                    for eidx, box, _tn, tg, kt, hlth, _w, _sf, stance in a_buttons:
                        if (tg and tg in rel_fire_tnames and tg not in st['fired']) or (kt and kt in rel_kill_tnames and kt not in st['killed']) or (tg in counter_tnames):
                            interesting.update(_bsp_button_touch_nodes(box, stance, down_mask, closed_raw=st['closed_raw']))
                            if hlth > 0:
                                interesting.update(_bsp_los_nodes(downstream, 0.5 * (box[0] + box[3]), 0.5 * (box[1] + box[4]), 0.5 * (box[2] + box[5]), closed_raw=st['closed_raw']))
                    for eidx, _cl, box, _tn, tg, kt, notouch, hlth, _reus, _sf, tcells in a_btrigs:
                        if notouch:
                            continue
                        if (tg and tg in rel_fire_tnames and tg not in st['fired']) or (kt and kt in rel_kill_tnames and kt not in st['killed']) or (tg in counter_tnames):
                            interesting.update(n_ for n_ in tcells if n_ in downstream)
                            if hlth > 0:
                                interesting.update(_bsp_los_nodes(downstream, 0.5 * (box[0] + box[3]), 0.5 * (box[1] + box[4]), 0.5 * (box[2] + box[5]), closed_raw=st['closed_raw']))
                            else:
                                interesting.update(_bsp_trigger_fall_nodes(
                                    box, down_mask, st['graph'], closed_raw=st['closed_raw'],
                                    hurt_boxes=st['active_hurt_boxes'],
                                    allow_runoff_land=True, active_door_nodes=st['active_door_nodes'],
                                ))
                    for dr_ in a_doors:
                        eidx, _cl, box, _kr, _tn, hlth, _so, _ys, _sf, tg, kt, _lbl = dr_
                        gid = door_gid_by_eidx[eidx]
                        if group_key_req[gid] is not None and gid not in st['key_spent']:
                            interesting.update(group_touch_nodes[gid] & downstream)
                        elif eidx not in st['open_doors'] and hlth > 0:
                            interesting.update(_bsp_los_nodes(downstream, 0.5 * (box[0] + box[3]), 0.5 * (box[1] + box[4]), 0.5 * (box[2] + box[5]), closed_raw=st['closed_raw']))
                        if (tg and tg in rel_fire_tnames and tg not in st['fired']) or (kt and kt in rel_kill_tnames and kt not in st['killed']) or (tg in counter_tnames):
                            interesting.update(_box_nodes(box, pad_xy=32.0, pad_z_lo=56.0, pad_z_hi=0.0) & downstream)
                    for eidx, cl, mx, my, mz, tn, tg, kt, _sf, mn in a_wmons:
                        if cl == 'monster_boss' and tn and tn not in st['fired']:
                            continue
                        if (tg and tg in rel_fire_tnames and tg not in st['fired']) or (kt and kt in rel_kill_tnames and kt not in st['killed']) or (tg in counter_tnames):
                            if mn is not None and mn in downstream:
                                interesting.add(mn)
                            interesting.update(_bsp_los_nodes(downstream, mx, my, mz + 8.0, closed_raw=st['closed_raw']))
                    for _eidx, touches in st['touched_destr'].items():
                        for _kt, u_t, _vt in touches:
                            if u_t in downstream:
                                interesting.add(u_t)
                    if interesting:
                        _emit_post_states(
                            st, 'move_oneway', None, sorted(interesting),
                            st['collected'], st['key_spent'], st['fired'], st['killed'],
                            st['csources'], st['creusable'], st['shoot_open'], st['fired_destr_trigs'],
                        )
                    for eidx, _cl, box, _tn, tg, kt, notouch, hlth, reus, _sf, _tc in a_btrigs:
                        if notouch or hlth > 0:
                            continue
                        if eidx in destr_btrigs and _still_destructive(*destr_btrigs[eidx][:2], st['fired'], st['killed']):
                            continue
                        if not ((tg and tg in rel_fire_tnames and tg not in st['fired'])
                                or (kt and kt in rel_kill_tnames and kt not in st['killed'])
                                or (tg in counter_tnames)):
                            continue
                        pmn_t = (box[0] - 16.0, box[1] - 16.0, box[2] - 56.0)
                        pmx_t = (box[3] + 16.0, box[4] + 16.0, box[5])
                        land_vs = []
                        for u_, vlist_ in st['fwd_nontele'].items():
                            ux_, uy_, uz_ = node_xyz[u_]
                            for v_ in vlist_:
                                if v_ not in downstream:
                                    continue
                                vx_, vy_, vz_ = node_xyz[v_]
                                if ((vz_ <= uz_ and (_seg_aabb_intersects((ux_, uy_, uz_), (vx_, vy_, uz_), pmn_t, pmx_t)
                                                     or _seg_aabb_intersects((vx_, vy_, uz_), (vx_, vy_, vz_), pmn_t, pmx_t)))
                                        or (vz_ > uz_ and (_seg_aabb_intersects((ux_, uy_, uz_), (ux_, uy_, vz_), pmn_t, pmx_t)
                                                           or _seg_aabb_intersects((ux_, uy_, vz_), (vx_, vy_, vz_), pmn_t, pmx_t)))):
                                    land_vs.append(v_)
                        for teidx_x, tn_t, tcells_t, edst_x, etdrops in a_teles:
                            if (teidx_x not in st['blocked_tele_eidxs'] and etdrops
                                    and edst_x in downstream and any(n_ in r_fwd for n_ in tcells_t)
                                    and (not tn_t or tn_t in st['fired'])
                                    and any(_drop_hits_box(ds_, box) for ds_ in etdrops)):
                                land_vs.append(edst_x)
                        rpairs_m = []
                        _bsp_trigger_fall_nodes(
                            box, r_fwd_mask, st['graph'], closed_raw=st['closed_raw'],
                            hurt_boxes=st['active_hurt_boxes'],
                            allow_runoff_land=True, active_door_nodes=st['active_door_nodes'],
                            runoff_pairs_out=rpairs_m,
                        )
                        for _u_m, v_m in rpairs_m:
                            if v_m not in scc:
                                land_vs.append(v_m)
                        if land_vs:
                            nf = set(st['fired'])
                            nk = set(st['killed'])
                            ncs = {k_: set(v_) for k_, v_ in st['csources'].items()}
                            ncr = set(st['creusable'])
                            _apply_emit(f'trig_{eidx}', tg, kt, reus, nf, nk, ncs, ncr, allow_destr=False)
                            _emit_post_states(
                                st, 'move_fall_trig', eidx, land_vs,
                                st['collected'], st['key_spent'], nf, nk, ncs, ncr, st['shoot_open'], st['fired_destr_trigs'],
                            )

            def_win = {k_ for k_, st_ in states.items() if st_['reached_exit']}
            dq_w = deque(def_win)
            while dq_w:
                u_k = dq_w.popleft()
                for p_k in rev_edges.get(u_k, ()):
                    if p_k not in def_win:
                        def_win.add(p_k)
                        dq_w.append(p_k)

            may_win = set(def_win) | set(truncated) | {k_ for k_ in dq_s}
            dq_m = deque(may_win)
            while dq_m:
                u_k = dq_m.popleft()
                for p_k in rev_edges.get(u_k, ()):
                    if p_k not in may_win:
                        may_win.add(p_k)
                        dq_m.append(p_k)

            s0_k = s0['key']
            exit_unreachable = (s0_k not in may_win)
            wrong_order_doors = []
            seen_wo = set()
            wrong_pick_keys = []
            seen_wp = set()
            has_unresolved_key_branch = False
            avoidable_bridge_removals = []
            seen_abr = set()
            if s0_k in def_win:
                for src_k, elist in edges.items():
                    if src_k not in def_win:
                        continue
                    destr_by_act = {}
                    for ekind, emeta, dst_k in elist:
                        if ekind == 'key_door':
                            if dst_k not in may_win:
                                gkey, gid = emeta
                                if len(sim['key_door_groups'][gkey]) >= 2 and (gkey, gid) not in seen_wo:
                                    seen_wo.add((gkey, gid))
                                    dlab = door_groups[gid][0][11]
                                    wrong_order_doors.append((gkey, gid, dlab))
                            elif dst_k not in def_win:
                                has_unresolved_key_branch = True
                        elif ekind == 'key_pick':
                            if dst_k not in may_win:
                                if emeta not in seen_wp:
                                    seen_wp.add(emeta)
                                    kcls_p = 'item_key1' if emeta[0] == 'silver' else 'item_key2'
                                    wrong_pick_keys.append((emeta[0], f'{kcls_p} #{emeta[1]}'))
                            elif dst_k not in def_win:
                                has_unresolved_key_branch = True
                        elif ekind.startswith('destr_'):
                            destr_by_act.setdefault((ekind, emeta), []).append(dst_k)
                    src_phases = states[src_k]['active_door_phases']
                    for (ekind, emeta), dsts_d in destr_by_act.items():
                        if (ekind, emeta) in seen_abr or not all(d_ not in may_win for d_ in dsts_d):
                            continue
                        gone_e = set()
                        for d_ in dsts_d:
                            for e_g, _ph_g in (src_phases - states[d_]['active_door_phases']):
                                if e_g in removable_doors and e_g in door_by_eidx:
                                    gone_e.add(e_g)
                        if not gone_e:
                            continue
                        seen_abr.add((ekind, emeta))
                        if ekind == 'destr_trig' and emeta in btrig_by_eidx:
                            s_lab = f'{btrig_by_eidx[emeta][1]} #{emeta}'
                        elif ekind == 'destr_btn':
                            s_lab = f'func_button #{emeta}'
                        elif ekind == 'destr_key' and emeta in key_by_eidx:
                            s_lab = f'{key_by_eidx[emeta][1]} key #{emeta}'
                        elif ekind == 'destr_item':
                            s_lab = f'item #{emeta}'
                        elif ekind == 'destr_door' and emeta in door_by_eidx:
                            s_lab = door_by_eidx[emeta][11]
                        elif ekind == 'destr_mon' and emeta in wmon_by_eidx:
                            s_lab = f'{wmon_by_eidx[emeta][1]} #{emeta}'
                        else:
                            s_lab = f'{ekind} #{emeta}'
                        blabs_d = [door_by_eidx[e_][11] for e_ in sorted(gone_e)]
                        avoidable_bridge_removals.append((s_lab, blabs_d))

            rem_ids = tuple(e_ for e_ in sorted(removed_bridge_eids) if e_ in door_by_eidx)
            bridge_labels = [door_by_eidx[e_][11] for e_ in rem_ids]
            return dict(
                exit_unreachable=exit_unreachable,
                wrong_order_doors=wrong_order_doors,
                wrong_pick_keys=wrong_pick_keys,
                avoidable_bridge_removals=avoidable_bridge_removals,
                has_removable_bridges=bool(rem_ids),
                removed_bridge_ids=rem_ids,
                bridge_labels=bridge_labels,
                capped=((s0_k not in def_win and s0_k in may_win) or has_unresolved_key_branch),
                searched_keys=has_multi_key,
                truncated=bool(truncated),
            )

        skills_to_test = SP_SKILL_BITS if _bsp_has_skill_flags() else (('all', 0),)
        skill_issue_map = {}
        skill_note_map = {}
        skill_sig_cache = {}
        primary_sim = None
        primary_sbit = 0
        for sname, sbit in skills_to_test:
            active_on_s = lambda sf: sbit == 0 or (sf & sbit) == 0
            sig = (
                tuple(k[0] for k in key_items if active_on_s(k[2])),
                tuple(w[0] for w in wired_items if active_on_s(w[1])),
                tuple(m[0] for m in wired_monsters if active_on_s(m[8])),
                tuple(dr[0] for dr in door_defs if active_on_s(dr[8])),
                tuple(b[0] for b in button_defs if active_on_s(b[7])),
                tuple(p['model'] for p in triggered_plats if active_on_s(int(p.get('spawnflags', 0) or 0))),
                tuple(eg[0] for eg in episode_gate_defs if active_on_s(eg[4])),
                tuple(bg[0] for bg in boss_gate_defs if active_on_s(bg[3])),
                tuple(td[0] for td in tele_defs if active_on_s(td[2])),
                tuple(t[0] for t in brush_triggers if active_on_s(t[9])),
                tuple(r[0] for r in relay_triggers if active_on_s(r[4])),
                tuple(c[0] for c in counter_triggers if active_on_s(c[5])),
                tuple(ex[0] for ex in exit_triggers if active_on_s(ex[2])),
                tuple(h[0] for h in hurt_defs if active_on_s(h[4])),
            )
            if sig in skill_sig_cache:
                sim, msgs, nmsgs = skill_sig_cache[sig]
                if primary_sim is None or sname == 'normal':
                    primary_sim = sim
                    primary_sbit = sbit
                for msg in msgs:
                    skill_issue_map.setdefault(msg, []).append(sname)
                for nmsg in nmsgs:
                    skill_note_map.setdefault(nmsg, []).append(sname)
                continue
            sim = _simulate_sp_bsp(sbit)
            if primary_sim is None or sname == 'normal':
                primary_sim = sim
                primary_sbit = sbit
            msgs = []
            nmsgs = []
            exit_ok = bool(sim['a_exits'] and sim['exit_reached'])
            sim_no_key = {}
            def _get_sim_nok(kk):
                if kk not in sim_no_key:
                    sim_no_key[kk] = _simulate_sp_bsp(sbit, ignore_keys=(kk,))
                return sim_no_key[kk]
            key_deficit_optional = {}
            for kkind, kcls in (('silver', 'item_key1'), ('gold', 'item_key2')):
                n_groups = len(sim['key_door_groups'][kkind])
                n_rkeys = len(sim['collected_keys'][kkind])
                n_opened_k = len(sim['open_key_groups'][kkind])
                if n_groups > 0 and n_rkeys > 0 and n_groups > n_rkeys:
                    opt_k = bool(exit_ok and (n_opened_k <= n_rkeys or _get_sim_nok(kkind)['exit_reached']))
                    key_deficit_optional[kkind] = opt_k
                    if opt_k:
                        nmsgs.append(
                            f'unreachable optional: {n_groups} {kkind}-locked door(s) require {n_groups} {kcls}, '
                            f'but only {n_rkeys} reachable (keys are consumed on use)'
                        )
                    else:
                        msgs.append(
                            f'softlock: {n_groups} {kkind}-locked door(s) require {n_groups} {kcls}, '
                            f'but only {n_rkeys} reachable (keys are consumed on use)'
                        )
            reported_key_gids = set()
            reported_tname_gids = set()
            for dr in sim['a_doors']:
                eidx, cl, box, key_req, tn, _hlth, _so, _ys, _sf, _tg, _kt, lbl = dr
                if eidx in sim['open_doors']:
                    continue
                gid = sim['door_gid_by_eidx'].get(eidx)
                gkey = sim['group_key_req'].get(gid) if gid is not None else key_req
                gtn = sim['group_tnames'].get(gid) if gid is not None else ({tn} if tn else set())
                target_list = nmsgs if exit_ok else msgs
                pfx = 'unreachable optional: ' if exit_ok else 'softlock: '
                if gkey is not None:
                    if gid in reported_key_gids:
                        continue
                    reported_key_gids.add(gid)
                    has_key_ent = any(k[1] == gkey for k in sim['a_keys'])
                    n_rkeys = len(sim['collected_keys'][gkey])
                    n_groups = len(sim['key_door_groups'][gkey])
                    kcls = 'item_key1' if gkey == 'silver' else 'item_key2'
                    if not has_key_ent:
                        target_list.append(f'{pfx}{gkey}-locked {lbl} cannot be opened (no {kcls} active)')
                    elif n_rkeys > 0 and n_groups > n_rkeys:
                        if key_deficit_optional.get(gkey, False):
                            nmsgs.append(
                                f'unreachable optional: {gkey}-locked {lbl} cannot be opened '
                                f'(all {n_rkeys} reachable {kcls} consumed by earlier door(s))'
                            )
                        else:
                            msgs.append(
                                f'softlock: {gkey}-locked {lbl} cannot be opened '
                                f'(all {n_rkeys} reachable {kcls} consumed by earlier door(s))'
                            )
                    else:
                        target_list.append(f'{pfx}{gkey}-locked {lbl} cannot be opened ({kcls} unreachable without opening it)')
                elif gtn:
                    if gid in reported_tname_gids:
                        continue
                    reported_tname_gids.add(gid)
                    tn_show = tn or sorted(gtn)[0]
                    target_list.append(f"{pfx}targeted {lbl} (targetname={tn_show!r}) never unlocked from info_player_start")
            for ps in sim['a_plats']:
                ptn = ps.get('targetname') or ''
                if ptn and ptn not in sim['fired_targets']:
                    if exit_ok:
                        nmsgs.append(f"unreachable optional: targeted func_plat *{ps['model']} (targetname={ptn!r}) never triggered")
                    else:
                        msgs.append(f"softlock: targeted func_plat *{ps['model']} (targetname={ptn!r}) never triggered")
            for eidx, tn, tg, kt, cnt, _sf, lbl in sim['a_counters']:
                if not tn:
                    continue
                got = len(sim['target_sources'].get(tn, ()))
                if not sim['target_reusable'].get(tn) and got < cnt:
                    if exit_ok:
                        nmsgs.append(f"unreachable optional: {lbl} (targetname={tn!r}) only receives {got}/{cnt} reachable activation(s)")
                    else:
                        msgs.append(f"softlock: {lbl} (targetname={tn!r}) only receives {got}/{cnt} reachable activation(s)")
            if sim.get('start_hurt_hit') is not None:
                he_s, hdmg_s = sim['start_hurt_hit']
                msgs.append(f'info_player_start is in/drops into lethal trigger_hurt #{he_s} (dmg={hdmg_s:g})')
            if (rejected_teles or sim.get('blocked_tele_eidxs')) and sp_start_node is not None:
                _tele_reason_map = {
                    'clipped': 'clipped inside solid/void',
                    'hazard': 'in/drops into lava/slime',
                    'hurt': 'in/drops into lethal trigger_hurt',
                    'void': 'drops into void',
                }
                _dyn_hurt_teles = [
                    (teidx_, tg_t, tn_t, sf_t, tbox_t, tcells_t, torig_t, 'hurt')
                    for teidx_, tn_t, sf_t, tbox_t, tcells_t, _dn_t, _ddrop_t, torig_t, tg_t in tele_defs
                    if teidx_ in sim.get('blocked_tele_eidxs', ())
                ]
                for eidx_t, tg_t, tn_t, sf_t, box_t, tcells_t, orig_t, fk_t in list(rejected_teles) + _dyn_hurt_teles:
                    if not active_on_s(sf_t) or (sf_t & 1792) == 1792:
                        continue
                    if tn_t and tn_t not in sim['fired_targets']:
                        continue
                    trig_hit = any(sim['reach'][u_] for u_ in tcells_t)
                    if not trig_hit and sim['eff_drops'] and any(_drop_hits_box(ds_, box_t) for ds_ in sim['eff_drops']):
                        trig_hit = True
                    if not trig_hit and sim['a_teles']:
                        for teidx_o, tn_o, tcells_o, _edst, etdrops in sim['a_teles']:
                            if (teidx_o not in sim.get('blocked_tele_eidxs', ()) and etdrops
                                    and (not tn_o or tn_o in sim['fired_targets'])
                                    and any(_drop_hits_box(ds_, box_t) for ds_ in etdrops)
                                    and any(sim['reach'][u_] for u_ in tcells_o)):
                                trig_hit = True
                                break
                    if not trig_hit and np.any(sim['reach']):
                        if _bsp_trigger_fall_nodes(
                            box_t, sim['reach'], sim['graph'],
                            closed_raw=sim['closed_raw'], plat_rides=sim['plat_rides'],
                            allow_open_pit=False, hurt_boxes=sim['active_hurt_boxes'],
                        ):
                            trig_hit = True
                    if trig_hit:
                        reason_t = _tele_reason_map.get(fk_t, 'not on walkable floor')
                        pt_t = f'({orig_t[0]:g}, {orig_t[1]:g}, {orig_t[2]:g})'
                        # Lava/slime and lethal trigger_hurt destinations kill rather than softlock
                        # (allowing deliberate death-teleporter traps when the exit is reachable
                        # another way), while clipped/void destinations permanently softlock.
                        target_t = nmsgs if fk_t in ('hazard', 'hurt') else msgs
                        target_t.append(
                            f'trigger_teleport #{eidx_t} (target={tg_t!r}): destination at {pt_t} has no walkable floor ({reason_t})'
                        )
            for he_, hb_, hdmg_, htn_, _hsf, hleth_ in sim['a_hurts']:
                if hleth_ or (htn_ and htn_ in sim['killed_targets']):
                    continue
                hzpad_ = SP_TRIGGER_HURT_Z_PAD + 1e-3
                hcells_ = _box_nodes(hb_, pad_xy=15.5, pad_z_lo=56.0 + hzpad_, pad_z_hi=hzpad_)
                h_hit = any(sim['reach'][u_] for u_ in hcells_)
                hb_zpad_ = (hb_[0], hb_[1], hb_[2] - hzpad_, hb_[3], hb_[4], hb_[5] + hzpad_)
                if not h_hit and sim['eff_drops'] and any(_drop_hits_box(ds_, hb_zpad_) for ds_ in sim['eff_drops']):
                    h_hit = True
                if not h_hit and sim['a_teles']:
                    for teidx_o, tn_o, tcells_o, _edst, etdrops in sim['a_teles']:
                        if (teidx_o not in sim.get('blocked_tele_eidxs', ()) and etdrops
                                and (not tn_o or tn_o in sim['fired_targets'])
                                and any(_drop_hits_box(ds_, hb_zpad_) for ds_ in etdrops)
                                and any(sim['reach'][u_] for u_ in tcells_o)):
                            h_hit = True
                            break
                if not h_hit and np.any(sim['reach']):
                    if _bsp_trigger_fall_nodes(
                        hb_zpad_, sim['reach'], sim['graph'],
                        closed_raw=sim['closed_raw'], plat_rides=sim['plat_rides'],
                        allow_open_pit=False, hurt_boxes=sim['active_hurt_boxes'],
                    ):
                        h_hit = True
                if h_hit:
                    nmsgs.append(f'trigger_hurt #{he_} (dmg={hdmg_:g}): non-lethal damage volume on reachable path')
            if sim['a_exits'] and sp_start_node is not None and not sim['exit_reached']:
                if sim['a_bgates']:
                    msgs.append('exit trigger_changelevel is unreachable from info_player_start (func_bossgate is solid at serverflags=0)')
                else:
                    msgs.append('exit trigger_changelevel is unreachable from info_player_start')
            # Bounded event-order / state search for multi-key wrong-order stranding (CDEFG-119)
            # and return-trip stranding after irreversible one-way bridge removal (CDEFG-121).
            order_exit_stranded = False
            if sim['a_exits'] and sim['exit_reached'] and sp_start_node is not None:
                order_res = _sp_order_search_bsp(sim, sbit)
                if order_res is not None:
                    if order_res['exit_unreachable']:
                        order_exit_stranded = True
                        rem_eids = order_res['removed_bridge_ids']
                        causal_labels = []
                        if rem_eids:
                            cf_all = _sp_order_search_bsp(sim, sbit, preserve_bridge_floors=rem_eids)
                            if cf_all is not None and not cf_all['exit_unreachable']:
                                if len(rem_eids) == 1:
                                    causal_labels = list(order_res['bridge_labels'])
                                elif len(rem_eids) <= 4:
                                    for e_cf, lab_cf in zip(rem_eids, order_res['bridge_labels']):
                                        cf_one = _sp_order_search_bsp(sim, sbit, preserve_bridge_floors=(e_cf,))
                                        if cf_one is not None and not cf_one['exit_unreachable']:
                                            causal_labels.append(lab_cf)
                                    if not causal_labels:
                                        causal_labels = list(order_res['bridge_labels'])
                                else:
                                    causal_labels = list(order_res['bridge_labels'])
                        if causal_labels:
                            bdesc = ', '.join(causal_labels[:3])
                            msgs.append(
                                f'softlock: return-trip stranding after one-way bridge removal ({bdesc}): '
                                f'exit trigger_changelevel is unreachable once bridge is removed'
                            )
                        else:
                            msgs.append(
                                'softlock: ordered progression stranding: '
                                'exit trigger_changelevel is unreachable under valid key/transition order'
                            )
                    else:
                        if not order_res['capped'] and not order_res.get('truncated') and order_res.get('searched_keys'):
                            wo_cols = {g_ for g_, _gi, _dl in order_res['wrong_order_doors']} | {g_ for g_, _kl in order_res['wrong_pick_keys']}
                            for kk_d in ('silver', 'gold'):
                                if kk_d in wo_cols or key_deficit_optional.get(kk_d, True):
                                    continue
                                for i_m, m_ in enumerate(msgs):
                                    if m_.startswith('softlock: ') and 'consumed' in m_ and (f'{kk_d}-locked' in m_):
                                        nmsgs.append('unreachable optional: ' + m_[len('softlock: '):])
                                        msgs[i_m] = None
                                msgs[:] = [m_ for m_ in msgs if m_ is not None]
                        for gkey_w, _gid_w, dlab_w in order_res['wrong_order_doors']:
                            if len(sim['collected_keys'][gkey_w]) >= 2 or key_deficit_optional.get(gkey_w, True):
                                msgs.append(
                                    f'softlock: wrong-order {gkey_w}-key stranding: '
                                    f'opening {dlab_w} consumes a {gkey_w} key needed to reach trigger_changelevel'
                                )
                        for gkey_p, klab_p in order_res['wrong_pick_keys']:
                            msgs.append(
                                f'softlock: wrong-order {gkey_p}-key stranding: '
                                f'picking up {klab_p} first leaves the {gkey_p} key needed to reach '
                                f'trigger_changelevel on the floor (one key per color)'
                            )
                        for src_lab_a, blabs_a in order_res.get('avoidable_bridge_removals', ()):
                            bdesc_a = ', '.join(blabs_a[:3])
                            nmsgs.append(
                                f'avoidable bridge removal: triggering {src_lab_a} removes {bdesc_a} '
                                f'and strands exit trigger_changelevel'
                            )
                    if order_res['capped']:
                        nmsgs.append('order search state cap reached before exhausting all key/bridge transitions')
            if sim['a_exits'] and sim['exit_reached'] and not order_exit_stranded and sp_start_node is not None:
                # Only blame an objective for stranding nodes that can actually reach the exit
                # once everything is unlocked (dead pits are reported separately under TRAPS).
                rev_full = defaultdict(list)
                c_nodes_f, c_edges_f, x_adj_f = sim['graph']
                for u_ in np.nonzero(sim['reach'])[0]:
                    iu = int(u_)
                    for v_, _, _ in _sp_edges_of(iu):
                        if sim['reach'][v_] and v_ not in c_nodes_f and (iu, v_) not in c_edges_f:
                            rev_full[v_].append(iu)
                    ex_u = x_adj_f.get(iu)
                    if ex_u:
                        for v_, _, _ in ex_u:
                            if sim['reach'][v_] and v_ not in c_nodes_f:
                                rev_full[v_].append(iu)
                live_full = np.zeros(N_sp, bool)
                dq_lf = deque(sim['exit_reached'])
                for gn in sim['exit_reached']:
                    live_full[gn] = True
                while dq_lf:
                    u_ = dq_lf.popleft()
                    for prev_ in rev_full.get(u_, ()):
                        if not live_full[prev_]:
                            live_full[prev_] = True
                            dq_lf.append(prev_)

                def _check_drop_bypass_bsp(sim_wo, goal_nodes, obj_desc, shoot_pt=None, touch_box=None):
                    goals = list(goal_nodes)
                    if shoot_pt is not None and not goals:
                        tx_, ty_, tz_ = shoot_pt
                        for n_ in np.nonzero(sim_wo['reach'])[0]:
                            in_ = int(n_)
                            rx_, ry_, rf_ = node_xyz[in_]
                            rez_ = rf_ + EYE
                            if (rx_ - tx_) ** 2 + (ry_ - ty_) ** 2 + (rez_ - tz_) ** 2 <= 2048.0 * 2048.0:
                                if (not sim_wo['closed_raw'] or not any(
                                        _seg_aabb_intersects((rx_, ry_, rez_), (tx_, ty_, tz_), bmin, bmax)
                                        for bmin, bmax in sim_wo['closed_raw'])):
                                    if _los_multi_exact(roots0, B.nplane, B.nchild, B.lcont, B.pn, B.pd, rx_, ry_, rez_, tx_, ty_, tz_):
                                        goals.append(in_)
                    if not goals:
                        return
                    rev_wo = defaultdict(list)
                    c_nodes_wo, c_edges_wo, x_adj_wo = sim_wo['graph']
                    for u_ in np.nonzero(sim_wo['reach'])[0]:
                        iu = int(u_)
                        for v_, _, _ in _sp_edges_of(iu):
                            if sim_wo['reach'][v_] and v_ not in c_nodes_wo and (iu, v_) not in c_edges_wo:
                                rev_wo[v_].append(iu)
                        ex_u = x_adj_wo.get(iu)
                        if ex_u:
                            for v_, _, _ in ex_u:
                                if sim_wo['reach'][v_] and v_ not in c_nodes_wo:
                                    rev_wo[v_].append(iu)
                    can_reach = np.zeros(N_sp, bool)
                    dq_k = deque(goals)
                    for gn in goals:
                        can_reach[gn] = True
                    while dq_k:
                        u_ = dq_k.popleft()
                        for prev_ in rev_wo.get(u_, ()):
                            if not can_reach[prev_]:
                                can_reach[prev_] = True
                                dq_k.append(prev_)
                    stranded_mask = sim_wo['reach'] & live_full & ~can_reach
                    stranded = np.nonzero(stranded_mask)[0]
                    if len(stranded) and shoot_pt is not None:
                        tx_, ty_, tz_ = shoot_pt
                        if _bsp_los_from_reach(stranded_mask, tx_, ty_, tz_, closed_raw=sim_wo['closed_raw']):
                            extra = []
                            for n_ in stranded:
                                in_ = int(n_)
                                rx_, ry_, rf_ = node_xyz[in_]
                                rez_ = rf_ + EYE
                                if (rx_ - tx_) ** 2 + (ry_ - ty_) ** 2 + (rez_ - tz_) ** 2 <= 2048.0 * 2048.0:
                                    if (not sim_wo['closed_raw'] or not any(
                                            _seg_aabb_intersects((rx_, ry_, rez_), (tx_, ty_, tz_), bmin, bmax)
                                            for bmin, bmax in sim_wo['closed_raw'])):
                                        if _los_multi_exact(roots0, B.nplane, B.nchild, B.lcont, B.pn, B.pd, rx_, ry_, rez_, tx_, ty_, tz_):
                                            extra.append(in_)
                            if extra:
                                for in_ in extra:
                                    if not can_reach[in_]:
                                        can_reach[in_] = True
                                        dq_k.append(in_)
                                while dq_k:
                                    u_ = dq_k.popleft()
                                    for prev_ in rev_wo.get(u_, ()):
                                        if not can_reach[prev_]:
                                            can_reach[prev_] = True
                                            dq_k.append(prev_)
                                stranded = np.nonzero(sim_wo['reach'] & live_full & ~can_reach)[0]
                    if len(stranded) and touch_box is not None:
                        # Only nodes reachable from info_player_start WITHOUT touching the trigger can be
                        # stranded by skipping it (unavoidable full-corridor / drop-shaft triggers pass).
                        seen_ = _bsp_reach_without_touching(
                            [touch_box], sim_wo['graph'],
                            start_n=sim_wo['sim_start'], start_drop=sim_wo['eff_drops'],
                            tele_drop_edges=sim_wo.get('tele_drop_edges'),
                        )
                        stranded = np.array([n_ for n_ in stranded if seen_[int(n_)]], dtype=stranded.dtype)
                    if len(stranded):
                        sx_ = [node_xyz[int(n)][0] for n in stranded]
                        sy_ = [node_xyz[int(n)][1] for n in stranded]
                        sz_ = [round(node_xyz[int(n)][2]) for n in stranded]
                        msgs.append(
                            f'softlock: one-way drop bypasses required {obj_desc} '
                            f'(floor z={min(sz_)}..{max(sz_)}, near ({round(sum(sx_)/len(sx_))}, {round(sum(sy_)/len(sy_))}))'
                        )

                for kkind in ('silver', 'gold'):
                    if kkind not in sim['unlocked_keys']:
                        continue
                    sim_nok = _get_sim_nok(kkind)
                    if sim_nok['exit_reached']:
                        continue
                    key_nodes_nok = [n for k in sim_nok['a_keys'] if k[1] == kkind for n in k[3] if sim_nok['reach'][n]]
                    _check_drop_bypass_bsp(sim_nok, key_nodes_nok, f'{kkind} key')

                # Precompute targetnames that can transitively affect any door, plat, or gated teleporter
                gating_targets = set()
                for dr_ in sim['a_doors']:
                    if dr_[4]:
                        gating_targets.add(dr_[4])
                for ps_ in sim['a_plats']:
                    if ps_.get('targetname'):
                        gating_targets.add(ps_['targetname'])
                for gt_ in sim['a_gteles']:
                    if gt_[0]:
                        gating_targets.add(gt_[0])
                for _he, _hb, _hdmg, htn_, _hsf, hleth_ in sim['a_hurts']:
                    if hleth_ and htn_:
                        gating_targets.add(htn_)
                rev_tlink = defaultdict(set)
                for _e, _bx, tn_, tg_, kt_, *_ in sim['a_buttons']:
                    if tn_:
                        if tg_:
                            rev_tlink[tg_].add(tn_)
                        if kt_:
                            rev_tlink[kt_].add(tn_)
                for _e, _cl, _bx, tn_, tg_, kt_, *_ in sim['a_btrigs']:
                    if tn_:
                        if tg_:
                            rev_tlink[tg_].add(tn_)
                        if kt_:
                            rev_tlink[kt_].add(tn_)
                for _e, tn_, tg_, kt_, _sf in relay_triggers:
                    if tn_:
                        if tg_:
                            rev_tlink[tg_].add(tn_)
                        if kt_:
                            rev_tlink[kt_].add(tn_)
                for _e, tn_, tg_, kt_, _cnt, _sf, _lb in sim['a_counters']:
                    if tn_:
                        if tg_:
                            rev_tlink[tg_].add(tn_)
                        if kt_:
                            rev_tlink[kt_].add(tn_)
                dq_gt = deque(gating_targets)
                while dq_gt:
                    gt_cur = dq_gt.popleft()
                    for prev_tn in rev_tlink.get(gt_cur, ()):
                        if prev_tn not in gating_targets:
                            gating_targets.add(prev_tn)
                            dq_gt.append(prev_tn)

                for eidx, box, tn, tg, kt, hlth, _wait, _sf, stance in sim['a_buttons']:
                    if eidx not in sim['player_activated_buttons']:
                        continue
                    if tg not in gating_targets and kt not in gating_targets:
                        continue
                    sim_nob = _simulate_sp_bsp(sbit, ignore_sources=(f'btn_{eidx}',))
                    if sim_nob['exit_reached']:
                        continue
                    bcx_, bcy_, bcz_ = 0.5 * (box[0] + box[3]), 0.5 * (box[1] + box[4]), 0.5 * (box[2] + box[5])
                    btn_nodes = _bsp_button_touch_nodes(box, stance, sim_nob['reach'], closed_raw=sim_nob['closed_raw'])
                    _check_drop_bypass_bsp(
                        sim_nob, btn_nodes, f'func_button #{eidx}',
                        shoot_pt=(bcx_, bcy_, bcz_) if hlth > 0 else None,
                    )

                for eidx, cl, box, tn, tg, kt, notouch, hlth, _reus, _sf, tcells in sim['a_btrigs']:
                    if eidx not in sim['player_activated_triggers']:
                        continue
                    if tg not in gating_targets and kt not in gating_targets:
                        continue
                    sim_not = _simulate_sp_bsp(sbit, ignore_sources=(f'trig_{eidx}',))
                    if sim_not['exit_reached']:
                        continue
                    tcx_, tcy_, tcz_ = 0.5 * (box[0] + box[3]), 0.5 * (box[1] + box[4]), 0.5 * (box[2] + box[5])
                    trig_nodes = [n_ for n_ in tcells if sim_not['reach'][n_]]
                    if not trig_nodes and sim_not['eff_drops'] and sim_not['sim_start'] is not None and any(_drop_hits_box(ds_, box) for ds_ in sim_not['eff_drops']):
                        trig_nodes = [sim_not['sim_start']]
                    if not trig_nodes and sim_not.get('a_teles'):
                        for teidx_t, tn_t, tcells_t, _edst, etdrops in sim_not['a_teles']:
                            if (teidx_t not in sim_not.get('blocked_tele_eidxs', ()) and etdrops
                                    and (not tn_t or tn_t in sim_not['fired_targets'])
                                    and any(_drop_hits_box(ds_, box) for ds_ in etdrops)):
                                trig_nodes.extend(n_ for n_ in tcells_t if sim_not['reach'][n_])
                    if not trig_nodes and np.any(sim_not['reach']):
                        trig_nodes = _bsp_trigger_fall_nodes(
                            box, sim_not['reach'], sim_not['graph'], closed_raw=sim_not['closed_raw'],
                            plat_rides=[
                                ps for ps in G['plat_specs']
                                if (not ps.get('blocked')
                                    and (sbit == 0 or (int(ps.get('spawnflags', 0) or 0) & sbit) == 0)
                                    and (not ps.get('triggered') or ps.get('targetname') in sim_not['fired_targets']))
                            ],
                            hurt_boxes=sim_not['active_hurt_boxes'],
                            allow_runoff_land=True,
                            active_door_nodes=sim_not['active_door_nodes'],
                            runoff_live_mask=live_full,
                        )
                    _check_drop_bypass_bsp(
                        sim_not, trig_nodes, f'{cl} #{eidx}',
                        shoot_pt=(tcx_, tcy_, tcz_) if hlth > 0 else None,
                        touch_box=((box[0], box[1], box[2]), (box[3], box[4], box[5])) if hlth <= 0 else None,
                    )
            skill_sig_cache[sig] = (sim, msgs, nmsgs)
            for msg in msgs:
                skill_issue_map.setdefault(msg, []).append(sname)
            for nmsg in nmsgs:
                skill_note_map.setdefault(nmsg, []).append(sname)

        all_skill_names = [s[0] for s in skills_to_test]
        for msg, snames in skill_issue_map.items():
            if snames == all_skill_names:
                chk['sp_problems'].append(msg)
            else:
                chk['sp_problems'].append(f"[{'/'.join(snames)}] {msg}")
        for nmsg, snames in skill_note_map.items():
            if snames == all_skill_names:
                chk['sp_notes'].append(nmsg)
            else:
                chk['sp_notes'].append(f"[{'/'.join(snames)}] {nmsg}")

        R_sp = primary_sim['reach']
        R = R_sp[:N_static]
        G['R'] = R
        p_cnodes, p_cedges, p_xadj = primary_sim['graph']
        adj_pockets = defaultdict(list)
        for u_ in np.nonzero(R)[0]:
            iu = int(u_)
            for v_, cost_, kind_ in adj[iu]:
                if v_ not in p_cnodes and (iu, v_) not in p_cedges:
                    adj_pockets[iu].append((v_, cost_, kind_))
            if iu in p_xadj:
                for v_, cost_, kind_ in p_xadj[iu]:
                    if v_ < N_static and v_ not in p_cnodes:
                        adj_pockets[iu].append((v_, cost_, kind_))
        # Project reachable door-top components onto static boundary edges for _bsp_pockets
        if N_sp > N_static:
            seen_dt = set()
            for u_ in range(N_static, N_sp):
                if not R_sp[u_] or u_ in seen_dt:
                    continue
                comp_dt = []
                dq_dt = deque([u_])
                seen_dt.add(u_)
                while dq_dt:
                    c_ = dq_dt.popleft()
                    comp_dt.append(c_)
                    for v_, _, _ in door_base_adj.get(c_, ()):
                        if v_ >= N_static and R_sp[v_] and v_ not in seen_dt and v_ not in p_cnodes and (c_, v_) not in p_cedges:
                            seen_dt.add(v_)
                            dq_dt.append(v_)
                    for v_, _, _ in p_xadj.get(c_, ()):
                        if v_ >= N_static and R_sp[v_] and v_ not in seen_dt and v_ not in p_cnodes:
                            seen_dt.add(v_)
                            dq_dt.append(v_)
                st_exits = set()
                st_entries = set()
                comp_set = set(comp_dt)
                for c_ in comp_dt:
                    for v_, _, _ in door_base_adj.get(c_, ()):
                        if v_ < N_static and R_sp[v_] and v_ not in p_cnodes and (c_, v_) not in p_cedges:
                            st_exits.add(v_)
                    for v_, _, _ in p_xadj.get(c_, ()):
                        if v_ < N_static and R_sp[v_] and v_ not in p_cnodes:
                            st_exits.add(v_)
                for v_ in st_exits:
                    for w_, _, _ in door_base_adj.get(v_, ()):
                        if w_ in comp_set and w_ not in p_cnodes and (v_, w_) not in p_cedges:
                            st_entries.add(v_)
                            break
                if st_entries and st_exits:
                    rep_ex = next(iter(st_exits))
                    rep_en = next(iter(st_entries))
                    for v_ in st_entries:
                        if v_ != rep_ex:
                            adj_pockets[v_].append((rep_ex, 16.0, 'door_surf'))
                    for v_ in st_exits:
                        if rep_en != v_:
                            adj_pockets[rep_en].append((v_, 16.0, 'door_surf'))

        rr_sp_full = R_sp
        if rj_bundle is None:
            # Recompute legacy RJ-reach mask on the door-gated SP graph so items behind a
            # softlocked door are flagged unreachable rather than falsely tagged "needs RJ".
            rr_sp = R_sp.copy()
            dq_rr = deque(int(n_) for n_ in np.nonzero(R_sp)[0])
            while dq_rr:
                u_ = dq_rr.popleft()
                for v_, _, _ in _sp_edges_of(u_):
                    if not rr_sp[v_] and v_ not in p_cnodes and (u_, v_) not in p_cedges:
                        rr_sp[v_] = True
                        dq_rr.append(v_)
                if u_ in p_xadj:
                    for v_, _, _ in p_xadj[u_]:
                        if not rr_sp[v_] and v_ not in p_cnodes:
                            rr_sp[v_] = True
                            dq_rr.append(v_)
                if u_ < N_static:
                    for v_ in _rj_tag(u_):
                        if not rr_sp[v_] and v_ not in p_cnodes:
                            if not (primary_sim['closed_boxes'] and any(
                                _seg_aabb_intersects(node_xyz[u_], node_xyz[v_], bmin, bmax)
                                for bmin, bmax in primary_sim['closed_boxes']
                            )):
                                rr_sp[v_] = True
                                dq_rr.append(v_)
            rr_sp_full = rr_sp
            RR = rr_sp[:N_static]
        sp_live_goals = set(primary_sim['exit_reached'])
        sp_eff_start = primary_sim['sim_start']
        _primary_active_on = lambda sf_: primary_sbit == 0 or (sf_ & primary_sbit) == 0

        p_hurt_boxes = primary_sim.get('active_hurt_boxes') or ()
        if coop_nodes and np.any(R_sp):
            for cidx, cpt, cnode, cdrop in coop_nodes:
                c_eff, c_drops = _resolve_drop_shaft_tele(cdrop, cnode, _primary_active_on)
                if c_eff is not None and p_hurt_boxes and c_drops and any(_drop_hits_pbox(ds_, b0, b1) for ds_ in c_drops for b0, b1 in p_hurt_boxes):
                    c_eff = None
                if c_eff is None:
                    chk['sp_problems'].append(f'info_player_coop #{cidx} at {cpt} cannot reach trigger_changelevel')
                elif sp_live_goals:
                    creach = _bfs_sp(c_eff, primary_sim['graph'])
                    if not any(creach[g] for g in sp_live_goals):
                        chk['sp_problems'].append(f'info_player_coop #{cidx} at {cpt} cannot reach trigger_changelevel')
                elif not R_sp[c_eff]:
                    chk['sp_problems'].append(f'info_player_coop #{cidx} at {cpt} is cut off from info_player_start')
        s2_base_ok = {}
        if start2_nodes and np.any(R_sp):
            for s2idx, s2pt, s2node, s2drop in start2_nodes:
                s2_eff, s2_drops = _resolve_drop_shaft_tele(s2drop, s2node, _primary_active_on)
                if s2_eff is not None and p_hurt_boxes and s2_drops and any(_drop_hits_pbox(ds_, b0, b1) for ds_ in s2_drops for b0, b1 in p_hurt_boxes):
                    s2_eff = None
                if s2_eff is None:
                    s2_base_ok[s2idx] = False
                    chk['sp_problems'].append(f'info_player_start2 #{s2idx} at {s2pt} cannot reach trigger_changelevel')
                elif sp_live_goals:
                    s2reach = _bfs_sp(s2_eff, primary_sim['graph'])
                    if not any(s2reach[g] for g in sp_live_goals):
                        s2_base_ok[s2idx] = False
                        chk['sp_problems'].append(f'info_player_start2 #{s2idx} at {s2pt} cannot reach trigger_changelevel')
                    else:
                        s2_base_ok[s2idx] = True
                elif not R_sp[s2_eff]:
                    s2_base_ok[s2idx] = False
                    chk['sp_problems'].append(f'info_player_start2 #{s2idx} at {s2pt} is cut off from info_player_start')
                else:
                    s2_base_ok[s2idx] = True

        # Hub return-state checks for func_episodegate / func_bossgate:
        # SelectSpawnPoint uses info_player_start2 whenever serverflags != 0 (falling back to
        # info_player_start if no info_player_start2 exists). Verify returning with each gated
        # episode rune still leaves an exit reachable, and verify returning once all gated runes
        # accumulate in serverflags (since func_episodegate only closes as runes are added).
        # When all 4 episode bits are gated alongside a func_bossgate, also check each 3-rune
        # subset (func_bossgate stays solid for serverflags != 15) before checking serverflags=15.
        if (episode_gate_defs or boss_gate_defs) and exit_triggers:
            if start2_nodes:
                ret_entries = [
                    (f'info_player_start2 #{s2idx} at {s2pt}', s2node, s2drop)
                    for s2idx, s2pt, s2node, s2drop in start2_nodes
                    if s2_base_ok.get(s2idx, True)
                ]
            elif sp_start_node is not None:
                ret_entries = [('info_player_start', sp_start_node, sp_start_drop)]
            else:
                ret_entries = []
            ep_bits_used = [
                (b, lab) for b, lab in ((1, 'E1'), (2, 'E2'), (4, 'E3'), (8, 'E4'))
                if any((eg[2] & b) != 0 for eg in episode_gate_defs)
            ]
            all_ep_mask = 0
            for ep_b, _ in ep_bits_used:
                all_ep_mask |= ep_b
            for ret_label, ret_node, ret_drop in ret_entries:
                single_ep_failed = False
                for ep_b, ep_lab in ep_bits_used:
                    sim_ep = _simulate_sp_bsp(primary_sbit, serverflags=ep_b, start_node=ret_node, start_drop=ret_drop)
                    if sim_ep['a_exits'] and not sim_ep['exit_reached']:
                        single_ep_failed = True
                        chk['sp_problems'].append(
                            f'{ret_label} cannot reach trigger_changelevel with {ep_lab} rune held '
                            f'(blocked by func_episodegate)'
                        )
                if len(ep_bits_used) > 1 and not single_ep_failed:
                    if all_ep_mask == 15 and boss_gate_defs:
                        for omit_b, _ in ep_bits_used:
                            mask3 = 15 ^ omit_b
                            labs3 = '+'.join(lab for b, lab in ep_bits_used if b != omit_b)
                            sim_3 = _simulate_sp_bsp(primary_sbit, serverflags=mask3, start_node=ret_node, start_drop=ret_drop)
                            if sim_3['a_exits'] and not sim_3['exit_reached']:
                                chk['sp_problems'].append(
                                    f'{ret_label} cannot reach trigger_changelevel with {labs3} runes held '
                                    f'(blocked by func_episodegate/func_bossgate)'
                                )
                    else:
                        all_ep_lab = '+'.join(lab for _, lab in ep_bits_used)
                        blocker = 'func_episodegate/func_bossgate' if boss_gate_defs else 'func_episodegate'
                        sim_all = _simulate_sp_bsp(primary_sbit, serverflags=all_ep_mask, start_node=ret_node, start_drop=ret_drop)
                        if sim_all['a_exits'] and not sim_all['exit_reached']:
                            chk['sp_problems'].append(
                                f'{ret_label} cannot reach trigger_changelevel with {all_ep_lab} runes held '
                                f'(blocked by {blocker})'
                            )
                if boss_gate_defs:
                    sim_boss = _simulate_sp_bsp(primary_sbit, serverflags=15, start_node=ret_node, start_drop=ret_drop)
                    if sim_boss['a_exits'] and not sim_boss['exit_reached']:
                        chk['sp_problems'].append(
                            f'{ret_label} cannot reach trigger_changelevel with all 4 runes held '
                            f'(func_episodegate closed, func_bossgate open)'
                        )

        if secret_door_boxes and sp_eff_start is not None and np.any(R_sp):
            ns_graph = _build_sp_graph(
                list(secret_door_boxes) + list(p_hurt_boxes),
                primary_sim['fired_targets'], primary_sim['a_plats'], primary_sim['a_gteles'],
                primary_sim.get('active_door_nodes'), primary_sim.get('active_lift_adj'),
                tele_redirects=primary_sim.get('tele_redirects'),
                hurt_boxes=p_hurt_boxes,
                blocked_tele_pairs=primary_sim.get('blocked_tele_pairs'),
            )
            r_no_sec = _bfs_sp(sp_eff_start, ns_graph)
            for n in np.nonzero(R_sp[:N_static] & ~r_no_sec[:N_static])[0]:
                extra_poi_nodes.add(int(n))
        extra_poi_nodes = {n for n in extra_poi_nodes if n < N_static}

        rev_sp = defaultdict(list)
        for u_ in np.nonzero(R_sp)[0]:
            iu = int(u_)
            for v_, _, _ in _sp_edges_of(iu):
                if R_sp[v_] and v_ not in p_cnodes and (iu, v_) not in p_cedges:
                    rev_sp[v_].append(iu)
            if iu in p_xadj:
                for v_, _, _ in p_xadj[iu]:
                    if R_sp[v_] and v_ not in p_cnodes:
                        rev_sp[v_].append(iu)
        live_sp = np.zeros(N_sp, bool)
        live_seeds_sp = list(sp_live_goals) if sp_live_goals else ([sp_eff_start] if (sp_eff_start is not None and R_sp[sp_eff_start]) else [])
        dq_sp = deque(live_seeds_sp)
        for g_ in live_seeds_sp:
            live_sp[g_] = True
        while dq_sp:
            u_ = dq_sp.popleft()
            for prev_ in rev_sp.get(u_, ()):
                if not live_sp[prev_]:
                    live_sp[prev_] = True
                    dq_sp.append(prev_)
        back = live_sp[:N_static]
    if reach_of or (mode in ('race', 'sp') and np.any(R)):
        if mode not in ('race', 'sp'):
            back_of = {n: bfs1(n, rev) for n in reach_of}  # every spot from which that spawn can be reached
            ra2_sp_groups = {}
            ra2_untagged = []
            if B.is_q2:
                for e_, (o_, n_) in zip(spawn_ents, sp_nodes):
                    anum = None
                    if e_.get('classname') == 'info_player_deathmatch' and 'arena' in e_:
                        try:
                            av = int(str(e_.get('arena')).strip())
                            if av > 0:
                                anum = av
                        except (TypeError, ValueError):
                            pass
                    if anum is not None:
                        ra2_sp_groups.setdefault(anum, []).append((o_, n_))
                    else:
                        ra2_untagged.append((o_, n_))
            if len(ra2_sp_groups) > 1:
                back = np.zeros(N, bool)
                arena_mains = {}
                for anum, grp in sorted(ra2_sp_groups.items()):
                    grp_valid = [n for _, n in grp if n is not None and n in reach_of]
                    if not grp_valid:
                        continue
                    main_a = max(grp_valid, key=lambda n: (reach_of[n] & back_of[n]).sum())
                    arena_mains[anum] = main_a
                    back |= back_of[main_a]
                    for o, n in grp:
                        if n is not None and not (reach_of[main_a][n] and back_of[main_a][n]):
                            chk['spawn_pairs_cut'].append(tuple(int(v) for v in o))
                for o, n in ra2_untagged:
                    if n is not None and arena_mains:
                        if not any(reach_of[m][n] and back_of[m][n] for m in arena_mains.values()):
                            chk['spawn_pairs_cut'].append(tuple(int(v) for v in o))
            else:
                main = max(reach_of, key=lambda n: (reach_of[n] & back_of[n]).sum())   # spawn in the biggest two-way area
                back = back_of[main]
                for o, n in sp_nodes:
                    if n is not None and not (reach_of[main][n] and back[n]):
                        chk['spawn_pairs_cut'].append(tuple(int(v) for v in o))
        trapped = [n for n in np.nonzero((R_check if has_dj else R) & ~back)[0]]
        seen_t = set()
        tset = {(nodes[n][0], nodes[n][1], round(F[n])): n for n in trapped}
        for key in tset:
            if key in seen_t:
                continue
            st, comp = [key], []
            seen_t.add(key)
            while st:
                q = st.pop()
                comp.append(q)
                for di, dj in D8:
                    for dz in range(-step, step + 1):
                        r = (q[0] + di, q[1] + dj, q[2] + dz)
                        if r in tset and r not in seen_t:
                            seen_t.add(r)
                            st.append(r)
            ci = np.mean([c[0] for c in comp]); cj = np.mean([c[1] for c in comp])
            chk['trapped'].append((len(comp) * C * C, round(x0 + ci * C + 8), round(y0 + cj * C + 8), round(min(c[2] for c in comp)), round(max(c[2] for c in comp))))
        chk['trapped'].sort(reverse=True)
        dropped_items = {
            (it['classname'], it['origin'])
            for it in items_clipped
            if it.get('dropped_through')
        }
        for e in B.ents:
            cl = e.get('classname', '')
            if _is_item_classname(cl, game):
                o = origin(e)
                if (cl, tuple(int(round(v)) for v in o)) in dropped_items:
                    continue
                cx, cy = _item_center_xy(cl, o, game)
                iz = _item_hull1_z(cl, o, game)
                if B.is_q2:
                    drop = _q2_item_drop_trace(B, cx, cy, float(o[2]))
                    if not drop.startsolid and drop.fraction < 1.0:
                        iz += drop.endpos[2] - float(o[2])
                if mode == 'sp':
                    n = _sp_node_near(cx, cy, iz)
                    if n is None or not R_sp[n]:
                        chk['items_unreached'].append((cl, tuple(int(v) for v in o), n is not None and bool(rr_sp_full[n])))
                else:
                    n = node_near(cx, cy, iz)
                    if n is None or not (R_check if has_dj else R)[n]:
                        chk['items_unreached'].append((cl, tuple(int(v) for v in o), n is not None and bool(RR[n])))

        # Passage width on real player hull: flag reachable spots where lateral clearance
        # (spare = player-box clearance) < min_passage - player_w (with 0.5u tolerance).
        max_spare = float(min_passage) - player_w - 0.5
        reach_ids = np.nonzero(R)[0]
        if max_spare > 0 and len(reach_ids):
            rxs = np.array([x0 + nodes[n][0] * C + 8 for n in reach_ids], np.float64)
            rys = np.array([y0 + nodes[n][1] * C + 8 for n in reach_ids], np.float64)
            rfs = np.array([nodes[n][2] for n in reach_ids], np.float64)
            if B.is_q2:
                pidx, pspare, pphys, ph1, ph2, pn1, pn2 = _scan_passages_q2(
                    B, rxs, rys, rfs, max_spare, game=game,
                )
            else:
                pidx, pspare, pphys, ph1, ph2, pn1, pn2 = _scan_passages(
                    roots, B.cplane, B.cchild, B.pn, B.pd, rxs, rys, rfs, max_spare,
                    hull_z, float(step), hull_half,
                )
            cmap = {}
            for k in range(len(pidx)):
                ri = pidx[k]
                gi = int((rxs[ri] - x0) // C)
                gj = int((rys[ri] - y0) // C)
                gz = round(rfs[ri])
                cmap[(gi, gj, gz)] = (
                    float(pspare[k]), float(pphys[k]),
                    float(rxs[ri]), float(rys[ri]), float(rfs[ri]),
                    ph1[k], ph2[k], pn1[k], pn2[k],
                )
            seen_p = set()
            for key in cmap:
                if key in seen_p:
                    continue
                comp, st = [], [key]
                seen_p.add(key)
                while st:
                    u = st.pop()
                    comp.append(cmap[u])
                    for di in (-1, 0, 1):
                        for dj in (-1, 0, 1):
                            for dz in range(-24, 25):
                                v = (u[0] + di, u[1] + dj, u[2] + dz)
                                if v in cmap and v not in seen_p:
                                    seen_p.add(v)
                                    st.append(v)
                min_sp = min(c_[0] for c_ in comp)
                cx_ = sum(c_[2] for c_ in comp) / len(comp)
                cy_ = sum(c_[3] for c_ in comp) / len(comp)
                near_min = [c_ for c_ in comp if c_[0] <= min_sp + 0.5]
                sp, ph, px, py, pz, h1_, h2_, n1_, n2_ = min(
                    near_min, key=lambda c_: (math.hypot(c_[2] - cx_, c_[3] - cy_), c_[0])
                )
                s1 = _identify_solid(B, h1_[0], h1_[1], pz + body, n1_[0], n1_[1])
                s2 = _identify_solid(B, h2_[0], h2_[1], pz + body, n2_[0], n2_[1])
                chk['narrow_passages'].append(dict(
                    spare=round(sp, 1),
                    effective_width=round(sp + player_w, 1),
                    physical_width=round(ph, 1),
                    x=round(px), y=round(py), z=round(pz),
                    cells=len(comp),
                    solid1=s1, solid2=s2,
                ))
            chk['narrow_passages'].sort(key=lambda c_: (c_['spare'], c_['x'], c_['y'], c_['z']))

        # Blind pockets on real player hull (catches angled/prism-sealed dead-end halls too)
        chk['pockets'] = _bsp_pockets(B, nodes, (R_check if has_dj else R), adj_pockets, x0, y0, extra_poi_nodes=extra_poi_nodes)

        # Deceptive sub-hull vertical openings (38..56u in hull 0, blocked in hull 1)
        chk['vertical_openings'] = _scan_vertical_openings(
            B, nodes, R, adj_pockets, x0, y0, nx, ny, roots0, G['S1'], G['LC'], game=game,
        )

        # Invisible floating CLIP / PLAYERCLIP floors over > 24u visual air
        chk['floating_clips'] = _scan_floating_clip_floors(
            B, nodes, (R_check if has_dj else R), x0, y0, roots0, G['S0'], game=game,
        )

    # --- metrics on reachable floor
    reach = np.nonzero(R)[0]
    A = len(reach) * C * C
    colsR = defaultdict(list)
    for n in reach:
        i, j, f = nodes[n]
        colsR[(i, j)].append(f)
    foot = max(len(colsR) * C * C, 1)
    if colsR:
        is_r = [k[0] for k in colsR]
        js_r = [k[1] for k in colsR]
        bbox_cells = (max(is_r) - min(is_r) + 1) * (max(js_r) - min(js_r) + 1)
        footprint_fill = round(len(colsR) / bbox_cells, 2) if bbox_cells > 0 else 0.0
    else:
        footprint_fill = 0.0
    stacked = sum(1 for fl in colsR.values() if max(fl) - min(fl) >= 64) * C * C
    if len(reach):
        z_top_hr = float(B.models[0]['mx'][2]) + 16.0
        min_hr = float(game.standing_box.height)
        probe_hr = min_hr * 0.5
        P_all = np.array(
            [(cxy(nodes[n][0], nodes[n][1])[0], cxy(nodes[n][0], nodes[n][1])[1], F[n]) for n in reach],
            dtype=np.float64,
        ).reshape(-1, 3)
        if B.is_q2:
            col = B.col
            tr = B.tracer
            hrs_raw = _headroom_q2_numba(
                tr.headnodes, tr.model_origins, col.node_planes, col.node_children,
                col.leaf_firstbrush, col.leaf_numbrushes, col.leafbrushes,
                col.brush_firstside, col.brush_numsides, col.brush_contents,
                col.brushside_planes, col.brushside_texinfo, col.texinfo_flags,
                col.plane_normals, col.plane_dists, col.plane_types,
                P_all, z_top_hr, min_hr, probe_hr, np.int32(trace.MASK_SOLID),
            )
        else:
            hrs_raw = _headroom_q1_numba(
                roots0, B.nplane, B.nchild, B.lcont, B.pn, B.pd,
                P_all, z_top_hr, min_hr, probe_hr, np.int32(trace.MASK_SOLID),
            )
        hrs = hrs_raw[hrs_raw >= min_hr]
        if len(hrs):
            hr25_f = float(np.percentile(hrs, 25))
            hr50_f = float(np.percentile(hrs, 50))
            hr90_f = float(np.percentile(hrs, 90))
            headroom_p25 = round(hr25_f)
            headroom_p50 = round(hr50_f)
            headroom_p90 = round(hr90_f)
            headroom_ratio = round(hr90_f / hr25_f, 2) if hr25_f > 0.0 else 0.0
        else:
            headroom_p25 = headroom_p50 = headroom_p90 = 0
            headroom_ratio = 0.0
    else:
        headroom_p25 = headroom_p50 = headroom_p90 = 0
        headroom_ratio = 0.0
    FR = F[reach]
    if len(FR):
        lo = np.percentile(FR, 0)
        bands = np.floor((FR - lo) / 64).astype(int)
        p = np.bincount(bands) / len(FR)
        p = p[p > 0]
        eff_levels = float(np.exp(-(p * np.log(p)).sum()))
    else:
        eff_levels = 0.0
    # faces
    wa = fa = sl = ang = 0.0
    for n, a, tex in B.faces:
        if tex.startswith('sky') or tex.startswith('*') or tex.startswith('trigger') or tex == 'clip' or tex.endswith('/clip'):
            continue
        if n[2] >= 0.7:
            fa += a
            if n[2] < 0.995:
                sl += a
        elif abs(n[2]) < 0.3:
            wa += a
            if min(abs(n[0]), abs(n[1])) > 0.02:
                ang += a
    # overlooks and cross-level sight (sampled)
    if check_only:
        overlook_share = None
        cross_level_sight = None
    else:
        rng = np.random.default_rng(1)
        smp = reach if len(reach) <= 900 else rng.choice(reach, 900, replace=False)
        P = np.array(
            [(cxy(nodes[n][0], nodes[n][1])[0], cxy(nodes[n][0], nodes[n][1])[1], F[n]) for n in smp],
            dtype=np.float64,
        ).reshape(-1, 3)
        if B.is_q2:
            if len(P):
                col = B.col
                tr = B.tracer
                over, vis_all, vis_x = _overlooks_q2_numba(
                    tr.headnodes, tr.model_origins, col.node_planes, col.node_children,
                    col.leaf_firstbrush, col.leaf_numbrushes, col.leafbrushes,
                    col.brush_firstside, col.brush_numsides, col.brush_contents,
                    col.brushside_planes, col.brushside_texinfo, col.texinfo_flags,
                    col.plane_normals, col.plane_dists, col.plane_types,
                    P, eye, body, 1200.0, 64.0, np.int32(trace.MASK_SOLID),
                )
                vis_all, vis_x = int(vis_all), int(vis_x)
            else:
                over = np.zeros(0, bool)
                vis_all = vis_x = 0
        else:
            over, vis_all, vis_x = _overlook_sight_batch(
                root0, B.nplane, B.nchild, B.lcont, B.pn, B.pd, P, eye, body,
            )
        overlook_share = round(float(over.mean()), 2) if len(over) else 0.0
        cross_level_sight = round(vis_x / vis_all, 2) if vis_all else 0
    # vertical link sites: connected groups of cells
    def groups(cells):
        cells = {(nodes[n][0], nodes[n][1]) for n in cells if R[n]}
        seen, g = set(), 0
        for c in cells:
            if c in seen:
                continue
            g += 1
            st = [c]
            seen.add(c)
            while st:
                i, j = st.pop()
                for di, dj in D8:
                    q = (i + di, j + dj)
                    if q in cells and q not in seen:
                        seen.add(q)
                        st.append(q)
        return g
    # stair/ramp runs: groups of graded floor whose height range is >= 48
    gr = {(nodes[n][0], nodes[n][1]): F[n] for n in graded if R[n]}
    runs = 0
    seen = set()
    for c in gr:
        if c in seen:
            continue
        st, comp = [c], []
        seen.add(c)
        while st:
            q = st.pop()
            comp.append(gr[q])
            for di, dj in D8:
                r = (q[0] + di, q[1] + dj)
                if r in gr and r not in seen and abs(gr[r] - gr[q]) <= step:
                    seen.add(r)
                    st.append(r)
        if max(comp) - min(comp) >= 48:
            runs += 1
    # routes between the main items
    ITEMS = game.vprofile_item_labels
    keys = []
    for e in B.ents:
        cl = e.get('classname')
        lab = ITEMS.get(cl) or (
            'MH' if game.spawnflags_on_items and cl == 'item_health' and int(e.get('spawnflags', 0)) & 2 else None
        )
        if lab:
            o = origin(e)
            cx, cy = _item_center_xy(cl, o, game)
            n = node_near(cx, cy, _item_hull1_z(cl, o, game))
            if n is not None and R[n]:
                keys.append((lab, n))
    def dijk(s):
        return _dijkstra(adj, s)
    if check_only:
        route_vert_per_1000 = None
        route_level_pairs = None
        travel_stats = None
        travel_med = None
        travel_p90 = None
    else:
        vchg = hlen = 0.0
        lvl_pairs = pairs = 0
        for a in range(len(keys)):
            dist, prev = dijk(keys[a][1])
            for b in range(a + 1, len(keys)):
                t = keys[b][1]
                if t not in dist:
                    continue
                path = [t]
                while path[-1] != keys[a][1]:
                    path.append(prev[path[-1]])
                hs = F[path]
                vchg += np.abs(np.diff(hs)).sum()
                hlen += dist[t]
                pairs += 1
                if hs.max() - hs.min() >= 64:
                    lvl_pairs += 1
        route_vert_per_1000 = round(1000 * vchg / hlen) if hlen else 0
        route_level_pairs = round(lvl_pairs / pairs, 2) if pairs else 0
        # v3.3 / v5.3: SIZE as players feel it - walking distance between reachable floor spots
        # (floor area alone overrates vertical maps: stacked floor adds area, not distance).
        # Uses deterministic 3D spatially-bucketed, area-weighted sources across all reachable targets.
        travel_stats = estimate_travel_stats(
            adj, nodes, x0, y0, C, reach,
            adj_rj=(rj_bundle['adjacency_rj'] if rj_bundle is not None else None),
            n_nodes=N,
        )
        travel_med = float(travel_stats['travel_median']) if travel_stats['travel_median'] is not None else 0.0
        travel_p90 = float(travel_stats['travel_p90']) if travel_stats['travel_p90'] is not None else 0.0
    item_h = np.array([F[n] for _, n in keys]) if keys else np.zeros(1)
    if len(FR):
        span = float(np.percentile(FR, 95) - np.percentile(FR, 5))
        height_full = round(float(FR.max() - FR.min()))
        srt = np.sort(FR)                      # dominant level: most floor within any 48-unit height window
        dom = max(np.searchsorted(srt, h + 48, 'right') - k for k, h in enumerate(srt[::max(1, len(srt) // 400)]) for k in [np.searchsorted(srt, h, 'left')])
        dom_share = round(dom / len(FR), 2)
    else:
        span = 0.0
        height_full = 0
        dom_share = 0.0
    res = dict(
        map=name, bsp_format=B.bsp_format, spawns=len(spn),
        floor_area_k=round(A / 1000), footprint_k=round(foot / 1000),
        footprint_fill=footprint_fill,
        stacking=round(A / foot, 2) if foot else 0.0, stacked_share=round(stacked / foot, 2) if foot else 0.0,
        height_span=round(span), height_full=height_full,
        headroom_p25=headroom_p25, headroom_p50=headroom_p50,
        headroom_p90=headroom_p90, headroom_ratio=headroom_ratio,
        eff_levels=round(eff_levels, 2), dominant_level=dom_share,
        graded_share=round(float(np.mean([n in graded for n in reach])), 2) if len(reach) else 0.0,
        sloped_floor_faces=round(sl / fa, 2) if fa else 0, angled_walls=round(ang / wa, 2) if wa else 0,
        overlook_share=overlook_share, cross_level_sight=cross_level_sight,
        stair_runs=runs, drop_sites=groups(drops), jump_sites=groups(jumps), teleporters=tele, pads=pads, plats=plats,
        route_vert_per_1000=route_vert_per_1000, route_level_pairs=route_level_pairs,
        item_height_spread=round(float(np.std(item_h)) / span, 2) if span else 0, key_items=len(keys),
        skill_floor_share=round(float((RR & ~R).sum() / max(1, RR.sum())), 3),
        unreached_share=round(float((~RR).sum() / N), 3) if N else 0.0,
        travel_median=round(travel_med) if travel_med is not None else None,
        travel_p90=round(travel_p90) if travel_p90 is not None else None,
    )
    if B.is_q2:
        res['game'] = game.name
        res['trains'] = trains
        if double_jump or G.get('double_jumps'):
            res['double_jumps'] = G['double_jumps']
    if rj_bundle is not None and not check_only:
        adj_rj = rj_bundle['adjacency_rj']
        dijk_rj = lambda s: _dijkstra(adj_rj, s)
        rj_vchg = rj_hlen = 0.0
        rj_lvl_pairs = rj_pairs = 0
        rj_keys = []
        v_item_labels = game.vprofile_item_labels
        for e in B.ents:
            cl = e.get('classname')
            lab = v_item_labels.get(cl) or (
                'MH' if game.spawnflags_on_items and cl == 'item_health' and int(e.get('spawnflags', 0)) & 2 else None
            )
            if lab:
                o = origin(e)
                cx, cy = _item_center_xy(cl, o, game)
                iz = _item_hull1_z(cl, o, game)
                if B.is_q2:
                    drop = _q2_item_drop_trace(B, cx, cy, float(o[2]))
                    if not drop.startsolid and drop.fraction < 1.0:
                        iz += drop.endpos[2] - float(o[2])
                n = node_near(cx, cy, iz)
                if n is not None and RR[n]:
                    rj_keys.append((lab, n))
        for a in range(len(rj_keys)):
            dist_r, prev_r = dijk_rj(rj_keys[a][1])
            for b in range(a + 1, len(rj_keys)):
                t = rj_keys[b][1]
                if t not in dist_r:
                    continue
                path_r = [t]
                while path_r[-1] != rj_keys[a][1]:
                    path_r.append(prev_r[path_r[-1]])
                hs_r = F[path_r]
                rj_vchg += np.abs(np.diff(hs_r)).sum()
                rj_hlen += dist_r[t]
                rj_pairs += 1
                if hs_r.max() - hs_r.min() >= 64:
                    rj_lvl_pairs += 1
        rj_travel_med = (
            float(travel_stats['rj_travel_median'])
            if travel_stats is not None and travel_stats.get('rj_travel_median') is not None
            else 0.0
        )
        rj_travel_p90 = (
            float(travel_stats['rj_travel_p90'])
            if travel_stats is not None and travel_stats.get('rj_travel_p90') is not None
            else 0.0
        )
        travel_pairs_unlocked = int(travel_stats.get('travel_pairs_unlocked', 0)) if travel_stats else 0
        travel_pairs_unlocked_share = (
            float(travel_stats.get('travel_pairs_unlocked_share', 0.0)) if travel_stats else 0.0
        )
        travel_delta = max(0.0, travel_med - rj_travel_med) if travel_med else 0.0
        rj_only_cells = int((RR & ~R).sum())
        res['rj_routing'] = dict(
            rj_config=rj_bundle['rj_config'],
            rj_edges=len(rj_bundle['rj_edges']),
            rj_sites=groups(rj_bundle['rj_launch_nodes']),
            rj_only_floor_area_k=round(rj_only_cells * C * C / 1000.0, 2),
            rj_only_floor_share=round(float(rj_only_cells / max(1, int(RR.sum()))), 3),
            walk_travel_median=round(travel_med),
            rj_travel_median=round(rj_travel_med),
            rj_travel_p90=round(rj_travel_p90),
            travel_delta=round(travel_delta),
            travel_speedup_pct=round(100.0 * travel_delta / travel_med, 1) if travel_med else 0.0,
            travel_pairs_unlocked=travel_pairs_unlocked,
            travel_pairs_unlocked_share=travel_pairs_unlocked_share,
            rj_route_vert_per_1000=round(1000 * rj_vchg / rj_hlen) if rj_hlen else 0,
            rj_route_level_pairs=round(rj_lvl_pairs / rj_pairs, 2) if rj_pairs else 0.0,
            rj_key_items=len(rj_keys),
        )
        res['high_ground_counterability'] = analyze_high_ground_counterability(G, rj_bundle)
    res['_check'] = chk
    res['_draw'] = dict(x0=x0, y0=y0, nx=nx, ny=ny, nodes=nodes, F=F.tolist(), R=R.tolist(), RR=RR.tolist(),
                        keys=[(l, n) for l, n in keys], spawns=spn)
    if with_navigation:
        nav = dict(bsp=B, adjacency=adj, shortest_paths=dijk, plats=plats, plat_specs=G['plat_specs'],
                   trains=trains, train_specs=G['train_specs'],
                   double_jumps=G['double_jumps'], swim_edges=G['swim_edges'])
        if rj_bundle is not None:
            nav.update(
                adjacency_rj=rj_bundle['adjacency_rj'],
                shortest_paths_rj=lambda s: _dijkstra(rj_bundle['adjacency_rj'], s),
                reachable_rj=RR.tolist(),
                rj_config=rj_bundle['rj_config'],
            )
        res['_navigation'] = nav
    return res


# ------------------------------------------------------------------ targets
# The range of five well-liked compact QW maps (aerowalk, ztndm3, dapak12, naked3, naked4), measured
# with this tool in Nov 2026 (see gallery/profiles/profiles.json). (lo, hi, which way is better)
REFERENCE = {
    'stacked_share':       (0.19, 0.21, 'up',   'floor with another floor directly over or under it'),
    'eff_levels':          (3.88, 5.15, 'up',   'effective number of levels (64-unit bands)'),
    'dominant_level':      (0.28, 0.41, 'down', 'share of floor on the single biggest level'),
    'overlook_share':      (0.47, 0.63, 'up',   'floor that can see floor >= 64 below it'),
    'cross_level_sight':   (0.32, 0.42, 'up',   'of what you can see, share >= 64 above or below'),
    'route_vert_per_1000': (252, 552,   'up',   'height changed per 1000 units, item to item'),
    'route_level_pairs':   (0.89, 0.96, 'up',   'item pairs whose route changes level'),
    'angled_walls':        (0.03, 0.22, 'up',   'wall area that is not axis-aligned'),
    'teleporters':         (2, 5,       'up',   'teleporters'),
}

# The range of ten well-regarded larger QW maps: six custom multi-player classics (skull, bravado,
# spinev2, ultrav, schloss, cmt4) plus four canonical 4v4 TDM classics (dm3, e2m2tdm, cmt3, e1m2),
# measured with this tool (see gallery/profiles/large_refs.json).
REFERENCE_LARGE = {
    'stacked_share':       (0.07, 0.25, 'up',   'floor with another floor directly over or under it'),
    'eff_levels':          (4.30, 8.77, 'up',   'effective number of levels (64-unit bands)'),
    'dominant_level':      (0.22, 0.44, 'down', 'share of floor on the single biggest level'),
    'overlook_share':      (0.24, 0.66, 'up',   'floor that can see floor >= 64 below it'),
    'cross_level_sight':   (0.16, 0.50, 'up',   'of what you can see, share >= 64 above or below'),
    'route_vert_per_1000': (113, 253,   'up',   'height changed per 1000 units, item to item'),
    'route_level_pairs':   (0.75, 0.98, 'up',   'item pairs whose route changes level'),
    'angled_walls':        (0.03, 0.30, 'up',   'wall area that is not axis-aligned'),
    'teleporters':         (2, 7,       'up',   'teleporters'),
}


# Advisory shape diagnostics (never pass/fail checks — shown as info next to reference ranges).
ADVISORY_SHAPE_SPECS = (
    ('footprint_fill', 'floor footprint / XY bounding rectangle'),
    ('headroom_p25',   '25th-percentile floor-to-ceiling height (u)'),
    ('headroom_p50',   'median floor-to-ceiling height (u)'),
    ('headroom_p90',   '90th-percentile floor-to-ceiling height (u)'),
    ('headroom_ratio', 'headroom p90 / p25 contrast'),
)

# Measured on the five compact QW classics (gallery/profiles/profiles.json).
REFERENCE_SHAPE = {
    'footprint_fill': (0.46, 0.56, 'floor footprint / XY bounding rectangle'),
    'headroom_p25':   (128, 128,   '25th-percentile floor-to-ceiling height (u)'),
    'headroom_p50':   (128, 192,   'median floor-to-ceiling height (u)'),
    'headroom_p90':   (323, 620,   '90th-percentile floor-to-ceiling height (u)'),
    'headroom_ratio': (2.52, 4.84, 'headroom p90 / p25 contrast'),
}

# Measured on the ten larger QW classics (gallery/profiles/large_refs.json).
REFERENCE_LARGE_SHAPE = {
    'footprint_fill': (0.35, 0.62, 'floor footprint / XY bounding rectangle'),
    'headroom_p25':   (128, 224,   '25th-percentile floor-to-ceiling height (u)'),
    'headroom_p50':   (160, 416,   'median floor-to-ceiling height (u)'),
    'headroom_p90':   (224, 720,   '90th-percentile floor-to-ceiling height (u)'),
    'headroom_ratio': (1.75, 3.88, 'headroom p90 / p25 contrast'),
}


Q2_REFS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'gallery', 'profiles', 'q2_refs.json',
)

Q2_TARGET_METRIC_SPECS = (
    ('stacked_share',       'up',   'floor with another floor directly over or under it'),
    ('eff_levels',          'up',   'effective number of levels (64-unit bands)'),
    ('dominant_level',      'down', 'share of floor on the single biggest level'),
    ('overlook_share',      'up',   'floor that can see floor >= 64 below it'),
    ('cross_level_sight',   'up',   'of what you can see, share >= 64 above or below'),
    ('route_vert_per_1000', 'up',   'height changed per 1000 units, item to item'),
    ('route_level_pairs',   'up',   'item pairs whose route changes level'),
    ('angled_walls',        'up',   'wall area that is not axis-aligned'),
    ('teleporters',         'up',   'teleporters'),
    ('plats',               'up',   'func_plat lifts'),
)

_Q2_REFS_CACHE = {}
_Q2_SHAPE_CACHE = {}

# v3.3: SIZE BY TRAVEL - median and 90th-percentile walking distance between random spots (teleporters,
# pads, lifts and drops included). Floor area overrates vertical maps; travel is what players feel. Measured
# Nov 2026 on maps with a known player count (see GUIDE, 'Sizing a map'):
SIZE_BANDS = [   # (travel median up to, label)
    (950,  'duel / FFA 2-6; Clan Arena 4-10 (like helix, relay, naked3, skull, aerowalk)'),
    (1160, 'duel / FFA 4-8; Clan Arena 6-12 (like bravado, spinev2, dm6, lyceum, ztndm3)'),
    (1400, 'Clan Arena / TDM 8-12+ (like agora, vigil, ultrav)'),
    (10 ** 9, 'large 4v4 TDM or CTF (like schloss, cmt4, dm3, e2m2tdm, cmt3, e1m2, bastion, strata, circuit)'),
]

# Measured on the 12 Quake 2 reference maps in gallery/profiles/q2_refs.json.
# Travel-distance size bands only (per-map player counts depend on DM spawn count and floor area; see q2_refs.json):
Q2_SIZE_BANDS = [   # (travel median up to, label)
    (950,  'compact Q2 arena (like q2duel3, q2duel5, q2duel1, koldduel1, q2duel7)'),
    (1160, 'medium Q2 arena (like q2duel2, q2rdm2, q2duel4)'),
    (1500, 'large Q2 arena (like q2dm3, q2duel6, q2duel8)'),
    (10 ** 9, 'extra-large Q2 arena (like q2dm1)'),
]

VALID_REFS = ('duel', 'large', 'q2duel', 'q2dm', 'auto')
AUTO_REF_LARGE_TRAVEL = SIZE_BANDS[1][0]    # QW: travel_median > 1160 -> 'large', <= 1160 -> 'duel'
AUTO_REF_Q2DM_TRAVEL = 1400                 # Q2 travel-only fallback: travel_median > 1400 -> 'q2dm'
AUTO_REF_Q2DM_AREA_K = 1700                 # Q2 multi-player floor area floor (matches q2modes TDM 1700k..3600k)
AUTO_REF_Q2DM_LARGE_AREA_K = 2000           # Q2 8-DM-spawn multi-player area floor
AUTO_REF_Q2DM_SPAWNS = 10                   # >= 10 total spawns (9+ DM + 1 start, above duel's 5-8 DM range)


def load_q2_ref_targets(path=None):
    """Load Q2 --targets reference ranges ('q2duel', 'q2dm') from gallery/profiles/q2_refs.json.
    Returns {pool: (table_dict, label_str)} where table_dict maps metric -> (lo, hi, way, desc)."""
    ref_path = os.path.abspath(path or Q2_REFS_PATH)
    st = os.stat(ref_path)
    cache_key = (ref_path, st.st_mtime_ns, st.st_size)
    cached = _Q2_REFS_CACHE.get(cache_key)
    if cached is not None:
        return cached
    with open(ref_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    maps = data.get('maps', [])
    pools_meta = data.get('pools', {})
    by_pool = defaultdict(list)
    for entry in maps:
        pool = entry.get('pool')
        if pool in ('q2duel', 'q2dm'):
            by_pool[pool].append(entry)
    out = {}
    for pool in ('q2duel', 'q2dm'):
        rows = by_pool.get(pool, [])
        if not rows:
            raise ValueError(f'{ref_path}: missing reference entries for pool {pool!r}')
        table = {}
        for metric, way, desc in Q2_TARGET_METRIC_SPECS:
            vals = [row['verticality'][metric] for row in rows]
            table[metric] = (min(vals), max(vals), way, desc)
        default_label = (f'{len(rows)} Q2 duel reference maps' if pool == 'q2duel'
                         else f'{len(rows)} Q2 DM/TDM reference maps')
        label = pools_meta.get(pool, {}).get('label') or default_label
        out[pool] = (table, label)
    _Q2_REFS_CACHE.clear()
    _Q2_REFS_CACHE[cache_key] = out
    return out


def load_q2_ref_shape_targets(path=None):
    """Load advisory Q2 shape ranges ('q2duel', 'q2dm') from gallery/profiles/q2_refs.json.
    Returns {pool: {metric: (lo, hi, desc)}} (empty dict per pool if fields are absent)."""
    ref_path = os.path.abspath(path or Q2_REFS_PATH)
    st = os.stat(ref_path)
    cache_key = (ref_path, st.st_mtime_ns, st.st_size)
    cached = _Q2_SHAPE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    with open(ref_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    maps = data.get('maps', [])
    by_pool = defaultdict(list)
    for entry in maps:
        pool = entry.get('pool')
        if pool in ('q2duel', 'q2dm'):
            by_pool[pool].append(entry)
    out = {}
    for pool in ('q2duel', 'q2dm'):
        rows = by_pool.get(pool, [])
        table = {}
        for metric, desc in ADVISORY_SHAPE_SPECS:
            vals = [row['verticality'][metric] for row in rows
                    if 'verticality' in row and row['verticality'].get(metric) is not None]
            if len(vals) == len(rows) and vals:
                table[metric] = (min(vals), max(vals), desc)
        out[pool] = table
    _Q2_SHAPE_CACHE.clear()
    _Q2_SHAPE_CACHE[cache_key] = out
    return out


def size_line(res, ref=None):
    use_q2 = (ref in ('q2duel', 'q2dm')) or (ref is None and res.get('game') == 'q2')
    bands = Q2_SIZE_BANDS if use_q2 else SIZE_BANDS
    label = next(l for t, l in bands if res['travel_median'] <= t)
    return (f"   size: travel median {res['travel_median']}, 90% {res['travel_p90']} units "
            f"(floor {res['floor_area_k']}k sq units) -> {label}")


def resolve_ref(res, ref=None):
    """Resolve reference pool ('duel', 'large', 'q2duel', 'q2dm', or 'auto') for a profile result dict.
    When ref is None, defaults to 'q2duel' for Q2 results and 'duel' for QW. With ref='auto', selects
    'large'/'duel' on QW at 1160u, and on Q2 selects 'q2dm' when travel_median > 1400u or on
    multi-player layouts (floor_area_k >= 1700k with spawns >= 10, or floor_area_k >= 2000k with
    spawns >= 9) at any travel_median, since compact TDM/RA2 maps run 840-1100u; else 'q2duel'."""
    is_q2 = (res.get('game') == 'q2')
    if ref is None:
        return 'q2duel' if is_q2 else 'duel'
    if ref == 'auto':
        tm = res.get('travel_median')
        if is_q2:
            if tm is not None and tm > AUTO_REF_Q2DM_TRAVEL:
                return 'q2dm'
            area_k = res.get('floor_area_k')
            spawns = res.get('spawns')
            if area_k is not None and spawns is not None:
                if area_k >= AUTO_REF_Q2DM_AREA_K and spawns >= AUTO_REF_Q2DM_SPAWNS:
                    return 'q2dm'
                if area_k >= AUTO_REF_Q2DM_LARGE_AREA_K and spawns >= 9:
                    return 'q2dm'
            return 'q2duel'
        return 'large' if (tm is not None and tm > AUTO_REF_LARGE_TRAVEL) else 'duel'
    if ref in ('duel', 'large', 'q2duel', 'q2dm'):
        return ref
    raise ValueError(f"unknown --ref {ref!r} (expected 'duel', 'large', 'q2duel', 'q2dm', or 'auto')")


def targets(res, ref=None):
    """Print each measure against the reference range: ok / LOW / HIGH.
    ref='duel' compares against the five compact QW classics; ref='large' compares against
    the ten larger custom and 4v4 TDM classics; ref='q2duel' and ref='q2dm' compare against
    the Quake 2 reference pools in gallery/profiles/q2_refs.json; ref='auto' selects from
    game and geometry (QW: <= 1160 -> duel, > 1160 -> large; Q2: travel_median > 1400 or
    multi-player area/spawn layout -> q2dm, else q2duel). When ref is None, defaults to
    'q2duel' on Q2 BSP38 and 'duel' on QW."""
    resolved = resolve_ref(res, ref)
    if resolved == 'large':
        table, label = REFERENCE_LARGE, 'ten larger QW classics'
        shape_table = REFERENCE_LARGE_SHAPE
    elif resolved == 'duel':
        table, label = REFERENCE, 'five compact QW classics'
        shape_table = REFERENCE_SHAPE
    else:
        try:
            table, label = load_q2_ref_targets()[resolved]
            shape_table = load_q2_ref_shape_targets().get(resolved, {})
        except FileNotFoundError:
            print(
                f"verticality profile of {res['map']}: Q2 --ref {resolved} targets unavailable "
                f"(missing {Q2_REFS_PATH}); skipping reference comparison."
            )
            print(size_line(res, ref=resolved))
            return
    suffix = f', auto-selected --ref {resolved}' if ref == 'auto' else ''
    print(f"verticality profile of {res['map']} (reference range from {label}{suffix}):")
    print(size_line(res, ref=resolved))
    for k, (lo, hi, way, desc) in table.items():
        v = res.get(k, 0) if k == 'plats' else res[k]
        verdict = 'ok' if lo <= v <= hi else ('LOW' if v < lo else 'HIGH')
        if verdict == 'HIGH' and way == 'up' or verdict == 'LOW' and way == 'down':
            verdict = 'ok+'                    # past the range in the good direction
        print(f'   {k:20s} {str(v):>6s}   ref {lo}-{hi:<6}  {verdict:4s}  {desc}')
    adv_rows = [(k, desc) for k, desc in ADVISORY_SHAPE_SPECS if res.get(k) is not None]
    if adv_rows:
        print('   advisory shape (not pass/fail):')
        for k, desc in adv_rows:
            v = res[k]
            if k in shape_table:
                lo, hi, sdesc = shape_table[k]
                print(f'   {k:20s} {str(v):>6s}   ref {lo}-{hi:<6}  info  {sdesc}')
            else:
                print(f'   {k:20s} {str(v):>6s}   {"":15s} info  {desc}')


def check_report(res):
    """Connectivity, traps, narrow passages, and blind pockets on the compiled map's player hull
    (32 wide, 56 tall). The grid checker (check.py) treats the player as one 16-unit cell and cannot
    see angled brushes or a ceiling that catches a player half on a step; this can. Walk 18, jump 44,
    gaps, drops, teleporters and pads; no rocket jumps (or --mode race directed course checks)."""
    c = res['_check']
    bad = False
    mp = c.get('min_passage', DEFAULT_MIN_PASSAGE)
    g = games.get_game(res.get('game', 'qw'))
    sbox = g.standing_box
    dims = f'{int(sbox.width)}x{int(sbox.depth)}x{int(sbox.height)}'
    mode = c.get('mode', 'arena')
    bsp_fmt = (c.get('bsp_format') or res.get('bsp_format') or 'bsp29').upper()
    if mode == 'race':
        mg = c.get('race_max_gap', DEFAULT_RACE_MAX_GAP)
        print(f"player-hull race check of {res['map']} ({bsp_fmt}, {dims} player, max gap {mg:g}u):")
    elif mode == 'sp':
        print(f"player-hull single-player check of {res['map']} ({bsp_fmt}, {dims} player + 64x64x88 hull-2 monsters):")
    else:
        print(f"player-hull check of {res['map']} (real collision, {dims} player, no rocket jumps):")
    for o in c['spawns_off_floor']:
        bad = True
        print(f'   SPAWN {o} is not standing on reachable floor')
    for sp_err in c.get('spawns_obstructed', []):
        bad = True
        detail = '; '.join(sp_err['reasons'])
        print(f"   SPAWN {sp_err['classname']} at {sp_err['origin']}: {detail}")
    if mode == 'race':
        rroutes = c.get('race_routes', [])
        if rroutes:
            for rr in rroutes:
                src_tag = f", source={rr['source']}" if rr.get('source') else ''
                print(f"   ROUTE {rr['name']!r}: {rr['nodes']} nodes "
                      f"(weapon={rr['weapon_mode']}, falsestart={rr['falsestart']}, timeout={rr['timeout']:g}s{src_tag})")
                for seg in rr['segments']:
                    if seg['dist'] is not None:
                        print(f"     {seg['src']} -> {seg['dst']}: {seg['via']} "
                              f"({seg['dist']}u; ~{seg['walk_s']}s @320 / ~{seg['bhop_s']}s @550, dz={seg['dz']:+g})")
                    else:
                        print(f"     {seg['src']} -> {seg['dst']}: UNREACHED "
                              f"(straight {seg['straight']}u, dz={seg['dz']:+g})")
        else:
            print('   note: no race routes found (add race_route_start/marker entities, sibling <map>.route, or JSON race_routes)')
        for rp in c.get('race_problems', []):
            bad = True
            print(f'   RACE ROUTE: {rp}')
        for rt_err in c.get('race_teleporter_issues', []):
            bad = True
            print(f'   RACE TELEPORTER: {rt_err}')
    elif mode == 'sp':
        for sp_err in c.get('sp_problems', []):
            bad = True
            print(f'   SP PROGRESSION: {sp_err}')
        for sp_note in c.get('sp_notes', []):
            print(f'   note: {sp_note}')
        for w_err in c.get('sp_wiring_warnings', []):
            print(f'   WIRING: {w_err}')
    else:
        for o in c['spawn_pairs_cut']:
            bad = True
            print(f'   SPAWN {o} is cut off: it cannot reach the main area, or the main area cannot reach it')
    for m_err in c.get('monsters_clipped', []):
        bad = True
        detail = '; '.join(m_err['reasons'])
        print(f"   MONSTER {m_err['classname']} (hull-{m_err['hull']}) at {m_err['origin']}: {detail}")
    for area, x, y, zlo, zhi in c['trapped']:
        bad = True
        if mode == 'race' and c.get('race_routes'):
            print(f'   TRAP: {area} sq units of floor near ({x}, {y}) at z {zlo}..{zhi}: no path to course finish or reset teleporter')
        elif mode == 'sp' and c.get('sp_exits'):
            print(f'   TRAP: {area} sq units of floor near ({x}, {y}) at z {zlo}..{zhi}: no path to trigger_changelevel exit')
        else:
            print(f'   TRAP: {area} sq units of floor near ({x}, {y}) at z {zlo}..{zhi}: you can get in but not back out')
    for np_ in c.get('narrow_passages', []):
        bad = True
        print(f"   NARROW PASSAGE (< {mp:g}): {np_['effective_width']:g}u eff / {np_['physical_width']:g}u gap "
              f"({np_['spare']:g}u spare) at ({np_['x']}, {np_['y']}, {np_['z']}) "
              f"between {np_['solid1']} and {np_['solid2']}")
    for vo in c.get('vertical_openings', []):
        bad = True
        loc = (f"x={vo['x0']:g}, y {vo['y0']:g}..{vo['y1']:g}" if vo['x0'] == vo['x1'] else
               f"y={vo['y0']:g}, x {vo['x0']:g}..{vo['x1']:g}" if vo['y0'] == vo['y1'] else
               f"x {vo['x0']:g}..{vo['x1']:g}, y {vo['y0']:g}..{vo['y1']:g}")
        print(f"   VERTICAL OPENING ({vo['clearance']:g}u clear <= {int(sbox.height)}u hull): "
              f"{loc} ({vo['span']:g}u wide, z {vo['z0']:g}..{vo['z1']:g}, {vo['kind']}) — "
              f"raise headroom to >=64u or lower lintel/sill to <=36u")
    for fc in c.get('floating_clips', []):
        bad = True
        zr = f"{fc['zlo']:g}" if fc['zlo'] == fc['zhi'] else f"{fc['zlo']:g}..{fc['zhi']:g}"
        print(f"   FLOATING CLIP FLOOR: {fc['area']} sq units at z={zr}, "
              f"x {fc['x0']}..{fc['x1']}, y {fc['y0']}..{fc['y1']} "
              f"(max {fc['max_gap']:g}u over visual air — carved-away stair or unsupported CLIP brush)")
    for pk in c.get('pockets', []):
        bad = True
        zr = f"{pk['zlo']}" if pk['zlo'] == pk['zhi'] else f"{pk['zlo']}..{pk['zhi']}"
        print(f"   BLIND POCKET: floor {zr}, x {pk['x0']}..{pk['x1']}, y {pk['y0']}..{pk['y1']} "
              f"(depth {pk['depth']} > opening {pk['width']}, no item/spawn)")
    for it in c.get('items_clipped', []):
        bad = True
        cx_, cy_ = it['center']
        detail = '; '.join(it['reasons'])
        print(f"   ITEM {it['classname']} at {it['origin']} (center {cx_:g}, {cy_:g}): {detail}")
    for it in c.get('items_notes', []):
        cx_, cy_ = it['center']
        detail = '; '.join(it['reasons'])
        print(f"   note: ITEM {it['classname']} at {it['origin']} (center {cx_:g}, {cy_:g}): {detail}")
    for pm in c.get('pad_misses', []):
        px_, py_, pz_ = pm['pad_center']
        dx_, dy_, dz_ = pm['intended']
        if pm.get('skipped'):
            sk_s = f" (trigger_push speed={pm['speed_key']:g})" if pm.get('speed_key') is not None else ''
            print(f"   note: PUSH PAD at ({px_:g}, {py_:g}, {pz_:g}): {pm['reason']}, "
                  f"intended ({dx_:g}, {dy_:g}, {dz_:g}){sk_s}")
            continue
        bad = True
        sk = f"; trigger_push speed={pm['speed_key']:g}" if pm.get('speed_key') is not None else ''
        if pm['landed'] is not None:
            lx_, ly_, lf_ = pm['landed']
            print(f"   PUSH PAD at ({px_:g}, {py_:g}, {pz_:g}): landed at ({lx_:g}, {ly_:g}, {lf_:g}), "
                  f"intended ({dx_:g}, {dy_:g}, {dz_:g}) ({pm['reason']}{sk})")
        else:
            print(f"   PUSH PAD at ({px_:g}, {py_:g}, {pz_:g}): no landing, "
                  f"intended ({dx_:g}, {dy_:g}, {dz_:g}) ({pm['reason']}{sk})")
    for pw in c.get('push_warnings', []):
        px_, py_, pz0_ = pw['pad_center']
        detail = '; '.join(pw['reasons'])
        if pw.get('kind') == 'off_center':
            print(f"   WARNING: PUSH PAD at ({px_:g}, {py_:g}, {pz0_:g}): {detail}")
        else:
            pz1_ = pw['mx'][2]
            print(f"   WARNING: PUSH SHAFT at ({px_:g}, {py_:g}, z={pz0_:g}..{pz1_:g}): {detail}")
    blocked_stairs = c.get('blocked_stairs', [])
    if blocked_stairs:
        bad = True
        print(f'   BLOCKED STAIRS ({len(blocked_stairs)}):')
        for st in blocked_stairs:
            r = st['rect']
            dir_s = ('-' if st['rev'] else '+') + st['axis']
            print(f"     - ({r[0]:g}, {r[1]:g})..({r[2]:g}, {r[3]:g}) {dir_s} z={st['z_from']:g}->{st['z_to']:g} "
                  f"(len {st['length']:g}u, run {st['run']:g}u): {st['reason']}")
    blocked_ramps = c.get('blocked_ramps', [])
    if blocked_ramps:
        bad = True
        print(f'   BLOCKED RAMPS ({len(blocked_ramps)}):')
        for rm in blocked_ramps:
            r = rm['rect']
            dir_s = ('+' if rm['dir'] > 0 else '-') + rm['axis']
            print(f"     - ({r[0]:g}, {r[1]:g})..({r[2]:g}, {r[3]:g}) {dir_s} z={rm['z_from']:g}->{rm['z_to']:g} "
                  f"(len {rm['length']:g}u): {rm['reason']}")
    diag_ramp_issues = c.get('diag_ramp_issues', [])
    if diag_ramp_issues:
        bad = True
        print(f'   DIAG RAMPS ({len(diag_ramp_issues)}):')
        for dr in diag_ramp_issues:
            s0, s1 = dr['start'], dr['end']
            print(f"     - ({s0[0]:g}, {s0[1]:g})->({s1[0]:g}, {s1[1]:g}) w={dr['width']:g} "
                  f"z={dr['z0']:g}->{dr['z1']:g}: {dr['reason']}")
    rj = [(cl, o) for cl, o, r in c['items_unreached'] if r]
    for cl, o, r in c['items_unreached']:
        if not r:
            bad = True
            print(f'   ITEM {cl} at {o}: unreachable on foot or with a rocket jump (a hook-only perch?)')
    if rj:
        print(f'   note: {len(rj)} item(s) need the hook or a rocket jump (fine on perches): '
              + ', '.join(f"{cl.split('_', 1)[1]} {o}" for cl, o in rj[:6]) + (' ...' if len(rj) > 6 else ''))
    if not bad:
        extras = []
        if c.get('pads_checked'):
            extras.append('push pads on target')
        if c.get('stairs_checked'):
            extras.append('stairs walkable')
        if c.get('ramps_checked'):
            extras.append('ramps walkable')
        if c.get('diag_ramps_checked'):
            extras.append('diag ramps continuous')
        if c.get('monsters_checked'):
            extras.append(f"{c['monsters_checked']} monster(s) clear")
        suffix = ('; ' + '; '.join(extras)) if extras else ''
        vopen = '; no deceptive vertical openings' if g.ducked_box is None else ''
        if mode == 'race':
            print(f'   race course checks clear; no traps; no narrow passages (< {mp:g}){vopen}; no blind pockets; every item reachable and clear of solid{suffix}')
        elif mode == 'sp':
            print(f'   SP progression & lock-and-key checks clear; no traps; no narrow passages (< {mp:g}){vopen}; no blind pockets; every item reachable and clear of solid{suffix}')
        else:
            print(f'   every spawn reaches every other; no traps; no narrow passages (< {mp:g}){vopen}; no blind pockets; every item reachable and clear of solid{suffix}')


def rj_report(res):
    """Print RJ-augmented travel/shortcut summary and high-ground counterability breakdown."""
    rjr = res.get('rj_routing')
    hgc = res.get('high_ground_counterability')
    if not rjr or not hgc:
        return
    cfg = rjr['rj_config']
    print(f"rocket-jump routing & high-ground counterability of {res['map']} "
          f"(max_z {cfg['max_z']:g}u, max_horiz {cfg['max_horiz']:g}u, time +{cfg['time_cost_s']:g}s, health {cfg['health_cost']:g} HP x {cfg['health_weight']:g}u):")
    print(f"   travel median: walk+lifts {rjr['walk_travel_median']} -> RJ {rjr['rj_travel_median']} units "
          f"(-{rjr['travel_delta']}u / -{rjr['travel_speedup_pct']}%); "
          f"{rjr['rj_sites']} RJ launch site(s), {rjr['rj_edges']} edges, "
          f"RJ-only floor {rjr['rj_only_floor_area_k']}k ({int(round(100 * rjr['rj_only_floor_share']))}%)")
    if res.get('plats'):
        print(f"   func_plat lifts modeled in base graph: {res['plats']}")
    if res.get('trains'):
        print(f"   func_train lifts modeled in base graph: {res['trains']}")
    print(f"   high-ground platforms (>=64u above LOS-visible lower floor): {hgc['platforms_total']} total "
          f"({hgc['walk_counterable']} walk-counterable, {hgc['rj_accelerated']} RJ-accelerated, "
          f"{hgc['rj_only']} RJ-only, {hgc['uncounterable']} uncounterable)")
    if hgc['walk_inversion_median_s'] is not None or hgc['rj_inversion_median_s'] is not None:
        rj_only_note = (f"; RJ-only platforms median {hgc['rj_only_inversion_median_s']}s"
                        if hgc.get('rj_only_inversion_median_s') is not None else '')
        print(f"   control-inversion median (walk-counterable): walk {hgc['walk_inversion_median_s']}s -> "
              f"RJ {hgc['rj_inversion_median_s']}s (median speedup {hgc['rj_speedup_median_s']}s){rj_only_note}")
    for p in hgc['platforms'][:8]:
        w_s = f"{p['walk_inversion_p50_s']:.2f}s" if p['walk_inversion_p50_s'] is not None else 'none'
        r_s = f"{p['rj_inversion_p50_s']:.2f}s" if p['rj_inversion_p50_s'] is not None else 'none'
        spd = f" (-{p['rj_speedup_s']:.2f}s / -{p['rj_speedup_pct']:.0f}%)" if p['rj_speedup_s'] is not None and p['rj_speedup_s'] > 0 else ''
        print(f"     ({p['x']}, {p['y']}, z={p['z']}) {p['area_k']}k [{p['counter_type']}]: "
              f"walk {w_s} -> RJ {r_s}{spd}; entries walk={p['walk_entries']} rj={p['rj_entries']}")


# ------------------------------------------------------------------ figure
def draw(res, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    D = res['_draw']
    nodes, F, R, RR = D['nodes'], np.array(D['F']), np.array(D['R']), np.array(D['RR'])
    top = np.full((D['ny'], D['nx']), np.nan)
    cnt = np.zeros((D['ny'], D['nx']), int)
    grey = np.zeros((D['ny'], D['nx']), bool)
    for n, (i, j, f) in enumerate(nodes):
        if R[n]:
            top[j, i] = f if np.isnan(top[j, i]) else max(top[j, i], f)
            cnt[j, i] += 1
        elif RR[n]:
            grey[j, i] = True
    FR = F[R]
    lo, hi = np.percentile(FR, 1), np.percentile(FR, 99)
    fig = plt.figure(figsize=(10, 5.2), facecolor='#18191b')
    ax = fig.add_axes([0.01, 0.02, 0.62, 0.86])
    ax.set_facecolor('#0d0d0e')
    g = np.where(grey & np.isnan(top), 1.0, np.nan)
    ax.imshow(g, origin='lower', cmap='gray', vmin=0, vmax=3, interpolation='nearest')
    ax.imshow(top, origin='lower', cmap='turbo', vmin=lo, vmax=hi, interpolation='nearest')
    jj, ii = np.nonzero(cnt >= 2)
    ax.scatter(ii, jj, s=0.6, c='white', marker='.', linewidths=0)
    for lab, n in D['keys']:
        i, j, _ = nodes[n]
        ax.text(i, j, lab, color='white', fontsize=6, ha='center', va='center', bbox=dict(boxstyle='round,pad=0.1', fc='black', ec='none', alpha=0.6))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"{res['map']}: highest floor per spot (colour = height); white dots = two floors stacked; grey = rocket-jump only",
                 color='w', fontsize=7.5, loc='left')
    bx = fig.add_axes([0.69, 0.12, 0.29, 0.74])
    bx.set_facecolor('#0d0d0e')
    rel = FR - FR.min()
    bins = np.arange(0, rel.max() + 33, 32)
    hgt, _ = np.histogram(rel, bins)
    bx.barh(bins[:-1] + 16, hgt * C * C / 1000, height=28, color=plt.cm.turbo(np.clip((bins[:-1] + FR.min() - lo) / max(1, hi - lo), 0, 1)))
    bx.set_xlabel('floor area (k sq units)', color='w', fontsize=8)
    bx.set_ylabel('height above lowest floor', color='w', fontsize=8)
    bx.tick_params(colors='w', labelsize=7)
    for s in bx.spines.values():
        s.set_color('#555')
    t = (f"levels {res['eff_levels']}  span {res['height_span']}\nstacked {int(100*res['stacked_share'])}%  overlooks {int(100*res['overlook_share'])}%\n"
         f"route height {res['route_vert_per_1000']}/1000u")
    bx.set_title(t, color='w', fontsize=8, loc='left')
    fig.savefig(out, dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Verticality profile and player-hull verification of compiled Quake BSPs.',
        allow_abbrev=False,
    )
    ap.add_argument('maps', nargs='+', help='Compiled BSP map file(s) (BSP29/BSP2/BSP2rmq or Q2 BSP38)')
    ap.add_argument('--check', action='store_true', help='Run player-hull connectivity, trap, passage, and item checks')
    ap.add_argument('--targets', action='store_true', help='Compare verticality metrics against classic QW or Q2 reference ranges')
    ap.add_argument('--ref', choices=VALID_REFS, default=None,
                    help='Reference pool for --targets: duel, large, q2duel, q2dm, or auto '
                         '(default: duel for QW, q2duel for Q2)')
    ap.add_argument('--min-passage', type=float, default=DEFAULT_MIN_PASSAGE,
                    help=f'Minimum effective passage width in units (default: {DEFAULT_MIN_PASSAGE})')
    ap.add_argument('--mode', choices=('arena', 'race', 'sp'), default='arena',
                    help='Verification mode: arena (default), race, or sp')
    ap.add_argument('--race-max-gap', type=float, default=DEFAULT_RACE_MAX_GAP,
                    help=f'Max clear-pit momentum gap in race mode (default: {DEFAULT_RACE_MAX_GAP})')
    ap.add_argument('--route-file', default=None, help='Explicit .route file for --mode race (single map)')
    ap.add_argument('--gravity', type=float, default=None, help='Override world gravity in --mode sp')
    ap.add_argument('--map-json', default=None, help='Explicit companion generator JSON path (single map)')
    ap.add_argument('--rj', action='store_true', help='Augment graph with player-box ceiling-checked rocket jumps')
    ap.add_argument('--double-jump', action='store_true',
                    help='Include optional Q2 step/crate double-jump edges in verticality graph (always off in --check)')
    ap.add_argument('--rj-max-z', type=float, default=None,
                    help=f'Max vertical RJ climb in units (default: game-calibrated, QW {DEFAULT_RJ_MAX_Z})')
    ap.add_argument('--rj-max-horiz', type=float, default=None,
                    help=f'Max horizontal RJ reach in units (default: game-calibrated, QW {DEFAULT_RJ_MAX_HORIZ})')
    ap.add_argument('--rj-time-cost', type=float, default=None,
                    help=f'Extra RJ setup/recovery time penalty in seconds (default: {DEFAULT_RJ_TIME_COST})')
    ap.add_argument('--rj-health-cost', type=float, default=None,
                    help=f'Self-damage HP per RJ (default: game-calibrated, QW {DEFAULT_RJ_HEALTH_COST})')
    ap.add_argument('--rj-health-weight', type=float, default=None,
                    help=f'Walk-equivalent distance units per HP spent (default: {DEFAULT_RJ_HEALTH_WEIGHT})')
    ap.add_argument('--json', dest='json_out', default=None, help='Write structured JSON report to path')
    ap.add_argument('--png', dest='png_out', default=None, help='Write height-map figure to explicit file path (single map)')
    ap.add_argument('--png-dir', dest='png_dir', default=None, help='Write per-map height-map figure(s) into directory')
    args = ap.parse_intermixed_args(argv)

    if args.png_out and args.png_dir:
        ap.error('--png and --png-dir are mutually exclusive')
    if args.png_out and len(args.maps) != 1:
        ap.error('--png supports a single input map; use --png-dir for multiple maps')
    if args.map_json is not None and len(args.maps) > 1:
        ap.error('--map-json cannot be used with multiple .bsp files '
                 '(omit --map-json to auto-load each sibling <stem>.json)')
    if args.route_file is not None and len(args.maps) > 1:
        ap.error('--route-file cannot be used with multiple .bsp files '
                 '(omit --route-file to auto-load each sibling <stem>.route)')

    allres = []
    for p in args.maps:
        nm = os.path.splitext(os.path.basename(p))[0]
        try:
            r = profile(
                p, nm, min_passage=args.min_passage, rj=args.rj,
                rj_max_z=args.rj_max_z, rj_max_horiz=args.rj_max_horiz,
                rj_time_cost=args.rj_time_cost,
                rj_health_cost=args.rj_health_cost, rj_health_weight=args.rj_health_weight,
                map_json=args.map_json, mode=args.mode, race_max_gap=args.race_max_gap,
                route_file=args.route_file, gravity=args.gravity,
                double_jump=args.double_jump,
            )
        except NotImplementedError as exc:
            print(f'error: {exc}', file=sys.stderr)
            return 2
        if args.png_out or args.png_dir:
            out_png = args.png_out or os.path.join(args.png_dir, nm + '.png')
            os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
            draw(r, out_png)
        r.pop('_draw')
        chk_data = r.pop('_check')
        if args.check:
            r['_check'] = chk_data
            check_report(r)
            r.pop('_check')
        if args.targets:
            targets(r, ref=args.ref)
            if args.rj:
                rj_report(r)
        elif args.rj and args.check:
            rj_report(r)
        else:
            print(json.dumps(r))
        allres.append(r)
    if args.json_out:
        with open(args.json_out, 'w', encoding='utf-8') as f:
            json.dump(allres, f, indent=1)
    return 0


numba_cache.bind_module_caches(globals())


if __name__ == '__main__':
    numba_cache.canonicalize_main_module(globals())
    sys.exit(main())
