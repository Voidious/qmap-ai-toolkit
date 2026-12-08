"""Verticality profile of a compiled Quake map (BSP29 / BSP2 / BSP2rmq or Quake 2 BSP38),
from its collision geometry alone, so any map can be measured the same way - ours and the classics.

    python3 vprofile.py map.bsp [more.bsp ...] [--targets] [--ref duel|large] [--check] [--min-passage 64]
                        [--mode arena|race] [--race-max-gap 256] [--route-file map.route]
                        [--map-json map.json]
                        [--rj] [--rj-max-z 240] [--rj-max-horiz 192] [--rj-time-cost 0.25] [--rj-health-cost 40] [--rj-health-weight 4.0]
                        [--json out.json] [--png-dir figs/]

--targets prints each measure against the reference range of classic QW maps (--ref duel, the default,
uses five compact duel/FFA classics; --ref large uses ten larger custom and 4v4 TDM classics);
--check reports cut-off spawns, one-way traps, narrow passages (where the player fits with less than
--min-passage effective width, default 64 = 32 spare on axial walls), blind pockets (floor with one way
in/out, no item/spawn, and depth > opening width), solid-trapped/wall-clipping items (hull-1
droptofloor/solid + hull-0 box footprint & floor support), push-pad landing misses (comparing each
simulated trigger_push landing against the destination in the companion JSON `pushes`, flagging misses
> 64u away or on another floor), blocked stairs (walking each flight in companion JSON `stairs` from
foot to top step and back, flagging no path or detours > 2x (length + 64)), diag_ramp head & foot
walk-continuity (hull-0 edge support across full walkable width plus walk-only foot <-> head graph
continuity on companion JSON `diag_ramps`, unless opted in with `gap_ok=True`), and unreachable items on
the map's REAL player hull:
the authority on connectivity (check.py's grid can't see angled brushes or a 32-wide body on a step edge).
--rj builds an RJ-augmented graph (hull-1 ceiling-checked rocket jumps up to --rj-max-z with configurable
time and health cost) alongside the walk+lift graph, reporting RJ travel/route deltas and high-ground
counterability (walk-only vs. RJ-only counters and control-inversion speed).
build.sh runs both on every build (VPROFILE=0 to skip). The figure (--png-dir) is a height map plus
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
Movement model: walk/step 18, standing jump-up 44, running gap jumps up to 128, drops, teleporters,
push pads (simulated), func_plat lifts (height / bbox travel & speed), and optional --rj rocket jumps.
Doors count as open; func_wall counts as solid.
"""
import heapq
import json
import math
import os
import sys
from collections import defaultdict, deque

import numpy as np
from numba import njit

import bsp as bspfile
import games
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
WALK_SPEED = _GAME.max_speed
GRAVITY = _GAME.gravity
MAX_VELOCITY = _GAME.max_velocity
PUSH_DEFAULT_SPEED = _GAME.push_default_speed


def _jump_arc_z(f0, f1, u):
    """Player feet Z along a QuakeWorld jump arc (v0=270, g=800) from f0 to f1 at fraction u in [0, 1]."""
    dz = f1 - f0
    disc = 270.0 * 270.0 - 1600.0 * dz
    t_tot = (270.0 + math.sqrt(disc if disc > 0.0 else 0.0)) / 800.0
    t = u * t_tot
    return f0 + 270.0 * t - 400.0 * t * t
DEFAULT_MIN_PASSAGE = 64.0
VALID_MODES = ('arena', 'race')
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
def _scan(roots, cplane, cchild, pn, pd, x0, y0, nx, ny, zlo, zhi):
    """standable player origins per column: solid just below, empty at the origin"""
    out = []
    K = int((zhi - zlo) / 4) + 2
    for i in range(nx):
        x = x0 + i * 16 + 8
        for j in range(ny):
            y = y0 + j * 16 + 8
            prev = True
            for k in range(K):
                z = zlo + k * 4
                s = _solid1(roots, cplane, cchild, pn, pd, x, y, z)
                if prev and not s:
                    a, b = z - 4.0, z
                    for _ in range(5):
                        m = 0.5 * (a + b)
                        if _solid1(roots, cplane, cchild, pn, pd, x, y, m):
                            a = m
                        else:
                            b = m
                    out.append((i, j, b))
                prev = s
    return out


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

    for e in B.ents:
        cl = e.get('classname', '')
        if cl in game.spawn_classes:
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
                          xy_ofs=0.0, is_water=None, step=None, hull_z=None):
    """Connect water-submerged floor nodes to adjacent ledges reachable by swimming up."""
    if is_water is None:
        is_water = lambda c: c == -3
    step_h = STEP if step is None else step
    hz = HULL_Z if hull_z is None else hull_z
    in_water = []
    for n, (i, j, f) in enumerate(nodes):
        x, y = x0 + i * C + 8 + xy_ofs, y0 + j * C + 8 + xy_ofs
        if is_water(LC(x, y, f + 8)) or is_water(LC(x, y, f + 32)):
            in_water.append(n)
    if not in_water:
        return 0
    added = 0
    D8 = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
    for n in in_water:
        i, j, f = nodes[n]
        x, y = x0 + i * C + 8 + xy_ofs, y0 + j * C + 8 + xy_ofs
        z_top = f + 8.0 if is_water(LC(x, y, f + 8)) else f + 32.0
        while z_top < f + 512.0 and is_water(LC(x, y, z_top)) and not S1(x, y, z_top + hz):
            z_top += 16.0
        for di, dj in D8:
            fl = colof.get((i + di, j + dj))
            if not fl:
                continue
            nx_, ny_ = x0 + (i + di) * C + 8 + xy_ofs, y0 + (j + dj) * C + 8 + xy_ofs
            for k, g in enumerate(fl):
                if f + step_h < g <= z_top + 32.0 and not S1(x, y, g + hz + 1.0) and not S1(nx_, ny_, g + hz + 1.0):
                    if di and dj and (S1(nx_, y, g + hz + 1.0) or S1(x, ny_, g + hz + 1.0)):
                        continue
                    m = nid[(i + di, j + dj, k)]
                    cost = C * math.hypot(di, dj) + (g - f) * 1.2
                    adj[n].append((m, cost, 'swim'))
                    added += 1
    return added


def build_floor_graph(bsp_or_path, max_gap=128.0, exclusive_tele=False):
    """Build the 16-unit player-hull walkable floor graph and spawn reachability from BSP29/BSP2/BSP2rmq or BSP38.

    Shared by profile() and downstream BSP analyzers (combatprofile.py, etc.) so movement rules
    (walk/step/jump/drop/gap/tele/pad/plat/swim) and reachable floor nodes stay identical across tools.
    When max_gap > 128 (e.g. --mode race), adds 'momentum_gap' edges up to max_gap units.
    When exclusive_tele is True (race mode), floor inside a trigger_teleport has only its teleport
    edge(s) as outgoing transitions so players cannot walk or jump across a reset zone.
    """
    B = bsp_or_path if isinstance(bsp_or_path, BSP) else BSP(str(bsp_or_path))
    if exclusive_tele and B.is_q2:
        raise NotImplementedError(
            'Race mode (--mode race / exclusive_tele) is not supported on Quake 2 BSP38 '
            '(KTX /race is Quake 1 / QuakeWorld only).'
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
    gravity = game.gravity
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
        S0 = lambda x, y, z: (LC(x, y, z) & trace.MASK_SOLID) != 0
        is_water = lambda c: (c & trace.CONTENTS_WATER) != 0
        is_hazard = lambda c: (c & (trace.CONTENTS_SLIME | trace.CONTENTS_LAVA)) != 0
        raw = tr.scan_floors(
            float(x0), float(y0), nx, ny, float(mn[2]) - 8.0, float(mx[2]) + 40.0,
            box=sbox, mask=trace.MASK_PLAYERSOLID,
        )
    else:
        roots = [int(m0['h'][1])]
        roots0 = [int(m0['h'][0])]
        for e in B.ents:
            if e.get('classname') == 'func_wall':
                mi = model_index(e)
                if mi and mi < len(B.models):
                    roots.append(int(B.models[mi]['h'][1]))
                    roots0.append(int(B.models[mi]['h'][0]))
        roots = np.array(roots, np.int64)
        roots0 = np.array(roots0, np.int64)
        xy_ofs = 0.0
        S1 = lambda x, y, z: _solid1(roots, B.cplane, B.cchild, B.pn, B.pd, x, y, z)
        root0 = int(m0['h'][0])
        LC = lambda x, y, z: _leaf(root0, B.nplane, B.nchild, B.lcont, B.pn, B.pd, x, y, z)
        S0 = lambda x, y, z: _solid0(roots0, B.nplane, B.nchild, B.lcont, B.pn, B.pd, x, y, z)
        is_water = lambda c: c == -3
        is_hazard = lambda c: c in (-4, -5)
        raw = _scan(roots, B.cplane, B.cchild, B.pn, B.pd, float(x0), float(y0), nx, ny, float(mn[2]) - 8, float(mx[2]) + 40)

    cols = defaultdict(list)
    feet_probe = hull_z - 4.0
    for i, j, oz in raw:
        x, y = x0 + i * C + 8 + xy_ofs, y0 + j * C + 8 + xy_ofs
        c = LC(x, y, oz - feet_probe)             # contents at the feet
        if is_hazard(c):                          # slime, lava: not floor
            continue
        cols[(i, j)].append(oz - hull_z)
    nodes = []
    nid = {}
    colof = {}
    for (i, j), fl in cols.items():
        sfl = sorted(fl)
        colof[(i, j)] = sfl
        for k, f in enumerate(sfl):
            nid[(i, j, k)] = len(nodes)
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

    def node_near(x, y, z):
        i, j = int((x - x0) // C), int((y - y0) // C)
        for di, dj in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)):
            n = floor_at(i + di, j + dj, z - hull_z + 12)
            if n is not None and z - hull_z - F[n] < 96:
                return n
        return None

    # --- edges
    adj = defaultdict(list)                # n -> [(m, cost, kind)]
    drops, jumps, graded = set(), set(), set()
    D8 = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
    max_gap_f = float(max_gap)
    race_gap_mode = exclusive_tele or max_gap_f > 128.0
    if race_gap_mode:
        # Hull-1 floor overhangs each 16u-aligned pit edge by 8u (16u total), so a pit of clear
        # width W has center-to-center distance h_dist = W - C, i.e. (s + 1) * C == W.
        max_s = max(0, int(math.floor(max_gap_f / C)) - 1)
    else:
        max_s = 8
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
                elif step < dz <= jump and not S1(x, y, f + hull_z + dz + 4) and not S1(nx_, ny_, g + hull_z):
                    m = nid[(i + di, j + dj, k)]
                    adj[n].append((m, h + 32, 'jump'))
                    jumps.add(n)
            # drop: walk off the edge at our height, fall to the first floor below
            if not S1(nx_, ny_, f + hull_z + 1):
                m = floor_at(i + di, j + dj, f)
                if m is not None and F[m] < f - step:
                    adj[n].append((m, h, 'drop'))
                    if F[m] < f - 40:
                        drops.add(n)
        # running gap jumps (2..8 cells <= 128u in arena mode; up to max_gap clear pit width in race mode)
        if exclusive_tele and n in race_tele_nodes:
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
                if m is None or F[m] < f - drop_lo:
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
                entered = False
                ok = True
                hit_block = False
                seen_hazard = False
                post_plain = 0
                for t in range(1, s):
                    mi, mj = i + di * t, j + dj * t
                    px, py = cxy_col(mi, mj)
                    if S1(px, py, f + hull_z + 24):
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
    # teleporters
    tele = 0
    tele_nodes = set()
    tele_vols = []
    dest_classes = game.teleporter_dests + (game.ctf_teleporter_dests if B.is_q2 else ())
    trig_classes = game.teleporter_triggers + (game.ctf_teleporter_triggers if B.is_q2 else ())
    dest = {
        e.get('targetname'): (origin(e), e.get('classname', ''))
        for e in B.ents
        if e.get('classname') in dest_classes and e.get('targetname')
    }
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
        tele += 1
        d = node_near(o[0], o[1], o[2])
        if d is None and B.is_q2:
            dspec = game.entities.get(dest_cl)
            dz_ofs = dspec.dest_z_offset if dspec is not None else 0.0
            if dz_ofs:
                d = node_near(o[0], o[1], o[2] + dz_ofs)
        if d is None:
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
    pads = 0
    PUSH = []
    for e in B.ents:
        if e.get('classname') != game.push_trigger or model_index(e) is None:
            continue
        pads += 1
        M = B.models[model_index(e)]
        sp_key = float(e.get('speed', push_default_speed))
        sp = sp_key * 10
        if 'angles' in e:
            p, yw, _ = [float(v) for v in e['angles'].split()]
        else:
            a = float(e.get('angle', 0))
            p, yw = (-90, 0) if a == -1 else (90, 0) if a == -2 else (0, a)
        pr, yr = math.radians(-p), math.radians(yw)
        PUSH.append((M, np.clip(np.array([math.cos(pr) * math.cos(yr), math.cos(pr) * math.sin(yr), math.sin(pr)]) * sp, -max_velocity, max_velocity), sp_key, (p, yw)))

    def in_push(pos):
        hit = None
        for M, v0, _sk, _ang in PUSH:
            if (M['mn'][0] - hull_half <= pos[0] <= M['mx'][0] + hull_half and M['mn'][1] - hull_half <= pos[1] <= M['mx'][1] + hull_half
                    and M['mn'][2] - hull_top <= pos[2] <= M['mx'][2] + hull_z):
                hit = v0
        return hit

    pad_specs = []
    for M, v0, sp_key, ang in PUSH:
        cx, cy = (M['mn'][0] + M['mx'][0]) / 2, (M['mn'][1] + M['mx'][1]) / 2
        src = [n for n, (i, j, f) in enumerate(nodes) if M['mn'][0] - 8 <= cxy(i, j)[0] <= M['mx'][0] + 8
               and M['mn'][1] - 8 <= cxy(i, j)[1] <= M['mx'][1] + 8 and M['mn'][2] - head <= f <= M['mx'][2]]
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
            continue
        pos = np.array([cx, cy, min(F[s] for s in src) + hull_z + 1], float)
        if B.is_q2 and S1(*pos):
            # Q2 counts a box flush with a wall as solid; the player rests 1/32 off it
            for ox_, oy_ in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                if not S1(pos[0] + ox_ * xy_ofs, pos[1] + oy_ * xy_ofs, pos[2]):
                    pos[0] += ox_ * xy_ofs
                    pos[1] += oy_ * xy_ofs
                    break
        v = v0.copy()
        land = None
        hit_solid = False
        for _ in range(600):
            pv = in_push(pos)
            if pv is not None:
                v = pv.copy()
            v[2] -= gravity * 0.01
            nxt = pos + v * 0.01
            if S1(*nxt):
                if v[2] < 0 and in_push(nxt) is None:
                    hit_solid = True
                    land = node_near(nxt[0], nxt[1], pos[2])
                    break
                if S1(pos[0], pos[1], nxt[2]):
                    v[2] = 0
                else:
                    v[0] = v[1] = 0
                continue
            pos = nxt
        if land is not None and land not in src:
            for s in src:
                adj[s].append((land, 64, 'pad'))
        if land is not None:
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
        pad_specs.append(dict(
            mn=(float(M['mn'][0]), float(M['mn'][1]), float(M['mn'][2])),
            mx=(float(M['mx'][0]), float(M['mx'][1]), float(M['mx'][2])),
            center=(float(cx), float(cy)),
            speed_key=sp_key,
            angles=ang,
            src=len(src),
            land=land,
            land_pos=land_pos,
            status=status,
        ))
    # func_plat lifts: parse submodel bounds (authored raised) + height / bbox travel & speed,
    # verify hull-1 shaft clearance and boarding/landing access, and add upward 'plat' edges.
    # On Q2 BSP38, func_plat lift edges are refused until Q2-12 lands.
    plats = 0
    plats_unsupported = 0
    plat_specs = []
    if B.is_q2:
        for e in B.ents:
            if e.get('classname') != 'func_plat':
                continue
            plats_unsupported += 1
            plat_specs.append(dict(
                model=model_index(e),
                unsupported=True,
                reason='func_plat lift edges are refused on BSP38 until Q2-12 lands',
            ))
    else:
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
            travel = h_raw if h_raw > 0 else (size_z - 8.0)
            if travel <= step:
                continue
            z_top = bz1
            z_low = z_top - travel
            try:
                speed = float(e.get('speed', 0) or 0)
            except ValueError:
                speed = 0.0
            if speed <= 0:
                speed = 150.0
            targetname = (e.get('targetname') or '').strip()
            if targetname:
                # In QuakeWorld plats.qc, a func_plat with targetname starts at the top
                # and waits to be triggered rather than spawning a free bottom lift trigger.
                plat_specs.append(dict(model=mi, z_low=round(z_low, 1), z_top=round(z_top, 1),
                                       travel=round(travel, 1), speed=speed, src=0, dst=0,
                                       blocked=False, triggered=True, targetname=targetname))
                continue
            cx, cy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
            rider_cands = [(cx, cy)]
            for px in (bx0 + 16.0, bx1 - 16.0, bx0, bx1, bx0 - 8.0, bx1 + 8.0):
                if bx0 - 8.0 <= px <= bx1 + 8.0:
                    rider_cands.append((px, cy))
            for py in (by0 + 16.0, by1 - 16.0, by0, by1, by0 - 8.0, by1 + 8.0):
                if by0 - 8.0 <= py <= by1 + 8.0:
                    rider_cands.append((cx, py))
            clear_cols = [
                (px, py) for px, py in rider_cands
                if _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, px, py, z_low + hull_z + 0.5, px, py, z_top + hull_z + 0.5)
            ]
            if not clear_cols:
                plat_specs.append(dict(model=mi, z_low=round(z_low, 1), z_top=round(z_top, 1),
                                       travel=round(travel, 1), speed=speed, src=0, dst=0,
                                       blocked=True, triggered=False))
                continue

            def _plat_box_nodes(pad_xy):
                i0 = max(0, int(math.floor((bx0 - pad_xy - x0) / C)))
                i1 = min(nx - 1, int(math.ceil((bx1 + pad_xy - x0) / C)))
                j0 = max(0, int(math.floor((by0 - pad_xy - y0) / C)))
                j1 = min(ny - 1, int(math.ceil((by1 + pad_xy - y0) / C)))
                out_n = []
                for gi in range(i0, i1 + 1):
                    for gj in range(j0, j1 + 1):
                        fl = colof.get((gi, gj))
                        if not fl:
                            continue
                        px_, py_ = cxy(gi, gj)
                        if bx0 - pad_xy <= px_ <= bx1 + pad_xy and by0 - pad_xy <= py_ <= by1 + pad_xy:
                            for k, f in enumerate(fl):
                                out_n.append((nid[(gi, gj, k)], px_, py_, f))
                return out_n

            src = []
            pit_lo = z_low - max(size_z, 32.0) - 8.0
            for n, sx, sy, f in _plat_box_nodes(36.0):
                inside = (bx0 - 4.0 <= sx <= bx1 + 4.0 and by0 - 4.0 <= sy <= by1 + 4.0)
                if inside:
                    if not (pit_lo <= f <= z_low + step):
                        continue
                else:
                    if not (z_low - step <= f <= z_low + step):
                        continue
                z_step = max(f, z_low) + hull_z + 1.0
                if not _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, sx, sy, f + hull_z + 0.5, sx, sy, z_step):
                    continue
                if any(_trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, sx, sy, z_step, rx, ry, z_step)
                       for rx, ry in clear_cols):
                    src.append((n, sx, sy))

            dst = []
            for pad_xy in (36.0, 64.0):
                for n, dx_, dy_, f in _plat_box_nodes(pad_xy):
                    if f < z_low + step + 1.0 or not (z_top - 40.0 <= f <= z_top + step):
                        continue
                    z_exit = max(z_top, f) + hull_z + 1.0
                    if not _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, dx_, dy_, z_exit, dx_, dy_, f + hull_z + 0.5):
                        continue
                    if any(_trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, rx, ry, z_top + hull_z + 0.5, rx, ry, z_exit)
                           and _trace_clear1(roots, B.cplane, B.cchild, B.pn, B.pd, rx, ry, z_exit, dx_, dy_, z_exit)
                           for rx, ry in clear_cols):
                        dst.append((n, dx_, dy_))
                if dst:
                    break

            if src and dst:
                ride_cost = travel * (walk_speed / speed)
                for s_n, sx, sy in src:
                    for d_n, dx_, dy_ in dst:
                        if s_n != d_n:
                            adj[s_n].append((d_n, math.hypot(dx_ - sx, dy_ - sy) + ride_cost, 'plat'))
                plats += 1
            plat_specs.append(dict(model=mi, z_low=round(z_low, 1), z_top=round(z_top, 1),
                                   travel=round(travel, 1), speed=speed,
                                   src=len(src), dst=len(dst), blocked=False, triggered=False))
    # water swim-up edges (Q1 CONTENTS_WATER == -3 / Q2 CONTENTS_WATER bit)
    swim_edges = _add_water_swim_edges(
        adj, nodes, x0, y0, colof, nid, S1, LC,
        xy_ofs=xy_ofs, is_water=is_water, step=step, hull_z=hull_z,
    )
    if exclusive_tele and tele_nodes:
        for n in tele_nodes:
            adj[n] = [edge for edge in adj[n] if edge[2] == 'tele']
    # spawns
    spn = []
    for e in B.ents:
        if e.get('classname') in game.spawn_classes:
            o = origin(e)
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
        roots=roots, roots0=roots0, root0=root0, S1=S1, S0=S0, LC=LC, xy_ofs=xy_ofs,
        x0=x0, y0=y0, nx=nx, ny=ny,
        nodes=nodes, nid=nid, colof=colof, N=N, F=F,
        cxy=cxy, floor_at=floor_at, node_near=node_near,
        adj=adj, drops=drops, jumps=jumps, graded=graded,
        tele=tele, tele_nodes=tele_nodes, tele_vols=tele_vols, exclusive_tele=exclusive_tele,
        pads=pads, pad_specs=pad_specs,
        plats=plats, plat_specs=plat_specs, plats_unsupported=plats_unsupported,
        swim_edges=swim_edges,
        spn=spn, bfs=bfs, R=R, D8=D8,
    )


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


def build_rj_graph(G, *, rj_max_z=DEFAULT_RJ_MAX_Z, rj_max_horiz=DEFAULT_RJ_MAX_HORIZ,
                   rj_time_cost=DEFAULT_RJ_TIME_COST, rj_health_cost=DEFAULT_RJ_HEALTH_COST,
                   rj_health_weight=DEFAULT_RJ_HEALTH_WEIGHT):
    """Augment a floor graph G with hull-1 ceiling-checked rocket-jump climb edges.

    Returns a dict with:
      adjacency_rj: merged adjacency (walk+step+jump+drop+gap+tele+pad+plat + 'rj' edges)
      rj_edges: list of (u, v, cost)
      rj_launch_nodes: set of launch node indices
      R_rj: boolean reachability mask from spawns on adjacency_rj
      rj_config: dict of RJ parameters used
    """
    if G['bsp'].is_q2:
        raise NotImplementedError(
            'Rocket-jump routing (--rj) is not supported on Quake 2 BSP38 yet (planned for Q2-12).'
        )
    if rj_max_z <= JUMP or rj_max_horiz <= 0 or rj_time_cost < 0 or rj_health_cost < 0 or rj_health_weight < 0:
        raise ValueError('invalid RJ routing parameters')
    B = G['bsp']
    nodes = G['nodes']
    N = G['N']
    x0, y0, nx, ny = G['x0'], G['y0'], G['nx'], G['ny']
    adj_rj = defaultdict(list)
    for u, edges in G['adj'].items():
        adj_rj[u] = list(edges)

    if N == 0:
        return dict(
            adjacency_rj=adj_rj, rj_edges=[], rj_launch_nodes=set(),
            R_rj=np.zeros(0, bool),
            rj_config=dict(max_z=float(rj_max_z), max_horiz=float(rj_max_horiz),
                           time_cost_s=float(rj_time_cost), health_cost=float(rj_health_cost),
                           health_weight=float(rj_health_weight)),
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
        float(rj_max_z), float(rj_max_horiz),
        float(rj_time_cost), float(rj_health_cost), float(rj_health_weight),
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
        rj_config=dict(
            max_z=float(rj_max_z),
            max_horiz=float(rj_max_horiz),
            time_cost_s=float(rj_time_cost),
            health_cost=float(rj_health_cost),
            health_weight=float(rj_health_weight),
        ),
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

        # Restrict lower ground to nodes with hull-0 eye<->body LOS to the platform
        keep = _filter_los_lower_nodes(
            G['roots0'], B.nplane, B.nchild, B.lcont, B.pn, B.pd,
            all_pts[cand_idx], rep_pts, max_los_r2, float(EYE), float(BODY),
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

        w_p50 = float(np.median(w_costs)) / WALK_SPEED if w_costs else None
        w_min = float(min(w_costs)) / WALK_SPEED if w_costs else None
        if r_costs_paired:
            r_p50 = float(np.median(r_costs_paired)) / WALK_SPEED
            r_min = float(min(r_costs_paired)) / WALK_SPEED
        elif r_costs_all:
            r_p50 = float(np.median(r_costs_all)) / WALK_SPEED
            r_min = float(min(r_costs_all)) / WALK_SPEED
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
                if u not in comp_set and F[u] <= pz - JUMP:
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
                (tr_inst.point_contents((cx + dx, cy + dy, floor_z - 2.0)) & trace.MASK_SOLID) != 0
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


def _check_push_pads(pad_specs, json_pushes, max_xy=PAD_MISS_XY, max_z=PAD_MISS_Z):
    """Compare each push pad's simulated landing against the intended destination in JSON `pushes`.

    Returns (misses, checked_count). A miss is reported when:
      - no BSP trigger_push matches the JSON pad box,
      - the simulated launch had no walkable landing,
      - the landing is more than `max_xy` (64u) away horizontally, or
      - the landing floor differs from intended `dz` by more than `max_z` (18u = STEP).
    """
    if not json_pushes:
        return [], 0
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
            if dxy <= 32.0 and dz0 <= 32.0:
                key = (dxy, dz0)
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
        if spec['land_pos'] is None:
            status = spec.get('status')
            if status == 'no_source_floor':
                reason = 'no walkable floor on pad'
            elif status == 'no_landing_floor':
                reason = 'simulated launch did not land on walkable floor'
            else:
                reason = 'simulated launch did not land within 6s'
            misses.append(dict(
                pad_center=pad_center,
                intended=intended,
                landed=None,
                dist_xy=None,
                dz=None,
                speed_key=spec['speed_key'],
                reason=reason,
            ))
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
    return misses, checked


def profile(path, name=None, with_navigation=False, min_passage=DEFAULT_MIN_PASSAGE,
            rj=False, rj_max_z=DEFAULT_RJ_MAX_Z, rj_max_horiz=DEFAULT_RJ_MAX_HORIZ,
            rj_time_cost=DEFAULT_RJ_TIME_COST, rj_health_cost=DEFAULT_RJ_HEALTH_COST,
            rj_health_weight=DEFAULT_RJ_HEALTH_WEIGHT, map_json=None,
            mode='arena', race_max_gap=DEFAULT_RACE_MAX_GAP, route_file=None):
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
    if rj and B0.is_q2:
        raise NotImplementedError(
            'Rocket-jump routing (--rj) is not supported on Quake 2 BSP38 yet (planned for Q2-12).'
        )
    G = build_floor_graph(
        B0,
        max_gap=(race_max_gap if mode == 'race' else 128.0),
        exclusive_tele=(mode == 'race'),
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
    name = name or os.path.splitext(os.path.basename(path))[0]
    roots, roots0, root0 = G['roots'], G['roots0'], G['root0']
    x0, y0, nx, ny = G['x0'], G['y0'], G['nx'], G['ny']
    nodes, nid, colof, N, F = G['nodes'], G['nid'], G['colof'], G['N'], G['F']
    cxy, node_near = G['cxy'], G['node_near']
    adj, drops, jumps, graded = G['adj'], G['drops'], G['jumps'], G['graded']
    tele, pads, plats = G['tele'], G['pads'], G['plats']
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
        def _rj_tag(n):              # legacy skill-floor tag when --rj is off
            i, j, f = nodes[n]
            out = []
            for di in range(-12, 13):
                for dj in range(-12, 13):
                    if di * di + dj * dj > 144:
                        continue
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
    fwd = {n: [m for m, _, _ in adj[n]] for n in range(N)}
    rev = defaultdict(list)
    for n in range(N):
        for m in fwd[n]:
            rev[m].append(n)
    spawn_ents = [e for e in B.ents if e.get('classname') in game.spawn_classes]
    sp_nodes = [(origin(e), node_near(*origin(e)[:3])) for e in spawn_ents]
    reach_of = {n: bfs1(n, fwd) for _, n in sp_nodes if n is not None}
    items_clipped, items_notes = _check_items_solid(B, roots, roots0)
    json_pushes = map_data.get('pushes') if (map_data and isinstance(map_data.get('pushes'), list)) else None
    json_stairs = map_data.get('stairs') if (map_data and isinstance(map_data.get('stairs'), list)) else None
    json_diag_ramps = map_data.get('diag_ramps') if (map_data and isinstance(map_data.get('diag_ramps'), list)) else None
    pad_misses, pads_checked = _check_push_pads(G['pad_specs'], json_pushes, max_z=float(step))
    blocked_stairs, stairs_checked = _check_stairs(G, json_stairs)
    diag_ramp_issues, diag_ramps_checked = _check_diag_ramps(G, json_diag_ramps)
    chk = dict(
        mode=mode,
        bsp_format=B.bsp_format,
        race_max_gap=float(race_max_gap) if mode == 'race' else 128.0,
        spawns_off_floor=[tuple(int(v) for v in o) for o, n in sp_nodes if n is None],
        spawn_pairs_cut=[],
        trapped=[],
        race_routes=[],
        race_problems=[],
        race_teleporter_issues=[],
        items_unreached=[],
        items_clipped=items_clipped,
        items_notes=items_notes,
        pad_misses=pad_misses,
        pads_checked=pads_checked,
        blocked_stairs=blocked_stairs,
        stairs_checked=stairs_checked,
        diag_ramp_issues=diag_ramp_issues,
        diag_ramps_checked=diag_ramps_checked,
        narrow_passages=[],
        pockets=[],
        min_passage=float(min_passage),
    )
    if B.is_q2:
        chk['plats_unsupported'] = G['plats_unsupported']
    extra_poi_nodes = set()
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
    if reach_of or (mode == 'race' and np.any(R)):
        if mode != 'race':
            back_of = {n: bfs1(n, rev) for n in reach_of}  # every spot from which that spawn can be reached
            main = max(reach_of, key=lambda n: (reach_of[n] & back_of[n]).sum())   # spawn in the biggest two-way area
            back = back_of[main]
            for o, n in sp_nodes:
                if n is not None and not (reach_of[main][n] and back[n]):
                    chk['spawn_pairs_cut'].append(tuple(int(v) for v in o))
        trapped = [n for n in np.nonzero(R & ~back)[0]]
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
                n = node_near(cx, cy, iz)
                if n is None or not R[n]:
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
        chk['pockets'] = _bsp_pockets(B, nodes, R, adj, x0, y0, extra_poi_nodes=extra_poi_nodes)

    # --- metrics on reachable floor
    reach = np.nonzero(R)[0]
    A = len(reach) * C * C
    colsR = defaultdict(list)
    for n in reach:
        i, j, f = nodes[n]
        colsR[(i, j)].append(f)
    foot = len(colsR) * C * C
    stacked = sum(1 for fl in colsR.values() if max(fl) - min(fl) >= 64) * C * C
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
        over = np.zeros(len(smp), bool)
        vis_all = vis_x = 0
        for a in range(len(smp)):
            d = np.hypot(P[:, 0] - P[a, 0], P[:, 1] - P[a, 1])
            cand = np.nonzero((d <= 1200) & (d > 0))[0]
            for b in cand:
                if _los(root0, B.nplane, B.nchild, B.lcont, B.pn, B.pd, P[a, 0], P[a, 1], P[a, 2] + eye, P[b, 0], P[b, 1], P[b, 2] + body):
                    vis_all += 1
                    dz = P[b, 2] - P[a, 2]
                    if abs(dz) >= 64:
                        vis_x += 1
                    if dz <= -64:
                        over[a] = True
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
    # v3.3: SIZE as players feel it - walking distance between random spots on reachable floor
    # (floor area alone overrates vertical maps: stacked floor adds area, not distance)
    rs = np.random.default_rng(7)
    smp_t = rs.choice(reach, min(60, len(reach)), replace=False) if len(reach) else []
    dd = []
    walk_pairs_map = {}
    for a_ in smp_t:
        dist_, _ = dijk(int(a_))
        for b_ in smp_t:
            if int(b_) != int(a_) and int(b_) in dist_:
                dd.append(dist_[int(b_)])
                walk_pairs_map[(int(a_), int(b_))] = dist_[int(b_)]
    travel_med = float(np.median(dd)) if dd else 0.0
    travel_p90 = float(np.percentile(dd, 90)) if dd else 0.0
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
        stacking=round(A / foot, 2) if foot else 0.0, stacked_share=round(stacked / foot, 2) if foot else 0.0,
        height_span=round(span), height_full=height_full,
        eff_levels=round(eff_levels, 2), dominant_level=dom_share,
        graded_share=round(float(np.mean([n in graded for n in reach])), 2) if len(reach) else 0.0,
        sloped_floor_faces=round(sl / fa, 2) if fa else 0, angled_walls=round(ang / wa, 2) if wa else 0,
        overlook_share=round(float(over.mean()), 2) if len(over) else 0.0, cross_level_sight=round(vis_x / vis_all, 2) if vis_all else 0,
        stair_runs=runs, drop_sites=groups(drops), jump_sites=groups(jumps), teleporters=tele, pads=pads, plats=plats,
        route_vert_per_1000=round(1000 * vchg / hlen) if hlen else 0, route_level_pairs=round(lvl_pairs / pairs, 2) if pairs else 0,
        item_height_spread=round(float(np.std(item_h)) / span, 2) if span else 0, key_items=len(keys),
        skill_floor_share=round(float((RR & ~R).sum() / max(1, RR.sum())), 3),
        unreached_share=round(float((~RR).sum() / N), 3) if N else 0.0,
        travel_median=round(travel_med), travel_p90=round(travel_p90),
    )
    if B.is_q2:
        res['game'] = game.name
    if rj_bundle is not None:
        adj_rj = rj_bundle['adjacency_rj']
        dijk_rj = lambda s: _dijkstra(adj_rj, s)
        rj_vchg = rj_hlen = 0.0
        rj_lvl_pairs = rj_pairs = 0
        rj_keys = []
        for e in B.ents:
            cl = e.get('classname')
            lab = ITEMS.get(cl) or ('MH' if cl == 'item_health' and int(e.get('spawnflags', 0)) & 2 else None)
            if lab:
                o = origin(e)
                cx, cy = _item_center_xy(cl, o)
                n = node_near(cx, cy, _item_hull1_z(cl, o))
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
        dd_rj_paired = []
        travel_pairs_unlocked = 0
        for a_ in smp_t:
            dist_r, _ = dijk_rj(int(a_))
            for b_ in smp_t:
                ia, ib = int(a_), int(b_)
                if ib == ia or ib not in dist_r:
                    continue
                if (ia, ib) in walk_pairs_map:
                    dd_rj_paired.append(dist_r[ib])
                else:
                    travel_pairs_unlocked += 1
        rj_travel_med = float(np.median(dd_rj_paired)) if dd_rj_paired else 0.0
        rj_travel_p90 = float(np.percentile(dd_rj_paired, 90)) if dd_rj_paired else 0.0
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
                   swim_edges=G['swim_edges'])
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
    'overlook_share':      (0.46, 0.62, 'up',   'floor that can see floor >= 64 below it'),
    'cross_level_sight':   (0.31, 0.42, 'up',   'of what you can see, share >= 64 above or below'),
    'route_vert_per_1000': (251, 551,   'up',   'height changed per 1000 units, item to item'),
    'route_level_pairs':   (0.89, 0.96, 'up',   'item pairs whose route changes level'),
    'angled_walls':        (0.03, 0.22, 'up',   'wall area that is not axis-aligned'),
    'teleporters':         (2, 5,       'up',   'teleporters'),
}

# The range of ten well-regarded larger QW maps: six custom multi-player classics (skull, bravado,
# spinev2, ultrav, schloss, cmt4) plus four canonical 4v4 TDM classics (dm3, e2m2tdm, cmt3, e1m2),
# measured with this tool in Nov 2026 (see gallery/profiles/large_refs.json).
REFERENCE_LARGE = {
    'stacked_share':       (0.07, 0.26, 'up',   'floor with another floor directly over or under it'),
    'eff_levels':          (4.30, 8.98, 'up',   'effective number of levels (64-unit bands)'),
    'dominant_level':      (0.22, 0.37, 'down', 'share of floor on the single biggest level'),
    'overlook_share':      (0.25, 0.66, 'up',   'floor that can see floor >= 64 below it'),
    'cross_level_sight':   (0.16, 0.47, 'up',   'of what you can see, share >= 64 above or below'),
    'route_vert_per_1000': (122, 254,   'up',   'height changed per 1000 units, item to item'),
    'route_level_pairs':   (0.75, 0.98, 'up',   'item pairs whose route changes level'),
    'angled_walls':        (0.03, 0.30, 'up',   'wall area that is not axis-aligned'),
    'teleporters':         (2, 7,       'up',   'teleporters'),
}


# v3.3: SIZE BY TRAVEL - median and 90th-percentile walking distance between random spots (teleporters,
# pads, lifts and drops included). Floor area overrates vertical maps; travel is what players feel. Measured
# Nov 2026 on maps with a known player count (see GUIDE, 'Sizing a map'):
SIZE_BANDS = [   # (travel median up to, label)
    (950,  'duel / FFA 2-6; Clan Arena 4-10 (like helix, relay, naked3, skull, aerowalk)'),
    (1160, 'duel / FFA 4-8; Clan Arena 6-12 (like bravado, spinev2, dm6, lyceum, ztndm3)'),
    (1400, 'Clan Arena / TDM 8-12+ (like agora, vigil, ultrav)'),
    (10 ** 9, 'large 4v4 TDM or CTF (like schloss, cmt4, dm3, e2m2tdm, cmt3, e1m2, bastion, strata, circuit)'),
]


def size_line(res):
    label = next(l for t, l in SIZE_BANDS if res['travel_median'] <= t)
    return (f"   size: travel median {res['travel_median']}, 90% {res['travel_p90']} units "
            f"(floor {res['floor_area_k']}k sq units) -> {label}")


def targets(res, ref='duel'):
    """Print each measure against the reference range: ok / LOW / HIGH.
    ref='duel' compares against the five compact QW classics; ref='large' compares against
    the ten larger custom and 4v4 TDM classics. On Quake 2 BSP38, reports that Q2 reference
    targets are not available until Q2-11 lands."""
    if ref == 'large':
        table, label = REFERENCE_LARGE, 'ten larger QW classics'
    elif ref == 'duel':
        table, label = REFERENCE, 'five compact QW classics'
    else:
        raise ValueError(f"unknown --ref {ref!r} (expected 'duel' or 'large')")
    if res.get('game') == 'q2':
        print(f"verticality profile of {res['map']}: Quake 2 --targets benchmark is not available yet (planned for Q2-11).")
        return
    print(f"verticality profile of {res['map']} (reference range from {label}):")
    print(size_line(res))
    for k, (lo, hi, way, desc) in table.items():
        v = res[k]
        verdict = 'ok' if lo <= v <= hi else ('LOW' if v < lo else 'HIGH')
        if verdict == 'HIGH' and way == 'up' or verdict == 'LOW' and way == 'down':
            verdict = 'ok+'                    # past the range in the good direction
        print(f'   {k:20s} {str(v):>6s}   ref {lo}-{hi:<6}  {verdict:4s}  {desc}')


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
    else:
        print(f"player-hull check of {res['map']} (real collision, {dims} player, no rocket jumps):")
    for o in c['spawns_off_floor']:
        bad = True
        print(f'   SPAWN {o} is not standing on reachable floor')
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
    else:
        for o in c['spawn_pairs_cut']:
            bad = True
            print(f'   SPAWN {o} is cut off: it cannot reach the main area, or the main area cannot reach it')
    for area, x, y, zlo, zhi in c['trapped']:
        bad = True
        if mode == 'race' and c.get('race_routes'):
            print(f'   TRAP: {area} sq units of floor near ({x}, {y}) at z {zlo}..{zhi}: no path to course finish or reset teleporter')
        else:
            print(f'   TRAP: {area} sq units of floor near ({x}, {y}) at z {zlo}..{zhi}: you can get in but not back out')
    for np_ in c.get('narrow_passages', []):
        bad = True
        print(f"   NARROW PASSAGE (< {mp:g}): {np_['effective_width']:g}u eff / {np_['physical_width']:g}u gap "
              f"({np_['spare']:g}u spare) at ({np_['x']}, {np_['y']}, {np_['z']}) "
              f"between {np_['solid1']} and {np_['solid2']}")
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
        bad = True
        px_, py_, pz_ = pm['pad_center']
        dx_, dy_, dz_ = pm['intended']
        sk = f"; trigger_push speed={pm['speed_key']:g}" if pm.get('speed_key') is not None else ''
        if pm['landed'] is not None:
            lx_, ly_, lf_ = pm['landed']
            print(f"   PUSH PAD at ({px_:g}, {py_:g}, {pz_:g}): landed at ({lx_:g}, {ly_:g}, {lf_:g}), "
                  f"intended ({dx_:g}, {dy_:g}, {dz_:g}) ({pm['reason']}{sk})")
        else:
            print(f"   PUSH PAD at ({px_:g}, {py_:g}, {pz_:g}): no landing, "
                  f"intended ({dx_:g}, {dy_:g}, {dz_:g}) ({pm['reason']}{sk})")
    blocked_stairs = c.get('blocked_stairs', [])
    if blocked_stairs:
        bad = True
        print(f'   BLOCKED STAIRS ({len(blocked_stairs)}):')
        for st in blocked_stairs:
            r = st['rect']
            dir_s = ('-' if st['rev'] else '+') + st['axis']
            print(f"     - ({r[0]:g}, {r[1]:g})..({r[2]:g}, {r[3]:g}) {dir_s} z={st['z_from']:g}->{st['z_to']:g} "
                  f"(len {st['length']:g}u, run {st['run']:g}u): {st['reason']}")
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
    n_plats_unsup = c.get('plats_unsupported', 0)
    if n_plats_unsup:
        noun = 'entity' if n_plats_unsup == 1 else 'entities'
        print(f'   note: func_plat lift edges are refused on BSP38 until Q2-12 lands '
              f'({n_plats_unsup} func_plat {noun} skipped)')
    if not bad:
        extras = []
        if c.get('pads_checked'):
            extras.append('push pads on target')
        if c.get('stairs_checked'):
            extras.append('stairs walkable')
        if c.get('diag_ramps_checked'):
            extras.append('diag ramps continuous')
        suffix = ('; ' + '; '.join(extras)) if extras else ''
        if mode == 'race':
            print(f'   race course checks clear; no traps; no narrow passages (< {mp:g}); no blind pockets; every item reachable and clear of solid{suffix}')
        else:
            print(f'   every spawn reaches every other; no traps; no narrow passages (< {mp:g}); no blind pockets; every item reachable and clear of solid{suffix}')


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


if __name__ == '__main__':
    args = sys.argv[1:]
    js = args[args.index('--json') + 1] if '--json' in args else None
    mj = args[args.index('--map-json') + 1] if '--map-json' in args else None
    pd_ = args[args.index('--png-dir') + 1] if '--png-dir' in args else None
    mp = float(args[args.index('--min-passage') + 1]) if '--min-passage' in args else DEFAULT_MIN_PASSAGE
    ref = args[args.index('--ref') + 1] if '--ref' in args else 'duel'
    mode = args[args.index('--mode') + 1] if '--mode' in args else 'arena'
    race_max_gap = float(args[args.index('--race-max-gap') + 1]) if '--race-max-gap' in args else DEFAULT_RACE_MAX_GAP
    route_file = args[args.index('--route-file') + 1] if '--route-file' in args else None
    use_rj = '--rj' in args
    rj_max_z = float(args[args.index('--rj-max-z') + 1]) if '--rj-max-z' in args else DEFAULT_RJ_MAX_Z
    rj_max_horiz = float(args[args.index('--rj-max-horiz') + 1]) if '--rj-max-horiz' in args else DEFAULT_RJ_MAX_HORIZ
    rj_time_cost = float(args[args.index('--rj-time-cost') + 1]) if '--rj-time-cost' in args else DEFAULT_RJ_TIME_COST
    rj_health_cost = float(args[args.index('--rj-health-cost') + 1]) if '--rj-health-cost' in args else DEFAULT_RJ_HEALTH_COST
    rj_health_weight = float(args[args.index('--rj-health-weight') + 1]) if '--rj-health-weight' in args else DEFAULT_RJ_HEALTH_WEIGHT
    paths = [a for a in args if a.endswith('.bsp')]
    if mj is not None and len(paths) > 1:
        print('error: --map-json cannot be used with multiple .bsp files '
              '(omit --map-json to auto-load each sibling <stem>.json)', file=sys.stderr)
        sys.exit(2)
    if route_file is not None and len(paths) > 1:
        print('error: --route-file cannot be used with multiple .bsp files '
              '(omit --route-file to auto-load each sibling <stem>.route)', file=sys.stderr)
        sys.exit(2)
    allres = []
    for p in paths:
        nm = os.path.splitext(os.path.basename(p))[0]
        try:
            r = profile(
                p, nm, min_passage=mp, rj=use_rj,
                rj_max_z=rj_max_z, rj_max_horiz=rj_max_horiz,
                rj_time_cost=rj_time_cost,
                rj_health_cost=rj_health_cost, rj_health_weight=rj_health_weight,
                map_json=mj, mode=mode, race_max_gap=race_max_gap, route_file=route_file,
            )
        except NotImplementedError as exc:
            print(f'error: {exc}', file=sys.stderr)
            sys.exit(2)
        if pd_:
            os.makedirs(pd_, exist_ok=True)
            draw(r, os.path.join(pd_, nm + '.png'))
        r.pop('_draw')
        chk_data = r.pop('_check')
        if '--check' in args:
            r['_check'] = chk_data
            check_report(r)
            r.pop('_check')
        elif chk_data.get('plats_unsupported'):
            n_plats_unsup = chk_data['plats_unsupported']
            noun = 'entity' if n_plats_unsup == 1 else 'entities'
            print(f'note: func_plat lift edges are refused on BSP38 until Q2-12 lands '
                  f'({n_plats_unsup} func_plat {noun} skipped)', file=sys.stderr)
        if '--targets' in args:
            targets(r, ref=ref)
            if use_rj:
                rj_report(r)
        elif use_rj and '--check' in args:
            rj_report(r)
        else:
            print(json.dumps(r))
        allres.append(r)
    if js:
        json.dump(allres, open(js, 'w'), indent=1)
