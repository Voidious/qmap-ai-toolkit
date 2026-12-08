"""Gameplay and layout checks on the generator's column grid and prism list.

- every spawn stands on floor with player clearance, spacing, and mutual sightlines
- walking/jumping/swimming/teleport/push graph: every spawn reaches every other
- liquid volumes (`liquids`): `*lava*`/`*slime*` excluded from walkable floor and spawns; `*water*` adds swim-out edges and is excluded from spawn placement
- unreached floor at all heights (excluding hook-only perches)
- item floor margins, reachability, overlaps, and hook-only perches
- one-way traps: reachable floor with no walk/jump route back to spawns
- blind pockets: reachable floor with one way in/out, no item or spawn, and depth > opening width
- floating structural solids: mat=None or pillar components with an exposed air bottom neither grounded nor bridged to a wall
- stair/ramp foot clearance, diag_ramp head & foot walk-continuity, stair walkability (hull-footprint step checks), and 16-unit player-blocking slots
- prism separation: distance from every prism() footprint to other prisms, fill() rects, and walls (< 64)
- runtime mechanics: conservative swept storage, rider headroom, button stances, teleporter recess enclosure and gate backing walls, and teleporter landings, exit runways and ledge-drop margins
- race mode (`--mode race [--race-max-gap 256]`): directed start -> checkpoint -> finish route reachability, clustered start spawns, momentum gaps, relaxed one-way drops with dead-pit trap detection, reset-teleporter validation, blind-pocket route POIs, and QuakeWorld +/-4096 network coordinate notices
"""
import heapq
import itertools
import json
import math
import os
import sys
from collections import Counter, deque

# Scripts such as examples/ctf_circuit/routes.py exec() check.py from outside qmap/ without
# qmap/ on sys.path. Keep a QW-only fallback for those standalone callers; Q2 mode requires
# games.py to be importable.
try:
    import games as _games
except ImportError:
    _games = None

_GAME = _games.QW if _games is not None else None
STEP = _GAME.step_height if _GAME is not None else 18
HEAD = int(_GAME.standing_height) if _GAME is not None else 56
Q2_SPAWN_Z_OFFSET = 10     # Q2 PutClientInServer (+9+1) & misc_teleporter_dest (+10) place player 10u above floor
ITEM_HALF = int(_GAME.pickup_box.width // 2) if _GAME is not None else 16
KEY_ITEM_LABELS = _GAME.check_key_labels if _GAME is not None else frozenset({'RA', 'YA', 'MH', 'QUAD'})
DEFAULT_MIN_PRISM_SEP = 64
VALID_MODES = ('arena', 'race')
DEFAULT_RACE_MAX_GAP = 256         # horizontal bhop/pre-strafe gap allowance in --mode race
QW_COORD_LIMIT = 4096              # standard QuakeWorld 16-bit (1/8u) network coordinate limit (+/-4096)
KTX_MAX_ROUTES = 20                # KTX MAX_ROUTES (include/g_consts.h)
KTX_MAX_ROUTE_NODES = 20           # KTX MAX_ROUTE_NODES (start + checkpoints + finish)
KTX_WEAPON_MODES = ('no', 'allowed', '2s')
KTX_FALSESTART_MODES = ('no', 'yes')
RACE_WALK_SPEED = 320.0
RACE_BHOP_SPEED = 550.0


def _jump_arc_z(f0, f1, u):
    """Player feet Z along a QuakeWorld jump arc (v0=270, g=800) from f0 to f1 at fraction u in [0, 1]."""
    dz = f1 - f0
    disc = 270.0 * 270.0 - 1600.0 * dz
    t_tot = (270.0 + math.sqrt(disc if disc > 0.0 else 0.0)) / 800.0
    t = u * t_tot
    return f0 + 270.0 * t - 400.0 * t * t
TELE_RUNWAY_DIST = 96      # forward exit center travel (112u front edge) clear of walls/drops under 300 u/s kick
TELE_RUNWAY_DROP = 48      # floor drop depth flagged along the forward exit runway
TELE_NEAR_DROP = 64        # drop depth flagged when unblocked within TELE_NEAR_MARGIN of exit bbox
TELE_NEAR_MARGIN = 48      # minimum clearance from exit 32x32 bbox to an unblocked >=64u drop
STRUCTURAL_MATS = frozenset({None, 'pillar', 'pbase', 'pcap'})
NON_SUPPORT_MATS = frozenset({'sky', 'lamp'})   # non-load-bearing grid markers (open sky / ceiling lamp boxes)
MIN_CEIL_HANG_DEPTH = 64                        # shallow (<64u) mat=None drops flush to a solid ceiling are decorative coffers

_Q2_EXCLUSIVE_ITEMS = frozenset({
    'weapon_shotgun', 'weapon_machinegun', 'weapon_chaingun', 'weapon_hyperblaster',
    'weapon_railgun', 'weapon_bfg', 'weapon_blaster',
    'ammo_shells', 'ammo_bullets', 'ammo_cells', 'ammo_grenades', 'ammo_rockets', 'ammo_slugs',
    'item_armor_jacket', 'item_armor_combat', 'item_armor_body', 'item_armor_shard',
    'item_health_small', 'item_health_large', 'item_health_mega',
    'item_quad', 'item_invulnerability', 'item_enviro', 'item_breather', 'item_silencer',
    'item_power_screen', 'item_power_shield', 'item_adrenaline', 'item_bandolier', 'item_pack',
    'item_tech1', 'item_tech2', 'item_tech3', 'item_tech4',
})


def _ensure_games():
    global _games
    if _games is not None:
        return _games
    here = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else ''
    if here and os.path.isfile(os.path.join(here, 'games.py')):
        if here not in sys.path:
            sys.path.insert(0, here)
        import games as _g
        _games = _g
        return _games
    return None


def resolve_game(d=None, game=None):
    """Return `(game_name, GameSpec_or_None)` for `d` and optional explicit `game` override.

    Detects Q2 from explicit `game`, `d['game']`, `misc_teleporters`, `player_starts`, or
    Q2-exclusive item classnames; defaults to QW (`'qw'`).
    """
    if game is not None:
        if hasattr(game, 'name') and hasattr(game, 'items'):
            return game.name, game
        gmod = _ensure_games()
        if gmod is not None:
            spec = gmod.get_game(str(game))
            return spec.name, spec
        norm = str(game).strip().lower()
        if norm in ('q2', 'quake2'):
            raise ImportError('qmap/games.py is required for Quake 2 checks')
        if norm in ('q1', 'qw', 'quake', 'quake1', 'quakeworld'):
            return 'qw', None
        raise ValueError(f'Unknown game {game!r}')

    raw = d.get('game') if isinstance(d, dict) else None
    if raw:
        return resolve_game(d=None, game=raw)

    is_q2 = False
    if isinstance(d, dict):
        if d.get('misc_teleporters') or 'player_starts' in d:
            is_q2 = True
        else:
            for it in d.get('items', ()):
                if it and it[0] in _Q2_EXCLUSIVE_ITEMS:
                    is_q2 = True
                    break
    if is_q2:
        gmod = _ensure_games()
        if gmod is None:
            raise ImportError('qmap/games.py is required for Quake 2 checks')
        return 'q2', gmod.Q2
    gmod = _games
    return 'qw', (gmod.QW if gmod is not None else None)


def liquid_kind(tex, game='qw', contents=None):
    """Classify a liquid texture ('lava', 'slime', 'water', or None).

    Under QW/Q1 (default), matches ericw-tools qbsp '*' prefix rules (kept inline and stdlib-only
    for standalone exec() callers). Under Q2, uses `.wal_json` `contents` when provided (matching
    qbsp); falls back to explicit water/lava/slime leaf names only when no contents metadata was
    recorded, returning None for non-liquid contents or unrecognized names.
    """
    t = (tex or '').lower()
    if str(game).strip().lower() in ('q2', 'quake2'):
        if contents is not None:
            raw = [contents] if isinstance(contents, (str, int)) else list(contents)
            mask = 0
            tokens = set()
            for c in raw:
                if isinstance(c, int) and not isinstance(c, bool):
                    mask |= c
                else:
                    s = str(c).strip().upper()
                    if s:
                        tokens.add(s)
            if 'LAVA' in tokens or (mask & (1 << 3)):
                return 'lava'
            if 'SLIME' in tokens or (mask & (1 << 4)):
                return 'slime'
            if 'WATER' in tokens or (mask & (1 << 5)):
                return 'water'
            return None
        if not t:
            return None
        leaf = t.lstrip('*').rsplit('/', 1)[-1]
        if not leaf:
            return None
        if 'lava' in leaf:
            return 'lava'
        if 'slime' in leaf:
            return 'slime'
        if 'water' in leaf:
            return 'water'
        return None
    if not t.startswith('*'):
        return None
    if t[1:].startswith('lava'):
        return 'lava'
    if t[1:].startswith('slime'):
        return 'slime'
    return 'water'


# ------------------------------------------------------------------ 2D polygon geometry
def poly_pt_dist(pts, x, y):
    """Exact 2D distance from point (x, y) to convex CCW polygon pts (0.0 if inside/on)."""
    n = len(pts)
    inside = True
    best = 1e18
    for k in range(n):
        ax, ay = pts[k]
        bx, by = pts[(k + 1) % n]
        dx, dy = bx - ax, by - ay
        if dx * (y - ay) - dy * (x - ax) < -1e-9:
            inside = False
        L2 = dx * dx + dy * dy
        t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / L2)) if L2 > 0 else 0.0
        d = math.hypot(x - (ax + t * dx), y - (ay + t * dy))
        if d < best:
            best = d
    return 0.0 if inside else best


def _seg_seg_dist(a, b, c, d):
    def cross(o, u, v):
        return (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0])

    def on_seg(o, u, p):
        return (min(o[0], u[0]) - 1e-9 <= p[0] <= max(o[0], u[0]) + 1e-9
                and min(o[1], u[1]) - 1e-9 <= p[1] <= max(o[1], u[1]) + 1e-9)

    c1, c2 = cross(a, b, c), cross(a, b, d)
    c3, c4 = cross(c, d, a), cross(c, d, b)
    if c1 * c2 < 0 and c3 * c4 < 0:
        return 0.0
    if abs(c1) < 1e-9 and on_seg(a, b, c):
        return 0.0
    if abs(c2) < 1e-9 and on_seg(a, b, d):
        return 0.0
    if abs(c3) < 1e-9 and on_seg(c, d, a):
        return 0.0
    if abs(c4) < 1e-9 and on_seg(c, d, b):
        return 0.0

    def pt_seg(p, u, v):
        dx, dy = v[0] - u[0], v[1] - u[1]
        L2 = dx * dx + dy * dy
        t = max(0.0, min(1.0, ((p[0] - u[0]) * dx + (p[1] - u[1]) * dy) / L2)) if L2 > 0 else 0.0
        return math.hypot(p[0] - (u[0] + t * dx), p[1] - (u[1] + t * dy))

    return min(pt_seg(a, c, d), pt_seg(b, c, d), pt_seg(c, a, b), pt_seg(d, a, b))


def poly_poly_dist(P, Q):
    """Exact 2D Euclidean distance between two convex CCW polygons (0.0 if touching/overlapping)."""
    for x, y in P:
        if poly_pt_dist(Q, x, y) == 0.0:
            return 0.0
    for x, y in Q:
        if poly_pt_dist(P, x, y) == 0.0:
            return 0.0
    best = 1e18
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        for j in range(len(Q)):
            c, d = Q[j], Q[(j + 1) % len(Q)]
            dist = _seg_seg_dist(a, b, c, d)
            if dist < best:
                best = dist
    return best


def poly_clip_area(P, Q):
    """Intersection area of two convex CCW polygons (Sutherland-Hodgman)."""
    poly = list(P)
    for k in range(len(Q)):
        ax, ay = Q[k]
        bx, by = Q[(k + 1) % len(Q)]
        ex, ey = bx - ax, by - ay
        inp = poly
        poly = []
        if not inp:
            return 0.0
        s = inp[-1]
        for e in inp:
            se = ex * (e[1] - ay) - ey * (e[0] - ax)
            ss = ex * (s[1] - ay) - ey * (s[0] - ax)
            if se >= -1e-9:
                if ss < -1e-9:
                    denom = ss - se
                    t = ss / denom if abs(denom) > 1e-12 else 0.0
                    poly.append((s[0] + t * (e[0] - s[0]), s[1] + t * (e[1] - s[1])))
                poly.append(e)
            elif ss >= -1e-9:
                denom = ss - se
                t = ss / denom if abs(denom) > 1e-12 else 0.0
                poly.append((s[0] + t * (e[0] - s[0]), s[1] + t * (e[1] - s[1])))
            s = e
    if len(poly) < 3:
        return 0.0
    area = 0.0
    for k in range(len(poly)):
        x1, y1 = poly[k]
        x2, y2 = poly[(k + 1) % len(poly)]
        area += x1 * y2 - x2 * y1
    return 0.5 * abs(area)


# ------------------------------------------------------------------ grid helpers
def build_air(cols, NX, NY, BOT, TOP):
    out = []
    for i in range(NX):
        row = []
        for j in range(NY):
            segs = sorted((a, b) for a, b, _ in cols[i][j])
            col_air, z = [], BOT
            for a, b in segs:
                if a > z:
                    col_air.append((z, a))
                z = max(z, b)
            if z < TOP:
                col_air.append((z, TOP))
            row.append(col_air)
        out.append(row)
    return out


# ------------------------------------------------------------------ prism separation
def check_prism_separation(d, AIR, min_sep=DEFAULT_MIN_PRISM_SEP):
    """Distance from every prism() obstacle footprint to other prisms, fill() rects, and walls at
    walkable player heights. Flags separations below min_sep (default 64).

    Walkable bridge slabs (kind == 'bridge') are skipped. Wall-attached structural prisms
    (kind None, e.g. chamfer() / diag_wall()) are allowed flush contact with their mounting wall
    half-planes and edge/vertex contact with another structural prism without interior overlap;
    freestanding prisms (e.g. 'pillar', 'crate') fail at dist < min_sep including 0.
    """
    prisms = d.get('prisms', [])
    if not prisms:
        return []
    prism_groups = d.get('prism_groups') or []
    groups = [prism_groups[k] if k < len(prism_groups) else None for k in range(len(prisms))]
    C, XMIN, YMIN, NX, NY, BOT = (d[k] for k in ('C', 'XMIN', 'YMIN', 'NX', 'NY', 'BOT'))
    cols = d['cols']
    probs = []
    meta = []
    for P, z0, z1, kind in prisms:
        xs = [p[0] for p in P]
        ys = [p[1] for p in P]
        meta.append((min(xs), min(ys), max(xs), max(ys), sum(xs) / len(xs), sum(ys) / len(ys)))

    def _collect_edge_mounts(P, i0_, i1_, j0_, j1_):
        mounts = []
        n_v = len(P)
        for k in range(n_v):
            ax, ay = P[k]
            bx, by = P[(k + 1) % n_v]
            L = math.hypot(bx - ax, by - ay)
            if L <= 1e-9:
                continue
            tx, ty = (bx - ax) / L, (by - ay) / L
            enx, eny = ty, -tx
            ei0 = max(i0_, int((min(ax, bx) - C - XMIN) // C))
            ei1 = min(i1_, int((max(ax, bx) + C - XMIN) // C) + 1)
            ej0 = max(j0_, int((min(ay, by) - C - YMIN) // C))
            ej1 = min(j1_, int((max(ay, by) + C - YMIN) // C) + 1)
            mcells = []
            for i in range(ei0, ei1):
                bx0 = XMIN + i * C
                for j in range(ej0, ej1):
                    by0 = YMIN + j * C
                    box = [(bx0, by0), (bx0 + C, by0), (bx0 + C, by0 + C), (bx0, by0 + C)]
                    sd = [(u - ax) * enx + (v - ay) * eny for u, v in box]
                    if min(sd) < -1e-6:
                        continue
                    on_edge = [(u - ax) * tx + (v - ay) * ty for (u, v), s in zip(box, sd) if s <= 1e-6]
                    if len(on_edge) >= 2 and min(max(on_edge), L) - max(min(on_edge), 0.0) > 1e-3:
                        mcells.append((i, j))
            if mcells:
                mounts.append((ax, ay, enx, eny, mcells))
        return mounts

    # Precompute per-prism edge mounts for structural (kind=None) prisms so multi-segment curved
    # walls / rotundas sharing a group can pool their outer backing-wall planes per floor band.
    all_edge_mounts = {}
    group_members = {}
    for idx, (P, z0, z1, kind) in enumerate(prisms):
        if kind is None:
            x0_, y0_, x1_, y1_, _, _ = meta[idx]
            pad_ = min_sep + C
            all_edge_mounts[idx] = _collect_edge_mounts(
                P,
                max(0, int((x0_ - pad_ - XMIN) // C)), min(NX, int((x1_ + pad_ - XMIN) // C) + 1),
                max(0, int((y0_ - pad_ - YMIN) // C)), min(NY, int((y1_ + pad_ - YMIN) // C) + 1),
            )
            if groups[idx] is not None:
                group_members.setdefault(groups[idx], []).append(idx)

    for idx, (P, z0, z1, kind) in enumerate(prisms):
        if kind == 'bridge':
            continue
        x0, y0, x1, y1, cx, cy = meta[idx]
        pad = min_sep + C
        i0 = max(0, int((x0 - pad - XMIN) // C))
        i1 = min(NX, int((x1 + pad - XMIN) // C) + 1)
        j0 = max(0, int((y0 - pad - YMIN) // C))
        j1 = min(NY, int((y1 + pad - YMIN) // C) + 1)
        floors = set()
        for i in range(i0, i1):
            for j in range(j0, j1):
                for a, b in AIR[i][j]:
                    if a > BOT and b - a >= HEAD and z0 < a + HEAD and z1 > a + STEP:
                        floors.add(a)
        if not floors:
            continue
        attached_kind = kind is None
        klabel = kind or 'wall'

        # 1. Prism vs every other prism overlapping vertically at a walkable floor
        for jdx in range(idx + 1, len(prisms)):
            Q, qz0, qz1, qkind = prisms[jdx]
            if qkind == 'bridge':
                continue
            if groups[idx] is not None and groups[idx] == groups[jdx]:
                continue
            if qz1 <= z0 or qz0 >= z1:
                continue
            qx0, qy0, qx1, qy1, qcx, qcy = meta[jdx]
            if qx1 + min_sep < x0 or qx0 - min_sep > x1 or qy1 + min_sep < y0 or qy0 - min_sep > y1:
                continue
            shared_f = [f for f in floors if qz0 < f + HEAD and qz1 > f + STEP]
            if not shared_f:
                continue
            dist = poly_poly_dist(P, Q)
            if dist < min_sep - 1e-6:
                if dist <= 1e-6 and attached_kind and qkind is None and poly_clip_area(P, Q) < 1.0:
                    continue
                qklabel = qkind or 'wall'
                probs.append(
                    f'prism #{idx} ({klabel} @ {cx:.0f},{cy:.0f}) <-> prism #{jdx} '
                    f'({qklabel} @ {qcx:.0f},{qcy:.0f}) z={min(shared_f)}: dist {dist:.1f} < {min_sep}'
                )

        # 2. Prism vs non-prism grid solids (walls, fill() rects, stairs) at each nearby floor.
        # Wall-attached structural prisms (kind=None, e.g. chamfers, rotunda wedges) may sit flush
        # on backing walls: an edge is mounted on a floor band only when a plain grid wall cell
        # (m is None) overlapping that band lies completely on its outward side with positive-length
        # collinear face contact. Grouped structural walls (curved_wall / rotunda) share their
        # group's active backing-wall planes on the same floor band.
        floor_bands = [(f, max(f + STEP, z0), min(f + HEAD, z1)) for f in sorted(floors)]
        if attached_kind:
            if groups[idx] is not None:
                mount_sources = group_members.get(groups[idx], [idx])
            else:
                mount_sources = [idx]
        else:
            mount_sources = []

        backing_mats = ('wall', 'ramp', 'stair', 'flank')
        best_grid = None
        for f, zlo, zhi in floor_bands:
            mounted_planes = []
            for m_idx in mount_sources:
                _, mz0, mz1, _ = prisms[m_idx]
                if mz1 <= zlo or mz0 >= zhi:
                    continue
                for ax, ay, enx, eny, mcells in all_edge_mounts.get(m_idx, ()):
                    if any(
                        m is None and b > zlo and a < zhi
                        for i, j in mcells
                        for a, b, m in cols[i][j]
                    ):
                        mounted_planes.append((ax, ay, enx, eny))
            solid_cells = {}
            for i in range(i0, i1):
                for j in range(j0, j1):
                    bx, by = XMIN + i * C, YMIN + j * C
                    box = [(bx, by), (bx + C, by), (bx + C, by + C), (bx, by + C)]
                    for a, b, m in cols[i][j]:
                        if b <= zlo or a >= zhi:
                            continue
                        if m in ('diag', 'ceil_slope'):
                            continue
                        # Skip interior stand-in cells wholly inside any prism of matching kind
                        is_prism_cell = False
                        for p2_idx, (P2, p2z0, p2z1, p2k) in enumerate(prisms):
                            if m == p2k and p2z0 <= a and p2z1 >= b:
                                px0, py0, px1, py1, _, _ = meta[p2_idx]
                                if (bx >= px0 - 1e-6 and bx + C <= px1 + 1e-6
                                        and by >= py0 - 1e-6 and by + C <= py1 + 1e-6):
                                    if all(poly_pt_dist(P2, u, v) <= 1e-6 for u, v in box):
                                        is_prism_cell = True
                                        break
                        if is_prism_cell:
                            continue
                        solid_cells[(i, j)] = (m or 'wall', box)
                        break

            for cell, (mat, box) in solid_cells.items():
                if attached_kind and mat in backing_mats and mounted_planes:
                    if any(all((u - ax) * enx + (v - ay) * eny >= -1e-6 for u, v in box)
                           for ax, ay, enx, eny in mounted_planes):
                        continue
                dist = poly_poly_dist(P, box)
                if dist < min_sep - 1e-6:
                    if best_grid is None or dist < best_grid[0]:
                        best_grid = (dist, f, mat, XMIN + cell[0] * C, YMIN + cell[1] * C)

        if best_grid is not None:
            dist, f, mat, gx, gy = best_grid
            probs.append(
                f'prism #{idx} ({klabel} @ {cx:.0f},{cy:.0f}) <-> {mat} @ ({gx},{gy}) z={f}: '
                f'dist {dist:.1f} < {min_sep}'
            )
    return probs


# ------------------------------------------------------------------ blind pocket check
def check_pockets(d, reach, neighbours_fn, max_opening=512, jump_step=40, extra_pois=()):
    """Find blind pockets: reachable floor with exactly one way in/out (counting walk, jump,
    drop, teleports, and push pads), holding no item and no spawn, whose geodesic depth from
    the opening exceeds its opening width."""
    if len(reach) < 4:
        return []
    C, XMIN, YMIN = d['C'], d['XMIN'], d['YMIN']
    reach_set = set(reach)

    # Undirected adjacency: any drop, jump, teleport, or push pad OUT or IN is a second route
    adj = {}
    for n in reach_set:
        adj.setdefault(n, set())
        for m in neighbours_fn(n, jump_step):
            if m in reach_set:
                adj[n].add(m)
                adj.setdefault(m, set()).add(n)

    # Points of interest: spawns, team spawns, items (+ optional race route nodes / tele exits)
    pois = set()
    for p in extra_pois:
        if p in reach_set:
            pois.add(p)
    for sp in d.get('spawns', []):
        pi, pj, pz = int((sp[0] - XMIN) // C), int((sp[1] - YMIN) // C), sp[2]
        for di in (-1, 0):
            for dj in (-1, 0):
                if (pi + di, pj + dj, pz) in reach_set:
                    pois.add((pi + di, pj + dj, pz))
    for ts in d.get('team_spawns', []):
        pi, pj, pz = int((ts[0] - XMIN) // C), int((ts[1] - YMIN) // C), ts[2]
        for di in (-1, 0):
            for dj in (-1, 0):
                if (pi + di, pj + dj, pz) in reach_set:
                    pois.add((pi + di, pj + dj, pz))
    for it in d.get('items', []):
        pi, pj, pz = int((it[1] - XMIN) // C), int((it[2] - YMIN) // C), it[3]
        for di in (-1, 0):
            for dj in (-1, 0):
                if (pi + di, pj + dj, pz) in reach_set:
                    pois.add((pi + di, pj + dj, pz))

    by_z = {}
    for i, j, z in reach_set:
        by_z.setdefault(z, set()).add((i, j))

    def find_strips(axis):
        strips = []
        for z, pts in by_z.items():
            by_pos = {}
            for i, j in pts:
                by_pos.setdefault(i if axis == 'x' else j, []).append(j if axis == 'x' else i)
            runs = {}
            for pos, coords in sorted(by_pos.items()):
                coords.sort()
                s = e = coords[0]
                for v in coords[1:]:
                    if v == e + 1:
                        e = v
                    else:
                        runs.setdefault((s, e), []).append(pos)
                        s = e = v
                runs.setdefault((s, e), []).append(pos)
            for (lo, hi), plist in runs.items():
                if (hi - lo + 1) * C > max_opening:
                    continue
                plist.sort()
                cur = [plist[0]]
                for p in plist[1:]:
                    if p == cur[-1] + 1:
                        cur.append(p)
                    else:
                        strips.append((axis, z, lo, hi, cur))
                        cur = [p]
                strips.append((axis, z, lo, hi, cur))
        return strips

    def make_slice(axis, z, lo, hi, pos):
        if axis == 'x':
            return [(pos, j, z) for j in range(lo, hi + 1)]
        return [(i, pos, z) for i in range(lo, hi + 1)]

    def test_cut(cut_cells):
        cut_set = set(cut_cells)
        nbs = set()
        for c in cut_cells:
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
    for axis, z, lo, hi, plist in find_strips('x') + find_strips('y'):
        w = (hi - lo + 1) * C
        mid = plist[len(plist) // 2]
        if not test_cut(make_slice(axis, z, lo, hi, mid)):
            continue
        # Strip disconnects a branch: sweep positions along it to find maximal empty pocket
        for pos in plist:
            sl = make_slice(axis, z, lo, hi, pos)
            r2 = test_cut(sl)
            if not r2:
                continue
            for comp in r2:
                if comp & pois:
                    continue
                depth = pocket_depth(sl, comp)
                if depth > w:
                    pockets.append((depth, w, comp))

    # Keep maximal non-overlapping pockets
    pockets.sort(key=lambda x: (len(x[2]), x[0]), reverse=True)
    kept, used = [], set()
    for depth, w, comp in pockets:
        if len(comp & used) > len(comp) * 0.25:
            continue
        xs = [XMIN + i * C for i, j, _ in comp]
        ys = [YMIN + j * C for i, j, _ in comp]
        zs = [zz for _, _, zz in comp]
        x0, x1 = min(xs), max(xs) + C
        y0, y1 = min(ys), max(ys) + C
        if min(x1 - x0, y1 - y0) <= 32:
            continue
        kept.append(dict(
            depth=depth, width=w, cells=len(comp),
            x0=x0, x1=x1, y0=y0, y1=y1,
            zlo=min(zs), zhi=max(zs),
        ))
        used |= comp
    return kept


def check_floating_solids(d):
    """Detect unintended floating structural solid components (`mat=None` or `pillar`/`pbase`/`pcap`).

    A structural solid component is flagged when it has an exposed air bottom face (`z0 > BOT`)
    and is neither grounded (resting on `BOT` or on a supported solid below) nor laterally bridged
    to a wall/grounded structure. Only `None` and pillar parts (`pillar`/`pbase`/`pcap`) are
    checked, so `bridge`, `perch`, `overhang`, and other non-structural mats are skipped;
    non-load-bearing markers (`sky`, `lamp`) do not provide support. Also catches ceiling-merged
    undercut piers (`[z0, TOP, None]` whose exposed bottom hangs in open air below the surrounding
    ceiling with no lateral solid contact). Shallow (< 64u) `mat=None` drops attached flush to a
    supported solid ceiling above are treated as decorative ceiling coffers rather than floating
    piers.
    """
    C, XMIN, YMIN, NX, NY, BOT, TOP = (d[k] for k in ('C', 'XMIN', 'YMIN', 'NX', 'NY', 'BOT', 'TOP'))
    cols = d['cols']

    # Pass 1: 3D gravity + lateral-bridge support BFS over all load-bearing solid intervals.
    # Support propagates upward from BOT (b1 == a2 in same column) and sideways across 4-neighbors
    # (strict vertical overlap a1 < b2 and a2 < b1), never downward from a ceiling above.
    nodes = {}
    intervals = []
    for i in range(NX):
        for j in range(NY):
            lst = []
            for a, b, m in cols[i][j]:
                if m in NON_SUPPORT_MATS:
                    continue
                idx = len(intervals)
                intervals.append((i, j, a, b, m))
                lst.append((a, b, m, idx))
            if lst:
                nodes[(i, j)] = lst

    adj = [[] for _ in range(len(intervals))]
    seeds = []
    for (i, j), lst in nodes.items():
        for p1, (a1, b1, _m1, id1) in enumerate(lst):
            if a1 <= BOT:
                seeds.append(id1)
            for p2, (a2, b2, _m2, id2) in enumerate(lst):
                if p1 != p2 and b1 == a2:
                    adj[id1].append(id2)
        for ni, nj in ((i + 1, j), (i, j + 1)):
            nlst = nodes.get((ni, nj))
            if not nlst:
                continue
            for a1, b1, _m1, id1 in lst:
                for a2, b2, _m2, id2 in nlst:
                    if a1 < b2 and a2 < b1:
                        adj[id1].append(id2)
                        adj[id2].append(id1)

    supported = [False] * len(intervals)
    dq = deque()
    for s in seeds:
        if not supported[s]:
            supported[s] = True
            dq.append(s)
    while dq:
        u = dq.popleft()
        for v in adj[u]:
            if not supported[v]:
                supported[v] = True
                dq.append(v)

    def _mat_label(m):
        return 'None' if m is None else ('pillar' if m in ('pillar', 'pbase', 'pcap') else str(m))

    findings = []

    unsup_struct = {idx for idx, (_i, _j, _a, _b, m) in enumerate(intervals)
                    if not supported[idx] and m in STRUCTURAL_MATS}
    seen = set()
    for start in sorted(unsup_struct):
        if start in seen:
            continue
        comp = []
        q = deque([start])
        seen.add(start)
        while q:
            u = q.popleft()
            comp.append(intervals[u])
            ui, uj, ua, ub, _ = intervals[u]
            for va, vb, _vm, v in nodes.get((ui, uj), ()):
                if v in unsup_struct and v not in seen and ua <= vb and va <= ub:
                    seen.add(v)
                    q.append(v)
            for ni, nj in ((ui - 1, uj), (ui + 1, uj), (ui, uj - 1), (ui, uj + 1)):
                for va, vb, _vm, v in nodes.get((ni, nj), ()):
                    if v in unsup_struct and v not in seen and ua < vb and va < ub:
                        seen.add(v)
                        q.append(v)
        exp_bot = any(
            a > BOT and not any(bb == a and bm not in NON_SUPPORT_MATS for _ba, bb, bm in cols[i][j])
            for i, j, a, _b, _m in comp
        )
        if not exp_bot:
            continue
        fp = {(i, j) for i, j, _a, _b, _m in comp}
        z0 = min(a for _i, _j, a, _b, _m in comp)
        z1 = max(b for _i, _j, _a, b, _m in comp)
        mats = sorted({_mat_label(m) for _i, _j, _a, _b, m in comp})
        # Shallow (<64u) mat=None drops attached flush across their top to a supported solid ceiling
        # are decorative ceiling coffers, not floating piers (still flag midair/sky-topped slabs
        # and any hanging pillar regardless of depth).
        if mats == ['None'] and z1 - z0 < MIN_CEIL_HANG_DEPTH:
            col_top = {}
            for i, j, _a, b, _m in comp:
                col_top[(i, j)] = max(col_top.get((i, j), b), b)
            flush_to_ceil = all(
                any(va == top_b and supported[v] for va, _vb, _vm, v in nodes.get((i, j), ()))
                for (i, j), top_b in col_top.items()
            )
            if flush_to_ceil:
                continue
        xs = [XMIN + i * C for i, _j in fp]
        ys = [YMIN + j * C for _i, j in fp]
        findings.append(dict(
            x0=min(xs), y0=min(ys), x1=max(xs) + C, y1=max(ys) + C,
            z0=z0, z1=z1,
            cells=len(fp),
            mats=mats,
        ))

    # Pass 2: Catch ceiling-merged undercut piers ([z0, TOP, None] created when a later carve()
    # undercuts an uncarved [BOT, TOP, None] column in a roofed room). Their upper [z_ceil, TOP]
    # overlaps the room ceiling laterally, so Pass 1 marks them supported; detect them when their
    # exposed bottom hangs in open air with zero lateral solid contact in [z0, z0 + C).
    ceil_hang = {}
    for idx, (i, j, a, b, m) in enumerate(intervals):
        if not supported[idx] or m not in STRUCTURAL_MATS or a <= BOT or b < TOP:
            continue
        if any(bb == a and bm not in NON_SUPPORT_MATS for _ba, bb, bm in cols[i][j]):
            continue
        ceil_hang.setdefault(a, {})[(i, j)] = m

    for a, cell_mats in sorted(ceil_hang.items()):
        seen_2d = set()
        for pt in sorted(cell_mats):
            if pt in seen_2d:
                continue
            comp_2d = []
            q = deque([pt])
            seen_2d.add(pt)
            while q:
                u = q.popleft()
                comp_2d.append(u)
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    v = (u[0] + di, u[1] + dj)
                    if v in cell_mats and v not in seen_2d:
                        seen_2d.add(v)
                        q.append(v)
            comp_set = set(comp_2d)
            bridged = False
            ceil_neighbors = []
            for ci, cj in comp_2d:
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ni, nj = ci + di, cj + dj
                    if (ni, nj) in comp_set:
                        continue
                    if not (0 <= ni < NX and 0 <= nj < NY):
                        bridged = True
                        break
                    for ba, bb, bm in cols[ni][nj]:
                        if bm in NON_SUPPORT_MATS:
                            continue
                        if ba < a + C and bb > a:
                            bridged = True
                            break
                        if ba > a and bb >= TOP:
                            ceil_neighbors.append(ba)
                    if bridged:
                        break
                if bridged:
                    break
            if not bridged:
                z1 = max(ceil_neighbors) if ceil_neighbors else TOP
                mats = sorted({_mat_label(cell_mats[p]) for p in comp_2d})
                if mats == ['None'] and z1 - a < MIN_CEIL_HANG_DEPTH:
                    continue
                xs = [XMIN + ci * C for ci, _cj in comp_2d]
                ys = [YMIN + cj * C for _ci, cj in comp_2d]
                findings.append(dict(
                    x0=min(xs), y0=min(ys), x1=max(xs) + C, y1=max(ys) + C,
                    z0=a, z1=z1,
                    cells=len(comp_2d),
                    mats=mats,
                ))

    findings.sort(key=lambda r: (r['x0'], r['y0'], r['z0'], r['x1'], r['y1'], r['z1']))
    return findings


def _parse_misc_teleporter(entry):
    """Normalize a Q2 `misc_teleporters` entry into `(tx, ty, z, dx, dy, dz, angle)`."""
    if isinstance(entry, dict):
        ox, oy, oz = entry['origin'][:3]
        dest = entry['dest']
        dx, dy, dz = dest[:3]
        ang = dest[3] if len(dest) > 3 else entry.get('angle', 0)
        return float(ox), float(oy), float(oz), float(dx), float(dy), float(dz), float(ang)
    tx, ty, z, dx, dy, dz = entry[:6]
    ang = entry[6] if len(entry) > 6 else 0
    return float(tx), float(ty), float(z), float(dx), float(dy), float(dz), float(ang)


# ------------------------------------------------------------------ main check runner
def check_mechanics(d, game=None):
    """Conservative swept-box, rider headroom, activation and teleporter enclosure/landing/exit checks.
    Uses authoring-grid solids (including architectural stand-ins), not runtime motion/timing.
    Doors/buttons may retract into solid world; platforms require a clear shaft and pit.
    Teleporter fixtures verify 32 mod 64 UV phase, front standing clearance, sealed 1-cell solid
    enclosure around tele_recess() pockets (back, left/right jambs, floor, ceiling), and solid
    backing wall behind tele_gate() frames.
    Teleporter exits verify 32x32/56 stance and spawn telefrag clearance; under QW they also check
    a 96u forward runway along `angle` (300 u/s QW exit kick) and >=48u margin to unblocked >=64u
    drops (Q2 `misc_teleporter_dest` clears velocity with a 160 ms hold).
    """
    gname, _gspec = resolve_game(d, game=game)
    is_q2 = (gname == 'q2')
    if not d.get('movers') and not d.get('tele_fixtures') and not d.get('teleports') and not d.get('misc_teleporters'):
        return []
    cell = d['C']
    xmin, ymin, nx, ny = (d[key] for key in ('XMIN', 'YMIN', 'NX', 'NY'))
    z_bot, z_top = d['BOT'], d['TOP']
    cols = d['cols']
    air = build_air(cols, nx, ny, z_bot, z_top)
    findings = []

    def col_at(horizontal, vertical):
        gi = math.floor((horizontal - xmin) / cell)
        gj = math.floor((vertical - ymin) / cell)
        return air[gi][gj] if 0 <= gi < nx and 0 <= gj < ny else []

    def columns(rect):
        for horizontal in range(math.floor((rect[0] - xmin) / cell), math.ceil((rect[2] - xmin) / cell)):
            for vertical in range(math.floor((rect[1] - ymin) / cell), math.ceil((rect[3] - ymin) / cell)):
                yield air[horizontal][vertical] if 0 <= horizontal < nx and 0 <= vertical < ny else []

    def clear(rect, lower, upper):
        return all(any(bottom <= lower + 0.01 and top >= upper - 0.01 for bottom, top in gaps)
                   for gaps in columns(rect))

    def is_solid(rect, lower, upper):
        if lower < z_bot - 0.01 or upper > z_top + 0.01:
            return False
        for gi in range(math.floor((rect[0] - xmin) / cell), math.ceil((rect[2] - xmin) / cell)):
            for gj in range(math.floor((rect[1] - ymin) / cell), math.ceil((rect[3] - ymin) / cell)):
                if not (0 <= gi < nx and 0 <= gj < ny):
                    return False
                if any(bottom < upper - 0.01 and top_ > lower + 0.01 for bottom, top_ in air[gi][gj]):
                    return False
                if any(mat == 'sky' and bottom < upper - 0.01 and top_ > lower + 0.01
                       for bottom, top_, mat in cols[gi][gj]):
                    return False
        return True

    def stance(horizontal, vertical, floor, clearance=HEAD):
        rect = (horizontal - 16, vertical - 16, horizontal + 16, vertical + 16)
        return all(any(abs(bottom - floor) < 0.01 and top >= floor + clearance for bottom, top in gaps)
                   for gaps in columns(rect))

    def walkable_floor(gaps, z_ref):
        floors = [bottom for bottom, top in gaps if bottom <= z_ref + STEP and top >= max(bottom, z_ref) + HEAD]
        return max(floors) if floors else None

    sweeps = []
    for index, mover in enumerate(d.get('movers', [])):
        bounds = mover['rect']
        lower, upper = mover['z0'], mover['z1']
        dx, dy, dz = mover['delta']
        name = f"{mover['classname']} #{index}"
        swept = (min(bounds[0], bounds[0] + dx), min(bounds[1], bounds[1] + dy),
                 max(bounds[2], bounds[2] + dx), max(bounds[3], bounds[3] + dy))
        bottom, top = min(lower, lower + dz), max(upper, upper + dz)
        sweeps.append((name, swept, bottom, top))
        if mover['classname'] == 'func_button':
            angle = math.radians(mover['keys']['angle'])
            normal = (round(math.cos(angle)), round(math.sin(angle)))
            if mover['keys'].get('health', 0) > 0:
                face = list(bounds)
                axis = 0 if normal[0] else 1
                edge = bounds[axis] if normal[axis] > 0 else bounds[axis + 2]
                face[axis], face[axis + 2] = sorted((edge, edge - normal[axis]))
                if not clear(face, lower, upper):
                    findings.append(f'{name}: shootable activation face is buried in grid/architectural solid')
                continue
            offset = abs(normal[0]) * (bounds[2] - bounds[0]) / 2 + abs(normal[1]) * (bounds[3] - bounds[1]) / 2 + 24
            horizontal = (bounds[0] + bounds[2]) / 2 - normal[0] * offset
            vertical = (bounds[1] + bounds[3]) / 2 - normal[1] * offset
            candidates = [floor for gaps in columns((horizontal - 1, vertical - 1, horizontal + 1, vertical + 1))
                          for floor, ceiling in gaps if floor <= upper and floor + HEAD >= lower and ceiling - floor >= HEAD]
            if not any(stance(horizontal, vertical, floor) for floor in candidates):
                findings.append(f'{name}: no clear standing activation space in front of button')
            continue
        if mover['classname'] == 'func_door':
            if not clear(bounds, lower, upper):
                findings.append(f'{name}: closed brush intersects grid/architectural solid or leaves map bounds')
            if not (xmin <= swept[0] < swept[2] <= xmin + nx * cell and
                    ymin <= swept[1] < swept[3] <= ymin + ny * cell and d['BOT'] <= bottom < top <= d['TOP']):
                findings.append(f'{name}: swept brush leaves map bounds')
        elif not clear(swept, bottom, top):
            findings.append(f'{name}: swept brush intersects grid/architectural solid or leaves map bounds; carve its pit/storage pocket')
        if mover['classname'] == 'func_plat' and not clear(bounds, upper + dz, upper + HEAD):
            findings.append(f'{name}: rider shaft lacks 56-unit headroom through full lift travel')
        if mover['classname'] == 'func_door':
            if (dz and abs(dz) < HEAD) or (not dz and max(abs(dx), abs(dy)) < 32):
                findings.append(f'{name}: open door leaves less than player-sized passage clearance')
    for first, second in itertools.combinations(sweeps, 2):
        name_a, bounds_a, lower_a, upper_a = first
        name_b, bounds_b, lower_b, upper_b = second
        if (bounds_a[0] < bounds_b[2] and bounds_a[2] > bounds_b[0] and
                bounds_a[1] < bounds_b[3] and bounds_a[3] > bounds_b[1] and
                lower_a < upper_b and upper_a > lower_b):
            findings.append(f'{name_a} / {name_b}: swept mover volumes overlap')
    for fixture in d.get('tele_fixtures', []):
        index = fixture['index']
        rect, floor, _dx, _dy, _dz, _angle = d['teleports'][index]
        axis = 0 if fixture['side'].endswith('x') else 1
        across = fixture['center'][1 - axis]
        wall = fixture['center'][axis]
        height = fixture['height']
        if (across - 32) % 64:
            findings.append(f'teleporter #{index}: portal world-UV phase is not 32 mod 64')
        sign = -1 if fixture['side'].startswith('-') else 1
        position = list(fixture['center'])
        position[axis] = fixture['surface'] - sign * 24
        if not stance(*position, floor):
            findings.append(f'teleporter #{index}: source threshold lacks supported 32x32 / 56-unit player clearance')

        left_sign = sign if axis == 0 else -sign
        right_sign = -left_sign
        along_axis = 'y' if axis == 0 else 'x'
        left_label = f'left jamb ({"+" if left_sign > 0 else "-"}{along_axis})'
        right_label = f'right jamb ({"+" if right_sign > 0 else "-"}{along_axis})'

        def fixture_rect(n0, n1, a0, a1):
            nl, nh = sorted((n0, n1))
            al, ah = sorted((a0, a1))
            return (nl, al, nh, ah) if axis == 0 else (al, nl, ah, nh)

        if fixture.get('recess'):
            wall_checks = (
                ('back', fixture_rect(wall + sign * 64, wall + sign * (64 + cell), across - 32, across + 32),
                 floor, floor + height),
                (left_label, fixture_rect(wall, wall + sign * 64, across + left_sign * 32, across + left_sign * 48),
                 floor, floor + height),
                (right_label, fixture_rect(wall, wall + sign * 64, across + right_sign * 32, across + right_sign * 48),
                 floor, floor + height),
                ('floor', fixture_rect(wall, wall + sign * 64, across - 32, across + 32),
                 floor - cell, floor),
                ('ceiling', fixture_rect(wall, wall + sign * 64, across - 32, across + 32),
                 floor + height, floor + height + cell),
            )
            breaches = [label for label, box, z0, z1 in wall_checks if not is_solid(box, z0, z1)]
            if breaches:
                hints = []
                if 'back' in breaches:
                    hints.append(f'>= {64 + cell}u solid wall depth')
                if left_label in breaches or right_label in breaches:
                    hints.append(f'>= {cell}u solid past pocket sides (+/-48u from snapped center)')
                if 'floor' in breaches and 'ceiling' in breaches:
                    hints.append(f'>= {cell}u solid seals below/above pocket')
                elif 'floor' in breaches:
                    hints.append(f'>= {cell}u solid seal below pocket')
                elif 'ceiling' in breaches:
                    hints.append(f'>= {cell}u solid seal above pocket')
                findings.append(
                    f"teleporter #{index}: tele_recess enclosure breached on {', '.join(breaches)} "
                    f"(need {'; '.join(hints)})"
                )
        else:
            backing_checks = (
                ('portal', fixture_rect(wall, wall + sign * cell, across - 32, across + 32),
                 floor, floor + height),
                ('crown', fixture_rect(wall, wall + sign * cell, across - 32, across + 32),
                 floor + height, floor + height + cell),
                (left_label, fixture_rect(wall, wall + sign * cell, across + left_sign * 32, across + left_sign * 48),
                 floor, floor + height),
                (right_label, fixture_rect(wall, wall + sign * cell, across + right_sign * 32, across + right_sign * 48),
                 floor, floor + height),
            )
            breaches = [label for label, box, z0, z1 in backing_checks if not is_solid(box, z0, z1)]
            if breaches:
                hints = []
                if any(label != 'crown' for label in breaches):
                    hints.append(f'>= {cell}u solid wall backing across 96u frame width')
                if 'crown' in breaches:
                    hints.append(f'>= {cell}u solid backing behind arch crown (height + {cell}u)')
                findings.append(
                    f"teleporter #{index}: tele_gate backing wall breached on {', '.join(breaches)} "
                    f"(need {'; '.join(hints)})"
                )

    exit_head = HEAD + Q2_SPAWN_Z_OFFSET if is_q2 else HEAD
    for index, entry in enumerate(d.get('teleports', [])):
        _rect, _floor, dx, dy, dz, angle = entry[:6]
        exit_clear = stance(dx, dy, dz, clearance=exit_head)
        if not exit_clear:
            findings.append(f'teleporter #{index}: destination lacks supported 32x32 / {exit_head}-unit player clearance')
        for kind, key in (('spawn', 'spawns'), ('team spawn', 'team_spawns')):
            for spawn_index, (spawn_x, spawn_y, spawn_z, *_rest) in enumerate(d.get(key, [])):
                if (abs(dx - spawn_x) < 32 and abs(dy - spawn_y) < 32 and
                        dz < spawn_z + HEAD and dz + HEAD > spawn_z):
                    findings.append(f'teleporter #{index}: destination overlaps {kind} #{spawn_index} standing player body (telefrag risk)')
        if not exit_clear:
            continue
        if is_q2:
            # Q2 misc_teleporter_dest clears player velocity and holds for 160 ms (g_misc.c:1636-1638);
            # there is no QW 300 u/s forward exit kick throwing players off nearby ledges.
            continue

        # Forward exit runway along `angle` (QuakeWorld 300 u/s exit kick)
        rad = math.radians(angle)
        fx, fy = math.cos(rad), math.sin(rad)
        cur_z = dz
        eps = 1e-3
        wall_hit = None
        drop_hit = None
        for dist in range(8, TELE_RUNWAY_DIST + 1, 8):
            px, py = dx + fx * dist, dy + fy * dist
            footprint = (px - 16 + eps, py - 16 + eps, px + 16 - eps, py + 16 - eps)
            fls = [walkable_floor(gaps, cur_z) for gaps in columns(footprint)]
            if any(f is None for f in fls):
                wall_hit = dist
                break
            min_f = min(fls)
            if dz - min_f >= TELE_RUNWAY_DROP:
                drop_hit = (dist, dz - min_f)
                break
            cur_z = max(fls)
        if wall_hit is not None:
            findings.append(
                f'teleporter #{index}: exit runway blocked by wall/low ceiling {wall_hit}u ahead '
                f'along angle {angle:g} (need {TELE_RUNWAY_DIST}u clear)'
            )
        elif drop_hit is not None:
            findings.append(
                f'teleporter #{index}: exit runway drops {drop_hit[1]:g}u at {drop_hit[0]}u ahead '
                f'along angle {angle:g} (max drop < {TELE_RUNWAY_DROP}u over {TELE_RUNWAY_DIST}u)'
            )

        # Lateral / nearby ledge-drop margin: unblocked >=64u drop within <48u of exit 32x32 bbox
        near_drop = None
        i0 = max(0, math.floor((dx - 16 - TELE_NEAR_MARGIN - xmin) / cell))
        i1 = min(nx, math.ceil((dx + 16 + TELE_NEAR_MARGIN - xmin) / cell))
        j0 = max(0, math.floor((dy - 16 - TELE_NEAR_MARGIN - ymin) / cell))
        j1 = min(ny, math.ceil((dy + 16 + TELE_NEAR_MARGIN - ymin) / cell))
        for gi in range(i0, i1):
            x0c, x1c = xmin + gi * cell, xmin + (gi + 1) * cell
            cx_ = x0c + cell / 2.0
            for gj in range(j0, j1):
                y0c, y1c = ymin + gj * cell, ymin + (gj + 1) * cell
                cy_ = y0c + cell / 2.0
                ddx = max(0.0, (dx - 16) - x1c, x0c - (dx + 16))
                ddy = max(0.0, (dy - 16) - y1c, y0c - (dy + 16))
                dbox = math.hypot(ddx, ddy)
                if dbox >= TELE_NEAR_MARGIN - 1e-6:
                    continue
                fl = walkable_floor(air[gi][gj], dz)
                if fl is None or dz - fl < TELE_NEAR_DROP:
                    continue
                # Skip drops separated from the exit bbox by a solid wall or parapet (> STEP tall)
                ex = min(max(cx_, dx - 16), dx + 16)
                ey = min(max(cy_, dy - 16), dy + 16)
                seg_len = math.hypot(cx_ - ex, cy_ - ey)
                steps = max(1, int(math.ceil(seg_len / 4.0)))
                walled_off = False
                for step_k in range(1, steps):
                    sx = ex + (cx_ - ex) * (step_k / steps)
                    sy = ey + (cy_ - ey) * (step_k / steps)
                    if walkable_floor(col_at(sx, sy), dz) is None:
                        walled_off = True
                        break
                if not walled_off:
                    cand = (dbox, dz - fl)
                    if near_drop is None or cand[0] < near_drop[0]:
                        near_drop = cand
        if near_drop is not None:
            findings.append(
                f'teleporter #{index}: drop of {near_drop[1]:g}u sits {near_drop[0]:.0f}u from '
                f'exit bbox (need >= {TELE_NEAR_MARGIN}u margin)'
            )

    for index, entry in enumerate(d.get('misc_teleporters', [])):
        tx, ty, tz, dx, dy, dz, _angle = _parse_misc_teleporter(entry)
        if not stance(tx, ty, tz):
            findings.append(f'misc_teleporter #{index}: source pad at {tx:g},{ty:g},{tz:g} lacks 32x32 / 56-unit player clearance')
        if not stance(dx, dy, dz, clearance=exit_head):
            findings.append(f'misc_teleporter #{index}: destination lacks supported 32x32 / {exit_head}-unit player clearance')
        for kind, key in (('spawn', 'spawns'), ('team spawn', 'team_spawns')):
            for spawn_index, (spawn_x, spawn_y, spawn_z, *_rest) in enumerate(d.get(key, [])):
                if (abs(dx - spawn_x) < 32 and abs(dy - spawn_y) < 32 and
                        dz < spawn_z + HEAD and dz + HEAD > spawn_z):
                    findings.append(f'misc_teleporter #{index}: destination overlaps {kind} #{spawn_index} standing player body (telefrag risk)')
    return findings


def check_map(d, min_prism_sep=DEFAULT_MIN_PRISM_SEP, quiet=False, game=None,
              mode='arena', race_max_gap=DEFAULT_RACE_MAX_GAP):
    if mode not in VALID_MODES:
        raise ValueError(f'unknown mode {mode!r} (expected one of {VALID_MODES})')
    race_max_gap = float(race_max_gap)
    if not math.isfinite(race_max_gap) or race_max_gap < 0:
        raise ValueError(f'race_max_gap must be finite and >= 0, got {race_max_gap}')
    gname, gspec = resolve_game(d, game=game)
    is_q2 = (gname == 'q2')
    step_h = gspec.step_height if gspec is not None else STEP
    head_h = int(gspec.standing_height) if gspec is not None else HEAD
    jump_h = int(gspec.jump_height) if (is_q2 and gspec is not None) else 40
    item_half = int(gspec.pickup_box.width // 2) if gspec is not None else ITEM_HALF
    key_item_labels = gspec.check_key_labels if gspec is not None else KEY_ITEM_LABELS

    C, XMIN, YMIN, NX, NY, BOT, TOP = (d[k] for k in ('C', 'XMIN', 'YMIN', 'NX', 'NY', 'BOT', 'TOP'))
    XMAX, YMAX = XMIN + NX * C, YMIN + NY * C
    qw_coord_bounds_exceeded = max(abs(XMIN), abs(XMAX), abs(YMIN), abs(YMAX), abs(BOT), abs(TOP)) > QW_COORD_LIMIT
    cols = d['cols']
    AIR = build_air(cols, NX, NY, BOT, TOP)

    def out(*args, **kw):
        if not quiet:
            print(*args, **kw)

    if qw_coord_bounds_exceeded:
        out(f'note: map bounds x={XMIN}..{XMAX}, y={YMIN}..{YMAX}, z={BOT}..{TOP} exceed standard QuakeWorld +/-{QW_COORD_LIMIT} network coordinate limit (requires sv_bigcoords 1 on mvdsv and float-coord clients; stay within +/-{QW_COORD_LIMIT} for default servers)')

    def solid_at(x, y, z):
        i, j = int((x - XMIN) // C), int((y - YMIN) // C)
        if not (0 <= i < NX and 0 <= j < NY):
            return True
        return not any(a < z < b for a, b in AIR[i][j])

    # Index liquid volumes by grid column (i, j) -> [(z0, z1, kind)]
    liq_cols = {}
    liq_name_warnings = []
    seen_bad_liq = set()
    liq_contents_map = d.get('liquid_contents') if isinstance(d.get('liquid_contents'), dict) else {}
    for entry in d.get('liquids', []):
        r, lz0, lz1, tex = entry[:4]
        if lz1 <= lz0:
            continue
        t_low = (tex or '').lower()
        raw_contents = entry[4] if len(entry) > 4 else liq_contents_map.get(tex)
        kind = liquid_kind(tex, game=gname, contents=raw_contents)
        if is_q2:
            if t_low.startswith('*'):
                if tex not in seen_bad_liq:
                    seen_bad_liq.add(tex)
                    liq_name_warnings.append(
                        f"Q2 liquid texture {tex!r} must not start with '*' (use .wal_json contents instead)"
                    )
            if kind is None:
                if tex not in seen_bad_liq:
                    seen_bad_liq.add(tex)
                    if raw_contents is not None:
                        liq_name_warnings.append(
                            f"Q2 liquid texture {tex!r} has .wal_json contents {raw_contents!r} "
                            f"(not WATER/LAVA/SLIME; compiles non-liquid in qbsp)"
                        )
                    elif not t_low:
                        liq_name_warnings.append(f'liquid texture {tex!r} is empty/invalid in Q2 mode')
                    else:
                        liq_name_warnings.append(
                            f"Q2 liquid texture {tex!r} has no .wal_json liquid contents metadata "
                            f"and is not a recognized water/lava/slime name (may compile solid in qbsp)"
                        )
                continue
        else:
            if kind is None:
                if tex not in seen_bad_liq:
                    seen_bad_liq.add(tex)
                    liq_name_warnings.append(
                        f"liquid texture {tex!r} does not start with '*' (compiles solid in qbsp)"
                    )
                continue
            if kind == 'water' and ('lava' in t_low[1:] or 'slime' in t_low[1:]):
                want = '*lava...' if 'lava' in t_low[1:] else '*slime...'
                if tex not in seen_bad_liq:
                    seen_bad_liq.add(tex)
                    liq_name_warnings.append(
                        f"liquid texture {tex!r} compiles as WATER in qbsp (rename to {want} for lava/slime)"
                    )
        i0 = max(0, int(math.floor((r[0] - XMIN) / C)))
        i1 = min(NX, int(math.ceil((r[2] - XMIN) / C)))
        j0 = max(0, int(math.floor((r[1] - YMIN) / C)))
        j1 = min(NY, int(math.ceil((r[3] - YMIN) / C)))
        for ci in range(i0, i1):
            cx = XMIN + ci * C + C / 2.0
            if not (r[0] <= cx < r[2]):
                continue
            for cj in range(j0, j1):
                cy = YMIN + cj * C + C / 2.0
                if r[1] <= cy < r[3]:
                    liq_cols.setdefault((ci, cj), []).append((lz0, lz1, kind))

    def hazard_at(i, j, z):
        vols = liq_cols.get((i, j))
        return bool(vols and any(k in ('lava', 'slime') and lz0 < z + head_h and lz1 > z for lz0, lz1, k in vols))

    def water_top_at(i, j, z, top_here=None):
        vols = liq_cols.get((i, j))
        if not vols:
            return None
        if top_here is None:
            top_here = next((b for a, b in AIR[i][j] if a == z), None)
            if top_here is None:
                return None
        wvols = sorted((lz0, lz1) for lz0, lz1, k in vols if k == 'water' and lz1 > z and lz0 < top_here)
        if not wvols:
            return None
        cur_top = None
        for lz0, lz1 in wvols:
            if cur_top is None:
                if lz0 <= z + 32:
                    cur_top = min(lz1, top_here)
            elif lz0 <= cur_top:
                cur_top = max(cur_top, min(lz1, top_here))
        return cur_top

    nodes = set()
    water_nodes = {}
    for i in range(NX):
        for j in range(NY):
            for a, b in AIR[i][j]:
                if a > BOT and b - a >= head_h:
                    if hazard_at(i, j, a):
                        continue
                    nodes.add((i, j, a))
                    wt = water_top_at(i, j, a, b)
                    if wt is not None:
                        water_nodes[(i, j, a)] = wt

    TELEPORTS = {}
    TELE_ONLY = {}
    TELE_VOLS = []
    TELE_BY_COL = {}
    PUSH_MAP = {}
    tele_meta_in = d.get('tele_meta') or {}
    tele_fixtures_in = d.get('tele_fixtures') or []

    def _tele_height(tidx):
        meta = tele_meta_in.get(str(tidx)) or tele_meta_in.get(tidx) or {}
        h = meta.get('height')
        if h is not None:
            return float(h)
        for fx in tele_fixtures_in:
            if fx.get('index') == tidx and fx.get('height') is not None:
                return float(fx['height'])
        return 72.0

    for tidx, (r, z, dx, dy, dz, ang) in enumerate(d.get('teleports', [])):
        dest = (int((dx - XMIN) // C), int((dy - YMIN) // C), dz)
        th = _tele_height(tidx)
        tz0, tz1 = float(z), float(z) + th
        TELE_VOLS.append((tidx, r, tz0, tz1, dest, (dx, dy, dz)))
        for i in range((r[0] - XMIN) // C, (r[2] - XMIN) // C):
            for j in range((r[1] - YMIN) // C, (r[3] - YMIN) // C):
                TELEPORTS[(i, j, z)] = dest
        i0 = max(0, int(math.floor((r[0] - XMIN) / C)))
        i1 = min(NX, int(math.ceil((r[2] - XMIN) / C)))
        j0 = max(0, int(math.floor((r[1] - YMIN) / C)))
        j1 = min(NY, int(math.ceil((r[3] - YMIN) / C)))
        for i in range(i0, i1):
            cx_ = XMIN + i * C + C / 2.0
            if not (r[0] <= cx_ < r[2]):
                continue
            for j in range(j0, j1):
                cy_ = YMIN + j * C + C / 2.0
                if not (r[1] <= cy_ < r[3]):
                    continue
                TELE_BY_COL.setdefault((i, j), []).append((tidx, tz0, tz1, dest))
                for a, _b in AIR[i][j]:
                    if (i, j, a) in nodes and tz0 < a + HEAD and tz1 > a:
                        TELE_ONLY.setdefault((i, j, a), []).append(dest)
    for (r, z, dx, dy, dz, ang) in d.get('pushes', []):
        dest = (int((dx - XMIN) // C), int((dy - YMIN) // C), dz)
        for i in range(int((r[0] - XMIN) // C), int((r[2] - XMIN) // C)):
            for j in range(int((r[1] - YMIN) // C), int((r[3] - YMIN) // C)):
                TELEPORTS[(i, j, z)] = dest
                PUSH_MAP[(i, j, z)] = dest
    if is_q2:
        # Q2 tele_gate emits misc_teleporter flush in front of the wall (pad center at wall - sign * 32)
        tlist = d.get('teleports', [])
        for fixture in d.get('tele_fixtures', []):
            if fixture.get('recess'):
                continue
            fidx = fixture.get('index')
            if fidx is None or not (0 <= fidx < len(tlist)):
                continue
            _r, fz, fdx, fdy, fdz, _fang = tlist[fidx][:6]
            dest = (int((fdx - XMIN) // C), int((fdy - YMIN) // C), fdz)
            normal_axis = 0 if fixture['side'].endswith('x') else 1
            sign = -1 if fixture['side'].startswith('-') else 1
            along = fixture['center'][1 - normal_axis]
            wall = fixture['center'][normal_axis]
            pad_n = wall - sign * 32
            tx, ty = (pad_n, along) if normal_axis == 0 else (along, pad_n)
            for i in range(int(math.floor((tx - 8 - XMIN) / C)), int(math.ceil((tx + 8 - XMIN) / C))):
                for j in range(int(math.floor((ty - 8 - YMIN) / C)), int(math.ceil((ty + 8 - YMIN) / C))):
                    TELEPORTS[(i, j, fz)] = dest
    for entry in d.get('misc_teleporters', []):
        tx, ty, tz, dx, dy, dz, _ang = _parse_misc_teleporter(entry)
        dest = (int((dx - XMIN) // C), int((dy - YMIN) // C), dz)
        for i in range(int(math.floor((tx - 8 - XMIN) / C)), int(math.ceil((tx + 8 - XMIN) / C))):
            for j in range(int(math.floor((ty - 8 - YMIN) / C)), int(math.ceil((ty + 8 - YMIN) / C))):
                TELEPORTS[(i, j, int(tz))] = dest

    def _clear_band(p, q, zlo, zhi):
        return (0 <= p < NX and 0 <= q < NY
                and any(lo <= zlo and hi >= zhi for lo, hi in AIR[p][q]))

    def _neighbours_walk(n, step=step_h, max_gap=None, check_tele=False):
        i, j, z = n
        top_here = next((b for a, b in AIR[i][j] if a == z), None)
        if top_here is None:          # not a floor cell (e.g. a spawn placed inside solid)
            return
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a2, b2 = i + di, j + dj
            if not (0 <= a2 < NX and 0 <= b2 < NY):
                continue
            for a, b in AIR[a2][b2]:
                if a <= BOT or a > z + step:
                    continue
                if b < max(a, z) + head_h or top_here < a + head_h:
                    continue
                if a > z:
                    # Step/jump up: 32-wide hull needs >32u clear behind the riser at [a, a + head_h]
                    # (3 cells on the 16-grid: (i, j) already checked, plus 2 more behind it).
                    if not (_clear_band(i - di, j - dj, a, a + head_h)
                            and _clear_band(i - 2 * di, j - 2 * dj, a, a + head_h)):
                        continue
                elif a < z:
                    # Step/drop down: 32-wide hull stays at z until >32u past the upper edge
                    # (3 cells on the lower side: (a2, b2) already checked, plus 2 more past it).
                    if not (_clear_band(i + 2 * di, j + 2 * dj, z, z + head_h)
                            and _clear_band(i + 3 * di, j + 3 * dj, z, z + head_h)):
                        continue
                if (a2, b2, a) in nodes:
                    yield (a2, b2, a)
        if step > step_h:
            # running jump across a real gap (floor at least 24 lower): up to 96u in arena mode,
            # or up to max_gap clear pit width (default 256u) in race mode for bhop / pre-strafe jumps.
            if max_gap is None:
                max_dist = 96 // C
                drop_lo = 128
                rise_hi = 8
            else:
                # Clear pit width between takeoff cell i and landing cell i + dist is (dist - 1) * C,
                # so a 256u pit spans 16 empty cells between takeoff and landing (dist = 17).
                max_dist = (int(max_gap // C) + 1) if max_gap >= C else 0
                drop_lo = 256
                rise_hi = 32
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                for dist in range(2, max_dist + 1):
                    p, q = i + dist * di, j + dist * dj
                    if not (0 <= p < NX and 0 <= q < NY):
                        break
                    land = [a for a, b in AIR[p][q] if z - drop_lo <= a <= z + rise_hi and b - a >= head_h and (p, q, a) in nodes]
                    mid_air = []
                    for k in range(1, dist):
                        mi, mj = i + k * di, j + k * dj
                        span = next(
                            (
                                (lo, hi) for lo, hi in AIR[mi][mj]
                                if hi >= z + head_h and (
                                    lo <= z - 24
                                    or (
                                        check_tele and lo <= z and (
                                            (mi, mj, lo) in TELE_ONLY
                                            or any(tz0 < lo + head_h and tz1 > lo
                                                   for _tidx, tz0, tz1, _ in TELE_BY_COL.get((mi, mj), ()))
                                        )
                                    )
                                )
                            ),
                            None,
                        )
                        if span is None:
                            mid_air = None
                            break
                        mid_air.append(span)
                    if mid_air is None:
                        break
                    for a in land:
                        if check_tele and TELE_BY_COL:
                            land_dests = {
                                dst_ for _tidx, tz0_, tz1_, dst_ in TELE_BY_COL.get((p, q), ())
                                if tz0_ < a + HEAD and tz1_ > a
                            }
                            arc_end = a
                            if a < z:
                                # On a descending jump, _race_neigh_weighted() redirects to the
                                # highest trigger over the landing column; match its effective
                                # destination and target height so earlier triggers cannot be
                                # skipped by matching a lower floor trigger beneath a portal.
                                m_hi = next((b_ for a_, b_ in AIR[p][q] if a_ == a), z + HEAD)
                                z_lim = min(z + HEAD, m_hi)
                                over = [
                                    ((tz1_ > z, min(tz1_, z)), dst_)
                                    for _tidx, tz0_, tz1_, dst_ in TELE_BY_COL.get((p, q), ())
                                    if tz0_ < z_lim and tz1_ > a
                                ]
                                if over:
                                    top = max(k_ for k_, _ in over)
                                    land_dests = {dst_ for k_, dst_ in over if k_ == top}
                                    if len(land_dests) != 1:
                                        continue
                                    arc_end = top[1]
                            hit_tele = False
                            for k in range(1, dist):
                                mi, mj = i + k * di, j + k * dj
                                tvols = TELE_BY_COL.get((mi, mj))
                                if not tvols:
                                    continue
                                air_lo, air_hi = mid_air[k - 1]
                                zf = _jump_arc_z(z, arc_end, k / dist)
                                hit_land = False
                                for _tidx, tz0, tz1, _dst in tvols:
                                    if tz0 >= air_hi or tz1 <= air_lo:
                                        continue
                                    touched = (
                                        (tz0 < zf + HEAD and tz1 > zf)
                                        or (tz0 < z + HEAD and tz1 > z and air_hi < tz1 + HEAD)
                                    )
                                    if not touched:
                                        continue
                                    if _dst in land_dests:
                                        hit_land = True
                                    else:
                                        hit_tele = True
                                        break
                                if hit_tele:
                                    break
                                if hit_land:
                                    # First trigger touched wins: accept only when every trigger at
                                    # the landing spot shares one destination (no competing reset).
                                    hit_tele = len(land_dests) != 1
                                    break
                            if hit_tele:
                                continue
                        yield (p, q, a)

    def _neighbours_swim(n):
        w_top = water_nodes.get(n)
        if w_top is None:
            return
        i, j, z = n
        top_here = next((b for a, b in AIR[i][j] if a == z), None)
        if top_here is None:
            return
        z_swim_max = min(w_top, top_here - head_h)
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a2, b2 = i + di, j + dj
            if not (0 <= a2 < NX and 0 <= b2 < NY):
                continue
            for a, b in AIR[a2][b2]:
                if a <= z + step_h or a > z_swim_max + 32:
                    continue
                if b < a + head_h or top_here < a + head_h:
                    continue
                # Swim-out up onto a ledge: match _neighbours_walk's 32-wide hull rule
                # (>32u clear behind the riser at [a, a + head_h]: 3 cells on the 16-grid).
                if not (_clear_band(i - di, j - dj, a, a + head_h)
                        and _clear_band(i - 2 * di, j - 2 * dj, a, a + head_h)):
                    continue
                if (a2, b2, a) in nodes:
                    yield (a2, b2, a)

    def neighbours(n, step=step_h):
        yield from _neighbours_walk(n, step)
        yield from _neighbours_swim(n)
        if n in TELEPORTS and TELEPORTS[n] in nodes:
            yield TELEPORTS[n]

    def _race_neigh_weighted(n, step=jump_h, max_gap=None):
        if n in TELE_ONLY:
            for dst in TELE_ONLY[n]:
                if dst in nodes:
                    yield dst, True
            return
        _ni, _nj, nz = n
        for m in _neighbours_walk(n, step, max_gap=max_gap, check_tele=True):
            # First-trigger precedence on drops / descending jumps: an elevated trigger
            # above a lower floor (dry or trigger-covered) intercepts the fall first.
            if m[2] < nz:
                tvols = TELE_BY_COL.get((m[0], m[1]))
                if tvols:
                    m_hi = next((b for a, b in AIR[m[0]][m[1]] if a == m[2]), nz + head_h)
                    z_lim = min(nz + head_h, m_hi)
                    hits = [
                        ((tz1 > nz, min(tz1, nz)), dst)
                        for _tidx, tz0, tz1, dst in tvols
                        if tz0 < z_lim and tz1 > m[2]
                    ]
                    if hits:
                        first = max(k_ for k_, _ in hits)
                        caught_dests = {dst for k_, dst in hits if k_ == first}
                        if len(caught_dests) == 1:
                            if not (m in TELE_ONLY and set(TELE_ONLY[m]) == caught_dests):
                                dst = next(iter(caught_dests))
                                if dst in nodes:
                                    yield dst, True
                                continue
                        else:
                            # Competing triggers with different destinations tied at first touch.
                            continue
            yield m, False
        for m in _neighbours_swim(n):
            yield m, False
        if n in PUSH_MAP and PUSH_MAP[n] in nodes:
            yield PUSH_MAP[n], False

    def _race_neigh(n, step=jump_h, max_gap=None):
        for m, _is_tele in _race_neigh_weighted(n, step, max_gap=max_gap):
            yield m

    def race_walk_neighbours_weighted(n, step=jump_h):
        walk_gap = None if race_max_gap >= 96 else race_max_gap
        yield from _race_neigh_weighted(n, step, max_gap=walk_gap)

    def race_neighbours_weighted(n, step=jump_h):
        yield from _race_neigh_weighted(n, step, max_gap=race_max_gap)

    def race_neighbours(n, step=jump_h):
        yield from _race_neigh(n, step, max_gap=race_max_gap)

    def bfs(start, step=step_h):
        seen = {start: 0}
        q = deque([start])
        while q:
            n = q.popleft()
            for m in neighbours(n, step):
                if m not in seen:
                    seen[m] = seen[n] + 1
                    q.append(m)
        return seen

    def _dijk_grid(start, neigh_fn, step=40):
        if start not in nodes:
            return {}
        dist = {start: 0.0}
        h = [(0.0, start)]
        while h:
            du, u = heapq.heappop(h)
            if du > dist.get(u, 1e18):
                continue
            ui, uj, _uz = u
            for v, is_tele in neigh_fn(u, step):
                w = 0.0 if is_tele else math.hypot((v[0] - ui) * C, (v[1] - uj) * C)
                nd = du + w
                if nd < dist.get(v, 1e18):
                    dist[v] = nd
                    heapq.heappush(h, (nd, v))
        return dist

    def _bfs_multi(starts, neigh_fn, step=STEP):
        seen = {}
        q = deque()
        for st in starts:
            if st in nodes and st not in seen:
                seen[st] = 0
                q.append(st)
        while q:
            n = q.popleft()
            for m in neigh_fn(n, step):
                if m not in seen:
                    seen[m] = seen[n] + 1
                    q.append(m)
        return seen

    spawns = d['spawns']
    problems = list(liq_name_warnings)
    spawn_head = head_h + Q2_SPAWN_Z_OFFSET if is_q2 else head_h

    def _spawn_headroom_ok(ci, cj, cz):
        if (ci, cj, cz) not in nodes:
            return False
        if spawn_head <= head_h:
            return True
        return any(a == cz and b - a >= spawn_head for a, b in AIR[ci][cj])

    if is_q2:
        if not spawns:
            problems.append('no info_player_deathmatch spawns')
        if 'player_starts' in d:
            pstarts = d.get('player_starts') or []
            if not pstarts:
                problems.append('missing info_player_start (required by Yamagi Quake II)')
            else:
                for idx_ps, ps in enumerate(pstarts):
                    sx, sy, sz = ps[:3]
                    si, sj = int((sx - XMIN) // C), int((sy - YMIN) // C)
                    ps_ok = True
                    ps_haz = False
                    ps_sub = False
                    ps_low_ceil = False
                    for di in (-1, 0):
                        for dj in (-1, 0):
                            if hazard_at(si + di, sj + dj, sz):
                                ps_haz = True
                            wt = water_nodes.get((si + di, sj + dj, sz))
                            if wt is not None and wt > sz + 24:
                                ps_sub = True
                            if not _spawn_headroom_ok(si + di, sj + dj, sz):
                                ps_ok = False
                                if (si + di, sj + dj, sz) in nodes:
                                    ps_low_ceil = True
                    if not ps_ok:
                        if ps_haz:
                            reason = ' (in lava/slime)'
                        elif ps_low_ceil:
                            reason = f' (need >= {spawn_head}u headroom for Q2 +10u spawn offset)'
                        else:
                            reason = ''
                        problems.append(f'info_player_start #{idx_ps} at {sx},{sy},{sz} lacks floor/clearance{reason}')
                    elif ps_sub:
                        problems.append(f'info_player_start #{idx_ps} at {sx},{sy},{sz} is submerged in water')
    snodes = []
    for x, y, z, ang, lab in spawns:
        i, j = int((x - XMIN) // C), int((y - YMIN) // C)
        ok = True
        in_hazard = False
        submerged = False
        low_ceil = False
        for di in (-1, 0):
            for dj in (-1, 0):
                if hazard_at(i + di, j + dj, z):
                    in_hazard = True
                wt = water_nodes.get((i + di, j + dj, z))
                if wt is not None and wt > z + 24:
                    submerged = True
                if not _spawn_headroom_ok(i + di, j + dj, z):
                    ok = False
                    if (i + di, j + dj, z) in nodes:
                        low_ceil = True
        if not ok:
            if in_hazard:
                reason = ' (in lava/slime)'
            elif low_ceil:
                reason = f' (need >= {spawn_head}u headroom for Q2 +10u spawn offset)'
            else:
                reason = ''
            problems.append(f'spawn {lab} at {x},{y},{z} lacks floor/clearance{reason}')
        elif submerged:
            problems.append(f'spawn {lab} at {x},{y},{z} is submerged in water')
        if (i, j, z) not in nodes:                    # v2: inside solid / off the floor - report, don't crash
            alt = [(i + di, j + dj, z) for di in (-1, 0) for dj in (-1, 0) if (i + di, j + dj, z) in nodes]
            problems.append(f'spawn {lab} at {x},{y},{z} is not on a floor cell' + (' (using a neighbour)' if alt else ''))
            snodes.append(alt[0] if alt else (i, j, z))
            continue
        snodes.append((i, j, z))

    race_routes_in = d.get('race_routes') or []
    race_route_reports = []
    race_problems = []
    race_node_cells = []
    race_poi_cells = set()
    race_live_goals = set()

    def _resolve_point_node(x, y, z):
        i, j = int((x - XMIN) // C), int((y - YMIN) // C)
        for di, dj in ((0, 0), (-1, 0), (0, -1), (-1, -1), (1, 0), (0, 1), (1, 1), (-1, 1), (1, -1)):
            cand = (i + di, j + dj, z)
            if cand in nodes:
                return cand
        return None

    if mode == 'race':
        if len(race_routes_in) > KTX_MAX_ROUTES:
            race_problems.append(
                f'too many race routes: {len(race_routes_in)} (KTX limit is {KTX_MAX_ROUTES})'
            )
        for ridx, rt in enumerate(race_routes_in):
            rname = rt.get('name') or f'route_{ridx + 1}'
            rnodes_raw = rt.get('nodes') or []
            wmode = rt.get('weapon_mode', 'no')
            fmode = rt.get('falsestart', 'no')
            timeout = rt.get('timeout', 60)
            if len(rnodes_raw) < 2:
                race_problems.append(f'route {rname!r}: needs at least 2 nodes (start and finish), got {len(rnodes_raw)}')
            elif len(rnodes_raw) > KTX_MAX_ROUTE_NODES:
                race_problems.append(
                    f'route {rname!r}: {len(rnodes_raw)} nodes exceeds KTX limit ({KTX_MAX_ROUTE_NODES})'
                )
            if wmode not in KTX_WEAPON_MODES:
                race_problems.append(f'route {rname!r}: invalid weapon_mode {wmode!r} (expected {KTX_WEAPON_MODES})')
            if fmode not in KTX_FALSESTART_MODES:
                race_problems.append(f'route {rname!r}: invalid falsestart {fmode!r} (expected {KTX_FALSESTART_MODES})')
            if not (1 <= float(timeout) <= 999):
                race_problems.append(f'route {rname!r}: timeout {timeout} out of KTX range 1..999')

            resolved = []
            for nidx, pt in enumerate(rnodes_raw):
                nx_, ny_, nz_ = pt[0], pt[1], pt[2]
                nlab = 'start' if nidx == 0 else ('finish' if nidx == len(rnodes_raw) - 1 else f'cp{nidx}')
                ci, cj = int((nx_ - XMIN) // C), int((ny_ - YMIN) // C)
                foot_ok = all((ci + di, cj + dj, nz_) in nodes for di in (-1, 0) for dj in (-1, 0))
                cell = _resolve_point_node(nx_, ny_, nz_)
                if cell is None:
                    race_problems.append(f'route {rname!r} {nlab} at ({nx_},{ny_},{nz_}): no walkable floor/clearance')
                elif not foot_ok:
                    race_problems.append(f'route {rname!r} {nlab} at ({nx_},{ny_},{nz_}): 32x32 footprint clips wall/hazard')
                if cell is not None:
                    race_node_cells.append(cell)
                    for di in (-1, 0):
                        for dj in (-1, 0):
                            if (ci + di, cj + dj, nz_) in nodes:
                                race_poi_cells.add((ci + di, cj + dj, nz_))
                    race_poi_cells.add(cell)
                resolved.append((nlab, (nx_, ny_, nz_), cell))

            segs = []
            for k in range(len(resolved) - 1):
                src_lab, src_pt, src_c = resolved[k]
                dst_lab, dst_pt, dst_c = resolved[k + 1]
                straight = math.hypot(dst_pt[0] - src_pt[0], dst_pt[1] - src_pt[1])
                dz_seg = dst_pt[2] - src_pt[2]
                via = 'unreached'
                dist_u = None
                if src_c is not None and dst_c is not None:
                    w_dist = _dijk_grid(src_c, race_walk_neighbours_weighted, step=jump_h)
                    if dst_c in w_dist:
                        via = 'walk'
                        dist_u = round(w_dist[dst_c])
                    else:
                        r_dist = _dijk_grid(src_c, race_neighbours_weighted, step=jump_h)
                        if dst_c in r_dist:
                            via = 'momentum-gap'
                            dist_u = round(r_dist[dst_c])
                if via == 'unreached':
                    race_problems.append(
                        f'route {rname!r} segment {src_lab}->{dst_lab} unreachable within {race_max_gap:g}u gap '
                        f'(straight {straight:.0f}u, dz={dz_seg:+g}u)'
                    )
                    if src_c is not None:
                        race_live_goals.add(src_c)
                segs.append(dict(
                    src=src_lab, dst=dst_lab, via=via,
                    straight=round(straight), dz=dz_seg, dist=dist_u,
                    walk_s=round(dist_u / RACE_WALK_SPEED, 1) if dist_u is not None else None,
                    bhop_s=round(dist_u / RACE_BHOP_SPEED, 1) if dist_u is not None else None,
                ))
            if resolved and resolved[-1][2] is not None:
                race_live_goals.add(resolved[-1][2])
            race_route_reports.append(dict(
                name=rname, desc=rt.get('desc', ''), nodes=len(rnodes_raw),
                weapon_mode=wmode, falsestart=fmode, timeout=timeout, segments=segs,
            ))

        reach_seeds = [s for s in snodes if s in nodes] + race_node_cells
        r0 = _bfs_multi(reach_seeds, race_neighbours, step=jump_h) if reach_seeds else {}
        area = len(r0) * C * C
        _perch = lambda n: any(r[0] <= XMIN + n[0] * C < r[2] and r[1] <= YMIN + n[1] * C < r[3] and n[2] == pz
                               for r, pz in d.get('perches', []))
        unreached = [n for n in nodes if n not in r0 and n[2] > BOT and not _perch(n)]
        out(f'race mode (max gap {race_max_gap:g}u): reachable course floor {area / 1e6:.2f} M sq units '
            f'({len(r0)} cells); unreached floor cells: {len(unreached)}')
        if unreached:
            zs = {}
            for n in unreached:
                zs[n[2]] = zs.get(n[2], 0) + 1
            out('  unreached by height:', dict(sorted(zs.items())))
        if len(spawns) >= 2:
            min_d = min((math.dist(p[:2], q[:2]), p[4], q[4]) for p, q in itertools.combinations(spawns, 2))
            out(f'spawns: {len(spawns)}; closest pair {min_d[1]} / {min_d[2]} at {min_d[0]:.0f} units (clustered start spawns allowed)')
        else:
            out(f'spawns: {len(spawns)}')
        if race_route_reports:
            for rr in race_route_reports:
                out(f"race route {rr['name']!r}: {rr['nodes']} nodes (weapon={rr['weapon_mode']}, falsestart={rr['falsestart']}, timeout={rr['timeout']}s)")
                for seg in rr['segments']:
                    if seg['dist'] is not None:
                        out(f"  {seg['src']} -> {seg['dst']}: {seg['via']} ({seg['dist']}u; ~{seg['walk_s']}s @320 / ~{seg['bhop_s']}s @550, dz={seg['dz']:+g})")
                    else:
                        out(f"  {seg['src']} -> {seg['dst']}: UNREACHED (straight {seg['straight']}u, dz={seg['dz']:+g})")
        else:
            out('race routes: none declared (add race_route() for directed start->finish and relaxed trap checks)')
        problems.extend(race_problems)
        out('PROBLEMS:' if problems else 'no spawn/route problems')
        for p in problems:
            out('  -', p)
    else:
        reach_list = [bfs(s) for s in snodes]
        for (s, lab), r in zip(zip(snodes, [s[4] for s in spawns]), reach_list):
            missing = [spawns[k][4] for k, t in enumerate(snodes) if t not in r]
            if missing:
                problems.append(f'from {lab} cannot walk to: {missing}')

        r0 = reach_list[0] if reach_list else {}
        if is_q2 and d.get('team_spawns'):
            for idx_ts, ts in enumerate(d['team_spawns']):
                tx, ty, tz = ts[:3]
                team_id = ts[4] if len(ts) > 4 else idx_ts
                ti, tj = int((tx - XMIN) // C), int((ty - YMIN) // C)
                ts_ok = True
                ts_haz = False
                ts_sub = False
                ts_low_ceil = False
                for di in (-1, 0):
                    for dj in (-1, 0):
                        if hazard_at(ti + di, tj + dj, tz):
                            ts_haz = True
                        wt = water_nodes.get((ti + di, tj + dj, tz))
                        if wt is not None and wt > tz + 24:
                            ts_sub = True
                        if not _spawn_headroom_ok(ti + di, tj + dj, tz):
                            ts_ok = False
                            if (ti + di, tj + dj, tz) in nodes:
                                ts_low_ceil = True
                if not ts_ok:
                    if ts_haz:
                        reason = ' (in lava/slime)'
                    elif ts_low_ceil:
                        reason = f' (need >= {spawn_head}u headroom for Q2 +10u spawn offset)'
                    else:
                        reason = ''
                    problems.append(f'info_player_team{team_id} at {tx},{ty},{tz} lacks floor/clearance{reason}')
                elif ts_sub:
                    problems.append(f'info_player_team{team_id} at {tx},{ty},{tz} is submerged in water')
                elif r0 and (ti, tj, tz) not in r0:
                    problems.append(f'info_player_team{team_id} at {tx},{ty},{tz} is unreachable from deathmatch spawns')
        area = len(r0) * C * C
        _perch = lambda n: any(r[0] <= XMIN + n[0] * C < r[2] and r[1] <= YMIN + n[1] * C < r[3] and n[2] == pz
                               for r, pz in d.get('perches', []))
        unreached = [n for n in nodes if n not in r0 and n[2] > BOT and not _perch(n)]
        out(f'walkable floor reachable on foot: {area / 1e6:.2f} M sq units ({len(r0)} cells); '
            f'unreached floor cells: {len(unreached)}')
        if unreached:
            zs = {}
            for n in unreached:
                zs[n[2]] = zs.get(n[2], 0) + 1
            out('  unreached by height:', dict(sorted(zs.items())))

        # sightlines between spawns (eye = origin+22 = floor+46)
        vis_pairs = []
        for (a, b) in itertools.combinations(range(len(spawns)), 2):
            xa, ya, za = spawns[a][:3]
            xb, yb, zb = spawns[b][:3]
            za += 46
            zb += 46
            dist = math.dist((xa, ya, za), (xb, yb, zb))
            steps = max(1, int(dist // 4))
            clear = all(not solid_at(xa + (xb - xa) * t / steps, ya + (yb - ya) * t / steps, za + (zb - za) * t / steps)
                        for t in range(1, steps))
            if clear:
                vis_pairs.append((spawns[a][4], spawns[b][4], int(dist)))
        if len(spawns) >= 2:
            min_d = min((math.dist(p[:2], q[:2]), p[4], q[4]) for p, q in itertools.combinations(spawns, 2))
            out(f'spawns: {len(spawns)}; closest pair {min_d[1]} / {min_d[2]} at {min_d[0]:.0f} units')
        else:
            out(f'spawns: {len(spawns)}')
        out(f'spawn pairs with line of sight: {len(vis_pairs)}')
        for p in vis_pairs:
            out('   ', p)
        out('PROBLEMS:' if problems else 'no spawn/connectivity problems')
        for p in problems:
            out('  -', p)

    # ---------------------------------------------------------------- items
    items = d.get('items', [])
    iprob = []
    if items and snodes:
        jump = r0 if mode == 'race' else bfs(snodes[0], step=jump_h)
        prisms_ = d.get('prisms', [])
        resolved_items = []
        for cls, x, y, z, flags, lab in items:
            item_spec = gspec.resolve_item(cls, flags, include_ctf=True) if gspec is not None else None
            eff_lab = lab or (item_spec.label if item_spec is not None else cls)
            if is_q2:
                if cls == 'weapon_blaster':
                    iprob.append(f'{eff_lab} at {x},{y},{z}: weapon_blaster cannot be placed in Q2 (no world_model)')
                elif item_spec is None:
                    iprob.append(f'{eff_lab} at {x},{y},{z}: unknown Q2 item classname {cls!r}')
                if flags:
                    iprob.append(f'{eff_lab} at {x},{y},{z}: Q2 SpawnItem() zeroes spawnflags (flags={flags} on {cls})')
            resolved_items.append((cls, x, y, z, flags, eff_lab, item_spec))
            i, j = int((x - XMIN) // C), int((y - YMIN) // C)
            cells_ = [(i + di, j + dj, z) for di in (-1, 0) for dj in (-1, 0)]
            margin = [(i + di, j + dj, z) for di in (-2, -1, 0, 1) for dj in (-2, -1, 0, 1)]
            # Test item's pickup footprint directly against prism polygons (a later carve()
            # overlapping a prism erases its 'diag' grid stand-in while the brush remains).
            item_box = [(x - item_half, y - item_half), (x + item_half, y - item_half),
                        (x + item_half, y + item_half), (x - item_half, y + item_half)]
            prism_hit = None
            for pidx, (P, pz0, pz1, pkind) in enumerate(prisms_):
                if pz1 <= z or pz0 >= z + head_h:
                    continue
                dist = poly_poly_dist(item_box, P)
                if dist < 16.0 - 1e-6:
                    area = poly_clip_area(item_box, P) if dist <= 1e-6 else 0.0
                    cand = (dist, -area, pidx, pkind or 'wall', pz0, pz1)
                    if prism_hit is None or cand[:2] < prism_hit[:2]:
                        prism_hit = cand
            if prism_hit is not None and prism_hit[0] <= 1e-6:
                verb = 'clips' if -prism_hit[1] > 1e-6 else 'touches'
                iprob.append(f'{eff_lab} at {x},{y},{z}: {verb} prism #{prism_hit[2]} ({prism_hit[3]}, z={prism_hit[4]}..{prism_hit[5]})')
            elif not all(c in nodes for c in cells_):
                iprob.append(f'{eff_lab} at {x},{y},{z}: no floor/clearance under item')
            elif not all(c in nodes for c in margin):
                iprob.append(f'{eff_lab} at {x},{y},{z}: touches a wall/step edge (servers drop such items)')
            elif prism_hit is not None:
                iprob.append(f'{eff_lab} at {x},{y},{z}: within {prism_hit[0]:.1f}u of prism #{prism_hit[2]} ({prism_hit[3]}, z={prism_hit[4]}..{prism_hit[5]})')
            elif any(r[0] <= x < r[2] and r[1] <= y < r[3] and z == pz for r, pz in d.get('perches', [])):
                out(f'  note: {eff_lab} at {x},{y},{z} is on a hook-only perch (by design)')
            elif not any(c in jump for c in cells_):
                iprob.append(f'{eff_lab} at {x},{y},{z}: unreachable even with jumps')
            elif not any(c in r0 for c in cells_):
                out(f'  note: {eff_lab} at {x},{y},{z} needs a jump')
        for r, pz in d.get('perches', []):
            pc = [(i, j, pz) for i in range(int((r[0] - XMIN) // C), int((r[2] - XMIN) // C))
                  for j in range(int((r[1] - YMIN) // C), int((r[3] - YMIN) // C))]
            if not any(c in nodes for c in pc):
                iprob.append(f'perch {r} @{pz}: no standing room')
            elif any(c in jump for c in pc):
                iprob.append(f'perch {r} @{pz}: reachable with a plain jump (not hook-only)')
        for a, b in itertools.combinations(resolved_items, 2):
            if a[3] == b[3] and math.dist(a[1:3], b[1:3]) < 48:
                iprob.append(f'items overlap: {a[5]} {a[1:4]} / {b[5]} {b[1:4]}')
        for it in resolved_items:
            for sp in spawns:
                if abs(it[3] - sp[2]) < 48 and math.dist(it[1:3], sp[:2]) < 72:
                    iprob.append(f'{it[5]} at {it[1:4]} sits on spawn {sp[4]}')
        out('items:', dict(Counter(it[5] for it in resolved_items)))
        groups = {}
        for cls, x, y, z, flags, eff_lab, item_spec in resolved_items:
            is_key_weapon = (cls.startswith('weapon_') and (not is_q2 or item_spec is not None))
            if is_key_weapon or eff_lab in key_item_labels:
                i, j = int((x - XMIN) // C), int((y - YMIN) // C)
                groups.setdefault(eff_lab, []).append((i, j, z))
        out('walk distance from each spawn to nearest (units, jumps allowed):')
        hdr = sorted(groups)
        out('   %-12s' % 'spawn' + ''.join('%6s' % h for h in hdr))
        for sn, sp in zip(snodes, spawns):
            dist = bfs(sn, step=jump_h)
            row = []
            for h in hdr:
                ds = [dist[c] for g in groups[h] for c in [(g[0] + di, g[1] + dj, g[2]) for di in (-1, 0) for dj in (-1, 0)] if c in dist]
                row.append('%6d' % (min(ds) * C) if ds else '     -')
            out('   %-12s' % sp[4] + ''.join(row))
        out('ITEM PROBLEMS:' if iprob else 'no item problems')
        for p in iprob:
            out('  -', p)

    # ---------------------------------------------------------------- traps
    active_neigh = race_neighbours if mode == 'race' else neighbours
    if mode == 'race':
        reach = r0
    else:
        reach = bfs(snodes[0], step=jump_h) if snodes else {}
    trap_groups = []
    reset_tele_problems = []
    if reach:
        radj = {}
        for n in reach:
            for m in active_neigh(n, jump_h):
                radj.setdefault(m, []).append(n)
        if mode == 'race' and race_live_goals:
            live_seeds = [g for g in race_live_goals if g in reach]
        else:
            live_seeds = [snodes[0]] if (snodes and snodes[0] in reach) else []
        back = set(live_seeds)
        q = deque(live_seeds)
        while q:
            n = q.popleft()
            for m in radj.get(n, []):
                if m not in back:
                    back.add(m)
                    q.append(m)
        traps = [n for n in reach if n not in back]
        if not traps:
            if mode == 'race' and race_live_goals:
                out('no traps: every reachable spot reaches course finish or a valid reset/stage exit')
            else:
                out('no traps: every reachable spot has a walk/jump route back')
        else:
            trapset = set(traps)
            seen = set()
            for t in traps:
                if t in seen:
                    continue
                grp, qq = [], deque([t])
                seen.add(t)
                while qq:
                    n = qq.popleft()
                    grp.append(n)
                    i, j, z = n
                    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        m = (i + di, j + dj, z)
                        if m in trapset and m not in seen:
                            seen.add(m)
                            qq.append(m)
                trap_groups.append(grp)
            if mode == 'race' and race_live_goals:
                out(f'TRAPS: {len(trap_groups)} area(s) with no path to finish or reset teleporter:')
            else:
                out(f'TRAPS: {len(trap_groups)} area(s) you can get into but not out of without a rocket jump:')
            for g in sorted(trap_groups, key=len, reverse=True):
                xs = [XMIN + i * C for i, j, z in g]
                ys = [YMIN + j * C for i, j, z in g]
                out(f'  - floor {g[0][2]}: x {min(xs)}..{max(xs) + C}, y {min(ys)}..{max(ys) + C} ({len(g)} cells)')
        if mode == 'race':
            reach_by_col = {}
            for ri, rj, rz in reach:
                reach_by_col.setdefault((ri, rj), []).append(rz)
            max_fall_k = max(8, int(math.ceil(race_max_gap / C)) + 1)

            def _tele_trigger_reachable(tr, tz0, tz1):
                i0 = max(0, int(math.floor((tr[0] - XMIN) / C)))
                i1 = min(NX, int(math.ceil((tr[2] - XMIN) / C)))
                j0 = max(0, int(math.floor((tr[1] - YMIN) / C)))
                j1 = min(NY, int(math.ceil((tr[3] - YMIN) / C)))
                trig_cols = []
                for ci in range(i0, i1):
                    cx_ = XMIN + ci * C + C / 2.0
                    if not (tr[0] <= cx_ < tr[2]):
                        continue
                    for cj in range(j0, j1):
                        cy_ = YMIN + cj * C + C / 2.0
                        if not (tr[1] <= cy_ < tr[3]):
                            continue
                        for rz in reach_by_col.get((ci, cj), ()):
                            if tz0 < rz + HEAD and tz1 > rz:
                                return True
                        air_spans = [(a, b) for a, b in AIR[ci][cj] if b - a >= HEAD and a < tz1 and b > tz0]
                        if air_spans:
                            trig_cols.append((ci, cj, air_spans))
                # Check fall/jump-in entry from reachable floor (covers lava/slime pits & elevated triggers).
                for ci, cj, air_spans in trig_cols:
                    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        for k in range(1, max_fall_k + 1):
                            pi, pj = ci + k * di, cj + k * dj
                            if not (0 <= pi < NX and 0 <= pj < NY) or not AIR[pi][pj]:
                                break
                            rzs = reach_by_col.get((pi, pj))
                            if not rzs:
                                continue
                            for uz in rzs:
                                if not all(_clear_band(ci + m * di, cj + m * dj, uz, uz + HEAD) for m in range(1, k)):
                                    continue
                                top_u = next((ub for ua, ub in AIR[pi][pj] if ua == uz), None)
                                for a, b in air_spans:
                                    if a <= uz + 40 and b >= max(a, uz) + HEAD and tz0 < uz + 40 + HEAD and tz1 > a:
                                        if tz0 < uz + HEAD or (top_u is not None and top_u > tz0 and b > tz0):
                                            return True
                return False

            for tidx, tr, tz0, tz1, _dest, (tdx, tdy, tdz) in TELE_VOLS:
                if not _tele_trigger_reachable(tr, tz0, tz1):
                    reset_tele_problems.append(
                        f'teleporter #{tidx}: source trigger {tr} @ z={tz0:g}..{tz1:g} is unreachable from the course'
                    )
                dest_cell = _resolve_point_node(tdx, tdy, tdz)
                if dest_cell is not None:
                    race_poi_cells.add(dest_cell)
                    if race_live_goals and dest_cell not in back:
                        reset_tele_problems.append(
                            f'teleporter #{tidx}: destination ({tdx}, {tdy}, {tdz}) cannot reach course finish'
                        )
            if reset_tele_problems:
                race_problems.extend(reset_tele_problems)
                problems.extend(reset_tele_problems)
                out(f'RACE TELEPORTER PROBLEMS ({len(reset_tele_problems)}):')
                for rp in reset_tele_problems:
                    out('  -', rp)

    # ---------------------------------------------------------------- stair feet & 16-unit slots
    def floor_cells(rect, z):
        bad = []
        for x in range(rect[0], rect[2], C):
            for y in range(rect[1], rect[3], C):
                i, j = int((x - XMIN) // C), int((y - YMIN) // C)
                if not (0 <= i < NX and 0 <= j < NY) or not any(a == z and b - a >= head_h for a, b in AIR[i][j]):
                    bad.append((x, y))
        return bad

    foot_bad = []
    for rect, z in d.get('feet', []):
        b = floor_cells(rect, z)
        if b:
            foot_bad.append(f'stair foot {rect} @ {z}: {len(b)} of {((rect[2]-rect[0])//C)*((rect[3]-rect[1])//C)} cells blocked, e.g. {b[:3]}')
    diag_ramps = d.get('diag_ramps', [])
    diag_ramp_bad = []
    for dr in diag_ramps:
        ax0, ay0, ax1, ay1, w, z0 = dr[:6]
        z1 = dr[6] if len(dr) >= 7 else None
        gap_ok = bool(dr[9]) if len(dr) >= 10 else False
        apron = dr[10] if len(dr) >= 11 else None
        L = math.hypot(ax1 - ax0, ay1 - ay0)
        if L <= 1e-6:
            continue
        fx, fy = (ax1 - ax0) / L, (ay1 - ay0) / L
        lx, ly = -fy, fx
        hw = w / 2.0
        non_axial = abs(fx) > 1e-6 and abs(fy) > 1e-6
        apron_foot = apron in (True, 'foot', 'both') and non_axial
        apron_head = apron in (True, 'head', 'both') and non_axial

        def _strip_poly(t0, t1):
            return [
                (ax0 + fx * t0 - lx * hw, ay0 + fy * t0 - ly * hw),
                (ax0 + fx * t1 - lx * hw, ay0 + fy * t1 - ly * hw),
                (ax0 + fx * t1 + lx * hw, ay0 + fy * t1 + ly * hw),
                (ax0 + fx * t0 + lx * hw, ay0 + fy * t0 + ly * hw),
            ]

        def _format_cell_issue(tot_c, gap_tot, gap_c, blk_c):
            if tot_c == 0:
                return '0 cells inside map bounds'
            if gap_c and blk_c:
                return f'{len(gap_c)} gap + {len(blk_c)} blocked of {tot_c} cells, e.g. {(gap_c + blk_c)[:3]}'
            if gap_c:
                return f'{len(gap_c)} of {gap_tot} cells unsupported (gap/drop), e.g. {gap_c[:3]}'
            if blk_c:
                return f'{len(blk_c)} of {tot_c} cells blocked, e.g. {blk_c[:3]}'
            return None

        def _check_diag_end(t0, t1, ze, gap_t0, gap_t1):
            poly = _strip_poly(t0, t1)
            xs, ys = [p[0] for p in poly], [p[1] for p in poly]
            tot_c = gap_tot = 0
            blk_c, gap_c = [], []
            for i in range(max(0, int(math.floor((min(xs) - XMIN) / C))), min(NX, int(math.ceil((max(xs) - XMIN) / C)))):
                cx_ = XMIN + i * C + C / 2.0
                for j in range(max(0, int(math.floor((min(ys) - YMIN) / C))), min(NY, int(math.ceil((max(ys) - YMIN) / C)))):
                    cy_ = YMIN + j * C + C / 2.0
                    if poly_pt_dist(poly, cx_, cy_) > 1e-6:
                        continue
                    tot_c += 1
                    t_c = (cx_ - ax0) * fx + (cy_ - ay0) * fy
                    in_gap_band = (gap_t0 - 1e-6 <= t_c <= gap_t1 + 1e-6)
                    if in_gap_band:
                        gap_tot += 1
                    if any(abs(a - ze) <= step_h and b - a >= head_h for a, b in AIR[i][j]):
                        continue
                    pt = (XMIN + i * C, YMIN + j * C)
                    if any(a < ze - step_h and b >= ze + head_h for a, b in AIR[i][j]):
                        if not gap_ok and in_gap_band:
                            gap_c.append(pt)
                    else:
                        blk_c.append(pt)
            return _format_cell_issue(tot_c, gap_tot, gap_c, blk_c)

        def _check_apron_leg_rect(rx0, ry0, rx1, ry1, ze, gx0, gy0, gx1, gy1):
            tot_c = gap_tot = 0
            blk_c, gap_c = [], []
            for i in range(max(0, int(math.floor((rx0 - XMIN) / C))), min(NX, int(math.ceil((rx1 - XMIN) / C)))):
                cx_ = XMIN + i * C + C / 2.0
                if not (rx0 - 1e-6 <= cx_ <= rx1 + 1e-6):
                    continue
                for j in range(max(0, int(math.floor((ry0 - YMIN) / C))), min(NY, int(math.ceil((ry1 - YMIN) / C)))):
                    cy_ = YMIN + j * C + C / 2.0
                    if not (ry0 - 1e-6 <= cy_ <= ry1 + 1e-6):
                        continue
                    tot_c += 1
                    in_gap_band = (gx0 - 1e-6 <= cx_ <= gx1 + 1e-6 and gy0 - 1e-6 <= cy_ <= gy1 + 1e-6)
                    if in_gap_band:
                        gap_tot += 1
                    if any(abs(a - ze) <= step_h and b - a >= head_h for a, b in AIR[i][j]):
                        continue
                    pt = (XMIN + i * C, YMIN + j * C)
                    if any(a < ze - step_h and b >= ze + head_h for a, b in AIR[i][j]):
                        if not gap_ok and in_gap_band:
                            gap_c.append(pt)
                    else:
                        blk_c.append(pt)
            return _format_cell_issue(tot_c, gap_tot, gap_c, blk_c)

        def _check_apron_end(ex, ey, ox, oy, ze, block_depth):
            p_a = (ex - lx * hw, ey - ly * hw)
            p_b = (ex + lx * hw, ey + ly * hw)
            x_lo, x_hi = min(p_a[0], p_b[0]), max(p_a[0], p_b[0])
            y_lo, y_hi = min(p_a[1], p_b[1]), max(p_a[1], p_b[1])
            sx = 1 if ox > 0 else -1
            sy = 1 if oy > 0 else -1
            cx_edge = x_hi if sx > 0 else x_lo
            cy_edge = y_hi if sy > 0 else y_lo
            # First grid line strictly past the apron's 'diag' stand-in cells (_overlaps eps=0.5)
            x_g = math.ceil((cx_edge - 0.5) / C) * C if sx > 0 else math.floor((cx_edge + 0.5) / C) * C
            y_g = math.ceil((cy_edge - 0.5) / C) * C if sy > 0 else math.floor((cy_edge + 0.5) / C) * C
            gx0, gx1 = (x_g, x_g + C) if sx > 0 else (x_g - C, x_g)
            bx0, bx1 = (x_g, x_g + block_depth) if sx > 0 else (x_g - block_depth, x_g)
            leg_x = _check_apron_leg_rect(bx0, y_lo, bx1, y_hi, ze, gx0, y_lo, gx1, y_hi)
            gy0, gy1 = (y_g, y_g + C) if sy > 0 else (y_g - C, y_g)
            by0, by1 = (y_g, y_g + block_depth) if sy > 0 else (y_g - block_depth, y_g)
            leg_y = _check_apron_leg_rect(x_lo, by0, x_hi, by1, ze, x_lo, gy0, x_hi, gy1)
            if leg_x is None or leg_y is None:
                return None
            return f'neither apron leg meets floor (x-leg: {leg_x}; y-leg: {leg_y})'

        foot_issue = (
            _check_apron_end(ax0, ay0, -fx, -fy, z0, 32.0)
            if apron_foot else _check_diag_end(-32.0, 0.0, z0, -16.0, 0.0)
        )
        if foot_issue:
            msg = f'diag_ramp foot ({ax0:.0f},{ay0:.0f})->({ax1:.0f},{ay1:.0f}) @ {z0}: {foot_issue}'
            foot_bad.append(msg)
            diag_ramp_bad.append(msg)
        if z1 is not None:
            head_issue = (
                _check_apron_end(ax1, ay1, fx, fy, z1, 16.0)
                if apron_head else _check_diag_end(L, L + 16.0, z1, L, L + 16.0)
            )
            if head_issue:
                diag_ramp_bad.append(f'diag_ramp head ({ax0:.0f},{ay0:.0f})->({ax1:.0f},{ay1:.0f}) @ {z1}: {head_issue}')

    def wall_at(i, j, z):
        if not (0 <= i < NX and 0 <= j < NY):
            return True
        return not any(a <= z + step_h and b >= z + head_h for a, b in AIR[i][j])

    slots = set()
    for (i, j, z) in nodes:
        if any(wall_at(i + di, j + dj, z) and wall_at(i - di, j - dj, z) for di, dj in ((1, 0), (0, 1))):
            slots.add((XMIN + i * C, YMIN + j * C, z))
    n_feet = len(d.get('feet', [])) + len(diag_ramps)
    out('stair feet: ' + (f'{len(foot_bad)} PROBLEMS' if foot_bad else f'all {n_feet} clear'))
    for t in foot_bad:
        out('  - ' + t)

    # ---------------------------------------------------------------- recorded stairs walkability
    def _stair_bfs_dist(sources, targets):
        if not sources or not targets:
            return None
        target_set = set(targets)
        seen_s = {}
        dq = deque()
        for s in sources:
            if s in target_set:
                return 0
            if s not in seen_s:
                seen_s[s] = 0
                dq.append(s)
        while dq:
            u = dq.popleft()
            du = seen_s[u]
            for v in _neighbours_walk(u, step_h):
                if abs(v[2] - u[2]) > step_h:
                    continue
                if v in target_set:
                    return (du + 1) * C
                if v not in seen_s:
                    seen_s[v] = du + 1
                    dq.append(v)
        return None

    blocked_stairs = []
    stairs_checked = 0
    for entry in d.get('stairs', []):
        if not isinstance(entry, (list, tuple)) or len(entry) < 4:
            continue
        r = entry[0]
        if not isinstance(r, (list, tuple)) or len(r) != 4:
            continue
        axis = entry[1]
        if axis not in ('x', 'y'):
            continue
        x0s, y0s, x1s, y1s = map(int, r)
        z_from, z_to = int(entry[2]), int(entry[3])
        rev = bool(entry[4]) if len(entry) >= 5 else False
        run = int(entry[5]) if len(entry) >= 6 else 32
        stair_len = (x1s - x0s) if axis == 'x' else (y1s - y0s)
        if stair_len <= 0 or z_to <= z_from or run <= 0:
            continue
        stairs_checked += 1
        max_dist = 2 * (stair_len + 64)
        top_span = min(stair_len, max(run, 32))
        if axis == 'x':
            foot_rect = (x1s, y0s, x1s + 32, y1s) if rev else (x0s - 32, y0s, x0s, y1s)
            top_rect = (x0s, y0s, x0s + top_span, y1s) if rev else (x1s - top_span, y0s, x1s, y1s)
        else:
            foot_rect = (x0s, y1s, x1s, y1s + 32) if rev else (x0s, y0s - 32, x1s, y0s)
            top_rect = (x0s, y0s, x1s, y0s + top_span) if rev else (x0s, y1s - top_span, x1s, y1s)
        foot_nodes = [
            (int((x - XMIN) // C), int((y - YMIN) // C), z_from)
            for x in range(foot_rect[0], foot_rect[2], C)
            for y in range(foot_rect[1], foot_rect[3], C)
            if (int((x - XMIN) // C), int((y - YMIN) // C), z_from) in nodes
        ]
        top_nodes = [
            (int((x - XMIN) // C), int((y - YMIN) // C), z_to)
            for x in range(top_rect[0], top_rect[2], C)
            for y in range(top_rect[1], top_rect[3], C)
            if (int((x - XMIN) // C), int((y - YMIN) // C), z_to) in nodes
        ]
        up_dist = _stair_bfs_dist(foot_nodes, top_nodes)
        down_dist = _stair_bfs_dist(top_nodes, foot_nodes)
        reasons = []
        if not foot_nodes:
            reasons.append(f'no walkable floor at foot (z={z_from})')
        if not top_nodes:
            reasons.append(f'no walkable floor at top step (z={z_to})')
        if foot_nodes and top_nodes:
            if up_dist is None:
                reasons.append('no walk path foot -> top')
            elif up_dist > max_dist:
                reasons.append(f'foot -> top {up_dist}u detour (limit {max_dist}u)')
            if down_dist is None:
                reasons.append('no walk path top -> foot')
            elif down_dist > max_dist:
                reasons.append(f'top -> foot {down_dist}u detour (limit {max_dist}u)')
        if reasons:
            dir_s = ('-' if rev else '+') + axis
            blocked_stairs.append(
                f'stair ({x0s}, {y0s})..({x1s}, {y1s}) {dir_s} z={z_from}->{z_to} '
                f'(len {stair_len}u, run {run}u): ' + '; '.join(reasons)
            )
    if stairs_checked:
        if blocked_stairs:
            out(f'BLOCKED STAIRS: {len(blocked_stairs)} of {stairs_checked} stair(s) not walkable:')
            for st in blocked_stairs:
                out('  - ' + st)
        else:
            out(f'stairs: all {stairs_checked} walkable')
    if diag_ramps:
        if diag_ramp_bad:
            out(f'DIAG RAMP CONTINUITY: {len(diag_ramp_bad)} PROBLEM(s) across {len(diag_ramps)} diag_ramp(s):')
            for dr_msg in diag_ramp_bad:
                out('  - ' + dr_msg)
        else:
            out(f'diag ramps: all {len(diag_ramps)} continuous (foot & head)')
    out('16-unit slots: ' + (f'{len(slots)} PROBLEM cells, e.g. {sorted(slots)[:6]}' if slots else 'none'))

    # ---------------------------------------------------------------- prism separation
    prisms = d.get('prisms', [])
    prism_bad = check_prism_separation(d, AIR, min_sep=min_prism_sep)
    if not prisms:
        out(f'prism separation (< {min_prism_sep:g}): none (no prisms)')
    elif prism_bad:
        out(f'prism separation (< {min_prism_sep:g}): {len(prism_bad)} PROBLEMS')
        for p in prism_bad:
            out('  - ' + p)
    else:
        out(f'prism separation (< {min_prism_sep:g}): all {len(prisms)} clear')

    # ---------------------------------------------------------------- blind pockets
    pockets = check_pockets(d, reach, active_neigh, jump_step=jump_h, extra_pois=race_poi_cells if mode == 'race' else ()) if reach else []
    if not pockets:
        out('blind pockets (depth > width, no item/spawn): none')
    else:
        out(f'BLIND POCKETS: {len(pockets)} empty dead-end(s) deeper than their opening is wide:')
        for pk in pockets:
            zr = f"{pk['zlo']}" if pk['zlo'] == pk['zhi'] else f"{pk['zlo']}..{pk['zhi']}"
            out(f"  - floor {zr}: x {pk['x0']}..{pk['x1']}, y {pk['y0']}..{pk['y1']} "
                f"(depth {pk['depth']} > opening {pk['width']}, {pk['cells']} cells)")

    # ---------------------------------------------------------------- floating structural solids
    floating_solids = check_floating_solids(d)
    if not floating_solids:
        out('floating structural solids: none')
    else:
        out(f'FLOATING SOLIDS: {len(floating_solids)} unsupported structural solid component(s):')
        for fs in floating_solids:
            mlabel = '/'.join(fs['mats'])
            out(f"  - x {fs['x0']}..{fs['x1']}, y {fs['y0']}..{fs['y1']}, "
                f"z {fs['z0']}..{fs['z1']} ({fs['cells']} cells, mat={mlabel})")

    mechanics_bad = check_mechanics(d, game=gname)
    out('runtime mechanics: ' + (f'{len(mechanics_bad)} PROBLEMS' if mechanics_bad else 'clear (authoring-grid checks)'))
    for finding in mechanics_bad:
        out('  - ' + finding)
    if d.get('movers'):
        out('NOT SIMULATED: runtime movers are absent from this static reachability graph; test activation, waiting and riding in-client')

    zf_warns = list(d.get('zone_floor_warnings') or [])
    if zf_warns:
        out(f'ZONE_FLOOR WARNINGS: {len(zf_warns)} theme(s) anchored by a smaller carve:')
        for msg in zf_warns:
            out('  - ' + msg)

    return dict(
        game=gname,
        mode=mode,
        qw_coord_bounds_exceeded=qw_coord_bounds_exceeded,
        race_routes=race_route_reports,
        race_problems=race_problems,
        mechanics=mechanics_bad,
        problems=problems,
        item_problems=iprob,
        traps=trap_groups,
        stair_feet=foot_bad,
        blocked_stairs=blocked_stairs,
        diag_ramps=diag_ramp_bad,
        slots=sorted(slots),
        prism_separation=prism_bad,
        pockets=pockets,
        floating_solids=floating_solids,
        zone_floor_warnings=zf_warns,
        env=dict(
            d=d, C=C, XMIN=XMIN, YMIN=YMIN, NX=NX, NY=NY, BOT=BOT, TOP=TOP,
            cols=cols, AIR=AIR, solid_at=solid_at, nodes=nodes, water_nodes=water_nodes,
            neighbours=neighbours, bfs=bfs, spawns=spawns, snodes=snodes,
            reach=reach, r0=r0, TELEPORTS=TELEPORTS,
        ),
    )


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    min_prism_sep = DEFAULT_MIN_PRISM_SEP
    game = None
    mode = 'arena'
    race_max_gap = DEFAULT_RACE_MAX_GAP
    if '--min-prism-sep' in args:
        idx = args.index('--min-prism-sep')
        min_prism_sep = float(args[idx + 1])
        del args[idx:idx + 2]
    if '--game' in args:
        idx = args.index('--game')
        game = args[idx + 1]
        del args[idx:idx + 2]
    if '--mode' in args:
        idx = args.index('--mode')
        mode = args[idx + 1]
        del args[idx:idx + 2]
    if '--race-max-gap' in args:
        idx = args.index('--race-max-gap')
        race_max_gap = float(args[idx + 1])
        del args[idx:idx + 2]
    if not args:
        print('usage: check.py <map.json> [--min-prism-sep 64] [--game q1|q2] [--mode arena|race] [--race-max-gap 256]', file=sys.stderr)
        sys.exit(1)
    with open(args[0]) as fh:
        d = json.load(fh)
    return check_map(d, min_prism_sep=min_prism_sep, game=game, mode=mode, race_max_gap=race_max_gap)


if globals().get('__name__') in ('__main__', None):
    _res = main()
    # Populate module-level globals when run via exec(open('check.py').read(), g)
    # (used by routes.py, sightlines.py, contact.py, pick_spawns*.py).
    globals().update(_res['env'])
