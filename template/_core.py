"""MAP GENERATOR CORE (template, qmap-ai-toolkit).

The generator is plain Python concatenated from parts (build.sh does it):
    _core.py   settings, grid, building primitives, texture mapping      <- edit the SETTINGS block
    _layout.py the map: rooms, stairs, lamps, spawns                      <- you write this
    _itemh.py  item helper
    _items.py  the items                                                  <- you write this
    _out.py    .map / .json writer (per-face texturing, bands, lamps, minlight skins)
The core is a starting point, not a cage: when a design needs something it can't do (a diagonal
wall, a curved room, a new kind of fixture), extend it. Every map so far added something here.
"""
import json
import math
import os
import sys

# =========================================================================
# SETTINGS - per map
# =========================================================================
NAME = 'mymap_b1'                 # every build gets a new name in QW; SP episodes use stable names ('start', 'ep1m1', ...)
WAD = None                        # optional WAD override (e.g. '../episode.wad'); default f'{NAME}.wad'
TITLE = 'My Map (beta 1)'         # worldspawn message
MODE = 'arena'                    # 'arena' (DM/CA/CTF/duel) | 'race' (directed start->finish course) | 'sp' (single-player)
REF = 'auto'                      # vprofile --targets reference pool: 'auto' (by game + travel_median) | 'duel' | 'large' | 'q2duel' | 'q2dm'
WORLDTYPE = 2                     # worldspawn worldtype: 0 medieval | 1 runic | 2 base (controls key models/sounds)
RACE_ROUTE_FORMAT = 'bsp'         # 'bsp' (in-BSP entities only) | 'route' (<NAME>.route only, preserves start pitch)
                                  # | 'both' (emit both; never install both on the same KTX server)
SYM = 'none'                      # 'none'   - asymmetric (write everything; ca_lyceum)
                                  # 'rotate' - 180-degree rotation about the origin (ctf_bastion)
                                  # 'mirror' - mirror about x = 0, north stays north (ctf_circuit)
                                  # with symmetry you write the x > 0 half; sym=True calls add the copy
LIGHT_SCALE = 0.5                 # global lamp scale: pale materials need less, dark ones more
FLOOR_SKIN = 16                   # minlight skin on walkable tops (16, never 8: see GUIDE gotchas)
FLOOR_MINLIGHT = 30               # no walkable floor goes black
PILLAR_PARTS = True               # columns >= 96 tall get a 32-unit base and capital ('pbase'/'pcap')
WALL_GRAMMAR = 'banded'           # wall-band preset: 'banded' | 'ashlar' | 'ribbed' | 'courtyard' | 'fortress' (or dict)
C = 16                            # grid cell size (units)
XMIN, XMAX = -1536, 1536
YMIN, YMAX = -1536, 1536
BOT, TOP = -256, 640
NX, NY = (XMAX - XMIN) // C, (YMAX - YMIN) // C
INTERMISSION = ('0 0 400', '30 45 0')       # origin, mangle

# =========================================================================
# TEXTURES - which texture each kind of surface gets, per zone. The template uses the blockout
# set from texgen_blockout.py (bk_*): flat colours per zone, height marks, so rooms are easy to
# tell apart in a layout build. A visual pass replaces this mapping and the texture generator.
# =========================================================================
ZONE_OF = {}                      # theme -> blockout zone 'z0'..'z7' (blue z0, red z7; others in carve order)
_AUTO_ZONES = {}                  # theme -> zone assigned by zone() (eligible to relocate if 'blue'/'red' claims z0/z7)
BK_ZONES = ('z0', 'z1', 'z2', 'z3', 'z4', 'z5', 'z6', 'z7')
GLASS_Z = {}                      # theme -> z of a 96-tall window band (optional)
TEXSET = 'bktex'                  # Q2 only: per-map texture dir relative to textures/ (e.g. 'bktex', map shortname, or None -> NAME)
SKY = 'unit1_'                    # Q2 only: skybox prefix written to worldspawn "sky"


def _is_q2_mode():
    return (globals().get('GAME') or os.environ.get('GAME') or 'q1').strip().lower() == 'q2'


def _q2_texset():
    env = os.environ.get('TEXSET', '').strip()
    raw = env if env else globals().get('TEXSET')
    val = NAME if raw is None else str(raw).strip()
    if not val:
        raise ValueError('TEXSET must be a non-empty texture set name (or None to default to NAME)')
    return val


def map_tex(name):
    """Return the .map texture name for the active game: flat WAD name in Q1, `<TEXSET>/<name>` in Q2."""
    if not _is_q2_mode():
        return name
    clean = name.lstrip('*')
    return clean if '/' in clean else f'{_q2_texset()}/{clean}'


def _pick_least_used_zone(exclude):
    pool = [z for z in BK_ZONES if z not in exclude] or list(BK_ZONES)
    counts = {z: 0 for z in pool}
    for v in ZONE_OF.values():
        if v in counts:
            counts[v] += 1
    return min(pool, key=lambda z: counts[z])


def zone(th):
    """Blockout colour zone of a theme. Themes named in ZONE_OF keep their zone; 'blue' and 'red'
    always claim the blue ('z0') and red ('z7') zones (relocating any earlier auto-assigned neutral
    themes off that slot); the rest take the remaining zones ('z1'..'z6') in carve order, then
    unlock any unused 'z0'/'z7' slots (giving 8 distinct zones on non-CTF maps) before assigning
    the least-used non-team zone round-robin."""
    if th not in ZONE_OF:
        fixed = {'blue': 'z0', 'red': 'z7'}
        if th in fixed:
            pick = fixed[th]
            ZONE_OF[th] = pick
            _AUTO_ZONES[th] = pick
            displaced = [t for t, z in list(ZONE_OF.items())
                         if t != th and z == pick and _AUTO_ZONES.get(t) == z and t not in fixed]
            if displaced:
                team_zones = {ZONE_OF[t] for t in fixed if t in ZONE_OF}
                for other in displaced:
                    new_z = _pick_least_used_zone(team_zones)
                    reused = new_z in ZONE_OF.values()
                    ZONE_OF[other] = new_z
                    _AUTO_ZONES[other] = new_z
                    if reused:
                        print(
                            f'note: zone({other!r}) moved to blockout zone {new_z!r} after '
                            f'{th!r} claimed {pick!r} (set ZONE_OF explicitly to control sharing)',
                            file=sys.stderr,
                        )
            if any(t != th and z == pick for t, z in ZONE_OF.items()):
                print(
                    f'note: zone({th!r}) sharing blockout zone {pick!r} with an earlier theme '
                    f'(set ZONE_OF explicitly to avoid sharing)',
                    file=sys.stderr,
                )
        else:
            assigned = set(ZONE_OF.values())
            free = [z for z in BK_ZONES if z not in (assigned | {'z0', 'z7'})]
            if not free:
                free = [z for z in BK_ZONES if z not in assigned]
            if free:
                ZONE_OF[th] = free[0]
            else:
                team_zones = {ZONE_OF[t] for t in fixed if t in ZONE_OF}
                pick = _pick_least_used_zone(team_zones)
                ZONE_OF[th] = pick
                print(
                    f'note: zone({th!r}) reusing blockout zone {pick!r} '
                    f'(all {len(BK_ZONES)} BK_ZONES assigned; set ZONE_OF explicitly to control sharing)',
                    file=sys.stderr,
                )
            _AUTO_ZONES[th] = ZONE_OF[th]
    return ZONE_OF[th]


def textures(kind, th, role):
    """(top, bottom, side) texture names for a brush piece of `kind` in theme `th`;
    for kind 'wall', `role` is the band: wall / wall_lo (below SPLIT_Z) / base (kickplate) /
    strp (light strip) / trim (cornice, sill) / band (the TRIM_Z course, TRIM_H tall) / glass."""
    z = zone(th)
    flr, ceil = f'bk_{z}_flr', f'bk_{z}_ceil'
    if kind == 'wall':
        side = {'wall': f'bk_{z}_wall', 'wall_lo': f'bk_{z}_wall', 'base': 'bk_base', 'strp': f'bk_{z}_strp',
                'trim': 'bk_trim', 'band': 'bk_trim', 'frame': f'bk_{z}_wall', 'glass': f'bk_{z}_wall'}[role]
        trio = (flr, ceil, side)
    else:
        trio = {
            'ledge': (flr, ceil, f'bk_{z}_wall'),
            'rail': ('bk_tread', ceil, 'bk_base'),
            'stair': ('bk_tread', ceil, 'bk_riser'),
            'flank': ('bk_tread', ceil, 'bk_riser'),
            'bridge': ('bk_tread', ceil, 'bk_trim'),
            'canopy': ('bk_tread', ceil, 'bk_trim'),
            'overhang': ('bk_tread', ceil, 'bk_trim'),
            'float': ('bk_tread', ceil, 'bk_trim'),
            'pillar': ('bk_pillar',) * 3,
            'pbase': ('bk_pbase',) * 3,
            'pcap': ('bk_pcap',) * 3,
            'perch': ('bk_perch',) * 3,
            'crate': ('bk_cratetop', 'bk_cratetop', 'bk_crate'),
            'stand': ('bk_stand', ceil, 'bk_riser'),
            'pad': ('bk_pad', ceil, 'bk_trim'),
            'lamp': ('bk_lampbox', 'bk_light', 'bk_lampbox'),
            'sky': ('sky_bk',) * 3,
        }[kind]
    return tuple(map_tex(t) for t in trio)


EDGE_TEX = 'bk_trim'              # edges of non-solid panels, trigger brushes, mover housings/skirts, teleporter frames
LIQUID_TEX = '*water_bk'          # default liquid() texture ('*water..', '*slime..', '*lava..' in Q1; map_tex strips '*' in Q2)
TELE_WARP_TEX = '*bk_tele'        # default tele_gate/tele_recess/tele_pit/tele_pad/tele_pair warp curtain/pad
TELE_MAT_TEX = 'bk_telemat'       # default tele_* threshold & exit mat inlay
PLAT_TEX = 'bk_tread'             # default plat() and train() deck texture
BUTTON_TEX = 'bk_wlamp'           # default button() and door(button=...) activation face texture
DOOR_TEX = 'bk_door'              # default door(), episode_gate(), and boss_gate() face texture (distinct from wall bk_base)
SECRET_DOOR_TEX = 'bk_base'       # default secret_door() face texture (world-aligned wall disguise; separate from DOOR_TEX)
MOVER_TEX_CENTER = {}             # optional {tex: (w, h)} map-wide centering sizes for single-slab movers
_DEFAULT = object()               # sentinel distinguishing omitted tele_* texture args from explicit None (omit)


def fixture_tex(th):
    """Wall lamp texture for a room of theme th."""
    return map_tex('bk_wlamp')


def light_color(th):
    """Lamp colour for a room of theme th (shows only with a .lit-aware client; keep it subtle)."""
    return '255 226 190'


# =========================================================================
# GRID
# =========================================================================
# --- grid -----------------------------------------------------------------
# each column: list of [z0, z1, mat]; mat None = structural (takes zone theme)
cols = [[[[BOT, TOP, None]] for _ in range(NY)] for _ in range(NX)]
theme = [[None] * NY for _ in range(NX)]


def cells(r):
    x0, y0, x1, y1 = r
    assert all(v % C == 0 for v in r), r
    assert XMIN < x0 < x1 < XMAX and YMIN < y0 < y1 < YMAX, r
    for i in range((x0 - XMIN) // C, (x1 - XMIN) // C):
        for j in range((y0 - YMIN) // C, (y1 - YMIN) // C):
            yield i, j


def _subtract(col, z0, z1):
    out = []
    for a, b, m in col:
        if b <= z0 or a >= z1:
            out.append([a, b, m])
            continue
        if a < z0:
            out.append([a, z0, m])
        if b > z1:
            out.append([z1, b, m])
    return out


def sym_pt(x, y):
    """Where the symmetric copy of point (x, y) lands."""
    return (-x, -y) if SYM == 'rotate' else (-x, y)


def sym_ang(a):
    """The copy's facing for a written facing a (degrees, Quake yaw)."""
    return (a + 180) % 360 if SYM == 'rotate' else (180 - a) % 360


def rot(r):
    """The symmetric copy of a rect (rotation or mirror, per SYM)."""
    x0, y0, x1, y1 = r
    return (-x1, -y1, -x0, -y0) if SYM == 'rotate' else (-x1, y0, -x0, y1)


SIDE_ROT = ({'-x': '+x', '+x': '-x', '-y': '+y', '+y': '-y'} if SYM == 'rotate' else
            {'-x': '+x', '+x': '-x', '-y': '-y', '+y': '+y'})


def _sym_axis_sign(axis, sg):
    """Symmetric copy of a signed axis direction (axis, sg in {-1, +1})."""
    flip = SYM == 'rotate' or axis == 'x'
    return -sg if flip else sg


def _col_air(col):
    """Return sorted open (z_lo, z_hi) air intervals in column `col` within [BOT, TOP]."""
    out, z = [], BOT
    for a, b, _ in sorted(col):
        if a > z:
            out.append((z, a))
        z = max(z, b)
    if z < TOP:
        out.append((z, TOP))
    return out


def _fill_air(i, j, z0, z1, mat):
    """Replace only AIR intervals in cols[i][j] within [z0, z1] with stand-in `mat`,
    preserving existing solid so floors/ceilings never leak to the void."""
    if z1 <= z0:
        return
    col, z = cols[i][j], z0
    for a, b, _m in sorted(col):
        if b <= z or a >= z1:
            continue
        if a > z:
            col.append([z, a, mat])
        z = max(z, b)
    if z < z1:
        col.append([z, z1, mat])
    col.sort()


def symmetric(sym=True):
    return sym and SYM != 'none'


def _both(r, sym):
    return [r, rot(r)] if symmetric(sym) else [r]


doors = []         # (rect, z0, z1) openings that get a framed jamb and lintel
rooms = {}         # (i, j) -> [(z0, z1)] carve extents, to find a room's real floor under stairs
# Wall textures are aligned to each zone's main floor, so panels line up across the whole zone.
TRIM_Z = {}         # theme -> z of an extra string-course trim carried through tall air ('band' role)
TRIM_H = 16         # its height (ctf_strata: 32, a coal seam where the slab between floors is)
SPLIT_Z = {}        # theme -> z below which walls take the 'wall_lo' stone (stratified tall rooms)
SUN = {'_sunlight': '160', '_sun_mangle': '35 -62 0', '_sunlight2': '40'}   # worldspawn sky light
STEP_KICK = set()   # themes whose kickplate steps up and down beside stairs (usually: none - it looks bad)
ZONE_FLOOR = {}     # theme -> its main floor z (wall textures are anchored to it); set by carve()
PRIMARY_FLOOR = set()   # themes whose ZONE_FLOOR was explicitly pinned via carve(..., primary=True)
STRIPE_Z = {}       # theme -> z of its light strip; default floor + 144; 10**6 = no strip
EXPLICIT_STRIP = set()  # themes whose light-strip height was set explicitly via carve(..., strip=...)
AUTO_STRIPE_Z = {}  # theme -> auto-defaulted STRIPE_Z written by carve() (updated if primary=True runs later)
ZONE_CARVES = {}    # theme -> {z0: set of (i, j) cells} for non-door carves (first-carve trap check)
ZONE_GRAMMAR = {}   # theme -> wall-grammar preset override ('banded'|'ashlar'|'ribbed'|'courtyard'|'fortress'|dict)
TEAM_PAIR = {}      # theme -> symmetric opposite-half theme (recorded bidirectionally by carve_pair)
NOCAP = set()       # (i, j, ceiling z): openings whose low ceiling gets no cornice (arcades)
NOARCH = set()      # (i, j, bottom z): overhangs whose bottom edge gets no architrave lintel


def carve(r, z0, z1, th, sky=False, sym=True, door=False, nocap=False, noarch=False, strip=None, grammar=None, primary=False):
    """Hollow out a room: air from floor z0 to ceiling z1 over rect r, theme th.
    door=True: a passage (framed, takes the colour of the rooms around it, no bands of its own).
    The first carve of a theme sets its main floor (ZONE_FLOOR), light-strip height (strip=,
    default floor + 144; strip=10**6 for none), and optional wall grammar preset (grammar=).
    Pass primary=True on a theme's main room carve to explicitly pin ZONE_FLOOR (and any
    auto-defaulted STRIPE_Z / grammar) regardless of carve order. When `th` is paired via
    carve_pair() / TEAM_PAIR, symmetric copies automatically substitute TEAM_PAIR[th] (keep
    paired-theme rects on one side of x = 0; a rect overlapping rot(r) paints TEAM_PAIR[th]
    over the shared cells)."""
    if door and primary:
        raise ValueError('carve(..., door=True, primary=True) is invalid: doorways do not set ZONE_FLOOR')
    if symmetric(sym) and th in TEAM_PAIR and TEAM_PAIR[th] != th:
        carve(r, z0, z1, th, sky=sky, sym=False, door=door, nocap=nocap, noarch=noarch,
              strip=strip, grammar=grammar, primary=primary)
        carve(rot(r), z0, z1, TEAM_PAIR[th], sky=sky, sym=False, door=door, nocap=nocap, noarch=noarch,
              strip=strip, grammar=grammar, primary=primary)
        return
    if not door:
        zone(th)
        if primary:
            if th in PRIMARY_FLOOR and ZONE_FLOOR.get(th) != z0:
                print(f'note: carve({r}, z0={z0}, {th!r}, primary=True) overrides earlier primary '
                      f'ZONE_FLOOR={ZONE_FLOOR[th]}', file=sys.stderr)
            ZONE_FLOOR[th] = z0
            PRIMARY_FLOOR.add(th)
            if strip is not None:
                STRIPE_Z[th] = strip
                EXPLICIT_STRIP.add(th)
                AUTO_STRIPE_Z.pop(th, None)
            elif th not in STRIPE_Z or (th not in EXPLICIT_STRIP and STRIPE_Z[th] == AUTO_STRIPE_Z.get(th)):
                STRIPE_Z[th] = z0 + 144
                AUTO_STRIPE_Z[th] = z0 + 144
            if grammar is not None:
                ZONE_GRAMMAR[th] = grammar
        else:
            ZONE_FLOOR.setdefault(th, z0)
            if th not in STRIPE_Z:
                if strip is not None:
                    EXPLICIT_STRIP.add(th)
                    STRIPE_Z[th] = strip
                else:
                    STRIPE_Z[th] = z0 + 144
                    AUTO_STRIPE_Z[th] = z0 + 144
            if grammar is not None:
                ZONE_GRAMMAR.setdefault(th, grammar)
    z_cells = ZONE_CARVES.setdefault(th, {}).setdefault(z0, set()) if not door else None
    for rr in _both(r, sym):
        if nocap:
            NOCAP.update((i, j, z1) for i, j in cells(rr))
        if noarch:
            NOARCH.update((i, j, z1) for i, j in cells(rr))
        if door:
            doors.append((rr, z0, z1))
        for i, j in cells(rr):
            if z_cells is not None:
                z_cells.add((i, j))
            col = _subtract(cols[i][j], z0, z1)
            if sky:
                for s in col:
                    if s[0] == z1:
                        s[2] = 'sky'
            cols[i][j] = col
            rooms.setdefault((i, j), []).append((z0, z1, th, door))
            if not door:              # doorways take the colour of the walls around them
                theme[i][j] = th


pillar_rects = []   # whole column footprints - faces are textured from the column's corner


def fill(r, z0, z1, mat, sym=True):
    """Solid from z0 to z1 over rect r. mat None (or 'ledge') = structure, textured like the room
    it faces, with bands; other mats ('pillar', 'crate', 'stand', 'pad', ...) map through textures()."""
    if mat == 'ledge':
        mat = None            # platforms are plain structure, banded like any wall
    segs = ([[z0, z0 + 32, 'pbase'], [z0 + 32, z1 - 32, 'pillar'], [z1 - 32, z1, 'pcap']]
            if mat == 'pillar' and PILLAR_PARTS and z1 - z0 >= 96 else [[z0, z1, mat]])
    for rr in _both(r, sym):
        if mat == 'pillar':
            pillar_rects.append((*rr, z1))
        for i, j in cells(rr):
            col = _subtract(cols[i][j], z0, z1)
            col.extend([list(sg) for sg in segs])
            col.sort()
            cols[i][j] = col


STAIR_WARNINGS = []  # warnings recorded when stairs(..., base=None) punches through lower carved air
OFFGRID_STAIRS = []  # (rect, axis, z_from, z_to, rev, run, base, flank): off-grid stair flights


def _rect_overlap_cells(r):
    """Yield (i, j) grid cells whose 16u square overlaps rect r=(x0, y0, x1, y1)."""
    x0, y0, x1, y1 = r
    ci0 = max(0, int(math.floor((x0 - XMIN) / C)))
    ci1 = min(NX, int(math.ceil((x1 - XMIN) / C)))
    cj0 = max(0, int(math.floor((y0 - YMIN) / C)))
    cj1 = min(NY, int(math.ceil((y1 - YMIN) / C)))
    for ci in range(ci0, ci1):
        cx0 = XMIN + ci * C
        if cx0 >= x1 or cx0 + C <= x0:
            continue
        for cj in range(cj0, cj1):
            cy0 = YMIN + cj * C
            if cy0 >= y1 or cy0 + C <= y0:
                continue
            yield ci, cj


def _rect_midpoint_cells(r):
    """Yield (i, j) grid cells whose midpoint (cx_m, cy_m) falls in [x0, x1) x [y0, y1)."""
    x0, y0, x1, y1 = r
    ci0 = max(0, int(math.floor((x0 - XMIN) / C)))
    ci1 = min(NX, int(math.ceil((x1 - XMIN) / C)))
    cj0 = max(0, int(math.floor((y0 - YMIN) / C)))
    cj1 = min(NY, int(math.ceil((y1 - YMIN) / C)))
    for ci in range(ci0, ci1):
        cx_m = XMIN + ci * C + 0.5 * C
        if not (x0 <= cx_m < x1):
            continue
        for cj in range(cj0, cj1):
            cy_m = YMIN + cj * C + 0.5 * C
            if not (y0 <= cy_m < y1):
                continue
            yield ci, cj


def stairs(x0, y0, x1, y1, axis, z_from, z_to, run=32, sym=True, base=None, rev=False, flank=None, clip=False):
    """Steps of 16 rising along +axis ('x' or 'y') from z_from+16 to z_to (rev: rising along -axis).
    Defaults to filling solid down to BOT (base=None); pass base=z_from on upper stacked floors
    (or base=BOT explicitly if punching through a lower room is intentional).
    Supports integer runs >= C (default 16); off-grid runs such as run=24 emit exact step brushes
    outside the 16u column grid with matching grid stand-ins for check.py.
    Pass clip=True to add an invisible player-clip ramp flush across the step noses (z_from+16
    to z_to, strictly inside the stair footprint with a 16u 45-degree step-0->step-1 lead-in
    bevel so foot landings stay untouched and players never snag the >18u step-height limit;
    requires run >= 24 and flank=None)."""
    if axis not in ('x', 'y'):
        raise ValueError(f"stairs({(x0, y0, x1, y1)}): axis must be 'x' or 'y', got {axis!r}")
    if any(isinstance(v, bool) or not isinstance(v, int) for v in (x0, y0, x1, y1, z_from, z_to)):
        raise ValueError(f'stairs({(x0, y0, x1, y1)}): bounds and z_from/z_to must be integers')
    if not (XMIN < x0 < x1 < XMAX and YMIN < y0 < y1 < YMAX):
        raise ValueError(f'stairs({(x0, y0, x1, y1)}): bounds outside map limits')
    if z_to <= z_from or (z_to - z_from) % 16 != 0:
        raise ValueError(
            f'stairs({(x0, y0, x1, y1)}): z_to - z_from must be a positive multiple of 16 '
            f'(got {z_from}->{z_to})'
        )
    if isinstance(run, bool) or not isinstance(run, int) or run < C:
        raise ValueError(f'stairs({(x0, y0, x1, y1)}): run must be an integer >= {C} (got run={run!r})')
    n = (z_to - z_from) // 16
    length = (x1 - x0) if axis == 'x' else (y1 - y0)
    assert length == n * run, (length, n, run)
    if clip:
        if flank:
            raise ValueError(
                f'stairs({(x0, y0, x1, y1)}): clip=True cannot be combined with flank={flank!r} '
                '(an axial clip ramp creates a >18u vertical clip edge against open side treads)'
            )
        if run < 24:
            raise ValueError(
                f'stairs({(x0, y0, x1, y1)}): clip=True requires run >= 24 (got run={run}; '
                'narrower treads leave no room for a <=18u step-0 entry bevel without protruding '
                'into the bottom landing — use ramp() or a custom lead-in clip() ramp instead)'
            )
    if base is None:
        check_rects = list(_both((x0, y0, x1, y1), sym))
        if flank:
            for k in range(n):
                h = z_from + 16 * ((n - k) if rev else (k + 1))
                r = ((x0 + run * k, y0, x0 + run * (k + 1), y1) if axis == 'x'
                     else (x0, y0 + run * k, x1, y0 + run * (k + 1)))
                for cc in range(1, (h - z_from) // 16):
                    s = 16 * cc
                    rr = {'-x': (r[0] - s, r[1], r[0] - s + 16, r[3]), '+x': (r[2] + s - 16, r[1], r[2] + s, r[3]),
                          '-y': (r[0], r[1] - s, r[2], r[1] - s + 16), '+y': (r[0], r[3] + s - 16, r[2], r[3] + s)}[flank]
                    check_rects.extend(_both(rr, sym))
        lower_spans = []
        seen_cells = set()
        for cr in check_rects:
            for ci, cj in _rect_overlap_cells(cr):
                if (ci, cj) in seen_cells:
                    continue
                seen_cells.add((ci, cj))
                for a, b in _col_air(cols[ci][cj]):
                    if b <= z_from:
                        lower_spans.append((a, b))
        if lower_spans:
            lo = min(a for a, _ in lower_spans)
            hi = max(b for _, b in lower_spans)
            STAIR_WARNINGS.append(
                f"warning: stairs({(x0, y0, x1, y1)}, axis={axis!r}, {z_from}->{z_to}) with base=None "
                f"fills solid through lower carved air [{lo}..{hi}]; pass base={z_from} (or base=BOT if intentional)"
            )
    lo = ('-' if not rev else '+') + axis
    ft = {'-x': (x0 - 32, y0, x0, y1), '+x': (x1, y0, x1 + 32, y1),
          '-y': (x0, y0 - 32, x1, y0), '+y': (x0, y1, x1, y1 + 32)}[lo]
    for rr in _both(ft, sym):
        stair_feet.append((rr, z_from))
    rect = (x0, y0, x1, y1)
    STAIRS.append((rect, axis, z_from, z_to, bool(rev), run))
    if symmetric(sym):
        r_sym = rot(rect)
        flip = SYM == 'rotate' or axis == 'x'
        sym_rev = (not rev) if flip else bool(rev)
        if (r_sym, sym_rev) != (rect, bool(rev)):
            STAIRS.append((r_sym, axis, z_from, z_to, sym_rev, run))
    offgrid = (run % C != 0) or any(v % C != 0 for v in rect)
    if not offgrid:
        for k in range(n):
            h = z_from + 16 * ((n - k) if rev else (k + 1))
            if axis == 'x':
                r = (x0 + run * k, y0, x0 + run * (k + 1), y1)
            else:
                r = (x0, y0 + run * k, x1, y0 + run * (k + 1))
            # b9: only the top 16 of each step is 'stair' (tread + riser texture); the mass
            # underneath is plain structure, so buried or exposed sides get proper wall texturing
            fill(r, BOT if base is None else base, h - 16, None, sym)
            fill(r, h - 16, h, 'stair', sym)
            # side treads on an open flank: every step is walkable from the side (agora fix, built in)
            if flank:
                for cc in range(1, (h - z_from) // 16):
                    s = 16 * cc
                    rr = {'-x': (r[0] - s, r[1], r[0] - s + 16, r[3]), '+x': (r[2] + s - 16, r[1], r[2] + s, r[3]),
                          '-y': (r[0], r[1] - s, r[2], r[1] - s + 16), '+y': (r[0], r[3] + s - 16, r[2], r[3] + s)}[flank]
                    fill(rr, BOT if base is None else base, h - s - 16, None, sym)
                    fill(rr, h - s - 16, h - s, 'flank', sym)          # b2: plinth look, not stair edges
    else:
        zb = BOT if base is None else base
        copies = [(rect, bool(rev), flank)]
        if symmetric(sym):
            r_sym = rot(rect)
            flip = SYM == 'rotate' or axis == 'x'
            sym_rev = (not rev) if flip else bool(rev)
            sym_flank = SIDE_ROT[flank] if flank else None
            if (r_sym, sym_rev) == (rect, bool(rev)):
                if sym_flank != flank:
                    copies[0] = (rect, bool(rev), (flank, sym_flank))
            else:
                copies.append((r_sym, sym_rev, sym_flank))
        for sr_all, s_rev, s_flank in copies:
            sx0, sy0, sx1, sy1 = sr_all
            OFFGRID_STAIRS.append((sr_all, axis, z_from, z_to, s_rev, run, base, s_flank))
            s_flanks = s_flank if isinstance(s_flank, tuple) else ((s_flank,) if s_flank else ())
            for k in range(n):
                h = z_from + 16 * ((n - k) if s_rev else (k + 1))
                r = ((sx0 + run * k, sy0, sx0 + run * (k + 1), sy1) if axis == 'x'
                     else (sx0, sy0 + run * k, sx1, sy0 + run * (k + 1)))
                for ci, cj in _rect_midpoint_cells(r):
                    _fill_air(ci, cj, zb, h, 'stair_step')
                for sf in s_flanks:
                    for cc in range(1, (h - z_from) // 16):
                        s = 16 * cc
                        rr = {'-x': (r[0] - s, r[1], r[0] - s + 16, r[3]), '+x': (r[2] + s - 16, r[1], r[2] + s, r[3]),
                              '-y': (r[0], r[1] - s, r[2], r[1] - s + 16), '+y': (r[0], r[3] + s - 16, r[2], r[3] + s)}[sf]
                        for ci, cj in _rect_midpoint_cells(rr):
                            _fill_air(ci, cj, zb, h - s, 'stair_step')
    if clip and n >= 2:
        if axis == 'x':
            bevel_r = (x1 - run, y0, x1 - run + 16, y1) if rev else (x0 + run - 16, y0, x0 + run, y1)
            main_r = (x0 + run, y0, x1 - run, y1)
        else:
            bevel_r = (x0, y1 - run, x1, y1 - run + 16) if rev else (x0, y0 + run - 16, x1, y0 + run)
            main_r = (x0, y0 + run, x1, y1 - run)
        _add_clip(bevel_r, z_from + 16, z_from + 32, axis=axis, rev=rev, sym=sym)
        if n >= 3:
            _add_clip(main_r, z_from + 32, z_to, axis=axis, rev=rev, z_base=z_from + 16, sym=sym)


CLIPS = []          # player-only invisible clip brushes: dicts with kind='box'|'prism'|'ramp'


def _is_finite_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _is_clip_rect(geom):
    return isinstance(geom, (tuple, list)) and len(geom) == 4 and all(_is_finite_num(v) for v in geom)


def _add_clip(geom, z0, z1, axis=None, rev=False, z_base=None, sym=True):
    if not (_is_finite_num(z0) and _is_finite_num(z1) and z1 > z0):
        raise ValueError(f'clip(): require finite z1 > z0, got z0={z0!r}, z1={z1!r}')
    if axis is not None:
        if axis not in ('x', 'y'):
            raise ValueError(f"clip(): axis must be 'x', 'y', or None, got {axis!r}")
        if not _is_clip_rect(geom):
            raise ValueError(f'clip(): ramp form (axis={axis!r}) requires a 4-number rect (x0, y0, x1, y1)')
        x0, y0, x1, y1 = geom
        if not (x1 > x0 and y1 > y0):
            raise ValueError(f'clip(): rect must satisfy x1 > x0 and y1 > y0, got {geom!r}')
        zb = z0 if z_base is None else z_base
        if not (_is_finite_num(zb) and zb <= z0):
            raise ValueError(f'clip(): z_base must be finite and <= z0, got z_base={zb!r}, z0={z0!r}')
        sg = -1 if rev else 1
        copies = [((x0, y0, x1, y1), sg)]
        if symmetric(sym):
            flip = SYM == 'rotate' or axis == 'x'
            copies.append((rot((x0, y0, x1, y1)), -sg if flip else sg))
        for rr, s in copies:
            CLIPS.append({
                'kind': 'ramp',
                'rect': [rr[0], rr[1], rr[2], rr[3]],
                'axis': axis,
                'sign': s,
                'z0': z0,
                'z1': z1,
                'z_base': zb,
            })
        return
    if rev or z_base is not None:
        raise ValueError("clip(): rev and z_base require axis='x' or axis='y'")
    if _is_clip_rect(geom):
        x0, y0, x1, y1 = geom
        if not (x1 > x0 and y1 > y0):
            raise ValueError(f'clip(): rect must satisfy x1 > x0 and y1 > y0, got {geom!r}')
        for rr in _both((x0, y0, x1, y1), sym):
            CLIPS.append({
                'kind': 'box',
                'rect': [rr[0], rr[1], rr[2], rr[3]],
                'z0': z0,
                'z1': z1,
            })
        return
    if (not isinstance(geom, (tuple, list)) or len(geom) < 3
            or not all(isinstance(p, (tuple, list)) and len(p) == 2
                       and _is_finite_num(p[0]) and _is_finite_num(p[1]) for p in geom)):
        raise ValueError(
            'clip(): geom must be a 4-number rect (x0, y0, x1, y1) or >= 3 CCW (x, y) polygon points'
        )
    pts = [(p[0], p[1]) for p in geom]
    n_pts = len(pts)
    area2 = sum(pts[k][0] * pts[(k + 1) % n_pts][1] - pts[(k + 1) % n_pts][0] * pts[k][1] for k in range(n_pts))
    if area2 <= 1e-6:
        raise ValueError(f'clip(): polygon points must be counter-clockwise with positive area, got {pts!r}')
    for k in range(n_pts):
        ax, ay = pts[k]
        bx, by = pts[(k + 1) % n_pts]
        cx, cy = pts[(k + 2) % n_pts]
        if math.hypot(bx - ax, by - ay) <= 1e-6:
            raise ValueError(f'clip(): duplicate consecutive vertex in polygon {pts!r}')
        if (bx - ax) * (cy - by) - (by - ay) * (cx - bx) < -1e-6:
            raise ValueError(f'clip(): polygon must be convex and counter-clockwise, got {pts!r}')
    copies = [pts]
    if symmetric(sym):
        q = [sym_pt(x, y) for x, y in pts]
        copies.append(q if SYM == 'rotate' else q[::-1])
    for P in copies:
        CLIPS.append({
            'kind': 'prism',
            'points': [[p[0], p[1]] for p in P],
            'z0': z0,
            'z1': z1,
        })


def clip(geom, z0, z1, axis=None, rev=False, z_base=None, sym=True):
    """Invisible player-only movement-smoothing brush (Q1 `clip` in worldspawn; Q2
    `CONTENTS_PLAYERCLIP | CONTENTS_DETAIL` + `SURF_NODRAW` on `bk_clip`). Projectiles,
    hitscan, light, and visibility pass straight through; players collide cleanly.

    Forms (all symmetry-aware under SYM='none'|'rotate'|'mirror'):
      - Box shim: `clip((x0, y0, x1, y1), z0, z1, sym=True)` — flushes wall recesses,
        trim/ledges, doorway reveals, or out-of-bounds areas.
      - Convex prism: `clip([(x0, y0), ...], z0, z1, sym=True)` — CCW 2D polygon (>= 3
        points) for 45-degree corner bevels, pillar shims, or angled deflection planes.
      - Axial ramp: `clip((x0, y0, x1, y1), z0, z1, axis='x'|'y', rev=False, z_base=None, sym=True)`
        — sloped top rising z0 -> z1 along +axis (rev=True: -axis) over flat bottom z_base
        (default z0; pass z_base < z0 for trapezoidal stair clip ramps)."""
    _add_clip(geom, z0, z1, axis=axis, rev=rev, z_base=z_base, sym=sym)


lights = []        # (x, y, z, value[, wait[, color]])
spawns = []        # (x, y, floor_z, angle, label)
labels = []        # (x, y, text, z) for the plan


def label(x, y, text, z=0):
    labels.append((x, y, text, z))


SLOPED_CEILS = []  # (rect, axis, sg, z_lo, z_hi, top_z, tex, v_base)
PENDANT_LAMPS = [] # (x, y, z_mount, z_stem_top): non-solid pendant lamps hung beneath sloped roofs
TRUSSES = []       # (rect, axis, z_bot, z_top, beam_h, knee, tie, tex, solid)
BUTTRESSES = []    # (rect, side, z0, z1, top_depth, taper, tex, solid)
ARCH_TRIMS = []    # (rect, axis, z_spring, z_crown, segs, depth, width, tex)
DIAG_RAMPS = []    # (x0, y0, x1, y1, width, z0, z1, base, thick, gap_ok, apron)
DIAG_RAMP_TEX = {} # (x0, y0, x1, y1, width, z0, z1) -> optional walking-surface texture override
PRISM_META = []    # parallel to PRISMS: dict(group, wrap_u, fit_u, u_period, edge_uvs, edge_planes)
ROTUNDA_WARNINGS = []  # warnings recorded when stacked rotunda() openings slice narrow wall slivers
_GROUP_SEQ = 0


def _next_group():
    global _GROUP_SEQ
    _GROUP_SEQ += 1
    return _GROUP_SEQ


def ceil_height_at(x, y, ceil_z, half=16):
    """Minimum ceiling underside height over [x-half, x+half] x [y-half, y+half]
    for any sloped/vaulted ceiling whose top meets ceil_z."""
    z_best = float(ceil_z)
    for rr, axis, sg, z_lo, z_hi, top_z, _tex, _vb in SLOPED_CEILS:
        if not (z_lo < ceil_z <= top_z + 1e-3):
            continue
        if (rr[2] <= x - half + 1e-6 or rr[0] >= x + half - 1e-6 or
                rr[3] <= y - half + 1e-6 or rr[1] >= y + half - 1e-6):
            continue
        u0, u1 = (rr[0], rr[2]) if axis == 'x' else (rr[1], rr[3])
        run = u1 - u0
        if run <= 1e-6:
            continue
        c = x if axis == 'x' else y
        ov0 = max(u0, c - half)
        ov1 = min(u1, c + half)
        if sg > 0:
            z_min = z_lo + (z_hi - z_lo) * (ov0 - u0) / run
        else:
            z_min = z_lo + (z_hi - z_lo) * (u1 - ov1) / run
        if z_min < z_best:
            z_best = z_min
    return z_best


def _truss_hits(px, py, z_lo, z_hi, half=16):
    """True when a lamp box/light volume overlaps any overhead truss."""
    for tr, _axis, zb, zt, bh, knee, _tie, _tex, _solid in TRUSSES:
        tz0 = zb - max(0, knee)
        tz1 = max(zt, zb + bh)
        if (tr[0] < px + half and tr[2] > px - half and
                tr[1] < py + half and tr[3] > py - half and
                tz0 < z_hi and tz1 > z_lo):
            return True
    return False


def lamp(x, y, ceil, value=380, sym=True):
    """Ceiling lamp: flush fixture at z = ceil on flat ceilings, or a non-solid pendant fixture
    hung below sloped/vaulted roofs so lamps never clip into angled ceilings.
    Note: direct lamp() calls do not skip low eaves or dodge trusses — use room_lamps() for
    automatic >= 96u headroom, truss-avoidance, and non-sky ceiling checks. Direct calls emit
    stderr notes if a sloped pendant has < 96u headroom or if a flat lamp lacks a solid non-sky
    ceiling flush at z == ceil (the call-time check only sees geometry carved before the call;
    check.py is authoritative). Use point_light() for bare lights without a ceiling fixture."""
    pts = [(x, y)] + ([sym_pt(x, y)] if symmetric(sym) else [])
    for px, py in pts:
        z_box = ceil_height_at(px, py, ceil, half=16)
        if fixture_blocked((px - 16, py - 16, px + 16, py + 16), math.floor(z_box) - 48, math.floor(z_box)):
            continue
        if z_box < ceil - 1e-3:
            z_mount = int(math.floor(z_box))
            fl = _floor_below_rect((px - 16, py - 16, px + 16, py + 16), z_mount)
            if z_mount - fl < 96:
                print(f'note: lamp({px}, {py}, ceil={ceil}) under slope has only {z_mount - fl}u headroom (< 96); '
                      f'prefer room_lamps() or raise eave', file=sys.stderr)
            z_ctr = int(math.ceil(ceil_height_at(px, py, ceil, half=0)))
            PENDANT_LAMPS.append((px, py, z_mount, max(z_mount, z_ctr)))
            lights.append((px, py, z_mount - 40, round(value * LIGHT_SCALE)))
        else:
            r_lamp = (px - 16, py - 16, px + 16, py + 16)
            has_sky = False
            ceil_ok = True
            for i, j in cells(r_lamp):
                if any(a == ceil and m not in ('sky', 'lamp') for a, _b, m in cols[i][j]):
                    continue
                ceil_ok = False
                if any(a == ceil and m == 'sky' for a, _b, m in cols[i][j]):
                    has_sky = True
            if not ceil_ok:
                why = 'under open sky' if has_sky else 'floating below ceiling'
                print(
                    f'note: lamp({px}, {py}, ceil={ceil}) has no solid non-sky ceiling at z={ceil} '
                    f'({why}; match the room ceiling or use point_light())',
                    file=sys.stderr,
                )
            fill(r_lamp, ceil - 8, ceil, 'lamp', sym=False)
            lights.append((px, py, ceil - 40, round(value * LIGHT_SCALE)))


def room_lamps(r, ceil, step=256, value=380, sym=True):
    x0, y0, x1, y1 = r
    nx = max(1, round((x1 - x0) / step))
    ny = max(1, round((y1 - y0) / step))
    placed = 0
    for a in range(nx):
        for b in range(ny):
            x = x0 + (x1 - x0) * (2 * a + 1) // (2 * nx)
            y = y0 + (y1 - y0) * (2 * b + 1) // (2 * ny)
            p = _lamp_spot(r, x // 16 * 16, y // 16 * 16, ceil)
            if p:
                lamp(p[0], p[1], ceil, value, sym)
                placed += 1
    if not placed:
        print(f'note: room_lamps({r}, ceil={ceil}) placed 0 lamps (no non-sky ceiling spot found)', file=sys.stderr)


def _normalize_light_color(color):
    """Normalize an optional light _color override to a 3-component string (e.g. '255 124 44' or '1 0.45 0.15')."""
    if color is None:
        return None
    if isinstance(color, str):
        parts = color.split()
        if len(parts) != 3:
            raise ValueError(f'light color must have 3 RGB components, got {color!r}')
        try:
            vals = [float(p) for p in parts]
        except ValueError as exc:
            raise ValueError(f'light color components must be numbers, got {color!r}') from exc
        if not all(math.isfinite(v) and v >= 0 for v in vals):
            raise ValueError(f'light color components must be finite and >= 0, got {color!r}')
        return ' '.join(parts)
    if isinstance(color, (tuple, list)) and len(color) == 3:
        if any(isinstance(c, bool) or not isinstance(c, (int, float)) or not math.isfinite(c) or c < 0 for c in color):
            raise ValueError(f'light color components must be finite numbers >= 0, got {color!r}')
        return ' '.join(f'{c:g}' for c in color)
    raise ValueError(f'light color must be None, a 3-number string, or a 3-tuple/list, got {color!r}')


def point_light(x, y, z, value, wait='0.75', color=None, sym=True):
    """Place a bare point light entity (with optional per-light _color override), applying
    LIGHT_SCALE and map symmetry. Use for focal accents, lava underglow, or skylight shafts
    without recoloring the enclosing room theme; negative values emit Quake dark/antilight."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value == 0:
        raise ValueError(f'point_light value must be finite and non-zero, got {value!r}')
    wait_str = '0.75' if wait is None else str(wait).strip()
    try:
        wait_val = float(wait_str)
    except ValueError as exc:
        raise ValueError(f'point_light wait must be a finite number > 0, got {wait!r}') from exc
    if not math.isfinite(wait_val) or wait_val <= 0:
        raise ValueError(f'point_light wait must be a finite number > 0, got {wait!r}')
    norm_color = _normalize_light_color(color)
    scaled = round(value * LIGHT_SCALE)
    if scaled == 0:
        raise ValueError(
            f'point_light value {value!r} rounds to 0 after LIGHT_SCALE={LIGHT_SCALE!r}'
        )
    pts = [(x, y)]
    if symmetric(sym):
        sp = sym_pt(x, y)
        if sp != (x, y):
            pts.append(sp)
    for px, py in pts:
        if norm_color is not None:
            lights.append((px, py, z, scaled, wait_str, norm_color))
        elif wait_str != '0.75':
            lights.append((px, py, z, scaled, wait_str))
        else:
            lights.append((px, py, z, scaled))


def _lamp_spot(r, x, y, ceil, reach=160):
    """Nearest spot to (x, y) inside r where a ceiling lamp's box and its light are both in air
    with at least a 16u wall-clearance border (call room_lamps after the room's pillars, baffles,
    sloped ceilings, and trusses). None if nothing within reach."""
    def clear(px, py):
        if not (r[0] + 32 <= px <= r[2] - 32 and r[1] + 32 <= py <= r[3] - 32):
            return False
        z_eff = ceil_height_at(px, py, ceil, half=16)
        z_mount = int(math.floor(z_eff)) if z_eff < ceil - 1e-3 else ceil
        if _truss_hits(px, py, z_mount - 48, z_mount, half=16):
            return False
        if fixture_blocked((px - 16, py - 16, px + 16, py + 16), z_mount - 48, z_mount):
            return False
        for qx in (px - 16, px):
            for qy in (py - 16, py):
                i, j = (qx - XMIN) // C, (qy - YMIN) // C
                # Require an actual non-sky solid ceiling right at z == ceil (rejects both flush
                # and recessed sky oculi / taller openings).
                if not any(a == ceil and m not in ('sky', 'lamp') for a, b, m in cols[i][j]):
                    return False
                # No solid (except sloped-ceiling stand-in above z_mount) in [z_mount - 48, z_mount]
                for a, b, m in cols[i][j]:
                    if m == 'ceil_slope' and a >= z_mount - 1:
                        continue
                    if a < z_mount and b > z_mount - 48:
                        return False
                # Beneath sloped roofs, keep lamps at least 96u above the floor underneath
                if z_mount < ceil:
                    fl_below = [b for a, b, m in cols[i][j] if b <= z_mount - 48]
                    if not fl_below or z_mount - max(fl_below) < 96:
                        return False
        # Require a 1-cell (16u) non-solid cardinal border around the 32x32 lamp box at
        # [z_mount - 8, z_mount] so nudged lamps never sit flush against room walls, pillars, or
        # baffles (preventing cornice interference and jammed ceiling fixtures).
        for qx, qy in (
            (px - 32, py - 16), (px - 32, py),
            (px + 16, py - 16), (px + 16, py),
            (px - 16, py - 32), (px, py - 32),
            (px - 16, py + 16), (px, py + 16),
        ):
            bi, bj = (qx - XMIN) // C, (qy - YMIN) // C
            if not (0 <= bi < NX and 0 <= bj < NY):
                return False
            for a, b, m in cols[bi][bj]:
                if m == 'ceil_slope':
                    continue
                if a < z_mount and b > z_mount - 8:
                    return False
        return True
    for d in range(0, reach + 1, 16):
        ring = sorted({(x + dx, y + dy) for dx in range(-d, d + 1, 16) for dy in (-d, d)} |
                      {(x + dx, y + dy) for dy in range(-d, d + 1, 16) for dx in (-d, d)},
                      key=lambda p: ((p[0] - x) ** 2 + (p[1] - y) ** 2, p))
        for p in ring:
            if clear(*p):
                return p
    return None


SPAWN_META = {}        # optional per-spawn metadata keyed by index in `spawns` (e.g. {'arena': 1} for Q2 RA2)
RA2_ARENAS = []        # optional Rocket Arena 2 arenas: [{'arena': int, 'message': str, 'origin': str, 'angles': str}]
RA2_DEFAULT_ARENA = None  # optional integer `arena` key on Q2 worldspawn (openra2 g_spawn.c:910-915)


def _validate_ra2_arena_num(arena):
    if isinstance(arena, bool) or not isinstance(arena, int) or not (1 <= arena <= 8):
        raise ValueError(f'RA2 arena must be an integer in 1..8 (MAX_ARENAS=9), got {arena!r}')
    return arena


def _fmt_vec3_str(val, name):
    if isinstance(val, str):
        parts = val.split()
        if len(parts) != 3:
            raise ValueError(f'{name} must have 3 numeric components, got {val!r}')
        nums = [float(p) for p in parts]
    elif isinstance(val, (tuple, list)) and len(val) == 3:
        nums = [float(v) for v in val]
    else:
        raise ValueError(f'{name} must be a 3-number tuple/list or space-separated string, got {val!r}')
    if not all(math.isfinite(v) for v in nums):
        raise ValueError(f'{name} components must be finite, got {val!r}')
    return ' '.join(f'{v:g}' for v in nums)


def ra2_arena(num, name, origin, angles='0 0 0', default=False):
    """Declare a Quake 2 Rocket Arena 2 sub-arena (`info_player_intermission` with `arena` + `message`).

    OpenRA2 (`packetflinger/openra2` g_spawn.c:870-935) scans `info_player_intermission` entities
    for integer `arena` in 1..8 (`< MAX_ARENAS = 9`) and reads `message` as the arena name; maps
    without any `arena` key automatically run as a single arena (#1).
    """
    global RA2_DEFAULT_ARENA
    anum = _validate_ra2_arena_num(num)
    if not isinstance(name, str) or not name.strip() or any(ch in name for ch in ('"', '\n', '\r')):
        raise ValueError(f'RA2 arena name must be a non-empty string without quotes/newlines, got {name!r}')
    if any(entry['arena'] == anum for entry in RA2_ARENAS):
        raise ValueError(f'duplicate RA2 arena number {anum}')
    RA2_ARENAS.append({
        'arena': anum,
        'message': name.strip(),
        'origin': _fmt_vec3_str(origin, 'origin'),
        'angles': _fmt_vec3_str(angles, 'angles'),
    })
    if default:
        RA2_DEFAULT_ARENA = anum


def spawn(x, y, z, angle, label='', sym=True, arena=None):
    """info_player_deathmatch at (x, y) standing on floor z, facing angle.

    Pass `arena=1..8` on Quake 2 multi-arena Rocket Arena 2 maps to bind this spawn to that arena.
    """
    anum = _validate_ra2_arena_num(arena) if arena is not None else None
    idx0 = len(spawns)
    spawns.append((x, y, z, angle, label))
    if anum is not None:
        SPAWN_META[idx0] = {'arena': anum}
    if symmetric(sym):
        idx1 = len(spawns)
        spawns.append((*sym_pt(x, y), z, sym_ang(angle), label + "'"))
        if anum is not None:
            SPAWN_META[idx1] = {'arena': anum}


PLAYER_START = None    # optional explicit (x, y, floor_z, angle) for info_player_start
PLAYER_START2 = None   # optional explicit (x, y, floor_z, angle) for info_player_start2 (hub return spawn)
coop_spawns = []       # (x, y, floor_z, angle) for info_player_coop


def player_start(x, y, z, angle=0):
    """Explicit info_player_start at (x, y) standing on floor z, facing angle (single-player / coop P1).
    Overrides _out.py's fallback to spawns[0]. May only be called once per map."""
    global PLAYER_START
    if PLAYER_START is not None:
        raise ValueError('player_start() already set; a Quake map has one info_player_start')
    if not all(math.isfinite(v) for v in (x, y, z, angle)):
        raise ValueError(f'player_start coordinates and angle must be finite: {(x, y, z, angle)!r}')
    PLAYER_START = (x, y, z, angle)


def player_start2(x, y, z, angle=0):
    """Explicit info_player_start2 at (x, y) standing on floor z, facing angle (episode hub return spawn).
    Vanilla QuakeC SelectSpawnPoint spawns the player here when returning to start.bsp with any rune
    (serverflags != 0). May only be called once per map."""
    global PLAYER_START2
    if PLAYER_START2 is not None:
        raise ValueError('player_start2() already set; a Quake hub map has one info_player_start2')
    if not all(math.isfinite(v) for v in (x, y, z, angle)):
        raise ValueError(f'player_start2 coordinates and angle must be finite: {(x, y, z, angle)!r}')
    PLAYER_START2 = (x, y, z, angle)


def coop_spawn(x, y, z, angle=0, sym=False):
    """info_player_coop at (x, y) standing on floor z, facing angle (players 2-4 in Quake coop)."""
    if not all(math.isfinite(v) for v in (x, y, z, angle)):
        raise ValueError(f'coop_spawn coordinates and angle must be finite: {(x, y, z, angle)!r}')
    coop_spawns.append((x, y, z, angle))
    if symmetric(sym):
        coop_spawns.append((*sym_pt(x, y), z, sym_ang(angle)))


# --- Quake 1 SP entity spawnflags & wiring helpers ----------------------------------------
SPAWNFLAG_AMBUSH = 1
SPAWNFLAG_ZOMBIE_AMBUSH = 2
SPAWNFLAG_NOT_EASY = 256
SPAWNFLAG_NOT_NORMAL = 512
SPAWNFLAG_NOT_HARD = 1024
SPAWNFLAG_NOT_DM = 2048

DOOR_START_OPEN = 1
DOOR_DONT_LINK = 4
DOOR_GOLD_KEY = 8
DOOR_SILVER_KEY = 16
DOOR_TOGGLE = 32

# Quake 2 g_func.c mover spawnflag bits (where they differ from Quake 1)
Q2_DOOR_REVERSE = 2
Q2_DOOR_CRUSHER = 4
Q2_DOOR_NOMONSTER = 8
Q2_DOOR_ANIMATED = 16
Q2_DOOR_ANIMATED_FAST = 64
Q2_DOOR_X_AXIS = 64
Q2_DOOR_Y_AXIS = 128

SECRET_OPEN_ONCE = 1
SECRET_1ST_LEFT = 2
SECRET_1ST_DOWN = 4
SECRET_NO_SHOOT = 8
SECRET_YES_SHOOT = 16
Q2_SECRET_ALWAYS_SHOOT = 1

PLAT_LOW_TRIGGER = 1
Q2_TRAIN_START_ON = 1
Q2_TRAIN_TOGGLE = 2
Q2_TRAIN_BLOCK_STOPS = 4
Q2_PATH_CORNER_TELEPORT = 1
Q2_PUSH_ONCE = 1
TELE_PLAYER_ONLY = 1
TELE_SILENT = 2
TRIGGER_NOTOUCH = 1
TRIGGER_NOMESSAGE = 1
CHANGELEVEL_NO_INTERMISSION = 1

_SKILL_ALIAS = {'easy': 'easy', 'normal': 'normal', 'medium': 'normal', 'hard': 'hard'}
_DOOR_KEY_FLAGS = {
    'silver': DOOR_SILVER_KEY, 'key1': DOOR_SILVER_KEY, 'item_key1': DOOR_SILVER_KEY, 1: DOOR_SILVER_KEY,
    'gold': DOOR_GOLD_KEY, 'key2': DOOR_GOLD_KEY, 'item_key2': DOOR_GOLD_KEY, 2: DOOR_GOLD_KEY,
}
_KEY_KIND_MAP = {
    'silver': ('item_key1', 'SKEY'), 'key1': ('item_key1', 'SKEY'), 'item_key1': ('item_key1', 'SKEY'), 1: ('item_key1', 'SKEY'),
    'gold': ('item_key2', 'GKEY'), 'key2': ('item_key2', 'GKEY'), 'item_key2': ('item_key2', 'GKEY'), 2: ('item_key2', 'GKEY'),
}
_EPISODE_BIT_MAP = {
    1: (1, 'SIGIL1'), 'e1': (1, 'SIGIL1'), 'ep1': (1, 'SIGIL1'), 'episode1': (1, 'SIGIL1'),
    2: (2, 'SIGIL2'), 'e2': (2, 'SIGIL2'), 'ep2': (2, 'SIGIL2'), 'episode2': (2, 'SIGIL2'),
    3: (4, 'SIGIL3'), 'e3': (4, 'SIGIL3'), 'ep3': (4, 'SIGIL3'), 'episode3': (4, 'SIGIL3'),
    4: (8, 'SIGIL4'), 'e4': (8, 'SIGIL4'), 'ep4': (8, 'SIGIL4'), 'episode4': (8, 'SIGIL4'),
}
_SETSKILL_MAP = {
    0: '0', '0': '0', 'easy': '0',
    1: '1', '1': '1', 'normal': '1', 'medium': '1',
    2: '2', '2': '2', 'hard': '2',
    3: '3', '3': '3', 'nightmare': '3',
}


def _num_val(v):
    if isinstance(v, bool):
        raise ValueError(f'expected number, got bool {v!r}')
    fv = float(v)
    if not math.isfinite(fv):
        raise ValueError(f'expected finite number, got {v!r}')
    return int(fv) if fv.is_integer() else fv


def _int_spawnflags(spawnflags=0):
    if isinstance(spawnflags, bool) or not isinstance(spawnflags, int) or spawnflags < 0:
        raise ValueError(f'spawnflags must be a non-negative integer, got {spawnflags!r}')
    return spawnflags


def _skill_spawnflags(spawnflags=0, *, not_easy=False, not_normal=False, not_hard=False, not_dm=False, skills=None):
    """Combine raw spawnflags with Quake 1 skill/DM exclusion bits (256/512/1024/2048)."""
    flags = _int_spawnflags(spawnflags)
    if skills is not None:
        if not_easy or not_normal or not_hard:
            raise ValueError('pass either skills= or not_easy/not_normal/not_hard, not both')
        if isinstance(skills, str):
            skills = (skills,)
        norm = set()
        for sk in skills:
            k = sk.lower() if isinstance(sk, str) else None
            if k not in _SKILL_ALIAS:
                raise ValueError(f'unknown skill {sk!r}; expected easy, normal (or medium), hard')
            norm.add(_SKILL_ALIAS[k])
        if not norm:
            raise ValueError('skills must be non-empty')
        if 'easy' not in norm:
            flags |= SPAWNFLAG_NOT_EASY
        if 'normal' not in norm:
            flags |= SPAWNFLAG_NOT_NORMAL
        if 'hard' not in norm:
            flags |= SPAWNFLAG_NOT_HARD
    if not_easy:
        flags |= SPAWNFLAG_NOT_EASY
    if not_normal:
        flags |= SPAWNFLAG_NOT_NORMAL
    if not_hard:
        flags |= SPAWNFLAG_NOT_HARD
    if not_dm:
        flags |= SPAWNFLAG_NOT_DM
    return flags


def _check_ent_str(val, field, *, allow_whitespace=True):
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f'{field} must be a non-empty string, got {val!r}')
    if any(ch in val for ch in ('"', '\n', '\r')):
        raise ValueError(f'{field} cannot contain double quotes or newlines (breaks Quake .map entities): {val!r}')
    if not allow_whitespace and any(ch.isspace() for ch in val):
        raise ValueError(f'{field} cannot contain whitespace: {val!r}')
    return val


def _wiring_keys(*, target=None, targetname=None, killtarget=None, delay=None, message=None):
    out = {}
    if target is not None:
        out['target'] = _check_ent_str(target, 'target', allow_whitespace=False)
    if targetname is not None:
        out['targetname'] = _check_ent_str(targetname, 'targetname', allow_whitespace=False)
    if killtarget is not None:
        out['killtarget'] = _check_ent_str(killtarget, 'killtarget', allow_whitespace=False)
    if delay is not None:
        d = _num_val(delay)
        if d < 0:
            raise ValueError(f'delay must be >= 0, got {delay!r}')
        out['delay'] = d
    if message is not None:
        out['message'] = _check_ent_str(message, 'message', allow_whitespace=True)
    return out


items = []         # (classname, x, y, floor_z, spawnflags, label); also populated by _itemh.py
ITEM_META = {}     # items list index -> optional wiring dict (do not reorder/filter `items` in place without remapping indices)
MONSTERS = []      # list of dicts: classname, x, y, z, angle, hull, spawnflags, keys
TRIGGERS = []      # list of dicts: classname, keys, plus rect/z0/z1 (brush) or origin (point)
AMBIENTS = []      # list of dicts: classname, origin=[x, y, z], keys (Q1 ambient_* / Q2 target_speaker)

# Vanilla Quake 1 (id1) monster catalog: classname -> (hull, mins, maxs, move_type)
MONSTER_DEFS = {
    'monster_army':        (1, (-16, -16, -24), (16, 16, 40), 'walk'),
    'monster_dog':         (2, (-32, -32, -24), (32, 32, 40), 'walk'),
    'monster_ogre':        (2, (-32, -32, -24), (32, 32, 64), 'walk'),
    'monster_knight':      (1, (-16, -16, -24), (16, 16, 40), 'walk'),
    'monster_hell_knight': (1, (-16, -16, -24), (16, 16, 40), 'walk'),
    'monster_enforcer':    (1, (-16, -16, -24), (16, 16, 40), 'walk'),
    'monster_demon1':      (2, (-32, -32, -24), (32, 32, 64), 'walk'),
    'monster_wizard':      (1, (-16, -16, -24), (16, 16, 40), 'fly'),
    'monster_zombie':      (1, (-16, -16, -24), (16, 16, 40), 'walk'),
    'monster_tarbaby':     (1, (-16, -16, -24), (16, 16, 40), 'walk'),
    'monster_shalrath':    (2, (-32, -32, -24), (32, 32, 64), 'walk'),
    'monster_shambler':    (2, (-32, -32, -24), (32, 32, 64), 'walk'),
    'monster_fish':        (1, (-16, -16, -24), (16, 16, 24), 'swim'),
    'monster_boss':        (2, (-128, -128, -24), (128, 128, 256), 'boss'),
    'monster_oldone':      (2, (-160, -128, -24), (160, 128, 256), 'boss'),
}


def monster(cls, x, y, z, angle=0, ambush=False, spawnflags=0,
            not_easy=False, not_normal=False, not_hard=False, not_dm=False, skills=None,
            target=None, targetname=None, killtarget=None, delay=None, message=None,
            crucified=False, sym=False):
    """Place a vanilla Quake 1 monster at (x, y) with bbox bottom on floor z (origin at z + 24).
    ambush=True prevents waking on nearby gunfire: sets spawnflag 1 for most monsters, or
    spawnflag 2 for monster_zombie (where bit 1 is SPAWN_CRUCIFIED; ai.qc checks spawnflags & 3).
    Pass crucified=True for a crucified monster_zombie (mutually exclusive with ambush=True;
    mount within 16u in front of a solid non-sky wall facing away from the wall).
    Skill spawnflags: 256 (not_easy), 512 (not_normal), 1024 (not_hard), 2048 (not_dm),
    or skills=('normal','hard')."""
    if cls not in MONSTER_DEFS:
        raise ValueError(f'unknown Quake 1 monster {cls!r}; expected one of {sorted(MONSTER_DEFS)}')
    if not all(math.isfinite(v) for v in (x, y, z, angle)):
        raise ValueError(f'monster coordinates and angle must be finite: {(x, y, z, angle)!r}')
    flags = _skill_spawnflags(spawnflags, not_easy=not_easy, not_normal=not_normal,
                              not_hard=not_hard, not_dm=not_dm, skills=skills)
    if ambush and crucified:
        raise ValueError('monster_zombie cannot be both crucified and ambush')
    if ambush:
        flags |= SPAWNFLAG_ZOMBIE_AMBUSH if cls == 'monster_zombie' else SPAWNFLAG_AMBUSH
    if crucified:
        if cls != 'monster_zombie':
            raise ValueError(f'crucified=True is only valid on monster_zombie, got {cls!r}')
        flags |= 1
    keys = _wiring_keys(target=target, targetname=targetname, killtarget=killtarget,
                        delay=delay, message=message)
    hull = MONSTER_DEFS[cls][0]
    MONSTERS.append(dict(classname=cls, x=x, y=y, z=z, angle=angle, hull=hull, spawnflags=flags, keys=dict(keys)))
    if symmetric(sym):
        sx, sy = sym_pt(x, y)
        MONSTERS.append(dict(classname=cls, x=sx, y=sy, z=z, angle=sym_ang(angle), hull=hull,
                             spawnflags=flags, keys=dict(keys)))


def key(kind, x, y, z, sym=False, target=None, targetname=None, killtarget=None,
        delay=None, message=None, spawnflags=0,
        not_easy=False, not_normal=False, not_hard=False, not_dm=False, skills=None):
    """Place a Quake 1 Silver ('silver'/1/'item_key1') or Gold ('gold'/2/'item_key2') key on floor z.
    Appearance and pickup sound follow WORLDTYPE (0 medieval, 1 runic, 2 base). Written at z + 32
    so its [-16..16]x[-16..16]x[-24..32] bbox drops cleanly onto floor z. Usable in _layout.py or _items.py."""
    norm_kind = kind.lower() if isinstance(kind, str) else kind
    if isinstance(kind, bool) or norm_kind not in _KEY_KIND_MAP:
        raise ValueError(f"key kind must be 'silver'/'gold' (or 1/2/'item_key1'/'item_key2'), got {kind!r}")
    if not all(math.isfinite(v) for v in (x, y, z)):
        raise ValueError(f'key coordinates must be finite: {(x, y, z)!r}')
    cls, lab = _KEY_KIND_MAP[norm_kind]
    flags = _skill_spawnflags(spawnflags, not_easy=not_easy, not_normal=not_normal,
                              not_hard=not_hard, not_dm=not_dm, skills=skills)
    meta = _wiring_keys(target=target, targetname=targetname, killtarget=killtarget,
                        delay=delay, message=message)
    idx = len(items)
    items.append((cls, x, y, z, flags, lab))
    if meta:
        ITEM_META[idx] = dict(meta)
    if symmetric(sym):
        sidx = len(items)
        items.append((cls, *sym_pt(x, y), z, flags, lab))
        if meta:
            ITEM_META[sidx] = dict(meta)


def _episode_bit(episode):
    norm = episode.lower() if isinstance(episode, str) else episode
    if isinstance(episode, bool) or norm not in _EPISODE_BIT_MAP:
        raise ValueError(f"episode must be 1..4 (or 'e1'..'e4' / 'ep1'..'ep4'), got {episode!r}")
    return _EPISODE_BIT_MAP[norm]


def sigil(episode, x, y, z, sym=False, target=None, targetname=None, killtarget=None,
          delay=None, message=None, spawnflags=0,
          not_easy=False, not_normal=False, not_hard=False, not_dm=False, skills=None):
    """Place a Quake 1 episode rune (item_sigil) for episode 1..4 on floor z (written at z + 32).
    Sets episode spawnflag 1 (E1), 2 (E2), 4 (E3), or 8 (E4); picking it up sets the matching
    serverflags bit for start.bsp hub gates and info_player_start2. Usable in _layout.py or _items.py."""
    bit, lab = _episode_bit(episode)
    if not all(math.isfinite(v) for v in (x, y, z)):
        raise ValueError(f'sigil coordinates must be finite: {(x, y, z)!r}')
    flags = _skill_spawnflags(spawnflags, not_easy=not_easy, not_normal=not_normal,
                              not_hard=not_hard, not_dm=not_dm, skills=skills)
    if (flags & 15) and (flags & 15) != bit:
        raise ValueError(f'sigil episode={episode!r} (bit {bit}) conflicts with spawnflags={spawnflags!r}')
    flags |= bit
    meta = _wiring_keys(target=target, targetname=targetname, killtarget=killtarget,
                        delay=delay, message=message)
    idx = len(items)
    items.append(('item_sigil', x, y, z, flags, lab))
    if meta:
        ITEM_META[idx] = dict(meta)
    if symmetric(sym):
        sidx = len(items)
        items.append(('item_sigil', *sym_pt(x, y), z, flags, lab))
        if meta:
            ITEM_META[sidx] = dict(meta)




liquids = []       # (rect, z0, z1, texture): lava etc., written as world brushes, not in the grid
LIQUID_META = {}   # liquids index -> optional dict(open_sides=[...], waterfall=True)
teleports = []     # (pad rect, pad top z, dest x, dest y, dest floor z, dest angle)
TELE_META = {}     # teleports index -> optional dict(height=..., race_flags=..., kind=..., dest=..., drop_in=...)
TELE_DESTS = {}    # targetname -> dict(dx=..., dy=..., dz=..., ang=..., drop_in=bool) for shared destinations
RACE_ROUTES = []   # list of KTX/standalone race route dicts added by race_route()


# Stock Quake 1 / QuakeWorld positional ambient entities (id1/QW misc.qc; ATTN_STATIC).
Q1_AMBIENT_CLASSES = {
    'drip': 'ambient_drip',               # ambience/drip1.wav (vol 0.5)
    'drone': 'ambient_drone',             # ambience/drone6.wav (vol 0.5)
    'comp_hum': 'ambient_comp_hum',       # ambience/comp1.wav (vol 1.0)
    'flouro_buzz': 'ambient_flouro_buzz', # ambience/buzz1.wav (vol 1.0; id spelling)
    'fluoro_buzz': 'ambient_flouro_buzz', # spelling alias -> ambient_flouro_buzz
    'light_buzz': 'ambient_light_buzz',   # ambience/fl_hum1.wav (vol 0.5)
    'suck_wind': 'ambient_suck_wind',     # ambience/suck1.wav (vol 1.0)
    'wind': 'ambient_suck_wind',          # short alias -> ambient_suck_wind
    'swamp1': 'ambient_swamp1',           # ambience/swamp1.wav (vol 0.5)
    'swamp2': 'ambient_swamp2',           # ambience/swamp2.wav (vol 0.5)
    'thunder': 'ambient_thunder',         # ambience/thunder1.wav (vol 0.5)
}
_Q1_AMBIENT_CANONICAL = frozenset(Q1_AMBIENT_CLASSES.values())

# Stock Quake 2 baseq2/sound/world/*.wav presets for target_speaker (g_target.c).
# Direct relative sound paths (e.g. 'world/amb10.wav' or 'world/curnt1') are also accepted in Q2.
Q2_AMBIENT_SOUNDS = {
    'drip': 'world/drip_amb.wav',
    'drone': 'world/amb18.wav',
    'comp_hum': 'world/comp_hum1.wav',
    'flouro_buzz': 'world/amb2.wav',
    'fluoro_buzz': 'world/amb2.wav',
    'light_buzz': 'world/amb7.wav',
    'suck_wind': 'world/wind2.wav',
    'wind': 'world/wind2.wav',
    'water': 'world/water1.wav',
    'stream': 'world/curnt2.wav',
    'fan': 'world/fan1.wav',
    'lava': 'world/lava1.wav',
    'machinery': 'world/amb9.wav',
}
_Q2_SPEAKER_FLAG_MASK = 1 | 2 | 4 | 8 | 256 | 512 | 1024 | 2048 | 4096  # looped-on/off, reliable, rerelease no-stereo, skill/DM/coop flags


def _resolve_q2_ambient_noise(kind):
    low = kind.lower()
    if low in Q2_AMBIENT_SOUNDS:
        return Q2_AMBIENT_SOUNDS[low]
    if low.startswith('ambient_'):
        raise ValueError(
            f"Q1 classname {kind!r} is not valid in Quake 2 (GAME=q2); use a short preset "
            f"{sorted(Q2_AMBIENT_SOUNDS)} or a relative sound/ path like 'world/amb18.wav'"
        )
    if low in ('swamp1', 'swamp2', 'thunder'):
        raise ValueError(
            f"Q1 ambient preset {kind!r} has no stock Quake 2 baseq2/sound/world/ counterpart; "
            f"use a Q2 preset {sorted(Q2_AMBIENT_SOUNDS)} or an explicit path like 'world/amb18.wav'"
        )
    if '/' in kind or low.endswith('.wav'):
        parts = kind.split('/')
        if '\\' in kind or any(not seg or seg in ('.', '..') for seg in parts):
            raise ValueError(
                f"Q2 target_speaker noise must be a clean relative path under sound/ "
                f"(e.g. 'world/amb18.wav'), got {kind!r}"
            )
        if low.startswith('sound/'):
            raise ValueError(
                f"Q2 target_speaker noise is already relative to sound/ — omit the 'sound/' prefix "
                f"(e.g. 'world/amb18.wav'), got {kind!r}"
            )
        base = parts[-1]
        if base.lower() == '.wav':
            raise ValueError(f'Q2 target_speaker noise has empty filename: {kind!r}')
        if '.' in base and not kind.endswith('.wav'):
            raise ValueError(
                f'Q2 target_speaker noise must use a lowercase .wav suffix '
                f'(SP_target_speaker checks case-sensitive ".wav" and appends .wav otherwise), got {kind!r}'
            )
        return kind if kind.endswith('.wav') else f'{kind}.wav'
    raise ValueError(
        f"unknown Quake 2 ambient kind {kind!r}; expected one of {sorted(Q2_AMBIENT_SOUNDS)} "
        f"or a relative .wav path like 'world/amb18.wav'"
    )


def _point_in_open_air(x, y, z):
    """Return True iff (x, y, z) lies strictly inside open air in every grid column it touches."""
    fx = (x - XMIN) / C
    fy = (y - YMIN) / C
    rfx, rfy = round(fx), round(fy)
    xs = (rfx - 1, rfx) if abs(fx - rfx) < 1e-9 else (math.floor(fx),)
    ys = (rfy - 1, rfy) if abs(fy - rfy) < 1e-9 else (math.floor(fy),)
    for i in xs:
        if not (0 <= i < NX):
            return False
        for j in ys:
            if not (0 <= j < NY):
                return False
            if not any(z_lo < z < z_hi for z_lo, z_hi in _col_air(cols[i][j])):
                return False
    return True


def ambient(kind, x, y, z, sym=True, *,
            volume=None, attenuation=None, looped=None, reliable=False,
            spawnflags=None, targetname=None):
    """Place a positional ambient sound entity at (x, y, z) with map symmetry.

    - Quake 1 (`GAME=q1`, default): maps short aliases (`'drip'`, `'drone'`, `'comp_hum'`,
      `'flouro_buzz'`, `'light_buzz'`, `'suck_wind'`/`'wind'`, `'swamp1'`, `'swamp2'`,
      `'thunder'`) or canonical `ambient_*` classnames to vanilla QuakeC `ambient_*` point
      entities (`misc.qc`, hardcoded `ATTN_STATIC` local loops).
    - Quake 2 (`GAME=q2`): emits `target_speaker` (`g_target.c`), mapping shared short presets
      (`'drip'`, `'drone'`, `'comp_hum'`, `'flouro_buzz'`, `'light_buzz'`, `'wind'`, `'water'`,
      `'fan'`, `'lava'`, `'machinery'`) or any explicit `sound/`-relative `.wav` path (e.g.
      `'world/amb10.wav'`). Defaults to `spawnflags=1` (`looped-on`; vanilla Q2 / Q2PRO play
      looped `s.sound` at fixed volume 1.0 / `ATTN_STATIC` — Q2 rerelease honors `attenuation`,
      though `ambient()` rejects non-`3` on loops). Pass `looped='off'` (`spawnflags=2`) with
      `targetname=` for toggleable loops, or `looped=False` with `targetname=` (and optional
      `volume` in `(0, 1]`, `attenuation` in `(-1, 1, 2, 3)`, `reliable=True`) for triggered
      one-shot speakers.

    Symmetric copies deduplicate automatically when `(x, y)` sits on the symmetry center/axis.
    In Q2 mode, emits a call-time stderr note if `(x, y, z)` (or its symmetric copy) sits in or on
    solid geometry in `cols` (in-solid Q2 `target_speaker` entities have no BSP cluster and are
    culled silent; call `ambient()` after carving and keep origins in open air, `16u+` off
    floors/walls).
    """
    raw_kind = _check_ent_str(kind, 'ambient kind', allow_whitespace=False)
    nx, ny, nz = _num_val(x), _num_val(y), _num_val(z)
    if not (XMIN < nx < XMAX and YMIN < ny < YMAX and BOT < nz < TOP):
        raise ValueError(
            f'ambient origin ({nx}, {ny}, {nz}) must be strictly inside map bounds '
            f'({XMIN}..{XMAX}) x ({YMIN}..{YMAX}) x ({BOT}..{TOP})'
        )
    if not isinstance(reliable, bool):
        raise ValueError(f'ambient reliable must be bool, got {reliable!r}')

    if _is_q2_mode():
        noise = _resolve_q2_ambient_noise(raw_kind)
        if looped is None:
            loop_bit = None
        elif looped is True or (isinstance(looped, str) and looped.lower() == 'on'):
            loop_bit = 1
        elif isinstance(looped, str) and looped.lower() == 'off':
            loop_bit = 2
        elif looped is False:
            loop_bit = 0
        else:
            raise ValueError(f"ambient looped must be True/'on', 'off', False, or None, got {looped!r}")

        if spawnflags is not None:
            flags = _int_spawnflags(spawnflags)
            if flags & ~_Q2_SPEAKER_FLAG_MASK:
                raise ValueError(
                    f'unsupported Q2 target_speaker spawnflags {flags!r} '
                    f'(valid bits: 1=looped-on, 2=looped-off, 4=reliable, 8=rerelease no-stereo, 256/512/1024/2048/4096=skill/DM/coop)'
                )
            if (flags & 3) == 3:
                raise ValueError('Q2 target_speaker cannot set both looped-on (1) and looped-off (2)')
            if loop_bit is not None and (flags & 3) != loop_bit:
                raise ValueError(f'ambient spawnflags={flags!r} conflicts with looped={looped!r}')
            if reliable and not (flags & 4):
                raise ValueError(f'ambient spawnflags={flags!r} conflicts with reliable=True (requires bit 4)')
        else:
            flags = (1 if loop_bit is None else loop_bit) | (4 if reliable else 0)

        if (flags & 4) and (flags & 3):
            raise ValueError(
                'Q2 target_speaker reliable flag (4) only applies to non-looped one-shot speakers (looped=False)'
            )

        tname = _check_ent_str(targetname, 'targetname', allow_whitespace=False) if targetname is not None else None
        if not (flags & 1) and tname is None:
            raise ValueError(
                'non-auto-started Q2 target_speaker (looped=False or looped="off") requires targetname= '
                'so it can be triggered'
            )

        keys = {'noise': noise}
        if flags:
            keys['spawnflags'] = flags

        if volume is not None:
            vol = _num_val(volume)
            if not (0 < vol <= 1.0):
                raise ValueError(
                    f'Q2 target_speaker volume must be in (0, 1.0] (0 defaults to 1.0 in g_target.c), got {volume!r}'
                )
            if (flags & 3) and abs(float(vol) - 1.0) > 1e-6:
                raise ValueError(
                    f'Q2 looped target_speaker ignores non-1.0 volume (fixed volume 1.0 via s.sound '
                    f'in vanilla Q2, Q2PRO, and rerelease); got volume={volume!r} '
                    f'(use looped=False for triggered volume control)'
                )
            keys['volume'] = vol

        if attenuation is not None:
            if isinstance(attenuation, bool) or attenuation not in (-1, 1, 2, 3):
                raise ValueError(
                    f'Q2 target_speaker attenuation must be -1 (none), 1 (normal), 2 (idle), or 3 (ambient), '
                    f'got {attenuation!r}'
                )
            atten = int(attenuation)
            if (flags & 3) and atten != 3:
                raise ValueError(
                    f'Q2 looped target_speaker ignores non-3 attenuation in vanilla Q2 / Q2PRO '
                    f'(fixed ATTN_STATIC via s.sound; Q2 rerelease honors loop_attenuation); '
                    f'got attenuation={attenuation!r} (use looped=False for triggered attenuation control)'
                )
            keys['attenuation'] = atten

        if tname is not None:
            keys['targetname'] = tname
        cls = 'target_speaker'
    else:
        low = raw_kind.lower()
        if low in _Q1_AMBIENT_CANONICAL:
            cls = low
        elif low in Q1_AMBIENT_CLASSES:
            cls = Q1_AMBIENT_CLASSES[low]
        else:
            raise ValueError(
                f'unknown Quake 1 ambient kind {kind!r}; expected one of {sorted(_Q1_AMBIENT_CANONICAL)} '
                f'or short aliases {sorted(Q1_AMBIENT_CLASSES)}'
            )
        bad_q2 = []
        if volume is not None:
            bad_q2.append('volume')
        if attenuation is not None:
            bad_q2.append('attenuation')
        if looped is not None and looped is not True and not (isinstance(looped, str) and looped.lower() == 'on'):
            bad_q2.append('looped')
        if reliable:
            bad_q2.append('reliable')
        if spawnflags is not None:
            bad_q2.append('spawnflags')
        if targetname is not None:
            bad_q2.append('targetname')
        if bad_q2:
            raise ValueError(
                f"{', '.join(bad_q2)} only apply to Quake 2 target_speaker (GAME=q2); "
                f'vanilla Quake 1 {cls} entities hardcode ATTN_STATIC loops with no targetname'
            )
        keys = {}

    pts = [(nx, ny)]
    if symmetric(sym):
        sp = sym_pt(nx, ny)
        spx, spy = _num_val(sp[0]), _num_val(sp[1])
        if (spx, spy) != (nx, ny):
            pts.append((spx, spy))
    for px, py in pts:
        if _is_q2_mode() and not _point_in_open_air(px, py, nz):
            print(
                f'note: ambient({kind!r}, {px}, {py}, {nz}) sits in/on solid geometry '
                f'(in Q2, an in-solid target_speaker has no BSP cluster and is culled silent; '
                f'keep origins in open air, 16u+ off floors/walls, and call ambient() after carving)',
                file=sys.stderr,
            )
        AMBIENTS.append(dict(classname=cls, origin=[px, py, nz], keys=dict(keys)))


def liquid(r, z0, z1, tex=None, sym=True, open_sides=None, waterfall=False):
    """Water / slime / lava volume (`tex` defaults to `LIQUID_TEX`).
    In Q1, the texture name decides ('*water..', '*slime..', '*lava..').
    In Q2, the texture's .wal_json contents (WATER/SLIME/LAVA) decides; map_tex() strips any leading '*'.
    Span wall-to-wall across a sealed basin (letting qbsp clip against solid islands/stairs) rather than
    splitting into partial sub-boxes. Pass open_sides=('-x', ...) or waterfall=True to opt out of
    check.py / texcheck.py uncontained-liquid vertical-face checks for intentional waterfalls."""
    if tex is None:
        tex = LIQUID_TEX
    if not isinstance(waterfall, bool):
        raise ValueError(f'waterfall must be bool, got {waterfall!r}')
    norm_sides = None
    if open_sides is not None:
        raw_sides = (open_sides,) if isinstance(open_sides, str) else tuple(open_sides)
        for s in raw_sides:
            if s not in SIDE_ROT:
                raise ValueError(f'invalid open_sides entry {s!r}; expected one of {tuple(SIDE_ROT)}')
        norm_sides = tuple(sorted(set(raw_sides)))
    for copy_idx, rr in enumerate(_both(r, sym)):
        li = len(liquids)
        liquids.append((rr, z0, z1, tex))
        meta = {}
        if waterfall:
            meta['waterfall'] = True
        if norm_sides:
            sides_use = tuple(sorted({SIDE_ROT[s] for s in norm_sides})) if copy_idx == 1 else norm_sides
            meta['open_sides'] = list(sides_use)
        if meta:
            LIQUID_META[li] = meta


def _resolve_tele_dest(dx, dy, dz, ang, dest=None, drop_in=False, *, is_copy=False, grid_16=False):
    """Resolve inline (dx, dy, dz, ang) or named tele_dest() target into
    (dx, dy, dz, ang, dest_name_or_None, eff_drop_in)."""
    if not isinstance(drop_in, bool):
        raise ValueError(f'drop_in must be bool, got {drop_in!r}')
    if dest is not None:
        dname = _check_ent_str(dest, 'dest', allow_whitespace=False)
        if any(v is not None for v in (dx, dy, dz, ang)):
            raise ValueError('pass either (dx, dy, dz, ang) or dest=, not both')
        if dname not in TELE_DESTS:
            raise ValueError(f'unknown tele_dest {dname!r}; register it with tele_dest() first')
        sym_name = f'{dname}_sym'
        use_name = sym_name if (is_copy and sym_name in TELE_DESTS) else dname
        spec = TELE_DESTS[use_name]
        if drop_in and not spec['drop_in']:
            raise ValueError(
                f'tele_dest {use_name!r} was registered with drop_in=False; '
                f'pass drop_in=True on tele_dest() instead'
            )
        eff_drop_in = bool(spec['drop_in'])
        if eff_drop_in and _is_q2_mode():
            raise ValueError(
                'elevated drop_in=True exits are Quake 1 only '
                '(Quake 2 misc_teleporter_dest spawns a solid 64x64 dmspot pad model)'
            )
        return (spec['dx'], spec['dy'], spec['dz'], spec['ang'], use_name, eff_drop_in)
    if any(v is None for v in (dx, dy, dz, ang)):
        raise ValueError('teleporter requires either (dx, dy, dz, ang) or dest=')
    if grid_16:
        assert all(math.isfinite(v) and v % 16 == 0 for v in (dx, dy, dz)), 'use 16-grid fixture coordinates'
        assert math.isfinite(ang), 'finite destination angle required'
        ndx, ndy, ndz, nang = int(dx), int(dy), int(dz), ang
    else:
        ndx, ndy, ndz, nang = _num_val(dx), _num_val(dy), _num_val(dz), _num_val(ang)
    if drop_in and _is_q2_mode():
        raise ValueError(
            'elevated drop_in=True exits are Quake 1 only '
            '(Quake 2 misc_teleporter_dest spawns a solid 64x64 dmspot pad model)'
        )
    if is_copy:
        sx, sy = sym_pt(ndx, ndy)
        return (sx, sy, ndz, sym_ang(nang), None, drop_in)
    return (ndx, ndy, ndz, nang, None, drop_in)


def tele_dest(name, dx, dy, dz, ang, *, mat=None, drop_in=False, sym=True):
    """Register a named, shareable teleporter destination (`info_teleport_destination` in Q1,
    `misc_teleporter_dest` in Q2) so multiple triggers can target it via `dest=name` without
    duplicating destination entities, exit mats, or triggering wiring warnings.

    - `drop_in=True` (Q1 only): marks an intentional elevated mid-air arrival above a lower floor
      (validated by `check.py` for hull clearance, unobstructed drop, non-hazard landing, safe
      <=224u dry fall or water landing, and non-overlap with triggers/spawns).
    - `mat`: optional solid texture (e.g. `'bk_telemat'`) for one shared 64x64 floor inlay at `dz`
      (rejected when `drop_in=True`).
    - Under `SYM='rotate'|'mirror'` with `sym=True`: registers `f'{name}_sym'` at `sym_pt(dx, dy)`
      when off-axis, or deduplicates to the single shared `name` when `(dx, dy)` lies on the
      symmetry center/axis. Pass `sym=False` for a single shared destination across both halves.
    Returns `name`."""
    dname = _check_ent_str(name, 'tele_dest name', allow_whitespace=False)
    if dname.startswith('tele') and dname[4:].isdigit():
        raise ValueError(f'tele_dest name {dname!r} is reserved for auto-generated tele<N> targets')
    if dname in TELE_DESTS:
        raise ValueError(f'duplicate tele_dest name {dname!r}')
    if not isinstance(drop_in, bool):
        raise ValueError(f'tele_dest drop_in must be bool, got {drop_in!r}')
    if drop_in and _is_q2_mode():
        raise ValueError(
            'elevated drop_in=True exits are Quake 1 only '
            '(Quake 2 misc_teleporter_dest spawns a solid 64x64 dmspot pad model)'
        )
    ndx, ndy, ndz, nang = _num_val(dx), _num_val(dy), _num_val(dz), _num_val(ang)
    if not (XMIN < ndx < XMAX and YMIN < ndy < YMAX and BOT < ndz < TOP):
        raise ValueError(
            f'tele_dest origin ({ndx}, {ndy}, {ndz}) must be strictly inside map bounds '
            f'({XMIN}..{XMAX}) x ({YMIN}..{YMAX}) x ({BOT}..{TOP})'
        )
    if mat is not None:
        if drop_in:
            raise ValueError('tele_dest(..., drop_in=True) cannot place a floor exit mat in mid-air')
        _solid_fixture_texture(mat)
        if not all(float(v).is_integer() for v in (ndx, ndy, ndz)):
            raise ValueError(f'tele_dest with mat= requires integer coordinates, got ({ndx}, {ndy}, {ndz})')

    entries = [(dname, ndx, ndy, ndz, nang)]
    if symmetric(sym):
        sx, sy = sym_pt(ndx, ndy)
        if (sx, sy) != (ndx, ndy):
            sym_name = f'{dname}_sym'
            if sym_name in TELE_DESTS:
                raise ValueError(f'duplicate tele_dest name {sym_name!r}')
            entries.append((sym_name, sx, sy, ndz, sym_ang(nang)))
    for ename, ex, ey, ez, eang in entries:
        TELE_DESTS[ename] = dict(dx=ex, dy=ey, dz=ez, ang=eang, drop_in=drop_in)
        if mat is not None:
            inlay((int(ex) - 32, int(ey) - 32, int(ex) + 32, int(ey) + 32), int(ez), mat, sym=False)
    return dname


def teleporter(r, z, dx=None, dy=None, dz=None, ang=None, sym=True, height=None, race_flags=0,
               targetname=None, spawnflags=0, player_only=False, silent=False,
               dest=None, drop_in=False):
    """trigger_teleport over pad rect r (top at z) to (dx, dy) on floor dz, facing ang — or to a
    shared destination registered via `tele_dest(name, ...)` when `dest=name` is passed.
    Optional height overrides the default 72u trigger brush height; race_flags sets KTX
    race_flags (1=RACEFLAG_TOUCH_RACEFAIL, 2=RACEFLAG_TOUCH_RACEEND); targetname makes
    the teleporter inactive until triggered, then activates it for a 0.2s pulse (teleport_use,
    not a permanent unlock -- ideal for SP monster closets); player_only=True sets spawnflag 1,
    silent=True sets spawnflag 2; drop_in=True (Q1 only) marks an elevated mid-air arrival."""
    if height is not None:
        assert math.isfinite(height) and height >= 8, height
    tflags = _int_spawnflags(spawnflags)
    if player_only:
        tflags |= TELE_PLAYER_ONLY
    if silent:
        tflags |= TELE_SILENT
    tname = _check_ent_str(targetname, 'targetname', allow_whitespace=False) if targetname is not None else None
    base_meta = {}
    if height is not None:
        base_meta['height'] = height
    if race_flags:
        base_meta['race_flags'] = int(race_flags)
    if tname is not None:
        base_meta['targetname'] = tname
    if tflags:
        base_meta['spawnflags'] = tflags

    copies = [(r, False)]
    if symmetric(sym):
        copies.append((rot(r), True))
    for rect_copy, is_copy in copies:
        tdx, tdy, tdz, tang, use_dest, eff_drop_in = _resolve_tele_dest(
            dx, dy, dz, ang, dest=dest, drop_in=drop_in, is_copy=is_copy,
        )
        meta = dict(base_meta)
        if use_dest is not None:
            meta['dest'] = use_dest
        if eff_drop_in:
            meta['drop_in'] = True
        idx = len(teleports)
        teleports.append((rect_copy, z, tdx, tdy, tdz, tang))
        if meta:
            TELE_META[idx] = meta


def reset_zone(r, z, dx=None, dy=None, dz=None, ang=None, height=48, fail_run=False, sym=False,
               dest=None):
    """Floor-covering trigger_teleport for race hazard/fall pits returning to (dx, dy, dz, ang)
    (or a shared `tele_dest()` via `dest=name`). Pass fail_run=True to set KTX race_flags=1
    (RACEFLAG_TOUCH_RACEFAIL) so touching the pit resets the KTX /race timer; leave False to
    return players to a checkpoint without aborting."""
    bounds = _mechanic_rect(r)
    assert math.isfinite(height) and height >= 16, f'reset_zone height must be >= 16, got {height}'
    rflags = 1 if fail_run else 0
    copies = [(bounds, False)]
    if symmetric(sym):
        copies.append((rot(bounds), True))
    for rect_copy, is_copy in copies:
        tdx, tdy, tdz, tang, use_dest, eff_drop_in = _resolve_tele_dest(
            dx, dy, dz, ang, dest=dest, drop_in=False, is_copy=is_copy,
        )
        idx = len(teleports)
        teleports.append((rect_copy, z, tdx, tdy, tdz, tang))
        meta = dict(height=height, race_flags=rflags, kind='reset')
        if use_dest is not None:
            meta['dest'] = use_dest
        if eff_drop_in:
            meta['drop_in'] = True
        TELE_META[idx] = meta


def race_route(name, nodes, desc='', timeout=60, weapon_mode='no', falsestart='no'):
    """Declare a directed start -> [checkpoints...] -> finish race route (KTX /race + standalone).
    Controlled by RACE_ROUTE_FORMAT: 'bsp' (default, embeds race_route_start/race_route_marker
    entities in the .map), 'route' (writes <NAME>.route only, preserving start pitch), or 'both'.
    Each node is (x, y, floor_z) or (x, y, floor_z, yaw) or (x, y, floor_z, yaw, pitch).
    KTX limits: <= 20 routes/map, 2..20 nodes/route, timeout 1..999s,
    weapon_mode in ('no', 'allowed', '2s'), falsestart in ('no', 'yes')."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError('race_route name must be a non-empty string')
    if any(ch in name for ch in ('"', '\n', '\r')):
        raise ValueError('race_route name cannot contain double quotes or newlines (breaks Quake .map entities and KTX .route files)')
    if isinstance(desc, str) and any(ch in desc for ch in ('"', '\n', '\r')):
        raise ValueError('race_route desc cannot contain double quotes or newlines (breaks Quake .map entities and KTX .route files)')
    if len(RACE_ROUTES) >= 20:
        raise ValueError('KTX supports at most 20 race routes per map')
    if not isinstance(nodes, (list, tuple)) or len(nodes) < 2:
        raise ValueError('race_route needs at least 2 nodes (start and finish)')
    if len(nodes) > 20:
        raise ValueError(f'race_route has {len(nodes)} nodes; KTX limit is 20 (MAX_ROUTE_NODES)')
    if weapon_mode not in ('no', 'allowed', '2s'):
        raise ValueError(f"weapon_mode must be 'no', 'allowed', or '2s', got {weapon_mode!r}")
    if falsestart not in ('no', 'yes'):
        raise ValueError(f"falsestart must be 'no' or 'yes', got {falsestart!r}")
    timeout = float(timeout)
    if not math.isfinite(timeout) or not (1 <= timeout <= 999):
        raise ValueError(f'timeout must be in 1..999 seconds, got {timeout}')
    norm_nodes = []
    for pt in nodes:
        if len(pt) < 3 or len(pt) > 5:
            raise ValueError(f'race_route node must have 3..5 elements (x, y, z[, yaw[, pitch]]), got {pt!r}')
        x, y, z = float(pt[0]), float(pt[1]), float(pt[2])
        yaw = float(pt[3]) if len(pt) >= 4 else 0.0
        pitch = float(pt[4]) if len(pt) >= 5 else 0.0
        if not all(math.isfinite(v) for v in (x, y, z, yaw, pitch)):
            raise ValueError(f'race_route node coordinates/angles must be finite: {pt!r}')
        norm_nodes.append([
            int(x) if x.is_integer() else x,
            int(y) if y.is_integer() else y,
            int(z) if z.is_integer() else z,
            int(yaw) if yaw.is_integer() else yaw,
            int(pitch) if pitch.is_integer() else pitch,
        ])
    route = dict(
        name=name.strip(),
        desc=(desc.strip() if isinstance(desc, str) and desc.strip() else name.strip()),
        timeout=int(timeout) if timeout.is_integer() else timeout,
        weapon_mode=weapon_mode,
        falsestart=falsestart,
        nodes=norm_nodes,
    )
    RACE_ROUTES.append(route)
    return route


TELE_FIXTURES = []
MOVERS = []
PATH_CORNERS = []
FIXTURE_EXCLUSIONS = []


def fixture_blocked(rect, z0, z1):
    """Whether a lamp volume meets a reserved teleporter or mover fixture volume."""
    return any(rect[0] < bounds[2] and rect[2] > bounds[0] and
               rect[1] < bounds[3] and rect[3] > bounds[1] and z0 < upper and z1 > lower
               for bounds, lower, upper in FIXTURE_EXCLUSIONS)


def _mechanic_rect(rect, grid=16):
    assert len(rect) == 4 and all(math.isfinite(value) and value % grid == 0 for value in rect), rect
    x0, y0, x1, y1 = map(int, rect)
    assert XMIN < x0 < x1 < XMAX and YMIN < y0 < y1 < YMAX, rect
    return (x0, y0, x1, y1)


def _solid_fixture_texture(tex):
    assert isinstance(tex, str) and tex and not tex.startswith('*') and not tex.rsplit('/', 1)[-1].lower().startswith('sky'), tex


_TELE_OUT_ANG = {'-x': 0, '+x': 180, '-y': 90, '+y': 270}
_TELE_END_KEYS = frozenset({
    'cx', 'cy', 'z', 'side', 'th', 'recess', 'height', 'warp', 'frame', 'mat', 'ang', 'exit_offset',
})


def _snap_tele_center(cx, cy, side):
    axis = 0 if side.endswith('x') else 1
    center = [int(cx), int(cy)]
    center[1 - axis] = 32 + 64 * math.floor((center[1 - axis] - 32) / 64 + 0.5)
    return tuple(center)


def _tele_exit_point(center, z, side, recess, exit_offset=None, ang=None):
    """Return (dx, dy, dz, facing) in front of a slipgate portal, clear of its trigger/pad."""
    normal_axis = 0 if side.endswith('x') else 1
    sign = -1 if side.startswith('-') else 1
    wall = center[normal_axis]
    along = center[1 - normal_axis]
    # Keep surface = wall +/- 16 (4.7.0 convention) so explicit exit_offset values remain
    # backward-compatible in Q2: recess min_ofs=48 lands at wall - sign*32 (cleanly abutting the
    # centered 64x64 recess pad), and gate min_ofs=80 lands at wall - sign*96 (cleanly abutting
    # the centered 64x64 flush pad in front of the wall).
    surface = wall + sign * (16 if recess else -16)
    min_ofs = (48 if recess else 80) if _is_q2_mode() else 32
    if exit_offset is None:
        offset = min_ofs
    else:
        if isinstance(exit_offset, bool) or not isinstance(exit_offset, (int, float)) or not math.isfinite(exit_offset):
            raise ValueError(f'exit_offset must be a finite multiple of 16, got {exit_offset!r}')
        offset = int(exit_offset)
        if offset != exit_offset or offset % 16 != 0 or offset < min_ofs:
            raise ValueError(f'exit_offset must be a multiple of 16 >= {min_ofs}, got {exit_offset!r}')
    exit_n = surface - sign * offset
    dx, dy = (exit_n, along) if normal_axis == 0 else (along, exit_n)
    facing = _TELE_OUT_ANG[side] if ang is None else ang
    assert math.isfinite(facing), 'finite destination angle required'
    return (dx, dy, z, facing)


def _tele_fixture(cx, cy, z, dx, dy, dz, ang, side, th, recess, height, warp, frame, mat, sym,
                  exit_mat=True, dest=None, drop_in=False):
    assert side in SIDE_ROT and height >= 80 and height % 16 == 0, (side, height)
    assert all(math.isfinite(value) and value % 16 == 0 for value in (cx, cy, z)), 'use 16-grid fixture coordinates'
    q2 = _is_q2_mode()
    if q2:
        if warp is not None:
            assert isinstance(warp, str) and warp and not warp.rsplit('/', 1)[-1].lower().startswith('sky'), warp
    else:
        assert isinstance(warp, str) and warp.startswith('*'), warp
    for tex in (frame, mat):
        _solid_fixture_texture(tex)
    center = list(_snap_tele_center(cx, cy, side))
    copies = [(center, side, th, False)]
    if symmetric(sym):
        copies.append((sym_pt(*center), SIDE_ROT[side], TEAM_PAIR.get(th, th), True))
    placed = []
    for point, wall_side, th_copy, is_copy in copies:
        tdx, tdy, tdz, tang, use_dest, eff_drop_in = _resolve_tele_dest(
            dx, dy, dz, ang, dest=dest, drop_in=drop_in, is_copy=is_copy, grid_16=True,
        )
        normal_axis = 0 if wall_side.endswith('x') else 1
        sign = -1 if wall_side.startswith('-') else 1
        along, wall = point[1 - normal_axis], point[normal_axis]

        def rect_at(low, high, left=-32, right=32):
            return (low, along + left, high, along + right) if normal_axis == 0 else (along + left, low, along + right, high)

        if recess:
            recess_rect = _mechanic_rect(rect_at(min(wall, wall + sign * 64), max(wall, wall + sign * 64)))
            carve(recess_rect, z, z + height, th_copy, door=True, nocap=True, noarch=True, sym=False)
        if q2:
            # In Q2, misc_teleporter spawns a 64x64x8 octagonal dmspot pad + golden particles:
            # center both pad and 64x64 floor mat cleanly inside the recess (recess=True) or flush
            # in front of the wall (recess=False), with no Q1 vertical swirl curtain slicing the pad.
            surface = wall
            pad_far = wall + sign * 64 if recess else wall - sign * 64
            pad_rect = _mechanic_rect(rect_at(min(wall, pad_far), max(wall, pad_far)))
            trigger = pad_rect
            threshold = pad_rect
        else:
            surface = wall + sign * (16 if recess else -16)
            trigger_back = surface + sign * 32 if recess else wall
            trigger = _mechanic_rect(rect_at(min(surface, trigger_back), max(surface, trigger_back)))
            threshold = rect_at(min(surface, surface - sign * 64), max(surface, surface - sign * 64))
        index = len(teleports)
        if use_dest is not None:
            teleporter(trigger, z, dest=use_dest, sym=False)
        else:
            teleporter(trigger, z, tdx, tdy, tdz, tang, sym=False, drop_in=eff_drop_in)
        inlay(threshold, z, mat, sym=False)
        if exit_mat and use_dest is None and not eff_drop_in:
            inlay((tdx - 32, tdy - 32, tdx + 32, tdy + 32), tdz, mat, sym=False)
        beacon = wall - sign * 24
        light_point = (beacon, along) if normal_axis == 0 else (along, beacon)
        lights.append((*light_point, z + height - 24, round(260 * LIGHT_SCALE)))
        if q2 and recess:
            recess_mid = wall + sign * 32
            recess_lp = (recess_mid, along) if normal_axis == 0 else (along, recess_mid)
            lights.append((*recess_lp, z + height - 24, round(200 * LIGHT_SCALE)))
        exclusion = rect_at(min(wall - 48, wall + sign * 64), max(wall + 48, wall + sign * 64), -80, 80)
        FIXTURE_EXCLUSIONS.append((exclusion, z, z + height + 64))
        fx_entry = dict(index=index, shape='wall', center=list(point), z=z, side=wall_side,
                        height=height, surface=surface, warp=warp, frame=frame, recess=recess)
        TELE_FIXTURES.append(fx_entry)
        placed.append(tuple(point))
    return placed


def tele_gate(cx, cy, z, dx=None, dy=None, dz=None, ang=None, side='-y', th='room', height=128,
              warp=_DEFAULT, frame=_DEFAULT, mat=_DEFAULT, sym=True, dest=None, drop_in=False):
    """64u slipgate against a wall: non-solid arch, mats, beacon, plus an aligned swirl curtain
    and trigger in Q1 or a flush centered 64x64 `misc_teleporter` `dmspot` pad backed by a 2u
    non-solid back-wall `warp` panel starting at `z + 8` (clear of the 8u pad; pass `warp=None`
    in Q2 to omit) in Q2. `warp`/`frame`/`mat` default to `TELE_WARP_TEX`/`EDGE_TEX`/`TELE_MAT_TEX`.
    side points INTO the wall; the across-wall centre snaps to 32 mod 64. Returns actual centres.
    Pass `dest=name` to target a shared `tele_dest()` or `drop_in=True` (Q1) for an elevated exit.
    Place before lamps. Source/destination floors and room clearance must already exist."""
    if warp is _DEFAULT:
        warp = TELE_WARP_TEX
    if frame is _DEFAULT:
        frame = EDGE_TEX
    if mat is _DEFAULT:
        mat = TELE_MAT_TEX
    return _tele_fixture(cx, cy, z, dx, dy, dz, ang, side, th, False, height, warp, frame, mat, sym,
                         dest=dest, drop_in=drop_in)


def tele_recess(cx, cy, z, dx=None, dy=None, dz=None, ang=None, side='-y', th='room', height=128,
                warp=_DEFAULT, frame=_DEFAULT, mat=_DEFAULT, sym=True, dest=None, drop_in=False):
    """As tele_gate(), carving a sealed 64-deep recess into the named wall (plus an interior
    recess light centered over the pad in Q2). No automatic exit carving."""
    if warp is _DEFAULT:
        warp = TELE_WARP_TEX
    if frame is _DEFAULT:
        frame = EDGE_TEX
    if mat is _DEFAULT:
        mat = TELE_MAT_TEX
    return _tele_fixture(cx, cy, z, dx, dy, dz, ang, side, th, True, height, warp, frame, mat, sym,
                         dest=dest, drop_in=drop_in)


def tele_pit(rect, z, dx=None, dy=None, dz=None, ang=None, th='room', depth=0, height=None,
             warp=_DEFAULT, frame=_DEFAULT, mat=_DEFAULT, sym=True,
             dest=None, drop_in=False, exit_mat=True, inset=0):
    """Floor or recessed pit teleporter pad: horizontal turbulent warp pad (or centered 64x64
    floor mat under Q2's fixed 64x64 `misc_teleporter` `dmspot` pad), matched trigger,
    optional 16u non-solid rim collar (`frame=None` omits the collar for tight shafts or lava
    trenches), beacon light, and optional 64x64 exit mat.

    - `rect`: 16-grid footprint `(x0, y0, x1, y1)` at least 64x64 (`64x64` stays valid for
      `depth=0` flush pads and Q2's fixed 64x64 `misc_teleporter` pad; for Q1 walk-and-fall
      recessed drop-in wells (`depth > 0`), `>= 96x96` — or `>= 80x80` — is recommended since a
      `64x64` pit leaves only a `32x32` center drop window for a `32x32` player hull. Note that
      a `96x96` pit with its default `16u` non-solid rim collar occupies a `128x128` dry
      footprint).
    - `depth`: `0` for a flush pad on floor `z`, or a positive multiple of 16 (`16`, `32`, ...)
      to carve a sealed recessed well `[z - depth, z]` using theme `th` (propagating `TEAM_PAIR`).
    - `height`: Q1 `trigger_teleport` brush height above `pit_floor = z - depth` (min `16` when
      `depth == 0`, min `8` when `depth > 0`). Defaults keep recessed trigger tops clearly below
      `z` (`depth=0 -> 32`, `depth=16 -> 8`, `depth=32 -> 16`, `depth >= 48 -> min(32, depth - 16)`)
      so walking flat on the rim/collar never fires prematurely (`depth=32, height=16` gives a
      `16u` drop margin).
    - `inset`: optional non-negative integer horizontal inset (Q1 `trigger_teleport` shrunk inward
      on all 4 sides inside `rect`, keeping trigger >= `32x32`; useful on `>= 80x80` pits, e.g.
      `inset=8` or `inset=16`).
    - Pass `dest=name` to target a shared `tele_dest()`, and/or `drop_in=True` (Q1 only) for an
      elevated mid-air arrival. Returns a list of placed pit rects."""
    bounds = _mechanic_rect(rect)
    if warp is _DEFAULT:
        warp = TELE_WARP_TEX
    if frame is _DEFAULT:
        frame = EDGE_TEX
    if mat is _DEFAULT:
        mat = TELE_MAT_TEX
    if (bounds[2] - bounds[0]) < 64 or (bounds[3] - bounds[1]) < 64:
        raise ValueError(f'tele_pit rect must be at least 64x64, got {bounds!r}')
    if isinstance(z, bool) or not isinstance(z, (int, float)) or not math.isfinite(z) or z % 16 != 0:
        raise ValueError(f'tele_pit z must be a finite multiple of 16, got {z!r}')
    z = int(z)
    if isinstance(depth, bool) or not isinstance(depth, (int, float)) or not math.isfinite(depth) or depth < 0 or depth % 16 != 0:
        raise ValueError(f'tele_pit depth must be a non-negative multiple of 16, got {depth!r}')
    depth = int(depth)
    pit_floor = z - depth
    if pit_floor <= BOT:
        raise ValueError(f'tele_pit floor {pit_floor} must sit above BOT={BOT}')
    min_h = 8 if depth > 0 else 16
    if height is not None:
        if isinstance(height, bool) or not isinstance(height, (int, float)) or not math.isfinite(height) or height < min_h:
            raise ValueError(f'tele_pit height must be finite >= {min_h}, got {height!r}')
        trig_h = int(height) if float(height).is_integer() else float(height)
    elif depth == 0:
        trig_h = 32
    elif depth == 16:
        trig_h = 8
    elif depth == 32:
        trig_h = 16
    else:
        trig_h = min(32, depth - 16)
    if isinstance(inset, bool) or not isinstance(inset, (int, float)) or not math.isfinite(inset) or inset < 0 or not float(inset).is_integer():
        raise ValueError(f'tele_pit inset must be a non-negative integer, got {inset!r}')
    inset = int(inset)
    if inset > 0:
        pw, ph = bounds[2] - bounds[0], bounds[3] - bounds[1]
        if pw - 2 * inset < 32 or ph - 2 * inset < 32:
            raise ValueError(
                f'tele_pit inset={inset} shrinks trigger below 32x32 '
                f'({pw - 2 * inset}x{ph - 2 * inset} from {pw}x{ph})'
            )
    if _is_q2_mode():
        assert isinstance(warp, str) and warp and not warp.rsplit('/', 1)[-1].lower().startswith('sky'), warp
    else:
        assert isinstance(warp, str) and warp.startswith('*'), warp
    if frame is not None:
        _solid_fixture_texture(frame)
    if mat is not None:
        _solid_fixture_texture(mat)

    copies = [(bounds, th, False)]
    if symmetric(sym):
        r_sym = rot(bounds)
        if r_sym == bounds:
            # Pit straddles symmetry center/axis: emit once if destination is also self-symmetric/shared.
            if dest is not None:
                dname = _check_ent_str(dest, 'dest', allow_whitespace=False)
                if f'{dname}_sym' in TELE_DESTS:
                    raise ValueError(
                        f'center-straddling tele_pit {bounds!r} cannot target symmetric destination pair '
                        f'{dname!r}/{dname}_sym; pass sym=False or use a single shared tele_dest(..., sym=False)'
                    )
            else:
                if any(v is None for v in (dx, dy, dz, ang)):
                    raise ValueError('teleporter requires either (dx, dy, dz, ang) or dest=')
                if sym_pt(dx, dy) != (dx, dy):
                    raise ValueError(
                        f'center-straddling tele_pit {bounds!r} with off-axis destination ({dx}, {dy}) '
                        f'cannot be symmetric; pass sym=False'
                    )
        else:
            copies.append((r_sym, TEAM_PAIR.get(th, th), True))

    placed = []
    for r_copy, th_copy, is_copy in copies:
        tdx, tdy, tdz, tang, use_dest, eff_drop_in = _resolve_tele_dest(
            dx, dy, dz, ang, dest=dest, drop_in=drop_in, is_copy=is_copy, grid_16=True,
        )
        cx = (r_copy[0] + r_copy[2]) // 2
        cy = (r_copy[1] + r_copy[3]) // 2
        if depth > 0:
            carve(r_copy, pit_floor, z, th_copy, door=True, nocap=True, noarch=True, sym=False)
        if _is_q2_mode() and mat is not None:
            inlay((cx - 32, cy - 32, cx + 32, cy + 32), pit_floor, mat, sym=False)
        index = len(teleports)
        trig_rect = (
            (r_copy[0] + inset, r_copy[1] + inset, r_copy[2] - inset, r_copy[3] - inset)
            if inset else r_copy
        )
        if use_dest is not None:
            teleporter(trig_rect, pit_floor, dest=use_dest, sym=False, height=trig_h)
        else:
            teleporter(trig_rect, pit_floor, tdx, tdy, tdz, tang, sym=False, height=trig_h, drop_in=eff_drop_in)
        if exit_mat and mat is not None and use_dest is None and not eff_drop_in:
            inlay((tdx - 32, tdy - 32, tdx + 32, tdy + 32), tdz, mat, sym=False)
        lights.append((cx, cy, z + 24, round(220 * LIGHT_SCALE)))
        pad = 16 if frame is not None else 0
        FIXTURE_EXCLUSIONS.append(
            ((r_copy[0] - pad, r_copy[1] - pad, r_copy[2] + pad, r_copy[3] + pad), pit_floor, z + 64)
        )
        TELE_FIXTURES.append(dict(
            index=index, shape='pit', rect=list(r_copy), center=[cx, cy],
            z=z, pit_floor=pit_floor, depth=depth, height=trig_h, inset=inset,
            warp=warp, frame=frame,
        ))
        placed.append(r_copy)
    return placed


def tele_pad(cx, cy, z, dx=None, dy=None, dz=None, ang=None, *,
             plinth=0, mat=_DEFAULT, frame=_DEFAULT,
             warp=_DEFAULT, sym=True, dest=None, exit_mat=True):
    """Q2-native freestanding teleporter pad / plinth helper.

    Centers a 64x64 `misc_teleporter` `dmspot` pad cleanly on a 64x64 floor mat (or stepped
    `plinth` of height `0` or `8`u — Q2's solid 8u `dmspot` pad sits on top, so `plinth=8` yields
    a 16u walkable step within Q2's 18u step limit, whereas `plinth=16` would create an unwalkable
    24u climb) with optional 16u non-solid rim collar (`frame=None` to omit), beacon light, and
    centered 64x64 exit mat under `misc_teleporter_dest`. Under Q1, emits a matching flush/plinth
    horizontal pad using `warp` (unused in Q2, where `misc_teleporter` renders its own `dmspot`
    model and particles). `mat`/`frame`/`warp` default to `TELE_MAT_TEX`/`EDGE_TEX`/`TELE_WARP_TEX`.
    Returns a list of placed `(cx, cy)` centers."""
    if mat is _DEFAULT:
        mat = TELE_MAT_TEX
    if frame is _DEFAULT:
        frame = EDGE_TEX
    if warp is _DEFAULT:
        warp = TELE_WARP_TEX
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v % 16 != 0 for v in (cx, cy, z)):
        raise ValueError(f'tele_pad (cx, cy, z) must be finite multiples of 16, got {(cx, cy, z)!r}')
    cx, cy, z = int(cx), int(cy), int(z)
    if isinstance(plinth, bool) or not isinstance(plinth, (int, float)) or not math.isfinite(plinth) or plinth not in (0, 8):
        raise ValueError(
            f'tele_pad plinth must be 0 or 8 (Q2 misc_teleporter adds an 8u solid dmspot pad on top, '
            f'so plinth=8 gives a 16u walkable step <= 18u whereas plinth=16 creates an unwalkable 24u ledge), '
            f'got {plinth!r}'
        )
    plinth = int(plinth)
    if not _is_q2_mode():
        assert isinstance(warp, str) and warp.startswith('*'), warp
    if mat is not None:
        _solid_fixture_texture(mat)
    if frame is not None:
        _solid_fixture_texture(frame)
    pad_rect = _mechanic_rect((cx - 32, cy - 32, cx + 32, cy + 32))
    pad_z = z + plinth
    copies = [(pad_rect, False)]
    if symmetric(sym):
        r_sym = rot(pad_rect)
        if r_sym != pad_rect:
            copies.append((r_sym, True))
    placed = []
    for r_copy, is_copy in copies:
        tdx, tdy, tdz, tang, use_dest, eff_drop_in = _resolve_tele_dest(
            dx, dy, dz, ang, dest=dest, drop_in=False, is_copy=is_copy, grid_16=True,
        )
        if plinth > 0:
            fill(r_copy, z, pad_z, None, sym=False)
        if mat is not None:
            inlay(r_copy, pad_z, mat, sym=False)
        index = len(teleports)
        if use_dest is not None:
            teleporter(r_copy, pad_z, dest=use_dest, sym=False, height=32)
        else:
            teleporter(r_copy, pad_z, tdx, tdy, tdz, tang, sym=False, height=32, drop_in=eff_drop_in)
        if exit_mat and mat is not None and use_dest is None and not eff_drop_in:
            inlay((tdx - 32, tdy - 32, tdx + 32, tdy + 32), tdz, mat, sym=False)
        pcx = (r_copy[0] + r_copy[2]) // 2
        pcy = (r_copy[1] + r_copy[3]) // 2
        lights.append((pcx, pcy, pad_z + 32, round(220 * LIGHT_SCALE)))
        collar = 16 if (frame is not None and plinth == 0) else 0
        FIXTURE_EXCLUSIONS.append(
            ((r_copy[0] - collar, r_copy[1] - collar, r_copy[2] + collar, r_copy[3] + collar), z, pad_z + 64)
        )
        TELE_FIXTURES.append(dict(
            index=index, shape='pad', rect=list(r_copy), center=[pcx, pcy],
            z=z, pad_z=pad_z, plinth=plinth, frame=frame, mat=mat, warp=warp,
        ))
        placed.append((pcx, pcy))
    return placed


def _parse_tele_end(end, defaults):
    if isinstance(end, dict):
        unknown = set(end) - _TELE_END_KEYS
        if unknown:
            raise ValueError(f'unknown tele_pair endpoint key(s): {sorted(unknown)}')
        for req in ('cx', 'cy', 'z', 'side'):
            if req not in end:
                raise ValueError(f'tele_pair endpoint dict missing required key {req!r}')
        spec = dict(defaults)
        spec.update(end)
    elif isinstance(end, (tuple, list)) and len(end) in (4, 5):
        spec = dict(defaults)
        spec['cx'], spec['cy'], spec['z'], spec['side'] = end[:4]
        if len(end) == 5:
            spec['th'] = end[4]
    else:
        raise ValueError(
            'tele_pair endpoint must be (cx, cy, z, side), (cx, cy, z, side, th), or a dict; '
            f'got {end!r}'
        )
    assert spec['side'] in SIDE_ROT and spec['height'] >= 80 and spec['height'] % 16 == 0, (spec['side'], spec['height'])
    assert all(math.isfinite(v) and v % 16 == 0 for v in (spec['cx'], spec['cy'], spec['z'])), 'use 16-grid fixture coordinates'
    spec['center'] = _snap_tele_center(spec['cx'], spec['cy'], spec['side'])
    spec['z'] = int(spec['z'])
    spec['recess'] = bool(spec['recess'])
    return spec


def _sym_tele_end(spec):
    out = dict(spec)
    sx, sy = sym_pt(*spec['center'])
    out['cx'], out['cy'] = sx, sy
    out['center'] = (sx, sy)
    out['side'] = SIDE_ROT[spec['side']]
    out['th'] = TEAM_PAIR.get(spec['th'], spec['th'])
    if spec.get('ang') is not None:
        out['ang'] = sym_ang(spec['ang'])
    return out


def tele_pair(a, b=None, recess=True, th='room', height=128,
              warp=_DEFAULT, frame=_DEFAULT, mat=_DEFAULT, sym=True):
    """Two-way slipgate linking portal `a` <-> portal `b` (recessed by default, or flush with recess=False).
    Each endpoint is `(cx, cy, z, side)`, `(cx, cy, z, side, th)`, or a dict with required
    `cx, cy, z, side` and optional per-end overrides (`th`, `recess`, `height`, `warp`, `frame`,
    `mat`, `ang`, `exit_offset`). `warp`/`frame`/`mat` default to `TELE_WARP_TEX`/`EDGE_TEX`/`TELE_MAT_TEX`.
    Pass `b=None` under `SYM='rotate'|'mirror'` to pair `a` with
    its own symmetric twin across the map. Snaps both across-wall centres to 32 mod 64 before
    placing each arrival cleanly in front of the partner portal (clear of its trigger/Q2 pad,
    facing outward; optional per-end `ang` overrides the outward arrival angle at that portal)
    and omits separate exit mats (the partner portal's threshold mat marks the arrival at the
    default offsets, and Q2 also places a visible `misc_teleporter_dest` pad). Returns a list of `(center_a, center_b)` pairs."""
    if warp is _DEFAULT:
        warp = TELE_WARP_TEX
    if frame is _DEFAULT:
        frame = EDGE_TEX
    if mat is _DEFAULT:
        mat = TELE_MAT_TEX
    defaults = dict(
        th=th, recess=recess, height=height, warp=warp, frame=frame, mat=mat,
        ang=None, exit_offset=None,
    )
    key_of = lambda s: (s['center'], s['z'], s['side'])
    if b is None:
        if not symmetric(sym):
            raise ValueError("tele_pair(a, None) requires SYM != 'none' and sym=True")
        spec_a = _parse_tele_end(a, defaults)
        pairs = [(spec_a, _sym_tele_end(spec_a))]
    else:
        spec_a = _parse_tele_end(a, defaults)
        spec_b = _parse_tele_end(b, defaults)
        if key_of(spec_a) == key_of(spec_b):
            raise ValueError('tele_pair() endpoints cannot be the same portal')
        pairs = [(spec_a, spec_b)]
        if symmetric(sym):
            sym_a, sym_b = _sym_tele_end(spec_a), _sym_tele_end(spec_b)
            # SYM is a fixed-point-free involution on 32 mod 64 portals, so sym_a == spec_b <=> sym_b == spec_a:
            # emit self-symmetric pairs once rather than duplicating overlapping portals.
            if key_of(sym_a) != key_of(spec_b):
                pairs.append((sym_a, sym_b))
    placed = []
    for pa, pb in pairs:
        exit_b = _tele_exit_point(pb['center'], pb['z'], pb['side'], pb['recess'], pb.get('exit_offset'), pb.get('ang'))
        exit_a = _tele_exit_point(pa['center'], pa['z'], pa['side'], pa['recess'], pa.get('exit_offset'), pa.get('ang'))
        pair_exit_mat = _is_q2_mode()
        _tele_fixture(
            pa['center'][0], pa['center'][1], pa['z'], *exit_b,
            pa['side'], pa['th'], pa['recess'], pa['height'], pa['warp'], pa['frame'], pa['mat'],
            sym=False, exit_mat=pair_exit_mat,
        )
        _tele_fixture(
            pb['center'][0], pb['center'][1], pb['z'], *exit_a,
            pb['side'], pb['th'], pb['recess'], pb['height'], pb['warp'], pb['frame'], pb['mat'],
            sym=False, exit_mat=pair_exit_mat,
        )
        idx_a = TELE_FIXTURES[-2]['index']
        idx_b = TELE_FIXTURES[-1]['index']
        TELE_FIXTURES[-2]['pair'] = idx_b
        TELE_FIXTURES[-1]['pair'] = idx_a
        placed.append((pa['center'], pb['center']))
    return placed


def _mover_direction(angle):
    assert angle in (-2, -1, 0, 90, 180, 270), 'movers use cardinal angles, -1 up, or -2 down'
    if angle < 0:
        return (0, 0, 1 if angle == -1 else -1)
    return (round(math.cos(math.radians(angle))), round(math.sin(math.radians(angle))), 0)


def _normalize_fit_px(tex_px):
    """Validate and normalize WAD texture dimensions to a positive (w, h) float pair."""
    if isinstance(tex_px, (tuple, list)):
        if not (len(tex_px) == 2 and all(
            not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v) and v > 0
            for v in tex_px
        )):
            raise ValueError(f'tex_px must be a positive number or (w, h) pair, got {tex_px!r}')
        return (float(tex_px[0]), float(tex_px[1]))
    if isinstance(tex_px, bool) or not isinstance(tex_px, (int, float)) or not math.isfinite(tex_px) or tex_px <= 0:
        raise ValueError(f'tex_px must be a positive number or (w, h) pair, got {tex_px!r}')
    return (float(tex_px), float(tex_px))


def _mover_tex_options(side_tex=None, fit=False, center=None, tex_px=64,
                       world_u=None, default_world_u=False):
    """Validate and pack optional mover face-texturing / UV parameters.
    Keep precedence (explicit fit/world_u/center, and default_world_u auto-disabled by fit/center)
    in sync with the MOVERS emission loop in _out.py:write_map() (which also resolves late
    MOVER_TEX_CENTER entries)."""
    if side_tex is not None:
        _solid_fixture_texture(side_tex)
    fit_flag = bool(fit)
    fit_px = _normalize_fit_px(tex_px) if fit_flag else None
    if center is None:
        center_val = None
    elif isinstance(center, bool):
        center_val = _normalize_fit_px(tex_px) if center else False
    else:
        center_val = _normalize_fit_px(center)
    if world_u is None:
        world_flag = bool(default_world_u) and not fit_flag and not bool(center_val)
    else:
        world_flag = bool(world_u)
    if fit_flag and center_val:
        raise ValueError('mover cannot combine fit=True and center=...')
    if world_flag and fit_flag:
        raise ValueError('mover cannot combine world_u=True and fit=True')
    if world_flag and center_val:
        raise ValueError('mover cannot combine world_u=True and center=...')
    opts = {}
    if side_tex is not None:
        opts['side_tex'] = side_tex
    if fit_flag:
        opts['fit'] = True
        opts['tex_px'] = fit_px
    if center_val is not None:
        opts['center'] = center_val
    if world_flag or default_world_u:
        opts['world_u'] = world_flag
    return opts


def plat(rect, z_low, z_high, thickness=16, speed=None, sounds=2, tex=None, sym=True,
         targetname=None, low_trigger=False, spawnflags=0, side_tex=None, fit=False,
         center=None, tex_px=64, accel=None, decel=None, lip=None, dmg=None):
    """Automatic func_plat, drawn raised, starting lowered when untargeted; explicit height gives
    exact floor travel. Carve its pit to z_low-thickness and shaft to at least z_high+64 first.
    Stock QW/Q2 dwell is 3s; default speed is 150 in Q1 and 200 in Q2 (with Q2 default key
    accel=50, decel=50 = 500 u/s^2, lip=8 per id g_func.c: SP_func_plat multiplies
    speed/accel/decel by 0.1 into 10 Hz per-frame units; Q2 refuses effective accel == decel == speed
    because Move_Begin runs unscaled at 0.1 * speed u/s). With `targetname`, the plat starts raised and disabled until
    triggered, then lowers; low_trigger=True sets PLAT_LOW_TRIGGER (1).
    Only the top deck (+Z) gets `tex` (defaults to `PLAT_TEX`); the 4 vertical skirts and underside default to `EDGE_TEX`
    (override with `side_tex=`, or pass `side_tex=tex` to wrap all 6 faces). `center=True` (using
    WAD `(width, height)` `tex_px`), `center=128`/`(w, h)`, or `MOVER_TEX_CENTER[tex]` centers a
    single-slab deck texture at 1:1 scale on the top face; `fit=True` stretches a single tile of
    `tex` independently along U and V via Valve 220 (anisotropic scaling — unlike
    `prism(..., fit_u=True)` which rounds to whole tiles, or `panel()` which scales uniformly)."""
    rect = _mechanic_rect(rect)
    if tex is None:
        tex = PLAT_TEX
    _solid_fixture_texture(tex)
    tex_opts = _mover_tex_options(side_tex=side_tex, fit=fit, center=center, tex_px=tex_px)
    q2 = _is_q2_mode()
    if speed is None:
        speed = 200 if q2 else 150
    assert all(math.isfinite(value) for value in (z_low, z_high, thickness, speed)), 'finite platform dimensions/speed required'
    assert z_low < z_high and thickness >= 8 and speed > 0 and sounds in (1, 2), 'invalid platform settings'
    assert min(rect[2] - rect[0], rect[3] - rect[1]) >= 64, 'platform must be at least 64 wide'
    if accel is not None:
        accel = _num_val(accel)
        assert accel > 0, 'plat accel must be > 0'
    if decel is not None:
        decel = _num_val(decel)
        assert decel > 0, 'plat decel must be > 0'
    if q2:
        eff_acc = 50.0 if accel is None else float(accel)
        eff_dec = 50.0 if decel is None else float(decel)
        if abs(eff_acc - float(speed)) < 1e-6 and abs(eff_dec - float(speed)) < 1e-6:
            raise ValueError(
                f'Q2 func_plat accel == decel == speed ({speed:g}) hits Move_Begin '
                f'unscaled at {float(speed) * 0.1:g} u/s (10x slower than speed; '
                f'g_func.c:99,115,485-498) — set accel/decel != speed'
            )
    if lip is not None:
        lip = _num_val(lip)
    if dmg is not None:
        dmg = _num_val(dmg)
        assert dmg >= 0, 'plat dmg must be >= 0'
    pflags = _int_spawnflags(spawnflags) | (PLAT_LOW_TRIGGER if low_trigger else 0)
    extra = _wiring_keys(targetname=targetname)
    for bounds in _both(rect, sym):
        pkeys = dict(height=z_high - z_low, speed=speed, sounds=sounds, **extra)
        if accel is not None:
            pkeys['accel'] = accel
        if decel is not None:
            pkeys['decel'] = decel
        if lip is not None:
            pkeys['lip'] = lip
        if dmg is not None:
            pkeys['dmg'] = dmg
        if pflags:
            pkeys['spawnflags'] = pflags
        mover_entry = dict(classname='func_plat', rect=bounds, z0=z_high - thickness, z1=z_high,
                           delta=(0, 0, z_low - z_high), tex=tex, keys=pkeys, **tex_opts)
        MOVERS.append(mover_entry)
        FIXTURE_EXCLUSIONS.append((bounds, z_low - thickness, z_high + 64))


def _validate_button_spec(rect, z0, z1, angle, health=0, speed=40, wait=None, lip=4, sounds=2,
                          tex=None, accel=None, decel=None):
    bounds = _mechanic_rect(rect, grid=1)
    if tex is None:
        tex = BUTTON_TEX
    _solid_fixture_texture(tex)
    direction = _mover_direction(angle)
    assert angle >= 0, 'buttons must face horizontally'
    if wait is None:
        wait = 3 if _is_q2_mode() else 1
    assert all(math.isfinite(val) for val in (z0, z1, health, speed, wait, lip)), 'finite button settings required'
    assert z1 > z0 and health >= 0 and speed > 0, 'invalid button settings'
    max_sounds = 6 if _is_q2_mode() else 4
    assert (wait > 0 or wait == -1) and lip > 0 and sounds in range(max_sounds), 'invalid button settings'
    if accel is not None:
        accel = _num_val(accel)
        assert accel > 0, 'button accel must be > 0'
        if _is_q2_mode():
            raise ValueError(
                'Q2 func_button does not scale accel/decel by 0.1 (g_func.c:731-736): '
                'any accel != speed flips Move_Calc into unscaled 10x per-frame Think_AccelMove; omit accel'
            )
    if decel is not None:
        decel = _num_val(decel)
        assert decel > 0, 'button decel must be > 0'
        if _is_q2_mode():
            raise ValueError(
                'Q2 func_button does not scale accel/decel by 0.1 (g_func.c:731-736): '
                'any decel != speed flips Move_Calc into unscaled 10x per-frame Think_AccelMove; omit decel'
            )
    size = (bounds[2] - bounds[0], bounds[3] - bounds[1], z1 - z0)
    travel = sum(abs(component) * extent for component, extent in zip(direction, size)) - lip
    assert travel > 0, 'button lip must be smaller than its travel dimension'
    return bounds, travel, wait


def button(rect, z0, z1, angle, target, health=0, speed=40, wait=None, lip=4, sounds=2,
           delay=None, message=None, targetname=None, killtarget=None, tex=None, sym=False,
           side_tex=None, fit=False, center=None, tex_px=64, accel=None, decel=None):
    """Standalone func_button firing `target` (a door, secret_door, plat, train, trigger_relay, etc.).
    Set health > 0 for a shootable switch; angle is the horizontal push direction (0/90/180/270).
    Default wait is 1s in Q1 and 3s in Q2 (id g_func.c); accel/decel are refused under Q2
    because SP_func_button does not scale them by 0.1 (any mismatch with speed triggers 10x
    per-frame Think_AccelMove).
    Mount flush against solid non-sky geometry across the button's full back footprint (check.py
    flags floating or overhanging buttons). Only the front activation face (opposite `angle`) gets
    `tex` (defaults to `BUTTON_TEX`); the 4 housing sides and back default to `EDGE_TEX` (override with `side_tex=`). Optional
    `center=` (or `MOVER_TEX_CENTER`) and `fit=True` (with WAD `(width, height)` `tex_px`) apply to
    the front activation face."""
    target = _check_ent_str(target, 'target', allow_whitespace=False)
    if tex is None:
        tex = BUTTON_TEX
    bounds, travel, eff_wait = _validate_button_spec(
        rect, z0, z1, angle, health=health, speed=speed,
        wait=wait, lip=lip, sounds=sounds, tex=tex, accel=accel, decel=decel,
    )
    tex_opts = _mover_tex_options(side_tex=side_tex, fit=fit, center=center, tex_px=tex_px)
    extra = _wiring_keys(target=target, targetname=targetname, killtarget=killtarget,
                         delay=delay, message=message)
    copies = [(bounds, angle)]
    if symmetric(sym):
        copies.append((rot(bounds), sym_ang(angle)))
    for b_rect, facing in copies:
        direction = _mover_direction(facing)
        keys = dict(angle=facing, speed=speed, lip=lip, wait=eff_wait, sounds=sounds, **extra)
        if accel is not None:
            keys['accel'] = _num_val(accel)
        if decel is not None:
            keys['decel'] = _num_val(decel)
        if health:
            keys['health'] = health
        MOVERS.append(dict(classname='func_button', rect=b_rect, z0=z0, z1=z1,
                           delta=tuple(component * travel for component in direction),
                           tex=tex, keys=keys, **tex_opts))
        FIXTURE_EXCLUSIONS.append((b_rect, z0 - 16, z1 + 16))


def door(rect, z0, z1, angle=-1, speed=100, lip=8, wait=3, sounds=2, tex=None, button=None, sym=True,
         key=None, target=None, targetname=None, killtarget=None, delay=None, message=None,
         health=0, dmg=None, start_open=False, dont_link=None, toggle=False, spawnflags=0,
         not_dm=False, side_tex=None, fit=False, center=None, tex_px=64, world_u=False, allow_bypass=False,
         accel=None, decel=None, crusher=False, nomonster=False, animated=False, animated_fast=False,
         team=None):
    """Sliding func_door (`tex` defaults to `DOOR_TEX`); default touch-open. Optional button dict (or list/tuple of button dicts for
    two-sided / multi-switch MP doors): rect,z0,z1,angle,health (0=touch, >0=shootable).
    Carve its closed opening; it may retract into solid world. Copies get separate targets when button= is used.
    Stock QW zero lip/wait means defaults, so request positive values (or wait=-1) explicitly.
    For Q1/QW MP flow (shutters, button lifts, shoot gates), bump speed to 200..400 and keep wait=2..4.
    In Q2 (id g_func.c), sounds=1 is silent (0/2/3/4 play the standard door sound), deathmatch doubles
    speed (default 100 -> 200), optional `team` is emitted, accel/decel are refused (DM speed doubling
    flips any explicit accel/decel into unscaled 10x per-frame Think_AccelMove), and spawnflags are
    START_OPEN(1), CRUSHER(4), NOMONSTER(8), ANIMATED(16), TOGGLE(32), ANIMATED_FAST(64).
    SP options (Q1): key='silver' (flag 16) or 'gold' (flag 8), start_open (1), dont_link (4), toggle (32),
    not_dm (2048), health > 0 (shootable), dmg, plus target/targetname/killtarget/delay/message wiring, and
    allow_bypass=True to opt an intentional one-way/speedrun shortcut door out of check.py --mode sp
    lock-bypass detection (metadata only; not written to .map).
    Narrow perimeter edges (thin sides + top/bottom on vertical doors, or 4 rim edges on horizontal
    bridges where 2 * dz <= min(dx, dy)) default to `EDGE_TEX` when `world_u=False` (override with
    `side_tex=`). Pass `center=True`/`(w, h)` (or `MOVER_TEX_CENTER[tex]`) to center a single-slab
    texture at 1:1 scale on broad faces, `fit=True` (with WAD `(width, height)` `tex_px`) to
    anisotropically stretch one tile across broad faces, or `world_u=True` for wall-disguised doors
    that keep world-aligned horizontal U (`xo=0`), wall-anchored vertical V, and `tex` on all 6 faces."""
    rect = _mechanic_rect(rect)
    if tex is None:
        tex = DOOR_TEX
    _solid_fixture_texture(tex)
    tex_opts = _mover_tex_options(side_tex=side_tex, fit=fit, center=center, tex_px=tex_px,
                                  world_u=world_u)
    q2 = _is_q2_mode()
    direction = _mover_direction(angle)
    assert all(math.isfinite(value) for value in (z0, z1, speed, lip, wait, health)), 'finite door settings required'
    assert z1 > z0 and speed > 0 and lip > 0 and (wait > 0 or wait == -1) and sounds in range(5), 'invalid door settings'
    assert health >= 0, 'door health must be >= 0'
    if dmg is not None:
        dmg = _num_val(dmg)
        assert dmg >= 0, 'door dmg must be >= 0'
    if accel is not None:
        accel = _num_val(accel)
        assert accel > 0, 'door accel must be > 0'
        if q2:
            raise ValueError(
                'Q2 func_door does not scale accel/decel by 0.1 and doubles speed in deathmatch '
                'before defaulting accel/decel (g_func.c:1087-1095), so any explicit accel flips '
                'Move_Calc into unscaled 10x per-frame Think_AccelMove; omit accel'
            )
    if decel is not None:
        decel = _num_val(decel)
        assert decel > 0, 'door decel must be > 0'
        if q2:
            raise ValueError(
                'Q2 func_door does not scale accel/decel by 0.1 and doubles speed in deathmatch '
                'before defaulting accel/decel (g_func.c:1087-1095), so any explicit decel flips '
                'Move_Calc into unscaled 10x per-frame Think_AccelMove; omit decel'
            )
    if team is not None:
        team = _check_ent_str(team, 'team', allow_whitespace=False)
    flags = _skill_spawnflags(spawnflags, not_dm=not_dm)
    if start_open:
        flags |= DOOR_START_OPEN
    if q2:
        if key is not None:
            raise ValueError('Quake 1 key= (silver/gold) is not valid on Q2 func_door (bit 8/16 are NOMONSTER/ANIMATED)')
        if dont_link is True:
            raise ValueError('dont_link=True (bit 4) is Q1 only; in Q2 bit 4 is DOOR_CRUSHER (use crusher=True or team=)')
        if crusher:
            flags |= Q2_DOOR_CRUSHER
        if nomonster:
            flags |= Q2_DOOR_NOMONSTER
        if animated:
            flags |= Q2_DOOR_ANIMATED
        if animated_fast:
            flags |= Q2_DOOR_ANIMATED_FAST
    else:
        use_dont_link = bool(button) if dont_link is None else bool(dont_link)
        if use_dont_link:
            flags |= DOOR_DONT_LINK
    if toggle:
        flags |= DOOR_TOGGLE
    if not q2 and key is not None:
        norm_key = key.lower() if isinstance(key, str) else key
        if isinstance(key, bool) or norm_key not in _DOOR_KEY_FLAGS:
            raise ValueError(f"door key must be 'silver'/'gold' (or 1/2/'item_key1'/'item_key2'), got {key!r}")
        flags |= _DOOR_KEY_FLAGS[norm_key]
    if not q2 and (flags & (DOOR_SILVER_KEY | DOOR_GOLD_KEY)) == (DOOR_SILVER_KEY | DOOR_GOLD_KEY):
        raise ValueError('func_door cannot require both Silver (16) and Gold (8) keys at once in Quake 1')
    if not q2 and (flags & (DOOR_SILVER_KEY | DOOR_GOLD_KEY)):
        if button is not None:
            raise ValueError('key-locked door() cannot also take button= (in Quake, targeted door_use bypasses key checks)')
        if targetname is not None:
            raise ValueError('key-locked door() cannot also take targetname= (in Quake, door_use bypasses key checks)')
        if health > 0:
            raise ValueError('key-locked door() cannot also take health > 0 (in Quake, door_killed/door_use bypasses key checks)')
    wiring = _wiring_keys(target=target, targetname=targetname, killtarget=killtarget,
                          delay=delay, message=message)
    size = (rect[2] - rect[0], rect[3] - rect[1], z1 - z0)
    travel = sum(abs(component) * extent for component, extent in zip(direction, size)) - lip
    assert travel > 0, 'door lip must be smaller than its travel dimension'
    if button is not None:
        if isinstance(button, dict):
            raw_buttons = (button,)
        elif isinstance(button, (list, tuple)) and button and all(isinstance(b, dict) for b in button):
            raw_buttons = tuple(button)
        else:
            raise AssertionError('button must be a dict or non-empty sequence of dicts')
        allowed_btn = {'rect', 'z0', 'z1', 'angle', 'health', 'speed', 'wait', 'lip', 'sounds', 'tex',
                       'side_tex', 'fit', 'center', 'tex_px', 'accel', 'decel',
                       'message', 'delay', 'killtarget', 'targetname'}
        validated_btns = []
        for btn in raw_buttons:
            assert set(btn) <= allowed_btn, 'unknown button setting'
            _, b_travel, b_wait = _validate_button_spec(
                btn['rect'], btn['z0'], btn['z1'], btn['angle'],
                health=btn.get('health', 0), speed=btn.get('speed', 40),
                wait=btn.get('wait'), lip=btn.get('lip', 4),
                sounds=btn.get('sounds', 2), tex=(BUTTON_TEX if btn.get('tex') is None else btn['tex']),
                accel=btn.get('accel'), decel=btn.get('decel'),
            )
            b_tex_opts = _mover_tex_options(
                side_tex=btn.get('side_tex'), fit=btn.get('fit', False),
                center=btn.get('center'), tex_px=btn.get('tex_px', 64),
            )
            b_wiring = _wiring_keys(
                targetname=btn.get('targetname'), killtarget=btn.get('killtarget'),
                delay=btn.get('delay'), message=btn.get('message'),
            )
            validated_btns.append((btn, b_travel, b_wait, b_tex_opts, b_wiring))
    else:
        validated_btns = []
    copies = [(rect, angle, validated_btns, False)]
    if symmetric(sym):
        twin_btns = [
            (dict(btn, rect=rot(btn['rect']), angle=sym_ang(btn['angle'])), b_travel, b_wait, b_tex_opts, b_wiring)
            for btn, b_travel, b_wait, b_tex_opts, b_wiring in validated_btns
        ]
        copies.append((rot(rect), sym_ang(angle) if angle >= 0 else angle, twin_btns, True))
    for bounds, facing, switches, is_copy in copies:
        direction = _mover_direction(facing)
        if q2:
            # In Q2, spawnflags 4 is DOOR_CRUSHER (not Q1's DOOR_DONT_LINK); targeted doors
            # already omit the auto-spawned touch trigger (q2pro g_func.c:1138-1229).
            keys = dict(angle=facing, speed=speed, lip=lip, wait=wait, sounds=sounds)
            if flags:
                keys['spawnflags'] = flags
        else:
            keys = dict(angle=facing, speed=speed, lip=lip, wait=wait, sounds=sounds, spawnflags=flags)
        if accel is not None:
            keys['accel'] = accel
        if decel is not None:
            keys['decel'] = decel
        if team is not None:
            keys['team'] = f'{team}_sym' if is_copy else team
        keys.update(wiring)
        if health:
            keys['health'] = health
        if dmg is not None:
            keys['dmg'] = dmg
        if switches:
            if targetname is not None:
                auto_target = f'{wiring["targetname"]}_sym' if is_copy else wiring['targetname']
            else:
                auto_target = f'qmap_door_{len(MOVERS)}'
            keys['targetname'] = auto_target
        delta = tuple(component * travel for component in direction)
        mover_entry = dict(classname='func_door', rect=bounds, z0=z0, z1=z1,
                           delta=delta, tex=tex, keys=keys, **tex_opts)
        if not q2 and dont_link is None and bool(button):
            mover_entry['_q1_auto_dont_link'] = True
        if allow_bypass:
            mover_entry['allow_bypass'] = True
        MOVERS.append(mover_entry)
        swept = (min(bounds[0], bounds[0] + delta[0]), min(bounds[1], bounds[1] + delta[1]),
                 max(bounds[2], bounds[2] + delta[0]), max(bounds[3], bounds[3] + delta[1]))
        FIXTURE_EXCLUSIONS.append((swept, min(z0, z0 + delta[2]), max(z1, z1 + delta[2])))
        for switch, button_travel, b_wait, btn_tex_opts, btn_wiring in switches:
            direction = _mover_direction(switch['angle'])
            switch_rect = switch['rect']
            switch_keys = dict(angle=switch['angle'], target=auto_target, speed=switch.get('speed', 40),
                               lip=switch.get('lip', 4), wait=b_wait, sounds=switch.get('sounds', 2))
            if switch.get('accel') is not None:
                switch_keys['accel'] = _num_val(switch['accel'])
            if switch.get('decel') is not None:
                switch_keys['decel'] = _num_val(switch['decel'])
            switch_keys.update(btn_wiring)
            if switch.get('health', 0):
                switch_keys['health'] = switch['health']
            MOVERS.append(dict(classname='func_button', rect=switch_rect, z0=switch['z0'], z1=switch['z1'],
                               delta=tuple(component * button_travel for component in direction),
                               tex=(BUTTON_TEX if switch.get('tex') is None else switch['tex']),
                               keys=switch_keys, **btn_tex_opts))
            FIXTURE_EXCLUSIONS.append((switch_rect, switch['z0'] - 16, switch['z1'] + 16))


def secret_door(rect, z0, z1, angle, wait=5, sounds=3, dmg=2,
                t_width=None, t_length=None, open_once=False, first_left=False,
                first_down=False, no_shoot=False, yes_shoot=False, always_shoot=False,
                spawnflags=0, target=None, targetname=None, killtarget=None, delay=None,
                message=None, tex=None, sym=False, side_tex=None, fit=False, center=None,
                tex_px=64, world_u=None):
    """Two-stage func_door_secret (Q1 & Q2, `tex` defaults to `SECRET_DOOR_TEX`): moves back/sideways (or down) by t_width, then slides
    along horizontal `angle` (0/90/180/270) by t_length (speed is hard-coded to 50 in vanilla
    QuakeC and Q2 g_func.c). Opens only when shot or triggered (touch only displays `message` via
    secret_touch / door_touch). Untargeted doors are always shootable; setting `targetname` disables
    shooting unless yes_shoot=True (Q1 flag 16) / always_shoot=True (Q2 flag 1). In Q1, no_shoot
    (flag 8) is decorative in vanilla QuakeC (ignored on untargeted doors, redundant on targeted
    doors without yes_shoot), retained for id-era parity.
    Q1 spawnflags: open_once (1), first_left (2), first_down (4), no_shoot (8), yes_shoot (16).
    Q2 (id g_func.c:1840-1899): spawnflags are always_shoot (1), first_left (2), first_down (4);
    stay-open uses wait=-1 (open_once/no_shoot are Q1 only), and travel is always computed from
    brush size (t_width/t_length are rejected under GAME=q2).
    Defaults to `world_u=True` (world-aligned horizontal U `xo=0`, vertical V anchored to
    `wall_anchor(th) % WALL_PERIOD` with `z0 + 32` fallback, and `tex` on all 6 faces) so disguised
    wall panels stay flush with surrounding world masonry; pass `world_u=False`, `center=`,
    `fit=True`, or `side_tex=` to override."""
    rect = _mechanic_rect(rect)
    if tex is None:
        tex = SECRET_DOOR_TEX
    _solid_fixture_texture(tex)
    tex_opts = _mover_tex_options(side_tex=side_tex, fit=fit, center=center, tex_px=tex_px,
                                  world_u=world_u, default_world_u=True)
    q2 = _is_q2_mode()
    if isinstance(angle, bool) or angle not in (0, 90, 180, 270):
        raise ValueError(f'func_door_secret angle must be horizontal cardinal (0/90/180/270), got {angle!r}')
    if not all(math.isfinite(v) for v in (z0, z1, wait, dmg)):
        raise ValueError('finite secret_door settings required')
    if z1 <= z0 or not (wait > 0 or wait == -1) or sounds not in range(4) or dmg < 0:
        raise ValueError('invalid secret_door settings')
    if t_width is not None:
        if q2:
            raise ValueError(
                't_width is Q1 only; Q2 SP_func_door_secret ignores t_width and computes travel from brush size'
            )
        t_width = _num_val(t_width)
        if t_width <= 0:
            raise ValueError(f't_width must be > 0, got {t_width!r}')
    if t_length is not None:
        if q2:
            raise ValueError(
                't_length is Q1 only; Q2 SP_func_door_secret ignores t_length and computes travel from brush size'
            )
        t_length = _num_val(t_length)
        if t_length <= 0:
            raise ValueError(f't_length must be > 0, got {t_length!r}')
    flags = _int_spawnflags(spawnflags)
    if q2:
        if open_once:
            raise ValueError('open_once is Q1 only; in Q2 func_door_secret bit 1 is SECRET_ALWAYS_SHOOT (use wait=-1)')
        if no_shoot:
            raise ValueError('no_shoot (bit 8) is Q1 only and not valid on Q2 func_door_secret')
        if always_shoot or yes_shoot:
            flags |= Q2_SECRET_ALWAYS_SHOOT
        if first_left:
            flags |= SECRET_1ST_LEFT
        if first_down:
            flags |= SECRET_1ST_DOWN
    else:
        if open_once:
            flags |= SECRET_OPEN_ONCE
        if first_left:
            flags |= SECRET_1ST_LEFT
        if first_down:
            flags |= SECRET_1ST_DOWN
        if no_shoot:
            flags |= SECRET_NO_SHOOT
        if yes_shoot or always_shoot:
            flags |= SECRET_YES_SHOOT
        if (flags & SECRET_NO_SHOOT) and (flags & SECRET_YES_SHOOT):
            raise ValueError('secret_door cannot set both no_shoot (8) and yes_shoot (16)')
        if (flags & SECRET_NO_SHOOT) and targetname is None:
            raise ValueError('secret_door no_shoot (flag 8) has no effect without targetname= in vanilla QuakeC (untargeted secret doors are always shootable)')
    if (flags & SECRET_1ST_LEFT) and (flags & SECRET_1ST_DOWN):
        raise ValueError('secret_door cannot set both first_left (2) and first_down (4)')
    wiring = _wiring_keys(target=target, targetname=targetname, killtarget=killtarget,
                          delay=delay, message=message)
    copies = [(rect, angle, flags)]
    if symmetric(sym):
        sflags = flags ^ SECRET_1ST_LEFT if (SYM == 'mirror' and not (flags & SECRET_1ST_DOWN)) else flags
        copies.append((rot(rect), sym_ang(angle), sflags))
    for bounds, facing, cflags in copies:
        rad = math.radians(facing)
        fwd = (round(math.cos(rad)), round(math.sin(rad)), 0)
        right = (round(math.sin(rad)), -round(math.cos(rad)), 0)
        size = (bounds[2] - bounds[0], bounds[3] - bounds[1], z1 - z0)
        w = t_width if t_width is not None else (
            size[2] if (cflags & SECRET_1ST_DOWN) else abs(right[0] * size[0] + right[1] * size[1])
        )
        l = t_length if t_length is not None else abs(fwd[0] * size[0] + fwd[1] * size[1])
        if cflags & SECRET_1ST_DOWN:
            delta1 = (0, 0, -w)
        else:
            side_sign = -1 if (cflags & SECRET_1ST_LEFT) else 1
            delta1 = (right[0] * w * side_sign, right[1] * w * side_sign, 0)
        delta2 = (fwd[0] * l, fwd[1] * l, 0)
        delta = (delta1[0] + delta2[0], delta1[1] + delta2[1], delta1[2] + delta2[2])
        keys = dict(angle=facing, wait=wait, sounds=sounds, dmg=dmg)
        if cflags:
            keys['spawnflags'] = cflags
        if t_width is not None:
            keys['t_width'] = t_width
        if t_length is not None:
            keys['t_length'] = t_length
        keys.update(wiring)
        MOVERS.append(dict(classname='func_door_secret', rect=bounds, z0=z0, z1=z1,
                           delta=delta, delta1=delta1, delta2=delta2, tex=tex, keys=keys, **tex_opts))
        mid = (bounds[0] + delta1[0], bounds[1] + delta1[1], bounds[2] + delta1[0], bounds[3] + delta1[1])
        mlo, mhi = z0 + delta1[2], z1 + delta1[2]
        leg1 = (min(bounds[0], mid[0]), min(bounds[1], mid[1]), max(bounds[2], mid[2]), max(bounds[3], mid[3]))
        leg2 = (min(mid[0], mid[0] + delta2[0]), min(mid[1], mid[1] + delta2[1]),
                max(mid[2], mid[2] + delta2[0]), max(mid[3], mid[3] + delta2[1]))
        FIXTURE_EXCLUSIONS.append((leg1, min(z0, mlo), max(z1, mhi)))
        FIXTURE_EXCLUSIONS.append((leg2, min(mlo, mlo + delta2[2]), max(mhi, mhi + delta2[2])))


def train(rect, z0, z1, waypoints, speed=100, dmg=None, start_on=False, toggle=False,
          block_stops=False, targetname=None, noise=None, loop=True, tex=None,
          sym=False, spawnflags=0, side_tex=None, fit=False, center=None, tex_px=64):
    """Moving `func_train` platform following a chain of `path_corner` waypoints (Q2 g_func.c).

    Each waypoint is `(x, y, z)` (the train's runtime `absmin` at that corner — note Q2 spreads
    inline brush-model mins/maxs by +/-1 in bsp_template.c:244-248, so the solid brush sits 1u
    inward at `(x + 1, y + 1, z + 1)`), `(x, y, z, wait)`, or a dict
    `{'origin': (x, y, z), 'wait': 0, 'teleport': False, 'targetname': None}`.
    Spawnflags (Q2): start_on(1), toggle(2), block_stops(4). Default speed=100, `tex` defaults to `PLAT_TEX`.
    Currently Quake 2 (`GAME=q2`) only."""
    if not _is_q2_mode():
        raise ValueError(
            'train() is currently Quake 2 (GAME=q2) only '
            '(Q1 func_train/path_corner do not support Q2 spawnflags and check.py models Q2 trains)'
        )
    bounds = _mechanic_rect(rect)
    if tex is None:
        tex = PLAT_TEX
    _solid_fixture_texture(tex)
    tex_opts = _mover_tex_options(side_tex=side_tex, fit=fit, center=center, tex_px=tex_px)
    z0, z1, speed = _num_val(z0), _num_val(z1), _num_val(speed)
    if z1 <= z0 or speed <= 0:
        raise ValueError(f'invalid train dimensions/speed: z0={z0}, z1={z1}, speed={speed}')
    if dmg is not None:
        dmg = _num_val(dmg)
        if dmg < 0:
            raise ValueError(f'train dmg must be >= 0, got {dmg!r}')
    if not isinstance(waypoints, (list, tuple)) or len(waypoints) < 2:
        raise ValueError('train() requires at least 2 path_corner waypoints')
    tflags = _int_spawnflags(spawnflags)
    if start_on:
        tflags |= Q2_TRAIN_START_ON
    if toggle:
        tflags |= Q2_TRAIN_TOGGLE
    if block_stops:
        tflags |= Q2_TRAIN_BLOCK_STOPS
    norm_wps = []
    for wp in waypoints:
        if isinstance(wp, dict):
            ox, oy, oz = map(_num_val, wp['origin'])
            w_wait = _num_val(wp.get('wait', 0))
            w_tele = bool(wp.get('teleport', False))
            w_name = wp.get('targetname')
        elif isinstance(wp, (list, tuple)) and len(wp) in (3, 4):
            ox, oy, oz = map(_num_val, wp[:3])
            w_wait = _num_val(wp[3]) if len(wp) == 4 else 0
            w_tele = False
            w_name = None
        else:
            raise ValueError(f'invalid train waypoint: {wp!r}')
        if w_wait < 0 and w_wait != -1:
            raise ValueError(f'train waypoint wait must be >= 0 or -1, got {w_wait!r}')
        norm_wps.append((ox, oy, oz, w_wait, w_tele, w_name))
    sx, sy = bounds[2] - bounds[0], bounds[3] - bounds[1]
    copies = [(bounds, norm_wps, False)]
    if symmetric(sym):
        r_s = rot(bounds)
        sym_wps = []
        for ox, oy, oz, w_wait, w_tele, w_name in norm_wps:
            sr = rot((ox, oy, ox + sx, oy + sy))
            sym_wps.append((sr[0], sr[1], oz, w_wait, w_tele, f'{w_name}_sym' if w_name else None))
        copies.append((r_s, sym_wps, True))
    for t_rect, wps, is_copy in copies:
        tid = len(MOVERS)
        names = [
            _check_ent_str(w_name, 'path_corner targetname', allow_whitespace=False)
            if w_name else f'qmap_train_{tid}_p{k}'
            for k, (_, _, _, _, _, w_name) in enumerate(wps)
        ]
        for k, (ox, oy, oz, w_wait, w_tele, _) in enumerate(wps):
            nxt_name = names[(k + 1) % len(names)] if (loop or k + 1 < len(names)) else None
            pc_entry = dict(
                targetname=names[k],
                origin=(ox, oy, oz),
                wait=w_wait,
                spawnflags=(Q2_PATH_CORNER_TELEPORT if w_tele else 0),
            )
            if nxt_name is not None:
                pc_entry['target'] = nxt_name
            PATH_CORNERS.append(pc_entry)
        tkeys = dict(speed=speed, target=names[0])
        if dmg is not None:
            tkeys['dmg'] = dmg
        if noise is not None:
            tkeys['noise'] = _check_ent_str(noise, 'noise')
        if tflags:
            tkeys['spawnflags'] = tflags
        if targetname is not None:
            tn = _check_ent_str(targetname, 'targetname', allow_whitespace=False)
            tkeys['targetname'] = f'{tn}_sym' if is_copy else tn
        first_o = wps[0]
        last_o = wps[1]
        MOVERS.append(dict(
            classname='func_train', rect=t_rect, z0=z0, z1=z1,
            delta=(last_o[0] - first_o[0], last_o[1] - first_o[1], last_o[2] - first_o[2]),
            tex=tex, keys=tkeys, **tex_opts,
        ))
        for k in range(len(wps) - 1):
            ax, ay, az = wps[k][:3]
            bx, by, bz = wps[k + 1][:3]
            FIXTURE_EXCLUSIONS.append((
                (min(ax, bx), min(ay, by), max(ax, bx) + sx, max(ay, by) + sy),
                min(az, bz), max(az, bz) + (z1 - z0) + 64,
            ))


def episode_gate(rect, z0, z1, episode, tex=None, targetname=None,
                 spawnflags=0, not_dm=False, sym=False,
                 side_tex=None, fit=False, center=None, tex_px=64, world_u=False):
    """Brush func_episodegate for start.bsp hubs (`tex` defaults to `DOOR_TEX`): starts OPEN/absent when !(serverflags & bits),
    and appears SOLID once the player holds the matching episode rune(s) to block re-entry.
    Pass episode=1..4 (or 'e1'..'e4'), or an iterable of episodes (e.g. (1, 2)).
    Supports the same `side_tex` (defaults to `EDGE_TEX` when `world_u=False`), `center=` /
    `MOVER_TEX_CENTER`, `fit=True` (with `tex_px`), and `world_u=True` options as `door()`."""
    bounds = _mechanic_rect(rect)
    if tex is None:
        tex = DOOR_TEX
    _solid_fixture_texture(tex)
    tex_opts = _mover_tex_options(side_tex=side_tex, fit=fit, center=center, tex_px=tex_px,
                                  world_u=world_u)
    if not (math.isfinite(z0) and math.isfinite(z1)) or z1 <= z0 or not (BOT <= z0 < z1 <= TOP):
        raise ValueError(f'episode_gate z bounds ({z0}, {z1}) must satisfy {BOT} <= z0 < z1 <= {TOP}')
    if isinstance(episode, (list, tuple, set)):
        if not episode:
            raise ValueError('episode_gate episode list must be non-empty')
        ep_bits = 0
        for ep in episode:
            ep_bits |= _episode_bit(ep)[0]
    else:
        ep_bits = _episode_bit(episode)[0]
    flags = _skill_spawnflags(spawnflags, not_dm=not_dm)
    if (flags & 15) and (flags & 15) != ep_bits:
        raise ValueError(f'episode_gate episode={episode!r} (bits {ep_bits}) conflicts with spawnflags={spawnflags!r}')
    flags |= ep_bits
    wiring = _wiring_keys(targetname=targetname)
    for rr in _both(bounds, sym):
        keys = dict(spawnflags=flags)
        keys.update(wiring)
        MOVERS.append(dict(classname='func_episodegate', rect=rr, z0=z0, z1=z1,
                           delta=(0, 0, 0), tex=tex, keys=keys, **tex_opts))
        FIXTURE_EXCLUSIONS.append((rr, z0, z1))


def boss_gate(rect, z0, z1, tex=None, targetname=None,
              spawnflags=0, not_dm=False, sym=False,
              side_tex=None, fit=False, center=None, tex_px=64, world_u=False):
    """Brush func_bossgate for start.bsp hubs (`tex` defaults to `DOOR_TEX`): starts SOLID blocking the finale portal until all
    four episode runes are collected ((serverflags & 15) == 15 in vanilla QuakeC), then disappears.
    Supports the same `side_tex` (defaults to `EDGE_TEX` when `world_u=False`), `center=` /
    `MOVER_TEX_CENTER`, `fit=True` (with `tex_px`), and `world_u=True` options as `door()`."""
    bounds = _mechanic_rect(rect)
    if tex is None:
        tex = DOOR_TEX
    _solid_fixture_texture(tex)
    tex_opts = _mover_tex_options(side_tex=side_tex, fit=fit, center=center, tex_px=tex_px,
                                  world_u=world_u)
    if not (math.isfinite(z0) and math.isfinite(z1)) or z1 <= z0 or not (BOT <= z0 < z1 <= TOP):
        raise ValueError(f'boss_gate z bounds ({z0}, {z1}) must satisfy {BOT} <= z0 < z1 <= {TOP}')
    flags = _skill_spawnflags(spawnflags, not_dm=not_dm)
    if flags & 15:
        raise ValueError(
            f'func_bossgate always checks all 4 sigils (serverflags & 15 == 15) in vanilla QuakeC; '
            f'do not set episode bits in spawnflags={spawnflags!r} (use episode_gate() for per-episode gates)'
        )
    wiring = _wiring_keys(targetname=targetname)
    for rr in _both(bounds, sym):
        keys = dict(wiring)
        if flags:
            keys['spawnflags'] = flags
        MOVERS.append(dict(classname='func_bossgate', rect=rr, z0=z0, z1=z1,
                           delta=(0, 0, 0), tex=tex, keys=keys, **tex_opts))
        FIXTURE_EXCLUSIONS.append((rr, z0, z1))


# --- Quake 1 triggers (brush & point logic entities) --------------------------------------
def _trigger_bounds(rect, z0, z1):
    bounds = _mechanic_rect(rect, grid=1)
    if isinstance(z0, bool) or isinstance(z1, bool):
        raise ValueError(f'trigger z bounds must be integers, got {(z0, z1)!r}')
    if not (math.isfinite(z0) and math.isfinite(z1) and float(z0).is_integer() and float(z1).is_integer()):
        raise ValueError(f'trigger z bounds must be finite integers, got {(z0, z1)!r}')
    iz0, iz1 = int(z0), int(z1)
    if not (BOT <= iz0 < iz1 <= TOP):
        raise ValueError(f'trigger z bounds ({iz0}, {iz1}) must satisfy {BOT} <= z0 < z1 <= {TOP}')
    return bounds, iz0, iz1


def _add_brush_trigger(cls, rect, z0, z1, keys, sym=False):
    bounds, iz0, iz1 = _trigger_bounds(rect, z0, z1)
    for rr in _both(bounds, sym):
        TRIGGERS.append(dict(classname=cls, rect=rr, z0=iz0, z1=iz1, keys=dict(keys)))


def _add_point_trigger(cls, x, y, z, keys, sym=False):
    if not all(math.isfinite(v) for v in (x, y, z)):
        raise ValueError(f'{cls} origin must be finite: {(x, y, z)!r}')
    nx, ny, nz = _num_val(x), _num_val(y), _num_val(z)
    TRIGGERS.append(dict(classname=cls, origin=[nx, ny, nz], keys=dict(keys)))
    if symmetric(sym):
        sx, sy = sym_pt(nx, ny)
        TRIGGERS.append(dict(classname=cls, origin=[_num_val(sx), _num_val(sy), nz], keys=dict(keys)))


def trigger_once(rect, z0, z1, target=None, targetname=None, message=None, killtarget=None,
                 delay=None, sounds=0, health=0, notouch=False, spawnflags=0,
                 not_easy=False, not_normal=False, not_hard=False, not_dm=False, skills=None, sym=False):
    """Brush trigger_once: fires target/killtarget/message once when touched (or shot if health > 0)."""
    if target is None and message is None and killtarget is None:
        raise ValueError('trigger_once needs at least one of target, message, or killtarget')
    if sounds not in range(4):
        raise ValueError(f'trigger_once sounds must be in 0..3, got {sounds!r}')
    h = _num_val(health)
    if h < 0:
        raise ValueError(f'trigger_once health must be >= 0, got {health!r}')
    flags = _skill_spawnflags(spawnflags, not_easy=not_easy, not_normal=not_normal,
                              not_hard=not_hard, not_dm=not_dm, skills=skills)
    if notouch:
        flags |= TRIGGER_NOTOUCH
    if h > 0 and (flags & TRIGGER_NOTOUCH):
        raise ValueError('trigger_once cannot combine health > 0 with notouch (spawnflag 1); QuakeC rejects this with objerror')
    keys = _wiring_keys(target=target, targetname=targetname, killtarget=killtarget,
                        delay=delay, message=message)
    if sounds:
        keys['sounds'] = sounds
    if h:
        keys['health'] = h
    if flags:
        keys['spawnflags'] = flags
    _add_brush_trigger('trigger_once', rect, z0, z1, keys, sym=sym)


def trigger_multiple(rect, z0, z1, target=None, wait=0.2, targetname=None, message=None, killtarget=None,
                     delay=None, sounds=0, health=0, notouch=False, spawnflags=0,
                     not_easy=False, not_normal=False, not_hard=False, not_dm=False, skills=None, sym=False):
    """Brush trigger_multiple: fires target/killtarget/message repeatedly with cooldown `wait` (s)."""
    if target is None and message is None and killtarget is None:
        raise ValueError('trigger_multiple needs at least one of target, message, or killtarget')
    w = _num_val(wait)
    if not (w > 0 or w == -1):
        raise ValueError(f'trigger_multiple wait must be > 0 (or -1), got {wait!r}')
    if sounds not in range(4):
        raise ValueError(f'trigger_multiple sounds must be in 0..3, got {sounds!r}')
    h = _num_val(health)
    if h < 0:
        raise ValueError(f'trigger_multiple health must be >= 0, got {health!r}')
    flags = _skill_spawnflags(spawnflags, not_easy=not_easy, not_normal=not_normal,
                              not_hard=not_hard, not_dm=not_dm, skills=skills)
    if notouch:
        flags |= TRIGGER_NOTOUCH
    if h > 0 and (flags & TRIGGER_NOTOUCH):
        raise ValueError('trigger_multiple cannot combine health > 0 with notouch (spawnflag 1); QuakeC rejects this with objerror')
    keys = _wiring_keys(target=target, targetname=targetname, killtarget=killtarget,
                        delay=delay, message=message)
    keys['wait'] = w
    if sounds:
        keys['sounds'] = sounds
    if h:
        keys['health'] = h
    if flags:
        keys['spawnflags'] = flags
    _add_brush_trigger('trigger_multiple', rect, z0, z1, keys, sym=sym)


def trigger_secret(rect, z0, z1, target=None, targetname=None, message=None, killtarget=None,
                   delay=None, sounds=1, notouch=False, spawnflags=0,
                   not_easy=False, not_normal=False, not_hard=False, not_dm=False, skills=None, sym=False):
    """Brush trigger_secret: increments total_secrets/found_secrets once on touch (sounds=1 secret chime)."""
    if sounds not in range(4):
        raise ValueError(f'trigger_secret sounds must be in 0..3, got {sounds!r}')
    flags = _skill_spawnflags(spawnflags, not_easy=not_easy, not_normal=not_normal,
                              not_hard=not_hard, not_dm=not_dm, skills=skills)
    if notouch:
        flags |= TRIGGER_NOTOUCH
    keys = _wiring_keys(target=target, targetname=targetname, killtarget=killtarget,
                        delay=delay, message=message)
    keys['sounds'] = sounds
    if flags:
        keys['spawnflags'] = flags
    _add_brush_trigger('trigger_secret', rect, z0, z1, keys, sym=sym)


def trigger_hurt(rect, z0, z1, dmg=5, targetname=None, spawnflags=0,
                 not_easy=False, not_normal=False, not_hard=False, not_dm=False, skills=None, sym=False):
    """Brush trigger_hurt: deals `dmg` damage on touch (default 5; Quake applies up to once per second).
    Optional `targetname` is only useful with another entity's `killtarget=` to remove the hazard
    (trigger_hurt has no .use handler and never calls SUB_UseTargets in vanilla QuakeC)."""
    d = _num_val(dmg)
    if d <= 0:
        raise ValueError(f'trigger_hurt dmg must be > 0, got {dmg!r}')
    flags = _skill_spawnflags(spawnflags, not_easy=not_easy, not_normal=not_normal,
                              not_hard=not_hard, not_dm=not_dm, skills=skills)
    keys = _wiring_keys(targetname=targetname)
    keys['dmg'] = d
    if flags:
        keys['spawnflags'] = flags
    _add_brush_trigger('trigger_hurt', rect, z0, z1, keys, sym=sym)


def trigger_changelevel(rect, z0, z1, next_map=None, no_intermission=False,
                        target=None, targetname=None, message=None, delay=None,
                        spawnflags=0, sym=False, map=None):
    """Brush trigger_changelevel: ends the level and loads `next_map` (e.g. 'e1m2' or 'start').
    Pass no_intermission=True (spawnflag 1) to skip the intermission tally screen.
    Optional `targetname` is only useful with another entity's `killtarget=` to disable the exit
    (trigger_changelevel has no .use handler in vanilla QuakeC)."""
    if next_map is not None and map is not None:
        raise ValueError('pass either next_map or map= to trigger_changelevel, not both')
    dest_map = next_map if next_map is not None else map
    dest_map = _check_ent_str(dest_map, 'map', allow_whitespace=False)
    flags = _int_spawnflags(spawnflags) | (CHANGELEVEL_NO_INTERMISSION if no_intermission else 0)
    keys = _wiring_keys(target=target, targetname=targetname, delay=delay, message=message)
    keys['map'] = dest_map
    if flags:
        keys['spawnflags'] = flags
    _add_brush_trigger('trigger_changelevel', rect, z0, z1, keys, sym=sym)


def trigger_setskill(rect, z0, z1, skill, targetname=None, spawnflags=0, not_dm=False, sym=False):
    """Brush trigger_setskill for start.bsp hubs: sets the Quake `skill` cvar on touch via `message`
    ('0'=Easy, '1'=Normal, '2'=Hard, '3'=Nightmare). Repeatable; never fires targets and has no .use
    handler in vanilla QuakeC (optional targetname is only useful with killtarget=)."""
    norm = skill.lower() if isinstance(skill, str) else skill
    if isinstance(skill, bool) or norm not in _SETSKILL_MAP:
        raise ValueError(f"trigger_setskill skill must be 0..3 or 'easy'/'normal'/'hard'/'nightmare', got {skill!r}")
    flags = _skill_spawnflags(spawnflags, not_dm=not_dm)
    keys = _wiring_keys(targetname=targetname)
    keys['message'] = _SETSKILL_MAP[norm]
    if flags:
        keys['spawnflags'] = flags
    _add_brush_trigger('trigger_setskill', rect, z0, z1, keys, sym=sym)


def trigger_relay(x, y, z, targetname, target=None, killtarget=None, message=None,
                  delay=None, spawnflags=0,
                  not_easy=False, not_normal=False, not_hard=False, not_dm=False, skills=None, sym=False):
    """Point trigger_relay: receives `targetname` and fires target/killtarget/message after optional delay."""
    targetname = _check_ent_str(targetname, 'targetname', allow_whitespace=False)
    if target is None and killtarget is None and message is None:
        raise ValueError('trigger_relay needs at least one of target, killtarget, or message')
    flags = _skill_spawnflags(spawnflags, not_easy=not_easy, not_normal=not_normal,
                              not_hard=not_hard, not_dm=not_dm, skills=skills)
    keys = _wiring_keys(target=target, targetname=targetname, killtarget=killtarget,
                        delay=delay, message=message)
    if flags:
        keys['spawnflags'] = flags
    _add_point_trigger('trigger_relay', x, y, z, keys, sym=sym)


def trigger_counter(x, y, z, targetname, target=None, count=2, no_message=False,
                    killtarget=None, message=None, delay=None, spawnflags=0,
                    not_easy=False, not_normal=False, not_hard=False, not_dm=False, skills=None, sym=False):
    """Point trigger_counter: counts `count` activations of `targetname` (default 2), then fires target.
    Pass no_message=True (spawnflag 1) to suppress Quake's 'N more to go...' centerprint."""
    targetname = _check_ent_str(targetname, 'targetname', allow_whitespace=False)
    if target is None and killtarget is None and message is None:
        raise ValueError('trigger_counter needs at least one of target, killtarget, or message')
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError(f'trigger_counter count must be an integer >= 1, got {count!r}')
    flags = _skill_spawnflags(spawnflags, not_easy=not_easy, not_normal=not_normal,
                              not_hard=not_hard, not_dm=not_dm, skills=skills)
    if no_message:
        flags |= TRIGGER_NOMESSAGE
    keys = _wiring_keys(target=target, targetname=targetname, killtarget=killtarget,
                        delay=delay, message=message)
    keys['count'] = count
    if flags:
        keys['spawnflags'] = flags
    _add_point_trigger('trigger_counter', x, y, z, keys, sym=sym)


decals = []        # (x0, y0, z0, x1, y1, z1, texture, texture width px[, freestanding]): non-solid panels
DECAL_META = {}    # decals index -> optional dict(seamless=True)


def panel(r, z0, z1, tex, tex_copy=None, tex_px=256, sym=True, freestanding=False, seamless=False):
    """Non-solid picture panel (emblem, banner, sign) - func_detail_illusionary, never collision.
    r is a thin rect against a wall (4-8 thick) kept clear of flat/sloped ceilings and solid
    brushes (checked by check.py); the picture goes on both broad faces, scaled so the texture's
    width (tex_px pixels) spans the panel's width. tex_copy: the symmetric copy's picture (e.g.
    the other team's banner). check.py verifies continuous solid wall backing behind one broad
    face unless freestanding=True (for intentional mid-air hanging banners). Set seamless=True
    for repeating wall panels so texcheck.py skips panel-tile-fraction on this decal."""
    if not isinstance(freestanding, bool):
        raise ValueError(f'freestanding must be bool, got {freestanding!r}')
    if not isinstance(seamless, bool):
        raise ValueError(f'seamless must be bool, got {seamless!r}')
    idx = len(decals)
    entry = (*r[:2], z0, *r[2:], z1, tex, tex_px, True) if freestanding else (*r[:2], z0, *r[2:], z1, tex, tex_px)
    decals.append(entry)
    if seamless:
        DECAL_META[idx] = {'seamless': True}
    if symmetric(sym):
        rr = rot(r)
        sidx = len(decals)
        copy_entry = (
            (*rr[:2], z0, *rr[2:], z1, tex_copy or tex, tex_px, True)
            if freestanding
            else (*rr[:2], z0, *rr[2:], z1, tex_copy or tex, tex_px)
        )
        decals.append(copy_entry)
        if seamless:
            DECAL_META[sidx] = {'seamless': True}


pushes = []        # (trigger rect, pad top z, dest x, dest y, dest floor z, speed_key, angles)
PUSH_META = {}     # optional per-push metadata (e.g. spawnflags=PUSH_ONCE)


def _jumppad_params(r, z, dx, dy, dz, speed=None, pitch=None, yaw=None, setback=0):
    """Return (push_speed_key, pitch, yaw) for trigger_push on pad rect r (top z) targeting (dx, dy, dz).

    QuakeWorld trigger_push sets velocity = speed_key * 10 (capped at sv_maxvelocity = 2000 u/s)
    on every frame the player hull intersects [r[0], r[2]] x [r[1], r[3]] x [z, z + 48].
    When `speed` is given, it is launch speed in u/s and written as speed / 10.
    When `speed` is None, launch speed is solved from the destination (and pitch, auto-chosen if None)
    accounting for the 48u trigger exit point and requiring a descending landing at (dx, dy, dz).

    The solver does not inspect map geometry and assumes the destination is near the target ledge
    edge. If the destination sits back behind a solid ledge lip, pass `setback` (horizontal distance
    from (dx, dy) back toward the pad to the ledge edge) so the player's 32x32 hull clears
    z >= dz + 16 at the edge; vprofile.py --check has the final say on compiled geometry.
    """
    setback = float(setback)
    if not math.isfinite(setback) or setback < 0.0:
        raise ValueError(f'jumppad setback must be finite and >= 0, got {setback}')
    x0, y0, x1, y1 = r
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    hx, hy, hz = (x1 - x0) / 2.0 + 16.0, (y1 - y0) / 2.0 + 16.0, 48.0
    if yaw is None:
        if math.hypot(dx - cx, dy - cy) < 1e-6:
            if speed is not None and pitch is not None and float(pitch) == -90.0:
                yaw = 0.0
            else:
                raise ValueError('jumppad destination is directly over the pad center; pass yaw explicitly')
        else:
            yaw = math.degrees(math.atan2(dy - cy, dx - cx)) % 360.0
    else:
        yaw = float(yaw)
        if not math.isfinite(yaw):
            raise ValueError(f'jumppad yaw must be finite, got {yaw}')
    yaw = round(yaw % 360.0, 1) % 360.0 + 0.0

    yr = math.radians(yaw)
    dirx, diry = math.cos(yr), math.sin(yr)

    if speed is not None:
        if setback > 0.0:
            raise ValueError('jumppad setback requires an auto-computed speed (omit speed)')
        launch_speed = float(speed)
        if not math.isfinite(launch_speed) or launch_speed <= 0:
            raise ValueError(f'jumppad speed must be positive (in u/s), got {speed}')
        if launch_speed < 150.0:
            raise ValueError(
                f'jumppad speed {launch_speed:g} is below 150 u/s and looks like a raw trigger_push key; '
                f'pass launch speed in u/s (e.g. {launch_speed * 10:g}) or omit speed to auto-compute'
            )
        pitch = -70.0 if pitch is None else float(pitch)
        if not math.isfinite(pitch) or not (-90.0 <= pitch < 0.0):
            raise ValueError(f'jumppad pitch must be in [-90, 0) (negative = up), got {pitch}')
        pitch = round(pitch, 1) + 0.0
        pr = math.radians(-pitch)
    else:
        edge_margin = 16.0
        hull_r = 16.0 * (abs(dirx) + abs(diry))
        d_total = (dx - cx) * dirx + (dy - cy) * diry

        def _exit_dist(pr):
            ux, uy, uz = math.cos(pr) * dirx, math.cos(pr) * diry, math.sin(pr)
            ts = []
            if abs(ux) > 1e-9:
                ts.append(hx / abs(ux))
            if abs(uy) > 1e-9:
                ts.append(hy / abs(uy))
            if uz > 1e-9:
                ts.append(hz / uz)
            return min(ts) if ts else 0.0

        auto_pitch = pitch is None
        chosen = None
        if auto_pitch:
            if setback > 0.0 and d_total - setback - hull_r <= 0.0:
                raise ValueError('jumppad setback places the ledge edge inside the pad footprint')
            for deg10 in range(650, 886):
                pr_c = math.radians(deg10 / 10.0)
                s_exit = _exit_dist(pr_c)
                x_e = cx + s_exit * math.cos(pr_c) * dirx
                y_e = cy + s_exit * math.cos(pr_c) * diry
                z_e = z + s_exit * math.sin(pr_c)
                d_rem = (dx - x_e) * dirx + (dy - y_e) * diry
                dz_rem = dz - z_e
                if d_rem <= 0.0:
                    continue
                tan_t = math.tan(pr_c)
                drop = d_rem * tan_t - dz_rem
                if drop <= 0.0 or d_rem * tan_t <= 2.0 * dz_rem:
                    continue
                h_apex = max(dz_rem, 0.0) + 48.0
                if (d_rem * tan_t) ** 2 / (4.0 * drop) < h_apex - 1e-9:
                    continue
                if setback > 0.0:
                    d_edge = d_rem - setback - hull_r
                    if d_edge <= 0.0:
                        continue
                    r_edge = d_edge / d_rem
                    z_edge = z_e + r_edge * (1.0 - r_edge) * d_rem * tan_t + (r_edge * r_edge) * dz_rem
                    if z_edge < dz + edge_margin - 1e-6:
                        continue
                chosen = -deg10 / 10.0 + 0.0
                break
            pitch = chosen if chosen is not None else -88.5
        else:
            pitch = float(pitch)
            if not math.isfinite(pitch) or not (-90.0 < pitch < 0.0):
                raise ValueError(f'jumppad pitch must be in (-90, 0) (negative = up), got {pitch}')
            pitch = round(pitch, 1) + 0.0

        pr = math.radians(-pitch)
        s_exit = _exit_dist(pr)
        x_e = cx + s_exit * math.cos(pr) * dirx
        y_e = cy + s_exit * math.cos(pr) * diry
        z_e = z + s_exit * math.sin(pr)
        d_rem = (dx - x_e) * dirx + (dy - y_e) * diry
        dz_rem = dz - z_e
        if d_rem <= 0:
            raise ValueError('jumppad destination lies inside the trigger exit footprint')
        tan_t = math.tan(pr)
        drop = d_rem * tan_t - dz_rem
        if drop <= 0 or d_rem * tan_t <= 2.0 * dz_rem:
            if auto_pitch:
                raise ValueError(
                    f'jumppad auto-solver found no pitch in [-65, -88.5] to land descending at '
                    f'({dx}, {dy}, {dz}); move the pad back or lower the destination'
                )
            min_deg = math.degrees(math.atan2(max(2.0 * dz_rem, dz_rem), d_rem))
            raise ValueError(
                f'jumppad pitch {pitch:g} is too shallow to land descending at ({dx}, {dy}, {dz}); '
                f'need pitch steeper than -{min_deg:.1f}'
            )
        if setback > 0.0:
            d_edge = d_rem - setback - hull_r
            if d_edge <= 0.0:
                if auto_pitch:
                    raise ValueError(
                        f'jumppad auto-solver found no pitch in [-65, -88.5] exiting before the ledge edge '
                        f'(setback={setback:g}); reduce setback or move the pad back'
                    )
                raise ValueError(
                    f'jumppad pitch {pitch:g} exits trigger past the ledge edge (setback={setback:g}); '
                    f'use a steeper pitch or smaller setback'
                )
            r_edge = d_edge / d_rem
            z_edge = z_e + r_edge * (1.0 - r_edge) * d_rem * tan_t + (r_edge * r_edge) * dz_rem
            if z_edge < dz + edge_margin - 1e-6:
                if auto_pitch:
                    raise ValueError(
                        f'jumppad auto-solver found no pitch in [-65, -88.5] that clears the ledge lip '
                        f'at setback={setback:g} (feet z={z_edge:.1f} < {dz + edge_margin:g} with '
                        f'{edge_margin:g}u margin); reduce setback or move the pad back'
                    )
                min_edge_tan = ((1.0 + r_edge) * dz_rem + edge_margin / (1.0 - r_edge)) / (r_edge * d_rem)
                min_edge_deg = math.degrees(math.atan(min_edge_tan))
                raise ValueError(
                    f'jumppad pitch {pitch:g} clips ledge face at setback={setback:g} '
                    f'(feet z={z_edge:.1f} < {dz + edge_margin:g} with {edge_margin:g}u margin); '
                    f'need pitch steeper than -{min_edge_deg:.1f}'
                )
        if auto_pitch and chosen is None:
            raise ValueError(
                f'jumppad auto-solver found no pitch in [-65, -88.5] with 48u apex clearance at '
                f'({dx}, {dy}, {dz}); move the pad back or lower the destination'
            )
        launch_speed = (d_rem / math.cos(pr)) * math.sqrt(800.0 / (2.0 * drop))

    ux, uy, uz = math.cos(pr) * dirx, math.cos(pr) * diry, math.sin(pr)
    if launch_speed * max(abs(ux), abs(uy), abs(uz)) > 2000.0:
        label = 'speed' if speed is not None else 'computed speed'
        raise ValueError(
            f'jumppad {label} {launch_speed:.0f} u/s exceeds QuakeWorld sv_maxvelocity (2000 u/s)'
        )

    push_speed = max(0.1, round(launch_speed / 10.0, 1))
    if push_speed == int(push_speed):
        push_speed = int(push_speed)
    return push_speed, pitch, yaw


def jumppad(r, z, dx, dy, dz, speed=None, pitch=None, yaw=None, sym=True, setback=0,
            push_once=False, spawnflags=0):
    """trigger_push REPLACES velocity while touched, so the push is angled (pitch about -60..-80):
    it carries you forward as well as up. Pad block top at z. Works identically in Q1 and Q2
    (g_trigger.c:595, velocity = movedir * speed * 10; push_once=True sets PUSH_ONCE=1).

    `speed` is launch speed in u/s (written to trigger_push as speed / 10, since id QC, KTX, and
    Q2 g_trigger.c multiply the entity `speed` key by 10). Omit `speed` (None) to compute it
    automatically from the destination (dx, dy, dz) and pitch (and omit `pitch`/`yaw` to compute
    those too). The solver assumes the destination is near the target ledge edge; pass `setback`
    (distance from (dx, dy) back toward the pad to the ledge lip) when aiming onto a recessed
    ledge, and verify the compiled trajectory with vprofile.py --check."""
    pflags = _int_spawnflags(spawnflags) | (Q2_PUSH_ONCE if push_once else 0)
    push_speed, pitch, yaw = _jumppad_params(r, z, dx, dy, dz, speed=speed, pitch=pitch, yaw=yaw, setback=setback)
    fill(r, z - 8, z, 'pad', sym=sym)
    idx0 = len(pushes)
    pushes.append((r, z, dx, dy, dz, push_speed, f'{pitch:g} {yaw:g} 0'))
    if pflags:
        PUSH_META[idx0] = {'spawnflags': pflags}
    if symmetric(sym):
        syaw = round(sym_ang(yaw) % 360.0, 1) % 360.0 + 0.0
        idx1 = len(pushes)
        pushes.append((rot(r), z, *sym_pt(dx, dy), dz, push_speed, f'{pitch:g} {syaw:g} 0'))
        if pflags:
            PUSH_META[idx1] = {'spawnflags': pflags}


def _normalize_push_angles(angles):
    """Parse `angles` for push_volume() into a (pitch, yaw, roll) float triple.

    Accepts a Quake angle scalar (-1 up, -2 down, or horizontal yaw degrees), a 2-/3-sequence
    (pitch, yaw[, roll]), or a whitespace-separated string ('-90 0 0', '-70 90 0', '-1')."""
    if isinstance(angles, bool):
        raise ValueError(f'push_volume angles must not be bool, got {angles!r}')
    if isinstance(angles, (int, float)):
        a = float(angles)
        if not math.isfinite(a):
            raise ValueError(f'push_volume angles must be finite, got {angles!r}')
        if a == -1.0:
            return (-90.0, 0.0, 0.0)
        if a == -2.0:
            return (90.0, 0.0, 0.0)
        return (0.0, a % 360.0, 0.0)
    if isinstance(angles, str):
        toks = angles.split()
        if not toks or len(toks) > 3:
            raise ValueError(f'push_volume angles string must have 1 to 3 numbers, got {angles!r}')
        try:
            vals = [float(t) for t in toks]
        except ValueError as exc:
            raise ValueError(f'push_volume angles must be numeric, got {angles!r}') from exc
        if len(vals) == 1:
            return _normalize_push_angles(vals[0])
    elif isinstance(angles, (list, tuple)):
        if len(angles) not in (2, 3) or any(isinstance(v, bool) for v in angles):
            raise ValueError(f'push_volume angles sequence must have 2 or 3 numbers, got {angles!r}')
        try:
            vals = [float(v) for v in angles]
        except (TypeError, ValueError) as exc:
            raise ValueError(f'push_volume angles must be numeric, got {angles!r}') from exc
    else:
        raise ValueError(f'push_volume angles must be a number, string, or (pitch, yaw[, roll]), got {angles!r}')
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f'push_volume angles must be finite, got {angles!r}')
    p = vals[0]
    yw = vals[1]
    rl = vals[2] if len(vals) >= 3 else 0.0
    if p == 0.0 and rl == 0.0 and yw in (-1.0, -2.0):
        return (-90.0, 0.0, 0.0) if yw == -1.0 else (90.0, 0.0, 0.0)
    return (p, yw, rl)


def _format_push_angles(pitch, yaw, roll):
    """Format (pitch, yaw, roll) for trigger_push, normalizing pure east (0, 0, 0) to '0 360 0'
    so Q1/KTX/Q2 InitTrigger always invokes SetMovedir instead of leaving movedir=(0, 0, 0)."""
    p = round(float(pitch), 2) + 0.0
    rl = round(float(roll), 2) + 0.0
    if abs(p) == 90.0 and rl == 0.0:
        yw = 0.0
    else:
        yw = round(float(yaw) % 360.0, 2) % 360.0 + 0.0
        if p == 0.0 and rl == 0.0 and yw == 0.0:
            yw = 360.0
    return f'{p:g} {yw:g} {rl:g}'


def push_volume(rect, z0, z1, angles, speed, dest=None, sym=True, push_once=False, spawnflags=0):
    """General trigger_push volume spanning rect x [z0, z1] with no floor pad.

    Supports tall vertical air-lift shafts (e.g. z0=-64, z1=240, angles=-1 or '-90 0 0'),
    horizontal wind tunnels, and multi-brush chains (vertical shaft + top redirect).
    `speed` is launch speed in u/s (written to trigger_push as speed / 10, matching jumppad()
    and Q1/Q2 `velocity = movedir * speed * 10`). Grounded lifts require vertical velocity
    `vz > 180 u/s` (QW/Q2 PM_CatagorizePosition unground threshold; intentional horizontal pushes
    with `vz == 0` and mid-air chain brushes are unaffected). For horizontal pushes crossing a gap,
    pitch slightly upward (e.g. `(-5, yaw)`) so Q1 (no airborne step-up) and Q2 both clear cleanly.
    Keep `z1` clear of upper/mid drop-off ledges (>= 32u horizontal setback or `z1` below the ledge)
    so `trigger_push_touch` does not zero horizontal velocity and snag walk-offs; prefer setback
    angled `jumppad()`s for open-air single-ledge climbs.
    `angles` accepts a Quake angle scalar (-1 up, -2 down, or yaw degrees), a (pitch, yaw[, roll])
    tuple, or an angles string ('-90 0 0', '-70 90 0'). Pure east (0, 0, 0) is written as '0 360 0'
    so Q1/KTX/Q2 InitTrigger never skips SetMovedir.
    `dest` is the optional intended landing point (dx, dy, dz) verified by vprofile.py --check;
    leave dest=None on lower brushes of a chain and put dest on the final/top brush (or on a
    standalone shaft). Works identically on Q1 and Q2 and in all three symmetry modes."""
    bounds, iz0, iz1 = _trigger_bounds(rect, z0, z1)
    if isinstance(speed, bool):
        raise ValueError(f'push_volume speed must be a positive number (in u/s), got {speed!r}')
    launch_speed = float(speed)
    if not math.isfinite(launch_speed) or launch_speed <= 0.0:
        raise ValueError(f'push_volume speed must be positive (in u/s), got {speed!r}')
    if launch_speed < 150.0:
        raise ValueError(
            f'push_volume speed {launch_speed:g} is below 150 u/s and looks like a raw trigger_push key; '
            f'pass launch speed in u/s (e.g. {launch_speed * 10:g})'
        )
    push_speed = round(launch_speed / 10.0, 2)
    if push_speed == int(push_speed):
        push_speed = int(push_speed)
    pitch, yaw, roll = _normalize_push_angles(angles)
    vz_comp = math.sin(math.radians(-pitch)) * launch_speed
    if 1e-6 < vz_comp <= 180.0:
        print(
            f'note: push_volume({bounds}, z={iz0}..{iz1}, angles={angles!r}, speed={launch_speed:g}) '
            f'has vz={vz_comp:.1f} u/s <= 180 u/s — QW/Q2 PM_CatagorizePosition keeps grounded players '
            f'on the floor unless vz > 180 u/s (ok only for mid-air chain entries)',
            file=sys.stderr,
        )
    pflags = _int_spawnflags(spawnflags) | (Q2_PUSH_ONCE if push_once else 0)
    dst0 = None
    if dest is not None:
        if not isinstance(dest, (list, tuple)) or len(dest) != 3:
            raise ValueError(f'push_volume dest must be a (dx, dy, dz) 3-tuple, got {dest!r}')
        dst0 = [_num_val(dest[0]), _num_val(dest[1]), _num_val(dest[2])]

    copies = [(bounds, _format_push_angles(pitch, yaw, roll), dst0)]
    if symmetric(sym):
        syaw = 0.0 if (abs(pitch) == 90.0 and roll == 0.0) else sym_ang(yaw)
        sdst = ([_num_val(sym_pt(dst0[0], dst0[1])[0]),
                 _num_val(sym_pt(dst0[0], dst0[1])[1]),
                 dst0[2]] if dst0 is not None else None)
        copies.append((rot(bounds), _format_push_angles(pitch, syaw, roll), sdst))

    for rr, ang_str, dst in copies:
        keys = {'angles': ang_str, 'speed': push_speed}
        if pflags:
            keys['spawnflags'] = pflags
        entry = dict(classname='trigger_push', rect=rr, z0=iz0, z1=iz1, keys=keys)
        if dst is not None:
            entry['dest'] = dst
            entry['simulate'] = True
        TRIGGERS.append(entry)


stair_feet = []     # (rect, z): the strip in front of each stair's bottom step must be open floor
STAIRS = []         # (rect, axis, z_from, z_to, rev, run): flights recorded by stairs()


def terrace(r, h, side, z0=0, sym=True):
    """Broad wall-to-wall steps down from the edge `side` of a platform r of height h to floor z0
    (walk up from anywhere along that edge)."""
    if symmetric(sym):
        terrace(rot(r), h, SIDE_ROT[side], z0, sym=False)
    for cc in range(1, (h - z0) // 16):
        s = 16 * cc
        rr = {'-x': (r[0] - s, r[1], r[0] - s + 16, r[3]), '+x': (r[2] + s - 16, r[1], r[2] + s, r[3]),
              '-y': (r[0], r[1] - s, r[2], r[1] - s + 16), '+y': (r[0], r[3] + s - 16, r[2], r[3] + s)}[side]
        fill(rr, BOT, h - s - 16, None, sym=False)
        fill(rr, h - s - 16, h - s, 'flank', sym=False)
    e = 16 * ((h - z0) // 16 - 1)
    stair_feet.append(({'-x': (r[0] - e - 32, r[1], r[0] - e, r[3]), '+x': (r[2] + e, r[1], r[2] + e + 32, r[3]),
                        '-y': (r[0], r[1] - e - 32, r[2], r[1] - e), '+y': (r[0], r[3] + e, r[2], r[3] + e + 32)}[side], z0))


def pyramid(r, h, sides, z0=0, sym=True):
    """Broad steps down from a raised block on several sides; corners wrap, so each level
    is one continuous L-shaped step (walk up from anywhere along those sides)."""
    if symmetric(sym):
        pyramid(rot(r), h, tuple(SIDE_ROT[s] for s in sides), z0, sym=False)
    n = (h - z0) // 16
    x0, y0, x1, y1 = r
    ext = 16 * (n - 1)
    X0, X1 = x0 - (ext if '-x' in sides else 0), x1 + (ext if '+x' in sides else 0)
    Y0, Y1 = y0 - (ext if '-y' in sides else 0), y1 + (ext if '+y' in sides else 0)
    for sd in sides:
        stair_feet.append(({'-x': (X0 - 32, Y0, X0, Y1), '+x': (X1, Y0, X1 + 32, Y1),
                            '-y': (X0, Y0 - 32, X1, Y0), '+y': (X0, Y1, X1, Y1 + 32)}[sd], z0))
    for x in range(X0, X1, 16):
        for y in range(Y0, Y1, 16):
            dx = (x0 - x) // 16 if x < x0 else ((x - x1) // 16 + 1 if x >= x1 else 0)
            dy = (y0 - y) // 16 if y < y0 else ((y - y1) // 16 + 1 if y >= y1 else 0)
            d = max(dx, dy)
            if d == 0 or h - 16 * d <= z0:
                continue
            hh = h - 16 * d
            fill((x, y, x + 16, y + 16), BOT, hh - 16, None, sym=False)
            fill((x, y, x + 16, y + 16), hh - 16, hh, 'flank', sym=False)

pipes = []         # (x0, y0, z0, x1, y1, z1) non-solid pipe runs: the lamp placer keeps clear of them


# --- teams (CTF / TDM bases) ----------------------------------------------------------------
team_spawns = []   # (x, y, floor_z, angle, team)


def team_spawn(x, y, z, angle, team=2, sym=True):
    """Base start spawn (KTX CTF: info_player_team1 / team2). With symmetry, write team 2's and
    the copy becomes team 1's."""
    team_spawns.append((x, y, z, angle, team))
    if symmetric(sym):
        team_spawns.append((*sym_pt(x, y), z, sym_ang(angle), 3 - team))


def carve_pair(r, z0, z1, th, th_copy, **kw):
    """carve() with a different theme on the symmetric copy (e.g. 'blue' here, 'red' there).
    Records the bidirectional pairing in TEAM_PAIR so subsequent symmetric carve(), arch_door(),
    tele_recess(), tele_pair(), and rotunda() calls automatically substitute the paired theme on the copy half."""
    if th != th_copy:
        TEAM_PAIR[th] = th_copy
        TEAM_PAIR[th_copy] = th
    carve(r, z0, z1, th, sym=False, **kw)
    if SYM != 'none':
        carve(rot(r), z0, z1, th_copy, sym=False, **kw)


perches = []       # (rect, floor z): hook-only ledges


def perch(r, z, depth=16, sym=True):
    """A slab ledge high on a wall, floor at z, air underneath: reached with the grappling hook
    (or a rocket jump). Stock it with ammo, not armour."""
    fill(r, z - depth, z, 'perch', sym=sym)
    for rr in _both(r, sym):
        perches.append((rr, z))


# --- sky, inlays ------------------------------------------------------------------------------
FLOOR_DECALS = []   # (x0, y0, x1, y1, z, texture[, seamless]): floor tops at z over the rect take this texture,
CEIL_DECALS = []    # anchored to the rect's own corner (a medallion, a rose, a dome painting)
FLOOR_OFFSET = {}   # texture -> (s, t) offsets: centre a floor pattern on its room (see GUIDE)


def inlay(r, z, tex, ceiling=False, sym=True, seamless=False):
    """Floor (or ceiling) inlay: the surface at height z over rect r gets texture tex, starting at
    the rect's corner - so a 128 medallion fits a 128 plinth exactly. The rect's edges may sit
    off the 16-unit grid: the brushes it partly covers are cut at its edges. A crate, stand or
    pad takes the inlay only when the rect covers it wholly. Set seamless=True for plain repeating
    floor/ceiling textures so texcheck.py skips panel-tile-fraction on this inlay."""
    if not isinstance(seamless, bool):
        raise ValueError(f'seamless must be bool, got {seamless!r}')
    for rr in _both(r, sym):
        assert all(float(v).is_integer() for v in rr), rr   # brush_text() writes %d plane points
        entry = (*rr, z, tex, True) if seamless else (*rr, z, tex)
        (CEIL_DECALS if ceiling else FLOOR_DECALS).append(entry)


def oculus(r, z, sym=True):
    """Make the ceiling over r (whose underside is at z) sky - texture only, same solid.
    In CTF remember the grappling hook sticks to sky."""
    for rr in _both(r, sym):
        for i, j in cells(rr):
            for sg in cols[i][j]:
                if sg[0] == z:
                    sg[2] = 'sky'


# --- light strips that follow stairs -------------------------------------------------------
STRIP_RAMPS = []     # (rect, lo, hi, offset): strip at floor + offset, clamped to [lo, hi]
STRIP_RAMPS_POS = [] # (rect, axis, start, z0, lo, hi, sign): strip by position along an axis


def strip_ramp(r, lo, hi, off, sym=True):
    """Over r, the light strip sits at (floor + off), clamped to [lo, hi]: it runs level with the
    lower room's strip, climbs step by step with the stairs, and levels off at the upper room's.
    Pick off so it meets BOTH rooms' strips exactly at every corner (see GUIDE gotchas).
    Explicit strip_ramp / strip_ramp_pos / carve(..., strip=...) overrides take precedence over
    the room's wall grammar preset."""
    for rr in _both(r, sym):
        STRIP_RAMPS.append((rr, lo, hi, off))


def strip_ramp_pos(r, axis, start, z0, lo, hi, sign=1, sym=True):
    """Over r, the strip climbs 16 per 32 units along +axis (sign=1) or -axis (sign=-1) from z0 at
    coordinate `start`, clamped to [lo, hi] - by POSITION, not by the floor under it. Lets the
    climb begin before the stairs, so it can reach a corner that sits part-way up them."""
    for k, rr in enumerate(_both(r, sym)):
        if k == 0:
            STRIP_RAMPS_POS.append((rr, axis, start, z0, lo, hi, sign))
        else:                             # the copy: the axis is flipped where the symmetry flips it
            flip = SYM == 'rotate' or axis == 'x'
            STRIP_RAMPS_POS.append((rr, axis, -start if flip else start, z0, lo, hi, -sign if flip else sign))


def strip_z(th, f, p=None, q=None):
    """Light-strip height for air of theme th with floor f in cell (p, q)."""
    if p is not None:
        x, y = XMIN + p * C + 8, YMIN + q * C + 8
        for (x0, y0, x1, y1), axis, start, z0, lo, hi, sign in STRIP_RAMPS_POS:
            if x0 <= x < x1 and y0 <= y < y1:
                cmin = (XMIN + p * C) if axis == 'x' else (YMIN + q * C)
                t = (cmin - start) if sign > 0 else (start - (cmin + C))
                return min(max(z0 + 16 * (t // 32), lo), hi)
        for (x0, y0, x1, y1), lo, hi, off in STRIP_RAMPS:
            if x0 <= x < x1 and y0 <= y < y1:
                return min(max(f + off, lo), hi)
    return STRIPE_Z.get(th, 10 ** 6)


# =========================================================================
# v3: TEAM HALVES - lights and lamps by half (ctf_strata)
# =========================================================================
def side_of(th):
    """'b' or 'r': which team's half a theme is in (split_halves() gives copy-half rooms a '_r')."""
    return 'r' if th == 'red' or th.endswith('_r') else 'b'


def split_halves(themes):
    """Every shared theme gets a twin for the copy half ('lower' -> 'lower_r', cells with x < 0), so
    textures() / fixture_tex() / light_color() can colour strips and lamps by team half: wherever you
    stand, the lights say whose half it is. Call once, at the end of the layout. In textures(), strip
    the suffix to find the material (th[:-2]) and use side_of(th) for the team colour."""
    for i in range(NX):
        if XMIN + i * C + C / 2 >= 0:
            continue
        for j in range(NY):
            if theme[i][j] in themes:
                theme[i][j] += '_r'
            if (i, j) in rooms:
                rooms[(i, j)] = [(z0, z1, th + '_r' if th in themes else th, d) for z0, z1, th, d in rooms[(i, j)]]
    for d in (ZONE_FLOOR, STRIPE_Z, AUTO_STRIPE_Z, TRIM_Z, SPLIT_Z, GLASS_Z, ZONE_OF, _AUTO_ZONES, ZONE_GRAMMAR):
        for th in themes:
            if th in d:
                d[th + '_r'] = d[th]
    for s in (EXPLICIT_STRIP, PRIMARY_FLOOR):
        for th in themes:
            if th in s:
                s.add(th + '_r')


# =========================================================================
# v3: RAMPS - true slopes, not steps
# =========================================================================
RAMPS = []          # (rect, axis, sign, z0, z1, bands): floor rises z0 -> z1 along sign*axis
RAMP_TEX = {}       # (rect, axis, sign, z0, z1) -> optional walking-surface texture override


def ramp(r, axis, z0, z1, rev=False, bands=True, sym=True, tex=None):
    """A real slope: the floor over rect r rises from z0 at its low end to z1 at its high end, along
    +axis ('x' or 'y'; rev=True: along -axis). Ramps keep a player's speed where stairs bump it, and
    let them ramp-jump; QW maps are full of them. Walkable up to 45 degrees (rise <= run); 15-35
    plays best. The floor under r should already be at z0 (the ramp sits on it).
    The grid gets a stepped stand-in for the checks (mat 'ramp', never written as brushes); the .map
    gets one wedge brush. bands=True: where a wall runs along a side of the ramp, its kickplate and
    light strip are drawn on a slope (illusionary overlays) from the low room's bands to the high
    room's, and that wall's own flat bands are left off over the ramp's length.
    Pass tex= for a dedicated ramp tread texture when room floors use large geometric motifs."""
    run = (r[2] - r[0]) if axis == 'x' else (r[3] - r[1])
    assert 0 < z1 - z0 <= run, f'ramp {r}: rise {z1 - z0} over run {run} is steeper than 45 degrees'
    copies = [(r, -1 if rev else 1)]
    if symmetric(sym):
        flip = SYM == 'rotate' or axis == 'x'
        copies.append((rot(r), (1 if rev else -1) if flip else (-1 if rev else 1)))
    for rr, sg in copies:
        RAMPS.append((rr, axis, sg, z0, z1, bands))
        if tex is not None:
            RAMP_TEX[(rr, axis, sg, z0, z1)] = tex
        lo_edge = (rr[0] if sg > 0 else rr[2]) if axis == 'x' else (rr[1] if sg > 0 else rr[3])
        ft = ((lo_edge - 32, rr[1], lo_edge, rr[3]) if sg > 0 else (lo_edge, rr[1], lo_edge + 32, rr[3])) if axis == 'x' \
            else ((rr[0], lo_edge - 32, rr[2], lo_edge) if sg > 0 else (rr[0], lo_edge, rr[2], lo_edge + 32))
        stair_feet.append((ft, z0))
        for i, j in cells(rr):
            c0 = (XMIN + i * C) if axis == 'x' else (YMIN + j * C)           # cell's low corner on the axis
            d = (c0 - rr[0]) if (axis == 'x' and sg > 0) else (rr[2] - c0 - C) if axis == 'x' else \
                (c0 - rr[1]) if sg > 0 else (rr[3] - c0 - C)
            h = z0 + (z1 - z0) * d / run                                       # slope height at the cell's low edge
            h = int(h)
            if h > z0:
                col = _subtract(cols[i][j], z0, h)
                col.append([z0, h, 'ramp'])
                col.sort()
                cols[i][j] = col


# =========================================================================
# v3: PRISMS - angled walls, chamfered corners, many-sided pillars
# =========================================================================
PRISMS = []         # (points, z0, z1, kind)


def _overlaps(pts, x0, y0, x1, y1, eps=0.5):
    """Does the convex polygon pts (counter-clockwise) overlap the box by more than eps? (separating axes)"""
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    if max(xs) <= x0 + eps or min(xs) >= x1 - eps or max(ys) <= y0 + eps or min(ys) >= y1 - eps:
        return False
    for k in range(len(pts)):
        ax, ay = pts[k]
        bx, by = pts[(k + 1) % len(pts)]
        nx, ny = by - ay, -(bx - ax)                      # outward normal of a CCW edge
        L = math.hypot(nx, ny)
        if min(nx * (cx - ax) + ny * (cy - ay) for cx in (x0, x1) for cy in (y0, y1)) >= eps * L:
            return False
    return True


def _inside(pts, x, y, eps=0.01):
    """Point inside (or on) a convex CCW polygon."""
    n = len(pts)
    for k in range(n):
        (ax, ay), (bx, by) = pts[k], pts[(k + 1) % n]
        if (bx - ax) * (y - ay) - (by - ay) * (x - ax) < -eps:
            return False
    return True


def _add_prism(pts, z0, z1, kind=None, sym=True, meta=None):
    """Internal prism helper storing exact 4-tuple in PRISMS and parallel metadata in PRISM_META."""
    pts = [tuple(p) for p in pts]
    area = sum(pts[k][0] * pts[(k + 1) % len(pts)][1] - pts[(k + 1) % len(pts)][0] * pts[k][1] for k in range(len(pts)))
    assert area > 0, f'prism {pts}: points must be counter-clockwise'
    m0 = dict(meta or {})
    copies = [(pts, m0)]
    if symmetric(sym):
        assert not m0.get('edge_uvs'), 'edge_uvs callers must emit symmetric copies explicitly'
        q = [sym_pt(x, y) for x, y in pts]
        m1 = dict(m0)
        if m1.get('group') is not None:
            m1['group'] = _next_group()
        copies.append((q if SYM == 'rotate' else q[::-1], m1))
    for P, mp in copies:
        PRISMS.append((P, z0, z1, kind))
        PRISM_META.append(mp)
        xs, ys = [p[0] for p in P], [p[1] for p in P]
        for i in range(max(0, int((min(xs) - XMIN) // C)), min(NX, int((max(xs) - XMIN) // C) + 1)):
            for j in range(max(0, int((min(ys) - YMIN) // C)), min(NY, int((max(ys) - YMIN) // C) + 1)):
                x, y = XMIN + i * C, YMIN + j * C
                if kind not in (None, 'ledge') and all(_inside(P, x + a, y + b) for a in (0, C) for b in (0, C)):
                    m = kind
                elif _overlaps(P, x, y, x + C, y + C):
                    m = 'diag'           # v3.1: any overlap, not just the centre: the checks must never
                                         # see a gap wider than it is (a 24-unit gap read as 32 in concept C)
                else:
                    continue
                # only the AIR in [z0, z1] becomes the stand-in: solid already there (the floor under
                # a prism that starts below it) stays and is written, or a cell only partly under the
                # prism would leave a hole down to the void
                _fill_air(i, j, z0, z1, m)


def prism(points, z0, z1, kind=None, sym=True, wrap_u=False, fit_u=False, u_period=None):
    """Solid vertical prism on a convex footprint (points counter-clockwise, seen from above): a
    diagonal wall, a chamfered corner, an octagonal pillar, a wedge. kind None: each face is banded
    like the room it looks into (kickplate, strip, cornice), with its texture running along the angled
    face (Valve 220 axes, so nothing stretches); other kinds ('pillar', ...) take that kind's textures.
    wrap_u=True wraps U continuously around consecutive faces instead of resetting at each vertex;
    fit_u=True gently scales U so a closed perimeter lands on an integer multiple of u_period.
    The grid gets a stand-in for the checks: in every cell the prism overlaps, the air in [z0, z1]
    becomes mat 'diag' (solid to the checks, never written - the prism brush covers it; no lamp or
    band lands on a face hidden inside the prism). Named kinds keep their mat on cells wholly inside.
    Solid already in the cell stays, so a prism may start below the floor (z0 = BOT) safely.
    Call it AFTER the carves of the space it stands in: a later carve hollows its stand-in again."""
    meta = {'wrap_u': wrap_u, 'fit_u': fit_u, 'u_period': u_period} if (wrap_u or fit_u) else {}
    _add_prism(points, z0, z1, kind=kind, sym=sym, meta=meta)


def chamfer(r, corner, size, z0, z1, sym=True):
    """Cut a room's corner at 45 degrees: a triangular prism with legs `size` along the two walls
    meeting at `corner` ('ne', 'nw', 'se', 'sw') of the carved rect r. Four of them make an octagon."""
    x = r[2] if 'e' in corner else r[0]
    y = r[3] if 'n' in corner else r[1]
    sx = -1 if 'e' in corner else 1
    sy = -1 if 'n' in corner else 1
    tri = [(x, y), (x + sx * size, y), (x, y + sy * size)]
    if sx * sy < 0:
        tri = tri[::-1]
    prism(tri, z0, z1, None, sym)


def diag_wall(x0, y0, x1, y1, thick, z0, z1, sym=True):
    """A straight wall from (x0, y0) to (x1, y1) at any angle, `thick` units thick (centred)."""
    L = math.hypot(x1 - x0, y1 - y0)
    nx, ny = -(y1 - y0) / L * thick / 2, (x1 - x0) / L * thick / 2
    quad = [(x0 - nx, y0 - ny), (x1 - nx, y1 - ny), (x1 + nx, y1 + ny), (x0 + nx, y0 + ny)]
    prism([(round(a, 2), round(b, 2)) for a, b in quad], z0, z1, None, sym)


# =========================================================================
# NON-BOX ARCHITECTURE: sloped/vaulted ceilings, arches/trusses/buttresses,
# curved walls/rotundas/cylinders, diagonal ramps
# =========================================================================
def _add_sloped_ceil_one(rr, axis, sg, z_lo, z_hi, top_z, tex, v_base):
    """Register one ceiling wedge (no sym copy) and populate its conservative 'ceil_slope' grid stand-in."""
    x0, y0, x1, y1 = rr
    run = (x1 - x0) if axis == 'x' else (y1 - y0)
    assert run > 0.01 and top_z > z_lo + 0.01 and z_hi >= z_lo - 1e-6 and top_z >= z_hi - 1e-6, (
        f'sloped_ceil {rr}: invalid bounds z_lo={z_lo}, z_hi={z_hi}, top_z={top_z}'
    )
    SLOPED_CEILS.append((rr, axis, sg, z_lo, z_hi, top_z, tex, v_base))
    u0, u1 = (x0, x1) if axis == 'x' else (y0, y1)
    i0 = max(0, int(math.floor((x0 - XMIN) / C)))
    i1 = min(NX, int(math.ceil((x1 - XMIN) / C)))
    j0 = max(0, int(math.floor((y0 - YMIN) / C)))
    j1 = min(NY, int(math.ceil((y1 - YMIN) / C)))
    for i in range(i0, i1):
        cx0, cx1 = XMIN + i * C, XMIN + (i + 1) * C
        if cx1 <= x0 + 1e-6 or cx0 >= x1 - 1e-6:
            continue
        for j in range(j0, j1):
            cy0, cy1 = YMIN + j * C, YMIN + (j + 1) * C
            if cy1 <= y0 + 1e-6 or cy0 >= y1 - 1e-6:
                continue
            ov0 = max(u0, cx0 if axis == 'x' else cy0)
            ov1 = min(u1, cx1 if axis == 'x' else cy1)
            if ov1 <= ov0 + 1e-6:
                continue
            if sg > 0:
                z_min = z_lo + (z_hi - z_lo) * (ov0 - u0) / run
            else:
                z_min = z_lo + (z_hi - z_lo) * (u1 - ov1) / run
            z_bot_cell = int(math.floor(z_min))
            z_top_cell = int(math.ceil(top_z))
            if z_bot_cell < z_top_cell:
                _fill_air(i, j, z_bot_cell, z_top_cell, 'ceil_slope')


def sloped_ceil(r, axis, z_lo, z_hi, rev=False, top_z=None, tex=None, sym=True):
    """Sloped ceiling wedge or slanted overhang over rect r: underside rises linearly from z_lo
    to z_hi along +axis ('x' or 'y'; rev=True: along -axis), solid up to top_z (default z_hi).
    Carve the room up to top_z first so the grid shell seals the void leak-free. Call before
    room_lamps() so ceiling lamps hang cleanly beneath the slope without clipping."""
    tz = z_hi if top_z is None else top_z
    sg = -1 if rev else 1
    _add_sloped_ceil_one(r, axis, sg, z_lo, z_hi, tz, tex, 0.0)
    if symmetric(sym):
        _add_sloped_ceil_one(rot(r), axis, _sym_axis_sign(axis, sg), z_lo, z_hi, tz, tex, 0.0)


def gable_ceil(r, axis, z_eave, z_ridge, ridge=None, top_z=None, tex=None, sym=True):
    """Pitched gable ceiling over rect r: slopes rise across `axis` ('x' or 'y') from z_eave at
    both side walls to z_ridge at `ridge` (default midpoint of r along axis). Carve the room up
    to top_z (default z_ridge) first, and call before room_lamps()."""
    x0, y0, x1, y1 = r
    u0, u1 = (x0, x1) if axis == 'x' else (y0, y1)
    mid = (u0 + u1) / 2 if ridge is None else ridge
    assert u0 < mid < u1, f'gable_ceil {r}: ridge {mid} must lie strictly inside ({u0}, {u1})'
    tz = z_ridge if top_z is None else top_z
    if axis == 'x':
        r_lo, r_hi = (x0, y0, mid, y1), (mid, y0, x1, y1)
    else:
        r_lo, r_hi = (x0, y0, x1, mid), (x0, mid, x1, y1)
    sloped_ceil(r_lo, axis, z_eave, z_ridge, rev=False, top_z=tz, tex=tex, sym=sym)
    sloped_ceil(r_hi, axis, z_eave, z_ridge, rev=True, top_z=tz, tex=tex, sym=sym)


def _emit_barrel_vault_one(rr, axis, z_spring, z_crown, segs, top_z, tex):
    x0, y0, x1, y1 = rr
    u0, u1 = (x0, x1) if axis == 'x' else (y0, y1)
    mid = (u0 + u1) / 2.0
    half = (u1 - u0) / 2.0
    h_arch = z_crown - z_spring
    pts = []
    for k in range(segs + 1):
        ang = math.pi * (1.0 - k / segs)
        uk = u0 if k == 0 else (u1 if k == segs else round(mid + half * math.cos(ang), 2))
        zk = z_spring if k in (0, segs) else round(z_spring + h_arch * math.sin(ang), 2)
        pts.append((uk, zk))
    arc = 0.0
    for k in range(segs):
        ua, za = pts[k]
        ub, zb = pts[k + 1]
        seg_r = (ua, y0, ub, y1) if axis == 'x' else (x0, ua, x1, ub)
        L = math.hypot(ub - ua, zb - za)
        if zb >= za:
            _add_sloped_ceil_one(seg_r, axis, 1, za, zb, top_z, tex, arc)
        else:
            # Descending facet: slope rises along -axis from zb (at ub) to za (at ua);
            # _out.py runs V continuously along +axis starting at v_base = arc at ua.
            _add_sloped_ceil_one(seg_r, axis, -1, zb, za, top_z, tex, arc)
        arc += L


def barrel_vault(r, axis, z_spring, z_crown, segs=6, top_z=None, tex=None, sym=True):
    """Segmented arched barrel vault over rect r spanning across `axis` ('x' or 'y'), springing
    from z_spring at both walls up to z_crown at the centre (segs >= 2 flat facets with continuous
    Valve 220 UV wrapping across the arch). Carve the room up to top_z (default z_crown) first."""
    assert segs >= 2 and z_crown > z_spring, f'barrel_vault {r}: need segs >= 2 and z_crown > z_spring'
    tz = z_crown if top_z is None else top_z
    _emit_barrel_vault_one(r, axis, z_spring, z_crown, segs, tz, tex)
    if symmetric(sym):
        _emit_barrel_vault_one(rot(r), axis, z_spring, z_crown, segs, tz, tex)


def _arch_trim_floor_protrusions(rr, axis, z_spring, z_crown, segs, depth, width):
    """Return {floor_z: max_protrusion} for already-carved walkable floors that an arch trim ring
    protrudes above (keep in sync with template/_out.py ARCH_TRIMS and qmap/check.py:check_arch_trims)."""
    x0, y0, x1, y1 = rr
    u0, u1 = (x0, x1) if axis == 'x' else (y0, y1)
    v0, v1 = (y0, y1) if axis == 'x' else (x0, x1)
    mid = (u0 + u1) / 2.0
    half = (u1 - u0) / 2.0
    h_arch = z_crown - z_spring
    in_pts = [
        (mid + half * math.cos(math.pi * (1.0 - k / segs)),
         z_spring + h_arch * math.sin(math.pi * (1.0 - k / segs)))
        for k in range(segs + 1)
    ]
    hits = {}
    for va, vb in ((v0 - depth, v0), (v1, v1 + depth)):
        for k in range(segs):
            ua, za = in_pts[k]
            ub, zb = in_pts[k + 1]
            du, dz = ub - ua, zb - za
            L = math.hypot(du, dz)
            if L < 1e-3:
                continue
            out_u, out_z = -dz / L, du / L
            us = (ua, ub, ua + out_u * width, ub + out_u * width)
            zs = (za, zb, za + out_z * width, zb + out_z * width)
            ulo, uhi = min(us), max(us)
            zhi = max(zs)
            bx0, by0, bx1, by1 = (ulo, va, uhi, vb) if axis == 'x' else (va, ulo, vb, uhi)
            gi0 = max(0, math.floor((bx0 - XMIN + 1e-6) / C))
            gi1 = min(NX, math.ceil((bx1 - XMIN - 1e-6) / C))
            gj0 = max(0, math.floor((by0 - YMIN + 1e-6) / C))
            gj1 = min(NY, math.ceil((by1 - YMIN - 1e-6) / C))
            for gi in range(gi0, gi1):
                for gj in range(gj0, gj1):
                    segs_col = sorted((a, b) for a, b, _m in cols[gi][gj])
                    cur = BOT
                    air_spans = []
                    for a, b in segs_col:
                        if a > cur:
                            air_spans.append((cur, a))
                        if b > cur:
                            cur = b
                    if cur < TOP:
                        air_spans.append((cur, TOP))
                    for af, ac in air_spans:
                        if ac - af > 56 and z_spring - 0.01 <= af < zhi - 0.01:
                            if any(b == af and m not in ('sky', 'lamp') for _a, b, m in cols[gi][gj]):
                                prot = zhi - af
                                if prot > hits.get(af, 0.0):
                                    hits[af] = prot
    return hits


def arch_door(r, axis, z0, z1, th, arch_h=None, segs=6, trim=False, tex=None, sym=True):
    """Arched doorway over rect r from floor z0 to crown z1, arch spanning across `axis` ('x' or
    'y'; walk-through direction is perpendicular to axis). Carves the opening (door=True) and
    fills the upper spandrels with solid convex vault wedges, keeping jamb spring height > z0 + 56
    so players never snag (exact 56u compiles solid in qbsp hull 1). trim=True adds thin non-solid
    (func_detail_illusionary) arch ring trim extending 10u above z1 on both doorway faces (v4.1
    bounded decorative collision policy); emits a stderr note if an already-carved walkable floor
    above z_spring is protruded by the trim (check.py is authoritative regardless of call order)."""
    span = (r[2] - r[0]) if axis == 'x' else (r[3] - r[1])
    if arch_h is None:
        arch_h = min(span // 2, max(16, (z1 - z0) - 80))
    z_spring = z1 - arch_h
    assert arch_h > 0 and z_spring > z0 + 56, (
        f'arch_door {r}: spring height {z_spring} <= z0 + 56 ({z0 + 56}); raise z1 or lower arch_h'
    )
    carve(r, z0, z1, th, sym=sym, door=True, nocap=True, noarch=True)
    barrel_vault(r, axis, z_spring, z1, segs=segs, top_z=z1, tex=tex, sym=sym)
    if trim:
        trim_depth, trim_width = 4, 10
        for rr in _both(r, sym):
            ARCH_TRIMS.append((rr, axis, z_spring, z1, segs, trim_depth, trim_width, EDGE_TEX))
            protrusions = _arch_trim_floor_protrusions(rr, axis, z_spring, z1, segs, trim_depth, trim_width)
            if protrusions:
                peak_z = max(fl + p for fl, p in protrusions.items())
                desc = ', '.join(f'z={fl:g} (+{p:.1f}u)' for fl, p in sorted(protrusions.items()))
                print(
                    f'note: arch_door({rr}, axis={axis!r}, z1={z1}, trim=True) ring reaches '
                    f'z={peak_z:.1f} (up to {z1 + trim_width:g}) and protrudes above walkable floor '
                    f'{desc} (lower z1 or pass trim=False)',
                    file=sys.stderr,
                )
            # Keep wall lamps clear of the arch trim mouths
            if axis == 'x':
                pipes.append((rr[0] - 12, rr[1] - 4, z_spring, rr[2] + 12, rr[3] + 4, z1 + 12))
            else:
                pipes.append((rr[0] - 4, rr[1] - 12, z_spring, rr[2] + 4, rr[3] + 12, z1 + 12))


def _floor_below_rect(rr, z_ref):
    """Highest solid floor below z_ref across rect rr (used for v4.1 overhead solidity policy)."""
    x0, y0, x1, y1 = rr
    i0 = max(0, int(math.floor((x0 - XMIN) / C)))
    i1 = min(NX, int(math.ceil((x1 - XMIN) / C)))
    j0 = max(0, int(math.floor((y0 - YMIN) / C)))
    j1 = min(NY, int(math.ceil((y1 - YMIN) / C)))
    best = BOT
    for i in range(i0, i1):
        for j in range(j0, j1):
            for _a, b, _m in cols[i][j]:
                if b < z_ref and b > best:
                    best = b
    return best


def truss(r, axis, z_bot, z_top=None, beam_h=16, knee=0, tie=True, tex=None, solid=None, sym=True):
    """Overhead ceiling beam or pitched king-post roof truss spanning across `axis` ('x' or 'y')
    over rect r (narrow side = beam thickness). When z_top > z_bot + beam_h, adds pitched rafters
    meeting at the apex (plus a king post when space allows); knee > 0 adds diagonal wall knee
    braces. solid=None follows the bounded decorative policy piecewise: solid (worldspawn) when
    z_bot >= floor + 96 across the tie-beam span and (when knee > 0) z_bot - knee >= floor + 96
    over the two end knee zones [u0, u0 + knee] and [u1 - knee, u1]; non-solid
    (func_detail_illusionary) otherwise."""
    assert axis in ('x', 'y'), f'truss {r}: axis must be "x" or "y", got {axis!r}'
    zt = (z_bot + beam_h) if z_top is None else z_top
    assert zt >= z_bot + beam_h and beam_h >= 4 and knee >= 0, (
        f'truss {r}: need z_top >= z_bot + beam_h ({z_bot + beam_h}), beam_h >= 4, knee >= 0'
    )
    for rr in _both(r, sym):
        x0, y0, x1, y1 = rr
        u0, u1 = (x0, x1) if axis == 'x' else (y0, y1)
        if solid is None:
            fl_span = _floor_below_rect(rr, z_bot)
            is_solid = z_bot >= fl_span + 96
            if is_solid and knee > 0:
                if axis == 'x':
                    k_lo = (x0, y0, min(x1, x0 + knee), y1)
                    k_hi = (max(x0, x1 - knee), y0, x1, y1)
                else:
                    k_lo = (x0, y0, x1, min(y1, y0 + knee))
                    k_hi = (x0, max(y0, y1 - knee), x1, y1)
                fl_knee = max(_floor_below_rect(k_lo, z_bot), _floor_below_rect(k_hi, z_bot))
                is_solid = (z_bot - knee) >= fl_knee + 96
        else:
            is_solid = bool(solid)
        TRUSSES.append((rr, axis, z_bot, zt, beam_h, knee, tie, tex, is_solid))
        pipes.append((x0, y0, z_bot - knee, x1, y1, zt))
        if is_solid:
            i0 = max(0, int(math.floor((x0 - XMIN) / C)))
            i1 = min(NX, int(math.ceil((x1 - XMIN) / C)))
            j0 = max(0, int(math.floor((y0 - YMIN) / C)))
            j1 = min(NY, int(math.ceil((y1 - YMIN) / C)))
            for i in range(i0, i1):
                cx0, cx1 = XMIN + i * C, XMIN + (i + 1) * C
                if cx1 <= x0 + 1e-6 or cx0 >= x1 - 1e-6:
                    continue
                for j in range(j0, j1):
                    cy0, cy1 = YMIN + j * C, YMIN + (j + 1) * C
                    if cy1 <= y0 + 1e-6 or cy0 >= y1 - 1e-6:
                        continue
                    _fill_air(i, j, int(z_bot), int(z_bot + beam_h), 'ceil_slope')
                    if knee > 0:
                        cu0, cu1 = (cx0, cx1) if axis == 'x' else (cy0, cy1)
                        if cu1 > u0 + 1e-6:
                            c_near = max(0.0, cu0 - u0)
                            if c_near < knee - 1e-6:
                                za = int(math.floor(z_bot - knee + c_near))
                                _fill_air(i, j, za, int(z_bot), 'ceil_slope')
                        if cu0 < u1 - 1e-6:
                            c_near = max(0.0, u1 - cu1)
                            if c_near < knee - 1e-6:
                                za = int(math.floor(z_bot - knee + c_near))
                                _fill_air(i, j, za, int(z_bot), 'ceil_slope')


def buttress(r, side, z0, z1, top_depth=0, taper='top', tex=None, solid=True, sym=True):
    """Wall-mounted sloped buttress (taper='top', wide at bottom z0 tapering to top_depth at z1)
    or overhead cantilevered corbel (taper='bottom', wide at top z1 tapering to top_depth at z0)
    projecting inward from wall `side` ('-x', '+x', '-y', '+y') over rect r.
    Set solid=False along tight strafe corridors to emit as func_detail_illusionary (v4.1 policy)."""
    assert side in ('-x', '+x', '-y', '+y') and taper in ('top', 'bottom') and z1 > z0
    depth = (r[2] - r[0]) if side in ('-x', '+x') else (r[3] - r[1])
    assert 0 <= top_depth < depth, f'buttress {r}: top_depth {top_depth} must be in [0, {depth})'
    copies = [(r, side)]
    if symmetric(sym):
        copies.append((rot(r), SIDE_ROT[side]))
    for rr, sd in copies:
        BUTTRESSES.append((rr, sd, z0, z1, top_depth, taper, tex, bool(solid)))
        pipes.append((rr[0], rr[1], z0, rr[2], rr[3], z1))
        if solid:
            x0, y0, x1, y1 = rr
            axis = 'x' if sd in ('-x', '+x') else 'y'
            sg = 1 if sd in ('-x', '-y') else -1
            wall_u = x0 if sd == '-x' else x1 if sd == '+x' else y0 if sd == '-y' else y1
            d_bot = depth if taper == 'top' else top_depth
            d_top = top_depth if taper == 'top' else depth
            dd = d_bot - d_top
            i0 = max(0, int(math.floor((x0 - XMIN) / C)))
            i1 = min(NX, int(math.ceil((x1 - XMIN) / C)))
            j0 = max(0, int(math.floor((y0 - YMIN) / C)))
            j1 = min(NY, int(math.ceil((y1 - YMIN) / C)))
            fl = _floor_below_rect(rr, z0 + 1)
            mat = 'ceil_slope' if z0 >= fl + 56 else 'diag'
            for i in range(i0, i1):
                cx0, cx1 = XMIN + i * C, XMIN + (i + 1) * C
                if cx1 <= x0 + 1e-6 or cx0 >= x1 - 1e-6:
                    continue
                for j in range(j0, j1):
                    cy0, cy1 = YMIN + j * C, YMIN + (j + 1) * C
                    if cy1 <= y0 + 1e-6 or cy0 >= y1 - 1e-6:
                        continue
                    # Conservative height interval of the sloped wedge inside this cell.
                    # Keep cell-height math in sync with qmap/check.py:_buttress_synthetic_floor_tops().
                    c_near = ((cx0 - wall_u) if sg > 0 else (wall_u - cx1)) if axis == 'x' else (
                        (cy0 - wall_u) if sg > 0 else (wall_u - cy1))
                    c_near = max(0.0, c_near)
                    if c_near >= depth - 1e-6:
                        continue
                    if taper == 'top':
                        # Solid from z0 up to z where d(z) = c_near
                        t_hi = 1.0 if c_near <= d_top else (d_bot - c_near) / dd
                        za, zb = int(z0), int(math.ceil(z0 + (z1 - z0) * min(1.0, max(0.0, t_hi))))
                    else:
                        t_lo = 0.0 if c_near <= d_bot else (c_near - d_bot) / (-dd)
                        za, zb = int(math.floor(z0 + (z1 - z0) * min(1.0, max(0.0, t_lo)))), int(z1)
                    if zb > za:
                        _fill_air(i, j, za, zb, mat)


def cylinder(cx, cy, radius, z0, z1, sides=12, kind='pillar', angle0=None, parts=None,
             fit_u=True, u_period=None, sym=True):
    """Multi-sided circular column at (cx, cy) with radius `radius` and `sides` facets (default 12),
    with continuous Valve 220 UV wrapping around the circumference. When kind == 'pillar' and
    PILLAR_PARTS is enabled and z1 - z0 >= 96, splits into 32u base / shaft / 32u capital unless
    parts=False."""
    assert sides >= 3 and radius > 0 and z1 > z0, f'cylinder: invalid sides={sides}, radius={radius}, z=({z0},{z1})'
    a0 = (180.0 / sides) if angle0 is None else angle0
    pts = [
        (round(cx + radius * math.cos(math.radians(a0 + 360.0 * k / sides)), 2),
         round(cy + radius * math.sin(math.radians(a0 + 360.0 * k / sides)), 2))
        for k in range(sides)
    ]
    use_parts = (kind == 'pillar' and PILLAR_PARTS and z1 - z0 >= 96) if parts is None else bool(parts)
    per = u_period if u_period is not None else (64 if kind in ('pillar', 'pbase', 'pcap') else 128)
    if use_parts and z1 - z0 >= 96:
        segs = [(z0, z0 + 32, 'pbase'), (z0 + 32, z1 - 32, 'pillar'), (z1 - 32, z1, 'pcap')]
    else:
        segs = [(z0, z1, kind)]
    for za, zb, k_ in segs:
        prism(pts, za, zb, kind=k_, sym=sym, wrap_u=True, fit_u=fit_u, u_period=per)


def _emit_curved_wall_one(cx, cy, r_in, r_out, a0, a1, z0, z1, segs, kind, fit_u, u_period):
    gid = _next_group()
    in_pts, out_pts = [], []
    for k in range(segs + 1):
        ang = math.radians(a0 + (a1 - a0) * k / segs)
        ca, sa = math.cos(ang), math.sin(ang)
        in_pts.append((round(cx + r_in * ca, 2), round(cy + r_in * sa, 2)))
        out_pts.append((round(cx + r_out * ca, 2), round(cy + r_out * sa, 2)))
    in_lens = [math.hypot(in_pts[k + 1][0] - in_pts[k][0], in_pts[k + 1][1] - in_pts[k][1]) for k in range(segs)]
    out_lens = [math.hypot(out_pts[k + 1][0] - out_pts[k][0], out_pts[k + 1][1] - out_pts[k][1]) for k in range(segs)]
    p_in, p_out = sum(in_lens), sum(out_lens)
    su_in = (p_in / (max(1, round(p_in / u_period)) * u_period)) if fit_u and u_period else 1.0
    su_out = (p_out / (max(1, round(p_out / u_period)) * u_period)) if fit_u and u_period else 1.0
    s_in, s_out = 0.0, 0.0
    for k in range(segs):
        quad = [in_pts[k], out_pts[k], out_pts[k + 1], in_pts[k + 1]]
        # Edge 1: out_pts[k] -> out_pts[k+1] (CCW, outer arc)
        # Edge 3: in_pts[k+1] -> in_pts[k] (CW along quad, inner arc)
        edge_uvs = {
            1: (s_out, su_out),
            3: (p_in - (s_in + in_lens[k]), su_in),
        }
        _add_prism(quad, z0, z1, kind=kind, sym=False, meta={'group': gid, 'edge_uvs': edge_uvs})
        s_in += in_lens[k]
        s_out += out_lens[k]


def curved_wall(cx, cy, r_in, r_out, a0, a1, z0, z1, segs=8, kind=None, fit_u=False, u_period=128, sym=True):
    """Segmented curved wall arc centred at (cx, cy) with inner/outer radii r_in < r_out,
    sweeping counter-clockwise from a0 to a1 degrees, height z0..z1, with continuous Valve 220
    UV wrapping around both inner and outer arcs. Call after carve() of the room it sits in."""
    assert 0 < r_in < r_out and a1 > a0 and segs >= 1 and (a1 - a0) / segs < 150, (
        f'curved_wall: invalid r=({r_in},{r_out}), angles=({a0},{a1}), segs={segs}'
    )
    _emit_curved_wall_one(cx, cy, r_in, r_out, a0, a1, z0, z1, segs, kind, fit_u, u_period)
    if symmetric(sym):
        scx, scy = sym_pt(cx, cy)
        if SYM == 'rotate':
            _emit_curved_wall_one(scx, scy, r_in, r_out, a0 + 180.0, a1 + 180.0, z0, z1, segs, kind, fit_u, u_period)
        else:
            _emit_curved_wall_one(scx, scy, r_in, r_out, 180.0 - a1, 180.0 - a0, z0, z1, segs, kind, fit_u, u_period)


def _emit_curved_stairs_one(cx, cy, r_in, r_out, a0, a1, z_from, z_to, n_steps, thick, z_base, clearance, kind):
    gid = _next_group()
    dz = z_to - z_from
    da = (a1 - a0) / n_steps
    for k in range(n_steps):
        ak = a0 + da * k
        ak1 = a0 + da * (k + 1)
        lo_a, hi_a = (ak, ak1) if da > 0 else (ak1, ak)
        r_lo, r_hi = math.radians(lo_a), math.radians(hi_a)
        c0, s0 = math.cos(r_lo), math.sin(r_lo)
        c1, s1 = math.cos(r_hi), math.sin(r_hi)
        quad = [
            (round(cx + r_in * c0, 2), round(cy + r_in * s0, 2)),
            (round(cx + r_out * c0, 2), round(cy + r_out * s0, 2)),
            (round(cx + r_out * c1, 2), round(cy + r_out * s1, 2)),
            (round(cx + r_in * c1, 2), round(cy + r_in * s1, 2)),
        ]
        z_top = _num_val(round(z_from + dz * (k + 1) / n_steps, 2))
        if thick is None:
            z_bot = z_base
        else:
            z_under = _num_val(round(z_top - thick, 2))
            z_bot = z_under if (z_under - z_base) >= clearance else z_base
        _add_prism(quad, z_bot, z_top, kind=kind, sym=False, meta={'group': gid})


def curved_stairs(cx, cy, r_in, r_out, a0, a1, z_from, z_to, steps=None, step_h=16,
                  thick=16, base=None, clearance=64, kind='stair', sym=True):
    """Spiral or curved flight of wedge steps around (cx, cy) between inner radius r_in and outer
    radius r_out, ascending from z_from at angle a0 to z_to at angle a1 (degrees; a1 > a0 climbs
    CCW, a1 < a0 climbs CW).

    Lower steps extend solidly down to `base` (default z_from) until open underside clearance
    reaches `clearance` (default 64u, clearing the 56u Q1/Q2 player hull with zero deceptive
    38..56u vertical-opening warnings); higher steps are `thick` units thick (default 16u; pass
    thick=None for all-solid steps). Every step shares a `prism_groups` ID and `kind='stair'` so
    check.py groups the flight cleanly against flush drums (`cylinder(..., kind=None)`), rotunda
    walls, and upper landings. Call after carve() / rotunda() of the space it sits in."""
    if not all(not isinstance(v, bool) and math.isfinite(float(v))
               for v in (cx, cy, r_in, r_out, a0, a1, z_from, z_to, clearance)):
        raise ValueError('curved_stairs geometry arguments must be finite numbers')
    cx, cy = float(cx), float(cy)
    r_in, r_out = float(r_in), float(r_out)
    a0, a1 = float(a0), float(a1)
    z_from, z_to = float(z_from), float(z_to)
    clearance = float(clearance)
    if not (0.0 < r_in < r_out):
        raise ValueError(f'curved_stairs requires 0 < r_in < r_out, got ({r_in}, {r_out})')
    if a0 == a1:
        raise ValueError(f'curved_stairs requires a0 != a1, got a0=a1={a0}')
    if z_to <= z_from:
        raise ValueError(f'curved_stairs requires z_to > z_from, got ({z_from}, {z_to})')
    if clearance < 0.0:
        raise ValueError(f'curved_stairs clearance must be >= 0, got {clearance}')
    if steps is None:
        if isinstance(step_h, bool) or not math.isfinite(float(step_h)) or not (0.0 < float(step_h) <= 18.0):
            raise ValueError(f'curved_stairs step_h must be in (0, 18], got {step_h!r}')
        n_f = (z_to - z_from) / float(step_h)
        n_steps = int(round(n_f))
        if n_steps < 1 or abs(n_f - n_steps) > 1e-6:
            raise ValueError(
                f'curved_stairs rise {z_to - z_from:g} is not an integer multiple of step_h={step_h:g}; '
                f'pass steps=... explicitly'
            )
    else:
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError(f'curved_stairs steps must be a positive int, got {steps!r}')
        n_steps = steps
        if (z_to - z_from) / n_steps > 18.0 + 1e-6:
            raise ValueError(
                f'curved_stairs step rise {(z_to - z_from) / n_steps:g} exceeds Quake 18u STEPSIZE'
            )
    if abs(a1 - a0) / n_steps >= 150.0:
        raise ValueError(
            f'curved_stairs per-step sweep {abs(a1 - a0) / n_steps:g} deg must be < 150 deg'
        )
    step_rise = (z_to - z_from) / n_steps
    if thick is None:
        if abs(a1 - a0) > 360.0 + 1e-6:
            raise ValueError(
                f'curved_stairs with thick=None cannot sweep {abs(a1 - a0):g} deg (> 360 deg): '
                f'solid upper steps would bury the lower turn; pass a positive thick='
            )
    else:
        if isinstance(thick, bool) or not math.isfinite(float(thick)):
            raise ValueError(f'curved_stairs thick must be None or a positive number, got {thick!r}')
        thick = float(thick)
        if thick < step_rise - 1e-6:
            raise ValueError(
                f'curved_stairs thick {thick:g} must be >= step rise {step_rise:g} so open risers seal'
            )
    z_base = _num_val(z_from if base is None else base)
    if z_base > z_from + 1e-6:
        raise ValueError(f'curved_stairs base {z_base:g} must be <= z_from {z_from:g}')

    _emit_curved_stairs_one(cx, cy, r_in, r_out, a0, a1, z_from, z_to, n_steps, thick, z_base, clearance, kind)
    if symmetric(sym):
        scx, scy = sym_pt(cx, cy)
        if SYM == 'rotate':
            _emit_curved_stairs_one(scx, scy, r_in, r_out, a0 + 180.0, a1 + 180.0,
                                    z_from, z_to, n_steps, thick, z_base, clearance, kind)
        else:
            _emit_curved_stairs_one(scx, scy, r_in, r_out, 180.0 - a0, 180.0 - a1,
                                    z_from, z_to, n_steps, thick, z_base, clearance, kind)


def _poly_area(pts):
    return 0.5 * sum(pts[k][0] * pts[(k + 1) % len(pts)][1] - pts[(k + 1) % len(pts)][0] * pts[k][1]
                     for k in range(len(pts)))


def _clip_poly_hp(poly, ax, ay, nx, ny, eps=1e-6):
    """Keep the half-plane (p - a) . n <= 0 of a convex CCW polygon."""
    if len(poly) < 3:
        return []
    out = []
    s = poly[-1]
    ds = (s[0] - ax) * nx + (s[1] - ay) * ny
    for e in poly:
        de = (e[0] - ax) * nx + (e[1] - ay) * ny
        if de <= eps:
            if ds > eps:
                t = ds / (ds - de)
                out.append((s[0] + t * (e[0] - s[0]), s[1] + t * (e[1] - s[1])))
            out.append(e)
        elif ds <= eps:
            t = ds / (ds - de)
            out.append((s[0] + t * (e[0] - s[0]), s[1] + t * (e[1] - s[1])))
        s, ds = e, de
    # Deduplicate near-identical consecutive vertices
    clean = []
    for p in out:
        if not clean or math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) > 1e-3:
            clean.append(p)
    if len(clean) >= 2 and math.hypot(clean[0][0] - clean[-1][0], clean[0][1] - clean[-1][1]) <= 1e-3:
        clean.pop()
    return clean if len(clean) >= 3 and _poly_area(clean) > 1.0 else []


def _ray_box_hit(cx, cy, dx, dy, x0, y0, x1, y1):
    """Intersection of ray (cx, cy) + t*(dx, dy) (t > 0) with box [x0, x1] x [y0, y1] -> (x, y, side_t)."""
    ts = []
    if dx > 1e-9:
        ts.append((x1 - cx) / dx)
    elif dx < -1e-9:
        ts.append((x0 - cx) / dx)
    if dy > 1e-9:
        ts.append((y1 - cy) / dy)
    elif dy < -1e-9:
        ts.append((y0 - cy) / dy)
    t = min(v for v in ts if v > 0)
    hx, hy = cx + t * dx, cy + t * dy
    hx = min(max(hx, x0), x1)
    hy = min(max(hy, y0), y1)
    return (round(hx, 2), round(hy, 2))


def _box_perim_param(x, y, x0, y0, x1, y1):
    """CCW perimeter parameter around box [x0, x1] x [y0, y1], starting at (x1, y0) going +y."""
    W, H = x1 - x0, y1 - y0
    eps = 0.05
    if abs(x - x1) <= eps and y > y0 + eps:
        return y - y0
    if abs(y - y1) <= eps and x < x1 - eps:
        return H + (x1 - x)
    if abs(x - x0) <= eps and y < y1 - eps:
        return H + W + (y1 - y)
    if abs(y - y0) <= eps and x > x0 + eps:
        return 2 * H + W + (x - x0)
    # Corners
    if abs(x - x1) <= eps and abs(y - y0) <= eps:
        return 0.0
    if abs(x - x1) <= eps and abs(y - y1) <= eps:
        return H
    if abs(x - x0) <= eps and abs(y - y1) <= eps:
        return H + W
    return 2 * H + W


def _clip_poly_hp_planes(items, ax, ay, nx, ny, eps=1e-6):
    """Clip a CCW polygon of `(pt, (enx, eny, epx, epy))` entries against half-plane
    `(p - a) . n <= 0`, preserving exact unclipped plane definitions on surviving edges
    and assigning `(nx/L, ny/L, ax, ay)` to newly clipped edges."""
    if not items:
        return []
    nL = math.hypot(nx, ny)
    if nL <= 1e-12:
        return []
    c_plane = (nx / nL, ny / nL, ax, ay)
    out = []
    n_ = len(items)
    for i in range(n_):
        s, pl_s = items[i]
        e, _ = items[(i + 1) % n_]
        ds = (s[0] - ax) * nx + (s[1] - ay) * ny
        de = (e[0] - ax) * nx + (e[1] - ay) * ny
        if ds <= eps and de <= eps:
            out.append((s, pl_s))
        elif ds <= eps and de > eps:
            t = ds / (ds - de)
            ip = (s[0] + t * (e[0] - s[0]), s[1] + t * (e[1] - s[1]))
            out.append((s, pl_s))
            out.append((ip, c_plane))
        elif ds > eps and de <= eps:
            t = ds / (ds - de)
            ip = (s[0] + t * (e[0] - s[0]), s[1] + t * (e[1] - s[1]))
            out.append((ip, pl_s))
    clean = []
    for pt, pl in out:
        if clean and math.hypot(pt[0] - clean[-1][0][0], pt[1] - clean[-1][0][1]) <= 1e-3:
            clean[-1] = (clean[-1][0], pl)
        else:
            clean.append((pt, pl))
    if len(clean) >= 2 and math.hypot(clean[0][0][0] - clean[-1][0][0], clean[0][0][1] - clean[-1][0][1]) <= 1e-3:
        clean.pop()
    pts = [pt for pt, _ in clean]
    return clean if len(clean) >= 3 and _poly_area(pts) > 1.0 else []


def _opening_angle(spec):
    if isinstance(spec, str):
        if spec not in ('+x', '+y', '-x', '-y'):
            raise ValueError(
                f"rotunda(): invalid opening side {spec!r} "
                f"(expected '+x', '+y', '-x', '-y', or angle in degrees)"
            )
        return {'+x': 0.0, '+y': 90.0, '-x': 180.0, '-y': 270.0}[spec]
    if not _is_finite_num(spec):
        raise ValueError(
            f"rotunda(): invalid opening angle {spec!r} "
            f"(expected '+x', '+y', '-x', '-y', or finite angle in degrees)"
        )
    return float(spec)


def _validate_rotunda_openings(openings, z0, z1):
    norm_ops = []
    for op in openings:
        if not isinstance(op, (tuple, list)) or len(op) not in (3, 4):
            raise ValueError(
                f'rotunda(): opening {op!r} must be a 3-tuple (side_or_angle, width, z_top) '
                f'or 4-tuple (side_or_angle, width, z_lo, z_top)'
            )
        if len(op) == 3:
            ang_spec, width, z_top = op
            z_lo_op = z0
        else:
            ang_spec, width, z_lo_op, z_top = op
        ang_deg = _opening_angle(ang_spec)
        if not _is_finite_num(width) or float(width) <= 0:
            raise ValueError(
                f'rotunda(): opening {op!r} requires width > 0 '
                f'(expected (side_or_angle, width, z_top) or (side_or_angle, width, z_lo, z_top))'
            )
        if not (_is_finite_num(z_lo_op) and _is_finite_num(z_top)) or float(z_top) <= float(z_lo_op):
            raise ValueError(
                f'rotunda(): opening {op!r} requires z_top > z_lo '
                f'(got z_lo={z_lo_op!r}, z_top={z_top!r})'
            )
        if float(z_top) <= z0 or float(z_lo_op) >= z1:
            raise ValueError(
                f'rotunda(): opening {op!r} lies outside the room z0={z0}..z1={z1} and would cut nothing '
                f'(z_lo and z_top are absolute world Z, not heights above z0)'
            )
        norm_ops.append((ang_deg, float(width), float(z_lo_op), float(z_top)))
    return norm_ops


def _rotunda_arc_intervals(v_pts, lens, perim, cx, cy, norm_ops):
    """Partition the rotunda's viewer-L->R inner perimeter `[0, perim)` into contiguous
    cyclic arc intervals `(arc_start, arc_end)` split by merged opening bays."""
    if not norm_ops or perim <= 1e-3:
        return [(0.0, perim)]
    sides = len(v_pts)
    op_spans = []
    s_cur = 0.0
    for k in range(sides):
        kn = (k + 1) % sides
        vk, vkn = v_pts[k], v_pts[kn]
        Lk = lens[k]
        u_at_vkn = perim - (s_cur + Lk)
        ux, uy = (vk[0] - vkn[0]) / Lk, (vk[1] - vkn[1]) / Lk
        for ang_deg, width, _, _ in norm_ops:
            rad = math.radians(ang_deg)
            dx, dy = math.cos(rad), math.sin(rad)
            px, py = -dy, dx
            hw = width / 2.0
            t0, t1 = 0.0, Lk
            # Clip segment P(t) = vkn + t*(ux, uy) against:
            #   (P - c).d >= 0,  -hw <= (P - c).p <= hw
            ok = True
            for nx_, ny_, rhs in (
                (-dx, -dy, 0.0),
                (-px, -py, hw),
                (px, py, hw),
            ):
                # Enforce (P(t) - c).n <= rhs  <=>  a*t + b <= rhs
                a = ux * nx_ + uy * ny_
                b = (vkn[0] - cx) * nx_ + (vkn[1] - cy) * ny_ - rhs
                if abs(a) <= 1e-12:
                    if b > 1e-9:
                        ok = False
                        break
                elif a > 0.0:
                    t1 = min(t1, -b / a)
                else:
                    t0 = max(t0, -b / a)
                if t1 <= t0 + 1e-4:
                    ok = False
                    break
            if ok and t1 > t0 + 1e-4:
                op_spans.append((max(0.0, u_at_vkn + t0), min(perim, u_at_vkn + t1)))
        s_cur += Lk
    if not op_spans:
        return [(0.0, perim)]
    op_spans.sort()
    merged = [list(op_spans[0])]
    for ua, ub in op_spans[1:]:
        if ua <= merged[-1][1] + 1e-2:
            if ub > merged[-1][1]:
                merged[-1][1] = ub
        else:
            merged.append([ua, ub])
    if len(merged) >= 2 and merged[0][0] <= 1e-2 and merged[-1][1] >= perim - 1e-2:
        merged[-1][1] = merged[0][1] + perim
        merged.pop(0)
    if len(merged) == 1 and merged[0][1] - merged[0][0] >= perim - 1e-2:
        return [(0.0, perim)]
    arcs = []
    m_ = len(merged)
    for i in range(m_):
        oa, ob = merged[i]
        arcs.append((oa, ob))
        next_oa = merged[(i + 1) % m_][0]
        w_start = ob % perim
        w_end = next_oa if next_oa > w_start + 1e-4 else next_oa + perim
        if w_end - w_start > 1e-2:
            arcs.append((w_start, w_end))
    return arcs or [(0.0, perim)]


def _rotunda_arc_uv(u_a, u_b, perim, arcs, fit_u, u_period):
    """Map an inner-wall edge `[u_a, u_b]` to its containing arc's `(u_start, su)`."""
    u_mid = (0.5 * (u_a + u_b)) % perim
    chosen = None
    for arc_a, arc_b in arcs:
        if arc_b > perim and u_mid < arc_a - 1e-2:
            um = u_mid + perim
            ua_w = u_a + perim
        else:
            um = u_mid
            ua_w = u_a
        if arc_a - 1e-2 <= um <= arc_b + 1e-2:
            chosen = (arc_a, arc_b, ua_w)
            break
    if chosen is None:
        su = (perim / (max(1, round(perim / u_period)) * u_period)) if fit_u and u_period else 1.0
        return u_a, su
    arc_a, arc_b, ua_w = chosen
    L_arc = arc_b - arc_a
    if fit_u and u_period and L_arc >= 0.75 * u_period:
        n_tiles = max(1, round(L_arc / u_period))
        su_arc = L_arc / (n_tiles * u_period)
        return ua_w - arc_a, su_arc
    if u_period:
        n_near = max(1, round(L_arc / u_period))
        u_shift = 0.5 * (n_near * u_period - L_arc)
        return u_shift + (ua_w - arc_a), 1.0
    return ua_w - arc_a, 1.0


def _emit_rotunda_one(cx, cy, radius, z0, z1, th, sides, angle0, openings, sky, strip, fit_u, u_period,
                      primary=False, grammar=None, per_arc_u=False, _warn_slivers=True):
    norm_ops = _validate_rotunda_openings(openings, z0, z1)
    x0 = int(math.floor((cx - radius) / C)) * C
    x1 = int(math.ceil((cx + radius) / C)) * C
    y0 = int(math.floor((cy - radius) / C)) * C
    y1 = int(math.ceil((cy + radius) / C)) * C
    r_box = (x0, y0, x1, y1)
    carve(r_box, z0, z1, th, sky=sky, sym=False, strip=strip, grammar=grammar, primary=primary)
    a0 = (180.0 / sides) if angle0 is None else angle0
    v_pts = []
    w_pts = []
    for k in range(sides):
        ang = math.radians(a0 + 360.0 * k / sides)
        ca, sa = math.cos(ang), math.sin(ang)
        v_pts.append((round(cx + radius * ca, 2), round(cy + radius * sa, 2)))
        w_pts.append(_ray_box_hit(cx, cy, ca, sa, x0, y0, x1, y1))
    lens = [math.hypot(v_pts[(k + 1) % sides][0] - v_pts[k][0], v_pts[(k + 1) % sides][1] - v_pts[k][1])
            for k in range(sides)]
    perim = sum(lens)
    su = (perim / (max(1, round(perim / u_period)) * u_period)) if fit_u and u_period else 1.0
    arcs = _rotunda_arc_intervals(v_pts, lens, perim, cx, cy, norm_ops) if per_arc_u else None
    W, H = x1 - x0, y1 - y0
    P_box = 2 * (W + H)
    corners = [((x1, y1), H), ((x0, y1), H + W), ((x0, y0), 2 * H + W), ((x1, y0), 0.0)]
    if _warn_slivers and len(norm_ops) >= 2:
        warned_pairs = set()
        for i_op in range(len(norm_ops)):
            a_i, w_i, zlo_i, zhi_i = norm_ops[i_op]
            for j_op in range(i_op + 1, len(norm_ops)):
                a_j, w_j, zlo_j, zhi_j = norm_ops[j_op]
                if abs(((a_i - a_j + 180.0) % 360.0) - 180.0) >= 1.0:
                    continue
                if abs(w_i - w_j) <= 1e-3:
                    continue
                step_w = abs(w_i - w_j) / 2.0
                if step_w >= 8.0:
                    continue
                w_lo, w_hi = min(w_i, w_j), max(w_i, w_j)
                key = (round(a_i % 360.0, 2), round(w_lo, 2), round(w_hi, 2))
                if key in warned_pairs:
                    continue
                warned_pairs.add(key)
                ROTUNDA_WARNINGS.append(
                    f'warning: rotunda(({cx}, {cy}), r={radius}): stacked openings at {a_i % 360.0:g} deg '
                    f'differ by {step_w:g}u/side ({w_lo:g}u vs {w_hi:g}u), producing a narrow < 8u spandrel wedge; '
                    f'align stacked widths or widen the step >= 8u/side for cleaner geometry'
                )
    gid = _next_group()
    s_cur = 0.0
    for k in range(sides):
        kn = (k + 1) % sides
        vk, vkn = v_pts[k], v_pts[kn]
        wk, wkn = w_pts[k], w_pts[kn]
        pk = _box_perim_param(wk[0], wk[1], x0, y0, x1, y1)
        pkn = _box_perim_param(wkn[0], wkn[1], x0, y0, x1, y1)
        span_p = (pkn - pk) % P_box
        between = []
        for c_pt, cp in corners:
            dp = (cp - pk) % P_box
            if 0.05 < dp < span_p - 0.05:
                between.append((dp, c_pt))
        between.sort()
        raw_poly = [vk, wk] + [c_pt for _, c_pt in between] + [wkn, vkn]
        poly = []
        for p in raw_poly:
            if not poly or math.hypot(p[0] - poly[-1][0], p[1] - poly[-1][1]) > 1e-3:
                poly.append(p)
        if len(poly) >= 2 and math.hypot(poly[0][0] - poly[-1][0], poly[0][1] - poly[-1][1]) <= 1e-3:
            poly.pop()
        if len(poly) < 3 or _poly_area(poly) <= 1.0:
            s_cur += lens[k]
            continue
        # Inner wall line: vkn -> vk with exact unclipped plane & continuous UV offset from vkn
        Lk = lens[k]
        ux, uy = (vk[0] - vkn[0]) / Lk, (vk[1] - vkn[1]) / Lk
        inner_plane = (uy, -ux, vkn[0], vkn[1])
        u_at_vkn = perim - (s_cur + Lk)
        init_items = []
        m_poly = len(poly)
        for ei in range(m_poly):
            ea_, eb_ = poly[ei], poly[(ei + 1) % m_poly]
            if math.hypot(ea_[0] - vkn[0], ea_[1] - vkn[1]) <= 1e-3 and math.hypot(eb_[0] - vk[0], eb_[1] - vk[1]) <= 1e-3:
                pl_ = inner_plane
            else:
                eL_ = math.hypot(eb_[0] - ea_[0], eb_[1] - ea_[1])
                pl_ = ((eb_[1] - ea_[1]) / eL_, -(eb_[0] - ea_[0]) / eL_, ea_[0], ea_[1])
            init_items.append((ea_, pl_))
        pieces = [(init_items, z0, z1)]
        for ang_deg, width, z_lo_op, z_top_op in norm_ops:
            rad = math.radians(ang_deg)
            dx, dy = math.cos(rad), math.sin(rad)
            px, py = -dy, dx
            hw = width / 2.0
            next_pieces = []
            for pp_items, za, zb in pieces:
                if zb <= z_lo_op or za >= z_top_op:
                    next_pieces.append((pp_items, za, zb))
                    continue
                back = _clip_poly_hp_planes(pp_items, cx, cy, dx, dy)
                front = _clip_poly_hp_planes(pp_items, cx, cy, -dx, -dy)
                if back:
                    next_pieces.append((back, za, zb))
                if front:
                    left = _clip_poly_hp_planes(front, cx - px * hw, cy - py * hw, px, py)
                    right = _clip_poly_hp_planes(front, cx + px * hw, cy + py * hw, -px, -py)
                    mid = _clip_poly_hp_planes(
                        _clip_poly_hp_planes(front, cx - px * hw, cy - py * hw, -px, -py),
                        cx + px * hw, cy + py * hw, px, py,
                    )
                    if left:
                        next_pieces.append((left, za, zb))
                    if right:
                        next_pieces.append((right, za, zb))
                    if mid:
                        if za < z_lo_op:
                            next_pieces.append((mid, za, min(zb, z_lo_op)))
                        if zb > z_top_op:
                            next_pieces.append((mid, max(za, z_top_op), zb))
            pieces = next_pieces
        for pp_items, za, zb in pieces:
            if zb <= za + 0.01:
                continue
            clean_r = []
            for pt, pl in pp_items:
                pr = (round(pt[0], 2), round(pt[1], 2))
                if clean_r and math.hypot(pr[0] - clean_r[-1][0][0], pr[1] - clean_r[-1][0][1]) <= 1e-3:
                    clean_r[-1] = (clean_r[-1][0], pl)
                else:
                    clean_r.append((pr, pl))
            if len(clean_r) >= 2 and math.hypot(clean_r[0][0][0] - clean_r[-1][0][0], clean_r[0][0][1] - clean_r[-1][0][1]) <= 1e-3:
                clean_r.pop()
            pp_r = [pt for pt, _ in clean_r]
            if len(pp_r) < 3 or _poly_area(pp_r) <= 1.0:
                continue
            edge_planes = {}
            edge_uvs = {}
            n_ = len(clean_r)
            for ek in range(n_):
                ea, pl = clean_r[ek]
                eb = clean_r[(ek + 1) % n_][0]
                edge_planes[ek] = pl
                if pl == inner_plane:
                    t_a = (ea[0] - vkn[0]) * ux + (ea[1] - vkn[1]) * uy
                    if arcs is not None:
                        t_b = (eb[0] - vkn[0]) * ux + (eb[1] - vkn[1]) * uy
                        edge_uvs[ek] = _rotunda_arc_uv(u_at_vkn + t_a, u_at_vkn + t_b, perim, arcs, fit_u, u_period)
                    else:
                        edge_uvs[ek] = (u_at_vkn + t_a, su)
            _add_prism(
                pp_r, za, zb, kind=None, sym=False,
                meta={'group': gid, 'edge_uvs': edge_uvs, 'edge_planes': edge_planes},
            )
        s_cur += Lk
    return r_box


def rotunda(cx, cy, radius, z0, z1, th, sides=12, angle0=None, openings=(), sky=False, strip=None,
            fit_u=True, u_period=128, sym=True, primary=False, grammar=None, per_arc_u=False):
    """Leak-safe circular / multi-sided room centred at (cx, cy) with inner radius `radius`, floor
    z0, ceiling z1, theme th, and `sides` faceted walls with continuous Valve 220 UV wrapping.
    Carves the enclosing 16-grid box and tiles the outer spandrels with exact disjoint convex
    perimeter wedges so nothing leaks or creates hollow cavities behind the curved wall.
    `openings`: iterable of (side_or_angle, width, z_top) or (side_or_angle, width, z_lo, z_top)
    doorway cuts through the curved wall (e.g. ('+y', 128, 160)); validates `width > 0`,
    `z_top > z_lo`, and vertical overlap with `[z0, z1]`. Forwards `primary=` and `grammar=` to the
    underlying `carve()` call (including the `TEAM_PAIR` symmetric copy). Pass `per_arc_u=True` to
    fit/center UVs independently per doorway-split arc segment (preventing sliced focal motifs
    across opened quadrants; with `fit_u=True`, bays `< 0.75 * u_period` center at unit scale
    rather than squashing and leave a U-phase step on narrow doorway lintel sides); returns the
    carved bounding box."""
    assert sides >= 4 and radius >= 32 and z1 > z0
    openings = list(openings)  # consumed more than once below, so a generator/zip() must be materialized
    _validate_rotunda_openings(openings, z0, z1)
    r_box = _emit_rotunda_one(
        cx, cy, radius, z0, z1, th, sides, angle0, openings, sky, strip, fit_u, u_period,
        primary=primary, grammar=grammar, per_arc_u=per_arc_u, _warn_slivers=True,
    )
    if symmetric(sym):
        scx, scy = sym_pt(cx, cy)
        s_ops = []
        for op in openings:
            a_ = op[0]
            sa_ = SIDE_ROT[a_] if isinstance(a_, str) else sym_ang(float(a_))
            s_ops.append((sa_, *op[1:]))
        sa0 = None if angle0 is None else (
            (angle0 + 180.0) % 360.0 if SYM == 'rotate' else (180.0 - angle0) % 360.0
        )
        _emit_rotunda_one(
            scx, scy, radius, z0, z1, TEAM_PAIR.get(th, th), sides, sa0, s_ops, sky, strip, fit_u, u_period,
            primary=primary, grammar=grammar, per_arc_u=per_arc_u, _warn_slivers=False,
        )
    return r_box


def _diag_ramp_apron_tri(ex, ey, ox, oy, lx, ly, hw):
    """CCW right triangle flush with a non-axial diag_ramp edge centered at (ex, ey),
    extending on the outward side (ox, oy) to axis-aligned legs meeting orthogonal decks."""
    p_a = (ex - lx * hw, ey - ly * hw)
    p_b = (ex + lx * hw, ey + ly * hw)
    cx = max(p_a[0], p_b[0]) if ox > 0 else min(p_a[0], p_b[0])
    cy = max(p_a[1], p_b[1]) if oy > 0 else min(p_a[1], p_b[1])
    tri = [
        (round(p_a[0], 2), round(p_a[1], 2)),
        (round(cx, 2), round(cy, 2)),
        (round(p_b[0], 2), round(p_b[1], 2)),
    ]
    area2 = ((tri[1][0] - tri[0][0]) * (tri[2][1] - tri[0][1])
             - (tri[1][1] - tri[0][1]) * (tri[2][0] - tri[0][0]))
    if area2 < 0:
        tri.reverse()
    return tri


def diag_ramp(x0, y0, x1, y1, width, z0, z1, base=None, thick=None, sym=True,
              gap_ok=False, apron=None, tex=None):
    """Diagonal / non-axial ramp rising linearly from low centre (x0, y0, z0) to high centre
    (x1, y1, z1) with perpendicular width `width`. Walkable up to 45 degrees (0 < rise <= run);
    15-35 degrees plays best. Solid down to `base` (default z0), or a sloped elevated slab of
    vertical thickness `thick` so players can pass underneath the high end. Writes a stepped grid
    stand-in ('ramp') for checks and a Valve 220 walking brush in the floor-minlight skin.
    Pass `tex=` for a dedicated ramp walking-surface texture (defaults to the room's floor).

    `gap_ok=True` opts out of head/foot continuous-floor-support checks in check.py and
    vprofile.py --check for intentional jump-gap ramps.

    `apron` ('head', 'foot', 'both', or True for both; None/False for none) emits flush
    triangular bridge-head apron prism(s) (`kind='bridge'`) on the outward side of the chosen
    end(s), extending out to the axis-aligned bounding box of that ramp edge (rounded to 0.01).
    Orthogonal decks must reach (or overlap) that bounding box so the apron's axis-aligned legs
    meet them with zero jump-gap; check.py and vprofile.py --check verify floor support outside
    the apron's outer legs."""
    dx, dy = x1 - x0, y1 - y0
    run = math.hypot(dx, dy)
    rise = z1 - z0
    assert width >= 32 and 0 < rise <= run + 1e-6, (
        f'diag_ramp ({x0},{y0})->({x1},{y1}): rise {rise} over run {run:.1f} invalid or width {width} < 32'
    )
    if apron not in (None, False, True, 'head', 'foot', 'both'):
        raise ValueError(
            f'diag_ramp apron must be None, False, True, "head", "foot", or "both", got {apron!r}'
        )
    apron_head = apron in (True, 'head', 'both')
    apron_foot = apron in (True, 'foot', 'both')
    apron_norm = 'both' if (apron_head and apron_foot) else ('head' if apron_head else ('foot' if apron_foot else None))
    if (apron_head or apron_foot) and (abs(dx) <= 1e-6 or abs(dy) <= 1e-6):
        raise ValueError(
            f'diag_ramp ({x0},{y0})->({x1},{y1}): apron={apron!r} requires a non-axial ramp'
        )
    copies = [(x0, y0, x1, y1)]
    if symmetric(sym):
        sx0, sy0 = sym_pt(x0, y0)
        sx1, sy1 = sym_pt(x1, y1)
        copies.append((sx0, sy0, sx1, sy1))
    for ax0, ay0, ax1, ay1 in copies:
        DIAG_RAMPS.append((ax0, ay0, ax1, ay1, width, z0, z1, base, thick, bool(gap_ok), apron_norm))
        if tex is not None:
            DIAG_RAMP_TEX[(ax0, ay0, ax1, ay1, width, z0, z1)] = tex
        ddx, ddy = ax1 - ax0, ay1 - ay0
        L = math.hypot(ddx, ddy)
        fx, fy = ddx / L, ddy / L
        lx, ly = -fy, fx
        hw = width / 2.0
        P = [
            (ax0 - lx * hw, ay0 - ly * hw),
            (ax1 - lx * hw, ay1 - ly * hw),
            (ax1 + lx * hw, ay1 + ly * hw),
            (ax0 + lx * hw, ay0 + ly * hw),
        ]
        xs, ys = [p[0] for p in P], [p[1] for p in P]
        z_base = z0 if base is None else base
        i0 = max(0, int(math.floor((min(xs) - XMIN) / C)))
        i1 = min(NX, int(math.ceil((max(xs) - XMIN) / C)))
        j0 = max(0, int(math.floor((min(ys) - YMIN) / C)))
        j1 = min(NY, int(math.ceil((max(ys) - YMIN) / C)))
        for i in range(i0, i1):
            cx_ = XMIN + i * C + C / 2.0
            for j in range(j0, j1):
                cy_ = YMIN + j * C + C / 2.0
                if not _inside(P, cx_, cy_):
                    continue
                t = max(0.0, min(L, (cx_ - ax0) * fx + (cy_ - ay0) * fy))
                h = int(round(z0 + rise * t / L))
                zlo_c = max(z_base, h - thick) if thick is not None else z_base
                if h > zlo_c:
                    _fill_air(i, j, int(zlo_c), int(h), 'ramp')
        if apron_head:
            az0 = (max(base, z1 - thick) if base is not None else (z1 - thick)) if thick is not None else z_base
            az0 = max(BOT, int(az0))
            if z1 > az0:
                prism(_diag_ramp_apron_tri(ax1, ay1, fx, fy, lx, ly, hw), az0, z1, kind='bridge', sym=False)
        if apron_foot:
            if thick is not None:
                az0 = max(base, z0 - thick) if base is not None else (z0 - thick)
            else:
                az0 = base if (base is not None and base < z0) else (z0 - 16)
            az0 = max(BOT, int(az0))
            if z0 > az0:
                prism(_diag_ramp_apron_tri(ax0, ay0, -fx, -fy, lx, ly, hw), az0, z0, kind='bridge', sym=False)
