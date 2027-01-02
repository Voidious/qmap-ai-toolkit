# =========================================================================
# OUTPUT - .map and .json writer (template, qmap-ai-toolkit)
#   Per-face texturing: every wall face is textured from the AIR it faces, cut according to
#   that room's wall grammar (WALL_GRAMMAR / ZONE_GRAMMAR: 'banded', 'ashlar', 'ribbed',
#   'courtyard', 'fortress'). Detail (lamps, ribs, panels) is func_detail_illusionary: never collision.
#   Walkable tops get a minlight skin.
# =========================================================================
def resolve_themes():
    """Structural solid takes the theme of the nearest carved cell (2D BFS)."""
    from collections import deque
    zone = [[theme[i][j] for j in range(NY)] for i in range(NX)]
    q = deque((i, j) for i in range(NX) for j in range(NY) if zone[i][j])
    while q:
        i, j = q.popleft()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = i + di, j + dj
            if 0 <= a < NX and 0 <= b < NY and zone[a][b] is None:
                zone[a][b] = zone[i][j]
                q.append((a, b))
    return zone


def _air(col):
    out, z = [], BOT
    for a, b, _ in sorted(col):
        if a > z:
            out.append((z, a))
        z = max(z, b)
    if z < TOP:
        out.append((z, TOP))
    return out


ROLE_RANK = {'wall': 0, 'glass': 1, 'strp': 1, 'base': 2, 'trim': 3}


def room_theme(i, j, f, zmap):
    """Theme of the room whose air starts at height f in column (i, j): rooms can stack."""
    best, dbest = None, None
    for z0, z1, th, door in rooms.get((i, j), []):
        if z0 <= f < z1:
            if door:
                dbest = th            # b9: a doorway keeps the stone of the room it was cut for
            else:
                best = th
    return best or dbest or zmap[i][j] or 'room'


def door_only(p, q, f):
    """True when the air starting at f in (p, q) belongs only to a doorway passage."""
    d = n = False
    for z0, z1, th, door in rooms.get((p, q), []):
        if z0 <= f < z1:
            if door:
                d = True
            else:
                n = True
    return d and not n


def room_floor(p, q, f):
    """Floor of the (non-door) room that the air starting at f in (p, q) belongs to."""
    zs = [z0 for z0, z1, th, door in rooms.get((p, q), []) if not door and z0 <= f < z1]
    return max(zs) if zs else f


DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))          # +x, -x, +y, -y
PERIOD = {'wall': 128, 'base': 32, 'strp': 16, 'trim': 16, 'glass': 96, None: 128, 'band': TRIM_H}
WALL_PERIOD = {}    # zone -> vertical period of its wall texture when not 128 (e.g. 80-tall panels)


EXTRA = {'world': [], 'skin': [], 'detail': []}    # v3: whole brushes written outside the grid

WALL_GRAMMARS = {
    'banded': {                                    # classic default: kickplate, glowing strip, cornice, sills/lintels
        'base_h': 32,
        'strip': True,
        'cornice': True,
        'sill': True,
        'architrave': True,
        'band_offset': None,
        'band_min_h': 192,
        'ribs': False,
        'rib_spacing': 128,
        'rib_width': 16,
        'rib_depth': 8,
        'torches': True,
        'ramp_bands': ('base', 'strp'),
    },
    'ashlar': {                                    # clean ashlar / no-strip gothic stonework
        'base_h': 32,
        'strip': False,
        'cornice': True,
        'sill': True,
        'architrave': True,
        'band_offset': None,
        'band_min_h': 192,
        'ribs': False,
        'rib_spacing': 128,
        'rib_width': 16,
        'rib_depth': 8,
        'torches': True,
        'ramp_bands': ('base',),
    },
    'ribbed': {                                    # ribbed industrial: kickplate, girder band, vertical detail ribs
        'base_h': 32,
        'strip': False,
        'cornice': True,
        'sill': True,
        'architrave': True,
        'band_offset': 128,
        'band_min_h': 192,
        'ribs': True,
        'rib_spacing': 128,
        'rib_width': 16,
        'rib_depth': 8,
        'torches': True,
        'ramp_bands': ('base',),
    },
    'courtyard': {                                 # open courtyard / canyon: monolithic wall/cliff, no indoor trim
        'base_h': 0,
        'strip': False,
        'cornice': False,
        'sill': False,
        'architrave': False,
        'band_offset': None,
        'band_min_h': 192,
        'ribs': False,
        'rib_spacing': 128,
        'rib_width': 16,
        'rib_depth': 8,
        'torches': False,
        'ramp_bands': (),
    },
    'fortress': {                                  # open-sky fortress / citadel courtyard: kickplate, pilasters, sconces, no cornice
        'base_h': 32,
        'strip': False,
        'cornice': False,
        'sill': True,
        'architrave': True,
        'band_offset': None,
        'band_min_h': 192,
        'ribs': True,
        'rib_spacing': 128,
        'rib_width': 16,
        'rib_depth': 8,
        'torches': True,
        'ramp_bands': ('base',),
    },
}


ZONE_FLOOR_AREA_RATIO = 4   # warn when another floor z0 of a theme covers >= 4x the anchored floor's area


def zone_floor_warnings():
    """Return warnings for themes whose ZONE_FLOOR was anchored by a much smaller first carve
    than another carve at a different floor height (unless pinned via carve(..., primary=True))."""
    out = []
    if 'ZONE_CARVES' not in globals():
        return out
    primary = PRIMARY_FLOOR if 'PRIMARY_FLOOR' in globals() else set()
    cell_area = C * C
    for th, by_z in ZONE_CARVES.items():
        if th in primary or len(by_z) < 2:
            continue
        anchored = ZONE_FLOOR.get(th)
        if anchored is None or anchored not in by_z:
            continue
        anc_n = len(by_z[anchored])
        if anc_n <= 0:
            continue
        best_z, best_cells = max(
            ((z, cs) for z, cs in by_z.items() if z != anchored),
            key=lambda kv: len(kv[1]),
        )
        best_n = len(best_cells)
        if best_n >= ZONE_FLOOR_AREA_RATIO * anc_n:
            ratio = best_n / anc_n
            out.append(
                f"note: theme {th!r} ZONE_FLOOR={anchored} was anchored by a smaller carve "
                f"({anc_n * cell_area} u^2), while floor z={best_z} covers {best_n * cell_area} u^2 "
                f"({ratio:.1f}x larger); pass primary=True on the main carve() or split into sub-themes"
            )
    return out


def stair_warnings():
    """Return warnings recorded when stairs(..., base=None) filled solid through lower carved air."""
    return list(STAIR_WARNINGS) if 'STAIR_WARNINGS' in globals() else []


def rotunda_warnings():
    """Return warnings recorded when stacked rotunda() openings slice narrow wall slivers."""
    return list(ROTUNDA_WARNINGS) if 'ROTUNDA_WARNINGS' in globals() else []


def wiring_warnings():
    """Return warnings for dangling target/killtarget references, unreferenced targetnames,
    or target= links whose recipients have no .use handler in vanilla QuakeC."""
    defined = set()
    defined_usable = set()
    referenced = set()
    refs_by_ent = []
    defs_by_ent = []
    out = []
    no_use_classes = {'trigger_hurt', 'trigger_changelevel', 'trigger_setskill'}

    def record(label, cls, keys):
        tname = keys.get('targetname')
        if tname:
            defined.add(tname)
            if cls not in no_use_classes and not cls.startswith(('item_', 'weapon_')):
                defined_usable.add(tname)
            defs_by_ent.append((label, tname))
        for field in ('target', 'killtarget'):
            tgt = keys.get(field)
            if tgt:
                referenced.add(tgt)
                refs_by_ent.append((label, field, tgt))
        if keys.get('target') and keys.get('killtarget'):
            out.append(
                f"warning: {label} sets both target={keys['target']!r} and killtarget={keys['killtarget']!r} "
                f"(vanilla QuakeC SUB_UseTargets returns after killtarget, so target never fires)"
            )

    for idx, mover in enumerate(MOVERS if 'MOVERS' in globals() else ()):
        record(f"{mover['classname']} #{idx}", mover['classname'], mover.get('keys', {}))
    for idx, pc in enumerate(PATH_CORNERS if 'PATH_CORNERS' in globals() else ()):
        record(f"path_corner #{idx}", 'path_corner', pc)
    for idx, trig in enumerate(TRIGGERS if 'TRIGGERS' in globals() else ()):
        record(f"{trig['classname']} #{idx}", trig['classname'], trig.get('keys', {}))
    for idx, amb in enumerate(AMBIENTS if 'AMBIENTS' in globals() else ()):
        record(f"{amb['classname']} #{idx}", amb['classname'], amb.get('keys', {}))
    for idx, mon in enumerate(MONSTERS if 'MONSTERS' in globals() else ()):
        mkeys = mon.get('keys', {})
        record(f"{mon['classname']} #{idx}", mon['classname'], mkeys)
        if mon['classname'] == 'monster_boss' and not mkeys.get('targetname'):
            out.append(
                f"warning: monster_boss #{idx} has no targetname (boss_awake only runs when triggered in vanilla Quake)"
            )
    item_meta = ITEM_META if 'ITEM_META' in globals() else {}
    item_list = items if 'items' in globals() else ()
    for idx, meta in item_meta.items():
        i_idx = int(idx)
        cls = item_list[i_idx][0] if 0 <= i_idx < len(item_list) else 'item'
        record(f"{cls} #{i_idx}", cls, meta)
    tele_meta = TELE_META if 'TELE_META' in globals() else {}
    tele_dests = TELE_DESTS if 'TELE_DESTS' in globals() else {}
    dest_cls = 'misc_teleporter_dest' if _is_q2_mode() else 'info_teleport_destination'
    trig_cls = 'misc_teleporter' if _is_q2_mode() else 'trigger_teleport'
    for dname in tele_dests:
        record(f'{dest_cls} {dname!r}', dest_cls, {'targetname': dname})
    for n in range(len(teleports if 'teleports' in globals() else ())):
        meta = tele_meta.get(n) or tele_meta.get(str(n)) or {}
        shared_dest = meta.get('dest')
        if shared_dest:
            record(f'{trig_cls} #{n}', trig_cls, {'target': shared_dest})
        else:
            defined.add(f'tele{n}')
            defined_usable.add(f'tele{n}')
            referenced.add(f'tele{n}')
        if meta.get('targetname'):
            record(f'trigger_teleport #{n}', 'trigger_teleport', meta)
    for ridx, rt in enumerate(RACE_ROUTES if 'RACE_ROUTES' in globals() else ()):
        for k in range(1, len(rt.get('nodes', ()))):
            defined.add(f'race_r{ridx}_n{k}')
            defined_usable.add(f'race_r{ridx}_n{k}')
            referenced.add(f'race_r{ridx}_n{k}')

    for label, field, tgt in refs_by_ent:
        if tgt not in defined:
            out.append(f"warning: {label} has dangling {field}={tgt!r} (no entity defines targetname={tgt!r})")
        elif field == 'target' and tgt not in defined_usable:
            out.append(
                f"warning: {label} fires target={tgt!r}, but no targetname={tgt!r} entity has a .use handler "
                f"in vanilla Quake (use killtarget= to remove it)"
            )
    for label, tname in defs_by_ent:
        if tname not in referenced:
            out.append(f"warning: {label} defines unreferenced targetname={tname!r} (no entity targets it)")
    return out


def wall_grammar(th):
    """Resolved wall-grammar dict for theme th (ZONE_GRAMMAR[th] overrides WALL_GRAMMAR)."""
    spec = ZONE_GRAMMAR.get(th, WALL_GRAMMAR)
    if isinstance(spec, str):
        if spec not in WALL_GRAMMARS:
            raise ValueError(f'unknown wall grammar {spec!r} (expected one of {sorted(WALL_GRAMMARS)})')
        return WALL_GRAMMARS[spec]
    if isinstance(spec, dict):
        base_name = spec.get('base', 'banded')
        if base_name not in WALL_GRAMMARS:
            raise ValueError(f'unknown base wall grammar {base_name!r} (expected one of {sorted(WALL_GRAMMARS)})')
        out = dict(WALL_GRAMMARS[base_name])
        for key, value in spec.items():
            if key == 'base':
                continue
            if key not in out:
                raise ValueError(f'unknown wall grammar option {key!r}')
            out[key] = value
        return out
    raise TypeError(f'wall grammar must be a preset name or dict, got {type(spec).__name__}')


def effective_strip_z(th, f, p=None, q=None):
    """Light-strip height honoring the theme's wall grammar and explicit strip/ramp overrides."""
    if p is not None:
        x, y = XMIN + p * C + 8, YMIN + q * C + 8
        for (x0, y0, x1, y1), *_ in STRIP_RAMPS_POS:
            if x0 <= x < x1 and y0 <= y < y1:
                return strip_z(th, f, p, q)
        for (x0, y0, x1, y1), *_ in STRIP_RAMPS:
            if x0 <= x < x1 and y0 <= y < y1:
                return strip_z(th, f, p, q)
    if wall_grammar(th)['strip'] or th in EXPLICIT_STRIP:
        return strip_z(th, f, p, q)
    return 10 ** 6


def effective_trim_z(th, f, c):
    """String-course ('band') height for theme th: explicit TRIM_Z wins, else grammar band_offset."""
    if th in TRIM_Z:
        return TRIM_Z[th]
    g = wall_grammar(th)
    off = g['band_offset']
    if off is None or c - f < g['band_min_h']:
        return None
    return ZONE_FLOOR.get(th, f) + off


def wall_anchor(th):
    """One course origin for lower/upper walls, custom strips, ramps, and prisms.
    Kept at ZONE_FLOOR + 32 across all wall grammars so coplanar walls sharing a
    texture between e.g. 'courtyard' (base_h=0) and 'banded' never shift V phase."""
    return ZONE_FLOOR.get(th, 0) + 32


def band_role(n, mid):
    """Band of a wall face at height mid looking into air n (the main chain in detail_pieces, minus
    its glass / sill / step-edge special cases): (role, anchor z)."""
    th, f, c, sz = n['th'], n['f'], n['c'], n['sz']
    if mid >= c - 16 and not n['nocap']:
        return 'trim', c
    if n['foot'] is not None and mid < n['foot']:
        return 'base', n['foot']
    if sz <= mid < sz + 16:
        return 'strp', sz + 16
    tz = n['tz']
    if tz is not None and tz <= mid < tz + TRIM_H and tz + TRIM_H < c - 16:
        return 'band', tz + TRIM_H
    return ('wall_lo' if mid < SPLIT_Z.get(th, -10 ** 6) else 'wall'), wall_anchor(th)


def _plane_pts(n, p):
    """Three points on the plane (normal n, through p), in the winding the .map format wants."""
    L = math.sqrt(sum(v * v for v in n))
    n = [v / L for v in n]
    a = (n[1], -n[0], 0) if abs(n[2]) < 0.9 else (0, n[2], -n[1])
    la = math.sqrt(sum(v * v for v in a))
    a = [v / la * 64 for v in a]
    b = (a[1] * n[2] - a[2] * n[1], a[2] * n[0] - a[0] * n[2], a[0] * n[1] - a[1] * n[0])
    return [p, tuple(p[k] + a[k] for k in range(3)), tuple(p[k] + b[k] for k in range(3))]


_Q2_BASEAXIS = (
    ((0, 0, 1), (1, 0, 0), (0, -1, 0)),    # floor
    ((0, 0, -1), (1, 0, 0), (0, -1, 0)),   # ceiling
    ((1, 0, 0), (0, 1, 0), (0, 0, -1)),    # west wall
    ((-1, 0, 0), (0, 1, 0), (0, 0, -1)),   # east wall
    ((0, 1, 0), (1, 0, 0), (0, 0, -1)),    # south wall
    ((0, -1, 0), (1, 0, 0), (0, 0, -1)),   # north wall
)
_Q2_TEX_SEARCH_PATHS = ()
_Q2_OVERRIDE_CACHE = {}
_Q2_FALLBACK_MIST_DETAIL = (1 << 6) | (1 << 27)
_Q2_CLIP_CONTENTS = (1 << 16) | (1 << 27)  # CONTENTS_PLAYERCLIP | CONTENTS_DETAIL
_Q2_CLIP_SURF = 1 << 7                     # SURF_NODRAW
_Q2_FALLBACK_CONTENTS_BITS = {
    'SOLID': 1 << 0, 'WINDOW': 1 << 1, 'AUX': 1 << 2, 'LAVA': 1 << 3,
    'SLIME': 1 << 4, 'WATER': 1 << 5, 'MIST': 1 << 6, 'AREAPORTAL': 1 << 15,
    'PLAYERCLIP': 1 << 16, 'MONSTERCLIP': 1 << 17, 'CURRENT_0': 1 << 18,
    'CURRENT_90': 1 << 19, 'CURRENT_180': 1 << 20, 'CURRENT_270': 1 << 21,
    'CURRENT_UP': 1 << 22, 'CURRENT_DOWN': 1 << 23, 'ORIGIN': 1 << 24,
    'DETAIL': 1 << 27, 'LADDER': 1 << 29,
}
_Q2_FALLBACK_SURF_BITS = {
    'LIGHT': 1 << 0, 'SLICK': 1 << 1, 'SKY': 1 << 2, 'WARP': 1 << 3,
    'TRANS33': 1 << 4, 'TRANS66': 1 << 5, 'FLOWING': 1 << 6, 'NODRAW': 1 << 7,
    'HINT': 1 << 8, 'SKIP': 1 << 9, 'ALPHATEST': 1 << 25,
}
_Q2_FALLBACK_BLOCKOUT = {
    'bk_light': ('SOLID', 1, 300),
    'bk_wlamp': ('SOLID', 1, 200),
    'bk_mist': ('MIST', 0, 0),
    'bk_tele': ('MIST', 8, 0),
    'bk_clip': ('PLAYERCLIP', 128, 0),
    'sky_bk': ('SOLID', 4, 0),
    'water_bk': ('WATER', 8, 0),
    'lava_bk': ('LAVA', 9, 150),
    'slime_bk': ('SLIME', 9, 80),
    **{f'bk_z{k}_strp': ('SOLID', 1, 100) for k in range(8)},
}


def _q2_axes(n):
    """Nearest axial Valve 220 (U, V) pair matching ericw-tools `texture_axis_t`."""
    L = math.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2])
    nx, ny, nz = (n[0] / L, n[1] / L, n[2] / L) if L > 0 else (0.0, 0.0, 1.0)
    best, best_uv = -1e18, ((1, 0, 0), (0, -1, 0))
    for an, u, v in _Q2_BASEAXIS:
        dot = nx * an[0] + ny * an[1] + nz * an[2]
        if dot > best:
            best, best_uv = dot, (u, v)
    return best_uv


def _load_q2tex():
    """Import `qmap/q2tex.py` if reachable (without requiring numpy/PIL)."""
    try:
        import q2tex
        return q2tex
    except ImportError:
        pass
    candidates = []
    if os.environ.get('QMAP_CORE'):
        candidates.append(os.environ['QMAP_CORE'])
    if '__file__' in globals() and globals()['__file__']:
        here = os.path.dirname(os.path.abspath(globals()['__file__']))
        candidates.append(os.path.join(here, '..', 'qmap'))
        candidates.append(os.path.join(here, 'qmap'))
    for cand in candidates:
        if os.path.isfile(os.path.join(cand, 'q2tex.py')):
            if cand not in sys.path:
                sys.path.insert(0, cand)
            try:
                import q2tex
                return q2tex
            except ImportError:
                pass
    return None


def _q2_normalize_fallback_contents(raw_c):
    """Normalize `.wal_json` `contents` (str, list, or int bitmask) without `qmap/q2tex.py`."""
    if raw_c is None or raw_c == '' or raw_c == []:
        return 'SOLID'
    if isinstance(raw_c, int) and not isinstance(raw_c, bool):
        names = [name for name, bit in _Q2_FALLBACK_CONTENTS_BITS.items() if raw_c & bit]
        return (names[0] if len(names) == 1 else names) if names else 'SOLID'
    if isinstance(raw_c, str):
        return raw_c.strip().upper() or 'SOLID'
    if isinstance(raw_c, (list, tuple)):
        names = []
        seen = set()
        for x in raw_c:
            if isinstance(x, int) and not isinstance(x, bool):
                for name, bit in _Q2_FALLBACK_CONTENTS_BITS.items():
                    if (x & bit) and name not in seen:
                        seen.add(name)
                        names.append(name)
            else:
                s = str(x).strip().upper()
                if s and s not in seen:
                    seen.add(s)
                    names.append(s)
        return (names[0] if len(names) == 1 else names) if names else 'SOLID'
    return 'SOLID'


def _q2_mist_override_suffix(tex_map_name, mist=False):
    """Return ` ' <contents> <flags> <value>'` for per-instance Q2 MIST|DETAIL overrides, or `''`.

    Ordinary faces (`mist=False`) always return `''` so `qbsp` inherits contents/flags/value from
    `.wal_json` (`qbsp/map.cc:856-860`). Non-solid decorative faces (`mist=True`) omit trailing ints
    when the texture's sidecar already carries `MIST`, and otherwise emit `CONTENTS_MIST | DETAIL`
    while preserving sidecar `flags` and `value` (e.g. `SURF_LIGHT` on dual-use `bk_wlamp`).
    """
    if not mist:
        return ''
    if tex_map_name in _Q2_OVERRIDE_CACHE:
        return _Q2_OVERRIDE_CACHE[tex_map_name]
    q2tex = _load_q2tex()
    if q2tex is not None:
        ints = q2tex.face_override_ints(
            tex_map_name,
            contents=('MIST', 'DETAIL'),
            search_paths=_Q2_TEX_SEARCH_PATHS,
        )
    else:
        # Standalone fallback when `qmap/q2tex.py` is not on sys.path
        ints = None
        rel = tex_map_name.replace('\\', '/').lstrip('/')
        meta = None
        for root in _Q2_TEX_SEARCH_PATHS:
            if not root:
                continue
            cand = os.path.join(root, 'textures', f'{rel}.wal_json')
            if os.path.isfile(cand):
                try:
                    with open(cand, encoding='utf-8') as fh:
                        meta = json.load(fh)
                    break
                except (OSError, ValueError):
                    pass
        if isinstance(meta, dict):
            c_norm = _q2_normalize_fallback_contents(meta.get('contents'))
            c_names = [c_norm] if isinstance(c_norm, str) else list(c_norm)
            if 'MIST' not in c_names:
                f_raw = meta.get('flags', ())
                if isinstance(f_raw, int) and not isinstance(f_raw, bool):
                    f_mask = f_raw
                else:
                    f_list = [f_raw] if isinstance(f_raw, str) else list(f_raw or ())
                    f_mask = 0
                    for fn in f_list:
                        if isinstance(fn, int) and not isinstance(fn, bool):
                            f_mask |= fn
                        else:
                            f_mask |= _Q2_FALLBACK_SURF_BITS.get(str(fn).strip().upper(), 0)
                ints = (_Q2_FALLBACK_MIST_DETAIL, f_mask, int(meta.get('value', 0) or 0))
        else:
            leaf = rel.rsplit('/', 1)[-1]
            bc, bf, bv = _Q2_FALLBACK_BLOCKOUT.get(leaf, ('SOLID', 0, 0))
            if bc != 'MIST':
                ints = (_Q2_FALLBACK_MIST_DETAIL, bf, bv)
    suf = '' if ints is None else f' {ints[0]} {ints[1]} {ints[2]}'
    _Q2_OVERRIDE_CACHE[tex_map_name] = suf
    return suf


def _q2_init_search_paths(path=None):
    """Populate `_Q2_TEX_SEARCH_PATHS` from `Q2_PATH`, `path`'s directory/parent, and cwd."""
    global _Q2_TEX_SEARCH_PATHS
    search = []
    if path is not None:
        map_dir = os.path.dirname(os.path.abspath(path))
        search.extend((map_dir, os.path.dirname(map_dir)))
    if os.environ.get('Q2_PATH'):
        search.insert(0, os.path.abspath(os.environ['Q2_PATH']))
    cwd = os.getcwd()
    if cwd not in search:
        search.append(cwd)
    _Q2_TEX_SEARCH_PATHS = tuple(search)


def _q2_tex_contents(tex_map_name):
    """Resolve Q2 `.wal_json` `contents` for `tex_map_name` (matching qbsp's sidecar lookup)."""
    q2tex = _load_q2tex()
    if q2tex is not None:
        return q2tex.texture_contents(tex_map_name, search_paths=_Q2_TEX_SEARCH_PATHS)
    rel = tex_map_name.replace('\\', '/').lstrip('/')
    for root in _Q2_TEX_SEARCH_PATHS:
        if not root:
            continue
        cand = os.path.join(root, 'textures', f'{rel}.wal_json')
        if os.path.isfile(cand):
            try:
                with open(cand, encoding='utf-8') as fh:
                    meta = json.load(fh)
                if isinstance(meta, dict):
                    return _q2_normalize_fallback_contents(meta.get('contents'))
            except (OSError, ValueError):
                pass
    leaf = rel.rsplit('/', 1)[-1]
    return _Q2_FALLBACK_BLOCKOUT.get(leaf, ('SOLID', 0, 0))[0]


def sface(n, p, tex, xo, yo, mist=False):
    """A face in the standard format (Q1) or axial Valve 220 format (Q2)."""
    P = _plane_pts(n, p)
    if _is_q2_mode():
        t = map_tex(tex)
        U, V = _q2_axes(n)
        suf = _q2_mist_override_suffix(t, mist=mist)
        return (' '.join('( %.3f %.3f %.3f )' % q for q in P) +
                f' {t} [ {U[0]} {U[1]} {U[2]} {xo:g} ] [ {V[0]} {V[1]} {V[2]} {yo:g} ] 0 1 1{suf}')
    return ' '.join('( %.3f %.3f %.3f )' % q for q in P) + f' {tex} {xo:g} {yo:g} 0 1 1'


def _q2_clip_override_suffix(tex_map_name):
    """Return `''` when an on-disk `.wal_json` already gives `tex_map_name` pure `PLAYERCLIP` +
    `NODRAW` (letting `qbsp` inherit the sidecar), and otherwise return explicit
    ` ' <PLAYERCLIP|DETAIL> <NODRAW> 0'` so clip brushes stay invisible and player-only even
    when a custom Q2 `TEXSET` omits `bk_clip.wal_json`."""
    key = ('clip', tex_map_name)
    if key in _Q2_OVERRIDE_CACHE:
        return _Q2_OVERRIDE_CACHE[key]
    q2tex = _load_q2tex()
    meta = None
    if q2tex is not None:
        meta = q2tex.load_wal_json(tex_map_name, search_paths=_Q2_TEX_SEARCH_PATHS)
    else:
        rel = tex_map_name.replace('\\', '/').lstrip('/')
        for root in _Q2_TEX_SEARCH_PATHS:
            if not root:
                continue
            cand = os.path.join(root, 'textures', f'{rel}.wal_json')
            if os.path.isfile(cand):
                try:
                    with open(cand, encoding='utf-8') as fh:
                        loaded = json.load(fh)
                    if isinstance(loaded, dict):
                        meta = loaded
                        break
                except (OSError, ValueError):
                    pass
    suf = f' {_Q2_CLIP_CONTENTS} {_Q2_CLIP_SURF} 0'
    if isinstance(meta, dict):
        c_norm = _q2_normalize_fallback_contents(meta.get('contents'))
        c_set = {c_norm} if isinstance(c_norm, str) else set(c_norm)
        f_raw = meta.get('flags', ())
        if isinstance(f_raw, int) and not isinstance(f_raw, bool):
            f_mask = f_raw
        else:
            f_list = [f_raw] if isinstance(f_raw, str) else list(f_raw or ())
            f_mask = 0
            for fn in f_list:
                if isinstance(fn, int) and not isinstance(fn, bool):
                    f_mask |= fn
                else:
                    f_mask |= _Q2_FALLBACK_SURF_BITS.get(str(fn).strip().upper(), 0)
        val = int(meta.get('value', 0) or 0)
        if c_set <= {'PLAYERCLIP', 'DETAIL'} and 'PLAYERCLIP' in c_set and f_mask == _Q2_CLIP_SURF and val == 0:
            suf = ''
    _Q2_OVERRIDE_CACHE[key] = suf
    return suf


def _clip_face(n, p):
    """Invisible player-only clip face: Q1 `clip` texture, or Q2 `bk_clip` (inheriting on-disk
    `PLAYERCLIP` + `NODRAW` `.wal_json` when present, else emitting explicit
    `CONTENTS_PLAYERCLIP | CONTENTS_DETAIL` and `SURF_NODRAW`)."""
    P = _plane_pts(n, p)
    if _is_q2_mode():
        t = map_tex('bk_clip')
        U, V = _q2_axes(n)
        suf = _q2_clip_override_suffix(t)
        return (' '.join('( %.3f %.3f %.3f )' % q for q in P) +
                f' {t} [ {U[0]} {U[1]} {U[2]} 0 ] [ {V[0]} {V[1]} {V[2]} 0 ] 0 1 1{suf}')
    return ' '.join('( %.3f %.3f %.3f )' % q for q in P) + ' clip 0 0 0 1 1'


def vface(n, p, tex, U, uoff, V, voff, su=1, sv=1, mist=False):
    """A face in Valve 220 format: texture axes U (across) and V (down) set explicitly, so a texture
    runs along an angled wall or a slope without stretching. qbsp reads the format per face."""
    P = _plane_pts(n, p)
    if _is_q2_mode():
        t = map_tex(tex)
        suf = _q2_mist_override_suffix(t, mist=mist)
        return (' '.join('( %.3f %.3f %.3f )' % q for q in P) +
                f' {t} [ {U[0]:.6f} {U[1]:.6f} {U[2]:.6f} {uoff:.3f} ] [ {V[0]:.6f} {V[1]:.6f} {V[2]:.6f} {voff:.3f} ] 0 {su:.6f} {sv:.6f}{suf}')
    return (' '.join('( %.3f %.3f %.3f )' % q for q in P) +
            f' {tex} [ {U[0]:.6f} {U[1]:.6f} {U[2]:.6f} {uoff:.3f} ] [ {V[0]:.6f} {V[1]:.6f} {V[2]:.6f} {voff:.3f} ] 0 {su:.6f} {sv:.6f}')


def profile_brush(points, axis, normal0, normal1, tex, local=True, texture_bounds=None, mist=False,
                  side_tex=None, fit=False, tex_px=64, broad_axis='z',
                  face_normal=None, center=False, world_u=False, world_v=None):
    """Convex CCW (across, Z) extrusion, with per-face local texture anchors by default.
    Primary faces get `tex`; non-primary faces get `side_tex` when set:
      - If `face_normal=(nx, ny, nz)` is set (e.g. `func_button` front face or `func_plat` top
        deck `(0, 0, 1)`), only faces aligned with `face_normal` (dot >= 0.9) are primary.
      - Otherwise `broad_axis` selects primary faces (`'z'` top/bottom, `'x'` ±X, `'y'` ±Y,
        `'xy'` all vertical faces).
    UV options on primary faces (mutually exclusive):
      - `fit=True`: stretches a single tile of `tex` (WAD `(width, height)` `tex_px`) independently
        along U and V via Valve 220 (anisotropic scaling — unlike `fit_u`, which rounds to whole
        tiles, or `panel()`, which scales uniformly).
      - `center=True` (uses `tex_px`) or `center=128`/`(w, h)`: centers a single tile at 1:1 scale
        so `(w/2, h/2)` lands on the face midpoint.
      - `world_u=True`: keeps horizontal U world-aligned (`xo=0`) and vertical V anchored to
        `world_v` (a numeric offset or `callable(normal) -> offset`; defaults to `lower[2] + 32`
        when `None`; `write_map()` passes a per-face lookup of `wall_anchor(th) % WALL_PERIOD`
        from the air outside each vertical face so disguised wall doors match surrounding world
        masonry in both U and V), with `(0, 0)` on horizontal faces."""
    def point(across, normal, height):
        return (across, normal, height) if axis == 'x' else (normal, across, height)

    vertices = [point(across, normal, height) for across, height in points for normal in (normal0, normal1)]
    lower = [min(vertex[coordinate] for vertex in vertices) for coordinate in range(3)]
    upper = [max(vertex[coordinate] for vertex in vertices) for coordinate in range(3)]
    if texture_bounds is not None:
        lower, upper = texture_bounds
    if fit:
        pw, ph = _normalize_fit_px(tex_px)
    if center is False or center is None:
        center_px = None
    elif center is True:
        center_px = _normalize_fit_px(tex_px)
    else:
        center_px = _normalize_fit_px(center)
    if fit and center_px is not None:
        raise ValueError('profile_brush cannot combine fit=True and center=...')
    if world_u and fit:
        raise ValueError('profile_brush cannot combine world_u=True and fit=True')
    if world_u and center_px is not None:
        raise ValueError('profile_brush cannot combine world_u=True and center=...')
    fn_unit = None
    if face_normal is not None:
        fn_len = math.hypot(face_normal[0], face_normal[1], face_normal[2])
        if fn_len <= 1e-6:
            raise ValueError(f'face_normal must be non-zero, got {face_normal!r}')
        fn_unit = (face_normal[0] / fn_len, face_normal[1] / fn_len, face_normal[2] / fn_len)

    def face(normal, position):
        is_z = abs(normal[2]) >= max(abs(normal[0]), abs(normal[1]))
        is_x = (not is_z) and abs(normal[0]) >= abs(normal[1])
        if fn_unit is not None:
            nlen = math.hypot(normal[0], normal[1], normal[2])
            primary = (
                nlen > 1e-6
                and (normal[0] * fn_unit[0] + normal[1] * fn_unit[1] + normal[2] * fn_unit[2]) / nlen >= 0.9
            )
        else:
            primary = (is_z if broad_axis == 'z'
                       else (is_x if broad_axis == 'x'
                             else ((not is_z and not is_x) if broad_axis == 'y' else (not is_z))))
        ftex = tex if (primary or side_tex is None) else side_tex
        if fit and primary:
            if is_z:
                su, sv = (upper[0] - lower[0]) / pw, (upper[1] - lower[1]) / ph
                return vface(normal, position, ftex, (1, 0, 0), -lower[0] / su,
                             (0, -1, 0), upper[1] / sv, su=su, sv=sv, mist=mist)
            if is_x:
                su, sv = (upper[1] - lower[1]) / pw, (upper[2] - lower[2]) / ph
                if normal[0] < 0:
                    return vface(normal, position, ftex, (0, -1, 0), upper[1] / su,
                                 (0, 0, -1), upper[2] / sv, su=su, sv=sv, mist=mist)
                return vface(normal, position, ftex, (0, 1, 0), -lower[1] / su,
                             (0, 0, -1), upper[2] / sv, su=su, sv=sv, mist=mist)
            su, sv = (upper[0] - lower[0]) / pw, (upper[2] - lower[2]) / ph
            if normal[1] > 0:
                return vface(normal, position, ftex, (-1, 0, 0), upper[0] / su,
                             (0, 0, -1), upper[2] / sv, su=su, sv=sv, mist=mist)
            return vface(normal, position, ftex, (1, 0, 0), -lower[0] / su,
                         (0, 0, -1), upper[2] / sv, su=su, sv=sv, mist=mist)
        if not local:
            return sface(normal, position, ftex, 0, 0, mist=mist)
        if center_px is not None and primary:
            cw, ch = center_px
            if is_z:
                offsets = (cw / 2.0 - (lower[0] + upper[0]) / 2.0 + 0.0,
                           ch / 2.0 + (lower[1] + upper[1]) / 2.0 + 0.0)
            elif is_x:
                if normal[0] < 0:
                    return vface(normal, position, ftex,
                                 (0, -1, 0), cw / 2.0 + (lower[1] + upper[1]) / 2.0 + 0.0,
                                 (0, 0, -1), ch / 2.0 + (lower[2] + upper[2]) / 2.0 + 0.0,
                                 su=1, sv=1, mist=mist)
                offsets = (cw / 2.0 - (lower[1] + upper[1]) / 2.0 + 0.0,
                           ch / 2.0 + (lower[2] + upper[2]) / 2.0 + 0.0)
            else:
                if normal[1] > 0:
                    return vface(normal, position, ftex,
                                 (-1, 0, 0), cw / 2.0 + (lower[0] + upper[0]) / 2.0 + 0.0,
                                 (0, 0, -1), ch / 2.0 + (lower[2] + upper[2]) / 2.0 + 0.0,
                                 su=1, sv=1, mist=mist)
                offsets = (cw / 2.0 - (lower[0] + upper[0]) / 2.0 + 0.0,
                           ch / 2.0 + (lower[2] + upper[2]) / 2.0 + 0.0)
        elif world_u:
            if is_z:
                offsets = (0, 0)
            else:
                v_off = world_v(normal) if callable(world_v) else world_v
                offsets = (0, (lower[2] + 32) if v_off is None else v_off)
        elif is_z:
            offsets = (-lower[0], upper[1])
        elif is_x:
            offsets = (-lower[1], upper[2])
        else:
            offsets = (-lower[0], upper[2])
        return sface(normal, position, ftex, *offsets, mist=mist)

    faces = []
    for start, end in zip(points, points[1:] + points[:1]):
        across_delta, height_delta = end[0] - start[0], end[1] - start[1]
        normal = (height_delta, 0, -across_delta) if axis == 'x' else (0, height_delta, -across_delta)
        faces.append(face(normal, point(start[0], normal0, start[1])))
    front = (0, -1, 0) if axis == 'x' else (-1, 0, 0)
    faces.append(face(front, point(points[0][0], normal0, points[0][1])))
    faces.append(face(tuple(-value for value in front), point(points[0][0], normal1, points[0][1])))
    return '{\n' + '\n'.join(faces) + '\n}'


def detail_pieces():
    """b12: per-face texturing. Each wall piece is cut at every band edge of every
    neighbouring air, then EACH SIDE FACE is textured from the air it looks at:
    room air gets that room's bands (kickplate / frieze / glass / cornice), air that
    belongs only to a doorway gets one plain stone (the doorway's room) so passage
    reveals read as a single surface. Kickplate follows stairs up and down.
    Yields (i, j, a, b, kind, top_tex, bot_tex, faces[4]) with faces = (tex, yoff) or None."""
    air = [[_air(cols[i][j]) for j in range(NY)] for i in range(NX)]
    # 'ceil_slope' is the stepped stand-in for sloped/gabled/vaulted ceilings (never written as
    # brushes); the real ceiling wedge sits above the stepped Z over part of each cell, so wall
    # faces beside it must see room air up to top_z (with nocap=True) rather than falling back to
    # brush_text()'s ceiling texture on exposed triangular wall slivers under the slope.
    # 'stair_step' is the midpoint-sampled 16u stand-in for off-grid stairs (run % C != 0): a cell
    # straddling two steps can sit 16u above the lower real tread on part of the cell (run >= C so
    # consecutive steps differ by at most 16u), so lower each 'stair_step' top by 16u in wall_air
    # (dropping empty segments) so exposed wall slivers get room bands instead of ceiling fallbacks.
    # 'lamp' is an 8u ceiling fixture box: ignore it in wall_air so an intentional wall-adjacent
    # lamp() still lets the neighbouring wall anchor its 16u cornice to the true room ceiling
    # above the fixture instead of dropping the cornice 8u out of phase.
    def _wall_col(col):
        out = []
        for a, b, m in col:
            if m in ('ceil_slope', 'lamp'):
                continue
            if m == 'stair_step':
                if b - 16 > a:
                    out.append((a, b - 16, m))
                continue
            out.append((a, b, m))
        return out

    wall_air = [[_air(_wall_col(cols[i][j])) for j in range(NY)] for i in range(NX)]
    zmap = resolve_themes()

    def solid_at(i, j, z):
        return 0 <= i < NX and 0 <= j < NY and not any(f < z < c for f, c in air[i][j])

    def info(p, q, f, c):
        mats = {(a2, b2): m2 for a2, b2, m2 in cols[p][q]}
        th = room_theme(p, q, f, zmap)
        g = wall_grammar(th)
        cm = next((m2 for (a2, b2), m2 in mats.items() if a2 == c), None)
        fm = next((m2 for (a2, b2), m2 in mats.items() if b2 == f), None)
        if fm != 'stair_step' and any(m2 == 'stair_step' and b2 - 16 == f for (a2, b2), m2 in mats.items()):
            fm = 'stair_step'
        has_slope = cm == 'ceil_slope' or any(
            m2 == 'ceil_slope' and a2 < c and b2 > f for (a2, b2), m2 in mats.items()
        )
        nocap = (not g['cornice']) or cm in ('bridge', 'lamp') or has_slope or (p, q, c) in NOCAP
        tz = effective_trim_z(th, f, c)
        cx_, cy_ = XMIN + p * C + C / 2, YMIN + q * C + C / 2
        # Catch the first 16u cell (d=0) of every ramp, where ramp() writes no 'ramp' stand-in
        # because h == z0; require exact f == rz0 so a stacked mezzanine above rz0 never matches.
        in_ramp = any(r[0] <= cx_ <= r[2] and r[1] <= cy_ <= r[3] and f == rz0
                      for r, _, _, rz0, _, _ in RAMPS)
        if fm == 'ramp' or in_ramp:
            return dict(f=f, c=c, th=th, sz=10 ** 6, nocap=nocap, foot=None,
                        door=door_only(p, q, f), tz=tz, ramp=True, sill=g['sill'], arch=g['architrave'])
        bh = g['base_h']
        if fm == 'bridge' or bh <= 0:
            foot = None
        elif fm in ('stair', 'stair_step') and th not in STEP_KICK:
            rf = room_floor(p, q, f)
            foot = rf + bh if rf + bh > f else None     # level with the room floor; steps climb in front
        else:
            foot = f + bh
            if th not in STEP_KICK and room_floor(p, q, f) < f:
                foot = None          # no kickplate on raised platforms (dais, landing, mezzanine, lofts)
            sunk = [z0 for z0, z1, th2, dr in rooms.get((p, q), []) if not dr and f < z0 <= f + bh]
            if foot is not None and sunk:
                foot = max(sunk) + bh  # sunken channel: the kickplate stays level with the room's
        return dict(f=f, c=c, th=th, sz=effective_strip_z(th, f, p, q), nocap=nocap, foot=foot,
                    door=door_only(p, q, f), tz=tz, sill=g['sill'], arch=g['architrave'])

    def proxy(i, j, d, n, a, b):
        """Room air in front of a coplanar wall next to this door-only face (flush door):
        its bands continue across this face."""
        di, dj = DIRS[d]
        ai, aj = dj, di
        zm = (max(n['f'], a) + min(n['c'], b)) / 2
        for k in range(1, 9):
            for s in (1, -1):
                if not all(solid_at(i + s * t * ai, j + s * t * aj, zm) for t in range(1, k + 1)):
                    continue
                p, q = i + s * k * ai + di, j + s * k * aj + dj
                if not (0 <= p < NX and 0 <= q < NY):
                    continue
                for f2, c2 in wall_air[p][q]:
                    if f2 < n['c'] and c2 > n['f'] and not door_only(p, q, f2):
                        return info(p, q, f2, c2)
        return None

    def band_cuts(n):
        cs = {n['f'], n['c']}
        if n['foot'] is not None:
            cs.add(n['foot'])
        if not n['nocap']:
            cs.add(n['c'] - 16)
        if n['f'] <= n['sz'] and n['sz'] + 16 < n['c']:
            cs |= {n['sz'], n['sz'] + 16}
        if n['tz'] is not None and n['f'] <= n['tz'] and n['tz'] + TRIM_H < n['c'] - 16:
            cs |= {n['tz'], n['tz'] + TRIM_H}
        gz = GLASS_Z.get(n['th'])
        if gz is not None and n['f'] + 32 <= gz and gz + 96 <= n['c'] - 16:
            cs |= {gz, gz + 96}
        return cs

    EXTRA['world'], EXTRA['skin'], EXTRA['detail'] = [], [], []
    for i in range(NX):
        for j in range(NY):
            for a, b, m in cols[i][j]:
                if m in ('ramp', 'diag', 'ceil_slope', 'stair_step'):
                    continue                              # stand-ins: ramp / prism / sloped-ceil / off-grid stair brush is written instead
                own = {(f, c): room_theme(i, j, f, zmap) for f, c in air[i][j]}
                ztop = next((t for (f, c), t in own.items() if f == b), None)
                zbot = next((t for (f, c), t in own.items() if c == a), None)
                nbs = []                                  # per direction: list of air infos overlapping [a, b]
                for di, dj in DIRS:
                    p, q = i + di, j + dj
                    lst = []
                    if 0 <= p < NX and 0 <= q < NY:
                        lst = [info(p, q, f, c) for f, c in wall_air[p][q] if f < b and c > a]
                        for n in lst:
                            if n['door'] and m is None:
                                n['proxy'] = proxy(i, j, len(nbs), n, a, b)
                    nbs.append(lst)
                allair = [n for lst in nbs for n in lst]
                act = [n for n in allair if not n['door']]
                zside = (act or allair)[0]['th'] if allair else (zmap[i][j] or 'room')
                if m is not None:
                    faces = []
                    for lst in nbs:
                        if not lst:
                            faces.append(None)
                            continue
                        n = max(lst, key=lambda n: min(n['c'], b) - max(n['f'], a))
                        t = textures(m, n['th'], None)[2]
                        if m == 'ledge':
                            yo = ZONE_FLOOR.get(n['th'], 0) % 128
                        elif m == 'rail':
                            yo = a % PERIOD['base']
                        else:
                            yo = b % 128
                        faces.append((t, yo))
                    yield (i, j, a, b, m, textures(m, ztop or zside, None)[0],
                           textures(m, zbot or zside, None)[1], faces)
                    continue
                cuts = {a, b}
                for n in allair:
                    cuts |= {n['f'], n['c']}
                    if not n['door']:
                        cuts |= band_cuts(n)
                    elif n.get('proxy'):
                        cuts |= {z for z in band_cuts(n['proxy']) if n['f'] < z < n['c']}
                def wants_sill(n):
                    if n['door']:
                        n = n.get('proxy') or n
                    return n.get('sill', True)
                # Mirrors the face role chain below (step-edge, cornice, sill, base, strp, architrave)
                # so a + 16 is only cut when at least one face will render as architrave.
                def wants_arch(n):
                    if n['door']:
                        n = n.get('proxy')
                        if not n:
                            return False
                    if not n.get('arch', True):
                        return False
                    mid_ = a + 8
                    if not (n['f'] < mid_ < n['c']):
                        return False
                    if ztop is not None and ztop == n['th'] and b - max(n['f'], a) <= 16:
                        return False
                    if mid_ >= n['c'] - 16 and not n['nocap']:
                        return False
                    if ztop is not None and n.get('sill', True) and b - 16 <= mid_ < b and n['f'] < b and (n['f'] < b - 16 or ztop != n['th']):
                        return False
                    if n['foot'] is not None and mid_ < n['foot']:
                        return False
                    if n['sz'] <= mid_ < n['sz'] + 16:
                        return False
                    return n['c'] > a + 16 or zbot != n['th']
                if ztop is not None and a < b - 16 and (
                        any(wants_sill(n) for n in allair) if allair else wall_grammar(ztop)['sill']):
                    cuts.add(b - 16)                      # sill band under a raised opening
                if zbot is not None and a < b - 16 and (i, j, a) not in NOARCH and any(wants_arch(n) for n in allair):
                    cuts.add(a + 16)                      # architrave lintel at bottom of an overhang
                cuts = sorted(z for z in cuts if a <= z <= b)
                for p, q in zip(cuts, cuts[1:]):
                    mid = (p + q) / 2
                    faces = []
                    for d, lst in enumerate(nbs):
                        n = next((n for n in lst if n['f'] < mid < n['c']), None)
                        if n is None:
                            faces.append(None)
                            continue
                        if n['door']:
                            P = n.get('proxy')
                            if P and P['f'] < mid < P['c']:
                                n = P                      # flush with a room wall: carry its bands across
                            else:
                                th = n['th']
                                faces.append((textures('wall', th, 'wall')[2],
                                              wall_anchor(th) % WALL_PERIOD.get(zone(th), 128)))
                                continue
                        th = n['th']
                        f, c, sz = n['f'], n['c'], n['sz']
                        gz = GLASS_Z.get(th)
                        di, dj = DIRS[d]
                        if ztop is not None and ztop == n['th'] and q == b and f < b and b - max(f, a) <= 16:
                            faces.append((textures('stair', th, None)[2], b % 16))   # a raised floor's edge only a step tall reads as a step
                            continue
                        if mid >= c - 16 and not n['nocap']:
                            role, anc = 'trim', c
                        elif ztop is not None and n.get('sill', True) and b - 16 <= mid < b and q == b and f < b and (f < b - 16 or ztop != n['th']):
                            role, anc = 'trim', b          # sill under a raised opening
                        elif n['foot'] is not None and mid < n['foot']:
                            role, anc = 'base', n['foot']
                        elif sz <= mid < sz + 16:
                            role, anc = 'strp', sz + 16      # (before band/architrave: never clobber a light strip)
                        elif zbot is not None and n.get('arch', True) and (i, j, a) not in NOARCH and a <= mid < a + 16 and p == a and (c > a + 16 or zbot != n['th']):
                            role, anc = 'trim', a + 16       # architrave lintel framing overhang/doorway bottoms
                        elif n['tz'] is not None and n['tz'] <= mid < n['tz'] + TRIM_H and n['tz'] + TRIM_H < c - 16:
                            role, anc = 'band', n['tz'] + TRIM_H     # string course / seam (TRIM_H tall)
                        elif (gz is not None and f + 32 <= gz and gz + 96 <= c - 16 and gz <= mid < gz + 96
                              and all(solid_at(i + k * dj, j + k * di, mid) and not solid_at(i + k * dj + di, j + k * di + dj, mid)
                                      for k in (-2, -1, 1, 2))):
                            role, anc = 'glass', gz + 96   # only on straight runs wide enough for a window
                        else:
                            role, anc = 'wall', wall_anchor(th)
                            if mid < SPLIT_Z.get(th, -10 ** 6):
                                role = 'wall_lo'           # stratified rooms: a different stone below the split
                        per = WALL_PERIOD.get(zone(th), 128) if role in ('wall', 'wall_lo') else PERIOD[role]
                        faces.append((textures('wall', th, role)[2], anc % per))
                    zt = ztop if q == b and ztop else None
                    zb = zbot if p == a and zbot else None
                    yield (i, j, p, q, 'wall', textures('wall', zt or zside, 'wall')[0],
                           textures('wall', zb or zside, 'wall')[1], faces)

    # ---- v3: ramps, their sloped bands, prisms (written as whole brushes, outside the grid) ----
    def air_info(x, y, zlo, zhi):
        p, q = int((x - XMIN) // C), int((y - YMIN) // C)
        if not (0 <= p < NX and 0 <= q < NY):
            return None
        best = None
        for f, c in air[p][q]:
            ov = min(c, zhi) - max(f, zlo)
            if ov > 0 and (best is None or ov > best[0]):
                best = (ov, f, c)
        return info(p, q, best[1], best[2]) if best else None

    # ---- off-grid stairs (e.g. run=24 on C=16): exact step brushes emitted outside the 16u grid ----
    offgrid_stairs = OFFGRID_STAIRS if 'OFFGRID_STAIRS' in globals() else ()
    for sr_all, axis, z_from, z_to, s_rev, run, base, s_flank in offgrid_stairs:
        x0, y0, x1, y1 = sr_all
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        pi = min(max(int((mx - XMIN) // C), 0), NX - 1)
        pj = min(max(int((my - YMIN) // C), 0), NY - 1)
        nt = air_info(mx, my, z_from, z_to + 64) or {'th': zmap[pi][pj] or 'room'}
        th = nt['th']
        wall_top, wall_bot, wall_side = textures('wall', th, 'wall')
        wall_yo = wall_anchor(th) % WALL_PERIOD.get(zone(th), 128)
        n_steps = (z_to - z_from) // 16

        def _offgrid_step_box(bx0, by0, bz0, bx1, by1, bz1, top_t, bot_t, side_t, side_yo):
            fx, fy = (0, 0)
            if top_t in FLOOR_OFFSET:
                fx, fy = FLOOR_OFFSET[top_t]
            elif _is_q2_mode() and top_t.rsplit('/', 1)[-1] in FLOOR_OFFSET:
                fx, fy = FLOOR_OFFSET[top_t.rsplit('/', 1)[-1]]
            fs = [
                sface((-1, 0, 0), (bx0, by0, bz0), side_t, 0, side_yo),
                sface((0, -1, 0), (bx0, by0, bz0), side_t, 0, side_yo),
                sface((0, 0, -1), (bx0, by0, bz0), bot_t, fx, fy),
                sface((0, 0, 1), (bx1, by1, bz1), top_t, fx, fy),
                sface((0, 1, 0), (bx1, by1, bz1), side_t, 0, side_yo),
                sface((1, 0, 0), (bx1, by1, bz1), side_t, 0, side_yo),
            ]
            return '{\n' + '\n'.join(fs) + '\n}'

        def _emit_offgrid_step(step_r, h_top, mat_top):
            bx0, by0, bx1, by1 = step_r
            zb_eff = BOT if base is None else base
            if zb_eff >= z_from:
                step_bot = min(zb_eff, h_top - 16)
            else:
                low_standin = [
                    a for ci, cj in _rect_midpoint_cells(step_r)
                    for a, _b, m in cols[ci][cj]
                    if m == 'stair_step' and a < z_from
                ]
                step_bot = min(low_standin) if low_standin else min(z_from, h_top - 16)
            if h_top - 16 > step_bot:
                EXTRA['world'].append(_offgrid_step_box(
                    bx0, by0, step_bot, bx1, by1, h_top - 16,
                    wall_top, wall_bot, wall_side, wall_yo,
                ))
            st_top, st_bot, st_side = textures(mat_top, th, None)
            EXTRA['skin'].append(_offgrid_step_box(
                bx0, by0, h_top - 16, bx1, by1, h_top,
                st_top, st_bot, st_side, h_top % 128,
            ))

        s_flanks = s_flank if isinstance(s_flank, tuple) else ((s_flank,) if s_flank else ())
        for k in range(n_steps):
            h = z_from + 16 * ((n_steps - k) if s_rev else (k + 1))
            step_r = ((x0 + run * k, y0, x0 + run * (k + 1), y1) if axis == 'x'
                      else (x0, y0 + run * k, x1, y0 + run * (k + 1)))
            _emit_offgrid_step(step_r, h, 'stair')
            for sf in s_flanks:
                for cc in range(1, (h - z_from) // 16):
                    s = 16 * cc
                    fr = {'-x': (step_r[0] - s, step_r[1], step_r[0] - s + 16, step_r[3]),
                          '+x': (step_r[2] + s - 16, step_r[1], step_r[2] + s, step_r[3]),
                          '-y': (step_r[0], step_r[1] - s, step_r[2], step_r[1] - s + 16),
                          '+y': (step_r[0], step_r[3] + s - 16, step_r[2], step_r[3] + s)}[sf]
                    _emit_offgrid_step(fr, h - s, 'flank')

    ramp_tex = RAMP_TEX if 'RAMP_TEX' in globals() else {}
    for rr, axis, sg, z0, z1, bands in RAMPS:
        x0, y0, x1, y1 = rr
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        nt = air_info(mx, my, z0, z1 + 64) or {'th': zmap[int((mx - XMIN) // C)][int((my - YMIN) // C)] or 'room'}
        th = nt['th']
        flr = ramp_tex.get((rr, axis, sg, z0, z1)) or textures('wall', th, 'wall')[0]
        side = textures('ledge', th, None)[2]
        side_anchor = wall_anchor(th) % WALL_PERIOD.get(zone(th), 128)
        rise = z1 - z0
        run = (x1 - x0) if axis == 'x' else (y1 - y0)
        h = (1, 0, 0) if axis == 'x' else (0, 1, 0)
        lo = ((x0, y0, z0) if sg > 0 else (x1, y0, z0)) if axis == 'x' else ((x0, y0, z0) if sg > 0 else (x0, y1, z0))
        top_n = (-sg * rise * h[0], -sg * rise * h[1], run)
        hi_n = (sg * h[0], sg * h[1], 0)
        hi_p = ((x1 if sg > 0 else x0), y0, z0) if axis == 'x' else (x0, (y1 if sg > 0 else y0), z0)
        lat = [((0, -1, 0), (x0, y0, z0)), ((0, 1, 0), (x0, y1, z0))] if axis == 'x' else \
              [((-1, 0, 0), (x0, y0, z0)), ((1, 0, 0), (x1, y0, z0))]
        # Probe adjacent air outside each lateral face: if a side is exposed to a differently-themed
        # room, slice off a 1-unit worldspawn veneer partitioned by contiguous adjacent rooms and their
        # wall bands (base/wall_lo/strp/wall/trim). The main ramp stays in EXTRA['skin'] so the walking
        # surface preserves FLOOR_MINLIGHT while exposed lateral walls match the neighbouring room's
        # bands and worldspawn lightmap with zero collision change.
        n_cells = int(run // C)
        side_runs = []
        any_exposed = False
        for n_, p_ in lat:
            ox_, oy_ = n_[0] * 8, n_[1] * 8
            cell_adj = []
            for k_ in range(n_cells):
                sx = (x0 + C / 2 + k_ * C) if axis == 'x' else (x0 if n_[0] < 0 else x1)
                sy = (y0 if n_[1] < 0 else y1) if axis == 'x' else (y0 + C / 2 + k_ * C)
                ai_ = air_info(sx + ox_, sy + oy_, z0, z1)
                if ai_ and ai_['th'] != th and not ai_['door']:
                    key_ = (ai_['th'], ai_['f'], ai_['c'], ai_['sz'], ai_['foot'], ai_['tz'], ai_['nocap'])
                    cell_adj.append((key_, ai_))
                else:
                    cell_adj.append((None, None))
            runs_ = []
            for k_, (key_, ai_) in enumerate(cell_adj):
                if runs_ and runs_[-1][2] == key_:
                    runs_[-1][1] = k_ + 1
                else:
                    runs_.append([k_, k_ + 1, key_, ai_])
            exp = any(r_[2] is not None for r_ in runs_)
            any_exposed |= exp
            side_runs.append((n_, p_, exp, runs_))
        if not any_exposed:
            fs = [sface((0, 0, -1), (x0, y0, z0), flr, 0, 0), sface(top_n, lo, flr, 0, 0),
                  sface(hi_n, hi_p, side, 0, side_anchor)] + [sface(n_, p_, side, 0, side_anchor) for n_, p_ in lat]
            EXTRA['skin'].append('{\n' + '\n'.join(fs) + '\n}')
        else:
            # Main walking wedge shrunk VENEER_THICK inward on exposed lateral side(s); stays in EXTRA['skin']!
            VENEER_THICK = 1
            lat_main = []
            for n_, p_, exp, _ in side_runs:
                mp = (p_[0] - n_[0] * (VENEER_THICK if exp else 0), p_[1] - n_[1] * (VENEER_THICK if exp else 0), p_[2])
                lat_main.append(sface(n_, mp, side, 0, side_anchor))
            fs = [sface((0, 0, -1), (x0, y0, z0), flr, 0, 0), sface(top_n, lo, flr, 0, 0),
                  sface(hi_n, hi_p, side, 0, side_anchor)] + lat_main
            EXTRA['skin'].append('{\n' + '\n'.join(fs) + '\n}')
            # VENEER_THICK outer veneer(s) on each exposed lateral side (exact union == original wedge!)
            for n_, p_, exp, runs_ in side_runs:
                if not exp:
                    continue
                in_p = (p_[0] - n_[0] * VENEER_THICK, p_[1] - n_[1] * VENEER_THICK, p_[2])
                in_n = (-n_[0], -n_[1], 0)
                for k_lo, k_hi, key_, adj in runs_:
                    r0 = (x0 if axis == 'x' else y0) + k_lo * C
                    r1 = (x0 if axis == 'x' else y0) + k_hi * C
                    zs0 = z0 + rise * ((r0 - (x0 if axis == 'x' else y0)) / run if sg > 0 else ((x1 if axis == 'x' else y1) - r0) / run)
                    zs1 = z0 + rise * ((r1 - (x0 if axis == 'x' else y0)) / run if sg > 0 else ((x1 if axis == 'x' else y1) - r1) / run)
                    z_lo_r, z_hi_r = min(zs0, zs1), max(zs0, zs1)
                    if z_hi_r <= z0 + 0.01:
                        continue
                    vcuts = [z0, z_hi_r] if adj is None else sorted({z0, z_hi_r} | {z for z in band_cuts(adj) if z0 < z < z_hi_r})
                    for za, zb in zip(vcuts, vcuts[1:]):
                        if zb <= za + 0.01:
                            continue
                        mid = (za + zb) / 2
                        if adj is None:
                            l_tex, l_yo = side, side_anchor
                        elif adj['f'] <= mid < adj['c']:
                            role, anc = band_role(adj, mid)
                            per = WALL_PERIOD.get(zone(adj['th']), 128) if role in ('wall', 'wall_lo') else PERIOD[role]
                            l_tex, l_yo = textures('wall', adj['th'], role)[2], anc % per
                        else:
                            l_tex = textures('wall', adj['th'], 'wall')[2]
                            l_yo = wall_anchor(adj['th']) % WALL_PERIOD.get(zone(adj['th']), 128)
                        vfs = [sface((0, 0, -1), (p_[0], p_[1], za), flr, 0, 0),
                               sface(n_, p_, l_tex, 0, l_yo),
                               sface(in_n, in_p, side, 0, side_anchor)]
                        if zb > z_lo_r - 0.01:
                            vfs.append(sface(top_n, lo, flr, 0, 0))
                        if zb < z_hi_r - 0.01:
                            vfs.append(sface((0, 0, 1), (p_[0], p_[1], zb), flr, 0, 0))
                        p_r0 = (r0, p_[1], za) if axis == 'x' else (p_[0], r0, za)
                        p_r1 = (r1, p_[1], za) if axis == 'x' else (p_[0], r1, za)
                        if zs0 > za + 0.01:
                            vfs.append(sface((-h[0], -h[1], 0), p_r0, side, 0, side_anchor))
                        if zs1 > za + 0.01:
                            vfs.append(sface((h[0], h[1], 0), p_r1, side, 0, side_anchor))
                        EXTRA['skin' if adj is None else 'world'].append('{\n' + '\n'.join(vfs) + '\n}')
        if not bands:
            continue
        # the rooms at the foot and at the head: the sloped strip runs from one's strip to the other's
        if axis == 'x':
            hd = (hi_p[0] + sg * 8, (y0 + y1) / 2)
            lo_c = (lo[0] - sg * 8, (y0 + y1) / 2)
        else:
            hd = ((x0 + x1) / 2, hi_p[1] + sg * 8)
            lo_c = ((x0 + x1) / 2, lo[1] - sg * 8)
        n0 = air_info(lo_c[0], lo_c[1], z0, z0 + 64)
        n1 = air_info(hd[0], hd[1], z1, z1 + 64)
        if not n0:
            continue
        g0 = wall_grammar(n0['th'])
        bands_ = []
        if g0['base_h'] > 0 and 'base' in g0['ramp_bands']:
            bands_.append((z0, z1, g0['base_h'], 'base'))     # kickplate above the slope
        if n0['sz'] < 10 ** 6 and 'strp' in g0['ramp_bands']:
            s0 = n0['sz']
            s1 = n1['sz'] if n1 and n1['sz'] < 10 ** 6 else z1 + (s0 - z0)
            bands_.append((s0, s1, 16, 'strp'))
        if not bands_:
            continue
        top_band = max(b_[1] + b_[2] for b_ in bands_)
        for (wn, wp) in lat:                                 # a wall along this side?
            ox, oy = wn[0] * 8, wn[1] * 8
            samples = [(x0 + C / 2 + k * C, (y0 if wn[1] < 0 else y1)) for k in range(int((x1 - x0) // C))] if axis == 'x' else \
                      [((x0 if wn[0] < 0 else x1), y0 + C / 2 + k * C) for k in range(int((y1 - y0) // C))]
            if not all(solid_at(int((sx + ox - XMIN) // C), int((sy + oy - YMIN) // C), zz)
                       for sx, sy in samples for zz in (z0 + 8, top_band - 8)):
                continue
            inward = (-wn[0], -wn[1], 0)
            fr = (wp[0] + inward[0] * 1, wp[1] + inward[1] * 1, 0)
            ends = [((-h[0], -h[1], 0), (x0, y0, 0)), ((h[0], h[1], 0), (x1, y1, 0))]
            for alo, ahi, hgt, role in bands_:
                R = ahi - alo
                Lb = math.hypot(run, R)
                ct, st = run / Lb, R / Lb
                U = (sg * h[0] * ct, sg * h[1] * ct, st)
                V = (sg * h[0] * st, sg * h[1] * st, -ct)
                tn = (-sg * R * h[0], -sg * R * h[1], run)
                tex = textures('wall', n0['th'], role)[2]
                pt = (lo[0], lo[1], alo + hgt)                # top edge at the foot: texture row 0
                voff = -(pt[0] * V[0] + pt[1] * V[1] + pt[2] * V[2]) / ct
                fs = [sface(wn, wp, EDGE_TEX, 0, 0, mist=True),
                      vface(inward, fr, tex, U, 0, V, voff % PERIOD[role], 1, ct, mist=True),
                      sface((-tn[0], -tn[1], -tn[2]), (lo[0], lo[1], alo), EDGE_TEX, 0, 0, mist=True),
                      sface(tn, (lo[0], lo[1], alo + hgt), EDGE_TEX, 0, 0, mist=True)] + \
                     [sface(n_, (p_[0], p_[1], 0), EDGE_TEX, 0, 0, mist=True) for n_, p_ in ends]
                EXTRA['detail'].append('{\n' + '\n'.join(fs) + '\n}')

    for p_idx, (P, z0, z1, kind) in enumerate(PRISMS):
        k_ = len(P)
        meta = PRISM_META[p_idx] if 'PRISM_META' in globals() and p_idx < len(PRISM_META) else {}
        wrap_u = bool(meta.get('wrap_u'))
        fit_u = bool(meta.get('fit_u'))
        u_per = meta.get('u_period')
        edge_uvs = meta.get('edge_uvs') or {}
        edge_planes = meta.get('edge_planes') or {}
        edge_lens = [math.hypot(P[(k + 1) % k_][0] - P[k][0], P[(k + 1) % k_][1] - P[k][1]) for k in range(k_)]
        perim = sum(edge_lens)
        if wrap_u and fit_u:
            per_t = u_per if u_per is not None else (64 if kind in ('pillar', 'pbase', 'pcap') else 128)
            wrap_su = perim / (max(1, round(perim / per_t)) * per_t)
        else:
            wrap_su = 1.0
        faces_ = []
        s_acc = 0.0
        for k in range(k_):
            (ax, ay), (bx, by) = P[k], P[(k + 1) % k_]
            L = edge_lens[k]
            ep = edge_planes.get(k)
            if ep is not None:
                enx, eny, epx, epy = ep
                n_ = (enx, eny, 0)
                U_ = (-eny, enx, 0)
                p_plane = (epx, epy)
            else:
                n_ = ((by - ay) / L, -(bx - ax) / L, 0)
                U_ = ((bx - ax) / L, (by - ay) / L, 0)
                p_plane = (ax, ay)
            mx_, my_ = (ax + bx) / 2, (ay + by) / 2
            # March outward in 8-unit steps past the prism's own 'diag' stand-in cells, stopping
            # immediately if we hit real solid so a chamfer never reads through a thin wall.
            ni = None
            for _d in (8, 16, 24, 32, 40):
                px_, py_ = mx_ + n_[0] * _d, my_ + n_[1] * _d
                pi_, pj_ = int((px_ - XMIN) // C), int((py_ - YMIN) // C)
                if not (0 <= pi_ < NX and 0 <= pj_ < NY):
                    break
                ni = air_info(px_, py_, z0, z1)
                if ni is not None:
                    break
                if not any(m2 == 'diag' and a2 < z1 and b2 > z0 for a2, b2, m2 in cols[pi_][pj_]):
                    break
            uv_spec = edge_uvs.get(k) if k in edge_uvs else ((s_acc, wrap_su) if wrap_u else None)
            faces_.append(((ax, ay), p_plane, n_, U_, ni, uv_spec))
            s_acc += L
        cuts = {z0, z1}
        for _, _, _, _, ni, _ in faces_:
            if ni and kind is None:
                cuts |= {z for z in band_cuts(ni) if z0 < z < z1}
        cuts = sorted(cuts)
        cx, cy = sum(p_[0] for p_ in P) / k_, sum(p_[1] for p_ in P) / k_
        tht = (air_info(cx, cy, z1, z1 + 64) or {'th': zmap[int((cx - XMIN) // C)][int((cy - YMIN) // C)] or 'room'})['th']
        thb = (air_info(cx, cy, z0 - 64, z0) or {'th': tht})['th']
        top_tex = textures(kind, tht, None)[0] if kind is not None else textures('wall', tht, 'wall')[0]
        bot_tex = textures(kind, thb, None)[1] if kind is not None else textures('wall', thb, 'wall')[1]
        for za, zb in zip(cuts, cuts[1:]):
            mid = (za + zb) / 2
            fs = [sface((0, 0, -1), (P[0][0], P[0][1], za), bot_tex, 0, 0),
                  sface((0, 0, 1), (P[0][0], P[0][1], zb), top_tex, 0, 0)]
            for (ax, ay), (epx, epy), n_, U, ni, uv_spec in faces_:
                if kind is not None:
                    tex = textures(kind, (ni or {'th': tht})['th'], None)[2]
                    voff = z0 % PERIOD['base'] if kind == 'rail' else z1 % 128
                elif ni is None or not (ni['f'] <= mid < ni['c']):
                    th2 = (ni or {'th': tht})['th']
                    tex, voff = textures('wall', th2, 'wall')[2], wall_anchor(th2) % WALL_PERIOD.get(zone(th2), 128)
                else:
                    role, anc = band_role(ni, mid)
                    per = WALL_PERIOD.get(zone(ni['th']), 128) if role in ('wall', 'wall_lo') else PERIOD[role]
                    tex, voff = textures('wall', ni['th'], role)[2], anc % per
                if uv_spec is not None:
                    u_start, su = uv_spec
                    uoff = (u_start - (ax * U[0] + ay * U[1])) / su
                    fs.append(vface(n_, (epx, epy, za), tex, U, uoff, (0, 0, -1), voff, su, 1))
                elif (kind is None or not _own_corner(kind)) and (abs(U[0]) > 0.999 or abs(U[1]) > 0.999):
                    fs.append(sface(n_, (epx, epy, za), tex, 0, voff))
                else:
                    fs.append(vface(n_, (epx, epy, za), tex, U, -(ax * U[0] + ay * U[1]) % 64, (0, 0, -1), voff, 1, 1))
            EXTRA['skin' if kind in ('pillar', 'pbase', 'pcap', 'crate') else 'world'].append('{\n' + '\n'.join(fs) + '\n}')

    # ---- non-box architecture: sloped/vaulted ceilings, pendant lamps, arch trims, trusses,
    #      buttresses, and diagonal ramps ----
    def _probe_theme(px, py, zlo, zhi, fallback):
        ai = air_info(px, py, zlo, zhi)
        if ai:
            return ai['th']
        pi, pj = min(max(int((px - XMIN) // C), 0), NX - 1), min(max(int((py - YMIN) // C), 0), NY - 1)
        return zmap[pi][pj] or fallback

    def _wall_side(n_, p_, px, py, zlo, zhi, fallback, force_tex=None):
        th_f = _probe_theme(px, py, zlo, zhi, fallback)
        if force_tex is not None:
            return sface(n_, p_, force_tex, 0, wall_anchor(th_f) % WALL_PERIOD.get(zone(th_f), 128))
        wt = textures('wall', th_f, 'wall')[2]
        wa = wall_anchor(th_f) % WALL_PERIOD.get(zone(th_f), 128)
        return sface(n_, p_, wt, 0, wa)

    for rr, axis, sg, z_lo, z_hi, top_z, tex, v_base in (SLOPED_CEILS if 'SLOPED_CEILS' in globals() else []):
        x0, y0, x1, y1 = rr
        mx, my = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        th = _probe_theme(mx, my, z_lo - 64, z_lo, 'room')
        ceil_tex = tex or textures('wall', th, 'wall')[1]
        is_sky = ceil_tex.rsplit('/', 1)[-1].lower().startswith('sky')
        side_force = ceil_tex if is_sky else None
        h = (1, 0, 0) if axis == 'x' else (0, 1, 0)
        run = (x1 - x0) if axis == 'x' else (y1 - y0)
        rise = z_hi - z_lo
        lo_c = (x0 if sg > 0 else x1) if axis == 'x' else (y0 if sg > 0 else y1)
        hi_c = (x1 if sg > 0 else x0) if axis == 'x' else (y1 if sg > 0 else y0)
        lo_p = (lo_c, y0, z_lo) if axis == 'x' else (x0, lo_c, z_lo)
        hi_p = (hi_c, y0, z_hi) if axis == 'x' else (x0, hi_c, z_hi)
        u0_p = (x0, y0, z_lo if sg > 0 else z_hi) if axis == 'x' else (x0, y0, z_lo if sg > 0 else z_hi)
        fs = [sface((0, 0, 1), (x0, y0, top_z), ceil_tex, 0, 0)]
        if rise <= 0.01:
            T = (0, 1, 0) if axis == 'x' else (1, 0, 0)
            S = (h[0], h[1], 0.0)
            voff = v_base - (u0_p[0] * S[0] + u0_p[1] * S[1])
            fs.append(vface((0, 0, -1), (x0, y0, z_lo), ceil_tex, T, 0, S, voff, 1, 1))
            fs.append(_wall_side((-h[0], -h[1], 0), (x0, y0, z_lo), x0 - h[0] * 8, y0 - h[1] * 8, z_lo, top_z, th, side_force))
            fs.append(_wall_side((h[0], h[1], 0), (x1, y1, z_lo), x1 + h[0] * 8, y1 + h[1] * 8, z_lo, top_z, th, side_force))
        else:
            bot_n = (sg * rise * h[0], sg * rise * h[1], -run)
            L = math.hypot(run, rise)
            T = (0, 1, 0) if axis == 'x' else (1, 0, 0)
            S = (h[0] * run / L, h[1] * run / L, sg * rise / L)
            voff = v_base - (u0_p[0] * S[0] + u0_p[1] * S[1] + u0_p[2] * S[2])
            fs.append(vface(bot_n, lo_p, ceil_tex, T, 0, S, voff, 1, 1))
            lo_mid = (lo_c - sg * 8, my) if axis == 'x' else (mx, lo_c - sg * 8)
            fs.append(_wall_side((-sg * h[0], -sg * h[1], 0), lo_p, lo_mid[0], lo_mid[1], z_lo, top_z, th, side_force))
            if top_z > z_hi + 0.01:
                hi_mid = (hi_c + sg * 8, my) if axis == 'x' else (mx, hi_c + sg * 8)
                fs.append(_wall_side((sg * h[0], sg * h[1], 0), hi_p, hi_mid[0], hi_mid[1], z_hi, top_z, th, side_force))
        if axis == 'x':
            fs.append(_wall_side((0, -1, 0), (x0, y0, z_lo), mx, y0 - 8, z_lo, top_z, th, side_force))
            fs.append(_wall_side((0, 1, 0), (x0, y1, z_lo), mx, y1 + 8, z_lo, top_z, th, side_force))
        else:
            fs.append(_wall_side((-1, 0, 0), (x0, y0, z_lo), x0 - 8, my, z_lo, top_z, th, side_force))
            fs.append(_wall_side((1, 0, 0), (x1, y0, z_lo), x1 + 8, my, z_lo, top_z, th, side_force))
        EXTRA['world'].append('{\n' + '\n'.join(fs) + '\n}')

    for px, py, z_mount, z_stem_top in (PENDANT_LAMPS if 'PENDANT_LAMPS' in globals() else []):
        ltop, lbot, lside = textures('lamp', 'room', None)
        x1_, y1_, z1_ = px - 16, py - 16, z_mount - 8
        x2_, y2_, z2_ = px + 16, py + 16, z_mount
        fs = [
            sface((-1, 0, 0), (x1_, y1_, z1_), lside, 0, 0, mist=True),
            sface((1, 0, 0), (x2_, y1_, z1_), lside, 0, 0, mist=True),
            sface((0, -1, 0), (x1_, y1_, z1_), lside, 0, 0, mist=True),
            sface((0, 1, 0), (x1_, y2_, z1_), lside, 0, 0, mist=True),
            sface((0, 0, -1), (x1_, y1_, z1_), lbot, -x1_, y2_, mist=True),
            sface((0, 0, 1), (x1_, y1_, z2_), ltop, -x1_, y2_, mist=True),
        ]
        EXTRA['detail'].append('{\n' + '\n'.join(fs) + '\n}')
        if z_stem_top > z_mount:
            st_z2 = z_stem_top + 4
            sfs = [
                sface((-1, 0, 0), (px - 4, py - 4, z_mount), lside, 0, 0, mist=True),
                sface((1, 0, 0), (px + 4, py - 4, z_mount), lside, 0, 0, mist=True),
                sface((0, -1, 0), (px - 4, py - 4, z_mount), lside, 0, 0, mist=True),
                sface((0, 1, 0), (px - 4, py + 4, z_mount), lside, 0, 0, mist=True),
                sface((0, 0, -1), (px - 4, py - 4, z_mount), lside, 0, 0, mist=True),
                sface((0, 0, 1), (px - 4, py - 4, st_z2), lside, 0, 0, mist=True),
            ]
            EXTRA['detail'].append('{\n' + '\n'.join(sfs) + '\n}')

    # Keep ring segment geometry (mouth depth, radial width, outward normal) in sync with
    # template/_core.py:_arch_trim_floor_protrusions() and qmap/check.py:check_arch_trims().
    for rr, axis, z_spring, z_crown, segs, depth, width, ttex in (ARCH_TRIMS if 'ARCH_TRIMS' in globals() else []):
        x0, y0, x1, y1 = rr
        u0, u1 = (x0, x1) if axis == 'x' else (y0, y1)
        v0, v1 = (y0, y1) if axis == 'x' else (x0, x1)
        mid = (u0 + u1) / 2.0
        half = (u1 - u0) / 2.0
        h_arch = z_crown - z_spring
        in_pts = []
        for k in range(segs + 1):
            ang = math.pi * (1.0 - k / segs)
            in_pts.append((mid + half * math.cos(ang), z_spring + h_arch * math.sin(ang)))
        h_ax = (1, 0, 0) if axis == 'x' else (0, 1, 0)
        p_ax = (0, 1, 0) if axis == 'x' else (1, 0, 0)
        for va, vb in ((v0 - depth, v0), (v1, v1 + depth)):
            for k in range(segs):
                ua, za = in_pts[k]
                ub, zb = in_pts[k + 1]
                du, dz = ub - ua, zb - za
                L = math.hypot(du, dz)
                if L < 1e-3:
                    continue
                # Inward normal of arch curve points downward/toward centre; outward goes into spandrel
                in_u, in_z = dz / L, -du / L
                out_u, out_z = -in_u, -in_z
                pt_in = (ua, va, za) if axis == 'x' else (va, ua, za)
                pt_out = (ua + out_u * width, va, za + out_z * width) if axis == 'x' else (va, ua + out_u * width, za + out_z * width)
                pt_a = (ua, va, za) if axis == 'x' else (va, ua, za)
                pt_b = (ub, va, zb) if axis == 'x' else (va, ub, zb)
                pt_va = (ua, va, za) if axis == 'x' else (va, ua, za)
                pt_vb = (ua, vb, za) if axis == 'x' else (vb, ua, za)
                U_seg = (h_ax[0] * du / L, h_ax[1] * du / L, dz / L)
                fs = [
                    vface((h_ax[0] * in_u, h_ax[1] * in_u, in_z), pt_in, ttex, U_seg, 0, p_ax, 0, 1, 1, mist=True),
                    vface((h_ax[0] * out_u, h_ax[1] * out_u, out_z), pt_out, ttex, U_seg, 0, p_ax, 0, 1, 1, mist=True),
                    sface((-h_ax[0] * du / L, -h_ax[1] * du / L, -dz / L), pt_a, ttex, 0, 0, mist=True),
                    sface((h_ax[0] * du / L, h_ax[1] * du / L, dz / L), pt_b, ttex, 0, 0, mist=True),
                    sface((-p_ax[0], -p_ax[1], 0), pt_va, ttex, 0, 0, mist=True),
                    sface((p_ax[0], p_ax[1], 0), pt_vb, ttex, 0, 0, mist=True),
                ]
                EXTRA['detail'].append('{\n' + '\n'.join(fs) + '\n}')

    def _emit_beam(bucket, axis, ua, za, ub, zb, v0, v1, bh, ttex, cap_lo=None, cap_hi=None,
                   omit_lo=False, omit_hi=False):
        """Emit a convex beam/rafter spanning u in [ua, ub], v in [v0, v1], vertical height bh."""
        du, dz = ub - ua, zb - za
        if du <= 0.01 or bh <= 0.01 or v1 <= v0 + 0.01:
            return
        is_mist = (bucket == 'detail')
        L = math.hypot(du, dz)
        h = (1, 0, 0) if axis == 'x' else (0, 1, 0)
        p_ax = (0, 1, 0) if axis == 'x' else (1, 0, 0)
        pt_bot = (ua, v0, za) if axis == 'x' else (v0, ua, za)
        pt_top = (ua, v0, za + bh) if axis == 'x' else (v0, ua, za + bh)
        pt_ua = (ua, v0, za) if axis == 'x' else (v0, ua, za)
        pt_ub = (ub, v0, zb) if axis == 'x' else (v0, ub, zb)
        pt_v0 = (ua, v0, za) if axis == 'x' else (v0, ua, za)
        pt_v1 = (ua, v1, za) if axis == 'x' else (v1, ua, za)
        U_b = (h[0] * du / L, h[1] * du / L, dz / L)
        bot_n = (dz * h[0], dz * h[1], -du)
        top_n = (-dz * h[0], -dz * h[1], du)
        fs = [
            vface(bot_n, pt_bot, ttex, U_b, 0, p_ax, 0, 1, 1, mist=is_mist),
            vface(top_n, pt_top, ttex, U_b, 0, p_ax, 0, 1, 1, mist=is_mist),
            sface((-p_ax[0], -p_ax[1], 0), pt_v0, ttex, 0, 0, mist=is_mist),
            sface((p_ax[0], p_ax[1], 0), pt_v1, ttex, 0, 0, mist=is_mist),
        ]
        if not omit_lo:
            fs.append(sface((-h[0], -h[1], 0), pt_ua, ttex, 0, 0, mist=is_mist))
        if not omit_hi:
            fs.append(sface((h[0], h[1], 0), pt_ub, ttex, 0, 0, mist=is_mist))
        if cap_lo is not None:
            fs.append(sface((0, 0, -1), (ua, v0, cap_lo) if axis == 'x' else (v0, ua, cap_lo), ttex, 0, 0, mist=is_mist))
        if cap_hi is not None:
            fs.append(sface((0, 0, 1), (ua, v0, cap_hi) if axis == 'x' else (v0, ua, cap_hi), ttex, 0, 0, mist=is_mist))
        EXTRA[bucket].append('{\n' + '\n'.join(fs) + '\n}')

    for rr, axis, z_bot, z_top, beam_h, knee, tie, tex, solid in (TRUSSES if 'TRUSSES' in globals() else []):
        x0, y0, x1, y1 = rr
        u0, u1 = (x0, x1) if axis == 'x' else (y0, y1)
        v0, v1 = (y0, y1) if axis == 'x' else (x0, x1)
        u_mid = (u0 + u1) / 2.0
        ttex = tex or EDGE_TEX
        bucket = 'world' if solid else 'detail'
        if tie:
            _emit_beam(bucket, axis, u0, z_bot, u1, z_bot, v0, v1, beam_h, ttex)
        if z_top > z_bot + beam_h + 0.01:
            _emit_beam(bucket, axis, u0, z_bot, u_mid, z_top - beam_h, v0, v1, beam_h, ttex)
            _emit_beam(bucket, axis, u_mid, z_top - beam_h, u1, z_bot, v0, v1, beam_h, ttex)
            if tie and z_top - z_bot >= beam_h * 2 + 16:
                kw = beam_h / 2.0
                _emit_beam(bucket, axis, u_mid - kw, z_bot + beam_h, u_mid + kw, z_bot + beam_h, v0, v1,
                           z_top - z_bot - beam_h * 2, ttex)
        if knee > 0:
            _emit_beam(bucket, axis, u0, z_bot - knee, u0 + knee, z_bot, v0, v1, beam_h, ttex,
                       cap_hi=z_bot, omit_hi=True)
            _emit_beam(bucket, axis, u1 - knee, z_bot, u1, z_bot - knee, v0, v1, beam_h, ttex,
                       cap_hi=z_bot, omit_lo=True)

    for rr, side, z0, z1, top_depth, taper, tex, solid in (BUTTRESSES if 'BUTTRESSES' in globals() else []):
        x0, y0, x1, y1 = rr
        mx, my = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        axis = 'x' if side in ('-x', '+x') else 'y'
        h = (1, 0, 0) if axis == 'x' else (0, 1, 0)
        sg = 1 if side in ('-x', '-y') else -1
        depth = (x1 - x0) if axis == 'x' else (y1 - y0)
        wall_u = x0 if side == '-x' else x1 if side == '+x' else y0 if side == '-y' else y1
        d_bot = depth if taper == 'top' else top_depth
        d_top = top_depth if taper == 'top' else depth
        dd = d_bot - d_top
        dz = z1 - z0
        th = _probe_theme(mx + sg * h[0] * depth, my + sg * h[1] * depth, z0, z1, 'room')
        btex = tex or textures('wall', th, 'wall')[2]
        anc = wall_anchor(th) % WALL_PERIOD.get(zone(th), 128)
        front_n = (sg * dz * h[0], sg * dz * h[1], dd)
        L = math.hypot(dd, dz)
        U_f = (0, 1, 0) if axis == 'x' else (1, 0, 0)
        V_f = (sg * dd * h[0] / L, sg * dd * h[1] / L, -dz / L)
        front_p = (wall_u + sg * d_bot, y0, z0) if axis == 'x' else (x0, wall_u + sg * d_bot, z0)
        back_p = (wall_u, y0, z0) if axis == 'x' else (x0, wall_u, z0)
        voff_f = (anc - (front_p[0] * V_f[0] + front_p[1] * V_f[1] + front_p[2] * V_f[2])) % 128
        is_mist = not solid
        fs = [
            vface(front_n, front_p, btex, U_f, 0, V_f, voff_f, 1, 1, mist=is_mist),
            sface((-sg * h[0], -sg * h[1], 0), back_p, btex, 0, anc, mist=is_mist),
        ]
        if d_bot > 0.01:
            fs.append(sface((0, 0, -1), back_p, btex, 0, 0, mist=is_mist))
        if d_top > 0.01:
            fs.append(sface((0, 0, 1), (back_p[0], back_p[1], z1), btex, 0, 0, mist=is_mist))
        if axis == 'x':
            fs.append(sface((0, -1, 0), (x0, y0, z0), btex, 0, anc, mist=is_mist))
            fs.append(sface((0, 1, 0), (x0, y1, z0), btex, 0, anc, mist=is_mist))
        else:
            fs.append(sface((-1, 0, 0), (x0, y0, z0), btex, 0, anc, mist=is_mist))
            fs.append(sface((1, 0, 0), (x1, y0, z0), btex, 0, anc, mist=is_mist))
        EXTRA['world' if solid else 'detail'].append('{\n' + '\n'.join(fs) + '\n}')

    diag_ramp_tex = DIAG_RAMP_TEX if 'DIAG_RAMP_TEX' in globals() else {}
    for ax0, ay0, ax1, ay1, width, z0, z1, base, thick, *_ in (DIAG_RAMPS if 'DIAG_RAMPS' in globals() else []):
        dx, dy = ax1 - ax0, ay1 - ay0
        run = math.hypot(dx, dy)
        rise = z1 - z0
        fx, fy = dx / run, dy / run
        lx, ly = -fy, fx
        hw = width / 2.0
        mx, my = (ax0 + ax1) / 2.0, (ay0 + ay1) / 2.0
        th = _probe_theme(mx, my, z0, z1 + 64, 'room')
        flr = diag_ramp_tex.get((ax0, ay0, ax1, ay1, width, z0, z1)) or textures('wall', th, 'wall')[0]
        side = textures('ledge', th, None)[2]
        side_anc = wall_anchor(th) % WALL_PERIOD.get(zone(th), 128)
        L = math.hypot(run, rise)
        top_n = (-rise * fx, -rise * fy, run)
        U_top = (fx * run / L, fy * run / L, rise / L)
        V_top = (lx, ly, 0.0)
        z_base = z0 if base is None else base
        p_r = (ax0 - lx * hw, ay0 - ly * hw, z0)
        p_l = (ax0 + lx * hw, ay0 + ly * hw, z0)
        fs = [
            vface(top_n, (ax0, ay0, z0), flr, U_top, -(ax0 * U_top[0] + ay0 * U_top[1] + z0 * U_top[2]),
                  V_top, -(ax0 * lx + ay0 * ly), 1, 1),
            vface((fx, fy, 0), (ax1, ay1, z0), side, (lx, ly, 0), -(ax1 * lx + ay1 * ly) % 64, (0, 0, -1), side_anc, 1, 1),
            vface((-lx, -ly, 0), p_r, side, (fx, fy, 0), -(p_r[0] * fx + p_r[1] * fy) % 64, (0, 0, -1), side_anc, 1, 1),
            vface((lx, ly, 0), p_l, side, (-fx, -fy, 0), (p_l[0] * fx + p_l[1] * fy) % 64, (0, 0, -1), side_anc, 1, 1),
        ]
        if thick is not None:
            fs.append(vface((-top_n[0], -top_n[1], -top_n[2]), (ax0, ay0, z0 - thick), flr,
                            U_top, 0, V_top, 0, 1, 1))
            fs.append(vface((-fx, -fy, 0), (ax0, ay0, z0), side, (-lx, -ly, 0), 0, (0, 0, -1), side_anc, 1, 1))
            if base is not None:
                fs.append(sface((0, 0, -1), (ax0, ay0, z_base), flr, 0, 0))
        else:
            fs.append(sface((0, 0, -1), (ax0, ay0, z_base), flr, 0, 0))
            if z_base < z0 - 0.01:
                fs.append(vface((-fx, -fy, 0), (ax0, ay0, z0), side, (-lx, -ly, 0), 0, (0, 0, -1), side_anc, 1, 1))
        EXTRA['skin'].append('{\n' + '\n'.join(fs) + '\n}')

    for cl in (CLIPS if 'CLIPS' in globals() else []):
        ckind = cl.get('kind')
        if ckind == 'box':
            x0, y0, x1, y1 = cl['rect']
            z0, z1 = cl['z0'], cl['z1']
            fs = [
                _clip_face((-1, 0, 0), (x0, y0, z0)),
                _clip_face((1, 0, 0), (x1, y0, z0)),
                _clip_face((0, -1, 0), (x0, y0, z0)),
                _clip_face((0, 1, 0), (x0, y1, z0)),
                _clip_face((0, 0, -1), (x0, y0, z0)),
                _clip_face((0, 0, 1), (x0, y0, z1)),
            ]
            EXTRA['world'].append('{\n' + '\n'.join(fs) + '\n}')
        elif ckind == 'prism':
            pts = cl['points']
            z0, z1 = cl['z0'], cl['z1']
            fs = [
                _clip_face((0, 0, -1), (pts[0][0], pts[0][1], z0)),
                _clip_face((0, 0, 1), (pts[0][0], pts[0][1], z1)),
            ]
            n_pts = len(pts)
            for k in range(n_pts):
                ax, ay = pts[k]
                bx, by = pts[(k + 1) % n_pts]
                fs.append(_clip_face((by - ay, -(bx - ax), 0), (ax, ay, z0)))
            EXTRA['world'].append('{\n' + '\n'.join(fs) + '\n}')
        elif ckind == 'ramp':
            x0, y0, x1, y1 = cl['rect']
            axis, sg = cl['axis'], cl['sign']
            z0, z1 = cl['z0'], cl['z1']
            z_base = cl.get('z_base', z0)
            rise = z1 - z0
            run = (x1 - x0) if axis == 'x' else (y1 - y0)
            h = (1, 0, 0) if axis == 'x' else (0, 1, 0)
            lo_p = ((x0 if sg > 0 else x1), y0, z0) if axis == 'x' else (x0, (y0 if sg > 0 else y1), z0)
            hi_p = ((x1 if sg > 0 else x0), y0, z_base) if axis == 'x' else (x0, (y1 if sg > 0 else y0), z_base)
            lat = [((0, -1, 0), (x0, y0, z_base)), ((0, 1, 0), (x0, y1, z_base))] if axis == 'x' else \
                  [((-1, 0, 0), (x0, y0, z_base)), ((1, 0, 0), (x1, y0, z_base))]
            fs = [
                _clip_face((-sg * rise * h[0], -sg * rise * h[1], run), lo_p),
                _clip_face((sg * h[0], sg * h[1], 0), hi_p),
                _clip_face((0, 0, -1), (x0, y0, z_base)),
                _clip_face(*lat[0]),
                _clip_face(*lat[1]),
            ]
            if z0 > z_base + 1e-6:
                fs.append(_clip_face((-sg * h[0], -sg * h[1], 0), lo_p))
            EXTRA['world'].append('{\n' + '\n'.join(fs) + '\n}')


def _merge(cs, facemap):
    """Greedy rectangles over cells; edge faces of a rectangle must agree per direction."""
    out = []
    cs = set(cs)

    def ok(i0, j0, i1, j1):
        edges = (((i1, j) for j in range(j0, j1 + 1)), ((i0, j) for j in range(j0, j1 + 1)),
                 ((i, j1) for i in range(i0, i1 + 1)), ((i, j0) for i in range(i0, i1 + 1)))
        for d, cells_ in enumerate(edges):
            vals = {facemap[c][d] for c in cells_} - {None}
            if len(vals) > 1:
                return False
        return True

    while cs:
        i0, j0 = min(cs)
        i1 = i0
        while (i1 + 1, j0) in cs and ok(i0, j0, i1 + 1, j0):
            i1 += 1
        j1 = j0
        while all((i, j1 + 1) in cs for i in range(i0, i1 + 1)) and ok(i0, j0, i1, j1 + 1):
            j1 += 1
        for i in range(i0, i1 + 1):
            for j in range(j0, j1 + 1):
                cs.discard((i, j))
        faces = []
        for d, cells_ in enumerate(((i1, j0), (i0, j0), (i0, j1), (i0, j0))):
            pass
        edge = [[facemap[(i1, j)][0] for j in range(j0, j1 + 1)], [facemap[(i0, j)][1] for j in range(j0, j1 + 1)],
                [facemap[(i, j1)][2] for i in range(i0, i1 + 1)], [facemap[(i, j0)][3] for i in range(i0, i1 + 1)]]
        faces = [next((v for v in e if v), None) for e in edge]
        out.append((i0, j0, i1, j1, faces))
    return out


def brushes():
    groups, facemaps = {}, {}
    _inlay_notes = set()
    # 'diag' is the never-written stand-in of prisms and floor-reaching buttresses: a cell only
    # partly overlapped by one keeps a walkable sliver of floor, so the stand-in must not hide
    # that floor top (the prism brush simply buries the skin where it really is solid)
    floor_at = [[{f for f, c in _air([(a, b, m) for a, b, m in cols[i][j] if m != 'diag']) if c - f >= 56}
                 for j in range(NY)] for i in range(NX)]
    for i, j, a, b, kind, top, bot, faces in detail_pieces():
        x, y = XMIN + i * C, YMIN + j * C
        own = _own_corner(kind)
        box = _own_rect(i, j, a, b, kind) if own and (FLOOR_DECALS or CEIL_DECALS) else (x, y, x + C, y + C)
        for ceiling, decals, at in ((False, FLOOR_DECALS, b), (True, CEIL_DECALS, a)):
            for d in decals:   # (an off-grid edge: _split_offgrid_decals)
                x0, y0, x1, y1, z, t = d[:6]
                if at != z or kind == 'sky':
                    continue
                if x0 <= box[0] and box[2] <= x1 and y0 <= box[1] and box[3] <= y1:
                    if ceiling:
                        bot = map_tex(t)
                    else:
                        top = map_tex(t)
                elif own and x0 < box[2] and box[0] < x1 and y0 < box[3] and box[1] < y1 and (kind, box, z, t) not in _inlay_notes:
                    _inlay_notes.add((kind, box, z, t))
                    print(f'note: inlay({(x0, y0, x1, y1)}, z={z}{", ceiling" if ceiling else ""}) overlaps a '
                          f'{kind} block {box} at z={z} without covering it: that top is left un-inlaid '
                          f'(it is textured from its own corner, so it takes an inlay whole or not at all)',
                          file=sys.stderr)
        if kind in ('crate', 'pillar', 'pbase', 'pcap'):
            parts = [(a, b, True)]            # free-standing blocks share the floor light minimum (no black sides)
        elif b in floor_at[i][j] and b - a > FLOOR_SKIN:
            # walkable top surface -> skin brush in a func_group with its own minlight
            parts = [(a, b - FLOOR_SKIN, False), (b - FLOOR_SKIN, b, True)]
        else:
            parts = [(a, b, b in floor_at[i][j])]
        for a2, b2, skin in parts:
            key = (a2, b2, kind, top, bot, skin)
            groups.setdefault(key, set()).add((i, j))
            facemaps.setdefault(key, {})[(i, j)] = tuple(faces)
    out = []
    for key, cs in groups.items():
        a, b, kind, top, bot, skin = key
        for i0, j0, i1, j1, faces in _merge(cs, facemaps[key]):
            out.append((XMIN + i0 * C, YMIN + j0 * C, a, XMIN + (i1 + 1) * C, YMIN + (j1 + 1) * C, b,
                        (kind, top, bot, faces), skin))
    return _split_offgrid_decals(out)


def _own_corner(kind):
    """brush_text() starts every face of these at the brush's own corner (see its anchor branches)."""
    return kind in ('crate', 'machine', 'lamp', 'pillar', 'pbase', 'pcap') or kind.startswith(('stand', 'pad'))


def _own_rect(i, j, a, b, kind):
    """Bounds of the fill() block a crate / stand / pad cell belongs to: the cells whose column holds
    the same [a, b, kind] segment, connected to (i, j). Its top takes an inlay whole or not at all -
    a brush cut at the inlay's edge, or a cell run inside the rect beside one outside, restarts
    the block's texture. A cell without that exact segment is its own block."""
    if not any((p, q) == (a, b) for p, q, m in cols[i][j] if m == kind):
        return XMIN + i * C, YMIN + j * C, XMIN + (i + 1) * C, YMIN + (j + 1) * C
    seen, stack = {(i, j)}, [(i, j)]
    while stack:
        p, q = stack.pop()
        for u, v in ((p + 1, q), (p - 1, q), (p, q + 1), (p, q - 1)):
            if 0 <= u < NX and 0 <= v < NY and (u, v) not in seen and \
                    any((x, y) == (a, b) for x, y, m in cols[u][v] if m == kind):
                seen.add((u, v))
                stack.append((u, v))
    return (XMIN + min(u for u, v in seen) * C, YMIN + min(v for u, v in seen) * C,
            XMIN + (max(u for u, v in seen) + 1) * C, YMIN + (max(v for u, v in seen) + 1) * C)


def _split_offgrid_decals(bs):
    """An inlay whose rect is off the 16-unit cell grid (ca_tell: a teleporter mat that starts
    24 into the recess, at the swirl's face). The per-cell pass above gives the inlay only to
    cells wholly inside the rect; a brush that the rect only partly covers is cut here at the
    rect's edges into up to 9 boxes - the same solid, so collision is unchanged - and the boxes
    inside take the inlay's texture while the rest keep the original. brush_text() anchors every
    piece from the rect's own corner. Floors: brushes topped at z. Ceilings: brushes based at z.
    A brush textured from its own corner (crate, machine, stand, pad, lamp, column) is never cut:
    each piece would restart its texture at the cut. Such tops take an inlay whole or not at all
    (brushes() tests the whole block against the rect)."""
    for ceiling, decals in ((False, FLOOR_DECALS), (True, CEIL_DECALS)):
        for d in decals:
            x0, y0, x1, y1, z, t = d[:6]
            if all(v % C == 0 for v in (x0, y0, x1, y1)):
                continue
            nb = []
            for bx0, by0, za, bx1, by1, zb, m, skin in bs:
                if (za if ceiling else zb) != z or m[0] == 'sky' or _own_corner(m[0]) or \
                        bx1 <= x0 or bx0 >= x1 or by1 <= y0 or by0 >= y1:
                    nb.append((bx0, by0, za, bx1, by1, zb, m, skin))
                    continue
                xs = sorted({bx0, bx1} | {v for v in (x0, x1) if bx0 < v < bx1})
                ys = sorted({by0, by1} | {v for v in (y0, y1) if by0 < v < by1})
                for xa, xb in zip(xs, xs[1:]):
                    for ya, yc in zip(ys, ys[1:]):
                        inside = x0 <= xa and xb <= x1 and y0 <= ya and yc <= y1
                        tm = map_tex(t)
                        nm = (m[0], m[1], tm if inside else m[2], m[3]) if ceiling else \
                             (m[0], tm if inside else m[1], m[2], m[3])
                        nb.append((xa, ya, za, xb, yc, zb, nm, skin))
            bs = nb
    return bs


STRIP_SHIFT = 0     # shift strip textures along the wall (e.g. 16 to land clamps on 32-unit step corners)


def _cs(face):
    return STRIP_SHIFT if face[0].endswith('_strp') else 0


def brush_text(x1, y1, z1, x2, y2, z2, m):
    kind, top, bot, faces = m
    dflt = next((f for f in faces if f), (bot, z2))
    px, nx_, py, ny_ = [f or dflt for f in faces]      # +x, -x, +y, -y
    fx, fy = (-x1, y2) if kind == 'lamp' else (0, 0)   # light panels centred on the fixture
    if kind.startswith(('stand', 'pad')):  # flag / item stand top: the plate fits the stand exactly
        fx, fy = -x1, y2
    if top in FLOOR_OFFSET:           # a floor pattern centred on its room
        fx, fy = FLOOR_OFFSET[top]
    elif _is_q2_mode() and top.rsplit('/', 1)[-1] in FLOOR_OFFSET:
        fx, fy = FLOOR_OFFSET[top.rsplit('/', 1)[-1]]
    if kind in ('pillar', 'pbase', 'pcap'):   # columns: every face starts on the whole column's corner
        pr = next((p for p in pillar_rects if p[0] <= x1 < p[2] and p[1] <= y1 < p[3]), (x1, y1, 0, 0, z2))
        sx_y, sx_x = -pr[1], -pr[0]   # (a column is several brushes) - stones wrap cleanly round it;
        tv = z2 % 128                 # each piece hangs from its own top, so drums, bases, capitals line up
        nx_, px, ny_, py = (nx_[0], tv), (px[0], tv), (ny_[0], tv), (py[0], tv)
    elif kind in ('crate', 'machine'):  # b6: boxes textured from their own corner - every side alike
        fx, fy = -x1, y2
        nx_, px = (nx_[0], z2), (px[0], z2)
        ny_, py = (ny_[0], z2), (py[0], z2)
        sx_y, sx_x = -y1, -x1
    elif kind not in ('pillar', 'pbase', 'pcap'):
        sx_y = sx_x = 0
    for d in FLOOR_DECALS + CEIL_DECALS:       # inlays textured from their own rect's corner
        if map_tex(d[5]) in (top, bot) and d[0] <= x1 < d[2] and d[1] <= y1 < d[3] and d[4] in (z1, z2):
            fx, fy = -d[0], d[3]

    if _is_q2_mode():
        def f2(p, q, r, t, u, v, xo, yo):
            return ('( %d %d %d ) ( %d %d %d ) ( %d %d %d ) %s '
                    '[ %d %d %d %d ] [ %d %d %d %d ] 0 1 1') % (
                *p, *q, *r, map_tex(t), *u, xo, *v, yo
            )
        return '\n'.join([
            '{',
            f2((x1, y1, z1), (x1, y1 + 1, z1), (x1, y1, z1 + 1), nx_[0], (0, 1, 0), (0, 0, -1), sx_y + _cs(nx_), nx_[1]),
            f2((x1, y1, z1), (x1, y1, z1 + 1), (x1 + 1, y1, z1), ny_[0], (1, 0, 0), (0, 0, -1), sx_x + _cs(ny_), ny_[1]),
            f2((x1, y1, z1), (x1 + 1, y1, z1), (x1, y1 + 1, z1), bot, (1, 0, 0), (0, -1, 0), fx, fy),
            f2((x2, y2, z2), (x2, y2 + 1, z2), (x2 + 1, y2, z2), top, (1, 0, 0), (0, -1, 0), fx, fy),
            f2((x2, y2, z2), (x2 + 1, y2, z2), (x2, y2, z2 + 1), py[0], (1, 0, 0), (0, 0, -1), sx_x + _cs(py), py[1]),
            f2((x2, y2, z2), (x2, y2, z2 + 1), (x2, y2 + 1, z2), px[0], (0, 1, 0), (0, 0, -1), sx_y + _cs(px), px[1]),
            '}'])

    def f(p, q, r, t, xo, yo):
        return '( %d %d %d ) ( %d %d %d ) ( %d %d %d ) %s %d %d 0 1 1' % (*p, *q, *r, t, xo, yo)
    return '\n'.join([
        '{',
        f((x1, y1, z1), (x1, y1 + 1, z1), (x1, y1, z1 + 1), nx_[0], sx_y + _cs(nx_), nx_[1]),
        f((x1, y1, z1), (x1, y1, z1 + 1), (x1 + 1, y1, z1), ny_[0], sx_x + _cs(ny_), ny_[1]),
        f((x1, y1, z1), (x1 + 1, y1, z1), (x1, y1 + 1, z1), bot, fx, fy),
        f((x2, y2, z2), (x2, y2 + 1, z2), (x2 + 1, y2, z2), top, fx, fy),
        f((x2, y2, z2), (x2 + 1, y2, z2), (x2, y2, z2 + 1), py[0], sx_x + _cs(py), py[1]),
        f((x2, y2, z2), (x2, y2, z2 + 1), (x2, y2 + 1, z2), px[0], sx_y + _cs(px), px[1]),
        '}'])


def ent(kv, body=''):
    s = '{\n' + ''.join('"%s" "%s"\n' % (k, v) for k, v in kv.items())
    return s + body + ('\n' if body else '') + '}\n'


def wall_ribs():
    """Non-solid vertical pilasters/ribs along straight structural walls in rooms whose grammar
    enables ribs ('ribbed', 'fortress'). Emitted into func_detail_illusionary so they never snag movement.
    Returns (brushes, boxes) where boxes is a list of ((x0, y0, x1, y1), z0, z1) for torch spacing."""
    air = [[_air(cols[i][j]) for j in range(NY)] for i in range(NX)]
    zmap = resolve_themes()

    def wall_ok(p, q, z0, z1):
        if not (0 <= p < NX and 0 <= q < NY):
            return False
        segs = [(a, b, m) for a, b, m in cols[p][q] if a < z1 and b > z0]
        if not segs or any(m is not None for a, b, m in segs):
            return False
        return not any(a < z1 and b > z0 for a, b in air[p][q])

    def poly_hits_box(pts, x0, y0, x1, y1, pad=0.0):
        px0 = min(p[0] for p in pts) - pad
        px1 = max(p[0] for p in pts) + pad
        py0 = min(p[1] for p in pts) - pad
        py1 = max(p[1] for p in pts) + pad
        if px1 <= x0 or px0 >= x1 or py1 <= y0 or py0 >= y1:
            return False
        corners = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
        n = len(pts)
        area = sum(pts[k][0] * pts[(k + 1) % n][1] - pts[(k + 1) % n][0] * pts[k][1] for k in range(n))
        sgn = 1.0 if area >= 0 else -1.0
        for k in range(n):
            ax, ay = pts[k]
            bx_, by_ = pts[(k + 1) % n]
            ex, ey = bx_ - ax, by_ - ay
            nx, ny = sgn * ey, -sgn * ex          # outward normal for CCW/CW polygon
            elen = math.hypot(nx, ny)
            if elen < 1e-9:
                continue
            limit = nx * ax + ny * ay + pad * elen
            if all(nx * cx + ny * cy >= limit - 1e-6 for cx, cy in corners):
                return False
        return True

    def room_clear(bx, z0, z1):
        x0, y0, x1, y1 = bx
        i0 = int(math.floor((x0 - XMIN) / C))
        i1 = int(math.ceil((x1 - XMIN) / C)) - 1
        j0 = int(math.floor((y0 - YMIN) / C))
        j1 = int(math.ceil((y1 - YMIN) / C)) - 1
        for ci in range(i0, i1 + 1):
            for cj in range(j0, j1 + 1):
                if not (0 <= ci < NX and 0 <= cj < NY):
                    return False
                if any(a < z1 and b > z0 for a, b, _ in cols[ci][cj]):
                    return False
        return True

    buttresses = BUTTRESSES if 'BUTTRESSES' in globals() else []
    prisms_ = PRISMS if 'PRISMS' in globals() else []
    diag_ramps_ = DIAG_RAMPS if 'DIAG_RAMPS' in globals() else []
    trusses_ = TRUSSES if 'TRUSSES' in globals() else []
    arch_trims_ = ARCH_TRIMS if 'ARCH_TRIMS' in globals() else []
    perches_ = perches if 'perches' in globals() else []
    runs = {}
    for i in range(NX):
        for j in range(NY):
            mats = {(a2, b2): m2 for a2, b2, m2 in cols[i][j]}
            cx_, cy_ = XMIN + i * C + C / 2, YMIN + j * C + C / 2
            for f, c in air[i][j]:
                if f <= BOT or door_only(i, j, f):
                    continue
                th = room_theme(i, j, f, zmap)
                g = wall_grammar(th)
                if not g['ribs']:
                    continue
                fm = next((m2 for (a2, b2), m2 in mats.items() if b2 == f), None)
                if fm in ('ramp', 'stair', 'stair_step', 'bridge', 'perch'):
                    continue
                if any(r[0] <= cx_ <= r[2] and r[1] <= cy_ <= r[3] and f == rz0
                       for r, _, _, rz0, _, _ in RAMPS):
                    continue
                cm = next((m2 for (a2, b2), m2 in mats.items() if a2 == c), None)
                if cm == 'perch':
                    continue
                bh = g['base_h']
                has_foot = bh > 0 and (th in STEP_KICK or room_floor(i, j, f) >= f)
                z0 = f + bh if has_foot else f
                c_eff = c
                if cm == 'lamp':
                    c_eff = next((b2 for (a2, b2), m2 in mats.items() if a2 == c and m2 == 'lamp'), c)
                    cm = next((m2 for (a2, b2), m2 in mats.items() if a2 == c_eff), None)
                nocap = (not g['cornice']) or cm in ('bridge', 'ceil_slope', 'lamp') or (i, j, c_eff) in NOCAP
                z1 = c_eff - 16 if not nocap else c_eff
                if z1 - z0 < 48:
                    continue
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    if not wall_ok(i + di, j + dj, z0, z1):
                        continue
                    if di:
                        runs.setdefault((di, dj, z0, z1, th, i), []).append(j)
                    else:
                        runs.setdefault((di, dj, z0, z1, th, j), []).append(i)

    rib_brushes, rib_boxes = [], []
    for (di, dj, z0, z1, th, line), idx in runs.items():
        g = wall_grammar(th)
        spacing = max(32, int(g['rib_spacing']))
        rib_w = max(8, int(g['rib_width']))
        rib_d = max(4, int(g['rib_depth']))
        margin = max(32, rib_w // 2 + 32)
        idx.sort()
        groups, cur = [], [idx[0]]
        for k in idx[1:]:
            if k == cur[-1] + 1:
                cur.append(k)
            else:
                groups.append(cur)
                cur = [k]
        groups.append(cur)
        tex = textures('wall', th, 'trim')[2]
        for grp in groups:
            L = len(grp) * C
            if L < 2 * margin:
                continue
            s0 = (XMIN if dj else YMIN) + grp[0] * C
            mid = s0 + L / 2.0
            k_max = int((L - 2 * margin) // spacing)
            centers = [mid + (m - k_max / 2.0) * spacing for m in range(k_max + 1)]
            for cc in centers:
                if di:
                    wx = XMIN + (line + 1) * C if di > 0 else XMIN + line * C
                    bx = (wx - rib_d, cc - rib_w / 2.0, wx, cc + rib_w / 2.0) if di > 0 else \
                         (wx, cc - rib_w / 2.0, wx + rib_d, cc + rib_w / 2.0)
                else:
                    wy = YMIN + (line + 1) * C if dj > 0 else YMIN + line * C
                    bx = (cc - rib_w / 2.0, wy - rib_d, cc + rib_w / 2.0, wy) if dj > 0 else \
                         (cc - rib_w / 2.0, wy, cc + rib_w / 2.0, wy + rib_d)
                x0, y0, x1, y1 = bx
                # Check room-side grid cells, perches, fixtures, decals, pipes, buttresses, and non-grid geometry
                if not room_clear(bx, z0, z1):
                    continue
                if any(pr[0] - 8 < x1 and pr[2] + 8 > x0 and pr[1] - 8 < y1 and pr[3] + 8 > y0
                       for pr, _pz in perches_):
                    continue
                if fixture_blocked(bx, z0, z1):
                    continue
                if any(d[0] - 16 < x1 and d[3] + 16 > x0 and d[1] - 16 < y1 and d[4] + 16 > y0
                       and d[2] - 8 < z1 and d[5] + 8 > z0 for d in decals):
                    continue
                if any(px0 - 8 < x1 and px1 + 8 > x0 and py0 - 8 < y1 and py1 + 8 > y0
                       and pz0 - 8 < z1 and pz1 + 8 > z0 for px0, py0, pz0, px1, py1, pz1 in pipes):
                    continue
                if any(br[0] - 8 < x1 and br[2] + 8 > x0 and br[1] - 8 < y1 and br[3] + 8 > y0
                       and bz0 - 8 < z1 and bz1 + 8 > z0 for br, _, bz0, bz1, *_ in buttresses):
                    continue
                if any(pz0 < z1 and pz1 > z0 and poly_hits_box(pts, x0, y0, x1, y1, pad=4.0)
                       for pts, pz0, pz1, *_ in prisms_):
                    continue
                if any(tr[0] - 8 < x1 and tr[2] + 8 > x0 and tr[1] - 8 < y1 and tr[3] + 8 > y0
                       and (zb - max(0, knee)) - 8 < z1 and max(zt, zb + bh) + 8 > z0
                       for tr, _ax, zb, zt, bh, knee, *_ in trusses_):
                    continue
                if any(ar[0] - aw - ad < x1 and ar[2] + aw + ad > x0
                       and ar[1] - aw - ad < y1 and ar[3] + aw + ad > y0
                       and zsp < z1 and zcr + aw > z0
                       for ar, _ax, zsp, zcr, _sg, ad, aw, _tx in arch_trims_):
                    continue
                diag_hit = False
                for rx0, ry0, rx1, ry1, rw, dz0, dz1, dbase, dthick, *_ in diag_ramps_:
                    rlo = (BOT if dbase is None else dbase) if dthick is None else min(dz0, dz1) - dthick
                    rhi = max(dz0, dz1)
                    if not (rlo < z1 and rhi > z0):
                        continue
                    dx_, dy_ = rx1 - rx0, ry1 - ry0
                    rlen = math.hypot(dx_, dy_)
                    if rlen < 1e-6:
                        continue
                    ux, uy = -dy_ / rlen * (rw / 2.0), dx_ / rlen * (rw / 2.0)
                    rpts = ((rx0 + ux, ry0 + uy), (rx1 + ux, ry1 + uy),
                            (rx1 - ux, ry1 - uy), (rx0 - ux, ry0 - uy))
                    if poly_hits_box(rpts, x0, y0, x1, y1, pad=4.0):
                        diag_hit = True
                        break
                if diag_hit:
                    continue
                rib_brushes.append(profile_brush([(x0, z0), (x1, z0), (x1, z1), (x0, z1)], 'x', y0, y1, tex, mist=True))
                rib_boxes.append((bx, z0, z1))
    return rib_brushes, rib_boxes


USE_TORCHES = True
TORCH_LIGHT = 140
TORCH_SPACING = 256


def torches(rib_boxes=()):
    """b5: wall lamps on straight runs of room wall only (never pillars, crates, ledges or
    machinery), spaced evenly and centred on each run, >= 32 clear of corners and doorways,
    at one height per run chosen to miss the light strip, the cornice, the kickplate, ribs and pipes."""
    air = [[_air(cols[i][j]) for j in range(NY)] for i in range(NX)]
    zmap = resolve_themes()

    def wall_ok(p, q, z0, z1):           # structural room wall (mat None) solid over [z0, z1]
        if not (0 <= p < NX and 0 <= q < NY):
            return False
        segs = [(a, b, m) for a, b, m in cols[p][q] if a < z1 and b > z0]
        if not segs or any(m is not None for a, b, m in segs):
            return False
        return not any(a < z1 and b > z0 for a, b in air[p][q])

    def blocked(th, f, c, z, box):
        lo, hi = z - 16, z + 16
        g = wall_grammar(th)
        if fixture_blocked(box, lo, hi):
            return True
        if lo < f + max(40, g['base_h'] + 8) or hi > c - (24 if g['cornice'] else 8):
            return True
        x0_, y0_, x1_, y1_ = box                 # b5: the strip where this lamp would hang (ramps included)
        szs = {effective_strip_z(th, f, int((xx - XMIN) // C), int((yy - YMIN) // C))
               for xx in (x0_ + 1, x1_ - 1) for yy in (y0_ + 1, y1_ - 1)}
        if any(lo < sz + 16 + 8 and hi > sz - 8 for sz in szs):
            return True
        tz = effective_trim_z(th, f, c)
        if tz is not None and lo < tz + TRIM_H + 8 and hi > tz - 8:
            return True
        x0, y0, x1, y1 = box
        if any(rb[0] - 8 < x1 and rb[2] + 8 > x0 and rb[1] - 8 < y1 and rb[3] + 8 > y0
               and rz0 - 8 < hi and rz1 + 8 > lo for rb, rz0, rz1 in rib_boxes):
            return True
        return any(px0 - 8 < x1 and px1 + 8 > x0 and py0 - 8 < y1 and py1 + 8 > y0 and pz0 - 8 < hi and pz1 + 8 > lo
                   for px0, py0, pz0, px1, py1, pz1 in pipes)

    # 1. wall cells: (direction, floor, plane, line coordinate) -> list of along-wall cell indices
    runs = {}
    for i in range(NX):
        for j in range(NY):
            for f, c in air[i][j]:
                if f <= BOT or c - f < 112:
                    continue
                if door_only(i, j, f):
                    continue
                th = room_theme(i, j, f, zmap)
                if not wall_grammar(th)['torches']:
                    continue
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    if not wall_ok(i + di, j + dj, f, min(c, f + 160)):
                        continue
                    if di:
                        key = (di, dj, f, c, th, i)
                        runs.setdefault(key, []).append(j)
                    else:
                        key = (di, dj, f, c, th, j)
                        runs.setdefault(key, []).append(i)
    out = []
    for (di, dj, f, c, th, line), idx in runs.items():
        idx.sort()
        groups, cur = [], [idx[0]]
        for k in idx[1:]:
            if k == cur[-1] + 1:
                cur.append(k)
            else:
                groups.append(cur); cur = [k]
        groups.append(cur)
        for g in groups:
            L = len(g) * C
            n = int(L // TORCH_SPACING) + (1 if L % TORCH_SPACING >= 96 else 0)
            n = min(n, int(L // 96))
            if n < 1 or L < 96:
                continue
            s0 = (XMIN if dj else YMIN) + g[0] * C
            centers = [s0 + L * (m + 0.5) / n for m in range(n)]
            if di:
                wx = XMIN + (line + 1) * C if di > 0 else XMIN + line * C
                boxes = [(wx - 4, cc - 16, wx, cc + 16) if di > 0 else (wx, cc - 16, wx + 4, cc + 16) for cc in centers]
            else:
                wy = YMIN + (line + 1) * C if dj > 0 else YMIN + line * C
                boxes = [(cc - 16, wy - 4, cc + 16, wy) if dj > 0 else (cc - 16, wy, cc + 16, wy + 4) for cc in centers]
            if any(any(d[0] - 64 <= (bx[0] + bx[2]) / 2 <= d[3] + 64 and d[1] - 64 <= (bx[1] + bx[3]) / 2 <= d[4] + 64
                       for d in decals) for bx in boxes):
                continue
            zc = next((z for z in (f + 96, f + 144, f + 160, f + 128, f + 112, f + 80, f + 64, f + 56, f + 176)
                       if not any(blocked(th, f, c, z, bx) for bx in boxes)
                       and all(wall_ok(i_, j_, z - 16, z + 16) for i_, j_ in
                               [((line + di, k) if di else (k, line + dj)) for k in g])), None)
            if zc is None:
                continue
            for bx in boxes:
                out.append((bx, zc, di, dj, th))
    return out


def _validated_worldtype():
    wt = WORLDTYPE if 'WORLDTYPE' in globals() else 2
    if isinstance(wt, bool) or not isinstance(wt, int) or wt not in (0, 1, 2):
        raise ValueError(f'WORLDTYPE must be 0 (medieval), 1 (runic), or 2 (base), got {wt!r}')
    return wt


def _q2_sky_val():
    env = os.environ.get('SKY', '').strip()
    return env if env else globals().get('SKY', 'unit1_')


def _q2_texset_val():
    fn = globals().get('_q2_texset')
    if callable(fn):
        return fn()
    env = os.environ.get('TEXSET', '').strip()
    if env:
        return env
    raw = globals().get('TEXSET')
    return NAME if raw is None else str(raw).strip()


def write_map(path):
    global _Q2_TEX_SEARCH_PATHS
    q2 = _is_q2_mode()
    _Q2_OVERRIDE_CACHE.clear()
    if q2:
        _q2_init_search_paths(path)
    else:
        _Q2_TEX_SEARCH_PATHS = ()
    bs = brushes()
    if q2:
        world = {
            'classname': 'worldspawn',
            'message': TITLE,
            'sky': _q2_sky_val(),
            '_bounce': '0',
            '_dirt': '1',
            '_dirtscale': '2.0',
            **SUN,
        }
        world_brushes = [brush_text(*b[:7]) for b in bs if not b[7]] + list(EXTRA['world'])
        q2_mist_brushes = list(EXTRA['detail'])
        parts = [None]  # populated after liquids and Q2 decorative MIST brushes are gathered
        q2_floor_ml = round(FLOOR_MINLIGHT / 128.0, 4) if FLOOR_MINLIGHT > 1 else FLOOR_MINLIGHT
        parts.append(ent({'classname': 'func_group', '_minlight': q2_floor_ml},
                         '\n'.join([brush_text(*b[:7]) for b in bs if b[7]] + EXTRA['skin'])))
    else:
        worldtype = _validated_worldtype()
        wad_val = WAD if ('WAD' in globals() and WAD is not None) else f'{NAME}.wad'
        if not isinstance(wad_val, str) or not wad_val.strip() or any(ch in wad_val for ch in ('"', '\n', '\r')):
            raise ValueError(f'WAD must be a non-empty string without quotes/newlines, got {wad_val!r}')
        world = {
            'classname': 'worldspawn',
            'message': TITLE,
            'wad': wad_val,
            'worldtype': str(worldtype),
            'sounds': '0',
            '_bounce': '0',
            '_dirt': '1',
            '_dirtscale': '2.0',
            **SUN,
        }
        parts = [ent(world, '\n'.join([brush_text(*b[:7]) for b in bs if not b[7]] + EXTRA['world']))]
        # walkable floor skins: merged into the world by qbsp, lit with a floor-only minimum (ramps too)
        parts.append(ent({'classname': 'func_group', '_minlight': FLOOR_MINLIGHT},
                         '\n'.join([brush_text(*b[:7]) for b in bs if b[7]] + EXTRA['skin'])))
        if EXTRA['detail']:
            parts.append(ent({'classname': 'func_detail_illusionary'}, '\n'.join(EXTRA['detail'])))
    # liquids (lava): plain world brushes; qbsp gives '*lava' (Q1) or .wal_json (Q2) liquid contents
    def box(x1, y1, z1, x2, y2, z2, t):
        if q2:
            tm = map_tex(t)
            f2 = lambda p, q, r, u, v: ('( %d %d %d ) ( %d %d %d ) ( %d %d %d ) %s '
                                        '[ %d %d %d 0 ] [ %d %d %d 0 ] 0 1 1') % (*p, *q, *r, tm, *u, *v)
            return '\n'.join(['{',
                               f2((x1, y1, z1), (x1, y1 + 1, z1), (x1, y1, z1 + 1), (0, 1, 0), (0, 0, -1)),
                               f2((x1, y1, z1), (x1, y1, z1 + 1), (x1 + 1, y1, z1), (1, 0, 0), (0, 0, -1)),
                               f2((x1, y1, z1), (x1 + 1, y1, z1), (x1, y1 + 1, z1), (1, 0, 0), (0, -1, 0)),
                               f2((x2, y2, z2), (x2, y2 + 1, z2), (x2 + 1, y2, z2), (1, 0, 0), (0, -1, 0)),
                               f2((x2, y2, z2), (x2 + 1, y2, z2), (x2, y2, z2 + 1), (1, 0, 0), (0, 0, -1)),
                               f2((x2, y2, z2), (x2, y2, z2 + 1), (x2, y2 + 1, z2), (0, 1, 0), (0, 0, -1)), '}'])
        f = lambda p, q, r: '( %d %d %d ) ( %d %d %d ) ( %d %d %d ) %s 0 0 0 1 1' % (*p, *q, *r, t)
        return '\n'.join(['{', f((x1, y1, z1), (x1, y1 + 1, z1), (x1, y1, z1 + 1)),
                           f((x1, y1, z1), (x1, y1, z1 + 1), (x1 + 1, y1, z1)),
                           f((x1, y1, z1), (x1 + 1, y1, z1), (x1, y1 + 1, z1)),
                           f((x2, y2, z2), (x2, y2 + 1, z2), (x2 + 1, y2, z2)),
                           f((x2, y2, z2), (x2 + 1, y2, z2), (x2, y2, z2 + 1)),
                           f((x2, y2, z2), (x2, y2, z2 + 1), (x2, y2 + 1, z2)), '}'])
    lq = [box(r[0], r[1], z0, r[2], r[3], z1, t) for r, z0, z1, t in liquids]
    if q2:
        world_brushes.extend(lq)
    else:
        parts[0] = parts[0][:-2] + ('\n' + '\n'.join(lq) if lq else '') + '\n}\n'
    # picture panels (emblems, banners): non-solid detail brushes, the picture on both broad faces,
    # the right way round from whichever side you look at it, scaled to the panel's width
    def panel(x1, y1, z1, x2, y2, z2, t, px):
        if q2:
            def f(p, q, r, tx, xo, yo, sx=1.0, sy=1.0, u=(1, 0, 0), v=(0, 0, -1)):
                tm = map_tex(tx)
                suf = _q2_mist_override_suffix(tm, mist=True)
                return ('( %d %d %d ) ( %d %d %d ) ( %d %d %d ) %s '
                        '[ %d %d %d %g ] [ %d %d %d %g ] 0 %g %g%s') % (
                    *p, *q, *r, tm, *u, xo, *v, yo, sx, sy, suf
                )
        else:
            def f(p, q, r, tx, xo, yo, sx=1.0, sy=1.0, u=None, v=None):
                return '( %d %d %d ) ( %d %d %d ) ( %d %d %d ) %s %g %g 0 %g %g' % (*p, *q, *r, tx, xo, yo, sx, sy)
        E = EDGE_TEX
        if x2 - x1 <= y2 - y1:                     # thin in x: picture on the -x and +x faces
            sc = (y2 - y1) / px
            fx_ = [f((x1, y1, z1), (x1, y1 + 1, z1), (x1, y1, z1 + 1), t, y2 / sc, z2 / sc, -sc, sc, u=(0, 1, 0), v=(0, 0, -1)),
                   f((x2, y2, z2), (x2, y2, z2 + 1), (x2, y2 + 1, z2), t, -y1 / sc, z2 / sc, sc, sc, u=(0, 1, 0), v=(0, 0, -1))]
            fy_ = [f((x1, y1, z1), (x1, y1, z1 + 1), (x1 + 1, y1, z1), E, 0, z2, u=(1, 0, 0), v=(0, 0, -1)),
                   f((x2, y2, z2), (x2 + 1, y2, z2), (x2, y2, z2 + 1), E, 0, z2, u=(1, 0, 0), v=(0, 0, -1))]
        else:                                      # thin in y: picture on the -y and +y faces
            sc = (x2 - x1) / px
            fy_ = [f((x1, y1, z1), (x1, y1, z1 + 1), (x1 + 1, y1, z1), t, -x1 / sc, z2 / sc, sc, sc, u=(1, 0, 0), v=(0, 0, -1)),
                   f((x2, y2, z2), (x2 + 1, y2, z2), (x2, y2, z2 + 1), t, x2 / sc, z2 / sc, -sc, sc, u=(1, 0, 0), v=(0, 0, -1))]
            fx_ = [f((x1, y1, z1), (x1, y1 + 1, z1), (x1, y1, z1 + 1), E, 0, z2, u=(0, 1, 0), v=(0, 0, -1)),
                   f((x2, y2, z2), (x2, y2, z2 + 1), (x2, y2 + 1, z2), E, 0, z2, u=(0, 1, 0), v=(0, 0, -1))]
        return '\n'.join(['{', fx_[0], fy_[0],
                          f((x1, y1, z1), (x1 + 1, y1, z1), (x1, y1 + 1, z1), E, 0, 0, u=(1, 0, 0), v=(0, -1, 0)),
                          f((x2, y2, z2), (x2, y2 + 1, z2), (x2 + 1, y2, z2), E, 0, 0, u=(1, 0, 0), v=(0, -1, 0)),
                          fy_[1], fx_[1], '}'])
    if decals:
        if q2:
            q2_mist_brushes.extend(panel(*d[:8]) for d in decals)
        else:
            parts.append(ent({'classname': 'func_detail_illusionary'}, '\n'.join(panel(*d[:8]) for d in decals)))
    fixture_frames = []
    for fixture in TELE_FIXTURES:
        if fixture.get('shape') == 'pit':
            x0, y0, x1, y1 = fixture['rect']
            pit_floor = fixture['pit_floor']
            rim_z = fixture['z']
            if not q2:
                pad = profile_brush(
                    [(x0, pit_floor), (x1, pit_floor), (x1, pit_floor + 4), (x0, pit_floor + 4)],
                    'x', y0, y1, fixture['warp'], local=False, mist=True,
                )
                parts.append(ent({'classname': 'func_illusionary'}, pad))
            if fixture.get('frame'):
                tbounds = ((x0 - 16, y0 - 16, rim_z), (x1 + 16, y1 + 16, rim_z + 8))
                collar_rects = (
                    (x0 - 16, y0 - 16, x0, y1 + 16),
                    (x1, y0 - 16, x1 + 16, y1 + 16),
                    (x0, y0 - 16, x1, y0),
                    (x0, y1, x1, y1 + 16),
                )
                for cx0, cy0, cx1, cy1 in collar_rects:
                    fixture_frames.append(profile_brush(
                        [(cx0, rim_z), (cx1, rim_z), (cx1, rim_z + 8), (cx0, rim_z + 8)],
                        'x', cy0, cy1, fixture['frame'], texture_bounds=tbounds, mist=True,
                    ))
            continue
        if fixture.get('shape') == 'pad':
            x0, y0, x1, y1 = fixture['rect']
            pad_z = fixture.get('pad_z', fixture['z'])
            if not q2:
                pad = profile_brush(
                    [(x0, pad_z), (x1, pad_z), (x1, pad_z + 4), (x0, pad_z + 4)],
                    'x', y0, y1, fixture.get('warp', globals().get('TELE_WARP_TEX', '*bk_tele')), local=False, mist=True,
                )
                parts.append(ent({'classname': 'func_illusionary'}, pad))
            if fixture.get('frame') and not fixture.get('plinth', 0):
                tbounds = ((x0 - 16, y0 - 16, pad_z), (x1 + 16, y1 + 16, pad_z + 8))
                collar_rects = (
                    (x0 - 16, y0 - 16, x0, y1 + 16),
                    (x1, y0 - 16, x1 + 16, y1 + 16),
                    (x0, y0 - 16, x1, y0),
                    (x0, y1, x1, y1 + 16),
                )
                for cx0, cy0, cx1, cy1 in collar_rects:
                    fixture_frames.append(profile_brush(
                        [(cx0, pad_z), (cx1, pad_z), (cx1, pad_z + 8), (cx0, pad_z + 8)],
                        'x', cy0, cy1, fixture['frame'], texture_bounds=tbounds, mist=True,
                    ))
            continue
        normal_axis = 0 if fixture['side'].endswith('x') else 1
        axis = 'y' if normal_axis == 0 else 'x'
        along = fixture['center'][1 - normal_axis]
        wall = fixture['center'][normal_axis]
        floor, height = fixture['z'], fixture['height']
        sign = -1 if fixture['side'].startswith('-') else 1
        surface = fixture['surface']
        if not q2:
            profile = [(-32, 0), (32, 0), (32, height - 16), (16, height), (-16, height), (-32, height - 16)]
            curtain = profile_brush([(along + across, floor + vertical) for across, vertical in profile],
                                     axis, min(surface, surface + sign * 4), max(surface, surface + sign * 4),
                                     fixture['warp'], local=False, mist=True)
            parts.append(ent({'classname': 'func_illusionary'}, curtain))
        elif fixture.get('warp'):
            # Q2 non-solid (MIST|DETAIL + SURF_WARP) portal backdrop flush on the back wall,
            # starting at floor + 8 so it rises cleanly above the 64x64x8 dmspot pad without clipping.
            back = wall + sign * 64 if fixture['recess'] else wall
            bp0, bp1 = sorted((back, back - sign * 2))
            profile = [(-32, 8), (32, 8), (32, height - 16), (16, height), (-16, height), (-32, height - 16)]
            backdrop = profile_brush([(along + across, floor + vertical) for across, vertical in profile],
                                     axis, bp0, bp1, fixture['warp'], local=False, mist=True)
            q2_mist_brushes.append(backdrop)
        frame_profiles = [
            [(-48, 0), (-32, 0), (-32, height - 16), (-48, height - 16)],
            [(32, 0), (48, 0), (48, height - 16), (32, height - 16)],
            [(-16, height), (16, height), (16, height + 16), (-16, height + 16)],
            [(-48, height - 16), (-32, height - 16), (-16, height), (-16, height + 16)],
            [(16, height), (32, height - 16), (48, height - 16), (16, height + 16)],
        ]
        frame_depth = 8 if fixture['recess'] else 16
        normal0, normal1 = sorted((wall, wall - sign * frame_depth))
        texture_bounds = (((along - 48, normal0, floor), (along + 48, normal1, floor + height + 16)) if axis == 'x' else
                          ((normal0, along - 48, floor), (normal1, along + 48, floor + height + 16)))
        for profile in frame_profiles:
            fixture_frames.append(profile_brush([(along + across, floor + vertical) for across, vertical in profile],
                                                axis, normal0, normal1, fixture['frame'], texture_bounds=texture_bounds, mist=True))
        if fixture['recess']:
            recess0, recess1 = sorted((wall, wall + sign * 64))
            spandrel_profiles = [
                [(-32, height - 16), (-16, height), (-32, height)],
                [(16, height), (32, height - 16), (32, height)],
            ]
            for profile in spandrel_profiles:
                fixture_frames.append(profile_brush([(along + across, floor + vertical) for across, vertical in profile],
                                                    axis, recess0, recess1, fixture['frame'], texture_bounds=texture_bounds, mist=True))
    if fixture_frames:
        if q2:
            q2_mist_brushes.extend(fixture_frames)
        else:
            parts.append(ent({'classname': 'func_detail_illusionary'}, '\n'.join(fixture_frames)))
    mover_tex_center = globals().get('MOVER_TEX_CENTER') or {}
    mover_zmap = None
    for mover in MOVERS:
        bounds = mover['rect']
        profile = [(bounds[0], mover['z0']), (bounds[2], mover['z0']),
                   (bounds[2], mover['z1']), (bounds[0], mover['z1'])]
        mkeys = dict(mover['keys'])
        cls = mover['classname']
        if q2 and cls == 'func_door':
            # Guard against Q1 auto DOOR_DONT_LINK=4 leaking as Q2 DOOR_CRUSHER=4 if GAME='q2' was set late
            if mover.get('_q1_auto_dont_link') and (mkeys.get('spawnflags', 0) & 4):
                rem_sf = mkeys['spawnflags'] & ~4
                if rem_sf:
                    mkeys['spawnflags'] = rem_sf
                else:
                    mkeys.pop('spawnflags', None)
            elif mkeys.get('spawnflags') == 0:
                mkeys.pop('spawnflags', None)
        # Keep fit/world_u/center precedence in sync with _core.py:_mover_tex_options();
        # re-derived here to support direct MOVERS entries and late MOVER_TEX_CENTER lookups.
        fit = bool(mover.get('fit', False))
        raw_center = mover.get('center')
        default_world = (cls == 'func_door_secret' and not fit and not bool(raw_center))
        world_u = bool(mover.get('world_u', default_world))
        if fit or world_u or raw_center is False:
            center_px = False
        elif raw_center is True:
            center_px = _normalize_fit_px(mover.get('tex_px', 64))
        elif raw_center is not None:
            center_px = _normalize_fit_px(raw_center)
        else:
            tex_key = mover['tex']
            c_ent = mover_tex_center.get(tex_key)
            if c_ent is None and '/' in tex_key:
                c_ent = mover_tex_center.get(tex_key.rsplit('/', 1)[-1])
            center_px = _normalize_fit_px(c_ent) if c_ent is not None else False
        face_normal = None
        broad_axis = 'z'
        if cls == 'func_button':
            try:
                ang = int(mkeys.get('angle', 0))
            except (TypeError, ValueError):
                ang = None
            face_normal = {0: (-1, 0, 0), 90: (0, -1, 0), 180: (1, 0, 0), 270: (0, 1, 0)}.get(ang)
            broad_axis = 'xy'
        elif cls == 'func_plat':
            face_normal = (0, 0, 1)
        else:
            dx, dy = bounds[2] - bounds[0], bounds[3] - bounds[1]
            dz = mover['z1'] - mover['z0']
            broad_axis = 'z' if (2 * dz <= dx and 2 * dz <= dy) else ('x' if dx < dy else ('y' if dy < dx else 'xy'))
        side_tex = mover.get('side_tex')
        if side_tex is None:
            if cls in ('func_button', 'func_plat'):
                side_tex = EDGE_TEX
            elif cls in ('func_door', 'func_episodegate', 'func_bossgate') and not world_u:
                side_tex = EDGE_TEX
        world_v = None
        if world_u:
            if mover_zmap is None:
                mover_zmap = resolve_themes()
            x0, y0, x1, y1 = bounds
            z0, z1 = mover['z0'], mover['z1']
            mx, my, mz = (x0 + x1) / 2.0, (y0 + y1) / 2.0, (z0 + z1) / 2.0
            pi = min(max(int((mx - XMIN) // C), 0), NX - 1)
            pj = min(max(int((my - YMIN) // C), 0), NY - 1)
            th_fallback = room_theme(pi, pj, mz, mover_zmap)

            def _theme_v(th):
                per = WALL_PERIOD.get(zone(th), 128)
                return (wall_anchor(th) if th in ZONE_FLOOR else z0 + 32) % per

            def _face_world_v(normal):
                nx, ny = normal[0], normal[1]
                if abs(nx) >= abs(ny):
                    sx, sy = (x1 + 1.0 if nx > 0 else x0 - 1.0), my
                else:
                    sx, sy = mx, (y1 + 1.0 if ny > 0 else y0 - 1.0)
                p, q = int((sx - XMIN) // C), int((sy - YMIN) // C)
                th = None
                if 0 <= p < NX and 0 <= q < NY:
                    spans = [(min(c, z1) - max(f, z0), f)
                             for f, c in _air([(a, b, m) for a, b, m in cols[p][q] if m != 'ceil_slope'])
                             if f < z1 and c > z0]
                    if spans:
                        _, f = max(spans)
                        th = room_theme(p, q, f, mover_zmap)
                return _theme_v(th if th is not None else th_fallback)

            world_v = _face_world_v
        parts.append(ent(dict(classname=cls, **mkeys),
                         profile_brush(profile, 'x', bounds[1], bounds[3], mover['tex'],
                                       side_tex=side_tex,
                                       fit=fit,
                                       tex_px=mover.get('tex_px', 64),
                                       broad_axis=broad_axis,
                                       face_normal=face_normal,
                                       center=center_px,
                                       world_u=world_u,
                                       world_v=world_v)))
    for pc in (PATH_CORNERS if 'PATH_CORNERS' in globals() else ()):
        ox, oy, oz = pc['origin']
        pkv = {'classname': 'path_corner', 'targetname': pc['targetname'],
               'origin': f'{ox:g} {oy:g} {oz:g}'}
        if pc.get('target'):
            pkv['target'] = pc['target']
        if pc.get('wait'):
            pkv['wait'] = pc['wait']
        if pc.get('spawnflags'):
            pkv['spawnflags'] = int(pc['spawnflags'])
        parts.append(ent(pkv))
    push_meta = PUSH_META if 'PUSH_META' in globals() else {}
    for pidx, (r, z, dx, dy, dz, speed, angles) in enumerate(pushes):
        pkv = {'classname': 'trigger_push', 'angles': angles, 'speed': speed}
        pm = push_meta.get(pidx) or push_meta.get(str(pidx)) or {}
        if pm.get('spawnflags'):
            pkv['spawnflags'] = int(pm['spawnflags'])
        parts.append(ent(pkv, box(r[0], r[1], z, r[2], r[3], z + 48, EDGE_TEX)))
    tele_meta = TELE_META if 'TELE_META' in globals() else {}
    tele_dests = TELE_DESTS if 'TELE_DESTS' in globals() else {}
    for n, (r, z, dx, dy, dz, ang) in enumerate(teleports):
        meta = tele_meta.get(n) or tele_meta.get(str(n)) or {}
        shared_dest = meta.get('dest')
        target_name = shared_dest or f'tele{n}'
        if q2:
            fixture = next((fix for fix in TELE_FIXTURES if fix['index'] == n), None)
            if fixture is not None and fixture.get('shape', 'wall') == 'wall' and not fixture.get('recess'):
                # Flush gate against wall: place 64x64 misc_teleporter pad in front of wall so it never pokes through
                normal_axis = 0 if fixture['side'].endswith('x') else 1
                sign = -1 if fixture['side'].startswith('-') else 1
                along = fixture['center'][1 - normal_axis]
                wall = fixture['center'][normal_axis]
                pad_n = wall - sign * 32
                tx, ty = (pad_n, along) if normal_axis == 0 else (along, pad_n)
            else:
                tx, ty = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2
            parts.append(ent({'classname': 'misc_teleporter', 'target': target_name,
                              'origin': f'{tx:g} {ty:g} {z + 24:g}'}))
            if not shared_dest:
                parts.append(ent({'classname': 'misc_teleporter_dest', 'targetname': target_name,
                                  'origin': f'{dx:g} {dy:g} {dz + 24:g}', 'angle': ang}))
        else:
            height = meta.get('height') or next((fixture['height'] for fixture in TELE_FIXTURES if fixture['index'] == n), 72)
            tkv = {'classname': 'trigger_teleport', 'target': target_name}
            if meta.get('targetname'):
                tkv['targetname'] = meta['targetname']
            if meta.get('spawnflags'):
                tkv['spawnflags'] = int(meta['spawnflags'])
            if meta.get('race_flags'):
                tkv['race_flags'] = int(meta['race_flags'])
            parts.append(ent(tkv, box(r[0], r[1], z, r[2], r[3], z + height, EDGE_TEX)))
            if not shared_dest:
                parts.append(ent({'classname': 'info_teleport_destination', 'targetname': target_name,
                                  'origin': f'{dx} {dy} {dz + 32}', 'angle': ang}))
    for dname, dspec in tele_dests.items():
        if q2:
            parts.append(ent({'classname': 'misc_teleporter_dest', 'targetname': dname,
                              'origin': f"{dspec['dx']:g} {dspec['dy']:g} {dspec['dz'] + 24:g}", 'angle': dspec['ang']}))
        else:
            parts.append(ent({'classname': 'info_teleport_destination', 'targetname': dname,
                              'origin': f"{dspec['dx']} {dspec['dy']} {dspec['dz'] + 32}", 'angle': dspec['ang']}))
    for trig in (TRIGGERS if 'TRIGGERS' in globals() else ()):
        tkv = dict(classname=trig['classname'], **trig['keys'])
        if 'rect' in trig:
            r = trig['rect']
            parts.append(ent(tkv, box(r[0], r[1], trig['z0'], r[2], r[3], trig['z1'], EDGE_TEX)))
        else:
            ox, oy, oz = trig['origin']
            tkv['origin'] = f'{ox} {oy} {oz}'
            parts.append(ent(tkv))
    # KTX /race embedded route entities (ignored quietly when server is not in /race mode).
    # Note: KTX g_spawn.c maps race_route_start_pitch to FOFS(race_route_start_yaw), so omit
    # race_route_start_pitch here (use RACE_ROUTE_FORMAT = 'route' when start pitch is needed).
    route_fmt = RACE_ROUTE_FORMAT if 'RACE_ROUTE_FORMAT' in globals() else 'bsp'
    if route_fmt not in ('bsp', 'route', 'both'):
        raise ValueError(f"RACE_ROUTE_FORMAT must be 'bsp', 'route', or 'both', got {route_fmt!r}")
    w_codes = {'no': 1, 'allowed': 2, '2s': 3}
    f_codes = {'no': 1, 'yes': 2}
    if route_fmt in ('bsp', 'both'):
        for ridx, rt in enumerate(RACE_ROUTES if 'RACE_ROUTES' in globals() else []):
            rnodes = rt['nodes']
            if len(rnodes) < 2:
                continue
            sx, sy, sz, syaw = rnodes[0][:4]
            rname = rt['name'].replace('"', "'").replace('\r', ' ').replace('\n', ' ')
            rdesc = (rt.get('desc') or rt['name']).replace('"', "'").replace('\r', ' ').replace('\n', ' ')
            parts.append(ent({
                'classname': 'race_route_start',
                'origin': f'{sx:g} {sy:g} {sz + 24:g}',
                'race_route_name': rname,
                'race_route_description': rdesc,
                'race_route_timeout': int(round(rt['timeout'])),
                'race_route_weapon_mode': w_codes[rt['weapon_mode']],
                'race_route_falsestart_mode': f_codes[rt['falsestart']],
                'race_route_start_yaw': f'{syaw:g}',
                'target': f'race_r{ridx}_n1',
            }))
            for k in range(1, len(rnodes)):
                mx, my, mz = rnodes[k][:3]
                mkv = {
                    'classname': 'race_route_marker',
                    'origin': f'{mx:g} {my:g} {mz + 24:g}',
                    'targetname': f'race_r{ridx}_n{k}',
                }
                if k < len(rnodes) - 1:
                    mkv['target'] = f'race_r{ridx}_n{k + 1}'
                parts.append(ent(mkv))
    zmap = resolve_themes()
    for L in lights:
        x, y, z, v = L[:4]
        i, j = min(max(int((x - XMIN) // C), 0), NX - 1), min(max(int((y - YMIN) // C), 0), NY - 1)
        wait = str(L[4]) if len(L) > 4 and L[4] is not None else '0.75'
        col = L[5] if len(L) > 5 and L[5] is not None else light_color(zmap[i][j] or 'room')
        if not isinstance(col, str):
            col = ' '.join(f'{c:g}' for c in col)
        parts.append(ent({'classname': 'light', 'origin': f'{x} {y} {z}', 'light': v,
                          '_color': col, 'wait': wait}))
    for amb in (AMBIENTS if 'AMBIENTS' in globals() else ()):
        ox, oy, oz = amb['origin']
        akv = {'classname': amb['classname'], 'origin': f'{ox} {oy} {oz}'}
        akv.update(amb.get('keys', {}))
        parts.append(ent(akv))
    # wall ribs (non-solid vertical pilasters for 'ribbed'/'fortress' grammars) & wall lamps
    rib_brushes, rib_boxes = wall_ribs()
    if rib_brushes:
        if q2:
            q2_mist_brushes.extend(rib_brushes)
        else:
            parts.append(ent({'classname': 'func_detail_illusionary'}, '\n'.join(rib_brushes)))
    wl = []
    for ((x0, y0, x1, y1), z, di, dj, th) in (torches(rib_boxes=rib_boxes) if USE_TORCHES else []):
        x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
        z0, z1 = z - 16, z + 16
        wt = fixture_tex(th)
        if q2:
            suf = _q2_mist_override_suffix(wt, mist=True)
            f2 = lambda p, q, r, u, v, xo, yo: (
                '( %d %d %d ) ( %d %d %d ) ( %d %d %d ) %s '
                '[ %d %d %d %d ] [ %d %d %d %d ] 0 1 1%s'
            ) % (*p, *q, *r, wt, *u, xo, *v, yo, suf)
            wl.append('\n'.join(['{',
                                  f2((x0, y0, z0), (x0, y0 + 1, z0), (x0, y0, z0 + 1), (0, 1, 0), (0, 0, -1), -y0, z1),
                                  f2((x0, y0, z0), (x0, y0, z0 + 1), (x0 + 1, y0, z0), (1, 0, 0), (0, 0, -1), -x0, z1),
                                  f2((x0, y0, z0), (x0 + 1, y0, z0), (x0, y0 + 1, z0), (1, 0, 0), (0, -1, 0), 0, 0),
                                  f2((x1, y1, z1), (x1, y1 + 1, z1), (x1 + 1, y1, z1), (1, 0, 0), (0, -1, 0), 0, 0),
                                  f2((x1, y1, z1), (x1 + 1, y1, z1), (x1, y1, z1 + 1), (1, 0, 0), (0, 0, -1), -x0, z1),
                                  f2((x1, y1, z1), (x1, y1, z1 + 1), (x1, y1 + 1, z1), (0, 1, 0), (0, 0, -1), -y0, z1), '}']))
        else:
            f = lambda p, q, r, xo, yo: '( %d %d %d ) ( %d %d %d ) ( %d %d %d ) %s %d %d 0 1 1' % (*p, *q, *r, wt, xo, yo)
            wl.append('\n'.join(['{', f((x0, y0, z0), (x0, y0 + 1, z0), (x0, y0, z0 + 1), -y0, z1),
                                  f((x0, y0, z0), (x0, y0, z0 + 1), (x0 + 1, y0, z0), -x0, z1),
                                  f((x0, y0, z0), (x0 + 1, y0, z0), (x0, y0 + 1, z0), 0, 0),
                                  f((x1, y1, z1), (x1, y1 + 1, z1), (x1 + 1, y1, z1), 0, 0),
                                  f((x1, y1, z1), (x1 + 1, y1, z1), (x1, y1, z1 + 1), -x0, z1),
                                  f((x1, y1, z1), (x1, y1, z1 + 1), (x1, y1 + 1, z1), -y0, z1), '}']))
        lx, ly = (x0 + x1) / 2 - di * 20, (y0 + y1) / 2 - dj * 20
        parts.append(ent({'classname': 'light', 'origin': f'{lx:g} {ly:g} {z}', 'light': TORCH_LIGHT,
                          'wait': '1.2', '_color': light_color(th)}))
    if wl:
        if q2:
            q2_mist_brushes.extend(wl)
        else:
            parts.append(ent({'classname': 'func_detail_illusionary'}, '\n'.join(wl)))
    if q2:
        if 'RA2_DEFAULT_ARENA' in globals() and RA2_DEFAULT_ARENA is not None:
            world['arena'] = int(RA2_DEFAULT_ARENA)
        parts[0] = ent(world, '\n'.join(world_brushes + q2_mist_brushes))
    for x, y, z, ang, team in team_spawns:      # CTF: match-start spawns in each base (+ KTX based-spawn mode 2)
        team_classes = (f'info_player_team{team}',) if q2 else (f'info_player_team{team}', f'info_player_team{team}_deathmatch')
        for cls in team_classes:
            parts.append(ent({'classname': cls, 'origin': f'{x} {y} {z + 24}', 'angle': ang}))
    spawn_meta = SPAWN_META if 'SPAWN_META' in globals() else {}
    for n, (x, y, z, ang, lab) in enumerate(spawns):
        skv = {'classname': 'info_player_deathmatch', 'origin': f'{x} {y} {z + 24}', 'angle': ang}
        if q2:
            smeta = spawn_meta.get(n) or spawn_meta.get(str(n))
            if smeta and smeta.get('arena') is not None:
                skv['arena'] = int(smeta['arena'])
        parts.append(ent(skv))
    for x, y, z, ang in (coop_spawns if 'coop_spawns' in globals() else ()):
        parts.append(ent({'classname': 'info_player_coop', 'origin': f'{x} {y} {z + 24}', 'angle': ang}))
    for mon in (MONSTERS if 'MONSTERS' in globals() else ()):
        mkv = {'classname': mon['classname'], 'origin': f"{mon['x']} {mon['y']} {mon['z'] + 24}", 'angle': mon['angle']}
        if mon.get('spawnflags'):
            mkv['spawnflags'] = mon['spawnflags']
        mkv.update(mon.get('keys', {}))
        parts.append(ent(mkv))
    item_meta = ITEM_META if 'ITEM_META' in globals() else {}
    for idx, (cls, x, y, z, flags, lab) in enumerate(items):
        if q2:
            # Q2 pickups use a centred -15..15 box that rests at floor + 15 after droptofloor(),
            # but must be written at floor + 16 (matching Q2 .def -16..16 boxes) because an entity
            # placed flush at +15 hits startsolid and is deleted by G_FreeEdict (g_items.c:866-885).
            # No Q1 CORNER shift; SpawnItem() zeroes spawnflags on ordinary items (g_items.c:985-993).
            ox, oy, oz = x, y, z + 16
            kv = {'classname': cls, 'origin': f'{ox} {oy} {oz}'}
        else:
            if cls in CORNER:
                ox, oy, oz = x - 16, y - 16, z + 8
            elif cls.startswith(('item_artifact', 'item_key', 'item_sigil')):
                ox, oy, oz = x, y, z + 32
            else:
                ox, oy, oz = x, y, z + 8
            kv = {'classname': cls, 'origin': f'{ox} {oy} {oz}'}
            if flags:
                kv['spawnflags'] = flags
        imeta = item_meta.get(idx) or item_meta.get(str(idx))
        if imeta:
            kv.update(imeta)
        parts.append(ent(kv))
    if 'PLAYER_START' in globals() and PLAYER_START is not None:
        x, y, z, ang = PLAYER_START[:4]
    elif q2:
        x, y, z, ang, _ = (spawns or team_spawns or [(0, 0, 0, 0, '')])[0]
    else:
        x, y, z, ang, _ = (spawns or [(0, 0, 0, 0, '')])[0]
    parts.append(ent({'classname': 'info_player_start', 'origin': f'{x} {y} {z + 24}', 'angle': ang}))
    if not q2 and 'PLAYER_START2' in globals() and PLAYER_START2 is not None:
        x2, y2, z2, ang2 = PLAYER_START2[:4]
        parts.append(ent({'classname': 'info_player_start2', 'origin': f'{x2} {y2} {z2 + 24}', 'angle': ang2}))
    if q2:
        ra2_list = RA2_ARENAS if 'RA2_ARENAS' in globals() else []
        if ra2_list:
            for ar in ra2_list:
                parts.append(ent({
                    'classname': 'info_player_intermission',
                    'origin': ar['origin'],
                    'angles': ar['angles'],
                    'arena': int(ar['arena']),
                    'message': ar['message'],
                }))
        else:
            parts.append(ent({'classname': 'info_player_intermission', 'origin': INTERMISSION[0], 'angles': INTERMISSION[1]}))
    else:
        parts.append(ent({'classname': 'info_intermission', 'origin': INTERMISSION[0], 'mangle': INTERMISSION[1]}))
    with open(path, 'w') as fh:
        fh.write(''.join(parts))
    for msg in zone_floor_warnings():
        print(msg, file=sys.stderr)
    for msg in wiring_warnings():
        print(msg, file=sys.stderr)
    for msg in stair_warnings():
        print(msg, file=sys.stderr)
    for msg in rotunda_warnings():
        print(msg, file=sys.stderr)
    return len(bs)


def write_route(path):
    """Write a KTX race/routes/<mapname>.route file for all declared RACE_ROUTES."""
    routes = RACE_ROUTES if 'RACE_ROUTES' in globals() else []
    if not routes:
        return 0
    w_tok = {'no': 'raceWeaponNo', 'allowed': 'raceWeaponAllowed', '2s': 'raceWeapon2s'}
    f_tok = {'no': 'raceFalseStartNo', 'yes': 'raceFalseStartYes'}
    lines = []
    for rt in routes:
        rnodes = rt['nodes']
        if len(rnodes) < 2:
            continue
        lines.append('race_route_add_start')
        for pt in rnodes:
            nx, ny, nz = pt[0], pt[1], pt[2]
            yaw = pt[3] if len(pt) >= 4 else 0
            pitch = pt[4] if len(pt) >= 5 else 0
            lines.append(f'    race_add_route_node {nx:g} {ny:g} {nz + 24:g} {pitch:g} {yaw:g}')
        rname = rt['name'].replace('"', "'").replace('\r', ' ').replace('\n', ' ')
        rdesc = (rt.get('desc') or rt['name']).replace('"', "'").replace('\r', ' ').replace('\n', ' ')
        lines.append('')
        lines.append(f'    race_set_route_name "{rname}" "{rdesc}"')
        lines.append(f'    race_set_route_timeout {rt["timeout"]:g}')
        lines.append(f'    race_set_route_weapon_mode {w_tok[rt["weapon_mode"]]}')
        lines.append(f'    race_set_route_falsestart_mode {f_tok[rt["falsestart"]]}')
        lines.append('race_route_add_end')
        lines.append('')
    with open(path, 'w') as fh:
        fh.write('\n'.join(lines))
    return len(routes)


def _dump_room_themes():
    """Compact half-split spans of doorway and multi-storey themes in `rooms`."""
    buckets = {}
    for (i, j), entries in (rooms.items() if 'rooms' in globals() else ()):
        side = 1 if XMIN + i * C + C / 2 >= 0 else -1
        base_th = theme[i][j]
        for z0, z1, th, is_door in entries:
            if th and (is_door or th != base_th):
                buckets.setdefault((th, z0, z1, bool(is_door), side), set()).add((i, j))
    out = []
    for (th, z0, z1, is_door, _side), cell_set in sorted(buckets.items()):
        remaining = set(cell_set)
        while remaining:
            seed = min(remaining)
            comp = [seed]
            remaining.remove(seed)
            stack = [seed]
            while stack:
                ci, cj = stack.pop()
                for nb in ((ci + 1, cj), (ci - 1, cj), (ci, cj + 1), (ci, cj - 1)):
                    if nb in remaining:
                        remaining.remove(nb)
                        comp.append(nb)
                        stack.append(nb)
            xs = [XMIN + ci * C for ci, _cj in comp]
            ys = [YMIN + cj * C for _ci, cj in comp]
            out.append(dict(
                rect=[min(xs), min(ys), max(xs) + C, max(ys) + C],
                z0=z0, z1=z1, th=th, door=is_door, cells=len(comp),
            ))
    return out


def _dump_surface_textures():
    """Collect resolved texture names by surface category for check.py mixed-blockout checks."""
    cats = {}

    def add(cat, tex):
        if tex:
            cats.setdefault(cat, set()).add(str(tex))

    active_themes = {t for row in theme for t in row if t}
    theme_max_h = {}
    for (ri, rj), entries in (rooms.items() if 'rooms' in globals() else ()):
        air_spans = _air([(a, b, m) for a, b, m in cols[ri][rj] if m != 'ceil_slope'])
        for f, c in air_spans:
            th = room_theme(ri, rj, f, theme)
            if th and (th == theme[ri][rj] or any(e[2] == th for e in entries)):
                active_themes.add(th)
                h = c - f
                if h > theme_max_h.get(th, 0):
                    theme_max_h[th] = h
    if not active_themes:
        active_themes = {'room'}
    sorted_themes = sorted(active_themes)
    explicit_strip = globals().get('EXPLICIT_STRIP') or ()
    trim_z = globals().get('TRIM_Z') or {}
    split_z = globals().get('SPLIT_Z') or {}
    glass_z = globals().get('GLASS_Z') or {}
    for th in sorted_themes:
        g = wall_grammar(th)
        roles = ['wall']
        if g.get('base_h', 0) > 0:
            roles.append('base')
        if g.get('strip') or th in explicit_strip:
            roles.append('strp')
        if g.get('cornice') or g.get('sill') or g.get('architrave') or g.get('ribs'):
            roles.append('trim')
        if th in trim_z or (g.get('band_offset') is not None and (
            th not in theme_max_h or theme_max_h[th] >= g.get('band_min_h', 192)
        )):
            roles.append('band')
        if th in split_z:
            roles.append('wall_lo')
        if th in glass_z:
            roles.append('glass')
        for role in roles:
            try:
                for t in textures('wall', th, role):
                    add('world', t)
            except KeyError:
                pass
        if USE_TORCHES and g.get('torches'):
            add('wall_lamps', fixture_tex(th))

    active_mats = {
        m for i in range(NX) for j in range(NY) for _a, _b, m in cols[i][j]
        if m not in (None, 'diag', 'ramp', 'stair_step', 'clip')
    }
    if globals().get('OFFGRID_STAIRS'):
        active_mats.add('stair')
        if any(entry[7] for entry in OFFGRID_STAIRS):
            active_mats.add('flank')
    sample_th = sorted_themes[0]
    for m in sorted(active_mats):
        try:
            for t in textures(m, sample_th, None):
                add('world', t)
        except KeyError:
            pass

    for entry in list(globals().get('FLOOR_DECALS') or ()) + list(globals().get('CEIL_DECALS') or ()):
        if len(entry) >= 6:
            add('inlays', map_tex(entry[5]))

    if 'EDGE_TEX' in globals() and EDGE_TEX:
        edge_used = bool(decals) or bool(globals().get('STRIP_RAMPS'))
        if not edge_used and 'TRUSSES' in globals():
            edge_used = any(tr[7] is None for tr in TRUSSES)
        if not edge_used:
            for mv in MOVERS:
                if mv.get('side_tex') is None:
                    cls = mv.get('classname', '')
                    fit = bool(mv.get('fit', False))
                    raw_c = mv.get('center')
                    default_w = (cls == 'func_door_secret' and not fit and not bool(raw_c))
                    world_u = bool(mv.get('world_u', default_w))
                    if cls in ('func_button', 'func_plat') or (
                        cls in ('func_door', 'func_episodegate', 'func_bossgate') and not world_u
                    ):
                        edge_used = True
                        break
        if edge_used:
            add('edge_tex', map_tex(EDGE_TEX))

    for t in (globals().get('RAMP_TEX') or {}).values():
        add('ramps', map_tex(t))
    for t in (globals().get('DIAG_RAMP_TEX') or {}).values():
        add('diag_ramps', map_tex(t))
    return {k: sorted(v) for k, v in sorted(cats.items()) if v}


def dump_data(path=None):
    pgroups = [PRISM_META[k].get('group') if 'PRISM_META' in globals() and k < len(PRISM_META) else None
               for k in range(len(PRISMS))]
    q2 = _is_q2_mode()
    if q2:
        _q2_init_search_paths(path)
        q2_liquids = [(r, z0, z1, map_tex(t)) for r, z0, z1, t in liquids]
    tele_meta = {str(k): v for k, v in (TELE_META.items() if 'TELE_META' in globals() else ())}
    item_meta = {str(k): v for k, v in (ITEM_META.items() if 'ITEM_META' in globals() else ())}
    pstart = list(PLAYER_START) if ('PLAYER_START' in globals() and PLAYER_START is not None) else None
    pstart2 = list(PLAYER_START2) if ('PLAYER_START2' in globals() and PLAYER_START2 is not None) else None
    def _inlay_record(d, ceiling):
        x0, y0, x1, y1, z, t = d[:6]
        rec = {'rect': [x0, y0, x1, y1], 'z': z, 'tex': map_tex(t) if q2 else t, 'ceiling': ceiling}
        if len(d) > 6 and d[6]:
            rec['seamless'] = True
        return rec
    inlays = [
        _inlay_record(d, False) for d in (FLOOR_DECALS if 'FLOOR_DECALS' in globals() else ())
    ] + [
        _inlay_record(d, True) for d in (CEIL_DECALS if 'CEIL_DECALS' in globals() else ())
    ]
    payload = {'C': C, 'XMIN': XMIN, 'YMIN': YMIN, 'NX': NX, 'NY': NY, 'BOT': BOT, 'TOP': TOP,
               'mode': MODE if 'MODE' in globals() else 'arena',
               'sym': SYM if 'SYM' in globals() else 'none',
               'team_pair': dict(TEAM_PAIR) if 'TEAM_PAIR' in globals() else {},
               'room_themes': _dump_room_themes(),
               'surface_textures': _dump_surface_textures(),
               'worldtype': _validated_worldtype(),
               'cols': [[[[a, b, m] for a, b, m in cols[i][j]] for j in range(NY)] for i in range(NX)],
               'theme': theme, 'feet': stair_feet, 'stairs': STAIRS if 'STAIRS' in globals() else [],
               'spawns': spawns, 'team_spawns': team_spawns,
               'player_start': pstart,
               'player_start2': pstart2,
               'coop_spawns': coop_spawns if 'coop_spawns' in globals() else [],
               'perches': perches, 'items': items, 'item_meta': item_meta,
               'monsters': MONSTERS if 'MONSTERS' in globals() else [],
               'triggers': TRIGGERS if 'TRIGGERS' in globals() else [],
               'ambients': AMBIENTS if 'AMBIENTS' in globals() else [],
               'lights': lights, 'labels': labels,
               'teleports': teleports, 'tele_meta': tele_meta,
               'tele_dests': dict(TELE_DESTS) if 'TELE_DESTS' in globals() else {},
               'race_routes': RACE_ROUTES if 'RACE_ROUTES' in globals() else [],
               'liquids': q2_liquids if q2 else liquids,
               'decals': decals, 'inlays': inlays, 'ramps': RAMPS, 'prisms': PRISMS,
               'movers': MOVERS, 'tele_fixtures': TELE_FIXTURES,
               'path_corners': PATH_CORNERS if 'PATH_CORNERS' in globals() else [],
               'prism_groups': pgroups,
               'sloped_ceils': SLOPED_CEILS if 'SLOPED_CEILS' in globals() else [],
               'arch_trims': ARCH_TRIMS if 'ARCH_TRIMS' in globals() else [],
               'trusses': TRUSSES if 'TRUSSES' in globals() else [],
               'buttresses': BUTTRESSES if 'BUTTRESSES' in globals() else [],
               'diag_ramps': DIAG_RAMPS if 'DIAG_RAMPS' in globals() else [],
               'clips': CLIPS if 'CLIPS' in globals() else [],
               'wall_grammar': WALL_GRAMMAR,
               'zone_grammar': ZONE_GRAMMAR,
               'zone_floor_warnings': zone_floor_warnings(),
               'wiring_warnings': wiring_warnings(),
               'stair_warnings': stair_warnings(),
               'rotunda_warnings': rotunda_warnings(),
               'pushes': [(r, z, dx, dy, dz, 90) for r, z, dx, dy, dz, s, a in pushes]}
    dmeta = {str(k): v for k, v in (DECAL_META.items() if 'DECAL_META' in globals() else ())}
    if dmeta:
        payload['decal_meta'] = dmeta
    lmeta = {str(k): v for k, v in (LIQUID_META.items() if 'LIQUID_META' in globals() else ())}
    if lmeta:
        payload['liquid_meta'] = lmeta
    pmeta = {str(k): v for k, v in (PUSH_META.items() if 'PUSH_META' in globals() else ())}
    if pmeta:
        payload['push_meta'] = pmeta
    if q2:
        if pstart is not None:
            sx, sy, sz, sang = pstart[:4]
        else:
            sx, sy, sz, sang, _ = (spawns or team_spawns or [(0, 0, 0, 0, '')])[0]
        payload['game'] = 'q2'
        payload['texset'] = _q2_texset_val()
        payload['sky'] = _q2_sky_val()
        payload['player_starts'] = [(sx, sy, sz, sang)]
        payload['liquid_contents'] = {
            tm: _q2_tex_contents(tm)
            for tm in sorted({entry[3] for entry in q2_liquids})
        }
        smeta = {str(k): v for k, v in (SPAWN_META.items() if 'SPAWN_META' in globals() else ())}
        if smeta:
            payload['spawn_meta'] = smeta
        if 'RA2_ARENAS' in globals() and RA2_ARENAS:
            payload['ra2_arenas'] = list(RA2_ARENAS)
        if 'RA2_DEFAULT_ARENA' in globals() and RA2_DEFAULT_ARENA is not None:
            payload['ra2_default_arena'] = int(RA2_DEFAULT_ARENA)
    return payload


def dump(path):
    with open(path, 'w') as fh:
        json.dump(dump_data(path), fh)


if __name__ == '__main__':
    import os
    out = sys.argv[1] if len(sys.argv) > 1 else '.'
    route_fmt = RACE_ROUTE_FORMAT if 'RACE_ROUTE_FORMAT' in globals() else 'bsp'
    if route_fmt not in ('bsp', 'route', 'both'):
        raise ValueError(f"RACE_ROUTE_FORMAT must be 'bsp', 'route', or 'both', got {route_fmt!r}")
    n = write_map(f'{out}/{NAME}.map')
    dump(f'{out}/{NAME}.json')
    routes_decl = RACE_ROUTES if 'RACE_ROUTES' in globals() else []
    route_path = f'{out}/{NAME}.route'
    n_route_file = write_route(route_path) if route_fmt in ('route', 'both') else 0
    if route_fmt == 'bsp' and os.path.exists(route_path):
        print(
            f"warning: stale {NAME}.route exists while RACE_ROUTE_FORMAT='bsp' embeds routes in {NAME}.map "
            f"(remove {NAME}.route so KTX does not load duplicate routes)",
            file=sys.stderr,
        )
    if route_fmt == 'bsp' and routes_decl:
        rt_note = f', {len(routes_decl)} race route(s) embedded in {NAME}.map'
    elif route_fmt == 'route' and n_route_file:
        rt_note = f', {n_route_file} race route(s) -> {NAME}.route'
    elif route_fmt == 'both' and n_route_file:
        rt_note = f', {n_route_file} race route(s) in {NAME}.map + {NAME}.route (install only one on KTX)'
    else:
        rt_note = ''
    sp_parts = []
    if 'MONSTERS' in globals() and MONSTERS:
        sp_parts.append(f'{len(MONSTERS)} monsters')
    if 'TRIGGERS' in globals() and TRIGGERS:
        sp_parts.append(f'{len(TRIGGERS)} triggers')
    if 'AMBIENTS' in globals() and AMBIENTS:
        sp_parts.append(f'{len(AMBIENTS)} ambients')
    sp_note = (', ' + ', '.join(sp_parts)) if sp_parts else ''
    print(f'{n} brushes, {len(lights)} lights, {len(spawns)} spawns, {len(items)} items{sp_note}{rt_note}')
