"""Multi-map Quake 1 single-player episode scaffolding, validation, and packaging (qmap-ai-toolkit).

Manages multi-map SP episodes with stable map filenames (required by trigger_changelevel's
hardcoded `map` key), optional start.bsp hub validation, cross-map carry-over / pistol-start
audits, and engine-ready `-game <mod>/maps/` or Quake 1 `PACK` (`pak0.pak`) packaging.

Subcommands:
    init     Scaffold a multi-map episode directory from template/ (with episode.json, build_episode.sh,
             and fallback hub DM spawns under --hub)
    check    Validate trigger_changelevel chains, reachability, hub entities & hub DM spawn coverage,
             per-skill monster HP vs. non-secret ammo budgets, and pistol-start notes across generator
             JSON, compiled BSP (BSP29/BSP2/BSP2rmq), or .map files
    package  Validate and stage `-game <mod>/maps/` or `<mod>/pak0.pak` for Ironwail/QuakeSpasm/vkQuake
    inspect-pak  List entries inside a Quake 1 .pak archive

Exit codes:
    0  clean (no hard problems)
    1  hard validation / packaging / input error
"""
import argparse
import collections
import json
import os
import pathlib
import re
import shutil
import stat
import struct
import sys

_QMAP_DIR = str(pathlib.Path(__file__).resolve().parent)
if _QMAP_DIR not in sys.path:
    sys.path.insert(0, _QMAP_DIR)
import check as _check  # noqa: E402

MAP_NAME_RE = re.compile(r'^[A-Za-z0-9_-]+$')
MOD_NAME_RE = re.compile(r'^[a-z0-9_-]+$')
BSP_MAGICS = {b'\x1d\x00\x00\x00', b'BSP2', b'2PSB'}
PAK_MAGIC = b'PACK'
PAK_ENTRY_SIZE = 64
PAK_NAME_MAX = 55
PAK_MAX_FILES = 2048
VALID_SIGIL_BITS = (1, 2, 4, 8)
SIGIL_LABELS = {1: 'E1', 2: 'E2', 4: 'E3', 8: 'E4'}
VALID_SKILL_MSGS = frozenset({'0', '1', '2', '3'})
CORE_SKILL_MSGS = ('0', '1', '2')
SKILL_NAMES = {'0': 'Easy', '1': 'Normal', '2': 'Hard', '3': 'Nightmare'}

HEAVY_MONSTERS = frozenset({
    'monster_ogre', 'monster_ogre_marksman', 'monster_hell_knight', 'monster_demon1',
    'monster_shalrath', 'monster_shambler',
})
EXPLOSIVE_WEAPONS = frozenset({'weapon_grenadelauncher', 'weapon_rocketlauncher'})
ANTI_SHAMBLER_WEAPONS = frozenset({
    'weapon_supershotgun', 'weapon_nailgun', 'weapon_supernailgun', 'weapon_lightning',
})


# ---------------------------------------------------------------------------
# Quake 1 BSP / .map / JSON entity extraction (stdlib only)
# ---------------------------------------------------------------------------
def parse_ent_text(text):
    """Parse Quake entity lump text into a list of key->value dicts."""
    ents = []
    for block in re.findall(r'\{([^{}]*)\}', text):
        kv = dict(re.findall(r'"([^"]*)"\s*"([^"]*)"', block))
        if kv:
            ents.append(kv)
    return ents


def _read_bsp_entities_and_models(path):
    """Read LUMP_ENTITIES (lump 0) and LUMP_MODELS (lump 14) bounds from a Quake 1 BSP."""
    raw = pathlib.Path(path).read_bytes()
    if len(raw) < 12:
        raise ValueError(f'{path}: truncated BSP header ({len(raw)} bytes)')
    magic = raw[:4]
    if magic in (b'IBSP', b'QBSP'):
        ver = struct.unpack_from('<I', raw, 4)[0]
        raise ValueError(
            f'{path}: Quake 2 BSP ({magic.decode("ascii")}:{ver}) is not supported by episode.py '
            f'(Quake 1 BSP29/BSP2/2PSB only)'
        )
    if magic not in BSP_MAGICS:
        raise ValueError(f'{path}: unsupported BSP magic {magic!r} (expected BSP29/BSP2/2PSB)')
    ofs, length = struct.unpack_from('<II', raw, 4)
    if ofs + length > len(raw):
        raise ValueError(f'{path}: entity lump ({ofs}..{ofs + length}) exceeds file size {len(raw)}')
    ent_text = raw[ofs:ofs + length].split(b'\x00', 1)[0].decode('latin1', errors='replace')
    ents = parse_ent_text(ent_text)

    models = []
    if len(raw) >= 124:
        m_ofs, m_len = struct.unpack_from('<II', raw, 4 + 14 * 8)
        if m_len >= 64 and m_ofs + m_len <= len(raw):
            for pos in range(m_ofs, m_ofs + (m_len // 64) * 64, 64):
                mn_x, mn_y, mn_z, mx_x, mx_y, mx_z = struct.unpack_from('<6f', raw, pos)
                models.append(((mn_x, mn_y, mn_z), (mx_x, mx_y, mx_z)))
    return ents, models


def read_bsp_entities(path):
    """Read LUMP_ENTITIES (lump 0) from a Quake 1 BSP29, BSP2, or BSP2rmq file."""
    ents, _models = _read_bsp_entities_and_models(path)
    return ents


def _strip_line_comment(raw_line):
    in_quote = False
    i, n = 0, len(raw_line)
    while i < n:
        ch = raw_line[i]
        if ch == '"':
            in_quote = not in_quote
        elif not in_quote and ch == '/' and i + 1 < n and raw_line[i + 1] == '/':
            return raw_line[:i]
        i += 1
    return raw_line


_MAP_NUM = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
_MAP_PLANE_RE = re.compile(
    rf'^\(\s*({_MAP_NUM})\s+({_MAP_NUM})\s+({_MAP_NUM})\s*\)\s*'
    rf'\(\s*({_MAP_NUM})\s+({_MAP_NUM})\s+({_MAP_NUM})\s*\)\s*'
    rf'\(\s*({_MAP_NUM})\s+({_MAP_NUM})\s+({_MAP_NUM})\s*\)'
)


def _convex_brush_aabb(planes):
    """Compute exact tight AABB of a convex .map brush via 3-plane half-space intersections."""
    hs = []
    for p1, p2, p3 in planes:
        ux, uy, uz = p3[0] - p1[0], p3[1] - p1[1], p3[2] - p1[2]
        vx, vy, vz = p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        mag = (nx * nx + ny * ny + nz * nz) ** 0.5
        if mag < 1e-8:
            continue
        nx, ny, nz = nx / mag, ny / mag, nz / mag
        d = nx * p1[0] + ny * p1[1] + nz * p1[2]
        hs.append((nx, ny, nz, d))
    n = len(hs)
    if n < 4:
        return None
    verts_out = []
    verts_in = []
    for i in range(n - 2):
        a1, b1, c1, d1 = hs[i]
        for j in range(i + 1, n - 1):
            a2, b2, c2, d2 = hs[j]
            for k in range(j + 1, n):
                a3, b3, c3, d3 = hs[k]
                det = (
                    a1 * (b2 * c3 - c2 * b3)
                    - b1 * (a2 * c3 - c2 * a3)
                    + c1 * (a2 * b3 - b2 * a3)
                )
                if abs(det) < 1e-7:
                    continue
                px = (
                    d1 * (b2 * c3 - c2 * b3)
                    - b1 * (d2 * c3 - c2 * d3)
                    + c1 * (d2 * b3 - b2 * d3)
                ) / det
                py = (
                    a1 * (d2 * c3 - c2 * d3)
                    - d1 * (a2 * c3 - c2 * a3)
                    + c1 * (a2 * d3 - d2 * a3)
                ) / det
                pz = (
                    a1 * (b2 * d3 - d2 * b3)
                    - b1 * (a2 * d3 - d2 * a3)
                    + d1 * (a2 * b3 - b2 * a3)
                ) / det
                if all(nx * px + ny * py + nz * pz <= dd + 1e-2 for nx, ny, nz, dd in hs):
                    verts_out.append((px, py, pz))
                elif all(nx * px + ny * py + nz * pz >= dd - 1e-2 for nx, ny, nz, dd in hs):
                    verts_in.append((px, py, pz))
    verts = verts_out or verts_in
    if not verts:
        return None
    xs = [p[0] for p in verts]
    ys = [p[1] for p in verts]
    zs = [p[2] for p in verts]
    return (min(xs), min(ys), max(xs), max(ys)), min(zs), max(zs)


def _read_map_entities_and_secrets(path):
    """Parse top-level entity dicts plus trigger_secret brush AABBs from a Quake .map file."""
    text = pathlib.Path(path).read_text(encoding='latin1', errors='replace')
    ents = []
    secret_boxes = []
    depth = 0
    cur = None
    cur_brushes = []
    b_xs, b_ys, b_zs = [], [], []
    b_planes = []

    for raw_line in text.splitlines():
        line = _strip_line_comment(raw_line).strip()
        if not line:
            continue
        if line == '{':
            depth += 1
            if depth == 1:
                cur = {}
                cur_brushes = []
            elif depth == 2:
                b_xs, b_ys, b_zs = [], [], []
                b_planes = []
            continue
        if line == '}':
            if depth == 2 and cur is not None:
                if len(b_xs) >= 2 and len(b_ys) >= 2 and len(b_zs) >= 2 and len(b_planes) == 6:
                    cur_brushes.append(((min(b_xs), min(b_ys), max(b_xs), max(b_ys)), min(b_zs), max(b_zs)))
                elif b_planes:
                    aabb = _convex_brush_aabb(b_planes)
                    if aabb is not None:
                        cur_brushes.append(aabb)
            elif depth == 1 and cur is not None:
                if cur:
                    ents.append(cur)
                    if (cur.get('classname') or '').strip() == 'trigger_secret' and cur_brushes:
                        sf = int(float(cur.get('spawnflags', 0) or 0))
                        for r, z0, z1 in cur_brushes:
                            secret_boxes.append((r, z0, z1, sf))
                cur = None
                cur_brushes = []
            depth = max(0, depth - 1)
            continue
        if depth == 1 and cur is not None:
            m = re.match(r'^"([^"]*)"\s+"([^"]*)"$', line)
            if m:
                cur[m.group(1)] = m.group(2)
        elif depth == 2 and cur is not None:
            pm = _MAP_PLANE_RE.match(line)
            if pm:
                v = [float(g) for g in pm.groups()]
                x1, y1, z1, x2, y2, z2, x3, y3, z3 = v
                b_planes.append(((x1, y1, z1), (x2, y2, z2), (x3, y3, z3)))
                if abs(x1 - x2) < 1e-4 and abs(x1 - x3) < 1e-4:
                    b_xs.append(x1)
                if abs(y1 - y2) < 1e-4 and abs(y1 - y3) < 1e-4:
                    b_ys.append(y1)
                if abs(z1 - z2) < 1e-4 and abs(z1 - z3) < 1e-4:
                    b_zs.append(z1)
    return ents, secret_boxes


def read_map_entities(path):
    """Parse top-level entity key/value dictionaries from a Quake .map file (skipping brush blocks)."""
    ents, _secret_boxes = _read_map_entities_and_secrets(path)
    return ents


def _parse_origin(val):
    if not isinstance(val, str):
        return None
    parts = val.split()
    if len(parts) < 3:
        return None
    try:
        return float(parts[0]), float(parts[1]), float(parts[2])
    except ValueError:
        return None


def _summarize_entities(name, ents, source_path, source_kind, *, secret_boxes=(), models=(),
                        target_profile='standalone', include_budget_raw=False):
    """Build normalized episode-validation metadata from parsed Quake entity dicts."""
    changelevels = []
    setskills = []
    episodegates = []
    bossgates = []
    sigils = []
    weapons = set()
    armors = collections.Counter()
    monsters = collections.Counter()
    keys = set()
    monster_entries = []
    item_entries = []
    resolved_secrets = list(secret_boxes or ())
    has_player_start = False
    has_player_start2 = False
    coop_count = 0
    dm_count = 0
    has_oldone = False

    for e in ents:
        cl = (e.get('classname') or '').strip()
        sf = int(float(e.get('spawnflags', 0) or 0))
        if cl == 'info_player_start':
            has_player_start = True
        elif cl == 'info_player_start2':
            has_player_start2 = True
        elif cl == 'info_player_coop':
            coop_count += 1
        elif cl == 'info_player_deathmatch':
            if not (sf & 2048):
                dm_count += 1
        elif cl == 'trigger_changelevel':
            raw_map = e.get('map')
            changelevels.append({
                'map': raw_map.strip() if isinstance(raw_map, str) else '',
                'raw_map': raw_map,
                'spawnflags': sf,
            })
        elif cl == 'trigger_setskill':
            setskills.append({
                'message': (e.get('message') or '').strip(),
                'spawnflags': sf,
            })
        elif cl == 'trigger_secret':
            mref = (e.get('model') or '').strip()
            if models and mref.startswith('*') and mref[1:].isdigit():
                mi = int(mref[1:])
                if 0 < mi < len(models):
                    mn, mx = models[mi]
                    ox, oy, oz = _parse_origin(e.get('origin')) or (0.0, 0.0, 0.0)
                    resolved_secrets.append((
                        (mn[0] + ox, mn[1] + oy, mx[0] + ox, mx[1] + oy),
                        mn[2] + oz, mx[2] + oz, sf,
                    ))
        elif cl == 'func_episodegate':
            episodegates.append({'spawnflags': sf})
        elif cl == 'func_bossgate':
            bossgates.append({'spawnflags': sf})
        elif cl == 'item_sigil':
            sigils.append({'spawnflags': sf})
        elif cl == 'item_key1':
            keys.add('silver')
        elif cl == 'item_key2':
            keys.add('gold')
        elif cl.startswith('weapon_'):
            weapons.add(cl)
        elif cl in ('item_armor1', 'item_armor2', 'item_armorInv'):
            armors[cl] += 1
        elif cl.startswith('monster_'):
            monster_entries.append((cl, sf))
            if cl == 'monster_zombie' and (sf & 1):
                continue
            monsters[cl] += 1
            if cl == 'monster_oldone':
                has_oldone = True

        if cl.startswith(('weapon_', 'item_')):
            orig = _parse_origin(e.get('origin'))
            if orig is not None:
                ox, oy, oz = orig
                if cl in _check.SP_CORNER_ITEMS:
                    cx, cy, cz = ox + 16.0, oy + 16.0, oz - 8.0
                elif cl.startswith(('item_artifact', 'item_key', 'item_sigil')):
                    cx, cy, cz = ox, oy, oz - 32.0
                else:
                    cx, cy, cz = ox, oy, oz - 8.0
            else:
                cx = cy = cz = None
            item_entries.append((cl, cx, cy, cz, sf, ''))

    sp_budget = _check.compute_sp_budget(
        monster_entries, item_entries, secret_boxes=resolved_secrets, target_profile=target_profile,
    )
    out = {
        'name': name,
        'source_path': str(source_path),
        'source_kind': source_kind,
        'mode': None,
        'has_player_start': has_player_start,
        'has_player_start2': has_player_start2,
        'coop_count': coop_count,
        'dm_count': dm_count,
        'changelevels': changelevels,
        'setskills': setskills,
        'episodegates': episodegates,
        'bossgates': bossgates,
        'sigils': sigils,
        'weapons': sorted(weapons),
        'armors': dict(sorted(armors.items())),
        'monsters': dict(sorted(monsters.items())),
        'monster_total': sum(monsters.values()),
        'has_oldone': has_oldone,
        'keys': sorted(keys),
        'sp_budget': sp_budget,
    }
    if include_budget_raw:
        out['_budget_raw'] = (monster_entries, item_entries, resolved_secrets)
    return out


def _summarize_json(name, data, source_path, *, target_profile='standalone', include_budget_raw=False):
    """Build normalized episode-validation metadata from a generator .json dump."""
    if isinstance(data, dict) and str(data.get('game') or '').strip().lower() == 'q2':
        raise ValueError(
            f'{source_path}: Quake 2 JSON (game=q2) is not supported by episode.py '
            f'(Quake 1 single-player episodes only)'
        )
    changelevels = []
    setskills = []
    episodegates = []
    bossgates = []
    sigils = []
    weapons = set()
    armors = collections.Counter()
    monsters = collections.Counter()
    keys = set()
    secret_boxes = []
    has_oldone = False

    for tr in data.get('triggers') or ():
        cl = tr.get('classname', '')
        tk = tr.get('keys') or {}
        sf = int(tk.get('spawnflags', 0) or 0)
        if cl == 'trigger_changelevel':
            raw_map = tk.get('map')
            changelevels.append({
                'map': raw_map.strip() if isinstance(raw_map, str) else '',
                'raw_map': raw_map,
                'spawnflags': sf,
            })
        elif cl == 'trigger_setskill':
            setskills.append({
                'message': str(tk.get('message', '')).strip(),
                'spawnflags': sf,
            })
        elif cl == 'trigger_secret' and 'rect' in tr:
            secret_boxes.append((tr['rect'], tr['z0'], tr['z1'], sf))

    for mv in data.get('movers') or ():
        cl = mv.get('classname', '')
        mk = mv.get('keys') or {}
        sf = int(mk.get('spawnflags', 0) or 0)
        if cl == 'func_episodegate':
            episodegates.append({'spawnflags': sf})
        elif cl == 'func_bossgate':
            bossgates.append({'spawnflags': sf})

    for row in data.get('items') or ():
        cl = row[0]
        sf = int(row[4] or 0) if len(row) > 4 else 0
        if cl == 'item_sigil':
            sigils.append({'spawnflags': sf})
        elif cl == 'item_key1':
            keys.add('silver')
        elif cl == 'item_key2':
            keys.add('gold')
        elif cl.startswith('weapon_'):
            weapons.add(cl)
        elif cl in ('item_armor1', 'item_armor2', 'item_armorInv'):
            armors[cl] += 1

    for mon in data.get('monsters') or ():
        cl = mon.get('classname', '')
        sf = int(mon.get('spawnflags', 0) or 0)
        if cl == 'monster_zombie' and (sf & 1):
            continue
        monsters[cl] += 1
        if cl == 'monster_oldone':
            has_oldone = True

    monster_entries = data.get('monsters') or ()
    item_entries = data.get('items') or ()
    sp_budget = _check.compute_sp_budget(
        monster_entries, item_entries, secret_boxes=secret_boxes, target_profile=target_profile,
    )
    has_pstart = data.get('player_start') is not None or bool(data.get('spawns'))
    out = {
        'name': name,
        'source_path': str(source_path),
        'source_kind': 'json',
        'mode': data.get('mode'),
        'has_player_start': has_pstart,
        'has_player_start2': data.get('player_start2') is not None,
        'coop_count': len(data.get('coop_spawns') or ()),
        'dm_count': len(data.get('spawns') or ()),
        'changelevels': changelevels,
        'setskills': setskills,
        'episodegates': episodegates,
        'bossgates': bossgates,
        'sigils': sigils,
        'weapons': sorted(weapons),
        'armors': dict(sorted(armors.items())),
        'monsters': dict(sorted(monsters.items())),
        'monster_total': sum(monsters.values()),
        'has_oldone': has_oldone,
        'keys': sorted(keys),
        'sp_budget': sp_budget,
    }
    if include_budget_raw:
        out['_budget_raw'] = (monster_entries, item_entries, secret_boxes)
    return out


def extract_map_info(name, path, source_kind=None, *, target_profile='standalone', include_budget_raw=False):
    """Extract normalized episode metadata from a .bsp, .json, or .map file."""
    p = pathlib.Path(path)
    kind = source_kind or p.suffix.lstrip('.').lower()
    if kind == 'bsp':
        ents, models = _read_bsp_entities_and_models(p)
        return _summarize_entities(
            name, ents, p, 'bsp', models=models,
            target_profile=target_profile, include_budget_raw=include_budget_raw,
        )
    if kind == 'json':
        return _summarize_json(
            name, json.loads(p.read_text(encoding='utf-8')), p,
            target_profile=target_profile, include_budget_raw=include_budget_raw,
        )
    if kind == 'map':
        ents, secret_boxes = _read_map_entities_and_secrets(p)
        return _summarize_entities(
            name, ents, p, 'map', secret_boxes=secret_boxes,
            target_profile=target_profile, include_budget_raw=include_budget_raw,
        )
    raise ValueError(f'unsupported map artifact format {kind!r} for {p}')


# ---------------------------------------------------------------------------
# Manifest loading & artifact resolution
# ---------------------------------------------------------------------------
def load_manifest(target):
    """Load episode.json from a file path or directory, or synthesize one from a maps directory."""
    p = pathlib.Path(target)
    if p.is_dir():
        manifest_path = p / 'episode.json'
        if manifest_path.is_file():
            p = manifest_path
        else:
            # Bare directory of .bsp / .json maps (e.g. dist/<mod>/maps/)
            found = {}
            for ext in ('.bsp', '.json', '.map'):
                for f in sorted(p.glob(f'*{ext}')):
                    if f.name == 'episode.json' or f.name.endswith('.texcheck.json'):
                        continue
                    found.setdefault(f.stem, []).append(f)
            names = sorted(found)
            entry = 'start' if 'start' in found else (names[0] if names else '')
            return {
                'base_dir': p,
                'manifest_path': None,
                'mod': p.parent.name if p.name == 'maps' else p.name,
                'title': p.name,
                'entry': entry,
                'maps': [{'name': n, 'dir': '.', 'hub': n == 'start'} for n in names],
                'external_maps': [],
                'terminal_maps': [],
                'extra_files': [],
            }
    raw = json.loads(p.read_text(encoding='utf-8'))
    if not isinstance(raw, dict):
        raise ValueError(f'{p}: episode manifest must be a JSON object')
    norm_maps = []
    for item in raw.get('maps') or ():
        if isinstance(item, str):
            norm_maps.append({'name': item, 'dir': item, 'hub': item == 'start'})
        elif isinstance(item, dict):
            mname = item.get('name') or ''
            mdir = item.get('dir') or mname
            norm_maps.append({
                'name': mname,
                'dir': mdir,
                'hub': bool(item.get('hub', mname == 'start')),
            })
        else:
            raise ValueError(f'{p}: invalid map entry {item!r}')
    names = [m['name'] for m in norm_maps]
    entry = raw.get('entry')
    if not entry:
        entry = 'start' if 'start' in names else (names[0] if names else '')
    return {
        'base_dir': p.parent,
        'manifest_path': p,
        'mod': raw.get('mod') or p.parent.name,
        'title': raw.get('title') or raw.get('mod') or p.parent.name,
        'entry': entry,
        'maps': norm_maps,
        'external_maps': list(raw.get('external_maps') or ()),
        'terminal_maps': list(raw.get('terminal_maps') or ()),
        'extra_files': list(raw.get('extra_files') or ()),
    }


def _resolve_artifact(base_dir, map_entry, source='auto', maps_dir=None):
    """Find the artifact (.bsp / .json / .map) for a map entry."""
    name = map_entry['name']
    search_dir = pathlib.Path(maps_dir) if maps_dir is not None else (pathlib.Path(base_dir) / map_entry['dir'])
    if source == 'bsp':
        order = ('bsp',)
    elif source == 'json':
        order = ('json',)
    elif source == 'map':
        order = ('map',)
    elif source == 'auto':
        order = ('bsp', 'json', 'map')
    else:
        raise ValueError(f"source must be 'auto', 'bsp', 'json', or 'map', got {source!r}")
    for ext in order:
        cand = search_dir / f'{name}.{ext}'
        if cand.is_file():
            return cand, ext
    return None, order[0]


# ---------------------------------------------------------------------------
# Episode chain, hub & carry-over validation
# ---------------------------------------------------------------------------
def check_episode(target, source='auto', allow_external=(), maps_dir=None):
    """Validate an episode's changelevel chain, hub entities, sigil/gate consistency, and carry-over."""
    manifest = load_manifest(target)
    base_dir = manifest['base_dir']
    problems = []
    warnings = []
    notes = []

    map_entries = manifest['maps']
    if not map_entries:
        problems.append('episode defines no maps')
        return {
            'mod': manifest['mod'],
            'title': manifest['title'],
            'entry': manifest['entry'],
            'maps': [],
            'edges': [],
            'reachable': [],
            'unreachable': [],
            'problems': problems,
            'warnings': warnings,
            'notes': notes,
        }

    declared_names = []
    seen_names = set()
    seen_lower = {}
    hub_names = set()
    for entry in map_entries:
        mname = entry['name']
        if not isinstance(mname, str) or not mname or not MAP_NAME_RE.match(mname):
            problems.append(f'invalid map name {mname!r} (expected ASCII letters, digits, underscores, hyphens)')
            continue
        if mname != mname.lower():
            warnings.append(f'map name {mname!r} contains uppercase letters (use lowercase for Linux/PAK compatibility)')
        if mname in seen_names:
            problems.append(f'duplicate map name {mname!r} in episode manifest')
            continue
        if mname.lower() in seen_lower:
            problems.append(f'case-colliding map names {seen_lower[mname.lower()]!r} and {mname!r}')
            continue
        seen_names.add(mname)
        seen_lower[mname.lower()] = mname
        declared_names.append(mname)
        if entry.get('hub'):
            hub_names.add(mname)

    entry_map = manifest['entry']
    if entry_map not in seen_names:
        problems.append(f'entry map {entry_map!r} is not in episode maps {declared_names}')

    external_allow = set(manifest['external_maps']) | set(allow_external or ())
    terminal_allow = set(manifest['terminal_maps'])

    map_infos = {}
    for entry in map_entries:
        mname = entry['name']
        if mname not in seen_names or mname in map_infos:
            continue
        art_path, art_kind = _resolve_artifact(base_dir, entry, source=source, maps_dir=maps_dir)
        if art_path is None:
            expect = (pathlib.Path(maps_dir) if maps_dir is not None else (base_dir / entry['dir'])) / f'{mname}.{art_kind}'
            problems.append(f'missing map artifact for {mname!r}: expected {expect}')
            continue
        try:
            info = extract_map_info(mname, art_path, source_kind=art_kind, include_budget_raw=True)
        except Exception as exc:
            problems.append(f'failed to parse {mname!r} ({art_path}): {exc}')
            continue
        info['hub'] = bool(entry.get('hub'))
        map_infos[mname] = info

        if info['mode'] is not None and info['mode'] != 'sp':
            warnings.append(f"map {mname!r} has MODE={info['mode']!r} in JSON (expected 'sp')")
        if not info['has_player_start']:
            problems.append(f'map {mname!r} has no info_player_start')

    # Validate trigger_changelevel targets & build directed graph
    adj = {m: [] for m in declared_names}
    edges = []
    incoming = collections.defaultdict(list)
    for mname in declared_names:
        info = map_infos.get(mname)
        if info is None:
            continue
        exits = info['changelevels']
        if not exits and mname not in terminal_allow and not info['has_oldone']:
            problems.append(
                f'dead-end map {mname!r}: no trigger_changelevel exit found '
                f'(add an exit or list {mname!r} in terminal_maps)'
            )
        for idx, cl in enumerate(exits):
            dest = cl['map']
            if not dest:
                problems.append(f'{mname}: trigger_changelevel #{idx} has empty map target')
                continue
            if dest.lower().endswith('.bsp') or '/' in dest or '\\' in dest:
                problems.append(
                    f'{mname}: trigger_changelevel #{idx} map={dest!r} must be a bare map stem (no path or .bsp suffix)'
                )
                continue
            if not MAP_NAME_RE.match(dest):
                problems.append(f'{mname}: trigger_changelevel #{idx} has invalid map name {dest!r}')
                continue
            if dest == mname:
                problems.append(f'{mname}: trigger_changelevel #{idx} loops back to itself ({dest!r})')
                continue
            if dest in seen_names:
                if dest not in adj[mname]:
                    adj[mname].append(dest)
                incoming[dest].append(mname)
                if (mname, dest, False) not in edges:
                    edges.append((mname, dest, False))
            elif dest in external_allow:
                if (mname, dest, True) not in edges:
                    edges.append((mname, dest, True))
            elif dest.lower() in seen_lower:
                problems.append(
                    f'{mname}: trigger_changelevel #{idx} map={dest!r} has case mismatch with episode map {seen_lower[dest.lower()]!r}'
                )
            else:
                problems.append(
                    f'broken trigger_changelevel: {mname} -> {dest!r} '
                    f'(not in episode maps; add {dest!r} or list it in external_maps)'
                )

    # Reachability from entry
    reachable = []
    if entry_map in seen_names:
        seen_r = {entry_map}
        dq = collections.deque([entry_map])
        while dq:
            u = dq.popleft()
            reachable.append(u)
            for v in adj.get(u, ()):
                if v not in seen_r:
                    seen_r.add(v)
                    dq.append(v)
    unreachable = [m for m in declared_names if m not in reachable]
    for m in unreachable:
        problems.append(f'unreachable map {m!r}: no trigger_changelevel chain reaches it from entry {entry_map!r}')

    # Detect non-hub cycles (returning to a hub map like 'start' is expected; cycles among non-hub maps are suspicious)
    state = {}  # 0=visiting, 1=done
    reported_cycles = set()

    def _dfs_cycle(u, path):
        state[u] = 0
        for v in adj.get(u, ()):
            if v in hub_names:
                continue
            if state.get(v) == 0:
                cyc = tuple(path[path.index(v):] + [v])
                if cyc not in reported_cycles:
                    reported_cycles.add(cyc)
                    warnings.append(f"non-hub level cycle detected: {' -> '.join(cyc)}")
            elif v not in state:
                _dfs_cycle(v, path + [v])
        state[u] = 1

    for m in declared_names:
        if m not in hub_names and m not in state:
            _dfs_cycle(m, [m])

    # Sigil & hub gate / skill trigger / info_player_start2 validation
    sigils_by_bit = collections.defaultdict(list)
    for mname, info in map_infos.items():
        for idx, sg in enumerate(info['sigils']):
            sf = sg['spawnflags']
            ep_bits = sf & 15
            if ep_bits not in VALID_SIGIL_BITS:
                problems.append(
                    f'{mname}: item_sigil #{idx} has invalid episode spawnflags {sf} '
                    f'(low 4 bits must be exactly one of 1=E1, 2=E2, 4=E3, 8=E4)'
                )
            else:
                sigils_by_bit[ep_bits].append(mname)
            omitted_skills = [
                lab for bit, lab in ((256, 'Easy'), (512, 'Normal'), (1024, 'Hard/Nightmare'))
                if sf & bit
            ]
            if omitted_skills:
                warnings.append(
                    f"{mname}: item_sigil #{idx} sets skill-exclusion spawnflags "
                    f"(omitted on {', '.join(omitted_skills)}); the rune will not spawn on that skill"
                )

    for bit, owners in sorted(sigils_by_bit.items()):
        if len(owners) > 1:
            warnings.append(
                f'duplicate {SIGIL_LABELS[bit]} sigil (spawnflag {bit}) placed in multiple maps: {", ".join(owners)}'
            )

    awarded_bits = set(sigils_by_bit.keys())
    gated_bits = set()

    for mname, info in map_infos.items():
        is_hub = (mname in hub_names or bool(info['setskills'])
                  or bool(info['episodegates']) or bool(info['bossgates']))
        if info['has_player_start2'] and not is_hub:
            warnings.append(
                f'{mname}: non-hub map contains info_player_start2 '
                f'(vanilla QuakeC SelectSpawnPoint spawns players there instead of info_player_start '
                f'on any map whenever serverflags != 0)'
            )
        # trigger_setskill validation
        if info['setskills']:
            seen_skills = set()
            for idx, ss in enumerate(info['setskills']):
                msg = ss['message']
                if msg not in VALID_SKILL_MSGS:
                    problems.append(
                        f"{mname}: trigger_setskill #{idx} has invalid message={msg!r} "
                        f"(expected '0'=Easy, '1'=Normal, '2'=Hard, or '3'=Nightmare)"
                    )
                else:
                    seen_skills.add(msg)
            missing_core = [f"{SKILL_NAMES[s]} ({s})" for s in CORE_SKILL_MSGS if s not in seen_skills]
            if missing_core:
                warnings.append(f"{mname}: trigger_setskill omits core difficulty option(s): {', '.join(missing_core)}")

        # func_episodegate validation
        for idx, eg in enumerate(info['episodegates']):
            bits = eg['spawnflags'] & 15
            if bits == 0:
                problems.append(
                    f'{mname}: func_episodegate #{idx} has no episode spawnflag bit (1=E1, 2=E2, 4=E3, 8=E4); '
                    f'it will stay open forever'
                )
            else:
                for b in VALID_SIGIL_BITS:
                    if bits & b:
                        gated_bits.add(b)
                        if b not in awarded_bits:
                            warnings.append(
                                f'{mname}: func_episodegate #{idx} checks {SIGIL_LABELS[b]} (bit {b}), '
                                f'but no map in the episode awards that item_sigil'
                            )

        # func_bossgate validation
        for idx, bg in enumerate(info['bossgates']):
            if bg['spawnflags'] & 15:
                warnings.append(
                    f'{mname}: func_bossgate #{idx} sets low spawnflags {bg["spawnflags"] & 15}; '
                    f'vanilla QuakeC ignores episode bits on func_bossgate and always requires all 4 sigils (15)'
                )
            if awarded_bits != set(VALID_SIGIL_BITS):
                have = ', '.join(SIGIL_LABELS[b] for b in sorted(awarded_bits)) or 'none'
                warnings.append(
                    f'{mname}: func_bossgate #{idx} requires all 4 sigils (E1-E4, serverflags & 15 == 15) '
                    f'in vanilla QuakeC, but episode awards only: {have}'
                )

        # info_player_start2 check on hub maps with returning links
        if is_hub and incoming.get(mname) and (awarded_bits or info['setskills'] or info['episodegates'] or info['bossgates']):
            if not info['has_player_start2']:
                warnings.append(
                    f'{mname}: hub receives return links from {", ".join(sorted(set(incoming[mname])))} '
                    f'but has no info_player_start2 (returning players with runes will fall back to info_player_start)'
                )

        # Fallback DM spawn check on hub maps when sibling maps include DM spawns
        if is_hub and info['dm_count'] == 0:
            dm_siblings = [
                other for other in declared_names
                if other != mname and other in map_infos and map_infos[other]['dm_count'] > 0
            ]
            if dm_siblings:
                warnings.append(
                    f'{mname}: hub has no info_player_deathmatch spawns while sibling map(s) '
                    f'({", ".join(dm_siblings)}) do (loading {mname} in deathmatch > 0 spawns players at (0, 0, 0))'
                )

    if gated_bits and awarded_bits:
        ungated = sorted(awarded_bits - gated_bits)
        if ungated:
            notes.append(
                'sigil(s) awarded without a hub func_episodegate: '
                + ', '.join(SIGIL_LABELS[b] for b in ungated)
            )

    # Per-skill monster HP vs. non-secret usable ammo nominal damage ratio audit
    effective_hubs = set(hub_names) | {
        mn for mn, mi in map_infos.items()
        if mi['setskills'] or mi['episodegates'] or mi['bossgates']
    }
    for mname in declared_names:
        info = map_infos.get(mname)
        if info is None:
            continue
        raw = info.pop('_budget_raw', None)
        if raw is not None:
            has_nonhub_incoming = any(src not in effective_hubs for src in incoming.get(mname, ()))
            is_standalone = (mname == entry_map) or (mname in effective_hubs) or not has_nonhub_incoming
            profile = 'standalone' if is_standalone else 'carryover'
            info['sp_budget'] = _check.compute_sp_budget(
                raw[0], raw[1], secret_boxes=raw[2], target_profile=profile,
            )
        budget = info.get('sp_budget')
        if budget and budget.get('notes'):
            for bnote in budget['notes']:
                notes.append(f'ammo budget note: {mname} {bnote}')

    # Cross-map carry-over vs. pistol-start fallback notes
    for mname in declared_names:
        info = map_infos.get(mname)
        if info is None or mname in hub_names:
            continue
        weapons = set(info['weapons'])
        mons = info['monsters']
        if mons.get('monster_zombie', 0) > 0 and not (weapons & EXPLOSIVE_WEAPONS):
            notes.append(
                f'pistol-start note: {mname} has {mons["monster_zombie"]} live monster_zombie(s) '
                f'but places no GL/RL locally (pistol-start players via `map {mname}` cannot gib zombies without carry-over or lava)'
            )
        if mons.get('monster_shambler', 0) > 0 and not (weapons & ANTI_SHAMBLER_WEAPONS):
            notes.append(
                f'pistol-start note: {mname} has {mons["monster_shambler"]} monster_shambler(s) (50% explosive resist) '
                f'but places no SSG/NG/SNG/LG locally'
            )
        heavy_count = sum(mons.get(h, 0) for h in HEAVY_MONSTERS)
        if mname != entry_map and heavy_count > 0 and not weapons:
            notes.append(
                f'pistol-start note: {mname} places no weapons locally despite {heavy_count} heavy monster(s) '
                f'(players entering via `map {mname}` only have Shotgun + 25 shells)'
            )

    return {
        'mod': manifest['mod'],
        'title': manifest['title'],
        'entry': entry_map,
        'maps': [map_infos[m] for m in declared_names if m in map_infos],
        'edges': edges,
        'reachable': reachable,
        'unreachable': unreachable,
        'problems': problems,
        'warnings': warnings,
        'notes': notes,
    }


def format_report(report):
    """Format a human-readable summary of check_episode()."""
    lines = [
        f"EPISODE: {report['title']} (mod={report['mod']}, entry={report['entry']}, "
        f"{len(report['maps'])} map(s))",
    ]
    if report['edges']:
        edge_str = ', '.join(
            f"{s} -> {d}{'[ext]' if ext else ''}" for s, d, ext in report['edges']
        )
        lines.append(f'  chain: {edge_str}')
    else:
        lines.append('  chain: (no trigger_changelevel edges)')
    for m in report['maps']:
        weps = ','.join(w.replace('weapon_', '') for w in m['weapons']) or 'none'
        sgs = ','.join(
            SIGIL_LABELS.get(sg['spawnflags'] & 15, f"?{sg['spawnflags']}")
            for sg in m['sigils']
        )
        extras = []
        if m['has_player_start2']:
            extras.append('start2')
        if m.get('dm_count'):
            extras.append(f"dm x{m['dm_count']}")
        if m['setskills']:
            extras.append(f"setskill x{len(m['setskills'])}")
        if m['episodegates']:
            extras.append(f"epgate x{len(m['episodegates'])}")
        if m['bossgates']:
            extras.append(f"bossgate x{len(m['bossgates'])}")
        if sgs:
            extras.append(f'sigil={sgs}')
        ex_str = f" [{', '.join(extras)}]" if extras else ''
        lines.append(
            f"  map {m['name']} ({m['source_kind']}): {m['monster_total']} monster(s), "
            f"weapons=[{weps}], exits={[c['map'] for c in m['changelevels']]}{ex_str}"
        )
        for bline in _check.format_sp_budget(m.get('sp_budget'), header_prefix='    budget', indent='      '):
            lines.append(bline)
    if report['problems']:
        lines.append(f"PROBLEMS ({len(report['problems'])}):")
        for p in report['problems']:
            lines.append(f'  - {p}')
    else:
        lines.append('EPISODE CHECK: OK (0 problems)')
    if report['warnings']:
        lines.append(f"WARNINGS ({len(report['warnings'])}):")
        for w in report['warnings']:
            lines.append(f'  - {w}')
    if report['notes']:
        lines.append(f"NOTES ({len(report['notes'])}):")
        for n in report['notes']:
            lines.append(f'  - {n}')
    return '\n'.join(lines)


# ---------------------------------------------------------------------------
# Quake 1 PACK (.pak) archive writer & reader
# ---------------------------------------------------------------------------
def _validate_pak_name(name):
    if not isinstance(name, str) or not name:
        raise ValueError(f'PAK entry name must be a non-empty string, got {name!r}')
    norm = name.replace('\\', '/')
    if norm.startswith('/') or norm.endswith('/'):
        raise ValueError(f'PAK entry name must be a relative file path, got {name!r}')
    parts = norm.split('/')
    if any(part in ('', '.', '..') for part in parts):
        raise ValueError(f'PAK entry name contains unsafe path segment: {name!r}')
    try:
        raw = norm.encode('ascii')
    except UnicodeEncodeError as exc:
        raise ValueError(f'PAK entry name must be ASCII: {name!r}') from exc
    if len(raw) > PAK_NAME_MAX:
        raise ValueError(f'PAK entry name exceeds {PAK_NAME_MAX} bytes ({len(raw)}): {name!r}')
    return norm, raw


def write_pak(pak_path, entries):
    """Write a Quake 1 PACK (.pak) archive from [(archive_path, path_or_bytes), ...]."""
    entries = list(entries)
    if len(entries) > PAK_MAX_FILES:
        raise ValueError(f'PAK entry count {len(entries)} exceeds Quake 1 limit ({PAK_MAX_FILES})')
    prepared = []
    seen_lower = set()
    for arc_name, src in entries:
        norm, raw_name = _validate_pak_name(arc_name)
        if norm.lower() in seen_lower:
            raise ValueError(f'duplicate PAK entry path (case-insensitive): {norm!r}')
        seen_lower.add(norm.lower())
        data = bytes(src) if isinstance(src, (bytes, bytearray, memoryview)) else pathlib.Path(src).read_bytes()
        prepared.append((norm, raw_name, data))

    offset = 12
    directory = []
    for norm, raw_name, data in prepared:
        size = len(data)
        if offset + size > 0xFFFFFFFF:
            raise ValueError('PAK archive exceeds 4 GiB uint32 offset limit')
        directory.append((raw_name, offset, size))
        offset += size
    dir_offset = offset
    dir_length = len(directory) * PAK_ENTRY_SIZE
    if dir_offset + dir_length > 0xFFFFFFFF:
        raise ValueError('PAK directory exceeds 4 GiB uint32 limit')

    out_path = pathlib.Path(pak_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'wb') as fh:
        fh.write(struct.pack('<4sII', PAK_MAGIC, dir_offset, dir_length))
        for _norm, _raw_name, data in prepared:
            fh.write(data)
        for raw_name, ent_ofs, ent_size in directory:
            fh.write(struct.pack('<56sII', raw_name, ent_ofs, ent_size))
    return [{'name': norm, 'offset': ent_ofs, 'size': ent_size}
            for (norm, _raw_name, _data), (_rn, ent_ofs, ent_size) in zip(prepared, directory)]


def read_pak(pak_path):
    """Read and validate the directory of a Quake 1 PACK (.pak) archive."""
    raw = pathlib.Path(pak_path).read_bytes()
    if len(raw) < 12:
        raise ValueError(f'{pak_path}: truncated PAK header ({len(raw)} bytes)')
    magic, dir_offset, dir_length = struct.unpack_from('<4sII', raw, 0)
    if magic != PAK_MAGIC:
        raise ValueError(f'{pak_path}: invalid PAK magic {magic!r} (expected {PAK_MAGIC!r})')
    if dir_length % PAK_ENTRY_SIZE != 0 or dir_offset + dir_length > len(raw):
        raise ValueError(f'{pak_path}: corrupt PAK directory ({dir_offset} + {dir_length} > {len(raw)})')
    out = []
    for pos in range(dir_offset, dir_offset + dir_length, PAK_ENTRY_SIZE):
        raw_name, ofs, size = struct.unpack_from('<56sII', raw, pos)
        name = raw_name.split(b'\x00', 1)[0].decode('ascii', errors='replace')
        if ofs + size > len(raw):
            raise ValueError(f'{pak_path}: entry {name!r} ({ofs}..{ofs + size}) exceeds file size {len(raw)}')
        out.append({'name': name, 'offset': ofs, 'size': size})
    return out


def read_pak_member(pak_path, member_name):
    """Extract raw bytes of a named entry from a Quake 1 .pak archive."""
    raw = pathlib.Path(pak_path).read_bytes()
    for ent in read_pak(pak_path):
        if ent['name'] == member_name:
            return raw[ent['offset']:ent['offset'] + ent['size']]
    raise KeyError(f'{member_name!r} not found in {pak_path}')


# ---------------------------------------------------------------------------
# Engine-ready mod staging (-game <mod>/maps/ or <mod>/pak0.pak)
# ---------------------------------------------------------------------------
def _safe_rel_dest(dest):
    norm, _ = _validate_pak_name(dest)
    return norm


def package_episode(manifest_path, out_dir, fmt='dir', run_check=True, allow_external=(), maps_dir=None):
    """Package compiled episode .bsp/.lit files into `-game <mod>/maps/` or `<mod>/pak0.pak`."""
    if fmt not in ('dir', 'pak'):
        raise ValueError(f"package format must be 'dir' or 'pak', got {fmt!r}")
    manifest = load_manifest(manifest_path)
    mod = manifest['mod']
    if not isinstance(mod, str) or not MOD_NAME_RE.match(mod):
        raise ValueError(f"mod name must be lowercase ASCII [a-z0-9_-]+, got {mod!r}")
    if mod == 'id1':
        raise ValueError("mod name cannot be 'id1' (use a distinct -game <mod> folder name)")

    if run_check:
        report = check_episode(manifest_path, source='bsp', allow_external=allow_external, maps_dir=maps_dir)
        if report['problems']:
            raise ValueError('episode check failed:\n' + '\n'.join(f'  - {p}' for p in report['problems']))
    else:
        report = None

    base_dir = manifest['base_dir']
    assets = []  # (arc_path, src_path)
    for entry in manifest['maps']:
        mname = entry['name']
        mdir = pathlib.Path(maps_dir) if maps_dir is not None else (base_dir / entry['dir'])
        bsp_path = mdir / f'{mname}.bsp'
        if not bsp_path.is_file():
            raise FileNotFoundError(f'missing compiled BSP for {mname!r}: {bsp_path}')
        assets.append((f'maps/{mname}.bsp', bsp_path))
        lit_path = mdir / f'{mname}.lit'
        if lit_path.is_file():
            assets.append((f'maps/{mname}.lit', lit_path))

    for extra in manifest['extra_files']:
        if isinstance(extra, str):
            src_rel, dst_rel = extra, extra
        elif isinstance(extra, dict):
            src_rel, dst_rel = extra['src'], extra.get('dest') or extra['src']
        else:
            raise ValueError(f'invalid extra_files entry {extra!r}')
        src_p = (base_dir / src_rel).resolve()
        if not src_p.is_file():
            raise FileNotFoundError(f'missing extra file: {src_p}')
        assets.append((_safe_rel_dest(dst_rel), src_p))

    mod_dir = pathlib.Path(out_dir) / mod
    mod_dir.mkdir(parents=True, exist_ok=True)
    pak_path = None
    cleaned = []
    if fmt == 'dir':
        # Quake 1 COM_AddGameDirectory puts pakN.pak ahead of loose <mod>/ files in the
        # search path, so remove any stale pak0.pak that would shadow fresh loose maps.
        stale_pak = mod_dir / 'pak0.pak'
        if stale_pak.is_file():
            stale_pak.unlink()
            cleaned.append('pak0.pak')
        for arc_name, src_p in assets:
            dst_p = mod_dir / arc_name
            dst_p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_p, dst_p)
    else:
        # Remove loose maps/*.bsp|.lit (and empty maps/) so formats are never mixed in <mod>/.
        loose_maps = mod_dir / 'maps'
        if loose_maps.is_dir():
            for f in sorted(loose_maps.iterdir()):
                if f.is_file() and f.suffix.lower() in ('.bsp', '.lit'):
                    f.unlink()
                    cleaned.append(f'maps/{f.name}')
            try:
                if not any(loose_maps.iterdir()):
                    loose_maps.rmdir()
            except OSError:
                pass
        pak_path = mod_dir / 'pak0.pak'
        write_pak(pak_path, assets)

    has_start = any(m['name'] == 'start' for m in manifest['maps'])
    entry = manifest['entry']
    launch_cmd = f'ironwail -game {mod}' if has_start else f'ironwail -game {mod} +map {entry}'
    return {
        'mod': mod,
        'format': fmt,
        'mod_dir': str(mod_dir),
        'pak_path': str(pak_path) if pak_path else None,
        'files': [arc for arc, _ in assets],
        'cleaned': cleaned,
        'launch_cmd': launch_cmd,
        'report': report,
    }


# ---------------------------------------------------------------------------
# Multi-map project scaffolding (`episode.py init`)
# ---------------------------------------------------------------------------
def _stub_hub_layout(first_map):
    return f"""# Start hub map (start.bsp): skill-selection hall -> hub room -> Episode 1 portal.
# Returning players with any rune (serverflags != 0) spawn at player_start2() in the hub room.
# A single-episode hub leaves its sole portal open so returning players are never trapped
# (vanilla QuakeC func_bossgate requires all 4 runes, so there is no 1-rune finale gate).
# When expanding to 2-4 episodes, add portals plus episode_gate(..., episode=N) and sigil(N, ...)
# at each episode's final map, keeping at least one exit open once every gated rune is held
# (either an ungated replay/finale portal, or boss_gate(...) when all 4 episodes award sigils).

# Skill-selection entry hall (west) -> main hub room (east)
carve((-512, -320, -128, 320), 0, 192, 'entry', sym=False, primary=True)
carve((-128, -320, 384, 320), 0, 224, 'hub', sym=False, primary=True)

# Three parallel 96u-wide skill corridors (Easy / Normal / Hard) connecting entry to hub
fill((-192, -320, -128, -240), 0, 192, None, sym=False)
fill((-192, -144, -128, -48), 0, 192, None, sym=False)
fill((-192, 48, -128, 144), 0, 192, None, sym=False)
fill((-192, 240, -128, 320), 0, 192, None, sym=False)

trigger_setskill((-192, -240, -128, -144), 0, 128, 'easy')
trigger_setskill((-192, -48, -128, 48), 0, 128, 'normal')
trigger_setskill((-192, 144, -128, 240), 0, 128, 'hard')

# Initial spawn (faces east toward skill corridors) and hub return spawn
player_start(-384, 0, 0, 0)
# Unused until a map awards a sigil() (Quake only selects info_player_start2 when serverflags != 0)
player_start2(0, 0, 0, 0)
coop_spawn(-384, -80, 0, 0)
coop_spawn(-384, 80, 0, 0)
coop_spawn(-320, 0, 0, 0)
# Fallback DM spawns so loading start.bsp under deathmatch > 0 never spawns stuck at (0, 0, 0)
spawn(128, -128, 0, 0, 'dm1', sym=False)
spawn(128, 128, 0, 0, 'dm2', sym=False)

# Episode 1 portal alcove (east)
carve((384, -96, 512, 96), 0, 160, 'portal', sym=False)
# Multi-episode hubs can seal completed portals once an ungated exit (or 4-rune boss_gate) exists:
# episode_gate((384, -96, 400, 96), 0, 128, episode=1, tex='bk_trim')
trigger_changelevel((432, -64, 496, 64), 0, 128, {first_map!r})

# Lighting
lamp(-320, 0, 192, 320, sym=False)
lamp(128, 0, 224, 360, sym=False)
lamp(448, 0, 160, 260, sym=False)
"""


def _stub_level_layout(map_name, next_map, hub_finale=False):
    sigil_note = (
        "# When expanding to 2-4 episodes with hub episode_gate()s, award this episode's rune here:\n"
        "# sigil(1, 128, 0, 0)\n"
    ) if hub_finale else ''
    return f"""# Single-player episode map: {map_name} -> {next_map}
carve((-384, -256, 384, 256), 0, 224, 'hall', sym=False, primary=True)

player_start(-256, 0, 0, 0)
coop_spawn(-256, -64, 0, 0)
coop_spawn(-256, 64, 0, 0)
coop_spawn(-192, 0, 0, 0)

{sigil_note}trigger_changelevel((256, -64, 336, 64), 0, 128, {next_map!r})

lamp(-192, 0, 224, 340, sym=False)
lamp(192, 0, 224, 340, sym=False)
"""


def _stub_items():
    return """# Pickups for this episode map (keep pistol-start fallback weapons/ammo in mind for map 2+).
"""


def _build_episode_script(shared_wad=False):
    wad_block = """
if [ ! -f episode.wad ]; then
    python3 "${MAP_DIRS[0]}/texgen_blockout.py" bktex_ep
    python3 "$QMAP/makewad.py" episode.wad $(cat wad_args.txt)
fi
""" if shared_wad else ''
    per_map_wad = '' if shared_wad else """    if [ ! -f "$M/$M.wad" ]; then
        (cd "$M" && python3 texgen_blockout.py bktex && python3 "$QMAP/makewad.py" "$M.wad" $(cat wad_args.txt))
    fi
"""
    return f"""#!/bin/bash
# Build every map in this episode, validate the chain/hub, and stage -game <mod>/maps/ (or pak0.pak).
# Usage: ERICW=/path/to/ericw-tools/build bash build_episode.sh
# Env:   PKG_FORMAT=dir|pak (default dir)   OUT_DIR=dist   BSP2=0|1   VPROFILE=0|1   TEXCHECK=0|1
set -e
cd "$(dirname "$0")"
: "${{ERICW:?set ERICW to your ericw-tools build dir (with qbsp/ vis/ light/)}}"
QMAP="${{QMAP_CORE:-$(python3 -c 'import json, pathlib; p = pathlib.Path("episode.json"); d = json.loads(p.read_text()); print(d.get("toolkit_qmap") or "")')}}"
if [ -n "$QMAP" ] && [ ! -f "$QMAP/episode.py" ] && command -v wslpath >/dev/null 2>&1; then
    QMAP="$(wslpath -u "$QMAP" 2>/dev/null || echo "$QMAP")"
fi
if [ -z "$QMAP" ] || [ ! -f "$QMAP/episode.py" ]; then
    echo "error: set QMAP_CORE to the qmap-ai-toolkit/qmap directory" >&2
    exit 1
fi
export QMAP_CORE="$QMAP"

mapfile -t MAP_DIRS < <(python3 -c 'import json; d = json.load(open("episode.json")); print("\\n".join(m["dir"] if isinstance(m, dict) else m for m in d["maps"]))')
{wad_block}
for M in "${{MAP_DIRS[@]}}"; do
    echo "=== Building $M ==="
{per_map_wad}    bash "$M/build.sh"
done

echo "=== Validating episode chain & hub ==="
python3 "$QMAP/episode.py" check episode.json --source bsp

echo "=== Packaging (${{PKG_FORMAT:-dir}}) ==="
python3 "$QMAP/episode.py" package episode.json --out "${{OUT_DIR:-dist}}" --format "${{PKG_FORMAT:-dir}}"
"""


def _patch_core_settings(src, *, name, title, worldtype, wad=None):
    out = re.sub(r"^NAME = '[^']*'", f"NAME = {name!r}", src, count=1, flags=re.M)
    out = re.sub(r"^TITLE = '[^']*'", f"TITLE = {title!r}", out, count=1, flags=re.M)
    out = re.sub(r"^MODE = '[^']*'", "MODE = 'sp'", out, count=1, flags=re.M)
    out = re.sub(r"^WORLDTYPE = \d+", f"WORLDTYPE = {worldtype}", out, count=1, flags=re.M)
    out = re.sub(r"^SYM = '[^']*'", "SYM = 'none'", out, count=1, flags=re.M)
    out = re.sub(r"^FLOOR_MINLIGHT = \d+", "FLOOR_MINLIGHT = 16", out, count=1, flags=re.M)
    if wad is not None:
        out = re.sub(r"^WAD = .*$", f"WAD = {wad!r}", out, count=1, flags=re.M)
    return out


def init_episode(dest_dir, mod, map_names, hub=False, title=None, worldtype=0, shared_wad=False,
                 template_dir=None):
    """Scaffold a multi-map SP episode project from template/ with episode.json and build_episode.sh."""
    if not isinstance(mod, str) or not MOD_NAME_RE.match(mod) or mod == 'id1':
        raise ValueError(f"mod must be lowercase ASCII [a-z0-9_-]+ and not 'id1', got {mod!r}")
    if worldtype not in (0, 1, 2):
        raise ValueError(f'worldtype must be 0, 1, or 2, got {worldtype!r}')
    if not map_names:
        raise ValueError('map_names must be non-empty')
    for m in map_names:
        if not isinstance(m, str) or not MAP_NAME_RE.match(m):
            raise ValueError(f'invalid map name {m!r}')
        if hub and m == 'start':
            raise ValueError("omit 'start' from --maps when --hub is set (start is added automatically)")
    if len(set(m.lower() for m in map_names)) != len(map_names):
        raise ValueError(f'duplicate map names in {map_names!r}')

    qmap_dir = pathlib.Path(__file__).resolve().parent
    tpl_dir = pathlib.Path(template_dir) if template_dir is not None else (qmap_dir.parent / 'template')
    if not (tpl_dir / '_core.py').is_file():
        raise FileNotFoundError(f'template directory not found: {tpl_dir}')

    dest = pathlib.Path(dest_dir)
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f'destination directory {dest} already exists and is not empty')
    dest.mkdir(parents=True, exist_ok=True)

    ep_title = title or mod.replace('_', ' ').title()
    ordered = (['start'] + list(map_names)) if hub else list(map_names)
    manifest_maps = []
    external_maps = [] if hub else ['start']
    wad_override = '../episode.wad' if shared_wad else None

    for idx, mname in enumerate(ordered):
        mdir = dest / mname
        shutil.copytree(tpl_dir, mdir)
        is_hub_map = (hub and mname == 'start')
        m_title = f'{ep_title}: Start Hub' if is_hub_map else f'{ep_title} - {mname}'
        core_path = mdir / '_core.py'
        core_src = _patch_core_settings(
            core_path.read_text(encoding='utf-8'),
            name=mname, title=m_title, worldtype=worldtype, wad=wad_override,
        )
        core_path.write_text(core_src, encoding='utf-8')

        if is_hub_map:
            layout_src = _stub_hub_layout(map_names[0])
        else:
            is_last = (idx == len(ordered) - 1)
            next_map = 'start' if is_last else ordered[idx + 1]
            layout_src = _stub_level_layout(mname, next_map, hub_finale=(hub and is_last))
        (mdir / '_layout.py').write_text(layout_src, encoding='utf-8')
        (mdir / '_items.py').write_text(_stub_items(), encoding='utf-8')
        manifest_maps.append({'name': mname, 'dir': mname, 'hub': is_hub_map})

    manifest = {
        'mod': mod,
        'title': ep_title,
        'entry': ordered[0],
        'worldtype': worldtype,
        'maps': manifest_maps,
        'external_maps': external_maps,
        'terminal_maps': [],
        'extra_files': [],
        'toolkit_qmap': str(qmap_dir),
    }
    manifest_path = dest / 'episode.json'
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')

    script_path = dest / 'build_episode.sh'
    script_path.write_text(_build_episode_script(shared_wad=shared_wad), encoding='utf-8', newline='\n')
    try:
        script_path.chmod(script_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    except OSError:
        pass
    return manifest_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _cmd_init(args):
    mp = init_episode(
        args.dir, mod=args.mod, map_names=args.maps, hub=args.hub,
        title=args.title, worldtype=args.worldtype, shared_wad=args.shared_wad,
    )
    print(f'initialized episode in {mp.parent} ({mp})')
    return 0


def _cmd_check(args):
    allow_ext = [s.strip() for s in (args.allow_external or '').split(',') if s.strip()]
    report = check_episode(args.target, source=args.source, allow_external=allow_ext, maps_dir=args.maps_dir)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_report(report))
    if report['problems']:
        return 1
    if args.strict and report['warnings']:
        return 1
    return 0


def _cmd_package(args):
    allow_ext = [s.strip() for s in (args.allow_external or '').split(',') if s.strip()]
    res = package_episode(
        args.manifest, args.out, fmt=args.format,
        run_check=not args.no_check, allow_external=allow_ext, maps_dir=args.maps_dir,
    )
    print(f"packaged {len(res['files'])} file(s) -> {res['pak_path'] or res['mod_dir']}")
    if res['cleaned']:
        print(f"cleaned stale counterpart file(s): {', '.join(res['cleaned'])}")
    print(f"launch: {res['launch_cmd']}")
    return 0


def _cmd_inspect_pak(args):
    entries = read_pak(args.pak)
    total = sum(e['size'] for e in entries)
    print(f'{args.pak}: {len(entries)} file(s), {total} bytes')
    for e in entries:
        print(f"  {e['name']}  ({e['size']} bytes @ {e['offset']})")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Quake 1 multi-map SP episode tools (qmap-ai-toolkit)',
        allow_abbrev=False,
    )
    sub = ap.add_subparsers(dest='cmd', required=True)

    p_init = sub.add_parser('init', help='Scaffold a multi-map episode directory from template/', allow_abbrev=False)
    p_init.add_argument('dir', help='Target directory to create')
    p_init.add_argument('--mod', required=True, help='Lowercase -game <mod> folder name (not id1)')
    p_init.add_argument('--maps', nargs='+', required=True, help='Ordered stable map stems (e.g. ep1m1 ep1m2)')
    p_init.add_argument('--hub', action='store_true',
                        help='Prepend a start.bsp hub with skill corridors, player_start2 & fallback DM spawns')
    p_init.add_argument('--title', default=None, help='Episode display title')
    p_init.add_argument('--worldtype', type=int, default=0, choices=(0, 1, 2), help='0=medieval, 1=runic, 2=base')
    p_init.add_argument('--shared-wad', action='store_true', help='Configure all maps to share ../episode.wad')
    p_init.set_defaults(func=_cmd_init)

    p_chk = sub.add_parser('check', help='Validate episode changelevel chain, hub entities & pistol-start notes', allow_abbrev=False)
    p_chk.add_argument('target', help='Path to episode.json or a directory of built maps')
    p_chk.add_argument('--source', choices=('auto', 'bsp', 'json', 'map'), default='auto',
                       help='Map artifact type to inspect (default: auto = bsp > json > map)')
    p_chk.add_argument('--maps-dir', default=None, help='Override directory where map artifacts live')
    p_chk.add_argument('--allow-external', default='', help='Comma-separated external map targets allowed (e.g. start,end)')
    p_chk.add_argument('--strict', action='store_true', help='Exit 1 on warnings as well as problems')
    p_chk.add_argument('--json', action='store_true', help='Emit machine-readable JSON report')
    p_chk.set_defaults(func=_cmd_check)

    p_pkg = sub.add_parser('package', help='Stage -game <mod>/maps/ or <mod>/pak0.pak from compiled BSPs', allow_abbrev=False)
    p_pkg.add_argument('manifest', help='Path to episode.json')
    p_pkg.add_argument('--out', default='dist', help='Output parent directory (default: dist)')
    p_pkg.add_argument('--format', choices=('dir', 'pak'), default='dir',
                       help='dir: <out>/<mod>/maps/*.bsp+.lit; pak: <out>/<mod>/pak0.pak')
    p_pkg.add_argument('--maps-dir', default=None, help='Override directory containing compiled .bsp/.lit files')
    p_pkg.add_argument('--allow-external', default='', help='Comma-separated external map targets allowed')
    p_pkg.add_argument('--no-check', action='store_true', help='Skip episode BSP chain validation before packaging')
    p_pkg.set_defaults(func=_cmd_package)

    p_pak = sub.add_parser('inspect-pak', help='List entries inside a Quake 1 .pak archive', allow_abbrev=False)
    p_pak.add_argument('pak', help='Path to .pak file')
    p_pak.set_defaults(func=_cmd_inspect_pak)

    args = ap.parse_args(argv)
    try:
        return args.func(args)
    except Exception as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
