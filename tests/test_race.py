"""Self-contained tests for race map support (CDEFG-52):
- template/ race primitives (race_route, reset_zone, KTX .route & BSP entity emission)
- qmap/check.py --mode race (directed routes, momentum gaps, relaxed traps, reset teles, POIs, QW +/-4096 bounds)
- BSP2 & BSP2rmq parsing in qmap/vprofile.py, qmap/render.py, and qmap/texcheck.py
- qmap/vprofile.py --check --mode race (numba-gated synthetic BSP29 & BSP2 courses)

Run from the repository root:
    python3 -m unittest discover -s tests -v
"""
import contextlib
import importlib.util
import io
import json
import pathlib
import re
import struct
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
QMAP_DIR = REPO_ROOT / 'qmap'
TEMPLATE_DIR = REPO_ROOT / 'template'
TESTS_DIR = pathlib.Path(__file__).resolve().parent
for _d in (str(QMAP_DIR), str(TESTS_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import check  # noqa: E402
import render  # noqa: E402
import texcheck  # noqa: E402

HAS_NUMBA = importlib.util.find_spec('numba') is not None
if HAS_NUMBA:
    import vprofile  # noqa: E402


# ------------------------------------------------------------------ synthetic BSP29 / BSP2 / BSP2rmq builder
def _write_synthetic_bsp(path, *, bsp_format='bsp29',
                         room=(0.0, 0.0, 0.0, 1280.0, 384.0, 384.0),
                         world_boxes=(), lava_boxes=(), spawns=(), teleports=(), extra_ents=()):
    """Write a self-contained BSP29, BSP2 ('BSP2'), or BSP2rmq ('2PSB') with exact hull-0/hull-1 trees."""
    assert bsp_format in ('bsp29', 'bsp2', 'bsp2rmq')
    rx0, ry0, rz0, rx1, ry1, rz1 = room
    planes = []

    def add_plane(nx, ny, nz, d):
        idx = len(planes)
        ptype = 0 if abs(nx) == 1 else (1 if abs(ny) == 1 else (2 if abs(nz) == 1 else 3))
        planes.append((float(nx), float(ny), float(nz), float(d), ptype))
        return idx

    nodes = []
    clipnodes = []

    def _box_bsp(boxes, is_hull0, expand_xy=0.0, expand_z_lo=0.0, expand_z_hi=0.0, outer_empty=True,
                 extra_leaf_boxes=()):
        adj_boxes = [
            (b[0] - expand_xy, b[1] - expand_xy, b[2] - expand_z_lo,
             b[3] + expand_xy, b[4] + expand_xy, b[5] + expand_z_hi)
            for b in boxes
        ]
        empty_leaf = -1
        solid_leaf = -2

        def add_node(p_idx, front, back):
            arr = nodes if is_hull0 else clipnodes
            idx = len(arr)
            arr.append((p_idx, front, back))
            return idx

        def box_chain(box, inside_leaf, fallback_leaf):
            x0, y0, z0, x1, y1, z1 = box
            cur = inside_leaf
            for (nx, ny, nz, d), inside_is_back in (
                ((1, 0, 0, x1), True),
                ((1, 0, 0, x0), False),
                ((0, 1, 0, y1), True),
                ((0, 1, 0, y0), False),
                ((0, 0, 1, z1), True),
                ((0, 0, 1, z0), False),
            ):
                p = add_plane(nx, ny, nz, d)
                cur = add_node(p, fallback_leaf, cur) if inside_is_back else add_node(p, cur, fallback_leaf)
            return cur

        cur = empty_leaf
        for lbox, leaf_id in reversed(extra_leaf_boxes):
            cur = box_chain(lbox, leaf_id, cur)
        for box in reversed(adj_boxes):
            cur = box_chain(box, solid_leaf, cur)
        if outer_empty:
            return cur

        ox0, oy0, oz0 = rx0 + expand_xy, ry0 + expand_xy, rz0 + expand_z_hi
        ox1, oy1, oz1 = rx1 - expand_xy, ry1 - expand_xy, rz1 - expand_z_lo
        for (nx, ny, nz, d), inside_is_back in (
            ((1, 0, 0, ox1), True),
            ((1, 0, 0, ox0), False),
            ((0, 1, 0, oy1), True),
            ((0, 1, 0, oy0), False),
            ((0, 0, 1, oz1), True),
            ((0, 0, 1, oz0), False),
        ):
            p = add_plane(nx, ny, nz, d)
            cur = add_node(p, solid_leaf, cur) if inside_is_back else add_node(p, cur, solid_leaf)
        return cur

    hull0_lava = [(lb, -3) for lb in lava_boxes]
    w_h0 = _box_bsp(world_boxes, is_hull0=True, outer_empty=False, extra_leaf_boxes=hull0_lava)
    w_h1 = _box_bsp(world_boxes, is_hull0=False, expand_xy=16.0, expand_z_lo=32.0, expand_z_hi=24.0, outer_empty=False)

    verts = []
    edges = [(0, 0)]
    surfedges = []
    faces = []
    texinfos = [((1, 0, 0, 0), (0, 1, 0, 0), 0, 0)]

    def add_quad(normal_d, pts):
        p_idx = add_plane(*normal_d)
        base_v = len(verts)
        verts.extend(pts)
        fe = len(surfedges)
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
            ei = len(edges)
            edges.append((base_v + a, base_v + b))
            surfedges.append(ei)
        faces.append((p_idx, 0, fe, 4, 0, (0, 255, 255, 255), -1))

    # Minimal room floor face so render.BSP / texcheck.bsp_data have valid faces
    add_quad((0, 0, 1, rz0), [(rx0, ry0, rz0), (rx1, ry0, rz0), (rx1, ry1, rz0), (rx0, ry1, rz0)])

    models = [
        ((rx0, ry0, rz0), (rx1, ry1, rz1), (0.0, 0.0, 0.0), (w_h0, w_h1, w_h1, 0), 2, 0, len(faces)),
    ]
    ents = ['{\n"classname" "worldspawn"\n}\n']
    for sx, sy, sz in spawns:
        ents.append(f'{{\n"classname" "info_player_deathmatch"\n"origin" "{sx:g} {sy:g} {sz:g}"\n}}\n')
    for tidx, tele in enumerate(teleports):
        box = tele['box']
        mi = len(models)
        th0 = _box_bsp([box], is_hull0=True, outer_empty=True)
        th1 = _box_bsp([box], is_hull0=False, expand_xy=16.0, expand_z_lo=32.0, expand_z_hi=24.0, outer_empty=True)
        models.append(((box[0], box[1], box[2]), (box[3], box[4], box[5]),
                       (0.0, 0.0, 0.0), (th0, th1, th1, 0), 2, 0, 0))
        tname = tele.get('target', f'tele{tidx}')
        rflags_s = f'"race_flags" "{tele["race_flags"]}"\n' if tele.get('race_flags') else ''
        ents.append(f'{{\n"classname" "trigger_teleport"\n"model" "*{mi}"\n"target" "{tname}"\n{rflags_s}}}\n')
        if tele.get('dest') is not None:
            dx, dy, dz = tele['dest']
            ang = tele.get('angle', 0)
            ents.append(
                f'{{\n"classname" "info_teleport_destination"\n"targetname" "{tname}"\n'
                f'"origin" "{dx:g} {dy:g} {dz:g}"\n"angle" "{ang:g}"\n}}\n'
            )
    for ent_dict in extra_ents:
        body = ''.join(f'"{k}" "{v}"\n' for k, v in ent_dict.items())
        ents.append('{\n' + body + '}\n')

    lumps = [b''] * 15
    lumps[0] = (''.join(ents) + '\0').encode('latin1')
    lumps[1] = b''.join(struct.pack('<4fi', *p) for p in planes)

    # 16x16 dummy texture in miptex lump
    tex_w, tex_h = 16, 16
    o0 = 40
    o1 = o0 + tex_w * tex_h
    o2 = o1 + (tex_w // 2) * (tex_h // 2)
    o3 = o2 + (tex_w // 4) * (tex_h // 4)
    mip_blob = (
        struct.pack('<16sII4I', b'stone\0', tex_w, tex_h, o0, o1, o2, o3)
        + bytes([128]) * (tex_w * tex_h + (tex_w // 2) * (tex_h // 2) + (tex_w // 4) * (tex_h // 4) + (tex_w // 8) * (tex_h // 8))
    )
    lumps[2] = struct.pack('<ii', 1, 8) + mip_blob
    lumps[3] = b''.join(struct.pack('<3f', *v) for v in verts)
    lumps[6] = b''.join(struct.pack('<8fii', *u, *v, mi, fl) for u, v, mi, fl in texinfos)
    lumps[13] = b''.join(struct.pack('<i', se) for se in surfedges)
    lumps[14] = b''.join(struct.pack('<9f7i', *mn, *mx, *orig, *h, vl, ff, nf) for mn, mx, orig, h, vl, ff, nf in models)

    if bsp_format == 'bsp29':
        magic_bytes = struct.pack('<i', 29)
        lumps[5] = b''.join(
            struct.pack('<i2h6h2H', p, f, b, int(rx0), int(ry0), int(rz0), int(rx1), int(ry1), int(rz1), 0, 0)
            for p, f, b in nodes
        )
        lumps[7] = b''.join(struct.pack('<HHihh4Bi', p, s, fe, ne, ti, *st, lo) for p, s, fe, ne, ti, st, lo in faces)
        lumps[9] = b''.join(struct.pack('<i2h', p, f, b) for p, f, b in clipnodes)
        lumps[10] = (
            struct.pack('<ii6h2H4B', -1, -1, int(rx0), int(ry0), int(rz0), int(rx1), int(ry1), int(rz1), 0, 0, 0, 0, 0, 0)
            + struct.pack('<ii6h2H4B', -2, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
            + struct.pack('<ii6h2H4B', -5, -1, int(rx0), int(ry0), int(rz0), int(rx1), int(ry1), int(rz1), 0, 0, 0, 0, 0, 0)
        )
        lumps[12] = b''.join(struct.pack('<2H', a, b) for a, b in edges)
    else:
        magic_bytes = b'BSP2' if bsp_format == 'bsp2' else b'2PSB'
        if bsp_format == 'bsp2':
            lumps[5] = b''.join(
                struct.pack('<i2i6f2I', p, f, b, float(rx0), float(ry0), float(rz0), float(rx1), float(ry1), float(rz1), 0, 0)
                for p, f, b in nodes
            )
            lumps[10] = (
                struct.pack('<ii6f2I4B', -1, -1, float(rx0), float(ry0), float(rz0), float(rx1), float(ry1), float(rz1), 0, 0, 0, 0, 0, 0)
                + struct.pack('<ii6f2I4B', -2, -1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0)
                + struct.pack('<ii6f2I4B', -5, -1, float(rx0), float(ry0), float(rz0), float(rx1), float(ry1), float(rz1), 0, 0, 0, 0, 0, 0)
            )
        else:
            lumps[5] = b''.join(
                struct.pack('<i2i6h2I', p, f, b, int(rx0), int(ry0), int(rz0), int(rx1), int(ry1), int(rz1), 0, 0)
                for p, f, b in nodes
            )
            lumps[10] = (
                struct.pack('<ii6h2I4B', -1, -1, int(rx0), int(ry0), int(rz0), int(rx1), int(ry1), int(rz1), 0, 0, 0, 0, 0, 0)
                + struct.pack('<ii6h2I4B', -2, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
                + struct.pack('<ii6h2I4B', -5, -1, int(rx0), int(ry0), int(rz0), int(rx1), int(ry1), int(rz1), 0, 0, 0, 0, 0, 0)
            )
        lumps[7] = b''.join(struct.pack('<5i4Bi', p, s, fe, ne, ti, *st, lo) for p, s, fe, ne, ti, st, lo in faces)
        lumps[9] = b''.join(struct.pack('<i2i', p, f, b) for p, f, b in clipnodes)
        lumps[12] = b''.join(struct.pack('<2I', a, b) for a, b in edges)

    hdr_size = 4 + 15 * 8
    cur_ofs = hdr_size
    dir_entries = []
    padded = []
    for lp in lumps:
        pad = (4 - (len(lp) % 4)) % 4
        dir_entries.append((cur_ofs, len(lp)))
        padded.append(lp + b'\0' * pad)
        cur_ofs += len(lp) + pad

    blob = magic_bytes + b''.join(struct.pack('<ii', o, l) for o, l in dir_entries) + b''.join(padded)
    pathlib.Path(path).write_bytes(blob)
    return path


def _run_template_generator(layout_src, core_overrides='', items_src=''):
    """Execute concatenated template generator in an isolated temp dir and return (map_text, json_data, route_text)."""
    core = (TEMPLATE_DIR / '_core.py').read_text(encoding='utf-8')
    itemh = (TEMPLATE_DIR / '_itemh.py').read_text(encoding='utf-8')
    out = (TEMPLATE_DIR / '_out.py').read_text(encoding='utf-8')
    with tempfile.TemporaryDirectory() as td:
        gen_path = pathlib.Path(td) / 'gen_map.py'
        script = '\n'.join([core, core_overrides, layout_src, itemh, items_src, out])
        gen_path.write_text(script, encoding='utf-8')
        proc = subprocess.run(
            [sys.executable, str(gen_path), td],
            capture_output=True, text=True, check=True,
        )
        # Discover NAME from generated json
        jfiles = list(pathlib.Path(td).glob('*.json'))
        assert len(jfiles) == 1, f'expected 1 json, got {jfiles}; stdout={proc.stdout}'
        stem = jfiles[0].stem
        map_text = (pathlib.Path(td) / f'{stem}.map').read_text(encoding='utf-8')
        json_data = json.loads(jfiles[0].read_text(encoding='utf-8'))
        route_path = pathlib.Path(td) / f'{stem}.route'
        route_text = route_path.read_text(encoding='utf-8') if route_path.is_file() else None
        return map_text, json_data, route_text


def _build_race_grid(*, with_reset=True, with_wall_block=False, with_side_pocket=False,
                     with_bad_reset_dest=False, xmin=-1536, xmax=1536):
    """Build a synthetic 3-stage race course grid dict for check.py --mode race tests."""
    from test_checks import MiniGrid
    g = MiniGrid(xmin=xmin, xmax=xmax, ymin=-512, ymax=512, bot=-256, top=512)
    # Start room + Stage 1 runway (z=128)
    g.carve((-1344, -192, -512, 192), 128, 384)
    # 192u bhop gap (-512..-320) over pit (z=-64)
    g.carve((-512, -192, -320, 192), -64, 384)
    if with_reset:
        g.teleports.append(((-512, -192, -320, 192), -64, -1024, 0, 128, 0))
    # Stage 1 landing deck (z=128)
    g.carve((-320, -192, -128, 192), 128, 384)
    # Stage 2: intentional 128u one-way drop (z=0)
    g.carve((-128, -192, 384, 192), 0, 384)
    if with_side_pocket:
        # Unintended deep empty dead-end side corridor off Stage 2 (width 96u, depth 256u)
        g.carve((0, 192, 96, 448), 0, 256)
    if with_bad_reset_dest:
        # Isolated dead box with a reset teleporter pointing into it
        g.carve((512, 256, 768, 448), 0, 256)
        g.teleports.append(((0, -192, 64, -128), 0, 640, 352, 0, 0))
    # Stage 3: finish room (z=0, or walled off for negative test)
    if with_wall_block:
        g.carve((448, -192, 1152, 192), 0, 384)
    else:
        g.carve((384, -192, 1152, 192), 0, 384)
    g.spawns = [
        (-1216, -64, 128, 0, 'start_1'),
        (-1216,   0, 128, 0, 'start_2'),
        (-1216,  64, 128, 0, 'start_3'),
    ]
    d = g.to_dict()
    d['mode'] = 'race'
    d['race_routes'] = [
        dict(
            name='Test Course',
            desc='start -> cp1 -> finish',
            timeout=45,
            weapon_mode='no',
            falsestart='no',
            nodes=[
                [-1152, 0, 128, 0, 0],
                [64,    0, 0,   0, 0],
                [1024,  0, 0,   0, 0],
            ],
        )
    ]
    return d


# ------------------------------------------------------------------ 1. template/ race primitives
class TestRaceTemplatePrimitives(unittest.TestCase):
    def test_race_route_and_reset_zone_emit_map_json_and_ktx_route(self):
        layout = """
carve((-640, -192, -128, 192), 128, 384, 'start', sym=False, primary=True)
carve((-128, -192, 64, 192), -64, 384, 'pit', sym=False)
reset_zone((-128, -192, 64, 192), -64, -448, 0, 128, 0, height=48, fail_run=True)
carve((64, -192, 640, 192), 128, 384, 'finish', sym=False)
spawn(-512, 0, 128, 0, 's1', sym=False)
race_route(
    'Sprint 1',
    [(-448, 0, 128, 0, 10), (192, 0, 128), (512, 0, 128)],
    desc='start -> mid -> finish',
    timeout=30,
    weapon_mode='2s',
    falsestart='yes',
)
"""
        overrides = "NAME = 'race_unit'\nMODE = 'race'\nSYM = 'none'\nXMIN, XMAX = -768, 768\nYMIN, YMAX = -384, 384\n"
        map_text, data, route_text = _run_template_generator(layout, core_overrides=overrides)

        # JSON schema & backward compatibility
        self.assertEqual(data['mode'], 'race')
        self.assertEqual(len(data['race_routes']), 1)
        self.assertEqual(len(data['teleports']), 1)
        self.assertEqual(len(data['teleports'][0]), 6)
        self.assertEqual(data['tele_meta']['0']['race_flags'], 1)
        self.assertEqual(data['tele_meta']['0']['height'], 48)

        # In-BSP KTX entities: race_route_start -> race_route_marker -> race_route_marker
        ents = []
        depth = 0
        cur_kv = {}
        for raw in map_text.splitlines():
            s = raw.strip()
            if s == '{':
                depth += 1
                if depth == 1:
                    cur_kv = {}
            elif s == '}':
                if depth == 1:
                    ents.append(cur_kv)
                depth -= 1
            elif depth == 1:
                m = re.match(r'^"([^"]*)"\s+"([^"]*)"$', s)
                if m:
                    cur_kv[m.group(1)] = m.group(2)
        rstarts = [e for e in ents if e.get('classname') == 'race_route_start']
        rmarkers = [e for e in ents if e.get('classname') == 'race_route_marker']
        teles = [e for e in ents if e.get('classname') == 'trigger_teleport']
        self.assertEqual(len(rstarts), 1)
        self.assertEqual(len(rmarkers), 2)
        rs = rstarts[0]
        self.assertEqual(rs['origin'], '-448 0 152')
        self.assertEqual(rs['race_route_name'], 'Sprint 1')
        self.assertEqual(rs['race_route_description'], 'start -> mid -> finish')
        self.assertEqual(rs['race_route_timeout'], '30')
        self.assertEqual(rs['race_route_weapon_mode'], '3')      # raceWeapon2s
        self.assertEqual(rs['race_route_falsestart_mode'], '2')  # raceFalseStartYes
        self.assertEqual(rs['race_route_start_yaw'], '0')
        # Guard against KTX src/g_spawn.c field-offset bug aliasing start_pitch to start_yaw
        self.assertNotIn('race_route_start_pitch', rs)
        self.assertEqual(rs['target'], 'race_r0_n1')
        self.assertEqual(rmarkers[0]['targetname'], 'race_r0_n1')
        self.assertEqual(rmarkers[0]['target'], 'race_r0_n2')
        self.assertEqual(rmarkers[1]['targetname'], 'race_r0_n2')
        self.assertNotIn('target', rmarkers[1])
        self.assertEqual(len(teles), 1)
        self.assertEqual(teles[0].get('race_flags'), '1')

        # Default RACE_ROUTE_FORMAT='bsp' omits .route file so KTX doesn't load duplicate routes
        self.assertIsNone(route_text)

        # Opt-in RACE_ROUTE_FORMAT='route' emits <NAME>.route (preserving start pitch) without BSP route entities
        overrides_route = overrides + "RACE_ROUTE_FORMAT = 'route'\n"
        map_text_r, _data_r, route_text_r = _run_template_generator(layout, core_overrides=overrides_route)
        self.assertNotIn('"classname" "race_route_start"', map_text_r)
        self.assertNotIn('"classname" "race_route_marker"', map_text_r)
        self.assertIsNotNone(route_text_r)
        self.assertIn('race_route_add_start', route_text_r)
        self.assertIn('race_add_route_node -448 0 152 10 0', route_text_r)
        self.assertIn('race_add_route_node 192 0 152 0 0', route_text_r)
        self.assertIn('race_add_route_node 512 0 152 0 0', route_text_r)
        self.assertIn('race_set_route_name "Sprint 1" "start -> mid -> finish"', route_text_r)
        self.assertIn('race_set_route_timeout 30', route_text_r)
        self.assertIn('race_set_route_weapon_mode raceWeapon2s', route_text_r)
        self.assertIn('race_set_route_falsestart_mode raceFalseStartYes', route_text_r)
        self.assertIn('race_route_add_end', route_text_r)

        # Opt-in RACE_ROUTE_FORMAT='both' emits both BSP entities and .route file
        overrides_both = overrides + "RACE_ROUTE_FORMAT = 'both'\n"
        map_text_b, _data_b, route_text_b = _run_template_generator(layout, core_overrides=overrides_both)
        self.assertIn('"classname" "race_route_start"', map_text_b)
        self.assertIsNotNone(route_text_b)

    def test_race_route_validation_rejects_ktx_limit_violations(self):
        ns = {}
        exec((TEMPLATE_DIR / '_core.py').read_text(encoding='utf-8'), ns)
        fn = ns['race_route']
        with self.assertRaises(ValueError):
            fn('', [(0, 0, 0), (128, 0, 0)])
        with self.assertRaises(ValueError):
            fn('short', [(0, 0, 0)])
        with self.assertRaises(ValueError):
            fn('too_many_nodes', [(k * 64, 0, 0) for k in range(21)])
        with self.assertRaises(ValueError):
            fn('bad_weap', [(0, 0, 0), (128, 0, 0)], weapon_mode='plasma')
        with self.assertRaises(ValueError):
            fn('bad_fs', [(0, 0, 0), (128, 0, 0)], falsestart='maybe')
        with self.assertRaises(ValueError):
            fn('bad_timeout', [(0, 0, 0), (128, 0, 0)], timeout=1000)
        with self.assertRaises(ValueError):
            fn('The "Big" One', [(0, 0, 0), (128, 0, 0)])
        with self.assertRaises(ValueError):
            fn('Quoted Desc', [(0, 0, 0), (128, 0, 0)], desc='has "quotes"')
        with self.assertRaises(ValueError):
            fn('Line\nBreak', [(0, 0, 0), (128, 0, 0)])

    def test_entity_writer_sanitizes_quotes_if_race_routes_injected_directly(self):
        layout = """
carve((-256, -128, 256, 128), 0, 256, 'start', sym=False, primary=True)
spawn(-128, 0, 0, 0, 's1', sym=False)
RACE_ROUTES.append(dict(
    name='The "Big" One', desc='desc "quoted"', timeout=30,
    weapon_mode='no', falsestart='no',
    nodes=[[-128, 0, 0, 0, 0], [128, 0, 0, 0, 0]],
))
"""
        overrides = "NAME = 'race_q'\nMODE = 'race'\nSYM = 'none'\nXMIN, XMAX = -384, 384\nYMIN, YMAX = -256, 256\n"
        map_text, _data, _route = _run_template_generator(layout, core_overrides=overrides)
        self.assertIn('"race_route_name" "The \'Big\' One"', map_text)
        self.assertIn('"race_route_description" "desc \'quoted\'"', map_text)

    def test_stale_route_file_warns_when_switched_to_bsp_format(self):
        core = (TEMPLATE_DIR / '_core.py').read_text(encoding='utf-8')
        itemh = (TEMPLATE_DIR / '_itemh.py').read_text(encoding='utf-8')
        out = (TEMPLATE_DIR / '_out.py').read_text(encoding='utf-8')
        layout = """
carve((-256, -128, 256, 128), 0, 256, 'start', sym=False, primary=True)
spawn(-128, 0, 0, 0, 's1', sym=False)
race_route('Sprint', [(-128, 0, 0, 0), (128, 0, 0)])
"""
        base_ov = "NAME = 'race_stale'\nMODE = 'race'\nSYM = 'none'\nXMIN, XMAX = -384, 384\nYMIN, YMAX = -256, 256\n"
        with tempfile.TemporaryDirectory() as td:
            gen_path = pathlib.Path(td) / 'gen_map.py'
            # First build with RACE_ROUTE_FORMAT='route' creates race_stale.route
            gen_path.write_text('\n'.join([core, base_ov + "RACE_ROUTE_FORMAT = 'route'\n", layout, itemh, out]), encoding='utf-8')
            p1 = subprocess.run([sys.executable, str(gen_path), td], capture_output=True, text=True, check=True)
            self.assertEqual(p1.stderr, '')
            self.assertTrue((pathlib.Path(td) / 'race_stale.route').is_file())

            # Rebuilding in the same directory with RACE_ROUTE_FORMAT='bsp' warns about the stale .route file
            gen_path.write_text('\n'.join([core, base_ov + "RACE_ROUTE_FORMAT = 'bsp'\n", layout, itemh, out]), encoding='utf-8')
            p2 = subprocess.run([sys.executable, str(gen_path), td], capture_output=True, text=True, check=True)
            self.assertIn('stale race_stale.route', p2.stderr)
            self.assertIn('duplicate routes', p2.stderr)


# ------------------------------------------------------------------ 2. check.py --mode race
class TestCheckRaceMode(unittest.TestCase):
    def test_valid_race_course_passes_with_momentum_gap_one_way_drop_and_reset_pit(self):
        d = _build_race_grid(with_reset=True)
        res = check.check_map(d, quiet=True, mode='race')
        self.assertEqual(res['mode'], 'race')
        self.assertFalse(res['qw_coord_bounds_exceeded'])
        self.assertEqual(res['problems'], [])
        self.assertEqual(res['race_problems'], [])
        self.assertEqual(res['traps'], [])
        self.assertEqual(res['pockets'], [])
        segs = res['race_routes'][0]['segments']
        self.assertEqual(len(segs), 2)
        self.assertEqual(segs[0]['via'], 'momentum-gap')
        self.assertGreaterEqual(segs[0]['dist'], segs[0]['straight'])
        self.assertEqual(segs[1]['via'], 'walk')
        self.assertGreaterEqual(segs[1]['dist'], segs[1]['straight'])

    def test_unprotected_pit_without_reset_teleporter_flagged_as_trap(self):
        d = _build_race_grid(with_reset=False)
        res = check.check_map(d, quiet=True, mode='race')
        self.assertEqual(res['race_problems'], [])
        self.assertEqual(len(res['traps']), 1)
        trap_zs = {cell[2] for cell in res['traps'][0]}
        self.assertEqual(trap_zs, {-64})

    def test_empty_side_alcove_still_flagged_as_blind_pocket_while_finish_room_passes(self):
        d = _build_race_grid(with_reset=True, with_side_pocket=True)
        res = check.check_map(d, quiet=True, mode='race')
        self.assertEqual(res['traps'], [])
        self.assertEqual(len(res['pockets']), 1)
        pk = res['pockets'][0]
        self.assertGreaterEqual(pk['y0'], 192)

    def test_walled_off_finish_reported_as_unreached_route_segment(self):
        d = _build_race_grid(with_reset=True, with_wall_block=True)
        res = check.check_map(d, quiet=True, mode='race')
        segs = res['race_routes'][0]['segments']
        self.assertEqual(segs[0]['via'], 'momentum-gap')
        self.assertEqual(segs[1]['via'], 'unreached')
        self.assertTrue(any('cp1->finish' in msg for msg in res['race_problems']))

    def test_reset_teleporter_to_dead_room_flagged(self):
        d = _build_race_grid(with_reset=True, with_bad_reset_dest=True)
        res = check.check_map(d, quiet=True, mode='race')
        self.assertTrue(any('cannot reach course finish' in msg for msg in res['race_problems']))

    def test_qw_coord_bounds_warning_triggered_over_4096(self):
        d = _build_race_grid(with_reset=True, xmin=-4608, xmax=1536)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res = check.check_map(d, quiet=False, mode='race')
        self.assertTrue(res['qw_coord_bounds_exceeded'])
        self.assertIn('sv_bigcoords 1', buf.getvalue())
        self.assertIn('+/-4096', buf.getvalue())
        self.assertNotIn('BSP2=1', buf.getvalue())

    def test_invalid_mode_raises(self):
        d = _build_race_grid()
        with self.assertRaises(ValueError):
            check.check_map(d, quiet=True, mode='invalid')

    def test_shallow_wide_reset_pit_cannot_be_walked_across(self):
        from test_checks import MiniGrid
        g = MiniGrid(xmin=-512, xmax=1280, ymin=-256, ymax=256, bot=-128, top=384)
        g.carve((-384, -128, 0, 128), 64, 320)
        # 640u-wide pit, only 32u deep (jumpable out of if there were no reset_zone)
        g.carve((0, -128, 640, 128), 32, 320)
        g.teleports.append(((0, -128, 640, 128), 32, -256, 0, 64, 0))
        g.carve((640, -128, 1152, 128), 64, 320)
        g.spawns = [(-256, 0, 64, 0, 's1')]
        d = g.to_dict()
        d['mode'] = 'race'
        d['tele_meta'] = {'0': {'height': 32, 'race_flags': 1, 'kind': 'reset'}}
        d['race_routes'] = [dict(name='WidePit', nodes=[[-256, 0, 64, 0, 0], [896, 0, 64, 0, 0]])]
        res = check.check_map(d, quiet=True, mode='race', race_max_gap=256)
        self.assertEqual(res['race_routes'][0]['segments'][0]['via'], 'unreached')
        self.assertTrue(any('start->finish' in m for m in res['race_problems']))

    def test_reset_zone_over_lava_and_elevated_over_dry_pit_pass(self):
        # 1) Reset zone over lava pit (lava excluded from walkable nodes)
        d_lava = _build_race_grid(with_reset=True)
        d_lava['liquids'] = [[[-512, -192, -320, 192], -64, -32, '*lava1']]
        d_lava['tele_meta'] = {'0': {'height': 48, 'race_flags': 1, 'kind': 'reset'}}
        res_lava = check.check_map(d_lava, quiet=True, mode='race')
        self.assertEqual(res_lava['race_problems'], [])
        self.assertEqual(res_lava['traps'], [])

        # 2) Reset zone starting 32u above a dry pit floor (-32..-32+48 over floor -64)
        d_elev = _build_race_grid(with_reset=False)
        d_elev['teleports'] = [[[-512, -192, -320, 192], -32, -1024, 0, 128, 0]]
        d_elev['tele_meta'] = {'0': {'height': 48, 'race_flags': 1, 'kind': 'reset'}}
        res_elev = check.check_map(d_elev, quiet=True, mode='race')
        self.assertEqual(res_elev['race_problems'], [])
        self.assertEqual(res_elev['traps'], [])

        # 3) Negative control: trigger inside a sealed room behind solid wall is still flagged
        d_sealed = _build_race_grid(with_reset=True)
        d_sealed['teleports'].append([[896, 320, 960, 384], 0, -1024, 0, 128, 0])
        res_sealed = check.check_map(d_sealed, quiet=True, mode='race')
        self.assertTrue(any('unreachable from the course' in m for m in res_sealed['race_problems']))

    def test_race_max_gap_256_accepts_256u_pit_and_rejects_272u(self):
        from test_checks import MiniGrid
        for pit_w, expect_via in ((256, 'momentum-gap'), (272, 'unreached')):
            g = MiniGrid(xmin=-512, xmax=1024, ymin=-256, ymax=256, bot=-128, top=384)
            g.carve((-384, -128, 0, 128), 128, 320)
            g.carve((0, -128, pit_w, 128), 64, 320)
            g.teleports.append(((0, -128, pit_w, 128), 64, -256, 0, 128, 0))
            g.carve((pit_w, -128, pit_w + 384, 128), 128, 320)
            g.spawns = [(-256, 0, 128, 0, 's1')]
            d = g.to_dict()
            d['mode'] = 'race'
            d['tele_meta'] = {'0': {'height': 48, 'race_flags': 1, 'kind': 'reset'}}
            d['race_routes'] = [dict(name=f'Gap{pit_w}', nodes=[[-256, 0, 128, 0, 0], [pit_w + 256, 0, 128, 0, 0]])]
            res = check.check_map(d, quiet=True, mode='race', race_max_gap=256)
            self.assertEqual(res['race_routes'][0]['segments'][0]['via'], expect_via, f'pit_w={pit_w}')

    def test_teleporter_counts_as_zero_walking_distance(self):
        from test_checks import MiniGrid
        # Two rooms separated by 2048u, joined by a teleporter, with ~320u of actual walking
        g = MiniGrid(xmin=-256, xmax=2560, ymin=-256, ymax=256, bot=-128, top=320)
        g.carve((-128, -128, 256, 128), 0, 256)
        g.carve((2048, -128, 2432, 128), 0, 256)
        g.teleports.append(((192, -64, 256, 64), 0, 2112, 0, 0, 0))
        g.spawns = [(0, 0, 0, 0, 's1')]
        d = g.to_dict()
        d['mode'] = 'race'
        d['race_routes'] = [dict(name='TeleLink', nodes=[[0, 0, 0, 0, 0], [2304, 0, 0, 0, 0]])]
        res = check.check_map(d, quiet=True, mode='race')
        seg = res['race_routes'][0]['segments'][0]
        self.assertEqual(seg['via'], 'walk')
        # Walking is ~192u to trigger + ~192u from exit to finish (~384u), NOT ~2304u
        self.assertLess(seg['dist'], 450)
        self.assertLess(seg['walk_s'], 1.5)

    def test_midair_reset_triggers_block_gap_jumps(self):
        from test_checks import MiniGrid
        # 1) 192u pit (0..192, z=64 vs deck z=128) with floor-to-ceiling trigger across middle 96u (48..144)
        g_mid = MiniGrid(xmin=-512, xmax=768, ymin=-256, ymax=256, bot=-128, top=384)
        g_mid.carve((-384, -128, 0, 128), 128, 320)
        g_mid.carve((0, -128, 192, 128), 64, 320)
        g_mid.teleports.append(((48, -128, 144, 128), 64, -256, 0, 128, 0))
        g_mid.carve((192, -128, 576, 128), 128, 320)
        g_mid.spawns = [(-256, 0, 128, 0, 's1')]
        d_mid = g_mid.to_dict()
        d_mid['mode'] = 'race'
        d_mid['tele_meta'] = {'0': {'height': 256, 'race_flags': 1, 'kind': 'reset'}}
        d_mid['race_routes'] = [dict(name='MidCurtain', nodes=[[-256, 0, 128, 0, 0], [448, 0, 128, 0, 0]])]
        res_mid = check.check_map(d_mid, quiet=True, mode='race', race_max_gap=256)
        self.assertEqual(res_mid['race_routes'][0]['segments'][0]['via'], 'unreached')

        # 2) 192u pit with full-pit trigger too tall to jump over (z=64..192 -> 64u above deck z=128)
        g_tall = MiniGrid(xmin=-512, xmax=768, ymin=-256, ymax=256, bot=-128, top=384)
        g_tall.carve((-384, -128, 0, 128), 128, 320)
        g_tall.carve((0, -128, 192, 128), 64, 320)
        g_tall.teleports.append(((0, -128, 192, 128), 64, -256, 0, 128, 0))
        g_tall.carve((192, -128, 576, 128), 128, 320)
        g_tall.spawns = [(-256, 0, 128, 0, 's1')]
        d_tall = g_tall.to_dict()
        d_tall['mode'] = 'race'
        d_tall['tele_meta'] = {'0': {'height': 128, 'race_flags': 1, 'kind': 'reset'}}
        d_tall['race_routes'] = [dict(name='TallPit', nodes=[[-256, 0, 128, 0, 0], [448, 0, 128, 0, 0]])]
        res_tall = check.check_map(d_tall, quiet=True, mode='race', race_max_gap=256)
        self.assertEqual(res_tall['race_routes'][0]['segments'][0]['via'], 'unreached')

    def test_slightly_raised_reset_trigger_over_128u_pit_is_jumpable(self):
        from test_checks import MiniGrid
        # 128u pit, 32u deep (floor=32 vs deck=64) with default reset_zone height=48 (rises 16u above deck)
        for trig_h, expect_via in ((48, 'momentum-gap'), (80, 'unreached')):
            g = MiniGrid(xmin=-512, xmax=768, ymin=-256, ymax=256, bot=-128, top=320)
            g.carve((-384, -128, 0, 128), 64, 256)
            g.carve((0, -128, 128, 128), 32, 256)
            g.teleports.append(((0, -128, 128, 128), 32, -256, 0, 64, 0))
            g.carve((128, -128, 512, 128), 64, 256)
            g.spawns = [(-256, 0, 64, 0, 's1')]
            d = g.to_dict()
            d['mode'] = 'race'
            d['tele_meta'] = {'0': {'height': trig_h, 'race_flags': 1, 'kind': 'reset'}}
            d['race_routes'] = [dict(name=f'Lip{trig_h}', nodes=[[-256, 0, 64, 0, 0], [384, 0, 64, 0, 0]])]
            res = check.check_map(d, quiet=True, mode='race', race_max_gap=256)
            self.assertEqual(res['race_routes'][0]['segments'][0]['via'], expect_via, f'trig_h={trig_h}')
            if expect_via != 'unreached':
                self.assertEqual(res['race_problems'], [])
                self.assertEqual(res['traps'], [])

    def test_upper_deck_teleporter_does_not_block_jump_below(self):
        from test_checks import MiniGrid
        # Lower story: 192u pit (0..192, floor=0 vs deck=64) under a 160u ceiling (z=224).
        # Upper story: deck at z=256..448 with a teleporter spanning above the pit.
        g = MiniGrid(xmin=-512, xmax=768, ymin=-256, ymax=256, bot=-128, top=512)
        g.carve((-384, -128, 0, 128), 64, 224)
        g.carve((0, -128, 192, 128), 0, 224)
        g.carve((192, -128, 576, 128), 64, 224)
        g.carve((-384, -128, 576, 128), 256, 448)
        g.teleports.append(((0, -128, 192, 128), 0, -256, 0, 64, 0))      # lower reset pit
        g.teleports.append(((0, -128, 192, 128), 256, -256, 0, 256, 0))   # upper deck teleporter
        g.spawns = [(-256, 0, 64, 0, 's1')]
        d = g.to_dict()
        d['mode'] = 'race'
        d['tele_meta'] = {
            '0': {'height': 48, 'race_flags': 1, 'kind': 'reset'},
            '1': {'height': 72},
        }
        d['race_routes'] = [dict(name='Stacked', nodes=[[-256, 0, 64, 0, 0], [448, 0, 64, 0, 0]])]
        res = check.check_map(d, quiet=True, mode='race', race_max_gap=256)
        self.assertEqual(res['race_routes'][0]['segments'][0]['via'], 'momentum-gap')
        self.assertEqual(res['traps'], [])

    def test_high_ceiling_trigger_does_not_block_jump_below(self):
        from test_checks import MiniGrid
        # 192u pit (0..192, floor=0 vs deck=64) in a 384u-high room (z=64..448), with a reset
        # trigger filling the top 64u near the ceiling (z=384..448).
        g = MiniGrid(xmin=-512, xmax=768, ymin=-256, ymax=256, bot=-128, top=512)
        g.carve((-384, -128, 0, 128), 64, 448)
        g.carve((0, -128, 192, 128), 0, 448)
        g.carve((192, -128, 576, 128), 64, 448)
        g.teleports.append(((0, -128, 192, 128), 0, -256, 0, 64, 0))      # floor reset pit
        g.teleports.append(((0, -128, 192, 128), 384, -256, 0, 64, 0))    # top-64u ceiling trigger
        g.spawns = [(-256, 0, 64, 0, 's1')]
        d = g.to_dict()
        d['mode'] = 'race'
        d['tele_meta'] = {
            '0': {'height': 48, 'race_flags': 1, 'kind': 'reset'},
            '1': {'height': 64, 'race_flags': 1, 'kind': 'reset'},
        }
        d['race_routes'] = [dict(name='CeilTrig', nodes=[[-256, 0, 64, 0, 0], [448, 0, 64, 0, 0]])]
        res = check.check_map(d, quiet=True, mode='race', race_max_gap=256)
        self.assertEqual(res['race_routes'][0]['segments'][0]['via'], 'momentum-gap')
        self.assertEqual(res['traps'], [])

        # Negative control: 16u raised lip under a 64u ceiling (z=128 -> only 48u < 56u above lip) still blocks
        g_low = MiniGrid(xmin=-512, xmax=768, ymin=-256, ymax=256, bot=-128, top=256)
        g_low.carve((-384, -128, 0, 128), 64, 128)
        g_low.carve((0, -128, 128, 128), 32, 128)
        g_low.carve((128, -128, 512, 128), 64, 128)
        g_low.teleports.append(((0, -128, 128, 128), 32, -256, 0, 64, 0))
        g_low.spawns = [(-256, 0, 64, 0, 's1')]
        d_low = g_low.to_dict()
        d_low['mode'] = 'race'
        d_low['tele_meta'] = {'0': {'height': 48, 'race_flags': 1, 'kind': 'reset'}}
        d_low['race_routes'] = [dict(name='LowCeilLip', nodes=[[-256, 0, 64, 0, 0], [384, 0, 64, 0, 0]])]
        res_low = check.check_map(d_low, quiet=True, mode='race', race_max_gap=256)
        self.assertEqual(res_low['race_routes'][0]['segments'][0]['via'], 'unreached')

    def test_16u_deep_deck_level_reset_pit_is_jumpable(self):
        from test_checks import MiniGrid
        # 16u-deep, 128u-wide pit (floor=48 vs deck=64) with reset trigger level with deck (height=16)
        g = MiniGrid(xmin=-512, xmax=768, ymin=-256, ymax=256, bot=-128, top=320)
        g.carve((-384, -128, 0, 128), 64, 256)
        g.carve((0, -128, 128, 128), 48, 256)
        g.teleports.append(((0, -128, 128, 128), 48, -256, 0, 64, 0))
        g.carve((128, -128, 512, 128), 64, 256)
        g.spawns = [(-256, 0, 64, 0, 's1')]
        d = g.to_dict()
        d['mode'] = 'race'
        d['tele_meta'] = {'0': {'height': 16, 'race_flags': 1, 'kind': 'reset'}}
        d['race_routes'] = [dict(name='Shallow16', nodes=[[-256, 0, 64, 0, 0], [384, 0, 64, 0, 0]])]
        res = check.check_map(d, quiet=True, mode='race', race_max_gap=256)
        self.assertEqual(res['race_routes'][0]['segments'][0]['via'], 'momentum-gap')
        self.assertEqual(res['race_problems'], [])
        self.assertEqual(res['traps'], [])

    def test_portal_overhanging_pit_is_reachable(self):
        from test_checks import MiniGrid
        # 192u pit (0..192) onto a far portal platform (192..256) separated from an isolated
        # finish room (512..896) by solid rock; portal trigger overhangs the pit by 16/32/64u.
        for overhang in (16, 32, 64):
            g = MiniGrid(xmin=-512, xmax=1024, ymin=-256, ymax=256, bot=-128, top=320)
            g.carve((-384, -128, 0, 128), 64, 256)
            g.carve((0, -128, 192, 128), 0, 256)
            g.carve((192, -128, 256, 128), 64, 256)
            g.carve((512, -128, 896, 128), 64, 256)
            g.teleports.append(((0, -128, 192, 128), 0, -256, 0, 64, 0))
            g.teleports.append(((192 - overhang, -128, 256, 128), 64, 576, 0, 64, 0))
            g.spawns = [(-256, 0, 64, 0, 's1')]
            d = g.to_dict()
            d['mode'] = 'race'
            d['tele_meta'] = {
                '0': {'height': 48, 'race_flags': 1, 'kind': 'reset'},
                '1': {'height': 72},
            }
            d['race_routes'] = [dict(name=f'Overhang{overhang}', nodes=[[-256, 0, 64, 0, 0], [768, 0, 64, 0, 0]])]
            res = check.check_map(d, quiet=True, mode='race', race_max_gap=256)
            self.assertEqual(
                res['race_routes'][0]['segments'][0]['via'],
                'momentum-gap',
                f'overhang={overhang}',
            )
            self.assertEqual(res['race_problems'], [], f'overhang={overhang}')
            self.assertEqual(res['problems'], [], f'overhang={overhang}')
            self.assertEqual(res['traps'], [], f'overhang={overhang}')

    def test_reset_trigger_blocks_jump_into_adjacent_or_overlapping_portal(self):
        from test_checks import MiniGrid
        cases = [
            # Floor-to-ceiling reset extending 16u onto portal platform (both contain landing cell)
            ('ext16', (0, -128, 208, 128), (192, -128, 256, 128)),
            # Floor-to-ceiling reset in far half of pit sharing front face with 64u overhanging portal
            ('simul_curtain', (128, -128, 192, 128), (128, -128, 256, 128)),
        ]
        for label, reset_rect, portal_rect in cases:
            g = MiniGrid(xmin=-512, xmax=1024, ymin=-256, ymax=256, bot=-128, top=320)
            g.carve((-384, -128, 0, 128), 64, 256)
            g.carve((0, -128, 192, 128), 0, 256)
            g.carve((192, -128, 256, 128), 64, 256)
            g.carve((512, -128, 896, 128), 64, 256)
            g.teleports.append((reset_rect, 0, -256, 0, 64, 0))
            g.teleports.append((portal_rect, 64, 576, 0, 64, 0))
            g.spawns = [(-256, 0, 64, 0, 's1')]
            d = g.to_dict()
            d['mode'] = 'race'
            d['tele_meta'] = {
                '0': {'height': 256, 'race_flags': 1, 'kind': 'reset'},
                '1': {'height': 72},
            }
            d['race_routes'] = [dict(name=f'Block_{label}', nodes=[[-256, 0, 64, 0, 0], [768, 0, 64, 0, 0]])]
            res = check.check_map(d, quiet=True, mode='race', race_max_gap=256)
            self.assertEqual(
                res['race_routes'][0]['segments'][0]['via'],
                'unreached',
                f'case={label}',
            )

    def test_reset_trigger_above_floor_portal_blocks_drop_and_descending_jump(self):
        from test_checks import MiniGrid
        # 192u-deep pit (0..192, floor=0 vs deck=192) with a floor portal to isolated finish room
        # (512..896) and a reset trigger above it across the whole pit.
        cases = [
            ('mid_shaft_reset', 0, 48, 96, 48),       # portal [0,48], reset [96,144]
            ('flush_deck_reset', 0, 192, 192, 48),    # portal [0,192] flush with deck, reset [192,240]
            ('shallow_gap_reset', 128, 24, 152, 24),  # 64u-deep pit: portal [128,152], reset [152,176]
        ]
        for label, portal_z, portal_h, reset_z, reset_h in cases:
            pit_floor = portal_z
            g = MiniGrid(xmin=-512, xmax=1024, ymin=-256, ymax=256, bot=-128, top=448)
            g.carve((-384, -128, 0, 128), 192, 384)
            g.carve((0, -128, 192, 128), pit_floor, 384)
            g.carve((512, -128, 896, 128), 192, 384)
            g.teleports.append(((0, -128, 192, 128), reset_z, -256, 0, 192, 0))
            g.teleports.append(((0, -128, 192, 128), portal_z, 576, 0, 192, 0))
            g.spawns = [(-256, 0, 192, 0, 's1')]
            d = g.to_dict()
            d['mode'] = 'race'
            d['tele_meta'] = {
                '0': {'height': reset_h, 'race_flags': 1, 'kind': 'reset'},
                '1': {'height': portal_h},
            }
            d['race_routes'] = [dict(name=f'DropBlk_{label}', nodes=[[-256, 0, 192, 0, 0], [768, 0, 192, 0, 0]])]
            res = check.check_map(d, quiet=True, mode='race', race_max_gap=256)
            self.assertEqual(
                res['race_routes'][0]['segments'][0]['via'],
                'unreached',
                f'case={label}',
            )

        # Positive control: floor portal with no reset above it is reachable via drop ('walk')
        g_ok = MiniGrid(xmin=-512, xmax=1024, ymin=-256, ymax=256, bot=-128, top=448)
        g_ok.carve((-384, -128, 0, 128), 192, 384)
        g_ok.carve((0, -128, 192, 128), 0, 384)
        g_ok.carve((512, -128, 896, 128), 192, 384)
        g_ok.teleports.append(((0, -128, 192, 128), 0, 576, 0, 192, 0))
        g_ok.spawns = [(-256, 0, 192, 0, 's1')]
        d_ok = g_ok.to_dict()
        d_ok['mode'] = 'race'
        d_ok['tele_meta'] = {'0': {'height': 48}}
        d_ok['race_routes'] = [dict(name='DropOk', nodes=[[-256, 0, 192, 0, 0], [768, 0, 192, 0, 0]])]
        res_ok = check.check_map(d_ok, quiet=True, mode='race', race_max_gap=256)
        self.assertEqual(res_ok['race_routes'][0]['segments'][0]['via'], 'walk')
        self.assertEqual(res_ok['race_problems'], [])
        self.assertEqual(res_ok['traps'], [])

        # Overhanging portal above pit floor reset with a reset on the platform behind it passes
        g_ov = MiniGrid(xmin=-512, xmax=1024, ymin=-256, ymax=256, bot=-128, top=384)
        g_ov.carve((-384, -128, 0, 128), 128, 320)
        g_ov.carve((0, -128, 192, 128), 0, 320)
        g_ov.carve((192, -128, 256, 128), 128, 320)
        g_ov.carve((512, -128, 896, 128), 128, 320)
        g_ov.teleports.append(((0, -128, 192, 128), 0, -256, 0, 128, 0))        # pit floor reset
        g_ov.teleports.append(((192, -128, 256, 128), 128, -256, 0, 128, 0))    # reset behind portal
        g_ov.teleports.append(((128, -128, 192, 128), 128, 576, 0, 128, 0))     # overhanging portal
        g_ov.spawns = [(-256, 0, 128, 0, 's1')]
        d_ov = g_ov.to_dict()
        d_ov['mode'] = 'race'
        d_ov['tele_meta'] = {
            '0': {'height': 48, 'race_flags': 1, 'kind': 'reset'},
            '1': {'height': 48, 'race_flags': 1, 'kind': 'reset'},
            '2': {'height': 64},
        }
        d_ov['race_routes'] = [dict(name='OvResetBehind', nodes=[[-256, 0, 128, 0, 0], [768, 0, 128, 0, 0]])]
        res_ov = check.check_map(d_ov, quiet=True, mode='race', race_max_gap=256)
        self.assertEqual(res_ov['race_routes'][0]['segments'][0]['via'], 'momentum-gap')
        self.assertEqual(res_ov['traps'], [])

    def test_reset_curtain_in_front_of_overhanging_portal_blocks_jump(self):
        from test_checks import MiniGrid
        # 192u pit (0..192): pit-floor reset, floor-to-ceiling reset curtain sharing the same
        # destination, and an overhanging portal over the last 64u. Covers thin curtain, wide
        # curtain, portal hanging below deck height, and a raised pit-floor reset before a curtain.
        cases = [
            ('thin_curtain', 48, (80, 96), (128, 72), 'unreached'),
            ('wide_curtain', 48, (64, 112), (128, 72), 'unreached'),
            ('below_deck_curtain', 48, (80, 96), (64, 48), 'unreached'),
            ('raised_floor_pre_curtain', 96, (112, 128), (128, 72), 'unreached'),
            ('no_curtain', 48, None, (128, 72), 'momentum-gap'),
            ('below_deck_no_curtain', 48, None, (64, 48), 'momentum-gap'),
        ]
        for label, pit_h, curtain_x, (portal_z, portal_h), expected_via in cases:
            g = MiniGrid(xmin=-512, xmax=1024, ymin=-256, ymax=256, bot=-128, top=448)
            g.carve((-384, -128, 0, 128), 128, 384)
            g.carve((0, -128, 192, 128), 0, 384)
            g.carve((192, -128, 256, 128), 128, 384)
            g.carve((512, -128, 896, 128), 128, 384)
            g.teleports.append(((0, -128, 192, 128), 0, -256, 0, 128, 0))
            g.teleports.append(((128, -128, 256, 128), portal_z, 576, 0, 128, 0))
            meta = {'0': {'height': pit_h, 'race_flags': 1, 'kind': 'reset'}, '1': {'height': portal_h}}
            if curtain_x is not None:
                g.teleports.append(((curtain_x[0], -128, curtain_x[1], 128), 0, -256, 0, 128, 0))
                meta['2'] = {'height': 384, 'race_flags': 1, 'kind': 'reset'}
            g.spawns = [(-256, 0, 128, 0, 's1')]
            d = g.to_dict()
            d['mode'] = 'race'
            d['tele_meta'] = meta
            d['race_routes'] = [dict(name=label, nodes=[[-256, 0, 128, 0, 0], [768, 0, 128, 0, 0]])]
            res = check.check_map(d, quiet=True, mode='race', race_max_gap=256)
            self.assertEqual(res['race_routes'][0]['segments'][0]['via'], expected_via, label)

    def test_two_trigger_overhanging_portal_is_reachable(self):
        from test_checks import MiniGrid
        # 192u pit (0..192) with two separate portal triggers sharing the same destination:
        # one overhanging the last 64u of the pit (128..192) and one on the platform (192..256).
        g = MiniGrid(xmin=-512, xmax=1024, ymin=-256, ymax=256, bot=-128, top=320)
        g.carve((-384, -128, 0, 128), 64, 256)
        g.carve((0, -128, 192, 128), 0, 256)
        g.carve((192, -128, 256, 128), 64, 256)
        g.carve((512, -128, 896, 128), 64, 256)
        g.teleports.append(((0, -128, 192, 128), 0, -256, 0, 64, 0))
        g.teleports.append(((128, -128, 192, 128), 64, 576, 0, 64, 0))
        g.teleports.append(((192, -128, 256, 128), 64, 576, 0, 64, 0))
        g.spawns = [(-256, 0, 64, 0, 's1')]
        d = g.to_dict()
        d['mode'] = 'race'
        d['tele_meta'] = {
            '0': {'height': 48, 'race_flags': 1, 'kind': 'reset'},
            '1': {'height': 72},
            '2': {'height': 72},
        }
        d['race_routes'] = [dict(name='TwoTrigOv', nodes=[[-256, 0, 64, 0, 0], [768, 0, 64, 0, 0]])]
        res = check.check_map(d, quiet=True, mode='race', race_max_gap=256)
        self.assertEqual(res['race_routes'][0]['segments'][0]['via'], 'momentum-gap')
        self.assertEqual(res['race_problems'], [])
        self.assertEqual(res['problems'], [])
        self.assertEqual(res['traps'], [])

        # Negative control: a floor-to-ceiling reset overlapping the overhanging trigger still blocks
        g_blk = MiniGrid(xmin=-512, xmax=1024, ymin=-256, ymax=256, bot=-128, top=320)
        g_blk.carve((-384, -128, 0, 128), 64, 256)
        g_blk.carve((0, -128, 192, 128), 0, 256)
        g_blk.carve((192, -128, 256, 128), 64, 256)
        g_blk.carve((512, -128, 896, 128), 64, 256)
        g_blk.teleports.append(((128, -128, 192, 128), 0, -256, 0, 64, 0))
        g_blk.teleports.append(((128, -128, 192, 128), 64, 576, 0, 64, 0))
        g_blk.teleports.append(((192, -128, 256, 128), 64, 576, 0, 64, 0))
        g_blk.spawns = [(-256, 0, 64, 0, 's1')]
        d_blk = g_blk.to_dict()
        d_blk['mode'] = 'race'
        d_blk['tele_meta'] = {
            '0': {'height': 256, 'race_flags': 1, 'kind': 'reset'},
            '1': {'height': 72},
            '2': {'height': 72},
        }
        d_blk['race_routes'] = [dict(name='TwoTrigOvBlk', nodes=[[-256, 0, 64, 0, 0], [768, 0, 64, 0, 0]])]
        res_blk = check.check_map(d_blk, quiet=True, mode='race', race_max_gap=256)
        self.assertEqual(res_blk['race_routes'][0]['segments'][0]['via'], 'unreached')


# ------------------------------------------------------------------ 3. BSP2 & BSP2rmq loaders
class TestBsp2Parsing(unittest.TestCase):
    def test_render_and_texcheck_parse_bsp29_bsp2_and_bsp2rmq(self):
        with tempfile.TemporaryDirectory() as td:
            loaded = {}
            for fmt in ('bsp29', 'bsp2', 'bsp2rmq'):
                p = pathlib.Path(td) / f'test_{fmt}.bsp'
                _write_synthetic_bsp(
                    p, bsp_format=fmt,
                    room=(0.0, 0.0, 0.0, 512.0, 256.0, 256.0),
                    spawns=[(64.0, 128.0, 24.0)],
                )
                rb = render.BSP(p, use_lit=False)
                self.assertEqual(rb.bsp_format, fmt)
                loaded[fmt] = (len(rb.faces), len(rb.edges), len(rb.nodes), len(rb.leaves))
                # texcheck.bsp_data should also accept BSP2 & BSP2rmq without raising
                tb, tclip, tfaces = texcheck.bsp_data(p)
                self.assertEqual(tb.bsp_format, fmt)
                self.assertGreater(len(tclip), 0)
                self.assertGreater(len(tfaces), 0)
            self.assertEqual(loaded['bsp29'], loaded['bsp2'])
            self.assertEqual(loaded['bsp29'], loaded['bsp2rmq'])

    @unittest.skipUnless(HAS_NUMBA, 'numba required for vprofile BSP tests')
    def test_vprofile_parses_bsp29_bsp2_and_bsp2rmq_identically(self):
        with tempfile.TemporaryDirectory() as td:
            counts = {}
            for fmt in ('bsp29', 'bsp2', 'bsp2rmq'):
                p = pathlib.Path(td) / f'vp_{fmt}.bsp'
                _write_synthetic_bsp(
                    p, bsp_format=fmt,
                    room=(0.0, 0.0, 0.0, 512.0, 256.0, 256.0),
                    spawns=[(64.0, 128.0, 24.0)],
                )
                vb = vprofile.BSP(str(p))
                self.assertEqual(vb.bsp_format, fmt)
                counts[fmt] = (len(vb.faces), len(vb.nplane), len(vb.cplane), len(vb.lcont))
            self.assertEqual(counts['bsp29'], counts['bsp2'])
            self.assertEqual(counts['bsp29'], counts['bsp2rmq'])


# ------------------------------------------------------------------ 4. vprofile.py --check --mode race
@unittest.skipUnless(HAS_NUMBA, 'numba required for vprofile race-mode tests')
class TestVprofileRaceMode(unittest.TestCase):
    def _race_course_spec(self, *, with_reset=True, wall_finish=False, high_finish_rj=False,
                          embed_route=True, bad_tele=False):
        """Construct a 3-stage synthetic race course:
        - Start deck: x in [0, 384], z = 128
        - 192u bhop gap: x in [384, 576] over pit z = 0 (with optional trigger_teleport reset)
        - Stage 1 landing deck: x in [576, 768], z = 128
        - Stage 2 one-way drop: x in [768, 1088], z = 0 (128u drop)
        - Stage 3 finish room: x in [1088, 1344], z = 0 (or walled off, or raised z = 160 for --rj test)
        """
        room = (0.0, 0.0, 0.0, 1344.0, 256.0, 384.0)
        world_boxes = [
            (0.0, 0.0, 0.0, 384.0, 256.0, 128.0),      # start deck floor at z=128
            (576.0, 0.0, 0.0, 768.0, 256.0, 128.0),    # landing deck floor at z=128 (192u gap from 384..576)
        ]
        finish_z = 0.0
        if wall_finish:
            world_boxes.append((1088.0, 0.0, 0.0, 1120.0, 256.0, 384.0))
        elif high_finish_rj:
            world_boxes.append((1088.0, 0.0, 0.0, 1344.0, 256.0, 160.0))
            finish_z = 160.0

        spawns = [(96.0, 96.0, 152.0), (96.0, 160.0, 152.0)]
        teleports = []
        if with_reset:
            teleports.append(dict(
                box=(384.0, 0.0, 0.0, 576.0, 256.0, 48.0),
                target='reset_start',
                dest=(160.0, 128.0, 152.0),
                angle=0,
                race_flags=1,
            ))
        if bad_tele:
            teleports.append(dict(
                box=(800.0, 16.0, 0.0, 848.0, 64.0, 48.0),
                target='missing_dest',
                dest=None,
            ))
        extra_ents = []
        if embed_route:
            extra_ents = [
                {
                    'classname': 'race_route_start',
                    'origin': '128 128 152',
                    'race_route_name': 'Synth Course',
                    'race_route_description': 'start -> cp1 -> finish',
                    'race_route_timeout': '45',
                    'race_route_weapon_mode': '1',
                    'race_route_falsestart_mode': '1',
                    'race_route_start_yaw': '0',
                    'target': 'r_cp1',
                },
                {
                    'classname': 'race_route_marker',
                    'origin': '928 128 24',
                    'targetname': 'r_cp1',
                    'target': 'r_fin',
                },
                {
                    'classname': 'race_route_marker',
                    'origin': f'1248 128 {finish_z + 24:g}',
                    'targetname': 'r_fin',
                },
            ]
        return dict(room=room, world_boxes=world_boxes, spawns=spawns, teleports=teleports, extra_ents=extra_ents)

    def test_race_mode_passes_on_bsp29_and_bsp2(self):
        spec = self._race_course_spec(with_reset=True)
        with tempfile.TemporaryDirectory() as td:
            for fmt in ('bsp29', 'bsp2'):
                p = pathlib.Path(td) / f'race_{fmt}.bsp'
                _write_synthetic_bsp(p, bsp_format=fmt, **spec)
                res = vprofile.profile(str(p), mode='race', race_max_gap=256.0, check_only=True)
                self.assertEqual(res['bsp_format'], fmt)
                chk = res['_check']
                self.assertEqual(chk['mode'], 'race')
                self.assertEqual(chk['spawns_off_floor'], [])
                self.assertEqual(chk['race_problems'], [])
                self.assertEqual(chk['race_teleporter_issues'], [])
                self.assertEqual(chk['trapped'], [])
                self.assertEqual(chk['pockets'], [])
                self.assertEqual(len(chk['race_routes']), 1)
                segs = chk['race_routes'][0]['segments']
                self.assertEqual(segs[0]['via'], 'momentum-gap')
                self.assertEqual(segs[1]['via'], 'walk')

    def test_unprotected_pit_flagged_as_trap_in_vprofile_race_mode(self):
        spec = self._race_course_spec(with_reset=False)
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / 'race_notrap.bsp'
            _write_synthetic_bsp(p, bsp_format='bsp29', **spec)
            res = vprofile.profile(str(p), mode='race', race_max_gap=256.0, check_only=True)
            chk = res['_check']
            self.assertEqual(chk['race_problems'], [])
            self.assertEqual(len(chk['trapped']), 1)
            # Trap sits in the pit x in [384..576], z=0
            _area, tx, _ty, zlo, zhi = chk['trapped'][0]
            self.assertGreaterEqual(tx, 384)
            self.assertLessEqual(tx, 576)
            self.assertEqual((zlo, zhi), (0, 0))

    def test_walled_finish_and_bad_teleporter_flagged(self):
        spec = self._race_course_spec(with_reset=True, wall_finish=True, bad_tele=True)
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / 'race_broken.bsp'
            _write_synthetic_bsp(p, bsp_format='bsp29', **spec)
            res = vprofile.profile(str(p), mode='race', race_max_gap=256.0, check_only=True)
            chk = res['_check']
            self.assertTrue(any('cp1->finish' in m for m in chk['race_problems']))
            self.assertTrue(any('missing destination' in m for m in chk['race_teleporter_issues']))

    def test_rj_bridges_vertical_stage_in_race_mode(self):
        spec = self._race_course_spec(with_reset=True, high_finish_rj=True)
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / 'race_rj.bsp'
            _write_synthetic_bsp(p, bsp_format='bsp29', **spec)
            res_no_rj = vprofile.profile(str(p), mode='race', race_max_gap=256.0, rj=False, check_only=True)
            self.assertEqual(res_no_rj['_check']['race_routes'][0]['segments'][1]['via'], 'unreached')
            res_rj = vprofile.profile(str(p), mode='race', race_max_gap=256.0, rj=True, check_only=True)
            self.assertEqual(res_rj['_check']['race_routes'][0]['segments'][1]['via'], 'rj')
            self.assertEqual(res_rj['_check']['race_problems'], [])

    def test_rj_only_portal_not_flagged_unreachable_with_rj(self):
        with tempfile.TemporaryDirectory() as td:
            # Start floor at z=0 (0..384), high RJ-only ledge at z=160 (384..512) with a portal
            # to an isolated finish room (768..1152) separated by a solid divider wall (512..768).
            p = pathlib.Path(td) / 'rj_portal.bsp'
            _write_synthetic_bsp(
                p, bsp_format='bsp29',
                room=(0.0, 0.0, 0.0, 1152.0, 256.0, 384.0),
                world_boxes=[
                    (384.0, 0.0, 0.0, 512.0, 256.0, 160.0),    # high RJ-only ledge
                    (512.0, 0.0, 0.0, 768.0, 256.0, 384.0),    # solid divider wall
                ],
                spawns=[(96.0, 128.0, 24.0)],
                teleports=[dict(
                    box=(384.0, 0.0, 160.0, 512.0, 256.0, 232.0),
                    target='to_finish',
                    dest=(832.0, 128.0, 24.0),
                )],
                extra_ents=[
                    dict(classname='race_route_start', origin='128 128 24', race_route_name='RjPortal', target='fin'),
                    dict(classname='race_route_marker', origin='1024 128 24', targetname='fin'),
                ],
            )
            res_no_rj = vprofile.profile(str(p), mode='race', race_max_gap=256.0, rj=False, check_only=True)
            self.assertEqual(res_no_rj['_check']['race_routes'][0]['segments'][0]['via'], 'unreached')
            self.assertTrue(
                any('source trigger is unreachable' in m for m in res_no_rj['_check']['race_teleporter_issues'])
            )

            res_rj = vprofile.profile(str(p), mode='race', race_max_gap=256.0, rj=True, check_only=True)
            chk_rj = res_rj['_check']
            self.assertEqual(chk_rj['race_routes'][0]['segments'][0]['via'], 'rj')
            self.assertEqual(chk_rj['race_problems'], [])
            self.assertEqual(chk_rj['race_teleporter_issues'], [])
            self.assertEqual(chk_rj['trapped'], [])

    def test_external_ktx_route_file_auto_discovered(self):
        spec = self._race_course_spec(with_reset=True, embed_route=False)
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / 'race_ext.bsp'
            rpath = pathlib.Path(td) / 'race_ext.route'
            _write_synthetic_bsp(p, bsp_format='bsp29', **spec)
            rpath.write_text(
                'race_route_add_start\n'
                '    race_add_route_node 128 128 152 0 0\n'
                '    race_add_route_node 928 128 24 0 0\n'
                '    race_add_route_node 1248 128 24 0 0\n'
                '    race_set_route_name "External KTX" "start->cp1->fin"\n'
                '    race_set_route_timeout 40\n'
                '    race_set_route_weapon_mode raceWeaponNo\n'
                '    race_set_route_falsestart_mode raceFalseStartNo\n'
                'race_route_add_end\n',
                encoding='utf-8',
            )
            res = vprofile.profile(str(p), mode='race', race_max_gap=256.0, check_only=True)
            chk = res['_check']
            self.assertEqual(len(chk['race_routes']), 1)
            self.assertEqual(chk['race_routes'][0]['name'], 'External KTX')
            self.assertEqual(chk['race_routes'][0]['source'], 'route_file')
            self.assertEqual(chk['race_problems'], [])
            self.assertEqual(chk['trapped'], [])

            # CLI check_report output smoke test
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                vprofile.check_report(res)
            txt = buf.getvalue()
            self.assertIn("ROUTE 'External KTX'", txt)
            self.assertIn('race course checks clear', txt)

    def test_shallow_wide_reset_pit_cannot_be_walked_across_in_vprofile(self):
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / 'wide_shallow_reset.bsp'
            # 640u-wide pit (384..1024), only 32u deep (floor 32 vs deck 64), fully covered by reset_zone
            _write_synthetic_bsp(
                p, bsp_format='bsp29',
                room=(0.0, 0.0, 32.0, 1408.0, 256.0, 320.0),
                world_boxes=[
                    (0.0, 0.0, 32.0, 384.0, 256.0, 64.0),
                    (1024.0, 0.0, 32.0, 1408.0, 256.0, 64.0),
                ],
                spawns=[(96.0, 128.0, 88.0)],
                teleports=[dict(
                    box=(384.0, 0.0, 32.0, 1024.0, 256.0, 80.0),
                    target='reset_start',
                    dest=(128.0, 128.0, 88.0),
                    race_flags=1,
                )],
                extra_ents=[
                    dict(classname='race_route_start', origin='128 128 88', race_route_name='WidePit', target='fin'),
                    dict(classname='race_route_marker', origin='1216 128 88', targetname='fin'),
                ],
            )
            res = vprofile.profile(str(p), mode='race', race_max_gap=256.0, check_only=True)
            chk = res['_check']
            self.assertEqual(chk['race_routes'][0]['segments'][0]['via'], 'unreached')
            self.assertTrue(any('start->finish' in m for m in chk['race_problems']))
            # Even with --rj, touching the reset zone teleports you before you can RJ out
            res_rj = vprofile.profile(str(p), mode='race', race_max_gap=256.0, rj=True, check_only=True)
            self.assertEqual(res_rj['_check']['race_routes'][0]['segments'][0]['via'], 'unreached')

    def test_reset_zone_over_lava_and_elevated_over_dry_pit_in_vprofile(self):
        with tempfile.TemporaryDirectory() as td:
            # 1) Lava pit (x=384..576, z=0..32) covered by reset_zone (z=0..48)
            p_lava = pathlib.Path(td) / 'lava_reset.bsp'
            spec = self._race_course_spec(with_reset=True)
            _write_synthetic_bsp(
                p_lava, bsp_format='bsp29',
                lava_boxes=[(384.0, 0.0, 0.0, 576.0, 256.0, 32.0)],
                **spec,
            )
            res_lava = vprofile.profile(str(p_lava), mode='race', race_max_gap=256.0, check_only=True)
            chk_lava = res_lava['_check']
            self.assertEqual(chk_lava['race_problems'], [])
            self.assertEqual(chk_lava['race_teleporter_issues'], [])
            self.assertEqual(chk_lava['trapped'], [])

            # 2) Elevated reset_zone starting 32u above a dry pit floor (z=32..80 over floor z=0)
            p_elev = pathlib.Path(td) / 'elev_reset.bsp'
            spec_elev = self._race_course_spec(with_reset=False)
            spec_elev['teleports'] = [dict(
                box=(384.0, 0.0, 32.0, 576.0, 256.0, 80.0),
                target='reset_start',
                dest=(160.0, 128.0, 152.0),
                race_flags=1,
            )]
            _write_synthetic_bsp(p_elev, bsp_format='bsp29', **spec_elev)
            res_elev = vprofile.profile(str(p_elev), mode='race', race_max_gap=256.0, check_only=True)
            chk_elev = res_elev['_check']
            self.assertEqual(chk_elev['race_problems'], [])
            self.assertEqual(chk_elev['race_teleporter_issues'], [])
            self.assertEqual(chk_elev['trapped'], [])

            # 3) Elevated reset_zone 64u above a 176u-deep dry pit floor (standing in pit does not touch trigger;
            #    verifies drop redirection preserves subsequent walk/jump/gap edges on pit-rim nodes)
            p_high = pathlib.Path(td) / 'elev64_pit240.bsp'
            _write_synthetic_bsp(
                p_high, bsp_format='bsp29',
                room=(0.0, 0.0, 0.0, 1024.0, 256.0, 448.0),
                world_boxes=[
                    (0.0, 0.0, 0.0, 384.0, 256.0, 176.0),
                    (624.0, 0.0, 0.0, 1024.0, 256.0, 176.0),
                ],
                spawns=[(96.0, 128.0, 200.0)],
                teleports=[dict(
                    box=(384.0, 0.0, 64.0, 624.0, 256.0, 112.0),
                    target='reset_start',
                    dest=(128.0, 128.0, 200.0),
                    race_flags=1,
                )],
                extra_ents=[
                    dict(classname='race_route_start', origin='128 128 200', race_route_name='HighElev', target='fin'),
                    dict(classname='race_route_marker', origin='832 128 200', targetname='fin'),
                ],
            )
            res_high = vprofile.profile(str(p_high), mode='race', race_max_gap=256.0, check_only=True)
            chk_high = res_high['_check']
            self.assertEqual(chk_high['race_routes'][0]['segments'][0]['via'], 'momentum-gap')
            self.assertEqual(chk_high['race_problems'], [])
            self.assertEqual(chk_high['race_teleporter_issues'], [])
            self.assertEqual(chk_high['trapped'], [])

            # 4) Negative control: trigger walled off from the course is still flagged unreachable
            p_sealed = pathlib.Path(td) / 'sealed_tele.bsp'
            spec_sealed = self._race_course_spec(with_reset=True, wall_finish=True)
            spec_sealed['teleports'].append(dict(
                box=(1184.0, 64.0, 0.0, 1248.0, 128.0, 48.0),
                target='sealed_back',
                dest=(160.0, 128.0, 152.0),
            ))
            # Remove embedded route so finish room behind wall is not seeded by route nodes
            spec_sealed['extra_ents'] = []
            _write_synthetic_bsp(p_sealed, bsp_format='bsp29', **spec_sealed)
            res_sealed = vprofile.profile(str(p_sealed), mode='race', race_max_gap=256.0, check_only=True)
            self.assertTrue(
                any('source trigger is unreachable' in m for m in res_sealed['_check']['race_teleporter_issues'])
            )

    def test_race_max_gap_256_passes_over_64u_deep_pit_and_rejects_oversized_gap(self):
        with tempfile.TemporaryDirectory() as td:
            # 256u-wide, 64u-deep pit (previously broke early on F[m] == f - 64)
            p_ok = pathlib.Path(td) / 'gap256_d64.bsp'
            _write_synthetic_bsp(
                p_ok, bsp_format='bsp29',
                room=(0.0, 0.0, 0.0, 1024.0, 256.0, 320.0),
                world_boxes=[
                    (0.0, 0.0, 0.0, 384.0, 256.0, 64.0),
                    (640.0, 0.0, 0.0, 1024.0, 256.0, 64.0),
                ],
                spawns=[(96.0, 128.0, 88.0)],
                teleports=[dict(
                    box=(384.0, 0.0, 0.0, 640.0, 256.0, 48.0),
                    target='reset_start',
                    dest=(128.0, 128.0, 88.0),
                )],
                extra_ents=[
                    dict(classname='race_route_start', origin='128 128 88', race_route_name='Gap256', target='fin'),
                    dict(classname='race_route_marker', origin='832 128 88', targetname='fin'),
                ],
            )
            res_ok = vprofile.profile(str(p_ok), mode='race', race_max_gap=256.0, check_only=True)
            self.assertEqual(res_ok['_check']['race_routes'][0]['segments'][0]['via'], 'momentum-gap')
            self.assertEqual(res_ok['_check']['race_problems'], [])
            self.assertEqual(res_ok['_check']['trapped'], [])

            # 272u and 288u pits exceed --race-max-gap 256 in vprofile too (matching check.py)
            for pit_w in (272, 288):
                p_far = pathlib.Path(td) / f'gap{pit_w}_d64.bsp'
                _write_synthetic_bsp(
                    p_far, bsp_format='bsp29',
                    room=(0.0, 0.0, 0.0, float(pit_w + 768), 256.0, 320.0),
                    world_boxes=[
                        (0.0, 0.0, 0.0, 384.0, 256.0, 64.0),
                        (float(384 + pit_w), 0.0, 0.0, float(pit_w + 768), 256.0, 64.0),
                    ],
                    spawns=[(96.0, 128.0, 88.0)],
                    teleports=[dict(
                        box=(384.0, 0.0, 0.0, float(384 + pit_w), 256.0, 48.0),
                        target='reset_start',
                        dest=(128.0, 128.0, 88.0),
                    )],
                    extra_ents=[
                        dict(classname='race_route_start', origin='128 128 88', race_route_name=f'Gap{pit_w}', target='fin'),
                        dict(classname='race_route_marker', origin=f'{384 + pit_w + 192} 128 88', targetname='fin'),
                    ],
                )
                res_far = vprofile.profile(str(p_far), mode='race', race_max_gap=256.0, check_only=True)
                self.assertEqual(
                    res_far['_check']['race_routes'][0]['segments'][0]['via'],
                    'unreached',
                    f'pit_w={pit_w}',
                )

    def test_midair_reset_triggers_block_gap_jumps_in_vprofile(self):
        with tempfile.TemporaryDirectory() as td:
            # 1) 192u pit (384..576) with floor-to-ceiling trigger across middle 96u (432..528)
            p_mid = pathlib.Path(td) / 'mid_curtain.bsp'
            _write_synthetic_bsp(
                p_mid, bsp_format='bsp29',
                room=(0.0, 0.0, 0.0, 960.0, 256.0, 320.0),
                world_boxes=[
                    (0.0, 0.0, 0.0, 384.0, 256.0, 64.0),
                    (576.0, 0.0, 0.0, 960.0, 256.0, 64.0),
                ],
                spawns=[(96.0, 128.0, 88.0)],
                teleports=[dict(
                    box=(432.0, 0.0, 0.0, 528.0, 256.0, 320.0),
                    target='reset_start',
                    dest=(128.0, 128.0, 88.0),
                )],
                extra_ents=[
                    dict(classname='race_route_start', origin='128 128 88', race_route_name='MidCurtain', target='fin'),
                    dict(classname='race_route_marker', origin='768 128 88', targetname='fin'),
                ],
            )
            res_mid = vprofile.profile(str(p_mid), mode='race', race_max_gap=256.0, check_only=True)
            self.assertEqual(res_mid['_check']['race_routes'][0]['segments'][0]['via'], 'unreached')
            # --rj must also refuse rocket jumps flying through the floor-to-ceiling reset trigger
            res_mid_rj = vprofile.profile(str(p_mid), mode='race', race_max_gap=256.0, rj=True, check_only=True)
            self.assertEqual(res_mid_rj['_check']['race_routes'][0]['segments'][0]['via'], 'unreached')
            self.assertTrue(any('start->finish' in m for m in res_mid_rj['_check']['race_problems']))

            # 2) 192u pit with full-pit trigger too tall to jump over (z=0..128 -> 64u above deck z=64)
            p_tall = pathlib.Path(td) / 'tall_pit.bsp'
            _write_synthetic_bsp(
                p_tall, bsp_format='bsp29',
                room=(0.0, 0.0, 0.0, 960.0, 256.0, 320.0),
                world_boxes=[
                    (0.0, 0.0, 0.0, 384.0, 256.0, 64.0),
                    (576.0, 0.0, 0.0, 960.0, 256.0, 64.0),
                ],
                spawns=[(96.0, 128.0, 88.0)],
                teleports=[dict(
                    box=(384.0, 0.0, 0.0, 576.0, 256.0, 128.0),
                    target='reset_start',
                    dest=(128.0, 128.0, 88.0),
                )],
                extra_ents=[
                    dict(classname='race_route_start', origin='128 128 88', race_route_name='TallPit', target='fin'),
                    dict(classname='race_route_marker', origin='768 128 88', targetname='fin'),
                ],
            )
            res_tall = vprofile.profile(str(p_tall), mode='race', race_max_gap=256.0, check_only=True)
            self.assertEqual(res_tall['_check']['race_routes'][0]['segments'][0]['via'], 'unreached')

    def test_slightly_raised_reset_trigger_over_128u_pit_is_jumpable_in_vprofile(self):
        with tempfile.TemporaryDirectory() as td:
            # 128u pit (384..512), 32u deep (floor 32 vs deck 64) with default reset_zone height=48 (rises 16u above deck)
            p_ok = pathlib.Path(td) / 'lip16_gap128.bsp'
            _write_synthetic_bsp(
                p_ok, bsp_format='bsp29',
                room=(0.0, 0.0, 32.0, 896.0, 256.0, 256.0),
                world_boxes=[
                    (0.0, 0.0, 32.0, 384.0, 256.0, 64.0),
                    (512.0, 0.0, 32.0, 896.0, 256.0, 64.0),
                ],
                spawns=[(96.0, 128.0, 88.0)],
                teleports=[dict(
                    box=(384.0, 0.0, 32.0, 512.0, 256.0, 80.0),
                    target='reset_start',
                    dest=(128.0, 128.0, 88.0),
                )],
                extra_ents=[
                    dict(classname='race_route_start', origin='128 128 88', race_route_name='Lip16', target='fin'),
                    dict(classname='race_route_marker', origin='704 128 88', targetname='fin'),
                ],
            )
            res_ok = vprofile.profile(str(p_ok), mode='race', race_max_gap=256.0, check_only=True)
            chk_ok = res_ok['_check']
            self.assertEqual(chk_ok['race_routes'][0]['segments'][0]['via'], 'momentum-gap')
            self.assertEqual(chk_ok['race_problems'], [])
            self.assertEqual(chk_ok['trapped'], [])

            # Negative control: trigger rising 48u above deck (z=32..112) cannot be cleared by a 45.6u jump
            p_hi = pathlib.Path(td) / 'lip48_gap128.bsp'
            _write_synthetic_bsp(
                p_hi, bsp_format='bsp29',
                room=(0.0, 0.0, 32.0, 896.0, 256.0, 256.0),
                world_boxes=[
                    (0.0, 0.0, 32.0, 384.0, 256.0, 64.0),
                    (512.0, 0.0, 32.0, 896.0, 256.0, 64.0),
                ],
                spawns=[(96.0, 128.0, 88.0)],
                teleports=[dict(
                    box=(384.0, 0.0, 32.0, 512.0, 256.0, 112.0),
                    target='reset_start',
                    dest=(128.0, 128.0, 88.0),
                )],
                extra_ents=[
                    dict(classname='race_route_start', origin='128 128 88', race_route_name='Lip48', target='fin'),
                    dict(classname='race_route_marker', origin='704 128 88', targetname='fin'),
                ],
            )
            res_hi = vprofile.profile(str(p_hi), mode='race', race_max_gap=256.0, check_only=True)
            self.assertEqual(res_hi['_check']['race_routes'][0]['segments'][0]['via'], 'unreached')

            # Negative control: 16u lip under a 72u ceiling (z=136 -> headroom 72u above deck 64) blocks clearing it
            p_lowceil = pathlib.Path(td) / 'lip16_lowceil.bsp'
            _write_synthetic_bsp(
                p_lowceil, bsp_format='bsp29',
                room=(0.0, 0.0, 32.0, 896.0, 256.0, 136.0),
                world_boxes=[
                    (0.0, 0.0, 32.0, 384.0, 256.0, 64.0),
                    (512.0, 0.0, 32.0, 896.0, 256.0, 64.0),
                ],
                spawns=[(96.0, 128.0, 88.0)],
                teleports=[dict(
                    box=(384.0, 0.0, 32.0, 512.0, 256.0, 80.0),
                    target='reset_start',
                    dest=(128.0, 128.0, 88.0),
                )],
                extra_ents=[
                    dict(classname='race_route_start', origin='128 128 88', race_route_name='LipLowCeil', target='fin'),
                    dict(classname='race_route_marker', origin='704 128 88', targetname='fin'),
                ],
            )
            res_lc = vprofile.profile(str(p_lowceil), mode='race', race_max_gap=256.0, check_only=True)
            self.assertEqual(res_lc['_check']['race_routes'][0]['segments'][0]['via'], 'unreached')

    def test_gap_jump_can_land_directly_in_portal_teleporter(self):
        with tempfile.TemporaryDirectory() as td:
            # 192u pit (384..576) onto a 64u landing platform (576..640) fully covered by a portal
            # teleporter to an isolated finish room (896..1280).
            p = pathlib.Path(td) / 'jump_into_portal.bsp'
            _write_synthetic_bsp(
                p, bsp_format='bsp29',
                room=(0.0, 0.0, 0.0, 1280.0, 256.0, 320.0),
                world_boxes=[
                    (0.0, 0.0, 0.0, 384.0, 256.0, 64.0),       # start runway
                    (576.0, 0.0, 0.0, 640.0, 256.0, 64.0),     # 64u portal landing platform
                    (640.0, 0.0, 0.0, 896.0, 256.0, 320.0),    # solid divider wall
                    (896.0, 0.0, 0.0, 1280.0, 256.0, 64.0),    # finish room
                ],
                spawns=[(96.0, 128.0, 88.0)],
                teleports=[
                    dict(
                        box=(384.0, 0.0, 0.0, 576.0, 256.0, 48.0),
                        target='reset_start',
                        dest=(128.0, 128.0, 88.0),
                        race_flags=1,
                    ),
                    dict(
                        box=(576.0, 0.0, 64.0, 640.0, 256.0, 136.0),
                        target='to_finish',
                        dest=(960.0, 128.0, 88.0),
                    ),
                ],
                extra_ents=[
                    dict(classname='race_route_start', origin='128 128 88', race_route_name='PortalLand', target='fin'),
                    dict(classname='race_route_marker', origin='1152 128 88', targetname='fin'),
                ],
            )
            res = vprofile.profile(str(p), mode='race', race_max_gap=256.0, check_only=True)
            chk = res['_check']
            self.assertEqual(chk['race_routes'][0]['segments'][0]['via'], 'momentum-gap')
            self.assertEqual(chk['race_problems'], [])
            self.assertEqual(chk['race_teleporter_issues'], [])
            self.assertEqual(chk['trapped'], [])

            # Portal trigger extending 16u, 32u, or 64u past the platform edge over the pit
            for overhang in (16.0, 32.0, 64.0):
                p_ov = pathlib.Path(td) / f'jump_into_portal_ov{int(overhang)}.bsp'
                _write_synthetic_bsp(
                    p_ov, bsp_format='bsp29',
                    room=(0.0, 0.0, 0.0, 1280.0, 256.0, 320.0),
                    world_boxes=[
                        (0.0, 0.0, 0.0, 384.0, 256.0, 64.0),
                        (576.0, 0.0, 0.0, 640.0, 256.0, 64.0),
                        (640.0, 0.0, 0.0, 896.0, 256.0, 320.0),
                        (896.0, 0.0, 0.0, 1280.0, 256.0, 64.0),
                    ],
                    spawns=[(96.0, 128.0, 88.0)],
                    teleports=[
                        dict(
                            box=(384.0, 0.0, 0.0, 576.0, 256.0, 48.0),
                            target='reset_start',
                            dest=(128.0, 128.0, 88.0),
                            race_flags=1,
                        ),
                        dict(
                            box=(576.0 - overhang, 0.0, 64.0, 640.0, 256.0, 136.0),
                            target='to_finish',
                            dest=(960.0, 128.0, 88.0),
                        ),
                    ],
                    extra_ents=[
                        dict(classname='race_route_start', origin='128 128 88', race_route_name=f'PortalOv{int(overhang)}', target='fin'),
                        dict(classname='race_route_marker', origin='1152 128 88', targetname='fin'),
                    ],
                )
                res_ov = vprofile.profile(str(p_ov), mode='race', race_max_gap=256.0, check_only=True)
                chk_ov = res_ov['_check']
                # A 64u overhang reduces the 192u pit's open gap to 128u, within vprofile's
                # normal walk-jump ('gap') reach; 16u/32u overhangs still require a momentum gap.
                expected_via = 'walk' if overhang == 64.0 else 'momentum-gap'
                self.assertEqual(
                    chk_ov['race_routes'][0]['segments'][0]['via'],
                    expected_via,
                    f'overhang={overhang}',
                )
                self.assertEqual(chk_ov['race_problems'], [], f'overhang={overhang}')
                self.assertEqual(chk_ov['race_teleporter_issues'], [], f'overhang={overhang}')
                self.assertEqual(chk_ov['trapped'], [], f'overhang={overhang}')

    def test_reset_trigger_blocks_jump_into_portal_in_vprofile(self):
        with tempfile.TemporaryDirectory() as td:
            cases = [
                # 192u pit filled floor-to-ceiling by reset trigger, portal at far edge
                ('floor_to_ceil', (384.0, 0.0, 0.0, 576.0, 256.0, 320.0), (576.0, 0.0, 64.0, 640.0, 256.0, 136.0)),
                # 192u pit with reset trigger rising 80u above deck (z=144), portal at far edge
                ('tall80', (384.0, 0.0, 0.0, 576.0, 256.0, 144.0), (576.0, 0.0, 64.0, 640.0, 256.0, 136.0)),
                # Floor-to-ceiling reset trigger extending 16u onto portal platform
                ('ext16', (384.0, 0.0, 0.0, 592.0, 256.0, 320.0), (576.0, 0.0, 64.0, 640.0, 256.0, 136.0)),
                # Simultaneous floor-to-ceiling reset curtain + 64u overhanging portal
                ('simul_curtain', (512.0, 0.0, 0.0, 576.0, 256.0, 320.0), (512.0, 0.0, 64.0, 640.0, 256.0, 136.0)),
            ]
            for label, reset_box, portal_box in cases:
                p = pathlib.Path(td) / f'reset_blocks_portal_{label}.bsp'
                _write_synthetic_bsp(
                    p, bsp_format='bsp29',
                    room=(0.0, 0.0, 0.0, 1280.0, 256.0, 320.0),
                    world_boxes=[
                        (0.0, 0.0, 0.0, 384.0, 256.0, 64.0),
                        (576.0, 0.0, 0.0, 640.0, 256.0, 64.0),
                        (640.0, 0.0, 0.0, 896.0, 256.0, 320.0),
                        (896.0, 0.0, 0.0, 1280.0, 256.0, 64.0),
                    ],
                    spawns=[(96.0, 128.0, 88.0)],
                    teleports=[
                        dict(
                            box=reset_box,
                            target='reset_start',
                            dest=(128.0, 128.0, 88.0),
                            race_flags=1,
                        ),
                        dict(
                            box=portal_box,
                            target='to_finish',
                            dest=(960.0, 128.0, 88.0),
                        ),
                    ],
                    extra_ents=[
                        dict(classname='race_route_start', origin='128 128 88', race_route_name=f'Blk_{label}', target='fin'),
                        dict(classname='race_route_marker', origin='1152 128 88', targetname='fin'),
                    ],
                )
                res = vprofile.profile(str(p), mode='race', race_max_gap=256.0, check_only=True)
                self.assertEqual(
                    res['_check']['race_routes'][0]['segments'][0]['via'],
                    'unreached',
                    f'case={label}',
                )

    def test_rj_cannot_pass_through_reset_trigger_into_high_portal_in_vprofile(self):
        with tempfile.TemporaryDirectory() as td:
            # 128u pit (384..512) onto a +64u RJ-only portal ledge (512..576, z=128) leading
            # to an isolated finish room (832..1216). Floor-to-ceiling reset in the pit must
            # block --rj even though the reset's 16u hull-1 expansion touches the portal ledge.
            p_blk = pathlib.Path(td) / 'rj_reset_blocks_high_portal.bsp'
            _write_synthetic_bsp(
                p_blk, bsp_format='bsp29',
                room=(0.0, 0.0, 0.0, 1216.0, 256.0, 384.0),
                world_boxes=[
                    (0.0, 0.0, 0.0, 384.0, 256.0, 64.0),
                    (512.0, 0.0, 0.0, 576.0, 256.0, 128.0),
                    (576.0, 0.0, 0.0, 832.0, 256.0, 384.0),
                    (832.0, 0.0, 0.0, 1216.0, 256.0, 64.0),
                ],
                spawns=[(96.0, 128.0, 88.0)],
                teleports=[
                    dict(
                        box=(384.0, 0.0, 0.0, 512.0, 256.0, 384.0),
                        target='reset_start',
                        dest=(128.0, 128.0, 88.0),
                        race_flags=1,
                    ),
                    dict(
                        box=(512.0, 0.0, 128.0, 576.0, 256.0, 200.0),
                        target='to_finish',
                        dest=(896.0, 128.0, 88.0),
                    ),
                ],
                extra_ents=[
                    dict(classname='race_route_start', origin='128 128 88', race_route_name='RjBlk', target='fin'),
                    dict(classname='race_route_marker', origin='1088 128 88', targetname='fin'),
                ],
            )
            res_blk = vprofile.profile(str(p_blk), mode='race', race_max_gap=256.0, rj=True, check_only=True)
            self.assertEqual(res_blk['_check']['race_routes'][0]['segments'][0]['via'], 'unreached')

            # Positive control: low pit reset (z=0..48) leaves the RJ arc into the high portal clear
            p_ok = pathlib.Path(td) / 'rj_low_reset_high_portal.bsp'
            _write_synthetic_bsp(
                p_ok, bsp_format='bsp29',
                room=(0.0, 0.0, 0.0, 1216.0, 256.0, 384.0),
                world_boxes=[
                    (0.0, 0.0, 0.0, 384.0, 256.0, 64.0),
                    (512.0, 0.0, 0.0, 576.0, 256.0, 128.0),
                    (576.0, 0.0, 0.0, 832.0, 256.0, 384.0),
                    (832.0, 0.0, 0.0, 1216.0, 256.0, 64.0),
                ],
                spawns=[(96.0, 128.0, 88.0)],
                teleports=[
                    dict(
                        box=(384.0, 0.0, 0.0, 512.0, 256.0, 48.0),
                        target='reset_start',
                        dest=(128.0, 128.0, 88.0),
                        race_flags=1,
                    ),
                    dict(
                        box=(512.0, 0.0, 128.0, 576.0, 256.0, 200.0),
                        target='to_finish',
                        dest=(896.0, 128.0, 88.0),
                    ),
                ],
                extra_ents=[
                    dict(classname='race_route_start', origin='128 128 88', race_route_name='RjOk', target='fin'),
                    dict(classname='race_route_marker', origin='1088 128 88', targetname='fin'),
                ],
            )
            res_ok = vprofile.profile(str(p_ok), mode='race', race_max_gap=256.0, rj=True, check_only=True)
            chk_ok = res_ok['_check']
            self.assertEqual(chk_ok['race_routes'][0]['segments'][0]['via'], 'rj')
            self.assertEqual(chk_ok['race_problems'], [])
            self.assertEqual(chk_ok['race_teleporter_issues'], [])
            self.assertEqual(chk_ok['trapped'], [])

    def test_upper_deck_teleporter_does_not_block_jump_below_in_vprofile(self):
        with tempfile.TemporaryDirectory() as td:
            # 192u pit (384..576) on lower deck (z=64) under both 160u and 96u ceilings,
            # with a solid ceiling slab and a teleporter across the upper deck above the pit.
            for ceil_h in (160.0, 96.0):
                ceil_z = 64.0 + ceil_h
                upper_z = ceil_z + 32.0
                p = pathlib.Path(td) / f'upper_tele_c{int(ceil_h)}.bsp'
                _write_synthetic_bsp(
                    p, bsp_format='bsp29',
                    room=(0.0, 0.0, 0.0, 960.0, 256.0, upper_z + 192.0),
                    world_boxes=[
                        (0.0, 0.0, 0.0, 384.0, 256.0, 64.0),
                        (576.0, 0.0, 0.0, 960.0, 256.0, 64.0),
                        (0.0, 0.0, ceil_z, 960.0, 256.0, upper_z),  # ceiling slab / upper deck floor
                    ],
                    spawns=[(96.0, 128.0, 88.0)],
                    teleports=[
                        dict(
                            box=(384.0, 0.0, 0.0, 576.0, 256.0, 48.0),
                            target='reset_start',
                            dest=(128.0, 128.0, 88.0),
                            race_flags=1,
                        ),
                        dict(
                            box=(384.0, 0.0, upper_z, 576.0, 256.0, upper_z + 72.0),
                            target='upper_tele',
                            dest=(128.0, 128.0, upper_z + 24.0),
                        ),
                    ],
                    extra_ents=[
                        dict(classname='race_route_start', origin='128 128 88', race_route_name=f'Ceil{int(ceil_h)}', target='fin'),
                        dict(classname='race_route_marker', origin='768 128 88', targetname='fin'),
                    ],
                )
                res = vprofile.profile(str(p), mode='race', race_max_gap=256.0, check_only=True)
                chk = res['_check']
                self.assertEqual(
                    chk['race_routes'][0]['segments'][0]['via'],
                    'momentum-gap',
                    f'ceil_h={ceil_h}',
                )
                self.assertEqual(chk['trapped'], [], f'ceil_h={ceil_h}')

    def test_16u_deep_deck_level_reset_pit_is_jumpable_in_vprofile(self):
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / 'shallow16_gap128.bsp'
            _write_synthetic_bsp(
                p, bsp_format='bsp29',
                room=(0.0, 0.0, 48.0, 896.0, 256.0, 256.0),
                world_boxes=[
                    (0.0, 0.0, 48.0, 384.0, 256.0, 64.0),
                    (512.0, 0.0, 48.0, 896.0, 256.0, 64.0),
                ],
                spawns=[(96.0, 128.0, 88.0)],
                teleports=[dict(
                    box=(384.0, 0.0, 48.0, 512.0, 256.0, 64.0),
                    target='reset_start',
                    dest=(128.0, 128.0, 88.0),
                    race_flags=1,
                )],
                extra_ents=[
                    dict(classname='race_route_start', origin='128 128 88', race_route_name='Shallow16', target='fin'),
                    dict(classname='race_route_marker', origin='704 128 88', targetname='fin'),
                ],
            )
            res = vprofile.profile(str(p), mode='race', race_max_gap=256.0, check_only=True)
            chk = res['_check']
            self.assertEqual(chk['race_routes'][0]['segments'][0]['via'], 'walk')
            self.assertEqual(chk['race_problems'], [])
            self.assertEqual(chk['trapped'], [])

    def test_reset_trigger_above_floor_portal_blocks_drop_and_descending_jump_in_vprofile(self):
        with tempfile.TemporaryDirectory() as td:
            cases = [
                ('mid_shaft_reset', 0.0, (384.0, 0.0, 0.0, 576.0, 256.0, 48.0), (384.0, 0.0, 96.0, 576.0, 256.0, 144.0)),
                ('flush_deck_reset', 0.0, (384.0, 0.0, 0.0, 576.0, 256.0, 192.0), (384.0, 0.0, 192.0, 576.0, 256.0, 240.0)),
                ('shallow_gap_reset', 128.0, (384.0, 0.0, 128.0, 576.0, 256.0, 152.0), (384.0, 0.0, 152.0, 576.0, 256.0, 176.0)),
            ]
            for label, pit_floor, portal_box, reset_box in cases:
                p = pathlib.Path(td) / f'drop_blk_{label}.bsp'
                wboxes = [
                    (0.0, 0.0, 0.0, 384.0, 256.0, 192.0),
                    (576.0, 0.0, 0.0, 832.0, 256.0, 384.0),
                    (832.0, 0.0, 0.0, 1216.0, 256.0, 192.0),
                ]
                if pit_floor > 0.0:
                    wboxes.append((384.0, 0.0, 0.0, 576.0, 256.0, pit_floor))
                _write_synthetic_bsp(
                    p, bsp_format='bsp29',
                    room=(0.0, 0.0, 0.0, 1216.0, 256.0, 384.0),
                    world_boxes=wboxes,
                    spawns=[(96.0, 128.0, 216.0)],
                    teleports=[
                        dict(
                            box=reset_box,
                            target='reset_start',
                            dest=(128.0, 128.0, 216.0),
                            race_flags=1,
                        ),
                        dict(
                            box=portal_box,
                            target='to_finish',
                            dest=(896.0, 128.0, 216.0),
                        ),
                    ],
                    extra_ents=[
                        dict(classname='race_route_start', origin='128 128 216', race_route_name=f'DropBlk_{label}', target='fin'),
                        dict(classname='race_route_marker', origin='1088 128 216', targetname='fin'),
                    ],
                )
                res = vprofile.profile(str(p), mode='race', race_max_gap=256.0, check_only=True)
                self.assertEqual(
                    res['_check']['race_routes'][0]['segments'][0]['via'],
                    'unreached',
                    f'case={label}',
                )

            # Positive control: floor portal without a reset above it passes via 'walk'
            p_ok = pathlib.Path(td) / 'drop_portal_ok.bsp'
            _write_synthetic_bsp(
                p_ok, bsp_format='bsp29',
                room=(0.0, 0.0, 0.0, 1216.0, 256.0, 384.0),
                world_boxes=[
                    (0.0, 0.0, 0.0, 384.0, 256.0, 192.0),
                    (576.0, 0.0, 0.0, 832.0, 256.0, 384.0),
                    (832.0, 0.0, 0.0, 1216.0, 256.0, 192.0),
                ],
                spawns=[(96.0, 128.0, 216.0)],
                teleports=[dict(
                    box=(384.0, 0.0, 0.0, 576.0, 256.0, 48.0),
                    target='to_finish',
                    dest=(896.0, 128.0, 216.0),
                )],
                extra_ents=[
                    dict(classname='race_route_start', origin='128 128 216', race_route_name='DropOk', target='fin'),
                    dict(classname='race_route_marker', origin='1088 128 216', targetname='fin'),
                ],
            )
            res_ok = vprofile.profile(str(p_ok), mode='race', race_max_gap=256.0, check_only=True)
            chk_ok = res_ok['_check']
            self.assertEqual(chk_ok['race_routes'][0]['segments'][0]['via'], 'walk')
            self.assertEqual(chk_ok['race_problems'], [])
            self.assertEqual(chk_ok['trapped'], [])

            # Overhanging portal above pit floor reset with a reset on the platform behind it passes
            p_ov = pathlib.Path(td) / 'ov_portal_reset_behind.bsp'
            _write_synthetic_bsp(
                p_ov, bsp_format='bsp29',
                room=(0.0, 0.0, 0.0, 1280.0, 256.0, 320.0),
                world_boxes=[
                    (0.0, 0.0, 0.0, 384.0, 256.0, 128.0),
                    (576.0, 0.0, 0.0, 640.0, 256.0, 128.0),
                    (640.0, 0.0, 0.0, 896.0, 256.0, 320.0),
                    (896.0, 0.0, 0.0, 1280.0, 256.0, 128.0),
                ],
                spawns=[(96.0, 128.0, 152.0)],
                teleports=[
                    dict(
                        box=(384.0, 0.0, 0.0, 576.0, 256.0, 48.0),
                        target='reset_start',
                        dest=(128.0, 128.0, 152.0),
                        race_flags=1,
                    ),
                    dict(
                        box=(576.0, 0.0, 128.0, 640.0, 256.0, 176.0),
                        target='reset_start',
                        dest=(128.0, 128.0, 152.0),
                        race_flags=1,
                    ),
                    dict(
                        box=(512.0, 0.0, 128.0, 576.0, 256.0, 192.0),
                        target='to_finish',
                        dest=(960.0, 128.0, 152.0),
                    ),
                ],
                extra_ents=[
                    dict(classname='race_route_start', origin='128 128 152', race_route_name='OvResetBehind', target='fin'),
                    dict(classname='race_route_marker', origin='1152 128 152', targetname='fin'),
                ],
            )
            res_ov = vprofile.profile(str(p_ov), mode='race', race_max_gap=256.0, check_only=True)
            chk_ov = res_ov['_check']
            self.assertEqual(chk_ov['race_routes'][0]['segments'][0]['via'], 'momentum-gap')
            self.assertEqual(chk_ov['trapped'], [])

    def test_reset_curtain_in_front_of_overhanging_portal_blocks_jump_in_vprofile(self):
        with tempfile.TemporaryDirectory() as td:
            # 192u pit (384..576): pit-floor reset, floor-to-ceiling reset curtain sharing the
            # same destination, and an overhanging portal over the last 64u (512..640).
            cases = [
                ('thin_curtain', 48.0, (464.0, 480.0), (128.0, 200.0), True),
                ('wide_curtain', 48.0, (448.0, 496.0), (128.0, 200.0), True),
                ('below_deck_curtain', 48.0, (464.0, 480.0), (64.0, 112.0), True),
                ('raised_floor_pre_curtain', 96.0, (496.0, 512.0), (128.0, 200.0), True),
                ('no_curtain', 48.0, None, (128.0, 200.0), False),
                ('below_deck_no_curtain', 48.0, None, (64.0, 112.0), False),
            ]
            for label, pit_h, curtain_x, (pz0, pz1), blocked in cases:
                p = pathlib.Path(td) / f'{label}.bsp'
                reset = dict(target='reset_start', dest=(128.0, 128.0, 152.0), race_flags=1)
                teleports = [
                    dict(reset, box=(384.0, 0.0, 0.0, 576.0, 256.0, pit_h)),
                    dict(box=(512.0, 0.0, pz0, 640.0, 256.0, pz1), target='to_finish', dest=(960.0, 128.0, 152.0)),
                ]
                if curtain_x is not None:
                    teleports.append(dict(reset, box=(curtain_x[0], 0.0, 0.0, curtain_x[1], 256.0, 384.0)))
                _write_synthetic_bsp(
                    p, bsp_format='bsp29',
                    room=(0.0, 0.0, 0.0, 1280.0, 256.0, 384.0),
                    world_boxes=[
                        (0.0, 0.0, 0.0, 384.0, 256.0, 128.0),
                        (576.0, 0.0, 0.0, 640.0, 256.0, 128.0),
                        (640.0, 0.0, 0.0, 896.0, 256.0, 384.0),
                        (896.0, 0.0, 0.0, 1280.0, 256.0, 128.0),
                    ],
                    spawns=[(96.0, 128.0, 152.0)],
                    teleports=teleports,
                    extra_ents=[
                        dict(classname='race_route_start', origin='128 128 152', race_route_name=label, target='fin'),
                        dict(classname='race_route_marker', origin='1152 128 152', targetname='fin'),
                    ],
                )
                res = vprofile.profile(str(p), mode='race', race_max_gap=256.0, check_only=True)
                via = res['_check']['race_routes'][0]['segments'][0]['via']
                if blocked:
                    self.assertEqual(via, 'unreached', label)
                else:
                    self.assertIn(via, ('walk', 'momentum-gap'), label)

    def test_two_trigger_overhanging_portal_in_vprofile_and_rj(self):
        with tempfile.TemporaryDirectory() as td:
            # 192u pit (384..576) with two separate portal triggers targeting the finish room:
            # one over the pit (512..560, stopping 16u before the platform so hull-1 does not
            # overlap platform nodes) and one on the platform (576..640).
            p = pathlib.Path(td) / 'two_trig_ov.bsp'
            _write_synthetic_bsp(
                p, bsp_format='bsp29',
                room=(0.0, 0.0, 0.0, 1280.0, 256.0, 320.0),
                world_boxes=[
                    (0.0, 0.0, 0.0, 384.0, 256.0, 64.0),
                    (576.0, 0.0, 0.0, 640.0, 256.0, 64.0),
                    (640.0, 0.0, 0.0, 896.0, 256.0, 320.0),
                    (896.0, 0.0, 0.0, 1280.0, 256.0, 64.0),
                ],
                spawns=[(96.0, 128.0, 88.0)],
                teleports=[
                    dict(
                        box=(384.0, 0.0, 0.0, 576.0, 256.0, 48.0),
                        target='reset_start',
                        dest=(128.0, 128.0, 88.0),
                        race_flags=1,
                    ),
                    dict(
                        box=(512.0, 0.0, 64.0, 560.0, 256.0, 136.0),
                        target='to_finish',
                        dest=(960.0, 128.0, 88.0),
                    ),
                    dict(
                        box=(576.0, 0.0, 64.0, 640.0, 256.0, 136.0),
                        target='to_finish',
                        dest=(960.0, 128.0, 88.0),
                    ),
                ],
                extra_ents=[
                    dict(classname='race_route_start', origin='128 128 88', race_route_name='TwoTrigOv', target='fin'),
                    dict(classname='race_route_marker', origin='1152 128 88', targetname='fin'),
                ],
            )
            res = vprofile.profile(str(p), mode='race', race_max_gap=256.0, check_only=True)
            chk = res['_check']
            self.assertIn(chk['race_routes'][0]['segments'][0]['via'], ('walk', 'momentum-gap'))
            self.assertEqual(chk['race_problems'], [])
            self.assertEqual(chk['race_teleporter_issues'], [])
            self.assertEqual(chk['trapped'], [])

            # Two-trigger overhanging portal on an RJ-only +64u ledge (128u pit 384..512):
            # overhang trigger (448..496) stops 16u before the ledge portal (512..576).
            p_rj = pathlib.Path(td) / 'two_trig_ov_rj.bsp'
            _write_synthetic_bsp(
                p_rj, bsp_format='bsp29',
                room=(0.0, 0.0, 0.0, 1216.0, 256.0, 384.0),
                world_boxes=[
                    (0.0, 0.0, 0.0, 384.0, 256.0, 64.0),
                    (512.0, 0.0, 0.0, 576.0, 256.0, 128.0),
                    (576.0, 0.0, 0.0, 832.0, 256.0, 384.0),
                    (832.0, 0.0, 0.0, 1216.0, 256.0, 64.0),
                ],
                spawns=[(96.0, 128.0, 88.0)],
                teleports=[
                    dict(
                        box=(384.0, 0.0, 0.0, 512.0, 256.0, 48.0),
                        target='reset_start',
                        dest=(128.0, 128.0, 88.0),
                        race_flags=1,
                    ),
                    dict(
                        box=(448.0, 0.0, 128.0, 496.0, 256.0, 200.0),
                        target='to_finish',
                        dest=(896.0, 128.0, 88.0),
                    ),
                    dict(
                        box=(512.0, 0.0, 128.0, 576.0, 256.0, 200.0),
                        target='to_finish',
                        dest=(896.0, 128.0, 88.0),
                    ),
                ],
                extra_ents=[
                    dict(classname='race_route_start', origin='128 128 88', race_route_name='TwoTrigRj', target='fin'),
                    dict(classname='race_route_marker', origin='1088 128 88', targetname='fin'),
                ],
            )
            res_rj = vprofile.profile(str(p_rj), mode='race', race_max_gap=256.0, rj=True, check_only=True)
            chk_rj = res_rj['_check']
            self.assertEqual(chk_rj['race_routes'][0]['segments'][0]['via'], 'rj')
            self.assertEqual(chk_rj['race_problems'], [])
            self.assertEqual(chk_rj['trapped'], [])


if __name__ == '__main__':
    unittest.main()
