"""Self-contained synthetic BSP29 tests for func_plat lifts and --rj routing (CDEFG-41).

Run from the repository root:
    python3 -m unittest discover -s tests -v
"""
import importlib.util
import io
import json
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
QMAP_DIR = REPO_ROOT / 'qmap'
if str(QMAP_DIR) not in sys.path:
    sys.path.insert(0, str(QMAP_DIR))

HAS_NUMBA = importlib.util.find_spec('numba') is not None
if HAS_NUMBA:
    import vprofile  # noqa: E402
    import itemprofile  # noqa: E402


def _write_synthetic_bsp(path, *, room=(0.0, 0.0, 0.0, 640.0, 512.0, 384.0),
                         world_boxes=(), world_brushes=(), clip_boxes=(), spawns=(), team_spawns=(),
                         items=(), plats=(), extra_ents=()):
    """Write a self-contained BSP29 with exact hull-0 nodes, hull-1 clipnodes, and optional func_plat submodels.

    world_brushes: optional sequence of convex brushes, each a sequence of outward planes
      (nx, ny, nz, d) where interior points satisfy nx*x + ny*y + nz*z < d (expanded in hull 1
      by |nx|*16 + |ny|*16 + (24 if nz > 0 else 32 if nz < 0 else 0)).
    plats: list of dicts with keys:
      box: (x0, y0, z0, x1, y1, z1) authored raised brush AABB
      height: optional numeric height key (omit if None)
      speed: optional numeric speed key (omit if None)
      with_faces: if True, emit 6 face quads + simulate qbsp +/-1 inset on dmodel mins/maxs
    """
    rx0, ry0, rz0, rx1, ry1, rz1 = room
    planes = []

    def add_plane(nx, ny, nz, d):
        idx = len(planes)
        ptype = 0 if abs(nx) == 1 else (1 if abs(ny) == 1 else (2 if abs(nz) == 1 else 3))
        planes.append((float(nx), float(ny), float(nz), float(d), ptype))
        return idx

    nodes = []
    clipnodes = []

    def _box_bsp(boxes, is_hull0, expand_xy=0.0, expand_z_lo=0.0, expand_z_hi=0.0,
                 outer_empty=True, brushes=()):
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

        def solid_chain(box, fallback_leaf):
            x0, y0, z0, x1, y1, z1 = box
            cur = solid_leaf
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

        def brush_chain(brush_planes, fallback_leaf):
            cur = solid_leaf
            for nx, ny, nz, d in brush_planes:
                ed = float(d)
                if not is_hull0:
                    ed += abs(nx) * expand_xy + abs(ny) * expand_xy
                    if nz > 0.0:
                        ed += nz * expand_z_hi
                    elif nz < 0.0:
                        ed += (-nz) * expand_z_lo
                p = add_plane(nx, ny, nz, ed)
                cur = add_node(p, fallback_leaf, cur)
            return cur

        cur = empty_leaf
        for br in reversed(brushes):
            cur = brush_chain(br, cur)
        for box in reversed(adj_boxes):
            cur = solid_chain(box, cur)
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

    w_h0 = _box_bsp(world_boxes, is_hull0=True, outer_empty=False, brushes=world_brushes)
    w_h1 = _box_bsp(
        tuple(world_boxes) + tuple(clip_boxes),
        is_hull0=False, expand_xy=16.0, expand_z_lo=32.0, expand_z_hi=24.0, outer_empty=False,
        brushes=world_brushes,
    )

    verts = []
    edges = [(0, 0)]  # edge 0 unused in BSP29
    surfedges = []
    faces = []
    texinfos = [((1, 0, 0, 0), (0, 1, 0, 0), 0, 0)]

    def add_box_faces(box):
        x0, y0, z0, x1, y1, z1 = box
        first_face = len(faces)
        base_v = len(verts)
        corners = [
            (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
            (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
        ]
        verts.extend(corners)
        quads = [
            ((0, 0, 1, z1), (4, 5, 6, 7)),
            ((0, 0, 1, z0), (0, 3, 2, 1)),
            ((1, 0, 0, x1), (1, 2, 6, 5)),
            ((1, 0, 0, x0), (0, 4, 7, 3)),
            ((0, 1, 0, y1), (3, 7, 6, 2)),
            ((0, 1, 0, y0), (0, 1, 5, 4)),
        ]
        for (nx, ny, nz, d), q in quads:
            p_idx = add_plane(nx, ny, nz, d)
            fe = len(surfedges)
            for a, b in zip(q, q[1:] + q[:1]):
                ei = len(edges)
                edges.append((base_v + a, base_v + b))
                surfedges.append(ei)
            faces.append((p_idx, 0, fe, 4, 0, (0, 255, 255, 255), -1))
        return first_face, len(faces) - first_face

    models = [
        ((rx0, ry0, rz0), (rx1, ry1, rz1), (0.0, 0.0, 0.0), (w_h0, w_h1, w_h1, 0), 2, 0, 0),
    ]
    ents = ['{\n"classname" "worldspawn"\n}\n']
    for sx, sy, sz in spawns:
        ents.append(f'{{\n"classname" "info_player_deathmatch"\n"origin" "{sx:g} {sy:g} {sz:g}"\n}}\n')
    for team, sx, sy, sz in team_spawns:
        ents.append(f'{{\n"classname" "info_player_team{team}"\n"origin" "{sx:g} {sy:g} {sz:g}"\n}}\n')
    for item in items:
        cl, ix, iy, iz = item[:4]
        sf = item[4] if len(item) > 4 else 0
        body = f'"classname" "{cl}"\n"origin" "{ix:g} {iy:g} {iz:g}"\n'
        if sf:
            body += f'"spawnflags" "{sf}"\n'
        ents.append('{\n' + body + '}\n')
    for plat in plats:
        box = plat['box']
        ph0 = _box_bsp([box], is_hull0=True, outer_empty=True)
        ph1 = _box_bsp([box], is_hull0=False, expand_xy=16.0, expand_z_lo=32.0, expand_z_hi=24.0, outer_empty=True)
        ff, nf = (add_box_faces(box) if plat.get('with_faces') else (0, 0))
        if plat.get('with_faces'):
            mn = (box[0] + 1.0, box[1] + 1.0, box[2] + 1.0)
            mx = (box[3] - 1.0, box[4] - 1.0, box[5] - 1.0)
        else:
            mn = (box[0], box[1], box[2])
            mx = (box[3], box[4], box[5])
        mi = len(models)
        models.append((mn, mx, (0.0, 0.0, 0.0), (ph0, ph1, ph1, 0), 2, ff, nf))
        kv = [f'"classname" "func_plat"', f'"model" "*{mi}"']
        if plat.get('height') is not None:
            kv.append(f'"height" "{plat["height"]:g}"')
        if plat.get('speed') is not None:
            kv.append(f'"speed" "{plat["speed"]:g}"')
        if plat.get('targetname'):
            kv.append(f'"targetname" "{plat["targetname"]}"')
        ents.append('{\n' + '\n'.join(kv) + '\n}\n')
    ents.extend(extra_ents)

    lump_ents = ''.join(ents).encode('latin1') + b'\x00'
    lump_planes = b''.join(struct.pack('<3ffi', *p) for p in planes)
    # 1 dummy miptex so BSP.__init__ texinfo lookup has a valid entry
    lump_miptex = struct.pack('<ii', 1, 8) + b'solid\x00' + b'\x00' * 10
    lump_verts = b''.join(struct.pack('<3f', *v) for v in verts)
    lump_nodes = b''.join(struct.pack('<ihh3h3hHH', p, f, b, 0, 0, 0, 0, 0, 0, 0, 0) for p, f, b in nodes)
    lump_texinfo = b''.join(struct.pack('<4f4fii', *u, *v, mi, fl) for u, v, mi, fl in texinfos)
    lump_faces = b''.join(struct.pack('<HHiHH4Bi', p, s, fe, ne, ti, *st, lo) for p, s, fe, ne, ti, st, lo in faces)
    lump_clipnodes = b''.join(struct.pack('<ihh', p, f, b) for p, f, b in clipnodes)
    lump_leafs = (
        struct.pack('<ii3h3hHH4B', -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        + struct.pack('<ii3h3hHH4B', -2, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    )
    lump_edges = b''.join(struct.pack('<HH', a, b) for a, b in edges)
    lump_surfedges = b''.join(struct.pack('<i', se) for se in surfedges)
    lump_models = b''.join(
        struct.pack('<3f3f3f4iiii', *mn, *mx, *orig, *hn, vl, ff, nf)
        for mn, mx, orig, hn, vl, ff, nf in models
    )

    lumps = [b''] * 15
    lumps[0] = lump_ents
    lumps[1] = lump_planes
    lumps[2] = lump_miptex
    lumps[3] = lump_verts
    lumps[5] = lump_nodes
    lumps[6] = lump_texinfo
    lumps[7] = lump_faces
    lumps[9] = lump_clipnodes
    lumps[10] = lump_leafs
    lumps[12] = lump_edges
    lumps[13] = lump_surfedges
    lumps[14] = lump_models

    header_size = 4 + 15 * 8
    offset = header_size
    directory = []
    body = bytearray()
    for data in lumps:
        directory.append((offset, len(data)))
        body.extend(data)
        pad = (-len(data)) % 4
        if pad:
            body.extend(b'\x00' * pad)
        offset = header_size + len(body)

    header = bytearray(struct.pack('<i', 29))
    for ofs, size in directory:
        header.extend(struct.pack('<ii', ofs, size))
    pathlib.Path(path).write_bytes(bytes(header) + bytes(body))


@unittest.skipUnless(HAS_NUMBA, 'numba required for vprofile/itemprofile routing tests')
class TestFuncPlatRouting(unittest.TestCase):
    def test_explicit_height_plat_connects_upper_deck(self):
        with tempfile.TemporaryDirectory() as tmp:
            no_plat = pathlib.Path(tmp) / 'no_plat.bsp'
            with_plat = pathlib.Path(tmp) / 'with_plat.bsp'
            balcony = (0.0, 0.0, 0.0, 192.0, 512.0, 128.0)
            _write_synthetic_bsp(no_plat, world_boxes=[balcony], spawns=[(448, 256, 24)])
            _write_synthetic_bsp(
                with_plat,
                world_boxes=[balcony],
                spawns=[(448, 256, 24)],
                plats=[dict(box=(192.0, 208.0, 112.0, 288.0, 304.0, 128.0), height=128.0, speed=150.0, with_faces=True)],
            )
            g0 = vprofile.build_floor_graph(str(no_plat))
            g1 = vprofile.build_floor_graph(str(with_plat))
            self.assertEqual(g0['plats'], 0)
            self.assertEqual(g1['plats'], 1)
            # Without lift, z=128 balcony is unreachable; with lift, it is reachable!
            self.assertFalse(any(g0['F'][n] >= 120.0 for n in range(g0['N']) if g0['R'][n]))
            self.assertTrue(any(g1['F'][n] >= 120.0 for n in range(g1['N']) if g1['R'][n]))
            plat_edges = [e for edges in g1['adj'].values() for e in edges if e[2] == 'plat']
            self.assertGreater(len(plat_edges), 0)

    def test_implicit_bbox_travel_and_zero_height_key_match_qw_plats(self):
        with tempfile.TemporaryDirectory() as tmp:
            balcony = (0.0, 0.0, 0.0, 192.0, 512.0, 128.0)
            for label, height_key in (('omitted', None), ('zero', 0.0)):
                with self.subTest(height_key=label):
                    p = pathlib.Path(tmp) / f'plat_{label}.bsp'
                    # Tall brush 0..128 with qbsp +/-1 inset & faces -> size_z=128, travel=120, z_low=8, z_top=128
                    _write_synthetic_bsp(
                        p,
                        world_boxes=[balcony],
                        spawns=[(448, 256, 24)],
                        plats=[dict(box=(192.0, 208.0, 0.0, 288.0, 304.0, 128.0), height=height_key, with_faces=True)],
                    )
                    g = vprofile.build_floor_graph(str(p))
                    self.assertEqual(g['plats'], 1)
                    self.assertAlmostEqual(g['plat_specs'][0]['travel'], 120.0)
                    self.assertAlmostEqual(g['plat_specs'][0]['z_low'], 8.0)
                    self.assertAlmostEqual(g['plat_specs'][0]['z_top'], 128.0)
                    self.assertTrue(any(g['F'][n] >= 120.0 for n in range(g['N']) if g['R'][n]))

    def test_plat_speed_scales_ride_cost(self):
        with tempfile.TemporaryDirectory() as tmp:
            balcony = (0.0, 0.0, 0.0, 192.0, 512.0, 128.0)
            slow = pathlib.Path(tmp) / 'slow.bsp'
            fast = pathlib.Path(tmp) / 'fast.bsp'
            for p, spd in ((slow, 150.0), (fast, 300.0)):
                _write_synthetic_bsp(
                    p,
                    world_boxes=[balcony],
                    spawns=[(448, 256, 24)],
                    plats=[dict(box=(192.0, 208.0, 112.0, 288.0, 304.0, 128.0), height=128.0, speed=spd)],
                )
            gs = vprofile.build_floor_graph(str(slow))
            gf = vprofile.build_floor_graph(str(fast))
            min_slow = min(c for edges in gs['adj'].values() for _, c, k in edges if k == 'plat')
            min_fast = min(c for edges in gf['adj'].values() for _, c, k in edges if k == 'plat')
            self.assertAlmostEqual(min_slow - min_fast, 128.0 * 320.0 * (1.0 / 150.0 - 1.0 / 300.0), places=1)

    def test_blocked_plat_shaft_emits_no_climb_edges(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / 'blocked.bsp'
            balcony = (0.0, 0.0, 0.0, 192.0, 512.0, 128.0)
            # Solid ceiling slab slicing right across the lift shaft at z=64..96
            blocker = (192.0, 192.0, 64.0, 320.0, 320.0, 96.0)
            _write_synthetic_bsp(
                p,
                world_boxes=[balcony, blocker],
                spawns=[(448, 256, 24)],
                plats=[dict(box=(192.0, 208.0, 112.0, 288.0, 304.0, 128.0), height=128.0)],
            )
            g = vprofile.build_floor_graph(str(p))
            self.assertEqual(g['plats'], 0)
            self.assertTrue(g['plat_specs'][0]['blocked'])
            self.assertFalse(any(g['F'][n] >= 120.0 for n in range(g['N']) if g['R'][n]))

    def test_targetname_plat_is_triggered_and_emits_no_climb_edges(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / 'triggered.bsp'
            balcony = (0.0, 0.0, 0.0, 192.0, 512.0, 128.0)
            _write_synthetic_bsp(
                p,
                world_boxes=[balcony],
                spawns=[(448, 256, 24)],
                plats=[dict(
                    box=(192.0, 208.0, 112.0, 288.0, 304.0, 128.0),
                    height=128.0, speed=150.0, targetname='lift_btn', with_faces=True,
                )],
            )
            g = vprofile.build_floor_graph(str(p))
            self.assertEqual(g['plats'], 0)
            self.assertEqual(len(g['plat_specs']), 1)
            self.assertTrue(g['plat_specs'][0]['triggered'])
            self.assertEqual(g['plat_specs'][0]['targetname'], 'lift_btn')
            self.assertFalse(g['plat_specs'][0]['blocked'])
            self.assertFalse(any(e[2] == 'plat' for edges in g['adj'].values() for e in edges))
            self.assertFalse(any(g['F'][n] >= 120.0 for n in range(g['N']) if g['R'][n]))


@unittest.skipUnless(HAS_NUMBA, 'numba required for vprofile/itemprofile routing tests')
class TestRocketJumpRoutingAndCounterability(unittest.TestCase):
    def test_rj_respects_ceiling_clearance_and_max_z(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Open balcony at z=128 -> reachable by RJ
            open_bsp = pathlib.Path(tmp) / 'open.bsp'
            _write_synthetic_bsp(
                open_bsp,
                room=(0.0, 0.0, 0.0, 512.0, 512.0, 384.0),
                world_boxes=[(0.0, 0.0, 0.0, 160.0, 512.0, 128.0)],
                spawns=[(384, 256, 24)],
            )
            res_open = vprofile.profile(str(open_bsp), rj=True)
            self.assertGreater(res_open['rj_routing']['rj_edges'], 0)
            self.assertGreater(res_open['rj_routing']['rj_only_floor_area_k'], 0)

            # 2. Ceiling slab at z=96..128 spanning the entire lower room (x=160..512) blocks RJ to z=128
            sealed_bsp = pathlib.Path(tmp) / 'sealed.bsp'
            _write_synthetic_bsp(
                sealed_bsp,
                room=(0.0, 0.0, 0.0, 512.0, 512.0, 384.0),
                world_boxes=[
                    (0.0, 0.0, 0.0, 160.0, 512.0, 128.0),
                    (160.0, 0.0, 96.0, 512.0, 512.0, 128.0),
                ],
                spawns=[(384, 256, 24)],
            )
            res_sealed = vprofile.profile(str(sealed_bsp), rj=True)
            self.assertEqual(res_sealed['rj_routing']['rj_edges'], 0)
            self.assertEqual(res_sealed['rj_routing']['rj_only_floor_area_k'], 0.0)

            # 3. High balcony at z=272 (> default 240u) is blocked at max_z=240, reachable at max_z=280
            high_bsp = pathlib.Path(tmp) / 'high.bsp'
            _write_synthetic_bsp(
                high_bsp,
                room=(0.0, 0.0, 0.0, 512.0, 512.0, 448.0),
                world_boxes=[(0.0, 0.0, 0.0, 160.0, 512.0, 272.0)],
                spawns=[(384, 256, 24)],
            )
            res_240 = vprofile.profile(str(high_bsp), rj=True, rj_max_z=240.0)
            res_280 = vprofile.profile(str(high_bsp), rj=True, rj_max_z=280.0)
            self.assertEqual(res_240['rj_routing']['rj_only_floor_area_k'], 0.0)
            self.assertGreater(res_280['rj_routing']['rj_only_floor_area_k'], 0.0)

    def test_rj_cost_config_switches_between_rj_and_stairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / 'stairs_vs_rj.bsp'
            # Balcony along x=0..160, z=128; stairs along y=0..96 climbing 8 steps of 16u from x=384 to x=160
            boxes = [(0.0, 0.0, 0.0, 160.0, 512.0, 128.0)]
            for step in range(1, 8):
                # step 1 (z=16) at x=352..384 ... step 7 (z=112) at x=160..192
                x1 = 384.0 - (step - 1) * 32.0
                x0 = x1 - 32.0
                boxes.append((x0, 0.0, 0.0, x1, 96.0, step * 16.0))
            _write_synthetic_bsp(
                p,
                room=(0.0, 0.0, 0.0, 512.0, 512.0, 384.0),
                world_boxes=boxes,
                spawns=[(384, 416, 24)],
                items=[
                    ('weapon_rocketlauncher', 256, 416, 8),
                    ('weapon_lightning', 80, 416, 136),
                ],
            )
            # CA mode (0 health, 0 time): RJ straight up at y=416 beats walking all the way to y=48 stairs
            rep_ca = itemprofile.analyze(itemprofile.prepare(p, rj=True, rj_time_cost=0.0, rj_health_cost=0.0))
            pair_ca = next(pr for pr in rep_ca['pairs'] if pr['from_id'] == 'RL1' and pr['to_id'] == 'LG1')
            self.assertGreater(pair_ca['rj']['rj_hops'], 0)
            self.assertGreater(pair_ca['rj']['cost_delta'], 0)

            # Very high health penalty: router prefers walking around the stairs (0 RJ hops)
            rep_pen = itemprofile.analyze(itemprofile.prepare(p, rj=True, rj_health_cost=200.0, rj_health_weight=10.0))
            pair_pen = next(pr for pr in rep_pen['pairs'] if pr['from_id'] == 'RL1' and pr['to_id'] == 'LG1')
            self.assertEqual(pair_pen['rj']['rj_hops'], 0)
            self.assertEqual(pair_pen['rj']['cost_delta'], 0.0)

    def test_high_ground_counterability_and_itemprofile_rj_shortcuts_and_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / 'counterability.bsp'
            # Platform A (west, x=0..160, y=0..384, z=128): walk+rj (stairs at south y=0..64)
            # Platform B (southeast, x=480..640, y=0..192, z=128): RJ-only perch (no stairs,
            # outside horizontal drop-off reach from Platform C at y=384..512, holds RA1)
            # Platform C (north-center, x=240..400, y=384..512, z=384): uncounterable (>240u even from Platform A)
            boxes = [
                (0.0, 0.0, 0.0, 160.0, 384.0, 128.0),
                (480.0, 0.0, 0.0, 640.0, 192.0, 128.0),
                (240.0, 384.0, 0.0, 400.0, 512.0, 384.0),
            ]
            # Stairs up to Platform A at south end y=0..64, climbing from x=384 -> x=160
            for step in range(1, 8):
                x1 = 384.0 - (step - 1) * 32.0
                x0 = x1 - 32.0
                boxes.append((x0, 0.0, 0.0, x1, 64.0, step * 16.0))
            _write_synthetic_bsp(
                p,
                room=(0.0, 0.0, 0.0, 640.0, 512.0, 512.0),
                world_boxes=boxes,
                spawns=[(320, 224, 24), (320, 448, 408)],
                items=[
                    ('weapon_rocketlauncher', 320, 224, 8),
                    ('weapon_lightning', 80, 320, 136),
                    ('item_armorInv', 560, 96, 136),    # RA1 on RJ-only perch
                    ('item_armor2', 320, 128, 8),       # YA1 on lower floor
                ],
            )
            # 1. Default non-RJ mode preserves backward-compatible schema
            base_vp = vprofile.profile(str(p))
            self.assertNotIn('rj_routing', base_vp)
            self.assertNotIn('high_ground_counterability', base_vp)
            base_ip = itemprofile.analyze(itemprofile.prepare(p))
            self.assertNotIn('rj_shortcuts', base_ip)
            self.assertTrue(all('rj' not in pr for pr in base_ip['pairs']))

            # 2. vprofile --rj high-ground counterability classification
            rj_vp = vprofile.profile(str(p), rj=True, rj_health_cost=0.0)
            hgc = rj_vp['high_ground_counterability']
            types_found = {plat['counter_type'] for plat in hgc['platforms']}
            self.assertIn('walk+rj', types_found)
            self.assertIn('rj_only', types_found)
            self.assertIn('none', types_found)
            self.assertGreaterEqual(hgc['walk_counterable'], 1)
            self.assertGreaterEqual(hgc['rj_accelerated'], 1)
            self.assertGreaterEqual(hgc['rj_only'], 1)
            self.assertGreaterEqual(hgc['uncounterable'], 1)
            for plat in hgc['platforms']:
                if plat['counter_type'] == 'walk+rj':
                    self.assertLess(plat['rj_inversion_p50_s'], plat['walk_inversion_p50_s'])
                    self.assertGreater(plat['rj_speedup_s'], 0)
                elif plat['counter_type'] == 'rj_only':
                    self.assertIsNone(plat['walk_inversion_p50_s'])
                    self.assertIsNotNone(plat['rj_inversion_p50_s'])
                elif plat['counter_type'] == 'none':
                    self.assertIsNone(plat['walk_inversion_p50_s'])
                    self.assertIsNone(plat['rj_inversion_p50_s'])

            # 3. itemprofile --rj shortcut deltas, unlocked perch & trio savings
            prep = itemprofile.prepare(p, rj=True, rj_health_cost=40.0, rj_time_cost=0.25)
            rep = itemprofile.analyze(prep)
            self.assertIn('RA1', rep['unresolved_stances'])
            self.assertIn('RA1', rep['rj_shortcuts']['rj_only_items'])
            self.assertEqual(rep['rj_shortcuts']['unresolved_stances_rj'], [])
            ra_item = next(it for it in rep['items'] if it['id'] == 'RA1')
            self.assertTrue(ra_item['rj_projection']['status'].startswith('rj_only_'))

            rl_to_ra = next(pr for pr in rep['pairs'] if pr['from_id'] == 'RL1' and pr['to_id'] == 'RA1')
            self.assertIsNone(rl_to_ra['model_cost'])
            self.assertTrue(rl_to_ra['rj']['unlocked_by_rj'])
            self.assertIsNotNone(rl_to_ra['rj']['model_cost'])
            self.assertGreaterEqual(rl_to_ra['rj']['rj_hops'], 1)
            self.assertEqual(rl_to_ra['rj']['rj_health_cost'], 40.0 * rl_to_ra['rj']['rj_hops'])

            rl_to_lg = next(pr for pr in rep['pairs'] if pr['from_id'] == 'RL1' and pr['to_id'] == 'LG1')
            self.assertGreater(rl_to_lg['rj']['cost_delta'], 0)
            self.assertGreater(rl_to_lg['rj']['time_saved_s'], 0)
            self.assertGreater(rl_to_lg['rj']['cost_reduction_pct'], 0)

            ya_trio = next(g for g in rep['rl_lg_resource_groups'] if 'YA1' in g['ids'])
            self.assertIsNotNone(ya_trio['rj_minimum_visit_cost'])
            self.assertLessEqual(ya_trio['rj_minimum_visit_cost'], ya_trio['minimum_visit_cost'])
            ra_trio = next(g for g in rep['rl_lg_resource_groups'] if 'RA1' in g['ids'])
            self.assertIsNone(ra_trio['minimum_visit_cost'])
            self.assertIsNotNone(ra_trio['rj_minimum_visit_cost'])

            # 4. Human-readable reports & CLI round-trips
            buf = io.StringIO()
            with redirect_stdout(buf):
                vprofile.rj_report(rj_vp)
                itemprofile.print_report(rep)
            self.assertIn('high-ground platforms', buf.getvalue())
            self.assertIn('RJ shortcut deltas', buf.getvalue())

            vp_json = pathlib.Path(tmp) / 'vp.json'
            ip_json = pathlib.Path(tmp) / 'ip.json'
            subprocess.run(
                [sys.executable, str(QMAP_DIR / 'vprofile.py'), str(p), '--rj', '--rj-max-horiz', '160', '--targets', '--json', str(vp_json)],
                check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            subprocess.run(
                [sys.executable, str(QMAP_DIR / 'itemprofile.py'), str(p), '--rj', '--rj-max-horiz', '160', '--rj-health-cost', '0', '--json', str(ip_json)],
                check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            vp_data = json.loads(vp_json.read_text())
            ip_data = json.loads(ip_json.read_text())
            self.assertIn('high_ground_counterability', vp_data[0])
            self.assertEqual(vp_data[0]['rj_routing']['rj_config']['max_horiz'], 160.0)
            self.assertIn('rj_shortcuts', ip_data['maps'][0])
            self.assertEqual(ip_data['maps'][0]['rj_shortcuts']['rj_config']['health_cost'], 0.0)
            self.assertEqual(ip_data['maps'][0]['rj_shortcuts']['rj_config']['max_horiz'], 160.0)

    def test_high_ground_counterability_requires_los_and_skips_stair_treads(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Wide 128u staircase with 32u-deep treads (each 4.10k = 16 cells) up to one balcony:
            #    must report only the 1 true upper balcony, NOT stacked fake platforms per stair tread.
            stairs_bsp = pathlib.Path(tmp) / 'wide_stairs.bsp'
            boxes = [(0.0, 0.0, 0.0, 160.0, 384.0, 128.0)]
            for step in range(1, 8):
                x1 = 384.0 - (step - 1) * 32.0
                x0 = x1 - 32.0
                boxes.append((x0, 0.0, 0.0, x1, 128.0, step * 16.0))
            _write_synthetic_bsp(
                stairs_bsp,
                room=(0.0, 0.0, 0.0, 512.0, 384.0, 320.0),
                world_boxes=boxes,
                spawns=[(448, 256, 24)],
            )
            res_st = vprofile.profile(str(stairs_bsp), rj=True, rj_health_cost=0.0)
            hgc_st = res_st['high_ground_counterability']
            self.assertEqual(hgc_st['platforms_total'], 1, hgc_st['platforms'])
            self.assertEqual(hgc_st['platforms'][0]['z'], 128)
            self.assertGreaterEqual(hgc_st['platforms'][0]['walk_entries'], 1)

            # 2. Enclosed upper room separated by a full-height solid wall from a lower room:
            #    zero hull-0 LOS between upper and lower -> must NOT report as a high-ground platform.
            walled_bsp = pathlib.Path(tmp) / 'walled_upper.bsp'
            _write_synthetic_bsp(
                walled_bsp,
                room=(0.0, 0.0, 0.0, 512.0, 384.0, 320.0),
                world_boxes=[
                    (0.0, 0.0, 0.0, 224.0, 384.0, 128.0),    # upper floor at z=128 (x=0..224)
                    (224.0, 0.0, 0.0, 256.0, 384.0, 320.0),  # full-height solid wall blocking LOS
                ],
                spawns=[(112, 192, 152), (384, 192, 24)],
            )
            res_w = vprofile.profile(str(walled_bsp), rj=True, rj_health_cost=0.0)
            self.assertEqual(res_w['high_ground_counterability']['platforms_total'], 0)

    def test_itemprofile_est_walk_s_and_major_resource_transit_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / 'timing.bsp'
            # Narrow long hall (x=0..1280, y=0..192) keeps node count small (~850) while exercising
            # all three 1000u sound bands: RA1<->YA1 (544u, within), RA1<->MH1 (1089u, near clip),
            # and RA1<->YA2 (1132u, beyond; on a z=160 perch -> walk-unresolved, 1-RJ reachable).
            _write_synthetic_bsp(
                p,
                room=(0.0, 0.0, 0.0, 1280.0, 192.0, 384.0),
                world_boxes=[(1152.0, 0.0, 0.0, 1280.0, 96.0, 160.0)],
                spawns=[(96, 96, 24)],
                items=[
                    ('item_armorInv', 96, 96, 8),          # RA1
                    ('item_armor2', 640, 96, 8),           # YA1 (544u from RA1 -> within 1000u)
                    ('item_health', 1168, 128, 8, 2),      # MH1 (center 1184,144; 1089u from RA1 -> near 1000u clip)
                    ('item_armor2', 1216, 48, 168),        # YA2 on z=160 perch (1132u -> beyond 1000u; RJ-only)
                    ('weapon_rocketlauncher', 352, 96, 8),
                    ('weapon_lightning', 896, 96, 8),
                ],
            )
            rep = itemprofile.analyze(itemprofile.prepare(p))
            for pr in rep['pairs']:
                if pr['model_cost'] is not None:
                    self.assertEqual(pr['est_walk_s'], round(pr['model_cost'] / vprofile.WALK_SPEED, 2))
                else:
                    self.assertIsNone(pr['est_walk_s'])
            ra_ya2 = next(pr for pr in rep['pairs'] if pr['from_id'] == 'RA1' and pr['to_id'] == 'YA2')
            self.assertIsNone(ra_ya2['model_cost'])
            self.assertIsNone(ra_ya2['est_walk_s'])

            ya1_trio = next(g for g in rep['rl_lg_resource_groups'] if 'YA1' in g['ids'])
            self.assertEqual(ya1_trio['minimum_visit_walk_s'], round(ya1_trio['minimum_visit_cost'] / vprofile.WALK_SPEED, 2))
            self.assertEqual(ya1_trio['cycle_walk_s'], round(ya1_trio['cycle_cost'] / vprofile.WALK_SPEED, 2))
            ya2_trio = next(g for g in rep['rl_lg_resource_groups'] if 'YA2' in g['ids'])
            self.assertIsNone(ya2_trio['minimum_visit_walk_s'])
            self.assertIsNone(ya2_trio['cycle_walk_s'])

            buf = io.StringIO()
            with redirect_stdout(buf):
                itemprofile.print_report(rep)
            out = buf.getvalue()
            self.assertIn('major resource transit', out)
            self.assertRegex(out, r'RA1 <-> YA1:.*walk cycle.*\(within 1000u\)')
            self.assertRegex(out, r'RA1 <-> MH1:.*walk cycle.*\(near 1000u clip\)')
            self.assertRegex(out, r'RA1 <-> YA2:.*\(beyond 1000u\)')
            self.assertRegex(out, r'3-item cycle \(RA1/YA1/MH1\): walk \d+ \(~\d+\.\ds,')
            self.assertRegex(out, r'3-item cycle \(RA1/YA2/MH1\): walk None')
            self.assertRegex(out, r'RA1 -> nearest RL/LG: RL: \d+ \(~\d+\.\ds\), LG: \d+ \(~\d+\.\ds\)')

            # Also verify --rj branch: HP-penalty subtraction on 1-RJ climb, 'via RJ stance' on 0-RJ drop,
            # 2-item and 3-item RJ cycles, and updated --rj unresolved pickup stances line.
            rep_rj = itemprofile.analyze(itemprofile.prepare(p, rj=True))
            cfg = rep_rj['rj_shortcuts']['rj_config']
            hp_pen = cfg['health_cost'] * cfg['health_weight']
            rj_ra_ya2 = next(pr for pr in rep_rj['pairs'] if pr['from_id'] == 'RA1' and pr['to_id'] == 'YA2')['rj']
            rj_ya2_ra = next(pr for pr in rep_rj['pairs'] if pr['from_id'] == 'YA2' and pr['to_id'] == 'RA1')['rj']
            self.assertGreaterEqual(rj_ra_ya2['rj_hops'], 1)
            self.assertEqual(rj_ya2_ra['rj_hops'], 0)
            phys_up = max(0.0, rj_ra_ya2['model_cost'] - rj_ra_ya2['rj_hops'] * hp_pen)
            phys_dn = rj_ya2_ra['model_cost']
            buf_rj = io.StringIO()
            with redirect_stdout(buf_rj):
                itemprofile.print_report(rep_rj)
            out_rj = buf_rj.getvalue()
            self.assertIn(f"{round(phys_up)} (~{phys_up / vprofile.WALK_SPEED:.1f}s, {rj_ra_ya2['rj_hops']}RJ)", out_rj)
            self.assertIn(f"{round(phys_dn)} (~{phys_dn / vprofile.WALK_SPEED:.1f}s, via RJ stance)", out_rj)
            self.assertIn(f"RJ cycle {round(phys_up + phys_dn)} (~{(phys_up + phys_dn) / vprofile.WALK_SPEED:.1f}s, {rj_ra_ya2['rj_hops']}RJ)", out_rj)
            self.assertRegex(out_rj, r'3-item cycle \(RA1/YA2/MH1\): walk None, RJ \d+ \(~\d+\.\ds, \d+RJ,')
            self.assertIn("unresolved pickup stances: walk ['YA2'], --rj []", out_rj)

    def test_itemprofile_three_item_via_rj_stance_labels(self):
        def _run_report(pairs):
            rep = {
                'map': 'stance_test',
                'hypothetical': False,
                'supply': {'counts': {'RA': 1, 'YA': 1, 'MH': 1}, 'regular_health': 0, 'loose_ammo': 0},
                'geometry_profile': {},
                'items': [
                    {'id': 'RA1', 'kind': 'RA', 'center_xy': [0.0, 0.0], 'origin': [0.0, 0.0, 0.0], 'projection': {'status': 'resolved'}},
                    {'id': 'YA1', 'kind': 'YA', 'center_xy': [320.0, 0.0], 'origin': [320.0, 0.0, 0.0], 'projection': {'status': 'resolved'}},
                    {'id': 'MH1', 'kind': 'MH', 'center_xy': [0.0, 320.0], 'origin': [0.0, 320.0, 0.0], 'projection': {'status': 'resolved'}},
                ],
                'pairs': pairs,
                'unresolved_stances': [],
                'rl_lg_resource_groups': [],
                'rj_shortcuts': {
                    'rj_config': {'max_z': 240.0, 'max_horiz': 192.0, 'time_cost_s': 0.25, 'health_cost': 40.0, 'health_weight': 4.0},
                    'pairs_improved': 0, 'pairs_total': len(pairs), 'pairs_unlocked': 1,
                    'median_savings_cost': 0, 'median_savings_pct': 0, 'max_savings_cost': 0,
                    'rj_only_items': [], 'top_shortcuts': [], 'unresolved_stances_rj': [],
                },
            }
            buf = io.StringIO()
            with redirect_stdout(buf):
                itemprofile.print_report(rep)
            return buf.getvalue()

        def _leg(src, dst, walk_cost, rj_cost, rj_hops=0):
            return {
                'from_id': src, 'to_id': dst, 'model_cost': walk_cost, 'direct_3d': 320.0,
                'rj': {'model_cost': rj_cost, 'rj_hops': rj_hops},
            }

        # 1. No walk cycle at all; 0-hop RJ-stance cycle resolves 3-item cycle.
        out_no_walk = _run_report([
            _leg('RA1', 'YA1', None, 320.0, 0),
            _leg('YA1', 'MH1', 320.0, 320.0, 0),
            _leg('MH1', 'RA1', 320.0, 320.0, 0),
            _leg('RA1', 'MH1', None, None, 0),
            _leg('MH1', 'YA1', None, None, 0),
            _leg('YA1', 'RA1', None, None, 0),
        ])
        self.assertIn(
            '3-item cycle (RA1/YA1/MH1): walk None, RJ 960 (~3.0s, via RJ stance, RA1->YA1->MH1)',
            out_no_walk,
        )

        # 2. Walk cycle exists in one direction (3200), but cheaper opposite direction (960)
        #    relies on a 0-hop RJ-stance leg -> must still label 'via RJ stance'.
        out_opp_dir = _run_report([
            _leg('RA1', 'YA1', 1000.0, 1000.0, 0),
            _leg('YA1', 'MH1', 1100.0, 1100.0, 0),
            _leg('MH1', 'RA1', 1100.0, 1100.0, 0),
            _leg('RA1', 'MH1', None, 320.0, 0),
            _leg('MH1', 'YA1', 320.0, 320.0, 0),
            _leg('YA1', 'RA1', 320.0, 320.0, 0),
        ])
        self.assertIn(
            '3-item cycle (RA1/YA1/MH1): walk 3200 (~10.0s, RA1->YA1->MH1), RJ 960 (~3.0s, via RJ stance, RA1->MH1->YA1)',
            out_opp_dir,
        )

        # 3. Plain walk cycle is already cheapest -> omit 'via RJ stance'.
        out_walk_wins = _run_report([
            _leg('RA1', 'YA1', 320.0, 320.0, 0),
            _leg('YA1', 'MH1', 320.0, 320.0, 0),
            _leg('MH1', 'RA1', 320.0, 320.0, 0),
            _leg('RA1', 'MH1', None, 1000.0, 0),
            _leg('MH1', 'YA1', 1000.0, 1000.0, 0),
            _leg('YA1', 'RA1', 1000.0, 1000.0, 0),
        ])
        self.assertIn(
            '3-item cycle (RA1/YA1/MH1): walk 960 (~3.0s, RA1->YA1->MH1), RJ 960 (~3.0s, RA1->YA1->MH1)',
            out_walk_wins,
        )

    def test_itemprofile_cli_png_writes_file_not_directory_and_png_dir_writes_stem_png(self):
        import importlib.util
        if importlib.util.find_spec('matplotlib') is None:
            self.skipTest('matplotlib required for PNG output test')

        with tempfile.TemporaryDirectory() as tmp:
            td = pathlib.Path(tmp)
            p = td / 'items_cli.bsp'
            _write_synthetic_bsp(
                p,
                room=(0.0, 0.0, 0.0, 512.0, 256.0, 256.0),
                spawns=[(96, 128, 24)],
                items=[
                    ('item_armorInv', 160, 128, 8),
                    ('weapon_rocketlauncher', 384, 128, 8),
                ],
            )
            out_png = td / 'figs' / 'custom_items.png'
            out_dir = td / 'figs_dir'
            buf = io.StringIO()
            with redirect_stdout(buf):
                itemprofile.main([str(p), '--png', str(out_png)])
                itemprofile.main([str(p), '--png-dir', str(out_dir)])
            self.assertTrue(out_png.is_file(), f'--png must write a file, not a directory: {out_png}')
            self.assertEqual(out_png.read_bytes()[:8], b'\x89PNG\r\n\x1a\n')
            dir_png = out_dir / 'items_cli.items.png'
            self.assertTrue(dir_png.is_file())
            self.assertEqual(dir_png.read_bytes()[:8], b'\x89PNG\r\n\x1a\n')


@unittest.skipUnless(HAS_NUMBA, 'numba required for vprofile spawn-mover checks')
class TestVprofileSpawnMoverChecks(unittest.TestCase):
    def test_vprofile_flags_mp_spawns_in_func_plat_pit_func_door_and_trigger_hurt(self):
        with tempfile.TemporaryDirectory() as tmp:
            p_bad = pathlib.Path(tmp) / 'spawn_mover_bad.bsp'
            p_ok = pathlib.Path(tmp) / 'spawn_mover_ok.bsp'
            # Room 640x512x384:
            # - func_plat *1 raised at (192..288, 208..304, 112..128), height=128 -> lowered pit z=-16..0, shaft z=-16..184
            # - func_door *2 closed at (384..400, 192..320, 0..128), angle=90 -> sweeps y=192..440
            # - trigger_hurt *3 active at (480..576, 64..160, 0..96), dmg=20
            # - trigger_hurt *4 NOT_DEATHMATCH (2048) at (64..160, 64..160, 0..96), dmg=50
            def _make_bsp(out_path, spawns_list):
                # Build with plat *1, plus extra brush submodels *2..*4 patched into func_door & trigger_hurt.
                _write_synthetic_bsp(
                    out_path,
                    room=(0.0, 0.0, 0.0, 640.0, 512.0, 384.0),
                    spawns=spawns_list,
                    plats=[
                        dict(box=(192.0, 208.0, 112.0, 288.0, 304.0, 128.0), height=128.0, speed=150.0, with_faces=True),
                        dict(box=(384.0, 192.0, 0.0, 400.0, 320.0, 128.0), height=None, speed=None, with_faces=True, targetname='__DOOR__'),
                        dict(box=(480.0, 64.0, 0.0, 576.0, 160.0, 96.0), height=None, speed=None, with_faces=True, targetname='__HURT__'),
                        dict(box=(64.0, 64.0, 0.0, 160.0, 160.0, 96.0), height=None, speed=None, with_faces=True, targetname='__HURT_NODM__'),
                    ],
                )
                # Patch the entity lump for models *2, *3, *4 into func_door and trigger_hurt entities
                raw = bytearray(out_path.read_bytes())
                ent_ofs, ent_len = struct.unpack_from('<ii', raw, 4)
                ent_txt = raw[ent_ofs:ent_ofs + ent_len].rstrip(b'\x00').decode('latin1')
                ent_txt = ent_txt.replace(
                    '"classname" "func_plat"\n"model" "*2"\n"targetname" "__DOOR__"',
                    '"classname" "func_door"\n"model" "*2"\n"angle" "90"',
                ).replace(
                    '"classname" "func_plat"\n"model" "*3"\n"targetname" "__HURT__"',
                    '"classname" "trigger_hurt"\n"model" "*3"\n"dmg" "20"',
                ).replace(
                    '"classname" "func_plat"\n"model" "*4"\n"targetname" "__HURT_NODM__"',
                    '"classname" "trigger_hurt"\n"model" "*4"\n"dmg" "50"\n"spawnflags" "2048"',
                )
                new_ent = ent_txt.encode('latin1') + b'\x00'
                new_ofs = len(raw)
                pad = (-len(new_ent)) % 4
                raw.extend(new_ent + b'\x00' * pad)
                struct.pack_into('<ii', raw, 4, new_ofs, len(new_ent))
                out_path.write_bytes(bytes(raw))

            _make_bsp(
                p_bad,
                [
                    (240, 256, 24),   # inside func_plat *1 lowered pit/shaft
                    (384, 256, 24),   # straddling closed func_door *2
                    (528, 112, 24),   # inside active trigger_hurt *3
                    (112, 112, 24),   # inside NOT_DEATHMATCH trigger_hurt *4 (clean in MP)
                    (112, 416, 24),   # completely clear
                ],
            )
            res_bad = vprofile.profile(str(p_bad), map_json=False)
            obs = res_bad['_check']['spawns_obstructed']
            by_orig = {o['origin']: ' ; '.join(o['reasons']) for o in obs}
            self.assertIn((240, 256, 24), by_orig, obs)
            self.assertIn('func_plat *1', by_orig[(240, 256, 24)])
            self.assertIn((384, 256, 24), by_orig, obs)
            self.assertIn('func_door *2', by_orig[(384, 256, 24)])
            self.assertIn((528, 112, 24), by_orig, obs)
            self.assertIn('trigger_hurt', by_orig[(528, 112, 24)])
            self.assertNotIn((112, 112, 24), by_orig, obs)
            self.assertNotIn((112, 416, 24), by_orig, obs)

            buf = io.StringIO()
            with redirect_stdout(buf):
                vprofile.check_report(res_bad)
            out = buf.getvalue()
            self.assertIn('SPAWN info_player_deathmatch at (240, 256, 24)', out)
            self.assertIn('SPAWN info_player_deathmatch at (384, 256, 24)', out)
            self.assertNotIn('every spawn reaches every other; no traps', out)

            _make_bsp(p_ok, [(112, 112, 24), (112, 416, 24)])
            res_ok = vprofile.profile(str(p_ok), map_json=False)
            self.assertEqual(res_ok['_check']['spawns_obstructed'], [])


if __name__ == '__main__':
    unittest.main()
