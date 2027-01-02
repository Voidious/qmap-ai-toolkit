"""Unit and regression tests for qmap/combatprofile.py and gallery/profiles/combat_refs.json.

Run from the repository root:
    python3 -m unittest discover -s tests -v
"""
import importlib.util
import io
import json
import math
import pathlib
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
QMAP_DIR = REPO_ROOT / 'qmap'
if str(QMAP_DIR) not in sys.path:
    sys.path.insert(0, str(QMAP_DIR))

HAS_NUMBA = importlib.util.find_spec('numba') is not None
HAS_MATPLOTLIB = importlib.util.find_spec('matplotlib') is not None
if HAS_NUMBA:
    import numpy as np  # noqa: E402
    import combatprofile as cp  # noqa: E402


class TestCombatReferenceDataset(unittest.TestCase):
    def test_combat_refs_json_schema_and_classic_only(self):
        p = REPO_ROOT / 'gallery' / 'profiles' / 'combat_refs.json'
        self.assertTrue(p.is_file(), 'Missing gallery/profiles/combat_refs.json')
        data = json.loads(p.read_text(encoding='utf-8'))
        self.assertIsInstance(data, list)
        self.assertEqual(len(data), 15)

        duel_names = {row['map'] for row in data if row.get('pool') == 'duel'}
        large_names = {row['map'] for row in data if row.get('pool') == 'large'}
        self.assertEqual(duel_names, {'aerowalk', 'dapak12', 'naked3', 'naked4', 'ztndm3'})
        self.assertEqual(
            large_names,
            {'skull', 'bravado', 'spinev2', 'ultrav', 'schloss', 'cmt4', 'dm3', 'e2m2tdm', 'cmt3', 'e1m2'},
        )

        # Must NOT include toolkit-built maps
        all_names = duel_names | large_names
        for forbidden in ('agora', 'bastion', 'circuit', 'cistern', 'crucible', 'helix', 'lyceum', 'relay', 'strata', 'vigil'):
            self.assertNotIn(forbidden, all_names)

        req_metrics = (
            'sightline_3d_p50', 'sightline_3d_p90', 'sightline_3d_max',
            'exposure_median', 'exposure_p90', 'exposure_area_k_p90',
            'overlooked_by_p90', 'overlooked_by_area_k_p90',
            'overlook_net_p05', 'overlook_net_p95',
            'killbox_share', 'perch_share',
            'disengage_p50_s', 'disengage_p90_s', 'disengage_overlooked_p90_s',
        )
        req_hotspots = ('kb_overlooked_k', 'kb_area_k', 'pc_overlooks_k', 'pc_overlooks_share')
        for row in data:
            for k in ('map', 'pool', 'floor_area_k', 'eff_levels', 'reachable_cells',
                      'observer_samples', 'sample_grid', 'metrics', 'hotspots'):
                self.assertIn(k, row, f"Missing {k} in {row.get('map')}")
            m = row['metrics']
            for k in req_metrics:
                self.assertIn(k, m, f"Missing metric {k} in {row.get('map')}")
            hs = row['hotspots']
            for k in req_hotspots:
                self.assertIn(k, hs, f"Missing hotspot {k} in {row.get('map')}")
                self.assertGreaterEqual(hs[k], 0.0)
            self.assertGreater(m['sightline_3d_max'], m['sightline_3d_p90'])
            self.assertGreaterEqual(m['sightline_3d_p90'], m['sightline_3d_p50'])
            self.assertLessEqual(m['overlook_net_p05'], 0.0)
            self.assertGreaterEqual(m['overlook_net_p95'], 0.0)
            self.assertGreater(m['disengage_p90_s'], 0.0)

    @unittest.skipUnless(HAS_NUMBA, 'numba required to import combatprofile reference tables')
    def test_reference_tables_match_combat_refs_json_min_max(self):
        p = REPO_ROOT / 'gallery' / 'profiles' / 'combat_refs.json'
        rows = json.loads(p.read_text(encoding='utf-8'))
        for pool, table in (('duel', cp.REFERENCE_DUEL), ('large', cp.REFERENCE_LARGE)):
            pool_rows = [r for r in rows if r['pool'] == pool]
            for metric, spec in table.items():
                lo, hi = spec[0], spec[1]
                vals = [r['metrics'][metric] for r in pool_rows]
                self.assertEqual(lo, min(vals), f'{pool} {metric} healthy_lo mismatch vs combat_refs.json')
                self.assertEqual(hi, max(vals), f'{pool} {metric} healthy_hi mismatch vs combat_refs.json')
            # Hotspot ceilings must match the exact per-pool maxima in combat_refs.json
            ceil = cp.HOTSPOT_CEILINGS[pool]
            for hkey, cval in ceil.items():
                hvals = [r['hotspots'][hkey] for r in pool_rows]
                self.assertEqual(cval, max(hvals), f'{pool} hotspot ceiling {hkey} mismatch vs combat_refs.json')
            # Every classic in the pool must classify 'ok' against its own pool (zero HIGH/EXTREME)
            # and stay within its pool's spatial hotspot ceilings (zero false hotspot warnings).
            for row in pool_rows:
                for metric, spec in table.items():
                    self.assertEqual(
                        cp.classify_metric(row['metrics'][metric], spec),
                        'ok',
                        f"{row['map']} failed {pool} ref on {metric}={row['metrics'][metric]} vs {spec[:2]}",
                    )
                for hkey, cval in ceil.items():
                    self.assertLessEqual(
                        row['hotspots'][hkey],
                        cval,
                        f"{row['map']} exceeded {pool} hotspot ceiling on {hkey}",
                    )

        for metric, spec in cp.REFERENCE_ALL.items():
            d_spec = cp.REFERENCE_DUEL[metric]
            l_spec = cp.REFERENCE_LARGE[metric]
            self.assertEqual(spec[0], min(d_spec[0], l_spec[0]), f'all {metric} lo')
            self.assertEqual(spec[1], max(d_spec[1], l_spec[1]), f'all {metric} hi')

        for hkey, cval in cp.HOTSPOT_CEILINGS['all'].items():
            self.assertEqual(
                cval,
                max(cp.HOTSPOT_CEILINGS['duel'][hkey], cp.HOTSPOT_CEILINGS['large'][hkey]),
                f'all hotspot ceiling {hkey}',
            )

    @unittest.skipUnless(HAS_NUMBA, 'numba required to import combatprofile reference tables')
    def test_q2_reference_tables_match_q2_refs_json_min_max(self):
        p = REPO_ROOT / 'gallery' / 'profiles' / 'q2_refs.json'
        doc = json.loads(p.read_text(encoding='utf-8'))
        rows = doc['maps']
        for pool, table in (('q2duel', cp.REFERENCE_Q2DUEL), ('q2dm', cp.REFERENCE_Q2DM)):
            pool_rows = [r for r in rows if r['pool'] == pool]
            self.assertTrue(pool_rows, f'missing {pool} rows in q2_refs.json')
            for metric, spec in table.items():
                lo, hi = spec[0], spec[1]
                vals = [r['combat']['metrics'][metric] for r in pool_rows]
                self.assertEqual(lo, min(vals), f'{pool} {metric} healthy_lo mismatch vs q2_refs.json')
                self.assertEqual(hi, max(vals), f'{pool} {metric} healthy_hi mismatch vs q2_refs.json')
            ceil = cp.HOTSPOT_CEILINGS[pool]
            for hkey, cval in ceil.items():
                hvals = [r['combat']['hotspots'][hkey] for r in pool_rows]
                self.assertEqual(cval, max(hvals), f'{pool} hotspot ceiling {hkey} mismatch vs q2_refs.json')
            for row in pool_rows:
                for metric, spec in table.items():
                    self.assertEqual(
                        cp.classify_metric(row['combat']['metrics'][metric], spec),
                        'ok',
                        f"{row['map']} failed {pool} ref on {metric}={row['combat']['metrics'][metric]} vs {spec[:2]}",
                    )
                for hkey, cval in ceil.items():
                    self.assertLessEqual(
                        row['combat']['hotspots'][hkey],
                        cval,
                        f"{row['map']} exceeded {pool} hotspot ceiling on {hkey}",
                    )

        for metric, spec in cp.REFERENCE_Q2ALL.items():
            d_spec = cp.REFERENCE_Q2DUEL[metric]
            m_spec = cp.REFERENCE_Q2DM[metric]
            self.assertEqual(spec[0], min(d_spec[0], m_spec[0]), f'q2all {metric} lo')
            self.assertEqual(spec[1], max(d_spec[1], m_spec[1]), f'q2all {metric} hi')

        for hkey, cval in cp.HOTSPOT_CEILINGS['q2all'].items():
            self.assertEqual(
                cval,
                max(cp.HOTSPOT_CEILINGS['q2duel'][hkey], cp.HOTSPOT_CEILINGS['q2dm'][hkey]),
                f'q2all hotspot ceiling {hkey}',
            )

        # resolve_ref defaults and auto selection across QW and Q2
        self.assertEqual(cp.resolve_ref({'game': 'qw', 'floor_area_k': 1400}, None), 'duel')
        self.assertEqual(cp.resolve_ref({'game': 'qw', 'floor_area_k': 1400}, 'auto'), 'duel')
        self.assertEqual(cp.resolve_ref({'game': 'qw', 'floor_area_k': 2200}, 'auto'), 'large')
        self.assertEqual(cp.resolve_ref({'game': 'q2', 'floor_area_k': 1300, 'spawns': 7}, None), 'q2duel')
        self.assertEqual(cp.resolve_ref({'game': 'q2', 'floor_area_k': 1855, 'spawns': 9}, 'auto'), 'q2duel')
        self.assertEqual(cp.resolve_ref({'game': 'q2', 'floor_area_k': 2664, 'spawns': 6}, 'auto'), 'q2duel')
        self.assertEqual(cp.resolve_ref({'game': 'q2', 'floor_area_k': 2024, 'spawns': 11}, 'auto'), 'q2dm')
        self.assertEqual(cp.resolve_ref({'game': 'q2', 'floor_area_k': 2501, 'spawns': 13}, 'auto'), 'q2dm')
        self.assertEqual(cp.resolve_ref({'game': 'q2', 'floor_area_k': 3571, 'spawns': 11}, 'auto'), 'q2dm')


def _write_synthetic_arena_bsp(path, *, with_balcony=True, cover_box=None, cover_as_func_wall=False,
                               balcony_spawn=True, teleporter=None, push_pad=None):
    """Build a self-contained compiled BSP29 arena with exact hull-0 nodes and hull-1 clipnodes.

    World interior: x in [0, 512], y in [0, 512], z in [0, 320].
    Optional balcony (z=128): solid step/block at x in [0, 128], y in [0, 512], z in [0, 128].
    Optional cover_box: (x0, y0, z0, x1, y1, z1) solid wall/baffle inside the arena, placed
    either in worldspawn or as a func_wall submodel (*1).
    Optional teleporter: (trigger_box, dest_xyz) adding a trigger_teleport + info_teleport_destination.
    Optional push_pad: (trigger_box, angles_str, speed) adding a trigger_push launch pad.
    """
    planes = []

    def add_plane(nx, ny, nz, d):
        idx = len(planes)
        ptype = 0 if abs(nx) == 1 else (1 if abs(ny) == 1 else (2 if abs(nz) == 1 else 3))
        planes.append((float(nx), float(ny), float(nz), float(d), ptype))
        return idx

    # Build a BSP tree representing a union of solid AABBs inside an outer empty box (or outside = solid)
    # Leaf convention: for hull-0 nodes, child < 0 indexes leaves[-1 - child] where leaf 0 = empty (-1), leaf 1 = solid (-2).
    # For hull-1 clipnodes, child = -1 (empty) or -2 (solid).
    nodes = []      # (plane_idx, front_child, back_child)
    clipnodes = []  # (plane_idx, front_child, back_child)

    def _box_bsp(boxes, is_hull0, expand_xy=0.0, expand_z_lo=0.0, expand_z_hi=0.0, outer_empty=True):
        """Return root node/clipnode where union(boxes) is SOLID and complement is EMPTY (if outer_empty)
        or intersection of outer box with complement of inner boxes is EMPTY."""
        # Expand boxes for hull-1 (player box is [-16,+16] x [-16,+16] x [-24,+32]:
        # a solid box [x0..x1, y0..y1, z0..z1] blocks player origin in [x0-16..x1+16, y0-16..y1+16, z0-32..z1+24]).
        adj_boxes = [
            (b[0] - expand_xy, b[1] - expand_xy, b[2] - expand_z_lo,
             b[3] + expand_xy, b[4] + expand_xy, b[5] + expand_z_hi)
            for b in boxes
        ]

        empty_leaf = -1  # leaf 0 (contents -1) for hull 0; CONTENTS_EMPTY (-1) for hull 1
        solid_leaf = -2  # leaf 1 (contents -2) for hull 0; CONTENTS_SOLID (-2) for hull 1

        def add_node(p_idx, front, back):
            arr = nodes if is_hull0 else clipnodes
            idx = len(arr)
            arr.append((p_idx, front, back))
            return idx

        def solid_chain(box, fallback_leaf):
            # Inside box -> solid_leaf; outside box -> fallback_leaf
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
                if inside_is_back:
                    cur = add_node(p, fallback_leaf, cur)
                else:
                    cur = add_node(p, cur, fallback_leaf)
            return cur

        def build_union(blist):
            cur = empty_leaf
            for box in reversed(blist):
                cur = solid_chain(box, cur)
            return cur

        if outer_empty:
            return build_union(adj_boxes)

        # Outer room [0..512, 0..512, 0..320] shrunk inward for hull-1:
        # player origin is empty in [0+16..512-16, 0+16..512-16, 0+24..320-32]
        rx0, ry0, rz0 = 0.0 + expand_xy, 0.0 + expand_xy, 0.0 + expand_z_hi
        rx1, ry1, rz1 = 512.0 - expand_xy, 512.0 - expand_xy, 320.0 - expand_z_lo
        inner = build_union(adj_boxes)
        cur = inner
        for (nx, ny, nz, d), inside_is_back in (
            ((1, 0, 0, rx1), True),
            ((1, 0, 0, rx0), False),
            ((0, 1, 0, ry1), True),
            ((0, 1, 0, ry0), False),
            ((0, 0, 1, rz1), True),
            ((0, 0, 1, rz0), False),
        ):
            p = add_plane(nx, ny, nz, d)
            if inside_is_back:
                cur = add_node(p, solid_leaf, cur)
            else:
                cur = add_node(p, cur, solid_leaf)
        return cur

    world_boxes = []
    if with_balcony:
        world_boxes.append((0.0, 0.0, 0.0, 128.0, 512.0, 128.0))
    if cover_box is not None and not cover_as_func_wall:
        world_boxes.append(cover_box)

    w_h0 = _box_bsp(world_boxes, is_hull0=True, outer_empty=False)
    w_h1 = _box_bsp(world_boxes, is_hull0=False, expand_xy=16.0, expand_z_lo=32.0, expand_z_hi=24.0, outer_empty=False)

    models = [
        # (mins3, maxs3, origin3, headnodes4, visleafs, firstface, numfaces)
        ((0.0, 0.0, 0.0), (512.0, 512.0, 320.0), (0.0, 0.0, 0.0), (w_h0, w_h1, w_h1, 0), 2, 0, 0),
    ]

    ents = [
        '{\n"classname" "worldspawn"\n}\n',
        '{\n"classname" "info_player_deathmatch"\n"origin" "384 256 24"\n}\n',
    ]
    if with_balcony and balcony_spawn:
        # Spawn on the balcony as well so both tiers are reachable
        ents.append('{\n"classname" "info_player_deathmatch"\n"origin" "64 256 152"\n}\n')

    if cover_box is not None and cover_as_func_wall:
        fw_h0 = _box_bsp([cover_box], is_hull0=True, outer_empty=True)
        fw_h1 = _box_bsp([cover_box], is_hull0=False, expand_xy=16.0, expand_z_lo=32.0, expand_z_hi=24.0, outer_empty=True)
        mi = len(models)
        models.append((
            (cover_box[0], cover_box[1], cover_box[2]),
            (cover_box[3], cover_box[4], cover_box[5]),
            (0.0, 0.0, 0.0),
            (fw_h0, fw_h1, fw_h1, 0),
            2, 0, 0,
        ))
        ents.append(f'{{\n"classname" "func_wall"\n"model" "*{mi}"\n}}\n')

    if teleporter is not None:
        tbox, dest_xyz = teleporter
        mi = len(models)
        models.append((
            (tbox[0], tbox[1], tbox[2]),
            (tbox[3], tbox[4], tbox[5]),
            (0.0, 0.0, 0.0),
            (-1, -1, -1, 0),
            1, 0, 0,
        ))
        ents.append(f'{{\n"classname" "trigger_teleport"\n"model" "*{mi}"\n"target" "tele_dest"\n}}\n')
        ents.append(
            f'{{\n"classname" "info_teleport_destination"\n"targetname" "tele_dest"\n'
            f'"origin" "{dest_xyz[0]} {dest_xyz[1]} {dest_xyz[2]}"\n}}\n'
        )

    if push_pad is not None:
        pbox, angles_str, speed = push_pad
        mi = len(models)
        models.append((
            (pbox[0], pbox[1], pbox[2]),
            (pbox[3], pbox[4], pbox[5]),
            (0.0, 0.0, 0.0),
            (-1, -1, -1, 0),
            1, 0, 0,
        ))
        ents.append(
            f'{{\n"classname" "trigger_push"\n"model" "*{mi}"\n'
            f'"angles" "{angles_str}"\n"speed" "{speed}"\n}}\n'
        )

    # Pack BSP29 lumps
    lump_ents = ''.join(ents).encode('latin1') + b'\0'
    lump_planes = b''.join(struct.pack('<4fi', *p) for p in planes)
    lump_miptex = struct.pack('<i', 0)
    lump_verts = b''
    lump_vis = b''
    lump_nodes = b''.join(struct.pack('<i2h6h2H', p, f, b, 0, 0, 0, 512, 512, 320, 0, 0) for p, f, b in nodes)
    lump_texinfo = b''
    lump_faces = b''
    lump_light = b''
    lump_clipnodes = b''.join(struct.pack('<i2h', p, f, b) for p, f, b in clipnodes)
    # Leaf 0 = empty (-1), Leaf 1 = solid (-2)
    lump_leaves = (
        struct.pack('<2i6h2H4B', -1, -1, 0, 0, 0, 512, 512, 320, 0, 0, 0, 0, 0, 0)
        + struct.pack('<2i6h2H4B', -2, -1, 0, 0, 0, 512, 512, 320, 0, 0, 0, 0, 0, 0)
    )
    lump_marksurf = b''
    lump_edges = b''
    lump_surfedges = b''
    lump_models = b''.join(
        struct.pack('<9f7i', *mn, *mx, *org, *hd, vl, ff, nf)
        for mn, mx, org, hd, vl, ff, nf in models
    )

    lumps = [
        lump_ents, lump_planes, lump_miptex, lump_verts, lump_vis,
        lump_nodes, lump_texinfo, lump_faces, lump_light, lump_clipnodes,
        lump_leaves, lump_marksurf, lump_edges, lump_surfedges, lump_models,
    ]
    offset = 4 + 15 * 8
    directory = []
    for data in lumps:
        directory.append(struct.pack('<ii', offset, len(data)))
        offset += len(data)
    pathlib.Path(path).write_bytes(struct.pack('<i', 29) + b''.join(directory + lumps))


@unittest.skipUnless(HAS_NUMBA, 'numba required for combatprofile geometry/graph tests')
class TestCombatProfile(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)

    def test_3d_diagonal_and_elevation_sightlines_and_overlook_asymmetry(self):
        bsp_path = self.dir / 'balcony_open.bsp'
        _write_synthetic_arena_bsp(bsp_path, with_balcony=True, cover_box=None)
        res = cp.combat_profile(str(bsp_path), ref='duel')
        D = res['_draw']
        m = res['metrics']

        # True 3D sightline crosses diagonally AND vertically (> 512u axial room width)
        self.assertGreater(m['sightline_3d_max'], 620)
        self.assertTrue(any(abs(sl['dz']) >= 64 for sl in res['top_sightlines']))

        # Overlook asymmetry cleanly separates balcony (+perch) vs pit (-killbox)
        F = D['pts'][:, 2]
        balcony = F >= 120.0
        pit = F <= 8.0
        self.assertTrue(np.any(balcony))
        self.assertTrue(np.any(pit))

        # Balcony shoots down onto pit and is never shot down on;
        # edge cells see more of the pit than back-wall cells occluded by the balcony lip.
        self.assertGreater(float(D['overlooks_share'][balcony].mean()), 0.50)
        self.assertEqual(float(D['overlooked_by_share'][balcony].max()), 0.0)
        self.assertGreater(float(D['overlook_net'][balcony].min()), 0.25)
        self.assertGreater(float(D['overlook_net'][balcony].max()), 0.65)
        bal_x = D['pts'][balcony, 0]
        self.assertGreater(
            float(D['overlooks_share'][balcony][bal_x > 80].mean()),
            float(D['overlooks_share'][balcony][bal_x < 48].mean()),
        )

        # Pit is shot down on from balcony and cannot overlook anything;
        # cells tucked under the balcony lip are less exposed than the open pit.
        self.assertGreater(float(D['overlooked_by_share'][pit].mean()), 0.15)
        self.assertEqual(float(D['overlooks_share'][pit].max()), 0.0)
        self.assertLess(float(D['overlook_net'][pit].mean()), -0.15)
        self.assertLess(float(D['overlook_net'][pit].max()), -0.05)
        pit_x = D['pts'][pit, 0]
        self.assertGreater(
            float(D['overlooked_by_share'][pit][pit_x > 256].mean()),
            float(D['overlooked_by_share'][pit][pit_x < 176].mean()),
        )

        # Floor slicing splits pit (z=0) and balcony (z=128) into 2 distinct slices
        self.assertEqual(len(D['slices']), 2)
        self.assertLess(D['slices'][0][1], 128)

    def test_cover_baffle_improves_disengage_and_diff_mode_detects_improvement(self):
        open_bsp = self.dir / 'arena_b1.bsp'
        cover_bsp = self.dir / 'arena_b2.bsp'
        _write_synthetic_arena_bsp(open_bsp, with_balcony=True, cover_box=None)
        # Tall baffle in mid-pit creates a shadowed cover pocket breaking balcony LOS
        _write_synthetic_arena_bsp(cover_bsp, with_balcony=True, cover_box=(256.0, 128.0, 0.0, 288.0, 384.0, 208.0))

        b1 = cp.combat_profile(str(open_bsp), ref='duel')
        b2 = cp.combat_profile(str(cover_bsp), ref='duel')

        # Adding cover drops exposure, median/overlooked disengage time, and uncovered floor share
        self.assertLess(b2['metrics']['exposure_p90'], b1['metrics']['exposure_p90'])
        self.assertLess(b2['metrics']['disengage_p50_s'], b1['metrics']['disengage_p50_s'])
        self.assertLess(b2['metrics']['disengage_overlooked_p90_s'], b1['metrics']['disengage_overlooked_p90_s'])
        self.assertLess(b2['metrics']['disengage_uncovered_share'], b1['metrics']['disengage_uncovered_share'])

        diff = cp.compare_profiles(b1, b2, ref='duel')
        self.assertLess(diff['deltas']['disengage_overlooked_p90_s']['delta'], 0.0)
        self.assertEqual(diff['deltas']['disengage_overlooked_p90_s']['trend'], 'improved')
        self.assertLess(diff['deltas']['exposure_p90']['delta'], 0.0)
        self.assertIn('combat diff: arena_b1 -> arena_b2', cp.format_diff_report(diff))

        # Verify both single-map and diff PNG heatmaps render cleanly when matplotlib is available
        if HAS_MATPLOTLIB:
            single_png = self.dir / 'arena_b2.combat.png'
            diff_png = self.dir / 'arena_diff.png'
            cp.draw(b2, str(single_png))
            cp.draw_diff(b1, b2, diff, str(diff_png))
            self.assertGreater(single_png.stat().st_size, 5000)
            self.assertGreater(diff_png.stat().st_size, 5000)

    def test_corridor_corner_credits_active_watcher_los_break(self):
        # Symmetric 128u-wide L-corridor (two equal wings separated by a solid 384x384 block):
        # turning the 90-degree corner keeps total visible area identical, so disengage must
        # credit breaking LOS from >= 50% of active watchers rather than capping out across wings.
        bsp_path = self.dir / 'l_corridor.bsp'
        _write_synthetic_arena_bsp(bsp_path, with_balcony=False, cover_box=(0.0, 0.0, 0.0, 384.0, 384.0, 320.0))
        res = cp.combat_profile(str(bsp_path), ref='duel')
        self.assertLess(res['metrics']['disengage_p50_s'], 1.2)
        self.assertLess(res['metrics']['disengage_uncovered_share'], 0.25)

        # Single-slice flat map still renders cleanly when matplotlib is available
        if HAS_MATPLOTLIB:
            png_path = self.dir / 'l_corridor.png'
            cp.draw(res, str(png_path))
            self.assertGreater(png_path.stat().st_size, 5000)

    def test_disengage_requires_regional_overlook_cover_and_unoverlooked_shelter(self):
        # 1. Single-point overlooker LOS break behind a narrow obstacle must NOT count as cover
        #    when most of the overlooking ledge (region) still sees you.
        # 3-node chain: 0 --(16u)--> 1 --(16u)--> 2.
        # 4 overlooker samples (0..3) all on one ledge (within 192u), all watching node 0.
        # Node 1 hides ONLY dominant sample 0 (3 of 4 still see it -> 75% remain).
        # Node 2 hides samples 0, 1, 2 (1 of 4 remains -> 25% <= 50%).
        indptr = np.array([0, 1, 3, 4], np.int64)
        indices = np.array([1, 0, 2, 1], np.int64)
        weights = np.array([16.0, 16.0, 16.0, 16.0], np.float64)
        rep_pts = np.array([
            [0.0, 0.0, 128.0],
            [48.0, 0.0, 128.0],
            [96.0, 0.0, 128.0],
            [144.0, 0.0, 128.0],
        ], np.float64)
        rep_w = np.full(4, 250.0, np.float64)
        cell_area = float(cp.C * cp.C)
        pts_z = np.array([0.0, 0.0, 0.0], np.float64)
        reg_indptr, reg_indices = cp._build_overlook_regions(rep_pts)

        # Exposure matches active watchers (rep_w * cell_area = 64k each):
        # node 0 sees 4 (256k), node 1 sees 3 (192k, > 50% of 256k), node 2 sees 1 (64k, <= 50%).
        # Give node 2 an extra ground watcher or use exposure_area = [256k, 192k, 192k] so ONLY
        # regional overlook-break (not total-exposure cut) triggers at node 2.
        exposure_area = np.array([4 * 250.0 * cell_area, 3 * 250.0 * cell_area, 3 * 250.0 * cell_area], np.float64)
        overlooked_by_area = np.array([4 * 250.0 * cell_area, 3 * 250.0 * cell_area, 1 * 250.0 * cell_area], np.float64)
        dom_obs = np.array([0, 1, 3], np.int64)
        cell_sees = np.array([
            [1, 1, 1, 1],
            [0, 1, 1, 1],
            [0, 0, 0, 1],
        ], np.uint8)
        d_dist, d_reason = cp._compute_disengage(
            indptr, indices, weights, exposure_area, overlooked_by_area, dom_obs,
            cell_sees, rep_w, np.ascontiguousarray(rep_pts[:, 2]), pts_z,
            reg_indptr, reg_indices, 64.0, 64000.0, 1536.0, cell_area,
        )
        # Must walk 32u to node 2 (not stop at 16u node 1 where only 1 point lost LOS)
        self.assertAlmostEqual(float(d_dist[0]), 32.0)
        self.assertEqual(int(d_reason[0]), 2)

        # 2. Shelter check must inspect destination dom_obs[u] < 0 (not start cell dom < 0)
        #    and report distinct reason code 5 when reaching genuine shelter.
        # Node 0: un-overlooked, exposure 70k (> 64k shelter).
        # Node 1 (16u away): exposure 50k (<= 64k) BUT overlooked (dom_obs[1] = 0) -> NOT shelter!
        # Node 2 (32u away): exposure 50k (<= 64k) and NOT overlooked (dom_obs[2] = -1) -> shelter (reason 5)!
        rep_w_sh = np.full(4, 68.0, np.float64)  # 4 * 68 * 256 = 69632 (consistent with 70k)
        exposure_sh = np.array([70000.0, 50000.0, 50000.0], np.float64)
        overlooked_sh = np.array([0.0, 4 * 68.0 * cell_area, 0.0], np.float64)
        dom_sh = np.array([-1, 0, -1], np.int64)
        sees_sh = np.array([
            [1, 1, 1, 1],
            [1, 1, 1, 1],
            [1, 1, 1, 1],
        ], np.uint8)
        d_dist2, d_reason2 = cp._compute_disengage(
            indptr, indices, weights, exposure_sh, overlooked_sh, dom_sh,
            sees_sh, rep_w_sh, np.ascontiguousarray(rep_pts[:, 2]), pts_z,
            reg_indptr, reg_indices, 64.0, 64000.0, 1536.0, cell_area,
        )
        self.assertAlmostEqual(float(d_dist2[0]), 32.0)
        self.assertEqual(int(d_reason2[0]), 5)

        # 3. Shelter by climbing: when start node 0 is overlooked, climbing level with the shooters
        #    (dom_obs[1] = -1, exposure <= shelter_area) while still seen by the overlooking ledge
        #    must NOT count as shelter; node 2 breaks >= 50% of the overlooker region -> valid cover.
        rep_w_cl = np.full(4, 30.0, np.float64)  # 4 * 30 * 256 = 30720 (< 64k shelter_area)
        exposure_cl = np.array([30720.0, 50000.0, 50000.0], np.float64)
        overlooked_cl = np.array([30720.0, 0.0, 0.0], np.float64)
        dom_cl = np.array([0, -1, -1], np.int64)
        pts_z_cl = np.array([0.0, 96.0, 96.0], np.float64)
        sees_cl = np.array([
            [1, 1, 1, 1],
            [1, 1, 1, 1],  # climbed within 32u of ledge -> dom_obs=-1, but all 4 shooters still see it
            [0, 0, 1, 1],  # broke LOS from 50% of overlooker region (2 of 4)
        ], np.uint8)
        d_dist3, d_reason3 = cp._compute_disengage(
            indptr, indices, weights, exposure_cl, overlooked_cl, dom_cl,
            sees_cl, rep_w_cl, np.ascontiguousarray(rep_pts[:, 2]), pts_z_cl,
            reg_indptr, reg_indices, 64.0, 64000.0, 1536.0, cell_area,
        )
        self.assertAlmostEqual(float(d_dist3[0]), 32.0)
        self.assertEqual(int(d_reason3[0]), 5)

    def test_func_wall_submodel_blocks_hull0_sightlines(self):
        world_cover = self.dir / 'world_cover.bsp'
        fw_cover = self.dir / 'func_wall_cover.bsp'
        box = (256.0, 128.0, 0.0, 288.0, 384.0, 208.0)
        _write_synthetic_arena_bsp(world_cover, with_balcony=True, cover_box=box, cover_as_func_wall=False)
        _write_synthetic_arena_bsp(fw_cover, with_balcony=True, cover_box=box, cover_as_func_wall=True)

        r_world = cp.combat_profile(str(world_cover), ref='duel')
        r_fw = cp.combat_profile(str(fw_cover), ref='duel')
        self.assertAlmostEqual(r_fw['metrics']['exposure_p90'], r_world['metrics']['exposure_p90'], delta=0.02)
        self.assertAlmostEqual(r_fw['metrics']['disengage_overlooked_p90_s'],
                               r_world['metrics']['disengage_overlooked_p90_s'], delta=0.10)

    def test_reference_classification_and_floor_slices(self):
        spec_down = (900, 1200, 1500, 'down', 'sightline')
        self.assertEqual(cp.classify_metric(800, spec_down), 'LOW')
        self.assertEqual(cp.classify_metric(1050, spec_down), 'ok')
        self.assertEqual(cp.classify_metric(1350, spec_down), 'HIGH')
        self.assertEqual(cp.classify_metric(1600, spec_down), 'EXTREME')

        spec_up = (-0.13, -0.07, -0.18, 'up', 'killbox tail')
        self.assertEqual(cp.classify_metric(-0.02, spec_up), 'LOW')
        self.assertEqual(cp.classify_metric(-0.10, spec_up), 'ok')
        self.assertEqual(cp.classify_metric(-0.15, spec_up), 'HIGH')
        self.assertEqual(cp.classify_metric(-0.22, spec_up), 'EXTREME')

        # Flat floor stays 1 slice; 3-tier floor splits cleanly between tiers
        self.assertEqual(len(cp.compute_floor_slices(np.zeros(100), max_slices=4)), 1)
        three_tiers = np.concatenate([np.zeros(200), np.full(200, 128.0), np.full(200, 256.0)])
        slices = cp.compute_floor_slices(three_tiers, max_slices=4)
        self.assertEqual(len(slices), 3)
        self.assertTrue(slices[0][0] <= 0 < slices[0][1] <= 128 < slices[1][1] <= 256 <= slices[2][1])

    def test_floor_graph_matches_vprofile_and_handles_teleporter_and_push_pad(self):
        import vprofile

        # 1. Parity with vprofile.profile() on reachable floor nodes
        arena = self.dir / 'parity.bsp'
        _write_synthetic_arena_bsp(arena, with_balcony=True, cover_box=(256.0, 128.0, 0.0, 288.0, 384.0, 208.0))
        vp = vprofile.profile(str(arena))
        vp_reach = {
            vp['_draw']['nodes'][idx]
            for idx, ok in enumerate(vp['_draw']['R'])
            if ok
        }
        cp_loaded = cp.load_walkable_floor(str(arena))
        self.assertEqual(set(cp_loaded['nodes_reach']), vp_reach)

        # 2. Teleporter connects pit (only spawn) up to balcony with TELE_COST edge
        tele_bsp = self.dir / 'tele.bsp'
        _write_synthetic_arena_bsp(
            tele_bsp,
            with_balcony=True,
            balcony_spawn=False,
            teleporter=((224.0, 224.0, 0.0, 288.0, 288.0, 64.0), (64, 256, 152)),
        )
        loaded_tele = cp.load_walkable_floor(str(tele_bsp))
        self.assertTrue(np.any(loaded_tele['pts'][:, 2] >= 120.0), 'teleporter should reach balcony')
        # Verify at least one edge uses TELE_COST (48.0) jumping from z=0 to z=128
        found_tele_edge = False
        for u in range(len(loaded_tele['pts'])):
            if loaded_tele['pts'][u, 2] <= 8.0:
                for e in range(loaded_tele['indptr'][u], loaded_tele['indptr'][u + 1]):
                    v = loaded_tele['indices'][e]
                    if loaded_tele['pts'][v, 2] >= 120.0 and loaded_tele['weights'][e] == cp.TELE_COST:
                        found_tele_edge = True
                        break
        self.assertTrue(found_tele_edge, 'expected TELE_COST edge from pit trigger to balcony')

        # 3. Push pad launches pit player onto balcony (only pit spawn, no balcony spawn)
        pad_bsp = self.dir / 'pad.bsp'
        _write_synthetic_arena_bsp(
            pad_bsp,
            with_balcony=True,
            balcony_spawn=False,
            push_pad=((208.0, 224.0, 0.0, 272.0, 288.0, 64.0), '-75 180 0', 75),
        )
        loaded_pad = cp.load_walkable_floor(str(pad_bsp))
        self.assertTrue(np.any(loaded_pad['pts'][:, 2] >= 120.0), 'push pad should launch onto balcony')
        vp_pad = vprofile.profile(str(pad_bsp))
        vp_pad_reach = {
            vp_pad['_draw']['nodes'][idx]
            for idx, ok in enumerate(vp_pad['_draw']['R'])
            if ok
        }
        self.assertEqual(set(loaded_pad['nodes_reach']), vp_pad_reach)

    def test_diff_noise_floor_and_added_removed_floor_rendering(self):
        # Sub-tolerance jitter must report 'unchanged'; real changes report trend verdicts
        base_metrics = {
            'sightline_3d_p90': 1400,
            'sightline_3d_max': 1700,
            'exposure_p90': 0.350,
            'overlooked_by_area_k_p90': 200.0,
            'overlook_net_p05': -0.140,
            'overlook_net_p95': 0.150,
            'killbox_share': 0.230,
            'perch_share': 0.085,
            'disengage_p50_s': 0.55,
            'disengage_p90_s': 1.35,
            'disengage_overlooked_p90_s': 1.25,
        }
        jitter_metrics = dict(
            base_metrics,
            sightline_3d_p90=1412,           # +12u <= 16u noise floor
            exposure_p90=0.349,              # -0.001 <= 0.01 noise floor
            overlooked_by_area_k_p90=205.0,  # +5k <= 8k noise floor
            disengage_p90_s=1.37,            # +0.02s <= 0.03s noise floor
        )
        real_metrics = dict(
            base_metrics,
            sightline_3d_p90=1460,           # +60u > 16u -> regressed
            exposure_p90=0.310,              # -0.040 > 0.01 -> improved
            disengage_p90_s=1.20,            # -0.15s > 0.03s -> improved
        )
        stub = lambda nm, m: dict(map=nm, ref='duel', floor_area_k=1000, metrics=m,
                                  verdicts={}, warnings=[], killboxes=[], perches=[])
        d_jitter = cp.compare_profiles(stub('m1', base_metrics), stub('m2', jitter_metrics), ref='duel')
        for k in ('sightline_3d_p90', 'exposure_p90', 'overlooked_by_area_k_p90', 'disengage_p90_s'):
            self.assertEqual(d_jitter['deltas'][k]['trend'], 'unchanged', f'{k} jitter should be unchanged')
        d_real = cp.compare_profiles(stub('m1', base_metrics), stub('m2', real_metrics), ref='duel')
        self.assertEqual(d_real['deltas']['sightline_3d_p90']['trend'], 'regressed')
        self.assertEqual(d_real['deltas']['exposure_p90']['trend'], 'improved')
        self.assertEqual(d_real['deltas']['disengage_p90_s']['trend'], 'improved')

        # Added/removed floor diff PNG renders cleanly with non-empty footprint overlays
        flat_bsp = self.dir / 'flat.bsp'
        balc_bsp = self.dir / 'balc.bsp'
        _write_synthetic_arena_bsp(flat_bsp, with_balcony=False)
        _write_synthetic_arena_bsp(balc_bsp, with_balcony=True)
        r_flat = cp.combat_profile(str(flat_bsp), ref='duel')
        r_balc = cp.combat_profile(str(balc_bsp), ref='duel')
        diff = cp.compare_profiles(r_flat, r_balc, ref='duel')
        if HAS_MATPLOTLIB:
            out_png = self.dir / 'added_removed_diff.png'
            cp.draw_diff(r_flat, r_balc, diff, str(out_png))
            self.assertGreater(out_png.stat().st_size, 5000)

    def test_max_sightline_capping_overlook_dz_cli_and_sampled_representatives(self):
        bsp_path = self.dir / 'balcony_opts.bsp'
        _write_synthetic_arena_bsp(bsp_path, with_balcony=True, cover_box=(256.0, 128.0, 0.0, 288.0, 384.0, 208.0))

        # 1. --max-sightline caps per-cell summary metrics rather than silently dropping long lines,
        #    while top_sightlines reports consistent true traced 3D/2D lengths tagged [capped >Nu].
        capped_res = cp.combat_profile(str(bsp_path), max_sightline=300.0, ref='duel')
        self.assertEqual(capped_res['metrics']['sightline_3d_max'], 300)
        self.assertTrue(capped_res['sightline_capped'])
        self.assertGreater(capped_res['sightline_capped_cells'], 0)
        capped_lines = [sl for sl in capped_res['top_sightlines'] if sl['capped']]
        self.assertTrue(capped_lines)
        for sl in capped_lines:
            self.assertGreater(sl['length_3d'], 300)
            self.assertGreaterEqual(sl['length_3d'], sl['length_2d'])
            d_end = math.sqrt(sum((b - a) ** 2 for a, b in zip(sl['start'], sl['end'])))
            self.assertAlmostEqual(sl['length_3d'], d_end, delta=2.0)
        report_txt = cp.format_report(capped_res)
        self.assertIn('sightline cap hit (300u)', report_txt)
        self.assertIn('[capped >300u]', report_txt)

        # 2. --overlook-dz CLI flag controls vertical overlook threshold (balcony is 128u high)
        out_json = self.dir / 'ovdz.json'
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cp.main([str(bsp_path), '--overlook-dz', '200', '--json', str(out_json)])
        self.assertEqual(rc, 0)
        ovdz_payload = json.loads(out_json.read_text(encoding='utf-8'))
        self.assertEqual(ovdz_payload['settings']['overlook_dz'], 200.0)
        self.assertEqual(ovdz_payload['metrics']['overlooked_share'], 0.0)
        self.assertEqual(ovdz_payload['metrics']['overlook_share'], 0.0)

        # 3. Sampled-representative path (sample_cap < reachable_cells) tracks exact all-pairs closely
        exact_res = cp.combat_profile(str(bsp_path), sample_cap=1400, ref='duel')
        sampled_res = cp.combat_profile(str(bsp_path), sample_cap=120, ref='duel')
        self.assertEqual(exact_res['sample_grid'], 16)
        self.assertGreater(sampled_res['sample_grid'], 16)
        self.assertLessEqual(sampled_res['observer_samples'], 120)
        self.assertAlmostEqual(
            sampled_res['metrics']['exposure_p90'],
            exact_res['metrics']['exposure_p90'],
            delta=0.06,
        )
        self.assertAlmostEqual(
            sampled_res['metrics']['sightline_3d_p90'],
            exact_res['metrics']['sightline_3d_p90'],
            delta=64,
        )
        self.assertAlmostEqual(
            sampled_res['metrics']['disengage_p50_s'],
            exact_res['metrics']['disengage_p50_s'],
            delta=0.15,
        )

    def test_cli_single_diff_json_and_errors(self):
        b1 = self.dir / 'cli_b1.bsp'
        b2 = self.dir / 'cli_b2.bsp'
        _write_synthetic_arena_bsp(b1, with_balcony=True, cover_box=None)
        _write_synthetic_arena_bsp(b2, with_balcony=True, cover_box=(256.0, 128.0, 0.0, 288.0, 384.0, 208.0))

        out_json = self.dir / 'single.json'
        out_png = self.dir / 'single.png'
        single_args = [str(b1), '--ref', 'duel', '--json', str(out_json)]
        if HAS_MATPLOTLIB:
            single_args += ['--png', str(out_png)]
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cp.main(single_args)
        self.assertEqual(rc, 0)
        self.assertIn('combat profile of cli_b1', buf.getvalue())
        payload = json.loads(out_json.read_text(encoding='utf-8'))
        self.assertEqual(payload['map'], 'cli_b1')
        self.assertIn('metrics', payload)
        if HAS_MATPLOTLIB:
            self.assertGreater(out_png.stat().st_size, 5000)

        diff_json = self.dir / 'diff.json'
        diff_png = self.dir / 'diff.png'
        diff_args = ['--diff', str(b1), str(b2), '--ref', 'all', '--json', str(diff_json)]
        if HAS_MATPLOTLIB:
            diff_args += ['--png', str(diff_png)]
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cp.main(diff_args)
        self.assertEqual(rc, 0)
        self.assertIn('combat diff: cli_b1 -> cli_b2', buf.getvalue())
        diff_payload = json.loads(diff_json.read_text(encoding='utf-8'))
        self.assertEqual(diff_payload['before_map'], 'cli_b1')
        self.assertEqual(diff_payload['after_map'], 'cli_b2')
        if HAS_MATPLOTLIB:
            self.assertGreater(diff_png.stat().st_size, 5000)

        # Missing input exits 2 cleanly
        err = io.StringIO()
        with redirect_stderr(err):
            rc = cp.main([str(self.dir / 'nonexistent.bsp')])
        self.assertEqual(rc, 2)

    def test_instagib_rail_only_sightline_report_open_vs_baffled_and_cli(self):
        # Open arena with two DM spawns (floor at x=384, balcony at x=64) -> long cross-arena
        # hitscan lines and mutual spawn-to-spawn rail LOS.
        # Adding a central full-height baffle x in [240, 272], y in [0, 384], z in [0, 320]
        # breaks the direct cross-arena line between spawns and reduces cross-arena exposure.
        open_bsp = self.dir / 'insta_open.bsp'
        baffled_bsp = self.dir / 'insta_baffled.bsp'
        _write_synthetic_arena_bsp(open_bsp, with_balcony=True, cover_box=None)
        _write_synthetic_arena_bsp(
            baffled_bsp,
            with_balcony=True,
            cover_box=(240.0, 0.0, 0.0, 272.0, 384.0, 320.0),
        )

        res_open = cp.combat_profile(str(open_bsp), instagib=True)
        res_baf = cp.combat_profile(str(baffled_bsp), instagib=True)
        self.assertIn('instagib', res_open)
        ig_open = res_open['instagib']
        ig_baf = res_baf['instagib']
        self.assertGreater(ig_open['arena_diag_2d'], 500)
        self.assertGreater(ig_open['cross_arena_count'], 0)
        self.assertGreater(ig_open['cross_arena_share'], 0.8)
        self.assertGreater(len(ig_open['longest_hitscan_lines']), 0)
        self.assertTrue(ig_open['longest_hitscan_lines'][0]['cross_arena'])
        # Open room has spawns with direct mutual rail LOS; central baffle breaks them
        self.assertGreater(ig_open['spawn_sightlines']['exposed_pairs'], 0)
        self.assertLess(ig_baf['cross_arena_share'], ig_open['cross_arena_share'])
        self.assertEqual(ig_baf['spawn_sightlines']['exposed_pairs'], 0)

        # CLI --instagib emits rail-only sightline report and JSON payload
        out_json = self.dir / 'insta.json'
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cp.main([str(open_bsp), '--instagib', '--json', str(out_json)])
        self.assertEqual(rc, 0)
        txt = buf.getvalue()
        self.assertIn('instagib rail-only sightline report of insta_open', txt)
        self.assertIn('longest hitscan lines:', txt)
        self.assertIn('cross-arena sightlines', txt)
        self.assertIn('spawn rail exposure:', txt)
        payload = json.loads(out_json.read_text(encoding='utf-8'))
        self.assertTrue(payload['settings']['instagib'])
        self.assertEqual(payload['instagib']['cross_arena_count'], ig_open['cross_arena_count'])

    def test_diff_ref_auto_uses_single_consistent_pool(self):
        # Simulate crossing the --ref auto cutoff between builds (q2dm1 -> q2duel8 from q2_refs.json):
        # q2dm1 has 0 warnings against q2dm, but exceeds q2duel bands/hotspots.
        # Grading both builds against the newer build's pool (q2duel) keeps warning counts comparable.
        q2_doc = json.loads((REPO_ROOT / 'gallery' / 'profiles' / 'q2_refs.json').read_text(encoding='utf-8'))
        by_map = {m['map']: m for m in q2_doc['maps']}
        m_dm1 = by_map['q2dm1']
        m_duel8 = by_map['q2duel8']

        def _fake_profile(entry, pool):
            metrics = entry['combat']['metrics']
            hs = entry['combat']['hotspots']
            kbs = [dict(
                center=[0, 0, 0], area_k=hs['kb_area_k'],
                max_overlooked_by_area_k=hs['kb_overlooked_k'],
                max_overlooked_by=0.2, mean_disengage_s=0.5, max_disengage_s=1.0,
                dominant_overlooker=None,
            )] if hs['kb_area_k'] > 0 else []
            pcs = [dict(
                center=[0, 0, 0], area_k=10.0,
                max_overlooks_area_k=hs['pc_overlooks_k'],
                max_overlooks=hs['pc_overlooks_share'],
                mean_overlooked_by=0.0,
            )] if hs['pc_overlooks_k'] > 0 else []
            verdicts, warnings = cp._grade_against_ref(metrics, kbs, pcs, pool)
            return dict(
                map=entry['map'], game='q2', ref=pool, ref_auto=True, ref_calibrated=True,
                floor_area_k=entry['verticality']['floor_area_k'],
                spawns=entry['verticality']['spawns'],
                metrics=metrics, verdicts=verdicts, warnings=warnings,
                killboxes=kbs, perches=pcs,
            )

        b1_dm = _fake_profile(m_dm1, 'q2dm')
        b2_duel = _fake_profile(m_duel8, 'q2duel')
        self.assertEqual(len(b1_dm['warnings']), 0)
        self.assertEqual(len(b2_duel['warnings']), 0)

        diff = cp.compare_profiles(b1_dm, b2_duel, ref='auto')
        self.assertEqual(diff['ref'], 'q2duel')
        self.assertGreater(diff['before_warnings'], 0)
        self.assertEqual(diff['after_warnings'], 0)
        self.assertTrue(all('vs q2duel ref' in w['message'] or w['metric'] in ('killbox', 'oppressive-perch')
                            for w in diff['before']['warnings']))

        # CLI --diff --ref auto must pass the newer build's resolved ref when profiling the older build
        from unittest import mock
        b1 = self.dir / 'diff_auto_b1.bsp'
        b2 = self.dir / 'diff_auto_b2.bsp'
        _write_synthetic_arena_bsp(b1, with_balcony=True, cover_box=None)
        _write_synthetic_arena_bsp(b2, with_balcony=True, cover_box=(240.0, 0.0, 0.0, 272.0, 384.0, 320.0))

        seen_refs = []
        orig_profile = cp.combat_profile

        def _spy_profile(path, **kwargs):
            seen_refs.append((pathlib.Path(path).name, kwargs.get('ref')))
            res = orig_profile(path, **kwargs)
            if pathlib.Path(path).name == 'diff_auto_b2.bsp' and kwargs.get('ref') == 'auto':
                res = orig_profile(path, **{**kwargs, 'ref': 'large'})
            return res

        out_json = self.dir / 'diff_auto.json'
        buf = io.StringIO()
        with mock.patch.object(cp, 'combat_profile', side_effect=_spy_profile), redirect_stdout(buf):
            rc = cp.main(['--diff', str(b1), str(b2), '--ref', 'auto', '--json', str(out_json)])
        self.assertEqual(rc, 0)
        self.assertEqual(seen_refs, [('diff_auto_b2.bsp', 'auto'), ('diff_auto_b1.bsp', 'large')])
        payload = json.loads(out_json.read_text(encoding='utf-8'))
        self.assertEqual(payload['ref'], 'large')


if __name__ == '__main__':
    unittest.main()
