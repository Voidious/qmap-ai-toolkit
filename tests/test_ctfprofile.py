"""Unit and regression tests for qmap/ctfprofile.py and gallery/profiles/ctf_refs.json.

Run from the repository root:
    python3 -m unittest discover -s tests -v
"""
import importlib.util
import io
import json
import pathlib
import struct
import sys
import tempfile
import unittest
from collections import defaultdict
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
QMAP_DIR = REPO_ROOT / 'qmap'
TESTS_DIR = REPO_ROOT / 'tests'
for _d in (str(QMAP_DIR), str(TESTS_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

HAS_NUMBA = importlib.util.find_spec('numba') is not None
if HAS_NUMBA:
    import numpy as np  # noqa: E402
    import ctfprofile  # noqa: E402
    import games  # noqa: E402
    import trace  # noqa: E402
    from test_trace import build_synthetic_q2_world  # noqa: E402


def _write_synthetic_q2_ctf_bsp(
    path,
    *,
    room,
    world_boxes=(),
    extra_brushes=(),
    flags=(),
    team1_spawns=(),
    team2_spawns=(),
    dm_spawns=(),
    items=(),
    extra_ents=(),
    title='Synthetic Q2 CTF',
    sky_ceil=False,
    sky_east=False,
    sky_floor=False,
    qbism=False,
):
    """Write a self-contained synthetic Q2 IBSP:38 or QBSP:38 CTF map for ctfprofile tests."""
    x0, y0, z0, x1, y1, z1 = [float(v) for v in room]
    wall = 16.0

    def _box(ax, ay, az, bx, by, bz, *, is_sky=False):
        return {
            'mins': (float(ax), float(ay), float(az)),
            'maxs': (float(bx), float(by), float(bz)),
            'contents': trace.CONTENTS_SOLID,
            'texinfo': 1 if is_sky else 0,
        }

    brushes = [
        _box(x0 - wall, y0 - wall, z0 - wall, x1 + wall, y1 + wall, z0, is_sky=sky_floor),
        _box(x0 - wall, y0 - wall, z1, x1 + wall, y1 + wall, z1 + wall, is_sky=sky_ceil),
        _box(x0 - wall, y0 - wall, z0, x0, y1 + wall, z1),
        _box(x1, y0 - wall, z0, x1 + wall, y1 + wall, z1, is_sky=sky_east),
        _box(x0, y0 - wall, z0, x1, y0, z1),
        _box(x0, y1, z0, x1, y1 + wall, z1),
    ]
    for box in world_boxes:
        if len(box) == 7:
            brushes.append(_box(*box[:6], is_sky=bool(box[6])))
        else:
            brushes.append(_box(*box))
    brushes.extend(extra_brushes)

    ent_blocks = [f'{{\n"classname" "worldspawn"\n"message" "{title}"\n}}']
    for cls, fx, fy, fz in flags:
        ent_blocks.append(f'{{\n"classname" "{cls}"\n"origin" "{fx:g} {fy:g} {fz:g}"\n}}')
    for sx, sy, sz in team1_spawns:
        ent_blocks.append(f'{{\n"classname" "info_player_team1"\n"origin" "{sx:g} {sy:g} {sz:g}"\n}}')
    for sx, sy, sz in team2_spawns:
        ent_blocks.append(f'{{\n"classname" "info_player_team2"\n"origin" "{sx:g} {sy:g} {sz:g}"\n}}')
    for sx, sy, sz in dm_spawns:
        ent_blocks.append(f'{{\n"classname" "info_player_deathmatch"\n"origin" "{sx:g} {sy:g} {sz:g}"\n}}')
    for cls, ix, iy, floor_z in items:
        oz = float(floor_z) + 16.0
        ent_blocks.append(f'{{\n"classname" "{cls}"\n"origin" "{ix:g} {iy:g} {oz:g}"\n}}')
    for ent_str in extra_ents:
        ent_blocks.append(ent_str.strip())
    ents_text = '\n'.join(ent_blocks) + '\n\x00'
    texinfos = [('bktex/solid', 0), ('bktex/sky', trace.SURF_SKY)]
    bf = build_synthetic_q2_world(brushes, texinfos=texinfos, entities_text=ents_text, qbism=qbism)
    pathlib.Path(path).write_bytes(bytes(bf._data))
    return pathlib.Path(path)


class TestCtfReferenceDataset(unittest.TestCase):
    def test_ctf_refs_json_schema_and_classic_only(self):
        p = REPO_ROOT / 'gallery' / 'profiles' / 'ctf_refs.json'
        self.assertTrue(p.is_file(), 'Missing gallery/profiles/ctf_refs.json')
        data = json.loads(p.read_text(encoding='utf-8'))
        self.assertIsInstance(data, list)
        self.assertGreaterEqual(len(data), 8)
        names = {row['map'] for row in data}
        # Must include core established classics
        for req in ('ctf1', 'ctf3', 'ctf5', 'ctf2m1'):
            self.assertIn(req, names)
        # Must NOT include toolkit-built eyeball maps
        for forbidden in ('ctf_bastion', 'ctf_bastion_b19', 'ctf_circuit', 'ctf_circuit_b5',
                          'ctf_strata', 'ctf_strata_b6', 'ctf_knot', 'ctf_knot_b5'):
            self.assertNotIn(forbidden, names)
        # Verify required fields
        for row in data:
            for k in ('map', 'travel_median', 'eff_levels', 'dominant_level',
                      'flag_gap_2d', 'flag_exits', 'flag_max_los', 'vantage_grid', 'walk', 'hook'):
                self.assertIn(k, row, f"Missing {k} in {row.get('map')}")
            self.assertEqual(row['vantage_grid'], 128)
            self.assertIn('connected', row['walk'])
            self.assertIn('connected', row['hook'])

    def test_q2_ctf_refs_json_schema_and_five_id_maps(self):
        p = REPO_ROOT / 'gallery' / 'profiles' / 'q2_ctf_refs.json'
        self.assertTrue(p.is_file(), 'Missing gallery/profiles/q2_ctf_refs.json')
        payload = json.loads(p.read_text(encoding='utf-8'))
        self.assertIsInstance(payload, dict)
        self.assertEqual(payload.get('schema_version'), 1)
        self.assertEqual(payload.get('game'), 'q2')
        self.assertTrue(payload.get('measured_date'))
        self.assertTrue(payload.get('notes'))

        tool_hashes = payload.get('tool_sha256')
        self.assertIsInstance(tool_hashes, dict)
        for tool_name in ('bsp.py', 'games.py', 'trace.py', 'vprofile.py', 'ctfprofile.py'):
            h = tool_hashes.get(tool_name, '')
            self.assertEqual(len(h), 64, f'Invalid tool_sha256 for {tool_name}')
            int(h, 16)

        rows = payload.get('maps')
        self.assertIsInstance(rows, list)
        self.assertEqual([r['map'] for r in rows], ['q2ctf1', 'q2ctf2', 'q2ctf3', 'q2ctf4', 'q2ctf5'])
        for row in rows:
            self.assertEqual(row.get('game'), 'q2', row['map'])
            self.assertEqual(row.get('walk_speed'), 300.0, row['map'])
            self.assertEqual(row.get('bsp_format'), 'ibsp38', row['map'])
            self.assertGreater(row.get('bsp_bytes', 0), 0, row['map'])
            bh = row.get('bsp_sha256', '')
            self.assertEqual(len(bh), 64, row['map'])
            int(bh, 16)
            self.assertTrue(row.get('source'), row['map'])
            self.assertEqual(row.get('vantage_grid'), 128, row['map'])
            for sk in ('footprint_fill', 'headroom_p25', 'headroom_p50', 'headroom_p90', 'headroom_ratio'):
                self.assertIn(sk, row, f"Missing {sk} in {row['map']}")
                self.assertGreater(row[sk], 0, f"{row['map']} {sk}={row[sk]}")
            self.assertLessEqual(row['footprint_fill'], 1.0, row['map'])
            self.assertLessEqual(row['headroom_p25'], row['headroom_p50'], row['map'])
            self.assertLessEqual(row['headroom_p50'], row['headroom_p90'], row['map'])
            self.assertAlmostEqual(
                row['headroom_ratio'],
                round(row['headroom_p90'] / row['headroom_p25'], 2),
                places=2,
                msg=row['map'],
            )
            self.assertGreater(row['spawns']['team1'], 0, row['map'])
            self.assertGreater(row['spawns']['team2'], 0, row['map'])
            self.assertGreater(row['spawns']['dm'], 0, row['map'])
            self.assertEqual(row['techs']['respawn_s'], 60.0, row['map'])
            self.assertTrue(row['walk']['connected'], row['map'])
            self.assertTrue(row['hook']['connected'], row['map'])
            self.assertEqual(row['hook'].get('model'), 'q2_grapple', row['map'])
            self.assertGreaterEqual(row['hook']['speedup_vs_walk'], 1.0, row['map'])
            if HAS_NUMBA:
                txt = ctfprofile.format_report(row)
                self.assertTrue(txt.startswith('game: q2\n'), row['map'])
                self.assertIn('grapple (Q2):', txt)
                self.assertIn('(60s respawn)', txt)


@unittest.skipUnless(HAS_NUMBA, 'numba required for ctfprofile geometry/graph tests')
class TestCtfRouteIndependence(unittest.TestCase):
    def _build_three_lane_graph(self, include_north=True, include_south=True):
        """Synthetic CTF graph:
        Flag 1 at x=0, Flag 2 at x=2000 (step=100u).
        - Center lane (lane 0): y=0, x=0..2000 (length 2000)
        - North side tunnel (lane 1): y=+600, x=200..1800, connects at x=200 and x=1800 (length 3200)
        - South side tunnel (lane 2): y=-600, x=200..1800, connects at x=200 and x=1800 (length 3200)
        """
        pts = []
        lane_of = []
        adj = defaultdict(list)

        def add_node(x, y, lane):
            idx = len(pts)
            pts.append((float(x), float(y), 0.0))
            lane_of.append(lane)
            return idx

        def link(u, v):
            d = float(np.hypot(pts[u][0] - pts[v][0], pts[u][1] - pts[v][1]))
            adj[u].append((v, d, 'walk'))
            adj[v].append((u, d, 'walk'))

        # Center spine x=0, 100, ..., 2000
        center = [add_node(x, 0, 0) for x in range(0, 2100, 100)]
        for k in range(len(center) - 1):
            link(center[k], center[k + 1])

        if include_north:
            # West connector from center[2] (x=200,y=0) up to (200,600), across to (1800,600), down to center[18]
            n_nodes = [add_node(200, y, 1) for y in range(100, 700, 100)]
            n_nodes += [add_node(x, 600, 1) for x in range(300, 1900, 100)]
            n_nodes += [add_node(1800, y, 1) for y in range(500, 0, -100)]
            link(center[2], n_nodes[0])
            for k in range(len(n_nodes) - 1):
                link(n_nodes[k], n_nodes[k + 1])
            link(n_nodes[-1], center[18])

        if include_south:
            s_nodes = [add_node(200, y, 2) for y in range(-100, -700, -100)]
            s_nodes += [add_node(x, -600, 2) for x in range(300, 1900, 100)]
            s_nodes += [add_node(1800, y, 2) for y in range(-500, 0, 100)]
            link(center[2], s_nodes[0])
            for k in range(len(s_nodes) - 1):
                link(s_nodes[k], s_nodes[k + 1])
            link(s_nodes[-1], center[18])

        P = np.array(pts, dtype=np.float64)
        lanes = np.array(lane_of, dtype=np.int64)
        return center[0], center[-1], P, lanes, adj

    def test_single_open_center_is_cut_by_one_vantage(self):
        # Three physical lanes, but ALL mutually visible in one open center chamber -> 1 LOS route, cuts all!
        f1, f2, P, _lanes, adj = self._build_three_lane_graph(True, True)
        g = ctfprofile._geodesic_progress(adj, f1, f2, len(P))
        mid = np.nonzero((g >= 0.30) & (g <= 0.70))[0]
        # Open chamber LOS: every mid node sees every other mid node
        all_see_pts = lambda src_pts, b_arr: np.ones(len(b_arr), dtype=bool)
        all_see_one = lambda v_pt, b_arr: np.ones(len(b_arr), dtype=bool)
        res = ctfprofile.analyze_band_routes(adj, f1, f2, P, mid, all_see_pts, all_see_one)
        self.assertEqual(len(res['los_routes']), 1)
        self.assertTrue(res['vantage_cuts_all'])
        self.assertIsNone(res['worst_bypass'])
        # Spatially separated at 384u STILL finds all 3 physical corridors
        self.assertEqual(len(res['sp_routes']), 3)

    def test_walled_side_tunnels_give_three_los_routes_and_survive_single_vantage(self):
        f1, f2, P, lanes, adj = self._build_three_lane_graph(True, True)
        g = ctfprofile._geodesic_progress(adj, f1, f2, len(P))
        mid = np.nonzero((g >= 0.30) & (g <= 0.70))[0]

        # Walled lanes: nodes only see nodes in the SAME lane
        def lane_of_pt(pt):
            return 1 if pt[1] > 200 else (2 if pt[1] < -200 else 0)

        def walled_pts(src_pts, b_arr):
            src_lanes = {lane_of_pt(pt) for pt in src_pts}
            return np.array([lanes[m] in src_lanes for m in b_arr], dtype=bool)

        def walled_one(v_pt, b_arr):
            vl = lane_of_pt(v_pt)
            return np.array([lanes[m] == vl for m in b_arr], dtype=bool)

        res = ctfprofile.analyze_band_routes(adj, f1, f2, P, mid, walled_pts, walled_one)
        self.assertEqual(len(res['los_routes']), 3)
        self.assertAlmostEqual(res['los_routes'][0][0], 2000.0, delta=1.0)
        self.assertAlmostEqual(res['los_routes'][1][0], 3200.0, delta=1.0)
        self.assertAlmostEqual(res['los_routes'][2][0], 3200.0, delta=1.0)
        self.assertFalse(res['vantage_cuts_all'])
        # Blocking center lane forces detour onto side tunnel (3200u)
        self.assertAlmostEqual(res['worst_bypass'], 3200.0, delta=1.0)
        self.assertAlmostEqual(res['lat_sep'], 600.0, delta=1.0)

    def test_single_vantage_128u_grid_finds_off_route_choke(self):
        # Walled lanes EXCEPT one elevated sniper perch off route 1 in the band that sees all 3 lanes.
        f1, f2, P, lanes, adj = self._build_three_lane_graph(True, True)
        perch_id = len(P)
        # Attach perch off the center spine at (1000, 300, 128)
        P = np.vstack([P, [[1000.0, 300.0, 128.0]]])
        lanes = np.append(lanes, 99)
        # Connect perch to center node at x=1000 (index 10)
        adj[10].append((perch_id, 326.0, 'walk'))
        adj[perch_id].append((10, 326.0, 'walk'))
        g = ctfprofile._geodesic_progress(adj, f1, f2, len(P))
        mid = np.nonzero((g >= 0.30) & (g <= 0.70))[0]
        self.assertIn(perch_id, mid)

        def lane_of_pt(pt):
            if pt[2] > 64.0:
                return 99
            return 1 if pt[1] > 200 else (2 if pt[1] < -200 else 0)

        def walled_pts(src_pts, b_arr):
            src_lanes = {lane_of_pt(pt) for pt in src_pts}
            if 99 in src_lanes:
                return np.ones(len(b_arr), dtype=bool)
            return np.array([lanes[m] in src_lanes for m in b_arr], dtype=bool)

        def walled_one(v_pt, b_arr):
            vl = lane_of_pt(v_pt)
            if vl == 99:
                return np.ones(len(b_arr), dtype=bool)
            return np.array([lanes[m] == vl for m in b_arr], dtype=bool)

        res = ctfprofile.analyze_band_routes(adj, f1, f2, P, mid, walled_pts, walled_one)
        self.assertTrue(res['vantage_cuts_all'])
        self.assertEqual(res['worst_vantage_pos'], (1000, 300, 128))

    def test_vantage_prefilter_skips_full_band_los_when_route1_not_visible(self):
        # Walled 3-lane graph: side-tunnel vantages cannot see route 1 (center lane),
        # so analyze_band_routes should skip the full-band LOS sweep for them.
        f1, f2, P, lanes, adj = self._build_three_lane_graph(True, True)
        g = ctfprofile._geodesic_progress(adj, f1, f2, len(P))
        mid = np.nonzero((g >= 0.30) & (g <= 0.70))[0]
        full_band_calls = []

        def lane_of_pt(pt):
            return 1 if pt[1] > 200 else (2 if pt[1] < -200 else 0)

        def walled_pts(src_pts, b_arr):
            src_lanes = {lane_of_pt(pt) for pt in src_pts}
            return np.array([lanes[m] in src_lanes for m in b_arr], dtype=bool)

        def walled_one(v_pt, b_arr):
            vl = lane_of_pt(v_pt)
            if len(b_arr) == len(mid):
                full_band_calls.append(vl)
            return np.array([lanes[m] == vl for m in b_arr], dtype=bool)

        res = ctfprofile.analyze_band_routes(adj, f1, f2, P, mid, walled_pts, walled_one)
        self.assertFalse(res['vantage_cuts_all'])
        self.assertAlmostEqual(res['worst_bypass'], 3200.0, delta=1.0)
        # Every full-band LOS sweep must come only from lane 0 (which sees route 1), never lanes 1 or 2
        self.assertGreater(len(full_band_calls), 0)
        self.assertTrue(all(vl == 0 for vl in full_band_calls))

    def test_geodesic_progress_handles_u_shaped_horseshoe(self):
        # Flags side-by-side at (0, 0) and (0, 400), connected only via an eastern loop out to x=1000
        pts = [(0.0, 0.0, 0.0), (500.0, 0.0, 0.0), (1000.0, 0.0, 0.0),
               (1000.0, 200.0, 0.0), (1000.0, 400.0, 0.0), (500.0, 400.0, 0.0), (0.0, 400.0, 0.0)]
        adj = defaultdict(list)
        for k in range(len(pts) - 1):
            d = float(np.hypot(pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1]))
            adj[k].append((k + 1, d, 'walk'))
            adj[k + 1].append((k, d, 'walk'))
        g = ctfprofile._geodesic_progress(adj, 0, len(pts) - 1, len(pts))
        self.assertAlmostEqual(g[0], 0.0)
        self.assertAlmostEqual(g[-1], 1.0)
        # East mid node (1000, 200) is exact geodesic midpoint (0.5)
        self.assertAlmostEqual(g[3], 0.5, delta=1e-6)

    def test_count_flag_exits_distinguishes_one_vs_two_exits(self):
        # Small flag room at (0,0) with 1 corridor east vs 2 corridors (east + west)
        def make_corridor_graph(two_exits):
            adj = defaultdict(list)
            # 3-wide corridor strips so each exit shell component has >= 3 cells
            nid = {}
            idx = 0
            # Central 3x3 room around (0, 0)
            for ix in range(-1, 2):
                for iy in range(-1, 2):
                    nid[(ix, iy)] = idx
                    idx += 1
            # East corridor ix=2..10, iy=-1..1 (distance up to 160u with step=16)
            for ix in range(2, 12):
                for iy in range(-1, 2):
                    nid[(ix, iy)] = idx
                    idx += 1
            if two_exits:
                for ix in range(-11, -1):
                    for iy in range(-1, 2):
                        nid[(ix, iy)] = idx
                        idx += 1
            for (ix, iy), u in nid.items():
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    v = nid.get((ix + di, iy + dj))
                    if v is not None:
                        adj[u].append((v, 16.0))
            return nid[(0, 0)], adj

        f1, adj1 = make_corridor_graph(False)
        f2, adj2 = make_corridor_graph(True)
        self.assertEqual(ctfprofile._count_flag_exits(adj1, f1, radius=112.0), 1)
        self.assertEqual(ctfprofile._count_flag_exits(adj2, f2, radius=112.0), 2)

    def test_count_flag_exits_handles_large_open_room_and_prunes_corners(self):
        # 1024x1024 open flag room (ix,iy in [-32..32], 16u grid) with 3 corridors
        # (East, North, South) that connect into an outer midfield node, while the
        # four room corners are dead-end interiors.
        nid = {}
        idx = 0
        for ix in range(-32, 33):
            for iy in range(-32, 33):
                nid[(ix, iy)] = idx
                idx += 1
        # East corridor (width 9 cells = 128u, length 32 cells = 512u)
        for ix in range(33, 65):
            for iy in range(-4, 5):
                nid[(ix, iy)] = idx
                idx += 1
        # North corridor
        for iy in range(33, 65):
            for ix in range(-4, 5):
                nid[(ix, iy)] = idx
                idx += 1
        # South corridor
        for iy in range(-64, -32):
            for ix in range(-4, 5):
                nid[(ix, iy)] = idx
                idx += 1
        adj = defaultdict(list)
        for (ix, iy), u in nid.items():
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                v = nid.get((ix + di, iy + dj))
                if v is not None:
                    adj[u].append((v, 16.0))
        # Connect outer ends of all 3 corridors to a distant target flag node
        far_flag = idx
        for end_cell in ((64, 0), (0, 64), (0, -64)):
            u = nid[end_cell]
            adj[u].append((far_flag, 256.0))
            adj[far_flag].append((u, 256.0))

        # Adaptive shell advances past the 1024u interior and prunes the 4 room corners -> exactly 3
        self.assertEqual(ctfprofile._count_flag_exits(adj, nid[(0, 0)], target_node=far_flag), 3)

    def test_count_flag_exits_stops_at_narrow_single_doorway_before_downstream_fork(self):
        # Small flag room (192x192) with ONE narrow 96u exit east that forks N/S 512u away.
        nid = {}
        idx = 0
        for ix in range(-6, 7):
            for iy in range(-6, 7):
                nid[(ix, iy)] = idx
                idx += 1
        # Single narrow east corridor (6 cells wide = 80u) from ix=7..32
        for ix in range(7, 33):
            for iy in range(-2, 3):
                nid[(ix, iy)] = idx
                idx += 1
        # Fork north and south at ix=33..37
        for ix in range(33, 38):
            for iy in range(-20, 21):
                nid[(ix, iy)] = idx
                idx += 1
        adj = defaultdict(list)
        for (ix, iy), u in nid.items():
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                v = nid.get((ix + di, iy + dj))
                if v is not None:
                    adj[u].append((v, 16.0))
        far_flag = idx
        for end_cell in ((37, 20), (37, -20)):
            u = nid[end_cell]
            adj[u].append((far_flag, 256.0))
            adj[far_flag].append((u, 256.0))

        # Must report 1 (the single flag-room doorway), not 2 (the downstream fork)
        self.assertEqual(ctfprofile._count_flag_exits(adj, nid[(0, 0)], target_node=far_flag), 1)

    def test_hook_edge_kernel_respects_open_room_and_blocking_wall(self):
        # Convex box room: x in [0, 600], y in [-200, 200], z in [0, 256]
        # Hull 0 (world): inward planes for empty interior
        planes0 = [
            (1, 0, 0, 0), (-1, 0, 0, -600),
            (0, 1, 0, -200), (0, -1, 0, -200),
            (0, 0, 1, 0), (0, 0, -1, -256),
        ]
        # Hull 1 (player +/-16 xy, -24/+32 z): inset by 16 xy, +24 floor, -32 ceil
        planes1 = [
            (1, 0, 0, 16), (-1, 0, 0, -584),
            (0, 1, 0, -184), (0, -1, 0, -184),
            (0, 0, 1, 24), (0, 0, -1, -224),
        ]
        # Build combined plane table + node/clipnode trees
        pn = np.array([[a, b, c] for a, b, c, _ in planes0 + planes1], dtype=np.float64)
        pd = np.array([d for _, _, _, d in planes0 + planes1], dtype=np.float64)
        k = len(planes0)
        nplane = np.arange(k, dtype=np.int64)
        nchild = np.zeros((k, 2), dtype=np.int64)
        for i in range(k):
            nchild[i, 0] = (i + 1) if i + 1 < k else -1   # leaf 0 -> empty (-1)
            nchild[i, 1] = -2                             # leaf 1 -> solid (-2)
        lcont = np.array([-1, -2], dtype=np.int64)

        cplane = np.arange(k, 2 * k, dtype=np.int64)
        cchild = np.zeros((k, 2), dtype=np.int64)
        for i in range(k):
            cchild[i, 0] = (i + 1) if i + 1 < k else -1
            cchild[i, 1] = -2
        roots = np.array([0], dtype=np.int64)

        P = np.array([[64.0, 0.0, 0.0], [500.0, 0.0, 0.0]], dtype=np.float64)
        wp = np.array([0, 1], dtype=np.int64)
        roots0 = np.array([0], dtype=np.int64)
        hu, hv, hd = ctfprofile._build_hook_edges(
            roots, cplane, cchild, roots0, nplane, nchild, lcont, pn, pd, P, wp, 96.0, 1024.0,
            float(ctfprofile.EYE),
        )
        # Both directions (0->1 and 1->0) must have valid hook edges in the open room
        self.assertEqual(set(zip(hu, hv)), {(0, 1), (1, 0)})
        self.assertAlmostEqual(hd[0], 436.0, delta=0.5)

        # Now shrink x_max to 300 so point 1 (x=500) is behind a solid wall -> zero hook edges!
        pd_blocked = pd.copy()
        pd_blocked[1] = -300.0
        pd_blocked[k + 1] = -284.0
        hu2, hv2, _ = ctfprofile._build_hook_edges(
            roots, cplane, cchild, roots0, nplane, nchild, lcont, pn, pd_blocked, P, wp, 96.0, 1024.0,
            float(ctfprofile.EYE),
        )
        self.assertEqual(len(hu2), 0)

    def test_los_multi_blocks_through_func_wall_hull0(self):
        # World hull 0: open box x in [0, 600], y in [-200, 200], z in [0, 256] (empty inside -> leaf 0 = -1)
        # func_wall hull 0: solid slab x in [280, 320], y in [-200, 200], z in [0, 256] (solid inside -> leaf 1 = -2)
        world_planes = [
            (1, 0, 0, 0), (-1, 0, 0, -600),
            (0, 1, 0, -200), (0, -1, 0, -200),
            (0, 0, 1, 0), (0, 0, -1, -256),
        ]
        fwall_planes = [
            (1, 0, 0, 280), (-1, 0, 0, -320),
            (0, 1, 0, -200), (0, -1, 0, -200),
            (0, 0, 1, 0), (0, 0, -1, -256),
        ]
        pn = np.array([[a, b, c] for a, b, c, _ in world_planes + fwall_planes], dtype=np.float64)
        pd = np.array([d for _, _, _, d in world_planes + fwall_planes], dtype=np.float64)
        k = len(world_planes)
        nplane = np.arange(2 * k, dtype=np.int64)
        nchild = np.zeros((2 * k, 2), dtype=np.int64)
        # World tree (nodes 0..k-1): inside all planes -> leaf 0 (-1 empty), outside -> leaf 1 (-2 solid)
        for i in range(k):
            nchild[i, 0] = (i + 1) if i + 1 < k else -1
            nchild[i, 1] = -2
        # func_wall tree (nodes k..2k-1): inside all planes -> leaf 1 (-2 solid), outside -> leaf 0 (-1 empty)
        for i in range(k):
            nchild[k + i, 0] = (k + i + 1) if i + 1 < k else -2
            nchild[k + i, 1] = -1
        lcont = np.array([-1, -2], dtype=np.int64)

        # World-only LOS sees straight across the room
        self.assertTrue(ctfprofile._los_multi(
            np.array([0], dtype=np.int64), nplane, nchild, lcont, pn, pd,
            64.0, 0.0, 46.0, 500.0, 0.0, 32.0,
        ))
        # Adding the func_wall hull-0 root blocks LOS across x=280..320
        self.assertFalse(ctfprofile._los_multi(
            np.array([0, k], dtype=np.int64), nplane, nchild, lcont, pn, pd,
            64.0, 0.0, 46.0, 500.0, 0.0, 32.0,
        ))

    def test_hook_anchor_respects_max_range_cap(self):
        # Tall open box x in [0, 1400], y in [-300, 300], z in [0, 600]
        # A at x=64, B at x=1000 (936u apart): back wall at x=1400 is 1336u from A (> 1024),
        # ceiling at z=600 is > 1080u from A (> 1024) -> no anchor within 1024u!
        def make_box(x_max, z_max):
            planes0 = [
                (1, 0, 0, 0), (-1, 0, 0, -x_max),
                (0, 1, 0, -300), (0, -1, 0, -300),
                (0, 0, 1, 0), (0, 0, -1, -z_max),
            ]
            pn = np.array([[a, b, c] for a, b, c, _ in planes0], dtype=np.float64)
            pd = np.array([d for _, _, _, d in planes0], dtype=np.float64)
            k = len(planes0)
            nplane = np.arange(k, dtype=np.int64)
            nchild = np.zeros((k, 2), dtype=np.int64)
            for i in range(k):
                nchild[i, 0] = (i + 1) if i + 1 < k else -1
                nchild[i, 1] = -2
            lcont = np.array([-1, -2], dtype=np.int64)
            return np.array([0], dtype=np.int64), nplane, nchild, lcont, pn, pd

        roots0, nplane, nchild, lcont, pn, pd = make_box(1400.0, 600.0)
        self.assertFalse(ctfprofile._has_hook_anchor(
            roots0, nplane, nchild, lcont, pn, pd,
            64.0, 0.0, 0.0, 1000.0, 0.0, 0.0, 1024.0, float(ctfprofile.EYE),
        ))
        # Bring the back wall inside 1024u (x_max = 1050 -> 986u from A) -> anchor valid!
        roots0, nplane, nchild, lcont, pn, pd = make_box(1050.0, 600.0)
        self.assertTrue(ctfprofile._has_hook_anchor(
            roots0, nplane, nchild, lcont, pn, pd,
            64.0, 0.0, 0.0, 1000.0, 0.0, 0.0, 1024.0, float(ctfprofile.EYE),
        ))

    def test_format_report_handles_connected_and_disconnected_profiles(self):
        sample = json.loads((REPO_ROOT / 'gallery' / 'profiles' / 'ctf_refs.json').read_text(encoding='utf-8'))
        for row in sample:
            txt = ctfprofile.format_report(row)
            self.assertIn(row['map'], txt)
            self.assertIn('flags:', txt)
            self.assertNotIn('Nones', txt)

    def test_walk_time_graph_accounts_for_swim_and_teleport_costs(self):
        # 0 --(walk 320u)--> 1 --(swim 220u)--> 2 --(tele 0u)--> 3
        adj_walk = {
            0: [(1, 320.0, 'walk')],
            1: [(2, 220.0, 'swim')],
            2: [(3, 0.0, 'tele')],
            3: [],
        }
        adj_t = ctfprofile._build_walk_time_graph(adj_walk)
        wt, _, _ = ctfprofile._dijk_single(adj_t, 0, 3)
        # 320/320 + 220/220 + 0.15 = 2.15s (vs naive distance/320 = 540/320 = 1.6875s)
        self.assertAlmostEqual(wt, 1.0 + 1.0 + ctfprofile.TELE_COST_S, places=6)
        # Adding no-op/slower hook edge on top of adj_t never drops speedup below 1.0
        adj_hook = defaultdict(list, {u: list(es) for u, es in adj_t.items()})
        adj_hook[0].append((3, 5.0, 'hook'))
        ht, _, _ = ctfprofile._dijk_single(adj_hook, 0, 3)
        self.assertAlmostEqual(wt / ht, 1.0, places=6)

    def test_cli_batch_skips_maps_without_flags_and_continues(self):
        sample = json.loads((REPO_ROOT / 'gallery' / 'profiles' / 'ctf_refs.json').read_text(encoding='utf-8'))
        ok_row = dict(sample[0])
        seen_grids = []

        def fake_profile(path, with_hook=True, vantage_grid=128.0):
            seen_grids.append(vantage_grid)
            if 'noflag' in path:
                raise ValueError(f'{path}: missing item_flag_team1 or item_flag_team2')
            row = dict(ok_row)
            row['vantage_grid'] = int(vantage_grid) if float(vantage_grid).is_integer() else vantage_grid
            row['_draw'] = {}
            return row

        with mock.patch.object(ctfprofile, 'ctf_profile', side_effect=fake_profile):
            # Batch run: skips non-CTF map with warning on stderr and succeeds on valid map
            with tempfile.TemporaryDirectory() as td:
                out_json = pathlib.Path(td) / 'out.json'
                buf_out, buf_err = io.StringIO(), io.StringIO()
                with redirect_stdout(buf_out), redirect_stderr(buf_err):
                    rc = ctfprofile.main([
                        'noflag.bsp', 'ctf1.bsp', '--vantage-grid', '256', '--json', str(out_json),
                    ])
                self.assertEqual(rc, 0)
                self.assertIn('warning: skipping', buf_err.getvalue())
                self.assertIn('ctf1', buf_out.getvalue())
                self.assertIn('single-vantage (256u grid)', buf_out.getvalue())
                self.assertEqual(seen_grids, [256.0, 256.0])
                written = json.loads(out_json.read_text(encoding='utf-8'))
                self.assertEqual(len(written), 1)
                self.assertEqual(written[0]['map'], 'ctf1')
                self.assertEqual(written[0]['vantage_grid'], 256)

            # All maps missing flags -> returns non-zero
            buf_out, buf_err = io.StringIO(), io.StringIO()
            with redirect_stdout(buf_out), redirect_stderr(buf_err):
                rc_fail = ctfprofile.main(['noflag.bsp'])
            self.assertEqual(rc_fail, 1)
            self.assertIn('warning: skipping', buf_err.getvalue())

    def test_ctf_profile_rejects_non_ctf_bsp_before_running_vprofile(self):
        def write_min_bsp(path, ent_text):
            ent_bytes = ent_text.encode('latin1')
            # BSP29 header: version (4B) + 15 lumps (offset, length) = 124 bytes
            hdr = bytearray(4 + 15 * 8)
            struct.pack_into('<iii', hdr, 0, 29, len(hdr), len(ent_bytes))
            path.write_bytes(bytes(hdr) + ent_bytes)

        with tempfile.TemporaryDirectory() as td:
            no_flags = pathlib.Path(td) / 'ca_sample.bsp'
            write_min_bsp(no_flags, '{\n"classname" "worldspawn"\n}\n')
            one_flag = pathlib.Path(td) / 'one_flag.bsp'
            write_min_bsp(one_flag, '{\n"classname" "worldspawn"\n}\n{\n"classname" "item_flag_team1"\n}\n')

            with mock.patch.object(ctfprofile.vprofile, 'profile') as mock_vp:
                for p in (no_flags, one_flag):
                    with self.assertRaises(ValueError):
                        ctfprofile.ctf_profile(str(p))
                mock_vp.assert_not_called()

    def test_ctf_profile_and_draw_end_to_end_synthetic_bsp(self):
        # Build a synthetic convex room x in [0, 640], y in [-128, 128], z in [-64, 256]
        # where z < 0 is water (leaf 2 = -3) and z >= 0 is empty (leaf 0 = -1).
        planes0 = [
            (1, 0, 0, 0), (-1, 0, 0, -640),
            (0, 1, 0, -128), (0, -1, 0, -128),
            (0, 0, 1, -64), (0, 0, -1, -256),
            (0, 0, 1, 0),  # plane 6: z >= 0 air, z < 0 water
        ]
        # Hull 1 inset by +/-16 xy, +24 floor, -32 ceiling
        planes1 = [
            (1, 0, 0, 16), (-1, 0, 0, -624),
            (0, 1, 0, -112), (0, -1, 0, -112),
            (0, 0, 1, -40), (0, 0, -1, -224),
        ]
        pn = np.array([[a, b, c] for a, b, c, _ in planes0 + planes1], dtype=np.float64)
        pd = np.array([d for _, _, _, d in planes0 + planes1], dtype=np.float64)
        k0 = len(planes0)
        nplane = np.arange(k0, dtype=np.int64)
        nchild = np.zeros((k0, 2), dtype=np.int64)
        for i in range(6):
            nchild[i, 0] = i + 1
            nchild[i, 1] = -2  # leaf 1 -> solid (-2)
        nchild[6, 0] = -1      # leaf 0 -> empty (-1, z >= 0)
        nchild[6, 1] = -3      # leaf 2 -> water (-3, z < 0)
        lcont = np.array([-1, -2, -3], dtype=np.int64)

        k1 = len(planes1)
        cplane = np.arange(k0, k0 + k1, dtype=np.int64)
        cchild = np.zeros((k1, 2), dtype=np.int64)
        for i in range(k1):
            cchild[i, 0] = (i + 1) if i + 1 < k1 else -1
            cchild[i, 1] = -2

        # Floor grid: x0=0, y0=-96, i in 2..37 (x=40..600), j in 0..12 (y=-88..104)
        # Middle strip i in 18..21 sits in sunken water at z=-48; sides sit at z=0.
        x0, y0 = 0.0, -96.0
        nodes = []
        nid = {}
        for i in range(2, 38):
            f = -48.0 if 18 <= i <= 21 else 0.0
            for j in range(0, 13):
                nid[(i, j)] = len(nodes)
                nodes.append((i, j, f))
        adj = defaultdict(list)
        for (i, j), u in nid.items():
            fu = nodes[u][2]
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                v = nid.get((i + di, j + dj))
                if v is None:
                    continue
                fv = nodes[v][2]
                # Normal walk/drop only (cannot walk up out of 48u water pit without swim edges!)
                if fv <= fu + 18.0:
                    adj[u].append((v, 16.0, 'walk'))

        fake_bsp = SimpleNamespace(
            models=[{'h': [0, 0, 0, 0]}],
            ents=[
                {'classname': 'worldspawn', 'message': 'Synthetic CTF Room'},
                {'classname': 'item_flag_team1', 'origin': '64 0 24'},
                {'classname': 'item_flag_team2', 'origin': '576 0 24'},
                {'classname': 'info_player_team1', 'origin': '48 0 24'},
                {'classname': 'info_player_team2', 'origin': '592 0 24'},
                {'classname': 'weapon_rocketlauncher', 'origin': '320 0 24'},
            ],
            pn=pn, pd=pd, nplane=nplane, nchild=nchild, lcont=lcont,
            cplane=cplane, cchild=cchild,
        )
        # vprofile.build_floor_graph() now supplies water swim edges in _navigation
        colof = {(i, j): [f] for (i, j, f) in nodes}
        nid3 = {(i, j, 0): u for u, (i, j, _) in enumerate(nodes)}
        roots = np.array([0], np.int64)
        S1 = lambda x, y, z: ctfprofile.vprofile._solid1(roots, cplane, cchild, pn, pd, x, y, z)
        LC = lambda x, y, z: ctfprofile.vprofile._leaf(0, nplane, nchild, lcont, pn, pd, x, y, z)
        swim_edges = ctfprofile.vprofile._add_water_swim_edges(adj, nodes, x0, y0, colof, nid3, S1, LC)
        fake_vp = dict(
            floor_area_k=100, travel_median=300, travel_p90=500,
            eff_levels=2.0, dominant_level=0.8, stacked_share=0.0,
            overlook_share=0.1, cross_level_sight=0.1, route_vert_per_1000=50,
            angled_walls=0.0, teleporters=0, pads=0,
            footprint_fill=0.72, headroom_p25=128, headroom_p50=256,
            headroom_p90=304, headroom_ratio=2.38,
            _navigation=dict(bsp=fake_bsp, adjacency=adj, swim_edges=swim_edges),
            _draw=dict(nodes=nodes, x0=x0, y0=y0, R=[True] * len(nodes)),
            _check={},
        )

        with mock.patch.object(ctfprofile.vprofile, 'profile', return_value=fake_vp):
            res = ctfprofile.ctf_profile(
                'synth_ctf.bsp', name='synth_ctf', with_hook=True, vantage_grid=256.0
            )

        # Water swim edges must have bridged the 48u pit so both flags connect on foot
        self.assertGreater(res['swim_edges'], 0)
        self.assertEqual(res['vantage_grid'], 256)
        self.assertTrue(res['walk']['connected'])
        self.assertTrue(res['hook']['connected'])
        self.assertNotIn('model', res['hook'])
        self.assertEqual(res['footprint_fill'], 0.72)
        self.assertEqual(res['headroom_p25'], 128)
        self.assertEqual(res['headroom_p50'], 256)
        self.assertEqual(res['headroom_p90'], 304)
        self.assertEqual(res['headroom_ratio'], 2.38)
        self.assertTrue(res['flags_mutual_los'])
        self.assertEqual(res['title'], 'Synthetic CTF Room')
        self.assertGreaterEqual(res['hook']['speedup_vs_walk'], 1.0)
        report_txt = ctfprofile.format_report(res)
        self.assertIn('synth_ctf', report_txt)
        self.assertIn('single-vantage (256u grid)', report_txt)

        # Exercise draw() and CLI --png / --png-dir PNG output if matplotlib is available
        if importlib.util.find_spec('matplotlib') is not None:
            with tempfile.TemporaryDirectory() as td:
                td_p = pathlib.Path(td)
                out_png = td_p / 'synth_ctf.ctf.png'
                ctfprofile.draw(res, str(out_png))
                self.assertTrue(out_png.is_file())
                self.assertGreater(out_png.stat().st_size, 1000)

                cli_png = td_p / 'figs' / 'custom_ctf.png'
                cli_dir = td_p / 'figs_dir'
                with mock.patch.object(ctfprofile, 'ctf_profile', side_effect=lambda *a, **kw: dict(res)):
                    buf = io.StringIO()
                    with redirect_stdout(buf):
                        rc1 = ctfprofile.main(['synth_ctf.bsp', '--png', str(cli_png)])
                        rc2 = ctfprofile.main(['synth_ctf.bsp', '--png-dir', str(cli_dir)])
                self.assertEqual(rc1, 0)
                self.assertEqual(rc2, 0)
                self.assertTrue(cli_png.is_file(), f'--png must write a file, not a directory: {cli_png}')
                self.assertEqual(cli_png.read_bytes()[:8], b'\x89PNG\r\n\x1a\n')
                dir_png = cli_dir / 'synth_ctf.ctf.png'
                self.assertTrue(dir_png.is_file())
                self.assertEqual(dir_png.read_bytes()[:8], b'\x89PNG\r\n\x1a\n')

        res.pop('_draw')
        payload = json.dumps(res)
        self.assertEqual(json.loads(payload)['map'], 'synth_ctf')

    def test_q2_walk_time_graph_uses_q2_speeds(self):
        cm_q2 = ctfprofile.ctf_model(games.Q2)
        cm_qw = ctfprofile.ctf_model(games.QW)
        self.assertEqual(cm_q2['walk_speed'], 300.0)
        self.assertEqual(cm_q2['swim_speed'], 150.0)
        self.assertEqual(cm_q2['tele_cost_s'], 0.16)
        self.assertEqual(cm_q2['hook_flight_speed'], 650.0)
        self.assertEqual(cm_q2['hook_pull_speed'], 650.0)
        self.assertEqual(cm_q2['hook_hang_dist'], 64.0)
        self.assertEqual(cm_q2['tech_respawn_s'], 60.0)
        self.assertEqual(cm_qw['walk_speed'], 320.0)

        adj_walk = {
            0: [(1, 300.0, 'walk')],
            1: [(2, 150.0, 'swim')],
            2: [(3, 0.0, 'tele')],
            3: [],
        }
        adj_t = ctfprofile._build_walk_time_graph(
            adj_walk,
            walk_speed=cm_q2['walk_speed'],
            swim_speed=cm_q2['swim_speed'],
            tele_cost_s=cm_q2['tele_cost_s'],
        )
        wt, _, _ = ctfprofile._dijk_single(adj_t, 0, 3)
        self.assertAlmostEqual(wt, 1.0 + 1.0 + 0.16, places=6)

    def test_q2_grapple_rejects_sky_and_enforces_64u_hang_and_flight_plus_pull_cost(self):
        # 1. Room x in [0, 512], y in [-128, 128], z in [0, 192]:
        #    A at (64, 0, 0), B at (480, 0, 0) (32u from east wall at x=512, <= 64u hang dist).
        #    When east wall and floor are solid: hook flies from A eye (64,0,46) to solid anchor
        #    within 64u of B torso (480,0,32) and produces an edge costing flight/650 + pull/650.
        # 2. When east wall, ceiling, AND floor are SURF_SKY: hook hits sky and releases -> -1.0!
        # 3. 64u hang-distance check: place B at (320, 0, 0) in a tall open room (x_max=512 is 192u
        #    beyond B, z_max=256 is 224u above B's torso) with sky floor: nearest solid along ray is
        #    192u > 64u from B -> rejected (-1.0); bringing east wall to x=368 (48u <= 64u) -> accepted!
        with tempfile.TemporaryDirectory() as td:
            p_solid = _write_synthetic_q2_ctf_bsp(
                pathlib.Path(td) / 'q2_solid.bsp',
                room=(0.0, -128.0, 0.0, 512.0, 128.0, 192.0),
                flags=[('item_flag_team1', 64, 0, 24), ('item_flag_team2', 480, 0, 24)],
            )
            p_sky = _write_synthetic_q2_ctf_bsp(
                pathlib.Path(td) / 'q2_sky.bsp',
                room=(0.0, -128.0, 0.0, 512.0, 128.0, 192.0),
                flags=[('item_flag_team1', 64, 0, 24), ('item_flag_team2', 480, 0, 24)],
                sky_ceil=True, sky_east=True, sky_floor=True,
            )
            p_far_wall = _write_synthetic_q2_ctf_bsp(
                pathlib.Path(td) / 'q2_far.bsp',
                room=(0.0, -128.0, 0.0, 512.0, 128.0, 256.0),
                flags=[('item_flag_team1', 64, 0, 24), ('item_flag_team2', 320, 0, 24)],
                sky_floor=True,
            )
            p_near_wall = _write_synthetic_q2_ctf_bsp(
                pathlib.Path(td) / 'q2_near.bsp',
                room=(0.0, -128.0, 0.0, 368.0, 128.0, 256.0),
                flags=[('item_flag_team1', 64, 0, 24), ('item_flag_team2', 320, 0, 24)],
                sky_floor=True,
            )

            cm = ctfprofile.ctf_model(games.Q2)
            sbox = games.Q2.standing_box

            def _run_hook(bsp_path, pts):
                B = ctfprofile.vprofile.BSP(str(bsp_path))
                tr = B.tracer
                col = tr.col
                P = np.array(pts, dtype=np.float64)
                wp = np.arange(len(pts), dtype=np.int64)
                fd = float(ctfprofile._q2_grapple_flight_dist(
                    tr.headnodes, tr.model_origins, col.node_planes, col.node_children,
                    col.leaf_firstbrush, col.leaf_numbrushes, col.leafbrushes,
                    col.brush_firstside, col.brush_numsides, col.brush_contents,
                    col.brushside_planes, col.brushside_texinfo, col.texinfo_flags,
                    col.plane_normals, col.plane_dists, col.plane_types,
                    P[0, 0], P[0, 1], P[0, 2], P[1, 0], P[1, 1], P[1, 2],
                    cm['hook_max_range'], cm['eye'], cm['body'], cm['hook_hang_dist'],
                    np.int32(trace.MASK_SOLID), np.int32(trace.SURF_SKY),
                ))
                hu, hv, hp, hf = ctfprofile._build_hook_edges_q2(
                    tr.headnodes, tr.model_origins, col.node_planes, col.node_children,
                    col.leaf_firstbrush, col.leaf_numbrushes, col.leafbrushes,
                    col.brush_firstside, col.brush_numsides, col.brush_contents,
                    col.brushside_planes, col.brushside_texinfo, col.texinfo_flags,
                    col.plane_normals, col.plane_dists, col.plane_types,
                    P, wp, cm['hook_min_range'], cm['hook_max_range'],
                    cm['eye'], cm['body'], cm['hook_hang_dist'],
                    sbox.mins[0], sbox.mins[1], sbox.mins[2],
                    sbox.maxs[0], sbox.maxs[1], sbox.maxs[2],
                    np.int32(trace.MASK_PLAYERSOLID), np.int32(trace.MASK_SOLID), np.int32(trace.SURF_SKY),
                )
                fake_nodes = [(k, 0, float(pt[2])) for k, pt in enumerate(pts)]
                adj_hook, _ = ctfprofile._build_hook_time_graph_q2(
                    defaultdict(list), fake_nodes, P, 0, 1, B, cm,
                )
                return fd, list(hu), list(hv), list(hp), list(hf), adj_hook

            fd_s, hu_s, hv_s, hp_s, hf_s, adj_s = _run_hook(p_solid, [[64.0, 0.0, 0.0], [480.0, 0.0, 0.0]])
            self.assertGreater(fd_s, 400.0)
            self.assertLessEqual(fd_s, 452.0)
            self.assertIn((0, 1), set(zip(hu_s, hv_s)))
            idx01 = list(zip(hu_s, hv_s)).index((0, 1))
            self.assertAlmostEqual(hp_s[idx01], 416.0, delta=0.5)
            self.assertAlmostEqual(hf_s[idx01], fd_s, delta=0.5)
            hook_edges_01 = [t for v, t, kind in adj_s[0] if v == 1 and kind == 'hook']
            self.assertEqual(len(hook_edges_01), 1)
            self.assertAlmostEqual(hook_edges_01[0], (fd_s + 416.0) / 650.0, places=6)
            # Must strictly include flight time (pull alone is 416/650 ~= 0.64s, flight adds > 0.6s)
            self.assertGreater(hook_edges_01[0], 416.0 / 650.0 + 0.6)

            # Sky surfaces release the hook -> rejected (-1.0) and zero edges landing on B
            fd_sky, hu_sky, hv_sky, _, _, adj_sky = _run_hook(p_sky, [[64.0, 0.0, 0.0], [480.0, 0.0, 0.0]])
            self.assertEqual(fd_sky, -1.0)
            self.assertNotIn((0, 1), set(zip(hu_sky, hv_sky)))
            self.assertEqual([t for v, t, k in adj_sky[0] if v == 1 and k == 'hook'], [])

            # > 64u from solid anchor (192u away) -> rejected; <= 64u (48u away) -> accepted
            fd_far, hu_far, hv_far, _, _, adj_far = _run_hook(p_far_wall, [[64.0, 0.0, 0.0], [320.0, 0.0, 0.0]])
            self.assertEqual(fd_far, -1.0)
            self.assertNotIn((0, 1), set(zip(hu_far, hv_far)))
            self.assertEqual([t for v, t, k in adj_far[0] if v == 1 and k == 'hook'], [])

            fd_near, hu_near, hv_near, _, _, adj_near = _run_hook(p_near_wall, [[64.0, 0.0, 0.0], [320.0, 0.0, 0.0]])
            self.assertGreater(fd_near, 290.0)
            self.assertIn((0, 1), set(zip(hu_near, hv_near)))
            near_01 = [t for v, t, k in adj_near[0] if v == 1 and k == 'hook']
            self.assertEqual(len(near_01), 1)
            self.assertAlmostEqual(near_01[0], (fd_near + 256.0) / 650.0, places=6)

    def test_q2_grapple_hooks_target_floor_when_walls_and_ceiling_out_of_range(self):
        # Open room x in [0, 480], y in [-128, 128], z in [0, 256], A=(64,0,0), B=(320,0,0):
        # east wall (160u past B), side walls (128u away), and ceiling (224u above B torso)
        # are all outside the 64u hang radius. Only hooking the solid floor at B succeeds.
        cm = ctfprofile.ctf_model(games.Q2)
        pts = [[64.0, 0.0, 0.0], [320.0, 0.0, 0.0]]
        P = np.array(pts, dtype=np.float64)
        fake_nodes = [(k, 0, float(pt[2])) for k, pt in enumerate(pts)]
        with tempfile.TemporaryDirectory() as td:
            p_solid_floor = _write_synthetic_q2_ctf_bsp(
                pathlib.Path(td) / 'q2_floor_anchor.bsp',
                room=(0.0, -128.0, 0.0, 480.0, 128.0, 256.0),
                flags=[('item_flag_team1', 64, 0, 24), ('item_flag_team2', 320, 0, 24)],
                sky_floor=False,
            )
            p_sky_floor = _write_synthetic_q2_ctf_bsp(
                pathlib.Path(td) / 'q2_floor_anchor_sky.bsp',
                room=(0.0, -128.0, 0.0, 480.0, 128.0, 256.0),
                flags=[('item_flag_team1', 64, 0, 24), ('item_flag_team2', 320, 0, 24)],
                sky_floor=True,
            )

            B_solid = ctfprofile.vprofile.BSP(str(p_solid_floor))
            tr = B_solid.tracer
            col = tr.col
            fd = float(ctfprofile._q2_grapple_flight_dist(
                tr.headnodes, tr.model_origins, col.node_planes, col.node_children,
                col.leaf_firstbrush, col.leaf_numbrushes, col.leafbrushes,
                col.brush_firstside, col.brush_numsides, col.brush_contents,
                col.brushside_planes, col.brushside_texinfo, col.texinfo_flags,
                col.plane_normals, col.plane_dists, col.plane_types,
                P[0, 0], P[0, 1], P[0, 2], P[1, 0], P[1, 1], P[1, 2],
                cm['hook_max_range'], cm['eye'], cm['body'], cm['hook_hang_dist'],
                np.int32(trace.MASK_SOLID), np.int32(trace.SURF_SKY),
            ))
            # Floor ray from (64,0,46) to (320,0,-0.5) hits z=0 near x=317.2 -> flight ~= 257.3u
            self.assertAlmostEqual(fd, 257.3, delta=3.0)
            adj_solid, _ = ctfprofile._build_hook_time_graph_q2(
                defaultdict(list), fake_nodes, P, 0, 1, B_solid, cm,
            )
            hook_edges = [t for v, t, k in adj_solid[0] if v == 1 and k == 'hook']
            self.assertEqual(len(hook_edges), 1)
            self.assertAlmostEqual(hook_edges[0], (fd + 256.0) / 650.0, places=6)

            # Control: turning only the floor into SURF_SKY removes the sole valid anchor
            B_sky = ctfprofile.vprofile.BSP(str(p_sky_floor))
            tr_s = B_sky.tracer
            col_s = tr_s.col
            fd_sky = float(ctfprofile._q2_grapple_flight_dist(
                tr_s.headnodes, tr_s.model_origins, col_s.node_planes, col_s.node_children,
                col_s.leaf_firstbrush, col_s.leaf_numbrushes, col_s.leafbrushes,
                col_s.brush_firstside, col_s.brush_numsides, col_s.brush_contents,
                col_s.brushside_planes, col_s.brushside_texinfo, col_s.texinfo_flags,
                col_s.plane_normals, col_s.plane_dists, col_s.plane_types,
                P[0, 0], P[0, 1], P[0, 2], P[1, 0], P[1, 1], P[1, 2],
                cm['hook_max_range'], cm['eye'], cm['body'], cm['hook_hang_dist'],
                np.int32(trace.MASK_SOLID), np.int32(trace.SURF_SKY),
            ))
            self.assertEqual(fd_sky, -1.0)
            adj_sky, _ = ctfprofile._build_hook_time_graph_q2(
                defaultdict(list), fake_nodes, P, 0, 1, B_sky, cm,
            )
            self.assertEqual([t for v, t, k in adj_sky[0] if v == 1 and k == 'hook'], [])

    def test_q2_grapple_enforces_64u_limit_on_short_solid_hit(self):
        # Same open room x in [0, 480], y in [-128, 128], z in [0, 256], A=(64,0,0), B=(320,0,0)
        # where east wall and ceiling are out of reach, so only the floor ray hits solid geometry.
        # A 15u-high solid curb is cleared by the standing-box pull (z_fly=40 -> box bottom z=16),
        # but intercepts the floor ray before B:
        # - Curb at x in [224, 240]: ray hits top at (234.7, 0, 15), 87.0u from B's torso (> 64u)
        #   -> rejected solely by the 64u hang-distance limit.
        # - Curb at x in [264, 280]: ray hits west face at (264, 0, 9.7), 60.3u from B's torso (<= 64u)
        #   -> accepted with flight (~203.3u) + pull (256u) cost.
        cm = ctfprofile.ctf_model(games.Q2)
        sbox = games.Q2.standing_box
        pts = [[64.0, 0.0, 0.0], [320.0, 0.0, 0.0]]
        P = np.array(pts, dtype=np.float64)
        fake_nodes = [(k, 0, float(pt[2])) for k, pt in enumerate(pts)]
        with tempfile.TemporaryDirectory() as td:
            p_short_curb = _write_synthetic_q2_ctf_bsp(
                pathlib.Path(td) / 'q2_curb_short.bsp',
                room=(0.0, -128.0, 0.0, 480.0, 128.0, 256.0),
                world_boxes=[(224.0, -128.0, 0.0, 240.0, 128.0, 15.0)],
                flags=[('item_flag_team1', 64, 0, 24), ('item_flag_team2', 320, 0, 24)],
            )
            p_near_curb = _write_synthetic_q2_ctf_bsp(
                pathlib.Path(td) / 'q2_curb_near.bsp',
                room=(0.0, -128.0, 0.0, 480.0, 128.0, 256.0),
                world_boxes=[(264.0, -128.0, 0.0, 280.0, 128.0, 15.0)],
                flags=[('item_flag_team1', 64, 0, 24), ('item_flag_team2', 320, 0, 24)],
            )

            B_short = ctfprofile.vprofile.BSP(str(p_short_curb))
            tr = B_short.tracer
            col = tr.col
            # Confirm the player standing box clears the 15u curb (rejection is purely the 64u anchor limit)
            self.assertTrue(bool(ctfprofile._q2_box_clear(
                tr.headnodes, tr.model_origins, col.node_planes, col.node_children,
                col.leaf_firstbrush, col.leaf_numbrushes, col.leafbrushes,
                col.brush_firstside, col.brush_numsides, col.brush_contents,
                col.brushside_planes, col.brushside_texinfo, col.texinfo_flags,
                col.plane_normals, col.plane_dists, col.plane_types,
                P[0, 0], P[0, 1], P[0, 2] + 40.0, P[1, 0], P[1, 1], P[1, 2] + 40.0,
                sbox.mins[0], sbox.mins[1], sbox.mins[2],
                sbox.maxs[0], sbox.maxs[1], sbox.maxs[2],
                np.int32(trace.MASK_PLAYERSOLID),
            )))
            fd_short = float(ctfprofile._q2_grapple_flight_dist(
                tr.headnodes, tr.model_origins, col.node_planes, col.node_children,
                col.leaf_firstbrush, col.leaf_numbrushes, col.leafbrushes,
                col.brush_firstside, col.brush_numsides, col.brush_contents,
                col.brushside_planes, col.brushside_texinfo, col.texinfo_flags,
                col.plane_normals, col.plane_dists, col.plane_types,
                P[0, 0], P[0, 1], P[0, 2], P[1, 0], P[1, 1], P[1, 2],
                cm['hook_max_range'], cm['eye'], cm['body'], cm['hook_hang_dist'],
                np.int32(trace.MASK_SOLID), np.int32(trace.SURF_SKY),
            ))
            self.assertEqual(fd_short, -1.0)
            adj_short, _ = ctfprofile._build_hook_time_graph_q2(
                defaultdict(list), fake_nodes, P, 0, 1, B_short, cm,
            )
            self.assertEqual([t for v, t, k in adj_short[0] if v == 1 and k == 'hook'], [])

            B_near = ctfprofile.vprofile.BSP(str(p_near_curb))
            tr_n = B_near.tracer
            col_n = tr_n.col
            fd_near = float(ctfprofile._q2_grapple_flight_dist(
                tr_n.headnodes, tr_n.model_origins, col_n.node_planes, col_n.node_children,
                col_n.leaf_firstbrush, col_n.leaf_numbrushes, col_n.leafbrushes,
                col_n.brush_firstside, col_n.brush_numsides, col_n.brush_contents,
                col_n.brushside_planes, col_n.brushside_texinfo, col_n.texinfo_flags,
                col_n.plane_normals, col_n.plane_dists, col_n.plane_types,
                P[0, 0], P[0, 1], P[0, 2], P[1, 0], P[1, 1], P[1, 2],
                cm['hook_max_range'], cm['eye'], cm['body'], cm['hook_hang_dist'],
                np.int32(trace.MASK_SOLID), np.int32(trace.SURF_SKY),
            ))
            # Floor ray from (64,0,46) to (320,0,-0.5) hits curb west face at (264,0,9.7) -> flight ~= 203.3u
            self.assertAlmostEqual(fd_near, 203.3, delta=3.0)
            adj_near, _ = ctfprofile._build_hook_time_graph_q2(
                defaultdict(list), fake_nodes, P, 0, 1, B_near, cm,
            )
            near_edges = [t for v, t, k in adj_near[0] if v == 1 and k == 'hook']
            self.assertEqual(len(near_edges), 1)
            self.assertAlmostEqual(near_edges[0], (fd_near + 256.0) / 650.0, places=6)

    def test_q2_grapple_rejects_blocked_pull_and_non_straight_ledge_climb(self):
        # 1. Low lintel z in [50, 192] leaves a 50u gap (< 56u Q2 standing box):
        #    eye (z=46) to torso (z=32) hook ray still reaches solid anchor within 64u of B,
        #    but the player standing box cannot fit along the pull -> rejected.
        # 2. High ledge [160, 384] x [0, 96] under ceiling z=184:
        #    hook ray to ceiling above B clears the ledge lip and lands within 64u of B,
        #    and an up-and-across path would clear, but a straight pull hits the ledge -> rejected.
        cm = ctfprofile.ctf_model(games.Q2)
        with tempfile.TemporaryDirectory() as td:
            p_lintel = _write_synthetic_q2_ctf_bsp(
                pathlib.Path(td) / 'q2_lintel.bsp',
                room=(0.0, -128.0, 0.0, 512.0, 128.0, 192.0),
                world_boxes=[(240.0, -128.0, 50.0, 272.0, 128.0, 192.0)],
                flags=[('item_flag_team1', 64, 0, 24), ('item_flag_team2', 480, 0, 24)],
            )
            p_ledge = _write_synthetic_q2_ctf_bsp(
                pathlib.Path(td) / 'q2_ledge.bsp',
                room=(0.0, -128.0, 0.0, 384.0, 128.0, 184.0),
                world_boxes=[(160.0, -128.0, 0.0, 384.0, 128.0, 96.0)],
                flags=[('item_flag_team1', 64, 0, 24), ('item_flag_team2', 256, 0, 120)],
            )
            for label, bsp_path, pts in (
                ('low_lintel', p_lintel, [[64.0, 0.0, 0.0], [480.0, 0.0, 0.0]]),
                ('blocked_ledge_climb', p_ledge, [[64.0, 0.0, 0.0], [256.0, 0.0, 96.0]]),
            ):
                with self.subTest(case=label):
                    B = ctfprofile.vprofile.BSP(str(bsp_path))
                    tr = B.tracer
                    col = tr.col
                    P = np.array(pts, dtype=np.float64)
                    fd = float(ctfprofile._q2_grapple_flight_dist(
                        tr.headnodes, tr.model_origins, col.node_planes, col.node_children,
                        col.leaf_firstbrush, col.leaf_numbrushes, col.leafbrushes,
                        col.brush_firstside, col.brush_numsides, col.brush_contents,
                        col.brushside_planes, col.brushside_texinfo, col.texinfo_flags,
                        col.plane_normals, col.plane_dists, col.plane_types,
                        P[0, 0], P[0, 1], P[0, 2], P[1, 0], P[1, 1], P[1, 2],
                        cm['hook_max_range'], cm['eye'], cm['body'], cm['hook_hang_dist'],
                        np.int32(trace.MASK_SOLID), np.int32(trace.SURF_SKY),
                    ))
                    self.assertGreater(fd, 0.0, f'{label}: hook ray must still find a valid anchor')
                    fake_nodes = [(k, 0, float(pt[2])) for k, pt in enumerate(pts)]
                    adj_hook, _ = ctfprofile._build_hook_time_graph_q2(
                        defaultdict(list), fake_nodes, P, 0, 1, B, cm,
                    )
                    self.assertEqual(
                        [t for v, t, k in adj_hook[0] if v == 1 and k == 'hook'],
                        [],
                        f'{label}: obstructed straight pull must not produce a grapple edge',
                    )

    def test_q2_ctf_profile_swim_and_teleporter_times_end_to_end(self):
        # 1. Deep water trench (256u wide, 360u deep, CONTENTS_WATER) forces a 360u swim-up
        #    edge (cost = 16 + 360*1.2 = 448u): Q2 150 u/s swim takes +1.49s over 300 u/s walk,
        #    whereas QW 220 u/s swim would take only +0.54s (~0.95s gap).
        # 2. Two rooms separated by a solid wall linked bidirectionally by Q2 misc_teleporter ->
        #    misc_teleporter_dest verify Q2 0.16s teleporter hold time through ctf_profile().
        with tempfile.TemporaryDirectory() as td:
            p_swim = _write_synthetic_q2_ctf_bsp(
                pathlib.Path(td) / 'q2_swim.bsp',
                room=(-320.0, -96.0, -360.0, 320.0, 96.0, 128.0),
                world_boxes=[
                    (-320.0, -96.0, -360.0, -128.0, 96.0, 0.0),
                    (128.0, -96.0, -360.0, 320.0, 96.0, 0.0),
                ],
                extra_brushes=[{
                    'mins': (-128.0, -96.0, -360.0),
                    'maxs': (128.0, 96.0, 0.0),
                    'contents': trace.CONTENTS_WATER | trace.CONTENTS_TRANSLUCENT,
                    'texinfo': 0,
                }],
                flags=[
                    ('item_flag_team1', -224.0, 0.0, 24.0),
                    ('item_flag_team2', 224.0, 0.0, 24.0),
                ],
                team1_spawns=[(-256.0, 0.0, 24.0)],
                team2_spawns=[(256.0, 0.0, 24.0)],
            )
            res_swim = ctfprofile.ctf_profile(str(p_swim), with_hook=False, vantage_grid=128.0)
            self.assertEqual(res_swim['game'], 'q2')
            self.assertGreater(res_swim['swim_edges'], 0)
            self.assertTrue(res_swim['walk']['connected'])
            L12 = res_swim['walk']['f1_to_f2']
            # 360u swim-up climb = 448u on a 'swim' edge: extra time over 300 u/s walk is
            # 448 * (1/150 - 1/300) = +1.493s (vs +0.543s if QW 220 u/s swim were used).
            expected_q2_swim_s = L12 / 300.0 + 448.0 * (1.0 / 150.0 - 1.0 / 300.0)
            self.assertAlmostEqual(res_swim['walk']['f1_to_f2_s'], expected_q2_swim_s, delta=0.25)

            p_tele = _write_synthetic_q2_ctf_bsp(
                pathlib.Path(td) / 'q2_tele.bsp',
                room=(-384.0, -128.0, 0.0, 384.0, 128.0, 160.0),
                world_boxes=[(-64.0, -128.0, 0.0, 64.0, 128.0, 160.0)],
                flags=[
                    ('item_flag_team1', -288.0, 0.0, 24.0),
                    ('item_flag_team2', 288.0, 0.0, 24.0),
                ],
                team1_spawns=[(-320.0, 64.0, 24.0)],
                team2_spawns=[(320.0, 64.0, 24.0)],
                extra_ents=[
                    '{\n"classname" "misc_teleporter"\n"origin" "-160 0 24"\n"target" "to_east"\n}',
                    '{\n"classname" "misc_teleporter_dest"\n"origin" "160 0 24"\n"targetname" "to_east"\n}',
                    '{\n"classname" "misc_teleporter"\n"origin" "160 64 24"\n"target" "to_west"\n}',
                    '{\n"classname" "misc_teleporter_dest"\n"origin" "-160 64 24"\n"targetname" "to_west"\n}',
                ],
            )
            res_tele = ctfprofile.ctf_profile(str(p_tele), with_hook=False, vantage_grid=128.0)
            self.assertEqual(res_tele['game'], 'q2')
            self.assertEqual(res_tele['teleporters'], 2)
            self.assertTrue(res_tele['walk']['connected'])
            expected_t12 = res_tele['walk']['f1_to_f2'] / 300.0 + 0.16
            expected_t21 = res_tele['walk']['f2_to_f1'] / 300.0 + 0.16
            self.assertAlmostEqual(res_tele['walk']['f1_to_f2_s'], expected_t12, delta=0.15)
            self.assertAlmostEqual(res_tele['walk']['f2_to_f1_s'], expected_t21, delta=0.15)

    def test_q2_bsp38_ibsp_and_qbsp_ctf_profile_end_to_end_with_techs_lanes_and_chokes(self):
        # Symmetric two-lane Q2 CTF arena inside build_synthetic_q2_world's [-512, 512]^3 bounds:
        # room x in [-480, 480], y in [-384, 384], z in [0, 256], with solid midfield divider
        # x in [-224, 224], y in [-128, 128], z in [0, 256] separating north (y in [128, 384])
        # and south (y in [-384, -128]) lanes -> 2 flag exits, >= 2 LOS-independent midfield
        # lanes, and no single-vantage choke for both walk and Q2 grapple.
        with tempfile.TemporaryDirectory() as td:
            for qbism, fname in ((False, 'q2_ctf_ibsp.bsp'), (True, 'q2_ctf_qbsp.bsp')):
                with self.subTest(qbism=qbism):
                    bsp_path = _write_synthetic_q2_ctf_bsp(
                        pathlib.Path(td) / fname,
                        room=(-480.0, -384.0, 0.0, 480.0, 384.0, 256.0),
                        world_boxes=[(-224.0, -128.0, 0.0, 224.0, 128.0, 256.0)],
                        flags=[
                            ('item_flag_team1', -416.0, 0.0, 24.0),
                            ('item_flag_team2', 416.0, 0.0, 24.0),
                        ],
                        team1_spawns=[(-416.0, -192.0, 24.0), (-416.0, 192.0, 24.0)],
                        team2_spawns=[(416.0, -192.0, 24.0), (416.0, 192.0, 24.0)],
                        dm_spawns=[
                            (-320.0, -256.0, 24.0), (-320.0, 256.0, 24.0),
                            (320.0, -256.0, 24.0), (320.0, 256.0, 24.0),
                        ],
                        extra_ents=['{\n"classname" "info_player_start"\n"origin" "-416 -256 24"\n}'],
                        items=[
                            ('weapon_rocketlauncher', 0.0, 256.0, 0.0),
                            ('weapon_railgun', 0.0, -256.0, 0.0),
                            ('item_armor_body', -320.0, 0.0, 0.0),
                            ('item_armor_combat', 320.0, 0.0, 0.0),
                            ('item_armor_jacket', -64.0, 256.0, 0.0),
                            ('item_health_mega', 64.0, -256.0, 0.0),
                            ('item_quad', 0.0, 192.0, 0.0),
                            ('item_tech1', -128.0, 256.0, 0.0),
                            ('item_tech2', 128.0, 256.0, 0.0),
                            ('item_tech3', -128.0, -256.0, 0.0),
                            ('item_tech4', 128.0, -256.0, 0.0),
                        ],
                        qbism=qbism,
                    )
                    res = ctfprofile.ctf_profile(str(bsp_path), with_hook=True, vantage_grid=128.0)

                    self.assertEqual(res['game'], 'q2')
                    self.assertEqual(res['walk_speed'], 300.0)
                    self.assertEqual(res['spawns'], {'team1': 2, 'team2': 2, 'dm': 4})
                    self.assertEqual(res['items']['RL'], 1)
                    self.assertEqual(res['items']['RG'], 1)
                    self.assertEqual(res['items']['BA'], 1)
                    self.assertEqual(res['items']['CA'], 1)
                    self.assertEqual(res['items']['JA'], 1)
                    self.assertEqual(res['items']['MH'], 1)
                    self.assertEqual(res['items']['Quad'], 1)
                    for ti in range(1, 5):
                        self.assertEqual(res['items'][f'TECH{ti}'], 1)
                    self.assertEqual(res['techs'], {
                        'placed': 4,
                        'respawn_s': 60.0,
                        'counts': {'TECH1': 1, 'TECH2': 1, 'TECH3': 1, 'TECH4': 1},
                    })
                    self.assertFalse(res['flags_mutual_los'])
                    self.assertGreaterEqual(res['flag_exits'][0], 2)
                    self.assertGreaterEqual(res['flag_exits'][1], 2)
                    self.assertGreater(res['flag_max_los'][0], 200)
                    self.assertGreater(res['flag_max_los'][1], 200)

                    # Walk route: connected, 300 u/s speed, 2 LOS-separated midfield lanes, no single-vantage choke
                    w = res['walk']
                    self.assertTrue(w['connected'])
                    self.assertGreaterEqual(w['mid_los_route_count'], 2)
                    self.assertFalse(w['mid_single_vantage_cuts_all'])
                    self.assertAlmostEqual(w['f1_to_f2_s'], round(w['f1_to_f2'] / 300.0, 1), delta=0.2)

                    # Grapple route: connected, Q2 model, >= 2 LOS-separated midfield lanes
                    h = res['hook']
                    self.assertTrue(h['connected'])
                    self.assertEqual(h['model'], 'q2_grapple')
                    for _sk in ('footprint_fill', 'headroom_p25', 'headroom_p50', 'headroom_p90', 'headroom_ratio'):
                        self.assertIn(_sk, res)
                    self.assertGreater(h['hook_edges'], 0)
                    self.assertGreaterEqual(h['mid_los_route_count'], 2)
                    self.assertFalse(h['mid_single_vantage_cuts_all'])

                    txt = ctfprofile.format_report(res)
                    self.assertTrue(txt.startswith('game: q2\n'), txt[:120])
                    self.assertIn('2v2 initial + 4 dm respawns', txt)
                    self.assertIn('TECH1=1 TECH2=1 TECH3=1 TECH4=1 (60s respawn)', txt)
                    self.assertIn('grapple (Q2):', txt)

                    if not qbism and importlib.util.find_spec('matplotlib') is not None:
                        out_png = pathlib.Path(td) / 'q2_ctf.png'
                        ctfprofile.draw(res, str(out_png))
                        self.assertTrue(out_png.is_file())
                        self.assertEqual(out_png.read_bytes()[:8], b'\x89PNG\r\n\x1a\n')


if __name__ == '__main__':
    unittest.main()
