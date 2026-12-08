"""Self-contained tests for duel spawn diagnostics (duelprofile.py, duel_refs.json)
and duel spawn solver mode (pick_spawns.py --mode duel).

Run from the repository root:
    python3 -m unittest discover -s tests -v
"""
import importlib.util
import json
import math
import pathlib
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
QMAP_DIR = REPO_ROOT / 'qmap'
TESTS_DIR = REPO_ROOT / 'tests'
for p in (str(QMAP_DIR), str(TESTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import pick_spawns  # noqa: E402
from test_checks import MiniGrid  # noqa: E402

HAS_NUMBA = importlib.util.find_spec('numba') is not None
HAS_MATPLOTLIB = importlib.util.find_spec('matplotlib') is not None
if HAS_NUMBA:
    import bsp  # noqa: E402
    import duelprofile  # noqa: E402
    import vprofile  # noqa: E402
    from test_bsp import build_synthetic_ibsp38  # noqa: E402
    from test_rj_plat import _write_synthetic_bsp  # noqa: E402


class TestDuelRefsSchema(unittest.TestCase):
    def test_duel_refs_contains_five_classics_and_dm4_negative_control(self):
        refs_path = REPO_ROOT / 'gallery' / 'profiles' / 'duel_refs.json'
        self.assertTrue(refs_path.is_file(), f'Missing {refs_path}')
        payload = json.loads(refs_path.read_text(encoding='utf-8'))
        self.assertIsInstance(payload, dict)
        self.assertEqual(payload.get('schema_version'), 1)

        tool_hashes = payload.get('tool_sha256')
        self.assertIsInstance(tool_hashes, dict)
        for tool_name in ('duelprofile.py', 'itemprofile.py', 'vprofile.py'):
            h = tool_hashes.get(tool_name, '')
            self.assertEqual(len(h), 64, f'Invalid tool_sha256 for {tool_name}')
            int(h, 16)

        refs = payload.get('maps')
        self.assertIsInstance(refs, list)
        for rec in refs:
            bh = rec.get('bsp_sha256', '')
            self.assertEqual(len(bh), 64, f'Missing/invalid bsp_sha256 for {rec.get("map")}')
            int(bh, 16)
            self.assertTrue(rec.get('source'), f'Missing provenance source for {rec.get("map")}')

        classics = {r['map']: r for r in refs if r.get('role') == 'classic'}
        negatives = {r['map']: r for r in refs if r.get('role') == 'negative_control'}
        self.assertEqual(
            set(classics.keys()),
            {'aerowalk', 'ztndm3', 'dapak12', 'naked3', 'naked4'},
            'duel_refs.json classic pool must contain the exact 5 duel classics',
        )
        self.assertEqual(
            set(negatives.keys()),
            {'dm4'},
            'duel_refs.json negative_control must contain dm4',
        )

        # Classic maps shipping Quad (ztndm3, dapak12) place it on an off-loop RJ-only perch
        # with no eye-level LOS to RA, YA, MH, or either RL.
        for qmap_name in ('ztndm3', 'dapak12'):
            qlist = classics[qmap_name].get('quad_placement', [])
            self.assertEqual(len(qlist), 1, f'Expected 1 QUAD entry on {qmap_name}')
            self.assertTrue(qlist[0]['rj_only'], f'Expected rj_only QUAD on {qmap_name}')
            self.assertFalse(qlist[0]['any_eye_los_to_major'], f'Expected no major-item eye LOS on {qmap_name}')

        # dm4 negative control must sit clearly above classic ceilings on recovery & YA+MH loop
        dm4 = negatives['dm4']['metrics']
        for metric in ('recovery_armor_max_s', 'weapon_plus_armor_max_s',
                       'ya_mh_best_cycle_s', 'ya_mh_to_ra_ya_ratio'):
            classic_max = max(r['metrics'][metric] for r in classics.values())
            self.assertGreater(
                dm4[metric], classic_max,
                f'Expected dm4 {metric}={dm4[metric]} > classic max {classic_max}',
            )

        if HAS_NUMBA:
            for key, (lo, hi, direction, _desc) in duelprofile.REFERENCE.items():
                vals = [r['metrics'][key] for r in classics.values()]
                self.assertEqual(min(vals), lo, f'REFERENCE[{key!r}] lo mismatch vs duel_refs.json')
                self.assertEqual(max(vals), hi, f'REFERENCE[{key!r}] hi mismatch vs duel_refs.json')
                for name, rec in classics.items():
                    grade = duelprofile._grade(rec['metrics'][key], lo, hi, direction)
                    self.assertEqual(grade, 'ok', f'Classic {name} failed {key}: {grade}')


class TestPickSpawnsDuelMode(unittest.TestCase):
    def _build_duel_grid(self):
        """Multi-room arena with baffled quadrants, RA/YA/GA/MH, weapons, and one remote corner."""
        g = MiniGrid(-1024, 1024, -1024, 1024, bot=-128, top=320)
        g.carve((-896, -896, 896, 896), 0, 256)
        # Cross baffles so quadrants have no mutual eye LOS across the center
        g.fill((-128, -512, 128, 512), 0, 256)
        g.fill((-512, -128, 512, 128), 0, 256)
        # Corner pillars for extra sightline breaks
        g.fill((-640, -640, -384, -384), 0, 256)
        g.fill((384, 384, 640, 640), 0, 256)
        g.fill((-640, 384, -384, 640), 0, 256)
        g.fill((384, -640, 640, -384), 0, 256)
        g.spawn(-768, -768, 0, 'sw')

        # Standard duel inventory
        g.item('item_armorInv', 768, 768, 0, 'RA')
        g.item('item_armor2', -768, 768, 0, 'YA')
        g.item('item_armor1', 768, -768, 0, 'GA')
        g.items.append(['item_health', -768, -256, 0, 2, 'MH'])
        g.item('weapon_rocketlauncher', 256, 768, 0, 'RL1')
        g.item('weapon_rocketlauncher', -256, -768, 0, 'RL2')
        g.item('weapon_lightning', -768, 256, 0, 'LG')
        g.item('weapon_supernailgun', 768, -256, 0, 'SNG')
        g.item('item_health', 256, -768, 0, 'H25')
        return g

    def test_duel_mode_selects_compact_set_with_fast_recovery(self):
        g = self._build_duel_grid()
        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / 'duel.json'
            jp.write_text(json.dumps(g.to_dict()), encoding='utf-8')
            res = pick_spawns.solve_spawns(str(jp), mode='duel', count=6, min_dist=320, seeds=120)

        self.assertEqual(res['mode'], 'duel')
        self.assertEqual(res['count'], 6)
        sm = res['summary']
        self.assertEqual(sm['stranded_recovery'], 0, f'Expected 0 stranded recovery spawns: {res["spawns"]}')
        self.assertLessEqual(sm['hot_spawns'], 3, f'Expected <= 3 hot spawns: {res["spawns"]}')
        self.assertIsNotNone(sm['weapon_plus_armor_max_s'])
        self.assertLessEqual(sm['rec_armor_max_s'], pick_spawns.TRAPPED_ARMOR_S)
        self.assertLessEqual(sm['weapon_plus_armor_max_s'], pick_spawns.TRAPPED_COMBO_S)
        self.assertGreaterEqual(sm['min_spacing_3d'], 320.0)
        self.assertGreaterEqual(sm['safe_weapon_race'], 3)

        if HAS_NUMBA:
            # Thresholds and classic ceilings must stay unified between pick_spawns.py and duelprofile.py
            self.assertEqual(pick_spawns.HOT_INTERCEPT_S, duelprofile.HOT_INTERCEPT_S)
            self.assertEqual(pick_spawns.TRAPPED_ARMOR_S, duelprofile.TRAPPED_ARMOR_S)
            self.assertEqual(pick_spawns.TRAPPED_WEAPON_S, duelprofile.TRAPPED_WEAPON_S)
            self.assertEqual(pick_spawns.TRAPPED_RACE_INTERCEPT_S, duelprofile.TRAPPED_RACE_INTERCEPT_S)
            self.assertEqual(pick_spawns.CLASSIC_WEAPON_MAX_S, duelprofile.REFERENCE['recovery_weapon_max_s'][1])
            self.assertEqual(pick_spawns.CLASSIC_ARMOR_MAX_S, duelprofile.REFERENCE['recovery_armor_max_s'][1])
            self.assertEqual(pick_spawns.CLASSIC_COMBO_MAX_S, duelprofile.REFERENCE['weapon_plus_armor_max_s'][1])

        # Verify pairwise spacing >= 320
        sp = res['spawns']
        for i in range(len(sp)):
            for j in range(i + 1, len(sp)):
                d3 = math.dist((sp[i]['x'], sp[i]['y'], sp[i]['z']),
                               (sp[j]['x'], sp[j]['y'], sp[j]['z']))
                self.assertGreaterEqual(d3, 320.0)

    def test_max_mode_matches_legacy_main_output(self):
        # Verify default (--mode max) pick_spawns.py matches pre-PR main (f82962c)
        # byte-for-byte: exact candidate set/order (iterating check.py's reach set
        # directly rather than sorting), best_key, spawn coordinates/angles, and CLI stdout.
        import itertools
        import random

        g = MiniGrid(-384, 384, -384, 384, bot=-64, top=256)
        g.carve((-288, -288, 288, 288), 0, 192)
        g.fill((-48, -160, 48, 160), 0, 192)
        g.fill((-160, -48, 160, 48), 0, 192)
        g.spawn(-192, -192, 0, 'sw')
        g.item('weapon_rocketlauncher', 192, 192, 0, 'RL')

        def run_legacy_main(json_path):
            import contextlib
            import io

            old_argv = sys.argv
            env = {}
            try:
                sys.argv = ['check.py', str(json_path)]
                with contextlib.redirect_stdout(io.StringIO()):
                    exec((QMAP_DIR / 'check.py').read_text(encoding='utf-8'), env)
            finally:
                sys.argv = old_argv
            d, C = env['d'], env['C']
            XMIN, YMIN = env['XMIN'], env['YMIN']
            cols, water_nodes, solid_at = env['cols'], env['water_nodes'], env['solid_at']
            reach = env['bfs'](env['snodes'][0], step=18)
            items_, theme = d['items'], d['theme']

            def mat_under(i, j, z):
                return next((m for a, b, m in cols[i][j] if b == z), None)

            cand = []
            for (i, j, z) in reach:
                if i % 2 or j % 2:
                    continue
                ok = all(
                    (i + di, j + dj, z) in reach and (i + di, j + dj, z) not in water_nodes
                    and mat_under(i + di, j + dj, z) in (None, 'ledge')
                    for di in (-2, -1, 0, 1) for dj in (-2, -1, 0, 1)
                )
                if not ok:
                    continue
                x, y = XMIN + i * C, YMIN + j * C
                if any(
                    math.dist((x, y), it[1:3]) < (192 if it[0].startswith(('weapon', 'item_armor')) or it[4] & 2 else 96)
                    and abs(it[3] - z) < 64
                    for it in items_
                ):
                    continue
                if any(
                    math.dist((x, y), ((t[0][0] + t[0][2]) / 2, (t[0][1] + t[0][3]) / 2)) < 96
                    or math.dist((x, y), (t[2], t[3])) < 96
                    for t in d.get('teleports', []) + d.get('pushes', [])
                ):
                    continue
                cand.append((x, y, z, theme[i][j] or 'passage'))

            def los(a, b):
                xa, ya, za = a[0], a[1], a[2] + 46
                xb, yb, zb = b[0], b[1], b[2] + 46
                n_steps = int(math.dist((xa, ya, za), (xb, yb, zb)) // 4)
                return all(
                    not solid_at(xa + (xb - xa) * t / n_steps, ya + (yb - ya) * t / n_steps, za + (zb - za) * t / n_steps)
                    for t in range(1, n_steps)
                )

            def openness(p):
                best_r, ang = -1, 0
                for a in range(0, 360, 45):
                    r = 0
                    while r < 800 and not solid_at(p[0] + math.cos(math.radians(a)) * r, p[1] + math.sin(math.radians(a)) * r, p[2] + 46):
                        r += 16
                    if r > best_r:
                        best_r, ang = r, a
                return ang

            n_cand = len(cand)
            conf = [set() for _ in range(n_cand)]
            for a_, b_ in itertools.combinations(range(n_cand), 2):
                if math.dist(cand[a_][:3], cand[b_][:3]) < 224 or los(cand[a_], cand[b_]):
                    conf[a_].add(b_)
                    conf[b_].add(a_)
            best = None
            for seed in range(600):
                rnd = random.Random(seed)
                alive = set(range(n_cand))
                sel = []
                while alive:
                    m = min(len(conf[v] & alive) for v in alive)
                    pool = [v for v in alive if len(conf[v] & alive) <= m + 1]
                    v = rnd.choice(pool)
                    sel.append(v)
                    alive -= conf[v] | {v}
                zones_hit = len({cand[v][3] for v in sel})
                dmin = min(math.dist(cand[a_][:3], cand[b_][:3]) for a_, b_ in itertools.combinations(sel, 2))
                key = (len(sel), zones_hit, dmin)
                if best is None or key > best[0]:
                    best = (key, sel)
            spawns_out = [
                dict(x=int(cand[v][0]), y=int(cand[v][1]), z=cand[v][2],
                     angle=openness(cand[v]), zone=cand[v][3])
                for v in best[1]
            ]
            lines = [f"best (count, zones, min spacing): {best[0]} from {n_cand} candidates"]
            for s in spawns_out:
                lines.append(f"    ({s['x']}, {s['y']}, {s['z']}, {s['angle']}, '{s['zone']}'),")
            return best[0], n_cand, spawns_out, lines

        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / 'max_parity.json'
            jp.write_text(json.dumps(g.to_dict()), encoding='utf-8')

            # Confirm fixture exercises unsorted vs. sorted reach ordering
            env = pick_spawns._load_check_env(str(jp))
            cand_unsorted, _ = pick_spawns._build_candidates(env, 192, sort_candidates=False)
            cand_sorted, _ = pick_spawns._build_candidates(env, 192, sort_candidates=True)
            self.assertEqual(len(cand_unsorted), len(cand_sorted))
            self.assertNotEqual(cand_unsorted, cand_sorted)

            legacy_key, legacy_n, legacy_spawns, legacy_lines = run_legacy_main(str(jp))
            res = pick_spawns.solve_spawns(str(jp), mode='max')
            self.assertEqual(res['candidates'], legacy_n)
            self.assertEqual(res['best_key'], legacy_key)
            self.assertEqual(res['spawns'], legacy_spawns)

            # Default CLI invocation (no --mode) must match legacy stdout line-for-line
            proc = subprocess.run(
                [sys.executable, str(QMAP_DIR / 'pick_spawns.py'), str(jp)],
                capture_output=True, text=True, check=True,
            )
            self.assertEqual(proc.stdout.splitlines(), legacy_lines)

    def test_duel_mode_cli_and_json_output(self):
        g = self._build_duel_grid()
        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / 'duel.json'
            out_json = pathlib.Path(td) / 'picked.json'
            jp.write_text(json.dumps(g.to_dict()), encoding='utf-8')
            proc = subprocess.run(
                [sys.executable, str(QMAP_DIR / 'pick_spawns.py'), str(jp),
                 '--mode', 'duel', '--count', '6', '--seeds', '80', '--json', str(out_json)],
                capture_output=True, text=True, check=True,
            )
            self.assertIn('duel spawns:', proc.stdout)
            self.assertIn('duel per-spawn diagnostics:', proc.stdout)
            data = json.loads(out_json.read_text(encoding='utf-8'))
            self.assertEqual(data['mode'], 'duel')
            self.assertEqual(data['count'], 6)
            self.assertEqual(data['summary']['recovery_warnings'], [])
            self.assertNotIn('WARNING:', proc.stdout)

    def test_duel_mode_warns_when_recovery_exceeds_classic_ceiling(self):
        # Single YA in one far corner of a baffled 1792x1792 arena forces at least one
        # spawn's armor / weapon+armor recovery above the five-classic ceilings (3.43s / 3.89s).
        g = self._build_duel_grid()
        g.items = [it for it in g.items if it[0] != 'item_armor1']  # remove GA, leaving only NW YA
        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / 'duel_sparse_armor.json'
            out_json = pathlib.Path(td) / 'picked.json'
            jp.write_text(json.dumps(g.to_dict()), encoding='utf-8')
            proc = subprocess.run(
                [sys.executable, str(QMAP_DIR / 'pick_spawns.py'), str(jp),
                 '--mode', 'duel', '--count', '6', '--seeds', '80', '--json', str(out_json)],
                capture_output=True, text=True, check=True,
            )
            data = json.loads(out_json.read_text(encoding='utf-8'))
            sm = data['summary']
            self.assertGreater(sm['rec_armor_max_s'], pick_spawns.CLASSIC_ARMOR_MAX_S)
            self.assertTrue(any(w.startswith('armor ') for w in sm['recovery_warnings']))
            self.assertIn('WARNING: worst-spawn recovery exceeds classic duel ceiling', proc.stdout)

    def test_duel_mode_flags_and_drops_one_way_pit_candidates(self):
        # Main floor at z=0 with RL + YA + RA, plus a one-way drop pit at z=-128 (no exit).
        g = MiniGrid(-512, 512, -512, 512, bot=-192, top=256)
        g.carve((-384, -384, 384, 384), 0, 192)
        # Carve a deep one-way pit in the west wing (drop 128u > jump height, no stairs out)
        g.carve((-384, -384, -128, 384), -128, 192)
        g.spawn(256, 256, 0, 'main')
        g.item('item_armorInv', 320, 320, 0, 'RA')
        g.item('item_armor2', 320, -320, 0, 'YA')
        g.item('weapon_rocketlauncher', 64, 0, 0, 'RL')

        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / 'one_way_pit.json'
            jp.write_text(json.dumps(g.to_dict()), encoding='utf-8')

            env = pick_spawns._load_check_env(str(jp))
            cand, reach = pick_spawns._build_candidates(env, 192, sort_candidates=True)
            los = pick_spawns._los_fn(env)
            cmetrics, avail = pick_spawns._evaluate_duel_candidates(env, cand, reach, los)
            self.assertEqual(avail, {'has_weapon': True, 'has_armor': True})

            pit_metrics = [m for c, m in zip(cand, cmetrics) if c[2] == -128]
            self.assertTrue(pit_metrics, 'Expected candidate spots inside the one-way pit')
            for pm in pit_metrics:
                self.assertIsNone(pm['rec_weapon_s'])
                self.assertIsNone(pm['rec_armor_s'])
                self.assertTrue(pm['stranded'])
                self.assertTrue(pm['trapped'])

            # Ask for more spawns than can fit on the main floor alone: pit spots must still be excluded
            res = pick_spawns.solve_spawns(str(jp), mode='duel', count=8, min_dist=256, seeds=80)
            self.assertGreater(res['summary']['dropped_unreachable_recovery'], 0)
            self.assertGreater(res['count'], 0)
            for sp in res['spawns']:
                self.assertEqual(sp['z'], 0, f'Solver picked one-way pit spawn: {sp}')
                self.assertIsNotNone(sp['duel']['rec_weapon_s'])
                self.assertIsNotNone(sp['duel']['rec_armor_s'])

    def test_duel_mode_no_items_does_not_false_flag_unreachable(self):
        g = MiniGrid(-512, 512, -512, 512, bot=-64, top=256)
        g.carve((-384, -384, 384, 384), 0, 192)
        g.fill((-64, -192, 64, 192), 0, 192)
        g.spawn(-256, -256, 0, 'main')

        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / 'no_items.json'
            jp.write_text(json.dumps(g.to_dict()), encoding='utf-8')
            res = pick_spawns.solve_spawns(str(jp), mode='duel', count=4, min_dist=256, seeds=60)

        self.assertGreater(res['count'], 0)
        sm = res['summary']
        self.assertEqual(sm['dropped_unreachable_recovery'], 0)
        self.assertEqual(sm['stranded_recovery'], 0)
        self.assertEqual(sm['trapped_recovery'], 0)
        self.assertEqual(sm['recovery_warnings'], [])

    def test_duel_mode_warns_when_combo_unreachable_across_split_pits(self):
        # Main deck at z=0 can drop into west pit (RL only) OR east pit (YA only),
        # so individual weapon and armor are reachable from z=0, but weapon+armor combo is None.
        g = MiniGrid(-512, 512, -384, 384, bot=-192, top=256)
        g.carve((-384, -256, 384, 256), 0, 192)
        g.carve((-384, -256, -192, 256), -128, 192)  # west one-way pit (RL)
        g.carve((192, -256, 384, 256), -128, 192)    # east one-way pit (YA)
        g.spawn(0, 0, 0, 'mid')
        g.item('weapon_rocketlauncher', -288, 0, -128, 'RL')
        g.item('item_armor2', 288, 0, -128, 'YA')

        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / 'split_pits.json'
            jp.write_text(json.dumps(g.to_dict()), encoding='utf-8')
            res = pick_spawns.solve_spawns(str(jp), mode='duel', count=4, min_dist=192, seeds=60)

        self.assertGreater(res['count'], 0)
        sm = res['summary']
        self.assertEqual(sm['stranded_recovery'], res['count'])
        self.assertTrue(
            any(w.startswith('weapon+armor unreachable') for w in sm['recovery_warnings']),
            f'Expected unreachable combo warning, got: {sm["recovery_warnings"]}',
        )
        for sp in res['spawns']:
            self.assertEqual(sp['z'], 0)
            self.assertIsNone(sp['duel']['weapon_plus_armor_s'])
            self.assertTrue(sp['duel']['stranded'])

    def test_duel_mode_all_candidates_dropped_warning_direction(self):
        # Central pedestal at z=128 holds spawn + RL + YA (all within item_radius so no
        # candidates spawn there), dropping one-way into a z=0 pit where every candidate
        # sits and cannot walk back up to either weapon or armor.
        g = MiniGrid(-384, 384, -384, 384, bot=-64, top=320)
        g.carve((-320, -320, 320, 320), 0, 256)
        g.fill((-64, -64, 64, 64), 0, 128)
        g.spawn(0, 0, 128, 'pedestal')
        g.item('weapon_rocketlauncher', -32, 0, 128, 'RL')
        g.item('item_armor2', 32, 0, 128, 'YA')

        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / 'all_pit.json'
            jp.write_text(json.dumps(g.to_dict()), encoding='utf-8')
            res = pick_spawns.solve_spawns(str(jp), mode='duel', count=4, min_dist=192, seeds=40)

        self.assertEqual(res['count'], 0)
        self.assertEqual(res['spawns'], [])
        sm = res['summary']
        dropped = sm['dropped_unreachable_recovery']
        self.assertGreater(dropped, 0)
        self.assertEqual(
            sm['recovery_warnings'],
            [f'none of {dropped} candidate(s) can walk to both a viable weapon and YA/GA'],
        )


@unittest.skipUnless(HAS_NUMBA, 'numba required for duelprofile tests')
class TestDuelProfile(unittest.TestCase):
    def test_dm_spawn_counting_sound_los_and_recovery_margin(self):
        # Long room x in [0, 1600], y in [0, 512], z in [0, 256]
        # Divider wall at x in [480, 544], y in [0, 384] leaving a doorway at y in [384, 512].
        # RA at (128, 128, 0):
        #   - S0 at (320, 128, 0): direct LOS from RA, within 1000u, hot spawn
        #   - S1 at (768, 128, 0): behind divider wall -> NO direct LOS from RA, within 1000u (d=640u)
        #   - S2 at (1472, 128, 0): far east -> beyond 1000u from RA (d=1344u), next to RL1 & YA1
        # Plus 1 info_player_start (must be counted separately from info_player_deathmatch).
        with tempfile.TemporaryDirectory() as td:
            bsp_path = pathlib.Path(td) / 'duel_basic.bsp'
            _write_synthetic_bsp(
                bsp_path,
                room=(0.0, 0.0, 0.0, 1600.0, 512.0, 256.0),
                world_boxes=[(480.0, 0.0, 0.0, 544.0, 384.0, 256.0)],
                spawns=[
                    (320.0, 128.0, 24.0),
                    (768.0, 128.0, 24.0),
                    (1472.0, 128.0, 24.0),
                ],
                extra_ents=[
                    '{\n"classname" "info_player_start"\n"origin" "128 384 24"\n}\n',
                ],
                items=[
                    ('item_armorInv', 128.0, 128.0, 0.0),
                    ('item_armor2', 1472.0, 256.0, 0.0),
                    ('item_health', 128.0, 256.0, 0.0, 2),  # MH on west side beside RA
                    ('weapon_rocketlauncher', 1472.0, 384.0, 0.0),
                    ('weapon_lightning', 800.0, 256.0, 0.0),
                ],
            )
            rep, _prep = duelprofile.duel_profile(bsp_path, rj=False)

        m = rep['metrics']
        self.assertEqual(m['dm_spawns'], 3)
        self.assertEqual(m['resolved_dm_spawns'], 3)
        self.assertEqual(m['info_player_start_count'], 1)
        self.assertEqual(m['audible_from_ra_count'], 2)  # S0 (192u) and S1 (640u), not S2 (1344u)
        self.assertEqual(m['direct_los_from_ctrl_count'], 1)

        by_id = {s['id']: s for s in rep['spawns']}
        # S0: direct LOS from RA, hot, loses race to LG/RL
        self.assertTrue(by_id['S0']['direct_los_from_ra'])
        self.assertTrue(by_id['S0']['hot_spawn'])
        self.assertEqual(by_id['S0']['time_to_los_s'], 0.0)
        # S1: behind divider, audible from RA, no direct RA LOS
        self.assertFalse(by_id['S1']['direct_los_from_ra'])
        self.assertTrue(by_id['S1']['audible_from_ra'])
        self.assertGreater(by_id['S1']['time_to_los_s'], 0.0)
        # S2: far east, beyond 1000u from RA, right next to RL1 & YA1 -> fast recovery & positive race margin
        self.assertFalse(by_id['S2']['audible_from_ra'])
        self.assertLess(by_id['S2']['recovery_viable_weapon']['walk_s'], 1.2)
        self.assertLess(by_id['S2']['recovery_armor']['walk_s'], 0.8)
        self.assertGreater(by_id['S2']['recovery_viable_weapon']['race_margin_s'], 0.0)

    def test_ya_mh_sheltered_vs_ra_overlooked_comeback_loop(self):
        # Room x in [0, 896], y in [0, 640], z in [0, 320]:
        # Elevated RA balcony on north edge: box (0, 448, 0, 896, 640, 128) -> floor at z=128
        # overlooking the central lower court y in [192, 448] at z=0 (dz = 128 >= 64).
        # Full-width south corridor y in [0, 160] separated by a curtain wall (128..768, y=160..192)
        # plus L-baffle sightline shields at (0..192, y=256..288) and (704..896, y=256..288) so the
        # north RA balcony cannot see diagonally into the south tunnel or YA/MH endpoints, while
        # players can still walk freely between the south tunnel and the central court.
        # Case A (tunnel_plug): plugging x in [416, 480], y in [0, 160] forces YA <-> MH out into
        #   the central court directly under RA's dominant overlook.
        # Case B (open tunnel): removing tunnel_plug lets YA <-> MH run 100% sheltered from RA!
        balcony = (0.0, 448.0, 0.0, 896.0, 640.0, 128.0)
        curtain = (128.0, 160.0, 0.0, 768.0, 192.0, 320.0)
        west_baffle = (0.0, 256.0, 0.0, 224.0, 288.0, 320.0)
        east_baffle = (672.0, 256.0, 0.0, 896.0, 288.0, 320.0)
        tunnel_plug = (416.0, 0.0, 0.0, 480.0, 160.0, 320.0)

        common_items = [
            ('item_armorInv', 448.0, 528.0, 128.0),               # RA on z=128 balcony
            ('item_armor2', 80.0, 80.0, 0.0),                     # YA in SW sheltered tunnel
            ('item_health', 816.0, 80.0, 0.0, 2),                 # MH in SE sheltered tunnel
            ('weapon_rocketlauncher', 80.0, 352.0, 0.0),
            ('weapon_lightning', 816.0, 352.0, 0.0),
        ]
        common_spawns = [
            (80.0, 80.0, 24.0),
            (816.0, 80.0, 24.0),
            (448.0, 528.0, 152.0),  # seed reachability on balcony too
        ]

        with tempfile.TemporaryDirectory() as td:
            bsp_exposed = pathlib.Path(td) / 'exposed.bsp'
            bsp_sheltered = pathlib.Path(td) / 'sheltered.bsp'
            _write_synthetic_bsp(
                bsp_exposed,
                room=(0.0, 0.0, 0.0, 896.0, 640.0, 320.0),
                world_boxes=[balcony, curtain, west_baffle, east_baffle, tunnel_plug],
                spawns=common_spawns,
                items=common_items,
            )
            _write_synthetic_bsp(
                bsp_sheltered,
                room=(0.0, 0.0, 0.0, 896.0, 640.0, 320.0),
                world_boxes=[balcony, curtain, west_baffle, east_baffle],
                spawns=common_spawns,
                items=common_items,
            )
            rep_exp, _ = duelprofile.duel_profile(bsp_exposed, rj=False)
            rep_sh, _ = duelprofile.duel_profile(bsp_sheltered, rj=False)

        lp_exp = rep_exp['ya_mh_loops'][0]
        lp_sh = rep_sh['ya_mh_loops'][0]

        # Both cases hide YA and MH endpoints themselves behind the west/east shields
        self.assertFalse(lp_exp['ya_seen_by_ra_overlook'])
        self.assertFalse(lp_exp['mh_seen_by_ra_overlook'])
        # Exposed case must cross RA's overlook -> no sheltered route exists
        self.assertGreater(lp_exp['shortest_exposure_ra_overlook']['ya_to_mh'], 0.0)
        self.assertFalse(lp_exp['sheltered_without_ra_overlook'])
        self.assertIsNone(lp_exp['sheltered_cycle_ra_overlook_s'])
        # Sheltered case has an unexposed south corridor -> sheltered route succeeds!
        self.assertTrue(lp_sh['sheltered_without_ra_overlook'])
        self.assertIsNotNone(lp_sh['sheltered_cycle_ra_overlook_s'])
        self.assertEqual(lp_sh['shortest_exposure_ra_overlook']['ya_to_mh'], 0.0)

    def test_time_to_los_strips_rj_health_penalty(self):
        # Room split by a 160u wall-ledge: RA at west floor (z=0) cannot walk up to the
        # z=160 overlook deck, so gaining LOS onto east spawn S0 requires one RJ hop.
        # Physical time_to_los_s must be invariant to rj_health_cost * rj_health_weight.
        with tempfile.TemporaryDirectory() as td:
            bsp_path = pathlib.Path(td) / 'rj_tlos.bsp'
            _write_synthetic_bsp(
                bsp_path,
                room=(0.0, 0.0, 0.0, 896.0, 384.0, 384.0),
                world_boxes=[(288.0, 0.0, 0.0, 448.0, 384.0, 160.0)],
                spawns=[
                    (704.0, 192.0, 24.0),   # S0: east floor, hidden from RA
                    (368.0, 192.0, 184.0),  # S1: seeds walk reachability on z=160 ledge
                    (128.0, 192.0, 24.0),   # S2: seeds walk reachability on west floor
                ],
                items=[
                    ('item_armorInv', 192.0, 192.0, 0.0),
                ],
            )
            rep_pen, _ = duelprofile.duel_profile(
                bsp_path, rj=True, rj_health_cost=40.0, rj_health_weight=4.0,
            )
            rep_zero, _ = duelprofile.duel_profile(
                bsp_path, rj=True, rj_health_cost=0.0, rj_health_weight=0.0,
            )
        t_pen = {s['id']: s['time_to_los_s'] for s in rep_pen['spawns']}['S0']
        t_zero = {s['id']: s['time_to_los_s'] for s in rep_zero['spawns']}['S0']
        self.assertIsNotNone(t_pen)
        self.assertGreater(t_pen, 0.0)
        self.assertEqual(t_pen, t_zero)

    def test_ya_mh_best_cycle_uses_true_fastest_with_multiple_yas(self):
        # Two YAs: YA1 sits right next to MH in the open court under RA's balcony (fast,
        # NOT sheltered from RA overlook), while YA2 sits farther away in the sheltered
        # south corridor (slower, sheltered). ya_mh_best_cycle_s must report the true
        # minimum (YA1), while ya_mh_sheltered_available / ya_mh_sheltered_overlook_cycle_s
        # still report the sheltered YA2 loop.
        balcony = (0.0, 448.0, 0.0, 896.0, 640.0, 128.0)
        curtain = (128.0, 160.0, 0.0, 768.0, 192.0, 320.0)
        west_baffle = (0.0, 256.0, 0.0, 224.0, 288.0, 320.0)
        east_baffle = (672.0, 256.0, 0.0, 896.0, 288.0, 320.0)
        with tempfile.TemporaryDirectory() as td:
            bsp_path = pathlib.Path(td) / 'two_ya.bsp'
            _write_synthetic_bsp(
                bsp_path,
                room=(0.0, 0.0, 0.0, 896.0, 640.0, 320.0),
                world_boxes=[balcony, curtain, west_baffle, east_baffle],
                spawns=[
                    (80.0, 80.0, 24.0),
                    (816.0, 80.0, 24.0),
                    (448.0, 528.0, 152.0),
                ],
                items=[
                    ('item_armorInv', 448.0, 528.0, 128.0),   # RA on balcony
                    ('item_armor2', 640.0, 320.0, 0.0),       # YA1: exposed in court, close to MH
                    ('item_armor2', 80.0, 80.0, 0.0),         # YA2: far SW sheltered tunnel
                    ('item_health', 816.0, 80.0, 0.0, 2),     # MH: SE sheltered tunnel
                ],
            )
            rep, _ = duelprofile.duel_profile(bsp_path, rj=False)

        by_ya = {lp['ya_id']: lp for lp in rep['ya_mh_loops']}
        self.assertFalse(by_ya['YA1']['sheltered_without_ra_overlook'])
        self.assertTrue(by_ya['YA2']['sheltered_without_ra_overlook'])
        self.assertLess(by_ya['YA1']['shortest_cycle_s'], by_ya['YA2']['shortest_cycle_s'])
        m = rep['metrics']
        self.assertEqual(m['ya_mh_best_cycle_s'], by_ya['YA1']['shortest_cycle_s'])
        self.assertTrue(m['ya_mh_sheltered_available'])
        self.assertEqual(m['ya_mh_sheltered_overlook_cycle_s'], by_ya['YA2']['sheltered_cycle_ra_overlook_s'])

    def test_cli_json_png_and_missing_items_graceful(self):
        with tempfile.TemporaryDirectory() as td:
            bsp_path = pathlib.Path(td) / 'minimal.bsp'
            out_json = pathlib.Path(td) / 'minimal.duel.json'
            out_png = pathlib.Path(td) / 'minimal.duel.png'
            _write_synthetic_bsp(
                bsp_path,
                room=(0.0, 0.0, 0.0, 512.0, 512.0, 256.0),
                spawns=[(96.0, 96.0, 24.0), (416.0, 416.0, 24.0)],
                items=[('weapon_rocketlauncher', 256.0, 256.0, 0.0)],
            )
            cmd = [
                sys.executable, str(QMAP_DIR / 'duelprofile.py'), str(bsp_path),
                '--no-rj', '--json', str(out_json),
            ]
            if HAS_MATPLOTLIB:
                cmd += ['--png', str(out_png)]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
            self.assertEqual(proc.returncode, 0)
            self.assertIn('duel profile of minimal', proc.stdout)

            payload = json.loads(out_json.read_text(encoding='utf-8'))
            self.assertEqual(payload['schema_version'], 1)
            self.assertEqual(len(payload['maps']), 1)
            m = payload['maps'][0]['metrics']
            self.assertEqual(m['dm_spawns'], 2)
            self.assertEqual(m['trapped_recovery_count'], 0)
            self.assertIsNone(m['ya_mh_best_cycle_s'])
            self.assertIsNone(m['intercept_min_median_s'])
            if HAS_MATPLOTLIB:
                self.assertTrue(out_png.is_file() and out_png.stat().st_size > 1000)

    def test_trapped_recovery_flags_spawn_in_one_way_pit(self):
        # Upper deck at z=128 (x in [256, 896]) holding RA, YA, RL and spawn S0,
        # overlooking a one-way pit at z=0 (x in [0, 256]) containing spawn S1.
        # S1 is walk-reachable via the 128u drop from S0, but cannot walk back up to RL or YA.
        with tempfile.TemporaryDirectory() as td:
            bsp_path = pathlib.Path(td) / 'one_way_pit.bsp'
            _write_synthetic_bsp(
                bsp_path,
                room=(0.0, 0.0, 0.0, 896.0, 512.0, 320.0),
                world_boxes=[(256.0, 0.0, 0.0, 896.0, 512.0, 128.0)],
                spawns=[
                    (448.0, 256.0, 152.0),  # S0: upper deck (can walk to RL & YA)
                    (128.0, 256.0, 24.0),   # S1: one-way pit (cannot reach RL or YA)
                ],
                items=[
                    ('item_armorInv', 768.0, 128.0, 128.0),
                    ('item_armor2', 576.0, 384.0, 128.0),
                    ('weapon_rocketlauncher', 576.0, 128.0, 128.0),
                ],
            )
            rep, _ = duelprofile.duel_profile(bsp_path, rj=False)

        by_id = {s['id']: s for s in rep['spawns']}
        self.assertIsNotNone(by_id['S0']['recovery_viable_weapon']['walk_s'])
        self.assertIsNotNone(by_id['S0']['recovery_armor']['walk_s'])
        self.assertFalse(by_id['S0']['trapped_recovery'])

        self.assertIsNone(by_id['S1']['recovery_viable_weapon']['walk_s'])
        self.assertIsNone(by_id['S1']['recovery_armor']['walk_s'])
        self.assertTrue(by_id['S1']['trapped_recovery'])
        self.assertEqual(rep['metrics']['trapped_recovery_count'], 1)

    def test_duelprofile_rejects_q2_bsp38_with_unsupported_version_error(self):
        with tempfile.TemporaryDirectory() as td:
            ibsp_path = pathlib.Path(td) / 'duel_q2.bsp'
            ibsp_path.write_bytes(build_synthetic_ibsp38())
            qbsp_path = pathlib.Path(td) / 'duel_qbsp.bsp'
            qbsp_path.write_bytes(build_synthetic_ibsp38(qbism=True))

            for target_path, expected_label in ((ibsp_path, 'IBSP:38'), (qbsp_path, 'QBSP:38')):
                with self.subTest(target=expected_label):
                    with self.assertRaises(bsp.UnsupportedBSPVersionError) as ctx_prep:
                        duelprofile.prepare(target_path, rj=False)
                    self.assertIn(target_path.name, str(ctx_prep.exception))
                    self.assertIn(expected_label, str(ctx_prep.exception))

                    with self.assertRaises(bsp.UnsupportedBSPVersionError) as ctx_prof:
                        duelprofile.duel_profile(target_path, rj=False)
                    self.assertIn(target_path.name, str(ctx_prof.exception))
                    self.assertIn(expected_label, str(ctx_prof.exception))

            # Defense in depth: analyze() also refuses a pre-loaded Q2 vprofile.BSP
            q2_bsp = vprofile.BSP(str(ibsp_path))
            with self.assertRaises(bsp.UnsupportedBSPVersionError) as ctx_an:
                duelprofile.analyze({'bsp': q2_bsp})
            self.assertIn(ibsp_path.name, str(ctx_an.exception))
            self.assertIn('IBSP:38', str(ctx_an.exception))

            # CLI exits 2 with clear file + version message on stderr
            proc = subprocess.run(
                [sys.executable, str(QMAP_DIR / 'duelprofile.py'), str(ibsp_path), '--no-rj'],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(proc.returncode, 2, msg=f'stdout={proc.stdout!r}\nstderr={proc.stderr!r}')
            self.assertIn(ibsp_path.name, proc.stderr)
            self.assertIn('IBSP:38', proc.stderr)
            self.assertNotIn('Traceback', proc.stderr)


if __name__ == '__main__':
    unittest.main()
