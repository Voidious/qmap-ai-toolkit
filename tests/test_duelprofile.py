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
    import games  # noqa: E402
    import trace  # noqa: E402
    import vprofile  # noqa: E402
    from test_rj_plat import _write_synthetic_bsp  # noqa: E402
    from test_trace import build_synthetic_q2_world  # noqa: E402


def _write_synthetic_q2_duel_bsp(path, *, room, world_boxes=(), spawns=(), items=(), extra_ents=(), qbism=False):
    """Write a self-contained synthetic Q2 IBSP:38 or QBSP:38 room for duelprofile tests."""
    x0, y0, z0, x1, y1, z1 = [float(v) for v in room]
    wall = 16.0

    def _solid(ax, ay, az, bx, by, bz):
        return {'mins': (float(ax), float(ay), float(az)),
                'maxs': (float(bx), float(by), float(bz)),
                'contents': trace.CONTENTS_SOLID}

    brushes = [
        _solid(x0 - wall, y0 - wall, z0 - wall, x1 + wall, y1 + wall, z0),
        _solid(x0 - wall, y0 - wall, z1, x1 + wall, y1 + wall, z1 + wall),
        _solid(x0 - wall, y0 - wall, z0, x0, y1 + wall, z1),
        _solid(x1, y0 - wall, z0, x1 + wall, y1 + wall, z1),
        _solid(x0, y0 - wall, z0, x1, y0, z1),
        _solid(x0, y1, z0, x1, y1 + wall, z1),
    ]
    for box in world_boxes:
        brushes.append(_solid(*box))

    ent_blocks = ['{\n"classname" "worldspawn"\n"message" "Synthetic Q2 Duel"\n}']
    for sx, sy, sz in spawns:
        ent_blocks.append(f'{{\n"classname" "info_player_deathmatch"\n"origin" "{sx:g} {sy:g} {sz:g}"\n"angle" "0"\n}}')
    for ent_str in extra_ents:
        ent_blocks.append(ent_str.strip())
    for cls, ix, iy, floor_z in items:
        oz = float(floor_z) + 16.0
        ent_blocks.append(f'{{\n"classname" "{cls}"\n"origin" "{ix:g} {iy:g} {oz:g}"\n}}')
    ents_text = '\n'.join(ent_blocks) + '\n\x00'
    bf = build_synthetic_q2_world(brushes, entities_text=ents_text, qbism=qbism)
    pathlib.Path(path).write_bytes(bytes(bf._data))
    return pathlib.Path(path)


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

    def test_q2_duel_refs_schema_and_bands(self):
        refs_path = REPO_ROOT / 'gallery' / 'profiles' / 'q2_duel_refs.json'
        self.assertTrue(refs_path.is_file(), f'Missing {refs_path}')
        payload = json.loads(refs_path.read_text(encoding='utf-8'))
        self.assertEqual(payload.get('schema_version'), 1)
        self.assertEqual(payload.get('game'), 'q2')
        self.assertTrue(payload.get('measured_date'))
        self.assertTrue(payload.get('reference_label'))
        self.assertTrue(payload.get('notes'))

        tool_hashes = payload.get('tool_sha256')
        self.assertIsInstance(tool_hashes, dict)
        for tool_name in ('bsp.py', 'games.py', 'trace.py', 'vprofile.py', 'combatprofile.py', 'itemprofile.py', 'duelprofile.py'):
            h = tool_hashes.get(tool_name, '')
            self.assertEqual(len(h), 64, f'Invalid tool_sha256 for {tool_name}')
            int(h, 16)

        expected_maps = {
            'q2duel1', 'q2duel2', 'q2duel3', 'q2duel4', 'q2duel5',
            'q2duel6', 'q2duel7', 'q2duel8', 'koldduel1', 'q2dm1', 'q2rdm2',
        }
        refs = payload.get('maps')
        self.assertIsInstance(refs, list)
        self.assertEqual({r['map'] for r in refs}, expected_maps)

        for rec in refs:
            name = rec['map']
            self.assertEqual(rec.get('game'), 'q2', name)
            self.assertEqual(rec.get('role'), 'q2duel', name)
            self.assertEqual(rec.get('walk_speed'), 300.0, name)
            self.assertEqual(rec.get('respawn_hear_dist'), 1080.0, name)
            self.assertGreater(rec.get('bsp_bytes', 0), 0, name)
            bh = rec.get('bsp_sha256', '')
            self.assertEqual(len(bh), 64, f'Invalid bsp_sha256 for {name}')
            int(bh, 16)
            self.assertTrue(rec.get('source'), f'Missing source for {name}')
            self.assertIn('quakehub', rec, name)
            self.assertEqual(rec['metrics']['dm_spawns'], rec['metrics']['resolved_dm_spawns'], name)

        ref_bands = payload.get('reference_bands')
        self.assertIsInstance(ref_bands, dict)
        for metric, spec in ref_bands.items():
            vals = [r['metrics'][metric] for r in refs if r['metrics'].get(metric) is not None]
            self.assertEqual(spec['n_maps'], len(vals), metric)
            self.assertEqual(spec['min'], min(vals), metric)
            self.assertEqual(spec['max'], max(vals), metric)
            self.assertIsInstance(spec.get('graded'), bool, metric)

        if HAS_NUMBA:
            loaded_table, loaded_label = duelprofile.load_q2_reference(refs_path)
            self.assertEqual(loaded_label, payload['reference_label'])
            for metric, spec in ref_bands.items():
                self.assertEqual(
                    spec['graded'],
                    spec['n_maps'] >= duelprofile.Q2_MIN_REF_MAPS,
                    metric,
                )
            expected_graded = {
                m for m, spec in ref_bands.items() if spec['n_maps'] >= duelprofile.Q2_MIN_REF_MAPS
            }
            self.assertEqual(set(loaded_table.keys()), expected_graded)
            self.assertNotIn('ya_mh_to_ra_ya_ratio', loaded_table)
            for key, (lo, hi, direction, _desc) in loaded_table.items():
                self.assertEqual(lo, ref_bands[key]['min'], key)
                self.assertEqual(hi, ref_bands[key]['max'], key)
                for rec in refs:
                    val = rec['metrics'].get(key)
                    grade = duelprofile._grade(val, lo, hi, direction)
                    if val is None:
                        self.assertEqual(grade, 'n/a', f'{rec["map"]} {key}')
                    else:
                        self.assertEqual(grade, 'ok', f'{rec["map"]} failed {key}={val}: {grade}')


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


class TestQ2PickSpawnsAndRoutes(unittest.TestCase):
    @staticmethod
    def _q2_dict(g, **extra):
        d = g.to_dict()
        d['game'] = 'q2'
        d['player_starts'] = [[s[0], s[1], s[2], s[3]] for s in d['spawns'][:1]]
        d.setdefault('misc_teleporters', [])
        d.setdefault('clips', [])
        d.setdefault('sloped_ceils', [])
        d.setdefault('diag_ramps', [])
        d.update(extra)
        return d

    def test_q2_item_labels_and_duel_model_alignment(self):
        # QW default behavior stays unchanged
        self.assertEqual(pick_spawns._item_label('item_armorInv', 0), 'RA')
        self.assertEqual(pick_spawns._item_label('item_health', 0), 'H25')
        self.assertEqual(pick_spawns._item_label('item_health', 1), 'H15')
        self.assertEqual(pick_spawns._item_label('item_health', 2), 'MH')
        self.assertEqual(pick_spawns._item_label('item_health', 3), 'H15')

        # Q2 labels cover Q2 armor, health, and weapons
        for cls, expected in (
            ('item_armor_body', 'BA'),
            ('item_armor_combat', 'CA'),
            ('item_armor_jacket', 'JA'),
            ('item_armor_shard', 'SHARD'),
            ('item_health_small', 'H2'),
            ('item_health', 'H10'),
            ('item_health_large', 'H25'),
            ('item_health_mega', 'MH'),
            ('weapon_rocketlauncher', 'RL'),
            ('weapon_railgun', 'RG'),
            ('weapon_supershotgun', 'SSG'),
            ('weapon_chaingun', 'CG'),
            ('weapon_hyperblaster', 'HB'),
            ('weapon_grenadelauncher', 'GL'),
        ):
            self.assertEqual(pick_spawns._item_label(cls, 0, game='q2'), expected, cls)

        q2m = pick_spawns.duel_model('q2')
        self.assertEqual(q2m['game'], 'q2')
        self.assertEqual(q2m['walk_speed'], 300.0)
        self.assertEqual(q2m['respawn_hear_dist'], 1080.0)
        self.assertEqual(q2m['top_armor_class'], 'item_armor_body')
        self.assertEqual(q2m['recovery_armor_classes'], frozenset({'item_armor_combat', 'item_armor_jacket'}))
        self.assertEqual(q2m['health_classes'], frozenset({'item_health', 'item_health_large', 'item_health_mega'}))
        if HAS_NUMBA:
            dp_q2 = duelprofile.duel_model('q2')
            self.assertEqual(q2m['walk_speed'], dp_q2['walk_speed'])
            self.assertEqual(q2m['respawn_hear_dist'], dp_q2['respawn_hear_dist'])
            self.assertEqual(q2m['eye'], dp_q2['eye'])
            self.assertEqual(q2m['body'], dp_q2['body'])

    def test_q2_headroom_66u_and_dmspot_64x64_clearance_in_pick_spawns_and_sym(self):
        import check as map_check
        import pick_spawns_sym

        # Symmetric arena [-768..768] x [-512..512]:
        # - Inner x in [64..320] (and mirror [-320..-64]) has 64u ceiling (valid in QW, < 66u in Q2)
        # - Outer x in [320..704] (and mirror [-704..-320]) has 192u ceiling (>= 66u in Q2)
        # - Exact 66u alcove at x in [320..448], y in [256..448] (must pass Q2 66u headroom!)
        # - Clip-reduced 64u headroom box over x in [512..640], y in [256..384]
        # - Sloped ceiling dipping to 64u over x in [512..640], y in [-384..-256]
        # - Prism intruding into y in [-16..16], x in [448..480], z in [0..8]
        # - Ramp at x in [320..384], y in [-128..-64], z 0..32
        # - Mover at x in [320..384], y in [64..128], z 0..16
        # - misc_teleporter pad at (576, 0, 0) -> dest (-576, 0, 0)
        # - item_health_mega at (448, -192, 0) -> full 192u exclusion
        g = MiniGrid(-768, 768, -512, 512, bot=-64, top=256)
        g.carve((-704, -448, 704, 448), 0, 192)
        # Lower inner ceiling to z=64 on both halves
        g.fill((64, -448, 320, 448), 64, 192)
        g.fill((-320, -448, -64, 448), 64, 192)
        # Exact 66u ceiling alcove on +x side (must be accepted in Q2!)
        g.fill((320, 256, 448, 448), 66, 192)
        # Sightline baffles so pick_spawns_sym finds multiple spawns
        g.fill((-32, -448, 32, -160), 0, 192)
        g.fill((-32, 160, 32, 448), 0, 192)
        g.fill((480, -32, 512, 32), 0, 192)
        g.fill((-512, -32, -480, 32), 0, 192)
        g.spawn(-576, -320, 0, 'seed')
        g.item('item_health_mega', 448, -192, 0, 'MH')

        # Build Q2 JSON with clip overhang, sloped ceiling, prism, ramp, mover, misc_teleporter
        d_q2 = self._q2_dict(
            g,
            clips=[dict(kind='box', rect=(512, 256, 640, 384), z0=64, z1=192)],
            sloped_ceils=[((512, -384, 640, -256), 'x', 1, 60, 128, 192)],
            prisms=[([(448, -16), (480, -16), (480, 16), (448, 16)], 0, 8, 'pillar')],
            ramps=[((320, -128, 384, -64), 'x', 1, 0, 32)],
            movers=[dict(classname='func_plat', rect=(320, 64, 384, 128), z0=0, z1=16)],
            misc_teleporters=[(576, 0, 0, -576, 0, 0, 180)],
        )
        # Same geometry as QW (no Q2-only keys) to verify 64u ceiling is still accepted in QW
        g_qw = MiniGrid(-768, 768, -512, 512, bot=-64, top=256)
        g_qw.carve((-704, -448, 704, 448), 0, 192)
        g_qw.fill((64, -448, 320, 448), 64, 192)
        g_qw.spawn(-576, -320, 0, 'seed')

        with tempfile.TemporaryDirectory() as td:
            jp_q2 = pathlib.Path(td) / 'q2_clear.json'
            jp_q2.write_text(json.dumps(d_q2), encoding='utf-8')
            jp_qw = pathlib.Path(td) / 'qw_64u.json'
            jp_qw.write_text(json.dumps(g_qw.to_dict()), encoding='utf-8')

            # QW still accepts candidates under the 64u ceiling
            env_qw = pick_spawns._load_check_env(str(jp_qw))
            cand_qw, _ = pick_spawns._build_candidates(env_qw, item_radius=192)
            self.assertTrue(
                any(96 <= x <= 288 for x, _y, _z, _th, _n in cand_qw),
                'QW must keep accepting 64u-ceiling spawn spots',
            )

            # Q2 candidate filtering
            env_q2 = pick_spawns._load_check_env(str(jp_q2))
            cand_q2, _ = pick_spawns._build_candidates(env_q2, item_radius=192)
            self.assertTrue(cand_q2)
            coords_q2 = {(int(x), int(y), int(z)) for x, y, z, _th, _n in cand_q2}
            # Exact 66u alcove accepts (384, 352, 0)
            self.assertIn((384, 352, 0), coords_q2)
            for x, y, z, _th, _n in cand_q2:
                # Never under 64u ceiling wings
                self.assertFalse(80 <= abs(x) <= 304, f'Picked <66u ceiling spot ({x},{y},{z})')
                # Never under clip-reduced 64u ceiling [512..640] x [256..384]
                self.assertFalse(512 <= x <= 640 and 256 <= y <= 384, f'Picked clip-64u spot ({x},{y})')
                # Never under sloped ceiling dipping below 66u
                self.assertFalse(512 <= x <= 544 and -368 <= y <= -272, f'Picked low sloped_ceil spot ({x},{y})')
                # Never overlapping 64x64 dmspot with prism [448..480] x [-16..16]
                self.assertFalse(416 < x < 512 and -48 < y < 48, f'dmspot overlapped prism at ({x},{y})')
                # Never overlapping 64x64 dmspot with ramp [320..384] x [-128..-64]
                self.assertFalse(288 < x < 416 and -160 < y < -32, f'dmspot overlapped ramp at ({x},{y})')
                # Never overlapping 64x64 dmspot with mover [320..384] x [64..128]
                self.assertFalse(288 < x < 416 and 32 < y < 160, f'dmspot overlapped mover at ({x},{y})')
                # Never within 96u of misc_teleporter source or dest
                self.assertGreaterEqual(math.dist((x, y), (576, 0)), 96.0)
                self.assertGreaterEqual(math.dist((x, y), (-576, 0)), 96.0)
                # Full 192u clearance around Q2 item_health_mega
                self.assertGreaterEqual(math.dist((x, y), (448, -192)), 192.0)

            # Both pick_spawns (--mode max) and pick_spawns_sym obey all Q2 checks
            res_max = pick_spawns.solve_spawns(str(jp_q2), mode='max', seeds=80)
            self.assertEqual(res_max['game'], 'q2')
            self.assertGreater(res_max['count'], 0)
            res_sym = pick_spawns_sym.solve_sym_spawns(str(jp_q2), sym='rotate', seeds=80)
            self.assertEqual(res_sym['game'], 'q2')
            self.assertGreater(res_sym['count'], 0)
            for sp in res_sym['spawns']:
                x, y = sp['x'], sp['y']
                self.assertFalse(80 <= abs(x) <= 304)
                self.assertGreaterEqual(math.dist((x, y), (448, -192)), 192.0)
                self.assertGreaterEqual(math.dist((x, y), (576, 0)), 96.0)

            # Verify CLI output prints 'game: q2' for both tools
            for script in ('pick_spawns.py', 'pick_spawns_sym.py'):
                proc = subprocess.run(
                    [sys.executable, str(QMAP_DIR / script), str(jp_q2)],
                    capture_output=True, text=True, check=True,
                )
                self.assertTrue(proc.stdout.startswith('game: q2\n'), f'{script}: {proc.stdout!r}')

            # Every spawn chosen by pick_spawns passes check.py Q2 validation with zero spawn problems
            d_verify = dict(d_q2)
            d_verify['spawns'] = [(s['x'], s['y'], s['z'], s['angle'], s['zone']) for s in res_max['spawns']]
            chk = map_check.check_map(d_verify, game='q2', quiet=True)
            spawn_probs = [p for p in chk['problems'] if 'spawn ' in p]
            self.assertEqual(spawn_probs, [], f'check.py flagged Q2 solver spawns: {spawn_probs}')

    def test_q2_dmspot_rejects_clip_only_bridge_without_real_floor(self):
        # Pit carved to z=-32 at x in [64..192], bridged ONLY by a PLAYERCLIP box [-32..0].
        # PLAYER_AIR has a synthetic floor at z=0 (so the bridge IS in reach),
        # but cols/AIR have no solid world floor at z=0, so a Q2 64x64 dmspot pad
        # must NOT be placed overlapping x in [64..192].
        g = MiniGrid(-384, 384, -256, 256, bot=-96, top=256)
        g.carve((-320, -192, 320, 192), 0, 192)
        g.carve((64, -192, 192, 192), -32, 192)
        g.spawn(-256, 0, 0, 'west')
        clip_bridge = [dict(kind='box', rect=(64, -192, 192, 192), z0=-32, z1=0)]
        d_q2 = self._q2_dict(g, clips=clip_bridge)
        d_qw = g.to_dict()
        d_qw['clips'] = clip_bridge

        with tempfile.TemporaryDirectory() as td:
            jp_q2 = pathlib.Path(td) / 'q2_clip_bridge.json'
            jp_q2.write_text(json.dumps(d_q2), encoding='utf-8')
            env_q2 = pick_spawns._load_check_env(str(jp_q2))
            cand_q2, reach_q2 = pick_spawns._build_candidates(env_q2, item_radius=192)
            # Confirm the clip bridge actually created z=0 reachable cells in PLAYER_AIR
            bridge_i = (128 - d_q2['XMIN']) // d_q2['C']
            bridge_j = (0 - d_q2['YMIN']) // d_q2['C']
            self.assertIn((bridge_i, bridge_j, 0), reach_q2)
            jp_qw = pathlib.Path(td) / 'qw_clip_bridge.json'
            jp_qw.write_text(json.dumps(d_qw), encoding='utf-8')
            env_qw = pick_spawns._load_check_env(str(jp_qw))
            cand_qw, _ = pick_spawns._build_candidates(env_qw, item_radius=192)
        self.assertTrue(any(64 <= x <= 192 and z == 0 for x, _y, z, _th, _n in cand_qw))
        self.assertTrue(cand_q2)
        for x, _y, z, _th, _n in cand_q2:
            if z == 0:
                self.assertFalse(32 < x < 224, f'Q2 dmspot overlapped clip-only pit bridge at x={x}')

    def test_q2_mover_swept_bounds_reject_lowered_plat_and_multistop_train(self):
        # 1. func_plat authored raised at z 112..128 with delta=(0, 0, -128) rests lowered
        #    at z -16..0 inside the pit (mirroring template/_layout.py's lift): Q2 must reject
        #    every candidate overlapping the pit floor [64..192] x [-64..64] at z=-16 (plus
        #    64x64 dmspot padding), even though the authored brush z0=112 sits >66u overhead.
        # 2. 3-waypoint func_train (leg 1: x -256->-192, leg 2: y 64->192 at x=-192) sweeps
        #    across [-192..-128] x [64..256] on its second leg (beyond delta): Q2 must reject
        #    candidates under both legs.
        g = MiniGrid(-384, 384, -320, 320, bot=-64, top=320)
        g.carve((-320, -256, 320, 256), 0, 256)
        g.carve((64, -64, 192, 64), -16, 256)  # shallow 16u lift pit (walkable step=16)
        g.spawn(-256, -192, 0, 'main')
        d_q2 = self._q2_dict(
            g,
            movers=[
                dict(
                    classname='func_plat',
                    rect=(64, -64, 192, 64),
                    z0=112,
                    z1=128,
                    delta=(0, 0, -128),
                    keys=dict(height=128, speed=200),
                ),
                dict(
                    classname='func_train',
                    rect=(-256, 64, -192, 128),
                    z0=0,
                    z1=16,
                    delta=(64, 0, 0),
                    keys=dict(target='pc0', speed=100),
                ),
            ],
            path_corners=[
                dict(targetname='pc0', origin=(-256, 64, 0), target='pc1', spawnflags=0),
                dict(targetname='pc1', origin=(-192, 64, 0), target='pc2', spawnflags=0),
                dict(targetname='pc2', origin=(-192, 192, 0), target='pc0', spawnflags=0),
            ],
        )
        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / 'q2_movers.json'
            jp.write_text(json.dumps(d_q2), encoding='utf-8')
            env = pick_spawns._load_check_env(str(jp))
            cand, reach = pick_spawns._build_candidates(env, item_radius=192)
            # Confirm the pit floor itself is reachable at z=-16
            pit_i = (128 - d_q2['XMIN']) // d_q2['C']
            pit_j = (0 - d_q2['YMIN']) // d_q2['C']
            self.assertIn((pit_i, pit_j, -16), reach)
            self.assertTrue(cand)
            for x, y, z, _th, _n in cand:
                # No pit spots inside the lowered lift (z=-16..0)
                self.assertNotEqual(z, -16, f'Picked spot inside lowered func_plat pit: ({x},{y},{z})')
                # No z=0 spots whose 64x64 dmspot overlaps the lift shaft [64..192] x [-64..64]
                self.assertFalse(32 < x < 224 and -96 < y < 96, f'dmspot overlapped lowered plat: ({x},{y})')
                # No z=0 spots overlapping leg 2 of the func_train [-192..-128] x [64..256]
                self.assertFalse(-224 < x < -96 and 32 < y < 288, f'dmspot overlapped train leg 2: ({x},{y})')

    def test_q2_func_train_dict_path_corners_reuses_check_indexer(self):
        # Hand-written JSON may pass path_corners as a {targetname: dict} mapping (supported by
        # check.py's _q2_index_path_corners) rather than a list of dicts. Verify both env-backed
        # candidate filtering and direct _mover_swept_boxes(..., g=None) handle dict path_corners.
        g = MiniGrid(-384, 384, -320, 320, bot=-64, top=320)
        g.carve((-320, -256, 320, 256), 0, 256)
        g.spawn(-256, -192, 0, 'main')
        train_mv = dict(
            classname='func_train',
            rect=(-256, 64, -192, 128),
            z0=0,
            z1=16,
            delta=(64, 0, 0),
            keys=dict(target='pc0', speed=100),
        )
        d_q2 = self._q2_dict(
            g,
            movers=[train_mv],
            path_corners={
                'pc0': dict(origin=(-256, 64, 0), target='pc1', spawnflags=0),
                'pc1': dict(origin=(-192, 64, 0), target='pc2', spawnflags=0),
                'pc2': dict(origin=(-192, 192, 0), target='pc0', spawnflags=0),
            },
        )
        # Fallback path (g=None) also covers leg 2 [-192..-128] x [64..256]
        boxes_no_env = pick_spawns._mover_swept_boxes(d_q2, train_mv, g=None)
        self.assertTrue(
            any(r[0] <= -192 and r[2] >= -128 and r[1] <= 64 and r[3] >= 256 for r, _z0, _z1 in boxes_no_env),
            f'Expected leg 2 box in {boxes_no_env}',
        )
        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / 'q2_train_dict_pc.json'
            jp.write_text(json.dumps(d_q2), encoding='utf-8')
            env = pick_spawns._load_check_env(str(jp))
            cand, reach = pick_spawns._build_candidates(env, item_radius=192)
            leg2_i = (-160 - d_q2['XMIN']) // d_q2['C']
            leg2_j = (192 - d_q2['YMIN']) // d_q2['C']
            self.assertIn((leg2_i, leg2_j, 0), reach)
            self.assertTrue(cand)
            for x, y, _z, _th, _n in cand:
                self.assertFalse(
                    -224 < x < -96 and 32 < y < 288,
                    f'dmspot overlapped dict-path_corners train leg 2: ({x},{y})',
                )

    def test_q2_mover_swept_bounds_reject_secret_door_and_rotating_door(self):
        # 1. func_door_secret authored at [-256..-224] x [128..192] with delta1=(0,32,0) and
        #    delta2=(128,0,0) sweeps leg 2 across [-256..-96] x [160..224]; spots like (-128,192)
        #    are clear of the authored rect but must be rejected for overlapping leg 2.
        # 2. func_door_rotating leaf [128..224] x [-80..-64] pivoting +90 deg around (128,-64,0)
        #    sweeps across [128..224] x [-80..32]; spots like (160,0) are clear of the authored
        #    leaf (y=-80..-64) but must be rejected for overlapping the rotated sweep.
        # 3. With REVERSE (spawnflags=2), the same rotating door sweeps -90 deg into y=-160..-64,
        #    rejecting (160,-128) while leaving (160,0) clear.
        g = MiniGrid(-384, 384, -320, 320, bot=-64, top=320)
        g.carve((-320, -256, 320, 256), 0, 256)
        g.spawn(-256, -192, 0, 'main')
        d_q2 = self._q2_dict(
            g,
            movers=[
                dict(
                    classname='func_door_secret',
                    rect=(-256, 128, -224, 192),
                    z0=0,
                    z1=96,
                    delta1=(0, 32, 0),
                    delta2=(128, 0, 0),
                    keys=dict(speed=100),
                ),
                dict(
                    classname='func_door_rotating',
                    rect=(128, -80, 224, -64),
                    z0=0,
                    z1=96,
                    origin=(128, -64, 0),
                    keys=dict(distance=90, spawnflags=0),
                ),
            ],
        )
        d_q2_rev = self._q2_dict(
            g,
            movers=[
                dict(
                    classname='func_door_rotating',
                    rect=(128, -80, 224, -64),
                    z0=0,
                    z1=96,
                    origin=(128, -64, 0),
                    keys=dict(distance=90, spawnflags=2),
                ),
            ],
        )
        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / 'q2_doors.json'
            jp.write_text(json.dumps(d_q2), encoding='utf-8')
            env = pick_spawns._load_check_env(str(jp))
            cand, reach = pick_spawns._build_candidates(env, item_radius=192)
            self.assertIn(((-128 - d_q2['XMIN']) // d_q2['C'], (192 - d_q2['YMIN']) // d_q2['C'], 0), reach)
            self.assertIn(((160 - d_q2['XMIN']) // d_q2['C'], (0 - d_q2['YMIN']) // d_q2['C'], 0), reach)
            self.assertTrue(cand)
            cand_xy = {(int(c[0]), int(c[1])) for c in cand}
            self.assertIn((-128, -192), cand_xy)
            self.assertNotIn((-128, 192), cand_xy)
            self.assertNotIn((160, 0), cand_xy)
            for x, y, _z, _th, _n in cand:
                # Secret door leg 2 [-256..-96] x [160..224] + 32u dmspot half-width
                self.assertFalse(
                    -288 < x < -64 and 128 < y < 256,
                    f'dmspot overlapped func_door_secret leg 2: ({x},{y})',
                )
                # Rotating door +90 deg sweep [128..224] x [-80..32] + 32u dmspot half-width
                self.assertFalse(
                    96 < x < 256 and -112 < y < 64,
                    f'dmspot overlapped func_door_rotating +90 sweep: ({x},{y})',
                )

            jp_rev = pathlib.Path(td) / 'q2_rot_rev.json'
            jp_rev.write_text(json.dumps(d_q2_rev), encoding='utf-8')
            env_rev = pick_spawns._load_check_env(str(jp_rev))
            cand_rev, _ = pick_spawns._build_candidates(env_rev, item_radius=192)
            cand_rev_xy = {(int(c[0]), int(c[1])) for c in cand_rev}
            self.assertIn((160, 0), cand_rev_xy)
            self.assertNotIn((160, -128), cand_rev_xy)

    def test_q2_duel_mode_walk_speed_respawn_sound_items_and_cli(self):
        # 1. Exact 300 u/s walk speed & 1,080u respawn sound radius comparison against QW
        g_cor = MiniGrid(-128, 1728, -192, 192, bot=-64, top=256)
        g_cor.carve((0, -128, 1600, 128), 0, 192)
        g_cor.spawn(128, 0, 0, 'west')
        # BA/RA at x=128; weapon at x=1504 so both x=1152 (1024u) and x=1280 (1152u) clear item_radius=192
        g_q2 = MiniGrid(-128, 1728, -192, 192, bot=-64, top=256)
        g_q2.carve((0, -128, 1600, 128), 0, 192)
        g_q2.spawn(128, 0, 0, 'west')
        g_q2.item('item_armor_body', 128, 0, 0, 'BA')
        g_q2.item('weapon_railgun', 1504, 0, 0, 'RG')
        g_q2.item('item_armor_combat', 1504, 64, 0, 'CA')
        g_q2.item('item_health', 1472, -64, 0, 'H10')

        g_cor.item('item_armorInv', 128, 0, 0, 'RA')
        g_cor.item('weapon_rocketlauncher', 1504, 0, 0, 'RL')
        g_cor.item('item_armor2', 1504, 64, 0, 'YA')
        g_cor.item('item_health', 1472, -64, 0, 'H25')

        with tempfile.TemporaryDirectory() as td:
            jp_q2 = pathlib.Path(td) / 'cor_q2.json'
            jp_q2.write_text(json.dumps(self._q2_dict(g_q2)), encoding='utf-8')
            jp_qw = pathlib.Path(td) / 'cor_qw.json'
            jp_qw.write_text(json.dumps(g_cor.to_dict()), encoding='utf-8')

            env_q2 = pick_spawns._load_check_env(str(jp_q2))
            env_qw = pick_spawns._load_check_env(str(jp_qw))
            cand_q2, reach_q2 = pick_spawns._build_candidates(env_q2, 192, sort_candidates=True)
            cand_qw, reach_qw = pick_spawns._build_candidates(env_qw, 192, sort_candidates=True)
            cm_q2, _ = pick_spawns._evaluate_duel_candidates(env_q2, cand_q2, reach_q2, pick_spawns._los_fn(env_q2))
            cm_qw, _ = pick_spawns._evaluate_duel_candidates(env_qw, cand_qw, reach_qw, pick_spawns._los_fn(env_qw))

            by_xy_q2 = {(int(c[0]), int(c[1])): m for c, m in zip(cand_q2, cm_q2)}
            by_xy_qw = {(int(c[0]), int(c[1])): m for c, m in zip(cand_qw, cm_qw)}
            # Compare identical candidate (736, 0): 608u from BA/RA (128,0) and 608u from RG/RL (1344,0)
            m_q2 = by_xy_q2[(736, 0)]
            m_qw = by_xy_qw[(736, 0)]
            self.assertEqual(m_q2['rec_weapon'], 'RG')
            self.assertEqual(m_q2['rec_armor'], 'CA')
            self.assertEqual(m_q2['rec_health'], 'H10')
            self.assertAlmostEqual(m_q2['intercept_ra_s'], round(608.0 / 300.0, 2), places=2)
            self.assertAlmostEqual(m_qw['intercept_ra_s'], round(608.0 / 320.0, 2), places=2)
            self.assertGreater(m_q2['intercept_ra_s'], m_qw['intercept_ra_s'])
            self.assertGreater(m_q2['rec_weapon_s'], m_qw['rec_weapon_s'])

            # Sound boundary check: (1152, 0) is 1024u from BA (<= 1080u Q2, > 1000u QW);
            # (1280, 0) is 1152u from BA (> 1080u Q2). Verify both sound-bonus and audible_from_ra!
            self.assertEqual(by_xy_q2[(1152, 0)]['dist_ra_3d'], 1024.0)
            self.assertEqual(by_xy_q2[(1280, 0)]['dist_ra_3d'], 1152.0)
            res_cor = pick_spawns.solve_spawns(str(jp_q2), mode='duel', count=1, min_dist=64, seeds=40)
            self.assertEqual(res_cor['game'], 'q2')
            self.assertEqual(res_cor['walk_speed'], 300.0)
            self.assertEqual(res_cor['respawn_hear_dist'], 1080.0)
            # Isolated single-candidate Q2 check at exactly 1024u (audible at 1080u) vs 1152u (inaudible)
            for bx, want_aud in ((128, 1), (0, 0)):
                # Only candidate spot is (1152, 0) inside a tight 64x64 pocket connected via corridor
                g_aud = MiniGrid(-128, 1408, -192, 192, bot=-64, top=256)
                g_aud.carve((-64, -128, 1280, 128), 0, 192)
                g_aud.fill((-64, -128, 1088, 128), 64, 192)  # 64u ceiling west of x=1088 -> only x>=1120 valid in Q2!
                g_aud.spawn(1152, 0, 0, 'east')
                g_aud.item('item_armor_body', bx, 0, 0, 'BA')
                jp_aud = pathlib.Path(td) / f'aud_{bx}.json'
                jp_aud.write_text(json.dumps(self._q2_dict(g_aud)), encoding='utf-8')
                raud = pick_spawns.solve_spawns(str(jp_aud), mode='duel', count=1, min_dist=64, seeds=20)
                self.assertEqual(raud['count'], 1)
                self.assertEqual(raud['summary']['audible_from_ra'], want_aud,
                                 f'BA at x={bx}, picked {raud["spawns"]}')

        # 2. Full Q2 duel arena CLI + JSON test (BA, MH, CA, JA, RL, RG, CG, HB, H10, H25)
        g = MiniGrid(-1024, 1024, -1024, 1024, bot=-64, top=320)
        g.carve((-896, -896, 896, 896), 0, 256)
        g.fill((-64, -768, 64, -192), 0, 256)
        g.fill((-64, 192, 64, 768), 0, 256)
        g.fill((-768, -64, -192, 64), 0, 256)
        g.fill((192, -64, 768, 64), 0, 256)
        g.fill((-448, -448, -320, -320), 0, 256)
        g.fill((320, -448, 448, -320), 0, 256)
        g.fill((-448, 320, -320, 448), 0, 256)
        g.fill((320, 320, 448, 448), 0, 256)
        g.spawn(-768, -768, 0, 'sw')
        g.item('item_armor_body', 0, 0, 0, 'BA')
        g.item('item_health_mega', 0, 768, 0, 'MH')
        g.item('item_armor_combat', -640, 512, 0, 'CA')
        g.item('item_armor_jacket', 640, -512, 0, 'JA')
        g.item('weapon_rocketlauncher', -512, -512, 0, 'RL')
        g.item('weapon_railgun', 512, 512, 0, 'RG')
        g.item('weapon_chaingun', -512, 512, 0, 'CG')
        g.item('weapon_hyperblaster', 512, -512, 0, 'HB')
        g.item('item_health_large', -256, -768, 0, 'H25')
        g.item('item_health', 256, 768, 0, 'H10')

        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / 'q2_duel.json'
            out_json = pathlib.Path(td) / 'q2_picked.json'
            jp.write_text(json.dumps(self._q2_dict(g)), encoding='utf-8')
            proc = subprocess.run(
                [sys.executable, str(QMAP_DIR / 'pick_spawns.py'), str(jp),
                 '--mode', 'duel', '--count', '6', '--seeds', '80', '--json', str(out_json)],
                capture_output=True, text=True, check=True,
            )
            self.assertTrue(proc.stdout.startswith('game: q2\n'), proc.stdout)
            self.assertIn('BA/MH LOS', proc.stdout)
            self.assertIn('audible BA', proc.stdout)
            self.assertIn('dBA=', proc.stdout)
            self.assertIn('los(BA=', proc.stdout)
            data = json.loads(out_json.read_text(encoding='utf-8'))
            self.assertEqual(data['game'], 'q2')
            self.assertEqual(data['walk_speed'], 300.0)
            self.assertEqual(data['respawn_hear_dist'], 1080.0)
            self.assertEqual(data['count'], 6)
            for sp in data['spawns']:
                dm = sp['duel']
                self.assertIn(dm['rec_weapon'], ('RL', 'RG', 'SSG', 'CG', 'HB', 'GL'))
                self.assertIn(dm['rec_armor'], ('CA', 'JA'))
                self.assertIn(dm['rec_health'], ('H10', 'H25', 'MH'))
            # Confirm audible_from_ra uses 1,080u Q2 threshold
            expected_audible = sum(
                1 for sp in data['spawns']
                if sp['duel']['dist_ra_3d'] is not None and sp['duel']['dist_ra_3d'] <= 1080.0
            )
            self.assertEqual(data['summary']['audible_from_ra'], expected_audible)

        # 3. Q2 unreachable CA/JA warning text uses CA/JA instead of YA/GA
        g_pit = MiniGrid(-384, 384, -384, 384, bot=-64, top=320)
        g_pit.carve((-320, -320, 320, 320), 0, 256)
        g_pit.fill((-64, -64, 64, 64), 0, 128)
        g_pit.spawn(0, 0, 128, 'pedestal')
        g_pit.item('weapon_railgun', -32, 0, 128, 'RG')
        g_pit.item('item_armor_combat', 32, 0, 128, 'CA')
        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / 'q2_pit.json'
            jp.write_text(json.dumps(self._q2_dict(g_pit)), encoding='utf-8')
            res_pit = pick_spawns.solve_spawns(str(jp), mode='duel', count=4, min_dist=192, seeds=40)
        self.assertEqual(res_pit['count'], 0)
        self.assertEqual(res_pit['game'], 'q2')
        self.assertTrue(
            any('CA/JA' in w for w in res_pit['summary']['recovery_warnings']),
            res_pit['summary']['recovery_warnings'],
        )

    def test_q2_duel_recovery_ceilings_match_q2_refs_and_warn_above_q2_bounds(self):
        # Verify pick_spawns Q2 recovery ceilings match the dedicated Q2 duel references
        # (q2duel1-8 and koldduel1, excluding q2duel6's single-CA 12.78/12.92 outlier).
        q2_refs = json.loads((REPO_ROOT / 'gallery' / 'profiles' / 'q2_duel_refs.json').read_text(encoding='utf-8'))
        ded_maps = [m for m in q2_refs['maps'] if m['map'] not in ('q2dm1', 'q2rdm2')]
        self.assertEqual(max(m['metrics']['recovery_weapon_max_s'] for m in ded_maps), pick_spawns.Q2_DUEL_WEAPON_MAX_S)
        no_d6 = [m for m in ded_maps if m['map'] != 'q2duel6']
        self.assertEqual(
            max(m['metrics']['recovery_armor_max_s'] for m in no_d6 if m['metrics']['recovery_armor_max_s'] is not None),
            pick_spawns.Q2_DUEL_ARMOR_MAX_S,
        )
        self.assertEqual(
            max(m['metrics']['weapon_plus_armor_max_s'] for m in no_d6 if m['metrics']['weapon_plus_armor_max_s'] is not None),
            pick_spawns.Q2_DUEL_COMBO_MAX_S,
        )
        q2m = pick_spawns.duel_model('q2')
        self.assertEqual((q2m['rec_weapon_ceiling_s'], q2m['rec_armor_ceiling_s'], q2m['rec_combo_ceiling_s']),
                         (3.05, 4.36, 5.05))
        self.assertEqual((q2m['rec_weapon_cutoff_s'], q2m['rec_armor_cutoff_s'], q2m['rec_combo_cutoff_s']),
                         (3.1, 4.4, 5.1))

        # Single valid pocket at x in [64..160] (x>=192 has 64u ceiling so Q2 only allows x<=160):
        # - Case A (between QW and Q2 ceilings): RG at x=896 (2.45s > 2.01s QW, <= 3.05s Q2),
        #   CA at x=1376 (4.05s > 3.43s QW, <= 4.36s Q2; combo 4.05s > 3.89s QW, <= 5.05s Q2) -> ZERO warnings!
        # - Case B (above Q2 ceilings): RG at x=1152 (3.31s > 3.05s Q2),
        #   CA at x=1728 (5.23s > 4.36s Q2; combo 5.23s > 5.05s Q2) -> warns against 3.05/4.36/5.05s!
        with tempfile.TemporaryDirectory() as td:
            g_ok = MiniGrid(0, 1536, -128, 128, bot=-64, top=256)
            g_ok.carve((64, -96, 1472, 96), 0, 192)
            g_ok.fill((192, -96, 1472, 96), 64, 192)
            g_ok.spawn(128, 0, 0, 'west')
            g_ok.item('weapon_railgun', 896, 0, 0, 'RG')
            g_ok.item('item_armor_combat', 1376, 0, 0, 'CA')
            jp_ok = pathlib.Path(td) / 'q2_within_ceil.json'
            jp_ok.write_text(json.dumps(self._q2_dict(g_ok)), encoding='utf-8')
            res_ok = pick_spawns.solve_spawns(str(jp_ok), mode='duel', count=1, min_dist=64, seeds=20)
            self.assertEqual(res_ok['count'], 1)
            sm_ok = res_ok['summary']
            self.assertGreater(sm_ok['rec_weapon_max_s'], pick_spawns.CLASSIC_WEAPON_MAX_S)
            self.assertLessEqual(sm_ok['rec_weapon_max_s'], pick_spawns.Q2_DUEL_WEAPON_MAX_S)
            self.assertGreater(sm_ok['rec_armor_max_s'], pick_spawns.CLASSIC_ARMOR_MAX_S)
            self.assertLessEqual(sm_ok['rec_armor_max_s'], pick_spawns.Q2_DUEL_ARMOR_MAX_S)
            self.assertGreater(sm_ok['weapon_plus_armor_max_s'], pick_spawns.CLASSIC_COMBO_MAX_S)
            self.assertLessEqual(sm_ok['weapon_plus_armor_max_s'], pick_spawns.Q2_DUEL_COMBO_MAX_S)
            self.assertEqual(sm_ok['stranded_recovery'], 0)
            self.assertEqual(sm_ok['trapped_recovery'], 0)
            self.assertEqual(sm_ok['recovery_warnings'], [])

            g_hi = MiniGrid(0, 1920, -128, 128, bot=-64, top=256)
            g_hi.carve((64, -96, 1856, 96), 0, 192)
            g_hi.fill((192, -96, 1856, 96), 64, 192)
            g_hi.spawn(128, 0, 0, 'west')
            g_hi.item('weapon_railgun', 1152, 0, 0, 'RG')
            g_hi.item('item_armor_combat', 1728, 0, 0, 'CA')
            jp_hi = pathlib.Path(td) / 'q2_over_ceil.json'
            jp_hi.write_text(json.dumps(self._q2_dict(g_hi)), encoding='utf-8')
            proc_hi = subprocess.run(
                [sys.executable, str(QMAP_DIR / 'pick_spawns.py'), str(jp_hi),
                 '--mode', 'duel', '--count', '1', '--min-dist', '64', '--seeds', '20'],
                capture_output=True, text=True, check=True,
            )
            self.assertIn('exceeds Q2 duel ceiling', proc_hi.stdout)
            self.assertIn('> 3.05s', proc_hi.stdout)
            self.assertIn('> 4.36s', proc_hi.stdout)
            self.assertIn('> 5.05s', proc_hi.stdout)
            self.assertIn('check CA/JA/weapon placement', proc_hi.stdout)

            # Case C (_set_key cutoffs): west zone (x < 640) has fast recovery (<1.8s) and a baffle
            # allowing two mutually invisible west spawns; east zone (x >= 1088, with 64u ceiling
            # across x in [640..1088]) has ~2.5s weapon / ~3.8s armor recovery (above QW's 2.1/3.5
            # cutoffs, inside Q2's 3.1/4.4 cutoffs). With Q2 cutoffs, excess=0 so zone diversity
            # wins (zones_hit == 2) instead of packing both spawns into west.
            g_sk = MiniGrid(0, 1408, -256, 256, bot=-64, top=256)
            g_sk.carve((64, -192, 1344, 192), 0, 192)
            # 64u ceiling across mid corridor so Q2 east candidates exist only at x >= 1120
            g_sk.fill((640, -192, 1088, 192), 64, 192)
            # Baffle in west so two mutually invisible west spawns exist near RG/CA
            g_sk.fill((256, -192, 320, 64), 0, 192)
            # Sightline baffle between west and east
            g_sk.fill((832, -64, 896, 192), 0, 192)
            g_sk.spawn(128, -128, 0, 'west')
            g_sk.item('weapon_railgun', 448, 128, 0, 'RG')
            g_sk.item('item_armor_combat', 128, 128, 0, 'CA')
            d_sk = self._q2_dict(g_sk)
            for i in range(d_sk['NX']):
                x_cell = d_sk['XMIN'] + i * d_sk['C']
                zname = 'east' if x_cell >= 640 else 'west'
                for j in range(d_sk['NY']):
                    d_sk['theme'][i][j] = zname
            jp_sk = pathlib.Path(td) / 'q2_setkey.json'
            jp_sk.write_text(json.dumps(d_sk), encoding='utf-8')
            res_sk = pick_spawns.solve_spawns(str(jp_sk), mode='duel', count=2, min_dist=256, seeds=80)
            self.assertEqual(res_sk['count'], 2)
            self.assertEqual(res_sk['summary']['zones_hit'], 2,
                             f'Q2 _set_key cutoffs should allow east zone (~2.5s weap / ~3.8s arm): {res_sk["spawns"]}')
            self.assertGreater(res_sk['summary']['rec_weapon_max_s'], pick_spawns.CLASSIC_WEAPON_MAX_S)
            self.assertGreater(res_sk['summary']['rec_armor_max_s'], pick_spawns.CLASSIC_ARMOR_MAX_S)
            self.assertEqual(res_sk['summary']['recovery_warnings'], [])

    def test_q2_trapped_recovery_thresholds_and_duelprofile_parity(self):
        # 1. Verify Q2 and QW spawn-flag thresholds match between pick_spawns and duelprofile
        q2_ps = pick_spawns.duel_model('q2')
        qw_ps = pick_spawns.duel_model('qw')
        self.assertEqual(
            (q2_ps['hot_intercept_s'], q2_ps['trapped_weapon_s'], q2_ps['trapped_armor_s'], q2_ps['trapped_race_intercept_s']),
            (1.0, 3.5, 4.9, 1.5),
        )
        self.assertEqual(
            (qw_ps['hot_intercept_s'], qw_ps['trapped_weapon_s'], qw_ps['trapped_armor_s'], qw_ps['trapped_race_intercept_s']),
            (1.0, 2.5, 4.0, 1.5),
        )
        if HAS_NUMBA:
            self.assertEqual(pick_spawns.Q2_TRAPPED_WEAPON_S, duelprofile.Q2_TRAPPED_WEAPON_S)
            self.assertEqual(pick_spawns.Q2_TRAPPED_ARMOR_S, duelprofile.Q2_TRAPPED_ARMOR_S)
            for gname in ('qw', 'q2'):
                pm = pick_spawns.duel_model(gname)
                dm = duelprofile.duel_model(gname)
                for key in ('hot_intercept_s', 'trapped_weapon_s', 'trapped_armor_s', 'trapped_race_intercept_s'):
                    self.assertEqual(pm[key], dm[key], f'{gname} mismatch on {key}')

        def _eval_spot(grid_dict, xy=(128, 0)):
            with tempfile.TemporaryDirectory() as td:
                jp = pathlib.Path(td) / 'trap.json'
                jp.write_text(json.dumps(grid_dict), encoding='utf-8')
                env = pick_spawns._load_check_env(str(jp))
                cand, reach = pick_spawns._build_candidates(env, 192, sort_candidates=True)
                cm, _ = pick_spawns._evaluate_duel_candidates(env, cand, reach, pick_spawns._los_fn(env))
                by_xy = {(int(c[0]), int(c[1])): m for c, m in zip(cand, cm)}
                return by_xy[xy]

        def _corridor(items, *, q2=True):
            g = MiniGrid(-64, 1920, -128, 128, bot=-64, top=256)
            g.carve((0, -96, 1856, 96), 0, 192)
            g.spawn(128, 0, 0, 'west')
            for cls, ix, iy, lbl in items:
                g.item(cls, ix, iy, 0, lbl)
            return self._q2_dict(g) if q2 else g.to_dict()

        # 2. Between QW (2.5/4.0s) and Q2 (3.5/4.9s) thresholds:
        #    RG at x=960 -> 832u/300 = 2.77s; CA at x=1472 -> 1344u/300 = 4.48s -> NOT trapped in Q2
        m_q2_ok = _eval_spot(_corridor([
            ('weapon_railgun', 960, 0, 'RG'),
            ('item_armor_combat', 1472, 0, 'CA'),
        ], q2=True))
        self.assertGreater(m_q2_ok['rec_weapon_s'], pick_spawns.TRAPPED_WEAPON_S)
        self.assertLessEqual(m_q2_ok['rec_weapon_s'], pick_spawns.Q2_TRAPPED_WEAPON_S)
        self.assertGreater(m_q2_ok['rec_armor_s'], pick_spawns.TRAPPED_ARMOR_S)
        self.assertLessEqual(m_q2_ok['rec_armor_s'], pick_spawns.Q2_TRAPPED_ARMOR_S)
        self.assertFalse(m_q2_ok['trapped'])
        self.assertFalse(m_q2_ok['stranded'])

        # 3. Same distances in QW (832u/320 = 2.60s > 2.5s, 1344u/320 = 4.20s > 4.0s) -> still trapped
        m_qw_trap = _eval_spot(_corridor([
            ('weapon_rocketlauncher', 960, 0, 'RL'),
            ('item_armor2', 1472, 0, 'YA'),
        ], q2=False))
        self.assertTrue(m_qw_trap['trapped'])
        self.assertTrue(m_qw_trap['stranded'])

        # 4. Q2 weapon-only > 3.5s (1088u/300 = 3.63s) -> trapped
        m_q2_weap = _eval_spot(_corridor([
            ('weapon_railgun', 1216, 0, 'RG'),
            ('item_armor_combat', 640, 0, 'CA'),
        ], q2=True))
        self.assertGreater(m_q2_weap['rec_weapon_s'], pick_spawns.Q2_TRAPPED_WEAPON_S)
        self.assertLessEqual(m_q2_weap['rec_armor_s'], pick_spawns.Q2_TRAPPED_ARMOR_S)
        self.assertTrue(m_q2_weap['trapped'])

        # 5. Q2 armor-only > 4.9s (1536u/300 = 5.12s) -> trapped
        m_q2_arm = _eval_spot(_corridor([
            ('weapon_railgun', 640, 0, 'RG'),
            ('item_armor_combat', 1664, 0, 'CA'),
        ], q2=True))
        self.assertLessEqual(m_q2_arm['rec_weapon_s'], pick_spawns.Q2_TRAPPED_WEAPON_S)
        self.assertGreater(m_q2_arm['rec_armor_s'], pick_spawns.Q2_TRAPPED_ARMOR_S)
        self.assertTrue(m_q2_arm['trapped'])

        # 6. Q2 contested weapon race (margin < 0) under < 1.5s intercept -> still trapped
        m_q2_race = _eval_spot(_corridor([
            ('item_armor_body', 448, 0, 'BA'),
            ('weapon_railgun', 576, 0, 'RG'),
            ('item_armor_combat', 352, 0, 'CA'),
        ], q2=True))
        self.assertLessEqual(m_q2_race['rec_weapon_s'], pick_spawns.Q2_TRAPPED_WEAPON_S)
        self.assertLessEqual(m_q2_race['rec_armor_s'], pick_spawns.Q2_TRAPPED_ARMOR_S)
        self.assertLess(m_q2_race['weapon_race_margin_s'], 0.0)
        self.assertLess(m_q2_race['intercept_min_s'], pick_spawns.TRAPPED_RACE_INTERCEPT_S)
        self.assertTrue(m_q2_race['trapped'])

    def test_q2_mega_counts_as_control_item_in_duel_mode(self):
        # MH-only Q2 duel room (no BA): verify item_health_mega drives dist_mh_3d,
        # intercept_mh_s, intercept_min_s, los_mh, hot, and weapon_race_margin_s.
        g = MiniGrid(-128, 1024, -192, 192, bot=-64, top=256)
        g.carve((0, -128, 896, 128), 0, 192)
        g.spawn(128, 0, 0, 'west')
        g.item('item_health_mega', 128, 0, 0, 'MH')
        g.item('weapon_railgun', 768, 0, 0, 'RG')
        g.item('item_armor_combat', 768, 64, 0, 'CA')

        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / 'q2_mh_ctrl.json'
            jp.write_text(json.dumps(self._q2_dict(g)), encoding='utf-8')
            env = pick_spawns._load_check_env(str(jp))
            cand, reach = pick_spawns._build_candidates(env, 192, sort_candidates=True)
            cm, _ = pick_spawns._evaluate_duel_candidates(env, cand, reach, pick_spawns._los_fn(env))
            by_xy = {(int(c[0]), int(c[1])): m for c, m in zip(cand, cm)}
            m = by_xy[(448, 0)]  # 320u east of MH (128,0), 320u west of RG (768,0), open LOS
            self.assertIsNone(m['dist_ra_3d'])
            self.assertEqual(m['dist_mh_3d'], 320.0)
            self.assertAlmostEqual(m['intercept_mh_s'], round(320.0 / 300.0, 2), places=2)
            self.assertEqual(m['intercept_min_s'], m['intercept_mh_s'])
            self.assertTrue(m['los_mh'])
            self.assertTrue(m['hot'])
            # Controller at MH is 640u from RG vs spawn 320u from RG -> positive race margin
            self.assertIsNotNone(m['weapon_race_margin_s'])
            self.assertGreater(m['weapon_race_margin_s'], 0.9)

    def test_pick_spawns_sym_rejects_all_spots_when_only_64u_ceiling_exists_in_q2(self):
        import pick_spawns_sym

        # Entire symmetric arena has a 64u ceiling: valid in QW, rejected completely in Q2 (< 66u).
        g = MiniGrid(-512, 512, -384, 384, bot=-64, top=256)
        g.carve((-448, -320, 448, 320), 0, 64)
        # Center sightline baffle so symmetric halves don't see each other
        g.fill((-32, -320, 32, 320), 0, 64)
        g.carve((-32, -64, 32, 64), 0, 64)
        g.spawn(-256, 0, 0, 'west')

        with tempfile.TemporaryDirectory() as td:
            jp_qw = pathlib.Path(td) / 'sym_64u_qw.json'
            jp_qw.write_text(json.dumps(g.to_dict()), encoding='utf-8')
            jp_q2 = pathlib.Path(td) / 'sym_64u_q2.json'
            jp_q2.write_text(json.dumps(self._q2_dict(g)), encoding='utf-8')

            res_qw = pick_spawns_sym.solve_sym_spawns(str(jp_qw), sym='rotate', seeds=40)
            res_q2 = pick_spawns_sym.solve_sym_spawns(str(jp_q2), sym='rotate', seeds=40)

        self.assertGreater(res_qw['candidates'], 0)
        self.assertGreater(res_qw['count'], 0)
        self.assertEqual(res_q2['game'], 'q2')
        self.assertEqual(res_q2['candidates'], 0)
        self.assertEqual(res_q2['count'], 0)

    def test_routes_py_q2_and_qw_speeds(self):
        # Straight corridor [-384..384] x [-128..128], CTF flags at (-320, 0, 0) and (320, 0, 0) -> 640u
        g = MiniGrid(-448, 448, -192, 192, bot=-64, top=256)
        g.carve((-384, -128, 384, 128), 0, 192)
        g.spawn(-320, 0, 0, 'blue')
        g.item('item_flag_team2', -320, 0, 0, 'BLUE')
        g.item('item_flag_team1', 320, 0, 0, 'RED')

        with tempfile.TemporaryDirectory() as td:
            jp_qw = pathlib.Path(td) / 'ctf_qw.json'
            jp_qw.write_text(json.dumps(g.to_dict()), encoding='utf-8')
            jp_q2 = pathlib.Path(td) / 'ctf_q2.json'
            jp_q2.write_text(json.dumps(self._q2_dict(g)), encoding='utf-8')

            proc_qw = subprocess.run(
                [sys.executable, str(QMAP_DIR / 'routes.py'), str(jp_qw)],
                capture_output=True, text=True, check=True,
            )
            proc_q2 = subprocess.run(
                [sys.executable, str(QMAP_DIR / 'routes.py'), str(jp_q2)],
                capture_output=True, text=True, check=True,
            )
            # QW output unchanged: 320 u/s and 460 u/s, no "(grapple)"
            self.assertIn('640 units', proc_qw.stdout)
            self.assertIn('2.0 s at 320 u/s', proc_qw.stdout)
            self.assertIn('1.4 s at 460 u/s', proc_qw.stdout)
            self.assertNotIn('grapple', proc_qw.stdout)

            # Q2 output: 300 u/s walk (640/300 = 2.1s) and 650 u/s best-case grapple pull (640/650 = 1.0s)
            self.assertIn('640 units', proc_q2.stdout)
            self.assertIn('2.1 s at 300 u/s', proc_q2.stdout)
            self.assertIn('1.0 s at 650 u/s (grapple, best case)', proc_q2.stdout)
            self.assertNotIn('320 u/s', proc_q2.stdout)
            self.assertNotIn('460 u/s', proc_q2.stdout)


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
            g = payload['maps'][0]['grades']
            self.assertEqual(m['dm_spawns'], 2)
            self.assertEqual(m['trapped_recovery_count'], 0)
            self.assertIsNone(m['ya_mh_best_cycle_s'])
            self.assertIsNone(m['intercept_min_median_s'])
            self.assertIsNone(m['safe_weapon_race_share'])
            self.assertEqual(g['safe_weapon_race_share'], 'n/a')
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

    def test_q2_bsp38_ibsp_and_qbsp_duel_profile_sound_los_and_items(self):
        # Long Q2 room x in [0, 1792], y in [0, 512], z in [0, 256]
        # Divider wall at x in [512, 576], y in [0, 384] leaving a doorway at y in [384, 512].
        # BA at (128, 128, 0):
        #   - S0 at (320, 128, 24): direct LOS from BA, within 1080u (d=192u), hot spawn
        #   - S1 at (1168, 128, 24): behind divider wall -> NO direct LOS, >1000u QW radius
        #     but <=1080u Q2 ATTN_IDLE respawn radius (d=1040u) -> MUST be audible in Q2!
        #   - S2 at (1600, 128, 24): far east -> beyond 1080u ATTN_IDLE from BA (d=1472u,
        #     even though <=2080u ATTN_NORM) -> NOT audible!
        # Includes Q2 items: BA, CA, JA, MH, RL, RG, CG, H10, H25, plus info_player_start.
        with tempfile.TemporaryDirectory() as td:
            for qbism, fname in ((False, 'q2_duel_ibsp.bsp'), (True, 'q2_duel_qbsp.bsp')):
                with self.subTest(qbism=qbism):
                    bsp_path = _write_synthetic_q2_duel_bsp(
                        pathlib.Path(td) / fname,
                        room=(0.0, 0.0, 0.0, 1792.0, 512.0, 256.0),
                        world_boxes=[(512.0, 0.0, 0.0, 576.0, 384.0, 256.0)],
                        spawns=[
                            (320.0, 128.0, 24.0),
                            (1168.0, 128.0, 24.0),
                            (1600.0, 128.0, 24.0),
                        ],
                        extra_ents=[
                            '{\n"classname" "info_player_start"\n"origin" "128 384 24"\n}',
                        ],
                        items=[
                            ('item_armor_body', 128.0, 128.0, 0.0),
                            ('item_armor_combat', 1536.0, 256.0, 0.0),
                            ('item_armor_jacket', 1168.0, 384.0, 0.0),
                            ('item_health_mega', 128.0, 256.0, 0.0),
                            ('weapon_rocketlauncher', 1600.0, 384.0, 0.0),
                            ('weapon_railgun', 1168.0, 256.0, 0.0),
                            ('weapon_chaingun', 832.0, 256.0, 0.0),
                            ('item_health', 960.0, 128.0, 0.0),
                            ('item_health_large', 1344.0, 256.0, 0.0),
                        ],
                        qbism=qbism,
                    )
                    rep, _prep = duelprofile.duel_profile(bsp_path, rj=False)

                    self.assertEqual(rep['game'], 'q2')
                    self.assertEqual(rep['walk_speed'], 300.0)
                    self.assertEqual(rep['respawn_hear_dist'], 1080.0)

                    inv = rep['inventory_counts']
                    for k in ('BA', 'CA', 'JA', 'MH', 'RL', 'RG', 'CG', 'H10', 'H25'):
                        self.assertEqual(inv.get(k), 1, f'Expected 1 {k} in Q2 inventory: {inv}')

                    m = rep['metrics']
                    self.assertEqual(m['dm_spawns'], 3)
                    self.assertEqual(m['resolved_dm_spawns'], 3)
                    self.assertEqual(m['info_player_start_count'], 1)
                    # S0 (192u) and S1 (1040u) are <= 1080u from BA; S2 (1472u) is beyond 1080u
                    self.assertEqual(m['audible_from_ra_count'], 2)
                    self.assertEqual(m['direct_los_from_ctrl_count'], 1)

                    by_id = {s['id']: s for s in rep['spawns']}
                    self.assertTrue(by_id['S0']['direct_los_from_ra'])
                    self.assertTrue(by_id['S0']['audible_from_ra'])
                    self.assertEqual(by_id['S0']['sound_band_ra'], 'within 1080u')
                    self.assertTrue(by_id['S0']['hot_spawn'])

                    # S1 is 1040u from BA (> 1000u QW, <= 1080u Q2 ATTN_IDLE) and behind wall
                    self.assertFalse(by_id['S1']['direct_los_from_ra'])
                    self.assertTrue(by_id['S1']['audible_from_ra'])
                    self.assertEqual(by_id['S1']['sound_band_ra'], 'near 1080u clip')
                    self.assertEqual(by_id['S1']['recovery_viable_weapon']['id'], 'RG1')
                    self.assertEqual(by_id['S1']['recovery_strong_weapon']['id'], 'RG1')
                    self.assertEqual(by_id['S1']['recovery_armor']['id'], 'JA1')

                    # S2 is 1472u from BA (beyond 1080u ATTN_IDLE, even though <= 2080u ATTN_NORM)
                    self.assertFalse(by_id['S2']['audible_from_ra'])
                    self.assertEqual(by_id['S2']['sound_band_ra'], 'beyond 1080u')
                    self.assertEqual(by_id['S2']['recovery_viable_weapon']['id'], 'RL1')
                    self.assertEqual(by_id['S2']['recovery_armor']['id'], 'CA1')
                    # S2 (1600,128) -> RL1 (1600,384) = 256u at Q2 300 u/s (~0.85s, vs 0.80s at QW 320 u/s)
                    self.assertGreater(by_id['S2']['recovery_viable_weapon']['walk_s'], 0.82)

                    # CA1 <-> MH1 comeback loop resolves and computes ratio vs BA1 <-> CA1;
                    # sparse Q2 ratio (<5 ref maps) stays ungraded ('n/a') even when > 0.71
                    self.assertEqual(len(rep['ya_mh_loops']), 1)
                    lp = rep['ya_mh_loops'][0]
                    self.assertEqual(lp['ya_id'], 'CA1')
                    self.assertEqual(lp['mh_id'], 'MH1')
                    self.assertIsNotNone(lp['shortest_cycle_s'])
                    self.assertIsNotNone(lp['ra_ya_cycle_s'])
                    self.assertIsNotNone(lp['ya_mh_to_ra_ya_ratio'])
                    self.assertGreater(lp['ya_mh_to_ra_ya_ratio'], 0.71)
                    self.assertEqual(rep['grades']['ya_mh_to_ra_ya_ratio'], 'n/a')

    def test_q2_rj_cli_header_json_png_missing_refs_and_bad_version(self):
        # Room split by a 160u wall-ledge: BA on west floor (z=0) cannot walk up to the
        # z=160 overlook deck, so gaining LOS onto east spawn S0 requires a Q2 RJ hop.
        with tempfile.TemporaryDirectory() as td:
            bsp_path = _write_synthetic_q2_duel_bsp(
                pathlib.Path(td) / 'q2_rj_tlos.bsp',
                room=(0.0, 0.0, 0.0, 896.0, 384.0, 384.0),
                world_boxes=[(288.0, 0.0, 0.0, 448.0, 384.0, 160.0)],
                spawns=[
                    (704.0, 192.0, 24.0),   # S0: east floor, hidden from BA
                    (368.0, 192.0, 184.0),  # S1: z=160 overlook deck
                    (128.0, 192.0, 24.0),   # S2: west floor
                ],
                extra_ents=[
                    '{\n"classname" "info_player_start"\n"origin" "128 96 24"\n}',
                ],
                items=[
                    ('item_armor_body', 192.0, 192.0, 0.0),
                    ('item_armor_combat', 704.0, 96.0, 0.0),
                    ('item_health_mega', 128.0, 288.0, 0.0),
                    ('weapon_railgun', 640.0, 192.0, 0.0),
                ],
            )
            rep_rj, prep_rj = duelprofile.duel_profile(bsp_path, rj=True)
            rep_no_rj, _ = duelprofile.duel_profile(bsp_path, rj=False)

            self.assertTrue(rep_rj['rj_enabled'])
            self.assertFalse(rep_no_rj['rj_enabled'])
            # Q2-calibrated RJ defaults come from games.Q2.rj_defaults() (48.7 HP, 244.5u max_z)
            q2_rj_def = games.Q2.rj_defaults()
            self.assertAlmostEqual(prep_rj['navigation']['rj_config']['max_z'], q2_rj_def['max_z'], places=1)
            self.assertAlmostEqual(prep_rj['navigation']['rj_config']['health_cost'], q2_rj_def['health_cost'], places=1)
            # With Q2 RJ enabled, BA reaches the z=160 ledge to gain LOS on S0; without RJ it cannot
            t_rj = {s['id']: s['time_to_los_s'] for s in rep_rj['spawns']}['S0']
            t_no = {s['id']: s['time_to_los_s'] for s in rep_no_rj['spawns']}['S0']
            self.assertIsNotNone(t_rj)
            self.assertGreater(t_rj, 0.0)
            self.assertIsNone(t_no)

            # CLI prints one-line `game: q2` header, Q2 labels, and writes JSON + PNG cleanly
            out_json = pathlib.Path(td) / 'q2_rj.duel.json'
            out_png = pathlib.Path(td) / 'q2_rj.duel.png'
            cmd = [
                sys.executable, str(QMAP_DIR / 'duelprofile.py'), str(bsp_path),
                '--json', str(out_json),
            ]
            if HAS_MATPLOTLIB:
                cmd += ['--png', str(out_png)]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=120)
            self.assertTrue(proc.stdout.startswith('game: q2\n'), msg=proc.stdout[:200])
            self.assertIn('<=1080u', proc.stdout)
            self.assertIn('BA/MH (1080u ATTN_IDLE proxy, PVS-gated)', proc.stdout)
            self.assertIn('CA/JA med/max', proc.stdout)
            self.assertIn('11 Q2 duel reference maps', proc.stdout)
            self.assertIn('ref sparse    n/a', proc.stdout)
            payload = json.loads(out_json.read_text(encoding='utf-8'))
            self.assertEqual(payload['maps'][0]['game'], 'q2')
            self.assertEqual(payload['maps'][0]['grades']['ya_mh_to_ra_ya_ratio'], 'n/a')
            if HAS_MATPLOTLIB:
                self.assertTrue(out_png.is_file() and out_png.stat().st_size > 1000)

            # Standalone qmap/ copy without gallery/profiles/q2_duel_refs.json degrades cleanly
            import contextlib
            import io
            orig_path = duelprofile.Q2_DUEL_REFS_PATH
            try:
                duelprofile.Q2_DUEL_REFS_PATH = str(pathlib.Path(td) / '__missing_q2_duel_refs__.json')
                rep_missing = duelprofile.analyze(prep_rj)
                self.assertTrue(all(v == 'n/a' for v in rep_missing['grades'].values()))
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    duelprofile.print_report(rep_missing)
                out_missing = buf.getvalue()
                self.assertIn('game: q2\n', out_missing)
                self.assertIn('Q2 reference bands unavailable', out_missing)
            finally:
                duelprofile.Q2_DUEL_REFS_PATH = orig_path

            # Unsupported BSP version (e.g. version 30) still fails cleanly with exit 2
            bad_path = pathlib.Path(td) / 'bad_v30.bsp'
            bad_path.write_bytes((30).to_bytes(4, 'little') + b'\x00' * 124)
            with self.assertRaises(bsp.UnsupportedBSPVersionError):
                duelprofile.prepare(bad_path, rj=False)
            proc_bad = subprocess.run(
                [sys.executable, str(QMAP_DIR / 'duelprofile.py'), str(bad_path), '--no-rj'],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(proc_bad.returncode, 2)
            self.assertIn(bad_path.name, proc_bad.stderr)
            self.assertNotIn('Traceback', proc_bad.stderr)

    def test_q2_and_qw_trapped_recovery_thresholds(self):
        # Verify duelprofile.py uses Q2 trapped thresholds (3.5s weapon / 4.9s CA/JA) on BSP38
        # while keeping QW trapped thresholds (2.5s weapon / 4.0s YA/GA) unchanged on BSP29.
        with tempfile.TemporaryDirectory() as td:
            # 1. Q2 room: S0 at x=288 has ~2.88s to RG (x=1152) and ~4.59s to CA (x=1664) —
            #    above QW's 2.5/4.0s thresholds but inside Q2's 3.5/4.9s thresholds -> NOT trapped.
            #    S1 at x=64 has ~3.63s to RG and ~5.33s to CA -> trapped.
            q2_ok_path = _write_synthetic_q2_duel_bsp(
                pathlib.Path(td) / 'q2_trapped_ok.bsp',
                room=(0.0, 0.0, 0.0, 1856.0, 384.0, 256.0),
                spawns=[
                    (288.0, 192.0, 24.0),
                    (64.0, 192.0, 24.0),
                ],
                items=[
                    ('weapon_railgun', 1152.0, 192.0, 0.0),
                    ('item_armor_combat', 1664.0, 192.0, 0.0),
                ],
            )
            rep_q2, _ = duelprofile.duel_profile(q2_ok_path, rj=False)
            by_q2 = {s['id']: s for s in rep_q2['spawns']}
            self.assertGreater(by_q2['S0']['recovery_viable_weapon']['walk_s'], duelprofile.TRAPPED_WEAPON_S)
            self.assertLessEqual(by_q2['S0']['recovery_viable_weapon']['walk_s'], duelprofile.Q2_TRAPPED_WEAPON_S)
            self.assertGreater(by_q2['S0']['recovery_armor']['walk_s'], duelprofile.TRAPPED_ARMOR_S)
            self.assertLessEqual(by_q2['S0']['recovery_armor']['walk_s'], duelprofile.Q2_TRAPPED_ARMOR_S)
            self.assertFalse(by_q2['S0']['trapped_recovery'])
            self.assertTrue(by_q2['S1']['trapped_recovery'])
            self.assertEqual(rep_q2['metrics']['trapped_recovery_count'], 1)

            # 2. Q2 separate weapon-only (>3.5s) and armor-only (>4.9s) triggers
            q2_split_path = _write_synthetic_q2_duel_bsp(
                pathlib.Path(td) / 'q2_trapped_split.bsp',
                room=(0.0, 0.0, 0.0, 2048.0, 384.0, 256.0),
                spawns=[
                    (96.0, 192.0, 24.0),    # S0: ~1.8s to RG (ok), ~5.87s to CA (> 4.9s -> trapped)
                    (1856.0, 192.0, 24.0),  # S1: ~4.05s to RG (> 3.5s -> trapped), ~0s to CA (ok)
                ],
                items=[
                    ('weapon_railgun', 640.0, 192.0, 0.0),
                    ('item_armor_combat', 1856.0, 192.0, 0.0),
                ],
            )
            rep_split, _ = duelprofile.duel_profile(q2_split_path, rj=False)
            by_sp = {s['id']: s for s in rep_split['spawns']}
            self.assertLessEqual(by_sp['S0']['recovery_viable_weapon']['walk_s'], duelprofile.Q2_TRAPPED_WEAPON_S)
            self.assertGreater(by_sp['S0']['recovery_armor']['walk_s'], duelprofile.Q2_TRAPPED_ARMOR_S)
            self.assertTrue(by_sp['S0']['trapped_recovery'])
            self.assertGreater(by_sp['S1']['recovery_viable_weapon']['walk_s'], duelprofile.Q2_TRAPPED_WEAPON_S)
            self.assertLessEqual(by_sp['S1']['recovery_armor']['walk_s'], duelprofile.Q2_TRAPPED_ARMOR_S)
            self.assertTrue(by_sp['S1']['trapped_recovery'])

            # 3. Q2 lost weapon race (margin < 0) under < 1.5s intercept pressure triggers trapped_recovery
            #    even when walk times to weapon & armor are fast; losing the race at >= 1.5s does not.
            q2_race_path = _write_synthetic_q2_duel_bsp(
                pathlib.Path(td) / 'q2_trapped_race.bsp',
                room=(0.0, 0.0, 0.0, 1280.0, 384.0, 256.0),
                spawns=[
                    (192.0, 192.0, 24.0),   # S0: ~1.07s from BA (< 1.5s), loses race to RG -> trapped
                    (1152.0, 192.0, 24.0),  # S1: ~2.13s from BA (>= 1.5s), loses race to RG -> NOT trapped
                ],
                items=[
                    ('item_armor_body', 512.0, 192.0, 0.0),
                    ('weapon_railgun', 640.0, 192.0, 0.0),
                    ('item_armor_combat', 384.0, 192.0, 0.0),
                ],
            )
            rep_race, _ = duelprofile.duel_profile(q2_race_path, rj=False)
            by_rc = {s['id']: s for s in rep_race['spawns']}
            self.assertLessEqual(by_rc['S0']['recovery_viable_weapon']['walk_s'], duelprofile.Q2_TRAPPED_WEAPON_S)
            self.assertLessEqual(by_rc['S0']['recovery_armor']['walk_s'], duelprofile.Q2_TRAPPED_ARMOR_S)
            self.assertLess(by_rc['S0']['recovery_viable_weapon']['race_margin_s'], 0.0)
            self.assertLess(by_rc['S0']['intercept_min_s'], duelprofile.TRAPPED_RACE_INTERCEPT_S)
            self.assertTrue(by_rc['S0']['trapped_recovery'])
            self.assertLessEqual(by_rc['S1']['recovery_viable_weapon']['walk_s'], duelprofile.Q2_TRAPPED_WEAPON_S)
            self.assertLessEqual(by_rc['S1']['recovery_armor']['walk_s'], duelprofile.Q2_TRAPPED_ARMOR_S)
            self.assertLess(by_rc['S1']['recovery_viable_weapon']['race_margin_s'], 0.0)
            self.assertGreaterEqual(by_rc['S1']['intercept_min_s'], duelprofile.TRAPPED_RACE_INTERCEPT_S)
            self.assertFalse(by_rc['S1']['trapped_recovery'])
            self.assertEqual(rep_race['metrics']['trapped_recovery_count'], 1)

            # 4. Same geometry in QW BSP29: S0 (~2.70s to RL > 2.5s, ~4.30s to YA > 4.0s) is still trapped
            qw_path = pathlib.Path(td) / 'qw_trapped.bsp'
            _write_synthetic_bsp(
                qw_path,
                room=(0.0, 0.0, 0.0, 1856.0, 384.0, 256.0),
                spawns=[(288.0, 192.0, 24.0)],
                items=[
                    ('weapon_rocketlauncher', 1152.0, 192.0, 0.0),
                    ('item_armor2', 1664.0, 192.0, 0.0),
                ],
            )
            rep_qw, _ = duelprofile.duel_profile(qw_path, rj=False)
            self.assertGreater(rep_qw['spawns'][0]['recovery_viable_weapon']['walk_s'], duelprofile.TRAPPED_WEAPON_S)
            self.assertGreater(rep_qw['spawns'][0]['recovery_armor']['walk_s'], duelprofile.TRAPPED_ARMOR_S)
            self.assertTrue(rep_qw['spawns'][0]['trapped_recovery'])
            self.assertEqual(rep_qw['metrics']['trapped_recovery_count'], 1)


if __name__ == '__main__':
    unittest.main()
