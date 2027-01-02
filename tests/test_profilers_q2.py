"""Regression tests for Q2 BSP38 mode in itemprofile.py, combatprofile.py, and trafficprofile.py (CDEFG-85).

Self-contained: builds synthetic IBSP:38 and QBSP:38 worlds without ericw-tools or external BSPs.

Run from the repository root:
    python3 -m unittest tests/test_profilers_q2.py -v
"""
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
QMAP_DIR = REPO_ROOT / 'qmap'
TESTS_DIR = REPO_ROOT / 'tests'
for _p in (str(QMAP_DIR), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import games  # noqa: E402

HAS_NUMBA = importlib.util.find_spec('numba') is not None
HAS_SCIPY = importlib.util.find_spec('scipy') is not None
HAS_MATPLOTLIB = importlib.util.find_spec('matplotlib') is not None

if HAS_NUMBA:
    import combatprofile  # noqa: E402
    import itemprofile  # noqa: E402
    import trace  # noqa: E402
    from test_combatprofile import _write_synthetic_arena_bsp  # noqa: E402
    from test_vprofile_q2 import _room_shell, _solid, _write_q2_bsp  # noqa: E402
if HAS_NUMBA and HAS_SCIPY:
    import trafficprofile  # noqa: E402


@unittest.skipUnless(HAS_NUMBA, 'numba required for Q2 itemprofile/combatprofile tests')
class TestItemProfileQ2(unittest.TestCase):
    def _q2_item_arena(self, td, name, *, with_baffle=False, ba_pos=(384, 384, 16), qbism=False):
        brushes = _room_shell(0, 0, 0, 512, 512, 256)
        if with_baffle:
            brushes.append(_solid(240, 64, 0, 272, 448, 256))
        ents = [
            {'classname': 'worldspawn', 'message': name},
            {'classname': 'info_player_start', 'origin': '64 64 24', 'angle': '0'},
            {'classname': 'info_player_deathmatch', 'origin': '64 448 24', 'angle': '0'},
            {'classname': 'info_player_deathmatch', 'origin': '448 64 24', 'angle': '180'},
            {'classname': 'weapon_rocketlauncher', 'origin': '128 128 16'},
            {'classname': 'weapon_railgun', 'origin': '384 128 16'},
            {'classname': 'item_armor_body', 'origin': f'{ba_pos[0]} {ba_pos[1]} {ba_pos[2]}'},
            {'classname': 'item_armor_combat', 'origin': '256 32 16'},
            {'classname': 'item_health_mega', 'origin': '128 384 16'},
            {'classname': 'item_health_small', 'origin': '192 64 16'},
            {'classname': 'item_health', 'origin': '192 128 16'},
            {'classname': 'item_health_large', 'origin': '192 192 16'},
            {'classname': 'ammo_rockets', 'origin': '128 192 16'},
            {'classname': 'ammo_slugs', 'origin': '384 192 16'},
            {'classname': 'item_quad', 'origin': '448 448 16', 'spawnflags': '2048'},
        ]
        return _write_q2_bsp(td, name, brushes, ents, qbism=qbism)

    def test_q2_route_matrix_rl_rg_ba_mh_rj_json_png_and_header(self):
        with tempfile.TemporaryDirectory() as td:
            for qbism, fname in ((False, 'q2_items_ibsp.bsp'), (True, 'q2_items_qbsp.bsp')):
                with self.subTest(qbism=qbism):
                    bsp_path = self._q2_item_arena(td, fname, qbism=qbism)
                    out_json = Path(td) / f'{fname}.json'
                    out_png = Path(td) / f'{fname}.png'
                    cli = [str(bsp_path), '--rj', '--json', str(out_json)]
                    if HAS_MATPLOTLIB:
                        cli += ['--png', str(out_png)]
                    buf = io.StringIO()
                    with redirect_stdout(buf):
                        itemprofile.main(cli)
                    txt = buf.getvalue()
                    self.assertTrue(txt.startswith('game: q2\n'), f'Expected game: q2 header, got:\n{txt[:120]}')
                    self.assertIn('nearest RL/RG:', txt)
                    self.assertNotIn('nearest RL/LG:', txt)
                    self.assertIn('300 u/s', txt)
                    self.assertIn('2080u ATTN_NORM', txt)
                    self.assertIn('3-item cycle (BA1/CA1/MH1)', txt)
                    self.assertIn('RL + RG + armor/MH', txt)
                    self.assertIn('regular health 37 (1xH2 + 1xH10 + 1xH25)', txt)

                    payload = json.loads(out_json.read_text(encoding='utf-8'))
                    self.assertIn('Q2 g_items.c', payload['quantity_basis'])
                    rep = payload['maps'][0]
                    self.assertEqual(rep['game'], 'q2')
                    self.assertEqual(len(rep['excluded_not_deathmatch']), 1)
                    self.assertEqual(rep['excluded_not_deathmatch'][0]['kind'], 'QUAD')
                    self.assertIn('rl_rg_resource_groups', rep)
                    self.assertNotIn('rl_lg_resource_groups', rep)
                    self.assertEqual(rep['supply']['regular_health'], 37)
                    self.assertEqual(rep['supply']['loose_ammo']['rockets'], 5)
                    self.assertEqual(rep['supply']['loose_ammo']['slugs'], 10)
                    self.assertEqual(rep['supply']['loose_ammo_boxes']['rockets'], {'boxes': 1})

                    # Route matrix includes RL1, RG1, BA1, MH1 (plus CA1) and zero LG
                    pair_ids = {(p['from_id'], p['to_id']) for p in rep['pairs']}
                    for src in ('RL1', 'RG1', 'BA1', 'MH1'):
                        for dst in ('RL1', 'RG1', 'BA1', 'MH1'):
                            if src != dst:
                                self.assertIn((src, dst), pair_ids)
                    self.assertFalse(any('LG' in p['from_id'] or 'LG' in p['to_id'] for p in rep['pairs']))
                    self.assertEqual(rep['unresolved_stances'], [])

                    # Q2 RJ defaults came from games.Q2.rj_defaults()
                    rj_cfg = rep['rj_shortcuts']['rj_config']
                    q2_rj = games.Q2.rj_defaults()
                    self.assertAlmostEqual(rj_cfg['max_z'], q2_rj['max_z'], places=1)
                    self.assertAlmostEqual(rj_cfg['health_cost'], q2_rj['health_cost'], places=1)
                    if HAS_MATPLOTLIB:
                        self.assertTrue(out_png.read_bytes().startswith(b'\x89PNG'))

    def test_q2_itemprofile_diff_and_cross_game_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            b1 = self._q2_item_arena(td, 'q2_b1.bsp', with_baffle=False)
            b2 = self._q2_item_arena(td, 'q2_b2.bsp', with_baffle=True)
            out_json = Path(td) / 'items_diff.json'
            out_png = Path(td) / 'items_diff.png'
            cli = ['--diff', str(b1), str(b2), '--json', str(out_json)]
            if HAS_MATPLOTLIB:
                cli += ['--png', str(out_png)]
            buf = io.StringIO()
            with redirect_stdout(buf):
                itemprofile.main(cli)
            txt = buf.getvalue()
            self.assertTrue(txt.startswith('game: q2\n'), txt[:120])
            self.assertIn('item diff: q2_b1 -> q2_b2', txt)
            payload = json.loads(out_json.read_text(encoding='utf-8'))
            self.assertEqual(payload['game'], 'q2')
            diff = payload['diff']
            self.assertGreater(diff['matched_pairs'], 0)
            # Baffle forces RL1 -> RG1 detour across x=256, increasing route cost
            rl_to_rg = next(d for d in diff['pair_deltas'] if d['from_id'] == 'RL1' and d['to_id'] == 'RG1')
            self.assertGreater(rl_to_rg['delta_cost'], 32.0)
            if HAS_MATPLOTLIB:
                self.assertTrue(out_png.read_bytes().startswith(b'\x89PNG'))

            # Mismatched Q1 vs Q2 diff must fail cleanly
            q1_bsp = Path(td) / 'q1.bsp'
            _write_synthetic_arena_bsp(q1_bsp, with_balcony=False)
            r_q1 = itemprofile.analyze(itemprofile.prepare(q1_bsp))
            r_q2 = itemprofile.analyze(itemprofile.prepare(b1))
            with self.assertRaisesRegex(ValueError, 'matching games'):
                itemprofile.compare(r_q1, r_q2)

    def test_itemprofile_diff_spatial_matching_and_availability_changes(self):
        with tempfile.TemporaryDirectory() as td:
            # Build b1 with two RLs (one reachable at 128,128; one on a sealed-off ledge/unreachable or distant at 384,384)
            # and a BA at 384,128.
            brushes = _room_shell(0, 0, 0, 512, 512, 256)
            base_ents = [
                {'classname': 'worldspawn', 'message': 'spatial_b1'},
                {'classname': 'info_player_start', 'origin': '64 64 24', 'angle': '0'},
                {'classname': 'info_player_deathmatch', 'origin': '64 448 24', 'angle': '0'},
                {'classname': 'weapon_rocketlauncher', 'origin': '128 128 16'},
                {'classname': 'weapon_railgun', 'origin': '384 128 16'},
                {'classname': 'item_armor_body', 'origin': '384 384 16'},
                {'classname': 'item_health_mega', 'origin': '128 384 16'},
            ]
            b1 = _write_q2_bsp(td, 'spatial_b1.bsp', brushes, base_ents)

            # b2 inserts a NEW RL *ahead* of the existing RL in entity order -> existing RL renumbers RL1 -> RL2
            b2_ents = list(base_ents[:3]) + [
                {'classname': 'weapon_rocketlauncher', 'origin': '256 256 16'},
            ] + list(base_ents[3:])
            b2_ents[0] = {'classname': 'worldspawn', 'message': 'spatial_b2_insert'}
            b2 = _write_q2_bsp(td, 'spatial_b2_insert.bsp', brushes, b2_ents)

            p1 = itemprofile.prepare(b1)
            p2 = itemprofile.prepare(b2)
            r1 = itemprofile.analyze(p1)
            r2 = itemprofile.analyze(p2)
            diff_ins = itemprofile.compare(r1, r2)
            # Existing RL1 (128,128) must pair with RL2 (128,128) at distance 0; RL1 (256,256) is added!
            rl_match = next(m for m in diff_ins['matched_items'] if m['kind'] == 'RL')
            self.assertEqual(rl_match['before_id'], 'RL1')
            self.assertEqual(rl_match['after_id'], 'RL2')
            self.assertEqual(rl_match['distance'], 0.0)
            self.assertEqual([it['id'] for it in diff_ins['added_items']], ['RL1'])
            self.assertEqual(diff_ins['removed_items'], [])
            # Zero phantom route shifts across matched pairs
            for d in diff_ins['pair_deltas']:
                self.assertEqual(d['delta_cost'], 0.0)
            txt_ins = itemprofile.format_diff_report(diff_ins)
            self.assertIn('added RL1', txt_ins)
            self.assertNotIn('moved ', txt_ins)
            self.assertIn('unchanged across matched pairs', txt_ins)
            if HAS_MATPLOTLIB:
                png_ins = Path(td) / 'spatial_insert.png'
                itemprofile.draw_diff(r1, r2, diff_ins, p1, p2, png_ins)
                self.assertTrue(png_ins.read_bytes().startswith(b'\x89PNG'))

            # b3 reverses the two RLs in entity order and nudges BA by 32u (within 64u match radius)
            b3_ents = list(b2_ents[:3]) + [
                {'classname': 'weapon_rocketlauncher', 'origin': '128 128 16'},
                {'classname': 'weapon_rocketlauncher', 'origin': '256 256 16'},
                {'classname': 'weapon_railgun', 'origin': '384 128 16'},
                {'classname': 'item_armor_body', 'origin': '352 384 16'},
                {'classname': 'item_health_mega', 'origin': '128 384 16'},
            ]
            b3_ents[0] = {'classname': 'worldspawn', 'message': 'spatial_b3_reorder'}
            b3 = _write_q2_bsp(td, 'spatial_b3_reorder.bsp', brushes, b3_ents)
            r3 = itemprofile.analyze(itemprofile.prepare(b3))
            diff_reord = itemprofile.compare(r2, r3)
            self.assertEqual(diff_reord['added_items'], [])
            self.assertEqual(diff_reord['removed_items'], [])
            moved_by_id = {m['after_id']: m for m in diff_reord['matched_items']}
            self.assertEqual(moved_by_id['RL1']['before_id'], 'RL2')
            self.assertEqual(moved_by_id['RL1']['distance'], 0.0)
            self.assertEqual(moved_by_id['RL2']['before_id'], 'RL1')
            self.assertEqual(moved_by_id['RL2']['distance'], 0.0)
            self.assertEqual(moved_by_id['BA1']['distance'], 32.0)

            # b4 seals off the east half with a full wall so routes to/from RG1 & BA1 become None (value -> None)
            sealed_brushes = brushes + [_solid(240, 0, 0, 272, 512, 256)]
            b4_ents = list(base_ents)
            b4_ents[0] = {'classname': 'worldspawn', 'message': 'spatial_b4_sealed'}
            b4 = _write_q2_bsp(td, 'spatial_b4_sealed.bsp', sealed_brushes, b4_ents)
            r4 = itemprofile.analyze(itemprofile.prepare(b4))
            diff_lost = itemprofile.compare(r1, r4)
            lost_pairs = [d for d in diff_lost['pair_deltas'] if d['status_change'] == 'lost']
            self.assertTrue(lost_pairs, 'Breaking routes to RG1/BA1 must record status_change=="lost"')
            txt_lost = itemprofile.format_diff_report(diff_lost)
            self.assertIn('route availability changes:', txt_lost)
            self.assertIn('[lost]', txt_lost)
            self.assertNotIn('unchanged across matched pairs', txt_lost)
            self.assertIn('unresolved stances: newly unresolved RG1, BA1', txt_lost)

            # Reversing b4 -> b1 reports gained routes (None -> value) and resolved stances
            diff_gained = itemprofile.compare(r4, r1)
            gained_pairs = [d for d in diff_gained['pair_deltas'] if d['status_change'] == 'gained']
            self.assertTrue(gained_pairs)
            txt_gained = itemprofile.format_diff_report(diff_gained)
            self.assertIn('[gained]', txt_gained)
            self.assertIn('unresolved stances: resolved RG1, BA1', txt_gained)

            # Unresolved pickup renumbered by inserting an RL ahead of it or reversing order
            # must report as unchanged through the spatial match rather than raw IDs.
            unres_brushes = brushes + [_solid(352, 352, 0, 512, 512, 160)]  # high unreachable ledge
            u1_ents = [
                {'classname': 'worldspawn', 'message': 'unres_b1'},
                {'classname': 'info_player_start', 'origin': '64 64 24', 'angle': '0'},
                {'classname': 'weapon_rocketlauncher', 'origin': '128 128 16'},
                {'classname': 'weapon_rocketlauncher', 'origin': '448 448 176'},  # RL2 unresolved
                {'classname': 'item_armor_body', 'origin': '384 128 16'},
            ]
            u2_ents = list(u1_ents[:2]) + [
                {'classname': 'weapon_rocketlauncher', 'origin': '256 128 16'},  # new RL1 shifts RL2 -> RL3
            ] + list(u1_ents[2:])
            u2_ents[0] = {'classname': 'worldspawn', 'message': 'unres_b2_insert'}
            u3_ents = list(u1_ents[:2]) + [
                {'classname': 'weapon_rocketlauncher', 'origin': '448 448 176'},  # reversed: RL2 -> RL1
                {'classname': 'weapon_rocketlauncher', 'origin': '128 128 16'},
                {'classname': 'item_armor_body', 'origin': '384 128 16'},
            ]
            u3_ents[0] = {'classname': 'worldspawn', 'message': 'unres_b3_reverse'}
            ru1 = itemprofile.analyze(itemprofile.prepare(_write_q2_bsp(td, 'unres_b1.bsp', unres_brushes, u1_ents)))
            ru2 = itemprofile.analyze(itemprofile.prepare(_write_q2_bsp(td, 'unres_b2.bsp', unres_brushes, u2_ents)))
            ru3 = itemprofile.analyze(itemprofile.prepare(_write_q2_bsp(td, 'unres_b3.bsp', unres_brushes, u3_ents)))
            self.assertEqual(ru1['unresolved_stances'], ['RL2'])
            self.assertEqual(ru2['unresolved_stances'], ['RL3'])
            self.assertEqual(ru3['unresolved_stances'], ['RL1'])
            txt_u_ins = itemprofile.format_diff_report(itemprofile.compare(ru1, ru2))
            self.assertIn('unresolved stances: unchanged (RL3(was RL2))', txt_u_ins)
            txt_u_rev = itemprofile.format_diff_report(itemprofile.compare(ru1, ru3))
            self.assertIn('unresolved stances: unchanged (RL1(was RL2))', txt_u_rev)

            # b5 moves the unique RL1 by 128u (> 64u match radius): unique leftover fallback
            # must still match RL1 -> RL1 as a move and preserve its route deltas rather than
            # splitting into removed RL1 + added RL1.
            b5_ents = [
                (dict(e, origin='256 128 16') if e.get('classname') == 'weapon_rocketlauncher' else dict(e))
                for e in base_ents
            ]
            b5_ents[0] = {'classname': 'worldspawn', 'message': 'spatial_b5_far_move'}
            b5 = _write_q2_bsp(td, 'spatial_b5_far_move.bsp', brushes, b5_ents)
            r5 = itemprofile.analyze(itemprofile.prepare(b5))
            diff_far = itemprofile.compare(r1, r5)
            self.assertEqual(diff_far['added_items'], [])
            self.assertEqual(diff_far['removed_items'], [])
            self.assertEqual(diff_far['added_pairs'], [])
            self.assertEqual(diff_far['removed_pairs'], [])
            rl_far = next(m for m in diff_far['matched_items'] if m['kind'] == 'RL')
            self.assertEqual(rl_far['before_id'], 'RL1')
            self.assertEqual(rl_far['after_id'], 'RL1')
            self.assertEqual(rl_far['distance'], 128.0)
            rl_to_rg_far = next(d for d in diff_far['pair_deltas'] if d['from_id'] == 'RL1' and d['to_id'] == 'RG1')
            self.assertLess(rl_to_rg_far['delta_cost'], -64.0)
            txt_far = itemprofile.format_diff_report(diff_far)
            self.assertIn('moved RL1 128.0u', txt_far)
            self.assertNotIn('added RL1', txt_far)
            self.assertNotIn('removed RL1', txt_far)
            self.assertIn('largest route shifts:', txt_far)

    def test_q2_glass_window_transparent_to_item_sightlines_but_solid_to_touch(self):
        with tempfile.TemporaryDirectory() as td:
            # Glass partition (CONTENTS_WINDOW) splits x < 248 and x > 264 across the middle,
            # leaving a doorway at y in [0..96] so both sides are walkable while RL1 (128,256)
            # and RG1 (384,256) face each other directly across the window.
            # A thin glass display case at x in [248..264], y in [384..512] separates a sealed
            # side alcove (x in [264..320], y in [416..480]) holding a MH1 at (288,448) only 32u
            # from reachable floor at x=240: nearby_touch_stance must NOT reach through glass.
            brushes = _room_shell(0, 0, 0, 512, 512, 256) + [
                _solid(248, 96, 0, 264, 512, 256, contents=trace.CONTENTS_WINDOW),
                _solid(264, 384, 0, 512, 400, 256),  # solid south wall of sealed glass alcove
            ]
            ents = [
                {'classname': 'worldspawn', 'message': 'q2_window'},
                {'classname': 'info_player_start', 'origin': '64 64 24', 'angle': '0'},
                {'classname': 'info_player_deathmatch', 'origin': '64 256 24', 'angle': '0'},
                {'classname': 'weapon_rocketlauncher', 'origin': '128 256 16'},
                {'classname': 'weapon_railgun', 'origin': '384 256 16'},
                {'classname': 'item_armor_body', 'origin': '384 128 16'},
                {'classname': 'item_health_mega', 'origin': '288 448 16'},
            ]
            bsp_path = _write_q2_bsp(td, 'q2_window.bsp', brushes, ents)
            prep = itemprofile.prepare(bsp_path)
            rep = itemprofile.analyze(prep)
            rl_to_rg = next(p for p in rep['pairs'] if p['from_id'] == 'RL1' and p['to_id'] == 'RG1')
            self.assertTrue(
                rl_to_rg['world_eye_los'],
                'CONTENTS_WINDOW glass must not block Q2 visual item sightlines (MASK_OPAQUE)',
            )
            mh = next(it for it in rep['items'] if it['id'] == 'MH1')
            self.assertEqual(
                mh['projection']['status'], 'unresolved',
                'nearby_touch_stance must still treat CONTENTS_WINDOW glass as solid (MASK_SOLID)',
            )


@unittest.skipUnless(HAS_NUMBA, 'numba required for Q2 combatprofile tests')
class TestCombatProfileQ2(unittest.TestCase):
    def _q2_balcony_arena(self, td, name, *, with_baffle=False, baffle_as_func_wall=False):
        # 512x512 room with a 128u-high overlook balcony on x in [0, 128]
        brushes = _room_shell(0, 0, 0, 512, 512, 320) + [
            _solid(0, 0, 0, 128, 512, 128),
        ]
        submodels = []
        ents = [
            {'classname': 'worldspawn', 'message': name},
            {'classname': 'info_player_start', 'origin': '64 256 152', 'angle': '0'},
            {'classname': 'info_player_deathmatch', 'origin': '384 256 24', 'angle': '180'},
        ]
        if with_baffle:
            baffle = _solid(256, 128, 0, 288, 384, 224)
            if baffle_as_func_wall:
                submodels.append([baffle])
                ents.append({'classname': 'func_wall', 'model': '*1'})
            else:
                brushes.append(baffle)
        return _write_q2_bsp(td, name, brushes, ents, submodels=submodels or None)

    def test_combat_model_uses_q2_weapon_numbers_and_rail_time_to_cover(self):
        qw_m = combatprofile.combat_model(games.QW)
        q2_m = combatprofile.combat_model(games.Q2)
        self.assertTrue(qw_m['calibrated'])
        self.assertTrue(q2_m['calibrated'])
        self.assertIsNone(q2_m['slow_zone_disengage_s'])
        self.assertEqual(qw_m['walk_speed'], games.QW.max_speed)
        self.assertEqual(qw_m['overlook_range'], 1200.0)
        self.assertEqual(qw_m['shelter_max_sightline'], 0.0)
        self.assertIsNone(qw_m['long_hitscan_weapon'])

        self.assertEqual(q2_m['walk_speed'], games.Q2.max_speed)
        self.assertEqual(q2_m['rocket_speed'], games.Q2.weapons['rocket'].speed)
        self.assertEqual(q2_m['rocket_splash_radius'], games.Q2.weapons['rocket'].splash_radius)
        self.assertEqual(q2_m['long_hitscan_weapon'], 'rail')
        self.assertEqual(q2_m['long_hitscan_damage'], games.Q2.weapons['rail'].damage)
        self.assertGreater(q2_m['overlook_range'], qw_m['overlook_range'])
        self.assertLess(q2_m['exposure_cut_ratio'], qw_m['exposure_cut_ratio'])
        self.assertGreater(q2_m['shelter_max_sightline'], 0.0)

        # Large main arena (y in [80..1104], x in [0..1024]) separated by a wall from a narrow
        # 1280x64 rail corridor (y in [0..64], x in [0..1280]) with a doorway at x in [1152..1280].
        # Total floor area is ~1.1M sq u so eff_shelter_area is uncapped (48k Q2 / 64k QW);
        # inside the narrow corridor visible area is ~40k <= 48k, so QW's shelter rule marks the
        # corridor already sheltered (0.0s), whereas Q2's railgun shelter_max_sightline (975u)
        # keeps cells on long >=975u rail lines exposed (lower sheltered share, longer disengage).
        brushes = (
            _room_shell(0, 0, 0, 1280, 1104, 128)
            + [
                _solid(0, 64, 0, 1152, 80, 128),      # wall separating rail corridor from main hall
                _solid(1024, 80, 0, 1280, 1104, 128), # trims east side of main hall except doorway apron
            ]
        )
        # Re-open doorway apron at x in [1024..1280], y in [80..208] by trimming the east block to y >= 208
        brushes[-1] = _solid(1024, 208, 0, 1280, 1104, 128)
        ents = [
            {'classname': 'worldspawn', 'message': 'rail_lane'},
            {'classname': 'info_player_start', 'origin': '64 32 24', 'angle': '0'},
            {'classname': 'info_player_deathmatch', 'origin': '512 512 24', 'angle': '180'},
        ]
        with tempfile.TemporaryDirectory() as td:
            p = _write_q2_bsp(td, 'rail_lane.bsp', brushes, ents)
            r_q2 = combatprofile.combat_profile(str(p), sample_cap=400)
            r_no_rail = combatprofile.combat_profile(
                str(p), sample_cap=400, shelter_area_k=48.0, exposure_cut_ratio=0.35, shelter_max_sightline=0.0,
            )
            self.assertEqual(r_q2['game'], 'q2')
            self.assertGreater(r_q2['metrics']['rail_sightline_share'], 0.0)
            self.assertLess(
                r_q2['metrics']['disengage_sheltered_share'],
                r_no_rail['metrics']['disengage_sheltered_share'],
                'Q2 railgun shelter_max_sightline must keep narrow >=975u rail lanes unsheltered',
            )
            self.assertGreaterEqual(
                r_q2['metrics']['disengage_p90_s'],
                r_no_rail['metrics']['disengage_p90_s'],
            )

    def test_q2_combatprofile_cli_func_wall_diff_json_png_and_header(self):
        with tempfile.TemporaryDirectory() as td:
            b1 = self._q2_balcony_arena(td, 'q2_open.bsp', with_baffle=False)
            b2 = self._q2_balcony_arena(td, 'q2_baffled.bsp', with_baffle=True, baffle_as_func_wall=True)
            out_json = Path(td) / 'combat_q2.json'
            out_png = Path(td) / 'combat_q2.png'
            cli = [str(b1), '--json', str(out_json)]
            if HAS_MATPLOTLIB:
                cli += ['--png', str(out_png)]
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = combatprofile.main(cli)
            self.assertEqual(rc, 0)
            txt = buf.getvalue()
            self.assertTrue(txt.startswith('game: q2\n'), txt[:120])
            self.assertIn('rail 100 dmg hitscan', txt)
            self.assertIn('ref: nine Q2 duel reference maps', txt)
            self.assertIn('calibrated defaults:', txt)
            self.assertNotIn('not calibrated yet', txt)
            payload = json.loads(out_json.read_text(encoding='utf-8'))
            self.assertEqual(payload['game'], 'q2')
            self.assertEqual(payload['ref'], 'q2duel')
            self.assertTrue(payload['ref_calibrated'])
            self.assertIn('sightline_3d_p90', payload['verdicts'])
            self.assertIn('rail_sightline_share', payload['verdicts'])
            self.assertGreater(payload['metrics']['overlooked_share'], 0.0)
            if HAS_MATPLOTLIB:
                self.assertTrue(out_png.read_bytes().startswith(b'\x89PNG'))

            # Explicit --ref q2dm & --ref auto on Q2
            q2dm_buf = io.StringIO()
            with redirect_stdout(q2dm_buf):
                rc = combatprofile.main([str(b1), '--ref', 'q2dm'])
            self.assertEqual(rc, 0)
            self.assertIn('ref: three Q2 DM/TDM reference maps', q2dm_buf.getvalue())

            q2auto_buf = io.StringIO()
            with redirect_stdout(q2auto_buf):
                rc = combatprofile.main([str(b1), '--ref', 'auto'])
            self.assertEqual(rc, 0)
            self.assertIn('auto-selected --ref q2duel', q2auto_buf.getvalue())

            # A QW pool on a Q2 map (single and --diff) is graded, but flagged as uncalibrated
            qw_ref_buf = io.StringIO()
            with redirect_stdout(qw_ref_buf):
                rc = combatprofile.main([str(b1), '--ref', 'duel'])
            self.assertEqual(rc, 0)
            self.assertIn('not calibrated for this Q2 map', qw_ref_buf.getvalue())
            self.assertNotIn('not calibrated for this', q2dm_buf.getvalue())

            q2_mismatched_diff_buf = io.StringIO()
            with redirect_stdout(q2_mismatched_diff_buf):
                rc = combatprofile.main(['--diff', str(b1), str(b2), '--ref', 'duel'])
            self.assertEqual(rc, 0)
            self.assertIn('not calibrated for this Q2 map', q2_mismatched_diff_buf.getvalue())

            # CLI overrides for --exposure-cut-ratio and --shelter-max-sightline
            override_json = Path(td) / 'combat_q2_override.json'
            obuf = io.StringIO()
            with redirect_stdout(obuf):
                rc = combatprofile.main([
                    str(b1), '--exposure-cut-ratio', '0.45', '--shelter-max-sightline', '0',
                    '--json', str(override_json),
                ])
            self.assertEqual(rc, 0)
            otxt = obuf.getvalue()
            self.assertIn('custom settings:', otxt)
            self.assertNotIn('calibrated defaults:', otxt)
            self.assertIn('(no sightline cap)', otxt)
            self.assertNotIn('sl < 0u', otxt)
            opayload = json.loads(override_json.read_text(encoding='utf-8'))
            self.assertTrue(opayload['ref_calibrated'])
            self.assertAlmostEqual(opayload['settings']['exposure_cut_ratio'], 0.45)
            self.assertAlmostEqual(opayload['settings']['shelter_max_sightline'], 0.0)
            self.assertNotIn('rail_sightline_share', opayload['metrics'])
            self.assertNotIn('rail_sightline_share', opayload['verdicts'])

            # --diff between open Q2 build and func_wall-baffled Q2 build
            diff_json = Path(td) / 'combat_diff.json'
            diff_png = Path(td) / 'combat_diff.png'
            dcli = ['--diff', str(b1), str(b2), '--json', str(diff_json)]
            if HAS_MATPLOTLIB:
                dcli += ['--png', str(diff_png)]
            dbuf = io.StringIO()
            with redirect_stdout(dbuf):
                rc = combatprofile.main(dcli)
            self.assertEqual(rc, 0)
            dtxt = dbuf.getvalue()
            self.assertTrue(dtxt.startswith('game: q2\n'), dtxt[:120])
            self.assertIn('combat diff: q2_open -> q2_baffled (ref: nine Q2 duel reference maps):', dtxt)
            diff_payload = json.loads(diff_json.read_text(encoding='utf-8'))
            self.assertEqual(diff_payload['game'], 'q2')
            self.assertEqual(diff_payload['ref'], 'q2duel')
            self.assertTrue(diff_payload['ref_calibrated'])
            # func_wall baffle must cut exposure_p90 on the Q2 BSP38 and grade as improved
            self.assertLess(diff_payload['deltas']['exposure_p90']['delta'], 0.0)
            self.assertEqual(diff_payload['deltas']['exposure_p90']['trend'], 'improved')
            if HAS_MATPLOTLIB:
                self.assertTrue(diff_png.read_bytes().startswith(b'\x89PNG'))

            # Cross-game diff refused cleanly, and Q2 pool on a QW map prints uncalibrated note
            q1_bsp = Path(td) / 'q1.bsp'
            _write_synthetic_arena_bsp(q1_bsp, with_balcony=False)
            q1_with_q2ref_buf = io.StringIO()
            with redirect_stdout(q1_with_q2ref_buf):
                rc = combatprofile.main([str(q1_bsp), '--ref', 'q2duel'])
            self.assertEqual(rc, 0)
            self.assertIn('not calibrated for this QW map', q1_with_q2ref_buf.getvalue())
            with self.assertRaisesRegex(ValueError, 'matching games'):
                combatprofile.compare_profiles(
                    combatprofile.combat_profile(str(q1_bsp)),
                    combatprofile.combat_profile(str(b1)),
                )


@unittest.skipUnless(HAS_NUMBA and HAS_SCIPY, 'numba and scipy required for Q2 trafficprofile tests')
class TestTrafficProfileQ2(unittest.TestCase):
    def _q2_arena(self, td, name, *, with_flags=False, with_baffle=False):
        brushes = _room_shell(0, 0, 0, 512, 512, 256)
        if with_baffle:
            brushes.append(_solid(240, 96, 0, 272, 416, 256))
        ents = [
            {'classname': 'worldspawn', 'message': name},
            {'classname': 'info_player_start', 'origin': '64 64 24', 'angle': '0'},
            {'classname': 'info_player_deathmatch', 'origin': '64 448 24', 'angle': '0'},
            {'classname': 'info_player_deathmatch', 'origin': '448 64 24', 'angle': '180'},
            {'classname': 'weapon_rocketlauncher', 'origin': '128 128 16'},
            {'classname': 'weapon_railgun', 'origin': '384 128 16'},
            {'classname': 'item_armor_body', 'origin': '384 384 16'},
            {'classname': 'item_health_mega', 'origin': '128 384 16'},
        ]
        if with_flags:
            ents += [
                {'classname': 'item_flag_team1', 'origin': '64 256 16'},
                {'classname': 'item_flag_team2', 'origin': '448 256 16'},
            ]
        return _write_q2_bsp(td, name, brushes, ents)

    def test_q2_mode_families_openra2_opentdm_openffa_ctf_and_auto(self):
        self.assertEqual(trafficprofile.normalize_mode('OpenRA2', is_q2=True), 'OpenRA2')
        self.assertEqual(trafficprofile.normalize_mode('openra2', is_q2=True), 'OpenRA2')
        self.assertEqual(trafficprofile.normalize_mode('ra2', is_q2=True), 'OpenRA2')
        self.assertEqual(trafficprofile.normalize_mode('ca', is_q2=True), 'OpenRA2')
        self.assertEqual(trafficprofile.normalize_mode('OpenTDM', is_q2=True), 'OpenTDM')
        self.assertEqual(trafficprofile.normalize_mode('opentdm', is_q2=True), 'OpenTDM')
        self.assertEqual(trafficprofile.normalize_mode('OpenFFA', is_q2=True), 'OpenFFA')
        self.assertEqual(trafficprofile.normalize_mode('CTF', is_q2=True), 'CTF')
        self.assertEqual(trafficprofile.normalize_mode('auto', is_q2=True, has_flags=False), 'OpenFFA')
        self.assertEqual(trafficprofile.normalize_mode('auto', is_q2=True, has_flags=True), 'CTF')
        for q2_only in ('OpenTDM', 'OpenFFA', 'OpenRA2', 'ra2'):
            with self.subTest(mode=q2_only), self.assertRaisesRegex(ValueError, 'Quake 2 mode'):
                trafficprofile.normalize_mode(q2_only, is_q2=False)

        with tempfile.TemporaryDirectory() as td:
            dm_bsp = self._q2_arena(td, 'q2_dm.bsp', with_flags=False)
            ctf_bsp = self._q2_arena(td, 'q2_ctf.bsp', with_flags=True)

            r_ra2 = trafficprofile.traffic_profile(dm_bsp, mode='OpenRA2')
            self.assertEqual(r_ra2['game'], 'q2')
            self.assertEqual(r_ra2['mode'], 'OpenRA2')
            self.assertEqual({p['family'] for p in r_ra2['pairs']}, {'spawns'})
            self.assertTrue(all(ep['family'] == 'spawns' for ep in r_ra2['endpoints']))
            self.assertTrue(trafficprofile.format_report(r_ra2).startswith('game: q2\n'))
            for alias in ('ra2', 'ca'):
                r_alias = trafficprofile.traffic_profile(dm_bsp, mode=alias)
                self.assertEqual(r_alias['mode'], 'OpenRA2')
                self.assertEqual(r_alias['cells']['route_share'], r_ra2['cells']['route_share'])
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = trafficprofile.main([str(dm_bsp), '--mode', alias])
                self.assertEqual(rc, 0)
                self.assertTrue(buf.getvalue().startswith('game: q2\n'))
                self.assertIn('q2_dm (OpenRA2, arena 1)', buf.getvalue())

            r_tdm = trafficprofile.traffic_profile(dm_bsp, mode='OpenTDM')
            self.assertEqual(r_tdm['game'], 'q2')
            self.assertEqual(r_tdm['mode'], 'OpenTDM')
            self.assertEqual({p['family'] for p in r_tdm['pairs']}, {'items'})
            self.assertEqual(
                {ep['id'] for ep in r_tdm['endpoints']},
                {'RL1', 'RG1', 'BA1', 'MH1'},
            )
            self.assertTrue(trafficprofile.format_report(r_tdm).startswith('game: q2\n'))

            r_auto = trafficprofile.traffic_profile(dm_bsp, mode='auto')
            self.assertEqual(r_auto['mode'], 'OpenFFA')
            self.assertEqual({p['family'] for p in r_auto['pairs']}, {'spawns', 'items'})

            r_ctf = trafficprofile.traffic_profile(ctf_bsp, mode='auto')
            self.assertEqual(r_ctf['mode'], 'CTF')
            self.assertIn('flags', {p['family'] for p in r_ctf['pairs']})

    def test_q2_traffic_cli_diff_json_png_header_and_cross_game_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            b1 = self._q2_arena(td, 'q2_t1.bsp', with_baffle=False)
            b2 = self._q2_arena(td, 'q2_t2.bsp', with_baffle=True)
            out_json = Path(td) / 'traffic_diff.json'
            out_png = Path(td) / 'traffic_diff.png'
            cli = ['--diff', str(b1), str(b2), '--mode', 'OpenTDM', '--json', str(out_json)]
            if HAS_MATPLOTLIB:
                cli += ['--png', str(out_png)]
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = trafficprofile.main(cli)
            self.assertEqual(rc, 0)
            txt = buf.getvalue()
            self.assertTrue(txt.startswith('game: q2\n'), txt[:120])
            self.assertIn('q2_t1 (OpenTDM)', txt)
            self.assertIn('q2_t2 (OpenTDM)', txt)
            self.assertIn('TRAFFIC SHIFT:', txt)
            payload = json.loads(out_json.read_text(encoding='utf-8'))
            self.assertEqual(payload['diff']['game'], 'q2')
            self.assertEqual(payload['diff']['mode'], 'OpenTDM')
            self.assertGreater(payload['diff']['removed_cells'], 0)
            self.assertGreater(payload['diff']['mean_absolute_shift'], 0.0)
            if HAS_MATPLOTLIB:
                self.assertTrue(out_png.read_bytes().startswith(b'\x89PNG'))

            # Cross-game diff must fail cleanly
            q1_bsp = Path(td) / 'q1.bsp'
            _write_synthetic_arena_bsp(q1_bsp, with_balcony=False)
            with self.assertRaisesRegex(ValueError, 'matching games'):
                trafficprofile.compare(
                    trafficprofile.traffic_profile(q1_bsp, mode='ffa'),
                    trafficprofile.traffic_profile(b1, mode='OpenFFA'),
                )

    def _ra2_dumbbell_arena(self, ox, oy, arena_num=None):
        """Two 384x512 chambers linked by a single narrow 64u choke hallway, with 8 spawns (4 per side)."""
        # Outer 896x512 room divided by a 128u wall at x=[384..512] with a 64u-wide doorway at y=[224..288].
        brushes = _room_shell(ox, oy, 0, ox + 896, oy + 512, 192) + [
            _solid(ox + 384, oy, 0, ox + 512, oy + 224, 192),
            _solid(ox + 384, oy + 288, 0, ox + 512, oy + 512, 192),
        ]
        spawn_pts = [
            (64, 64), (64, 448), (288, 64), (288, 448),
            (608, 64), (608, 448), (832, 64), (832, 448),
        ]
        ents = []
        if arena_num is not None:
            ents.append({
                'classname': 'info_player_intermission',
                'origin': f'{ox + 448} {oy + 256} 96',
                'arena': str(arena_num),
                'message': f'Pit {arena_num}',
            })
        for sx, sy in spawn_pts:
            ent = {
                'classname': 'info_player_deathmatch',
                'origin': f'{ox + sx} {oy + sy} 24',
                'angle': '0' if sx < 448 else '180',
            }
            if arena_num is not None:
                ent['arena'] = str(arena_num)
            ents.append(ent)
        return brushes, ents

    def test_q2_openra2_multi_arena_scoping_and_validation(self):
        with tempfile.TemporaryDirectory() as td:
            # 1-arena standalone (no arena keys)
            b1, e1 = self._ra2_dumbbell_arena(0, 0, arena_num=None)
            single_bsp = _write_q2_bsp(
                td, 'ra2_single.bsp', b1,
                [{'classname': 'worldspawn', 'message': 'ra2_single'},
                 {'classname': 'info_player_start', 'origin': '128 256 24'}] + e1,
            )

            # 2-arena and 4-arena maps built by repeating the exact same arena at 128u-aligned offsets
            # (so floor_patches grid aligns cleanly across arenas).
            def build_multi(fname, count):
                brushes = []
                ents = [
                    {'classname': 'worldspawn', 'message': fname},
                    {'classname': 'info_player_start', 'origin': '128 256 24'},
                ]
                for idx in range(count):
                    ox = (idx % 2) * 1280
                    oy = (idx // 2) * 768
                    ab, ae = self._ra2_dumbbell_arena(ox, oy, arena_num=idx + 1)
                    brushes.extend(ab)
                    ents.extend(ae)
                return _write_q2_bsp(td, fname, brushes, ents)

            two_bsp = build_multi('ra2_two.bsp', 2)
            four_bsp = build_multi('ra2_four.bsp', 4)

            rep_single = trafficprofile.traffic_profile(single_bsp, mode='OpenRA2')
            self.assertEqual(rep_single['arena'], 1)
            self.assertEqual(rep_single['settings']['arena'], 1)
            self.assertEqual(rep_single['coverage']['possible_pairs'], 56)
            self.assertEqual(rep_single['coverage']['sampled_pairs'], 56)
            self.assertAlmostEqual(rep_single['coverage']['routed_weight'], 1.0, places=6)
            self.assertEqual(rep_single['coverage']['unreachable_weight'], 0.0)
            self.assertGreaterEqual(len(rep_single['overloaded_chokes']), 1)

            # Single-arena map without arena keys emulates arena 1 and rejects arena 2
            rep_single_a1 = trafficprofile.traffic_profile(single_bsp, mode='OpenRA2', arena=1)
            self.assertEqual(rep_single_a1['arena'], 1)
            self.assertEqual(rep_single_a1['coverage']['reachable_cells'], rep_single['coverage']['reachable_cells'])
            self.assertEqual(rep_single_a1['overloaded_chokes'], rep_single['overloaded_chokes'])
            with self.assertRaisesRegex(ValueError, 'emulated as single arena 1'):
                trafficprofile.traffic_profile(single_bsp, mode='OpenRA2', arena=2)

            # Omitting --arena on multi-arena maps must fail clearly instead of mixing/diluting arenas
            for multi_bsp, expected_count in ((two_bsp, 2), (four_bsp, 4)):
                with self.assertRaisesRegex(ValueError, r'--arena N'):
                    trafficprofile.traffic_profile(multi_bsp, mode='OpenRA2')
                err = io.StringIO()
                with redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
                    trafficprofile.main([str(multi_bsp), '--mode', 'ra2'])
                self.assertEqual(ctx.exception.code, 2)
                self.assertIn('--arena N', err.getvalue())

                # Every arena analyzed via --arena N recovers 100% routed demand, exact reachable cell count,
                # exact choke detection, and arena 1 matches the standalone 1-arena map identically.
                for anum in range(1, expected_count + 1):
                    rep_a = trafficprofile.traffic_profile(multi_bsp, mode='ra2', arena=anum)
                    self.assertEqual(rep_a['mode'], 'OpenRA2')
                    self.assertEqual(rep_a['arena'], anum)
                    self.assertEqual(rep_a['arena_name'], f'Pit {anum}')
                    self.assertEqual(rep_a['settings']['arena'], anum)
                    self.assertEqual(rep_a['coverage']['possible_pairs'], 56)
                    self.assertEqual(rep_a['coverage']['sampled_pairs'], 56)
                    self.assertAlmostEqual(rep_a['coverage']['routed_weight'], 1.0, places=6)
                    self.assertEqual(rep_a['coverage']['unreachable_weight'], 0.0)
                    self.assertEqual(
                        rep_a['coverage']['reachable_cells'],
                        rep_single['coverage']['reachable_cells'],
                    )
                    self.assertEqual(
                        len(rep_a['overloaded_chokes']),
                        len(rep_single['overloaded_chokes']),
                    )
                    self.assertAlmostEqual(
                        rep_a['overloaded_chokes'][0]['peak_betweenness'],
                        rep_single['overloaded_chokes'][0]['peak_betweenness'],
                        places=5,
                    )
                    self.assertEqual(
                        [w['area'] for w in rep_a['dead_wings']],
                        [w['area'] for w in rep_single['dead_wings']],
                    )
                    txt = trafficprofile.format_report(rep_a)
                    self.assertIn(f'OpenRA2, arena {anum} (Pit {anum})', txt)

            # Invalid arena number & non-OpenRA2 --arena validation
            with self.assertRaisesRegex(ValueError, 'arena 9 has no spawns'):
                trafficprofile.traffic_profile(four_bsp, mode='OpenRA2', arena=9)
            with self.assertRaisesRegex(ValueError, 'positive integer'):
                trafficprofile.traffic_profile(four_bsp, mode='OpenRA2', arena=0)
            with self.assertRaisesRegex(ValueError, 'only supported with --mode OpenRA2'):
                trafficprofile.traffic_profile(four_bsp, mode='OpenFFA', arena=1)

            q1_bsp = Path(td) / 'q1_arena_reject.bsp'
            _write_synthetic_arena_bsp(q1_bsp, with_balcony=False)
            with self.assertRaisesRegex(ValueError, 'only supported with --mode OpenRA2'):
                trafficprofile.traffic_profile(q1_bsp, mode='ca', arena=1)

            # Single-arena map with explicit arena=1 + disconnected info_player_start lobby auto-scopes to arena 1
            lobby_brushes = _room_shell(0, 1024, 0, 256, 1280, 192)
            b_exp, e_exp = self._ra2_dumbbell_arena(0, 0, arena_num=1)
            explicit_one_bsp = _write_q2_bsp(
                td, 'ra2_explicit_one.bsp', b_exp + lobby_brushes,
                [{'classname': 'worldspawn', 'message': 'ra2_explicit_one'},
                 {'classname': 'info_player_start', 'origin': '128 1152 24'}] + e_exp,
            )
            rep_exp1 = trafficprofile.traffic_profile(explicit_one_bsp, mode='OpenRA2')
            self.assertEqual(rep_exp1['arena'], 1)
            self.assertEqual(rep_exp1['coverage']['reachable_cells'], rep_single['coverage']['reachable_cells'])
            self.assertLess(rep_exp1['coverage']['reachable_cells'], rep_exp1['coverage']['floor_cells'])

            # --diff between a build without arena keys and one that adds arena=1 works without --arena 1
            diff_keyless_to_a1 = trafficprofile.compare(rep_single, rep_exp1)
            self.assertEqual(diff_keyless_to_a1['matched_cells'], rep_single['coverage']['reachable_cells'])
            self.assertEqual(diff_keyless_to_a1['added_cells'], 0)
            self.assertEqual(diff_keyless_to_a1['removed_cells'], 0)
            self.assertEqual(diff_keyless_to_a1['mean_absolute_shift'], 0.0)
            diff_buf = io.StringIO()
            with redirect_stdout(diff_buf):
                rc = trafficprofile.main(['--diff', str(single_bsp), str(explicit_one_bsp), '--mode', 'OpenRA2'])
            self.assertEqual(rc, 0)
            self.assertIn('TRAFFIC SHIFT:', diff_buf.getvalue())

            # CLI --arena + --png-dir + compare() same-arena vs cross-arena
            out_dir = Path(td) / 'figs'
            buf = io.StringIO()
            cli = [str(two_bsp), '--mode', 'OpenRA2', '--arena', '2']
            if HAS_MATPLOTLIB:
                cli += ['--png-dir', str(out_dir)]
            with redirect_stdout(buf):
                rc = trafficprofile.main(cli)
            self.assertEqual(rc, 0)
            self.assertIn('ra2_two (OpenRA2, arena 2 (Pit 2))', buf.getvalue())
            if HAS_MATPLOTLIB:
                self.assertTrue((out_dir / 'ra2_two.arena2.traffic.png').read_bytes().startswith(b'\x89PNG'))

            r_a1 = trafficprofile.traffic_profile(two_bsp, mode='OpenRA2', arena=1)
            r_a2 = trafficprofile.traffic_profile(two_bsp, mode='OpenRA2', arena=2)
            diff_same = trafficprofile.compare(r_a1, r_a1)
            self.assertEqual(diff_same['matched_cells'], rep_single['coverage']['reachable_cells'])
            self.assertEqual(diff_same['mean_absolute_shift'], 0.0)
            with self.assertRaisesRegex(ValueError, 'identical modes and settings'):
                trafficprofile.compare(r_a1, r_a2)


if __name__ == '__main__':
    unittest.main()
