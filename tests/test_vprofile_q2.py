"""Regression tests for qmap/vprofile.py Quake 2 (IBSP:38 / QBSP:38) mode (CDEFG-82).

Self-contained: builds synthetic in-memory IBSP:38 and QBSP:38 worlds without
requiring ericw-tools binaries, external BSPs, or network access.

Run from the repository root:
    python3 -m unittest tests/test_vprofile_q2.py -v
"""

import contextlib
import dataclasses
import importlib.util
import io
import json
from pathlib import Path
import subprocess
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
from test_trace import build_synthetic_q2_world  # noqa: E402

HAS_NUMBA = importlib.util.find_spec('numba') is not None
if HAS_NUMBA:
    import trace  # noqa: E402
    import vprofile  # noqa: E402


def _fmt_entities(ents: list[dict[str, object]]) -> str:
    blocks = []
    for e in ents:
        lines = ['{']
        for k, v in e.items():
            lines.append(f'"{k}" "{v}"')
        lines.append('}')
        blocks.append('\n'.join(lines))
    return '\n'.join(blocks) + '\n\x00'


def _solid(x0, y0, z0, x1, y1, z1, contents=None):
    return {
        'mins': (float(x0), float(y0), float(z0)),
        'maxs': (float(x1), float(y1), float(z1)),
        'contents': trace.CONTENTS_SOLID if contents is None else contents,
    }


def _room_shell(x0, y0, z0, x1, y1, z1, wall=16.0):
    """Return 6 enclosing solid brushes framing an interior room [x0..x1] x [y0..y1] x [z0..z1]."""
    return [
        _solid(x0 - wall, y0 - wall, z0 - wall, x1 + wall, y1 + wall, z0),   # floor
        _solid(x0 - wall, y0 - wall, z1, x1 + wall, y1 + wall, z1 + wall),   # ceiling
        _solid(x0 - wall, y0 - wall, z0, x0, y1 + wall, z1),                 # -X wall
        _solid(x1, y0 - wall, z0, x1 + wall, y1 + wall, z1),                 # +X wall
        _solid(x0, y0 - wall, z0, x1, y0, z1),                               # -Y wall
        _solid(x0, y1, z0, x1, y1 + wall, z1),                               # +Y wall
    ]


def _write_q2_bsp(td: str, name: str, brushes, ents, *, submodels=None, void_outside=None, qbism=False) -> Path:
    bf = build_synthetic_q2_world(
        brushes,
        submodels=submodels,
        entities_text=_fmt_entities(ents),
        void_outside=void_outside,
        qbism=qbism,
    )
    out = Path(td) / name
    out.write_bytes(bytes(bf._data))
    return out


@unittest.skipUnless(HAS_NUMBA, 'numba required for vprofile Q2 tests')
class TestVprofileQ2(unittest.TestCase):
    def test_clean_q2_room_ibsp38_and_qbsp38(self):
        brushes = _room_shell(0, 0, 0, 256, 256, 128)
        ents = [
            {'classname': 'worldspawn', 'message': 'Clean Q2 Room'},
            {'classname': 'info_player_start', 'origin': '64 64 24', 'angle': '0'},
            {'classname': 'info_player_deathmatch', 'origin': '192 192 24', 'angle': '180'},
            {'classname': 'weapon_railgun', 'origin': '128 128 16'},
            {'classname': 'item_armor_body', 'origin': '64 192 16'},
            {'classname': 'ammo_rockets', 'origin': '192 64 16'},
        ]
        with tempfile.TemporaryDirectory() as td:
            for qbism, fname in ((False, 'clean_ibsp.bsp'), (True, 'clean_qbsp.bsp')):
                with self.subTest(qbism=qbism):
                    p = _write_q2_bsp(td, fname, brushes, ents, qbism=qbism)
                    res = vprofile.profile(str(p), map_json=False)
                    chk = res['_check']
                    self.assertEqual(res['game'], 'q2')
                    self.assertEqual(res['spawns'], 2)
                    self.assertEqual(res['key_items'], 2)  # RG + BA
                    self.assertEqual(chk['spawns_off_floor'], [])
                    self.assertEqual(chk['spawn_pairs_cut'], [])
                    self.assertEqual(chk['trapped'], [])
                    self.assertEqual(chk['narrow_passages'], [])
                    self.assertEqual(chk['pockets'], [])
                    self.assertEqual(chk['items_clipped'], [])
                    self.assertEqual(chk['items_unreached'], [])
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        vprofile.check_report(res)
                    out = buf.getvalue()
                    self.assertIn('32x32x56 player', out)
                    self.assertIn('every spawn reaches every other; no traps; no narrow passages', out)
                    self.assertNotIn('no deceptive vertical openings', out)

    def test_q2_player_box_step_height_and_minimum_standing_height(self):
        # Room x in [0, 320], y in [0, 192], z in [0, 128]:
        # - West [0, 128]: floor z=0, ceiling z=128
        # - Mid-East [128, 224]: 18u step (games.Q2.step_height) -> floor z=18, ceiling z=128
        # - Far-East [224, 320]: floor z=18, low ceiling z=18+48=66 (< games.Q2.standing_height == 56)
        step_h = games.Q2.step_height
        stand_h = games.Q2.standing_height
        self.assertEqual(step_h, 18)
        self.assertEqual(stand_h, 56.0)
        brushes = _room_shell(0, 0, 0, 320, 192, 128) + [
            _solid(128, 0, 0, 320, 192, step_h),
            _solid(224, 0, step_h + 48, 320, 192, 128),
        ]
        ents = [
            {'classname': 'worldspawn'},
            {'classname': 'info_player_start', 'origin': '64 96 24'},
            {'classname': 'info_player_deathmatch', 'origin': '176 96 42'},
        ]
        with tempfile.TemporaryDirectory() as td:
            p = _write_q2_bsp(td, 'step_ceil.bsp', brushes, ents)
            G = vprofile.build_floor_graph(str(p))
            nodes = G['nodes']
            cxy = G['cxy']
            # Floor nodes exist on z=0 (west) and z=18 (mid-east), connected by 'walk' edges
            west_nodes = [n for n, (i, j, f) in enumerate(nodes) if cxy(i, j)[0] < 112 and abs(f) < 1.0]
            step_nodes = [n for n, (i, j, f) in enumerate(nodes) if cxy(i, j)[0] <= 208 and abs(f - step_h) < 1.0]
            low_ceil_nodes = [n for n, (i, j, f) in enumerate(nodes) if cxy(i, j)[0] >= 240 and f < 128.0]
            self.assertTrue(west_nodes)
            self.assertTrue(step_nodes)
            self.assertEqual(low_ceil_nodes, [], '48u ceiling (< 56u standing_height) must produce no interior standing floor nodes')
            self.assertFalse(
                any(G['R'][n] for n, (i, j, _) in enumerate(nodes) if cxy(i, j)[0] >= 240),
                '48u ceiling (< 56u standing_height) must not be reachable standing',
            )
            self.assertTrue(all(G['R'][n] for n in step_nodes), '18u step must be reachable by walking')
            # Confirm direct walk edge crosses the 18u step
            step_set = set(step_nodes)
            has_step_walk = any(
                m in step_set and kind == 'walk'
                for u, (i, j, f) in enumerate(nodes)
                if abs(f) < 1.0
                for m, _, kind in G['adj'][u]
            )
            self.assertTrue(has_step_walk, 'Expected walk edge climbing 18u step')

            # Confirm build_floor_graph respects games.Q2.step_height and standing_box (not literals):
            # - lowering step_height to 12 makes the 18u step non-walkable (becomes a jump edge).
            # - lowering standing_box height to 44u makes the 48u ceiling alcove standable.
            orig_game = vprofile.games.Q2
            try:
                custom_q2 = dataclasses.replace(
                    orig_game,
                    step_height=12,
                    standing_box=games.BBox((-16.0, -16.0, -24.0), (16.0, 16.0, 20.0)),
                )
                vprofile.games.Q2 = custom_q2
                G12 = vprofile.build_floor_graph(str(p))
                step_set12 = {
                    n for n, (i, j, f) in enumerate(G12['nodes'])
                    if G12['cxy'](i, j)[0] <= 208 and abs(f - step_h) < 1.0
                }
                has_walk12 = any(
                    m in step_set12 and kind == 'walk'
                    for u, (_, _, f) in enumerate(G12['nodes'])
                    if abs(f) < 1.0
                    for m, _, kind in G12['adj'][u]
                )
                self.assertFalse(has_walk12, '18u step must not be walkable when games.Q2.step_height=12')
                low_ceil_short = [
                    n for n, (i, j, f) in enumerate(G12['nodes'])
                    if G12['cxy'](i, j)[0] >= 240 and f < 128.0
                ]
                self.assertTrue(low_ceil_short, '48u ceiling must become standable when games.Q2.standing_box height is 44u')
            finally:
                vprofile.games.Q2 = orig_game

    def test_q2_trap_narrow_passage_and_blind_pocket(self):
        # 1. One-way trap: 64u deep pit (> jump_height 56) with no exit
        pit_brushes = _room_shell(0, 0, -64, 256, 256, 128) + [
            _solid(0, 0, -64, 128, 256, 0),  # raised west deck at z=0; east half is z=-64 pit
        ]
        pit_ents = [
            {'classname': 'worldspawn'},
            {'classname': 'info_player_start', 'origin': '64 128 24'},
        ]
        with tempfile.TemporaryDirectory() as td:
            p_trap = _write_q2_bsp(td, 'trap.bsp', pit_brushes, pit_ents)
            res_trap = vprofile.profile(str(p_trap), map_json=False)
            self.assertTrue(res_trap['_check']['trapped'], '64u deep pit must be flagged as a trap')
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                vprofile.check_report(res_trap)
            self.assertIn('TRAP:', buf.getvalue())

            # 2. Narrow passage: two rooms joined by a 48u wide corridor (y in [104, 152], half-grid!)
            nar_brushes = _room_shell(0, 0, 0, 320, 256, 128) + [
                _solid(128, 0, 0, 192, 104, 128),    # south pinch wall -> corridor y in [104, 152] = 48u wide
                _solid(128, 152, 0, 192, 256, 128),  # north pinch wall
            ]
            nar_ents = [
                {'classname': 'worldspawn'},
                {'classname': 'info_player_start', 'origin': '64 128 24'},
                {'classname': 'info_player_deathmatch', 'origin': '256 128 24'},
            ]
            p_nar = _write_q2_bsp(td, 'narrow.bsp', nar_brushes, nar_ents)
            res_nar = vprofile.profile(str(p_nar), min_passage=64.0, map_json=False)
            chk_nar = res_nar['_check']
            self.assertEqual(chk_nar['spawn_pairs_cut'], [], '48u half-grid corridor must remain walkable')
            self.assertTrue(chk_nar['narrow_passages'], '48u corridor must be flagged under min_passage=64')
            self.assertAlmostEqual(chk_nar['narrow_passages'][0]['physical_width'], 48.0, delta=1.5)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                vprofile.check_report(res_nar)
            self.assertIn('NARROW PASSAGE', buf.getvalue())

            # Lowering min_passage to 48 clears the narrow-passage warning
            res_nar48 = vprofile.profile(str(p_nar), min_passage=48.0, map_json=False)
            self.assertEqual(res_nar48['_check']['narrow_passages'], [])

            # 3. Blind pocket: main hall x in [0, 192], y in [0, 256] plus 64u-wide, 160u-deep dead-end
            # alcove x in [192, 352], y in [96, 160] with no item or spawn.
            pkt_brushes = _room_shell(0, 0, 0, 352, 256, 128) + [
                _solid(192, 0, 0, 352, 96, 128),
                _solid(192, 160, 0, 352, 256, 128),
            ]
            pkt_ents_empty = [
                {'classname': 'worldspawn'},
                {'classname': 'info_player_start', 'origin': '96 128 24'},
            ]
            p_pkt = _write_q2_bsp(td, 'pocket.bsp', pkt_brushes, pkt_ents_empty)
            res_pkt = vprofile.profile(str(p_pkt), map_json=False)
            self.assertTrue(res_pkt['_check']['pockets'], '160u-deep 64u-wide dead end must be flagged as blind pocket')
            self.assertIsInstance(res_pkt['_check']['pockets'][0]['width'], int)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                vprofile.check_report(res_pkt)
            self.assertIn('BLIND POCKET:', buf.getvalue())
            self.assertIn('opening 64,', buf.getvalue())

            # Adding a Q2 ammo_* pickup inside the dead end clears the blind pocket
            pkt_ents_ammo = pkt_ents_empty + [
                {'classname': 'ammo_rockets', 'origin': '304 128 16'},
            ]
            p_pkt_ok = _write_q2_bsp(td, 'pocket_ammo.bsp', pkt_brushes, pkt_ents_ammo)
            res_pkt_ok = vprofile.profile(str(p_pkt_ok), map_json=False)
            self.assertEqual(res_pkt_ok['_check']['pockets'], [], 'Q2 ammo_rockets POI must clear blind pocket')

    def test_q2_single_jump_climbs_56_but_not_64(self):
        # Q2 steps 18u while airborne (PM_AirMove -> PM_StepSlideMove), so one jump clears ~58u.
        with tempfile.TemporaryDirectory() as td:
            for depth, trapped in ((48, False), (56, False), (64, True)):
                with self.subTest(depth=depth):
                    brushes = _room_shell(0, 0, -depth, 256, 256, 128) + [_solid(0, 0, -depth, 128, 256, 0)]
                    ents = [{'classname': 'worldspawn'}, {'classname': 'info_player_start', 'origin': '64 128 24'}]
                    p = _write_q2_bsp(td, f'pit{depth}.bsp', brushes, ents)
                    res = vprofile.profile(str(p), map_json=False)
                    self.assertEqual(bool(res['_check']['trapped']), trapped)

    def test_q2_staggered_corners_are_not_opposing_walls(self):
        # Corners staggered (48, 48): a 45-degree ray ties on both faces of each corner.
        with tempfile.TemporaryDirectory() as td:
            for name, blocks, spawn in (
                ('main', [(280, 280, 512, 512), (0, 0, 232, 232)], '64 400 24'),
                ('anti', [(280, 0, 512, 232), (0, 280, 232, 512)], '64 64 24'),
            ):
                with self.subTest(diagonal=name):
                    brushes = _room_shell(0, 0, 0, 512, 512, 128) + [
                        _solid(x0, y0, 0, x1, y1, 128) for x0, y0, x1, y1 in blocks
                    ]
                    ents = [{'classname': 'worldspawn'}, {'classname': 'info_player_start', 'origin': spawn}]
                    p = _write_q2_bsp(td, f'corner_{name}.bsp', brushes, ents)
                    self.assertEqual(vprofile.profile(str(p), map_json=False)['_check']['narrow_passages'], [])

    def test_q2_wall_flush_pad_lands(self):
        world = _room_shell(0, 0, 0, 512, 512, 512) + [_solid(0, 256, 0, 512, 512, 128)]
        with tempfile.TemporaryDirectory() as td:
            for x0 in (0, 480):
                with self.subTest(pad_x=x0):
                    ents = [
                        {'classname': 'worldspawn'},
                        {'classname': 'info_player_start', 'origin': '256 64 24'},
                        {'classname': 'trigger_push', 'model': '*1', 'angles': '-70 90 0', 'speed': '62'},
                    ]
                    p = _write_q2_bsp(td, f'pad{x0}.bsp', world, ents,
                                      submodels=[[_solid(x0, 64, 0, x0 + 32, 96, 16)]])
                    self.assertEqual(vprofile.build_floor_graph(str(p))['pad_specs'][0]['status'], 'landed')

    def test_q2_push_onto_steep_slope_slides_to_its_foot(self):
        # A pad that overshoots a ledge into a steep (normal.z < 0.7) buttress on its back wall comes
        # down high on the slope: the player slides to the foot, so the ledge stays connected.
        def _slope(x_foot, x_top, z0, z1, ny0=-192, ny1=192):
            dx, dz = float(x_top - x_foot), float(z1 - z0)
            ln = (dx * dx + dz * dz) ** 0.5
            nx, nz = (-dz / ln, dx / ln) if dx > 0 else (dz / ln, -dx / ln)
            lo, hi = float(min(x_foot, x_top)), float(max(x_foot, x_top))
            return {
                'mins': (lo, float(ny0), float(z0)), 'maxs': (hi, float(ny1), float(z1)),
                'contents': trace.CONTENTS_SOLID,
                'sides': [
                    ((-1.0, 0.0, 0.0), -lo, 0), ((1.0, 0.0, 0.0), hi, 0),
                    ((0.0, -1.0, 0.0), -float(ny0), 0), ((0.0, 1.0, 0.0), float(ny1), 0),
                    ((0.0, 0.0, -1.0), -float(z0), 0), ((0.0, 0.0, 1.0), float(z1), -1),
                    ((nx, 0.0, nz), nx * float(x_foot) + nz * float(z0), 0),
                ],
            }

        def _pad(td, name, extra, speed, spawns):
            ents = [{'classname': 'worldspawn'}] + [
                {'classname': 'info_player_deathmatch', 'origin': o} for o in spawns
            ] + [{'classname': 'trigger_push', 'model': '*1', 'angles': '-45 360 0', 'speed': str(speed)}]
            world = _room_shell(-512, -192, 0, 704, 192, 768) + [_solid(384, -192, 0, 704, 192, 192)] + extra
            return str(_write_q2_bsp(td, name, world, ents, submodels=[[_solid(-64, -32, 0, 0, 32, 16)]]))

        with tempfile.TemporaryDirectory() as td:
            for depth, speed in ((48, 95), (48, 100), (64, 85), (64, 100), (96, 90)):
                with self.subTest(depth=depth, speed=speed):
                    p = _pad(td, f'slide{depth}_{speed}.bsp', [_slope(704 - depth, 704, 192, 448)], speed,
                             ('-400 0 24', '420 -160 216'))
                    spec = vprofile.build_floor_graph(p)['pad_specs'][0]
                    self.assertEqual(spec['status'], 'landed')
                    self.assertAlmostEqual(spec['land_pos'][2], 192.0, delta=1.0)
                    self.assertLessEqual(abs(spec['land_pos'][0] - (704 - depth - 16)), 24.0)
                    self.assertFalse(vprofile.profile(p, map_json=False, check_only=True)['_check']['spawn_pairs_cut'])
            # Facing slopes 16u apart at the foot leave no room for the player: still no landing.
            p = _pad(td, 'wedged.bsp', [_slope(640, 704, 192, 448), _slope(624, 600, 192, 272)], 100, ('-400 0 24',))
            self.assertNotEqual(vprofile.build_floor_graph(p)['pad_specs'][0]['status'], 'landed')
            # A steep slope whose foot ends in lava must not slide across the lava onto a dry rim.
            p = _pad(td, 'lava_foot.bsp', [
                _slope(640, 704, 192, 448),
                _solid(448, -192, 192, 640, 192, 224, contents=trace.CONTENTS_LAVA),
            ], 100, ('-400 0 24', '416 0 216'))
            self.assertNotEqual(vprofile.build_floor_graph(p)['pad_specs'][0]['status'], 'landed')
            # Flat lava right beside a 47-degree steep slope must not borrow the neighbor's slope normal
            # and slide across lava onto the dry rim at x <= 512.
            p = _pad(td, 'flat_lava_near_slope.bsp', [
                _slope(560, 704, 192, 348),
                _solid(512, -192, 192, 560, 192, 224, contents=trace.CONTENTS_LAVA),
            ], 82, ('-400 0 24', '416 0 216'))
            self.assertNotEqual(vprofile.build_floor_graph(p)['pad_specs'][0]['status'], 'landed')
            # Sunk 48u-wide, 16u-deep lava pool (x=592..640, z=176..192) in front of a 64u buttress
            # (z=176..320) whose slope extends into the lava: the player enters lava while still on the
            # steep face, so the hazard guard must stop the slide before reaching the dry rim at x<=592.
            sunk_ents = [
                {'classname': 'worldspawn'},
                {'classname': 'info_player_deathmatch', 'origin': '-400 0 24'},
                {'classname': 'info_player_deathmatch', 'origin': '420 0 216'},
                {'classname': 'trigger_push', 'model': '*1', 'angles': '-45 360 0', 'speed': '100'},
            ]
            sunk_world = _room_shell(-512, -192, 0, 704, 192, 768) + [
                _solid(384, -192, 0, 592, 192, 192),
                _solid(592, -192, 0, 704, 192, 176),
                _solid(592, -192, 176, 704, 192, 192, contents=trace.CONTENTS_LAVA),
                _slope(640, 704, 176, 320),
            ]
            p = str(_write_q2_bsp(td, 'sunk_lava_buttress.bsp', sunk_world, sunk_ents,
                                  submodels=[[_solid(-64, -32, 0, 0, 32, 16)]]))
            self.assertNotEqual(vprofile.build_floor_graph(p)['pad_specs'][0]['status'], 'landed')

    def test_q2_push_steep_slope_narrow_lava_pool_does_not_snap_to_rim(self):
        # Narrow (<= 48u) lava pools at the foot of a steep buttress must not snap to the adjacent
        # dry rim via node_near() while the player is still sliding on the slope or already in lava.
        def _slope(x_foot, x_top, z0, z1, ny0=-192, ny1=192):
            dx, dz = float(x_top - x_foot), float(z1 - z0)
            ln = (dx * dx + dz * dz) ** 0.5
            nx, nz = (-dz / ln, dx / ln) if dx > 0 else (dz / ln, -dx / ln)
            lo, hi = float(min(x_foot, x_top)), float(max(x_foot, x_top))
            return {
                'mins': (lo, float(ny0), float(z0)), 'maxs': (hi, float(ny1), float(z1)),
                'contents': trace.CONTENTS_SOLID,
                'sides': [
                    ((-1.0, 0.0, 0.0), -lo, 0), ((1.0, 0.0, 0.0), hi, 0),
                    ((0.0, -1.0, 0.0), -float(ny0), 0), ((0.0, 1.0, 0.0), float(ny1), 0),
                    ((0.0, 0.0, -1.0), -float(z0), 0), ((0.0, 0.0, 1.0), float(z1), -1),
                    ((nx, 0.0, nz), nx * float(x_foot) + nz * float(z0), 0),
                ],
            }

        def _run(td, name, extra_world, speed):
            ents = [
                {'classname': 'worldspawn'},
                {'classname': 'info_player_deathmatch', 'origin': '-400 0 24'},
                {'classname': 'info_player_deathmatch', 'origin': '420 0 216'},
                {'classname': 'trigger_push', 'model': '*1', 'angles': '-45 360 0', 'speed': str(speed)},
            ]
            world = _room_shell(-512, -192, 0, 704, 192, 768) + extra_world
            p = str(_write_q2_bsp(td, name, world, ents, submodels=[[_solid(-64, -32, 0, 0, 32, 16)]]))
            return vprofile.build_floor_graph(p)['pad_specs'][0]['status']

        with tempfile.TemporaryDirectory() as td:
            cases = [
                # 48u sunk pool in front of 48u buttress (speed=95): lands inside lava at z=176
                ('sunk48_b48_s95.bsp', [
                    _solid(384, -192, 0, 608, 192, 192),
                    _solid(608, -192, 0, 656, 192, 176),
                    _solid(656, -192, 0, 704, 192, 192),
                    _solid(608, -192, 176, 656, 192, 192, contents=trace.CONTENTS_LAVA),
                    _slope(656, 704, 192, 448),
                ], 95),
                # 48u sunk pool with 64u buttress extending into pool floor (x_foot=636, z=176..448)
                ('sunk48_b64_ext.bsp', [
                    _solid(384, -192, 0, 592, 192, 192),
                    _solid(592, -192, 0, 704, 192, 176),
                    _solid(592, -192, 176, 704, 192, 192, contents=trace.CONTENTS_LAVA),
                    _slope(636, 704, 176, 448),
                ], 100),
                # 32u sunk pool with 48u buttress extending to floor (speed=90 hits slope mid-air)
                ('sunk32_b48_s90.bsp', [
                    _solid(384, -192, 0, 624, 192, 192),
                    _solid(624, -192, 0, 704, 192, 176),
                    _solid(624, -192, 176, 704, 192, 192, contents=trace.CONTENTS_LAVA),
                    _slope(656, 704, 176, 448),
                ], 90),
                # 32u raised lava strip at buttress foot (x=608..640, z=192..208)
                ('raised32_b64_s100.bsp', [
                    _solid(384, -192, 0, 704, 192, 192),
                    _solid(608, -192, 192, 640, 192, 208, contents=trace.CONTENTS_LAVA),
                    _slope(640, 704, 192, 448),
                ], 100),
            ]
            for name, extra_world, speed in cases:
                with self.subTest(case=name):
                    self.assertNotEqual(_run(td, name, extra_world, speed), 'landed')

    def test_q2_push_vertical_wall_narrow_lava_pool_does_not_snap_to_rim(self):
        # CDEFG-241: Q2 (IBSP:38) push hitting a vertical wall above a narrow (<= 48u) sunk or
        # raised lava/slime pool must report no_landing_floor instead of snapping onto the dry rim.
        def _run(td, name, extra_world, speed=95):
            ents = [
                {'classname': 'worldspawn'},
                {'classname': 'info_player_deathmatch', 'origin': '-400 0 24'},
                {'classname': 'info_player_deathmatch', 'origin': '420 0 216'},
                {'classname': 'trigger_push', 'model': '*1', 'angles': '-45 360 0', 'speed': str(speed)},
            ]
            world = _room_shell(-512, -192, 0, 704, 192, 768) + extra_world
            p = str(_write_q2_bsp(td, name, world, ents, submodels=[[_solid(-64, -32, 0, 0, 32, 16)]]))
            return vprofile.build_floor_graph(p)['pad_specs'][0]['status']

        with tempfile.TemporaryDirectory() as td:
            cases = [
                ('q2_vwall_sunk48_lava.bsp', [
                    _solid(384, -192, 0, 608, 192, 192),
                    _solid(608, -192, 0, 656, 192, 176),
                    _solid(656, -192, 0, 704, 192, 448),
                    _solid(608, -192, 176, 656, 192, 192, contents=trace.CONTENTS_LAVA),
                ]),
                ('q2_vwall_raised32_lava.bsp', [
                    _solid(384, -192, 0, 656, 192, 192),
                    _solid(656, -192, 0, 704, 192, 448),
                    _solid(624, -192, 192, 656, 192, 208, contents=trace.CONTENTS_LAVA),
                ]),
                ('q2_vwall_sunk48_slime.bsp', [
                    _solid(384, -192, 0, 608, 192, 192),
                    _solid(608, -192, 0, 656, 192, 176),
                    _solid(656, -192, 0, 704, 192, 448),
                    _solid(608, -192, 176, 656, 192, 192, contents=trace.CONTENTS_SLIME),
                ]),
            ]
            for name, extra_world in cases:
                with self.subTest(case=name):
                    self.assertEqual(_run(td, name, extra_world), 'no_landing_floor')
            # Control: dry floor at the foot of the vertical wall still drops down and lands
            self.assertEqual(_run(td, 'q2_vwall_dry.bsp', [
                _solid(384, -192, 0, 656, 192, 192),
                _solid(656, -192, 0, 704, 192, 448),
            ]), 'landed')

    def test_q2_push_180_threshold_airborne_stepup_and_multi_offset_safety(self):
        # CDEFG-229 & CDEFG-252 on Q2 (IBSP:38):
        # 1. Shallow (-30, 0) @ 300 u/s floor vent (vz=150 <= 180) stays grounded and stops ~104..115u
        # 2. Grounded straight-up lift at 180 u/s stays pinned; 190 u/s lifts
        # 3. Level pitch=0 gap-crossing tunnel steps up <= 18u onto the far lip in Q2
        # 4. Multi-offset check flags side eave clips and standalone shaft warnings fire on flush/tight shafts
        with tempfile.TemporaryDirectory() as td:
            # 1. Shallow (-30, 0) @ 300 vent
            p_vent = _write_q2_bsp(
                td, 'q2_vent30.bsp', _room_shell(-128, -128, 0, 512, 128, 256),
                [
                    {'classname': 'worldspawn'},
                    {'classname': 'info_player_deathmatch', 'origin': '-64 0 24'},
                    {'classname': 'info_player_deathmatch', 'origin': '384 0 24'},
                    {'classname': 'trigger_push', 'model': '*1', 'angles': '-30 360 0', 'speed': '30'},
                ],
                submodels=[[_solid(0, -32, 0, 64, 32, 64)]],
            )
            sp_v = vprofile.build_floor_graph(str(p_vent))['pad_specs'][0]
            self.assertEqual(sp_v['status'], 'landed')
            self.assertGreaterEqual(sp_v['land_pos'][0], 90.0)
            self.assertLessEqual(sp_v['land_pos'][0], 130.0)

            # 2. 180 vs 190 vertical lift on floor
            for spd, exp in (('18', 'no_landing_floor'), ('19', 'vertical_lift')):
                p_v = _write_q2_bsp(
                    td, f'q2_v180_{spd}.bsp',
                    _room_shell(-256, -192, 0, 256, 192, 320) + [_solid(64, -192, 0, 256, 192, 64)],
                    [
                        {'classname': 'worldspawn'},
                        {'classname': 'info_player_deathmatch', 'origin': '-128 0 24'},
                        {'classname': 'info_player_deathmatch', 'origin': '160 0 88'},
                        {'classname': 'trigger_push', 'model': '*1', 'angles': '-90 0 0', 'speed': spd},
                    ],
                    submodels=[[_solid(0, -32, 0, 64, 32, 64)]],
                )
                self.assertEqual(vprofile.build_floor_graph(str(p_v))['pad_specs'][0]['status'], exp, spd)

            # 3. Level pitch=0 gap-crossing tunnels (64u, 96u, 192u) step up <= 18u onto the far lip in Q2
            for gap_w, spd_k in ((64, '80'), (96, '60'), (192, '45')):
                p_gap = _write_q2_bsp(
                    td, f'q2_gap0_{gap_w}.bsp',
                    _room_shell(-128, -96, 0, gap_w + 128, 96, 256) + [
                        _solid(-128, -96, 0, 0, 96, 128),
                        _solid(gap_w, -96, 0, gap_w + 128, 96, 128),
                    ],
                    [
                        {'classname': 'worldspawn'},
                        {'classname': 'info_player_deathmatch', 'origin': '-64 0 152'},
                        {'classname': 'info_player_deathmatch', 'origin': f'{gap_w + 64} 0 152'},
                        {'classname': 'trigger_push', 'model': '*1', 'angles': '0 360 0', 'speed': spd_k},
                    ],
                    submodels=[[_solid(-32, -32, 128, gap_w, 32, 192)]],
                )
                sp_g = vprofile.build_floor_graph(str(p_gap))['pad_specs'][0]
                self.assertEqual(sp_g['status'], 'landed', (gap_w, spd_k))
                self.assertAlmostEqual(sp_g['land_pos'][2], 128.0, delta=1.0, msg=(gap_w, spd_k))

            # 3b. Gap tunnels with a lower far ledge or shallow trench start on the near ledge
            for lbl, far_z, trench_z, trig_x1, trig_z0, pitch, yaw in (
                ('down16', 112, 0, 160, 112, 0, 360),
                ('trench32', 128, 96, 160, 128, -5, 360),
                ('trench32_z0_96_yaw0', 128, 96, 160, 96, -5, 0),
                ('trench32_short112', 128, 96, 112, 128, -5, 360),
            ):
                solids_u = _room_shell(-128, -96, 0, 288, 96, 256) + [
                    _solid(-128, -96, 0, 0, 96, 128),
                    _solid(160, -96, 0, 288, 96, far_z),
                ]
                if trench_z:
                    solids_u.append(_solid(0, -96, 0, 160, 96, trench_z))
                p_u = _write_q2_bsp(
                    td, f'q2_gap_{lbl}.bsp', solids_u,
                    [
                        {'classname': 'worldspawn'},
                        {'classname': 'info_player_deathmatch', 'origin': '-64 0 152'},
                        {'classname': 'info_player_deathmatch', 'origin': f'224 0 {far_z + 24}'},
                        {'classname': 'trigger_push', 'model': '*1', 'angles': f'{pitch} {yaw} 0', 'speed': '45'},
                    ],
                    submodels=[[_solid(-32, -32, trig_z0, trig_x1, 32, 192)]],
                )
                sp_u = vprofile.build_floor_graph(str(p_u))['pad_specs'][0]
                self.assertEqual(sp_u['status'], 'landed', lbl)
                self.assertGreater(sp_u['land_pos'][0], 160.0, lbl)
                self.assertAlmostEqual(sp_u['land_pos'][2], far_z, delta=1.0, msg=lbl)

            # 4. Multi-offset eave clip on a 96x128 two-brush chain + standalone shaft warning
            meta = {'triggers': [
                {'classname': 'trigger_push', 'rect': [-48, -64, 48, 64], 'z0': 0, 'z1': 192,
                 'keys': {'angles': '-90 0 0', 'speed': 55}},
                {'classname': 'trigger_push', 'rect': [-48, -64, 48, 64], 'z0': 192, 'z1': 240,
                 'keys': {'angles': '-35 360 0', 'speed': 45}, 'dest': [360, 0, 128], 'simulate': True},
            ]}
            mj = Path(td) / 'q2_chain_off.json'
            mj.write_text(json.dumps(meta), encoding='utf-8')
            p_clip = _write_q2_bsp(
                td, 'q2_chain_clip.bsp',
                _room_shell(-256, -192, 0, 384, 192, 448) + [
                    _solid(160, -192, 0, 384, 192, 128),
                    _solid(64, 32, 128, 160, 192, 320),
                ],
                [
                    {'classname': 'worldspawn'},
                    {'classname': 'info_player_deathmatch', 'origin': '-128 0 24'},
                    {'classname': 'info_player_deathmatch', 'origin': '272 0 152'},
                    {'classname': 'trigger_push', 'model': '*1', 'angles': '-90 0 0', 'speed': '55'},
                    {'classname': 'trigger_push', 'model': '*2', 'angles': '-35 360 0', 'speed': '45'},
                ],
                submodels=[[_solid(-48, -64, 0, 48, 64, 192)], [_solid(-48, -64, 192, 48, 64, 240)]],
            )
            chk_clip = vprofile.profile(str(p_clip), map_json=str(mj))['_check']
            self.assertEqual(chk_clip['pad_misses'], [])
            self.assertEqual(len(chk_clip['push_warnings']), 1)
            self.assertEqual(chk_clip['push_warnings'][0]['kind'], 'off_center')
            self.assertIn('off-center', chk_clip['push_warnings'][0]['reasons'][0])

            p_warn = _write_q2_bsp(
                td, 'q2_shaft_warn.bsp',
                _room_shell(0, 0, 0, 512, 384, 240) + [_solid(256, 0, 0, 512, 384, 128)],
                [
                    {'classname': 'worldspawn'},
                    {'classname': 'info_player_deathmatch', 'origin': '96 192 24'},
                    {'classname': 'info_player_deathmatch', 'origin': '384 192 152'},
                    {'classname': 'trigger_push', 'model': '*1', 'angles': '-90 0 0', 'speed': '55'},
                ],
                submodels=[[_solid(160, 128, 0, 256, 256, 176)]],
            )
            chk_warn = vprofile.profile(str(p_warn), map_json=False)['_check']
            self.assertEqual(len(chk_warn['push_warnings']), 1)
            joined = ' '.join(chk_warn['push_warnings'][0]['reasons'])
            self.assertIn('exit margin', joined)
            self.assertIn('snags walk-offs', joined)

    def test_q2_high_placed_item_drops_to_floor(self):
        # Q2 items >128u above a floor keep falling under MOVETYPE_TOSS and land normally.
        brushes = _room_shell(0, 0, 0, 384, 256, 320) + [
            _solid(192, 0, 0, 384, 96, 320),     # south wall of dead-end pocket
            _solid(192, 160, 0, 384, 256, 320),  # north wall of dead-end pocket (opening y=96..160)
        ]
        ents = [
            {'classname': 'worldspawn'},
            {'classname': 'info_player_start', 'origin': '96 128 24'},
            {'classname': 'item_armor_body', 'origin': '96 64 216'},
            {'classname': 'ammo_rockets', 'origin': '304 128 216'},
        ]
        with tempfile.TemporaryDirectory() as td:
            p = _write_q2_bsp(td, 'high_items.bsp', brushes, ents)
            chk = vprofile.profile(str(p), map_json=False)['_check']
            self.assertEqual(chk['items_clipped'], [])
            self.assertEqual(chk['items_unreached'], [])
            self.assertEqual(chk['pockets'], [])

    def test_q2_centered_pickup_box_and_unreachable_items(self):
        # Main room x in [0, 256], y in [0, 256], z in [0, 128];
        # sealed unreachable closet x in [272, 384], y in [0, 128], z in [0, 128];
        # non-solid MIST|DETAIL decorative column at [112..144, 112..144, 0..64].
        brushes = (
            _room_shell(0, 0, 0, 384, 256, 128)
            + [_solid(256, 0, 0, 272, 256, 128)]  # wall sealing off east closet
            + [_solid(112, 112, 0, 144, 144, 64, contents=trace.CONTENTS_MIST | trace.CONTENTS_DETAIL)]
        )
        ents = [
            {'classname': 'worldspawn'},
            {'classname': 'info_player_start', 'origin': '64 64 24'},
            # 1. Clean centered Q2 item 16u from x=0 wall (Q2 pickup box is -15..15 -> 1u clear!)
            {'classname': 'weapon_rocketlauncher', 'origin': '16 192 16'},
            # 2. Item inside non-solid MIST|DETAIL brush -> clear (MIST is non-solid)
            {'classname': 'item_health_large', 'origin': '128 128 16'},
            # 3. Item placed flush at floor+15 -> Q2 droptofloor startsolid -> flagged!
            {'classname': 'item_health', 'origin': '192 64 15'},
            # 4. Item 12u from x=0 wall -> -15..15 pickup box clips wall by 3u -> startsolid -> flagged!
            {'classname': 'ammo_shells', 'origin': '12 128 16'},
            # 5. Unreachable Q2 ammo_* item in sealed east closet (clear of solid, but unreachable)
            {'classname': 'ammo_slugs', 'origin': '320 64 16'},
        ]
        with tempfile.TemporaryDirectory() as td:
            p = _write_q2_bsp(td, 'items.bsp', brushes, ents)
            res = vprofile.profile(str(p), map_json=False)
            chk = res['_check']
            clipped_by_cls = {it['classname']: it for it in chk['items_clipped']}
            self.assertNotIn('weapon_rocketlauncher', clipped_by_cls, '16u from wall clears -15..15 centered Q2 pickup box')
            self.assertNotIn('item_health_large', clipped_by_cls, 'MIST|DETAIL brush must not flag item solid')
            self.assertNotIn('ammo_slugs', clipped_by_cls)
            self.assertIn('item_health', clipped_by_cls, 'origin z=15 flush with floor must trigger Q2 droptofloor startsolid')
            self.assertTrue(clipped_by_cls['item_health']['hull1_solid'])
            self.assertIn('ammo_shells', clipped_by_cls, '12u from wall clips -15..15 centered Q2 pickup box')
            self.assertTrue(clipped_by_cls['ammo_shells']['hull1_solid'])

            unreached_cls = [cl for cl, _orig, _rj in chk['items_unreached']]
            self.assertIn('ammo_slugs', unreached_cls, 'Sealed Q2 ammo_slugs must be reported unreachable')

    def test_q2_playerclip_tagged_leaf_keeps_open_floor_and_item_reachable(self):
        # Sealed room [0..256, 0..256, 0..128] with a non-splitting detail PLAYERCLIP block
        # in one corner [160..224, 160..224, 0..128] that tags the entire open leaf with
        # CONTENTS_PLAYERCLIP. Open floor and RL outside the clip block must remain reachable,
        # while cells inside the clip block stay blocked and no roof floor leaks into void.
        brushes = _room_shell(0, 0, 0, 256, 256, 128) + [
            {
                'mins': (160.0, 160.0, 0.0),
                'maxs': (224.0, 224.0, 128.0),
                'contents': trace.CONTENTS_PLAYERCLIP | trace.CONTENTS_DETAIL,
                'texinfo': -1,
                'non_splitting': True,
            },
        ]
        ents = [
            {'classname': 'worldspawn'},
            {'classname': 'info_player_start', 'origin': '64 64 24'},
            {'classname': 'weapon_rocketlauncher', 'origin': '96 128 16'},
        ]
        void_box = ((-16.0, -16.0, -16.0), (272.0, 272.0, 144.0))
        with tempfile.TemporaryDirectory() as td:
            p = _write_q2_bsp(td, 'clip_leaf.bsp', brushes, ents, void_outside=void_box)
            tr = trace.BSPTracer.from_bsp(str(p))
            self.assertTrue(tr.point_contents((96.0, 128.0, 24.03125)) & trace.CONTENTS_PLAYERCLIP)
            self.assertEqual(tr.point_contents((96.0, 128.0, 168.03125)), trace.CONTENTS_SOLID)

            G = vprofile.build_floor_graph(str(p))
            reach_pts = [
                (G['cxy'](i, j)[0], G['cxy'](i, j)[1], f)
                for idx, (i, j, f) in enumerate(G['nodes'])
                if G['R'][idx]
            ]
            self.assertTrue(
                any(abs(x - 96.0) <= 16.0 and abs(y - 128.0) <= 16.0 and abs(f) < 1.0 for x, y, f in reach_pts),
                'Open floor in PLAYERCLIP-tagged leaf must remain reachable',
            )
            self.assertFalse(
                any(160.0 <= x <= 224.0 and 160.0 <= y <= 224.0 for x, y, _f in reach_pts),
                'Cells inside the PLAYERCLIP brush must remain blocked',
            )
            self.assertFalse(
                any(f >= 128.0 for _x, _y, f in reach_pts),
                'Outer shell roof opening into void must remain excluded',
            )
            chk = vprofile.profile(str(p), map_json=False)['_check']
            self.assertEqual(chk['items_unreached'], [])

    def test_q2_misc_teleporter_water_swim_and_no_double_jump(self):
        # 1. Pit at z=-64 escaped via Q2 point entity misc_teleporter -> misc_teleporter_dest
        tele_brushes = _room_shell(0, 0, -64, 256, 256, 128) + [
            _solid(0, 0, -64, 128, 256, 0),
        ]
        tele_ents = [
            {'classname': 'worldspawn'},
            {'classname': 'info_player_start', 'origin': '64 128 24'},
            {'classname': 'misc_teleporter', 'origin': '192 128 -40', 'target': 't1'},
            {'classname': 'misc_teleporter_dest', 'origin': '64 192 24', 'targetname': 't1'},
        ]
        with tempfile.TemporaryDirectory() as td:
            p_tele = _write_q2_bsp(td, 'tele.bsp', tele_brushes, tele_ents)
            res_tele = vprofile.profile(str(p_tele), map_json=False)
            self.assertEqual(res_tele['teleporters'], 1)
            self.assertEqual(res_tele['_check']['trapped'], [], 'misc_teleporter must rescue pit from trap')

            # 2. Deep water pool (z=-64..0 filled with CONTENTS_WATER): swim-out edges avoid false trap
            water_brushes = _room_shell(0, 0, -64, 256, 256, 128) + [
                _solid(0, 0, -64, 128, 256, 0),
                _solid(128, 0, -64, 256, 256, 0, contents=trace.CONTENTS_WATER | trace.CONTENTS_TRANSLUCENT),
            ]
            water_ents = [
                {'classname': 'worldspawn'},
                {'classname': 'info_player_start', 'origin': '64 128 24'},
            ]
            p_water = _write_q2_bsp(td, 'water.bsp', water_brushes, water_ents)
            G_water = vprofile.build_floor_graph(str(p_water))
            self.assertGreater(G_water['swim_edges'], 0, 'Q2 water pool should generate swim-out edges')
            res_water = vprofile.profile(str(p_water), map_json=False)
            self.assertEqual(res_water['_check']['trapped'], [], 'Swimmable Q2 water pool must not be a trap')

            # 3. No double-jump edges: 16u step next to an 80u ledge (single jump max is 56u,
            # so 80 - 16 = 64u > 56u; Q2 double jump would reach it, but CDEFG-82 defers double-jump to Q2-12).
            dj_brushes = _room_shell(0, 0, 0, 256, 192, 192) + [
                _solid(96, 0, 0, 128, 192, 16),   # 16u step
                _solid(128, 0, 0, 256, 192, 80),  # 80u ledge (64u above step, 80u above floor)
            ]
            dj_ents = [
                {'classname': 'worldspawn'},
                {'classname': 'info_player_start', 'origin': '48 96 24'},
            ]
            p_dj = _write_q2_bsp(td, 'no_double_jump.bsp', dj_brushes, dj_ents)
            G_dj = vprofile.build_floor_graph(str(p_dj))
            ledge_nodes = [
                n for n, (i, j, f) in enumerate(G_dj['nodes'])
                if G_dj['cxy'](i, j)[0] >= 160 and abs(f - 80.0) < 1.0
            ]
            self.assertTrue(ledge_nodes, 'Expected floor nodes on 80u ledge')
            self.assertFalse(any(G_dj['R'][n] for n in ledge_nodes), 'Double-jump edges must not be built in CDEFG-82')

    def test_q2_targets_exits_0_and_func_plat_and_rj_work(self):
        # Room with an upper 128u ledge and a func_plat submodel *1 connecting 0 -> 128
        world_brushes = _room_shell(0, 0, 0, 256, 256, 256) + [
            _solid(160, 0, 0, 256, 256, 128),  # upper ledge at z=128
        ]
        plat_submodel = [_solid(96, 96, 112, 160, 160, 128)]
        ents = [
            {'classname': 'worldspawn'},
            {'classname': 'info_player_start', 'origin': '48 128 24'},
            {'classname': 'func_plat', 'model': '*1', 'height': '128'},
        ]
        with tempfile.TemporaryDirectory() as td:
            p = _write_q2_bsp(td, 'plat_q2.bsp', world_brushes, ents, submodels=[plat_submodel])

            # 1. Q2 func_plat lift edges work on BSP38 (Q2 defaults: speed=200, key accel/decel=50 -> 500 u/s^2, lip=8)
            G = vprofile.build_floor_graph(str(p))
            self.assertEqual(G['plats'], 1)
            self.assertEqual(len(G['plat_specs']), 1)
            ps = G['plat_specs'][0]
            self.assertFalse(ps['blocked'])
            self.assertEqual(ps['speed'], 200.0)
            self.assertEqual(ps['accel'], 50.0)
            self.assertEqual(ps['decel'], 50.0)
            self.assertAlmostEqual(ps['ride_time_s'], 1.04, delta=0.05)

            # Explicit key accel=500 -> 5000 u/s^2 (10x default) gives much faster ride (~0.68s)
            ents_fast = ents[:-1] + [{'classname': 'func_plat', 'model': '*1', 'height': '128', 'accel': '500', 'decel': '500'}]
            p_fast = _write_q2_bsp(td, 'plat_q2_fast.bsp', world_brushes, ents_fast, submodels=[plat_submodel])
            G_fast = vprofile.build_floor_graph(str(p_fast))
            self.assertAlmostEqual(G_fast['plat_specs'][0]['ride_time_s'], 0.68, delta=0.03)

            # Constant-speed Move_Begin path: SP_func_plat scales speed/accel/decel by 0.1
            # (g_func.c:485-498), and Move_Begin uses moveinfo.speed directly as u/s without *10
            # (g_func.c:99,115), so accel == decel == speed crawls at speed * 0.1 u/s.
            ents_const = ents[:-1] + [{'classname': 'func_plat', 'model': '*1', 'height': '128', 'speed': '200', 'accel': '200', 'decel': '200'}]
            p_const = _write_q2_bsp(td, 'plat_q2_const.bsp', world_brushes, ents_const, submodels=[plat_submodel])
            G_const = vprofile.build_floor_graph(str(p_const))
            self.assertAlmostEqual(G_const['plat_specs'][0]['ride_time_s'], 6.4, delta=0.02)

            # Same Move_Begin trap when speed=50 matches the implicit default accel=50, decel=50 -> 5 u/s
            ents_s50 = ents[:-1] + [{'classname': 'func_plat', 'model': '*1', 'height': '128', 'speed': '50'}]
            p_s50 = _write_q2_bsp(td, 'plat_q2_s50.bsp', world_brushes, ents_s50, submodels=[plat_submodel])
            G_s50 = vprofile.build_floor_graph(str(p_s50))
            self.assertAlmostEqual(G_s50['plat_specs'][0]['ride_time_s'], 25.6, delta=0.05)

            # Without explicit `height`, Q2 +/-1 brush-model spread yields travel = (size_z + 2) - lip
            tall_plat = [_solid(96, 96, 64, 160, 160, 128)]  # size_z = 64 -> (64 + 2) - 8 = 58
            ents_noh = ents[:-1] + [{'classname': 'func_plat', 'model': '*1'}]
            p_noh = _write_q2_bsp(td, 'plat_q2_noh.bsp', world_brushes, ents_noh, submodels=[tall_plat])
            G_noh = vprofile.build_floor_graph(str(p_noh))
            self.assertEqual(G_noh['plat_specs'][0]['travel'], 58.0)
            self.assertTrue(
                any(kind == 'plat' for edges in G['adj'].values() for _, _, kind in edges),
                'Expected func_plat lift edges on BSP38',
            )
            upper_nodes = [n for n, (i, j, f) in enumerate(G['nodes']) if G['cxy'](i, j)[0] >= 176 and abs(f - 128.0) < 1.0]
            self.assertTrue(upper_nodes)
            self.assertTrue(all(G['R'][n] for n in upper_nodes), 'func_plat must make 128u upper ledge reachable')

            # Blocked shaft rejects Q2 func_plat lift
            blocked_world = world_brushes + [_solid(96, 96, 144, 160, 160, 176)]
            p_blk = _write_q2_bsp(td, 'plat_q2_blocked.bsp', blocked_world, ents, submodels=[plat_submodel])
            G_blk = vprofile.build_floor_graph(str(p_blk))
            self.assertEqual(G_blk['plats'], 0)
            self.assertTrue(G_blk['plat_specs'][0]['blocked'])

            # Targeted Q2 func_plat starts raised/disabled -> excluded from unconditional graph
            ents_tgt = ents[:-1] + [{'classname': 'func_plat', 'model': '*1', 'height': '128', 'targetname': 'lift1'}]
            p_tgt = _write_q2_bsp(td, 'plat_q2_tgt.bsp', world_brushes, ents_tgt, submodels=[plat_submodel])
            G_tgt = vprofile.build_floor_graph(str(p_tgt))
            self.assertEqual(G_tgt['plats'], 0)
            self.assertTrue(G_tgt['plat_specs'][0]['triggered'])

            # 2. --rj works via Python API on BSP38
            rjb = vprofile.build_rj_graph(G)
            self.assertGreater(len(rjb['rj_edges']), 0)
            res_rj = vprofile.profile(str(p), rj=True, map_json=False)
            self.assertIn('rj_routing', res_rj)
            self.assertIn('high_ground_counterability', res_rj)

            # 3. CLI: --check --targets exits 0 with Q2 reference targets and no plat refusal
            proc_ct = subprocess.run(
                [sys.executable, str(QMAP_DIR / 'vprofile.py'), str(p), '--check', '--targets'],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(proc_ct.returncode, 0, msg=f'stdout={proc_ct.stdout!r}\nstderr={proc_ct.stderr!r}')
            self.assertIn('nine Q2 duel reference maps', proc_ct.stdout)
            self.assertNotIn('planned for 5.0.0', proc_ct.stdout)
            self.assertNotIn('refused on BSP38', proc_ct.stdout)

            # 3b. CLI: explicit --ref q2duel, --ref q2dm, and --ref auto print Q2 targets from q2_refs.json
            for ref_arg, expected_hdr in (
                ('q2duel', 'nine Q2 duel reference maps'),
                ('q2dm', 'three Q2 DM/TDM reference maps'),
                ('auto', 'auto-selected --ref q2duel'),
            ):
                proc_ref = subprocess.run(
                    [sys.executable, str(QMAP_DIR / 'vprofile.py'), str(p), '--targets', '--ref', ref_arg],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(proc_ref.returncode, 0, msg=f'ref={ref_arg} stderr={proc_ref.stderr!r}')
                self.assertIn(expected_hdr, proc_ref.stdout)
                self.assertIn('plats', proc_ref.stdout)

            # 4. CLI: --rj exits 0 and emits valid JSON with rj_routing
            proc_rj = subprocess.run(
                [sys.executable, str(QMAP_DIR / 'vprofile.py'), str(p), '--rj'],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(proc_rj.returncode, 0, msg=f'stdout={proc_rj.stdout!r}\nstderr={proc_rj.stderr!r}')
            parsed_rj = json.loads(proc_rj.stdout)
            self.assertEqual(parsed_rj['game'], 'q2')
            self.assertEqual(parsed_rj['plats'], 1)
            self.assertIn('rj_routing', parsed_rj)
            self.assertEqual(parsed_rj['rj_routing']['rj_config']['rocket_speed'], games.Q2.weapons['rocket'].speed)

    def test_q2_func_train_path_corner_timed_edges(self):
        # Two-level hall: lower floor z=0 (x=0..160), upper deck z=128 (x=192..320).
        # A 64x64x16 func_train shuttles between path_corner p1 (96,96,-16) -> p2 (128,96,112) -> p1.
        world_brushes = _room_shell(0, 0, -16, 320, 256, 256) + [
            _solid(0, 0, -16, 96, 256, 0),       # lower floor z=0 west of shaft
            _solid(192, 0, -16, 320, 256, 128),  # upper deck z=128 east of shaft
        ]
        train_submodel = [_solid(0, 0, 0, 64, 64, 16)]

        def _make_ents(*, speed=100, wait1=0, wait2=0, sf_train=0, targetname=None, sf_p2=0):
            t_ent = {'classname': 'func_train', 'model': '*1', 'target': 'p1', 'speed': str(speed)}
            if sf_train:
                t_ent['spawnflags'] = str(sf_train)
            if targetname:
                t_ent['targetname'] = targetname
            p1 = {'classname': 'path_corner', 'targetname': 'p1', 'target': 'p2', 'origin': '96 96 -16'}
            p2 = {'classname': 'path_corner', 'targetname': 'p2', 'target': 'p1', 'origin': '128 96 112'}
            if wait1:
                p1['wait'] = str(wait1)
            if wait2:
                p2['wait'] = str(wait2)
            if sf_p2:
                p2['spawnflags'] = str(sf_p2)
            return [
                {'classname': 'worldspawn'},
                {'classname': 'info_player_start', 'origin': '48 128 24'},
                t_ent, p1, p2,
            ]

        with tempfile.TemporaryDirectory() as td:
            # 1. Active cyclic train connects lower floor to upper deck via timed 'train' edges
            p_fast = _write_q2_bsp(td, 'train_fast.bsp', world_brushes, _make_ents(speed=200), submodels=[train_submodel])
            G_fast = vprofile.build_floor_graph(str(p_fast))
            self.assertEqual(G_fast['trains'], 1)
            self.assertEqual(len(G_fast['train_specs']), 1)
            self.assertFalse(G_fast['train_specs'][0]['blocked'])
            upper_nodes = {n for n, (i, j, f) in enumerate(G_fast['nodes']) if G_fast['cxy'](i, j)[0] >= 208 and abs(f - 128.0) < 1.0}
            self.assertTrue(upper_nodes)
            self.assertTrue(all(G_fast['R'][n] for n in upper_nodes), 'Active func_train must reach upper deck')
            fast_costs = [
                cost for u, edges in G_fast['adj'].items()
                for v, cost, kind in edges if kind == 'train' and v in upper_nodes
            ]
            self.assertTrue(fast_costs)

            # 2. Slower speed and non-zero path_corner wait strictly increase train edge cost
            p_slow = _write_q2_bsp(td, 'train_slow.bsp', world_brushes, _make_ents(speed=100, wait1=4), submodels=[train_submodel])
            G_slow = vprofile.build_floor_graph(str(p_slow))
            slow_upper = {n for n, (i, j, f) in enumerate(G_slow['nodes']) if G_slow['cxy'](i, j)[0] >= 208 and abs(f - 128.0) < 1.0}
            slow_costs = [
                cost for u, edges in G_slow['adj'].items()
                for v, cost, kind in edges if kind == 'train' and v in slow_upper
            ]
            self.assertTrue(slow_costs)
            self.assertGreater(min(slow_costs), min(fast_costs) + 100.0)

            # 3. Teleport path_corner (spawnflags=1) emits no upward ride edge across the warp p1 -> p2
            p_tele = _write_q2_bsp(td, 'train_tele.bsp', world_brushes, _make_ents(sf_p2=1), submodels=[train_submodel])
            G_tele = vprofile.build_floor_graph(str(p_tele))
            tele_upper = {n for n, (i, j, f) in enumerate(G_tele['nodes']) if G_tele['cxy'](i, j)[0] >= 208 and abs(f - 128.0) < 1.0}
            self.assertTrue(tele_upper)
            self.assertFalse(any(G_tele['R'][n] for n in tele_upper), 'Teleport path_corner must not carry player upward across warp')
            self.assertTrue(G_tele['train_specs'][0]['legs'][0]['teleport'])

            # 4. Targeted train without START_ON stays inactive; with START_ON (1) runs
            p_off = _write_q2_bsp(td, 'train_off.bsp', world_brushes, _make_ents(targetname='tr1', sf_train=0), submodels=[train_submodel])
            G_off = vprofile.build_floor_graph(str(p_off))
            self.assertEqual(G_off['trains'], 0)
            self.assertTrue(G_off['train_specs'][0]['triggered'])

            p_on = _write_q2_bsp(td, 'train_on.bsp', world_brushes, _make_ents(targetname='tr1', sf_train=1), submodels=[train_submodel])
            G_on = vprofile.build_floor_graph(str(p_on))
            self.assertEqual(G_on['trains'], 1)
            self.assertFalse(G_on['train_specs'][0]['triggered'])

            # 5. Blocked overhead clearance suppresses train ride edges
            blk_world = world_brushes + [_solid(96, 96, 64, 192, 160, 96)]
            p_blk = _write_q2_bsp(td, 'train_blk.bsp', blk_world, _make_ents(), submodels=[train_submodel])
            G_blk = vprofile.build_floor_graph(str(p_blk))
            self.assertEqual(G_blk['trains'], 0)
            self.assertTrue(G_blk['train_specs'][0]['blocked'])

    def test_q2_trigger_push_edges_connect_floors_and_rescue_traps(self):
        # 128u pit rescued by a Q2 trigger_push launching up onto the z=128 deck
        world_brushes = _room_shell(0, 0, 0, 512, 256, 512) + [
            _solid(256, 0, 0, 512, 256, 128),  # east upper deck at z=128
        ]
        pad_submodel = [_solid(128, 96, 0, 192, 160, 48)]
        ents = [
            {'classname': 'worldspawn'},
            {'classname': 'info_player_start', 'origin': '384 128 152'},
            {'classname': 'trigger_push', 'model': '*1', 'angles': '-70 0 0', 'speed': '68'},
        ]
        with tempfile.TemporaryDirectory() as td:
            p = _write_q2_bsp(td, 'q2_push.bsp', world_brushes, ents, submodels=[pad_submodel])
            G = vprofile.build_floor_graph(str(p))
            self.assertEqual(G['pads'], 1)
            self.assertEqual(G['pad_specs'][0]['status'], 'landed')
            self.assertTrue(
                any(kind == 'pad' for edges in G['adj'].values() for _, _, kind in edges),
                'Expected trigger_push pad edges in Q2 floor graph',
            )
            res = vprofile.profile(str(p), map_json=False)
            self.assertEqual(res['_check']['trapped'], [], 'trigger_push must rescue lower floor from trap')

    def test_q2_vertical_trigger_push_shaft_step_off_and_flags(self):
        # Standalone vertical trigger_push (angle=-1 / angles='-90 0 0') bordering a z=128 Q2
        # east gallery: strong lift passes cleanly; weak, ceiling-blocked, sealed-wall, and
        # NOT_DEATHMATCH/PUSH_ONCE lifts fail; pit rescue works without traps.
        base_brushes = _room_shell(0, 0, 0, 512, 384, 384) + [
            _solid(256, 0, 0, 512, 384, 128),  # east gallery at z=128
        ]
        pad_sub = [_solid(192, 160, 0, 256, 224, 48)]
        pad_r = [192, 160, 256, 224]
        base_ents = [
            {'classname': 'worldspawn'},
            {'classname': 'info_player_deathmatch', 'origin': '96 192 24'},
            {'classname': 'info_player_deathmatch', 'origin': '384 192 152'},
            {'classname': 'weapon_railgun', 'origin': '416 192 144'},
        ]
        good_json = {'pushes': [[pad_r, 0, 288, 192, 128, 0]]}

        with tempfile.TemporaryDirectory() as td:
            # 1. Strong standalone vertical lift (both angle=-1 and angles='-90 0 0')
            for label, dir_kv in (('angle_m1', {'angle': '-1'}), ('angles_m90', {'angles': '-90 0 0'})):
                ents = base_ents + [{'classname': 'trigger_push', 'model': '*1', 'speed': '55', **dir_kv}]
                p = _write_q2_bsp(td, f'q2_vert_{label}.bsp', base_brushes, ents, submodels=[pad_sub])
                meta = Path(td) / f'q2_vert_{label}.json'
                meta.write_text(json.dumps(good_json), encoding='utf-8')
                G = vprofile.build_floor_graph(str(p))
                self.assertEqual(G['pads'], 1, label)
                self.assertEqual(G['pad_specs'][0]['status'], 'vertical_lift', label)
                res = vprofile.profile(str(p), map_json=str(meta))
                self.assertEqual(res['_check']['spawn_pairs_cut'], [], label)
                self.assertEqual(res['_check']['trapped'], [], label)
                self.assertEqual(res['_check']['items_unreached'], [], label)
                self.assertEqual(res['_check']['pad_misses'], [], label)

            # 2. Weak vertical lift fails
            p_weak = _write_q2_bsp(
                td, 'q2_vert_weak.bsp', base_brushes,
                base_ents + [{'classname': 'trigger_push', 'model': '*1', 'angle': '-1', 'speed': '20'}],
                submodels=[pad_sub],
            )
            meta_weak = Path(td) / 'q2_vert_weak.json'
            meta_weak.write_text(json.dumps(good_json), encoding='utf-8')
            res_weak = vprofile.profile(str(p_weak), map_json=str(meta_weak))
            self.assertTrue(res_weak['_check']['spawn_pairs_cut'])
            self.assertTrue(res_weak['_check']['trapped'])
            self.assertEqual(len(res_weak['_check']['pad_misses']), 1)

            # 3. Ceiling-blocked vertical lift fails
            p_ceil = _write_q2_bsp(
                td, 'q2_vert_ceil.bsp',
                base_brushes + [_solid(160, 128, 160, 256, 256, 384)],
                base_ents + [{'classname': 'trigger_push', 'model': '*1', 'angle': '-1', 'speed': '55'}],
                submodels=[pad_sub],
            )
            meta_ceil = Path(td) / 'q2_vert_ceil.json'
            meta_ceil.write_text(json.dumps(good_json), encoding='utf-8')
            res_ceil = vprofile.profile(str(p_ceil), map_json=str(meta_ceil))
            self.assertTrue(res_ceil['_check']['spawn_pairs_cut'])
            self.assertTrue(res_ceil['_check']['trapped'])
            self.assertEqual(len(res_ceil['_check']['pad_misses']), 1)

            # 4. Sealed wall between shaft and ledge fails
            p_wall = _write_q2_bsp(
                td, 'q2_vert_wall.bsp',
                base_brushes + [_solid(256, 0, 128, 272, 384, 384)],
                base_ents + [{'classname': 'trigger_push', 'model': '*1', 'angle': '-1', 'speed': '55'}],
                submodels=[pad_sub],
            )
            meta_wall = Path(td) / 'q2_vert_wall.json'
            meta_wall.write_text(json.dumps(good_json), encoding='utf-8')
            res_wall = vprofile.profile(str(p_wall), map_json=str(meta_wall))
            self.assertTrue(res_wall['_check']['spawn_pairs_cut'])
            self.assertTrue(res_wall['_check']['trapped'])
            self.assertEqual(len(res_wall['_check']['pad_misses']), 1)

            # 5. NOT_DEATHMATCH (2048) and PUSH_ONCE (1) ignored in Q2 arena mode, with clear skip reason
            for sf_val, exp_tag in ((1, 'PUSH_ONCE'), (2048, 'NOT_DEATHMATCH'), (2049, 'PUSH_ONCE/NOT_DEATHMATCH')):
                p_sf = _write_q2_bsp(
                    td, f'q2_vert_sf_{sf_val}.bsp', base_brushes,
                    base_ents + [{'classname': 'trigger_push', 'model': '*1', 'angle': '-1',
                                  'speed': '55', 'spawnflags': str(sf_val)}],
                    submodels=[pad_sub],
                )
                meta_sf = Path(td) / f'q2_vert_sf_{sf_val}.json'
                meta_sf.write_text(json.dumps(good_json), encoding='utf-8')
                G_sf = vprofile.build_floor_graph(str(p_sf))
                self.assertEqual(G_sf['pads'], 0, f'q2 sf={sf_val}')
                res_sf = vprofile.profile(str(p_sf), map_json=str(meta_sf))
                self.assertTrue(res_sf['_check']['spawn_pairs_cut'], f'q2 sf={sf_val}')
                self.assertEqual(res_sf['_check']['pads_checked'], 0, f'q2 sf={sf_val}')
                misses_sf = res_sf['_check']['pad_misses']
                self.assertEqual(len(misses_sf), 1, f'q2 sf={sf_val}')
                self.assertTrue(misses_sf[0].get('skipped'), f'q2 sf={sf_val}')
                self.assertEqual(misses_sf[0]['reason'], f'skipped in non-SP mode ({exp_tag})')
                buf_sf = io.StringIO()
                with contextlib.redirect_stdout(buf_sf):
                    vprofile.check_report(res_sf)
                out_sf = buf_sf.getvalue()
                self.assertIn(f'note: PUSH PAD at (224, 192, 0): skipped in non-SP mode ({exp_tag})', out_sf)
                self.assertNotIn('every spawn reaches every other', out_sf)

            # 5b. Bonus skipped pad in a connected Q2 room: advisory note only, keeps all-clear line
            bonus_brushes = _room_shell(0, 0, 0, 512, 384, 384)
            bonus_ents = [
                {'classname': 'worldspawn'},
                {'classname': 'info_player_deathmatch', 'origin': '96 192 24'},
                {'classname': 'info_player_deathmatch', 'origin': '416 192 24'},
                {'classname': 'trigger_push', 'model': '*1', 'angle': '-1', 'speed': '55', 'spawnflags': '1'},
            ]
            p_bonus = _write_q2_bsp(td, 'q2_vert_bonus_sf.bsp', bonus_brushes, bonus_ents, submodels=[pad_sub])
            meta_bonus = Path(td) / 'q2_vert_bonus_sf.json'
            meta_bonus.write_text(json.dumps(good_json), encoding='utf-8')
            res_bonus = vprofile.profile(str(p_bonus), map_json=str(meta_bonus))
            self.assertEqual(res_bonus['_check']['spawn_pairs_cut'], [])
            self.assertEqual(res_bonus['_check']['trapped'], [])
            self.assertEqual(res_bonus['_check']['pads_checked'], 0)
            buf_bonus = io.StringIO()
            with contextlib.redirect_stdout(buf_bonus):
                vprofile.check_report(res_bonus)
            out_bonus = buf_bonus.getvalue()
            self.assertIn('note: PUSH PAD at (224, 192, 0): skipped in non-SP mode (PUSH_ONCE)', out_bonus)
            self.assertIn('every spawn reaches every other', out_bonus)
            self.assertNotIn('push pads on target', out_bonus)

            # 6. Q2 pit rescue via standalone vertical trigger_push
            pit_brushes = _room_shell(0, 0, 0, 512, 384, 384) + [
                _solid(0, 0, 0, 192, 384, 128),
                _solid(320, 0, 0, 512, 384, 128),
                _solid(192, 0, 0, 320, 128, 128),
                _solid(192, 256, 0, 320, 384, 128),
            ]
            pit_ents = [
                {'classname': 'worldspawn'},
                {'classname': 'info_player_deathmatch', 'origin': '96 192 152'},
                {'classname': 'info_player_deathmatch', 'origin': '416 192 152'},
                {'classname': 'trigger_push', 'model': '*1', 'angle': '-1', 'speed': '50'},
            ]
            p_pit = _write_q2_bsp(
                td, 'q2_vert_pit.bsp', pit_brushes, pit_ents,
                submodels=[[_solid(224, 160, 0, 288, 224, 128)]],
            )
            res_pit = vprofile.profile(str(p_pit), map_json=False)
            self.assertEqual(res_pit['_check']['trapped'], [])
            self.assertEqual(res_pit['_check']['spawn_pairs_cut'], [])

    def test_q2_push_volume_tall_shaft_drop_in_and_chain_validation(self):
        # Q2 BSP38: -64..240 push_volume shaft with mid-height drop-in ledge (+64) and upper ledge
        # (+256), plus a 2-brush vertical+east chain with dest only on the upper brush.
        base_brushes = _room_shell(-256, -192, -64, 256, 192, 448) + [
            _solid(-256, -192, -64, -32, 192, 64),
            _solid(32, -192, -64, 256, 192, 256),
        ]
        base_ents = [
            {'classname': 'worldspawn'},
            {'classname': 'info_player_deathmatch', 'origin': '-144 0 88'},
            {'classname': 'info_player_deathmatch', 'origin': '144 0 280'},
        ]
        shaft_sub = [_solid(-32, -32, -64, 32, 32, 240)]
        trig_meta = {'triggers': [{
            'classname': 'trigger_push',
            'rect': [-32, -32, 32, 32],
            'z0': -64,
            'z1': 240,
            'keys': {'angles': '-90 0 0', 'speed': 50},
            'dest': [96, 0, 256],
            'simulate': True,
        }]}

        with tempfile.TemporaryDirectory() as td:
            p_ok = _write_q2_bsp(
                td, 'q2_pv_ok.bsp', base_brushes,
                base_ents + [{'classname': 'trigger_push', 'model': '*1', 'angles': '-90 0 0', 'speed': '50'}],
                submodels=[shaft_sub],
            )
            m_ok = Path(td) / 'q2_pv_ok.json'
            m_ok.write_text(json.dumps(trig_meta), encoding='utf-8')
            G_ok = vprofile.build_floor_graph(str(p_ok))
            self.assertEqual(G_ok['pad_specs'][0]['status'], 'vertical_lift')
            step_zs = {round(p[2]) for p in G_ok['pad_specs'][0]['step_off_positions']}
            self.assertTrue({64, 256}.issubset(step_zs), step_zs)
            res_ok = vprofile.profile(str(p_ok), map_json=str(m_ok))
            self.assertEqual(res_ok['_check']['spawn_pairs_cut'], [])
            self.assertEqual(res_ok['_check']['trapped'], [])
            self.assertEqual(res_ok['_check']['pad_misses'], [])
            self.assertEqual(res_ok['_check']['pads_checked'], 1)

            p_wk = _write_q2_bsp(
                td, 'q2_pv_wk.bsp', base_brushes,
                base_ents + [{'classname': 'trigger_push', 'model': '*1', 'angles': '-90 0 0', 'speed': '15'}],
                submodels=[shaft_sub],
            )
            m_wk = Path(td) / 'q2_pv_wk.json'
            m_wk.write_text(json.dumps(trig_meta), encoding='utf-8')
            res_wk = vprofile.profile(str(p_wk), map_json=str(m_wk))
            self.assertTrue(res_wk['_check']['spawn_pairs_cut'])
            self.assertEqual(len(res_wk['_check']['pad_misses']), 1)

            # 2-brush chain: dest only on upper brush
            c_brushes = _room_shell(-256, -192, 0, 384, 192, 448) + [_solid(160, -192, 0, 384, 192, 128)]
            c_ents = [
                {'classname': 'worldspawn'},
                {'classname': 'info_player_deathmatch', 'origin': '-128 0 24'},
                {'classname': 'info_player_deathmatch', 'origin': '272 0 152'},
            ]
            c_subs = [[_solid(-32, -32, 0, 32, 32, 208)], [_solid(-32, -32, 208, 32, 32, 256)]]
            c_meta = {'triggers': [
                {'classname': 'trigger_push', 'rect': [-32, -32, 32, 32], 'z0': 0, 'z1': 208,
                 'keys': {'angles': '-90 0 0', 'speed': 50}},
                {'classname': 'trigger_push', 'rect': [-32, -32, 32, 32], 'z0': 208, 'z1': 256,
                 'keys': {'angles': '0 360 0', 'speed': 50}, 'dest': [224, 0, 128], 'simulate': True},
            ]}
            p_ch = _write_q2_bsp(
                td, 'q2_pv_chain.bsp', c_brushes,
                c_ents + [
                    {'classname': 'trigger_push', 'model': '*1', 'angles': '-90 0 0', 'speed': '50'},
                    {'classname': 'trigger_push', 'model': '*2', 'angles': '0 360 0', 'speed': '50'},
                ],
                submodels=c_subs,
            )
            m_ch = Path(td) / 'q2_pv_chain.json'
            m_ch.write_text(json.dumps(c_meta), encoding='utf-8')
            res_ch = vprofile.profile(str(p_ch), map_json=str(m_ch))
            self.assertEqual(res_ch['_check']['spawn_pairs_cut'], [])
            self.assertEqual(res_ch['_check']['pad_misses'], [])
            self.assertEqual(res_ch['_check']['pads_checked'], 1)

    def test_q2_rj_uses_games_physics_and_trace_ceiling_checks(self):
        # Hall with a 192u high perch (unreachable on foot, reachable via Q2 --rj when open ceiling)
        open_brushes = _room_shell(0, 0, 0, 384, 256, 384) + [
            _solid(224, 0, 0, 384, 256, 192),  # 192u high ledge
        ]
        # Low ceiling at z=208 over the launch floor blocks RJ climb (headroom < 192+56)
        low_ceil_brushes = open_brushes + [
            _solid(0, 0, 192, 224, 256, 384),  # solid soffit at z=192 over takeoff area
        ]
        ents = [
            {'classname': 'worldspawn'},
            {'classname': 'info_player_start', 'origin': '96 128 24'},
            {'classname': 'weapon_railgun', 'origin': '304 128 208'},
        ]
        with tempfile.TemporaryDirectory() as td:
            p_open = _write_q2_bsp(td, 'rj_q2_open.bsp', open_brushes, ents)
            G_open = vprofile.build_floor_graph(str(p_open))
            perch_nodes = [n for n, (i, j, f) in enumerate(G_open['nodes']) if G_open['cxy'](i, j)[0] >= 240 and abs(f - 192.0) < 1.0]
            self.assertTrue(perch_nodes)
            self.assertFalse(any(G_open['R'][n] for n in perch_nodes), '192u ledge must not be walk-reachable')

            rjb = vprofile.build_rj_graph(G_open)
            self.assertTrue(any(rjb['R_rj'][n] for n in perch_nodes), '192u ledge must be reachable via Q2 --rj')
            cfg = rjb['rj_config']
            self.assertEqual(cfg['rocket_speed'], games.Q2.weapons['rocket'].speed)
            self.assertEqual(cfg['splash_damage'], games.Q2.weapons['rocket'].splash_damage)
            self.assertEqual(cfg['splash_radius'], games.Q2.weapons['rocket'].splash_radius)
            self.assertAlmostEqual(cfg['self_damage'], games.Q2.rj_defaults()['self_damage'], delta=0.1)

            res_open = vprofile.profile(str(p_open), rj=True, map_json=False)
            self.assertGreater(res_open['rj_routing']['rj_edges'], 0)
            self.assertGreaterEqual(res_open['high_ground_counterability']['rj_only'], 1)

            # Mutating games.Q2.weapons['rocket'] alters RJ climb & self-damage (proving games.py source of truth)
            orig_q2 = vprofile.games.Q2
            try:
                weak_rocket = dataclasses.replace(orig_q2.weapons['rocket'], splash_damage=40.0, splash_radius=60.0)
                weak_weapons = dict(orig_q2.weapons, rocket=weak_rocket)
                vprofile.games.Q2 = dataclasses.replace(orig_q2, weapons=weak_weapons)
                G_weak = vprofile.build_floor_graph(str(p_open))
                rjb_weak = vprofile.build_rj_graph(G_weak)
                self.assertLess(rjb_weak['rj_config']['self_damage'], cfg['self_damage'])
                self.assertLess(rjb_weak['rj_config']['max_z'], 192.0)
                perch_w = [n for n, (i, j, f) in enumerate(G_weak['nodes']) if G_weak['cxy'](i, j)[0] >= 240 and abs(f - 192.0) < 1.0]
                self.assertFalse(any(rjb_weak['R_rj'][n] for n in perch_w))
            finally:
                vprofile.games.Q2 = orig_q2

            # Low ceiling blocks RJ edges through qmap/trace.py
            p_low = _write_q2_bsp(td, 'rj_q2_low.bsp', low_ceil_brushes, ents)
            G_low = vprofile.build_floor_graph(str(p_low))
            rjb_low = vprofile.build_rj_graph(G_low)
            perch_low = [n for n, (i, j, f) in enumerate(G_low['nodes']) if G_low['cxy'](i, j)[0] >= 240 and abs(f - 192.0) < 1.0]
            self.assertFalse(any(rjb_low['R_rj'][n] for n in perch_low), 'Low ceiling must block Q2 --rj edge')

    def test_q2_double_jump_edges_optional_and_off_in_check(self):
        # Real Q2 pmove (pmove/template.c:566,690):
        # - Steps < 25.3125u (e.g. 16u, 24u) give NO double-jump bonus (v_z > 180 while rising).
        # - Risers 25.3..63.5u (e.g. 32u, 48u, 56u) carry bonus = min(180, sqrt(270^2 - 1600*(h-18))):
        #   32u -> +126.6u, 48u -> +114.4u (reaches +112, not +126), 56u -> +90.25u (reaches +80, not +96).
        # - Always optional (off by default) and NEVER hides a one-way trap in --check.
        low_ents = [
            {'classname': 'worldspawn'},
            {'classname': 'info_player_start', 'origin': '48 96 24'},
        ]
        # 1. 16u and 24u steps next to a +64u ledge: NO double-jump climb in real Q2
        step16_brushes = _room_shell(0, 0, 0, 256, 192, 224) + [
            _solid(96, 0, 0, 144, 192, 16),
            _solid(144, 0, 0, 256, 192, 80),
        ]
        step24_brushes = _room_shell(0, 0, 0, 256, 192, 224) + [
            _solid(96, 0, 0, 144, 192, 24),
            _solid(144, 0, 0, 256, 192, 88),
        ]
        # 2. 32u step next to +126u ledge (z=158; 32u gives full 180 carry -> 126.56u apex)
        step32_brushes = _room_shell(0, 0, 0, 256, 192, 288) + [
            _solid(96, 0, 0, 144, 192, 32),
            _solid(144, 0, 0, 256, 192, 158),
        ]
        trap32_ents = [
            {'classname': 'worldspawn'},
            {'classname': 'info_player_start', 'origin': '200 96 182'},
        ]
        # 3. 48u crate: reaches +112u (z=160), does NOT reach +126u (z=174)
        crate48_ok = _room_shell(0, 0, 0, 256, 192, 288) + [
            _solid(96, 0, 0, 144, 192, 48),
            _solid(144, 0, 0, 256, 192, 160),
        ]
        crate48_too_high = _room_shell(0, 0, 0, 256, 192, 288) + [
            _solid(96, 0, 0, 144, 192, 48),
            _solid(144, 0, 0, 256, 192, 174),
        ]
        # 4. 56u crate: reaches +80u (z=136), does NOT reach +96u (z=152)
        crate56_ok = _room_shell(0, 0, 0, 256, 192, 288) + [
            _solid(96, 0, 0, 144, 192, 56),
            _solid(144, 0, 0, 256, 192, 136),
        ]
        crate56_too_high = _room_shell(0, 0, 0, 256, 192, 288) + [
            _solid(96, 0, 0, 144, 192, 56),
            _solid(144, 0, 0, 256, 192, 152),
        ]
        # 5. Low ceiling over 32u step blocks double jump through trace.py
        ceil32_brushes = step32_brushes + [
            _solid(0, 0, 176, 144, 192, 288),  # ceiling at z=176 < 158+56=214 needed for 158u ledge
        ]

        with tempfile.TemporaryDirectory() as td:
            # 16u and 24u steps produce NO double-jump edges
            for label, brushes, ledge_z in (('16u', step16_brushes, 80.0), ('24u', step24_brushes, 88.0)):
                p_low = _write_q2_bsp(td, f'dj_{label}.bsp', brushes, low_ents)
                G_low = vprofile.build_floor_graph(str(p_low), double_jump=True)
                self.assertEqual(G_low['double_jumps'], 0, f'{label} step must not double-jump in Q2')
                ledge_low = [n for n, (i, j, f) in enumerate(G_low['nodes'])
                             if G_low['cxy'](i, j)[0] >= 160 and abs(f - ledge_z) < 1.0]
                self.assertFalse(any(G_low['R'][n] for n in ledge_low))

            # 32u step -> +126u ledge: off by default, reachable with double_jump=True
            p_s32 = _write_q2_bsp(td, 'dj_step32.bsp', step32_brushes, low_ents)
            G_off = vprofile.build_floor_graph(str(p_s32))
            self.assertEqual(G_off['double_jumps'], 0)
            ledge_off = [n for n, (i, j, f) in enumerate(G_off['nodes'])
                         if G_off['cxy'](i, j)[0] >= 160 and abs(f - 158.0) < 1.0]
            self.assertFalse(any(G_off['R'][n] for n in ledge_off))

            G_on = vprofile.build_floor_graph(str(p_s32), double_jump=True)
            self.assertGreater(G_on['double_jumps'], 0)
            ledge_on = [n for n, (i, j, f) in enumerate(G_on['nodes'])
                        if G_on['cxy'](i, j)[0] >= 160 and abs(f - 158.0) < 1.0]
            self.assertTrue(all(G_on['R'][n] for n in ledge_on), '32u step double jump must reach +126u ledge')

            # 48u crate -> +112u reachable, +126u not reachable
            p_c48_ok = _write_q2_bsp(td, 'dj_c48_ok.bsp', crate48_ok, low_ents)
            G_c48_ok = vprofile.build_floor_graph(str(p_c48_ok), double_jump=True)
            l_c48_ok = [n for n, (i, j, f) in enumerate(G_c48_ok['nodes'])
                        if G_c48_ok['cxy'](i, j)[0] >= 160 and abs(f - 160.0) < 1.0]
            self.assertTrue(all(G_c48_ok['R'][n] for n in l_c48_ok), '48u crate double jump must reach +112u')

            p_c48_hi = _write_q2_bsp(td, 'dj_c48_hi.bsp', crate48_too_high, low_ents)
            G_c48_hi = vprofile.build_floor_graph(str(p_c48_hi), double_jump=True)
            l_c48_hi = [n for n, (i, j, f) in enumerate(G_c48_hi['nodes'])
                        if G_c48_hi['cxy'](i, j)[0] >= 160 and abs(f - 174.0) < 1.0]
            self.assertFalse(any(G_c48_hi['R'][n] for n in l_c48_hi), '48u crate double jump must NOT reach +126u')

            # 56u crate -> +80u reachable, +96u not reachable
            p_c56_ok = _write_q2_bsp(td, 'dj_c56_ok.bsp', crate56_ok, low_ents)
            G_c56_ok = vprofile.build_floor_graph(str(p_c56_ok), double_jump=True)
            l_c56_ok = [n for n, (i, j, f) in enumerate(G_c56_ok['nodes'])
                        if G_c56_ok['cxy'](i, j)[0] >= 160 and abs(f - 136.0) < 1.0]
            self.assertTrue(all(G_c56_ok['R'][n] for n in l_c56_ok), '56u crate double jump must reach +80u')

            p_c56_hi = _write_q2_bsp(td, 'dj_c56_hi.bsp', crate56_too_high, low_ents)
            G_c56_hi = vprofile.build_floor_graph(str(p_c56_hi), double_jump=True)
            l_c56_hi = [n for n, (i, j, f) in enumerate(G_c56_hi['nodes'])
                        if G_c56_hi['cxy'](i, j)[0] >= 160 and abs(f - 152.0) < 1.0]
            self.assertFalse(any(G_c56_hi['R'][n] for n in l_c56_hi), '56u crate double jump must NOT reach +96u')

            # Low ceiling blocks double-jump arc
            p_ceil = _write_q2_bsp(td, 'dj_ceil.bsp', ceil32_brushes, low_ents)
            G_cl = vprofile.build_floor_graph(str(p_ceil), double_jump=True)
            ledge_cl = [n for n, (i, j, f) in enumerate(G_cl['nodes'])
                        if G_cl['cxy'](i, j)[0] >= 160 and abs(f - 158.0) < 1.0]
            self.assertFalse(any(G_cl['R'][n] for n in ledge_cl), 'Low ceiling must block Q2 double jump')

            # Critical invariant: double-jump edges NEVER hide a one-way trap in --check
            p_trap = _write_q2_bsp(td, 'dj_trap.bsp', step32_brushes, trap32_ents)
            res_trap_dj = vprofile.profile(str(p_trap), double_jump=True, map_json=False)
            self.assertGreater(res_trap_dj['double_jumps'], 0)
            self.assertTrue(
                res_trap_dj['_check']['trapped'],
                'One-way pit escapable only by double-jump MUST still be flagged as a trap in --check',
            )
            proc_dj = subprocess.run(
                [sys.executable, str(QMAP_DIR / 'vprofile.py'), str(p_trap), '--check', '--double-jump'],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(proc_dj.returncode, 0, msg=proc_dj.stderr)
            self.assertIn('TRAP:', proc_dj.stdout)

    def test_q2_race_mode_refused_with_clear_message(self):
        world_brushes = _room_shell(0, 0, 0, 256, 256, 192)
        ents = [
            {'classname': 'worldspawn'},
            {'classname': 'info_player_start', 'origin': '64 128 24'},
            {'classname': 'info_player_deathmatch', 'origin': '192 128 24'},
        ]
        with tempfile.TemporaryDirectory() as td:
            for label, qbism in (('ibsp38', False), ('qbsp38', True)):
                p = _write_q2_bsp(td, f'race_{label}.bsp', world_brushes, ents, qbism=qbism)
                with self.subTest(fmt=label):
                    with self.assertRaises(NotImplementedError) as ctx_p:
                        vprofile.profile(str(p), mode='race', map_json=False)
                    self.assertIn('--mode race', str(ctx_p.exception))
                    self.assertIn('BSP38', str(ctx_p.exception))

                    with self.assertRaises(NotImplementedError) as ctx_g:
                        vprofile.build_floor_graph(str(p), exclusive_tele=True)
                    self.assertIn('BSP38', str(ctx_g.exception))

            p_cli = Path(td) / 'race_ibsp38.bsp'
            proc = subprocess.run(
                [sys.executable, str(QMAP_DIR / 'vprofile.py'), str(p_cli), '--check', '--mode', 'race'],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(proc.returncode, 2, msg=f'stdout={proc.stdout!r}\nstderr={proc.stderr!r}')
            self.assertIn('--mode race', proc.stderr)
            self.assertIn('BSP38', proc.stderr)
            self.assertNotIn('Traceback', proc.stderr)

    def test_q2_sp_mode_refused_with_clear_message(self):
        world_brushes = _room_shell(0, 0, 0, 256, 256, 192)
        ents = [
            {'classname': 'worldspawn'},
            {'classname': 'info_player_start', 'origin': '64 128 24'},
            {'classname': 'info_player_deathmatch', 'origin': '192 128 24'},
        ]
        with tempfile.TemporaryDirectory() as td:
            for label, qbism in (('ibsp38', False), ('qbsp38', True)):
                p = _write_q2_bsp(td, f'sp_{label}.bsp', world_brushes, ents, qbism=qbism)
                with self.subTest(fmt=label):
                    with self.assertRaises(NotImplementedError) as ctx_p:
                        vprofile.profile(str(p), mode='sp', map_json=False)
                    self.assertIn('--mode sp', str(ctx_p.exception))
                    self.assertIn('BSP38', str(ctx_p.exception))

                    with self.assertRaises(NotImplementedError) as ctx_g:
                        vprofile.build_floor_graph(str(p), gated_tele=True)
                    self.assertIn('BSP38', str(ctx_g.exception))

                    with self.assertRaises(NotImplementedError) as ctx_d:
                        vprofile.build_floor_graph(str(p), allow_spawn_drop=True)
                    self.assertIn('BSP38', str(ctx_d.exception))

                    vb = vprofile.BSP(str(p))
                    self.assertEqual(vprofile._check_monsters_solid(vb, vb.tracer.headnodes, None, vb.tracer.headnodes), ([], 0))

            p_cli = Path(td) / 'sp_ibsp38.bsp'
            proc = subprocess.run(
                [sys.executable, str(QMAP_DIR / 'vprofile.py'), str(p_cli), '--check', '--mode', 'sp'],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(proc.returncode, 2, msg=f'stdout={proc.stdout!r}\nstderr={proc.stderr!r}')
            self.assertIn('--mode sp', proc.stderr)
            self.assertIn('BSP38', proc.stderr)
            self.assertNotIn('Traceback', proc.stderr)

    def test_q2_deep_horizontal_dropoff_under_lintel_and_blocked_cases(self):
        # Room x in [0, 512], y in [0, 192], z in [-320, 128]:
        # - Upper balcony x in [0, 128], floor z=0 (spawn at (64, 96, 24))
        # - Lava-bottomed pit x in [128, 240], floor z=-320 (prevents walking across pit bottom)
        # - Lower recessed alcove x in [240, 384], floor z=-256 (drop=256u, h=112u from x=120 to x=232/248)
        #   under an overhanging lintel ceiling x in [240, 384], z in [-128, 128] (q2dm8 BA/MH/PSHIELD geometry).
        #   Also place an enclosed, unreachable stacked floor at z=-112 above the lintel (x in [256, 384])
        #   behind a solid front wall x in [240, 256], z in [-128, 128] to verify multi-floor column scanning.
        def _alcove_nodes(G, x_min=224.0, z_target=-256.0):
            return [
                n for n, (i, j, f) in enumerate(G['nodes'])
                if G['cxy'](i, j)[0] >= x_min and abs(f - z_target) < 2.0
            ]

        base_brushes = _room_shell(0, 0, -320, 512, 192, 128) + [
            _solid(0, 0, -320, 128, 192, 0),                            # upper balcony
            _solid(128, 0, -320, 240, 192, -304, trace.CONTENTS_LAVA),  # lava pit bottom
            _solid(240, 0, -320, 384, 192, -256),                       # lower alcove floor
            _solid(384, 0, -320, 512, 192, 128),                        # back wall sealing east end
            # Lintel ceiling over lower alcove + enclosed stacked room above z=-112
            _solid(240, 0, -128, 384, 192, -112),                       # lintel slab
            _solid(240, 0, -112, 256, 192, 128),                        # solid front wall sealing stacked room
        ]
        ents = [
            {'classname': 'worldspawn'},
            {'classname': 'info_player_deathmatch', 'origin': '64 96 24'},
            {'classname': 'item_armor_body', 'origin': '312 96 -240'},
            {'classname': 'item_health_mega', 'origin': '312 96 -240'},
            {'classname': 'item_power_shield', 'origin': '312 96 -240'},
        ]
        with tempfile.TemporaryDirectory() as td:
            # 1) Valid drop-in under overhanging -128 lintel (with stacked room above it)
            p_ok = _write_q2_bsp(td, 'drop_ok.bsp', base_brushes, ents)
            G_ok = vprofile.build_floor_graph(str(p_ok))
            alc_ok = _alcove_nodes(G_ok)
            self.assertTrue(alc_ok, 'Expected scanned floor nodes inside lower alcove')
            self.assertTrue(
                any(G_ok['R'][n] for n in alc_ok),
                'Deep horizontal drop-off under -128 lintel must reach lower z=-256 alcove',
            )
            # Confirm stacked upper room behind solid wall remains unreachable
            upper_enc = [
                n for n, (i, j, f) in enumerate(G_ok['nodes'])
                if G_ok['cxy'](i, j)[0] >= 256.0 and abs(f - (-112.0)) < 2.0
            ]
            self.assertTrue(upper_enc, 'Expected scanned floor in enclosed upper room')
            self.assertFalse(
                any(G_ok['R'][n] for n in upper_enc),
                'Solid front wall must keep stacked upper room unreachable',
            )
            # Confirm edge kind is 'drop' and cost reflects fall time >= max_speed * sqrt(2*256/800)
            drop_edges = [
                (u, v, c, k) for u, el in G_ok['adj'].items()
                if G_ok['nodes'][u][2] > -10.0
                for v, c, k in el
                if v in alc_ok
            ]
            self.assertTrue(drop_edges)
            self.assertTrue(all(k == 'drop' for _, _, _, k in drop_edges))
            min_fall_cost = games.Q2.max_speed * (2.0 * 256.0 / games.Q2.gravity) ** 0.5
            self.assertTrue(all(c >= min_fall_cost - 1.0 for _, _, c, _ in drop_edges))
            res_ok = vprofile.profile(str(p_ok), map_json=False)
            self.assertEqual(res_ok['_check']['items_unreached'], [])

            # 2a) Blocked by overly low lintel clipping descending arc (extends to x=208, bottom z=-160)
            p_lintel = _write_q2_bsp(
                td, 'drop_low_lintel.bsp',
                base_brushes + [_solid(208, 0, -160, 240, 192, 128)],
                ents,
            )
            G_lintel = vprofile.build_floor_graph(str(p_lintel))
            self.assertFalse(
                any(G_lintel['R'][n] for n in _alcove_nodes(G_lintel)),
                'Low overhanging lintel clipping the descending parabola must block the drop-off',
            )

            # 2b) Parabola vs straight-line discriminator: overhang bottom at z=-56 clears a straight
            #     line from rim (x_off=136, z=0) to alcove (x=232, z=-256) by >30u, but clips the
            #     higher v_z0=0 parabola f - u^2 * drop (head reaches z=-31 at x=192).
            p_parab = _write_q2_bsp(
                td, 'drop_parabola_lintel.bsp',
                base_brushes + [_solid(208, 0, -56, 240, 192, 128)],
                ents,
            )
            G_parab = vprofile.build_floor_graph(str(p_parab))
            self.assertTrue(_alcove_nodes(G_parab))
            self.assertFalse(
                any(G_parab['R'][n] for n in _alcove_nodes(G_parab)),
                'Overhang clearing a straight line but clipping the v_z0=0 parabola must block',
            )

            # 2c) Blocked by thin 8u mid-shaft vertical wall (verifies swept box trace vs discrete sampling)
            p_wall = _write_q2_bsp(
                td, 'drop_thin_wall.bsp',
                base_brushes + [_solid(176, 0, -320, 184, 192, 128)],
                ents,
            )
            G_wall = vprofile.build_floor_graph(str(p_wall))
            self.assertFalse(
                any(G_wall['R'][n] for n in _alcove_nodes(G_wall)),
                'Thin 8u mid-shaft wall must block the swept descending drop arc',
            )

            # 2d) Blocked by suspended mid-air lava volume in shaft above a dry lower alcove
            p_mid_lava = _write_q2_bsp(
                td, 'drop_mid_lava.bsp',
                base_brushes + [_solid(160, 0, -128, 224, 192, -32, trace.CONTENTS_LAVA)],
                ents,
            )
            G_mid_lava = vprofile.build_floor_graph(str(p_mid_lava))
            self.assertTrue(_alcove_nodes(G_mid_lava))
            self.assertFalse(
                any(G_mid_lava['R'][n] for n in _alcove_nodes(G_mid_lava)),
                'Suspended mid-air lava in drop shaft must block drop onto dry alcove',
            )

            # 3) Over-wide horizontal gap beyond drop physics (drop=256u, pit x=128..384 => h>=256u > 208u)
            wide_brushes = _room_shell(0, 0, -320, 512, 192, 128) + [
                _solid(0, 0, -320, 128, 192, 0),
                _solid(128, 0, -320, 384, 192, -304, trace.CONTENTS_LAVA),
                _solid(384, 0, -320, 512, 192, -256),
            ]
            p_wide = _write_q2_bsp(td, 'drop_too_wide.bsp', wide_brushes, [
                {'classname': 'worldspawn'},
                {'classname': 'info_player_deathmatch', 'origin': '64 96 24'},
            ])
            G_wide = vprofile.build_floor_graph(str(p_wide))
            wide_alc = _alcove_nodes(G_wide, x_min=384.0, z_target=-256.0)
            self.assertTrue(wide_alc)
            self.assertFalse(
                any(G_wide['R'][n] for n in wide_alc),
                'Over-wide horizontal gap exceeding run-off drop physics must remain unreachable',
            )

            # 4) Vertical drop exceeding ARENA_DROP_MAX (576u > 512u fall-damage cap),
            #    kept within build_synthetic_q2_world's [-512, 512] coordinate box.
            deep_brushes = _room_shell(0, 0, -384, 512, 192, 384) + [
                _solid(0, 0, -384, 128, 192, 256),
                _solid(128, 0, -384, 240, 192, -368, trace.CONTENTS_LAVA),
                _solid(240, 0, -384, 384, 192, -320),
                _solid(384, 0, -384, 512, 192, 384),
            ]
            p_deep = _write_q2_bsp(td, 'drop_too_deep.bsp', deep_brushes, [
                {'classname': 'worldspawn'},
                {'classname': 'info_player_deathmatch', 'origin': '64 96 280'},
            ])
            G_deep = vprofile.build_floor_graph(str(p_deep))
            deep_alc = _alcove_nodes(G_deep, x_min=224.0, z_target=-320.0)
            self.assertTrue(deep_alc)
            self.assertFalse(
                any(G_deep['R'][n] for n in deep_alc),
                'Drop exceeding ARENA_DROP_MAX (512u) must not create a horizontal drop-off edge',
            )

            # 5) Q2 trigger_hurt semantics along the drop shaft:
            # 5a) Instant-lethal trigger_hurt (dmg=200) blocks the drop-off
            p_hurt = _write_q2_bsp(
                td, 'drop_lethal_hurt.bsp',
                base_brushes,
                ents + [{'classname': 'trigger_hurt', 'model': '*1', 'dmg': '200'}],
                submodels=[[_solid(160, 0, -192, 224, 192, -64)]],
            )
            G_hurt = vprofile.build_floor_graph(str(p_hurt))
            self.assertFalse(
                any(G_hurt['R'][n] for n in _alcove_nodes(G_hurt)),
                'Lethal trigger_hurt in drop shaft must block horizontal drop-off edge',
            )

            # 5b) Sub-100 dmg=50 at default 0.1s Q2 hurt_touch rate across shaft deals >= 2 ticks (>= 100 HP) -> blocks
            p_hurt_rep = _write_q2_bsp(
                td, 'drop_hurt_repeat_50.bsp',
                base_brushes,
                ents + [{'classname': 'trigger_hurt', 'model': '*1', 'dmg': '50'}],
                submodels=[[_solid(160, 0, -192, 224, 192, -64)]],
            )
            G_hurt_rep = vprofile.build_floor_graph(str(p_hurt_rep))
            self.assertFalse(
                any(G_hurt_rep['R'][n] for n in _alcove_nodes(G_hurt_rep)),
                'Q2 dmg=50 trigger_hurt without SLOW repeats every 0.1s and must block a shaft fall',
            )

            # 5c) Same dmg=50 trigger_hurt with SLOW (spawnflags=16, 1.0s interval) hits once (50 HP < 100) -> allows
            p_hurt_slow = _write_q2_bsp(
                td, 'drop_hurt_slow_50.bsp',
                base_brushes,
                ents + [{'classname': 'trigger_hurt', 'model': '*1', 'dmg': '50', 'spawnflags': '16'}],
                submodels=[[_solid(160, 0, -192, 224, 192, -64)]],
            )
            G_hurt_slow = vprofile.build_floor_graph(str(p_hurt_slow))
            self.assertTrue(
                any(G_hurt_slow['R'][n] for n in _alcove_nodes(G_hurt_slow)),
                'Q2 dmg=50 trigger_hurt with SLOW (1.0s interval) deals only 50 HP on a 0.8s drop and must allow',
            )

            # 5d) START_OFF (spawnflags=1) trigger_hurt is SOLID_NOT at spawn -> allows
            p_hurt_off = _write_q2_bsp(
                td, 'drop_hurt_start_off.bsp',
                base_brushes,
                ents + [{'classname': 'trigger_hurt', 'model': '*1', 'dmg': '200', 'spawnflags': '1'}],
                submodels=[[_solid(160, 0, -192, 224, 192, -64)]],
            )
            G_hurt_off = vprofile.build_floor_graph(str(p_hurt_off))
            self.assertTrue(
                any(G_hurt_off['R'][n] for n in _alcove_nodes(G_hurt_off)),
                'Q2 START_OFF (spawnflags=1) trigger_hurt is inactive at spawn and must not block',
            )

            # 5e) NOT_DEATHMATCH (spawnflags=2048) trigger_hurt does not spawn in DM/arena -> allows
            p_hurt_nodm = _write_q2_bsp(
                td, 'drop_hurt_nodm.bsp',
                base_brushes,
                ents + [{'classname': 'trigger_hurt', 'model': '*1', 'dmg': '200', 'spawnflags': '2048'}],
                submodels=[[_solid(160, 0, -192, 224, 192, -64)]],
            )
            G_hurt_nodm = vprofile.build_floor_graph(str(p_hurt_nodm))
            self.assertTrue(
                any(G_hurt_nodm['R'][n] for n in _alcove_nodes(G_hurt_nodm)),
                'NOT_DEATHMATCH (spawnflags=2048) trigger_hurt must not block in arena mode',
            )

            # 5f) Rim-step dwell carry-over: dmg=50 trigger_hurt straddling the rim step
            #     (x in [128, 144], z in [0, 64] -> expanded x in [112, 160]) covers the rim
            #     step from x=136.125 to x_off=152.125 (~0.053-0.075s < 0.1s, 1 tick) and only
            #     7.875u of the descending arc (~0.066-0.079s < 0.1s into x in [240, 272]),
            #     but combined dwell (~0.119-0.154s >= 0.1s) deals 2 ticks (100 HP) -> blocks.
            rim_alcove_brushes = base_brushes + [_solid(272, 0, -320, 384, 192, 128)]
            p_hurt_rim = _write_q2_bsp(
                td, 'drop_hurt_rim_carryover.bsp',
                rim_alcove_brushes,
                ents + [{'classname': 'trigger_hurt', 'model': '*1', 'dmg': '50'}],
                submodels=[[_solid(128, 0, 0, 144, 192, 64)]],
            )
            G_hurt_rim = vprofile.build_floor_graph(str(p_hurt_rim))
            self.assertTrue(_alcove_nodes(G_hurt_rim))
            self.assertFalse(
                any(G_hurt_rim['R'][n] for n in _alcove_nodes(G_hurt_rim)),
                'Rim-step dwell carry-over into descending arc must push dmg=50 trigger_hurt over 0.1s (100 HP)',
            )

    def test_q2_mask_solid_point_probes_handle_non_splitting_window_leaves(self):
        # Verify S0 in build_floor_graph() (both single-headnode and multi-submodel func_wall,
        # IBSP:38 and QBSP:38), _check_diag_ramps(), and _check_items_solid_q2() thin_floor
        # probes test exact brush containment against MASK_SOLID + CONTENTS_SOLID void check
        # rather than leaf-level point_contents & MASK_SOLID.
        win_brush = {
            'mins': (176.0, 176.0, 0.0),
            'maxs': (240.0, 240.0, 128.0),
            'contents': trace.CONTENTS_WINDOW | trace.CONTENTS_DETAIL,
            'texinfo': -1,
            'non_splitting': True,
        }
        clip_brush = {
            'mins': (16.0, 176.0, 0.0),
            'maxs': (64.0, 240.0, 128.0),
            'contents': trace.CONTENTS_PLAYERCLIP | trace.CONTENTS_DETAIL,
            'texinfo': -1,
            'non_splitting': True,
        }
        void_box = ((-16.0, -16.0, -16.0), (272.0, 272.0, 144.0))

        with tempfile.TemporaryDirectory() as td:
            # 1) Direct S0 point checks on IBSP:38 and QBSP:38 (single-headnode and func_wall)
            for qbism, tag in ((False, 'ibsp38'), (True, 'qbsp38')):
                p_world = _write_q2_bsp(
                    td, f'window_leaf_{tag}.bsp',
                    _room_shell(0, 0, 0, 256, 256, 128) + [win_brush, clip_brush],
                    [
                        {'classname': 'worldspawn'},
                        {'classname': 'info_player_start', 'origin': '64 64 24'},
                    ],
                    void_outside=void_box,
                    qbism=qbism,
                )
                tr = trace.BSPTracer.from_bsp(str(p_world))
                # Confirm the open leaf itself carries CONTENTS_WINDOW (without CONTENTS_SOLID)
                open_pc = tr.point_contents((96.0, 96.0, 48.0))
                self.assertTrue(open_pc & trace.CONTENTS_WINDOW)
                self.assertFalse(open_pc & trace.CONTENTS_SOLID)
                self.assertEqual(tr.point_contents((96.0, 96.0, 160.0)), trace.CONTENTS_SOLID)

                G = vprofile.build_floor_graph(str(p_world))
                S0 = G['S0']
                self.assertFalse(S0(96.0, 96.0, 48.0), f'{tag}: open point outside window brush must be non-solid')
                self.assertTrue(S0(208.0, 208.0, 48.0), f'{tag}: point inside CONTENTS_WINDOW brush must be solid')
                self.assertTrue(S0(-8.0, 96.0, 48.0), f'{tag}: point inside CONTENTS_SOLID wall must be solid')
                self.assertTrue(S0(96.0, 96.0, -8.0), f'{tag}: point inside CONTENTS_SOLID floor must be solid')
                self.assertTrue(S0(96.0, 96.0, 160.0), f'{tag}: point in brush-free CONTENTS_SOLID void leaf 0 must be solid')
                self.assertFalse(S0(40.0, 208.0, 48.0), f'{tag}: point inside PLAYERCLIP must be non-solid for MASK_SOLID')
                self.assertTrue(G['S1'](40.0, 208.0, 48.0), f'{tag}: S1 (MASK_PLAYERSOLID) must still see PLAYERCLIP')

            # 1b) Multi-headnode path: static func_wall submodel with CONTENTS_WINDOW brush
            p_sub = _write_q2_bsp(
                td, 'window_leaf_funcwall.bsp',
                _room_shell(0, 0, 0, 256, 256, 128) + [win_brush],
                [
                    {'classname': 'worldspawn'},
                    {'classname': 'info_player_start', 'origin': '64 64 24'},
                    {'classname': 'func_wall', 'model': '*1'},
                ],
                submodels=[[_solid(112, 16, 0, 144, 64, 128, trace.CONTENTS_WINDOW)]],
                void_outside=void_box,
            )
            G_sub = vprofile.build_floor_graph(str(p_sub))
            self.assertGreater(len(G_sub['roots0']), 1)
            self.assertFalse(G_sub['S0'](96.0, 96.0, 48.0), 'Open point outside window & func_wall must be non-solid')
            self.assertTrue(G_sub['S0'](128.0, 40.0, 48.0), 'Point inside func_wall CONTENTS_WINDOW submodel must be solid')
            self.assertTrue(G_sub['S0'](208.0, 208.0, 48.0), 'Point inside world CONTENTS_WINDOW brush must be solid')
            self.assertTrue(G_sub['S0'](96.0, 96.0, 160.0), 'Exterior void leaf 0 must remain solid in multi-headnode path')

            # 2) End-to-end _check_diag_ramps() in a CONTENTS_WINDOW-tagged open leaf:
            #    Lower deck z=0 (x in [0, 128]), stepped ramp x in [128, 224] (3 steps of 16u up to z=48),
            #    upper deck z=48 (x in [224, 384]), non-splitting CONTENTS_WINDOW glass off to the side
            #    (y in [224, 272]). Leaf-level MASK_SOLID falsely flagged headroom blocked on the clear ramp.
            ramp_brushes = _room_shell(0, 0, 0, 384, 288, 192) + [
                _solid(128, 48, 0, 160, 176, 16),
                _solid(160, 48, 0, 192, 176, 32),
                _solid(192, 48, 0, 224, 176, 48),
                _solid(224, 0, 0, 384, 288, 48),
                {
                    'mins': (16.0, 96.0, 0.0),
                    'maxs': (40.0, 128.0, 192.0),
                    'contents': trace.CONTENTS_WINDOW | trace.CONTENTS_DETAIL,
                    'texinfo': -1,
                    'non_splitting': True,
                },
                {
                    'mins': (344.0, 96.0, 48.0),
                    'maxs': (368.0, 128.0, 192.0),
                    'contents': trace.CONTENTS_WINDOW | trace.CONTENTS_DETAIL,
                    'texinfo': -1,
                    'non_splitting': True,
                },
            ]
            ramp_ents = [
                {'classname': 'worldspawn'},
                {'classname': 'info_player_deathmatch', 'origin': '64 112 24'},
                {'classname': 'info_player_deathmatch', 'origin': '304 112 72'},
            ]
            diag_entry = [[128, 112, 224, 112, 128, 0, 48, 0, None]]
            p_ramp_ok = _write_q2_bsp(td, 'window_ramp_ok.bsp', ramp_brushes, ramp_ents)
            G_ramp_ok = vprofile.build_floor_graph(str(p_ramp_ok))
            # Confirm both foot and head ramp headroom probe points sit in CONTENTS_WINDOW-tagged open leaves
            self.assertTrue(
                G_ramp_ok['bsp'].tracer.point_contents((124.0, 112.0, 38.0)) & trace.CONTENTS_WINDOW
            )
            self.assertTrue(
                G_ramp_ok['bsp'].tracer.point_contents((228.0, 112.0, 86.0)) & trace.CONTENTS_WINDOW
            )
            issues_ok, checked_ok = vprofile._check_diag_ramps(G_ramp_ok, diag_entry)
            self.assertEqual(checked_ok, 1)
            self.assertEqual(issues_ok, [], f'Clear ramp in CONTENTS_WINDOW-tagged leaf must not false-flag: {issues_ok}')

            # Same leaf, but add a genuine low CONTENTS_WINDOW pane blocking ramp headroom at the head edge
            low_win = {
                'mins': (208.0, 48.0, 64.0),
                'maxs': (248.0, 176.0, 192.0),
                'contents': trace.CONTENTS_WINDOW | trace.CONTENTS_DETAIL,
                'texinfo': -1,
                'non_splitting': True,
            }
            p_ramp_blk = _write_q2_bsp(td, 'window_ramp_blocked.bsp', ramp_brushes + [low_win], ramp_ents)
            G_ramp_blk = vprofile.build_floor_graph(str(p_ramp_blk))
            issues_blk, checked_blk = vprofile._check_diag_ramps(G_ramp_blk, diag_entry)
            self.assertEqual(checked_blk, 1)
            self.assertEqual(len(issues_blk), 1, f'Expected 1 blocked-head issue, got {issues_blk}')
            blk_reason = issues_blk[0]['reason']
            self.assertIn('head blocked at z=48', blk_reason)
            self.assertNotIn('foot blocked', blk_reason)

            # Same leaf, but pull the upper deck back 32u (x=256) so the ramp head edge (x=224..228)
            # overhangs a 48u open gap inside the CONTENTS_WINDOW-tagged leaf -> must flag gap, not
            # falsely treat the window-tagged open air as floor support.
            gap_brushes = _room_shell(0, 0, 0, 384, 288, 192) + [
                _solid(128, 48, 0, 160, 176, 16),
                _solid(160, 48, 0, 192, 176, 32),
                _solid(192, 48, 0, 224, 176, 48),
                _solid(256, 0, 0, 384, 288, 48),
                {
                    'mins': (16.0, 96.0, 0.0),
                    'maxs': (40.0, 128.0, 192.0),
                    'contents': trace.CONTENTS_WINDOW | trace.CONTENTS_DETAIL,
                    'texinfo': -1,
                    'non_splitting': True,
                },
                {
                    'mins': (240.0, 96.0, 0.0),
                    'maxs': (252.0, 128.0, 192.0),
                    'contents': trace.CONTENTS_WINDOW | trace.CONTENTS_DETAIL,
                    'texinfo': -1,
                    'non_splitting': True,
                },
            ]
            p_ramp_gap = _write_q2_bsp(td, 'window_ramp_gap.bsp', gap_brushes, ramp_ents)
            G_ramp_gap = vprofile.build_floor_graph(str(p_ramp_gap))
            self.assertTrue(
                G_ramp_gap['bsp'].tracer.point_contents((228.0, 112.0, 46.0)) & trace.CONTENTS_WINDOW
            )
            issues_gap, checked_gap = vprofile._check_diag_ramps(G_ramp_gap, diag_entry)
            self.assertEqual(checked_gap, 1)
            self.assertEqual(len(issues_gap), 1, f'Expected 1 unsupported-gap issue, got {issues_gap}')
            gap_reason = issues_gap[0]['reason']
            self.assertIn('head unsupported/gap at z=48', gap_reason)
            self.assertNotIn('blocked', gap_reason)

            # Isolated missed-gap case: 16u trench (x in [224, 240]) where headroom probes above z=48
            # and foot probes sit in clean leaves, while ONLY the below-deck support probes (z < 48)
            # sit in a CONTENTS_WINDOW-tagged open leaf. Leaf-level MASK_SOLID passed headroom,
            # falsely treated window-tagged pit air as floor support, and missed the gap completely ([]).
            missed_gap_brushes = _room_shell(0, 0, 0, 384, 288, 192) + [
                _solid(128, 48, 0, 160, 176, 16),
                _solid(160, 48, 0, 192, 176, 32),
                _solid(192, 48, 0, 224, 176, 48),
                _solid(240, 0, 0, 384, 288, 48),
                {
                    'mins': (236.0, 48.0, 0.0),
                    'maxs': (239.0, 176.0, 44.0),
                    'contents': trace.CONTENTS_WINDOW | trace.CONTENTS_DETAIL,
                    'texinfo': -1,
                    'non_splitting': True,
                },
            ]
            p_ramp_missed = _write_q2_bsp(td, 'window_ramp_missed_gap.bsp', missed_gap_brushes, ramp_ents)
            G_ramp_missed = vprofile.build_floor_graph(str(p_ramp_missed))
            tr_missed = G_ramp_missed['bsp'].tracer
            self.assertFalse(tr_missed.point_contents((230.0, 112.0, 68.0)) & trace.CONTENTS_WINDOW)
            self.assertFalse(tr_missed.point_contents((230.0, 112.0, 102.0)) & trace.CONTENTS_WINDOW)
            self.assertFalse(tr_missed.point_contents((122.0, 112.0, 20.0)) & trace.CONTENTS_WINDOW)
            for sup_z in (46.0, 30.0):
                sup_pc = tr_missed.point_contents((230.0, 112.0, sup_z))
                self.assertTrue(sup_pc & trace.CONTENTS_WINDOW)
                self.assertFalse(sup_pc & trace.CONTENTS_SOLID)
            issues_missed, checked_missed = vprofile._check_diag_ramps(G_ramp_missed, diag_entry)
            self.assertEqual(checked_missed, 1)
            self.assertEqual(len(issues_missed), 1, f'Expected 1 isolated unsupported-gap issue, got {issues_missed}')
            missed_reason = issues_missed[0]['reason']
            self.assertIn('head unsupported/gap at z=48', missed_reason)
            self.assertNotIn('blocked', missed_reason)

            # 3) End-to-end _check_items_solid_q2() thin_floor probe in a CONTENTS_WINDOW-tagged leaf:
            #    Pickup at x=81.5 has pickup box [66.5..96.5], catching the 0.5u lip of ledge x in [96, 160]
            #    at z=32 while all 9 floor_z-2 probes at x in {67.5, 81.5, 95.5} sit in open air (< 96).
            #    Leaf-level MASK_SOLID previously suppressed the legitimate thin_floor note!
            thin_brushes = _room_shell(0, 0, 0, 256, 256, 128) + [
                _solid(96, 0, 0, 160, 128, 32),
                {
                    'mins': (16.0, 48.0, 0.0),
                    'maxs': (40.0, 80.0, 32.0),
                    'contents': trace.CONTENTS_WINDOW | trace.CONTENTS_DETAIL,
                    'texinfo': -1,
                    'non_splitting': True,
                },
                # Also a solid glass slab floor to verify resting squarely on CONTENTS_WINDOW is NOT thin_floor
                {
                    'mins': (16.0, 144.0, 0.0),
                    'maxs': (96.0, 224.0, 32.0),
                    'contents': trace.CONTENTS_WINDOW | trace.CONTENTS_DETAIL,
                    'texinfo': -1,
                    'non_splitting': True,
                },
            ]
            thin_ents = [
                {'classname': 'worldspawn'},
                {'classname': 'info_player_deathmatch', 'origin': '48 64 24'},
                {'classname': 'item_health', 'origin': '81.5 64 48'},          # 0.5u lip -> thin_floor!
                {'classname': 'weapon_railgun', 'origin': '128 64 48'},        # squarely on solid ledge -> clean
                {'classname': 'item_armor_combat', 'origin': '56 184 48'},     # squarely on window slab -> clean
            ]
            p_thin = _write_q2_bsp(td, 'window_thin_floor.bsp', thin_brushes, thin_ents)
            B_thin = vprofile.BSP(str(p_thin))
            # Confirm open-air probe under the perched item carries CONTENTS_WINDOW in leaf_contents
            self.assertTrue(B_thin.tracer.point_contents((81.5, 64.0, 30.0)) & trace.CONTENTS_WINDOW)
            issues_it, notes_it = vprofile._check_items_solid_q2(B_thin)
            self.assertEqual(issues_it, [], issues_it)
            thin_cls = [n['classname'] for n in notes_it if n.get('thin_floor')]
            self.assertEqual(
                thin_cls, ['item_health'],
                f'Expected thin_floor note on perched item_health (not on solid/window-supported items), got {notes_it}',
            )

    def test_q2_drop_does_not_penetrate_hazard_floor_slab(self):
        # Verify adjacent 1-cell drops and running gap landings in Q2 BSP38 (IBSP:38 & QBSP:38)
        # cannot pass through the solid slab underneath an excluded CONTENTS_LAVA or CONTENTS_SLIME
        # floor into a stacked dry room below, while normal drops, drops onto dry bridges over lava,
        # drops inside a lower room under an overhead lava pool, and gap jumps over lava still work.
        def _nodes_in(G, x0, x1, z_target):
            return [
                n for n, (i, j, f) in enumerate(G['nodes'])
                if x0 <= G['cxy'](i, j)[0] <= x1 and abs(f - z_target) < 2.0
            ]

        ents_128 = [
            {'classname': 'worldspawn'},
            {'classname': 'info_player_deathmatch', 'origin': '48 64 152'},
        ]

        with tempfile.TemporaryDirectory() as td:
            # 1) Stacked dry room (z=0..80) directly beneath lava (IBSP:38 & QBSP:38) and slime (IBSP:38)
            #    pools (solid pool floor slab z=80..96, liquid z=96..120), adjacent to dry rim z=128.
            for contents, qbism, tag in (
                (trace.CONTENTS_LAVA, False, 'lava_ibsp38'),
                (trace.CONTENTS_LAVA, True, 'lava_qbsp38'),
                (trace.CONTENTS_SLIME, False, 'slime_ibsp38'),
            ):
                brushes = _room_shell(0, 0, 0, 256, 128, 256) + [
                    _solid(0, 0, 0, 112, 128, 128),          # west rim floor at z=128
                    _solid(112, 0, 80, 256, 128, 96),        # solid slab beneath hazard pool
                    _solid(112, 0, 96, 256, 128, 120, contents),
                ]
                p_blk = _write_q2_bsp(td, f'q2_drop_{tag}.bsp', brushes, ents_128, qbism=qbism)
                G_blk = vprofile.build_floor_graph(str(p_blk))
                lower = _nodes_in(G_blk, 0, 256, 0.0)
                upper = _nodes_in(G_blk, 0, 256, 128.0)
                self.assertTrue(lower, f'{tag}: expected scanned lower dry room nodes')
                self.assertTrue(any(G_blk['R'][n] for n in upper), f'{tag}: upper rim must be reachable')
                lower_set = set(lower)
                cross = [
                    (u, v, k) for u in upper for v, _c, k in G_blk['adj'][u] if v in lower_set
                ]
                self.assertEqual(
                    cross, [],
                    f'{tag}: no edge may penetrate solid hazard pool floor into lower room: {cross}',
                )
                self.assertFalse(
                    any(G_blk['R'][n] for n in lower),
                    f'{tag}: enclosed dry room beneath hazard pool must stay unreachable',
                )

            # 1b) Flush lava pool (pool floor hf == rim f == 128, slab z=112..128) above a lower dry
            #     room extending beneath the rim slab so column x=120 has both the lower dry floor
            #     (z=0) and the flush lava floor (z=128) adjacent to the rim node at x=104.
            flush_brushes = _room_shell(0, 0, 0, 256, 128, 256) + [
                _solid(0, 0, 112, 112, 128, 128),
                _solid(112, 0, 112, 256, 128, 128),
                _solid(112, 0, 128, 256, 128, 144, trace.CONTENTS_LAVA),
            ]
            p_flush = _write_q2_bsp(td, 'q2_drop_flush_lava.bsp', flush_brushes, ents_128)
            G_flush = vprofile.build_floor_graph(str(p_flush))
            lower_fl = _nodes_in(G_flush, 120, 248, 0.0)
            self.assertTrue(lower_fl)
            self.assertFalse(
                any(G_flush['R'][n] for n in lower_fl),
                'Flush Q2 lava pool slab (hf == f) must block drop into lower dry room',
            )

            # 1c) Deep flush lava pool (pool bottom 8u and 48u below rim z=128, lava surface at
            #     z=144 above rim feet probe, solid pool bottom slab above a closed lower dry room
            #     at z=0). On the lip column x=120, S0(120, y, 126) is still in lava, so a single
            #     probe 2u below hf would miss the deeper bottom slab and allow phantom drops into
            #     the room below.
            for depth, slab_h in ((8, 2), (48, 16)):
                bot_z = 128 - depth
                deep_brushes = _room_shell(0, 0, 0, 256, 128, 256) + [
                    _solid(0, 0, 112, 112, 128, 128),
                    _solid(112, 0, bot_z - slab_h, 256, 128, bot_z),
                    _solid(112, 0, bot_z, 256, 128, 144, trace.CONTENTS_LAVA),
                ]
                p_deep_haz = _write_q2_bsp(td, f'q2_drop_deep_flush_lava_{depth}.bsp', deep_brushes, ents_128)
                G_dh = vprofile.build_floor_graph(str(p_deep_haz))
                lower_dh = _nodes_in(G_dh, 0, 256, 0.0)
                self.assertTrue(lower_dh, f'depth={depth}: expected scanned lower dry room nodes')
                self.assertFalse(
                    any(G_dh['R'][n] for n in lower_dh),
                    f'Deep flush Q2 lava pool (depth={depth}u, slab={slab_h}u) must block drop into lower dry room',
                )

            # 2) Shallow lava trough (f=64, 64u wide x in [96, 160], slab z=60..64, lava z=64..72)
            #    above lower dry room (z=0..60, f - F[m] == 64 <= drop_lo) with far dry ledge at x>=160:
            #    neither 1-cell drop nor s=2 gap landing may enter lower room, while jumping over the
            #    lava trough onto the far dry ledge must still succeed.
            gap_brushes = _room_shell(0, 0, 0, 288, 128, 256) + [
                _solid(0, 0, 0, 96, 128, 64),
                _solid(96, 0, 60, 160, 128, 64),
                _solid(160, 0, 0, 288, 128, 64),
                _solid(96, 0, 64, 160, 128, 72, trace.CONTENTS_LAVA),
            ]
            gap_ents = [
                {'classname': 'worldspawn'},
                {'classname': 'info_player_deathmatch', 'origin': '48 64 88'},
            ]
            p_gap = _write_q2_bsp(td, 'q2_gap_over_lava.bsp', gap_brushes, gap_ents)
            G_gap = vprofile.build_floor_graph(str(p_gap))
            lower_gap = _nodes_in(G_gap, 104, 152, 0.0)
            far_gap = _nodes_in(G_gap, 168, 280, 64.0)
            self.assertTrue(lower_gap, 'Expected scanned lower dry room under 64u Q2 lava trough')
            self.assertTrue(far_gap, 'Expected scanned far dry ledge across Q2 lava trough')
            self.assertFalse(
                any(G_gap['R'][n] for n in lower_gap),
                'Neither drop nor gap landing may penetrate shallow Q2 lava trough floor into room below',
            )
            self.assertTrue(
                any(G_gap['R'][n] for n in far_gap),
                'Gap jump over Q2 lava trough onto far dry ledge must still succeed',
            )

            # 3a) Positive control: normal open drop (no hazard slab) reaches lower floor via 'drop'
            open_brushes = _room_shell(0, 0, 0, 256, 128, 256) + [
                _solid(0, 0, 0, 112, 128, 128),
            ]
            p_open = _write_q2_bsp(td, 'q2_drop_open.bsp', open_brushes, ents_128)
            G_open = vprofile.build_floor_graph(str(p_open))
            lower_open = _nodes_in(G_open, 0, 256, 0.0)
            upper_open = _nodes_in(G_open, 0, 256, 128.0)
            self.assertTrue(lower_open)
            self.assertTrue(
                any(G_open['R'][n] for n in lower_open),
                'Normal Q2 open drop without hazard slab must still reach lower floor',
            )
            lower_open_set = set(lower_open)
            self.assertTrue(
                any(
                    k == 'drop' and v in lower_open_set
                    and max(
                        abs(G_open['nodes'][v][0] - G_open['nodes'][u][0]),
                        abs(G_open['nodes'][v][1] - G_open['nodes'][u][1]),
                    ) == 1
                    for u in upper_open for v, _c, k in G_open['adj'][u]
                ),
                'Expected Q2 1-cell drop edge into open lower floor',
            )

            # 3b) Positive control: dropping onto a dry bridge (z=96) above a lava pit (z=0..16)
            bridge_brushes = _room_shell(0, 0, 0, 256, 128, 288) + [
                _solid(0, 0, 0, 112, 128, 192),
                _solid(112, 0, 80, 256, 128, 96),
                _solid(112, 0, 0, 256, 128, 16, trace.CONTENTS_LAVA),
            ]
            bridge_ents = [
                {'classname': 'worldspawn'},
                {'classname': 'info_player_deathmatch', 'origin': '48 64 216'},
            ]
            p_br = _write_q2_bsp(td, 'q2_drop_bridge_over_lava.bsp', bridge_brushes, bridge_ents)
            G_br = vprofile.build_floor_graph(str(p_br))
            bridge_nodes = _nodes_in(G_br, 120, 248, 96.0)
            self.assertTrue(bridge_nodes)
            self.assertTrue(
                any(G_br['R'][n] for n in bridge_nodes),
                'Q2 drop onto dry bridge above lava pit (hf < F[m]) must still succeed',
            )

            # 3c) Positive control: dropping inside lower room (z=48 -> z=0) under overhead lava pool (z=144)
            under_brushes = _room_shell(0, 0, 0, 256, 128, 256) + [
                _solid(0, 0, 0, 112, 128, 48),
                _solid(0, 0, 128, 256, 128, 144),
                _solid(0, 0, 144, 256, 128, 160, trace.CONTENTS_LAVA),
            ]
            under_ents = [
                {'classname': 'worldspawn'},
                {'classname': 'info_player_deathmatch', 'origin': '48 64 72'},
            ]
            p_un = _write_q2_bsp(td, 'q2_drop_under_overhead_lava.bsp', under_brushes, under_ents)
            G_un = vprofile.build_floor_graph(str(p_un))
            low_un = _nodes_in(G_un, 120, 248, 0.0)
            self.assertTrue(low_un)
            self.assertTrue(
                any(G_un['R'][n] for n in low_un),
                'Q2 drop inside lower room beneath overhead lava pool (hf > f) must still succeed',
            )

            # 3d) Positive control: slab-free lava shaft hanging directly over a lower dry room
            #     (ctf5 Quad room pattern). The 32u hull catches the rim wall lip at x=120 inside
            #     lava, but there is no MASK_SOLID slab under (x=120, y) between the lip and lower
            #     floor so dropping through the lava shaft into the lower room must remain reachable.
            shaft_brushes = _room_shell(0, 0, 0, 256, 128, 256) + [
                _solid(0, 0, 112, 112, 128, 128),
                _solid(112, 0, 96, 256, 128, 144, trace.CONTENTS_LAVA),
            ]
            p_shaft = _write_q2_bsp(td, 'q2_drop_lava_shaft_no_slab.bsp', shaft_brushes, ents_128)
            G_sh = vprofile.build_floor_graph(str(p_shaft))
            low_sh = _nodes_in(G_sh, 0, 256, 0.0)
            self.assertTrue(low_sh, 'Expected scanned lower room under slab-free Q2 lava shaft')
            self.assertTrue(
                any(G_sh['R'][n] for n in low_sh),
                'Slab-free Q2 lava shaft hanging over lower room must stay reachable via drop',
            )

    def test_q2_vprofile_flags_spawns_in_func_plat_pit_func_door_and_trigger_hurt(self):
        brushes = _room_shell(0, 0, 0, 512, 384, 256)
        submodels = [
            # *1: untargeted func_plat raised at (128..224, 128..224, 112..128), height=128 -> lowered pit z=-16..0
            [_solid(128, 128, 112, 224, 224, 128)],
            # *2: func_door closed at (320..336, 128..256, 0..128), angle=90
            [_solid(320, 128, 0, 336, 256, 128)],
            # *3: active trigger_hurt at (384..464, 48..128, 0..96)
            [_solid(384, 48, 0, 464, 128, 96)],
            # *4: START_OFF (spawnflags=1) trigger_hurt at (48..112, 48..112, 0..96)
            [_solid(48, 48, 0, 112, 112, 96)],
        ]
        ents = [
            {'classname': 'worldspawn', 'message': 'Q2 Spawn Mover Test'},
            {'classname': 'func_plat', 'model': '*1', 'height': '128'},
            {'classname': 'func_door', 'model': '*2', 'angle': '90'},
            {'classname': 'trigger_hurt', 'model': '*3', 'dmg': '25'},
            {'classname': 'trigger_hurt', 'model': '*4', 'dmg': '25', 'spawnflags': '1'},
            {'classname': 'info_player_start', 'origin': '80 80 24', 'angle': '0'},           # clean (START_OFF hurt ignored)
            {'classname': 'info_player_deathmatch', 'origin': '176 176 24', 'angle': '0'},    # inside func_plat *1 pit/shaft
            {'classname': 'info_player_deathmatch', 'origin': '296 192 24', 'angle': '180'},  # 64x64 dmspot hits func_door *2
            {'classname': 'info_player_team1', 'origin': '296 160 24', 'angle': '180'},       # 24u from door: no dmspot pad -> clean
            {'classname': 'info_player_team2', 'origin': '312 224 24', 'angle': '180'},       # player hull hits func_door *2
            {'classname': 'info_player_deathmatch', 'origin': '424 88 24', 'angle': '180'},   # inside active trigger_hurt *3
            {'classname': 'info_player_deathmatch', 'origin': '80 304 24', 'angle': '0'},     # clean
        ]
        with tempfile.TemporaryDirectory() as td:
            p = _write_q2_bsp(td, 'q2_spawn_mover_bad.bsp', brushes, ents, submodels=submodels)
            res = vprofile.profile(str(p), map_json=False)
            obs = res['_check']['spawns_obstructed']
            by_orig = {o['origin']: ' ; '.join(o['reasons']) for o in obs}
            self.assertIn((176, 176, 24), by_orig, obs)
            self.assertIn('func_plat *1', by_orig[(176, 176, 24)])
            self.assertIn((296, 192, 24), by_orig, obs)
            self.assertIn('dmspot', by_orig[(296, 192, 24)])
            self.assertIn('func_door *2', by_orig[(296, 192, 24)])
            self.assertNotIn((296, 160, 24), by_orig, obs)
            self.assertIn((312, 224, 24), by_orig, obs)
            self.assertIn('player hull overlaps func_door *2', by_orig[(312, 224, 24)])
            self.assertIn((424, 88, 24), by_orig, obs)
            self.assertIn('trigger_hurt', by_orig[(424, 88, 24)])
            self.assertNotIn((80, 80, 24), by_orig, obs)
            self.assertNotIn((80, 304, 24), by_orig, obs)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                vprofile.check_report(res)
            out = buf.getvalue()
            self.assertIn('SPAWN info_player_deathmatch at (176, 176, 24)', out)
            self.assertNotIn('every spawn reaches every other; no traps', out)

    def test_q2_footprint_fill_and_headroom_advisory_shape(self):
        ents = [
            {'classname': 'worldspawn', 'message': 'Q2 Shape Test'},
            {'classname': 'info_player_start', 'origin': '80 80 24', 'angle': '0'},
            {'classname': 'info_player_deathmatch', 'origin': '80 128 24', 'angle': '0'},
        ]
        with tempfile.TemporaryDirectory() as td:
            # Compact square (uniform 256u) vs L-shape vs mixed ceiling (128u + 512u)
            p_sq = _write_q2_bsp(td, 'q2_sq.bsp', _room_shell(0, 0, 0, 512, 512, 256), ents)
            p_l = _write_q2_bsp(
                td, 'q2_l.bsp',
                _room_shell(0, 0, 0, 512, 512, 256) + [_solid(160, 160, 0, 512, 512, 256)],
                ents,
            )
            p_mix = _write_q2_bsp(
                td, 'q2_mix.bsp',
                _room_shell(0, 0, 0, 512, 256, 512) + [_solid(0, 0, 128, 256, 256, 512)],
                ents,
            )

            r_sq = vprofile.profile(str(p_sq), map_json=False)
            r_l = vprofile.profile(str(p_l), map_json=False)
            r_mix = vprofile.profile(str(p_mix), map_json=False)

            self.assertEqual(r_sq['footprint_fill'], 1.0)
            self.assertLess(r_l['footprint_fill'], 0.60)
            self.assertEqual(r_sq['headroom_p25'], 256)
            self.assertEqual(r_sq['headroom_p50'], 256)
            self.assertEqual(r_sq['headroom_p90'], 256)
            self.assertEqual(r_sq['headroom_ratio'], 1.0)
            self.assertEqual(r_mix['headroom_p25'], 128)
            self.assertEqual(r_mix['headroom_p90'], 512)
            self.assertEqual(r_mix['headroom_ratio'], 4.0)

            for ref in ('q2duel', 'q2dm'):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    vprofile.targets(r_sq, ref=ref)
                out = buf.getvalue()
                self.assertIn('advisory shape (not pass/fail):', out)
                adv_block = out.split('advisory shape (not pass/fail):', 1)[1]
                for sk, _ in vprofile.ADVISORY_SHAPE_SPECS:
                    line = next(ln for ln in adv_block.splitlines() if sk in ln)
                    self.assertIn('ref ', line)
                    self.assertIn(' info ', line)
                    self.assertNotIn('LOW', line)
                    self.assertNotIn('HIGH', line)

    def test_q2_steep_slopes_trap_walkable_45_and_low_jump_parity(self):
        import math

        def _wedge_brush(x_foot, x_top, y0, y1, z0, z1):
            dx, dz = float(x_top - x_foot), float(z1 - z0)
            L = math.hypot(dx, dz)
            nx, nz = -dz / L, dx / L
            d = nx * float(x_foot) + nz * float(z0)
            return {
                'mins': (float(x_foot), float(y0), float(z0)),
                'maxs': (float(x_top), float(y1), float(z1)),
                'contents': trace.CONTENTS_SOLID,
                'sides': [
                    ((-1.0, 0.0, 0.0), -float(x_foot), -1),
                    ((1.0, 0.0, 0.0), float(x_top), 0),
                    ((0.0, -1.0, 0.0), -float(y0), 0),
                    ((0.0, 1.0, 0.0), float(y1), 0),
                    ((0.0, 0.0, -1.0), -float(z0), 0),
                    ((0.0, 0.0, 1.0), float(z1), -1),
                    ((nx, 0.0, nz), d, 0),
                ],
            }

        def _make_q2_pit(td, name, run, height, *, hurt_submodel=False, qbism=False):
            z_ceil = height + 192
            brushes = _room_shell(-256, -128, 0, 384, 128, z_ceil) + [
                _wedge_brush(0, run, -128, 128, 0, height),
                _solid(run, -128, 0, 384, 128, height),
            ]
            ents = [
                {'classname': 'worldspawn', 'message': name},
                {'classname': 'info_player_deathmatch', 'origin': f'{run + 96} 0 {height + 24}'},
                {'classname': 'info_player_deathmatch', 'origin': f'{run + 160} 0 {height + 24}'},
            ]
            submodels = None
            if hurt_submodel:
                submodels = [[_solid(-32, -128, 0, run, 128, height + 32)]]
                ents.append({'classname': 'trigger_hurt', 'model': '*1', 'dmg': '200'})
            return _write_q2_bsp(td, name, brushes, ents, submodels=submodels, qbism=qbism)

        with tempfile.TemporaryDirectory() as td:
            # 1) 160u-high / 64u-deep steep buttress (~68.2 deg, normal.z = 0.371 < 0.7) -> 1 trap on IBSP38 & QBSP38
            for qbism, fn in ((False, 'q2_buttress_ibsp.bsp'), (True, 'q2_buttress_qbsp.bsp')):
                with self.subTest(case='buttress_160_64', qbism=qbism):
                    p = _make_q2_pit(td, fn, 64, 160, qbism=qbism)
                    res = vprofile.profile(str(p), map_json=False, check_only=True)
                    G = vprofile.build_floor_graph(str(p))
                    self.assertTrue(G['steep_cols'])
                    self.assertTrue(any(G['R'][n] for n, (_i, _j, f) in enumerate(G['nodes']) if f < 4.0))
                    self.assertEqual(len(res['_check']['trapped']), 1)

            # 2) 160u-high / 150u-deep (~46.8 deg, normal.z = 0.684 < 0.7, dz <= 18u) -> 1 trap (no walk chain up)
            p_47 = _make_q2_pit(td, 'q2_slope_47.bsp', 150, 160)
            self.assertEqual(len(vprofile.profile(str(p_47), map_json=False, check_only=True)['_check']['trapped']), 1)

            # 3) 160u-high / 160u-deep (45.0 deg, normal.z = 0.707 >= 0.7) -> 0 traps, fully walkable
            p_45 = _make_q2_pit(td, 'q2_ramp_45.bsp', 160, 160)
            G_45 = vprofile.build_floor_graph(str(p_45))
            self.assertEqual(len(G_45['steep_cols']), 0)
            self.assertEqual(vprofile.profile(str(p_45), map_json=False, check_only=True)['_check']['trapped'], [])

            # 4) Q2 jump_h = 56u: 52u steep buttress is single-jump reachable (0 traps); 64u steep buttress traps (1 trap)
            p_52 = _make_q2_pit(td, 'q2_low_52.bsp', 24, 52)
            self.assertEqual(vprofile.profile(str(p_52), map_json=False, check_only=True)['_check']['trapped'], [])
            p_64 = _make_q2_pit(td, 'q2_high_64.bsp', 24, 64)
            self.assertEqual(len(vprofile.profile(str(p_64), map_json=False, check_only=True)['_check']['trapped']), 1)

            # 4b) Q2 low shallow slope (56u high @ 46.5 deg, run ~= 53.14u) across grid offsets:
            #     spans up to 4 steep cells (80u center-to-center at ofs=4,6,8) and must bridge cleanly,
            #     while 60u high @ 46.5 deg (> Q2 jump_h = 56u) still traps.
            run_56 = 56.0 / math.tan(math.radians(46.5))
            for ofs in (0, 4, 6, 8, 12):
                with self.subTest(case='q2_shallow_56', ofs=ofs):
                    brushes_56 = _room_shell(-256, -128, 0, 384, 128, 256) + [
                        _wedge_brush(ofs, ofs + run_56, -128, 128, 0, 56),
                        _solid(ofs + run_56, -128, 0, 384, 128, 56),
                    ]
                    ents_56 = [
                        {'classname': 'worldspawn', 'message': f'q2_shallow_56_{ofs}'},
                        {'classname': 'info_player_deathmatch', 'origin': '224 0 80'},
                        {'classname': 'info_player_deathmatch', 'origin': '288 0 80'},
                    ]
                    p_s56 = _write_q2_bsp(td, f'q2_shallow_56_{ofs}.bsp', brushes_56, ents_56)
                    self.assertEqual(vprofile.profile(str(p_s56), map_json=False, check_only=True)['_check']['trapped'], [])
            run_60 = 60.0 / math.tan(math.radians(46.5))
            brushes_60 = _room_shell(-256, -128, 0, 384, 128, 256) + [
                _wedge_brush(4, 4 + run_60, -128, 128, 0, 60),
                _solid(4 + run_60, -128, 0, 384, 128, 60),
            ]
            ents_60 = [
                {'classname': 'worldspawn', 'message': 'q2_shallow_60'},
                {'classname': 'info_player_deathmatch', 'origin': '224 0 84'},
                {'classname': 'info_player_deathmatch', 'origin': '288 0 84'},
            ]
            p_s60 = _write_q2_bsp(td, 'q2_shallow_60.bsp', brushes_60, ents_60)
            self.assertEqual(len(vprofile.profile(str(p_s60), map_json=False, check_only=True)['_check']['trapped']), 1)

            # 5) Lethal Q2 trigger_hurt spanning the steep slide blocks the slide cleanly without crashing
            p_hurt = _make_q2_pit(td, 'q2_buttress_hurt.bsp', 64, 160, hurt_submodel=True)
            G_hurt = vprofile.build_floor_graph(str(p_hurt))
            self.assertFalse(
                any(G_hurt['R'][n] for n, (_i, _j, f) in enumerate(G_hurt['nodes']) if f < 4.0),
                'Lethal Q2 trigger_hurt across steep buttress must block downhill slide/drop into pit',
            )

    def test_q2_steep_banked_pool_water_below_rim_and_v_canal(self):
        import math

        def _wedge_dir(x_foot, x_top, y0, y1, z0, z1):
            x_lo, x_hi = min(float(x_foot), float(x_top)), max(float(x_foot), float(x_top))
            dx, dz = float(x_top - x_foot), float(z1 - z0)
            L = math.hypot(dx, dz)
            nx, nz = (-dz / L, dx / L) if dx > 0.0 else (dz / L, -dx / L)
            d = nx * float(x_foot) + nz * float(z0)
            return {
                'mins': (x_lo, float(y0), float(z0)),
                'maxs': (x_hi, float(y1), float(z1)),
                'contents': trace.CONTENTS_SOLID,
                'sides': [
                    ((-1.0, 0.0, 0.0), -x_lo, -1),
                    ((1.0, 0.0, 0.0), x_hi, 0),
                    ((0.0, -1.0, 0.0), -float(y0), 0),
                    ((0.0, 1.0, 0.0), float(y1), 0),
                    ((0.0, 0.0, -1.0), -float(z0), 0),
                    ((0.0, 0.0, 1.0), float(z1), -1),
                    ((nx, 0.0, nz), d, 0),
                ],
            }

        water_flags = trace.CONTENTS_WATER | trace.CONTENTS_TRANSLUCENT
        with tempfile.TemporaryDirectory() as td:
            # 1) 96u-deep steep-banked pool (48u buttresses, 63.4 deg) with water 16u (z=80) or 32u
            #    (z=64, the documented swim-out limit) below rim:
            #    submerged slope cells stay navigable and swim-up crosses emerged upper bank cells cleanly.
            for wz, expect_trap in ((80, False), (64, False), (48, True)):
                with self.subTest(case='steep_pool_96_48', wz=wz):
                    brushes = _room_shell(-320, -128, 0, 320, 128, 288) + [
                        _solid(-320, -128, 0, -128, 128, 96),
                        _wedge_dir(-80, -128, -128, 128, 0, 96),
                        _wedge_dir(80, 128, -128, 128, 0, 96),
                        _solid(128, -128, 0, 320, 128, 96),
                        _solid(-128, -128, 0, 128, 128, wz, contents=water_flags),
                    ]
                    ents = [
                        {'classname': 'worldspawn', 'message': f'q2_pool_{wz}'},
                        {'classname': 'info_player_deathmatch', 'origin': '-224 0 120'},
                        {'classname': 'info_player_deathmatch', 'origin': '224 0 120'},
                    ]
                    p = _write_q2_bsp(td, f'q2_pool_{wz}.bsp', brushes, ents)
                    res = vprofile.profile(str(p), map_json=False, check_only=True)
                    if expect_trap:
                        self.assertTrue(res['_check']['trapped'])
                        self.assertTrue(res['_check']['spawn_pairs_cut'])
                    else:
                        self.assertEqual(res['_check']['trapped'], [])
                        self.assertEqual(res['_check']['spawn_pairs_cut'], [])

            # 2) Wide V-bottom canal (192u wide > 128u gap jump, depth=128, 53.1-deg banks meeting at x=0):
            #    water 16u below rim (z=112) connects across the V; water 64u below rim (z=64) traps.
            for wz, expect_trap in ((112, False), (64, True)):
                with self.subTest(case='v_canal_128_96', wz=wz):
                    brushes = _room_shell(-320, -128, 0, 320, 128, 320) + [
                        _solid(-320, -128, 0, -96, 128, 128),
                        _wedge_dir(0, -96, -128, 128, 0, 128),
                        _wedge_dir(0, 96, -128, 128, 0, 128),
                        _solid(96, -128, 0, 320, 128, 128),
                        _solid(-96, -128, 0, 96, 128, wz, contents=water_flags),
                    ]
                    ents = [
                        {'classname': 'worldspawn', 'message': f'q2_vcanal_{wz}'},
                        {'classname': 'info_player_deathmatch', 'origin': '-224 0 152'},
                        {'classname': 'info_player_deathmatch', 'origin': '224 0 152'},
                    ]
                    p = _write_q2_bsp(td, f'q2_vcanal_{wz}.bsp', brushes, ents)
                    res = vprofile.profile(str(p), map_json=False, check_only=True)
                    if expect_trap:
                        self.assertTrue(res['_check']['trapped'])
                        self.assertTrue(res['_check']['spawn_pairs_cut'])
                    else:
                        self.assertEqual(res['_check']['trapped'], [])
                        self.assertEqual(res['_check']['spawn_pairs_cut'], [])

            # 3) Narrow 64u-wide flooded V-bottom canal (76-deg banks meeting at x=0, depth=128):
            #    water 16u below rim (z=112) is 48u deep over feet at the crease (must pass);
            #    water 48u below rim (z=80) still traps.
            for wz, expect_trap in ((112, False), (80, True)):
                with self.subTest(case='narrow_v64', wz=wz):
                    brushes = _room_shell(-192, -256, 0, 192, 256, 320) + [
                        _solid(-192, -256, 0, 192, -96, 128),
                        _solid(-192, 96, 0, 192, 256, 128),
                        _solid(-192, -96, 0, -32, 96, 320),
                        _solid(32, -96, 0, 192, 96, 320),
                        _wedge_dir(0, -32, -96, 96, 0, 128),
                        _wedge_dir(0, 32, -96, 96, 0, 128),
                        _solid(-32, -96, 0, 32, 96, wz, contents=water_flags),
                    ]
                    ents = [
                        {'classname': 'worldspawn', 'message': f'q2_nv64_{wz}'},
                        {'classname': 'info_player_deathmatch', 'origin': '0 -176 152'},
                        {'classname': 'info_player_deathmatch', 'origin': '0 176 152'},
                    ]
                    p = _write_q2_bsp(td, f'q2_nv64_{wz}.bsp', brushes, ents)
                    res = vprofile.profile(str(p), map_json=False, check_only=True)
                    if expect_trap:
                        self.assertTrue(res['_check']['trapped'])
                        self.assertTrue(res['_check']['spawn_pairs_cut'])
                    else:
                        self.assertEqual(res['_check']['trapped'], [])
                        self.assertEqual(res['_check']['spawn_pairs_cut'], [])

            # 4) Flat-bottomed steep-banked Q2 pool (depth=96, 24u/76-deg banks, shifted by ofs=6)
            #    with water 48u below rim (z=48): flooded_v_bottom() must NOT mistake the flat
            #    pool floor for an opposing V bank and allow a Q2 56u jump out of the trap.
            o = 6
            brushes_p48 = _room_shell(-320 + o, -128, 0, 320 + o, 128, 288) + [
                _solid(-320 + o, -128, 0, -128 + o, 128, 96),
                _wedge_dir(-104 + o, -128 + o, -128, 128, 0, 96),
                _wedge_dir(104 + o, 128 + o, -128, 128, 0, 96),
                _solid(128 + o, -128, 0, 320 + o, 128, 96),
                _solid(-128 + o, -128, 0, 128 + o, 128, 48, contents=water_flags),
            ]
            ents_p48 = [
                {'classname': 'worldspawn', 'message': 'q2_pool_96_24_sub48_ofs6'},
                {'classname': 'info_player_deathmatch', 'origin': f'{-224 + o} 0 120'},
                {'classname': 'info_player_deathmatch', 'origin': f'{224 + o} 0 120'},
            ]
            p48 = _write_q2_bsp(td, 'q2_pool_96_24_sub48_ofs6.bsp', brushes_p48, ents_p48)
            res_p48 = vprofile.profile(str(p48), map_json=False, check_only=True)
            self.assertTrue(res_p48['_check']['trapped'])
            self.assertTrue(res_p48['_check']['spawn_pairs_cut'])

            # 5) Equal-height submerged decks (z=48, water z=58) under a low ceiling (z=110)
            #    separated by a 56u-wide steep-sided notch (47.0-deg banks dipping to z=18):
            #    exercises _add_water_swim_edges()'s f - step_h <= g rule over steep_cols.
            base_eq = _room_shell(-256, -128, 0, 256, 128, 110) + [
                _solid(-256, -128, 0, -28, 128, 48),
                _solid(28, -128, 0, 256, 128, 48),
                _wedge_dir(0, -28, -128, 128, 18, 48),
                _wedge_dir(0, 28, -128, 128, 18, 48),
            ]
            ents_eq = [
                {'classname': 'worldspawn', 'message': 'q2_eq_steep_notch'},
                {'classname': 'info_player_deathmatch', 'origin': '-160 0 72'},
                {'classname': 'info_player_deathmatch', 'origin': '160 0 72'},
            ]
            p_eq_wet = _write_q2_bsp(
                td, 'q2_eq_steep_notch_wet.bsp',
                base_eq + [_solid(-256, -128, 0, 256, 128, 58, contents=water_flags)],
                ents_eq,
            )
            res_eq_wet = vprofile.profile(str(p_eq_wet), map_json=False, check_only=True)
            self.assertEqual(res_eq_wet['_check']['trapped'], [])
            self.assertEqual(res_eq_wet['_check']['spawn_pairs_cut'], [])

            p_eq_dry = _write_q2_bsp(td, 'q2_eq_steep_notch_dry.bsp', base_eq, ents_eq)
            res_eq_dry = vprofile.profile(str(p_eq_dry), map_json=False, check_only=True)
            # 24u wide in hull space: a running player crosses it dry without jumping.
            self.assertEqual(res_eq_dry['_check']['spawn_pairs_cut'], [])

            # 96u-wide, 112u-deep dry V-ditch under the same low ceiling remains a real barrier.
            brushes_wide_dry = _room_shell(-256, -128, -64, 256, 128, 110) + [
                _solid(-256, -128, -64, -48, 128, 48),
                _solid(48, -128, -64, 256, 128, 48),
                _wedge_dir(0, -48, -128, 128, -64, 48),
                _wedge_dir(0, 48, -128, 128, -64, 48),
            ]
            p_wide_dry = _write_q2_bsp(td, 'q2_wide_steep_notch_dry.bsp', brushes_wide_dry, ents_eq)
            res_wide_dry = vprofile.profile(str(p_wide_dry), map_json=False, check_only=True)
            self.assertTrue(res_wide_dry['_check']['spawn_pairs_cut'])

            # Step-height (z=48 -> z=64, dz=+16 <= step_h=18) under low ceiling z=122:
            # vprofile's dry run_over heuristic currently caps at lf <= f + 1 (a conservative tool
            # limit — real Q2 players can step across this 56u dry notch), and dry jump is blocked
            # by the low ceiling, so the dry half confirms wet (water z=66) strictly exercises
            # _add_water_swim_edges()'s f - step_h <= g rule over steep_cols. If dry run_over is
            # later expanded to uphill step-height ditches, widen this notch to keep isolating swim.
            base_step = _room_shell(-256, -128, 0, 256, 128, 122) + [
                _solid(-256, -128, 0, -28, 128, 48),
                _solid(28, -128, 0, 256, 128, 64),
                _wedge_dir(0, -28, -128, 128, 18, 48),
                _wedge_dir(0, 28, -128, 128, 34, 64),
            ]
            ents_step = [
                {'classname': 'worldspawn', 'message': 'q2_step_steep_notch'},
                {'classname': 'info_player_deathmatch', 'origin': '-160 0 72'},
                {'classname': 'info_player_deathmatch', 'origin': '160 0 88'},
            ]
            for wet, expect_cut in ((True, False), (False, True)):
                with self.subTest(case='step_steep_notch', wet=wet):
                    b_s = base_step + ([_solid(-256, -128, 0, 256, 128, 66, contents=water_flags)] if wet else [])
                    p_s = _write_q2_bsp(td, f'q2_step_steep_notch_{wet}.bsp', b_s, ents_step)
                    res_s = vprofile.profile(str(p_s), map_json=False, check_only=True)
                    self.assertEqual(bool(res_s['_check']['spawn_pairs_cut']), expect_cut)
                    if not expect_cut:
                        self.assertEqual(res_s['_check']['trapped'], [])

            # 6) Same Q2 pool depth as case 4, but the pool floor rises away from the bank at 30 deg:
            #    a walkable floor is not an opposing steep bank, so the trap must still be reported.
            rise = 64 * math.tan(math.radians(30))
            brushes_r = _room_shell(-192, -128, 0, 230, 128, 288) + [
                _solid(38, -128, 0, 230, 128, 96),
                _wedge_dir(14, 38, -128, 128, 0, 96),
                _wedge_dir(14, -50, -128, 128, 0, rise),
                _solid(-192, -128, 0, -50, 128, rise),
                _solid(-192, -128, 0, 38, 128, 48, contents=water_flags),
            ]
            ents_r = [
                {'classname': 'worldspawn', 'message': 'q2_rising_floor_pool'},
                {'classname': 'info_player_deathmatch', 'origin': '134 0 120'},
                {'classname': 'info_player_deathmatch', 'origin': '182 64 120'},
            ]
            p_r = _write_q2_bsp(td, 'q2_rising_floor_pool.bsp', brushes_r, ents_r)
            res_r = vprofile.profile(str(p_r), map_json=False, check_only=True)
            self.assertTrue(res_r['_check']['trapped'])

            # 7) Narrow flat-bottomed Q2 pool (40u flat strip between 76-deg banks, depth=96,
            #    ofs=10) with water 48u below rim (z=48): flooded_v_bottom() admits the submerged
            #    bank cell as swim-only, so it must NOT allow a dry 56u standing jump onto the rim.
            o_nf = 10
            brushes_nf48 = _room_shell(-256 + o_nf, -128, 0, 256 + o_nf, 128, 288) + [
                _solid(-256 + o_nf, -128, 0, -44 + o_nf, 128, 96),
                _wedge_dir(-20 + o_nf, -44 + o_nf, -128, 128, 0, 96),
                _wedge_dir(20 + o_nf, 44 + o_nf, -128, 128, 0, 96),
                _solid(44 + o_nf, -128, 0, 256 + o_nf, 128, 96),
                _solid(-44 + o_nf, -128, 0, 44 + o_nf, 128, 48, contents=water_flags),
            ]
            ents_nf48 = [
                {'classname': 'worldspawn', 'message': 'q2_narrow_flat_pool_48'},
                {'classname': 'info_player_deathmatch', 'origin': f'{-160 + o_nf} 0 120'},
                {'classname': 'info_player_deathmatch', 'origin': f'{160 + o_nf} 0 120'},
            ]
            p_nf48 = _write_q2_bsp(td, 'q2_narrow_flat_pool_48.bsp', brushes_nf48, ents_nf48)
            res_nf48 = vprofile.profile(str(p_nf48), map_json=False, check_only=True)
            self.assertTrue(res_nf48['_check']['trapped'])


if __name__ == '__main__':
    unittest.main()
