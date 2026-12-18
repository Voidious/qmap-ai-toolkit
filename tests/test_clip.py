"""Unit and regression tests for clip() / PLAYERCLIP movement-smoothing and stairs(..., clip=True).

Self-contained: no ericw-tools/qbsp binaries or external BSPs required.
Run from the repository root:
    python3 -m unittest tests/test_clip.py -v
"""
import importlib.util
import os
import pathlib
import re
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
QMAP_DIR = REPO_ROOT / 'qmap'
TESTS_DIR = pathlib.Path(__file__).resolve().parent
for _d in (str(QMAP_DIR), str(TESTS_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import check  # noqa: E402
import collide_cmp  # noqa: E402
import texcheck  # noqa: E402
from _helpers import (  # noqa: E402
    _build_and_dump,
    _entities_by_class,
    _load_template,
    _parse_map_clean,
)

HAS_NUMBA = importlib.util.find_spec('numba') is not None
if HAS_NUMBA:
    import trace  # noqa: E402
    import vprofile  # noqa: E402
    from test_vprofile_q2 import _room_shell, _solid, _write_q2_bsp  # noqa: E402


_Q2_CLIP_CONTENTS = (1 << 16) | (1 << 27)  # CONTENTS_PLAYERCLIP | CONTENTS_DETAIL
_Q2_CLIP_SURF = 1 << 7                     # SURF_NODRAW


def _extract_worldspawn_brushes(map_text):
    """Return list of brush bodies inside the first worldspawn entity."""
    m = re.search(r'\{\s*"classname"\s+"worldspawn".*?\n(\{.*\})\n\}', map_text, re.DOTALL)
    if not m:
        return []
    return re.findall(r'\{[^{}]+\}', m.group(1))


class TestClipPrimitive(unittest.TestCase):
    def test_clip_box_prism_ramp_q1_emission_and_symmetry(self):
        layout = """
carve((-512, -256, 512, 256), 0, 256, 'hall', sym=False)
clip((240, -16, 256, 16), 0, 128)
clip([(128, 256), (160, 224), (160, 256)], 0, 256)
clip((64, -128, 192, -64), 0, 64, axis='x', rev=False)
clip((64, 64, 192, 128), 16, 80, axis='y', rev=True, z_base=0)
spawn(-384, 0, 0, 0, 's1', sym=False)
spawn(384, 0, 0, 180, 's2', sym=False)
"""
        for sym in ('none', 'rotate', 'mirror'):
            with self.subTest(sym=sym):
                ns_no_clip = _load_template(
                    sym,
                    layout_src="\n".join(ln for ln in layout.splitlines() if not ln.strip().startswith('clip(')),
                    items_src='',
                )
                ns = _load_template(sym, layout_src=layout, items_src='')
                # clip() must never mutate cols (visual grid stays identical)
                self.assertEqual(ns['cols'], ns_no_clip['cols'])

                expected_count = 4 if sym == 'none' else 8
                self.assertEqual(len(ns['CLIPS']), expected_count)

                # Every emitted prism polygon must stay CCW with positive signed area
                for cl in ns['CLIPS']:
                    if cl['kind'] == 'prism':
                        pts = cl['points']
                        area2 = sum(
                            pts[k][0] * pts[(k + 1) % len(pts)][1] - pts[(k + 1) % len(pts)][0] * pts[k][1]
                            for k in range(len(pts))
                        )
                        self.assertGreater(area2, 0.0, f'non-CCW prism under sym={sym}: {pts}')

                # Check ramp sign symmetry: x-axis flips under rotate & mirror; y-axis flips under rotate only
                ramps = [c for c in ns['CLIPS'] if c['kind'] == 'ramp']
                x_ramps = [c for c in ramps if c['axis'] == 'x']
                y_ramps = [c for c in ramps if c['axis'] == 'y']
                if sym == 'none':
                    self.assertEqual([c['sign'] for c in x_ramps], [1])
                    self.assertEqual([c['sign'] for c in y_ramps], [-1])
                elif sym == 'rotate':
                    self.assertEqual([c['sign'] for c in x_ramps], [1, -1])
                    self.assertEqual([c['sign'] for c in y_ramps], [-1, 1])
                else:
                    self.assertEqual([c['sign'] for c in x_ramps], [1, -1])
                    self.assertEqual([c['sign'] for c in y_ramps], [-1, -1])

                with tempfile.TemporaryDirectory() as td:
                    mp, _, data = _build_and_dump(ns, td)
                    self.assertEqual(len(data['clips']), expected_count)
                    res, warnings, _ = _parse_map_clean(mp)
                    self.assertEqual(warnings, [])
                    # All clip brushes sit in worldspawn (never func_detail_illusionary) and are
                    # player-solid (included in 'solid') while absent from hull-0 ('proj')
                    ents = _entities_by_class(mp)
                    ws_brushes = ents['worldspawn'][0][0]
                    def _brush_texes(brush_text):
                        pb = collide_cmp.parse_brush(brush_text)
                        return pb[5] if pb is not None else []
                    ws_clip = [
                        b for b in ws_brushes
                        if collide_cmp.brush_contents(_brush_texes(b)) == ('clip', False)
                    ]
                    self.assertEqual(len(ws_clip), expected_count)
                    for cls_name, ent_list in ents.items():
                        if cls_name == 'worldspawn':
                            continue
                        for b_list, _ in ent_list:
                            for b in b_list:
                                self.assertNotEqual(
                                    collide_cmp.brush_contents(_brush_texes(b))[0],
                                    'clip',
                                    f'clip brush leaked into non-worldspawn entity {cls_name}',
                                )
                    self.assertEqual(len(res['solid']) - len(res['proj']), expected_count)
                    # texcheck must skip 'clip' tool faces cleanly (only missing-wad/missing-texture
                    # for non-tool bk_* textures in a WAD-less tempdir; never any finding on 'clip')
                    rep = texcheck.audit(mp)
                    non_wad = [
                        f for f in rep['findings']
                        if f['code'] not in ('missing-wad', 'missing-texture')
                    ]
                    self.assertEqual(non_wad, [])
                    for f in rep['findings']:
                        self.assertNotIn('clip', f['message'].lower())
                        for fc in f.get('faces', ()):
                            self.assertNotEqual(str(fc.get('texture', '')).lower(), 'clip')

    def test_clip_q2_emission_and_custom_texset(self):
        layout = """
carve((-256, -256, 256, 256), 0, 256, 'hall', sym=False)
clip((128, -32, 160, 32), 0, 128, sym=False)
clip([(192, 256), (224, 224), (224, 256)], 0, 256, sym=False)
clip((-128, -64, 0, 64), 16, 80, axis='x', rev=False, z_base=0, sym=False)
spawn(-192, 0, 0, 0, 's1', sym=False)
spawn(192, -128, 0, 90, 's2', sym=False)
"""
        for texset, with_sidecar in (('bktex', False), ('bktex', True), ('customset', False)):
            with self.subTest(texset=texset, with_sidecar=with_sidecar):
                with mock.patch.dict(os.environ, {'GAME': 'q2'}):
                    ns = _load_template('none', layout_src=layout, items_src='')
                    ns['TEXSET'] = texset
                    with tempfile.TemporaryDirectory() as td:
                        if with_sidecar:
                            tdir = pathlib.Path(td) / 'textures' / texset
                            tdir.mkdir(parents=True, exist_ok=True)
                            (tdir / 'bk_clip.wal_json').write_text(
                                '{"contents": "PLAYERCLIP", "flags": ["NODRAW"], "value": 0}',
                                encoding='utf-8',
                            )
                        mp, _, data = _build_and_dump(ns, td)
                        self.assertEqual(data['game'], 'q2')
                        self.assertEqual(len(data['clips']), 3)
                        text = mp.read_text(encoding='utf-8')
                        world_brushes = _extract_worldspawn_brushes(text)
                        expected_tex = f'{texset}/bk_clip'
                        expected_tail = '0 1 1' if with_sidecar else f'0 1 1 {_Q2_CLIP_CONTENTS} {_Q2_CLIP_SURF} 0'
                        clip_world = [b for b in world_brushes if expected_tex in b]
                        self.assertEqual(len(clip_world), 3)
                        for b in clip_world:
                            face_lines = [ln.strip() for ln in b.splitlines() if ln.strip().startswith('(')]
                            self.assertGreaterEqual(len(face_lines), 5)
                            for fl in face_lines:
                                self.assertIn(expected_tex, fl)
                                self.assertTrue(
                                    fl.endswith(expected_tail),
                                    f'unexpected Q2 clip face tail (with_sidecar={with_sidecar}): {fl}',
                                )

    def test_clip_validation_errors(self):
        ns = _load_template('none', layout_src='', items_src='')
        clip_fn = ns['clip']
        stairs_fn = ns['stairs']
        carve_fn = ns['carve']

        with self.assertRaises(ValueError):
            clip_fn((0, 0, 32, 32), 64, 64)
        with self.assertRaises(ValueError):
            clip_fn((32, 0, 0, 32), 0, 64)
        with self.assertRaises(ValueError):
            clip_fn((0, 0, 32, 32), 0, 64, axis='z')
        with self.assertRaises(ValueError):
            clip_fn((0, 0, 32, 32), 0, 64, rev=True)
        with self.assertRaises(ValueError):
            clip_fn((0, 0, 32, 32), 16, 64, z_base=0)
        with self.assertRaises(ValueError):
            clip_fn((0, 0, 32, 32), 16, 64, axis='x', z_base=32)
        # Clockwise polygon rejected
        with self.assertRaises(ValueError):
            clip_fn([(0, 0), (0, 32), (32, 0)], 0, 64)
        # Concave polygon rejected
        with self.assertRaises(ValueError):
            clip_fn([(0, 0), (64, 0), (32, 16), (64, 64), (0, 64)], 0, 64)
        # Duplicate vertex rejected
        with self.assertRaises(ValueError):
            clip_fn([(0, 0), (32, 0), (32, 0), (0, 32)], 0, 64)
        # Ramp form with polygon rejected
        with self.assertRaises(ValueError):
            clip_fn([(0, 0), (32, 0), (0, 32)], 0, 64, axis='x')

        carve_fn((-256, -256, 256, 256), 0, 256, 'hall', sym=False)
        # stairs(..., clip=True) rejects flank and run < 24
        with self.assertRaises(ValueError):
            stairs_fn(0, 0, 128, 64, 'x', 0, 64, run=32, sym=False, flank='+y', clip=True)
        with self.assertRaises(ValueError):
            stairs_fn(0, 0, 64, 64, 'x', 0, 64, run=16, sym=False, clip=True)

    def test_stairs_clip_option_all_sym_and_directions(self):
        # Single-step stair (n=1): clip=True is a safe no-op
        ns1 = _load_template(
            'none',
            layout_src="""
carve((-256, -128, 256, 128), 0, 256, 'hall', sym=False)
stairs(0, -64, 32, 64, 'x', 0, 16, run=32, sym=False, clip=True)
spawn(-128, 0, 0, 0, 's1', sym=False)
""",
            items_src='',
        )
        self.assertEqual(ns1['CLIPS'], [])

        # Two-step stair (n=2): bevel wedge only (no main ramp)
        ns2 = _load_template(
            'none',
            layout_src="""
carve((-256, -128, 256, 128), 0, 256, 'hall', sym=False)
stairs(0, -64, 64, 64, 'x', 0, 32, run=32, sym=False, clip=True)
spawn(-128, 0, 0, 0, 's1', sym=False)
""",
            items_src='',
        )
        self.assertEqual(len(ns2['CLIPS']), 1)
        self.assertEqual(ns2['CLIPS'][0], {
            'kind': 'ramp', 'rect': [16, -64, 32, 64], 'axis': 'x', 'sign': 1,
            'z0': 16, 'z1': 32, 'z_base': 16,
        })

        # Multi-step symmetric stairs across all three SYM modes and both axes/directions
        layout = """
carve((-512, -512, 512, 512), 0, 320, 'hall', sym=False)
fill((320, -128, 512, 128), BOT, 128, None)
stairs(64, -128, 320, 128, 'x', 0, 128, run=32, clip=True)
fill((64, 384, 256, 512), BOT, 64, None)
stairs(64, 256, 256, 384, 'y', 0, 64, run=32, clip=True)
spawn(0, 0, 0, 0, 's1', sym=False)
spawn(416, 0, 128, 180, 's2')
"""
        for sym in ('none', 'rotate', 'mirror'):
            with self.subTest(sym=sym):
                ns = _load_template(sym, layout_src=layout, items_src='')
                # 2 clips per >=3-step stair (bevel + main) -> 4 clips when none, 8 when symmetric
                self.assertEqual(len(ns['CLIPS']), 4 if sym == 'none' else 8)
                with tempfile.TemporaryDirectory() as td:
                    mp, _, data = _build_and_dump(ns, td)
                    _, warnings, _ = _parse_map_clean(mp)
                    self.assertEqual(warnings, [])
                    chk = check.check_map(data, quiet=True)
                    self.assertEqual(chk['problems'], [])
                    self.assertEqual(chk['blocked_stairs'], [])
                    self.assertEqual(chk['stair_feet'], [])


class TestClipCheckPy(unittest.TestCase):
    def test_clipped_stairs_walkable_and_low_ceiling_clip_ramp_caught(self):
        # Good headroom: 128u rise under z=256 ceiling -> cleanly walkable
        layout_ok = """
carve((-256, -128, 384, 128), 0, 256, 'hall', sym=False)
fill((256, -128, 384, 128), BOT, 128, None, sym=False)
stairs(0, -128, 256, 128, 'x', 0, 128, run=32, sym=False, clip=True)
spawn(-128, 0, 0, 0, 's1', sym=False)
spawn(320, 0, 128, 180, 's2', sym=False)
"""
        ns_ok = _load_template('none', layout_src=layout_ok, items_src='')
        chk_ok = check.check_map(ns_ok['dump_data'](), quiet=True)
        self.assertEqual(chk_ok['problems'], [])
        self.assertEqual(chk_ok['blocked_stairs'], [])

        # A clip ramp rising 0 -> 64 under a z=112 ceiling pinches headroom (64 + 56 = 120 > 112),
        # blocking passage across the hallway whereas the bare floor (z=0, 112 > 56) passes cleanly.
        layout_low = """
carve((-256, -128, 256, 128), 0, 112, 'hall', sym=False)
{clip_line}
spawn(-192, 0, 0, 0, 'west', sym=False)
spawn(192, 0, 0, 180, 'east', sym=False)
"""
        ns_open = _load_template('none', layout_src=layout_low.format(clip_line=''), items_src='')
        self.assertEqual(check.check_map(ns_open['dump_data'](), quiet=True)['problems'], [])

        ns_pinch = _load_template(
            'none',
            layout_src=layout_low.format(clip_line="clip((-64, -128, 64, 128), 0, 64, axis='x', sym=False)"),
            items_src='',
        )
        chk_pinch = check.check_map(ns_pinch['dump_data'](), quiet=True)
        self.assertTrue(any('cannot walk to' in p for p in chk_pinch['problems']), chk_pinch['problems'])

    def test_clip_box_blocks_movement_not_sightlines_and_catches_trapped_spawn_or_item(self):
        layout = """
carve((-256, -128, 256, 128), 0, 256, 'hall', sym=False)
clip((-16, -128, 16, 128), 0, 256, sym=False)
spawn(-128, 0, 0, 0, 'west', sym=False)
spawn(128, 0, 0, 180, 'east', sym=False)
"""
        ns = _load_template('none', layout_src=layout, items_src='')
        chk = check.check_map(ns['dump_data'](), quiet=True)
        # Movement across the clip wall is blocked -> spawns disconnected
        self.assertTrue(any('cannot walk to' in p for p in chk['problems']), chk['problems'])
        # Visual sightlines still pass straight through the invisible clip wall
        solid_at = chk['env']['solid_at']
        self.assertFalse(solid_at(0, 0, 64))
        self.assertTrue(all(not solid_at(x, 0, 46) for x in range(-128, 129, 8)))

        # Spawn placed inside a clip box is flagged
        layout_spawn = """
carve((-256, -128, 256, 128), 0, 256, 'hall', sym=False)
clip((96, -32, 160, 32), 0, 128, sym=False)
spawn(-128, 0, 0, 0, 'ok', sym=False)
spawn(128, 0, 0, 180, 'clipped', sym=False)
"""
        ns_sp = _load_template('none', layout_src=layout_spawn, items_src='')
        chk_sp = check.check_map(ns_sp['dump_data'](), quiet=True)
        self.assertTrue(
            any('spawn clipped at 128,0,0' in p for p in chk_sp['problems']),
            chk_sp['problems'],
        )

        # Item placed inside a clip box is flagged
        layout_item = """
carve((-256, -128, 256, 128), 0, 256, 'hall', sym=False)
clip((96, -32, 160, 32), 0, 128, sym=False)
spawn(-128, 0, 0, 0, 'ok', sym=False)
spawn(-128, 64, 0, 0, 'ok2', sym=False)
"""
        ns_it = _load_template('none', layout_src=layout_item,
                               items_src="item('item_health', 128, 0, 0, sym=False)\n")
        chk_it = check.check_map(ns_it['dump_data'](), quiet=True)
        self.assertTrue(
            any('at 128,0,0: no floor/clearance under item' in p for p in chk_it['item_problems']),
            chk_it['item_problems'],
        )

    def test_thin_4u_flush_clip_shim_preserves_48u_doorway(self):
        layout = """
carve((-256, -128, -32, 128), 0, 256, 'west', sym=False)
carve((-32, -32, 32, 16), 0, 128, 'west', door=True, sym=False)
carve((32, -128, 256, 128), 0, 256, 'east', sym=False)
clip((-32, -32, 32, -28), 0, 128, sym=False)
clip((-32, 12, 32, 16), 0, 128, sym=False)
spawn(-128, 0, 0, 0, 'w', sym=False)
spawn(128, 0, 0, 180, 'e', sym=False)
"""
        ns = _load_template('none', layout_src=layout, items_src='')
        chk = check.check_map(ns['dump_data'](), quiet=True)
        self.assertEqual(chk['problems'], [])

    def test_clip_seals_dead_end_blind_pocket(self):
        base = """
carve((-256, -256, 256, 256), 0, 256, 'hall', sym=False)
carve((256, -48, 448, 48), 0, 128, 'alcove', sym=False)
{clip_line}
spawn(-128, -128, 0, 0, 's1', sym=False)
spawn(-128, 128, 0, 0, 's2', sym=False)
"""
        ns_open = _load_template('none', layout_src=base.format(clip_line=''), items_src='')
        chk_open = check.check_map(ns_open['dump_data'](), quiet=True)
        self.assertGreater(len(chk_open['pockets']), 0)

        ns_clipped = _load_template(
            'none',
            layout_src=base.format(clip_line='clip((256, -48, 448, 48), 0, 128, sym=False)'),
            items_src='',
        )
        chk_clipped = check.check_map(ns_clipped['dump_data'](), quiet=True)
        self.assertEqual(chk_clipped['pockets'], [])

    def test_vertical_openings_resolves_clip_raised_floor_and_lowered_ceiling(self):
        # 1. Clip-raised floor overhang: west room (z=0..128) meets east low-ceiling bay (z=0..64)
        # across x=0 with a south bypass. A 16u clip shelf raises PLAYER_AIR to z=16, creating a
        # 48u (64 - 16) overhang pinch at x=0.
        layout_floor = """
carve((-256, -256, 0, 128), 0, 128, 'west', sym=False)
carve((0, -256, 256, -128), 0, 128, 'bypass', sym=False)
carve((0, -128, 256, 128), 0, 64, 'east', sym=False)
clip((-64, -128, 0, 128), 0, 16, sym=False)
spawn(-128, 0, 0, 0, 'w', sym=False)
spawn(128, 0, 0, 180, 'e', sym=False)
"""
        ns_floor = _load_template('none', layout_src=layout_floor, items_src='')
        chk_floor = check.check_map(ns_floor['dump_data'](), quiet=True)
        self.assertTrue(
            any(vo['kind'] == 'overhang' and vo['x0'] == 0 and vo['clearance'] == 48
                for vo in chk_floor['vertical_openings']),
            chk_floor['vertical_openings'],
        )

        # 2. Clip-lowered ceiling lintel: visually open z=0..128 corridor pinched to z=0..48 in
        # PLAYER_AIR by an overhead clip brush spanning between two reachable rooms.
        layout_ceil = """
carve((-256, -256, 0, 128), 0, 128, 'west', sym=False)
carve((0, -256, 256, -128), 0, 128, 'bypass', sym=False)
carve((0, -128, 256, 128), 0, 128, 'east', sym=False)
clip((0, -128, 64, 128), 48, 128, sym=False)
spawn(-128, 0, 0, 0, 'w', sym=False)
spawn(160, 0, 0, 180, 'e', sym=False)
"""
        ns_ceil = _load_template('none', layout_src=layout_ceil, items_src='')
        chk_ceil = check.check_map(ns_ceil['dump_data'](), quiet=True)
        self.assertTrue(
            any(vo['kind'] == 'lintel' and vo['clearance'] == 48
                for vo in chk_ceil['vertical_openings']),
            chk_ceil['vertical_openings'],
        )

    def test_default_template_demo_clips_in_all_sym_modes_q1_and_q2(self):
        for game in ('q1', 'q2'):
            for sym in ('none', 'rotate', 'mirror'):
                with self.subTest(game=game, sym=sym):
                    with mock.patch.dict(os.environ, {'GAME': game}):
                        ns = _load_template(sym)
                        # sym='none': 1 buttress bevel + 2 (low stair) + 2 (mechanics stair) = 5
                        # sym!='none': 2 buttress bevels + 2 (low stair, sym=False) + 4 (mechanics stair) = 8
                        expected_clips = 5 if sym == 'none' else 8
                        self.assertEqual(len(ns['CLIPS']), expected_clips)
                        data = ns['dump_data']()
                        chk = check.check_map(data, game=game, quiet=True)
                        self.assertEqual(chk['problems'], [])
                        self.assertEqual(chk['blocked_stairs'], [])
                        self.assertEqual(chk['pockets'], [])


@unittest.skipUnless(HAS_NUMBA, 'numba required for vprofile Q2 PLAYERCLIP tests')
class TestClipVprofileQ2(unittest.TestCase):
    def test_playerclip_blocks_player_reachability_but_allows_shots_and_item_drop(self):
        # Room [0..512] x [0..256] x [0..256] split at x=240..272 by a PLAYERCLIP|DETAIL brush
        brushes = _room_shell(0, 0, 0, 512, 256, 256)
        brushes.append(_solid(240, 0, 0, 272, 256, 256, contents=_Q2_CLIP_CONTENTS))
        ents = [
            {'classname': 'worldspawn', 'message': 'clip test'},
            {'classname': 'info_player_start', 'origin': '96 128 24', 'angle': '0'},
            {'classname': 'info_player_deathmatch', 'origin': '96 128 24', 'angle': '0'},
            {'classname': 'info_player_deathmatch', 'origin': '416 128 24', 'angle': '180'},
            {'classname': 'item_health_large', 'origin': '256 128 16'},
        ]
        with tempfile.TemporaryDirectory() as td:
            bsp_path = _write_q2_bsp(td, 'clip_wall.bsp', brushes, ents)
            B = vprofile.BSP(str(bsp_path))
            # Projectiles (MASK_SHOT) pass straight through PLAYERCLIP; player box hits it
            r_shot = B.tracer.box_trace((96, 128, 64), (416, 128, 64), box='point', mask=trace.MASK_SHOT)
            self.assertEqual(r_shot.fraction, 1.0)
            r_play = B.tracer.box_trace((96, 128, 64), (416, 128, 64), box='standing', mask=trace.MASK_PLAYERSOLID)
            self.assertLess(r_play.fraction, 1.0)
            # Item droptofloor uses MASK_SOLID (ignores PLAYERCLIP) -> lands cleanly on floor z=0
            item_issues, _ = vprofile._check_items_solid_q2(B)
            self.assertEqual(item_issues, [])
            # Player-hull reachability sees the PLAYERCLIP barrier: east spawn & buried item unreachable
            chk = vprofile.profile(str(bsp_path), map_json=False)['_check']
            self.assertGreater(len(chk['spawn_pairs_cut']), 0, chk)
            self.assertGreater(len(chk['items_unreached']), 0, chk)


if __name__ == '__main__':
    unittest.main()
