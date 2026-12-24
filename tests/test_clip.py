"""Unit and regression tests for clip() / PLAYERCLIP movement-smoothing and stairs(..., clip=True).

Self-contained: no ericw-tools/qbsp binaries or external BSPs required.
Run from the repository root:
    python3 -m unittest tests/test_clip.py -v
"""
import contextlib
import importlib.util
import io
import math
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
    from test_rj_plat import _write_synthetic_bsp  # noqa: E402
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

    def test_stairs_offgrid_run_24_clip_and_unclipped_all_sym_and_q2(self):
        """Regression test for CDEFG-184: stairs(..., run=24, clip=True/False) works on C=16."""
        # 1. Exact tdm_switchback_b1 repro: 10 steps x run=24 = 240u, rev=True, clip=True
        repro_layout = """
XMIN, XMAX, YMIN, YMAX = -1024, 1024, -768, 768
carve((384, -640, 896, -256), -32, 256, 'hall', sym=False)
fill((384, -640, 528, -256), BOT, 128, None, sym=False)
stairs(528, -512, 768, -384, 'x', -32, 128, run=24, rev=True, clip=True, sym=False)
spawn(832, -448, -32, 180, 's_bot', sym=False)
spawn(448, -448, 128, 0, 's_top', sym=False)
"""
        ns_repro = _load_template('none', layout_src=repro_layout, items_src='', bounds=None)
        self.assertEqual(len(ns_repro['OFFGRID_STAIRS']), 1)
        self.assertEqual(len(ns_repro['CLIPS']), 2)
        self.assertEqual(ns_repro['CLIPS'][0], {
            'kind': 'ramp', 'rect': [744, -512, 760, -384], 'axis': 'x', 'sign': -1,
            'z0': -16, 'z1': 0, 'z_base': -16,
        })
        self.assertEqual(ns_repro['CLIPS'][1], {
            'kind': 'ramp', 'rect': [552, -512, 744, -384], 'axis': 'x', 'sign': -1,
            'z0': 0, 'z1': 128, 'z_base': -16,
        })
        with tempfile.TemporaryDirectory() as td:
            mp, _, data = _build_and_dump(ns_repro, td, 'stairs_run24_repro')
            _, warnings, _ = _parse_map_clean(mp)
            self.assertEqual(warnings, [])
            chk = check.check_map(data, quiet=True)
            self.assertEqual(chk['problems'], [])
            self.assertEqual(chk['blocked_stairs'], [])
            self.assertEqual(chk['stair_feet'], [])
            self.assertEqual(chk['floating_clips'], [])
            self.assertEqual(chk['stair_warnings'], [])
            self.assertEqual(texcheck.audit(mp, wad_paths=[])['findings'], [])
            # Verify 10 distinct 24u-wide tread brushes in func_group (FLOOR_MINLIGHT skin)
            _, brushes, _ = texcheck.map_data(mp)
            tread_brushes = [
                b for b in brushes
                if b['classname'] == 'func_group'
                and abs((b['upper'][0] - b['lower'][0]) - 24.0) < 1e-3
                and abs((b['upper'][2] - b['lower'][2]) - 16.0) < 1e-3
            ]
            self.assertEqual(len(tread_brushes), 10)

        # 2. Both axes, rev=False/True, clip=True/False, odd step count (n=3, len=72), all SYM modes, Q1 & Q2
        sym_layout = """
carve((-512, -512, 512, 512), 0, 320, 'hall', sym=False)
fill((256, -128, 448, 128), BOT, 64, None)
stairs(160, -128, 256, 128, 'x', 0, 64, run=24, clip=True)
fill((64, 336, 256, 448), BOT, 48, None)
stairs(64, 264, 256, 336, 'y', 0, 48, run=24, clip=False)
spawn(0, 0, 0, 0, 's1', sym=False)
spawn(352, 0, 64, 180, 's2')
spawn(160, 384, 48, 270, 's3')
"""
        for game_mode in ('q1', 'q2'):
            for sym_mode in ('none', 'rotate', 'mirror'):
                with self.subTest(game=game_mode, sym=sym_mode), tempfile.TemporaryDirectory() as td:
                    prefix = "GAME = 'q2'\n" if game_mode == 'q2' else ''
                    ns = _load_template(sym_mode, layout_src=prefix + sym_layout, items_src='')
                    mp, _, data = _build_and_dump(ns, td, f'stairs_run24_{game_mode}_{sym_mode}')
                    _, warnings, _ = _parse_map_clean(mp)
                    self.assertEqual(warnings, [])
                    chk = check.check_map(data, quiet=True)
                    self.assertEqual(chk['problems'], [])
                    self.assertEqual(chk['blocked_stairs'], [])
                    self.assertEqual(chk['stair_feet'], [])
                    self.assertEqual(chk['floating_clips'], [])
                    if game_mode == 'q1':
                        self.assertEqual(texcheck.audit(mp, wad_paths=[])['findings'], [])

        # 3. Stacked floor base=z_from (clean) vs base=None punching through lower air (warns cleanly)
        stacked_base = """
carve((-256, -256, 256, 256), 0, 112, 'lower', sym=False)
carve((-256, -256, 256, 256), 128, 320, 'upper', sym=False)
fill((160, -64, 256, 64), 128, 192, None, sym=False)
stairs(64, -64, 160, 64, 'x', 128, 192, run=24, base={base_arg}, clip=True, sym=False)
spawn(-128, 0, 128, 0, 's_up', sym=False)
spawn(208, 0, 192, 180, 's_hi', sym=False)
spawn(-128, 0, 0, 0, 's_lo', sym=False)
"""
        ns_ok_stack = _load_template('none', layout_src=stacked_base.format(base_arg='128'), items_src='')
        self.assertEqual(ns_ok_stack['STAIR_WARNINGS'], [])
        chk_ok_stack = check.check_map(ns_ok_stack['dump_data'](), quiet=True)
        self.assertEqual(chk_ok_stack['blocked_stairs'], [])
        self.assertEqual(chk_ok_stack['floating_clips'], [])

        ns_punch = _load_template('none', layout_src=stacked_base.format(base_arg='None'), items_src='')
        self.assertEqual(len(ns_punch['STAIR_WARNINGS']), 1)

        # 4. Later carve() over an off-grid run=24 clipped stair is still caught by blocked_stairs
        carved_layout = """
carve((-256, -128, 320, 128), 0, 256, 'hall', sym=False)
fill((192, -128, 320, 128), BOT, 128, None, sym=False)
stairs(0, -128, 192, 128, 'x', 0, 128, run=24, clip=True, sym=False)
carve((48, -64, 144, 64), 0, 256, 'hall', sym=False)
spawn(-128, 0, 0, 0, 's1', sym=False)
spawn(256, 0, 128, 180, 's2', sym=False)
"""
        chk_carved = check.check_map(_load_template('none', layout_src=carved_layout, items_src='')['dump_data'](), quiet=True)
        self.assertTrue(any('carved away' in msg for msg in chk_carved['blocked_stairs']), chk_carved['blocked_stairs'])

        # 5. Open flank with run=24 (clip=False) works cleanly, and run < C raises ValueError
        flank_layout = """
carve((-256, -256, 256, 256), 0, 256, 'hall', sym=False)
fill((96, -64, 224, 64), BOT, 64, None, sym=False)
stairs(0, -64, 96, 64, 'x', 0, 64, run=24, flank='+y', clip=False, sym=False)
spawn(-128, 0, 0, 0, 's1', sym=False)
spawn(160, 0, 64, 180, 's2', sym=False)
"""
        with tempfile.TemporaryDirectory() as td:
            ns_fl = _load_template('none', layout_src=flank_layout, items_src='')
            mp_fl, _, data_fl = _build_and_dump(ns_fl, td, 'stairs_run24_flank')
            _, warnings_fl, _ = _parse_map_clean(mp_fl)
            self.assertEqual(warnings_fl, [])
            chk_fl = check.check_map(data_fl, quiet=True)
            self.assertEqual(chk_fl['problems'], [])
            self.assertEqual(chk_fl['blocked_stairs'], [])

        ns_err = _load_template('none', layout_src="carve((-256, -256, 256, 256), 0, 256, 'hall', sym=False)\n", items_src='')
        with self.assertRaises(ValueError):
            ns_err['stairs'](0, -64, 48, 64, 'x', 0, 64, run=12, sym=False)

    def test_stairs_offgrid_side_wall_textures_and_kickplate(self):
        """Walls beside off-grid stairs never get ceiling-texture fallbacks and keep the room kickplate past step 0."""
        for run in (20, 24, 28, 40):
            length = 4 * run
            for axis in ('x', 'y'):
                for rev in (False, True):
                    with self.subTest(run=run, axis=axis, rev=rev), tempfile.TemporaryDirectory() as td:
                        if axis == 'x':
                            layout = f"""
carve((-128, -64, {length + 128}, 64), 0, 256, 'hall', sym=False)
fill(({length}, -64, {length + 128}, 64), BOT, 64, None, sym=False)
stairs(0, -64, {length}, 64, 'x', 0, 64, run={run}, rev={rev}, clip=False, sym=False)
spawn(-64, 0, 0, 0, 's1', sym=False)
spawn({length + 64}, 0, 64, 180, 's2', sym=False)
""" if not rev else f"""
carve((-128, -64, {length + 128}, 64), 0, 256, 'hall', sym=False)
fill((-128, -64, 0, 64), BOT, 64, None, sym=False)
stairs(0, -64, {length}, 64, 'x', 0, 64, run={run}, rev={rev}, clip=False, sym=False)
spawn({length + 64}, 0, 0, 180, 's1', sym=False)
spawn(-64, 0, 64, 0, 's2', sym=False)
"""
                        else:
                            layout = f"""
carve((-64, -128, 64, {length + 128}), 0, 256, 'hall', sym=False)
fill((-64, {length}, 64, {length + 128}), BOT, 64, None, sym=False)
stairs(-64, 0, 64, {length}, 'y', 0, 64, run={run}, rev={rev}, clip=False, sym=False)
spawn(0, -64, 0, 90, 's1', sym=False)
spawn(0, {length + 64}, 64, 270, 's2', sym=False)
""" if not rev else f"""
carve((-64, -128, 64, {length + 128}), 0, 256, 'hall', sym=False)
fill((-64, -128, 64, 0), BOT, 64, None, sym=False)
stairs(-64, 0, 64, {length}, 'y', 0, 64, run={run}, rev={rev}, clip=False, sym=False)
spawn(0, {length + 64}, 0, 270, 's1', sym=False)
spawn(0, -64, 64, 90, 's2', sym=False)
"""
                        ns = _load_template('none', layout_src=layout, items_src='', bounds='auto')
                        base_tex = ns['textures']('wall', 'hall', 'base')[2]
                        wall_tex = ns['textures']('wall', 'hall', 'wall')[2]
                        ceil_tex = ns['textures']('wall', 'hall', 'wall')[1]
                        mp, _, _ = _build_and_dump(ns, td, f'offgrid_wall_{run}_{axis}_{rev}')
                        _, brushes, _ = texcheck.map_data(mp)

                        # Collect wall faces on both lateral walls facing into the stair hall (-64 -> +n, +64 -> -n)
                        side_faces = {-64: [], 64: []}
                        perp_idx = 1 if axis == 'x' else 0
                        along_idx = 0 if axis == 'x' else 1
                        for b in brushes:
                            if b['classname'] != 'worldspawn':
                                continue
                            for f in b['faces']:
                                n_perp = float(f.normal[perp_idx])
                                if abs(n_perp) < 0.99:
                                    continue
                                verts = f.vertices
                                p_coord = float(verts[:, perp_idx].mean())
                                if abs(p_coord - (-64.0)) < 0.1 and n_perp > 0.99:
                                    side_faces[-64].append((
                                        float(verts[:, along_idx].min()),
                                        float(verts[:, along_idx].max()),
                                        float(verts[:, 2].min()),
                                        float(verts[:, 2].max()),
                                        f.texture,
                                    ))
                                elif abs(p_coord - 64.0) < 0.1 and n_perp < -0.99:
                                    side_faces[64].append((
                                        float(verts[:, along_idx].min()),
                                        float(verts[:, along_idx].max()),
                                        float(verts[:, 2].min()),
                                        float(verts[:, 2].max()),
                                        f.texture,
                                    ))

                        # Sample every 4u along each real step tread, 8u above the tread on both side walls
                        for k in range(4):
                            h_k = 16 * ((4 - k) if rev else (k + 1))
                            s0, s1 = run * k, run * (k + 1)
                            z_probe = h_k + 8.0
                            exp_tex = base_tex if h_k == 16 else wall_tex
                            for side in (-64, 64):
                                s_probe = s0 + 2.0
                                while s_probe < s1:
                                    hits = [
                                        tex for a0, a1, z0, z1, tex in side_faces[side]
                                        if a0 <= s_probe <= a1 and z0 <= z_probe <= z1
                                    ]
                                    self.assertTrue(hits, f'missing wall face at s={s_probe} z={z_probe} side={side}')
                                    for tex in hits:
                                        self.assertNotEqual(tex, ceil_tex,
                                                            f'ceiling texture on wall at s={s_probe} z={z_probe} side={side}')
                                        self.assertEqual(tex, exp_tex,
                                                         f'expected {exp_tex} got {tex} at s={s_probe} z={z_probe} side={side}')
                                    s_probe += 4.0

    def test_stairs_offgrid_mirror_centered_no_duplicate_brushes(self):
        """Self-symmetric off-grid stairs under SYM='mirror' (centered on x=0) do not emit duplicate brushes."""
        layout = """
carve((-256, -128, 256, 256), 0, 256, 'hall', sym=False)
fill((-64, 96, 64, 256), BOT, 64, None, sym=False)
stairs(-64, 0, 64, 96, 'y', 0, 64, run=24, sym=True)
spawn(0, -64, 0, 90, 's1', sym=False)
spawn(0, 176, 64, 270, 's2', sym=False)
"""
        with tempfile.TemporaryDirectory() as td:
            ns = _load_template('mirror', layout_src=layout, items_src='', bounds='auto')
            self.assertEqual(len(ns['OFFGRID_STAIRS']), 1)
            self.assertEqual(len(ns['STAIRS']), 1)
            mp, _, data = _build_and_dump(ns, td, 'offgrid_mirror_center')
            _, brushes, _ = texcheck.map_data(mp)
            step_boxes = [
                (
                    b['classname'],
                    tuple(round(float(v), 2) for v in b['lower']),
                    tuple(round(float(v), 2) for v in b['upper']),
                )
                for b in brushes
                if abs(float(b['lower'][0]) - (-64.0)) < 0.1
                and abs(float(b['upper'][0]) - 64.0) < 0.1
                and abs((float(b['upper'][1]) - float(b['lower'][1])) - 24.0) < 0.1
            ]
            # 4 tread skins (func_group) + 3 base risers (worldspawn) = 7 unique brushes (never 14)
            self.assertEqual(len(step_boxes), 7, step_boxes)
            self.assertEqual(len(set(step_boxes)), 7, step_boxes)
            chk = check.check_map(data, quiet=True)
            self.assertEqual(chk['problems'], [])
            self.assertEqual(chk['blocked_stairs'], [])

        # Centered mirror off-grid stairs with flank='-x' still emit both -x and +x flanks without duplicating main steps
        layout_flank = """
carve((-256, -128, 256, 256), 0, 256, 'hall', sym=False)
fill((-64, 96, 64, 256), BOT, 64, None, sym=False)
stairs(-64, 0, 64, 96, 'y', 0, 64, run=24, flank='-x', sym=True)
spawn(0, -64, 0, 90, 's1', sym=False)
spawn(0, 176, 64, 270, 's2', sym=False)
"""
        with tempfile.TemporaryDirectory() as td:
            ns_f = _load_template('mirror', layout_src=layout_flank, items_src='', bounds='auto')
            self.assertEqual(len(ns_f['OFFGRID_STAIRS']), 1)
            self.assertEqual(ns_f['OFFGRID_STAIRS'][0][7], ('-x', '+x'))
            mp_f, _, data_f = _build_and_dump(ns_f, td, 'offgrid_mirror_center_flank')
            _, brushes_f, _ = texcheck.map_data(mp_f)
            main_boxes = [
                (
                    b['classname'],
                    tuple(round(float(v), 2) for v in b['lower']),
                    tuple(round(float(v), 2) for v in b['upper']),
                )
                for b in brushes_f
                if abs(float(b['lower'][0]) - (-64.0)) < 0.1
                and abs(float(b['upper'][0]) - 64.0) < 0.1
                and abs((float(b['upper'][1]) - float(b['lower'][1])) - 24.0) < 0.1
            ]
            self.assertEqual(len(main_boxes), 7, main_boxes)
            self.assertEqual(len(set(main_boxes)), 7, main_boxes)
            flank_neg_x = [b for b in brushes_f if b['classname'] == 'func_group' and float(b['upper'][0]) <= -63.9
                           and abs((float(b['upper'][1]) - float(b['lower'][1])) - 24.0) < 0.1]
            flank_pos_x = [b for b in brushes_f if b['classname'] == 'func_group' and float(b['lower'][0]) >= 63.9
                           and abs((float(b['upper'][1]) - float(b['lower'][1])) - 24.0) < 0.1]
            self.assertEqual(len(flank_neg_x), 6)  # 0 + 1 + 2 + 3 flank steps
            self.assertEqual(len(flank_pos_x), 6)
            chk_f = check.check_map(data_f, quiet=True)
            self.assertEqual(chk_f['problems'], [])
            self.assertEqual(chk_f['blocked_stairs'], [])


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
                        self.assertEqual(chk['floating_clips'], [])
                        self.assertEqual(chk['pockets'], [])
                        self.assertEqual(chk['mechanics'], [])

    def test_check_mechanics_clip_blocks_teleporter_exit_runway_stance_and_pit(self):
        # Baseline two-room Q1 layout with a +x teleporter exit at (256, -128, 0)
        base = """
carve((-256, -256, -64, 256), 0, 192, 'west', sym=False)
carve((128, -256, 512, 256), 0, 192, 'east', sym=False)
carve((-64, -64, 128, 64), 0, 128, 'link', sym=False)
teleporter((-224, -160, -160, -96), 0, 256, -128, 0, 0, sym=False)
{extra}
spawn(-192, 128, 0, 0, 's1', sym=False)
spawn(384, 128, 0, 180, 's2', sym=False)
"""
        d_ok = _load_template('none', layout_src=base.format(extra=''), items_src='')['dump_data']()
        self.assertEqual(check.check_mechanics(d_ok), [])
        self.assertEqual(check.check_map(d_ok, quiet=True)['mechanics'], [])

        # 1. Thick clip() 56u ahead of +x exit blocks 96u QW exit runway (matching solid fill)
        d_runway = _load_template(
            'none',
            layout_src=base.format(extra='clip((320, -176, 336, -80), 0, 128, sym=False)'),
            items_src='',
        )['dump_data']()
        for findings in (check.check_mechanics(d_runway), check.check_map(d_runway, quiet=True)['mechanics']):
            self.assertTrue(
                any('exit runway blocked by wall/low ceiling' in f for f in findings),
                findings,
            )

        # 2. Thick clip() covering the teleporter destination itself flags exit stance directly
        d_dest = _load_template(
            'none',
            layout_src=base.format(extra='clip((240, -144, 272, -112), 0, 128, sym=False)'),
            items_src='',
        )['dump_data']()
        for findings in (check.check_mechanics(d_dest), check.check_map(d_dest, quiet=True)['mechanics']):
            self.assertTrue(
                any('destination lacks supported 32x32 / 56-unit player clearance' in f for f in findings),
                findings,
            )

        # 3. Thick clip() covering a tele_gate() source threshold flags source standing clearance
        gate_base = """
carve((-256, -256, 256, 256), 0, 192, 'hall', sym=False)
tele_gate(-256, 32, 0, 128, 0, 0, 180, side='-x', sym=False)
{extra}
spawn(0, 128, 0, 0, 's1', sym=False)
"""
        d_gate_ok = _load_template('none', layout_src=gate_base.format(extra=''), items_src='')['dump_data']()
        self.assertEqual(check.check_mechanics(d_gate_ok), [])
        d_gate_bad = _load_template(
            'none',
            layout_src=gate_base.format(extra='clip((-240, 0, -208, 64), 0, 128, sym=False)'),
            items_src='',
        )['dump_data']()
        self.assertTrue(
            any('source threshold lacks supported 32x32 / >56-unit player clearance' in f
                for f in check.check_mechanics(d_gate_bad)),
            check.check_mechanics(d_gate_bad),
        )

        # 4. Thick clip() covering a tele_pit() opening flags obstructed pit headroom
        pit_base = """
carve((-256, -256, 256, 256), 0, 192, 'hall', sym=False)
tele_pit((-160, -32, -96, 32), 0, 128, 0, 0, 0, depth=16, sym=False)
{extra}
spawn(0, 128, 0, 0, 's1', sym=False)
"""
        d_pit_ok = _load_template('none', layout_src=pit_base.format(extra=''), items_src='')['dump_data']()
        self.assertEqual(check.check_mechanics(d_pit_ok), [])
        d_pit_bad = _load_template(
            'none',
            layout_src=pit_base.format(extra='clip((-160, -32, -96, 32), 0, 64, sym=False)'),
            items_src='',
        )['dump_data']()
        self.assertTrue(
            any('tele_pit opening obstructed or missing floor' in f
                for f in check.check_mechanics(d_pit_bad)),
            check.check_mechanics(d_pit_bad),
        )

        # 5. Q2 teleporter destination blocked by PLAYERCLIP flags 66-unit exit clearance
        with mock.patch.dict(os.environ, {'GAME': 'q2'}):
            d_q2 = _load_template(
                'none',
                layout_src=base.format(extra='clip((240, -144, 272, -112), 0, 128, sym=False)'),
                items_src='',
            )['dump_data']()
            f_q2 = check.check_mechanics(d_q2, game='q2')
            self.assertTrue(
                any('destination lacks supported 32x32 / 66-unit player clearance' in f for f in f_q2),
                f_q2,
            )

    def test_check_mechanics_clip_drop_in_clearance_and_parabolic_arc(self):
        # 1. Thick clip() intersecting a Q1 drop_in=True mid-air arrival hull (dz+35..dz+91)
        drop_base = """
carve((-256, -256, 384, 256), 0, 288, 'hall', sym=False)
teleporter((-224, -32, -160, 32), 0, 0, 0, 96, 0, drop_in=True, sym=False)
{extra}
spawn(-128, 128, 0, 0, 's1', sym=False)
"""
        d_ok = _load_template('none', layout_src=drop_base.format(extra=''), items_src='')['dump_data']()
        self.assertEqual(check.check_mechanics(d_ok), [])

        d_hull = _load_template(
            'none',
            layout_src=drop_base.format(extra='clip((-16, -16, 16, 16), 128, 192, sym=False)'),
            items_src='',
        )['dump_data']()
        f_hull = check.check_mechanics(d_hull)
        self.assertTrue(
            any('elevated drop-in destination lacks clear 32x32 mid-air player clearance' in f for f in f_hull),
            f_hull,
        )

        # 2. Parabolic airborne arc reads PLAYER_AIR: lava ahead at x=64..192 is hit without clip,
        #    while a clip() wall at x=32..48 stops the forward kick harmlessly above the safe floor.
        arc_base = """
carve((-256, -256, 384, 256), 0, 288, 'hall', sym=False)
carve((64, -96, 192, 96), -32, 0, 'lava_pit', sym=False)
liquid((64, -96, 192, 96), -32, -4, '*lava_bk', sym=False)
teleporter((-224, -32, -160, 32), 0, 0, 0, 96, 0, drop_in=True, sym=False)
{extra}
spawn(-128, 128, 0, 0, 's1', sym=False)
"""
        d_lava = _load_template('none', layout_src=arc_base.format(extra=''), items_src='')['dump_data']()
        f_lava = check.check_mechanics(d_lava)
        self.assertTrue(
            any('elevated drop-in forward kick carries player into lava/slime' in f for f in f_lava),
            f_lava,
        )
        d_stopped = _load_template(
            'none',
            layout_src=arc_base.format(extra='clip((32, -64, 48, 64), 0, 224, sym=False)'),
            items_src='',
        )['dump_data']()
        self.assertEqual(check.check_mechanics(d_stopped), [])

    def test_check_mechanics_clip_touch_button_and_plat_rider_headroom(self):
        # 1. Touch func_button (health=0) standing activation space blocked by clip()
        btn_base = """
carve((-256, -128, 256, 128), 0, 128, 'hall', sym=False)
button((240, -16, 256, 16), 32, 64, angle=0, target='d1', sym=False)
{extra}
spawn(-128, 0, 0, 0, 's1', sym=False)
"""
        d_btn_ok = _load_template('none', layout_src=btn_base.format(extra=''), items_src='')['dump_data']()
        self.assertEqual(check.check_mechanics(d_btn_ok), [])
        d_btn_bad = _load_template(
            'none',
            layout_src=btn_base.format(extra='clip((192, -32, 240, 32), 0, 128, sym=False)'),
            items_src='',
        )['dump_data']()
        self.assertTrue(
            any('no clear standing activation space in front of button' in f
                for f in check.check_mechanics(d_btn_bad)),
            check.check_mechanics(d_btn_bad),
        )

        # 2. func_plat rider shaft headroom blocked by an overhead clip() brush
        plat_base = """
carve((-256, -128, 256, 128), 0, 256, 'hall', sym=False)
carve((-32, -32, 32, 32), -16, 0, 'pit', sym=False)
plat((-32, -32, 32, 32), 0, 128, sym=False)
{extra}
spawn(-128, 0, 0, 0, 's1', sym=False)
"""
        d_plat_ok = _load_template('none', layout_src=plat_base.format(extra=''), items_src='')['dump_data']()
        self.assertEqual(check.check_mechanics(d_plat_ok), [])
        d_plat_bad = _load_template(
            'none',
            layout_src=plat_base.format(extra='clip((-32, -32, 32, 32), 160, 224, sym=False)'),
            items_src='',
        )['dump_data']()
        self.assertTrue(
            any('rider shaft lacks >56-unit headroom through full lift travel' in f
                for f in check.check_mechanics(d_plat_bad)),
            check.check_mechanics(d_plat_bad),
        )

    def test_check_mechanics_clip_thin_4u_shim_does_not_falsely_fail(self):
        # Place both the teleporter exit (y=-8, hull y=-24..8) and button stance (y=-8, hull y=-24..8)
        # off-grid so their 32x32 footprints share grid cell row y=-32..-16 with the wall shims.
        # 4u shims have cell overlap 4*16 = 64 < 0.5*16*16 = 128 (stay open), while widening the same
        # shims to 8u hits the 0.5*C^2 threshold and must fail both checks.
        layout = """
carve((-256, -128, 384, 128), 0, 160, 'hall', sym=False)
carve((0, -32, 256, 32), 0, 128, 'corridor', sym=False)
fill((0, -128, 256, -32), 0, 160, 'wall', sym=False)
fill((0, 32, 256, 128), 0, 160, 'wall', sym=False)
teleporter((-224, -32, -160, 32), 0, 48, -8, 0, 0, sym=False)
clip((0, -32, 256, {shim_hi}), 0, 128, sym=False)
clip((0, 28, 256, 32), 0, 128, sym=False)
button((-256, -24, -240, 8), 32, 64, angle=180, target='d1', sym=False)
clip((-240, -32, -192, {shim_hi}), 0, 128, sym=False)
spawn(-128, 64, 0, 0, 's1', sym=False)
"""
        d_4u = _load_template('none', layout_src=layout.format(shim_hi=-28), items_src='')['dump_data']()
        self.assertEqual(check.check_mechanics(d_4u), [])
        self.assertEqual(check.check_map(d_4u, quiet=True)['mechanics'], [])

        # Positive control: widening those exact shims from 4u to 8u crosses 0.5*C^2 and fails both
        d_8u = _load_template('none', layout_src=layout.format(shim_hi=-24), items_src='')['dump_data']()
        f_8u = check.check_mechanics(d_8u)
        self.assertTrue(
            any('no clear standing activation space in front of button' in f for f in f_8u),
            f_8u,
        )
        self.assertTrue(
            any('destination lacks supported 32x32 / 56-unit player clearance' in f for f in f_8u),
            f_8u,
        )

    def test_check_mechanics_clip_guardrail_suppresses_near_drop_warning(self):
        # Exit at (0, -32, 96) facing +x sits 16u from a 96u lateral drop at y=-64 (< 48u margin).
        # Without a railing, check_mechanics() flags the nearby drop; a thick clip() guardrail
        # between the exit bbox and the drop blocks the walled-off ray in PLAYER_AIR.
        layout = """
carve((-256, -64, 384, 128), 96, 224, 'ledge', sym=False)
carve((-256, -192, 384, -64), 0, 224, 'pit', sym=False)
teleporter((-224, 0, -160, 64), 96, 0, -32, 96, 0, sym=False)
{extra}
spawn(-128, 64, 96, 0, 's1', sym=False)
"""
        d_open = _load_template('none', layout_src=layout.format(extra=''), items_src='')['dump_data']()
        f_open = check.check_mechanics(d_open)
        self.assertTrue(
            any('sits' in f and 'from exit bbox' in f for f in f_open),
            f_open,
        )
        d_guarded = _load_template(
            'none',
            layout_src=layout.format(extra='clip((-64, -64, 160, -48), 96, 160, sym=False)'),
            items_src='',
        )['dump_data']()
        self.assertEqual(check.check_mechanics(d_guarded), [])

    def test_check_mechanics_clip_stays_visual_only_for_backing_and_shootable_buttons(self):
        # 1. clip() behind a floating button must NOT satisfy is_solid() structural backing
        with self.subTest(case='button_backing'):
            layout_btn_back = """
carve((-256, -128, 256, 128), 0, 128, 'hall', sym=False)
button((0, -16, 16, 16), 32, 64, angle=0, target='d1', sym=False)
clip((16, -32, 48, 32), 0, 128, sym=False)
spawn(-128, 0, 0, 0, 's1', sym=False)
"""
            d_btn_back = _load_template('none', layout_src=layout_btn_back, items_src='')['dump_data']()
            f_btn_back = check.check_mechanics(d_btn_back)
            self.assertTrue(
                any('back face lacks full solid non-sky backing' in f for f in f_btn_back),
                f_btn_back,
            )

        # 2. clip() behind a breached tele_gate() backing wall or tele_recess() enclosure must NOT satisfy is_solid()
        with self.subTest(case='tele_gate_backing'):
            layout_gate_back = """
carve((-256, -256, 256, 256), 0, 192, 'hall', sym=False)
carve((-288, -64, -256, 64), 0, 192, 'breach', sym=False)
tele_gate(-256, 32, 0, 128, 0, 0, 180, side='-x', sym=False)
clip((-288, -64, -256, 64), 0, 192, sym=False)
spawn(0, 128, 0, 0, 's1', sym=False)
"""
            d_gate_back = _load_template('none', layout_src=layout_gate_back, items_src='')['dump_data']()
            f_gate_back = check.check_mechanics(d_gate_back)
            self.assertTrue(
                any('tele_gate backing wall breached' in f for f in f_gate_back),
                f_gate_back,
            )

        with self.subTest(case='tele_recess_enclosure'):
            layout_recess_back = """
carve((-256, -256, 256, 256), 0, 192, 'hall', sym=False)
carve((-352, -64, -320, 64), 0, 192, 'breach', sym=False)
tele_recess(-256, 32, 0, 128, 0, 0, 180, side='-x', sym=False)
clip((-352, -64, -320, 64), 0, 192, sym=False)
spawn(0, 128, 0, 0, 's1', sym=False)
"""
            d_recess_back = _load_template('none', layout_src=layout_recess_back, items_src='')['dump_data']()
            f_recess_back = check.check_mechanics(d_recess_back)
            self.assertTrue(
                any('tele_recess enclosure breached on back' in f for f in f_recess_back),
                f_recess_back,
            )

        # 3. Shootable func_button (health > 0) behind a thick clip() brush stays shootable (visual air)
        with self.subTest(case='shootable_button_exposure'):
            layout_shoot = """
carve((-256, -128, 256, 128), 0, 128, 'hall', sym=False)
button((240, -16, 256, 16), 32, 64, angle=0, health=10, target='d1', sym=False)
clip((208, -32, 240, 32), 0, 128, sym=False)
spawn(-128, 0, 0, 0, 's1', sym=False)
"""
            d_shoot = _load_template('none', layout_src=layout_shoot, items_src='')['dump_data']()
            self.assertEqual(check.check_mechanics(d_shoot), [])

    def test_carved_away_stairs_and_floating_clip_floors_detected(self):
        # 1. Clean upper-floor clipped stair with a lower room carved strictly beneath the stair
        #    (up to base=64 under steps [64..80]..[64..192], leaving the landing slab 48..64 intact)
        layout_clean = """
carve((-256, -128, 384, 128), 64, 320, 'upper', sym=False)
carve((-256, -128, 384, 128), -64, 48, 'lower', sym=False)
fill((256, -128, 384, 128), 64, 192, None, sym=False)
stairs(0, -128, 256, 128, 'x', 64, 192, run=32, base=64, sym=False, clip=True)
carve((0, -128, 256, 128), -64, 64, 'lower', sym=False)
spawn(-128, 0, 64, 0, 's1', sym=False)
spawn(320, 0, 192, 180, 's2', sym=False)
"""
        chk_clean = check.check_map(_load_template('none', layout_src=layout_clean, items_src='')['dump_data'](), quiet=True)
        self.assertEqual(chk_clean['blocked_stairs'], [])
        self.assertEqual(chk_clean['floating_clips'], [])

        # 2. Later carve() overlapping the middle of an earlier stairs(..., clip=True) removes
        #    visible step solids while leaving the CLIP ramp intact and flanking steps walkable.
        #    Both blocked_stairs (carved-away step cells in visual AIR) and floating_clips must flag it.
        layout_carved_clip = """
carve((-256, -128, 384, 128), 0, 256, 'hall', sym=False)
fill((256, -128, 384, 128), BOT, 128, None, sym=False)
stairs(0, -128, 256, 128, 'x', 0, 128, run=32, sym=False, clip=True)
carve((64, -64, 192, 64), 0, 256, 'hall', sym=False)
spawn(-128, 0, 0, 0, 's1', sym=False)
spawn(320, 0, 128, 180, 's2', sym=False)
"""
        chk_cc = check.check_map(_load_template('none', layout_src=layout_carved_clip, items_src='')['dump_data'](), quiet=True)
        self.assertTrue(
            any('step cell(s) carved away in visual geometry' in s and 'step(s) 2..5' in s
                for s in chk_cc['blocked_stairs']),
            chk_cc['blocked_stairs'],
        )
        self.assertEqual(len(chk_cc['floating_clips']), 1, chk_cc['floating_clips'])
        self.assertGreater(chk_cc['floating_clips'][0]['max_gap'], 24.0)
        self.assertEqual(chk_cc['floating_clips'][0]['x0'], 64)
        self.assertEqual(chk_cc['floating_clips'][0]['x1'], 192)

        # 3. Carved-away unclipped stair (clip=False) with flanking uncarved steps still satisfying BFS
        layout_carved_noclip = """
carve((-256, -128, 384, 128), 0, 256, 'hall', sym=False)
fill((256, -128, 384, 128), BOT, 128, None, sym=False)
stairs(0, -128, 256, 128, 'x', 0, 128, run=32, sym=False, clip=False)
carve((96, -32, 160, 32), 0, 256, 'hall', sym=False)
spawn(-128, 0, 0, 0, 's1', sym=False)
spawn(320, 0, 128, 180, 's2', sym=False)
"""
        chk_nc = check.check_map(_load_template('none', layout_src=layout_carved_noclip, items_src='')['dump_data'](), quiet=True)
        self.assertTrue(
            any('step cell(s) carved away in visual geometry' in s for s in chk_nc['blocked_stairs']),
            chk_nc['blocked_stairs'],
        )
        self.assertEqual(chk_nc['floating_clips'], [])

        # 4. Reversed Y-axis carved stair reports accurate step index
        layout_rev_y = """
carve((-128, -256, 128, 384), 0, 256, 'hall', sym=False)
fill((-128, -256, 128, 0), BOT, 64, None, sym=False)
stairs(-128, 0, 128, 128, 'y', 0, 64, run=32, rev=True, sym=False, clip=True)
carve((-64, 32, 64, 64), 0, 256, 'hall', sym=False)
spawn(0, 256, 0, 270, 's1', sym=False)
spawn(0, -128, 64, 90, 's2', sym=False)
"""
        chk_ry = check.check_map(_load_template('none', layout_src=layout_rev_y, items_src='')['dump_data'](), quiet=True)
        self.assertTrue(
            any('step cell(s) carved away in visual geometry' in s and 'missing solid at z=48' in s
                for s in chk_ry['blocked_stairs']),
            chk_ry['blocked_stairs'],
        )
        self.assertGreater(len(chk_ry['floating_clips']), 0)

        # 5. Standalone floating CLIP bridge over >24u open visual air vs <=24u low clip shelf
        layout_bridge = """
carve((-256, -128, 256, 128), 0, 256, 'hall', sym=False)
fill((-256, -128, -64, 128), BOT, 64, None, sym=False)
clip((-64, -64, 64, 64), 48, 64, sym=False)
spawn(-160, 0, 64, 0, 's1', sym=False)
spawn(160, 0, 0, 180, 's2', sym=False)
"""
        chk_br = check.check_map(_load_template('none', layout_src=layout_bridge, items_src='')['dump_data'](), quiet=True)
        self.assertEqual(len(chk_br['floating_clips']), 1, chk_br['floating_clips'])
        self.assertEqual(chk_br['floating_clips'][0]['max_gap'], 64.0)

        layout_low_shelf = """
carve((-256, -128, 256, 128), 0, 256, 'hall', sym=False)
clip((-64, -64, 64, 64), 0, 16, sym=False)
spawn(-160, 0, 0, 0, 's1', sym=False)
spawn(160, 0, 0, 180, 's2', sym=False)
"""
        chk_ls = check.check_map(_load_template('none', layout_src=layout_low_shelf, items_src='')['dump_data'](), quiet=True)
        self.assertEqual(chk_ls['floating_clips'], [])

        # 6. Plank bridge: flush CLIP over 16u-wide visible planks with 16u-wide gaps passes
        #    (a 32-wide player always overlaps an adjacent plank at the same height), while a
        #    wider 48u gap between planks leaves an unsupported center strip and IS flagged.
        layout_planks_ok = """
carve((-256, -128, 256, 128), 0, 256, 'hall', sym=False)
fill((-256, -128, -64, 128), BOT, 64, None, sym=False)
fill((64, -128, 256, 128), BOT, 64, None, sym=False)
fill((-48, -64, -32, 64), 48, 64, None, sym=False)
fill((-16, -64, 0, 64), 48, 64, None, sym=False)
fill((16, -64, 32, 64), 48, 64, None, sym=False)
fill((48, -64, 64, 64), 48, 64, None, sym=False)
clip((-64, -64, 64, 64), 48, 64, sym=False)
spawn(-160, 0, 64, 0, 's1', sym=False)
spawn(160, 0, 64, 180, 's2', sym=False)
"""
        chk_planks = check.check_map(_load_template('none', layout_src=layout_planks_ok, items_src='')['dump_data'](), quiet=True)
        self.assertEqual(chk_planks['floating_clips'], [])

        layout_planks_wide_gap = """
carve((-256, -128, 256, 128), 0, 256, 'hall', sym=False)
fill((-256, -128, -64, 128), BOT, 64, None, sym=False)
fill((64, -128, 256, 128), BOT, 64, None, sym=False)
fill((-48, -64, -16, 64), 48, 64, None, sym=False)
fill((32, -64, 64, 64), 48, 64, None, sym=False)
clip((-64, -64, 64, 64), 48, 64, sym=False)
spawn(-160, 0, 64, 0, 's1', sym=False)
spawn(160, 0, 64, 180, 's2', sym=False)
"""
        chk_wide = check.check_map(_load_template('none', layout_src=layout_planks_wide_gap, items_src='')['dump_data'](), quiet=True)
        self.assertEqual(len(chk_wide['floating_clips']), 1, chk_wide['floating_clips'])
        self.assertEqual(chk_wide['floating_clips'][0]['x0'], 0)
        self.assertEqual(chk_wide['floating_clips'][0]['x1'], 16)
        self.assertEqual(chk_wide['floating_clips'][0]['max_gap'], 64.0)


@unittest.skipUnless(HAS_NUMBA, 'numba required for vprofile Q1/Q2 CLIP tests')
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
            self.assertEqual(chk['floating_clips'], [])

    def test_vprofile_q2_flags_floating_playerclip_bridge_and_allows_ledges_and_glass(self):
        # West & east solid balconies at z=64 spanning x=0..192 and x=320..512 over open floor z=0
        base_brushes = _room_shell(0, 0, 0, 512, 256, 256) + [
            _solid(0, 0, 0, 192, 256, 64),
            _solid(320, 0, 0, 512, 256, 64),
        ]
        ents = [
            {'classname': 'worldspawn', 'message': 'q2 floating clip test'},
            {'classname': 'info_player_start', 'origin': '96 128 88', 'angle': '0'},
            {'classname': 'info_player_deathmatch', 'origin': '96 128 88', 'angle': '0'},
            {'classname': 'info_player_deathmatch', 'origin': '416 128 88', 'angle': '180'},
        ]
        with tempfile.TemporaryDirectory() as td:
            # 1. Bare balconies with no clip bridge -> balcony edge overhangs must NOT false-positive
            bp_clean = _write_q2_bsp(td, 'balconies_clean.bsp', base_brushes, ents)
            chk_clean = vprofile.profile(str(bp_clean), check_only=True, map_json=False)['_check']
            self.assertEqual(chk_clean['floating_clips'], [])

            # 2. Invisible PLAYERCLIP bridge (flush along y=0 wall!) spanning 64u over open visual air
            bp_float = _write_q2_bsp(
                td, 'floating_bridge.bsp',
                base_brushes + [_solid(192, 0, 48, 320, 128, 64, contents=_Q2_CLIP_CONTENTS)],
                ents,
            )
            res_float = vprofile.profile(str(bp_float), check_only=True, map_json=False)
            fc = res_float['_check']['floating_clips']
            self.assertEqual(len(fc), 1, fc)
            self.assertGreaterEqual(fc[0]['max_gap'], 64.0)
            self.assertGreaterEqual(fc[0]['area'], 4 * 16 * 16)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                vprofile.check_report(res_float)
            self.assertIn('FLOATING CLIP FLOOR:', buf.getvalue())

            # 3. Visible CONTENTS_WINDOW (glass) bridge across the same gap -> supported in MASK_SOLID
            bp_glass = _write_q2_bsp(
                td, 'glass_bridge.bsp',
                base_brushes + [_solid(192, 0, 48, 320, 128, 64, contents=trace.CONTENTS_WINDOW)],
                ents,
            )
            chk_glass = vprofile.profile(str(bp_glass), check_only=True, map_json=False)['_check']
            self.assertEqual(chk_glass['floating_clips'], [])

            # 4. PLAYERCLIP hovering <=16u over a solid visible step deck (as in stairs(..., clip=True))
            bp_backed = _write_q2_bsp(
                td, 'backed_clip.bsp',
                base_brushes + [
                    _solid(192, 0, 32, 320, 128, 48),
                    _solid(192, 0, 48, 320, 128, 64, contents=_Q2_CLIP_CONTENTS),
                ],
                ents,
            )
            chk_backed = vprofile.profile(str(bp_backed), check_only=True, map_json=False)['_check']
            self.assertEqual(chk_backed['floating_clips'], [])

    def test_vprofile_q2_allows_angled_pillar_edge_and_catches_flush_wall_clip(self):
        # 1. 45-degree chamfered solid pillar x in [192..320], y in [64..192], z in [0..64]
        #    with cut x + y >= 320 and NO clip brushes. Because Q2 scan_floors uses the full
        #    32x32 player box at +1/32 XY offset, the 4 cells on the diagonal edge x+y=288
        #    sit 0.0625u inside the 32u box boundary (which a 31.5u inset box falsely misses).
        inv = math.sqrt(0.5)
        pillar = {
            'mins': (192.0, 64.0, 0.0),
            'maxs': (320.0, 192.0, 64.0),
            'contents': trace.CONTENTS_SOLID,
            'sides': [
                ((-1.0, 0.0, 0.0), -192.0, 0),
                ((1.0, 0.0, 0.0), 320.0, 0),
                ((0.0, -1.0, 0.0), -64.0, 0),
                ((0.0, 1.0, 0.0), 192.0, 0),
                ((0.0, 0.0, -1.0), 0.0, 0),
                ((0.0, 0.0, 1.0), 64.0, 0),
                ((-inv, -inv, 0.0), -320.0 * inv, 0),
            ],
        }
        ents_pillar = [
            {'classname': 'worldspawn', 'message': 'q2 angled pillar'},
            {'classname': 'info_player_start', 'origin': '272 144 88', 'angle': '0'},
            {'classname': 'info_player_deathmatch', 'origin': '272 144 88', 'angle': '0'},
            {'classname': 'info_player_deathmatch', 'origin': '96 128 24', 'angle': '0'},
        ]
        with tempfile.TemporaryDirectory() as td:
            bp_pillar = _write_q2_bsp(
                td, 'angled_pillar.bsp',
                _room_shell(0, 0, 0, 512, 256, 256) + [pillar],
                ents_pillar,
            )
            G = vprofile.build_floor_graph(str(bp_pillar))
            diag_nodes = [
                n for n, (i, j, f) in enumerate(G['nodes'])
                if G['R'][n] and 60.0 < f < 68.0 and (G['cxy'](i, j)[0] + G['cxy'](i, j)[1]) == 288
            ]
            self.assertGreaterEqual(len(diag_nodes), 4, 'expected reachable cells right on the 45-deg edge')
            chk_pillar = vprofile.profile(str(bp_pillar), check_only=True, map_json=False)['_check']
            self.assertEqual(chk_pillar['floating_clips'], [])

            # 2. Positive control: full 32u box must STILL flag a floating PLAYERCLIP bridge
            #    running flush against a solid side wall at y=8 (1/32u from player -y face at y=8.03125).
            bp_flush = _write_q2_bsp(
                td, 'flush_wall_clip.bsp',
                _room_shell(0, 0, 0, 512, 256, 256) + [
                    _solid(0, 0, 0, 512, 8, 256),        # side wall flush with y=24 cell's -y box face
                    _solid(0, 8, 0, 192, 256, 64),       # west balcony
                    _solid(320, 8, 0, 512, 256, 64),     # east balcony
                    _solid(192, 8, 48, 320, 48, 64, contents=_Q2_CLIP_CONTENTS),  # narrow clip strip flush along y=8 wall
                ],
                [
                    {'classname': 'worldspawn', 'message': 'q2 flush wall clip'},
                    {'classname': 'info_player_start', 'origin': '96 128 88', 'angle': '0'},
                    {'classname': 'info_player_deathmatch', 'origin': '96 128 88', 'angle': '0'},
                    {'classname': 'info_player_deathmatch', 'origin': '416 128 88', 'angle': '180'},
                ],
            )
            fc_flush = vprofile.profile(str(bp_flush), check_only=True, map_json=False)['_check']['floating_clips']
            self.assertEqual(len(fc_flush), 1, fc_flush)
            self.assertGreaterEqual(fc_flush[0]['max_gap'], 64.0)
            self.assertLessEqual(fc_flush[0]['y0'], 16)

    def test_vprofile_q1_flags_floating_clip_bridge_and_allows_ledges_and_backed_clips(self):
        room = (0.0, 0.0, 0.0, 512.0, 256.0, 256.0)
        balconies = [
            (0.0, 0.0, 0.0, 192.0, 256.0, 64.0),
            (320.0, 0.0, 0.0, 512.0, 256.0, 64.0),
        ]
        spawns = [(96.0, 128.0, 88.0), (416.0, 128.0, 88.0)]
        with tempfile.TemporaryDirectory() as td:
            # 1. Bare balconies without clip -> overhang cells must NOT false-positive
            p_clean = os.path.join(td, 'q1_clean.bsp')
            _write_synthetic_bsp(p_clean, room=room, world_boxes=balconies, spawns=spawns)
            chk_clean = vprofile.profile(p_clean, check_only=True, map_json=False)['_check']
            self.assertEqual(chk_clean['floating_clips'], [])

            # 2. Invisible hull-1-only CLIP bridge (flush against y=0 wall) 64u over open hull-0 air
            p_float = os.path.join(td, 'q1_float.bsp')
            _write_synthetic_bsp(
                p_float, room=room, world_boxes=balconies,
                clip_boxes=[(192.0, 0.0, 48.0, 320.0, 128.0, 64.0)],
                spawns=spawns,
            )
            res_float = vprofile.profile(p_float, check_only=True, map_json=False)
            fc = res_float['_check']['floating_clips']
            self.assertEqual(len(fc), 1, fc)
            self.assertGreaterEqual(fc[0]['max_gap'], 63.0)
            self.assertGreaterEqual(fc[0]['area'], 4 * 16 * 16)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                vprofile.check_report(res_float)
            self.assertIn('FLOATING CLIP FLOOR:', buf.getvalue())

            # 3. Hull-1 CLIP <=16u over hull-0 solid deck (as in stairs(..., clip=True)) -> clean
            p_backed = os.path.join(td, 'q1_backed.bsp')
            _write_synthetic_bsp(
                p_backed, room=room,
                world_boxes=balconies + [(192.0, 0.0, 32.0, 320.0, 128.0, 48.0)],
                clip_boxes=[(192.0, 0.0, 48.0, 320.0, 128.0, 64.0)],
                spawns=spawns,
            )
            chk_backed = vprofile.profile(p_backed, check_only=True, map_json=False)['_check']
            self.assertEqual(chk_backed['floating_clips'], [])

    def test_vprofile_q1_allows_angled_pillar_edge_and_thin_beam_and_catches_flush_wall_clip(self):
        room = (0.0, 0.0, 0.0, 512.0, 256.0, 256.0)
        inv = math.sqrt(0.5)
        with tempfile.TemporaryDirectory() as td:
            # 1. 45-degree rotated diamond pillar |x-256| + |y-128| <= 64, z in [0..64],
            #    with axial corner bevels and NO clip brushes. Hull-1 bevel expansion produces
            #    reachable cells along the diagonal edge (e.g. (296, 184)) whose nearest strictly
            #    interior hull-0 point sits >16u away (~16.5u, within 20u).
            cx, cy, r = 256.0, 128.0, 64.0
            diamond = [
                (-1.0, 0.0, 0.0, -(cx - r)),
                (1.0, 0.0, 0.0, cx + r),
                (0.0, -1.0, 0.0, -(cy - r)),
                (0.0, 1.0, 0.0, cy + r),
                (0.0, 0.0, -1.0, 0.0),
                (0.0, 0.0, 1.0, 64.0),
                (inv, inv, 0.0, (cx + cy + r) * inv),
                (inv, -inv, 0.0, (cx - cy + r) * inv),
                (-inv, inv, 0.0, (-cx + cy + r) * inv),
                (-inv, -inv, 0.0, (-cx - cy + r) * inv),
            ]
            p_ang = os.path.join(td, 'q1_angled.bsp')
            _write_synthetic_bsp(
                p_ang, room=room, world_brushes=[diamond],
                spawns=[(256.0, 128.0, 88.0), (64.0, 128.0, 24.0)],
            )
            G_ang = vprofile.build_floor_graph(p_ang)
            diag_edge = [
                n for n, (i, j, f) in enumerate(G_ang['nodes'])
                if G_ang['R'][n] and 60.0 < f < 68.0
                and abs(G_ang['cxy'](i, j)[0] - cx) + abs(G_ang['cxy'](i, j)[1] - cy) >= 96.0
            ]
            self.assertGreater(len(diag_edge), 0, 'expected reachable cells at the diamond hull-1 edge')
            chk_ang = vprofile.profile(p_ang, check_only=True, map_json=False)['_check']
            self.assertEqual(chk_ang['floating_clips'], [])

            # 2. Thin 4u-wide visible solid beam (y=122..126, z=48..64, NO clip brushes) bridging
            #    west/east decks at z=64: falls strictly between coarse 8u sample points but must
            #    pass under the 2u-stepped search.
            p_beam = os.path.join(td, 'q1_thin_beam.bsp')
            _write_synthetic_bsp(
                p_beam, room=room,
                world_boxes=[
                    (0.0, 0.0, 0.0, 128.0, 256.0, 64.0),
                    (384.0, 0.0, 0.0, 512.0, 256.0, 64.0),
                    (128.0, 122.0, 48.0, 384.0, 126.0, 64.0),
                ],
                spawns=[(64.0, 128.0, 88.0), (448.0, 128.0, 88.0)],
            )
            G_beam = vprofile.build_floor_graph(p_beam)
            beam_nodes = [
                n for n, (i, j, f) in enumerate(G_beam['nodes'])
                if G_beam['R'][n] and 60.0 < f < 68.0 and 160.0 <= G_beam['cxy'](i, j)[0] <= 352.0
            ]
            self.assertGreater(len(beam_nodes), 10, 'expected reachable cells spanning the 4u beam')
            chk_beam = vprofile.profile(p_beam, check_only=True, map_json=False)['_check']
            self.assertEqual(chk_beam['floating_clips'], [])

            # 3. Sloped-top corbeled visible ledge (NO clip brushes): top rises 0.65:1 inward
            #    from (x=184, z=64) over a slightly tapered 1:20 face so the nearest 2u interior
            #    hull-0 column at x=182 has top z=65.3 (~f + 1.18u), which wall exclusion at
            #    f + 1.5 accepts as floor support rather than misclassifying as a side wall.
            s_top = 0.65
            n_top = math.sqrt(s_top * s_top + 1.0)
            t_face = 0.05
            n_face = math.sqrt(1.0 + t_face * t_face)
            corbel_ledge = [
                (-1.0, 0.0, 0.0, 0.0),
                (1.0 / n_face, 0.0, -t_face / n_face, (184.0 - t_face * 64.0) / n_face),
                (0.0, -1.0, 0.0, 0.0),
                (0.0, 1.0, 0.0, 256.0),
                (0.0, 0.0, -1.0, 0.0),
                (0.0, 0.0, 1.0, 128.0),
                (s_top / n_top, 0.0, 1.0 / n_top, (64.0 + s_top * 184.0) / n_top),
            ]
            p_slope = os.path.join(td, 'q1_sloped_ledge.bsp')
            _write_synthetic_bsp(
                p_slope, room=room, world_brushes=[corbel_ledge],
                spawns=[(64.0, 128.0, 152.0), (320.0, 128.0, 24.0)],
            )
            G_slope = vprofile.build_floor_graph(p_slope)
            slope_edge = [
                n for n, (i, j, f) in enumerate(G_slope['nodes'])
                if G_slope['R'][n] and 60.0 < f < 68.0 and G_slope['cxy'](i, j)[0] == 200
            ]
            self.assertGreaterEqual(len(slope_edge), 10, 'expected reachable cells along the sloped ledge edge')
            chk_slope = vprofile.profile(p_slope, check_only=True, map_json=False)['_check']
            self.assertEqual(chk_slope['floating_clips'], [])

            # 4. Positive control: a floating CLIP strip running flush along a full-height side wall
            #    (wall at y=0..8, clip at y=8..48 -> wall sits within 16u..20u of the player center)
            #    must STILL be flagged because points solid at f + 1.5 are excluded as walls.
            p_wall = os.path.join(td, 'q1_flush_wall_clip.bsp')
            _write_synthetic_bsp(
                p_wall, room=room,
                world_boxes=[
                    (0.0, 0.0, 0.0, 512.0, 8.0, 256.0),
                    (0.0, 8.0, 0.0, 192.0, 256.0, 64.0),
                    (320.0, 8.0, 0.0, 512.0, 256.0, 64.0),
                ],
                clip_boxes=[(192.0, 8.0, 48.0, 320.0, 48.0, 64.0)],
                spawns=[(96.0, 128.0, 88.0), (416.0, 128.0, 88.0)],
            )
            fc_wall = vprofile.profile(p_wall, check_only=True, map_json=False)['_check']['floating_clips']
            self.assertEqual(len(fc_wall), 1, fc_wall)
            self.assertGreaterEqual(fc_wall[0]['max_gap'], 64.0)
            self.assertLessEqual(fc_wall[0]['y0'], 16)

    def test_vprofile_exact_24u_gap_passes_and_25u_gap_flags_in_q1_and_q2(self):
        # Threshold is strictly `> 24u` (matching check.py and docs): a CLIP/PLAYERCLIP floor
        # sitting exactly 24u above a visible deck must pass, while 25u must be flagged.
        room = (0.0, 0.0, 0.0, 512.0, 256.0, 256.0)
        balconies = [(0.0, 0.0, 0.0, 192.0, 256.0, 64.0), (320.0, 0.0, 0.0, 512.0, 256.0, 64.0)]
        q1_spawns = [(96.0, 128.0, 88.0), (416.0, 128.0, 88.0)]
        q2_ents = [
            {'classname': 'worldspawn', 'message': 'exact 24u boundary'},
            {'classname': 'info_player_start', 'origin': '96 128 88', 'angle': '0'},
            {'classname': 'info_player_deathmatch', 'origin': '96 128 88', 'angle': '0'},
            {'classname': 'info_player_deathmatch', 'origin': '416 128 88', 'angle': '180'},
        ]
        with tempfile.TemporaryDirectory() as td:
            for gap, expect_flag in ((24, False), (25, True)):
                deck_z = 64.0 - gap
                with self.subTest(game='q1', gap=gap):
                    p1 = os.path.join(td, f'q1_gap_{gap}.bsp')
                    _write_synthetic_bsp(
                        p1, room=room,
                        world_boxes=balconies + [(192.0, 0.0, 0.0, 320.0, 256.0, deck_z)],
                        clip_boxes=[(192.0, 0.0, 48.0, 320.0, 128.0, 64.0)],
                        spawns=q1_spawns,
                    )
                    fc1 = vprofile.profile(p1, check_only=True, map_json=False)['_check']['floating_clips']
                    if expect_flag:
                        self.assertEqual(len(fc1), 1, fc1)
                        self.assertAlmostEqual(fc1[0]['max_gap'], 25.0, places=0)
                    else:
                        self.assertEqual(fc1, [])
                with self.subTest(game='q2', gap=gap):
                    p2 = _write_q2_bsp(
                        td, f'q2_gap_{gap}.bsp',
                        _room_shell(0, 0, 0, 512, 256, 256) + [
                            _solid(0, 0, 0, 192, 256, 64),
                            _solid(320, 0, 0, 512, 256, 64),
                            _solid(192, 0, 0, 320, 256, deck_z),
                            _solid(192, 0, 48, 320, 128, 64, contents=_Q2_CLIP_CONTENTS),
                        ],
                        q2_ents,
                    )
                    fc2 = vprofile.profile(str(p2), check_only=True, map_json=False)['_check']['floating_clips']
                    if expect_flag:
                        self.assertEqual(len(fc2), 1, fc2)
                        self.assertAlmostEqual(fc2[0]['max_gap'], 25.0, places=0)
                    else:
                        self.assertEqual(fc2, [])


if __name__ == '__main__':
    unittest.main()
