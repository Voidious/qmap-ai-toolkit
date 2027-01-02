"""Unit and regression tests for non-box architectural primitives (template/_core.py, _out.py, check.py).

Self-contained: no ericw-tools/qbsp binaries or external BSPs required.
Run from the repository root:
    python3 -m unittest discover -s tests
"""
import contextlib
import io
import json
import math
import pathlib
import re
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
import collide_cmp  # noqa: E402
import texcheck  # noqa: E402
from _helpers import (  # noqa: E402, F401
    _build_and_dump,
    _dump_template_data,
    _load_template,
    _parse_map_clean,
)


class TestSlopedAndVaultedCeilings(unittest.TestCase):
    def test_sloped_gable_barrel_and_pendant_lamps(self):
        layout = """
carve((-256, -256, 256, 256), 0, 384, 'hall', sym=False)
gable_ceil((-256, -256, 256, 256), 'x', 256, 384, sym=False)
room_lamps((-256, -256, 256, 256), 384, step=256, value=400, sym=False)

carve((256, -64, 384, 64), 0, 160, 'hall', door=True, sym=False)
carve((384, -192, 768, 192), 0, 288, 'vault', sym=False)
barrel_vault((384, -192, 768, 192), 'y', 192, 288, segs=6, sym=False)
room_lamps((384, -192, 768, 192), 288, step=256, value=380, sym=False)

carve((-384, -128, -256, 128), 0, 256, 'overhang', sym=False)
sloped_ceil((-384, -128, -256, 128), 'x', 160, 224, top_z=256, sym=False)
room_lamps((-384, -128, -256, 128), 256, step=128, value=320, sym=False)

spawn(-128, 0, 0, 0, 's1', sym=False)
spawn(576, 0, 0, 180, 's2', sym=False)
"""
        ns = _load_template('none', layout_src=layout, items_src='')
        # Every ceiling lamp under sloped/vaulted ceilings must hang below the roof, never clip into it
        self.assertGreater(len(ns['PENDANT_LAMPS']), 0)
        for px, py, z_mount, z_stem_top in ns['PENDANT_LAMPS']:
            # Verify pendant mount does not exceed actual ceiling height over its 32x32 footprint
            ceil_ref = 384 if -256 <= px <= 256 else (288 if px >= 384 else 256)
            roof_min = ns['ceil_height_at'](px, py, ceil_ref, half=16)
            self.assertLessEqual(z_mount, roof_min + 1e-6)
            self.assertGreaterEqual(z_stem_top, z_mount)
        # Every light point must sit strictly below the sloped roof at its (x, y)
        for lx, ly, lz, *_ in ns['lights']:
            ceil_ref = 384 if -256 <= lx <= 256 else (288 if lx >= 384 else 256)
            roof_pt = ns['ceil_height_at'](lx, ly, ceil_ref, half=0)
            self.assertLess(lz, roof_pt - 16)
        with tempfile.TemporaryDirectory() as td:
            mp, _, data = _build_and_dump(ns, td)
            _, warnings, _ = _parse_map_clean(mp)
            self.assertEqual(warnings, [])
            chk = check.check_map(data, quiet=True)
            self.assertEqual(chk['problems'], [])
            self.assertEqual(chk['traps'], [])
            # Verify continuous V UV across barrel vault facets
            faces, _, _ = texcheck.map_data(mp)
            vault_undersides = [
                f for f in faces
                if -0.999 < f.normal[2] < -0.05 and f.vertices[:, 0].min() >= 383.5 and f.vertices[:, 0].max() <= 768.5
            ]
            self.assertEqual(len(vault_undersides), 6)
            vault_undersides.sort(key=lambda f: f.vertices[:, 1].mean())
            for a, b in zip(vault_undersides, vault_undersides[1:]):
                # Find shared edge y between consecutive facets
                shared_y = a.vertices[:, 1].max()
                pt_z = a.vertices[a.vertices[:, 1].argmax(), 2]
                pt = [[576.0, float(shared_y), float(pt_z)]]
                va = float(a.uv(pt)[0, 1])
                vb = float(b.uv(pt)[0, 1])
                self.assertAlmostEqual(va, vb, places=2)

    def test_sloped_ceil_symmetry_modes(self):
        layout = """
carve((-256, -256, 256, 256), 0, 320, 'mid', sym=False)
carve((256, -64, 384, 64), 0, 160, 'mid', door=True)
carve((384, -256, 768, 256), 0, 320, 'wing')
sloped_ceil((384, -256, 768, 256), 'x', 224, 320)
room_lamps((384, -256, 768, 256), 320, step=256, value=380)
spawn(576, 0, 0, 180, 'w')
"""
        for sym in ('rotate', 'mirror'):
            ns = _load_template(sym, layout_src=layout, items_src='')
            self.assertEqual(len(ns['SLOPED_CEILS']), 2)
            orig, copy = ns['SLOPED_CEILS']
            # In both rotate and mirror, x-axis slope flips sign (-1) on the x < 0 copy
            self.assertEqual(orig[2], 1)
            self.assertEqual(copy[2], -1)
            # Height at inner edge (+384 and -384) must match z_lo (224); outer edge (+/-768) = 320
            self.assertAlmostEqual(ns['ceil_height_at'](384 + 16, 0, 320, half=0),
                                   ns['ceil_height_at'](-384 - 16, 0, 320, half=0), places=2)
            with tempfile.TemporaryDirectory() as td:
                mp, _, data = _build_and_dump(ns, td)
                _, warnings, _ = _parse_map_clean(mp)
                self.assertEqual(warnings, [])
                chk = check.check_map(data, quiet=True)
                self.assertEqual(chk['problems'], [])

    def test_direct_lamp_under_low_slope_warns_while_room_lamps_skips(self):
        # room_lamps() skips spots with < 96u headroom under a low eave; direct lamp() still places
        # the pendant but emits a stderr note so low-eave mistakes aren't silent.
        layout_room = """
carve((-128, -128, 128, 128), 0, 128, 'low', sym=False)
sloped_ceil((-128, -128, 128, 128), 'x', 64, 96, top_z=128, sym=False)
room_lamps((-128, -128, 128, 128), 128, step=128, value=300, sym=False)
"""
        err1 = io.StringIO()
        with contextlib.redirect_stderr(err1):
            ns1 = _load_template('none', layout_src=layout_room, items_src='')
        self.assertEqual(ns1['PENDANT_LAMPS'], [])
        self.assertIn('placed 0 lamps', err1.getvalue())

        layout_direct = """
carve((-128, -128, 128, 128), 0, 128, 'low', sym=False)
sloped_ceil((-128, -128, 128, 128), 'x', 64, 96, top_z=128, sym=False)
lamp(0, 0, 128, value=300, sym=False)
"""
        err2 = io.StringIO()
        with contextlib.redirect_stderr(err2):
            ns2 = _load_template('none', layout_src=layout_direct, items_src='')
        self.assertEqual(len(ns2['PENDANT_LAMPS']), 1)
        self.assertIn('headroom (< 96)', err2.getvalue())

    def test_direct_lamp_warns_and_flags_when_floating_or_under_sky(self):
        # 1. Valid flush direct lamp() under solid non-sky ceiling: silent and check.py clean.
        layout_ok = """
carve((-256, -256, 256, 256), 0, 256, 'hall', sym=False)
spawn(-128, 0, 0, 0, 's1', sym=False)
lamp(0, 0, 256, value=360, sym=False)
"""
        err_ok = io.StringIO()
        with contextlib.redirect_stderr(err_ok):
            ns_ok = _load_template('none', layout_src=layout_ok, items_src='')
        self.assertEqual(err_ok.getvalue(), '')
        with tempfile.TemporaryDirectory() as td:
            _, _, data_ok = _build_and_dump(ns_ok, td, 'lamp_ok')
        self.assertEqual(check.check_map(data_ok, quiet=True)['floating_solids'], [])

        # 2. Direct lamp() floating below ceiling (ceil=192 in z=256 room) and under open sky /
        #    oculus: emits stderr notes pointing to point_light() AND check.py flags both as
        #    FLOATING SOLIDS with mat=['lamp'].
        layout_bad = """
carve((-256, -256, 256, 256), 0, 256, 'hall', sym=False)
oculus((64, -64, 192, 64), 256, sym=False)
spawn(-128, -128, 0, 0, 's1', sym=False)
lamp(-128, 0, 192, value=320, sym=False)
lamp(128, 0, 256, value=320, sym=False)
lamp(64, 0, 256, value=320, sym=False)
"""
        err_bad = io.StringIO()
        with contextlib.redirect_stderr(err_bad):
            ns_bad = _load_template('none', layout_src=layout_bad, items_src='')
        notes = err_bad.getvalue()
        self.assertIn('floating below ceiling', notes)
        self.assertIn('under open sky', notes)
        self.assertIn('point_light()', notes)
        with tempfile.TemporaryDirectory() as td:
            _, _, data_bad = _build_and_dump(ns_bad, td, 'lamp_bad')
        chk_bad = check.check_map(data_bad, quiet=True)
        self.assertEqual(
            [(r['x0'], r['y0'], r['z0'], r['z1'], r['mats']) for r in chk_bad['floating_solids']],
            [
                (-144, -16, 184, 192, ['lamp']),
                (48, -16, 248, 256, ['lamp']),
                (112, -16, 248, 256, ['lamp']),
            ],
        )

        # 3. Replacing those mid-air / open-sky lights with point_light() emits zero 'lamp'
        #    brushes, zero stderr notes, and zero floating_solids findings.
        layout_pl = """
carve((-256, -256, 256, 256), 0, 256, 'hall', sym=False)
oculus((64, -64, 192, 64), 256, sym=False)
spawn(-128, -128, 0, 0, 's1', sym=False)
point_light(-128, 0, 152, 320, color='1 0.45 0.15', sym=False)
point_light(128, 0, 216, 320, sym=False)
"""
        err_pl = io.StringIO()
        with contextlib.redirect_stderr(err_pl):
            ns_pl = _load_template('none', layout_src=layout_pl, items_src='')
        self.assertEqual(err_pl.getvalue(), '')
        with tempfile.TemporaryDirectory() as td:
            _, _, data_pl = _build_and_dump(ns_pl, td, 'lamp_pl')
        self.assertEqual(check.check_map(data_pl, quiet=True)['floating_solids'], [])

    def test_gable_and_sloped_ceil_walls_do_not_leak_ceiling_texture_or_course_seams(self):
        from test_texcheck import write_wad
        layout = """
carve((-256, -192, 256, 192), -64, 416, 'nave', sym=False, grammar='ribbed')
gable_ceil((-256, -192, 256, 192), 'y', 304, 416, sym=False)
carve((-384, -192, -256, 192), 128, 352, 'alcove', sym=False, grammar='ashlar')
sloped_ceil((-384, -192, -256, 192), 'x', 256, 352, sym=False)
spawn(0, 0, -64, 0, 's1', sym=False)
"""
        ns = _load_template('none', layout_src=layout, items_src='')
        nave_ceil_tex = ns['textures']('wall', 'nave', 'wall')[1]
        nave_wall_tex = ns['textures']('wall', 'nave', 'wall')[2]
        # No wall brush bordering the gable room may emit nave_ceil_tex on a side face
        # or emit a cornice trim cut along the sloped-ceiling top band.
        checked_east = 0
        checked_west = 0
        for i, j, a, b, kind, _top, _bot, faces in ns['detail_pieces']():
            if kind != 'wall':
                continue
            wx = ns['XMIN'] + i * ns['C']
            wy = ns['YMIN'] + j * ns['C']
            # East wall of 'nave' sits at wx == 256 (west face faces[1] at x = 256 faces 'nave')
            if wx == 256 and -192 <= wy < 192 and b > 304 and a < 416:
                checked_east += 1
                self.assertIsNotNone(faces[1], f'expected west face textured at ({wx},{wy}) {a}..{b}')
                self.assertEqual(faces[1][0], nave_wall_tex,
                                 f'gable east wall leaked {faces[1]} at ({wx},{wy}) {a}..{b}')
                self.assertNotEqual(faces[1][0], nave_ceil_tex)
                self.assertNotEqual(faces[1][0], 'bk_trim', 'gable wall must keep nocap=True')
            # Upper west wall above 'alcove' sits at wx == -272 (east face faces[0] at x = -256 faces 'nave')
            if wx == -272 and -192 <= wy < 192 and b > 352 and a < 416:
                checked_west += 1
                self.assertIsNotNone(faces[0], f'expected east face textured at ({wx},{wy}) {a}..{b}')
                self.assertEqual(faces[0][0], nave_wall_tex,
                                 f'gable west wall leaked {faces[0]} at ({wx},{wy}) {a}..{b}')
                self.assertNotEqual(faces[0][0], nave_ceil_tex)
                self.assertNotEqual(faces[0][0], 'bk_trim', 'gable wall must keep nocap=True')
        self.assertGreater(checked_east, 0)
        self.assertGreater(checked_west, 0)

        with tempfile.TemporaryDirectory() as td:
            mp, _, _ = _build_and_dump(ns, td, 'gable_walls')
            faces, _, _ = texcheck.map_data(mp)
            texs = {f.texture: (128, 128) for f in faces}
            wad_path = pathlib.Path(td) / 'gable_walls.wad'
            write_wad(wad_path, texs)
            report = texcheck.audit(mp, wad_paths=(str(wad_path),))
            course_hits = [f for f in report['findings'] if f['code'] == 'wall-course']
            self.assertEqual(course_hits, [], f'gable/sloped wall-course findings: {course_hits}')


class TestArchesTrussesAndButtresses(unittest.TestCase):
    def test_arch_door_headroom_guard_and_illusionary_trim(self):
        # Reject spring height <= z0 + 56 (exact 56u compiles solid in qbsp hull 1)
        for z1 in (96, 104):  # z_spring = 48 (< 56) and 56 (== 56)
            bad_layout = f"""
carve((-256, -256, 256, 256), 0, 256, 'a', sym=False)
arch_door((256, -64, 384, 64), 'y', 0, {z1}, 'a', arch_h=48, sym=False)
"""
            with self.subTest(z1=z1), self.assertRaises(AssertionError):
                _load_template('none', layout_src=bad_layout, items_src='')

        # Spring height strictly > z0 + 56 (e.g. z1=112, arch_h=48 -> z_spring=64) succeeds
        ok_layout = """
carve((-256, -256, 256, 256), 0, 256, 'a', sym=False)
arch_door((256, -64, 384, 64), 'y', 0, 112, 'a', arch_h=48, sym=False)
"""
        _load_template('none', layout_src=ok_layout, items_src='')

        # trim=True vs trim=False must have IDENTICAL collision (trim is func_detail_illusionary)
        base = """
carve((-256, -256, 256, 256), 0, 256, 'a', sym=False)
carve((384, -256, 768, 256), 0, 256, 'b', sym=False)
arch_door((256, -64, 384, 64), 'y', 0, 160, 'a', arch_h=48, trim={trim}, sym=False)
spawn(0, 0, 0, 0, 's1', sym=False)
spawn(576, 0, 0, 180, 's2', sym=False)
"""
        ns_plain = _load_template('none', layout_src=base.format(trim=False), items_src='')
        ns_trim = _load_template('none', layout_src=base.format(trim=True), items_src='')
        with tempfile.TemporaryDirectory() as td:
            m1, _, _ = _build_and_dump(ns_plain, td, 'plain')
            m2, _, _ = _build_and_dump(ns_trim, td, 'trim')
            b1, w1, _ = _parse_map_clean(m1)
            b2, w2, _ = _parse_map_clean(m2)
            self.assertEqual(w1, [])
            self.assertEqual(w2, [])
            for cls, label, differs, space in collide_cmp.CLASSES[:2]:
                diff, _, msg, _ = collide_cmp.compare(b1[cls], b2[cls], 8, cls, label, differs, space)
                self.assertFalse(diff, msg)

    def test_truss_and_buttress_v41_collision_policy(self):
        # Overhead truss >= floor + 96 defaults to solid; low truss (< floor + 96) defaults to non-solid
        layout = """
carve((-384, -384, 384, 384), 0, 384, 'hall', sym=False)
truss((-384, -12, 384, 12), 'x', 256, 384, beam_h=16, knee=32, sym=False)
truss((-384, 116, 384, 140), 'x', 80, 96, beam_h=16, knee=0, sym=False)
buttress((-384, -256, -352, -192), '-x', 0, 224, top_depth=8, solid=True, sym=False)
buttress((-384, 192, -352, 256), '-x', 0, 224, top_depth=8, solid=False, sym=False)
buttress((352, -256, 384, -192), '+x', 192, 320, top_depth=0, taper='bottom', solid=True, sym=False)
room_lamps((-384, -384, 384, 384), 384, step=256, value=450, sym=False)
spawn(-192, -192, 0, 45, 's1', sym=False)
spawn(-64, 64, 0, 315, 's2', sym=False)
"""
        ns = _load_template('none', layout_src=layout, items_src='')
        self.assertTrue(ns['TRUSSES'][0][-1])    # high truss (256 - 32 = 224 >= 96) -> solid
        self.assertFalse(ns['TRUSSES'][1][-1])   # low beam (80 < 96) -> non-solid func_detail_illusionary
        # No ceiling lamp may overlap the overhead trusses
        for lx, ly, lz, *_ in ns['lights']:
            self.assertFalse(ns['_truss_hits'](lx, ly, lz - 8, lz + 40, half=16))
        with tempfile.TemporaryDirectory() as td:
            mp, _, data = _build_and_dump(ns, td)
            _, warnings, _ = _parse_map_clean(mp)
            self.assertEqual(warnings, [])
            chk = check.check_map(data, quiet=True)
            self.assertEqual(chk['problems'], [])
            self.assertEqual(chk['traps'], [])

    def test_truss_piecewise_knee_solidity_and_solid_knee_standins(self):
        # Reproduce tdm_canal_b2 NE Belfry: adding a 16u mid-span RA dais (z=256..272) beneath a
        # z_bot=384, knee=32 overhead truss must NOT flip solid=None to False (span clearance
        # 384 - 272 = 112 >= 96; end knee clearance 352 - 256 = 96 >= 96).
        layout_mid = """
carve((640, 480, 960, 960), 256, 448, 'belfry', sym=False)
fill((736, 640, 832, 736), 256, 272, 'stand', sym=False)
truss((768, 480, 800, 960), 'y', 384, 432, beam_h=24, knee=32, sym=False)
"""
        ns_mid = _load_template('none', layout_src=layout_mid, items_src='')
        self.assertTrue(ns_mid['TRUSSES'][0][-1])

        # Solid knee wedges must write conservative 'ceil_slope' stand-ins in cols at the two ends
        # and only [z_bot, z_bot + beam_h] in the mid-span.
        cols = ns_mid['cols']
        C, XMIN, YMIN = ns_mid['C'], ns_mid['XMIN'], ns_mid['YMIN']
        ci = int((768 - XMIN) // C)
        def slope_spans(y_world):
            cj = int((y_world - YMIN) // C)
            return [(a, b) for a, b, m in cols[ci][cj] if m == 'ceil_slope']
        self.assertIn((352, 384), slope_spans(480))   # low end cell 0: c_near=0 -> 352..384
        self.assertIn((384, 408), slope_spans(480))
        self.assertIn((368, 384), slope_spans(496))   # low end cell 1: c_near=16 -> 368..384
        self.assertEqual(slope_spans(672), [(384, 408)])  # mid-span: tie beam only
        self.assertIn((368, 384), slope_spans(928))   # high end cell 1: c_near=16 -> 368..384
        self.assertIn((352, 384), slope_spans(944))   # high end cell 0: c_near=0 -> 352..384

        # Same piecewise check along axis='x'
        layout_x = """
carve((480, 640, 960, 960), 256, 448, 'belfry', sym=False)
fill((640, 736, 736, 832), 256, 272, 'stand', sym=False)
truss((480, 768, 960, 800), 'x', 384, 432, beam_h=24, knee=32, sym=False)
"""
        ns_x = _load_template('none', layout_src=layout_x, items_src='')
        self.assertTrue(ns_x['TRUSSES'][0][-1])

        # A 16u plinth directly beneath either end knee reduces knee clearance to 352 - 272 = 80 < 96 -> non-solid
        for label, plinth_rect in (
            ('low_end', '(752, 480, 816, 512)'),
            ('high_end', '(752, 928, 816, 960)'),
        ):
            layout_end = f"""
carve((640, 480, 960, 960), 256, 448, 'belfry', sym=False)
fill({plinth_rect}, 256, 272, 'stand', sym=False)
truss((768, 480, 800, 960), 'y', 384, 432, beam_h=24, knee=32, sym=False)
"""
            with self.subTest(end=label):
                ns_end = _load_template('none', layout_src=layout_end, items_src='')
                self.assertFalse(ns_end['TRUSSES'][0][-1])

        # A tall mid-span plinth where z_bot < fl_span + 96 (384 - 304 = 80 < 96) still flips to non-solid
        layout_tall = """
carve((640, 480, 960, 960), 256, 448, 'belfry', sym=False)
fill((736, 640, 832, 736), 256, 304, 'stand', sym=False)
truss((768, 480, 800, 960), 'y', 384, 432, beam_h=24, knee=32, sym=False)
"""
        ns_tall = _load_template('none', layout_src=layout_tall, items_src='')
        self.assertFalse(ns_tall['TRUSSES'][0][-1])


class TestCurvedWallsRotundasAndCylinders(unittest.TestCase):
    def test_cylinder_and_rotunda_continuous_uv_wrap(self):
        layout = """
_rb = rotunda(0, 0, 288, 0, 288, 'rot', sides=12, openings=[('+x', 128, 160)], sym=False)
carve((288, -64, 448, 64), 0, 160, 'rot', door=True, sym=False)
carve((448, -256, 832, 256), 0, 288, 'east', sym=False)
cylinder(0, 0, 40, 0, 288, sides=12, kind='pillar', sym=False)
curved_wall(608, 0, 64, 96, 120, 240, 0, 96, segs=4, sym=False)
room_lamps(_rb, 288, step=256, value=460, sym=False)
spawn(-160, 0, 0, 0, 's1', sym=False)
spawn(736, 0, 0, 180, 's2', sym=False)
"""
        ns = _load_template('none', layout_src=layout, items_src='')
        with tempfile.TemporaryDirectory() as td:
            mp, _, data = _build_and_dump(ns, td)
            _, warnings, _ = _parse_map_clean(mp)
            self.assertEqual(warnings, [])
            chk = check.check_map(data, quiet=True)
            self.assertEqual(chk['problems'], [])
            self.assertEqual(chk['prism_separation'], [])
            self.assertEqual(chk['traps'], [])
            # Verify continuous UVs around cylinder (all 12 visible facets + closing seam)
            faces, brushes_, _ = texcheck.map_data(mp)
            vis_faces = texcheck.source_visibility(faces, brushes_)
            # Assign synthetic texture periods to verify exact UV continuity with texcheck.alignment_checks
            for f in vis_faces:
                f.period = (64, 128) if f.texture in ('bk_pillar', 'bk_pbase', 'bk_pcap') else (128, 128)
            pillar_faces = [f for f in vis_faces if f.texture == 'bk_pillar' and abs(f.normal[2]) < 1e-4]
            self.assertEqual(len(pillar_faces), 12)
            pillar_findings = texcheck.alignment_checks(pillar_faces, corner_u=True)
            self.assertEqual(pillar_findings, [], pillar_findings)
            # Verify curved_wall inner & outer arcs have zero U seam between consecutive segments
            cw_faces = [
                f for f in vis_faces
                if abs(f.normal[2]) < 1e-4 and f.vertices[:, 0].min() >= 500 and f.vertices[:, 0].max() <= 620
                and f.vertices[:, 2].min() >= 31 and f.vertices[:, 2].max() <= 97
                and abs(f.normal[0]) < 0.999 and abs(f.normal[1]) < 0.999
            ]
            # Filter strictly curved arc faces (exclude 2 radial end-caps by checking radius from (608, 0))
            arc_faces = []
            for f in cw_faces:
                c = f.vertices.mean(axis=0)
                dx, dy = c[0] - 608.0, c[1]
                r_c = math.hypot(dx, dy)
                radial = abs((dx * f.normal[0] + dy * f.normal[1]) / max(1e-6, r_c))
                if radial > 0.85:
                    arc_faces.append(f)
            self.assertGreaterEqual(len(arc_faces), 8)
            self.assertEqual(texcheck.alignment_checks(arc_faces, corner_u=True), [])

    def test_rotunda_still_flags_close_interior_pillar(self):
        # Grouping rotunda wedges must NOT hide an interior pillar placed < 64u from the rotunda wall
        layout = """
rotunda(0, 0, 224, 0, 256, 'rot', sides=12, sym=False)
cylinder(160, 0, 40, 0, 256, sides=8, kind='pillar', sym=False)
spawn(-128, 0, 0, 0, 's1', sym=False)
spawn(0, 128, 0, 270, 's2', sym=False)
"""
        ns = _load_template('none', layout_src=layout, items_src='', bounds='auto')
        data = _dump_template_data(ns)
        chk = check.check_map(data, quiet=True)
        self.assertTrue(chk['prism_separation'], 'expected close pillar inside rotunda to be flagged')

    def test_curved_wall_and_rotunda_symmetry(self):
        layout = """
carve((-256, -256, 256, 256), 0, 256, 'mid', sym=False)
carve((256, -64, 384, 64), 0, 160, 'mid', door=True)
rotunda(608, 0, 224, 0, 256, 'wing', sides=12, openings=[('-x', 128, 160)])
curved_wall(608, 0, 64, 96, -45, 45, 0, 96, segs=4)
spawn(512, 0, 0, 180, 's')
"""
        for sym in ('rotate', 'mirror'):
            ns = _load_template(sym, layout_src=layout, items_src='')
            with tempfile.TemporaryDirectory() as td:
                mp, _, data = _build_and_dump(ns, td)
                _, warnings, _ = _parse_map_clean(mp)
                self.assertEqual(warnings, [])
                chk = check.check_map(data, quiet=True)
                self.assertEqual(chk['problems'], [])
                self.assertEqual(chk['prism_separation'], [])

    def test_rotunda_stacked_openings_preserve_exact_planes_and_warn_slivers(self):
        # Belfry-style stacked openings (288u below 320u, 16u/side — now clean/warning-free)
        # plus narrow < 8u/side slivers (288u below 292u, 2u/side — warns while keeping exact planes)
        for upper_w, exp_step in ((320, None), (292, '2u/side')):
            with self.subTest(upper_w=upper_w):
                layout = f"""
_rb = rotunda(-640, -448, 384, 0, 576, 'rot', sides=12, openings=[
    ('+y', 288, 0, 208),
    ('+y', {upper_w}, 256, 416),
], sym=False)
carve((-800, -64, -480, 256), 0, 576, 'rot', sym=False)
room_lamps(_rb, 576, step=256, value=400, sym=False)
spawn(-640, -448, 0, 90, 's1', sym=False)
"""
                ns = _load_template('none', layout_src=layout, items_src='', bounds='auto')
                warns = ns['rotunda_warnings']()
                if exp_step is None:
                    self.assertEqual(warns, [], warns)
                else:
                    self.assertEqual(len(warns), 1, warns)
                    self.assertIn(exp_step, warns[0])
                with tempfile.TemporaryDirectory() as td:
                    mp, _, data = _build_and_dump(ns, td)
                    _, warnings, _ = _parse_map_clean(mp)
                    self.assertEqual(warnings, [])
                    self.assertEqual(data['rotunda_warnings'], warns)
                    chk = check.check_map(data, quiet=True)
                    self.assertEqual(chk['rotunda_warnings'], warns)
                    # Legacy JSON without rotunda_warnings stays silent and compatible
                    legacy = {k: v for k, v in data.items() if k != 'rotunda_warnings'}
                    self.assertEqual(check.check_map(legacy, quiet=True)['rotunda_warnings'], [])
                    # Every inner-wall face on the 30-degree NW facet (clipped sliver + uncut spandrel)
                    # must share the exact unclipped plane normal and plane distance (zero ~0.02 deg tilt).
                    faces, _, _ = texcheck.map_data(mp)
                    nw_faces = []
                    for f in faces:
                        if abs(f.normal[2]) > 1e-4:
                            continue
                        if abs(f.normal[0] - 0.5) < 0.02 and abs(f.normal[1] + math.sqrt(3) / 2) < 0.02:
                            nw_faces.append(f)
                    self.assertGreaterEqual(len(nw_faces), 4)
                    n0 = nw_faces[0].normal
                    d0 = float(n0 @ nw_faces[0].vertices[0])
                    for f in nw_faces[1:]:
                        self.assertGreater(float(n0 @ f.normal), 0.9999999, f'plane normal tilted: {n0} vs {f.normal}')
                        df = float(f.normal @ f.vertices[0])
                        self.assertAlmostEqual(df, d0, places=3, msg=f'plane dist drifted: {df} vs {d0}')

        # Aligned stacked widths and >= 8u/side steps emit zero rotunda_warnings
        for ops_src in (
            "[('+y', 320, 0, 208), ('+y', 320, 256, 416)]",
            "[('+y', 128, 0, 160), ('+y', 144, 256, 416)]",
            "[('+y', 128, 0, 160), ('+y', 256, 256, 416)]",
        ):
            layout_ok = f"""
rotunda(-640, -448, 384, 0, 576, 'rot', sides=12, openings={ops_src}, sym=False)
spawn(-640, -448, 0, 90, 's1', sym=False)
"""
            ns_ok = _load_template('none', layout_src=layout_ok, items_src='', bounds='auto')
            self.assertEqual(ns_ok['rotunda_warnings'](), [], ops_src)

    def test_rotunda_opening_validation_and_primary_grammar_forwarding(self):
        # 1. Invalid opening specs raise ValueError before mutating cols
        bad_ops = [
            "('+y', 0, 256)",
            "('+y', -64, 256)",
            "('+y', 0, 0, 256)",
            "('+y', 128, 0)",
            "('+y', 128, 256, 128)",
            "('+y', 128, 160, 160)",
            "('+y', 128)",
            "('+y', 128, 0, 160, 99)",
            "('+z', 128, 160)",
            "('+y', 128, 256, 384)",   # entirely above z1
            "('+y', 128, -160, 0)",    # entirely below z0
        ]
        for op_src in bad_ops:
            with self.subTest(op=op_src):
                ns = _load_template('none', layout_src='', items_src='')
                before = [list(c) for row in ns['cols'] for c in row]
                with self.assertRaises(ValueError):
                    ns['rotunda'](0, 0, 224, 0, 256, 'rot', sides=12, openings=[eval(op_src)], sym=False)
                after = [list(c) for row in ns['cols'] for c in row]
                self.assertEqual(before, after, f'cols mutated on invalid opening {op_src}')

        # Elevated room: passing height-above-z0 as a 4-tuple outside [z0, z1] must raise
        ns_elev = _load_template('none', layout_src='', items_src='')
        before_elev = [list(c) for row in ns_elev['cols'] for c in row]
        with self.assertRaises(ValueError):
            ns_elev['rotunda'](0, 0, 224, 256, 576, 'rot', sides=12, openings=[('+y', 128, 0, 160)], sym=False)
        self.assertEqual(before_elev, [list(c) for row in ns_elev['cols'] for c in row])

        # Openings that extend past z0 or z1 while still overlapping (z0, z1) remain valid
        ns_ov = _load_template('none', layout_src='', items_src='')
        ns_ov['rotunda'](0, 0, 224, 256, 576, 'rot', sides=12, openings=[('+y', 128, 200, 640)], sym=False)
        self.assertGreater(len(ns_ov['PRISMS']), 0)

        # Any iterable works: a one-shot generator must cut the same doorways as a list (incl. the SYM copy)
        for sym in ('none', 'rotate', 'mirror'):
            with self.subTest(iterable=sym):
                prisms = []
                for ops_src in ("[('+y', 128, 160)]", "(op for op in [('+y', 128, 160)])", "()"):
                    ns = _load_template(sym, layout_src='', items_src='')
                    ns['rotunda'](512, 0, 224, 0, 256, 'rot', sides=12, openings=eval(ops_src))
                    prisms.append(ns['PRISMS'])
                self.assertEqual(prisms[0], prisms[1])
                self.assertNotEqual(prisms[0], prisms[2])

        # 2. primary=True & grammar= forwarding (including TEAM_PAIR symmetric copy)
        for sym in ('none', 'rotate', 'mirror'):
            with self.subTest(sym=sym):
                layout = """
carve_pair((384, -384, 512, -256), 128, 256, 'blue_rot', 'red_rot') if SYM != 'none' else carve((384, -384, 512, -256), 128, 256, 'blue_rot', sym=False)
rotunda(512, 0, 192, 0, 256, 'blue_rot', sides=12, primary=True, grammar='ashlar')
spawn(512, 0, 0, 180, 's1')
"""
                ns = _load_template(sym, layout_src=layout, items_src='')
                self.assertEqual(ns['ZONE_FLOOR']['blue_rot'], 0)
                self.assertIn('blue_rot', ns['PRIMARY_FLOOR'])
                self.assertEqual(ns['ZONE_GRAMMAR'].get('blue_rot'), 'ashlar')
                self.assertEqual(ns['zone_floor_warnings'](), [])
                if sym != 'none':
                    self.assertEqual(ns['ZONE_FLOOR']['red_rot'], 0)
                    self.assertIn('red_rot', ns['PRIMARY_FLOOR'])
                    self.assertEqual(ns['ZONE_GRAMMAR'].get('red_rot'), 'ashlar')

    def test_rotunda_per_arc_u_alignment(self):
        def _inner_wall_faces(mp, z_min=None, z_max=None):
            faces, brushes_, _ = texcheck.map_data(mp)
            vis = texcheck.source_visibility(faces, brushes_)
            out = []
            for f in vis:
                f.period = (128, 128)
                if abs(f.normal[2]) >= 1e-4:
                    continue
                if z_min is not None and f.vertices[:, 2].min() < z_min:
                    continue
                if z_max is not None and f.vertices[:, 2].max() > z_max:
                    continue
                c = f.vertices.mean(axis=0)
                rc = math.hypot(c[0], c[1])
                if 200 <= rc <= 300 and (c[0] * f.normal[0] + c[1] * f.normal[1]) / rc < -0.85:
                    out.append(f)
            return out

        def _quad_spans(faces):
            quads = {}
            for f in faces:
                c = f.vertices.mean(axis=0)
                q = ('+' if c[0] >= 0 else '-') + ('+' if c[1] >= 0 else '-')
                us = [float(f.uv(v)[0]) for v in f.vertices]
                quads.setdefault(q, []).append((min(us), max(us)))
            return {q: (min(a for a, _ in vs), max(b for _, b in vs)) for q, vs in quads.items()}

        base_layout = """
_rb = rotunda(0, 0, 288, 0, 288, 'rot', sides=12, openings=[
    ('+x', 128, 160), ('-x', 128, 160), ('+y', 128, 160), ('-y', 128, 160),
], fit_u={fit_u}, u_period=128, per_arc_u={per_arc_u}, sym=False)
for r_ in ((288, -64, 448, 64), (-448, -64, -288, 64), (-64, 288, 64, 448), (-64, -448, 64, -288)):
    carve(r_, 0, 160, 'rot', door=True, sym=False)
room_lamps(_rb, 288, step=256, value=400, sym=False)
spawn(0, 0, 0, 0, 's1', sym=False)
"""
        # 1. Default per_arc_u=False preserves global wrap (quadrants have distinct U phases)
        ns_def = _load_template('none', layout_src=base_layout.format(fit_u=True, per_arc_u=False), items_src='')
        with tempfile.TemporaryDirectory() as td:
            mp, _, _ = _build_and_dump(ns_def, td)
            q_def = _quad_spans(_inner_wall_faces(mp, z_min=31, z_max=145))
            self.assertEqual(len(q_def), 4)
            mods_def = {round(mn % 128.0, 1) for mn, _ in q_def.values()}
            self.assertGreater(len(mods_def), 1, f'expected default global wrap to shift quadrants: {q_def}')

        # 2. per_arc_u=True, fit_u=True fits every quadrant identically to whole 128u tiles with 0 seams
        ns_fit = _load_template('none', layout_src=base_layout.format(fit_u=True, per_arc_u=True), items_src='')
        with tempfile.TemporaryDirectory() as td:
            mp, _, _ = _build_and_dump(ns_fit, td)
            all_inner = _inner_wall_faces(mp)
            self.assertEqual(texcheck.alignment_checks(all_inner, corner_u=True), [])
            q_fit = _quad_spans(_inner_wall_faces(mp, z_min=31, z_max=145))
            self.assertEqual(len(q_fit), 4)
            for q, (mn, mx) in q_fit.items():
                self.assertAlmostEqual(mn, 0.0, places=1, msg=f'quad {q}: {q_fit}')
                self.assertAlmostEqual(mx, 256.0, places=1, msg=f'quad {q}: {q_fit}')

        # 3. per_arc_u=True, fit_u=False keeps unit scale and centers symmetrically on each quadrant
        ns_ctr = _load_template('none', layout_src=base_layout.format(fit_u=False, per_arc_u=True), items_src='')
        with tempfile.TemporaryDirectory() as td:
            mp, _, _ = _build_and_dump(ns_ctr, td)
            q_faces = _inner_wall_faces(mp, z_min=31, z_max=145)
            self.assertEqual(texcheck.alignment_checks(q_faces, corner_u=True), [])
            q_ctr = _quad_spans(q_faces)
            spans = {round(mx - mn, 1) for mn, mx in q_ctr.values()}
            self.assertEqual(len(spans), 1, q_ctr)
            for q, (mn, mx) in q_ctr.items():
                # Midpoint lands on an exact half-period multiple (symmetric left/right margins)
                mid_u = 0.5 * (mn + mx)
                self.assertAlmostEqual(mid_u % 64.0, 0.0, places=1, msg=f'quad {q} not centered: {(mn, mx)}')

        # 4. Single opening (wrap-around back arc) & zero openings stay seamless
        for ops_src in ("[('+x', 128, 160)]", "()"):
            layout_wrap = f"""
_rb = rotunda(0, 0, 288, 0, 288, 'rot', sides=12, openings={ops_src}, fit_u=True, u_period=128, per_arc_u=True, sym=False)
room_lamps(_rb, 288, step=256, value=400, sym=False)
spawn(0, 0, 0, 0, 's1', sym=False)
"""
            ns_w = _load_template('none', layout_src=layout_wrap, items_src='')
            with tempfile.TemporaryDirectory() as td:
                mp, _, _ = _build_and_dump(ns_w, td)
                self.assertEqual(texcheck.alignment_checks(_inner_wall_faces(mp), corner_u=True), [], ops_src)


class TestDiagonalRamps(unittest.TestCase):
    def test_diag_ramp_walkable_and_elevated_slab(self):
        layout = """
carve((-384, -384, 384, 384), 0, 320, 'hall', sym=False)
fill((128, -384, 384, -128), BOT, 128, None, sym=False)
diag_ramp(-96, 96, 160, -160, 96, 0, 128, sym=False)
# Second diagonal ramp as an elevated sloped slab (thick=24) in the NW quadrant, well clear of ramp 1
fill((-384, 192, -192, 384), BOT, 96, None, sym=False)
diag_ramp(-64, 192, -224, 320, 80, 0, 96, thick=24, sym=False)
spawn(-256, -256, 0, 45, 'lo', sym=False)
spawn(256, -256, 128, 135, 'hi1', sym=False)
spawn(-288, 288, 96, 315, 'hi2', sym=False)
"""
        ns = _load_template('none', layout_src=layout, items_src='')
        with tempfile.TemporaryDirectory() as td:
            mp, _, data = _build_and_dump(ns, td)
            _, warnings, _ = _parse_map_clean(mp)
            self.assertEqual(warnings, [])
            chk = check.check_map(data, quiet=True)
            self.assertEqual(chk['problems'], [])
            self.assertEqual(chk['traps'], [])
            self.assertEqual(chk['stair_feet'], [])

    def test_diag_ramp_blocked_foot_flagged_by_check(self):
        layout = """
carve((-384, -384, 384, 384), 0, 256, 'hall', sym=False)
fill((128, -384, 384, -128), BOT, 96, None, sym=False)
diag_ramp(-32, 32, 160, -160, 96, 0, 96, sym=False)
fill((-64, 32, 0, 96), 0, 128, 'crate', sym=False)
spawn(-256, -256, 0, 45, 'lo', sym=False)
spawn(256, -256, 96, 135, 'hi', sym=False)
"""
        ns = _load_template('none', layout_src=layout, items_src='', bounds='auto')
        data = _dump_template_data(ns)
        chk = check.check_map(data, quiet=True)
        self.assertTrue(any('diag_ramp foot' in s for s in chk['stair_feet']), chk['stair_feet'])

    def test_diag_ramp_rejects_steeper_than_45_deg(self):
        bad = """
carve((-256, -256, 256, 256), 0, 256, 'h', sym=False)
diag_ramp(0, 0, 64, 64, 64, 0, 128, sym=False)
"""
        with self.assertRaises(AssertionError):
            _load_template('none', layout_src=bad, items_src='')

    def test_diag_ramp_head_gap_flagged_and_apron_or_gap_ok_resolves(self):
        # Reproduce ca_splitlock_b1 SE Sky-Bridge: oblique elevated diag_ramp ending short of an
        # orthogonal upper deck leaves part of the top edge dropping into open air.
        base_layout = """
carve((-384, -384, 384, 384), 0, 320, 'hall', sym=False)
fill((-384, 64, -64, 384), BOT, 160, None, sym=False)
fill((288, -384, 384, -64), BOT, 192, None, sym=False)
fill((64, -384, 384, -288), BOT, 192, None, sym=False)
diag_ramp(-96, 96, 256, -256, 112, 160, 192, thick=16, sym=False{extra})
spawn(-224, 224, 160, 315, 'lo', sym=False)
spawn(320, -320, 192, 135, 'hi', sym=False)
"""
        # 1. Default (no apron, gap_ok=False): head gap flagged in check.py
        ns_gap = _load_template('none', layout_src=base_layout.format(extra=''), items_src='', bounds='auto')
        data = _dump_template_data(ns_gap)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            chk = check.check_map(data, quiet=False)
        self.assertTrue(any('diag_ramp head' in s and 'gap/drop' in s for s in chk['diag_ramps']), chk['diag_ramps'])
        self.assertIn('DIAG RAMP CONTINUITY', buf.getvalue())

        # 2. apron='head': emits flush triangular bridge prism, passes check.py & map parser cleanly
        ns_apron = _load_template('none', layout_src=base_layout.format(extra=", apron='head'"), items_src='')
        with tempfile.TemporaryDirectory() as td:
            mp, _, data = _build_and_dump(ns_apron, td)
            _, warnings, _ = _parse_map_clean(mp)
            self.assertEqual(warnings, [])
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                chk = check.check_map(data, quiet=False)
            self.assertEqual(chk['diag_ramps'], [], chk['diag_ramps'])
            self.assertEqual(chk['stair_feet'], [], chk['stair_feet'])
            self.assertEqual(chk['prism_separation'], [], chk['prism_separation'])
            self.assertEqual(chk['problems'], [], chk['problems'])
            self.assertIn('diag ramps: all 1 continuous', buf.getvalue())
            self.assertEqual(data['diag_ramps'][0][10], 'head')
            bridge_tris = [p for p in data['prisms'] if p[3] == 'bridge' and len(p[0]) == 3]
            self.assertEqual(len(bridge_tris), 1)
            self.assertEqual((bridge_tris[0][1], bridge_tris[0][2]), (176, 192))

        # 2b. apron='head' with decks moved 48u out (to 336, leaving a 40u slit past the apron's
        #     outer legs at 295.6): check.py must still flag the apron-to-deck gap!
        slit_layout = """
carve((-512, -512, 512, 512), 0, 320, 'hall', sym=False)
fill((-512, 64, -64, 512), BOT, 160, None, sym=False)
fill((336, -512, 512, -64), BOT, 192, None, sym=False)
fill((64, -512, 512, -336), BOT, 192, None, sym=False)
diag_ramp(-96, 96, 256, -256, 112, 160, 192, thick=16, sym=False, apron='head')
spawn(-224, 224, 160, 315, 'lo', sym=False)
spawn(448, -448, 192, 135, 'hi', sym=False)
"""
        ns_slit = _load_template('none', layout_src=slit_layout, items_src='', bounds='auto')
        data = _dump_template_data(ns_slit)
        chk = check.check_map(data, quiet=True)
        self.assertTrue(
            any('diag_ramp head' in s and 'neither apron leg meets floor' in s for s in chk['diag_ramps']),
            chk['diag_ramps'],
        )

        # 3. gap_ok=True: opts out of gap failure while solid blocks are still flagged
        ns_ok = _load_template('none', layout_src=base_layout.format(extra=', gap_ok=True'), items_src='', bounds='auto')
        data = _dump_template_data(ns_ok)
        self.assertTrue(data['diag_ramps'][0][9])
        chk = check.check_map(data, quiet=True)
        self.assertEqual(chk['diag_ramps'], [], chk['diag_ramps'])
        self.assertEqual(chk['stair_feet'], [], chk['stair_feet'])

        blocked_layout = base_layout.format(extra=', gap_ok=True') + "\nfill((-128, 96, -96, 160), 160, 288, 'crate', sym=False)\n"
        ns_blk = _load_template('none', layout_src=blocked_layout, items_src='', bounds='auto')
        data = _dump_template_data(ns_blk)
        chk = check.check_map(data, quiet=True)
        self.assertTrue(any('diag_ramp foot' in s and 'blocked' in s for s in chk['stair_feet']), chk['stair_feet'])
        self.assertTrue(any('diag_ramp foot' in s and 'blocked' in s for s in chk['diag_ramps']), chk['diag_ramps'])

    def test_diag_ramp_foot_gap_apron_both_30deg_and_symmetry(self):
        # 1. Foot & head gaps on an elevated 30-deg ramp are flagged; apron='both' / True joins
        #    orthogonal decks that reach the apron bounding boxes cleanly (single-leg join passes).
        layout_foot_gap = """
carve((-512, -512, 512, 512), 0, 320, 'hall', sym=False)
fill((-512, -512, -144, 0), BOT, 96, None, sym=False)
fill((144, 32, 512, 512), BOT, 160, None, sym=False)
diag_ramp(-128, -64, 128, 84, 96, 96, 160, thick=16, sym=False{extra})
spawn(-320, -256, 96, 30, 'lo', sym=False)
spawn(320, 256, 160, 210, 'hi', sym=False)
"""
        ns_bad = _load_template('none', layout_src=layout_foot_gap.format(extra=''), items_src='', bounds='auto')
        data = _dump_template_data(ns_bad)
        chk = check.check_map(data, quiet=True)
        self.assertTrue(any('diag_ramp foot' in s and 'gap/drop' in s for s in chk['stair_feet']), chk['stair_feet'])
        self.assertTrue(any('diag_ramp head' in s and 'gap/drop' in s for s in chk['diag_ramps']), chk['diag_ramps'])

        for apron_arg in ("apron='both'", 'apron=True'):
            ns_fix = _load_template('none', layout_src=layout_foot_gap.format(extra=f', {apron_arg}'), items_src='')
            with tempfile.TemporaryDirectory() as td:
                mp, _, data = _build_and_dump(ns_fix, td)
                _, warnings, _ = _parse_map_clean(mp)
                self.assertEqual(warnings, [])
                self.assertEqual(data['diag_ramps'][0][10], 'both')
                chk = check.check_map(data, quiet=True)
                self.assertEqual(chk['diag_ramps'], [], f'{apron_arg}: {chk["diag_ramps"]}')
                self.assertEqual(chk['stair_feet'], [], f'{apron_arg}: {chk["stair_feet"]}')

        # 2. Symmetric copies (rotate & mirror) emit CCW aprons on both sides cleanly
        for sym_mode in ('rotate', 'mirror'):
            sym_layout = """
carve((-512, -512, 512, 512), 0, 320, 'hall', sym=False)
fill((256, 64, 512, 512), BOT, 128, None)
fill((64, 256, 512, 512), BOT, 128, None)
diag_ramp(96, 96, 224, 224, 96, 0, 128, thick=16, apron='head')
spawn(0, -256, 0, 90, 'lo')
spawn(384, 384, 128, 225, 'hi')
"""
            ns_sym = _load_template(sym_mode, layout_src=sym_layout, items_src='')
            with tempfile.TemporaryDirectory() as td:
                mp, _, data = _build_and_dump(ns_sym, td)
                _, warnings, _ = _parse_map_clean(mp)
                self.assertEqual(warnings, [], sym_mode)
                chk = check.check_map(data, quiet=True)
                self.assertEqual(chk['diag_ramps'], [], f'{sym_mode}: {chk["diag_ramps"]}')
                self.assertEqual(chk['stair_feet'], [], f'{sym_mode}: {chk["stair_feet"]}')
                bridge_tris = [p for p in data['prisms'] if p[3] == 'bridge' and len(p[0]) == 3]
                self.assertEqual(len(bridge_tris), 2, sym_mode)

    def test_diag_ramp_apron_validation(self):
        bad_val = """
carve((-256, -256, 256, 256), 0, 256, 'h', sym=False)
diag_ramp(-64, -64, 64, 64, 64, 0, 64, sym=False, apron='side')
"""
        with self.assertRaises(ValueError):
            _load_template('none', layout_src=bad_val, items_src='')

        bad_axial = """
carve((-256, -256, 256, 256), 0, 256, 'h', sym=False)
diag_ramp(-64, 0, 64, 0, 64, 0, 64, sym=False, apron='head')
"""
        with self.assertRaises(ValueError):
            _load_template('none', layout_src=bad_axial, items_src='')

    def test_ramp_and_diag_ramp_tex_override_and_bridge_apron_u_phase(self):
        from test_texcheck import write_wad
        layout = """
carve((-512, -512, 512, 512), 0, 320, 'court', sym=False)
fill((128, 128, 384, 384), 112, 128, 'bridge', sym=False)
fill((-384, -384, -128, -128), BOT, 64, None, sym=False)
ramp((-128, -320, 0, -192), 'x', 0, 64, rev=True, sym=False, tex='bk_tread')
diag_ramp(0, 0, 128, 128, 96, 0, 128, thick=16, sym=False, apron='head', tex='bk_tread')
spawn(-64, 0, 0, 0, 's1', sym=False)
"""
        ns = _load_template('none', layout_src=layout, items_src='')
        # RAMPS stays 6-tuples and DIAG_RAMPS stays 11-tuples for backward compatibility
        self.assertEqual(len(ns['RAMPS'][0]), 6)
        self.assertEqual(len(ns['DIAG_RAMPS'][0]), 11)
        with tempfile.TemporaryDirectory() as td:
            mp, _, _ = _build_and_dump(ns, td, 'ramp_tex_apron')
            faces, _, _ = texcheck.map_data(mp)
            sloped_texs = {f.texture for f in faces if 0.1 < f.normal[2] < 0.99}
            self.assertEqual(sloped_texs, {'bk_tread'},
                             f'expected both axial and diag ramps to use tex="bk_tread", got {sloped_texs}')
            texs = {f.texture: (64, 64) for f in faces}
            wad_path = pathlib.Path(td) / 'ramp_tex_apron.wad'
            write_wad(wad_path, texs)
            report = texcheck.audit(mp, wad_paths=(str(wad_path),))
            u_hits = [f for f in report['findings'] if f['code'] == 'wall-u-phase']
            self.assertEqual(u_hits, [], f'bridge apron wall-u-phase findings: {u_hits}')

        # Symmetry propagates tex= to both copies cleanly
        sym_layout = """
carve((-512, -512, 512, 512), 0, 320, 'court', sym=False)
fill((256, -128, 384, 128), BOT, 64, None)
ramp((128, -64, 256, 64), 'x', 0, 64, tex='bk_tread')
diag_ramp(64, 128, 192, 256, 64, 0, 64, tex='bk_tread')
spawn(0, 0, 0, 0, 's1', sym=False)
"""
        ns_sym = _load_template('rotate', layout_src=sym_layout, items_src='')
        self.assertEqual(len(ns_sym['RAMP_TEX']), 2)
        self.assertEqual(len(ns_sym['DIAG_RAMP_TEX']), 2)
        with tempfile.TemporaryDirectory() as td:
            mp, _, _ = _build_and_dump(ns_sym, td, 'ramp_tex_sym')
            faces, _, _ = texcheck.map_data(mp)
            sloped_texs = {f.texture for f in faces if 0.1 < f.normal[2] < 0.99}
            self.assertEqual(sloped_texs, {'bk_tread'})


class TestWallGrammars(unittest.TestCase):
    def _face_textures(self, map_path):
        faces, _, _ = texcheck.map_data(map_path)
        return {f.texture for f in faces}

    def test_all_four_presets_emit_expected_bands_ribs_and_collision_parity(self):
        layout = """
WALL_GRAMMAR = {grammar!r}
carve((-256, -256, 256, 256), 0, 256, 'hall', sym=False)
fill((128, -256, 256, 256), BOT, 64, None, sym=False)
ramp((0, -192, 128, -64), 'x', 0, 64, sym=False)
spawn(-128, 0, 0, 0, 's1', sym=False)
spawn(192, 0, 64, 180, 's2', sym=False)
"""
        maps = {}
        with tempfile.TemporaryDirectory() as td:
            for preset in ('banded', 'ashlar', 'ribbed', 'courtyard', 'fortress'):
                ns = _load_template('none', layout_src=layout.format(grammar=preset), items_src='')
                mp, _, data = _build_and_dump(ns, td, f'gram_{preset}')
                maps[preset] = mp
                self.assertEqual(data['wall_grammar'], preset)
                texs = self._face_textures(mp)
                z = ns['zone']('hall')
                strp_tex = f'bk_{z}_strp'
                rib_brushes, rib_boxes = ns['wall_ribs']()
                torch_list = ns['torches'](rib_boxes=rib_boxes)
                if preset == 'banded':
                    self.assertIn(strp_tex, texs)
                    self.assertIn('bk_base', texs)
                    self.assertIn('bk_trim', texs)
                    self.assertEqual(len(rib_brushes), 0)
                    self.assertGreater(len(torch_list), 0)
                elif preset == 'ashlar':
                    self.assertNotIn(strp_tex, texs)
                    self.assertIn('bk_base', texs)
                    self.assertIn('bk_trim', texs)
                    self.assertEqual(len(rib_brushes), 0)
                    self.assertGreater(len(torch_list), 0)
                elif preset in ('ribbed', 'fortress'):
                    self.assertNotIn(strp_tex, texs)
                    self.assertIn('bk_base', texs)
                    self.assertIn('bk_trim', texs)
                    self.assertGreater(len(rib_brushes), 0)
                    self.assertGreater(len(torch_list), 0)
                    # Wall lamps must never intersect vertical ribs
                    for bx, zc, *_ in torch_list:
                        for rb, rz0, rz1 in rib_boxes:
                            overlap = (rb[0] < bx[2] and rb[2] > bx[0]
                                       and rb[1] < bx[3] and rb[3] > bx[1]
                                       and rz0 < zc + 16 and rz1 > zc - 16)
                            self.assertFalse(overlap, f'torch {bx} z={zc} overlapped rib {rb} z={rz0}..{rz1}')
                elif preset == 'courtyard':
                    self.assertNotIn(strp_tex, texs)
                    self.assertNotIn('bk_base', texs)
                    self.assertNotIn('bk_trim', texs)
                    self.assertEqual(len(rib_brushes), 0)
                    self.assertEqual(len(torch_list), 0)
                    self.assertEqual(ns['wall_anchor']('hall'), 32)

                report = texcheck.audit(mp, wad_paths=[])
                bad_codes = [f for f in report['findings'] if f['code'] in ('illusionary-contents', 'sky-overlap')]
                self.assertEqual(bad_codes, [], f'{preset} hazards: {bad_codes}')

            # Wall-grammar changes (including 'ribbed'/'fortress' func_detail_illusionary pilasters) must not alter collision
            b_banded, w_banded, _ = _parse_map_clean(maps['banded'])
            self.assertEqual(w_banded, [])
            for preset in ('ashlar', 'ribbed', 'courtyard', 'fortress'):
                b_other, w_other, _ = _parse_map_clean(maps[preset])
                self.assertEqual(w_other, [])
                for cls, label, differs, space in collide_cmp.CLASSES[:2]:
                    diff, _, msg, _ = collide_cmp.compare(b_banded[cls], b_other[cls], 4, cls, label, differs, space)
                    self.assertFalse(diff, f'{preset} altered {cls} vs banded: {msg}')

    def test_mixed_zone_grammars_explicit_strip_split_halves_and_validation(self):
        layout = """
carve((64, -192, 448, 192), 0, 256, 'gothic', grammar='ashlar')
carve((64, -192, 448, 192), 288, 544, 'factory', grammar='ribbed')
carve((-64, -192, 64, 192), 0, 160, 'gothic', door=True, sym=False)
carve((448, -128, 704, 128), 0, 256, 'gothic_lit', grammar='ashlar', strip=128)
carve((448, 192, 704, 448), 0, 256, 'custom_bay', grammar={'base': 'ribbed', 'rib_spacing': 192, 'torches': False})
split_halves(('gothic', 'factory', 'gothic_lit', 'custom_bay'))
spawn(192, 0, 0, 0, 's1')
"""
        for sym in ('rotate', 'mirror'):
            with self.subTest(sym=sym):
                ns = _load_template(sym, layout_src=layout, items_src='')
                self.assertEqual(ns['ZONE_GRAMMAR']['gothic_r'], 'ashlar')
                self.assertEqual(ns['ZONE_GRAMMAR']['factory_r'], 'ribbed')
                self.assertIn('gothic_lit_r', ns['EXPLICIT_STRIP'])
                self.assertEqual(ns['effective_strip_z']('gothic', 0), 10 ** 6)
                self.assertEqual(ns['effective_strip_z']('gothic_r', 0), 10 ** 6)
                self.assertEqual(ns['effective_strip_z']('gothic_lit', 0), 128)
                self.assertEqual(ns['effective_strip_z']('gothic_lit_r', 0), 128)
                rib_brushes, rib_boxes = ns['wall_ribs']()
                # Symmetric copies must double the ribs cleanly (even count)
                self.assertGreater(len(rib_brushes), 0)
                self.assertEqual(len(rib_brushes) % 2, 0)
                with tempfile.TemporaryDirectory() as td:
                    mp, _, _ = _build_and_dump(ns, td, f'mixed_{sym}')
                    texs = self._face_textures(mp)
                    z_lit = ns['zone']('gothic_lit')
                    self.assertIn(f'bk_{z_lit}_strp', texs)

        # Invalid preset name and invalid dict option must raise ValueError
        ns_bad = _load_template('none', layout_src="carve((-128, -128, 128, 128), 0, 192, 'a', grammar='bogus', sym=False)\n", items_src='')
        with self.assertRaises(ValueError):
            ns_bad['wall_grammar']('a')
        ns_bad2 = _load_template('none', layout_src="carve((-128, -128, 128, 128), 0, 192, 'a', grammar={'base': 'ashlar', 'nope': 1}, sym=False)\n", items_src='')
        with self.assertRaises(ValueError):
            ns_bad2['wall_grammar']('a')

    def test_sill_cut_preserves_buried_floor_brush_merging_for_banded(self):
        layout = """
WALL_GRAMMAR = '{grammar}'
carve((-128, -128, 128, 128), 0, 192, 'room', sym=False)
spawn(0, 0, 0, 0, 's1', sym=False)
"""
        ns_banded = _load_template('none', layout_src=layout.format(grammar='banded'), items_src='')
        ns_yard = _load_template('none', layout_src=layout.format(grammar='courtyard'), items_src='')
        # Under 'banded', every floor cell under the room shares the same sill cut at z = -16
        # (so the subfloor merges cleanly into a single brush rather than splitting at door/buried cells).
        banded_sub = [(a, b) for _, _, a, b, kind, *_ in ns_banded['detail_pieces']() if kind == 'wall' and b <= 0]
        yard_sub = [(a, b) for _, _, a, b, kind, *_ in ns_yard['detail_pieces']() if kind == 'wall' and b <= 0]
        self.assertTrue(any(b == -16 for _, b in banded_sub))
        self.assertFalse(any(b == -16 for _, b in yard_sub))

    def test_wall_ribs_dodge_perches_room_solids_and_fixtures(self):
        layout = """
WALL_GRAMMAR = {'base': 'ribbed', 'rib_spacing': 64, 'rib_depth': 24}
carve((-256, -192, 256, 192), 0, 288, 'bay', sym=False)
perch((-64, 160, 64, 192), 160, sym=False)
fill((-64, -192, 64, -160), 0, 96, 'crate', sym=False)
fill((160, -176, 192, -160), 0, 128, 'crate', sym=False)
tele_recess(256, 0, 0, -192, 0, 0, 0, side='+x', th='bay', sym=False)
spawn(-192, 0, 0, 0, 's1', sym=False)
"""
        ns = _load_template('none', layout_src=layout, items_src='')
        rib_brushes, rib_boxes = ns['wall_ribs']()
        self.assertGreater(len(rib_brushes), 0)
        cols = ns['cols']
        C, XMIN, YMIN = ns['C'], ns['XMIN'], ns['YMIN']
        for (x0, y0, x1, y1), z0, z1 in rib_boxes:
            # Must not sit over/under or pierce any perch
            for pr, _pz in ns['perches']:
                self.assertFalse(pr[0] - 8 < x1 and pr[2] + 8 > x0 and pr[1] - 8 < y1 and pr[3] + 8 > y0,
                                 f'rib {(x0, y0, x1, y1)} overlapped perch {pr}')
            # Must not overlap any room-side solid cell in cols across [z0, z1] (including 24u-deep rib vs crate)
            i0 = int(math.floor((x0 - XMIN) / C))
            i1 = int(math.ceil((x1 - XMIN) / C)) - 1
            j0 = int(math.floor((y0 - YMIN) / C))
            j1 = int(math.ceil((y1 - YMIN) / C)) - 1
            for ci in range(i0, i1 + 1):
                for cj in range(j0, j1 + 1):
                    for a, b, m in cols[ci][cj]:
                        self.assertFalse(a < z1 and b > z0,
                                         f'rib {(x0, y0, x1, y1)} z={z0}..{z1} hit col ({ci},{cj}) {a}..{b} ({m})')
            # Must not overlap tele_recess exclusion
            self.assertFalse(ns['fixture_blocked']((x0, y0, x1, y1), z0, z1))

        # Full template demo under WALL_GRAMMAR='ribbed' must also leave the east-wing perch clear
        ns_demo = _load_template('rotate')
        ns_demo['WALL_GRAMMAR'] = 'ribbed'
        _, demo_boxes = ns_demo['wall_ribs']()
        self.assertGreater(len(demo_boxes), 0)
        for (x0, y0, x1, y1), z0, z1 in demo_boxes:
            for pr, _pz in ns_demo['perches']:
                self.assertFalse(pr[0] < x1 and pr[2] > x0 and pr[1] < y1 and pr[3] > y0,
                                 f'demo rib {(x0, y0, x1, y1)} overlapped perch {pr}')

    def test_courtyard_coplanar_wall_with_banded_passes_texcheck_course_alignment(self):
        from test_texcheck import write_wad
        layout = """
carve((-256, -192, 0, 192), 0, 256, 'hall', sym=False, grammar='banded')
carve((0, -192, 256, 192), 0, 256, 'yard', sym=False, grammar='courtyard')
ZONE_OF['yard'] = ZONE_OF['hall']
spawn(-128, 0, 0, 0, 's1', sym=False)
spawn(128, 0, 0, 180, 's2', sym=False)
"""
        ns = _load_template('none', layout_src=layout, items_src='')
        self.assertEqual(ns['wall_anchor']('hall'), ns['wall_anchor']('yard'))
        with tempfile.TemporaryDirectory() as td:
            mp, _, _ = _build_and_dump(ns, td, 'coplanar_yard')
            texs = {name: (128, 128) for name in self._face_textures(mp)}
            wad_path = pathlib.Path(td) / 'mymap_b1.wad'
            write_wad(wad_path, texs)
            z = ns['zone']('hall')
            report = texcheck.audit(mp, wad_paths=(str(wad_path),), wall_textures=(f'bk_{z}_wall',))
            self.assertEqual(report['findings'], [], f'coplanar courtyard/banded findings: {report["findings"]}')

    def test_fortress_open_sky_has_no_cornice_and_full_height_pilasters_with_sills_and_architraves(self):
        layout = """
carve((-256, -256, 256, 256), 0, 320, 'court', sky=True, sym=False, grammar='fortress')
fill((128, -256, 256, 256), BOT, 64, None, sym=False)
fill((-256, 160, -64, 256), 192, 320, None, sym=False)
ramp((0, -192, 128, -64), 'x', 0, 64, sym=False)
spawn(-128, 0, 0, 0, 's1', sym=False)
spawn(192, 0, 64, 180, 's2', sym=False)
"""
        ns = _load_template('none', layout_src=layout, items_src='')
        g = ns['wall_grammar']('court')
        self.assertEqual(g['base_h'], 32)
        self.assertFalse(g['strip'])
        self.assertFalse(g['cornice'])
        self.assertTrue(g['sill'])
        self.assertTrue(g['architrave'])
        self.assertTrue(g['ribs'])
        self.assertTrue(g['torches'])
        self.assertEqual(g['ramp_bands'], ('base',))

        pieces = list(ns['detail_pieces']())
        # No indoor ceiling cornice band at [304, 320] on any wall
        cornice_faces = [
            (a, b) for _, _, a, b, kind, _top, _bot, faces in pieces
            if kind == 'wall' and a == 304 and b == 320
            and any(f is not None and f[0] == 'bk_trim' for f in faces)
        ]
        self.assertEqual(cornice_faces, [], 'fortress must not emit an indoor ceiling cornice')
        # Sill band on raised ledge [48, 64] and architrave lintel on overhang [192, 208]
        sill_faces = [
            (a, b) for _, _, a, b, kind, _top, _bot, faces in pieces
            if kind == 'wall' and a == 48 and b == 64
            and any(f is not None and f[0] == 'bk_trim' for f in faces)
        ]
        arch_faces = [
            (a, b) for _, _, a, b, kind, _top, _bot, faces in pieces
            if kind == 'wall' and a == 192 and b == 208
            and any(f is not None and f[0] == 'bk_trim' for f in faces)
        ]
        self.assertGreater(len(sill_faces), 0, 'fortress must emit sill trim under raised ledges')
        self.assertGreater(len(arch_faces), 0, 'fortress must emit architrave lintels on overhangs')

        # Vertical pilasters reach the open sky ceiling (z1 == 320, not 304) and torches dodge them
        rib_brushes, rib_boxes = ns['wall_ribs']()
        self.assertGreater(len(rib_brushes), 0)
        self.assertTrue(any(rz1 == 320 for _, _rz0, rz1 in rib_boxes),
                        f'expected fortress pilasters reaching sky z=320, got {rib_boxes}')
        torch_list = ns['torches'](rib_boxes=rib_boxes)
        self.assertGreater(len(torch_list), 0)
        for bx, zc, *_ in torch_list:
            for rb, rz0, rz1 in rib_boxes:
                overlap = (rb[0] < bx[2] and rb[2] > bx[0]
                           and rb[1] < bx[3] and rb[3] > bx[1]
                           and rz0 < zc + 16 and rz1 > zc - 16)
                self.assertFalse(overlap, f'fortress torch {bx} z={zc} overlapped rib {rb} z={rz0}..{rz1}')

        with tempfile.TemporaryDirectory() as td:
            mp, _, _ = _build_and_dump(ns, td, 'fortress_sky')
            _, warns, _ = _parse_map_clean(mp)
            self.assertEqual(warns, [])
            report = texcheck.audit(mp, wad_paths=[])
            bad_codes = [f for f in report['findings'] if f['code'] in ('illusionary-contents', 'sky-overlap')]
            self.assertEqual(bad_codes, [], f'fortress sky hazards: {bad_codes}')

    def test_zone_floor_first_carve_trap_warning_and_primary_override(self):
        # 1. Repro of ca_splitlock e_court: small stairwell (-48) before main courtyard (+32) warns
        trap_layout = """
carve((224, 192, 352, 320), -48, 480, 'e_court', sky=True, sym=False, grammar='fortress')
carve((352, 192, 480, 320), -48, 480, 'e_court', sky=True, sym=False, grammar='fortress')
carve((256, -224, 768, 416), 32, 480, 'e_court', sky=True, sym=False, grammar='fortress')
spawn(512, 0, 32, 0, 's1', sym=False)
"""
        ns_trap = _load_template('none', layout_src=trap_layout, items_src='')
        self.assertEqual(ns_trap['ZONE_FLOOR']['e_court'], -48)
        self.assertEqual(ns_trap['wall_anchor']('e_court'), -16)
        warns = ns_trap['zone_floor_warnings']()
        self.assertEqual(len(warns), 1, f'expected 1 ZONE_FLOOR trap warning, got {warns}')
        self.assertIn("'e_court'", warns[0])
        self.assertIn('ZONE_FLOOR=-48', warns[0])
        self.assertIn('z=32', warns[0])
        self.assertIn('primary=True', warns[0])
        with tempfile.TemporaryDirectory() as td:
            buf = io.StringIO()
            with contextlib.redirect_stderr(buf):
                _, _, trap_data = _build_and_dump(ns_trap, td, 'trap')
            self.assertIn("'e_court'", buf.getvalue())
            self.assertEqual(trap_data['zone_floor_warnings'], warns)
            chk_out = io.StringIO()
            with contextlib.redirect_stdout(chk_out):
                chk_res = check.check_map(trap_data)
            self.assertEqual(chk_res['zone_floor_warnings'], warns)
            self.assertIn('ZONE_FLOOR WARNINGS:', chk_out.getvalue())
            self.assertIn("'e_court'", chk_out.getvalue())

        # 2. primary=True on the main courtyard carve pins ZONE_FLOOR, auto STRIPE_Z, and grammar cleanly
        fixed_layout = """
carve((224, 192, 352, 320), -48, 480, 'e_court', sky=True, sym=False, grammar='courtyard')
carve((352, 192, 480, 320), -48, 480, 'e_court', sky=True, sym=False, grammar='courtyard')
carve((256, -224, 768, 416), 32, 480, 'e_court', sky=True, sym=False, grammar='fortress', primary=True)
spawn(512, 0, 32, 0, 's1', sym=False)
"""
        ns_fix = _load_template('none', layout_src=fixed_layout, items_src='')
        self.assertEqual(ns_fix['ZONE_FLOOR']['e_court'], 32)
        self.assertEqual(ns_fix['STRIPE_Z']['e_court'], 32 + 144)
        self.assertEqual(ns_fix['ZONE_GRAMMAR']['e_court'], 'fortress')
        self.assertEqual(ns_fix['wall_anchor']('e_court'), 64)
        self.assertEqual(ns_fix['zone_floor_warnings'](), [])
        with tempfile.TemporaryDirectory() as td:
            buf = io.StringIO()
            with contextlib.redirect_stderr(buf):
                _, _, fix_data = _build_and_dump(ns_fix, td, 'fixed')
            self.assertNotIn('note:', buf.getvalue())
            self.assertNotIn('ZONE_FLOOR', buf.getvalue())
            self.assertEqual(fix_data['zone_floor_warnings'], [])
            chk_out = io.StringIO()
            with contextlib.redirect_stdout(chk_out):
                chk_res = check.check_map(fix_data)
            self.assertEqual(chk_res['zone_floor_warnings'], [])
            self.assertNotIn('ZONE_FLOOR WARNINGS', chk_out.getvalue())
            # Legacy JSON without zone_floor_warnings key remains silent and compatible
            legacy_data = {k: v for k, v in fix_data.items() if k != 'zone_floor_warnings'}
            legacy_out = io.StringIO()
            with contextlib.redirect_stdout(legacy_out):
                legacy_res = check.check_map(legacy_data)
            self.assertEqual(legacy_res['zone_floor_warnings'], [])
            self.assertNotIn('ZONE_FLOOR WARNINGS', legacy_out.getvalue())

        # 3. primary=True respects an earlier explicit strip= or manual STRIPE_Z, while explicit strip= on primary wins
        strip_layout = """
carve((-256, -128, -128, 0), -48, 256, 'explicit_early', sym=False, strip=128)
carve((-128, -256, 256, 256), 32, 256, 'explicit_early', sym=False, primary=True)
carve((-256, 0, -128, 128), -48, 256, 'manual_strip', sym=False)
STRIPE_Z['manual_strip'] = 200
carve((256, -256, 640, 256), 32, 256, 'manual_strip', sym=False, primary=True)
carve((-256, 128, -128, 256), -48, 256, 'explicit_primary', sym=False)
carve((640, -256, 1024, 256), 32, 256, 'explicit_primary', sym=False, primary=True, strip=208)
spawn(0, 0, 32, 0, 's1', sym=False)
"""
        ns_strip = _load_template('none', layout_src=strip_layout, items_src='')
        self.assertEqual(ns_strip['STRIPE_Z']['explicit_early'], 128)
        self.assertIn('explicit_early', ns_strip['EXPLICIT_STRIP'])
        self.assertEqual(ns_strip['STRIPE_Z']['manual_strip'], 200)
        self.assertEqual(ns_strip['STRIPE_Z']['explicit_primary'], 208)
        self.assertIn('explicit_primary', ns_strip['EXPLICIT_STRIP'])
        self.assertEqual(ns_strip['zone_floor_warnings'](), [])

        # 4. Intentional primary=True on a small first carve suppresses warning even when a later carve is 10x larger
        small_primary = """
carve((224, 192, 352, 320), -48, 480, 'crypt', sym=False, primary=True)
carve((256, -224, 768, 416), 32, 480, 'crypt', sym=False)
spawn(512, 0, 32, 0, 's1', sym=False)
"""
        ns_sp = _load_template('none', layout_src=small_primary, items_src='')
        self.assertEqual(ns_sp['ZONE_FLOOR']['crypt'], -48)
        self.assertEqual(ns_sp['zone_floor_warnings'](), [])

        # 5. Non-false-positives: dominant total area at first z (e_terrace pattern), comparable (<4x) multi-level room,
        #    same-floor carves, and large door=True carves at a different floor height
        benign_layout = """
carve((768, -448, 832, -288), 96, 480, 'e_terrace', sym=False)
carve((832, -480, 1024, -288), -32, 480, 'e_terrace', sym=False)
carve((768, -288, 1088, 416), 96, 480, 'e_terrace', sym=False)
carve((-256, -128, 0, 128), 0, 256, 'two_tier', sym=False)
carve((0, -256, 256, 256), 64, 320, 'two_tier', sym=False)
carve((-512, -64, -384, 64), 0, 256, 'with_door', sym=False)
carve((-1024, -384, -512, 384), -64, 256, 'with_door', door=True, sym=False)
spawn(0, 0, 64, 0, 's1', sym=False)
"""
        ns_benign = _load_template('none', layout_src=benign_layout, items_src='')
        self.assertEqual(ns_benign['zone_floor_warnings'](), [])

        # 6. Validation: door=True + primary=True raises ValueError; conflicting primary=True notes on stderr
        with self.assertRaises(ValueError):
            _load_template('none', layout_src="carve((-128, -128, 128, 128), 0, 192, 'a', door=True, primary=True, sym=False)\n", items_src='')

        conflict_layout = """
carve((-256, -128, 0, 128), 0, 256, 'dup', sym=False, primary=True)
carve((0, -128, 256, 128), 0, 256, 'dup', sym=False, primary=True)
carve((256, -128, 512, 128), 64, 320, 'dup', sym=False, primary=True)
"""
        buf_conflict = io.StringIO()
        with contextlib.redirect_stderr(buf_conflict):
            ns_conf = _load_template('none', layout_src=conflict_layout, items_src='')
        self.assertEqual(ns_conf['ZONE_FLOOR']['dup'], 64)
        self.assertIn("overrides earlier primary ZONE_FLOOR=0", buf_conflict.getvalue())
        self.assertEqual(buf_conflict.getvalue().count('overrides earlier primary'), 1)

        # 7. Symmetry, carve_pair, split_halves, and full template demo produce clean results
        sym_layout = """
carve_pair((64, 64, 192, 192), -48, 256, 'blue', 'red')
carve_pair((192, -256, 704, 256), 32, 256, 'blue', 'red', primary=True)
carve((64, -384, 192, -256), -48, 256, 'shared')
carve((192, -512, 704, -256), 32, 256, 'shared')
split_halves(('shared',))
spawn(320, 0, 32, 0, 's1')
"""
        for sym in ('rotate', 'mirror'):
            with self.subTest(sym=sym):
                ns_sym = _load_template(sym, layout_src=sym_layout, items_src='')
                self.assertEqual(ns_sym['ZONE_FLOOR']['blue'], 32)
                self.assertEqual(ns_sym['ZONE_FLOOR']['red'], 32)
                self.assertIn('blue', ns_sym['PRIMARY_FLOOR'])
                self.assertIn('red', ns_sym['PRIMARY_FLOOR'])
                # Warning for 'shared' emitted once (not duplicated for 'shared_r')
                w_sym = ns_sym['zone_floor_warnings']()
                self.assertEqual(len(w_sym), 1, f'{sym}: expected 1 warning for shared, got {w_sym}')
                self.assertIn("'shared'", w_sym[0])

        for sym in ('none', 'rotate', 'mirror'):
            with self.subTest(demo_sym=sym):
                ns_demo = _load_template(sym)
                self.assertEqual(ns_demo['zone_floor_warnings'](), [])


def _collar_cells(ns):
    """(i, j, floor_top) of every grid cell holding a 'diag' stand-in above a walkable floor top,
    i.e. the exposed floor slivers around prisms and floor-reaching buttresses."""
    out = []
    for i in range(ns['NX']):
        for j in range(ns['NY']):
            col = ns['cols'][i][j]
            if not any(m == 'diag' for _a, _b, m in col):
                continue
            kept = [(a, b, m) for a, b, m in col if m != 'diag']
            for f, c in ns['_air'](kept):
                if c - f >= 56:
                    out.append((i, j, f))
    return out


def _skin_at(ns, i, j, f, bs=None):
    """Whether cell (i, j) with floor top f is covered by a merged FLOOR_SKIN brush and by the
    floor body brush ending at f - FLOOR_SKIN (the skin must be split off, not added on top)."""
    x0, y0 = ns['XMIN'] + i * ns['C'], ns['YMIN'] + j * ns['C']
    skin = body = False
    if bs is None:
        bs = ns['brushes']()
    for x1, y1, z1, x2, y2, z2, _m, sk in bs:
        if x1 <= x0 and x2 >= x0 + ns['C'] and y1 <= y0 and y2 >= y0 + ns['C']:
            if sk and z1 == f - ns['FLOOR_SKIN'] and z2 == f:
                skin = True
            elif not sk and z2 == f - ns['FLOOR_SKIN']:
                body = True
    return skin, body


class TestFloorSkinUnderPrismStandins(unittest.TestCase):
    """CDEFG-51: 'diag' stand-ins must not suppress the FLOOR_MINLIGHT skin on collar floor cells."""
    LAYOUT = """
carve((-256, -256, 256, 256), 0, 224, 'dim', sym=False)
cylinder(-96, -80, 40, 0, 224, sides=12, kind='pillar', parts=False, sym=False)
chamfer((-256, -256, 256, 256), 'ne', 96, 0, 224, sym=False)
buttress((-256, 96, -224, 224), '-x', 0, 160, top_depth=8, solid=True, sym=False)
diag_wall(96, -160, 160, -96, 16, 0, 224, sym=False)
curved_wall(96, 128, 40, 96, 200, 340, 0, 96, segs=4, sym=False)
room_lamps((-256, -256, 256, 256), 224, step=512, value=120, sym=False)
spawn(-192, -192, 0, 45, 's1', sym=False)
spawn(-64, 64, 0, 315, 's2', sym=False)
"""

    def _collars_by_source(self, ns):
        cells = _collar_cells(ns)
        self.assertTrue(cells)
        by_src = {k: 0 for k in ('cylinder', 'chamfer', 'buttress', 'diag_wall', 'curved_wall')}
        for i, j, f in cells:
            x, y = ns['XMIN'] + (i + 0.5) * ns['C'], ns['YMIN'] + (j + 0.5) * ns['C']
            if math.hypot(x + 96, y + 80) < 40 + 24:
                by_src['cylinder'] += 1
            if x + y > 512 - 96 - 48 and x > 160 and y > 160:
                by_src['chamfer'] += 1
            if x < -224 and 96 <= y <= 224:
                by_src['buttress'] += 1
            if abs((x - y) - 256) < 48 and 0 < x < 256:
                by_src['diag_wall'] += 1
            if 24 < math.hypot(x - 96, y - 128) < 136:
                by_src['curved_wall'] += 1
        return by_src

    def test_collar_floor_cells_receive_minlight_skin(self):
        ns = _load_template('none', layout_src=self.LAYOUT, items_src='', bounds='auto')
        cells = _collar_cells(ns)
        self.assertTrue(cells)
        by_src = self._collars_by_source(ns)
        for src, n in by_src.items():
            self.assertGreater(n, 0, f'no collar floor cells found around {src}')
        bs = ns['brushes']()
        for i, j, f in cells:
            skin, body = _skin_at(ns, i, j, f, bs=bs)
            self.assertTrue(skin, f'cell ({i}, {j}) floor {f} has no FLOOR_MINLIGHT skin brush')
            self.assertTrue(body, f'cell ({i}, {j}) floor {f} lost its floor body brush below the skin')

    def test_collar_skin_is_func_group_minlight_and_map_stays_clean(self):
        ns = _load_template('none', layout_src=self.LAYOUT, items_src='')
        with tempfile.TemporaryDirectory() as td:
            mp, jp, data = _build_and_dump(ns, td)
            _, warnings, _ = _parse_map_clean(mp)
            self.assertEqual(warnings, [])
            chk = check.check_map(data, quiet=True)
            self.assertEqual(chk['problems'], [])
            self.assertEqual(chk['prism_separation'], [])
            self.assertEqual(chk['traps'], [])
            text = mp.read_text(encoding='utf-8')
        # the floor skins travel in one func_group carrying FLOOR_MINLIGHT, never in worldspawn
        self.assertIn(f'"_minlight" "{ns["FLOOR_MINLIGHT"]}"', text)
        heads = [ln for ln in text.splitlines() if '"classname"' in ln]
        self.assertEqual(heads.count('"classname" "func_group"'), 1)
        # every collar cell's footprint is covered by a floor-top brush inside that func_group block
        grp = text.split('"classname" "func_group"')[1].split('"classname"')[0]
        boxes = []
        for brush in grp.split('{')[1:]:
            pts = [tuple(map(float, m.groups())) for m in re.finditer(r'\( (-?[\d.]+) (-?[\d.]+) (-?[\d.]+) \)', brush)]
            if not pts:                                 # the next entity's opening brace
                continue
            boxes.append((min(p[0] for p in pts), min(p[1] for p in pts), min(p[2] for p in pts),
                          max(p[0] for p in pts), max(p[1] for p in pts), max(p[2] for p in pts)))
        self.assertTrue(boxes)
        for i, j, f in _collar_cells(ns):
            x0, y0 = ns['XMIN'] + i * ns['C'], ns['YMIN'] + j * ns['C']
            # brush points carry +1u texture-axis offsets, hence the tolerance
            self.assertTrue(any(b[0] <= x0 and b[3] >= x0 + ns['C'] - 1.5 and b[1] <= y0
                                and b[4] >= y0 + ns['C'] - 1.5 and abs(b[2] - (f - ns['FLOOR_SKIN'])) < 1.5
                                and abs(b[5] - f) < 1.5 for b in boxes),
                            f'cell ({i}, {j}) floor {f} missing from the func_group block')


FACE_RE = re.compile(r'\( (-?[\d.]+) (-?[\d.]+) (-?[\d.]+) \) \( (-?[\d.]+) (-?[\d.]+) (-?[\d.]+) \) '
             r'\( (-?[\d.]+) (-?[\d.]+) (-?[\d.]+) \) (\S+) (-?\d+) (-?\d+) ')
TOP, BOTTOM = 3, 2        # brush_text() face order: -x, -y, bottom, top, +y, +x


def _map_brushes(map_path):
    """Every worldspawn + func_group brush of a template map as (lo, hi, faces) with faces in
    brush_text() order, each face (normal-point, tex, xo, yo)."""
    text = pathlib.Path(map_path).read_text(encoding='utf-8')
    brushes = []
    for block in text.split('"classname" "worldspawn"')[1].split('"classname" "func_detail_illusionary"')[0].split('{')[1:]:
        faces = FACE_RE.findall(block.split('}')[0])
        if len(faces) != 6:
            continue
        pts = [tuple(float(v) for v in f[:3]) for f in faces]
        brushes.append((pts[0], pts[TOP], [(pts[k], faces[k][9], int(faces[k][10]), int(faces[k][11]))
                                           for k in range(6)]))
    return brushes


def _surface_tex_at(brushes, z, x, y, face):
    """Texture of the horizontal face (top or bottom) at height z over point (x, y), or None."""
    hits = []
    for lo, hi, faces in brushes:
        if lo[0] <= x < hi[0] and lo[1] <= y < hi[1] and abs((hi if face == TOP else lo)[2] - z) < 0.5:
            hits.append(faces[face][1])
    return hits[0] if len(hits) == 1 else None


class TestOffGridInlays(unittest.TestCase):
    """`inlay()` rects whose edges sit off the 16-unit grid, on a floor and on a ceiling."""
    ROOM = """
carve((-384, -256, 256, 256), 0, 224, 'hall', sym=False)
fill((-256, 192, 256, 256), 0, 16, None, sym=False)     # a raised solid, its top at 16
spawn(-224, -224, 0, 45, 's1', sym=False)
spawn(-320, 224, 0, 225, 's2', sym=False)
"""
    FLOOR_RECT = (-120, -72, 56, 40)          # every edge off the grid
    CEIL_RECT = (-200, 152, 24, 232)
    OCULUS_RECT = (-96, 192, 16, 256)         # sky over the east end of the ceiling inlay
    INLAYS = f"""
inlay({FLOOR_RECT}, 0, 'bk_stand', sym=False)
inlay({CEIL_RECT}, 224, 'bk_stand', ceiling=True, sym=False)
"""
    GRID_INLAYS = """
inlay((-128, -64, 64, 32), 0, 'bk_stand', sym=False)
inlay((-192, 160, 32, 224), 224, 'bk_stand', ceiling=True, sym=False)
"""

    def _build(self, layout, name):
        ns = _load_template('none', layout_src=self.ROOM + layout, items_src='')
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        mp, _, data = _build_and_dump(ns, self._td.name, name)
        return ns, mp, data

    def test_offgrid_inlay_faces_are_exact_and_collision_is_unchanged(self):
        ns, mp, data = self._build(self.INLAYS, 'inlaid')
        _, mp0, _ = self._build('', 'plain')
        _, warnings, _ = _parse_map_clean(mp)
        self.assertEqual(warnings, [])
        proc = subprocess.run([sys.executable, str(QMAP_DIR / 'collide_cmp.py'), str(mp0), str(mp)],
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn('collision: no difference found', proc.stdout)
        self.assertIn('projectile collision: no difference found', proc.stdout)
        self.assertEqual(check.check_map(data, quiet=True)['problems'], [])
        bs, bs0 = _map_brushes(mp), _map_brushes(mp0)
        for rect, z, face, label in ((self.FLOOR_RECT, 0, TOP, 'floor'), (self.CEIL_RECT, 224, BOTTOM, 'ceiling')):
            x0, y0, x1, y1 = rect
            inside_area = 0
            for lo, hi, faces in bs:
                if abs((hi if face == TOP else lo)[2] - z) > 0.5 or faces[face][1] != 'bk_stand':
                    continue
                # an inlay piece lies wholly inside the rect and is anchored to the rect's corner
                self.assertTrue(x0 <= lo[0] and hi[0] <= x1 and y0 <= lo[1] and hi[1] <= y1, (label, lo, hi))
                self.assertEqual(faces[face][2:], (-x0, y1), (label, lo, hi))
                inside_area += (hi[0] - lo[0]) * (hi[1] - lo[1])
            self.assertEqual(inside_area, (x1 - x0) * (y1 - y0), label)
            # every face inside the rect has the inlay, every face outside keeps its original
            for x in range(-384 + 4, 256, 8):
                for y in range(-256 + 4, 192, 8):
                    within = x0 <= x < x1 and y0 <= y < y1
                    got = _surface_tex_at(bs, z, x, y, face)
                    was = _surface_tex_at(bs0, z, x, y, face)
                    if within:
                        self.assertEqual(got, 'bk_stand', (label, x, y))
                    elif was is not None:
                        self.assertEqual(got, was, (label, x, y))
        # a raised solid top (16) is not at either inlay height: untouched
        self.assertEqual(_surface_tex_at(bs, 16, 0, 224, TOP), _surface_tex_at(bs0, 16, 0, 224, TOP))
        self.assertIsNotNone(_surface_tex_at(bs, 16, 0, 224, TOP))

    def test_ceiling_inlay_skips_sky_faces(self):
        ns, mp, _ = self._build(self.INLAYS + f"oculus({self.OCULUS_RECT}, 224, sym=False)\n", 'oculus')
        bs = _map_brushes(mp)
        x0, y0, x1, y1 = self.OCULUS_RECT
        for lo, hi, faces in bs:
            if abs(lo[2] - 224) > 0.5:
                continue
            over_sky = lo[0] < x1 and hi[0] > x0 and lo[1] < y1 and hi[1] > y0
            if over_sky:
                self.assertTrue(faces[BOTTOM][1].startswith('sky'), (lo, hi))
        for x in range(x0 + 4, x1, 8):
            for y in range(y0 + 4, y1, 8):
                if x < self.CEIL_RECT[2] and y < self.CEIL_RECT[3]:
                    self.assertTrue(_surface_tex_at(bs, 224, x, y, BOTTOM).startswith('sky'), (x, y))

    def test_own_corner_tops_take_an_inlay_whole_or_not_at_all(self):
        """A crate / stand / pad is textured from its own corner: a cut, or a cell run inside the rect
        beside one outside, would restart its texture (a seam)."""
        whole = """
fill((128, -64, 192, 0), 0, 48, 'crate', sym=False)
fill((0, -64, 64, 0), 0, 16, 'stand', sym=False)
fill((128, 64, 192, 128), 0, 8, 'pad', sym=False)
inlay((120, -72, 160, 8), 48, 'bk_stand', sym=False)      # half of the crate top: not inlaid
inlay((128, 56, 184, 128), 8, 'bk_stand', sym=False)      # all of the pad's cells, one edge short of it
inlay((-8, -72, 72, 8), 16, 'bk_stand', sym=False)        # the stand wholly inside: inlaid
"""
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            _, mp, _ = self._build(whole, 'own')
            _, mp0, _ = self._build(whole.replace('inlay(', '#inlay('), 'own_plain')
        # the build names each inlay that overlaps an own-corner block without covering it, once
        self.assertEqual([ln for ln in err.getvalue().splitlines() if ln.startswith('note:')], [
            'note: inlay((120, -72, 160, 8), z=48) overlaps a crate block (128, -64, 192, 0) at z=48 '
            'without covering it: that top is left un-inlaid (it is textured from its own corner, '
            'so it takes an inlay whole or not at all)',
            'note: inlay((128, 56, 184, 128), z=8) overlaps a pad block (128, 64, 192, 128) at z=8 '
            'without covering it: that top is left un-inlaid (it is textured from its own corner, '
            'so it takes an inlay whole or not at all)'])
        bs, bs0 = _map_brushes(mp), _map_brushes(mp0)
        for (x0, y0, x1, y1), z in (((128, -64, 192, 0), 48), ((0, -64, 64, 0), 16), ((128, 64, 192, 128), 8)):
            rect = (x0, y0, x1, y1)

            def tops(b):
                return [f for lo, hi, f in b if abs(hi[2] - z) < 0.5 and lo[0] < x1 and hi[0] > x0
                        and lo[1] < y1 and hi[1] > y0]
            self.assertEqual(len(tops(bs0)), 1, rect)         # sanity: one brush in the plain build
        # the half-covered crate and the pad keep every face and offset they had without the inlays
        for z, rect in ((48, (128, -64, 192, 0)), (8, (128, 64, 192, 128))):
            x0, y0, x1, y1 = rect
            same = lambda b: [f for lo, hi, f in b if abs(hi[2] - z) < 0.5 and lo[0] == x0 and lo[1] == y0]
            self.assertEqual(same(bs), same(bs0), rect)
        # the stand is one inlaid brush, anchored to the inlay rect's corner (-x0, y1)
        stand = [b for b in bs if b[0] == (0.0, -64.0, 0.0) and b[1] == (64.0, 0.0, 16.0)]
        self.assertEqual(len(stand), 1)
        self.assertEqual(stand[0][2][TOP][1:], ('bk_stand', 8, 8))
        self.assertEqual(_surface_tex_at(bs, 48, 140, -60, TOP), 'bk_cratetop')      # the inlaid half
        self.assertEqual(_surface_tex_at(bs, 48, 180, -60, TOP), 'bk_cratetop')      # the other half

    def test_inlay_rejects_fractional_edges(self):
        ns = _load_template('none', layout_src=self.ROOM, items_src='')
        ns['inlay'](self.FLOOR_RECT, 0, 'bk_stand', sym=False)
        with self.assertRaises(AssertionError):
            ns['inlay']((-120.5, -72, 56, 40), 0, 'bk_stand', sym=False)
        self.assertEqual(len(ns['FLOOR_DECALS']), 1)

    def test_on_grid_inlays_are_not_split(self):
        ns, mp, _ = self._build(self.GRID_INLAYS, 'grid')
        bs = ns['brushes']()
        self.assertEqual(ns['_split_offgrid_decals'](bs), bs)
        for lo, hi, faces in _map_brushes(mp):
            for v in (lo[0], hi[0], lo[1], hi[1]):
                self.assertEqual(v % ns['C'], 0, (lo, hi))


class TestTemplateDemoAllSymmetryModes(unittest.TestCase):
    def test_template_demo_builds_cleanly_in_all_three_sym_modes(self):
        counts = {}
        for sym in ('none', 'rotate', 'mirror'):
            with self.subTest(sym=sym):
                ns = _load_template(sym)
                counts[sym] = {
                    'sloped_ceils': len(ns['SLOPED_CEILS']),
                    'trusses': len(ns['TRUSSES']),
                    'buttresses': len(ns['BUTTRESSES']),
                    'diag_ramps': len(ns['DIAG_RAMPS']),
                    'arch_trims': len(ns['ARCH_TRIMS']),
                    'prism_groups': len({m.get('group') for m in ns['PRISM_META'] if m.get('group') is not None}),
                    'cyl_prisms': sum(1 for _p, _z0, _z1, k in ns['PRISMS'] if k == 'pillar'),
                }
                with tempfile.TemporaryDirectory() as td:
                    mp, _, data = _build_and_dump(ns, td, f'demo_{sym}')
                    b, warnings, _ = _parse_map_clean(mp)
                    self.assertEqual(warnings, [], f'SYM={sym} collide_cmp warnings: {warnings}')
                    self.assertGreater(len(b['solid']), 100)
                    chk = check.check_map(data, quiet=True)
                    self.assertEqual(chk['problems'], [], f'SYM={sym} problems: {chk["problems"]}')
                    self.assertEqual(chk['item_problems'], [], f'SYM={sym} item_problems: {chk["item_problems"]}')
                    self.assertEqual(chk['traps'], [], f'SYM={sym} traps')
                    self.assertEqual(chk['stair_feet'], [], f'SYM={sym} stair_feet: {chk["stair_feet"]}')
                    self.assertEqual(chk['blocked_stairs'], [], f'SYM={sym} blocked_stairs: {chk["blocked_stairs"]}')
                    self.assertGreater(len(data.get('stairs', [])), 0, f'SYM={sym} missing stairs in JSON')
                    self.assertEqual(chk['slots'], [], f'SYM={sym} slots: {chk["slots"]}')
                    self.assertEqual(chk['prism_separation'], [], f'SYM={sym} prism_sep: {chk["prism_separation"]}')
                    self.assertEqual(chk['pockets'], [], f'SYM={sym} pockets: {chk["pockets"]}')
                    self.assertEqual(chk['floating_solids'], [], f'SYM={sym} floating_solids: {chk["floating_solids"]}')
                    self.assertEqual(chk['arch_backing'], [], f'SYM={sym} arch_backing: {chk["arch_backing"]}')
                    self.assertEqual(chk['arch_trims'], [], f'SYM={sym} arch_trims: {chk["arch_trims"]}')
                    self.assertEqual(chk['panel_problems'], [], f'SYM={sym} panel_problems: {chk["panel_problems"]}')
                    self.assertEqual(chk['sky_curtains'], [], f'SYM={sym} sky_curtains: {chk["sky_curtains"]}')
                    self.assertEqual(chk['team_symmetry'], [], f'SYM={sym} team_symmetry: {chk["team_symmetry"]}')
                    self.assertEqual(chk['vertical_openings'], [], f'SYM={sym} vertical_openings: {chk["vertical_openings"]}')
                    self.assertEqual(chk['mechanics'], [], f'SYM={sym} mechanics: {chk["mechanics"]}')
                    # Source-level texcheck: zero illusionary content hazards, sky overlaps, or sky curtains
                    report = texcheck.audit(mp, wad_paths=[])
                    bad_codes = [
                        f for f in report['findings']
                        if f['code'] in ('illusionary-contents', 'sky-overlap', 'sky-curtain')
                    ]
                    self.assertEqual(bad_codes, [], f'SYM={sym} hazards: {bad_codes}')
        # Symmetric modes must actually emit copied geometry for every new primitive family
        for sym in ('rotate', 'mirror'):
            for key, base_n in counts['none'].items():
                self.assertGreater(counts[sym][key], base_n,
                                   f'SYM={sym} did not emit symmetric copies for {key}: {counts[sym][key]} <= {base_n}')

    def test_stairs_records_flights_and_symmetry_rev_in_json(self):
        layout = """
carve((-768, -768, 768, 768), -64, 256, 'hall', sym=False)
stairs(128, 64, 256, 128, 'x', -64, 0, run=32, rev=False)
stairs(256, 256, 320, 384, 'y', -64, 0, run=32, rev=True)
spawn(0, 0, -64, 0, 's', sym=False)
"""
        expected = {
            'none': [
                [[128, 64, 256, 128], 'x', -64, 0, False, 32],
                [[256, 256, 320, 384], 'y', -64, 0, True, 32],
            ],
            'rotate': [
                [[128, 64, 256, 128], 'x', -64, 0, False, 32],
                [[-256, -128, -128, -64], 'x', -64, 0, True, 32],
                [[256, 256, 320, 384], 'y', -64, 0, True, 32],
                [[-320, -384, -256, -256], 'y', -64, 0, False, 32],
            ],
            'mirror': [
                [[128, 64, 256, 128], 'x', -64, 0, False, 32],
                [[-256, 64, -128, 128], 'x', -64, 0, True, 32],
                [[256, 256, 320, 384], 'y', -64, 0, True, 32],
                [[-320, 256, -256, 384], 'y', -64, 0, True, 32],
            ],
        }
        for sym, want in expected.items():
            with self.subTest(sym=sym):
                ns = _load_template(sym, layout_src=layout, items_src='')
                with tempfile.TemporaryDirectory() as td:
                    _, _, data = _build_and_dump(ns, td, f'stairs_{sym}')
                    self.assertEqual(data['stairs'], want)

    def test_blockout_liquid_textures_carry_qbsp_content_prefixes(self):
        import subprocess
        import collide_cmp

        # 1. texgen_blockout.py emits *water_bk and *lava_bk (never *bk_lava, which qbsp compiles as water)
        with tempfile.TemporaryDirectory() as td:
            subprocess.run(
                [sys.executable, str(TEMPLATE_DIR / 'texgen_blockout.py'), 'bktex'],
                cwd=td, check=True, capture_output=True, text=True,
            )
            wad_args = (pathlib.Path(td) / 'wad_args.txt').read_text(encoding='utf-8').splitlines()
            entries = dict(line.split('=', 1) for line in wad_args if '=' in line)
            self.assertIn('*water_bk', entries)
            self.assertIn('*lava_bk', entries)
            self.assertNotIn('*bk_water', entries)
            self.assertNotIn('*bk_lava', entries)
            self.assertEqual(collide_cmp.face_class('*water_bk'), 'water')
            self.assertEqual(collide_cmp.face_class('*lava_bk'), 'lava')
            self.assertTrue((pathlib.Path(td) / entries['*water_bk']).is_file())
            self.assertTrue((pathlib.Path(td) / entries['*lava_bk']).is_file())

        # 2. template/_core.py liquid() defaults to '*water_bk' and preserves explicit '*lava_bk'
        layout = """
carve((-256, -256, 256, 256), -64, 256, 'hall', sym=False)
liquid((-128, -128, 0, 128), -64, -16, sym=False)
liquid((64, -128, 192, 128), -64, -16, '*lava_bk', sym=False)
spawn(-192, 0, -64, 0, 's', sym=False)
"""
        ns = _load_template('none', layout_src=layout, items_src='')
        self.assertEqual(ns['liquids'][0][3], '*water_bk')
        self.assertEqual(ns['liquids'][1][3], '*lava_bk')

    def test_carve_pair_propagates_team_pair_to_arch_door_carve_tele_recess_and_rotunda(self):
        # Reproduce ctf_lantern_b2: carve_pair() records TEAM_PAIR so subsequent symmetric
        # arch_door(), carve(..., door=True/False), tele_recess(), and rotunda() calls
        # automatically substitute 'red_flag' on the opposite half instead of leaking 'blue_flag'.
        layout = """
carve((-256, -256, 256, 256), 0, 256, 'mid', sym=False)
carve_pair((320, -192, 640, 192), 0, 256, 'blue_flag', 'red_flag')
arch_door((256, -64, 320, 64), 'y', 0, 160, 'blue_flag')
carve((640, -64, 704, 64), 0, 160, 'blue_flag')
tele_recess(480, 192, 0, 0, 0, 0, 0, side='+y', th='blue_flag', height=128)
rotunda(480, -352, 96, 0, 256, 'blue_flag', sides=8)
carve((416, -256, 544, -192), 0, 160, 'blue_flag', door=True)
team_spawn(480, 0, 0, 180, team=2)
split_halves(('mid',))
"""
        for sym in ('rotate', 'mirror'):
            with self.subTest(sym=sym):
                ns = _load_template(sym, layout_src=layout, items_src='')
                self.assertEqual(ns['TEAM_PAIR'].get('blue_flag'), 'red_flag')
                self.assertEqual(ns['TEAM_PAIR'].get('red_flag'), 'blue_flag')
                with tempfile.TemporaryDirectory() as td:
                    _, _, data = _build_and_dump(ns, td, f'teampair_{sym}')
                self.assertEqual(data['sym'], sym)
                self.assertEqual(data['team_pair'].get('blue_flag'), 'red_flag')
                # Every doorway / room theme on x < 0 must be 'red_flag' (or 'mid_r'), never 'blue_flag'
                for sp in data['room_themes']:
                    cx = (sp['rect'][0] + sp['rect'][2]) / 2
                    if cx < 0:
                        self.assertNotEqual(sp['th'], 'blue_flag', f'SYM={sym} leaked span: {sp}')
                    else:
                        self.assertNotEqual(sp['th'], 'red_flag', f'SYM={sym} leaked span: {sp}')
                # Verify Red arch_door, tele_recess, and rotunda actually got 'red_flag'
                neg_door_ths = {sp['th'] for sp in data['room_themes']
                                if sp['door'] and (sp['rect'][0] + sp['rect'][2]) / 2 < 0}
                self.assertIn('red_flag', neg_door_ths)
                self.assertEqual(check.check_team_symmetry(data), [])

        # Control: if arch_door(..., 'blue_flag') is called BEFORE carve_pair (no TEAM_PAIR yet),
        # the doorway leaks 'blue_flag' onto the Red half and check_team_symmetry() flags it!
        leaky_layout = """
carve((-256, -256, 256, 256), 0, 256, 'mid', sym=False)
arch_door((256, -64, 320, 64), 'y', 0, 160, 'blue_flag')
carve_pair((320, -192, 640, 192), 0, 256, 'blue_flag', 'red_flag')
team_spawn(480, 0, 0, 180, team=2)
"""
        ns_bad = _load_template('rotate', layout_src=leaky_layout, items_src='')
        with tempfile.TemporaryDirectory() as td:
            _, _, data_bad = _build_and_dump(ns_bad, td, 'teampair_leak')
        leaks = check.check_team_symmetry(data_bad)
        self.assertEqual(len(leaks), 1, leaks)
        self.assertIn("'blue_flag'", leaks[0])
        self.assertIn('doorway', leaks[0])
        self.assertIn('x < 0', leaks[0])

    def test_point_light_and_per_light_color_override(self):
        layout = """
LIGHT_SCALE = 0.5
carve((-384, -256, 384, 256), 0, 256, 'under', sym=False)
point_light(128, 64, 48, 300, wait='1.1', color='255 124 44')
point_light(0, 0, 128, 240, color=(1, 0.45, 0.15), sym=True)
point_light(192, -64, 96, 200, wait=0.5, sym=False)
point_light(-192, 64, 96, 220, sym=False)
point_light(0, 128, 64, -120, sym=False)
lights.append((-64, -64, 64, 140, None, '210 228 232'))
lights.append((64, -64, 64, 130, '0.9'))
lights.append((64, 64, 64, 120))
spawn(-256, 0, 0, 0, 's1', sym=False)
spawn(256, 0, 0, 180, 's2', sym=False)
"""
        ns = _load_template('rotate', layout_src=layout, items_src='')
        # 2 symmetric lava lights + 1 deduplicated center light + 3 sym=False (incl. negative dark light) + 3 manual = 9
        self.assertEqual(len(ns['lights']), 9)
        with tempfile.TemporaryDirectory() as td:
            mp, _, _ = _build_and_dump(ns, td, 'point_light_rot')
            _, _, props = texcheck.map_data(mp)
        by_origin = {
            p['origin']: p for p in props if p.get('classname') == 'light'
        }
        # Symmetric lava accent lights scaled by LIGHT_SCALE=0.5 with custom _color & wait
        self.assertEqual(by_origin['128 64 48']['light'], '150')
        self.assertEqual(by_origin['128 64 48']['_color'], '255 124 44')
        self.assertEqual(by_origin['128 64 48']['wait'], '1.1')
        self.assertEqual(by_origin['-128 -64 48']['light'], '150')
        self.assertEqual(by_origin['-128 -64 48']['_color'], '255 124 44')
        self.assertEqual(by_origin['-128 -64 48']['wait'], '1.1')
        # Center (0, 0) deduplicated in rotate symmetry + tuple color normalized
        center_lights = [p for p in props if p.get('classname') == 'light' and p.get('origin') == '0 0 128']
        self.assertEqual(len(center_lights), 1)
        self.assertEqual(center_lights[0]['light'], '120')
        self.assertEqual(center_lights[0]['_color'], '1 0.45 0.15')
        self.assertEqual(center_lights[0]['wait'], '0.75')
        # Default theme color fallback when color omitted (incl. negative Quake dark light)
        default_col = ns['light_color']('under')
        self.assertEqual(by_origin['192 -64 96']['_color'], default_col)
        self.assertEqual(by_origin['192 -64 96']['wait'], '0.5')
        self.assertEqual(by_origin['-192 64 96']['_color'], default_col)
        self.assertEqual(by_origin['-192 64 96']['wait'], '0.75')
        self.assertEqual(by_origin['0 128 64']['light'], '-60')
        self.assertEqual(by_origin['0 128 64']['_color'], default_col)
        self.assertEqual(by_origin['0 128 64']['wait'], '0.75')
        # Manual 6-tuple with wait=None, 5-tuple, and 4-tuple compatibility
        self.assertEqual(by_origin['-64 -64 64']['_color'], '210 228 232')
        self.assertEqual(by_origin['-64 -64 64']['wait'], '0.75')
        self.assertEqual(by_origin['64 -64 64']['_color'], default_col)
        self.assertEqual(by_origin['64 -64 64']['wait'], '0.9')
        self.assertEqual(by_origin['64 64 64']['_color'], default_col)
        self.assertEqual(by_origin['64 64 64']['wait'], '0.75')
        # Mirror symmetry check
        ns_m = _load_template('mirror', layout_src=layout, items_src='')
        self.assertIn((-128, 64, 48, 150, '1.1', '255 124 44'), ns_m['lights'])
        # Validation checks
        for bad_kwargs in (
            dict(color='255 124'),
            dict(color='1 0.5 "bad"'),
            dict(color=(-1, 0, 0)),
            dict(color=(1, 2)),
            dict(value=0),
            dict(value=1),
            dict(value=-1),
            dict(wait=0),
        ):
            kw = dict(x=0, y=0, z=64, value=200)
            kw.update(bad_kwargs)
            with self.assertRaises(ValueError):
                ns['point_light'](**kw)

    def test_stairs_base_none_warns_when_punching_through_stacked_room(self):
        # Exact ctf_lantern_b1 repro: stacked upper balcony [64..192] over lower undercroft [-128..0].
        # Omitting base=64 fills down to BOT through [-128..0] and must warn on stderr, JSON, and check.py
        # without silently clamping geometry.
        base_rooms = """
carve((-256, -256, 256, 256), -128, 0, 'under', sym=False)
carve((-256, -256, 256, 256), 64, 192, 'balc', sym=False)
spawn(-192, 0, 64, 0, 's1', sym=False)
spawn(192, 0, -128, 180, 's2', sym=False)
"""
        ns_warn = _load_template(
            'none',
            layout_src=base_rooms + "\nstairs(0, -64, 64, 64, 'x', 64, 96, rev=True, sym=False)\n",
            items_src='',
        )
        warns = ns_warn['stair_warnings']()
        self.assertEqual(len(warns), 1, warns)
        self.assertIn('base=None', warns[0])
        self.assertIn('[-128..0]', warns[0])
        self.assertIn('base=64', warns[0])
        with tempfile.TemporaryDirectory() as td:
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                _, _, data = _build_and_dump(ns_warn, td, 'stairs_punch')
            self.assertIn('[-128..0]', err.getvalue())
            self.assertEqual(data['stair_warnings'], warns)
            chk_out = io.StringIO()
            with contextlib.redirect_stdout(chk_out):
                chk = check.check_map(data, quiet=False)
            self.assertEqual(chk['stair_warnings'], warns)
            self.assertIn('STAIR WARNINGS (1):', chk_out.getvalue())
            # Geometry is warned, not silently clamped: lower air under the step was filled solid
            ci = (16 - ns_warn['XMIN']) // ns_warn['C']
            cj = (0 - ns_warn['YMIN']) // ns_warn['C']
            self.assertFalse(any(b <= 0 for _, b in ns_warn['_col_air'](ns_warn['cols'][ci][cj])))

        # Explicit base=64 silences warning and preserves the lower room intact
        ns_ok = _load_template(
            'none',
            layout_src=base_rooms + "\nstairs(0, -64, 64, 64, 'x', 64, 96, rev=True, base=64, sym=False)\n",
            items_src='',
        )
        self.assertEqual(ns_ok['stair_warnings'](), [])
        ci = (16 - ns_ok['XMIN']) // ns_ok['C']
        cj = (0 - ns_ok['YMIN']) // ns_ok['C']
        self.assertIn((-128, 0), ns_ok['_col_air'](ns_ok['cols'][ci][cj]))

        # Explicit base=BOT silences warning when punching down is intentional
        ns_bot = _load_template(
            'none',
            layout_src=base_rooms + "\nstairs(0, -64, 64, 64, 'x', 64, 96, rev=True, base=BOT, sym=False)\n",
            items_src='',
        )
        self.assertEqual(ns_bot['stair_warnings'](), [])

        # Single tall room (ctf_strata style): stairs rising from a mezzanine inside [0..384] has no
        # separate lower room below solid, so base=None must NOT warn.
        tall_layout = """
carve((-256, -256, 256, 256), 0, 384, 'hall', sym=False)
stairs(0, -64, 128, 64, 'x', 128, 192, sym=False)
spawn(-192, 0, 0, 0, 's1', sym=False)
"""
        ns_tall = _load_template('none', layout_src=tall_layout, items_src='')
        self.assertEqual(ns_tall['stair_warnings'](), [])

        # Symmetric copy punch-through & flank punch-through are both detected
        sym_layout = """
carve((-256, -128, -64, 128), -128, 0, 'under', sym=False)
carve((-256, -128, 256, 128), 64, 192, 'balc', sym=False)
stairs(64, -64, 128, 64, 'x', 64, 96, sym=True)
spawn(192, 0, 64, 180, 's1', sym=False)
"""
        ns_sym = _load_template('rotate', layout_src=sym_layout, items_src='')
        self.assertEqual(len(ns_sym['stair_warnings']()), 1)
        self.assertIn('[-128..0]', ns_sym['stair_warnings']()[0])

        flank_layout = """
carve((-64, 64, 192, 192), -128, 0, 'under', sym=False)
carve((-256, -128, 256, 256), 64, 192, 'balc', sym=False)
stairs(0, -64, 128, 64, 'x', 64, 128, flank='+y', sym=False)
spawn(-192, 0, 64, 0, 's1', sym=False)
"""
        ns_flank = _load_template('none', layout_src=flank_layout, items_src='')
        self.assertEqual(len(ns_flank['stair_warnings']()), 1)
        self.assertIn('[-128..0]', ns_flank['stair_warnings']()[0])

        # Legacy JSON without stair_warnings key stays silent and compatible
        with tempfile.TemporaryDirectory() as td:
            _, _, data_ok = _build_and_dump(ns_ok, td, 'stairs_legacy')
        legacy = {k: v for k, v in data_ok.items() if k != 'stair_warnings'}
        self.assertEqual(check.check_map(legacy, quiet=True)['stair_warnings'], [])

        # Template demo across all symmetry modes emits zero stair warnings
        for sym in ('none', 'rotate', 'mirror'):
            ns_demo = _load_template(sym)
            self.assertEqual(ns_demo['stair_warnings'](), [], sym)

    def test_ambient_q1_entities_symmetry_and_validation(self):
        layout = """
carve((-384, -256, 384, 256), 0, 256, 'hall', sym=False)
ambient('drip', 128, 64, 48)
ambient('ambient_drone', 0, 0, 96, sym=True)
ambient('comp_hum', 64, -64, 64, sym=False)
ambient('fluoro_buzz', -64, 64, 128, sym=False)
ambient('ambient_flouro_buzz', -96, 64, 128, sym=False)
ambient('light_buzz', -128, 64, 128, sym=False)
ambient('wind', -160, 64, 128, sym=False)
ambient('swamp1', -192, 64, 128, sym=False)
ambient('swamp2', -224, 64, 128, sym=False)
ambient('thunder', -256, 64, 128, sym=False)
ambient('DRIP', 0, 128, 48, sym=True)
spawn(-256, 0, 0, 0, 's1', sym=False)
spawn(256, 0, 0, 180, 's2', sym=False)
"""
        ns_rot = _load_template('rotate', layout_src=layout, items_src='')
        # 2x drip(128,64)/(-128,-64) + 1x deduped drone(0,0) + 8x sym=False + 2x DRIP(0,128)/(0,-128) = 13
        self.assertEqual(len(ns_rot['AMBIENTS']), 13)
        with tempfile.TemporaryDirectory() as td:
            mp, _, data = _build_and_dump(ns_rot, td, 'ambient_q1_rot')
            _, _, props = texcheck.map_data(mp)
        amb_props = [p for p in props if p.get('classname', '').startswith('ambient_')]
        self.assertEqual(len(amb_props), 13)
        self.assertEqual(len(data['ambients']), 13)
        by_org = {p['origin']: p for p in amb_props}
        self.assertEqual(by_org['128 64 48'], {'classname': 'ambient_drip', 'origin': '128 64 48'})
        self.assertEqual(by_org['-128 -64 48'], {'classname': 'ambient_drip', 'origin': '-128 -64 48'})
        self.assertEqual(by_org['0 0 96'], {'classname': 'ambient_drone', 'origin': '0 0 96'})
        self.assertEqual(by_org['64 -64 64']['classname'], 'ambient_comp_hum')
        self.assertEqual(by_org['-64 64 128']['classname'], 'ambient_flouro_buzz')
        self.assertEqual(by_org['-96 64 128']['classname'], 'ambient_flouro_buzz')
        self.assertEqual(by_org['-128 64 128']['classname'], 'ambient_light_buzz')
        self.assertEqual(by_org['-160 64 128']['classname'], 'ambient_suck_wind')
        self.assertEqual(by_org['-192 64 128']['classname'], 'ambient_swamp1')
        self.assertEqual(by_org['-224 64 128']['classname'], 'ambient_swamp2')
        self.assertEqual(by_org['-256 64 128']['classname'], 'ambient_thunder')
        self.assertEqual(by_org['0 128 48']['classname'], 'ambient_drip')
        self.assertEqual(by_org['0 -128 48']['classname'], 'ambient_drip')
        self.assertEqual(ns_rot['wiring_warnings'](), [])

        # Mirror symmetry deduplicates points on x == 0 (both (0, 0) and (0, 128))
        ns_mir = _load_template('mirror', layout_src=layout, items_src='')
        self.assertEqual(len(ns_mir['AMBIENTS']), 12)
        mir_orgs = {(a['classname'], tuple(a['origin'])) for a in ns_mir['AMBIENTS']}
        self.assertIn(('ambient_drip', (-128, 64, 48)), mir_orgs)
        self.assertEqual(sum(1 for a in ns_mir['AMBIENTS'] if a['origin'] == [0, 128, 48]), 1)

        # Default template/_layout.py emits demo ambient_drip & ambient_drone cleanly across all SYM modes
        for sym, expected_n in (('none', 2), ('rotate', 3), ('mirror', 3)):
            ns_demo = _load_template(sym)
            self.assertEqual(len(ns_demo['AMBIENTS']), expected_n, sym)
            classes = {a['classname'] for a in ns_demo['AMBIENTS']}
            self.assertEqual(classes, {'ambient_drip', 'ambient_drone'}, sym)

        # Validation checks (unknown kind, Q2 paths/options, invalid coords/bounds)
        for args, kwargs in (
            (('unknown_sound', 0, 0, 64), {}),
            (('world/amb18.wav', 0, 0, 64), {}),
            (('ambient_fluoro_buzz', 0, 0, 64), {}),
            (('drip', 0, 0, 64), {'volume': 0.5}),
            (('drip', 0, 0, 64), {'attenuation': 3}),
            (('drip', 0, 0, 64), {'looped': False}),
            (('drip', 0, 0, 64), {'looped': 'off'}),
            (('drip', 0, 0, 64), {'reliable': True}),
            (('drip', 0, 0, 64), {'spawnflags': 1}),
            (('drip', 0, 0, 64), {'targetname': 's1'}),
            (('drip', 1536, 0, 64), {}),
            (('drip', 0, 0, -256), {}),
            (('drip', True, 0, 64), {}),
            (('drip', float('nan'), 0, 64), {}),
            (('drip "bad"', 0, 0, 64), {}),
            (('', 0, 0, 64), {}),
        ):
            with self.subTest(args=args, kwargs=kwargs):
                with self.assertRaises(ValueError):
                    ns_rot['ambient'](*args, **kwargs)

    def test_zone_uses_all_eight_bk_zones_then_round_robins_least_used(self):
        # Non-CTF map with 10 themes: first 6 take z1..z6, 7th unlocks z0, 8th unlocks z7
        # (all 8 distinct with zero stderr notes), 9th+ round-robin least-used with stderr note.
        ns = _load_template('none', layout_src='', items_src='')
        err_first8 = io.StringIO()
        with contextlib.redirect_stderr(err_first8):
            first8 = [ns['zone'](f't{i}') for i in range(1, 9)]
        self.assertEqual(first8, ['z1', 'z2', 'z3', 'z4', 'z5', 'z6', 'z0', 'z7'])
        self.assertEqual(err_first8.getvalue(), '')

        err_extra = io.StringIO()
        with contextlib.redirect_stderr(err_extra):
            extra = [ns['zone'](f't{i}') for i in range(9, 12)]
        self.assertEqual(extra, ['z0', 'z1', 'z2'])
        self.assertIn("zone('t9') reusing blockout zone 'z0'", err_extra.getvalue())
        self.assertIn("zone('t10') reusing blockout zone 'z1'", err_extra.getvalue())
        self.assertIn("zone('t11') reusing blockout zone 'z2'", err_extra.getvalue())

        # CTF map: 'blue' and 'red' still claim z0 and z7 even if carved after 6 neutral themes
        ns_ctf = _load_template('none', layout_src='', items_src='')
        neutrals = [ns_ctf['zone'](f'mid{i}') for i in range(1, 7)]
        self.assertEqual(neutrals, ['z1', 'z2', 'z3', 'z4', 'z5', 'z6'])
        self.assertEqual(ns_ctf['zone']('blue'), 'z0')
        self.assertEqual(ns_ctf['zone']('red'), 'z7')

        # CTF map with 7, 8, or 9 neutrals carved BEFORE 'blue' and 'red': bases always get z0/z7
        # and any earlier auto-assigned neutrals on z0/z7 are relocated to non-team zones.
        for n_pre in (7, 8, 9):
            with self.subTest(n_pre=n_pre):
                ns_late = _load_template('none', layout_src='', items_src='')
                err_late = io.StringIO()
                with contextlib.redirect_stderr(err_late):
                    for i in range(1, n_pre + 1):
                        ns_late['zone'](f'mid{i}')
                    self.assertEqual(ns_late['zone']('blue'), 'z0')
                    self.assertEqual(ns_late['zone']('red'), 'z7')
                self.assertNotIn("sharing blockout zone", err_late.getvalue())
                self.assertIn("moved to blockout zone", err_late.getvalue())
                for i in range(1, n_pre + 1):
                    self.assertNotIn(ns_late['zone'](f'mid{i}'), ('z0', 'z7'))

        # Single-base map with 7 neutrals before 'blue' (no 'red'): mid7 moves to unused 'z7' quietly
        ns_one_base = _load_template('none', layout_src='', items_src='')
        err_one_base = io.StringIO()
        with contextlib.redirect_stderr(err_one_base):
            for i in range(1, 8):
                ns_one_base['zone'](f'mid{i}')
            self.assertEqual(ns_one_base['zone']('blue'), 'z0')
        self.assertEqual(err_one_base.getvalue(), '')
        self.assertEqual(ns_one_base['zone']('mid7'), 'z7')
        self.assertEqual(len(set(ns_one_base['ZONE_OF'].values())), 8)

        # Exhaustive carve orders (0..12 neutrals with blue/red at every position, plus
        # ctf_bastion and ctf_circuit orders): bases always hold z0/z7 exclusively, neutrals
        # stay balanced across z1..z6.
        ns_sweep = _load_template('none', layout_src='', items_src='')
        for n_mid in range(13):
            mids_list = [f'm{i}' for i in range(n_mid)]
            for b_pos in range(n_mid + 1):
                for r_pos in range(n_mid + 2):
                    order = list(mids_list)
                    order.insert(b_pos, 'blue')
                    order.insert(r_pos, 'red')
                    ns_sweep['ZONE_OF'].clear()
                    ns_sweep['_AUTO_ZONES'].clear()
                    with contextlib.redirect_stderr(io.StringIO()):
                        for th in order:
                            ns_sweep['zone'](th)
                    self.assertEqual(ns_sweep['ZONE_OF']['blue'], 'z0')
                    self.assertEqual(ns_sweep['ZONE_OF']['red'], 'z7')
                    neutral_zones = [ns_sweep['ZONE_OF'][m] for m in mids_list]
                    self.assertNotIn('z0', neutral_zones)
                    self.assertNotIn('z7', neutral_zones)
                    if n_mid >= 6:
                        counts = [neutral_zones.count(f'z{k}') for k in range(1, 7)]
                        self.assertLessEqual(max(counts) - min(counts), 1)

        for name, order in (
            ('ctf_bastion', ['mid', 'corridor_b', 'corridor_r', 'upper_b', 'upper_r',
                             'under_b', 'under_r', 'side_b', 'side_m', 'side_r',
                             'blue', 'red', 'blueflag', 'redflag']),
            ('ctf_circuit', ['mid', 'high_m', 'low_m', 'spoke_b', 'spoke_r',
                             'high_b', 'high_r', 'low_b', 'low_r',
                             'blue', 'red', 'blueflag', 'redflag']),
        ):
            with self.subTest(example=name):
                ns_sweep['ZONE_OF'].clear()
                ns_sweep['_AUTO_ZONES'].clear()
                with contextlib.redirect_stderr(io.StringIO()):
                    for th in order:
                        ns_sweep['zone'](th)
                self.assertEqual(ns_sweep['ZONE_OF']['blue'], 'z0')
                self.assertEqual(ns_sweep['ZONE_OF']['red'], 'z7')
                for th in order:
                    if th not in ('blue', 'red'):
                        self.assertNotIn(ns_sweep['ZONE_OF'][th], ('z0', 'z7'))

        # Manual ZONE_OF entries (pre-populated or explicitly overwritten after carve) stay put
        # when 'blue'/'red' claims z0/z7, and emit the sharing note.
        ns_pin = _load_template('none', layout_src='', items_src='')
        ns_pin['ZONE_OF']['pinned'] = 'z0'
        ns_pin['zone']('overwritten')
        ns_pin['ZONE_OF']['overwritten'] = 'z7'
        err_pin = io.StringIO()
        with contextlib.redirect_stderr(err_pin):
            self.assertEqual(ns_pin['zone']('blue'), 'z0')
            self.assertEqual(ns_pin['zone']('red'), 'z7')
        self.assertEqual(ns_pin['ZONE_OF']['pinned'], 'z0')
        self.assertEqual(ns_pin['ZONE_OF']['overwritten'], 'z7')
        self.assertIn("zone('blue') sharing blockout zone 'z0'", err_pin.getvalue())
        self.assertIn("zone('red') sharing blockout zone 'z7'", err_pin.getvalue())

        # CTF map with 'blue'/'red' carved first and 9 neutral themes: round-robin skips team zones
        ns_ctf_many = _load_template('none', layout_src='', items_src='')
        self.assertEqual(ns_ctf_many['zone']('blue'), 'z0')
        self.assertEqual(ns_ctf_many['zone']('red'), 'z7')
        err_ctf_many = io.StringIO()
        with contextlib.redirect_stderr(err_ctf_many):
            mids = [ns_ctf_many['zone'](f'mid{i}') for i in range(1, 10)]
        self.assertEqual(mids, ['z1', 'z2', 'z3', 'z4', 'z5', 'z6', 'z1', 'z2', 'z3'])
        self.assertNotIn('z0', mids)
        self.assertNotIn('z7', mids)

        # Custom pre-populated team zones in ZONE_OF are also skipped by neutral round-robin
        ns_custom_team = _load_template('none', layout_src='', items_src='')
        ns_custom_team['ZONE_OF'].update({'blue': 'z2', 'red': 'z5'})
        err_ct = io.StringIO()
        with contextlib.redirect_stderr(err_ct):
            ct_mids = [ns_custom_team['zone'](f'm{i}') for i in range(1, 9)]
        self.assertEqual(ct_mids[:6], ['z1', 'z3', 'z4', 'z6', 'z0', 'z7'])
        self.assertEqual(ct_mids[6:], ['z0', 'z1'])
        self.assertNotIn('z2', ct_mids)
        self.assertNotIn('z5', ct_mids)

        # Pre-populated ZONE_OF with duplicate z0 avoids piling onto z0 once all 8 are used
        ns_manual = _load_template('none', layout_src='', items_src='')
        ns_manual['ZONE_OF'].update({
            'a': 'z0', 'b': 'z0', 'c': 'z1', 'd': 'z2',
            'e': 'z3', 'f': 'z4', 'g': 'z5', 'h': 'z6', 'i': 'z7',
        })
        err_man = io.StringIO()
        with contextlib.redirect_stderr(err_man):
            self.assertEqual(ns_manual['zone']('j'), 'z1')
        self.assertIn("reusing blockout zone 'z1'", err_man.getvalue())

    def test_room_lamps_wall_margin_and_manual_wall_adjacent_lamp_cornice(self):
        import texcheck

        # 1. Narrow room with oculus (CDEFG-175 repro): room_lamps() keeps a 16u wall margin
        #    rather than nudging the displaced lamp flush against the y=64 / y=224 wall.
        layout_oculus = """
carve((-1056, 64, -640, 224), 0, 384, 'overlook', sym=False)
oculus((-832, 96, -672, 192), 384, sym=False)
room_lamps((-1056, 64, -640, 224), 384, step=256, value=380, sym=False)
spawn(-960, 144, 0, 0, 's1', sym=False)
"""
        ns_oc = _load_template('none', layout_src=layout_oculus, items_src='')
        self.assertGreaterEqual(len(ns_oc['lights']), 1)
        for lx, ly, *_ in ns_oc['lights']:
            self.assertGreaterEqual(lx, -1056 + 32)
            self.assertLessEqual(lx, -640 - 32)
            self.assertGreaterEqual(ly, 64 + 32)
            self.assertLessEqual(ly, 224 - 32)

        # 2. Full-length oculus leaving only 32u strips along both walls: room_lamps() skips
        #    placing any lamp rather than shoving one flush against the wall.
        layout_skip = """
carve((-256, 0, 256, 160), 0, 256, 'narrow', sym=False)
oculus((-256, 32, 256, 128), 256, sym=False)
spawn(0, 80, 0, 0, 's1', sym=False)
"""
        ns_skip = _load_template('none', layout_src=layout_skip, items_src='')
        err_skip = io.StringIO()
        with contextlib.redirect_stderr(err_skip):
            ns_skip['room_lamps']((-256, 0, 256, 160), 256, step=256, value=320, sym=False)
        self.assertEqual(ns_skip['lights'], [])
        self.assertIn('placed 0 lamps', err_skip.getvalue())

        # 3. Internal pillar/baffle border check: _lamp_spot() rejects a spot flush against a pillar
        layout_pillar = """
carve((-256, -256, 256, 256), 0, 256, 'hall', sym=False)
fill((-64, -64, 0, 64), 0, 256, 'pillar', sym=False)
spawn(128, 0, 0, 0, 's1', sym=False)
"""
        ns_pil = _load_template('none', layout_src=layout_pillar, items_src='')
        # (16, 0) has lamp box [0..32, -16..16], touching pillar at x=0 -> must be rejected at reach=0
        self.assertIsNone(ns_pil['_lamp_spot']((-256, -256, 256, 256), 16, 0, 256, reach=0))
        # (32, 0) has lamp box [16..48, -16..16], 16u clear of pillar at x=0 -> accepted
        self.assertEqual(ns_pil['_lamp_spot']((-256, -256, 256, 256), 32, 0, 256, reach=0), (32, 0))

        # 4. Intentional manual wall-adjacent lamp(): wall cornice anchors above 'lamp' to the
        #    real room ceiling (384) -> 0 texcheck wall-course findings on bk_trim, and continuous
        #    rib height under WALL_GRAMMAR='ribbed'.
        for grammar in ('banded', 'ribbed'):
            layout_manual = f"""
WALL_GRAMMAR = {grammar!r}
carve((-1056, 64, -640, 224), 0, 384, 'overlook', sym=False)
lamp(-752, 80, 384, value=380, sym=False)
spawn(-960, 144, 0, 0, 's1', sym=False)
"""
            with self.subTest(grammar=grammar):
                ns_man = _load_template('none', layout_src=layout_manual, items_src='')
                periods = {
                    'bk_base': (64, 32), 'bk_trim': (64, 16), 'bk_lampbox': (32, 16),
                    'bk_light': (32, 32), 'bk_z1_wall': (128, 128), 'bk_z1_flr': (64, 64),
                    'bk_z1_ceil': (64, 64), 'bk_z1_strp': (64, 16),
                }
                with tempfile.TemporaryDirectory() as td:
                    mp, _, _ = _build_and_dump(ns_man, td, f'manual_wall_lamp_{grammar}')
                    faces, brushes, _ = texcheck.map_data(mp)
                for face in faces:
                    face.period = periods.get(face.texture.lower())
                vis = texcheck.source_visibility(faces, brushes)
                course_findings = [f for f in texcheck.alignment_checks(vis) if f['code'] == 'wall-course']
                self.assertEqual(course_findings, [], course_findings)


if __name__ == '__main__':
    unittest.main()
