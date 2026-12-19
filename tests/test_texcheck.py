"""Self-contained texture lint, source mapping, WAD, and player-floor regressions."""
import contextlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'qmap'))
import texcheck
from test_collide_cmp import box_faces, brush_block, entity_block
from test_render import write_bsp


def write_wad(path, textures):
    payload, entries, offset = [], [], 12
    for name, (width, height) in textures.items():
        blob = struct.pack('<16sII4I', name.encode(), width, height, 40, 0, 0, 0) + bytes(width * height)
        payload.append(blob)
        entries.append(struct.pack('<iii4B16s', offset, len(blob), len(blob), 0x44, 0, 0, 0, name.encode()))
        offset += len(blob)
    Path(path).write_bytes(b'WAD2' + struct.pack('<ii', len(entries), offset) + b''.join(payload + entries))


def wall(ident, start=0, end=64, bottom=0, top=128, shifts=(0, 32), period=(128, 128)):
    return texcheck.Face(ident, 'stone', np.array([[0, start, bottom], [0, end, bottom],
                                                 [0, end, top], [0, start, top]], dtype=float),
                         np.array([1., 0, 0]), np.array([[0., 1, 0], [0., 0, -1]]), np.array(shifts), period)


def horizontal(ident, texture, rect, height, normal=-1):
    lower_x, lower_y, upper_x, upper_y = rect
    return texcheck.Face(ident, texture, np.array([[lower_x, lower_y, height], [upper_x, lower_y, height],
                                                  [upper_x, upper_y, height], [lower_x, upper_y, height]], dtype=float),
                         np.array([0., 0, normal]), np.array([[1., 0, 0], [0., -1, 0]]), np.zeros(2), (128, 128))


def floor_bsp(path, *, lighting=bytes(9), ceiling=None, fullbright=False, model_class=None,
              light_offset=0, styles=(0, 255, 255, 255), texture_flags=0,
              scales=(1.0, 1.0), shifts=(0.0, 0.0), clip_height=0.0,
              step_x=None, step_height=16.0):
    write_bsp(path, lighting=lighting, indices=[224 if fullbright else 16] * 256,
              light_offset=light_offset, styles=styles)
    data = Path(path).read_bytes()
    lumps = [data[offset:offset + length] for offset, length in
             (struct.unpack_from('<ii', data, 4 + index * 8) for index in range(15))]
    lumps[1] = struct.pack('<4fi', 0, 0, 1, 0, 2) + struct.pack('<4fi', 0, 0, 1, 24 + clip_height, 2)
    vertices = [struct.unpack_from('<3f', lumps[3], offset) for offset in range(0, len(lumps[3]), 12)]
    lumps[3] = b''.join(struct.pack('<3f', point[1], point[2], point[0]) for point in vertices)
    lumps[6] = struct.pack('<8fii', scales[0], 0, 0, shifts[0], 0, -scales[1], 0, shifts[1], 0, texture_flags)
    lumps[9] = struct.pack('<i2h', 1, -1, -2)
    if ceiling is not None:
        lumps[1] += struct.pack('<4fi', 0, 0, 1, ceiling - 32, 2)
        lumps[9] = struct.pack('<i2h', 1, 1, -2) + struct.pack('<i2h', 2, -2, -1)
    elif step_x is not None:
        # Visible hull-0 step for x >= step_x, z < step_height, plus its Minkowski-expanded
        # hull-1 solid (x >= step_x - 16, z < step_height + 24).
        lumps[1] += (
            struct.pack('<4fi', 1, 0, 0, step_x, 0)
            + struct.pack('<4fi', 0, 0, 1, step_height, 2)
            + struct.pack('<4fi', 1, 0, 0, step_x - 16, 0)
            + struct.pack('<4fi', 0, 0, 1, step_height + 24, 2)
        )
        lumps[5] = (
            struct.pack('<i2h6h2H', 0, 1, -1, -32, -32, -32, 32, 32, 32, 0, 1)
            + struct.pack('<i2h6h2H', 2, 2, -2, -32, -32, -32, 32, 32, 32, 0, 0)
            + struct.pack('<i2h6h2H', 3, -2, -1, -32, -32, -32, 32, 32, 32, 0, 0)
        )
        lumps[9] = (
            struct.pack('<i2h', 1, 1, -2)
            + struct.pack('<i2h', 4, 2, -1)
            + struct.pack('<i2h', 5, -1, -2)
        )
    model = list(struct.unpack('<9f7i', lumps[14]))
    model[10] = 0
    lumps[14] = struct.pack('<9f7i', *model)
    if model_class:
        lumps[0] = (entity_block('worldspawn') + entity_block(model_class, extra_epairs='"model" "*1"\n')).encode() + b'\0'
        world = model.copy()
        world[10], world[15] = -1, 0
        lumps[14] = struct.pack('<9f7i', *world) + struct.pack('<9f7i', *model)
    offset, directory = 124, []
    for lump in lumps:
        directory.append(struct.pack('<ii', offset, len(lump)))
        offset += len(lump)
    Path(path).write_bytes(struct.pack('<i', 29) + b''.join(directory + lumps))


class TestAlignment(unittest.TestCase):
    def test_nonzero_anchors_modulo_actual_period_and_band_gap(self):
        lower = wall('lower', top=112)
        upper = wall('upper', bottom=128, top=256, shifts=(128, 160))
        self.assertEqual(texcheck.alignment_checks([lower, upper]), [])
        upper.shifts = np.array([0, 16])
        findings = texcheck.alignment_checks([lower, upper])
        self.assertEqual([finding['code'] for finding in findings], ['wall-course'])
        self.assertEqual(texcheck.alignment_checks([lower, upper], band_gap=8), [])
        lower.period = upper.period = (80, 80)
        upper.shifts = np.array([0, 112])
        self.assertEqual(texcheck.alignment_checks([lower, upper]), [])

    def test_corner_u_and_v_phases_and_unrelated_walls(self):
        first = wall('first')
        second = texcheck.Face('second', 'stone', np.array([[0., 64, 0], [64., 64, 0], [64., 64, 128], [0., 64, 128]]),
                               np.array([0., -1, 0]), np.array([[1., 0, 0], [0., 0, -1]]), np.array([64., 32]), (128, 128))
        self.assertEqual(texcheck.alignment_checks([first, second]), [])
        second.shifts = np.array([0., 16])
        self.assertEqual({finding['code'] for finding in texcheck.alignment_checks([first, second])},
                         {'wall-course'})
        self.assertEqual({finding['code'] for finding in texcheck.alignment_checks([first, second], corner_u=True)},
                         {'wall-course', 'corner-u-phase'})
        second.shifts[1] = 32
        self.assertEqual(texcheck.alignment_checks([first, second]), [])
        self.assertEqual(texcheck.alignment_checks([first, second], corner_u=True)[0]['code'], 'corner-u-phase')
        second.vertices[:, 0] += 256
        self.assertEqual(texcheck.alignment_checks([first, second]), [])

    def test_antiparallel_back_to_back_faces_are_not_compared_as_corners(self):
        # Back-to-back coplanar faces with opposite normals (buried solid-to-solid interface
        # in .map-only scans, e.g. gable_ceil end face pressed against adjacent wall brush)
        # cannot be co-visible and must not raise a false corner wall-course finding.
        front = wall('front', shifts=(0, 32))
        back = texcheck.Face('back', 'stone', front.vertices[::-1].copy(), -front.normal,
                             front.axes.copy(), np.array([0., 16.]), (128, 128))
        self.assertEqual(texcheck.alignment_checks([front, back]), [])
        self.assertEqual(texcheck.alignment_checks([front, back], corner_u=True), [])

    def test_coplanar_u_mismatches_remain_enabled_by_default(self):
        first = wall('first')
        second = wall('second', start=64, end=128, shifts=(8, 32))
        findings = texcheck.alignment_checks([first, second])
        self.assertEqual([finding['code'] for finding in findings], ['wall-u-phase'])

    def test_scale_mismatch_cannot_alias_at_periodic_seam_endpoints(self):
        first, second = wall('first'), wall('second', start=64, end=128)
        second.axes[1, 2] = -3
        second.shifts[1] -= 128
        findings = texcheck.alignment_checks([first, second])
        course = next(finding for finding in findings if finding['code'] == 'wall-course')
        self.assertEqual(course['phase_delta'], 0)
        self.assertEqual(course['phase_drift'], 256)
        self.assertIn('phase varies by 256px', course['message'])
        self.assertEqual(texcheck.alignment_checks([first, second], patterns=('other*',)), [])

    def test_phase_report_uses_signed_modular_offsets_without_drift(self):
        first = wall('first')
        second = wall('second', start=64, end=128, shifts=(0, 160 + 8))
        course = texcheck.alignment_checks([first, second])[0]
        self.assertEqual(course['phase_delta'], 8)
        self.assertEqual(course['phase_drift'], 0)
        second.shifts[1] = 160 - 8
        self.assertEqual(texcheck.alignment_checks([first, second])[0]['phase_delta'], -8)

    def test_portal_world_projection_ignores_shifts_and_merges_fragments(self):
        first = wall('portal', start=0, end=64)
        first.texture = '*tele'
        first.shifts = np.array([99., 0])
        self.assertEqual(texcheck.portal_checks([first]), [])
        first.vertices[:, 1] += 8
        first.shifts[0] = -8
        self.assertEqual(texcheck.portal_checks([first])[0]['code'], 'portal-alignment')
        second = wall('second', start=40, end=72)
        second.texture = '*tele'
        first.vertices[first.vertices[:, 1] == 72, 1] = 40
        self.assertEqual(len(texcheck.portal_checks([first, second])), 1)
        first.texture = second.texture = '*water'
        self.assertEqual(texcheck.portal_checks([first, second]), [])
        self.assertEqual(len(texcheck.portal_checks([first, second], patterns=('*water',))), 1)

    def test_sky_overlay_requires_positive_area_and_nearby_matching_plane(self):
        sky = horizontal('sky', 'SKY1', (0, 0, 128, 128), 256)
        decal = horizontal('decal', 'painting', (32, 32, 64, 64), 252)
        self.assertEqual(texcheck.sky_checks([sky, decal])[0]['code'], 'sky-overlap')
        decal.vertices[:, 0] += 96
        self.assertEqual(texcheck.sky_checks([sky, decal]), [])
        decal.vertices[:, 0] -= 96
        decal.vertices[:, 2] -= 32
        self.assertEqual(texcheck.sky_checks([sky, decal]), [])

    def test_sky_curtain_flags_hanging_vertical_sky_and_allows_parapet_skybox(self):
        # Vertical sky face at y=128 facing +y over z=416..480 (ctf_lantern_b1 shoulder -> Crown Ramp)
        vsky = texcheck.Face(
            'vsky', 'sky1',
            np.array([[0., 128., 416.], [128., 128., 416.], [128., 128., 480.], [0., 128., 480.]]),
            np.array([0., 1., 0.]), np.array([[1., 0., 0.], [0., 0., -1.]]), np.zeros(2), (256, 128),
        )
        indoor_ceil = horizontal('indoor', 'stone', (0, 128, 128, 256), 480, normal=-1)
        findings = texcheck.sky_checks([vsky, indoor_ceil])
        self.assertEqual([f['code'] for f in findings], ['sky-curtain'])
        self.assertFalse(findings[0]['adjacent_sky'])
        self.assertEqual(findings[0]['curtain_z'], [416.0, 480.0])

        # Adjacent taller outdoor sky ceiling: allowed when sitting on a solid parapet (no underside ceiling)
        tall_sky_ceil = horizontal('tall_sky', 'sky1', (0, 128, 128, 256), 480, normal=-1)
        self.assertEqual(texcheck.sky_checks([vsky, tall_sky_ceil]), [])

        # Same taller sky ceiling WITH a lower sky ceiling underside on -y -> hanging drop-curtain, flagged!
        low_sky_ceil = horizontal('low_sky', 'sky1', (0, 0, 128, 128), 416, normal=-1)
        findings_sky = texcheck.sky_checks([vsky, tall_sky_ceil, low_sky_ceil])
        self.assertEqual([f['code'] for f in findings_sky], ['sky-curtain'])
        self.assertTrue(findings_sky[0]['adjacent_sky'])

        # Same-height adjacent sky ceilings (z=416 next to z=416) -> no curtain
        same_sky = horizontal('same_sky', 'sky1', (0, 128, 128, 256), 416, normal=-1)
        self.assertEqual(texcheck.sky_checks([vsky, same_sky, low_sky_ceil]), [])

        # Sloped indoor ceiling rising away from y=128 starting at z=416 -> meets vsky at z=416 (no curtain)
        slope_away = texcheck.Face(
            'slope_away', 'stone',
            np.array([[0., 128., 416.], [128., 128., 416.], [128., 256., 480.], [0., 256., 480.]]),
            np.array([0., 0.4472136, -0.8944272]), np.array([[1., 0., 0.], [0., 1., 0.]]), np.zeros(2), (128, 128),
        )
        self.assertEqual(texcheck.sky_checks([vsky, slope_away]), [])

        # Sloped indoor gable perpendicular to y=128 reaching z=480 right at y=128 -> curtain flagged!
        gable_perp = texcheck.Face(
            'gable_perp', 'stone',
            np.array([[0., 128., 416.], [128., 128., 480.], [128., 256., 480.], [0., 256., 416.]]),
            np.array([0.4472136, 0., -0.8944272]), np.array([[1., 0., 0.], [0., 1., 0.]]), np.zeros(2), (128, 128),
        )
        self.assertEqual([f['code'] for f in texcheck.sky_checks([vsky, gable_perp])], ['sky-curtain'])


class TestSourceAndWad(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.path = self.directory / 'fixture.map'
        self.wad = self.directory / 'fixture.wad'
        write_wad(self.wad, {'stone': (128, 128), 'sky1': (256, 128), '*tele': (64, 64)})

    def write_map(self, body, extra=''):
        self.path.write_text(entity_block('worldspawn', body, extra_epairs='"wad" "fixture.wad"\n') + extra)

    def test_quaked_rotation_scale_and_valve_axes(self):
        axes, shifts = texcheck.texture_axes(np.array([1., 0, 0]), '8 -32 90 2 0.5')
        np.testing.assert_allclose(axes, [[0, 0, 0.5], [0, 2, 0]], atol=1e-9)
        np.testing.assert_array_equal(shifts, [8, -32])
        axes, shifts = texcheck.texture_axes(np.array([1., 0, 0]), '[ 0 1 0 -12 ] [ 0 0 -1 24 ] 0 -2 0.5')
        np.testing.assert_array_equal(axes, [[0, -0.5, 0], [0, 0, -2]])
        np.testing.assert_array_equal(shifts, [-12, 24])
        axes, _ = texcheck.texture_axes(np.array([0., 0, 1]), '0 0 0 0 0')
        np.testing.assert_array_equal(axes, [[1, 0, 0], [0, -1, 0]])

    def test_map_geometry_comments_quoted_metadata_and_valve_faces(self):
        body = brush_block(box_faces(0, 0, 0, 64, 64, 128, tex='stone', fmt='valve'))
        self.write_map(body, entity_block('light', extra_epairs='"message" "not } a brush // comment"\n'))
        text = self.path.read_text().replace('"classname" "worldspawn"', '"classname" "worldspawn" // ignored "wad" "wrong.wad"')
        self.path.write_text(text)
        faces, brushes, properties = texcheck.map_data(self.path)
        self.assertEqual(len(faces), 6)
        self.assertEqual(len(brushes), 1)
        self.assertEqual(properties[0]['wad'], 'fixture.wad')
        self.assertEqual(properties[1]['message'], 'not } a brush // comment')
        self.assertAlmostEqual(sum(texcheck.polygon_area(face.vertices) for face in faces), 40960, delta=2)
        report = texcheck.audit(self.path)
        self.assertNotIn('missing-texture', report['counts'])
        self.assertTrue(any('no companion BSP' in skipped for skipped in report['coverage']['skipped']))

    def test_missing_textures_and_detail_contents_with_portable_wad_fallback(self):
        self.write_map(brush_block(box_faces(0, 0, 0, 64, 64, 64, tex='absent')),
                       entity_block('FUNC_DETAIL_ILLUSIONARY', brush_block(box_faces(96, 0, 0, 160, 64, 64, tex='*tele'))))
        self.path.write_text(self.path.read_text().replace('fixture.wad', 'C:\\old\\fixture.wad'))
        report = texcheck.audit(self.path)
        self.assertEqual(report['counts']['missing-texture'], 1)
        self.assertEqual(report['counts']['illusionary-contents'], 1)
        self.assertNotIn('missing-wad', report['counts'])
        self.assertEqual(len(report['findings'][0]['faces']), 6)
        self.assertEqual(texcheck.wad_textures(self.wad)['stone'], (128, 128))

    def test_brush_spans_ignore_identical_quoted_text_and_empty_blocks(self):
        body = brush_block(box_faces(0, 0, 0, 64, 64, 128, tex='stone'))
        text = entity_block('worldspawn', '{ }', body,
                            extra_epairs=f'"wad" "fixture.wad"\n"message" "{body}"\n')
        self.path.write_text('// decoy { }\n' + text)
        faces, brushes, properties = texcheck.map_data(self.path)
        self.assertEqual(len(faces), 6)
        self.assertEqual(len(brushes), 1)
        self.assertEqual(properties[0]['message'], body)
        self.assertEqual(properties[0]['wad'], 'fixture.wad')

    def test_scientific_and_signed_brush_coordinates_match_decimal_geometry(self):
        body = brush_block(box_faces(-32, 0, 0, 64, 64, 128, tex='stone'))
        self.write_map(body)
        expected, _, _ = texcheck.map_data(self.path)
        body = texcheck.POINT.sub(lambda match: '( ' + ' '.join(
            f'{float(value):+.3e}' for value in match.groups()) + ' )', body)
        self.write_map(body.replace('+0.000e+00', '+.0'))
        faces, _, _ = texcheck.map_data(self.path)
        self.assertEqual(len(faces), 6)
        for actual, reference in zip(faces, expected):
            np.testing.assert_allclose(actual.vertices, reference.vertices)
            np.testing.assert_allclose(actual.axes, reference.axes)
        self.write_map(body.replace('+6.400e+01', '1e999'))
        with self.assertRaisesRegex(ValueError, 'coordinates must be finite'):
            texcheck.map_data(self.path)

    def test_hidden_internal_faces_are_not_alignment_candidates(self):
        first = brush_block(box_faces(0, 0, 0, 64, 64, 64, tex='stone'))
        second = brush_block(box_faces(64, 0, 0, 128, 64, 64, tex='stone'))
        self.write_map(first + '\n' + second)
        faces, brushes, _ = texcheck.map_data(self.path)
        self.assertEqual(len(texcheck.source_visibility(faces, brushes)), 10)

    def test_long_touching_sky_borders_do_not_gain_overlap_area(self):
        sky = brush_block(box_faces(0, 0, 0, 1536, 64, 16, tex='sky1'))
        ceiling = brush_block(box_faces(0, 64, 0, 1536, 128, 16, tex='stone'))
        self.write_map(sky + '\n' + ceiling)
        report = texcheck.audit(self.path)
        self.assertNotIn('sky-overlap', report['counts'])
        _, brushes, _ = texcheck.map_data(self.path)
        for brush in brushes:
            for face in brush['faces']:
                self.assertTrue(np.all(face.vertices.min(0) >= brush['lower'] - 1e-8))
                self.assertTrue(np.all(face.vertices.max(0) <= brush['upper'] + 1e-8))

    def test_sky_checks_exclude_trigger_brushes_but_keep_real_decals(self):
        sky = brush_block(box_faces(0, 0, 0, 128, 128, 16, tex='sky1'))
        overlay = brush_block(box_faces(32, 32, -4, 64, 64, 0, tex='stone'))
        self.write_map(sky, entity_block('trigger_teleport', overlay))
        self.assertNotIn('sky-overlap', texcheck.audit(self.path)['counts'])
        self.write_map(sky, entity_block('func_detail_illusionary', overlay))
        self.assertIn('sky-overlap', texcheck.audit(self.path)['counts'])

    def test_source_map_sky_curtain_respects_tall_top_lintel_and_solid_parapet(self):
        # 1. ctf_lantern_b1 repro in .map-only mode with tall TOP=1024:
        #    sky brush [416, 1024] over y=0..128 borders indoor room ceiling [480, 1024] over y=128..256.
        #    Even though 480..1024 is buried behind the indoor ceiling slab, the exposed 416..480 curtain is caught.
        sky_slab = brush_block(box_faces(0, 0, 416, 128, 128, 1024, tex='sky1'))
        indoor_ceil = brush_block(box_faces(0, 128, 480, 128, 256, 1024, tex='stone'))
        self.write_map(sky_slab + '\n' + indoor_ceil)
        rep = texcheck.audit(self.path)
        self.assertEqual(rep['counts'].get('sky-curtain'), 1, rep['findings'])
        curtain = next(f for f in rep['findings'] if f['code'] == 'sky-curtain')
        self.assertEqual(curtain['curtain_z'], [416.0, 480.0])
        self.assertFalse(curtain['adjacent_sky'])

        # 2. Adding a solid 16u lintel lip between them over z=416..480 hides the vertical sky face -> clean!
        lintel = brush_block(box_faces(0, 128, 416, 128, 144, 480, tex='stone'))
        indoor_ceil_shifted = brush_block(box_faces(0, 144, 480, 128, 256, 1024, tex='stone'))
        self.write_map(sky_slab + '\n' + lintel + '\n' + indoor_ceil_shifted)
        self.assertNotIn('sky-curtain', texcheck.audit(self.path)['counts'])

        # 3. Legitimate perimeter skybox wall sitting on top of a solid parapet [0, 416] bordering a
        #    sky courtyard [480, 1024] (even with a buried solid wall sitting atop the parapet) -> clean!
        parapet = brush_block(box_faces(0, 0, 0, 128, 128, 416, tex='stone'))
        tall_sky = brush_block(box_faces(0, 128, 480, 128, 256, 1024, tex='sky1'))
        buried_cap = brush_block(box_faces(0, 0, 1024, 128, 128, 1088, tex='stone'))
        self.write_map(parapet + '\n' + sky_slab + '\n' + tall_sky + '\n' + buried_cap)
        self.assertNotIn('sky-curtain', texcheck.audit(self.path)['counts'])

    def test_missing_explicit_input_and_corrupt_wad_are_errors(self):
        self.write_map(brush_block(box_faces(0, 0, 0, 64, 64, 64, tex='stone')))
        with self.assertRaisesRegex(ValueError, 'explicit input not found'):
            texcheck.audit(self.path, bsp_path=self.directory / 'missing.bsp')
        self.wad.write_bytes(b'WAD2' + struct.pack('<ii', 1, 999))
        with self.assertRaisesRegex(ValueError, 'invalid WAD directory'):
            texcheck.audit(self.path)

    def test_cli_advisory_strict_json_ignore_and_input_protection(self):
        self.write_map(brush_block(box_faces(0, 0, 0, 64, 64, 64, tex='absent')))
        output = self.directory / 'report.json'
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(texcheck.main([str(self.path), '--report', str(output), '--corner-u']), 0)
            self.assertEqual(texcheck.main([str(self.path), '--strict']), 1)
            self.assertEqual(texcheck.main([str(self.path), '--strict', '--ignore', 'missing-texture']), 0)
        self.assertIn('missing-texture', json.loads(output.read_text())['counts'])
        self.assertTrue(json.loads(output.read_text())['settings']['corner_u'])
        original = self.path.read_bytes()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
            texcheck.main([str(self.path), '--report', str(self.path)])
        self.assertEqual(caught.exception.code, 2)
        self.assertEqual(self.path.read_bytes(), original)


class TestDarkFloors(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / 'floor.bsp'

    def test_black_standable_cells_and_lit_control(self):
        floor_bsp(self.path)
        report = texcheck.audit(self.path)
        self.assertEqual(report['coverage']['standable_floor_cells'], 4)
        self.assertEqual(report['counts'], {'dark-floor': 1})
        self.assertEqual(len(report['findings'][0]['cells']), 4)
        floor_bsp(self.path, lighting=bytes([64] * 9))
        self.assertEqual(texcheck.audit(self.path)['counts'], {})

    def test_dark_floor_rounds_16u_lightmap_boundary_in_float32(self):
        # Floor x,y in [-16, 16] with float32 scale=1/3 and shift=32/3 on S:
        # At x=+16, float64 gives 16.000000476837158 (ceil(/16)=2 -> lw=3, 3x3=9 luxels),
        # while float32 (matching light and engines) rounds to 16.0 (ceil=1 -> lw=2, 2x3=6 luxels).
        scales, shifts = (1.0 / 3.0, 1.0), (32.0 / 3.0, 0.0)
        # 1. Exact 2x3 lighting lump must not over-read into ValueError.
        floor_bsp(self.path, lighting=bytes([64] * 6), scales=scales, shifts=shifts)
        report = texcheck.audit(self.path)
        self.assertEqual(report['coverage']['standable_floor_cells'], 4)
        self.assertEqual(report['counts'], {})

        # 2. With trailing lighting lump bytes (simulating subsequent faces), wrong 3x3 stride
        #    would shift row 2's lit luxels into row 1 and hide the dark y=+8 strip.
        padded_lighting = bytes([0, 0, 0, 0, 64, 64, 64, 64, 64])
        floor_bsp(self.path, lighting=padded_lighting, scales=scales, shifts=shifts)
        report = texcheck.audit(self.path)
        self.assertEqual(report['coverage']['standable_floor_cells'], 4)
        self.assertEqual(report['counts'], {'dark-floor': 1})
        dark_cells = sorted(report['findings'][0]['cells'])
        self.assertEqual(dark_cells, [[-8.0, 8.0, 0.0], [8.0, 8.0, 0.0]])

    def test_low_ceiling_fullbright_and_unlit_maps_do_not_report_dark_floor(self):
        floor_bsp(self.path, ceiling=40)
        self.assertEqual(texcheck.audit(self.path)['coverage']['standable_floor_cells'], 0)
        # Hull-1-only clip ramp (<= 20u above visible tread) stays covered; full-height clip barrier is skipped
        floor_bsp(self.path, clip_height=12.0)
        rep_ramp = texcheck.audit(self.path)
        self.assertEqual(rep_ramp['coverage']['standable_floor_cells'], 4)
        self.assertEqual(rep_ramp['counts'], {'dark-floor': 1})
        floor_bsp(self.path, clip_height=128.0)
        rep_wall = texcheck.audit(self.path)
        self.assertEqual(rep_wall['coverage']['standable_floor_cells'], 0)
        self.assertEqual(rep_wall['counts'], {})
        # A plain unclipped 16u visible step at x >= 16 must NOT activate the clip fallback for
        # the 2 cells at x=+8 (foot of the riser); only the 2 clear cells at x=-8 are standable,
        # both with and without a 12u clip ramp over the tread.
        floor_bsp(self.path, step_x=16.0, step_height=16.0, clip_height=0.0)
        rep_step = texcheck.audit(self.path)
        self.assertEqual(rep_step['coverage']['standable_floor_cells'], 2)
        self.assertEqual(sorted(rep_step['findings'][0]['cells']), [[-8.0, -8.0, 0.0], [-8.0, 8.0, 0.0]])
        floor_bsp(self.path, step_x=16.0, step_height=16.0, clip_height=12.0)
        rep_step_clip = texcheck.audit(self.path)
        self.assertEqual(rep_step_clip['coverage']['standable_floor_cells'], 2)
        self.assertEqual(sorted(rep_step_clip['findings'][0]['cells']), [[-8.0, -8.0, 0.0], [-8.0, 8.0, 0.0]])
        floor_bsp(self.path, fullbright=True)
        self.assertEqual(texcheck.audit(self.path)['counts'], {})
        floor_bsp(self.path, lighting=b'')
        report = texcheck.audit(self.path)
        self.assertEqual(report['counts'], {})
        self.assertTrue(any('fullbright map' in skipped for skipped in report['coverage']['skipped']))

    def test_omitted_lightmaps_are_black_except_special_or_fullbright_texels(self):
        for offset, styles in ((-1, (255, 255, 255, 255)), (-1, (0, 255, 255, 255)),
                               (0, (255, 255, 255, 255))):
            with self.subTest(offset=offset, styles=styles):
                floor_bsp(self.path, lighting=bytes([64] * 9), light_offset=offset, styles=styles)
                report = texcheck.audit(self.path)
                self.assertEqual(report['coverage']['standable_floor_cells'], 4)
                self.assertEqual(len(report['findings'][0]['cells']), 4)
                floor_bsp(self.path, light_offset=offset, styles=styles, fullbright=True)
                self.assertEqual(texcheck.audit(self.path)['counts'], {})
                floor_bsp(self.path, light_offset=offset, styles=styles, texture_flags=1)
                report = texcheck.audit(self.path)
                self.assertEqual(report['counts'], {})
                self.assertEqual(report['coverage']['standable_floor_cells'], 0)

    def test_floor_budget_and_invalid_settings_refuse_instead_of_claiming_clean(self):
        floor_bsp(self.path)
        with self.assertRaisesRegex(ValueError, 'sampling exceeds'):
            texcheck.audit(self.path, max_floor_cells=1)
        for options in ({'floor_step': 0}, {'dark_threshold': -1}, {'dark_threshold': 256}, {'band_gap': float('nan')}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                texcheck.audit(self.path, **options)

    def test_bsp_without_world_model_is_an_input_error(self):
        floor_bsp(self.path)
        data = bytearray(self.path.read_bytes())
        struct.pack_into('<i', data, 4 + 14 * 8 + 4, 0)
        self.path.write_bytes(data)
        with self.assertRaisesRegex(ValueError, 'missing BSP world model'):
            texcheck.audit(self.path)

    def test_illusionary_models_are_not_standable_but_static_walls_are(self):
        floor_bsp(self.path, model_class='func_illusionary')
        self.assertEqual(texcheck.audit(self.path)['coverage']['standable_floor_cells'], 0)
        floor_bsp(self.path, model_class='func_wall')
        self.assertEqual(texcheck.audit(self.path)['coverage']['standable_floor_cells'], 4)

    def test_json_report_cannot_overwrite_the_companion_lit(self):
        floor_bsp(self.path)
        companion = self.path.with_suffix('.lit')
        original = b'QLIT' + struct.pack('<i', 1) + bytes(27)
        companion.write_bytes(original)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
            texcheck.main([str(self.path), '--report', str(companion)])
        self.assertEqual(caught.exception.code, 2)
        self.assertEqual(companion.read_bytes(), original)


class TestTemplateAnchors(unittest.TestCase):
    def test_demo_strip_ramps_meet_the_room_strips(self):
        environment = {'__name__': 'template_test'}
        for name in ('_core.py', '_layout.py'):
            path = ROOT / 'template' / name
            exec(compile(path.read_text(), str(path), 'exec'), environment)
        column = (0 - environment['XMIN']) // environment['C']
        for height, position, room in ((-96, 688, 'low'), (0, 528, 'hall'), (0, 1024, 'hall')):
            with self.subTest(height=height, position=position):
                row = (position - environment['YMIN']) // environment['C']
                self.assertEqual(environment['strip_z']('low', height, column, row),
                                 environment['STRIPE_Z'][room])

    def test_default_and_custom_strip_use_one_wall_course_origin(self):
        environment = {'__name__': 'template_test'}
        for name in ('_core.py', '_out.py'):
            path = ROOT / 'template' / name
            exec(compile(path.read_text(), str(path), 'exec'), environment)
        environment['carve']((-64, -64, 64, 64), -64, 384, 'test', sym=False)
        self.assertEqual(environment['STRIPE_Z']['test'], 80)
        texture = environment['textures']('wall', 'test', 'wall')[2]
        for period, strip in ((128, 80), (128, 16), (80, 80)):
            with self.subTest(period=period, strip=strip):
                environment['WALL_PERIOD'][environment['zone']('test')] = period
                environment['STRIPE_Z']['test'] = strip
                info = dict(th='test', f=-64, c=384, sz=strip, nocap=False, foot=-32, tz=None)
                lower = environment['band_role'](info, -16)[1]
                upper = environment['band_role'](info, 256)[1]
                self.assertEqual(lower % period, upper % period)
                phases = {face[1] for piece in environment['detail_pieces']() for face in piece[7]
                          if face and face[0] == texture}
                self.assertEqual(phases, {-32 % period})

    def test_exposed_same_room_ramp_sides_share_the_wall_anchor(self):
        environment = {'__name__': 'template_test'}
        for name in ('_core.py', '_out.py'):
            path = ROOT / 'template' / name
            exec(compile(path.read_text(), str(path), 'exec'), environment)
        environment['carve']((-128, -128, 128, 128), -96, 224, 'test', sym=False)
        environment['ramp']((-64, -64, 0, 64), 'y', -96, 0, sym=False)
        list(environment['detail_pieces']())
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'ramp.map'
            path.write_text(entity_block('worldspawn', *environment['EXTRA']['skin']))
            faces, _, _ = texcheck.map_data(path)
        texture = environment['textures']('ledge', 'test', None)[2]
        phases = {face.shifts[1] % 128 for face in faces if face.texture == texture}
        self.assertEqual(phases, {64})

    def test_prism_fallback_respects_the_configured_wall_period(self):
        environment = {'__name__': 'template_test'}
        for name in ('_core.py', '_out.py'):
            path = ROOT / 'template' / name
            exec(compile(path.read_text(), str(path), 'exec'), environment)
        environment['carve']((-128, -128, 128, 128), -64, 64, 'test', sym=False)
        environment['WALL_PERIOD'][environment['zone']('test')] = 80
        environment['prism']([(0, 0), (32, 0), (32, 32), (0, 32)], 96, 192, sym=False)
        list(environment['detail_pieces']())
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'prism.map'
            path.write_text(entity_block('worldspawn', *environment['EXTRA']['world']))
            faces, _, _ = texcheck.map_data(path)
        texture = environment['textures']('wall', 'test', 'wall')[2]
        phases = {face.shifts[1] for face in faces if face.texture == texture}
        self.assertEqual(phases, {48})

    def test_panel_tile_fraction_flags_sliced_func_plat_and_optin_inlays(self):
        # Reproduce tdm_canal_b2: 128x96 func_plat with 64x64 cw_lift (2.0 x 1.5 fractional tiling)
        # is flagged by default, clean once fitted (fit=True) or resized to 128x128, ignorable via
        # --ignore panel-tile-fraction, and plain stone floors are not flooded unless selected via
        # --panel-texture.
        with tempfile.TemporaryDirectory() as temporary:
            td = Path(temporary)
            wad = td / 'canal.wad'
            write_wad(wad, {
                'cw_lift': (64, 64),
                'cw_trim': (64, 64),
                'cw_floor': (64, 64),
                'cw_medallion': (128, 128),
            })
            # Map with 128x96 sliced lift, 128x128 integer lift, 160x128 plain stone floor,
            # and 128x96 bordered inlay medallion.
            bad_map = td / 'canal_bad.map'
            bad_map.write_text(
                entity_block(
                    'worldspawn',
                    brush_block(box_faces(0, 0, -16, 160, 128, 0, 'cw_floor')),
                    brush_block(box_faces(256, 0, -32, 384, 96, -16, 'cw_floor')),
                    brush_block(box_faces(256, 0, -16, 384, 96, 0, 'cw_medallion')),
                    extra_epairs=f'"wad" "{wad.name}"\n',
                )
                + entity_block('func_plat', brush_block(box_faces(0, 0, 16, 128, 96, 32, 'cw_lift')))
                + entity_block('func_plat', brush_block(box_faces(256, 128, 16, 384, 256, 32, 'cw_lift')))
            )
            rep = texcheck.audit(bad_map)
            frac = [f for f in rep['findings'] if f['code'] == 'panel-tile-fraction']
            self.assertEqual(len(frac), 1, frac)
            self.assertEqual(frac[0]['surface'], 'func_plat')
            self.assertEqual(frac[0]['u_tiles'], 2.0)
            self.assertEqual(frac[0]['v_tiles'], 1.5)
            # Plain cw_floor (2.5x2.0) and unselected cw_medallion are NOT flagged by default
            self.assertEqual(rep['counts'].get('panel-tile-fraction'), 1)

            # Opt-in --panel-texture '*medallion*' flags the sliced inlay without touching cw_floor
            rep_inlay = texcheck.audit(bad_map, panel_textures=('*medallion*',))
            frac2 = [f for f in rep_inlay['findings'] if f['code'] == 'panel-tile-fraction']
            self.assertEqual(len(frac2), 2, frac2)
            self.assertEqual({f['surface'] for f in frac2}, {'func_plat', 'inlay'})

            # CLI: --strict fails on sliced func_plat, --ignore panel-tile-fraction passes cleanly
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc_strict = texcheck.main([str(bad_map), '--strict'])
                rc_ignored = texcheck.main([str(bad_map), '--strict', '--ignore', 'panel-tile-fraction'])
            self.assertEqual(rc_strict, 1)
            self.assertEqual(rc_ignored, 0)

            # Template plat(..., side_tex='cw_trim', fit=True, tex_px=64) eliminates the finding
            environment = {'__name__': 'template_test'}
            for name in ('_core.py', '_out.py'):
                path = ROOT / 'template' / name
                exec(compile(path.read_text(), str(path), 'exec'), environment)
            environment['WAD'] = wad.name
            environment['carve']((-256, -256, 256, 256), -32, 320, 'room', sym=False)
            environment['plat']((-128, -96, 0, 0), 0, 192, tex='cw_lift', side_tex='cw_trim',
                                fit=True, tex_px=64, sym=False)
            environment['spawn'](-192, 0, 0, 0, 's1', sym=False)
            fit_map = td / 'canal_fit.map'
            environment['write_map'](str(fit_map))
            rep_fit = texcheck.audit(fit_map, wad_paths=[str(wad)])
            self.assertEqual([f for f in rep_fit['findings'] if f['code'] == 'panel-tile-fraction'], [])

            # Compiled BSP func_plat submodel (*1) with fractional tiling (32x32 face, 64x64 texture -> 0.5x0.5)
            bsp_path = td / 'plat.bsp'
            floor_bsp(bsp_path, model_class='func_plat')
            # floor_bsp uses a 16x16 texture over a 32x32 face (2.0x2.0 -> clean); verify clean first
            rep_bsp_ok = texcheck.audit(bsp_path)
            self.assertEqual([f for f in rep_bsp_ok['findings'] if f['code'] == 'panel-tile-fraction'], [])
            # Scale vertex coordinates to 24x16 (1.5 x 1.0 of 16x16 texture) and re-audit compiled BSP
            raw = bytearray(bsp_path.read_bytes())
            v_off, v_len = struct.unpack_from('<ii', raw, 4 + 3 * 8)
            verts = [struct.unpack_from('<3f', raw, v_off + o) for o in range(0, v_len, 12)]
            for idx, (vx, vy, vz) in enumerate(verts):
                struct.pack_into('<3f', raw, v_off + idx * 12, vx * 0.75, vy * 0.5, vz)
            bsp_bad = td / 'plat_bad.bsp'
            bsp_bad.write_bytes(bytes(raw))
            rep_bsp_bad = texcheck.audit(bsp_bad)
            frac_bsp = [f for f in rep_bsp_bad['findings'] if f['code'] == 'panel-tile-fraction']
            self.assertEqual(len(frac_bsp), 1, frac_bsp)
            self.assertEqual(frac_bsp[0]['surface'], 'func_plat')
            self.assertAlmostEqual(frac_bsp[0]['u_tiles'], 1.5, places=3)
            self.assertAlmostEqual(frac_bsp[0]['v_tiles'], 1.0, places=3)

    def test_leftover_blockout_textures_flagged_in_source_and_compiled_bsp(self):
        with tempfile.TemporaryDirectory() as temporary:
            td = Path(temporary)
            wad = td / 'vis.wad'
            write_wad(wad, {
                'md_wall': (128, 128), 'md_flr': (64, 64), 'md_door': (64, 128),
                'md_lift': (64, 64), 'md_trim': (16, 64), '*water_md': (64, 64),
                'bk_z0_wall': (128, 128), 'bk_z0_flr': (64, 64), 'bk_tread': (32, 32),
                'bk_trim': (16, 64), '*water_bk': (64, 64),
            })

            # 1. Pure blockout .map (with trigger/clip tools) -> zero leftover-blockout findings
            pure_bk = td / 'pure_bk.map'
            pure_bk.write_text(
                entity_block('worldspawn',
                             brush_block(box_faces(0, 0, -16, 256, 256, 0, 'bk_z0_flr')),
                             brush_block(box_faces(0, 0, 0, 16, 256, 128, 'bk_z0_wall')),
                             brush_block(box_faces(32, 32, 0, 64, 64, 32, 'clip')),
                             extra_epairs=f'"wad" "{wad.name}"\n')
                + entity_block('func_plat', brush_block(box_faces(128, 64, 112, 192, 128, 128, 'bk_tread')))
                + entity_block('trigger_once', brush_block(box_faces(64, 64, 0, 128, 128, 64, 'trigger'))),
                encoding='utf-8',
            )
            rep_bk = texcheck.audit(pure_bk)
            self.assertEqual([f for f in rep_bk['findings'] if f['code'] == 'leftover-blockout'], [])

            # 2. Clean visual-pass .map (even with bk_trim on invisible trigger_once) -> zero findings
            clean_vis = td / 'clean_vis.map'
            clean_vis.write_text(
                entity_block('worldspawn',
                             brush_block(box_faces(0, 0, -16, 256, 256, 0, 'md_flr')),
                             brush_block(box_faces(0, 0, 0, 16, 256, 128, 'md_wall')),
                             brush_block(box_faces(16, 16, -64, 80, 80, -16, '*water_md')),
                             extra_epairs=f'"wad" "{wad.name}"\n')
                + entity_block('func_plat', brush_block(box_faces(128, 64, 112, 192, 128, 128, 'md_lift')))
                + entity_block('trigger_once', brush_block(box_faces(64, 64, 0, 128, 128, 64, 'bk_trim'))),
                encoding='utf-8',
            )
            rep_clean = texcheck.audit(clean_vis)
            self.assertEqual([f for f in rep_clean['findings'] if f['code'] == 'leftover-blockout'], [])

            # 3. Mixed visual-pass .map: custom world + leftover bk_tread on func_plat,
            #    leftover *water_bk liquid, and recessed func_door rim with bk_trim buried against solid jamb
            mixed = td / 'mixed_vis.map'
            door_faces = box_faces(16, 64, 0, 32, 128, 128, 'md_door')
            # Replace the -X face (index 0, flush against the x=0..16 jamb) with leftover bk_trim
            door_faces[0] = door_faces[0].replace(' md_door ', ' bk_trim ')
            mixed.write_text(
                entity_block('worldspawn',
                             brush_block(box_faces(0, 0, -16, 256, 256, 0, 'md_flr')),
                             brush_block(box_faces(0, 0, 0, 16, 256, 128, 'md_wall')),
                             brush_block(box_faces(64, 16, -64, 128, 80, -16, '*water_bk')),
                             extra_epairs=f'"wad" "{wad.name}"\n')
                + entity_block('func_plat', brush_block(box_faces(128, 64, 112, 192, 128, 128, 'bk_tread')))
                + entity_block('func_door', brush_block(door_faces))
                + entity_block('trigger_once', brush_block(box_faces(192, 192, 0, 240, 240, 64, 'bk_trim'))),
                encoding='utf-8',
            )
            rep_mix = texcheck.audit(mixed)
            bk_findings = [f for f in rep_mix['findings'] if f['code'] == 'leftover-blockout']
            by_tex = {f['texture']: f for f in bk_findings}
            self.assertEqual(set(by_tex), {'*water_bk', 'bk_tread', 'bk_trim'}, bk_findings)
            self.assertEqual(by_tex['bk_tread']['entity_classes'], ['func_plat'])
            self.assertEqual(by_tex['bk_trim']['entity_classes'], ['func_door'])
            self.assertEqual(by_tex['*water_bk']['entity_classes'], ['worldspawn'])

            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc_strict = texcheck.main([str(mixed), '--strict'])
                rc_ignored = texcheck.main([str(mixed), '--strict', '--ignore', 'leftover-blockout'])
            self.assertEqual(rc_strict, 1)
            self.assertEqual(rc_ignored, 0)
            self.assertIn('leftover-blockout:', out.getvalue())

            # 4. Compiled BSP faces check (direct unit test of blockout_texture_checks on BSP faces)
            f_world = horizontal('model *0 face 0', 'md_flr', (0, 0, 128, 128), 0, normal=1)
            f_world.owner = 0
            f_plat = horizontal('model *1 face 1', 'bk_tread', (0, 0, 64, 64), 128, normal=1)
            f_plat.owner = 1
            f_missing = horizontal('model *0 face 2', 'missing_miptex_0', (0, 0, 64, 64), 0, normal=1)
            f_missing.owner = 0
            owner_fn = lambda f: {0: 'worldspawn', 1: 'func_plat'}.get(f.owner, '')
            bsp_res = texcheck.blockout_texture_checks([f_world, f_plat], owner_class=owner_fn)
            self.assertEqual(len(bsp_res), 1, bsp_res)
            self.assertEqual(bsp_res[0]['code'], 'leftover-blockout')
            self.assertEqual(bsp_res[0]['texture'], 'bk_tread')
            self.assertEqual(bsp_res[0]['entity_classes'], ['func_plat'])
            # Missing miptex placeholder alone does not trigger false positive on pure blockout BSP
            self.assertEqual(texcheck.blockout_texture_checks([f_plat, f_missing], owner_class=owner_fn), [])


class TestMakewad(unittest.TestCase):
    def test_to_indices_and_miptex_avoid_pillow_getdata_deprecation_warning(self):
        import warnings
        from PIL import Image
        import makewad

        with tempfile.TemporaryDirectory() as temporary:
            pal_path = Path(temporary) / 'pal.png'
            rgb_path = Path(temporary) / 'rgb.png'
            im_p = Image.new('P', (16, 16), 7)
            im_p.putpalette(makewad.PAL)
            im_p.save(pal_path)
            Image.new('RGB', (16, 16), tuple(makewad.PAL[:3])).save(rgb_path)

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                sz_p, idx_p = makewad.to_indices(str(pal_path), allow_fb=False)
                sz_rgb, idx_rgb = makewad.to_indices(str(rgb_path), allow_fb=False)
                blob = makewad.miptex('test_p', str(pal_path))

            dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
            self.assertEqual(dep, [], f'unexpected DeprecationWarning: {[str(w.message) for w in dep]}')
            self.assertEqual(sz_p, (16, 16))
            self.assertEqual(idx_p, [7] * 256)
            self.assertEqual(sz_rgb, (16, 16))
            self.assertEqual(idx_rgb, [0] * 256)
            self.assertGreater(len(blob), 40)

        # Fallback path when an image-like object lacks get_flattened_data()
        class _LegacyImage:
            def getdata(self):
                return [1, 2, 3]

        self.assertEqual(list(makewad._flattened_pixels(_LegacyImage())), [1, 2, 3])


if __name__ == '__main__':
    unittest.main()
