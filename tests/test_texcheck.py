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
import collide_cmp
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

    def test_low_16u_and_24u_rails_zero_texcheck_findings_across_floor_heights(self):
        """16u and 24u rails (wall-abutting, freestanding, mixed-height, atop bridges, and
        prism rails) must produce 0 texcheck.py findings at floor heights -32, 0 and 192."""
        wad_sizes = {
            'bk_z0_wall': (128, 128), 'bk_z1_wall': (128, 128), 'bk_z2_wall': (128, 128),
            'bk_z0_flr': (128, 128), 'bk_z1_flr': (128, 128), 'bk_z2_flr': (128, 128),
            'bk_z0_ceil': (128, 128), 'bk_z1_ceil': (128, 128), 'bk_z2_ceil': (128, 128),
            'bk_z0_strp': (16, 16), 'bk_z1_strp': (16, 16), 'bk_z2_strp': (16, 16),
            'bk_base': (64, 32), 'bk_trim': (64, 16), 'bk_tread': (32, 32),
            'bk_riser': (32, 16), 'bk_lampbox': (32, 16), 'bk_light': (32, 32), 'bk_wlamp': (32, 32),
        }
        core_src = (ROOT / 'template' / '_core.py').read_text()
        out_src = (ROOT / 'template' / '_out.py').read_text()
        with tempfile.TemporaryDirectory() as temporary:
            td = Path(temporary)
            wad = td / 'blockout.wad'
            write_wad(wad, wad_sizes)
            for flr in (-32, 0, 192):
                for rail_h in (16, 24, 32):
                    env = {'__name__': 'rail_test'}
                    exec(compile(core_src, '_core.py', 'exec'), env)
                    exec(compile(out_src, '_out.py', 'exec'), env)
                    env['SYM'] = 'none'
                    env['carve']((-256, -256, 256, 256), flr, flr + 256, 'hall', primary=True, sym=False)
                    # Wall-abutting rail + freestanding rail + prism rail
                    env['fill']((-256, -64, 0, -48), flr, flr + rail_h, 'rail', sym=False)
                    env['fill']((64, -64, 192, -48), flr, flr + rail_h, 'rail', sym=False)
                    env['prism']([(-256, 48), (-192, 48), (-192, 64), (-256, 64)],
                                 flr, flr + rail_h, 'rail', sym=False)
                    env['spawn'](-128, 128, flr, 0, 's1', sym=False)
                    env['spawn'](128, 128, flr, 180, 's2', sym=False)
                    mpath = td / f'rail_{flr}_{rail_h}.map'
                    jpath = td / f'rail_{flr}_{rail_h}.json'
                    env['write_map'](str(mpath))
                    env['dump'](str(jpath))
                    res = texcheck.audit(mpath, wad_paths=[wad], json_path=jpath)
                    self.assertEqual(
                        res['findings'], [],
                        f'floor={flr} rail_h={rail_h} unexpected findings: {res["findings"]}',
                    )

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
            # and 128x96 bordered inlay medallion (including 16u vertical slab sides).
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

    def test_uncontained_liquid_vertical_faces_q1_and_q2(self):
        class _FakeBsp:
            def __init__(self, is_q2, fn):
                self.is_q2 = is_q2
                self._fn = fn

            def contents_at(self, pt, model=0):
                return self._fn(pt, model)

        def _vface(ident, tex, x_plane=64.0, nx=1.0, owner=0, game='q1', flags=0):
            verts = np.array([
                [x_plane, -64.0, -64.0],
                [x_plane, 64.0, -64.0],
                [x_plane, 64.0, 0.0],
                [x_plane, -64.0, 0.0],
            ], dtype=float)
            return texcheck.Face(
                ident, tex, verts, np.array([nx, 0.0, 0.0]),
                np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]), np.zeros(2),
                period=(64, 64), owner=owner, flags=flags, game=game,
            )

        # Q1: water (-3) on x < 64 bordering empty air (-1) on x > 64 -> flagged.
        # Classic Q1 worldspawn *teleport / *portal brushes compile to water contents (-3) and must be skipped.
        q1_exposed = _FakeBsp(False, lambda pt, _m: -3 if pt[0] < 64.0 else -1)
        f_water = _vface('model *0 face 1', '*water_bk')
        f_curtain = _vface('model *1 face 2', '*bk_tele', owner=1)
        f_world_tele = _vface('model *0 face 3', '*teleport', owner=0)
        f_world_portal = _vface('model *0 face 4', '*portal01', owner=0)
        res_q1 = texcheck.uncontained_liquid_checks(
            q1_exposed, [f_water, f_curtain, f_world_tele, f_world_portal],
            owner_class=lambda f: 'worldspawn' if f.owner == 0 else 'func_illusionary',
        )
        self.assertEqual(len(res_q1), 1, res_q1)
        self.assertEqual(res_q1[0]['code'], 'uncontained-liquid')
        self.assertEqual(res_q1[0]['liquid_kind'], 'water')
        self.assertEqual(
            texcheck.uncontained_liquid_checks(
                q1_exposed, [f_world_tele, f_world_portal],
                owner_class=lambda _f: 'worldspawn',
            ),
            [],
        )

        # Q1: water bordering solid (-2) or same water (-3) -> clean.
        q1_sealed = _FakeBsp(False, lambda pt, _m: -3 if pt[0] < 64.0 else -2)
        self.assertEqual(texcheck.uncontained_liquid_checks(q1_sealed, [f_water]), [])
        q1_same = _FakeBsp(False, lambda pt, _m: -3)
        self.assertEqual(texcheck.uncontained_liquid_checks(q1_same, [f_water]), [])

        # Q2: CONTENTS_WATER inside, empty air (0) outside -> flagged; SOLID or MIST inside -> clean.
        q2_exposed = _FakeBsp(
            True,
            lambda pt, _m: collide_cmp.Q2_CONTENTS_WATER if pt[0] < 64.0 else 0,
        )
        f_q2 = _vface('model *0 face 3', 'bktex/water_bk', game='q2', flags=collide_cmp.Q2_SURF_WARP)
        res_q2 = texcheck.uncontained_liquid_checks(q2_exposed, [f_q2])
        self.assertEqual(len(res_q2), 1, res_q2)
        self.assertEqual(res_q2[0]['code'], 'uncontained-liquid')
        self.assertEqual(res_q2[0]['liquid_kind'], 'water')

        q2_sealed = _FakeBsp(
            True,
            lambda pt, _m: collide_cmp.Q2_CONTENTS_WATER if pt[0] < 64.0 else collide_cmp.Q2_CONTENTS_SOLID,
        )
        self.assertEqual(texcheck.uncontained_liquid_checks(q2_sealed, [f_q2]), [])
        q2_mist = _FakeBsp(
            True,
            lambda pt, _m: collide_cmp.Q2_CONTENTS_MIST if pt[0] < 64.0 else 0,
        )
        self.assertEqual(texcheck.uncontained_liquid_checks(q2_mist, [f_q2]), [])

        # Opt-out via liquid_meta open_sides / waterfall suppresses the finding.
        self.assertEqual(
            texcheck.uncontained_liquid_checks(
                q2_exposed, [f_q2],
                liquids=[((-64, -64, 64, 64), -64, 0, 'bktex/water_bk')],
                liquid_meta={'0': {'open_sides': ['+x']}},
            ),
            [],
        )

    def test_inlay_auto_discovery_from_companion_json_and_origin_alignment(self):
        with tempfile.TemporaryDirectory() as temporary:
            td = Path(temporary)
            wad = td / 'inlay.wad'
            write_wad(wad, {
                'bk_wall': (64, 64),
                'bk_flr': (64, 64),
                'bk_ceil': (64, 64),
                'bk_trim': (64, 64),
                'medallion_128': (128, 128),
                'ceil_rose_64': (64, 64),
            })

            def _build_inlay_map(stem, layout_extra):
                env = {'__name__': 'template_inlay_test'}
                for name in ('_core.py', '_out.py'):
                    p = ROOT / 'template' / name
                    exec(compile(p.read_text(encoding='utf-8'), str(p), 'exec'), env)
                env['NAME'] = stem
                env['WAD'] = wad.name
                env['carve']((-256, -256, 256, 256), 0, 256, 'room', sym=False)
                env['spawn'](-192, -192, 0, 0, 's1', sym=False)
                exec(compile(layout_extra, '<inlay_layout>', 'exec'), env)
                mp = td / f'{stem}.map'
                jp = td / f'{stem}.json'
                env['write_map'](str(mp))
                env['dump'](str(jp))
                return mp, jp, json.loads(jp.read_text(encoding='utf-8'))

            # 1. Exact 128x128 floor medallion + 64x64 ceiling rose -> 0 panel-tile-fraction findings.
            ok_map, ok_json, ok_data = _build_inlay_map(
                'inlay_ok',
                "inlay((-64, -64, 64, 64), 0, 'medallion_128', sym=False)\n"
                "inlay((-32, -32, 32, 32), 256, 'ceil_rose_64', ceiling=True, sym=False)\n",
            )
            self.assertEqual(len(ok_data['inlays']), 2, ok_data['inlays'])
            self.assertEqual(ok_data['inlays'][0], {'rect': [-64, -64, 64, 64], 'z': 0, 'tex': 'medallion_128', 'ceiling': False})
            self.assertEqual(ok_data['inlays'][1], {'rect': [-32, -32, 32, 32], 'z': 256, 'tex': 'ceil_rose_64', 'ceiling': True})
            rep_ok = texcheck.audit(ok_map, wad_paths=[str(wad)])
            self.assertEqual(rep_ok['json'], str(ok_json))
            self.assertEqual([f for f in rep_ok['findings'] if f['code'] == 'panel-tile-fraction'], [])

            # 2. Clipped 96x96 inlay with 128x128 medallion -> auto-discovered WITHOUT --panel-texture!
            bad_map, bad_json, _ = _build_inlay_map(
                'inlay_bad',
                "inlay((-48, -48, 48, 48), 0, 'medallion_128', sym=False)\n",
            )
            rep_bad = texcheck.audit(bad_map, wad_paths=[str(wad)])
            frac = [f for f in rep_bad['findings'] if f['code'] == 'panel-tile-fraction']
            self.assertEqual(len(frac), 1, frac)
            self.assertEqual(frac[0]['surface'], 'inlay')
            self.assertAlmostEqual(frac[0]['u_tiles'], 0.75, places=3)
            self.assertAlmostEqual(frac[0]['v_tiles'], 0.75, places=3)

            # 3. Off-origin UV anchor (128x128 span, but shifted by 32u in U) -> flagged via JSON inlay.
            shifted_map = td / 'inlay_shifted.map'
            shifted_json = td / 'inlay_shifted.json'
            shifted_brush = brush_block(box_faces(0, 0, -16, 128, 128, 0, 'medallion_128')).replace(
                'medallion_128 0 0 0 1 1', 'medallion_128 32 0 0 1 1'
            )
            shifted_map.write_text(
                entity_block(
                    'worldspawn',
                    shifted_brush,
                    # Unrelated floor outside the inlay rect sharing the same texture must NOT be flagged.
                    brush_block(box_faces(256, 0, -16, 352, 96, 0, 'medallion_128')),
                    extra_epairs=f'"wad" "{wad.name}"\n',
                ),
                encoding='utf-8',
            )
            shifted_json.write_text(json.dumps({
                'inlays': [{'rect': [0, 0, 128, 128], 'z': 0, 'tex': 'medallion_128', 'ceiling': False}],
            }), encoding='utf-8')
            rep_shift = texcheck.audit(shifted_map, wad_paths=[str(wad)])
            frac_s = [f for f in rep_shift['findings'] if f['code'] == 'panel-tile-fraction']
            self.assertEqual(len(frac_s), 1, frac_s)
            self.assertIn('UV origin', frac_s[0]['message'])
            self.assertAlmostEqual(frac_s[0]['u_origin_mod'], 32.0, places=3)

            # 4. CLI --json flag works, rejects missing explicit --json, and blocks overwriting --json via --report.
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc_bad = texcheck.main([str(bad_map), '--json', str(bad_json), '--wad', str(wad), '--strict'])
            self.assertEqual(rc_bad, 1)
            with self.assertRaises(SystemExit) as cm_miss:
                with contextlib.redirect_stderr(io.StringIO()):
                    texcheck.main([str(bad_map), '--json', str(td / 'missing.json')])
            self.assertEqual(cm_miss.exception.code, 2)
            with self.assertRaises(SystemExit) as cm_ov:
                with contextlib.redirect_stderr(io.StringIO()):
                    texcheck.main([str(bad_map), '--json', str(bad_json), '--wad', str(wad), '--report', str(bad_json)])
            self.assertEqual(cm_ov.exception.code, 2)

            # 5. Two adjacent phase-locked 64x64 inlays (like Q2 tele_recess threshold + recess mats)
            #    that qbsp splits at an off-grid plane (56u + 72u = 128u) must merge cleanly -> 0 findings.
            f_left = texcheck.Face(
                'model *0 face 1', 'bktex/bk_telemat',
                np.array([[960.0, 128.0, 0.0], [1016.0, 128.0, 0.0],
                          [1016.0, 192.0, 0.0], [960.0, 192.0, 0.0]]),
                np.array([0.0, 0.0, 1.0]),
                np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]),
                np.array([-960.0, 192.0]), period=(64, 64), game='q2',
            )
            f_right = texcheck.Face(
                'model *0 face 2', 'bktex/bk_telemat',
                np.array([[1016.0, 128.0, 0.0], [1088.0, 128.0, 0.0],
                          [1088.0, 192.0, 0.0], [1016.0, 192.0, 0.0]]),
                np.array([0.0, 0.0, 1.0]),
                np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]),
                np.array([-1024.0, 192.0]), period=(64, 64), game='q2',
            )
            adj_inlays = [
                {'rect': [960, 128, 1024, 192], 'z': 0, 'tex': 'bktex/bk_telemat', 'ceiling': False},
                {'rect': [1024, 128, 1088, 192], 'z': 0, 'tex': 'bktex/bk_telemat', 'ceiling': False},
            ]
            self.assertEqual(texcheck.panel_tile_checks([f_left, f_right], inlays=adj_inlays), [])

            # 6. A 128x128 inlay split into disconnected visible fragments by a 16u rail (or diagonal piece
            #    leaving a 6x9u corner sliver) joins by declared inlay and passes, while an inlay with one
            #    edge buried still fails.
            def _inlay_face(ident, verts, shift=(0.0, 128.0)):
                return texcheck.Face(
                    ident, 'medallion_128', np.array(verts, dtype=float),
                    np.array([0.0, 0.0, 1.0]),
                    np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]),
                    np.array(shift, dtype=float), period=(128, 128),
                )

            inlay_128 = [{'rect': [0, 0, 128, 128], 'z': 0, 'tex': 'medallion_128', 'ceiling': False}]
            rail_left = _inlay_face('f_rl', [[0, 0, 0], [48, 0, 0], [48, 128, 0], [0, 128, 0]])
            rail_right = _inlay_face('f_rr', [[64, 0, 0], [128, 0, 0], [128, 128, 0], [64, 128, 0]])
            self.assertEqual(texcheck.panel_tile_checks([rail_left, rail_right], inlays=inlay_128), [])

            diag_main = _inlay_face('f_dm', [[24, 0, 0], [128, 0, 0], [128, 128, 0], [0, 128, 0], [0, 32, 0]])
            diag_sliver = _inlay_face('f_ds', [[0, 0, 0], [6, 0, 0], [0, 9, 0]])
            self.assertEqual(texcheck.panel_tile_checks([diag_main, diag_sliver], inlays=inlay_128), [])

            buried_left = _inlay_face('f_bl', [[32, 0, 0], [48, 0, 0], [48, 128, 0], [32, 128, 0]])
            buried_res = texcheck.panel_tile_checks([buried_left, rail_right], inlays=inlay_128)
            self.assertEqual(len(buried_res), 1, buried_res)
            self.assertAlmostEqual(buried_res[0]['u_tiles'], 0.75, places=3)
            self.assertAlmostEqual(buried_res[0]['u_origin_mod'], 32.0, places=3)

            # 7. inlay(..., seamless=True) opts out repeating floor/ceiling patches (including off-grid rects)
            #    while keeping panel-tile-fraction active on other inlays in the same map.
            seam_map, _seam_json, seam_data = _build_inlay_map(
                'inlay_seamless',
                "inlay((-200, -192, 24, 192), 0, 'bk_flr', sym=False, seamless=True)\n"
                "inlay((64, -48, 160, 48), 0, 'medallion_128', sym=False)\n",
            )
            self.assertEqual(len(seam_data['inlays']), 2, seam_data['inlays'])
            self.assertEqual(
                seam_data['inlays'][0],
                {'rect': [-200, -192, 24, 192], 'z': 0, 'tex': 'bk_flr', 'ceiling': False, 'seamless': True},
            )
            self.assertNotIn('seamless', seam_data['inlays'][1])
            rep_seam = texcheck.audit(seam_map, wad_paths=[str(wad)])
            frac_seam = [f for f in rep_seam['findings'] if f['code'] == 'panel-tile-fraction']
            self.assertEqual(len(frac_seam), 1, frac_seam)
            self.assertEqual(frac_seam[0]['faces'][0]['texture'], 'medallion_128')

            with self.assertRaises(ValueError):
                _build_inlay_map('inlay_bad_flag', "inlay((-64, -64, 64, 64), 0, 'bk_flr', sym=False, seamless='yes')\n")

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


def _pack_bsp38_lumps(lumps, *, qbism=False):
    magic = b'QBSP' if qbism else b'IBSP'
    offset = 8 + 19 * 8
    header = bytearray(struct.pack('<4sI', magic, 38))
    body = bytearray()
    for chunk in lumps:
        header.extend(struct.pack('<II', offset, len(chunk)))
        body.extend(chunk)
        offset += len(chunk)
    return bytes(header + body)


def _write_q2_test_bsp(
    path,
    *,
    ceiling_z=128.0,
    lighting=None,
    floor_lightofs=0,
    floor_styles=(0, 255, 255, 255),
    floor_tex='custom/floor',
    floor_flags=0,
    floor_value=0,
    extra_faces=(),
    extra_brushes=(),
    sky='unit1_',
    qbism=False,
):
    """Build a valid synthetic Q2 BSP38 (`IBSP:38` or `QBSP:38`) with real collision brushes & RGB lightmap.

    Floor polygon covers x=0..32, y=0..32 at z=0 (4 standable 16u grid cells at (8,8),(8,24),(24,8),(24,24)).
    Floor brush is [-64,-64,-32]..[96,96,0] (SOLID); ceiling brush is [-64,-64,ceiling_z]..[96,96,ceiling_z+32] (SOLID).
    `extra_faces`: iterable of dicts with keys `verts`, `normal`, `u_axis`, `v_axis`, `u_shift`, `v_shift`,
    `texture`, `flags`, `value`.
    `extra_brushes`: iterable of `(lo, hi, contents)` AABBs placed in the single leaf.
    """
    lumps = [b''] * 19
    sky_prop = f' "sky" "{sky}"' if sky else ''
    lumps[0] = f'{{"classname" "worldspawn"{sky_prop}}}\0'.encode('latin1')

    planes = []

    def add_plane(nx, ny, nz, dist):
        idx = len(planes)
        ptype = 0 if abs(nx) == 1 else 1 if abs(ny) == 1 else 2 if abs(nz) == 1 else 3
        planes.append((float(nx), float(ny), float(nz), float(dist), ptype))
        return idx

    # Build brush list: floor brush, ceiling brush, plus any extra_brushes
    brushes_spec = [
        ((-64.0, -64.0, -32.0), (96.0, 96.0, 0.0), 1),  # SOLID floor
        ((-64.0, -64.0, float(ceiling_z)), (96.0, 96.0, float(ceiling_z) + 32.0), 1),  # SOLID ceiling
        *extra_brushes,
    ]
    brush_recs = []
    brushside_recs = []
    for (x0, y0, z0), (x1, y1, z1), contents in brushes_spec:
        first_side = len(brushside_recs)
        for nx, ny, nz, d in (
            (-1, 0, 0, -x0), (1, 0, 0, x1),
            (0, -1, 0, -y0), (0, 1, 0, y1),
            (0, 0, -1, -z0), (0, 0, 1, z1),
        ):
            pidx = add_plane(nx, ny, nz, d)
            brushside_recs.append((pidx, 0))
        brush_recs.append((first_side, 6, int(contents)))

    verts = []
    edges = []
    surfedges = []
    texinfos = []
    faces_recs = []

    def add_face(poly, normal, u_axis, v_axis, u_shift, v_shift, tex, flags, value, styles, lightofs):
        pidx = add_plane(normal[0], normal[1], normal[2], float(np.dot(normal, poly[0])))
        ti_idx = len(texinfos)
        texinfos.append((u_axis, float(u_shift), v_axis, float(v_shift), int(flags), int(value), tex))
        first_se = len(surfedges)
        base_v = len(verts)
        for pt in poly:
            verts.append(tuple(float(c) for c in pt))
        n = len(poly)
        for k in range(n):
            eidx = len(edges)
            edges.append((base_v + k, base_v + (k + 1) % n))
            surfedges.append(eidx)
        faces_recs.append((pidx, 0, first_se, n, ti_idx, styles, int(lightofs)))

    floor_poly = [(0.0, 0.0, 0.0), (32.0, 0.0, 0.0), (32.0, 32.0, 0.0), (0.0, 32.0, 0.0)]
    add_face(
        floor_poly, (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.0, 0.0,
        floor_tex, floor_flags, floor_value, floor_styles, floor_lightofs,
    )
    for ef in extra_faces:
        add_face(
            ef['verts'], ef['normal'], ef['u_axis'], ef['v_axis'],
            ef.get('u_shift', 0.0), ef.get('v_shift', 0.0),
            ef['texture'], ef.get('flags', 0), ef.get('value', 0),
            ef.get('styles', (255, 255, 255, 255)), ef.get('lightofs', -1),
        )

    lumps[1] = b''.join(struct.pack('<4fi', *p) for p in planes)
    lumps[2] = b''.join(struct.pack('<3f', *v) for v in verts)
    # Single leaf (leaf 0, headnode = -1) referencing all brushes
    lumps[4] = b''
    lumps[5] = b''.join(
        struct.pack('<8fii32si', *ua, us, *va, vs, fl, val, tx.encode('latin1')[:31].ljust(32, b'\0'), -1)
        for ua, us, va, vs, fl, val, tx in texinfos
    )
    if qbism:
        lumps[6] = b''.join(
            struct.pack('<Iiiii4Bi', p, s, fe, ne, ti, *st, lo)
            for p, s, fe, ne, ti, st, lo in faces_recs
        )
        lumps[8] = struct.pack('<iii6f4I', 0, 0, 0, -64.0, -64.0, -32.0, 96.0, 96.0, 256.0, 0, 0, 0, len(brush_recs))
        lumps[10] = b''.join(struct.pack('<I', i) for i in range(len(brush_recs)))
        lumps[11] = b''.join(struct.pack('<II', a, b) for a, b in edges)
        lumps[15] = b''.join(struct.pack('<Ii', p, t) for p, t in brushside_recs)
    else:
        lumps[6] = b''.join(
            struct.pack('<HhihH4Bi', p, s, fe, ne, ti, *st, lo)
            for p, s, fe, ne, ti, st, lo in faces_recs
        )
        lumps[8] = struct.pack('<ihh6h4H', 0, 0, 0, -64, -64, -32, 96, 96, 256, 0, 0, 0, len(brush_recs))
        lumps[10] = b''.join(struct.pack('<H', i) for i in range(len(brush_recs)))
        lumps[11] = b''.join(struct.pack('<HH', a, b) for a, b in edges)
        lumps[15] = b''.join(struct.pack('<Hh', p, t) for p, t in brushside_recs)
    # 3x3 RGB luxels for 0..32 x 0..32 floor (ms=0, mt=0, lw=3, lh=3 -> 27 bytes)
    lumps[7] = bytes([0, 0, 0] * 9) if lighting is None else bytes(lighting)
    lumps[12] = b''.join(struct.pack('<i', se) for se in surfedges)
    lumps[13] = struct.pack('<9f3i', -64.0, -64.0, -32.0, 96.0, 96.0, 256.0, 0.0, 0.0, 0.0, -1, 0, len(faces_recs))
    lumps[14] = b''.join(struct.pack('<3i', fs, ns, c) for fs, ns, c in brush_recs)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(_pack_bsp38_lumps(lumps, qbism=qbism))
    return p


class TestQuake2Texcheck(unittest.TestCase):
    def _write_png(self, path, w=64, h=64):
        from PIL import Image
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new('RGB', (w, h), (120, 120, 120)).save(p)
        return p

    def test_q2_face_texdef_and_source_map_courses_portals_sky_flag_and_illusionary(self):
        # 1. parse_face_texdef parses Valve 220 & QuakeEd + 3 trailing Q2 ints
        axes_v, shifts_v, ext_v = texcheck.parse_face_texdef(
            np.array([1.0, 0.0, 0.0]), '[ 0 1 0 -12 ] [ 0 0 -1 24 ] 0 1 1 64 4 300',
        )
        np.testing.assert_allclose(shifts_v, [-12, 24])
        self.assertEqual(ext_v, (64, 4, 300))
        axes_q, shifts_q, ext_q = texcheck.parse_face_texdef(
            np.array([1.0, 0.0, 0.0]), '8 -16 0 1 1 1 8 0',
        )
        np.testing.assert_allclose(shifts_q, [8, -16])
        self.assertEqual(ext_q, (1, 8, 0))

        # 2. Source Q2 .map with Valve 220 + 3 ints + .wal_json sidecars (no WAD!)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_png(root / 'textures' / 'custom' / 'stone.png', 128, 128)
            self._write_png(root / 'textures' / 'custom' / 'tele.png', 64, 64)
            (root / 'textures' / 'custom' / 'tele.wal_json').write_text(
                '{"contents": "MIST", "flags": ["WARP"], "value": 0, "width": 64, "height": 64}\n',
                encoding='utf-8',
            )
            (root / 'textures' / 'custom' / 'clouds.wal_json').write_text(
                '{"contents": "SOLID", "flags": ["SKY"], "value": 0, "width": 64, "height": 64}\n',
                encoding='utf-8',
            )
            self._write_png(root / 'textures' / 'custom' / 'sky_poster.png', 64, 64)

            def vface(p1, p2, p3, tex, uax, vax, ext=''):
                suf = f' {ext}' if ext else ''
                return (f'( {p1[0]} {p1[1]} {p1[2]} ) ( {p2[0]} {p2[1]} {p2[2]} ) ( {p3[0]} {p3[1]} {p3[2]} ) '
                        f'{tex} {uax} {vax} 0 1 1{suf}')

            def q2_box(x0, y0, z0, x1, y1, z1, tex, v_shift=0, u_shift=0, ext=''):
                return brush_block([
                    vface((x0, y0, z0), (x0, y1, z0), (x0, y0, z1), tex, f'[ 0 1 0 {u_shift} ]', f'[ 0 0 -1 {v_shift} ]', ext),
                    vface((x1, y0, z0), (x1, y0, z1), (x1, y1, z0), tex, f'[ 0 1 0 {u_shift} ]', f'[ 0 0 -1 {v_shift} ]', ext),
                    vface((x0, y0, z0), (x0, y0, z1), (x1, y0, z0), tex, f'[ 1 0 0 {u_shift} ]', f'[ 0 0 -1 {v_shift} ]', ext),
                    vface((x0, y1, z0), (x1, y1, z0), (x0, y1, z1), tex, f'[ 1 0 0 {u_shift} ]', f'[ 0 0 -1 {v_shift} ]', ext),
                    vface((x0, y0, z0), (x1, y0, z0), (x0, y1, z0), tex, '[ 1 0 0 0 ]', '[ 0 -1 0 0 ]', ext),
                    vface((x0, y0, z1), (x0, y1, z1), (x1, y0, z1), tex, '[ 1 0 0 0 ]', '[ 0 -1 0 0 ]', ext),
                ])

            # Wall A and Wall B meet at y=64 with a 16px V course mismatch;
            # Portal is 64u wide at y=8..72 (center 40 != 32 mod 64) with SURF_WARP from .wal_json;
            # Sky ceiling uses 'custom/clouds' (SURF_SKY flag, does NOT start with 'sky') overlapped by a decal;
            # func_detail_illusionary has WINDOW (should warn illusionary-contents) and SOLID (becomes MIST, clean).
            map_path = root / 'q2_src.map'
            map_path.write_text(
                '{\n"classname" "worldspawn"\n"sky" "unit1_"\n'
                + q2_box(-16, 0, 0, 0, 64, 128, 'custom/stone', v_shift=0, ext='1 0 0') + '\n'
                + q2_box(-16, 64, 0, 0, 128, 128, 'custom/stone', v_shift=16, ext='1 0 0') + '\n'
                + q2_box(64, 8, 0, 72, 72, 96, 'custom/tele') + '\n'
                + q2_box(0, 0, 128, 128, 128, 144, 'custom/clouds') + '\n'
                + q2_box(16, 16, 124, 64, 64, 128, 'custom/sky_poster', ext='1 0 0') + '\n'
                + '}\n'
                + entity_block('func_detail_illusionary', q2_box(160, 0, 0, 192, 32, 64, 'custom/stone', ext='2 0 0'))
                + entity_block('func_detail_illusionary', q2_box(224, 0, 0, 256, 32, 64, 'custom/stone', ext='1 0 0')),
                encoding='utf-8',
            )
            rep = texcheck.audit(map_path)
            self.assertEqual(rep['game'], 'q2')
            self.assertNotIn('missing-wad', rep['counts'])
            self.assertNotIn('missing-texture', rep['counts'])
            self.assertIn('wall-course', rep['counts'])
            self.assertIn('portal-alignment', rep['counts'])
            self.assertIn('sky-overlap', rep['counts'])
            self.assertEqual(rep['counts'].get('illusionary-contents'), 1)

            # A face named 'custom/sky_poster' WITHOUT SURF_SKY must NOT trigger sky-overlap
            sky_face_no_flag = texcheck.Face(
                'a', 'custom/sky_poster',
                np.array([[0., 0, 128], [64., 0, 128], [64., 64, 128], [0., 64, 128]]),
                np.array([0., 0, -1]), np.array([[1., 0, 0], [0., 1, 0]]), np.zeros(2),
                period=(64, 64), flags=0, game='q2',
            )
            decal_face = texcheck.Face(
                'b', 'custom/stone',
                np.array([[16., 16, 126], [48., 16, 126], [48., 48, 126], [16., 48, 126]]),
                np.array([0., 0, -1]), np.array([[1., 0, 0], [0., 1, 0]]), np.zeros(2),
                period=(64, 64), flags=0, game='q2',
            )
            self.assertEqual(texcheck.sky_checks([sky_face_no_flag, decal_face]), [])
            sky_face_with_flag = texcheck.Face(
                'a', 'custom/clouds',
                sky_face_no_flag.vertices, sky_face_no_flag.normal,
                sky_face_no_flag.axes, sky_face_no_flag.shifts,
                period=(64, 64), flags=collide_cmp.Q2_SURF_SKY, game='q2',
            )
            self.assertEqual([f['code'] for f in texcheck.sky_checks([sky_face_with_flag, decal_face])], ['sky-overlap'])

    def test_q2_bsp38_dark_floors_rgb_lightmap_texinfo_and_cli(self):
        for qbism in (False, True):
            with self.subTest(qbism=qbism), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self._write_png(root / 'textures' / 'custom' / 'floor.png', 64, 64)
                self._write_png(root / 'textures' / 'custom' / 'wall.png', 128, 128)
                self._write_png(root / 'textures' / 'custom' / 'tele.png', 64, 64)

                # 1. Pitch-black RGB lightmap in BSP38 (with a bogus bright .lit ignored in Q2!)
                bsp_dark = _write_q2_test_bsp(
                    root / 'dark.bsp',
                    lighting=bytes([0, 0, 0] * 9),
                    floor_flags=collide_cmp.Q2_SURF_LIGHT,
                    floor_value=150,
                    qbism=qbism,
                )
                # Write a bogus bright .lit next to dark.bsp to prove Q2 ignores .lit
                (root / 'dark.lit').write_bytes(b'QLIT' + struct.pack('<I', 1) + bytes([255] * 27))
                bsp_obj, _cn, compiled_faces = texcheck.bsp_data(bsp_dark)
                self.assertTrue(bsp_obj.is_q2)
                self.assertEqual(compiled_faces[0].flags, collide_cmp.Q2_SURF_LIGHT)
                self.assertEqual(compiled_faces[0].value, 150)

                rep_dark = texcheck.audit(bsp_dark)
                self.assertEqual(rep_dark['game'], 'q2')
                self.assertEqual(rep_dark['coverage']['standable_floor_cells'], 4)
                self.assertEqual(rep_dark['counts'].get('dark-floor'), 1)
                self.assertEqual(len(rep_dark['findings'][0]['cells']), 4)

                # 2. Lit RGB lightmap in BSP38 -> 0 dark cells at threshold 0, flagged at threshold 70
                bsp_lit = _write_q2_test_bsp(root / 'lit.bsp', lighting=bytes([80, 60, 40] * 9), qbism=qbism)
                rep_lit = texcheck.audit(bsp_lit)
                self.assertEqual(rep_lit['counts'], {})
                self.assertEqual(rep_lit['coverage']['standable_floor_cells'], 4)
                rep_dim = texcheck.audit(bsp_lit, dark_threshold=70)
                self.assertEqual(rep_dim['counts'].get('dark-floor'), 1)

                # 3. Low ceiling (56u) -> 0 standable cells, no dark-floor finding
                bsp_low = _write_q2_test_bsp(root / 'low.bsp', ceiling_z=56.0, lighting=bytes([0, 0, 0] * 9), qbism=qbism)
                rep_low = texcheck.audit(bsp_low)
                self.assertEqual(rep_low['coverage']['standable_floor_cells'], 0)
                self.assertEqual(rep_low['counts'], {})

                # 4. SURF_SKY / SURF_WARP floor excluded; unlit BSP skips dark floors cleanly
                bsp_sky_flr = _write_q2_test_bsp(
                    root / 'skyflr.bsp', floor_flags=collide_cmp.Q2_SURF_SKY,
                    lighting=bytes([0, 0, 0] * 9), qbism=qbism,
                )
                self.assertEqual(texcheck.audit(bsp_sky_flr)['counts'], {})
                bsp_unlit = _write_q2_test_bsp(root / 'unlit.bsp', lighting=b'', qbism=qbism)
                rep_unlit = texcheck.audit(bsp_unlit)
                self.assertEqual(rep_unlit['counts'], {})
                self.assertTrue(any('fullbright' in s for s in rep_unlit['coverage']['skipped']))

                # 5. Clipped-stair PLAYERCLIP brush <= 20u above dark floor stays standable
                bsp_clip = _write_q2_test_bsp(
                    root / 'clipstair.bsp',
                    lighting=bytes([0, 0, 0] * 9),
                    extra_brushes=[((-64.0, -64.0, 0.0), (96.0, 96.0, 8.0), collide_cmp.Q2_CONTENTS_PLAYERCLIP)],
                    qbism=qbism,
                )
                rep_clip = texcheck.audit(bsp_clip)
                self.assertEqual(rep_clip['coverage']['standable_floor_cells'], 4)
                self.assertEqual(rep_clip['counts'].get('dark-floor'), 1)

                # 6. Compiled BSP38 wall-course, SURF_WARP portal, and SURF_SKY overlap + CLI --report
                bsp_multi = _write_q2_test_bsp(
                    root / 'multi.bsp',
                    lighting=bytes([120, 120, 120] * 9),
                    extra_faces=(
                        {
                            'verts': [(0.0, 0.0, 0.0), (0.0, 64.0, 0.0), (0.0, 64.0, 128.0), (0.0, 0.0, 128.0)],
                            'normal': (1.0, 0.0, 0.0), 'u_axis': (0.0, 1.0, 0.0), 'v_axis': (0.0, 0.0, -1.0),
                            'u_shift': 0.0, 'v_shift': 0.0, 'texture': 'custom/wall',
                        },
                        {
                            'verts': [(0.0, 64.0, 0.0), (0.0, 128.0, 0.0), (0.0, 128.0, 128.0), (0.0, 64.0, 128.0)],
                            'normal': (1.0, 0.0, 0.0), 'u_axis': (0.0, 1.0, 0.0), 'v_axis': (0.0, 0.0, -1.0),
                            'u_shift': 0.0, 'v_shift': 20.0, 'texture': 'custom/wall',
                        },
                        {
                            'verts': [(64.0, 8.0, 0.0), (64.0, 72.0, 0.0), (64.0, 72.0, 96.0), (64.0, 8.0, 96.0)],
                            'normal': (-1.0, 0.0, 0.0), 'u_axis': (0.0, 1.0, 0.0), 'v_axis': (0.0, 0.0, -1.0),
                            'texture': 'custom/tele', 'flags': collide_cmp.Q2_SURF_WARP,
                        },
                        {
                            'verts': [(0.0, 0.0, 128.0), (64.0, 0.0, 128.0), (64.0, 64.0, 128.0), (0.0, 64.0, 128.0)],
                            'normal': (0.0, 0.0, -1.0), 'u_axis': (1.0, 0.0, 0.0), 'v_axis': (0.0, 1.0, 0.0),
                            'texture': 'custom/clouds', 'flags': collide_cmp.Q2_SURF_SKY,
                        },
                        {
                            'verts': [(16.0, 16.0, 126.0), (48.0, 16.0, 126.0), (48.0, 48.0, 126.0), (16.0, 48.0, 126.0)],
                            'normal': (0.0, 0.0, -1.0), 'u_axis': (1.0, 0.0, 0.0), 'v_axis': (0.0, 1.0, 0.0),
                            'texture': 'custom/wall', 'flags': 0,
                        },
                    ),
                    qbism=qbism,
                )
                rep_json = root / 'out.json'
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc_strict = texcheck.main([str(bsp_multi), '--path', str(root), '--strict', '--report', str(rep_json)])
                    rc_ignored = texcheck.main([
                        str(bsp_multi), '--path', str(root), '--strict',
                        '--ignore', 'wall-course', '--ignore', 'portal-alignment', '--ignore', 'sky-overlap',
                    ])
                self.assertEqual(rc_strict, 1, buf.getvalue())
                self.assertEqual(rc_ignored, 0, buf.getvalue())
                written = json.loads(rep_json.read_text(encoding='utf-8'))
                self.assertEqual(written['game'], 'q2')
                self.assertEqual(set(written['counts']), {'wall-course', 'portal-alignment', 'sky-overlap'})

    def test_q1_ctf_map_without_bsp_stays_q1(self):
        """Q1 CTF .map with info_player_team1/2 and worldspawn wad must not auto-detect as Q2."""
        def q1_box(x0, y0, z0, x1, y1, z1, tex, v_shift=0):
            def vface(p0, p1, p2, u, v):
                return f'( {p0[0]} {p0[1]} {p0[2]} ) ( {p1[0]} {p1[1]} {p1[2]} ) ( {p2[0]} {p2[1]} {p2[2]} ) {tex} {u} {v} 0 1 1'
            return brush_block([
                vface((x0, y0, z0), (x0, y1, z0), (x0, y0, z1), '[ 0 1 0 0 ]', f'[ 0 0 -1 {v_shift} ]'),
                vface((x1, y0, z0), (x1, y0, z1), (x1, y1, z0), '[ 0 1 0 0 ]', f'[ 0 0 -1 {v_shift} ]'),
                vface((x0, y0, z0), (x0, y0, z1), (x1, y0, z0), '[ 1 0 0 0 ]', f'[ 0 0 -1 {v_shift} ]'),
                vface((x0, y1, z0), (x1, y1, z0), (x0, y1, z1), '[ 1 0 0 0 ]', f'[ 0 0 -1 {v_shift} ]'),
                vface((x0, y0, z0), (x1, y0, z0), (x0, y1, z0), '[ 1 0 0 0 ]', '[ 0 -1 0 0 ]'),
                vface((x0, y0, z1), (x0, y1, z1), (x1, y0, z1), '[ 1 0 0 0 ]', '[ 0 -1 0 0 ]'),
            ])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            write_wad(root / 'ctf.wad', {'stone': (64, 64)})
            map_path = root / 'ctf_test.map'
            map_path.write_text(
                entity_block(
                    'worldspawn',
                    q1_box(-16, 0, 0, 0, 64, 128, 'stone', v_shift=0),
                    q1_box(-16, 64, 0, 0, 128, 128, 'stone', v_shift=16),
                    extra_epairs='"wad" "ctf.wad"\n',
                )
                + '{\n"classname" "info_player_team1"\n"origin" "64 32 24"\n}\n'
                + '{\n"classname" "info_player_team2"\n"origin" "64 96 24"\n}\n',
                encoding='utf-8',
            )
            rep = texcheck.audit(map_path)
            self.assertEqual(rep['game'], 'q1')
            self.assertIn('wall-course', rep['counts'])
            self.assertFalse(any('Q2 textures/' in s for s in rep['coverage']['skipped']))

    def test_q2_skybox_cube_edge_seam_checks(self):
        from PIL import Image
        import q2tex

        def sample_sky(dx, dy, dz):
            r = 127.5 + 85.0 * dx + 25.0 * dy * dz + 15.0 * dz
            g = 127.5 + 85.0 * dy + 25.0 * dz * dx - 15.0 * dx
            b = 127.5 + 85.0 * dz + 25.0 * dx * dy + 15.0 * dy
            return np.stack([r, g, b], axis=-1)

        def write_q2_map(path, sky_value):
            def vface(p1, p2, p3, tex, uax, vax):
                return (f'( {p1[0]} {p1[1]} {p1[2]} ) ( {p2[0]} {p2[1]} {p2[2]} ) ( {p3[0]} {p3[1]} {p3[2]} ) '
                        f'{tex} {uax} {vax} 0 1 1 1 0 0')
            box = brush_block([
                vface((0, 0, 0), (0, 64, 0), (0, 0, 64), 'custom/wall', '[ 0 1 0 0 ]', '[ 0 0 -1 0 ]'),
                vface((64, 0, 0), (64, 0, 64), (64, 64, 0), 'custom/wall', '[ 0 1 0 0 ]', '[ 0 0 -1 0 ]'),
                vface((0, 0, 0), (0, 0, 64), (64, 0, 0), 'custom/wall', '[ 1 0 0 0 ]', '[ 0 0 -1 0 ]'),
                vface((0, 64, 0), (64, 64, 0), (0, 64, 64), 'custom/wall', '[ 1 0 0 0 ]', '[ 0 0 -1 0 ]'),
                vface((0, 0, 0), (64, 0, 0), (0, 64, 0), 'custom/wall', '[ 1 0 0 0 ]', '[ 0 -1 0 0 ]'),
                vface((0, 0, 64), (0, 64, 64), (64, 0, 64), 'custom/wall', '[ 1 0 0 0 ]', '[ 0 -1 0 0 ]'),
            ])
            sky_line = f'"sky" "{sky_value}"\n' if sky_value else ''
            Path(path).write_text(f'{{\n"classname" "worldspawn"\n{sky_line}{box}\n}}\n', encoding='utf-8')

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_png(root / 'textures' / 'custom' / 'wall.png', 64, 64)
            env_dir = root / 'env'

            # 1. Stock skybox absent locally -> quiet no-op (0 findings, 0 edges checked)
            map_stock = root / 'stock.map'
            write_q2_map(map_stock, 'unit1_')
            rep_stock = texcheck.audit(map_stock, search_paths=[root])
            self.assertEqual(rep_stock['counts'], {})
            self.assertEqual(rep_stock['coverage']['skybox_edges'], 0)

            # 2. Seamless local custom TGA skybox -> 0 findings, all 12 edges verified
            q2tex.save_q2_skybox(env_dir, 'good_', sample_sky, size=32)
            map_good = root / 'good.map'
            write_q2_map(map_good, 'good_')
            rep_good = texcheck.audit(map_good, search_paths=[root])
            self.assertEqual(rep_good['counts'], {})
            self.assertEqual(rep_good['coverage']['skybox_edges'], 12)
            self.assertEqual(rep_good['settings']['skybox_tolerance'], 8.0)

            # 3. Seamless PNG and PCX skyboxes also pass cleanly at default tolerance
            q2tex.save_q2_skybox(env_dir, 'goodpng_', sample_sky, size=32, fmt='png')
            map_png = root / 'goodpng.map'
            write_q2_map(map_png, 'goodpng_')
            rep_png = texcheck.audit(map_png, search_paths=[root])
            self.assertEqual(rep_png['counts'], {})
            self.assertEqual(rep_png['coverage']['skybox_edges'], 12)

            # PCX skybox using uniform/gradual palette (PIL saves P-mode PCX cleanly)
            for face in q2tex.Q2_SKY_FACES:
                src = Image.open(env_dir / f'good_{face}.tga')
                src.quantize(colors=256).save(env_dir / f'goodpcx_{face}.pcx', format='PCX')
            map_pcx = root / 'goodpcx.map'
            write_q2_map(map_pcx, 'goodpcx_')
            rep_pcx = texcheck.audit(map_pcx, search_paths=[root])
            self.assertEqual(rep_pcx['counts'], {})
            self.assertEqual(rep_pcx['coverage']['skybox_edges'], 12)

            # 3b. Detailed/starry sky with isolated mismatched bright pixels along an edge (high max, low mean) passes
            q2tex.save_q2_skybox(env_dir, 'starry_', sample_sky, size=64)
            rt_star_path = env_dir / 'starry_rt.tga'
            rt_star = np.asarray(Image.open(rt_star_path)).copy()
            # Two bright mismatched star pixels on rt's top border (max diff > 100, mean diff < 8)
            rt_star[0, 10] = [255, 255, 255]
            rt_star[0, 42] = [0, 0, 0]
            Image.fromarray(rt_star, 'RGB').save(rt_star_path, format='TGA')
            findings_star_default, checked_star = texcheck.skybox_seam_checks('starry_', [root])
            self.assertEqual(checked_star, 12)
            self.assertEqual(findings_star_default, [])
            findings_star_zero, _ = texcheck.skybox_seam_checks('starry_', [root], tolerance=0.0)
            self.assertEqual([f['edge'] for f in findings_star_zero], ['rt-up'])
            self.assertGreater(findings_star_zero[0]['max_diff'], 100.0)
            self.assertLess(findings_star_zero[0]['mean_diff'], 8.0)

            # 4. Compiled BSP38-only audit (no .map) reads worldspawn "sky" from BSP entities
            bsp_good = _write_q2_test_bsp(
                root / 'bsp_good.bsp',
                sky='good_',
                lighting=bytes([120, 120, 120] * 9),
            )
            self._write_png(root / 'textures' / 'custom' / 'floor.png', 64, 64)
            rep_bsp = texcheck.audit(bsp_good, search_paths=[root])
            self.assertEqual(rep_bsp['counts'], {})
            self.assertEqual(rep_bsp['coverage']['skybox_edges'], 12)

            # 5. Misoriented `up` face (classic up=(-v,-u,+1) vertical flip) flags all 4 top edges
            q2tex.save_q2_skybox(env_dir, 'badup_', sample_sky, size=32)
            up_path = env_dir / 'badup_up.tga'
            up_arr = np.asarray(Image.open(up_path))
            Image.fromarray(up_arr[::-1, :], 'RGB').save(up_path, format='TGA')
            map_badup = root / 'badup.map'
            write_q2_map(map_badup, 'badup_')
            rep_badup = texcheck.audit(map_badup, search_paths=[root])
            self.assertEqual(rep_badup['coverage']['skybox_edges'], 12)
            self.assertEqual(rep_badup['counts'].get('skybox-seam'), 4)
            bad_edges = {f['edge'] for f in rep_badup['findings'] if f['code'] == 'skybox-seam'}
            self.assertEqual(bad_edges, {'rt-up', 'lf-up', 'bk-up', 'ft-up'})
            for item in rep_badup['findings']:
                self.assertEqual(item['sky'], 'badup_')
                self.assertGreater(item['max_diff'], 50.0)
                self.assertGreater(item['mean_diff'], 10.0)

            # 6. Misoriented `dn` face flags all 4 bottom edges
            q2tex.save_q2_skybox(env_dir, 'baddn_', sample_sky, size=32)
            dn_path = env_dir / 'baddn_dn.tga'
            dn_arr = np.asarray(Image.open(dn_path))
            Image.fromarray(dn_arr[::-1, :], 'RGB').save(dn_path, format='TGA')
            findings_dn, checked_dn = texcheck.skybox_seam_checks('baddn_', [root])
            self.assertEqual(checked_dn, 12)
            self.assertEqual({f['edge'] for f in findings_dn}, {'rt-dn', 'lf-dn', 'bk-dn', 'ft-dn'})

            # 7. Swapped side faces (`rt` <-> `lf`) flags all 8 edges touching `rt` or `lf`
            q2tex.save_q2_skybox(env_dir, 'swap_', sample_sky, size=32)
            rt_bytes = (env_dir / 'swap_rt.tga').read_bytes()
            lf_bytes = (env_dir / 'swap_lf.tga').read_bytes()
            (env_dir / 'swap_rt.tga').write_bytes(lf_bytes)
            (env_dir / 'swap_lf.tga').write_bytes(rt_bytes)
            findings_swap, checked_swap = texcheck.skybox_seam_checks('swap_', [root])
            self.assertEqual(checked_swap, 12)
            self.assertEqual(
                {f['edge'] for f in findings_swap},
                {'rt-bk', 'rt-ft', 'lf-bk', 'lf-ft', 'rt-up', 'lf-up', 'rt-dn', 'lf-dn'},
            )

            # 8. Incomplete local skybox (missing `up`) reports missing-texture & checks remaining 8 edges
            q2tex.save_q2_skybox(env_dir, 'partial_', sample_sky, size=32)
            (env_dir / 'partial_up.tga').unlink()
            findings_partial, checked_partial = texcheck.skybox_seam_checks('partial_', [root])
            self.assertEqual(checked_partial, 8)
            self.assertEqual([f['code'] for f in findings_partial], ['missing-texture'])
            self.assertEqual(findings_partial[0]['missing_faces'], ['up'])

            # 9. Mismatched face resolution (64x64 `up` vs 32x32 sides) resamples cleanly
            q2tex.save_q2_skybox(env_dir, 'mixed_', sample_sky, size=32)
            dx, dy, dz = q2tex.skybox_face_dirs('up', 64, normalize=True)
            up64 = np.clip(np.rint(sample_sky(dx, dy, dz)), 0, 255).astype(np.uint8)
            Image.fromarray(up64, 'RGB').save(env_dir / 'mixed_up.tga', format='TGA')
            findings_mixed, checked_mixed = texcheck.skybox_seam_checks('mixed_', [root])
            self.assertEqual(checked_mixed, 12)
            self.assertEqual(findings_mixed, [])

            # 10. Extension precedence: .tga takes priority over .png when both exist
            q2tex.save_q2_skybox(env_dir, 'prio_', sample_sky, size=16)
            Image.new('RGB', (16, 16), (0, 0, 0)).save(env_dir / 'prio_up.png', format='PNG')
            findings_prio, checked_prio = texcheck.skybox_seam_checks('prio_', [root])
            self.assertEqual(checked_prio, 12)
            self.assertEqual(findings_prio, [])

            # 11. CLI --strict, --ignore skybox-seam, --skybox-tolerance, and invalid tolerance exit 2
            rep_json = root / 'sky_report.json'
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_strict = texcheck.main([str(map_badup), '--path', str(root), '--strict', '--report', str(rep_json)])
                rc_ignored = texcheck.main([str(map_badup), '--path', str(root), '--strict', '--ignore', 'skybox-seam'])
                rc_loose = texcheck.main([str(map_badup), '--path', str(root), '--strict', '--skybox-tolerance', '255'])
            self.assertEqual(rc_strict, 1, buf.getvalue())
            self.assertEqual(rc_ignored, 0, buf.getvalue())
            self.assertEqual(rc_loose, 0, buf.getvalue())
            self.assertIn('12 skybox edges', buf.getvalue())
            written = json.loads(rep_json.read_text(encoding='utf-8'))
            self.assertEqual(written['coverage']['skybox_edges'], 12)
            self.assertEqual(written['counts']['skybox-seam'], 4)
            with self.assertRaises(SystemExit) as cm, contextlib.redirect_stderr(io.StringIO()):
                texcheck.main([str(map_good), '--path', str(root), '--skybox-tolerance', '-1'])
            self.assertEqual(cm.exception.code, 2)

            # 12. Case-insensitive filenames & unreadable skybox face handled cleanly without crashing
            q2tex.save_q2_skybox(env_dir, 'CaseSky_', sample_sky, size=16)
            for face in q2tex.Q2_SKY_FACES:
                src_p = env_dir / f'CaseSky_{face}.tga'
                src_p.rename(env_dir / f'CaseSky_{face.upper()}.TGA')
            findings_ci, checked_ci = texcheck.skybox_seam_checks('casesky_', [root])
            self.assertEqual(checked_ci, 12)
            self.assertEqual(findings_ci, [])

            (env_dir / 'CaseSky_DN.TGA').write_bytes(b'not-a-valid-tga')
            findings_corrupt, checked_corrupt = texcheck.skybox_seam_checks('casesky_', [root])
            self.assertEqual(checked_corrupt, 8)
            self.assertEqual([f['code'] for f in findings_corrupt], ['missing-texture'])
            self.assertEqual(findings_corrupt[0]['face'], 'dn')

            # 13. Q1 mode ignores worldspawn "sky" / env/ cleanly
            q1_dir = root / 'q1_sky'
            q1_dir.mkdir()
            write_wad(q1_dir / 'q1.wad', {'stone': (64, 64)})
            q2tex.save_q2_skybox(q1_dir / 'env', 'badup_', sample_sky, size=16)
            bad_up_q1 = q1_dir / 'env' / 'badup_up.tga'
            Image.fromarray(np.asarray(Image.open(bad_up_q1))[::-1, :], 'RGB').save(bad_up_q1, format='TGA')
            q1_map = q1_dir / 'q1.map'
            q1_map.write_text(
                entity_block('worldspawn', brush_block(box_faces(0, 0, 0, 64, 64, 64, 'stone')), extra_epairs='"wad" "q1.wad"\n"sky" "badup_"\n'),
                encoding='utf-8',
            )
            rep_q1 = texcheck.audit(q1_map)
            self.assertEqual(rep_q1['game'], 'q1')
            self.assertEqual(rep_q1['coverage']['skybox_edges'], 0)
            self.assertNotIn('skybox-seam', rep_q1['counts'])

    def test_q2_damaged_png_value_and_syntax_errors(self):
        import q2tex
        import zlib
        from unittest import mock

        def _png_chunk(tag, body):
            return struct.pack('>I4s', len(body), tag) + body + struct.pack('>I', zlib.crc32(tag + body) & 0xffffffff)

        ihdr = _png_chunk(b'IHDR', struct.pack('>IIBBBBB', 2, 2, 8, 2, 0, 0, 0))
        huge_ihdr = _png_chunk(b'IHDR', struct.pack('>IIBBBBB', 20000, 20000, 8, 2, 0, 0, 0))
        z_pixels = zlib.compress(b'\x00' + b'\x80\x80\x80' * 2 + b'\x00' + b'\x80\x80\x80' * 2)
        damaged_pngs = {
            'value_error': b'\x89PNG\r\n\x1a\n' + ihdr + _png_chunk(b'pHYs', b'\x00\x00'),
            'syntax_error': (
                b'\x89PNG\r\n\x1a\n' + ihdr + _png_chunk(b'IDAT', z_pixels[:4])
                + struct.pack('>I4s', 1, b'\x01\x02\x03\x04') + b'\x00' * 5
            ),
            'index_error': (
                b'\x89PNG\r\n\x1a\n' + ihdr + _png_chunk(b'IDAT', z_pixels)
                + _png_chunk(b'iCCP', b'') + _png_chunk(b'IEND', b'')
            ),
            'decompression_bomb': b'\x89PNG\r\n\x1a\n' + huge_ihdr + _png_chunk(b'IEND', b''),
        }

        def sample_sky(dx, dy, dz):
            return np.full(dx.shape + (3,), (120.0, 140.0, 180.0), dtype=np.float64)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_dir = root / 'env'
            tex_dir = root / 'textures' / 'custom'
            tex_dir.mkdir(parents=True)

            # 1. skybox_seam_checks(): damaged PNG skybox faces (ValueError, SyntaxError,
            #    IndexError from post-IDAT empty iCCP, DecompressionBombError from huge IHDR)
            #    emit missing-texture unreadable-face finding and still check remaining 8 edges
            for label, payload in damaged_pngs.items():
                with self.subTest(skybox=label):
                    sky = f'dmg_{label}_'
                    q2tex.save_q2_skybox(env_dir, sky, sample_sky, size=16, fmt='png')
                    (env_dir / f'{sky}up.png').write_bytes(payload)
                    findings, checked = texcheck.skybox_seam_checks(sky, [root])
                    self.assertEqual(checked, 8)
                    self.assertEqual([f['code'] for f in findings], ['missing-texture'])
                    self.assertEqual(findings[0]['face'], 'up')
                    self.assertIn('unreadable face up', findings[0]['message'])

            # 2. _q2_texture_period(): damaged PNG triggering Pillow ValueError or
            #    DecompressionBombError falls back to .wal_json when present and returns None
            #    when absent
            for label in ('value_error', 'decompression_bomb'):
                with self.subTest(period=label):
                    stem = f'damaged_{label}'
                    (tex_dir / f'{stem}.png').write_bytes(damaged_pngs[label])
                    self.assertIsNone(texcheck._q2_texture_period(f'custom/{stem}', [root]))
                    (tex_dir / f'{stem}.wal_json').write_text(
                        json.dumps({'width': 128, 'height': 64}), encoding='utf-8',
                    )
                    self.assertEqual(texcheck._q2_texture_period(f'custom/{stem}', [root]), (128, 64))

            # 3. _q2_texture_period(): SyntaxError from Pillow also falls back cleanly to .wal_json / None
            (tex_dir / 'damaged_syn.png').write_bytes(damaged_pngs['syntax_error'])
            with mock.patch.object(texcheck.Image, 'open', side_effect=SyntaxError('broken PNG file')):
                self.assertIsNone(texcheck._q2_texture_period('custom/damaged_syn', [root]))
                (tex_dir / 'damaged_syn.wal_json').write_text(
                    json.dumps({'width': 64, 'height': 64}), encoding='utf-8',
                )
                self.assertEqual(texcheck._q2_texture_period('custom/damaged_syn', [root]), (64, 64))


    def test_seamless_texture_skips_wall_alignment_on_patternless_textures(self):
        metal_a = wall('metal_a', start=0, end=64, shifts=(0, 0), period=(64, 64))
        metal_a.texture = 'hs_metal'
        metal_b = wall('metal_b', start=64, end=128, shifts=(16, 24), period=(64, 64))
        metal_b.texture = 'hs_metal'
        stone_a = wall('stone_a', start=0, end=64, shifts=(0, 32), period=(128, 128))
        stone_b = wall('stone_b', start=64, end=128, shifts=(0, 48), period=(128, 128))

        # Without --seamless-texture, both hs_metal and stone report alignment findings
        all_findings = texcheck.alignment_checks([metal_a, metal_b, stone_a, stone_b])
        self.assertEqual({f['faces'][0]['texture'] for f in all_findings}, {'hs_metal', 'stone'})

        # With seamless_patterns, hs_metal is skipped while real stone seam stays flagged
        filtered = texcheck.alignment_checks([metal_a, metal_b, stone_a, stone_b], seamless_patterns=('*metal*',))
        self.assertEqual(len(filtered), 1, filtered)
        self.assertEqual(filtered[0]['code'], 'wall-course')
        self.assertEqual(filtered[0]['faces'][0]['texture'], 'stone')

        # Q2 leaf-name glob matches <texset>/<name> when pattern has no '/'
        metal_a.texture = 'hypo/hs_metal'
        metal_b.texture = 'hypo/hs_metal'
        filtered_q2 = texcheck.alignment_checks([metal_a, metal_b, stone_a, stone_b], seamless_patterns=('hs_metal',))
        self.assertEqual(len(filtered_q2), 1, filtered_q2)
        self.assertEqual(filtered_q2[0]['faces'][0]['texture'], 'stone')
        # Path-qualified glob only matches matching prefix
        unmatched_q2 = texcheck.alignment_checks([metal_a, metal_b], seamless_patterns=('other/hs_metal',))
        self.assertEqual(len(unmatched_q2), 2)

        # CLI --seamless-texture (repeatable) passes --strict and records settings
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wad = root / 'seam.wad'
            write_wad(wad, {'hs_metal': (64, 64), 'hs_trim': (64, 64)})
            b1 = brush_block(box_faces(-16, 0, 0, 0, 64, 128, 'hs_metal'))
            b2 = brush_block(box_faces(-16, 64, 0, 0, 128, 128, 'hs_metal')).replace(
                'hs_metal 0 0 0 1 1', 'hs_metal 12 20 0 1 1'
            )
            mp = root / 'seam.map'
            mp.write_text(entity_block('worldspawn', b1, b2, extra_epairs=f'"wad" "{wad.name}"\n'), encoding='utf-8')
            rep_path = root / 'rep.json'
            with contextlib.redirect_stdout(io.StringIO()):
                rc_fail = texcheck.main([str(mp), '--strict'])
                rc_pass = texcheck.main([
                    str(mp), '--strict',
                    '--seamless-texture', '*metal*', '--seamless-texture', 'hs_trim',
                    '--report', str(rep_path),
                ])
            self.assertEqual(rc_fail, 1)
            self.assertEqual(rc_pass, 0)
            rep = json.loads(rep_path.read_text(encoding='utf-8'))
            self.assertEqual(rep['settings']['seamless_textures'], ['*metal*', 'hs_trim'])
            self.assertEqual(rep['counts'], {})

    def test_vertical_panel_decals_from_json_and_panel_texture_glob(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wad = root / 'decals.wad'
            write_wad(wad, {
                'bk_z0_wall': (128, 128), 'bk_z0_flr': (64, 64), 'bk_z0_ceil': (64, 64),
                'bk_z0_strp': (64, 16), 'bk_base': (64, 32), 'bk_trim': (64, 16),
                'fl_rel_sluice': (128, 128), 'fl_banner': (128, 256),
            })

            def _build_panel_map(stem, panel_line):
                env = {'__name__': 'template_panel_test'}
                for name in ('_core.py', '_out.py'):
                    p = ROOT / 'template' / name
                    exec(compile(p.read_text(encoding='utf-8'), str(p), 'exec'), env)
                env['NAME'] = stem
                env['WAD'] = wad.name
                env['SYM'] = 'none'
                env['carve']((-256, -256, 256, 256), 0, 256, 'room', sym=False)
                env['spawn'](-192, -192, 0, 0, 's1', sym=False)
                exec(compile(panel_line, '<panel_layout>', 'exec'), env)
                mp = root / f'{stem}.map'
                jp = root / f'{stem}.json'
                env['write_map'](str(mp))
                env['dump'](str(jp))
                return mp, jp

            # 1. tdm_flume_b2 repro: 96x96 panel() with tex_px=96 on 128x128 plaque crops 32px -> flagged!
            bad_mp, bad_jp = _build_panel_map(
                'plaque_bad',
                "panel((-256, -48, -252, 48), 64, 160, 'fl_rel_sluice', tex_px=96, sym=False)\n",
            )
            rep_bad = texcheck.audit(bad_mp, wad_paths=[str(wad)])
            frac = [f for f in rep_bad['findings'] if f['code'] == 'panel-tile-fraction']
            self.assertEqual(len(frac), 1, frac)
            self.assertEqual(frac[0]['surface'], 'panel')
            self.assertAlmostEqual(frac[0]['u_tiles'], 0.75, places=3)
            self.assertAlmostEqual(frac[0]['v_tiles'], 0.75, places=3)
            self.assertEqual(frac[0]['tex_px'], 96.0)
            self.assertIn('tex_px=96 != texture width 128px', frac[0]['message'])

            # 2. Fixed tex_px=128 -> 0 findings!
            ok_mp, _ = _build_panel_map(
                'plaque_ok',
                "panel((-256, -48, -252, 48), 64, 160, 'fl_rel_sluice', tex_px=128, sym=False)\n"
                "panel((252, -32, 256, 32), 64, 192, 'fl_banner', tex_px=128, sym=False)\n",
            )
            rep_ok = texcheck.audit(ok_mp, wad_paths=[str(wad)])
            self.assertEqual([f for f in rep_ok['findings'] if f['code'] == 'panel-tile-fraction'], [])

            # 3. Default tex_px=256 left on a 128x128 plaque (2.0x2.0 tiles) -> flagged via tex_px width mismatch!
            dbl_mp, _ = _build_panel_map(
                'plaque_256',
                "panel((-256, -48, -252, 48), 64, 160, 'fl_rel_sluice', tex_px=256, sym=False)\n",
            )
            rep_dbl = texcheck.audit(dbl_mp, wad_paths=[str(wad)])
            frac_dbl = [f for f in rep_dbl['findings'] if f['code'] == 'panel-tile-fraction']
            self.assertEqual(len(frac_dbl), 1, frac_dbl)
            self.assertAlmostEqual(frac_dbl[0]['u_tiles'], 2.0, places=3)
            self.assertIn('tex_px=256 does not match 128x128px texture width 128px', frac_dbl[0]['message'])

            # 4. Wrong panel aspect ratio (96x64 on 128x128 with tex_px=128 -> 1.0x0.67) -> flagged!
            crop_mp, _ = _build_panel_map(
                'plaque_crop',
                "panel((-256, -48, -252, 48), 64, 128, 'fl_rel_sluice', tex_px=128, sym=False)\n",
            )
            rep_crop = texcheck.audit(crop_mp, wad_paths=[str(wad)])
            frac_crop = [f for f in rep_crop['findings'] if f['code'] == 'panel-tile-fraction']
            self.assertEqual(len(frac_crop), 1, frac_crop)
            self.assertAlmostEqual(frac_crop[0]['u_tiles'], 1.0, places=3)
            self.assertAlmostEqual(frac_crop[0]['v_tiles'], 2.0 / 3.0, places=2)

            # 5. Without companion JSON, vertical --panel-texture GLOB still flags cropped plaque!
            bad_jp.unlink()
            rep_no_json = texcheck.audit(bad_mp, wad_paths=[str(wad)])
            self.assertEqual([f for f in rep_no_json['findings'] if f['code'] == 'panel-tile-fraction'], [])
            rep_glob = texcheck.audit(bad_mp, wad_paths=[str(wad)], panel_textures=('fl_rel_*',))
            frac_glob = [f for f in rep_glob['findings'] if f['code'] == 'panel-tile-fraction']
            self.assertEqual(len(frac_glob), 1, frac_glob)
            self.assertEqual(frac_glob[0]['surface'], 'panel')
            self.assertAlmostEqual(frac_glob[0]['u_tiles'], 0.75, places=3)

            # 6. BSP-split vertical decal fragments merge cleanly & Q2 leaf-name decal matching works
            frag_a = texcheck.Face(
                'model *0 face 10', 'q2_set/st_plq_lock',
                np.array([[0.0, 0.0, 64.0], [0.0, 48.0, 64.0], [0.0, 48.0, 160.0], [0.0, 0.0, 160.0]]),
                np.array([1.0, 0.0, 0.0]),
                np.array([[0.0, 128.0 / 96.0, 0.0], [0.0, 0.0, -128.0 / 96.0]]),
                np.array([0.0, 160.0 * 128.0 / 96.0]), period=(128, 128), game='q2',
            )
            frag_b = texcheck.Face(
                'model *0 face 11', 'q2_set/st_plq_lock',
                np.array([[0.0, 48.0, 64.0], [0.0, 96.0, 64.0], [0.0, 96.0, 160.0], [0.0, 48.0, 160.0]]),
                np.array([1.0, 0.0, 0.0]),
                np.array([[0.0, 128.0 / 96.0, 0.0], [0.0, 0.0, -128.0 / 96.0]]),
                np.array([0.0, 160.0 * 128.0 / 96.0]), period=(128, 128), game='q2',
            )
            # Thin 4u edge rim sharing same texture must NOT match broad-face decal check
            thin_rim = texcheck.Face(
                'model *0 face 12', 'q2_set/st_plq_lock',
                np.array([[-4.0, 0.0, 64.0], [0.0, 0.0, 64.0], [0.0, 0.0, 160.0], [-4.0, 0.0, 160.0]]),
                np.array([0.0, -1.0, 0.0]),
                np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]),
                np.array([0.0, 160.0]), period=(128, 128), game='q2',
            )
            q2_decals = [[-4, 0, 64, 0, 96, 160, 'st_plq_lock', 128]]
            self.assertEqual(texcheck.panel_tile_checks([frag_a, frag_b, thin_rim], decals=q2_decals), [])
            # Bad tex_px=96 on same Q2 decal flags the merged broad face, not thin_rim
            bad_decals = [[-4, 0, 64, 0, 96, 160, 'st_plq_lock', 96]]
            res_q2_bad = texcheck.panel_tile_checks([frag_a, frag_b, thin_rim], decals=bad_decals)
            self.assertEqual(len(res_q2_bad), 1, res_q2_bad)
            self.assertEqual(len(res_q2_bad[0]['faces']), 2)

            # 7. --panel-texture skips <= 16u non-horizontal slab/lift edges, keeps > 16u split
            #    vertical panels intact, and never skips narrow JSON-declared decals.
            slab_rim = texcheck.Face(
                'model *0 face 20', 'cw_lift',
                np.array([[0.0, 0.0, 0.0], [128.0, 0.0, 0.0], [128.0, 0.0, 16.0], [0.0, 0.0, 16.0]]),
                np.array([0.0, -1.0, 0.0]),
                np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]),
                np.array([0.0, 0.0]), period=(64, 64),
            )
            self.assertEqual(texcheck.panel_tile_checks([slab_rim], patterns=('cw_lift',)), [])
            # A 96x96 cropped vertical panel split by qbsp into a 16u strip + 80u strip must merge
            # before the 16u short-side check so it is still audited via --panel-texture.
            split_16 = texcheck.Face(
                'model *0 face 21', 'fl_rel_sluice',
                np.array([[0.0, 0.0, 64.0], [0.0, 16.0, 64.0], [0.0, 16.0, 160.0], [0.0, 0.0, 160.0]]),
                np.array([1.0, 0.0, 0.0]),
                np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]),
                np.array([0.0, 160.0]), period=(128, 128),
            )
            split_80 = texcheck.Face(
                'model *0 face 22', 'fl_rel_sluice',
                np.array([[0.0, 16.0, 64.0], [0.0, 96.0, 64.0], [0.0, 96.0, 160.0], [0.0, 16.0, 160.0]]),
                np.array([1.0, 0.0, 0.0]),
                np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]),
                np.array([0.0, 160.0]), period=(128, 128),
            )
            res_split = texcheck.panel_tile_checks([split_16, split_80], patterns=('fl_rel_*',))
            self.assertEqual(len(res_split), 1, res_split)
            self.assertAlmostEqual(res_split[0]['u_tiles'], 0.75, places=3)
            # A narrow 16x64 JSON-declared decal is still audited at any size.
            narrow_decal_face = texcheck.Face(
                'model *0 face 23', 'fl_banner',
                np.array([[0.0, 0.0, 64.0], [0.0, 16.0, 64.0], [0.0, 16.0, 128.0], [0.0, 0.0, 128.0]]),
                np.array([1.0, 0.0, 0.0]),
                np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]),
                np.array([0.0, 128.0]), period=(64, 64),
            )
            res_narrow_json = texcheck.panel_tile_checks(
                [narrow_decal_face], decals=[[-4, 0, 64, 0, 16, 128, 'fl_banner', 64]],
            )
            self.assertEqual(len(res_narrow_json), 1, res_narrow_json)

    def test_blockout_stand_and_pad_are_64x64_and_pass_strict_inlay_audit(self):
        import subprocess
        from PIL import Image

        texgen = ROOT / 'template' / 'texgen_blockout.py'
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Q1 blockout mode emits 64x64 bk_stand and bk_pad
            subprocess.run([sys.executable, str(texgen), 'bktex'], cwd=root, check=True, capture_output=True)
            for tex_name in ('bk_stand', 'bk_pad', 'bk_telemat'):
                with Image.open(root / 'bktex' / f'{tex_name}.png') as im:
                    self.assertEqual(im.size, (64, 64), tex_name)

            # 2. Q2 blockout mode also emits 64x64 bk_stand and bk_pad (PNG + .wal_json)
            q2_out = root / 'textures' / 'bktex'
            subprocess.run(
                [sys.executable, str(texgen), str(q2_out), '--game', 'q2'],
                cwd=root, check=True, capture_output=True,
            )
            for tex_name in ('bk_stand', 'bk_pad', 'bk_telemat'):
                with Image.open(q2_out / f'{tex_name}.png') as im:
                    self.assertEqual(im.size, (64, 64), f'q2 {tex_name}')
                meta = json.loads((q2_out / f'{tex_name}.wal_json').read_text(encoding='utf-8'))
                self.assertEqual((meta['width'], meta['height']), (64, 64), f'q2 meta {tex_name}')

            # 3. Standard 64x64u and 128x128u inlays using generated bk_stand / bk_pad pass texcheck --strict
            wad_sizes = {}
            for line in (root / 'wad_args.txt').read_text(encoding='utf-8').splitlines():
                tname, rel_png = line.split('=', 1)
                with Image.open(root / rel_png) as im:
                    wad_sizes[tname] = im.size
            wad = root / 'bk.wad'
            write_wad(wad, wad_sizes)
            env = {'__name__': 'template_stand_test'}
            for name in ('_core.py', '_out.py'):
                p = ROOT / 'template' / name
                exec(compile(p.read_text(encoding='utf-8'), str(p), 'exec'), env)
            env['WAD'] = wad.name
            env['SYM'] = 'none'
            env['carve']((-256, -256, 256, 256), 0, 256, 'room', sym=False)
            env['inlay']((-64, -64, 0, 0), 0, 'bk_stand', sym=False)
            env['inlay']((64, -64, 128, 0), 0, 'bk_pad', sym=False)
            env['inlay']((-64, 64, 64, 192), 0, 'bk_stand', sym=False)
            env['spawn'](-192, -192, 0, 0, 's1', sym=False)
            mp = root / 'stand.map'
            jp = root / 'stand.json'
            env['write_map'](str(mp))
            env['dump'](str(jp))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = texcheck.main([str(mp), '--wad', str(wad), '--strict'])
            self.assertEqual(rc, 0, buf.getvalue())

    def test_dark_vertical_wall_lighting_diagnostic_q1_and_q2(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._write_png(root / 'textures' / 'custom' / 'floor.png', 64, 64)
            self._write_png(root / 'textures' / 'custom' / 'wall.png', 128, 128)

            # 1. Q2 BSP38 with a tall 128x128 dark vertical wall (lm=5, matching -minlight 0.04)
            #    and a 128x16 low stair riser (skipped by min_height=48).
            #    Floor is 0..32 (lit 120), wall is at x=0, y=0..128, z=0..128 (lm=5).
            #    Lighting lump: floor 3x3 RGB (27 bytes at offset 0) + wall 9x9 RGB (243 bytes at offset 27).
            floor_lm = bytes([120, 120, 120] * 9)
            dark_wall_lm = bytes([5, 5, 5] * 81)
            lit_wall_lm = bytes([96, 96, 96] * 81)
            riser_lm = bytes([5, 5, 5] * 18)

            dark_wall_face = {
                'verts': [(0.0, 0.0, 0.0), (0.0, 128.0, 0.0), (0.0, 128.0, 128.0), (0.0, 0.0, 128.0)],
                'normal': (1.0, 0.0, 0.0), 'u_axis': (0.0, 1.0, 0.0), 'v_axis': (0.0, 0.0, -1.0),
                'texture': 'custom/wall', 'styles': (0, 255, 255, 255), 'lightofs': len(floor_lm),
            }
            riser_face = {
                'verts': [(64.0, 0.0, 0.0), (64.0, 128.0, 0.0), (64.0, 128.0, 16.0), (64.0, 0.0, 16.0)],
                'normal': (-1.0, 0.0, 0.0), 'u_axis': (0.0, 1.0, 0.0), 'v_axis': (0.0, 0.0, -1.0),
                'texture': 'custom/wall', 'styles': (0, 255, 255, 255),
                'lightofs': len(floor_lm) + len(dark_wall_lm),
            }
            bsp_dark_wall = _write_q2_test_bsp(
                root / 'dark_wall.bsp',
                lighting=floor_lm + dark_wall_lm + riser_lm,
                extra_faces=(dark_wall_face, riser_face),
            )
            rep = texcheck.audit(bsp_dark_wall, search_paths=[root])
            self.assertEqual(rep['counts'], {})  # advisory by default; does not fail --strict
            wl = rep['wall_lighting']
            self.assertIsNotNone(wl)
            self.assertEqual(wl['faces'], 2)
            self.assertAlmostEqual(wl['p50'], 5.0, places=2)
            self.assertEqual(wl['dark_faces'], 1)  # only the 128x128 wall, NOT the 128x16 riser
            self.assertTrue(wl['advisory'])
            self.assertEqual(len(wl['darkest_faces']), 1)
            self.assertEqual(wl['darkest_faces'][0]['area'], 16384.0)

            # CLI prints advisory summary + ADVISORY dark-wall line and passes --strict by default
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_default = texcheck.main([str(bsp_dark_wall), '--path', str(root), '--strict'])
            self.assertEqual(rc_default, 0)
            self.assertIn('wall lighting:', buf.getvalue())
            self.assertIn('ADVISORY dark-wall:', buf.getvalue())

            # Opt-in --wall-dark-threshold 6 emits dark-wall finding and fails --strict; --ignore suppresses it
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc_thresh = texcheck.main([str(bsp_dark_wall), '--path', str(root), '--wall-dark-threshold', '6', '--strict'])
                rc_ign = texcheck.main([
                    str(bsp_dark_wall), '--path', str(root),
                    '--wall-dark-threshold', '6', '--ignore', 'dark-wall', '--strict',
                ])
            self.assertEqual(rc_thresh, 1, buf2.getvalue())
            self.assertEqual(rc_ign, 0, buf2.getvalue())
            self.assertIn('dark-wall:', buf2.getvalue())

            # Lit wall -> advisory=False, 0 dark_faces, passes --wall-dark-threshold 6 --strict
            bsp_lit_wall = _write_q2_test_bsp(
                root / 'lit_wall.bsp',
                lighting=floor_lm + lit_wall_lm + riser_lm,
                extra_faces=(dark_wall_face, riser_face),
            )
            rep_lit = texcheck.audit(bsp_lit_wall, search_paths=[root], wall_dark_threshold=6.0)
            self.assertEqual(rep_lit['counts'], {})
            self.assertFalse(rep_lit['wall_lighting']['advisory'])
            self.assertEqual(rep_lit['wall_lighting']['dark_faces'], 0)
            self.assertGreater(rep_lit['wall_lighting']['p50'], 50.0)

            # Low p25 from dark small trim/risers plus a single <5% dark wall face must NOT trigger advisory
            big_lit_lm = bytes([96, 96, 96] * (33 * 17))
            small_dark_lm = bytes([5, 5, 5] * (5 * 5))
            trim_strip_lm = bytes([5, 5, 5] * (33 * 2))
            off_lit = len(floor_lm)
            off_small = off_lit + len(big_lit_lm)
            off_trim = off_small + len(small_dark_lm)
            big_lit_face = {
                'verts': [(0.0, 0.0, 0.0), (0.0, 512.0, 0.0), (0.0, 512.0, 256.0), (0.0, 0.0, 256.0)],
                'normal': (1.0, 0.0, 0.0), 'u_axis': (0.0, 1.0, 0.0), 'v_axis': (0.0, 0.0, -1.0),
                'texture': 'custom/wall', 'styles': (0, 255, 255, 255), 'lightofs': off_lit,
            }
            small_dark_face = {
                'verts': [(128.0, 0.0, 0.0), (128.0, 64.0, 0.0), (128.0, 64.0, 64.0), (128.0, 0.0, 64.0)],
                'normal': (-1.0, 0.0, 0.0), 'u_axis': (0.0, 1.0, 0.0), 'v_axis': (0.0, 0.0, -1.0),
                'texture': 'custom/wall', 'styles': (0, 255, 255, 255), 'lightofs': off_small,
            }
            trim_faces = tuple(
                {
                    'verts': [(64.0 + i * 16.0, 0.0, 0.0), (64.0 + i * 16.0, 512.0, 0.0),
                              (64.0 + i * 16.0, 512.0, 16.0), (64.0 + i * 16.0, 0.0, 16.0)],
                    'normal': (-1.0, 0.0, 0.0), 'u_axis': (0.0, 1.0, 0.0), 'v_axis': (0.0, 0.0, -1.0),
                    'texture': 'custom/wall', 'styles': (0, 255, 255, 255), 'lightofs': off_trim,
                }
                for i in range(3)
            )
            bsp_low_p25 = _write_q2_test_bsp(
                root / 'low_p25_wall.bsp',
                lighting=floor_lm + big_lit_lm + small_dark_lm + trim_strip_lm,
                extra_faces=(big_lit_face, small_dark_face, *trim_faces),
            )
            rep_low_p25 = texcheck.audit(bsp_low_p25, search_paths=[root])
            wl_p25 = rep_low_p25['wall_lighting']
            self.assertLessEqual(wl_p25['p25'], 6.0)
            self.assertEqual(wl_p25['dark_faces'], 1)
            self.assertLess(wl_p25['dark_area_share'], 0.05)
            self.assertFalse(wl_p25['advisory'])
            buf_p25 = io.StringIO()
            with contextlib.redirect_stdout(buf_p25):
                rc_p25 = texcheck.main([str(bsp_low_p25), '--path', str(root), '--strict'])
            self.assertEqual(rc_p25, 0)
            self.assertNotIn('ADVISORY dark-wall:', buf_p25.getvalue())

            # Invalid --wall-dark-threshold rejected with exit code 2
            with self.assertRaises(SystemExit) as cm, contextlib.redirect_stderr(io.StringIO()):
                texcheck.main([str(bsp_dark_wall), '--path', str(root), '--wall-dark-threshold', '-1'])
            self.assertEqual(cm.exception.code, 2)

            # 2. Q1 BSP29 wall_lighting_checks direct verification (light0=2 -> ezQuake lm=3.0)
            q1_bsp = root / 'q1_wall.bsp'
            write_bsp(q1_bsp, lighting=bytes([2] * 81))
            # Scale the vertical wall in write_bsp (which is 32x32) to 128x128 so area >= 4096 & z_span >= 48
            raw = bytearray(q1_bsp.read_bytes())
            v_off, v_len = struct.unpack_from('<ii', raw, 4 + 3 * 8)
            for idx in range(v_len // 12):
                vx, vy, vz = struct.unpack_from('<3f', raw, v_off + idx * 12)
                struct.pack_into('<3f', raw, v_off + idx * 12, vx, vy * 4.0, vz * 4.0)
            q1_bsp.write_bytes(bytes(raw))
            rep_q1 = texcheck.audit(q1_bsp)
            self.assertIsNotNone(rep_q1['wall_lighting'])
            self.assertAlmostEqual(rep_q1['wall_lighting']['p50'], 3.0, places=2)
            self.assertEqual(rep_q1['wall_lighting']['dark_faces'], 1)
            self.assertTrue(rep_q1['wall_lighting']['advisory'])
            rep_q1_strict = texcheck.audit(q1_bsp, wall_dark_threshold=4.0)
            self.assertEqual(rep_q1_strict['counts'].get('dark-wall'), 1)

            # 3. Unlit BSP and .map-only runs record skipped dark-wall coverage (NOT CHECKED)
            bsp_unlit = _write_q2_test_bsp(root / 'unlit_wall.bsp', lighting=b'', extra_faces=(dark_wall_face,))
            rep_unlit = texcheck.audit(bsp_unlit, search_paths=[root], wall_dark_threshold=6.0)
            self.assertIsNone(rep_unlit['wall_lighting'])
            self.assertIn('dark walls: no compiled lighting (fullbright map)', rep_unlit['coverage']['skipped'])
            buf_unlit = io.StringIO()
            with contextlib.redirect_stdout(buf_unlit):
                rc_unlit = texcheck.main([str(bsp_unlit), '--path', str(root), '--wall-dark-threshold', '6', '--strict'])
            self.assertEqual(rc_unlit, 0)
            self.assertIn('NOT CHECKED: dark walls: no compiled lighting (fullbright map)', buf_unlit.getvalue())

            map_only = root / 'map_only.map'
            map_only.write_text(
                entity_block('worldspawn', brush_block(box_faces(0, 0, 0, 64, 64, 64, 'custom/wall'))),
                encoding='utf-8',
            )
            rep_map_only = texcheck.audit(map_only, search_paths=[root], game='q2', wall_dark_threshold=6.0)
            self.assertIsNone(rep_map_only['wall_lighting'])
            self.assertIn('dark walls: no companion BSP', rep_map_only['coverage']['skipped'])

    def test_panel_seamless_opt_out_and_decal_meta(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wad = root / 'panels.wad'
            write_wad(wad, {
                'bk_z0_wall': (128, 128), 'bk_z0_flr': (64, 64), 'bk_z0_ceil': (64, 64),
                'bk_z0_strp': (64, 16), 'bk_z1_wall': (128, 128), 'bk_z1_flr': (64, 64),
                'bk_z1_ceil': (64, 64), 'bk_z1_strp': (64, 16), 'bk_wlamp': (32, 32),
                'bk_base': (64, 32), 'bk_trim': (64, 16),
                'gate_tile': (16, 64), 'fl_rel_sluice': (128, 128), 'sg_hang': (16, 64),
            })

            def _build_panel_map(stem, panel_src, sym='none'):
                env = {'__name__': 'template_panel_seamless_test'}
                for name in ('_core.py', '_out.py'):
                    p = ROOT / 'template' / name
                    exec(compile(p.read_text(encoding='utf-8'), str(p), 'exec'), env)
                env['NAME'] = stem
                env['WAD'] = wad.name
                env['SYM'] = sym
                env['carve']((-256, -256, 256, 256), 0, 256, 'room', sym=False)
                env['spawn'](-192, -192, 0, 0, 's1', sym=False)
                exec(compile(panel_src, '<panel_seamless_layout>', 'exec'), env)
                mp = root / f'{stem}.map'
                jp = root / f'{stem}.json'
                env['write_map'](str(mp))
                env['dump'](str(jp))
                return mp, jp, json.loads(jp.read_text(encoding='utf-8'))

            # 1. Repeating 16x64 gate texture up a 160u panel() triggers panel-tile-fraction by default
            default_mp, _default_jp, default_data = _build_panel_map(
                'gate_default',
                "panel((-256, -32, -252, 32), 0, 160, 'gate_tile', tex_px=16, sym=False)\n",
            )
            self.assertNotIn('decal_meta', default_data)
            self.assertEqual(len(default_data['decals']), 1)
            self.assertEqual(len(default_data['decals'][0]), 8)
            rep_default = texcheck.audit(default_mp, wad_paths=[str(wad)])
            frac_default = [f for f in rep_default['findings'] if f['code'] == 'panel-tile-fraction']
            self.assertEqual(len(frac_default), 1, frac_default)
            self.assertEqual(frac_default[0]['faces'][0]['texture'], 'gate_tile')

            # 2. panel(..., seamless=True) + freestanding=True preserves 8/9-tuple `decals` and emits `decal_meta`,
            #    skips panel-tile-fraction even with matching --panel-texture glob, while still flagging non-seamless panels.
            seam_mp, _seam_jp, seam_data = _build_panel_map(
                'gate_seamless',
                "panel((-256, -32, -252, 32), 0, 160, 'gate_tile', tex_px=16, sym=True, seamless=True)\n"
                "panel((-48, -4, 48, 4), 64, 224, 'sg_hang', tex_px=32, sym=False, freestanding=True, seamless=True)\n"
                "panel((-48, 252, 48, 256), 64, 160, 'fl_rel_sluice', tex_px=96, sym=False)\n",
                sym='rotate',
            )
            self.assertEqual(len(seam_data['decals']), 4)
            self.assertEqual(len(seam_data['decals'][0]), 8)
            self.assertEqual(len(seam_data['decals'][1]), 8)
            self.assertEqual(len(seam_data['decals'][2]), 9)
            self.assertIs(seam_data['decals'][2][8], True)
            self.assertEqual(len(seam_data['decals'][3]), 8)
            self.assertEqual(
                seam_data['decal_meta'],
                {'0': {'seamless': True}, '1': {'seamless': True}, '2': {'seamless': True}},
            )
            rep_seam = texcheck.audit(
                seam_mp, wad_paths=[str(wad)], panel_textures=('gate_*', 'sg_*'),
            )
            frac_seam = [f for f in rep_seam['findings'] if f['code'] == 'panel-tile-fraction']
            self.assertEqual(len(frac_seam), 1, frac_seam)
            self.assertEqual(frac_seam[0]['faces'][0]['texture'], 'fl_rel_sluice')

            # 3. Seamless-only panel passes --strict cleanly (modulo mixed blockout room) and does not
            #    trigger NOT CHECKED when texture period is unknown
            only_seam_mp, _only_seam_jp, _ = _build_panel_map(
                'gate_only_seamless',
                "panel((-256, -32, -252, 32), 0, 160, 'gate_tile', tex_px=16, sym=False, seamless=True)\n",
            )
            rep_only_seam = texcheck.audit(only_seam_mp, wad_paths=[str(wad)])
            self.assertEqual(
                [f for f in rep_only_seam['findings'] if f['code'] == 'panel-tile-fraction'],
                [],
            )
            with contextlib.redirect_stdout(io.StringIO()):
                rc_strict = texcheck.main([
                    str(only_seam_mp), '--wad', str(wad), '--ignore', 'leftover-blockout', '--strict',
                ])
            self.assertEqual(rc_strict, 0)
            rep_no_wad = texcheck.audit(only_seam_mp, wad_paths=[])
            self.assertNotIn('panel tile fraction: faces with unknown texture periods', rep_no_wad['coverage']['skipped'])
            rep_default_no_wad = texcheck.audit(default_mp, wad_paths=[])
            self.assertIn('panel tile fraction: faces with unknown texture periods', rep_default_no_wad['coverage']['skipped'])

            # 4. Direct panel_tile_checks(..., decal_meta=...), dict-form seamless, Q2 leaf matching, and idempotency
            q2_face = texcheck.Face(
                'model *0 face 10', 'q2_set/gate_tile',
                np.array([[0.0, 0.0, 0.0], [0.0, 64.0, 0.0], [0.0, 64.0, 160.0], [0.0, 0.0, 160.0]]),
                np.array([1.0, 0.0, 0.0]),
                np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]),
                np.array([0.0, 160.0]), period=(16, 64), game='q2',
            )
            raw_decals = [[-4, 0, 0, 0, 64, 160, 'gate_tile', 16]]
            self.assertEqual(len(texcheck.panel_tile_checks([q2_face], decals=raw_decals)), 1)
            self.assertEqual(
                texcheck.panel_tile_checks([q2_face], decals=raw_decals, decal_meta={'0': {'seamless': True}}),
                [],
            )
            self.assertEqual(
                texcheck.panel_tile_checks(
                    [q2_face],
                    decals=[{'bounds': [-4, 0, 0, 0, 64, 160], 'tex': 'gate_tile', 'tex_px': 16, 'seamless': True}],
                ),
                [],
            )
            norm_once = texcheck._normalize_decals(raw_decals, decal_meta={'0': {'seamless': True}})
            self.assertEqual(texcheck._normalize_decals(norm_once), norm_once)
            self.assertTrue(norm_once[0][9])

            # 5. Malformed decals entries must not shift decal_meta indices onto later valid panels
            malformed_decals = [
                'malformed-entry',
                {'bounds': [-4, 0, 0]},
                [-4, 0, 0, 0, 64, 160, 'gate_tile', 16],
            ]
            self.assertEqual(
                len(texcheck.panel_tile_checks(
                    [q2_face], decals=malformed_decals, decal_meta={'0': {'seamless': True}},
                )),
                1,
            )
            self.assertEqual(
                texcheck.panel_tile_checks(
                    [q2_face], decals=malformed_decals, decal_meta={'2': {'seamless': True}},
                ),
                [],
            )
            self.assertEqual(
                len(texcheck.panel_tile_checks(
                    [q2_face], decals=malformed_decals, decal_meta=[{'seamless': True}, {}, {}],
                )),
                1,
            )
            self.assertEqual(
                texcheck.panel_tile_checks(
                    [q2_face], decals=malformed_decals, decal_meta=[{}, {}, {'seamless': True}],
                ),
                [],
            )

            # 6. Non-bool seamless raises ValueError (matching inlay() & freestanding=)
            with self.assertRaises(ValueError):
                _build_panel_map(
                    'gate_bad_seamless',
                    "panel((-256, -32, -252, 32), 0, 160, 'gate_tile', tex_px=16, sym=False, seamless='yes')\n",
                )


if __name__ == '__main__':
    unittest.main()
