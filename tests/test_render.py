"""Self-contained BSP29/BSP38 renderer and shared-camera sheet regressions."""
import contextlib
import io
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings
import zlib

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'qmap'))
import q2tex
import render
import view_sheet


def write_bsp(path, *, lighting=None, light_offset=0, styles=(0, 255, 255, 255),
              texture='stone', indices=None, tex_size=(16, 16), shifts=(0, 0), hidden=False, back_contents=-2,
              tree_copies=1):
    """A textured wall at x=0, solid behind it, air in front; 3x3 luxels."""
    lumps = [b''] * 15
    lumps[0] = b'{"classname" "worldspawn"}\0'
    if hidden:
        lumps[0] = b'{"classname" "worldspawn"}{"classname" "trigger_teleport" "model" "*1"}\0'
    lumps[1] = struct.pack('<4fi', 1, 0, 0, 0, 0)
    tw, th = tex_size
    pixels = bytes([16] * (tw * th)) if indices is None else bytes(indices)
    lumps[2] = struct.pack('<ii', 1, 8) + struct.pack('<16sII4I', texture.encode(), tw, th, 40, 0, 0, 0) + pixels
    lumps[3] = b''.join(struct.pack('<3f', *point) for point in [(0, -16, -16), (0, 16, -16), (0, 16, 16), (0, -16, 16)])
    lumps[5] = struct.pack('<i2h6h2H', 0, -2, -1, -32, -32, -32, 32, 32, 32, 0, 1)
    lumps[6] = struct.pack('<8fii', 0, 1, 0, shifts[0], 0, 0, -1, shifts[1], 0, 0)
    lumps[7] = struct.pack('<hhihh4Bi', 0, 0, 0, 4, 0, *styles, light_offset)
    lumps[8] = bytes([64] * 9) if lighting is None else lighting
    lumps[10] = b''.join(struct.pack('<ii6h2H4B', contents, -1, -32, -32, -32, 32, 32, 32, 0, 0, 0, 0, 0, 0)
                         for contents in (back_contents, -1))
    lumps[12] = b''.join(struct.pack('<HH', index, (index + 1) % 4) for index in range(4))
    lumps[13] = struct.pack('<4i', 0, 1, 2, 3)
    model = struct.pack('<9f7i', -32, -32, -32, 32, 32, 32, 0, 0, 0, 0, -1, -1, -1, 1, 0, 1)
    lumps[14] = model
    if hidden:
        lumps[14] = struct.pack('<9f7i', -32, -32, -32, 32, 32, 32, 0, 0, 0, -2, -1, -1, -1, 1, 0, 0) + model
    for lump_index in (5, 10, 14):
        lumps[lump_index] *= tree_copies
    offset = 124
    header = struct.pack('<i', 29)
    for lump in lumps:
        header += struct.pack('<ii', offset, len(lump))
        offset += len(lump)
    Path(path).write_bytes(header + b''.join(lumps))
    return Path(path)


def write_lit(path, samples):
    Path(path).with_suffix('.lit').write_bytes(b'QLIT' + struct.pack('<I', 1) + bytes(samples))


class RendererFixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'test_b2.bsp'
        write_bsp(self.path)

    def image(self, bsp=None, **options):
        return np.asarray(render.render(bsp or render.BSP(self.path), (16, 0, 0), 180, 0, 90, 32, 32, **options))


class TestRenderer(RendererFixture):
    def test_large_tree_parsing_copies_at_most_one_file_of_lump_bytes(self):
        class CountedBytes(bytes):
            copied = 0

            def __getitem__(self, key):
                result = super().__getitem__(key)
                if isinstance(key, slice):
                    self.copied += len(result)
                return result

        write_bsp(self.path, tree_copies=256, hidden=True)
        data = CountedBytes(self.path.read_bytes())
        with patch.object(Path, 'read_bytes', return_value=data):
            bsp = render.BSP(self.path, use_lit=False)
        self.assertEqual(len(bsp.nodes), 256)
        self.assertEqual(len(bsp.leaves), 512)
        self.assertEqual(len(bsp.models), 512)
        self.assertEqual(bsp.hidden_models, {1})
        self.assertEqual(bsp.hidden, {0})
        self.assertLessEqual(data.copied, len(data))

    def test_missing_lit_uses_monochrome_and_client_palette(self):
        bsp = render.BSP(self.path)
        self.assertIsNone(bsp.light_rgb)
        expected = np.floor(render.PAL[16] * 4 / 3) * 99 / 255
        np.testing.assert_array_equal(self.image()[16, 16], expected.astype(np.uint8))

    def test_rgb_offsets_are_sample_offsets_and_normalized_before_rendering(self):
        write_bsp(self.path, lighting=bytes([1, 2] + [64] * 9), light_offset=2)
        write_lit(self.path, [0] * 6 + [100, 50, 25] * 9)
        bsp = render.BSP(self.path)
        self.assertEqual(bsp.light_rgb.shape, (11, 3))
        np.testing.assert_array_equal(render.light_samples(bsp)[2], [99, 49, 25])
        pixel = self.image(bsp)[16, 16]
        expected = np.floor(render.PAL[16] * 4 / 3) * np.array([153, 75, 38]) / 255
        np.testing.assert_array_equal(pixel, expected.astype(np.uint8))
        self.assertGreater(pixel[0], pixel[1])

    def test_bad_lit_warns_and_falls_back(self):
        for data in (b'', b'WRNG' + bytes(31), b'QLIT' + struct.pack('<I', 2) + bytes(27),
                     b'QLIT' + struct.pack('<I', 1) + bytes(26), b'QLIT' + struct.pack('<I', 1) + bytes(28)):
            with self.subTest(data=data[:8]):
                self.path.with_suffix('.lit').write_bytes(data)
                with self.assertWarnsRegex(UserWarning, 'using BSP monochrome'):
                    self.assertIsNone(render.BSP(self.path).light_rgb)

    def test_explicit_monochrome_does_not_read_bad_companion(self):
        self.path.with_suffix('.lit').write_bytes(b'bad')
        with warnings.catch_warnings(record=True) as caught:
            bsp = render.BSP(self.path, use_lit=False)
        self.assertEqual(caught, [])
        self.assertIsNone(bsp.light_rgb)

    def test_unlit_bsp_ignores_empty_or_invalid_lit_companions(self):
        write_bsp(self.path, light_offset=-1, lighting=b'')
        for companion in (b'QLIT' + struct.pack('<I', 1), b'bad'):
            with self.subTest(companion=companion):
                self.path.with_suffix('.lit').write_bytes(companion)
                with warnings.catch_warnings(record=True) as caught:
                    bsp = render.BSP(self.path)
                self.assertEqual(caught, [])
                self.assertIsNone(bsp.light_rgb)
                self.assertEqual(bsp.lighting, 'BSP monochrome')
                self.assertGreater(self.image(bsp).max(), 0)

    def test_sky_names_are_case_insensitive_and_use_unbrightened_palette(self):
        for texture in ('sky1', 'SKY1', 'sKy1'):
            with self.subTest(texture=texture):
                write_bsp(self.path, texture=texture, lighting=bytes(9))
                np.testing.assert_array_equal(self.image()[16, 16], render.PAL[16])

    def test_q1_dual_layer_sky_composites_index_zero_over_background(self):
        # Standard 256x128 Q1 dual-layer sky: left 128x128 foreground (index 0 = transparent),
        # right 128x128 opaque background. Columns u < 64 have fg=0 (transparent -> show bg=200),
        # columns u >= 64 have fg=35 (opaque cloud -> show fg=35).
        fg = np.zeros((128, 128), dtype=np.uint8)
        fg[:, 64:] = 35
        bg = np.full((128, 128), 200, dtype=np.uint8)
        dual = np.concatenate([fg, bg], axis=1)

        # Facing -X (yaw=180) at wall x=0 (y=-16..16): S = y + shift_s.
        # Shift S by 64 so y < 0 hits u in [48..63] (fg=0 -> bg=200) and y > 0 hits u in [64..79] (fg=35).
        for texture, shift_s in (('sky_storm', 64), ('SKY_STORM', 64 + 128)):
            with self.subTest(texture=texture, shift_s=shift_s):
                write_bsp(self.path, texture=texture, tex_size=(256, 128),
                          indices=dual.tobytes(), shifts=(shift_s, 0), lighting=bytes(9))
                img, meta = render.render(render.BSP(self.path), (16, 0, 0), 180, 0, 90, 33, 33, return_meta=True)
                arr = np.asarray(img)
                # Left of center (y < 0 -> u < 64): transparent fg=0 falls through to bg=200 (not PAL[0] black!)
                np.testing.assert_array_equal(arr[16, 8], render.PAL[200])
                # Right of center (y > 0 -> u >= 64): opaque fg=35 overrides bg
                np.testing.assert_array_equal(arr[16, 24], render.PAL[35])
                self.assertTrue(meta['sky_mask'][16, 8])
                self.assertTrue(meta['sky_mask'][16, 24])
                self.assertFalse(meta['floor_mask'].any())

        # All-zero foreground (like template/texgen_blockout.py sky_bk) renders purely background with no black holes
        fg_empty = np.zeros((128, 128), dtype=np.uint8)
        sky_bk = np.concatenate([fg_empty, bg], axis=1)
        write_bsp(self.path, texture='sky_bk', tex_size=(256, 128), indices=sky_bk.tobytes(), lighting=bytes(9))
        arr_bk = self.image()
        np.testing.assert_array_equal(arr_bk[16, 16], render.PAL[200])
        self.assertFalse(np.all(arr_bk == 0, axis=-1).any())

        # Non-sky 256x128 wall texture is NOT composited (samples raw 256-wide array normally)
        write_bsp(self.path, texture='wide_wall', tex_size=(256, 128),
                  indices=dual.tobytes(), shifts=(64, 0), light_offset=-1, lighting=b'')
        arr_wall = np.asarray(render.render(render.BSP(self.path), (16, 0, 0), 180, 0, 90, 33, 33))
        # At shift_s=64, y < 0 hits raw col [48..63] which has index 0 (black), NOT composited with bg=200
        np.testing.assert_array_equal(arr_wall[16, 8], [0, 0, 0])

    def test_black_rgb_falls_back_and_saturation_preserves_hue(self):
        write_lit(self.path, [0, 0, 0, 255, 16, 8] + [255, 16, 8] * 7)
        samples = render.light_samples(render.BSP(self.path))
        np.testing.assert_array_equal(samples[0], [64, 64, 64])
        write_bsp(self.path, lighting=bytes([255] * 9))
        bright = render.light_samples(render.BSP(self.path))
        np.testing.assert_array_equal(bright[1], [170, 11, 5])
        shade = render.build_lightmap(bright, 0, 3, 3, (0, 255, 255, 255), modulate=3)
        self.assertEqual(shade[0, 1, 0], 252 / 255)
        self.assertLess(shade[0, 1, 1], 0.07)

    def test_multiple_styles_and_lump_bounds(self):
        samples = np.full((18, 3), 32)
        combined = render.build_lightmap(samples, 0, 3, 3, (0, 1, 255, 255))
        np.testing.assert_array_equal(combined, np.full((3, 3, 3), 99 / 255))
        with self.assertRaisesRegex(ValueError, 'exceed lighting lump'):
            render.build_lightmap(samples, 1, 3, 3, (0, 1, 255, 255))

    def test_lightmode_zero_uses_128_rgb_limit_512_scale_and_original_palette(self):
        write_bsp(self.path, lighting=bytes([255] * 9))
        write_lit(self.path, [255, 16, 8] * 9)
        samples = render.light_samples(render.BSP(self.path), lightmode=0)
        np.testing.assert_array_equal(samples, [[128, 8, 4]] * 9)
        shade = render.build_lightmap(np.full((9, 3), 64), 0, 3, 3, (0, 255, 255, 255), lightmode=0)
        np.testing.assert_array_equal(shade, np.full((3, 3, 3), 132 / 255))
        write_bsp(self.path)
        bsp = render.BSP(self.path, use_lit=False)
        expected = (render.PAL[16] * 132 / 255).astype(np.uint8)
        np.testing.assert_array_equal(self.image(bsp, lightmode=0)[16, 16], expected)

    def test_gamma_contrast_are_applied_once_after_lighting(self):
        raw = self.image()
        corrected = self.image(gamma=0.5, contrast=1.2)
        expected = 255 * np.sqrt(np.clip(raw.astype(float) / 255 * 1.2, 0, 1))
        np.testing.assert_allclose(corrected, expected, atol=3)
        np.testing.assert_array_equal(self.image(lightmode=1), self.image(lightmode=2))

    def test_liquid_axes_and_64_unit_repeat_ignore_shifts(self):
        texinfo = (0, 2, 0, 123, 0, 0, -0.5, 456, 0, 1)
        points = np.array([[5, -20, 12], [5, 12, 12]])
        horizontal, vertical = render.liquid_uv(points, texinfo, 128, 32)
        np.testing.assert_array_equal(horizontal, [-80, 48])
        np.testing.assert_array_equal(vertical, [-3, -3])
        pattern = list(range(16)) * 16
        write_bsp(self.path, texture='*water', indices=pattern, light_offset=-1)
        baseline = self.image()
        self.assertGreater(baseline.max(), 0)
        write_bsp(self.path, texture='*water', indices=pattern, light_offset=-1, shifts=(23, -37))
        np.testing.assert_array_equal(baseline, self.image())
        write_bsp(self.path, indices=pattern, light_offset=-1, lighting=b'')
        normal = self.image()
        write_bsp(self.path, indices=pattern, light_offset=-1, lighting=b'', shifts=(3, 0))
        self.assertFalse(np.array_equal(normal, self.image()))

    def test_fullbright_and_no_lighting(self):
        write_bsp(self.path, indices=[224] * 256, lighting=bytes(9))
        np.testing.assert_array_equal(self.image()[16, 16], render.PAL[224])
        write_bsp(self.path, light_offset=-1)
        self.assertEqual(self.image().max(), 0)
        write_bsp(self.path, light_offset=-1, lighting=b'')
        self.assertGreater(self.image().max(), 0)

    def test_inside_solid_and_valid_camera(self):
        bsp = render.BSP(self.path)
        self.assertEqual(render.check_camera(bsp, (16, 0, 0), 180, 0), [])
        self.assertTrue(any('inside solid' in issue for issue in render.check_camera(bsp, (-1, 0, 0), 0, 0)))
        with self.assertRaisesRegex(ValueError, 'UNSAFE CAMERA'):
            render.render(bsp, (-1, 0, 0), 0, 0, W=16, H=16, camera_check='error')
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            render.render(bsp, (-1, 0, 0), 0, 0, W=16, H=16)
        self.assertIn('WARNING: UNSAFE CAMERA', stderr.getvalue())

    def test_near_clip_plane_and_thin_off_center_obstruction(self):
        bsp = render.BSP(self.path)
        self.assertTrue(any('near-clip' in issue for issue in render.check_camera(bsp, (1, 0, 0), 180, 0)))
        self.assertEqual(render.check_camera(bsp, (1, 0, 0), 0, 0), [])
        bsp.verts = np.array([(0, 0.3, 0.1), (0, 0.4, 0.1), (0, 0.4, 0.2), (0, 0.3, 0.2)])
        self.assertTrue(any('near-clip' in issue for issue in render.check_camera(bsp, (1, 0, 0), 180, 0)))
        bsp.verts[:, 1] += 10
        self.assertEqual(render.check_camera(bsp, (1, 0, 0), 180, 0), [])

    def test_sky_contents_are_unsafe_but_air_and_liquids_are_allowed(self):
        write_bsp(self.path, back_contents=-6)
        bsp = render.BSP(self.path)
        self.assertEqual(bsp.contents_at((-8, 0, 0)), -6)
        self.assertTrue(any('inside sky' in issue for issue in render.check_camera(bsp, (-8, 0, 0), 0, 0)))
        with self.assertRaisesRegex(ValueError, 'UNSAFE CAMERA.*inside sky'):
            render.render(bsp, (-8, 0, 0), 0, 0, W=16, H=16, camera_check='error')
        for contents in (-1, -3, -4, -5):
            with self.subTest(contents=contents):
                write_bsp(self.path, back_contents=contents)
                self.assertEqual(render.check_camera(render.BSP(self.path), (-8, 0, 0), 0, 0), [])

    def test_missing_models_or_leaves_warns_without_traversing_contents(self):
        for missing in ('models', 'leaves'):
            with self.subTest(missing=missing):
                bsp = render.BSP(self.path)
                setattr(bsp, missing, [])
                with patch.object(bsp, 'contents_at', side_effect=AssertionError('contents unavailable')):
                    issues = render.check_camera(bsp, (16, 0, 0), 180, 0)
                self.assertEqual(issues, ['camera contents unavailable (missing BSP models/leaves)'])
                with self.assertRaisesRegex(ValueError, 'UNSAFE CAMERA.*contents unavailable'):
                    render.render(bsp, (16, 0, 0), 180, 0, W=16, H=16, camera_check='error')
                with contextlib.redirect_stderr(io.StringIO()) as stderr:
                    self.image(bsp)
                self.assertIn('WARNING: UNSAFE CAMERA', stderr.getvalue())
                self.assertTrue(any('near-clip' in issue for issue in render.check_camera(bsp, (1, 0, 0), 180, 0)))

    def test_trigger_models_are_neither_solid_cameras_nor_visible(self):
        write_bsp(self.path, hidden=True)
        bsp = render.BSP(self.path)
        self.assertEqual(render.check_camera(bsp, (-1, 0, 0), 0, 0), [])
        self.assertEqual(self.image(bsp).max(), 0)
        bsp.hidden_models.clear()
        self.assertTrue(any('model *1' in issue for issue in render.check_camera(bsp, (-1, 0, 0), 0, 0)))

    def test_invalid_camera_arguments_fail(self):
        for options in ({'fov': 180}, {'fov': 0}, {'near': 0}, {'W': 0}, {'yaw': float('nan')}):
            arguments = dict(cam=(16, 0, 0), yaw=180, pitch=0)
            arguments.update(options)
            with self.assertRaises(ValueError):
                render.check_camera(render.BSP(self.path), **arguments)

    def test_renderer_cli_saves_negative_coordinates_and_display_options(self):
        output = self.path.with_suffix('.png')
        self.path.with_suffix('.lit').write_bytes(b'bad companion ignored by --no-lit')
        arguments = [str(self.path), str(output), '16', '-4', '-3', '-180', '-5', '90',
                     '--width', '32', '--height', '24', '--gamma', '0.5', '--contrast', '1.2',
                     '--lightmode', '0', '--modulate', '1.5', '--no-lit', '--strict-cameras']
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            render.main(arguments)
        self.assertIn('BSP monochrome; gamma=0.5, contrast=1.2, lightmode=0', stdout.getvalue())
        with Image.open(output) as image:
            self.assertEqual(image.size, (32, 24))
            self.assertGreater(np.asarray(image).max(), 0)

    def test_renderer_cli_refuses_unsafe_or_invalid_views_without_saving(self):
        output = self.path.with_suffix('.png')
        base = [str(self.path), str(output), '-16', '-4', '-3', '-180', '-5']
        cases = [(base + ['--strict-cameras'], 'inside solid'),
                 (base + ['--gamma', '0'], 'positive finite gamma'),
                 (base + ['0'], '0 < fov < 180')]
        for arguments, diagnostic in cases:
            with self.subTest(arguments=arguments):
                with contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as caught:
                    render.main(arguments)
                self.assertEqual(caught.exception.code, 2)
                self.assertIn(diagnostic, stderr.getvalue())
                self.assertFalse(output.exists())


class TestViewSheet(RendererFixture):
    def test_same_camera_and_settings_on_both_builds(self):
        before = write_bsp(self.path.with_name('test_b1.bsp'), lighting=bytes([32] * 9))
        output = self.path.with_suffix('.png')
        cameras = [('wall', (16, 0, 0), 180, 0), ('closer wall', (8, 0, 0), 180, 10)]
        with patch.object(view_sheet, 'render', wraps=render.render) as recorded:
            report = view_sheet.make_sheet(self.path, output, cameras, before=before, width=32, height=32,
                                          fov=90, gamma=0.5, contrast=1.2)
        for first, second in zip(recorded.call_args_list[::2], recorded.call_args_list[1::2]):
            self.assertEqual(first.args[1:], second.args[1:])
            self.assertEqual(first.kwargs, second.kwargs)
        with Image.open(output) as image:
            self.assertEqual(image.size, (64, 200))
        self.assertLess(report['means'][0][0], report['means'][1][0])
        self.assertEqual(view_sheet.previous_build(self.path), before)

    def test_unsafe_view_is_marked_and_excluded_from_mean(self):
        output = self.path.with_suffix('.png')
        cameras = [('inside', (-1, 0, 0), 0, 0)]
        with contextlib.redirect_stderr(io.StringIO()):
            report = view_sheet.make_sheet(self.path, output, cameras, width=32, height=32)
        self.assertEqual(report['means'], [[None]])
        self.assertIn('inside solid', report['warnings'][0][0][0])
        with Image.open(output) as image:
            self.assertEqual(image.getpixel((0, 52)), (255, 40, 40))
        strict_output = output.with_name('strict.png')
        with self.assertRaisesRegex(ValueError, 'UNSAFE CAMERA'):
            view_sheet.make_sheet(self.path, strict_output, cameras, strict=True)
        self.assertFalse(strict_output.exists())

    def test_make_sheet_accepts_strict_cameras_alias(self):
        unsafe = [('inside', (-1, 0, 0), 0, 0)]
        safe = [('wall', (16, 0, 0), 180, 0)]
        strict_output = self.path.with_name('strict_alias.png')
        with self.assertRaisesRegex(ValueError, 'UNSAFE CAMERA'):
            view_sheet.make_sheet(self.path, strict_output, unsafe, width=32, height=32, strict_cameras=True)
        self.assertFalse(strict_output.exists())

        safe_output = self.path.with_name('strict_alias_safe.png')
        report = view_sheet.make_sheet(self.path, safe_output, safe, width=32, height=32, strict_cameras=True)
        self.assertTrue(safe_output.is_file())
        self.assertNotIn('strict_cameras', report['settings'])
        self.assertEqual(report['warnings'], [[[]]])

        non_strict_output = self.path.with_name('non_strict_alias.png')
        with contextlib.redirect_stderr(io.StringIO()):
            report_ns = view_sheet.make_sheet(self.path, non_strict_output, unsafe,
                                              width=32, height=32, strict_cameras=False)
        self.assertTrue(non_strict_output.is_file())
        self.assertEqual(report_ns['means'], [[None]])

    def test_json_cli_selection_and_report(self):
        cameras = self.path.with_suffix('.json')
        cameras.write_text(json.dumps([['valid', [16, 0, 0], 180, 0], ['invalid', [-1, 0, 0], 0, 0]]))
        output = self.path.with_suffix('.png')
        report = self.path.with_name('report.json')
        write_bsp(self.path.with_name('test_b1.bsp'))
        view_sheet.main([], [str(self.path), str(output), '--before', '--cameras', str(cameras),
                             '--views', '0', '--width', '32', '--height', '32', '--report', str(report), '--strict-cameras'])
        data = json.loads(report.read_text())
        self.assertEqual(len(data['cameras']), 1)
        self.assertEqual(data['warnings'], [[[]], [[]]])
        with self.assertRaises(SystemExit) as caught, contextlib.redirect_stderr(io.StringIO()):
            view_sheet.main([], [str(self.path), str(output), '--cameras', str(cameras), '--views', '-1'])
        self.assertEqual(caught.exception.code, 2)

    def test_strict_mode_reports_all_unsafe_build_camera_pairs_before_rendering(self):
        before = write_bsp(self.path.with_name('test_b1.bsp'))
        output = self.path.with_suffix('.png')
        cameras = [('inside', (-8, 0, 0), 0, 0), ('near wall', (1, 0, 0), 180, 0),
                   ('safe', (16, 0, 0), 180, 0)]
        for existing_output in (False, True):
            with self.subTest(existing_output=existing_output):
                if existing_output:
                    output.write_bytes(b'keep existing output')
                with patch.object(view_sheet, 'render') as recorded:
                    with self.assertRaises(ValueError) as caught:
                        view_sheet.make_sheet(self.path, output, cameras, before=before, strict=True)
                recorded.assert_not_called()
                message = str(caught.exception)
                for build in (before, self.path):
                    self.assertIn(f'{build.name} / inside: camera inside solid', message)
                    self.assertIn(f'{build.name} / near wall: near-clip obstruction', message)
                self.assertNotIn('/ safe:', message)
                if existing_output:
                    self.assertEqual(output.read_bytes(), b'keep existing output')
                else:
                    self.assertFalse(output.exists())

    def test_previous_build_cli_supports_options_before_and_after_positionals(self):
        before = write_bsp(self.path.with_name('test_b1.bsp'))
        output = self.path.with_suffix('.png')
        report = self.path.with_suffix('.json')
        cameras = [('wall', (16, 0, 0), 180, 0)]
        current_and_output = [str(self.path), str(output)]
        forms = [current_and_output + ['--before'],
                 current_and_output + ['--previous'],
                 ['--previous'] + current_and_output,
                 ['--before', str(before)] + current_and_output,
                 [f'--before={before}'] + current_and_output]
        for arguments in forms:
            with self.subTest(arguments=arguments):
                view_sheet.main(cameras, arguments + ['--width', '32', '--height', '32', '--report', str(report)])
                self.assertEqual(json.loads(report.read_text())['builds'], [str(before), str(self.path)])
                with Image.open(output) as image:
                    self.assertEqual(image.size, (64, 126))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
            view_sheet.main(cameras, current_and_output + ['--previous', '--before', str(before)])
        self.assertEqual(caught.exception.code, 2)

    def test_both_companions_and_before_camera_are_checked(self):
        before = write_bsp(self.path.with_name('test_b1.bsp'))
        write_lit(before, [100, 20, 10] * 9)
        write_lit(self.path, [10, 20, 100] * 9)
        output = self.path.with_suffix('.png')
        cameras = [('wall', (16, 0, 0), 180, 0)]
        view_sheet.make_sheet(self.path, output, cameras, before=before, width=32, height=32)
        with Image.open(output) as image:
            red = image.getpixel((16, 110))
            blue = image.getpixel((48, 110))
            self.assertGreater(red[0], red[2])
            self.assertGreater(blue[2], blue[0])
        write_bsp(self.path, hidden=True)
        strict_output = output.with_name('unsafe_before.png')
        with self.assertRaisesRegex(ValueError, 'test_b1.bsp.*inside solid'):
            view_sheet.make_sheet(self.path, strict_output, [('inside old only', (-1, 0, 0), 0, 0)],
                                  before=before, strict=True)
        self.assertFalse(strict_output.exists())

    def test_invalid_camera_lists(self):
        for cameras in ([], [['bad', [1, 2], 0, 0]], [['bad', [1, 2, float('nan')], 0, 0]]):
            with self.assertRaises(ValueError):
                view_sheet.camera_list(cameras)

    def test_brightness_stats_flags_flat_washed_out_shadow_floor_and_healthy_contrast(self):
        flat = np.full((64, 64, 3), 78, dtype=np.uint8)
        s_flat = render.brightness_stats(flat)
        self.assertIn('flat', s_flat['flags'])
        self.assertNotIn('washed-out', s_flat['flags'])
        self.assertNotIn('shadow-floor', s_flat['flags'])
        self.assertEqual(s_flat['range_p90_p10'], 0.0)
        self.assertEqual(s_flat['mean'], s_flat['image_mean'])

        washed = np.full((64, 64, 3), 155, dtype=np.uint8)
        s_washed = render.brightness_stats(washed)
        self.assertIn('flat', s_washed['flags'])
        self.assertIn('washed-out', s_washed['flags'])

        # Gradient with healthy contrast (24..144) and readable floor in bottom half
        grad = np.zeros((64, 64, 3), dtype=np.uint8)
        ramp = np.linspace(24, 144, 64).astype(np.uint8)
        grad[:, :, :] = ramp[None, :, None]
        floor_mask = np.zeros((64, 64), dtype=bool)
        floor_mask[32:, :] = True
        s_ok = render.brightness_stats(grad, floor_mask=floor_mask)
        self.assertEqual(s_ok['flags'], [])
        self.assertGreater(s_ok['range_p90_p10'], 80.0)
        self.assertGreater(s_ok['floor_p05'], 20.0)

        # Same high-contrast frame, but with a pitch-black pocket covering 12% of the floor
        grad_dark = grad.copy()
        grad_dark[32:40, :32, :] = 0
        s_dark = render.brightness_stats(grad_dark, floor_mask=floor_mask)
        self.assertIn('shadow-floor', s_dark['flags'])
        self.assertEqual(s_dark['floor_p05'], 0.0)
        self.assertGreaterEqual(s_dark['floor_crushed_share'], 0.06)

        # Unified non-sky sample basis: bright sky pixels are excluded from mean and percentiles
        with_sky = flat.copy()
        sky_mask = np.zeros((64, 64), dtype=bool)
        sky_mask[:16, :] = True
        with_sky[sky_mask] = 240
        s_sky = render.brightness_stats(with_sky, sky_mask=sky_mask)
        self.assertIn('flat', s_sky['flags'])
        self.assertEqual(s_sky['mean'], 78.0)
        self.assertGreater(s_sky['image_mean'], 110.0)
        self.assertAlmostEqual(s_sky['sky_share'], 0.25, places=3)

        # Lightmap-based checks:
        # 1) Dark floor texture grout on a well-lit floor lightmap must NOT trigger shadow-floor
        lm_healthy = np.broadcast_to(np.linspace(30.0, 160.0, 64)[None, :], (64, 64)).copy()
        s_grout = render.brightness_stats(grad_dark, floor_mask=floor_mask, lightmap_lum=lm_healthy)
        self.assertEqual(s_grout['flags'], [])
        self.assertGreater(s_grout['floor_lm_p05'], 25.0)
        # 2) Uniform flat lightmap triggers 'flat' even when the textured image has wide albedo range
        lm_flat = np.full((64, 64), 95.0, dtype=np.float32)
        s_lm_flat = render.brightness_stats(grad, floor_mask=floor_mask, lightmap_lum=lm_flat)
        self.assertIn('flat', s_lm_flat['flags'])
        self.assertEqual(s_lm_flat['lm_range'], 0.0)
        # 3) Over-lit lightmap triggers 'washed-out'
        lm_washed = np.full((64, 64), 195.0, dtype=np.float32)
        s_lm_washed = render.brightness_stats(grad, floor_mask=floor_mask, lightmap_lum=lm_washed)
        self.assertIn('washed-out', s_lm_washed['flags'])

    def test_render_meta_floor_mask_and_sheet_contrast_report(self):
        # Build a 2-face BSP: a vertical bright wall (x=0) and a horizontal dark floor (z=-16)
        lumps = [b''] * 15
        lumps[0] = b'{"classname" "worldspawn"}\0'
        lumps[1] = struct.pack('<4fi', 1, 0, 0, 0, 0) + struct.pack('<4fi', 0, 0, 1, -16, 2)
        pixels = bytes([15] * 256)
        lumps[2] = struct.pack('<ii', 1, 8) + struct.pack('<16sII4I', b'stone', 16, 16, 40, 0, 0, 0) + pixels
        verts = [
            (0, -32, -16), (0, 32, -16), (0, 32, 32), (0, -32, 32),   # wall
            (0, -32, -16), (64, -32, -16), (64, 32, -16), (0, 32, -16),  # floor
        ]
        lumps[3] = b''.join(struct.pack('<3f', *v) for v in verts)
        lumps[5] = struct.pack('<i2h6h2H', 0, -2, -1, -64, -64, -64, 64, 64, 64, 0, 2)
        lumps[6] = (struct.pack('<8fii', 0, 1, 0, 0, 0, 0, -1, 0, 0, 0)
                    + struct.pack('<8fii', 1, 0, 0, 0, 0, 1, 0, 0, 0, 0))
        # Wall lightmap: 5x4 = 20 samples bright (180); Floor lightmap: 5x5 = 25 samples pitch-black (0)
        lumps[7] = (struct.pack('<hhihh4Bi', 0, 0, 0, 4, 0, 0, 255, 255, 255, 0)
                    + struct.pack('<hhihh4Bi', 1, 0, 4, 4, 1, 0, 255, 255, 255, 20))
        lumps[8] = bytes([180] * 20 + [0] * 25)
        lumps[10] = b''.join(struct.pack('<ii6h2H4B', c, -1, -64, -64, -64, 64, 64, 64, 0, 0, 0, 0, 0, 0)
                             for c in (-2, -1))
        edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4)]
        lumps[12] = b''.join(struct.pack('<HH', a, b) for a, b in edges)
        lumps[13] = struct.pack('<8i', *range(8))
        lumps[14] = struct.pack('<9f7i', -64, -64, -64, 64, 64, 64, 0, 0, 0, 0, -1, -1, -1, 1, 0, 2)
        offset = 124
        header = struct.pack('<i', 29)
        for lump in lumps:
            header += struct.pack('<ii', offset, len(lump))
            offset += len(lump)
        bsp_path = Path(self.temp.name) / 'floor_contrast.bsp'
        bsp_path.write_bytes(header + b''.join(lumps))

        bsp = render.BSP(bsp_path)
        image, meta = render.render(bsp, (32, 0, 8), 180, 20, 90, 48, 36, return_meta=True)
        self.assertGreater(meta['floor_mask'].mean(), 0.2)
        self.assertIn('lightmap_lum', meta)
        stats = render.brightness_stats(image, **meta)
        self.assertIn('shadow-floor', stats['flags'])
        self.assertEqual(stats['floor_lm_p05'], 0.0)
        self.assertGreater(stats['p90'], 20.0)

        # Lightmap metrics & flags remain invariant across client gamma/contrast settings
        image_ez, meta_ez = render.render(bsp, (32, 0, 8), 180, 20, 90, 48, 36,
                                          gamma=0.5, contrast=1.2, return_meta=True)
        stats_ez = render.brightness_stats(image_ez, **meta_ez)
        self.assertEqual(stats_ez['floor_lm_p05'], stats['floor_lm_p05'])
        self.assertEqual(stats_ez['lm_range'], stats['lm_range'])
        self.assertEqual(stats_ez['flags'], stats['flags'])

        # Verify view_sheet report JSON and stdout summary lines
        out_png = Path(self.temp.name) / 'sheet.png'
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            report = view_sheet.make_sheet(bsp_path, out_png, [('dark floor', (32, 0, 8), 180, 20)],
                                           width=48, height=36, fov=90)
        text = stdout.getvalue()
        self.assertIn('contrast:', text)
        self.assertIn('floor min lm05', text)
        self.assertIn('lighting flags: cam 0 (shadow-floor)', text)
        self.assertEqual(report['summary'][0]['floor_lm_p05_min'], 0.0)
        self.assertEqual(report['summary'][0]['flagged_cameras'], [{'camera': 0, 'flags': ['shadow-floor']}])
        self.assertIn('shadow-floor', report['brightness'][0][0]['flags'])

    def test_render_refs_classic_calibration_schema_and_zero_false_positives(self):
        refs_path = ROOT / 'gallery' / 'profiles' / 'render_refs.json'
        combat_path = ROOT / 'gallery' / 'profiles' / 'combat_refs.json'
        refs = json.loads(refs_path.read_text(encoding='utf-8'))
        combat = json.loads(combat_path.read_text(encoding='utf-8'))
        # Same 15 classic QW maps as combat_refs.json (no custom/gallery maps)
        self.assertEqual([r['map'] for r in refs], [r['map'] for r in combat])
        self.assertEqual(len(refs), 15)
        t = render.RENDER_FLAG_THRESHOLDS
        for row in refs:
            self.assertGreater(row['cameras'], 0)
            self.assertGreater(row['floor_cameras'], 0)
            self.assertEqual(row['flagged_cameras'], 0, f"{row['map']} had unexpected flags")
            m = row['metrics']
            # Every calibrated threshold sits strictly outside the classic envelope
            self.assertGreater(m['lm_range_min'], t['flat_lm_range_max'], row['map'])
            self.assertLess(m['lm_p10_max'], t['washed_lm_p10_min'], row['map'])
            self.assertGreater(m['floor_lm_p05_min'], t['shadow_floor_lm_p05_max'], row['map'])
            self.assertLess(m['floor_lm_dark_share_max'], t['shadow_floor_lm_dark_share_min'], row['map'])


def _pack_bsp38(lumps, *, qbism=False):
    magic = b'QBSP' if qbism else b'IBSP'
    offset = 8 + 19 * 8
    header = bytearray(magic + struct.pack('<i', 38))
    for lump in lumps:
        header += struct.pack('<ii', offset, len(lump))
        offset += len(lump)
    return bytes(header) + b''.join(lumps)


def write_bsp38(path, *, lighting=None, light_offset=0, styles=(0, 255, 255, 255),
                texture='bktex/stone', tex_flags=0, shifts=(0.0, 0.0), scales=(1.0, 1.0),
                hidden=False, back_contents=1, qbism=False, sky=None):
    """A Q2 BSP38 wall at x=0 (y=-16..16, z=-16..16), solid behind it, air in front; 3x3 RGB luxels."""
    lumps = [b''] * 19
    sky_kv = f' "sky" "{sky}"' if sky else ''
    lumps[0] = f'{{"classname" "worldspawn"{sky_kv}}}\0'.encode('latin1')
    if hidden:
        lumps[0] = f'{{"classname" "worldspawn"{sky_kv}}}{{"classname" "trigger_push" "model" "*1"}}\0'.encode('latin1')
    lumps[1] = struct.pack('<4fi', 1.0, 0.0, 0.0, 0.0, 0)
    verts = [(0.0, -16.0, -16.0), (0.0, 16.0, -16.0), (0.0, 16.0, 16.0), (0.0, -16.0, 16.0)]
    lumps[2] = b''.join(struct.pack('<3f', *p) for p in verts)
    if qbism:
        lumps[4] = struct.pack('<i2i6f2I', 0, -2, -1, -32.0, -32.0, -32.0, 32.0, 32.0, 32.0, 0, 1)
    else:
        lumps[4] = struct.pack('<i2i6h2H', 0, -2, -1, -32, -32, -32, 32, 32, 32, 0, 1)
    tex_bytes = texture.encode('latin1')[:31].ljust(32, b'\0')
    lumps[5] = struct.pack(
        '<8fii32si',
        0.0, scales[0], 0.0, shifts[0],
        0.0, 0.0, -scales[1], shifts[1],
        tex_flags, 0, tex_bytes, -1,
    )
    if qbism:
        lumps[6] = struct.pack('<Iiiii4Bi', 0, 0, 0, 4, 0, *styles, light_offset)
    else:
        lumps[6] = struct.pack('<HhihH4Bi', 0, 0, 0, 4, 0, *styles, light_offset)
    lumps[7] = bytes([64, 64, 64] * 9) if lighting is None else bytes(lighting)
    if qbism:
        lumps[8] = b''.join(
            struct.pack('<iii6f4I', c, 0, 0, -32.0, -32.0, -32.0, 32.0, 32.0, 32.0, 0, 0, 0, 0)
            for c in (back_contents, 0)
        )
        lumps[11] = b''.join(struct.pack('<II', i, (i + 1) % 4) for i in range(4))
    else:
        lumps[8] = b''.join(
            struct.pack('<ihh6h4H', c, 0, 0, -32, -32, -32, 32, 32, 32, 0, 0, 0, 0)
            for c in (back_contents, 0)
        )
        lumps[11] = b''.join(struct.pack('<HH', i, (i + 1) % 4) for i in range(4))
    lumps[12] = struct.pack('<4i', 0, 1, 2, 3)
    model = struct.pack('<9f3i', -32.0, -32.0, -32.0, 32.0, 32.0, 32.0, 0.0, 0.0, 0.0, 0, 0, 1)
    lumps[13] = model
    if hidden:
        lumps[13] = struct.pack('<9f3i', -32.0, -32.0, -32.0, 32.0, 32.0, 32.0, 0.0, 0.0, 0.0, -2, 0, 0) + model
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(_pack_bsp38(lumps, qbism=qbism))
    return p


def write_q2_png(path, rgb_array):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(rgb_array, dtype=np.uint8), mode='RGB').save(p)
    return p


class TestQ2Renderer(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / 'q2map_b2.bsp'

    def _render_wall(self, bsp, **options):
        return np.asarray(render.render(bsp, (16, 0, 0), 180, 0, 90, 32, 32, **options))

    def test_bsp38_decodes_rgb_lightmap_luxel_colours_and_renders(self):
        # 3x3 RGB lightmap with 9 distinct luxel colours, starting at non-zero byte offset 6
        luxels = np.array([
            [[240, 20, 10], [200, 60, 20], [160, 100, 30]],
            [[40, 220, 50], [120, 80, 40], [30, 140, 210]],
            [[10, 30, 250], [90, 180, 120], [255, 255, 128]],
        ], dtype=np.uint8)
        padding = bytes([9, 8, 7, 6, 5, 4])  # 6-byte prefix before light_offset=6
        lighting = padding + luxels.tobytes()

        # Neutral white 16x16 PNG next to BSP under textures/bktex/stone.png
        write_q2_png(self.root / 'textures' / 'bktex' / 'stone.png', np.full((16, 16, 3), 100, dtype=np.uint8))

        for qbism, expected_fmt in ((False, 'ibsp38'), (True, 'qbsp38')):
            with self.subTest(fmt=expected_fmt):
                p = self.root / f'rgb_{expected_fmt}.bsp'
                write_bsp38(p, lighting=lighting, light_offset=6, qbism=qbism)
                bsp = render.BSP(p)
                self.assertTrue(bsp.is_q2)
                self.assertEqual(bsp.bsp_format, expected_fmt)
                self.assertEqual(bsp.lighting, 'BSP38 RGB')
                self.assertEqual(bsp.missing_textures, set())

                face = bsp.faces[0]
                poly = bsp.face_vertices(face)
                ms, mt, lw, lh = render.face_lightmap_extents(poly, bsp.texinfo[face[4]])
                self.assertEqual((ms, mt, lw, lh), (-1, -1, 3, 3))

                # Assert exact decoded luxel colours (0..1) match the synthetic RGB lump
                decoded = render.build_q2_lightmap(bsp.light, face[9], lw, lh, face[5:9], modulate=1.0)
                np.testing.assert_allclose(decoded, luxels.astype(np.float64) / 255.0, atol=1e-9)

                # Center pixel of 33x33 frame hits exact (0, 0, 0) -> S=0, T=0 -> luxel (u=1, v=1) = [120, 80, 40]
                # Q2PRO default preset: modulate=1.0, intensity=2.0 -> 100 * ([120,80,40]/255) * 2
                img = np.asarray(render.render(bsp, (16, 0, 0), 180, 0, 90, 33, 33, preset='q2pro'))
                center = img[16, 16]
                expected_rgb = np.clip(100.0 * (np.array([120.0, 80.0, 40.0]) / 255.0) * 2.0, 0, 255)
                np.testing.assert_allclose(center, expected_rgb, atol=1)
                self.assertGreater(center[0], center[1])
                self.assertGreater(center[1], center[2])

                # Auto preset on BSP38 equals explicit 'q2pro' and 'q2'
                np.testing.assert_array_equal(
                    np.asarray(render.render(bsp, (16, 0, 0), 180, 0, 90, 33, 33)), img
                )
                np.testing.assert_array_equal(
                    np.asarray(render.render(bsp, (16, 0, 0), 180, 0, 90, 33, 33, preset='q2')), img
                )

    def test_bsp38_four_light_styles_hue_preserving_clamp_and_bounds(self):
        # 4 styles summed at normal 'm' = 1.0
        s0 = np.full((3, 3, 3), [100, 40, 20], dtype=np.uint8)
        s1 = np.full((3, 3, 3), [80, 40, 20], dtype=np.uint8)
        s2 = np.full((3, 3, 3), [60, 20, 10], dtype=np.uint8)
        s3 = np.full((3, 3, 3), [60, 50, 25], dtype=np.uint8)
        # Total = [300, 150, 75] -> max=300 > 255 -> hue-preserving scale 255/300 -> [1.0, 0.5, 0.25]
        blob = np.frombuffer(s0.tobytes() + s1.tobytes() + s2.tobytes() + s3.tobytes(), dtype=np.uint8)
        decoded = render.build_q2_lightmap(blob, 0, 3, 3, (0, 1, 2, 3), modulate=1.0)
        np.testing.assert_allclose(decoded[1, 1], [1.0, 0.5, 0.25], atol=1e-9)

        # Single style modulated by 2.0 doubles dark luxels and hue-clamps bright ones
        one = np.frombuffer(np.array([[[60, 30, 15], [200, 100, 50]]], dtype=np.uint8).tobytes(), dtype=np.uint8)
        mod2 = render.build_q2_lightmap(one, 0, 2, 1, (0, 255, 255, 255), modulate=2.0)
        np.testing.assert_allclose(mod2[0, 0], [120 / 255, 60 / 255, 30 / 255], atol=1e-9)
        np.testing.assert_allclose(mod2[0, 1], [1.0, 0.5, 0.25], atol=1e-9)

        # Out-of-bounds byte offset raises ValueError
        with self.assertRaisesRegex(ValueError, 'exceed lighting lump'):
            render.build_q2_lightmap(blob, 3, 3, 3, (0, 1, 2, 3))

    def test_bsp38_lightmap_extents_follow_texinfo_shifts_and_scales(self):
        # Wall y=-16..16, z=-16..16; scale=(2, 1), shifts=(8, 4) -> ps in [-24, 40] -> ms=-2..3 (lw=6),
        # pt in [-12, 20] -> mt=-1..2 (lh=4) -> 6x4 = 24 RGB luxels = 72 bytes
        lm_rgb = np.full((4, 6, 3), [80, 120, 160], dtype=np.uint8)
        write_bsp38(self.path, lighting=lm_rgb.tobytes(), shifts=(8.0, 4.0), scales=(2.0, 1.0))
        write_q2_png(self.root / 'textures' / 'bktex' / 'stone.png', np.full((16, 16, 3), 120, dtype=np.uint8))
        bsp = render.BSP(self.path)
        ms, mt, lw, lh = render.face_lightmap_extents(bsp.face_vertices(bsp.faces[0]), bsp.texinfo[0])
        self.assertEqual((ms, mt, lw, lh), (-2, -1, 6, 4))
        img = self._render_wall(bsp)
        expected = np.clip(120.0 * (np.array([80.0, 120.0, 160.0]) / 255.0) * 2.0, 0, 255)
        np.testing.assert_allclose(img[16, 16], expected, atol=2)

    def test_face_lightmap_extents_rounds_16u_boundary_in_float32(self):
        # y in [-16, 16] with float32 scale=1/3 and shift=32/3:
        # At y=+16, float64 gives 16.000000476837158 (ceil(/16)=2 -> lw=3),
        # while float32 (matching light and Q2PRO) rounds cleanly to 16.0 (ceil=1 -> lw=2).
        lm_rgb = np.array([
            [[40, 80, 120], [40, 80, 120]],
            [[80, 160, 60], [80, 160, 60]],
            [[140, 60, 40], [140, 60, 40]],
        ], dtype=np.uint8)  # 2x3 = 18 bytes
        write_bsp38(self.path, lighting=lm_rgb.tobytes(), scales=(1.0 / 3.0, 1.0), shifts=(32.0 / 3.0, 0.0))
        write_q2_png(self.root / 'textures' / 'bktex' / 'stone.png', np.full((16, 16, 3), 100, dtype=np.uint8))
        bsp = render.BSP(self.path)
        ms, mt, lw, lh = render.face_lightmap_extents(bsp.face_vertices(bsp.faces[0]), bsp.texinfo[0])
        self.assertEqual((ms, mt, lw, lh), (0, -1, 2, 3))
        img = np.asarray(render.render(bsp, (16, 0, 0), 180, 0, 90, 33, 33, intensity=1.0))
        # Center hits z=0 (v=1, middle row [80, 160, 60]) without row shift or over-read
        np.testing.assert_allclose(img[16, 16], np.array([80.0, 160.0, 60.0]) * 100.0 / 255.0, atol=2)

    def test_bsp38_png_texture_lookup_paths_and_nonsquare_uv(self):
        # 1) ../textures/<name>.png layout (maps/test.bsp + textures/bktex/wall.png) with non-square 128x32 PNG
        mod_dir = self.root / 'mod'
        bsp_in_maps = mod_dir / 'maps' / 'room.bsp'
        write_bsp38(bsp_in_maps, texture='bktex/wall', lighting=bytes([128, 128, 128] * 9))
        striped = np.full((32, 128, 3), [40, 160, 80], dtype=np.uint8)
        striped[:, 64:, :] = [200, 60, 40]  # negative S wraps to 112..127 (right half), positive S hits 0..15 (left half)
        write_q2_png(mod_dir / 'textures' / 'bktex' / 'wall.png', striped)
        bsp = render.BSP(bsp_in_maps)
        self.assertEqual(bsp.missing_textures, set())
        self.assertEqual(bsp.tex[0][1].shape, (32, 128, 3))
        img_ns = np.asarray(render.render(bsp, (16, 0, 0), 180, 0, 90, 33, 33, intensity=1.0))
        # Facing -X (yaw=180), camera right is +Y: x=8 (y < 0, S < 0) wraps to 112..127 (red); x=24 (y > 0, S > 0) hits 0..15 (green)
        np.testing.assert_allclose(img_ns[16, 8], np.array([200, 60, 40]) * 128 / 255, atol=2)
        np.testing.assert_allclose(img_ns[16, 24], np.array([40, 160, 80]) * 128 / 255, atol=2)

        # 2) Flat PNG next to BSP and explicit --texdir override
        flat_dir = self.root / 'flat'
        flat_bsp = write_bsp38(flat_dir / 'flat.bsp', texture='bktex/flatwall', lighting=bytes([128, 128, 128] * 9))
        write_q2_png(flat_dir / 'flatwall.png', np.full((16, 16, 3), [180, 40, 60], dtype=np.uint8))
        fb = render.BSP(flat_bsp)
        self.assertEqual(fb.missing_textures, set())
        self.assertGreater(self._render_wall(fb)[16, 16, 0], 120)

        override_dir = self.root / 'override_tex'
        write_q2_png(override_dir / 'textures' / 'bktex' / 'flatwall.png', np.full((16, 16, 3), [20, 210, 40], dtype=np.uint8))
        fb_ov = render.BSP(flat_bsp, tex_dirs=[override_dir])
        ov_px = self._render_wall(fb_ov)[16, 16]
        self.assertGreater(ov_px[1], ov_px[0] * 3)

        # 3) Output-directory fallback via CLI render.main
        iso_bsp = write_bsp38(self.root / 'iso_bsp' / 'map.bsp', texture='bktex/outtex', lighting=bytes([128, 128, 128] * 9))
        out_dir = self.root / 'out_dir'
        write_q2_png(out_dir / 'textures' / 'bktex' / 'outtex.png', np.full((16, 16, 3), [30, 50, 200], dtype=np.uint8))
        out_png = out_dir / 'view.png'
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            render.main([str(iso_bsp), str(out_png), '16', '0', '0', '180', '0', '90',
                         '--width', '32', '--height', '32', '--preset', 'q2pro', '--strict-cameras'])
        self.assertIn('BSP38 RGB; preset=q2pro', stdout.getvalue())
        with Image.open(out_png) as im:
            center = np.asarray(im)[16, 16]
            self.assertGreater(center[2], center[0] * 3)

        # 4) Dotted texture names append .png instead of replacing the suffix (rock1.5 -> rock1.5.png)
        dot_dir = self.root / 'dot_tex'
        dot_bsp = write_bsp38(dot_dir / 'dot.bsp', texture='bktex/rock1.5', lighting=bytes([128, 128, 128] * 9))
        write_q2_png(dot_dir / 'textures' / 'bktex' / 'rock1.png', np.full((16, 16, 3), [220, 20, 20], dtype=np.uint8))
        write_q2_png(dot_dir / 'textures' / 'bktex' / 'rock1.5.png', np.full((16, 16, 3), [20, 200, 40], dtype=np.uint8))
        db = render.BSP(dot_bsp)
        self.assertEqual(db.missing_textures, set())
        dpx = self._render_wall(db, intensity=1.0)[16, 16]
        np.testing.assert_allclose(dpx, np.array([20, 200, 40]) * 128 / 255, atol=2)

        # 5) Missing PNG warns, falls back to neutral 128 gray, and records name in missing_textures
        miss_bsp = write_bsp38(self.root / 'miss.bsp', texture='bktex/does_not_exist', lighting=bytes([128, 128, 128] * 9))
        with self.assertWarnsRegex(UserWarning, r'1 PNG texture\(s\) not found, drawn grey: bktex/does_not_exist$'):
            mb = render.BSP(miss_bsp)
        self.assertIn('bktex/does_not_exist', mb.missing_textures)
        mpx = self._render_wall(mb, intensity=1.0)[16, 16]
        np.testing.assert_allclose(mpx, [64, 64, 64], atol=2)

        # More than 5 missing PNGs truncates the warning list with ", ..."
        many_lumps = [b''] * 19
        many_lumps[0] = b'{"classname" "worldspawn"}\0'
        many_lumps[1] = struct.pack('<4fi', 1.0, 0.0, 0.0, 0.0, 0)
        many_lumps[5] = b''.join(
            struct.pack('<8fii32si', 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0, 0,
                        f'bktex/m{i}'.encode('latin1').ljust(32, b'\0'), -1)
            for i in range(6)
        )
        many_bsp = self.root / 'many_miss.bsp'
        many_bsp.write_bytes(_pack_bsp38(many_lumps))
        with self.assertWarnsRegex(
            UserWarning,
            r'6 PNG texture\(s\) not found, drawn grey: bktex/m0, bktex/m1, bktex/m2, bktex/m3, bktex/m4, \.\.\.$',
        ):
            self.assertEqual(len(render.BSP(many_bsp).missing_textures), 6)

    def test_bsp38_surf_sky_nodraw_and_warp_flags(self):
        # 1) SURF_SKY without PNG draws blue sky gradient without a missing-texture warning
        write_bsp38(self.path, texture='bktex/missing_sky', tex_flags=render.Q2_SURF_SKY, lighting=bytes(27))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            sky_bsp = render.BSP(self.path)
        self.assertEqual(caught, [])
        self.assertEqual(sky_bsp.missing_textures, set())
        img, meta = render.render(sky_bsp, (16, 0, 0), 180, 0, 90, 32, 32, return_meta=True)
        center = np.asarray(img)[16, 16]
        self.assertTrue(meta['sky_mask'][16, 16])
        self.assertFalse(meta['floor_mask'][16, 16])
        self.assertGreater(center[2], center[1])
        self.assertGreater(center[1], center[0])

        # 2) SURF_SKY with PNG draws PNG unlit (bypasses dark lightmap and 2x intensity)
        write_q2_png(self.root / 'textures' / 'bktex' / 'sky_bk.png', np.full((16, 16, 3), [35, 55, 110], dtype=np.uint8))
        write_bsp38(self.path, texture='bktex/sky_bk', tex_flags=render.Q2_SURF_SKY | render.Q2_SURF_NODRAW, lighting=bytes(27))
        img_png, meta_png = render.render(render.BSP(self.path), (16, 0, 0), 180, 0, 90, 32, 32, return_meta=True)
        np.testing.assert_array_equal(np.asarray(img_png)[16, 16], [35, 55, 110])
        self.assertTrue(meta_png['sky_mask'][16, 16])

        # 3) Texture named sky_* WITHOUT SURF_SKY is NOT treated as sky in Q2
        write_q2_png(self.root / 'textures' / 'sky_wall.png', np.full((16, 16, 3), [80, 120, 200], dtype=np.uint8))
        write_bsp38(self.path, texture='sky_wall', tex_flags=0, lighting=bytes(27))
        img_not_sky, meta_not_sky = render.render(render.BSP(self.path), (16, 0, 0), 180, 0, 90, 32, 32, return_meta=True)
        self.assertFalse(meta_not_sky['sky_mask'].any())
        self.assertEqual(np.asarray(img_not_sky)[16, 16].max(), 0)

        # 4) SURF_NODRAW / SURF_SKIP / SURF_HINT faces are hidden from render and near-clip camera check
        for hidden_flag in (render.Q2_SURF_NODRAW, render.Q2_SURF_SKIP, render.Q2_SURF_HINT):
            with self.subTest(flag=hex(hidden_flag)):
                write_bsp38(self.path, texture='bktex/bk_clip', tex_flags=hidden_flag, lighting=bytes([200] * 27))
                bsp_h = render.BSP(self.path)
                self.assertEqual(bsp_h.hidden, {0})
                self.assertEqual(self._render_wall(bsp_h).max(), 0)
                self.assertEqual(render.check_camera(bsp_h, (1, 0, 0), 180, 0), [])

        # 5) SURF_WARP draws unlit and populates liquid_mask; opaque lava receives Q2PRO intensity (surf.c:566)
        write_q2_png(self.root / 'textures' / 'bktex' / 'water_bk.png', np.full((16, 16, 3), [40, 70, 100], dtype=np.uint8))
        write_bsp38(self.path, texture='bktex/water_bk', tex_flags=render.Q2_SURF_WARP, lighting=bytes(27))
        img_w, meta_w = render.render(render.BSP(self.path), (16, 0, 0), 180, 0, 90, 32, 32, return_meta=True)
        np.testing.assert_array_equal(np.asarray(img_w)[16, 16], [40, 70, 100])
        self.assertTrue(meta_w['liquid_mask'][16, 16])

        write_q2_png(self.root / 'textures' / 'bktex' / 'lava_bk.png', np.full((16, 16, 3), [100, 40, 20], dtype=np.uint8))
        write_bsp38(self.path, texture='bktex/lava_bk', tex_flags=render.Q2_SURF_WARP, lighting=bytes(27))
        img_lava, meta_lava = render.render(render.BSP(self.path), (16, 0, 0), 180, 0, 90, 32, 32, return_meta=True)
        np.testing.assert_array_equal(np.asarray(img_lava)[16, 16], [200, 80, 40])
        self.assertTrue(meta_lava['liquid_mask'][16, 16])

        for trans_flag in (render.Q2_SURF_TRANS33, render.Q2_SURF_TRANS66):
            with self.subTest(trans_flag=hex(trans_flag)):
                write_bsp38(self.path, texture='bktex/lava_bk', tex_flags=render.Q2_SURF_WARP | trans_flag, lighting=bytes(27))
                img_tl = self._render_wall(render.BSP(self.path))
                np.testing.assert_array_equal(img_tl[16, 16], [100, 40, 20])

    def test_bsp38_controls_and_presets(self):
        write_q2_png(self.root / 'textures' / 'bktex' / 'stone.png', np.full((16, 16, 3), 100, dtype=np.uint8))
        write_bsp38(self.path, lighting=bytes([64, 32, 16] * 9))
        bsp = render.BSP(self.path)
        raw = self._render_wall(bsp, preset='q2pro')
        # Gamma & contrast apply once after lighting
        corrected = self._render_wall(bsp, preset='q2pro', gamma=0.5, contrast=1.2)
        expected = 255.0 * np.sqrt(np.clip(raw.astype(float) / 255.0 * 1.2, 0.0, 1.0))
        np.testing.assert_allclose(corrected, expected, atol=3)
        # Modulate scales lightmap proportionally before clipping
        mod2 = self._render_wall(bsp, preset='q2pro', modulate=2.0)
        np.testing.assert_allclose(mod2[16, 16], raw[16, 16] * 2.0, atol=3)
        # Bright luxel at --modulate 2 keeps brightening in the shader (gl_shaders 1, shader.c:580)
        # instead of clamping early to [255, 127.5, 63.75] inside the lightmap
        bright_bsp = self.root / 'bright_mod.bsp'
        write_bsp38(bright_bsp, lighting=bytes([200, 100, 50] * 9))
        bb = render.BSP(bright_bsp)
        mod2_i1 = self._render_wall(bb, preset='q2pro', modulate=2.0, intensity=1.0)
        np.testing.assert_allclose(mod2_i1[16, 16], 100.0 * np.array([200.0, 100.0, 50.0]) / 255.0 * 2.0, atol=2)
        mod2_i2 = self._render_wall(bb, preset='q2pro', modulate=2.0)
        np.testing.assert_allclose(mod2_i2[16, 16], np.clip(100.0 * np.array([200.0, 100.0, 50.0]) / 255.0 * 4.0, 0, 255), atol=2)
        # Diagnostics keep lightmap_lum on the documented 0..255 scale even when --modulate > 1
        # pushes post-filter shade above 1.0, without changing the rendered image
        mod3_img, mod3_meta = render.render(
            bb, (16, 0, 0), 180, 0, 90, 33, 33,
            preset='q2pro', modulate=3.0, intensity=1.0, return_meta=True,
        )
        np.testing.assert_allclose(
            np.asarray(mod3_img)[16, 16],
            np.clip(100.0 * np.array([200.0, 100.0, 50.0]) / 255.0 * 3.0, 0, 255),
            atol=2,
        )
        hit_lm = mod3_meta['lightmap_lum'][mod3_meta['hit_mask']]
        self.assertGreater(hit_lm.size, 0)
        self.assertLessEqual(float(hit_lm.max()), 255.0)
        self.assertEqual(float(mod3_meta['lightmap_lum'][16, 16]), 255.0)
        mod3_stats = render.brightness_stats(mod3_img, **mod3_meta)
        self.assertEqual(mod3_stats['lm_mean'], 255.0)
        self.assertEqual(mod3_stats['lm_p90'], 255.0)
        self.assertIn('flat', mod3_stats['flags'])
        self.assertIn('washed-out', mod3_stats['flags'])
        # Intensity=1 gives half of Q2PRO default intensity=2
        int1 = self._render_wall(bsp, preset='q2pro', intensity=1.0)
        np.testing.assert_allclose(int1[16, 16], raw[16, 16] / 2.0, atol=2)
        # Unlit BSP38 (no light lump) still applies Q2PRO intensity on opaque faces (surf.c:562)
        unlit_bsp = self.root / 'unlit.bsp'
        write_bsp38(unlit_bsp, lighting=b'', light_offset=-1)
        ub = render.BSP(unlit_bsp)
        self.assertEqual(ub.lighting, 'BSP38 unlit')
        np.testing.assert_array_equal(self._render_wall(ub, preset='q2pro')[16, 16], [200, 200, 200])
        np.testing.assert_array_equal(self._render_wall(ub, preset='q2pro', intensity=1.0)[16, 16], [100, 100, 100])
        # Named ezquake preset works on Q2 and unknown presets raise ValueError
        ez = self._render_wall(bsp, preset='ezquake')
        self.assertGreater(ez[16, 16, 0], 0)
        with self.assertRaisesRegex(ValueError, 'unknown render preset'):
            self._render_wall(bsp, preset='invalid_preset')

    def test_bsp38_camera_contents_and_trigger_submodel(self):
        write_q2_png(self.root / 'textures' / 'bktex' / 'stone.png', np.full((16, 16, 3), 100, dtype=np.uint8))
        # CONTENTS_SOLID and CONTENTS_SOLID|MIST are unsafe
        for solid_bits in (1, 0x41, 0x8000001):
            with self.subTest(solid_bits=hex(solid_bits)):
                write_bsp38(self.path, back_contents=solid_bits)
                bsp = render.BSP(self.path)
                self.assertEqual(render.check_camera(bsp, (16, 0, 0), 180, 0), [])
                self.assertTrue(any('inside solid' in issue for issue in render.check_camera(bsp, (-4, 0, 0), 0, 0)))

        # Air, MIST|DETAIL, water, slime, lava, playerclip are allowed for cameras
        for non_solid in (0, 0x8000040, 0x20, 0x10, 0x8, 0x10000):
            with self.subTest(non_solid=hex(non_solid)):
                write_bsp38(self.path, back_contents=non_solid)
                self.assertEqual(render.check_camera(render.BSP(self.path), (-4, 0, 0), 0, 0), [])

        # Trigger brush submodel is hidden from both render and check_camera
        write_bsp38(self.path, hidden=True)
        bsp_t = render.BSP(self.path)
        self.assertEqual(render.check_camera(bsp_t, (-4, 0, 0), 0, 0), [])
        self.assertEqual(self._render_wall(bsp_t).max(), 0)

    def test_bsp38_contrast_floor_shadow_diagnostics_and_before_after_sheet(self):
        # 2-face BSP38 builder: vertical bright wall (x=0) + horizontal floor (z=-16)
        def write_room_bsp38(out_path, wall_rgb, floor_rgb):
            lumps = [b''] * 19
            lumps[0] = b'{"classname" "worldspawn"}\0'
            lumps[1] = struct.pack('<4fi', 1.0, 0.0, 0.0, 0.0, 0) + struct.pack('<4fi', 0.0, 0.0, 1.0, -16.0, 2)
            verts = [
                (0.0, -32.0, -16.0), (0.0, 32.0, -16.0), (0.0, 32.0, 32.0), (0.0, -32.0, 32.0),
                (0.0, -32.0, -16.0), (64.0, -32.0, -16.0), (64.0, 32.0, -16.0), (0.0, 32.0, -16.0),
            ]
            lumps[2] = b''.join(struct.pack('<3f', *v) for v in verts)
            lumps[4] = struct.pack('<i2i6h2H', 0, -2, -1, -64, -64, -64, 64, 64, 64, 0, 2)
            wall_tex = b'bktex/wall'.ljust(32, b'\0')
            flr_tex = b'bktex/floor'.ljust(32, b'\0')
            lumps[5] = (
                struct.pack('<8fii32si', 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0, 0, wall_tex, -1)
                + struct.pack('<8fii32si', 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0, 0, flr_tex, -1)
            )
            # Wall: 5x4 = 20 RGB luxels (60 bytes); Floor: 5x5 = 25 RGB luxels (75 bytes)
            lumps[6] = (
                struct.pack('<HhihH4Bi', 0, 0, 0, 4, 0, 0, 255, 255, 255, 0)
                + struct.pack('<HhihH4Bi', 1, 0, 4, 4, 1, 0, 255, 255, 255, 60)
            )
            lumps[7] = bytes(list(wall_rgb) * 20 + list(floor_rgb) * 25)
            lumps[8] = b''.join(
                struct.pack('<ihh6h4H', c, 0, 0, -64, -64, -64, 64, 64, 64, 0, 0, 0, 0)
                for c in (1, 0)
            )
            edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4)]
            lumps[11] = b''.join(struct.pack('<HH', a, b) for a, b in edges)
            lumps[12] = struct.pack('<8i', *range(8))
            lumps[13] = struct.pack('<9f3i', -64.0, -64.0, -64.0, 64.0, 64.0, 64.0, 0.0, 0.0, 0.0, 0, 0, 2)
            Path(out_path).write_bytes(_pack_bsp38(lumps))
            return Path(out_path)

        sheet_dir = self.root / 'sheet_out'
        # Place PNGs in the output directory to also exercise output-dir texture lookup in view_sheet
        write_q2_png(sheet_dir / 'textures' / 'bktex' / 'wall.png', np.full((16, 16, 3), 120, dtype=np.uint8))
        write_q2_png(sheet_dir / 'textures' / 'bktex' / 'floor.png', np.full((16, 16, 3), 110, dtype=np.uint8))

        bsp_dir = self.root / 'builds'
        bsp_dir.mkdir()
        b1 = write_room_bsp38(bsp_dir / 'q2room_b1.bsp', wall_rgb=(160, 140, 120), floor_rgb=(0, 0, 0))
        b2 = write_room_bsp38(bsp_dir / 'q2room_b2.bsp', wall_rgb=(160, 140, 120), floor_rgb=(70, 75, 80))

        # Shadow-floor diagnostic on b1 (invariant to gamma/contrast)
        img1, meta1 = render.render(render.BSP(b1, fallback_tex_dirs=[sheet_dir]),
                                    (32, 0, 8), 180, 20, 90, 48, 36, return_meta=True)
        stats1 = render.brightness_stats(img1, **meta1)
        self.assertGreater(meta1['floor_mask'].mean(), 0.2)
        self.assertIn('shadow-floor', stats1['flags'])
        self.assertEqual(stats1['floor_lm_p05'], 0.0)
        img1_g, meta1_g = render.render(render.BSP(b1, fallback_tex_dirs=[sheet_dir]),
                                        (32, 0, 8), 180, 20, 90, 48, 36,
                                        gamma=0.5, contrast=1.2, return_meta=True)
        stats1_g = render.brightness_stats(img1_g, **meta1_g)
        self.assertEqual(stats1_g['floor_lm_p05'], stats1['floor_lm_p05'])
        self.assertEqual(stats1_g['lm_range'], stats1['lm_range'])
        self.assertEqual(stats1_g['flags'], stats1['flags'])

        # Before/after view_sheet CLI with --previous, --preset q2pro, --strict-cameras, --report
        out_sheet = sheet_dir / 'compare.png'
        out_report = sheet_dir / 'compare.json'
        cams = [('room', (32, 0, 8), 180, 20)]
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            view_sheet.main(cams, [
                str(b2), str(out_sheet), '--previous', '--preset', 'q2pro',
                '--width', '48', '--height', '36', '--fov', '90',
                '--strict-cameras', '--report', str(out_report),
            ])
        text = stdout.getvalue()
        self.assertIn('q2room_b1.bsp', text)
        self.assertIn('q2room_b2.bsp', text)
        self.assertIn('BSP38 RGB', text)
        rep = json.loads(out_report.read_text(encoding='utf-8'))
        self.assertEqual(rep['builds'], [str(b1), str(b2)])
        self.assertLess(rep['means'][0][0], rep['means'][1][0])
        self.assertIn('shadow-floor', rep['brightness'][0][0]['flags'])
        self.assertNotIn('shadow-floor', rep['brightness'][1][0]['flags'])
        self.assertGreater(rep['summary'][1]['floor_lm_p05_min'], 50.0)
        with Image.open(out_sheet) as sheet_img:
            self.assertEqual(sheet_img.size, (96, 130))

    def test_bsp38_skybox_cubemap_projection_and_fallbacks(self):
        # Smooth directional sky encoding world (dx, dy, dz) uniquely in RGB so any
        # face swap, rotation, or axis flip produces a large measurable error.
        def sample_sky(dx, dy, dz):
            r = np.clip(np.rint(128.0 + 100.0 * dx), 0, 255)
            g = np.clip(np.rint(128.0 + 100.0 * dy), 0, 255)
            b = np.clip(np.rint(128.0 + 100.0 * dz), 0, 255)
            return np.stack([r, g, b], axis=-1).astype(np.uint8)

        # Build an enclosed 6-face SURF_SKY cube room ([-64, 64]^3, inward-facing planes)
        # with an air leaf at the origin so cameras can inspect all 6 faces, edges, and corners.
        def write_sky_cube_bsp38(out_path, *, sky='custom_', texture='bktex/sky_bk'):
            lumps = [b''] * 19
            sky_kv = f' "sky" "{sky}"' if sky else ''
            lumps[0] = f'{{"classname" "worldspawn"{sky_kv}}}\0'.encode('latin1')
            # 6 inward-facing planes: +X wall (n=-X, d=-64), -X wall (n=+X, d=-64), etc.
            plane_specs = [
                (-1.0, 0.0, 0.0, -64.0, 0),  # +X wall -> rt
                (1.0, 0.0, 0.0, -64.0, 0),   # -X wall -> lf
                (0.0, -1.0, 0.0, -64.0, 1),  # +Y wall -> bk
                (0.0, 1.0, 0.0, -64.0, 1),   # -Y wall -> ft
                (0.0, 0.0, -1.0, -64.0, 2),  # +Z ceil -> up
                (0.0, 0.0, 1.0, -64.0, 2),   # -Z floor -> dn
            ]
            lumps[1] = b''.join(struct.pack('<4fi', *p) for p in plane_specs)
            s = 64.0
            face_quads = [
                [(s, -s, -s), (s, s, -s), (s, s, s), (s, -s, s)],      # +X
                [(-s, s, -s), (-s, -s, -s), (-s, -s, s), (-s, s, s)],  # -X
                [(-s, s, -s), (s, s, -s), (s, s, s), (-s, s, s)],      # +Y
                [(s, -s, -s), (-s, -s, -s), (-s, -s, s), (s, -s, s)],  # -Y
                [(-s, -s, s), (s, -s, s), (s, s, s), (-s, s, s)],      # +Z
                [(-s, s, -s), (s, s, -s), (s, -s, -s), (-s, -s, -s)],  # -Z
            ]
            verts = [v for quad in face_quads for v in quad]
            lumps[2] = b''.join(struct.pack('<3f', *v) for v in verts)
            # Single air leaf (-1 -> leaf 0) as headnode so every point inside is air
            lumps[4] = b''
            tex_bytes = texture.encode('latin1')[:31].ljust(32, b'\0')
            lumps[5] = struct.pack(
                '<8fii32si',
                1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                render.Q2_SURF_SKY, 0, tex_bytes, -1,
            )
            lumps[6] = b''.join(
                struct.pack('<HhihH4Bi', pi, 0, pi * 4, 4, 0, 255, 255, 255, 255, -1)
                for pi in range(6)
            )
            lumps[7] = b''
            lumps[8] = struct.pack('<ihh6h4H', 0, 0, 0, -64, -64, -64, 64, 64, 64, 0, 0, 0, 0)
            edges = []
            for fi in range(6):
                base = fi * 4
                edges.extend([(base + i, base + (i + 1) % 4) for i in range(4)])
            lumps[11] = b''.join(struct.pack('<HH', a, b) for a, b in edges)
            lumps[12] = struct.pack(f'<{len(edges)}i', *range(len(edges)))
            lumps[13] = struct.pack('<9f3i', -64.0, -64.0, -64.0, 64.0, 64.0, 64.0, 0.0, 0.0, 0.0, -1, 0, 6)
            p = Path(out_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(_pack_bsp38(lumps))
            return p

        # 1) Save a seamless TGA skybox in mod/env/ and compile a BSP under mod/maps/
        #    alongside a bright-magenta 2D SURF_SKY PNG (which the cubemap must override).
        mod_dir = self.root / 'skymod'
        env_dir = mod_dir / 'env'
        q2tex.save_q2_skybox(env_dir, 'custom_', sample_sky, size=64, fmt='tga')
        write_q2_png(mod_dir / 'textures' / 'bktex' / 'sky_bk.png', np.full((16, 16, 3), [255, 0, 255], dtype=np.uint8))
        cube_bsp_path = write_sky_cube_bsp38(mod_dir / 'maps' / 'skyroom.bsp', sky='custom_')

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            cube_bsp = render.BSP(cube_bsp_path)
        self.assertEqual(caught, [])
        self.assertEqual(cube_bsp.sky_name, 'custom_')
        self.assertIsNotNone(cube_bsp.skybox)
        self.assertEqual(set(cube_bsp.skybox.keys()), set(q2tex.Q2_SKY_FACES))

        # Running from inside maps/ with a bare relative filename must still resolve
        # ../env/ skyboxes and ../textures/ wall PNGs (abspath parent-dir fix).
        rel_wall_path = write_bsp38(
            mod_dir / 'maps' / 'relwall.bsp',
            texture='bktex/sky_bk',
            lighting=bytes([128, 128, 128] * 9),
        )
        orig_cwd = os.getcwd()
        try:
            os.chdir(mod_dir / 'maps')
            with warnings.catch_warnings(record=True) as caught_rel:
                warnings.simplefilter('always')
                rel_sky_bsp = render.BSP(cube_bsp_path.name)
                rel_wall_bsp = render.BSP(rel_wall_path.name)
        finally:
            os.chdir(orig_cwd)
        self.assertEqual(caught_rel, [])
        self.assertIsNotNone(rel_sky_bsp.skybox)
        self.assertEqual(set(rel_sky_bsp.skybox.keys()), set(q2tex.Q2_SKY_FACES))
        self.assertEqual(rel_wall_bsp.missing_textures, set())
        rel_wall_px = self._render_wall(rel_wall_bsp, intensity=1.0)[16, 16]
        np.testing.assert_allclose(rel_wall_px, np.array([255, 0, 255]) * 128 / 255, atol=2)

        # 2) Verify all 6 cardinal directions, cube-edge straddles, and a 3-face corner render
        #    matching exact directional sky colours with zero cube-edge seams.
        W, H, fov = 48, 36, 90.0
        f = (W / 2) / np.tan(np.radians(fov) / 2)
        px, py = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
        dx_scr = (px - W / 2) / f
        dy_scr = -(py - H / 2) / f
        views = [
            ('rt (+X)', 0.0, 0.0),
            ('bk (+Y)', 90.0, 0.0),
            ('lf (-X)', 180.0, 0.0),
            ('ft (-Y)', -90.0, 0.0),
            ('up (+Z)', 0.0, -90.0),
            ('dn (-Z)', 0.0, 90.0),
            ('rt-up edge', 0.0, -45.0),
            ('rt-bk-up corner', 45.0, -35.264),
            ('lf-ft-dn corner', -135.0, 35.264),
        ]
        for label, yaw, pitch in views:
            with self.subTest(view=label):
                img, meta = render.render(
                    cube_bsp, (0.0, 0.0, 0.0), yaw, pitch, fov, W, H,
                    preset='q2pro', camera_check='error', return_meta=True,
                )
                arr = np.asarray(img, dtype=np.float64)
                fwd, right, up = render.camera_basis(yaw, pitch)
                rays = fwd[None, None, :] + dx_scr[..., None] * right[None, None, :] + dy_scr[..., None] * up[None, None, :]
                unit = rays / np.linalg.norm(rays, axis=2, keepdims=True)
                expected = sample_sky(unit[..., 0], unit[..., 1], unit[..., 2]).astype(np.float64)
                max_err = float(np.abs(arr - expected).max())
                self.assertLessEqual(max_err, 3.0, f'{label}: max RGB error {max_err}')
                self.assertTrue(meta['sky_mask'].all())
                self.assertFalse(meta['floor_mask'].any())

        # Check adjacent-pixel smoothness directly across the rt-up seam (horizontal mid-row)
        seam_img = np.asarray(
            render.render(cube_bsp, (0.0, 0.0, 0.0), 0.0, -45.0, 90.0, 64, 64, preset='q2pro', camera_check='off'),
            dtype=np.float64,
        )
        row_jump = float(np.abs(seam_img[31, :, :] - seam_img[32, :, :]).max())
        self.assertLess(row_jump, 5.0)

        # Rotating `up` by 90 degrees breaks seam continuity visibly in render()
        bad_skybox = dict(cube_bsp.skybox)
        bad_skybox['up'] = np.rot90(bad_skybox['up'], k=1)
        bad_bsp = render.BSP(cube_bsp_path)
        bad_bsp.skybox = bad_skybox
        bad_seam_img = np.asarray(
            render.render(bad_bsp, (0.0, 0.0, 0.0), 0.0, -45.0, 90.0, 64, 64, preset='q2pro', camera_check='off'),
            dtype=np.float64,
        )
        self.assertGreater(float(np.abs(bad_seam_img[31, :, :] - bad_seam_img[32, :, :]).max()), 40.0)

        # 3) views.py / view_sheet.make_sheet(--preset q2pro) projects the cubemap onto SURF_SKY
        sheet_png = self.root / 'sky_sheet.png'
        cams = [('rt-bk-up corner', (0.0, 0.0, 0.0), 45.0, -35.264)]
        with contextlib.redirect_stdout(io.StringIO()):
            view_sheet.make_sheet(
                cube_bsp_path, sheet_png, cams,
                width=48, height=36, fov=90.0, preset='q2pro', strict=True,
            )
        with Image.open(sheet_png) as sim:
            # First tile sits at left=0, top=header(52)+label(42)=94
            tile = np.asarray(sim.crop((0, 94, 48, 94 + 36)), dtype=np.float64)
        fwd, right, up = render.camera_basis(45.0, -35.264)
        rays = fwd[None, None, :] + dx_scr[..., None] * right[None, None, :] + dy_scr[..., None] * up[None, None, :]
        unit = rays / np.linalg.norm(rays, axis=2, keepdims=True)
        expected_tile = sample_sky(unit[..., 0], unit[..., 1], unit[..., 2]).astype(np.float64)
        self.assertLessEqual(float(np.abs(tile - expected_tile).max()), 3.0)

        # 4) Stock / absent skybox (e.g. unit1_) falls back silently to 2D SURF_SKY PNG, then gradient
        stock_bsp_path = write_sky_cube_bsp38(mod_dir / 'maps' / 'stock_sky.bsp', sky='unit1_')
        with patch.dict('os.environ', {'Q2_PATH': ''}):
            with warnings.catch_warnings(record=True) as caught_stock:
                warnings.simplefilter('always')
                stock_bsp = render.BSP(stock_bsp_path)
            self.assertEqual(caught_stock, [])
            self.assertIsNone(stock_bsp.skybox)
            stock_img = np.asarray(render.render(stock_bsp, (0.0, 0.0, 0.0), 0.0, 0.0, 90.0, 32, 32, camera_check='off'))
            np.testing.assert_array_equal(stock_img[16, 16], [255, 0, 255])

            # Without any 2D SURF_SKY PNG either, falls back cleanly to blue sky gradient
            grad_dir = self.root / 'grad_only'
            grad_bsp_path = write_sky_cube_bsp38(grad_dir / 'grad.bsp', sky='unit1_', texture='bktex/missing_sky')
            grad_bsp = render.BSP(grad_bsp_path)
            self.assertIsNone(grad_bsp.skybox)
            grad_img = np.asarray(render.render(grad_bsp, (0.0, 0.0, 0.0), 0.0, 0.0, 90.0, 32, 32, camera_check='off'))
            self.assertGreater(grad_img[16, 16, 2], grad_img[16, 16, 0])

        # 5) PNG and PCX formats, TGA-over-PNG extension priority, Q2_PATH & --texdir resolution
        png_root = self.root / 'png_sky'
        q2tex.save_q2_skybox(png_root / 'env', 'pngsky_', sample_sky, size=32, fmt='png')
        iso_bsp = write_sky_cube_bsp38(self.root / 'iso_sky' / 'map.bsp', sky='pngsky_')
        with patch.dict('os.environ', {'Q2_PATH': str(png_root)}):
            env_bsp = render.BSP(iso_bsp)
        self.assertIsNotNone(env_bsp.skybox)
        env_img = np.asarray(render.render(env_bsp, (0.0, 0.0, 0.0), 0.0, 0.0, 90.0, 33, 33, camera_check='off'))
        # Center looks along +X -> sample_sky(1, 0, 0) = (228, 128, 128)
        np.testing.assert_allclose(env_img[16, 16], [228, 128, 128], atol=3)

        # PCX skybox + TGA overriding PCX when both exist in --texdir
        pcx_root = self.root / 'pcx_sky'
        (pcx_root / 'env').mkdir(parents=True)
        for face in q2tex.Q2_SKY_FACES:
            im = Image.fromarray(
                np.full((16, 16, 3), [60, 140, 210], dtype=np.uint8), mode='RGB'
            ).convert('P', palette=Image.Palette.ADAPTIVE, dither=Image.Dither.NONE)
            im.save(pcx_root / 'env' / f'pcxsky_{face}.pcx', format='PCX')
        # Add a higher-priority TGA for rt only with a distinct colour (and uppercase extension)
        Image.fromarray(np.full((16, 16, 3), [210, 90, 40], dtype=np.uint8), mode='RGB').save(
            pcx_root / 'env' / 'PCXSKY_RT.TGA', format='TGA'
        )
        pcx_bsp_path = write_sky_cube_bsp38(self.root / 'iso_sky' / 'pcx.bsp', sky='pcxsky_')
        pcx_bsp = render.BSP(pcx_bsp_path, tex_dirs=[pcx_root / 'env'])
        self.assertIsNotNone(pcx_bsp.skybox)
        rt_px = np.asarray(render.render(pcx_bsp, (0.0, 0.0, 0.0), 0.0, 0.0, 90.0, 33, 33, camera_check='off'))[16, 16]
        bk_px = np.asarray(render.render(pcx_bsp, (0.0, 0.0, 0.0), 90.0, 0.0, 90.0, 33, 33, camera_check='off'))[16, 16]
        np.testing.assert_allclose(rt_px, [210, 90, 40], atol=2)
        np.testing.assert_allclose(bk_px, [60, 140, 210], atol=2)

        # 6) Partial skybox (missing `up`) warns, projects remaining 5 faces, and falls back to 2D PNG on `up`
        part_root = self.root / 'partial_sky'
        q2tex.save_q2_skybox(part_root / 'env', 'part_', sample_sky, size=32, fmt='tga')
        (part_root / 'env' / 'part_up.tga').unlink()
        write_q2_png(part_root / 'textures' / 'bktex' / 'sky_bk.png', np.full((16, 16, 3), [20, 220, 60], dtype=np.uint8))
        part_bsp_path = write_sky_cube_bsp38(part_root / 'part.bsp', sky='part_')
        with self.assertWarnsRegex(UserWarning, r"missing face\(s\): up"):
            part_bsp = render.BSP(part_bsp_path)
        self.assertEqual(set(part_bsp.skybox.keys()), set(q2tex.Q2_SKY_FACES) - {'up'})
        # Looking +X hits loaded `rt` cubemap face
        part_rt = np.asarray(render.render(part_bsp, (0.0, 0.0, 0.0), 0.0, 0.0, 90.0, 33, 33, camera_check='off'))[16, 16]
        np.testing.assert_allclose(part_rt, [228, 128, 128], atol=3)
        # Looking straight up (+Z) hits missing `up` face -> falls back to 2D green PNG
        part_up = np.asarray(render.render(part_bsp, (0.0, 0.0, 0.0), 0.0, -90.0, 90.0, 33, 33, camera_check='off'))[16, 16]
        np.testing.assert_array_equal(part_up, [20, 220, 60])

        # Partial skybox WITHOUT any 2D SURF_SKY PNG falls back to the blue sky gradient
        # on missing faces while still projecting loaded cubemap faces
        part_grad_root = self.root / 'partial_sky_grad'
        q2tex.save_q2_skybox(part_grad_root / 'env', 'partg_', sample_sky, size=32, fmt='tga')
        (part_grad_root / 'env' / 'partg_up.tga').unlink()
        (part_grad_root / 'env' / 'partg_lf.tga').unlink()
        part_grad_bsp_path = write_sky_cube_bsp38(
            part_grad_root / 'partg.bsp', sky='partg_', texture='bktex/missing_sky',
        )
        with self.assertWarnsRegex(UserWarning, r"missing face\(s\): lf, up|missing face\(s\): up, lf"):
            part_grad_bsp = render.BSP(part_grad_bsp_path)
        self.assertEqual(set(part_grad_bsp.skybox.keys()), set(q2tex.Q2_SKY_FACES) - {'lf', 'up'})
        # Loaded `rt` face (+X) still uses cubemap
        pg_rt = np.asarray(render.render(part_grad_bsp, (0.0, 0.0, 0.0), 0.0, 0.0, 90.0, 33, 33, camera_check='off'))[16, 16]
        np.testing.assert_allclose(pg_rt, [228, 128, 128], atol=3)
        # Missing `up` (+Z) -> Q2_SKY_ZENITH; missing `lf` (-X horizon) -> Q2_SKY_HORIZON
        pg_up = np.asarray(render.render(part_grad_bsp, (0.0, 0.0, 0.0), 0.0, -90.0, 90.0, 33, 33, camera_check='off'))[16, 16]
        pg_lf = np.asarray(render.render(part_grad_bsp, (0.0, 0.0, 0.0), 180.0, 0.0, 90.0, 33, 33, camera_check='off'))[16, 16]
        np.testing.assert_allclose(pg_up, render.Q2_SKY_ZENITH, atol=2)
        np.testing.assert_allclose(pg_lf, render.Q2_SKY_HORIZON, atol=2)

        # Corrupt face file warns and falls back cleanly without crashing
        (part_root / 'env' / 'part_up.tga').write_bytes(b'not a valid tga image')
        with self.assertWarnsRegex(UserWarning, r"cannot read Q2 skybox face 'up'"):
            corrupt_bsp = render.BSP(part_bsp_path)
        self.assertEqual(set(corrupt_bsp.skybox.keys()), set(q2tex.Q2_SKY_FACES) - {'up'})

        # Damaged PNGs that trigger Pillow ValueError (truncated pHYs), SyntaxError
        # (broken post-IDAT chunk), IndexError (empty post-IDAT iCCP chunk), or
        # DecompressionBombError (oversized 20000x20000 IHDR) warn and fall back
        # cleanly in both load_q2_skybox() and load_q2_png_texture().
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
        (part_root / 'env' / 'part_up.tga').unlink()
        bad_wall_root = self.root / 'damaged_wall_png'
        bad_wall_bsp_path = write_bsp38(
            bad_wall_root / 'wall.bsp',
            texture='bktex/damaged',
            lighting=bytes([128, 128, 128] * 9),
        )
        bad_wall_png = bad_wall_root / 'textures' / 'bktex' / 'damaged.png'
        bad_wall_png.parent.mkdir(parents=True, exist_ok=True)
        for label, payload in damaged_pngs.items():
            with self.subTest(damaged_png=label):
                (part_root / 'env' / 'part_up.png').write_bytes(payload)
                with self.assertWarnsRegex(UserWarning, r"cannot read Q2 skybox face 'up'"):
                    dmg_sky_bsp = render.BSP(part_bsp_path)
                self.assertEqual(set(dmg_sky_bsp.skybox.keys()), set(q2tex.Q2_SKY_FACES) - {'up'})

                bad_wall_png.write_bytes(payload)
                with warnings.catch_warnings(record=True) as caught_wall:
                    warnings.simplefilter('always')
                    dmg_wall_bsp = render.BSP(bad_wall_bsp_path)
                wall_msgs = [str(w.message) for w in caught_wall]
                self.assertTrue(
                    any('cannot read PNG texture' in m for m in wall_msgs),
                    f'expected unreadable PNG warning, got {wall_msgs!r}',
                )
                self.assertIn('bktex/damaged', dmg_wall_bsp.missing_textures)
                np.testing.assert_allclose(self._render_wall(dmg_wall_bsp, intensity=1.0)[16, 16], [64, 64, 64], atol=2)


if __name__ == '__main__':
    unittest.main()
