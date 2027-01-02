"""Tests for the Quake 2 PNG + .wal_json texture pipeline (qmap/q2tex.py and texgen* Q2 mode).

Self-contained: requires no ericw-tools binaries, no external BSPs, and no network access.

Run from the repository root:
    python3 -m unittest tests/test_q2tex.py -v
"""
import importlib.util
import json
import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import warnings

import numpy as np
from PIL import Image

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
QMAP_DIR = REPO_ROOT / 'qmap'
TEMPLATE_DIR = REPO_ROOT / 'template'
if str(QMAP_DIR) not in sys.path:
    sys.path.insert(0, str(QMAP_DIR))

import q2tex  # noqa: E402

HAS_SCIPY = importlib.util.find_spec('scipy') is not None


def _png_ihdr(path):
    """Return (width, height, bit_depth, color_type) from a PNG file's IHDR chunk."""
    data = path.read_bytes()
    if data[:8] != b'\x89PNG\r\n\x1a\n':
        raise AssertionError(f'{path} is not a PNG file')
    length, tag = struct.unpack_from('>I4s', data, 8)
    if tag != b'IHDR' or length != 13:
        raise AssertionError(f'{path} has malformed IHDR chunk')
    return struct.unpack_from('>IIBB', data, 16)


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestQ2TexCore(unittest.TestCase):
    def test_required_presets_and_metadata(self):
        required = ('solid_wall', 'floor', 'sky', 'light', 'mist', 'liquid', 'water', 'lava', 'slime', 'player_clip')
        for preset_name in required:
            self.assertIn(preset_name, q2tex.PRESETS, f'Missing preset {preset_name!r}')

        self.assertEqual(q2tex.wal_json_meta(preset='solid_wall'), {'contents': 'SOLID', 'flags': [], 'value': 0})
        self.assertEqual(q2tex.wal_json_meta(preset='floor'), {'contents': 'SOLID', 'flags': [], 'value': 0})
        self.assertEqual(q2tex.wal_json_meta(preset='sky'), {'contents': 'SOLID', 'flags': ['SKY'], 'value': 0})

        light = q2tex.wal_json_meta(preset='light')
        self.assertEqual(light['contents'], 'SOLID')
        self.assertEqual(light['flags'], ['LIGHT'])
        self.assertGreater(light['value'], 0)

        self.assertEqual(q2tex.wal_json_meta(preset='mist'), {'contents': 'MIST', 'flags': [], 'value': 0})
        self.assertEqual(q2tex.wal_json_meta(preset='liquid'), {'contents': 'WATER', 'flags': ['WARP'], 'value': 0})
        self.assertEqual(q2tex.wal_json_meta(preset='water'), {'contents': 'WATER', 'flags': ['WARP'], 'value': 0})

        lava = q2tex.wal_json_meta(preset='lava')
        self.assertEqual(lava['contents'], 'LAVA')
        self.assertEqual(set(lava['flags']), {'WARP', 'LIGHT'})
        self.assertGreater(lava['value'], 0)

        slime = q2tex.wal_json_meta(preset='slime')
        self.assertEqual(slime['contents'], 'SLIME')
        self.assertEqual(set(slime['flags']), {'WARP', 'LIGHT'})
        self.assertGreater(slime['value'], 0)

        self.assertEqual(
            q2tex.wal_json_meta(preset='player_clip'),
            {'contents': 'PLAYERCLIP', 'flags': ['NODRAW'], 'value': 0},
        )

    def test_wal_json_validation_guards(self):
        # Mixing two visible contents is a hard qbsp error
        with self.assertRaises(ValueError):
            q2tex.wal_json_meta(contents=['SOLID', 'MIST'])
        # Combining SKY and NODRAW triggers a qbsp warning
        with self.assertRaises(ValueError):
            q2tex.wal_json_meta(flags=['SKY', 'NODRAW'])
        # Unknown flag / content / preset
        with self.assertRaises(ValueError):
            q2tex.wal_json_meta(preset='nonexistent')
        with self.assertRaises(ValueError):
            q2tex.wal_json_meta(contents='BOGUS')
        with self.assertRaises(ValueError):
            q2tex.wal_json_meta(flags=['BOGUS'])
        # Invalid value / width / height / color
        with self.assertRaises(ValueError):
            q2tex.wal_json_meta(value=-1)
        with self.assertRaises(ValueError):
            q2tex.wal_json_meta(value=True)
        with self.assertRaises(ValueError):
            q2tex.wal_json_meta(width=0)
        with self.assertRaises(ValueError):
            q2tex.wal_json_meta(color=[256, 0, 0])
        # Animation target must be textures/-relative and not Q1 +0..+9
        with self.assertRaises(ValueError):
            q2tex.wal_json_meta(animation='frame1')
        with self.assertRaises(ValueError):
            q2tex.wal_json_meta(animation='bktex/+0frame')

    def test_tex_name_and_resolve_texset(self):
        self.assertEqual(q2tex.tex_name('bktex', 'wall_a'), 'bktex/wall_a')
        self.assertEqual(q2tex.resolve_q2_texset('textures/bktex'), 'bktex')
        self.assertEqual(q2tex.resolve_q2_texset('textures/bktex', texset='bktex'), 'bktex')
        self.assertEqual(q2tex.resolve_q2_texset('/tmp/map/textures/sub/bktex'), 'sub/bktex')
        self.assertEqual(q2tex.resolve_q2_texset('/tmp/map/textures/sub/bktex', texset='sub/bktex'), 'sub/bktex')
        self.assertEqual(q2tex.resolve_q2_texset('bktex'), 'bktex')
        self.assertEqual(q2tex.resolve_q2_texset('/tmp/out', texset='bktex'), 'bktex')

        with self.assertRaises(ValueError):
            q2tex.resolve_q2_texset('')
        with self.assertRaises(ValueError):
            q2tex.resolve_q2_texset('textures')
        with self.assertRaises(ValueError):
            q2tex.resolve_q2_texset('textures', texset='bktex')
        with self.assertRaises(ValueError):
            q2tex.resolve_q2_texset('textures/bktex', texset='other')
        with self.assertRaises(ValueError):
            q2tex.resolve_q2_texset('/tmp/map/textures/sub/bktex', texset='bktex')

        # Relative paths evaluated from inside textures/ or textures/<set>/
        with tempfile.TemporaryDirectory() as td:
            tex_root = pathlib.Path(td) / 'textures'
            bktex_dir = tex_root / 'bktex'
            bktex_dir.mkdir(parents=True)
            orig_cwd = os.getcwd()
            try:
                os.chdir(tex_root)
                self.assertEqual(q2tex.resolve_q2_texset('bktex'), 'bktex')
                self.assertEqual(q2tex.resolve_q2_texset('sub/bktex'), 'sub/bktex')
                with self.assertRaises(ValueError):
                    q2tex.resolve_q2_texset('bktex', texset='other')
                with self.assertRaises(ValueError):
                    q2tex.resolve_q2_texset('.')
                with self.assertRaises(ValueError):
                    q2tex.resolve_q2_texset('.', texset='bktex')

                os.chdir(bktex_dir)
                self.assertEqual(q2tex.resolve_q2_texset('.'), 'bktex')
                self.assertEqual(q2tex.resolve_q2_texset('.', texset='bktex'), 'bktex')
                with self.assertRaises(ValueError):
                    q2tex.resolve_q2_texset('.', texset='other')
                with self.assertRaises(ValueError):
                    q2tex.resolve_q2_texset('..')
            finally:
                os.chdir(orig_cwd)
        with self.assertRaises(ValueError):
            q2tex.tex_name('textures/bktex', 'wall_a')
        with self.assertRaises(ValueError):
            q2tex.tex_name('bktex', '*water_bk')
        with self.assertRaises(ValueError):
            q2tex.tex_name('bktex', '+0light')
        with self.assertRaises(ValueError):
            q2tex.tex_name('bktex', '+aframe')
        with self.assertRaises(ValueError):
            q2tex.tex_name('bktex', 'wall_a.png')
        with self.assertRaises(ValueError):
            q2tex.tex_name('bktex', 'a' * 30)  # 'bktex/' (6) + 30 = 36 > 31

    def test_save_q2_unquantized_24bit_rgb_and_rejects_indexed(self):
        # Build a 32x32 gradient with 1024 distinct RGB colors (impossible after 256-color quantization)
        yy, xx = np.mgrid[0:32, 0:32]
        rgb = np.stack([xx * 8, yy * 8, ((xx + yy) * 4) % 256], axis=-1).astype(np.uint8)
        self.assertEqual(len(np.unique(rgb.reshape(-1, 3), axis=0)), 1024)

        with tempfile.TemporaryDirectory() as td:
            out_dir = pathlib.Path(td) / 'textures' / 'bktex'
            map_name = q2tex.save_q2(out_dir, 'grad_a', rgb, preset='light', value=250, color=[200, 180, 140])
            self.assertEqual(map_name, 'bktex/grad_a')

            png_path = out_dir / 'grad_a.png'
            wal_json = out_dir / 'grad_a.wal_json'
            self.assertTrue(png_path.is_file())
            self.assertTrue(wal_json.is_file())

            w, h, bit_depth, color_type = _png_ihdr(png_path)
            self.assertEqual((w, h, bit_depth, color_type), (32, 32, 8, 2))
            loaded = np.asarray(Image.open(png_path))
            np.testing.assert_array_equal(loaded, rgb)

            meta = json.loads(wal_json.read_text(encoding='utf-8'))
            self.assertEqual(
                meta,
                {
                    'contents': 'SOLID',
                    'flags': ['LIGHT'],
                    'value': 250,
                    'width': 32,
                    'height': 32,
                    'color': [200, 180, 140],
                },
            )

            # 2D palette-indexed arrays must be rejected
            with self.assertRaises(ValueError):
                q2tex.save_q2(out_dir, 'bad_idx', np.zeros((16, 16), np.uint8))

    def test_save_q2_anim_links_sidecars_without_plus_prefixes(self):
        f0 = np.full((16, 16, 3), (20, 40, 80), dtype=np.uint8)
        f1 = np.full((16, 16, 3), (60, 120, 200), dtype=np.uint8)
        f2 = np.full((16, 16, 3), (120, 180, 255), dtype=np.uint8)

        with tempfile.TemporaryDirectory() as td:
            out_dir = pathlib.Path(td) / 'textures' / 'bktex'
            names = q2tex.save_q2_anim(
                out_dir,
                [('beacon_0', f0), ('beacon_1', f1), ('beacon_2', f2)],
                preset='light',
                value=180,
            )
            self.assertEqual(names, ['bktex/beacon_0', 'bktex/beacon_1', 'bktex/beacon_2'])

            expected_next = {
                'beacon_0': 'bktex/beacon_1',
                'beacon_1': 'bktex/beacon_2',
                'beacon_2': 'bktex/beacon_0',
            }
            for leaf, nxt in expected_next.items():
                meta = json.loads((out_dir / f'{leaf}.wal_json').read_text(encoding='utf-8'))
                self.assertEqual(meta['animation'], nxt)
                self.assertEqual(meta['flags'], ['LIGHT'])
                self.assertEqual(meta['value'], 180)
                self.assertEqual(_png_ihdr(out_dir / f'{leaf}.png')[2:], (8, 2))

            # Reject Q1 +0/+1 names and single-frame sequences
            with self.assertRaises(ValueError):
                q2tex.save_q2_anim(out_dir, [('+0bad', f0), ('+1bad', f1)])
            with self.assertRaises(ValueError):
                q2tex.save_q2_anim(out_dir, [('only_one', f0)])

    def test_save_q2_skybox_st_to_vec_all_12_edges_and_formats(self):
        # Verify raw st_to_vec directions and unit normalization for every face
        u_lin = np.linspace(-1.0, 1.0, 8, dtype=np.float64)
        v_lin = np.linspace(-1.0, 1.0, 8, dtype=np.float64)
        uu, vv = np.meshgrid(u_lin, v_lin)
        ones = np.ones_like(uu)
        expected_raw = {
            'rt': (ones, -uu, -vv),
            'lf': (-ones, uu, -vv),
            'bk': (uu, ones, -vv),
            'ft': (-uu, -ones, -vv),
            'up': (vv, -uu, ones),
            'dn': (-vv, -uu, -ones),
        }
        for face, (ex, ey, ez) in expected_raw.items():
            rx, ry, rz = q2tex.skybox_face_dirs(face, 8, normalize=False)
            np.testing.assert_allclose(rx, ex)
            np.testing.assert_allclose(ry, ey)
            np.testing.assert_allclose(rz, ez)
            ux, uy, uz = q2tex.skybox_face_dirs(face, 8, normalize=True)
            np.testing.assert_allclose(ux * ux + uy * uy + uz * uz, 1.0, atol=1e-12)

        # Asymmetric 3D directional sky color (breaks all mirror/rotation symmetries)
        def sample_dir(dx, dy, dz):
            r = 127.5 + 85.0 * dx + 25.0 * dy * dz + 15.0 * dz
            g = 127.5 + 85.0 * dy + 25.0 * dz * dx - 15.0 * dx
            b = 127.5 + 85.0 * dz + 25.0 * dx * dy + 15.0 * dy
            return np.stack([r, g, b], axis=-1)

        with tempfile.TemporaryDirectory() as td:
            for fmt in ('tga', 'png'):
                with self.subTest(fmt=fmt):
                    env_dir = pathlib.Path(td) / f'env_{fmt}'
                    paths = q2tex.save_q2_skybox(env_dir, 'dusk_', sample_dir, size=32, fmt=fmt)
                    self.assertEqual(len(paths), 6)
                    self.assertEqual(
                        [pathlib.Path(p).name for p in paths],
                        [f'dusk_{face}.{fmt}' for face in q2tex.Q2_SKY_FACES],
                    )
                    imgs = {}
                    for face, fpath in zip(q2tex.Q2_SKY_FACES, paths):
                        p = pathlib.Path(fpath)
                        self.assertTrue(p.is_file())
                        if fmt == 'png':
                            self.assertEqual(_png_ihdr(p), (32, 32, 8, 2))
                        else:
                            # Uncompressed 24-bit true-color TGA (image_type=2, bpp=24)
                            hdr = p.read_bytes()[:18]
                            self.assertEqual(hdr[2], 2)
                            self.assertEqual(hdr[16], 24)
                        with Image.open(p) as im:
                            self.assertEqual(im.mode, 'RGB')
                            self.assertEqual(im.size, (32, 32))
                            imgs[face] = np.asarray(im, dtype=np.float64)

                    # Every one of the 12 cube edges must match pixel-for-pixel (max diff == 0)
                    self.assertEqual(len(q2tex.Q2_SKY_EDGES), 12)
                    for edge_name, fa, ba, fb, bb, flip_b in q2tex.Q2_SKY_EDGES:
                        ea = q2tex.extract_skybox_edge(imgs[fa], ba, flip=False)
                        eb = q2tex.extract_skybox_edge(imgs[fb], bb, flip=flip_b)
                        max_diff = float(np.abs(ea - eb).max())
                        self.assertEqual(max_diff, 0.0, f'Edge {edge_name} mismatch ({fmt}): {max_diff}')

                    # Negative control: flipping `up` vertically (wrong {-v,-u,+1} sign) breaks top edges
                    bad_imgs = dict(imgs, up=imgs['up'][::-1, :])
                    top_diffs = {}
                    for edge_name, fa, ba, fb, bb, flip_b in q2tex.Q2_SKY_EDGES:
                        if fb == 'up':
                            ea = q2tex.extract_skybox_edge(bad_imgs[fa], ba, flip=False)
                            eb = q2tex.extract_skybox_edge(bad_imgs[fb], bb, flip=flip_b)
                            top_diffs[edge_name] = float(np.abs(ea - eb).max())
                    self.assertTrue(all(d > 50.0 for d in top_diffs.values()), top_diffs)

    def test_save_q2_skybox_validation_guards(self):
        def ok_fn(dx, dy, dz):
            return np.full(dx.shape + (3,), 128, dtype=np.uint8)

        with tempfile.TemporaryDirectory() as td:
            env_dir = pathlib.Path(td) / 'env'
            for bad_prefix in ('', '   ', ' lead', 'sub/sky', 'sub\\sky', '..sky', 'a b', 'sky*', 'sky.tga', 'a' * 46, 'skÿ'):
                with self.subTest(prefix=bad_prefix):
                    with self.assertRaises(ValueError):
                        q2tex.save_q2_skybox(env_dir, bad_prefix, ok_fn, size=8)
            for bad_size in (0, 1, -16, True, '16'):
                with self.subTest(size=bad_size):
                    with self.assertRaises(ValueError):
                        q2tex.save_q2_skybox(env_dir, 'ok_', ok_fn, size=bad_size)
            with self.assertRaises(ValueError):
                q2tex.save_q2_skybox(env_dir, 'ok_', 'not_callable', size=8)
            with self.assertRaises(ValueError):
                q2tex.save_q2_skybox(env_dir, 'ok_', ok_fn, size=8, fmt='jpg')
            with self.assertRaises(ValueError):
                q2tex.save_q2_skybox(env_dir, 'ok_', lambda dx, dy, dz: np.zeros(dx.shape, dtype=np.uint8), size=8)
            with self.assertRaises(ValueError):
                q2tex.save_q2_skybox(env_dir, 'ok_', lambda dx, dy, dz: np.zeros((4, 4, 3), dtype=np.uint8), size=8)
            with self.assertRaises(ValueError):
                q2tex.skybox_face_dirs('invalid', 8)
            with self.assertRaises(ValueError):
                q2tex.extract_skybox_edge(np.zeros((4, 4, 3)), 'diagonal')

            # Reject normalized [0, 1] float RGB (including slight overshoot/undershoot) and non-finite floats
            unit_dir = pathlib.Path(td) / 'env_unit'
            with self.assertRaises(ValueError):
                q2tex.save_q2_skybox(
                    unit_dir,
                    'norm_',
                    lambda dx, dy, dz: np.stack([0.5 + 0.4 * dx, 0.5 + 0.4 * dy, 0.5 + 0.4 * dz], axis=-1),
                    size=8,
                )
            with self.assertRaises(ValueError):
                q2tex.save_q2_skybox(
                    unit_dir,
                    'hdr_',
                    lambda dx, dy, dz: np.stack([0.6 + 0.8 * dx, -0.05 + 0.5 * dy, 0.3 + 0.9 * dz], axis=-1),
                    size=8,
                )
            self.assertFalse(unit_dir.exists())
            with self.assertRaises(ValueError):
                q2tex.save_q2_skybox(
                    unit_dir,
                    'nan_',
                    lambda dx, dy, dz: np.full(dx.shape + (3,), np.nan, dtype=np.float64),
                    size=8,
                )

            # Allowed controls: all-zero float void, uint8 [0, 1], and float 0..255 with one dark face
            q2tex.save_q2_skybox(env_dir, 'void_', lambda dx, dy, dz: np.zeros(dx.shape + (3,), dtype=np.float64), size=8)
            q2tex.save_q2_skybox(env_dir, 'darku8_', lambda dx, dy, dz: np.ones(dx.shape + (3,), dtype=np.uint8), size=8)
            q2tex.save_q2_skybox(
                env_dir,
                'night_',
                lambda dx, dy, dz: np.stack([np.where(dz > 0, 200.0, 0.5)] * 3, axis=-1),
                size=8,
            )

            # Switching from TGA to PNG warns when existing higher-priority .tga files will shadow .png
            sw_dir = pathlib.Path(td) / 'env_switch'
            q2tex.save_q2_skybox(sw_dir, 'sw_', ok_fn, size=8, fmt='tga')
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                q2tex.save_q2_skybox(sw_dir, 'sw_', ok_fn, size=8, fmt='png')
            self.assertEqual(len(caught), 1)
            self.assertIn('shadow', str(caught[0].message))
            self.assertIn('sw_rt.tga', str(caught[0].message))

            # Overwriting same format or writing higher-priority .tga over .png stays silent
            with warnings.catch_warnings(record=True) as caught_ok:
                warnings.simplefilter('always')
                q2tex.save_q2_skybox(sw_dir, 'sw_', ok_fn, size=8, fmt='tga')
            self.assertEqual(caught_ok, [])


class TestTexgenQ2Modes(unittest.TestCase):
    def _assert_valid_q2_output_dir(self, out_dir, expected_texset, min_count):
        pngs = sorted(out_dir.glob('*.png'))
        sidecars = sorted(out_dir.glob('*.wal_json'))
        self.assertGreaterEqual(len(pngs), min_count)
        self.assertEqual([p.stem for p in pngs], [p.stem for p in sidecars])
        # No .wal or .wad files emitted
        self.assertEqual(list(out_dir.glob('*.wal')), [])
        self.assertEqual(list(out_dir.glob('*.wad')), [])

        metas = {}
        for png in pngs:
            leaf = png.stem
            self.assertFalse(leaf.startswith('*'), f'Q2 texture must not start with "*": {leaf}')
            self.assertFalse(leaf.startswith('+'), f'Q2 texture must not use Q1 +0..+9 prefix: {leaf}')
            map_name = f'{expected_texset}/{leaf}'
            self.assertLessEqual(len(map_name), q2tex.Q2_MAX_TEXNAME_LEN)
            w, h, bit_depth, color_type = _png_ihdr(png)
            self.assertEqual(bit_depth, 8, f'{png} bit depth should be 8')
            self.assertEqual(color_type, 2, f'{png} should be 24-bit RGB (color_type=2), not paletted')
            meta = json.loads((out_dir / f'{leaf}.wal_json').read_text(encoding='utf-8'))
            self.assertEqual(meta['width'], w)
            self.assertEqual(meta['height'], h)
            self.assertIn('contents', meta)
            self.assertIn('flags', meta)
            self.assertIn('value', meta)
            if 'animation' in meta:
                self.assertTrue(meta['animation'].startswith(f'{expected_texset}/'))
                nxt_leaf = meta['animation'].split('/')[-1]
                self.assertTrue((out_dir / f'{nxt_leaf}.png').is_file())
                self.assertTrue((out_dir / f'{nxt_leaf}.wal_json').is_file())
            metas[leaf] = meta
        return metas

    def test_texgen_blockout_q2_cli_and_env_covers_all_presets_and_animation(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            out_dir = root / 'textures' / 'bktex'
            res = subprocess.run(
                [sys.executable, str(TEMPLATE_DIR / 'texgen_blockout.py'), str(out_dir), '--game', 'q2'],
                cwd=td,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn('Q2 blockout textures', res.stdout)
            # Q2 mode must NOT write wad_args.txt for makewad.py
            self.assertFalse((root / 'wad_args.txt').exists())
            metas = self._assert_valid_q2_output_dir(out_dir, 'bktex', min_count=55)

            # Verify every required preset role is represented in blockout Q2 output
            self.assertEqual(metas['bk_z0_wall']['contents'], 'SOLID')
            self.assertEqual(metas['bk_z0_wall']['flags'], [])
            self.assertEqual(metas['bk_z0_flr']['contents'], 'SOLID')
            self.assertEqual(metas['sky_bk']['flags'], ['SKY'])
            self.assertEqual(metas['bk_light']['flags'], ['LIGHT'])
            self.assertGreater(metas['bk_light']['value'], 0)
            self.assertEqual(metas['bk_mist']['contents'], 'MIST')
            self.assertEqual(metas['bk_mist']['flags'], [])
            self.assertEqual(metas['water_bk']['contents'], 'WATER')
            self.assertIn('WARP', metas['water_bk']['flags'])
            self.assertEqual(metas['lava_bk']['contents'], 'LAVA')
            self.assertEqual(set(metas['lava_bk']['flags']), {'WARP', 'LIGHT'})
            self.assertEqual(metas['slime_bk']['contents'], 'SLIME')
            self.assertEqual(metas['bk_clip']['contents'], 'PLAYERCLIP')
            self.assertEqual(metas['bk_clip']['flags'], ['NODRAW'])
            # Animated sidecar chain (no +0..+9 names)
            self.assertEqual(metas['bk_pulse_0']['animation'], 'bktex/bk_pulse_1')
            self.assertEqual(metas['bk_pulse_1']['animation'], 'bktex/bk_pulse_0')

        # Also verify GAME=q2 env var works without --game flag
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            out_dir = root / 'textures' / 'bktex'
            env = os.environ.copy()
            env['GAME'] = 'q2'
            subprocess.run(
                [sys.executable, str(TEMPLATE_DIR / 'texgen_blockout.py'), str(out_dir)],
                cwd=td,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertFalse((root / 'wad_args.txt').exists())
            self._assert_valid_q2_output_dir(out_dir, 'bktex', min_count=55)

        # Contradictory --texset against textures/<set> must fail without creating output
        with tempfile.TemporaryDirectory() as td:
            out_dir = pathlib.Path(td) / 'textures' / 'bktex'
            res = subprocess.run(
                [sys.executable, str(TEMPLATE_DIR / 'texgen_blockout.py'), str(out_dir), '--game', 'q2', '--texset', 'other'],
                cwd=td,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn('contradicts', res.stderr)
            self.assertFalse(out_dir.exists())

        # Same check when invoked from inside textures/ or textures/bktex/ with relative paths
        with tempfile.TemporaryDirectory() as td:
            tex_root = pathlib.Path(td) / 'textures'
            tex_root.mkdir()
            res = subprocess.run(
                [sys.executable, str(TEMPLATE_DIR / 'texgen_blockout.py'), 'bktex', '--game', 'q2', '--texset', 'other'],
                cwd=str(tex_root),
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn('contradicts', res.stderr)
            self.assertFalse((tex_root / 'bktex').exists())

            bktex_dir = tex_root / 'bktex'
            bktex_dir.mkdir()
            res = subprocess.run(
                [sys.executable, str(TEMPLATE_DIR / 'texgen_blockout.py'), '.', '--game', 'q2', '--texset', 'other'],
                cwd=str(bktex_dir),
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn('contradicts', res.stderr)
            self.assertEqual(list(bktex_dir.iterdir()), [])

            subprocess.run(
                [sys.executable, str(TEMPLATE_DIR / 'texgen_blockout.py'), '.', '--game', 'q2'],
                cwd=str(bktex_dir),
                capture_output=True,
                text=True,
                check=True,
            )
            metas = self._assert_valid_q2_output_dir(bktex_dir, 'bktex', min_count=55)
            self.assertEqual(metas['bk_pulse_0']['animation'], 'bktex/bk_pulse_1')

    def test_qmap_texgen_generators_q2_mode(self):
        cases = [
            ('texgen.py', 'agtex', 33, {'ag_light': 'LIGHT', 'sky_agora': 'SKY'}),
            ('texgen_cistern.py', 'cstex', 45, {'cs_light': 'LIGHT', 'sky_cistern': 'SKY', 'water_cs': 'WARP'}),
        ]
        if HAS_SCIPY:
            cases.append(('texgen_runic.py', 'crtex', 37, {'cr_flame': 'LIGHT', 'cr_iron_rune': 'LIGHT'}))

        for script_name, texset, min_count, expected_flags in cases:
            with self.subTest(script=script_name):
                with tempfile.TemporaryDirectory() as td:
                    root = pathlib.Path(td)
                    out_dir = root / 'textures' / texset
                    res = subprocess.run(
                        [sys.executable, str(QMAP_DIR / script_name), str(out_dir), '--game', 'q2'],
                        cwd=td,
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    printed = res.stdout.strip().split()
                    self.assertTrue(printed)
                    for name in printed:
                        self.assertTrue(name.startswith(f'{texset}/'), f'Expected {texset}/<name>, got {name!r}')
                    # No Q1 manifest files created
                    self.assertFalse((root / 'wad_args.txt').exists())
                    self.assertFalse((out_dir.parent / 'ctex_names.txt').exists())
                    metas = self._assert_valid_q2_output_dir(out_dir, texset, min_count=min_count)
                    for leaf, flag in expected_flags.items():
                        self.assertIn(flag, metas[leaf]['flags'])

    def test_q2_mode_never_touches_palette_quantize_fsq_or_makewad(self):
        # Run generators in a fresh subprocess where quake_palette.lmp, quantize, fsq, and makewad are forbidden
        probe = (
            'import builtins, sys\n'
            'sys.path.insert(0, sys.argv[1])\n'
            '_orig_open = builtins.open\n'
            'def _guard_open(file, *a, **kw):\n'
            '    if "quake_palette" in str(file):\n'
            '        raise AssertionError(f"Q2 mode must not open palette file: {file}")\n'
            '    return _orig_open(file, *a, **kw)\n'
            'builtins.open = _guard_open\n'
            'import texgen, texgen_runic, texgen_cistern\n'
            'def _forbid(*a, **kw):\n'
            '    raise AssertionError("Q2 mode must not call quantize()")\n'
            'texgen.quantize = _forbid\n'
            'texgen_runic.quantize = _forbid\n'
            'import importlib.util\n'
            'spec = importlib.util.spec_from_file_location("texgen_blockout", sys.argv[2])\n'
            'blk = importlib.util.module_from_spec(spec)\n'
            'spec.loader.exec_module(blk)\n'
            'out_root = sys.argv[3]\n'
            'blk.main(out_root + "/textures/bktex", game="q2")\n'
            'texgen.main(out_root + "/textures/agtex", game="q2")\n'
            'texgen_cistern.main(out_root + "/textures/cstex", game="q2")\n'
            'if sys.argv[4] == "1":\n'
            '    texgen_runic.main(out_root + "/textures/crtex", game="q2")\n'
            'assert "fsq" not in sys.modules, "fsq must not be imported in Q2 mode"\n'
            'assert "makewad" not in sys.modules, "makewad must not be imported in Q2 mode"\n'
        )
        with tempfile.TemporaryDirectory() as td:
            res = subprocess.run(
                [
                    sys.executable,
                    '-c',
                    probe,
                    str(QMAP_DIR),
                    str(TEMPLATE_DIR / 'texgen_blockout.py'),
                    td,
                    '1' if HAS_SCIPY else '0',
                ],
                cwd=td,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, msg=f'stdout={res.stdout}\nstderr={res.stderr}')

    def test_template_core_q2_texture_names_relative_to_textures(self):
        core = _load_module('template_core_q2_test', TEMPLATE_DIR / '_core.py')
        # Q1 default stays flat WAD names and preserves KeyError for non-grid materials
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop('GAME', None)
            self.assertEqual(core.textures('wall', 'blue', 'wall'), ('bk_z0_flr', 'bk_z0_ceil', 'bk_z0_wall'))
            self.assertEqual(core.textures('sky', 'blue', None), ('sky_bk', 'sky_bk', 'sky_bk'))
            self.assertEqual(core.fixture_tex('blue'), 'bk_wlamp')
            for invalid in ('mist', 'player_clip', 'liquid', 'water', 'lava', 'slime'):
                with self.assertRaises(KeyError):
                    core.textures(invalid, 'blue', None)

        # Q2 mode returns <TEXSET>/<name> relative to textures/
        with mock.patch.dict(os.environ, {'GAME': 'q2'}):
            self.assertEqual(
                core.textures('wall', 'blue', 'wall'),
                ('bktex/bk_z0_flr', 'bktex/bk_z0_ceil', 'bktex/bk_z0_wall'),
            )
            self.assertEqual(core.textures('sky', 'blue', None), ('bktex/sky_bk',) * 3)
            self.assertEqual(
                core.textures('lamp', 'blue', None),
                ('bktex/bk_lampbox', 'bktex/bk_light', 'bktex/bk_lampbox'),
            )
            self.assertEqual(core.fixture_tex('blue'), 'bktex/bk_wlamp')
            self.assertEqual(core.map_tex('*water_bk'), 'bktex/water_bk')
            self.assertEqual(core.map_tex('bk_mist'), 'bktex/bk_mist')
            self.assertEqual(core.map_tex('bk_clip'), 'bktex/bk_clip')

    def test_agents_md_documents_q2_zero_id_assets_arrangement(self):
        agents = (REPO_ROOT / 'AGENTS.md').read_text(encoding='utf-8')
        self.assertIn('q2tex.py', agents)
        self.assertIn('test_q2tex.py', agents)
        self.assertIn('.wal_json', agents)
        self.assertIn('no palette', agents.lower())
        self.assertIn('no `.wal`', agents)
        self.assertIn('no `.pak`', agents)

    def test_texgen_fbm_supports_fractional_anisotropy_scales(self):
        import texgen

        for sy, sx in ((0.25, 1), (1, 0.25), (0.1, 0.35), (1.5, 0.5), (0.01, 0.01), (100.5, 100.5), (0, 1)):
            with self.subTest(sy=sy, sx=sx):
                out = texgen.fbm(64, 64, seed=42, base=4, octaves=4, sy=sy, sx=sx)
                self.assertEqual(out.shape, (64, 64))
                self.assertTrue(np.isfinite(out).all())
                self.assertGreaterEqual(float(out.min()), 0.0)
                self.assertLessEqual(float(out.max()), 1.0)
        # Determinism and directional stretching check (low sy -> smoother vertically than horizontally)
        a = texgen.fbm(64, 64, seed=7, base=4, octaves=4, sy=0.25, sx=1.0)
        b = texgen.fbm(64, 64, seed=7, base=4, octaves=4, sy=0.25, sx=1.0)
        np.testing.assert_array_equal(a, b)
        dy = float(np.abs(np.diff(a, axis=0)).mean())
        dx = float(np.abs(np.diff(a, axis=1)).mean())
        self.assertLess(dy, dx)


if __name__ == '__main__':
    unittest.main()
