"""Regression tests for CLI --help hygiene, missing-arg handling, and section.py default cuts."""
import importlib.util
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
QMAP_DIR = REPO_ROOT / 'qmap'
TEMPLATE_DIR = REPO_ROOT / 'template'
DEMOS_DIR = REPO_ROOT / 'demos'
HAS_MATPLOTLIB = importlib.util.find_spec('matplotlib') is not None


def _minimal_map_json():
    """Smallest valid generator JSON with a single carved 128x128x128 room."""
    c = 16
    nx, ny = 12, 12
    xmin, ymin = -96, -96
    bot, top = -64, 192
    # Solid everywhere except interior (2..10, 2..10) air [0, 128)
    cols = []
    for i in range(nx):
        row = []
        for j in range(ny):
            if 2 <= i < 10 and 2 <= j < 10:
                row.append([[bot, 0, None], [128, top, None]])
            else:
                row.append([[bot, top, None]])
        cols.append(row)
    return {
        'C': c,
        'XMIN': xmin,
        'YMIN': ymin,
        'NX': nx,
        'NY': ny,
        'BOT': bot,
        'TOP': top,
        'cols': cols,
        'ramps': [],
        'items': [['weapon_rocketlauncher', 0, 0, 16]],
        'spawns': [[0, 0, 0, 0, 'main']],
    }


class TestCliHelpHygiene(unittest.TestCase):
    HELP_SCRIPTS = (
        QMAP_DIR / 'makewad.py',
        TEMPLATE_DIR / 'plan.py',
        QMAP_DIR / 'section.py',
        QMAP_DIR / 'iso.py',
        QMAP_DIR / 'check.py',
        QMAP_DIR / 'contact.py',
        QMAP_DIR / 'flagtime.py',
        QMAP_DIR / 'pick_spawns_sym.py',
        QMAP_DIR / 'routes.py',
        QMAP_DIR / 'sightlines.py',
        QMAP_DIR / 'strip_ill.py',
        QMAP_DIR / 'collide_cmp.py',
        TEMPLATE_DIR / 'q2smoke' / 'gen_textures.py',
        DEMOS_DIR / 'mvd.py',
        DEMOS_DIR / 'mvd2.py',
    )

    def test_help_flags_exit_zero_without_writing_files(self):
        scripts = list(self.HELP_SCRIPTS)
        if HAS_MATPLOTLIB:
            scripts.append(DEMOS_DIR / 'ctf_run.py')
        for script in scripts:
            for flag in ('-h', '--help'):
                with self.subTest(script=script.relative_to(REPO_ROOT).as_posix(), flag=flag):
                    with tempfile.TemporaryDirectory() as td:
                        proc = subprocess.run(
                            [sys.executable, str(script), flag],
                            cwd=td,
                            capture_output=True,
                            text=True,
                        )
                        self.assertEqual(proc.returncode, 0, f'stderr={proc.stderr!r}')
                        self.assertTrue(proc.stdout.strip(), 'expected help output on stdout')
                        self.assertNotIn('Traceback', proc.stderr)
                        self.assertEqual(
                            list(pathlib.Path(td).iterdir()),
                            [],
                            f'{script.name} {flag} wrote stray files to cwd',
                        )

    def test_missing_args_exit_nonzero_cleanly_without_traceback(self):
        scripts = (
            QMAP_DIR / 'makewad.py',
            TEMPLATE_DIR / 'plan.py',
            QMAP_DIR / 'section.py',
            QMAP_DIR / 'iso.py',
            QMAP_DIR / 'check.py',
            QMAP_DIR / 'flagtime.py',
            QMAP_DIR / 'pick_spawns_sym.py',
            QMAP_DIR / 'routes.py',
            QMAP_DIR / 'sightlines.py',
            QMAP_DIR / 'strip_ill.py',
            QMAP_DIR / 'collide_cmp.py',
            DEMOS_DIR / 'mvd.py',
            DEMOS_DIR / 'mvd2.py',
        )
        for script in scripts:
            with self.subTest(script=script.relative_to(REPO_ROOT).as_posix()):
                with tempfile.TemporaryDirectory() as td:
                    proc = subprocess.run(
                        [sys.executable, str(script)],
                        cwd=td,
                        capture_output=True,
                        text=True,
                    )
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertNotIn('Traceback', proc.stderr)
                    self.assertIn('usage:', proc.stderr.lower())
                    self.assertEqual(list(pathlib.Path(td).iterdir()), [])

    def test_makewad_builds_wad_and_rejects_malformed_entry(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            tex = tdp / 'wall.png'
            Image.new('RGB', (16, 16), (64, 64, 64)).save(tex)
            out_wad = tdp / 'out.wad'
            ok = subprocess.run(
                [sys.executable, str(QMAP_DIR / 'makewad.py'), str(out_wad), f'wall={tex}'],
                cwd=td,
                capture_output=True,
                text=True,
            )
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertTrue(out_wad.read_bytes().startswith(b'WAD2'))

            bad_wad = tdp / 'bad.wad'
            bad = subprocess.run(
                [sys.executable, str(QMAP_DIR / 'makewad.py'), str(bad_wad), 'no_equals_sign'],
                cwd=td,
                capture_output=True,
                text=True,
            )
            self.assertEqual(bad.returncode, 2)
            self.assertNotIn('Traceback', bad.stderr)
            self.assertFalse(bad_wad.exists())

            # Zero texture entries (e.g. empty wad_args.txt) or forgotten output WAD path must not write files
            empty_wad = tdp / 'empty.wad'
            zero = subprocess.run(
                [sys.executable, str(QMAP_DIR / 'makewad.py'), str(empty_wad)],
                cwd=td,
                capture_output=True,
                text=True,
            )
            self.assertEqual(zero.returncode, 2)
            self.assertNotIn('Traceback', zero.stderr)
            self.assertFalse(empty_wad.exists())

            stray_spec = f'wall={tex.name}'
            forgot_out = subprocess.run(
                [sys.executable, str(QMAP_DIR / 'makewad.py'), stray_spec],
                cwd=td,
                capture_output=True,
                text=True,
            )
            self.assertEqual(forgot_out.returncode, 2)
            self.assertNotIn('Traceback', forgot_out.stderr)
            self.assertFalse((tdp / stray_spec).exists())

    def test_section_default_cuts_pad_variants_and_empty_cut_error(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            jp = tdp / 'room.json'
            jp.write_text(json.dumps(_minimal_map_json()), encoding='utf-8')

            # Default cuts (no x=/y= args) succeed and render two stacked orthogonal sections
            out_default = tdp / 'default.png'
            p_def = subprocess.run(
                [sys.executable, str(QMAP_DIR / 'section.py'), str(jp), str(out_default)],
                cwd=td,
                capture_output=True,
                text=True,
            )
            self.assertEqual(p_def.returncode, 0, p_def.stderr)
            self.assertTrue(out_default.read_bytes().startswith(b'\x89PNG'))
            with Image.open(out_default) as im_def:
                h_def = im_def.height

            # Single explicit cut + --pad=32 produces one panel (shorter than two-panel default)
            out_single = tdp / 'single.png'
            p_one = subprocess.run(
                [sys.executable, str(QMAP_DIR / 'section.py'), str(jp), str(out_single), 'y=0', '--pad=32'],
                cwd=td,
                capture_output=True,
                text=True,
            )
            self.assertEqual(p_one.returncode, 0, p_one.stderr)
            with Image.open(out_single) as im_one:
                self.assertGreater(h_def, im_one.height)

            # --pad 32 space-separated form also succeeds
            out_pad = tdp / 'pad.png'
            p_pad = subprocess.run(
                [sys.executable, str(QMAP_DIR / 'section.py'), str(jp), str(out_pad), '--pad', '32'],
                cwd=td,
                capture_output=True,
                text=True,
            )
            self.assertEqual(p_pad.returncode, 0, p_pad.stderr)
            self.assertTrue(out_pad.read_bytes().startswith(b'\x89PNG'))

            # Mixed valid + out-of-bounds cuts render the valid panel, exit 0, and warn on stderr
            out_mixed = tdp / 'mixed.png'
            p_mixed = subprocess.run(
                [sys.executable, str(QMAP_DIR / 'section.py'), str(jp), str(out_mixed), 'y=0', 'x=99999'],
                cwd=td,
                capture_output=True,
                text=True,
            )
            self.assertEqual(p_mixed.returncode, 0, p_mixed.stderr)
            self.assertTrue(out_mixed.read_bytes().startswith(b'\x89PNG'))
            self.assertIn('skipped empty/out-of-range cut', p_mixed.stderr)
            self.assertIn('x=99999', p_mixed.stderr)

            # Out-of-bounds cut exits cleanly without ValueError/IndexError traceback
            out_empty = tdp / 'empty.png'
            p_oob = subprocess.run(
                [sys.executable, str(QMAP_DIR / 'section.py'), str(jp), str(out_empty), 'x=99999'],
                cwd=td,
                capture_output=True,
                text=True,
            )
            self.assertEqual(p_oob.returncode, 1)
            self.assertNotIn('Traceback', p_oob.stderr)
            self.assertIn('no non-empty section cuts', p_oob.stderr)
            self.assertIn('x=99999', p_oob.stderr)
            self.assertFalse(out_empty.exists())

    def test_iso_renders_default_cut_and_rejects_bad_args(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            jp = tdp / 'room.json'
            jp.write_text(json.dumps(_minimal_map_json()), encoding='utf-8')
            out_png = tdp / 'iso.png'
            ok = subprocess.run(
                [sys.executable, str(QMAP_DIR / 'iso.py'), str(jp), str(out_png)],
                cwd=td,
                capture_output=True,
                text=True,
            )
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertTrue(out_png.read_bytes().startswith(b'\x89PNG'))

            bad = subprocess.run(
                [sys.executable, str(QMAP_DIR / 'iso.py'), str(jp), str(tdp / 'bad.png'), 'view=up'],
                cwd=td,
                capture_output=True,
                text=True,
            )
            self.assertEqual(bad.returncode, 2)
            self.assertNotIn('Traceback', bad.stderr)


if __name__ == '__main__':
    unittest.main()
