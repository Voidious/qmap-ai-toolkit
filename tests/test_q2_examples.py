"""Regression tests for the three Quake 2 example maps (q2_duel_turbine,
q2_ffa_silo, q2_ctf_conduit) and the GUIDE.md Quake 2 chapter.

Verifies texgen + byte-identical .map rebuilds (matching profile.json SHA-256 & MD5),
clean qmap/check.py --game q2 runs, per-map TEXSET isolation, gallery renders,
absence of compiled build artifacts in git, and GUIDE.md/GALLERY/README/AGENTS
documentation coverage — using only stdlib + numpy + pillow (no ericw-tools needed).

Run from the repository root:
    python3 -m unittest tests/test_q2_examples.py -v
"""
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
QMAP_DIR = REPO_ROOT / 'qmap'
if str(QMAP_DIR) not in sys.path:
    sys.path.insert(0, str(QMAP_DIR))

import check as mapcheck  # noqa: E402

Q2_EXAMPLES = (
    ('q2_duel_turbine', 'duel', 'q2_duel_turbine_b1', 'texgen_turbine.py'),
    ('q2_ffa_silo', 'ffa', 'q2_ffa_silo_b1', 'texgen_silo.py'),
    ('q2_ctf_conduit', 'ctf', 'q2_ctf_conduit_b1', 'texgen_conduit.py'),
)

FORBIDDEN_ARTIFACTS = (
    'gen_map.py', 'textures',
)
FORBIDDEN_SUFFIXES = ('.bsp', '.pak', '.map', '.log', '.prt', '.pts', '.wad', '.lit', '.png')


def _rebuild_example_in_tmpdir(example_dir, folder, texgen_script, tmp_dir):
    """Run texgen_<style>.py textures/<folder>, concatenate _core.._out, and run with GAME=q2."""
    tex_out = pathlib.Path(tmp_dir) / 'textures' / folder
    tex_proc = subprocess.run(
        [sys.executable, str((example_dir / texgen_script).resolve()), str(tex_out)],
        cwd=str(tmp_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    if tex_proc.returncode != 0:
        return tex_proc

    parts = ('_core.py', '_layout.py', '_itemh.py', '_items.py', '_out.py')
    script = '\n'.join(
        (example_dir / part).read_text(encoding='utf-8') for part in parts
    )
    gen_path = pathlib.Path(tmp_dir) / 'gen_map.py'
    gen_path.write_text(script, encoding='utf-8')
    env = dict(os.environ)
    env['GAME'] = 'q2'
    proc = subprocess.run(
        [sys.executable, str(gen_path)],
        cwd=str(tmp_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc


class TestQ2ExampleMaps(unittest.TestCase):
    def test_example_directories_assets_and_profiles_exist(self):
        seen_texsets = set()
        for folder, mode, map_name, texgen_script in Q2_EXAMPLES:
            ex_dir = REPO_ROOT / 'examples' / folder
            self.assertTrue(ex_dir.is_dir(), f'Missing example directory: {ex_dir}')
            for req in (
                '_core.py', '_layout.py', '_itemh.py', '_items.py', '_out.py',
                texgen_script, 'build.sh', 'plan.py', 'views.py', 'profile.json', 'README.txt',
            ):
                self.assertTrue((ex_dir / req).is_file(), f'Missing {folder}/{req}')

            # No leftover compiled artifacts in examples/
            for entry in ex_dir.iterdir():
                self.assertNotIn(entry.name, FORBIDDEN_ARTIFACTS, f'Stray artifact {entry}')
                if entry.name != 'profile.json':
                    self.assertNotIn(
                        entry.suffix.lower(),
                        FORBIDDEN_SUFFIXES,
                        f'Stray build artifact {entry}',
                    )

            # Gallery renders & live Q2PRO screenshots exist
            for suffix in ('_plan.jpg', '_views.jpg', '_q2pro.jpg'):
                img = REPO_ROOT / 'gallery' / f'{folder}{suffix}'
                self.assertTrue(img.is_file(), f'Missing gallery render: {img}')
                self.assertGreater(img.stat().st_size, 10_000, f'Render too small: {img}')

            # profile.json schema & unique per-map TEXSET
            prof = json.loads((ex_dir / 'profile.json').read_text(encoding='utf-8'))
            self.assertEqual(prof.get('game'), 'q2')
            self.assertEqual(prof.get('mode'), mode)
            self.assertEqual(prof.get('map'), map_name)
            texset = prof.get('texset')
            self.assertEqual(texset, folder)
            self.assertNotIn(texset, seen_texsets, f'Duplicate TEXSET {texset}')
            seen_texsets.add(texset)
            self.assertRegex(prof.get('map_sha256', ''), r'^[0-9a-f]{64}$')
            self.assertRegex(prof.get('map_md5', ''), r'^[0-9a-f]{32}$')
            self.assertEqual(prof['verticality'].get('bsp_format'), 'ibsp38')
            self.assertEqual(prof['verticality'].get('game'), 'q2')

    def test_q2_examples_rebuild_byte_identical_and_pass_check_py(self):
        for folder, mode, map_name, texgen_script in Q2_EXAMPLES:
            with self.subTest(example=folder):
                ex_dir = REPO_ROOT / 'examples' / folder
                prof = json.loads((ex_dir / 'profile.json').read_text(encoding='utf-8'))
                with tempfile.TemporaryDirectory() as tmp:
                    proc = _rebuild_example_in_tmpdir(ex_dir, folder, texgen_script, tmp)
                    self.assertEqual(
                        proc.returncode,
                        0,
                        f'{folder} generator failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}',
                    )
                    map_path = pathlib.Path(tmp) / f'{map_name}.map'
                    json_path = pathlib.Path(tmp) / f'{map_name}.json'
                    self.assertTrue(map_path.is_file(), f'{folder} did not write {map_path.name}')
                    self.assertTrue(json_path.is_file(), f'{folder} did not write {json_path.name}')

                    raw = map_path.read_bytes()
                    canonical = raw.replace(b'\r\n', b'\n') if os.name == 'nt' else raw
                    self.assertEqual(
                        hashlib.sha256(canonical).hexdigest(),
                        prof['map_sha256'],
                        f'{folder} .map SHA-256 drifted from profile.json',
                    )
                    self.assertEqual(
                        hashlib.md5(canonical).hexdigest(),
                        prof['map_md5'],
                        f'{folder} .map MD5 drifted from profile.json',
                    )

                    # Verify map-specific TEXSET prefix and absence of Q1/bad keys
                    map_text = raw.decode('utf-8')
                    self.assertIn(f'{folder}/', map_text)
                    self.assertNotIn('"syntax" "valve220"', map_text)
                    self.assertNotIn('"classname" "weapon_blaster"', map_text)
                    self.assertIn('"classname" "info_player_start"', map_text)

                    if mode == 'duel':
                        self.assertEqual(map_text.count('"classname" "info_player_deathmatch"'), 6)
                        self.assertEqual(map_text.count('"classname" "item_armor_shard"'), 6)
                        self.assertIn('"classname" "misc_teleporter"', map_text)
                        self.assertIn('"classname" "misc_teleporter_dest"', map_text)
                        self.assertIn('"classname" "func_plat"', map_text)
                    elif mode == 'ffa':
                        self.assertGreaterEqual(map_text.count('"classname" "info_player_deathmatch"'), 8)
                        self.assertGreaterEqual(map_text.count('"classname" "item_armor_shard"'), 8)
                        self.assertIn('"classname" "item_adrenaline"', map_text)
                        self.assertIn('"classname" "item_power_shield"', map_text)
                        self.assertIn('"classname" "item_pack"', map_text)
                    elif mode == 'ctf':
                        self.assertEqual(map_text.count('"classname" "info_player_team1"'), 8)
                        self.assertEqual(map_text.count('"classname" "info_player_team2"'), 8)
                        self.assertEqual(map_text.count('"classname" "info_player_deathmatch"'), 12)
                        self.assertIn('"classname" "item_flag_team1"', map_text)
                        self.assertIn('"classname" "item_flag_team2"', map_text)
                        self.assertIn('"classname" "item_power_shield"', map_text)
                        self.assertEqual(map_text.count('"classname" "item_armor_shard"'), 8)

                    # Run check.py --game q2 directly on generated JSON
                    data = json.loads(json_path.read_text(encoding='utf-8'))
                    res = mapcheck.check_map(data, quiet=True, game='q2')
                    self.assertEqual(
                        res['problems'],
                        [],
                        f'{folder} failed check.py --game q2: {res["problems"]}',
                    )


class TestQ2GuideAndDocsCoverage(unittest.TestCase):
    def test_guide_quake2_chapter_covers_design_dmspot_pak_texset_and_gotchas(self):
        guide = (REPO_ROOT / 'GUIDE.md').read_text(encoding='utf-8')
        required_tokens = (
            '## 14. Quake 2 design, pipeline, and gotchas',
            'dmspot',
            '64×64×8',
            'misc_teleporter',
            'misc_teleporter_dest',
            'info_player_deathmatch',
            'tele_pad',
            '<NAME>.pak',
            'TEXSET',
            'qmap/pak.py',
            'info_player_start',
            'Q2_MINLIGHT',
            'weapon_blaster',
            'SpawnItem',
            'CONTENTS_MIST',
            'SURF_SKY',
            '"syntax" "valve220"',
            'item_armor_shard',
            'item_adrenaline',
            'item_power_shield',
            'item_pack',
            'weapon_bfg',
        )
        for tok in required_tokens:
            self.assertIn(tok, guide, f'GUIDE.md missing Q2 documentation token: {tok!r}')

        # Verify all three example names and exact checksums are documented in GUIDE.md
        for folder, _mode, _map_name, _texgen in Q2_EXAMPLES:
            prof = json.loads((REPO_ROOT / 'examples' / folder / 'profile.json').read_text(encoding='utf-8'))
            self.assertIn(folder, guide)
            self.assertIn(prof['map_md5'], guide)
            self.assertIn(prof['map_sha256'], guide)

    def test_readme_agents_and_gallery_list_q2_examples(self):
        for rel in ('README.md', 'AGENTS.md', 'gallery/GALLERY.md'):
            text = (REPO_ROOT / rel).read_text(encoding='utf-8')
            for folder, _mode, _map_name, _texgen in Q2_EXAMPLES:
                self.assertIn(folder, text, f'{rel} missing reference to {folder}')


if __name__ == '__main__':
    unittest.main()
