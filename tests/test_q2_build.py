"""Tests for the Quake 2 smoke harness and template/build.sh GAME=q2 plumbing.

Self-contained: requires no ericw-tools binaries, no external BSPs, and no network access.

Run from the repository root:
    python3 -m unittest tests/test_q2_build.py -v
"""
import contextlib
import importlib.util
import io
import json
import os
import pathlib
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
QMAP_DIR = REPO_ROOT / 'qmap'
TEMPLATE_DIR = REPO_ROOT / 'template'
Q2SMOKE_DIR = TEMPLATE_DIR / 'q2smoke'
BUILD_SH = TEMPLATE_DIR / 'build.sh'
if str(QMAP_DIR) not in sys.path:
    sys.path.insert(0, str(QMAP_DIR))

import episode  # noqa: E402
import pak  # noqa: E402

FACE_RE = re.compile(
    r'^\(\s*[-\d.]+\s+[-\d.]+\s+[-\d.]+\s*\)\s*'
    r'\(\s*[-\d.]+\s+[-\d.]+\s+[-\d.]+\s*\)\s*'
    r'\(\s*[-\d.]+\s+[-\d.]+\s+[-\d.]+\s*\)\s*'
    r'(\S+)\s+'
    r'\[\s*([^\]]+)\]\s+\[\s*([^\]]+)\]\s+'
    r'([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)(.*)$'
)


def _find_bash():
    """Return a bash executable that can run scripts against native filesystem paths."""
    if os.name != 'nt':
        return shutil.which('bash')
    for candidate in (
        r'C:\Program Files\Git\bin\bash.exe',
        r'C:\Program Files\Git\usr\bin\bash.exe',
    ):
        if os.path.isfile(candidate):
            return candidate
    return None


def _parse_map_entities(text):
    """Minimal parser returning [(props_dict, [brush_faces_list])] for a .map file."""
    entities = []
    depth = 0
    props = None
    brushes = None
    brush = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith('//'):
            continue
        if line == '{':
            depth += 1
            if depth == 1:
                props = {}
                brushes = []
            elif depth == 2:
                brush = []
        elif line == '}':
            if depth == 2:
                brushes.append(brush)
                brush = None
            elif depth == 1:
                entities.append((props, brushes))
                props = None
                brushes = None
            depth -= 1
        elif depth == 1:
            m = re.match(r'^"([^"]+)"\s+"([^"]*)"$', line)
            if m:
                props[m.group(1)] = m.group(2)
        elif depth == 2:
            m = FACE_RE.match(line)
            if not m:
                raise AssertionError(f'Unrecognized brush face line: {line!r}')
            brush.append({
                'texture': m.group(1),
                'u_axis': [float(x) for x in m.group(2).split()],
                'v_axis': [float(x) for x in m.group(3).split()],
                'rot': float(m.group(4)),
                'sx': float(m.group(5)),
                'sy': float(m.group(6)),
                'extra': m.group(7).strip(),
            })
    if depth != 0:
        raise AssertionError(f'Unbalanced braces in .map (final depth {depth})')
    return entities


def _png_info(path):
    """Return (width, height, bit_depth, color_type) from a PNG file's IHDR chunk."""
    data = path.read_bytes()
    if data[:8] != b'\x89PNG\r\n\x1a\n':
        raise AssertionError(f'{path} is not a PNG file')
    length, tag = struct.unpack_from('>I4s', data, 8)
    if tag != b'IHDR' or length != 13:
        raise AssertionError(f'{path} has malformed IHDR chunk')
    w, h, bit_depth, color_type = struct.unpack_from('>IIBB', data, 16)
    return w, h, bit_depth, color_type


def _load_gen_textures():
    spec = importlib.util.spec_from_file_location('q2smoke_gen_textures', Q2SMOKE_DIR / 'gen_textures.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestQ2SmokeHarness(unittest.TestCase):
    def test_smoke_map_entities_and_sidecars(self):
        map_path = Q2SMOKE_DIR / 'maps' / 'smoke.map'
        self.assertTrue(map_path.is_file(), f'Missing {map_path}')
        entities = _parse_map_entities(map_path.read_text(encoding='utf-8'))
        self.assertGreaterEqual(len(entities), 5)

        world_props, world_brushes = entities[0]
        self.assertEqual(world_props.get('classname'), 'worldspawn')
        # Invalid/Q1-only keys that trigger Q2 engine warnings must not appear
        for forbidden in ('wad', 'syntax'):
            self.assertNotIn(forbidden, world_props)

        classnames = {props.get('classname') for props, _ in entities[1:]}
        # Both info_player_start (Yamagi) and info_player_deathmatch (Q2PRO/DM) are required
        self.assertIn('info_player_start', classnames)
        self.assertIn('info_player_deathmatch', classnames)
        self.assertIn('item_health', classnames)
        self.assertIn('weapon_rocketlauncher', classnames)

        self.assertGreaterEqual(len(world_brushes), 8)
        tex_root = Q2SMOKE_DIR / 'textures'
        used_textures = set()
        sidecars = {}
        for brush in world_brushes:
            brush_contents = set()
            for face in brush:
                tex = face['texture']
                used_textures.add(tex)
                # Trailing Q2 face ints are omitted so qbsp reads contents/flags/value from .wal_json
                self.assertEqual(face['extra'], '', f'Expected .wal_json-driven face without trailing ints: {face}')
                # Unit-scale Valve 220 axes (1:1 texel/unit)
                self.assertEqual(face['sx'], 1.0)
                self.assertEqual(face['sy'], 1.0)
                if tex not in sidecars:
                    wal_json = tex_root / f'{tex}.wal_json'
                    png_path = tex_root / f'{tex}.png'
                    self.assertTrue(wal_json.is_file(), f'Missing sidecar {wal_json}')
                    self.assertTrue(png_path.is_file(), f'Missing PNG {png_path}')
                    meta = json.loads(wal_json.read_text(encoding='utf-8'))
                    w, h, bit_depth, color_type = _png_info(png_path)
                    self.assertEqual(bit_depth, 8)
                    self.assertEqual(color_type, 2, f'{png_path} should be 24-bit RGB PNG')
                    self.assertEqual(meta.get('width'), w)
                    self.assertEqual(meta.get('height'), h)
                    sidecars[tex] = (meta, (w, h))
                brush_contents.add(sidecars[tex][0].get('contents', 'SOLID').upper())
            # Never mix SOLID and MIST on the same brush (causes qbsp mixed-contents warning)
            self.assertEqual(len(brush_contents), 1, f'Mixed face contents on brush: {brush_contents}')

        # Verify every smoke-test surface role is covered
        sky_tex = [t for t, (m, _) in sidecars.items() if 'SKY' in [f.upper() for f in m.get('flags', [])]]
        light_tex = [
            t for t, (m, _) in sidecars.items()
            if 'LIGHT' in [f.upper() for f in m.get('flags', [])] and m.get('value', 0) > 0
        ]
        mist_tex = [
            t for t, (m, _) in sidecars.items()
            if m.get('contents', '').upper() == 'MIST'
            and 'NODRAW' not in [f.upper() for f in m.get('flags', [])]
        ]
        nonsquare_tex = [t for t, (_, (w, h)) in sidecars.items() if w != h]
        self.assertTrue(sky_tex, 'Expected a SKY surface in q2smoke')
        self.assertTrue(light_tex, 'Expected an emissive LIGHT surface with positive value in q2smoke')
        self.assertTrue(mist_tex, 'Expected a visible non-solid MIST brush in q2smoke')
        self.assertTrue(nonsquare_tex, 'Expected a non-square PNG texture in q2smoke')
        self.assertIn((128, 32), [sidecars[t][1] for t in nonsquare_tex])

    def test_smoke_pngs_match_procedural_generator_bytes(self):
        gen = _load_gen_textures()
        expected = gen.build_smoke_textures()
        tex_dir = Q2SMOKE_DIR / 'textures' / 'bktex'
        actual_pngs = {p.name for p in tex_dir.glob('*.png')}
        self.assertEqual(actual_pngs, set(expected.keys()))
        for name, png_bytes in expected.items():
            self.assertEqual(
                (tex_dir / name).read_bytes(),
                png_bytes,
                f'{name} differs from gen_textures.py output',
            )

    def test_no_compiled_artifacts_left_in_q2smoke(self):
        maps_dir = Q2SMOKE_DIR / 'maps'
        files = sorted(p.name for p in maps_dir.iterdir())
        self.assertEqual(
            files,
            ['smoke.map'],
            f'Unexpected generated files in {maps_dir}: {files} '
            '(clean up smoke.bsp, smoke.prt, smoke.pts, smoke.texinfo.json, '
            'smoke.content.json, and *.log per AGENTS.md)',
        )

    def test_agents_md_records_ericw_q2_and_q2smoke(self):
        agents = (REPO_ROOT / 'AGENTS.md').read_text(encoding='utf-8')
        self.assertIn('ERICW_Q2', agents)
        self.assertIn('GAME=q2', agents)
        self.assertIn('q2smoke/', agents)


@unittest.skipUnless(_find_bash() is not None, 'bash executable not available')
class TestBuildShPlumbing(unittest.TestCase):
    BASH = _find_bash()

    def _make_stub_tools(self, root, tag, log_file):
        """Create stub qbsp/vis/light executables that record their tag and argv."""
        for tool in ('qbsp', 'vis', 'light'):
            tool_dir = root / tool
            tool_dir.mkdir(parents=True, exist_ok=True)
            script = tool_dir / tool
            body = (
                '#!/bin/bash\n'
                f'printf "%s\\t%s" "{tag}" "{tool}" >> "{log_file.as_posix()}"\n'
                f'for a in "$@"; do printf "\\t%s" "$a" >> "{log_file.as_posix()}"; done\n'
                f'printf "\\n" >> "{log_file.as_posix()}"\n'
            )
            if tool == 'qbsp':
                body += 'last="${!#}"\n'
                body += 'base="${last%.map}"\n'
                body += 'printf "IBSP\\x26\\x00\\x00\\x00" > "${base}.bsp"\n'
            script.write_text(body, encoding='utf-8', newline='\n')
            script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    def _make_stub_qmap(self, root, log_file, real_pak=False):
        root.mkdir(parents=True, exist_ok=True)
        names = ('check.py', 'vprofile.py', 'texcheck.py') if real_pak else ('check.py', 'vprofile.py', 'texcheck.py', 'pak.py')
        for name in names:
            (root / name).write_text(
                'import sys\n'
                f'with open({str(log_file)!r}, "a", encoding="utf-8") as f:\n'
                f'    f.write("qmap\\t{name}\\t" + "\\t".join(sys.argv[1:]) + "\\n")\n',
                encoding='utf-8',
                newline='\n',
            )
        if real_pak:
            for dep in ('pak.py', 'q2tex.py'):
                (root / dep).write_bytes((QMAP_DIR / dep).read_bytes())

    def _run_build(self, work_dir, args, env_overrides):
        env = os.environ.copy()
        for k in (
            'GAME', 'MODE', 'ERICW', 'ERICW_Q2', 'QMAP_CORE', 'MAP', 'BUILD_MAP',
            'Q2_PATH', 'Q2_MINLIGHT', 'VPROFILE', 'VPROFILE_REF', 'REF', 'TEXCHECK', 'TEXCHECK_FLAGS',
            'PAK', 'TEXSET', 'SKY',
        ):
            env.pop(k, None)
        # Ensure `python3` resolves to the current interpreter even under Windows Git Bash
        shim_dir = work_dir / '_bin'
        shim_dir.mkdir(exist_ok=True)
        py_shim = shim_dir / 'python3'
        py_exec = pathlib.Path(sys.executable)
        py_shim.write_text(
            f'#!/bin/bash\nexec "{py_exec.as_posix()}" "$@"\n',
            encoding='utf-8',
            newline='\n',
        )
        py_shim.chmod(py_shim.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        env['PATH'] = str(shim_dir) + os.pathsep + env.get('PATH', '')
        env.update(env_overrides)
        return subprocess.run(
            [self.BASH, (work_dir / 'template' / 'build.sh').as_posix(), *args],
            cwd=str(work_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def _setup_workspace(self, tmp, real_pak=False):
        root = pathlib.Path(tmp)
        tpl = root / 'template'
        tpl.mkdir()
        # Preserve LF endings when copying build.sh
        (tpl / 'build.sh').write_bytes(BUILD_SH.read_bytes())
        shutil.copytree(Q2SMOKE_DIR, tpl / 'q2smoke')
        log_file = root / 'calls.tsv'
        tools_q1 = root / 'ericw_q1'
        tools_q2 = root / 'ericw_q2'
        qmap_dir = root / 'qmap_stub'
        self._make_stub_tools(tools_q1, 'q1tools', log_file)
        self._make_stub_tools(tools_q2, 'q2tools', log_file)
        self._make_stub_qmap(qmap_dir, log_file, real_pak=real_pak)
        return root, tools_q1, tools_q2, qmap_dir, log_file

    def _read_calls(self, log_file):
        if not log_file.is_file():
            return []
        return [line.split('\t') for line in log_file.read_text(encoding='utf-8').splitlines() if line]

    def test_q2_uses_ericw_q2_flags_minlight_and_skips_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, tools_q1, tools_q2, qmap_dir, log_file = self._setup_workspace(tmp)
            res = self._run_build(
                root,
                ['template/q2smoke/maps/smoke.map'],
                {
                    'GAME': 'q2',
                    'ERICW': tools_q1.as_posix(),
                    'ERICW_Q2': tools_q2.as_posix(),
                    'QMAP_CORE': qmap_dir.as_posix(),
                    'TEXCHECK': '1',
                },
            )
            self.assertEqual(res.returncode, 0, msg=f'stdout={res.stdout!r}\nstderr={res.stderr!r}')
            calls = self._read_calls(log_file)
            self.assertEqual(len(calls), 6, f'Expected qbsp/vis/light/vprofile/texcheck/pak in Q2 explicit-map mode with TEXCHECK=1, got {calls}')
            qbsp_call, vis_call, light_call, vp_call, tc_call, pak_call = calls

            self.assertEqual(qbsp_call[:2], ['q2tools', 'qbsp'])
            self.assertIn('-q2bsp', qbsp_call)
            self.assertIn('-nodefaultpaths', qbsp_call)
            self.assertIn('-path', qbsp_call)
            self.assertEqual(qbsp_call[qbsp_call.index('-path') + 1], '..')

            self.assertEqual(vis_call[:2], ['q2tools', 'vis'])
            self.assertIn('-nodefaultpaths', vis_call)
            self.assertEqual(vis_call[vis_call.index('-path') + 1], '..')

            self.assertEqual(light_call[:2], ['q2tools', 'light'])
            self.assertIn('-nodefaultpaths', light_call)
            self.assertEqual(light_call[light_call.index('-path') + 1], '..')
            self.assertIn('-minlight', light_call)
            minlight = float(light_call[light_call.index('-minlight') + 1])
            self.assertGreater(minlight, 0.0)
            self.assertLessEqual(minlight, 1.0)

            self.assertEqual(vp_call, ['qmap', 'vprofile.py', 'smoke.bsp', '--check', '--targets', '--ref', 'auto'])
            self.assertEqual(tc_call, ['qmap', 'texcheck.py', 'smoke.map', '--bsp', 'smoke.bsp', '--path', '..', '--report', 'smoke.texcheck.json'])
            self.assertEqual(pak_call, ['qmap', 'pak.py', 'pack', 'smoke.bsp', '--path', '..'])
            self.assertIn('SKIP: check.py', res.stdout)
            self.assertNotIn('SKIP: vprofile.py', res.stdout)
            self.assertNotIn('SKIP: texcheck.py', res.stdout)

    def test_q2_falls_back_to_ericw_when_ericw_q2_unset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, tools_q1, _tools_q2, qmap_dir, log_file = self._setup_workspace(tmp)
            res = self._run_build(
                root,
                ['template/q2smoke/maps/smoke.map'],
                {
                    'GAME': 'q2',
                    'ERICW': tools_q1.as_posix(),
                    'QMAP_CORE': qmap_dir.as_posix(),
                    'VPROFILE': '0',
                },
            )
            self.assertEqual(res.returncode, 0, msg=f'stdout={res.stdout!r}\nstderr={res.stderr!r}')
            calls = self._read_calls(log_file)
            self.assertEqual([c[0] for c in calls], ['q1tools', 'q1tools', 'q1tools', 'qmap'])
            self.assertEqual(calls[3][:3], ['qmap', 'pak.py', 'pack'])
            self.assertIn('SKIP: check.py', res.stdout)
            self.assertNotIn('SKIP: vprofile.py', res.stdout)

    def test_q2_rejects_out_of_range_minlight_and_unknown_game(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, tools_q1, tools_q2, qmap_dir, _log_file = self._setup_workspace(tmp)
            bad_ml = self._run_build(
                root,
                ['template/q2smoke/maps/smoke.map'],
                {
                    'GAME': 'q2',
                    'ERICW_Q2': tools_q2.as_posix(),
                    'QMAP_CORE': qmap_dir.as_posix(),
                    'Q2_MINLIGHT': '5',
                },
            )
            self.assertNotEqual(bad_ml.returncode, 0)
            self.assertIn('0..1', bad_ml.stderr)

            bad_game = self._run_build(
                root,
                ['template/q2smoke/maps/smoke.map'],
                {
                    'GAME': 'q3',
                    'ERICW': tools_q1.as_posix(),
                    'QMAP_CORE': qmap_dir.as_posix(),
                },
            )
            self.assertNotEqual(bad_game.returncode, 0)
            self.assertIn("Unsupported GAME='q3'", bad_game.stderr)

    def test_q2_without_map_arg_runs_template_generator_and_check_py(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, tools_q1, tools_q2, qmap_dir, log_file = self._setup_workspace(tmp)
            tpl = root / 'template'
            (tpl / '_core.py').write_text("NAME = 'demo_b1'\n", encoding='utf-8')
            for part in ('_layout.py', '_itemh.py', '_items.py'):
                (tpl / part).write_text('', encoding='utf-8')
            (tpl / '_out.py').write_text(
                'import json, os, pathlib\n'
                'assert os.environ.get("GAME") == "q2", os.environ.get("GAME")\n'
                'pathlib.Path(NAME + ".map").write_text("{\\n}\\n", encoding="utf-8")\n'
                'pathlib.Path(NAME + ".json").write_text(json.dumps({"game": "q2"}), encoding="utf-8")\n',
                encoding='utf-8',
            )
            res = self._run_build(
                root,
                [],
                {
                    'GAME': 'q2',
                    'ERICW': tools_q1.as_posix(),
                    'ERICW_Q2': tools_q2.as_posix(),
                    'QMAP_CORE': qmap_dir.as_posix(),
                },
            )
            self.assertEqual(res.returncode, 0, msg=f'stdout={res.stdout!r}\nstderr={res.stderr!r}')
            self.assertTrue((tpl / 'gen_map.py').is_file())
            calls = self._read_calls(log_file)
            self.assertEqual(len(calls), 6, f'Expected qbsp/vis/light/check.py/vprofile.py/pak.py in Q2 generator mode, got {calls}')
            qbsp_call, vis_call, light_call, check_call, vp_call, pak_call = calls
            self.assertEqual(qbsp_call[:2], ['q2tools', 'qbsp'])
            self.assertIn('-q2bsp', qbsp_call)
            self.assertEqual(vis_call[:2], ['q2tools', 'vis'])
            self.assertEqual(light_call[:2], ['q2tools', 'light'])
            self.assertEqual(check_call, ['qmap', 'check.py', 'demo_b1.json', '--game', 'q2'])
            self.assertEqual(vp_call, ['qmap', 'vprofile.py', 'demo_b1.bsp', '--check', '--targets', '--ref', 'auto'])
            self.assertEqual(pak_call, ['qmap', 'pak.py', 'pack', 'demo_b1.bsp', '--path', '.', '--json', 'demo_b1.json'])
            self.assertNotIn('SKIP: vprofile.py', res.stdout)

    def test_q2_path_defaults_to_dot_when_textures_beside_map(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _tools_q1, tools_q2, qmap_dir, log_file = self._setup_workspace(tmp)
            flat = root / 'flatmap'
            (flat / 'textures' / 'bktex').mkdir(parents=True)
            shutil.copy(Q2SMOKE_DIR / 'maps' / 'smoke.map', flat / 'demo.map')
            res = self._run_build(
                root,
                ['flatmap/demo.map'],
                {
                    'GAME': 'q2',
                    'ERICW_Q2': tools_q2.as_posix(),
                    'QMAP_CORE': qmap_dir.as_posix(),
                },
            )
            self.assertEqual(res.returncode, 0, msg=f'stdout={res.stdout!r}\nstderr={res.stderr!r}')
            qbsp_call = self._read_calls(log_file)[0]
            self.assertEqual(qbsp_call[qbsp_call.index('-path') + 1], '.')

    def test_q2_explicit_path_and_minlight_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _tools_q1, tools_q2, qmap_dir, log_file = self._setup_workspace(tmp)
            custom_tex = root / 'custom_assets'
            custom_tex.mkdir()
            res = self._run_build(
                root,
                ['template/q2smoke/maps/smoke.map'],
                {
                    'GAME': 'q2',
                    'ERICW_Q2': tools_q2.as_posix(),
                    'QMAP_CORE': qmap_dir.as_posix(),
                    'Q2_PATH': 'custom_assets',
                    'Q2_MINLIGHT': '0.12',
                },
            )
            self.assertEqual(res.returncode, 0, msg=f'stdout={res.stdout!r}\nstderr={res.stderr!r}')
            qbsp_call, vis_call, light_call, vp_call, pak_call = self._read_calls(log_file)
            self.assertEqual(vp_call[:2], ['qmap', 'vprofile.py'])
            self.assertEqual(pak_call[:3], ['qmap', 'pak.py', 'pack'])
            self.assertTrue(
                pak_call[pak_call.index('--path') + 1].replace('\\', '/').endswith('/custom_assets'),
                f'Expected pak.py --path to resolve to custom_assets, got {pak_call}',
            )
            self.assertTrue(qbsp_call[qbsp_call.index('-path') + 1].endswith('/custom_assets'))
            self.assertEqual(
                qbsp_call[qbsp_call.index('-path') + 1],
                vis_call[vis_call.index('-path') + 1],
            )
            self.assertEqual(
                qbsp_call[qbsp_call.index('-path') + 1],
                light_call[light_call.index('-path') + 1],
            )
            self.assertEqual(light_call[light_call.index('-minlight') + 1], '0.12')

    def test_build_map_env_works_and_unrelated_map_env_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _tools_q1, tools_q2, qmap_dir, log_file = self._setup_workspace(tmp)
            tpl = root / 'template'
            (tpl / '_core.py').write_text("NAME = 'demo_b1'\n", encoding='utf-8')
            for part in ('_layout.py', '_itemh.py', '_items.py'):
                (tpl / part).write_text('', encoding='utf-8')
            (tpl / '_out.py').write_text(
                'import pathlib\n'
                'pathlib.Path(NAME + ".map").write_text("{\\n}\\n", encoding="utf-8")\n'
                'pathlib.Path(NAME + ".json").write_text("{}", encoding="utf-8")\n',
                encoding='utf-8',
            )
            # Unrelated MAP env var must not redirect build.sh away from template generator
            ignored = self._run_build(
                root,
                [],
                {
                    'GAME': 'q2',
                    'ERICW_Q2': tools_q2.as_posix(),
                    'QMAP_CORE': qmap_dir.as_posix(),
                    'MAP': 'template/q2smoke/maps/smoke.map',
                },
            )
            self.assertEqual(ignored.returncode, 0, msg=f'stdout={ignored.stdout!r}\nstderr={ignored.stderr!r}')
            calls_ign = self._read_calls(log_file)
            self.assertTrue(
                calls_ign[0][-1].startswith('/') and calls_ign[0][-1].endswith('/template/demo_b1.map'),
                f'Unrelated MAP env var must be ignored (expected absolute template/demo_b1.map), got {calls_ign[0][-1]!r}',
            )
            log_file.unlink()

            # BUILD_MAP env var is honored explicitly
            ok = self._run_build(
                root,
                [],
                {
                    'GAME': 'q2',
                    'ERICW_Q2': tools_q2.as_posix(),
                    'QMAP_CORE': qmap_dir.as_posix(),
                    'BUILD_MAP': 'template/q2smoke/maps/smoke.map',
                },
            )
            self.assertEqual(ok.returncode, 0, msg=f'stdout={ok.stdout!r}\nstderr={ok.stderr!r}')
            calls_ok = self._read_calls(log_file)
            self.assertEqual(len(calls_ok), 5)
            self.assertTrue(
                calls_ok[0][-1].startswith('/') and calls_ok[0][-1].endswith('/template/q2smoke/maps/smoke.map'),
                f'Expected absolute smoke.map path, got {calls_ok[0][-1]!r}',
            )
            self.assertEqual(calls_ok[3], ['qmap', 'vprofile.py', 'smoke.bsp', '--check', '--targets', '--ref', 'auto'])
            self.assertEqual(calls_ok[4], ['qmap', 'pak.py', 'pack', 'smoke.bsp', '--path', '..'])

    def test_q1_default_unchanged_and_ignores_ericw_q2(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, tools_q1, tools_q2, qmap_dir, log_file = self._setup_workspace(tmp)
            tpl = root / 'template'
            (tpl / '_core.py').write_text("NAME = 'demo_b1'\n", encoding='utf-8')
            for part in ('_layout.py', '_itemh.py', '_items.py'):
                (tpl / part).write_text('', encoding='utf-8')
            (tpl / '_out.py').write_text(
                'import pathlib\n'
                'pathlib.Path(NAME + ".map").write_text("{\\n}\\n", encoding="utf-8")\n'
                'pathlib.Path(NAME + ".json").write_text("{}", encoding="utf-8")\n',
                encoding='utf-8',
            )
            res = self._run_build(
                root,
                [],
                {
                    'ERICW': tools_q1.as_posix(),
                    'ERICW_Q2': tools_q2.as_posix(),
                    'QMAP_CORE': qmap_dir.as_posix(),
                },
            )
            self.assertEqual(res.returncode, 0, msg=f'stdout={res.stdout!r}\nstderr={res.stderr!r}')
            calls = self._read_calls(log_file)
            self.assertEqual(len(calls), 5, f'Expected qbsp/vis/light/check/vprofile, got {calls}')
            qbsp_call, vis_call, light_call, check_call, vp_call = calls
            self.assertEqual(qbsp_call[:2], ['q1tools', 'qbsp'])
            self.assertNotIn('-q2bsp', qbsp_call)
            self.assertNotIn('-nodefaultpaths', qbsp_call)
            self.assertEqual(vis_call[:2], ['q1tools', 'vis'])
            self.assertEqual(light_call[:2], ['q1tools', 'light'])
            self.assertEqual(light_call[light_call.index('-minlight') + 1], '5')
            self.assertEqual(check_call[:2], ['qmap', 'check.py'])
            self.assertEqual(vp_call, ['qmap', 'vprofile.py', 'demo_b1.bsp', '--check', '--targets', '--ref', 'auto'])

    def test_vprofile_ref_defaults_to_auto_honors_core_ref_and_env_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, tools_q1, _tools_q2, qmap_dir, log_file = self._setup_workspace(tmp)
            tpl = root / 'template'
            for part in ('_layout.py', '_itemh.py', '_items.py'):
                (tpl / part).write_text('', encoding='utf-8')
            (tpl / '_out.py').write_text(
                'import pathlib\n'
                'pathlib.Path(NAME + ".map").write_text("{\\n}\\n", encoding="utf-8")\n'
                'pathlib.Path(NAME + ".json").write_text("{}", encoding="utf-8")\n',
                encoding='utf-8',
            )

            # 1. _core.py REF = 'large' is forwarded and unrelated REF env var is ignored
            (tpl / '_core.py').write_text("NAME = 'demo_b1'\nREF = 'large'\n", encoding='utf-8')
            res_core = self._run_build(
                root,
                [],
                {
                    'ERICW': tools_q1.as_posix(),
                    'QMAP_CORE': qmap_dir.as_posix(),
                    'REF': 'refs/heads/main',
                },
            )
            self.assertEqual(res_core.returncode, 0, msg=f'stdout={res_core.stdout!r}\nstderr={res_core.stderr!r}')
            self.assertEqual(
                self._read_calls(log_file)[-1],
                ['qmap', 'vprofile.py', 'demo_b1.bsp', '--check', '--targets', '--ref', 'large'],
            )
            log_file.unlink()

            # 2. VPROFILE_REF env var overrides _core.py REF
            res_env = self._run_build(
                root,
                [],
                {
                    'ERICW': tools_q1.as_posix(),
                    'QMAP_CORE': qmap_dir.as_posix(),
                    'VPROFILE_REF': 'duel',
                },
            )
            self.assertEqual(res_env.returncode, 0, msg=f'stdout={res_env.stdout!r}\nstderr={res_env.stderr!r}')
            self.assertEqual(
                self._read_calls(log_file)[-1],
                ['qmap', 'vprofile.py', 'demo_b1.bsp', '--check', '--targets', '--ref', 'duel'],
            )
            log_file.unlink()

            # 3. Double-quoted REF in _core.py also works
            (tpl / '_core.py').write_text('NAME = \'demo_b1\'\nREF = "duel"\n', encoding='utf-8')
            res_dq = self._run_build(
                root,
                [],
                {
                    'ERICW': tools_q1.as_posix(),
                    'QMAP_CORE': qmap_dir.as_posix(),
                },
            )
            self.assertEqual(res_dq.returncode, 0, msg=f'stdout={res_dq.stdout!r}\nstderr={res_dq.stderr!r}')
            self.assertEqual(
                self._read_calls(log_file)[-1],
                ['qmap', 'vprofile.py', 'demo_b1.bsp', '--check', '--targets', '--ref', 'duel'],
            )
            log_file.unlink()

            # 3b. Q2 VPROFILE_REF values (q2duel, q2dm) pass through build.sh in GAME=q2 mode
            for q2_ref in ('q2duel', 'q2dm'):
                res_q2ref = self._run_build(
                    root,
                    [],
                    {
                        'GAME': 'q2',
                        'ERICW_Q2': _tools_q2.as_posix(),
                        'QMAP_CORE': qmap_dir.as_posix(),
                        'VPROFILE_REF': q2_ref,
                        'PAK': '0',
                    },
                )
                self.assertEqual(res_q2ref.returncode, 0, msg=f'ref={q2_ref} stderr={res_q2ref.stderr!r}')
                self.assertEqual(
                    self._read_calls(log_file)[-1],
                    ['qmap', 'vprofile.py', 'demo_b1.bsp', '--check', '--targets', '--ref', q2_ref],
                )
                log_file.unlink()

            # 4. Invalid VPROFILE_REF fails fast when --targets runs (Q1 arena and Q2), before qbsp
            for label, extra_env in (
                ('q1_arena', {'ERICW': tools_q1.as_posix()}),
                ('q2', {'GAME': 'q2', 'ERICW_Q2': _tools_q2.as_posix()}),
            ):
                with self.subTest(case=label):
                    res_bad = self._run_build(
                        root,
                        [],
                        {
                            **extra_env,
                            'QMAP_CORE': qmap_dir.as_posix(),
                            'VPROFILE_REF': 'bogus',
                        },
                    )
                    self.assertNotEqual(res_bad.returncode, 0)
                    self.assertIn("Unsupported VPROFILE_REF='bogus'", res_bad.stderr)
                    self.assertFalse(log_file.exists(), f'{label} should fail before invoking qbsp')

            # 5. Stray VPROFILE_REF does not fail builds where --targets does not run
            for label, extra_env in (
                ('vprofile_disabled', {'VPROFILE': '0'}),
                ('mode_sp', {'MODE': 'sp'}),
                ('mode_race', {'MODE': 'race'}),
                ('q2_vprofile_disabled', {'GAME': 'q2', 'ERICW_Q2': _tools_q2.as_posix(), 'VPROFILE': '0'}),
            ):
                with self.subTest(case=label):
                    res_skip = self._run_build(
                        root,
                        [],
                        {
                            'ERICW': tools_q1.as_posix(),
                            'QMAP_CORE': qmap_dir.as_posix(),
                            'VPROFILE_REF': 'bogus',
                            **extra_env,
                        },
                    )
                    self.assertEqual(
                        res_skip.returncode, 0,
                        msg=f'{label}: stdout={res_skip.stdout!r}\nstderr={res_skip.stderr!r}',
                    )
                    log_file.unlink()

    def test_q2_relative_q2_path_preserves_custom_wal_json_light_value(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _tools_q1, tools_q2, qmap_dir, _log_file = self._setup_workspace(tmp)
            tpl = root / 'template'
            for fname in ('_core.py', '_layout.py', '_itemh.py', '_items.py', '_out.py'):
                (tpl / fname).write_bytes((REPO_ROOT / 'template' / fname).read_bytes())
            tex_dir = root / 'assets' / 'textures' / 'bktex'
            tex_dir.mkdir(parents=True)
            (tex_dir / 'bk_wlamp.wal_json').write_text(
                json.dumps({'contents': 'SOLID', 'flags': ['LIGHT'], 'value': 555}) + '\n',
                encoding='utf-8',
            )
            res = self._run_build(
                root,
                [],
                {
                    'GAME': 'q2',
                    'ERICW_Q2': tools_q2.as_posix(),
                    'QMAP_CORE': qmap_dir.as_posix(),
                    'Q2_PATH': 'assets',
                },
            )
            self.assertEqual(res.returncode, 0, msg=f'stdout={res.stdout!r}\nstderr={res.stderr!r}')
            map_text = (tpl / 'mymap_b1.map').read_text(encoding='utf-8')
            # Only decorative non-solid wall lamps in worldspawn carry MIST|DETAIL overrides;
            # solid func_button faces omit trailing ints so qbsp reads .wal_json directly.
            world_block = map_text.split('\n}\n{\n"classname"', 1)[0]
            wlamp_lines = [ln for ln in world_block.splitlines() if 'bktex/bk_wlamp ' in ln]
            self.assertTrue(wlamp_lines, 'Expected bktex/bk_wlamp decorative faces in generated Q2 .map')
            for ln in wlamp_lines:
                self.assertTrue(
                    ln.endswith(' 134217792 1 555'),
                    f'Relative Q2_PATH lost custom bk_wlamp value=555: {ln!r}',
                )

    def test_q2_pak_default_includes_bsp_pngs_optional_env_excludes_wal_json_and_is_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _tools_q1, tools_q2, qmap_dir, _log_file = self._setup_workspace(tmp, real_pak=True)
            # Add an unrelated texture directory to confirm only the map's TEXSET is packaged
            stale_dir = root / 'template' / 'q2smoke' / 'textures' / 'unrelated'
            stale_dir.mkdir(parents=True)
            (stale_dir / 'stale.png').write_bytes(b'\x89PNG\r\n\x1a\nSTALE')

            res1 = self._run_build(
                root,
                ['template/q2smoke/maps/smoke.map'],
                {
                    'GAME': 'q2',
                    'ERICW_Q2': tools_q2.as_posix(),
                    'QMAP_CORE': qmap_dir.as_posix(),
                },
            )
            self.assertEqual(res1.returncode, 0, msg=f'stdout={res1.stdout!r}\nstderr={res1.stderr!r}')
            pak_path = root / 'template' / 'q2smoke' / 'maps' / 'smoke.pak'
            self.assertTrue(pak_path.is_file(), 'Expected GAME=q2 build.sh to emit smoke.pak by default')
            pak_bytes_1 = pak_path.read_bytes()

            entries = pak.read_pak(pak_path)
            self.assertEqual(entries, episode.read_pak(pak_path))
            names = [e['name'] for e in entries]
            self.assertEqual(names, sorted(names), 'PACK entries must be deterministically sorted')
            expected_pngs = sorted(
                f'textures/bktex/{p.name}'
                for p in (Q2SMOKE_DIR / 'textures' / 'bktex').glob('*.png')
            )
            self.assertEqual(names, sorted(['maps/smoke.bsp', *expected_pngs]))
            self.assertFalse(any(n.endswith('.wal_json') for n in names))
            self.assertFalse(any('unrelated/' in n for n in names))
            self.assertFalse(any(n.startswith('env/') for n in names), 'Stock unit1_ skybox must be omitted when absent locally')

            bsp_path = root / 'template' / 'q2smoke' / 'maps' / 'smoke.bsp'
            self.assertEqual(pak.read_pak_member(pak_path, 'maps/smoke.bsp'), bsp_path.read_bytes())
            for png_arc in expected_pngs:
                disk_png = Q2SMOKE_DIR / png_arc
                self.assertEqual(pak.read_pak_member(pak_path, png_arc), disk_png.read_bytes())

            # Second run must produce byte-for-byte identical .pak output
            res2 = self._run_build(
                root,
                ['template/q2smoke/maps/smoke.map'],
                {
                    'GAME': 'q2',
                    'ERICW_Q2': tools_q2.as_posix(),
                    'QMAP_CORE': qmap_dir.as_posix(),
                },
            )
            self.assertEqual(res2.returncode, 0, msg=f'stdout={res2.stdout!r}\nstderr={res2.stderr!r}')
            self.assertEqual(pak_path.read_bytes(), pak_bytes_1, 'Repeated Q2 .pak builds must be byte-for-byte identical')

            # Local custom env/<SKY>* skybox files are included while unrelated env/ files are excluded
            env_dir = root / 'template' / 'q2smoke' / 'env'
            env_dir.mkdir()
            for suffix in ('bk', 'dn', 'ft', 'lf', 'rt', 'up'):
                (env_dir / f'unit1_{suffix}.tga').write_bytes(f'TGA_{suffix}'.encode('ascii'))
            (env_dir / 'other_bk.tga').write_bytes(b'OTHER_SKY')
            res3 = self._run_build(
                root,
                ['template/q2smoke/maps/smoke.map'],
                {
                    'GAME': 'q2',
                    'ERICW_Q2': tools_q2.as_posix(),
                    'QMAP_CORE': qmap_dir.as_posix(),
                },
            )
            self.assertEqual(res3.returncode, 0, msg=f'stdout={res3.stdout!r}\nstderr={res3.stderr!r}')
            names_with_sky = [e['name'] for e in pak.read_pak(pak_path)]
            self.assertEqual(names_with_sky, sorted(names_with_sky))
            for suffix in ('bk', 'dn', 'ft', 'lf', 'rt', 'up'):
                self.assertIn(f'env/unit1_{suffix}.tga', names_with_sky)
                self.assertEqual(
                    pak.read_pak_member(pak_path, f'env/unit1_{suffix}.tga'),
                    f'TGA_{suffix}'.encode('ascii'),
                )
            self.assertNotIn('env/other_bk.tga', names_with_sky)

    def test_q2_per_map_texset_core_none_and_env_override_in_build_sh(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _tools_q1, tools_q2, qmap_dir, _log_file = self._setup_workspace(tmp, real_pak=True)
            tpl = root / 'template'
            for fname in ('_core.py', '_layout.py', '_itemh.py', '_items.py', '_out.py'):
                (tpl / fname).write_bytes((REPO_ROOT / 'template' / fname).read_bytes())

            # Populate textures for three sets: default bktex, custom per-map 'forge', and map-name 'q2_citadel'
            for tset, marker in (('bktex', b'BK'), ('forge', b'FG'), ('q2_citadel', b'CT'), ('envset', b'EV')):
                tdir = tpl / 'textures' / tset
                tdir.mkdir(parents=True, exist_ok=True)
                (tdir / 'bk_z0_wall.png').write_bytes(b'\x89PNG\r\n\x1a\n' + marker)
                (tdir / 'bk_z0_wall.wal_json').write_text('{"contents": "SOLID", "flags": [], "value": 0}\n', encoding='utf-8')
            env_dir = tpl / 'env'
            env_dir.mkdir()
            (env_dir / 'dusk_up.png').write_bytes(b'DUSK_UP')
            (env_dir / 'other_up.png').write_bytes(b'OTHER_UP')

            # 1. Per-map TEXSET = 'forge' + SKY = 'dusk_' in _core.py
            orig_core = (tpl / '_core.py').read_text(encoding='utf-8')
            core_forge = orig_core.replace("NAME = 'mymap_b1'", "NAME = 'q2_citadel'").replace(
                "TEXSET = 'bktex'", "TEXSET = 'forge'"
            ).replace("SKY = 'unit1_'", "SKY = 'dusk_'")
            (tpl / '_core.py').write_text(core_forge, encoding='utf-8')
            res1 = self._run_build(
                root,
                [],
                {
                    'GAME': 'q2',
                    'ERICW_Q2': tools_q2.as_posix(),
                    'QMAP_CORE': qmap_dir.as_posix(),
                },
            )
            self.assertEqual(res1.returncode, 0, msg=f'stdout={res1.stdout!r}\nstderr={res1.stderr!r}')
            pak_file = tpl / 'q2_citadel.pak'
            self.assertTrue(pak_file.is_file())
            names1 = [e['name'] for e in pak.read_pak(pak_file)]
            self.assertEqual(names1, ['env/dusk_up.png', 'maps/q2_citadel.bsp', 'textures/forge/bk_z0_wall.png'])
            self.assertIn('forge/bk_z0_wall', (tpl / 'q2_citadel.map').read_text(encoding='utf-8'))
            self.assertEqual(json.loads((tpl / 'q2_citadel.json').read_text(encoding='utf-8'))['texset'], 'forge')

            # 2. Per-map TEXSET = None defaults to NAME ('q2_citadel')
            core_none = orig_core.replace("NAME = 'mymap_b1'", "NAME = 'q2_citadel'").replace(
                "TEXSET = 'bktex'", "TEXSET = None"
            )
            (tpl / '_core.py').write_text(core_none, encoding='utf-8')
            res2 = self._run_build(
                root,
                [],
                {
                    'GAME': 'q2',
                    'ERICW_Q2': tools_q2.as_posix(),
                    'QMAP_CORE': qmap_dir.as_posix(),
                },
            )
            self.assertEqual(res2.returncode, 0, msg=f'stdout={res2.stdout!r}\nstderr={res2.stderr!r}')
            names2 = [e['name'] for e in pak.read_pak(pak_file)]
            self.assertEqual(names2, ['maps/q2_citadel.bsp', 'textures/q2_citadel/bk_z0_wall.png'])
            self.assertIn('q2_citadel/bk_z0_wall', (tpl / 'q2_citadel.map').read_text(encoding='utf-8'))

            # 3. TEXSET / SKY env overrides apply to both gen_map.py and pak.py
            res3 = self._run_build(
                root,
                [],
                {
                    'GAME': 'q2',
                    'ERICW_Q2': tools_q2.as_posix(),
                    'QMAP_CORE': qmap_dir.as_posix(),
                    'TEXSET': 'envset',
                    'SKY': 'dusk_',
                },
            )
            self.assertEqual(res3.returncode, 0, msg=f'stdout={res3.stdout!r}\nstderr={res3.stderr!r}')
            names3 = [e['name'] for e in pak.read_pak(pak_file)]
            self.assertEqual(names3, ['env/dusk_up.png', 'maps/q2_citadel.bsp', 'textures/envset/bk_z0_wall.png'])
            self.assertIn('envset/bk_z0_wall', (tpl / 'q2_citadel.map').read_text(encoding='utf-8'))

    def test_q2_pak_opt_out_invalid_flag_and_55_byte_limit_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _tools_q1, tools_q2, qmap_dir, log_file = self._setup_workspace(tmp, real_pak=True)

            # PAK=0 skips packaging cleanly
            res_skip = self._run_build(
                root,
                ['template/q2smoke/maps/smoke.map'],
                {
                    'GAME': 'q2',
                    'ERICW_Q2': tools_q2.as_posix(),
                    'QMAP_CORE': qmap_dir.as_posix(),
                    'PAK': '0',
                },
            )
            self.assertEqual(res_skip.returncode, 0, msg=f'stdout={res_skip.stdout!r}\nstderr={res_skip.stderr!r}')
            self.assertFalse((root / 'template' / 'q2smoke' / 'maps' / 'smoke.pak').exists())
            log_file.unlink()

            # Invalid PAK value fails fast before invoking qbsp
            res_bad_pak = self._run_build(
                root,
                ['template/q2smoke/maps/smoke.map'],
                {
                    'GAME': 'q2',
                    'ERICW_Q2': tools_q2.as_posix(),
                    'QMAP_CORE': qmap_dir.as_posix(),
                    'PAK': 'maybe',
                },
            )
            self.assertNotEqual(res_bad_pak.returncode, 0)
            self.assertIn("Unsupported PAK='maybe'", res_bad_pak.stderr)
            self.assertFalse(log_file.exists(), 'Invalid PAK= should fail before invoking qbsp')

            # Archive path exceeding 55-byte PACK name[56] limit fails build.sh loudly
            long_png = root / 'template' / 'q2smoke' / 'textures' / 'bktex' / ('a' * 40 + '.png')
            long_png.write_bytes(b'\x89PNG\r\n\x1a\nLONG')
            res_long = self._run_build(
                root,
                ['template/q2smoke/maps/smoke.map'],
                {
                    'GAME': 'q2',
                    'ERICW_Q2': tools_q2.as_posix(),
                    'QMAP_CORE': qmap_dir.as_posix(),
                },
            )
            self.assertNotEqual(res_long.returncode, 0)
            self.assertIn('exceeds 55 bytes', res_long.stderr)
            self.assertFalse((root / 'template' / 'q2smoke' / 'maps' / 'smoke.pak').exists())

    def test_q2_stale_pak_removed_on_pak0_leak_and_pack_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _tools_q1, tools_q2, qmap_dir, _log_file = self._setup_workspace(tmp, real_pak=True)
            base_env = {
                'GAME': 'q2',
                'ERICW_Q2': tools_q2.as_posix(),
                'QMAP_CORE': qmap_dir.as_posix(),
            }
            pak_path = root / 'template' / 'q2smoke' / 'maps' / 'smoke.pak'

            # Seed an initial valid smoke.pak
            res_init = self._run_build(root, ['template/q2smoke/maps/smoke.map'], base_env)
            self.assertEqual(res_init.returncode, 0, msg=f'stdout={res_init.stdout!r}\nstderr={res_init.stderr!r}')
            self.assertTrue(pak_path.is_file())

            # 1. PAK=0 must remove the previous smoke.pak
            res_pak0 = self._run_build(root, ['template/q2smoke/maps/smoke.map'], {**base_env, 'PAK': '0'})
            self.assertEqual(res_pak0.returncode, 0, msg=f'stdout={res_pak0.stdout!r}\nstderr={res_pak0.stderr!r}')
            self.assertFalse(pak_path.exists(), 'Stale smoke.pak survived a PAK=0 run')

            # 2. Failed pak.py (55-byte limit) must remove the previous smoke.pak
            res_reseed = self._run_build(root, ['template/q2smoke/maps/smoke.map'], base_env)
            self.assertEqual(res_reseed.returncode, 0)
            self.assertTrue(pak_path.is_file())
            long_png = root / 'template' / 'q2smoke' / 'textures' / 'bktex' / ('a' * 40 + '.png')
            long_png.write_bytes(b'\x89PNG\r\n\x1a\nLONG')
            res_fail_pack = self._run_build(root, ['template/q2smoke/maps/smoke.map'], base_env)
            self.assertNotEqual(res_fail_pack.returncode, 0)
            self.assertIn('exceeds 55 bytes', res_fail_pack.stderr)
            self.assertFalse(pak_path.exists(), 'Stale smoke.pak survived a failed pak.py run')
            long_png.unlink()

            # 3. LEAK (.pts produced by qbsp) must remove the previous smoke.pak
            res_reseed2 = self._run_build(root, ['template/q2smoke/maps/smoke.map'], base_env)
            self.assertEqual(res_reseed2.returncode, 0)
            self.assertTrue(pak_path.is_file())
            qbsp_script = tools_q2 / 'qbsp' / 'qbsp'
            qbsp_script.write_text(
                qbsp_script.read_text(encoding='utf-8') + 'printf "0 0 0\\n" > "${base}.pts"\n',
                encoding='utf-8',
                newline='\n',
            )
            res_leak = self._run_build(root, ['template/q2smoke/maps/smoke.map'], base_env)
            self.assertNotEqual(res_leak.returncode, 0)
            self.assertIn('LEAK', res_leak.stdout)
            self.assertFalse(pak_path.exists(), 'Stale smoke.pak survived a LEAK build')

    def test_q2_explicit_map_mode_ignores_sky_and_texset_env_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _tools_q1, tools_q2, qmap_dir, _log_file = self._setup_workspace(tmp, real_pak=True)
            env_dir = root / 'template' / 'q2smoke' / 'env'
            env_dir.mkdir()
            (env_dir / 'unit1_rt.tga').write_bytes(b'UNIT1_RT')
            (env_dir / 'dusk_rt.tga').write_bytes(b'DUSK_RT')
            other_dir = root / 'template' / 'q2smoke' / 'textures' / 'other'
            other_dir.mkdir(parents=True)
            (other_dir / 'extra.png').write_bytes(b'EXTRA')

            res = self._run_build(
                root,
                ['template/q2smoke/maps/smoke.map'],
                {
                    'GAME': 'q2',
                    'ERICW_Q2': tools_q2.as_posix(),
                    'QMAP_CORE': qmap_dir.as_posix(),
                    'SKY': 'dusk_',
                    'TEXSET': 'other',
                },
            )
            self.assertEqual(res.returncode, 0, msg=f'stdout={res.stdout!r}\nstderr={res.stderr!r}')
            self.assertIn("ignoring SKY='dusk_'", res.stderr)
            self.assertIn("ignoring TEXSET='other'", res.stderr)
            pak_path = root / 'template' / 'q2smoke' / 'maps' / 'smoke.pak'
            names = [e['name'] for e in pak.read_pak(pak_path)]
            self.assertIn('env/unit1_rt.tga', names)
            self.assertNotIn('env/dusk_rt.tga', names)
            self.assertFalse(any(n.startswith('textures/other/') for n in names))
            self.assertTrue(any(n.startswith('textures/bktex/') for n in names))

    def test_q2_passes_absolute_map_and_bsp_paths_preventing_vfs_path_shadowing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _tools_q1, tools_q2, qmap_dir, log_file = self._setup_workspace(tmp)
            # Replace the stub qbsp with one modeling ericw-tools' fs::where(p, prefer_loose=false):
            # non-absolute map paths resolve against -path before cwd, while absolute paths open directly.
            resolved_log = root / 'resolved.txt'
            qbsp_script = tools_q2 / 'qbsp' / 'qbsp'
            qbsp_script.write_text(
                '#!/bin/bash\n'
                f'printf "q2tools\\tqbsp" >> "{log_file.as_posix()}"\n'
                f'for a in "$@"; do printf "\\t%s" "$a" >> "{log_file.as_posix()}"; done\n'
                f'printf "\\n" >> "{log_file.as_posix()}"\n'
                'search_path=""\n'
                'prev=""\n'
                'for a in "$@"; do\n'
                '    if [ "$prev" = "-path" ]; then search_path="$a"; fi\n'
                '    prev="$a"\n'
                'done\n'
                'map_arg="${!#}"\n'
                'resolved="$map_arg"\n'
                'case "$map_arg" in\n'
                '    /*|[A-Za-z]:/*|[A-Za-z]:\\\\*) ;;\n'
                '    *)\n'
                '        if [ -n "$search_path" ] && [ -f "$search_path/$map_arg" ]; then\n'
                '            resolved="$search_path/$map_arg"\n'
                '        fi\n'
                '        ;;\n'
                'esac\n'
                f'grep -oE "(LOCAL|SHADOW)_[A-Z_]+" "$resolved" | head -n 1 > "{resolved_log.as_posix()}"\n'
                'base="${map_arg%.map}"\n'
                'printf "IBSP\\x26\\x00\\x00\\x00" > "${base}.bsp"\n',
                encoding='utf-8',
                newline='\n',
            )
            qbsp_script.chmod(qbsp_script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

            smoke_dir = root / 'template' / 'q2smoke'
            local_smoke = smoke_dir / 'maps' / 'smoke.map'
            local_smoke.write_text(
                local_smoke.read_text(encoding='utf-8').replace('Q2 Smoke Room', 'LOCAL_SUB_MAP'),
                encoding='utf-8',
            )
            # 1. Auto-selected -path ".." with a same-named shadowing ../smoke.map
            (smoke_dir / 'smoke.map').write_text('{\n"classname" "worldspawn"\n"message" "SHADOW_PARENT_MAP"\n}\n', encoding='utf-8')
            res_parent = self._run_build(
                root,
                ['template/q2smoke/maps/smoke.map'],
                {
                    'GAME': 'q2',
                    'ERICW_Q2': tools_q2.as_posix(),
                    'QMAP_CORE': qmap_dir.as_posix(),
                    'PAK': '0',
                },
            )
            self.assertEqual(res_parent.returncode, 0, msg=f'stdout={res_parent.stdout!r}\nstderr={res_parent.stderr!r}')
            qbsp_call, vis_call, light_call, _vp_call = self._read_calls(log_file)
            self.assertEqual(qbsp_call[qbsp_call.index('-path') + 1], '..')
            self.assertTrue(
                qbsp_call[-1].startswith('/') and qbsp_call[-1].endswith('/template/q2smoke/maps/smoke.map'),
                f'qbsp must receive absolute local .map path, got {qbsp_call[-1]!r}',
            )
            self.assertTrue(
                vis_call[-1].startswith('/') and vis_call[-1].endswith('/template/q2smoke/maps/smoke.bsp'),
                f'vis must receive absolute local .bsp path, got {vis_call[-1]!r}',
            )
            self.assertTrue(
                light_call[-1].startswith('/') and light_call[-1].endswith('/template/q2smoke/maps/smoke.bsp'),
                f'light must receive absolute local .bsp path, got {light_call[-1]!r}',
            )
            self.assertEqual(resolved_log.read_text(encoding='utf-8').strip(), 'LOCAL_SUB_MAP')
            log_file.unlink()

            # 2. Explicit Q2_PATH containing a same-named shadowing smoke.map
            ext_assets = root / 'custom_assets'
            ext_assets.mkdir()
            (ext_assets / 'smoke.map').write_text('{\n"classname" "worldspawn"\n"message" "SHADOW_EXT_MAP"\n}\n', encoding='utf-8')
            res_ext = self._run_build(
                root,
                ['template/q2smoke/maps/smoke.map'],
                {
                    'GAME': 'q2',
                    'ERICW_Q2': tools_q2.as_posix(),
                    'QMAP_CORE': qmap_dir.as_posix(),
                    'Q2_PATH': 'custom_assets',
                    'PAK': '0',
                },
            )
            self.assertEqual(res_ext.returncode, 0, msg=f'stdout={res_ext.stdout!r}\nstderr={res_ext.stderr!r}')
            qbsp_ext, vis_ext, light_ext, _vp_ext = self._read_calls(log_file)
            self.assertTrue(qbsp_ext[-1].startswith('/') and qbsp_ext[-1].endswith('/template/q2smoke/maps/smoke.map'))
            self.assertTrue(vis_ext[-1].startswith('/') and vis_ext[-1].endswith('/template/q2smoke/maps/smoke.bsp'))
            self.assertTrue(light_ext[-1].startswith('/') and light_ext[-1].endswith('/template/q2smoke/maps/smoke.bsp'))
            self.assertEqual(resolved_log.read_text(encoding='utf-8').strip(), 'LOCAL_SUB_MAP')
            log_file.unlink()

            # 3. Generator mode with explicit Q2_PATH containing a same-named shadowing demo_b1.map
            tpl = root / 'template'
            (tpl / '_core.py').write_text("NAME = 'demo_b1'\n", encoding='utf-8')
            for part in ('_layout.py', '_itemh.py', '_items.py'):
                (tpl / part).write_text('', encoding='utf-8')
            (tpl / '_out.py').write_text(
                'import pathlib\n'
                'pathlib.Path(NAME + ".map").write_text(\'{\\n"classname" "worldspawn"\\n"message" "LOCAL_GEN_MAP"\\n}\\n\', encoding="utf-8")\n'
                'pathlib.Path(NAME + ".json").write_text("{\\"game\\": \\"q2\\"}", encoding="utf-8")\n',
                encoding='utf-8',
            )
            (ext_assets / 'demo_b1.map').write_text('{\n"classname" "worldspawn"\n"message" "SHADOW_GEN_MAP"\n}\n', encoding='utf-8')
            res_gen = self._run_build(
                root,
                [],
                {
                    'GAME': 'q2',
                    'ERICW_Q2': tools_q2.as_posix(),
                    'QMAP_CORE': qmap_dir.as_posix(),
                    'Q2_PATH': 'custom_assets',
                    'PAK': '0',
                },
            )
            self.assertEqual(res_gen.returncode, 0, msg=f'stdout={res_gen.stdout!r}\nstderr={res_gen.stderr!r}')
            qbsp_gen, vis_gen, light_gen, _check_gen, _vp_gen = self._read_calls(log_file)
            self.assertTrue(qbsp_gen[-1].startswith('/') and qbsp_gen[-1].endswith('/template/demo_b1.map'))
            self.assertTrue(vis_gen[-1].startswith('/') and vis_gen[-1].endswith('/template/demo_b1.bsp'))
            self.assertTrue(light_gen[-1].startswith('/') and light_gen[-1].endswith('/template/demo_b1.bsp'))
            self.assertEqual(resolved_log.read_text(encoding='utf-8').strip(), 'LOCAL_GEN_MAP')

    def test_q2_warns_when_q2_path_conflicts_with_local_textures_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _tools_q1, tools_q2, qmap_dir, _log_file = self._setup_workspace(tmp)
            flat = root / 'flatmap'
            (flat / 'textures' / 'bktex').mkdir(parents=True)
            shutil.copy(Q2SMOKE_DIR / 'maps' / 'smoke.map', flat / 'demo.map')
            ext_assets = root / 'ext_assets'
            (ext_assets / 'textures' / 'bktex').mkdir(parents=True)

            base_env = {
                'GAME': 'q2',
                'ERICW_Q2': tools_q2.as_posix(),
                'QMAP_CORE': qmap_dir.as_posix(),
                'PAK': '0',
            }

            # 1. Explicit Q2_PATH to a different dir while local textures/ exists -> warn on stderr
            res_conflict = self._run_build(
                root,
                ['flatmap/demo.map'],
                {**base_env, 'Q2_PATH': 'ext_assets'},
            )
            self.assertEqual(res_conflict.returncode, 0, msg=f'stdout={res_conflict.stdout!r}\nstderr={res_conflict.stderr!r}')
            self.assertIn('warning: Q2_PATH=', res_conflict.stderr)
            self.assertIn('local textures/ before -path', res_conflict.stderr)

            # 2. Explicit Q2_PATH pointing to the same dir as MAP_DIR -> no warning
            for same_path in ('flatmap', flat.as_posix()):
                with self.subTest(same_path=same_path):
                    res_same = self._run_build(
                        root,
                        ['flatmap/demo.map'],
                        {**base_env, 'Q2_PATH': same_path},
                    )
                    self.assertEqual(res_same.returncode, 0, msg=f'stdout={res_same.stdout!r}\nstderr={res_same.stderr!r}')
                    self.assertNotIn('local textures/ before -path', res_same.stderr)

            # 3. Q2_PATH unset while local textures/ exists -> no warning
            res_default = self._run_build(root, ['flatmap/demo.map'], base_env)
            self.assertEqual(res_default.returncode, 0, msg=f'stdout={res_default.stdout!r}\nstderr={res_default.stderr!r}')
            self.assertNotIn('local textures/ before -path', res_default.stderr)

            # 4. Explicit Q2_PATH when MAP_DIR has no local textures/ -> no warning
            res_no_local = self._run_build(
                root,
                ['template/q2smoke/maps/smoke.map'],
                {**base_env, 'Q2_PATH': 'ext_assets'},
            )
            self.assertEqual(res_no_local.returncode, 0, msg=f'stdout={res_no_local.stdout!r}\nstderr={res_no_local.stderr!r}')
            self.assertNotIn('local textures/ before -path', res_no_local.stderr)

    def test_q2_filters_harmless_bk_clip_warning_only_with_playerclip(self):
        for magic in (b'IBSP', b'QBSP'):
            with self.subTest(magic=magic), tempfile.TemporaryDirectory() as tmp:
                root, _tools_q1, tools_q2, qmap_dir, log_file = self._setup_workspace(tmp)
                bsp_fixture = root / 'fixture.bsp'
                _make_q2_bsp_with_clip_and_solid(bsp_fixture, magic=magic)
                qbsp_out = root / 'qbsp_output.txt'
                qbsp_script = tools_q2 / 'qbsp' / 'qbsp'
                qbsp_script.write_text(
                    qbsp_script.read_text(encoding='utf-8')
                    + f'cp "{bsp_fixture.as_posix()}" "${{base}}.bsp"\n'
                    + f'cat "{qbsp_out.as_posix()}"\n',
                    encoding='utf-8',
                    newline='\n',
                )
                base_env = {
                    'GAME': 'q2',
                    'ERICW_Q2': tools_q2.as_posix(),
                    'QMAP_CORE': qmap_dir.as_posix(),
                    'VPROFILE': '0',
                    'PAK': '0',
                }

                # 1. With PLAYERCLIP in qbsp.log and verified clip-only -verbose portal -> zero warnings printed
                qbsp_out.write_bytes(
                    b"       12 PLAYERCLIP | DETAIL brushes\n"
                    b"WARNING: Couldn't locate texture for skip\n"
                    b"WARNING: Couldn't locate texture for mycustom/bk_clip\n"
                    b"WARNING: Couldn't locate texture for nested/set/bk_clip\n"
                    b"WARNING: Couldn't locate texture for bk_clip\n"
                    b"WARNING: Couldn't locate texture for crlf_set/bk_clip\r\n"
                    b"couldn't find portal side at 64 0 0\n"
                    b"WARNING: 1 sides not found (use -verbose to display)\n"
                )
                res_clean = self._run_build(root, ['template/q2smoke/maps/smoke.map'], base_env)
                self.assertEqual(res_clean.returncode, 0, msg=f'stdout={res_clean.stdout!r}\nstderr={res_clean.stderr!r}')
                self.assertNotIn('WARNING:', res_clean.stdout)
                qbsp_call = self._read_calls(log_file)[0]
                self.assertIn('-verbose', qbsp_call)

                # 2. With PLAYERCLIP + verified clip-only drop, unrelated missing textures (incl. lookalikes) still warn
                qbsp_out.write_text(
                    "       12 PLAYERCLIP | DETAIL brushes\n"
                    "WARNING: Couldn't locate texture for mycustom/bk_clip\n"
                    "couldn't find portal side at 64 0 0\n"
                    "WARNING: 1 sides not found (use -verbose to display)\n"
                    "WARNING: Couldn't locate texture for mycustom/bk_clip_trim\n"
                    "WARNING: Couldn't locate texture for mycustom/bk_clip2\n"
                    "WARNING: Couldn't locate texture for mycustom/my_bk_clip\n"
                    "WARNING: Couldn't locate texture for mycustom/wall\n",
                    encoding='utf-8',
                    newline='\n',
                )
                res_mixed = self._run_build(root, ['template/q2smoke/maps/smoke.map'], base_env)
                self.assertEqual(res_mixed.returncode, 0, msg=f'stdout={res_mixed.stdout!r}\nstderr={res_mixed.stderr!r}')
                out_lines = [ln.strip() for ln in res_mixed.stdout.splitlines() if ln.strip().startswith('WARNING:')]
                self.assertEqual(
                    out_lines,
                    [
                        "WARNING: Couldn't locate texture for mycustom/bk_clip_trim",
                        "WARNING: Couldn't locate texture for mycustom/bk_clip2",
                        "WARNING: Couldn't locate texture for mycustom/my_bk_clip",
                        "WARNING: Couldn't locate texture for mycustom/wall",
                    ],
                )

                # 3. With PLAYERCLIP + mixed clip-only (64,0,0) and real solid drop (0,0,0) -> FAIL loudly on solid drop
                qbsp_out.write_text(
                    "       12 PLAYERCLIP | DETAIL brushes\n"
                    "couldn't find portal side at 64 0 0\n"
                    "couldn't find portal side at 0 0 0\n"
                    "WARNING: 2 sides not found (use -verbose to display)\n",
                    encoding='utf-8',
                    newline='\n',
                )
                res_solid_drop = self._run_build(root, ['template/q2smoke/maps/smoke.map'], base_env)
                self.assertEqual(res_solid_drop.returncode, 1, msg=f'stdout={res_solid_drop.stdout!r}\nstderr={res_solid_drop.stderr!r}')
                self.assertIn('dropped 1 solid/visible face(s)', res_solid_drop.stderr)
                self.assertIn('(0.00, 0.00, 0.00)', res_solid_drop.stderr)
                self.assertNotIn('(64.00, 0.00, 0.00)', res_solid_drop.stderr)

                # 4. With PLAYERCLIP + unverified sides not found (missing -verbose coords) -> fail safe (refuse to suppress)
                qbsp_out.write_text(
                    "       12 PLAYERCLIP | DETAIL brushes\n"
                    "WARNING: 29 sides not found (use -verbose to display)\n",
                    encoding='utf-8',
                    newline='\n',
                )
                res_unverified = self._run_build(root, ['template/q2smoke/maps/smoke.map'], base_env)
                self.assertEqual(res_unverified.returncode, 1, msg=f'stdout={res_unverified.stdout!r}\nstderr={res_unverified.stderr!r}')
                self.assertIn('cannot verify clip-only', res_unverified.stderr)

                # 5. Without PLAYERCLIP in qbsp.log, bk_clip missing-texture warns (0 drops), while sides-not-found fails loudly
                qbsp_out.write_text(
                    "       40 SOLID brushes\n"
                    "WARNING: Couldn't locate texture for skip\n"
                    "WARNING: Couldn't locate texture for mycustom/bk_clip\n"
                    "WARNING: Couldn't locate texture for mycustom/wall\n",
                    encoding='utf-8',
                    newline='\n',
                )
                res_no_clip_ok = self._run_build(root, ['template/q2smoke/maps/smoke.map'], base_env)
                self.assertEqual(res_no_clip_ok.returncode, 0, msg=f'stdout={res_no_clip_ok.stdout!r}\nstderr={res_no_clip_ok.stderr!r}')
                no_clip_lines = [ln.strip() for ln in res_no_clip_ok.stdout.splitlines() if ln.strip().startswith('WARNING:')]
                self.assertEqual(
                    no_clip_lines,
                    [
                        "WARNING: Couldn't locate texture for mycustom/bk_clip",
                        "WARNING: Couldn't locate texture for mycustom/wall",
                    ],
                )

                qbsp_out.write_text(
                    "       40 SOLID brushes\n"
                    "couldn't find portal side at 0 0 0\n"
                    "WARNING: 1 sides not found (use -verbose to display)\n",
                    encoding='utf-8',
                    newline='\n',
                )
                res_no_clip_drop = self._run_build(root, ['template/q2smoke/maps/smoke.map'], base_env)
                self.assertEqual(res_no_clip_drop.returncode, 1, msg=f'stdout={res_no_clip_drop.stdout!r}\nstderr={res_no_clip_drop.stderr!r}')
                self.assertIn('dropped visible face(s)', res_no_clip_drop.stderr)

    def test_q1_fails_on_dropped_faces_unless_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, tools_q1, _tools_q2, qmap_dir, log_file = self._setup_workspace(tmp)
            qbsp_out = root / 'qbsp_output.txt'
            qbsp_script = tools_q1 / 'qbsp' / 'qbsp'
            qbsp_script.write_text(
                qbsp_script.read_text(encoding='utf-8') + f'cat "{qbsp_out.as_posix()}"\n',
                encoding='utf-8',
                newline='\n',
            )
            base_env = {
                'GAME': 'q1',
                'ERICW': tools_q1.as_posix(),
                'QMAP_CORE': qmap_dir.as_posix(),
                'VPROFILE': '0',
            }
            qbsp_out.write_text(
                "couldn't find portal side at -855.58 -144.17 80\n"
                "WARNING: 1 sides not found (use -verbose to display)\n",
                encoding='utf-8',
                newline='\n',
            )
            res_fail = self._run_build(root, ['template/q2smoke/maps/smoke.map'], base_env)
            self.assertEqual(res_fail.returncode, 1, msg=f'stdout={res_fail.stdout!r}\nstderr={res_fail.stderr!r}')
            self.assertIn('dropped visible face(s)', res_fail.stderr)
            self.assertIn('-855.58 -144.17 80', res_fail.stderr)
            qbsp_call = self._read_calls(log_file)[0]
            self.assertIn('-verbose', qbsp_call)

            # Opt-in escape hatch ALLOW_DROPPED_FACES=1 still logs error to stderr but exits 0
            res_allow = self._run_build(
                root,
                ['template/q2smoke/maps/smoke.map'],
                {**base_env, 'ALLOW_DROPPED_FACES': '1'},
            )
            self.assertEqual(res_allow.returncode, 0, msg=f'stdout={res_allow.stdout!r}\nstderr={res_allow.stderr!r}')
            self.assertIn('dropped visible face(s)', res_allow.stderr)

    def test_texcheck_flags_passthrough_q1_and_q2_without_glob_expansion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, tools_q1, tools_q2, qmap_dir, log_file = self._setup_workspace(tmp)
            map_dir = root / 'template' / 'q2smoke' / 'maps'
            # Create decoy files matching wildcard globs to prove shell pathname expansion cannot occur
            (map_dir / 'foo_bronze_bar.txt').write_text('decoy', encoding='utf-8')
            (map_dir / 'fl_decoy.txt').write_text('decoy', encoding='utf-8')

            # 1. Q2 branch forwards unquoted and quoted wildcard globs literally
            res_q2 = self._run_build(
                root,
                ['template/q2smoke/maps/smoke.map'],
                {
                    'GAME': 'q2',
                    'ERICW_Q2': tools_q2.as_posix(),
                    'QMAP_CORE': qmap_dir.as_posix(),
                    'VPROFILE': '0',
                    'PAK': '0',
                    'TEXCHECK': '1',
                    'TEXCHECK_FLAGS': "--seamless-texture *bronze* --panel-texture 'fl_*' --wall-dark-threshold 6 --strict",
                },
            )
            self.assertEqual(res_q2.returncode, 0, msg=f'stdout={res_q2.stdout!r}\nstderr={res_q2.stderr!r}')
            tc_q2 = [c for c in self._read_calls(log_file) if c[:2] == ['qmap', 'texcheck.py']]
            self.assertEqual(len(tc_q2), 1, tc_q2)
            self.assertEqual(
                tc_q2[0],
                [
                    'qmap', 'texcheck.py', 'smoke.map', '--bsp', 'smoke.bsp',
                    '--path', '..', '--report', 'smoke.texcheck.json',
                    '--seamless-texture', '*bronze*', '--panel-texture', 'fl_*',
                    '--wall-dark-threshold', '6', '--strict',
                ],
            )

            # 2. Q1 branch forwards wildcard globs literally as well
            log_file.unlink()
            res_q1 = self._run_build(
                root,
                ['template/q2smoke/maps/smoke.map'],
                {
                    'GAME': 'q1',
                    'ERICW': tools_q1.as_posix(),
                    'QMAP_CORE': qmap_dir.as_posix(),
                    'VPROFILE': '0',
                    'TEXCHECK': '1',
                    'TEXCHECK_FLAGS': '--seamless-texture *bronze* --ignore wall-u-phase --strict',
                },
            )
            self.assertEqual(res_q1.returncode, 0, msg=f'stdout={res_q1.stdout!r}\nstderr={res_q1.stderr!r}')
            tc_q1 = [c for c in self._read_calls(log_file) if c[:2] == ['qmap', 'texcheck.py']]
            self.assertEqual(len(tc_q1), 1, tc_q1)
            self.assertEqual(
                tc_q1[0],
                [
                    'qmap', 'texcheck.py', 'smoke.map', '--bsp', 'smoke.bsp',
                    '--report', 'smoke.texcheck.json',
                    '--seamless-texture', '*bronze*', '--ignore', 'wall-u-phase', '--strict',
                ],
            )

            # 3. Whitespace-only TEXCHECK_FLAGS appends no empty arguments
            log_file.unlink()
            res_ws = self._run_build(
                root,
                ['template/q2smoke/maps/smoke.map'],
                {
                    'GAME': 'q1',
                    'ERICW': tools_q1.as_posix(),
                    'QMAP_CORE': qmap_dir.as_posix(),
                    'VPROFILE': '0',
                    'TEXCHECK': '1',
                    'TEXCHECK_FLAGS': '   ',
                },
            )
            self.assertEqual(res_ws.returncode, 0, msg=f'stdout={res_ws.stdout!r}\nstderr={res_ws.stderr!r}')
            tc_ws = [c for c in self._read_calls(log_file) if c[:2] == ['qmap', 'texcheck.py']]
            self.assertEqual(
                tc_ws[0],
                ['qmap', 'texcheck.py', 'smoke.map', '--bsp', 'smoke.bsp', '--report', 'smoke.texcheck.json'],
            )

            # 4. Malformed quoting in TEXCHECK_FLAGS fails clearly
            res_bad = self._run_build(
                root,
                ['template/q2smoke/maps/smoke.map'],
                {
                    'GAME': 'q1',
                    'ERICW': tools_q1.as_posix(),
                    'QMAP_CORE': qmap_dir.as_posix(),
                    'VPROFILE': '0',
                    'TEXCHECK': '1',
                    'TEXCHECK_FLAGS': "--seamless-texture '*unclosed",
                },
            )
            self.assertNotEqual(res_bad.returncode, 0)
            self.assertIn('Invalid TEXCHECK_FLAGS', res_bad.stderr)

            # 5. Setting TEXCHECK_FLAGS without TEXCHECK=1 prints a note and skips texcheck.py (Q1 & Q2)
            for game_mode, extra_env, flags_val in (
                ('q1', {'ERICW': tools_q1.as_posix()}, '--strict'),
                ('q2', {'ERICW_Q2': tools_q2.as_posix(), 'PAK': '0', 'TEXCHECK': '0'}, '--seamless-texture *bronze*'),
            ):
                log_file.unlink()
                res_ign = self._run_build(
                    root,
                    ['template/q2smoke/maps/smoke.map'],
                    {
                        'GAME': game_mode,
                        'QMAP_CORE': qmap_dir.as_posix(),
                        'VPROFILE': '0',
                        'TEXCHECK_FLAGS': flags_val,
                        **extra_env,
                    },
                )
                self.assertEqual(res_ign.returncode, 0, msg=f'{game_mode}: stdout={res_ign.stdout!r}\nstderr={res_ign.stderr!r}')
                self.assertEqual([c for c in self._read_calls(log_file) if c[:2] == ['qmap', 'texcheck.py']], [])
                self.assertIn(f"note: ignoring TEXCHECK_FLAGS='{flags_val}'", res_ign.stderr)

            # 6. Whitespace-only TEXCHECK_FLAGS without TEXCHECK=1 stays silent
            log_file.unlink()
            res_ws_ign = self._run_build(
                root,
                ['template/q2smoke/maps/smoke.map'],
                {
                    'GAME': 'q1',
                    'ERICW': tools_q1.as_posix(),
                    'QMAP_CORE': qmap_dir.as_posix(),
                    'VPROFILE': '0',
                    'TEXCHECK_FLAGS': '   ',
                },
            )
            self.assertEqual(res_ws_ign.returncode, 0, msg=f'stdout={res_ws_ign.stdout!r}\nstderr={res_ws_ign.stderr!r}')
            self.assertNotIn('ignoring TEXCHECK_FLAGS', res_ws_ign.stderr)


def _make_q2_bsp_with_clip_and_solid(path, *, magic=b'IBSP'):
    """Build a minimal Q2 BSP38 (`IBSP:38`/`QBSP:38`) with:
      - Plane 0 (x = 0): SOLID (x < 0) vs EMPTY (0 <= x < 64) -> visible solid boundary at (0, 0, 0)
      - Plane 1 (x = 64): EMPTY (0 <= x < 64) vs PLAYERCLIP|DETAIL (x >= 64) -> clip-only at (64, 0, 0)"""
    planes = (
        struct.pack('<ffffi', 1.0, 0.0, 0.0, 0.0, 0)
        + struct.pack('<ffffi', 1.0, 0.0, 0.0, 64.0, 0)
    )
    # Leaf 0: SOLID (1), Leaf 1: EMPTY (0), Leaf 2: PLAYERCLIP|DETAIL
    clip_contents = (1 << 16) | (1 << 27)
    if magic == b'QBSP':
        # QBSP node (44B): planenum, c0, c1, 6*f4 mins/maxs, 2*u4 faces
        nodes = (
            struct.pack('<iii6fII', 0, 1, ~0, 0, 0, 0, 0, 0, 0, 0, 0)
            + struct.pack('<iii6fII', 1, ~2, ~1, 0, 0, 0, 0, 0, 0, 0, 0)
        )
        # QBSP leaf (52B): contents, cluster, area, 6*f4 mins/maxs, 4*u4
        leafs = b''.join(
            struct.pack('<iii6f4I', c, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
            for c in (1, 0, clip_contents)
        )
    else:
        # IBSP node (28B): planenum, c0, c1, 6*i2 mins/maxs, 2*u2 faces
        nodes = (
            struct.pack('<iii6hHH', 0, 1, ~0, 0, 0, 0, 0, 0, 0, 0, 0)
            + struct.pack('<iii6hHH', 1, ~2, ~1, 0, 0, 0, 0, 0, 0, 0, 0)
        )
        # IBSP leaf (28B): contents, cluster, area, 6*i2 mins/maxs, 4*u2
        leafs = b''.join(
            struct.pack('<ihh6h4H', c, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
            for c in (1, 0, clip_contents)
        )
    # Model 0 (48B): mins(3f), maxs(3f), origin(3f), headnode(i), firstface(i), numfaces(i)
    models = struct.pack('<9fiii', *([0.0] * 9), 0, 0, 0)

    header_size = 8 + 19 * 8
    lumps = [(0, 0)] * 19
    body = bytearray()
    for idx, blob in ((1, planes), (4, nodes), (8, leafs), (13, models)):
        ofs = header_size + len(body)
        lumps[idx] = (ofs, len(blob))
        body.extend(blob)
    out = bytearray(struct.pack('<4sI', magic, 38))
    for ofs, length in lumps:
        out.extend(struct.pack('<II', ofs, length))
    out.extend(body)
    pathlib.Path(path).write_bytes(bytes(out))


def _make_minimal_q2_bsp(path, *, magic=b'IBSP', sky='unit1_', textures=('bktex/wall',)):
    """Build a minimal valid Q2 BSP38 (`IBSP:38`/`QBSP:38`) with entities & texinfo lumps."""
    ent_lines = ['{', '"classname" "worldspawn"']
    if sky is not None:
        ent_lines.append(f'"sky" "{sky}"')
    ent_lines.append('}')
    ent_bytes = ('\n'.join(ent_lines) + '\n\x00').encode('ascii')

    ti_buf = bytearray()
    for tname in textures:
        ti_buf.extend(struct.pack('<8fii32si', *(0.0,) * 8, 0, 0, tname.encode('ascii')[:31], -1))

    header_size = 8 + 19 * 8
    lumps = [(0, 0)] * 19
    ent_ofs = header_size
    lumps[0] = (ent_ofs, len(ent_bytes))
    ti_ofs = ent_ofs + len(ent_bytes)
    lumps[5] = (ti_ofs, len(ti_buf))

    out = bytearray()
    out.extend(struct.pack('<4sI', magic, 38))
    for ofs, length in lumps:
        out.extend(struct.pack('<II', ofs, length))
    out.extend(ent_bytes)
    out.extend(ti_buf)
    pathlib.Path(path).write_bytes(bytes(out))


class TestQ2PakPackaging(unittest.TestCase):
    def test_bsp38_auto_discovery_nested_texset_pruning_and_cli_inspect(self):
        for magic in (b'IBSP', b'QBSP'):
            with self.subTest(magic=magic), tempfile.TemporaryDirectory() as tmp:
                root = pathlib.Path(tmp)
                bsp_path = root / 'maps' / 'arena_b1.bsp'
                bsp_path.parent.mkdir(parents=True)
                _make_minimal_q2_bsp(
                    bsp_path,
                    magic=magic,
                    sky='nebula_',
                    textures=('forge/wall', 'forge/sub/trim', 'skip'),
                )
                (root / 'textures' / 'forge' / 'sub').mkdir(parents=True)
                (root / 'textures' / 'forge' / 'wall.png').write_bytes(b'PNG_WALL')
                (root / 'textures' / 'forge' / 'wall.wal_json').write_text('{}', encoding='utf-8')
                (root / 'textures' / 'forge' / 'sub' / 'trim.png').write_bytes(b'PNG_TRIM')
                (root / 'textures' / 'bktex').mkdir(parents=True)
                (root / 'textures' / 'bktex' / 'unused.png').write_bytes(b'UNUSED')
                (root / 'env').mkdir()
                (root / 'env' / 'nebula_rt.tga').write_bytes(b'SKY_RT')
                (root / 'env' / 'nebula_bk.tga').write_bytes(b'SKY_BK')
                (root / 'env' / 'unit1_bk.tga').write_bytes(b'OTHER')

                res = pak.package_q2_map(bsp_path)
                pak_path = pathlib.Path(res['pak_path'])
                self.assertEqual(res['texsets'], ['forge'])
                self.assertEqual(res['sky'], 'nebula_')
                self.assertEqual(res['warnings'], [])
                entries = pak.read_pak(pak_path)
                names = [e['name'] for e in entries]
                self.assertEqual(names, [
                    'env/nebula_bk.tga',
                    'env/nebula_rt.tga',
                    'maps/arena_b1.bsp',
                    'textures/forge/sub/trim.png',
                    'textures/forge/wall.png',
                ])

                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    self.assertEqual(pak.main(['inspect', str(pak_path)]), 0)
                self.assertIn('maps/arena_b1.bsp', buf.getvalue())
                self.assertIn('textures/forge/sub/trim.png', buf.getvalue())

    def test_write_pak_sorted_determinism_and_validation_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            p1 = root / 'a.pak'
            p2 = root / 'b.pak'
            items = [
                ('textures/set/z.png', b'ZDATA'),
                ('maps/demo.bsp', b'BSPDATA'),
                ('env/sky_bk.tga', b'SKYDATA'),
                ('textures/set/a.png', b'ADATA'),
            ]
            pak.write_pak(p1, items, sort_entries=True)
            pak.write_pak(p2, list(reversed(items)), sort_entries=True)
            self.assertEqual(p1.read_bytes(), p2.read_bytes())
            self.assertEqual(
                [e['name'] for e in pak.read_pak(p1)],
                ['env/sky_bk.tga', 'maps/demo.bsp', 'textures/set/a.png', 'textures/set/z.png'],
            )

            # 55-byte limit passes at 55, fails at 56
            ok_name = 'maps/' + 'x' * 46 + '.bsp'
            self.assertEqual(len(ok_name), 55)
            pak.write_pak(root / 'len55.pak', [(ok_name, b'ok')])
            too_long = 'maps/' + 'x' * 47 + '.bsp'
            self.assertEqual(len(too_long), 56)
            with self.assertRaisesRegex(ValueError, 'exceeds 55 bytes'):
                pak.write_pak(root / 'len56.pak', [(too_long, b'no')])

            # Case-insensitive duplicate rejection
            with self.assertRaisesRegex(ValueError, 'duplicate PAK entry path'):
                pak.write_pak(root / 'dup.pak', [
                    ('textures/set/Wall.png', b'1'),
                    ('textures/set/wall.png', b'2'),
                ])

            # Invalid texset / sky rejection
            bsp = root / 'demo.bsp'
            bsp.write_bytes(b'IBSP\x26\x00\x00\x00')
            for bad_texset in ('../escape', 'textures/bktex', 'bad set', ''):
                with self.assertRaises(ValueError):
                    pak.package_q2_map(bsp, texsets=[bad_texset])
            for bad_sky in ('../evil', 'sub/sky', 'bad sky'):
                with self.assertRaises(ValueError):
                    pak.package_q2_map(bsp, sky=bad_sky)

    def test_json_and_explicit_texset_also_pack_local_bsp_referenced_sets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            bsp_path = root / 'maps' / 'multi_b1.bsp'
            bsp_path.parent.mkdir(parents=True)
            _make_minimal_q2_bsp(
                bsp_path,
                sky='unit1_',
                textures=('bktex/wall', 'bktex/sub/trim', 'shared/metal', 'e1u1/stock_floor'),
            )
            (root / 'textures' / 'bktex' / 'sub').mkdir(parents=True)
            (root / 'textures' / 'bktex' / 'wall.png').write_bytes(b'WALL')
            (root / 'textures' / 'bktex' / 'sub' / 'trim.png').write_bytes(b'TRIM')
            (root / 'textures' / 'shared').mkdir(parents=True)
            (root / 'textures' / 'shared' / 'metal.png').write_bytes(b'METAL')
            (root / 'textures' / 'unused').mkdir(parents=True)
            (root / 'textures' / 'unused' / 'skip_me.png').write_bytes(b'UNUSED')

            meta_json = root / 'maps' / 'multi_b1.json'
            meta_json.write_text(json.dumps({'texset': 'bktex', 'sky': 'unit1_'}), encoding='utf-8')

            for label, kwargs in (
                ('json_texset', {'json_path': meta_json}),
                ('explicit_texset', {'texsets': ['bktex']}),
            ):
                with self.subTest(case=label):
                    out_pak = root / f'{label}.pak'
                    res = pak.package_q2_map(bsp_path, out_path=out_pak, **kwargs)
                    self.assertEqual(res['texsets'], ['bktex', 'shared'])
                    self.assertEqual(res['warnings'], [])
                    names = [e['name'] for e in pak.read_pak(out_pak)]
                    self.assertEqual(names, [
                        'maps/multi_b1.bsp',
                        'textures/bktex/sub/trim.png',
                        'textures/bktex/wall.png',
                        'textures/shared/metal.png',
                    ])

            # Missing explicit primary texset still warns while packing local BSP-referenced sets
            missing_json = root / 'maps' / 'missing.json'
            missing_json.write_text(json.dumps({'texset': 'missing_primary'}), encoding='utf-8')
            res_warn = pak.package_q2_map(bsp_path, out_path=root / 'warn.pak', json_path=missing_json)
            self.assertEqual(res_warn['texsets'], ['bktex', 'missing_primary', 'shared'])
            self.assertEqual(len(res_warn['warnings']), 1)
            self.assertIn("TEXSET='missing_primary'", res_warn['warnings'][0])
            self.assertIn('textures/shared/metal.png', [e['name'] for e in pak.read_pak(root / 'warn.pak')])

    def test_skybox_matching_requires_exact_face_suffix_and_image_extension(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            env_dir = root / 'env'
            env_dir.mkdir(parents=True)

            # Non-underscored prefix ("sky"): must NOT match sky2_rt.tga or skyline_bk.png
            for fname in (
                'skyrt.tga', 'skybk.PNG', 'skylf.jpg', 'skyft.jpeg', 'skyup.pcx', 'skydn.wal',
                'sky2_rt.tga', 'skyline_bk.png', 'skyrt.psd', 'skyrt.wal_json', 'skyrt.tga.bak',
            ):
                (env_dir / fname).write_bytes(fname.encode('ascii'))
            bsp_a = root / 'maps' / 'a.bsp'
            bsp_a.parent.mkdir(parents=True)
            _make_minimal_q2_bsp(bsp_a, sky='sky', textures=())
            res_a = pak.package_q2_map(bsp_a, asset_root=root)
            self.assertEqual(
                [e['name'] for e in pak.read_pak(res_a['pak_path'])],
                [
                    'env/skybk.PNG',
                    'env/skydn.wal',
                    'env/skyft.jpeg',
                    'env/skylf.jpg',
                    'env/skyrt.tga',
                    'env/skyup.pcx',
                    'maps/a.bsp',
                ],
            )

            # Underscored prefix ("sky_"): must NOT match sky_rt.psd, sky_notes.txt, or sky_2_rt.tga
            for fname in ('sky_rt.tga', 'sky_bk.png', 'sky_rt.psd', 'sky_notes.txt', 'sky_2_rt.tga'):
                (env_dir / fname).write_bytes(fname.encode('ascii'))
            bsp_b = root / 'maps' / 'b.bsp'
            _make_minimal_q2_bsp(bsp_b, sky='sky_', textures=())
            res_b = pak.package_q2_map(bsp_b, asset_root=root)
            self.assertEqual(
                [e['name'] for e in pak.read_pak(res_b['pak_path'])],
                ['env/sky_bk.png', 'env/sky_rt.tga', 'maps/b.bsp'],
            )

    def test_auto_discovered_stock_texture_dirs_omitted_quietly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            bsp_path = root / 'maps' / 'stock_mix.bsp'
            bsp_path.parent.mkdir(parents=True)
            _make_minimal_q2_bsp(
                bsp_path,
                sky='unit1_',
                textures=('e1u1/wall', 'base1/floor', 'custom/panel'),
            )
            (root / 'textures' / 'custom').mkdir(parents=True)
            (root / 'textures' / 'custom' / 'panel.png').write_bytes(b'PANEL')

            res = pak.package_q2_map(bsp_path, asset_root=root)
            self.assertEqual(res['texsets'], ['custom'])
            self.assertEqual(res['warnings'], [])
            self.assertEqual(
                [e['name'] for e in pak.read_pak(res['pak_path'])],
                ['maps/stock_mix.bsp', 'textures/custom/panel.png'],
            )

            # Pure stock-texture BSP emits only maps/<NAME>.bsp with no warnings
            stock_only = root / 'maps' / 'stock_only.bsp'
            _make_minimal_q2_bsp(stock_only, sky='unit1_', textures=('e1u1/wall', 'ware1/crate'))
            res_stock = pak.package_q2_map(stock_only, asset_root=root)
            self.assertEqual(res_stock['texsets'], [])
            self.assertEqual(res_stock['warnings'], [])
            self.assertEqual([e['name'] for e in pak.read_pak(res_stock['pak_path'])], ['maps/stock_only.bsp'])

            # Explicit --texset pointing to a missing dir still warns
            res_explicit = pak.package_q2_map(stock_only, asset_root=root, texsets=['missing_custom'])
            self.assertEqual(len(res_explicit['warnings']), 1)
            self.assertIn("TEXSET='missing_custom'", res_explicit['warnings'][0])


if __name__ == '__main__':
    unittest.main()
