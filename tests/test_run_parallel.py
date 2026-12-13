"""Self-contained unit and CLI regressions for tests/run_parallel.py."""

import os
import pathlib
import re
import subprocess
import sys
import tempfile
import textwrap
import unittest


TESTS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
RUNNER = TESTS_DIR / 'run_parallel.py'

if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import run_parallel


def _run_cli(args, env=None):
    run_env = os.environ.copy()
    if env:
        run_env.update(env)
    return subprocess.run(
        [sys.executable, str(RUNNER), *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env=run_env,
    )


class TestBuildShards(unittest.TestCase):
    def test_shards_plain_methods_and_groups_class_and_module_fixtures(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            (root / 'test_plain_and_cls.py').write_text(textwrap.dedent("""
                import unittest

                class PlainCase(unittest.TestCase):
                    def test_a(self): pass
                    def test_b(self): pass
                    def test_c(self): pass

                class BaseWithSetup(unittest.TestCase):
                    @classmethod
                    def setUpClass(cls):
                        pass

                class InheritedSetupCase(BaseWithSetup):
                    def test_one(self): pass
                    def test_two(self): pass

                class TeardownOnlyCase(unittest.TestCase):
                    @classmethod
                    def tearDownClass(cls):
                        pass
                    def test_x(self): pass
                    def test_y(self): pass
            """), encoding='utf-8')
            (root / 'test_mod_fixture.py').write_text(textwrap.dedent("""
                import unittest

                def setUpModule():
                    pass

                class ModCaseA(unittest.TestCase):
                    def test_m1(self): pass

                class ModCaseB(unittest.TestCase):
                    def test_m2(self): pass
            """), encoding='utf-8')

            loader = unittest.TestLoader()
            old_path = list(sys.path)
            try:
                suite = loader.discover(str(root), pattern='test_*.py')
                shards, local_failed = run_parallel.build_shards(suite)
            finally:
                sys.path[:] = old_path
                for name in ('test_plain_and_cls', 'test_mod_fixture'):
                    sys.modules.pop(name, None)

            self.assertEqual(local_failed, [])
            shard_sets = [set(s) for s in shards]
            # PlainCase methods are 3 individual shards.
            self.assertIn({'test_plain_and_cls.PlainCase.test_a'}, shard_sets)
            self.assertIn({'test_plain_and_cls.PlainCase.test_b'}, shard_sets)
            self.assertIn({'test_plain_and_cls.PlainCase.test_c'}, shard_sets)
            # Inherited setUpClass and tearDownClass-only classes are each grouped.
            self.assertIn(
                {
                    'test_plain_and_cls.InheritedSetupCase.test_one',
                    'test_plain_and_cls.InheritedSetupCase.test_two',
                },
                shard_sets,
            )
            self.assertIn(
                {
                    'test_plain_and_cls.TeardownOnlyCase.test_x',
                    'test_plain_and_cls.TeardownOnlyCase.test_y',
                },
                shard_sets,
            )
            # Module fixture groups all classes in that module into one shard.
            self.assertIn(
                {
                    'test_mod_fixture.ModCaseA.test_m1',
                    'test_mod_fixture.ModCaseB.test_m2',
                },
                shard_sets,
            )
            self.assertEqual(len(shards), 6)

    def test_lpt_orders_heavier_bytecode_shards_first(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            body = '\n'.join(f'        x = {i} + {i}' for i in range(40))
            (root / 'test_weights.py').write_text(
                'import unittest\n\n'
                'class WeightCase(unittest.TestCase):\n'
                '    def test_a_tiny(self):\n'
                '        pass\n\n'
                '    def test_z_heavy(self):\n'
                f'{body}\n'
                '        self.assertEqual(x, 78)\n',
                encoding='utf-8',
            )
            loader = unittest.TestLoader()
            old_path = list(sys.path)
            try:
                suite = loader.discover(str(root), pattern='test_*.py')
                shards, local_failed = run_parallel.build_shards(suite)
            finally:
                sys.path[:] = old_path
                sys.modules.pop('test_weights', None)

            self.assertEqual(local_failed, [])
            self.assertEqual(
                shards,
                [
                    ['test_weights.WeightCase.test_z_heavy'],
                    ['test_weights.WeightCase.test_a_tiny'],
                ],
            )


class TestRunParallelCli(unittest.TestCase):
    def test_passing_skips_worker_env_and_class_fixture_runs_once(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            log_file = root / 'fixture_log.txt'
            (root / 'test_ok.py').write_text(textwrap.dedent(f"""
                import os
                import pathlib
                import unittest

                LOG = pathlib.Path({str(log_file)!r})

                class EnvAndPassCase(unittest.TestCase):
                    def test_worker_thread_env(self):
                        for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
                            self.assertEqual(os.environ.get(key), '1', f'{{key}} not capped')

                    def test_pass_two(self):
                        self.assertEqual(2 + 2, 4)

                    @unittest.skip('decorator skip')
                    def test_skip_decorator(self):
                        self.fail('should not run')

                    def test_skip_runtime(self):
                        self.skipTest('runtime skip')

                class OnceFixtureCase(unittest.TestCase):
                    @classmethod
                    def setUpClass(cls):
                        with LOG.open('a', encoding='utf-8') as f:
                            f.write('setup\\n')
                        cls.token = 42

                    @classmethod
                    def tearDownClass(cls):
                        with LOG.open('a', encoding='utf-8') as f:
                            f.write('teardown\\n')

                    def test_first(self):
                        self.assertEqual(self.token, 42)

                    def test_second(self):
                        self.assertEqual(self.token, 42)
            """), encoding='utf-8')

            proc = _run_cli(
                ['-s', str(root), '-j', '2', '-v', '--no-warmup'],
                env={
                    'OMP_NUM_THREADS': '16',
                    'OPENBLAS_NUM_THREADS': '16',
                    'MKL_NUM_THREADS': '16',
                    'NUMBA_NUM_THREADS': '16',
                },
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn('Ran 6 tests in ', proc.stderr)
            self.assertIn('OK (skipped=2)', proc.stderr)
            self.assertIn("skipped 'decorator skip'", proc.stderr)
            self.assertIn("skipped 'runtime skip'", proc.stderr)
            self.assertEqual(log_file.read_text(encoding='utf-8').splitlines(), ['setup', 'teardown'])

    def test_failures_errors_and_subtests_report_tracebacks_and_exit_nonzero(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            (root / 'test_mixed.py').write_text(textwrap.dedent("""
                import unittest

                class MixedCase(unittest.TestCase):
                    def test_passes(self):
                        self.assertTrue(True)

                    def test_deliberate_failure(self):
                        self.assertEqual(1, 2, 'deliberate_mismatch_marker')

                    def test_deliberate_error(self):
                        raise RuntimeError('deliberate_boom_marker')

                    @unittest.skip('intentional skip')
                    def test_skipped(self):
                        pass

                    def test_subtest_mixed(self):
                        for val in (1, 2):
                            with self.subTest(val=val):
                                self.assertEqual(val, 1, 'subtest_fail_marker')
            """), encoding='utf-8')

            proc = _run_cli(['-s', str(root), '-j', '2', '--no-warmup'])
            self.assertEqual(proc.returncode, 1, proc.stderr)
            self.assertIn('Ran 5 tests in ', proc.stderr)
            self.assertIn('FAILED (failures=2, errors=1, skipped=1)', proc.stderr)
            self.assertIn('FAIL: test_deliberate_failure', proc.stderr)
            self.assertIn('deliberate_mismatch_marker', proc.stderr)
            self.assertIn('ERROR: test_deliberate_error', proc.stderr)
            self.assertIn('RuntimeError: deliberate_boom_marker', proc.stderr)
            self.assertIn('test_subtest_mixed', proc.stderr)
            self.assertIn('val=2', proc.stderr)
            self.assertIn('subtest_fail_marker', proc.stderr)

    def test_setup_class_error_and_discovery_import_error_exit_nonzero(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            (root / 'test_bad_fixture.py').write_text(textwrap.dedent("""
                import unittest

                class BrokenSetupClass(unittest.TestCase):
                    @classmethod
                    def setUpClass(cls):
                        raise ValueError('setup_class_boom')

                    def test_never_runs(self):
                        pass
            """), encoding='utf-8')
            (root / 'test_bad_import.py').write_text('import nonexistent_pkg_xyz_12345\n', encoding='utf-8')

            proc = _run_cli(['-s', str(root), '-j', '2', '--no-warmup'])
            self.assertEqual(proc.returncode, 1, proc.stderr)
            self.assertIn('ERROR: setUpClass', proc.stderr)
            self.assertIn('ValueError: setup_class_boom', proc.stderr)
            self.assertIn('nonexistent_pkg_xyz_12345', proc.stderr)
            self.assertIn('FAILED (errors=2)', proc.stderr)

    def test_pattern_durations_shuffle_and_empty_discovery(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            (root / 'test_alpha.py').write_text(textwrap.dedent("""
                import time
                import unittest

                class AlphaCase(unittest.TestCase):
                    def test_fast(self):
                        pass

                    def test_slower(self):
                        time.sleep(0.06)

                    def test_medium(self):
                        time.sleep(0.02)
            """), encoding='utf-8')
            (root / 'test_beta.py').write_text(textwrap.dedent("""
                import unittest

                class BetaCase(unittest.TestCase):
                    def test_ignored(self):
                        self.fail('pattern should have excluded test_beta.py')
            """), encoding='utf-8')

            proc = _run_cli([
                '-s', str(root),
                '-p', 'test_alpha.py',
                '-j', '2',
                '--durations', '2',
                '--shuffle', '--seed', '7',
                '--no-warmup',
            ])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn('Ran 3 tests in ', proc.stderr)
            self.assertIn('Slowest test durations', proc.stderr)
            dur_lines = [
                line for line in proc.stderr.splitlines()
                if re.match(r'^\d+\.\d{3}s\s+test_', line)
            ]
            self.assertEqual(len(dur_lines), 2, proc.stderr)
            self.assertIn('test_slower', dur_lines[0])
            self.assertIn('OK', proc.stderr)

            empty = _run_cli(['-s', str(root), '-p', 'test_nothing_*.py', '--no-warmup'])
            self.assertEqual(empty.returncode, 5, empty.stderr)
            self.assertIn('Ran 0 tests in ', empty.stderr)
            self.assertIn('NO TESTS RAN', empty.stderr)

            bad_jobs = _run_cli(['-s', str(root), '-j', '0'])
            self.assertNotEqual(bad_jobs.returncode, 0)

    def test_warm_numba_cache_invokes_vprofile_when_loaded(self):
        saved = sys.modules.pop('vprofile', None)
        try:
            self.assertFalse(run_parallel.warm_numba_cache())

            calls = []

            class FakeVprofile:
                @staticmethod
                def profile(path, **kwargs):
                    raw = pathlib.Path(path).read_bytes()
                    calls.append((len(raw), raw[:4], kwargs))
                    return {}

            sys.modules['vprofile'] = FakeVprofile
            self.assertTrue(run_parallel.warm_numba_cache())
            self.assertEqual(len(calls), 2)
            # BSP29 header version == 29 (<i)
            self.assertEqual(calls[0][1], b'\x1d\x00\x00\x00')
            self.assertEqual(calls[0][2], {'rj': True})
            self.assertEqual(calls[1][2], {'mode': 'sp'})
        finally:
            if saved is None:
                sys.modules.pop('vprofile', None)
            else:
                sys.modules['vprofile'] = saved


if __name__ == '__main__':
    unittest.main()
