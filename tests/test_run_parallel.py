"""Self-contained unit and CLI regressions for tests/run_parallel.py."""

import contextlib
import ctypes
import importlib.util
import io
import os
import pathlib
import re
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from unittest import mock


TESTS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
QMAP_DIR = REPO_ROOT / 'qmap'
RUNNER = TESTS_DIR / 'run_parallel.py'
HAS_NUMBA = importlib.util.find_spec('numba') is not None

if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import run_parallel


def _pid_is_alive(pid):
    if os.name == 'nt':
        k32 = ctypes.windll.kernel32
        handle = k32.OpenProcess(0x00100000, False, pid)
        if not handle:
            return False
        try:
            return k32.WaitForSingleObject(handle, 0) == 258
        finally:
            k32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    stat_path = pathlib.Path(f'/proc/{pid}/stat')
    if stat_path.exists():
        try:
            state = stat_path.read_text(encoding='utf-8').rsplit(')', 1)[1].split()[0]
            if state == 'Z':
                return False
        except OSError:
            return False
    return True


def _wait_for_pids_dead(pids, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not any(_pid_is_alive(pid) for pid in pids):
            return True
        time.sleep(0.05)
    return not any(_pid_is_alive(pid) for pid in pids)


def _write_slow_worker_suite(root, count=4, sleep_s=30.0):
    pid_dir = root / 'pids'
    pid_dir.mkdir()
    methods = '\n'.join(
        f"    def test_slow_{i}(self):\n"
        f"        (PID_DIR / f'{{os.getpid()}}_{i}.pid').write_text(str(os.getpid()), encoding='utf-8')\n"
        f"        time.sleep({sleep_s})\n"
        for i in range(count)
    )
    (root / 'test_slow_cancel.py').write_text(
        "import os\n"
        "import pathlib\n"
        "import time\n"
        "import unittest\n\n"
        f"PID_DIR = pathlib.Path({str(pid_dir)!r})\n\n"
        "class SlowCancelCase(unittest.TestCase):\n"
        + methods,
        encoding='utf-8',
    )
    return pid_dir


def _wait_for_worker_pids(pid_dir, expected=2, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        pids = set()
        for p in pid_dir.glob('*.pid'):
            try:
                pids.add(int(p.read_text(encoding='utf-8').strip()))
            except (OSError, ValueError):
                pass
        if len(pids) >= expected:
            return pids
        time.sleep(0.05)
    raise AssertionError(f'Timed out waiting for {expected} worker PIDs in {pid_dir}')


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

    def test_k_pattern_filters_by_substring_glob_and_multiple_flags(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            (root / 'test_alpha.py').write_text(textwrap.dedent("""
                import unittest

                class AlphaCase(unittest.TestCase):
                    def test_fast(self):
                        pass

                    def test_slower(self):
                        pass

                    def test_medium(self):
                        pass
            """), encoding='utf-8')
            (root / 'test_beta.py').write_text(textwrap.dedent("""
                import unittest

                class BetaCase(unittest.TestCase):
                    def test_beta_only(self):
                        pass
            """), encoding='utf-8')

            sub = _run_cli(['-s', str(root), '-j', '2', '-k', 'slower', '-v', '--no-warmup'])
            self.assertEqual(sub.returncode, 0, sub.stderr)
            self.assertIn('Ran 1 test in ', sub.stderr)
            self.assertIn('test_slower', sub.stderr)

            glob_run = _run_cli(['-s', str(root), '-j', '2', '-k', '*_medium', '-v', '--no-warmup'])
            self.assertEqual(glob_run.returncode, 0, glob_run.stderr)
            self.assertIn('Ran 1 test in ', glob_run.stderr)
            self.assertIn('test_medium', glob_run.stderr)

            multi = _run_cli([
                '-s', str(root), '-j', '2', '-k', 'fast', '-k', 'BetaCase', '-v', '--no-warmup',
            ])
            self.assertEqual(multi.returncode, 0, multi.stderr)
            self.assertIn('Ran 2 tests in ', multi.stderr)
            self.assertIn('test_fast', multi.stderr)
            self.assertIn('test_beta_only', multi.stderr)
            self.assertNotIn('test_slower', multi.stderr)

            combo = _run_cli([
                '-s', str(root), '-p', 'test_alpha.py', '-k', 'BetaCase', '--no-warmup',
            ])
            self.assertEqual(combo.returncode, 5, combo.stderr)
            self.assertIn('NO TESTS RAN', combo.stderr)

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

    @unittest.skipUnless(HAS_NUMBA, 'numba required for real vprofile warmup test')
    def test_warm_numba_cache_succeeds_with_real_vprofile(self):
        old_path = list(sys.path)
        had_vprofile = 'vprofile' in sys.modules
        saved = sys.modules.get('vprofile')
        try:
            if str(QMAP_DIR) not in sys.path:
                sys.path.insert(0, str(QMAP_DIR))
            import vprofile  # noqa: F401
            buf = io.StringIO()
            self.assertTrue(run_parallel.warm_numba_cache(stream=buf), buf.getvalue())
            self.assertEqual(buf.getvalue(), '')
        finally:
            sys.path[:] = old_path
            if not had_vprofile:
                sys.modules.pop('vprofile', None)
            elif saved is not None:
                sys.modules['vprofile'] = saved

    def test_killed_parent_terminates_workers(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            pid_dir = _write_slow_worker_suite(root, count=4, sleep_s=30.0)
            proc = subprocess.Popen(
                [sys.executable, str(RUNNER), '-s', str(root), '-j', '2', '--no-warmup'],
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            worker_pids = set()
            try:
                worker_pids = _wait_for_worker_pids(pid_dir, expected=2)
                proc.kill()
                proc.wait(timeout=5)
                self.assertTrue(
                    _wait_for_pids_dead(worker_pids, timeout=5.0),
                    f'Worker PIDs stayed alive after parent kill: {worker_pids}',
                )
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5)
                for pid in worker_pids:
                    if _pid_is_alive(pid):
                        try:
                            os.kill(pid, signal.SIGTERM)
                        except OSError:
                            pass
                if proc.stdout:
                    proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()

    def test_interrupt_stops_workers_without_draining_queue(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            pid_dir = _write_slow_worker_suite(root, count=4, sleep_s=30.0)
            if os.name == 'posix':
                for sig in (signal.SIGINT, signal.SIGTERM):
                    with self.subTest(signal=sig.name):
                        for f in pid_dir.glob('*.pid'):
                            f.unlink()
                        proc = subprocess.Popen(
                            [sys.executable, str(RUNNER), '-s', str(root), '-j', '2', '--no-warmup'],
                            cwd=str(REPO_ROOT),
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                        )
                        worker_pids = set()
                        try:
                            worker_pids = _wait_for_worker_pids(pid_dir, expected=2)
                            t0 = time.monotonic()
                            proc.send_signal(sig)
                            proc.wait(timeout=5)
                            elapsed = time.monotonic() - t0
                            stderr = proc.stderr.read().decode('utf-8', errors='replace')
                            if sig == signal.SIGINT:
                                self.assertEqual(proc.returncode, 130, stderr)
                                self.assertIn('Interrupted', stderr)
                                self.assertNotIn('Traceback', stderr)
                            else:
                                self.assertNotEqual(proc.returncode, 0)
                            self.assertLess(elapsed, 5.0)
                            self.assertTrue(
                                _wait_for_pids_dead(worker_pids, timeout=5.0),
                                f'Worker PIDs stayed alive after {sig.name}: {worker_pids}',
                            )
                            # Pending shards must not have been drained.
                            self.assertLess(len(list(pid_dir.glob('*.pid'))), 4)
                        finally:
                            if proc.poll() is None:
                                proc.kill()
                                proc.wait(timeout=5)
                            for pid in worker_pids:
                                if _pid_is_alive(pid):
                                    try:
                                        os.kill(pid, signal.SIGKILL)
                                    except OSError:
                                        pass
                            if proc.stdout:
                                proc.stdout.close()
                            if proc.stderr:
                                proc.stderr.close()
            else:
                worker_pids = set()

                def _interrupt_once_started(futures):
                    nonlocal worker_pids
                    worker_pids = _wait_for_worker_pids(pid_dir, expected=2)
                    raise KeyboardInterrupt()

                old_path = list(sys.path)
                stderr_buf = io.StringIO()
                try:
                    with mock.patch.object(run_parallel, 'as_completed', side_effect=_interrupt_once_started):
                        with contextlib.redirect_stderr(stderr_buf):
                            rc = run_parallel.main(['-s', str(root), '-j', '2', '--no-warmup'])
                    stderr = stderr_buf.getvalue()
                    self.assertEqual(rc, 130, stderr)
                    self.assertIn('Interrupted', stderr)
                    self.assertNotIn('Traceback', stderr)
                    self.assertTrue(
                        _wait_for_pids_dead(worker_pids, timeout=5.0),
                        f'Worker PIDs stayed alive after KeyboardInterrupt: {worker_pids}',
                    )
                    self.assertLess(len(list(pid_dir.glob('*.pid'))), 4)
                finally:
                    sys.path[:] = old_path
                    sys.modules.pop('test_slow_cancel', None)


if __name__ == '__main__':
    unittest.main()
