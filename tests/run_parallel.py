#!/usr/bin/env python3
"""Stdlib-only method-level parallel unittest runner for qmap-ai-toolkit.

Usage (from repository root):
    python3 tests/run_parallel.py [-j N] [-p PATTERN] [-k PATTERN] [--durations N] [-v]

Discovers tests via ``unittest.TestLoader().discover('tests', pattern=...)`` and
dispatches them across a ``ProcessPoolExecutor`` dynamic work queue at the
individual test-method level. Methods belonging to a ``TestCase`` subclass with
a custom ``setUpClass``/``tearDownClass`` (or a module with
``setUpModule``/``tearDownModule``) are kept grouped in a single shard so class
and module fixtures run once as expected.
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import contextlib
import io
import multiprocessing
import os
import pathlib
import random
import struct
import sys
import tempfile
import threading
import time
import traceback
import unittest


DEFAULT_WORKERS = min(os.cpu_count() or 1, 8)
WORKER_THREAD_ENV = {
    'OMP_NUM_THREADS': '1',
    'OPENBLAS_NUM_THREADS': '1',
    'MKL_NUM_THREADS': '1',
    'NUMBA_NUM_THREADS': '1',
}


def apply_worker_env():
    """Cap native math/JIT thread pools to 1 thread per worker process."""
    for key, value in WORKER_THREAD_ENV.items():
        os.environ[key] = value


def _iter_tests(suite):
    """Yield leaf TestCase instances from a nested unittest.TestSuite."""
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from _iter_tests(item)
        else:
            yield item


def _is_failed_discovery_test(test):
    """Return True if unittest.TestLoader synthesized a discovery-error test."""
    failed_cls = getattr(unittest.loader, '_FailedTest', None)
    if failed_cls is not None and isinstance(test, failed_cls):
        return True
    return type(test).__module__ == 'unittest.loader'


def _has_custom_class_fixtures(cls):
    """Return True if cls overrides TestCase.setUpClass or tearDownClass."""
    base_setup = unittest.TestCase.setUpClass.__func__
    base_teardown = unittest.TestCase.tearDownClass.__func__
    cls_setup = getattr(cls.setUpClass, '__func__', cls.setUpClass)
    cls_teardown = getattr(cls.tearDownClass, '__func__', cls.tearDownClass)
    return cls_setup is not base_setup or cls_teardown is not base_teardown


def _has_module_fixtures(module_name):
    """Return True if module defines setUpModule or tearDownModule."""
    mod = sys.modules.get(module_name)
    if mod is None:
        return False
    return hasattr(mod, 'setUpModule') or hasattr(mod, 'tearDownModule')


def _test_weight(test):
    """Cheap static runtime heuristic: test method bytecode length for LPT scheduling."""
    fn = getattr(type(test), getattr(test, '_testMethodName', ''), None)
    code = getattr(fn, '__code__', None)
    return len(code.co_code) if code is not None else 0


def build_shards(suite):
    """Partition discovered tests into pickleable worker shards plus local errors.

    Returns ``(shards, local_failed_tests)`` where each shard is a list of
    dotted test IDs (1 element for ordinary methods; multiple elements for
    classes with custom ``setUpClass``/``tearDownClass`` or modules with
    ``setUpModule``/``tearDownModule``). Shards are ordered heaviest-first
    (longest-processing-time heuristic using test bytecode size) to minimize
    tail stragglers while preserving test order within each grouped shard.
    """
    shards = []
    weights = []
    local_failed = []
    grouped_indices = {}

    for test in _iter_tests(suite):
        if _is_failed_discovery_test(test):
            local_failed.append(test)
            continue

        cls = type(test)
        mod_name = cls.__module__
        test_id = test.id()
        w = _test_weight(test)

        if _has_module_fixtures(mod_name):
            key = ('module', mod_name)
            idx = grouped_indices.get(key)
            if idx is None:
                grouped_indices[key] = len(shards)
                shards.append([test_id])
                weights.append(w)
            else:
                shards[idx].append(test_id)
                weights[idx] += w
        elif _has_custom_class_fixtures(cls):
            key = ('class', mod_name, cls.__qualname__)
            idx = grouped_indices.get(key)
            if idx is None:
                grouped_indices[key] = len(shards)
                shards.append([test_id])
                weights.append(w)
            else:
                shards[idx].append(test_id)
                weights[idx] += w
        else:
            shards.append([test_id])
            weights.append(w)

    order = sorted(range(len(shards)), key=lambda i: weights[i], reverse=True)
    shards = [shards[i] for i in order]
    return shards, local_failed


class _ShardTestResult(unittest.TestResult):
    """TestResult that captures pickleable outcomes and per-test durations."""

    def __init__(self):
        super().__init__()
        self.events = []
        self.serialized_failures = []
        self.serialized_errors = []
        self.serialized_skipped = []
        self.serialized_expected_failures = []
        self.serialized_unexpected_successes = []
        self.durations = []
        self._test_start = None

    @staticmethod
    def _describe(test):
        return str(test)

    def startTest(self, test):
        super().startTest(test)
        self._test_start = time.perf_counter()

    def stopTest(self, test):
        elapsed = 0.0 if self._test_start is None else time.perf_counter() - self._test_start
        self._test_start = None
        self.durations.append((elapsed, self._describe(test)))
        super().stopTest(test)

    def addSuccess(self, test):
        super().addSuccess(test)
        self.events.append(('.', self._describe(test), 'ok'))

    def addError(self, test, err):
        super().addError(test, err)
        desc = self._describe(test)
        tb = self._exc_info_to_string(err, test)
        self.serialized_errors.append((desc, tb))
        self.events.append(('E', desc, 'ERROR'))

    def addFailure(self, test, err):
        super().addFailure(test, err)
        desc = self._describe(test)
        tb = self._exc_info_to_string(err, test)
        self.serialized_failures.append((desc, tb))
        self.events.append(('F', desc, 'FAIL'))

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        desc = self._describe(test)
        self.serialized_skipped.append((desc, reason))
        self.events.append(('s', desc, f'skipped {reason!r}'))

    def addExpectedFailure(self, test, err):
        super().addExpectedFailure(test, err)
        desc = self._describe(test)
        tb = self._exc_info_to_string(err, test)
        self.serialized_expected_failures.append((desc, tb))
        self.events.append(('x', desc, 'expected failure'))

    def addUnexpectedSuccess(self, test):
        super().addUnexpectedSuccess(test)
        desc = self._describe(test)
        self.serialized_unexpected_successes.append(desc)
        self.events.append(('u', desc, 'unexpected success'))

    def addSubTest(self, test, subtest, err):
        super().addSubTest(test, subtest, err)
        if err is not None:
            desc = self._describe(subtest)
            tb = self._exc_info_to_string(err, test)
            if issubclass(err[0], test.failureException):
                self.serialized_failures.append((desc, tb))
                self.events.append(('F', desc, 'FAIL'))
            else:
                self.serialized_errors.append((desc, tb))
                self.events.append(('E', desc, 'ERROR'))

    def to_dict(self):
        return {
            'tests_run': self.testsRun,
            'events': self.events,
            'failures': self.serialized_failures,
            'errors': self.serialized_errors,
            'skipped': self.serialized_skipped,
            'expected_failures': self.serialized_expected_failures,
            'unexpected_successes': self.serialized_unexpected_successes,
            'durations': self.durations,
        }


def _exit_when_parent_dies():
    """Terminate a pool worker immediately if its parent process disappears."""
    parent = multiprocessing.parent_process()
    if parent is not None:
        parent.join()
        os._exit(1)


def _worker_init(import_root, watch_parent=True):
    """Initialize worker process env vars, parent-death watchdog, and import path."""
    apply_worker_env()
    if watch_parent:
        # A killed parent (tool timeout, SIGTERM/SIGKILL) must not leave workers behind.
        threading.Thread(target=_exit_when_parent_dies, daemon=True).start()
    if import_root and import_root not in sys.path:
        sys.path.insert(0, import_root)


def _run_shard(test_ids):
    """Load and execute a shard of dotted test IDs inside a worker process."""
    result = _ShardTestResult()
    try:
        loader = unittest.TestLoader()
        loaded = loader.loadTestsFromNames(test_ids)
        suite = unittest.TestSuite(list(_iter_tests(loaded)))
        suite.run(result)
    except Exception:
        label = ', '.join(test_ids)
        tb = traceback.format_exc()
        result.serialized_errors.append((label, tb))
        result.events.append(('E', label, 'ERROR'))
    return result.to_dict()


def _write_minimal_bsp29(path):
    """Write a tiny 128x128x128 single-room synthetic BSP29 for Numba warmup."""
    hull0_planes = [
        (1, 0, 0, 0), (-1, 0, 0, -128),
        (0, 1, 0, 0), (0, -1, 0, -128),
        (0, 0, 1, 0), (0, 0, -1, -128),
    ]
    hull1_planes = [
        (1, 0, 0, 16), (-1, 0, 0, -112),
        (0, 1, 0, 16), (0, -1, 0, -112),
        (0, 0, 1, 24), (0, 0, -1, -96),
    ]
    planes = []

    def add_plane(nx, ny, nz, d):
        idx = len(planes)
        ptype = 0 if abs(nx) == 1 else (1 if abs(ny) == 1 else (2 if abs(nz) == 1 else 3))
        planes.append((float(nx), float(ny), float(nz), float(d), ptype))
        return idx

    nodes = []
    for i, (nx, ny, nz, d) in enumerate(hull0_planes):
        p = add_plane(nx, ny, nz, d)
        front = i + 1 if i + 1 < len(hull0_planes) else -1
        nodes.append((p, front, -2))

    clipnodes = []
    for i, (nx, ny, nz, d) in enumerate(hull1_planes):
        p = add_plane(nx, ny, nz, d)
        front = i + 1 if i + 1 < len(hull1_planes) else -1
        clipnodes.append((p, front, -2))

    ents = (
        '{\n"classname" "worldspawn"\n}\n'
        '{\n"classname" "info_player_deathmatch"\n"origin" "64 64 24"\n}\n'
        '{\n"classname" "info_player_start"\n"origin" "64 64 24"\n}\n'
        '{\n"classname" "item_health"\n"origin" "48 48 0"\n}\n'
    )
    lump_ents = ents.encode('latin1') + b'\x00'
    lump_planes = b''.join(struct.pack('<3ffi', *p) for p in planes)
    lump_miptex = struct.pack('<ii', 1, 8) + b'solid\x00' + b'\x00' * 10
    lump_nodes = b''.join(
        struct.pack('<ihh3h3hHH', p, f, b, 0, 0, 0, 0, 0, 0, 0, 0)
        for p, f, b in nodes
    )
    lump_clipnodes = b''.join(struct.pack('<ihh', p, f, b) for p, f, b in clipnodes)
    lump_leaves = (
        struct.pack('<ii3h3hHH4B', -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        + struct.pack('<ii3h3hHH4B', -2, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    )
    lump_models = struct.pack(
        '<3f3f3f4i3i',
        0.0, 0.0, 0.0,
        128.0, 128.0, 128.0,
        0.0, 0.0, 0.0,
        0, 0, 0, 0,
        2, 0, 0,
    )

    lumps = [b''] * 15
    lumps[0] = lump_ents
    lumps[1] = lump_planes
    lumps[2] = lump_miptex
    lumps[5] = lump_nodes
    lumps[9] = lump_clipnodes
    lumps[10] = lump_leaves
    lumps[14] = lump_models

    header_size = 4 + 15 * 8
    offset = header_size
    directory = []
    body = bytearray()
    for data in lumps:
        directory.append((offset, len(data)))
        body.extend(data)
        pad = (-len(data)) % 4
        if pad:
            body.extend(b'\x00' * pad)
        offset += len(data) + pad

    header = bytearray(struct.pack('<i', 29))
    for off, length in directory:
        header.extend(struct.pack('<ii', off, length))
    pathlib.Path(path).write_bytes(bytes(header) + bytes(body))


def warm_numba_cache(stream=None):
    """Warm qmap/vprofile.py's @njit(cache=True) kernels once before forking/spawning.

    Only runs if ``vprofile`` was already imported by the discovered tests (so
    Numba-free runs and targeted non-vprofile runs pay zero warmup cost).
    """
    vprofile = sys.modules.get('vprofile')
    if vprofile is None:
        return False
    try:
        with tempfile.TemporaryDirectory() as td:
            bsp_path = os.path.join(td, 'warmup.bsp')
            _write_minimal_bsp29(bsp_path)
            with contextlib.redirect_stdout(io.StringIO()):
                vprofile.profile(bsp_path, rj=True)
                vprofile.profile(bsp_path, mode='sp')
        return True
    except Exception as exc:
        if stream is not None:
            stream.write(f'warning: Numba warmup skipped ({exc})\n')
            stream.flush()
        return False


def _positive_int(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError('must be >= 1')
    return parsed


def _non_negative_int(value):
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError('must be >= 0')
    return parsed


def _convert_select_pattern(pattern):
    if '*' not in pattern:
        return f'*{pattern}*'
    return pattern


def build_parser():
    parser = argparse.ArgumentParser(
        description='Run unittest suite in parallel at the individual test-method level.'
    )
    parser.add_argument(
        '-j', '--jobs',
        type=_positive_int,
        default=DEFAULT_WORKERS,
        help=f'Number of worker processes (default: {DEFAULT_WORKERS}).',
    )
    parser.add_argument(
        '-p', '--pattern',
        default='test*.py',
        help="Pattern to match test files (default: 'test*.py').",
    )
    parser.add_argument(
        '-k',
        dest='test_name_patterns',
        action='append',
        metavar='PATTERN',
        help='Only run tests which match the given substring or glob (repeatable).',
    )
    parser.add_argument(
        '-s', '--start-directory',
        default='tests',
        help="Directory to start discovery (default: 'tests').",
    )
    parser.add_argument(
        '-t', '--top-level-directory',
        default=None,
        help='Top-level directory of project (default: start directory).',
    )
    parser.add_argument(
        '--durations',
        type=_non_negative_int,
        default=None,
        metavar='N',
        help='Show the N slowest test cases (0 for all).',
    )
    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Verbose output (print each test result as it completes).',
    )
    parser.add_argument(
        '--shuffle',
        action='store_true',
        help='Shuffle shard execution order to verify order-independence.',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=None,
        help='Random seed used with --shuffle.',
    )
    parser.add_argument(
        '--no-warmup',
        action='store_true',
        help='Skip pre-pool Numba cache warmup.',
    )
    return parser


def _resolve_start_dir(start_dir):
    if start_dir == 'tests' and not os.path.isdir(start_dir):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        if os.path.isdir(script_dir):
            return script_dir
    return start_dir


def _emit_events(events, verbose, stream):
    for char, desc, label in events:
        if verbose:
            stream.write(f'{desc} ... {label}\n')
        else:
            stream.write(char)
    stream.flush()


def _merge_outcome(totals, shard_result, verbose, stream):
    totals['tests_run'] += shard_result['tests_run']
    totals['failures'].extend(shard_result['failures'])
    totals['errors'].extend(shard_result['errors'])
    totals['skipped'].extend(shard_result['skipped'])
    totals['expected_failures'].extend(shard_result['expected_failures'])
    totals['unexpected_successes'].extend(shard_result['unexpected_successes'])
    totals['durations'].extend(shard_result['durations'])
    _emit_events(shard_result['events'], verbose, stream)


def _format_and_print_report(totals, elapsed, durations_limit, verbose, stream):
    if not verbose and (
        totals['tests_run']
        or totals['failures']
        or totals['errors']
        or totals['unexpected_successes']
    ):
        stream.write('\n')

    sep1 = '=' * 70
    sep2 = '-' * 70

    for label, tb in totals['errors']:
        stream.write(f'{sep1}\nERROR: {label}\n{sep2}\n{tb}\n')

    for label, tb in totals['failures']:
        stream.write(f'{sep1}\nFAIL: {label}\n{sep2}\n{tb}\n')

    for label in totals['unexpected_successes']:
        stream.write(f'{sep1}\nUNEXPECTED SUCCESS: {label}\n{sep2}\n')

    if durations_limit is not None:
        stream.write('Slowest test durations\n')
        stream.write(f'{sep2}\n')
        sorted_durations = sorted(totals['durations'], key=lambda item: item[0], reverse=True)
        shown = sorted_durations if durations_limit == 0 else sorted_durations[:durations_limit]
        if shown:
            for dur, desc in shown:
                dur_str = f'{dur:.3f}s'
                stream.write(f'{dur_str:<10} {desc}\n')
        else:
            stream.write('(no test durations)\n')
        stream.write('\n')

    run_count = totals['tests_run']
    plural = '' if run_count == 1 else 's'
    stream.write(f'{sep2}\nRan {run_count} test{plural} in {elapsed:.3f}s\n\n')

    infos = []
    if totals['failures']:
        infos.append(f"failures={len(totals['failures'])}")
    if totals['errors']:
        infos.append(f"errors={len(totals['errors'])}")
    if totals['unexpected_successes']:
        infos.append(f"unexpected successes={len(totals['unexpected_successes'])}")
    if totals['skipped']:
        infos.append(f"skipped={len(totals['skipped'])}")
    if totals['expected_failures']:
        infos.append(f"expected failures={len(totals['expected_failures'])}")

    failed = bool(totals['failures'] or totals['errors'] or totals['unexpected_successes'])
    if failed:
        stream.write('FAILED')
        if infos:
            stream.write(f" ({', '.join(infos)})")
        stream.write('\n')
        stream.flush()
        return 1

    if run_count == 0:
        stream.write('NO TESTS RAN\n')
        stream.flush()
        return 5

    stream.write('OK')
    if infos:
        stream.write(f" ({', '.join(infos)})")
    stream.write('\n')
    stream.flush()
    return 0


def run_parallel(args, stream=None):
    if stream is None:
        stream = sys.stderr

    # Cap thread pools before importing test modules (numpy/scipy/numba).
    apply_worker_env()

    start_dir = _resolve_start_dir(args.start_directory)
    loader = unittest.TestLoader()
    if args.test_name_patterns:
        loader.testNamePatterns = [
            _convert_select_pattern(p) for p in args.test_name_patterns
        ]
    suite = loader.discover(
        start_dir,
        pattern=args.pattern,
        top_level_dir=args.top_level_directory,
    )
    import_root = loader._top_level_dir or os.path.abspath(start_dir)

    shards, local_failed = build_shards(suite)
    if args.shuffle:
        seed = args.seed if args.seed is not None else random.randrange(1 << 32)
        random.Random(seed).shuffle(shards)
        if args.verbose:
            stream.write(f'Shuffled {len(shards)} shards (seed={seed})\n')
            stream.flush()

    workers = min(args.jobs, len(shards)) if shards else 1
    if workers > 1 and not args.no_warmup:
        warm_numba_cache(stream=stream)

    totals = {
        'tests_run': 0,
        'failures': [],
        'errors': [],
        'skipped': [],
        'expected_failures': [],
        'unexpected_successes': [],
        'durations': [],
    }

    t0 = time.perf_counter()

    # Run any discovery-time _FailedTest entries locally so their closures execute cleanly.
    if local_failed:
        local_result = _ShardTestResult()
        unittest.TestSuite(local_failed).run(local_result)
        _merge_outcome(totals, local_result.to_dict(), args.verbose, stream)

    if shards:
        if workers == 1:
            _worker_init(import_root, watch_parent=False)
            for shard in shards:
                outcome = _run_shard(shard)
                _merge_outcome(totals, outcome, args.verbose, stream)
        else:
            executor = ProcessPoolExecutor(
                max_workers=workers,
                mp_context=multiprocessing.get_context('spawn'),
                initializer=_worker_init,
                initargs=(import_root,),
            )
            try:
                future_to_shard = {
                    executor.submit(_run_shard, shard): shard
                    for shard in shards
                }
                for fut in as_completed(future_to_shard):
                    shard = future_to_shard[fut]
                    try:
                        outcome = fut.result()
                    except Exception:
                        label = ', '.join(shard)
                        tb = traceback.format_exc()
                        outcome = {
                            'tests_run': 0,
                            'events': [('E', label, 'ERROR')],
                            'failures': [],
                            'errors': [(label, tb)],
                            'skipped': [],
                            'expected_failures': [],
                            'unexpected_successes': [],
                            'durations': [],
                        }
                    _merge_outcome(totals, outcome, args.verbose, stream)
            except BaseException:
                # Don't drain the queue: drop pending shards and stop running workers.
                procs = list((getattr(executor, '_processes', None) or {}).values())
                executor.shutdown(wait=False, cancel_futures=True)
                for proc in procs:
                    try:
                        proc.terminate()
                    except Exception:
                        pass
                deadline = time.monotonic() + 1.0
                for proc in procs:
                    remaining = max(0.0, deadline - time.monotonic())
                    try:
                        proc.join(timeout=remaining)
                        if proc.is_alive():
                            proc.kill()
                            proc.join(timeout=0.5)
                    except Exception:
                        pass
                raise
            else:
                executor.shutdown()

    elapsed = time.perf_counter() - t0
    return _format_and_print_report(
        totals,
        elapsed=elapsed,
        durations_limit=args.durations,
        verbose=args.verbose,
        stream=stream,
    )


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run_parallel(args)
    except KeyboardInterrupt:
        sys.stderr.write('\nInterrupted\n')
        sys.stderr.flush()
        return 130


if __name__ == '__main__':
    raise SystemExit(main())
