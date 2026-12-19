"""Regression tests for cross-module Numba `@njit(cache=True)` cache invalidation (CDEFG-115)."""

import ast
import importlib
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
import warnings

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
QMAP_DIR = REPO_ROOT / 'qmap'
if str(QMAP_DIR) not in sys.path:
    sys.path.insert(0, str(QMAP_DIR))

HAS_NUMBA = importlib.util.find_spec('numba') is not None


def _run_py(args, *, env):
    proc = subprocess.run(
        [sys.executable, *args],
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f'subprocess failed (rc={proc.returncode}): {args}\n'
            f'stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}'
        )
    return proc.stdout.strip()


def _base_env(temp_dir, *, cache_dir=None):
    env = dict(os.environ)
    # Put temp_dir first so isolated test modules take priority over repo/stdlib names,
    # and include QMAP_DIR so they can `import numba_cache`.
    py_paths = [str(temp_dir), str(QMAP_DIR)]
    if env.get('PYTHONPATH'):
        py_paths.append(env['PYTHONPATH'])
    env['PYTHONPATH'] = os.pathsep.join(py_paths)
    env['NUMBA_NUM_THREADS'] = '1'
    if cache_dir is None:
        env.pop('NUMBA_CACHE_DIR', None)
    else:
        env['NUMBA_CACHE_DIR'] = str(cache_dir)
    return env


@unittest.skipUnless(HAS_NUMBA, 'numba required for cross-module cache invalidation tests')
class TestNumbaCrossModuleCache(unittest.TestCase):
    def test_cross_module_invalidation_and_warm_cache_hit(self):
        """Editing an imported @njit helper invalidates caller caches without clearing __pycache__,
        even with preserved mtime and revert, while keeping unrelated kernels cached."""
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            dep_path = td_p / 'dep_helper.py'
            caller_path = td_p / 'caller_kernels.py'

            dep_v1 = (
                'from numba import njit\n'
                '@njit(cache=True)\n'
                'def helper(x):\n'
                '    return x + 1\n'
            )
            # Different byte length so CPython's own timestamp+size `.pyc` check
            # reloads `dep_helper.py`, while preserving the exact old `st_mtime`
            # below proves Numba invalidation does NOT rely on mtime > .nbi mtime.
            dep_v2 = (
                'from numba import njit\n'
                '@njit(cache=True)\n'
                'def helper(x):\n'
                '    return x + 17\n'
            )
            dep_path.write_text(dep_v1, encoding='utf-8')

            caller_path.write_text(
                'import numpy as np\n'
                'from numba import njit, prange\n'
                'import dep_helper\n'
                'import numba_cache\n'
                '\n'
                '_alias_helper = dep_helper.helper\n'
                '\n'
                '@njit(cache=True)\n'
                'def direct(x):\n'
                '    return dep_helper.helper(x) * 2\n'
                '\n'
                '@njit(cache=True)\n'
                'def _mid(x):\n'
                '    return dep_helper.helper(x) + 10\n'
                '\n'
                '@njit(cache=True)\n'
                'def outer(x):\n'
                '    return _mid(x) * 3\n'
                '\n'
                '@njit(cache=True)\n'
                'def via_alias(x):\n'
                '    return _alias_helper(x) + 100\n'
                '\n'
                '@njit(parallel=True, cache=True)\n'
                'def par_caller(arr):\n'
                '    out = np.empty(len(arr), np.int64)\n'
                '    for i in prange(len(arr)):\n'
                '        out[i] = dep_helper.helper(arr[i])\n'
                '    return out\n'
                '\n'
                '@njit(cache=True)\n'
                'def unrelated(x):\n'
                '    return x * 5\n'
                '\n'
                'numba_cache.bind_module_caches(globals())\n',
                encoding='utf-8',
            )

            probe = (
                'import json, numpy as np, caller_kernels as c\n'
                'res = {\n'
                '    "direct": int(c.direct(4)),\n'
                '    "outer": int(c.outer(4)),\n'
                '    "via_alias": int(c.via_alias(4)),\n'
                '    "par_caller": c.par_caller(np.array([4, 5], dtype=np.int64)).tolist(),\n'
                '    "unrelated": int(c.unrelated(4)),\n'
                '    "stats": {\n'
                '        name: [sum(getattr(c, name).stats.cache_hits.values()),\n'
                '               sum(getattr(c, name).stats.cache_misses.values())]\n'
                '        for name in ("direct", "outer", "via_alias", "par_caller", "unrelated")\n'
                '    },\n'
                '}\n'
                'print(json.dumps(res))\n'
            )
            env = _base_env(td_p, cache_dir=None)

            # Run 1 (cold): populates in-tree td/__pycache__
            r1 = json.loads(_run_py(['-c', probe], env=env))
            self.assertEqual(r1['direct'], 10)
            self.assertEqual(r1['outer'], 45)
            self.assertEqual(r1['via_alias'], 105)
            self.assertEqual(r1['par_caller'], [5, 6])
            self.assertEqual(r1['unrelated'], 20)
            for name in ('direct', 'outer', 'via_alias', 'par_caller', 'unrelated'):
                self.assertEqual(r1['stats'][name], [0, 1], f'cold run stats for {name}')
            pycache = td_p / '__pycache__'
            self.assertTrue(any(pycache.glob('caller_kernels.*.nbi')))

            # Run 2 (warm): every kernel hits cache with zero recompilation
            r2 = json.loads(_run_py(['-c', probe], env=env))
            self.assertEqual(r2['direct'], 10)
            self.assertEqual(r2['outer'], 45)
            self.assertEqual(r2['via_alias'], 105)
            self.assertEqual(r2['par_caller'], [5, 6])
            self.assertEqual(r2['unrelated'], 20)
            for name in ('direct', 'outer', 'via_alias', 'par_caller', 'unrelated'):
                self.assertEqual(r2['stats'][name], [1, 0], f'warm run stats for {name}')

            # Edit dep_helper.py while preserving old mtime/atime (defeats mtime-only checks)
            st_before = dep_path.stat()
            dep_path.write_text(dep_v2, encoding='utf-8')
            os.utime(dep_path, ns=(st_before.st_atime_ns, st_before.st_mtime_ns))

            # Run 3 (after dep edit, WITHOUT deleting __pycache__):
            # all 4 cross-module callers invalidate and pick up x + 17; unrelated stays cached!
            r3 = json.loads(_run_py(['-c', probe], env=env))
            self.assertEqual(r3['direct'], 42)
            self.assertEqual(r3['outer'], 93)
            self.assertEqual(r3['via_alias'], 121)
            self.assertEqual(r3['par_caller'], [21, 22])
            self.assertEqual(r3['unrelated'], 20)
            for name in ('direct', 'outer', 'via_alias', 'par_caller'):
                self.assertEqual(r3['stats'][name], [0, 1], f'post-edit invalidation for {name}')
            self.assertEqual(r3['stats']['unrelated'], [1, 0], 'unrelated kernel should stay cached')

            # Run 4 (warm after recompile): all 5 kernels hit cache again
            r4 = json.loads(_run_py(['-c', probe], env=env))
            self.assertEqual(r4['direct'], 42)
            self.assertEqual(r4['par_caller'], [21, 22])
            for name in ('direct', 'outer', 'via_alias', 'par_caller', 'unrelated'):
                self.assertEqual(r4['stats'][name], [1, 0], f're-warmed stats for {name}')

            # Revert dep_helper.py back to v1 (simulating git checkout with older mtime)
            dep_path.write_text(dep_v1, encoding='utf-8')
            os.utime(dep_path, ns=(st_before.st_atime_ns, st_before.st_mtime_ns))

            # Run 5 (after revert): cross-module callers invalidate back to x + 1
            r5 = json.loads(_run_py(['-c', probe], env=env))
            self.assertEqual(r5['direct'], 10)
            self.assertEqual(r5['outer'], 45)
            self.assertEqual(r5['via_alias'], 105)
            self.assertEqual(r5['par_caller'], [5, 6])
            for name in ('direct', 'outer', 'via_alias', 'par_caller'):
                self.assertEqual(r5['stats'][name], [0, 1], f'post-revert invalidation for {name}')
            self.assertEqual(r5['stats']['unrelated'], [1, 0])

    def test_three_hop_transitive_invalidation_stdlib_shadow_and_cache_dir(self):
        """A -> B -> trace (shadowing stdlib `trace`) invalidates A when leaf `trace.py`
        changes under NUMBA_CACHE_DIR, and script execution shares the cache with imports."""
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            cache_dir = td_p / 'nb_cache'
            leaf_path = td_p / 'trace.py'
            mid_path = td_p / 'mid_mod.py'
            top_path = td_p / 'top_mod.py'

            leaf_path.write_text(
                'from numba import njit\n'
                '@njit(cache=True)\n'
                'def leaf_fn(x):\n'
                '    return x + 10\n',
                encoding='utf-8',
            )
            mid_path.write_text(
                'from numba import njit\n'
                'import numba_cache\n'
                'import trace\n'
                '@njit(cache=True)\n'
                'def mid_fn(x):\n'
                '    return trace.leaf_fn(x) * 2\n'
                'numba_cache.bind_module_caches(globals())\n',
                encoding='utf-8',
            )
            top_path.write_text(
                'import json\n'
                'from numba import njit\n'
                'import mid_mod\n'
                'import numba_cache\n'
                '@njit(cache=True)\n'
                'def top_fn(x):\n'
                '    return mid_mod.mid_fn(x) + 1\n'
                'numba_cache.bind_module_caches(globals())\n'
                'if __name__ == "__main__":\n'
                '    val = int(top_fn(3))\n'
                '    print(json.dumps([val, sum(top_fn.stats.cache_hits.values()), '
                'sum(top_fn.stats.cache_misses.values())]))\n',
                encoding='utf-8',
            )

            env = _base_env(td_p, cache_dir=cache_dir)

            # Run 1 as script: cold compile into NUMBA_CACHE_DIR
            r1 = json.loads(_run_py([str(top_path)], env=env))
            self.assertEqual(r1, [27, 0, 1])

            # Run 2 via import: shares the exact same augmented cache stamp -> cache hit!
            probe = (
                'import json, top_mod\n'
                'val = int(top_mod.top_fn(3))\n'
                'print(json.dumps([val, sum(top_mod.top_fn.stats.cache_hits.values()), '
                'sum(top_mod.top_fn.stats.cache_misses.values())]))\n'
            )
            r2 = json.loads(_run_py(['-c', probe], env=env))
            self.assertEqual(r2, [27, 1, 0])

            # Edit ONLY leaf `trace.py` (neither mid_mod.py nor top_mod.py touched)
            leaf_path.write_text(
                'from numba import njit\n'
                '@njit(cache=True)\n'
                'def leaf_fn(x):\n'
                '    return x + 50\n',
                encoding='utf-8',
            )

            # Run 3 via import: top_mod automatically invalidates across the 2-hop chain
            r3 = json.loads(_run_py(['-c', probe], env=env))
            self.assertEqual(r3, [107, 0, 1])

            # Run 4 as script: hits the newly compiled cache
            r4 = json.loads(_run_py([str(top_path)], env=env))
            self.assertEqual(r4, [107, 1, 0])

    def test_all_qmap_cross_module_njit_callers_are_stamped(self):
        """Structural invariant: every cross-module @njit(cache=True) kernel in qmap/
        must carry augmented dependency stamps matching its discovered dependencies."""
        import combatprofile
        import ctfprofile
        import duelprofile
        import numba_cache
        import vprofile

        def _stamp_dep_keys(disp):
            stamp = disp._cache._cache_file._source_stamp
            if isinstance(stamp, tuple) and len(stamp) == 3 and stamp[0] == numba_cache.STAMP_TAG:
                return tuple(k for k, _ in stamp[2])
            return ()

        # Explicit checks for all 4 CDEFG-115 cross-module caller modules
        for name in ('_overlooks_q2_numba', '_trace_wall_q2', '_scan_passages_q2_numba'):
            self.assertEqual(_stamp_dep_keys(getattr(vprofile, name)), ('trace.py',), name)
        # Unrelated Q1 kernel in vprofile must NOT be invalidated by trace.py edits
        self.assertEqual(_stamp_dep_keys(vprofile._los), ())

        for name in (
            '_los_multi', '_is_anchor_leaf', '_los_mask_from_point',
            '_los_mask_from_points', '_max_los_to_target', '_hull1_clear',
            '_has_hook_anchor', '_build_hook_edges',
        ):
            self.assertEqual(_stamp_dep_keys(getattr(ctfprofile, name)), ('vprofile.py',), name)

        for name in ('_rep_overlook_power', '_compute_visibility_metrics'):
            self.assertEqual(_stamp_dep_keys(getattr(combatprofile, name)), ('vprofile.py',), name)

        for name in ('_los_mask_from_observers', '_overlook_counts', '_observers_seeing_target'):
            self.assertEqual(_stamp_dep_keys(getattr(duelprofile, name)), ('vprofile.py',), name)

        # Imported dispatcher aliases in combatprofile/duelprofile must NOT have their
        # vprofile-owned cache stamp overwritten with vprofile.py.
        self.assertIs(combatprofile._los_multi_exact, vprofile._los_multi_exact)
        self.assertIs(duelprofile._los_multi_exact, vprofile._los_multi_exact)
        self.assertEqual(_stamp_dep_keys(vprofile._los_multi_exact), ())

        # Generic invariant across EVERY Numba-importing module in qmap/:
        discovered_mods = []
        for path in sorted(QMAP_DIR.glob('*.py')):
            if path.name == 'numba_cache.py':
                continue
            tree = ast.parse(path.read_text(encoding='utf-8'), str(path))
            imports_numba = any(
                (isinstance(n, ast.Import) and any(a.name == 'numba' or a.name.startswith('numba.') for a in n.names))
                or (isinstance(n, ast.ImportFrom) and n.module and (n.module == 'numba' or n.module.startswith('numba.')))
                for n in ast.walk(tree)
            )
            if imports_numba:
                discovered_mods.append(path.stem)
        self.assertTrue(
            {'trace', 'vprofile', 'ctfprofile', 'combatprofile', 'duelprofile', 'trafficprofile'}.issubset(discovered_mods),
            f'Unexpected Numba module inventory: {discovered_mods}',
        )

        for mod_name in discovered_mods:
            mod = importlib.import_module(mod_name)
            mfile = os.path.realpath(mod.__file__)
            for name, obj in mod.__dict__.items():
                if not numba_cache._is_dispatcher(obj):
                    continue
                if os.path.realpath(obj.py_func.__code__.co_filename) != mfile:
                    continue
                cache = getattr(obj, '_cache', None)
                if cache is None or getattr(cache, 'cache_path', None) is None:
                    continue
                discovered = numba_cache.discover_dependency_files(obj)
                if not discovered:
                    continue
                expected = tuple(sorted(
                    os.path.relpath(p, os.path.dirname(mfile)).replace('\\', '/')
                    for p in discovered
                ))
                self.assertEqual(
                    _stamp_dep_keys(obj),
                    expected,
                    f'{mod.__name__}.{name} is missing numba_cache dependency stamp for {expected}',
                )

    def test_bind_is_idempotent_and_fallback_disables_cache(self):
        import numba_cache
        import vprofile

        # Idempotency: re-binding produces the exact same stamp without nesting
        before = vprofile._overlooks_q2_numba._cache._cache_file._source_stamp
        numba_cache.bind_module_caches(vars(vprofile))
        after = vprofile._overlooks_q2_numba._cache._cache_file._source_stamp
        self.assertEqual(before, after)

        # Defensive fallback when a cache lacks `_cache_file._source_stamp`
        class _OpaqueCache:
            cache_path = '/tmp/opaque'

        class _FakeDispatcher:
            __name__ = '_fake_kernel'
            py_func = vprofile._overlooks_q2_numba.py_func

            def __init__(self):
                self._cache = _OpaqueCache()
                self.disabled = False

            def disable_caching(self):
                self.disabled = True

        fake = _FakeDispatcher()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            deps = numba_cache.bind_dispatcher_cache(fake)
        self.assertTrue(deps)
        self.assertTrue(fake.disabled)
        self.assertTrue(any(issubclass(w.category, RuntimeWarning) for w in caught))

        # NullCache (cache_path=None) is skipped cleanly without warning
        class _NullCache:
            cache_path = None

        fake_null = _FakeDispatcher()
        fake_null._cache = _NullCache()
        with warnings.catch_warnings(record=True) as caught_null:
            warnings.simplefilter('always')
            self.assertEqual(numba_cache.bind_dispatcher_cache(fake_null), ())
        self.assertFalse(fake_null.disabled)
        self.assertEqual(caught_null, [])


class TestNumbaCacheImportWithoutNumba(unittest.TestCase):
    def test_numba_cache_module_imports_cleanly(self):
        import numba_cache

        self.assertFalse(numba_cache._is_dispatcher(lambda x: x))
        self.assertEqual(numba_cache.bind_module_caches({}), {})


if __name__ == '__main__':
    unittest.main()
