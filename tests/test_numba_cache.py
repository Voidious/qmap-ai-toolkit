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
import types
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


def _base_env(temp_dir, *, cache_dir=None, write_bytecode=False):
    env = dict(os.environ)
    # Put temp_dir first so isolated test modules take priority over repo/stdlib names,
    # and include QMAP_DIR so they can `import numba_cache`.
    py_paths = [str(temp_dir), str(QMAP_DIR)]
    if env.get('PYTHONPATH'):
        py_paths.append(env['PYTHONPATH'])
    env['PYTHONPATH'] = os.pathsep.join(py_paths)
    env['NUMBA_NUM_THREADS'] = '1'
    env.pop('PYTHONPYCACHEPREFIX', None)
    if write_bytecode:
        env.pop('PYTHONDONTWRITEBYTECODE', None)
    else:
        # Avoid CPython's 1-second (mtime, size) `.pyc` cache serving stale bytecode
        # after fast in-place module rewrites in isolated test directories.
        env['PYTHONDONTWRITEBYTECODE'] = '1'
    if cache_dir is None:
        env.pop('NUMBA_CACHE_DIR', None)
    else:
        env['NUMBA_CACHE_DIR'] = str(cache_dir)
    return env


def _parse_module_bindings(mod_path, parse_cache):
    """Parse top-level imports and assignments in a Python module (cached by path)."""
    if mod_path in parse_cache:
        return parse_cache[mod_path]
    tree = ast.parse(pathlib.Path(mod_path).read_text(encoding='utf-8'), mod_path)
    imports = {}
    from_imports = {}
    assigns = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                imports[alias.asname or alias.name.split('.')[0]] = alias.name
        elif isinstance(stmt, ast.ImportFrom) and stmt.module and stmt.level == 0:
            for alias in stmt.names:
                if alias.name != '*':
                    from_imports[alias.asname or alias.name] = (stmt.module, alias.name)
        elif isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    assigns.setdefault(tgt.id, []).append(stmt.value)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            assigns.setdefault(stmt.target.id, []).append(stmt.value)
    result = (imports, from_imports, assigns)
    parse_cache[mod_path] = result
    return result


_PURE_NUMPY_CALLS = frozenset({
    'array', 'asarray', 'ascontiguousarray', 'zeros', 'ones', 'full',
    'arange', 'linspace', 'eye', 'identity',
    'int8', 'int16', 'int32', 'int64',
    'uint8', 'uint16', 'uint32', 'uint64',
    'float32', 'float64', 'bool_',
    'sqrt', 'sin', 'cos', 'tan', 'deg2rad', 'rad2deg',
})


def _resolve_local_module(mod_name, search_dir):
    cand = pathlib.Path(search_dir) / f'{mod_name.split(".")[0]}.py'
    if cand.is_file():
        return os.path.realpath(cand)
    return None


def _trace_constant_origins(mod_path, var_name, *, parse_cache, is_origin_module=False, visiting=None):
    """Return `(origin_files, untraceable)` for a module-level constant `var_name`.

    Follows local literal expressions, intra-module aliases, `from mod import X`,
    and `mod.attr` copies (including multi-hop re-exports like
    `ctfprofile.EYE = vprofile.EYE` -> `vprofile.py` -> `games.py`).
    """
    if visiting is None:
        visiting = set()
    key = (mod_path, var_name)
    if key in visiting:
        return set(), []
    visiting.add(key)

    imports, from_imports, assigns = _parse_module_bindings(mod_path, parse_cache)
    mod_dir = os.path.dirname(mod_path)
    origins = set()
    untraceable = []

    def _walk_expr(node):
        if isinstance(node, ast.Constant):
            return
        if isinstance(node, ast.UnaryOp):
            _walk_expr(node.operand)
            return
        if isinstance(node, ast.BinOp):
            _walk_expr(node.left)
            _walk_expr(node.right)
            return
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            for elt in node.elts:
                _walk_expr(elt)
            return
        if isinstance(node, ast.Call):
            if (isinstance(node.func, ast.Name)
                    and node.func.id in ('int', 'float', 'bool', 'str', 'tuple', 'frozenset')
                    and not node.keywords):
                for arg in node.args:
                    _walk_expr(arg)
                return
            is_pure_lib_call = False
            if isinstance(node.func, ast.Name) and node.func.id in from_imports:
                src_mod, orig_name = from_imports[node.func.id]
                is_pure_lib_call = (
                    src_mod == 'math'
                    or (src_mod == 'numpy' and orig_name in _PURE_NUMPY_CALLS)
                )
            elif (isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id in imports):
                src_mod = imports[node.func.value.id]
                is_pure_lib_call = (
                    src_mod == 'math'
                    or (src_mod == 'numpy' and node.func.attr in _PURE_NUMPY_CALLS)
                )
            if is_pure_lib_call:
                for arg in node.args:
                    _walk_expr(arg)
                for kw in node.keywords:
                    _walk_expr(kw.value)
                return
            if not is_origin_module:
                untraceable.append(f'{os.path.basename(mod_path)}:{var_name}')
            return
        if isinstance(node, ast.Name):
            if node.id in imports:
                local_dep = _resolve_local_module(imports[node.id], mod_dir)
                if local_dep:
                    origins.add(local_dep)
                return
            sub_o, sub_u = _trace_constant_origins(
                mod_path, node.id, parse_cache=parse_cache,
                is_origin_module=is_origin_module, visiting=visiting,
            )
            origins.update(sub_o)
            untraceable.extend(sub_u)
            return
        if isinstance(node, ast.Attribute):
            attrs = []
            cur = node
            while isinstance(cur, ast.Attribute):
                attrs.append(cur.attr)
                cur = cur.value
            attrs.reverse()
            if isinstance(cur, ast.Name):
                if cur.id in imports:
                    local_dep = _resolve_local_module(imports[cur.id], mod_dir)
                    if local_dep:
                        origins.add(local_dep)
                        sub_o, _ = _trace_constant_origins(
                            local_dep, attrs[0], parse_cache=parse_cache,
                            is_origin_module=True, visiting=visiting,
                        )
                        origins.update(sub_o)
                    return
                sub_o, sub_u = _trace_constant_origins(
                    mod_path, cur.id, parse_cache=parse_cache,
                    is_origin_module=is_origin_module, visiting=visiting,
                )
                origins.update(sub_o)
                untraceable.extend(sub_u)
                return
            _walk_expr(cur)
            return
        if not is_origin_module:
            untraceable.append(f'{os.path.basename(mod_path)}:{var_name}')

    if var_name in from_imports:
        src_mod, orig_name = from_imports[var_name]
        local_dep = _resolve_local_module(src_mod, mod_dir)
        if local_dep:
            origins.add(local_dep)
            sub_o, _ = _trace_constant_origins(
                local_dep, orig_name, parse_cache=parse_cache,
                is_origin_module=True, visiting=visiting,
            )
            origins.update(sub_o)
        return origins, untraceable

    if var_name in assigns:
        for rhs in assigns[var_name]:
            _walk_expr(rhs)
        return origins, untraceable

    if not is_origin_module:
        untraceable.append(f'{os.path.basename(mod_path)}:{var_name}')
    return origins, untraceable


_MISSING = object()


def _kernel_frozen_constant_origins(dispatcher, numba_cache_mod, parse_cache):
    """Collect external local source files behind any frozen scalar/value globals
    referenced by `dispatcher` (or any `@njit` helper it transitively calls)."""
    own_file = os.path.realpath(dispatcher.py_func.__code__.co_filename)
    lib_roots = numba_cache_mod._library_roots()
    origins = set()
    untraceable = []
    visited = set()

    def _inspect_module(mod, names):
        mfile_raw = getattr(mod, '__file__', None)
        mfile = os.path.realpath(mfile_raw) if mfile_raw else ''
        is_local_py = (
            bool(mfile)
            and mfile.endswith('.py')
            and os.path.isfile(mfile)
            and not numba_cache_mod._is_external_library_file(mfile, lib_roots)
        )
        for attr_name in names:
            attr = getattr(mod, attr_name, _MISSING)
            if attr is _MISSING:
                continue
            if numba_cache_mod._is_dispatcher(attr):
                _walk(attr.py_func)
            elif is_local_py and not callable(attr) and not isinstance(attr, types.ModuleType):
                origins.add(mfile)
                sub_o, _ = _trace_constant_origins(
                    mfile, attr_name, parse_cache=parse_cache, is_origin_module=True,
                )
                origins.update(sub_o)

    def _walk(py_func):
        fid = id(py_func)
        if fid in visited:
            return
        visited.add(fid)

        fpath = os.path.realpath(py_func.__code__.co_filename)
        globs = py_func.__globals__
        names = numba_cache_mod._collect_code_names(py_func.__code__)
        for nm in names:
            if nm not in globs:
                continue
            obj = globs[nm]
            if numba_cache_mod._is_dispatcher(obj):
                _walk(obj.py_func)
            elif isinstance(obj, types.ModuleType):
                _inspect_module(obj, names)
            elif not callable(obj):
                sub_o, sub_u = _trace_constant_origins(fpath, nm, parse_cache=parse_cache)
                origins.update(sub_o)
                untraceable.extend(sub_u)
        if py_func.__closure__:
            for cell in py_func.__closure__:
                try:
                    val = cell.cell_contents
                except ValueError:
                    continue
                if numba_cache_mod._is_dispatcher(val):
                    _walk(val.py_func)
                elif isinstance(val, types.ModuleType):
                    _inspect_module(val, names)

    _walk(dispatcher.py_func)
    origins.discard(own_file)
    return origins, untraceable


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
            self.assertNotEqual(len(dep_v1.encode('utf-8')), len(dep_v2.encode('utf-8')))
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
            # Keep `.pyc` writes enabled here to verify in-tree `__pycache__`
            # coexistence between CPython bytecode and Numba `.nbi`/`.nbc` files.
            env = _base_env(td_p, cache_dir=None, write_bytecode=True)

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
            self.assertTrue(any(pycache.glob('dep_helper.*.pyc')))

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

            leaf_v1 = (
                'from numba import njit\n'
                '@njit(cache=True)\n'
                'def leaf_fn(x):\n'
                '    return x + 10\n'
            )
            # Keep identical byte length so this test catches size-only cache regressions;
            # PYTHONDONTWRITEBYTECODE=1 (plus the mtime bump below) prevents stale `.pyc` hits.
            leaf_v2 = (
                'from numba import njit\n'
                '@njit(cache=True)\n'
                'def leaf_fn(x):\n'
                '    return x + 50\n'
            )
            self.assertEqual(len(leaf_v1.encode('utf-8')), len(leaf_v2.encode('utf-8')))
            leaf_path.write_text(leaf_v1, encoding='utf-8')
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
                '    numba_cache.canonicalize_main_module(globals())\n'
                '    val = int(top_fn(3))\n'
                '    print(json.dumps([val, sum(top_fn.stats.cache_hits.values()), '
                'sum(top_fn.stats.cache_misses.values())]))\n',
                encoding='utf-8',
            )

            env = _base_env(td_p, cache_dir=cache_dir)

            # Run 1 as script: cold compile into NUMBA_CACHE_DIR under canonical module name
            r1 = json.loads(_run_py([str(top_path)], env=env))
            self.assertEqual(r1, [27, 0, 1])
            poisoned = [
                p.name for p in cache_dir.rglob('*.nbc')
                if b'__main__' in p.read_bytes() or b'__mp_main__' in p.read_bytes()
            ]
            self.assertEqual(poisoned, [], f'Script run wrote ephemeral module name into {poisoned}')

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
            st_leaf = leaf_path.stat()
            leaf_path.write_text(leaf_v2, encoding='utf-8')
            new_mtime_ns = max(leaf_path.stat().st_mtime_ns, st_leaf.st_mtime_ns + 2_000_000_000)
            os.utime(leaf_path, ns=(st_leaf.st_atime_ns, new_mtime_ns))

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
        import q2modes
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
        for name in (
            '_q2_los_clear', '_los_mask_from_point_q2', '_los_mask_from_points_q2',
            '_max_los_to_target_q2', '_q2_box_clear', '_q2_grapple_flight_dist',
            '_build_hook_edges_q2',
        ):
            self.assertEqual(_stamp_dep_keys(getattr(ctfprofile, name)), ('trace.py',), name)

        for name in ('_rep_overlook_power', '_compute_visibility_metrics'):
            self.assertEqual(_stamp_dep_keys(getattr(combatprofile, name)), ('vprofile.py',), name)
        for name in ('_q2_los_clear', '_rep_overlook_power_q2', '_compute_visibility_metrics_q2'):
            self.assertEqual(_stamp_dep_keys(getattr(combatprofile, name)), ('trace.py',), name)

        for name in ('_los_mask_from_observers', '_overlook_counts', '_observers_seeing_target'):
            self.assertEqual(_stamp_dep_keys(getattr(duelprofile, name)), ('vprofile.py',), name)
        for name in (
            '_los_mask_from_observers_q2',
            '_overlook_counts_q2', '_observers_seeing_target_q2',
        ):
            self.assertEqual(
                _stamp_dep_keys(getattr(duelprofile, name)),
                ('combatprofile.py', 'trace.py'),
                name,
            )

        self.assertEqual(_stamp_dep_keys(q2modes._freezetag_thaw_spots_q2), ('trace.py',))

        # Imported dispatcher aliases in combatprofile/duelprofile must NOT have their
        # owning module's cache stamp overwritten.
        self.assertIs(combatprofile._los_multi_exact, vprofile._los_multi_exact)
        self.assertIs(duelprofile._los_multi_exact, vprofile._los_multi_exact)
        self.assertEqual(_stamp_dep_keys(vprofile._los_multi_exact), ())
        self.assertIs(duelprofile._q2_los_clear, combatprofile._q2_los_clear)
        self.assertEqual(_stamp_dep_keys(combatprofile._q2_los_clear), ('trace.py',))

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
            {'trace', 'vprofile', 'ctfprofile', 'combatprofile', 'duelprofile', 'trafficprofile', 'q2modes'}.issubset(discovered_mods),
            f'Unexpected Numba module inventory: {discovered_mods}',
        )

        def _has_main_guard_canonicalize(mod_path):
            tree = ast.parse(pathlib.Path(mod_path).read_text(encoding='utf-8'), str(mod_path))
            main_if = None
            for stmt in tree.body:
                if (
                    isinstance(stmt, ast.If)
                    and isinstance(stmt.test, ast.Compare)
                    and isinstance(stmt.test.left, ast.Name)
                    and stmt.test.left.id == '__name__'
                    and len(stmt.test.ops) == 1
                    and isinstance(stmt.test.ops[0], ast.Eq)
                    and len(stmt.test.comparators) == 1
                    and isinstance(stmt.test.comparators[0], ast.Constant)
                    and stmt.test.comparators[0].value == '__main__'
                ):
                    main_if = stmt
            if main_if is None:
                return True
            canon_idx = None
            main_call_idx = None
            for idx, body_stmt in enumerate(main_if.body):
                for node in ast.walk(body_stmt):
                    if (
                        isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Attribute)
                        and isinstance(node.func.value, ast.Name)
                        and node.func.value.id == 'numba_cache'
                        and node.func.attr == 'canonicalize_main_module'
                    ):
                        if canon_idx is None:
                            canon_idx = idx
                    elif (
                        isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Name)
                        and node.func.id == 'main'
                    ):
                        if main_call_idx is None:
                            main_call_idx = idx
            if canon_idx is None:
                return False
            return main_call_idx is None or canon_idx < main_call_idx

        parse_cache = {}
        for mod_name in discovered_mods:
            mod = importlib.import_module(mod_name)
            expected_path = os.path.realpath(QMAP_DIR / f'{mod_name}.py')
            mfile = os.path.realpath(mod.__file__)
            self.assertEqual(
                mfile,
                expected_path,
                f'import_module({mod_name!r}) resolved to {mfile} instead of {expected_path}',
            )
            has_cached_kernel = False
            for name, obj in mod.__dict__.items():
                if not numba_cache._is_dispatcher(obj):
                    continue
                if os.path.realpath(obj.py_func.__code__.co_filename) != mfile:
                    continue
                cache = getattr(obj, '_cache', None)
                if cache is None or getattr(cache, 'cache_path', None) is None:
                    continue
                has_cached_kernel = True
                self.assertTrue(
                    getattr(cache, '_qmap_ephemeral_main_guarded', False),
                    f'{mod.__name__}.{name} is missing numba_cache ephemeral-__main__ load/save guard '
                    '(call numba_cache.bind_module_caches(globals()))',
                )
                stamped_keys = _stamp_dep_keys(obj)
                discovered = numba_cache.discover_dependency_files(obj)
                if discovered:
                    expected = tuple(sorted(
                        os.path.relpath(p, os.path.dirname(mfile)).replace('\\', '/')
                        for p in discovered
                    ))
                    missing_discovered = sorted(set(expected) - set(stamped_keys))
                    self.assertEqual(
                        missing_discovered,
                        [],
                        f'{mod.__name__}.{name} is missing numba_cache dependency stamp for {missing_discovered}',
                    )
                const_origins, untraceable = _kernel_frozen_constant_origins(obj, numba_cache, parse_cache)
                self.assertEqual(
                    untraceable,
                    [],
                    f'{mod.__name__}.{name} reads module globals {untraceable} whose origins '
                    'cannot be traced statically; pass cross-module values as kernel arguments, '
                    'or extend _trace_constant_origins in tests/test_numba_cache.py if purely local',
                )
                const_keys = {
                    os.path.relpath(p, os.path.dirname(mfile)).replace('\\', '/')
                    for p in const_origins
                }
                missing_const_deps = sorted(const_keys - set(stamped_keys))
                self.assertEqual(
                    missing_const_deps,
                    [],
                    f'{mod.__name__}.{name} freezes cross-module constant(s) from {missing_const_deps} '
                    f'not covered by its cache stamp {stamped_keys}; pass as kernel args or extra_deps',
                )
            if has_cached_kernel:
                self.assertTrue(
                    _has_main_guard_canonicalize(mfile),
                    f'{mod.__name__} defines @njit(cache=True) kernels and a __main__ block without '
                    'calling numba_cache.canonicalize_main_module(globals())',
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

    def test_cli_run_parallel_spawn_worker_cli_no_mp_main_poisoning(self):
        """CLI run -> tests/run_parallel.py spawn worker -> CLI run sharing one cache
        directory never writes __main__/__mp_main__ into .nbc files or raises
        ModuleNotFoundError (both intra-module and cross-module helpers)."""
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            cache_dir = td_p / 'nb_cache'
            tests_dir = td_p / 'suite'
            tests_dir.mkdir()

            prof_p = td_p / 'prof_cli.py'
            prof_p.write_text(
                'import json, sys\n'
                'from numba import njit\n'
                'import numba_cache\n'
                '\n'
                '@njit(cache=True)\n'
                'def helper(x):\n'
                '    return x + 1\n'
                '\n'
                '@njit(cache=True)\n'
                'def caller_a(x):\n'
                '    return helper(x) * 2\n'
                '\n'
                '@njit(cache=True)\n'
                'def caller_b(x):\n'
                '    return helper(x) * 3\n'
                '\n'
                'numba_cache.bind_module_caches(globals())\n'
                '\n'
                'if __name__ == "__main__":\n'
                '    numba_cache.canonicalize_main_module(globals())\n'
                '    fn = caller_a if sys.argv[1] == "a" else caller_b\n'
                '    val = int(fn(5))\n'
                '    print(json.dumps([val, sum(fn.stats.cache_hits.values()), '
                'sum(fn.stats.cache_misses.values())]))\n',
                encoding='utf-8',
            )
            cross_p = td_p / 'cross_cli.py'
            cross_p.write_text(
                'import json\n'
                'from numba import njit\n'
                'import numba_cache\n'
                'import prof_cli\n'
                '\n'
                '@njit(cache=True)\n'
                'def cross_caller(x):\n'
                '    return prof_cli.helper(x) * 4\n'
                '\n'
                'numba_cache.bind_module_caches(globals())\n'
                '\n'
                'if __name__ == "__main__":\n'
                '    numba_cache.canonicalize_main_module(globals())\n'
                '    val = int(cross_caller(5))\n'
                '    print(json.dumps([val, sum(cross_caller.stats.cache_hits.values()), '
                'sum(cross_caller.stats.cache_misses.values())]))\n',
                encoding='utf-8',
            )
            (tests_dir / 'test_spawn_prof.py').write_text(
                'import unittest\n'
                'import cross_cli\n'
                'import prof_cli\n'
                '\n'
                'class SpawnProfCase(unittest.TestCase):\n'
                '    def test_intra_module_spawn_compile(self):\n'
                '        self.assertEqual(int(prof_cli.caller_a(5)), 12)\n'
                '        self.assertEqual(sum(prof_cli.caller_a.stats.cache_hits.values()), 1)\n'
                '        self.assertEqual(int(prof_cli.caller_b(5)), 18)\n'
                '\n'
                '    def test_cross_module_spawn_compile(self):\n'
                '        self.assertEqual(int(cross_cli.cross_caller(5)), 24)\n',
                encoding='utf-8',
            )

            env = _base_env(td_p, cache_dir=cache_dir)

            # 1. Direct CLI run compiles helper + caller_a
            r1 = json.loads(_run_py([str(prof_p), 'a'], env=env))
            self.assertEqual(r1, [12, 0, 1])
            bad1 = [
                p.name for p in cache_dir.rglob('*.nbc')
                if b'__main__' in p.read_bytes() or b'__mp_main__' in p.read_bytes()
            ]
            self.assertEqual(bad1, [])

            # 2. Real tests/run_parallel.py with spawn workers (-j 2) loads helper and
            # compiles both intra-module caller_b and cross-module cross_caller.
            _run_py(
                [str(REPO_ROOT / 'tests' / 'run_parallel.py'), '-s', str(tests_dir), '-j', '2', '--no-warmup'],
                env=env,
            )
            bad2 = [
                p.name for p in cache_dir.rglob('*.nbc')
                if b'__main__' in p.read_bytes() or b'__mp_main__' in p.read_bytes()
            ]
            self.assertEqual(bad2, [])

            # 3. Subsequent non-spawn CLI runs hit warm caches with zero ModuleNotFoundError.
            r3 = json.loads(_run_py([str(prof_p), 'b'], env=env))
            self.assertEqual(r3, [18, 1, 0])
            r4 = json.loads(_run_py([str(cross_p)], env=env))
            self.assertEqual(r4, [24, 1, 0])

    def test_stale_main_and_poisoned_mp_main_caches_self_heal_and_uncanonicalized_refuses_save(self):
        """Guarded dispatchers self-heal pre-existing stale __main__ and poisoned __mp_main__
        .nbc files in-place without clearing cache, and refuse to persist uncanonicalized __main__."""
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            cache_dir = td_p / 'nb_cache'
            mod_p = td_p / 'heal_mod.py'
            mod_p.write_text(
                'import json, os, sys\n'
                'from numba import njit\n'
                'import numba_cache\n'
                '\n'
                '@njit(cache=True)\n'
                'def helper(x):\n'
                '    return x + 1\n'
                '\n'
                '@njit(cache=True)\n'
                'def caller_a(x):\n'
                '    return helper(x) * 2\n'
                '\n'
                '@njit(cache=True)\n'
                'def caller_b(x):\n'
                '    return helper(x) * 3\n'
                '\n'
                '@njit(cache=True)\n'
                'def caller_c(x):\n'
                '    return helper(x) * 4\n'
                '\n'
                'if os.environ.get("ENABLE_GUARD") == "1":\n'
                '    numba_cache.bind_module_caches(globals())\n'
                '\n'
                'if __name__ == "__main__":\n'
                '    if os.environ.get("ENABLE_CANON") == "1":\n'
                '        numba_cache.canonicalize_main_module(globals())\n'
                '    fn = {"a": caller_a, "b": caller_b, "c": caller_c}[sys.argv[1]]\n'
                '    val = int(fn(5))\n'
                '    print(json.dumps([val, sum(fn.stats.cache_hits.values()), '
                'sum(fn.stats.cache_misses.values())]))\n',
                encoding='utf-8',
            )
            spawn_p = td_p / 'spawn_runner.py'
            spawn_p.write_text(
                'import json, multiprocessing, sys\n'
                'def _work(which):\n'
                '    import heal_mod\n'
                '    fn = {"b": heal_mod.caller_b, "c": heal_mod.caller_c}[which]\n'
                '    return [int(fn(5)), sum(fn.stats.cache_hits.values()), '
                'sum(fn.stats.cache_misses.values())]\n'
                'if __name__ == "__main__":\n'
                '    ctx = multiprocessing.get_context("spawn")\n'
                '    with ctx.Pool(1) as pool:\n'
                '        print(json.dumps(pool.apply(_work, (sys.argv[1],))))\n',
                encoding='utf-8',
            )

            # Part A: Prove unguarded flow creates stale __main__ + poisoned __mp_main__ .nbc
            env_unguarded = _base_env(td_p, cache_dir=cache_dir)
            env_unguarded['ENABLE_GUARD'] = '0'
            env_unguarded['ENABLE_CANON'] = '0'
            self.assertEqual(json.loads(_run_py([str(mod_p), 'a'], env=env_unguarded)), [12, 0, 1])
            self.assertEqual(json.loads(_run_py([str(spawn_p), 'b'], env=env_unguarded)), [18, 0, 1])
            self.assertTrue(any(b'__mp_main__' in p.read_bytes() for p in cache_dir.rglob('*.nbc')))

            broken = subprocess.run(
                [sys.executable, str(mod_p), 'b'],
                env=env_unguarded,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(broken.returncode, 0)
            self.assertIn("No module named '__mp_main__'", broken.stderr)

            # Part B: With guard + canonicalize enabled against the EXACT SAME unchanged file
            # and poisoned cache directory, both poisoned __mp_main__ and stale __main__ self-heal.
            env_guarded = _base_env(td_p, cache_dir=cache_dir)
            env_guarded['ENABLE_GUARD'] = '1'
            env_guarded['ENABLE_CANON'] = '1'
            # Self-heals poisoned caller_b (__mp_main__) and stale helper (__main__)
            self.assertEqual(json.loads(_run_py([str(mod_p), 'b'], env=env_guarded)), [18, 0, 1])
            # Spawn worker compiles caller_c without poisoning, even if stale caller_a still exists
            self.assertEqual(json.loads(_run_py([str(spawn_p), 'c'], env=env_guarded)), [24, 0, 1])
            # Warm hits on subsequent CLI runs
            self.assertEqual(json.loads(_run_py([str(mod_p), 'b'], env=env_guarded)), [18, 1, 0])
            self.assertEqual(json.loads(_run_py([str(mod_p), 'c'], env=env_guarded)), [24, 1, 0])
            # Self-heals remaining stale caller_a (__main__) too
            self.assertEqual(json.loads(_run_py([str(mod_p), 'a'], env=env_guarded)), [12, 0, 1])
            self.assertEqual(json.loads(_run_py([str(mod_p), 'a'], env=env_guarded)), [12, 1, 0])
            still_bad = [
                p.name for p in cache_dir.rglob('*.nbc')
                if b'__main__' in p.read_bytes() or b'__mp_main__' in p.read_bytes()
            ]
            self.assertEqual(still_bad, [])

            # Part C: Guarded script that forgets canonicalize_main_module refuses to write __main__ .nbc
            cache_dir_2 = td_p / 'nb_cache_uncanon'
            env_no_canon = _base_env(td_p, cache_dir=cache_dir_2)
            env_no_canon['ENABLE_GUARD'] = '1'
            env_no_canon['ENABLE_CANON'] = '0'
            self.assertEqual(json.loads(_run_py([str(mod_p), 'a'], env=env_no_canon)), [12, 0, 1])
            self.assertEqual(list(cache_dir_2.rglob('*.nbc')), [])
            self.assertEqual(json.loads(_run_py([str(spawn_p), 'b'], env=env_no_canon)), [18, 0, 1])
            self.assertEqual(json.loads(_run_py([str(mod_p), 'b'], env=env_no_canon)), [18, 1, 0])


class TestNumbaCacheImportWithoutNumba(unittest.TestCase):
    def test_numba_cache_module_imports_cleanly(self):
        import numba_cache

        self.assertFalse(numba_cache._is_dispatcher(lambda x: x))
        self.assertEqual(numba_cache.bind_module_caches({}), {})

    def test_canonicalize_main_module_edge_cases(self):
        import numba_cache

        # Non-__main__ globals are returned untouched
        self.assertEqual(numba_cache.canonicalize_main_module({'__name__': 'vprofile'}), 'vprofile')
        # Missing __file__ or non-module exec dict safely returns None
        self.assertIsNone(numba_cache.canonicalize_main_module({'__name__': '__main__'}))
        self.assertIsNone(
            numba_cache.canonicalize_main_module({'__name__': '__main__', '__file__': '/tmp/foo.py'})
        )

        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            good_file = td_p / '_qmap_canon_demo.py'
            good_file.write_text('# stub\n', encoding='utf-8')
            bad_file = td_p / 'not-an-identifier.py'
            bad_file.write_text('# stub\n', encoding='utf-8')

            orig_main = sys.modules.get('__main__')
            try:
                # Invalid identifier stem returns None without mutating __main__
                bad_mod = types.ModuleType('__main__')
                bad_mod.__file__ = str(bad_file)
                sys.modules['__main__'] = bad_mod
                self.assertIsNone(numba_cache.canonicalize_main_module(bad_mod.__dict__))
                self.assertEqual(bad_mod.__name__, '__main__')

                # Name collision with an already-loaded different module returns None
                other_mod = types.ModuleType('_qmap_canon_demo')
                sys.modules['_qmap_canon_demo'] = other_mod
                good_mod = types.ModuleType('__main__')
                good_mod.__file__ = str(good_file)
                sys.modules['__main__'] = good_mod
                try:
                    self.assertIsNone(numba_cache.canonicalize_main_module(good_mod.__dict__))
                    self.assertEqual(good_mod.__name__, '__main__')
                    self.assertIs(sys.modules['_qmap_canon_demo'], other_mod)
                finally:
                    sys.modules.pop('_qmap_canon_demo', None)

                # Clean promotion updates mod.__name__, sys.modules, and own functions/classes only
                ns = good_mod.__dict__
                exec(
                    compile('def own_fn(): pass\nclass OwnCls: pass\n', str(good_file), 'exec'),
                    ns,
                )
                ns['imported_fn'] = numba_cache.bind_module_caches
                ns['imported_cls'] = unittest.TestCase
                promoted = numba_cache.canonicalize_main_module(ns)
                self.assertEqual(promoted, '_qmap_canon_demo')
                self.assertEqual(good_mod.__name__, '_qmap_canon_demo')
                self.assertIs(sys.modules['_qmap_canon_demo'], good_mod)
                self.assertIs(sys.modules['__main__'], good_mod)
                self.assertEqual(ns['own_fn'].__module__, '_qmap_canon_demo')
                self.assertEqual(ns['OwnCls'].__module__, '_qmap_canon_demo')
                self.assertEqual(ns['imported_fn'].__module__, 'numba_cache')
                self.assertEqual(ns['imported_cls'].__module__, unittest.TestCase.__module__)
                # Idempotent second call
                self.assertEqual(numba_cache.canonicalize_main_module(ns), '_qmap_canon_demo')
            finally:
                sys.modules.pop('_qmap_canon_demo', None)
                if orig_main is not None:
                    sys.modules['__main__'] = orig_main

    def test_constant_origin_ast_guard_detects_direct_and_reexported_copies(self):
        """AST constant-origin guard catches both direct (`C = mid.C`) and re-exported
        (`EYE = mid.EYE` -> `defs.py`) copied constants while accepting local literals."""
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            defs_p = td_p / 'defs_mod.py'
            mid_p = td_p / 'mid_mod.py'
            caller_p = td_p / 'caller_mod.py'

            defs_p.write_text(
                'class _Spec:\n'
                '    eye_height = 46\n'
                'QW = _Spec()\n',
                encoding='utf-8',
            )
            mid_p.write_text(
                'import defs_mod\n'
                '_GAME = defs_mod.QW\n'
                'EYE = float(_GAME.eye_height)\n'
                'C = 16\n',
                encoding='utf-8',
            )
            caller_p.write_text(
                'import math\n'
                'import numpy as np\n'
                'import mid_mod\n'
                'LOCAL_LIT = 1 << 3\n'
                'LOCAL_DERIVED = LOCAL_LIT + 1\n'
                'LOCAL_ARR = np.array([1.0, math.sqrt(4.0)], dtype=np.float64)\n'
                'EXT_ARR = np.array([mid_mod.EYE, 1.0], dtype=np.float64)\n'
                'OPAQUE = _build_table()\n'
                'EYE = mid_mod.EYE\n'
                'C = mid_mod.C\n',
                encoding='utf-8',
            )

            parse_cache = {}
            caller_real = os.path.realpath(caller_p)
            mid_real = os.path.realpath(mid_p)
            defs_real = os.path.realpath(defs_p)

            o_lit, u_lit = _trace_constant_origins(caller_real, 'LOCAL_DERIVED', parse_cache=parse_cache)
            self.assertEqual(o_lit, set())
            self.assertEqual(u_lit, [])

            o_arr, u_arr = _trace_constant_origins(caller_real, 'LOCAL_ARR', parse_cache=parse_cache)
            self.assertEqual(o_arr, set())
            self.assertEqual(u_arr, [])

            o_ext_arr, u_ext_arr = _trace_constant_origins(caller_real, 'EXT_ARR', parse_cache=parse_cache)
            self.assertEqual(o_ext_arr, {mid_real, defs_real})
            self.assertEqual(u_ext_arr, [])

            o_op, u_op = _trace_constant_origins(caller_real, 'OPAQUE', parse_cache=parse_cache)
            self.assertEqual(o_op, set())
            self.assertEqual(u_op, ['caller_mod.py:OPAQUE'])

            o_c, u_c = _trace_constant_origins(caller_real, 'C', parse_cache=parse_cache)
            self.assertEqual(o_c, {mid_real})
            self.assertEqual(u_c, [])

            o_eye, u_eye = _trace_constant_origins(caller_real, 'EYE', parse_cache=parse_cache)
            self.assertEqual(o_eye, {mid_real, defs_real})
            self.assertEqual(u_eye, [])

    def test_kernel_frozen_constant_origins_catches_direct_module_attribute_reads(self):
        """AST guard traces direct `othermod.CONST` reads inside kernels (including
        re-exports from a third module and names shadowed by a local literal)."""
        import numba_cache

        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            defs_p = td_p / '_ast_attr_defs.py'
            mid_p = td_p / '_ast_attr_mid.py'
            caller_p = td_p / '_ast_attr_caller.py'

            defs_p.write_text(
                'class _Spec:\n'
                '    eye_height = 46\n'
                'QW = _Spec()\n',
                encoding='utf-8',
            )
            mid_p.write_text(
                'import _ast_attr_defs\n'
                '_GAME = _ast_attr_defs.QW\n'
                'PROBE_ONLY = float(_GAME.eye_height)\n'
                'SHADOWED = float(_GAME.eye_height)\n'
                'LOCAL_C = 16\n',
                encoding='utf-8',
            )
            caller_p.write_text(
                'import _ast_attr_mid as mid\n'
                'SHADOWED = 1.0\n'
                'LOCAL_ONLY = 4.0\n'
                'def k_direct_reexport(x):\n'
                '    return x + mid.PROBE_ONLY\n'
                'def k_shadowed_attr(x):\n'
                '    return x + mid.SHADOWED\n'
                'def k_mid_local_const(x):\n'
                '    return x + mid.LOCAL_C\n'
                'def k_caller_local(x):\n'
                '    return x + LOCAL_ONLY\n'
                'def _make_closure(m):\n'
                '    def _inner(x):\n'
                '        return x + m.PROBE_ONLY\n'
                '    return _inner\n'
                'k_closure_attr = _make_closure(mid)\n',
                encoding='utf-8',
            )

            class _FakeDisp:
                def __init__(self, fn):
                    self.py_func = fn

            defs_real = os.path.realpath(defs_p)
            mid_real = os.path.realpath(mid_p)
            mod_names = ('_ast_attr_defs', '_ast_attr_mid', '_ast_attr_caller')
            sys.path.insert(0, str(td_p))
            importlib.invalidate_caches()
            try:
                caller_mod = importlib.import_module('_ast_attr_caller')
                parse_cache = {}

                o1, u1 = _kernel_frozen_constant_origins(
                    _FakeDisp(caller_mod.k_direct_reexport), numba_cache, parse_cache,
                )
                self.assertEqual(o1, {mid_real, defs_real})
                self.assertEqual(u1, [])

                o2, u2 = _kernel_frozen_constant_origins(
                    _FakeDisp(caller_mod.k_shadowed_attr), numba_cache, parse_cache,
                )
                self.assertEqual(o2, {mid_real, defs_real})
                self.assertEqual(u2, [])

                o3, u3 = _kernel_frozen_constant_origins(
                    _FakeDisp(caller_mod.k_mid_local_const), numba_cache, parse_cache,
                )
                self.assertEqual(o3, {mid_real})
                self.assertEqual(u3, [])

                o4, u4 = _kernel_frozen_constant_origins(
                    _FakeDisp(caller_mod.k_caller_local), numba_cache, parse_cache,
                )
                self.assertEqual(o4, set())
                self.assertEqual(u4, [])

                o5, u5 = _kernel_frozen_constant_origins(
                    _FakeDisp(caller_mod.k_closure_attr), numba_cache, parse_cache,
                )
                self.assertEqual(o5, {mid_real, defs_real})
                self.assertEqual(u5, [])
            finally:
                if str(td_p) in sys.path:
                    sys.path.remove(str(td_p))
                sys.path_importer_cache.pop(str(td_p), None)
                for mn in mod_names:
                    sys.modules.pop(mn, None)
                importlib.invalidate_caches()


if __name__ == '__main__':
    unittest.main()
