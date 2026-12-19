"""Dependency-aware Numba `@njit(cache=True)` cache stamping for cross-module kernels.

Numba's on-disk cache (`__pycache__/*.nbi` / `*.nbc`, or `NUMBA_CACHE_DIR`) only
stamps each cached function with the source of the module that defines it. When a
cached `@njit` kernel calls an imported `@njit` helper in another module (such as
`vprofile.py -> trace.py`, or `ctfprofile.py` / `combatprofile.py` /
`duelprofile.py -> vprofile.py`), editing the helper module leaves the caller's
`.nbi`/`.nbc` cache serving stale compiled code until `__pycache__` is manually
cleared.

Call `bind_module_caches(globals())` once at module import time (after all `@njit`
kernels are defined and before any kernel is invoked). For every `@njit(cache=True)`
dispatcher defined in that module, this helper:

1. Transitively discovers external dependency source files referenced by the
   dispatcher's bytecode globals, module attributes, and closures (including
   intra-module `@njit` helper chains and multi-hop cross-module calls).
2. Hashes each discovered dependency file's raw bytes with SHA-256.
3. Folds those content hashes into Numba's per-function cache index stamp
   (`dispatcher._cache._cache_file._source_stamp`).

Because invalidation is content-addressed inside Numba's own atomic `.nbi` index
stamp, it is immune to same-second mtime edits and `git checkout` timestamp
reverts, works identically with both in-tree `__pycache__` and `NUMBA_CACHE_DIR`,
reuses Numba's own index updates without a separate file-deletion pass, and adds
zero recompilation cost on warm runs. Unrelated kernels in the same module (for
example Q1 kernels in `vprofile.py` that do not call `trace.py`) keep their
native stamp and are not invalidated when `trace.py` is edited.
"""

import hashlib
import os
import sys
import sysconfig
import types
import warnings

STAMP_TAG = 'qmap_numba_dep_stamp_v1'


def _load_dispatcher_types():
    found = []
    for mod_name in ('numba.core.dispatcher', 'numba.dispatcher'):
        try:
            mod = __import__(mod_name, fromlist=['Dispatcher'])
            cls = getattr(mod, 'Dispatcher', None)
            if cls is not None and cls not in found:
                found.append(cls)
        except ImportError:
            pass
    return tuple(found)


_DISPATCHER_TYPES = _load_dispatcher_types()


def _is_dispatcher(obj):
    return bool(_DISPATCHER_TYPES) and isinstance(obj, _DISPATCHER_TYPES) and hasattr(obj, 'py_func')


def _library_roots():
    roots = []
    for key in ('stdlib', 'platstdlib'):
        p = sysconfig.get_paths().get(key)
        if p:
            rp = os.path.realpath(p)
            if rp not in roots:
                roots.append(rp)
    stdlib_dir = os.path.realpath(os.path.dirname(os.__file__))
    if stdlib_dir not in roots:
        roots.append(stdlib_dir)
    for mod_name in ('numba', 'numpy', 'scipy'):
        mod = sys.modules.get(mod_name)
        mfile = getattr(mod, '__file__', None) if mod is not None else None
        if mfile:
            root = os.path.realpath(os.path.dirname(mfile))
            if root not in roots:
                roots.append(root)
    return tuple(roots)


def _is_under_dir(path, directory):
    try:
        return os.path.commonpath([path, directory]) == directory
    except ValueError:
        return False


def _is_external_library_file(path, lib_roots):
    # Check filesystem path (never module name): local modules such as
    # `qmap/trace.py` intentionally share a name with Python stdlib modules
    # while living outside the stdlib/site-packages roots.
    for root in lib_roots:
        if _is_under_dir(path, root):
            return True
    return False


def _collect_code_names(code):
    names = set(code.co_names)
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            names.update(_collect_code_names(const))
    return names


def _resolve_extra_dep_path(dep):
    if isinstance(dep, types.ModuleType):
        mfile = getattr(dep, '__file__', None)
        return os.path.realpath(mfile) if mfile and os.path.isfile(mfile) else None
    if isinstance(dep, (str, os.PathLike)):
        path = os.path.realpath(os.fspath(dep))
        return path if os.path.isfile(path) else None
    if _is_dispatcher(dep):
        cfile = os.path.realpath(dep.py_func.__code__.co_filename)
        return cfile if os.path.isfile(cfile) else None
    raise TypeError(f'Unsupported Numba cache dependency descriptor: {dep!r}')


def discover_dependency_files(dispatcher, extra_deps=()):
    """Return sorted real paths of external Python files that `dispatcher` depends on.

    Walks `dispatcher.py_func` transitively through referenced Numba dispatchers
    (local or imported) and referenced non-library modules. The dispatcher's own
    defining file is excluded because Numba already stamps it natively.
    """
    if not hasattr(dispatcher, 'py_func'):
        return ()

    own_file = os.path.realpath(dispatcher.py_func.__code__.co_filename)
    own_dir = os.path.dirname(own_file)
    lib_roots = _library_roots()

    dep_files = set()
    visited_funcs = set()

    for extra in extra_deps:
        epath = _resolve_extra_dep_path(extra)
        if epath and epath != own_file:
            dep_files.add(epath)

    def inspect_module(mod, names, caller_dir, seen_mod_ids):
        mid = id(mod)
        if mid in seen_mod_ids:
            return False
        seen_mod_ids.add(mid)

        mfile = getattr(mod, '__file__', None)
        if not mfile:
            return False
        mpath = os.path.realpath(mfile)
        if not os.path.isfile(mpath) or _is_external_library_file(mpath, lib_roots):
            return False

        matched = False
        mod_dir = os.path.dirname(mpath)
        if mod_dir in (own_dir, caller_dir):
            matched = True

        for attr_name in names:
            try:
                attr = getattr(mod, attr_name)
            except AttributeError:
                continue
            if _is_dispatcher(attr):
                matched = True
                walk_func(attr.py_func)
            elif isinstance(attr, types.ModuleType):
                if inspect_module(attr, names, caller_dir, seen_mod_ids):
                    matched = True

        if matched and mpath != own_file:
            dep_files.add(mpath)
        return matched

    def walk_func(py_func):
        fid = id(py_func)
        if fid in visited_funcs:
            return
        visited_funcs.add(fid)

        code = py_func.__code__
        fpath = os.path.realpath(code.co_filename)
        if fpath != own_file and os.path.isfile(fpath) and not _is_external_library_file(fpath, lib_roots):
            dep_files.add(fpath)
        caller_dir = os.path.dirname(fpath)

        globs = py_func.__globals__
        names = _collect_code_names(code)
        referenced = []
        for nm in names:
            if nm in globs:
                referenced.append(globs[nm])
        if py_func.__closure__:
            for cell in py_func.__closure__:
                try:
                    referenced.append(cell.cell_contents)
                except ValueError:
                    pass

        seen_mod_ids = set()
        for obj in referenced:
            if _is_dispatcher(obj):
                walk_func(obj.py_func)
            elif isinstance(obj, types.ModuleType):
                inspect_module(obj, names, caller_dir, seen_mod_ids)

    walk_func(dispatcher.py_func)
    return tuple(sorted(dep_files))


def _sha256_file(path, digest_cache=None):
    if digest_cache is not None and path in digest_cache:
        return digest_cache[path]
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    digest = h.digest()
    if digest_cache is not None:
        digest_cache[path] = digest
    return digest


def _dep_stamp_entries(own_file, dep_files, digest_cache=None):
    base_dir = os.path.dirname(os.path.realpath(own_file))
    entries = []
    for path in sorted({os.path.realpath(p) for p in dep_files}):
        try:
            rel_key = os.path.relpath(path, base_dir).replace('\\', '/')
        except ValueError:
            rel_key = os.path.basename(path)
        entries.append((rel_key, _sha256_file(path, digest_cache=digest_cache)))
    entries.sort()
    return tuple(entries)


def bind_dispatcher_cache(dispatcher, dep_files=None, *, extra_deps=(), digest_cache=None):
    """Augment `dispatcher`'s Numba cache stamp with SHA-256 digests of its dependencies.

    Returns the tuple of dependency file paths stamped onto `dispatcher`, or `()`
    if caching is disabled or the dispatcher has no cross-module dependencies.
    """
    cache = getattr(dispatcher, '_cache', None)
    if cache is None or getattr(cache, 'cache_path', None) is None:
        return ()

    if dep_files is None:
        dep_files = discover_dependency_files(dispatcher, extra_deps=extra_deps)
    else:
        own_file = os.path.realpath(dispatcher.py_func.__code__.co_filename)
        resolved = {os.path.realpath(os.fspath(p)) for p in dep_files}
        resolved.discard(own_file)
        dep_files = tuple(sorted(resolved))
    if not dep_files:
        return ()

    cache_file = getattr(cache, '_cache_file', None)
    if cache_file is None or not hasattr(cache_file, '_source_stamp'):
        # Defensive fallback if a future Numba version changes IndexDataCacheFile
        # internals: never serve potentially stale cross-module cached code.
        warnings.warn(
            f'numba_cache: unable to stamp {getattr(dispatcher, "__name__", dispatcher)!r}; '
            'disabling on-disk cache for this cross-module kernel to prevent stale reads',
            RuntimeWarning,
            stacklevel=2,
        )
        if hasattr(dispatcher, 'disable_caching'):
            dispatcher.disable_caching()
        elif hasattr(cache, 'disable'):
            cache.disable()
        return dep_files

    own_file = dispatcher.py_func.__code__.co_filename
    dep_entries = _dep_stamp_entries(own_file, dep_files, digest_cache=digest_cache)
    cur_stamp = cache_file._source_stamp
    if isinstance(cur_stamp, tuple) and len(cur_stamp) == 3 and cur_stamp[0] == STAMP_TAG:
        base_stamp = cur_stamp[1]
    else:
        base_stamp = cur_stamp
    cache_file._source_stamp = (STAMP_TAG, base_stamp, dep_entries)
    return dep_files


def bind_module_caches(module_globals, *, extra_deps=()):
    """Bind cross-module dependency stamps for all `@njit(cache=True)` kernels in a module.

    Only dispatchers defined in `module_globals['__file__']` are updated; imported
    dispatcher aliases (e.g. `_los_multi_exact = vprofile._los_multi_exact`) keep
    their defining module's own stamp untouched.

    Returns `{kernel_name: dep_files_tuple}` for all kernels stamped.
    """
    module_file = module_globals.get('__file__')
    if not module_file:
        return {}
    own_file = os.path.realpath(module_file)
    digest_cache = {}
    bound = {}
    for name, obj in list(module_globals.items()):
        if not _is_dispatcher(obj):
            continue
        if os.path.realpath(obj.py_func.__code__.co_filename) != own_file:
            continue
        deps = bind_dispatcher_cache(obj, extra_deps=extra_deps, digest_cache=digest_cache)
        if deps:
            bound[name] = deps
    return bound
