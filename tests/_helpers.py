"""Shared lightweight template loader & builder helpers for tests/.

Kept free of texcheck/render/PIL/matplotlib/numba imports so check-only test
workers (e.g. test_sp_verification.py, test_sp_primitives.py, test_episode.py)
stay fast to import.
"""
import contextlib
import io
import json
import pathlib
import re
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
QMAP_DIR = REPO_ROOT / 'qmap'
TEMPLATE_DIR = REPO_ROOT / 'template'
if str(QMAP_DIR) not in sys.path:
    sys.path.insert(0, str(QMAP_DIR))

import collide_cmp  # noqa: E402

_SRC_CACHE = {}
_STATIC_CODE_CACHE = {}
_CORE_CODE_CACHE = {}
_NUM_RE = re.compile(r'(?<![A-Za-z0-9_])-?\d+(?![A-Za-z0-9_])')


def _read_template_src(filename):
    src = _SRC_CACHE.get(filename)
    if src is None:
        src = (TEMPLATE_DIR / filename).read_text(encoding='utf-8')
        _SRC_CACHE[filename] = src
    return src


def _static_code(filename):
    code = _STATIC_CODE_CACHE.get(filename)
    if code is None:
        code = compile(_read_template_src(filename), f'<template/{filename}>', 'exec')
        _STATIC_CODE_CACHE[filename] = code
    return code


def _core_code(sym='none', mode='arena', worldtype=None, bounds=None):
    wt_key = None if worldtype is None else (type(worldtype), worldtype)
    key = (sym, mode, wt_key, bounds)
    code = _CORE_CODE_CACHE.get(key)
    if code is not None:
        return code
    src = _read_template_src('_core.py')
    if sym != 'none':
        src = src.replace("SYM = 'none'", f"SYM = '{sym}'", 1)
    if mode != 'arena':
        src = src.replace("MODE = 'arena'", f"MODE = '{mode}'", 1)
    if worldtype is not None:
        src = src.replace("WORLDTYPE = 2", f"WORLDTYPE = {worldtype!r}", 1)
    if bounds is not None:
        xmin, xmax, ymin, ymax = bounds
        src = src.replace("XMIN, XMAX = -1536, 1536", f"XMIN, XMAX = {int(xmin)}, {int(xmax)}", 1)
        src = src.replace("YMIN, YMAX = -1536, 1536", f"YMIN, YMAX = {int(ymin)}, {int(ymax)}", 1)
    code = compile(src, '<template/_core.py>', 'exec')
    _CORE_CODE_CACHE[key] = code
    return code


def _infer_tight_bounds(layout_src, items_src=''):
    """Pick the smallest symmetric grid bucket with >= 128u margin around literal coords."""
    if layout_src is None:
        return None
    combined = layout_src if not items_src else (layout_src + '\n' + items_src)
    # Only consider coordinates up to default world extent so large non-coord constants
    # (e.g. spawnflags=2048, light=400, strip=10**6) don't unnecessarily bloat the grid.
    nums = [abs(int(m)) for m in _NUM_RE.findall(combined)]
    coord_nums = [n for n in nums if n <= 1536]
    max_abs = max(coord_nums, default=0)
    if max_abs <= 384:
        return (-512, 512, -512, 512)
    if max_abs <= 640:
        return (-768, 768, -768, 768)
    if max_abs <= 896:
        return (-1024, 1024, -1024, 1024)
    return None


def _exec_template(sym, layout_code, items_code, *, mode='arena', worldtype=None, bounds=None,
                   mod_name='template_test_mod'):
    ns = {'__name__': mod_name}
    exec(_core_code(sym=sym, mode=mode, worldtype=worldtype, bounds=bounds), ns)
    exec(layout_code, ns)
    exec(_static_code('_itemh.py'), ns)
    exec(items_code, ns)
    exec(_static_code('_out.py'), ns)
    return ns


def _load_template(sym='none', layout_src=None, items_src=None, *,
                   mode='arena', worldtype=None, bounds=None, mod_name='template_test_mod'):
    """Execute concatenated template (_core + layout + _itemh + items + _out) in an isolated dict.

    Compiled code objects for _core.py, _itemh.py, and _out.py are cached per process.
    Pass bounds=(xmin, xmax, ymin, ymax) or bounds='auto' to use a tighter grid than the
    default 3072x3072 (-1536..1536) extent; bounds='auto' falls back to the full grid on
    AssertionError (covering cells()/carve() outside the inferred bucket), but does not
    catch entities placed at computed coordinates outside the bucket while carves stay
    inside — pass explicit bounds or bounds=None for such layouts.
    """
    layout_code = (
        _static_code('_layout.py') if layout_src is None
        else compile(layout_src, '<template/_layout.py>', 'exec')
    )
    items_code = (
        _static_code('_items.py') if items_src is None
        else compile(items_src, '<template/_items.py>', 'exec')
    )
    if bounds == 'auto':
        eff_items_src = _read_template_src('_items.py') if items_src is None else items_src
        inferred = _infer_tight_bounds(layout_src, eff_items_src)
        if inferred is not None:
            try:
                return _exec_template(
                    sym, layout_code, items_code,
                    mode=mode, worldtype=worldtype, bounds=inferred, mod_name=mod_name,
                )
            except AssertionError:
                pass
        bounds = None
    return _exec_template(
        sym, layout_code, items_code,
        mode=mode, worldtype=worldtype, bounds=bounds, mod_name=mod_name,
    )


def _load_sp_template(*, sym='none', worldtype=None, mode='sp', layout_src='', items_src='',
                      bounds=None):
    """Execute concatenated template with optional WORLDTYPE/MODE/SYM/bounds overrides."""
    return _load_template(
        sym=sym, layout_src=layout_src, items_src=items_src,
        mode=mode, worldtype=worldtype, bounds=bounds, mod_name='template_sp_test_mod',
    )


def _tuples_to_lists(obj):
    if isinstance(obj, tuple):
        return [_tuples_to_lists(x) for x in obj]
    if isinstance(obj, list):
        return [_tuples_to_lists(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _tuples_to_lists(v) for k, v in obj.items()}
    return obj


def _dump_template_data(ns):
    """Build the check.py-compatible template dict directly in memory (no .map / temp JSON I/O)."""
    raw = ns['dump_data']()
    # 'cols' and 'theme' are already plain nested lists; normalize only the small metadata fields
    # so callers that mutate e.g. data['movers'][0]['rect'][0] see JSON-identical list types.
    return {
        k: (v if k in ('cols', 'theme') else _tuples_to_lists(v))
        for k, v in raw.items()
    }


def _build_and_dump(ns, td, name='testmap'):
    map_path = pathlib.Path(td) / f'{name}.map'
    json_path = pathlib.Path(td) / f'{name}.json'
    ns['write_map'](str(map_path))
    ns['dump'](str(json_path))
    return map_path, json_path, json.loads(json_path.read_text(encoding='utf-8'))


def _parse_map_clean(map_path):
    """Run collide_cmp.brushes() and assert zero degenerate/no-normal/mixed-contents warnings."""
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        res = collide_cmp.brushes(str(map_path))
    stderr = err.getvalue()
    warnings = [ln for ln in stderr.splitlines() if ln.startswith('WARNING:')]
    return res, warnings, stderr


def _entities_by_class(map_path):
    """Return dict classname -> list of (brushes, keys) parsed from a .map file."""
    out = {}
    for brushes, cls, keys in collide_cmp.entities(pathlib.Path(map_path).read_text(encoding='utf-8'), with_keys=True):
        out.setdefault(cls, []).append((brushes, keys))
    return out
