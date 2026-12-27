"""Quake 2 texture pipeline: 24-bit RGB PNGs + `.wal_json` sidecars (no `.wal`, no palette).

Primary-source constraints (local `ericw-tools` 2.0 / 1.14.0):
  - `common/imglib.cc:330-362` (`load_texture`): loads `textures/<name>.{png,tga,jpg,...}`
    as 32-bit RGBA via `load_stb()` (`common/imglib.cc:259-292`). No palette or `.wal` needed.
  - `common/imglib.cc:374-461` (`load_wal_json_meta`), `docs/qbsp.rst:936-991`: reads
    `textures/<name>.wal_json` for `contents`, `flags`, `value`, `animation`, `width`,
    `height`, and `color` and bakes them into the BSP38 `texinfo` / brush contents.
  - `common/bspfile.cc:609-622` (`surf_bitflag_names` / `surfflags_from_string`) and
    `common/bspfile.cc:790-804` (`bitflag_names` / `contents_from_string`): accepted flag and
    content names (case-insensitive).
  - `qbsp/map.cc:435-492` (`FindMiptex`) and `:854-930`: loads `.wal_json` animation chains
    via `"animation": "<set>/<next_frame>"`, rejects mixed visible contents, and strips
    `NODRAW` when combined with `SKY`.
  - `include/common/bspfile_q2.hh:209`: `q2_texinfo_t::texture` is `char[32]` (max 31 chars).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
import pathlib
import re
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union
import warnings

# `q2_texinfo_t::texture` is `std::array<char, 32>` (31 chars + NUL)
# (`ericw-tools` `include/common/bspfile_q2.hh:209`).
Q2_MAX_TEXNAME_LEN = 31

# Mutually exclusive visible content flags (`ericw-tools` `common/bspfile.cc:790`,
# `qbsp/map.cc:893-906`: mixing two visible contents on one face is a hard qbsp error).
VISIBLE_CONTENTS = frozenset({
    'SOLID',
    'WINDOW',
    'AUX',
    'LAVA',
    'SLIME',
    'WATER',
    'MIST',
})

# Non-visible / auxiliary content flags accepted by `contents_from_string()`
# (`ericw-tools` `common/bspfile.cc:790-793`). `MONSTER`/`DEADMONSTER` (illegal in map
# input, `qbsp/map.cc:909`) and `TRANSLUCENT` (compiler-managed, `qbsp/map.cc:865`) are
# intentionally excluded.
INVISIBLE_CONTENTS = frozenset({
    'AREAPORTAL',
    'PLAYERCLIP',
    'MONSTERCLIP',
    'CURRENT_0',
    'CURRENT_90',
    'CURRENT_180',
    'CURRENT_270',
    'CURRENT_UP',
    'CURRENT_DOWN',
    'ORIGIN',
    'DETAIL',
    'LADDER',
})

VALID_CONTENTS = VISIBLE_CONTENTS | INVISIBLE_CONTENTS

# Surface flag names accepted by `surfflags_from_string()` (`ericw-tools`
# `common/bspfile.cc:609-622`). Note `SKIP` is not a named string in `surf_bitflag_names`
# (bit 9 is `"512"`, and `qbsp/map.cc:504` matches `"skip"` by texture name).
VALID_FLAGS = frozenset({
    'LIGHT',
    'SLICK',
    'SKY',
    'WARP',
    'TRANS33',
    'TRANS66',
    'FLOWING',
    'NODRAW',
    'HINT',
    'ALPHATEST',
})

# Native Q2 bit values (`ericw-tools` `include/common/bspfile_q2.hh:103-198`).
CONTENTS_BITS: Dict[str, int] = {
    'SOLID': 1 << 0,
    'WINDOW': 1 << 1,
    'AUX': 1 << 2,
    'LAVA': 1 << 3,
    'SLIME': 1 << 4,
    'WATER': 1 << 5,
    'MIST': 1 << 6,
    'AREAPORTAL': 1 << 15,
    'PLAYERCLIP': 1 << 16,
    'MONSTERCLIP': 1 << 17,
    'CURRENT_0': 1 << 18,
    'CURRENT_90': 1 << 19,
    'CURRENT_180': 1 << 20,
    'CURRENT_270': 1 << 21,
    'CURRENT_UP': 1 << 22,
    'CURRENT_DOWN': 1 << 23,
    'ORIGIN': 1 << 24,
    'DETAIL': 1 << 27,
    'LADDER': 1 << 29,
}

SURF_BITS: Dict[str, int] = {
    'LIGHT': 1 << 0,
    'SLICK': 1 << 1,
    'SKY': 1 << 2,
    'WARP': 1 << 3,
    'TRANS33': 1 << 4,
    'TRANS66': 1 << 5,
    'FLOWING': 1 << 6,
    'NODRAW': 1 << 7,
    'HINT': 1 << 8,
    'SKIP': 1 << 9,
    'ALPHATEST': 1 << 25,
}

# Standard non-solid decorative brush override (`CONTENTS_MIST | CONTENTS_DETAIL` = 0x8000040).
CONTENTS_MIST_DETAIL = CONTENTS_BITS['MIST'] | CONTENTS_BITS['DETAIL']

# Built-in fallback sidecar properties for `texgen_blockout.py --game q2` textures when a
# `.map` is generated without `textures/<set>/*.wal_json` on disk yet. When a `.wal_json`
# exists on disk, the on-disk sidecar always takes precedence.
BLOCKOUT_DEFAULT_META: Dict[str, Tuple[str, Tuple[str, ...], int]] = {
    'bk_light': ('SOLID', ('LIGHT',), 300),
    'bk_wlamp': ('SOLID', ('LIGHT',), 200),
    'bk_mist': ('MIST', (), 0),
    'bk_tele': ('MIST', ('WARP',), 0),
    'bk_clip': ('PLAYERCLIP', ('NODRAW',), 0),
    'sky_bk': ('SOLID', ('SKY',), 0),
    'water_bk': ('WATER', ('WARP',), 0),
    'lava_bk': ('LAVA', ('WARP', 'LIGHT'), 150),
    'slime_bk': ('SLIME', ('WARP', 'LIGHT'), 80),
}
for _z in ('z0', 'z1', 'z2', 'z3', 'z4', 'z5', 'z6', 'z7'):
    BLOCKOUT_DEFAULT_META[f'bk_{_z}_strp'] = ('SOLID', ('LIGHT',), 100)
for _i in (0, 1):
    BLOCKOUT_DEFAULT_META[f'bk_pulse_{_i}'] = ('SOLID', ('LIGHT',), 150)

# Quake 1 animated texture prefixes (`+0`..`+9`, `+a`..`+j`); forbidden in Q2 because Q2
# animates via the `.wal_json` `"animation"` key (`qbsp/map.cc:430` vs `:459`).
_Q1_ANIM_PREFIX_RE = re.compile(r'^\+[0-9a-jA-J]')
_FORBIDDEN_EXTS = ('.png', '.wal', '.wal_json', '.tga', '.jpg', '.jpeg', '.pcx', '.mip')

# Quake 2 skybox face suffixes (`gl1_warp.c` / `gl3_warp.c` `suf[6]`), supported image
# extensions (in Q2PRO / Yamagi lookup priority order), and all 12 cube edges under Quake 2's
# `st_to_vec` + `skytexorder` + `t = 1 - t` convention:
#   rt = (+1, -u, -v), lf = (-1, +u, -v), bk = (+u, +1, -v),
#   ft = (-u, -1, -v), up = (+v, -u, +1), dn = (-v, -u, -1),
# where `u` runs left-to-right `[-1, +1]` (columns) and `v` runs top-to-bottom `[-1, +1]` (rows).
# Each edge tuple is `(edge_name, face_a, border_a, face_b, border_b, flip_b)`, where `border`
# is one of `'top'`, `'bottom'`, `'left'`, `'right'` traversed in increasing col/row index order
# and `flip_b=True` reverses `border_b` so paired samples share identical 3D world directions.
Q2_SKY_FACES: Tuple[str, ...] = ('rt', 'bk', 'lf', 'ft', 'up', 'dn')
Q2_SKY_EXTS: Tuple[str, ...] = ('.tga', '.png', '.pcx', '.jpg', '.jpeg')
Q2_SKY_EDGES: Tuple[Tuple[str, str, str, str, str, bool], ...] = (
    ('rt-bk', 'rt', 'left', 'bk', 'right', False),
    ('rt-ft', 'rt', 'right', 'ft', 'left', False),
    ('lf-bk', 'lf', 'right', 'bk', 'left', False),
    ('lf-ft', 'lf', 'left', 'ft', 'right', False),
    ('rt-up', 'rt', 'top', 'up', 'bottom', False),
    ('lf-up', 'lf', 'top', 'up', 'top', True),
    ('bk-up', 'bk', 'top', 'up', 'left', False),
    ('ft-up', 'ft', 'top', 'up', 'right', True),
    ('rt-dn', 'rt', 'bottom', 'dn', 'top', False),
    ('lf-dn', 'lf', 'bottom', 'dn', 'bottom', True),
    ('bk-dn', 'bk', 'bottom', 'dn', 'left', True),
    ('ft-dn', 'ft', 'bottom', 'dn', 'right', False),
)
_Q2_PAK_NAME_MAX = 55


@dataclass(frozen=True)
class Q2TexPreset:
    """Named `.wal_json` metadata preset for a Quake 2 surface role."""

    name: str
    contents: Union[str, Tuple[str, ...]]
    flags: Tuple[str, ...] = ()
    value: int = 0
    description: str = ''


# Presets for every surface role the template needs: solid wall, floor, sky,
# light-emitting face, decorative non-solid (MIST), liquid (water/lava/slime),
# and player clip (`ericw-tools` `common/bspfile.cc:827-875`, `docs/qbsp.rst:936-991`).
PRESETS: Dict[str, Q2TexPreset] = {
    'solid_wall': Q2TexPreset(
        name='solid_wall',
        contents='SOLID',
        flags=(),
        value=0,
        description='Standard opaque solid wall brush.',
    ),
    'floor': Q2TexPreset(
        name='floor',
        contents='SOLID',
        flags=(),
        value=0,
        description='Standard solid walkable floor or ceiling brush.',
    ),
    'sky': Q2TexPreset(
        name='sky',
        contents='SOLID',
        flags=('SKY',),
        value=0,
        description='Skybox portal surface (SURF_SKY; never paired with NODRAW).',
    ),
    'light': Q2TexPreset(
        name='light',
        contents='SOLID',
        flags=('LIGHT',),
        value=300,
        description='Emissive light-casting face (SURF_LIGHT with positive value).',
    ),
    'mist': Q2TexPreset(
        name='mist',
        contents='MIST',
        flags=(),
        value=0,
        description='Visible decorative non-solid brush (CONTENTS_MIST; qbsp forces DETAIL).',
    ),
    'liquid': Q2TexPreset(
        name='liquid',
        contents='WATER',
        flags=('WARP',),
        value=0,
        description=(
            'Default swimmable warping liquid (CONTENTS_WATER + opaque SURF_WARP, matching Q1; '
            "pass flags=('WARP', 'TRANS33') or ('WARP', 'TRANS66') for translucent Q2 water)."
        ),
    ),
    'water': Q2TexPreset(
        name='water',
        contents='WATER',
        flags=('WARP',),
        value=0,
        description=(
            'Swimmable warping water volume (CONTENTS_WATER + opaque SURF_WARP, matching Q1; '
            "use flags=('WARP', 'TRANS33') or ('WARP', 'TRANS66') for translucent Q2 water)."
        ),
    ),
    'lava': Q2TexPreset(
        name='lava',
        contents='LAVA',
        flags=('WARP', 'LIGHT'),
        value=150,
        description='Glowing warping lava hazard (CONTENTS_LAVA + SURF_WARP | SURF_LIGHT).',
    ),
    'slime': Q2TexPreset(
        name='slime',
        contents='SLIME',
        flags=('WARP', 'LIGHT'),
        value=80,
        description='Glowing warping slime hazard (CONTENTS_SLIME + SURF_WARP | SURF_LIGHT).',
    ),
    'player_clip': Q2TexPreset(
        name='player_clip',
        contents='PLAYERCLIP',
        flags=('NODRAW',),
        value=0,
        description='Invisible player-blocking clip brush (CONTENTS_PLAYERCLIP + SURF_NODRAW; qbsp forces DETAIL).',
    ),
}


def get_preset(name: str) -> Q2TexPreset:
    """Return the Q2TexPreset for `name` (case-insensitive)."""
    key = name.strip().lower()
    if key not in PRESETS:
        valid = ', '.join(sorted(PRESETS))
        raise ValueError(f'Unknown Q2 texture preset {name!r} (expected one of: {valid})')
    return PRESETS[key]


def resolve_game_mode(game: Optional[str] = None) -> str:
    """Normalize `--game` / `GAME` env var to `'q1'` or `'q2'`."""
    raw = game if game is not None else os.environ.get('GAME', 'q1')
    mode = (raw or 'q1').strip().lower()
    if mode in ('q1', 'qw'):
        return 'q1'
    if mode == 'q2':
        return 'q2'
    raise ValueError(f'Unsupported game mode {raw!r} (expected q1 or q2)')


def _validate_path_segment(seg: str, label: str) -> str:
    if not seg or seg in ('.', '..'):
        raise ValueError(f'Invalid {label} segment {seg!r}')
    if any(ch.isspace() for ch in seg):
        raise ValueError(f'{label} must not contain whitespace: {seg!r}')
    if '*' in seg:
        raise ValueError(f'Q2 {label} must not contain "*": {seg!r} (use .wal_json contents/flags instead)')
    if ':' in seg:
        raise ValueError(f'Invalid character ":" in {label}: {seg!r}')
    return seg


def validate_texset(texset: str) -> str:
    """Validate and normalize a Q2 texture-set path relative to `textures/` (e.g. `'bktex'`)."""
    if not isinstance(texset, str) or not texset.strip():
        raise ValueError(f'Q2 texture set must be a non-empty string, got {texset!r}')
    norm = texset.replace('\\', '/')
    if norm.startswith('/') or norm.endswith('/'):
        raise ValueError(f'Q2 texture set must not have leading/trailing "/": {texset!r}')
    parts = norm.split('/')
    if parts[0].lower() == 'textures':
        raise ValueError(f'Q2 texture set must be relative to textures/, not start with "textures/": {texset!r}')
    for seg in parts:
        _validate_path_segment(seg, 'texture set')
    return '/'.join(parts)


def validate_leaf_name(name: str) -> str:
    """Validate a single Q2 texture basename (no directory, no extension, no `*`, no `+0..+9`)."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f'Q2 texture name must be a non-empty string, got {name!r}')
    if '/' in name or '\\' in name:
        raise ValueError(f'Texture leaf name must not contain path separators: {name!r}')
    _validate_path_segment(name, 'texture name')
    lower = name.lower()
    for ext in _FORBIDDEN_EXTS:
        if lower.endswith(ext):
            raise ValueError(f'Texture name must omit file extension {ext!r}: {name!r}')
    if _Q1_ANIM_PREFIX_RE.match(name):
        raise ValueError(
            f'Q2 texture name {name!r} uses a Q1 "+0..+9" animation prefix; '
            'animate via the .wal_json "animation" key instead'
        )
    return name


def validate_map_tex_name(map_name: str) -> str:
    """Validate a `.map` Q2 texture name relative to `textures/` (e.g. `'bktex/wall_a'`)."""
    if not isinstance(map_name, str) or not map_name.strip():
        raise ValueError(f'Q2 .map texture name must be a non-empty string, got {map_name!r}')
    norm = map_name.replace('\\', '/')
    if '/' not in norm:
        raise ValueError(f'Q2 .map texture name must be "<set>/<name>" relative to textures/: {map_name!r}')
    if norm.startswith('/') or norm.endswith('/'):
        raise ValueError(f'Q2 .map texture name must not have leading/trailing "/": {map_name!r}')
    texset_part, leaf = norm.rsplit('/', 1)
    clean_set = validate_texset(texset_part)
    clean_leaf = validate_leaf_name(leaf)
    full = f'{clean_set}/{clean_leaf}'
    if len(full) > Q2_MAX_TEXNAME_LEN:
        raise ValueError(
            f'Q2 .map texture name {full!r} is {len(full)} chars '
            f'(exceeds q2_texinfo_t::texture[32] limit of {Q2_MAX_TEXNAME_LEN})'
        )
    return full


def tex_name(texset: str, name: str) -> str:
    """Build and validate a `textures/`-relative Q2 `.map` texture name (`<texset>/<name>`)."""
    return validate_map_tex_name(f'{validate_texset(texset)}/{validate_leaf_name(name)}')


def resolve_q2_texset(outdir: Union[str, os.PathLike], texset: Optional[str] = None) -> str:
    """Infer the `textures/`-relative set path from `outdir`, or validate an explicit `texset`.

    Resolves `outdir` with `os.path.abspath()` so relative paths run from inside
    `textures/` or `textures/<set>/` (such as `bktex`, `sub/bktex`, or `.`) are checked
    against the enclosing `textures/` tree. Raises `ValueError` if the resolved path lies
    under `textures/<set>` and an explicit `texset` names a different set, or if it points
    directly at `textures/` itself.

    Examples:
      - `textures/bktex` -> `'bktex'`
      - `/tmp/map/textures/sub/bktex` -> `'sub/bktex'`
      - `.` inside `/tmp/map/textures/bktex` -> `'bktex'`
      - `bktex` (outside `textures/`) -> `'bktex'`
      - `/tmp/out` with `texset='bktex'` -> `'bktex'`
      - `textures/bktex` with `texset='other'` -> raises ValueError
      - `textures` -> raises ValueError
    """
    raw = os.fspath(outdir)
    if not raw:
        raise ValueError('Output directory must not be empty')
    explicit = validate_texset(texset) if texset is not None else None
    path = pathlib.Path(os.path.abspath(raw))
    parts = [p for p in path.parts if p not in ('', path.anchor, os.sep, os.altsep)]
    tex_idx = None
    for idx, part in enumerate(parts):
        if part.lower() == 'textures':
            tex_idx = idx
    if tex_idx is not None:
        rel = parts[tex_idx + 1:]
        if not rel:
            raise ValueError(
                f'Output directory {str(outdir)!r} points at textures/ itself; '
                'pass a set subdirectory (e.g. textures/bktex)'
            )
        inferred = validate_texset('/'.join(rel))
        if explicit is not None and explicit != inferred:
            raise ValueError(
                f'Explicit texset {explicit!r} contradicts output directory {str(outdir)!r} '
                f'(under textures/{inferred})'
            )
        return inferred
    if explicit is not None:
        return explicit
    if not parts:
        raise ValueError(f'Cannot infer Q2 texture set name from {str(outdir)!r}; pass --texset')
    return validate_texset(parts[-1])


def _normalize_contents(contents: Union[str, Iterable[str]]) -> Union[str, List[str]]:
    raw_list = [contents] if isinstance(contents, str) else list(contents)
    if not raw_list:
        raise ValueError('Q2 .wal_json "contents" must not be empty')
    out: List[str] = []
    seen = set()
    for item in raw_list:
        if not isinstance(item, str):
            raise ValueError(f'Q2 .wal_json content entry must be a string name, got {item!r}')
        name = item.strip().upper()
        if name not in VALID_CONTENTS:
            raise ValueError(f'Unknown Q2 content flag {item!r} (valid: {sorted(VALID_CONTENTS)})')
        if name not in seen:
            seen.add(name)
            out.append(name)
    visible = [c for c in out if c in VISIBLE_CONTENTS]
    if len(visible) > 1:
        raise ValueError(f'Cannot mix visible Q2 contents on one surface: {visible} (qbsp hard error)')
    return out[0] if len(out) == 1 else out


def _normalize_flags(flags: Union[str, Iterable[str]]) -> List[str]:
    raw_list = [flags] if isinstance(flags, str) else list(flags)
    out: List[str] = []
    seen = set()
    for item in raw_list:
        if not isinstance(item, str):
            raise ValueError(f'Q2 .wal_json surface flag must be a string name, got {item!r}')
        name = item.strip().upper()
        if name not in VALID_FLAGS:
            raise ValueError(f'Unknown Q2 surface flag {item!r} (valid: {sorted(VALID_FLAGS)})')
        if name not in seen:
            seen.add(name)
            out.append(name)
    if 'SKY' in seen and 'NODRAW' in seen:
        raise ValueError('Q2 surface flags cannot combine SKY and NODRAW (qbsp strips NODRAW with warning)')
    return out


def wal_json_meta(
    *,
    preset: str = 'solid_wall',
    contents: Optional[Union[str, Iterable[str]]] = None,
    flags: Optional[Union[str, Iterable[str]]] = None,
    value: Optional[int] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    animation: Optional[str] = None,
    color: Optional[Sequence[int]] = None,
) -> Dict[str, object]:
    """Build a validated `.wal_json` metadata dict compatible with `ericw-tools qbsp`."""
    spec = get_preset(preset)
    norm_contents = _normalize_contents(spec.contents if contents is None else contents)
    norm_flags = _normalize_flags(spec.flags if flags is None else flags)
    norm_value = spec.value if value is None else value
    if isinstance(norm_value, bool) or not isinstance(norm_value, int) or norm_value < 0:
        raise ValueError(f'Q2 .wal_json "value" must be a non-negative int, got {norm_value!r}')

    meta: Dict[str, object] = {
        'contents': norm_contents,
        'flags': norm_flags,
        'value': norm_value,
    }
    if width is not None:
        if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
            raise ValueError(f'Q2 .wal_json "width" must be a positive int, got {width!r}')
        meta['width'] = width
    if height is not None:
        if isinstance(height, bool) or not isinstance(height, int) or height <= 0:
            raise ValueError(f'Q2 .wal_json "height" must be a positive int, got {height!r}')
        meta['height'] = height
    if animation is not None:
        meta['animation'] = validate_map_tex_name(animation)
    if color is not None:
        rgb = list(color)
        if len(rgb) != 3 or any(isinstance(c, bool) or not isinstance(c, int) or not (0 <= c <= 255) for c in rgb):
            raise ValueError(f'Q2 .wal_json "color" must be three ints in 0..255, got {color!r}')
        meta['color'] = rgb
    return meta


def save_q2(
    outdir: Union[str, os.PathLike],
    name: str,
    rgb,
    *,
    texset: Optional[str] = None,
    preset: str = 'solid_wall',
    contents: Optional[Union[str, Iterable[str]]] = None,
    flags: Optional[Union[str, Iterable[str]]] = None,
    value: Optional[int] = None,
    animation: Optional[str] = None,
    color: Optional[Sequence[int]] = None,
) -> str:
    """Write a 24-bit RGB PNG (no quantization, no palette) and `<name>.wal_json` sidecar.

    Returns the `.map` texture name relative to `textures/` (e.g. `'bktex/wall_a'`).
    """
    import numpy as np
    from PIL import Image

    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(
            f'Q2 texture {name!r} must be an (H, W, 3) RGB array (got shape {arr.shape}); '
            'do not pass palette-indexed 2D arrays in Q2 mode'
        )
    if arr.dtype != np.uint8:
        arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)

    resolved_set = resolve_q2_texset(outdir, texset)
    map_name = tex_name(resolved_set, name)
    h, w = int(arr.shape[0]), int(arr.shape[1])

    out_path = pathlib.Path(outdir)
    out_path.mkdir(parents=True, exist_ok=True)

    im = Image.fromarray(arr, 'RGB')
    im.save(out_path / f'{name}.png')

    meta = wal_json_meta(
        preset=preset,
        contents=contents,
        flags=flags,
        value=value,
        width=w,
        height=h,
        animation=animation,
        color=color,
    )
    (out_path / f'{name}.wal_json').write_text(json.dumps(meta) + '\n', encoding='utf-8')
    return map_name


def save_q2_anim(
    outdir: Union[str, os.PathLike],
    frames: Sequence[Tuple[str, object]],
    *,
    texset: Optional[str] = None,
    preset: str = 'solid_wall',
    contents: Optional[Union[str, Iterable[str]]] = None,
    flags: Optional[Union[str, Iterable[str]]] = None,
    value: Optional[int] = None,
    color: Optional[Sequence[int]] = None,
) -> List[str]:
    """Write a looping animated Q2 texture sequence linked by `.wal_json` `"animation"` keys.

    `frames` is a sequence of `(frame_name, rgb_array)` pairs (`len >= 2`). Each frame
    receives a 24-bit RGB PNG and `<frame_name>.wal_json` whose `"animation"` key points
    to the next frame's `textures/`-relative `.map` name, looping back to frame 0 (matching
    `ericw-tools` `qbsp/map.cc:491`, which always closes animation chains into a cycle).
    Q1 `+0..+9` prefixes are rejected.
    """
    if len(frames) < 2:
        raise ValueError(f'Animated Q2 texture requires at least 2 frames, got {len(frames)}')
    resolved_set = resolve_q2_texset(outdir, texset)
    map_names = [tex_name(resolved_set, frame_name) for frame_name, _ in frames]
    if len(set(map_names)) != len(map_names):
        raise ValueError(f'Duplicate frame names in animated Q2 sequence: {map_names}')

    written: List[str] = []
    n = len(frames)
    for idx, (frame_name, rgb) in enumerate(frames):
        next_name = map_names[(idx + 1) % n]
        written.append(
            save_q2(
                outdir,
                frame_name,
                rgb,
                texset=resolved_set,
                preset=preset,
                contents=contents,
                flags=flags,
                value=value,
                animation=next_name,
                color=color,
            )
        )
    return written


def validate_sky_prefix(prefix: str) -> str:
    """Validate a Quake 2 worldspawn `sky` / `env/<prefix>{rt,bk,lf,ft,up,dn}.*` prefix."""
    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError(f'Q2 skybox prefix must be a non-empty string, got {prefix!r}')
    if prefix != prefix.strip():
        raise ValueError(f'Q2 skybox prefix must not have leading/trailing whitespace: {prefix!r}')
    if '/' in prefix or '\\' in prefix or '..' in prefix:
        raise ValueError(f'Q2 skybox prefix must not contain path separators or "..": {prefix!r}')
    _validate_path_segment(prefix, 'skybox prefix')
    try:
        prefix.encode('ascii')
    except UnicodeEncodeError as exc:
        raise ValueError(f'Q2 skybox prefix must be ASCII: {prefix!r}') from exc
    lower = prefix.lower()
    for ext in _FORBIDDEN_EXTS:
        if lower.endswith(ext):
            raise ValueError(f'Q2 skybox prefix must omit file extension {ext!r}: {prefix!r}')
    return prefix


def skybox_face_dirs(face: str, size: int = 256, *, normalize: bool = True):
    """Return `(dx, dy, dz)` float64 arrays of shape `(size, size)` for a Q2 skybox face.

    Follows Quake 2's `gl1_warp.c` / `gl3_warp.c` `st_to_vec` + `skytexorder` + `t = 1 - t`
    convention with image-space `u` in `[-1, +1]` left-to-right (columns) and `v` in `[-1, +1]`
    top-to-bottom (rows):
      - `rt`: `(+1, -u, -v)`
      - `lf`: `(-1, +u, -v)`
      - `bk`: `(+u, +1, -v)`
      - `ft`: `(-u, -1, -v)`
      - `up`: `(+v, -u, +1)`
      - `dn`: `(-v, -u, -1)`
    """
    import numpy as np

    key = face.strip().lower() if isinstance(face, str) else ''
    if key not in Q2_SKY_FACES:
        raise ValueError(f'Unknown Q2 skybox face {face!r} (expected one of: {", ".join(Q2_SKY_FACES)})')
    if isinstance(size, bool) or not isinstance(size, int) or size < 2:
        raise ValueError(f'Q2 skybox size must be an integer >= 2, got {size!r}')

    u_lin = np.linspace(-1.0, 1.0, size, dtype=np.float64)
    v_lin = np.linspace(-1.0, 1.0, size, dtype=np.float64)
    uu, vv = np.meshgrid(u_lin, v_lin)
    ones = np.ones_like(uu)

    if key == 'rt':
        dx, dy, dz = ones, -uu, -vv
    elif key == 'lf':
        dx, dy, dz = -ones, uu, -vv
    elif key == 'bk':
        dx, dy, dz = uu, ones, -vv
    elif key == 'ft':
        dx, dy, dz = -uu, -ones, -vv
    elif key == 'up':
        dx, dy, dz = vv, -uu, ones
    else:  # 'dn'
        dx, dy, dz = -vv, -uu, -ones

    if normalize:
        inv_len = 1.0 / np.sqrt(dx * dx + dy * dy + dz * dz)
        dx = dx * inv_len
        dy = dy * inv_len
        dz = dz * inv_len
    return dx, dy, dz


def extract_skybox_edge(img, border: str, *, flip: bool = False):
    """Extract a 1-pixel border strip (`top`, `bottom`, `left`, `right`) from an image array."""
    if border == 'top':
        strip = img[0, :]
    elif border == 'bottom':
        strip = img[-1, :]
    elif border == 'left':
        strip = img[:, 0]
    elif border == 'right':
        strip = img[:, -1]
    else:
        raise ValueError(f'Unknown skybox border {border!r}')
    return strip[::-1] if flip else strip


def save_q2_skybox(
    env_dir: Union[str, os.PathLike],
    prefix: str,
    sample_dir_fn: Callable,
    size: int = 256,
    *,
    fmt: str = 'tga',
) -> List[str]:
    """Write a seamless 6-face Quake 2 skybox (`env/<prefix>{rt,bk,lf,ft,up,dn}.tga`).

    Encodes Quake 2's exact `gl1_warp.c` / `gl3_warp.c` `st_to_vec` + `skytexorder` +
    `t = 1 - t` face orientations:
      `rt=(+1,-u,-v)`, `lf=(-1,+u,-v)`, `bk=(+u,+1,-v)`,
      `ft=(-u,-1,-v)`, `up=(+v,-u,+1)`, `dn=(-v,-u,-1)`.

    `sample_dir_fn(dx, dy, dz)` is called once per face with unit-length 3D world direction
    arrays `(dx, dy, dz)` of shape `(size, size)` and must return an `(size, size, 3)` RGB
    array (`uint8` or numeric in `0..255`). Returns the 6 written file paths in `Q2_SKY_FACES`
    order (`rt`, `bk`, `lf`, `ft`, `up`, `dn`).
    """
    import numpy as np
    from PIL import Image

    clean_prefix = validate_sky_prefix(prefix)
    if not callable(sample_dir_fn):
        raise ValueError(f'sample_dir_fn must be callable, got {type(sample_dir_fn).__name__}')
    if isinstance(size, bool) or not isinstance(size, int) or size < 2:
        raise ValueError(f'Q2 skybox size must be an integer >= 2, got {size!r}')
    if not isinstance(fmt, str):
        raise ValueError(f'Q2 skybox format must be "tga" or "png", got {fmt!r}')
    ext = fmt.strip().lower().lstrip('.')
    if ext == 'tga':
        pil_fmt = 'TGA'
    elif ext == 'png':
        pil_fmt = 'PNG'
    else:
        raise ValueError(f'Unsupported Q2 skybox format {fmt!r} (expected "tga" or "png")')

    sample_pak_entry = f'env/{clean_prefix}rt.{ext}'
    if len(sample_pak_entry.encode('ascii')) > _Q2_PAK_NAME_MAX:
        raise ValueError(
            f'Q2 skybox archive path {sample_pak_entry!r} exceeds PACK {_Q2_PAK_NAME_MAX}-byte limit '
            f'({len(sample_pak_entry)} bytes)'
        )

    raw_faces: List[Tuple[str, object]] = []
    for face in Q2_SKY_FACES:
        dx, dy, dz = skybox_face_dirs(face, size, normalize=True)
        arr = np.asarray(sample_dir_fn(dx, dy, dz))
        if arr.shape != (size, size, 3):
            raise ValueError(
                f'Q2 skybox {clean_prefix}{face} sample_dir_fn must return shape '
                f'({size}, {size}, 3) RGB array (got shape {arr.shape})'
            )
        if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
            raise ValueError(f'Q2 skybox {clean_prefix}{face} sample_dir_fn returned non-finite RGB values')
        raw_faces.append((face, arr))

    if all(np.issubdtype(arr.dtype, np.floating) for _, arr in raw_faces):
        global_max = max(float(arr.max()) for _, arr in raw_faces)
        if 0.0 < global_max <= 4.0:
            raise ValueError(
                f'Q2 skybox {clean_prefix!r} sample_dir_fn returned tiny floating-point RGB '
                f'(max={global_max:.4g} <= 4); return 0..255 values instead of 0..1 normalized floats'
            )

    out_path = pathlib.Path(env_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    target_ext = f'.{ext}'
    target_rank = Q2_SKY_EXTS.index(target_ext)
    sky_stems = {f'{clean_prefix.lower()}{face}' for face in Q2_SKY_FACES}
    shadowing = sorted(
        entry.name
        for entry in out_path.iterdir()
        if entry.is_file()
        and entry.stem.lower() in sky_stems
        and entry.suffix.lower() in Q2_SKY_EXTS
        and Q2_SKY_EXTS.index(entry.suffix.lower()) < target_rank
    )
    if shadowing:
        warnings.warn(
            f"Q2 skybox {clean_prefix!r}: existing higher-priority file(s) in {out_path} "
            f"({', '.join(shadowing)}) will shadow newly written {target_ext} faces in Q2PRO and Yamagi",
            UserWarning,
            stacklevel=2,
        )

    written: List[str] = []
    for face, arr in raw_faces:
        if arr.dtype != np.uint8:
            arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
        out_file = out_path / f'{clean_prefix}{face}.{ext}'
        Image.fromarray(arr, 'RGB').save(out_file, format=pil_fmt)
        written.append(str(out_file))
    return written


def _decode_wal_json_bits(raw: object, bit_table: Dict[str, int]) -> object:
    """Expand integer bitmasks (scalar or inside a list) in a loaded `.wal_json` field to names."""
    if isinstance(raw, int) and not isinstance(raw, bool):
        items: List[object] = [raw]
    elif isinstance(raw, list):
        items = raw
    else:
        return raw
    out: List[object] = []
    seen = set()
    for item in items:
        if isinstance(item, int) and not isinstance(item, bool):
            rem = item
            for name, bit in bit_table.items():
                if item & bit:
                    rem &= ~bit
                    if name not in seen:
                        seen.add(name)
                        out.append(name)
            if rem:
                out.append(rem)
        elif isinstance(item, str):
            s = item.strip().upper()
            if s and s not in seen:
                seen.add(s)
                out.append(s)
        else:
            out.append(item)
    return out


def contents_mask(contents: Union[int, str, Iterable[Union[int, str]]]) -> int:
    """Convert a Q2 content flag name, int bitmask, or iterable of names/ints to its native int."""
    if isinstance(contents, int) and not isinstance(contents, bool):
        return contents
    raw_list = [contents] if isinstance(contents, str) else list(contents)
    if not raw_list:
        raise ValueError('Q2 .wal_json "contents" must not be empty')
    mask = 0
    str_names: List[str] = []
    for item in raw_list:
        if isinstance(item, int) and not isinstance(item, bool):
            mask |= item
        else:
            str_names.append(item)
    if str_names:
        norm = _normalize_contents(str_names)
        names = [norm] if isinstance(norm, str) else norm
        for name in names:
            mask |= CONTENTS_BITS[name]
    return mask


def flags_mask(flags: Union[int, str, Iterable[Union[int, str]]]) -> int:
    """Convert a Q2 surface flag name, int bitmask, or iterable of names/ints to its native int."""
    if isinstance(flags, int) and not isinstance(flags, bool):
        return flags
    raw_list = [flags] if isinstance(flags, str) else list(flags)
    mask = 0
    str_names: List[str] = []
    for item in raw_list:
        if isinstance(item, int) and not isinstance(item, bool):
            mask |= item
        elif isinstance(item, str) and item.strip().upper() == 'SKIP':
            mask |= SURF_BITS['SKIP']
        else:
            str_names.append(item)
    if str_names:
        for name in _normalize_flags(str_names):
            mask |= SURF_BITS[name]
    return mask


def load_wal_json(
    tex_map_name: str,
    search_paths: Sequence[Union[str, os.PathLike]] = (),
) -> Optional[Dict[str, object]]:
    """Load `<search_path>/textures/<tex_map_name>.wal_json` from the first matching search root."""
    rel = tex_map_name.replace('\\', '/').lstrip('/')
    if not rel:
        return None
    for root in search_paths:
        if not root:
            continue
        cand = pathlib.Path(root) / 'textures' / f'{rel}.wal_json'
        if cand.is_file():
            try:
                data = json.loads(cand.read_text(encoding='utf-8'))
                if isinstance(data, dict):
                    if 'contents' in data:
                        data['contents'] = _decode_wal_json_bits(data['contents'], CONTENTS_BITS)
                    if 'flags' in data:
                        data['flags'] = _decode_wal_json_bits(data['flags'], SURF_BITS)
                    return data
            except (OSError, ValueError):
                continue
    return None


def face_override_ints(
    tex_map_name: str,
    *,
    contents: Union[int, str, Iterable[str]] = ('MIST', 'DETAIL'),
    search_paths: Sequence[Union[str, os.PathLike]] = (),
    use_blockout_fallback: bool = True,
) -> Optional[Tuple[int, int, int]]:
    """Return `(contents, flags, value)` trailing Q2 face ints when overriding a texture's contents.

    In `ericw-tools` (`qbsp/map.cc:829-837,856-860`), specifying the 3 trailing face ints
    completely replaces the texture's `.wal_json` `contents`, `flags`, and `value` (only
    `animation` is inherited). This helper therefore:

    1. Looks up `<tex_map_name>.wal_json` under `search_paths` (falling back to
       `BLOCKOUT_DEFAULT_META` when `use_blockout_fallback=True` and no sidecar is on disk).
    2. Returns `None` when the texture's sidecar already carries the requested contents
       (accounting for `qbsp` forcing `DETAIL` on `MIST`/`AUX`/`PLAYERCLIP`/`MONSTERCLIP`,
       `common/bspfile.cc:866-872`), so the `.map` omits trailing ints and inherits the sidecar.
    3. Otherwise returns `(override_contents, sidecar_flags, sidecar_value)`, preserving
       sidecar `flags` (e.g. `SURF_LIGHT`, `SURF_WARP`) and `value` (e.g. `200`/`300`) on
       dual-use textures such as `bk_wlamp` or `bk_light`.
    """
    target_contents = contents_mask(contents)
    meta = load_wal_json(tex_map_name, search_paths=search_paths)
    if meta is not None:
        raw_c = meta.get('contents', 'SOLID')
        sidecar_c = contents_mask(raw_c) if raw_c else CONTENTS_BITS['SOLID']
        raw_f = meta.get('flags', ())
        sidecar_f = flags_mask(raw_f) if raw_f else 0
        sidecar_v = int(meta.get('value', 0) or 0)
    elif use_blockout_fallback:
        leaf = tex_map_name.replace('\\', '/').rsplit('/', 1)[-1]
        if leaf in BLOCKOUT_DEFAULT_META:
            bc, bf, bv = BLOCKOUT_DEFAULT_META[leaf]
            sidecar_c = contents_mask(bc)
            sidecar_f = flags_mask(bf)
            sidecar_v = bv
        else:
            sidecar_c, sidecar_f, sidecar_v = CONTENTS_BITS['SOLID'], 0, 0
    else:
        sidecar_c, sidecar_f, sidecar_v = CONTENTS_BITS['SOLID'], 0, 0

    # `qbsp` forces `DETAIL` onto `MIST`, `AUX`, `PLAYERCLIP`, `MONSTERCLIP` (`common/bspfile.cc:866-872`).
    effective_sidecar_c = sidecar_c
    auto_detail = (
        CONTENTS_BITS['MIST']
        | CONTENTS_BITS['AUX']
        | CONTENTS_BITS['PLAYERCLIP']
        | CONTENTS_BITS['MONSTERCLIP']
    )
    if effective_sidecar_c & auto_detail:
        effective_sidecar_c |= CONTENTS_BITS['DETAIL']
    if effective_sidecar_c == target_contents:
        return None
    return (target_contents, sidecar_f, sidecar_v)


def texture_contents(
    tex_map_name: str,
    *,
    search_paths: Sequence[Union[str, os.PathLike]] = (),
    use_blockout_fallback: bool = True,
) -> Union[str, List[str]]:
    """Return normalized Q2 `contents` for `tex_map_name` from `.wal_json` (or fallback).

    Matches `qbsp` (`common/imglib.cc:374-461`): if `<tex_map_name>.wal_json` exists under
    `search_paths`, returns its normalized `contents` (defaulting to `'SOLID'` when omitted).
    Otherwise falls back to `BLOCKOUT_DEFAULT_META` when `use_blockout_fallback=True`, or
    `'SOLID'` when neither sidecar nor built-in default exists.
    """
    meta = load_wal_json(tex_map_name, search_paths=search_paths)
    if meta is not None:
        raw_c = meta.get('contents')
        if raw_c is None or raw_c == '' or raw_c == []:
            return 'SOLID'
        if isinstance(raw_c, int) and not isinstance(raw_c, bool):
            names = [name for name, bit in CONTENTS_BITS.items() if raw_c & bit]
            if not names:
                return 'SOLID'
            return names[0] if len(names) == 1 else names
        try:
            return _normalize_contents(raw_c)
        except ValueError:
            raw_list = [raw_c] if isinstance(raw_c, str) else list(raw_c)
            names = [str(item).strip().upper() for item in raw_list if str(item).strip()]
            if not names:
                return 'SOLID'
            return names[0] if len(names) == 1 else names
    if use_blockout_fallback:
        leaf = tex_map_name.replace('\\', '/').rsplit('/', 1)[-1]
        if leaf in BLOCKOUT_DEFAULT_META:
            return BLOCKOUT_DEFAULT_META[leaf][0]
    return 'SOLID'


def parse_texgen_args(argv: Optional[Sequence[str]] = None, description: Optional[str] = None) -> argparse.Namespace:
    """Shared CLI parser for `texgen_blockout.py` and `qmap/texgen*.py`."""
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
    parser.add_argument(
        'outdir',
        help='Output directory (Q1: e.g. bktex; Q2: e.g. textures/bktex)',
    )
    parser.add_argument(
        '--game',
        choices=('q1', 'q2'),
        default=None,
        help='Target game format: q1 (default, palette-quantized PNGs for makewad.py) or q2 (24-bit RGB PNGs + .wal_json sidecars); defaults to GAME env var or q1',
    )
    parser.add_argument(
        '--texset',
        default=None,
        help='Q2 only: texture set path relative to textures/ (inferred from outdir when omitted)',
    )
    ns = parser.parse_args(argv)
    ns.game = resolve_game_mode(ns.game)
    if ns.game == 'q1' and ns.texset is not None:
        parser.error('--texset is only valid with --game q2 / GAME=q2')
    if ns.game == 'q2':
        try:
            resolve_q2_texset(ns.outdir, ns.texset)
        except ValueError as exc:
            parser.error(str(exc))
    return ns
