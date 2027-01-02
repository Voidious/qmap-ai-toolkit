"""Prove a visual-only build did not change collision: compare both player collision and
projectile / point-trace / liquid / sky contents of two `.map` files on a voxel grid (default
8-unit, supports sub-unit floats e.g. --step 0.5). Counts every brush qbsp merges into the world
-- both axis-aligned boxes and general convex brushes (ramps, prisms, chamfers, veneers) via
half-space planes -- and reports on stderr what it ignored, so a brush flavour the rules below
do not know about is named rather than silently dropped.

Supports both Quake 1 (`--game q1`, Q1 texture-name rules and hulls 0/1/2) and Quake 2
(`--game q2`, parsing Q2 face ints + `.wal_json` sidecars and applying ericw-tools'
`GameDefQ2::face_get_contents()` rules from `common/bspfile.cc:827-875` and live-calibrated
`qbsp -q2bsp` entity rules). `--game auto` (the default) detects Q2 automatically.

Runtime movers, triggers, monsters, keys, area portals, and teleport/path wiring are inventoried
separately. Changed source declarations are reported, but exit codes still describe only static
world collision. An identical static result never certifies mover activation, timing, swept
hulls, or whole-map equivalence.

Classes compared (each independently, so retexturing a brush across classes always reports a
difference):
  - Player collision (Q1 hulls 1 & 2 / Q2 MASK_PLAYERSOLID): ordinary solid, Q2 WINDOW, 'clip' /
    CONTENTS_PLAYERCLIP, and solid/window 'sky*' / SURF_SKY (plus Q1 'skip' and 'trigger').
  - Projectile collision (Q1 hull 0 SOLID / Q2 MASK_SHOT): solid and Q2 WINDOW -- excludes
    'clip'/PLAYERCLIP (projectiles pass through) and pure sky brushes.
  - Sky contents (Q1 hull 0 SKY / Q2 solid/window SURF_SKY): blocks and deletes projectiles.
  - Liquid contents (WATER / SLIME / LAVA): each compared on its own, so a water -> lava swap
    shows up as both a water and a lava difference.
  - Ladder contents (Q2 CONTENTS_LADDER, skipped when absent from both maps).

Known conservatism (false positive, not false negative):
  - Classes are compared independently, so reshaping a liquid (or sky/clip) brush buried inside an
    unchanged solid wall reports a difference even though solid wins the BSP CSG and nothing can
    reach it. That is the safe direction for a tool whose job is to refuse to certify.

Usage: python3 collide_cmp.py old.map new.map [--step 8] [--game auto|q1|q2] [--path DIR] [--declared changes.json]

Optional `--declared changes.json` audits diffs against named axis-aligned boxes: reports
added/removed voxels per declared box and exits 0 only if every differing voxel across all
compared classes falls inside a declared box (exit 1 if any undeclared diff exists, exit 2 on
invalid input, budget refusal, or unresolved geometry outside declared boxes smaller than --step).
Accepted JSON shapes:
  - Mapping: `{"box_name": [x0, y0, z0, x1, y1, z1]}` or `{"box_name": [[x0, y0, z0], [x1, y1, z1]]}`
    or `{"box_name": {"min": [x0, y0, z0], "max": [x1, y1, z1], "classes": ["solid", "proj"]}}`
  - List: `[{"name": "box_name", "box": [x0, y0, z0, x1, y1, z1]}]` (or `"min"`/`"max"`).
  `"classes"` is optional; when omitted, a declared box applies to all content classes."""
import bisect
from collections import Counter
import itertools
import json
import math
import os
import pathlib
import re
import sys

import numpy as np

_QMAP_DIR = str(pathlib.Path(__file__).resolve().parent)
if _QMAP_DIR not in sys.path:
    sys.path.insert(0, _QMAP_DIR)
import q2tex  # noqa: E402

PT_RE = re.compile(r'\(\s*(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s*\)')
# Brush-primitives texture matrix `( ( a b c ) ( d e f ) )` sitting between the 3rd plane point
# and the texture name (parse_texture_def, common/mapfile.cc).
BP_MAT_RE = re.compile(r'\s*\(\s*\([^)]*\)\s*\([^)]*\)\s*\)')
VALVE_TEXDEF_RE = re.compile(r'^\s*\[[^\]]*\]\s*\[[^\]]*\]\s*\S+\s+\S+\s+\S+(.*)$')
QUAKED_TEXDEF_RE = re.compile(r'^\s*\S+\s+\S+\s+\S+\s+\S+\s+\S+(.*)$')
_Q2_PATH_TEX_RE = re.compile(r'^[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+$')
# The whole .map lexical grammar, in parse_token()'s own precedence order (common/parser.cc), so
# that one left-to-right scan reproduces it. The order is the point: parse_token() tests for a
# comment before a quote and for a quote before a bare run, so a comment marker swallows the
# quotes after it while a quote swallows the '//' after it.
TOKEN_RE = re.compile(r'''
      (?://|;)[^\n]*                 # a comment, to end of line. Matched so it is consumed, then
                                     # dropped -- parse_token() does not return it as a token.
    | "( (?: [^"\\]                  # 1: a quoted token, to its closing quote. No newline case in
           | \\(?="[\r\n])           # parse_token()'s copy loop, so it may span lines. A '\' takes
           | \\(?!"[\r\n])[\s\S]     # the next character with it -- any character, a second '\'
         )* )"                       # included, which is why '\"' does not end the token and
                                     # '\\"' does. The one exception is the '\"' qbsp warns about
                                     # at end of line and treats as the terminator ("c:\foo\"):
                                     # there the '\' takes nothing and the quote closes.
    | ([{}])(?![^\x00-\x20])         # 2: a brace on its own. Split out of the next alternative
                                     # only so a walk can skip a brush's faces without building a
                                     # string for each; it changes no token, because where the
                                     # lookahead fails the next alternative matches the same run.
                                     # '{foo' really is one token, which is how parse_token()
                                     # reads it too -- its bare branch does not stop at a brace.
    | ([^\x00-\x20]+)                # 3: any other token: parse_token()'s `while (*pos > 32)`,
                                     # which it runs on a `const char *` -- signed, so qbsp counts
                                     # bytes 0x80-0xFF as whitespace and 0x7F as a token character.
                                     # Measured: 'classname<0x80>func_detail' is a valid unquoted
                                     # epair (180 clipnodes), with 0x7F it is one token and qbsp
                                     # refuses the map. This class gets 0x7F right and 0x80-0xFF
                                     # wrong, which needs a decided file encoding to fix rather
                                     # than a wider class -- open() decodes before the scan, so
                                     # on a UTF-8 locale such a byte raises UnicodeDecodeError
                                     # here and never reaches a token at all. No generator can
                                     # emit one and no texture name contains one.
''', re.X)
BRACE = 2                            # the one group a brush-interior walk has to look at
# the whitespace parse_entity_dict() trims off a key, spelled out rather than left to str.strip():
# it tests std::isspace, which in qbsp's locale is exactly these six ASCII characters
KEY_WS = ' \t\n\r\v\f'
MAX_SLICE = 50_000_000        # ~50 MB per 2D bool slice
MAX_TOTAL_VOXELS = 10_000_000_000  # ~10G voxel evaluations (~25-35s); refuse legibly instead of hanging
# Sub-rounding micro-delta floor for parallel-plane gap warnings: .map writers round curved/angled
# coordinates to 2 decimals (round(..., 2)), producing ~0.0002-0.02u plane-distance drift between
# adjacent curved facets that is rounding noise rather than an unresolved geometric sliver.
MIN_PLANE_GAP = 0.05

HINT_TEX = frozenset(('hint', 'hintskip'))
# Content classes, each compared independently: (class, label, DIFFERS banner, space noun).
# Independently, because a brush that changes class -- a wall retextured 'clip', 'sky1' or '*lava',
# or a '*water' pool retextured '*lava' -- leaves one set and joins another, so the affected passes
# report a difference. 'solid' (player hull) and 'proj' (hull-0 solid) are always compared; sky and
# liquid classes absent from both maps are skipped.
CLASSES = (('solid', 'collision',            'COLLISION DIFFERS',            'solid space'),
           ('proj',  'projectile collision', 'PROJECTILE COLLISION DIFFERS', 'projectile solid space'),
           ('sky',   'sky contents',         'SKY CONTENTS DIFFER',          'sky volume'),
           ('water', 'water contents',       'WATER CONTENTS DIFFER',        'water volume'),
           ('slime', 'slime contents',       'SLIME CONTENTS DIFFER',        'slime volume'),
           ('lava',  'lava contents',        'LAVA CONTENTS DIFFER',         'lava volume'),
           ('ladder', 'ladder contents',     'LADDER CONTENTS DIFFER',       'ladder volume'))
CLASS_NAMES = frozenset(k for k, *_ in CLASSES)
LIQUIDS = ('water', 'slime', 'lava')

# Quake 2 native content & surface flag bitmasks (`ericw-tools` `include/common/bspfile_q2.hh`
# and `common/bspfile.cc:785-875`).
Q2_CONTENTS_SOLID = q2tex.CONTENTS_BITS['SOLID']
Q2_CONTENTS_WINDOW = q2tex.CONTENTS_BITS['WINDOW']
Q2_CONTENTS_AUX = q2tex.CONTENTS_BITS['AUX']
Q2_CONTENTS_LAVA = q2tex.CONTENTS_BITS['LAVA']
Q2_CONTENTS_SLIME = q2tex.CONTENTS_BITS['SLIME']
Q2_CONTENTS_WATER = q2tex.CONTENTS_BITS['WATER']
Q2_CONTENTS_MIST = q2tex.CONTENTS_BITS['MIST']
Q2_CONTENTS_PROJECTILECLIP = 1 << 14  # Q2 re-release; in ericw-tools EWT_ALL_INVISCONTENTS
Q2_CONTENTS_AREAPORTAL = q2tex.CONTENTS_BITS['AREAPORTAL']
Q2_CONTENTS_PLAYERCLIP = q2tex.CONTENTS_BITS['PLAYERCLIP']
Q2_CONTENTS_MONSTERCLIP = q2tex.CONTENTS_BITS['MONSTERCLIP']
Q2_CONTENTS_ORIGIN = q2tex.CONTENTS_BITS['ORIGIN']
Q2_CONTENTS_DETAIL = q2tex.CONTENTS_BITS['DETAIL']
Q2_CONTENTS_TRANSLUCENT = 1 << 28
Q2_CONTENTS_LADDER = q2tex.CONTENTS_BITS['LADDER']
Q2_ALL_VISIBLE_CONTENTS = (
    Q2_CONTENTS_SOLID | Q2_CONTENTS_WINDOW | Q2_CONTENTS_AUX | Q2_CONTENTS_LAVA |
    Q2_CONTENTS_SLIME | Q2_CONTENTS_WATER | Q2_CONTENTS_MIST
)
Q2_ALL_INVIS_CONTENTS = (
    Q2_CONTENTS_ORIGIN | Q2_CONTENTS_PLAYERCLIP | Q2_CONTENTS_MONSTERCLIP |
    Q2_CONTENTS_AREAPORTAL | Q2_CONTENTS_PROJECTILECLIP
)
Q2_CONTENT_TYPE_MASK = Q2_ALL_VISIBLE_CONTENTS | Q2_ALL_INVIS_CONTENTS

Q2_SURF_LIGHT = q2tex.SURF_BITS['LIGHT']
Q2_SURF_SKY = q2tex.SURF_BITS['SKY']
Q2_SURF_WARP = q2tex.SURF_BITS['WARP']
Q2_SURF_TRANS33 = q2tex.SURF_BITS['TRANS33']
Q2_SURF_TRANS66 = q2tex.SURF_BITS['TRANS66']
Q2_SURF_NODRAW = q2tex.SURF_BITS['NODRAW']
Q2_SURF_HINT = q2tex.SURF_BITS['HINT']
Q2_SURF_SKIP = q2tex.SURF_BITS['SKIP']
Q2_SURF_ALPHATEST = q2tex.SURF_BITS['ALPHATEST']


def face_class(tex):
    """The qbsp content *type* one face texture asks for, by ericw-tools' Quake rules
    (face_get_contents, common/bspfile.cc). 'hint'/'hintskip' mean EWT_VISCONTENTS_EMPTY -- no
    contents at all, which is why the first-face rule skips over them -- and 'origin' brushes are
    discarded before the hulls are built.

    These are qbsp's types, not this tool's comparison classes: 'clip' and 'sky' are kept distinct
    from 'solid' so the mixed-contents warning fires where qbsp's does, the entity table can apply
    per-hull rules, and the hull-0 pass can separate SOLID, SKY and EMPTY. 'skip' and 'trigger'
    really are EWT_VISCONTENTS_SOLID in every hull -- the names mean nothing to qbsp -- as are
    '!'-prefixed names, which are liquid only in Half-Life."""
    t = tex.lower()
    if t in HINT_TEX:
        return 'hint'
    if t == 'origin':
        return 'origin'
    if t == 'clip':
        return 'clip'
    if t.startswith('*'):
        return ('lava' if t[1:].startswith('lava') else
                'slime' if t[1:].startswith('slime') else 'water')
    if t.startswith('sky'):
        return 'sky'
    return 'solid'


# Content types that are indistinguishable in the player collision hull (hulls 1 & 2): measured at
# 24 clipnodes each against a 12-clipnode empty room control. They diverge in hull 0 (point traces /
# projectiles), where 'solid' ('wall1'/'skip'/'trigger') writes CONTENTS_SOLID, 'sky' writes
# CONTENTS_SKY (blocks and removes missiles), and 'clip' writes EMPTY (projectiles pass through).
PLAYER_SOLID_TYPES = frozenset(('solid', 'clip', 'sky'))
LIQUID_TYPES = frozenset(LIQUIDS)
HULL0_TYPES = frozenset(('solid', 'sky')) | LIQUID_TYPES
TRACKED_TYPES = PLAYER_SOLID_TYPES | HULL0_TYPES

# Brush entities ericw-tools qbsp merges into the world model (IsWorldBrushEntity, qbsp/map.cc),
# each mapped to (player_hull_types, hull0_types): which qbsp content types survive into hulls 1/2
# and hull 0 after Brush_GetContents() and BrushFromContents() have run. Everything else becomes
# its own BSP model and is out of scope. Classnames are matched case-insensitively (Q_strcasecmp).
#
# Measured across the full 7x10 (entity x texture) matrix by compiling a 128-unit cube in a sealed
# room and reading both clipnode counts (hulls 1/2) and the hull-0 leaf at the cube's centre:
#   - worldspawn, func_group, func_detail, func_detail_wall, func_detail_fence: identical in both
#     hulls -- solid/clip/sky block players; solid blocks projectiles (SOLID); sky swallows them
#     (SKY); liquids produce hull-0 liquid leaves; clip is hull-0 EMPTY.
#   - func_detail_illusionary: qbsp converts a brush to illusionary mist behind
#     `if (contents.is_any_solid())` (qbsp/brush.cc) and skips hulls 1/2 entirely. So solid and
#     clip vanish from every hull, while liquids AND 'sky*' (neither is `is_any_solid()`) survive
#     in hull 0 -- a 'sky1' cube in func_detail_illusionary adds 0 clipnodes yet writes a SKY leaf.
#   - func_illusionary_visblocker: Brush_GetContents() masks off EWT_ALL_VISIBLE_CONTENTS and
#     substitutes ILLUSIONARY_VISBLOCKER, stripping walls, sky and liquids from every hull. Because
#     PLAYERCLIP is an *invisible* content and visblocker is not skipped in hulls 1/2, 'clip' stays
#     solid to players (24 clipnodes) while remaining hull-0 EMPTY.
WORLD_ENTITY_TYPES = {
    'worldspawn':                  (PLAYER_SOLID_TYPES,   HULL0_TYPES),
    'func_group':                  (PLAYER_SOLID_TYPES,   HULL0_TYPES),
    'func_detail':                 (PLAYER_SOLID_TYPES,   HULL0_TYPES),
    'func_detail_wall':            (PLAYER_SOLID_TYPES,   HULL0_TYPES),
    'func_detail_fence':           (PLAYER_SOLID_TYPES,   HULL0_TYPES),
    'func_detail_illusionary':     (frozenset(),          LIQUID_TYPES | frozenset(('sky',))),
    'func_illusionary_visblocker': (frozenset(('clip',)), frozenset()),
}

# Quake 2 entity classification column (calibrated against live `ericw-tools qbsp -q2bsp` across
# the full 8 world-merged entities x 19 content/flag combinations, checking BSP38 model-0 leaves
# and leafbrushes):
#   - worldspawn, func_group, func_detail, func_detail_wall, func_detail_fence: solid/window/clip
#     block players (MASK_PLAYERSOLID); solid/window block shots (MASK_SHOT; solid/window +
#     SURF_SKY also enters `sky`); liquids keep WATER/SLIME/LAVA; LADDER survives. (`func_detail_fence`
#     remaps SOLID -> WINDOW|DETAIL|TRANSLUCENT, which still matches both MASK_PLAYERSOLID and
#     MASK_SHOT.)
#   - func_detail_illusionary: converts SOLID -> MIST|DETAIL|TRANSLUCENT (dropping plain solid and
#     solid+SURF_SKY from MASK_PLAYERSOLID and MASK_SHOT), while WINDOW (including SOLID +
#     TRANS33/TRANS66/ALPHATEST), PLAYERCLIP, WATER/SLIME/LAVA, and LADDER ALL survive into BSP38
#     brushes because `brush.cc:775` transforms only `contents.is_any_solid()` and Q2 has no
#     separate collision hulls to skip (`brush.cc:787`).
#   - func_illusionary_visblocker: `Brush_GetContents()` (`qbsp/map.cc:1483`) masks off all visible
#     contents + DETAIL + TRANSLUCENT and sets MIST, dropping solid/window/sky/liquids while
#     preserving invisible PLAYERCLIP (and LADDER).
#   - func_areaportal: merged into model 0 (`IsNonRemoveWorldBrushEntity`, `qbsp/map.cc:1994`) with
#     contents forced to AREAPORTAL (runtime door-linked portal, excluded from static collision and
#     inventoried in Q2 runtime entities instead).
Q2_PLAYER_SOLID_TYPES = frozenset(('solid', 'window', 'clip'))
Q2_HULL0_TYPES = frozenset(('solid', 'window')) | LIQUID_TYPES | frozenset(('ladder',))
WORLD_ENTITY_TYPES_Q2 = {
    'worldspawn':                  (Q2_PLAYER_SOLID_TYPES,         Q2_HULL0_TYPES),
    'func_group':                  (Q2_PLAYER_SOLID_TYPES,         Q2_HULL0_TYPES),
    'func_detail':                 (Q2_PLAYER_SOLID_TYPES,         Q2_HULL0_TYPES),
    'func_detail_wall':            (Q2_PLAYER_SOLID_TYPES,         Q2_HULL0_TYPES),
    'func_detail_fence':           (Q2_PLAYER_SOLID_TYPES,         Q2_HULL0_TYPES),
    'func_detail_illusionary':     (frozenset(('window', 'clip')), LIQUID_TYPES | frozenset(('window', 'ladder'))),
    'func_illusionary_visblocker': (frozenset(('clip',)),          frozenset(('ladder',))),
    'func_areaportal':             (frozenset(),                   frozenset()),
}

# Unified entity table keyed by classname with Q1 and Q2 columns: `{cls: {'q1': ..., 'q2': ...}}`.
ENTITY_CLASSIFICATION = {
    cls: {
        'q1': WORLD_ENTITY_TYPES.get(cls),
        'q2': WORLD_ENTITY_TYPES_Q2.get(cls),
    }
    for cls in sorted(set(WORLD_ENTITY_TYPES) | set(WORLD_ENTITY_TYPES_Q2))
}


def q2_face_get_contents(contents, flags):
    """Mirror `ericw-tools` `GameDefQ2::face_get_contents()` (`common/bspfile.cc:827-875`)."""
    if flags & (Q2_SURF_HINT | Q2_SURF_SKIP):
        return 0
    surf_contents = contents
    if not (contents & Q2_CONTENT_TYPE_MASK):
        surf_contents |= Q2_CONTENTS_SOLID
    if flags & (Q2_SURF_TRANS33 | Q2_SURF_TRANS66 | Q2_SURF_ALPHATEST):
        surf_contents |= Q2_CONTENTS_TRANSLUCENT
        if surf_contents & Q2_CONTENTS_SOLID:
            surf_contents = (surf_contents & ~Q2_CONTENTS_SOLID) | Q2_CONTENTS_WINDOW
    if surf_contents & Q2_CONTENTS_TRANSLUCENT:
        surf_contents |= Q2_CONTENTS_DETAIL
    if surf_contents & (Q2_CONTENTS_MIST | Q2_CONTENTS_AUX):
        surf_contents |= Q2_CONTENTS_DETAIL
    if surf_contents & (Q2_CONTENTS_MONSTERCLIP | Q2_CONTENTS_PLAYERCLIP):
        surf_contents |= Q2_CONTENTS_DETAIL
    return surf_contents


def default_q2_search_paths(map_path, extra_paths=()):
    """Resolve Q2 asset search roots matching `template/build.sh` (`--path`, `Q2_PATH`, `.`, `..`)."""
    paths, seen = [], set()

    def _add(p):
        if not p:
            return
        pp = pathlib.Path(p)
        key = str(pp)
        if key not in seen:
            seen.add(key)
            paths.append(pp)

    for p in extra_paths:
        _add(p)
    env_p = os.environ.get('Q2_PATH')
    if env_p:
        _add(env_p)
    if map_path:
        mp = pathlib.Path(map_path).resolve()
        _add(mp.parent)
        _add(mp.parent.parent)
    return tuple(paths)


def resolve_q2_face_info(tex, ext_info=None, search_paths=(), meta_cache=None):
    """Resolve Q2 `(contents, flags, value)` for one `.map` face (`qbsp/map.cc:853-891`).

    Explicit trailing face ints (`ext_info`) override `.wal_json` even when `0 0 0`.
    """
    if ext_info is not None:
        contents, flags, value = ext_info
    else:
        cache_key = (tex, tuple(str(p) for p in search_paths))
        if meta_cache is not None and cache_key in meta_cache:
            meta = meta_cache[cache_key]
        else:
            meta = q2tex.load_wal_json(tex, search_paths) if search_paths else None
            if meta_cache is not None:
                meta_cache[cache_key] = meta
        if meta:
            raw_c = meta.get('contents')
            raw_f = meta.get('flags')
            try:
                contents = q2tex.contents_mask(raw_c) if raw_c not in (None, '', []) else 0
            except ValueError:
                contents = 0
            try:
                flags = q2tex.flags_mask(raw_f) if raw_f not in (None, '', []) else 0
            except ValueError:
                flags = 0
            try:
                value = int(meta.get('value', 0) or 0)
            except (TypeError, ValueError):
                value = 0
        else:
            contents, flags, value = 0, 0, 0

    # `qbsp/map.cc:865-890`: strip compiler-managed TRANSLUCENT and SKY|NODRAW overlap.
    if contents & Q2_CONTENTS_TRANSLUCENT:
        contents &= ~Q2_CONTENTS_TRANSLUCENT
        if not (flags & (Q2_SURF_TRANS33 | Q2_SURF_TRANS66)):
            contents |= Q2_CONTENTS_DETAIL
    if (flags & (Q2_SURF_SKY | Q2_SURF_NODRAW)) == (Q2_SURF_SKY | Q2_SURF_NODRAW):
        flags &= ~Q2_SURF_NODRAW
    return contents, flags, value


def q2_brush_info(texes, exts, *, search_paths=(), meta_cache=None):
    """Resolve Q2 brush contents from faces in file order (`qbsp/map.cc:1437-1685`).

    Returns `(base_contents, has_sky, all_sky, is_mixed, dropped_reason)` where `dropped_reason`
    is `'hint'`, `'origin'`, or `None`.
    """
    resolved = [
        resolve_q2_face_info(tex, ext, search_paths, meta_cache)
        for tex, ext in zip(texes, exts)
    ]
    is_hint = any(flags & Q2_SURF_HINT for _, flags, _ in resolved)
    if resolved and all(flags & Q2_SURF_SKIP for _, flags, _ in resolved):
        # `qbsp/map.cc:1671-1681`: all-SKIP brush cancels SKIP on every face.
        resolved = [(c, f & ~Q2_SURF_SKIP, v) for c, f, v in resolved]
    fcs = [q2_face_get_contents(c, f) for c, f, _ in resolved]
    non_empty = [fc for fc in fcs if fc != 0]
    mixed = len({fc & Q2_CONTENT_TYPE_MASK for fc in non_empty}) > 1
    if is_hint or not non_empty:
        return 0, False, False, mixed, 'hint'
    base = non_empty[0]
    if base & Q2_CONTENTS_ORIGIN:
        return base, False, False, mixed, 'origin'
    non_skip_flags = [f for _, f, _ in resolved if not (f & (Q2_SURF_HINT | Q2_SURF_SKIP))]
    has_sky = any(f & Q2_SURF_SKY for f in non_skip_flags)
    all_sky = bool(non_skip_flags) and all(f & Q2_SURF_SKY for f in non_skip_flags)
    return base, has_sky, all_sky, mixed, None


def _q2_contents_types(base_contents):
    """Decompose a Q2 brush `base_contents` bitmask into `WORLD_ENTITY_TYPES_Q2` type tokens."""
    types = set()
    if base_contents & Q2_CONTENTS_SOLID:
        types.add('solid')
    if base_contents & Q2_CONTENTS_WINDOW:
        types.add('window')
    if base_contents & Q2_CONTENTS_PLAYERCLIP:
        types.add('clip')
    if base_contents & Q2_CONTENTS_WATER:
        types.add('water')
    if base_contents & Q2_CONTENTS_SLIME:
        types.add('slime')
    if base_contents & Q2_CONTENTS_LAVA:
        types.add('lava')
    if base_contents & Q2_CONTENTS_LADDER:
        types.add('ladder')
    return types


def _q2_ignored_content_label(base_contents):
    """Readable name for a Q2 brush whose contents reach no tracked collision class."""
    for bit, name in (
        (Q2_CONTENTS_MIST, 'mist'),
        (Q2_CONTENTS_AUX, 'aux'),
        (Q2_CONTENTS_MONSTERCLIP, 'monsterclip'),
        (Q2_CONTENTS_PROJECTILECLIP, 'projectileclip'),
        (Q2_CONTENTS_AREAPORTAL, 'areaportal'),
    ):
        if base_contents & bit:
            return name
    return f'contents(0x{base_contents:x})'


def brush_contents(texes):
    """(qbsp content type, mixed-contents?) for one brush, from its face textures in file order.

    Three qbsp rules, all measured rather than read off the source:
      - A single 'hint'/'hintskip' face anywhere drops the whole brush from the collision hulls,
        whatever the other five faces say (MapBrush_IsHint tests *any* face), and forces its
        contents empty in hull 0 as well (qbsp/brush.cc), so it is not a liquid either. Reading
        only face_get_contents() gets this backwards: hint returns *empty* contents there, which
        the first-face rule below skips over, predicting solid.
      - Otherwise the first face *with contents* in file order decides -- Brush_GetContents()
        `continue`s past empty ones, and only hint/hintskip are empty. So face order in the .map
        file decides whether a brush with one '*' face is a pool or a wall: '*lava' on face 1 of 6
        measures non-solid, the same brush with '*lava' on face 6 measures solid.
      - qbsp prints 'brush has multiple face contents (X vs Y), the former will be used' when any
        later face's content *type* differs from that base. Measured, that includes 'clip' or
        'sky*' sharing a brush with ordinary solid, even though all three are equally solid to a
        player -- and it fires on a hint brush too, over its non-hint faces. 'skip' and 'trigger'
        do not warn, because they are plain solid.

    The type comes back unfolded -- 'clip' and 'sky' separate from 'solid' -- because both the
    entity table (WORLD_ENTITY_TYPES) and the hull-0 projectile pass care about the difference even
    though the player hull folds all three into 'solid'."""
    fcs = [face_class(t) for t in texes]
    typed = [f for f in fcs if f != 'hint']       # the faces Brush_GetContents() actually weighs
    mixed = len(set(typed)) > 1
    if not typed or 'hint' in fcs:
        return 'hint', mixed
    return typed[0], mixed


def entities(txt, *, spans=False, with_keys=False):
    """Yield (brush blocks, classname or None) for every entity block in a .map file.
    with_keys=True appends the parsed, last-value-wins entity key dictionary.

    A brush block is its text from '{' to the matching '}' inclusive, exactly the span
    map_entity_t::parse() hands to parse_brush(); parse_brush() below ignores the brace lines
    along with every other line that holds no face.
    With spans=True, brush blocks are (start, end) source offsets instead of copied text.

    Walks tokens the way map_file_t::parse / map_entity_t::parse / parse_entity_dict do
    (common/mapfile.cc), because nothing about .map structure is decided by anything else. Every
    rule below was measured against qbsp with a 128-unit cube in a sealed room -- 12 clipnodes if
    the cube reached no hull, 180 if its entity merged into the world as func_detail, 24 if the
    entity became its own submodel -- and every one of them was a wrong answer first.

    What a token is, which is the whole reason this is a token walk and not a search:
      - A key and a value are the same kind of token, so only position tells them apart. An epair
        whose *value* is the word classname does not make the next epair's key a classname:
        '"target" "classname"' then '"origin" "0 0 0"' then a real '"classname" "func_detail"'
        compiles solid (180), where searching for the key matched the decoy and read the classname
        as 'origin', dropping a solid entity. The same decoy followed by '"func_detail" "1"' and
        no real classname is a submodel (24), where searching read 'func_detail' and counted it as
        world geometry. Wrong in both directions.
      - A comment is not a token at all, so it cannot be ignored -- it has to be consumed.
        parse_token() tests for '//' or ';' before it tests for a quote, so one double quote in a
        comment would shift a naive pairing by one for the rest of the entity. Scanning for the
        alternatives in parse_token()'s order reproduces its precedence in both directions: a
        comment marker swallows the quotes after it, and a quote swallows the '//' after it, so
        '// a "comment"', a ';' comment, a trailing comment and '"wad" "a//b.wad"' all read
        correctly (180). A '}' inside a comment is not a brace either.
      - A quoted token runs to its closing quote across newlines, which is not the same thing as
        a value sitting on another line than its key. '"message" "line1<newline>line2"' is one
        value (180); a pattern that ended the token at the newline read two half-tokens.
      - A '\\' takes the next character into the token with it, whatever that character is, so an
        escaped quote does not end the token: '"message" "say \\"hi\\" now"' is one value (180).
        What it takes may be a second '\\', which then escapes nothing, so the parity of a run of
        backslashes is what decides: an odd run before the closing quote escapes it, an even run
        leaves it as the terminator. A value ending '\\\\"' therefore ends right there (180) and
        one ending '\\"' does not. Enumerating the two-character escapes instead of applying that
        one rule got every even run wrong, because a lone '\\' was then allowed to stand by
        itself and the last backslash of the run paired with the terminator and swallowed it --
        reading no classname for an entity qbsp merges into the world. The exception is '\\"' at
        end of line, which qbsp warns about and treats as the terminator: that is the
        '"wad" "c:\\foo\\"' shape certain editors emit, and it also reads at 180.
      - A token need not be quoted. parse_token()'s other branch takes any run of characters above
        ASCII 32, so 'classname func_detail' is a valid epair and compiles solid (180) -- and a
        quote-only scan did not merely miss it, it mis-paired every quoted token after it, because
        'message "hi"' puts an odd number of quoted tokens ahead of the rest of the entity.
      - '{' and '}' are ordinary tokens to parse_token(); map_entity_t::parse() makes them
        structural by comparing the token text in a key slot, without asking whether it was
        quoted. So a brace inside a quoted *value* is text -- '"message" "a{b"' compiles at 180,
        while counting brace characters merged the whole file into one entity block.
      - A brush is where a '{' lands in that same key slot, and nothing about its *layout* marks
        it. parse_brush() opens with parse_token(PARSE_PEEK), which skips whitespace and comments
        before deciding anything, so qbsp keeps a brush whose '{' is followed by a comment, a
        blank line, a trailing space, or its own first face on the same line. Measured: a wall
        cube written in any of those four shapes is a full 180 clipnodes, where a pattern
        requiring '{' + newline + '(' found no brush at all and dropped a solid one with no note
        -- the one way a brush could still leave this comparison silently.

    What qbsp then does with the pairs:
      - The value must be on the key's line, read with PARSE_SAMELINE. A newline between the two
        makes qbsp refuse the map outright ("parse_token: line is incomplete"), as does a comment
        there, so reading across one would be describing maps that cannot compile. Tabs, runs of
        spaces and several epairs on one line are all fine, as is the entity header on the line
        with its opening brace (180) -- an anchored line-start pattern missed a solid entity.
      - A key is whitespace-trimmed, a value is not. parse_entity_dict() erases leading and
        trailing std::isspace from the key token before storing it, so '" classname "',
        '"<tab>classname<tab>"' and a newline-padded key all mean classname (180). Internal
        whitespace is untouched, so '"class name"' is a different key (24).
      - A repeated key keeps its *last* value. parse_entity_dict() stores pairs with
        entdict_t::set() (common/entdata.cc), which overwrites `it->second` in place rather than
        appending, so find() returning the first match finds the overwritten one. '"classname"
        "func_illusionary"' then '"classname" "func_detail"' is merged into the world (180) and
        the same two reversed is a submodel (24): stopping at the first is wrong both ways.
      - The key is compared case-sensitively, with `key == it->first`, so qbsp does not recognise
        '"CLASSNAME"' as a classname at all (24, not 180) and a '"CLASSNAME"' pair does not
        overwrite a real one (180). Only the classname *value* is matched case-insensitively, by
        the callers, which is where qbsp uses Q_strcasecmp.
    """
    depth, brs, bstart, key, key_end, cls, refused = 0, [], 0, None, 0, None, False
    properties = {}
    bstate, bp, fskip, after_skip, ext_left, prev_end = 0, False, 0, 0, 0, 0
    for m in TOKEN_RE.finditer(txt):
        kind = m.lastindex                  # None for a comment, which is not a token at all
        if depth >= 2:
            # Inside a brush: follow map_entity_t::parse_brush() / parse_brush_face() structure
            # (common/mapfile.cc) so '{' / '}' (quoted or unquoted) are structural only at brush
            # header and between-face positions -- never in a face's texture-name slot, where
            # qbsp accepts them as ordinary texture names. Bare face-data tokens (plane coords,
            # texdef numbers) are counted down without extracting match strings.
            if kind is None:
                if bstate == 5:             # a comment ends the line, terminating optional Q2 ints
                    bstate = 2
                continue
            if bstate == 3:                 # skipping fixed face tokens (planes + tex, or texdef)
                fskip -= 1
                if fskip == 0:
                    bstate = after_skip
                    if bstate == 5:
                        ext_left, prev_end = 3, m.end()
                continue
            if bstate == 4:                 # first token after texture in quaked: '[' -> Valve 220
                if (kind == 3 and txt[m.start():m.end()] == '[') or (kind == 1 and m.group(1) == '['):
                    fskip = 14
                else:
                    fskip = 4
                bstate, after_skip = 3, 5
                continue
            if bstate == 5:                 # up to 3 optional same-line Q2 extended-texinfo ints
                if ext_left > 0 and '\n' not in txt[prev_end:m.start()]:
                    ext_left -= 1
                    prev_end = m.end()
                    continue
                bstate = 2                  # face finished; handle this token as structural
            if bstate == 2:                 # between faces: '}' closes block, else '(' starts face
                if kind == BRACE or (kind == 1 and m.group(1) in ('{', '}')):
                    if m.group(kind) == '}':
                        depth -= 1
                        if depth == 1:
                            brs.append((bstart, m.end()) if spans else txt[bstart:m.end()])
                        else:
                            bstate = 6
                        continue
                bstate, fskip, after_skip = (3, 27, 5) if bp else (3, 15, 4)
                continue
            tok = m.group(kind)
            if bstate == 0:                 # brush header right after opening '{'
                if tok == '}':
                    depth = 1
                    brs.append((bstart, m.end()) if spans else txt[bstart:m.end()])
                elif tok == '{':
                    depth, bp, bstate = 3, True, 2
                elif tok == 'brushDef':
                    bstate = 1
                else:
                    bp, bstate, fskip, after_skip = False, 3, 15, 4
            elif bstate == 1:               # after 'brushDef', expecting inner '{'
                if tok == '{':
                    depth, bp, bstate = 3, True, 2
                else:
                    bstate = 2
            elif bstate == 6:               # after inner '}' of brushDef, expecting outer '}'
                if tok == '}':
                    depth = 1
                    brs.append((bstart, m.end()) if spans else txt[bstart:m.end()])
            continue
        if kind is None:
            continue
        tok = m.group(kind)
        if key is not None:
            # a value slot takes any token at all, '{' and '}' included: they are only structural
            # where map_entity_t::parse() looks at them, which is the key slot
            if '\n' in txt[key_end:m.start()]:
                refused = True          # PARSE_SAMELINE: qbsp refuses this map, so stop reading
            else:
                properties[key.strip(KEY_WS)] = tok
                if key.strip(KEY_WS) == 'classname':
                    cls = tok
            key = None
        elif tok == '{':
            if depth == 0:
                brs, cls, refused = [], None, False
                properties = {}
            else:
                bstart, bstate, bp = m.start(), 0, False  # a '{' in an entity's key slot opens a brush
            depth += 1
        elif tok == '}':
            if depth == 1:
                yield (brs, cls, dict(properties)) if with_keys else (brs, cls)
            depth = max(depth - 1, 0)
        elif depth == 1 and not refused:
            key, key_end = tok, m.end()


def _strip_brush_comments(br):
    """Strip '//' and ';' comments inside a brush block using TOKEN_RE so parse_token()'s exact
    comment / quoted-token / bare-token precedence holds (preserving newlines, mid-token '//',
    quoted strings containing '//', and double quotes embedded in bare tokens like wall"mark)."""
    if '//' not in br and ';' not in br:
        return br
    return TOKEN_RE.sub(lambda m: '' if m.lastindex is None else m.group(0), br)


def _parse_face_tex_and_ext(tail):
    """Extract `(texture_name, ext_info)` from a face line after its 3rd plane point.

    `ext_info` is `(contents, flags, value)` when Q2 trailing integer tokens are present after
    the texture definition (Valve 220, QuakeEd, or brush primitives), else `None`.
    """
    bm = BP_MAT_RE.match(tail)
    is_bp = bm is not None
    if is_bp:
        tail = tail[bm.end():]
    tm = next((m for m in TOKEN_RE.finditer(tail) if m.lastindex is not None), None)
    if tm is None:
        return '', None
    tex = tm.group(tm.lastindex)
    rest = tail[tm.end():]
    if is_bp:
        extra_str = rest
    elif rest.lstrip().startswith('['):
        vm = VALVE_TEXDEF_RE.match(rest)
        extra_str = vm.group(1) if vm else ''
    else:
        qm = QUAKED_TEXDEF_RE.match(rest)
        extra_str = qm.group(1) if qm else ''
    toks = extra_str.split()
    if not toks:
        return tex, None
    try:
        c = int(toks[0])
        f = int(toks[1]) if len(toks) > 1 else 0
        v = int(toks[2]) if len(toks) > 2 else 0
    except ValueError:
        return tex, None
    return tex, (c, f, v)


def parse_brush(br, *, with_ext=False):
    """Return (aabb_lo, aabb_hi, (N, D), is_aabb, geom_key, face_textures, no_normal_faces) for one
    brush block as entities() yields it -- braces included -- or None if degenerate. When
    `with_ext=True`, appends `face_exts` (`[(contents, flags, value) | None, ...]`) as an 8th item.
    Comments ('//' and ';') are stripped first so a commented-out face line cannot masquerade as a
    face; any remaining line with fewer than three plane points (braces, 'brushDef' header, blank
    lines) is ignored. Quake .map face winding: (p3 - p1) x (p2 - p1) points OUTWARD, so inside is
    n.x <= d.

    Face textures come back in file order, and only for the faces qbsp itself keeps. A face whose
    three plane points give no normal is dropped by ParseBrushFace() (qbsp/map.cc) before it is
    appended to brush.faces, so neither MapBrush_IsHint() nor Brush_GetContents() can see its
    texture: measured, a degenerate '*lava' face in slot 1 ahead of six wall faces compiles solid,
    and a degenerate 'hint' face in slot 1 does not drop the brush. Recording its texture anyway
    would let a face qbsp discarded decide the brush's contents, in either direction."""
    planes, texes, exts, no_normal = [], [], [], 0
    for line in _strip_brush_comments(br).split('\n'):
        pts = list(PT_RE.finditer(line))
        if len(pts) < 3:
            continue
        p1, p2, p3 = (np.array([float(v) for v in pts[k].groups()]) for k in range(3))
        n = np.cross(p3 - p1, p2 - p1)
        ln = np.linalg.norm(n)
        if ln < 1e-9:
            no_normal += 1
            continue
        n /= ln
        planes.append((n, float(np.dot(n, p1))))
        # the texture name is the first token after the third ( x y z ) plane point in standard
        # and Valve 220 faces, or after the ( ( ... ) ( ... ) ) matrix in brush-primitives faces
        tex, ext = _parse_face_tex_and_ext(line[pts[2].end():])
        texes.append(tex)
        if with_ext:
            exts.append(ext)
    if len(planes) < 4:
        return None
    N = np.array([p[0] for p in planes])
    D = np.array([p[1] for p in planes])
    # Canonical geometry key (independent of textures/ordering) for exact common-brush prefiltering
    gkey = tuple(sorted(
        (round(float(n[0]) + 0.0, 6), round(float(n[1]) + 0.0, 6), round(float(n[2]) + 0.0, 6), round(float(d) + 0.0, 4))
        for n, d in planes
    ))
    tail_items = (texes, no_normal, exts) if with_ext else (texes, no_normal)
    # Fast path: pure axis-aligned 6-face box
    if len(planes) == 6 and np.all(np.max(np.abs(N), axis=1) > 1.0 - 1e-6):
        lo, hi = [None, None, None], [None, None, None]
        for n, d in planes:
            ax = int(np.argmax(np.abs(n)))
            if n[ax] < 0:
                lo[ax] = -d
            else:
                hi[ax] = d
        if all(v is not None for v in lo + hi):
            lo_a, hi_a = np.array(lo), np.array(hi)
            if np.all(hi_a > lo_a + 1e-6):
                return (lo_a, hi_a, (N, D), True, gkey, *tail_items)
            return None
    # General convex brush: exact bounding box from feasible plane-triple intersections
    verts = []
    m = len(planes)
    for i, j, k in itertools.combinations(range(m), 3):
        M = N[[i, j, k]]
        if abs(np.linalg.det(M)) < 1e-6:
            continue
        v = np.linalg.solve(M, D[[i, j, k]])
        if np.all(N @ v <= D + 1e-3):
            verts.append(v)
    if len(verts) < 4:
        return None
    V = np.array(verts)
    lo_a, hi_a = V.min(0), V.max(0)
    if np.any(hi_a <= lo_a + 1e-6):
        return None
    return (lo_a, hi_a, (N, D), False, gkey, *tail_items)


_Q2_EXCLUSIVE_CLASSNAMES = frozenset({
    'misc_teleporter', 'misc_teleporter_dest', 'func_areaportal',
    'func_door_rotating', 'func_rotating', 'func_water', 'func_conveyor',
    'func_explosive', 'func_object', 'func_killbox', 'func_timer', 'func_clock',
    'target_speaker', 'item_armor_body', 'item_armor_combat', 'item_armor_jacket',
    'item_armor_shard', 'item_health_small', 'item_health_large', 'item_health_mega',
    'weapon_railgun', 'weapon_bfg', 'weapon_hyperblaster', 'weapon_chaingun',
    'weapon_machinegun', 'weapon_blaster',
    'turret_breach', 'turret_base', 'turret_driver',
})


def detect_map_game(txt):
    """Detect `'q2'` vs `'q1'` from `.map` entity keys, classnames, and face formats."""
    has_wad = False
    has_q2_classname = False
    has_q2_tex_path = False
    for brs, found, props in entities(txt, with_keys=True):
        cls = (found or '').lower()
        if cls == 'worldspawn' and props.get('wad'):
            has_wad = True
        if cls in _Q2_EXCLUSIVE_CLASSNAMES or cls.startswith('key_'):
            has_q2_classname = True
        for br in brs:
            for line in _strip_brush_comments(br).split('\n'):
                pts = list(PT_RE.finditer(line))
                if len(pts) < 3:
                    continue
                tex, ext = _parse_face_tex_and_ext(line[pts[2].end():])
                if ext is not None:
                    return 'q2'
                if _Q2_PATH_TEX_RE.match(tex):
                    has_q2_tex_path = True
    if has_wad:
        return 'q1'
    if has_q2_classname or has_q2_tex_path:
        return 'q2'
    return 'q1'


_BSP_MAGICS = (b'\x1d\x00\x00\x00', b'BSP2', b'2PSB', b'IBSP', b'QBSP')


def _read_map_text(path):
    """Read a UTF-8 `.map` source file, refusing compiled `.bsp` or binary inputs cleanly."""
    p = pathlib.Path(path)
    if p.suffix.lower() == '.bsp':
        raise ValueError(f'{path}: collide_cmp.py compares .map source files, not compiled .bsp files')
    raw = p.read_bytes()
    if raw[:4] in _BSP_MAGICS:
        raise ValueError(
            f'{path}: compiled BSP binary detected; collide_cmp.py compares .map source files, '
            f'not compiled .bsp files'
        )
    if b'\x00' in raw:
        raise ValueError(
            f'{path}: binary file detected; collide_cmp.py compares .map source files, '
            f'not compiled .bsp files'
        )
    try:
        txt = raw.decode('utf-8')
    except UnicodeDecodeError as exc:
        raise ValueError(
            f'{path}: non-UTF-8/binary file; collide_cmp.py compares .map source files, '
            f'not compiled .bsp files'
        ) from exc
    return txt.replace('\r\n', '\n').replace('\r', '\n')


def brushes(path, *, game='q1', search_paths=None):
    """Brushes per content class, with a stderr note accounting for every one ignored.

    A brush entity's classname decides which of qbsp's content types still reach collision from
    inside it (`WORLD_ENTITY_TYPES` for Q1, `WORLD_ENTITY_TYPES_Q2` for Q2); its faces decide
    which type(s) the brush is (`brush_contents` for Q1, `q2_brush_info` for Q2). A brush counts
    only if its entity keeps its type.

    The note is what keeps this blind spot from coming back: a classname or texture flavour these
    rules do not know about is reported by name instead of vanishing from the comparison. Which
    is also why the brushes come from entities()' token walk rather than a second scan of the
    entity text -- a brush a pattern does not recognise is not ignored for a reason, it is simply
    absent, and there is nothing left to name in a note."""
    out = {k: [] for k, _, _, _ in CLASSES}
    skipped, mixed, no_normal = 0, 0, 0
    no_collision, submodel, no_contents = Counter(), Counter(), Counter()
    txt = _read_map_text(path)
    resolved_game = detect_map_game(txt) if game == 'auto' else q2tex.resolve_game_mode(game)
    is_q2 = resolved_game == 'q2'
    entity_table = WORLD_ENTITY_TYPES_Q2 if is_q2 else WORLD_ENTITY_TYPES
    q2_paths = (
        default_q2_search_paths(path, search_paths or ())
        if is_q2
        else ()
    )
    meta_cache = {} if is_q2 else None
    for brs, found in entities(txt):
        cls = found or '(no classname)'
        kept = entity_table.get(cls.lower())
        if kept is None:
            if brs:                    # lights, spawns and items have no brushes: nothing ignored
                submodel[cls] += len(brs)
            continue
        p_kept, h0_kept = kept
        for br in brs:
            pb = parse_brush(br, with_ext=is_q2)
            if pb is None:
                # a block holding no face at all is not a brush and is not worth a warning:
                # parse_brush() (common/mapfile.cc) pushes one only `if (brush.faces.size())`,
                # so qbsp drops '{ }' without comment. Measured: a sealed room plus a wall cube
                # plus an empty brush block compiles to the same clipnode count as without it.
                skipped += PT_RE.search(_strip_brush_comments(br)) is not None
                continue
            if is_q2:
                *geom, texes, dropped, exts = pb
                no_normal += dropped
                base, has_sky, all_sky, is_mixed, dropped_reason = q2_brush_info(
                    texes, exts, search_paths=q2_paths, meta_cache=meta_cache,
                )
                mixed += is_mixed
                if dropped_reason is not None:
                    no_contents[dropped_reason] += 1
                    continue
                if cls.lower() == 'func_areaportal':
                    no_collision[cls] += 1
                    continue
                types = _q2_contents_types(base)
                if not types:
                    no_contents[_q2_ignored_content_label(base)] += 1
                    continue
                g = tuple(geom)
                added = False
                if types & p_kept:
                    out['solid'].append(g)
                    added = True
                h0_active = types & h0_kept
                blocks_shot = bool(h0_active & {'solid', 'window'})
                if blocks_shot:
                    if has_sky:
                        out['sky'].append(g)
                        added = True
                    if not all_sky:
                        out['proj'].append(g)
                        added = True
                for liq in LIQUIDS:
                    if liq in h0_active:
                        out[liq].append(g)
                        added = True
                if 'ladder' in h0_active:
                    out['ladder'].append(g)
                    added = True
                if not added:
                    no_collision[cls] += 1
            else:
                *geom, texes, dropped = pb
                no_normal += dropped
                typ, is_mixed = brush_contents(texes)
                mixed += is_mixed
                if typ not in TRACKED_TYPES:   # 'hint'/'origin' -- or a type no class covers yet
                    # name the face that decided it, not texes[0]: a hint face in slot 3 drops the
                    # brush, and reporting the slot-1 wall texture there would be actively misleading
                    no_contents[next((t.lower() for t in texes if face_class(t) == typ), typ)] += 1
                    continue
                g = tuple(geom)
                added = False
                if typ in p_kept:
                    out['solid'].append(g)
                    added = True
                if typ in h0_kept:
                    h0_cls = 'proj' if typ == 'solid' else typ
                    if h0_cls in out:
                        out[h0_cls].append(g)
                        added = True
                if not added:
                    no_collision[cls] += 1   # e.g. solid in func_detail_illusionary: mist, in no hull
    if skipped:
        print(f'WARNING: {path}: skipped {skipped} degenerate/unbounded brush(es)', file=sys.stderr)
    if no_normal:
        print(f'WARNING: {path}: {no_normal} face(s) have three plane points with no normal; qbsp '
              f'drops them before reading their texture ("Brush plane with no normal"), so they '
              f'decide nothing here either -- but a generator emitting one is a bug',
              file=sys.stderr)
    if mixed:
        if is_q2:
            print(f'WARNING: {path}: {mixed} brush(es) mix Q2 face content types (e.g. SOLID with '
                  f'MIST, PLAYERCLIP, or WATER); qbsp takes the first non-empty face in file order '
                  f'and warns -- check face ints and .wal_json sidecars',
                  file=sys.stderr)
        else:
            print(f'WARNING: {path}: {mixed} brush(es) mix face content types (e.g. one "*", "clip" or '
                  f'"sky*" face among five ordinary solid ones); qbsp takes the first face in file '
                  f'order and warns -- check the texture theme slots, this is usually a mistake',
                  file=sys.stderr)
    for tally, why in ((no_collision, 'whose entity drops them from every collision hull'),
                       (submodel, 'in submodel entities (own collision hull, solidity set at runtime)'),
                       (no_contents, 'whose face contents/textures give them no collision contents')):
        if tally:
            named = ', '.join(f'{c} x{n}' for c, n in sorted(tally.items(), key=lambda kv: (-kv[1], kv[0])))
            print(f'note: {path}: ignored {sum(tally.values())} brush(es) {why}: {named}',
                  file=sys.stderr)
    return out


RUNTIME_ENTITY_CLASSES = frozenset({
    'func_plat', 'func_door', 'func_door_secret', 'func_button',
    'func_train', 'func_wall', 'func_bossgate', 'func_episodegate',
    'info_teleport_destination', 'path_corner',
    'item_key1', 'item_key2', 'item_sigil',
})
RUNTIME_ENTITY_PREFIXES = ('trigger_', 'monster_')

# Quake 2 runtime movers, portals, teleporters, turrets, triggers, keys, and monsters
# (`id-Software/Quake-2` `game/g_spawn.c`, `ctf/g_spawn.c`, and 2023 re-release CTF).
RUNTIME_ENTITY_CLASSES_Q2 = frozenset({
    'func_plat', 'func_plat2', 'func_door', 'func_door_secret', 'func_door_rotating',
    'func_button', 'func_train', 'func_rotating', 'func_wall', 'func_water',
    'func_conveyor', 'func_explosive', 'func_object', 'func_killbox',
    'func_timer', 'func_clock', 'func_areaportal',
    'turret_breach', 'turret_base', 'turret_driver',
    'misc_teleporter', 'misc_teleporter_dest',
    'info_teleport_destination', 'info_ctf_teleport_destination',
    'path_corner', 'point_combat',
    'target_changelevel', 'target_laser', 'target_blaster', 'target_spawner',
})
RUNTIME_ENTITY_PREFIXES_Q2 = ('trigger_', 'monster_', 'key_')


def _is_runtime_entity(classname, game='q1'):
    if game == 'q2':
        return classname in RUNTIME_ENTITY_CLASSES_Q2 or classname.startswith(RUNTIME_ENTITY_PREFIXES_Q2)
    return classname in RUNTIME_ENTITY_CLASSES or classname.startswith(RUNTIME_ENTITY_PREFIXES)


def runtime_entities(path, *, game='q1', search_paths=None):
    """Declarative runtime inventory, not a simulation or world-hull collision result.
    Geometry ignores ordinary retexturing but preserves qbsp content class. Entity keys retain
    target wiring, timing, sound, skill spawnflags, and activation.
    """
    records = Counter()
    txt = _read_map_text(path)
    resolved_game = detect_map_game(txt) if game == 'auto' else q2tex.resolve_game_mode(game)
    is_q2 = resolved_game == 'q2'
    q2_paths = default_q2_search_paths(path, search_paths or ()) if is_q2 else ()
    meta_cache = {} if is_q2 else None
    for blocks, classname, properties in entities(txt, with_keys=True):
        classname = (classname or '').lower()
        if not _is_runtime_entity(classname, game=resolved_game):
            continue
        geometry = []
        for block in blocks:
            parsed = parse_brush(block, with_ext=is_q2)
            if parsed is None:
                geometry.append(('unparsed', block))
            elif is_q2:
                base, has_sky, _all_sky, _mixed, dropped = q2_brush_info(
                    parsed[5], parsed[7], search_paths=q2_paths, meta_cache=meta_cache,
                )
                geometry.append((parsed[4], dropped if dropped else (base, has_sky)))
            else:
                geometry.append((parsed[4], brush_contents(parsed[5])[0]))
        keys = tuple(sorted((key, value) for key, value in properties.items() if key != 'classname' and not key.startswith('_')))
        records[(classname, keys, tuple(sorted(geometry, key=repr)))] += 1
    return records


def report_runtime(before, after, *, game='q1', search_paths=None):
    """Always surface excluded runtime mechanics and any changed source declarations."""
    first = runtime_entities(before, game=game, search_paths=search_paths)
    second = runtime_entities(after, game=game, search_paths=search_paths)
    if not first and not second:
        return
    for label, records in (('before', first), ('after', second)):
        counts = Counter()
        for record, count in records.items():
            counts[record[0]] += count
        summary = ', '.join(f'{name} x{count}' for name, count in sorted(counts.items())) or 'none'
        print(f'RUNTIME {label}: {summary}')
    print('RUNTIME EXCLUDED from static collision result: mover/trigger timing, activation and swept hulls require engine testing')
    removed, added = first - second, second - first
    if removed or added:
        print(f'RUNTIME DECLARATIONS CHANGED: +{sum(added.values())}/-{sum(removed.values())}; static hull equality is not whole-map equivalence')
        added_classes, removed_classes = Counter(), Counter()
        for record, count in added.items():
            added_classes[record[0]] += count
        for record, count in removed.items():
            removed_classes[record[0]] += count
        print('RUNTIME CHANGES BY CLASS: ' + ', '.join(
            f'{name} +{added_classes[name]}/-{removed_classes[name]}'
            for name in sorted(added_classes.keys() | removed_classes.keys())))
    else:
        print('RUNTIME DECLARATIONS identical (not proof of runtime collision safety)')


def _box_vol(lo, hi):
    return (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2])


def merge_boxes(boxes, tol=1e-6, max_area=None, max_bloat=1.5):
    """Merge overlapping/touching AABBs when doing so does not substantially inflate volume.

    Each component tracks its non-compounding original input volume (orig_vol). Two boxes merge
    when one contains the other, or when their enclosing box has volume <= max_bloat * (orig_a +
    orig_b) (and, when max_area is set, XY slice area <= max_area). Containments, coplanar split
    walls, and slightly staggered adjacent brushes collapse cleanly into compact ROIs, while
    L-shaped / corner-overlapping boxes stay separate instead of inflating across empty space.
    Any remaining overlaps between ROIs are masked out on the integer voxel lattice in compare()."""
    comps = []  # (lo, hi, orig_vol)
    for blo, bhi in boxes:
        # Unwrap NumPy scalars to native Python numbers so inner-loop comparisons stay fast.
        mlo = [v.item() if hasattr(v, 'item') else v for v in blo]
        mhi = [v.item() if hasattr(v, 'item') else v for v in bhi]
        morig = _box_vol(mlo, mhi)
        while True:
            keep, grew = [], False
            mvol = _box_vol(mlo, mhi)
            for clo, chi, corig in comps:
                if (chi[0] >= mlo[0] - tol and chi[1] >= mlo[1] - tol and chi[2] >= mlo[2] - tol and
                        clo[0] <= mhi[0] + tol and clo[1] <= mhi[1] + tol and clo[2] <= mhi[2] + tol):
                    ulo = [min(mlo[0], clo[0]), min(mlo[1], clo[1]), min(mlo[2], clo[2])]
                    uhi = [max(mhi[0], chi[0]), max(mhi[1], chi[1]), max(mhi[2], chi[2])]
                    uvol = _box_vol(ulo, uhi)
                    uarea = (uhi[0] - ulo[0]) * (uhi[1] - ulo[1])
                    cvol = _box_vol(clo, chi)
                    contained = uvol <= max(mvol, cvol) * (1.0 + 1e-9)
                    if ((contained or uvol <= max_bloat * (morig + corig) * (1.0 + 1e-9)) and
                            (max_area is None or uarea <= max_area)):
                        mlo, mhi, mvol = ulo, uhi, uvol
                        morig = max(morig, corig) if contained else (morig + corig)
                        grew = True
                        continue
                keep.append((clo, chi, corig))
            comps = keep
            if not grew:
                break
        comps.append((mlo, mhi, morig))
    return [(lo, hi) for lo, hi, _ in comps]


def roi_grid(comps, s):
    snapped = []
    for roi_lo, roi_hi in comps:
        ilo = [math.floor(float(v) / s) for v in roi_lo]
        ihi = [max(lo_i + 1, math.ceil(float(v) / s)) for lo_i, v in zip(ilo, roi_hi)]
        snapped.append((ilo, ihi))
    specs, total, max_sl = [], 0, 0
    for ilo, ihi in merge_boxes(snapped, tol=0, max_area=MAX_SLICE, max_bloat=1.0):
        nx, ny, nz = ihi[0] - ilo[0], ihi[1] - ilo[1], ihi[2] - ilo[2]
        sl = nx * ny
        max_sl = max(max_sl, sl)
        total += sl * nz
        specs.append((ilo, ihi,
                      np.array([ilo[0] * s, ilo[1] * s, ilo[2] * s]),
                      np.array([ihi[0] * s, ihi[1] * s, ihi[2] * s]),
                      nx, ny, nz))
    return specs, total, max_sl


def _finite_number(val, ctx):
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f'{ctx}: expected finite number, got {val!r}')
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f'{ctx}: expected finite number, got {val!r}')
    return fval


def _parse_vec3(raw, ctx):
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise ValueError(f'{ctx}: expected 3-element [x, y, z] coordinate list')
    return tuple(_finite_number(v, f'{ctx}[{idx}]') for idx, v in enumerate(raw))


def _parse_aabb(raw, ctx):
    if isinstance(raw, (list, tuple)):
        if len(raw) == 6 and not any(isinstance(v, (list, tuple)) for v in raw):
            nums = [_finite_number(v, f'{ctx}[{idx}]') for idx, v in enumerate(raw)]
            lo, hi = tuple(nums[:3]), tuple(nums[3:])
        elif len(raw) == 2:
            lo = _parse_vec3(raw[0], f'{ctx}[0]')
            hi = _parse_vec3(raw[1], f'{ctx}[1]')
        else:
            raise ValueError(f'{ctx}: expected [x0, y0, z0, x1, y1, z1] or [[x0, y0, z0], [x1, y1, z1]]')
    else:
        raise ValueError(f'{ctx}: expected AABB list')
    for axis, a, b in zip(('x', 'y', 'z'), lo, hi):
        if not (a < b):
            raise ValueError(f'{ctx}: min {axis} ({a:g}) must be strictly less than max {axis} ({b:g})')
    return lo, hi


def _parse_declared_classes(raw, ctx):
    if raw is None:
        return None
    if not isinstance(raw, list) or not raw:
        raise ValueError(f'{ctx}.classes: expected non-empty list of class names')
    parsed = set()
    for idx, item in enumerate(raw):
        if not isinstance(item, str) or item not in CLASS_NAMES:
            valid = ', '.join(k for k, *_ in CLASSES)
            raise ValueError(f'{ctx}.classes[{idx}]: unknown class {item!r} (expected one of: {valid})')
        parsed.add(item)
    return frozenset(parsed)


_DECLARED_GEOM_KEYS = frozenset(('box', 'aabb', 'min', 'max', 'lo', 'hi'))
_DECLARED_OPT_KEYS = frozenset(('classes', 'note', 'reason', 'description'))


def _parse_declared_entry(name, spec, ctx, *, from_list=False):
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f'{ctx}: box name must be a non-empty string')
    classes = None
    if isinstance(spec, dict):
        allowed = _DECLARED_GEOM_KEYS | _DECLARED_OPT_KEYS | ({'name'} if from_list else set())
        unknown = sorted(set(spec.keys()) - allowed)
        if unknown:
            raise ValueError(f'{ctx}: unknown key(s): {", ".join(repr(k) for k in unknown)}')
        forms = [
            ('box', 'box' in spec),
            ('aabb', 'aabb' in spec),
            ('min/max', 'min' in spec or 'max' in spec),
            ('lo/hi', 'lo' in spec or 'hi' in spec),
        ]
        active = [label for label, present in forms if present]
        if len(active) > 1:
            raise ValueError(f'{ctx}: ambiguous box bounds (mixed {", ".join(active)})')
        if 'box' in spec:
            lo, hi = _parse_aabb(spec['box'], f'{ctx}.box')
        elif 'aabb' in spec:
            lo, hi = _parse_aabb(spec['aabb'], f'{ctx}.aabb')
        elif 'min' in spec and 'max' in spec:
            lo = _parse_vec3(spec['min'], f'{ctx}.min')
            hi = _parse_vec3(spec['max'], f'{ctx}.max')
            for axis, a, b in zip(('x', 'y', 'z'), lo, hi):
                if not (a < b):
                    raise ValueError(f'{ctx}: min {axis} ({a:g}) must be strictly less than max {axis} ({b:g})')
        elif 'lo' in spec and 'hi' in spec:
            lo = _parse_vec3(spec['lo'], f'{ctx}.lo')
            hi = _parse_vec3(spec['hi'], f'{ctx}.hi')
            for axis, a, b in zip(('x', 'y', 'z'), lo, hi):
                if not (a < b):
                    raise ValueError(f'{ctx}: lo {axis} ({a:g}) must be strictly less than hi {axis} ({b:g})')
        else:
            raise ValueError(f'{ctx}: expected "box"/"aabb" or "min"+"max" ("lo"+"hi") keys')
        if 'classes' in spec:
            classes = _parse_declared_classes(spec['classes'], ctx)
    else:
        lo, hi = _parse_aabb(spec, ctx)
    return {'name': name, 'lo': lo, 'hi': hi, 'classes': classes}


def load_declared(path):
    """Load and validate named AABB change boxes from a `--declared changes.json` file."""
    p = pathlib.Path(path)
    try:
        raw_text = p.read_text(encoding='utf-8-sig')
    except OSError as exc:
        raise OSError(f'cannot read declared file {path}: {exc}') from exc
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f'{path}: invalid JSON: {exc}') from exc
    boxes = []
    if isinstance(data, dict):
        for name, spec in data.items():
            boxes.append(_parse_declared_entry(name, spec, f'{path}[{name!r}]', from_list=False))
    elif isinstance(data, list):
        seen = set()
        for idx, item in enumerate(data):
            ctx = f'{path}[{idx}]'
            if not isinstance(item, dict):
                raise ValueError(f'{ctx}: expected object with "name" and box bounds')
            if 'name' not in item:
                raise ValueError(f'{ctx}: missing required "name" field')
            entry = _parse_declared_entry(item['name'], item, ctx, from_list=True)
            if entry['name'] in seen:
                raise ValueError(f'{ctx}: duplicate declared box name {entry["name"]!r}')
            seen.add(entry['name'])
            boxes.append(entry)
    else:
        raise ValueError(f'{path}: expected JSON object mapping name -> box or list of named box objects')
    return boxes


def _filter_declared_for_class(declared, kind):
    return [box for box in declared if box['classes'] is None or kind in box['classes']]


def _subtract_aabb(piece, box, tol=1e-4):
    """Subtract axis-aligned `box` from axis-aligned `piece`, returning remainder sub-boxes."""
    plo, phi = piece
    blo, bhi = box
    if (phi[0] <= blo[0] + tol or bhi[0] <= plo[0] + tol or
            phi[1] <= blo[1] + tol or bhi[1] <= plo[1] + tol or
            phi[2] <= blo[2] + tol or bhi[2] <= plo[2] + tol):
        return [piece]
    ix0, ix1 = max(plo[0], blo[0]), min(phi[0], bhi[0])
    iy0, iy1 = max(plo[1], blo[1]), min(phi[1], bhi[1])
    iz0, iz1 = max(plo[2], blo[2]), min(phi[2], bhi[2])
    out = []
    if plo[0] < ix0 - tol:
        out.append(((plo[0], plo[1], plo[2]), (ix0, phi[1], phi[2])))
    if ix1 < phi[0] - tol:
        out.append(((ix1, plo[1], plo[2]), (phi[0], phi[1], phi[2])))
    if plo[1] < iy0 - tol:
        out.append(((ix0, plo[1], plo[2]), (ix1, iy0, phi[2])))
    if iy1 < phi[1] - tol:
        out.append(((ix0, iy1, plo[2]), (ix1, phi[1], phi[2])))
    if plo[2] < iz0 - tol:
        out.append(((ix0, iy0, plo[2]), (ix1, iy1, iz0)))
    if iz1 < phi[2] - tol:
        out.append(((ix0, iy0, iz1), (ix1, iy1, phi[2])))
    return out


def _piece_intersects_brush(piece, brush, tol=1e-4):
    """True unless a single half-space plane of convex `brush` separates it from `piece`."""
    if brush[3]:
        return True
    plo, phi = piece
    N, D = brush[2]
    for n, d in zip(N, D):
        vmin = (
            float(n[0]) * (plo[0] if n[0] > 0 else phi[0])
            + float(n[1]) * (plo[1] if n[1] > 0 else phi[1])
            + float(n[2]) * (plo[2] if n[2] > 0 else phi[2])
        )
        if vmin > float(d) + tol:
            return False
    return True


def _piece_min_undeclared_thickness(piece, brush_aabb, overlapping_boxes, step, *, floor):
    """Return the thinnest un-widenable axis span in `[floor, step)` for remainder `piece`, or
    `None` if `piece` can be widened to at least `step` on every thin axis while staying inside
    `brush_aabb` and disjoint from every box in `overlapping_boxes`.

    This avoids false exit-2 refusals when an oversized declared box nicks the edge of a large
    differing brush: `_subtract_aabb()` splits off an artificial thin strip along one cut axis,
    but that strip sits inside a much wider undeclared region of the same brush.
    """
    blo, bhi = brush_aabb
    wlo = [piece[0][0], piece[0][1], piece[0][2]]
    whi = [piece[1][0], piece[1][1], piece[1][2]]
    thin_axes = [k for k in range(3) if whi[k] - wlo[k] < step - 1e-6]
    if not thin_axes:
        return None
    # Try widening thin axes (and if >1 axis is thin, check permutations so one axis's arbitrary
    # order doesn't block a valid step-wide box in the other order).
    best_min_thin = None
    for order in itertools.permutations(thin_axes):
        tlo, thi = list(wlo), list(whi)
        min_thin = None
        for k in order:
            if thi[k] - tlo[k] >= step - 1e-6:
                continue
            avail_lo, avail_hi = blo[k], bhi[k]
            o1, o2 = (1, 2) if k == 0 else ((0, 2) if k == 1 else (0, 1))
            for dlo, dhi in overlapping_boxes:
                if (thi[o1] <= dlo[o1] + 1e-4 or dhi[o1] <= tlo[o1] + 1e-4 or
                        thi[o2] <= dlo[o2] + 1e-4 or dhi[o2] <= tlo[o2] + 1e-4):
                    continue
                if dhi[k] <= tlo[k] + 1e-4:
                    avail_lo = max(avail_lo, dhi[k])
                elif dlo[k] >= thi[k] - 1e-4:
                    avail_hi = min(avail_hi, dlo[k])
                else:
                    avail_lo = avail_hi = tlo[k]
                    break
            span = avail_hi - avail_lo
            if span >= step - 1e-6:
                new_lo = max(avail_lo, min(tlo[k], avail_hi - step))
                tlo[k] = new_lo
                thi[k] = min(avail_hi, new_lo + step)
            elif span >= floor:
                if min_thin is None or span < min_thin:
                    min_thin = span
        if min_thin is None:
            return None
        if best_min_thin is None or min_thin < best_min_thin:
            best_min_thin = min_thin
    return best_min_thin


def _undeclared_unresolved_gap(diff_brushes, class_boxes, step, *, min_delta=MIN_PLANE_GAP):
    """Return `(gap, rem_comps)` if differing geometry outside `class_boxes` has features
    strictly thinner than `step` (so `--declared` cannot certify 0 undeclared diffs), else
    `(None, rem_comps)`.

    1. Differing brushes fully covered by the union of `class_boxes` are skipped (they cannot
       create an undeclared diff).
    2. Remaining brushes are checked with `_min_parallel_plane_gap()`; a gap `< step` cannot be
       certified at `step` (`<`, not `<=`, so e.g. 8u features at step 8 still pass). For non-AABB
       (angled/wedge) remaining brushes that may lack close parallel planes, their smallest AABB
       extent is also treated as a feature thickness.
    3. Any remaining brush overlapping a declared box whose remainder piece outside the declared
       boxes cannot be widened to `step` along its thin axis (staying inside the brush and
       outside every declared box) also triggers refusal (catching e.g. a 19u plinth protruding
       3u past a 16u declared box without falsely refusing slightly oversized declared boxes).
    """
    remaining = []
    min_local_thin = None
    floor = min_delta - 1e-9
    for brush in diff_brushes:
        blo = (float(brush[0][0]), float(brush[0][1]), float(brush[0][2]))
        bhi = (float(brush[1][0]), float(brush[1][1]), float(brush[1][2]))
        pieces = [(blo, bhi)]
        overlapping_boxes = []
        for box in class_boxes:
            dlo, dhi = box['lo'], box['hi']
            if (bhi[0] <= dlo[0] + 1e-4 or dhi[0] <= blo[0] + 1e-4 or
                    bhi[1] <= dlo[1] + 1e-4 or dhi[1] <= blo[1] + 1e-4 or
                    bhi[2] <= dlo[2] + 1e-4 or dhi[2] <= blo[2] + 1e-4):
                continue
            overlapping_boxes.append((dlo, dhi))
            next_pieces = []
            for piece in pieces:
                next_pieces.extend(_subtract_aabb(piece, (dlo, dhi)))
            pieces = next_pieces
            if not pieces:
                break
        if pieces and not brush[3]:
            pieces = [p for p in pieces if _piece_intersects_brush(p, brush)]
        if not pieces:
            continue
        remaining.append(brush)
        if not brush[3]:
            aabb_thin = min(bhi[0] - blo[0], bhi[1] - blo[1], bhi[2] - blo[2])
            if aabb_thin >= floor and (min_local_thin is None or aabb_thin < min_local_thin):
                min_local_thin = aabb_thin
        if overlapping_boxes:
            for piece in pieces:
                thin = _piece_min_undeclared_thickness(
                    piece, (blo, bhi), overlapping_boxes, step, floor=floor,
                )
                if thin is not None and (min_local_thin is None or thin < min_local_thin):
                    min_local_thin = thin
    if not remaining:
        return None, []
    rem_comps = merge_boxes([(b[0], b[1]) for b in remaining])
    rem_gap = _min_parallel_plane_gap(remaining, rem_comps, min_delta=min_delta)
    candidates = [g for g in (rem_gap, min_local_thin) if g is not None]
    if not candidates:
        return None, rem_comps
    finest = min(candidates)
    if finest < step - 1e-6:
        return finest, rem_comps
    return None, rem_comps


def _format_step_recommendation(comps, rec):
    _, rec_voxels, rec_max_slice = roi_grid(comps, rec)
    if rec_max_slice > MAX_SLICE:
        over = f'{rec_max_slice / (1024 ** 2):.1f} MiB/slice, over {MAX_SLICE / (1024 ** 2):.1f} MiB limit'
        return False, over
    if rec_voxels > MAX_TOTAL_VOXELS:
        over = f'{rec_voxels / 1e9:.2f}G voxels, over {MAX_TOTAL_VOXELS / 1e9:g}G limit'
        return False, over
    return True, None


def _floor_step_str(val, sig=6):
    """Format positive `val` with up to `sig` significant digits, rounded down unless `f'{val:.6g}'`
    is already within `1e-7` (keeping clean round steps like `0.575` well inside `_undeclared_unresolved_gap`'s
    `1e-6` tolerance while still preventing upward rounding from re-triggering exit 2)."""
    s = f'{val:.{sig}g}'
    if float(s) <= val + 1e-7:
        return s
    exp = math.floor(math.log10(val)) - (sig - 1)
    scale = 10.0 ** (-exp)
    n = math.floor(val * scale)
    while n > 1 and float(f'{n / scale:.{sig}g}') > val:
        n -= 1
    return f'{n / scale:.{sig}g}'


def _declared_step_advice(comps, ugap):
    """Recommend a step for `--declared` certification: prefer `ugap / 2`, falling back to `ugap`
    itself when `ugap / 2` exceeds the voxel/slice budget (since certification uses strict `<`).
    Suggested values are rounded down so the printed `--step` never exceeds the real gap."""
    half_s = _floor_step_str(ugap / 2.0)
    half_fits, _ = _format_step_recommendation(comps, float(half_s))
    if half_fits:
        return f'rerun with --step {half_s} or extend the declared box'
    gap_s = _floor_step_str(ugap)
    gap_fits, gap_over = _format_step_recommendation(comps, float(gap_s))
    if gap_fits:
        return f'rerun with --step {gap_s} or extend the declared box'
    return f'resolving at --step {gap_s} needs {gap_over}; extend the declared box or compare a narrower pair'


def _min_parallel_plane_gap(diff_brushes, comps, *, min_delta=MIN_PLANE_GAP):
    """Finest parallel-plane gap (>= min_delta) between differing brushes in the same merged ROI
    whose AABBs overlap within the gap along the plane normal.

    Scoping pairs to each merged ROI and checking AABB overlap avoids false positives between
    distant unrelated edits, while the `min_delta` floor ignores sub-rounding micro-deltas from
    2-decimal coordinate rounding on curved/rotated primitives.
    """
    extracted = []
    for blo, bhi, (N, D), _, _ in diff_brushes:
        lo_t = (float(blo[0]), float(blo[1]), float(blo[2]))
        hi_t = (float(bhi[0]), float(bhi[1]), float(bhi[2]))
        planes = []
        for n, d in zip(N, D):
            for c in n:
                if abs(c) > 1e-6:
                    sgn = 1.0 if c > 0 else -1.0
                    break
            else:
                continue
            cn = (
                round(float(n[0] * sgn) + 0.0, 5),
                round(float(n[1] * sgn) + 0.0, 5),
                round(float(n[2] * sgn) + 0.0, 5),
            )
            planes.append((cn, float(d * sgn)))
        extracted.append((lo_t, hi_t, planes))

    min_gap = None
    floor = min_delta - 1e-9
    for rlo, rhi in comps:
        plane_groups = {}
        for lo_t, hi_t, planes in extracted:
            if (hi_t[0] >= rlo[0] - 1e-6 and lo_t[0] <= rhi[0] + 1e-6 and
                    hi_t[1] >= rlo[1] - 1e-6 and lo_t[1] <= rhi[1] + 1e-6 and
                    hi_t[2] >= rlo[2] - 1e-6 and lo_t[2] <= rhi[2] + 1e-6):
                for cn, cd in planes:
                    plane_groups.setdefault(cn, []).append((cd, lo_t, hi_t))
        for cn, items in plane_groups.items():
            if len(items) < 2:
                continue
            items.sort(key=lambda it: it[0])
            ds = [it[0] for it in items]
            ax, ay, az = abs(cn[0]), abs(cn[1]), abs(cn[2])
            n_items = len(items)
            for i in range(n_items):
                di, loi, hii = items[i]
                j = bisect.bisect_left(ds, di + floor)
                while j < n_items:
                    dj, loj, hij = items[j]
                    g = dj - di
                    if min_gap is not None and g >= min_gap:
                        break
                    if g >= floor:
                        mx = g * ax + 1e-6
                        my = g * ay + 1e-6
                        mz = g * az + 1e-6
                        if (hii[0] >= loj[0] - mx and hij[0] >= loi[0] - mx and
                                hii[1] >= loj[1] - my and hij[1] >= loi[1] - my and
                                hii[2] >= loj[2] - mz and hij[2] >= loi[2] - mz):
                            min_gap = g
                            break
                    j += 1
    return min_gap


def compare(A, B, step, kind, label, differs, space, *, declared=None, audit_out=None):
    """Voxel-compare one content class's space between the two maps.
    Returns (differed, status, message, roi_specs) where status is 'exact', 'voxel', 'declared',
    'differ', 'unresolved', or 'unresolved_declared'. Exits 2 if --step cannot be resolved within
    the memory/time budget.

    When `declared` is provided (list of boxes from `load_declared()`), reports added/removed
    voxels per applicable box and marks `differed=False, status='declared'` only when every
    differing voxel falls inside at least one declared box AND no unresolved geometry (`< step`)
    lies outside declared boxes; returns `status='unresolved_declared'` when undeclared geometry
    is too thin for `step` to certify, or `differed=True, status='differ'` when undeclared diffs
    are found.
    """
    class_boxes = _filter_declared_for_class(declared, kind) if declared is not None else None

    def _record_zero_audit(unresolved_gap=None):
        if audit_out is not None and class_boxes is not None:
            audit_out.clear()
            audit_out.update({
                'total_added': 0,
                'total_removed': 0,
                'undeclared_added': 0,
                'undeclared_removed': 0,
                'undeclared_samples': [],
                'unresolved_gap': unresolved_gap,
                'boxes': {box['name']: {'added': 0, 'removed': 0} for box in class_boxes},
            })

    # Exact prefilter: any symmetric difference must lie inside the bbox of brushes whose geometry
    # is not present in both maps. Cluster differing brushes into overlapping AABB components so
    # distant changed corners don't inflate one giant ROI box across empty space between them.
    cA, cB = Counter(b[4] for b in A), Counter(b[4] for b in B)
    common = cA & cB
    remA, remB = cA - common, cB - common
    if not remA and not remB:
        _record_zero_audit()
        noun = 'projectile-solid' if kind == 'proj' else kind
        return False, 'exact', f'{label} identical (all {len(A)} {noun} brush geometries identical)', []

    diff_brushes = [b for b in A if b[4] in remA] + [b for b in B if b[4] in remB]
    comps = merge_boxes([(b[0], b[1]) for b in diff_brushes])

    # Finest parallel-plane gap among differing brushes within the same merged ROI / overlapping
    # AABBs (ignoring sub-rounding micro-deltas < MIN_PLANE_GAP): warns when --step is too coarse
    # to resolve real thin cracks/slivers (e.g. a 1-unit gap between two shifted wedge planes).
    min_gap = _min_parallel_plane_gap(diff_brushes, comps)
    rec = min_gap / 2.0 if min_gap is not None else None
    gap_s = f'{min_gap:g}' if min_gap is not None else None
    unit = ('unit' if gap_s == '1' else 'units') if gap_s is not None else None
    under_resolved = min_gap is not None and step >= min_gap - 1e-6
    rec_fits, rec_over = True, None
    if rec is not None:
        _, rec_voxels, rec_max_slice = roi_grid(comps, rec)
        rec_fits = rec_max_slice <= MAX_SLICE and rec_voxels <= MAX_TOTAL_VOXELS
        if rec_max_slice > MAX_SLICE:
            rec_over = f'{rec_max_slice / (1024 ** 2):.1f} MiB/slice, over {MAX_SLICE / (1024 ** 2):.1f} MiB limit'
        elif rec_voxels > MAX_TOTAL_VOXELS:
            rec_over = f'{rec_voxels / 1e9:.2f}G voxels, over {MAX_TOTAL_VOXELS / 1e9:g}G limit'

    if rec is not None and rec_fits and rec > step + 1e-9:
        budget_tail = f'use a larger --step (finest differing plane gap is {gap_s} {unit}; --step {rec:g} suffices)'
    elif rec is not None and not rec_fits:
        budget_tail = (f'cannot resolve {gap_s}-unit features inside budget '
                       f'(--step {rec:g} needs {rec_over}); compare a narrower pair or use a coarser --step')
    else:
        budget_tail = 'use a larger --step'

    roi_specs, total_voxels, _ = roi_grid(comps, step)
    for _, _, lo, hi, nx, ny, nz in roi_specs:
        if nx * ny > MAX_SLICE:
            mb = (nx * ny) / (1024 ** 2)
            print(f'ERROR: {label}: ROI 2D slice {(nx, ny)} ({mb:.1f} MiB per slice at step={step:g}) '
                  f'exceeds limit; {budget_tail}', file=sys.stderr)
            sys.exit(2)
    if total_voxels > MAX_TOTAL_VOXELS:
        gv = total_voxels / 1e9
        print(f'ERROR: {label}: total ROI work {gv:.2f}G voxels across {len(roi_specs)} ROI(s) at '
              f'step={step:g} exceeds {MAX_TOTAL_VOXELS / 1e9:g}G limit; {budget_tail}', file=sys.stderr)
        sys.exit(2)
    if under_resolved:
        warn_tail = f'try --step {rec:g}' if rec_fits else f'resolving at --step {rec:g} needs {rec_over}; compare a narrower pair'
        print(f'WARNING: {label}: differing geometry has parallel planes as close as {gap_s} {unit}; '
              f'--step {step:g} may not resolve them ({warn_tail})', file=sys.stderr, flush=True)
    if total_voxels > 500_000_000:
        print(f'checking {label}: {total_voxels / 1e9:.2f}G voxels across {len(roi_specs)} ROI(s) at '
              f'step={step:g}...', file=sys.stderr, flush=True)

    def vox_slice(bs, lo, nx, ny, zc):
        g = np.zeros((nx, ny), bool)
        for blo, bhi, (N, D), is_aabb, _ in bs:
            if zc < blo[2] - 1e-4 or zc > bhi[2] + 1e-4:
                continue
            ix0 = max(0, int(np.ceil((blo[0] - lo[0]) / step - 0.5 - 1e-9)))
            ix1 = min(nx, int(np.floor((bhi[0] - lo[0]) / step - 0.5 + 1e-9)) + 1)
            iy0 = max(0, int(np.ceil((blo[1] - lo[1]) / step - 0.5 - 1e-9)))
            iy1 = min(ny, int(np.floor((bhi[1] - lo[1]) / step - 0.5 + 1e-9)) + 1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            if is_aabb:
                g[ix0:ix1, iy0:iy1] = True
            else:
                xs = lo[0] + (np.arange(ix0, ix1) + 0.5) * step
                ys = lo[1] + (np.arange(iy0, iy1) + 0.5) * step
                inside = np.ones((ix1 - ix0, iy1 - iy0), bool)
                for n, d in zip(N, D):
                    rhs = d - n[2] * zc + 1e-4
                    if abs(n[0]) < 1e-9 and abs(n[1]) < 1e-9:
                        if rhs < 0:
                            inside[:] = False
                            break
                    else:
                        inside &= ((n[0] * xs)[:, None] + (n[1] * ys)[None, :] <= rhs)
                        if not inside.any():
                            break
                g[ix0:ix1, iy0:iy1] |= inside
        return g

    loA = np.array([b[0] for b in A]) if A else np.empty((0, 3))
    hiA = np.array([b[1] for b in A]) if A else np.empty((0, 3))
    loB = np.array([b[0] for b in B]) if B else np.empty((0, 3))
    hiB = np.array([b[1] for b in B]) if B else np.empty((0, 3))

    total_diff, sample_pts, shapes, seen_boxes = 0, [], [], []
    total_added, total_removed = 0, 0
    undeclared_added, undeclared_removed = 0, 0
    undeclared_samples = []
    box_added = [0] * len(class_boxes) if class_boxes is not None else None
    box_removed = [0] * len(class_boxes) if class_boxes is not None else None

    for ilo, ihi, lo, hi, nx, ny, nz in roi_specs:
        shapes.append((nx, ny, nz))
        # Mask cells already covered by an earlier ROI on the shared integer lattice so
        # non-inflating overlapping ROIs never double-count voxels.
        overlaps = []
        for pilo, pihi in seen_boxes:
            ox0, ox1 = max(ilo[0], pilo[0]), min(ihi[0], pihi[0])
            oy0, oy1 = max(ilo[1], pilo[1]), min(ihi[1], pihi[1])
            oz0, oz1 = max(ilo[2], pilo[2]), min(ihi[2], pihi[2])
            if ox0 < ox1 and oy0 < oy1 and oz0 < oz1:
                overlaps.append((ox0 - ilo[0], ox1 - ilo[0],
                                 oy0 - ilo[1], oy1 - ilo[1],
                                 oz0 - ilo[2], oz1 - ilo[2]))
        seen_boxes.append((ilo, ihi))
        subA = [A[i] for i in np.flatnonzero(np.all((hiA > lo - 1e-6) & (loA < hi + 1e-6), axis=1))] if A else []
        subB = [B[i] for i in np.flatnonzero(np.all((hiB > lo - 1e-6) & (loB < hi + 1e-6), axis=1))] if B else []

        roi_boxes = []
        if class_boxes:
            for b_idx, box in enumerate(class_boxes):
                blo, bhi = box['lo'], box['hi']
                if bhi[2] < lo[2] - 1e-4 or blo[2] > hi[2] + 1e-4:
                    continue
                bx0 = max(0, int(np.ceil((blo[0] - lo[0] - 1e-4) / step - 0.5)))
                bx1 = min(nx, int(np.floor((bhi[0] - lo[0] + 1e-4) / step - 0.5)) + 1)
                by0 = max(0, int(np.ceil((blo[1] - lo[1] - 1e-4) / step - 0.5)))
                by1 = min(ny, int(np.floor((bhi[1] - lo[1] + 1e-4) / step - 0.5)) + 1)
                if bx0 < bx1 and by0 < by1:
                    roi_boxes.append((b_idx, blo[2], bhi[2], bx0, bx1, by0, by1))
        covered = None

        for iz in range(nz):
            zc = lo[2] + (iz + 0.5) * step
            a_sl = vox_slice(subA, lo, nx, ny, zc)
            b_sl = vox_slice(subB, lo, nx, ny, zc)
            diff = a_sl ^ b_sl
            if diff.any():
                for ox0, ox1, oy0, oy1, oz0, oz1 in overlaps:
                    if oz0 <= iz < oz1:
                        diff[ox0:ox1, oy0:oy1] = False
                if diff.any():
                    if class_boxes is None:
                        idx = np.argwhere(diff)
                        total_diff += len(idx)
                        for ix, iy in idx[:max(0, 5 - len(sample_pts))]:
                            sample_pts.append((float(lo[0] + (ix + 0.5) * step), float(lo[1] + (iy + 0.5) * step), float(zc)))
                    else:
                        added = diff & b_sl
                        removed = diff & a_sl
                        n_add = int(added.sum())
                        n_rem = int(removed.sum())
                        total_added += n_add
                        total_removed += n_rem
                        total_diff += n_add + n_rem
                        active_boxes = [
                            rb for rb in roi_boxes
                            if rb[1] - 1e-4 <= zc <= rb[2] + 1e-4
                        ]
                        if active_boxes:
                            if covered is None:
                                covered = np.zeros((nx, ny), bool)
                            else:
                                covered.fill(False)
                            for b_idx, _, _, bx0, bx1, by0, by1 in active_boxes:
                                box_added[b_idx] += int(added[bx0:bx1, by0:by1].sum())
                                box_removed[b_idx] += int(removed[bx0:bx1, by0:by1].sum())
                                covered[bx0:bx1, by0:by1] = True
                            undec_add = added & ~covered
                            undec_rem = removed & ~covered
                        else:
                            undec_add = added
                            undec_rem = removed
                        ua = int(undec_add.sum())
                        ur = int(undec_rem.sum())
                        undeclared_added += ua
                        undeclared_removed += ur
                        if (ua or ur) and len(undeclared_samples) < 5:
                            uidx = np.argwhere(undec_add | undec_rem)
                            for ix, iy in uidx[:max(0, 5 - len(undeclared_samples))]:
                                undeclared_samples.append(
                                    (float(lo[0] + (ix + 0.5) * step), float(lo[1] + (iy + 0.5) * step), float(zc))
                                )

    if total_diff:
        caveat = f'; features down to {gap_s} {unit} not examined' if under_resolved else ''
        if class_boxes is None:
            return (True, 'differ',
                    f'{differs}: {total_diff} voxels (step={step:g}, {len(roi_specs)} ROI(s){caveat}), e.g. {sample_pts}',
                    roi_specs)
        undeclared_total = undeclared_added + undeclared_removed
        ugap, ucomps = (
            _undeclared_unresolved_gap(diff_brushes, class_boxes, step)
            if undeclared_total == 0
            else (None, [])
        )
        if audit_out is not None:
            audit_out.clear()
            audit_out.update({
                'total_added': total_added,
                'total_removed': total_removed,
                'undeclared_added': undeclared_added,
                'undeclared_removed': undeclared_removed,
                'undeclared_samples': list(undeclared_samples),
                'unresolved_gap': ugap,
                'boxes': {
                    box['name']: {'added': box_added[idx], 'removed': box_removed[idx]}
                    for idx, box in enumerate(class_boxes)
                },
            })
        if undeclared_total == 0 and ugap is None:
            lines = [
                f'{differs} (all declared): {total_diff} voxels '
                f'(+{total_added}/-{total_removed}, step={step:g}, {len(roi_specs)} ROI(s){caveat})'
            ]
        elif undeclared_total == 0 and ugap is not None:
            ugap_s = f'{ugap:g}'
            uunit = 'unit' if ugap_s == '1' else 'units'
            utail = _declared_step_advice(comps, ugap)
            print(f'WARNING: {label}: cannot certify --declared: geometry outside declared boxes '
                  f'has features down to {ugap_s} {uunit} (< step {step:g}; {utail})',
                  file=sys.stderr, flush=True)
            lines = [
                f'{differs} (cannot certify declared): {total_diff} voxels '
                f'(+{total_added}/-{total_removed}, step={step:g}, {len(roi_specs)} ROI(s); '
                f'unresolved outside declared boxes down to {ugap_s} {uunit})'
            ]
        else:
            lines = [
                f'{differs}: {total_diff} voxels '
                f'(+{total_added}/-{total_removed}, step={step:g}, {len(roi_specs)} ROI(s), '
                f'{undeclared_total} undeclared{caveat})'
            ]
        for idx, box in enumerate(class_boxes):
            a_cnt, r_cnt = box_added[idx], box_removed[idx]
            lines.append(f'  declared [{box["name"]}]: +{a_cnt}/-{r_cnt} voxels ({a_cnt + r_cnt} total)')
        if undeclared_total == 0 and ugap is None:
            lines.append('  undeclared: 0 voxels')
            return False, 'declared', '\n'.join(lines), roi_specs
        if undeclared_total == 0 and ugap is not None:
            lines.append(
                f'  UNRESOLVED outside declared boxes: features down to {ugap_s} {uunit} '
                f'(< step {step:g}; {utail})'
            )
            return False, 'unresolved_declared', '\n'.join(lines), roi_specs
        lines.append(
            f'  UNDECLARED: {undeclared_total} voxels (+{undeclared_added}/-{undeclared_removed}), '
            f'e.g. {undeclared_samples}'
        )
        return True, 'differ', '\n'.join(lines), roi_specs

    if class_boxes is not None:
        ugap, ucomps = _undeclared_unresolved_gap(diff_brushes, class_boxes, step)
        if ugap is not None:
            _record_zero_audit(unresolved_gap=ugap)
            ugap_s = f'{ugap:g}'
            uunit = 'unit' if ugap_s == '1' else 'units'
            utail = _declared_step_advice(comps, ugap)
            if not under_resolved:
                print(f'WARNING: {label}: cannot certify --declared: geometry outside declared boxes '
                      f'has features down to {ugap_s} {uunit} (< step {step:g}; {utail})',
                      file=sys.stderr, flush=True)
            return (False, 'unresolved_declared',
                    f'{label}: no difference found at step={step:g}, {len(roi_specs)} ROI(s) {shapes} '
                    f'(cannot certify --declared: geometry outside declared boxes down to {ugap_s} {uunit} '
                    f'< step {step:g}; {utail})',
                    roi_specs)
    _record_zero_audit()
    if under_resolved:
        out_tail = f'rerun with --step {rec:g}' if rec_fits else f'resolving at --step {rec:g} exceeds budget, compare a narrower pair'
        return (False, 'unresolved',
                f'{label}: no difference found at step={step:g}, {len(roi_specs)} ROI(s) {shapes} '
                f'(features down to {gap_s} {unit} unresolved; {out_tail})',
                roi_specs)
    return (False, 'voxel',
            f'{label} identical ({space} matches voxel for voxel, step={step:g}, '
            f'{len(roi_specs)} ROI(s) {shapes})',
            roi_specs)


def main():
    args = sys.argv[1:]
    step = 8.0
    game = 'auto'
    search_paths = []
    declared_path = None
    pos = []
    i = 0
    usage = 'usage: collide_cmp.py old.map new.map [--step N] [--game auto|q1|q2] [--path DIR] [--declared changes.json]'
    while i < len(args):
        tok = args[i]
        if tok in ('-h', '--help'):
            print(usage)
            if __doc__:
                print()
                print(__doc__.strip())
            sys.exit(0)
        if tok == '--step':
            if i + 1 >= len(args):
                print(usage, file=sys.stderr)
                sys.exit(2)
            try:
                step = float(args[i + 1])
            except ValueError:
                print(f'invalid --step value: {args[i + 1]}', file=sys.stderr)
                sys.exit(2)
            if not math.isfinite(step) or step <= 0:
                print(f'--step must be positive, got {step}', file=sys.stderr)
                sys.exit(2)
            i += 2
        elif tok == '--game':
            if i + 1 >= len(args):
                print(usage, file=sys.stderr)
                sys.exit(2)
            raw_game = args[i + 1].strip().lower()
            if raw_game not in ('auto', 'q1', 'qw', 'q2'):
                print(f'invalid --game value: {args[i + 1]} (expected auto, q1, or q2)', file=sys.stderr)
                sys.exit(2)
            game = 'q1' if raw_game == 'qw' else raw_game
            i += 2
        elif tok == '--path':
            if i + 1 >= len(args):
                print(usage, file=sys.stderr)
                sys.exit(2)
            search_paths.append(args[i + 1])
            i += 2
        elif tok == '--declared':
            if i + 1 >= len(args):
                print(usage, file=sys.stderr)
                sys.exit(2)
            declared_path = args[i + 1]
            i += 2
        elif tok.startswith('--declared='):
            declared_path = tok.split('=', 1)[1]
            if not declared_path:
                print(usage, file=sys.stderr)
                sys.exit(2)
            i += 1
        elif tok.startswith('-'):
            print(f'unknown option: {tok}\n{usage}', file=sys.stderr)
            sys.exit(2)
        else:
            pos.append(tok)
            i += 1
    if len(pos) != 2:
        print(usage, file=sys.stderr)
        sys.exit(2)

    pA, pB = pos[0], pos[1]
    try:
        declared = load_declared(declared_path) if declared_path is not None else None
        if game == 'auto':
            gA, gB = detect_map_game(_read_map_text(pA)), detect_map_game(_read_map_text(pB))
            resolved_game = 'q2' if (gA == 'q2' or gB == 'q2') else 'q1'
        else:
            resolved_game = game
        A = brushes(pA, game=resolved_game, search_paths=search_paths)
        B = brushes(pB, game=resolved_game, search_paths=search_paths)
        report_runtime(pA, pB, game=resolved_game, search_paths=search_paths)
    except (ValueError, OSError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        sys.exit(2)
    na = sum(not b[3] for b in A['solid'])
    nb = sum(not b[3] for b in B['solid'])
    print(f'{pA}: {len(A["solid"])} solid brushes ({na} non-axis), '
          f'{pB}: {len(B["solid"])} solid brushes ({nb} non-axis)', flush=True)
    h0 = []
    if len(A['proj']) != len(A['solid']) or len(B['proj']) != len(B['solid']):
        h0.append(f'projectile-solid {len(A["proj"])} -> {len(B["proj"])}')
    if A['sky'] or B['sky']:
        h0.append(f'sky {len(A["sky"])} -> {len(B["sky"])}')
    if A['ladder'] or B['ladder']:
        h0.append(f'ladder {len(A["ladder"])} -> {len(B["ladder"])}')
    if h0:
        print('hull-0 brushes: ' + ', '.join(h0), flush=True)
    liq = [f'{k} {len(A[k])} -> {len(B[k])}' for k in LIQUIDS if A[k] or B[k]]
    if liq:
        print('liquid brushes (not solid, each class compared separately): ' + ', '.join(liq), flush=True)

    differed = False
    any_declared_reported = False
    any_unresolved = False
    unresolved_declared = False
    ok_extra = []
    solid_res = None
    for kind, label, banner, space in CLASSES:
        if kind not in ('solid', 'proj') and not A[kind] and not B[kind]:
            continue
        # proj is always a subset of solid (WORLD_ENTITY_TYPES). When the clip/sky brushes excluded
        # from proj are geometry-identical between both maps and never intersect solid's diff ROIs
        # (and declared-box applicability matches solid), proj's voxel comparison is mathematically
        # identical to solid's -- skip re-voxelizing.
        if kind == 'proj' and solid_res is not None:
            pA_ids, pB_ids = {id(b) for b in A['proj']}, {id(b) for b in B['proj']}
            exA = [b for b in A['solid'] if id(b) not in pA_ids]
            exB = [b for b in B['solid'] if id(b) not in pB_ids]
            s_diff, s_status, s_line, s_rois = solid_res
            same_declared = (
                declared is None
                or _filter_declared_for_class(declared, 'proj') == _filter_declared_for_class(declared, 'solid')
            )
            if (same_declared and
                    Counter(b[4] for b in exA) == Counter(b[4] for b in exB) and
                    not any(bool(np.all(b[1] > lo - 1e-6) and np.all(b[0] < hi + 1e-6))
                            for b in exA + exB for _, _, lo, hi, *_ in s_rois)):
                diff, status = s_diff, s_status
                line = (s_line.replace('COLLISION DIFFERS', banner, 1).replace('collision:', f'{label}:', 1)
                        if status in ('differ', 'declared', 'unresolved', 'unresolved_declared')
                        else s_line)
                differed |= diff
                if status == 'declared':
                    any_declared_reported = True
                elif status == 'unresolved':
                    any_unresolved = True
                elif status == 'unresolved_declared':
                    unresolved_declared = True
                if status in ('differ', 'unresolved', 'declared', 'unresolved_declared'):
                    print(line, flush=True)
                else:
                    tag = 'voxel-identical' if status == 'voxel' else f'{len(A[kind])} identical'
                    ok_extra.append(f'{label} ({tag})')
                continue
        diff, status, line, rois = compare(A[kind], B[kind], step, kind, label, banner, space, declared=declared)
        if kind == 'solid':
            solid_res = (diff, status, line, rois)
        differed |= diff
        if status == 'declared':
            any_declared_reported = True
        elif status == 'unresolved':
            any_unresolved = True
        elif status == 'unresolved_declared':
            unresolved_declared = True
        if kind == 'solid' or status in ('differ', 'unresolved', 'declared', 'unresolved_declared'):
            print(line, flush=True)
        else:
            tag = 'voxel-identical' if status == 'voxel' else f'{len(A[kind])} identical'
            ok_extra.append(f'{label} ({tag})')
    if ok_extra:
        print('hull-0/contents identical: ' + ', '.join(ok_extra), flush=True)
    if (declared is not None and not differed and not any_declared_reported
            and not any_unresolved and not unresolved_declared):
        print(f'declared audit ({len(declared)} box(es)): 0 diff voxels (0 undeclared)', flush=True)
    if differed:
        sys.exit(1)
    if unresolved_declared:
        sys.exit(2)


if __name__ == '__main__':
    main()
