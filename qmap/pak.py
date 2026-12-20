"""Quake 1 / Quake 2 `PACK` (`.pak`) archive reader, writer, and Q2 map packager (qmap-ai-toolkit).

Stdlib-only helper shared by `qmap/episode.py` (Quake 1 SP episodes) and `template/build.sh`
(`GAME=q2` drop-in `<NAME>.pak` packaging for Q2PRO and Yamagi Quake II).

Subcommands:
    pack     Build a deterministic Quake 2 `<NAME>.pak` containing `maps/<NAME>.bsp`,
             `textures/<TEXSET>/*.png` (omitting `.wal_json` sidecars), and any local
             custom `env/<SKY>*` skybox files
    inspect  List entries inside a Quake `PACK` (`.pak`) archive

Exit codes:
    0  clean
    1  validation, packaging, or I/O error
"""
import argparse
import json
import pathlib
import re
import struct
import sys

PAK_MAGIC = b'PACK'
PAK_ENTRY_SIZE = 64
PAK_NAME_MAX = 55
PAK_MAX_FILES = 2048      # Quake 1 MAX_FILES_IN_PACK (common.c)
PAK_MAX_FILES_Q2 = 4096   # Quake 2 MAX_FILES_IN_PACK (qfiles.h)

_Q2_BSP_MAGICS = (b'IBSP', b'QBSP')
_Q2_BSP_VERSION = 38
_Q2_BSP_HEADER_SIZE = 8 + 19 * 8
_Q2_LUMP_ENTITIES = 0
_Q2_LUMP_TEXINFO = 5
_Q2_TEXINFO_SIZE = 76
_Q2_SKY_FACES = ('rt', 'bk', 'lf', 'ft', 'up', 'dn')
_Q2_SKY_EXTS = frozenset({'.tga', '.png', '.jpg', '.jpeg', '.pcx', '.wal'})

_FACE_TEX_RE = re.compile(
    r'^\s*\([^)]+\)\s*\([^)]+\)\s*\([^)]+\)\s*(?:"([^"]+)"|(\S+))'
)


# ---------------------------------------------------------------------------
# Quake PACK (.pak) archive writer & reader
# ---------------------------------------------------------------------------
def _validate_pak_name(name):
    """Validate and normalize a relative ASCII archive path within the 55-byte PACK limit."""
    if not isinstance(name, str) or not name:
        raise ValueError(f'PAK entry name must be a non-empty string, got {name!r}')
    norm = name.replace('\\', '/')
    if norm.startswith('/') or norm.endswith('/'):
        raise ValueError(f'PAK entry name must be a relative file path, got {name!r}')
    parts = norm.split('/')
    if any(part in ('', '.', '..') for part in parts):
        raise ValueError(f'PAK entry name contains unsafe path segment: {name!r}')
    try:
        raw = norm.encode('ascii')
    except UnicodeEncodeError as exc:
        raise ValueError(f'PAK entry name must be ASCII: {name!r}') from exc
    if len(raw) > PAK_NAME_MAX:
        raise ValueError(f'PAK entry name exceeds {PAK_NAME_MAX} bytes ({len(raw)}): {name!r}')
    return norm, raw


def write_pak(pak_path, entries, *, sort_entries=False, max_files=PAK_MAX_FILES):
    """Write a Quake PACK (.pak) archive from [(archive_path, path_or_bytes), ...]."""
    entries = list(entries)
    if len(entries) > max_files:
        raise ValueError(f'PAK entry count {len(entries)} exceeds limit ({max_files})')
    prepared = []
    seen_lower = set()
    for arc_name, src in entries:
        norm, raw_name = _validate_pak_name(arc_name)
        if norm.lower() in seen_lower:
            raise ValueError(f'duplicate PAK entry path (case-insensitive): {norm!r}')
        seen_lower.add(norm.lower())
        data = bytes(src) if isinstance(src, (bytes, bytearray, memoryview)) else pathlib.Path(src).read_bytes()
        prepared.append((norm, raw_name, data))

    if sort_entries:
        prepared.sort(key=lambda item: item[0])

    offset = 12
    directory = []
    for norm, raw_name, data in prepared:
        size = len(data)
        if offset + size > 0xFFFFFFFF:
            raise ValueError('PAK archive exceeds 4 GiB uint32 offset limit')
        directory.append((raw_name, offset, size))
        offset += size
    dir_offset = offset
    dir_length = len(directory) * PAK_ENTRY_SIZE
    if dir_offset + dir_length > 0xFFFFFFFF:
        raise ValueError('PAK directory exceeds 4 GiB uint32 limit')

    out_path = pathlib.Path(pak_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'wb') as fh:
        fh.write(struct.pack('<4sII', PAK_MAGIC, dir_offset, dir_length))
        for _norm, _raw_name, data in prepared:
            fh.write(data)
        for raw_name, ent_ofs, ent_size in directory:
            fh.write(struct.pack('<56sII', raw_name, ent_ofs, ent_size))
    return [{'name': norm, 'offset': ent_ofs, 'size': ent_size}
            for (norm, _raw_name, _data), (_rn, ent_ofs, ent_size) in zip(prepared, directory)]


def read_pak(pak_path):
    """Read and validate the directory of a Quake PACK (.pak) archive."""
    raw = pathlib.Path(pak_path).read_bytes()
    if len(raw) < 12:
        raise ValueError(f'{pak_path}: truncated PAK header ({len(raw)} bytes)')
    magic, dir_offset, dir_length = struct.unpack_from('<4sII', raw, 0)
    if magic != PAK_MAGIC:
        raise ValueError(f'{pak_path}: invalid PAK magic {magic!r} (expected {PAK_MAGIC!r})')
    if dir_length % PAK_ENTRY_SIZE != 0 or dir_offset + dir_length > len(raw):
        raise ValueError(f'{pak_path}: corrupt PAK directory ({dir_offset} + {dir_length} > {len(raw)})')
    out = []
    for pos in range(dir_offset, dir_offset + dir_length, PAK_ENTRY_SIZE):
        raw_name, ofs, size = struct.unpack_from('<56sII', raw, pos)
        name = raw_name.split(b'\x00', 1)[0].decode('ascii', errors='replace')
        if ofs + size > len(raw):
            raise ValueError(f'{pak_path}: entry {name!r} ({ofs}..{ofs + size}) exceeds file size {len(raw)}')
        out.append({'name': name, 'offset': ofs, 'size': size})
    return out


def read_pak_member(pak_path, member_name):
    """Extract raw bytes of a named entry from a Quake .pak archive."""
    raw = pathlib.Path(pak_path).read_bytes()
    for ent in read_pak(pak_path):
        if ent['name'] == member_name:
            return raw[ent['offset']:ent['offset'] + ent['size']]
    raise KeyError(f'{member_name!r} not found in {pak_path}')


# ---------------------------------------------------------------------------
# Quake 2 map .pak packaging
# ---------------------------------------------------------------------------
def _normalize_texset(texset):
    """Validate and normalize a Q2 texture-set path relative to `textures/`."""
    if not isinstance(texset, str) or not texset.strip():
        raise ValueError(f'Q2 texture set must be a non-empty string, got {texset!r}')
    norm = texset.strip().replace('\\', '/')
    if norm.startswith('/') or norm.endswith('/'):
        raise ValueError(f'Q2 texture set must not have leading/trailing "/": {texset!r}')
    parts = norm.split('/')
    if parts[0].lower() == 'textures':
        raise ValueError(f'Q2 texture set must be relative to textures/, not start with "textures/": {texset!r}')
    for seg in parts:
        if not seg or seg in ('.', '..'):
            raise ValueError(f'Invalid Q2 texture set segment {seg!r} in {texset!r}')
        if any(ch.isspace() for ch in seg) or '*' in seg or ':' in seg:
            raise ValueError(f'Invalid character in Q2 texture set {texset!r}')
    try:
        norm.encode('ascii')
    except UnicodeEncodeError as exc:
        raise ValueError(f'Q2 texture set must be ASCII: {texset!r}') from exc
    return '/'.join(parts)


def _normalize_sky(sky):
    """Validate a Q2 worldspawn skybox prefix (returns None when empty)."""
    if sky is None:
        return None
    if not isinstance(sky, str):
        raise ValueError(f'Q2 sky prefix must be a string, got {sky!r}')
    clean = sky.strip()
    if not clean:
        return None
    if '/' in clean or '\\' in clean or '..' in clean or any(ch.isspace() for ch in clean):
        raise ValueError(f'Invalid Q2 sky prefix: {sky!r}')
    try:
        clean.encode('ascii')
    except UnicodeEncodeError as exc:
        raise ValueError(f'Q2 sky prefix must be ASCII: {sky!r}') from exc
    return clean


def _parse_worldspawn_sky(ent_text):
    """Return worldspawn's `sky` value from Quake entity text, or None."""
    for block in re.findall(r'\{([^{}]*)\}', ent_text):
        kv = dict(re.findall(r'"([^"]*)"\s*"([^"]*)"', block))
        if kv.get('classname') == 'worldspawn':
            return _normalize_sky(kv.get('sky'))
    return None


def _texset_from_texname(tex_name):
    """Extract a validated `<texset>` prefix from a Q2 texture name `<texset>/<leaf>`."""
    norm = tex_name.strip().replace('\\', '/')
    if '/' not in norm:
        return None
    dir_part = norm.rsplit('/', 1)[0]
    try:
        return _normalize_texset(dir_part)
    except ValueError:
        return None


def _prune_descendant_texsets(texsets):
    """Remove inferred texsets that are subdirectories of another inferred texset."""
    ordered = sorted(set(texsets), key=lambda s: (s.count('/'), s))
    kept = []
    for cand in ordered:
        cand_lower = cand.lower()
        if any(cand_lower == k.lower() or cand_lower.startswith(k.lower() + '/') for k in kept):
            continue
        kept.append(cand)
    return sorted(kept)


def _inspect_q2_bsp(bsp_path):
    """Extract `(sky, texsets, is_valid_bsp)` from a compiled Q2 BSP38 (`IBSP:38`/`QBSP:38`)."""
    raw = pathlib.Path(bsp_path).read_bytes()
    if len(raw) < _Q2_BSP_HEADER_SIZE:
        return None, [], False
    magic = raw[:4]
    ver = struct.unpack_from('<I', raw, 4)[0]
    if magic not in _Q2_BSP_MAGICS or ver != _Q2_BSP_VERSION:
        return None, [], False

    sky = None
    ent_ofs, ent_len = struct.unpack_from('<II', raw, 8 + _Q2_LUMP_ENTITIES * 8)
    if ent_len > 0 and ent_ofs + ent_len <= len(raw):
        ent_text = raw[ent_ofs:ent_ofs + ent_len].split(b'\x00', 1)[0].decode('latin1', errors='replace')
        sky = _parse_worldspawn_sky(ent_text)

    texsets = set()
    ti_ofs, ti_len = struct.unpack_from('<II', raw, 8 + _Q2_LUMP_TEXINFO * 8)
    if ti_len >= _Q2_TEXINFO_SIZE and ti_ofs + ti_len <= len(raw):
        end = ti_ofs + (ti_len // _Q2_TEXINFO_SIZE) * _Q2_TEXINFO_SIZE
        for pos in range(ti_ofs, end, _Q2_TEXINFO_SIZE):
            tex_name = raw[pos + 40:pos + 72].split(b'\x00', 1)[0].decode('latin1', errors='replace')
            tset = _texset_from_texname(tex_name)
            if tset is not None:
                texsets.add(tset)
    return sky, _prune_descendant_texsets(texsets), True


def _strip_map_comment(raw_line):
    in_quote = False
    for idx, ch in enumerate(raw_line):
        if ch == '"':
            in_quote = not in_quote
        elif not in_quote and ch == '/' and idx + 1 < len(raw_line) and raw_line[idx + 1] == '/':
            return raw_line[:idx]
    return raw_line


def _inspect_q2_map(map_path):
    """Extract `(sky, texsets)` from a Quake 2 `.map` file (fallback when BSP is a stub)."""
    sky = None
    texsets = set()
    depth = 0
    in_worldspawn = False
    world_props = {}
    for raw_line in pathlib.Path(map_path).read_text(encoding='utf-8', errors='replace').splitlines():
        line = _strip_map_comment(raw_line).strip()
        if not line:
            continue
        if line == '{':
            depth += 1
            if depth == 1:
                world_props = {}
                in_worldspawn = False
        elif line == '}':
            if depth == 1 and in_worldspawn and sky is None:
                sky = _normalize_sky(world_props.get('sky'))
            depth = max(0, depth - 1)
        elif depth == 1:
            m = re.match(r'^"([^"]+)"\s+"([^"]*)"$', line)
            if m:
                k, v = m.group(1), m.group(2)
                world_props[k] = v
                if k == 'classname' and v == 'worldspawn':
                    in_worldspawn = True
        elif depth == 2:
            m = _FACE_TEX_RE.match(line)
            if m:
                tex_name = m.group(1) or m.group(2)
                tset = _texset_from_texname(tex_name)
                if tset is not None:
                    texsets.add(tset)
    return sky, _prune_descendant_texsets(texsets)


def _default_asset_root(bsp_dir):
    """Match `template/build.sh`'s `Q2_SEARCH_PATH` default (`.` or `..`)."""
    if not (bsp_dir / 'textures').is_dir() and (bsp_dir.parent / 'textures').is_dir():
        return bsp_dir.parent
    return bsp_dir


def package_q2_map(
    bsp_path,
    *,
    out_path=None,
    asset_root=None,
    json_path=None,
    texsets=None,
    sky=None,
    extra_entries=(),
):
    """Package a compiled Quake 2 map into a deterministic drop-in `<NAME>.pak` archive.

    Includes:
      - `maps/<NAME>.bsp`
      - `textures/<TEXSET>/*.png` for the resolved per-map texture set(s) (omitting `.wal_json`)
      - any local custom `env/<SKY>*` skybox files present in the build tree (stock Q2
        skyboxes such as `unit1_` are omitted quietly when absent locally)
    """
    bsp_p = pathlib.Path(bsp_path)
    if not bsp_p.is_file():
        raise FileNotFoundError(f'missing compiled BSP: {bsp_p}')
    map_name = bsp_p.stem
    out_p = pathlib.Path(out_path) if out_path is not None else bsp_p.with_suffix('.pak')
    root_p = pathlib.Path(asset_root) if asset_root is not None else _default_asset_root(bsp_p.parent)

    json_texset = None
    json_sky = None
    if json_path is not None:
        jp = pathlib.Path(json_path)
        if jp.is_file():
            data = json.loads(jp.read_text(encoding='utf-8'))
            if isinstance(data, dict):
                if data.get('texset'):
                    json_texset = data['texset']
                if 'sky' in data and data['sky'] is not None:
                    json_sky = data['sky']

    bsp_sky, bsp_texsets, is_valid_bsp = _inspect_q2_bsp(bsp_p)
    map_fallback = bsp_p.with_suffix('.map')
    if not is_valid_bsp and map_fallback.is_file():
        bsp_sky, bsp_texsets = _inspect_q2_map(map_fallback)

    if texsets:
        primary_texsets = []
        seen_lower = set()
        for t in texsets:
            norm_t = _normalize_texset(t)
            if norm_t.lower() not in seen_lower:
                seen_lower.add(norm_t.lower())
                primary_texsets.append(norm_t)
    elif json_texset:
        primary_texsets = [_normalize_texset(json_texset)]
    else:
        primary_texsets = []

    if primary_texsets:
        extra_local = [
            t for t in bsp_texsets
            if (root_p / 'textures' / pathlib.Path(*t.split('/'))).is_dir()
        ]
        resolved_texsets = _prune_descendant_texsets(primary_texsets + extra_local)
    else:
        resolved_texsets = list(bsp_texsets)

    if sky is not None:
        resolved_sky = _normalize_sky(sky)
    elif json_sky is not None:
        resolved_sky = _normalize_sky(json_sky)
    else:
        resolved_sky = bsp_sky

    entries = [(f'maps/{map_name}.bsp', bsp_p)]
    warnings = []
    tex_count = 0
    for tset in resolved_texsets:
        tex_dir = root_p / 'textures' / pathlib.Path(*tset.split('/'))
        if not tex_dir.is_dir():
            warnings.append(f'texture directory not found for TEXSET={tset!r}: {tex_dir}')
            continue
        pngs = sorted(
            (p for p in tex_dir.rglob('*') if p.is_file() and p.suffix.lower() == '.png'),
            key=lambda p: p.relative_to(tex_dir).as_posix(),
        )
        if not pngs:
            warnings.append(f'no .png textures found for TEXSET={tset!r} in {tex_dir}')
            continue
        for png in pngs:
            rel = png.relative_to(tex_dir).as_posix()
            entries.append((f'textures/{tset}/{rel}', png))
            tex_count += 1

    sky_count = 0
    if resolved_sky:
        env_candidates = [root_p / 'env']
        if bsp_p.parent.resolve() != root_p.resolve():
            env_candidates.append(bsp_p.parent / 'env')
        sky_lower = resolved_sky.lower()
        sky_stems = {f'{sky_lower}{face}' for face in _Q2_SKY_FACES}
        for env_dir in env_candidates:
            if not env_dir.is_dir():
                continue
            matches = sorted(
                (
                    p for p in env_dir.iterdir()
                    if p.is_file()
                    and p.stem.lower() in sky_stems
                    and p.suffix.lower() in _Q2_SKY_EXTS
                ),
                key=lambda p: p.name,
            )
            if matches:
                for sky_file in matches:
                    entries.append((f'env/{sky_file.name}', sky_file))
                    sky_count += 1
                break

    entries.extend(extra_entries)
    written = write_pak(out_p, entries, sort_entries=True, max_files=PAK_MAX_FILES_Q2)
    return {
        'pak_path': str(out_p),
        'map_name': map_name,
        'texsets': resolved_texsets,
        'sky': resolved_sky,
        'entries': written,
        'texture_count': tex_count,
        'sky_count': sky_count,
        'warnings': warnings,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _cmd_pack(args):
    res = package_q2_map(
        args.bsp,
        out_path=args.out,
        asset_root=args.path,
        json_path=args.json,
        texsets=args.texset,
        sky=args.sky,
    )
    for w in res['warnings']:
        print(f'warning: {w}', file=sys.stderr)
    if not args.quiet:
        total = sum(e['size'] for e in res['entries'])
        print(
            f"packaged {res['pak_path']}: {len(res['entries'])} file(s) "
            f"(1 bsp, {res['texture_count']} texture(s), {res['sky_count']} skybox file(s)), "
            f"{total} bytes"
        )
    return 0


def _cmd_inspect(args):
    entries = read_pak(args.pak)
    total = sum(e['size'] for e in entries)
    print(f'{args.pak}: {len(entries)} file(s), {total} bytes')
    for e in entries:
        print(f"  {e['name']}  ({e['size']} bytes @ {e['offset']})")
    return 0


def main(argv=None):
    """CLI entry point for `qmap/pak.py`."""
    ap = argparse.ArgumentParser(
        description='Quake PACK (.pak) archive packager and inspector (qmap-ai-toolkit)',
        allow_abbrev=False,
    )
    sub = ap.add_subparsers(dest='cmd', required=True)

    p_pack = sub.add_parser(
        'pack',
        help='Build a drop-in Quake 2 <NAME>.pak from a compiled BSP, textures/<TEXSET>/*.png, and optional env/<SKY>*',
        allow_abbrev=False,
    )
    p_pack.add_argument('bsp', help='Path to compiled Quake 2 .bsp file')
    p_pack.add_argument('--out', default=None, help='Output .pak path (default: <bsp_dir>/<NAME>.pak)')
    p_pack.add_argument('--path', default=None, help='Asset root containing textures/ and optional env/ (default: . or ..)')
    p_pack.add_argument('--json', default=None, help='Optional generator <NAME>.json providing texset/sky metadata')
    p_pack.add_argument(
        '--texset',
        action='append',
        default=None,
        help='Main texture set relative to textures/ (repeatable; additional local sets referenced by the BSP are also included)',
    )
    p_pack.add_argument('--sky', default=None, help='Skybox prefix under env/ (overrides JSON/BSP detection)')
    p_pack.add_argument('--quiet', action='store_true', help='Suppress summary output on stdout')
    p_pack.set_defaults(func=_cmd_pack)

    p_insp = sub.add_parser('inspect', help='List entries inside a Quake .pak archive', allow_abbrev=False)
    p_insp.add_argument('pak', help='Path to .pak file')
    p_insp.set_defaults(func=_cmd_inspect)

    args = ap.parse_args(argv)
    try:
        return args.func(args)
    except Exception as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
