"""Shared BSP binary reader for Quake 1 (BSP29, BSP2, BSP2-RMQ) and Quake 2 (IBSP 38, QBSP 38).

Provides:
  - Header/version detection with descriptive errors naming the file and version found.
  - Lump access by canonical name (plus common aliases) for both Q1 (15 lumps) and Q2 (19 lumps).
  - Entity-text parsing (`parse_entities` / `parse_ents` and fast seek-only `read_entities`).
  - Zero-copy NumPy structured views for planes, vertices, nodes, leaves, faces, texinfo,
    edges, surfedges, models, clipnodes (Q1), brushes/brushsides/leafbrushes/areas/areaportals (Q2).
  - Flat C-contiguous primitive arrays (`collision_arrays()`) ready to hand directly to Numba `@njit`.

Record layouts match `ericw-tools` (`include/common/bspfile_q1.hh`, `bspfile_q2.hh`,
`bspfile_generic.hh`, `common/bspfile.cc`) and Max McGuire's Quake 2 BSP specification.
Vanilla IBSP 38 edges are 4-byte `uint16` pairs (`bspfile_q2.hh:390`); 8-byte `uint32` edges
appear only in the Qbism extended format (`QBSP` v38, `bspfile_q2.hh:412`) and BSP2.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
import re
import struct

import numpy as np


# ------------------------------------------------------------------ exceptions
class BSPError(ValueError):
    """Malformed or unreadable BSP file."""


class UnsupportedBSPVersionError(BSPError):
    """BSP file has an unrecognized or disallowed format/version."""


# ------------------------------------------------------------------ format specs
FORMAT_BSP29 = 'bsp29'
FORMAT_BSP2 = 'bsp2'
FORMAT_BSP2RMQ = 'bsp2rmq'
FORMAT_IBSP38 = 'ibsp38'
FORMAT_QBSP38 = 'qbsp38'

Q1_LUMPS = (
    'entities',
    'planes',
    'textures',
    'vertices',
    'visibility',
    'nodes',
    'texinfo',
    'faces',
    'lighting',
    'clipnodes',
    'leaves',
    'marksurfaces',
    'edges',
    'surfedges',
    'models',
)

Q2_LUMPS = (
    'entities',
    'planes',
    'vertices',
    'visibility',
    'nodes',
    'texinfo',
    'faces',
    'lighting',
    'leaves',
    'leaffaces',
    'leafbrushes',
    'edges',
    'surfedges',
    'models',
    'brushes',
    'brushsides',
    'pop',
    'areas',
    'areaportals',
)

_LUMP_ALIASES = {
    'vertexes': 'vertices',
    'leafs': 'leaves',
    'texinfos': 'texinfo',
    'miptex': 'textures',
}


@dataclass(frozen=True)
class BSPVersion:
    format: str
    game: str
    version: object  # int (29, 38) or str ('BSP2', '2PSB')
    ident: bytes | None
    label: str
    header_size: int
    lump_dir_offset: int
    lump_names: tuple[str, ...]

    @property
    def is_q1(self) -> bool:
        return self.game == 'q1'

    @property
    def is_q2(self) -> bool:
        return self.game == 'q2'

    @property
    def is_qbism(self) -> bool:
        return self.format == FORMAT_QBSP38


BSP29 = BSPVersion(
    format=FORMAT_BSP29,
    game='q1',
    version=29,
    ident=None,
    label='BSP29',
    header_size=4 + 15 * 8,
    lump_dir_offset=4,
    lump_names=Q1_LUMPS,
)

BSP2 = BSPVersion(
    format=FORMAT_BSP2,
    game='q1',
    version='BSP2',
    ident=b'BSP2',
    label='BSP2',
    header_size=4 + 15 * 8,
    lump_dir_offset=4,
    lump_names=Q1_LUMPS,
)

BSP2RMQ = BSPVersion(
    format=FORMAT_BSP2RMQ,
    game='q1',
    version='2PSB',
    ident=b'2PSB',
    label='BSP2-RMQ',
    header_size=4 + 15 * 8,
    lump_dir_offset=4,
    lump_names=Q1_LUMPS,
)

IBSP38 = BSPVersion(
    format=FORMAT_IBSP38,
    game='q2',
    version=38,
    ident=b'IBSP',
    label='IBSP:38',
    header_size=8 + 19 * 8,
    lump_dir_offset=8,
    lump_names=Q2_LUMPS,
)

QBSP38 = BSPVersion(
    format=FORMAT_QBSP38,
    game='q2',
    version=38,
    ident=b'QBSP',
    label='QBSP:38',
    header_size=8 + 19 * 8,
    lump_dir_offset=8,
    lump_names=Q2_LUMPS,
)

FORMATS = {
    FORMAT_BSP29: BSP29,
    FORMAT_BSP2: BSP2,
    FORMAT_BSP2RMQ: BSP2RMQ,
    FORMAT_IBSP38: IBSP38,
    FORMAT_QBSP38: QBSP38,
}

SUPPORTED_LABELS = ', '.join(spec.label for spec in FORMATS.values())


# ------------------------------------------------------------------ dtypes
PLANE_DTYPE = np.dtype([
    ('normal', '<f4', (3,)),
    ('dist', '<f4'),
    ('type', '<i4'),
])  # 20 bytes

Q1_TEXINFO_DTYPE = np.dtype([
    ('vecs', '<f4', (2, 4)),
    ('miptex', '<i4'),
    ('flags', '<i4'),
])  # 40 bytes

Q2_TEXINFO_DTYPE = np.dtype([
    ('vecs', '<f4', (2, 4)),
    ('flags', '<i4'),
    ('value', '<i4'),
    ('texture', 'S32'),
    ('nexttexinfo', '<i4'),
])  # 76 bytes

Q1_MODEL_DTYPE = np.dtype([
    ('mins', '<f4', (3,)),
    ('maxs', '<f4', (3,)),
    ('origin', '<f4', (3,)),
    ('headnode', '<i4', (4,)),
    ('visleafs', '<i4'),
    ('firstface', '<i4'),
    ('numfaces', '<i4'),
])  # 64 bytes

Q2_MODEL_DTYPE = np.dtype([
    ('mins', '<f4', (3,)),
    ('maxs', '<f4', (3,)),
    ('origin', '<f4', (3,)),
    ('headnode', '<i4'),
    ('firstface', '<i4'),
    ('numfaces', '<i4'),
])  # 48 bytes

BSP29_NODE_DTYPE = np.dtype([
    ('planenum', '<i4'),
    ('children', '<i2', (2,)),
    ('mins', '<i2', (3,)),
    ('maxs', '<i2', (3,)),
    ('firstface', '<u2'),
    ('numfaces', '<u2'),
])  # 24 bytes

BSP2_NODE_DTYPE = np.dtype([
    ('planenum', '<i4'),
    ('children', '<i4', (2,)),
    ('mins', '<f4', (3,)),
    ('maxs', '<f4', (3,)),
    ('firstface', '<u4'),
    ('numfaces', '<u4'),
])  # 44 bytes (also q2_dnode_qbism_t)

BSP2RMQ_NODE_DTYPE = np.dtype([
    ('planenum', '<i4'),
    ('children', '<i4', (2,)),
    ('mins', '<i2', (3,)),
    ('maxs', '<i2', (3,)),
    ('firstface', '<u4'),
    ('numfaces', '<u4'),
])  # 32 bytes

Q2_NODE_DTYPE = np.dtype([
    ('planenum', '<i4'),
    ('children', '<i4', (2,)),
    ('mins', '<i2', (3,)),
    ('maxs', '<i2', (3,)),
    ('firstface', '<u2'),
    ('numfaces', '<u2'),
])  # 28 bytes

BSP29_LEAF_DTYPE = np.dtype([
    ('contents', '<i4'),
    ('visofs', '<i4'),
    ('mins', '<i2', (3,)),
    ('maxs', '<i2', (3,)),
    ('firstmarksurface', '<u2'),
    ('nummarksurfaces', '<u2'),
    ('ambient', 'u1', (4,)),
])  # 28 bytes

BSP2_LEAF_DTYPE = np.dtype([
    ('contents', '<i4'),
    ('visofs', '<i4'),
    ('mins', '<f4', (3,)),
    ('maxs', '<f4', (3,)),
    ('firstmarksurface', '<u4'),
    ('nummarksurfaces', '<u4'),
    ('ambient', 'u1', (4,)),
])  # 44 bytes

BSP2RMQ_LEAF_DTYPE = np.dtype([
    ('contents', '<i4'),
    ('visofs', '<i4'),
    ('mins', '<i2', (3,)),
    ('maxs', '<i2', (3,)),
    ('firstmarksurface', '<u4'),
    ('nummarksurfaces', '<u4'),
    ('ambient', 'u1', (4,)),
])  # 32 bytes

Q2_LEAF_DTYPE = np.dtype([
    ('contents', '<i4'),
    ('cluster', '<i2'),
    ('area', '<i2'),
    ('mins', '<i2', (3,)),
    ('maxs', '<i2', (3,)),
    ('firstleafface', '<u2'),
    ('numleaffaces', '<u2'),
    ('firstleafbrush', '<u2'),
    ('numleafbrushes', '<u2'),
])  # 28 bytes

QBISM_LEAF_DTYPE = np.dtype([
    ('contents', '<i4'),
    ('cluster', '<i4'),
    ('area', '<i4'),
    ('mins', '<f4', (3,)),
    ('maxs', '<f4', (3,)),
    ('firstleafface', '<u4'),
    ('numleaffaces', '<u4'),
    ('firstleafbrush', '<u4'),
    ('numleafbrushes', '<u4'),
])  # 52 bytes

BSP29_FACE_DTYPE = np.dtype([
    ('planenum', '<u2'),
    ('side', '<i2'),
    ('firstedge', '<i4'),
    ('numedges', '<u2'),
    ('texinfo', '<u2'),
    ('styles', 'u1', (4,)),
    ('lightofs', '<i4'),
])  # 20 bytes

BSP2_FACE_DTYPE = np.dtype([
    ('planenum', '<i4'),
    ('side', '<i4'),
    ('firstedge', '<i4'),
    ('numedges', '<i4'),
    ('texinfo', '<i4'),
    ('styles', 'u1', (4,)),
    ('lightofs', '<i4'),
])  # 28 bytes

Q2_FACE_DTYPE = np.dtype([
    ('planenum', '<u2'),
    ('side', '<i2'),
    ('firstedge', '<i4'),
    ('numedges', '<i2'),
    ('texinfo', '<i2'),
    ('styles', 'u1', (4,)),
    ('lightofs', '<i4'),
])  # 20 bytes

QBISM_FACE_DTYPE = np.dtype([
    ('planenum', '<u4'),
    ('side', '<i4'),
    ('firstedge', '<i4'),
    ('numedges', '<i4'),
    ('texinfo', '<i4'),
    ('styles', 'u1', (4,)),
    ('lightofs', '<i4'),
])  # 28 bytes

BSP29_CLIPNODE_DTYPE = np.dtype([
    ('planenum', '<i4'),
    ('children', '<i2', (2,)),
])  # 8 bytes

# Extended BSP29 clipnode limit. 16-bit child values 0..0xFFEF (0..65519) are
# unsigned clipnode indices, while 0xFFF0..0xFFFF (-16..-1 signed) are negative
# CONTENTS_* leaves. QuakeSpasm and ezQuake instead treat any child >= the map's
# clipnode count as contents, and ericw-tools (common/bspfile_q1.cc) treats
# 0xFFF0 as clipnode 65520. Valid maps with up to 65,520 clipnodes decode the
# same under all three rules.
BSP29_MAX_CLIPNODES = 0xFFF0


def decode_bsp29_clipnode_children(children: np.ndarray) -> np.ndarray:
    """Decode 16-bit BSP29 clipnode children to writable int64 (0..0xFFEF index, 0xFFF0..0xFFFF -> -16..-1)."""
    out = np.array(children, dtype=np.int64, order='C', copy=True)
    out[out < (BSP29_MAX_CLIPNODES - 0x10000)] += 0x10000
    out[out >= BSP29_MAX_CLIPNODES] -= 0x10000
    return out

BSP2_CLIPNODE_DTYPE = np.dtype([
    ('planenum', '<i4'),
    ('children', '<i4', (2,)),
])  # 12 bytes

Q2_BRUSH_DTYPE = np.dtype([
    ('firstside', '<i4'),
    ('numsides', '<i4'),
    ('contents', '<i4'),
])  # 12 bytes

Q2_BRUSHSIDE_DTYPE = np.dtype([
    ('planenum', '<u2'),
    ('texinfo', '<i2'),
])  # 4 bytes

QBISM_BRUSHSIDE_DTYPE = np.dtype([
    ('planenum', '<u4'),
    ('texinfo', '<i4'),
])  # 8 bytes

Q2_AREA_DTYPE = np.dtype([
    ('numareaportals', '<i4'),
    ('firstareaportal', '<i4'),
])  # 8 bytes

Q2_AREAPORTAL_DTYPE = np.dtype([
    ('portalnum', '<i4'),
    ('otherarea', '<i4'),
])  # 8 bytes

VERTEX_DTYPE = np.dtype(('<f4', (3,)))      # 12 bytes
EDGE16_DTYPE = np.dtype(('<u2', (2,)))      # 4 bytes (BSP29, IBSP38)
EDGE32_DTYPE = np.dtype(('<u4', (2,)))      # 8 bytes (BSP2, BSP2RMQ, QBSP38)
SURFEDGE_DTYPE = np.dtype('<i4')            # 4 bytes

LUMP_DTYPES = {
    FORMAT_BSP29: {
        'planes': PLANE_DTYPE,
        'vertices': VERTEX_DTYPE,
        'nodes': BSP29_NODE_DTYPE,
        'texinfo': Q1_TEXINFO_DTYPE,
        'faces': BSP29_FACE_DTYPE,
        'clipnodes': BSP29_CLIPNODE_DTYPE,
        'leaves': BSP29_LEAF_DTYPE,
        'marksurfaces': np.dtype('<u2'),
        'edges': EDGE16_DTYPE,
        'surfedges': SURFEDGE_DTYPE,
        'models': Q1_MODEL_DTYPE,
    },
    FORMAT_BSP2: {
        'planes': PLANE_DTYPE,
        'vertices': VERTEX_DTYPE,
        'nodes': BSP2_NODE_DTYPE,
        'texinfo': Q1_TEXINFO_DTYPE,
        'faces': BSP2_FACE_DTYPE,
        'clipnodes': BSP2_CLIPNODE_DTYPE,
        'leaves': BSP2_LEAF_DTYPE,
        'marksurfaces': np.dtype('<u4'),
        'edges': EDGE32_DTYPE,
        'surfedges': SURFEDGE_DTYPE,
        'models': Q1_MODEL_DTYPE,
    },
    FORMAT_BSP2RMQ: {
        'planes': PLANE_DTYPE,
        'vertices': VERTEX_DTYPE,
        'nodes': BSP2RMQ_NODE_DTYPE,
        'texinfo': Q1_TEXINFO_DTYPE,
        'faces': BSP2_FACE_DTYPE,
        'clipnodes': BSP2_CLIPNODE_DTYPE,
        'leaves': BSP2RMQ_LEAF_DTYPE,
        'marksurfaces': np.dtype('<u4'),
        'edges': EDGE32_DTYPE,
        'surfedges': SURFEDGE_DTYPE,
        'models': Q1_MODEL_DTYPE,
    },
    FORMAT_IBSP38: {
        'planes': PLANE_DTYPE,
        'vertices': VERTEX_DTYPE,
        'nodes': Q2_NODE_DTYPE,
        'texinfo': Q2_TEXINFO_DTYPE,
        'faces': Q2_FACE_DTYPE,
        'leaves': Q2_LEAF_DTYPE,
        'leaffaces': np.dtype('<u2'),
        'leafbrushes': np.dtype('<u2'),
        'edges': EDGE16_DTYPE,
        'surfedges': SURFEDGE_DTYPE,
        'models': Q2_MODEL_DTYPE,
        'brushes': Q2_BRUSH_DTYPE,
        'brushsides': Q2_BRUSHSIDE_DTYPE,
        'areas': Q2_AREA_DTYPE,
        'areaportals': Q2_AREAPORTAL_DTYPE,
    },
    FORMAT_QBSP38: {
        'planes': PLANE_DTYPE,
        'vertices': VERTEX_DTYPE,
        'nodes': BSP2_NODE_DTYPE,
        'texinfo': Q2_TEXINFO_DTYPE,
        'faces': QBISM_FACE_DTYPE,
        'leaves': QBISM_LEAF_DTYPE,
        'leaffaces': np.dtype('<u4'),
        'leafbrushes': np.dtype('<u4'),
        'edges': EDGE32_DTYPE,
        'surfedges': SURFEDGE_DTYPE,
        'models': Q2_MODEL_DTYPE,
        'brushes': Q2_BRUSH_DTYPE,
        'brushsides': QBISM_BRUSHSIDE_DTYPE,
        'areas': Q2_AREA_DTYPE,
        'areaportals': Q2_AREAPORTAL_DTYPE,
    },
}


# ------------------------------------------------------------------ collision arrays
@dataclass(frozen=True)
class Q1CollisionArrays:
    """Flat C-contiguous arrays for Quake 1 BSP29/BSP2 hull-0 and clipnode traversal in Numba."""

    plane_normals: np.ndarray     # (P, 3) float64
    plane_dists: np.ndarray       # (P,)   float64
    plane_types: np.ndarray       # (P,)   int32
    node_planes: np.ndarray       # (N,)   int64
    node_children: np.ndarray     # (N, 2) int64
    leaf_contents: np.ndarray     # (L,)   int64
    clipnode_planes: np.ndarray   # (C,)   int64
    clipnode_children: np.ndarray # (C, 2) int64
    texinfo_flags: np.ndarray     # (T,)   int32
    model_headnodes: np.ndarray   # (M, 4) int64


@dataclass(frozen=True)
class Q2CollisionArrays:
    """Flat C-contiguous arrays for Quake 2 IBSP38/QBSP38 brush collision (`CM_BoxTrace`) in Numba."""

    plane_normals: np.ndarray     # (P, 3) float64
    plane_dists: np.ndarray       # (P,)   float64
    plane_types: np.ndarray       # (P,)   int32
    node_planes: np.ndarray       # (N,)   int32
    node_children: np.ndarray     # (N, 2) int32
    leaf_contents: np.ndarray     # (L,)   int32
    leaf_clusters: np.ndarray     # (L,)   int32
    leaf_areas: np.ndarray        # (L,)   int32
    leaf_firstbrush: np.ndarray   # (L,)   int32
    leaf_numbrushes: np.ndarray   # (L,)   int32
    leafbrushes: np.ndarray       # (LB,)  int32
    brush_firstside: np.ndarray   # (B,)   int32
    brush_numsides: np.ndarray    # (B,)   int32
    brush_contents: np.ndarray    # (B,)   int32
    brushside_planes: np.ndarray  # (BS,)  int32
    brushside_texinfo: np.ndarray # (BS,)  int32  (-1 means no texinfo)
    texinfo_flags: np.ndarray     # (T,)   int32
    model_headnodes: np.ndarray   # (M,)   int32


# ------------------------------------------------------------------ version detection
def _format_unknown_version(header: bytes) -> str:
    magic4 = header[:4]
    ver0 = struct.unpack_from('<i', header, 0)[0]
    is_ascii = all(32 <= b < 127 for b in magic4)
    if is_ascii:
        tag = magic4.decode('ascii')
        if len(header) >= 8 and tag.endswith('BSP'):
            ver1 = struct.unpack_from('<i', header, 4)[0]
            return f'{tag}:{ver1}'
        return f'{tag!r} ({ver0})'
    return str(ver0)


def _normalize_allowed(allowed) -> tuple[str, ...]:
    out = []
    for item in allowed:
        if isinstance(item, BSPVersion):
            out.append(item.format)
        elif item == 29:
            out.append(FORMAT_BSP29)
        elif isinstance(item, str) and item.lower() in FORMATS:
            out.append(item.lower())
        else:
            raise ValueError(f'unknown BSP format specifier: {item!r}')
    return tuple(out)


def detect_version(source, *, path=None) -> BSPVersion:
    """Detect BSP version from a file path or raw bytes (BSP29, BSP2, BSP2-RMQ, IBSP:38, QBSP:38).

    Raises `BSPError` on truncated headers and `UnsupportedBSPVersionError` on unrecognized
    versions, always naming the file and version found.
    """
    if isinstance(source, (str, Path)):
        src_name = str(path if path is not None else source)
        with open(source, 'rb') as f:
            hdr = f.read(8)
    else:
        src_name = str(path if path is not None else '<memory>')
        hdr = bytes(memoryview(source)[:8])

    if len(hdr) < 4:
        raise BSPError(f'{src_name}: truncated BSP header ({len(hdr)} bytes)')

    magic4 = hdr[:4]
    if magic4 == b'BSP2':
        return BSP2
    if magic4 == b'2PSB':
        return BSP2RMQ
    if magic4 in (b'IBSP', b'QBSP'):
        tag = magic4.decode('ascii')
        if len(hdr) < 8:
            raise BSPError(f'{src_name}: truncated {tag} header ({len(hdr)} bytes)')
        ver = struct.unpack_from('<i', hdr, 4)[0]
        if ver == 38:
            return IBSP38 if magic4 == b'IBSP' else QBSP38
        raise UnsupportedBSPVersionError(
            f'{src_name}: unsupported BSP version {tag}:{ver} (supported: {SUPPORTED_LABELS})'
        )

    ver = struct.unpack_from('<i', hdr, 0)[0]
    if ver == 29:
        return BSP29

    found = _format_unknown_version(hdr)
    raise UnsupportedBSPVersionError(
        f'{src_name}: unsupported BSP version {found} (supported: {SUPPORTED_LABELS})'
    )


def require_version(source, allowed, *, path=None) -> BSPVersion:
    """Detect BSP version and verify it is in `allowed` (and header is complete when bytes given).

    Raises `UnsupportedBSPVersionError` naming the file and detected version when disallowed.
    """
    allowed_formats = _normalize_allowed(allowed)
    spec = detect_version(source, path=path)
    src_name = str(path if path is not None else (source if isinstance(source, (str, Path)) else '<memory>'))
    if spec.format not in allowed_formats:
        expected = ', '.join(FORMATS[f].label for f in allowed_formats)
        raise UnsupportedBSPVersionError(
            f'{src_name}: BSP version {spec.label} is not supported here (expected {expected})'
        )
    if not isinstance(source, (str, Path)):
        size = len(source)
        if size < spec.header_size:
            raise BSPError(
                f'{src_name}: truncated {spec.label} header ({size} < {spec.header_size} bytes)'
            )
    return spec


# ------------------------------------------------------------------ entity parser
_ENT_BLOCK_RE = re.compile(r'\{([^}]*)\}')
_ENT_PAIR_RE = re.compile(r'"([^"]*)"\s*"([^"]*)"')


def parse_entities(raw) -> list[dict[str, str]]:
    """Parse a BSP entity-lump text (or raw bytes) into a list of key-value dicts."""
    if isinstance(raw, (bytes, bytearray, memoryview)):
        text = bytes(raw).decode('latin1')
    else:
        text = raw
    text = text.split('\0', 1)[0]
    return [dict(_ENT_PAIR_RE.findall(block)) for block in _ENT_BLOCK_RE.findall(text)]


parse_ents = parse_entities


def read_entities(path, *, allowed=None) -> list[dict[str, str]]:
    """Fast entity-lump reader that seeks directly to lump 0 without reading the full BSP."""
    p = Path(path)
    with p.open('rb') as f:
        hdr = f.read(160)
        spec = require_version(hdr, allowed, path=p) if allowed is not None else detect_version(hdr, path=p)
        if len(hdr) < spec.header_size:
            raise BSPError(f'{p}: truncated {spec.label} header ({len(hdr)} < {spec.header_size} bytes)')
        ent_ofs, ent_len = struct.unpack_from('<ii', hdr, spec.lump_dir_offset)
        f.seek(0, 2)
        file_size = f.tell()
        if ent_ofs < 0 or ent_len < 0 or ent_ofs + ent_len > file_size:
            raise BSPError(
                f"{p}: invalid {spec.label} lump 0 ('entities'): "
                f'offset={ent_ofs}, length={ent_len}, file_size={file_size}'
            )
        f.seek(ent_ofs)
        raw = f.read(ent_len)
    return parse_entities(raw)


# ------------------------------------------------------------------ BSPFile
class BSPFile:
    """Parsed view of a Quake 1 (BSP29/BSP2/BSP2-RMQ) or Quake 2 (IBSP:38/QBSP:38) BSP file."""

    def __init__(self, source: str | Path | bytes | bytearray | memoryview, *, path=None, allowed=None):
        if isinstance(source, (str, Path)):
            p = Path(source)
            data: bytes | bytearray | memoryview = p.read_bytes()
            path = p if path is None else path
        else:
            data = source
        self.path = Path(path) if isinstance(path, (str, Path)) else None
        self.source_name = str(path) if path is not None else '<memory>'
        self._data = data
        self._mv = memoryview(data)
        self.spec = (
            require_version(self._mv, allowed, path=self.source_name)
            if allowed is not None
            else detect_version(self._mv, path=self.source_name)
        )
        if len(self._mv) < self.spec.header_size:
            raise BSPError(
                f'{self.source_name}: truncated {self.spec.label} header '
                f'({len(self._mv)} < {self.spec.header_size} bytes)'
            )

        self.lump_directory: dict[str, tuple[int, int]] = {}
        self.lumps_by_index: list[tuple[int, int]] = []
        file_size = len(self._mv)
        base = self.spec.lump_dir_offset
        for idx, name in enumerate(self.spec.lump_names):
            offset, length = struct.unpack_from('<ii', self._mv, base + 8 * idx)
            if offset < 0 or length < 0 or offset + length > file_size:
                raise BSPError(
                    f'{self.source_name}: invalid {self.spec.label} lump {idx} ({name!r}): '
                    f'offset={offset}, length={length}, file_size={file_size}'
                )
            self.lumps_by_index.append((offset, length))
            self.lump_directory[name] = (offset, length)

    @classmethod
    def from_file(cls, path, *, allowed=None) -> 'BSPFile':
        p = Path(path)
        data = p.read_bytes()
        return cls(data, path=p, allowed=allowed)

    @classmethod
    def from_bytes(cls, data: bytes | bytearray | memoryview, *, path=None, allowed=None) -> 'BSPFile':
        return cls(data, path=path, allowed=allowed)

    @property
    def format(self) -> str:
        return self.spec.format

    @property
    def game(self) -> str:
        return self.spec.game

    @property
    def version(self):
        return self.spec.version

    @property
    def version_label(self) -> str:
        return self.spec.label

    @property
    def lump_names(self) -> tuple[str, ...]:
        return self.spec.lump_names

    def _resolve_lump_name(self, name: str) -> str:
        key = name.lower()
        key = _LUMP_ALIASES.get(key, key)
        if key in self.lump_directory:
            return key
        if key == 'leaffaces' and 'marksurfaces' in self.lump_directory:
            return 'marksurfaces'
        if key == 'marksurfaces' and 'leaffaces' in self.lump_directory:
            return 'leaffaces'
        raise KeyError(f'{self.source_name}: {self.spec.label} has no lump {name!r}')

    def has_lump(self, name: str) -> bool:
        try:
            self._resolve_lump_name(name)
            return True
        except KeyError:
            return False

    def lump_info(self, name: str) -> tuple[int, int]:
        """Return `(offset, length)` in bytes for the named lump."""
        return self.lump_directory[self._resolve_lump_name(name)]

    def lump_view(self, name: str) -> memoryview:
        """Return a zero-copy `memoryview` slice of the named lump."""
        offset, length = self.lump_info(name)
        return self._mv[offset:offset + length]

    def lump(self, name: str) -> bytes:
        """Return the raw `bytes` of the named lump."""
        return bytes(self.lump_view(name))

    def _structured_view(self, name: str) -> np.ndarray:
        canonical = self._resolve_lump_name(name)
        dt = LUMP_DTYPES[self.spec.format][canonical]
        mv = self.lump_view(canonical)
        if len(mv) % dt.itemsize != 0:
            raise BSPError(
                f'{self.source_name}: {self.spec.label} lump {canonical!r} has length {len(mv)}, '
                f'not a multiple of record size {dt.itemsize}'
            )
        return np.frombuffer(mv, dtype=dt)

    # -------------------------------------------------------------- common lumps
    @cached_property
    def entities_text(self) -> str:
        return bytes(self.lump_view('entities')).decode('latin1').split('\0', 1)[0]

    @cached_property
    def entities(self) -> list[dict[str, str]]:
        return parse_entities(self.entities_text)

    @cached_property
    def planes(self) -> np.ndarray:
        return self._structured_view('planes')

    @cached_property
    def vertices(self) -> np.ndarray:
        return self._structured_view('vertices')

    @cached_property
    def nodes(self) -> np.ndarray:
        return self._structured_view('nodes')

    @cached_property
    def leaves(self) -> np.ndarray:
        return self._structured_view('leaves')

    @cached_property
    def faces(self) -> np.ndarray:
        return self._structured_view('faces')

    @cached_property
    def texinfo(self) -> np.ndarray:
        return self._structured_view('texinfo')

    @cached_property
    def edges(self) -> np.ndarray:
        return self._structured_view('edges')

    @cached_property
    def surfedges(self) -> np.ndarray:
        return self._structured_view('surfedges')

    @cached_property
    def models(self) -> np.ndarray:
        return self._structured_view('models')

    @cached_property
    def lighting(self) -> np.ndarray:
        return np.frombuffer(self.lump_view('lighting'), dtype=np.uint8)

    @cached_property
    def visibility(self) -> np.ndarray:
        return np.frombuffer(self.lump_view('visibility'), dtype=np.uint8)

    # -------------------------------------------------------------- Q1 lumps
    @cached_property
    def clipnodes(self) -> np.ndarray:
        """Raw clipnodes view; BSP29 children are raw int16 (use collision_arrays() or decode_bsp29_clipnode_children() for >32,767 clipnodes)."""
        return self._structured_view('clipnodes')

    @cached_property
    def marksurfaces(self) -> np.ndarray:
        return self._structured_view('marksurfaces')

    def parse_miptex(self, *, include_pixels: bool = True):
        """Parse Q1 miptex lump into `[(name, pixels_or_None) | None, ...]`."""
        mt = self.lump_view('textures')
        if len(mt) == 0:
            return []
        if len(mt) < 4:
            raise BSPError(
                f'{self.source_name}: truncated {self.spec.label} textures lump ({len(mt)} bytes)'
            )
        count = struct.unpack_from('<i', mt, 0)[0]
        if count < 0 or 4 + 4 * count > len(mt):
            raise BSPError(
                f'{self.source_name}: invalid {self.spec.label} miptex count {count} '
                f'for lump size {len(mt)}'
            )
        offsets = struct.unpack_from(f'<{count}i', mt, 4)
        out = []
        for ofs in offsets:
            if ofs < 0:
                out.append(None)
                continue
            if ofs + 40 > len(mt):
                raise BSPError(
                    f'{self.source_name}: {self.spec.label} miptex offset {ofs} out of range ({len(mt)})'
                )
            raw_name, w, h, o0, *_ = struct.unpack_from('<16sII4I', mt, ofs)
            name = raw_name.split(b'\0', 1)[0].decode('latin1')
            if not include_pixels or w == 0 or o0 == 0:
                out.append((name, None))
                continue
            end = ofs + o0 + w * h
            if end > len(mt):
                raise BSPError(
                    f'{self.source_name}: {self.spec.label} miptex {name!r} pixel data '
                    f'({ofs + o0}:{end}) exceeds textures lump ({len(mt)})'
                )
            pixels = np.frombuffer(mt[ofs + o0:end], dtype=np.uint8).reshape(h, w)
            out.append((name, pixels))
        return out

    def miptex_names(self) -> list[str]:
        """Return Q1 miptex texture names (empty string for null/-1 entries)."""
        mt = self.lump_view('textures')
        if len(mt) == 0:
            return []
        if len(mt) < 4:
            raise BSPError(
                f'{self.source_name}: truncated {self.spec.label} textures lump ({len(mt)} bytes)'
            )
        count = struct.unpack_from('<i', mt, 0)[0]
        if count < 0 or 4 + 4 * count > len(mt):
            raise BSPError(
                f'{self.source_name}: invalid {self.spec.label} miptex count {count} '
                f'for lump size {len(mt)}'
            )
        offsets = struct.unpack_from(f'<{count}i', mt, 4)
        names = []
        for ofs in offsets:
            if ofs < 0:
                names.append('')
                continue
            if ofs + 16 > len(mt):
                raise BSPError(
                    f'{self.source_name}: {self.spec.label} miptex offset {ofs} out of range ({len(mt)})'
                )
            names.append(bytes(mt[ofs:ofs + 16]).split(b'\0', 1)[0].decode('latin1'))
        return names

    # -------------------------------------------------------------- Q2 lumps
    @cached_property
    def leaffaces(self) -> np.ndarray:
        return self._structured_view('leaffaces')

    @cached_property
    def leafbrushes(self) -> np.ndarray:
        return self._structured_view('leafbrushes')

    @cached_property
    def brushes(self) -> np.ndarray:
        return self._structured_view('brushes')

    @cached_property
    def brushsides(self) -> np.ndarray:
        return self._structured_view('brushsides')

    @cached_property
    def areas(self) -> np.ndarray:
        return self._structured_view('areas')

    @cached_property
    def areaportals(self) -> np.ndarray:
        return self._structured_view('areaportals')

    def texinfo_names(self) -> list[str]:
        """Return decoded texture names for Q2 texinfo entries (or Q1 miptex names via texinfo)."""
        if self.spec.is_q2:
            return [bytes(raw).split(b'\0', 1)[0].decode('latin1') for raw in self.texinfo['texture']]
        names = self.miptex_names()
        return [names[m] if 0 <= m < len(names) else '' for m in self.texinfo['miptex']]

    # -------------------------------------------------------------- geometry helpers
    def face_vertex_indices(self, face_index: int) -> np.ndarray:
        """Return vertex indices around `face_index` in winding order."""
        f = self.faces[face_index]
        fe = int(f['firstedge'])
        ne = int(f['numedges'])
        if fe < 0 or ne < 0 or fe + ne > len(self.surfedges):
            raise BSPError(
                f'{self.source_name}: face {face_index} surfedges [{fe}:{fe + ne}] '
                f'out of range ({len(self.surfedges)})'
            )
        se = self.surfedges[fe:fe + ne]
        ed = self.edges
        return np.where(se >= 0, ed[np.maximum(se, 0), 0], ed[np.maximum(-se, 0), 1])

    def face_vertices(self, face_index: int) -> np.ndarray:
        """Return `(numedges, 3)` float64 vertex coordinates for `face_index`."""
        return self.vertices[self.face_vertex_indices(face_index)].astype(np.float64)

    # -------------------------------------------------------------- Numba collision arrays
    def collision_arrays(self) -> Q1CollisionArrays | Q2CollisionArrays:
        """Return flat C-contiguous primitive arrays ready for Numba `@njit` collision kernels."""
        if self.spec.is_q2:
            return self.q2_collision_arrays()
        return self.q1_collision_arrays()

    def q1_collision_arrays(self) -> Q1CollisionArrays:
        if not self.spec.is_q1:
            raise UnsupportedBSPVersionError(
                f'{self.source_name}: Q1 collision arrays require BSP29/BSP2 (got {self.spec.label})'
            )
        pl = self.planes
        nd = self.nodes
        lf = self.leaves
        cn = self.clipnodes
        ti = self.texinfo
        md = self.models
        cchild = (
            decode_bsp29_clipnode_children(cn['children'])
            if self.spec.format == FORMAT_BSP29
            else np.array(cn['children'], dtype=np.int64, order='C', copy=True)
        )
        return Q1CollisionArrays(
            plane_normals=np.array(pl['normal'], dtype=np.float64, order='C', copy=True),
            plane_dists=np.array(pl['dist'], dtype=np.float64, order='C', copy=True),
            plane_types=np.array(pl['type'], dtype=np.int32, order='C', copy=True),
            node_planes=np.array(nd['planenum'], dtype=np.int64, order='C', copy=True),
            node_children=np.array(nd['children'], dtype=np.int64, order='C', copy=True),
            leaf_contents=np.array(lf['contents'], dtype=np.int64, order='C', copy=True),
            clipnode_planes=np.array(cn['planenum'], dtype=np.int64, order='C', copy=True),
            clipnode_children=cchild,
            texinfo_flags=np.array(ti['flags'], dtype=np.int32, order='C', copy=True),
            model_headnodes=np.array(md['headnode'], dtype=np.int64, order='C', copy=True),
        )

    def q2_collision_arrays(self) -> Q2CollisionArrays:
        if not self.spec.is_q2:
            raise UnsupportedBSPVersionError(
                f'{self.source_name}: Q2 collision arrays require IBSP:38/QBSP:38 (got {self.spec.label})'
            )
        pl = self.planes
        nd = self.nodes
        lf = self.leaves
        lb = self.leafbrushes
        br = self.brushes
        bs = self.brushsides
        ti = self.texinfo
        md = self.models
        return Q2CollisionArrays(
            plane_normals=np.array(pl['normal'], dtype=np.float64, order='C', copy=True),
            plane_dists=np.array(pl['dist'], dtype=np.float64, order='C', copy=True),
            plane_types=np.array(pl['type'], dtype=np.int32, order='C', copy=True),
            node_planes=np.array(nd['planenum'], dtype=np.int32, order='C', copy=True),
            node_children=np.array(nd['children'], dtype=np.int32, order='C', copy=True),
            leaf_contents=np.array(lf['contents'], dtype=np.int32, order='C', copy=True),
            leaf_clusters=np.array(lf['cluster'], dtype=np.int32, order='C', copy=True),
            leaf_areas=np.array(lf['area'], dtype=np.int32, order='C', copy=True),
            leaf_firstbrush=np.array(lf['firstleafbrush'], dtype=np.int32, order='C', copy=True),
            leaf_numbrushes=np.array(lf['numleafbrushes'], dtype=np.int32, order='C', copy=True),
            leafbrushes=np.array(lb, dtype=np.int32, order='C', copy=True),
            brush_firstside=np.array(br['firstside'], dtype=np.int32, order='C', copy=True),
            brush_numsides=np.array(br['numsides'], dtype=np.int32, order='C', copy=True),
            brush_contents=np.array(br['contents'], dtype=np.int32, order='C', copy=True),
            brushside_planes=np.array(bs['planenum'], dtype=np.int32, order='C', copy=True),
            brushside_texinfo=np.array(bs['texinfo'], dtype=np.int32, order='C', copy=True),
            texinfo_flags=np.array(ti['flags'], dtype=np.int32, order='C', copy=True),
            model_headnodes=np.array(md['headnode'], dtype=np.int32, order='C', copy=True),
        )


def read_bsp(path, *, allowed=None) -> BSPFile:
    """Load and parse a BSP file from disk (BSP29, BSP2, BSP2-RMQ, IBSP:38, or QBSP:38)."""
    return BSPFile.from_file(path, allowed=allowed)
