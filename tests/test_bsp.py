"""Tests for qmap/bsp.py (BSP29, BSP2, BSP2-RMQ, IBSP 38, QBSP 38) and all six BSP loaders."""

import importlib.util
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import warnings

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
QMAP_DIR = REPO_ROOT / 'qmap'
if str(QMAP_DIR) not in sys.path:
    sys.path.insert(0, str(QMAP_DIR))

import bsp  # noqa: E402
import render  # noqa: E402
import texcheck  # noqa: E402

HAS_NUMBA = importlib.util.find_spec('numba') is not None
HAS_SCIPY = importlib.util.find_spec('scipy') is not None


# ------------------------------------------------------------------ synthetic BSP builders
def _pack_lumps(header_prefix: bytes, lumps: list[bytes]) -> bytes:
    """Pack a Q1 (15-lump) or Q2 (19-lump) BSP binary in memory."""
    dir_size = len(lumps) * 8
    offset = len(header_prefix) + dir_size
    directory = bytearray()
    payload = bytearray()
    for blob in lumps:
        # 4-byte align lump starts like real compilers
        pad = (-offset) & 3
        if pad:
            payload.extend(b'\x00' * pad)
            offset += pad
        directory.extend(struct.pack('<ii', offset, len(blob)))
        payload.extend(blob)
        offset += len(blob)
    return header_prefix + bytes(directory) + bytes(payload)


def build_synthetic_ibsp38(*, qbism: bool = False) -> bytes:
    """Build a valid self-contained IBSP 38 (or Qbism QBSP 38) binary in memory (no id assets)."""
    entities = (
        '{\n'
        '"classname" "worldspawn"\n'
        '"sky" "unit1_"\n'
        '"message" "Synthetic Q2 Room"\n'
        '}\n'
        '{\n'
        '"classname" "info_player_start"\n'
        '"origin" "64 64 24"\n'
        '}\n'
        '{\n'
        '"classname" "info_player_deathmatch"\n'
        '"origin" "64 64 24"\n'
        '"angle" "90"\n'
        '}\n'
        '{\n'
        '"classname" "weapon_railgun"\n'
        '"origin" "128 64 15"\n'
        '}\n\x00'
    ).encode('latin1')

    # 3 planes: 20 bytes each (<3f f i)
    planes = b''.join([
        struct.pack('<3ffi', 0.0, 0.0, 1.0, 0.0, 2),      # z = 0 floor
        struct.pack('<3ffi', 1.0, 0.0, 0.0, 128.0, 0),    # x = 128 east wall
        struct.pack('<3ffi', 0.0, 1.0, 0.0, 64.0, 1),     # y = 64 north wall
    ])

    # 4 vertices forming a 128x64 floor quad: 12 bytes each (<3f)
    vertices = b''.join([
        struct.pack('<3f', 0.0, 0.0, 0.0),
        struct.pack('<3f', 128.0, 0.0, 0.0),
        struct.pack('<3f', 128.0, 64.0, 0.0),
        struct.pack('<3f', 0.0, 64.0, 0.0),
    ])

    # Visibility: 1 cluster, minimal header + 1 vis byte
    visibility = struct.pack('<iii', 1, 12, 12) + b'\x01'

    # 1 node: IBSP38 28 bytes (<i 2i 3h 3h HH), QBSP38 44 bytes (<i 2i 3f 3f II)
    if qbism:
        nodes = struct.pack('<iii3f3fII', 0, -1, -2, 0.0, 0.0, 0.0, 128.0, 64.0, 128.0, 0, 1)
    else:
        nodes = struct.pack('<iii3h3hHH', 0, -1, -2, 0, 0, 0, 128, 64, 128, 0, 1)

    # 2 texinfos: 76 bytes each (<8f ii 32s i)
    def _q2_texinfo(name: str, flags: int, value: int, next_ti: int = -1) -> bytes:
        raw_name = name.encode('ascii')[:31].ljust(32, b'\x00')
        return struct.pack(
            '<8fii32si',
            1.0, 0.0, 0.0, 0.0,
            0.0, -1.0, 0.0, 0.0,
            flags, value, raw_name, next_ti,
        )

    texinfo = b''.join([
        _q2_texinfo('bktex/floor_a', 0, 0, -1),
        _q2_texinfo('bktex/lamp_a', 1, 300, -1),  # SURF_LIGHT = 1, value = 300
    ])

    # 1 face: IBSP38 20 bytes (<H h i h h 4B i), QBSP38 28 bytes (<I i i i i 4B i)
    if qbism:
        faces = struct.pack('<Iiiii4Bi', 0, 0, 0, 4, 1, 0, 255, 255, 255, 0)
    else:
        faces = struct.pack('<Hhihh4Bi', 0, 0, 0, 4, 1, 0, 255, 255, 255, 0)

    # RGB lighting: 4 luxels * 3 bytes = 12 bytes
    lighting = bytes([20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240])

    # 2 leaves: leaf 0 (solid), leaf 1 (empty with 1 face, 2 leafbrushes)
    # IBSP38 28 bytes (<i hh 3h 3h HHHH), QBSP38 52 bytes (<i ii 3f 3f IIII)
    if qbism:
        leaves = b''.join([
            struct.pack('<iii3f3fIIII', 1, -1, 0, 0.0, 0.0, -16.0, 128.0, 64.0, 0.0, 0, 0, 0, 1),
            struct.pack('<iii3f3fIIII', 0, 0, 1, 0.0, 0.0, 0.0, 128.0, 64.0, 128.0, 0, 1, 1, 1),
        ])
        leaffaces = struct.pack('<I', 0)
        leafbrushes = struct.pack('<II', 0, 1)
        # 5 edges (index 0 unused): 8 bytes each (<II)
        edges = b''.join([
            struct.pack('<II', 0, 0),
            struct.pack('<II', 0, 1),
            struct.pack('<II', 1, 2),
            struct.pack('<II', 3, 2),  # reversed in surfedges as -3
            struct.pack('<II', 3, 0),
        ])
    else:
        leaves = b''.join([
            struct.pack('<ihh3h3hHHHH', 1, -1, 0, 0, 0, -16, 128, 64, 0, 0, 0, 0, 1),
            struct.pack('<ihh3h3hHHHH', 0, 0, 1, 0, 0, 0, 128, 64, 128, 0, 1, 1, 1),
        ])
        leaffaces = struct.pack('<H', 0)
        leafbrushes = struct.pack('<HH', 0, 1)
        # 5 edges (index 0 unused): 4 bytes each (<HH)
        edges = b''.join([
            struct.pack('<HH', 0, 0),
            struct.pack('<HH', 0, 1),
            struct.pack('<HH', 1, 2),
            struct.pack('<HH', 3, 2),  # reversed in surfedges as -3
            struct.pack('<HH', 3, 0),
        ])

    # 4 surfedges: 4 bytes each (<i)
    surfedges = struct.pack('<4i', 1, 2, -3, 4)

    # 1 model: 48 bytes (<3f 3f 3f iii)
    models = struct.pack('<3f3f3fiii', 0.0, 0.0, -16.0, 128.0, 64.0, 128.0, 0.0, 0.0, 0.0, 0, 0, 1)

    # 2 brushes: 12 bytes each (<iii): firstside, numsides, contents
    brushes = b''.join([
        struct.pack('<iii', 0, 2, 1),            # CONTENTS_SOLID
        struct.pack('<iii', 2, 1, 0x08000040),   # CONTENTS_MIST | CONTENTS_DETAIL
    ])

    # 3 brushsides: IBSP38 4 bytes (<Hh), QBSP38 8 bytes (<Ii) — includes texinfo = -1 bevel!
    if qbism:
        brushsides = b''.join([
            struct.pack('<Ii', 0, 0),
            struct.pack('<Ii', 1, -1),
            struct.pack('<Ii', 2, 1),
        ])
    else:
        brushsides = b''.join([
            struct.pack('<Hh', 0, 0),
            struct.pack('<Hh', 1, -1),
            struct.pack('<Hh', 2, 1),
        ])

    pop = b''

    # 2 areas: 8 bytes each (<ii): numareaportals, firstareaportal
    areas = b''.join([
        struct.pack('<ii', 0, 0),
        struct.pack('<ii', 1, 0),
    ])

    # 1 areaportal: 8 bytes (<ii): portalnum, otherarea
    areaportals = struct.pack('<ii', 7, 1)

    magic = b'QBSP' if qbism else b'IBSP'
    header = magic + struct.pack('<i', 38)
    lumps = [
        entities,     # 0
        planes,       # 1
        vertices,     # 2
        visibility,   # 3
        nodes,        # 4
        texinfo,      # 5
        faces,        # 6
        lighting,     # 7
        leaves,       # 8
        leaffaces,    # 9
        leafbrushes,  # 10
        edges,        # 11
        surfedges,    # 12
        models,       # 13
        brushes,      # 14
        brushsides,   # 15
        pop,          # 16
        areas,        # 17
        areaportals,  # 18
    ]
    return _pack_lumps(header, lumps)


def build_synthetic_q1(*, bsp2: bool = False, rmq: bool = False, entities_text: str | None = None) -> bytes:
    """Build a minimal valid BSP29, BSP2, or BSP2-RMQ binary in memory."""
    if entities_text is None:
        entities_text = (
            '{\n"classname" "worldspawn"\n}\n'
            '{\n"classname" "info_player_deathmatch"\n"origin" "32 32 24"\n}\n\x00'
        )
    entities = entities_text.encode('latin1')

    # 1 plane: z = 0
    planes = struct.pack('<3ffi', 0.0, 0.0, 1.0, 0.0, 2)

    # 1 miptex: 'stone_a', 2x2
    miptex_hdr = struct.pack('<16sII4I', b'stone_a'.ljust(16, b'\x00'), 2, 2, 40, 0, 0, 0)
    miptex_pix = bytes([16, 17, 18, 19])
    textures = struct.pack('<ii', 1, 8) + miptex_hdr + miptex_pix

    vertices = b''.join([
        struct.pack('<3f', 0.0, 0.0, 0.0),
        struct.pack('<3f', 64.0, 0.0, 0.0),
        struct.pack('<3f', 64.0, 64.0, 0.0),
        struct.pack('<3f', 0.0, 64.0, 0.0),
    ])
    visibility = b'\xff'
    texinfo = struct.pack('<8fii', 1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0, 0)
    lighting = bytes([96] * 4)
    surfedges = struct.pack('<4i', 1, 2, 3, 4)
    models = struct.pack(
        '<3f3f3f4iiii',
        0.0, 0.0, 0.0, 64.0, 64.0, 64.0, 0.0, 0.0, 0.0,
        0, 0, -1, -1, 1, 0, 1,
    )

    if bsp2 or rmq:
        if rmq:
            nodes = struct.pack('<iii3h3hII', 0, -2, -1, 0, 0, 0, 64, 64, 64, 0, 1)
            leaves = b''.join([
                struct.pack('<ii3h3hII4B', -2, -1, 0, 0, -16, 64, 64, 0, 0, 0, 0, 0, 0, 0),
                struct.pack('<ii3h3hII4B', -1, 0, 0, 0, 0, 64, 64, 64, 0, 1, 0, 0, 0, 0),
            ])
            header = b'2PSB'
        else:
            nodes = struct.pack('<iii3f3fII', 0, -2, -1, 0.0, 0.0, 0.0, 64.0, 64.0, 64.0, 0, 1)
            leaves = b''.join([
                struct.pack('<ii3f3fII4B', -2, -1, 0.0, 0.0, -16.0, 64.0, 64.0, 0.0, 0, 0, 0, 0, 0, 0),
                struct.pack('<ii3f3fII4B', -1, 0, 0.0, 0.0, 0.0, 64.0, 64.0, 64.0, 0, 1, 0, 0, 0, 0),
            ])
            header = b'BSP2'
        faces = struct.pack('<iiiii4Bi', 0, 0, 0, 4, 0, 0, 255, 255, 255, 0)
        clipnodes = struct.pack('<iii', 0, -1, -2)
        marksurfaces = struct.pack('<I', 0)
        edges = b''.join([
            struct.pack('<II', 0, 0),
            struct.pack('<II', 0, 1),
            struct.pack('<II', 1, 2),
            struct.pack('<II', 2, 3),
            struct.pack('<II', 3, 0),
        ])
    else:
        header = struct.pack('<i', 29)
        nodes = struct.pack('<ihh3h3hHH', 0, -2, -1, 0, 0, 0, 64, 64, 64, 0, 1)
        faces = struct.pack('<Hhihh4Bi', 0, 0, 0, 4, 0, 0, 255, 255, 255, 0)
        clipnodes = struct.pack('<ihh', 0, -1, -2)
        leaves = b''.join([
            struct.pack('<ii3h3hHH4B', -2, -1, 0, 0, -16, 64, 64, 0, 0, 0, 0, 0, 0, 0),
            struct.pack('<ii3h3hHH4B', -1, 0, 0, 0, 0, 64, 64, 64, 0, 1, 0, 0, 0, 0),
        ])
        marksurfaces = struct.pack('<H', 0)
        edges = b''.join([
            struct.pack('<HH', 0, 0),
            struct.pack('<HH', 0, 1),
            struct.pack('<HH', 1, 2),
            struct.pack('<HH', 2, 3),
            struct.pack('<HH', 3, 0),
        ])

    lumps = [
        entities,      # 0
        planes,        # 1
        textures,      # 2
        vertices,      # 3
        visibility,    # 4
        nodes,         # 5
        texinfo,       # 6
        faces,         # 7
        lighting,      # 8
        clipnodes,     # 9
        leaves,        # 10
        marksurfaces,  # 11
        edges,         # 12
        surfedges,     # 13
        models,        # 14
    ]
    return _pack_lumps(header, lumps)


# ------------------------------------------------------------------ tests
class TestBSPReader(unittest.TestCase):
    def test_synthetic_ibsp38_lump_sizes_counts_and_values(self):
        raw = build_synthetic_ibsp38(qbism=False)
        parsed = bsp.BSPFile.from_bytes(raw, path='synthetic_q2.bsp')

        self.assertEqual(parsed.spec, bsp.IBSP38)
        self.assertEqual(parsed.format, bsp.FORMAT_IBSP38)
        self.assertEqual(parsed.game, 'q2')
        self.assertEqual(parsed.version, 38)
        self.assertEqual(parsed.version_label, 'IBSP:38')
        self.assertEqual(len(parsed.lump_names), 19)

        # Verify record sizes from QUAKE2_SPIKE.md section 8 (and Qbism contrast for edges)
        expected_sizes = {
            'planes': 20,
            'vertices': 12,
            'nodes': 28,
            'texinfo': 76,
            'faces': 20,
            'leaves': 28,
            'leaffaces': 2,
            'leafbrushes': 2,
            'edges': 4,        # vanilla IBSP 38: uint16 pairs, 4 bytes each
            'surfedges': 4,
            'models': 48,
            'brushes': 12,
            'brushsides': 4,
            'areas': 8,
            'areaportals': 8,
        }
        for lump_name, expected_itemsize in expected_sizes.items():
            arr = getattr(parsed, lump_name)
            actual_record_bytes = len(parsed.lump_view(lump_name)) // len(arr)
            self.assertEqual(
                actual_record_bytes,
                expected_itemsize,
                f'IBSP38 lump {lump_name!r} record size mismatch',
            )
            self.assertEqual(
                bsp.LUMP_DTYPES[bsp.FORMAT_IBSP38][lump_name].itemsize,
                expected_itemsize,
            )

        # Verify lump counts
        self.assertEqual(len(parsed.planes), 3)
        self.assertEqual(len(parsed.vertices), 4)
        self.assertEqual(len(parsed.nodes), 1)
        self.assertEqual(len(parsed.texinfo), 2)
        self.assertEqual(len(parsed.faces), 1)
        self.assertEqual(len(parsed.leaves), 2)
        self.assertEqual(len(parsed.leaffaces), 1)
        self.assertEqual(len(parsed.leafbrushes), 2)
        self.assertEqual(len(parsed.edges), 5)
        self.assertEqual(len(parsed.surfedges), 4)
        self.assertEqual(len(parsed.models), 1)
        self.assertEqual(len(parsed.brushes), 2)
        self.assertEqual(len(parsed.brushsides), 3)
        self.assertEqual(len(parsed.areas), 2)
        self.assertEqual(len(parsed.areaportals), 1)
        self.assertEqual(len(parsed.lighting), 12)

        # Verify known values
        self.assertEqual(len(parsed.entities), 4)
        self.assertEqual(parsed.entities[0]['sky'], 'unit1_')
        self.assertEqual(parsed.entities[1]['classname'], 'info_player_start')
        self.assertEqual(parsed.entities[3]['classname'], 'weapon_railgun')

        np.testing.assert_allclose(parsed.planes[1]['normal'], [1.0, 0.0, 0.0])
        self.assertAlmostEqual(float(parsed.planes[1]['dist']), 128.0)
        self.assertEqual(int(parsed.planes[1]['type']), 0)

        np.testing.assert_allclose(parsed.vertices[2], [128.0, 64.0, 0.0])
        self.assertEqual(parsed.edges.dtype, np.dtype('<u2'))
        self.assertEqual(parsed.edges.shape, (5, 2))
        np.testing.assert_array_equal(parsed.edges[3], [3, 2])
        np.testing.assert_array_equal(parsed.surfedges, [1, 2, -3, 4])

        # Face winding respects negative surfedge (-3 -> edge 3 reversed -> vertex 2)
        face_verts = parsed.face_vertices(0)
        np.testing.assert_allclose(
            face_verts,
            [[0.0, 0.0, 0.0], [128.0, 0.0, 0.0], [128.0, 64.0, 0.0], [0.0, 64.0, 0.0]],
        )

        self.assertEqual(parsed.texinfo_names(), ['bktex/floor_a', 'bktex/lamp_a'])
        self.assertEqual(int(parsed.texinfo[1]['flags']), 1)
        self.assertEqual(int(parsed.texinfo[1]['value']), 300)
        self.assertEqual(int(parsed.texinfo[1]['nexttexinfo']), -1)

        # Brushes, signed brushsides (including texinfo=-1), models, areas, areaportals
        self.assertEqual(int(parsed.brushes[0]['contents']), 1)
        self.assertEqual(int(parsed.brushes[1]['contents']), 0x08000040)
        self.assertEqual(int(parsed.brushsides[1]['planenum']), 1)
        self.assertEqual(int(parsed.brushsides[1]['texinfo']), -1)
        self.assertEqual(int(parsed.models[0]['headnode']), 0)
        self.assertEqual(int(parsed.models[0]['numfaces']), 1)
        self.assertEqual(int(parsed.areas[1]['numareaportals']), 1)
        self.assertEqual(int(parsed.areaportals[0]['portalnum']), 7)
        self.assertEqual(int(parsed.areaportals[0]['otherarea']), 1)

        # Lump access by name & aliases; Q1-only lumps raise KeyError
        self.assertEqual(parsed.lump('vertexes'), parsed.lump('vertices'))
        self.assertEqual(parsed.lump('leafs'), parsed.lump('leaves'))
        self.assertEqual(parsed.lump('texinfos'), parsed.lump('texinfo'))
        self.assertTrue(parsed.has_lump('brushes'))
        self.assertFalse(parsed.has_lump('clipnodes'))
        with self.assertRaises(KeyError):
            parsed.lump('clipnodes')

    def test_qbism_qbsp38_uses_8_byte_edges_and_32_bit_indices(self):
        raw = build_synthetic_ibsp38(qbism=True)
        parsed = bsp.BSPFile.from_bytes(raw, path='synthetic_qbism.bsp')

        self.assertEqual(parsed.spec, bsp.QBSP38)
        self.assertTrue(parsed.spec.is_q2)
        self.assertTrue(parsed.spec.is_qbism)
        self.assertEqual(parsed.version_label, 'QBSP:38')

        # 8-byte edges distinguish Qbism from vanilla IBSP 38 (4-byte edges)
        self.assertEqual(parsed.edges.dtype, np.dtype('<u4'))
        self.assertEqual(parsed.edges.shape, (5, 2))
        self.assertEqual(len(parsed.lump_view('edges')) // len(parsed.edges), 8)
        self.assertEqual(len(parsed.lump_view('brushsides')) // len(parsed.brushsides), 8)
        self.assertEqual(len(parsed.lump_view('nodes')) // len(parsed.nodes), 44)
        self.assertEqual(len(parsed.lump_view('leaves')) // len(parsed.leaves), 52)
        self.assertEqual(len(parsed.lump_view('faces')) // len(parsed.faces), 28)

        # Values match vanilla IBSP38
        self.assertEqual(int(parsed.brushsides[1]['texinfo']), -1)
        np.testing.assert_allclose(
            parsed.face_vertices(0),
            [[0.0, 0.0, 0.0], [128.0, 0.0, 0.0], [128.0, 64.0, 0.0], [0.0, 64.0, 0.0]],
        )

    def test_q2_collision_arrays_are_flat_contiguous_and_numba_ready(self):
        for qbism in (False, True):
            with self.subTest(qbism=qbism):
                parsed = bsp.BSPFile.from_bytes(build_synthetic_ibsp38(qbism=qbism))
                col = parsed.collision_arrays()
                self.assertIsInstance(col, bsp.Q2CollisionArrays)

                for field_name in col.__dataclass_fields__:
                    arr = getattr(col, field_name)
                    self.assertIsInstance(arr, np.ndarray, field_name)
                    self.assertTrue(arr.flags.c_contiguous, f'{field_name} must be C-contiguous')
                    self.assertTrue(arr.flags.writeable, f'{field_name} must be writable')
                    self.assertIsNone(arr.dtype.fields, f'{field_name} must be a flat primitive array')

                self.assertEqual(col.plane_normals.shape, (3, 3))
                self.assertEqual(col.plane_normals.dtype, np.float64)
                self.assertEqual(col.plane_dists.shape, (3,))
                self.assertEqual(col.plane_dists.dtype, np.float64)
                self.assertEqual(col.node_planes.shape, (1,))
                self.assertEqual(col.node_children.shape, (1, 2))
                np.testing.assert_array_equal(col.node_children[0], [-1, -2])
                np.testing.assert_array_equal(col.leaf_contents, [1, 0])
                np.testing.assert_array_equal(col.leaf_firstbrush, [0, 1])
                np.testing.assert_array_equal(col.leaf_numbrushes, [1, 1])
                np.testing.assert_array_equal(col.leafbrushes, [0, 1])
                np.testing.assert_array_equal(col.brush_firstside, [0, 2])
                np.testing.assert_array_equal(col.brush_numsides, [2, 1])
                np.testing.assert_array_equal(col.brush_contents, [1, 0x08000040])
                np.testing.assert_array_equal(col.brushside_planes, [0, 1, 2])
                np.testing.assert_array_equal(col.brushside_texinfo, [0, -1, 1])
                np.testing.assert_array_equal(col.texinfo_flags, [0, 1])
                np.testing.assert_array_equal(col.model_headnodes, [0])

                if HAS_NUMBA:
                    from numba import float64, int32, njit

                    @njit((
                        int32[::1], int32[::1], int32[:, ::1], float64[:, ::1], float64[::1],
                        int32[::1], int32[::1], int32[::1], int32[::1],
                        int32[::1], int32[::1], int32[::1],
                        int32[::1], int32[::1], int32[::1],
                        float64, float64, float64,
                    ))
                    def _point_leaf_contents(
                        model_headnodes, node_planes, node_children, plane_normals, plane_dists,
                        leaf_contents, leaf_firstbrush, leaf_numbrushes, leafbrushes,
                        brush_firstside, brush_numsides, brush_contents,
                        brushside_planes, brushside_texinfo, texinfo_flags,
                        x, y, z,
                    ):
                        n = model_headnodes[0]
                        while n >= 0:
                            p = node_planes[n]
                            d = (
                                plane_normals[p, 0] * x
                                + plane_normals[p, 1] * y
                                + plane_normals[p, 2] * z
                                - plane_dists[p]
                            )
                            n = node_children[n, 0] if d >= 0.0 else node_children[n, 1]
                        leaf = -1 - n
                        fb = leaf_firstbrush[leaf]
                        nb = leaf_numbrushes[leaf]
                        total_flags = 0
                        for k in range(fb, fb + nb):
                            b = leafbrushes[k]
                            fs = brush_firstside[b]
                            ns = brush_numsides[b]
                            for s in range(fs, fs + ns):
                                ti = brushside_texinfo[s]
                                if ti >= 0:
                                    total_flags |= texinfo_flags[ti]
                        return leaf_contents[leaf], total_flags

                    cont, flags = _point_leaf_contents(
                        col.model_headnodes,
                        col.node_planes, col.node_children,
                        col.plane_normals, col.plane_dists,
                        col.leaf_contents, col.leaf_firstbrush, col.leaf_numbrushes,
                        col.leafbrushes, col.brush_firstside, col.brush_numsides,
                        col.brush_contents, col.brushside_planes, col.brushside_texinfo,
                        col.texinfo_flags,
                        64.0, 32.0, -4.0,
                    )
                    self.assertEqual(cont, 0)
                    self.assertEqual(flags, 1)

    def test_bsp29_bsp2_and_bsp2rmq_detection_and_views(self):
        for label, kwargs, exp_spec, exp_edge_bytes, exp_clip_bytes in (
            ('bsp29', {}, bsp.BSP29, 4, 8),
            ('bsp2', {'bsp2': True}, bsp.BSP2, 8, 12),
            ('bsp2rmq', {'rmq': True}, bsp.BSP2RMQ, 8, 12),
        ):
            with self.subTest(fmt=label):
                raw = build_synthetic_q1(**kwargs)
                parsed = bsp.BSPFile.from_bytes(raw, path=f'test_{label}.bsp')
                self.assertEqual(parsed.spec, exp_spec)
                self.assertEqual(parsed.game, 'q1')
                self.assertEqual(len(parsed.lump_names), 15)
                self.assertEqual(len(parsed.models), 1)
                self.assertEqual(len(parsed.clipnodes), 1)
                self.assertEqual(len(parsed.lump_view('models')), 64)
                self.assertEqual(len(parsed.lump_view('clipnodes')), exp_clip_bytes)
                self.assertEqual(len(parsed.lump_view('edges')) // len(parsed.edges), exp_edge_bytes)
                self.assertEqual(parsed.miptex_names(), ['stone_a'])
                tex = parsed.parse_miptex(include_pixels=True)
                self.assertEqual(tex[0][0], 'stone_a')
                self.assertEqual(tex[0][1].shape, (2, 2))
                col = parsed.collision_arrays()
                self.assertIsInstance(col, bsp.Q1CollisionArrays)
                for field_name in col.__dataclass_fields__:
                    arr = getattr(col, field_name)
                    self.assertIsInstance(arr, np.ndarray, field_name)
                    self.assertTrue(arr.flags.c_contiguous, f'{field_name} must be C-contiguous')
                    self.assertTrue(arr.flags.writeable, f'{field_name} must be writable')
                    self.assertIsNone(arr.dtype.fields, f'{field_name} must be a flat primitive array')
                np.testing.assert_array_equal(col.clipnode_children[0], [-1, -2])
                np.testing.assert_array_equal(col.model_headnodes[0], [0, 0, -1, -1])

    def test_bsp29_extended_clipnode_children_up_to_0xfff0(self):
        # Extended BSP29 (ericw-tools) uses unsigned 16-bit clipnode children for 0..0xFFEF (65,520 nodes)
        # and keeps 0xFFF0..0xFFFF (-16..-1) as negative CONTENTS_* leaves.
        raw_bsp29 = bytearray(build_synthetic_q1())
        parsed0 = bsp.BSPFile.from_bytes(raw_bsp29)
        lumps = [parsed0.lump(name) for name in parsed0.lump_names]
        # Pack raw 16-bit children: (0, 32767), (32768, 33000), (65519, 0xFFF0=-16), (-2, -1)
        lumps[9] = b''.join([
            struct.pack('<iHH', 0, 0, 32767),
            struct.pack('<iHH', 0, 32768, 33000),
            struct.pack('<iHH', 0, 0xFFEF, 0xFFF0),
            struct.pack('<ihh', 0, -2, -1),
        ])
        ext_bsp29 = _pack_lumps(struct.pack('<i', 29), lumps)
        parsed = bsp.BSPFile.from_bytes(ext_bsp29, path='extended_clipnodes.bsp')
        col = parsed.collision_arrays()
        self.assertTrue(col.clipnode_children.flags.c_contiguous)
        self.assertTrue(col.clipnode_children.flags.writeable)
        np.testing.assert_array_equal(
            col.clipnode_children,
            [
                [0, 32767],
                [32768, 33000],
                [65519, -16],
                [-2, -1],
            ],
        )

        # texcheck.bsp_data also decodes extended BSP29 clipnode children
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'extended_clipnodes.bsp'
            p.write_bytes(ext_bsp29)
            _, tc_clipnodes, _ = texcheck.bsp_data(p)
            self.assertEqual(
                tc_clipnodes,
                [
                    (0, 0, 32767),
                    (0, 32768, 33000),
                    (0, 65519, -16),
                    (0, -2, -1),
                ],
            )

        # BSP2 32-bit clipnode children remain signed int32 without 16-bit remapping
        parsed_bsp2_0 = bsp.BSPFile.from_bytes(build_synthetic_q1(bsp2=True))
        lumps2 = [parsed_bsp2_0.lump(name) for name in parsed_bsp2_0.lump_names]
        lumps2[9] = struct.pack('<iii', 0, 100000, -17)
        ext_bsp2 = _pack_lumps(b'BSP2', lumps2)
        col2 = bsp.BSPFile.from_bytes(ext_bsp2, path='bsp2_clipnodes.bsp').collision_arrays()
        np.testing.assert_array_equal(col2.clipnode_children, [[100000, -17]])

    def test_version_detection_from_file_and_fast_read_entities(self):
        with tempfile.TemporaryDirectory() as td:
            q2_path = Path(td) / 'room_q2.bsp'
            q2_path.write_bytes(build_synthetic_ibsp38())
            self.assertEqual(bsp.detect_version(q2_path), bsp.IBSP38)
            self.assertEqual(bsp.BSPFile(q2_path).spec, bsp.IBSP38)
            ents = bsp.read_entities(q2_path)
            self.assertEqual(ents[0]['message'], 'Synthetic Q2 Room')
            self.assertEqual(ents[3]['classname'], 'weapon_railgun')

            q1_path = Path(td) / 'room_q1.bsp'
            q1_path.write_bytes(build_synthetic_q1())
            self.assertEqual(bsp.detect_version(q1_path), bsp.BSP29)
            self.assertEqual(bsp.read_entities(q1_path)[1]['classname'], 'info_player_deathmatch')

    def test_error_messages_name_file_and_version_without_assertion_error(self):
        with tempfile.TemporaryDirectory() as td:
            cases = [
                ('hl_v30.bsp', struct.pack('<i', 30) + b'\x00' * 120, '30'),
                ('q3_v46.bsp', b'IBSP' + struct.pack('<i', 46) + b'\x00' * 152, 'IBSP:46'),
                ('wad_file.bsp', b'WAD2' + b'\x00' * 120, 'WAD2'),
            ]
            for filename, payload, expected_ver in cases:
                with self.subTest(filename=filename):
                    p = Path(td) / filename
                    p.write_bytes(payload)
                    with self.assertRaises(bsp.UnsupportedBSPVersionError) as ctx:
                        bsp.read_bsp(p)
                    msg = str(ctx.exception)
                    self.assertIn(filename, msg)
                    self.assertIn(expected_ver, msg)

            # Truncated header
            short = Path(td) / 'truncated.bsp'
            short.write_bytes(b'IB')
            with self.assertRaises(bsp.BSPError) as ctx:
                bsp.read_bsp(short)
            self.assertIn('truncated.bsp', str(ctx.exception))

            # Out-of-bounds lump
            bad_lump = bytearray(build_synthetic_ibsp38())
            struct.pack_into('<ii', bad_lump, 8 + 14 * 8, 999999, 12)  # brushes lump out of range
            bad_path = Path(td) / 'bad_lump.bsp'
            bad_path.write_bytes(bad_lump)
            with self.assertRaises(bsp.BSPError) as ctx:
                bsp.read_bsp(bad_path)
            msg = str(ctx.exception)
            self.assertIn('bad_lump.bsp', msg)
            self.assertIn('brushes', msg)

            # Misaligned structured lump length
            bad_size = bytearray(build_synthetic_ibsp38())
            ofs, _ = struct.unpack_from('<ii', bad_size, 8 + 14 * 8)
            struct.pack_into('<ii', bad_size, 8 + 14 * 8, ofs, 5)  # not a multiple of 12
            parsed_bad = bsp.BSPFile.from_bytes(bad_size, path='bad_brush_size.bsp')
            with self.assertRaises(bsp.BSPError) as ctx:
                _ = parsed_bad.brushes
            self.assertIn('bad_brush_size.bsp', str(ctx.exception))
            self.assertIn('12', str(ctx.exception))

    def test_all_six_loaders_reject_unsupported_formats_with_file_and_version(self):
        with tempfile.TemporaryDirectory() as td:
            q2_path = Path(td) / 'sample_q2.bsp'
            q2_path.write_bytes(build_synthetic_ibsp38())
            qbsp_path = Path(td) / 'sample_qbsp.bsp'
            qbsp_path.write_bytes(build_synthetic_ibsp38(qbism=True))
            bsp2_path = Path(td) / 'sample_bsp2.bsp'
            bsp2_path.write_bytes(build_synthetic_q1(bsp2=True))
            bsp2rmq_path = Path(td) / 'sample_bsp2rmq.bsp'
            bsp2rmq_path.write_bytes(build_synthetic_q1(rmq=True))
            bad_ver_path = Path(td) / 'sample_v30.bsp'
            bad_ver_path.write_bytes(struct.pack('<i', 30) + b'\x00' * 120)

            # texcheck.bsp_data supports BSP29/BSP2/BSP2-RMQ and IBSP:38/QBSP:38, rejecting unknown versions
            for target_path, expected_fmt, expected_q2 in (
                (bsp2_path, 'bsp2', False),
                (bsp2rmq_path, 'bsp2rmq', False),
                (q2_path, 'ibsp38', True),
                (qbsp_path, 'qbsp38', True),
            ):
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    tb, _, _ = texcheck.bsp_data(target_path)
                self.assertEqual(tb.bsp_format, expected_fmt)
                self.assertEqual(tb.is_q2, expected_q2)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                with self.assertRaises(bsp.UnsupportedBSPVersionError) as ctx:
                    texcheck.bsp_data(bad_ver_path)
            self.assertEqual(caught, [], f'Unexpected warnings before format rejection: {caught}')
            self.assertNotIsInstance(ctx.exception, AssertionError)
            msg = str(ctx.exception)
            self.assertIn(bad_ver_path.name, msg)
            self.assertIn('30', msg)

            # render.BSP supports BSP29/BSP2/BSP2-RMQ and IBSP:38/QBSP:38, rejecting unknown versions
            for target_path, expected_fmt, expected_q2 in (
                (bsp2_path, 'bsp2', False),
                (bsp2rmq_path, 'bsp2rmq', False),
                (q2_path, 'ibsp38', True),
                (qbsp_path, 'qbsp38', True),
            ):
                rb = render.BSP(target_path, use_lit=False)
                self.assertEqual(rb.bsp_format, expected_fmt)
                self.assertEqual(rb.is_q2, expected_q2)
            with self.assertRaises(bsp.UnsupportedBSPVersionError) as ctx:
                render.BSP(bad_ver_path, use_lit=False)
            self.assertNotIsInstance(ctx.exception, AssertionError)
            self.assertIn(bad_ver_path.name, str(ctx.exception))
            self.assertIn('30', str(ctx.exception))

            bsp29_only_loaders = []
            if HAS_NUMBA:
                import combatprofile
                import ctfprofile
                import duelprofile
                import games
                import itemprofile
                import vprofile

                # vprofile.BSP, itemprofile, duelprofile, combatprofile, ctfprofile, and
                # trafficprofile support BSP29/BSP2/BSP2-RMQ and IBSP:38/QBSP:38, rejecting unknown versions
                for target_path, expected_fmt in ((bsp2_path, 'bsp2'), (bsp2rmq_path, 'bsp2rmq')):
                    vb = vprofile.BSP(str(target_path))
                    self.assertFalse(vb.is_q2)
                    self.assertEqual(vb.bsp_format, expected_fmt)
                    ip = itemprofile.prepare(target_path, inventory_only=True)
                    self.assertIs(ip['game'], games.QW)
                    dp_rep, dp_prep = duelprofile.duel_profile(target_path, rj=False)
                    self.assertEqual(dp_prep['bsp'].bsp_format, expected_fmt)
                    self.assertEqual(dp_rep['game'], 'qw')
                    self.assertEqual(dp_rep['metrics']['dm_spawns'], 1)
                    self.assertEqual(dp_rep['metrics']['resolved_dm_spawns'], 1)
                    with self.assertRaises(ValueError) as ctx:
                        ctfprofile.ctf_profile(str(target_path))
                    self.assertNotIsInstance(ctx.exception, bsp.UnsupportedBSPVersionError)
                    self.assertIn('item_flag_team', str(ctx.exception))
                for target_path, expected_fmt in ((q2_path, 'ibsp38'), (qbsp_path, 'qbsp38')):
                    vb = vprofile.BSP(str(target_path))
                    self.assertTrue(vb.is_q2)
                    self.assertEqual(vb.bsp_format, expected_fmt)
                    self.assertIs(vb.game, games.Q2)
                    ip = itemprofile.prepare(target_path, inventory_only=True)
                    self.assertIs(ip['game'], games.Q2)
                    with self.assertRaises(ValueError) as ctx:
                        ctfprofile.ctf_profile(str(target_path))
                    self.assertNotIsInstance(ctx.exception, bsp.UnsupportedBSPVersionError)
                    self.assertIn('item_flag_team', str(ctx.exception))

                bad_ver_loaders = [
                    ('vprofile.BSP', lambda p: vprofile.BSP(str(p))),
                    ('itemprofile.prepare', lambda p: itemprofile.prepare(p, inventory_only=True)),
                    ('duelprofile.prepare', lambda p: duelprofile.prepare(p, rj=False)),
                    ('combatprofile.load_walkable_floor', lambda p: combatprofile.load_walkable_floor(str(p))),
                    ('ctfprofile.ctf_profile', lambda p: ctfprofile.ctf_profile(str(p))),
                ]
                if HAS_SCIPY:
                    import trafficprofile

                    tp_q2 = trafficprofile.prepare(q2_path)
                    self.assertIs(tp_q2['game'], games.Q2)
                    bad_ver_loaders.append(('trafficprofile.prepare', lambda p: trafficprofile.prepare(p)))

                for loader_name, fn in bad_ver_loaders:
                    with self.subTest(loader=loader_name, target='bad_ver_30'):
                        with self.assertRaises(bsp.UnsupportedBSPVersionError) as ctx:
                            fn(bad_ver_path)
                        self.assertNotIsInstance(ctx.exception, AssertionError)
                        self.assertIn(bad_ver_path.name, str(ctx.exception))
                        self.assertIn('30', str(ctx.exception))

            import episode
            for target_path, expected_label in ((q2_path, 'IBSP:38'), (qbsp_path, 'QBSP:38')):
                with self.subTest(loader='episode.read_bsp_entities', target=expected_label):
                    with self.assertRaises(ValueError) as ctx:
                        episode.read_bsp_entities(target_path)
                    self.assertNotIsInstance(ctx.exception, AssertionError)
                    msg = str(ctx.exception)
                    self.assertIn(target_path.name, msg)
                    self.assertIn(expected_label, msg)

            for target_path, expected_label in ((q2_path, 'IBSP:38'), (bsp2_path, 'BSP2')):
                for loader_name, fn in bsp29_only_loaders:
                    with self.subTest(loader=loader_name, target=expected_label):
                        with self.assertRaises(bsp.UnsupportedBSPVersionError) as ctx:
                            fn(target_path)
                        self.assertNotIsInstance(ctx.exception, AssertionError)
                        msg = str(ctx.exception)
                        self.assertIn(target_path.name, msg)
                        self.assertIn(expected_label, msg)


if __name__ == '__main__':
    unittest.main()
