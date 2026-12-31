"""Tests for qmap/trace.py: Numba brush-based Q2 (IBSP38/QBSP38) and Q1 (BSP29/BSP2) tracing."""

import importlib.util
import math
from pathlib import Path
import struct
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
QMAP_DIR = REPO_ROOT / 'qmap'
if str(QMAP_DIR) not in sys.path:
    sys.path.insert(0, str(QMAP_DIR))

import bsp  # noqa: E402
import games  # noqa: E402

HAS_NUMBA = importlib.util.find_spec('numba') is not None
if HAS_NUMBA:
    import trace  # noqa: E402


# ------------------------------------------------------------------ synthetic BSP world builders
def _pack_lumps(header_prefix: bytes, lumps: list[bytes]) -> bytes:
    dir_size = len(lumps) * 8
    offset = len(header_prefix) + dir_size
    directory = bytearray()
    payload = bytearray()
    for blob in lumps:
        pad = (-offset) & 3
        if pad:
            payload.extend(b'\x00' * pad)
            offset += pad
        directory.extend(struct.pack('<ii', offset, len(blob)))
        payload.extend(blob)
        offset += len(blob)
    return header_prefix + bytes(directory) + bytes(payload)


def _plane_type(nx: float, ny: float, nz: float) -> int:
    if nx == 1.0 and ny == 0.0 and nz == 0.0:
        return 0
    if nx == 0.0 and ny == 1.0 and nz == 0.0:
        return 1
    if nx == 0.0 and ny == 0.0 and nz == 1.0:
        return 2
    ax, ay, az = abs(nx), abs(ny), abs(nz)
    if ax >= ay and ax >= az:
        return 3
    if ay >= ax and ay >= az:
        return 4
    return 5


class _PlanePool:
    def __init__(self):
        self.planes: list[tuple[float, float, float, float, int]] = []
        self._index: dict[tuple[float, float, float, float], int] = {}

    def add(self, nx: float, ny: float, nz: float, dist: float) -> int:
        key = (round(float(nx), 9), round(float(ny), 9), round(float(nz), 9), round(float(dist), 9))
        if key in self._index:
            return self._index[key]
        idx = len(self.planes)
        self.planes.append((float(nx), float(ny), float(nz), float(dist), _plane_type(nx, ny, nz)))
        self._index[key] = idx
        return idx

    def pack(self) -> bytes:
        return b''.join(struct.pack('<3ffi', nx, ny, nz, d, pt) for nx, ny, nz, d, pt in self.planes)


def _aabb_sides(
    mins: tuple[float, float, float],
    maxs: tuple[float, float, float],
    texinfo_idx: int = 0,
) -> list[tuple[tuple[float, float, float], float, int]]:
    x0, y0, z0 = mins
    x1, y1, z1 = maxs
    return [
        ((-1.0, 0.0, 0.0), -float(x0), texinfo_idx),
        ((1.0, 0.0, 0.0), float(x1), texinfo_idx),
        ((0.0, -1.0, 0.0), -float(y0), texinfo_idx),
        ((0.0, 1.0, 0.0), float(y1), texinfo_idx),
        ((0.0, 0.0, -1.0), -float(z0), texinfo_idx),
        ((0.0, 0.0, 1.0), float(z1), texinfo_idx),
    ]


def build_synthetic_q2_world(
    brushes: list[dict],
    *,
    submodels: list[list[dict]] | None = None,
    texinfos: list[tuple[str, int]] | None = None,
    entities_text: str | None = None,
    split_planes: list[tuple[int, float]] | None = None,
    area_split_x: float | None = None,
    areas_data: list[tuple[int, int]] | None = None,
    areaportals_data: list[tuple[int, int]] | None = None,
    void_outside: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
    qbism: bool = False,
) -> bsp.BSPFile:
    """Build a valid in-memory IBSP:38 or QBSP:38 world from convex brush specs.

    Each brush dict has:
      - `mins`, `maxs`: AABB bounds (used for BSP leaf assignment and default 6 sides)
      - `contents`: Q2 CONTENTS_* bitmask (default `CONTENTS_SOLID`)
      - `texinfo`: int texinfo index for default AABB sides (default `0`; `-1` for bevel)
      - `sides`: optional explicit list of `((nx, ny, nz), dist, texinfo_idx)` planes
      - `non_splitting`: optional bool; if True, brush planes do not split BSP leaves and
        the brush ORs its `contents` into every overlapping open leaf (modeling Q2 detail
        PLAYERCLIP/WINDOW leaf tagging)
    """
    if texinfos is None:
        texinfos = [('bktex/solid', 0)]
    if entities_text is None:
        entities_text = '{\n"classname" "worldspawn"\n}\n\x00'

    plane_pool = _PlanePool()
    nodes: list[tuple[int, int, int]] = []
    leaves: list[tuple[int, int, int, int, int]] = []  # (contents, cluster, area, firstlb, numlb)
    if void_outside is not None:
        # Reserve leaf 0 as Q2 exterior void leaf (CONTENTS_SOLID, cluster=-1, numleafbrushes=0)
        leaves.append((trace.CONTENTS_SOLID, -1, 0, 0, 0))
    leafbrushes: list[int] = []
    packed_brushes: list[tuple[int, int, int]] = []    # (firstside, numsides, contents)
    packed_sides: list[tuple[int, int]] = []           # (planenum, texinfo)

    def _register_brush(br: dict) -> int:
        bidx = len(packed_brushes)
        firstside = len(packed_sides)
        sides = br.get('sides')
        if sides is None:
            sides = _aabb_sides(br['mins'], br['maxs'], br.get('texinfo', 0))
        for (nx, ny, nz), dist, ti in sides:
            pidx = plane_pool.add(nx, ny, nz, dist)
            packed_sides.append((pidx, int(ti)))
        packed_brushes.append((firstside, len(sides), int(br.get('contents', 1))))
        return bidx

    def _build_bsp_tree(
        model_brushes: list[tuple[int, tuple[float, float, float], tuple[float, float, float], int, list, bool]],
        cell_mins: tuple[float, float, float],
        cell_maxs: tuple[float, float, float],
        forced_splits: list[tuple[int, float]],
        apply_void: bool = True,
    ) -> int:
        # Filter brushes whose AABB overlaps this cell (including boundary touch)
        active = []
        for bidx, bmn, bmx, cont, sides, non_splitting in model_brushes:
            if (bmx[0] >= cell_mins[0] and bmn[0] <= cell_maxs[0]
                    and bmx[1] >= cell_mins[1] and bmn[1] <= cell_maxs[1]
                    and bmx[2] >= cell_mins[2] and bmn[2] <= cell_maxs[2]):
                active.append((bidx, bmn, bmx, cont, sides, non_splitting))

        # Apply any forced split plane strictly inside this cell first
        for axis, coord in forced_splits:
            if cell_mins[axis] < coord < cell_maxs[axis]:
                norm = [0.0, 0.0, 0.0]
                norm[axis] = 1.0
                pidx = plane_pool.add(norm[0], norm[1], norm[2], coord)
                front_mins = list(cell_mins)
                front_mins[axis] = coord
                back_maxs = list(cell_maxs)
                back_maxs[axis] = coord
                rem = [(a, c) for (a, c) in forced_splits if not (a == axis and c == coord)]
                nidx = len(nodes)
                nodes.append((pidx, -1, -1))
                c0 = _build_bsp_tree(active, tuple(front_mins), cell_maxs, rem, apply_void)
                c1 = _build_bsp_tree(active, cell_mins, tuple(back_maxs), rem, apply_void)
                nodes[nidx] = (pidx, c0, c1)
                return nidx

        # Exterior void outside `void_outside` bounds routes directly to leaf 0 (CONTENTS_SOLID, 0 brushes)
        if apply_void and void_outside is not None:
            vmn, vmx = void_outside
            cx = 0.5 * (cell_mins[0] + cell_maxs[0])
            cy = 0.5 * (cell_mins[1] + cell_maxs[1])
            cz = 0.5 * (cell_mins[2] + cell_maxs[2])
            if (cx < vmn[0] or cx > vmx[0]
                    or cy < vmn[1] or cy > vmx[1]
                    or cz < vmn[2] or cz > vmx[2]):
                return -1

        # Find an axial face of an active splitting brush that strictly cuts this cell
        best_split = None
        for _, bmn, bmx, _, _, non_splitting in active:
            if non_splitting:
                continue
            for axis in range(3):
                for coord in (bmn[axis], bmx[axis]):
                    if cell_mins[axis] < coord < cell_maxs[axis]:
                        best_split = (axis, coord)
                        break
                if best_split is not None:
                    break
            if best_split is not None:
                break

        if best_split is not None:
            axis, coord = best_split
            norm = [0.0, 0.0, 0.0]
            norm[axis] = 1.0
            pidx = plane_pool.add(norm[0], norm[1], norm[2], coord)
            front_mins = list(cell_mins)
            front_mins[axis] = coord
            back_maxs = list(cell_maxs)
            back_maxs[axis] = coord
            nidx = len(nodes)
            nodes.append((pidx, -1, -1))
            c0 = _build_bsp_tree(active, tuple(front_mins), cell_maxs, forced_splits, apply_void)
            c1 = _build_bsp_tree(active, cell_mins, tuple(back_maxs), forced_splits, apply_void)
            nodes[nidx] = (pidx, c0, c1)
            return nidx

        # Check if any active splitting brush strictly inside this cell has a non-axial plane cutting it
        for _, bmn, bmx, bcont, sides, non_splitting in active:
            if non_splitting:
                continue
            if not (bmx[0] > cell_mins[0] + 1e-6 and bmn[0] < cell_maxs[0] - 1e-6
                    and bmx[1] > cell_mins[1] + 1e-6 and bmn[1] < cell_maxs[1] - 1e-6
                    and bmx[2] > cell_mins[2] + 1e-6 and bmn[2] < cell_maxs[2] - 1e-6):
                continue
            for (nx, ny, nz), dist, _ in sides:
                if _plane_type(nx, ny, nz) >= 3 and (abs(nx) < 0.999 and abs(ny) < 0.999 and abs(nz) < 0.999 or (
                    (nx != 0.0) + (ny != 0.0) + (nz != 0.0) > 1
                )):
                    # Evaluate all 8 corners of the cell against this non-axial plane
                    c_vals = [
                        nx * x + ny * y + nz * z - dist
                        for x in (cell_mins[0], cell_maxs[0])
                        for y in (cell_mins[1], cell_maxs[1])
                        for z in (cell_mins[2], cell_maxs[2])
                    ]
                    if min(c_vals) < -1e-6 and max(c_vals) > 1e-6:
                        pidx = plane_pool.add(nx, ny, nz, dist)
                        # Front leaf (outside brush, empty), back leaf (inside brush)
                        first_lb = len(leafbrushes)
                        for bidx, _, _, _, _, _ in active:
                            leafbrushes.append(bidx)
                        l_front_cont = 0
                        for _, obmn, obmx, ocont, _, _ in active:
                            if (not (ocont & 1)
                                    and obmx[0] > cell_mins[0] + 1e-6 and obmn[0] < cell_maxs[0] - 1e-6
                                    and obmx[1] > cell_mins[1] + 1e-6 and obmn[1] < cell_maxs[1] - 1e-6
                                    and obmx[2] > cell_mins[2] + 1e-6 and obmn[2] < cell_maxs[2] - 1e-6):
                                l_front_cont |= ocont
                        l_front = len(leaves)
                        leaves.append((l_front_cont, 0, 1, first_lb, len(active)))
                        l_back_cont = bcont
                        l_back = len(leaves)
                        leaves.append((l_back_cont, -1 if (l_back_cont & 1) else 0, 0 if (l_back_cont & 1) else 1, first_lb, len(active)))
                        nidx = len(nodes)
                        nodes.append((pidx, -(l_front + 1), -(l_back + 1)))
                        return nidx

        # Terminal leaf: splitting brushes whose interior contains the cell center contribute
        # to leaf_contents, plus any non-splitting brush whose volume strictly overlaps the leaf
        # (matching Q2 detail PLAYERCLIP/WINDOW leaf tagging). All touching brushes go in leafbrushes.
        cx = 0.5 * (cell_mins[0] + cell_maxs[0])
        cy = 0.5 * (cell_mins[1] + cell_maxs[1])
        cz = 0.5 * (cell_mins[2] + cell_maxs[2])
        leaf_cont = 0
        for _, bmn, bmx, cont, sides, non_splitting in active:
            if non_splitting:
                if (bmx[0] > cell_mins[0] + 1e-6 and bmn[0] < cell_maxs[0] - 1e-6
                        and bmx[1] > cell_mins[1] + 1e-6 and bmn[1] < cell_maxs[1] - 1e-6
                        and bmx[2] > cell_mins[2] + 1e-6 and bmn[2] < cell_maxs[2] - 1e-6):
                    leaf_cont |= cont
            elif all(nx * cx + ny * cy + nz * cz - dist < -1e-6 for (nx, ny, nz), dist, _ in sides):
                leaf_cont |= cont
        first_lb = len(leafbrushes)
        for bidx, _, _, _, _, _ in active:
            leafbrushes.append(bidx)
        area = 1
        if area_split_x is not None:
            area = 1 if cx < area_split_x else 2
        if leaf_cont & 1:  # solid
            area = 0
        lidx = len(leaves)
        leaves.append((leaf_cont, -1 if (leaf_cont & 1) else 0, area, first_lb, len(active)))
        return -(lidx + 1)

    world_bounds_min = tuple(
        min(-512.0, min(br['mins'][a] for br in brushes) - 64.0)
        if any(br['mins'][a] < -512.0 for br in brushes) else -512.0
        for a in range(3)
    )
    world_bounds_max = tuple(
        max(512.0, max(br['maxs'][a] for br in brushes) + 64.0)
        if any(br['maxs'][a] > 512.0 for br in brushes) else 512.0
        for a in range(3)
    )
    forced = list(split_planes or [])
    if void_outside is not None:
        vmn, vmx = void_outside
        for axis in range(3):
            for coord in (vmn[axis], vmx[axis]):
                if (axis, coord) not in forced:
                    forced.append((axis, coord))
    if area_split_x is not None and (0, area_split_x) not in forced:
        forced.append((0, area_split_x))

    all_models = [brushes] + list(submodels or [])
    model_records = []
    for mi, m_brushes in enumerate(all_models):
        registered = []
        for br in m_brushes:
            sides = br.get('sides')
            if sides is None:
                sides = _aabb_sides(br['mins'], br['maxs'], br.get('texinfo', 0))
            bidx = _register_brush(br)
            registered.append((
                bidx, br['mins'], br['maxs'], int(br.get('contents', 1)), sides, bool(br.get('non_splitting', False)),
            ))
        head = _build_bsp_tree(
            registered,
            world_bounds_min,
            world_bounds_max,
            forced if mi == 0 else [],
            apply_void=(mi == 0),
        )
        if m_brushes:
            mmn = [min(br['mins'][a] for br in m_brushes) for a in range(3)]
            mmx = [max(br['maxs'][a] for br in m_brushes) for a in range(3)]
        else:
            mmn = [0.0, 0.0, 0.0]
            mmx = [0.0, 0.0, 0.0]
        model_records.append((mmn, mmx, head))

    # Pack Q2 lumps
    ent_bytes = entities_text.encode('latin1')
    planes_bytes = plane_pool.pack()
    texinfo_bytes = b''.join(
        struct.pack(
            '<8fii32si',
            1.0, 0.0, 0.0, 0.0,
            0.0, -1.0, 0.0, 0.0,
            int(flags), 0, name.encode('ascii')[:31].ljust(32, b'\x00'), -1,
        )
        for name, flags in texinfos
    )
    if qbism:
        nodes_bytes = b''.join(
            struct.pack('<iii3f3fII', p, c0, c1, -512.0, -512.0, -512.0, 512.0, 512.0, 512.0, 0, 0)
            for p, c0, c1 in nodes
        )
        leaves_bytes = b''.join(
            struct.pack('<iii3f3fIIII', cont, cl, ar, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, flb, nlb)
            for cont, cl, ar, flb, nlb in leaves
        )
        lb_bytes = b''.join(struct.pack('<I', b) for b in leafbrushes)
        bs_bytes = b''.join(struct.pack('<Ii', p, ti) for p, ti in packed_sides)
    else:
        nodes_bytes = b''.join(
            struct.pack('<iii3h3hHH', p, c0, c1, -512, -512, -512, 512, 512, 512, 0, 0)
            for p, c0, c1 in nodes
        )
        leaves_bytes = b''.join(
            struct.pack('<ihh3h3hHHHH', cont, cl, ar, 0, 0, 0, 0, 0, 0, 0, 0, flb, nlb)
            for cont, cl, ar, flb, nlb in leaves
        )
        lb_bytes = b''.join(struct.pack('<H', b) for b in leafbrushes)
        bs_bytes = b''.join(struct.pack('<Hh', p, ti) for p, ti in packed_sides)

    brushes_bytes = b''.join(struct.pack('<iii', fs, ns, cont) for fs, ns, cont in packed_brushes)
    models_bytes = b''.join(
        struct.pack('<3f3f3fiii', *mmn, *mmx, 0.0, 0.0, 0.0, head, 0, 0)
        for mmn, mmx, head in model_records
    )
    areas_bytes = b''.join(struct.pack('<ii', n, f) for n, f in (areas_data or []))
    ap_bytes = b''.join(struct.pack('<ii', p, o) for p, o in (areaportals_data or []))

    magic = b'QBSP' if qbism else b'IBSP'
    lumps = [
        ent_bytes,      # 0 entities
        planes_bytes,   # 1 planes
        b'',            # 2 vertices
        b'',            # 3 visibility
        nodes_bytes,    # 4 nodes
        texinfo_bytes,  # 5 texinfo
        b'',            # 6 faces
        b'',            # 7 lighting
        leaves_bytes,   # 8 leaves
        b'',            # 9 leaffaces
        lb_bytes,       # 10 leafbrushes
        b'',            # 11 edges
        b'',            # 12 surfedges
        models_bytes,   # 13 models
        brushes_bytes,  # 14 brushes
        bs_bytes,       # 15 brushsides
        b'',            # 16 pop
        areas_bytes,    # 17 areas
        ap_bytes,       # 18 areaportals
    ]
    raw = _pack_lumps(magic + struct.pack('<i', 38), lumps)
    return bsp.BSPFile.from_bytes(raw, path='<synthetic-q2>')


def build_synthetic_q1_world(
    boxes: list[dict],
    *,
    submodels: list[list[dict]] | None = None,
    entities_text: str | None = None,
    bsp2: bool = False,
) -> bsp.BSPFile:
    """Build a valid in-memory BSP29 (or BSP2) world from the same AABB box specs.

    Each box dict has:
      - `mins`, `maxs`: AABB bounds
      - `q1_contents`: raw Q1 content value (`-2` SOLID, `-3` WATER, `-4` SLIME, `-5` LAVA, `-6` SKY)
    Builds both hull 0 (unexpanded `nodes` + `leaves`) and hull 1 (`clipnodes` expanded
    by standing player hull `(-16,-16,-24)..(16,16,32)`).
    """
    if entities_text is None:
        entities_text = '{\n"classname" "worldspawn"\n}\n\x00'

    plane_pool = _PlanePool()
    nodes: list[tuple[int, int, int]] = []
    leaves: list[int] = []
    clipnodes: list[tuple[int, int, int]] = []

    def _expand_hull1(bmn, bmx):
        return (
            (bmn[0] - 16.0, bmn[1] - 16.0, bmn[2] - 32.0),
            (bmx[0] + 16.0, bmx[1] + 16.0, bmx[2] + 24.0),
        )

    def _build_node_tree(
        items: list[tuple[tuple[float, float, float], tuple[float, float, float], int]],
        cell_mins: tuple[float, float, float],
        cell_maxs: tuple[float, float, float],
        *,
        is_clip: bool,
    ) -> int:
        active = []
        for bmn, bmx, cont in items:
            if (bmx[0] > cell_mins[0] and bmn[0] < cell_maxs[0]
                    and bmx[1] > cell_mins[1] and bmn[1] < cell_maxs[1]
                    and bmx[2] > cell_mins[2] and bmn[2] < cell_maxs[2]):
                active.append((bmn, bmx, cont))

        split = None
        for bmn, bmx, _ in active:
            for axis in range(3):
                for coord in (bmn[axis], bmx[axis]):
                    if cell_mins[axis] < coord < cell_maxs[axis]:
                        split = (axis, coord)
                        break
                if split is not None:
                    break
            if split is not None:
                break

        if split is not None:
            axis, coord = split
            norm = [0.0, 0.0, 0.0]
            norm[axis] = 1.0
            pidx = plane_pool.add(norm[0], norm[1], norm[2], coord)
            front_mins = list(cell_mins)
            front_mins[axis] = coord
            back_maxs = list(cell_maxs)
            back_maxs[axis] = coord
            if is_clip:
                nidx = len(clipnodes)
                clipnodes.append((pidx, -1, -1))
                c0 = _build_node_tree(active, tuple(front_mins), cell_maxs, is_clip=True)
                c1 = _build_node_tree(active, cell_mins, tuple(back_maxs), is_clip=True)
                clipnodes[nidx] = (pidx, c0, c1)
                return nidx
            nidx = len(nodes)
            nodes.append((pidx, -1, -1))
            c0 = _build_node_tree(active, tuple(front_mins), cell_maxs, is_clip=False)
            c1 = _build_node_tree(active, cell_mins, tuple(back_maxs), is_clip=False)
            nodes[nidx] = (pidx, c0, c1)
            return nidx

        # Uniform leaf: strongest content wins (solid -2 > sky -6 > lava -5 > slime -4 > water -3 > empty -1)
        priority = {-2: 5, -6: 4, -5: 3, -4: 2, -3: 1, -1: 0}
        leaf_c = -1
        for _, _, cont in active:
            if priority.get(cont, 0) > priority.get(leaf_c, 0):
                leaf_c = cont
        if is_clip:
            return leaf_c
        lidx = len(leaves)
        leaves.append(leaf_c)
        return -(lidx + 1)

    wb_min = (-512.0, -512.0, -512.0)
    wb_max = (512.0, 512.0, 512.0)
    all_models = [boxes] + list(submodels or [])
    model_records = []
    for m_boxes in all_models:
        h0_items = [(b['mins'], b['maxs'], int(b.get('q1_contents', -2))) for b in m_boxes]
        # Only solid/sky brushes compile into Q1 player clipnode hull 1 (water/slime/lava stay empty in hull 1)
        h1_items = [
            (*_expand_hull1(b['mins'], b['maxs']), -2)
            for b in m_boxes
            if int(b.get('q1_contents', -2)) in (-2, -6)
        ]
        head0 = _build_node_tree(h0_items, wb_min, wb_max, is_clip=False)
        head1 = _build_node_tree(h1_items, wb_min, wb_max, is_clip=True)
        if m_boxes:
            mmn = [min(b['mins'][a] for b in m_boxes) for a in range(3)]
            mmx = [max(b['maxs'][a] for b in m_boxes) for a in range(3)]
        else:
            mmn = [0.0, 0.0, 0.0]
            mmx = [0.0, 0.0, 0.0]
        model_records.append((mmn, mmx, head0, head1))

    ent_bytes = entities_text.encode('latin1')
    planes_bytes = plane_pool.pack()
    if bsp2:
        header = b'BSP2'
        nodes_bytes = b''.join(
            struct.pack('<iii3f3fII', p, c0, c1, -512.0, -512.0, -512.0, 512.0, 512.0, 512.0, 0, 0)
            for p, c0, c1 in nodes
        )
        leaves_bytes = b''.join(
            struct.pack('<ii3f3fII4B', c, -1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0)
            for c in leaves
        )
        clip_bytes = b''.join(struct.pack('<iii', p, c0, c1) for p, c0, c1 in clipnodes)
    else:
        header = struct.pack('<i', 29)
        nodes_bytes = b''.join(
            struct.pack('<ihh3h3hHH', p, c0, c1, -512, -512, -512, 512, 512, 512, 0, 0)
            for p, c0, c1 in nodes
        )
        leaves_bytes = b''.join(
            struct.pack('<ii3h3hHH4B', c, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
            for c in leaves
        )
        clip_bytes = b''.join(struct.pack('<ihh', p, c0, c1) for p, c0, c1 in clipnodes)

    models_bytes = b''.join(
        struct.pack('<3f3f3f4iiii', *mmn, *mmx, 0.0, 0.0, 0.0, h0, h1, -1, -1, 1, 0, 0)
        for mmn, mmx, h0, h1 in model_records
    )

    lumps = [
        ent_bytes,     # 0 entities
        planes_bytes,  # 1 planes
        b'',           # 2 textures
        b'',           # 3 vertices
        b'',           # 4 visibility
        nodes_bytes,   # 5 nodes
        b'',           # 6 texinfo
        b'',           # 7 faces
        b'',           # 8 lighting
        clip_bytes,    # 9 clipnodes
        leaves_bytes,  # 10 leaves
        b'',           # 11 marksurfaces
        b'',           # 12 edges
        b'',           # 13 surfedges
        models_bytes,  # 14 models
    ]
    raw = _pack_lumps(header, lumps)
    return bsp.BSPFile.from_bytes(raw, path='<synthetic-q1>')


def _make_paired_tracers(aabb_specs: list[dict], *, entities_text: str | None = None):
    """Build geometrically identical Q2 (IBSP38 & QBSP38) and Q1 (BSP29 & BSP2) tracers."""
    q2_brushes = []
    q1_boxes = []
    for spec in aabb_specs:
        kind = spec.get('kind', 'solid')
        q2_c = {
            'solid': trace.CONTENTS_SOLID,
            'water': trace.CONTENTS_WATER,
            'slime': trace.CONTENTS_SLIME,
            'lava': trace.CONTENTS_LAVA,
            'sky': trace.CONTENTS_SOLID,
        }[kind]
        q1_c = {
            'solid': trace.Q1_CONTENTS_SOLID,
            'water': trace.Q1_CONTENTS_WATER,
            'slime': trace.Q1_CONTENTS_SLIME,
            'lava': trace.Q1_CONTENTS_LAVA,
            'sky': trace.Q1_CONTENTS_SKY,
        }[kind]
        q2_brushes.append({
            'mins': spec['mins'],
            'maxs': spec['maxs'],
            'contents': q2_c,
            'texinfo': 1 if kind == 'sky' else 0,
        })
        q1_boxes.append({
            'mins': spec['mins'],
            'maxs': spec['maxs'],
            'q1_contents': q1_c,
        })
    texinfos = [('bktex/solid', 0), ('bktex/sky', trace.SURF_SKY)]
    b_ibsp = build_synthetic_q2_world(q2_brushes, texinfos=texinfos, entities_text=entities_text, qbism=False)
    b_qbsp = build_synthetic_q2_world(q2_brushes, texinfos=texinfos, entities_text=entities_text, qbism=True)
    b_bsp29 = build_synthetic_q1_world(q1_boxes, entities_text=entities_text, bsp2=False)
    b_bsp2 = build_synthetic_q1_world(q1_boxes, entities_text=entities_text, bsp2=True)
    return [
        ('IBSP:38', trace.BSPTracer.from_bsp(b_ibsp)),
        ('QBSP:38', trace.BSPTracer.from_bsp(b_qbsp)),
        ('BSP29', trace.BSPTracer.from_bsp(b_bsp29)),
        ('BSP2', trace.BSPTracer.from_bsp(b_bsp2)),
    ]


# ------------------------------------------------------------------ tests
@unittest.skipUnless(HAS_NUMBA, 'numba required for qmap/trace.py kernels')
class TestTrace(unittest.TestCase):
    def assertTraceClose(self, actual: 'trace.TraceResult', expected: 'trace.TraceResult', msg: str = ''):
        self.assertEqual(actual.allsolid, expected.allsolid, msg)
        self.assertEqual(actual.startsolid, expected.startsolid, msg)
        self.assertAlmostEqual(actual.fraction, expected.fraction, places=6, msg=msg)
        for a, e in zip(actual.endpos, expected.endpos):
            self.assertAlmostEqual(a, e, places=5, msg=msg)
        for a, e in zip(actual.plane_normal, expected.plane_normal):
            self.assertAlmostEqual(a, e, places=5, msg=msg)
        self.assertEqual(actual.contents, expected.contents, msg)

    def test_presets_and_numba_dispatchers(self):
        # Standing & ducked box presets come directly from qmap/games.py
        self.assertEqual(trace.BOX_STANDING, games.Q2.standing_box)
        self.assertEqual(trace.BOX_STANDING, games.QW.standing_box)
        self.assertEqual(trace.BOX_DUCKED, games.Q2.ducked_box)
        self.assertEqual(trace.BOX_Q2_PICKUP, games.Q2.pickup_box)
        self.assertEqual(trace.BOX_POINT, games.BBox((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))

        self.assertEqual(trace.resolve_box('standing', game='q2'), games.Q2.standing_box)
        self.assertEqual(trace.resolve_box('ducked', game='q2'), games.Q2.ducked_box)
        self.assertEqual(trace.resolve_box('point', game='q2'), trace.BOX_POINT)
        self.assertEqual(trace.resolve_box('standing', game='q1'), games.QW.standing_box)
        with self.assertRaises(ValueError):
            trace.resolve_box('ducked', game='q1')

        # Core kernels must be Numba @njit dispatchers (not pure Python)
        for fn in (
            trace.q2_point_leafnum,
            trace.q2_point_contents,
            trace.q2_box_solid,
            trace.q2_box_trace,
            trace.q2_box_trace_multi,
            trace.q2_scan_floors,
            trace.q2_scan_floors_with_normals,
            trace.q1_point_contents,
            trace.q1_box_trace_multi,
            trace.q1_scan_floors,
            trace.q1_scan_floors_with_normals,
        ):
            self.assertTrue(
                hasattr(fn, 'signatures') and hasattr(fn, 'py_func'),
                f'{fn.__name__} is not a Numba @njit dispatcher',
            )

    def test_flat_floor_q2_and_q1_agree(self):
        # Floor z in [-16, 0], ceiling z in [128, 144]
        world = [
            {'mins': (-256.0, -256.0, -16.0), 'maxs': (256.0, 256.0, 0.0), 'kind': 'solid'},
            {'mins': (-256.0, -256.0, 128.0), 'maxs': (256.0, 256.0, 144.0), 'kind': 'solid'},
        ]
        tracers = _make_paired_tracers(world)
        eps = trace.DIST_EPSILON

        # Hand-computed standing drop: (0,0,88) -> (0,0,0), expanded floor top at z=24
        exp_drop_frac = (64.0 - eps) / 88.0
        exp_drop_z = 24.0 + eps
        # Hand-computed standing ceiling hit: (0,0,40) -> (0,0,120), expanded ceiling bottom at z=96 (128-32)
        exp_ceil_frac = (56.0 - eps) / 80.0
        exp_ceil_z = 96.0 - eps
        # Hand-computed point drop: (0,0,88) -> (0,0,-16), floor at z=0
        exp_pt_frac = (88.0 - eps) / 104.0
        exp_pt_z = eps

        results_drop = []
        for label, tr in tracers:
            with self.subTest(format=label):
                r_drop = tr.box_trace((0, 0, 88), (0, 0, 0), box='standing')
                self.assertFalse(r_drop.allsolid)
                self.assertFalse(r_drop.startsolid)
                self.assertAlmostEqual(r_drop.fraction, exp_drop_frac, places=7)
                self.assertAlmostEqual(r_drop.endpos[2], exp_drop_z, places=6)
                self.assertEqual(r_drop.plane_normal, (0.0, 0.0, 1.0))
                self.assertTrue(r_drop.contents & trace.CONTENTS_SOLID)
                results_drop.append(r_drop)

                r_ceil = tr.box_trace((0, 0, 40), (0, 0, 120), box='standing')
                self.assertFalse(r_ceil.allsolid)
                self.assertFalse(r_ceil.startsolid)
                self.assertAlmostEqual(r_ceil.fraction, exp_ceil_frac, places=7)
                self.assertAlmostEqual(r_ceil.endpos[2], exp_ceil_z, places=6)
                self.assertEqual(r_ceil.plane_normal, (0.0, 0.0, -1.0))

                r_walk = tr.box_trace((0, 0, 25), (128, 0, 25), box='standing')
                self.assertEqual(r_walk.fraction, 1.0)
                self.assertFalse(r_walk.hit)
                self.assertEqual(r_walk.endpos, (128.0, 0.0, 25.0))

                r_pt = tr.box_trace((0, 0, 88), (0, 0, -16), box='point')
                self.assertAlmostEqual(r_pt.fraction, exp_pt_frac, places=7)
                self.assertAlmostEqual(r_pt.endpos[2], exp_pt_z, places=6)
                self.assertEqual(r_pt.plane_normal, (0.0, 0.0, 1.0))

                # Embedded stationary standing box inside floor
                r_stuck = tr.box_trace((0, 0, 10), (0, 0, 10), box='standing')
                self.assertTrue(r_stuck.startsolid)
                self.assertTrue(r_stuck.allsolid)
                self.assertEqual(r_stuck.fraction, 0.0)
                self.assertTrue(tr.box_solid((0, 0, 10), box='standing'))
                self.assertFalse(tr.box_solid((0, 0, 25), box='standing'))

        # Assert IBSP:38 and BSP29 agree
        self.assertTraceClose(results_drop[0], results_drop[2], 'IBSP:38 vs BSP29 flat floor drop')

    def test_18_unit_step_q2_and_q1_agree(self):
        # Floor z in [-16, 0], 18u step x in [64, 192], z in [0, 18]
        world = [
            {'mins': (-256.0, -256.0, -16.0), 'maxs': (256.0, 256.0, 0.0), 'kind': 'solid'},
            {'mins': (64.0, -128.0, 0.0), 'maxs': (192.0, 128.0, 18.0), 'kind': 'solid'},
        ]
        tracers = _make_paired_tracers(world)
        eps = trace.DIST_EPSILON
        # Horizontal at z=25 (feet=1 < 18): hits riser x=64 -> origin stops at 64 - 16 - eps = 47.96875
        exp_hit_x = 48.0 - eps
        exp_hit_frac = exp_hit_x / 128.0
        # Drop onto 18u step from z=88 -> 0: lands at 18 + 24 + eps = 42.03125
        exp_step_z = 42.0 + eps
        exp_step_frac = (46.0 - eps) / 88.0

        pair_hits = []
        for label, tr in tracers:
            with self.subTest(format=label):
                r_hit = tr.box_trace((0, 0, 25), (128, 0, 25), box='standing')
                self.assertFalse(r_hit.allsolid)
                self.assertFalse(r_hit.startsolid)
                self.assertAlmostEqual(r_hit.fraction, exp_hit_frac, places=7)
                self.assertAlmostEqual(r_hit.endpos[0], exp_hit_x, places=6)
                self.assertEqual(r_hit.plane_normal, (-1.0, 0.0, 0.0))
                pair_hits.append(r_hit)

                # Step-up clearance at z = 18 + 24 + 1 = 43 clears the 18-unit step
                r_step = tr.box_trace((0, 0, 43), (128, 0, 43), box='standing')
                self.assertEqual(r_step.fraction, 1.0)
                self.assertFalse(r_step.hit)
                self.assertEqual(r_step.endpos, (128.0, 0.0, 43.0))

                # Drop onto step top
                r_land = tr.box_trace((128, 0, 88), (128, 0, 0), box='standing')
                self.assertAlmostEqual(r_land.fraction, exp_step_frac, places=7)
                self.assertAlmostEqual(r_land.endpos[2], exp_step_z, places=6)
                self.assertEqual(r_land.plane_normal, (0.0, 0.0, 1.0))

        self.assertTraceClose(pair_hits[0], pair_hits[2], 'IBSP:38 vs BSP29 18u step')

    def test_24_unit_ledge_q2_and_q1_agree(self):
        # Floor z in [-16, 0], 24u ledge x in [64, 192], z in [0, 24]
        world = [
            {'mins': (-256.0, -256.0, -16.0), 'maxs': (256.0, 256.0, 0.0), 'kind': 'solid'},
            {'mins': (64.0, -128.0, 0.0), 'maxs': (192.0, 128.0, 24.0), 'kind': 'solid'},
        ]
        tracers = _make_paired_tracers(world)
        eps = trace.DIST_EPSILON
        exp_hit_x = 48.0 - eps
        exp_hit_frac = exp_hit_x / 128.0
        exp_ledge_z = 48.0 + eps
        exp_ledge_frac = (40.0 - eps) / 88.0

        pair_blocked = []
        for label, tr in tracers:
            with self.subTest(format=label):
                # 18u step height (feet = 18.5 < 24) is BLOCKED by the 24u ledge
                r_blk = tr.box_trace((0, 0, 42.5), (128, 0, 42.5), box='standing')
                self.assertFalse(r_blk.allsolid)
                self.assertFalse(r_blk.startsolid)
                self.assertAlmostEqual(r_blk.fraction, exp_hit_frac, places=7)
                self.assertAlmostEqual(r_blk.endpos[0], exp_hit_x, places=6)
                self.assertEqual(r_blk.plane_normal, (-1.0, 0.0, 0.0))
                pair_blocked.append(r_blk)

                # Jump height (feet = 25 > 24) clears the 24u ledge
                r_clr = tr.box_trace((0, 0, 49), (128, 0, 49), box='standing')
                self.assertEqual(r_clr.fraction, 1.0)
                self.assertFalse(r_clr.hit)

                # Drop onto ledge top (24 + 24 + eps = 48.03125)
                r_land = tr.box_trace((128, 0, 88), (128, 0, 0), box='standing')
                self.assertAlmostEqual(r_land.fraction, exp_ledge_frac, places=7)
                self.assertAlmostEqual(r_land.endpos[2], exp_ledge_z, places=6)
                self.assertEqual(r_land.plane_normal, (0.0, 0.0, 1.0))

        self.assertTraceClose(pair_blocked[0], pair_blocked[2], 'IBSP:38 vs BSP29 24u ledge')

    def test_low_ceiling_blocks_standing_and_allows_ducked(self):
        # Floor z in [-16, 0], low ceiling z in [48, 128] for x in [64, 192]
        # Standing box needs 56u (blocked by 48u); Q2 ducked box needs 28u (clears 48u with 20u spare).
        world = [
            {'mins': (-256.0, -256.0, -16.0), 'maxs': (256.0, 256.0, 0.0), 'kind': 'solid'},
            {'mins': (64.0, -128.0, 48.0), 'maxs': (192.0, 128.0, 128.0), 'kind': 'solid'},
        ]
        tracers = _make_paired_tracers(world)
        eps = trace.DIST_EPSILON
        exp_hit_x = 48.0 - eps
        exp_hit_frac = exp_hit_x / 128.0

        pair_stand = []
        for label, tr in tracers:
            with self.subTest(format=label):
                # Standing box blocked at x = 64 - 16 - eps = 47.96875
                r_stand = tr.box_trace((0, 0, 25), (128, 0, 25), box='standing')
                self.assertFalse(r_stand.allsolid)
                self.assertFalse(r_stand.startsolid)
                self.assertAlmostEqual(r_stand.fraction, exp_hit_frac, places=7)
                self.assertAlmostEqual(r_stand.endpos[0], exp_hit_x, places=6)
                self.assertEqual(r_stand.plane_normal, (-1.0, 0.0, 0.0))
                pair_stand.append(r_stand)

                # Standing up under low ceiling at (128, 0, 25) is blocked (allsolid)
                r_stand_up = tr.box_trace((128, 0, 25), (128, 0, 25), box='standing')
                self.assertTrue(r_stand_up.startsolid)
                self.assertTrue(r_stand_up.allsolid)
                self.assertEqual(r_stand_up.fraction, 0.0)
                self.assertTrue(tr.box_solid((128, 0, 25), box='standing'))

                # Point ray passes cleanly underneath
                r_pt = tr.box_trace((0, 0, 25), (128, 0, 25), box='point')
                self.assertEqual(r_pt.fraction, 1.0)

                # Q2 ducked box passes under the 48u ceiling and hits z=48 when rising
                if tr.is_q2:
                    r_duck = tr.box_trace((0, 0, 25), (128, 0, 25), box='ducked')
                    self.assertEqual(r_duck.fraction, 1.0)
                    self.assertFalse(r_duck.hit)
                    self.assertFalse(tr.box_solid((128, 0, 25), box='ducked'))

                    # Upward trace while ducked: head (z+4) reaches z=48 at oz=44 - eps = 43.96875
                    r_duck_up = tr.box_trace((128, 0, 25), (128, 0, 100), box='ducked')
                    self.assertAlmostEqual(r_duck_up.fraction, (19.0 - eps) / 75.0, places=7)
                    self.assertAlmostEqual(r_duck_up.endpos[2], 44.0 - eps, places=6)
                    self.assertEqual(r_duck_up.plane_normal, (0.0, 0.0, -1.0))

        self.assertTraceClose(pair_stand[0], pair_stand[2], 'IBSP:38 vs BSP29 low ceiling')

    def test_32_unit_doorway_q2_and_q1_agree(self):
        # Floor z in [-16, 0], wall at x in [48, 80] with 32-unit opening y in [-16, +16].
        # A 32-wide standing box (-16..+16) has zero clearance and is blocked at x = 48 - 16 - eps = 31.96875;
        # a point trace (and Q2 30u pickup box) passes cleanly; a 34-unit opening passes the standing box.
        world_32 = [
            {'mins': (-256.0, -256.0, -16.0), 'maxs': (256.0, 256.0, 0.0), 'kind': 'solid'},
            {'mins': (48.0, -192.0, 0.0), 'maxs': (80.0, -16.0, 128.0), 'kind': 'solid'},
            {'mins': (48.0, 16.0, 0.0), 'maxs': (80.0, 192.0, 128.0), 'kind': 'solid'},
        ]
        eps = trace.DIST_EPSILON
        exp_hit_x = 32.0 - eps
        exp_hit_frac = exp_hit_x / 128.0

        pair_32 = []
        for label, tr in _make_paired_tracers(world_32):
            with self.subTest(door='32u', format=label):
                r_stand = tr.box_trace((0, 0, 25), (128, 0, 25), box='standing')
                self.assertFalse(r_stand.allsolid)
                self.assertFalse(r_stand.startsolid)
                self.assertAlmostEqual(r_stand.fraction, exp_hit_frac, places=7)
                self.assertAlmostEqual(r_stand.endpos[0], exp_hit_x, places=6)
                self.assertEqual(r_stand.plane_normal, (-1.0, 0.0, 0.0))
                pair_32.append(r_stand)

                # Stationary box centered in the 32u doorway touches both jambs -> solid
                self.assertTrue(tr.box_solid((64, 0, 25), box='standing'))

                # Point trace passes straight through the 32u doorway
                r_pt = tr.box_trace((0, 0, 25), (128, 0, 25), box='point')
                self.assertEqual(r_pt.fraction, 1.0)
                self.assertFalse(r_pt.hit)

                # Q2 30u pickup box (-15..+15) clears the 32u doorway by 1u on each side
                if tr.is_q2:
                    r_pick = tr.box_trace((0, 0, 25), (128, 0, 25), box=trace.BOX_Q2_PICKUP)
                    self.assertEqual(r_pick.fraction, 1.0)
                    self.assertFalse(r_pick.hit)

        self.assertTraceClose(pair_32[0], pair_32[2], 'IBSP:38 vs BSP29 32u doorway')

        # 34-unit opening (y in [-17, +17]): 32u standing box clears by 1u on each jamb in both games
        world_34 = [
            {'mins': (-256.0, -256.0, -16.0), 'maxs': (256.0, 256.0, 0.0), 'kind': 'solid'},
            {'mins': (48.0, -192.0, 0.0), 'maxs': (80.0, -17.0, 128.0), 'kind': 'solid'},
            {'mins': (48.0, 17.0, 0.0), 'maxs': (80.0, 192.0, 128.0), 'kind': 'solid'},
        ]
        for label, tr in _make_paired_tracers(world_34):
            with self.subTest(door='34u', format=label):
                r_pass = tr.box_trace((0, 0, 25), (128, 0, 25), box='standing')
                self.assertEqual(r_pass.fraction, 1.0)
                self.assertFalse(r_pass.hit)
                self.assertFalse(tr.box_solid((64, 0, 25), box='standing'))

    def test_water_point_contents_and_masks_q2_and_q1_agree(self):
        # Floor z in [-16, 0], water volume x in [64, 192], y in [-64, 64], z in [0, 48]
        world = [
            {'mins': (-256.0, -256.0, -16.0), 'maxs': (256.0, 256.0, 0.0), 'kind': 'solid'},
            {'mins': (64.0, -64.0, 0.0), 'maxs': (192.0, 64.0, 48.0), 'kind': 'water'},
        ]
        eps = trace.DIST_EPSILON
        exp_pt_water_frac = (32.0 - eps) / 80.0
        exp_pt_water_z = 48.0 + eps

        pair_water_pt = []
        for label, tr in _make_paired_tracers(world):
            with self.subTest(format=label):
                self.assertEqual(tr.point_contents((0, 0, 24)), trace.CONTENTS_EMPTY)
                self.assertEqual(tr.point_contents((128, 0, 24)), trace.CONTENTS_WATER)
                self.assertEqual(tr.point_contents((128, 0, -8)), trace.CONTENTS_SOLID)

                # MASK_PLAYERSOLID passes straight through water
                r_walk = tr.box_trace((0, 0, 25), (128, 0, 25), box='standing', mask=trace.MASK_PLAYERSOLID)
                self.assertEqual(r_walk.fraction, 1.0)
                self.assertFalse(r_walk.hit)

                # Point trace with MASK_WATER hits the water surface at z = 48 + eps
                r_pt_w = tr.box_trace((128, 0, 80), (128, 0, 0), box='point', mask=trace.MASK_WATER)
                self.assertFalse(r_pt_w.allsolid)
                self.assertFalse(r_pt_w.startsolid)
                self.assertAlmostEqual(r_pt_w.fraction, exp_pt_water_frac, places=7)
                self.assertAlmostEqual(r_pt_w.endpos[2], exp_pt_water_z, places=6)
                self.assertEqual(r_pt_w.plane_normal, (0.0, 0.0, 1.0))
                self.assertEqual(r_pt_w.contents, trace.CONTENTS_WATER)
                pair_water_pt.append(r_pt_w)

                # Q2 swept standing box trace with MASK_WATER hits when feet reach z=48 (oz=72 + eps);
                # Q1 clipnode hulls 1 and 2 have no liquid volumes and raise ValueError on liquid-only masks.
                if tr.is_q2:
                    r_box_w = tr.box_trace((128, 0, 80), (128, 0, 0), box='standing', mask=trace.MASK_WATER)
                    self.assertAlmostEqual(r_box_w.fraction, (8.0 - eps) / 80.0, places=7)
                    self.assertAlmostEqual(r_box_w.endpos[2], 72.0 + eps, places=6)
                    self.assertEqual(r_box_w.contents, trace.CONTENTS_WATER)
                    self.assertTrue(tr.box_solid((128, 0, 60), box='standing', mask=trace.MASK_WATER))
                else:
                    for bad_box in ('standing', 'large'):
                        for bad_mask in (trace.MASK_WATER, trace.CONTENTS_WATER, trace.CONTENTS_SLIME | trace.CONTENTS_LAVA):
                            with self.assertRaises(ValueError):
                                tr.box_trace((128, 0, 80), (128, 0, 0), box=bad_box, mask=bad_mask)
                            with self.assertRaises(ValueError):
                                tr.box_solid((128, 0, 60), box=bad_box, mask=bad_mask)
                            with self.assertRaises(ValueError):
                                tr.scan_floors(64.0, -32.0, 2, 2, -16.0, 80.0, box=bad_box, mask=bad_mask)
                    # Point box_solid and solid-including masks (MASK_OPAQUE, MASK_ALL) remain valid on Q1
                    self.assertTrue(tr.box_solid((128, 0, 24), box='point', mask=trace.MASK_WATER))
                    self.assertEqual(tr.box_trace((0, 0, 25), (128, 0, 25), box='standing', mask=trace.MASK_OPAQUE).fraction, 1.0)

        self.assertTraceClose(pair_water_pt[0], pair_water_pt[2], 'IBSP:38 vs BSP29 water surface')

    def test_q2_areaportals_mist_playerclip_sky_and_bevel_texinfo(self):
        # Two rooms (area 1 west of x=64, area 2 east of x=64) separated by an areaportal brush
        # at x in [60, 68], plus a MIST|DETAIL brush, a PLAYERCLIP brush, a SKY ceiling, and a
        # bevel (-1) brushside texinfo.
        brushes = [
            {'mins': (-256.0, -256.0, -16.0), 'maxs': (256.0, 256.0, 0.0), 'contents': trace.CONTENTS_SOLID, 'texinfo': 0},
            {'mins': (-256.0, -256.0, 128.0), 'maxs': (256.0, 256.0, 144.0), 'contents': trace.CONTENTS_SOLID, 'texinfo': 1},
            {'mins': (60.0, -64.0, 0.0), 'maxs': (68.0, 64.0, 128.0), 'contents': trace.CONTENTS_AREAPORTAL, 'texinfo': -1},
            {
                'mins': (-64.0, -32.0, 0.0), 'maxs': (-32.0, 32.0, 64.0),
                'contents': trace.CONTENTS_MIST | trace.CONTENTS_DETAIL, 'texinfo': 0,
            },
            {
                'mins': (128.0, -32.0, 0.0), 'maxs': (160.0, 32.0, 64.0),
                'contents': trace.CONTENTS_PLAYERCLIP, 'texinfo': -1,
            },
        ]
        texinfos = [('bktex/wall', 0), ('bktex/sky', trace.SURF_SKY)]
        # Area 0 = solid, Area 1 <-> Area 2 via portal 1
        areas_data = [(0, 0), (1, 0), (1, 1)]
        areaportals_data = [(1, 2), (1, 1)]
        raw_bsp = build_synthetic_q2_world(
            brushes,
            texinfos=texinfos,
            area_split_x=64.0,
            areas_data=areas_data,
            areaportals_data=areaportals_data,
        )
        tr = trace.BSPTracer.from_bsp(raw_bsp)
        eps = trace.DIST_EPSILON

        # Area portal state & connectivity
        self.assertEqual(tr.point_area((0, 0, 25)), 1)
        self.assertEqual(tr.point_area((96, 0, 25)), 2)
        self.assertFalse(tr.areas_connected(1, 2))
        tr.set_areaportal_state(1, True)
        self.assertTrue(tr.areas_connected(1, 2))
        tr.set_areaportal_state(1, False)
        self.assertFalse(tr.areas_connected(1, 2))

        # Open areaportal (default): trace from x=0 to x=96 passes cleanly
        r_open = tr.box_trace((0, 0, 25), (96, 0, 25), box='standing', close_areaportals=False)
        self.assertEqual(r_open.fraction, 1.0)

        # Closed areaportal: blocked at x = 60 - 16 - eps = 43.96875, texinfo=-1 -> surface_flags=0
        r_closed = tr.box_trace((0, 0, 25), (96, 0, 25), box='standing', close_areaportals=True)
        self.assertAlmostEqual(r_closed.endpos[0], 44.0 - eps, places=6)
        self.assertAlmostEqual(r_closed.fraction, (44.0 - eps) / 96.0, places=7)
        self.assertEqual(r_closed.plane_normal, (-1.0, 0.0, 0.0))
        self.assertEqual(r_closed.contents, trace.CONTENTS_AREAPORTAL)
        self.assertEqual(r_closed.surface_flags, 0)

        # MIST|DETAIL brush does not block players or shots
        r_mist_p = tr.box_trace((-128, 0, 25), (0, 0, 25), box='standing', mask=trace.MASK_PLAYERSOLID)
        r_mist_s = tr.box_trace((-128, 0, 25), (0, 0, 25), box='point', mask=trace.MASK_SHOT)
        self.assertEqual(r_mist_p.fraction, 1.0)
        self.assertEqual(r_mist_s.fraction, 1.0)
        self.assertEqual(tr.point_contents((-48, 0, 25)), trace.CONTENTS_MIST | trace.CONTENTS_DETAIL)

        # PLAYERCLIP blocks MASK_PLAYERSOLID (bevel texinfo=-1 -> surface_flags=0) but NOT MASK_SHOT
        r_clip_p = tr.box_trace((96, 0, 25), (192, 0, 25), box='standing', mask=trace.MASK_PLAYERSOLID)
        self.assertAlmostEqual(r_clip_p.endpos[0], 112.0 - eps, places=6)
        self.assertEqual(r_clip_p.contents, trace.CONTENTS_PLAYERCLIP)
        self.assertEqual(r_clip_p.surface_flags, 0)
        r_clip_s = tr.box_trace((96, 0, 25), (192, 0, 25), box='point', mask=trace.MASK_SHOT)
        self.assertEqual(r_clip_s.fraction, 1.0)

        # Sky ceiling reports SURF_SKY
        r_sky = tr.box_trace((0, 0, 40), (0, 0, 140), box='standing')
        self.assertEqual(r_sky.surface_flags, trace.SURF_SKY)
        self.assertAlmostEqual(r_sky.endpos[2], 96.0 - eps, places=6)

    def test_q2_sloped_ramp_non_axial_plane(self):
        # 45-degree sloped ramp rising from (x=0, z=0) to (x=128, z=128) with axial bevels
        inv_s2 = 1.0 / math.sqrt(2.0)
        ramp_sides = [
            ((-1.0, 0.0, 0.0), 0.0, -1),          # x >= 0
            ((1.0, 0.0, 0.0), 128.0, 0),          # x <= 128
            ((0.0, -1.0, 0.0), 64.0, 0),          # y >= -64
            ((0.0, 1.0, 0.0), 64.0, 0),           # y <= 64
            ((0.0, 0.0, -1.0), 0.0, 0),           # z >= 0
            ((0.0, 0.0, 1.0), 128.0, -1),         # z <= 128 (bevel)
            ((-inv_s2, 0.0, inv_s2), 0.0, 0),     # z <= x (45-deg slope)
        ]
        brushes = [
            {'mins': (-256.0, -256.0, -16.0), 'maxs': (256.0, 256.0, 0.0), 'contents': trace.CONTENTS_SOLID},
            {'mins': (0.0, -64.0, 0.0), 'maxs': (128.0, 64.0, 128.0), 'contents': trace.CONTENTS_SOLID, 'sides': ramp_sides},
        ]
        tr = trace.BSPTracer.from_bsp(build_synthetic_q2_world(brushes))
        eps = trace.DIST_EPSILON

        # Hand-computed standing drop at x=64 from z=160 -> 0:
        # Standing box center offset=(0,0,4), extents=(16,16,28).
        # Expanded plane: (-cx + cz)/sqrt(2) = (16+28)/sqrt(2) -> cz = cx + 44 = 108 -> oz = 104.
        # Backed off by DIST_EPSILON along plane normal -> oz = 104 + eps * sqrt(2).
        r = tr.box_trace((64, 0, 160), (64, 0, 0), box='standing')
        exp_z = 104.0 + eps * math.sqrt(2.0)
        self.assertFalse(r.allsolid)
        self.assertFalse(r.startsolid)
        self.assertAlmostEqual(r.endpos[2], exp_z, places=6)
        self.assertAlmostEqual(r.plane_normal[0], -inv_s2, places=6)
        self.assertAlmostEqual(r.plane_normal[2], inv_s2, places=6)

        # Analytical column scanner samples Q2 at x = 64 + Q2_SCAN_XY_OFFSET (1/32),
        # shifting the 45-degree ramp surface z=x by +1/32 -> oz = 104 + Q2_SCAN_XY_OFFSET + eps
        floors = tr.scan_floors(56.0, -8.0, 1, 1, -16.0, 160.0, box='standing')
        self.assertEqual(len(floors), 1)
        self.assertAlmostEqual(floors[0][2], 104.0 + trace.Q2_SCAN_XY_OFFSET + eps, places=5)

    def test_submodel_func_wall_and_scan_floors_parity(self):
        # Floor z in [-16, 0], step z in [0, 18] at x in [64, 128], plus func_wall block at x in [-16, 16],
        # shifted by entity origin "32 0 0" -> world x in [16, 48], z in [0, 64].
        ents = (
            '{\n"classname" "worldspawn"\n}\n'
            '{\n"classname" "func_wall"\n"model" "*1"\n"origin" "32 0 0"\n}\n\x00'
        )
        world_q2 = [
            {'mins': (-256.0, -256.0, -16.0), 'maxs': (256.0, 256.0, 0.0), 'contents': trace.CONTENTS_SOLID},
            {'mins': (64.0, -64.0, 0.0), 'maxs': (128.0, 64.0, 18.0), 'contents': trace.CONTENTS_SOLID},
        ]
        sub_q2 = [[{'mins': (-16.0, -32.0, 0.0), 'maxs': (16.0, 32.0, 64.0), 'contents': trace.CONTENTS_SOLID}]]
        world_q1 = [
            {'mins': (-256.0, -256.0, -16.0), 'maxs': (256.0, 256.0, 0.0), 'q1_contents': trace.Q1_CONTENTS_SOLID},
            {'mins': (64.0, -64.0, 0.0), 'maxs': (128.0, 64.0, 18.0), 'q1_contents': trace.Q1_CONTENTS_SOLID},
        ]
        sub_q1 = [[{'mins': (-16.0, -32.0, 0.0), 'maxs': (16.0, 32.0, 64.0), 'q1_contents': trace.Q1_CONTENTS_SOLID}]]

        tr_q2 = trace.BSPTracer.from_bsp(build_synthetic_q2_world(world_q2, submodels=sub_q2, entities_text=ents))
        tr_q1 = trace.BSPTracer.from_bsp(build_synthetic_q1_world(world_q1, submodels=sub_q1, entities_text=ents))
        eps = trace.DIST_EPSILON

        # With submodels included, standing box from (-48, 0, 25) -> (40, 0, 25) hits func_wall at x=16 -> oz_x = 0 - eps
        r2 = tr_q2.box_trace((-48, 0, 25), (40, 0, 25), box='standing', include_submodels=True)
        r1 = tr_q1.box_trace((-48, 0, 25), (40, 0, 25), box='standing', include_submodels=True)
        self.assertAlmostEqual(r2.endpos[0], -eps, places=6)
        self.assertTraceClose(r2, r1, 'IBSP:38 vs BSP29 func_wall with origin')

        # Without submodels, both pass straight through (ending at x=40, well clear of the step at x=64)
        self.assertEqual(tr_q2.box_trace((-48, 0, 25), (40, 0, 25), include_submodels=False).fraction, 1.0)
        self.assertEqual(tr_q1.box_trace((-48, 0, 25), (40, 0, 25), include_submodels=False).fraction, 1.0)

        # Exiting solid: starting embedded in floor (z=16) and rising into air (z=64) sets startsolid=True, allsolid=False
        r_exit_q2 = tr_q2.box_trace((-64, 0, 16), (-64, 0, 64), box='standing')
        r_exit_q1 = tr_q1.box_trace((-64, 0, 16), (-64, 0, 64), box='standing')
        self.assertTrue(r_exit_q2.startsolid)
        self.assertFalse(r_exit_q2.allsolid)
        self.assertEqual(r_exit_q2.fraction, 1.0)
        self.assertTraceClose(r_exit_q2, r_exit_q1, 'IBSP:38 vs BSP29 startsolid exit')

        # scan_floors parity across a grid covering flat floor, func_wall top (z=64), and 18u step (z=18)
        f2 = {(i, j): round(z, 1) for i, j, z in tr_q2.scan_floors(-64.0, -16.0, 12, 2, -8.0, 128.0)}
        f1 = {(i, j): round(z, 1) for i, j, z in tr_q1.scan_floors(-64.0, -16.0, 12, 2, -8.0, 128.0)}
        self.assertEqual(set(f2.keys()), set(f1.keys()))
        for key in f2:
            self.assertAlmostEqual(f2[key], f1[key], delta=0.25, msg=f'column {key}')

    def test_scan_floors_half_grid_corridors_q2_and_q1_agree(self):
        # Corridors whose walls sit 8 units off the 16-unit grid must yield the same standable
        # column counts on Q2 and Q1 while still blocking 32-unit doorways.
        cases = [
            # (axis, wall0, width, expected_columns_across)
            ('x', 0.0, 48.0, 1),
            ('x', 8.0, 40.0, 1),
            ('x', 8.0, 48.0, 1),
            ('x', 8.0, 64.0, 2),
            ('x', 0.0, 32.0, 0),
            ('x', 8.0, 32.0, 0),
            ('y', 8.0, 48.0, 1),
            ('y', 8.0, 32.0, 0),
        ]
        for axis, wall0, width, expected in cases:
            wall1 = wall0 + width
            if axis == 'x':
                world = [
                    {'mins': (-128.0, -128.0, -16.0), 'maxs': (256.0, 128.0, 0.0), 'kind': 'solid'},
                    {'mins': (-128.0, -128.0, 0.0), 'maxs': (wall0, 128.0, 128.0), 'kind': 'solid'},
                    {'mins': (wall1, -128.0, 0.0), 'maxs': (256.0, 128.0, 128.0), 'kind': 'solid'},
                ]
                scan_args = (0.0, -16.0, 6, 1, -8.0, 96.0)
            else:
                world = [
                    {'mins': (-128.0, -128.0, -16.0), 'maxs': (128.0, 256.0, 0.0), 'kind': 'solid'},
                    {'mins': (-128.0, -128.0, 0.0), 'maxs': (128.0, wall0, 128.0), 'kind': 'solid'},
                    {'mins': (-128.0, wall1, 0.0), 'maxs': (128.0, 256.0, 128.0), 'kind': 'solid'},
                ]
                scan_args = (-16.0, 0.0, 1, 6, -8.0, 96.0)

            cols_by_fmt = {}
            for label, tr in _make_paired_tracers(world):
                floors = tr.scan_floors(*scan_args)
                cols = sorted((i, j) for i, j, _z in floors)
                cols_by_fmt[label] = cols
                with self.subTest(axis=axis, wall0=wall0, width=width, format=label):
                    self.assertEqual(len(cols), expected)
            with self.subTest(axis=axis, wall0=wall0, width=width, parity='IBSP38==BSP29'):
                self.assertEqual(cols_by_fmt['IBSP:38'], cols_by_fmt['BSP29'])
                self.assertEqual(cols_by_fmt['QBSP:38'], cols_by_fmt['BSP2'])

    def test_q2_func_wall_spawnflags_starts_off_skipped(self):
        # Q2 SP_func_wall (g_misc.c): if (spawnflags & 7) != 0 and not (spawnflags & 4),
        # the func_wall starts SOLID_NOT (non-solid). Otherwise it starts SOLID_BSP.
        world_q2 = [{'mins': (-256.0, -256.0, -16.0), 'maxs': (256.0, 256.0, 0.0), 'contents': trace.CONTENTS_SOLID}]
        sub_q2 = [[{'mins': (16.0, -32.0, 0.0), 'maxs': (48.0, 32.0, 64.0), 'contents': trace.CONTENTS_SOLID}]]
        world_q1 = [{'mins': (-256.0, -256.0, -16.0), 'maxs': (256.0, 256.0, 0.0), 'q1_contents': trace.Q1_CONTENTS_SOLID}]
        sub_q1 = [[{'mins': (16.0, -32.0, 0.0), 'maxs': (48.0, 32.0, 64.0), 'q1_contents': trace.Q1_CONTENTS_SOLID}]]

        # (spawnflags, expected_q2_solid)
        cases = [
            (0, True),   # plain func_wall -> solid
            (1, False),  # TRIGGER_SPAWN -> starts off
            (2, False),  # TOGGLE -> starts off
            (3, False),  # TRIGGER_SPAWN | TOGGLE -> starts off
            (4, True),   # START_ON -> starts solid
            (5, True),   # TRIGGER_SPAWN | START_ON -> starts solid
            (7, True),   # TRIGGER_SPAWN | TOGGLE | START_ON -> starts solid
            (8, True),   # ANIMATED only (flags & 7 == 0) -> solid
            (9, False),  # TRIGGER_SPAWN | ANIMATED -> starts off
        ]
        for flags, expect_solid in cases:
            ents = (
                '{\n"classname" "worldspawn"\n}\n'
                f'{{\n"classname" "func_wall"\n"model" "*1"\n"spawnflags" "{flags}"\n}}\n\x00'
            )
            tr_q2 = trace.BSPTracer.from_bsp(build_synthetic_q2_world(world_q2, submodels=sub_q2, entities_text=ents))
            r = tr_q2.box_trace((-48, 0, 25), (80, 0, 25), box='standing')
            with self.subTest(game='q2', spawnflags=flags):
                if expect_solid:
                    self.assertTrue(r.hit)
                    self.assertAlmostEqual(r.endpos[0], -trace.DIST_EPSILON, places=6)
                    self.assertTrue(tr_q2.box_solid((32, 0, 25), box='standing'))
                else:
                    self.assertFalse(r.hit)
                    self.assertEqual(r.fraction, 1.0)
                    self.assertFalse(tr_q2.box_solid((32, 0, 25), box='standing'))

        # On Q1, func_wall has no TRIGGER_SPAWN flag and remains solid even with spawnflags=1
        ents_q1 = (
            '{\n"classname" "worldspawn"\n}\n'
            '{\n"classname" "func_wall"\n"model" "*1"\n"spawnflags" "1"\n}\n\x00'
        )
        tr_q1 = trace.BSPTracer.from_bsp(build_synthetic_q1_world(world_q1, submodels=sub_q1, entities_text=ents_q1))
        r_q1 = tr_q1.box_trace((-48, 0, 25), (80, 0, 25), box='standing')
        self.assertTrue(r_q1.hit)
        self.assertAlmostEqual(r_q1.endpos[0], -trace.DIST_EPSILON, places=6)

    def test_q2_scan_floors_playerclip_window_tagged_leaf_and_void_shell(self):
        # Sealed room [0..256, 0..256, 0..128] bounded by solid 16u shell walls/floor/ceiling,
        # with void leaf 0 (CONTENTS_SOLID, 0 brushes) outside [-16..272, -16..272, -16..144].
        # A non-splitting detail PLAYERCLIP or WINDOW brush occupies [160..224, 96..160, 0..128],
        # tagging the entire open room leaf with CONTENTS_PLAYERCLIP or CONTENTS_WINDOW without
        # splitting it (matching real Q2 BSP38 compilation).
        shell = [
            {'mins': (-16.0, -16.0, -16.0), 'maxs': (272.0, 272.0, 0.0), 'contents': trace.CONTENTS_SOLID},
            {'mins': (-16.0, -16.0, 128.0), 'maxs': (272.0, 272.0, 144.0), 'contents': trace.CONTENTS_SOLID},
            {'mins': (-16.0, -16.0, 0.0), 'maxs': (0.0, 272.0, 128.0), 'contents': trace.CONTENTS_SOLID},
            {'mins': (256.0, -16.0, 0.0), 'maxs': (272.0, 272.0, 128.0), 'contents': trace.CONTENTS_SOLID},
            {'mins': (0.0, -16.0, 0.0), 'maxs': (256.0, 0.0, 128.0), 'contents': trace.CONTENTS_SOLID},
            {'mins': (0.0, 256.0, 0.0), 'maxs': (256.0, 272.0, 128.0), 'contents': trace.CONTENTS_SOLID},
        ]
        void_box = ((-16.0, -16.0, -16.0), (272.0, 272.0, 144.0))
        eps = trace.DIST_EPSILON

        for detail_contents, label in (
            (trace.CONTENTS_PLAYERCLIP | trace.CONTENTS_MONSTERCLIP | trace.CONTENTS_DETAIL, 'playerclip'),
            (trace.CONTENTS_WINDOW, 'window'),
        ):
            brushes = shell + [
                {
                    'mins': (160.0, 96.0, 0.0),
                    'maxs': (224.0, 160.0, 128.0),
                    'contents': detail_contents,
                    'texinfo': -1,
                    'non_splitting': True,
                },
            ]
            for qbism in (False, True):
                with self.subTest(detail=label, qbism=qbism):
                    raw = build_synthetic_q2_world(brushes, void_outside=void_box, qbism=qbism)
                    tr = trace.BSPTracer.from_bsp(raw)

                    # Confirm the open room leaf at (72, 120, 24+eps) carries the detail bit
                    # even though the standing player box is completely clear of the brush.
                    pc_open = tr.point_contents((72.0, 120.0, 24.0 + eps))
                    self.assertTrue(pc_open & detail_contents)
                    self.assertFalse(pc_open & trace.CONTENTS_SOLID)
                    self.assertFalse(tr.box_solid((72.0, 120.0, 24.0 + eps), box='standing'))

                    # Confirm the outer shell roof opens into void leaf 0 (CONTENTS_SOLID)
                    self.assertEqual(tr.point_contents((72.0, 120.0, 168.0 + eps)), trace.CONTENTS_SOLID)

                    # Scan across the whole room + above the outer roof (z up to 224)
                    floors = tr.scan_floors(0.0, 0.0, 16, 16, -32.0, 224.0, box='standing')
                    by_col = {}
                    for ci, cj, oz in floors:
                        by_col.setdefault((ci, cj), []).append(oz)

                    # 1. Open floor column (i=4, j=7 -> x=72, y=120) inside the tagged leaf MUST survive
                    self.assertIn((4, 7), by_col)
                    self.assertEqual(len(by_col[(4, 7)]), 1)
                    self.assertAlmostEqual(by_col[(4, 7)][0], 24.0 + eps, places=5)

                    # 2. Column (i=12, j=7 -> x=200, y=120) inside the full-height clip/window brush MUST stay blocked
                    self.assertTrue(tr.box_solid((200.0, 120.0, 24.0 + eps), box='standing'))
                    self.assertNotIn((12, 7), by_col)

                    # 3. Outer world-shell roof top (z ~ 168 opening into void) MUST be rejected everywhere
                    self.assertTrue(all(oz < 128.0 for _i, _j, oz in floors))

        # Low non-splitting PLAYERCLIP block (z=0..32): blocks z=24 inside the block,
        # permits standing on top of the clip block (z=56+eps) and on the surrounding floor (z=24+eps).
        low_clip_brushes = shell + [
            {
                'mins': (160.0, 96.0, 0.0),
                'maxs': (224.0, 160.0, 32.0),
                'contents': trace.CONTENTS_PLAYERCLIP | trace.CONTENTS_DETAIL,
                'texinfo': -1,
                'non_splitting': True,
            },
        ]
        for qbism in (False, True):
            with self.subTest(detail='playerclip_low', qbism=qbism):
                tr_low = trace.BSPTracer.from_bsp(
                    build_synthetic_q2_world(low_clip_brushes, void_outside=void_box, qbism=qbism)
                )
                raw_low = tr_low.scan_floors(0.0, 0.0, 16, 16, -32.0, 224.0, box='standing')
                low_by_col = {}
                for ci, cj, oz in raw_low:
                    low_by_col.setdefault((ci, cj), []).append(oz)
                self.assertEqual(len(low_by_col[(4, 7)]), 1)
                self.assertAlmostEqual(low_by_col[(4, 7)][0], 24.0 + eps, places=5)
                self.assertEqual(len(low_by_col[(12, 7)]), 1)
                self.assertAlmostEqual(low_by_col[(12, 7)][0], 56.0 + eps, places=5)
                self.assertTrue(all(oz < 128.0 for _i, _j, oz in raw_low))

    def test_scan_floors_filters_steep_slopes_below_floor_normal_z(self):
        # Steep 68.2-deg wedge rising from (x=0, z=0) to (x=64, z=160) with normal.z = 64/hypot(64,160) ~= 0.371 (< 0.7),
        # plus flat top deck x in [64, 192] at z=160 and flat pit floor z=0.
        dx, dz = 64.0, 160.0
        L = math.hypot(dx, dz)
        snx, snz = -dz / L, dx / L
        self.assertLess(snz, trace.FLOOR_NORMAL_Z)
        steep_sides = [
            ((-1.0, 0.0, 0.0), 0.0, -1),
            ((1.0, 0.0, 0.0), 64.0, 0),
            ((0.0, -1.0, 0.0), 64.0, 0),
            ((0.0, 1.0, 0.0), 64.0, 0),
            ((0.0, 0.0, -1.0), 0.0, 0),
            ((0.0, 0.0, 1.0), 160.0, -1),
            ((snx, 0.0, snz), 0.0, 0),
        ]
        brushes = [
            {'mins': (-128.0, -64.0, -16.0), 'maxs': (192.0, 64.0, 0.0), 'contents': trace.CONTENTS_SOLID},
            {'mins': (0.0, -64.0, 0.0), 'maxs': (64.0, 64.0, 160.0), 'contents': trace.CONTENTS_SOLID, 'sides': steep_sides},
            {'mins': (64.0, -64.0, 0.0), 'maxs': (192.0, 64.0, 160.0), 'contents': trace.CONTENTS_SOLID},
        ]
        tr = trace.BSPTracer.from_bsp(build_synthetic_q2_world(brushes))
        # Scan x in [-64, 128) (12 columns, step 16u), single y row [-8, 8)
        standable = tr.scan_floors(-64.0, -8.0, 12, 1, -16.0, 224.0, box='standing')
        all_with_n = tr.scan_floors(
            -64.0, -8.0, 12, 1, -16.0, 224.0, box='standing',
            min_normal_z=0.0, include_normals=True,
        )
        # Steep slope occupies columns x = -8, 8, 24, 40 (indices 3, 4, 5, 6); flat pit is 0..2, flat top is 7..11.
        stand_cols = {i for i, _j, _oz in standable}
        self.assertEqual(stand_cols, {0, 1, 2, 7, 8, 9, 10, 11})
        steep_rows = [row for row in all_with_n if row[5] < trace.FLOOR_NORMAL_Z]
        self.assertEqual({row[0] for row in steep_rows}, {3, 4, 5, 6})
        for _i, _j, _oz, nx_, ny_, nz_ in steep_rows:
            self.assertAlmostEqual(nx_, snx, places=5)
            self.assertAlmostEqual(ny_, 0.0, places=5)
            self.assertAlmostEqual(nz_, snz, places=5)


if __name__ == '__main__':
    unittest.main()
