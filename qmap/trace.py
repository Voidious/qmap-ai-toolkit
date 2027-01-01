"""Numba-accelerated collision tracing for Quake 2 (IBSP38/QBSP38) and Quake 1 (BSP29/BSP2).

Provides one shared trace interface (`BSPTracer`, `box_trace`, `point_contents`,
`box_solid`, `scan_floors`) backed by `@njit(cache=True)` kernels over the flat
NumPy collision arrays from `qmap/bsp.py` (`Q2CollisionArrays` and
`Q1CollisionArrays`):

- **Quake 2 (`IBSP:38`, `QBSP:38`)**: swept box trace against BSP brush planes
  (`CM_BoxTrace` / `CM_RecursiveHullCheck` / `CM_ClipBoxToBrush` / `CM_TestBoxInBrush`
  following q2pro `src/common/cmodel.c`), point contents (`CM_PointContents`),
  optional closed area portals (`close_areaportals=True` / `CM_AreasConnected`),
  and exact analytical Z-interval column floor scanning (`q2_scan_floors`).
  Accepts any box: standing (`BOX_STANDING`), ducked (`BOX_DUCKED`), point
  (`BOX_POINT`), pickup (`BOX_Q2_PICKUP`), or arbitrary `(mins, maxs)`.
- **Quake 1 (`BSP29`, `BSP2`, `BSP2-RMQ`)**: exact iterative `SV_RecursiveHullCheck`
  on clipnodes (hull 1 standing, hull 2 large) and BSP nodes/leaves (hull 0 point),
  plus unified `CONTENTS_*` bitmask mapping so Q1 and Q2 share one trace API.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, Union

import numpy as np
from numba import njit

import bsp as bspfile
import games
import numba_cache


# ------------------------------------------------------------------ constants
DIST_EPSILON = 0.03125  # 1/32 unit (q2pro src/common/cmodel.c & QW world.c)
Q2_SCAN_XY_OFFSET = DIST_EPSILON  # +1/32 XY sample offset for Q2 scan_floors (matches Q1 clipnode tie-breaking)
FLOOR_NORMAL_Z = 0.7  # Q1 sv_phys.c / Q2 p_move.c MIN_STEP_NORMAL (max standable slope ~45.57 deg)

# Native Q2 content bitmask flags (ericw-tools bspfile_q2.hh / q2pro inc/shared/shared.h).
# Q1 leaf/clipnode contents (-1..-6) are mapped onto these same bit flags by the
# shared trace interface so both games speak one content-mask vocabulary.
CONTENTS_EMPTY = 0
CONTENTS_SOLID = 1 << 0          # 0x00000001
CONTENTS_WINDOW = 1 << 1         # 0x00000002
CONTENTS_AUX = 1 << 2            # 0x00000004
CONTENTS_LAVA = 1 << 3           # 0x00000008
CONTENTS_SLIME = 1 << 4          # 0x00000010
CONTENTS_WATER = 1 << 5          # 0x00000020
CONTENTS_MIST = 1 << 6           # 0x00000040
CONTENTS_AREAPORTAL = 1 << 15    # 0x00008000
CONTENTS_PLAYERCLIP = 1 << 16    # 0x00010000
CONTENTS_MONSTERCLIP = 1 << 17   # 0x00020000
CONTENTS_CURRENT_0 = 1 << 18     # 0x00040000
CONTENTS_CURRENT_90 = 1 << 19    # 0x00080000
CONTENTS_CURRENT_180 = 1 << 20   # 0x00100000
CONTENTS_CURRENT_270 = 1 << 21   # 0x00200000
CONTENTS_CURRENT_UP = 1 << 22    # 0x00400000
CONTENTS_CURRENT_DOWN = 1 << 23  # 0x00800000
CONTENTS_ORIGIN = 1 << 24        # 0x01000000
CONTENTS_MONSTER = 1 << 25       # 0x02000000
CONTENTS_DEADMONSTER = 1 << 26   # 0x04000000
CONTENTS_DETAIL = 1 << 27        # 0x08000000
CONTENTS_TRANSLUCENT = 1 << 28   # 0x10000000
CONTENTS_LADDER = 1 << 29        # 0x20000000

# Standard Quake 2 trace masks (q2pro inc/shared/shared.h)
MASK_ALL = -1
MASK_SOLID = CONTENTS_SOLID | CONTENTS_WINDOW
MASK_PLAYERSOLID = CONTENTS_SOLID | CONTENTS_PLAYERCLIP | CONTENTS_WINDOW | CONTENTS_MONSTER
MASK_DEADSOLID = CONTENTS_SOLID | CONTENTS_PLAYERCLIP | CONTENTS_WINDOW
MASK_MONSTERSOLID = CONTENTS_SOLID | CONTENTS_MONSTERCLIP | CONTENTS_WINDOW | CONTENTS_MONSTER
MASK_WATER = CONTENTS_WATER | CONTENTS_LAVA | CONTENTS_SLIME
MASK_OPAQUE = CONTENTS_SOLID | CONTENTS_SLIME | CONTENTS_LAVA
MASK_SHOT = CONTENTS_SOLID | CONTENTS_MONSTER | CONTENTS_WINDOW | CONTENTS_DEADMONSTER

# Q2 surface flags (ericw-tools bspfile_q2.hh / q2pro inc/shared/shared.h)
SURF_LIGHT = 1 << 0
SURF_SLICK = 1 << 1
SURF_SKY = 1 << 2
SURF_WARP = 1 << 3
SURF_TRANS33 = 1 << 4
SURF_TRANS66 = 1 << 5
SURF_FLOWING = 1 << 6
SURF_NODRAW = 1 << 7
SURF_HINT = 1 << 8
SURF_SKIP = 1 << 9

# Raw Q1 BSP29/BSP2 content values (bspfile_q1.hh)
Q1_CONTENTS_EMPTY = -1
Q1_CONTENTS_SOLID = -2
Q1_CONTENTS_WATER = -3
Q1_CONTENTS_SLIME = -4
Q1_CONTENTS_LAVA = -5
Q1_CONTENTS_SKY = -6

# Player & probe box presets sourced from qmap/games.py
BOX_POINT = games.BBox((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
BOX_STANDING = games.Q2.standing_box       # (-16, -16, -24) .. (16, 16, 32)
BOX_DUCKED = games.Q2.ducked_box           # (-16, -16, -24) .. (16, 16, 4)
BOX_Q1_STANDING = games.QW.standing_box    # (-16, -16, -24) .. (16, 16, 32)
BOX_Q2_STANDING = games.Q2.standing_box    # (-16, -16, -24) .. (16, 16, 32)
BOX_Q2_DUCKED = games.Q2.ducked_box        # (-16, -16, -24) .. (16, 16, 4)
BOX_Q1_LARGE = games.BBox((-32.0, -32.0, -24.0), (32.0, 32.0, 64.0))  # Q1 hull 2
BOX_Q2_PICKUP = games.Q2.pickup_box        # (-15, -15, -15) .. (15, 15, 15)


BoxSpec = Union[str, games.BBox, Sequence[Sequence[float]], None]


def resolve_box(box: BoxSpec = 'standing', *, game: str = 'q2') -> games.BBox:
    """Resolve a box preset name, `games.BBox`, or `(mins, maxs)` pair into a `games.BBox`.

    Accepted string presets: `'standing'`, `'ducked'` (Q2 only), `'point'`,
    `'pickup'` (game's pickup box), `'large'` (Q1 hull 2).
    """
    if box is None:
        return BOX_POINT
    if isinstance(box, games.BBox):
        return box
    if isinstance(box, str):
        key = box.strip().lower()
        if key == 'point':
            return BOX_POINT
        spec = games.get_game(game)
        if key == 'standing':
            return spec.standing_box
        if key in ('ducked', 'crouch', 'crouched'):
            if spec.ducked_box is None:
                raise ValueError(f'{spec.name!r} has no ducked/crouch player box')
            return spec.ducked_box
        if key == 'pickup':
            return spec.pickup_box
        if key == 'large':
            return BOX_Q1_LARGE
        raise ValueError(f'unknown box preset: {box!r}')
    if len(box) != 2 or len(box[0]) != 3 or len(box[1]) != 3:
        raise ValueError(f'expected BBox or ((minx, miny, minz), (maxx, maxy, maxz)), got {box!r}')
    mins = (float(box[0][0]), float(box[0][1]), float(box[0][2]))
    maxs = (float(box[1][0]), float(box[1][1]), float(box[1][2]))
    if mins[0] > maxs[0] or mins[1] > maxs[1] or mins[2] > maxs[2]:
        raise ValueError(f'box mins {mins} exceed maxs {maxs}')
    return games.BBox(mins, maxs)


def _q1_hull_for_box(bbox: games.BBox) -> int:
    """Map a `games.BBox` to its Quake 1 BSP hull index (0=point, 1=standing, 2=large)."""
    if bbox == BOX_POINT:
        return 0
    if bbox == BOX_Q1_STANDING:
        return 1
    if bbox == BOX_Q1_LARGE:
        return 2
    raise ValueError(
        f'Quake 1 BSP29/BSP2 only supports point {BOX_POINT.mins}..{BOX_POINT.maxs}, '
        f'standing {BOX_Q1_STANDING.mins}..{BOX_Q1_STANDING.maxs}, or '
        f'large {BOX_Q1_LARGE.mins}..{BOX_Q1_LARGE.maxs} hulls (got {bbox.mins}..{bbox.maxs})'
    )


def _validate_q1_hull_mask(hull: int, mask: int) -> None:
    """Reject liquid-only masks on Q1 clipnode hulls (hulls 1 and 2 contain no liquids)."""
    if hull != 0 and (mask & MASK_WATER) != 0 and (mask & CONTENTS_SOLID) == 0:
        raise ValueError(
            f'Quake 1 clipnode hull {hull} contains no liquid volumes; '
            'use box="point" or point_contents() for liquid-only masks'
        )


@dataclass(frozen=True)
class TraceResult:
    """Result of a box or point trace (matching Q2 `trace_t`, shared across Q1 and Q2)."""

    allsolid: bool
    startsolid: bool
    fraction: float
    endpos: tuple[float, float, float]
    plane_normal: tuple[float, float, float]
    plane_dist: float
    plane_idx: int
    surface_flags: int
    contents: int

    @property
    def hit(self) -> bool:
        return self.fraction < 1.0 or self.startsolid


def _result_from_tuple(t) -> TraceResult:
    (
        allsolid, startsolid, frac,
        endx, endy, endz,
        nx, ny, nz, pdist, pidx, sflags, contents,
    ) = t
    return TraceResult(
        allsolid=bool(allsolid),
        startsolid=bool(startsolid),
        fraction=float(frac),
        endpos=(float(endx), float(endy), float(endz)),
        plane_normal=(float(nx), float(ny), float(nz)),
        plane_dist=float(pdist),
        plane_idx=int(pidx),
        surface_flags=int(sflags),
        contents=int(contents),
    )


# ------------------------------------------------------------------ Q2 @njit kernels
@njit(cache=True)
def q2_point_leafnum(
    headnode,
    node_planes,
    node_children,
    plane_normals,
    plane_dists,
    plane_types,
    x,
    y,
    z,
):
    """Walk the Q2 BSP tree to the leaf index containing `(x, y, z)` (`CM_PointLeafnum`)."""
    num = headnode
    while num >= 0:
        p = node_planes[num]
        pt = plane_types[p]
        if pt == 0:
            d = x - plane_dists[p]
        elif pt == 1:
            d = y - plane_dists[p]
        elif pt == 2:
            d = z - plane_dists[p]
        else:
            d = (
                plane_normals[p, 0] * x
                + plane_normals[p, 1] * y
                + plane_normals[p, 2] * z
                - plane_dists[p]
            )
        num = node_children[num, 0] if d >= 0.0 else node_children[num, 1]
    return -1 - num


@njit(cache=True)
def q2_point_contents(
    headnode,
    node_planes,
    node_children,
    leaf_contents,
    plane_normals,
    plane_dists,
    plane_types,
    x,
    y,
    z,
):
    """Return Q2 `CONTENTS_*` bitmask at `(x, y, z)` on a single model headnode."""
    leaf = q2_point_leafnum(
        headnode, node_planes, node_children, plane_normals, plane_dists, plane_types, x, y, z
    )
    if leaf < 0 or leaf >= len(leaf_contents):
        return np.int32(0)
    return leaf_contents[leaf]


@njit(cache=True)
def q2_point_contents_multi(
    headnodes,
    model_origins,
    node_planes,
    node_children,
    leaf_contents,
    plane_normals,
    plane_dists,
    plane_types,
    x,
    y,
    z,
):
    """Return ORed Q2 `CONTENTS_*` bitmask at `(x, y, z)` across world + static submodels."""
    out = np.int32(0)
    for k in range(len(headnodes)):
        lx = x - model_origins[k, 0]
        ly = y - model_origins[k, 1]
        lz = z - model_origins[k, 2]
        out = np.int32(
            out
            | q2_point_contents(
                headnodes[k],
                node_planes,
                node_children,
                leaf_contents,
                plane_normals,
                plane_dists,
                plane_types,
                lx,
                ly,
                lz,
            )
        )
    return out


@njit(cache=True)
def _q2_test_box_in_brush(
    brush_idx,
    brush_firstside,
    brush_numsides,
    brushside_planes,
    plane_normals,
    plane_dists,
    cx,
    cy,
    cz,
    ex,
    ey,
    ez,
    ispoint,
):
    """Exact q2pro `CM_TestBoxInBrush`: True iff box centered at `(cx, cy, cz)` with
    half-extents `(ex, ey, ez)` intersects/touches convex brush `brush_idx`."""
    numsides = brush_numsides[brush_idx]
    if numsides <= 0:
        return False
    firstside = brush_firstside[brush_idx]
    for i in range(numsides):
        p = brushside_planes[firstside + i]
        nx = plane_normals[p, 0]
        ny = plane_normals[p, 1]
        nz = plane_normals[p, 2]
        dist = plane_dists[p]
        if not ispoint:
            dist += abs(nx) * ex + abs(ny) * ey + abs(nz) * ez
        if nx * cx + ny * cy + nz * cz - dist > 0.0:
            return False
    return True


@njit(cache=True)
def q2_box_solid(
    headnode,
    node_planes,
    node_children,
    leaf_firstbrush,
    leaf_numbrushes,
    leafbrushes,
    brush_firstside,
    brush_numsides,
    brush_contents,
    brushside_planes,
    plane_normals,
    plane_dists,
    plane_types,
    x,
    y,
    z,
    minx,
    miny,
    minz,
    maxx,
    maxy,
    maxz,
    contentmask,
):
    """Fast early-exit stationary box solidity test against a single Q2 BSP headnode.

    Matches `CM_BoxTrace(pos, pos, mins, maxs, headnode, contentmask).startsolid`
    without per-call allocations or surface/normal bookkeeping.
    """
    ox = 0.5 * (minx + maxx)
    oy = 0.5 * (miny + maxy)
    oz = 0.5 * (minz + maxz)
    ex = 0.5 * (maxx - minx)
    ey = 0.5 * (maxy - miny)
    ez = 0.5 * (maxz - minz)
    cx = x + ox
    cy = y + oy
    cz = z + oz
    ispoint = ex == 0.0 and ey == 0.0 and ez == 0.0

    MAXD = 256
    st_num = np.empty(MAXD, np.int32)
    sp = 0
    num = np.int32(headnode)
    eps = DIST_EPSILON

    while True:
        while num >= 0:
            p = node_planes[num]
            pt = plane_types[p]
            if pt == 0:
                d = cx - plane_dists[p]
                pad = ex + eps
            elif pt == 1:
                d = cy - plane_dists[p]
                pad = ey + eps
            elif pt == 2:
                d = cz - plane_dists[p]
                pad = ez + eps
            else:
                nx = plane_normals[p, 0]
                ny = plane_normals[p, 1]
                nz = plane_normals[p, 2]
                d = nx * cx + ny * cy + nz * cz - plane_dists[p]
                pad = (0.0 if ispoint else (abs(nx) * ex + abs(ny) * ey + abs(nz) * ez)) + eps
            if d >= pad:
                num = node_children[num, 0]
            elif d <= -pad:
                num = node_children[num, 1]
            else:
                if sp < MAXD:
                    st_num[sp] = node_children[num, 1]
                    sp += 1
                num = node_children[num, 0]

        leaf = -1 - num
        if 0 <= leaf < len(leaf_numbrushes):
            nb = leaf_numbrushes[leaf]
            if nb > 0:
                fb = leaf_firstbrush[leaf]
                for k in range(fb, fb + nb):
                    b = leafbrushes[k]
                    if (brush_contents[b] & contentmask) == 0:
                        continue
                    if _q2_test_box_in_brush(
                        b,
                        brush_firstside,
                        brush_numsides,
                        brushside_planes,
                        plane_normals,
                        plane_dists,
                        cx,
                        cy,
                        cz,
                        ex,
                        ey,
                        ez,
                        ispoint,
                    ):
                        return True

        if sp == 0:
            return False
        sp -= 1
        num = st_num[sp]


@njit(cache=True)
def q2_box_solid_multi(
    headnodes,
    model_origins,
    node_planes,
    node_children,
    leaf_firstbrush,
    leaf_numbrushes,
    leafbrushes,
    brush_firstside,
    brush_numsides,
    brush_contents,
    brushside_planes,
    plane_normals,
    plane_dists,
    plane_types,
    x,
    y,
    z,
    minx,
    miny,
    minz,
    maxx,
    maxy,
    maxz,
    contentmask,
):
    """Fast early-exit stationary box solidity test across world + static submodels."""
    for k in range(len(headnodes)):
        if q2_box_solid(
            headnodes[k],
            node_planes,
            node_children,
            leaf_firstbrush,
            leaf_numbrushes,
            leafbrushes,
            brush_firstside,
            brush_numsides,
            brush_contents,
            brushside_planes,
            plane_normals,
            plane_dists,
            plane_types,
            x - model_origins[k, 0],
            y - model_origins[k, 1],
            z - model_origins[k, 2],
            minx,
            miny,
            minz,
            maxx,
            maxy,
            maxz,
            contentmask,
        ):
            return True
    return False


@njit(cache=True)
def _q2_clip_box_to_brush(
    brush_idx,
    brush_firstside,
    brush_numsides,
    brush_contents,
    brushside_planes,
    brushside_texinfo,
    texinfo_flags,
    plane_normals,
    plane_dists,
    sx,
    sy,
    sz,
    ex_pos,
    ey_pos,
    ez_pos,
    ext_x,
    ext_y,
    ext_z,
    ispoint,
    allsolid,
    startsolid,
    best_frac,
    best_nx,
    best_ny,
    best_nz,
    best_dist,
    best_plane,
    best_surf,
    best_contents,
):
    """Exact q2pro `CM_ClipBoxToBrush` against convex brush `brush_idx`."""
    numsides = brush_numsides[brush_idx]
    if numsides <= 0:
        return (
            allsolid, startsolid, best_frac,
            best_nx, best_ny, best_nz, best_dist, best_plane, best_surf, best_contents,
        )

    firstside = brush_firstside[brush_idx]
    enterfrac = -1.0
    leavefrac = 1.0
    clipplane = np.int32(-1)
    leadside = np.int32(-1)
    getout = False
    startout = False
    eps = DIST_EPSILON

    for i in range(numsides):
        side = firstside + i
        p = brushside_planes[side]
        nx = plane_normals[p, 0]
        ny = plane_normals[p, 1]
        nz = plane_normals[p, 2]
        dist = plane_dists[p]
        if not ispoint:
            dist += abs(nx) * ext_x + abs(ny) * ext_y + abs(nz) * ext_z
        d1 = nx * sx + ny * sy + nz * sz - dist
        d2 = nx * ex_pos + ny * ey_pos + nz * ez_pos - dist

        if d2 > 0.0:
            getout = True
        if d1 > 0.0:
            startout = True

        # Completely in front of this face -> no intersection with brush
        if d1 > 0.0 and (d2 >= eps or d2 >= d1):
            return (
                allsolid, startsolid, best_frac,
                best_nx, best_ny, best_nz, best_dist, best_plane, best_surf, best_contents,
            )

        # Does not cross this plane
        if d1 <= 0.0 and d2 <= 0.0:
            continue

        # Crosses plane
        if d1 > d2:  # enter
            f = (d1 - eps) / (d1 - d2)
            if f < 0.0:
                f = 0.0
            if f > enterfrac:
                enterfrac = f
                clipplane = p
                leadside = side
        else:  # leave
            f = (d1 + eps) / (d1 - d2)
            if f < leavefrac:
                leavefrac = f

    if not startout:
        startsolid = True
        if not getout:
            allsolid = True
            best_frac = 0.0
            best_contents = brush_contents[brush_idx]
        return (
            allsolid, startsolid, best_frac,
            best_nx, best_ny, best_nz, best_dist, best_plane, best_surf, best_contents,
        )

    if enterfrac < leavefrac:
        if enterfrac > -1.0 and enterfrac < best_frac:
            if enterfrac < 0.0:
                enterfrac = 0.0
            best_frac = enterfrac
            best_plane = clipplane
            best_nx = plane_normals[clipplane, 0]
            best_ny = plane_normals[clipplane, 1]
            best_nz = plane_normals[clipplane, 2]
            best_dist = plane_dists[clipplane]
            ti = brushside_texinfo[leadside]
            if 0 <= ti < len(texinfo_flags):
                best_surf = texinfo_flags[ti]
            else:
                best_surf = np.int32(0)
            best_contents = brush_contents[brush_idx]

    return (
        allsolid, startsolid, best_frac,
        best_nx, best_ny, best_nz, best_dist, best_plane, best_surf, best_contents,
    )


@njit(cache=True)
def q2_box_trace(
    headnode,
    node_planes,
    node_children,
    leaf_firstbrush,
    leaf_numbrushes,
    leafbrushes,
    brush_firstside,
    brush_numsides,
    brush_contents,
    brushside_planes,
    brushside_texinfo,
    texinfo_flags,
    plane_normals,
    plane_dists,
    plane_types,
    sx,
    sy,
    sz,
    ex_pos,
    ey_pos,
    ez_pos,
    minx,
    miny,
    minz,
    maxx,
    maxy,
    maxz,
    contentmask,
):
    """Iterative q2pro-style `CM_BoxTrace` on a single Q2 BSP headnode.

    Slightly stricter than q2pro on grazing starts: node culling pads the box
    half-extent by `DIST_EPSILON`, so a sweep that starts flush against a wall
    plane visits that brush and reports solid where q2pro can let it slide.

    Returns 13-tuple:
      `(allsolid, startsolid, fraction, endx, endy, endz,
        plane_nx, plane_ny, plane_nz, plane_dist, plane_idx, surface_flags, contents)`
    """
    # Center asymmetric boxes (e.g. standing -16,-16,-24..16,16,32 or ducked ..4)
    ox = 0.5 * (minx + maxx)
    oy = 0.5 * (miny + maxy)
    oz = 0.5 * (minz + maxz)
    ext_x = 0.5 * (maxx - minx)
    ext_y = 0.5 * (maxy - miny)
    ext_z = 0.5 * (maxz - minz)
    ispoint = ext_x == 0.0 and ext_y == 0.0 and ext_z == 0.0

    ts_x = sx + ox
    ts_y = sy + oy
    ts_z = sz + oz
    te_x = ex_pos + ox
    te_y = ey_pos + oy
    te_z = ez_pos + oz

    allsolid = False
    startsolid = False
    best_frac = 1.0
    best_nx = 0.0
    best_ny = 0.0
    best_nz = 0.0
    best_dist = 0.0
    best_plane = np.int32(-1)
    best_surf = np.int32(0)
    best_contents = np.int32(0)

    eps = DIST_EPSILON
    MAXD = 256

    # Stationary position test (`start == end`): CM_BoxLeafnums + CM_TestInLeaf
    if sx == ex_pos and sy == ey_pos and sz == ez_pos:
        st_num = np.empty(MAXD, np.int32)
        sp = 0
        num = np.int32(headnode)
        while True:
            while num >= 0:
                p = node_planes[num]
                pt = plane_types[p]
                if pt == 0:
                    d = ts_x - plane_dists[p]
                    pad = ext_x + eps
                elif pt == 1:
                    d = ts_y - plane_dists[p]
                    pad = ext_y + eps
                elif pt == 2:
                    d = ts_z - plane_dists[p]
                    pad = ext_z + eps
                else:
                    nx = plane_normals[p, 0]
                    ny = plane_normals[p, 1]
                    nz = plane_normals[p, 2]
                    d = nx * ts_x + ny * ts_y + nz * ts_z - plane_dists[p]
                    pad = (0.0 if ispoint else (abs(nx) * ext_x + abs(ny) * ext_y + abs(nz) * ext_z)) + eps
                if d >= pad:
                    num = node_children[num, 0]
                elif d <= -pad:
                    num = node_children[num, 1]
                else:
                    if sp < MAXD:
                        st_num[sp] = node_children[num, 1]
                        sp += 1
                    num = node_children[num, 0]

            leaf = -1 - num
            if 0 <= leaf < len(leaf_numbrushes):
                nb = leaf_numbrushes[leaf]
                if nb > 0:
                    fb = leaf_firstbrush[leaf]
                    for k in range(fb, fb + nb):
                        b = leafbrushes[k]
                        if (brush_contents[b] & contentmask) == 0:
                            continue
                        if _q2_test_box_in_brush(
                            b,
                            brush_firstside,
                            brush_numsides,
                            brushside_planes,
                            plane_normals,
                            plane_dists,
                            ts_x,
                            ts_y,
                            ts_z,
                            ext_x,
                            ext_y,
                            ext_z,
                            ispoint,
                        ):
                            return (
                                True, True, 0.0,
                                sx, sy, sz,
                                0.0, 0.0, 0.0, 0.0, np.int32(-1), np.int32(0), brush_contents[b],
                            )

            if sp == 0:
                return (
                    False, False, 1.0,
                    sx, sy, sz,
                    0.0, 0.0, 0.0, 0.0, np.int32(-1), np.int32(0), np.int32(0),
                )
            sp -= 1
            num = st_num[sp]

    # Swept box trace: iterative CM_RecursiveHullCheck
    st_num = np.empty(MAXD, np.int32)
    st_f1 = np.empty(MAXD, np.float64)
    st_f2 = np.empty(MAXD, np.float64)
    st_x1 = np.empty(MAXD, np.float64)
    st_y1 = np.empty(MAXD, np.float64)
    st_z1 = np.empty(MAXD, np.float64)
    st_x2 = np.empty(MAXD, np.float64)
    st_y2 = np.empty(MAXD, np.float64)
    st_z2 = np.empty(MAXD, np.float64)

    # Zero-clear-cost stack deduplication for up to 64 distinct matching brushes per trace.
    # _q2_clip_box_to_brush is idempotent, so overflowing 64 distinct brushes stays 100% exact.
    seen = np.empty(64, np.int32)
    n_seen = 0

    sp = 0
    num = np.int32(headnode)
    p1f = 0.0
    p2f = 1.0
    p1x = ts_x
    p1y = ts_y
    p1z = ts_z
    p2x = te_x
    p2y = te_y
    p2z = te_z

    while True:
        # Traverse down to a leaf (pruning any segment beyond best_frac)
        if best_frac > p1f:
            while num >= 0:
                p = node_planes[num]
                pt = plane_types[p]
                if pt == 0:
                    t1 = p1x - plane_dists[p]
                    t2 = p2x - plane_dists[p]
                    offset = ext_x
                elif pt == 1:
                    t1 = p1y - plane_dists[p]
                    t2 = p2y - plane_dists[p]
                    offset = ext_y
                elif pt == 2:
                    t1 = p1z - plane_dists[p]
                    t2 = p2z - plane_dists[p]
                    offset = ext_z
                else:
                    nx = plane_normals[p, 0]
                    ny = plane_normals[p, 1]
                    nz = plane_normals[p, 2]
                    dist = plane_dists[p]
                    t1 = nx * p1x + ny * p1y + nz * p1z - dist
                    t2 = nx * p2x + ny * p2y + nz * p2z - dist
                    offset = 0.0 if ispoint else (abs(nx) * ext_x + abs(ny) * ext_y + abs(nz) * ext_z)

                pad = offset + eps
                if t1 >= pad and t2 >= pad:
                    num = node_children[num, 0]
                    continue
                if t1 <= -pad and t2 <= -pad:
                    num = node_children[num, 1]
                    continue

                if t1 < t2:
                    idist = 1.0 / (t1 - t2)
                    side = 1
                    frac2 = (t1 + pad) * idist
                    frac = (t1 - pad) * idist
                elif t1 > t2:
                    idist = 1.0 / (t1 - t2)
                    side = 0
                    frac2 = (t1 - pad) * idist
                    frac = (t1 + pad) * idist
                else:
                    side = 0
                    frac = 1.0
                    frac2 = 0.0

                if frac < 0.0:
                    frac = 0.0
                elif frac > 1.0:
                    frac = 1.0
                if frac2 < 0.0:
                    frac2 = 0.0
                elif frac2 > 1.0:
                    frac2 = 1.0

                midf2 = p1f + (p2f - p1f) * frac2
                if midf2 < best_frac and sp < MAXD:
                    st_num[sp] = node_children[num, 1 - side]
                    st_f1[sp] = midf2
                    st_f2[sp] = p2f
                    st_x1[sp] = p1x + (p2x - p1x) * frac2
                    st_y1[sp] = p1y + (p2y - p1y) * frac2
                    st_z1[sp] = p1z + (p2z - p1z) * frac2
                    st_x2[sp] = p2x
                    st_y2[sp] = p2y
                    st_z2[sp] = p2z
                    sp += 1

                midf1 = p1f + (p2f - p1f) * frac
                p2x = p1x + (p2x - p1x) * frac
                p2y = p1y + (p2y - p1y) * frac
                p2z = p1z + (p2z - p1z) * frac
                p2f = midf1
                num = node_children[num, side]

            # Leaf reached: CM_TraceToLeaf
            leaf = -1 - num
            if 0 <= leaf < len(leaf_numbrushes):
                nb = leaf_numbrushes[leaf]
                if nb > 0:
                    fb = leaf_firstbrush[leaf]
                    for k in range(fb, fb + nb):
                        b = leafbrushes[k]
                        if (brush_contents[b] & contentmask) == 0:
                            continue
                        dup = False
                        for si in range(n_seen):
                            if seen[si] == b:
                                dup = True
                                break
                        if dup:
                            continue
                        if n_seen < 64:
                            seen[n_seen] = b
                            n_seen += 1
                        (
                            allsolid, startsolid, best_frac,
                            best_nx, best_ny, best_nz, best_dist,
                            best_plane, best_surf, best_contents,
                        ) = _q2_clip_box_to_brush(
                            b,
                            brush_firstside,
                            brush_numsides,
                            brush_contents,
                            brushside_planes,
                            brushside_texinfo,
                            texinfo_flags,
                            plane_normals,
                            plane_dists,
                            ts_x,
                            ts_y,
                            ts_z,
                            te_x,
                            te_y,
                            te_z,
                            ext_x,
                            ext_y,
                            ext_z,
                            ispoint,
                            allsolid,
                            startsolid,
                            best_frac,
                            best_nx,
                            best_ny,
                            best_nz,
                            best_dist,
                            best_plane,
                            best_surf,
                            best_contents,
                        )
                        if allsolid:
                            return (
                                True, True, 0.0,
                                sx, sy, sz,
                                best_nx, best_ny, best_nz, best_dist,
                                best_plane, best_surf, best_contents,
                            )

        if sp == 0:
            break
        sp -= 1
        num = st_num[sp]
        p1f = st_f1[sp]
        p2f = st_f2[sp]
        p1x = st_x1[sp]
        p1y = st_y1[sp]
        p1z = st_z1[sp]
        p2x = st_x2[sp]
        p2y = st_y2[sp]
        p2z = st_z2[sp]

    if best_frac == 1.0:
        endx, endy, endz = ex_pos, ey_pos, ez_pos
    else:
        endx = sx + best_frac * (ex_pos - sx)
        endy = sy + best_frac * (ey_pos - sy)
        endz = sz + best_frac * (ez_pos - sz)
    return (
        allsolid, startsolid, best_frac,
        endx, endy, endz,
        best_nx, best_ny, best_nz, best_dist, best_plane, best_surf, best_contents,
    )


@njit(cache=True)
def q2_box_trace_multi(
    headnodes,
    model_origins,
    node_planes,
    node_children,
    leaf_firstbrush,
    leaf_numbrushes,
    leafbrushes,
    brush_firstside,
    brush_numsides,
    brush_contents,
    brushside_planes,
    brushside_texinfo,
    texinfo_flags,
    plane_normals,
    plane_dists,
    plane_types,
    sx,
    sy,
    sz,
    ex_pos,
    ey_pos,
    ez_pos,
    minx,
    miny,
    minz,
    maxx,
    maxy,
    maxz,
    contentmask,
):
    """Run `q2_box_trace` across world + static submodels and combine closest impact."""
    any_startsolid = False
    best_frac = 1.0
    best_nx = 0.0
    best_ny = 0.0
    best_nz = 0.0
    best_dist = 0.0
    best_plane = np.int32(-1)
    best_surf = np.int32(0)
    best_contents = np.int32(0)

    for k in range(len(headnodes)):
        mox = model_origins[k, 0]
        moy = model_origins[k, 1]
        moz = model_origins[k, 2]
        (
            allsolid, startsolid, frac,
            _endx, _endy, _endz,
            nx, ny, nz, pdist, pidx, sflags, contents,
        ) = q2_box_trace(
            headnodes[k],
            node_planes,
            node_children,
            leaf_firstbrush,
            leaf_numbrushes,
            leafbrushes,
            brush_firstside,
            brush_numsides,
            brush_contents,
            brushside_planes,
            brushside_texinfo,
            texinfo_flags,
            plane_normals,
            plane_dists,
            plane_types,
            sx - mox,
            sy - moy,
            sz - moz,
            ex_pos - mox,
            ey_pos - moy,
            ez_pos - moz,
            minx,
            miny,
            minz,
            maxx,
            maxy,
            maxz,
            contentmask,
        )
        if startsolid:
            any_startsolid = True
        if allsolid:
            return (
                True, True, 0.0,
                sx, sy, sz,
                nx, ny, nz, pdist, pidx, sflags, contents,
            )
        if frac < best_frac:
            best_frac = frac
            best_nx = nx
            best_ny = ny
            best_nz = nz
            # Plane dist in world space shifts by dot(normal, model_origin)
            best_dist = pdist + nx * mox + ny * moy + nz * moz
            best_plane = pidx
            best_surf = sflags
            best_contents = contents

    if best_frac == 1.0:
        endx, endy, endz = ex_pos, ey_pos, ez_pos
    else:
        endx = sx + best_frac * (ex_pos - sx)
        endy = sy + best_frac * (ey_pos - sy)
        endz = sz + best_frac * (ez_pos - sz)
    return (
        False, any_startsolid, best_frac,
        endx, endy, endz,
        best_nx, best_ny, best_nz, best_dist, best_plane, best_surf, best_contents,
    )


@njit(cache=True)
def _merge_z_intervals_with_normals(iv_lo, iv_hi, iv_nx, iv_ny, iv_nz, n_iv, eps):
    """Insertion-sort and merge `[lo, hi]` Z intervals with top-surface normals in place."""
    for a in range(1, n_iv):
        lo_k = iv_lo[a]
        hi_k = iv_hi[a]
        nx_k = iv_nx[a]
        ny_k = iv_ny[a]
        nz_k = iv_nz[a]
        b = a - 1
        while b >= 0 and iv_lo[b] > lo_k:
            iv_lo[b + 1] = iv_lo[b]
            iv_hi[b + 1] = iv_hi[b]
            iv_nx[b + 1] = iv_nx[b]
            iv_ny[b + 1] = iv_ny[b]
            iv_nz[b + 1] = iv_nz[b]
            b -= 1
        iv_lo[b + 1] = lo_k
        iv_hi[b + 1] = hi_k
        iv_nx[b + 1] = nx_k
        iv_ny[b + 1] = ny_k
        iv_nz[b + 1] = nz_k

    m = 0
    for a in range(n_iv):
        if m == 0 or iv_lo[a] > iv_hi[m - 1] + eps:
            iv_lo[m] = iv_lo[a]
            iv_hi[m] = iv_hi[a]
            iv_nx[m] = iv_nx[a]
            iv_ny[m] = iv_ny[a]
            iv_nz[m] = iv_nz[a]
            m += 1
        elif iv_hi[a] > iv_hi[m - 1] + 1e-6:
            iv_hi[m - 1] = iv_hi[a]
            iv_nx[m - 1] = iv_nx[a]
            iv_ny[m - 1] = iv_ny[a]
            iv_nz[m - 1] = iv_nz[a]
        elif iv_hi[a] >= iv_hi[m - 1] - 1e-6:
            if iv_hi[a] > iv_hi[m - 1]:
                iv_hi[m - 1] = iv_hi[a]
            if iv_nz[a] > iv_nz[m - 1]:
                iv_nx[m - 1] = iv_nx[a]
                iv_ny[m - 1] = iv_ny[a]
                iv_nz[m - 1] = iv_nz[a]
    return m


@njit(cache=True)
def q2_scan_floors_with_normals(
    headnodes,
    model_origins,
    node_planes,
    node_children,
    leaf_contents,
    leaf_firstbrush,
    leaf_numbrushes,
    leafbrushes,
    brush_firstside,
    brush_numsides,
    brush_contents,
    brushside_planes,
    plane_normals,
    plane_dists,
    plane_types,
    x0,
    y0,
    nx,
    ny,
    zlo,
    zhi,
    minx,
    miny,
    minz,
    maxx,
    maxy,
    maxz,
    contentmask,
    grid_step=16.0,
    xy_offset=Q2_SCAN_XY_OFFSET,
    min_normal_z=FLOOR_NORMAL_Z,
):
    """Find floor origins `(i, j, oz, nx, ny, nz)` per grid column on a Q2 BSP.

    Uses a single BSP column traversal per `(i, j)` cell and exact analytical 1D
    Z-interval clipping against each solid brush overlapping the column, tracking
    the outward plane normal of each merged interval's top surface and filtering
    to `normal.z >= min_normal_z` (default `FLOOR_NORMAL_Z = 0.7`, matching Q2
    `p_move.c` `MIN_STEP_NORMAL`; pass `0.0` to retain steep unstandable slopes).

    Samples `(x, y)` at cell center `+ xy_offset` (default `Q2_SCAN_XY_OFFSET = 1/32`)
    so Q2's closed brush boundary breaks ties in the `(+X, +Y)` direction like Q1
    clipnodes, keeping 40u/48u corridors whose walls sit 8u off the 16u grid walkable
    while still blocking 32u doorways. Callers performing per-cell edge/solidity checks
    on Q2 (e.g. `vprofile.py`) should use the same `Q2_SCAN_XY_OFFSET`.
    """
    ox = 0.5 * (minx + maxx)
    oy = 0.5 * (miny + maxy)
    oz_ofs = 0.5 * (minz + maxz)
    ex = 0.5 * (maxx - minx)
    ey = 0.5 * (maxy - miny)
    ez = 0.5 * (maxz - minz)
    ispoint = ex == 0.0 and ey == 0.0 and ez == 0.0
    eps = DIST_EPSILON

    cz_lo = zlo + oz_ofs
    cz_hi = zhi + oz_ofs
    cz_mid = 0.5 * (cz_lo + cz_hi)
    cz_half = 0.5 * (cz_hi - cz_lo) + ez

    n_brushes = len(brush_contents)
    brush_checked = np.zeros(n_brushes, np.int32)
    check_id = np.int32(0)

    MAXD = 256
    st_num = np.empty(MAXD, np.int32)

    CAP = 512
    iv_lo = np.empty(CAP, np.float64)
    iv_hi = np.empty(CAP, np.float64)
    iv_nx = np.empty(CAP, np.float64)
    iv_ny = np.empty(CAP, np.float64)
    iv_nz = np.empty(CAP, np.float64)

    out = []
    half_cell = 0.5 * grid_step

    for i in range(nx):
        x = x0 + i * grid_step + half_cell + xy_offset
        for j in range(ny):
            y = y0 + j * grid_step + half_cell + xy_offset
            check_id += np.int32(1)
            if check_id >= np.int32(2147483600):
                brush_checked[:] = np.int32(0)
                check_id = np.int32(1)

            n_iv = 0
            for mk in range(len(headnodes)):
                mox = model_origins[mk, 0]
                moy = model_origins[mk, 1]
                moz = model_origins[mk, 2]
                cx = x - mox + ox
                cy = y - moy + oy
                lcz_mid = cz_mid - moz
                lcz_lo = cz_lo - moz
                lcz_hi = cz_hi - moz

                sp = 0
                num = headnodes[mk]
                while True:
                    while num >= 0:
                        p = node_planes[num]
                        pt = plane_types[p]
                        if pt == 0:
                            d = cx - plane_dists[p]
                            pad = ex + eps
                        elif pt == 1:
                            d = cy - plane_dists[p]
                            pad = ey + eps
                        elif pt == 2:
                            d = lcz_mid - plane_dists[p]
                            pad = cz_half + eps
                        else:
                            pnx = plane_normals[p, 0]
                            pny = plane_normals[p, 1]
                            pnz = plane_normals[p, 2]
                            d = pnx * cx + pny * cy + pnz * lcz_mid - plane_dists[p]
                            pad = (abs(pnx) * ex + abs(pny) * ey + abs(pnz) * cz_half) + eps
                        if d >= pad:
                            num = node_children[num, 0]
                        elif d <= -pad:
                            num = node_children[num, 1]
                        else:
                            if sp < MAXD:
                                st_num[sp] = node_children[num, 1]
                                sp += 1
                            num = node_children[num, 0]

                    leaf = -1 - num
                    if 0 <= leaf < len(leaf_numbrushes):
                        nb = leaf_numbrushes[leaf]
                        if nb > 0:
                            fb = leaf_firstbrush[leaf]
                            for kb in range(fb, fb + nb):
                                b = leafbrushes[kb]
                                if (brush_contents[b] & contentmask) == 0:
                                    continue
                                if brush_checked[b] == check_id:
                                    continue
                                brush_checked[b] = check_id
                                ns = brush_numsides[b]
                                if ns <= 0:
                                    continue
                                fs = brush_firstside[b]
                                # Intersect 1D vertical line (cx, cy, cz) with expanded brush half-spaces
                                b_lo = lcz_lo - 1.0
                                b_hi = lcz_hi + 1.0
                                b_hi_nx = 0.0
                                b_hi_ny = 0.0
                                b_hi_nz = 0.0
                                valid = True
                                for s in range(fs, fs + ns):
                                    p = brushside_planes[s]
                                    pnx = plane_normals[p, 0]
                                    pny = plane_normals[p, 1]
                                    pnz = plane_normals[p, 2]
                                    dist = plane_dists[p]
                                    if not ispoint:
                                        dist += abs(pnx) * ex + abs(pny) * ey + abs(pnz) * ez
                                    rhs = dist - (pnx * cx + pny * cy)
                                    if pnz > 1e-12:
                                        lim = rhs / pnz
                                        if lim < b_hi - 1e-6:
                                            b_hi = lim
                                            b_hi_nx = pnx
                                            b_hi_ny = pny
                                            b_hi_nz = pnz
                                        elif lim <= b_hi + 1e-6:
                                            if lim < b_hi:
                                                b_hi = lim
                                            if pnz > b_hi_nz:
                                                b_hi_nx = pnx
                                                b_hi_ny = pny
                                                b_hi_nz = pnz
                                    elif pnz < -1e-12:
                                        lim = rhs / pnz
                                        if lim > b_lo:
                                            b_lo = lim
                                    else:
                                        if rhs < 0.0:
                                            valid = False
                                            break
                                    if b_lo > b_hi:
                                        valid = False
                                        break
                                if valid:
                                    w_lo = b_lo + moz - oz_ofs
                                    w_hi = b_hi + moz - oz_ofs
                                    if w_hi >= zlo and w_lo <= zhi:
                                        if n_iv >= CAP:
                                            n_iv = _merge_z_intervals_with_normals(
                                                iv_lo, iv_hi, iv_nx, iv_ny, iv_nz, n_iv, eps
                                            )
                                        if n_iv < CAP:
                                            iv_lo[n_iv] = w_lo
                                            iv_hi[n_iv] = w_hi
                                            iv_nx[n_iv] = b_hi_nx
                                            iv_ny[n_iv] = b_hi_ny
                                            iv_nz[n_iv] = b_hi_nz
                                            n_iv += 1

                    if sp == 0:
                        break
                    sp -= 1
                    num = st_num[sp]

            if n_iv == 0:
                continue
            m = _merge_z_intervals_with_normals(iv_lo, iv_hi, iv_nx, iv_ny, iv_nz, n_iv, eps)
            for k in range(m):
                oz = iv_hi[k]
                if oz < zlo or oz >= zhi:
                    continue
                oz_clear = oz + eps
                if oz_clear >= zhi:
                    continue
                if min_normal_z > 0.0 and iv_nz[k] < min_normal_z:
                    continue
                # Reject tops of outer world shell whose open space above is qbsp outside-fill void.
                # Do NOT test against full `contentmask`: in Q2 BSP38, non-splitting detail brushes
                # (CONTENTS_PLAYERCLIP, CONTENTS_WINDOW, etc.) OR their bits into the enclosing
                # open leaf's `leaf_contents`, even outside the brush itself. The analytical brush
                # pass above already clipped against every brush matching `contentmask`, whereas
                # CONTENTS_SOLID leaves are either inside solid brushes (already clipped above) or
                # qbsp outside-fill void (cluster -1, with no brush covering the exterior) — and
                # rejecting that exterior void is all this post-check needs to do.
                pc = q2_point_contents_multi(
                    headnodes,
                    model_origins,
                    node_planes,
                    node_children,
                    leaf_contents,
                    plane_normals,
                    plane_dists,
                    plane_types,
                    x,
                    y,
                    oz_clear,
                )
                if (pc & CONTENTS_SOLID) != 0:
                    continue
                out.append((i, j, oz_clear, iv_nx[k], iv_ny[k], iv_nz[k]))

    return out


@njit(cache=True)
def q2_scan_floors(
    headnodes,
    model_origins,
    node_planes,
    node_children,
    leaf_contents,
    leaf_firstbrush,
    leaf_numbrushes,
    leafbrushes,
    brush_firstside,
    brush_numsides,
    brush_contents,
    brushside_planes,
    plane_normals,
    plane_dists,
    plane_types,
    x0,
    y0,
    nx,
    ny,
    zlo,
    zhi,
    minx,
    miny,
    minz,
    maxx,
    maxy,
    maxz,
    contentmask,
    grid_step=16.0,
    xy_offset=Q2_SCAN_XY_OFFSET,
    min_normal_z=FLOOR_NORMAL_Z,
):
    """Find all standable player origins `(i, j, oz)` per grid column on a Q2 BSP (`normal.z >= min_normal_z`)."""
    rows = q2_scan_floors_with_normals(
        headnodes,
        model_origins,
        node_planes,
        node_children,
        leaf_contents,
        leaf_firstbrush,
        leaf_numbrushes,
        leafbrushes,
        brush_firstside,
        brush_numsides,
        brush_contents,
        brushside_planes,
        plane_normals,
        plane_dists,
        plane_types,
        x0,
        y0,
        nx,
        ny,
        zlo,
        zhi,
        minx,
        miny,
        minz,
        maxx,
        maxy,
        maxz,
        contentmask,
        grid_step,
        xy_offset,
        min_normal_z,
    )
    out = []
    for k in range(len(rows)):
        i, j, oz, _, _, _ = rows[k]
        out.append((i, j, oz))
    return out


# ------------------------------------------------------------------ Q1 @njit kernels
@njit(cache=True)
def q1_contents_to_mask(raw_contents):
    """Map raw Quake 1 BSP content value (-1..-6) to unified Q2-style `CONTENTS_*` bitmask."""
    if raw_contents == -2:
        return np.int32(CONTENTS_SOLID)
    if raw_contents == -3:
        return np.int32(CONTENTS_WATER)
    if raw_contents == -4:
        return np.int32(CONTENTS_SLIME)
    if raw_contents == -5:
        return np.int32(CONTENTS_LAVA)
    if raw_contents == -6:
        return np.int32(CONTENTS_SOLID)
    return np.int32(CONTENTS_EMPTY)


@njit(cache=True)
def q1_leaf_contents_raw(headnode, node_planes, node_children, leaf_contents, plane_normals, plane_dists, x, y, z):
    """Walk Q1 hull-0 BSP nodes to raw leaf contents (-1 empty, -2 solid, -3 water, -4 slime, -5 lava, -6 sky)."""
    n = headnode
    while n >= 0:
        p = node_planes[n]
        d = plane_normals[p, 0] * x + plane_normals[p, 1] * y + plane_normals[p, 2] * z - plane_dists[p]
        n = node_children[n, 0] if d >= 0.0 else node_children[n, 1]
    leaf = -1 - n
    if leaf < 0 or leaf >= len(leaf_contents):
        return np.int64(-1)
    return leaf_contents[leaf]


@njit(cache=True)
def q1_clip_contents_raw(headnode, clipnode_planes, clipnode_children, plane_normals, plane_dists, x, y, z):
    """Walk Q1 clipnode tree (hull 1 or 2) to raw negative content value (-1 empty, -2 solid, ...)."""
    n = headnode
    while n >= 0:
        p = clipnode_planes[n]
        d = plane_normals[p, 0] * x + plane_normals[p, 1] * y + plane_normals[p, 2] * z - plane_dists[p]
        n = clipnode_children[n, 0] if d >= 0.0 else clipnode_children[n, 1]
    return n


@njit(cache=True)
def q1_point_contents(headnode, node_planes, node_children, leaf_contents, plane_normals, plane_dists, x, y, z):
    """Return unified `CONTENTS_*` bitmask at `(x, y, z)` on Q1 hull 0."""
    raw = q1_leaf_contents_raw(headnode, node_planes, node_children, leaf_contents, plane_normals, plane_dists, x, y, z)
    return q1_contents_to_mask(raw)


@njit(cache=True)
def q1_point_contents_multi(
    headnodes0,
    model_origins,
    node_planes,
    node_children,
    leaf_contents,
    plane_normals,
    plane_dists,
    x,
    y,
    z,
):
    """Return ORed unified `CONTENTS_*` bitmask across Q1 world + static submodels."""
    out = np.int32(0)
    for k in range(len(headnodes0)):
        raw = q1_leaf_contents_raw(
            headnodes0[k],
            node_planes,
            node_children,
            leaf_contents,
            plane_normals,
            plane_dists,
            x - model_origins[k, 0],
            y - model_origins[k, 1],
            z - model_origins[k, 2],
        )
        out = np.int32(out | q1_contents_to_mask(raw))
    return out


@njit(cache=True)
def q1_box_solid_clipnodes_multi(
    headnodes,
    model_origins,
    clipnode_planes,
    clipnode_children,
    plane_normals,
    plane_dists,
    x,
    y,
    z,
    contentmask,
):
    """True iff `(x, y, z)` hits `contentmask` in any Q1 clipnode tree (hull 1 or 2)."""
    for k in range(len(headnodes)):
        raw = q1_clip_contents_raw(
            headnodes[k],
            clipnode_planes,
            clipnode_children,
            plane_normals,
            plane_dists,
            x - model_origins[k, 0],
            y - model_origins[k, 1],
            z - model_origins[k, 2],
        )
        if (q1_contents_to_mask(raw) & contentmask) != 0:
            return True
    return False


@njit(cache=True)
def _q1_trace_tree(
    headnode,
    tree_planes,
    tree_children,
    leaf_contents,
    use_leaf_table,
    plane_normals,
    plane_dists,
    sx,
    sy,
    sz,
    ex_pos,
    ey_pos,
    ez_pos,
    contentmask,
):
    """Exact iterative Quake `SV_RecursiveHullCheck` on either Q1 clipnodes or hull-0 nodes.

    Returns the same 13-tuple as `q2_box_trace`:
      `(allsolid, startsolid, fraction, endx, endy, endz,
        plane_nx, plane_ny, plane_nz, plane_dist, plane_idx, surface_flags, contents)`
    """
    # Stationary test (start == end)
    if sx == ex_pos and sy == ey_pos and sz == ez_pos:
        if use_leaf_table:
            raw = q1_leaf_contents_raw(
                headnode, tree_planes, tree_children, leaf_contents, plane_normals, plane_dists, sx, sy, sz
            )
        else:
            raw = q1_clip_contents_raw(
                headnode, tree_planes, tree_children, plane_normals, plane_dists, sx, sy, sz
            )
        cm = q1_contents_to_mask(raw)
        if (cm & contentmask) != 0:
            sflags = np.int32(SURF_SKY) if raw == -6 else np.int32(0)
            return (
                True, True, 0.0,
                sx, sy, sz,
                0.0, 0.0, 0.0, 0.0, np.int32(-1), sflags, cm,
            )
        return (
            False, False, 1.0,
            sx, sy, sz,
            0.0, 0.0, 0.0, 0.0, np.int32(-1), np.int32(0), np.int32(0),
        )

    MAXD = 256
    st_num = np.empty(MAXD, np.int64)
    st_side = np.empty(MAXD, np.int64)
    st_plane = np.empty(MAXD, np.int64)
    st_f1 = np.empty(MAXD, np.float64)
    st_f2 = np.empty(MAXD, np.float64)
    st_x1 = np.empty(MAXD, np.float64)
    st_y1 = np.empty(MAXD, np.float64)
    st_z1 = np.empty(MAXD, np.float64)
    st_x2 = np.empty(MAXD, np.float64)
    st_y2 = np.empty(MAXD, np.float64)
    st_z2 = np.empty(MAXD, np.float64)

    sp = 0
    num = np.int64(headnode)
    p1f = 0.0
    p2f = 1.0
    p1x, p1y, p1z = sx, sy, sz
    p2x, p2y, p2z = ex_pos, ey_pos, ez_pos

    allsolid = True
    startsolid = False
    last_solid_cm = np.int32(0)
    last_solid_sflags = np.int32(0)
    eps = DIST_EPSILON

    while True:
        while num >= 0:
            p = tree_planes[num]
            nx = plane_normals[p, 0]
            ny = plane_normals[p, 1]
            nz = plane_normals[p, 2]
            dist = plane_dists[p]
            t1 = nx * p1x + ny * p1y + nz * p1z - dist
            t2 = nx * p2x + ny * p2y + nz * p2z - dist
            if t1 >= 0.0 and t2 >= 0.0:
                num = tree_children[num, 0]
                continue
            if t1 < 0.0 and t2 < 0.0:
                num = tree_children[num, 1]
                continue

            frac = (t1 + eps) / (t1 - t2) if t1 < 0.0 else (t1 - eps) / (t1 - t2)
            if frac < 0.0:
                frac = 0.0
            elif frac > 1.0:
                frac = 1.0
            mf = p1f + (p2f - p1f) * frac
            mx = p1x + (p2x - p1x) * frac
            my = p1y + (p2y - p1y) * frac
            mz = p1z + (p2z - p1z) * frac
            side = 1 if t1 < 0.0 else 0
            if sp < MAXD:
                st_num[sp] = tree_children[num, 1 - side]
                st_side[sp] = side
                st_plane[sp] = p
                st_f1[sp] = mf
                st_f2[sp] = p2f
                st_x1[sp] = mx
                st_y1[sp] = my
                st_z1[sp] = mz
                st_x2[sp] = p2x
                st_y2[sp] = p2y
                st_z2[sp] = p2z
                sp += 1
            num = tree_children[num, side]
            p2f = mf
            p2x, p2y, p2z = mx, my, mz

        raw = leaf_contents[-1 - num] if use_leaf_table else num
        cm = q1_contents_to_mask(raw)
        if (cm & contentmask) != 0:
            startsolid = True
            last_solid_cm = cm
            last_solid_sflags = np.int32(SURF_SKY) if raw == -6 else np.int32(0)
        else:
            allsolid = False

        if sp == 0:
            if allsolid:
                return (
                    True, True, 0.0,
                    sx, sy, sz,
                    0.0, 0.0, 0.0, 0.0, np.int32(-1), last_solid_sflags, last_solid_cm,
                )
            return (
                False, startsolid, 1.0,
                ex_pos, ey_pos, ez_pos,
                0.0, 0.0, 0.0, 0.0, np.int32(-1), np.int32(0), np.int32(0),
            )

        sp -= 1
        far_num = st_num[sp]
        side = st_side[sp]
        hit_p = st_plane[sp]
        mf = st_f1[sp]
        mx = st_x1[sp]
        my = st_y1[sp]
        mz = st_z1[sp]

        if use_leaf_table:
            far_raw = q1_leaf_contents_raw(
                far_num, tree_planes, tree_children, leaf_contents, plane_normals, plane_dists, mx, my, mz
            )
        else:
            far_raw = q1_clip_contents_raw(
                far_num, tree_planes, tree_children, plane_normals, plane_dists, mx, my, mz
            )
        far_cm = q1_contents_to_mask(far_raw)

        if (far_cm & contentmask) == 0:
            num = far_num
            p1f = mf
            p2f = st_f2[sp]
            p1x, p1y, p1z = mx, my, mz
            p2x = st_x2[sp]
            p2y = st_y2[sp]
            p2z = st_z2[sp]
            continue

        if allsolid:
            return (
                True, True, 0.0,
                sx, sy, sz,
                0.0, 0.0, 0.0, 0.0, np.int32(-1), last_solid_sflags, last_solid_cm,
            )

        sgn = 1.0 if side == 0 else -1.0
        hit_nx = plane_normals[hit_p, 0] * sgn + 0.0
        hit_ny = plane_normals[hit_p, 1] * sgn + 0.0
        hit_nz = plane_normals[hit_p, 2] * sgn + 0.0
        hit_dist = plane_dists[hit_p] * sgn + 0.0
        hit_sflags = np.int32(SURF_SKY) if far_raw == -6 else np.int32(0)
        endx = sx + mf * (ex_pos - sx)
        endy = sy + mf * (ey_pos - sy)
        endz = sz + mf * (ez_pos - sz)
        return (
            False, startsolid, mf,
            endx, endy, endz,
            hit_nx, hit_ny, hit_nz, hit_dist, np.int32(hit_p), hit_sflags, far_cm,
        )


@njit(cache=True)
def q1_box_trace_multi(
    headnodes,
    model_origins,
    tree_planes,
    tree_children,
    leaf_contents,
    use_leaf_table,
    plane_normals,
    plane_dists,
    sx,
    sy,
    sz,
    ex_pos,
    ey_pos,
    ez_pos,
    contentmask,
):
    """Run `_q1_trace_tree` across Q1 world + static submodels and combine closest impact."""
    any_startsolid = False
    best_frac = 1.0
    best_nx = 0.0
    best_ny = 0.0
    best_nz = 0.0
    best_dist = 0.0
    best_plane = np.int32(-1)
    best_surf = np.int32(0)
    best_contents = np.int32(0)

    for k in range(len(headnodes)):
        mox = model_origins[k, 0]
        moy = model_origins[k, 1]
        moz = model_origins[k, 2]
        (
            allsolid, startsolid, frac,
            _endx, _endy, _endz,
            nx, ny, nz, pdist, pidx, sflags, contents,
        ) = _q1_trace_tree(
            headnodes[k],
            tree_planes,
            tree_children,
            leaf_contents,
            use_leaf_table,
            plane_normals,
            plane_dists,
            sx - mox,
            sy - moy,
            sz - moz,
            ex_pos - mox,
            ey_pos - moy,
            ez_pos - moz,
            contentmask,
        )
        if startsolid:
            any_startsolid = True
        if allsolid:
            return (
                True, True, 0.0,
                sx, sy, sz,
                nx, ny, nz, pdist, pidx, sflags, contents,
            )
        if frac < best_frac:
            best_frac = frac
            best_nx = nx
            best_ny = ny
            best_nz = nz
            best_dist = pdist + nx * mox + ny * moy + nz * moz
            best_plane = pidx
            best_surf = sflags
            best_contents = contents

    if best_frac == 1.0:
        endx, endy, endz = ex_pos, ey_pos, ez_pos
    else:
        endx = sx + best_frac * (ex_pos - sx)
        endy = sy + best_frac * (ey_pos - sy)
        endz = sz + best_frac * (ez_pos - sz)
    return (
        False, any_startsolid, best_frac,
        endx, endy, endz,
        best_nx, best_ny, best_nz, best_dist, best_plane, best_surf, best_contents,
    )


@njit(cache=True)
def _q1_floor_normal(
    headnodes,
    model_origins,
    clipnode_planes,
    clipnode_children,
    plane_normals,
    plane_dists,
    empty_leaf,
    x,
    y,
    a,
    b,
    contentmask,
):
    """Find the outward surface normal `(nx, ny, nz)` of a Q1 clipnode floor transition `(a solid -> b empty)`."""
    sz = b + 0.0625
    if q1_box_solid_clipnodes_multi(
        headnodes,
        model_origins,
        clipnode_planes,
        clipnode_children,
        plane_normals,
        plane_dists,
        x,
        y,
        sz,
        contentmask,
    ):
        sz = b
    ez = a
    best_frac = 2.0
    best_nx = 0.0
    best_ny = 0.0
    best_nz = 0.0
    for k in range(len(headnodes)):
        mox = model_origins[k, 0]
        moy = model_origins[k, 1]
        moz = model_origins[k, 2]
        raw_a = q1_clip_contents_raw(
            headnodes[k],
            clipnode_planes,
            clipnode_children,
            plane_normals,
            plane_dists,
            x - mox,
            y - moy,
            ez - moz,
        )
        if (q1_contents_to_mask(raw_a) & contentmask) == 0:
            continue
        (
            allsolid, _startsolid, frac,
            _ex, _ey, _ez,
            nx, ny, nz, _dist, pidx, _sflags, _cont,
        ) = _q1_trace_tree(
            headnodes[k],
            clipnode_planes,
            clipnode_children,
            empty_leaf,
            False,
            plane_normals,
            plane_dists,
            x - mox,
            y - moy,
            sz - moz,
            x - mox,
            y - moy,
            ez - moz,
            contentmask,
        )
        if allsolid or pidx < 0 or frac >= 1.0:
            continue
        if frac < best_frac - 1e-6:
            best_frac = frac
            best_nx = nx
            best_ny = ny
            best_nz = nz
        elif frac <= best_frac + 1e-6 and nz > best_nz:
            if frac < best_frac:
                best_frac = frac
            best_nx = nx
            best_ny = ny
            best_nz = nz
    if best_frac > 1.0:
        return 0.0, 0.0, 1.0
    return best_nx, best_ny, best_nz


@njit(cache=True)
def q1_scan_floors_with_normals(
    headnodes,
    model_origins,
    clipnode_planes,
    clipnode_children,
    plane_normals,
    plane_dists,
    x0,
    y0,
    nx,
    ny,
    zlo,
    zhi,
    contentmask,
    grid_step=16.0,
    min_normal_z=FLOOR_NORMAL_Z,
):
    """Find floor origins `(i, j, oz, nx, ny, nz)` per grid column on Q1 clipnodes.

    Filters to `normal.z >= min_normal_z` (default `FLOOR_NORMAL_Z = 0.7`, matching Q1
    `sv_phys.c` / `pmove.c`; pass `0.0` to retain steep unstandable slopes).
    """
    out = []
    empty_leaf = np.zeros(1, np.int64)
    K = int((zhi - zlo) / 4.0) + 2
    half_cell = 0.5 * grid_step
    for i in range(nx):
        x = x0 + i * grid_step + half_cell
        for j in range(ny):
            y = y0 + j * grid_step + half_cell
            prev = True
            for k in range(K):
                z = zlo + k * 4.0
                s = q1_box_solid_clipnodes_multi(
                    headnodes,
                    model_origins,
                    clipnode_planes,
                    clipnode_children,
                    plane_normals,
                    plane_dists,
                    x,
                    y,
                    z,
                    contentmask,
                )
                if prev and not s:
                    a, b = z - 4.0, z
                    for _ in range(5):
                        m = 0.5 * (a + b)
                        if q1_box_solid_clipnodes_multi(
                            headnodes,
                            model_origins,
                            clipnode_planes,
                            clipnode_children,
                            plane_normals,
                            plane_dists,
                            x,
                            y,
                            m,
                            contentmask,
                        ):
                            a = m
                        else:
                            b = m
                    fnx, fny, fnz = _q1_floor_normal(
                        headnodes,
                        model_origins,
                        clipnode_planes,
                        clipnode_children,
                        plane_normals,
                        plane_dists,
                        empty_leaf,
                        x,
                        y,
                        a,
                        b,
                        contentmask,
                    )
                    if min_normal_z <= 0.0 or fnz >= min_normal_z:
                        out.append((i, j, b, fnx, fny, fnz))
                prev = s
    return out


@njit(cache=True)
def q1_scan_floors(
    headnodes,
    model_origins,
    clipnode_planes,
    clipnode_children,
    plane_normals,
    plane_dists,
    x0,
    y0,
    nx,
    ny,
    zlo,
    zhi,
    contentmask,
    grid_step=16.0,
    min_normal_z=FLOOR_NORMAL_Z,
):
    """Find standable player origins `(i, j, oz)` per grid column on Q1 clipnodes (`normal.z >= min_normal_z`)."""
    rows = q1_scan_floors_with_normals(
        headnodes,
        model_origins,
        clipnode_planes,
        clipnode_children,
        plane_normals,
        plane_dists,
        x0,
        y0,
        nx,
        ny,
        zlo,
        zhi,
        contentmask,
        grid_step,
        min_normal_z,
    )
    out = []
    for k in range(len(rows)):
        i, j, b, _, _, _ = rows[k]
        out.append((i, j, b))
    return out


# ------------------------------------------------------------------ shared BSPTracer
def _parse_model_index(ent: dict[str, str]):
    m = ent.get('model', '')
    if m.startswith('*'):
        try:
            return int(m[1:])
        except ValueError:
            return None
    return None


def _parse_origin(ent: dict[str, str]) -> tuple[float, float, float]:
    raw = ent.get('origin', '')
    if not raw:
        return (0.0, 0.0, 0.0)
    parts = raw.split()
    if len(parts) < 3:
        return (0.0, 0.0, 0.0)
    return (float(parts[0]), float(parts[1]), float(parts[2]))


def _parse_spawnflags(ent: dict[str, str]) -> int:
    raw = ent.get('spawnflags', '')
    if not raw:
        return 0
    try:
        return int(raw)
    except ValueError:
        try:
            return int(float(raw))
        except ValueError:
            return 0


class BSPTracer:
    """Unified collision tracer for Quake 1 (`BSP29`/`BSP2`) and Quake 2 (`IBSP:38`/`QBSP:38`).

    Exposes one common API across both games:
      - `box_trace(start, end, box='standing', mask=MASK_PLAYERSOLID, *, close_areaportals=False)`
      - `point_contents(point)`
      - `box_solid(point, box='standing', mask=MASK_PLAYERSOLID, *, close_areaportals=False)`
      - `scan_floors(x0, y0, nx, ny, zlo, zhi, box='standing', mask=MASK_PLAYERSOLID, *, close_areaportals=False)`
      - Q2 area portal state: `set_areaportal_state(portalnum, is_open)`, `areas_connected(a1, a2)`, `point_area(point)`
    """

    def __init__(
        self,
        col: Union[bspfile.Q1CollisionArrays, bspfile.Q2CollisionArrays],
        *,
        entities: Sequence[dict[str, str]] | None = None,
        areas: np.ndarray | None = None,
        areaportals: np.ndarray | None = None,
        include_func_wall: bool = True,
        bsp_file: bspfile.BSPFile | None = None,
    ):
        self.col = col
        self.bsp = bsp_file
        self.entities = list(entities) if entities is not None else []
        self.is_q2 = isinstance(col, bspfile.Q2CollisionArrays)
        self.game = 'q2' if self.is_q2 else 'q1'

        # Collect world model (index 0) plus any static func_wall submodels
        model_indices = [0]
        origins = [(0.0, 0.0, 0.0)]
        num_models = len(col.model_headnodes)
        if include_func_wall and num_models > 1:
            for e in self.entities:
                if e.get('classname') == 'func_wall':
                    if self.is_q2:
                        flags = _parse_spawnflags(e)
                        # Q2 SP_func_wall (g_misc.c): TRIGGER_SPAWN(1)/TOGGLE(2) starts non-solid unless START_ON(4)
                        if (flags & 7) and not (flags & 4):
                            continue
                    mi = _parse_model_index(e)
                    if mi is not None and 0 < mi < num_models:
                        model_indices.append(mi)
                        origins.append(_parse_origin(e))

        self.model_origins = np.array(origins, dtype=np.float64, order='C')
        self._world_origin = np.zeros((1, 3), dtype=np.float64, order='C')

        if self.is_q2:
            self.headnodes = np.array([int(col.model_headnodes[mi]) for mi in model_indices], dtype=np.int32)
            self._world_headnode = self.headnodes[:1]
            # Q2 area portal connectivity (q2pro CM_SetAreaPortalState / CM_AreasConnected)
            self._areas = areas
            self._areaportals = areaportals
            n_areas = len(areas) if areas is not None else 0
            max_portal = 0
            if areaportals is not None and len(areaportals) > 0:
                max_portal = max(int(areaportals['portalnum'].max()) + 1, 0)
            self._portal_open = [False] * max_portal
            self._area_floodnum = [0] * n_areas
            self._flood_area_connections()
        else:
            self.headnodes_by_hull = [
                np.array([int(col.model_headnodes[mi, h]) for mi in model_indices], dtype=np.int64)
                for h in range(3)
            ]
            self._world_headnodes_by_hull = [arr[:1] for arr in self.headnodes_by_hull]
            self._empty_leaf_table = np.zeros(1, dtype=np.int64)
            self._areas = None
            self._areaportals = None
            self._portal_open = []
            self._area_floodnum = []

    @classmethod
    def from_bsp(
        cls,
        bsp_or_path: Union[bspfile.BSPFile, str, Path, bytes, bytearray, memoryview],
        *,
        include_func_wall: bool = True,
    ) -> 'BSPTracer':
        if isinstance(bsp_or_path, bspfile.BSPFile):
            raw = bsp_or_path
        elif isinstance(bsp_or_path, (str, Path)):
            raw = bspfile.read_bsp(bsp_or_path)
        else:
            raw = bspfile.BSPFile.from_bytes(bsp_or_path)
        col = raw.collision_arrays()
        areas = raw.areas if raw.spec.is_q2 else None
        areaportals = raw.areaportals if raw.spec.is_q2 else None
        return cls(
            col,
            entities=raw.entities,
            areas=areas,
            areaportals=areaportals,
            include_func_wall=include_func_wall,
            bsp_file=raw,
        )

    @classmethod
    def from_collision_arrays(
        cls,
        col: Union[bspfile.Q1CollisionArrays, bspfile.Q2CollisionArrays],
        *,
        entities: Sequence[dict[str, str]] | None = None,
        areas: np.ndarray | None = None,
        areaportals: np.ndarray | None = None,
        include_func_wall: bool = True,
    ) -> 'BSPTracer':
        return cls(
            col,
            entities=entities,
            areas=areas,
            areaportals=areaportals,
            include_func_wall=include_func_wall,
        )

    # -------------------------------------------------------------- Q2 area portals
    def _flood_area_connections(self) -> None:
        if self._areas is None or len(self._areas) == 0:
            self._area_floodnum = []
            return
        n_areas = len(self._areas)
        floodnum = [0] * n_areas
        cur = 0
        ap = self._areaportals
        n_ap = len(ap) if ap is not None else 0
        for area in range(1, n_areas):
            if floodnum[area]:
                continue
            cur += 1
            stack = [area]
            floodnum[area] = cur
            while stack:
                a = stack.pop()
                first = int(self._areas[a]['firstareaportal'])
                count = int(self._areas[a]['numareaportals'])
                for idx in range(first, first + count):
                    if idx < 0 or idx >= n_ap:
                        continue
                    pnum = int(ap[idx]['portalnum'])
                    if 0 <= pnum < len(self._portal_open) and self._portal_open[pnum]:
                        other = int(ap[idx]['otherarea'])
                        if 0 < other < n_areas and not floodnum[other]:
                            floodnum[other] = cur
                            stack.append(other)
        self._area_floodnum = floodnum

    def set_areaportal_state(self, portalnum: int, is_open: bool) -> None:
        """Open or close a Q2 area portal for `areas_connected()` (`CM_SetAreaPortalState`).

        All portals start closed for `areas_connected()`. This state only controls
        area connectivity queries; it does not affect `box_trace()`, `box_solid()`,
        or `scan_floors()`, which default to open portals (`close_areaportals=False`).
        """
        if not self.is_q2:
            raise ValueError('area portals are only supported on Quake 2 BSP38')
        if portalnum < 0:
            raise ValueError(f'invalid portalnum: {portalnum}')
        if portalnum >= len(self._portal_open):
            self._portal_open.extend([False] * (portalnum + 1 - len(self._portal_open)))
        self._portal_open[portalnum] = bool(is_open)
        self._flood_area_connections()

    def areas_connected(self, area1: int, area2: int) -> bool:
        """Return True iff Q2 `area1` and `area2` are connected through open area portals.

        All portals start closed until opened via `set_areaportal_state()`.
        Independent of `box_trace(..., close_areaportals=...)`, which defaults to open.
        """
        if not self.is_q2:
            return True
        if area1 <= 0 or area2 <= 0:
            return False
        if area1 >= len(self._area_floodnum) or area2 >= len(self._area_floodnum):
            return False
        return self._area_floodnum[area1] != 0 and self._area_floodnum[area1] == self._area_floodnum[area2]

    def point_area(self, point: Sequence[float]) -> int:
        """Return the Q2 BSP leaf area index at `point` (0 on Q1 or solid void)."""
        if not self.is_q2:
            return 0
        c = self.col
        leaf = int(q2_point_leafnum(
            self.headnodes[0],
            c.node_planes,
            c.node_children,
            c.plane_normals,
            c.plane_dists,
            c.plane_types,
            float(point[0]),
            float(point[1]),
            float(point[2]),
        ))
        if 0 <= leaf < len(c.leaf_areas):
            return int(c.leaf_areas[leaf])
        return 0

    # -------------------------------------------------------------- shared queries
    def point_contents(self, point: Sequence[float], *, include_submodels: bool = True) -> int:
        """Return unified `CONTENTS_*` bitmask at `point` (shared across Q1 and Q2)."""
        x, y, z = float(point[0]), float(point[1]), float(point[2])
        c = self.col
        if self.is_q2:
            if include_submodels and len(self.headnodes) > 1:
                return int(q2_point_contents_multi(
                    self.headnodes,
                    self.model_origins,
                    c.node_planes,
                    c.node_children,
                    c.leaf_contents,
                    c.plane_normals,
                    c.plane_dists,
                    c.plane_types,
                    x, y, z,
                ))
            return int(q2_point_contents(
                self.headnodes[0],
                c.node_planes,
                c.node_children,
                c.leaf_contents,
                c.plane_normals,
                c.plane_dists,
                c.plane_types,
                x, y, z,
            ))
        h0 = self.headnodes_by_hull[0] if include_submodels else self._world_headnodes_by_hull[0]
        orgs = self.model_origins if include_submodels else self._world_origin
        if len(h0) == 1:
            return int(q1_point_contents(
                h0[0], c.node_planes, c.node_children, c.leaf_contents, c.plane_normals, c.plane_dists, x, y, z
            ))
        return int(q1_point_contents_multi(
            h0, orgs, c.node_planes, c.node_children, c.leaf_contents, c.plane_normals, c.plane_dists, x, y, z
        ))

    def box_solid(
        self,
        point: Sequence[float],
        box: BoxSpec = 'standing',
        mask: int = MASK_PLAYERSOLID,
        *,
        close_areaportals: bool = False,
        include_submodels: bool = True,
    ) -> bool:
        """Return True iff `box` placed at `point` overlaps any brush/hull matching `mask`."""
        bbox = resolve_box(box, game=self.game)
        eff_mask = np.int32(mask | CONTENTS_AREAPORTAL if close_areaportals else mask)
        x, y, z = float(point[0]), float(point[1]), float(point[2])
        c = self.col
        if self.is_q2:
            if include_submodels and len(self.headnodes) > 1:
                return bool(q2_box_solid_multi(
                    self.headnodes,
                    self.model_origins,
                    c.node_planes,
                    c.node_children,
                    c.leaf_firstbrush,
                    c.leaf_numbrushes,
                    c.leafbrushes,
                    c.brush_firstside,
                    c.brush_numsides,
                    c.brush_contents,
                    c.brushside_planes,
                    c.plane_normals,
                    c.plane_dists,
                    c.plane_types,
                    x, y, z,
                    bbox.mins[0], bbox.mins[1], bbox.mins[2],
                    bbox.maxs[0], bbox.maxs[1], bbox.maxs[2],
                    eff_mask,
                ))
            return bool(q2_box_solid(
                self.headnodes[0],
                c.node_planes,
                c.node_children,
                c.leaf_firstbrush,
                c.leaf_numbrushes,
                c.leafbrushes,
                c.brush_firstside,
                c.brush_numsides,
                c.brush_contents,
                c.brushside_planes,
                c.plane_normals,
                c.plane_dists,
                c.plane_types,
                x, y, z,
                bbox.mins[0], bbox.mins[1], bbox.mins[2],
                bbox.maxs[0], bbox.maxs[1], bbox.maxs[2],
                eff_mask,
            ))

        hull = _q1_hull_for_box(bbox)
        if hull == 0:
            return (self.point_contents(point, include_submodels=include_submodels) & int(eff_mask)) != 0
        _validate_q1_hull_mask(hull, int(eff_mask))
        heads = self.headnodes_by_hull[hull] if include_submodels else self._world_headnodes_by_hull[hull]
        orgs = self.model_origins if include_submodels else self._world_origin
        return bool(q1_box_solid_clipnodes_multi(
            heads, orgs, c.clipnode_planes, c.clipnode_children, c.plane_normals, c.plane_dists, x, y, z, eff_mask
        ))

    def box_trace(
        self,
        start: Sequence[float],
        end: Sequence[float],
        box: BoxSpec = 'standing',
        mask: int = MASK_PLAYERSOLID,
        *,
        close_areaportals: bool = False,
        include_submodels: bool = True,
    ) -> TraceResult:
        """Sweep `box` from `start` to `end` against geometry matching `mask`.

        `box` may be `'standing'`, `'ducked'` (Q2), `'point'`, `'pickup'`,
        a `games.BBox`, or a `(mins, maxs)` pair. On Q2, area portals default to
        open (`close_areaportals=False`, independent of `set_areaportal_state()`);
        setting `close_areaportals=True` treats `CONTENTS_AREAPORTAL` brushes as solid.
        """
        bbox = resolve_box(box, game=self.game)
        eff_mask = np.int32(mask | CONTENTS_AREAPORTAL if close_areaportals else mask)
        sx, sy, sz = float(start[0]), float(start[1]), float(start[2])
        ex, ey, ez = float(end[0]), float(end[1]), float(end[2])
        c = self.col

        if self.is_q2:
            if include_submodels and len(self.headnodes) > 1:
                raw = q2_box_trace_multi(
                    self.headnodes,
                    self.model_origins,
                    c.node_planes,
                    c.node_children,
                    c.leaf_firstbrush,
                    c.leaf_numbrushes,
                    c.leafbrushes,
                    c.brush_firstside,
                    c.brush_numsides,
                    c.brush_contents,
                    c.brushside_planes,
                    c.brushside_texinfo,
                    c.texinfo_flags,
                    c.plane_normals,
                    c.plane_dists,
                    c.plane_types,
                    sx, sy, sz, ex, ey, ez,
                    bbox.mins[0], bbox.mins[1], bbox.mins[2],
                    bbox.maxs[0], bbox.maxs[1], bbox.maxs[2],
                    eff_mask,
                )
            else:
                raw = q2_box_trace(
                    self.headnodes[0],
                    c.node_planes,
                    c.node_children,
                    c.leaf_firstbrush,
                    c.leaf_numbrushes,
                    c.leafbrushes,
                    c.brush_firstside,
                    c.brush_numsides,
                    c.brush_contents,
                    c.brushside_planes,
                    c.brushside_texinfo,
                    c.texinfo_flags,
                    c.plane_normals,
                    c.plane_dists,
                    c.plane_types,
                    sx, sy, sz, ex, ey, ez,
                    bbox.mins[0], bbox.mins[1], bbox.mins[2],
                    bbox.maxs[0], bbox.maxs[1], bbox.maxs[2],
                    eff_mask,
                )
            return _result_from_tuple(raw)

        hull = _q1_hull_for_box(bbox)
        _validate_q1_hull_mask(hull, int(eff_mask))
        heads = self.headnodes_by_hull[hull] if include_submodels else self._world_headnodes_by_hull[hull]
        orgs = self.model_origins if include_submodels else self._world_origin
        if hull == 0:
            raw = q1_box_trace_multi(
                heads,
                orgs,
                c.node_planes,
                c.node_children,
                c.leaf_contents,
                True,
                c.plane_normals,
                c.plane_dists,
                sx, sy, sz, ex, ey, ez,
                eff_mask,
            )
        else:
            raw = q1_box_trace_multi(
                heads,
                orgs,
                c.clipnode_planes,
                c.clipnode_children,
                self._empty_leaf_table,
                False,
                c.plane_normals,
                c.plane_dists,
                sx, sy, sz, ex, ey, ez,
                eff_mask,
            )
        return _result_from_tuple(raw)

    def scan_floors(
        self,
        x0: float,
        y0: float,
        nx: int,
        ny: int,
        zlo: float,
        zhi: float,
        box: BoxSpec = 'standing',
        mask: int = MASK_PLAYERSOLID,
        *,
        close_areaportals: bool = False,
        include_submodels: bool = True,
        grid_step: float = 16.0,
        min_normal_z: float = FLOOR_NORMAL_Z,
        include_normals: bool = False,
    ):
        """Scan `(nx, ny)` grid columns for standable player origins `(i, j, oz)`.

        Filters transitions to `normal.z >= min_normal_z` (default `FLOOR_NORMAL_Z = 0.7`,
        matching Q1 `sv_phys.c` / Q2 `p_move.c`; pass `min_normal_z=0.0` to include steep
        unstandable slopes). When `include_normals=True`, returns `(i, j, oz, nx, ny, nz)`
        6-tuples instead of `(i, j, oz)` 3-tuples.

        On Q2, each column is sampled at `(cell_center_x + Q2_SCAN_XY_OFFSET,
        cell_center_y + Q2_SCAN_XY_OFFSET)` (`+1/32`) so half-grid walls match Q1
        clipnode tie-breaking while still blocking 32-unit doorways.
        """
        bbox = resolve_box(box, game=self.game)
        eff_mask = np.int32(mask | CONTENTS_AREAPORTAL if close_areaportals else mask)
        c = self.col
        if self.is_q2:
            heads = self.headnodes if include_submodels else self._world_headnode
            orgs = self.model_origins if include_submodels else self._world_origin
            fn = q2_scan_floors_with_normals if include_normals else q2_scan_floors
            return fn(
                heads,
                orgs,
                c.node_planes,
                c.node_children,
                c.leaf_contents,
                c.leaf_firstbrush,
                c.leaf_numbrushes,
                c.leafbrushes,
                c.brush_firstside,
                c.brush_numsides,
                c.brush_contents,
                c.brushside_planes,
                c.plane_normals,
                c.plane_dists,
                c.plane_types,
                float(x0), float(y0), int(nx), int(ny), float(zlo), float(zhi),
                bbox.mins[0], bbox.mins[1], bbox.mins[2],
                bbox.maxs[0], bbox.maxs[1], bbox.maxs[2],
                eff_mask,
                float(grid_step),
                Q2_SCAN_XY_OFFSET,
                float(min_normal_z),
            )
        hull = _q1_hull_for_box(bbox)
        if hull == 0:
            raise ValueError('scan_floors on Quake 1 requires a player clipnode hull (standing or large)')
        _validate_q1_hull_mask(hull, int(eff_mask))
        heads = self.headnodes_by_hull[hull] if include_submodels else self._world_headnodes_by_hull[hull]
        orgs = self.model_origins if include_submodels else self._world_origin
        fn = q1_scan_floors_with_normals if include_normals else q1_scan_floors
        return fn(
            heads,
            orgs,
            c.clipnode_planes,
            c.clipnode_children,
            c.plane_normals,
            c.plane_dists,
            float(x0), float(y0), int(nx), int(ny), float(zlo), float(zhi),
            eff_mask,
            float(grid_step),
            float(min_normal_z),
        )


# ------------------------------------------------------------------ convenience helpers
def open_tracer(
    bsp_or_path: Union[BSPTracer, bspfile.BSPFile, str, Path, bytes, bytearray, memoryview],
    *,
    include_func_wall: bool = True,
) -> BSPTracer:
    """Return a `BSPTracer` for a BSP file path, bytes, `BSPFile`, or existing `BSPTracer`."""
    if isinstance(bsp_or_path, BSPTracer):
        return bsp_or_path
    return BSPTracer.from_bsp(bsp_or_path, include_func_wall=include_func_wall)


def box_trace(
    tracer_or_bsp: Union[BSPTracer, bspfile.BSPFile, str, Path, bytes, bytearray, memoryview],
    start: Sequence[float],
    end: Sequence[float],
    box: BoxSpec = 'standing',
    mask: int = MASK_PLAYERSOLID,
    *,
    close_areaportals: bool = False,
    include_submodels: bool = True,
) -> TraceResult:
    """Convenience wrapper around `BSPTracer.box_trace`."""
    return open_tracer(tracer_or_bsp).box_trace(
        start,
        end,
        box=box,
        mask=mask,
        close_areaportals=close_areaportals,
        include_submodels=include_submodels,
    )


def point_contents(
    tracer_or_bsp: Union[BSPTracer, bspfile.BSPFile, str, Path, bytes, bytearray, memoryview],
    point: Sequence[float],
    *,
    include_submodels: bool = True,
) -> int:
    """Convenience wrapper around `BSPTracer.point_contents`."""
    return open_tracer(tracer_or_bsp).point_contents(point, include_submodels=include_submodels)


def box_solid(
    tracer_or_bsp: Union[BSPTracer, bspfile.BSPFile, str, Path, bytes, bytearray, memoryview],
    point: Sequence[float],
    box: BoxSpec = 'standing',
    mask: int = MASK_PLAYERSOLID,
    *,
    close_areaportals: bool = False,
    include_submodels: bool = True,
) -> bool:
    """Convenience wrapper around `BSPTracer.box_solid`."""
    return open_tracer(tracer_or_bsp).box_solid(
        point,
        box=box,
        mask=mask,
        close_areaportals=close_areaportals,
        include_submodels=include_submodels,
    )


numba_cache.bind_module_caches(globals())
