"""Audit QuakeEd/Valve 220 .map and BSP29/BSP2/BSP2rmq/BSP38 (IBSP:38, QBSP:38) texture
alignment and visual hazards.

Usage: python3 qmap/texcheck.py map.map [--bsp map.bsp] [--path DIR] [--report lint.json]
Diagnostics exit 0 by default; --strict exits 1 on findings. Input errors exit 2.
See TEXCHECK.md for coverage, Q1/Q2 behavior, texture selection, and intentional seams.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import fnmatch
import itertools
import json
import math
from pathlib import Path
import re
import struct

import numpy as np
from PIL import Image

import bsp as bspfile
import check
import collide_cmp
import q2tex
import render


EPSILON = 1e-4
TOOLS = frozenset(('clip', 'skip', 'hint', 'hintskip', 'origin', 'trigger'))
Q2_MASK_SOLID = collide_cmp.Q2_CONTENTS_SOLID | collide_cmp.Q2_CONTENTS_WINDOW
Q2_MASK_PLAYERSOLID = Q2_MASK_SOLID | collide_cmp.Q2_CONTENTS_PLAYERCLIP
Q2_ILLUSIONARY_HAZARD_CONTENTS = (
    collide_cmp.Q2_CONTENTS_WINDOW
    | collide_cmp.Q2_CONTENTS_PLAYERCLIP
    | collide_cmp.Q2_CONTENTS_WATER
    | collide_cmp.Q2_CONTENTS_SLIME
    | collide_cmp.Q2_CONTENTS_LAVA
)
NUMBER = r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?'
POINT = re.compile(r'\(\s*(' + NUMBER + r')\s+(' + NUMBER + r')\s+(' + NUMBER + r')\s*\)')


@dataclass
class Face:
    ident: str
    texture: str
    vertices: np.ndarray
    normal: np.ndarray
    axes: np.ndarray
    shifts: np.ndarray
    period: tuple = None
    owner: int = 0
    index: int = -1
    flags: int = 0
    value: int = 0
    contents: int = 0
    game: str = 'q1'

    def uv(self, points):
        return np.asarray(points) @ self.axes.T + self.shifts

    def location(self):
        return {'face': self.ident, 'texture': self.texture,
                'position': self.vertices.mean(axis=0).round(4).tolist()}


def _is_sky_face(face):
    if face.game == 'q2':
        return bool(face.flags & collide_cmp.Q2_SURF_SKY)
    return face.texture.lower().startswith('sky')


def _is_tool_or_hidden_face(face):
    name = face.texture.lower()
    if face.game == 'q2':
        if (face.flags & render.Q2_SURF_HIDDEN_MASK) and not (face.flags & collide_cmp.Q2_SURF_SKY):
            return True
        if name in TOOLS:
            return True
        stem = name.rsplit('/', 1)[-1]
        if stem in ('skip', 'hint', 'hintskip', 'clip', 'bk_clip', 'trigger', 'origin') and (
            face.contents & collide_cmp.Q2_CONTENTS_PLAYERCLIP
        ):
            return True
        return False
    return name in TOOLS


def _is_warp_or_liquid_face(face):
    if face.game == 'q2':
        return bool(face.flags & collide_cmp.Q2_SURF_WARP) or bool(
            face.contents & (
                collide_cmp.Q2_CONTENTS_WATER
                | collide_cmp.Q2_CONTENTS_SLIME
                | collide_cmp.Q2_CONTENTS_LAVA
            )
        )
    return face.texture.startswith('*')


class SpatialIndex:
    def __init__(self):
        self.buckets = defaultdict(list)
        self.large = []
        self.bounds = {}

    def cells(self, lower, upper):
        lower = np.floor(np.asarray(lower) / 256).astype(int)
        upper = np.floor(np.asarray(upper) / 256).astype(int)
        if math.prod(upper - lower + 1) > 4096:
            return None
        return itertools.product(*(range(start, end + 1) for start, end in zip(lower, upper)))

    def add(self, ident, lower, upper):
        self.bounds[ident] = (np.asarray(lower), np.asarray(upper))
        cells = self.cells(lower, upper)
        if cells is None:
            self.large.append(ident)
        else:
            for cell in cells:
                self.buckets[cell].append(ident)

    def query(self, lower, upper):
        cells = self.cells(lower, upper)
        candidates = set(self.bounds) if cells is None else set(self.large)
        if cells is not None:
            for cell in cells:
                candidates.update(self.buckets.get(cell, ()))
        return [ident for ident in candidates if np.all(self.bounds[ident][0] <= upper + EPSILON)
                and np.all(self.bounds[ident][1] >= lower - EPSILON)]


def polygon_area(vertices):
    if len(vertices) < 3:
        return 0.0
    relative = vertices - vertices[0]
    return float(np.linalg.norm(np.cross(relative, np.roll(relative, -1, axis=0)).sum(axis=0)) / 2)


def face_polygon(normal, distance, normals, distances, lower, upper):
    tangent = np.cross(normal, (0, 0, 1) if abs(normal[2]) < 0.9 else (0, 1, 0))
    tangent /= np.linalg.norm(tangent)
    vertical = np.cross(normal, tangent)
    center = normal * distance
    extent = np.linalg.norm(upper - lower) + np.linalg.norm(center - lower) + 1
    polygon = np.array([center + extent * (horizontal * tangent + height * vertical)
                        for horizontal, height in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    for clip_normal, clip_distance in zip(normals, distances):
        if np.dot(clip_normal, normal) > 1 - EPSILON and abs(clip_distance - distance) < EPSILON:
            continue
        polygon = render.clip_polygon(polygon, -clip_normal, -clip_distance)
        if len(polygon) < 3:
            return np.empty((0, 3))
    return polygon


def parse_face_texdef(normal, tail):
    """Parse Valve 220 or QuakeEd texture axes/shifts plus optional Q2 `(contents, flags, value)`."""
    is_valve = tail.lstrip().startswith('[')
    ext_info = None
    if is_valve:
        vm = collide_cmp.VALVE_TEXDEF_RE.match(tail)
        extra_toks = vm.group(1).split() if vm else []
    else:
        qm = collide_cmp.QUAKED_TEXDEF_RE.match(tail)
        extra_toks = qm.group(1).split() if qm else []
    if extra_toks:
        try:
            c = int(extra_toks[0])
            f = int(extra_toks[1]) if len(extra_toks) > 1 else 0
            v = int(extra_toks[2]) if len(extra_toks) > 2 else 0
            ext_info = (c, f, v)
        except ValueError:
            ext_info = None
    values = [float(value) for value in re.findall(NUMBER, tail)]
    if not np.isfinite(values).all():
        raise ValueError('texture coordinates must be finite')
    if is_valve:
        if len(values) < 11:
            raise ValueError('incomplete Valve 220 texture definition')
        axes = np.array([values[:3], values[4:7]])
        shifts = np.array([values[3], values[7]])
        scales = np.array(values[9:11])
    else:
        if len(values) < 5:
            raise ValueError('incomplete QuakeEd texture definition')
        directions = np.array([(0, 0, 1), (0, 0, -1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)])
        selected = int(np.argmax(directions @ normal))
        axes = np.array([((1, 0, 0), (0, -1, 0)) if selected < 2 else
                         ((0, 1, 0), (0, 0, -1)) if selected < 4 else
                         ((1, 0, 0), (0, 0, -1))], dtype=float)[0]
        horizontal = int(np.flatnonzero(axes[0])[0])
        vertical = int(np.flatnonzero(axes[1])[0])
        angle = math.radians(values[2])
        cosine, sine = math.cos(angle), math.sin(angle)
        old_horizontal, old_vertical = axes[:, horizontal].copy(), axes[:, vertical].copy()
        axes[:, horizontal] = cosine * old_horizontal - sine * old_vertical
        axes[:, vertical] = sine * old_horizontal + cosine * old_vertical
        shifts, scales = np.array(values[:2]), np.array(values[3:5])
    axes /= np.where(scales == 0, 1, scales)[:, None]
    return axes, shifts, ext_info


def texture_axes(normal, tail):
    axes, shifts, _ = parse_face_texdef(normal, tail)
    return axes, shifts


def _q2_search_roots(search_paths):
    roots = []
    for p in search_paths:
        pp = Path(p)
        roots.append((pp, True))
        roots.append((pp.parent, False))
    return roots


def _q2_texture_period(name, search_paths, png_cache=None, wal_cache=None):
    """Resolve Q2 texture `(width, height)` from local `textures/<name>.png` or `.wal_json`."""
    key = name.lower()
    if png_cache is not None and key in png_cache:
        return png_cache[key]
    period = None
    roots = _q2_search_roots(search_paths)
    for cand in render._q2_texture_candidates(name, roots):
        if cand.is_file():
            try:
                with Image.open(cand) as im:
                    w, h = im.size
                if w > 0 and h > 0:
                    period = (int(w), int(h))
                    break
            except render.IMAGE_LOAD_ERRORS:
                continue
    if period is None and search_paths:
        cache_key = (name, tuple(str(p) for p in search_paths))
        if wal_cache is not None and cache_key in wal_cache:
            meta = wal_cache[cache_key]
        else:
            meta = q2tex.load_wal_json(name, search_paths)
            if wal_cache is not None:
                wal_cache[cache_key] = meta
        if isinstance(meta, dict):
            w, h = meta.get('width'), meta.get('height')
            if isinstance(w, int) and isinstance(h, int) and w > 0 and h > 0:
                period = (w, h)
    if png_cache is not None:
        png_cache[key] = period
    return period


def map_data(path, *, game='auto', search_paths=()):
    def plain_point(match):
        coordinates = np.array([float(value) for value in match.groups()])
        if not np.isfinite(coordinates).all():
            raise ValueError(f'{path}: brush coordinates must be finite')
        return '( ' + ' '.join(np.format_float_positional(value, trim='-') for value in coordinates) + ' )'

    text = Path(path).read_text(encoding='utf-8')
    resolved_game = collide_cmp.detect_map_game(text) if game == 'auto' else q2tex.resolve_game_mode(game)
    is_q2 = resolved_game == 'q2'
    q2_paths = collide_cmp.default_q2_search_paths(path, search_paths) if is_q2 else ()
    meta_cache = {} if is_q2 else None
    entities = list(collide_cmp.entities(text, spans=True))
    if not entities:
        raise ValueError(f'{path}: no map entities')
    stripped, cursor, brushes, faces = [], 0, [], []
    for entity_index, (blocks, classname) in enumerate(entities):
        classname = (classname or '').lower()
        for brush_index, (start, end) in enumerate(blocks):
            stripped.append(text[cursor:start])
            cursor = end
            block = text[start:end]
            cleaned = collide_cmp._strip_brush_comments(block)
            if [token.group(token.lastindex) for token in collide_cmp.TOKEN_RE.finditer(cleaned)
                    if token.lastindex] == ['{', '}']:
                continue
            if 'brushDef' in cleaned or collide_cmp.BP_MAT_RE.search(cleaned):
                raise ValueError(f'{path}: brush primitives are unsupported; compile to BSP29/BSP2/BSP2rmq/BSP38 or use Valve 220')
            parsed = collide_cmp.parse_brush(POINT.sub(plain_point, cleaned))
            if parsed is None:
                raise ValueError(f'{path}: degenerate brush {entity_index}/{brush_index}')
            lower, upper, (normals, distances), *_ = parsed
            brush_faces = []
            brush_exts = []
            for line in cleaned.splitlines():
                points = list(POINT.finditer(line))
                if len(points) < 3:
                    continue
                vertices = np.array([[float(value) for value in point.groups()] for point in points[:3]])
                normal = np.cross(vertices[2] - vertices[0], vertices[1] - vertices[0])
                length = np.linalg.norm(normal)
                if length < EPSILON:
                    continue
                normal /= length
                tail = line[points[2].end():]
                token = next((match for match in collide_cmp.TOKEN_RE.finditer(tail) if match.lastindex), None)
                if token is None:
                    raise ValueError(f'{path}: missing face texture')
                texture = token.group(token.lastindex)
                axes, shifts, ext_info = parse_face_texdef(normal, tail[token.end():])
                polygon = face_polygon(normal, np.dot(normal, vertices[0]), normals, distances, lower, upper)
                if polygon_area(polygon) < EPSILON:
                    continue
                if is_q2:
                    f_contents, f_flags, f_value = collide_cmp.resolve_q2_face_info(
                        texture, ext_info, q2_paths, meta_cache,
                    )
                    face = Face(
                        f'entity {entity_index} brush {brush_index} face {len(brush_faces)}',
                        texture, polygon, normal, axes, shifts, owner=len(brushes),
                        flags=f_flags, value=f_value, contents=f_contents, game='q2',
                    )
                    brush_exts.append(ext_info)
                else:
                    face = Face(f'entity {entity_index} brush {brush_index} face {len(brush_faces)}', texture,
                                polygon, normal, axes, shifts, owner=len(brushes))
                brush_faces.append(face)
                faces.append(face)
            if is_q2:
                base_c, _has_sky, _all_sky, _mixed, dropped = collide_cmp.q2_brush_info(
                    [face.texture for face in brush_faces], brush_exts,
                    search_paths=q2_paths, meta_cache=meta_cache,
                )
                kept = collide_cmp.WORLD_ENTITY_TYPES_Q2.get(classname)
                types = collide_cmp._q2_contents_types(base_c) if dropped is None else set()
                occludes = (
                    dropped is None
                    and bool(types & {'solid', 'window'})
                    and ((kept is not None and bool(types & kept[1])) or classname == 'func_wall')
                )
                brushes.append({
                    'classname': classname, 'faces': brush_faces, 'lower': lower, 'upper': upper,
                    'normals': normals, 'distances': distances, 'occludes': occludes,
                    'base_contents': base_c, 'dropped': dropped, 'game': 'q2',
                })
            else:
                contents, _ = collide_cmp.brush_contents([face.texture for face in brush_faces])
                occludes = contents in ('solid', 'sky') and (classname in collide_cmp.WORLD_ENTITY_TYPES
                            and contents in collide_cmp.WORLD_ENTITY_TYPES[classname][1] or classname == 'func_wall')
                brushes.append({'classname': classname, 'faces': brush_faces, 'lower': lower, 'upper': upper,
                                'normals': normals, 'distances': distances, 'occludes': occludes, 'game': 'q1'})
    stripped.append(text[cursor:])
    properties, current, key = [], None, None
    for token in collide_cmp.TOKEN_RE.finditer('\n'.join(stripped)):
        if token.lastindex is None:
            continue
        value = token.group(token.lastindex)
        if key is not None:
            current[key] = value
            key = None
        elif value == '{':
            current = {}
        elif value == '}':
            properties.append(current)
            current = None
        elif current is not None:
            key = value.strip(collide_cmp.KEY_WS)
    if len(properties) != len(entities):
        raise ValueError(f'{path}: malformed entity properties')
    return faces, brushes, properties


def wad_textures(path):
    data = Path(path).read_bytes()
    if len(data) < 12 or data[:4] not in (b'WAD2', b'WAD3'):
        raise ValueError(f'{path}: invalid WAD header')
    count, offset = struct.unpack_from('<ii', data, 4)
    if count < 0 or offset < 12 or offset + count * 32 > len(data):
        raise ValueError(f'{path}: invalid WAD directory')
    textures = {}
    for entry in range(count):
        start, size, _, kind, compressed, _, _, name = struct.unpack_from('<iii4B16s', data, offset + entry * 32)
        if kind not in (0x43, 0x44):
            continue
        if compressed or start < 12 or size < 40 or start + size > len(data):
            raise ValueError(f'{path}: invalid or compressed miptex {entry}')
        width, height = struct.unpack_from('<II', data, start + 16)
        if not width or not height:
            raise ValueError(f'{path}: zero-sized texture {entry}')
        textures[name.split(b'\0')[0].decode('latin1').lower()] = (width, height)
    return textures


def source_visibility(faces, brushes):
    index = SpatialIndex()
    for brush_index, brush in enumerate(brushes):
        if brush['occludes']:
            index.add(brush_index, brush['lower'], brush['upper'])
    visible = []
    for face in faces:
        classname = brushes[face.owner]['classname']
        if classname.startswith('trigger') or _is_tool_or_hidden_face(face):
            continue
        center = face.vertices.mean(axis=0)
        probes = np.vstack((center, (face.vertices + center) / 2)) + face.normal * 0.05
        candidates = [candidate for candidate in index.query(probes.min(0), probes.max(0)) if candidate != face.owner]
        covered = np.zeros(len(probes), bool)
        for candidate in candidates:
            brush = brushes[candidate]
            covered |= np.all(probes @ brush['normals'].T <= brush['distances'] + EPSILON, axis=1)
        if not covered.all():
            visible.append(face)
    return visible


def bsp_data(path, *, search_paths=()):
    bspfile.require_version(
        path,
        allowed=(
            bspfile.FORMAT_BSP29,
            bspfile.FORMAT_BSP2,
            bspfile.FORMAT_BSP2RMQ,
            bspfile.FORMAT_IBSP38,
            bspfile.FORMAT_QBSP38,
        ),
    )
    bsp = render.BSP(path, tex_dirs=search_paths or None)
    if not bsp.models:
        raise ValueError(f'{path}: missing BSP world model')
    raw = bsp.bsp
    bsp.solid_models = {0} if bsp.models else set()
    bsp.model_classnames = {0: 'worldspawn'} if bsp.models else {}
    for properties in raw.entities:
        model = properties.get('model', '')
        cls = properties.get('classname', '').lower()
        if re.fullmatch(r'\*\d+', model):
            model_index = int(model[1:])
            if cls == 'func_wall' and model_index >= len(bsp.models):
                raise ValueError(f'{path}: invalid func_wall model {model}')
            if model_index < len(bsp.models):
                bsp.model_classnames[model_index] = cls
                if cls == 'func_wall':
                    bsp.solid_models.add(model_index)
    if bsp.is_q2:
        bsp.q2_col = raw.q2_collision_arrays()
        clipnodes = []
        q2_paths = collide_cmp.default_q2_search_paths(path, search_paths)
        wal_cache = {}
        raw_ti = raw.texinfo
        faces = []
        for model_index, model in enumerate(bsp.models):
            if model_index in bsp.hidden_models:
                continue
            for face_index in range(model[14], model[14] + model[15]):
                if face_index in bsp.hidden:
                    continue
                face = bsp.faces[face_index]
                vertices = bsp.face_vertices(face)
                if polygon_area(vertices) < EPSILON:
                    continue
                ti_idx = face[4]
                texinfo = bsp.texinfo[ti_idx]
                ti_flags = int(raw_ti[ti_idx]['flags'])
                ti_value = int(raw_ti[ti_idx]['value'])
                texture = bsp.tex[texinfo[8]]
                name, pixels = texture or (f'missing_texinfo_{ti_idx}', None)
                if pixels is not None:
                    period = (pixels.shape[1], pixels.shape[0])
                else:
                    period = _q2_texture_period(name, q2_paths, wal_cache=wal_cache)
                normal = np.array(bsp.planes[face[0]][:3]) * (-1 if face[1] else 1)
                faces.append(Face(
                    f'model *{model_index} face {face_index}', name, vertices, normal,
                    np.array([texinfo[:3], texinfo[4:7]]), np.array([texinfo[3], texinfo[7]]),
                    period, model_index, face_index,
                    flags=ti_flags, value=ti_value, game='q2',
                ))
        return bsp, clipnodes, faces

    col = raw.q1_collision_arrays()
    clipnodes = [
        (int(p), int(c[0]), int(c[1]))
        for p, c in zip(col.clipnode_planes, col.clipnode_children)
    ]
    faces = []
    for model_index, model in enumerate(bsp.models):
        if model_index in bsp.hidden_models:
            continue
        for face_index in range(model[14], model[14] + model[15]):
            face = bsp.faces[face_index]
            vertices = bsp.face_vertices(face)
            if polygon_area(vertices) < EPSILON:
                continue
            texinfo = bsp.texinfo[face[4]]
            texture = bsp.tex[texinfo[8]]
            name, pixels = texture or (f'missing_miptex_{texinfo[8]}', None)
            period = (pixels.shape[1], pixels.shape[0]) if pixels is not None else None
            normal = np.array(bsp.planes[face[0]][:3]) * (-1 if face[1] else 1)
            faces.append(Face(f'model *{model_index} face {face_index}', name, vertices, normal,
                              np.array([texinfo[:3], texinfo[4:7]]), np.array([texinfo[3], texinfo[7]]),
                              period, model_index, face_index))
    return bsp, clipnodes, faces


def finding(code, message, faces=(), **details):
    return {'code': code, 'message': message, 'faces': [face.location() for face in faces], **details}


def phase_error(values, period):
    return np.abs((np.asarray(values) + period / 2) % period - period / 2)


def _match_texture_globs(texture, patterns):
    name = texture.lower()
    stem = name.rsplit('/', 1)[-1]
    for pattern in patterns:
        pat = pattern.lower()
        if fnmatch.fnmatchcase(name, pat) or ('/' not in pat and fnmatch.fnmatchcase(stem, pat)):
            return True
    return False


def alignment_checks(faces, band_gap=32, patterns=(), *, corner_u=False, seamless_patterns=()):
    walls = [face for face in faces if abs(face.normal[2]) < EPSILON and face.period
             and not _is_tool_or_hidden_face(face) and not _is_warp_or_liquid_face(face)
             and not _is_sky_face(face)
             and (not patterns or _match_texture_globs(face.texture, patterns))
             and not (seamless_patterns and _match_texture_globs(face.texture, seamless_patterns))]
    findings, seen = [], set()

    def compare(first, second, points, components, corner=False):
        if first is second:
            return
        for component in components:
            delta = first.uv(points)[:, component] - second.uv(points)[:, component]
            period = first.period[component]
            code = 'wall-course' if component == 1 else 'corner-u-phase' if corner else 'wall-u-phase'
            key = (code, *sorted((first.ident, second.ident)))
            drift = float(np.ptp(delta))
            if key not in seen and (np.max(phase_error(delta, period)) > 0.05 or drift > 0.05):
                seen.add(key)
                message = f'{"V course" if component else "U seam"} disagrees modulo {period:g}px'
                if drift > 0.05:
                    message += f'; phase varies by {drift:g}px along the seam'
                modular_delta = float((delta[0] + period / 2) % period - period / 2)
                findings.append(finding(code, message, (first, second),
                                        phase_delta=round(modular_delta, 4), phase_drift=round(drift, 4), period=period))

    edges = defaultdict(list)
    for face in walls:
        for start, end in zip(face.vertices, np.roll(face.vertices, -1, axis=0)):
            direction = end - start
            length = np.linalg.norm(direction)
            if length < EPSILON:
                continue
            direction /= length
            if direction[np.flatnonzero(np.abs(direction) > EPSILON)[0]] < 0:
                direction = -direction
            moment = np.cross(start, direction)
            key = (face.texture.lower(), face.period, *np.round(direction, 3), *np.round(moment, 2))
            lower, upper = sorted((float(start @ direction), float(end @ direction)))
            edges[key].append((lower, upper, face, direction, start))
    for group in edges.values():
        active = []
        for lower, upper, face, direction, start in sorted(group, key=lambda edge: edge[0]):
            active = [edge for edge in active if edge[1] > lower + EPSILON]
            for old_lower, old_upper, other, *_ in active:
                common_lower, common_upper = max(lower, old_lower), min(upper, old_upper)
                if common_upper - common_lower <= EPSILON:
                    continue
                origin = start - direction * (start @ direction)
                points = origin + np.linspace(common_lower, common_upper, 3)[:, None] * direction
                dot = float(np.dot(face.normal, other.normal))
                if dot <= -1 + EPSILON:
                    continue  # anti-parallel back-to-back faces (buried solid-to-solid seam) are never co-visible
                corner = dot < 1 - EPSILON
                compare(face, other, points, (0, 1) if corner_u or not corner else (1,), corner)
            active.append((lower, upper, face, direction, start))
    planes = defaultdict(list)
    for face in walls:
        key = (face.texture.lower(), face.period, *np.round(face.normal, 3), round(float(face.normal @ face.vertices[0]), 2))
        planes[key].append(face)
    for group in planes.values():
        active = []
        for face in sorted(group, key=lambda face: face.vertices[:, 2].min()):
            lower, upper = face.vertices[:, 2].min(), face.vertices[:, 2].max()
            active = [other for other in active if other.vertices[:, 2].max() >= lower - band_gap - EPSILON]
            tangent = np.cross(face.normal, (0, 0, 1))
            span = face.vertices @ tangent
            for other in active:
                other_span = other.vertices @ tangent
                overlap = (max(span.min(), other_span.min()), min(span.max(), other_span.max()))
                gap = lower - other.vertices[:, 2].max()
                if overlap[1] - overlap[0] > EPSILON and -EPSILON <= gap <= band_gap + EPSILON:
                    origin = face.normal * (face.normal @ face.vertices[0]) + np.array([0, 0, lower])
                    points = origin + np.linspace(*overlap, 3)[:, None] * tangent
                    compare(face, other, points, (0, 1))
            active.append(face)
    return findings


def portal_checks(faces, patterns=()):
    groups = defaultdict(list)
    for face in faces:
        name = face.texture.lower()
        stem = name.rsplit('/', 1)[-1]
        selected = (
            any(fnmatch.fnmatchcase(name, pattern.lower()) or fnmatch.fnmatchcase(stem, pattern.lower())
                for pattern in patterns)
            if patterns
            else ('tele' in stem or 'portal' in stem)
        )
        is_warp = bool(face.flags & collide_cmp.Q2_SURF_WARP) if face.game == 'q2' else name.startswith('*')
        if is_warp and selected and abs(face.normal[2]) < EPSILON:
            key = (name, *np.round(face.normal, 3), round(float(face.normal @ face.vertices[0]), 2), *np.round(face.axes[0], 4))
            groups[key].append(face)
    findings = []
    for group in groups.values():
        remaining = set(range(len(group)))
        index = SpatialIndex()
        for face_index, face in enumerate(group):
            index.add(face_index, face.vertices.min(0) - EPSILON, face.vertices.max(0) + EPSILON)
        while remaining:
            seed = remaining.pop()
            component, pending = [group[seed]], [seed]
            while pending:
                face = group[pending.pop()]
                for neighbour in index.query(face.vertices.min(0) - EPSILON, face.vertices.max(0) + EPSILON):
                    if neighbour in remaining:
                        remaining.remove(neighbour)
                        component.append(group[neighbour])
                        pending.append(neighbour)
            verts = np.vstack([face.vertices for face in component])
            if np.ptp(verts[:, 2]) < 16 - 0.05:
                continue  # thin vertical edge of a horizontal floor/pit warp pad, not a wall curtain
            coordinates = verts @ component[0].axes[0]
            if abs(np.ptp(coordinates) - 64) > 0.05:
                continue
            center = (coordinates.min() + coordinates.max()) / 2
            if phase_error(center - 32, 64) > 0.05:
                findings.append(finding('portal-alignment', '64u portal center is not 32 modulo 64 in world U (texture shifts are ignored)',
                                        component, world_u_center=round(float(center), 4)))
    return findings


def _normalize_inlays(raw_inlays):
    """Normalize generator JSON `inlays` entries into `(x0, y0, x1, y1, z, tex_lower, ceiling, seamless)` tuples."""
    out = []
    for entry in raw_inlays or ():
        if isinstance(entry, dict):
            r = entry.get('rect')
            tex = entry.get('tex')
            z = entry.get('z')
            ceil = bool(entry.get('ceiling', False))
            seamless = bool(entry.get('seamless', False))
        elif isinstance(entry, (list, tuple)) and len(entry) >= 6:
            r = entry[:4]
            z = entry[4]
            tex = entry[5]
            ceil = bool(entry[6]) if len(entry) > 6 else False
            seamless = bool(entry[7]) if len(entry) > 7 else False
        else:
            continue
        if not isinstance(r, (list, tuple)) or len(r) != 4 or tex is None or z is None:
            continue
        x0, x1 = float(min(r[0], r[2])), float(max(r[0], r[2]))
        y0, y1 = float(min(r[1], r[3])), float(max(r[1], r[3]))
        out.append((x0, y0, x1, y1, float(z), str(tex).lower(), ceil, seamless))
    return out


def _match_inlay_index(face, inlays):
    """Return index of matching declared `inlay()` spec for a horizontal face, or None."""
    if not inlays or abs(face.normal[2]) <= 1 - EPSILON:
        return None
    name = face.texture.lower()
    is_ceil = face.normal[2] < 0
    fz = float(face.vertices[0, 2])
    cx, cy = float(face.vertices[:, 0].mean()), float(face.vertices[:, 1].mean())
    fx0, fy0 = float(face.vertices[:, 0].min()), float(face.vertices[:, 1].min())
    fx1, fy1 = float(face.vertices[:, 0].max()), float(face.vertices[:, 1].max())
    for idx in range(len(inlays) - 1, -1, -1):
        ix0, iy0, ix1, iy1, iz, itex, iceil, _iseamless = inlays[idx]
        if iceil != is_ceil or itex != name or abs(fz - iz) > 0.1:
            continue
        if (ix0 - 0.1 <= cx <= ix1 + 0.1 and iy0 - 0.1 <= cy <= iy1 + 0.1
                and min(fx1, ix1) - max(fx0, ix0) > 0.1 and min(fy1, iy1) - max(fy0, iy0) > 0.1):
            return idx
    return None


def _lookup_decal_meta(decal_meta, raw_idx):
    """Look up optional metadata dict for raw `decals` index from companion `decal_meta`."""
    if isinstance(decal_meta, dict):
        meta = decal_meta.get(str(raw_idx))
        if isinstance(meta, dict):
            return meta
        meta = decal_meta.get(raw_idx)
        if isinstance(meta, dict):
            return meta
    elif isinstance(decal_meta, (list, tuple)) and 0 <= raw_idx < len(decal_meta):
        meta = decal_meta[raw_idx]
        if isinstance(meta, dict):
            return meta
    return None


def _normalize_decals(raw_decals, decal_meta=None):
    """Normalize generator JSON `decals` (plus optional `decal_meta`) into
    `(x0, y0, z0, x1, y1, z1, tex_lower, tex_px, freestanding, seamless)` tuples."""
    out = []
    for raw_idx, entry in enumerate(raw_decals or ()):
        meta = _lookup_decal_meta(decal_meta, raw_idx)
        meta_seamless = bool(meta.get('seamless', False)) if meta else False
        if isinstance(entry, dict):
            bounds = entry.get('bounds')
            rect = entry.get('rect')
            if isinstance(bounds, (list, tuple)) and len(bounds) == 6:
                x0, y0, z0, x1, y1, z1 = bounds
            elif isinstance(rect, (list, tuple)) and len(rect) == 4 and entry.get('z0') is not None and entry.get('z1') is not None:
                x0, y0, x1, y1 = rect
                z0, z1 = entry['z0'], entry['z1']
            else:
                continue
            tex = entry.get('tex')
            tex_px = entry.get('tex_px')
            freestanding = bool(entry.get('freestanding', False))
            seamless = bool(entry.get('seamless', False)) or meta_seamless
        elif isinstance(entry, (list, tuple)) and len(entry) >= 7:
            x0, y0, z0, x1, y1, z1, tex = entry[:7]
            tex_px = entry[7] if len(entry) > 7 else None
            freestanding = bool(entry[8]) if len(entry) > 8 else False
            seamless = (bool(entry[9]) if len(entry) > 9 else False) or meta_seamless
        else:
            continue
        if tex is None:
            continue
        try:
            coords = [float(v) for v in (x0, y0, z0, x1, y1, z1)]
        except (TypeError, ValueError):
            continue
        if not np.isfinite(coords).all():
            continue
        px_val = None
        if tex_px is not None and not isinstance(tex_px, bool):
            try:
                cand_px = float(tex_px)
                if math.isfinite(cand_px) and cand_px > 0:
                    px_val = cand_px
            except (TypeError, ValueError):
                pass
        nx0, nx1 = min(coords[0], coords[3]), max(coords[0], coords[3])
        ny0, ny1 = min(coords[1], coords[4]), max(coords[1], coords[4])
        nz0, nz1 = min(coords[2], coords[5]), max(coords[2], coords[5])
        out.append((nx0, ny0, nz0, nx1, ny1, nz1, str(tex).lower(), px_val, freestanding, seamless))
    return out


def _match_decal_index(face, decals):
    """Return index of matching declared `panel()` decal spec for a broad vertical face, or None."""
    if not decals or abs(face.normal[2]) >= EPSILON:
        return None
    name = face.texture.lower()
    stem = name.rsplit('/', 1)[-1]
    cx, cy, cz = (float(face.vertices[:, axis].mean()) for axis in range(3))
    fx0, fy0, fz0 = (float(face.vertices[:, axis].min()) for axis in range(3))
    fx1, fy1, fz1 = (float(face.vertices[:, axis].max()) for axis in range(3))
    for idx in range(len(decals) - 1, -1, -1):
        dx0, dy0, dz0, dx1, dy1, dz1, dtex, _dpx, _dfs, _dseamless = decals[idx]
        if name != dtex and not (face.game == 'q2' and '/' not in dtex and stem == dtex):
            continue
        if dx1 - dx0 <= dy1 - dy0:
            if abs(face.normal[0]) <= 1 - EPSILON:
                continue
            if abs(cx - dx0) > 0.1 and abs(cx - dx1) > 0.1:
                continue
            if (dy0 - 0.1 <= cy <= dy1 + 0.1 and dz0 - 0.1 <= cz <= dz1 + 0.1
                    and min(fy1, dy1) - max(fy0, dy0) > 0.1 and min(fz1, dz1) - max(fz0, dz0) > 0.1):
                return idx
        else:
            if abs(face.normal[1]) <= 1 - EPSILON:
                continue
            if abs(cy - dy0) > 0.1 and abs(cy - dy1) > 0.1:
                continue
            if (dx0 - 0.1 <= cx <= dx1 + 0.1 and dz0 - 0.1 <= cz <= dz1 + 0.1
                    and min(fx1, dx1) - max(fx0, dx0) > 0.1 and min(fz1, dz1) - max(fz0, dz0) > 0.1):
                return idx
    return None


def _load_companion_json(path, map_path, bsp_path, json_path=None):
    """Load explicit `--json` or auto-discovered companion `<NAME>.json` generator metadata."""
    if json_path is not None:
        jp = Path(json_path)
        if not jp.is_file():
            raise ValueError(f'explicit input not found: {json_path}')
        try:
            data = json.loads(jp.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f'invalid JSON metadata {jp}: {exc}') from exc
        if not isinstance(data, dict):
            raise ValueError(f'expected JSON object in {jp}')
        return jp, data
    candidates = []
    for base in (map_path if map_path.is_file() else None, bsp_path if bsp_path.is_file() else None, path):
        if base is not None:
            cand = base.with_suffix('.json')
            if cand not in candidates:
                candidates.append(cand)
    for cand in candidates:
        if not cand.is_file():
            continue
        try:
            data = json.loads(cand.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and any(k in data for k in ('inlays', 'decals', 'decal_meta', 'cols', 'liquids', 'liquid_meta')):
            return cand, data
    return None, None


def panel_tile_checks(faces, *, owner_class=None, patterns=(), inlays=(), decals=(), decal_meta=None):
    """Detect non-integer texture tiling (and off-origin UVs / `tex_px` width mismatch) on
    `func_plat` top faces, auto-discovered generator `inlays` and vertical `panel()` `decals`,
    and opt-in `--panel-texture` panels/inlays of any orientation (skipping non-horizontal
    `--panel-texture` glob matches whose short side is `<= 16u`, such as slab/lift rims)."""
    norm_inlays = _normalize_inlays(inlays)
    norm_decals = _normalize_decals(decals, decal_meta=decal_meta)
    groups = defaultdict(list)
    for face in faces:
        if not face.period:
            continue
        name = face.texture.lower()
        if _is_tool_or_hidden_face(face) or _is_warp_or_liquid_face(face) or _is_sky_face(face):
            continue
        is_plat_top = (owner_class is not None and owner_class(face) == 'func_plat'
                       and face.normal[2] > 1 - EPSILON)
        inlay_idx = None if is_plat_top else _match_inlay_index(face, norm_inlays)
        if inlay_idx is not None and norm_inlays[inlay_idx][7]:
            continue
        decal_idx = None if (is_plat_top or inlay_idx is not None) else _match_decal_index(face, norm_decals)
        if decal_idx is not None and norm_decals[decal_idx][9]:
            continue
        is_pattern = (not is_plat_top and inlay_idx is None and decal_idx is None and bool(patterns)
                      and _match_texture_globs(face.texture, patterns))
        if not (is_plat_top or inlay_idx is not None or decal_idx is not None or is_pattern):
            continue
        if is_plat_top:
            kind = 'func_plat'
        elif decal_idx is not None or (is_pattern and abs(face.normal[2]) <= 1 - EPSILON):
            kind = 'panel'
        else:
            kind = 'inlay'
        from_json = inlay_idx is not None or decal_idx is not None
        spec_id = (('inlay', inlay_idx) if inlay_idx is not None
                   else ('decal', decal_idx) if decal_idx is not None
                   else None)
        dtex_px = norm_decals[decal_idx][7] if decal_idx is not None else None
        owner_key = face.owner if is_plat_top else None
        key = (kind, from_json, owner_key, name, face.period, dtex_px, *np.round(face.normal, 3),
               round(float(face.normal @ face.vertices[0]), 2), *np.round(face.axes.ravel(), 4))
        groups[key].append((face, spec_id))
    findings = []
    for (kind, from_json, _owner, _name, period, dtex_px, *_), group in groups.items():
        remaining = set(range(len(group)))
        index = SpatialIndex()
        by_spec = defaultdict(list)
        for face_index, (face, spec_id) in enumerate(group):
            index.add(face_index, face.vertices.min(0) - EPSILON, face.vertices.max(0) + EPSILON)
            if spec_id is not None:
                by_spec[spec_id].append(face_index)
        period_arr = np.asarray(period, dtype=float)
        while remaining:
            seed = remaining.pop()
            component, pending = [group[seed][0]], [seed]
            while pending:
                face, spec_id = group[pending.pop()]
                candidates = list(index.query(face.vertices.min(0) - EPSILON, face.vertices.max(0) + EPSILON))
                if spec_id is not None:
                    candidates.extend(by_spec[spec_id])
                for neighbour in candidates:
                    if neighbour in remaining and np.all(phase_error(face.shifts - group[neighbour][0].shifts, period_arr) <= 0.05):
                        remaining.remove(neighbour)
                        component.append(group[neighbour][0])
                        pending.append(neighbour)
            pts = np.vstack([face.vertices for face in component])
            if kind == 'panel' and not from_json:
                n = np.asarray(component[0].normal, dtype=float)
                n_len = float(np.linalg.norm(n))
                if n_len > EPSILON:
                    n = n / n_len
                horiz_len = math.hypot(float(n[0]), float(n[1]))
                if horiz_len > EPSILON:
                    h_axis = np.array([-float(n[1]) / horiz_len, float(n[0]) / horiz_len, 0.0], dtype=float)
                    v_axis = np.cross(n, h_axis)
                    h_span = float(np.ptp(pts @ h_axis))
                    v_span = float(np.ptp(pts @ v_axis))
                    if min(h_span, v_span) <= 16.0 + EPSILON:
                        continue
            uv = component[0].uv(pts)
            u_min = float(uv[:, 0].min())
            v_min = float(uv[:, 1].min())
            u_span = float(np.ptp(uv[:, 0]))
            v_span = float(np.ptp(uv[:, 1]))
            if u_span <= 0.05 or v_span <= 0.05:
                continue
            pw, ph = period
            span_bad = float(phase_error(u_span, pw)) > 0.05 or float(phase_error(v_span, ph)) > 0.05
            origin_bad = from_json and (
                float(phase_error(u_min, pw)) > 0.05 or float(phase_error(v_min, ph)) > 0.05
            )
            tex_px_bad = dtex_px is not None and abs(dtex_px - pw) > 0.05
            if span_bad or origin_bad or tex_px_bad:
                u_tiles, v_tiles = u_span / pw, v_span / ph
                label = 'func_plat top' if kind == 'func_plat' else 'wall panel' if kind == 'panel' else 'panel/inlay surface'
                u_mod, v_mod = round(u_min % pw, 4), round(v_min % ph, 4)
                px_note = f' (tex_px={dtex_px:g} != texture width {pw}px)' if tex_px_bad else ''
                if span_bad and origin_bad:
                    msg = (
                        f'{label} tiles {u_tiles:.2f}x{v_tiles:.2f} of {pw}x{ph}px texture '
                        f'with off-origin UV ({u_mod:g}, {v_mod:g}) mod {pw}x{ph}{px_note}'
                    )
                elif span_bad:
                    msg = f'{label} tiles {u_tiles:.2f}x{v_tiles:.2f} of {pw}x{ph}px texture (non-integer panel tiling){px_note}'
                elif origin_bad:
                    msg = (
                        f'{label} UV origin ({u_mod:g}, {v_mod:g}) is not (0, 0) mod {pw}x{ph} '
                        f'(misaligned inlay anchor){px_note}'
                    )
                else:
                    msg = (
                        f'{label} tex_px={dtex_px:g} does not match {pw}x{ph}px texture width {pw}px '
                        f'(tiles {u_tiles:.2f}x{v_tiles:.2f})'
                    )
                extra = {'tex_px': round(dtex_px, 4)} if dtex_px is not None else {}
                findings.append(finding(
                    'panel-tile-fraction',
                    msg,
                    component,
                    surface=kind,
                    u_span=round(u_span, 4),
                    v_span=round(v_span, 4),
                    u_origin_mod=u_mod,
                    v_origin_mod=v_mod,
                    period=[pw, ph],
                    u_tiles=round(u_tiles, 4),
                    v_tiles=round(v_tiles, 4),
                    **extra,
                ))
    return findings


def _liquid_opt_out_match(point, normal, liquids, liquid_meta):
    """Return True if an exposed vertical liquid face probe lies on an opted-out waterfall/open side."""
    if not liquids or not liquid_meta:
        return False
    px, py, pz = float(point[0]), float(point[1]), float(point[2])
    nx, ny = float(normal[0]), float(normal[1])
    for idx, entry in enumerate(liquids):
        meta = liquid_meta.get(str(idx)) or liquid_meta.get(idx)
        if not meta:
            continue
        r, lz0, lz1 = entry[0], float(entry[1]), float(entry[2])
        x0, x1 = float(min(r[0], r[2])), float(max(r[0], r[2]))
        y0, y1 = float(min(r[1], r[3])), float(max(r[1], r[3]))
        if not (x0 - 1.0 <= px <= x1 + 1.0 and y0 - 1.0 <= py <= y1 + 1.0 and lz0 - 1.0 <= pz <= lz1 + 1.0):
            continue
        if meta.get('waterfall'):
            return True
        open_sides = set(meta.get('open_sides') or ())
        if not open_sides:
            continue
        if nx < -0.75 and '-x' in open_sides and abs(px - x0) <= 1.0:
            return True
        if nx > 0.75 and '+x' in open_sides and abs(px - x1) <= 1.0:
            return True
        if ny < -0.75 and '-y' in open_sides and abs(py - y0) <= 1.0:
            return True
        if ny > 0.75 and '+y' in open_sides and abs(py - y1) <= 1.0:
            return True
    return False


def uncontained_liquid_checks(bsp, faces, *, owner_class=None, liquids=None, liquid_meta=None):
    """Detect near-vertical (|nz| < 0.25) visible compiled BSP liquid faces bordering empty air."""
    if bsp is None or not hasattr(bsp, 'contents_at'):
        return []
    is_q2 = bool(getattr(bsp, 'is_q2', False))
    q2_liq_mask = (
        collide_cmp.Q2_CONTENTS_WATER
        | collide_cmp.Q2_CONTENTS_SLIME
        | collide_cmp.Q2_CONTENTS_LAVA
    )
    q2_contain_mask = collide_cmp.Q2_CONTENTS_SOLID | collide_cmp.Q2_CONTENTS_WINDOW | q2_liq_mask
    q1_liq_names = {-3: 'water', -4: 'slime', -5: 'lava'}

    exposed = defaultdict(list)
    for face in faces:
        if abs(face.normal[2]) >= 0.25:
            continue
        if owner_class is not None and owner_class(face) not in ('worldspawn', ''):
            continue
        if face.owner != 0:
            continue
        if _is_tool_or_hidden_face(face) or _is_sky_face(face):
            continue
        if not is_q2:
            name = face.texture.lower()
            if not name.startswith('*'):
                continue
            stem = name.rsplit('/', 1)[-1]
            if 'tele' in stem or 'portal' in stem:
                continue
        center = face.vertices.mean(axis=0)
        probes = np.vstack((center, (face.vertices + center) / 2))
        detected_kind = None
        for pt in probes:
            in_c = bsp.contents_at(pt - face.normal * 0.5, model=0)
            out_c = bsp.contents_at(pt + face.normal * 0.5, model=0)
            if is_q2:
                if ((in_c & q2_liq_mask) and not (in_c & collide_cmp.Q2_CONTENTS_SOLID)
                        and not (out_c & q2_contain_mask)):
                    if _liquid_opt_out_match(pt, face.normal, liquids, liquid_meta):
                        continue
                    detected_kind = (
                        'lava' if (in_c & collide_cmp.Q2_CONTENTS_LAVA)
                        else 'slime' if (in_c & collide_cmp.Q2_CONTENTS_SLIME)
                        else 'water'
                    )
                    break
            else:
                if in_c in q1_liq_names and out_c == -1:
                    if _liquid_opt_out_match(pt, face.normal, liquids, liquid_meta):
                        continue
                    detected_kind = q1_liq_names[in_c]
                    break
        if detected_kind is None:
            continue
        plane_d = round(float(face.normal @ face.vertices[0]), 2)
        key = (detected_kind, face.texture.lower(), *np.round(face.normal, 3), plane_d)
        exposed[key].append(face)

    findings = []
    for (liq_kind, _tex, *_), group in exposed.items():
        remaining = set(range(len(group)))
        index = SpatialIndex()
        for fidx, face in enumerate(group):
            index.add(fidx, face.vertices.min(0) - 0.5, face.vertices.max(0) + 0.5)
        while remaining:
            seed = remaining.pop()
            component, pending = [group[seed]], [seed]
            while pending:
                face = group[pending.pop()]
                for nbr in index.query(face.vertices.min(0) - 0.5, face.vertices.max(0) + 0.5):
                    if nbr in remaining:
                        remaining.remove(nbr)
                        component.append(group[nbr])
                        pending.append(nbr)
            verts = np.vstack([f.vertices for f in component])
            z0, z1 = float(verts[:, 2].min()), float(verts[:, 2].max())
            n_vec = component[0].normal
            findings.append(finding(
                'uncontained-liquid',
                f'vertical {liq_kind} face borders empty air (z={z0:g}..{z1:g}; uncontained liquid wall)',
                component,
                liquid_kind=liq_kind,
                normal=np.round(n_vec, 4).tolist(),
                z_range=[round(z0, 4), round(z1, 4)],
            ))
    return findings


def sky_curtain_checks(faces, brushes=None):
    """Detect visible non-horizontal sky* faces hanging below an adjacent room's ceiling.

    In Quake/ezQuake, vertical CONTENTS_SKY faces write to the depth buffer and render
    parallax sky, visually slicing off and occluding taller indoor ceilings or structures
    behind them. Legitimate perimeter skybox walls rising from a solid parapet up to a
    sky ceiling (no air/ceiling underside behind the sky brush) are allowed.
    """
    occluder_index = None
    if brushes is not None:
        occluder_index = SpatialIndex()
        for brush_index, brush in enumerate(brushes):
            if brush['occludes']:
                occluder_index.add(brush_index, brush['lower'], brush['upper'])

    def any_exposed(probes, ignore_owner):
        if occluder_index is None or len(probes) == 0:
            return True
        candidates = [c for c in occluder_index.query(probes.min(0), probes.max(0)) if c != ignore_owner]
        covered = np.zeros(len(probes), bool)
        for candidate in candidates:
            brush = brushes[candidate]
            covered |= np.all(probes @ brush['normals'].T <= brush['distances'] + EPSILON, axis=1)
        return not covered.all()

    ceils = []
    for face in faces:
        if face.normal[2] >= -EPSILON:
            continue
        if _is_tool_or_hidden_face(face) or _is_warp_or_liquid_face(face):
            continue
        if brushes is not None and not brushes[face.owner]['occludes']:
            continue
        ceils.append(face)
    if not ceils:
        return []

    ceil_index = SpatialIndex()
    for ceil_idx, ceil in enumerate(ceils):
        lo, hi = ceil.vertices.min(0), ceil.vertices.max(0)
        ceil_index.add(ceil_idx, np.array([lo[0] - 1.0, lo[1] - 1.0, 0.0]),
                       np.array([hi[0] + 1.0, hi[1] + 1.0, 0.0]))

    def clip_slab(vertices, origin, nh, tangent, f_lo, f_hi, t_lo, t_hi):
        poly = vertices
        d_nh = float(origin @ nh)
        for n_vec, d_val in (
            (nh, d_nh + f_lo),
            (-nh, -(d_nh + f_hi)),
            (tangent, t_lo),
            (-tangent, -t_hi),
        ):
            poly = render.clip_polygon(poly, n_vec, d_val)
            if len(poly) < 3:
                return np.empty((0, 3))
        return poly

    findings = []
    for sky in faces:
        if not _is_sky_face(sky) or abs(sky.normal[2]) >= 1 - EPSILON:
            continue
        if brushes is not None and not brushes[sky.owner]['occludes']:
            continue
        nh = np.array([sky.normal[0], sky.normal[1], 0.0], dtype=float)
        nlen = float(np.linalg.norm(nh))
        if nlen < EPSILON:
            continue
        nh /= nlen
        tangent = np.array([-nh[1], nh[0], 0.0], dtype=float)
        origin = sky.vertices[0]
        s_t = sky.vertices @ tangent
        s_t0, s_t1 = float(s_t.min()), float(s_t.max())
        s_z0, s_z1 = float(sky.vertices[:, 2].min()), float(sky.vertices[:, 2].max())
        if s_z1 - s_z0 <= EPSILON or s_t1 - s_t0 <= EPSILON:
            continue

        slo, shi = sky.vertices.min(0), sky.vertices.max(0)
        nearby = ceil_index.query(np.array([slo[0] - 1.0, slo[1] - 1.0, 0.0]),
                                  np.array([shi[0] + 1.0, shi[1] + 1.0, 0.0]))
        best = None
        for ceil_idx in nearby:
            ceil = ceils[ceil_idx]
            if brushes is not None and ceil.owner == sky.owner:
                continue
            front = (ceil.vertices - origin) @ nh
            if front.min() > 1.0 + EPSILON or front.max() <= EPSILON:
                continue
            c_t = ceil.vertices @ tangent
            ov0, ov1 = max(s_t0, float(c_t.min())), min(s_t1, float(c_t.max()))
            if ov1 - ov0 <= EPSILON:
                continue
            edge_poly = clip_slab(ceil.vertices, origin, nh, tangent, -EPSILON, 1.0 + EPSILON, ov0 - EPSILON, ov1 + EPSILON)
            if len(edge_poly) < 3 or polygon_area(edge_poly) <= EPSILON:
                continue
            z_edge = float(edge_poly[:, 2].max())
            if z_edge <= s_z0 + 1.0:
                continue
            if brushes is None and z_edge < s_z1 - 1.0:
                continue
            z_band_hi = min(s_z1, z_edge)
            if z_band_hi <= s_z0 + EPSILON:
                continue

            if brushes is not None:
                # Verify the candidate ceiling face itself faces open air (not buried between solids).
                ceil_center = edge_poly.mean(axis=0)
                ceil_probes = np.vstack((ceil_center, (edge_poly + ceil_center) / 2)) + ceil.normal * 0.05
                if not any_exposed(ceil_probes, ceil.owner):
                    continue
                # Verify the vertical sky curtain strip [s_z0, z_band_hi] x [ov0, ov1] faces open air.
                sky_band = render.clip_polygon(sky.vertices, tangent, ov0)
                sky_band = render.clip_polygon(sky_band, -tangent, -ov1)
                sky_band = render.clip_polygon(sky_band, np.array([0.0, 0.0, -1.0]), -z_band_hi)
                if len(sky_band) < 3 or polygon_area(sky_band) <= EPSILON:
                    continue
                n_lat = max(3, min(16, int(math.ceil((ov1 - ov0) / 16.0))))
                ts = np.linspace(ov0, ov1, n_lat + 2)[1:-1]
                zs = np.linspace(s_z0, z_band_hi, 5)[1:-1]
                d_sky = float(sky.normal @ origin)
                nz = float(sky.normal[2])
                grid_pts = []
                for z_val in zs:
                    a_val = (d_sky - nz * z_val) / nlen
                    for t_val in ts:
                        pt = a_val * nh + t_val * tangent + np.array([0.0, 0.0, z_val])
                        if inside_face(pt, sky):
                            grid_pts.append(pt)
                band_center = sky_band.mean(axis=0)
                base_pts = np.vstack((band_center, (sky_band + band_center) / 2))
                probes = (np.vstack((base_pts, np.array(grid_pts))) if grid_pts else base_pts) + sky.normal * 0.05
                if not any_exposed(probes, sky.owner):
                    continue

            adj_sky = _is_sky_face(ceil)
            if adj_sky:
                # A vertical sky face below a taller sky ceiling is a drop-curtain only if
                # the lower sky brush hangs over air (unlike a perimeter skybox wall sitting
                # on top of a solid parapet).
                if brushes is not None:
                    n_lat = max(3, min(16, int(math.ceil((ov1 - ov0) / 16.0))))
                    ts = np.linspace(ov0, ov1, n_lat + 2)[1:-1]
                    d_sky = float(sky.normal @ origin)
                    a_bot = (d_sky - float(sky.normal[2]) * s_z0) / nlen
                    under_probes = np.array([
                        a_bot * nh + t_val * tangent + np.array([0.0, 0.0, s_z0 - 0.05]) - nh * 0.05
                        for t_val in ts
                    ])
                    if not any_exposed(under_probes, sky.owner):
                        continue
                else:
                    has_under = False
                    for under_idx in nearby:
                        under = ceils[under_idx]
                        ufront = (under.vertices - origin) @ nh
                        if ufront.max() > 1.0 + EPSILON or ufront.min() >= -EPSILON:
                            continue
                        upoly = clip_slab(under.vertices, origin, nh, tangent, -(1.0 + EPSILON), EPSILON, ov0 - EPSILON, ov1 + EPSILON)
                        if len(upoly) >= 3 and polygon_area(upoly) > EPSILON:
                            if float(upoly[:, 2].min()) - 1.0 <= s_z0 <= float(upoly[:, 2].max()) + 1.0:
                                has_under = True
                                break
                    if not has_under:
                        continue

            rank = (1 if adj_sky else 0, z_edge)
            if best is None or rank < best[0]:
                best = (rank, ceil, z_edge, z_band_hi, adj_sky)

        if best is not None:
            _, best_ceil, z_edge, z_band_hi, adj_sky = best
            curtain_h = z_band_hi - s_z0
            kind = 'taller adjacent sky ceiling' if adj_sky else 'adjacent indoor ceiling'
            findings.append(finding(
                'sky-curtain',
                f'vertical sky face hangs {curtain_h:g}u below {kind} (z={s_z0:g}..{z_edge:g})',
                (sky, best_ceil),
                curtain_z=[round(s_z0, 4), round(z_band_hi, 4)],
                adjacent_ceiling_z=round(z_edge, 4),
                adjacent_sky=adj_sky,
            ))
    return findings


def sky_checks(faces, gap=8, *, curtain_faces=None, brushes=None):
    skies = [face for face in faces if _is_sky_face(face)]
    index = SpatialIndex()
    for sky_index, sky in enumerate(skies):
        index.add(sky_index, sky.vertices.min(0) - gap, sky.vertices.max(0) + gap)
    findings = []
    for face in faces:
        if _is_tool_or_hidden_face(face) or _is_sky_face(face) or _is_warp_or_liquid_face(face):
            continue
        for sky_index in index.query(face.vertices.min(0), face.vertices.max(0)):
            sky = skies[sky_index]
            if np.dot(face.normal, sky.normal) < 1 - EPSILON:
                continue
            distances = (face.vertices - sky.vertices[0]) @ sky.normal
            if np.max(np.abs(distances)) > gap + EPSILON:
                continue
            polygon = face.vertices - distances[:, None] * sky.normal
            center = sky.vertices.mean(0)
            for start, end in zip(sky.vertices, np.roll(sky.vertices, -1, axis=0)):
                inward = np.cross(sky.normal, end - start)
                if np.dot(center - start, inward) < 0:
                    inward = -inward
                polygon = render.clip_polygon(polygon, inward, np.dot(start, inward))
                if len(polygon) < 3:
                    break
            if polygon_area(polygon) > 0.1:
                findings.append(finding('sky-overlap', 'ordinary surface overlaps sky within the decal clearance', (face, sky)))
    findings.extend(sky_curtain_checks(faces if curtain_faces is None else curtain_faces, brushes=brushes))
    return findings


def hull_contents(bsp, clipnodes, point, model):
    node = bsp.models[model][10]
    for _ in range(len(clipnodes) + 1):
        if node < 0:
            return node
        plane, front, back = clipnodes[node]
        normal = bsp.planes[plane][:3]
        node = front if np.dot(point, normal) >= bsp.planes[plane][3] else back
    raise ValueError('cyclic player-hull clipnode tree')


def inside_face(point, face):
    center = face.vertices.mean(0)
    for start, end in zip(face.vertices, np.roll(face.vertices, -1, axis=0)):
        inward = np.cross(face.normal, end - start)
        if np.dot(center - start, inward) < 0:
            inward = -inward
        if np.dot(point - start, inward) < -EPSILON:
            return False
    return True


def _cell_standable(bsp, clipnodes, models, point, lift):
    origin = point + (0, 0, lift + 0.1)
    below = origin - (0, 0, 0.2)
    if (not any(hull_contents(bsp, clipnodes, origin, model) in (-2, -6) for model in models)
            and any(hull_contents(bsp, clipnodes, below, model) == -2 for model in models)):
        return True
    # Clipped-stair fallback: an invisible hull-1-only clip ramp sitting <= 20u above a visible
    # tread makes `origin` solid in hull 1 while hull 0 remains empty across the player's ±16u
    # horizontal footprint up to the clip surface, and hull 1 opens onto the standable clip plane
    # just above it. Plain <= 20u visible steps/ledges, low ceilings, and full-height clip
    # barriers stay excluded.
    if not hasattr(bsp, 'contents_at'):
        return False
    if any(bsp.contents_at(point + (0, 0, 1.0), model) in (-2, -6) for model in models):
        return False
    for extra in (4.0, 8.0, 12.0, 16.0, 20.0):
        up = origin + (0, 0, extra)
        if any(hull_contents(bsp, clipnodes, up, model) in (-2, -6) for model in models):
            continue
        if not any(hull_contents(bsp, clipnodes, up - (0, 0, 4.1), model) == -2 for model in models):
            return False
        if any(bsp.contents_at(point + (0, 0, extra + 1.0), model) in (-2, -6) for model in models):
            return False
        # Reject if visible (hull-0) solid enters the ±16u player footprint between the tread and
        # the hull-1 floor height (e.g. an unclipped <= 20u stair riser or curb whose Minkowski-
        # expanded hull-1 top sits at `up`).
        z_probes = tuple(z for z in (2.0, 6.0, 10.0, 14.0, 18.0) if z < extra) + (extra - 0.5,)
        for dz in z_probes:
            for dx in (-16.0, -8.0, 0.0, 8.0, 16.0):
                for dy in (-16.0, -8.0, 0.0, 8.0, 16.0):
                    if any(bsp.contents_at(point + (dx, dy, dz), model) in (-2, -6) for model in models):
                        return False
        return True
    return False


def _q2_box_intersects(col, models, center, mask, mins=(-16.0, -16.0, -24.0), maxs=(16.0, 16.0, 32.0)):
    """Pure-NumPy/Python Q2 BSP38 box-vs-brush overlap test (no Numba required)."""
    lo = np.asarray(center, dtype=np.float64) + np.asarray(mins, dtype=np.float64)
    hi = np.asarray(center, dtype=np.float64) + np.asarray(maxs, dtype=np.float64)
    p_norm = col.plane_normals
    p_dist = col.plane_dists
    n_plane = col.node_planes
    n_child = col.node_children
    l_fb = col.leaf_firstbrush
    l_nb = col.leaf_numbrushes
    lbrushes = col.leafbrushes
    b_fs = col.brush_firstside
    b_ns = col.brush_numsides
    b_cont = col.brush_contents
    bs_plane = col.brushside_planes
    checked = set()
    max_nodes = len(n_plane) + 1
    for model in models:
        stack = [int(col.model_headnodes[model])]
        visited_nodes = 0
        while stack:
            node = stack.pop()
            if node < 0:
                leaf = -node - 1
                fb = int(l_fb[leaf])
                nb = int(l_nb[leaf])
                for k in range(fb, fb + nb):
                    bi = int(lbrushes[k])
                    if bi in checked:
                        continue
                    checked.add(bi)
                    if not (int(b_cont[bi]) & mask):
                        continue
                    fs = int(b_fs[bi])
                    ns = int(b_ns[bi])
                    if ns <= 0:
                        continue
                    outside = False
                    for s in range(fs, fs + ns):
                        pi = int(bs_plane[s])
                        n = p_norm[pi]
                        d = float(p_dist[pi])
                        min_dot = (
                            n[0] * (lo[0] if n[0] >= 0.0 else hi[0])
                            + n[1] * (lo[1] if n[1] >= 0.0 else hi[1])
                            + n[2] * (lo[2] if n[2] >= 0.0 else hi[2])
                        )
                        if min_dot - d >= 0.0:
                            outside = True
                            break
                    if not outside:
                        return True
                continue
            visited_nodes += 1
            if visited_nodes > max_nodes:
                raise ValueError('cyclic Q2 BSP node tree')
            pi = int(n_plane[node])
            n = p_norm[pi]
            d = float(p_dist[pi])
            min_dot = (
                n[0] * (lo[0] if n[0] >= 0.0 else hi[0])
                + n[1] * (lo[1] if n[1] >= 0.0 else hi[1])
                + n[2] * (lo[2] if n[2] >= 0.0 else hi[2])
            )
            max_dot = (
                n[0] * (hi[0] if n[0] >= 0.0 else lo[0])
                + n[1] * (hi[1] if n[1] >= 0.0 else lo[1])
                + n[2] * (hi[2] if n[2] >= 0.0 else lo[2])
            )
            if max_dot >= d:
                stack.append(int(n_child[node, 0]))
            if min_dot < d:
                stack.append(int(n_child[node, 1]))
    return False


def _q2_cell_standable(col, models, point, lift):
    origin = point + (0, 0, lift + 0.1)
    below = origin - (0, 0, 0.2)
    if (not _q2_box_intersects(col, models, origin, Q2_MASK_PLAYERSOLID)
            and _q2_box_intersects(col, models, below, Q2_MASK_PLAYERSOLID)):
        return True
    # Clipped-stair fallback: an invisible PLAYERCLIP ramp <= 20u above a visible tread
    if _q2_box_intersects(col, models, point, Q2_MASK_SOLID, mins=(-0.5, -0.5, 0.5), maxs=(0.5, 0.5, 1.5)):
        return False
    for extra in (4.0, 8.0, 12.0, 16.0, 20.0):
        up = origin + (0, 0, extra)
        if _q2_box_intersects(col, models, up, Q2_MASK_PLAYERSOLID):
            continue
        if not _q2_box_intersects(col, models, up - (0, 0, 4.1), Q2_MASK_PLAYERSOLID):
            return False
        if _q2_box_intersects(col, models, point, Q2_MASK_SOLID, mins=(-16.0, -16.0, 1.5), maxs=(16.0, 16.0, extra + 0.5)):
            return False
        return True
    return False


def dark_floor_checks(bsp, clipnodes, faces, step=16, threshold=0, budget=1000000):
    findings, checked, visited, attempted = [], 0, set(), 0
    is_q2 = getattr(bsp, 'is_q2', False)
    if is_q2:
        col = getattr(bsp, 'q2_col', None)
        if col is None or not len(col.brush_contents) or not len(bsp.light):
            return findings, checked
        samples = None
    else:
        col = None
        if not clipnodes or not len(bsp.light):
            return findings, checked
        samples = render.light_samples(bsp)
    models = sorted(bsp.solid_models)
    for face in faces:
        if face.owner not in bsp.solid_models or face.normal[2] < 0.7:
            continue
        stored = bsp.faces[face.index]
        if is_q2:
            if face.flags & (render.Q2_SURF_NOLM_MASK | render.Q2_SURF_HIDDEN_MASK):
                continue
        else:
            if face.texture.startswith('*') or face.texture.lower().startswith('sky'):
                continue
            if bsp.texinfo[stored[4]][9] & 1:
                continue
        lightmap = None
        if stored[9] >= 0 and stored[5] != 255:
            ms, mt, lw, lh = render.face_lightmap_extents(face.vertices, bsp.texinfo[stored[4]])
            minimum = np.array([ms, mt])
            size = np.array([lw, lh])
            if is_q2:
                lightmap = render.build_q2_lightmap(bsp.light, stored[9], lw, lh, stored[5:9]) * 255.0
            else:
                lightmap = render.build_lightmap(samples, stored[9], lw, lh, stored[5:9]) * 255
        lower, upper = face.vertices.min(0), face.vertices.max(0)
        xstart, xend = math.ceil(lower[0] / step - 0.5), math.ceil(upper[0] / step - 0.5)
        ystart, yend = math.ceil(lower[1] / step - 0.5), math.ceil(upper[1] / step - 0.5)
        attempted += max(0, xend - xstart) * max(0, yend - ystart)
        if attempted > budget:
            raise ValueError(f'floor sampling exceeds {budget} candidate cells; increase --floor-step or --max-floor-cells')
        dark = []
        for column, row in itertools.product(range(xstart, xend), range(ystart, yend)):
            horizontal = np.array([(column + 0.5) * step, (row + 0.5) * step, 0.0])
            height = (face.normal @ face.vertices[0] - face.normal @ horizontal) / face.normal[2]
            point = horizontal + (0, 0, height)
            key = (column, row, round(float(height), 3))
            if key in visited or not inside_face(point, face):
                continue
            lift = 24 + 16 * np.abs(face.normal[:2]).sum() / face.normal[2]
            standable = (
                _q2_cell_standable(col, models, point, lift)
                if is_q2
                else _cell_standable(bsp, clipnodes, models, point, lift)
            )
            if not standable:
                continue
            visited.add(key)
            checked += 1
            texture_uv = face.uv(point)
            if not is_q2:
                texture = bsp.tex[bsp.texinfo[stored[4]][8]]
                if texture and texture[1] is not None:
                    pixels = texture[1]
                    if pixels[int(math.floor(texture_uv[1])) % pixels.shape[0], int(math.floor(texture_uv[0])) % pixels.shape[1]] >= 224:
                        continue
            luminance = 0.0
            if lightmap is not None:
                coordinate = np.clip(texture_uv / 16 - minimum, 0, size - 1)
                start = np.floor(coordinate).astype(int)
                end = np.minimum(start + 1, size - 1)
                horizontal_weight, vertical_weight = coordinate - start
                brightness = (lightmap[start[1], start[0]] * (1 - horizontal_weight) * (1 - vertical_weight)
                              + lightmap[start[1], end[0]] * horizontal_weight * (1 - vertical_weight)
                              + lightmap[end[1], start[0]] * (1 - horizontal_weight) * vertical_weight
                              + lightmap[end[1], end[0]] * horizontal_weight * vertical_weight)
                luminance = float(brightness @ [0.299, 0.587, 0.114])
            if luminance <= threshold:
                dark.append(point.round(4).tolist())
        if dark:
            findings.append(finding('dark-floor', f'{len(dark)} pitch-black standable floor cells', (face,), cells=dark))
    return findings, checked


DEFAULT_WALL_DARK_THRESHOLD = 6.0
DEFAULT_WALL_MIN_AREA = 4096.0
DEFAULT_WALL_MIN_HEIGHT = 48.0


def wall_lighting_checks(bsp, faces, *, threshold=None, min_area=DEFAULT_WALL_MIN_AREA,
                         min_height=DEFAULT_WALL_MIN_HEIGHT):
    """Audit compiled near-vertical wall lightmaps (|nz| < 0.7) on lit Q1/Q2 BSPs.

    Returns `(findings, summary)`. `summary` is always computed on lit BSPs with vertical
    solid-model wall faces (recording luxel percentiles `min`/`p05`/`p10`/`p25`/`p50`/`p90`,
    `mean`, `dark_share`, count & area share of large uniformly dark walls, and `darkest_faces`).
    When `threshold` is None, uses `DEFAULT_WALL_DARK_THRESHOLD` (6.0, catching Q1 `-minlight 5`
    = 3.0 and Q2 `-minlight 0.04` = 5.0) for advisory summary stats and emits no `dark-wall`
    findings; when `threshold` is explicitly set, also emits `dark-wall` findings for substantial
    vertical wall faces (`area >= min_area` and `z_span >= min_height`) with `p90 <= threshold`.
    """
    if bsp is None or not len(bsp.light):
        return [], None
    is_q2 = bool(getattr(bsp, 'is_q2', False))
    samples = None if is_q2 else render.light_samples(bsp)
    eff_threshold = DEFAULT_WALL_DARK_THRESHOLD if threshold is None else float(threshold)
    all_luxels = []
    face_count = 0
    total_area = 0.0
    dark_area = 0.0
    dark_records = []
    findings = []
    has_contents = hasattr(bsp, 'contents_at')
    for face in faces:
        if face.owner not in bsp.solid_models or abs(face.normal[2]) >= 0.7:
            continue
        stored = bsp.faces[face.index]
        if is_q2:
            if face.flags & (render.Q2_SURF_NOLM_MASK | render.Q2_SURF_HIDDEN_MASK):
                continue
        else:
            if face.texture.startswith('*') or face.texture.lower().startswith('sky'):
                continue
            if bsp.texinfo[stored[4]][9] & 1:
                continue
            texture = bsp.tex[bsp.texinfo[stored[4]][8]]
            if texture and texture[1] is not None and float(np.mean(texture[1] >= 224)) >= 0.25:
                continue
        if has_contents:
            center = face.vertices.mean(axis=0)
            probes = np.vstack((center, (face.vertices + center) / 2)) + face.normal * 1.0
            if is_q2:
                exposed = any(not (bsp.contents_at(pt, model=0) & Q2_MASK_SOLID) for pt in probes)
            else:
                exposed = any(bsp.contents_at(pt, model=0) not in (-2, -6) for pt in probes)
            if not exposed:
                continue
        area = polygon_area(face.vertices)
        if area < EPSILON:
            continue
        z_span = float(np.ptp(face.vertices[:, 2]))
        if stored[9] >= 0 and stored[5] != 255:
            ms, mt, lw, lh = render.face_lightmap_extents(face.vertices, bsp.texinfo[stored[4]])
            if is_q2:
                lm = render.build_q2_lightmap(bsp.light, stored[9], lw, lh, stored[5:9]) * 255.0
            else:
                lm = render.build_lightmap(samples, stored[9], lw, lh, stored[5:9]) * 255.0
            lum = (lm[..., 0] * 0.299 + lm[..., 1] * 0.587 + lm[..., 2] * 0.114).ravel()
        else:
            lum = np.zeros(max(1, int(round(area / 256.0))), dtype=np.float64)
        face_count += 1
        total_area += area
        all_luxels.append(lum)
        if area >= min_area - EPSILON and z_span >= min_height - EPSILON:
            fp90 = float(np.percentile(lum, 90))
            if fp90 <= eff_threshold:
                fp_min = float(lum.min())
                fp50 = float(np.median(lum))
                fp_max = float(lum.max())
                fdark_share = float((lum <= eff_threshold).mean())
                dark_area += area
                rec = {
                    'face': face.ident,
                    'texture': face.texture,
                    'position': face.vertices.mean(axis=0).round(4).tolist(),
                    'area': round(area, 1),
                    'z_span': round(z_span, 2),
                    'min': round(fp_min, 2),
                    'p50': round(fp50, 2),
                    'p90': round(fp90, 2),
                    'max': round(fp_max, 2),
                    'dark_share': round(fdark_share, 4),
                }
                dark_records.append((area, fp50, face, rec))
    if not all_luxels:
        return [], None
    cat = np.concatenate(all_luxels)
    p05, p10, p25, p50, p90 = [float(v) for v in np.percentile(cat, [5, 10, 25, 50, 90])]
    dark_share = float((cat <= eff_threshold).mean())
    dark_area_share = dark_area / total_area if total_area > 0 else 0.0
    dark_records.sort(key=lambda item: (-item[0], item[1]))
    if threshold is not None:
        for area, fp50, face, rec in dark_records:
            findings.append(finding(
                'dark-wall',
                f'dark vertical wall ({rec["area"]:g}u^2, lm p50={rec["p50"]:g}, p90={rec["p90"]:g} <= {eff_threshold:g})',
                (face,),
                area=rec['area'],
                z_span=rec['z_span'],
                lm_min=rec['min'],
                lm_p50=rec['p50'],
                lm_p90=rec['p90'],
                lm_max=rec['max'],
                dark_share=rec['dark_share'],
                threshold=eff_threshold,
            ))
    advisory = bool(dark_records) and dark_area_share >= 0.05
    summary = {
        'faces': face_count,
        'luxels': int(len(cat)),
        'min': round(float(cat.min()), 2),
        'p05': round(p05, 2),
        'p10': round(p10, 2),
        'p25': round(p25, 2),
        'p50': round(p50, 2),
        'p90': round(p90, 2),
        'mean': round(float(cat.mean()), 2),
        'dark_threshold': eff_threshold,
        'dark_share': round(dark_share, 4),
        'dark_faces': len(dark_records),
        'dark_area_share': round(dark_area_share, 4),
        'advisory': advisory,
        'darkest_faces': [item[3] for item in dark_records[:5]],
    }
    return findings, summary


def blockout_texture_checks(faces, *, owner_class=None):
    """Flag leftover blockout textures (bk_*, *bk_tele, sky_bk, *_bk) when mixed with custom textures."""
    has_custom = False
    by_tex = defaultdict(list)
    for face in faces:
        tex = face.texture
        if not tex or tex.startswith('missing_miptex_') or check.is_tool_texture(tex):
            continue
        if check.is_blockout_texture(tex):
            by_tex[tex.lower()].append(face)
        else:
            has_custom = True
    if not has_custom or not by_tex:
        return []
    findings = []
    for _key, tfaces in sorted(by_tex.items()):
        classes = sorted({(owner_class(f) if owner_class is not None else '') or 'worldspawn' for f in tfaces})
        findings.append(finding(
            'leftover-blockout',
            f'leftover blockout texture {tfaces[0].texture} on {len(tfaces)} face(s) '
            f'({", ".join(classes)}) in a custom-textured map',
            tfaces,
            texture=tfaces[0].texture,
            entity_classes=classes,
            face_count=len(tfaces),
        ))
    return findings


def _resolve_q2_skybox_files(sky, search_paths):
    """Locate local `env/<sky>{rt,bk,lf,ft,up,dn}.{tga,png,pcx,jpg,jpeg}` files in Q2 search paths."""
    if not isinstance(sky, str):
        return None, {}
    clean = sky.strip()
    if not clean or '/' in clean or '\\' in clean or '..' in clean or any(ch.isspace() for ch in clean):
        return None, {}
    sky_lower = clean.lower()
    stem_to_face = {f'{sky_lower}{face}': face for face in q2tex.Q2_SKY_FACES}
    ext_rank = {ext: idx for idx, ext in enumerate(q2tex.Q2_SKY_EXTS)}
    for root in search_paths:
        if not root:
            continue
        env_dir = Path(root) / 'env'
        if not env_dir.is_dir():
            continue
        found = {}
        try:
            entries = sorted(env_dir.iterdir(), key=lambda p: p.name)
        except OSError:
            continue
        for entry in entries:
            if not entry.is_file():
                continue
            ext = entry.suffix.lower()
            if ext not in ext_rank:
                continue
            face = stem_to_face.get(entry.stem.lower())
            if face is None:
                continue
            prev = found.get(face)
            if prev is None or ext_rank[ext] < ext_rank[prev.suffix.lower()]:
                found[face] = entry
        if found:
            return env_dir, found
    return None, {}


def _resample_edge_strip(strip, target_len):
    """Linearly resample an `(N, 3)` RGB edge strip to `(target_len, 3)`."""
    if len(strip) == target_len:
        return strip
    if len(strip) == 1:
        return np.repeat(strip, target_len, axis=0)
    src_x = np.linspace(0.0, 1.0, len(strip))
    dst_x = np.linspace(0.0, 1.0, target_len)
    return np.stack([np.interp(dst_x, src_x, strip[:, c]) for c in range(strip.shape[1])], axis=-1)


def skybox_seam_checks(sky, search_paths, *, tolerance=8.0):
    """Audit Quake 2 local custom skybox cube-edge continuity across all 12 edges.

    Uses Quake 2's `gl1_warp.c` / `gl3_warp.c` `st_to_vec` + `skytexorder` + `t = 1 - t`
    orientation (`q2tex.Q2_SKY_EDGES`) and flags edges whose mean per-channel RGB difference
    exceeds `tolerance`. Returns `(findings, checked_edges)`. When `sky` does not resolve to
    any local `env/<sky>*` files under `search_paths` (e.g. stock Q2 skyboxes such as
    `unit1_`), returns `([], 0)` without warning.
    """
    env_dir, files = _resolve_q2_skybox_files(sky, search_paths)
    if env_dir is None:
        return [], 0
    clean_sky = sky.strip()
    findings = []
    missing_faces = [face for face in q2tex.Q2_SKY_FACES if face not in files]
    if missing_faces:
        findings.append(finding(
            'missing-texture',
            f"Q2 custom skybox '{clean_sky}' missing face(s): {', '.join(missing_faces)}",
            sky=clean_sky,
            missing_faces=missing_faces,
            env_dir=str(env_dir),
        ))
    images = {}
    for face, fpath in sorted(files.items()):
        try:
            with Image.open(fpath) as im:
                images[face] = np.asarray(im.convert('RGB'), dtype=np.float64)
        except render.IMAGE_LOAD_ERRORS:
            findings.append(finding(
                'missing-texture',
                f"Q2 custom skybox '{clean_sky}' unreadable face {face}: {fpath.name}",
                sky=clean_sky,
                face=face,
                file=str(fpath),
                env_dir=str(env_dir),
            ))
    checked = 0
    for edge_name, face_a, border_a, face_b, border_b, flip_b in q2tex.Q2_SKY_EDGES:
        if face_a not in images or face_b not in images:
            continue
        checked += 1
        edge_a = q2tex.extract_skybox_edge(images[face_a], border_a, flip=False)
        edge_b = q2tex.extract_skybox_edge(images[face_b], border_b, flip=flip_b)
        if len(edge_a) != len(edge_b):
            target_len = max(len(edge_a), len(edge_b))
            edge_a = _resample_edge_strip(edge_a, target_len)
            edge_b = _resample_edge_strip(edge_b, target_len)
        diff = np.abs(edge_a - edge_b)
        max_diff = float(diff.max())
        mean_diff = float(diff.mean())
        p95_diff = float(np.percentile(diff, 95))
        if mean_diff > tolerance:
            findings.append(finding(
                'skybox-seam',
                f"Q2 skybox '{clean_sky}' edge {edge_name} RGB discontinuity "
                f"mean={mean_diff:.1f}, max={max_diff:.1f} (tolerance {tolerance:g})",
                sky=clean_sky,
                edge=edge_name,
                face_a=face_a,
                face_b=face_b,
                file_a=str(files[face_a]),
                file_b=str(files[face_b]),
                max_diff=round(max_diff, 4),
                mean_diff=round(mean_diff, 4),
                p95_diff=round(p95_diff, 4),
                tolerance=tolerance,
            ))
    return findings, checked


def audit(path, *, map_path=None, bsp_path=None, json_path=None, wad_paths=None, search_paths=None, game='auto',
          wall_textures=(), seamless_textures=(), portal_textures=(), panel_textures=(), band_gap=32, sky_gap=8,
          floor_step=16, dark_threshold=0, wall_dark_threshold=None, max_floor_cells=1000000, corner_u=False,
          skybox_tolerance=8.0):
    if (not np.isfinite([band_gap, sky_gap, floor_step, dark_threshold, skybox_tolerance]).all()
            or min(band_gap, sky_gap, dark_threshold, skybox_tolerance) < 0
            or dark_threshold > 255 or skybox_tolerance > 255
            or floor_step <= 0 or max_floor_cells <= 0):
        raise ValueError('require finite nonnegative gaps, 0 <= dark/skybox thresholds <= 255, and positive floor step/budget')
    if wall_dark_threshold is not None and (
            not math.isfinite(wall_dark_threshold) or wall_dark_threshold < 0 or wall_dark_threshold > 255):
        raise ValueError('require 0 <= wall_dark_threshold <= 255')
    path = Path(path)
    if path.suffix.lower() not in ('.map', '.bsp'):
        raise ValueError('input must be a .map or BSP29/BSP2/BSP2rmq/BSP38 .bsp')
    for supplied in (map_path, bsp_path):
        if supplied is not None and not Path(supplied).is_file():
            raise ValueError(f'explicit input not found: {supplied}')
    map_path = Path(map_path) if map_path else path if path.suffix.lower() == '.map' else path.with_suffix('.map')
    bsp_path = Path(bsp_path) if bsp_path else path if path.suffix.lower() == '.bsp' else path.with_suffix('.bsp')
    if not path.is_file():
        raise ValueError(f'input not found: {path}')
    resolved_json_path, companion_meta = _load_companion_json(path, map_path, bsp_path, json_path=json_path)
    json_inlays = _normalize_inlays(companion_meta.get('inlays')) if companion_meta else []
    json_decals = _normalize_decals(
        companion_meta.get('decals'),
        decal_meta=companion_meta.get('decal_meta'),
    ) if companion_meta else []
    json_liquids = companion_meta.get('liquids') if companion_meta else None
    json_liquid_meta = companion_meta.get('liquid_meta') if companion_meta else None
    if game != 'auto':
        resolved_game = q2tex.resolve_game_mode(game)
    elif bsp_path.is_file():
        resolved_game = bspfile.detect_version(bsp_path).game
    elif map_path.is_file():
        resolved_game = collide_cmp.detect_map_game(map_path.read_text(encoding='utf-8'))
    else:
        resolved_game = 'q1'
    is_q2 = resolved_game == 'q2'
    q2_paths = (
        collide_cmp.default_q2_search_paths(
            map_path if map_path.is_file() else bsp_path,
            search_paths or (),
        )
        if is_q2
        else ()
    )
    source_faces, brushes, properties, compiled_faces = [], [], [], []
    findings, skipped, textures, wads = [], [], {}, []
    if map_path.is_file():
        source_faces, brushes, properties = map_data(map_path, game=resolved_game, search_paths=q2_paths)
        if is_q2:
            png_cache, wal_cache = {}, {}
            has_tex_root = bool(search_paths) or any((Path(p) / 'textures').is_dir() for p in q2_paths)
            missing = defaultdict(list)
            for face in source_faces:
                face.period = _q2_texture_period(face.texture, q2_paths, png_cache=png_cache, wal_cache=wal_cache)
                if (has_tex_root and face.period is None
                        and not _is_tool_or_hidden_face(face) and not _is_sky_face(face)):
                    missing[face.texture.lower()].append(face)
            if not has_tex_root:
                skipped.append('source texture availability/periods: no Q2 textures/ directory found')
            else:
                findings.extend(
                    finding('missing-texture', f'Q2 texture PNG/.wal_json not found: {name}', faces)
                    for name, faces in sorted(missing.items())
                )
            for brush in brushes:
                if (brush['classname'] == 'func_detail_illusionary'
                        and brush.get('dropped') is None
                        and (brush.get('base_contents', 0) & Q2_ILLUSIONARY_HAZARD_CONTENTS)):
                    findings.append(finding(
                        'illusionary-contents',
                        'func_detail_illusionary has WINDOW/PLAYERCLIP/liquid contents that remain active in Q2',
                        brush['faces'],
                    ))
        else:
            world = next((entity for entity in properties if entity.get('classname', '').lower() == 'worldspawn'), {})
            references = list(wad_paths) if wad_paths is not None else [value for value in world.get('wad', '').split(';') if value]
            if not references and map_path.with_suffix('.wad').is_file():
                references = [str(map_path.with_suffix('.wad').resolve())]
            for reference in references:
                requested = Path(reference)
                candidates = [map_path.parent / requested, requested, map_path.parent / re.split(r'[/\\]', str(reference))[-1]]
                resolved = next((candidate for candidate in candidates if candidate.is_file()), None)
                if resolved is None:
                    findings.append(finding('missing-wad', f'WAD not found: {reference}'))
                else:
                    wads.append(str(resolved))
                    for name, period in wad_textures(resolved).items():
                        textures.setdefault(name, period)
            if not references:
                skipped.append('source texture availability/periods: no WAD specified or found')
            for face in source_faces:
                face.period = textures.get(face.texture.lower())
            if references:
                missing = defaultdict(list)
                for face in source_faces:
                    if face.texture.lower() not in textures and face.texture.lower() not in TOOLS:
                        missing[face.texture.lower()].append(face)
                findings.extend(finding('missing-texture', f'texture absent from supplied WADs: {name}', faces)
                                for name, faces in sorted(missing.items()))
            for brush in brushes:
                hazards = [face for face in brush['faces'] if face.texture.startswith('*') or face.texture.lower().startswith('sky')]
                if brush['classname'] == 'func_detail_illusionary' and hazards:
                    findings.append(finding('illusionary-contents', 'func_detail_illusionary has liquid/sky faces that can retain hull-0 contents', hazards))
    else:
        skipped.append(
            'source-only checks: func_detail_illusionary brush classification'
            if is_q2
            else 'source-only checks: WAD references and func_detail_illusionary brush classification'
        )
    wall_lighting = None
    if bsp_path.is_file():
        bsp, clipnodes, compiled_faces = bsp_data(bsp_path, search_paths=q2_paths)
        if bsp.is_q2:
            findings.extend(
                finding('missing-texture', f'compiled Q2 PNG texture not found: {face.texture}', (face,))
                for face in compiled_faces
                if face.period is None and not _is_tool_or_hidden_face(face) and not _is_sky_face(face)
            )
            dark, checked = dark_floor_checks(bsp, clipnodes, compiled_faces, floor_step, dark_threshold, max_floor_cells)
            findings.extend(dark)
            if not len(bsp.q2_col.brush_contents):
                skipped.append('dark floors: compiled Q2 collision brushes are unavailable')
            elif not len(bsp.light):
                skipped.append('dark floors: no compiled lighting (fullbright map)')
        else:
            findings.extend(finding('missing-texture', 'compiled texture pixels are missing', (face,))
                            for face in compiled_faces if face.period is None and face.texture.lower() not in TOOLS)
            dark, checked = dark_floor_checks(bsp, clipnodes, compiled_faces, floor_step, dark_threshold, max_floor_cells)
            findings.extend(dark)
            if not clipnodes:
                skipped.append('dark floors: compiled player hull is unavailable')
            elif not len(bsp.light):
                skipped.append('dark floors: no compiled lighting (fullbright map)')
        dark_walls, wall_lighting = wall_lighting_checks(bsp, compiled_faces, threshold=wall_dark_threshold)
        findings.extend(dark_walls)
        if not len(bsp.light):
            skipped.append('dark walls: no compiled lighting (fullbright map)')
    else:
        checked = 0
        skipped.append('dark floors: no companion BSP')
        skipped.append('dark walls: no companion BSP')
    geometry = compiled_faces if bsp_path.is_file() else source_visibility(source_faces, brushes)
    owner_class = ((lambda f: bsp.model_classnames.get(f.owner, '')) if bsp_path.is_file()
                   else (lambda f: brushes[f.owner]['classname']))
    if any(face.period is None and not _is_tool_or_hidden_face(face) and not _is_sky_face(face) for face in geometry):
        skipped.append('wall alignment: faces with unknown texture periods')
    def _needs_panel_period(face):
        if face.period is not None or _is_tool_or_hidden_face(face) or _is_warp_or_liquid_face(face) or _is_sky_face(face):
            return False
        if owner_class(face) == 'func_plat' and face.normal[2] > 1 - EPSILON:
            return True
        inlay_idx = _match_inlay_index(face, json_inlays)
        if inlay_idx is not None:
            return not json_inlays[inlay_idx][7]
        decal_idx = _match_decal_index(face, json_decals)
        if decal_idx is not None:
            return not json_decals[decal_idx][9]
        return bool(panel_textures) and _match_texture_globs(face.texture, panel_textures)

    if any(_needs_panel_period(face) for face in geometry):
        skipped.append('panel tile fraction: faces with unknown texture periods')
    findings.extend(alignment_checks(geometry, band_gap, wall_textures, corner_u=corner_u,
                                     seamless_patterns=seamless_textures))
    findings.extend(portal_checks(geometry, portal_textures))
    findings.extend(panel_tile_checks(geometry, owner_class=owner_class, patterns=panel_textures,
                                      inlays=json_inlays, decals=json_decals))
    if bsp_path.is_file():
        findings.extend(uncontained_liquid_checks(
            bsp, compiled_faces, owner_class=owner_class,
            liquids=json_liquids, liquid_meta=json_liquid_meta,
        ))
    world_ents = collide_cmp.WORLD_ENTITY_TYPES_Q2 if is_q2 else collide_cmp.WORLD_ENTITY_TYPES
    if bsp_path.is_file():
        blockout_faces = compiled_faces
    else:
        seen_ids = {id(f) for f in geometry}
        blockout_faces = list(geometry)
        for face in source_faces:
            if id(face) in seen_ids:
                continue
            cls = brushes[face.owner]['classname']
            if cls not in world_ents and not cls.startswith('trigger'):
                blockout_faces.append(face)
    findings.extend(blockout_texture_checks(blockout_faces, owner_class=owner_class))
    sky_faces = [face for face in source_faces if not brushes[face.owner]['classname'].startswith('trigger')]
    if bsp_path.is_file():
        findings.extend(sky_checks(sky_faces if source_faces else compiled_faces, sky_gap,
                                   curtain_faces=compiled_faces))
    else:
        findings.extend(sky_checks(sky_faces, sky_gap, curtain_faces=sky_faces, brushes=brushes))
    skybox_edges = 0
    if is_q2:
        world_sky = None
        if bsp_path.is_file():
            world_ent = next((e for e in bsp.bsp.entities if e.get('classname', '').lower() == 'worldspawn'), {})
            world_sky = world_ent.get('sky')
        if not world_sky and properties:
            world_ent = next((e for e in properties if e.get('classname', '').lower() == 'worldspawn'), {})
            world_sky = world_ent.get('sky')
        sky_paths = list(q2_paths)
        if bsp_path.is_file():
            seen_sp = {str(p) for p in sky_paths}
            bp = bsp_path.resolve()
            for extra_root in (bp.parent, bp.parent.parent):
                if str(extra_root) not in seen_sp:
                    seen_sp.add(str(extra_root))
                    sky_paths.append(extra_root)
        skybox_findings, skybox_edges = skybox_seam_checks(world_sky, sky_paths, tolerance=skybox_tolerance)
        findings.extend(skybox_findings)
    return {'input': str(path), 'game': resolved_game,
            'map': str(map_path) if map_path.is_file() else None,
            'bsp': str(bsp_path) if bsp_path.is_file() else None,
            'json': str(resolved_json_path) if resolved_json_path is not None else None,
            'wads': wads,
            'findings': findings, 'counts': dict(sorted(Counter(item['code'] for item in findings).items())),
            'wall_lighting': wall_lighting,
            'coverage': {'geometry': 'compiled BSP faces' if bsp_path.is_file() else 'source faces with sampled exposure',
                         'faces': len(geometry), 'standable_floor_cells': checked,
                         'vertical_wall_faces': wall_lighting['faces'] if wall_lighting else 0,
                         'skybox_edges': skybox_edges, 'skipped': skipped},
            'settings': dict(game=resolved_game, band_gap=band_gap, sky_gap=sky_gap, floor_step=floor_step,
                             dark_threshold=dark_threshold, wall_dark_threshold=wall_dark_threshold,
                             max_floor_cells=max_floor_cells,
                             wall_textures=list(wall_textures), seamless_textures=list(seamless_textures),
                             portal_textures=list(portal_textures),
                             panel_textures=list(panel_textures), corner_u=corner_u,
                             skybox_tolerance=skybox_tolerance)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('input')
    parser.add_argument('--game', choices=('auto', 'q1', 'q2'), default='auto',
                        help='game mode (default: auto-detected from BSP format or .map syntax)')
    parser.add_argument('--map', dest='map_path', help='corresponding source map (otherwise auto-discovered)')
    parser.add_argument('--bsp', dest='bsp_path', help='corresponding BSP29/BSP2/BSP2rmq/BSP38 (otherwise auto-discovered)')
    parser.add_argument('--json', dest='json_path', help='corresponding generator <NAME>.json providing inlays, decals, and liquid opt-out metadata (otherwise auto-discovered)')
    parser.add_argument('--wad', action='append', dest='wad_paths', help='Q1 WAD path; repeat to override worldspawn WAD list')
    parser.add_argument('--path', action='append', dest='search_paths', help='Q2 asset root containing textures/ (repeatable; defaults to Q2_PATH, ., ..)')
    parser.add_argument('--wall-texture', action='append', default=[], help='audit only matching wall texture globs')
    parser.add_argument('--seamless-texture', action='append', default=[], help='exclude matching patternless/solid texture globs from wall alignment checks (repeatable)')
    parser.add_argument('--corner-u', action='store_true', help='also check U phase across independent corner projections')
    parser.add_argument('--portal-texture', action='append', default=[], help='portal texture globs (default: Q1 * or Q2 SURF_WARP names containing tele/portal)')
    parser.add_argument('--panel-texture', action='append', default=[], help='inlay/panel texture globs (horizontal, vertical, or angled) to check for non-integer tiling (func_plat tops, JSON inlays, and JSON decals are always checked)')
    parser.add_argument('--band-gap', type=float, default=32, help='maximum intervening wall-band height')
    parser.add_argument('--sky-gap', type=float, default=8, help='maximum decal clearance from sky')
    parser.add_argument('--floor-step', type=float, default=16, help='floor sample grid spacing in world units')
    parser.add_argument('--dark-threshold', type=float, default=0, help='maximum floor lightmap luminance, 0..255 (default: exact black)')
    parser.add_argument('--wall-dark-threshold', type=float, default=None, help='emit dark-wall findings for large vertical walls with lightmap p90 <= N (0..255; advisory summary always runs at <= 6)')
    parser.add_argument('--skybox-tolerance', type=float, default=8.0, help='maximum Q2 custom skybox cube-edge mean RGB channel discontinuity, 0..255 (default: 8)')
    parser.add_argument('--max-floor-cells', type=int, default=1000000)
    parser.add_argument('--ignore', action='append', default=[], help='ignore a finding code (repeatable)')
    parser.add_argument('--limit', type=int, default=40, help='maximum findings printed; JSON retains all')
    parser.add_argument('--report', help='write complete JSON report')
    parser.add_argument('--strict', action='store_true', help='exit 1 if any non-ignored findings remain')
    args = parser.parse_args(argv)
    try:
        report = audit(args.input, map_path=args.map_path, bsp_path=args.bsp_path, json_path=args.json_path,
                       wad_paths=args.wad_paths,
                       search_paths=args.search_paths, game=args.game,
                       wall_textures=args.wall_texture, seamless_textures=args.seamless_texture,
                       portal_textures=args.portal_texture,
                       panel_textures=args.panel_texture,
                       band_gap=args.band_gap, sky_gap=args.sky_gap, floor_step=args.floor_step,
                       dark_threshold=args.dark_threshold, wall_dark_threshold=args.wall_dark_threshold,
                       max_floor_cells=args.max_floor_cells,
                       corner_u=args.corner_u, skybox_tolerance=args.skybox_tolerance)
        report['ignored_codes'] = args.ignore
        active = [item for item in report['findings'] if item['code'] not in args.ignore]
        if args.report:
            report_path = Path(args.report).resolve()
            inputs = [report['map'], report['bsp'], report.get('json'), *report['wads']]
            if report['bsp'] and report.get('game') != 'q2':
                inputs.append(str(Path(report['bsp']).with_suffix('.lit')))
            if report_path in {Path(value).resolve() for value in inputs if value}:
                raise ValueError('report must not overwrite an input map, BSP, WAD, or .lit')
            report_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        sky_note = f'; {report["coverage"]["skybox_edges"]} skybox edges' if report['coverage'].get('skybox_edges') else ''
        print(f'{args.input}: {len(active)} findings; {report["coverage"]["faces"]} faces; '
              f'{report["coverage"]["standable_floor_cells"]} standable floor cells{sky_note}')
        wl = report.get('wall_lighting')
        if wl is not None:
            print(
                f'  wall lighting: min {wl["min"]:g}, '
                f'p05/10/25/50/90 {wl["p05"]:g}/{wl["p10"]:g}/{wl["p25"]:g}/{wl["p50"]:g}/{wl["p90"]:g}; '
                f'{wl["dark_share"] * 100:.1f}% <= {wl["dark_threshold"]:g} '
                f'({wl["dark_faces"]} dark wall faces, {wl["dark_area_share"] * 100:.1f}% wall area)'
            )
            if wl['advisory'] and args.wall_dark_threshold is None and 'dark-wall' not in args.ignore:
                worst = '; '.join(
                    f'{item["face"]} [{item["texture"]}] at {item["position"]} '
                    f'({item["area"]:g}u^2, lm p50={item["p50"]:g}/p90={item["p90"]:g})'
                    for item in wl['darkest_faces'][:3]
                )
                print(f'  ADVISORY dark-wall: wide/tall vertical walls near black (<= {wl["dark_threshold"]:g}) — {worst}')
        for item in active[:max(0, args.limit)]:
            locations = '; '.join(f'{face["face"]} [{face["texture"]}] at {face["position"]}' for face in item['faces'][:2])
            print(f'  {item["code"]}: {item["message"]}' + (f' — {locations}' if locations else ''))
        if len(active) > max(0, args.limit):
            print(f'  {len(active) - max(0, args.limit)} more findings; use --report for all locations')
        for skipped in report['coverage']['skipped']:
            print(f'  NOT CHECKED: {skipped}')
        return 1 if args.strict and active else 0
    except (OSError, ValueError, IndexError, struct.error, AssertionError) as error:
        parser.exit(2, f'{error}\n')


if __name__ == '__main__':
    raise SystemExit(main())
