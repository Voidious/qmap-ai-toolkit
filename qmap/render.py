"""Tiny BSP29/BSP2/BSP2rmq/BSP38 preview renderer: textures + compiled lightmaps, z-buffered.
Usage: python3 render.py map.bsp out.png x y z yaw pitch [fov]
Q1 loads companion QLIT RGB lighting automatically; Q2 BSP38 reads in-BSP RGB lightmaps and PNG textures.
See RENDERING.md for ezQuake and Q2PRO client presets and settings."""
import argparse
import os
import math
from pathlib import Path
import struct
import sys
import warnings

import numpy as np
from PIL import Image

import bsp as bspfile
import q2tex

PAL = np.frombuffer(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'quake_palette.lmp'), 'rb').read(), np.uint8).reshape(256, 3).astype(np.float32)

# Quake 2 surface & contents bitmasks (ericw-tools bspfile_q2.hh / q2pro inc/shared/shared.h)
Q2_CONTENTS_SOLID = 1 << 0
Q2_SURF_LIGHT = 1 << 0
Q2_SURF_SKY = 1 << 2
Q2_SURF_WARP = 1 << 3
Q2_SURF_TRANS33 = 1 << 4
Q2_SURF_TRANS66 = 1 << 5
Q2_SURF_NODRAW = 1 << 7
Q2_SURF_HINT = 1 << 8
Q2_SURF_SKIP = 1 << 9
Q2_SURF_HIDDEN_MASK = Q2_SURF_NODRAW | Q2_SURF_HINT | Q2_SURF_SKIP
Q2_SURF_NOLM_MASK = Q2_SURF_SKY | Q2_SURF_WARP | Q2_SURF_TRANS33 | Q2_SURF_TRANS66 | Q2_SURF_NODRAW

# Fallback sky gradient when a Q2 SURF_SKY face has no PNG on disk
Q2_SKY_HORIZON = np.array([112.0, 152.0, 204.0], dtype=np.float64)
Q2_SKY_ZENITH = np.array([44.0, 78.0, 136.0], dtype=np.float64)

# Named client response presets:
# - ezquake: ezQuake 3.6.9 neutral defaults (gl_lightmode 1, gl_modulate 1, gl_gamma 1, contrast 1)
# - q2pro: Q2PRO 601a8df defaults (gl_modulate 1, gl_modulate_world 1, gl_brightness 0,
#   intensity 2, vid_gamma 1; src/refresh/{main,texture,surf,shader}.c)
RENDER_PRESETS = {
    'ezquake': {
        'gamma': 1.0,
        'contrast': 1.0,
        'lightmode': 1,
        'modulate': 1.0,
        'intensity': 1.0,
        'lightmap_mode': 'ezquake',
    },
    'q2pro': {
        'gamma': 1.0,
        'contrast': 1.0,
        'lightmode': 1,
        'modulate': 1.0,
        'intensity': 2.0,
        'lightmap_mode': 'q2pro',
    },
}
RENDER_PRESET_ALIASES = {
    'q1': 'ezquake',
    'qw': 'ezquake',
    'q2': 'q2pro',
}


def resolve_render_preset(bsp, preset=None):
    """Resolve a preset name (or None -> auto by BSP game) to (canonical_name, config_dict)."""
    if preset is None:
        key = 'q2pro' if getattr(bsp, 'is_q2', False) else 'ezquake'
    else:
        raw = str(preset).strip().lower()
        key = RENDER_PRESET_ALIASES.get(raw, raw)
        if key not in RENDER_PRESETS:
            valid = ', '.join(sorted((*RENDER_PRESETS, *RENDER_PRESET_ALIASES)))
            raise ValueError(f'unknown render preset {preset!r} (expected one of: {valid})')
    return key, RENDER_PRESETS[key]


def _normalize_tex_dirs(tex_dirs):
    if tex_dirs is None:
        return []
    if isinstance(tex_dirs, (str, Path)):
        return [Path(tex_dirs)]
    return [Path(d) for d in tex_dirs if d is not None]


def _q2_texture_candidates(name, search_roots):
    """Yield candidate PNG paths for a Q2 texinfo texture name across search roots."""
    norm = name.replace('\\', '/').strip('/')
    if not norm:
        return
    parts = [p for p in norm.split('/') if p]
    if not parts or any(p in ('.', '..') or ':' in p for p in parts):
        return
    rel = Path(*parts)
    rel_png = rel if rel.suffix.lower() == '.png' else rel.with_name(rel.name + '.png')
    base_png = Path(rel_png.name)
    rel_variants = [rel_png]
    lower_rel = Path(*[p.lower() for p in rel_png.parts])
    if lower_rel != rel_png:
        rel_variants.append(lower_rel)
    base_variants = [base_png]
    if base_png.name.lower() != base_png.name:
        base_variants.append(Path(base_png.name.lower()))
    seen = set()
    for root, allow_direct in search_roots:
        for variant in rel_variants:
            p = root / 'textures' / variant
            if p not in seen:
                seen.add(p)
                yield p
        if allow_direct:
            for variant in rel_variants:
                p = root / variant
                if p not in seen:
                    seen.add(p)
                    yield p
            if len(parts) > 1:
                for variant in base_variants:
                    p = root / variant
                    if p not in seen:
                        seen.add(p)
                        yield p


# Exceptions Pillow can raise on damaged, truncated, or oversized image files
# (empty post-IDAT iCCP chunks raise IndexError; oversized IHDR raises DecompressionBombError).
IMAGE_LOAD_ERRORS = (OSError, SyntaxError, ValueError, IndexError, Image.DecompressionBombError)


def load_q2_png_texture(name, search_roots):
    """Load a Q2 PNG texture from search roots as (H, W, 3) float32 RGB, or None if missing."""
    for candidate in _q2_texture_candidates(name, search_roots):
        if candidate.is_file():
            try:
                with Image.open(candidate) as im:
                    return np.asarray(im.convert('RGB'), dtype=np.float32)
            except IMAGE_LOAD_ERRORS as error:
                warnings.warn(f'{candidate}: cannot read PNG texture ({error})', stacklevel=2)
                return None
    return None


def _q2_skybox_env_dirs(search_roots):
    """Yield candidate Q2 `env/` directories in asset search priority order."""
    seen = set()
    for root, allow_direct in search_roots:
        abs_root = Path(os.path.abspath(root))
        candidates = [abs_root / 'env']
        if allow_direct and abs_root.name.lower() == 'env':
            candidates.append(abs_root)
        for env_dir in candidates:
            key = os.path.normcase(os.path.abspath(env_dir))
            if key not in seen:
                seen.add(key)
                yield env_dir


def load_q2_skybox(sky_name, search_roots):
    """Load local Q2 `env/<sky>{rt,bk,lf,ft,up,dn}.{tga,png,pcx,jpg,jpeg}` skybox faces.

    Returns a dict mapping loaded face names (`rt`, `bk`, `lf`, `ft`, `up`, `dn`) to
    `(H, W, 3)` float32 RGB arrays, or `None` when no local skybox files are found (e.g.
    stock `unit1_`). Partial or unreadable local face sets emit a warning and keep any
    valid faces (falling back to the 2D `SURF_SKY` surface texture on missing faces).
    """
    if not isinstance(sky_name, str):
        return None
    clean = sky_name.strip()
    if not clean or '/' in clean or '\\' in clean or '..' in clean or any(ch.isspace() for ch in clean):
        return None
    sky_lower = clean.lower()
    stem_to_face = {f'{sky_lower}{face}': face for face in q2tex.Q2_SKY_FACES}
    ext_rank = {ext: idx for idx, ext in enumerate(q2tex.Q2_SKY_EXTS)}
    found_dir = None
    found_files = {}
    for env_dir in _q2_skybox_env_dirs(search_roots):
        if not env_dir.is_dir():
            continue
        try:
            entries = sorted(env_dir.iterdir(), key=lambda p: p.name)
        except OSError:
            continue
        matched = {}
        for entry in entries:
            if not entry.is_file():
                continue
            ext = entry.suffix.lower()
            if ext not in ext_rank:
                continue
            face = stem_to_face.get(entry.stem.lower())
            if face is None:
                continue
            prev = matched.get(face)
            if prev is None or ext_rank[ext] < ext_rank[prev.suffix.lower()]:
                matched[face] = entry
        if matched:
            found_dir = env_dir
            found_files = matched
            break
    if not found_files:
        return None
    missing = [face for face in q2tex.Q2_SKY_FACES if face not in found_files]
    if missing:
        warnings.warn(
            f"{found_dir}: Q2 skybox '{clean}' missing face(s): {', '.join(missing)}",
            stacklevel=2,
        )
    faces = {}
    for face in q2tex.Q2_SKY_FACES:
        fpath = found_files.get(face)
        if fpath is None:
            continue
        try:
            with Image.open(fpath) as im:
                faces[face] = np.asarray(im.convert('RGB'), dtype=np.float32)
        except IMAGE_LOAD_ERRORS as error:
            warnings.warn(
                f"{fpath}: cannot read Q2 skybox face '{face}' ({error})",
                stacklevel=2,
            )
    return faces if faces else None


def _sample_skybox_face(face_img, u, v):
    """Bilinearly sample a `(H, W, 3)` skybox face at image-space `u, v` in `[-1, 1]`."""
    h, w = face_img.shape[:2]
    fx = np.clip((u + 1.0) * 0.5 * (w - 1), 0.0, max(w - 1, 0))
    fy = np.clip((v + 1.0) * 0.5 * (h - 1), 0.0, max(h - 1, 0))
    x0 = np.floor(fx).astype(int)
    y0 = np.floor(fy).astype(int)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (fx - x0)[..., None]
    wy = (fy - y0)[..., None]
    return (
        face_img[y0, x0] * (1.0 - wx) * (1.0 - wy)
        + face_img[y0, x1] * wx * (1.0 - wy)
        + face_img[y1, x0] * (1.0 - wx) * wy
        + face_img[y1, x1] * wx * wy
    )


def sample_q2_skybox(skybox, rays, *, fallback=None):
    """Sample a Q2 6-face skybox cubemap along world-space ray directions `rays` (`(..., 3)`).

    Uses Quake 2's `gl1_warp.c` / `gl3_warp.c` `st_to_vec` + `skytexorder` + `t = 1 - t`
    orientation (matching `q2tex.skybox_face_dirs` and `q2tex.save_q2_skybox`):
      - `rt` (+X): `u = -ry / |rx|`, `v = -rz / |rx|`
      - `lf` (-X): `u = +ry / |rx|`, `v = -rz / |rx|`
      - `bk` (+Y): `u = +rx / |ry|`, `v = -rz / |ry|`
      - `ft` (-Y): `u = -rx / |ry|`, `v = -rz / |ry|`
      - `up` (+Z): `u = -ry / |rz|`, `v = +rx / |rz|`
      - `dn` (-Z): `u = -ry / |rz|`, `v = -rx / |rz|`
    """
    rays_arr = np.asarray(rays, dtype=np.float64)
    orig_shape = rays_arr.shape[:-1]
    flat = rays_arr.reshape(-1, 3)
    if fallback is not None:
        out = np.asarray(fallback, dtype=np.float64).reshape(-1, 3).copy()
    else:
        r_len = np.linalg.norm(flat, axis=1, keepdims=True)
        rz_norm = np.clip(flat[:, 2:3] / np.maximum(r_len, 1e-9), 0.0, 1.0)
        out = Q2_SKY_HORIZON * (1.0 - rz_norm) + Q2_SKY_ZENITH * rz_norm

    if not skybox or len(flat) == 0:
        return out.reshape(orig_shape + (3,))

    rx, ry, rz = flat[:, 0], flat[:, 1], flat[:, 2]
    ax, ay, az = np.abs(rx), np.abs(ry), np.abs(rz)
    valid = np.maximum(np.maximum(ax, ay), az) > 1e-12

    x_dom = valid & (ax >= ay) & (ax >= az)
    y_dom = valid & (~x_dom) & (ay >= az)
    z_dom = valid & (~x_dom) & (~y_dom)

    face_specs = (
        ('rt', x_dom & (rx >= 0.0), ax, -ry, -rz),
        ('lf', x_dom & (rx < 0.0), ax, ry, -rz),
        ('bk', y_dom & (ry >= 0.0), ay, rx, -rz),
        ('ft', y_dom & (ry < 0.0), ay, -rx, -rz),
        ('up', z_dom & (rz >= 0.0), az, -ry, rx),
        ('dn', z_dom & (rz < 0.0), az, -ry, -rx),
    )
    for face_name, mask, denom, u_num, v_num in face_specs:
        face_img = skybox.get(face_name)
        if face_img is None or not mask.any():
            continue
        inv_d = 1.0 / denom[mask]
        out[mask] = _sample_skybox_face(face_img, u_num[mask] * inv_d, v_num[mask] * inv_d)
    return out.reshape(orig_shape + (3,))


class BSP:
    def __init__(self, path, *, use_lit=True, tex_dirs=None, fallback_tex_dirs=None):
        self.path = Path(path)
        raw = bspfile.read_bsp(
            self.path,
            allowed=(
                bspfile.FORMAT_BSP29,
                bspfile.FORMAT_BSP2,
                bspfile.FORMAT_BSP2RMQ,
                bspfile.FORMAT_IBSP38,
                bspfile.FORMAT_QBSP38,
            ),
        )
        self.bsp = raw
        self.bsp_format = raw.format
        self.game = raw.game
        self.is_q2 = raw.spec.is_q2
        pl = raw.planes
        self.planes = [
            (n[0], n[1], n[2], d, t)
            for n, d, t in zip(pl['normal'].tolist(), pl['dist'].tolist(), pl['type'].tolist())
        ]
        self.verts = raw.vertices.astype(np.float64)
        self.edges = [tuple(e) for e in raw.edges.tolist()]
        self.surfedges = tuple(raw.surfedges.tolist())
        fc = raw.faces
        self.faces = [
            (p, s, fe, ne, tinf, st[0], st[1], st[2], st[3], lo)
            for p, s, fe, ne, tinf, st, lo in zip(
                fc['planenum'].tolist(), fc['side'].tolist(), fc['firstedge'].tolist(),
                fc['numedges'].tolist(), fc['texinfo'].tolist(), fc['styles'].tolist(),
                fc['lightofs'].tolist(),
            )
        ]
        self.light = raw.lighting
        nd = raw.nodes
        self.nodes = [
            (p, c[0], c[1])
            for p, c in zip(nd['planenum'].tolist(), nd['children'].tolist())
        ]
        self.leaves = raw.leaves['contents'].tolist()
        md = raw.models
        self.missing_textures = set()
        self.sky_name = None
        self.skybox = None
        if self.is_q2:
            self.light_rgb = (
                self.light[:(len(self.light) // 3) * 3].reshape(-1, 3)
                if len(self.light) >= 3
                else None
            )
            self.lighting = 'BSP38 RGB' if len(self.light) else 'BSP38 unlit'
            self.models = [
                (*mn, *mx, *o, h, -1, -1, -1, 0, ff, nf)
                for mn, mx, o, h, ff, nf in zip(
                    md['mins'].tolist(), md['maxs'].tolist(), md['origin'].tolist(),
                    md['headnode'].tolist(), md['firstface'].tolist(), md['numfaces'].tolist(),
                )
            ]
            search_roots = []
            for d in _normalize_tex_dirs(tex_dirs):
                d_abs = Path(os.path.abspath(d))
                search_roots.append((d_abs, True))
                search_roots.append((d_abs.parent, False))
            bsp_dir = Path(os.path.abspath(self.path)).parent
            search_roots.append((bsp_dir, True))
            search_roots.append((bsp_dir.parent, False))
            for d in _normalize_tex_dirs(fallback_tex_dirs):
                d_abs = Path(os.path.abspath(d))
                search_roots.append((d_abs, True))
                search_roots.append((d_abs.parent, False))
            q2_env = os.environ.get('Q2_PATH')
            if q2_env:
                search_roots.append((Path(q2_env), True))
            world_ent = next((kv for kv in raw.entities if kv.get('classname', '').lower() == 'worldspawn'), {})
            raw_sky = world_ent.get('sky', '').strip()
            self.sky_name = raw_sky or None
            if self.sky_name:
                self.skybox = load_q2_skybox(self.sky_name, search_roots)
            ti = raw.texinfo
            ti_names = raw.texinfo_names()
            self.tex = []
            tex_index = {}
            tex_loaded = set()
            self.texinfo = []
            for v, fl, name in zip(ti['vecs'].tolist(), ti['flags'].tolist(), ti_names):
                is_hidden_tex = bool(fl & Q2_SURF_HIDDEN_MASK) and not (fl & Q2_SURF_SKY)
                idx = tex_index.get(name)
                if idx is None:
                    idx = len(self.tex)
                    tex_index[name] = idx
                    self.tex.append((name, None))
                if not is_hidden_tex and name not in tex_loaded:
                    tex_loaded.add(name)
                    pixels = load_q2_png_texture(name, search_roots)
                    if pixels is not None:
                        self.tex[idx] = (name, pixels)
                if not is_hidden_tex and not (fl & Q2_SURF_SKY) and name and self.tex[idx][1] is None:
                    self.missing_textures.add(name)
                self.texinfo.append((*v[0], *v[1], idx, fl))
            if self.missing_textures:
                names = sorted(self.missing_textures)
                warnings.warn(
                    f'{self.path}: {len(names)} PNG texture(s) not found, drawn grey: '
                    + ', '.join(names[:5]) + (', ...' if len(names) > 5 else ''),
                    stacklevel=2,
                )
        else:
            ti = raw.texinfo
            self.texinfo = [
                (*v[0], *v[1], m, fl)
                for v, m, fl in zip(ti['vecs'].tolist(), ti['miptex'].tolist(), ti['flags'].tolist())
            ]
            self.light_rgb = load_lit(self.path.with_suffix('.lit'), len(self.light)) if use_lit and len(self.light) else None
            self.lighting = 'RGB .lit' if self.light_rgb is not None else 'BSP monochrome'
            self.models = [
                (*mn, *mx, *o, h[0], h[1], h[2], h[3], vl, ff, nf)
                for mn, mx, o, h, vl, ff, nf in zip(
                    md['mins'].tolist(), md['maxs'].tolist(), md['origin'].tolist(),
                    md['headnode'].tolist(), md['visleafs'].tolist(),
                    md['firstface'].tolist(), md['numfaces'].tolist(),
                )
            ]
            self.tex = raw.parse_miptex(include_pixels=True)
        # v3.3: trigger brushes (teleports, pushes) are invisible in game - don't draw them
        self.hidden = set()
        self.hidden_models = set()
        for kv in raw.entities:
            m = kv.get('model', '')
            if kv.get('classname', '').startswith('trigger') and m.startswith('*'):
                mi = int(m[1:])
                ff = int(md[mi]['firstface'])
                nf = int(md[mi]['numfaces'])
                self.hidden.update(range(ff, ff + nf))
                self.hidden_models.add(mi)
        if self.is_q2:
            for fi, face in enumerate(self.faces):
                flags = self.texinfo[face[4]][9]
                if (flags & Q2_SURF_HIDDEN_MASK) and not (flags & Q2_SURF_SKY):
                    self.hidden.add(fi)

    def face_vertices(self, face):
        first, count = face[2:4]
        return self.verts[[self.edges[edge][0] if edge >= 0 else self.edges[-edge][1]
                           for edge in self.surfedges[first:first + count]]]

    def contents_at(self, point, model=0):
        node = self.models[model][9]
        for _ in range(len(self.nodes) + 1):
            if node < 0:
                return self.leaves[-node - 1]
            plane, front, back = self.nodes[node]
            normal = self.planes[plane][:3]
            node = front if np.dot(point, normal) >= self.planes[plane][3] else back
        raise ValueError(f'{self.path}: cyclic BSP node tree')


def load_lit(path, sample_count):
    """Read QLIT v1; reject mismatched companions instead of misaddressing samples."""
    try:
        data = Path(path).read_bytes()
    except FileNotFoundError:
        return None
    except OSError as error:
        warnings.warn(f'{path}: cannot read .lit ({error}); using BSP monochrome', stacklevel=2)
        return None
    reason = None
    if len(data) < 8 or data[:4] != b'QLIT':
        reason = 'invalid QLIT header'
    elif struct.unpack_from('<I', data, 4)[0] != 1:
        reason = 'unsupported QLIT version (expected 1)'
    elif len(data) != 8 + 3 * sample_count:
        reason = f'incorrect size (expected {8 + 3 * sample_count} bytes, got {len(data)})'
    if reason:
        warnings.warn(f'{path}: {reason}; using BSP monochrome', stacklevel=2)
        return None
    return np.frombuffer(data, np.uint8, offset=8).reshape(-1, 3)


def light_samples(bsp, lightmode=1):
    """ezQuake gl_oldlitscaling=0 normalization, before filtering or style scaling."""
    if getattr(bsp, 'is_q2', False):
        if bsp.light_rgb is None:
            return np.zeros((0, 3), dtype=np.float64)
        return bsp.light_rgb.astype(np.float64)
    mono = bsp.light.astype(np.float64)
    if bsp.light_rgb is None:
        return np.repeat(mono[:, None], 3, axis=1)
    samples = bsp.light_rgb.astype(np.float64)
    brightness = np.sqrt(samples ** 2 @ [0.241, 0.691, 0.068])
    samples *= (mono / np.where(brightness > 0, brightness, 1))[:, None]
    maximum = samples.max(axis=1)
    threshold = 170 if lightmode else 128
    samples *= np.minimum(1, threshold / np.maximum(maximum, 1))[:, None]
    samples = np.floor(samples + 0.5)
    samples[brightness == 0] = mono[brightness == 0, None]
    return samples


def face_lightmap_extents(poly, texinfo):
    """Compute (min_s, min_t, width, height) in 16-unit luxels from face vertices and texinfo."""
    sv = np.asarray(texinfo[0:3], dtype=np.float64)
    tv = np.asarray(texinfo[4:7], dtype=np.float64)
    # Round to float32 like light and the engines so float64 noise on a 16u boundary
    # does not add an extra luxel column or row (q2pro surf.c:659, ericw bsputils.cc:928).
    ps = (poly @ sv + texinfo[3]).astype(np.float32)
    pt = (poly @ tv + texinfo[7]).astype(np.float32)
    ms = math.floor(float(ps.min()) / 16.0)
    mt = math.floor(float(pt.min()) / 16.0)
    lw = math.ceil(float(ps.max()) / 16.0) - ms + 1
    lh = math.ceil(float(pt.max()) / 16.0) - mt + 1
    return ms, mt, lw, lh


def build_lightmap(samples, offset, width, height, styles, lightmode=1, modulate=1):
    """Combine stored styles at normal 'm' intensity and clamp before interpolation."""
    count = next((index for index, style in enumerate(styles) if style == 255), len(styles))
    size = width * height
    end = offset + count * size
    if offset < 0 or end > len(samples):
        raise ValueError(f'lightmap samples {offset}:{end} exceed lighting lump ({len(samples)})')
    lightmap = samples[offset:end].reshape(count, height, width, 3).sum(axis=0)
    scale = int((384 if lightmode else 512) * modulate)
    fixed = lightmap.astype(np.int64) * 264 * scale
    maximum = fixed.max(axis=2, keepdims=True)
    limit = (255 << 16) + (1 << 15)
    rescale = (limit << 8) // np.maximum(maximum, 1)
    fixed = np.where(maximum > limit, (fixed >> 8) * rescale, fixed)
    return (fixed >> 16).astype(np.float64) / 255


def build_q2_lightmap(lighting, offset, width, height, styles, *, modulate=1.0, brightness=0.0):
    """Decode a BSP38 RGB lightmap (up to 4 styles) following Q2PRO src/refresh/surf.c.

    `offset` is a byte offset into the BSP38 lighting lump (3 bytes per RGB luxel).
    Styles are summed at normal 'm' intensity (1.0 per style, q2pro effects.c:65) and
    hue-preserving normalized when any channel exceeds 255 (q2pro surf.c adjust_color_f).
    Under Q2PRO's default `gl_shaders 1`, put_blocklights runs with modulate=1.0 and
    brightness=0.0, and gl_modulate is multiplied post-filter in shader.c:580; the
    optional `modulate`/`brightness` parameters model the legacy fixed-function path.
    Returns (height, width, 3) float64 in [0, 1].
    """
    count = next((index for index, style in enumerate(styles) if style == 255), len(styles))
    if count == 0:
        return np.zeros((height, width, 3), dtype=np.float64)
    size = width * height
    nbytes = count * size * 3
    end = offset + nbytes
    if offset < 0 or end > len(lighting):
        raise ValueError(f'lightmap bytes {offset}:{end} exceed lighting lump ({len(lighting)})')
    raw = np.asarray(lighting[offset:end], dtype=np.float64).reshape(count, height, width, 3)
    bl = raw.sum(axis=0)
    if brightness != 0.0:
        bl = bl + 255.0 * brightness
    if modulate != 1.0:
        bl = bl * modulate
    bl = np.maximum(bl, 0.0)
    maximum = bl.max(axis=2, keepdims=True)
    bl = np.where(maximum > 255.0, bl * (255.0 / np.maximum(maximum, 1.0)), bl)
    return bl / 255.0


def liquid_uv(points, texinfo, width=64, height=64):
    """Unwarped EmitWaterPolys projection: axes retained, shifts ignored, 64u repeat."""
    return points @ np.asarray(texinfo[:3]) * (width / 64), points @ np.asarray(texinfo[4:7]) * (height / 64)


def camera_basis(yaw, pitch):
    cosine_yaw, sine_yaw = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    cosine_pitch, sine_pitch = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    forward = np.array([cosine_yaw * cosine_pitch, sine_yaw * cosine_pitch, -sine_pitch])
    right = np.array([sine_yaw, -cosine_yaw, 0.0])
    return forward, right, np.cross(right, forward)


def validate_camera(cam, yaw, pitch, fov, width, height, near):
    if np.shape(cam) != (3,) or not np.isfinite([*cam, yaw, pitch, fov, near]).all():
        raise ValueError('camera position and angles must be finite numbers')
    if not 0 < fov < 180 or near <= 0 or width <= 0 or height <= 0:
        raise ValueError('require 0 < fov < 180 and positive near clip, width, and height')


def clip_polygon(polygon, normal, distance):
    clipped = []
    for start, end in zip(polygon, np.roll(polygon, -1, axis=0)):
        start_dist = np.dot(start, normal) - distance
        end_dist = np.dot(end, normal) - distance
        if start_dist >= 0:
            clipped.append(start)
        if (start_dist >= 0) != (end_dist >= 0):
            clipped.append(start + (end - start) * start_dist / (start_dist - end_dist))
    return np.asarray(clipped)


def check_camera(bsp, cam, yaw, pitch, fov=95, W=960, H=540, near=2):
    """Check hull-0 contents and every visible face in the eye-to-near-plane frustum."""
    validate_camera(cam, yaw, pitch, fov, W, H, near)
    camera = np.asarray(cam, np.float64)
    issues = []
    if not bsp.models or not bsp.leaves:
        issues.append('camera contents unavailable (missing BSP models/leaves)')
    else:
        for model_index in range(len(bsp.models)):
            if model_index in bsp.hidden_models:
                continue
            contents = bsp.contents_at(camera, model_index)
            if getattr(bsp, 'is_q2', False):
                if contents & Q2_CONTENTS_SOLID:
                    issues.append(f'camera inside solid (model *{model_index}, eye {tuple(cam)})')
            elif contents in (-2, -6):
                contents_name = 'solid' if contents == -2 else 'sky'
                issues.append(f'camera inside {contents_name} (model *{model_index}, eye {tuple(cam)})')
    forward, right, up = camera_basis(yaw, pitch)
    horizontal = math.tan(math.radians(fov) / 2)
    vertical = horizontal * H / W
    bounds = [((0, 0, 1), 0), ((0, 0, -1), -near),
              ((1, 0, horizontal), 0), ((-1, 0, horizontal), 0),
              ((0, 1, vertical), 0), ((0, -1, vertical), 0)]
    for face_index, face in enumerate(bsp.faces):
        if face_index in bsp.hidden:
            continue
        relative = bsp.face_vertices(face) - camera
        polygon = np.column_stack((relative @ right, relative @ up, relative @ forward))
        if polygon[:, 2].min() > near or polygon[:, 2].max() < 0:
            continue
        for normal, distance in bounds:
            polygon = clip_polygon(polygon, normal, distance)
            if len(polygon) < 3:
                break
        if len(polygon) >= 3:
            area = np.linalg.norm(np.sum(np.cross(polygon, np.roll(polygon, -1, axis=0)), axis=0))
            if area > 1e-8:
                issues.append(f'near-clip obstruction (face {face_index}, within {near:g}u of eye)')
                break
    return issues


def report_camera(issues, label, strict=False):
    if issues:
        message = f'UNSAFE CAMERA {label}: ' + '; '.join(issues)
        if strict:
            raise ValueError(message)
        print(f'WARNING: {message}', file=sys.stderr)


def render(bsp, cam, yaw, pitch, fov=95, W=960, H=540, *, gamma=1, contrast=1,
           lightmode=1, modulate=1, near=2, preset=None, intensity=None,
           camera_check='warn', return_meta=False):
    validate_camera(cam, yaw, pitch, fov, W, H, near)
    _, preset_cfg = resolve_render_preset(bsp, preset)
    eff_intensity = preset_cfg['intensity'] if intensity is None else intensity
    if (not np.isfinite([gamma, contrast, modulate, eff_intensity]).all()
            or gamma <= 0 or contrast <= 0 or not 0.5 <= modulate <= 3 or eff_intensity <= 0):
        raise ValueError('require positive finite gamma/contrast/intensity and 0.5 <= modulate <= 3')
    if camera_check not in ('warn', 'error', 'off'):
        raise ValueError('camera_check must be warn, error, or off')
    if camera_check != 'off':
        report_camera(check_camera(bsp, cam, yaw, pitch, fov, W, H, near), str(bsp.path), camera_check == 'error')
    is_q2 = getattr(bsp, 'is_q2', False)
    lm_mode = preset_cfg['lightmap_mode']
    samples = None if is_q2 else light_samples(bsp, lightmode)
    palette = None if is_q2 else np.floor(np.minimum(PAL * (4 / 3 if lightmode else 1), 255))
    fwd, right, up = camera_basis(yaw, pitch)
    f = (W / 2) / math.tan(math.radians(fov) / 2)
    cam = np.array(cam, np.float64)
    zbuf = np.full((H, W), np.inf)
    img = np.zeros((H, W, 3), np.float32)
    floor_mask = np.zeros((H, W), bool) if return_meta else None
    sky_mask = np.zeros((H, W), bool) if return_meta else None
    liquid_mask = np.zeros((H, W), bool) if return_meta else None
    lightmap_lum = np.zeros((H, W), np.float32) if return_meta else None
    px, py = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    # ray direction per pixel (world)
    dx = (px - W / 2) / f
    dy = -(py - H / 2) / f
    rays = fwd[None, None, :] + dx[..., None] * right[None, None, :] + dy[..., None] * up[None, None, :]

    for fi, (pn, side, fe, ne, tinf, s0, s1, s2, s3, lofs) in enumerate(bsp.faces):
        if fi in getattr(bsp, 'hidden', ()):
            continue
        idx = []
        for k in range(ne):
            e = bsp.surfedges[fe + k]
            idx.append(bsp.edges[e][0] if e >= 0 else bsp.edges[-e][1])
        poly = bsp.verts[idx]
        nx, ny, nz, dist, _ = bsp.planes[pn]
        n = np.array([nx, ny, nz])
        if side:
            n, dist = -n, -dist
        if np.dot(n, cam) - dist <= 0.01:
            continue  # back face
        rel = poly - cam
        cz = rel @ fwd
        cx = rel @ right
        cyv = rel @ up
        # clip to near plane
        pts = list(zip(cx, cyv, cz))
        clipped = []
        for a, bpt in zip(pts, pts[1:] + pts[:1]):
            ain, bin_ = a[2] > near, bpt[2] > near
            if ain:
                clipped.append(a)
            if ain != bin_:
                t = (near - a[2]) / (bpt[2] - a[2])
                clipped.append(tuple(a[i] + (bpt[i] - a[i]) * t for i in range(3)))
        if len(clipped) < 3:
            continue
        sx = np.array([W / 2 + f * p[0] / p[2] for p in clipped])
        syy = np.array([H / 2 - f * p[1] / p[2] for p in clipped])
        x0, x1 = max(0, int(sx.min())), min(W, int(math.ceil(sx.max())) + 1)
        y0, y1 = max(0, int(syy.min())), min(H, int(math.ceil(syy.max())) + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        # inside test for convex polygon (either winding)
        X = px[y0:y1, x0:x1]
        Y = py[y0:y1, x0:x1]
        inside = np.ones(X.shape, bool)
        m = len(sx)
        area = sum(sx[i] * syy[(i + 1) % m] - sx[(i + 1) % m] * syy[i] for i in range(m))
        s_ = 1 if area > 0 else -1
        for i in range(m):
            ax_, ay_, bx_, by_ = sx[i], syy[i], sx[(i + 1) % m], syy[(i + 1) % m]
            inside &= s_ * ((bx_ - ax_) * (Y - ay_) - (by_ - ay_) * (X - ax_)) >= -0.5
        if not inside.any():
            continue
        R = rays[y0:y1, x0:x1]
        denom = R @ n
        t = (dist - np.dot(n, cam)) / np.where(np.abs(denom) < 1e-9, 1e-9, denom)
        zb = zbuf[y0:y1, x0:x1]
        ok = inside & (t >= near) & (t < zb)
        if not ok.any():
            continue
        P = cam[None, None, :] + R * t[..., None]
        vs = bsp.texinfo[tinf]
        sv, tv = np.array(vs[0:3]), np.array(vs[4:7])
        S = P @ sv + vs[3]
        T = P @ tv + vs[7]
        name, tex = bsp.tex[vs[8]] or ('missing', None)
        if is_q2:
            flags = vs[9]
            sky = bool(flags & Q2_SURF_SKY)
            liquid = bool(flags & Q2_SURF_WARP)
            no_lightmap = bool(flags & Q2_SURF_NOLM_MASK)
            if sky and getattr(bsp, 'skybox', None):
                col = np.zeros(S.shape + (3,), dtype=np.float64)
                fb = None
                if len(bsp.skybox) < len(q2tex.Q2_SKY_FACES) and tex is not None:
                    h, w = tex.shape[:2]
                    fb = tex[np.floor(T[ok]).astype(int) % h, np.floor(S[ok]).astype(int) % w].astype(np.float64)
                col[ok] = sample_q2_skybox(bsp.skybox, R[ok], fallback=fb)
            elif tex is None:
                if sky:
                    r_len = np.linalg.norm(R, axis=2, keepdims=True)
                    rz = np.clip(R[..., 2:3] / np.maximum(r_len, 1e-9), 0.0, 1.0)
                    col = Q2_SKY_HORIZON * (1.0 - rz) + Q2_SKY_ZENITH * rz
                else:
                    col = np.full(S.shape + (3,), 128.0)
            else:
                h, w = tex.shape[:2]
                col = tex[np.floor(T).astype(int) % h, np.floor(S).astype(int) % w].astype(np.float64)
                if lm_mode == 'ezquake' and not sky and not no_lightmap and lightmode:
                    col = np.floor(np.minimum(col * (4 / 3), 255))
            if sky or no_lightmap:
                shade = np.ones(S.shape + (3,))
                opaque_lava = not sky and 'lava' in name and not (flags & (Q2_SURF_TRANS33 | Q2_SURF_TRANS66))
                surface_intensity = eff_intensity if opaque_lava else 1.0
            elif lofs >= 0 and s0 != 255:
                ms, mt_, lw, lh = face_lightmap_extents(poly, vs)
                if lm_mode == 'ezquake':
                    count = next((index for index, style in enumerate((s0, s1, s2, s3)) if style == 255), 4)
                    nbytes = count * lw * lh * 3
                    if lofs < 0 or lofs + nbytes > len(bsp.light):
                        raise ValueError(f'lightmap bytes {lofs}:{lofs + nbytes} exceed lighting lump ({len(bsp.light)})')
                    face_samples = np.asarray(bsp.light[lofs:lofs + nbytes], dtype=np.float64).reshape(-1, 3)
                    lm = build_lightmap(face_samples, 0, lw, lh, (s0, s1, s2, s3), lightmode, modulate)
                else:
                    lm = build_q2_lightmap(bsp.light, lofs, lw, lh, (s0, s1, s2, s3))
                u = np.clip(S / 16 - ms, 0, lw - 1)
                v = np.clip(T / 16 - mt_, 0, lh - 1)
                u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
                u1, v1 = np.minimum(u0 + 1, lw - 1), np.minimum(v0 + 1, lh - 1)
                fu, fv = (u - u0)[..., None], (v - v0)[..., None]
                shade = (lm[v0, u0] * (1 - fu) * (1 - fv) + lm[v0, u1] * fu * (1 - fv) +
                         lm[v1, u0] * (1 - fu) * fv + lm[v1, u1] * fu * fv)
                if lm_mode == 'q2pro':
                    shade = shade * modulate
                surface_intensity = eff_intensity
            else:
                shade = np.full(S.shape + (3,), 1.0 if not len(bsp.light) else 0.0)
                surface_intensity = eff_intensity
            out = np.clip(col * shade * surface_intensity, 0, 255)
            idxs = None
        else:
            liquid = name.startswith('*')
            sky = name.lower().startswith('sky')
            if tex is None:
                col = np.full(S.shape + (3,), 128.0)
                idxs = np.zeros(S.shape, np.uint8)
            else:
                h, w = tex.shape
                texture_s, texture_t = liquid_uv(P, vs, w, h) if liquid else (S, T)
                if sky and w == 2 * h:
                    u = np.floor(texture_s).astype(int) % h
                    v = np.floor(texture_t).astype(int) % h
                    fg = tex[v, u]
                    bg = tex[v, h + u]
                    idxs = np.where(fg != 0, fg, bg)
                else:
                    idxs = tex[np.floor(texture_t).astype(int) % h, np.floor(texture_s).astype(int) % w]
                col = PAL[idxs] if liquid or sky else palette[idxs]
            if sky:
                shade = np.ones(S.shape + (3,))
                surface_intensity = 1.0
            elif lofs >= 0 and s0 != 255:
                ms, mt_, lw, lh = face_lightmap_extents(poly, vs)
                lm = build_lightmap(samples, lofs, lw, lh, (s0, s1, s2, s3), lightmode, modulate)
                u = np.clip(S / 16 - ms, 0, lw - 1)
                v = np.clip(T / 16 - mt_, 0, lh - 1)
                u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
                u1, v1 = np.minimum(u0 + 1, lw - 1), np.minimum(v0 + 1, lh - 1)
                fu, fv = (u - u0)[..., None], (v - v0)[..., None]
                shade = (lm[v0, u0] * (1 - fu) * (1 - fv) + lm[v0, u1] * fu * (1 - fv) +
                         lm[v1, u0] * (1 - fu) * fv + lm[v1, u1] * fu * fv)
                surface_intensity = 1.0 if (intensity is None and preset is None) else eff_intensity
            else:
                shade = np.full(S.shape + (3,), 1.0 if liquid or not len(bsp.light) else 0.0)
                surface_intensity = 1.0
            out = col * shade * surface_intensity
            if not liquid:
                out = np.where((idxs >= 224)[..., None], PAL[idxs], out)
            out = np.clip(out, 0, 255)
        sub = img[y0:y1, x0:x1]
        sub[ok] = out[ok]
        zb[ok] = t[ok]
        if return_meta:
            shade_lum = np.clip((shade[..., 0] * 0.299 + shade[..., 1] * 0.587 + shade[..., 2] * 0.114) * 255.0, 0.0, 255.0)
            if idxs is not None and not liquid:
                shade_lum = np.where(idxs >= 224, 255.0, shade_lum)
            lightmap_lum[y0:y1, x0:x1][ok] = shade_lum[ok]
            floor_mask[y0:y1, x0:x1][ok] = (not sky) and (not liquid) and (n[2] >= 0.7)
            sky_mask[y0:y1, x0:x1][ok] = sky
            liquid_mask[y0:y1, x0:x1][ok] = liquid
    corrected = 255 * np.clip(img / 255 * contrast, 0, 1) ** gamma
    image = Image.fromarray(corrected.astype(np.uint8))
    if return_meta:
        return image, {
            'floor_mask': floor_mask,
            'sky_mask': sky_mask,
            'liquid_mask': liquid_mask,
            'hit_mask': np.isfinite(zbuf),
            'lightmap_lum': lightmap_lum,
        }
    return image


# Advisory flag thresholds calibrated strictly outside the 15-map classic QW
# spawn-eye envelope in gallery/profiles/render_refs.json (105 safe views,
# 103 floor views; 0/105 flags). Lightmap-based checks stay invariant to client
# --gamma/--contrast and dark texture detail (grout lines, panel seams).
RENDER_FLAG_THRESHOLDS = {
    'flat_lm_mean_min': 20.0,
    'flat_lm_range_max': 30.0,              # classic min: 30.16 (skull)
    'flat_lm_contrast_max': 1.40,           # classic min: 1.21 (skull, range 30.16)
    'washed_lm_p10_min': 150.0,             # classic max: 142.38 (skull)
    'washed_lm_mean_min': 180.0,
    'shadow_floor_share_min': 0.02,
    'shadow_floor_lm_p05_max': 3.0,         # classic min: 3.55 (e2m2tdm)
    'shadow_floor_lm_dark_share_min': 0.06, # classic max: 0.055 (e2m2tdm)
    'crushed_lm_dark_share_min': 0.25,
    'crushed_lm_mean_max': 12.0,
    'crushed_lm_p90_max': 30.0,
}


def classify_brightness(stats):
    """Flag flat/washed-out lighting and unreadable shadow-floor pockets.

    Uses lightmap luminance metrics when available (invariant to client gamma/contrast
    and dark texture detail), falling back to textured Rec.601 stats for image-only calls.
    """
    t = RENDER_FLAG_THRESHOLDS
    flags = []
    floor_share = stats.get('floor_share')
    has_floor = floor_share is not None and floor_share >= t['shadow_floor_share_min']
    if stats.get('lm_mean') is not None:
        lm_mean = stats['lm_mean']
        lm_p10 = stats['lm_p10']
        lm_p90 = stats['lm_p90']
        lm_range = stats['lm_range']
        lm_cr = stats['lm_contrast_ratio']
        if lm_mean >= t['flat_lm_mean_min'] and lm_range < t['flat_lm_range_max'] and lm_cr < t['flat_lm_contrast_max']:
            flags.append('flat')
        if lm_p10 >= t['washed_lm_p10_min'] and lm_mean >= t['washed_lm_mean_min']:
            flags.append('washed-out')
        flm_p05 = stats.get('floor_lm_p05')
        flm_dark = stats.get('floor_lm_dark_share')
        if has_floor and flm_p05 is not None:
            if flm_p05 < t['shadow_floor_lm_p05_max'] or (flm_dark is not None and flm_dark >= t['shadow_floor_lm_dark_share_min']):
                flags.append('shadow-floor')
        elif (stats.get('lm_dark_share') or 0.0) >= t['crushed_lm_dark_share_min'] or (
                lm_mean < t['crushed_lm_mean_max'] and lm_p90 < t['crushed_lm_p90_max']):
            flags.append('crushed-shadows')
        return flags

    mean = stats['mean']
    p10 = stats['p10']
    p90 = stats['p90']
    rel_range = stats['rel_range']
    contrast_ratio = stats['contrast_ratio']
    if mean >= 20.0 and rel_range < 0.40 and contrast_ratio < 1.50:
        flags.append('flat')
    if p10 >= 95.0 and mean >= 135.0:
        flags.append('washed-out')
    floor_p05 = stats.get('floor_p05')
    floor_crushed = stats.get('floor_crushed_share')
    if has_floor and floor_p05 is not None:
        if floor_p05 < 3.0 or (floor_crushed is not None and floor_crushed >= 0.06):
            flags.append('shadow-floor')
    elif stats['crushed_share'] >= 0.20 or (mean < 12.0 and p90 < 30.0):
        flags.append('crushed-shadows')
    return flags


def brightness_stats(image, *, floor_mask=None, sky_mask=None, hit_mask=None,
                     lightmap_lum=None, liquid_mask=None):
    """Rec.601 luminance percentiles, lightmap contrast, and visible-floor shadow metrics.

    All surface stats (`mean`, `p05..p95`, `range_p90_p10`, `contrast_ratio`, `rel_range`)
    share the same non-sky hit sample basis; `image_mean` records the whole-frame mean.
    """
    arr = np.asarray(image, dtype=np.float64)
    lum = arr[..., :3] @ np.array([0.299, 0.587, 0.114])
    image_mean = float(lum.mean())
    lit_mask = None
    if hit_mask is not None or sky_mask is not None:
        mask = np.ones(lum.shape, dtype=bool)
        if hit_mask is not None:
            mask &= np.asarray(hit_mask, dtype=bool)
        if sky_mask is not None:
            mask &= ~np.asarray(sky_mask, dtype=bool)
        if mask.any():
            lit_mask = mask
    sample = lum[lit_mask] if lit_mask is not None else lum.ravel()
    mean = float(sample.mean())
    p05, p10, p50, p90, p95 = [float(v) for v in np.percentile(sample, (5, 10, 50, 90, 95))]
    rng = p90 - p10
    stats = {
        'mean': round(mean, 2),
        'image_mean': round(image_mean, 2),
        'p05': round(p05, 2),
        'p10': round(p10, 2),
        'p50': round(p50, 2),
        'p90': round(p90, 2),
        'p95': round(p95, 2),
        'range_p90_p10': round(rng, 2),
        'contrast_ratio': round((p90 + 1.0) / (p10 + 1.0), 2),
        'rel_range': round(rng / max(p50, 1.0), 3),
        'dark_share': round(float((sample < 12.0).mean()), 4),
        'crushed_share': round(float((sample < 6.0).mean()), 4),
        'sky_share': round(float(np.asarray(sky_mask, dtype=bool).mean()), 4) if sky_mask is not None else None,
        'lm_mean': None,
        'lm_p05': None,
        'lm_p10': None,
        'lm_p50': None,
        'lm_p90': None,
        'lm_p95': None,
        'lm_range': None,
        'lm_contrast_ratio': None,
        'lm_rel_range': None,
        'lm_dark_share': None,
        'floor_share': None,
        'floor_mean': None,
        'floor_p05': None,
        'floor_p10': None,
        'floor_p25': None,
        'floor_p50': None,
        'floor_p90': None,
        'floor_dark_share': None,
        'floor_crushed_share': None,
        'floor_lm_mean': None,
        'floor_lm_p05': None,
        'floor_lm_p10': None,
        'floor_lm_p25': None,
        'floor_lm_p50': None,
        'floor_lm_p90': None,
        'floor_lm_dark_share': None,
    }
    lm_arr = None
    if lightmap_lum is not None:
        lm_arr = np.asarray(lightmap_lum, dtype=np.float64)
        lm_mask = lit_mask
        if liquid_mask is not None:
            liq = np.asarray(liquid_mask, dtype=bool)
            cand = (lm_mask & ~liq) if lm_mask is not None else ~liq
            if cand.any():
                lm_mask = cand
        lm_sample = lm_arr[lm_mask] if lm_mask is not None else lm_arr.ravel()
        lmp05, lmp10, lmp50, lmp90, lmp95 = [float(v) for v in np.percentile(lm_sample, (5, 10, 50, 90, 95))]
        lm_rng = lmp90 - lmp10
        stats['lm_mean'] = round(float(lm_sample.mean()), 2)
        stats['lm_p05'] = round(lmp05, 2)
        stats['lm_p10'] = round(lmp10, 2)
        stats['lm_p50'] = round(lmp50, 2)
        stats['lm_p90'] = round(lmp90, 2)
        stats['lm_p95'] = round(lmp95, 2)
        stats['lm_range'] = round(lm_rng, 2)
        stats['lm_contrast_ratio'] = round((lmp90 + 1.0) / (lmp10 + 1.0), 2)
        stats['lm_rel_range'] = round(lm_rng / max(lmp50, 1.0), 3)
        stats['lm_dark_share'] = round(float((lm_sample < 4.0).mean()), 4)
    if floor_mask is not None:
        fmask = np.asarray(floor_mask, dtype=bool)
        stats['floor_share'] = round(float(fmask.mean()), 4)
        if fmask.any():
            flum = lum[fmask]
            fp05, fp10, fp25, fp50, fp90 = [float(v) for v in np.percentile(flum, (5, 10, 25, 50, 90))]
            stats['floor_mean'] = round(float(flum.mean()), 2)
            stats['floor_p05'] = round(fp05, 2)
            stats['floor_p10'] = round(fp10, 2)
            stats['floor_p25'] = round(fp25, 2)
            stats['floor_p50'] = round(fp50, 2)
            stats['floor_p90'] = round(fp90, 2)
            stats['floor_dark_share'] = round(float((flum < 12.0).mean()), 4)
            stats['floor_crushed_share'] = round(float((flum < 6.0).mean()), 4)
            if lm_arr is not None:
                flm = lm_arr[fmask]
                flp05, flp10, flp25, flp50, flp90 = [float(v) for v in np.percentile(flm, (5, 10, 25, 50, 90))]
                stats['floor_lm_mean'] = round(float(flm.mean()), 2)
                stats['floor_lm_p05'] = round(flp05, 2)
                stats['floor_lm_p10'] = round(flp10, 2)
                stats['floor_lm_p25'] = round(flp25, 2)
                stats['floor_lm_p50'] = round(flp50, 2)
                stats['floor_lm_p90'] = round(flp90, 2)
                stats['floor_lm_dark_share'] = round(float((flm < 4.0).mean()), 4)
    stats['flags'] = classify_brightness(stats)
    return stats


def format_brightness_summary(stats):
    """One-line human summary of brightness percentiles, lightmap contrast, and floor shadows."""
    parts = [
        f"mean {stats['mean']:.1f}",
        f"p05/p10/p50/p90/p95 {stats['p05']:.0f}/{stats['p10']:.0f}/{stats['p50']:.0f}/{stats['p90']:.0f}/{stats['p95']:.0f}",
        f"range {stats['range_p90_p10']:.1f} ({stats['contrast_ratio']:.1f}x)",
    ]
    if stats.get('lm_range') is not None:
        parts.append(f"lm range {stats['lm_range']:.1f} ({stats['lm_contrast_ratio']:.1f}x)")
    if stats.get('floor_lm_p05') is not None:
        parts.append(f"floor lm p05 {stats['floor_lm_p05']:.1f} (lm<4 {stats['floor_lm_dark_share'] * 100:.1f}%)")
    elif stats.get('floor_p05') is not None:
        parts.append(f"floor p05 {stats['floor_p05']:.1f} (dark<12 {stats['floor_dark_share'] * 100:.1f}%)")
    text = ', '.join(parts)
    if stats.get('flags'):
        text += f" [flags: {', '.join(stats['flags'])}]"
    return text


def add_render_arguments(parser):
    preset_choices = tuple(sorted((*RENDER_PRESETS, *RENDER_PRESET_ALIASES)))
    parser.add_argument('--preset', choices=preset_choices, default=None,
                        help='client lighting preset (default: auto; q2pro/q2 matches Q2PRO defaults, ezquake/q1 matches ezQuake)')
    parser.add_argument('--gamma', type=float, default=1,
                        help='post-process display gamma exponent, matching ezQuake gl_gamma (default: 1)')
    parser.add_argument('--contrast', type=float, default=1, help='contrast before gamma (default: 1)')
    parser.add_argument('--lightmode', type=int, choices=(0, 1, 2), default=1, help='ezQuake gl_lightmode; 1 and 2 are equivalent')
    parser.add_argument('--modulate', type=float, default=1, help='gl_modulate, 0.5 to 3 (default: 1)')
    parser.add_argument('--intensity', type=float, default=None,
                        help='Q2PRO surface intensity multiplier (default: 2 in q2pro preset, 1 in ezquake)')
    parser.add_argument('--near', type=float, default=2, help='near clipping distance in world units')
    parser.add_argument('--texdir', action='append', default=None,
                        help='extra texture search directory for Q2 PNGs (repeatable)')
    parser.add_argument('--no-lit', action='store_true', help='ignore companion RGB lighting (Q1 .lit)')
    parser.add_argument('--strict-cameras', action='store_true', help='fail instead of saving an unsafe camera')


def render_options(args):
    opts = {name: getattr(args, name) for name in ('gamma', 'contrast', 'lightmode', 'modulate', 'near')}
    if getattr(args, 'preset', None) is not None:
        opts['preset'] = args.preset
    if getattr(args, 'intensity', None) is not None:
        opts['intensity'] = args.intensity
    return opts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('bsp')
    parser.add_argument('out')
    for name in ('x', 'y', 'z', 'yaw', 'pitch'):
        parser.add_argument(name, type=float)
    parser.add_argument('fov', type=float, nargs='?', default=95)
    parser.add_argument('--width', type=int, default=960)
    parser.add_argument('--height', type=int, default=540)
    add_render_arguments(parser)
    args = parser.parse_args(argv)
    try:
        out_dir = Path(args.out).parent
        bsp = BSP(args.bsp, use_lit=not args.no_lit, tex_dirs=args.texdir, fallback_tex_dirs=[out_dir])
        opts = render_options(args)
        image, meta = render(bsp, (args.x, args.y, args.z), args.yaw, args.pitch, args.fov, args.width, args.height,
                             camera_check='error' if args.strict_cameras else 'warn', return_meta=True,
                             **opts)
        image.save(args.out)
        stats = brightness_stats(image, **meta)
    except (OSError, ValueError) as error:
        parser.exit(2, f'{error}\n')
    if bsp.is_q2:
        preset_name, preset_cfg = resolve_render_preset(bsp, args.preset)
        eff_intensity = preset_cfg['intensity'] if args.intensity is None else args.intensity
        print(f'{args.out}: {bsp.lighting}; preset={preset_name}, gamma={args.gamma:g}, '
              f'contrast={args.contrast:g}, modulate={args.modulate:g}, intensity={eff_intensity:g}; '
              f'{format_brightness_summary(stats)}')
    else:
        print(f'{args.out}: {bsp.lighting}; gamma={args.gamma:g}, contrast={args.contrast:g}, '
              f'lightmode={args.lightmode}; {format_brightness_summary(stats)}')


if __name__ == '__main__':
    main()
