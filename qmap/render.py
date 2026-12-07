"""Tiny BSP29/BSP2/BSP2rmq preview renderer: textures + compiled lightmaps, z-buffered.
Usage: python3 render.py map.bsp out.png x y z yaw pitch [fov]
Companion QLIT RGB lighting is loaded automatically. See RENDERING.md for client settings."""
import argparse
import os
import math
from pathlib import Path
import re
import struct
import sys
import warnings

import numpy as np
from PIL import Image

PAL = np.frombuffer(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'quake_palette.lmp'), 'rb').read(), np.uint8).reshape(256, 3).astype(np.float32)


BSP2_MAGIC = b'BSP2'
BSP2RMQ_MAGIC = b'2PSB'


class BSP:
    def __init__(self, path, *, use_lit=True):
        self.path = Path(path)
        b = self.path.read_bytes()
        magic = b[:4]
        ver, = struct.unpack_from('<i', b, 0)
        if ver == 29:
            self.bsp_format = 'bsp29'
            edge_fmt, edge_sz = '<HH', 4
            face_fmt, face_sz = '<hhihh4Bi', 20
            node_fmt, node_sz = '<i2h', 24
            leaf_sz = 28
        elif magic in (BSP2_MAGIC, BSP2RMQ_MAGIC):
            self.bsp_format = 'bsp2' if magic == BSP2_MAGIC else 'bsp2rmq'
            edge_fmt, edge_sz = '<II', 8
            face_fmt, face_sz = '<5i4Bi', 28
            node_fmt, node_sz = '<i2i', 44 if magic == BSP2_MAGIC else 32
            leaf_sz = 44 if magic == BSP2_MAGIC else 32
        else:
            raise AssertionError(f'{path}: BSP version {ver} ({magic!r}), only BSP29/BSP2/BSP2rmq supported')
        L = [struct.unpack_from('<ii', b, 4 + 8 * i) for i in range(15)]
        lump = lambda i: b[L[i][0]:L[i][0] + L[i][1]]
        pl = lump(1)
        self.planes = [struct.unpack_from('<4fi', pl, i) for i in range(0, len(pl), 20)]
        vx = lump(3)
        self.verts = np.array([struct.unpack_from('<3f', vx, i) for i in range(0, len(vx), 12)], np.float64)
        ti = lump(6)
        self.texinfo = [struct.unpack_from('<8fii', ti, i) for i in range(0, len(ti), 40)]
        ed = lump(12)
        self.edges = [struct.unpack_from(edge_fmt, ed, i) for i in range(0, len(ed), edge_sz)]
        se = lump(13)
        self.surfedges = struct.unpack('<%di' % (len(se) // 4), se)
        fc = lump(7)
        self.faces = [struct.unpack_from(face_fmt, fc, i) for i in range(0, len(fc), face_sz)]
        self.light = np.frombuffer(lump(8), np.uint8)
        self.light_rgb = load_lit(self.path.with_suffix('.lit'), len(self.light)) if use_lit and len(self.light) else None
        self.lighting = 'RGB .lit' if self.light_rgb is not None else 'BSP monochrome'
        nd, lf, md = lump(5), lump(10), lump(14)
        self.nodes = [struct.unpack_from(node_fmt, nd, offset)
                      for offset in range(0, len(nd), node_sz)]
        self.leaves = [struct.unpack_from('<i', lf, offset)[0]
                       for offset in range(0, len(lf), leaf_sz)]
        self.models = [struct.unpack_from('<9f7i', md, offset)
                       for offset in range(0, len(md), 64)]
        mt = lump(2)
        n, = struct.unpack_from('<i', mt, 0)
        offs = struct.unpack_from('<%di' % n, mt, 4)
        self.tex = []
        for o in offs:
            if o < 0:
                self.tex.append(None)
                continue
            name, w, h, o0, *_ = struct.unpack_from('<16sII4I', mt, o)
            name = name.split(b'\0')[0].decode()
            if w == 0 or o0 == 0:
                self.tex.append((name, None))
                continue
            data = np.frombuffer(mt[o + o0:o + o0 + w * h], np.uint8).reshape(h, w)
            self.tex.append((name, data))
        # v3.3: trigger brushes (teleports, pushes) are invisible in game - don't draw them
        ents = lump(0).decode('latin1')
        self.hidden = set()
        self.hidden_models = set()
        for blk in re.findall(r'\{([^}]*)\}', ents):
            kv = dict(re.findall(r'"([^"]*)"\s*"([^"]*)"', blk))
            m = kv.get('model', '')
            if kv.get('classname', '').startswith('trigger') and m.startswith('*'):
                ff, nf = struct.unpack_from('<ii', md, int(m[1:]) * 64 + 56)
                self.hidden.update(range(ff, ff + nf))
                self.hidden_models.add(int(m[1:]))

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
            if contents in (-2, -6):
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
           lightmode=1, modulate=1, near=2, camera_check='warn', return_meta=False):
    validate_camera(cam, yaw, pitch, fov, W, H, near)
    if not np.isfinite([gamma, contrast, modulate]).all() or gamma <= 0 or contrast <= 0 or not 0.5 <= modulate <= 3:
        raise ValueError('require positive finite gamma/contrast and 0.5 <= modulate <= 3')
    if camera_check not in ('warn', 'error', 'off'):
        raise ValueError('camera_check must be warn, error, or off')
    if camera_check != 'off':
        report_camera(check_camera(bsp, cam, yaw, pitch, fov, W, H, near), str(bsp.path), camera_check == 'error')
    samples = light_samples(bsp, lightmode)
    palette = np.floor(np.minimum(PAL * (4 / 3 if lightmode else 1), 255))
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
        sgn = None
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
        liquid = name.startswith('*')
        sky = name.lower().startswith('sky')
        if tex is None:
            col = np.full(S.shape + (3,), 128.0)
            idxs = np.zeros(S.shape, np.uint8)
        else:
            h, w = tex.shape
            texture_s, texture_t = liquid_uv(P, vs, w, h) if liquid else (S, T)
            idxs = tex[np.floor(texture_t).astype(int) % h, np.floor(texture_s).astype(int) % w]
            col = PAL[idxs] if liquid or sky else palette[idxs]
        if sky:
            shade = np.ones(S.shape + (3,))
        elif lofs >= 0 and s0 != 255:
            ps = poly @ sv + vs[3]
            pt = poly @ tv + vs[7]
            ms, mt_ = math.floor(ps.min() / 16), math.floor(pt.min() / 16)
            lw = math.ceil(ps.max() / 16) - ms + 1
            lh = math.ceil(pt.max() / 16) - mt_ + 1
            lm = build_lightmap(samples, lofs, lw, lh, (s0, s1, s2, s3), lightmode, modulate)
            u = np.clip(S / 16 - ms, 0, lw - 1)
            v = np.clip(T / 16 - mt_, 0, lh - 1)
            u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
            u1, v1 = np.minimum(u0 + 1, lw - 1), np.minimum(v0 + 1, lh - 1)
            fu, fv = (u - u0)[..., None], (v - v0)[..., None]
            l = (lm[v0, u0] * (1 - fu) * (1 - fv) + lm[v0, u1] * fu * (1 - fv) +
                 lm[v1, u0] * (1 - fu) * fv + lm[v1, u1] * fu * fv)
            shade = l
        else:
            shade = np.full(S.shape + (3,), 1.0 if liquid or not len(bsp.light) else 0.0)
        out = col * shade
        if not liquid:
            out = np.where((idxs >= 224)[..., None], PAL[idxs], out)
        out = np.clip(out, 0, 255)
        sub = img[y0:y1, x0:x1]
        sub[ok] = out[ok]
        zb[ok] = t[ok]
        if return_meta:
            shade_lum = (shade[..., 0] * 0.299 + shade[..., 1] * 0.587 + shade[..., 2] * 0.114) * 255.0
            if not liquid:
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
    parser.add_argument('--gamma', type=float, default=1, help='ezQuake gl_gamma exponent (default: 1)')
    parser.add_argument('--contrast', type=float, default=1, help='contrast before gamma (default: 1)')
    parser.add_argument('--lightmode', type=int, choices=(0, 1, 2), default=1, help='ezQuake gl_lightmode; 1 and 2 are equivalent')
    parser.add_argument('--modulate', type=float, default=1, help='ezQuake gl_modulate, 0.5 to 3')
    parser.add_argument('--near', type=float, default=2, help='near clipping distance in world units')
    parser.add_argument('--no-lit', action='store_true', help='ignore companion RGB lighting')
    parser.add_argument('--strict-cameras', action='store_true', help='fail instead of saving an unsafe camera')


def render_options(args):
    return {name: getattr(args, name) for name in ('gamma', 'contrast', 'lightmode', 'modulate', 'near')}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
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
        bsp = BSP(args.bsp, use_lit=not args.no_lit)
        image, meta = render(bsp, (args.x, args.y, args.z), args.yaw, args.pitch, args.fov, args.width, args.height,
                             camera_check='error' if args.strict_cameras else 'warn', return_meta=True,
                             **render_options(args))
        image.save(args.out)
        stats = brightness_stats(image, **meta)
    except (OSError, ValueError) as error:
        parser.exit(2, f'{error}\n')
    print(f'{args.out}: {bsp.lighting}; gamma={args.gamma:g}, contrast={args.contrast:g}, '
          f'lightmode={args.lightmode}; {format_brightness_summary(stats)}')


if __name__ == '__main__':
    main()
