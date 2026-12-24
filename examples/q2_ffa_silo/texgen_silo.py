"""Procedural 24-bit RGB Quake 2 textures for q2_ffa_silo ("Storage Silo").

Brutalist concrete & oxidized copper / terracotta subterranean cargo silo theme:
  silo    : dark cast-concrete panels, bolted floor grates, terracotta-red strips
  bay     : weathered olive-stone cargo walls, ribbed steel decks, copper-orange strips
  loft    : pale slate-blue control concrete, diamond-plate balconies, ice-blue strips
  conduit : mossy dark basalt undercroft, damp drainage grates, eerie green strips

Writes unquantized 24-bit RGB PNGs + `.wal_json` sidecars under `textures/q2_ffa_silo/`
(zero third-party or id Software assets).
Usage:
    python3 texgen_silo.py [textures/q2_ffa_silo]
"""
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get('QMAP_CORE') or os.path.join(_HERE, '..', '..', 'qmap'))
import q2tex  # noqa: E402
from texgen import HM, fbm  # noqa: E402

TEXSET = 'q2_ffa_silo'


def _shade(hm, base_rgb, hi_rgb=None, lo_rgb=None, seed=1, grain=0.06):
    h, w = hm.h, hm.w
    gx = np.roll(hm.H, -1, 1) - np.roll(hm.H, 1, 1)
    gy = np.roll(hm.H, -1, 0) - np.roll(hm.H, 1, 0)
    lit = np.clip(0.86 - 0.35 * gx - 0.55 * gy, 0.45, 1.35)
    n = 1.0 - grain + 2.0 * grain * fbm(h, w, seed, base=4, octaves=4)
    rgb = np.array(base_rgb, float)[None, None, :] * (lit * n)[..., None]
    if hi_rgb is not None:
        m = np.clip(hm.H, 0.0, 1.0)[..., None]
        rgb = rgb * (1.0 - 0.24 * m) + np.array(hi_rgb, float)[None, None, :] * (0.24 * m)
    if lo_rgb is not None:
        g = np.clip(-hm.H, 0.0, 1.0)[..., None]
        rgb = rgb * (1.0 - 0.45 * g) + np.array(lo_rgb, float)[None, None, :] * (0.45 * g)
    return np.clip(rgb, 0, 255)


def concrete_wall(base_rgb, hi_rgb, seed, *, patina_rgb=(74, 108, 92), patina=0.08):
    hm = HM(128, 128)
    for row in (0, 64):
        hm.plate(2, row + 2, 126, row + 62, 0.55, bevel=3)
    hm.groove(0, 62, 128, 66, 0.75)
    hm.groove(0, 0, 128, 2, 0.65)
    hm.groove(62, 0, 66, 64, 0.5)
    hm.groove(30, 64, 34, 128, 0.5)
    hm.groove(94, 64, 98, 128, 0.5)
    for rx in (12, 52, 76, 116):
        for ry in (16, 48, 80, 112):
            hm.groove(rx, ry, rx + 3, ry + 3, 0.6)  # tie-rod formwork holes
    rgb = _shade(hm, base_rgb, hi_rgb=hi_rgb, lo_rgb=(20, 22, 22), seed=seed, grain=0.09)
    pat = fbm(128, 128, seed + 41, base=3, octaves=4, sy=1, sx=2)
    mask = np.clip((pat - 0.55) * 3.0, 0.0, 1.0)[..., None]
    rgb = rgb * (1.0 - patina * mask) + np.array(patina_rgb, float) * (patina * mask)
    return np.clip(rgb, 0, 255)


def floor_slab(base_rgb, seam_rgb, seed):
    hm = HM(64, 64)
    hm.plate(2, 2, 30, 62, 0.5, bevel=2)
    hm.plate(34, 2, 62, 62, 0.5, bevel=2)
    hm.groove(0, 30, 64, 34, 0.6)
    return _shade(hm, base_rgb, lo_rgb=seam_rgb, seed=seed, grain=0.07)


def floor_grate(base_rgb, slot_rgb, seed):
    hm = HM(64, 64)
    hm.plate(2, 2, 62, 62, 0.6, bevel=2)
    for k in range(8, 60, 12):
        hm.groove(6, k, 58, k + 4, 0.9)
    hm.groove(30, 2, 34, 62, 0.55)
    return _shade(hm, base_rgb, lo_rgb=slot_rgb, seed=seed, grain=0.05)


def ceil_ribs(base_rgb, seed):
    hm = HM(64, 64)
    hm.plate(0, 0, 64, 64, 0.5, bevel=2)
    hm.groove(6, 6, 58, 58, 0.55)
    hm.plate(20, 6, 44, 58, 0.35, bevel=2)
    return _shade(hm, base_rgb, lo_rgb=(16, 18, 20), seed=seed, grain=0.06)


def light_strip(frame_rgb, glow_rgb, core_rgb):
    rgb = np.empty((16, 64, 3), float)
    rgb[:] = frame_rgb
    rgb[3:13, :] = glow_rgb
    rgb[5:11, :] = core_rgb
    for x in (0, 1, 2, 31, 32, 62, 63):
        rgb[2:14, x] = frame_rgb
    return rgb


def copper_trim(base_rgb, patina_rgb, seed):
    yy, xx = np.mgrid[0:16, 0:64]
    rgb = np.empty((16, 64, 3), float)
    rgb[:] = base_rgb
    bands = ((xx // 8) % 2) == 1
    rgb[3:13] = np.where(bands[3:13, :, None], np.array(patina_rgb, float), np.array(base_rgb, float) * 0.82)
    rgb[0:2] *= 0.65
    rgb[14:16] *= 0.65
    n = 0.94 + 0.12 * fbm(16, 64, seed, base=4, octaves=3)[..., None]
    return np.clip(rgb * n, 0, 255)


def crate_face(base_rgb, frame_rgb, seed):
    hm = HM(64, 64)
    hm.plate(0, 0, 64, 64, 0.8, bevel=3)
    hm.groove(8, 8, 56, 56, 0.65)
    hm.plate(12, 12, 52, 52, 0.35, bevel=2)
    for k in (24, 38):
        hm.groove(12, k, 52, k + 2, 0.5)
    return _shade(hm, base_rgb, hi_rgb=frame_rgb, lo_rgb=(26, 22, 18), seed=seed, grain=0.06)


def tele_mat(base_rgb, ring_rgb, core_rgb, seed):
    yy, xx = np.mgrid[0:64, 0:64]
    r = np.hypot(xx - 31.5, yy - 31.5)
    rgb = floor_slab(base_rgb, (20, 26, 28), seed)
    rgb[np.abs(r - 24.0) < 2.3] = ring_rgb
    rgb[np.abs(r - 13.0) < 1.8] = core_rgb
    rgb[(xx < 3) | (xx >= 61) | (yy < 3) | (yy >= 61)] = ring_rgb
    return np.clip(rgb, 0, 255)


def lamp_disc(frame_rgb, glow_rgb, core_rgb):
    rgb = np.empty((32, 32, 3), float)
    rgb[:] = frame_rgb
    yy, xx = np.mgrid[0:32, 0:32]
    r = np.hypot(xx - 15.5, yy - 15.5)
    rgb[r < 12] = glow_rgb
    rgb[r < 7] = core_rgb
    return rgb


def sky_overcast(seed):
    n1 = fbm(128, 128, seed, base=3, octaves=5)
    n2 = fbm(128, 128, seed + 23, base=5, octaves=4)
    lo = np.array([26, 36, 44], float)
    hi = np.array([78, 96, 102], float)
    glow = np.array([152, 122, 92], float)
    rgb = lo + (hi - lo) * n1[..., None] + (glow - hi) * np.clip(n2 - 0.50, 0, 1)[..., None] * 1.3
    return np.clip(rgb, 0, 255)


def main(outdir=None):
    if outdir is None:
        outdir = os.path.join(_HERE, 'textures', TEXSET)
    os.makedirs(outdir, exist_ok=True)
    names = []

    def put(name, img, preset='solid_wall', **kw):
        names.append(q2tex.save_q2(outdir, name, img, texset=TEXSET, preset=preset, **kw))

    # Central Silo (warm grey cast concrete + terracotta-red strips)
    put('silo_wall', concrete_wall((104, 100, 96), (132, 126, 120), 201, patina_rgb=(122, 68, 52), patina=0.10))
    put('silo_flr', floor_grate((86, 84, 82), (26, 24, 24), 202), preset='floor')
    put('silo_ceil', ceil_ribs((58, 56, 54), 203), preset='floor')
    put('silo_strp', light_strip((54, 46, 44), (226, 98, 66), (255, 186, 148)), preset='light', value=115)

    # Cargo Bays (weathered olive-concrete + copper-amber strips)
    put('bay_wall', concrete_wall((98, 104, 86), (126, 130, 108), 211, patina_rgb=(132, 86, 48), patina=0.12))
    put('bay_flr', floor_slab((96, 98, 88), (28, 30, 26), 212), preset='floor')
    put('bay_ceil', ceil_ribs((58, 62, 52), 213), preset='floor')
    put('bay_strp', light_strip((56, 54, 46), (232, 152, 64), (255, 220, 142)), preset='light', value=110)

    # Upper Control Lofts (pale slate-blue concrete + cool cyan-white strips)
    put('loft_wall', concrete_wall((102, 114, 128), (134, 148, 164), 221, patina_rgb=(76, 104, 118), patina=0.06))
    put('loft_flr', floor_slab((108, 116, 126), (28, 34, 42), 222), preset='floor')
    put('loft_ceil', ceil_ribs((62, 70, 78), 223), preset='floor')
    put('loft_strp', light_strip((52, 60, 70), (124, 198, 236), (218, 244, 255)), preset='light', value=115)

    # Conduit Undercroft (mossy dark basalt + acid-green strips)
    put('cond_wall', concrete_wall((72, 84, 78), (94, 110, 100), 231, patina_rgb=(64, 116, 72), patina=0.14))
    put('cond_flr', floor_grate((68, 78, 74), (20, 30, 24), 232), preset='floor')
    put('cond_ceil', ceil_ribs((46, 54, 50), 233), preset='floor')
    put('cond_strp', light_strip((42, 52, 46), (92, 212, 114), (192, 252, 198)), preset='light', value=115)

    # Shared structural & functional textures
    put('base_iron', concrete_wall((56, 58, 58), (74, 76, 76), 241, patina=0.05))
    put('cop_trim', copper_trim((118, 84, 58), (82, 124, 108), 242))
    put('step_tread', floor_slab((122, 118, 110), (34, 34, 32), 243), preset='floor')
    put('step_riser', floor_slab((78, 78, 76), (26, 26, 26), 244)[:16, :], preset='solid_wall')
    put('col_conc', concrete_wall((114, 112, 106), (144, 140, 132), 245, patina=0.06))
    put('col_cap', copper_trim((92, 88, 80), (142, 108, 74), 246))
    put('crate_side', crate_face((128, 98, 60), (164, 126, 78), 247))
    put('crate_top', crate_face((136, 108, 70), (170, 136, 88), 248), preset='floor')
    put('stand_top', tele_mat((108, 98, 90), (218, 120, 72), (248, 194, 134), 249), preset='floor')
    put('pad_mat', tele_mat((58, 76, 68), (94, 214, 128), (192, 250, 206), 250), preset='floor')
    put('lamp_box', floor_slab((56, 58, 58), (22, 22, 22), 251))
    put('lamp_glow', lamp_disc((56, 58, 58), (236, 180, 108), (255, 236, 186)), preset='light', value=280)
    put('sky_silo', sky_overcast(252), preset='sky')
    put('bk_clip', floor_slab((156, 64, 124), (96, 36, 76), 253), preset='player_clip')

    print(f'{len(names)} Q2 textures written to {outdir}')
    return names


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None)
