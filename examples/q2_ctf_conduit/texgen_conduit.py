"""Procedural 24-bit RGB Quake 2 textures for q2_ctf_conduit ("Power Conduit").

Mirror-symmetric high-voltage industrial refinery CTF theme:
  blue  : cobalt-steel base panels, deep navy tiled deck, ice-blue strips
  red   : crimson-iron base panels, dark burgundy tiled deck, amber-red strips
  mid   : graphite basalt central conduit hall, brass-riveted grates, gold strips
  north : pale titanium high overpass lane, diamond-plate deck, warm-white strips
  south : dark slate-indigo undercroft conduit, wet grate floor, cyan-teal strips

Writes unquantized 24-bit RGB PNGs + `.wal_json` sidecars under `textures/q2_ctf_conduit/`
(zero third-party or id Software assets).
Usage:
    python3 texgen_conduit.py [textures/q2_ctf_conduit]
"""
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get('QMAP_CORE') or os.path.join(_HERE, '..', '..', 'qmap'))
import q2tex  # noqa: E402
from texgen import HM, fbm  # noqa: E402

TEXSET = 'q2_ctf_conduit'


def _shade(hm, base_rgb, hi_rgb=None, lo_rgb=None, seed=1, grain=0.06):
    h, w = hm.h, hm.w
    gx = np.roll(hm.H, -1, 1) - np.roll(hm.H, 1, 1)
    gy = np.roll(hm.H, -1, 0) - np.roll(hm.H, 1, 0)
    lit = np.clip(0.86 - 0.35 * gx - 0.55 * gy, 0.45, 1.35)
    n = 1.0 - grain + 2.0 * grain * fbm(h, w, seed, base=4, octaves=4)
    rgb = np.array(base_rgb, float)[None, None, :] * (lit * n)[..., None]
    if hi_rgb is not None:
        m = np.clip(hm.H, 0.0, 1.0)[..., None]
        rgb = rgb * (1.0 - 0.25 * m) + np.array(hi_rgb, float)[None, None, :] * (0.25 * m)
    if lo_rgb is not None:
        g = np.clip(-hm.H, 0.0, 1.0)[..., None]
        rgb = rgb * (1.0 - 0.45 * g) + np.array(lo_rgb, float)[None, None, :] * (0.45 * g)
    return np.clip(rgb, 0, 255)


def team_wall(base_rgb, accent_rgb, stripe_rgb, seed):
    hm = HM(128, 128)
    hm.plate(2, 2, 126, 46, 0.65, bevel=3)
    hm.plate(2, 50, 62, 126, 0.65, bevel=3)
    hm.plate(66, 50, 126, 126, 0.65, bevel=3)
    hm.groove(0, 46, 128, 50, 0.8)
    hm.groove(62, 50, 66, 128, 0.65)
    for rx in (8, 56, 72, 120):
        hm.dome(rx, 10, 2.2, 0.5)
        hm.dome(rx, 58, 2.2, 0.5)
    rgb = _shade(hm, base_rgb, hi_rgb=accent_rgb, lo_rgb=(16, 18, 22), seed=seed, grain=0.07)
    # bold horizontal team/zone identification band across upper course
    rgb[34:42, 4:124] = np.clip(
        rgb[34:42, 4:124] * 0.35 + np.array(stripe_rgb, float) * 0.65, 0, 255
    )
    return np.clip(rgb, 0, 255)


def floor_tile(base_rgb, accent_rgb, seed):
    hm = HM(64, 64)
    hm.plate(2, 2, 30, 30, 0.5, bevel=2)
    hm.plate(34, 2, 62, 30, 0.5, bevel=2)
    hm.plate(2, 34, 30, 62, 0.5, bevel=2)
    hm.plate(34, 34, 62, 62, 0.5, bevel=2)
    return _shade(hm, base_rgb, hi_rgb=accent_rgb, lo_rgb=(18, 20, 24), seed=seed, grain=0.06)


def floor_grate(base_rgb, slot_rgb, seed):
    hm = HM(64, 64)
    hm.plate(2, 2, 62, 62, 0.6, bevel=2)
    for k in range(8, 60, 12):
        hm.groove(6, k, 58, k + 4, 0.9)
    hm.groove(30, 2, 34, 62, 0.5)
    return _shade(hm, base_rgb, lo_rgb=slot_rgb, seed=seed, grain=0.05)


def ceil_grid(base_rgb, seed):
    hm = HM(64, 64)
    hm.plate(0, 0, 64, 64, 0.55, bevel=2)
    hm.groove(8, 8, 56, 56, 0.55)
    hm.plate(18, 18, 46, 46, 0.3, bevel=2)
    return _shade(hm, base_rgb, lo_rgb=(14, 16, 20), seed=seed, grain=0.05)


def light_strip(frame_rgb, glow_rgb, core_rgb):
    rgb = np.empty((16, 64, 3), float)
    rgb[:] = frame_rgb
    rgb[3:13, :] = glow_rgb
    rgb[5:11, :] = core_rgb
    for x in (0, 1, 2, 31, 32, 62, 63):
        rgb[2:14, x] = frame_rgb
    return rgb


def brass_trim(base_rgb, band_rgb, seed):
    yy, xx = np.mgrid[0:16, 0:64]
    rgb = np.empty((16, 64, 3), float)
    rgb[:] = base_rgb
    rgb[3:13] = np.where((((xx // 16) % 2) == 0)[3:13, :, None], np.array(band_rgb, float), np.array(base_rgb, float) * 0.85)
    rgb[0:2] *= 0.6
    rgb[14:16] *= 0.6
    n = 0.94 + 0.12 * fbm(16, 64, seed, base=4, octaves=3)[..., None]
    return np.clip(rgb * n, 0, 255)


def emblem_pad(base_rgb, ring_rgb, core_rgb, seed):
    yy, xx = np.mgrid[0:64, 0:64]
    r = np.hypot(xx - 31.5, yy - 31.5)
    rgb = floor_tile(base_rgb, ring_rgb, seed)
    rgb[np.abs(r - 24.0) < 2.4] = ring_rgb
    rgb[np.abs(r - 12.0) < 2.0] = core_rgb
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


def sky_night(seed):
    n1 = fbm(128, 128, seed, base=3, octaves=5)
    lo = np.array([18, 22, 38], float)
    hi = np.array([56, 66, 98], float)
    return np.clip(lo + (hi - lo) * n1[..., None], 0, 255)


def main(outdir=None):
    if outdir is None:
        outdir = os.path.join(_HERE, 'textures', TEXSET)
    os.makedirs(outdir, exist_ok=True)
    names = []

    def put(name, img, preset='solid_wall', **kw):
        names.append(q2tex.save_q2(outdir, name, img, texset=TEXSET, preset=preset, **kw))

    # Blue Base (cobalt-steel + bright ice-blue strips)
    put('blue_wall', team_wall((68, 88, 124), (96, 122, 168), (58, 142, 232), 301))
    put('blue_flr', floor_tile((66, 82, 108), (88, 112, 146), 302), preset='floor')
    put('blue_ceil', ceil_grid((42, 54, 74), 303), preset='floor')
    put('blue_strp', light_strip((38, 50, 70), (74, 168, 248), (186, 232, 255)), preset='light', value=120)

    # Red Base (crimson-iron + bright amber-red strips)
    put('red_wall', team_wall((124, 68, 66), (164, 94, 88), (226, 76, 62), 311))
    put('red_flr', floor_tile((104, 68, 66), (138, 92, 86), 312), preset='floor')
    put('red_ceil', ceil_grid((68, 42, 42), 313), preset='floor')
    put('red_strp', light_strip((66, 38, 38), (242, 92, 68), (255, 198, 164)), preset='light', value=120)

    # Neutral Mid Conduit Atrium (graphite basalt + warm gold strips)
    put('mid_wall', team_wall((86, 88, 92), (114, 112, 106), (196, 156, 68), 321))
    put('mid_flr', floor_grate((84, 84, 86), (24, 24, 28), 322), preset='floor')
    put('mid_ceil', ceil_grid((52, 54, 58), 323), preset='floor')
    put('mid_strp', light_strip((50, 48, 44), (232, 174, 68), (255, 232, 156)), preset='light', value=120)

    # North High Overpass Lane (pale titanium + warm-white strips)
    put('nrth_wall', team_wall((114, 118, 122), (144, 148, 152), (176, 186, 196), 331))
    put('nrth_flr', floor_tile((110, 114, 118), (134, 138, 144), 332), preset='floor')
    put('nrth_ceil', ceil_grid((64, 68, 72), 333), preset='floor')
    put('nrth_strp', light_strip((56, 60, 64), (218, 226, 238), (250, 252, 255)), preset='light', value=115)

    # South Low Undercroft Conduit (dark slate-teal + cyan strips)
    put('sth_wall', team_wall((68, 86, 92), (92, 114, 122), (72, 176, 188), 341))
    put('sth_flr', floor_grate((66, 80, 86), (18, 28, 34), 342), preset='floor')
    put('sth_ceil', ceil_grid((44, 56, 60), 343), preset='floor')
    put('sth_strp', light_strip((42, 54, 58), (74, 202, 214), (182, 246, 252)), preset='light', value=115)

    # Shared architectural & functional materials
    put('base_dark', floor_tile((54, 56, 60), (70, 72, 78), 351))
    put('gold_trim', brass_trim((106, 94, 68), (186, 154, 78), 352))
    put('step_tread', floor_tile((118, 116, 112), (142, 140, 134), 353), preset='floor')
    put('step_riser', floor_tile((76, 76, 80), (94, 94, 98), 354)[:16, :], preset='solid_wall')
    put('col_metal', team_wall((98, 100, 106), (128, 130, 136), (168, 144, 88), 355))
    put('col_cap', brass_trim((82, 82, 86), (156, 132, 76), 356))
    put('perch_top', floor_grate((138, 114, 72), (38, 32, 22), 357), preset='floor')
    put('blue_stand', emblem_pad((58, 88, 138), (94, 182, 252), (206, 240, 255), 358), preset='floor')
    put('red_stand', emblem_pad((138, 58, 58), (252, 104, 82), (255, 216, 194), 359), preset='floor')
    put('mid_stand', emblem_pad((96, 88, 70), (226, 178, 72), (255, 238, 170), 360), preset='floor')
    put('pad_mat', emblem_pad((58, 76, 86), (92, 204, 216), (188, 246, 252), 361), preset='floor')
    put('lamp_box', floor_tile((56, 58, 62), (72, 74, 78), 362))
    put('lamp_glow', lamp_disc((56, 58, 62), (232, 186, 112), (255, 238, 190)), preset='light', value=280)
    put('sky_night', sky_night(363), preset='sky')
    put('bk_clip', floor_tile((156, 64, 124), (196, 92, 156), 364), preset='player_clip')

    print(f'{len(names)} Q2 textures written to {outdir}')
    return names


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None)
