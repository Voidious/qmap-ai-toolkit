"""Procedural 24-bit RGB Quake 2 textures for q2_duel_turbine ("Turbine Hall").

Industrial Strogg turbine & coolant relay theme:
  hub / turbine : brushed gunmetal steel plates, dark cast-iron floor grating, warm amber strips
  west / boiler : riveted ochre-bronze industrial bulkhead, diamond-plate deck
  sump / coolant: weathered slate-teal sump concrete, recessed damp drain floor, cyan strips
  south / gen   : dark olive-iron generator walls, ribbed floor plates
  upper / deck  : titanium-grey upper rail deck with hazard-yellow edging & cool-white strips
  east / shaft  : corrugated dark iron shaft walls, industrial truss girders

Writes unquantized 24-bit RGB PNGs + `.wal_json` sidecars under `textures/q2_duel_turbine/`
(zero third-party or id Software assets).
Usage:
    python3 texgen_turbine.py [textures/q2_duel_turbine]
"""
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get('QMAP_CORE') or os.path.join(_HERE, '..', '..', 'qmap'))
import q2tex  # noqa: E402
from texgen import HM, fbm  # noqa: E402

TEXSET = 'q2_duel_turbine'


def _shade(hm, base_rgb, hi_rgb=None, lo_rgb=None, seed=1, grain=0.05):
    h, w = hm.h, hm.w
    gx = np.roll(hm.H, -1, 1) - np.roll(hm.H, 1, 1)
    gy = np.roll(hm.H, -1, 0) - np.roll(hm.H, 1, 0)
    lit = np.clip(0.85 - 0.35 * gx - 0.55 * gy, 0.45, 1.35)
    n = 1.0 - grain + 2.0 * grain * fbm(h, w, seed, base=4, octaves=4)
    rgb = np.array(base_rgb, float)[None, None, :] * (lit * n)[..., None]
    if hi_rgb is not None:
        mask = np.clip(hm.H, 0.0, 1.0)[..., None]
        rgb = rgb * (1.0 - 0.25 * mask) + np.array(hi_rgb, float)[None, None, :] * (0.25 * mask)
    if lo_rgb is not None:
        gro = np.clip(-hm.H, 0.0, 1.0)[..., None]
        rgb = rgb * (1.0 - 0.45 * gro) + np.array(lo_rgb, float)[None, None, :] * (0.45 * gro)
    return np.clip(rgb, 0, 255)


def wall_plates(base_rgb, accent_rgb, seed, *, rivet=True, rust=0.08):
    hm = HM(128, 128)
    hm.plate(2, 2, 126, 62, 0.7, bevel=3)
    hm.plate(2, 66, 62, 126, 0.7, bevel=3)
    hm.plate(66, 66, 126, 126, 0.7, bevel=3)
    hm.groove(0, 62, 128, 66, 0.8)
    hm.groove(0, 0, 128, 2, 0.7)
    hm.groove(62, 64, 66, 128, 0.7)
    if rivet:
        for rx in (8, 56, 72, 120):
            for ry in (8, 56, 72, 120):
                hm.dome(rx, ry, 2.3, 0.5)
    rgb = _shade(hm, base_rgb, hi_rgb=accent_rgb, lo_rgb=(18, 20, 22), seed=seed, grain=0.07)
    # subtle industrial patina streak
    pat = fbm(128, 128, seed + 50, base=4, octaves=4, sy=1, sx=2)
    mask = np.clip((pat - 0.56) * 3.0, 0.0, 1.0)[..., None]
    rgb = rgb * (1.0 - rust * mask) + np.array([115, 62, 34], float) * (rust * mask)
    return np.clip(rgb, 0, 255)


def floor_grate(base_rgb, slot_rgb, seed):
    hm = HM(64, 64)
    hm.plate(2, 2, 62, 62, 0.6, bevel=2)
    for k in range(8, 60, 12):
        hm.groove(6, k, 58, k + 4, 0.9)
    hm.groove(30, 2, 34, 62, 0.5)
    rgb = _shade(hm, base_rgb, lo_rgb=slot_rgb, seed=seed, grain=0.05)
    return rgb


def floor_diamond(base_rgb, seed):
    yy, xx = np.mgrid[0:64, 0:64]
    hm = HM(64, 64)
    hm.plate(1, 1, 63, 63, 0.4, bevel=2)
    u = (xx + yy) % 16
    v = (xx - yy) % 16
    bump = ((np.abs(u - 8) < 2) & (np.abs(v - 8) < 5)) | ((np.abs(v - 8) < 2) & (np.abs(u - 8) < 5))
    hm.H += np.where(bump, 0.35, 0.0)
    return _shade(hm, base_rgb, lo_rgb=(20, 22, 24), seed=seed, grain=0.06)


def ceil_coffer(base_rgb, seed):
    hm = HM(64, 64)
    hm.plate(0, 0, 64, 64, 0.6, bevel=3)
    hm.groove(8, 8, 56, 56, 0.5)
    hm.plate(16, 16, 48, 48, 0.25, bevel=2)
    return _shade(hm, base_rgb, lo_rgb=(14, 16, 20), seed=seed, grain=0.05)


def light_strip(frame_rgb, glow_rgb, core_rgb):
    rgb = np.empty((16, 64, 3), float)
    rgb[:] = frame_rgb
    rgb[3:13, :] = glow_rgb
    rgb[5:11, :] = core_rgb
    for x in (0, 1, 2, 31, 32, 62, 63):
        rgb[2:14, x] = frame_rgb
    return rgb


def trim_hazard(base_rgb, stripe_rgb, seed):
    yy, xx = np.mgrid[0:16, 0:64]
    rgb = np.empty((16, 64, 3), float)
    rgb[:] = base_rgb
    diag = ((xx + yy) % 16) < 7
    rgb[3:13] = np.where(diag[3:13, :, None], np.array(stripe_rgb, float), np.array(base_rgb, float) * 0.72)
    rgb[0:2] *= 0.65
    rgb[14:16] *= 0.65
    n = 0.94 + 0.12 * fbm(16, 64, seed, base=4, octaves=3)[..., None]
    return np.clip(rgb * n, 0, 255)


def pillar_steel(base_rgb, band_rgb, seed):
    hm = HM(128, 64)
    hm.plate(2, 2, 62, 126, 0.7, bevel=3)
    for x in (14, 30, 46):
        hm.groove(x, 4, x + 3, 124, 0.5)
    hm.plate(0, 56, 64, 72, 0.9, bevel=2)
    rgb = _shade(hm, base_rgb, hi_rgb=band_rgb, lo_rgb=(18, 20, 22), seed=seed, grain=0.05)
    return rgb


def tele_pad_mat(base_rgb, ring_rgb, core_rgb, seed):
    yy, xx = np.mgrid[0:64, 0:64]
    r = np.hypot(xx - 31.5, yy - 31.5)
    rgb = floor_diamond(base_rgb, seed)
    rgb[np.abs(r - 24.0) < 2.2] = ring_rgb
    rgb[np.abs(r - 14.0) < 1.8] = core_rgb
    rgb[(xx < 3) | (xx >= 61) | (yy < 3) | (yy >= 61)] = ring_rgb
    return np.clip(rgb, 0, 255)


def lamp_panel(frame_rgb, glow_rgb, core_rgb):
    rgb = np.empty((32, 32, 3), float)
    rgb[:] = frame_rgb
    yy, xx = np.mgrid[0:32, 0:32]
    r = np.hypot(xx - 15.5, yy - 15.5)
    rgb[r < 12] = glow_rgb
    rgb[r < 7] = core_rgb
    return rgb


def sky_industrial(seed):
    h, w = 128, 128
    n1 = fbm(h, w, seed, base=3, octaves=5)
    n2 = fbm(h, w, seed + 17, base=6, octaves=4)
    lo = np.array([28, 34, 48], float)
    hi = np.array([96, 82, 74], float)
    glow = np.array([156, 114, 78], float)
    rgb = lo + (hi - lo) * n1[..., None] + (glow - hi) * np.clip(n2 - 0.45, 0, 1)[..., None] * 1.4
    return np.clip(rgb, 0, 255)


def water_coolant(seed):
    """Seamless 64x64 industrial coolant water with layered ripples and cyan caustics."""
    a = fbm(64, 64, seed, base=3, octaves=4)
    b = fbm(64, 64, seed + 11, base=6, octaves=3)
    caustic = (
        np.exp(-((np.abs(a - 0.5) * 9.0) ** 2)) * 0.55
        + np.exp(-((np.abs(b - 0.5) * 8.0) ** 2)) * 0.45
    )
    base = np.clip(0.62 * a + 0.38 * b, 0.0, 1.0)
    deep = np.array([14.0, 44.0, 62.0])
    mid = np.array([34.0, 96.0, 118.0])
    foam = np.array([118.0, 206.0, 224.0])
    rgb = deep + (mid - deep) * base[..., None] + (foam - mid) * np.clip(caustic * 0.55, 0.0, 1.0)[..., None]
    return np.clip(rgb, 0, 255)


def main(outdir=None):
    if outdir is None:
        outdir = os.path.join(_HERE, 'textures', TEXSET)
    os.makedirs(outdir, exist_ok=True)
    names = []

    def put(name, img, preset='solid_wall', **kw):
        names.append(q2tex.save_q2(outdir, name, img, texset=TEXSET, preset=preset, **kw))

    # Hub / Turbine (gunmetal steel + amber strips)
    put('turb_wall', wall_plates((96, 102, 110), (124, 130, 138), 101))
    put('turb_flr', floor_grate((88, 92, 96), (26, 28, 32), 102), preset='floor')
    put('turb_ceil', ceil_coffer((56, 60, 66), 103), preset='floor')
    put('turb_strp', light_strip((54, 56, 60), (225, 148, 66), (252, 214, 134)), preset='light', value=110)

    # West / Boiler (ochre-bronze bulkhead + warm steel floor)
    put('boil_wall', wall_plates((124, 94, 68), (154, 120, 86), 111, rust=0.14))
    put('boil_flr', floor_diamond((106, 92, 76), 112), preset='floor')
    put('boil_ceil', ceil_coffer((68, 56, 48), 113), preset='floor')
    put('boil_strp', light_strip((62, 52, 44), (235, 134, 56), (255, 206, 124)), preset='light', value=110)

    # Sump / Coolant (slate-teal concrete + cyan strips)
    put('sump_wall', wall_plates((72, 98, 108), (94, 126, 136), 121, rivet=False, rust=0.04))
    put('sump_flr', floor_grate((66, 86, 94), (20, 34, 40), 122), preset='floor')
    put('sump_ceil', ceil_coffer((46, 60, 66), 123), preset='floor')
    put('sump_strp', light_strip((44, 58, 64), (72, 186, 208), (168, 240, 250)), preset='light', value=110)

    # South / Generator (olive-iron + industrial tile)
    put('gen_wall', wall_plates((92, 98, 82), (118, 124, 102), 131))
    put('gen_flr', floor_diamond((94, 96, 86), 132), preset='floor')
    put('gen_ceil', ceil_coffer((54, 58, 50), 133), preset='floor')
    put('gen_strp', light_strip((52, 56, 48), (208, 176, 78), (248, 228, 146)), preset='light', value=110)

    # Upper / Rail Deck & Catwalks (titanium grey + cool-white strips)
    put('deck_wall', wall_plates((118, 122, 128), (146, 150, 158), 141, rust=0.03))
    put('deck_flr', floor_diamond((114, 118, 122), 142), preset='floor')
    put('deck_ceil', ceil_coffer((66, 70, 76), 143), preset='floor')
    put('deck_strp', light_strip((58, 62, 68), (166, 204, 232), (230, 244, 255)), preset='light', value=115)

    # East / Reactor Shaft (charcoal-iron + copper accents)
    put('shft_wall', wall_plates((84, 86, 94), (116, 96, 78), 151, rust=0.10))
    put('shft_flr', floor_grate((84, 84, 88), (24, 24, 28), 152), preset='floor')
    put('shft_ceil', ceil_coffer((52, 54, 60), 153), preset='floor')
    put('shft_strp', light_strip((50, 52, 56), (222, 124, 64), (255, 198, 134)), preset='light', value=115)

    # Shared architectural & functional materials (zero bk_* names)
    put('iron_base', wall_plates((58, 60, 64), (74, 76, 82), 161, rivet=False, rust=0.06))
    put('haz_trim', trim_hazard((74, 76, 78), (196, 152, 46), 162))
    put('step_tread', floor_diamond((126, 122, 114), 163), preset='floor')
    put('step_riser', floor_diamond((76, 78, 82), 164)[:16, :], preset='solid_wall')
    put('col_steel', pillar_steel((108, 110, 116), (142, 136, 124), 165))
    put('col_cap', trim_hazard((84, 86, 90), (134, 116, 82), 166))
    put('crate_side', wall_plates((118, 96, 62), (148, 124, 82), 167))
    put('crate_top', floor_diamond((126, 106, 72), 168), preset='floor')
    put('stand_top', tele_pad_mat((108, 106, 104), (196, 158, 64), (232, 206, 120), 169), preset='floor')
    put('pad_mat', tele_pad_mat((62, 74, 88), (94, 194, 214), (176, 238, 250), 170), preset='floor')
    put('lamp_box', floor_diamond((56, 58, 62), 171))
    put('lamp_glow', lamp_panel((56, 58, 62), (232, 174, 96), (254, 232, 174)), preset='light', value=280)
    put('sky_dusk', sky_industrial(172), preset='sky')
    put('cool_water', water_coolant(173), preset='water')
    put('bk_clip', floor_diamond((156, 64, 124), 174), preset='player_clip')

    print(f'{len(names)} Q2 textures written to {outdir}')
    return names


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None)
