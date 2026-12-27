"""Blockout textures for layout builds (qmap-ai-toolkit): plain, readable, deliberately ugly-neutral,
so a layout is judged as a layout and no earlier map's look leaks into a new one.

  bk_z0..z7_{wall,flr,ceil,strp}  eight zone colours. Walls carry height marks (thin line every 32,
                                  strong every 128, joints every 64), floors a 64 checker with a 16
                                  grid - so heights and distances can be read off a screenshot.
  bk_base, bk_door, bk_trim, bk_tread, bk_riser, bk_pillar, bk_pbase, bk_pcap, bk_perch, bk_crate,
  bk_cratetop, bk_stand, bk_pad, bk_lampbox, bk_light, bk_wlamp, bk_panel, sky_bk,
  *water_bk, *lava_bk, *bk_tele, bk_telemat (Q2 mode replaces '*' liquids with water_bk /
  lava_bk / slime_bk / bk_tele, adds bk_mist, bk_clip, and animated bk_pulse_0..1).
Q1 mode quantizes to the Quake palette (LibreQuake's, BSD-3) and writes wad_args.txt for
makewad.py. Q2 mode (--game q2 or GAME=q2) writes unquantized 24-bit RGB PNGs plus .wal_json
sidecars with no palette, no .wal, and no wad_args.txt.
Usage:
  python3 texgen_blockout.py bktex
  python3 texgen_blockout.py textures/bktex --game q2
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.environ.get('QMAP_CORE') or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'qmap'))
import q2tex  # noqa: E402
import texgen_runic as R  # noqa: E402
from texgen import fbm  # noqa: E402

ZONES = {'z0': (92, 104, 136), 'z1': (112, 112, 108), 'z2': (156, 96, 56), 'z3': (70, 118, 84),
         'z4': (120, 86, 124), 'z5': (176, 140, 56), 'z6': (104, 108, 52), 'z7': (146, 58, 50)}
# blue, grey, orange, green, mauve, gold, olive, red - chosen to stay distinct after palette quantizing


def noise(h, w, seed, amt=0.08):
    return (1 - amt + 2 * amt * fbm(h, w, seed, base=4, octaves=3))[..., None]


def wall(col, seed):
    h, w = 128, 128
    yy, xx = np.mgrid[0:h, 0:w]
    rgb = np.array(col, float) * noise(h, w, seed)
    rgb[(yy % 32) == 0] *= 0.82
    rgb[(yy % 128) == 0] *= 0.6
    rgb[((xx % 64) == 0)] *= 0.8
    return rgb


def floor(col, seed):
    n = 64
    yy, xx = np.mgrid[0:n, 0:n]
    c = np.array(col, float) * 1.12
    rgb = c * noise(n, n, seed, 0.05)
    rgb[((xx // 32) + (yy // 32)) % 2 == 1] *= 0.86
    rgb[(xx % 16 == 0) | (yy % 16 == 0)] *= 0.9
    rgb[(xx == 0) | (yy == 0)] *= 0.7
    return rgb


def ceil(col, seed):
    n = 64
    yy, xx = np.mgrid[0:n, 0:n]
    rgb = np.array(col, float) * 0.6 * noise(n, n, seed, 0.05)
    rgb[(xx == 0) | (yy == 0)] *= 0.6
    return rgb


def strip(seed, return_rgb=False):
    if return_rgb:
        rgb = np.empty((16, 64, 3), float)
        rgb[:] = (70, 64, 56)
        rgb[4:12, :] = (227, 151, 79)
        rgb[4, :] = rgb[11, :] = (207, 99, 43)
        rgb[4:12, 0:2] = rgb[4:12, 32:34] = (40, 36, 32)
        return rgb
    idx = np.full((16, 64), R.quantize(np.array([[[70, 64, 56]]], float))[0, 0], np.uint8)
    idx[4:12, :] = 236
    idx[4, :] = idx[11, :] = 234
    idx[4:12, 0:2] = idx[4:12, 32:34] = R.quantize(np.array([[[40, 36, 32]]], float))[0, 0]
    return idx


def _lamp_ceiling_rgb():
    rgb = np.empty((32, 32, 3), float)
    rgb[:] = (70, 66, 60)
    yy, xx = np.mgrid[0:32, 0:32]
    r = np.hypot(xx - 15.5, yy - 15.5)
    rgb[r < 12] = (231, 171, 95)
    rgb[r < 6] = (247, 211, 139)
    return rgb


def _lamp_wall_rgb():
    rgb = np.empty((32, 32, 3), float)
    rgb[:] = (80, 74, 64)
    rgb[6:26, 8:24] = (227, 151, 79)
    rgb[10:22, 12:20] = (247, 211, 139)
    return rgb


def _door_tile(seed=21):
    rgb = plain(64, 64, (86, 94, 104), seed, (('x', 64, 0.65), ('y', 64, 0.65)))
    yy, xx = np.mgrid[0:64, 0:64]
    frame = (xx < 6) | (xx >= 58) | (yy < 6) | (yy >= 58)
    inner = (xx >= 10) & (xx < 54) & (yy >= 10) & (yy < 54)
    rgb[frame] *= 0.82
    rgb[inner] *= 1.12
    rgb[(yy >= 30) & (yy < 34) & (xx >= 6) & (xx < 58)] *= 0.78
    return rgb


def _mist_tile(seed):
    rgb = plain(64, 64, (74, 114, 92), seed, (('x', 32, 0.8), ('y', 32, 0.8)))
    yy, xx = np.mgrid[0:64, 0:64]
    rgb[((xx + yy) % 16) < 2] *= 1.18
    return rgb


def _clip_tile():
    yy, xx = np.mgrid[0:64, 0:64]
    rgb = np.empty((64, 64, 3), float)
    rgb[:] = (168, 56, 128)
    rgb[((xx + yy) % 16) < 6] = (220, 96, 172)
    rgb[(xx < 2) | (xx >= 62) | (yy < 2) | (yy >= 62)] = (245, 200, 230)
    return rgb


def _pulse_frames():
    yy, xx = np.mgrid[0:32, 0:32]
    r = np.hypot(xx - 15.5, yy - 15.5)
    frames = []
    for idx, (ring_col, core_col) in enumerate((
        ((150, 195, 235), (210, 235, 255)),
        ((95, 135, 175), (150, 195, 235)),
    )):
        rgb = np.empty((32, 32, 3), float)
        rgb[:] = (58, 64, 74)
        rgb[r < 12] = ring_col
        rgb[r < 6] = core_col
        frames.append((f'bk_pulse_{idx}', rgb))
    return frames


def plain(h, w, col, seed, lines=()):
    yy, xx = np.mgrid[0:h, 0:w]
    rgb = np.array(col, float) * noise(h, w, seed, 0.05)
    for axis, k, f in lines:
        rgb[((yy if axis == 'y' else xx) % k) == 0] *= f
    return rgb


def disc(n, col, ring, seed):
    yy, xx = np.mgrid[0:n, 0:n]
    r = np.hypot(xx - (n - 1) / 2, yy - (n - 1) / 2)
    rgb = np.array(col, float) * noise(n, n, seed, 0.04)
    rgb[np.abs(r - n * 0.38) < n * 0.03] = ring
    rgb[r < n * 0.08] = ring
    return rgb


def main(outdir, game=None, texset=None):
    mode = q2tex.resolve_game_mode(game)
    tset = q2tex.resolve_q2_texset(outdir, texset) if mode == 'q2' else None
    os.makedirs(outdir, exist_ok=True)
    names = []

    if mode == 'q2':

        def put_q2(name, img, preset='solid_wall', **kwargs):
            names.append(q2tex.save_q2(outdir, name, img, texset=tset, preset=preset, **kwargs))

        for k, (z, col) in enumerate(ZONES.items()):
            put_q2(f'bk_{z}_wall', wall(col, 10 + k), preset='solid_wall')
            put_q2(f'bk_{z}_flr', floor(col, 20 + k), preset='floor')
            put_q2(f'bk_{z}_ceil', ceil(col, 30 + k), preset='floor')
            put_q2(f'bk_{z}_strp', strip(40 + k, return_rgb=True), preset='light', value=100)
        put_q2('bk_base', plain(32, 64, (54, 52, 50), 1, (('y', 32, 0.6),)), preset='solid_wall')
        put_q2('bk_door', _door_tile(), preset='solid_wall')
        put_q2('bk_trim', plain(16, 64, (150, 146, 136), 2, (('y', 16, 0.6),)), preset='solid_wall')
        put_q2('bk_tread', plain(32, 32, (150, 146, 136), 3, (('y', 32, 0.75),)), preset='floor')
        put_q2('bk_riser', plain(16, 32, (104, 100, 94), 4, (('y', 16, 0.7),)), preset='solid_wall')
        put_q2('bk_pillar', plain(128, 64, (138, 134, 126), 5, (('x', 16, 0.85), ('y', 64, 0.7))), preset='solid_wall')
        put_q2('bk_pbase', plain(32, 64, (110, 106, 98), 6, (('y', 8, 0.75),)), preset='solid_wall')
        put_q2('bk_pcap', plain(32, 64, (110, 106, 98), 7, (('y', 8, 0.75),)), preset='solid_wall')
        put_q2('bk_perch', plain(64, 64, (150, 104, 60), 8, (('y', 16, 0.7),)), preset='floor')
        put_q2('bk_crate', plain(64, 64, (128, 110, 70), 9, (('x', 64, 0.6), ('y', 64, 0.6))), preset='solid_wall')
        put_q2('bk_cratetop', plain(64, 64, (140, 122, 80), 10, (('x', 64, 0.6), ('y', 64, 0.6))), preset='floor')
        put_q2('bk_stand', disc(128, (120, 116, 110), (200, 180, 90), 11), preset='floor')
        put_q2('bk_pad', disc(128, (90, 90, 120), (220, 220, 240), 12), preset='floor')
        put_q2('bk_lampbox', plain(16, 32, (70, 66, 60), 13), preset='solid_wall')
        put_q2('bk_light', _lamp_ceiling_rgb(), preset='light', value=300)
        put_q2('bk_wlamp', _lamp_wall_rgb(), preset='light', value=200)
        p = plain(256, 256, (70, 70, 90), 14)
        py_, px_ = np.mgrid[0:256, 0:256]
        d = np.abs(px_ - 127.5) + np.abs(py_ - 127.5)
        p[(d > 80) & (d < 96)] = (210, 200, 150)
        p[d < 30] = (210, 200, 150)
        p[:6] = p[-6:] = p[:, :6] = p[:, -6:] = (210, 200, 150)
        put_q2('bk_panel', p, preset='solid_wall')
        sky_rgb = np.array([20, 24, 44]) + np.array([30, 34, 50]) * fbm(128, 128, 15, base=3, octaves=4)[..., None]
        put_q2('sky_bk', sky_rgb, preset='sky')
        put_q2('water_bk', plain(64, 64, (40, 70, 100), 16, (('y', 16, 0.85),)), preset='water')
        put_q2('lava_bk', plain(64, 64, (180, 70, 20), 17, (('x', 16, 0.8),)), preset='lava')
        put_q2('slime_bk', plain(64, 64, (64, 132, 42), 19, (('y', 16, 0.82),)), preset='slime')
        tele_y, tele_x = np.mgrid[0:64, 0:64]
        tele_radius = np.hypot(tele_x - 31.5, tele_y - 31.5)
        tele_angle = np.arctan2(tele_y - 31.5, tele_x - 31.5)
        tele_wave = (1 + np.cos(tele_radius * 0.45 + tele_angle * 4)) / 2
        put_q2('bk_tele', np.array([24, 34, 74]) + tele_wave[..., None] * np.array([50, 100, 120]),
               preset='mist', flags=('WARP',))
        put_q2('bk_telemat', disc(64, (50, 58, 72), (160, 200, 210), 18), preset='floor')
        put_q2('bk_mist', _mist_tile(20), preset='mist')
        put_q2('bk_clip', _clip_tile(), preset='player_clip')
        names.extend(q2tex.save_q2_anim(outdir, _pulse_frames(), texset=tset, preset='light', value=150))
        print(len(names), 'Q2 blockout textures')
        return names

    def put(name, img):
        fname = name.replace('*', 'liquid_')            # '*' is not a portable file name character
        R.save(outdir, fname, img if img.ndim == 2 else R.quantize(np.clip(img, 0, 255)))
        names.append(f'{name}={outdir}/{fname}.png')

    for k, (z, col) in enumerate(ZONES.items()):
        put(f'bk_{z}_wall', wall(col, 10 + k))
        put(f'bk_{z}_flr', floor(col, 20 + k))
        put(f'bk_{z}_ceil', ceil(col, 30 + k))
        put(f'bk_{z}_strp', strip(40 + k))
    put('bk_base', plain(32, 64, (54, 52, 50), 1, (('y', 32, 0.6),)))
    put('bk_door', _door_tile())
    put('bk_trim', plain(16, 64, (150, 146, 136), 2, (('y', 16, 0.6),)))
    put('bk_tread', plain(32, 32, (150, 146, 136), 3, (('y', 32, 0.75),)))
    put('bk_riser', plain(16, 32, (104, 100, 94), 4, (('y', 16, 0.7),)))
    put('bk_pillar', plain(128, 64, (138, 134, 126), 5, (('x', 16, 0.85), ('y', 64, 0.7))))
    put('bk_pbase', plain(32, 64, (110, 106, 98), 6, (('y', 8, 0.75),)))
    put('bk_pcap', plain(32, 64, (110, 106, 98), 7, (('y', 8, 0.75),)))
    put('bk_perch', plain(64, 64, (150, 104, 60), 8, (('y', 16, 0.7),)))
    put('bk_crate', plain(64, 64, (128, 110, 70), 9, (('x', 64, 0.6), ('y', 64, 0.6))))
    put('bk_cratetop', plain(64, 64, (140, 122, 80), 10, (('x', 64, 0.6), ('y', 64, 0.6))))
    put('bk_stand', disc(128, (120, 116, 110), (200, 180, 90), 11))
    put('bk_pad', disc(128, (90, 90, 120), (220, 220, 240), 12))
    put('bk_lampbox', plain(16, 32, (70, 66, 60), 13))
    li = np.full((32, 32), R.quantize(np.array([[[70, 66, 60]]], float))[0, 0], np.uint8)
    yy, xx = np.mgrid[0:32, 0:32]
    li[np.hypot(xx - 15.5, yy - 15.5) < 12] = 237
    li[np.hypot(xx - 15.5, yy - 15.5) < 6] = 239
    put('bk_light', li)
    wl = np.full((32, 32), R.quantize(np.array([[[80, 74, 64]]], float))[0, 0], np.uint8)
    wl[6:26, 8:24] = 236
    wl[10:22, 12:20] = 239
    put('bk_wlamp', wl)
    p = plain(256, 256, (70, 70, 90), 14)
    py_, px_ = np.mgrid[0:256, 0:256]
    d = np.abs(px_ - 127.5) + np.abs(py_ - 127.5)
    p[(d > 80) & (d < 96)] = (210, 200, 150)
    p[d < 30] = (210, 200, 150)
    p[:6] = p[-6:] = p[:, :6] = p[:, -6:] = (210, 200, 150)
    put('bk_panel', p)
    back = np.array([20, 24, 44]) + np.array([30, 34, 50]) * fbm(128, 128, 15, base=3, octaves=4)[..., None]
    bi = R.quantize(back)
    fi = np.zeros((128, 128), np.uint8)
    put('sky_bk', np.concatenate([fi, bi], 1))
    # qbsp classifies liquids strictly by the prefix right after '*': '*lava*' -> lava,
    # '*slime*' -> slime, any other '*' -> water. Keep the content prefix first.
    put('*water_bk', plain(64, 64, (40, 70, 100), 16, (('y', 16, 0.85),)))
    put('*lava_bk', plain(64, 64, (180, 70, 20), 17, (('x', 16, 0.8),)))
    tele_y, tele_x = np.mgrid[0:64, 0:64]
    tele_radius = np.hypot(tele_x - 31.5, tele_y - 31.5)
    tele_angle = np.arctan2(tele_y - 31.5, tele_x - 31.5)
    tele_wave = (1 + np.cos(tele_radius * 0.45 + tele_angle * 4)) / 2
    put('*bk_tele', np.array([24, 34, 74]) + tele_wave[..., None] * np.array([50, 100, 120]))
    put('bk_telemat', disc(64, (50, 58, 72), (160, 200, 210), 18))
    open('wad_args.txt', 'w').write('\n'.join(names) + '\n')     # name=png pairs for makewad.py
    print(len(names), 'blockout textures')
    return names


if __name__ == '__main__':
    args = q2tex.parse_texgen_args(description='Generate blockout textures (Q1 WAD PNGs or Q2 24-bit PNG + .wal_json).')
    main(args.outdir, game=args.game, texset=args.texset)
