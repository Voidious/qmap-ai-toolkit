"""Self-contained unit & integration tests for Q2PRO .mvd2 / .mvd2.gz demo reading."""
from contextlib import redirect_stderr, redirect_stdout
import gzip
import importlib.util
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'qmap'))
sys.path.insert(0, str(ROOT / 'demos'))
sys.path.insert(0, str(ROOT / 'tests'))

import mvd2
import vert

HAS_NUMBA = importlib.util.find_spec('numba') is not None
HAS_SCIPY = importlib.util.find_spec('scipy') is not None
HAS_TRAFFIC_DEPS = HAS_NUMBA and HAS_SCIPY
if HAS_TRAFFIC_DEPS:
    import traffic as demo_traffic
    import trafficprofile
    from test_profilers_q2 import _room_shell, _write_q2_bsp


def _encode_varint64(val):
    out = bytearray()
    while True:
        byte = val & 0x7F
        val >>= 7
        if val:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)


def _encode_abs_int23(val):
    # Low bit 1 = absolute 23-bit signed integer stored in bits 1..23
    encoded = ((val & 0x7FFFFF) << 1) | 1
    return struct.pack('<HB', encoded & 0xFFFF, (encoded >> 16) & 0xFF)


def _encode_delta_int15(delta):
    # Low bit 0 = signed 15-bit delta stored in bits 1..15
    encoded = (delta & 0x7FFF) << 1
    return struct.pack('<H', encoded)


def _frame_msg(payload):
    return struct.pack('<H', len(payload)) + payload


def _build_mvd2(messages):
    return mvd2.MVD_MAGIC + b''.join(_frame_msg(m) for m in messages) + struct.pack('<H', 0)


def _pack_player_block(
    num,
    *,
    ps_flags=0,
    pm_type=None,
    origin_xy=None,
    origin_z=None,
    origin_delta_xy=None,
    origin_delta_z=None,
    gunindex=None,
    blend=None,
    fog_bytes=None,
    stats=None,
    remove=False,
):
    bits = 0
    payload = bytearray()
    if remove:
        if ps_flags & mvd2.MSG_PS_MOREBITS:
            return bytes([num]) + struct.pack('<HB', mvd2.PPS_MOREBITS, mvd2.PPS_REMOVE >> 16)
        return bytes([num]) + struct.pack('<H', mvd2.PPS_MOREBITS)

    if pm_type is not None:
        bits |= mvd2.PPS_M_TYPE
        payload.append(pm_type)
    if origin_xy is not None or origin_delta_xy is not None:
        bits |= mvd2.PPS_M_ORIGIN
        if ps_flags & mvd2.MSG_PS_EXTENSIONS_2:
            if origin_delta_xy is not None:
                payload += _encode_delta_int15(origin_delta_xy[0])
                payload += _encode_delta_int15(origin_delta_xy[1])
            else:
                payload += _encode_abs_int23(origin_xy[0])
                payload += _encode_abs_int23(origin_xy[1])
        else:
            payload += struct.pack('<hh', origin_xy[0], origin_xy[1])
    if origin_z is not None or origin_delta_z is not None:
        bits |= mvd2.PPS_M_ORIGIN2
        if ps_flags & mvd2.MSG_PS_EXTENSIONS_2:
            if origin_delta_z is not None:
                payload += _encode_delta_int15(origin_delta_z)
            else:
                payload += _encode_abs_int23(origin_z)
        else:
            payload += struct.pack('<h', origin_z)
    if gunindex is not None:
        bits |= mvd2.PPS_WEAPONINDEX
        if ps_flags & mvd2.MSG_PS_EXTENSIONS:
            payload += struct.pack('<H', gunindex)
        else:
            payload.append(gunindex)
    if blend is not None:
        bits |= mvd2.PPS_BLEND
        payload += blend
    if fog_bytes is not None:
        bits |= mvd2.PPS_FOG
        payload += fog_bytes
    if stats is not None:
        bits |= mvd2.PPS_STATS
        statbits = 0
        vals = []
        for idx in sorted(stats):
            statbits |= 1 << idx
            vals.append(stats[idx])
        if ps_flags & mvd2.MSG_PS_EXTENSIONS_2:
            payload += _encode_varint64(statbits)
        else:
            payload += struct.pack('<I', statbits)
        for v in vals:
            payload += struct.pack('<h', v)

    header = bytearray([num])
    if bits > 0xFFFF:
        header += struct.pack('<HB', (bits & 0xFFFF) | mvd2.PPS_MOREBITS, (bits >> 16) & 0xFF)
    else:
        header += struct.pack('<H', bits)
    return bytes(header) + bytes(payload)


def _pack_frame_body(player_blocks, entity_bytes=b'', portal_bytes=b'\x00'):
    return (
        bytes([len(portal_bytes)])
        + portal_bytes
        + b''.join(player_blocks)
        + bytes([mvd2.CLIENTNUM_NONE])
        + entity_bytes
        + struct.pack('<H', 0)
    )


def _pack_serverdata(
    *,
    version=2010,
    flags=0,
    gamedir='baseq2',
    client_num=-1,
    configstrings=None,
    baseline_players=(),
    baseline_entities=b'',
):
    extended = version >= 2011 and bool(flags & mvd2.MVF_EXTLIMITS)
    csr = mvd2.CS_REMAP_NEW if extended else mvd2.CS_REMAP_OLD
    out = bytearray()
    if version >= 2012:
        out.append(mvd2.MVD_SERVERDATA)
        out += struct.pack('<iHH', mvd2.PROTOCOL_VERSION_MVD, version, flags)
    else:
        out.append(mvd2.MVD_SERVERDATA | ((flags & 0x7) << mvd2.SVCMD_BITS))
        out += struct.pack('<iH', mvd2.PROTOCOL_VERSION_MVD, version)
    out += struct.pack('<i', 1)
    out += gamedir.encode('latin-1') + b'\x00'
    out += struct.pack('<h', client_num)
    for idx, val in sorted((configstrings or {}).items()):
        out += struct.pack('<H', idx) + val.encode('latin-1') + b'\x00'
    out += struct.pack('<H', csr.end)
    out += _pack_frame_body(baseline_players, entity_bytes=baseline_entities)
    return bytes(out)


def _pack_print(text, level=2):
    return bytes([mvd2.MVD_PRINT, level]) + text.encode('latin-1') + b'\x00'


def _pack_unicast_print(client_num, text, level=3):
    payload = bytes([mvd2.SVC_PRINT, level]) + text.encode('latin-1') + b'\x00'
    op = mvd2.MVD_UNICAST_R | ((len(payload) >> 8) << mvd2.SVCMD_BITS)
    return bytes([op, len(payload) & 0xFF, client_num]) + payload


class TestMvd2Reader(unittest.TestCase):
    def test_synthetic_legacy_versions_2009_to_2012_two_frames(self):
        csr = mvd2.CS_REMAP_OLD
        for version in (2009, 2010, 2011, 2012):
            with self.subTest(version=version):
                cs = {
                    csr.maxclients: '4',
                    csr.models + 1: 'maps/q2dm1.bsp',
                    csr.models + 5: 'models/weapons/v_rocket/tris.md2',
                    csr.playerskins + 0: 'Alice\\male/ctf_r',
                    csr.playerskins + 1: 'Bob\\female/ctf_b',
                }
                base_players = [
                    _pack_player_block(
                        0,
                        pm_type=mvd2.PM_NORMAL,
                        origin_xy=(128 * 8, 256 * 8),
                        origin_z=24 * 8,
                        gunindex=5,
                        stats={mvd2.STAT_HEALTH: 100, mvd2.STAT_ARMOR: 50},
                    ),
                    _pack_player_block(
                        1,
                        pm_type=mvd2.PM_NORMAL,
                        origin_xy=(320 * 8, 128 * 8),
                        origin_z=24 * 8,
                        stats={mvd2.STAT_HEALTH: 80, mvd2.STAT_ARMOR: 0},
                    ),
                ]
                sd = _pack_serverdata(version=version, flags=0, configstrings=cs, baseline_players=base_players)
                frame1 = bytes([mvd2.MVD_FRAME]) + _pack_frame_body([
                    _pack_player_block(0, origin_xy=(160 * 8, 256 * 8), origin_z=48 * 8),
                    _pack_player_block(
                        1,
                        pm_type=mvd2.PM_DEAD,
                        stats={mvd2.STAT_HEALTH: 0},
                    ),
                ]) + _pack_print('Bob was blown up by Alice.\n')
                frame2 = bytes([mvd2.MVD_FRAME]) + _pack_frame_body([
                    _pack_player_block(0, origin_xy=(192 * 8, 256 * 8), origin_z=24 * 8),
                    _pack_player_block(1, remove=True),
                ])
                raw = _build_mvd2([sd, frame1, frame2])
                with tempfile.TemporaryDirectory() as td:
                    demo = Path(td) / f'legacy_{version}.mvd2'
                    demo.write_bytes(raw)
                    players, track, prints, stats, unknown, duration = mvd2.parse(demo)

                self.assertEqual(unknown, {})
                self.assertAlmostEqual(duration, 0.2)
                self.assertEqual(players[0]['name'], 'Alice')
                self.assertEqual(players[0]['team'], 'red')
                self.assertEqual(players[0]['pos'], [192.0, 256.0, 24.0])
                self.assertEqual(players[0]['health'], 100)
                self.assertEqual(players[0]['armor'], 50)
                self.assertFalse(players[0]['dead'])
                self.assertEqual(players[0]['weapon'], 'rocketlauncher')

                self.assertEqual(players[1]['name'], 'Bob')
                self.assertEqual(players[1]['team'], 'blue')
                self.assertEqual(players[1]['health'], 0)
                self.assertTrue(players[1]['dead'])
                self.assertEqual(players[1]['weapon'], 'unknown')

                # Baseline (2 players) + frame 1 (2 players) + frame 2 (Bob removed -> 1 player)
                self.assertEqual(len(track), 5)
                self.assertEqual(track[0], (0.0, 0, 128.0, 256.0, 24.0, False))
                self.assertEqual(track[2], (0.1, 0, 160.0, 256.0, 48.0, False))
                self.assertEqual(track[3], (0.1, 1, 320.0, 128.0, 24.0, True))
                self.assertEqual(track[4], (0.2, 0, 192.0, 256.0, 24.0, False))
                self.assertEqual(prints, [(0.1, 'Bob was blown up by Alice.\n')])
                self.assertIn((0.1, 1, mvd2.STAT_HEALTH, 0), stats)

    def test_extended_v2013_delta_int23_varint_fog_entities_and_gzip(self):
        csr = mvd2.CS_REMAP_NEW
        flags = mvd2.MVF_EXTLIMITS | mvd2.MVF_EXTLIMITS_2
        ps_flags = mvd2.MSG_PS_EXTENSIONS | mvd2.MSG_PS_EXTENSIONS_2 | mvd2.MSG_PS_MOREBITS
        cs = {
            csr.maxclients: '8',
            csr.models + 1: 'maps/q2dm1.bsp',
            csr.models + 300: 'models/weapons/v_rail/tris.md2',
            csr.playerskins + 0: 'Zed\\male/grunt',
            csr.playerskins + 7: '[MVDSPEC]\\male/grunt',
        }
        # Large coord > 4096u exercises 23-bit absolute int23; stat 40 exercises varint64 > 32
        fog_payload = (
            bytes([mvd2.FOG_BIT_COLOR | mvd2.FOG_BIT_DENSITY | mvd2.FOG_BIT_HEIGHT_START_DIST])
            + bytes([10, 20, 30])
            + struct.pack('<HH', 1000, 2000)
            + _encode_abs_int23(512 * 8)
        )
        blend_payload = bytes([0x05, 128, 64])  # 2 bits set in extended blend mask
        base_players = [
            _pack_player_block(
                0,
                ps_flags=ps_flags,
                pm_type=mvd2.PM_NORMAL,
                origin_xy=(5000 * 8, -5000 * 8),
                origin_z=64 * 8,
                gunindex=300,
                blend=blend_payload,
                fog_bytes=fog_payload,
                stats={mvd2.STAT_HEALTH: 125, mvd2.STAT_ARMOR: 100, 40: 7},
            ),
            # Dummy observer slot 7 must be excluded from track/players/stats
            _pack_player_block(
                7,
                ps_flags=ps_flags,
                pm_type=mvd2.PM_SPECTATOR,
                origin_xy=(0, 0),
                origin_z=0,
                stats={mvd2.STAT_HEALTH: 100},
            ),
        ]
        # Extended entity block with U_MOREBITS1..4 + U_MODEL16 + U_ORIGIN1 + U_SCALE
        ent_bits = (
            mvd2.U_ORIGIN1
            | mvd2.U_MODEL
            | mvd2.U_MODEL16
            | mvd2.U_SCALE
            | mvd2.U_MOREBITS1
            | mvd2.U_MOREBITS2
            | mvd2.U_MOREBITS3
            | mvd2.U_MOREBITS4
        )
        ent_bytes = (
            bytes([
                ent_bits & 0xFF,
                (ent_bits >> 8) & 0xFF,
                (ent_bits >> 16) & 0xFF,
                (ent_bits >> 24) & 0xFF,
                (ent_bits >> 32) & 0xFF,
                12,  # entity 12
            ])
            + struct.pack('<H', 300)        # U_MODEL with U_MODEL16
            + _encode_abs_int23(64 * 8)     # U_ORIGIN1 delta_coord
            + bytes([16])                   # U_SCALE
        )
        sd = _pack_serverdata(
            version=2013,
            flags=flags,
            gamedir='baseq2',
            client_num=7,
            configstrings=cs,
            baseline_players=base_players,
            baseline_entities=ent_bytes,
        )
        # Delta frame with 15-bit relative origin shift + trailing unicast print & mvd_print
        frame1 = (
            bytes([mvd2.MVD_FRAME])
            + _pack_frame_body([
                _pack_player_block(
                    0,
                    ps_flags=ps_flags,
                    origin_delta_xy=(32 * 8, -16 * 8),
                    origin_delta_z=8 * 8,
                ),
            ])
            + _pack_unicast_print(7, 'Zed: quad soon\n')
            + _pack_print('Fight!\n')
        )
        # Frame 2 removes player 0 via 3-byte PPS_MOREBITS + PPS_REMOVE
        frame2 = bytes([mvd2.MVD_FRAME]) + _pack_frame_body([
            _pack_player_block(0, ps_flags=ps_flags, remove=True),
        ])
        # Frame 3 re-adds player 0 with delta from prior slot state (origin z +16u)
        frame3 = bytes([mvd2.MVD_FRAME]) + _pack_frame_body([
            _pack_player_block(0, ps_flags=ps_flags, origin_delta_z=16 * 8),
        ])
        raw = _build_mvd2([sd, frame1, frame2, frame3])

        with tempfile.TemporaryDirectory() as td:
            p_raw = Path(td) / 'ext2013.mvd2'
            p_gz = Path(td) / 'ext2013.mvd2.gz'
            p_raw.write_bytes(raw)
            p_gz.write_bytes(gzip.compress(raw))

            self.assertTrue(mvd2.is_mvd2(p_raw))
            self.assertTrue(mvd2.is_mvd2(p_gz))
            r_raw = mvd2.parse(p_raw)
            r_gz = mvd2.parse(p_gz)
            self.assertEqual(r_raw, r_gz)

        players, track, prints, stats, unknown, duration = r_gz
        self.assertEqual(unknown, {})
        self.assertNotIn(7, players)
        self.assertEqual(players[0]['name'], 'Zed')
        self.assertEqual(players[0]['team'], 'male/grunt')
        self.assertEqual(players[0]['weapon'], 'railgun')
        self.assertEqual(players[0]['health'], 125)
        self.assertEqual(players[0]['armor'], 100)
        self.assertEqual(track, [
            (0.0, 0, 5000.0, -5000.0, 64.0, False),
            (0.1, 0, 5032.0, -5016.0, 72.0, False),
            (0.3, 0, 5032.0, -5016.0, 88.0, False),
        ])
        self.assertEqual(prints, [
            (0.1, 'Zed: quad soon\n'),
            (0.1, 'Fight!\n'),
        ])
        self.assertIn((0.0, 0, 40, 7), stats)
        self.assertFalse(any(s[1] == 7 for s in stats))
        self.assertAlmostEqual(duration, 0.3)

    def test_extended_v2011_v2012_extlimits_without_extlimits2(self):
        csr = mvd2.CS_REMAP_NEW
        ps_flags = mvd2.MSG_PS_EXTENSIONS
        for version in (2011, 2012):
            with self.subTest(version=version):
                cs = {
                    csr.maxclients: '4',
                    csr.models + 1: 'maps/q2dm1.bsp',
                    csr.models + 310: 'models/weapons/v_hyperb/tris.md2',
                    csr.playerskins + 0: 'ExtOne\\male/grunt',
                }
                base_players = [
                    _pack_player_block(
                        0,
                        ps_flags=ps_flags,
                        pm_type=mvd2.PM_NORMAL,
                        origin_xy=(200 * 8, -100 * 8),
                        origin_z=32 * 8,
                        gunindex=310,
                        blend=b'\x01\x02\x03\x04',
                        stats={mvd2.STAT_HEALTH: 95, mvd2.STAT_ARMOR: 40},
                    ),
                ]
                # MVF_EXTLIMITS without MVF_EXTLIMITS_2: 16-bit model/gun/angles, 32-bit solid,
                # extended U_SOUND/U_ALPHA/U_SCALE, but int16 coords and uint32 stat masks.
                ent_bits = (
                    mvd2.U_ORIGIN1
                    | mvd2.U_ANGLE1
                    | mvd2.U_ANGLE16
                    | mvd2.U_MODEL
                    | mvd2.U_MODEL16
                    | mvd2.U_SOUND
                    | mvd2.U_SOLID
                    | mvd2.U_ALPHA
                    | mvd2.U_SCALE
                    | mvd2.U_MOREBITS1
                    | mvd2.U_MOREBITS2
                    | mvd2.U_MOREBITS3
                    | mvd2.U_MOREBITS4
                )
                ent_bytes = (
                    bytes([
                        ent_bits & 0xFF,
                        (ent_bits >> 8) & 0xFF,
                        (ent_bits >> 16) & 0xFF,
                        (ent_bits >> 24) & 0xFF,
                        (ent_bits >> 32) & 0xFF,
                        15,  # entity 15
                    ])
                    + struct.pack('<H', 310)         # U_MODEL with U_MODEL16
                    + struct.pack('<h', 128 * 8)     # U_ORIGIN1 (int16, not int23)
                    + struct.pack('<h', 16384)       # U_ANGLE1 with U_ANGLE16 (short angle)
                    + struct.pack('<HBB', 0xC005, 180, 64)  # extended U_SOUND + vol + atten
                    + struct.pack('<I', 0x12345678)  # U_SOLID (MSG_ES_LONGSOLID)
                    + bytes([200, 16])               # U_ALPHA, U_SCALE
                )
                sd = _pack_serverdata(
                    version=version,
                    flags=mvd2.MVF_EXTLIMITS,
                    configstrings=cs,
                    baseline_players=base_players,
                    baseline_entities=ent_bytes,
                )
                mvd_sound = (
                    bytes([mvd2.MVD_SOUND, mvd2.SND_INDEX16 | mvd2.SND_VOLUME])
                    + struct.pack('<H', 300)
                    + bytes([200])
                    + struct.pack('<H', 1)
                )
                frame1 = (
                    bytes([mvd2.MVD_FRAME])
                    + _pack_frame_body([
                        _pack_player_block(
                            0,
                            ps_flags=ps_flags,
                            origin_xy=(232 * 8, -100 * 8),
                            origin_z=40 * 8,
                        ),
                    ])
                    + mvd_sound
                    + _pack_print('Ext1 sync ok.\n')
                )
                frame2 = bytes([mvd2.MVD_FRAME]) + _pack_frame_body([
                    _pack_player_block(0, ps_flags=ps_flags, remove=True),
                ])
                with tempfile.TemporaryDirectory() as td:
                    p = Path(td) / f'ext1_{version}.mvd2'
                    p.write_bytes(_build_mvd2([sd, frame1, frame2]))
                    res = mvd2.parse_mvd2(p)

                self.assertEqual(res['unknown'], {})
                self.assertEqual(res['segments'][0]['version'], version)
                self.assertEqual(res['segments'][0]['flags'], mvd2.MVF_EXTLIMITS)
                self.assertTrue(res['segments'][0]['extended'])
                self.assertEqual(res['players'][0]['weapon'], 'hyperblaster')
                self.assertEqual(res['players'][0]['health'], 95)
                self.assertEqual(res['players'][0]['armor'], 40)
                self.assertEqual(res['track'], [
                    (0.0, 0, 200.0, -100.0, 32.0, False),
                    (0.1, 0, 232.0, -100.0, 40.0, False),
                ])
                self.assertEqual(res['prints'], [(0.1, 'Ext1 sync ok.\n')])

    def test_serverdata_resets_state_and_nogun_reports_unknown(self):
        csr = mvd2.CS_REMAP_OLD
        sd1 = _pack_serverdata(
            version=2010,
            configstrings={
                csr.maxclients: '4',
                csr.models + 1: 'maps/q2dm1.bsp',
                csr.models + 3: 'models/weapons/v_rail/tris.md2',
                csr.playerskins + 0: 'First\\male/grunt',
            },
            baseline_players=[
                _pack_player_block(
                    0,
                    pm_type=mvd2.PM_NORMAL,
                    origin_xy=(100 * 8, 100 * 8),
                    origin_z=24 * 8,
                    gunindex=3,
                    stats={mvd2.STAT_HEALTH: 100, mvd2.STAT_ARMOR: 50},
                ),
            ],
        )
        # Second mvd_serverdata (map change): no gunindex (sv_mvd_nogun 1), no STAT_HEALTH sent yet
        sd2 = _pack_serverdata(
            version=2010,
            configstrings={
                csr.maxclients: '4',
                csr.models + 1: 'maps/q2dm2.bsp',
                csr.playerskins + 0: 'Second\\female/athena',
            },
            baseline_players=[
                _pack_player_block(0, pm_type=mvd2.PM_NORMAL, origin_xy=(16 * 8, 32 * 8), origin_z=40 * 8),
            ],
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'mapchange.mvd2'
            p.write_bytes(_build_mvd2([sd1, sd2]))
            res = mvd2.parse_mvd2(p)

        self.assertEqual([seg['map'] for seg in res['segments']], ['q2dm1', 'q2dm2'])
        self.assertEqual([seg['t'] for seg in res['segments']], [0.0, 0.1])
        self.assertEqual([seg['t_end'] for seg in res['segments']], [0.0, 0.1])
        self.assertEqual(res['segments'][0]['players'][0]['name'], 'First')
        self.assertEqual(res['segments'][1]['players'][0]['name'], 'Second')
        self.assertEqual(res['players'][0]['name'], 'Second')
        self.assertEqual(res['players'][0]['weapon'], 'unknown')
        self.assertIsNone(res['players'][0]['health'])
        self.assertIsNone(res['players'][0]['armor'])
        self.assertFalse(res['players'][0]['dead'])
        self.assertEqual(res['track'], [
            (0.0, 0, 100.0, 100.0, 24.0, False),
            (0.1, 0, 16.0, 32.0, 40.0, False),
        ])

    def test_vert_runs_unchanged_on_mvd2(self):
        csr = mvd2.CS_REMAP_OLD
        cs = {csr.maxclients: '2', csr.models + 1: 'maps/q2dm1.bsp', csr.playerskins + 0: 'Runner\\male/grunt'}
        msgs = [
            _pack_serverdata(
                version=2010,
                configstrings=cs,
                baseline_players=[
                    _pack_player_block(0, pm_type=mvd2.PM_NORMAL, origin_xy=(0, 0), origin_z=24 * 8),
                ],
            ),
        ]
        # 15 frames moving along +X while climbing a ramp from z=24 to z=144
        for step in range(1, 16):
            x = step * 30 * 8
            z = int((24 + step * 8) * 8)
            msgs.append(bytes([mvd2.MVD_FRAME]) + _pack_frame_body([
                _pack_player_block(0, origin_xy=(x, 0), origin_z=z),
            ]))
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'vert.mvd2'
            p.write_bytes(_build_mvd2(msgs))
            _, track, _, _, unknown, _ = mvd2.parse(p)

        self.assertEqual(unknown, {})
        arr = np.asarray(track, dtype=float)
        metrics = vert.movement_height({0: arr})
        self.assertGreater(metrics['floor_change_per_1000'], 0)
        self.assertEqual(len(metrics['z_range']), 3)
        self.assertTrue(0.0 <= metrics['airborne'] <= 1.0)

    def test_vert_10hz_boundary_precision_and_win_parameter(self):
        # Uniform 10 Hz timestamps (e.g. 0.6 + 0.3 == 0.8999999999999999) must not drop
        # boundary samples inside [t_i - win/2, t_i + win/2].
        t = np.round(np.arange(100) / 10.0, 3)
        z = np.full(100, 100.0)
        z[9] = 24.0  # t=0.9 is exactly +0.3 s from t[6]=0.6 and -0.3 s from t[12]=1.2
        fz06 = vert.floor_z(t, z, win=0.6)
        self.assertEqual(fz06[6], 24.0)
        self.assertEqual(fz06[12], 24.0)

        # Synthetic 10 Hz Q2 flat-floor jump chain (v0=270, g=800, T=0.675 s, 0.1 s pause):
        # win=0.8 spans +/-0.4 s (9 samples) and suppresses 100% of flat jump apex lifts,
        # while default win=0.6 stays backward-compatible.
        t_chain = np.round(np.arange(120) / 10.0, 3)
        z_chain = np.full_like(t_chain, 24.0)
        t_jump = 2.0 * 270.0 / 800.0
        for k in range(10):
            t0 = 1.02 + k * (t_jump + 0.1)
            mask = (t_chain >= t0) & (t_chain < t0 + t_jump)
            tau = t_chain[mask] - t0
            z_chain[mask] = 24.0 + 270.0 * tau - 0.5 * 800.0 * tau * tau
        arr = np.column_stack([
            t_chain,
            np.zeros_like(t_chain),
            400.0 * t_chain,
            np.zeros_like(t_chain),
            z_chain,
            np.zeros_like(t_chain),
        ])
        m06 = vert.movement_height({0: arr})
        m08 = vert.movement_height({0: arr}, win=0.8)
        self.assertEqual(m08['floor_change_per_1000'], 0)
        self.assertGreater(m06['floor_change_per_1000'], 0)
        self.assertGreater(m08['airborne'], 0.4)

    def test_error_handling_rejects_corrupt_headers_and_flags(self):
        with tempfile.TemporaryDirectory() as td:
            bad_magic = Path(td) / 'bad.mvd2'
            bad_magic.write_bytes(b'NOTM\x00\x00')
            self.assertFalse(mvd2.is_mvd2(bad_magic))
            with self.assertRaisesRegex(ValueError, 'MVD2 magic'):
                mvd2.parse(bad_magic)

            bad_flags = Path(td) / 'badflags.mvd2'
            sd = _pack_serverdata(
                version=2013,
                flags=mvd2.MVF_EXTLIMITS_2,  # invalid without MVF_EXTLIMITS
                configstrings={mvd2.CS_REMAP_OLD.maxclients: '2'},
            )
            bad_flags.write_bytes(_build_mvd2([sd]))
            with self.assertRaisesRegex(ValueError, 'MVF_EXTLIMITS_2.*MVF_EXTLIMITS'):
                mvd2.parse(bad_flags)

            bad_ver = Path(td) / 'badver.mvd2'
            bad_ver.write_bytes(_build_mvd2([
                bytes([mvd2.MVD_SERVERDATA]) + struct.pack('<iH', mvd2.PROTOCOL_VERSION_MVD, 2008),
            ]))
            with self.assertRaisesRegex(ValueError, 'minor version'):
                mvd2.parse(bad_ver)

    @unittest.skipUnless(HAS_TRAFFIC_DEPS, 'numba and scipy required for Q2 demos/traffic.py integration')
    def test_demos_traffic_runs_on_q2_bsp38_and_mvd2_gz(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            brushes = _room_shell(0, 0, 0, 512, 512, 256)
            ents = [
                {'classname': 'worldspawn', 'message': 'q2_arena'},
                {'classname': 'info_player_start', 'origin': '64 64 24', 'angle': '0'},
                {'classname': 'info_player_deathmatch', 'origin': '64 448 24', 'angle': '0'},
                {'classname': 'info_player_deathmatch', 'origin': '448 64 24', 'angle': '180'},
                {'classname': 'weapon_rocketlauncher', 'origin': '128 128 16'},
                {'classname': 'weapon_railgun', 'origin': '384 128 16'},
                {'classname': 'item_armor_body', 'origin': '384 384 16'},
                {'classname': 'item_health_mega', 'origin': '128 384 16'},
            ]
            bsp = _write_q2_bsp(d, 'q2_arena.bsp', brushes, ents)
            csr = mvd2.CS_REMAP_NEW
            ps_flags = mvd2.MSG_PS_EXTENSIONS | mvd2.MSG_PS_EXTENSIONS_2 | mvd2.MSG_PS_MOREBITS
            cs = {
                csr.maxclients: '4',
                csr.models + 1: 'maps/q2_arena.bsp',
                csr.playerskins + 0: 'Alice\\male/grunt',
            }
            msgs = [
                _pack_serverdata(
                    version=2013,
                    flags=mvd2.MVF_EXTLIMITS | mvd2.MVF_EXTLIMITS_2,
                    configstrings=cs,
                    baseline_players=[
                        _pack_player_block(
                            0,
                            ps_flags=ps_flags,
                            pm_type=mvd2.PM_NORMAL,
                            origin_xy=(96 * 8, 96 * 8),
                            origin_z=24 * 8,
                            stats={mvd2.STAT_HEALTH: 100},
                        ),
                    ],
                ),
            ]
            for step in range(1, 12):
                msgs.append(bytes([mvd2.MVD_FRAME]) + _pack_frame_body([
                    _pack_player_block(0, ps_flags=ps_flags, origin_delta_xy=(24 * 8, 24 * 8)),
                ]))
            msgs[-1] += _pack_print('Timelimit hit.\n')

            demo = d / 'openffa_[q2_arena].mvd2.gz'
            demo.write_bytes(gzip.compress(_build_mvd2(msgs)))
            out_json = d / 'validation.json'

            # Plain DM / OpenFFA with no start print refuses silently falling back to whole-demo
            err_buf = io.StringIO()
            with redirect_stderr(err_buf), self.assertRaises(SystemExit) as caught:
                demo_traffic.main([str(bsp), str(demo), '--mode', 'OpenFFA', '--json', str(out_json)])
            self.assertEqual(caught.exception.code, 2)
            self.assertIn('--whole-demo', err_buf.getvalue())

            # --mode auto is rejected by demos/traffic.py (explicit mode required)
            auto_err = io.StringIO()
            with redirect_stderr(auto_err), self.assertRaises(SystemExit) as caught:
                demo_traffic.main([
                    str(bsp), str(demo), '--mode', 'auto', '--whole-demo', '--json', str(out_json),
                ])
            self.assertEqual(caught.exception.code, 2)
            self.assertIn("invalid mode 'auto'", auto_err.getvalue())

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = demo_traffic.main([
                    str(bsp), str(demo), '--mode', 'openffa', '--whole-demo', '--json', str(out_json),
                ])
            self.assertEqual(rc, 0)
            payload = json.loads(out_json.read_text(encoding='utf-8'))
            self.assertEqual(payload['mode'], 'OpenFFA')
            self.assertEqual(payload['checked_demos'], 1)
            self.assertGreater(payload['demos'][0]['coverage']['matched_player_seconds'], 0.0)
            self.assertEqual(payload['demos'][0]['parser_unknown'], {})

    @unittest.skipUnless(HAS_TRAFFIC_DEPS, 'numba and scipy required for Q2 demos/traffic.py windows')
    def test_q2_play_windows_opentdm_markers_and_chat_rejection(self):
        # OpenTDM Fight! / Match ended. (including Timelimit hit. Match ended.)
        prints = [
            (1.0, 'Alice: Fight!\n'),
            (5.0, 'Fight!\n'),
            (10.0, 'Bob: Match ended.\n'),
            (20.0, 'Fight!\n'),
            (60.0, 'Timelimit hit. Match ended.\n'),
        ]
        windows, source = demo_traffic.play_windows(prints, 70.0, 'OpenTDM')
        self.assertEqual(windows, [(20.0, 60.0)])
        self.assertEqual(source, 'parsed match windows')

        # OpenTDM timeout resume prints Fight! again after "Game resuming in ...": keep full match
        timeout_prints = [
            (15.0, 'Fight!\n'),
            (400.0, 'Game resuming in 10 seconds...\n'),
            (410.0, 'Fight!\n'),
            (800.0, 'Game resuming in 10 seconds...\n'),
            (810.0, 'Fight!\n'),
            (1220.0, 'Timelimit hit. Match ended.\n'),
        ]
        self.assertEqual(demo_traffic.play_windows(timeout_prints, 1230.0, 'OpenTDM')[0], [(15.0, 1220.0)])

        # Forfeit during resume countdown resets resuming so the next match's Fight! still counts
        forfeit_prints = [
            (15.0, 'Fight!\n'),
            (400.0, 'Game resuming in 10 seconds...\n'),
            (405.0, 'Match ended.\n'),
            (515.0, 'Fight!\n'),
            (1715.0, 'Timelimit hit. Match ended.\n'),
        ]
        self.assertEqual(
            demo_traffic.play_windows(forfeit_prints, 1730.0, 'OpenTDM')[0],
            [(15.0, 405.0), (515.0, 1715.0)],
        )

        # Countdown start also resets resuming, and chat "Game resuming..." is ignored
        countdown_and_chat = [
            (10.0, 'Game resuming in 10 seconds...\n'),
            (12.0, 'All players ready! Starting countdown...\n'),
            (20.0, 'Fight!\n'),
            (25.0, 'Bob: Game resuming in 10 seconds...\n'),
            (100.0, 'Match ended.\n'),
            (110.0, 'Bob: Game resuming in 10 seconds...\n'),
            (120.0, 'Fight!\n'),
            (200.0, 'Match ended.\n'),
        ]
        self.assertEqual(
            demo_traffic.play_windows(countdown_and_chat, 210.0, 'OpenTDM')[0],
            [(20.0, 100.0), (120.0, 200.0)],
        )

        # g_tie_mode 0 ends with "Tie game, N to M." and no "Match ended."
        tie_prints = [
            (15.0, 'Fight!\n'),
            (500.0, 'Alice: Tie game, 10 to 10.\n'),
            (1215.0, 'Tie game, 42 to 42.\n'),
            (1300.0, 'Fight!\n'),
            (1400.0, 'Tie game, -1 to -1.\n'),
        ]
        self.assertEqual(
            demo_traffic.play_windows(tie_prints, 1410.0, 'OpenTDM')[0],
            [(15.0, 1215.0), (1300.0, 1400.0)],
        )

        # QW KTX strings do not produce Q2 windows; player chat does not trigger windows
        for bad_prints in (
            [(5.0, 'Match has begun\n'), (50.0, 'Match is over\n')],
            [(5.0, 'Alice: Fight!\n'), (50.0, 'Match ended.\n')],
            [(50.0, 'MATCH COMPLETED!\n')],
            [(50.0, 'Fraglimit hit.\n')],
        ):
            with self.subTest(bad_prints=bad_prints):
                with self.assertRaisesRegex(ValueError, 'no complete match/round windows.*--whole-demo'):
                    demo_traffic.play_windows(bad_prints, 60.0, 'OpenTDM')

        # OpenTDM vote abort prints "Match aborted." immediately before TDM_EndMatch()
        # (same timestamp); aborted matches must be excluded while later completed matches pass.
        abort_prints = [
            (10.0, 'Fight!\n'),
            (45.0, 'Match aborted.\n'),
            (45.0, 'Tie game, 0 to 0.\n'),
            (80.0, 'Fight!\n'),
            (95.0, 'Alice: Match aborted.\n'),  # player chat must not abort match
            (180.0, 'Scores are tied 2 - 2, adding 2 minutes overtime.\n'),
            (300.0, 'Scores are tied 2 - 2, entering Sudden Death!\n'),
            (312.0, 'Timelimit hit. Match ended.\n'),
        ]
        self.assertEqual(
            demo_traffic.play_windows(abort_prints, 320.0, 'OpenTDM')[0],
            [(80.0, 312.0)],
        )

        # Standalone aborted match refuses as incomplete
        with self.assertRaisesRegex(ValueError, 'no complete match/round windows'):
            demo_traffic.play_windows(
                [(10.0, 'Fight!\n'), (25.0, 'Match aborted.\n'), (25.0, 'Timelimit hit. Match ended.\n')],
                30.0,
                'OpenTDM',
            )

        # OpenTDM admin break prints "<admin> has ended the match." immediately before TDM_EndMatch();
        # excluded consistently with vote abort, while player chat spoofing is ignored.
        break_prints = [
            (10.0, 'Fight!\n'),
            (40.0, 'Admin has ended the match.\n'),
            (40.0, 'Timelimit hit. Match ended.\n'),
            (70.0, 'All players ready! Starting countdown (10 secs)...\n'),
            (80.0, 'Fight!\n'),
            (95.0, 'Alice: Admin has ended the match.\n'),
            (96.0, 'Alice: has ended the match.\n'),
            (200.0, 'Timelimit hit. Match ended.\n'),
        ]
        self.assertEqual(
            demo_traffic.play_windows(break_prints, 210.0, 'OpenTDM')[0],
            [(80.0, 200.0)],
        )
        with self.assertRaisesRegex(ValueError, 'no complete match/round windows'):
            demo_traffic.play_windows(
                [(10.0, 'Fight!\n'), (25.0, 'Admin Bob has ended the match.\n'), (25.0, 'Tie game, 0 to 0.\n')],
                30.0,
                'OpenTDM',
            )

        # Real OpenTDM empty-server cancel (with countdown before the next Fight!) excludes
        # the canceled match and keeps the subsequent completed match; standalone cancel refuses.
        cancel_prints = [
            (10.0, 'Fight!\n'),
            (40.0, 'Game resuming in 10 seconds. Match time remaining: 9:30\n'),
            (45.0, 'Match canceled, no players remaining.\n'),
            (80.0, 'All players ready! Starting countdown (10 secs)...\n'),
            (90.0, 'Fight!\n'),
            (190.0, 'Timelimit hit. Match ended.\n'),
        ]
        self.assertEqual(
            demo_traffic.play_windows(cancel_prints, 200.0, 'OpenTDM')[0],
            [(90.0, 190.0)],
        )
        with self.assertRaisesRegex(ValueError, 'no complete match/round windows'):
            demo_traffic.play_windows(
                [(10.0, 'Fight!\n'), (45.0, 'Match canceled, no players remaining.\n')],
                50.0,
                'OpenTDM',
            )
        # Defensive check: even without a countdown print (e.g. truncated/non-standard stream),
        # empty-server cancel clears both active_start and resuming on its own.
        cancel_no_countdown = [
            (10.0, 'Fight!\n'),
            (40.0, 'Game resuming in 10 seconds. Match time remaining: 9:30\n'),
            (45.0, 'Match canceled, no players remaining.\n'),
            (90.0, 'Fight!\n'),
            (190.0, 'Timelimit hit. Match ended.\n'),
        ]
        self.assertEqual(
            demo_traffic.play_windows(cancel_no_countdown, 200.0, 'OpenTDM')[0],
            [(90.0, 190.0)],
        )

    @unittest.skipUnless(HAS_TRAFFIC_DEPS, 'numba and scipy required for Q2 OpenTDM timeout freeze test')
    def test_opentdm_timeout_pm_freeze_excluded_from_occupancy(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            brushes = _room_shell(0, 0, 0, 512, 512, 256)
            ents = [
                {'classname': 'worldspawn', 'message': 'q2_timeout'},
                {'classname': 'info_player_start', 'origin': '64 64 24', 'angle': '0'},
                {'classname': 'info_player_deathmatch', 'origin': '64 448 24', 'angle': '0'},
                {'classname': 'weapon_rocketlauncher', 'origin': '128 128 16'},
                {'classname': 'weapon_railgun', 'origin': '384 128 16'},
            ]
            bsp = _write_q2_bsp(d, 'q2_timeout.bsp', brushes, ents)
            csr = mvd2.CS_REMAP_OLD
            cs = {
                csr.maxclients: '4',
                csr.models + 1: 'maps/q2_timeout.bsp',
                csr.playerskins + 0: 'Alice\\male/grunt',
            }
            # Frames 0..3: PM_NORMAL (t=0.0..0.3), frames 4..7: PM_FREEZE timeout (t=0.4..0.7),
            # frames 8..10: PM_NORMAL after resume Fight! (t=0.8..1.0)
            msgs = [
                _pack_serverdata(
                    version=2010,
                    configstrings=cs,
                    baseline_players=[
                        _pack_player_block(
                            0, pm_type=mvd2.PM_NORMAL,
                            origin_xy=(128 * 8, 128 * 8), origin_z=24 * 8,
                            stats={mvd2.STAT_HEALTH: 100},
                        ),
                    ],
                ) + _pack_print('Fight!\n'),
            ]
            for step in range(1, 11):
                pm = mvd2.PM_FREEZE if 4 <= step <= 7 else mvd2.PM_NORMAL
                frame = bytes([mvd2.MVD_FRAME]) + _pack_frame_body([
                    _pack_player_block(
                        0, pm_type=pm,
                        origin_xy=((128 + step * 8) * 8, 128 * 8), origin_z=24 * 8,
                    ),
                ])
                if step == 4:
                    frame += _pack_print('Alice called a time out. Match will resume automatically in 0:30.\n')
                elif step == 6:
                    frame += _pack_print('Game resuming in 10 seconds. Match time remaining: 0:08\n')
                elif step == 8:
                    frame += _pack_print('Fight!\n')
                elif step == 10:
                    frame += _pack_print('Timelimit hit. Match ended.\n')
                msgs.append(frame)

            demo = d / 'timeout_freeze.mvd2'
            demo.write_bytes(_build_mvd2(msgs))
            report = trafficprofile.traffic_profile(bsp, mode='OpenTDM')
            res = demo_traffic.validate(report, [demo])
            rec = res['demos'][0]
            self.assertEqual(rec['windows'], [(0.0, 1.0)])
            # Only intervals (0.0..0.3) = 0.3s and (0.8..1.0) = 0.2s have both endpoints PM_NORMAL
            self.assertAlmostEqual(rec['coverage']['eligible_player_seconds'], 0.5, places=3)
            self.assertEqual(rec['coverage']['matched_fraction'], 1.0)

    @unittest.skipUnless(HAS_TRAFFIC_DEPS, 'numba and scipy required for Q2 OpenTDM occupancy integration')
    def test_opentdm_skin_teams_default_and_explicit_filter(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            brushes = _room_shell(0, 0, 0, 512, 512, 256)
            ents = [
                {'classname': 'worldspawn', 'message': 'q2_tdm'},
                {'classname': 'info_player_start', 'origin': '64 64 24', 'angle': '0'},
                {'classname': 'info_player_deathmatch', 'origin': '64 448 24', 'angle': '0'},
                {'classname': 'weapon_rocketlauncher', 'origin': '128 128 16'},
                {'classname': 'weapon_railgun', 'origin': '384 128 16'},
                {'classname': 'item_armor_body', 'origin': '384 384 16'},
                {'classname': 'item_health_mega', 'origin': '128 384 16'},
            ]
            bsp = _write_q2_bsp(d, 'q2_tdm.bsp', brushes, ents)
            csr = mvd2.CS_REMAP_OLD
            cs = {
                csr.maxclients: '4',
                csr.models + 1: 'maps/q2_tdm.bsp',
                csr.playerskins + 0: 'Alice\\male/grunt',
                csr.playerskins + 1: 'Bob\\female/jezebel',
            }
            msgs = [
                _pack_serverdata(
                    version=2010,
                    configstrings=cs,
                    baseline_players=[
                        _pack_player_block(
                            0, pm_type=mvd2.PM_NORMAL,
                            origin_xy=(96 * 8, 96 * 8), origin_z=24 * 8,
                            stats={mvd2.STAT_HEALTH: 100},
                        ),
                        _pack_player_block(
                            1, pm_type=mvd2.PM_NORMAL,
                            origin_xy=(384 * 8, 96 * 8), origin_z=24 * 8,
                            stats={mvd2.STAT_HEALTH: 100},
                        ),
                    ],
                ) + _pack_print('Fight!\n'),
            ]
            for step in range(1, 8):
                msgs.append(bytes([mvd2.MVD_FRAME]) + _pack_frame_body([
                    _pack_player_block(0, origin_xy=((96 + step * 16) * 8, 96 * 8), origin_z=24 * 8),
                    _pack_player_block(1, origin_xy=((384 - step * 16) * 8, 96 * 8), origin_z=24 * 8),
                ]))
            msgs[-1] += _pack_print('Timelimit hit. Match ended.\n')

            demo = d / 'opentdm.mvd2'
            demo.write_bytes(_build_mvd2(msgs))
            report = trafficprofile.traffic_profile(bsp, mode='OpenTDM')

            # Default OpenTDM includes all named players regardless of team skin
            res_all = demo_traffic.validate(report, [demo])
            cov_all = res_all['demos'][0]['coverage']
            self.assertIsNone(res_all['team_filter'])
            self.assertEqual(cov_all['included_players'], 2)
            self.assertEqual(cov_all['excluded_players'], 0)
            self.assertGreater(cov_all['matched_player_seconds'], 0.0)

            # Explicit --teams selects specific OpenTDM skins
            res_one = demo_traffic.validate(report, [demo], teams='male/grunt')
            cov_one = res_one['demos'][0]['coverage']
            self.assertEqual(res_one['team_filter'], ['male/grunt'])
            self.assertEqual(cov_one['included_players'], 1)
            self.assertEqual(cov_one['excluded_teams'], {'female/jezebel': 1})

            res_both = demo_traffic.validate(report, [demo], teams='male/grunt,female/jezebel')
            self.assertEqual(res_both['team_filter'], ['female/jezebel', 'male/grunt'])
            self.assertEqual(res_both['demos'][0]['coverage']['included_players'], 2)

    @unittest.skipUnless(HAS_TRAFFIC_DEPS, 'numba and scipy required for Q2 multi-map traffic filtering')
    def test_mvd2_map_change_filters_to_matching_bsp_and_refuses_wrong_map(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            brushes = _room_shell(0, 0, 0, 512, 512, 256)
            ents = [
                {'classname': 'worldspawn', 'message': 'q2_arena'},
                {'classname': 'info_player_start', 'origin': '64 64 24', 'angle': '0'},
                {'classname': 'info_player_deathmatch', 'origin': '64 448 24', 'angle': '0'},
                {'classname': 'weapon_rocketlauncher', 'origin': '128 128 16'},
                {'classname': 'weapon_railgun', 'origin': '384 128 16'},
            ]
            bsp = _write_q2_bsp(d, 'q2_arena.bsp', brushes, ents)
            report = trafficprofile.traffic_profile(bsp, mode='OpenFFA')

            csr = mvd2.CS_REMAP_OLD
            # Segment 1: q2_arena (t=0.0..0.5), inside room bounds
            msgs = [
                _pack_serverdata(
                    version=2010,
                    configstrings={
                        csr.maxclients: '4',
                        csr.models + 1: 'maps/q2_arena.bsp',
                        csr.playerskins + 0: 'Alice\\male/grunt',
                    },
                    baseline_players=[
                        _pack_player_block(
                            0, pm_type=mvd2.PM_NORMAL,
                            origin_xy=(96 * 8, 96 * 8), origin_z=24 * 8,
                            stats={mvd2.STAT_HEALTH: 100},
                        ),
                    ],
                ),
            ]
            for step in range(1, 6):
                msgs.append(bytes([mvd2.MVD_FRAME]) + _pack_frame_body([
                    _pack_player_block(0, origin_xy=((96 + step * 16) * 8, 96 * 8), origin_z=24 * 8),
                ]))
            # Segment 2: q2_other (t=0.6..1.1), far outside q2_arena bounds and different player name
            msgs.append(
                _pack_serverdata(
                    version=2010,
                    configstrings={
                        csr.maxclients: '4',
                        csr.models + 1: 'maps/q2_other.bsp',
                        csr.playerskins + 0: 'Other\\female/athena',
                    },
                    baseline_players=[
                        _pack_player_block(
                            0, pm_type=mvd2.PM_NORMAL,
                            origin_xy=(2000 * 8, 2000 * 8), origin_z=24 * 8,
                            stats={mvd2.STAT_HEALTH: 100},
                        ),
                    ],
                )
            )
            for step in range(1, 6):
                msgs.append(bytes([mvd2.MVD_FRAME]) + _pack_frame_body([
                    _pack_player_block(0, origin_xy=((2000 + step * 16) * 8, 2000 * 8), origin_z=24 * 8),
                ]))

            multi_demo = d / 'mapchange_no_tag.mvd2'
            multi_demo.write_bytes(_build_mvd2(msgs))

            # Only q2_arena segment (0.0..0.5) is projected; q2_other never degrades matched_fraction
            res = demo_traffic.validate(report, [multi_demo], whole_demo=True)
            rec = res['demos'][0]
            self.assertEqual(rec['windows'], [(0.0, 0.5)])
            self.assertIn('q2_arena segments only', rec['window_source'])
            self.assertAlmostEqual(rec['coverage']['eligible_player_seconds'], 0.5, places=3)
            self.assertEqual(rec['coverage']['matched_fraction'], 1.0)

            # Explicit interval entirely inside q2_other is rejected
            with self.assertRaisesRegex(ValueError, 'does not overlap any q2_arena segment'):
                demo_traffic.validate(report, [multi_demo], start=0.7, end=1.0)

            # Single-map wrong-map demo without filename tag is rejected by embedded segment map
            wrong_demo = d / 'unlabeled.mvd2'
            wrong_demo.write_bytes(_build_mvd2([msgs[6], msgs[7]]))
            with self.assertRaisesRegex(ValueError, 'demo map\\(s\\) \\(q2_other\\) do not match BSP name q2_arena'):
                demo_traffic.validate(report, [wrong_demo], whole_demo=True)


if __name__ == '__main__':
    unittest.main()
