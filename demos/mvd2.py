"""Q2PRO .mvd2 / .mvd2.gz demo reader for Quake 2 demo analysis.

Reads Q2PRO multi-view demos (magic ``MVD2``, raw or gzip-compressed), MVD
protocol 37, minor versions 2009 through 2013, covering both the legacy wire
layout (versions 2009–2011 without extended limits; int16 coords, uint32 stat
masks, legacy configstring table) and the extended layouts (``MVF_EXTLIMITS`` /
``MVF_EXTLIMITS_2`` / version 2013 player fog; 23-bit delta coords, varint64
stat masks, 3-byte PPS flags, extended configstring table). State is fully reset
on every ``mvd_serverdata`` (including map changes within a recording).

Player positions, health, armor, weapon viewmodel (``gunindex``), and dead flag
are decoded from ``svc_playerinfo`` deltas inside ``mvd_frame`` (and the
``mvd_serverdata`` baseline frame). The un-length-prefixed entity delta section
(``svc_packetentities`` / ``MSG_ParseEntityBits`` + ``MSG_ParseDeltaEntity``)
is fully parsed to keep framing aligned for trailing opcodes in the same frame
message (such as ``mvd_print``, ``mvd_configstring``, and ``mvd_unicast``), but
item pickup events are not extracted from entity deltas.

The current weapon is reported as ``'unknown'`` unless the recording preserves
``gunindex`` (``sv_mvd_nogun 0``) and resolves to a non-empty model configstring.

Public entry point ``parse(path)`` returns the same 6-tuple shape as
``demos/mvd.py`` so ``demos/vert.py`` and ``demos/traffic.py`` consume it
directly::

    players, track, prints, stats, unknown, duration = parse(path)
"""
from dataclasses import dataclass
import argparse
import gzip
from pathlib import Path
import struct
import sys

# Framing & protocol constants (q2pro inc/common/protocol.h, inc/shared/shared.h)
MVD_MAGIC = b'MVD2'
GZIP_MAGIC = b'\x1f\x8b'
MAX_MSGLEN = 0x8000
BASE_FRAMERATE = 10.0

PROTOCOL_VERSION_MVD = 37
PROTOCOL_VERSION_MVD_MINIMUM = 2009
PROTOCOL_VERSION_MVD_DEFAULT = 2010
PROTOCOL_VERSION_MVD_EXTENDED_LIMITS = 2011
PROTOCOL_VERSION_MVD_EXTENDED_LIMITS_2 = 2012
PROTOCOL_VERSION_MVD_PLAYERFOG = 2013
PROTOCOL_VERSION_MVD_CURRENT = 2013

SVCMD_BITS = 5
SVCMD_MASK = (1 << SVCMD_BITS) - 1

# mvd_ops_t
MVD_BAD = 0
MVD_NOP = 1
MVD_DISCONNECT = 2
MVD_RECONNECT = 3
MVD_SERVERDATA = 4
MVD_CONFIGSTRING = 5
MVD_FRAME = 6
MVD_FRAME_NODELTA = 7
MVD_UNICAST = 8
MVD_UNICAST_R = 9
MVD_MULTICAST_ALL = 10
MVD_MULTICAST_PHS = 11
MVD_MULTICAST_PVS = 12
MVD_MULTICAST_ALL_R = 13
MVD_MULTICAST_PHS_R = 14
MVD_MULTICAST_PVS_R = 15
MVD_SOUND = 16
MVD_PRINT = 17
MVD_STUFFTEXT = 18

# svc_ops_t subset parsed inside mvd_unicast (q2pro src/server/mvd/parse.c)
SVC_LAYOUT = 4
SVC_PRINT = 10
SVC_STUFFTEXT = 11
SVC_CONFIGSTRING = 13

# mvd_flags_t
MVF_NOMSGS = 1 << 0
MVF_SINGLEPOV = 1 << 1
MVF_EXTLIMITS = 1 << 2
MVF_EXTLIMITS_2 = 1 << 3

# Internal delta-coding flag bits (matching q2pro msgPsFlags_t / msgEsFlags_t)
MSG_PS_EXTENSIONS = 1 << 0
MSG_PS_EXTENSIONS_2 = 1 << 1
MSG_PS_MOREBITS = 1 << 2

MSG_ES_UMASK = 1 << 0
MSG_ES_BEAMORIGIN = 1 << 1
MSG_ES_SHORTANGLES = 1 << 2
MSG_ES_LONGSOLID = 1 << 3
MSG_ES_EXTENSIONS = 1 << 4
MSG_ES_EXTENSIONS_2 = 1 << 5

# PPS_* playerstate bits
PPS_M_TYPE = 1 << 0
PPS_M_ORIGIN = 1 << 1
PPS_M_ORIGIN2 = 1 << 2
PPS_VIEWOFFSET = 1 << 3
PPS_VIEWANGLES = 1 << 4
PPS_VIEWANGLE2 = 1 << 5
PPS_KICKANGLES = 1 << 6
PPS_BLEND = 1 << 7
PPS_FOV = 1 << 8
PPS_WEAPONINDEX = 1 << 9
PPS_WEAPONFRAME = 1 << 10
PPS_GUNOFFSET = 1 << 11
PPS_GUNANGLES = 1 << 12
PPS_RDFLAGS = 1 << 13
PPS_STATS = 1 << 14
PPS_MOREBITS = 1 << 15   # == PPS_REMOVE for pre-2013 / non-MOREBITS demos
PPS_REMOVE = 1 << 16
PPS_FOG = 1 << 17

# FOG_BIT_* (2013 player fog)
FOG_BIT_COLOR = 1 << 0
FOG_BIT_DENSITY = 1 << 1
FOG_BIT_HEIGHT_DENSITY = 1 << 2
FOG_BIT_HEIGHT_FALLOFF = 1 << 3
FOG_BIT_HEIGHT_START_COLOR = 1 << 4
FOG_BIT_HEIGHT_END_COLOR = 1 << 5
FOG_BIT_HEIGHT_START_DIST = 1 << 6
FOG_BIT_HEIGHT_END_DIST = 1 << 7

# Entity delta U_* bits
U_ORIGIN1 = 1 << 0
U_ORIGIN2 = 1 << 1
U_ANGLE2 = 1 << 2
U_ANGLE3 = 1 << 3
U_FRAME8 = 1 << 4
U_EVENT = 1 << 5
U_REMOVE = 1 << 6
U_MOREBITS1 = 1 << 7
U_NUMBER16 = 1 << 8
U_ORIGIN3 = 1 << 9
U_ANGLE1 = 1 << 10
U_MODEL = 1 << 11
U_RENDERFX8 = 1 << 12
U_ANGLE16 = 1 << 13
U_EFFECTS8 = 1 << 14
U_MOREBITS2 = 1 << 15
U_SKIN8 = 1 << 16
U_FRAME16 = 1 << 17
U_RENDERFX16 = 1 << 18
U_EFFECTS16 = 1 << 19
U_MODEL2 = 1 << 20
U_MODEL3 = 1 << 21
U_MODEL4 = 1 << 22
U_MOREBITS3 = 1 << 23
U_OLDORIGIN = 1 << 24
U_SKIN16 = 1 << 25
U_SOUND = 1 << 26
U_SOLID = 1 << 27
U_MODEL16 = 1 << 28
U_MOREFX8 = 1 << 29
U_ALPHA = 1 << 30
U_MOREBITS4 = 1 << 31
U_SCALE = 1 << 32
U_MOREFX16 = 1 << 33
U_SKIN32 = U_SKIN8 | U_SKIN16
U_EFFECTS32 = U_EFFECTS8 | U_EFFECTS16
U_RENDERFX32 = U_RENDERFX8 | U_RENDERFX16
U_MOREFX32 = U_MOREFX8 | U_MOREFX16

# Sound flags
SND_VOLUME = 1 << 0
SND_ATTENUATION = 1 << 1
SND_POS = 1 << 2
SND_ENT = 1 << 3
SND_OFFSET = 1 << 4
SND_INDEX16 = 1 << 5

MAX_CLIENTS = 256
CLIENTNUM_NONE = MAX_CLIENTS - 1
MAX_STATS_OLD = 32
MAX_STATS_NEW = 64

# Player movement types (pmtype_t)
PM_NORMAL = 0
PM_SPECTATOR = 1
PM_DEAD = 2
PM_GIB = 3
PM_FREEZE = 4

# Core stat indices shared across Q2PRO and id-derived Q2 mods
STAT_HEALTH = 1
STAT_AMMO = 3
STAT_ARMOR = 5

# Standard Q2 view-weapon model substrings -> canonical weapon name
_VIEW_WEAPON_MODELS = (
    ('v_shotg2', 'supershotgun'),
    ('v_shotg', 'shotgun'),
    ('v_blast', 'blaster'),
    ('v_machn', 'machinegun'),
    ('v_chain', 'chaingun'),
    ('v_handgr', 'grenades'),
    ('v_launch', 'grenadelauncher'),
    ('v_rocket', 'rocketlauncher'),
    ('v_hyperb', 'hyperblaster'),
    ('v_rail', 'railgun'),
    ('v_bfg', 'bfg'),
    ('grapple', 'grapple'),
)


@dataclass(frozen=True)
class _CsRemap:
    extended: bool
    max_edicts: int
    max_models: int
    max_sounds: int
    max_images: int
    airaccel: int
    maxclients: int
    mapchecksum: int
    models: int
    sounds: int
    images: int
    lights: int
    items: int
    playerskins: int
    general: int
    end: int


CS_REMAP_OLD = _CsRemap(
    extended=False,
    max_edicts=1024,
    max_models=256,
    max_sounds=256,
    max_images=256,
    airaccel=29,
    maxclients=30,
    mapchecksum=31,
    models=32,
    sounds=288,
    images=544,
    lights=800,
    items=1056,
    playerskins=1312,
    general=1568,
    end=2080,
)

CS_REMAP_NEW = _CsRemap(
    extended=True,
    max_edicts=8192,
    max_models=8192,
    max_sounds=2048,
    max_images=2048,
    airaccel=59,
    maxclients=60,
    mapchecksum=61,
    models=62,
    sounds=8254,
    images=10302,
    lights=12350,
    items=12606,
    playerskins=12862,
    general=13118,
    end=13630,
)


def _sign_extend(value, bits):
    sign = 1 << (bits - 1)
    return (value & (sign - 1)) - (value & sign)


def q2str(text):
    """Strip Quake 2 high-bit console characters and control codes except newlines."""
    out = []
    for ch in text:
        c = ord(ch) & 0x7F
        if c == 10 or 32 <= c < 127:
            out.append(chr(c))
    return ''.join(out)


class _Reader:
    __slots__ = ('b', 'p', 'n')

    def __init__(self, buf):
        self.b = buf
        self.p = 0
        self.n = len(buf)

    def left(self):
        return self.n - self.p

    def _need(self, count):
        if self.p + count > self.n:
            raise ValueError(f'read past end of message (need {count}, have {self.n - self.p})')

    def u8(self):
        self._need(1)
        v = self.b[self.p]
        self.p += 1
        return v

    def s8(self):
        self._need(1)
        v = struct.unpack_from('<b', self.b, self.p)[0]
        self.p += 1
        return v

    def u16(self):
        self._need(2)
        v = struct.unpack_from('<H', self.b, self.p)[0]
        self.p += 2
        return v

    def s16(self):
        self._need(2)
        v = struct.unpack_from('<h', self.b, self.p)[0]
        self.p += 2
        return v

    def u32(self):
        self._need(4)
        v = struct.unpack_from('<I', self.b, self.p)[0]
        self.p += 4
        return v

    def i32(self):
        self._need(4)
        v = struct.unpack_from('<i', self.b, self.p)[0]
        self.p += 4
        return v

    def read_bytes(self, count):
        self._need(count)
        end = self.p + count
        chunk = self.b[self.p:end]
        self.p = end
        return chunk

    def string(self):
        end = self.b.find(0, self.p)
        if end < 0:
            raise ValueError('unterminated string in MVD2 message')
        raw = self.b[self.p:end]
        self.p = end + 1
        return raw.decode('latin-1')

    def varint64(self):
        v = 0
        bits = 0
        while True:
            c = self.u8()
            v |= (c & 0x7F) << bits
            bits += 7
            if not (c & 0x80) or bits >= 64:
                break
        return v

    def delta_int23(self, cur):
        v = self.u16()
        if v & 1:
            v |= self.u8() << 16
            return _sign_extend(v >> 1, 23)
        return cur + _sign_extend(v >> 1, 15)

    def delta_coord(self, cur):
        v = self.u16()
        if v & 1:
            v |= self.u8() << 16
            return _sign_extend(v >> 1, 23) / 8.0
        return cur + _sign_extend(v >> 1, 15) / 8.0

    def ext_coord(self):
        v = self.u16()
        if v & 1:
            v |= self.u8() << 16
            return _sign_extend(v >> 1, 23) / 8.0
        return _sign_extend(v >> 1, 15) / 8.0


class _PlayerSlot:
    __slots__ = ('inuse', 'pm_type', 'origin', 'gunindex', 'stats', 'name', 'skin', 'team')

    def __init__(self):
        self.inuse = False
        self.pm_type = PM_NORMAL
        self.origin = [0, 0, 0]   # integer 1/8 world units (matching pmove.origin)
        self.gunindex = 0
        self.stats = {}
        self.name = ''
        self.skin = ''
        self.team = ''


class _EntityState:
    __slots__ = ('origin',)

    def __init__(self):
        self.origin = [0.0, 0.0, 0.0]


def _team_from_skin(skin):
    """Infer team name from standard Q2 CTF skins, falling back to the skin string itself."""
    cleaned = skin.strip() if skin else ''
    if not cleaned:
        return ''
    tail = cleaned.rsplit('/', 1)[-1].strip().casefold()
    if tail in ('ctf_r', 'red'):
        return 'red'
    if tail in ('ctf_b', 'blue'):
        return 'blue'
    return cleaned


def _parse_playerskin(value):
    """Parse ``name\\skin`` playerskin configstring into ``(name, skin, team)``."""
    if not value:
        return '', '', ''
    if '\\' in value:
        raw_name, raw_skin = value.split('\\', 1)
    else:
        raw_name, raw_skin = value, ''
    # Some mods append extra backslash fields after skin (e.g., name\model/skin\...)
    if '\\' in raw_skin:
        raw_skin = raw_skin.split('\\', 1)[0]
    name = q2str(raw_name)
    skin = q2str(raw_skin)
    return name, skin, _team_from_skin(skin)


def weapon_from_gunindex(gunindex, configstrings, csr):
    """Resolve view-weapon model index to a weapon name, or ``'unknown'``."""
    if not gunindex or gunindex < 0:
        return 'unknown'
    model = configstrings.get(csr.models + gunindex, '').strip()
    if not model:
        return 'unknown'
    low = model.casefold()
    for needle, weapon in _VIEW_WEAPON_MODELS:
        if needle in low:
            return weapon
    return q2str(model)


def _read_blend(r, ps_flags):
    if ps_flags & MSG_PS_EXTENSIONS_2:
        bflags = r.u8()
        for bit in range(8):
            if bflags & (1 << bit):
                r.u8()
    else:
        r.read_bytes(4)


def _read_fog(r):
    fbits = r.u8()
    if fbits & FOG_BIT_COLOR:
        r.read_bytes(3)
    if fbits & FOG_BIT_DENSITY:
        r.u16()
        r.u16()
    if fbits & FOG_BIT_HEIGHT_DENSITY:
        r.u16()
    if fbits & FOG_BIT_HEIGHT_FALLOFF:
        r.u16()
    if fbits & FOG_BIT_HEIGHT_START_COLOR:
        r.read_bytes(3)
    if fbits & FOG_BIT_HEIGHT_END_COLOR:
        r.read_bytes(3)
    if fbits & FOG_BIT_HEIGHT_START_DIST:
        r.ext_coord()
    if fbits & FOG_BIT_HEIGHT_END_DIST:
        r.ext_coord()


def _parse_delta_playerstate(r, slot, bits, ps_flags, t, num, stats_out, record_stats=True):
    """Port of q2pro ``MSG_ParseDeltaPlayerstate_Packet`` (src/common/msg.c)."""
    if bits & PPS_M_TYPE:
        slot.pm_type = r.u8()

    if ps_flags & MSG_PS_EXTENSIONS_2:
        if bits & PPS_M_ORIGIN:
            slot.origin[0] = r.delta_int23(slot.origin[0])
            slot.origin[1] = r.delta_int23(slot.origin[1])
        if bits & PPS_M_ORIGIN2:
            slot.origin[2] = r.delta_int23(slot.origin[2])
    else:
        if bits & PPS_M_ORIGIN:
            slot.origin[0] = r.s16()
            slot.origin[1] = r.s16()
        if bits & PPS_M_ORIGIN2:
            slot.origin[2] = r.s16()

    if bits & PPS_VIEWOFFSET:
        r.read_bytes(3)
    if bits & PPS_VIEWANGLES:
        r.read_bytes(4)
    if bits & PPS_VIEWANGLE2:
        r.read_bytes(2)
    if bits & PPS_KICKANGLES:
        r.read_bytes(3)

    if bits & PPS_WEAPONINDEX:
        slot.gunindex = r.u16() if (ps_flags & MSG_PS_EXTENSIONS) else r.u8()
    if bits & PPS_WEAPONFRAME:
        r.u8()
    if bits & PPS_GUNOFFSET:
        r.read_bytes(3)
    if bits & PPS_GUNANGLES:
        r.read_bytes(3)

    if bits & PPS_BLEND:
        _read_blend(r, ps_flags)
    if bits & PPS_FOG:
        _read_fog(r)
    if bits & PPS_FOV:
        r.u8()
    if bits & PPS_RDFLAGS:
        r.u8()

    if bits & PPS_STATS:
        if ps_flags & MSG_PS_EXTENSIONS_2:
            statbits = r.varint64()
            numstats = MAX_STATS_NEW
        else:
            statbits = r.u32()
            numstats = MAX_STATS_OLD
        if statbits:
            t_round = round(t, 3)
            for idx in range(numstats):
                if statbits & (1 << idx):
                    val = r.s16()
                    slot.stats[idx] = val
                    if record_stats:
                        stats_out.append((t_round, num, idx, val))


def _parse_entity_bits(r, es_flags):
    """Port of q2pro ``MSG_ParseEntityBits`` (src/common/msg.c)."""
    total = r.u8()
    if total & U_MOREBITS1:
        total |= r.u8() << 8
    if total & U_MOREBITS2:
        total |= r.u8() << 16
    if total & U_MOREBITS3:
        total |= r.u8() << 24
    if (es_flags & MSG_ES_EXTENSIONS) and (total & U_MOREBITS4):
        total |= r.u8() << 32
    number = r.u16() if (total & U_NUMBER16) else r.u8()
    return number, total


def _parse_delta_entity(r, ent, bits, es_flags):
    """Port of q2pro ``MSG_ParseDeltaEntity`` (src/common/msg.c) to advance cleanly."""
    if not bits:
        return

    if (es_flags & MSG_ES_EXTENSIONS) and (bits & U_MODEL16):
        if bits & U_MODEL:
            r.u16()
        if bits & U_MODEL2:
            r.u16()
        if bits & U_MODEL3:
            r.u16()
        if bits & U_MODEL4:
            r.u16()
    else:
        if bits & U_MODEL:
            r.u8()
        if bits & U_MODEL2:
            r.u8()
        if bits & U_MODEL3:
            r.u8()
        if bits & U_MODEL4:
            r.u8()

    if bits & U_FRAME8:
        r.u8()
    if bits & U_FRAME16:
        r.u16()

    if (bits & U_SKIN32) == U_SKIN32:
        r.u32()
    elif bits & U_SKIN8:
        r.u8()
    elif bits & U_SKIN16:
        r.u16()

    if (bits & U_EFFECTS32) == U_EFFECTS32:
        r.u32()
    elif bits & U_EFFECTS8:
        r.u8()
    elif bits & U_EFFECTS16:
        r.u16()

    if (bits & U_RENDERFX32) == U_RENDERFX32:
        r.u32()
    elif bits & U_RENDERFX8:
        r.u8()
    elif bits & U_RENDERFX16:
        r.u16()

    if es_flags & MSG_ES_EXTENSIONS_2:
        if bits & U_ORIGIN1:
            ent.origin[0] = r.delta_coord(ent.origin[0])
        if bits & U_ORIGIN2:
            ent.origin[1] = r.delta_coord(ent.origin[1])
        if bits & U_ORIGIN3:
            ent.origin[2] = r.delta_coord(ent.origin[2])
    else:
        if bits & U_ORIGIN1:
            ent.origin[0] = r.s16() / 8.0
        if bits & U_ORIGIN2:
            ent.origin[1] = r.s16() / 8.0
        if bits & U_ORIGIN3:
            ent.origin[2] = r.s16() / 8.0

    if (es_flags & MSG_ES_SHORTANGLES) and (bits & U_ANGLE16):
        if bits & U_ANGLE1:
            r.s16()
        if bits & U_ANGLE2:
            r.s16()
        if bits & U_ANGLE3:
            r.s16()
    else:
        if bits & U_ANGLE1:
            r.s8()
        if bits & U_ANGLE2:
            r.s8()
        if bits & U_ANGLE3:
            r.s8()

    if bits & U_OLDORIGIN:
        if es_flags & MSG_ES_EXTENSIONS_2:
            r.ext_coord()
            r.ext_coord()
            r.ext_coord()
        else:
            r.read_bytes(6)

    if bits & U_SOUND:
        if es_flags & MSG_ES_EXTENSIONS:
            w = r.u16()
            if w & 0x4000:
                r.u8()
            if w & 0x8000:
                r.u8()
        else:
            r.u8()

    if bits & U_EVENT:
        r.u8()

    if bits & U_SOLID:
        if es_flags & MSG_ES_LONGSOLID:
            r.u32()
        else:
            r.u16()

    if es_flags & MSG_ES_EXTENSIONS:
        if (bits & U_MOREFX32) == U_MOREFX32:
            r.u32()
        elif bits & U_MOREFX8:
            r.u8()
        elif bits & U_MOREFX16:
            r.u16()
        if bits & U_ALPHA:
            r.u8()
        if bits & U_SCALE:
            r.u8()


def _read_demo_bytes(path):
    raw = Path(path).read_bytes()
    if raw[:2] == GZIP_MAGIC:
        raw = gzip.decompress(raw)
    if len(raw) < 4 or raw[:4] != MVD_MAGIC:
        raise ValueError(f'{path}: not a Q2PRO MVD2 demo (expected MVD2 magic)')
    return raw


def is_mvd2(path):
    """Return True if ``path`` starts with Q2PRO ``MVD2`` magic (raw or gzipped)."""
    with open(path, 'rb') as fh:
        head = fh.read(4)
    if head[:2] == GZIP_MAGIC:
        try:
            with gzip.open(path, 'rb') as gfh:
                return gfh.read(4) == MVD_MAGIC
        except OSError:
            return False
    return head == MVD_MAGIC


def parse_mvd2(path):
    """Parse a Q2PRO ``.mvd2`` or ``.mvd2.gz`` file and return a structured dict."""
    raw = _read_demo_bytes(path)

    players = {}          # num -> dict(name, team, skin, pos, dead, pm_type, health, armor, weapon, gunindex)
    track = []            # (t, num, x, y, z, dead)
    prints = []           # (t, text)
    stats = []            # (t, num, stat_idx, value)
    unknown = {}          # unexpected opcode counts
    segments = []         # per-mvd_serverdata metadata summaries

    # Active level state (reset on every mvd_serverdata)
    csr = CS_REMAP_OLD
    es_flags = MSG_ES_UMASK | MSG_ES_BEAMORIGIN
    ps_flags = 0
    configstrings = {}
    live_players = []
    entities = {}
    maxclients = 0
    client_num = -1
    has_serverdata = False

    frame_count = 0
    t = 0.0

    def _sync_player_meta(num):
        if 0 <= num < len(live_players):
            slot = live_players[num]
            name, skin, team = _parse_playerskin(configstrings.get(csr.playerskins + num, ''))
            slot.name, slot.skin, slot.team = name, skin, team
            if num in players:
                players[num]['name'] = name
                players[num]['skin'] = skin
                players[num]['team'] = team
            if segments and num in segments[-1]['players']:
                segments[-1]['players'][num]['name'] = name
                segments[-1]['players'][num]['skin'] = skin
                segments[-1]['players'][num]['team'] = team

    def _parse_frame(r):
        nonlocal frame_count, t, msg_t
        if not has_serverdata:
            raise ValueError('mvd_frame encountered before mvd_serverdata')
        t = frame_count / BASE_FRAMERATE
        msg_t = t
        portal_len = r.u8()
        r.read_bytes(portal_len)

        # Packet players (svc_playerinfo delta list)
        while True:
            num = r.u8()
            if num == CLIENTNUM_NONE:
                break
            if num >= maxclients:
                raise ValueError(f'bad player number {num} (maxclients={maxclients})')
            bits = r.u16()
            if bits & PPS_MOREBITS:
                if ps_flags & MSG_PS_MOREBITS:
                    bits |= r.u8() << 16
                else:
                    bits |= PPS_REMOVE
            slot = live_players[num]
            _parse_delta_playerstate(
                r, slot, bits, ps_flags, t, num, stats, record_stats=(num != client_num),
            )
            if bits & PPS_REMOVE:
                slot.inuse = False
            else:
                slot.inuse = True

        # Packet entities (advance cleanly so trailing opcodes in this message are parsed)
        while True:
            ent_num, ent_bits = _parse_entity_bits(r, es_flags)
            if ent_num == 0:
                break
            if ent_num >= csr.max_edicts:
                raise ValueError(f'bad entity number {ent_num} (max_edicts={csr.max_edicts})')
            ent = entities.setdefault(ent_num, _EntityState())
            _parse_delta_entity(r, ent, ent_bits, es_flags)
            if ent_bits & U_REMOVE:
                entities.pop(ent_num, None)

        # Snapshot every active non-dummy player for this frame
        t_round = round(t, 3)
        if segments:
            segments[-1]['t_end'] = t_round
        for num, slot in enumerate(live_players):
            if not slot.inuse or num == client_num:
                continue
            pos = [slot.origin[0] / 8.0, slot.origin[1] / 8.0, slot.origin[2] / 8.0]
            health = slot.stats.get(STAT_HEALTH)
            armor = slot.stats.get(STAT_ARMOR)
            dead = (slot.pm_type != PM_NORMAL) or (health is not None and health <= 0)
            weapon = weapon_from_gunindex(slot.gunindex, configstrings, csr)
            player_info = {
                'name': slot.name,
                'team': slot.team,
                'skin': slot.skin,
                'pos': pos,
                'dead': dead,
                'pm_type': slot.pm_type,
                'health': health,
                'armor': armor,
                'weapon': weapon,
                'gunindex': slot.gunindex,
            }
            players[num] = player_info
            if segments:
                segments[-1]['players'][num] = dict(player_info)
            track.append((t_round, num, pos[0], pos[1], pos[2], dead))

        frame_count += 1

    def _parse_serverdata(r, extrabits):
        nonlocal csr, es_flags, ps_flags, configstrings, live_players
        nonlocal entities, maxclients, client_num, has_serverdata

        # Reset all level delta state cleanly (MVD_ClearState)
        configstrings = {}
        live_players = []
        entities = {}

        protocol = r.i32()
        if protocol != PROTOCOL_VERSION_MVD:
            raise ValueError(f'unsupported MVD protocol: {protocol} (expected {PROTOCOL_VERSION_MVD})')
        version = r.u16()
        if not (PROTOCOL_VERSION_MVD_MINIMUM <= version <= PROTOCOL_VERSION_MVD_CURRENT):
            raise ValueError(
                f'unsupported MVD minor version: {version} '
                f'(expected {PROTOCOL_VERSION_MVD_MINIMUM}..{PROTOCOL_VERSION_MVD_CURRENT})'
            )
        if version >= PROTOCOL_VERSION_MVD_EXTENDED_LIMITS_2:
            flags = r.u16()
        else:
            flags = extrabits

        servercount = r.i32()
        gamedir = r.string()
        client_num = r.s16()

        es_flags = MSG_ES_UMASK | MSG_ES_BEAMORIGIN
        ps_flags = 0
        csr = CS_REMAP_OLD
        if version >= PROTOCOL_VERSION_MVD_EXTENDED_LIMITS and (flags & MVF_EXTLIMITS):
            es_flags |= MSG_ES_LONGSOLID | MSG_ES_SHORTANGLES | MSG_ES_EXTENSIONS
            ps_flags |= MSG_PS_EXTENSIONS
            csr = CS_REMAP_NEW
        if version >= PROTOCOL_VERSION_MVD_EXTENDED_LIMITS_2 and (flags & MVF_EXTLIMITS_2):
            if not (flags & MVF_EXTLIMITS):
                raise ValueError('MVF_EXTLIMITS_2 set without MVF_EXTLIMITS')
            es_flags |= MSG_ES_EXTENSIONS_2
            ps_flags |= MSG_PS_EXTENSIONS_2
            if version >= PROTOCOL_VERSION_MVD_PLAYERFOG:
                ps_flags |= MSG_PS_MOREBITS

        while True:
            idx = r.u16()
            if idx == csr.end:
                break
            if idx > csr.end:
                raise ValueError(f'bad configstring index {idx} (end={csr.end})')
            configstrings[idx] = r.string()

        mc_str = configstrings.get(csr.maxclients, '')
        try:
            maxclients = int(mc_str)
        except ValueError as err:
            raise ValueError(f'invalid maxclients configstring {mc_str!r}') from err
        if not (1 <= maxclients <= MAX_CLIENTS):
            raise ValueError(f'invalid maxclients: {maxclients}')
        if client_num != -1 and not (0 <= client_num < maxclients):
            raise ValueError(f'invalid dummy clientNum: {client_num}')

        has_serverdata = True
        map_model = configstrings.get(csr.models + 1, '')
        seg_t = round(frame_count / BASE_FRAMERATE, 3)
        segments.append({
            't': seg_t,
            't_end': seg_t,
            'version': version,
            'flags': flags,
            'extended': csr.extended,
            'servercount': servercount,
            'gamedir': gamedir,
            'client_num': client_num,
            'maxclients': maxclients,
            'map': Path(map_model).stem if map_model else '',
            'players': {},
        })

        live_players = [_PlayerSlot() for _ in range(maxclients)]
        for i in range(maxclients):
            _sync_player_meta(i)

        # Baseline frame immediately follows configstrings inside mvd_serverdata
        _parse_frame(r)

    pos = 4
    total_len = len(raw)
    msg_t = 0.0
    while pos + 2 <= total_len:
        msglen = struct.unpack_from('<H', raw, pos)[0]
        pos += 2
        if msglen == 0:
            break
        if msglen > MAX_MSGLEN:
            raise ValueError(f'MVD2 message length {msglen} exceeds MAX_MSGLEN ({MAX_MSGLEN})')
        if pos + msglen > total_len:
            raise ValueError(f'truncated MVD2 message at byte {pos} (need {msglen}, have {total_len - pos})')
        msg = raw[pos:pos + msglen]
        pos += msglen

        r = _Reader(msg)
        msg_t = frame_count / BASE_FRAMERATE
        msg_prints = []
        msg_had_frame = False
        while r.left() > 0:
            raw_cmd = r.u8()
            extrabits = raw_cmd >> SVCMD_BITS
            cmd = raw_cmd & SVCMD_MASK

            if cmd == MVD_NOP:
                continue
            elif cmd == MVD_SERVERDATA:
                _parse_serverdata(r, extrabits)
                msg_had_frame = True
            elif cmd == MVD_CONFIGSTRING:
                if not has_serverdata:
                    raise ValueError('mvd_configstring encountered before mvd_serverdata')
                idx = r.u16()
                if idx >= csr.end:
                    raise ValueError(f'bad configstring index {idx} (end={csr.end})')
                configstrings[idx] = r.string()
                if csr.playerskins <= idx < csr.playerskins + maxclients:
                    _sync_player_meta(idx - csr.playerskins)
            elif cmd == MVD_FRAME:
                _parse_frame(r)
                msg_had_frame = True
            elif cmd in (MVD_UNICAST, MVD_UNICAST_R):
                length = r.u8() | (extrabits << 8)
                uc_client = r.u8()
                payload = r.read_bytes(length)
                if uc_client == client_num:
                    ur = _Reader(payload)
                    while ur.left() > 0:
                        uc_cmd = ur.u8()
                        if uc_cmd == SVC_LAYOUT:
                            ur.string()
                        elif uc_cmd == SVC_CONFIGSTRING:
                            ur.u16()
                            ur.string()
                        elif uc_cmd == SVC_PRINT:
                            _uc_level = ur.u8()
                            msg_prints.append(q2str(ur.string()))
                        elif uc_cmd == SVC_STUFFTEXT:
                            ur.string()
                        else:
                            break
            elif cmd in (
                MVD_MULTICAST_ALL,
                MVD_MULTICAST_PHS,
                MVD_MULTICAST_PVS,
                MVD_MULTICAST_ALL_R,
                MVD_MULTICAST_PHS_R,
                MVD_MULTICAST_PVS_R,
            ):
                length = r.u8() | (extrabits << 8)
                to = cmd - MVD_MULTICAST_ALL
                if to >= 3:
                    to -= 3
                if to:
                    r.u16()   # leafnum for PHS/PVS
                r.read_bytes(length)
            elif cmd == MVD_SOUND:
                if not has_serverdata:
                    raise ValueError('mvd_sound encountered before mvd_serverdata')
                sflags = r.u8()
                if csr.extended and (sflags & SND_INDEX16):
                    r.u16()
                else:
                    r.u8()
                if sflags & SND_VOLUME:
                    r.u8()
                if sflags & SND_ATTENUATION:
                    r.u8()
                if sflags & SND_OFFSET:
                    r.u8()
                r.u16()       # sendchan
            elif cmd == MVD_PRINT:
                _level = r.u8()
                msg_prints.append(q2str(r.string()))
            else:
                unknown[cmd] = unknown.get(cmd, 0) + 1
                break
        if msg_prints:
            print_t = round(msg_t if msg_had_frame else t, 3)
            for text in msg_prints:
                prints.append((print_t, text))

    duration = round(max(0.0, (frame_count - 1) / BASE_FRAMERATE), 3) if frame_count else 0.0
    return {
        'players': players,
        'track': track,
        'prints': prints,
        'stats': stats,
        'unknown': unknown,
        'duration': duration,
        'frames': frame_count,
        'segments': segments,
    }


def parse(path):
    """Parse a Q2PRO ``.mvd2`` / ``.mvd2.gz`` file.

    Returns ``(players, track, prints, stats, unknown, duration)`` matching
    ``demos/mvd.py``:
      - ``players``: ``{client_num: {'name', 'team', 'skin', 'pos', 'dead',
        'pm_type', 'health', 'armor', 'weapon', 'gunindex'}}``
      - ``track``: list of ``(time, player, x, y, z, dead)`` tuples
      - ``prints``: list of ``(time, text)`` tuples
      - ``stats``: list of ``(time, player, stat_index, value)`` tuples
      - ``unknown``: dict of unrecognized MVD opcode counts
      - ``duration``: float duration in seconds (at 10 Hz base frame rate)
    """
    res = parse_mvd2(path)
    return (
        res['players'],
        res['track'],
        res['prints'],
        res['stats'],
        res['unknown'],
        res['duration'],
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Inspect a Q2PRO .mvd2 or .mvd2.gz demo file.',
        allow_abbrev=False,
    )
    parser.add_argument('demo', help='Q2PRO .mvd2 or .mvd2.gz demo file')
    args = parser.parse_args(argv)
    res = parse_mvd2(args.demo)
    print(
        f"duration {res['duration']:.1f}s ({res['frames']} frames); "
        f"track samples {len(res['track'])}; prints {len(res['prints'])}; "
        f"stats {len(res['stats'])}; unknown {res['unknown']}"
    )
    for seg in res['segments']:
        layout = 'extended' if seg['extended'] else 'legacy'
        print(
            f"  segment t={seg['t']:.1f}s map={seg['map']} v{seg['version']} "
            f"flags=0x{seg['flags']:x} ({layout}) gamedir={seg['gamedir']} maxclients={seg['maxclients']}"
        )
    for num, pl in sorted(res['players'].items()):
        print(
            f"  player {num}: name={pl['name']!r} team={pl['team']!r} "
            f"hp={pl['health']} armor={pl['armor']} dead={pl['dead']} weapon={pl['weapon']}"
        )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
