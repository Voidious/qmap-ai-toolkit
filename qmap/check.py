"""Gameplay and layout checks on the generator's column grid and prism list.

- every spawn stands on floor with player clearance, spacing, mutual sightlines, and clearance from active MP brush movers (`func_plat` pits/shafts, closed/swept doors, gates, buttons, `func_train` paths), active `trigger_hurt` volumes, and Q2 `64x64` `dmspot` pads (SP starts checked against initial mover solids only in `--mode sp`)
- walking/jumping/swimming/teleport/push graph: every spawn reaches every other (`clip()` brushes apply to `PLAYER_AIR` while keeping visual `AIR` / sightlines unblocked; counts both `jumppad()` entries in `pushes` and all `trigger_push` / `push_volume()` volumes in `triggers`, using explicit landings when present or simulating launches including vertical shaft step-offs, chained pushes, and active-push wall/floor/ceiling sliding; thin `< C` teleporter triggers fall back to max-overlap cells; synthetic steep `normal.z < 0.7` solid `buttress()` stand-in tops are excluded from floor `nodes` with downhill slide, low-ledge jump, and sloped-bank swim parity)
- liquid volumes (`liquids`): `*lava*`/`*slime*` excluded from walkable floor and spawns; `*water*` adds swim-out edges and is excluded from spawn placement; vertical liquid faces bordering open air are flagged under `UNCONTAINED LIQUIDS:` (opt out with `open_sides=` / `waterfall=True`)
- unreached floor at all heights (excluding hook-only perches)
- item floor margins, reachability, overlaps (including teleporter source pads/collars/frames and destinations), and hook-only perches
- one-way traps: reachable floor with no walk/jump route back to spawns
- blind pockets: reachable floor with one way in/out, no item or spawn, and depth > opening width (exempting SP secret alcoves and touch `func_button` alcoves)
- floating structural solids: unsupported `mat=None`, pillar, or slab (`bridge`/`canopy`/`overhang`/`perch`, skipped in `--mode race`; opt out with `mat='float'`) components with an exposed air bottom neither grounded nor bridged to a wall, plus physical `'lamp'` ceiling fixtures lacking a flush solid non-sky ceiling above every cell
- stair/ramp foot clearance, diag_ramp head & foot walk-continuity, stair (incl. pre-`CLIP` visible step-solid checks across full width) and axial ramp walkability (hull-footprint step checks), invisible floating `CLIP` floors (> 24u over visual air), and 16-unit player-blocking slots (with `32x32` hull refinement on angled `'diag'` prisms)
- deceptive vertical openings: wide (>= 48u) sub-hull (38..56u) overhangs and lintels between reachable floor/water zones that look passable in hull 0 but block Q1 hull 1
- prism separation: distance from every prism() footprint to other prisms, fill() rects, and walls (< 64), with local gap floor scoping, `kind='stair'` grouping & end-on curved/half-turn wall-entry exemptions, flush structural wall/rail/bridge exemptions, and per-step `fill()`/room wall gap parity while still flagging obstacles and separate staircases
- trusses & buttresses: solid non-sky wall/pillar backing behind buttress() faces and truss() span ends (or continuous ceiling contact for knee=0 ceiling beams)
- arch_door trims: verifies `arch_door(..., trim=True)` ring brushes (`z1 + 10`) do not protrude above walkable upper floors
- panel decals: verifies `panel()` brushes (`decals`) stay clear of flat/sloped ceilings, grid solids, and prisms, and have continuous solid non-sky wall backing behind at least one broad face (unless `freestanding=True`)
- sky curtains: vertical `sky` ceiling steps bordering taller adjacent air without a solid lintel lip
- team symmetry: cross-team theme leaks (`team_pair` / `blue*` vs `red*`) across room and doorway themes under `SYM in ('mirror', 'rotate')`
- leftover blockout textures: warns when a map mixes custom non-blockout textures with leftover `bk_*` / `*bk_tele` / `sky_bk` / `*_bk` blockout textures on world surfaces, `EDGE_TEX`, wall lamps, inlays, movers, liquids, decals, arch trims, teleporter fixtures, or architectural primitives
- runtime mechanics: conservative swept storage, clip-aware `PLAYER_AIR` player-hull checks (rider headroom, touch-button stances, `tele_pit` opening headroom & recessed trigger depth, teleporter source/exit stances, exit runways & ledge-drop margins, and Q1 elevated `drop_in` clearance/arc), visual-only structural backing/enclosure (`func_button`, `tele_recess`, `tele_gate`, `tele_pit`) & shootable-button exposure, room-side outer frame and threshold mat clearance, and destination-vs-trigger loop checks
- race mode (`--mode race [--race-max-gap 256]`): directed start -> checkpoint -> finish route reachability, clustered start spawns, momentum gaps, relaxed one-way drops with dead-pit trap detection, reset-teleporter validation, blind-pocket route POIs, and QuakeWorld +/-4096 network coordinate notices
- single-player mode (`--mode sp [--gravity 800] [--allow-lock-bypass] [--sp-budget-profile standalone|carryover]`): explicit `player_start`/`coop_spawns`/`player_start2` validation (including vertical drop-to-floor resolution for elevated / low-gravity / water-drop spawns and elevated teleporter destinations with fall-height awareness), gravity-scaled jump height / ceiling-clipped arcs / gap reach, lethal vs. non-lethal `trigger_hurt` hazard modeling, directed start -> `trigger_changelevel` progression with lock-and-key / target-targetname / trigger_counter / skill-flag / pre-key one-way drop / mid-air run-off softlock detection, lock-and-key / locked-door bypass detection (opt out via `--allow-lock-bypass` or per-door `allow_bypass=True`), bounded multi-key & one-way bridge order/timing search, SP+DM `deathmatch > 0` item-overlap & `NOT_DEATHMATCH (2048)` key/key-door notes when `info_player_deathmatch` spawns are present, per-skill monster HP vs. non-secret usable ammo nominal damage ratio budget audit, relaxed one-way drops with dead-pit traps, secret-alcove blind-pocket exemptions, and hull-1 (`32x32x56`) / hull-2 (`64x64x88`) monster clearance & crucified zombie wall-backing checks
- Quake 2 mode (`--game q2`, or auto-detected from generator JSON `game='q2'`): Q2 physics (`games.Q2.jump_height` 56u, 66u spawn/teleporter headroom for Q2's `+10u` placement offset), Q2 items/labels (`RL`, `RG`, `BA`, `CA`, `MH`, `QUAD`; no `LG`; rejects `weapon_blaster`, Q1-only items, and non-zero `spawnflags`), Q2 spawns (`info_player_start` + `info_player_deathmatch` + `info_player_team1/2`), `misc_teleporter` & `tele_pad()` checks, Q2 `g_func.c` mover / `func_train` checks, OpenRA2 per-arena scoping, and `.wal_json`-backed liquid contents (`--mode race` and `--mode sp` are Quake 1 only)
"""
import heapq
import itertools
import json
import math
import os
import re
import sys
from collections import Counter, deque

# Scripts such as examples/ctf_circuit/routes.py exec() check.py from outside qmap/ without
# qmap/ on sys.path. Keep a QW-only fallback for those standalone callers; Q2 mode requires
# games.py to be importable.
try:
    import games as _games
except ImportError:
    _games = None

_GAME = _games.QW if _games is not None else None
STEP = _GAME.step_height if _GAME is not None else 18
HEAD = int(_GAME.standing_height) if _GAME is not None else 56
DECEPTIVE_VOPEN_MIN = 38      # sub-hull vertical opening lower bound (above <=32-36u sight/grenade windows)
DECEPTIVE_VOPEN_MIN_SPAN = 48  # minimum horizontal opening width (>=3 grid cells) to flag as deceptive
FLOATING_CLIP_MAX_GAP = 24    # max vertical air gap below an invisible CLIP floor before flagging as floating
WATERJUMP_HEADROOM_EXTRA = 8  # conservative +8u headroom margin (>=64u for 56u hull) over dry swim-out lips
Q2_SPAWN_Z_OFFSET = 10     # Q2 PutClientInServer (+9+1) & misc_teleporter_dest (+10) place player 10u above floor
ITEM_HALF = int(_GAME.pickup_box.width // 2) if _GAME is not None else 16
KEY_ITEM_LABELS = _GAME.check_key_labels if _GAME is not None else frozenset({'RA', 'YA', 'MH', 'QUAD'})
JUMP_SPEED = 270.0                 # vanilla Quake 1 SV_Jump upward velocity (u/s)
SP_DEFAULT_JUMP = 40.0             # grid-level standing jump climb at g=800
DEFAULT_SP_GRAVITY = 800.0
E1M8_GRAVITY = 100.0
SP_FALL_DAMAGE_SPEED = 650.0       # vanilla Quake 1 client.qc 5 HP fall-damage threshold (dry floor)
SP_DROP_NOTE_MIN = 64.0            # report SP drop notes at/above 64u (or water drop >= 32u, or fall damage > 0)
DEFAULT_MIN_PRISM_SEP = 64
VALID_MODES = ('arena', 'race', 'sp')
# Vanilla Quake 1 monster catalog: classname -> (bsp_hull, half_xy, hull_height, ent_height, move_type)
# BSP hull-1 clipnodes are 32x32x56 (-16..16, -24..32); hull-2 clipnodes are 64x64x88 (-32..32, -24..64).
# SV_HullForEntity selects hull 2 whenever size[0] > 32 (including monster_dog at 64x64x64).
MONSTER_SPECS = {
    'monster_army':        (1, 16, 56, 64,  'walk'),
    'monster_dog':         (2, 32, 88, 64,  'walk'),
    'monster_ogre':        (2, 32, 88, 88,  'walk'),
    'monster_knight':      (1, 16, 56, 64,  'walk'),
    'monster_hell_knight': (1, 16, 56, 64,  'walk'),
    'monster_enforcer':    (1, 16, 56, 64,  'walk'),
    'monster_demon1':      (2, 32, 88, 88,  'walk'),
    'monster_wizard':      (1, 16, 56, 64,  'fly'),
    'monster_zombie':      (1, 16, 56, 64,  'walk'),
    'monster_tarbaby':     (1, 16, 56, 64,  'walk'),
    'monster_shalrath':    (2, 32, 88, 88,  'walk'),
    'monster_shambler':    (2, 32, 88, 88,  'walk'),
    'monster_fish':        (1, 16, 56, 48,  'swim'),
    'monster_boss':        (2, 32, 88, 280, 'boss'),
    'monster_oldone':      (2, 32, 88, 280, 'boss'),
}
SP_SKILL_BITS = (('easy', 256), ('normal', 512), ('hard', 1024))
# Vanilla Quake 1 (id1 QuakeC) per-skill SP combat-budget reference values (GUIDE.md):
SP_MONSTER_HP = {
    'monster_army':          30,
    'monster_dog':           25,
    'monster_fish':          25,
    'monster_zombie':        60,
    'monster_knight':        75,
    'monster_enforcer':      80,
    'monster_wizard':        80,
    'monster_tarbaby':       80,
    'monster_ogre':          200,
    'monster_ogre_marksman': 200,  # id1 ogre.qc alias for monster_ogre()
    'monster_hell_knight':   250,
    'monster_demon1':        300,
    'monster_shalrath':      400,
    'monster_shambler':      600,
}
# Boss monsters defeated by map mechanics (Chthon electrodes, Shub telefrag), not weapon ammo:
SP_BOSS_MONSTERS = frozenset({'monster_boss', 'monster_oldone'})
SP_MONSTER_DROPS = {
    'monster_army':          ('shells', 5),
    'monster_enforcer':      ('cells', 5),
    'monster_ogre':          ('rockets', 2),
    'monster_ogre_marksman': ('rockets', 2),
}
SP_WEAPON_AMMO = {
    'weapon_supershotgun':    ('shells', 5),
    'weapon_nailgun':         ('spikes', 30),
    'weapon_supernailgun':    ('spikes', 30),
    'weapon_grenadelauncher': ('rockets', 5),
    'weapon_rocketlauncher':  ('rockets', 5),
    'weapon_lightning':       ('cells', 15),
}
SP_AMMO_BOX = {
    'item_shells':  ('shells', 20, 40),
    'item_spikes':  ('spikes', 25, 50),
    'item_rockets': ('rockets', 5, 10),
    'item_cells':   ('cells', 6, 12),
}
# Keep in sync with template/_itemh.py CORNER (used by episode.py origin normalization).
SP_CORNER_ITEMS = frozenset({
    'item_health', 'item_shells', 'item_spikes', 'item_rockets', 'item_cells',
})
SP_ARMOR_LABELS = {
    'item_armor1':   'GA',
    'item_armor2':   'YA',
    'item_armorInv': 'RA',
}
# Nominal QuakeC damage per unit: SG 24/shell (6x4), SSG 28/shell (14x4 / 2),
# NG/SNG 9/nail, GL/RL 110/rocket (midpoint of 100..120), LG 30/cell.
SP_DMG_PER_UNIT = {'shells': 28, 'spikes': 9, 'rockets': 110, 'cells': 30}
SP_SHELL_DMG_NO_SSG = 24
SP_PISTOL_START_SHELLS = 25
SP_BUDGET_TARGETS = {
    'standalone': {'normal': (2.5, 3.5), 'hard': (1.8, 2.5)},
    'carryover':  {'normal': (2.0, 2.5), 'hard': (1.6, 2.0)},
}
DEFAULT_RACE_MAX_GAP = 256         # horizontal bhop/pre-strafe gap allowance in --mode race
QW_COORD_LIMIT = 4096              # standard QuakeWorld 16-bit (1/8u) network coordinate limit (+/-4096)
KTX_MAX_ROUTES = 20                # KTX MAX_ROUTES (include/g_consts.h)
KTX_MAX_ROUTE_NODES = 20           # KTX MAX_ROUTE_NODES (start + checkpoints + finish)
KTX_WEAPON_MODES = ('no', 'allowed', '2s')
KTX_FALSESTART_MODES = ('no', 'yes')
RACE_WALK_SPEED = 320.0
RACE_BHOP_SPEED = 550.0
# Blockout textures emitted by template/texgen_blockout.py (shared with texcheck.py):
BLOCKOUT_SPECIAL_TEX = frozenset({'sky_bk', 'water_bk', 'lava_bk', 'slime_bk'})
BLOCKOUT_TOOL_TEX = frozenset({'clip', 'skip', 'hint', 'hintskip', 'origin', 'trigger', 'bk_clip'})
_SURFACE_TEX_LABELS = {
    'world': 'world (textures())',
    'wall_lamps': 'wall lamps (fixture_tex())',
    'inlays': 'inlays (inlay() / tele mat)',
    'edge_tex': 'EDGE_TEX (mover skirts/rims, panel edges, trusses)',
    'ramps': 'ramp() tex=',
    'diag_ramps': 'diag_ramp() tex=',
}


def is_tool_texture(name):
    """Return True for invisible compiler/clip tool textures (Q1 clip/trigger/skip/hint, Q2 bk_clip)."""
    s = str(name or '').strip().lower()
    if not s:
        return True
    stem = s.rsplit('/', 1)[-1].lstrip('*')
    return stem in BLOCKOUT_TOOL_TEX


def is_blockout_texture(name):
    """Return True for template/texgen_blockout.py textures (bk_*, *bk_tele, sky_bk, *water_bk, etc.)."""
    s = str(name or '').strip().lower()
    if not s:
        return False
    stem = s.rsplit('/', 1)[-1].lstrip('*')
    if stem in BLOCKOUT_TOOL_TEX:
        return False
    return stem.startswith('bk_') or stem in BLOCKOUT_SPECIAL_TEX


def check_blockout_textures(d):
    """Return warning strings if a map mixes custom textures with leftover blockout textures."""
    has_custom = False
    cat_bk = {}
    ent_bk = []

    def inspect_cat(label, tex):
        nonlocal has_custom
        if is_tool_texture(tex):
            return
        if is_blockout_texture(tex):
            cat_bk.setdefault(label, set()).add(str(tex))
        else:
            has_custom = True

    def inspect_ent(loc, tex):
        nonlocal has_custom
        if is_tool_texture(tex):
            return
        if is_blockout_texture(tex):
            ent_bk.append(f'{loc}: {tex!r}')
        else:
            has_custom = True

    for cat, texs in (d.get('surface_textures') or {}).items():
        label = _SURFACE_TEX_LABELS.get(cat, str(cat))
        for t in texs or ():
            inspect_cat(label, t)

    for mv in d.get('movers') or ():
        cls = mv.get('classname') or 'mover'
        r = mv.get('rect')
        z0, z1 = mv.get('z0'), mv.get('z1')
        loc = f'{cls} ({r[0]}, {r[1]})..({r[2]}, {r[3]}) z={z0}..{z1}' if r and len(r) >= 4 else cls
        if mv.get('tex'):
            inspect_ent(loc, mv['tex'])
        if mv.get('side_tex'):
            inspect_ent(f'{loc} side_tex', mv['side_tex'])

    for liq in d.get('liquids') or ():
        if len(liq) >= 4 and liq[3]:
            r, z0, z1, tex = liq[0], liq[1], liq[2], liq[3]
            loc = f'liquid ({r[0]}, {r[1]})..({r[2]}, {r[3]}) z={z0}..{z1}' if r and len(r) >= 4 else 'liquid'
            inspect_ent(loc, tex)

    for dec in d.get('decals') or ():
        if len(dec) >= 7 and dec[6]:
            x0, y0, z0, x1, y1, z1, tex = dec[:7]
            inspect_ent(f'panel ({x0}, {y0})..({x1}, {y1}) z={z0}..{z1}', tex)

    for tf in d.get('tele_fixtures') or ():
        shape = tf.get('shape', 'wall')
        c = tf.get('center')
        loc = f'tele_fixture ({shape} at {c[0]}, {c[1]}, z={tf.get("z")})' if c and len(c) >= 2 else f'tele_fixture ({shape})'
        if tf.get('warp'):
            inspect_ent(f'{loc} warp', tf['warp'])
        if tf.get('frame'):
            inspect_ent(f'{loc} frame', tf['frame'])

    for sc in d.get('sloped_ceils') or ():
        if len(sc) >= 7 and sc[6]:
            r = sc[0]
            loc = f'sloped_ceil ({r[0]}, {r[1]})..({r[2]}, {r[3]})' if r and len(r) >= 4 else 'sloped_ceil'
            inspect_ent(loc, sc[6])

    for tr in d.get('trusses') or ():
        if len(tr) >= 8 and tr[7]:
            r = tr[0]
            loc = f'truss ({r[0]}, {r[1]})..({r[2]}, {r[3]})' if r and len(r) >= 4 else 'truss'
            inspect_ent(loc, tr[7])

    for at in d.get('arch_trims') or ():
        if len(at) >= 8 and at[7]:
            r = at[0]
            loc = f'arch_door trim ({r[0]}, {r[1]})..({r[2]}, {r[3]})' if r and len(r) >= 4 else 'arch_door trim'
            inspect_ent(loc, at[7])

    for bt in d.get('buttresses') or ():
        if len(bt) >= 7 and bt[6]:
            r = bt[0]
            loc = f'buttress ({r[0]}, {r[1]})..({r[2]}, {r[3]})' if r and len(r) >= 4 else 'buttress'
            inspect_ent(loc, bt[6])

    if not has_custom or (not cat_bk and not ent_bk):
        return []
    warns = [f"{label}: {', '.join(sorted(texs))}" for label, texs in cat_bk.items()]
    warns.extend(ent_bk)
    return warns


def _sp_item_short_label(cls, flags=0, label=''):
    if label:
        return str(label)
    if cls in SP_ARMOR_LABELS:
        return SP_ARMOR_LABELS[cls]
    if cls == 'item_health':
        if flags & 1:
            return 'H15'
        if flags & 2:
            return 'MH'
        return 'H25'
    if cls in SP_AMMO_BOX:
        ch = {'item_shells': 's', 'item_spikes': 'n', 'item_rockets': 'r', 'item_cells': 'c'}[cls]
        return ch.upper() if (flags & 1) else ch
    return {
        'weapon_supershotgun': 'SSG',
        'weapon_nailgun': 'NG',
        'weapon_supernailgun': 'SNG',
        'weapon_grenadelauncher': 'GL',
        'weapon_rocketlauncher': 'RL',
        'weapon_lightning': 'LG',
        'item_artifact_super_damage': 'QUAD',
        'item_artifact_invulnerability': 'PENT',
        'item_artifact_invisibility': 'RING',
        'item_artifact_envirosuit': 'SUIT',
        'item_key1': 'silver_key',
        'item_key2': 'gold_key',
        'item_sigil': 'sigil',
    }.get(cls, cls)


def _item_overlaps_secret_box(x, y, z, secret_boxes, sbit):
    if x is None or y is None or z is None:
        return False
    # Item pickup box [x-16, x+16] x [y-16, y+16] x [z, z+32] overlapping an active trigger_secret
    # volume (never crosses a 16u solid wall, since items outside the wall sit >= 16u clear).
    for box in secret_boxes:
        r, z0, z1 = box[0], box[1], box[2]
        sf = int(box[3] or 0) if len(box) > 3 else 0
        if sf & sbit:
            continue
        if (x + 16.0 > r[0] + 1e-3 and x - 16.0 < r[2] - 1e-3 and
                y + 16.0 > r[1] + 1e-3 and y - 16.0 < r[3] - 1e-3 and
                z + 32.0 > z0 + 1e-3 and z < z1 - 1e-3):
            return True
    return False


def compute_sp_budget(monsters, items, secret_boxes=(), *, secret_item_fn=None, target_profile='standalone'):
    """Compute per-skill SP monster HP vs. non-secret usable ammo nominal damage ratios.

    Parameters
    ----------
    monsters : iterable of (classname, spawnflags) or dict {'classname', 'spawnflags'}
    items : iterable of (classname, x, y, z, spawnflags, label)
        Coordinates are centered XY and floor Z (None allowed when origin is absent).
    secret_boxes : iterable of ((x0, y0, x1, y1), z0, z1[, spawnflags])
        trigger_secret brush bounding volumes.
    secret_item_fn : optional callable (x, y, z, sbit) -> bool
        Extra secret-alcove classifier (e.g. cells behind func_door_secret in check.py).
    target_profile : 'standalone' (Map 1 / single map) or 'carryover' (Map 2+ in an episode)
    """
    if target_profile not in SP_BUDGET_TARGETS:
        raise ValueError(f"target_profile must be one of {tuple(SP_BUDGET_TARGETS)}, got {target_profile!r}")
    targets = SP_BUDGET_TARGETS[target_profile]

    norm_monsters = []
    for m in monsters or ():
        if isinstance(m, dict):
            cls = (m.get('classname') or '').strip()
            sf = int(float(m.get('spawnflags', 0) or 0))
        else:
            cls = str(m[0]).strip()
            sf = int(float(m[1] or 0)) if len(m) > 1 else 0
        if cls:
            norm_monsters.append((cls, sf))

    norm_items = []
    for it in items or ():
        cls = str(it[0]).strip()
        x = None if it[1] is None else float(it[1])
        y = None if it[2] is None else float(it[2])
        z = None if it[3] is None else float(it[3])
        sf = int(float(it[4] or 0)) if len(it) > 4 else 0
        lab = _sp_item_short_label(cls, sf, it[5] if len(it) > 5 else '')
        norm_items.append((cls, x, y, z, sf, lab))

    norm_secrets = list(secret_boxes or ())
    skills_out = {}
    notes = []
    has_combat_monsters = False
    door_only_secret = {}  # item index -> short label (secret via secret_item_fn only, no trigger_secret)

    for sname, sbit in SP_SKILL_BITS:
        monster_count = 0
        boss_count = 0
        monster_hp = 0
        unknown_monsters = set()
        drop_ammo = {'shells': 0, 'spikes': 0, 'rockets': 0, 'cells': 0}

        for cls, sf in norm_monsters:
            if sf & sbit:
                continue
            if cls == 'monster_zombie' and (sf & 1):
                continue
            if cls in SP_BOSS_MONSTERS:
                boss_count += 1
                continue
            hp = SP_MONSTER_HP.get(cls, 0)
            if hp > 0:
                monster_count += 1
                monster_hp += hp
            elif cls.startswith('monster_'):
                unknown_monsters.add(cls)
            drop = SP_MONSTER_DROPS.get(cls)
            if drop is not None:
                drop_ammo[drop[0]] += drop[1]

        if monster_hp > 0:
            has_combat_monsters = True

        owned_types = {'shells'}
        weapons = set()
        ammo = {'shells': SP_PISTOL_START_SHELLS, 'spikes': 0, 'rockets': 0, 'cells': 0}
        health_ordinary = 0
        health_mega = 0
        armors = []
        secret_items = []

        for idx_it, (cls, x, y, z, sf, lab) in enumerate(norm_items):
            if sf & sbit:
                continue
            in_trig_secret = _item_overlaps_secret_box(x, y, z, norm_secrets, sbit)
            in_door_secret = (
                not in_trig_secret and secret_item_fn is not None
                and x is not None and y is not None and z is not None
                and bool(secret_item_fn(x, y, z, sbit))
            )
            if in_door_secret:
                door_only_secret.setdefault(idx_it, lab)
            if in_trig_secret or in_door_secret:
                secret_items.append(lab)
                continue
            if cls in SP_WEAPON_AMMO:
                weapons.add(cls)
                atype, qty = SP_WEAPON_AMMO[cls]
                owned_types.add(atype)
                ammo[atype] += qty
            elif cls in SP_AMMO_BOX:
                atype, small, big = SP_AMMO_BOX[cls]
                ammo[atype] += (big if (sf & 1) else small)
            elif cls == 'item_health':
                if sf & 1:
                    health_ordinary += 15
                elif sf & 2:
                    health_mega += 100
                else:
                    health_ordinary += 25
            elif cls in SP_ARMOR_LABELS:
                armors.append(SP_ARMOR_LABELS[cls])

        shell_dmg = SP_DMG_PER_UNIT['shells'] if 'weapon_supershotgun' in weapons else SP_SHELL_DMG_NO_SSG
        dmg_rate = dict(SP_DMG_PER_UNIT, shells=shell_dmg)
        usable_dmg = sum(ammo[t] * dmg_rate[t] for t in owned_types)
        usable_drop_dmg = sum(drop_ammo[t] * dmg_rate[t] for t in owned_types)
        unusable_ammo = {t: qty for t, qty in ammo.items() if qty > 0 and t not in owned_types}

        ratio = round(usable_dmg / monster_hp, 2) if monster_hp > 0 else None
        drop_ratio = round(usable_drop_dmg / monster_hp, 2) if monster_hp > 0 else None
        total_ratio = round((usable_dmg + usable_drop_dmg) / monster_hp, 2) if monster_hp > 0 else None

        status = None
        if ratio is not None and sname in targets:
            lo, hi = targets[sname]
            if ratio < lo:
                status = 'low'
                carry_hint = ''
                if target_profile == 'standalone' and sname in SP_BUDGET_TARGETS['carryover']:
                    c_lo, c_hi = SP_BUDGET_TARGETS['carryover'][sname]
                    if c_lo <= ratio <= c_hi:
                        carry_hint = (
                            f'; hint: within Map 2+ carryover band {c_lo:.1f}-{c_hi:.1f}x '
                            f'— pass --sp-budget-profile carryover or check via episode.py'
                        )
                notes.append(
                    f'{sname} non-secret ammo ratio {ratio:.2f}x is below {target_profile} target '
                    f'{lo:.1f}-{hi:.1f}x ({usable_dmg} dmg / {monster_hp} HP; +{drop_ratio:.2f}x usable drops){carry_hint}'
                )
            elif ratio > hi:
                status = 'high'
                notes.append(
                    f'{sname} non-secret ammo ratio {ratio:.2f}x is above {target_profile} target '
                    f'{lo:.1f}-{hi:.1f}x ({usable_dmg} dmg / {monster_hp} HP; +{drop_ratio:.2f}x usable drops)'
                )
            else:
                status = 'ok'

        if monster_hp > 0 and unusable_ammo:
            u_str = ', '.join(f'{k}={v}' for k, v in sorted(unusable_ammo.items()))
            notes.append(f'{sname} places unusable non-secret ammo with no matching weapon: {u_str}')

        skills_out[sname] = {
            'monster_count': monster_count,
            'boss_count': boss_count,
            'monster_hp': monster_hp,
            'unknown_monsters': sorted(unknown_monsters),
            'weapons': sorted(weapons),
            'owned_ammo_types': sorted(owned_types),
            'ammo': ammo,
            'unusable_ammo': unusable_ammo,
            'usable_dmg': usable_dmg,
            'ratio': ratio,
            'drop_ammo': drop_ammo,
            'usable_drop_dmg': usable_drop_dmg,
            'drop_ratio': drop_ratio,
            'total_ratio': total_ratio,
            'health_ordinary': health_ordinary,
            'health_mega': health_mega,
            'health_total': health_ordinary + health_mega,
            'armors': armors,
            'secret_items': secret_items,
            'status': status,
        }

    unk_groups = {}
    for sname, _sbit in SP_SKILL_BITS:
        unk = tuple(skills_out[sname]['unknown_monsters'])
        if unk:
            unk_groups.setdefault(unk, []).append(sname)
    unk_notes = []
    for unk, snames in unk_groups.items():
        if len(snames) == len(SP_SKILL_BITS):
            unk_notes.append(f"unrecognized monster class(es) excluded from ammo HP: {', '.join(unk)}")
        else:
            unk_notes.append(
                f"{'/'.join(snames)}: unrecognized monster class(es) excluded from ammo HP: {', '.join(unk)}"
            )
    if unk_notes:
        notes = unk_notes + notes

    if door_only_secret:
        door_labs = ', '.join(door_only_secret.values())
        notes.append(
            f'{len(door_only_secret)} item(s) secret via func_door_secret only ({door_labs}); '
            f'episode.py counts them as non-secret — cover with trigger_secret'
        )

    return {
        'target_profile': target_profile,
        'targets': {k: list(v) for k, v in targets.items()},
        'has_combat_monsters': has_combat_monsters,
        'secret_count': len(norm_secrets),
        'skills': skills_out,
        'notes': notes,
    }


def compute_sp_budget_from_json(d, *, secret_item_fn=None, target_profile='standalone'):
    """Compute per-skill SP combat budget directly from a generator JSON dict."""
    secret_boxes = [
        (tr['rect'], tr['z0'], tr['z1'], int((tr.get('keys') or {}).get('spawnflags', 0) or 0))
        for tr in (d.get('triggers') or ())
        if tr.get('classname') == 'trigger_secret' and 'rect' in tr
    ]
    return compute_sp_budget(
        d.get('monsters') or (),
        d.get('items') or (),
        secret_boxes=secret_boxes,
        secret_item_fn=secret_item_fn,
        target_profile=target_profile,
    )


def format_sp_budget(budget, *, header_prefix='sp budget', indent='  '):
    """Format a compute_sp_budget() report into concise per-skill lines."""
    if not budget:
        return []
    if not budget.get('has_combat_monsters'):
        skills = tuple((budget.get('skills') or {}).values())
        has_boss = any(sk.get('boss_count', 0) > 0 for sk in skills)
        has_unknown = any(sk.get('unknown_monsters') for sk in skills)
        if has_unknown:
            kind = 'boss + unrecognized monster class(es)' if has_boss else 'unrecognized monster class(es)'
            return [f'{header_prefix}: no recognized weapon-ammo monsters ({kind})']
        if has_boss:
            return [f'{header_prefix}: boss-only (mechanic kill), no weapon-ammo budget']
        return []
    prof = budget['target_profile']
    n_lo, n_hi = budget['targets']['normal']
    h_lo, h_hi = budget['targets']['hard']
    lines = [
        f'{header_prefix} ({prof} non-secret ammo; targets Normal {n_lo:.1f}-{n_hi:.1f}x, Hard {h_lo:.1f}-{h_hi:.1f}x):'
    ]
    for sname in ('easy', 'normal', 'hard'):
        sk = budget['skills'][sname]
        boss_s = f'+{sk["boss_count"]}b' if sk['boss_count'] else ''
        if sk['ratio'] is not None:
            tag = ''
            if sk['status'] == 'ok':
                tag = ' [ok]'
            elif sk['status'] == 'low':
                lo = budget['targets'][sname][0]
                tag = f' [low < {lo:.1f}x]'
            elif sk['status'] == 'high':
                hi = budget['targets'][sname][1]
                tag = f' [high > {hi:.1f}x]'
            ratio_s = f"{sk['ratio']:.2f}x (+{sk['drop_ratio']:.2f}x drops){tag}"
        else:
            ratio_s = 'n/a'
        hp_s = f"{sk['health_ordinary']}" + (f"+{sk['health_mega']}MH" if sk['health_mega'] else '')
        arm_s = ','.join(sk['armors']) if sk['armors'] else 'none'
        sec_s = f" | sec {len(sk['secret_items'])}" if sk['secret_items'] else ''
        unused_s = (
            ' | unused ' + ','.join(f'{k}={v}' for k, v in sorted(sk['unusable_ammo'].items()))
            if sk['unusable_ammo'] else ''
        )
        lines.append(
            f"{indent}{sname:6s}: {sk['monster_count']:2d}{boss_s}m ({sk['monster_hp']:5d} HP) | "
            f"dmg {sk['usable_dmg']:5d} ({ratio_s}) | HP {hp_s} | armor {arm_s}{sec_s}{unused_s}"
        )
    return lines


def _sp_jump_height(g=DEFAULT_SP_GRAVITY):
    """Max vertical jump climb (units) at sv_gravity=g (exact 40.0 at g=800)."""
    g = float(g)
    if abs(g - DEFAULT_SP_GRAVITY) < 1e-6:
        return SP_DEFAULT_JUMP
    if g < DEFAULT_SP_GRAVITY:
        margin = (JUMP_SPEED * JUMP_SPEED) / (2.0 * DEFAULT_SP_GRAVITY) - 44.0
        return max(0.0, (JUMP_SPEED * JUMP_SPEED) / (2.0 * g) - margin - 4.0 * (g / DEFAULT_SP_GRAVITY))
    return SP_DEFAULT_JUMP * (DEFAULT_SP_GRAVITY / g)


def _sp_jump_air_time(dz, g=DEFAULT_SP_GRAVITY, h_ceil=None):
    """Total air time (s) for a Quake 1 jump (v0=270, sv_gravity=g) to delta-z `dz`,
    modeling Quake's ceiling-clipped upward velocity when headroom `h_ceil` < peak climb."""
    g = float(g)
    h_peak = (JUMP_SPEED * JUMP_SPEED) / (2.0 * g)
    if h_ceil is not None and h_ceil < h_peak:
        if h_ceil < 0.0 or dz > h_ceil + 1e-6:
            return 0.0
        disc_up = JUMP_SPEED * JUMP_SPEED - 2.0 * g * h_ceil
        t_up = (JUMP_SPEED - math.sqrt(disc_up if disc_up > 0.0 else 0.0)) / g
        t_dn = math.sqrt(max(0.0, 2.0 * (h_ceil - dz) / g))
        return t_up + t_dn
    if dz > h_peak + 1e-6:
        return 0.0
    disc = JUMP_SPEED * JUMP_SPEED - 2.0 * g * dz
    return (JUMP_SPEED + math.sqrt(disc if disc > 0.0 else 0.0)) / g


def _sp_max_gap(g=DEFAULT_SP_GRAVITY, base_gap=96.0, dz=0.0, h_ceil=None, cap=1024.0):
    """Gravity-scaled horizontal running-gap reach (exact `base_gap` at g=800, dz=0)."""
    g = float(g)
    if abs(g - DEFAULT_SP_GRAVITY) < 1e-6 and dz == 0.0 and h_ceil is None:
        return float(base_gap)
    t_ref = 2.0 * JUMP_SPEED / DEFAULT_SP_GRAVITY
    t_air = _sp_jump_air_time(dz, g=g, h_ceil=h_ceil)
    if t_air <= 0.0:
        return 0.0
    return min(float(cap), float(base_gap) * (t_air / t_ref))


def _jump_arc_z(f0, f1, u, g=DEFAULT_SP_GRAVITY, h_ceil=None):
    """Player feet Z along a Quake 1 jump arc (v0=270, sv_gravity=g) from f0 to f1 at fraction u in [0, 1].
    When `h_ceil` is below peak climb, models Quake's ceiling-clipped upward velocity."""
    g = float(g)
    dz = f1 - f0
    h_peak = (JUMP_SPEED * JUMP_SPEED) / (2.0 * g)
    if h_ceil is not None and h_ceil < h_peak:
        hc = max(0.0, float(h_ceil))
        disc_up = JUMP_SPEED * JUMP_SPEED - 2.0 * g * hc
        t_up = (JUMP_SPEED - math.sqrt(disc_up if disc_up > 0.0 else 0.0)) / g
        t_dn = math.sqrt(max(0.0, 2.0 * max(0.0, hc - dz) / g))
        t_tot = t_up + t_dn
        t = u * t_tot
        if t <= t_up:
            return f0 + JUMP_SPEED * t - 0.5 * g * t * t
        dt = t - t_up
        return f0 + hc - 0.5 * g * dt * dt
    disc = JUMP_SPEED * JUMP_SPEED - 2.0 * g * dz
    t_tot = (JUMP_SPEED + math.sqrt(disc if disc > 0.0 else 0.0)) / g
    t = u * t_tot
    return f0 + JUMP_SPEED * t - 0.5 * g * t * t
TELE_RUNWAY_DIST = 96      # forward exit center travel (112u front edge) clear of walls/drops under 300 u/s kick
TELE_RUNWAY_DROP = 48      # floor drop depth flagged along the forward exit runway
TELE_NEAR_DROP = 64        # drop depth flagged when unblocked within TELE_NEAR_MARGIN of exit bbox
TELE_NEAR_MARGIN = 48      # minimum clearance from exit 32x32 bbox to an unblocked >=64u drop
# Q1 info_teleport_destination writes origin at dz+32 and QuakeC/KTX teleport_touch adds +27
# (player origin dz+59, standing hull [-24, +32] -> feet dz+35, head dz+91).
Q1_TELE_FEET_OFFSET = 35.0
Q1_TELE_HEAD_OFFSET = Q1_TELE_FEET_OFFSET + HEAD  # 91.0
Q1_TELE_HEAD_MARGIN = 1.0                         # >1u clearance above dz+91 against clipnode epsilon
Q1_WATERLEVEL2_OFFSET = 28.0                      # QW pmove.c waterlevel 2 at origin+4 = feet+28 (damps momentum)
BASE_STRUCTURAL_MATS = frozenset({None, 'pillar', 'pbase', 'pcap'})
SLAB_STRUCTURAL_MATS = frozenset({'bridge', 'canopy', 'overhang', 'perch'})
STRUCTURAL_MATS = BASE_STRUCTURAL_MATS | SLAB_STRUCTURAL_MATS
CEIL_COFFER_MATS = frozenset({'None', 'canopy', 'overhang'})  # shallow (<64u) flush ceiling drops
NON_SUPPORT_MATS = frozenset({'sky', 'lamp'})   # non-load-bearing grid markers (open sky / ceiling lamp boxes)
MIN_CEIL_HANG_DEPTH = 64                        # shallow (<64u) flush ceiling drops are decorative coffers
CRUCIFIED_WALL_MAX_DIST = 16                    # max distance behind a crucified zombie's back to solid wall
CRUCIFIED_WALL_MAX_EMBED = 4                    # max depth a crucified zombie origin may sit inside solid wall

_Q2_EXCLUSIVE_ITEMS = frozenset({
    'weapon_shotgun', 'weapon_machinegun', 'weapon_chaingun', 'weapon_hyperblaster',
    'weapon_railgun', 'weapon_bfg', 'weapon_blaster',
    'ammo_shells', 'ammo_bullets', 'ammo_cells', 'ammo_grenades', 'ammo_rockets', 'ammo_slugs',
    'item_armor_jacket', 'item_armor_combat', 'item_armor_body', 'item_armor_shard',
    'item_health_small', 'item_health_large', 'item_health_mega',
    'item_quad', 'item_invulnerability', 'item_enviro', 'item_breather', 'item_silencer',
    'item_power_screen', 'item_power_shield', 'item_adrenaline', 'item_bandolier', 'item_pack',
    'item_tech1', 'item_tech2', 'item_tech3', 'item_tech4',
})


def _ensure_games():
    global _games
    if _games is not None:
        return _games
    here = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else ''
    if here and os.path.isfile(os.path.join(here, 'games.py')):
        if here not in sys.path:
            sys.path.insert(0, here)
        import games as _g
        _games = _g
        return _games
    return None


def resolve_game(d=None, game=None):
    """Return `(game_name, GameSpec_or_None)` for `d` and optional explicit `game` override.

    Detects Q2 from explicit `game`, `d['game']`, `misc_teleporters`, `player_starts`, or
    Q2-exclusive item classnames; defaults to QW (`'qw'`).
    """
    if game is not None:
        if hasattr(game, 'name') and hasattr(game, 'items'):
            return game.name, game
        gmod = _ensure_games()
        if gmod is not None:
            spec = gmod.get_game(str(game))
            return spec.name, spec
        norm = str(game).strip().lower()
        if norm in ('q2', 'quake2'):
            raise ImportError('qmap/games.py is required for Quake 2 checks')
        if norm in ('q1', 'qw', 'quake', 'quake1', 'quakeworld'):
            return 'qw', None
        raise ValueError(f'Unknown game {game!r}')

    raw = d.get('game') if isinstance(d, dict) else None
    if raw:
        return resolve_game(d=None, game=raw)

    is_q2 = False
    if isinstance(d, dict):
        if d.get('misc_teleporters') or 'player_starts' in d:
            is_q2 = True
        else:
            for it in d.get('items', ()):
                if it and it[0] in _Q2_EXCLUSIVE_ITEMS:
                    is_q2 = True
                    break
    if is_q2:
        gmod = _ensure_games()
        if gmod is None:
            raise ImportError('qmap/games.py is required for Quake 2 checks')
        return 'q2', gmod.Q2
    gmod = _games
    return 'qw', (gmod.QW if gmod is not None else None)


def liquid_kind(tex, game='qw', contents=None):
    """Classify a liquid texture ('lava', 'slime', 'water', or None).

    Under QW/Q1 (default), matches ericw-tools qbsp '*' prefix rules (kept inline and stdlib-only
    for standalone exec() callers). Under Q2, uses `.wal_json` `contents` when provided (matching
    qbsp); falls back to explicit water/lava/slime leaf names only when no contents metadata was
    recorded, returning None for non-liquid contents or unrecognized names.
    """
    t = (tex or '').lower()
    if str(game).strip().lower() in ('q2', 'quake2'):
        if contents is not None:
            raw = [contents] if isinstance(contents, (str, int)) else list(contents)
            mask = 0
            tokens = set()
            for c in raw:
                if isinstance(c, int) and not isinstance(c, bool):
                    mask |= c
                else:
                    s = str(c).strip().upper()
                    if s:
                        tokens.add(s)
            if 'LAVA' in tokens or (mask & (1 << 3)):
                return 'lava'
            if 'SLIME' in tokens or (mask & (1 << 4)):
                return 'slime'
            if 'WATER' in tokens or (mask & (1 << 5)):
                return 'water'
            return None
        if not t:
            return None
        leaf = t.lstrip('*').rsplit('/', 1)[-1]
        if not leaf:
            return None
        if 'lava' in leaf:
            return 'lava'
        if 'slime' in leaf:
            return 'slime'
        if 'water' in leaf:
            return 'water'
        return None
    if not t.startswith('*'):
        return None
    if t[1:].startswith('lava'):
        return 'lava'
    if t[1:].startswith('slime'):
        return 'slime'
    return 'water'


# ------------------------------------------------------------------ 2D polygon geometry
def poly_pt_dist(pts, x, y):
    """Exact 2D distance from point (x, y) to convex CCW polygon pts (0.0 if inside/on)."""
    n = len(pts)
    inside = True
    best = 1e18
    for k in range(n):
        ax, ay = pts[k]
        bx, by = pts[(k + 1) % n]
        dx, dy = bx - ax, by - ay
        if dx * (y - ay) - dy * (x - ax) < -1e-9:
            inside = False
        L2 = dx * dx + dy * dy
        t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / L2)) if L2 > 0 else 0.0
        d = math.hypot(x - (ax + t * dx), y - (ay + t * dy))
        if d < best:
            best = d
    return 0.0 if inside else best


def _seg_seg_dist(a, b, c, d):
    def cross(o, u, v):
        return (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0])

    def on_seg(o, u, p):
        return (min(o[0], u[0]) - 1e-9 <= p[0] <= max(o[0], u[0]) + 1e-9
                and min(o[1], u[1]) - 1e-9 <= p[1] <= max(o[1], u[1]) + 1e-9)

    c1, c2 = cross(a, b, c), cross(a, b, d)
    c3, c4 = cross(c, d, a), cross(c, d, b)
    if c1 * c2 < 0 and c3 * c4 < 0:
        return 0.0
    if abs(c1) < 1e-9 and on_seg(a, b, c):
        return 0.0
    if abs(c2) < 1e-9 and on_seg(a, b, d):
        return 0.0
    if abs(c3) < 1e-9 and on_seg(c, d, a):
        return 0.0
    if abs(c4) < 1e-9 and on_seg(c, d, b):
        return 0.0

    def pt_seg(p, u, v):
        dx, dy = v[0] - u[0], v[1] - u[1]
        L2 = dx * dx + dy * dy
        t = max(0.0, min(1.0, ((p[0] - u[0]) * dx + (p[1] - u[1]) * dy) / L2)) if L2 > 0 else 0.0
        return math.hypot(p[0] - (u[0] + t * dx), p[1] - (u[1] + t * dy))

    return min(pt_seg(a, c, d), pt_seg(b, c, d), pt_seg(c, a, b), pt_seg(d, a, b))


def poly_poly_dist(P, Q):
    """Exact 2D Euclidean distance between two convex CCW polygons (0.0 if touching/overlapping)."""
    for x, y in P:
        if poly_pt_dist(Q, x, y) == 0.0:
            return 0.0
    for x, y in Q:
        if poly_pt_dist(P, x, y) == 0.0:
            return 0.0
    best = 1e18
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        for j in range(len(Q)):
            c, d = Q[j], Q[(j + 1) % len(Q)]
            dist = _seg_seg_dist(a, b, c, d)
            if dist < best:
                best = dist
    return best


def _poly_seg_dist(P, s0, s1):
    """Exact 2D Euclidean distance from convex CCW polygon P to segment [s0, s1]."""
    if poly_pt_dist(P, s0[0], s0[1]) == 0.0 or poly_pt_dist(P, s1[0], s1[1]) == 0.0:
        return 0.0
    best = 1e18
    n = len(P)
    for k in range(n):
        dist = _seg_seg_dist(P[k], P[(k + 1) % n], s0, s1)
        if dist < best:
            best = dist
            if best == 0.0:
                return 0.0
    return best


def poly_clip_area(P, Q):
    """Intersection area of two convex CCW polygons (Sutherland-Hodgman)."""
    poly = list(P)
    for k in range(len(Q)):
        ax, ay = Q[k]
        bx, by = Q[(k + 1) % len(Q)]
        ex, ey = bx - ax, by - ay
        inp = poly
        poly = []
        if not inp:
            return 0.0
        s = inp[-1]
        for e in inp:
            se = ex * (e[1] - ay) - ey * (e[0] - ax)
            ss = ex * (s[1] - ay) - ey * (s[0] - ax)
            if se >= -1e-9:
                if ss < -1e-9:
                    denom = ss - se
                    t = ss / denom if abs(denom) > 1e-12 else 0.0
                    poly.append((s[0] + t * (e[0] - s[0]), s[1] + t * (e[1] - s[1])))
                poly.append(e)
            elif ss >= -1e-9:
                denom = ss - se
                t = ss / denom if abs(denom) > 1e-12 else 0.0
                poly.append((s[0] + t * (e[0] - s[0]), s[1] + t * (e[1] - s[1])))
            s = e
    if len(poly) < 3:
        return 0.0
    area = 0.0
    for k in range(len(poly)):
        x1, y1 = poly[k]
        x2, y2 = poly[(k + 1) % len(poly)]
        area += x1 * y2 - x2 * y1
    return 0.5 * abs(area)


# ------------------------------------------------------------------ grid helpers
def build_air(cols, NX, NY, BOT, TOP):
    out = []
    for i in range(NX):
        row = []
        for j in range(NY):
            segs = sorted((a, b) for a, b, _ in cols[i][j])
            col_air, z = [], BOT
            for a, b in segs:
                if a > z:
                    col_air.append((z, a))
                z = max(z, b)
            if z < TOP:
                col_air.append((z, TOP))
            row.append(col_air)
        out.append(row)
    return out


def _subtract_air_spans(spans, zlo, zhi):
    out = []
    for a, b in spans:
        if zhi <= a or zlo >= b:
            out.append((a, b))
        else:
            if zlo > a:
                out.append((a, zlo))
            if zhi < b:
                out.append((zhi, b))
    return out


def build_player_air(AIR, clips, XMIN, YMIN, C, NX, NY):
    """Apply invisible `clips` (`CLIP` / `PLAYERCLIP`) volumes onto a copy of `AIR` for player
    movement, reachability, spawn/item floor, and stair/ramp checks while keeping `AIR` and
    `solid_at()` visual-only (so `clip()` never blocks sightlines, hitscan, or visual checks).

    Uses a symmetric `0.5 * C * C` cell-overlap threshold (`>= 8u` on a 16u cell) so thin 4u
    flush wall shims do not falsely shrink 16u doorways on the coarse grid while >= 8u clip
    barriers, corner bevels, and ramps register cleanly (exact 1u player-hull clearance is
    checked on the compiled BSP by `vprofile.py`)."""
    if not clips:
        return AIR
    out = [[list(AIR[i][j]) for j in range(NY)] for i in range(NX)]
    half_cell = 0.5 * C * C - 1e-6
    for cl in clips:
        if not isinstance(cl, dict):
            continue
        ckind = cl.get('kind')
        if ckind == 'box':
            r = cl.get('rect')
            if not isinstance(r, (list, tuple)) or len(r) != 4:
                continue
            x0, y0, x1, y1 = map(float, r)
            z0, z1 = float(cl['z0']), float(cl['z1'])
            if x1 <= x0 or y1 <= y0 or z1 <= z0:
                continue
            i0 = max(0, int(math.floor((x0 - XMIN) / C)))
            i1 = min(NX, int(math.ceil((x1 - XMIN) / C)))
            j0 = max(0, int(math.floor((y0 - YMIN) / C)))
            j1 = min(NY, int(math.ceil((y1 - YMIN) / C)))
            for i in range(i0, i1):
                cx0, cx1 = XMIN + i * C, XMIN + (i + 1) * C
                ox = min(cx1, x1) - max(cx0, x0)
                if ox <= 0.0:
                    continue
                for j in range(j0, j1):
                    cy0, cy1 = YMIN + j * C, YMIN + (j + 1) * C
                    oy = min(cy1, y1) - max(cy0, y0)
                    if ox * oy >= half_cell:
                        out[i][j] = _subtract_air_spans(out[i][j], z0, z1)
        elif ckind == 'prism':
            pts = cl.get('points')
            if not isinstance(pts, (list, tuple)) or len(pts) < 3:
                continue
            P = [(float(p[0]), float(p[1])) for p in pts]
            z0, z1 = float(cl['z0']), float(cl['z1'])
            if z1 <= z0:
                continue
            xs = [p[0] for p in P]
            ys = [p[1] for p in P]
            i0 = max(0, int(math.floor((min(xs) - XMIN) / C)))
            i1 = min(NX, int(math.ceil((max(xs) - XMIN) / C)))
            j0 = max(0, int(math.floor((min(ys) - YMIN) / C)))
            j1 = min(NY, int(math.ceil((max(ys) - YMIN) / C)))
            for i in range(i0, i1):
                cx0, cx1 = XMIN + i * C, XMIN + (i + 1) * C
                for j in range(j0, j1):
                    cy0, cy1 = YMIN + j * C, YMIN + (j + 1) * C
                    cell_poly = [(cx0, cy0), (cx1, cy0), (cx1, cy1), (cx0, cy1)]
                    if poly_clip_area(cell_poly, P) >= half_cell:
                        out[i][j] = _subtract_air_spans(out[i][j], z0, z1)
        elif ckind == 'ramp':
            r = cl.get('rect')
            axis = cl.get('axis')
            sg = cl.get('sign', 1)
            if not isinstance(r, (list, tuple)) or len(r) != 4 or axis not in ('x', 'y'):
                continue
            x0, y0, x1, y1 = map(float, r)
            z0, z1 = float(cl['z0']), float(cl['z1'])
            zb = float(cl.get('z_base', z0))
            run = (x1 - x0) if axis == 'x' else (y1 - y0)
            if run <= 0.0 or x1 <= x0 or y1 <= y0 or z1 <= z0:
                continue
            i0 = max(0, int(math.floor((x0 - XMIN) / C)))
            i1 = min(NX, int(math.ceil((x1 - XMIN) / C)))
            j0 = max(0, int(math.floor((y0 - YMIN) / C)))
            j1 = min(NY, int(math.ceil((y1 - YMIN) / C)))
            for i in range(i0, i1):
                cx0, cx1 = XMIN + i * C, XMIN + (i + 1) * C
                ox = min(cx1, x1) - max(cx0, x0)
                if ox <= 0.0:
                    continue
                for j in range(j0, j1):
                    cy0, cy1 = YMIN + j * C, YMIN + (j + 1) * C
                    oy = min(cy1, y1) - max(cy0, y0)
                    if ox * oy < half_cell:
                        continue
                    d_pos = (
                        (cx0 - x0) if (axis == 'x' and sg > 0) else
                        (x1 - cx1) if axis == 'x' else
                        (cy0 - y0) if sg > 0 else
                        (y1 - cy1)
                    )
                    d_pos = max(0.0, min(run, d_pos))
                    h = int(math.floor(z0 + (z1 - z0) * d_pos / run + 1e-6))
                    if h > zb:
                        out[i][j] = _subtract_air_spans(out[i][j], zb, h)
    return out


def check_floating_clips(d, AIR, reach, *, step_h=STEP, max_gap=FLOATING_CLIP_MAX_GAP):
    """Detect reachable walkable floors created by invisible `clips` (`CLIP` / `PLAYERCLIP`)
    sitting over `> max_gap` units of open visual air in pre-clip `AIR`.

    Legitimate `stairs(..., clip=True)` ramps hover at most 16u above their visible step treads
    (`<= 24u`), while carved-away clipped stairs or floating clip bridges leave reachable floors
    spanning open visual air and are grouped into contiguous components.
    """
    if not d.get('clips') or not reach:
        return []
    C, XMIN, YMIN, NX, NY = d['C'], d['XMIN'], d['YMIN'], d['NX'], d['NY']
    flagged = {}
    for node in reach:
        i, j, z = node
        vis_spans = AIR[i][j]
        if any(a == z for a, _b in vis_spans):
            continue
        # A 32-wide player centered on a 16u cell overlaps orthogonally adjacent cells, so a
        # flush CLIP over 16u planks with 16u gaps (or a 1-cell ledge rim) is supported whenever
        # an orthogonal neighbor has a visible floor at the same height z (matching vprofile.py).
        if any(
            0 <= i + di < NX and 0 <= j + dj < NY
            and any(a == z for a, _b in AIR[i + di][j + dj])
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1))
        ):
            continue
        # Only flag if visual geometry at z - 0.5 is open air extending > max_gap below z.
        gap = None
        for a, b in vis_spans:
            if a < z - 0.5 and b > z - 0.5:
                gap = z - a
                break
        if gap is not None and gap > max_gap:
            flagged[(i, j, z)] = float(gap)
    if not flagged:
        return []
    seen = set()
    by_col = {}
    for i, j, z in flagged:
        by_col.setdefault((i, j), []).append(z)
    comps = []
    for key in sorted(flagged):
        if key in seen:
            continue
        comp = []
        st = [key]
        seen.add(key)
        while st:
            ci, cj, cz = st.pop()
            comp.append((ci, cj, cz, flagged[(ci, cj, cz)]))
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1), (0, 0)):
                for nz in by_col.get((ci + di, cj + dj), ()):
                    nk = (ci + di, cj + dj, nz)
                    if nk not in seen and abs(nz - cz) <= step_h + 1:
                        seen.add(nk)
                        st.append(nk)
        xs = [XMIN + ci * C for ci, _cj, _cz, _g in comp]
        ys = [YMIN + cj * C for _ci, cj, _cz, _g in comp]
        zs = [cz for _ci, _cj, cz, _g in comp]
        max_g = max(g for _ci, _cj, _cz, g in comp)
        comps.append(dict(
            x0=min(xs), x1=max(xs) + C,
            y0=min(ys), y1=max(ys) + C,
            zlo=min(zs), zhi=max(zs),
            cells=len(comp),
            area=len(comp) * C * C,
            max_gap=round(max_g, 1) + 0.0,
        ))
    comps.sort(key=lambda c_: (-c_['area'], c_['x0'], c_['y0'], c_['zlo']))
    return comps


def _buttress_synthetic_floor_tops(d):
    """Return `{(i, j, z): ((di, dj), ...)}` for synthetic stand-in tops produced by solid
    steep-sloped `buttress()` primitives in `cols` that do not correspond to any standable
    surface, mapped to their downhill unit step direction(s) away from the buttress wall.

    `template/_core.py:buttress(..., solid=True)` writes conservative 16u staircase
    stand-ins (`'diag'` or `'ceil_slope'`) up to each cell's conservative height `zb`.
    On unstandable sloped faces (`normal.z < 0.7`, i.e. steeper than ~45.6 deg, or
    `taper='bottom'`), any cell whose stand-in top lies purely on the sloped face
    (`c_near >= d_top`, including all cells when `taper='top'` and `top_depth == 0`,
    and all stepped outer cells where `zb < z1`) has no flat floor at `zb` in the
    compiled BSP. Excluding those synthetic tops from `nodes` (unless backed by a real
    non-stand-in solid, prism top, clip top, or another buttress's real top) prevents
    false `unreached floor cells` warnings while keeping solid blocking in
    `AIR`/`PLAYER_AIR` intact, and the downhill direction lets `_neighbours_walk()`
    model one-way slides down steep buttressed ledges.
    """
    buttresses = d.get('buttresses') or ()
    if not buttresses:
        return {}
    C = d['C']
    XMIN, YMIN, NX, NY = d['XMIN'], d['YMIN'], d['NX'], d['NY']
    cols = d['cols']
    real_tops = set()
    cand_tops = {}
    for bt in buttresses:
        if len(bt) < 4:
            continue
        rr, sd, z0, z1 = bt[0], bt[1], bt[2], bt[3]
        top_depth = float(bt[4]) if len(bt) > 4 and bt[4] is not None else 0.0
        taper = bt[5] if len(bt) > 5 and bt[5] is not None else 'top'
        solid = bool(bt[7]) if len(bt) > 7 else True
        if not solid or sd not in ('-x', '+x', '-y', '+y') or taper not in ('top', 'bottom'):
            continue
        if not isinstance(rr, (list, tuple)) or len(rr) != 4 or z1 <= z0:
            continue
        x0, y0, x1, y1 = map(float, rr)
        axis = 'x' if sd in ('-x', '+x') else 'y'
        sg = 1 if sd in ('-x', '-y') else -1
        depth = (x1 - x0) if axis == 'x' else (y1 - y0)
        if depth <= 1e-6:
            continue
        wall_u = x0 if sd == '-x' else x1 if sd == '+x' else y0 if sd == '-y' else y1
        d_bot = depth if taper == 'top' else top_depth
        d_top = top_depth if taper == 'top' else depth
        dd = d_bot - d_top
        dz = float(z1) - float(z0)
        if abs(dd) <= 1e-6:
            continue
        slope_standable = (taper == 'top' and dd > 0.0 and dd / math.hypot(dd, dz) >= 0.7)
        i0 = max(0, int(math.floor((x0 - XMIN) / C)))
        i1 = min(NX, int(math.ceil((x1 - XMIN) / C)))
        j0 = max(0, int(math.floor((y0 - YMIN) / C)))
        j1 = min(NY, int(math.ceil((y1 - YMIN) / C)))
        for i in range(i0, i1):
            cx0, cx1 = XMIN + i * C, XMIN + (i + 1) * C
            if cx1 <= x0 + 1e-6 or cx0 >= x1 - 1e-6:
                continue
            for j in range(j0, j1):
                cy0, cy1 = YMIN + j * C, YMIN + (j + 1) * C
                if cy1 <= y0 + 1e-6 or cy0 >= y1 - 1e-6:
                    continue
                # Keep cell-height math in sync with template/_core.py:buttress().
                c_near = ((cx0 - wall_u) if sg > 0 else (wall_u - cx1)) if axis == 'x' else (
                    (cy0 - wall_u) if sg > 0 else (wall_u - cy1))
                c_near = max(0.0, c_near)
                if c_near >= depth - 1e-6:
                    continue
                if taper == 'top':
                    t_hi = 1.0 if c_near <= d_top else (d_bot - c_near) / dd
                    za, zb = int(z0), int(math.ceil(z0 + dz * min(1.0, max(0.0, t_hi))))
                else:
                    t_lo = 0.0 if c_near <= d_bot else (c_near - d_bot) / (-dd)
                    za, zb = int(math.floor(z0 + dz * min(1.0, max(0.0, t_lo)))), int(z1)
                if zb <= za:
                    continue
                if slope_standable or c_near < d_top - 1e-6:
                    real_tops.add((i, j, zb))
                else:
                    downhill = (sg, 0) if axis == 'x' else (0, sg)
                    dirs = cand_tops.setdefault((i, j, zb), [])
                    if downhill not in dirs:
                        dirs.append(downhill)
    for k in real_tops:
        cand_tops.pop(k, None)
    if not cand_tops:
        return {}

    # Keep any cell top that also coincides with a prism top or a player-solid clip top.
    prism_boxes = []
    for pr in d.get('prisms') or ():
        if len(pr) < 3:
            continue
        pts = [(float(p[0]), float(p[1])) for p in pr[0]]
        if len(pts) < 3:
            continue
        area2 = sum(pts[k][0] * pts[(k + 1) % len(pts)][1] - pts[(k + 1) % len(pts)][0] * pts[k][1]
                    for k in range(len(pts)))
        if area2 < 0.0:
            pts.reverse()
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        prism_boxes.append((pts, float(pr[2]), min(xs), max(xs), min(ys), max(ys)))

    clips = d.get('clips') or ()
    half_cell = 0.5 * C * C

    def _clip_top_matches(i, j, zb):
        if not clips:
            return False
        cx0, cx1 = XMIN + i * C, XMIN + (i + 1) * C
        cy0, cy1 = YMIN + j * C, YMIN + (j + 1) * C
        cell_poly = None
        for cl in clips:
            ckind = cl.get('kind')
            if ckind == 'box':
                r = cl.get('rect')
                if not isinstance(r, (list, tuple)) or len(r) != 4:
                    continue
                if abs(float(cl['z1']) - zb) > 1e-6 or float(cl['z1']) <= float(cl['z0']):
                    continue
                ox = min(cx1, float(r[2])) - max(cx0, float(r[0]))
                oy = min(cy1, float(r[3])) - max(cy0, float(r[1]))
                if ox > 0.0 and oy > 0.0 and ox * oy >= half_cell:
                    return True
            elif ckind == 'prism':
                pts = cl.get('points')
                if not isinstance(pts, (list, tuple)) or len(pts) < 3:
                    continue
                if abs(float(cl['z1']) - zb) > 1e-6 or float(cl['z1']) <= float(cl['z0']):
                    continue
                if cell_poly is None:
                    cell_poly = [(cx0, cy0), (cx1, cy0), (cx1, cy1), (cx0, cy1)]
                P = [(float(p[0]), float(p[1])) for p in pts]
                area2 = sum(P[k][0] * P[(k + 1) % len(P)][1] - P[(k + 1) % len(P)][0] * P[k][1]
                            for k in range(len(P)))
                if area2 < 0.0:
                    P.reverse()
                if poly_clip_area(cell_poly, P) >= half_cell:
                    return True
            elif ckind == 'ramp':
                r = cl.get('rect')
                axis = cl.get('axis')
                sg = cl.get('sign', 1)
                if not isinstance(r, (list, tuple)) or len(r) != 4 or axis not in ('x', 'y'):
                    continue
                x0, y0, x1, y1 = map(float, r)
                run = (x1 - x0) if axis == 'x' else (y1 - y0)
                if run <= 0.0 or x1 <= x0 or y1 <= y0 or float(cl['z1']) <= float(cl['z0']):
                    continue
                ox = min(cx1, x1) - max(cx0, x0)
                oy = min(cy1, y1) - max(cy0, y0)
                if ox <= 0.0 or oy <= 0.0 or ox * oy < half_cell:
                    continue
                d_pos = (
                    (cx0 - x0) if (axis == 'x' and sg > 0) else
                    (x1 - cx1) if axis == 'x' else
                    (cy0 - y0) if sg > 0 else
                    (y1 - cy1)
                )
                d_pos = max(0.0, min(run, d_pos))
                h = int(math.floor(float(cl['z0']) + (float(cl['z1']) - float(cl['z0'])) * d_pos / run + 1e-6))
                if h > float(cl.get('z_base', cl['z0'])) and h == zb:
                    return True
        return False

    # Keep any cell top that also coincides with a sloped_ceil() / gable_ceil() / barrel_vault()
    # flat top face at top_z or a solid truss(..., tie=True) horizontal tie-beam top at
    # z_bot + beam_h (both write 'ceil_slope' stand-ins in cols alongside real flat top brushes).
    flat_top_rects = []
    for sc in d.get('sloped_ceils') or ():
        if len(sc) < 6:
            continue
        rr, z_lo_s, top_z_s = sc[0], sc[3], sc[5]
        if not isinstance(rr, (list, tuple)) or len(rr) != 4:
            continue
        z_top_cell = int(math.ceil(float(top_z_s)))
        if int(math.floor(float(z_lo_s))) < z_top_cell:
            flat_top_rects.append((float(rr[0]), float(rr[1]), float(rr[2]), float(rr[3]), z_top_cell))
    for tr in d.get('trusses') or ():
        if len(tr) < 9:
            continue
        rr, z_bot_t, beam_h_t, tie_t, solid_t = tr[0], tr[2], tr[4], bool(tr[6]), bool(tr[8])
        if not (solid_t and tie_t) or not isinstance(rr, (list, tuple)) or len(rr) != 4:
            continue
        z_top_cell = int(z_bot_t + beam_h_t)
        if z_top_cell > int(z_bot_t):
            flat_top_rects.append((float(rr[0]), float(rr[1]), float(rr[2]), float(rr[3]), z_top_cell))

    synthetic = {}
    for (i, j, zb), dirs in cand_tops.items():
        col = cols[i][j]
        has_standin = False
        has_real = False
        for _sa, sb, sm in col:
            if abs(sb - zb) <= 1e-6:
                if sm in ('diag', 'ceil_slope'):
                    has_standin = True
                else:
                    has_real = True
                    break
        if has_real or not has_standin:
            continue
        cx0, cx1 = XMIN + i * C, XMIN + (i + 1) * C
        cy0, cy1 = YMIN + j * C, YMIN + (j + 1) * C
        if flat_top_rects and any(
            fz == zb and cx1 > fx0 + 1e-6 and cx0 < fx1 - 1e-6
            and cy1 > fy0 + 1e-6 and cy0 < fy1 - 1e-6
            for fx0, fy0, fx1, fy1, fz in flat_top_rects
        ):
            continue
        if prism_boxes:
            cell_poly = [(cx0, cy0), (cx1, cy0), (cx1, cy1), (cx0, cy1)]
            if any(abs(pz1 - zb) <= 1e-6 and px1 > cx0 + 1e-6 and px0 < cx1 - 1e-6
                   and py1 > cy0 + 1e-6 and py0 < cy1 - 1e-6
                   and poly_clip_area(cell_poly, pts) > 1e-6
                   for pts, pz1, px0, px1, py0, py1 in prism_boxes):
                continue
        if _clip_top_matches(i, j, zb):
            continue
        synthetic[(i, j, zb)] = tuple(dirs)
    return synthetic


# ------------------------------------------------------------------ prism separation
def check_prism_separation(d, AIR, min_sep=DEFAULT_MIN_PRISM_SEP):
    """Distance from every prism() obstacle footprint to other prisms, fill() rects, and walls at
    walkable player heights. Flags separations below min_sep (default 64).

    Walkable bridge slabs (kind == 'bridge') are skipped. Steps belonging to the same staircase
    component (kind == 'stair', grouped either explicitly via prism_groups or transitively through
    abutting step geometry with <= STEP top-height delta) are exempt from warning against each
    other, against structural wall prisms (kind None) when the step itself touches a segment in
    that wall's prism_group (<= 2u,
    Z-overlapping, or <= 16u when bracketed by both a lower and a higher touching step of the same
    staircase so spiral stairs clear low-sided columns) and that wall segment is either touched by
    some step of the staircase or a smooth connected continuation (<= 35 deg room-side deflection)
    along the same prism_group past the end of the stair, when another step of the staircase
    touches that wall segment and either all tied shortest lines (plus their midpoint) from the
    step to the wall stay within 4u of the staircase's other steps (a stair running past the
    wall's end) or the step lies on a smooth, strictly receding physical step chain leaving an
    end-on flush anchor on that wall (a curved or straight stair turning cleanly away from the
    wall its foot or top meets),
    and against their mounted backing walls (including grid wall cells sealed behind a touched
    structural wall prism or its prism_group, contiguous grid wall runs behind another step's
    mounted plane when the stair's other steps fill the gap or leave that wall end-on, and the
    wall plane a step is sunk <= 16u into) / upper landing faces (including 'bridge' decks
    met directly or through an abutting kind='bridge' landing prism), while freestanding obstacles
    (e.g. pillars, crates), unattached walls, and separate staircases within min_sep are still
    flagged. Wall-attached structural prisms
    (kind None, e.g. chamfer() / diag_wall() / rotunda()) are allowed flush contact with their
    mounting wall half-planes, flush 'rail'/'bridge' runs meeting them with no air gap, and
    edge/vertex contact with another structural prism without interior overlap; freestanding
    prisms (e.g. 'pillar', 'crate') fail at dist < min_sep including 0. Each flagged gap must
    have a walkable floor at that height locally in or beside the gap (not borrowed from an
    unrelated ramp or stair elsewhere in the prism's padded bounding box).
    """
    prisms = d.get('prisms', [])
    if not prisms:
        return []
    prism_groups = d.get('prism_groups') or []
    groups = [prism_groups[k] if k < len(prism_groups) else None for k in range(len(prisms))]
    C, XMIN, YMIN, NX, NY, BOT = (d[k] for k in ('C', 'XMIN', 'YMIN', 'NX', 'NY', 'BOT'))
    cols = d['cols']
    probs = []
    meta = []
    for P, z0, z1, kind in prisms:
        xs = [p[0] for p in P]
        ys = [p[1] for p in P]
        meta.append((min(xs), min(ys), max(xs), max(ys), sum(xs) / len(xs), sum(ys) / len(ys)))

    def _collect_edge_mounts(P, i0_, i1_, j0_, j1_):
        mounts = []
        n_v = len(P)
        for k in range(n_v):
            ax, ay = P[k]
            bx, by = P[(k + 1) % n_v]
            L = math.hypot(bx - ax, by - ay)
            if L <= 1e-9:
                continue
            tx, ty = (bx - ax) / L, (by - ay) / L
            enx, eny = ty, -tx
            ei0 = max(i0_, int((min(ax, bx) - C - XMIN) // C))
            ei1 = min(i1_, int((max(ax, bx) + C - XMIN) // C) + 1)
            ej0 = max(j0_, int((min(ay, by) - C - YMIN) // C))
            ej1 = min(j1_, int((max(ay, by) + C - YMIN) // C) + 1)
            mcells = []
            for i in range(ei0, ei1):
                bx0 = XMIN + i * C
                for j in range(ej0, ej1):
                    by0 = YMIN + j * C
                    box = [(bx0, by0), (bx0 + C, by0), (bx0 + C, by0 + C), (bx0, by0 + C)]
                    sd = [(u - ax) * enx + (v - ay) * eny for u, v in box]
                    if min(sd) < -1e-6:
                        continue
                    on_edge = [(u - ax) * tx + (v - ay) * ty for (u, v), s in zip(box, sd) if s <= 1e-6]
                    if len(on_edge) >= 2 and min(max(on_edge), L) - max(min(on_edge), 0.0) > 1e-3:
                        mcells.append((i, j))
            if mcells:
                mounts.append((ax, ay, tx, ty, L, enx, eny, mcells))
        return mounts

    def _shared_seam_normal(Pa, Pb, acx, acy, bcx, bcy):
        """If Pa and Pb share a positive-length anti-parallel boundary seam (within 2u, >= 4u
        overlap), return the unit seam normal pointing out of Pa toward Pb, else None."""
        best_ov = 0.0
        best_n = None
        na_v, nb_v = len(Pa), len(Pb)
        for ia in range(na_v):
            a0, a1 = Pa[ia], Pa[(ia + 1) % na_v]
            dax, day = a1[0] - a0[0], a1[1] - a0[1]
            La = math.hypot(dax, day)
            if La < 4.0 - 1e-6:
                continue
            uax, uay = dax / La, day / La
            nax, nay = uay, -uax
            if (acx - a0[0]) * nax + (acy - a0[1]) * nay > 0.0:
                nax, nay = -nax, -nay
            for ib in range(nb_v):
                b0, b1 = Pb[ib], Pb[(ib + 1) % nb_v]
                dbx, dby = b1[0] - b0[0], b1[1] - b0[1]
                Lb = math.hypot(dbx, dby)
                if Lb < 4.0 - 1e-6:
                    continue
                ubx, uby = dbx / Lb, dby / Lb
                nbx, nby = uby, -ubx
                if (bcx - b0[0]) * nbx + (bcy - b0[1]) * nby > 0.0:
                    nbx, nby = -nbx, -nby
                if nax * nbx + nay * nby > -0.98:
                    continue
                sd0 = (b0[0] - a0[0]) * nax + (b0[1] - a0[1]) * nay
                sd1 = (b1[0] - a0[0]) * nax + (b1[1] - a0[1]) * nay
                if max(abs(sd0), abs(sd1)) > 2.0 + 1e-6:
                    continue
                tb0 = (b0[0] - a0[0]) * uax + (b0[1] - a0[1]) * uay
                tb1 = (b1[0] - a0[0]) * uax + (b1[1] - a0[1]) * uay
                ov = min(La, max(tb0, tb1)) - max(0.0, min(tb0, tb1))
                if ov >= 4.0 - 1e-6 and ov > best_ov:
                    best_ov = ov
                    best_n = (nax, nay)
        return best_n

    # Group neighbouring kind == 'stair' prisms belonging to the same staircase (either sharing an
    # explicit prism_group or connected through abutting steps with top heights within STEP).
    # Also record stair_phys_adj (physically abutting steps with <= STEP height delta and shared
    # seam normal) separately from prism_group links so unrelated stories sharing a prism_group
    # never chain together.
    stair_idxs = [idx for idx, (_, _, _, kind) in enumerate(prisms) if kind == 'stair']
    stair_comp = {}
    stair_comp_members = {}
    stair_phys_adj = {idx: [] for idx in stair_idxs}
    stair_phys_comp = {}
    stair_phys_members = {}
    if stair_idxs:
        stair_adj = {idx: [] for idx in stair_idxs}
        for a_pos, idx in enumerate(stair_idxs):
            P, z0, z1, _ = prisms[idx]
            x0_, y0_, x1_, y1_, acx, acy = meta[idx]
            for jdx in stair_idxs[a_pos + 1:]:
                same_grp = groups[idx] is not None and groups[idx] == groups[jdx]
                if same_grp:
                    stair_adj[idx].append(jdx)
                    stair_adj[jdx].append(idx)
                Q, qz0, qz1, _ = prisms[jdx]
                if abs(z1 - qz1) > STEP or z0 > qz1 + STEP or qz0 > z1 + STEP:
                    continue
                qx0_, qy0_, qx1_, qy1_, bcx, bcy = meta[jdx]
                if qx1_ + 2.0 < x0_ or qx0_ - 2.0 > x1_ or qy1_ + 2.0 < y0_ or qy0_ - 2.0 > y1_:
                    continue
                if poly_poly_dist(P, Q) <= 2.0 + 1e-6:
                    if not same_grp:
                        stair_adj[idx].append(jdx)
                        stair_adj[jdx].append(idx)
                    seam_n = _shared_seam_normal(P, Q, acx, acy, bcx, bcy)
                    if seam_n is not None:
                        stair_phys_adj[idx].append((jdx, seam_n[0], seam_n[1]))
                        stair_phys_adj[jdx].append((idx, -seam_n[0], -seam_n[1]))
        comp_id = 0
        for idx in stair_idxs:
            if idx in stair_comp:
                continue
            members = []
            q = deque([idx])
            stair_comp[idx] = comp_id
            while q:
                cur = q.popleft()
                members.append(cur)
                for nxt in stair_adj[cur]:
                    if nxt not in stair_comp:
                        stair_comp[nxt] = comp_id
                        q.append(nxt)
            stair_comp_members[comp_id] = members
            comp_id += 1
        pcomp_id = 0
        for idx in stair_idxs:
            if idx in stair_phys_comp:
                continue
            pmembers = []
            pq = deque([idx])
            stair_phys_comp[idx] = pcomp_id
            while pq:
                cur = pq.popleft()
                pmembers.append(cur)
                for nxt, _ux, _uy in stair_phys_adj[cur]:
                    if nxt not in stair_phys_comp:
                        stair_phys_comp[nxt] = pcomp_id
                        pq.append(nxt)
            stair_phys_members[pcomp_id] = pmembers
            pcomp_id += 1

    wall_idxs = [idx for idx, (_, _, _, kind) in enumerate(prisms) if kind is None]

    def _stair_touches_wall(m, w):
        if prisms[m][1] >= prisms[w][2] or prisms[m][2] <= prisms[w][1]:
            return False
        mx0, my0, mx1, my1, _, _ = meta[m]
        wx0, wy0, wx1, wy1, _, _ = meta[w]
        if wx1 + 2.0 < mx0 or wx0 - 2.0 > mx1 or wy1 + 2.0 < my0 or wy0 - 2.0 > my1:
            return False
        return poly_poly_dist(prisms[m][0], prisms[w][0]) <= 2.0 + 1e-6

    def _step_wall_hits(sidx, peers):
        hits = [w for w in peers if _stair_touches_wall(sidx, w)]
        if hits:
            return hits
        sx0, sy0, sx1, sy1, _, _ = meta[sidx]
        near = []
        for w in peers:
            if prisms[sidx][1] >= prisms[w][2] or prisms[sidx][2] <= prisms[w][1]:
                continue
            wx0, wy0, wx1, wy1, _, _ = meta[w]
            if wx1 + 16.0 < sx0 or wx0 - 16.0 > sx1 or wy1 + 16.0 < sy0 or wy0 - 16.0 > sy1:
                continue
            if poly_poly_dist(prisms[sidx][0], prisms[w][0]) <= 16.0 + 1e-6:
                near.append(w)
        if not near:
            return []
        top = prisms[sidx][2]
        tops = [
            prisms[m][2] for m in stair_comp_members[stair_comp[sidx]]
            if m != sidx and any(_stair_touches_wall(m, w) for w in peers)
        ]
        return near if (any(t < top for t in tops) and any(t > top for t in tops)) else []

    def _closest_pt_on_poly(poly, x, y):
        if poly_pt_dist(poly, x, y) == 0.0:
            return x, y
        best_d = 1e18
        best_pt = poly[0]
        n_v = len(poly)
        for k in range(n_v):
            ax, ay = poly[k]
            bx, by = poly[(k + 1) % n_v]
            dx, dy = bx - ax, by - ay
            L2 = dx * dx + dy * dy
            t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / L2)) if L2 > 0.0 else 0.0
            qx, qy = ax + t * dx, ay + t * dy
            dd = math.hypot(x - qx, y - qy)
            if dd < best_d:
                best_d = dd
                best_pt = (qx, qy)
        return best_pt

    def _steps_fill_gap_to_poly(Ps, Ptarget, others):
        """True when all tied shortest lines between Ps and Ptarget (plus the midpoint between
        the farthest tied pair) stay within 4.0u of the step polygons in others."""
        if not others:
            return False
        lines = [(x, y, *_closest_pt_on_poly(Ptarget, x, y)) for x, y in Ps]
        lines += [(*_closest_pt_on_poly(Ps, x, y), x, y) for x, y in Ptarget]
        L = min(math.hypot(ax - bx, ay - by) for ax, ay, bx, by in lines)
        # A step face parallel to the wall has several equally short lines: all of them, and the
        # midpoint between the farthest tied pair, must be filled.
        lines = [q for q in lines if math.hypot(q[0] - q[2], q[1] - q[3]) <= L + 0.05]
        if len(lines) > 1:
            q0, q1 = max(
                ((a, b) for i, a in enumerate(lines) for b in lines[i + 1:]),
                key=lambda ab: math.hypot(ab[0][0] - ab[1][0], ab[0][1] - ab[1][1])
                + math.hypot(ab[0][2] - ab[1][2], ab[0][3] - ab[1][3]),
            )
            lines.append(tuple(0.5 * (u + v) for u, v in zip(q0, q1)))
        n = max(2, int(L // 2.0))
        return all(
            min(poly_pt_dist(prisms[m][0], ax + (bx - ax) * k / n, ay + (by - ay) * k / n) for m in others) <= 4.0 + 1e-6
            for ax, ay, bx, by in lines
            for k in range(n + 1)
        )

    def _stair_leaves_end_on(sidx, Ptarget, tz0, tz1):
        """True when sidx lies on a smooth (<= 35 deg/step), strictly receding physical step chain
        starting from an end-on flush anchor step on Ptarget (e.g. a quarter-turn curved stair or
        perpendicular flight whose foot/top meets a prism() or fill() wall cleanly). Rejects
        side-mounted stairs with set-back steps/landings, tangential curve-aways, sharp doglegs,
        parallel runs, and > 90 deg curves returning toward Ptarget."""
        pcomp = stair_phys_comp.get(sidx)
        if pcomp is None:
            return False
        phys = [
            m for m in stair_phys_members[pcomp]
            if prisms[m][1] < tz1 and prisms[m][2] > tz0
        ]
        if len(phys) < 2:
            return False
        phys_set = set(phys)
        cos_turn = math.cos(math.radians(35.0))
        dist_cache = {}

        def _pdist(m):
            val = dist_cache.get(m)
            if val is None:
                val = poly_poly_dist(prisms[m][0], Ptarget)
                dist_cache[m] = val
            return val

        def _tied_closest(Pm, dm):
            lines = [(x, y, *_closest_pt_on_poly(Ptarget, x, y)) for x, y in Pm]
            lines += [(*_closest_pt_on_poly(Pm, x, y), x, y) for x, y in Ptarget]
            return [(ax, ay) for ax, ay, bx, by in lines if math.hypot(ax - bx, ay - by) <= dm + 0.05]

        # Find end-on anchor steps in phys: a step with a flush (or <= 16u sunk) >= 16u contact
        # edge against an opposing face of Ptarget whose physical neighbour leaves outward along
        # the edge's inward normal (not sliding parallel along Ptarget).
        tx0 = min(p[0] for p in Ptarget)
        ty0 = min(p[1] for p in Ptarget)
        tx1 = max(p[0] for p in Ptarget)
        ty1 = max(p[1] for p in Ptarget)
        tcx = sum(p[0] for p in Ptarget) / len(Ptarget)
        tcy = sum(p[1] for p in Ptarget) / len(Ptarget)
        target_edges = []
        n_tv = len(Ptarget)
        for tk in range(n_tv):
            w0, w1 = Ptarget[tk], Ptarget[(tk + 1) % n_tv]
            wdx, wdy = w1[0] - w0[0], w1[1] - w0[1]
            wl = math.hypot(wdx, wdy)
            if wl < 16.0 - 1e-6:
                continue
            wnx, wny = wdy / wl, -wdx / wl
            if (tcx - w0[0]) * wnx + (tcy - w0[1]) * wny > 0.0:
                wnx, wny = -wnx, -wny
            target_edges.append((w0, w1, wnx, wny))
        if not target_edges:
            return False

        anchors = []
        for m in phys:
            if m == sidx:
                continue
            mx0_, my0_, mx1_, my1_, mcx, mcy = meta[m]
            if mx1_ + 2.0 < tx0 or mx0_ - 2.0 > tx1 or my1_ + 2.0 < ty0 or my0_ - 2.0 > ty1:
                continue
            if _pdist(m) > 2.0 + 1e-6:
                continue
            Pm = prisms[m][0]
            n_v = len(Pm)
            nbs = [(nb, ux, uy) for nb, ux, uy in stair_phys_adj[m] if nb in phys_set]
            if not nbs:
                continue
            for k in range(n_v):
                p0, p1 = Pm[k], Pm[(k + 1) % n_v]
                ex, ey = p1[0] - p0[0], p1[1] - p0[1]
                el = math.hypot(ex, ey)
                if el < 16.0 - 1e-6:
                    continue
                etx, ety = ex / el, ey / el
                inx, iny = -ety, etx
                if (mcx - p0[0]) * inx + (mcy - p0[1]) * iny < 0.0:
                    inx, iny = -inx, -iny
                edge_flush = False
                for w0, w1, wnx, wny in target_edges:
                    if wnx * inx + wny * iny < 0.99:
                        continue
                    sd0 = (p0[0] - w0[0]) * wnx + (p0[1] - w0[1]) * wny
                    sd1 = (p1[0] - w0[0]) * wnx + (p1[1] - w0[1]) * wny
                    if (min(sd0, sd1) < -16.0 - 1e-6 or max(sd0, sd1) > 2.0 + 1e-6):
                        continue
                    tw0 = (w0[0] - p0[0]) * etx + (w0[1] - p0[1]) * ety
                    tw1 = (w1[0] - p0[0]) * etx + (w1[1] - p0[1]) * ety
                    if min(el, max(tw0, tw1)) - max(0.0, min(tw0, tw1)) >= 16.0 - 1e-6:
                        edge_flush = True
                        break
                if not edge_flush:
                    continue
                if any(
                    ux * inx + uy * iny >= cos_turn
                    for nb, ux, uy in nbs
                ):
                    anchors.append((m, inx, iny))

        # Steps reaching sidx from opposing anchor sides, for the middle step of an odd-step
        # half-turn whose two tied closest corners sit on the steps either side of it.
        meets = []
        for m0, inx, iny in anchors:
            visited = {m0}
            q = deque([(m0, inx, iny, _pdist(m0))])
            while q:
                cur, ucx, ucy, d_cur = q.popleft()
                Pcur = prisms[cur][0]
                for nxt, ux, uy in stair_phys_adj[cur]:
                    if nxt in visited or nxt not in phys_set:
                        continue
                    if ucx * ux + ucy * uy < cos_turn:
                        continue
                    # A flat middle landing is entered square to the wall normal (outward == 0): it may
                    # only qualify through meets, when reached from both ends.
                    outward = ux * inx + uy * iny
                    if outward <= 1e-3 and (nxt != sidx or outward < -1e-3):
                        continue
                    d_nxt = _pdist(nxt)
                    if d_nxt <= d_cur + 1e-4:
                        continue
                    tied = _tied_closest(prisms[nxt][0], d_nxt)
                    if outward <= 1e-3 or any(poly_pt_dist(Pcur, ax, ay) > 2.0 + 1e-6 for ax, ay in tied):
                        if nxt == sidx:
                            meets.append((cur, ux, uy, tied))
                        continue
                    if nxt == sidx:
                        return True
                    visited.add(nxt)
                    q.append((nxt, ux, uy, d_nxt))
        if len(meets) >= 2:
            tied = meets[0][3]
            if max(math.hypot(a[0] - b[0], a[1] - b[1]) for a in tied for b in tied) <= 32.0:
                for i_m, (m1, u1x, u1y, _) in enumerate(meets):
                    for m2, u2x, u2y, _ in meets[i_m + 1:]:
                        if m1 == m2 or -(u1x * u2x + u1y * u2y) < cos_turn:
                            continue
                        if all(
                            poly_pt_dist(prisms[m1][0], ax, ay) <= 2.0 + 1e-6
                            or poly_pt_dist(prisms[m2][0], ax, ay) <= 2.0 + 1e-6
                            for ax, ay in tied
                        ):
                            return True
        return False

    def _own_steps_fill_gap(sidx, widx):
        """True when another step of the staircase touches widx and either every tied shortest
        line (plus their midpoint) from sidx to widx stays within 4.0u of the staircase's other
        steps (the stair runs past the wall's end), or sidx lies on a smooth receding physical
        chain leaving an end-on flush anchor on widx."""
        wz0, wz1 = prisms[widx][1], prisms[widx][2]
        sz1 = prisms[sidx][2]
        max_dz = min_sep + HEAD
        others = [
            m for m in stair_comp_members[stair_comp[sidx]]
            if m != sidx and prisms[m][1] < wz1 and prisms[m][2] > wz0
            and abs(prisms[m][2] - sz1) <= max_dz
        ]
        if any(_stair_touches_wall(m, widx) for m in others):
            if _steps_fill_gap_to_poly(prisms[sidx][0], prisms[widx][0], others):
                return True
        return _stair_leaves_end_on(sidx, prisms[widx][0], wz0, wz1)

    def _seg_blocked_by_prisms(ax, ay, bx, by, walls):
        dx, dy = bx - ax, by - ay
        L = math.hypot(dx, dy)
        if L <= 1e-6:
            return False
        nx, ny = -dy / L, dx / L
        for w in walls:
            Pw = prisms[w][0]
            t0, t1 = 0.0, 1.0
            n_v = len(Pw)
            for k in range(n_v):
                vx, vy = Pw[k]
                ux, uy = Pw[(k + 1) % n_v]
                ex, ey = ux - vx, uy - vy
                num = (ax - vx) * ey - (ay - vy) * ex
                den = dx * ey - dy * ex
                if abs(den) <= 1e-12:
                    if num > 1e-6:
                        t1 = -1.0
                        break
                elif den > 0.0:
                    t1 = min(t1, -num / den)
                else:
                    t0 = max(t0, -num / den)
                if t0 > t1:
                    break
            if (t1 - t0) * L > 0.5:
                tm = 0.5 * (t0 + t1)
                mx, my = ax + tm * dx, ay + tm * dy
                if (any(poly_pt_dist(prisms[u][0], mx + 0.02 * nx, my + 0.02 * ny) <= 1e-6 for u in walls)
                        and any(poly_pt_dist(prisms[u][0], mx - 0.02 * nx, my - 0.02 * ny) <= 1e-6 for u in walls)):
                    return True
        return False

    def _is_sealed_behind_walls(P, box, sealing, sealing_mounts):
        for ax, ay, tx, ty, enx, eny, spans in sealing_mounts:
            if min((u - ax) * enx + (v - ay) * eny for u, v in box) < -1e-6:
                continue
            pr = [(u - ax) * tx + (v - ay) * ty for u, v in box]
            b_lo, b_hi = min(pr), max(pr)
            if any(min(b_hi, hi) - max(b_lo, lo) > 1e-3 for lo, hi in spans):
                return True
        bcx = (box[0][0] + box[2][0]) * 0.5
        bcy = (box[0][1] + box[2][1]) * 0.5
        p0x, p0y = _closest_pt_on_poly(P, bcx, bcy)
        p1x = min(max(p0x, box[0][0]), box[2][0])
        p1y = min(max(p0y, box[0][1]), box[2][1])
        return _seg_blocked_by_prisms(p0x, p0y, p1x, p1y, sealing)

    def _room_side_seam_deflection(Pa, Pb, px, py):
        """If convex CCW polygons Pa and Pb share a positive-length anti-parallel seam edge,
        return the deflection angle (radians) between their boundary directions at the seam
        endpoint closest to (px, py) (the room/stair side), or None if they share no seam."""
        na, nb = len(Pa), len(Pb)
        best = None
        for ia in range(na):
            a0, a1 = Pa[ia], Pa[(ia + 1) % na]
            da = (a1[0] - a0[0], a1[1] - a0[1])
            La = math.hypot(*da)
            if La < 0.1:
                continue
            ua = (da[0] / La, da[1] / La)
            for ib in range(nb):
                b0, b1 = Pb[ib], Pb[(ib + 1) % nb]
                db = (b1[0] - b0[0], b1[1] - b0[1])
                Lb = math.hypot(*db)
                if Lb < 0.1:
                    continue
                ub = (db[0] / Lb, db[1] / Lb)
                if ua[0] * ub[0] + ua[1] * ub[1] > -0.999:
                    continue
                perp = abs((b0[0] - a0[0]) * (-ua[1]) + (b0[1] - a0[1]) * ua[0])
                if perp > 0.1:
                    continue
                tb0 = (b0[0] - a0[0]) * ua[0] + (b0[1] - a0[1]) * ua[1]
                tb1 = (b1[0] - a0[0]) * ua[0] + (b1[1] - a0[1]) * ua[1]
                t_lo = max(0.0, min(tb0, tb1))
                t_hi = min(La, max(tb0, tb1))
                if t_hi - t_lo <= 0.1:
                    continue
                p_lo = (a0[0] + t_lo * ua[0], a0[1] + t_lo * ua[1])
                p_hi = (a0[0] + t_hi * ua[0], a0[1] + t_hi * ua[1])
                if math.hypot(p_lo[0] - px, p_lo[1] - py) <= math.hypot(p_hi[0] - px, p_hi[1] - py):
                    va = (
                        (Pa[(ia - 1) % na][0] - a0[0], Pa[(ia - 1) % na][1] - a0[1])
                        if t_lo <= 0.1 else (-ua[0], -ua[1])
                    )
                    vb = (
                        (Pb[(ib + 2) % nb][0] - b1[0], Pb[(ib + 2) % nb][1] - b1[1])
                        if abs(tb1 - t_lo) <= 0.1 else (ub[0], ub[1])
                    )
                else:
                    va = (
                        (Pa[(ia + 2) % na][0] - a1[0], Pa[(ia + 2) % na][1] - a1[1])
                        if La - t_hi <= 0.1 else (ua[0], ua[1])
                    )
                    vb = (
                        (Pb[(ib - 1) % nb][0] - b0[0], Pb[(ib - 1) % nb][1] - b0[1])
                        if abs(tb0 - t_hi) <= 0.1 else (-ub[0], -ub[1])
                    )
                l1, l2 = math.hypot(*va), math.hypot(*vb)
                if l1 < 0.1 or l2 < 0.1:
                    continue
                dot = (va[0] * vb[0] + va[1] * vb[1]) / (l1 * l2)
                defl = math.acos(max(-1.0, min(1.0, -dot)))
                if best is None or defl < best:
                    best = defl
        return best

    def _is_smooth_wall_continuation(sidx, widx, step_hits, peers):
        """Return True when widx continues smoothly (<= 35 deg per seam and total room-side
        deflection) from a facet in step_hits along shared seams in the same prism_group."""
        if len(peers) <= 1:
            return False
        scx, scy = meta[sidx][4], meta[sidx][5]
        max_turn = math.radians(35.0)
        best_turn = {w0: 0.0 for w0 in step_hits}
        q = deque(step_hits)
        while q:
            cur = q.popleft()
            cur_t = best_turn[cur]
            Pcur, cz0, cz1, _ = prisms[cur]
            cx0, cy0, cx1, cy1, _, _ = meta[cur]
            for nxt in peers:
                Pn, nz0, nz1, _ = prisms[nxt]
                if nz1 <= cz0 or nz0 >= cz1:
                    continue
                nx0, ny0, nx1, ny1, _, _ = meta[nxt]
                if nx1 + 0.2 < cx0 or nx0 - 0.2 > cx1 or ny1 + 0.2 < cy0 or ny0 - 0.2 > cy1:
                    continue
                defl = _room_side_seam_deflection(Pcur, Pn, scx, scy)
                if defl is None or defl > max_turn:
                    continue
                nt = cur_t + defl
                if nt > max_turn + 1e-6:
                    continue
                if nxt == widx:
                    return True
                if nt < best_turn.get(nxt, 1e9) - 1e-6:
                    best_turn[nxt] = nt
                    q.append(nxt)
        return False

    # Precompute per-prism edge mounts for structural (kind=None) and stair (kind='stair') prisms
    # so grouped curved walls / rotundas and multi-step staircases pool their backing-wall planes.
    all_edge_mounts = {}
    group_members = {}
    for idx, (P, z0, z1, kind) in enumerate(prisms):
        if kind in (None, 'stair'):
            x0_, y0_, x1_, y1_, _, _ = meta[idx]
            pad_ = min_sep + C
            all_edge_mounts[idx] = _collect_edge_mounts(
                P,
                max(0, int((x0_ - pad_ - XMIN) // C)), min(NX, int((x1_ + pad_ - XMIN) // C) + 1),
                max(0, int((y0_ - pad_ - YMIN) // C)), min(NY, int((y1_ + pad_ - YMIN) // C) + 1),
            )
            if kind is None and groups[idx] is not None:
                group_members.setdefault(groups[idx], []).append(idx)

    # Record each staircase's own prism stand-in spans in cols[i][j] so a step never treats
    # another step's 'stair' grid cell as a backing wall or landing surface.
    stair_own_spans = {}
    for comp_id, members in stair_comp_members.items():
        own = stair_own_spans[comp_id] = {}
        for m_idx in members:
            Pm, mz0, mz1, _ = prisms[m_idx]
            mx0, my0, mx1, my1, _, _ = meta[m_idx]
            for i in range(max(0, int((mx0 - XMIN) // C)), min(NX, int((mx1 - XMIN) // C) + 1)):
                bx = XMIN + i * C
                for j in range(max(0, int((my0 - YMIN) // C)), min(NY, int((my1 - YMIN) // C) + 1)):
                    by = YMIN + j * C
                    if poly_clip_area(Pm, [(bx, by), (bx + C, by), (bx + C, by + C), (bx, by + C)]) > 0.5:
                        own.setdefault((i, j), []).append((mz0, mz1))

    def _is_own_stair_span(comp_id, i, j, a, b, m):
        if m != 'stair':
            return False
        return any(
            pz0 - 1e-6 <= a and b <= pz1 + 1e-6
            for pz0, pz1 in stair_own_spans.get(comp_id, {}).get((i, j), ())
        )

    # For each staircase component, collect upper-landing grid cells behind an exposed landing
    # face touched by a landing-height step of the stair (or by a landing-height kind='bridge'
    # prism meeting the stair's top) so angled/curved stairs meeting an axial or bridge landing
    # pass cleanly without exempting freestanding walls or room side walls under a gallery that
    # share the landing's top height.
    stair_mount_mats = (None, 'wall', 'ramp', 'stair', 'stair_step', 'flank', 'bridge')
    bridge_idxs = [idx for idx, (_, _, _, kind) in enumerate(prisms) if kind == 'bridge']
    stair_landing_cells = {}
    stair_bridge_landings = {}   # comp_id -> (cells reached only through a 'bridge' prism, landing prisms)
    for comp_id, members, use_bridges in [
        (c_, m_, ub) for c_, m_ in stair_comp_members.items() for ub in (False, True)
    ]:
        # Include any kind='bridge' prism abutting a step of this staircase at landing height
        # (e.g. a curved landing slab bridging a spiral stair's top step to an axial bridge deck).
        landing_prisms = list(members)
        for b_idx in bridge_idxs if use_bridges else ():
            Pb, bz0, bz1, _ = prisms[b_idx]
            bx0_, by0_, bx1_, by1_, _, _ = meta[b_idx]
            for m_idx in members:
                Pm, mz0, mz1, _ = prisms[m_idx]
                if abs(bz1 - mz1) > STEP or bz0 >= mz1 or bz1 <= mz0:
                    continue
                mx0, my0, mx1, my1, _, _ = meta[m_idx]
                if bx1_ + 2.0 < mx0 or bx0_ - 2.0 > mx1 or by1_ + 2.0 < my0 or by0_ - 2.0 > my1:
                    continue
                if poly_poly_dist(Pb, Pm) <= 2.0 + 1e-6:
                    landing_prisms.append(b_idx)
                    break
        if use_bridges and len(landing_prisms) == len(members):
            continue
        cx0 = min(meta[m][0] for m in landing_prisms)
        cy0 = min(meta[m][1] for m in landing_prisms)
        cx1 = max(meta[m][2] for m in landing_prisms)
        cy1 = max(meta[m][3] for m in landing_prisms)
        pad_ = min_sep + C
        ci0 = max(0, int((cx0 - pad_ - XMIN) // C))
        ci1 = min(NX, int((cx1 + pad_ - XMIN) // C) + 1)
        cj0 = max(0, int((cy0 - pad_ - YMIN) // C))
        cj1 = min(NY, int((cy1 + pad_ - YMIN) // C) + 1)
        landing_seeds = set()
        for m_idx in landing_prisms:
            Pm, mz0, mz1, _ = prisms[m_idx]
            mx0, my0, mx1, my1, _, _ = meta[m_idx]
            si0 = max(ci0, int((mx0 - C - XMIN) // C))
            si1 = min(ci1, int((mx1 + C - XMIN) // C) + 1)
            sj0 = max(cj0, int((my0 - C - YMIN) // C))
            sj1 = min(cj1, int((my1 + C - YMIN) // C) + 1)
            for i in range(si0, si1):
                bx = XMIN + i * C
                for j in range(sj0, sj1):
                    by = YMIN + j * C
                    box = [(bx, by), (bx + C, by), (bx + C, by + C), (bx, by + C)]
                    if poly_poly_dist(Pm, box) > 2.0 + 1e-6:
                        continue
                    for a, b, m in cols[i][j]:
                        if _is_own_stair_span(comp_id, i, j, a, b, m):
                            continue
                        if m not in stair_mount_mats or b <= mz0 or a >= mz1:
                            continue
                        if abs(b - mz1) <= STEP:
                            landing_seeds.add(((i, j), b))
        exempt = set(landing_seeds)
        lq = deque(landing_seeds)
        while lq:
            (li, lj), lb = lq.popleft()
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ni, nj = li + di, lj + dj
                if not (ci0 <= ni < ci1 and cj0 <= nj < cj1) or ((ni, nj), lb) in exempt:
                    continue
                if any(
                    m in stair_mount_mats and b == lb and not _is_own_stair_span(comp_id, ni, nj, a, b, m)
                    for a, b, m in cols[ni][nj]
                ):
                    exempt.add(((ni, nj), lb))
                    lq.append(((ni, nj), lb))
        planes_by_lb = {}
        for (li, lj), lb in landing_seeds:
            bx, by = XMIN + li * C, YMIN + lj * C
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                if ((li + di, lj + dj), lb) in exempt:
                    continue
                if di:
                    fx = bx + (C if di > 0 else 0)
                    s0, s1, lim = (fx, by), (fx, by + C), di * fx
                else:
                    fy = by + (C if dj > 0 else 0)
                    s0, s1, lim = (bx, fy), (bx + C, fy), dj * fy
                for m_idx in landing_prisms:
                    Pm, mz0, mz1, _ = prisms[m_idx]
                    if abs(lb - mz1) > STEP or mz0 >= lb:
                        continue
                    if max(di * x + dj * y for x, y in Pm) > lim + 1.0 and _poly_seg_dist(Pm, s0, s1) <= 2.0 + 1e-6:
                        planes_by_lb.setdefault(lb, set()).add((di, dj, lim))
                        break
        found = {
            ((li, lj), lb)
            for (li, lj), lb in exempt
            if any(
                max(di * (XMIN + li * C), di * (XMIN + li * C + C))
                + max(dj * (YMIN + lj * C), dj * (YMIN + lj * C + C)) <= lim + 1e-6
                for di, dj, lim in planes_by_lb.get(lb, ())
            )
        }
        if use_bridges:
            stair_bridge_landings[comp_id] = (found - stair_landing_cells[comp_id], landing_prisms)
        else:
            stair_landing_cells[comp_id] = found

    def _floor_near_gap(Pa, pa_bbox, Pb, pb_bbox, dist, f_cells):
        """Return True if at least one walkable cell in f_cells lies in or immediately beside
        the narrow gap between Pa and Pb (within max(dist, 24) of both and sum <= max(dist + C, 46))."""
        lim_each = max(dist, 24.0) + 1e-6
        lim_sum = max(dist + C, 46.0) + 1e-6
        ax0, ay0, ax1, ay1 = pa_bbox
        bx0, by0, bx1, by1 = pb_bbox
        rx0 = max(ax0, bx0) - lim_each - C
        rx1 = min(ax1, bx1) + lim_each + C
        ry0 = max(ay0, by0) - lim_each - C
        ry1 = min(ay1, by1) + lim_each + C
        for fi, fj in f_cells:
            fx = XMIN + fi * C
            fy = YMIN + fj * C
            if fx + C < rx0 or fx > rx1 or fy + C < ry0 or fy > ry1:
                continue
            fbox = [(fx, fy), (fx + C, fy), (fx + C, fy + C), (fx, fy + C)]
            da = poly_poly_dist(fbox, Pa)
            if da > lim_each:
                continue
            db = poly_poly_dist(fbox, Pb)
            if db <= lim_each and da + db <= lim_sum:
                return True
        return False

    def _gap_runs_under_landing(Pa, box, top, f):
        """Return True if the midpoint of the shortest line between Pa and box lies on floor f with
        walkable headroom below a slab whose top is at the landing height (an open lower floor)."""
        lines = [(x, y, *_closest_pt_on_poly(box, x, y)) for x, y in Pa]
        lines += [(*_closest_pt_on_poly(Pa, x, y), x, y) for x, y in box]
        dists = [math.hypot(ax - bx, ay - by) for ax, ay, bx, by in lines]
        best = min(dists)
        if best <= 2.0:
            return False   # touching: a joint, not a gap
        tied = [q for q, dd in zip(lines, dists) if dd <= best + 1e-5]
        mx = sum(0.5 * (ax + bx) for ax, _ay, bx, _by in tied) / len(tied)
        my = sum(0.5 * (ay + by) for _ax, ay, _bx, by in tied) / len(tied)
        ci = int((mx - XMIN) // C)
        cj = int((my - YMIN) // C)
        spans = cols[ci][cj] if 0 <= ci < NX and 0 <= cj < NY else ()
        return any(b == top and a >= f + HEAD for a, b, _m in spans) and not any(
            a < f + HEAD and b > f + STEP for a, b, _m in spans
        )

    def _seg_filled_by_cells(Pa, Pb, comp_cells, wall_ids):
        """Return True if a shortest segment between Pa and Pb has no open air along its
        interior (every interior sample lies inside comp_cells or one of wall_ids)."""
        best_d = 1e18
        best_seg = None
        for x, y in Pa:
            qx, qy = _closest_pt_on_poly(Pb, x, y)
            dd = math.hypot(x - qx, y - qy)
            if dd < best_d:
                best_d = dd
                best_seg = (x, y, qx, qy)
        for x, y in Pb:
            qx, qy = _closest_pt_on_poly(Pa, x, y)
            dd = math.hypot(x - qx, y - qy)
            if dd < best_d:
                best_d = dd
                best_seg = (qx, qy, x, y)
        if best_seg is None or best_d <= 1e-6:
            return True
        ax, ay, bx, by = best_seg
        n = max(2, int(best_d // 2.0) + 1)
        for k in range(1, n):
            sx = ax + (bx - ax) * k / n
            sy = ay + (by - ay) * k / n
            ci = int((sx - XMIN) // C)
            cj = int((sy - YMIN) // C)
            covered = (ci, cj) in comp_cells
            if not covered:
                # Sample on a grid line can belong to either adjacent cell in comp_cells.
                on_x = abs((sx - XMIN) - round((sx - XMIN) / C) * C) <= 1e-5
                on_y = abs((sy - YMIN) - round((sy - YMIN) / C) * C) <= 1e-5
                if on_x and (ci - 1, cj) in comp_cells:
                    covered = True
                elif on_y and (ci, cj - 1) in comp_cells:
                    covered = True
                elif on_x and on_y and (ci - 1, cj - 1) in comp_cells:
                    covered = True
            if not covered and any(poly_pt_dist(prisms[w][0], sx, sy) <= 1e-6 for w in wall_ids):
                covered = True
            if not covered:
                return False
        return True

    buttress_fake_tops = _buttress_synthetic_floor_tops(d)
    stair_sunk_cache = {}
    for idx, (P, z0, z1, kind) in enumerate(prisms):
        if kind == 'bridge':
            continue
        x0, y0, x1, y1, cx, cy = meta[idx]
        p_bbox = (x0, y0, x1, y1)
        pad = min_sep + C
        i0 = max(0, int((x0 - pad - XMIN) // C))
        i1 = min(NX, int((x1 + pad - XMIN) // C) + 1)
        j0 = max(0, int((y0 - pad - YMIN) // C))
        j1 = min(NY, int((y1 + pad - YMIN) // C) + 1)
        floor_cells = {}
        TOP = d['TOP']
        for i in range(i0, i1):
            for j in range(j0, j1):
                # Use air spans with 'diag' prism stand-ins ignored so a 16u 'diag' voxel
                # over-approximation never hides the real room floor inside a narrow (< 16u) gap
                # between an angled prism and an obstacle, while keeping non-prism floors local.
                cur_z = BOT
                for sa, sb, sm in sorted(cols[i][j]):
                    if sm == 'diag':
                        continue
                    if sa > cur_z:
                        if (cur_z > BOT and sa - cur_z > HEAD and z0 < cur_z + HEAD and z1 > cur_z + STEP
                                and (i, j, cur_z) not in buttress_fake_tops):
                            floor_cells.setdefault(cur_z, []).append((i, j))
                    if sb > cur_z:
                        cur_z = sb
                if (cur_z < TOP and cur_z > BOT and TOP - cur_z > HEAD and z0 < cur_z + HEAD and z1 > cur_z + STEP
                        and (i, j, cur_z) not in buttress_fake_tops):
                    floor_cells.setdefault(cur_z, []).append((i, j))
                # Tops of 'diag' stand-ins are real floors too (e.g. a polygon dais or curved balcony),
                # except synthetic stair-stepped tops of steep unstandable solid buttress faces.
                for a, b in AIR[i][j]:
                    if (a > BOT and b - a > HEAD and z0 < a + HEAD and z1 > a + STEP
                            and (i, j, a) not in buttress_fake_tops):
                        cells = floor_cells.setdefault(a, [])
                        if not cells or cells[-1] != (i, j):
                            cells.append((i, j))
        if not floor_cells:
            continue
        attached_kind = kind is None
        is_stair = kind == 'stair'
        klabel = kind or 'wall'

        # 1. Prism vs every other prism overlapping vertically at a walkable floor
        for jdx in range(idx + 1, len(prisms)):
            Q, qz0, qz1, qkind = prisms[jdx]
            if qkind == 'bridge':
                continue
            if groups[idx] is not None and groups[idx] == groups[jdx]:
                continue
            if is_stair and qkind == 'stair' and stair_comp.get(idx) == stair_comp.get(jdx):
                continue
            if qz1 <= z0 or qz0 >= z1:
                continue
            qx0, qy0, qx1, qy1, qcx, qcy = meta[jdx]
            if qx1 + min_sep < x0 or qx0 - min_sep > x1 or qy1 + min_sep < y0 or qy0 - min_sep > y1:
                continue
            shared_f = [f for f in floor_cells if qz0 < f + HEAD and qz1 > f + STEP]
            if not shared_f:
                continue
            dist = poly_poly_dist(P, Q)
            if dist < min_sep - 1e-6:
                q_bbox = (qx0, qy0, qx1, qy1)
                local_f = [f for f in shared_f if _floor_near_gap(P, p_bbox, Q, q_bbox, dist, floor_cells[f])]
                if not local_f:
                    continue
                if (is_stair and qkind is None) or (attached_kind and qkind == 'stair'):
                    sidx, widx = (idx, jdx) if is_stair else (jdx, idx)
                    peers = group_members.get(groups[widx], [widx]) if groups[widx] is not None else [widx]
                    step_hits = _step_wall_hits(sidx, peers)
                    if step_hits and (
                        any(_stair_touches_wall(m, widx) for m in stair_comp_members[stair_comp[sidx]])
                        or _is_smooth_wall_continuation(sidx, widx, step_hits, peers)
                    ):
                        continue
                    if _own_steps_fill_gap(sidx, widx):
                        continue
                if (dist <= 1e-6 and poly_clip_area(P, Q) < 1.0
                        and attached_kind and qkind is None):
                    continue
                qklabel = qkind or 'wall'
                probs.append(
                    f'prism #{idx} ({klabel} @ {cx:.0f},{cy:.0f}) <-> prism #{jdx} '
                    f'({qklabel} @ {qcx:.0f},{qcy:.0f}) z={min(local_f)}: dist {dist:.1f} < {min_sep}'
                )

        # 2. Prism vs non-prism grid solids (walls, fill() rects, stairs) at each nearby floor.
        # Wall-attached structural prisms (kind=None, e.g. chamfers, rotunda wedges) and staircases
        # (kind='stair') may sit flush on backing walls: an edge is mounted on a floor band only
        # when a backing grid wall cell overlapping that band lies completely on its outward side
        # with positive-length collinear face contact. Grouped structural walls (curved_wall /
        # rotunda) share their active backing-wall planes per floor band; staircase steps use their
        # own flush (or <= 16u sunk) wall planes directly, while grid wall runs behind another
        # step's mounted plane are exempted only when the stair's other steps fill the gap or leave
        # that wall run end-on (avoiding both set-back fill() gap misses and curved corner false
        # warnings).
        floor_bands = [(f, max(f + STEP, z0), min(f + HEAD, z1)) for f in sorted(floor_cells)]
        if attached_kind:
            if groups[idx] is not None:
                mount_sources = group_members.get(groups[idx], [idx])
            else:
                mount_sources = [idx]
        elif is_stair:
            mount_sources = [idx]
        else:
            mount_sources = []

        backing_mats = ('wall', 'ramp', 'stair', 'stair_step', 'flank', 'bridge')
        stair_exempt_cells = stair_landing_cells.get(stair_comp[idx], ()) if is_stair else ()
        bridged_cells, bridged_prisms = (
            stair_bridge_landings.get(stair_comp[idx], ((), ())) if is_stair else ((), ())
        )
        bridged_others = [m for m in bridged_prisms if m != idx]
        stair_near_peers = (
            [m for m in stair_comp_members.get(stair_comp[idx], ())
             if m != idx and abs(prisms[m][2] - z1) <= min_sep + HEAD]
            if is_stair else ()
        )
        stair_phys_peers = (
            [m for m in stair_phys_members.get(stair_phys_comp.get(idx), ()) if m != idx]
            if is_stair else ()
        )
        stair_plane_peers = (
            list(dict.fromkeys(stair_near_peers + stair_phys_peers))
            if is_stair else ()
        )
        if is_stair and stair_plane_peers:
            comp_all = stair_comp_members.get(stair_comp[idx], [idx])
            comp_i0 = max(0, int((min(meta[m][0] for m in comp_all) - C - XMIN) // C))
            comp_i1 = min(NX, int((max(meta[m][2] for m in comp_all) + C - XMIN) // C) + 1)
            comp_j0 = max(0, int((min(meta[m][1] for m in comp_all) - C - YMIN) // C))
            comp_j1 = min(NY, int((max(meta[m][3] for m in comp_all) + C - YMIN) // C) + 1)
        else:
            comp_i0 = comp_i1 = comp_j0 = comp_j1 = 0
        touched_wall_prisms = [w for w in wall_idxs if _stair_touches_wall(idx, w)] if is_stair else ()
        best_grid = None
        for f, zlo, zhi in floor_bands:
            f_cells = floor_cells[f]
            band_bridged_others = (
                [m for m in bridged_others if prisms[m][1] < f + HEAD and prisms[m][2] > f + STEP]
                if bridged_cells else ()
            )

            def _cell_backing_span(ci_, cj_, mz0_=None, mz1_=None):
                if not (0 <= ci_ < NX and 0 <= cj_ < NY):
                    return None
                bx_, by_ = XMIN + ci_ * C, YMIN + cj_ * C
                box_ = [(bx_, by_), (bx_ + C, by_), (bx_ + C, by_ + C), (bx_, by_ + C)]
                for a_, b_, m_ in cols[ci_][cj_]:
                    if b_ <= zlo or a_ >= zhi:
                        continue
                    if mz0_ is not None and (b_ <= mz0_ or a_ >= mz1_):
                        continue
                    if m_ not in stair_mount_mats:
                        continue
                    if is_stair and _is_own_stair_span(stair_comp[idx], ci_, cj_, a_, b_, m_):
                        continue
                    is_pcell = False
                    for p2_idx, (P2, p2z0, p2z1, p2k) in enumerate(prisms):
                        if m_ == p2k and p2z0 <= a_ and p2z1 >= b_:
                            px0, py0, px1, py1, _, _ = meta[p2_idx]
                            if (bx_ >= px0 - 1e-6 and bx_ + C <= px1 + 1e-6
                                    and by_ >= py0 - 1e-6 and by_ + C <= py1 + 1e-6):
                                if all(poly_pt_dist(P2, u, v) <= 1e-6 for u, v in box_):
                                    is_pcell = True
                                    break
                    if is_pcell:
                        continue
                    return (m_ or 'wall', box_, a_, b_)
                return None

            def _stair_edge_mounted(enx_, eny_, mcells_, mz0_, mz1_):
                nx_i, ny_i = int(round(enx_)), int(round(eny_))
                axial = abs(nx_i) + abs(ny_i) == 1 and abs(enx_ - nx_i) < 1e-4 and abs(eny_ - ny_i) < 1e-4
                for mi_, mj_ in mcells_:
                    if not any(
                        m_ in stair_mount_mats
                        and not _is_own_stair_span(stair_comp[idx], mi_, mj_, a_, b_, m_)
                        and b_ > zlo and a_ < zhi and b_ > mz0_ and a_ < mz1_
                        for a_, b_, m_ in cols[mi_][mj_]
                    ):
                        continue
                    # For an axial edge, ignore interior seams inside a backing wall that a sunk
                    # step cuts through (when the cell on the step side of the edge is also wall).
                    if axial and _cell_backing_span(mi_ - nx_i, mj_ - ny_i, mz0_, mz1_) is not None:
                        continue
                    return True
                return False

            def _stair_sunk_planes(m_idx_):
                ckey_ = (m_idx_, stair_comp[idx], zlo, zhi)
                cached_ = stair_sunk_cache.get(ckey_)
                if cached_ is not None:
                    return cached_
                Pm_, mz0_, mz1_, _ = prisms[m_idx_]
                mx0_, my0_, mx1_, my1_, _, _ = meta[m_idx_]
                si0_ = max(0, int((mx0_ - XMIN) // C))
                si1_ = min(NX, int((mx1_ - XMIN) // C) + 1)
                sj0_ = max(0, int((my0_ - YMIN) // C))
                sj1_ = min(NY, int((my1_ - YMIN) // C) + 1)
                found_p = []
                seen_p = set()
                for ci_ in range(si0_, si1_):
                    bx_ = XMIN + ci_ * C
                    for cj_ in range(sj0_, sj1_):
                        by_ = YMIN + cj_ * C
                        bspan = _cell_backing_span(ci_, cj_, mz0_, mz1_)
                        if bspan is None:
                            continue
                        if poly_clip_area(Pm_, bspan[1]) <= 0.5:
                            continue
                        for rnx_, rny_ in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                            if _cell_backing_span(ci_ + rnx_, cj_ + rny_, mz0_, mz1_) is not None:
                                continue
                            fx_ = bx_ + (C if rnx_ > 0 else 0)
                            fy_ = by_ + (C if rny_ > 0 else 0)
                            # Step must protrude into the room past this wall face and be sunk
                            # <= 16u into the wall (not poking out the opposite side of a thin wall).
                            if max((u - fx_) * rnx_ + (v - fy_) * rny_ for u, v in Pm_) <= 1.0:
                                continue
                            if max((u - fx_) * (-rnx_) + (v - fy_) * (-rny_) for u, v in Pm_) > 16.0 + 1e-6:
                                continue
                            key_ = (-rnx_, -rny_, round(fx_ * (-rnx_) + fy_ * (-rny_), 4))
                            if key_ not in seen_p:
                                seen_p.add(key_)
                                found_p.append((fx_, fy_, float(-rnx_), float(-rny_)))
                stair_sunk_cache[ckey_] = found_p
                return found_p

            mounted_planes = []
            active_walls = []
            for m_idx in mount_sources:
                _, mz0, mz1, _ = prisms[m_idx]
                if not is_stair and (mz1 <= zlo or mz0 >= zhi):
                    continue
                if attached_kind:
                    active_walls.append(m_idx)
                for ax, ay, _tx, _ty, _L, enx, eny, mcells in all_edge_mounts.get(m_idx, ()):
                    if is_stair:
                        mounted = _stair_edge_mounted(enx, eny, mcells, mz0, mz1)
                    else:
                        mounted = any(
                            m is None and b > zlo and a < zhi
                            for i, j in mcells
                            for a, b, m in cols[i][j]
                        )
                    if mounted:
                        mounted_planes.append((ax, ay, enx, eny))
            if is_stair:
                mounted_planes.extend(_stair_sunk_planes(idx))

            comp_mounted_planes = {}
            if is_stair and stair_plane_peers:
                for m_idx in stair_plane_peers:
                    _, mz0, mz1, _ = prisms[m_idx]
                    for ax, ay, _tx, _ty, _L, enx, eny, mcells in all_edge_mounts.get(m_idx, ()):
                        if max((u - ax) * enx + (v - ay) * eny for u, v in P) > 2.0 + 1e-6:
                            continue
                        if _stair_edge_mounted(enx, eny, mcells, mz0, mz1):
                            nx_i, ny_i = int(round(enx)), int(round(eny))
                            if abs(nx_i) + abs(ny_i) == 1 and abs(enx - nx_i) < 1e-4 and abs(eny - ny_i) < 1e-4:
                                pval = round(ax * nx_i + ay * ny_i, 4)
                                comp_mounted_planes.setdefault((nx_i, ny_i, pval), (ax, ay))
                    for ax, ay, enx, eny in _stair_sunk_planes(m_idx):
                        if max((u - ax) * enx + (v - ay) * eny for u, v in P) > 2.0 + 1e-6:
                            continue
                        nx_i, ny_i = int(round(enx)), int(round(eny))
                        if abs(nx_i) + abs(ny_i) == 1:
                            pval = round(ax * nx_i + ay * ny_i, 4)
                            comp_mounted_planes.setdefault((nx_i, ny_i, pval), (ax, ay))
            sealing = []
            sealing_mounts = []
            if touched_wall_prisms:
                seen_sealing = set()
                for w_idx in touched_wall_prisms:
                    w_peers = group_members.get(groups[w_idx], [w_idx]) if groups[w_idx] is not None else [w_idx]
                    for p_idx in w_peers:
                        if p_idx not in seen_sealing and prisms[p_idx][2] > zlo and prisms[p_idx][1] < zhi:
                            seen_sealing.add(p_idx)
                            sealing.append(p_idx)
                for w_idx in sealing:
                    for ax, ay, tx, ty, L, enx, eny, mcells in all_edge_mounts.get(w_idx, ()):
                        if max((u - ax) * enx + (v - ay) * eny for u, v in P) > 2.0 + 1e-6:
                            continue
                        spans = []
                        for mi, mj in mcells:
                            if any(m is None and b > zlo and a < zhi for a, b, m in cols[mi][mj]):
                                bx0, by0 = XMIN + mi * C, YMIN + mj * C
                                ts = [
                                    (u - ax) * tx + (v - ay) * ty
                                    for u, v in ((bx0, by0), (bx0 + C, by0), (bx0 + C, by0 + C), (bx0, by0 + C))
                                ]
                                lo, hi = max(0.0, min(ts)), min(L, max(ts))
                                if hi - lo > 1e-3:
                                    spans.append((lo, hi))
                        if spans:
                            sealing_mounts.append((ax, ay, tx, ty, enx, eny, spans))
            solid_cells = {}
            for i in range(i0, i1):
                for j in range(j0, j1):
                    bx, by = XMIN + i * C, YMIN + j * C
                    box = [(bx, by), (bx + C, by), (bx + C, by + C), (bx, by + C)]
                    for a, b, m in cols[i][j]:
                        if b <= zlo or a >= zhi:
                            continue
                        if m in ('diag', 'ceil_slope'):
                            continue
                        # Skip interior stand-in cells wholly inside any prism of matching kind
                        is_prism_cell = False
                        for p2_idx, (P2, p2z0, p2z1, p2k) in enumerate(prisms):
                            if m == p2k and p2z0 <= a and p2z1 >= b:
                                px0, py0, px1, py1, _, _ = meta[p2_idx]
                                if (bx >= px0 - 1e-6 and bx + C <= px1 + 1e-6
                                        and by >= py0 - 1e-6 and by + C <= py1 + 1e-6):
                                    if all(poly_pt_dist(P2, u, v) <= 1e-6 for u, v in box):
                                        is_prism_cell = True
                                        break
                        if is_prism_cell:
                            continue
                        solid_cells[(i, j)] = (m or 'wall', box, a, b)
                        break

            # For grid walls behind another step's mounted plane, merge contiguous front-row
            # backing cells along that plane into wall runs (extended across the staircase bbox so
            # runs match full prism() walls while doorways still split them) and exempt a run
            # (plus contiguous backing cells directly behind it) only when a nearby step touches
            # the run and the stair's other steps fill the gap, or when idx leaves that wall run
            # end-on along a smooth receding physical chain.
            comp_exempt_cells = set()
            if comp_mounted_planes:
                for (nx_i, ny_i, _pval), (ax, ay) in comp_mounted_planes.items():
                    if nx_i:
                        f_idx = int(round((ax - XMIN) / C)) if nx_i > 0 else int(round((ax - C - XMIN) / C))
                        coords = sorted(
                            cj for (ci, cj), (mat, _box, _sa, _sb) in solid_cells.items()
                            if ci == f_idx and mat in backing_mats
                        )
                        c_min, c_max = min(j0, comp_j0), max(j1, comp_j1)
                    else:
                        f_idx = int(round((ay - YMIN) / C)) if ny_i > 0 else int(round((ay - C - YMIN) / C))
                        coords = sorted(
                            ci for (ci, cj), (mat, _box, _sa, _sb) in solid_cells.items()
                            if cj == f_idx and mat in backing_mats
                        )
                        c_min, c_max = min(i0, comp_i0), max(i1, comp_i1)
                    runs = []
                    for c_val in coords:
                        if runs and c_val == runs[-1][1] + 1:
                            runs[-1][1] = c_val
                        else:
                            runs.append([c_val, c_val])
                    for r_lo, r_hi in runs:
                        # Extend contiguous wall run beyond idx's local window up to staircase bbox
                        ext_lo, ext_hi = r_lo, r_hi
                        while ext_lo - 1 >= c_min:
                            ci_e, cj_e = (f_idx, ext_lo - 1) if nx_i else (ext_lo - 1, f_idx)
                            if _cell_backing_span(ci_e, cj_e) is None:
                                break
                            ext_lo -= 1
                        while ext_hi + 1 < c_max:
                            ci_e, cj_e = (f_idx, ext_hi + 1) if nx_i else (ext_hi + 1, f_idx)
                            if _cell_backing_span(ci_e, cj_e) is None:
                                break
                            ext_hi += 1
                        if nx_i:
                            rx0, rx1 = XMIN + f_idx * C, XMIN + (f_idx + 1) * C
                            ry0, ry1 = YMIN + ext_lo * C, YMIN + (ext_hi + 1) * C
                            run_cells = [(f_idx, cj) for cj in range(r_lo, r_hi + 1)]
                            ext_cells = [(f_idx, cj) for cj in range(ext_lo, ext_hi + 1)]
                        else:
                            rx0, rx1 = XMIN + ext_lo * C, XMIN + (ext_hi + 1) * C
                            ry0, ry1 = YMIN + f_idx * C, YMIN + (f_idx + 1) * C
                            run_cells = [(ci, f_idx) for ci in range(r_lo, r_hi + 1)]
                            ext_cells = [(ci, f_idx) for ci in range(ext_lo, ext_hi + 1)]
                        run_rect = [(rx0, ry0), (rx1, ry0), (rx1, ry1), (rx0, ry1)]
                        run_spans = [
                            (solid_cells[rc][2], solid_cells[rc][3]) if rc in solid_cells
                            else _cell_backing_span(rc[0], rc[1])[2:4]
                            for rc in ext_cells
                        ]
                        min_sa = min(sa_ for sa_, _sb in run_spans)
                        max_sb = max(sb_ for _sa, sb_ in run_spans)
                        run_near = [
                            m for m in stair_near_peers
                            if prisms[m][1] < max_sb and prisms[m][2] > min_sa
                        ]
                        exempt_run = (
                            poly_poly_dist(P, run_rect) <= 2.0 + 1e-6
                            or (any(poly_poly_dist(prisms[m][0], run_rect) <= 2.0 + 1e-6 for m in run_near)
                                and _steps_fill_gap_to_poly(P, run_rect, run_near))
                            or _stair_leaves_end_on(idx, run_rect, min_sa, max_sb)
                        )
                        if exempt_run:
                            for rc_i, rc_j in run_cells:
                                ci_b, cj_b = rc_i, rc_j
                                while True:
                                    bcell = solid_cells.get((ci_b, cj_b))
                                    if bcell is None or bcell[0] not in backing_mats:
                                        break
                                    comp_exempt_cells.add((ci_b, cj_b))
                                    ci_b += nx_i
                                    cj_b += ny_i

            # For structural wall prisms (kind=None), allow 'rail' and 'bridge' runs that meet the
            # wall flush (touching directly, running flush along a wall edge mounted by the same
            # connected run, or backed directly into the wall through that run with no air gap).
            flush_attach_exempt = set()
            if attached_kind and active_walls:
                for attach_mat in ('rail', 'bridge'):
                    mat_set = {c for c, (m_, _, _, _) in solid_cells.items() if m_ == attach_mat}
                    if not mat_set:
                        continue
                    visited = set()
                    for seed in mat_set:
                        if seed in visited:
                            continue
                        comp = set()
                        cq = deque([seed])
                        visited.add(seed)
                        while cq:
                            ci_, cj_ = cq.popleft()
                            comp.add((ci_, cj_))
                            for di_, dj_ in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                                nb = (ci_ + di_, cj_ + dj_)
                                if nb in mat_set and nb not in visited:
                                    visited.add(nb)
                                    cq.append(nb)
                        comp_planes = []
                        for m_idx in active_walls:
                            for ax, ay, _tx, _ty, _L, enx, eny, mcells in all_edge_mounts.get(m_idx, ()):
                                if any(mc in comp for mc in mcells):
                                    comp_planes.append((ax, ay, enx, eny))
                        touches_wall = bool(comp_planes) or any(
                            poly_poly_dist(prisms[m_idx][0], solid_cells[c][1]) <= 1e-6
                            for c in comp for m_idx in active_walls
                        )
                        if not touches_wall:
                            continue
                        for c in comp:
                            cbox = solid_cells[c][1]
                            if poly_poly_dist(P, cbox) <= 1e-6:
                                flush_attach_exempt.add(c)
                                continue
                            if comp_planes and any(
                                all((u - ax) * enx + (v - ay) * eny >= -1e-6 for u, v in cbox)
                                and min((u - ax) * enx + (v - ay) * eny for u, v in cbox) <= 1e-6
                                for ax, ay, enx, eny in comp_planes
                            ):
                                flush_attach_exempt.add(c)
                                continue
                            if _seg_filled_by_cells(P, cbox, comp, active_walls):
                                flush_attach_exempt.add(c)

            for cell, (mat, box, _sa, sb) in solid_cells.items():
                if cell in flush_attach_exempt:
                    continue
                if (attached_kind or is_stair) and mat in backing_mats:
                    if ((cell, sb) in stair_exempt_cells
                            and not _gap_runs_under_landing(P, box, sb, f)):
                        continue
                    if (cell, sb) in bridged_cells and _steps_fill_gap_to_poly(P, box, band_bridged_others):
                        continue
                    if mounted_planes and any(
                        all((u - ax) * enx + (v - ay) * eny >= -1e-6 for u, v in box)
                        for ax, ay, enx, eny in mounted_planes
                    ):
                        continue
                    if cell in comp_exempt_cells:
                        continue
                    if sealing and _is_sealed_behind_walls(P, box, sealing, sealing_mounts):
                        continue
                dist = poly_poly_dist(P, box)
                if dist < min_sep - 1e-6:
                    bx0_, by0_ = XMIN + cell[0] * C, YMIN + cell[1] * C
                    if not _floor_near_gap(P, p_bbox, box, (bx0_, by0_, bx0_ + C, by0_ + C), dist, f_cells):
                        continue
                    if best_grid is None or dist < best_grid[0]:
                        best_grid = (dist, f, mat, bx0_, by0_)

        if best_grid is not None:
            dist, f, mat, gx, gy = best_grid
            probs.append(
                f'prism #{idx} ({klabel} @ {cx:.0f},{cy:.0f}) <-> {mat} @ ({gx},{gy}) z={f}: '
                f'dist {dist:.1f} < {min_sep}'
            )
    return probs


# ------------------------------------------------------------------ blind pocket check
def check_pockets(d, reach, neighbours_fn, max_opening=512, jump_step=40, extra_pois=()):
    """Find blind pockets: reachable floor with exactly one way in/out (counting walk, jump,
    drop, teleports, and push pads), holding no item and no spawn, whose geodesic depth from
    the opening exceeds its opening width."""
    if len(reach) < 4:
        return []
    C, XMIN, YMIN = d['C'], d['XMIN'], d['YMIN']
    reach_set = set(reach)

    # Undirected adjacency: any drop, jump, teleport, or push pad OUT or IN is a second route
    adj = {}
    for n in reach_set:
        adj.setdefault(n, set())
        for m in neighbours_fn(n, jump_step):
            if m in reach_set:
                adj[n].add(m)
                adj.setdefault(m, set()).add(n)

    # Points of interest: spawns, team spawns, items (+ optional race route nodes / tele exits)
    pois = set()
    for p in extra_pois:
        if p in reach_set:
            pois.add(p)
    for sp in d.get('spawns', []):
        pi, pj, pz = int((sp[0] - XMIN) // C), int((sp[1] - YMIN) // C), sp[2]
        for di in (-1, 0):
            for dj in (-1, 0):
                if (pi + di, pj + dj, pz) in reach_set:
                    pois.add((pi + di, pj + dj, pz))
    for ts in d.get('team_spawns', []):
        pi, pj, pz = int((ts[0] - XMIN) // C), int((ts[1] - YMIN) // C), ts[2]
        for di in (-1, 0):
            for dj in (-1, 0):
                if (pi + di, pj + dj, pz) in reach_set:
                    pois.add((pi + di, pj + dj, pz))
    for it in d.get('items', []):
        pi, pj, pz = int((it[1] - XMIN) // C), int((it[2] - YMIN) // C), it[3]
        for di in (-1, 0):
            for dj in (-1, 0):
                if (pi + di, pj + dj, pz) in reach_set:
                    pois.add((pi + di, pj + dj, pz))
    for tr in d.get('triggers', []):
        if tr.get('classname') != 'trigger_secret' or 'rect' not in tr:
            continue
        r = tr['rect']
        tz0, tz1 = float(tr['z0']), float(tr['z1'])
        for i, j, z in reach_set:
            cx_ = XMIN + i * C + C / 2.0
            cy_ = YMIN + j * C + C / 2.0
            if (r[0] - C <= cx_ <= r[2] + C and r[1] - C <= cy_ <= r[3] + C
                    and tz0 - HEAD < z < tz1):
                pois.add((i, j, z))
    for mv in d.get('movers', []):
        if mv.get('classname') != 'func_button' or 'rect' not in mv:
            continue
        keys = mv.get('keys') or {}
        if float(keys.get('health', 0) or 0) > 0:
            continue
        bx0, by0, bx1, by1 = (float(v) for v in mv['rect'])
        bz0, bz1 = float(mv['z0']), float(mv['z1'])
        ang = int(round(float(keys.get('angle', 0) or 0))) % 360
        if ang == 0:
            fx0, fy0, fx1, fy1 = bx0 - 32.0, by0 - 8.0, bx0, by1 + 8.0
        elif ang == 180:
            fx0, fy0, fx1, fy1 = bx1, by0 - 8.0, bx1 + 32.0, by1 + 8.0
        elif ang == 90:
            fx0, fy0, fx1, fy1 = bx0 - 8.0, by0 - 32.0, bx1 + 8.0, by0
        elif ang == 270:
            fx0, fy0, fx1, fy1 = bx0 - 8.0, by1, bx1 + 8.0, by1 + 32.0
        else:
            fx0, fy0, fx1, fy1 = bx0 - 24.0, by0 - 24.0, bx1 + 24.0, by1 + 24.0
        for i, j, z in reach_set:
            cx_ = XMIN + i * C + C / 2.0
            cy_ = YMIN + j * C + C / 2.0
            if fx0 <= cx_ <= fx1 and fy0 <= cy_ <= fy1 and bz0 - HEAD <= z <= bz1:
                pois.add((i, j, z))

    by_z = {}
    for i, j, z in reach_set:
        by_z.setdefault(z, set()).add((i, j))

    def find_strips(axis):
        strips = []
        for z, pts in by_z.items():
            by_pos = {}
            for i, j in pts:
                by_pos.setdefault(i if axis == 'x' else j, []).append(j if axis == 'x' else i)
            runs = {}
            for pos, coords in sorted(by_pos.items()):
                coords.sort()
                s = e = coords[0]
                for v in coords[1:]:
                    if v == e + 1:
                        e = v
                    else:
                        runs.setdefault((s, e), []).append(pos)
                        s = e = v
                runs.setdefault((s, e), []).append(pos)
            for (lo, hi), plist in runs.items():
                if (hi - lo + 1) * C > max_opening:
                    continue
                plist.sort()
                cur = [plist[0]]
                for p in plist[1:]:
                    if p == cur[-1] + 1:
                        cur.append(p)
                    else:
                        strips.append((axis, z, lo, hi, cur))
                        cur = [p]
                strips.append((axis, z, lo, hi, cur))
        return strips

    def make_slice(axis, z, lo, hi, pos):
        if axis == 'x':
            return [(pos, j, z) for j in range(lo, hi + 1)]
        return [(i, pos, z) for i in range(lo, hi + 1)]

    def test_cut(cut_cells):
        cut_set = set(cut_cells)
        nbs = set()
        for c in cut_cells:
            for m in adj[c]:
                if m not in cut_set:
                    nbs.add(m)
        if len(nbs) < 2:
            return None
        seeds, seen_nb = [], set()
        for u in nbs:
            if u in seen_nb:
                continue
            comp, st = [], [u]
            seen_nb.add(u)
            while st:
                x = st.pop()
                comp.append(x)
                for y in adj[x]:
                    if y in nbs and y not in seen_nb:
                        seen_nb.add(y)
                        st.append(y)
            seeds.append(comp)
        if len(seeds) < 2:
            return None
        queues = [deque(s) for s in seeds]
        owner = {}
        comps = [set(s) for s in seeds]
        for idx, s in enumerate(seeds):
            for x in s:
                owner[x] = idx
        alive = set(range(len(seeds)))
        parent = list(range(len(seeds)))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        finished = []
        while len(alive) > 1:
            for idx in list(alive):
                if idx not in alive:
                    continue
                if not queues[idx]:
                    alive.discard(idx)
                    finished.append(idx)
                    if len(alive) <= 1:
                        break
                    continue
                u = queues[idx].popleft()
                ru = find(idx)
                for v in adj[u]:
                    if v in cut_set:
                        continue
                    ov = owner.get(v)
                    if ov is None:
                        owner[v] = ru
                        comps[ru].add(v)
                        queues[ru].append(v)
                    else:
                        rv = find(ov)
                        if rv != ru:
                            if len(comps[ru]) < len(comps[rv]):
                                ru, rv = rv, ru
                            parent[rv] = ru
                            comps[ru] |= comps[rv]
                            queues[ru].extend(queues[rv])
                            queues[rv].clear()
                            alive.discard(rv)
                            if len(alive) <= 1:
                                break
                if len(alive) <= 1:
                    break
        out = []
        for idx in finished:
            r = find(idx)
            if r not in alive and len(comps[r]) < len(reach_set) // 2:
                out.append(comps[r])
        return out if out else None

    def pocket_depth(sl, comp):
        dist = {c: 0 for c in sl}
        dq = deque(sl)
        maxd = 0
        while dq:
            u = dq.popleft()
            for v in adj[u]:
                if v in comp and v not in dist:
                    dist[v] = dist[u] + 1
                    if dist[v] > maxd:
                        maxd = dist[v]
                    dq.append(v)
        return maxd * C

    pockets = []
    for axis, z, lo, hi, plist in find_strips('x') + find_strips('y'):
        w = (hi - lo + 1) * C
        mid = plist[len(plist) // 2]
        if not test_cut(make_slice(axis, z, lo, hi, mid)):
            continue
        # Strip disconnects a branch: sweep positions along it to find maximal empty pocket
        for pos in plist:
            sl = make_slice(axis, z, lo, hi, pos)
            r2 = test_cut(sl)
            if not r2:
                continue
            for comp in r2:
                if comp & pois:
                    continue
                depth = pocket_depth(sl, comp)
                if depth > w:
                    pockets.append((depth, w, comp))

    # Keep maximal non-overlapping pockets
    pockets.sort(key=lambda x: (len(x[2]), x[0]), reverse=True)
    kept, used = [], set()
    for depth, w, comp in pockets:
        if len(comp & used) > len(comp) * 0.25:
            continue
        xs = [XMIN + i * C for i, j, _ in comp]
        ys = [YMIN + j * C for i, j, _ in comp]
        zs = [zz for _, _, zz in comp]
        x0, x1 = min(xs), max(xs) + C
        y0, y1 = min(ys), max(ys) + C
        if min(x1 - x0, y1 - y0) <= 32:
            continue
        kept.append(dict(
            depth=depth, width=w, cells=len(comp),
            x0=x0, x1=x1, y0=y0, y1=y1,
            zlo=min(zs), zhi=max(zs),
        ))
        used |= comp
    return kept


def check_floating_solids(d, mode='arena'):
    """Detect unintended floating structural solid components.

    A structural solid component is flagged when it has an exposed air bottom face (`z0 > BOT`)
    and is neither grounded (resting on `BOT` or on a supported solid below) nor laterally bridged
    to a wall/grounded structure. Checks `mat=None`, pillar parts (`pillar`/`pbase`/`pcap`), and
    slab mats (`bridge`/`canopy`/`overhang`/`perch`) in arena/SP modes — anchored/wall-bridged
    slabs already pass via Pass 1 support BFS, while completely unanchored mid-air blocks are
    flagged. Pass `mode='race'` to exempt slab mats for intentional race void-islands, or author
    intentional mid-air slabs with `mat='float'` to opt out explicitly. Non-load-bearing markers
    (`sky`, `lamp`) do not provide support. Also catches ceiling-merged undercut piers
    (`[z0, TOP, None]` whose exposed bottom hangs in open air below the surrounding ceiling with
    no lateral solid contact). Shallow (< 64u) `mat=None`, `canopy`, and `overhang` drops attached
    flush to a supported solid ceiling above are treated as decorative ceiling coffers rather than
    floating piers. Physical `'lamp'` fixtures remain non-load-bearing in Pass 1/2 and are checked
    separately in Pass 3 to verify every `'lamp'` component sits flush beneath a solid non-sky,
    non-lamp ceiling across its entire top footprint (catching floating, open-sky, and
    oculus-straddling lamp brushes in all modes).
    """
    C, XMIN, YMIN, NX, NY, BOT, TOP = (d[k] for k in ('C', 'XMIN', 'YMIN', 'NX', 'NY', 'BOT', 'TOP'))
    cols = d['cols']
    checked_mats = BASE_STRUCTURAL_MATS if mode == 'race' else STRUCTURAL_MATS

    # Pass 1: 3D gravity + lateral-bridge support BFS over all load-bearing solid intervals.
    # Support propagates upward from BOT (b1 == a2 in same column) and sideways across 4-neighbors
    # (strict vertical overlap a1 < b2 and a2 < b1), never downward from a ceiling above.
    nodes = {}
    intervals = []
    for i in range(NX):
        for j in range(NY):
            lst = []
            for a, b, m in cols[i][j]:
                if m in NON_SUPPORT_MATS:
                    continue
                idx = len(intervals)
                intervals.append((i, j, a, b, m))
                lst.append((a, b, m, idx))
            if lst:
                nodes[(i, j)] = lst

    adj = [[] for _ in range(len(intervals))]
    seeds = []
    for (i, j), lst in nodes.items():
        for p1, (a1, b1, _m1, id1) in enumerate(lst):
            if a1 <= BOT:
                seeds.append(id1)
            for p2, (a2, b2, _m2, id2) in enumerate(lst):
                if p1 != p2 and b1 == a2:
                    adj[id1].append(id2)
        for ni, nj in ((i + 1, j), (i, j + 1)):
            nlst = nodes.get((ni, nj))
            if not nlst:
                continue
            for a1, b1, _m1, id1 in lst:
                for a2, b2, _m2, id2 in nlst:
                    if a1 < b2 and a2 < b1:
                        adj[id1].append(id2)
                        adj[id2].append(id1)

    supported = [False] * len(intervals)
    dq = deque()
    for s in seeds:
        if not supported[s]:
            supported[s] = True
            dq.append(s)
    while dq:
        u = dq.popleft()
        for v in adj[u]:
            if not supported[v]:
                supported[v] = True
                dq.append(v)

    def _mat_label(m):
        return 'None' if m is None else ('pillar' if m in ('pillar', 'pbase', 'pcap') else str(m))

    findings = []

    unsup_struct = {idx for idx, (_i, _j, _a, _b, m) in enumerate(intervals)
                    if not supported[idx] and m in checked_mats}
    seen = set()
    for start in sorted(unsup_struct):
        if start in seen:
            continue
        comp = []
        q = deque([start])
        seen.add(start)
        while q:
            u = q.popleft()
            comp.append(intervals[u])
            ui, uj, ua, ub, _ = intervals[u]
            for va, vb, _vm, v in nodes.get((ui, uj), ()):
                if v in unsup_struct and v not in seen and ua <= vb and va <= ub:
                    seen.add(v)
                    q.append(v)
            for ni, nj in ((ui - 1, uj), (ui + 1, uj), (ui, uj - 1), (ui, uj + 1)):
                for va, vb, _vm, v in nodes.get((ni, nj), ()):
                    if v in unsup_struct and v not in seen and ua < vb and va < ub:
                        seen.add(v)
                        q.append(v)
        exp_bot = any(
            a > BOT and not any(bb == a and bm not in NON_SUPPORT_MATS for _ba, bb, bm in cols[i][j])
            for i, j, a, _b, _m in comp
        )
        if not exp_bot:
            continue
        fp = {(i, j) for i, j, _a, _b, _m in comp}
        z0 = min(a for _i, _j, a, _b, _m in comp)
        z1 = max(b for _i, _j, _a, b, _m in comp)
        mats = sorted({_mat_label(m) for _i, _j, _a, _b, m in comp})
        # Shallow (<64u) mat=None/canopy/overhang drops attached flush across their top to a
        # supported solid ceiling are decorative ceiling coffers, not floating piers (still flag
        # midair/sky-topped slabs and any hanging pillar/bridge/perch regardless of depth).
        if set(mats) <= CEIL_COFFER_MATS and z1 - z0 < MIN_CEIL_HANG_DEPTH:
            col_top = {}
            for i, j, _a, b, _m in comp:
                col_top[(i, j)] = max(col_top.get((i, j), b), b)
            flush_to_ceil = all(
                any(va == top_b and supported[v] for va, _vb, _vm, v in nodes.get((i, j), ()))
                for (i, j), top_b in col_top.items()
            )
            if flush_to_ceil:
                continue
        xs = [XMIN + i * C for i, _j in fp]
        ys = [YMIN + j * C for _i, j in fp]
        findings.append(dict(
            x0=min(xs), y0=min(ys), x1=max(xs) + C, y1=max(ys) + C,
            z0=z0, z1=z1,
            cells=len(fp),
            mats=mats,
        ))

    # Pass 2: Catch ceiling-merged undercut piers ([z0, TOP, None] created when a later carve()
    # undercuts an uncarved [BOT, TOP, None] column in a roofed room). Their upper [z_ceil, TOP]
    # overlaps the room ceiling laterally, so Pass 1 marks them supported; detect them when their
    # exposed bottom hangs in open air with zero lateral solid contact in [z0, z0 + C).
    ceil_hang = {}
    for idx, (i, j, a, b, m) in enumerate(intervals):
        if not supported[idx] or m not in checked_mats or a <= BOT or b < TOP:
            continue
        if any(bb == a and bm not in NON_SUPPORT_MATS for _ba, bb, bm in cols[i][j]):
            continue
        ceil_hang.setdefault(a, {})[(i, j)] = m

    for a, cell_mats in sorted(ceil_hang.items()):
        seen_2d = set()
        for pt in sorted(cell_mats):
            if pt in seen_2d:
                continue
            comp_2d = []
            q = deque([pt])
            seen_2d.add(pt)
            while q:
                u = q.popleft()
                comp_2d.append(u)
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    v = (u[0] + di, u[1] + dj)
                    if v in cell_mats and v not in seen_2d:
                        seen_2d.add(v)
                        q.append(v)
            comp_set = set(comp_2d)
            bridged = False
            ceil_neighbors = []
            for ci, cj in comp_2d:
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ni, nj = ci + di, cj + dj
                    if (ni, nj) in comp_set:
                        continue
                    if not (0 <= ni < NX and 0 <= nj < NY):
                        bridged = True
                        break
                    for ba, bb, bm in cols[ni][nj]:
                        if bm in NON_SUPPORT_MATS:
                            continue
                        if ba < a + C and bb > a:
                            bridged = True
                            break
                        if ba > a and bb >= TOP:
                            ceil_neighbors.append(ba)
                    if bridged:
                        break
                if bridged:
                    break
            if not bridged:
                z1 = max(ceil_neighbors) if ceil_neighbors else TOP
                mats = sorted({_mat_label(cell_mats[p]) for p in comp_2d})
                if set(mats) <= CEIL_COFFER_MATS and z1 - a < MIN_CEIL_HANG_DEPTH:
                    continue
                xs = [XMIN + ci * C for ci, _cj in comp_2d]
                ys = [YMIN + cj * C for _ci, cj in comp_2d]
                findings.append(dict(
                    x0=min(xs), y0=min(ys), x1=max(xs) + C, y1=max(ys) + C,
                    z0=a, z1=z1,
                    cells=len(comp_2d),
                    mats=mats,
                ))

    # Pass 3: Physical 'lamp' ceiling fixtures are non-load-bearing (excluded from Pass 1/2
    # support propagation), so verify separately that every 'lamp' component sits flush
    # beneath a solid non-sky, non-lamp ceiling across its entire top footprint.
    lamp_nodes = {}
    lamp_intervals = []
    for i in range(NX):
        for j in range(NY):
            lst = []
            for a, b, m in cols[i][j]:
                if m != 'lamp':
                    continue
                idx = len(lamp_intervals)
                lamp_intervals.append((i, j, a, b))
                lst.append((a, b, idx))
            if lst:
                lamp_nodes[(i, j)] = lst

    seen_lamp = set()
    for start in range(len(lamp_intervals)):
        if start in seen_lamp:
            continue
        comp = []
        q = deque([start])
        seen_lamp.add(start)
        while q:
            u = q.popleft()
            comp.append(lamp_intervals[u])
            ui, uj, ua, ub = lamp_intervals[u]
            for va, vb, v in lamp_nodes.get((ui, uj), ()):
                if v not in seen_lamp and ua <= vb and va <= ub:
                    seen_lamp.add(v)
                    q.append(v)
            for ni, nj in ((ui - 1, uj), (ui + 1, uj), (ui, uj - 1), (ui, uj + 1)):
                for va, vb, v in lamp_nodes.get((ni, nj), ()):
                    if v not in seen_lamp and ua < vb and va < ub:
                        seen_lamp.add(v)
                        q.append(v)
        col_top = {}
        for i, j, _a, b in comp:
            col_top[(i, j)] = max(col_top.get((i, j), b), b)
        flush_to_ceil = all(
            any(va == top_b and vm not in NON_SUPPORT_MATS for va, _vb, vm in cols[i][j])
            for (i, j), top_b in col_top.items()
        )
        if not flush_to_ceil:
            fp = set(col_top)
            xs = [XMIN + i * C for i, _j in fp]
            ys = [YMIN + j * C for _i, j in fp]
            findings.append(dict(
                x0=min(xs), y0=min(ys), x1=max(xs) + C, y1=max(ys) + C,
                z0=min(a for _i, _j, a, _b in comp),
                z1=max(b for _i, _j, _a, b in comp),
                cells=len(fp),
                mats=['lamp'],
            ))

    findings.sort(key=lambda r: (r['x0'], r['y0'], r['z0'], r['x1'], r['y1'], r['z1']))
    return findings


def check_arch_backing(d):
    """Verify solid non-sky wall/pillar/ceiling backing for exported `trusses` and `buttresses`.

    - Each `buttress` `(r, side, z0, z1, ...)` must have solid non-sky backing immediately behind
      its mounting wall plane on `side` across `r`'s width over `[z0, z1]`, catching buttresses
      and corbels that overlap doorways or rise above parapet walls.
    - Each `truss` `(r, axis, z_bot, z_top, beam_h, knee, ...)` must have solid non-sky wall or
      pillar backing at both span ends along `axis` over `[z_bot - max(0, knee), z_bot + beam_h]`,
      or (when `knee == 0`) continuous solid non-sky ceiling contact directly above `z_top`.
    """
    trusses = d.get('trusses') or []
    buttresses = d.get('buttresses') or []
    if not trusses and not buttresses:
        return []
    cell = d['C']
    xmin, ymin, nx, ny = (d[key] for key in ('XMIN', 'YMIN', 'NX', 'NY'))
    z_bot_map, z_top_map = d['BOT'], d['TOP']
    cols = d['cols']
    air = build_air(cols, nx, ny, z_bot_map, z_top_map)
    findings = []

    def is_solid(rect, lower, upper):
        if lower < z_bot_map - 0.01 or upper > z_top_map + 0.01:
            return False
        gi0 = math.floor((rect[0] - xmin) / cell)
        gi1 = math.ceil((rect[2] - xmin) / cell)
        gj0 = math.floor((rect[1] - ymin) / cell)
        gj1 = math.ceil((rect[3] - ymin) / cell)
        if gi0 >= gi1 or gj0 >= gj1:
            return False
        for gi in range(gi0, gi1):
            for gj in range(gj0, gj1):
                if not (0 <= gi < nx and 0 <= gj < ny):
                    return False
                if any(bottom < upper - 0.01 and top_ > lower + 0.01 for bottom, top_ in air[gi][gj]):
                    return False
                if any(mat in NON_SUPPORT_MATS and bottom < upper - 0.01 and top_ > lower + 0.01
                       for bottom, top_, mat in cols[gi][gj]):
                    return False
        return True

    for idx, entry in enumerate(buttresses):
        rr, side, z0, z1 = entry[:4]
        x0, y0, x1, y1 = rr
        if side == '-x':
            backing_box = (x0 - 1, y0, x0, y1)
        elif side == '+x':
            backing_box = (x1, y0, x1 + 1, y1)
        elif side == '-y':
            backing_box = (x0, y0 - 1, x1, y0)
        elif side == '+y':
            backing_box = (x0, y1, x1, y1 + 1)
        else:
            findings.append(f'buttress #{idx} {tuple(rr)}: unknown side {side!r}')
            continue
        if not is_solid(backing_box, z0, z1):
            findings.append(
                f'buttress #{idx} {tuple(rr)} side={side} z={z0}..{z1}: '
                f'lacks solid non-sky wall backing behind {side} face'
            )

    for idx, entry in enumerate(trusses):
        rr, axis, z_bot, z_top, beam_h, knee = entry[:6]
        x0, y0, x1, y1 = rr
        z_end_lo = z_bot - max(0, knee)
        z_end_hi = z_bot + beam_h
        if axis == 'x':
            lo_box, lo_label = (x0 - 1, y0, x0, y1), '-x'
            hi_box, hi_label = (x1, y0, x1 + 1, y1), '+x'
        elif axis == 'y':
            lo_box, lo_label = (x0, y0 - 1, x1, y0), '-y'
            hi_box, hi_label = (x0, y1, x1, y1 + 1), '+y'
        else:
            findings.append(f'truss #{idx} {tuple(rr)}: unknown axis {axis!r}')
            continue
        lo_ok = is_solid(lo_box, z_end_lo, z_end_hi)
        hi_ok = is_solid(hi_box, z_end_lo, z_end_hi)
        ceil_ok = (knee == 0) and is_solid(rr, z_top, z_top + 1)
        if not (lo_ok and hi_ok) and not ceil_ok:
            missing = [lbl for lbl, ok in ((lo_label, lo_ok), (hi_label, hi_ok)) if not ok]
            ceil_hint = ' or continuous solid non-sky ceiling contact at z_top' if knee == 0 else ''
            findings.append(
                f'truss #{idx} {tuple(rr)} axis={axis} z={z_bot}..{z_top}: '
                f'lacks solid non-sky wall/pillar backing at {", ".join(missing)} end '
                f'(z={z_end_lo}..{z_end_hi}){ceil_hint}'
            )

    return findings


def check_arch_trims(d, game=None):
    """Detect `arch_door(..., trim=True)` ring brushes that protrude above walkable upper floors.

    `ARCH_TRIMS` rings extend `width` (default 10u) above `z_crown` and `depth` (default 4u) out
    from both doorway mouths; when a multi-level gallery or walkway floor sits at `z_spring <= fl
    < z_trim_top` in a mouth footprint, the ring stubs poke through the upper floor.
    """
    arch_trims = d.get('arch_trims') or []
    if not arch_trims:
        return []
    _gname, gspec = resolve_game(d, game=game)
    head_h = int(gspec.standing_height)
    cell = d['C']
    xmin, ymin, nx, ny = (d[key] for key in ('XMIN', 'YMIN', 'NX', 'NY'))
    z_bot_map, z_top_map = d['BOT'], d['TOP']
    cols = d['cols']
    air = build_air(cols, nx, ny, z_bot_map, z_top_map)
    findings = []

    # Keep ring segment geometry in sync with template/_out.py ARCH_TRIMS and
    # template/_core.py:_arch_trim_floor_protrusions().
    for idx, entry in enumerate(arch_trims):
        rr, axis, z_spring, z_crown, segs, depth, width = entry[:7]
        if segs <= 0 or axis not in ('x', 'y'):
            continue
        x0, y0, x1, y1 = rr
        u0, u1 = (x0, x1) if axis == 'x' else (y0, y1)
        v0, v1 = (y0, y1) if axis == 'x' else (x0, x1)
        mid = (u0 + u1) / 2.0
        half = (u1 - u0) / 2.0
        h_arch = z_crown - z_spring
        in_pts = [
            (mid + half * math.cos(math.pi * (1.0 - k / segs)),
             z_spring + h_arch * math.sin(math.pi * (1.0 - k / segs)))
            for k in range(segs + 1)
        ]
        hits = {}  # floor_z -> max protrusion above floor_z
        for va, vb in ((v0 - depth, v0), (v1, v1 + depth)):
            for k in range(segs):
                ua, za = in_pts[k]
                ub, zb = in_pts[k + 1]
                du, dz = ub - ua, zb - za
                L = math.hypot(du, dz)
                if L < 1e-3:
                    continue
                out_u, out_z = -dz / L, du / L
                us = (ua, ub, ua + out_u * width, ub + out_u * width)
                zs = (za, zb, za + out_z * width, zb + out_z * width)
                ulo, uhi = min(us), max(us)
                zhi = max(zs)
                bx0, by0, bx1, by1 = (ulo, va, uhi, vb) if axis == 'x' else (va, ulo, vb, uhi)
                gi0 = max(0, math.floor((bx0 - xmin + 1e-6) / cell))
                gi1 = min(nx, math.ceil((bx1 - xmin - 1e-6) / cell))
                gj0 = max(0, math.floor((by0 - ymin + 1e-6) / cell))
                gj1 = min(ny, math.ceil((by1 - ymin - 1e-6) / cell))
                for gi in range(gi0, gi1):
                    for gj in range(gj0, gj1):
                        for af, ac in air[gi][gj]:
                            if ac - af > head_h and z_spring - 0.01 <= af < zhi - 0.01:
                                if any(b == af and m not in NON_SUPPORT_MATS for _a, b, m in cols[gi][gj]):
                                    prot = zhi - af
                                    if prot > hits.get(af, 0.0):
                                        hits[af] = prot
        if hits:
            desc = ', '.join(f'z={fl:g} (+{p:.1f}u)' for fl, p in sorted(hits.items()))
            findings.append(
                f'arch_trim #{idx} {tuple(rr)} axis={axis} z={z_spring:g}..{z_crown:g}+{width:g}: '
                f'protrudes above walkable floor {desc} (lower arch z1 or use trim=False)'
            )
    return findings


def check_panels(d):
    """Detect `panel()` decals (`decals`) clipped by flat ceilings, sloped/vaulted ceilings, grid
    solids, or prisms, or lacking continuous solid wall backing behind either broad face.

    Skips coarse 16u `'ceil_slope'` and `'diag'` stand-ins in `cols` and tests exact `sloped_ceils`
    planes and `prisms` polygons so panels mounted cleanly under sloped eaves or beside chamfers
    do not false-positive. Pass `freestanding=True` on `panel()` to opt out of wall backing for
    intentional mid-air hanging banners.
    """
    decals = d.get('decals') or []
    if not decals:
        return []
    cell = d['C']
    xmin, ymin, nx, ny = (d[key] for key in ('XMIN', 'YMIN', 'NX', 'NY'))
    z_bot_map, z_top_map = d['BOT'], d['TOP']
    cols = d['cols']
    sloped_ceils = d.get('sloped_ceils') or []
    prisms = d.get('prisms') or []
    findings = []

    def _has_broad_face_backing(axis, face_coord, side_sign, u0, u1, pz0_req, pz1_req):
        if u1 - u0 <= 1e-6 or pz1_req - pz0_req <= 1e-6:
            return False
        n_probe = face_coord + side_sign * 0.25
        u_origin = ymin if axis == 0 else xmin
        cuts = [u0, u1]
        k0 = math.floor((u0 - u_origin + 1e-6) / cell) + 1
        k1 = math.ceil((u1 - u_origin - 1e-6) / cell)
        for k in range(k0, k1):
            cu = u_origin + k * cell
            if u0 + 1e-6 < cu < u1 - 1e-6:
                cuts.append(cu)
        for P, pz0, pz1, _pkind in prisms:
            if pz1 <= pz0_req + 0.01 or pz0 >= pz1_req - 0.01 or len(P) < 3:
                continue
            for p_a, p_b in zip(P, P[1:] + P[:1]):
                na, nb = p_a[axis], p_b[axis]
                ua_e, ub_e = p_a[1 - axis], p_b[1 - axis]
                if (na - n_probe) * (nb - n_probe) <= 1e-12:
                    dn = nb - na
                    if abs(dn) > 1e-9:
                        t = (n_probe - na) / dn
                        if -1e-6 <= t <= 1.0 + 1e-6:
                            u_hit = ua_e + t * (ub_e - ua_e)
                            if u0 + 1e-6 < u_hit < u1 - 1e-6:
                                cuts.append(u_hit)
                    elif abs(na - n_probe) <= 1e-6:
                        for u_hit in (ua_e, ub_e):
                            if u0 + 1e-6 < u_hit < u1 - 1e-6:
                                cuts.append(u_hit)
        for sc in sloped_ceils:
            sr = sc[0]
            s_n0, s_n1 = (sr[0], sr[2]) if axis == 0 else (sr[1], sr[3])
            if not (s_n0 - 1e-6 <= n_probe <= s_n1 + 1e-6):
                continue
            s_u0, s_u1 = (sr[1], sr[3]) if axis == 0 else (sr[0], sr[2])
            for u_hit in (s_u0, s_u1):
                if u0 + 1e-6 < u_hit < u1 - 1e-6:
                    cuts.append(u_hit)
        cuts.sort()
        uniq = [cuts[0]]
        for c in cuts[1:]:
            if c - uniq[-1] > 1e-5:
                uniq.append(c)
        for ua, ub in zip(uniq, uniq[1:]):
            if ub - ua <= 1e-5:
                continue
            um = (ua + ub) / 2.0
            px, py = (n_probe, um) if axis == 0 else (um, n_probe)
            spans = []
            gi = math.floor((px - xmin) / cell)
            gj = math.floor((py - ymin) / cell)
            if 0 <= gi < nx and 0 <= gj < ny:
                for a, b, m in cols[gi][gj]:
                    if m in NON_SUPPORT_MATS or m in ('ceil_slope', 'diag'):
                        continue
                    if a < pz1_req - 0.01 and b > pz0_req + 0.01:
                        spans.append((max(pz0_req, float(a)), min(pz1_req, float(b))))
            for P, pz0, pz1, _pkind in prisms:
                if pz1 <= pz0_req + 0.01 or pz0 >= pz1_req - 0.01:
                    continue
                if poly_pt_dist(P, px, py) <= 1e-6:
                    spans.append((max(pz0_req, float(pz0)), min(pz1_req, float(pz1))))
            for sc in sloped_ceils:
                sr, s_axis, s_sg, s_zlo, s_zhi, s_topz = sc[:6]
                if not (sr[0] - 1e-6 <= px <= sr[2] + 1e-6 and sr[1] - 1e-6 <= py <= sr[3] + 1e-6):
                    continue
                su0, su1 = (sr[0], sr[2]) if s_axis == 'x' else (sr[1], sr[3])
                u_pos = px if s_axis == 'x' else py
                run = su1 - su0
                if run <= 1e-6:
                    continue
                z_sl = (
                    s_zlo + (s_zhi - s_zlo) * (u_pos - su0) / run
                    if s_sg > 0
                    else s_zlo + (s_zhi - s_zlo) * (su1 - u_pos) / run
                )
                if z_sl < pz1_req - 0.01 and s_topz > pz0_req + 0.01:
                    spans.append((max(pz0_req, float(z_sl)), min(pz1_req, float(s_topz))))
            if not spans:
                return False
            spans.sort()
            cur_a, cur_b = spans[0]
            if cur_a > pz0_req + 0.01:
                return False
            for sa, sb in spans[1:]:
                if sa > cur_b + 0.01:
                    return False
                if sb > cur_b:
                    cur_b = sb
            if cur_b < pz1_req - 0.01:
                return False
        return True

    for idx, dc in enumerate(decals):
        x0, y0, z0, x1, y1, z1, tex = dc[:7]
        freestanding = bool(dc[8]) if len(dc) > 8 else False
        x0, x1 = (float(min(x0, x1)), float(max(x0, x1)))
        y0, y1 = (float(min(y0, y1)), float(max(y0, y1)))
        z0, z1 = (float(min(z0, z1)), float(max(z0, z1)))
        reasons = []

        if z0 < z_bot_map - 0.01 or z1 > z_top_map + 0.01:
            reasons.append('extends outside vertical map bounds')
        gi0 = math.floor((x0 - xmin + 1e-6) / cell)
        gi1 = math.ceil((x1 - xmin - 1e-6) / cell)
        gj0 = math.floor((y0 - ymin + 1e-6) / cell)
        gj1 = math.ceil((y1 - ymin - 1e-6) / cell)
        oob = False
        clip_mats = set()
        for gi in range(gi0, gi1):
            for gj in range(gj0, gj1):
                if not (0 <= gi < nx and 0 <= gj < ny):
                    oob = True
                    continue
                for a, b, m in cols[gi][gj]:
                    if m in ('ceil_slope', 'diag'):
                        continue
                    if a < z1 - 0.01 and b > z0 + 0.01:
                        clip_mats.add('solid' if m is None else str(m))
        if oob:
            reasons.append('extends outside map bounds')
        if clip_mats:
            reasons.append(f'intersects grid solid ({", ".join(sorted(clip_mats))})')

        slope_z_min = None
        for sc in sloped_ceils:
            sr, s_axis, s_sg, s_zlo, s_zhi, s_topz = sc[:6]
            ov_x0, ov_x1 = max(x0, sr[0]), min(x1, sr[2])
            ov_y0, ov_y1 = max(y0, sr[1]), min(y1, sr[3])
            if ov_x0 >= ov_x1 - 1e-6 or ov_y0 >= ov_y1 - 1e-6:
                continue
            su0, su1 = (sr[0], sr[2]) if s_axis == 'x' else (sr[1], sr[3])
            ov_u0, ov_u1 = (ov_x0, ov_x1) if s_axis == 'x' else (ov_y0, ov_y1)
            run = su1 - su0
            if run <= 1e-6:
                continue
            if s_sg > 0:
                z_min = s_zlo + (s_zhi - s_zlo) * (ov_u0 - su0) / run
            else:
                z_min = s_zlo + (s_zhi - s_zlo) * (su1 - ov_u1) / run
            if s_topz > z0 + 0.01 and z_min < z1 - 0.01:
                if slope_z_min is None or z_min < slope_z_min:
                    slope_z_min = z_min
        if slope_z_min is not None:
            reasons.append(f'clipped by sloped ceiling (min ceil z={slope_z_min:g} < z1={z1:g})')

        decal_box = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        for pidx, (P, pz0, pz1, pkind) in enumerate(prisms):
            if pz1 <= z0 + 0.01 or pz0 >= z1 - 0.01:
                continue
            if poly_clip_area(decal_box, P) > 1e-6:
                reasons.append(f'clips prism #{pidx} ({pkind or "wall"}, z={pz0:g}..{pz1:g})')
                break

        if not freestanding and not oob:
            if x1 - x0 <= y1 - y0:
                backed = (
                    _has_broad_face_backing(0, x0, -1, y0, y1, z0, z1)
                    or _has_broad_face_backing(0, x1, 1, y0, y1, z0, z1)
                )
            else:
                backed = (
                    _has_broad_face_backing(1, y0, -1, x0, x1, z0, z1)
                    or _has_broad_face_backing(1, y1, 1, x0, x1, z0, z1)
                )
            if not backed:
                reasons.append(
                    'lacks continuous solid wall backing behind either broad face '
                    '(add backing wall or pass freestanding=True)'
                )

        if reasons:
            findings.append(
                f'panel #{idx} {tex!r} ({x0:g},{y0:g},{z0:g})..({x1:g},{y1:g},{z1:g}): '
                + '; '.join(reasons)
            )
    return findings


def check_liquids(d, game=None):
    """Detect uncontained `liquid()` vertical faces bordering open air.

    For each valid liquid volume `(rect, z0, z1, tex)` in `liquids`, inspects all 4 vertical
    edges across `[z0, z1]`. Any edge segment where the liquid interior is not buried in solid
    and the immediately adjacent exterior contains open air (neither grid solid, prism, sloped
    ceiling, nor another liquid of the same kind covering that Z band) is reported so freestanding
    "aquarium walls" are caught before playtesting. Opt out intentional waterfalls via
    `liquid(..., open_sides=...)` or `liquid(..., waterfall=True)` (`liquid_meta`).
    """
    raw_liquids = d.get('liquids') or []
    if not raw_liquids:
        return []
    gname, _gspec = resolve_game(d, game=game)
    cell = d['C']
    xmin, ymin, nx, ny = (d[key] for key in ('XMIN', 'YMIN', 'NX', 'NY'))
    cols = d['cols']
    sloped_ceils = d.get('sloped_ceils') or []
    prisms = d.get('prisms') or []
    liq_contents_map = d.get('liquid_contents') if isinstance(d.get('liquid_contents'), dict) else {}
    liq_meta_map = d.get('liquid_meta') if isinstance(d.get('liquid_meta'), dict) else {}

    parsed = []
    for idx, entry in enumerate(raw_liquids):
        r, lz0, lz1, tex = entry[:4]
        lz0_f, lz1_f = float(lz0), float(lz1)
        if lz1_f <= lz0_f:
            continue
        raw_contents = entry[4] if len(entry) > 4 else liq_contents_map.get(tex)
        kind = liquid_kind(tex, game=gname, contents=raw_contents)
        if kind is None:
            continue
        x0, x1 = float(min(r[0], r[2])), float(max(r[0], r[2]))
        y0, y1 = float(min(r[1], r[3])), float(max(r[1], r[3]))
        if x1 <= x0 + 1e-6 or y1 <= y0 + 1e-6:
            continue
        lmeta = liq_meta_map.get(str(idx)) or liq_meta_map.get(idx) or {}
        parsed.append((idx, (x0, y0, x1, y1), lz0_f, lz1_f, tex, kind, lmeta))
    if not parsed:
        return []

    def _sub_intervals(base, subs):
        cur = list(base)
        for sa, sb in subs:
            if sb <= sa + 0.01:
                continue
            nxt = []
            for ba, bb in cur:
                if sb <= ba + 0.01 or sa >= bb - 0.01:
                    nxt.append((ba, bb))
                else:
                    if sa > ba + 0.01:
                        nxt.append((ba, sa))
                    if sb < bb - 0.01:
                        nxt.append((sb, bb))
            cur = nxt
            if not cur:
                break
        return cur

    def _solid_spans(px, py, z0, z1):
        gi = math.floor((px - xmin) / cell)
        gj = math.floor((py - ymin) / cell)
        if not (0 <= gi < nx and 0 <= gj < ny):
            return [(z0, z1)]
        spans = []
        for a, b, m in cols[gi][gj]:
            if m in ('ceil_slope', 'diag', 'lamp'):
                continue
            if a < z1 - 0.01 and b > z0 + 0.01:
                spans.append((max(z0, float(a)), min(z1, float(b))))
        for P, pz0, pz1, _pkind in prisms:
            if pz1 <= z0 + 0.01 or pz0 >= z1 - 0.01:
                continue
            if poly_pt_dist(P, px, py) <= 1e-6:
                spans.append((max(z0, float(pz0)), min(z1, float(pz1))))
        for sc in sloped_ceils:
            sr, s_axis, s_sg, s_zlo, s_zhi, s_topz = sc[:6]
            if not (sr[0] - 1e-6 <= px <= sr[2] + 1e-6 and sr[1] - 1e-6 <= py <= sr[3] + 1e-6):
                continue
            su0, su1 = (sr[0], sr[2]) if s_axis == 'x' else (sr[1], sr[3])
            u_pos = px if s_axis == 'x' else py
            run = su1 - su0
            if run <= 1e-6:
                continue
            z_sl = (
                s_zlo + (s_zhi - s_zlo) * (u_pos - su0) / run
                if s_sg > 0
                else s_zlo + (s_zhi - s_zlo) * (su1 - u_pos) / run
            )
            if z_sl < z1 - 0.01 and s_topz > z0 + 0.01:
                spans.append((max(z0, float(z_sl)), min(z1, float(s_topz))))
        return spans

    def _same_liquid_spans(px, py, z0, z1, kind, skip_idx):
        spans = []
        for oidx, (ox0, oy0, ox1, oy1), olz0, olz1, _otex, okind, _ometa in parsed:
            if oidx == skip_idx or okind != kind:
                continue
            if (ox0 - 1e-6 <= px <= ox1 + 1e-6 and oy0 - 1e-6 <= py <= oy1 + 1e-6
                    and olz0 < z1 - 0.01 and olz1 > z0 + 0.01):
                spans.append((max(z0, olz0), min(z1, olz1)))
        return spans

    findings = []
    for idx, (x0, y0, x1, y1), lz0, lz1, tex, kind, lmeta in parsed:
        if lmeta.get('waterfall'):
            continue
        allowed_open = set(lmeta.get('open_sides') or ())
        edges = (
            ('-x', 0, x0, -1, y0, y1),
            ('+x', 0, x1, 1, y0, y1),
            ('-y', 1, y0, -1, x0, x1),
            ('+y', 1, y1, 1, x0, x1),
        )
        for side_name, axis, edge_coord, out_sign, u0, u1 in edges:
            if side_name in allowed_open or u1 - u0 <= 1e-6:
                continue
            in_n = edge_coord - out_sign * 0.25
            out_n = edge_coord + out_sign * 0.25
            u_origin = ymin if axis == 0 else xmin
            cuts = [u0, u1]
            k0 = math.floor((u0 - u_origin + 1e-6) / cell) + 1
            k1 = math.ceil((u1 - u_origin - 1e-6) / cell)
            for k in range(k0, k1):
                cu = u_origin + k * cell
                if u0 + 1e-6 < cu < u1 - 1e-6:
                    cuts.append(cu)
            for oidx, (ox0, oy0, ox1, oy1), olz0, olz1, _otex, okind, _ometa in parsed:
                if oidx == idx or okind != kind or olz1 <= lz0 + 0.01 or olz0 >= lz1 - 0.01:
                    continue
                on0, on1 = (ox0, ox1) if axis == 0 else (oy0, oy1)
                if not (on0 - 1e-6 <= out_n <= on1 + 1e-6):
                    continue
                ou0, ou1 = (oy0, oy1) if axis == 0 else (ox0, ox1)
                for cu in (ou0, ou1):
                    if u0 + 1e-6 < cu < u1 - 1e-6:
                        cuts.append(cu)
            for P, pz0, pz1, _pkind in prisms:
                if pz1 <= lz0 + 0.01 or pz0 >= lz1 - 0.01 or len(P) < 3:
                    continue
                for n_line in (in_n, out_n):
                    for p_a, p_b in zip(P, P[1:] + P[:1]):
                        na, nb = p_a[axis], p_b[axis]
                        ua_e, ub_e = p_a[1 - axis], p_b[1 - axis]
                        if (na - n_line) * (nb - n_line) <= 1e-12:
                            dn = nb - na
                            if abs(dn) > 1e-9:
                                t = (n_line - na) / dn
                                if -1e-6 <= t <= 1.0 + 1e-6:
                                    u_hit = ua_e + t * (ub_e - ua_e)
                                    if u0 + 1e-6 < u_hit < u1 - 1e-6:
                                        cuts.append(u_hit)
                            elif abs(na - n_line) <= 1e-6:
                                for u_hit in (ua_e, ub_e):
                                    if u0 + 1e-6 < u_hit < u1 - 1e-6:
                                        cuts.append(u_hit)
            cuts.sort()
            uniq = [cuts[0]]
            for c in cuts[1:]:
                if c - uniq[-1] > 1e-5:
                    uniq.append(c)

            runs = []
            for ua, ub in zip(uniq, uniq[1:]):
                if ub - ua <= 1e-5:
                    continue
                um = (ua + ub) / 2.0
                in_x, in_y = (in_n, um) if axis == 0 else (um, in_n)
                out_x, out_y = (out_n, um) if axis == 0 else (um, out_n)
                active = _sub_intervals([(lz0, lz1)], _solid_spans(in_x, in_y, lz0, lz1))
                if not active:
                    continue
                contained = (
                    _solid_spans(out_x, out_y, lz0, lz1)
                    + _same_liquid_spans(out_x, out_y, lz0, lz1, kind, idx)
                )
                exposed = _sub_intervals(active, contained)
                if not exposed:
                    continue
                ez0 = min(a for a, _ in exposed)
                ez1 = max(b for _, b in exposed)
                if runs and ua <= runs[-1][1] + 1e-4:
                    prev = runs[-1]
                    runs[-1] = (prev[0], ub, min(prev[2], ez0), max(prev[3], ez1))
                else:
                    runs.append((ua, ub, ez0, ez1))
            axis_lbl = 'x' if axis == 0 else 'y'
            span_lbl = 'y' if axis == 0 else 'x'
            for ru0, ru1, rez0, rez1 in runs:
                findings.append(
                    f'liquid #{idx} {tex!r} ({kind}) uncontained {side_name} face at '
                    f'{axis_lbl}={edge_coord:g}, {span_lbl} {ru0:g}..{ru1:g}, '
                    f'z {rez0:g}..{rez1:g} borders open air '
                    f'(extend liquid() wall-to-wall into solid, or pass open_sides=({side_name!r},) / waterfall=True)'
                )
    return findings


def check_sky_curtains(d):
    """Detect vertical `sky` ceiling steps bordering taller adjacent air without a solid lintel lip.

    In Quake/ezQuake, a `sky=True` carve marks the entire `[z1, TOP]` ceiling segment with
    `mat='sky'`, so any vertical side face exposed to a taller adjacent room (`z1_adj > z1`)
    becomes a `CONTENTS_SKY` drop-curtain that writes to the depth buffer and occludes ceilings
    and upper walls behind it. Legitimate perimeter skybox walls sitting on top of solid
    parapets (no air beneath the sky segment) facing a sky-topped courtyard are allowed.
    """
    C, XMIN, YMIN, NX, NY, BOT, TOP = (d[k] for k in ('C', 'XMIN', 'YMIN', 'NX', 'NY', 'BOT', 'TOP'))
    cols = d['cols']
    air = build_air(cols, NX, NY, BOT, TOP)
    edges = {}
    for i in range(NX):
        for j in range(NY):
            sky_segs = [(a, b) for a, b, m in cols[i][j] if m == 'sky']
            if not sky_segs:
                continue
            for a, b in sky_segs:
                air_under = any(ac == a for _, ac in air[i][j])
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ni, nj = i + di, j + dj
                    if not (0 <= ni < NX and 0 <= nj < NY):
                        continue
                    for af, ac in air[ni][nj]:
                        if af < b and ac > a:
                            n_sky = any(sa == ac and sm == 'sky' for sa, _sb, sm in cols[ni][nj])
                            if not air_under and n_sky:
                                continue
                            z_lo, z_hi = max(a, af), min(b, ac)
                            if di != 0:
                                axis = 'x'
                                plane = XMIN + (i + (1 if di > 0 else 0)) * C
                                facing = '+x' if di > 0 else '-x'
                                span_idx = j
                            else:
                                axis = 'y'
                                plane = YMIN + (j + (1 if dj > 0 else 0)) * C
                                facing = '+y' if dj > 0 else '-y'
                                span_idx = i
                            key = (axis, plane, facing, z_lo, z_hi, ac, n_sky)
                            edges.setdefault(key, set()).add(span_idx)
    findings = []
    for (axis, plane, facing, z_lo, z_hi, ac, n_sky), idx_set in sorted(edges.items()):
        idxs = sorted(idx_set)
        span_axis = 'y' if axis == 'x' else 'x'
        origin = YMIN if axis == 'x' else XMIN
        run_start = run_prev = idxs[0]
        runs = []
        for idx in idxs[1:]:
            if idx == run_prev + 1:
                run_prev = idx
            else:
                runs.append((run_start, run_prev))
                run_start = run_prev = idx
        runs.append((run_start, run_prev))
        for r0, r1 in runs:
            findings.append(dict(
                axis=axis,
                plane=plane,
                facing=facing,
                span_axis=span_axis,
                span0=origin + r0 * C,
                span1=origin + (r1 + 1) * C,
                z0=z_lo,
                z1=z_hi,
                adj_ceil=ac,
                adj_sky=n_sky,
                cells=r1 - r0 + 1,
            ))
    return findings


_BLUE_THEME_RE = re.compile(
    r'^blue(?:$|[_\-\d]|flag|base|keep|room|hall|court|wing|side|tower|deck|gate|yard|spawn|atrium|vault|lobby|entry|bridge)'
)
_RED_THEME_RE = re.compile(
    r'^red(?:$|[_\-\d]|flag|base|keep|room|hall|court|wing|side|tower|deck|gate|yard|spawn|atrium|vault|lobby|entry|bridge)'
)


def _classify_team_theme(th, all_themes_lower, split_twins=()):
    """Return 'blue', 'red', or None for a theme name, avoiding neutral words like 'redoubt' or 'wall_b'.

    Themes listed in `split_twins` (exact `split_halves()` `<theme>`/`<theme>_r` pairs) return None
    here because their half placement (`<theme>` on `x >= 0`, `<theme>_r` on `x < 0`) is validated
    directly by `check_team_symmetry()`.
    """
    if th in split_twins:
        return None
    tl = th.lower()
    if _BLUE_THEME_RE.match(tl) or tl.endswith('_blue'):
        return 'blue'
    if _RED_THEME_RE.match(tl) or tl.endswith('_red'):
        return 'red'
    if tl.startswith('blue') and ('red' + tl[4:]) in all_themes_lower:
        return 'blue'
    if tl.startswith('red') and ('blue' + tl[3:]) in all_themes_lower:
        return 'red'
    return None


def check_team_symmetry(d):
    """Detect cross-team theme leaks across `x = 0` under symmetric layouts (`mirror`/`rotate`).

    Checks both non-door room themes (`d['theme']`) and doorway/multi-storey themes exported in
    `d['room_themes']` (catching `arch_door()` / `carve(..., door=True)` / `tele_recess()` leaks):
    1. Any theme paired in `d['team_pair']` (`TEAM_PAIR`) that leaks onto the opposite half or
       appears alongside its pair on the same half.
    2. Any `split_halves()` `<theme>`/`<theme>_r` twin pair where `<theme>` appears on `x < 0`
       or `<theme>_r` appears on `x >= 0` (e.g. geometry carved after `split_halves()`).
    3. Any unpaired `blue*` theme on the Red half or `red*` theme on the Blue half (avoiding
       neutral suffixes like `wall_b` or words like `redoubt`).
    """
    sym = d.get('sym')
    team_pair = d.get('team_pair') or {}
    team_spawns = d.get('team_spawns') or []
    t1_sides = {'pos' if ts[0] >= 0 else 'neg' for ts in team_spawns if len(ts) >= 5 and ts[4] == 1}
    t2_sides = {'pos' if ts[0] >= 0 else 'neg' for ts in team_spawns if len(ts) >= 5 and ts[4] == 2}
    spawns_split = (len(t1_sides) == 1 and len(t2_sides) == 1 and t1_sides != t2_sides)

    if sym == 'none':
        return []
    if sym not in ('mirror', 'rotate') and not (team_pair or spawns_split):
        return []

    C, XMIN, YMIN, NX, NY = (d[k] for k in ('C', 'XMIN', 'YMIN', 'NX', 'NY'))
    theme_grid = d.get('theme') or []
    room_themes = d.get('room_themes') or []

    # occ[(th, side)] = {'room_boxes': [...], 'door_spans': [...], 'cells': int}
    occ = {}

    def _rec(th, side):
        return occ.setdefault((th, side), {'room_xy': [], 'spans': [], 'cells': 0})

    for i in range(min(NX, len(theme_grid))):
        cx = XMIN + i * C + C / 2
        side = 'pos' if cx >= 0 else 'neg'
        row = theme_grid[i]
        for j in range(min(NY, len(row))):
            th = row[j]
            if th:
                rec = _rec(th, side)
                rec['room_xy'].append((XMIN + i * C, YMIN + j * C))
                rec['cells'] += 1

    for sp in room_themes:
        th = sp.get('th')
        rect = sp.get('rect')
        if not th or not rect:
            continue
        side = 'pos' if (rect[0] + rect[2]) / 2.0 >= 0 else 'neg'
        rec = _rec(th, side)
        rec['spans'].append(sp)
        rec['cells'] += int(sp.get('cells', 1))

    if not occ:
        return []

    def count(th, side):
        return occ.get((th, side), {}).get('cells', 0)

    def half_label(side):
        return 'x >= 0' if side == 'pos' else 'x < 0'

    def describe(th, side):
        rec = occ[(th, side)]
        xs, ys = [], []
        for x, y in rec['room_xy']:
            xs.extend((x, x + C))
            ys.extend((y, y + C))
        has_door = False
        for sp in rec['spans']:
            r = sp['rect']
            xs.extend((r[0], r[2]))
            ys.extend((r[1], r[3]))
            if sp.get('door'):
                has_door = True
        kind = 'doorway ' if (has_door and not rec['room_xy']) else ('room/doorway ' if has_door else '')
        return f"{kind}x {min(xs)}..{max(xs)}, y {min(ys)}..{max(ys)} ({rec['cells']} cells)"

    findings = []
    reported = set()

    # 1. Explicit team_pair checks
    seen_pairs = set()
    for a, b in sorted(team_pair.items()):
        if not a or not b or a == b:
            continue
        pair_key = tuple(sorted((a, b)))
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)
        a_pos, a_neg = count(a, 'pos'), count(a, 'neg')
        b_pos, b_neg = count(b, 'pos'), count(b, 'neg')
        for th_cur, th_other, c_pos, c_neg, o_pos, o_neg in (
            (a, b, a_pos, a_neg, b_pos, b_neg),
            (b, a, b_pos, b_neg, a_pos, a_neg),
        ):
            if c_pos > 0 and c_neg > 0:
                if o_neg > o_pos:
                    leak = 'neg'
                elif o_pos > o_neg:
                    leak = 'pos'
                else:
                    leak = 'neg' if c_pos >= c_neg else 'pos'
                reported.add((th_cur, leak))
                findings.append(
                    f"theme '{th_cur}' (paired with '{th_other}') leaked onto {half_label(leak)} half "
                    f"at {describe(th_cur, leak)}"
                )
        if (a_pos > 0 and a_neg == 0 and b_pos > 0 and b_neg == 0) or (
            a_neg > 0 and a_pos == 0 and b_neg > 0 and b_pos == 0
        ):
            same = 'pos' if a_pos > 0 else 'neg'
            reported.add((a, same))
            reported.add((b, same))
            findings.append(
                f"paired themes '{a}' and '{b}' both appear exclusively on {half_label(same)} half "
                f"({describe(a, same)}; {describe(b, same)})"
            )

    all_themes = sorted({th for th, _side in occ})
    all_themes_set = set(all_themes)
    split_twins = set()

    # 2. split_halves() twin checks: split_halves() keeps `th` on x >= 0 and renames x < 0
    #    cells to `th + '_r'`, so the opposite half means a carve/doorway after split_halves()
    #    or a misplaced hand-authored *_r theme.
    for th in all_themes:
        twin = th + '_r'
        if twin not in all_themes_set:
            continue
        split_twins.update((th, twin))
        if tuple(sorted((th, twin))) in seen_pairs:
            continue
        if count(th, 'neg') > 0 and (th, 'neg') not in reported:
            reported.add((th, 'neg'))
            findings.append(
                f"split_halves theme '{th}' (twin '{twin}') on x < 0 half at {describe(th, 'neg')}"
            )
        if count(twin, 'pos') > 0 and (twin, 'pos') not in reported:
            reported.add((twin, 'pos'))
            findings.append(
                f"split_halves theme '{twin}' (twin '{th}') on x >= 0 half at {describe(twin, 'pos')}"
            )

    # 3. blue* / red* convention checks
    all_themes_lower = {th.lower() for th in all_themes}
    colors = {th: _classify_team_theme(th, all_themes_lower, split_twins) for th in all_themes}
    blue_themes = [th for th, col in colors.items() if col == 'blue']
    red_themes = [th for th, col in colors.items() if col == 'red']

    if blue_themes or red_themes:
        if spawns_split:
            blue_half = next(iter(t2_sides))
            red_half = next(iter(t1_sides))
        elif blue_themes and red_themes:
            b_pos_tot = sum(count(th, 'pos') for th in blue_themes)
            b_neg_tot = sum(count(th, 'neg') for th in blue_themes)
            r_pos_tot = sum(count(th, 'pos') for th in red_themes)
            r_neg_tot = sum(count(th, 'neg') for th in red_themes)
            if b_pos_tot + r_neg_tot >= b_neg_tot + r_pos_tot:
                blue_half, red_half = 'pos', 'neg'
            else:
                blue_half, red_half = 'neg', 'pos'
        else:
            blue_half = red_half = None

        if blue_half is not None and red_half is not None:
            for th in blue_themes:
                if count(th, red_half) > 0 and (th, red_half) not in reported:
                    reported.add((th, red_half))
                    findings.append(
                        f"blue theme '{th}' on red half ({half_label(red_half)}) at {describe(th, red_half)}"
                    )
            for th in red_themes:
                if count(th, blue_half) > 0 and (th, blue_half) not in reported:
                    reported.add((th, blue_half))
                    findings.append(
                        f"red theme '{th}' on blue half ({half_label(blue_half)}) at {describe(th, blue_half)}"
                    )
        else:
            for th in blue_themes + red_themes:
                c_pos, c_neg = count(th, 'pos'), count(th, 'neg')
                if c_pos > 0 and c_neg > 0:
                    leak = 'neg' if c_pos >= c_neg else 'pos'
                    if (th, leak) not in reported:
                        reported.add((th, leak))
                        findings.append(
                            f"{colors[th]} theme '{th}' appears on both halves (leaked onto "
                            f"{half_label(leak)} at {describe(th, leak)})"
                        )

    return findings


def check_vertical_openings(d, AIR, reach, water_nodes, *, game=None,
                            min_height=DECEPTIVE_VOPEN_MIN, min_span=DECEPTIVE_VOPEN_MIN_SPAN):
    """Detect wide (>= min_span) sub-hull vertical openings in [min_height, standing_height]
    that look passable in hull 0 but block hull 1 traversal between reachable floor/water zones.

    `check_map()` passes `PLAYER_AIR` (the same clip-adjusted air grid used to compute `reach`)
    so both visual openings and invisible `clip()` brushes that raise a floor or lower a ceiling
    into [min_height, standing_height] are detected as deceptive openings.

    Flags two patterns (skipped for games with crouching, e.g. Quake 2's 28u ducked box):
    - `overhang`: step/ledge/water-lip to ceiling-overhang pinches where adjacent reachable columns
      (or a 16u-inset overhang within the 32u hull footprint) leave [38..56u] vertical clearance
      between the higher floor lip and the lower ceiling soffit.
    - `lintel`: sub-hull passages (`38 <= b - a <= 56`) spanning between reachable floor/water
      zones on opposite sides where at least one side can reach the sill (<= jump or swim-out height).
    """
    gname, gspec = resolve_game(d, game=game)
    if gspec is not None and gspec.ducked_box is not None:
        return []
    if gname == 'q2':
        return []
    if not reach:
        return []

    head_h = int(gspec.standing_height) if gspec is not None else HEAD
    jump_h = int(gspec.jump_height) if gspec is not None else 44
    C, XMIN, YMIN, NX, NY, BOT = (d[k] for k in ('C', 'XMIN', 'YMIN', 'NX', 'NY', 'BOT'))

    reach_by_col = {}
    for i, j, z in reach:
        reach_by_col.setdefault((i, j), []).append(z)

    def _span_at(i, j, z):
        for a, b in AIR[i][j]:
            if a == z:
                return (a, b)
        return None

    # 1. Step-lip-to-ceiling-overhang pinches (0u direct boundary and 16u-inset within 32u hull)
    overhang_edges = {}
    for (i, j), zsA in reach_by_col.items():
        for zA in zsA:
            spanA = _span_at(i, j, zA)
            if spanA is None:
                continue
            aA, bA = spanA
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                i1, j1 = i + di, j + dj
                if not (0 <= i1 < NX and 0 <= j1 < NY):
                    continue
                zs1 = reach_by_col.get((i1, j1))
                if not zs1:
                    continue
                pinched_direct = False
                has_lower_open = False
                for zB in zs1:
                    if zB >= zA:
                        continue
                    spanB = _span_at(i1, j1, zB)
                    if spanB is None:
                        continue
                    _aB, bB = spanB
                    hi = min(bA, bB)
                    h = hi - aA
                    if min_height <= h <= head_h:
                        pinched_direct = True
                        axis = 'x' if di else 'y'
                        plane = (XMIN + (i + (1 if di > 0 else 0)) * C) if di else (YMIN + (j + (1 if dj > 0 else 0)) * C)
                        sidx = j if di else i
                        overhang_edges.setdefault((axis, plane, aA, hi), set()).add(sidx)
                    elif hi > aA + head_h:
                        has_lower_open = True
                # 16u-inset overhang: 32u hull stays at zA across (i1, j1) into (i2, j2)
                if not pinched_direct and has_lower_open:
                    i2, j2 = i + 2 * di, j + 2 * dj
                    if not (0 <= i2 < NX and 0 <= j2 < NY):
                        continue
                    for z2 in reach_by_col.get((i2, j2), ()):
                        if z2 > zA:
                            continue
                        span2 = _span_at(i2, j2, z2)
                        if span2 is None:
                            continue
                        _a2, b2 = span2
                        hi2 = min(bA, b2)
                        h2 = hi2 - aA
                        if min_height <= h2 <= head_h:
                            axis = 'x' if di else 'y'
                            plane = (XMIN + (i1 + (1 if di > 0 else 0)) * C) if di else (YMIN + (j1 + (1 if dj > 0 else 0)) * C)
                            sidx = j if di else i
                            overhang_edges.setdefault((axis, plane, aA, hi2), set()).add(sidx)

    findings = []
    for (axis, plane, lo, hi), idxs in sorted(overhang_edges.items()):
        sidxs = sorted(idxs)
        r0 = rp = sidxs[0]
        runs = []
        for idx in sidxs[1:]:
            if idx == rp + 1:
                rp = idx
            else:
                runs.append((r0, rp))
                r0 = rp = idx
        runs.append((r0, rp))
        orig = YMIN if axis == 'x' else XMIN
        for r0, r1 in runs:
            span_w = (r1 - r0 + 1) * C
            if span_w < min_span:
                continue
            s0, s1 = orig + r0 * C, orig + (r1 + 1) * C
            findings.append(dict(
                kind='overhang',
                axis=axis,
                x0=plane if axis == 'x' else s0,
                x1=plane if axis == 'x' else s1,
                y0=s0 if axis == 'x' else plane,
                y1=s1 if axis == 'x' else plane,
                z0=lo,
                z1=hi,
                clearance=hi - lo,
                span=span_w,
            ))

    # 2. Direct sub-hull lintel / soffit passages (min_height <= b - a <= head_h)
    haz_cols = {}
    for entry in d.get('liquids', ()):
        if len(entry) < 4:
            continue
        lr, lz0, lz1, ltex = entry[:4]
        if liquid_kind(ltex) not in ('lava', 'slime'):
            continue
        i0 = max(0, (lr[0] - XMIN) // C)
        i1 = min(NX, (lr[2] - XMIN) // C)
        j0 = max(0, (lr[1] - YMIN) // C)
        j1 = min(NY, (lr[3] - YMIN) // C)
        for ci in range(i0, i1):
            for cj in range(j0, j1):
                haz_cols.setdefault((ci, cj), []).append((lz0, lz1))

    sub_cells = {}
    for i in range(NX):
        for j in range(NY):
            haz = haz_cols.get((i, j))
            for a, b in AIR[i][j]:
                if a > BOT and min_height <= b - a <= head_h:
                    if haz and any(lz0 <= a < lz1 for lz0, lz1 in haz):
                        continue
                    sub_cells.setdefault((a, b), set()).add((i, j))

    def _side_access(ci, cj, a, b):
        """Return (connects, climbable) for reachable floors/water in (ci, cj) into [a, b]."""
        connects = False
        climbable = False
        for z in reach_by_col.get((ci, cj), ()):
            sp = _span_at(ci, cj, z)
            if sp is None:
                continue
            sa, sb = sp
            if min(sb, b) - max(sa, a) < min_height:
                continue
            connects = True
            wt = water_nodes.get((ci, cj, z))
            if a <= z + jump_h or (wt is not None and a <= wt + 32):
                climbable = True
        return connects, climbable

    lintel_findings = []
    for (a, b), cellset in sorted(sub_cells.items()):
        rem = set(cellset)
        while rem:
            seed = min(rem)
            comp = set()
            st = [seed]
            rem.remove(seed)
            while st:
                ci, cj = st.pop()
                comp.add((ci, cj))
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nb = (ci + di, cj + dj)
                    if nb in rem:
                        rem.remove(nb)
                        st.append(nb)
            comp_hits = []
            for axis in ('x', 'y'):
                by_span = {}
                for ci, cj in comp:
                    by_span.setdefault(cj if axis == 'x' else ci, []).append(ci if axis == 'x' else cj)
                good_rows = {}
                for sidx, coords in by_span.items():
                    coords.sort()
                    c0 = cp = coords[0]
                    cruns = []
                    for c in coords[1:]:
                        if c == cp + 1:
                            cp = c
                        else:
                            cruns.append((c0, cp))
                            c0 = cp = c
                    cruns.append((c0, cp))
                    for c0, c1 in cruns:
                        if axis == 'x':
                            cL, kL = _side_access(c0 - 1, sidx, a, b)
                            cR, kR = _side_access(c1 + 1, sidx, a, b)
                        else:
                            cL, kL = _side_access(sidx, c0 - 1, a, b)
                            cR, kR = _side_access(sidx, c1 + 1, a, b)
                        if cL and cR and (kL or kR):
                            good_rows[sidx] = (c0, c1)
                            break
                if not good_rows:
                    continue
                sidxs = sorted(good_rows)
                r0 = rp = sidxs[0]
                runs = []
                for idx in sidxs[1:]:
                    if idx == rp + 1:
                        rp = idx
                    else:
                        runs.append((r0, rp))
                        r0 = rp = idx
                runs.append((r0, rp))
                for r0, r1 in runs:
                    span_w = (r1 - r0 + 1) * C
                    if span_w < min_span:
                        continue
                    c0s = [good_rows[s][0] for s in range(r0, r1 + 1)]
                    c1s = [good_rows[s][1] for s in range(r0, r1 + 1)]
                    if axis == 'x':
                        bx0, bx1 = XMIN + min(c0s) * C, XMIN + (max(c1s) + 1) * C
                        by0, by1 = YMIN + r0 * C, YMIN + (r1 + 1) * C
                    else:
                        bx0, bx1 = XMIN + r0 * C, XMIN + (r1 + 1) * C
                        by0, by1 = YMIN + min(c0s) * C, YMIN + (max(c1s) + 1) * C
                    comp_hits.append(dict(
                        kind='lintel',
                        axis=axis,
                        x0=bx0, x1=bx1, y0=by0, y1=by1,
                        z0=a, z1=b,
                        clearance=b - a,
                        span=span_w,
                    ))
            # Avoid reporting the same opening twice along both axes (e.g. freestanding low block)
            comp_hits.sort(key=lambda h: (-h['span'], h['axis'], h['x0'], h['y0']))
            kept = []
            for h in comp_hits:
                if any(
                    h['x0'] < o['x1'] and h['x1'] > o['x0']
                    and h['y0'] < o['y1'] and h['y1'] > o['y0']
                    for o in kept
                ):
                    continue
                kept.append(h)
            lintel_findings.extend(kept)

    findings.extend(lintel_findings)
    findings.sort(key=lambda h: (h['clearance'], h['x0'], h['y0'], h['z0'], h['kind']))
    return findings


def _q2_movedir(angle):
    """Q2 G_SetMovedir (g_utils.c:381): -1=up, -2=down, else horizontal yaw in degrees."""
    a = float(angle)
    if a == -1.0:
        return (0.0, 0.0, 1.0)
    if a == -2.0:
        return (0.0, 0.0, -1.0)
    rad = math.radians(a)
    cx, cy = math.cos(rad), math.sin(rad)
    if abs(cx) < 1e-9:
        cx = 0.0
    elif abs(abs(cx) - 1.0) < 1e-9:
        cx = math.copysign(1.0, cx)
    if abs(cy) < 1e-9:
        cy = 0.0
    elif abs(abs(cy) - 1.0) < 1e-9:
        cy = math.copysign(1.0, cy)
    return (cx, cy, 0.0)


def _q2_parse_vec3(raw):
    """Parse a 3-vector from a sequence or whitespace-separated string, or return None."""
    if raw is None:
        return None
    if isinstance(raw, str):
        parts = raw.split()
        if len(parts) != 3:
            return None
        try:
            vals = tuple(float(p) for p in parts)
        except ValueError:
            return None
    elif isinstance(raw, (list, tuple)) and len(raw) == 3:
        try:
            vals = tuple(float(p) for p in raw)
        except (TypeError, ValueError):
            return None
    else:
        return None
    return vals if all(math.isfinite(v) for v in vals) else None


def _q2_rotated_sweep_aabb(bounds, z0, z1, pivot, axis, deg):
    """Conservative AABB enclosing box [bounds, z0..z1] swept by `deg` degrees around `pivot` on `axis`."""
    x0, y0, x1, y1 = bounds
    px, py, pz = pivot
    corners = (
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    )
    steps = max(8, int(math.ceil(abs(deg) / 10.0)))
    xs, ys, zs = [], [], []
    for k in range(steps + 1):
        rad = math.radians(deg * k / steps)
        c, s = math.cos(rad), math.sin(rad)
        for cx, cy, cz in corners:
            rx, ry, rz = cx - px, cy - py, cz - pz
            if axis == 'x':
                nx, ny, nz = rx, ry * c - rz * s, ry * s + rz * c
            elif axis == 'y':
                nx, ny, nz = rx * c + rz * s, ry, -rx * s + rz * c
            else:
                nx, ny, nz = rx * c - ry * s, rx * s + ry * c, rz
            xs.append(px + nx)
            ys.append(py + ny)
            zs.append(pz + nz)
    return (min(xs), min(ys), max(xs), max(ys)), min(zs), max(zs)


def _q2_index_path_corners(d):
    """Normalize generator JSON `path_corners` (dict or list) into `{targetname: dict}`."""
    raw = d.get('path_corners')
    out = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(v, dict):
                entry = dict(v)
                entry.setdefault('targetname', str(k))
                out[str(k)] = entry
    elif isinstance(raw, (list, tuple)):
        for v in raw:
            if isinstance(v, dict) and v.get('targetname'):
                out[str(v['targetname'])] = dict(v)
    return out


def _q2_validate_mover_keys(mover, name, gspec, findings):
    """Validate Q2 mover keys (`speed`, `accel`, `decel`, `distance`, `angle`, `lip`, `wait`,
    `spawnflags`) against id's g_func.c definitions. Returns `(mspec, sf_int)`."""
    cls = mover['classname']
    keys = mover.get('keys') or {}
    mspec = gspec.movers.get(cls)
    sf_int = 0
    if 'spawnflags' in keys and keys['spawnflags'] is not None:
        raw_sf = keys['spawnflags']
        try:
            if isinstance(raw_sf, bool):
                raise ValueError('bool')
            sf_f = float(raw_sf)
            if not math.isfinite(sf_f) or not sf_f.is_integer() or sf_f < 0:
                raise ValueError('bad int')
            sf_int = int(sf_f)
        except (TypeError, ValueError):
            findings.append(f'{name}: invalid Q2 spawnflags value {raw_sf!r}')
        else:
            if mspec is not None:
                valid_mask = sum(mspec.spawnflag_bits) | gspec.entity_filter_spawnflags
                unknown = sf_int & ~valid_mask
                if unknown:
                    known_desc = ', '.join(
                        f'{bit}={lbl}' for bit, lbl in sorted(mspec.spawnflag_bits.items())
                    ) or 'none'
                    findings.append(
                        f'{name}: unknown Q2 spawnflags bit(s) 0x{unknown:x} ({unknown}) '
                        f'for {cls} (valid g_func.c bits: {known_desc})'
                    )
                if cls == 'func_door_rotating' and (sf_int & 64) and (sf_int & 128):
                    findings.append(
                        f'{name}: both DOOR_X_AXIS (64) and DOOR_Y_AXIS (128) set '
                        f'(g_func.c prioritizes X_AXIS)'
                    )
    parsed_kin = {}
    for kname in ('speed', 'accel', 'decel'):
        if kname in keys and keys[kname] is not None:
            raw_v = keys[kname]
            try:
                if isinstance(raw_v, bool):
                    raise ValueError('bool')
                fv = float(raw_v)
                if not math.isfinite(fv) or fv < 0:
                    raise ValueError('negative')
            except (TypeError, ValueError):
                findings.append(f'{name}: invalid Q2 {kname}={raw_v!r} (expected finite >= 0)')
            else:
                parsed_kin[kname] = fv
    # In id Q2 g_func.c, only SP_func_plat multiplies speed/accel/decel by 0.1 into 10 Hz
    # per-frame units. SP_func_door and SP_func_button do NOT scale keys, and SP_func_door
    # doubles speed in deathmatch before defaulting accel/decel, so any explicit accel/decel on
    # func_door (or accel/decel != speed on func_button) flips Move_Calc into unscaled 10x
    # per-frame Think_AccelMove.
    if cls == 'func_door':
        bad_ad = [k for k in ('accel', 'decel') if parsed_kin.get(k, 0.0) > 0.0]
        if bad_ad:
            findings.append(
                f"{name}: Q2 func_door explicit {'/'.join(bad_ad)} breaks in deathmatch "
                f"(g_func.c doubles speed before defaulting accel/decel and omits 0.1x scaling, "
                f"flipping Move_Calc into 10x per-frame Think_AccelMove; omit accel/decel)"
            )
    elif cls == 'func_button':
        eff_spd = parsed_kin.get('speed') or (mspec.default_speed if mspec else 40.0)
        bad_ad = [
            k for k in ('accel', 'decel')
            if parsed_kin.get(k, 0.0) > 0.0 and abs(parsed_kin[k] - eff_spd) > 1e-6
        ]
        if bad_ad:
            findings.append(
                f"{name}: Q2 func_button explicit {'/'.join(bad_ad)} != speed ({eff_spd:g}) "
                f"flips Move_Calc into unscaled 10x per-frame Think_AccelMove (g_func.c; omit accel/decel)"
            )
    elif cls == 'func_plat' and all(
        k not in keys or keys[k] is None or k in parsed_kin
        for k in ('speed', 'accel', 'decel')
    ):
        eff_spd = parsed_kin.get('speed') or (mspec.default_speed if mspec else 200.0)
        eff_acc = parsed_kin.get('accel') or (mspec.default_accel if mspec else 50.0)
        eff_dec = parsed_kin.get('decel') or (mspec.default_decel if mspec else 50.0)
        if abs(eff_acc - eff_spd) < 1e-6 and abs(eff_dec - eff_spd) < 1e-6:
            findings.append(
                f"{name}: Q2 func_plat accel == decel == speed ({eff_spd:g}) hits "
                f"Move_Begin's unscaled constant-speed path at {eff_spd * 0.1:g} u/s "
                f"(10x slower than speed; g_func.c:99,115,485-498 — set accel/decel != speed)"
            )
    if 'wait' in keys and keys['wait'] is not None:
        raw_w = keys['wait']
        try:
            if isinstance(raw_w, bool):
                raise ValueError('bool')
            fw = float(raw_w)
            if not math.isfinite(fw) or (fw < 0 and fw != -1):
                raise ValueError('bad wait')
        except (TypeError, ValueError):
            findings.append(f'{name}: invalid Q2 wait={raw_w!r} (expected finite >= 0 or -1)')
    if 'lip' in keys and keys['lip'] is not None:
        raw_l = keys['lip']
        try:
            if isinstance(raw_l, bool):
                raise ValueError('bool')
            fl = float(raw_l)
            if not math.isfinite(fl):
                raise ValueError('non-finite')
        except (TypeError, ValueError):
            findings.append(f'{name}: invalid Q2 lip={raw_l!r} (expected finite number)')
    if 'angle' in keys and keys['angle'] is not None:
        raw_a = keys['angle']
        try:
            if isinstance(raw_a, bool):
                raise ValueError('bool')
            fa = float(raw_a)
            if not math.isfinite(fa):
                raise ValueError('non-finite')
        except (TypeError, ValueError):
            findings.append(f'{name}: invalid Q2 angle={raw_a!r} (expected finite degrees or -1/-2)')
    if 'distance' in keys and keys['distance'] is not None:
        raw_d = keys['distance']
        try:
            if isinstance(raw_d, bool):
                raise ValueError('bool')
            fd = float(raw_d)
            if not math.isfinite(fd):
                raise ValueError('non-finite')
        except (TypeError, ValueError):
            findings.append(f'{name}: invalid Q2 distance={raw_d!r} (expected finite number)')
        else:
            if cls == 'func_door_rotating':
                if fd < 0 or fd > 360:
                    findings.append(
                        f'{name}: invalid Q2 distance={raw_d!r} for func_door_rotating '
                        f'(expected degrees in 0..360; use DOOR_REVERSE=2 for negative swing)'
                    )
            elif cls in ('func_door', 'func_plat', 'func_button'):
                findings.append(
                    f'{name}: Q2 {cls} ignores "distance" key in g_func.c '
                    f'(use lip/height on sliding movers; distance is for func_door_rotating)'
                )
    if cls == 'func_door_secret':
        bad_tw = [k for k in ('t_width', 't_length') if keys.get(k) is not None]
        if bad_tw:
            findings.append(
                f"{name}: Q2 func_door_secret ignores {'/'.join(bad_tw)} in g_func.c "
                f"(travel is always computed from brush size)"
            )
    return mspec, sf_int


def _parse_misc_teleporter(entry):
    """Normalize a Q2 `misc_teleporters` entry into `(tx, ty, z, dx, dy, dz, angle)`."""
    if isinstance(entry, dict):
        ox, oy, oz = entry['origin'][:3]
        dest = entry['dest']
        dx, dy, dz = dest[:3]
        ang = dest[3] if len(dest) > 3 else entry.get('angle', 0)
        return float(ox), float(oy), float(oz), float(dx), float(dy), float(dz), float(ang)
    tx, ty, z, dx, dy, dz = entry[:6]
    ang = entry[6] if len(entry) > 6 else 0
    return float(tx), float(ty), float(z), float(dx), float(dy), float(dz), float(ang)


# ------------------------------------------------------------------ main check runner
def check_mechanics(d, game=None, sp_elevated_tele_ok=None, air=None, player_air=None, mode='arena', notes=None):
    """Conservative swept-box, rider headroom, button backing/activation and teleporter enclosure/landing/exit checks.
    Uses authoring-grid solids (including architectural stand-ins), not runtime motion/timing.
    Player-hull checks (teleporter stance/runway/drop-in, tele_pit opening headroom, touch-button
    standing activation, and func_plat rider headroom) use clip-aware `PLAYER_AIR`, while structural
    backing/enclosure (`is_solid`), mover sweep clearance, and shootable-button exposure stay on
    visual `air` (`clip()` neither provides structural backing nor blocks weapons/hitscan).
    Doors/buttons may retract into solid world; platforms require a clear shaft and pit.
    Buttons require full-footprint solid non-sky backing behind their push face as well as clear
    activation (standing stance for touch buttons, exposed face for shootable buttons).
    Teleporter fixtures verify 32 mod 64 UV phase, front standing clearance, room-side outer arch
    frame clearance (96u x 8u/16u x height+16u against ceilings, walls, stairs, and sloped
    ceilings), room-side 64x64 threshold mat flat-floor clearance, sealed 1-cell solid enclosure
    around tele_recess() pockets (back, left/right jambs, floor, ceiling), and solid backing wall
    behind tele_gate() frames.
    Teleporter exits verify 32x32/56 stance, spawn telefrag clearance, and non-overlap with active
    `trigger_teleport` brushes (or Q2 `misc_teleporter` triggers and 64x64 dmspot pads); under QW
    they also check a 96u forward runway along `angle` (300 u/s QW exit kick) and >=48u margin to
    unblocked >=64u drops (Q2 `misc_teleporter_dest` clears velocity with a 160 ms hold).
    """
    gname, _gspec = resolve_game(d, game=game)
    is_q2 = (gname == 'q2')
    if not d.get('movers') and not d.get('tele_fixtures') and not d.get('teleports') and not d.get('misc_teleporters'):
        return []
    cell = d['C']
    xmin, ymin, nx, ny = (d[key] for key in ('XMIN', 'YMIN', 'NX', 'NY'))
    z_bot, z_top = d['BOT'], d['TOP']
    cols = d['cols']
    if air is None:
        air = build_air(cols, nx, ny, z_bot, z_top)
    if player_air is None:
        player_air = build_player_air(air, d.get('clips') or (), xmin, ymin, cell, nx, ny)
    findings = []

    def col_at(horizontal, vertical, grid=air):
        gi = math.floor((horizontal - xmin) / cell)
        gj = math.floor((vertical - ymin) / cell)
        return grid[gi][gj] if 0 <= gi < nx and 0 <= gj < ny else []

    def columns(rect, grid=air):
        for horizontal in range(math.floor((rect[0] - xmin) / cell), math.ceil((rect[2] - xmin) / cell)):
            for vertical in range(math.floor((rect[1] - ymin) / cell), math.ceil((rect[3] - ymin) / cell)):
                yield grid[horizontal][vertical] if 0 <= horizontal < nx and 0 <= vertical < ny else []

    def clear(rect, lower, upper, *, strict_top=False, grid=air):
        if strict_top:
            return all(any(bottom <= lower + 0.01 and top > upper + 0.01 for bottom, top in gaps)
                       for gaps in columns(rect, grid))
        return all(any(bottom <= lower + 0.01 and top >= upper - 0.01 for bottom, top in gaps)
                   for gaps in columns(rect, grid))

    def is_solid(rect, lower, upper):
        if lower < z_bot - 0.01 or upper > z_top + 0.01:
            return False
        gi0 = math.floor((rect[0] - xmin + 1e-6) / cell)
        gi1 = math.ceil((rect[2] - xmin - 1e-6) / cell)
        gj0 = math.floor((rect[1] - ymin + 1e-6) / cell)
        gj1 = math.ceil((rect[3] - ymin - 1e-6) / cell)
        if gi0 >= gi1 or gj0 >= gj1:
            return False
        for gi in range(gi0, gi1):
            for gj in range(gj0, gj1):
                if not (0 <= gi < nx and 0 <= gj < ny):
                    return False
                if any(bottom < upper - 0.01 and top_ > lower + 0.01 for bottom, top_ in air[gi][gj]):
                    return False
                if any(mat in NON_SUPPORT_MATS and bottom < upper - 0.01 and top_ > lower + 0.01
                       for bottom, top_, mat in cols[gi][gj]):
                    return False
        return True

    def stance(horizontal, vertical, floor, clearance=HEAD):
        rect = (horizontal - 16, vertical - 16, horizontal + 16, vertical + 16)
        return all(any(abs(bottom - floor) < 0.01 and top > floor + HEAD and top >= floor + clearance
                       for bottom, top in gaps)
                   for gaps in columns(rect, player_air))

    def walkable_floor(gaps, z_ref):
        floors = [bottom for bottom, top in gaps if bottom <= z_ref + STEP and top > max(bottom, z_ref) + HEAD]
        return max(floors) if floors else None

    liq_contents = d.get('liquid_contents') or {}

    def slope_clips(box, z_lo, z_hi):
        for sc in d.get('sloped_ceils', ()):
            sr, s_axis, s_sg, s_zlo, s_zhi, s_topz = sc[:6]
            ov_x0, ov_x1 = max(box[0], sr[0]), min(box[2], sr[2])
            ov_y0, ov_y1 = max(box[1], sr[1]), min(box[3], sr[3])
            if ov_x0 >= ov_x1 - 1e-6 or ov_y0 >= ov_y1 - 1e-6:
                continue
            su0, su1 = (sr[0], sr[2]) if s_axis == 'x' else (sr[1], sr[3])
            ov_u0, ov_u1 = (ov_x0, ov_x1) if s_axis == 'x' else (ov_y0, ov_y1)
            run = su1 - su0
            if run <= 1e-6:
                continue
            if s_sg > 0:
                z_min = s_zlo + (s_zhi - s_zlo) * (ov_u0 - su0) / run
            else:
                z_min = s_zlo + (s_zhi - s_zlo) * (su1 - ov_u1) / run
            if s_topz > z_lo + 0.01 and z_min < z_hi - 0.01:
                return True
        return False

    def prism_hits(rect, z_lo, z_hi):
        prisms_in = d.get('prisms') or ()
        if not prisms_in:
            return False
        pbox = [(rect[0], rect[1]), (rect[2], rect[1]), (rect[2], rect[3]), (rect[0], rect[3])]
        for p_entry in prisms_in:
            pts, pz0, pz1 = p_entry[0], p_entry[1], p_entry[2]
            if pz0 + 1e-3 < z_hi and z_lo + 1e-3 < pz1:
                if poly_clip_area(pbox, pts) > 1e-6:
                    return True
        return False

    def hazard_overlap(rect, z_lo, z_hi):
        for lentry in d.get('liquids', ()):
            lr, lz0, lz1, ltex = lentry[:4]
            lk = liquid_kind(ltex, game=gname, contents=liq_contents.get(ltex))
            if lk not in ('lava', 'slime'):
                continue
            if (lr[0] + 1e-3 < rect[2] and rect[0] + 1e-3 < lr[2] and
                    lr[1] + 1e-3 < rect[3] and rect[1] + 1e-3 < lr[3] and
                    float(lz0) < z_hi - 1e-3 and float(lz1) > z_lo + 1e-3):
                return True
        return False

    def water_at_point(px, py, pz):
        for lentry in d.get('liquids', ()):
            lr, lz0, lz1, ltex = lentry[:4]
            lk = liquid_kind(ltex, game=gname, contents=liq_contents.get(ltex))
            if (lk == 'water' and lr[0] <= px < lr[2] and lr[1] <= py < lr[3] and
                    float(lz0) <= pz < float(lz1)):
                return True
        return False

    sweeps = []
    spawn_mover_volumes = []  # (index, name, cls, sf_int, swept_boxes, init_boxes)
    q2_path_corners = _q2_index_path_corners(d) if is_q2 else {}
    for index, mover in enumerate(d.get('movers', [])):
        cls = mover['classname']
        bounds = mover['rect']
        lower, upper = mover['z0'], mover['z1']
        sx, sy, sz = bounds[2] - bounds[0], bounds[3] - bounds[1], upper - lower
        mkeys = mover.get('keys') or {}
        name = f"{cls} #{index}"
        mspec, sf_int = _q2_validate_mover_keys(mover, name, _gspec, findings) if is_q2 else (None, int(mkeys.get('spawnflags', 0) or 0))
        dx, dy, dz = mover.get('delta', (0, 0, 0))
        rot_axis = None
        rot_deg = 0.0
        train_legs_meta = []
        extra_spawn_boxes = []
        if is_q2 and cls == 'func_plat':
            lip = float(mkeys.get('lip') or 8.0)
            h_raw = float(mkeys.get('height') or 0.0)
            # Q2 spreads inline brush-model mins/maxs by +/-1 (bsp_template.c:244-248), so
            # ent->maxs[2] - ent->mins[2] is brush sz + 2 when height is omitted (g_func.c:512).
            travel = h_raw if h_raw > 0 else ((sz + 2.0) - lip)
            if travel <= 0:
                findings.append(f'{name}: Q2 func_plat travel <= 0 (height={h_raw:g}, size_z={sz:g}, lip={lip:g})')
                travel = max(0.0, -float(dz))
            dx, dy, dz = 0.0, 0.0, -travel
            swept = (bounds[0], bounds[1], bounds[2], bounds[3])
            legs = [(swept, min(lower, lower + dz), max(upper, upper + dz))]
        elif is_q2 and cls == 'func_door':
            ang_val = mkeys.get('angle', 0)
            try:
                mdir = _q2_movedir(ang_val if ang_val is not None else 0)
            except (TypeError, ValueError):
                mdir = (1.0, 0.0, 0.0)
            lip = float(mkeys.get('lip') or 8.0)
            # Q2 spreads inline model bounds by +/-1 -> ent->size = brush_size + 2 (g_func.c:1109).
            travel = abs(mdir[0]) * (sx + 2.0) + abs(mdir[1]) * (sy + 2.0) + abs(mdir[2]) * (sz + 2.0) - lip
            if travel <= 0:
                findings.append(f'{name}: Q2 func_door travel <= 0 (lip={lip:g} >= travel axis extent)')
            dx, dy, dz = mdir[0] * travel, mdir[1] * travel, mdir[2] * travel
            swept = (min(bounds[0], bounds[0] + dx), min(bounds[1], bounds[1] + dy),
                     max(bounds[2], bounds[2] + dx), max(bounds[3], bounds[3] + dy))
            legs = [(swept, min(lower, lower + dz), max(upper, upper + dz))]
        elif is_q2 and cls == 'func_door_rotating':
            rot_axis = 'x' if (sf_int & 64) else ('y' if (sf_int & 128) else 'z')
            dist_deg = float(mkeys.get('distance') or 90.0)
            rot_sign = -1.0 if (sf_int & 2) else 1.0
            rot_deg = rot_sign * dist_deg
            pivot = _q2_parse_vec3(mover.get('origin')) or _q2_parse_vec3(mkeys.get('origin'))
            if pivot is None:
                findings.append(f'{name}: Q2 func_door_rotating requires an origin brush/pivot')
                pivot = (float(bounds[0]), float(bounds[1]), float(lower))
            swept, bottom, top = _q2_rotated_sweep_aabb(bounds, lower, upper, pivot, rot_axis, rot_deg)
            legs = [(swept, bottom, top)]
        elif is_q2 and cls == 'func_door_secret':
            # Q2 SP_func_door_secret (g_func.c:1873-1885) always computes travel from ent->size
            # (= brush size + 2 from bsp_template.c:244-248), ignoring Q1 t_width/t_length keys.
            try:
                ang_rad = math.radians(float(mkeys.get('angle') or 0.0))
            except (TypeError, ValueError):
                ang_rad = 0.0
            fx, fy = math.cos(ang_rad), math.sin(ang_rad)
            rx, ry = math.sin(ang_rad), -math.cos(ang_rad)
            sx_e, sy_e, sz_e = sx + 2.0, sy + 2.0, sz + 2.0
            if sf_int & 4:  # SECRET_1ST_DOWN
                d1x, d1y, d1z = 0.0, 0.0, -float(sz_e)
            else:
                side_s = -1.0 if (sf_int & 2) else 1.0  # SECRET_1ST_LEFT
                w1 = abs(rx * sx_e) + abs(ry * sy_e)
                d1x, d1y, d1z = side_s * w1 * rx, side_s * w1 * ry, 0.0
            l2 = abs(fx * sx_e) + abs(fy * sy_e)
            d2x, d2y, d2z = l2 * fx, l2 * fy, 0.0
            dx, dy, dz = d1x + d2x, d1y + d2y, d1z + d2z
            mid = (bounds[0] + d1x, bounds[1] + d1y, bounds[2] + d1x, bounds[3] + d1y)
            mlo, mhi = lower + d1z, upper + d1z
            legs = [
                ((min(bounds[0], mid[0]), min(bounds[1], mid[1]), max(bounds[2], mid[2]), max(bounds[3], mid[3])),
                 min(lower, mlo), max(upper, mhi)),
                ((min(mid[0], mid[0] + d2x), min(mid[1], mid[1] + d2y),
                  max(mid[2], mid[2] + d2x), max(mid[3], mid[3] + d2y)),
                 min(mlo, mlo + d2z), max(mhi, mhi + d2z)),
            ]
        elif is_q2 and cls == 'func_button':
            ang_val = mkeys.get('angle', 0)
            try:
                mdir = _q2_movedir(ang_val if ang_val is not None else 0)
            except (TypeError, ValueError):
                mdir = (1.0, 0.0, 0.0)
            lip = float(mkeys.get('lip') or 4.0)
            # Q2 spreads inline model bounds by +/-1 -> ent->size = brush_size + 2 (g_func.c:747).
            travel = abs(mdir[0]) * (sx + 2.0) + abs(mdir[1]) * (sy + 2.0) + abs(mdir[2]) * (sz + 2.0) - lip
            if travel <= 0:
                findings.append(f'{name}: Q2 func_button travel <= 0 (lip={lip:g} >= travel axis extent)')
            dx, dy, dz = mdir[0] * travel, mdir[1] * travel, mdir[2] * travel
            swept = (min(bounds[0], bounds[0] + dx), min(bounds[1], bounds[1] + dy),
                     max(bounds[2], bounds[2] + dx), max(bounds[3], bounds[3] + dy))
            legs = [(swept, min(lower, lower + dz), max(upper, upper + dz))]
        elif is_q2 and cls == 'func_train':
            legs = []
            waypoints_raw = mover.get('waypoints')
            chain = []
            if isinstance(waypoints_raw, (list, tuple)) and waypoints_raw:
                for wp in waypoints_raw:
                    if isinstance(wp, dict):
                        wo = _q2_parse_vec3(wp.get('origin'))
                        if wo is not None:
                            chain.append((wo, int(wp.get('spawnflags', 0) or 0)))
                    else:
                        wo = _q2_parse_vec3(wp)
                        if wo is not None:
                            chain.append((wo, 0))
            else:
                t0 = (mkeys.get('target') or '').strip()
                if not t0:
                    findings.append(f'{name}: Q2 func_train missing target path_corner')
                elif t0 not in q2_path_corners:
                    findings.append(f'{name}: Q2 func_train target {t0!r} not found in path_corners')
                else:
                    seen_pc = set()
                    cur_name = t0
                    while cur_name and cur_name not in seen_pc:
                        seen_pc.add(cur_name)
                        pc = q2_path_corners.get(cur_name)
                        if pc is None:
                            findings.append(f'{name}: path_corner chain references missing target {cur_name!r}')
                            break
                        pc_sf = int(pc.get('spawnflags', 0) or 0)
                        pc_valid = sum(_gspec.movers['path_corner'].spawnflag_bits) | _gspec.entity_filter_spawnflags
                        if pc_sf & ~pc_valid:
                            findings.append(
                                f'{name}: path_corner {cur_name!r} has unknown Q2 spawnflags 0x{pc_sf & ~pc_valid:x}'
                            )
                        po = _q2_parse_vec3(pc.get('origin'))
                        if po is None:
                            findings.append(f'{name}: path_corner {cur_name!r} has invalid origin')
                            break
                        chain.append((po, pc_sf))
                        nxt = (pc.get('target') or '').strip()
                        if nxt and nxt in seen_pc:
                            # Closed loop: append closing waypoint so return leg is checked too
                            p_close = q2_path_corners.get(nxt)
                            p_co = _q2_parse_vec3(p_close.get('origin')) if p_close else None
                            if p_co is not None:
                                chain.append((p_co, int(p_close.get('spawnflags', 0) or 0)))
                            break
                        cur_name = nxt
            for wi in range(len(chain) - 1):
                (ax, ay, az), _sf_a = chain[wi]
                (bx, by, bz), sf_b = chain[wi + 1]
                if sf_b & 1:  # PATH_CORNER_TELEPORT
                    extra_spawn_boxes.append(((ax, ay, ax + sx, ay + sy), az, az + sz))
                    extra_spawn_boxes.append(((bx, by, bx + sx, by + sy), bz, bz + sz))
                    continue
                lrect = (min(ax, bx), min(ay, by), max(ax, bx) + sx, max(ay, by) + sy)
                lbot, ltop = min(az, bz), max(az, bz) + sz
                legs.append((lrect, lbot, ltop))
                train_legs_meta.append((lrect, min(az, bz) + sz, max(az, bz) + sz))
            if not legs and chain:
                (ax, ay, az), _ = chain[0]
                legs = [((ax, ay, ax + sx, ay + sy), az, az + sz)]
            elif not legs:
                legs = [(bounds, lower, upper)]
            extra_spawn_boxes.append((bounds, lower, upper))
        elif cls == 'func_train':
            swept = (min(bounds[0], bounds[0] + dx), min(bounds[1], bounds[1] + dy),
                     max(bounds[2], bounds[2] + dx), max(bounds[3], bounds[3] + dy))
            bottom, top = min(lower, lower + dz), max(upper, upper + dz)
            legs = [(swept, bottom, top)]
            q1_chain = []
            for wp in (mover.get('waypoints') or ()):
                wo = _q2_parse_vec3(wp.get('origin') if isinstance(wp, dict) else wp)
                if wo is not None:
                    q1_chain.append(wo)
            if not q1_chain:
                t0_q1 = (mkeys.get('target') or '').strip()
                if t0_q1:
                    pc_map = _q2_index_path_corners(d)
                    seen_q1 = set()
                    cur_q1 = t0_q1
                    while cur_q1 and cur_q1 not in seen_q1:
                        seen_q1.add(cur_q1)
                        pc_q1 = pc_map.get(cur_q1)
                        if pc_q1 is None:
                            break
                        po_q1 = _q2_parse_vec3(pc_q1.get('origin'))
                        if po_q1 is None:
                            break
                        q1_chain.append(po_q1)
                        nxt_q1 = (pc_q1.get('target') or '').strip()
                        if nxt_q1 and nxt_q1 in seen_q1:
                            pc_c = pc_map.get(nxt_q1)
                            po_c = _q2_parse_vec3(pc_c.get('origin')) if pc_c else None
                            if po_c is not None:
                                q1_chain.append(po_c)
                            break
                        cur_q1 = nxt_q1
            for wi in range(len(q1_chain) - 1):
                ax, ay, az = q1_chain[wi]
                bx, by, bz = q1_chain[wi + 1]
                extra_spawn_boxes.append(((min(ax, bx), min(ay, by), max(ax, bx) + sx, max(ay, by) + sy),
                                          min(az, bz), max(az, bz) + sz))
            if len(q1_chain) == 1:
                ax, ay, az = q1_chain[0]
                extra_spawn_boxes.append(((ax, ay, ax + sx, ay + sy), az, az + sz))
        elif cls == 'func_door_secret' and 'delta1' in mover and 'delta2' in mover:
            d1x, d1y, d1z = mover['delta1']
            d2x, d2y, d2z = mover['delta2']
            mid = (bounds[0] + d1x, bounds[1] + d1y, bounds[2] + d1x, bounds[3] + d1y)
            mlo, mhi = lower + d1z, upper + d1z
            legs = [
                ((min(bounds[0], mid[0]), min(bounds[1], mid[1]), max(bounds[2], mid[2]), max(bounds[3], mid[3])),
                 min(lower, mlo), max(upper, mhi)),
                ((min(mid[0], mid[0] + d2x), min(mid[1], mid[1] + d2y),
                  max(mid[2], mid[2] + d2x), max(mid[3], mid[3] + d2y)),
                 min(mlo, mlo + d2z), max(mhi, mhi + d2z)),
            ]
        else:
            if cls == 'func_plat' and not dz:
                h_q1 = float(mkeys.get('height') or 0.0)
                lip_q1 = float(mkeys.get('lip') or 8.0)
                travel_q1 = h_q1 if h_q1 > 0 else max(0.0, sz - lip_q1)
                dz = -travel_q1
            swept = (min(bounds[0], bounds[0] + dx), min(bounds[1], bounds[1] + dy),
                     max(bounds[2], bounds[2] + dx), max(bounds[3], bounds[3] + dy))
            bottom, top = min(lower, lower + dz), max(upper, upper + dz)
            legs = [(swept, bottom, top)]
        for leg_rect, leg_bot, leg_top in legs:
            sweeps.append((index, name, leg_rect, leg_bot, leg_top))
        m_spawn_boxes = list(legs) + extra_spawn_boxes
        if cls == 'func_plat' and not (mkeys.get('targetname') or '').strip():
            # Untargeted func_plat starts lowered and sweeps up through its shaft; exclude full
            # pit + rider shaft [z_low - thickness, z_high + HEAD] from player spawns.
            m_spawn_boxes = [(bounds, min(lower, lower + dz), max(upper, upper + dz) + HEAD)]
            m_init_boxes = [(bounds, lower + dz, upper + dz)]
        elif cls == 'func_door' and (sf_int & 1):
            # START_OPEN func_door begins at its moved/open position at map load.
            ddx, ddy, ddz = float(dx), float(dy), float(dz)
            if not (ddx or ddy or ddz) and 'delta' not in mover:
                ang_d = float(mkeys.get('angle', 0) or 0)
                lip_d = float(mkeys.get('lip', 8) or 8)
                if lip_d == 0:
                    lip_d = 8.0
                if ang_d == -1:
                    vx_d, vy_d, vz_d = 0.0, 0.0, 1.0
                elif ang_d == -2:
                    vx_d, vy_d, vz_d = 0.0, 0.0, -1.0
                else:
                    rad_d = math.radians(ang_d)
                    vx_d, vy_d, vz_d = math.cos(rad_d), math.sin(rad_d), 0.0
                travel_d = abs(vx_d) * sx + abs(vy_d) * sy + abs(vz_d) * sz - lip_d
                if travel_d > 0:
                    ddx, ddy, ddz = vx_d * travel_d, vy_d * travel_d, vz_d * travel_d
            m_init_boxes = [(
                (bounds[0] + ddx, bounds[1] + ddy, bounds[2] + ddx, bounds[3] + ddy),
                lower + ddz, upper + ddz,
            )]
        else:
            m_init_boxes = [(bounds, lower, upper)]
        spawn_mover_volumes.append((index, name, cls, sf_int, m_spawn_boxes, m_init_boxes))
        if cls == 'func_button':
            raw_ang = mkeys.get('angle', 0)
            if raw_ang in (-1, -2):
                if not clear(bounds, lower, upper):
                    findings.append(f'{name}: vertical button brush intersects solid')
                continue
            angle = math.radians(float(raw_ang))
            normal = (round(math.cos(angle)), round(math.sin(angle)))
            axis = 0 if normal[0] else 1
            step = normal[axis]
            if abs(normal[0]) + abs(normal[1]) == 1:
                back = list(bounds)
                back_edge = bounds[axis + 2] if step > 0 else bounds[axis]
                back[axis], back[axis + 2] = sorted((back_edge, back_edge + step))
                if not is_solid(back, lower, upper):
                    findings.append(
                        f'{name}: back face lacks full solid non-sky backing behind '
                        f'{"+" if step > 0 else "-"}{"xy"[axis]} face'
                    )
            if mkeys.get('health', 0) > 0:
                face = list(bounds)
                edge = bounds[axis] if step > 0 else bounds[axis + 2]
                face[axis], face[axis + 2] = sorted((edge, edge - step))
                if not clear(face, lower, upper):
                    findings.append(f'{name}: shootable activation face is buried in grid/architectural solid')
                continue
            offset = abs(normal[0]) * (bounds[2] - bounds[0]) / 2 + abs(normal[1]) * (bounds[3] - bounds[1]) / 2 + 24
            horizontal = (bounds[0] + bounds[2]) / 2 - normal[0] * offset
            vertical = (bounds[1] + bounds[3]) / 2 - normal[1] * offset
            candidates = [floor for gaps in columns((horizontal - 1, vertical - 1, horizontal + 1, vertical + 1), player_air)
                          for floor, ceiling in gaps if floor <= upper and floor + HEAD >= lower and ceiling - floor > HEAD]
            if not any(stance(horizontal, vertical, floor) for floor in candidates):
                findings.append(f'{name}: no clear standing activation space in front of button')
            continue
        if cls in ('func_episodegate', 'func_bossgate'):
            if not clear(bounds, lower, upper):
                findings.append(f'{name}: gate brush intersects grid/architectural solid or leaves map bounds')
            continue
        if cls in ('func_door', 'func_door_secret', 'func_door_rotating'):
            if not clear(bounds, lower, upper):
                findings.append(f'{name}: closed brush intersects grid/architectural solid or leaves map bounds')
            if any(not (xmin <= lr[0] < lr[2] <= xmin + nx * cell and
                        ymin <= lr[1] < lr[3] <= ymin + ny * cell and d['BOT'] <= lb < lt <= d['TOP'])
                   for lr, lb, lt in legs):
                findings.append(f'{name}: swept brush leaves map bounds')
        elif any(not clear(lr, lb, lt) for lr, lb, lt in legs):
            findings.append(f'{name}: swept brush intersects grid/architectural solid or leaves map bounds; carve its pit/storage pocket')
        if cls == 'func_plat' and not clear(bounds, upper + dz, upper + HEAD, strict_top=True, grid=player_air):
            findings.append(f'{name}: rider shaft lacks >56-unit headroom through full lift travel')
        if is_q2 and cls == 'func_train':
            for lrect, z_deck_lo, z_deck_hi in train_legs_meta:
                if not clear(lrect, z_deck_lo, z_deck_hi + HEAD, strict_top=True, grid=player_air):
                    findings.append(f'{name}: train path lacks >56-unit rider headroom along leg')
                    break
        if cls == 'func_door':
            if (dz and abs(dz) <= HEAD) or (not dz and math.hypot(dx, dy) < 32 - 1e-6):
                findings.append(f'{name}: open door leaves less than player-sized passage clearance')
        elif cls == 'func_door_rotating':
            span_open = max(sx, sy) if rot_axis == 'z' else max(sz, sx if rot_axis == 'y' else sy)
            eff_open = 2.0 * span_open * abs(math.sin(math.radians(min(abs(rot_deg), 180.0) / 2.0)))
            req_open = 32.0 if rot_axis == 'z' else float(HEAD)
            if eff_open < req_open - 1e-6:
                findings.append(f'{name}: rotating door swing ({abs(rot_deg):g} deg) leaves less than player-sized passage clearance')
        elif cls == 'func_door_secret':
            if max(abs(dx), abs(dy)) < 32 and abs(dz) <= HEAD:
                findings.append(f'{name}: open door leaves less than player-sized passage clearance')
    seen_overlaps = set()
    for first, second in itertools.combinations(sweeps, 2):
        idx_a, name_a, bounds_a, lower_a, upper_a = first
        idx_b, name_b, bounds_b, lower_b, upper_b = second
        if idx_a == idx_b or (idx_a, idx_b) in seen_overlaps:
            continue
        if (bounds_a[0] < bounds_b[2] and bounds_a[2] > bounds_b[0] and
                bounds_a[1] < bounds_b[3] and bounds_a[3] > bounds_b[1] and
                lower_a < upper_b and upper_a > lower_b):
            seen_overlaps.add((idx_a, idx_b))
            findings.append(f'{name_a} / {name_b}: swept mover volumes overlap')
    if spawn_mover_volumes:
        spawn_head_m = float(HEAD + Q2_SPAWN_Z_OFFSET) if is_q2 else float(HEAD)
        eps_m = 1e-3
        spawn_entries = []  # (desc, sx, sy, sz, is_dm, has_dmspot)
        for s_idx, sp in enumerate(d.get('spawns') or ()):
            if len(sp) >= 3:
                lab = sp[4] if len(sp) > 4 and sp[4] else f'#{s_idx}'
                spawn_entries.append((f'spawn {lab}', float(sp[0]), float(sp[1]), float(sp[2]), True, is_q2))
        for ts_idx, ts in enumerate(d.get('team_spawns') or ()):
            if len(ts) >= 3:
                # Q2 CTF SP_info_player_team1/team2 are empty (no 64x64 dmspot pad; only info_player_deathmatch spawns it)
                spawn_entries.append((f'team spawn #{ts_idx}', float(ts[0]), float(ts[1]), float(ts[2]), True, False))
        for ps_idx, ps in enumerate(d.get('player_starts') or ()):
            if len(ps) >= 3:
                spawn_entries.append((f'player_start #{ps_idx}', float(ps[0]), float(ps[1]), float(ps[2]), False, False))
        if d.get('player_start') is not None and len(d['player_start']) >= 3:
            ps0 = d['player_start']
            spawn_entries.append(('player_start', float(ps0[0]), float(ps0[1]), float(ps0[2]), False, False))
        if d.get('player_start2') is not None and len(d['player_start2']) >= 3:
            ps2 = d['player_start2']
            spawn_entries.append(('player_start2', float(ps2[0]), float(ps2[1]), float(ps2[2]), False, False))
        for cp_idx, cp in enumerate(d.get('coop_spawns') or ()):
            if len(cp) >= 3:
                spawn_entries.append((f'coop_spawn #{cp_idx}', float(cp[0]), float(cp[1]), float(cp[2]), False, False))
        for m_idx, m_name, _m_cls, m_sf, m_boxes, m_init_boxes in spawn_mover_volumes:
            for s_desc, sx, sy, sz, is_dm_sp, has_dmspot in spawn_entries:
                if is_dm_sp and (m_sf & 2048):
                    continue  # NOT_DEATHMATCH mover absent in DM
                if not is_dm_sp and (m_sf & 1792) == 1792:
                    continue  # DM-only mover absent in SP
                # In --mode sp, SP starts only spawn at map load (t=0): check against the
                # mover's initial solid brush so standing on a lowered func_plat / rising-lift
                # func_door (or in a START_OPEN doorway) passes while a start buried inside
                # a lowered lift slab or closed door is still flagged.
                sp_init_only = (mode == 'sp' and not is_dm_sp)
                check_boxes = m_init_boxes if sp_init_only else m_boxes
                hull_hit = False
                pad_hit = False
                for br, bz0, bz1 in check_boxes:
                    if (br[0] + eps_m < sx + 16.0 and sx - 16.0 < br[2] - eps_m
                            and br[1] + eps_m < sy + 16.0 and sy - 16.0 < br[3] - eps_m
                            and bz0 + eps_m < sz + spawn_head_m and sz + eps_m < bz1):
                        hull_hit = True
                        break
                    if (has_dmspot
                            and br[0] + eps_m < sx + 32.0 and sx - 32.0 < br[2] - eps_m
                            and br[1] + eps_m < sy + 32.0 and sy - 32.0 < br[3] - eps_m
                            and bz0 + eps_m < sz + 8.0 and sz + eps_m < bz1):
                        pad_hit = True
                if hull_hit:
                    vol_desc = 'mover initial solid volume' if sp_init_only else 'mover rest/swept volume'
                    findings.append(
                        f'{m_name}: overlaps {s_desc} at ({sx:g},{sy:g},{sz:g}) '
                        f'(player hull intersects {vol_desc})'
                    )
                elif pad_hit:
                    findings.append(
                        f'{m_name}: overlaps {s_desc} at ({sx:g},{sy:g},{sz:g}) '
                        f'(64x64 Q2 dmspot pad intersects mover rest/swept volume)'
                    )
    for fixture in d.get('tele_fixtures', []):
        index = fixture['index']
        if fixture.get('shape') == 'pit':
            prect = tuple(fixture['rect'])
            rim_z = fixture['z']
            depth = fixture.get('depth', 0)
            pit_floor = fixture.get('pit_floor', rim_z - depth)
            pit_cols_ok = all(
                any(abs(bottom - pit_floor) < 0.01 and top > rim_z + HEAD for bottom, top in gaps)
                for gaps in columns(prect, player_air)
            )
            pit_blocked = (not pit_cols_ok or slope_clips(prect, pit_floor, rim_z + HEAD) or
                           prism_hits(prect, pit_floor, rim_z + HEAD))
            if pit_blocked:
                findings.append(
                    f'teleporter #{index}: tele_pit opening obstructed or missing floor '
                    f'(need flat floor at z={pit_floor} with clear drop headroom above z={rim_z + HEAD})'
                )
            if depth > 0:
                px0, py0, px1, py1 = prect
                pit_checks = (
                    ('bottom', prect, pit_floor - cell, pit_floor),
                    ('-x wall', (px0 - cell, py0, px0, py1), pit_floor, rim_z),
                    ('+x wall', (px1, py0, px1 + cell, py1), pit_floor, rim_z),
                    ('-y wall', (px0, py0 - cell, px1, py0), pit_floor, rim_z),
                    ('+y wall', (px0, py1, px1, py1 + cell), pit_floor, rim_z),
                )
                breaches = [label for label, box, z0, z1 in pit_checks if not is_solid(box, z0, z1)]
                if breaches:
                    findings.append(
                        f"teleporter #{index}: tele_pit recessed enclosure breached on {', '.join(breaches)} "
                        f"(need >= {cell}u solid seal around/below pit at z={pit_floor}..{rim_z})"
                    )
                if not is_q2:
                    tmeta_p = (d.get('tele_meta') or {}).get(str(index)) or (d.get('tele_meta') or {}).get(index) or {}
                    trig_h = tmeta_p.get('height')
                    if trig_h is None:
                        trig_h = fixture.get('height')
                    if trig_h is None:
                        trig_h = 72
                    trig_top = float(pit_floor) + float(trig_h)
                    if trig_top >= float(rim_z) - SP_TRIGGER_HURT_Z_PAD - 1e-6:
                        findings.append(
                            f'teleporter #{index}: recessed tele_pit (depth={depth}) has trigger top at '
                            f'z={trig_top:g} >= rim_z - {SP_TRIGGER_HURT_Z_PAD:g} '
                            f'({float(rim_z) - SP_TRIGGER_HURT_Z_PAD:g}) '
                            f'(Quake SV_LinkEdict +/-1u absbox growth triggers prematurely when walking flat on '
                            f'the rim/collar; reduce height below {depth - SP_TRIGGER_HURT_Z_PAD:g} so trigger '
                            f'sits more than {SP_TRIGGER_HURT_Z_PAD:g}u below rim_z)'
                        )
                    elif notes is not None:
                        pw_p, ph_p = px1 - px0, py1 - py0
                        if min(pw_p, ph_p) < 80:
                            notes.append(
                                f'teleporter #{index}: recessed tele_pit is {pw_p}x{ph_p} '
                                f'(only {min(pw_p, ph_p) - 32}u center drop window for a 32x32 player hull; '
                                f'use >= 96x96 — or >= 80x80 — for reliable sprint drop-in, or depth=0 for a flush 64x64 pad)'
                            )
            if fixture.get('frame'):
                px0, py0, px1, py1 = prect
                collar_checks = (
                    ('-x', (px0 - 16, py0 - 16, px0, py1 + 16)),
                    ('+x', (px1, py0 - 16, px1 + 16, py1 + 16)),
                    ('-y', (px0, py0 - 16, px1, py0)),
                    ('+y', (px0, py1, px1, py1 + 16)),
                )
                blocked_rims = [
                    lbl for lbl, cbox in collar_checks
                    if not clear(cbox, rim_z, rim_z + 8) or slope_clips(cbox, rim_z, rim_z + 8)
                ]
                if blocked_rims:
                    findings.append(
                        f"teleporter #{index}: tele_pit rim collar obstructed on {', '.join(blocked_rims)} "
                        f"(need clear 16u rim at z={rim_z}..{rim_z + 8}, or pass frame=None)"
                    )
            continue

        if fixture.get('shape') == 'pad':
            prect = tuple(fixture['rect'])
            pad_z = fixture.get('pad_z', fixture['z'])
            plinth_h = float(fixture.get('plinth', 0) or 0)
            if is_q2 and plinth_h + 8.0 > _gspec.step_height:
                findings.append(
                    f'teleporter #{index}: Q2 tele_pad plinth={plinth_h:g} plus 8u solid dmspot pad '
                    f'creates a {plinth_h + 8.0:g}u step (> Q2 {_gspec.step_height}u walkable step; use plinth=0 or 8)'
                )
            pad_cols_ok = all(
                any(abs(bottom - pad_z) < 0.01 and top > pad_z + HEAD for bottom, top in gaps)
                for gaps in columns(prect, player_air)
            )
            pad_blocked = (not pad_cols_ok or slope_clips(prect, pad_z, pad_z + HEAD) or
                           prism_hits(prect, pad_z, pad_z + HEAD))
            if pad_blocked:
                findings.append(
                    f'teleporter #{index}: tele_pad footprint obstructed or missing floor '
                    f'(need flat 64x64 floor at z={pad_z} with >{HEAD}u headroom)'
                )
            if fixture.get('frame') and not fixture.get('plinth', 0):
                px0, py0, px1, py1 = prect
                collar_checks = (
                    ('-x', (px0 - 16, py0 - 16, px0, py1 + 16)),
                    ('+x', (px1, py0 - 16, px1 + 16, py1 + 16)),
                    ('-y', (px0, py0 - 16, px1, py0)),
                    ('+y', (px0, py1, px1, py1 + 16)),
                )
                blocked_rims = [
                    lbl for lbl, cbox in collar_checks
                    if not clear(cbox, pad_z, pad_z + 8) or slope_clips(cbox, pad_z, pad_z + 8)
                ]
                if blocked_rims:
                    findings.append(
                        f"teleporter #{index}: tele_pad rim collar obstructed on {', '.join(blocked_rims)} "
                        f"(need clear 16u rim at z={pad_z}..{pad_z + 8}, or pass frame=None)"
                    )
            continue

        rect, floor, _dx, _dy, _dz, _angle = d['teleports'][index]
        axis = 0 if fixture['side'].endswith('x') else 1
        across = fixture['center'][1 - axis]
        wall = fixture['center'][axis]
        height = fixture['height']
        if (across - 32) % 64:
            findings.append(f'teleporter #{index}: portal world-UV phase is not 32 mod 64')
        sign = -1 if fixture['side'].startswith('-') else 1
        position = list(fixture['center'])
        position[axis] = fixture['surface'] - sign * 24
        if not stance(*position, floor):
            findings.append(f'teleporter #{index}: source threshold lacks supported 32x32 / >56-unit player clearance')

        left_sign = sign if axis == 0 else -sign
        right_sign = -left_sign
        along_axis = 'y' if axis == 0 else 'x'
        left_label = f'left jamb ({"+" if left_sign > 0 else "-"}{along_axis})'
        right_label = f'right jamb ({"+" if right_sign > 0 else "-"}{along_axis})'

        def fixture_rect(n0, n1, a0, a1):
            nl, nh = sorted((n0, n1))
            al, ah = sorted((a0, a1))
            return (nl, al, nh, ah) if axis == 0 else (al, nl, ah, nh)

        if fixture.get('recess'):
            wall_checks = (
                ('back', fixture_rect(wall + sign * 64, wall + sign * (64 + cell), across - 32, across + 32),
                 floor, floor + height),
                (left_label, fixture_rect(wall, wall + sign * 64, across + left_sign * 32, across + left_sign * 48),
                 floor, floor + height),
                (right_label, fixture_rect(wall, wall + sign * 64, across + right_sign * 32, across + right_sign * 48),
                 floor, floor + height),
                ('floor', fixture_rect(wall, wall + sign * 64, across - 32, across + 32),
                 floor - cell, floor),
                ('ceiling', fixture_rect(wall, wall + sign * 64, across - 32, across + 32),
                 floor + height, floor + height + cell),
            )
            breaches = [label for label, box, z0, z1 in wall_checks if not is_solid(box, z0, z1)]
            if breaches:
                hints = []
                if 'back' in breaches:
                    hints.append(f'>= {64 + cell}u solid wall depth')
                if left_label in breaches or right_label in breaches:
                    hints.append(f'>= {cell}u solid past pocket sides (+/-48u from snapped center)')
                if 'floor' in breaches and 'ceiling' in breaches:
                    hints.append(f'>= {cell}u solid seals below/above pocket')
                elif 'floor' in breaches:
                    hints.append(f'>= {cell}u solid seal below pocket')
                elif 'ceiling' in breaches:
                    hints.append(f'>= {cell}u solid seal above pocket')
                findings.append(
                    f"teleporter #{index}: tele_recess enclosure breached on {', '.join(breaches)} "
                    f"(need {'; '.join(hints)})"
                )
        else:
            backing_checks = (
                ('portal', fixture_rect(wall, wall + sign * cell, across - 32, across + 32),
                 floor, floor + height),
                ('crown', fixture_rect(wall, wall + sign * cell, across - 32, across + 32),
                 floor + height, floor + height + cell),
                (left_label, fixture_rect(wall, wall + sign * cell, across + left_sign * 32, across + left_sign * 48),
                 floor, floor + height),
                (right_label, fixture_rect(wall, wall + sign * cell, across + right_sign * 32, across + right_sign * 48),
                 floor, floor + height),
            )
            breaches = [label for label, box, z0, z1 in backing_checks if not is_solid(box, z0, z1)]
            if breaches:
                hints = []
                if any(label != 'crown' for label in breaches):
                    hints.append(f'>= {cell}u solid wall backing across 96u frame width')
                if 'crown' in breaches:
                    hints.append(f'>= {cell}u solid backing behind arch crown (height + {cell}u)')
                findings.append(
                    f"teleporter #{index}: tele_gate backing wall breached on {', '.join(breaches)} "
                    f"(need {'; '.join(hints)})"
                )

        fixture_kind = 'tele_recess' if fixture.get('recess') else 'tele_gate'
        frame_depth = 8 if fixture.get('recess') else 16
        frame_box = fixture_rect(wall, wall - sign * frame_depth, across - 48, across + 48)
        frame_top = floor + height + 16
        frame_cols_ok = clear(frame_box, floor, frame_top)
        frame_slope_hit = slope_clips(frame_box, floor, frame_top)
        if not frame_cols_ok or frame_slope_hit:
            reason = ('clipped by sloped ceiling' if frame_slope_hit and frame_cols_ok else
                      'obstructed by sloped ceiling/solid' if frame_slope_hit else
                      'obstructed by ceiling, wall, or floor geometry')
            findings.append(
                f'teleporter #{index}: {fixture_kind} room-side outer frame {reason} '
                f'(need clear 96u x {frame_depth}u volume at z={floor}..{frame_top})'
            )

        mat_box = fixture_rect(wall, fixture['surface'] - sign * 64, across - 32, across + 32)
        mat_ok = all(
            any(abs(bottom - floor) < 0.01 and top > floor + HEAD for bottom, top in gaps)
            for gaps in columns(mat_box)
        )
        if not mat_ok:
            findings.append(
                f'teleporter #{index}: {fixture_kind} room-side threshold mat obstructed '
                f'(need unobstructed flat floor at z={floor} with >{HEAD}u headroom across 64u threshold)'
            )

    exit_head = HEAD + Q2_SPAWN_Z_OFFSET if is_q2 else HEAD
    fixture_by_index = {fx['index']: fx for fx in d.get('tele_fixtures', []) if 'index' in fx}
    tele_meta_in = d.get('tele_meta') or {}
    q1_triggers = []
    q2_pads = []
    for tidx, entry in enumerate(d.get('teleports', [])):
        trect, tfloor = entry[0], entry[1]
        tmeta = tele_meta_in.get(str(tidx)) or tele_meta_in.get(tidx) or {}
        if tmeta.get('targetname'):
            continue  # gated SP trigger_teleport is inactive at rest
        if is_q2:
            fx = fixture_by_index.get(tidx)
            if fx is not None and fx.get('shape', 'wall') == 'wall' and not fx.get('recess'):
                n_axis = 0 if fx['side'].endswith('x') else 1
                n_sign = -1 if fx['side'].startswith('-') else 1
                pad_n = fx['center'][n_axis] - n_sign * 32
                along_n = fx['center'][1 - n_axis]
                tx, ty = (float(pad_n), float(along_n)) if n_axis == 0 else (float(along_n), float(pad_n))
            else:
                tx, ty = (trect[0] + trect[2]) / 2.0, (trect[1] + trect[3]) / 2.0
            q2_pads.append(('teleporter', tidx, tx, ty, float(tfloor)))
        else:
            fx = fixture_by_index.get(tidx)
            th = tmeta.get('height')
            if th is None:
                th = fx['height'] if (fx is not None and fx.get('height') is not None) else 72
            q1_triggers.append((tidx, trect, float(tfloor), float(tfloor) + float(th)))
    if is_q2:
        for midx, entry in enumerate(d.get('misc_teleporters', [])):
            mtx, mty, mtz, *_ = _parse_misc_teleporter(entry)
            q2_pads.append(('misc_teleporter', midx, float(mtx), float(mty), float(mtz)))

    def _check_q2_dest_pad_overlap(dest_kind, dest_index, dx, dy, dz):
        for src_kind, src_idx, tx, ty, tz in q2_pads:
            same = (src_kind == dest_kind and src_idx == dest_index)
            if (abs(dx - tx) <= 24 and abs(dy - ty) <= 24 and
                    dz + Q2_SPAWN_Z_OFFSET <= tz + 48 and dz + exit_head >= tz + 32):
                if same:
                    findings.append(
                        f'{dest_kind} #{dest_index}: destination overlaps own misc_teleporter trigger (infinite teleport loop)'
                    )
                else:
                    findings.append(
                        f'{dest_kind} #{dest_index}: destination overlaps {src_kind} #{src_idx} '
                        f'misc_teleporter trigger (instant re-trigger / loop risk)'
                    )
            elif abs(dx - tx) < 64 and abs(dy - ty) < 64 and abs(dz - tz) < 8:
                if same:
                    findings.append(
                        f'{dest_kind} #{dest_index}: destination pad overlaps own misc_teleporter pad (64x64 dmspot collision)'
                    )
                else:
                    findings.append(
                        f'{dest_kind} #{dest_index}: destination pad overlaps {src_kind} #{src_idx} '
                        f'misc_teleporter pad (64x64 dmspot collision)'
                    )

    for index, entry in enumerate(d.get('teleports', [])):
        _rect, _floor, dx, dy, dz, angle = entry[:6]
        tmeta = tele_meta_in.get(str(index)) or tele_meta_in.get(index) or {}
        drop_in_flag = bool(tmeta.get('drop_in'))
        elevated_sp_ok = bool(sp_elevated_tele_ok and index in sp_elevated_tele_ok)
        if is_q2 and drop_in_flag:
            findings.append(
                f'teleporter #{index}: elevated drop_in=True exit is not supported in Quake 2 '
                f'(misc_teleporter_dest spawns a solid 64x64 dmspot pad)'
            )
            continue
        exit_clear = stance(dx, dy, dz, clearance=exit_head)
        if drop_in_flag and not elevated_sp_ok:
            hull_rect = (dx - 16, dy - 16, dx + 16, dy + 16)
            feet_z = float(dz) + Q1_TELE_FEET_OFFSET
            head_z = float(dz) + Q1_TELE_HEAD_OFFSET
            head_clear_z = head_z + Q1_TELE_HEAD_MARGIN
            matched_spans = []
            hull_ok = (not slope_clips(hull_rect, feet_z, head_clear_z)
                       and not prism_hits(hull_rect, feet_z, head_clear_z))
            if hull_ok:
                for gaps in columns(hull_rect, player_air):
                    span = next((g for g in gaps if g[0] <= feet_z + 0.01 and g[1] > head_clear_z), None)
                    if span is None:
                        hull_ok = False
                        break
                    matched_spans.append(span)
            if not hull_ok or not matched_spans:
                findings.append(
                    f'teleporter #{index}: elevated drop-in destination lacks clear 32x32 '
                    f'mid-air player clearance for z={feet_z:g}..{head_z:g} (dz={dz:g}, Q1 origin+27)'
                )
                continue
            land_z = max(bottom for bottom, _top in matched_spans)
            if land_z <= z_bot + 0.01:
                findings.append(
                    f'teleporter #{index}: elevated drop-in destination drops into void '
                    f'(no floor below z={dz:g})'
                )
                continue
            drop_h = float(dz) - float(land_z)
            if hazard_overlap(hull_rect, land_z, head_z):
                findings.append(
                    f'teleporter #{index}: elevated drop-in destination drops into lava/slime'
                )
            elif not water_at_point(dx, dy, land_z + 1.0) and drop_h > 224.0 + 0.01:
                findings.append(
                    f'teleporter #{index}: elevated drop-in exit drops {drop_h:g}u onto dry floor '
                    f'(max 224u to avoid Q1 fall damage, or land in water)'
                )
            for kind, key in (('spawn', 'spawns'), ('team spawn', 'team_spawns')):
                for spawn_index, (spawn_x, spawn_y, spawn_z, *_rest) in enumerate(d.get(key, [])):
                    if (abs(dx - spawn_x) < 32 and abs(dy - spawn_y) < 32 and
                            land_z < spawn_z + HEAD and head_z > spawn_z):
                        findings.append(
                            f'teleporter #{index}: elevated drop-in drop column overlaps '
                            f'{kind} #{spawn_index} standing player body (telefrag risk)'
                        )
            for tidx, trect, tz0, tz1 in q1_triggers:
                if (dx - 16 <= trect[2] and dx + 16 >= trect[0] and
                        dy - 16 <= trect[3] and dy + 16 >= trect[1] and
                        land_z <= tz1 and head_z >= tz0):
                    if tidx == index:
                        findings.append(
                            f'teleporter #{index}: elevated drop-in destination overlaps own '
                            f'trigger_teleport (infinite teleport loop)'
                        )
                    else:
                        findings.append(
                            f'teleporter #{index}: elevated drop-in destination overlaps '
                            f'teleporter #{tidx} trigger_teleport (instant re-trigger / loop risk)'
                        )
            # Trace the full parabolic QW 300 u/s forward exit kick from feet_z = dz+35
            # (gravity 800 u/s^2, zero air friction) until touchdown, water splash, or wall hit,
            # then trace the post-landing ground-slide runway for hazards/drops.
            rad = math.radians(angle)
            fx, fy = math.cos(rad), math.sin(rad)
            eps = 1e-3
            max_air_dist = int(math.ceil(
                300.0 * math.sqrt(max(0.0, 2.0 * max(0.0, feet_z - z_bot) / 800.0))
            )) + 8
            prev_z = feet_z
            landed = None       # (px, py, floor_z, dist) on dry-floor touchdown
            arc_failed = False
            for dist in range(8, max_air_dist + 1, 8):
                px, py = dx + fx * dist, dy + fy * dist
                t_s = dist / 300.0
                z_feet = feet_z - 0.5 * 800.0 * t_s * t_s
                fp = (px - 16 + eps, py - 16 + eps, px + 16 - eps, py + 16 - eps)
                arc_spans = []
                arc_clear = True
                for gaps in columns(fp, player_air):
                    cands = [
                        g for g in gaps
                        if g[0] <= prev_z + 0.01 and g[1] > max(z_feet, g[0]) + HEAD + 0.01
                    ]
                    if not cands:
                        arc_clear = False
                        break
                    arc_spans.append(max(cands, key=lambda g: g[0]))
                if not arc_clear or not arc_spans:
                    break  # wall/low ceiling stops forward motion harmlessly above floor
                f_arc = max(bottom for bottom, _top in arc_spans)
                z_check = max(z_feet, float(f_arc))
                if slope_clips(fp, z_check, z_check + HEAD) or prism_hits(fp, z_check, z_check + HEAD):
                    break
                if f_arc <= z_bot + 0.01:
                    findings.append(
                        f'teleporter #{index}: elevated drop-in forward kick carries player over void '
                        f'at {dist}u ahead along angle {angle:g}'
                    )
                    arc_failed = True
                    break
                if hazard_overlap(fp, f_arc, z_check + HEAD):
                    findings.append(
                        f'teleporter #{index}: elevated drop-in forward kick carries player into '
                        f'lava/slime at {dist}u ahead along angle {angle:g}'
                    )
                    arc_failed = True
                    break
                if not water_at_point(px, py, f_arc + 1.0) and (float(dz) - float(f_arc)) > 224.0 + 0.01:
                    findings.append(
                        f'teleporter #{index}: elevated drop-in forward kick drops {float(dz) - float(f_arc):g}u '
                        f'onto dry floor at {dist}u ahead along angle {angle:g} (> 224u Q1 fall damage)'
                    )
                    arc_failed = True
                    break
                if water_at_point(px, py, z_check + Q1_WATERLEVEL2_OFFSET):
                    break  # waterlevel >= 2 (feet+28) damps forward momentum safely
                if z_feet <= f_arc + 0.01:
                    landed = (px, py, float(f_arc), dist)
                    break
                prev_z = z_feet

            if not arc_failed and landed is not None:
                # Post-landing ground-slide runway (300 u/s on dry floor slides ~62.5u under
                # sv_friction=4; check TELE_RUNWAY_DIST for drops/hazards/void, stopping at walls).
                lx, ly, land_floor_z, land_dist = landed
                cur_z = land_floor_z
                for sdist in range(8, TELE_RUNWAY_DIST + 1, 8):
                    spx, spy = lx + fx * sdist, ly + fy * sdist
                    sfp = (spx - 16 + eps, spy - 16 + eps, spx + 16 - eps, spy + 16 - eps)
                    fls = [walkable_floor(gaps, cur_z) for gaps in columns(sfp, player_air)]
                    if any(f is None for f in fls):
                        break  # wall/low ceiling stops remaining slide harmlessly
                    min_f = min(fls)
                    if slope_clips(sfp, cur_z, cur_z + HEAD) or prism_hits(sfp, cur_z, cur_z + HEAD):
                        break
                    total_dist = land_dist + sdist
                    if min_f <= z_bot + 0.01:
                        findings.append(
                            f'teleporter #{index}: elevated drop-in landing runway carries player over void '
                            f'at {total_dist}u ahead ({sdist}u past touchdown) along angle {angle:g}'
                        )
                        break
                    if hazard_overlap(sfp, min_f, cur_z + HEAD):
                        findings.append(
                            f'teleporter #{index}: elevated drop-in landing runway carries player into '
                            f'lava/slime at {total_dist}u ahead ({sdist}u past touchdown) along angle {angle:g}'
                        )
                        break
                    if land_floor_z - min_f >= TELE_RUNWAY_DROP:
                        findings.append(
                            f'teleporter #{index}: elevated drop-in landing runway drops '
                            f'{land_floor_z - min_f:g}u at {total_dist}u ahead ({sdist}u past touchdown) '
                            f'along angle {angle:g} (max drop < {TELE_RUNWAY_DROP}u over {TELE_RUNWAY_DIST}u)'
                        )
                        break
                    if water_at_point(spx, spy, min_f + Q1_WATERLEVEL2_OFFSET):
                        break  # entering waterlevel >= 2 (feet+28) damps slide safely
                    cur_z = max(fls)
            continue

        if not exit_clear and not elevated_sp_ok:
            findings.append(f'teleporter #{index}: destination lacks supported 32x32 / {exit_head}-unit player clearance')
        for kind, key in (('spawn', 'spawns'), ('team spawn', 'team_spawns')):
            for spawn_index, (spawn_x, spawn_y, spawn_z, *_rest) in enumerate(d.get(key, [])):
                if (abs(dx - spawn_x) < 32 and abs(dy - spawn_y) < 32 and
                        dz < spawn_z + HEAD and dz + HEAD > spawn_z):
                    findings.append(f'teleporter #{index}: destination overlaps {kind} #{spawn_index} standing player body (telefrag risk)')
        if not elevated_sp_ok:
            if is_q2:
                _check_q2_dest_pad_overlap('teleporter', index, dx, dy, dz)
            else:
                for tidx, trect, tz0, tz1 in q1_triggers:
                    if (dx - 16 <= trect[2] and dx + 16 >= trect[0] and
                            dy - 16 <= trect[3] and dy + 16 >= trect[1] and
                            dz <= tz1 and dz + HEAD >= tz0):
                        if tidx == index:
                            findings.append(
                                f'teleporter #{index}: destination overlaps own trigger_teleport (infinite teleport loop)'
                            )
                        else:
                            findings.append(
                                f'teleporter #{index}: destination overlaps teleporter #{tidx} '
                                f'trigger_teleport (instant re-trigger / loop risk)'
                            )
        if not exit_clear or elevated_sp_ok:
            continue
        if is_q2:
            # Q2 misc_teleporter_dest clears player velocity and holds for 160 ms (g_misc.c:1636-1638);
            # there is no QW 300 u/s forward exit kick throwing players off nearby ledges.
            continue

        # Forward exit runway along `angle` (QuakeWorld 300 u/s exit kick)
        rad = math.radians(angle)
        fx, fy = math.cos(rad), math.sin(rad)
        cur_z = dz
        eps = 1e-3
        wall_hit = None
        drop_hit = None
        for dist in range(8, TELE_RUNWAY_DIST + 1, 8):
            px, py = dx + fx * dist, dy + fy * dist
            footprint = (px - 16 + eps, py - 16 + eps, px + 16 - eps, py + 16 - eps)
            fls = [walkable_floor(gaps, cur_z) for gaps in columns(footprint, player_air)]
            if any(f is None for f in fls):
                wall_hit = dist
                break
            min_f = min(fls)
            if dz - min_f >= TELE_RUNWAY_DROP:
                drop_hit = (dist, dz - min_f)
                break
            cur_z = max(fls)
        if wall_hit is not None:
            findings.append(
                f'teleporter #{index}: exit runway blocked by wall/low ceiling {wall_hit}u ahead '
                f'along angle {angle:g} (need {TELE_RUNWAY_DIST}u clear)'
            )
        elif drop_hit is not None:
            findings.append(
                f'teleporter #{index}: exit runway drops {drop_hit[1]:g}u at {drop_hit[0]}u ahead '
                f'along angle {angle:g} (max drop < {TELE_RUNWAY_DROP}u over {TELE_RUNWAY_DIST}u)'
            )

        # Lateral / nearby ledge-drop margin: unblocked >=64u drop within <48u of exit 32x32 bbox
        near_drop = None
        i0 = max(0, math.floor((dx - 16 - TELE_NEAR_MARGIN - xmin) / cell))
        i1 = min(nx, math.ceil((dx + 16 + TELE_NEAR_MARGIN - xmin) / cell))
        j0 = max(0, math.floor((dy - 16 - TELE_NEAR_MARGIN - ymin) / cell))
        j1 = min(ny, math.ceil((dy + 16 + TELE_NEAR_MARGIN - ymin) / cell))
        for gi in range(i0, i1):
            x0c, x1c = xmin + gi * cell, xmin + (gi + 1) * cell
            cx_ = x0c + cell / 2.0
            for gj in range(j0, j1):
                y0c, y1c = ymin + gj * cell, ymin + (gj + 1) * cell
                cy_ = y0c + cell / 2.0
                ddx = max(0.0, (dx - 16) - x1c, x0c - (dx + 16))
                ddy = max(0.0, (dy - 16) - y1c, y0c - (dy + 16))
                dbox = math.hypot(ddx, ddy)
                if dbox >= TELE_NEAR_MARGIN - 1e-6:
                    continue
                fl = walkable_floor(player_air[gi][gj], dz)
                if fl is None or dz - fl < TELE_NEAR_DROP:
                    continue
                # Skip drops separated from the exit bbox by a solid wall or parapet (> STEP tall)
                ex = min(max(cx_, dx - 16), dx + 16)
                ey = min(max(cy_, dy - 16), dy + 16)
                seg_len = math.hypot(cx_ - ex, cy_ - ey)
                steps = max(1, int(math.ceil(seg_len / 4.0)))
                walled_off = False
                for step_k in range(1, steps):
                    sx = ex + (cx_ - ex) * (step_k / steps)
                    sy = ey + (cy_ - ey) * (step_k / steps)
                    if walkable_floor(col_at(sx, sy, player_air), dz) is None:
                        walled_off = True
                        break
                if not walled_off:
                    cand = (dbox, dz - fl)
                    if near_drop is None or cand[0] < near_drop[0]:
                        near_drop = cand
        if near_drop is not None:
            findings.append(
                f'teleporter #{index}: drop of {near_drop[1]:g}u sits {near_drop[0]:.0f}u from '
                f'exit bbox (need >= {TELE_NEAR_MARGIN}u margin)'
            )

    for index, entry in enumerate(d.get('misc_teleporters', [])):
        tx, ty, tz, dx, dy, dz, _angle = _parse_misc_teleporter(entry)
        if not stance(tx, ty, tz):
            findings.append(f'misc_teleporter #{index}: source pad at {tx:g},{ty:g},{tz:g} lacks 32x32 / >56-unit player clearance')
        if not stance(dx, dy, dz, clearance=exit_head):
            findings.append(f'misc_teleporter #{index}: destination lacks supported 32x32 / {exit_head}-unit player clearance')
        for kind, key in (('spawn', 'spawns'), ('team spawn', 'team_spawns')):
            for spawn_index, (spawn_x, spawn_y, spawn_z, *_rest) in enumerate(d.get(key, [])):
                if (abs(dx - spawn_x) < 32 and abs(dy - spawn_y) < 32 and
                        dz < spawn_z + HEAD and dz + HEAD > spawn_z):
                    findings.append(f'misc_teleporter #{index}: destination overlaps {kind} #{spawn_index} standing player body (telefrag risk)')
        if is_q2:
            _check_q2_dest_pad_overlap('misc_teleporter', index, dx, dy, dz)
    return findings


def _seg_aabb_intersects(p0, p1, bmin, bmax):
    """True when 3D segment p0->p1 intersects the open interior of AABB [bmin, bmax]."""
    t0, t1 = 0.0, 1.0
    for k in range(3):
        a, b = p0[k], p1[k]
        lo, hi = bmin[k], bmax[k]
        d = b - a
        if abs(d) < 1e-12:
            if not (lo < a < hi):
                return False
        else:
            inv = 1.0 / d
            u0 = (lo - a) * inv
            u1 = (hi - a) * inv
            if u0 > u1:
                u0, u1 = u1, u0
            if u0 > t0:
                t0 = u0
            if u1 < t1:
                t1 = u1
            if t0 >= t1 - 1e-9:
                return False
    return t0 < t1 - 1e-9


def check_monsters(d, AIR, liq_cols):
    """Validate single-player monster placement on the generator grid & prism list.

    Checks hull-1 (32x32x56) and hull-2 (64x64x88, e.g. Shambler/Ogre/Fiend/Vore/Dog) world
    clearance, prism intersections, floor support (walk monsters), liquid rules (walk/fly out of
    lava/slime; monster_fish inside *water*; monster_boss exempt from lava/floor), crucified
    zombie wall backing (solid non-sky wall within 16u behind facing), and same-skill
    monster-vs-monster or start overlaps.
    """
    monsters = d.get('monsters') or []
    if not monsters:
        return []
    C, XMIN, YMIN, NX, NY = d['C'], d['XMIN'], d['YMIN'], d['NX'], d['NY']
    cols = d['cols']
    prisms = d.get('prisms') or []

    def _point_in_solid(px, py, pz):
        gi = math.floor((px - XMIN) / C)
        gj = math.floor((py - YMIN) / C)
        if 0 <= gi < NX and 0 <= gj < NY:
            if any(a <= pz < b and m not in NON_SUPPORT_MATS and m not in ('diag', 'ceil_slope')
                   for a, b, m in cols[gi][gj]):
                return True
        for P, pz0, pz1, _pkind in prisms:
            if pz0 <= pz < pz1 and poly_pt_dist(P, px, py) <= 1e-6:
                return True
        return False
    mover_floor_boxes = []  # (x0, y0, z0, x1, y1, z1) solid movers that can support walk monsters
    for mv in (d.get('movers') or ()):
        mcls_ = mv.get('classname', '')
        if mcls_ not in ('func_door', 'func_door_secret', 'func_plat', 'func_train', 'func_bossgate', 'func_episodegate'):
            continue
        mr_ = mv.get('rect')
        if not mr_:
            continue
        mz0_, mz1_ = float(mv['z0']), float(mv['z1'])
        mover_floor_boxes.append((float(mr_[0]), float(mr_[1]), mz0_, float(mr_[2]), float(mr_[3]), mz1_))
        mdelta_ = mv.get('delta')
        if mdelta_ and len(mdelta_) == 3 and any(mdelta_):
            dx_, dy_, dz_ = float(mdelta_[0]), float(mdelta_[1]), float(mdelta_[2])
            mover_floor_boxes.append((float(mr_[0]) + dx_, float(mr_[1]) + dy_, mz0_ + dz_,
                                      float(mr_[2]) + dx_, float(mr_[3]) + dy_, mz1_ + dz_))
    probs = []
    active = []  # (idx, cls, x, y, z, half_xy, ent_h, smask)

    for idx, mon in enumerate(monsters):
        cls = mon.get('classname', '')
        x, y, z = float(mon['x']), float(mon['y']), float(mon['z'])
        sf = int(mon.get('spawnflags', 0) or 0)
        if cls == 'monster_zombie' and (sf & 1):
            ang = float(mon.get('angle', 0) or 0)
            rad = math.radians(ang)
            bx, by = -math.cos(rad), -math.sin(rad)
            z_probe = z + 24.0
            wall_dist = None
            for step in range(0, 65):
                px = x + bx * (step + 1e-3)
                py = y + by * (step + 1e-3)
                if _point_in_solid(px, py, z_probe):
                    wall_dist = step
                    break
            if wall_dist is None or wall_dist > CRUCIFIED_WALL_MAX_DIST:
                c_label = f'{cls} #{idx} (crucified) at ({x:g},{y:g},{z:g})'
                if wall_dist is None:
                    probs.append(
                        f'{c_label}: no solid non-sky wall behind back within '
                        f'{CRUCIFIED_WALL_MAX_DIST}u (angle={ang:g})'
                    )
                else:
                    probs.append(
                        f'{c_label}: solid wall behind back is {wall_dist}u away '
                        f'(> {CRUCIFIED_WALL_MAX_DIST}u, angle={ang:g})'
                    )
            elif wall_dist == 0 and _point_in_solid(
                x - bx * (CRUCIFIED_WALL_MAX_EMBED + 1e-3),
                y - by * (CRUCIFIED_WALL_MAX_EMBED + 1e-3),
                z_probe,
            ):
                c_label = f'{cls} #{idx} (crucified) at ({x:g},{y:g},{z:g})'
                probs.append(
                    f'{c_label}: origin is buried inside solid geometry '
                    f'(> {CRUCIFIED_WALL_MAX_EMBED}u deep, angle={ang:g})'
                )
            continue  # SPAWN_CRUCIFIED: wall-mounted static decoration
        spec = MONSTER_SPECS.get(cls)
        if spec is None:
            hull = int(mon.get('hull', 1) or 1)
            half_xy = 32 if hull == 2 else 16
            hull_h = 88 if hull == 2 else 56
            ent_h = hull_h
            mtype = 'walk'
        else:
            hull, half_xy, hull_h, ent_h, mtype = spec
        smask = (0 if (sf & 256) else 1) | (0 if (sf & 512) else 2) | (0 if (sf & 1024) else 4)
        active.append((idx, cls, x, y, z, half_xy, ent_h, smask))
        label = f'{cls} #{idx} (hull-{hull}) at ({x:g},{y:g},{z:g})'

        i0 = int(math.floor((x - half_xy - XMIN) / C + 1e-6))
        i1 = int(math.ceil((x + half_xy - XMIN) / C - 1e-6))
        j0 = int(math.floor((y - half_xy - YMIN) / C + 1e-6))
        j1 = int(math.ceil((y + half_xy - YMIN) / C - 1e-6))

        oob = i0 < 0 or i1 > NX or j0 < 0 or j1 > NY or i0 >= i1 or j0 >= j1
        if oob:
            probs.append(f'{label}: {2 * half_xy}x{2 * half_xy}x{hull_h} hull extends outside map bounds')
            continue

        blocked_cells = 0
        total_cells = (i1 - i0) * (j1 - j0)
        has_floor_near = False
        has_floor_drop = False
        in_hazard = False
        in_water = False
        for ci in range(i0, i1):
            for cj in range(j0, j1):
                spans = AIR[ci][cj]
                clear_span = next((s for s in spans if s[0] <= z + 1.0 + 1e-6 and s[1] >= z + hull_h - 1e-6), None)
                if clear_span is None:
                    blocked_cells += 1
                else:
                    if z - 32.0 - 1e-6 <= clear_span[0] <= z + 1.0 + 1e-6:
                        has_floor_near = True
                    if z - 256.0 - 1e-6 <= clear_span[0] <= z + 1.0 + 1e-6:
                        has_floor_drop = True
                vols = liq_cols.get((ci, cj))
                if vols:
                    if any(k in ('lava', 'slime') and lz0 < z + hull_h and lz1 > z for lz0, lz1, k in vols):
                        in_hazard = True
                    if any(k == 'water' and lz0 < z + hull_h and lz1 > z for lz0, lz1, k in vols):
                        in_water = True

        reasons = []
        if blocked_cells:
            reasons.append(
                f'clips solid in {blocked_cells}/{total_cells} cells '
                f'(needs {2 * half_xy}x{2 * half_xy}x{hull_h} hull-{hull} clearance)'
            )
        mon_box = [
            (x - half_xy, y - half_xy), (x + half_xy, y - half_xy),
            (x + half_xy, y + half_xy), (x - half_xy, y + half_xy),
        ]
        for pidx, (P, pz0, pz1, pkind) in enumerate(prisms):
            if pz1 <= z + 1.0 or pz0 >= z + hull_h:
                continue
            if poly_poly_dist(mon_box, P) <= 1e-6 and poly_clip_area(mon_box, P) > 1e-6:
                reasons.append(f'clips prism #{pidx} ({pkind or "wall"}, z={pz0}..{pz1})')
                break
        if mtype == 'walk' and not blocked_cells:
            if not has_floor_near and mover_floor_boxes:
                for mx0_, my0_, _mz0, mx1_, my1_, mz1_ in mover_floor_boxes:
                    if (x - half_xy < mx1_ + 1e-6 and x + half_xy > mx0_ - 1e-6
                            and y - half_xy < my1_ + 1e-6 and y + half_xy > my0_ - 1e-6):
                        if z - 32.0 - 1e-6 <= mz1_ <= z + 1.0 + 1e-6:
                            has_floor_near = True
                            has_floor_drop = True
                            break
                        if z - 256.0 - 1e-6 <= mz1_ <= z + 1.0 + 1e-6:
                            has_floor_drop = True
            if not has_floor_drop:
                reasons.append('no floor support within 256u below (walkmonster droptofloor fails)')
            elif not has_floor_near:
                reasons.append('hovers >32u above floor (check z coordinate)')
        if mtype in ('walk', 'fly') and in_hazard:
            reasons.append('spawns in lava/slime')
        if mtype == 'swim' and not in_water:
            reasons.append('swim monster not in *water*')
        if reasons:
            probs.append(f'{label}: ' + '; '.join(reasons))

    for a, b in itertools.combinations(active, 2):
        idx1, cls1, x1, y1, z1, hxy1, eh1, sm1 = a
        idx2, cls2, x2, y2, z2, hxy2, eh2, sm2 = b
        if not (sm1 & sm2):
            continue
        if (abs(x1 - x2) < hxy1 + hxy2 - 1e-6 and abs(y1 - y2) < hxy1 + hxy2 - 1e-6
                and z1 < z2 + eh2 - 1e-6 and z2 < z1 + eh1 - 1e-6):
            probs.append(
                f'monsters overlap on shared skill: {cls1} #{idx1} ({x1:g},{y1:g},{z1:g}) '
                f'/ {cls2} #{idx2} ({x2:g},{y2:g},{z2:g})'
            )

    starts = []
    if d.get('player_start') is not None:
        ps = d['player_start']
        starts.append(('player_start', float(ps[0]), float(ps[1]), float(ps[2])))
    if d.get('player_start2') is not None:
        ps2 = d['player_start2']
        starts.append(('player_start2', float(ps2[0]), float(ps2[1]), float(ps2[2])))
    for ci, cs in enumerate(d.get('coop_spawns') or ()):
        starts.append((f'coop_spawn #{ci}', float(cs[0]), float(cs[1]), float(cs[2])))
    for slab, sx, sy, sz in starts:
        for idx, cls, x, y, z, hxy, eh, sm in active:
            if sm == 0:
                continue
            if (abs(x - sx) < hxy + 16.0 - 1e-6 and abs(y - sy) < hxy + 16.0 - 1e-6
                    and z < sz + HEAD - 1e-6 and sz < z + eh - 1e-6):
                probs.append(f'{cls} #{idx} ({x:g},{y:g},{z:g}) overlaps {slab} ({sx:g},{sy:g},{sz:g})')
    return probs


SP_TRIGGER_HURT_DEFAULT_DMG = 5.0   # vanilla QuakeC triggers.qc: if (!self.dmg) self.dmg = 5
SP_TRIGGER_HURT_LETHAL_DMG = 100.0  # lethal on one touch for an unarmored 100 HP Quake 1 player
SP_TRIGGER_HURT_Z_PAD = 2.0         # Quake SV_LinkEdict expands player & trigger absbox by 1u each on Z


def _parse_trigger_hurt_dmg(val):
    """Parse trigger_hurt `dmg` matching vanilla QuakeC triggers.qc (`if (!self.dmg) self.dmg = 5`)."""
    if val is None or (isinstance(val, str) and not val.strip()):
        return SP_TRIGGER_HURT_DEFAULT_DMG
    try:
        d = float(val)
    except (TypeError, ValueError):
        return SP_TRIGGER_HURT_DEFAULT_DMG
    if not math.isfinite(d) or d == 0.0:
        return SP_TRIGGER_HURT_DEFAULT_DMG
    return d


def _hull_swept_hits_hurt(x, y, z_floor_lo, z_floor_hi, hurt_boxes, head=HEAD):
    """Return matching `dmg` (or None) if hull-1 swept vertically over floor-z [z_floor_lo, z_floor_hi]
    touches any `(box, dmg)` trigger_hurt AABB (including Quake's +/-2u vertical SV_LinkEdict touch margin)."""
    zpad = SP_TRIGGER_HURT_Z_PAD + 1e-3
    for hbox, hdmg in hurt_boxes:
        if (hbox[0] + 1e-3 < x + 16.0 and x - 16.0 < hbox[3] - 1e-3
                and hbox[1] + 1e-3 < y + 16.0 and y - 16.0 < hbox[4] - 1e-3
                and hbox[2] - zpad < z_floor_hi + head and z_floor_lo < hbox[5] + zpad):
            return hdmg
    return None


def _resolve_sp_gravity(d, gravity=None, map_name=None):
    """Resolve effective vanilla Quake 1 sv_gravity (u/s^2) for SP drop analysis.

    Priority: explicit override (--gravity) > vanilla world.qc `e1m8` (100) > default 800.
    Vanilla progs ignore worldspawn `gravity`/`sv_gravity` keys, so mod gravity requires --gravity.
    """
    if gravity is not None:
        g = float(gravity)
        if not math.isfinite(g) or g <= 0.0:
            raise ValueError(f'gravity must be finite and > 0, got {gravity!r}')
        return g, 'override'
    stem = str(d.get('name') or map_name or '').strip().lower()
    if stem == 'e1m8':
        return E1M8_GRAVITY, 'e1m8 default'
    return DEFAULT_SP_GRAVITY, 'default'


def _format_sp_drop_note(label, pt_str, drop, land_z, in_water, gravity):
    """Format an informational SP note describing an elevated spawn's vertical drop."""
    v_impact = math.sqrt(2.0 * gravity * max(0.0, drop))
    if in_water:
        return f'{label} at {pt_str} drops {drop:g}u into water onto floor z={land_z:g} (0 fall damage)'
    if v_impact <= SP_FALL_DAMAGE_SPEED:
        return (
            f'{label} at {pt_str} drops {drop:g}u onto floor z={land_z:g} '
            f'(~{v_impact:.0f} u/s at sv_gravity={gravity:g}; 0 fall damage)'
        )
    return (
        f'{label} at {pt_str} drops {drop:g}u onto dry floor z={land_z:g} '
        f'(~{v_impact:.0f} u/s at sv_gravity={gravity:g}; 5 HP Quake 1 fall damage — '
        f'water or lower sv_gravity avoids damage)'
    )


def check_map(d, min_prism_sep=DEFAULT_MIN_PRISM_SEP, quiet=False, game=None,
              mode='arena', race_max_gap=DEFAULT_RACE_MAX_GAP, gravity=None, map_name=None,
              allow_lock_bypass=False, sp_budget_profile='standalone',
              _lock_bypass_fast_path=True, _lock_bypass_stats=None):
    if mode not in VALID_MODES:
        raise ValueError(f'unknown mode {mode!r} (expected one of {VALID_MODES})')
    if sp_budget_profile not in SP_BUDGET_TARGETS:
        raise ValueError(
            f'unknown sp_budget_profile {sp_budget_profile!r} (expected one of {tuple(SP_BUDGET_TARGETS)})'
        )
    race_max_gap = float(race_max_gap)
    if not math.isfinite(race_max_gap) or race_max_gap < 0:
        raise ValueError(f'race_max_gap must be finite and >= 0, got {race_max_gap}')
    gname, gspec = resolve_game(d, game=game)
    is_q2 = (gname == 'q2')
    if mode == 'race' and is_q2:
        raise NotImplementedError(
            'Race mode (--mode race) is not supported for Quake 2 '
            '(QuakeWorld KTX /race only).'
        )
    if mode == 'sp' and is_q2:
        raise NotImplementedError(
            'Single-player mode (--mode sp) is not supported for Quake 2 '
            '(Quake 1 single-player only).'
        )
    step_h = gspec.step_height if gspec is not None else STEP
    head_h = int(gspec.standing_height) if gspec is not None else HEAD
    jump_h = int(gspec.jump_height) if (is_q2 and gspec is not None) else 40
    item_half = int(gspec.pickup_box.width // 2) if gspec is not None else ITEM_HALF
    key_item_labels = gspec.check_key_labels if gspec is not None else KEY_ITEM_LABELS
    sp_gravity, sp_gravity_source = _resolve_sp_gravity(d, gravity=gravity, map_name=map_name)
    C, XMIN, YMIN, NX, NY, BOT, TOP = (d[k] for k in ('C', 'XMIN', 'YMIN', 'NX', 'NY', 'BOT', 'TOP'))
    XMAX, YMAX = XMIN + NX * C, YMIN + NY * C
    qw_coord_bounds_exceeded = max(abs(XMIN), abs(XMAX), abs(YMIN), abs(YMAX), abs(BOT), abs(TOP)) > QW_COORD_LIMIT
    cols = d['cols']
    AIR = build_air(cols, NX, NY, BOT, TOP)
    PLAYER_AIR = build_player_air(AIR, d.get('clips') or (), XMIN, YMIN, C, NX, NY)

    def out(*args, **kw):
        if not quiet:
            print(*args, **kw)

    if qw_coord_bounds_exceeded:
        out(f'note: map bounds x={XMIN}..{XMAX}, y={YMIN}..{YMAX}, z={BOT}..{TOP} exceed standard QuakeWorld +/-{QW_COORD_LIMIT} network coordinate limit (requires sv_bigcoords 1 on mvdsv and float-coord clients; stay within +/-{QW_COORD_LIMIT} for default servers)')

    def solid_at(x, y, z):
        i, j = int((x - XMIN) // C), int((y - YMIN) // C)
        if not (0 <= i < NX and 0 <= j < NY):
            return True
        return not any(a < z < b for a, b in AIR[i][j])

    # Index liquid volumes by grid column (i, j) -> [(z0, z1, kind)]
    liq_cols = {}
    liq_name_warnings = []
    seen_bad_liq = set()
    liq_contents_map = d.get('liquid_contents') if isinstance(d.get('liquid_contents'), dict) else {}
    for entry in d.get('liquids', []):
        r, lz0, lz1, tex = entry[:4]
        if lz1 <= lz0:
            continue
        t_low = (tex or '').lower()
        raw_contents = entry[4] if len(entry) > 4 else liq_contents_map.get(tex)
        kind = liquid_kind(tex, game=gname, contents=raw_contents)
        if is_q2:
            if t_low.startswith('*'):
                if tex not in seen_bad_liq:
                    seen_bad_liq.add(tex)
                    liq_name_warnings.append(
                        f"Q2 liquid texture {tex!r} must not start with '*' (use .wal_json contents instead)"
                    )
            if kind is None:
                if tex not in seen_bad_liq:
                    seen_bad_liq.add(tex)
                    if raw_contents is not None:
                        liq_name_warnings.append(
                            f"Q2 liquid texture {tex!r} has .wal_json contents {raw_contents!r} "
                            f"(not WATER/LAVA/SLIME; compiles non-liquid in qbsp)"
                        )
                    elif not t_low:
                        liq_name_warnings.append(f'liquid texture {tex!r} is empty/invalid in Q2 mode')
                    else:
                        liq_name_warnings.append(
                            f"Q2 liquid texture {tex!r} has no .wal_json liquid contents metadata "
                            f"and is not a recognized water/lava/slime name (may compile solid in qbsp)"
                        )
                continue
        else:
            if kind is None:
                if tex not in seen_bad_liq:
                    seen_bad_liq.add(tex)
                    liq_name_warnings.append(
                        f"liquid texture {tex!r} does not start with '*' (compiles solid in qbsp)"
                    )
                continue
            if kind == 'water' and ('lava' in t_low[1:] or 'slime' in t_low[1:]):
                want = '*lava...' if 'lava' in t_low[1:] else '*slime...'
                if tex not in seen_bad_liq:
                    seen_bad_liq.add(tex)
                    liq_name_warnings.append(
                        f"liquid texture {tex!r} compiles as WATER in qbsp (rename to {want} for lava/slime)"
                    )
        i0 = max(0, int(math.floor((r[0] - XMIN) / C)))
        i1 = min(NX, int(math.ceil((r[2] - XMIN) / C)))
        j0 = max(0, int(math.floor((r[1] - YMIN) / C)))
        j1 = min(NY, int(math.ceil((r[3] - YMIN) / C)))
        for ci in range(i0, i1):
            cx = XMIN + ci * C + C / 2.0
            if not (r[0] <= cx < r[2]):
                continue
            for cj in range(j0, j1):
                cy = YMIN + cj * C + C / 2.0
                if r[1] <= cy < r[3]:
                    liq_cols.setdefault((ci, cj), []).append((lz0, lz1, kind))

    def _hazard_band(i, j, zlo, zhi):
        vols = liq_cols.get((i, j))
        return bool(vols and any(k in ('lava', 'slime') and lz0 < zhi and lz1 > zlo for lz0, lz1, k in vols))

    def hazard_at(i, j, z):
        return _hazard_band(i, j, z, z + head_h)

    def water_top_at(i, j, z, top_here=None):
        vols = liq_cols.get((i, j))
        if not vols:
            return None
        if top_here is None:
            top_here = next((b for a, b in PLAYER_AIR[i][j] if a == z), None)
            if top_here is None:
                return None
        wvols = sorted((lz0, lz1) for lz0, lz1, k in vols if k == 'water' and lz1 > z and lz0 < top_here)
        if not wvols:
            return None
        cur_top = None
        for lz0, lz1 in wvols:
            if cur_top is None:
                if lz0 <= z + 32:
                    cur_top = min(lz1, top_here)
            elif lz0 <= cur_top:
                cur_top = max(cur_top, min(lz1, top_here))
        return cur_top

    buttress_fake_tops = _buttress_synthetic_floor_tops(d)
    nodes = set()
    water_nodes = {}
    for i in range(NX):
        for j in range(NY):
            for a, b in PLAYER_AIR[i][j]:
                if a > BOT and b - a > head_h:
                    if (i, j, a) in buttress_fake_tops:
                        continue
                    if hazard_at(i, j, a):
                        continue
                    nodes.add((i, j, a))
                    wt = water_top_at(i, j, a, b)
                    if wt is not None:
                        water_nodes[(i, j, a)] = wt

    TELEPORTS = {}
    TELE_ONLY = {}
    TELE_VOLS = []
    TELE_BY_COL = {}
    PUSH_MAP = {}
    PUSH_EDGES = {}
    tele_meta_in = d.get('tele_meta') or {}
    tele_fixtures_in = d.get('tele_fixtures') or []

    def _tele_height(tidx):
        meta = tele_meta_in.get(str(tidx)) or tele_meta_in.get(tidx) or {}
        h = meta.get('height')
        if h is not None:
            return float(h)
        for fx in tele_fixtures_in:
            if fx.get('index') == tidx and fx.get('height') is not None:
                return float(fx['height'])
        return 72.0

    def _tele_axis_cells(lo, hi, origin, n_cells):
        c0 = max(0, int(math.floor((lo - origin) / C)))
        c1 = min(n_cells, int(math.ceil((hi - origin) / C)))
        overlaps = []
        qual = []
        for idx in range(c0, c1):
            p0 = origin + idx * C
            ov = min(p0 + C, hi) - max(p0, lo)
            if ov > 1e-6:
                overlaps.append((idx, ov))
                if ov >= C / 2.0 - 1e-6:
                    qual.append(idx)
        if qual or not overlaps:
            return qual
        max_ov = max(ov for _idx, ov in overlaps)
        return [idx for idx, ov in overlaps if ov >= max_ov - 1e-6]

    for tidx, (r, z, dx, dy, dz, ang) in enumerate(d.get('teleports', [])):
        tmeta = tele_meta_in.get(str(tidx)) or tele_meta_in.get(tidx) or {}
        di, dj = int((dx - XMIN) // C), int((dy - YMIN) // C)
        dest = (di, dj, dz)
        if not is_q2 and tmeta.get('drop_in') and dest not in nodes:
            feet_z = float(dz) + Q1_TELE_FEET_OFFSET
            head_clear_z = float(dz) + Q1_TELE_HEAD_OFFSET + Q1_TELE_HEAD_MARGIN
            ci0 = max(0, math.floor((dx - 16 - XMIN) / C))
            ci1 = min(NX, math.ceil((dx + 16 - XMIN) / C))
            cj0 = max(0, math.floor((dy - 16 - YMIN) / C))
            cj1 = min(NY, math.ceil((dy + 16 - YMIN) / C))
            fp_floors = []
            fp_ok = (ci0 < ci1 and cj0 < cj1)
            for ci in range(ci0, ci1):
                for cj in range(cj0, cj1):
                    span = next(
                        (s for s in PLAYER_AIR[ci][cj] if s[0] <= feet_z + 0.01 and s[1] > head_clear_z),
                        None,
                    )
                    if span is None:
                        fp_ok = False
                        break
                    fp_floors.append((ci, cj, span[0]))
                if not fp_ok:
                    break
            if fp_ok and fp_floors:
                land_z = max(a_lo for _ci, _cj, a_lo in fp_floors)
                if land_z > BOT:
                    if (di, dj, land_z) in nodes and not hazard_at(di, dj, land_z):
                        dest = (di, dj, land_z)
                    else:
                        cand = next(
                            ((ci, cj, land_z) for ci, cj, _a in fp_floors
                             if (ci, cj, land_z) in nodes and not hazard_at(ci, cj, land_z)),
                            None,
                        )
                        if cand is not None:
                            dest = cand
        th = _tele_height(tidx)
        tz0, tz1 = float(z), float(z) + th
        TELE_VOLS.append((tidx, r, tz0, tz1, dest, (dx, dy, dz)))
        xs = _tele_axis_cells(r[0], r[2], XMIN, NX)
        ys = _tele_axis_cells(r[1], r[3], YMIN, NY)
        for i in xs:
            for j in ys:
                TELEPORTS[(i, j, z)] = dest
                TELE_BY_COL.setdefault((i, j), []).append((tidx, tz0, tz1, dest))
                for a, _b in PLAYER_AIR[i][j]:
                    if (i, j, a) in nodes and tz0 < a + HEAD and tz1 > a:
                        TELE_ONLY.setdefault((i, j, a), []).append(dest)
    def _add_push_edge(src, dst):
        if dst not in nodes or src == dst:
            return
        TELEPORTS.setdefault(src, dst)
        PUSH_MAP.setdefault(src, dst)
        lst = PUSH_EDGES.setdefault(src, [])
        if dst not in lst:
            lst.append(dst)

    def _clear_band(p, q, zlo, zhi, *, strict_hi=True):
        if not (0 <= p < NX and 0 <= q < NY):
            return False
        if strict_hi:
            return any(lo <= zlo and hi > zhi for lo, hi in PLAYER_AIR[p][q])
        return any(lo <= zlo and hi >= zhi for lo, hi in PLAYER_AIR[p][q])

    def _first_tele_hit(ci, cj, zlo, zhi, ref_z):
        """Return `(hit, dests)` for triggers in `TELE_BY_COL[(ci, cj)]` overlapping `(zlo, zhi)`,
        picking the highest trigger relative to `ref_z` (first-trigger precedence)."""
        tvols = TELE_BY_COL.get((ci, cj))
        if not tvols:
            return False, None
        hits = [
            ((tz1 > ref_z, min(tz1, ref_z)), dst)
            for _tidx, tz0, tz1, dst in tvols
            if tz0 < zhi and tz1 > zlo
        ]
        if not hits:
            return False, None
        first = max(k_ for k_, _ in hits)
        return True, {dst for k_, dst in hits if k_ == first}

    def _slide_down_buttress(si, sj, sz, origin, *, check_tele=False, tele_hits=None):
        """Follow steep buttress stand-in tops one-way downhill from (si, sj, sz) to
        the first real floor cell(s) in `nodes` with clear headroom along the slide."""
        if _hazard_band(si, sj, sz, max(sz, origin[2]) + head_h):
            return []
        if check_tele and TELE_BY_COL:
            s_hi = next((hi for lo, hi in PLAYER_AIR[si][sj] if lo == sz), max(sz, origin[2]) + head_h)
            hit, dests = _first_tele_hit(si, sj, sz, min(max(sz, origin[2]) + head_h, s_hi), origin[2])
            if hit:
                if tele_hits is not None and len(dests) == 1:
                    dst = next(iter(dests))
                    if dst in nodes and dst not in tele_hits:
                        tele_hits.append(dst)
                return []
        seen_s = {(si, sj, sz)}
        q_s = deque([(si, sj, sz, origin[2])])
        landed = []
        landed_set = set()
        while q_s:
            ci, cj, cz, prev_z = q_s.popleft()
            for ox, oy in buttress_fake_tops.get((ci, cj, cz), ()):
                ni, nj = ci + ox, cj + oy
                if not (0 <= ni < NX and 0 <= nj < NY):
                    continue
                span = next(
                    ((lo, hi) for lo, hi in PLAYER_AIR[ni][nj] if lo <= cz and hi > prev_z + head_h),
                    None,
                )
                if span is None:
                    continue
                nz, n_hi = span
                if nz <= BOT:
                    continue
                if _hazard_band(ni, nj, nz, cz + head_h):
                    continue
                cand = (ni, nj, nz)
                if cand in buttress_fake_tops:
                    if check_tele and TELE_BY_COL:
                        hit, dests = _first_tele_hit(ni, nj, nz, min(cz + head_h, n_hi), cz)
                        if hit:
                            if tele_hits is not None and len(dests) == 1:
                                dst = next(iter(dests))
                                if dst in nodes and dst not in tele_hits:
                                    tele_hits.append(dst)
                            continue
                    if cand not in seen_s:
                        seen_s.add(cand)
                        q_s.append((ni, nj, nz, cz))
                elif cand in nodes and cand != origin and cand not in landed_set:
                    if _clear_band(ni + ox, nj + oy, nz, nz + head_h):
                        landed_set.add(cand)
                        landed.append(cand)
        return landed

    push_meta = d.get('push_meta') if isinstance(d.get('push_meta'), dict) else {}
    for pidx, (r, z, dx, dy, dz, ang) in enumerate(d.get('pushes', [])):
        pm_ = push_meta.get(str(pidx)) or push_meta.get(pidx) or {}
        try:
            psf_ = int(float(pm_.get('spawnflags', 0) or 0))
        except (TypeError, ValueError):
            psf_ = 0
        # Skip NOT_DEATHMATCH (2048) and PUSH_ONCE (1) in non-SP modes (matching trigger_push
        # in d['triggers'] and vprofile.py: PUSH_ONCE removes itself on first touch).
        if mode != 'sp' and (psf_ & (1 | 2048)):
            continue
        dest = (int((dx - XMIN) // C), int((dy - YMIN) // C), dz)
        for i in range(int((r[0] - XMIN) // C), int((r[2] - XMIN) // C)):
            for j in range(int((r[1] - YMIN) // C), int((r[3] - YMIN) // C)):
                TELEPORTS[(i, j, z)] = dest
                PUSH_MAP[(i, j, z)] = dest
                if dest in nodes and (i, j, z) != dest:
                    lst = PUSH_EDGES.setdefault((i, j, z), [])
                    if dest not in lst:
                        lst.append(dest)

    # Also count every trigger_push in d['triggers'] (not just jumppad() entries in d['pushes']):
    # use an explicit landing point ('dest' / 'landing') when present; otherwise simulate the
    # launch against PLAYER_AIR as vprofile.py does, including chained trigger_push volumes.
    hull_half = float(-gspec.standing_box.mins[0]) if gspec is not None else 16.0
    hull_z = float(-gspec.standing_box.mins[2]) if gspec is not None else 24.0
    hull_top = float(gspec.standing_box.maxs[2]) if gspec is not None else 32.0
    push_default_speed = float(gspec.push_default_speed) if gspec is not None else 1000.0
    push_max_vel = float(gspec.max_velocity) if gspec is not None else 2000.0
    push_gravity = float(sp_gravity) if mode == 'sp' else (float(gspec.gravity) if gspec is not None else DEFAULT_SP_GRAVITY)
    push_unground_vz = 180.0
    push_friction = float(gspec.friction) if gspec is not None else (6.0 if is_q2 else 4.0)
    push_stopspeed = float(gspec.stop_speed) if gspec is not None else 100.0
    push_warnings = []

    def _parse_trigger_push_vel(keys):
        try:
            sp_key = float(keys.get('speed') or 0)
        except (TypeError, ValueError):
            sp_key = 0.0
        if sp_key <= 0.0:
            sp_key = push_default_speed
        sp = sp_key * 10.0
        raw_angles = keys.get('angles')
        if raw_angles is not None and (not isinstance(raw_angles, str) or raw_angles.strip()):
            try:
                if isinstance(raw_angles, (list, tuple)):
                    parts = [float(v) for v in raw_angles]
                else:
                    parts = [float(v) for v in str(raw_angles).split()]
                p = parts[0] if len(parts) >= 1 else 0.0
                yw = parts[1] if len(parts) >= 2 else 0.0
                rl = parts[2] if len(parts) >= 3 else 0.0
            except (TypeError, ValueError):
                p, yw, rl = 0.0, 0.0, 0.0
            # Q1/KTX InitTrigger and Q2 InitTrigger skip SetMovedir when angles == (0, 0, 0),
            # leaving movedir = (0, 0, 0) so the trigger stops the player (use angle=360 for east).
            if p == 0.0 and yw == 0.0 and rl == 0.0:
                return (0.0, 0.0, 0.0)
            if p == 0.0 and rl == 0.0 and yw in (-1.0, -2.0):
                p, yw = (-90.0, 0.0) if yw == -1.0 else (90.0, 0.0)
        else:
            try:
                a = float(keys.get('angle', 0) or 0)
            except (TypeError, ValueError):
                a = 0.0
            if a == 0.0:
                return (0.0, 0.0, 0.0)
            p, yw = (-90.0, 0.0) if a == -1.0 else (90.0, 0.0) if a == -2.0 else (0.0, a)
        pr, yr = math.radians(-p), math.radians(yw)
        vx = max(-push_max_vel, min(push_max_vel, math.cos(pr) * math.cos(yr) * sp))
        vy = max(-push_max_vel, min(push_max_vel, math.cos(pr) * math.sin(yr) * sp))
        vz = max(-push_max_vel, min(push_max_vel, math.sin(pr) * sp))
        return (vx, vy, vz)

    def _parse_trigger_push_landing(tr):
        raw = tr.get('dest') if tr.get('dest') is not None else tr.get('landing')
        if isinstance(raw, (list, tuple)) and len(raw) >= 3:
            try:
                dx_, dy_, dz_ = float(raw[0]), float(raw[1]), float(raw[2])
                if all(math.isfinite(v) for v in (dx_, dy_, dz_)):
                    return (dx_, dy_, dz_)
            except (TypeError, ValueError):
                return None
        return None

    trig_pushes = []
    for tr_p in (d.get('triggers') or ()):
        if not isinstance(tr_p, dict) or tr_p.get('classname') != 'trigger_push':
            continue
        if 'rect' not in tr_p or 'z0' not in tr_p or 'z1' not in tr_p:
            continue
        pkeys = tr_p.get('keys') or {}
        try:
            psf = int(float(pkeys.get('spawnflags', 0) or 0))
        except (TypeError, ValueError):
            psf = 0
        # Skip NOT_DEATHMATCH (2048) and PUSH_ONCE (1) in non-SP modes: Q1 triggers.qc and
        # Q2 g_trigger.c remove PUSH_ONCE triggers on first touch, so they are not permanent
        # multiplayer/race routes.
        if mode != 'sp' and (psf & (1 | 2048)):
            continue
        pr_rect = tr_p['rect']
        if not isinstance(pr_rect, (list, tuple)) or len(pr_rect) < 4:
            continue
        bx0, by0, bx1, by1 = float(pr_rect[0]), float(pr_rect[1]), float(pr_rect[2]), float(pr_rect[3])
        bz0, bz1 = float(tr_p['z0']), float(tr_p['z1'])
        if bx1 <= bx0 or by1 <= by0 or bz1 <= bz0:
            continue
        trig_pushes.append((
            bx0, by0, bz0, bx1, by1, bz1,
            _parse_trigger_push_vel(pkeys),
            None if tr_p.get('simulate') else _parse_trigger_push_landing(tr_p),
        ))

    if trig_pushes:
        push_nodes_by_col = {}
        for ni_, nj_, nf_ in nodes:
            push_nodes_by_col.setdefault((ni_, nj_), []).append(nf_)
        for fl_ in push_nodes_by_col.values():
            fl_.sort()
        push_fakes_by_col = {}
        for fi_, fj_, ff_ in buttress_fake_tops:
            if any(lo_ == ff_ for lo_, _hi in PLAYER_AIR[fi_][fj_]):
                push_fakes_by_col.setdefault((fi_, fj_), []).append(ff_)
        for fl_ in push_fakes_by_col.values():
            fl_.sort()

        def _push_hull_solid(px, py, pz):
            eps = 1e-4
            i0_ = int(math.floor((px - hull_half + eps - XMIN) / C))
            i1_ = int(math.ceil((px + hull_half - eps - XMIN) / C))
            j0_ = int(math.floor((py - hull_half + eps - YMIN) / C))
            j1_ = int(math.ceil((py + hull_half - eps - YMIN) / C))
            if i0_ < 0 or i1_ > NX or j0_ < 0 or j1_ > NY:
                return True
            fz_ = pz - hull_z
            hz_ = pz + hull_top
            for ci_ in range(i0_, i1_):
                col_air = PLAYER_AIR[ci_]
                for cj_ in range(j0_, j1_):
                    if not any(lo_ <= fz_ + eps and hi_ >= hz_ - eps for lo_, hi_ in col_air[cj_]):
                        return True
            return False

        def _in_trig_push(px, py, pz):
            hit = None
            for bx0_, by0_, bz0_, bx1_, by1_, bz1_, v0_, _exp_ in trig_pushes:
                if (bx0_ - hull_half <= px <= bx1_ + hull_half
                        and by0_ - hull_half <= py <= by1_ + hull_half
                        and bz0_ - hull_top <= pz <= bz1_ + hull_z):
                    hit = v0_
            return hit

        def _push_land_near(px, py, pz):
            """Floor cell a launch landing at (px, py, pz) ends up on: the nearest real floor, or the
            foot of the slope when the hull came down on a steep buttress stand-in top."""
            best, best_key = _push_node_near(px, py, pz, with_key=True)
            fake, fake_key = (
                _push_node_near(px, py, pz, push_fakes_by_col, with_key=True)
                if push_fakes_by_col else (None, None)
            )
            if fake is None or (best is not None and (best[2] >= fake[2] or best_key <= fake_key)):
                return best
            return next(iter(_slide_down_buttress(*fake, fake)), None)

        def _push_node_near(px, py, pz, by_col=None, *, with_key=False):
            feet = pz - hull_z
            ci, cj = int((px - XMIN) // C), int((py - YMIN) // C)
            best = None
            best_key = None
            for di, dj in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)):
                fl_ = (push_nodes_by_col if by_col is None else by_col).get((ci + di, cj + dj))
                if not fl_:
                    continue
                cand_f = None
                for f_ in fl_:
                    if f_ <= feet + 12.5:
                        cand_f = f_
                    else:
                        break
                if cand_f is not None and feet - cand_f < 96.0:
                    key = (abs(feet - cand_f), abs(di) + abs(dj))
                    if best_key is None or key < best_key:
                        best_key = key
                        best = (ci + di, cj + dj, cand_f)
            return (best, best_key) if with_key else best

        def _push_src_nodes(bx0_, by0_, bz0_, bx1_, by1_, bz1_):
            def _scan(pad_xy):
                i0_ = max(0, int(math.floor((bx0_ - pad_xy - XMIN) / C)))
                i1_ = min(NX, int(math.ceil((bx1_ + pad_xy - XMIN) / C)))
                j0_ = max(0, int(math.floor((by0_ - pad_xy - YMIN) / C)))
                j1_ = min(NY, int(math.ceil((by1_ + pad_xy - YMIN) / C)))
                out_s = []
                for ci_ in range(i0_, i1_):
                    cx_ = XMIN + ci_ * C + C / 2.0
                    if not (bx0_ - pad_xy - 1e-6 <= cx_ <= bx1_ + pad_xy + 1e-6):
                        continue
                    for cj_ in range(j0_, j1_):
                        cy_ = YMIN + cj_ * C + C / 2.0
                        if not (by0_ - pad_xy - 1e-6 <= cy_ <= by1_ + pad_xy + 1e-6):
                            continue
                        for f_ in push_nodes_by_col.get((ci_, cj_), ()):
                            if bz0_ < f_ + head_h and f_ < bz1_:
                                out_s.append((ci_, cj_, f_))
                return out_s

            def _scan_drop_in(pad_xy):
                in_m = hull_half
                cands = _scan(pad_xy)
                out_d = []
                for ci_, cj_, f_ in cands:
                    cx_ = XMIN + ci_ * C + C / 2.0
                    cy_ = YMIN + cj_ * C + C / 2.0
                    if bx0_ - 1e-6 <= cx_ <= bx1_ + 1e-6 and by0_ - 1e-6 <= cy_ <= by1_ + 1e-6:
                        out_d.append((ci_, cj_, f_))
                        continue
                    tx_ = (max(bx0_ + in_m, min(bx1_ - in_m, cx_))
                           if (bx1_ - bx0_ >= 2.0 * in_m) else (bx0_ + bx1_) / 2.0)
                    ty_ = (max(by0_ + in_m, min(by1_ - in_m, cy_))
                           if (by1_ - by0_ >= 2.0 * in_m) else (by0_ + by1_) / 2.0)
                    pz_ = float(f_) + hull_z + 0.5
                    if not _push_hull_solid(tx_, ty_, pz_) and _push_horiz_clear(cx_, cy_, tx_, ty_, pz_):
                        out_d.append((ci_, cj_, f_))
                return out_d

            res_s = _scan(0.0)
            if res_s:
                seen_s = set(res_s)
                for node_ in _scan_drop_in(C / 2.0):
                    if node_ not in seen_s:
                        seen_s.add(node_)
                        res_s.append(node_)
                return res_s
            res_b = _scan(C / 2.0)
            if res_b:
                return res_b
            return _scan_drop_in(hull_half + C / 2.0)

        def _push_horiz_clear(x0_, y0_, x1_, y1_, pz_):
            dist_ = math.hypot(x1_ - x0_, y1_ - y0_)
            steps_ = max(1, int(math.ceil(dist_ / 8.0)))
            return all(
                not _push_hull_solid(
                    x0_ + (x1_ - x0_) * t_ / steps_,
                    y0_ + (y1_ - y0_) * t_ / steps_,
                    pz_,
                )
                for t_ in range(steps_ + 1)
            )

        def _push_vert_clear(px_, py_, pz0_, pz1_):
            dist_ = abs(pz1_ - pz0_)
            steps_ = max(1, int(math.ceil(dist_ / 8.0)))
            return all(
                not _push_hull_solid(px_, py_, pz0_ + (pz1_ - pz0_) * t_ / steps_)
                for t_ in range(steps_ + 1)
            )

        def _push_in_hazard(px_, py_, pz_):
            ci_, cj_ = int((px_ - XMIN) // C), int((py_ - YMIN) // C)
            if not (0 <= ci_ < NX and 0 <= cj_ < NY):
                return False
            feet_ = pz_ - hull_z
            return _hazard_band(ci_, cj_, feet_, feet_ + 4.0)

        def _push_ground_z(px_, py_, pz_, probe_dn):
            if _push_hull_solid(px_, py_, pz_) or not _push_hull_solid(px_, py_, pz_ - probe_dn):
                return None
            ci_, cj_ = int((px_ - XMIN) // C), int((py_ - YMIN) // C)
            if not (0 <= ci_ < NX and 0 <= cj_ < NY):
                return None
            feet_ = pz_ - hull_z
            # Steep buttress stand-in tops (normal.z < 0.7) are not standable ground.
            if any(abs(ff_ - feet_) <= 2.0 for ff_ in push_fakes_by_col.get((ci_, cj_), ())):
                return None
            a_z, b_z = pz_ - probe_dn, pz_
            for _ in range(8):
                m_z = 0.5 * (a_z + b_z)
                if _push_hull_solid(px_, py_, m_z):
                    a_z = m_z
                else:
                    b_z = m_z
            return b_z

        def _push_try_step_up(px_, py_, pz_, nx_, ny_, nz_):
            """Try an engine STEPSIZE (18u) step-up from (px_, py_, pz_) to (nx_, ny_, nz_)
            (matching PM_GroundMove when grounded and Q2 PM_StepSlideMove when airborne)."""
            if _push_hull_solid(px_, py_, pz_ + 0.1):
                return None
            # Find highest clear Z within step_h above pz_
            up_z = pz_
            for d_ in range(1, int(step_h) + 1):
                if _push_hull_solid(px_, py_, pz_ + d_):
                    break
                up_z = pz_ + d_
            if up_z <= pz_ + 0.1:
                return None
            if _push_hull_solid(nx_, ny_, up_z) or not _push_horiz_clear(px_, py_, nx_, ny_, up_z):
                return None
            # Settle down onto the floor surface at (nx_, ny_) within step_h below up_z
            lo_z = up_z - float(step_h)
            if not _push_hull_solid(nx_, ny_, lo_z):
                return None
            # Bisect floor surface between lo_z (solid) and up_z (clear)
            a_z, b_z = lo_z, up_z
            for _ in range(10):
                m_z = 0.5 * (a_z + b_z)
                if _push_hull_solid(nx_, ny_, m_z):
                    a_z = m_z
                else:
                    b_z = m_z
            settle_z = b_z
            if settle_z <= nz_ + 0.1:
                return None
            if _push_in_hazard(nx_, ny_, settle_z):
                return None
            ci_, cj_ = int((nx_ - XMIN) // C), int((ny_ - YMIN) // C)
            feet_s = settle_z - hull_z
            if any(abs(ff_ - feet_s) <= 2.0 for ff_ in push_fakes_by_col.get((ci_, cj_), ())):
                return None
            return settle_z

        for bx0, by0, bz0, bx1, by1, bz1, v0, explicit in trig_pushes:
            src = _push_src_nodes(bx0, by0, bz0, bx1, by1, bz1)
            if not src:
                continue
            if explicit is not None:
                edx, edy, edz = explicit
                ei, ej = int((edx - XMIN) // C), int((edy - YMIN) // C)
                iz = int(round(edz))
                dest = (ei, ej, iz) if (ei, ej, iz) in nodes else next(
                    ((ei + di, ej + dj, iz)
                     for di, dj in ((0, 0), (-1, 0), (0, -1), (-1, -1), (1, 0), (0, 1), (1, 1), (-1, 1), (1, -1))
                     if (ei + di, ej + dj, iz) in nodes),
                    None,
                )
                if dest is None:
                    # Also resolve explicit coords slightly above a floor (e.g. +2u margin or
                    # +24u player-origin Z) within the same open PLAYER_AIR span.
                    best_k = None
                    for di, dj in ((0, 0), (-1, 0), (0, -1), (-1, -1), (1, 0), (0, 1), (1, 1), (-1, 1), (1, -1)):
                        ni_, nj_ = ei + di, ej + dj
                        if not (0 <= ni_ < NX and 0 <= nj_ < NY):
                            continue
                        for f_ in push_nodes_by_col.get((ni_, nj_), ()):
                            if not (f_ - 2.0 <= edz <= f_ + 32.0):
                                continue
                            if not any(lo_ <= f_ + 1e-6 and hi_ >= edz - 1e-6 for lo_, hi_ in PLAYER_AIR[ni_][nj_]):
                                continue
                            k_ = (abs(edz - f_), abs(di) + abs(dj))
                            if best_k is None or k_ < best_k:
                                best_k = k_
                                dest = (ni_, nj_, f_)
                if dest is not None:
                    for s in src:
                        _add_push_edge(s, dest)
                    continue

            src_set = set(src)
            f_start = min(f_ for _, _, f_ in src)
            cx, cy = (bx0 + bx1) / 2.0, (by0 + by1) / 2.0
            z_start = float(f_start) + hull_z + 0.5
            start_xy = None
            if not _push_hull_solid(cx, cy, z_start):
                start_xy = (cx, cy)
            else:
                cands = []
                for ox_ in (-16.0, -8.0, 0.0, 8.0, 16.0):
                    for oy_ in (-16.0, -8.0, 0.0, 8.0, 16.0):
                        tx_, ty_ = cx + ox_, cy + oy_
                        if (bx0 - hull_half <= tx_ <= bx1 + hull_half
                                and by0 - hull_half <= ty_ <= by1 + hull_half
                                and not _push_hull_solid(tx_, ty_, z_start)):
                            cands.append((math.hypot(tx_ - cx, ty_ - cy), tx_, ty_))
                for si_, sj_, sf_ in src:
                    if sf_ != f_start:
                        continue
                    tx_, ty_ = XMIN + si_ * C + C / 2.0, YMIN + sj_ * C + C / 2.0
                    if not _push_hull_solid(tx_, ty_, z_start):
                        cands.append((math.hypot(tx_ - cx, ty_ - cy), tx_, ty_))
                if cands:
                    cands.sort()
                    start_xy = (cands[0][1], cands[0][2])
            if start_xy is None:
                # Trigger overhangs a ledge edge by too little for a player to stand on the lower floor
                # that set f_start: search higher source floors for the nearest clear start (checking
                # the trigger center and local offsets first so overhanging launches stay centered).
                alt_cands = []
                for sf_ in sorted({f_ for _, _, f_ in src if f_ > f_start}):
                    tz_ = float(sf_) + hull_z + 0.5
                    if not _push_hull_solid(cx, cy, tz_):
                        g_pri = 0 if _push_ground_z(cx, cy, tz_, 2.0) is not None else 1
                        if g_pri == 0:
                            f_start, start_xy, z_start = sf_, (cx, cy), tz_
                            break
                        alt_cands.append((g_pri, 0.0, sf_, cx, cy))
                    for ox_ in (-16.0, -8.0, 0.0, 8.0, 16.0):
                        for oy_ in (-16.0, -8.0, 0.0, 8.0, 16.0):
                            tx_, ty_ = cx + ox_, cy + oy_
                            if (bx0 - hull_half <= tx_ <= bx1 + hull_half
                                    and by0 - hull_half <= ty_ <= by1 + hull_half
                                    and not _push_hull_solid(tx_, ty_, tz_)):
                                g_pri = 0 if _push_ground_z(tx_, ty_, tz_, 2.0) is not None else 1
                                alt_cands.append((g_pri, round(math.hypot(tx_ - cx, ty_ - cy), 3), sf_, tx_, ty_))
                if start_xy is None:
                    for si_, sj_, sf_ in src:
                        if sf_ <= f_start:
                            continue
                        tx_, ty_ = XMIN + si_ * C + C / 2.0, YMIN + sj_ * C + C / 2.0
                        tz_ = float(sf_) + hull_z + 0.5
                        if not _push_hull_solid(tx_, ty_, tz_):
                            g_pri = 0 if _push_ground_z(tx_, ty_, tz_, 2.0) is not None else 1
                            alt_cands.append((g_pri, round(math.hypot(tx_ - cx, ty_ - cy), 3), sf_, tx_, ty_))
                    if alt_cands:
                        _, _, f_start, tx_, ty_ = min(alt_cands)
                        start_xy = (tx_, ty_)
                        z_start = float(f_start) + hull_z + 0.5
            if start_xy is None:
                continue

            def _upstream_ledge_start(min_f=None):
                """Grounded upstream source cell at floor >= min_f (each at its own z), or None."""
                hspd0 = math.hypot(v0[0], v0[1])
                if hspd0 <= 1e-3:
                    return None
                floor_lo = bz0 - 16.0 if min_f is None else max(bz0 - 16.0, min_f)
                ux_, uy_ = v0[0] / hspd0, v0[1] / hspd0
                up_cands = []
                for si_, sj_, sf_ in src:
                    if sf_ < floor_lo:
                        continue
                    tx_, ty_ = XMIN + si_ * C + C / 2.0, YMIN + sj_ * C + C / 2.0
                    tz_ = float(sf_) + hull_z + 0.5
                    along = (tx_ - cx) * ux_ + (ty_ - cy) * uy_
                    if (along >= -1.0 or _push_hull_solid(tx_, ty_, tz_)
                            or _push_ground_z(tx_, ty_, tz_, 2.0) is None
                            or _in_trig_push(tx_, ty_, tz_) is None
                            or not _push_horiz_clear(tx_, ty_, cx, cy, tz_)):
                        continue
                    lat = round(abs((ty_ - cy) * ux_ - (tx_ - cx) * uy_), 3)
                    up_cands.append((lat, -along, tx_, ty_, tz_))
                return min(up_cands)[2:] if up_cands else None

            starts = [(start_xy[0], start_xy[1], z_start)]
            if _push_ground_z(start_xy[0], start_xy[1], z_start, 2.0) is None:
                up_s = _upstream_ledge_start()
                if up_s is not None:
                    starts = [up_s]
            elif v0[2] <= push_unground_vz:
                up_s = _upstream_ledge_start(min_f=float(f_start) + step_h + 1e-3)
                if up_s is not None:
                    # Pinned on a trench floor under a gap tunnel: also try the ledge above it.
                    starts.append(up_s)
            first_land_res = None
            for start_idx, start_pos in enumerate(starts):
                px, py, pz = start_pos
                vx, vy, vz = v0
                land = None
                max_pz = pz
                moved_xy = False
                was_airborne = False
                push_ground_probe = 0.25 if is_q2 else 1.0
                for tick_ in range(600):
                    pv = _in_trig_push(px, py, pz)
                    if pv is not None:
                        vx, vy, vz = pv
                    if _push_in_hazard(px, py, pz):
                        break
                    # CDEFG-229: QW/Q2 PM_CatagorizePosition — grounded player stays grounded unless
                    # velocity[2] > 180; mid-air entries apply vz normally.
                    probe_dn = 0.75 if tick_ == 0 else push_ground_probe
                    g_z = (
                        _push_ground_z(px, py, pz, probe_dn)
                        if (vz <= push_unground_vz and not (was_airborne and vz < -1.0))
                        else None
                    )
                    if g_z is not None:
                        pz = g_z
                        vz = 0.0
                        spd = math.hypot(vx, vy)
                        if pv is None:
                            if spd < 1.0:
                                land = _push_land_near(px, py, pz)
                                break
                            ctrl = push_stopspeed if spd < push_stopspeed else spd
                            new_spd = max(0.0, spd - ctrl * push_friction * 0.01)
                            if new_spd < 1.0:
                                land = _push_land_near(px, py, pz)
                                break
                            scale = new_spd / spd
                            vx *= scale
                            vy *= scale
                        elif spd >= 1.0:
                            ctrl = push_stopspeed if spd < push_stopspeed else spd
                            new_spd = max(0.0, spd - ctrl * push_friction * 0.01)
                            scale = new_spd / spd
                            vx *= scale
                            vy *= scale
                        if abs(vx) > 1e-3 or abs(vy) > 1e-3:
                            moved_xy = True
                        else:
                            if pv is None:
                                land = _push_land_near(px, py, pz)
                            break
                        nx_, ny_, nz_ = px + vx * 0.01, py + vy * 0.01, pz
                        if _push_hull_solid(nx_, ny_, nz_):
                            step_z = _push_try_step_up(px, py, pz, nx_, ny_, nz_)
                            if step_z is not None:
                                px, py, pz = nx_, ny_, step_z
                                if pz > max_pz:
                                    max_pz = pz
                                continue
                            if pv is not None:
                                if abs(vx) >= abs(vy) and not _push_hull_solid(nx_, py, pz):
                                    vy = 0.0
                                    px = nx_
                                elif not _push_hull_solid(px, ny_, pz):
                                    vx = 0.0
                                    py = ny_
                                elif not _push_hull_solid(nx_, py, pz):
                                    vy = 0.0
                                    px = nx_
                                else:
                                    break
                            else:
                                land = _push_land_near(px, py, pz)
                                break
                        else:
                            px, py = nx_, ny_
                        if pz > max_pz:
                            max_pz = pz
                        continue

                    was_airborne = True
                    vz -= push_gravity * 0.01
                    nx_, ny_, nz_ = px + vx * 0.01, py + vy * 0.01, pz + vz * 0.01
                    if abs(vx) > 1e-3 or abs(vy) > 1e-3:
                        moved_xy = True
                    if _push_hull_solid(nx_, ny_, nz_):
                        vert_hit = _push_hull_solid(px, py, nz_)
                        # Q2-only 18u airborne step-up (PM_StepSlideMove in pmove.c; never in Q1/QW).
                        if is_q2 and (abs(vx) > 1e-3 or abs(vy) > 1e-3) and (
                                not vert_hit or _push_hull_solid(nx_, ny_, pz)):
                            step_z = _push_try_step_up(px, py, pz, nx_, ny_, nz_)
                            if step_z is not None:
                                px, py, pz = nx_, ny_, step_z
                                if pz > max_pz:
                                    max_pz = pz
                                if vz < 0.0 and _in_trig_push(px, py, pz) is None:
                                    land = _push_land_near(px, py, pz)
                                    break
                                continue
                        if vert_hit and vz < 0.0 and _in_trig_push(nx_, ny_, nz_) is None:
                            if _push_in_hazard(px, py, pz) or _push_in_hazard(px, py, nz_):
                                break
                            land = _push_land_near(px, py, pz)
                            break
                        if vert_hit:
                            vz = 0.0
                            if not _push_hull_solid(nx_, ny_, pz):
                                px, py = nx_, ny_
                            elif pv is not None:
                                if abs(vx) >= abs(vy) and not _push_hull_solid(nx_, py, pz):
                                    vy = 0.0
                                    px = nx_
                                elif not _push_hull_solid(px, ny_, pz):
                                    vx = 0.0
                                    py = ny_
                                elif not _push_hull_solid(nx_, py, pz):
                                    vy = 0.0
                                    px = nx_
                                else:
                                    vx = vy = 0.0
                        elif pv is not None:
                            if abs(vx) >= abs(vy) and not _push_hull_solid(nx_, py, nz_):
                                vy = 0.0
                                px, pz = nx_, nz_
                            elif not _push_hull_solid(px, ny_, nz_):
                                vx = 0.0
                                py, pz = ny_, nz_
                            elif not _push_hull_solid(nx_, py, nz_):
                                vy = 0.0
                                px, pz = nx_, nz_
                            else:
                                vx = vy = 0.0
                                pz = nz_
                        else:
                            # Advance flush to the vertical wall before dropping down its face so
                            # narrow hazard pools at the wall foot aren't bypassed by a coarse tick.
                            lo_t, hi_t = 0.0, 1.0
                            for _ in range(6):
                                mt = 0.5 * (lo_t + hi_t)
                                if _push_hull_solid(px + (nx_ - px) * mt, py + (ny_ - py) * mt, pz):
                                    hi_t = mt
                                else:
                                    lo_t = mt
                            wx_, wy_ = px + (nx_ - px) * lo_t, py + (ny_ - py) * lo_t
                            vx = vy = 0.0
                            if not _push_hull_solid(wx_, wy_, nz_):
                                px, py, pz = wx_, wy_, nz_
                            else:
                                px, py = wx_, wy_
                        if pz > max_pz:
                            max_pz = pz
                        continue
                    px, py, pz = nx_, ny_, nz_
                    if pz > max_pz:
                        max_pz = pz
                if land is not None and land not in src_set:
                    if (start_idx == 0 and len(starts) > 1
                            and f_start < bz0 - 16.0 and land[2] <= f_start + step_h):
                        first_land_res = (land, max_pz, moved_xy)
                        continue
                    if first_land_res is not None and land[2] <= f_start + step_h:
                        land, max_pz, moved_xy = first_land_res
                    break
                if first_land_res is not None:
                    land, max_pz, moved_xy = first_land_res

            if land is not None and land not in src_set:
                for s in src:
                    _add_push_edge(s, land)
            elif land is None and not moved_xy and max_pz - hull_z > f_start + step_h:
                # Purely vertical lift (e.g. angle=-1) with no redirect trigger: player rides up to
                # apex_feet and can step/air-move onto unobstructed ledges immediately bordering
                # the lift shaft at floor height <= apex_feet.
                apex_feet = max_pz - hull_z
                sx, sy = start_xy
                max_pad_l = 96.0
                li0 = max(0, int(math.floor((bx0 - max_pad_l - XMIN) / C)))
                li1 = min(NX, int(math.ceil((bx1 + max_pad_l - XMIN) / C)))
                lj0 = max(0, int(math.floor((by0 - max_pad_l - YMIN) / C)))
                lj1 = min(NY, int(math.ceil((by1 + max_pad_l - YMIN) / C)))
                ledge_cands = set()
                for ci_ in range(li0, li1):
                    lx_ = XMIN + ci_ * C + C / 2.0
                    dx_out = max(0.0, bx0 - lx_, lx_ - bx1)
                    if dx_out > max_pad_l + 1e-6:
                        continue
                    for cj_ in range(lj0, lj1):
                        ly_ = YMIN + cj_ * C + C / 2.0
                        dy_out = max(0.0, by0 - ly_, ly_ - by1)
                        if dy_out > max_pad_l + 1e-6:
                            continue
                        d_out = math.hypot(dx_out, dy_out)
                        for lf_ in push_nodes_by_col.get((ci_, cj_), ()):
                            if lf_ <= f_start + step_h or lf_ > apex_feet + 1e-3:
                                continue
                            excess_z = max(0.0, apex_feet - lf_)
                            t_dn = math.sqrt(2.0 * excess_z / max(1.0, push_gravity))
                            reach_xy = min(max_pad_l, 32.0 + 150.0 * t_dn)
                            if d_out > reach_xy + 1e-6:
                                continue
                            cand = (ci_, cj_, lf_)
                            pz_land = float(lf_) + hull_z + 0.1
                            # For cells flush against a doorway/shaft side wall (e.g. a 32u-wide
                            # opening), allow shifting the target origin up to 8u toward the shaft
                            # centerline while staying within the cell's footprint.
                            target_pts = [(lx_, ly_)]
                            if _push_hull_solid(lx_, ly_, pz_land):
                                for ox_ in (0.0, -8.0, 8.0):
                                    for oy_ in (0.0, -8.0, 8.0):
                                        if ox_ == 0.0 and oy_ == 0.0:
                                            continue
                                        tx_, ty_ = lx_ + ox_, ly_ + oy_
                                        if not _push_hull_solid(tx_, ty_, pz_land):
                                            target_pts.append((tx_, ty_))
                            ok_step = False
                            for tx_, ty_ in target_pts:
                                px_in = max(bx0 + hull_half, min(bx1 - hull_half, tx_)) if (bx1 - bx0 >= 2.0 * hull_half) else sx
                                py_in = max(by0 + hull_half, min(by1 - hull_half, ty_)) if (by1 - by0 >= 2.0 * hull_half) else sy
                                if (_push_horiz_clear(sx, sy, px_in, py_in, pz_land)
                                        and _push_horiz_clear(px_in, py_in, tx_, ty_, pz_land)):
                                    ok_step = True
                                    break
                                if apex_feet > lf_ + 1.0:
                                    pz_hi = min(max_pz - 0.1, float(lf_) + hull_z + 32.0)
                                    if (pz_hi > pz_land
                                            and _push_horiz_clear(sx, sy, px_in, py_in, pz_hi)
                                            and _push_horiz_clear(px_in, py_in, tx_, ty_, pz_hi)
                                            and _push_vert_clear(tx_, ty_, pz_hi, pz_land)):
                                        ok_step = True
                                        break
                            if ok_step:
                                ledge_cands.add(cand)
                # Pick one closest representative landing node per 4-connected ledge component
                seen_l = set()
                for c0 in sorted(ledge_cands):
                    if c0 in seen_l:
                        continue
                    comp_l = []
                    lq = deque([c0])
                    seen_l.add(c0)
                    while lq:
                        u_ = lq.popleft()
                        comp_l.append(u_)
                        ui_, uj_, uf_ = u_
                        for di_, dj_ in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                            v_ = (ui_ + di_, uj_ + dj_, uf_)
                            if v_ in ledge_cands and v_ not in seen_l:
                                seen_l.add(v_)
                                lq.append(v_)
                    rep = min(
                        comp_l,
                        key=lambda n_: math.hypot((XMIN + n_[0] * C + C / 2.0) - sx, (YMIN + n_[1] * C + C / 2.0) - sy),
                    )
                    for s in src:
                        if s != rep:
                            _add_push_edge(s, rep)

        # CDEFG-252: flag straight-up push_volumes within < 32u horizontally of an elevated drop-off
        # ledge (z_ledge in (z0 + 48, z1]) where trigger_push_touch zeros horizontal velocity and
        # snags walk-offs / mid-height drops. Angled pushes/redirects carry horizontal velocity and
        # are skipped; a flush top deck (z_ledge == z1) directly topped by an angled redirect brush
        # is also exempt while mid-height drop-offs (z_ledge < z1) still warn.
        for bx0, by0, bz0, bx1, by1, bz1, v0, _explicit in trig_pushes:
            if math.hypot(v0[0], v0[1]) > 1e-3 or v0[2] <= 0.0 or bz1 <= bz0 + 48.0:
                continue
            si0 = max(0, int(math.floor((bx0 - 32.0 - XMIN) / C)))
            si1 = min(NX, int(math.ceil((bx1 + 32.0 - XMIN) / C)))
            sj0 = max(0, int(math.floor((by0 - 32.0 - YMIN) / C)))
            sj1 = min(NY, int(math.ceil((by1 + 32.0 - YMIN) / C)))
            snag_zs = {}
            for ci_ in range(si0, si1):
                cx0_ = XMIN + ci_ * C
                cx1_ = cx0_ + C
                dx_e = max(0.0, bx0 - cx1_, cx0_ - bx1)
                if dx_e >= 32.0 - 1e-6:
                    continue
                lx_ = cx0_ + C / 2.0
                for cj_ in range(sj0, sj1):
                    cy0_ = YMIN + cj_ * C
                    cy1_ = cy0_ + C
                    dy_e = max(0.0, by0 - cy1_, cy0_ - by1)
                    dist_e = math.hypot(dx_e, dy_e)
                    if dist_e >= 32.0 - 1e-6:
                        continue
                    ly_ = cy0_ + C / 2.0
                    for lf_ in push_nodes_by_col.get((ci_, cj_), ()):
                        if not (bz0 + 48.0 < lf_ <= bz1 + 1e-6):
                            continue
                        tx_ = (max(bx0 + hull_half, min(bx1 - hull_half, lx_))
                               if (bx1 - bx0 >= 2.0 * hull_half) else (bx0 + bx1) / 2.0)
                        ty_ = (max(by0 + hull_half, min(by1 - hull_half, ly_))
                               if (by1 - by0 >= 2.0 * hull_half) else (by0 + by1) / 2.0)
                        if abs(lf_ - bz1) <= 1e-6 and any(
                            math.hypot(rv0_[0], rv0_[1]) > 1e-3
                            and rz0_ <= bz1 + 16.0 and rz1_ > bz1 + 1e-3
                            and rx0_ < tx_ + hull_half and rx1_ > tx_ - hull_half
                            and ry0_ < ty_ + hull_half and ry1_ > ty_ - hull_half
                            for rx0_, ry0_, rz0_, rx1_, ry1_, rz1_, rv0_, _ in trig_pushes
                        ):
                            continue
                        ti_ = int((tx_ - XMIN) // C)
                        tj_ = int((ty_ - YMIN) // C)
                        if not (0 <= ti_ < NX and 0 <= tj_ < NY):
                            continue
                        # Verify shaft interior actually drops below z_ledge (true drop-off) and
                        # no solid wall/railing separates the elevated ledge from the shaft.
                        if not any(lo_ < lf_ - 1.0 and hi_ >= lf_ + head_h - 1e-4 for lo_, hi_ in PLAYER_AIR[ti_][tj_]):
                            continue
                        pz_l = float(lf_) + hull_z + 0.5
                        if not _push_horiz_clear(lx_, ly_, tx_, ty_, pz_l):
                            continue
                        prev_d = snag_zs.get(lf_)
                        if prev_d is None or dist_e < prev_d:
                            snag_zs[lf_] = dist_e
            if snag_zs:
                zs_sorted = sorted(snag_zs)
                min_d = min(snag_zs.values())
                zs_str = ', '.join(f'{z_:g}' for z_ in zs_sorted)
                push_warnings.append(
                    f'straight-up push_volume ({bx0:g}, {by0:g})..({bx1:g}, {by1:g}) z={bz0:g}..{bz1:g} '
                    f'is {min_d:g}u (< 32u) from elevated drop-off ledge(s) at z={zs_str} '
                    f'(trigger_push_touch zeros horizontal velocity and snags walk-offs; '
                    f'lower z1 below the ledge, set back >= 32u, top flush z1 with a redirect, '
                    f'or use an angled jumppad())'
                )
    if is_q2:
        # Q2 tele_gate emits misc_teleporter flush in front of the wall (pad center at wall - sign * 32)
        tlist = d.get('teleports', [])
        for fixture in d.get('tele_fixtures', []):
            if fixture.get('shape', 'wall') != 'wall' or fixture.get('recess'):
                continue
            fidx = fixture.get('index')
            if fidx is None or not (0 <= fidx < len(tlist)):
                continue
            _r, fz, fdx, fdy, fdz, _fang = tlist[fidx][:6]
            dest = (int((fdx - XMIN) // C), int((fdy - YMIN) // C), fdz)
            normal_axis = 0 if fixture['side'].endswith('x') else 1
            sign = -1 if fixture['side'].startswith('-') else 1
            along = fixture['center'][1 - normal_axis]
            wall = fixture['center'][normal_axis]
            pad_n = wall - sign * 32
            tx, ty = (pad_n, along) if normal_axis == 0 else (along, pad_n)
            for i in range(int(math.floor((tx - 8 - XMIN) / C)), int(math.ceil((tx + 8 - XMIN) / C))):
                for j in range(int(math.floor((ty - 8 - YMIN) / C)), int(math.ceil((ty + 8 - YMIN) / C))):
                    TELEPORTS[(i, j, fz)] = dest
    for entry in d.get('misc_teleporters', []):
        tx, ty, tz, dx, dy, dz, _ang = _parse_misc_teleporter(entry)
        dest = (int((dx - XMIN) // C), int((dy - YMIN) // C), dz)
        for i in range(int(math.floor((tx - 8 - XMIN) / C)), int(math.ceil((tx + 8 - XMIN) / C))):
            for j in range(int(math.floor((ty - 8 - YMIN) / C)), int(math.ceil((ty + 8 - YMIN) / C))):
                TELEPORTS[(i, j, int(tz))] = dest

    def _jump_up_buttress(si, sj, sz, sh, di, dj, origin, top_here, step, custom_g, check_tele=False):
        """Follow a jump up/over low steep buttress stand-in tops from `origin` in
        direction `(di, dj)` to the first real floor cell(s) in `nodes`, checking
        peak height `<= z + step`, full headroom along the jump, and takeoff/landing
        hull clearance."""
        i, j, z = origin
        fdirs0 = buttress_fake_tops.get((si, sj, sz), ())
        if (di, dj) not in fdirs0 and (-di, -dj) not in fdirs0:
            return ()
        descending = (di, dj) in fdirs0 and (-di, -dj) not in fdirs0
        peak_z = max(z, sz)
        min_hi = min(top_here, sh)
        if min_hi <= peak_z + head_h:
            return ()
        if _hazard_band(si, sj, sz, peak_z + head_h):
            return ()
        crossed = [(si, sj, sz, sh)]
        max_steps = max(6, int(math.ceil(2.0 * step / C)) + 2)
        for k in range(2, max_steps + 1):
            ci, cj = i + k * di, j + k * dj
            if not (0 <= ci < NX and 0 <= cj < NY):
                return ()
            next_fake = None
            landed = []
            for lo, hi in PLAYER_AIR[ci][cj]:
                if lo <= BOT or lo > z + step:
                    continue
                new_peak = max(peak_z, lo)
                new_min_hi = min(min_hi, hi)
                if new_min_hi <= new_peak + head_h:
                    continue
                if _hazard_band(ci, cj, lo, new_peak + head_h):
                    continue
                cand = (ci, cj, lo)
                if cand in nodes:
                    landed.append((lo, new_peak))
                elif cand in buttress_fake_tops:
                    if next_fake is None or lo > next_fake[0]:
                        next_fake = (lo, hi, new_peak, new_min_hi)
            if landed:
                out_nodes = []
                for lo, final_peak in landed:
                    if final_peak > z:
                        z_band_lo = min(final_peak, z + step_h) if (custom_g and final_peak > z + step_h) else final_peak
                        if not (_clear_band(i - di, j - dj, z_band_lo, final_peak + head_h)
                                and _clear_band(i - 2 * di, j - 2 * dj, z_band_lo, final_peak + head_h)):
                            continue
                    if lo < final_peak:
                        # Jumping over a barrier onto a lower floor: require 32u landing
                        # clearance past the far edge (matching _slide_down_buttress).
                        if not _clear_band(ci + di, cj + dj, lo, lo + head_h):
                            continue
                    if check_tele and TELE_BY_COL:
                        land_dests = {
                            dst_ for _tidx, tz0_, tz1_, dst_ in TELE_BY_COL.get((ci, cj), ())
                            if tz0_ < lo + head_h and tz1_ > lo
                        }
                        if any(
                            any(
                                tz0 < mhi and tz1 > mlo
                                and tz0 < final_peak + head_h and tz1 > final_peak
                                and dst_ not in land_dests
                                for _tidx, tz0, tz1, dst_ in TELE_BY_COL.get((mi, mj), ())
                            )
                            for mi, mj, mlo, mhi in crossed
                        ):
                            continue
                    cand = (ci, cj, lo)
                    if cand != origin:
                        out_nodes.append(cand)
                return out_nodes
            if next_fake is not None:
                lo, f_hi, peak_z, min_hi = next_fake
                fdirs = buttress_fake_tops[(ci, cj, lo)]
                if (di, dj) not in fdirs and (-di, -dj) not in fdirs:
                    return ()
                is_uphill = (-di, -dj) in fdirs and (di, dj) not in fdirs
                is_downhill = (di, dj) in fdirs and (-di, -dj) not in fdirs
                if descending and is_uphill:
                    return ()
                if is_downhill:
                    descending = True
                crossed.append((ci, cj, lo, f_hi))
                continue
            return ()
        return ()

    def _neighbours_walk(n, step=step_h, max_gap=None, check_tele=False, gravity=None, tele_hits=None):
        i, j, z = n
        top_here = next((b for a, b in PLAYER_AIR[i][j] if a == z), None)
        if top_here is None:          # not a floor cell (e.g. a spawn placed inside solid)
            return
        g_eff = float(gravity) if gravity is not None else DEFAULT_SP_GRAVITY
        custom_g = abs(g_eff - DEFAULT_SP_GRAVITY) > 1e-6
        direct_yielded = None
        slide_yielded = None
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a2, b2 = i + di, j + dj
            if not (0 <= a2 < NX and 0 <= b2 < NY):
                continue
            for a, b in PLAYER_AIR[a2][b2]:
                if a <= BOT or a > z + step:
                    continue
                if b <= max(a, z) + head_h or top_here <= a + head_h:
                    continue
                is_fake = bool(buttress_fake_tops and (a2, b2, a) in buttress_fake_tops)
                drop_clear = True
                if a > z:
                    # Step/jump up: 32-wide hull needs >32u clear behind the riser at [a, a + head_h]
                    # (3 cells on the 16-grid: (i, j) already checked, plus 2 more behind it).
                    # For low-gravity climbs > step_h, require contiguous clearance from z+step_h to a+head_h
                    # so a ceiling slab between z and a cannot be jumped through.
                    z_band_lo = min(a, z + step_h) if (custom_g and a > z + step_h) else a
                    if not (_clear_band(i - di, j - dj, z_band_lo, a + head_h)
                            and _clear_band(i - 2 * di, j - 2 * dj, z_band_lo, a + head_h)):
                        continue
                elif a < z:
                    # Step/drop down: 32-wide hull stays at z until >32u past the upper edge
                    # (3 cells on the lower side: (a2, b2) already checked, plus 2 more past it).
                    drop_clear = (
                        _clear_band(i + 2 * di, j + 2 * dj, z, z + head_h)
                        and _clear_band(i + 3 * di, j + 3 * dj, z, z + head_h)
                    )
                    if not drop_clear and not (
                        is_fake and step > step_h and (-di, -dj) in buttress_fake_tops[(a2, b2, a)]
                    ):
                        continue
                if (a2, b2, a) in nodes:
                    if slide_yielded is not None and (a2, b2, a) in slide_yielded:
                        continue
                    if buttress_fake_tops:
                        if direct_yielded is None:
                            direct_yielded = set()
                        direct_yielded.add((a2, b2, a))
                    yield (a2, b2, a)
                elif is_fake:
                    if a <= z and drop_clear:
                        for m_slide in _slide_down_buttress(
                            a2, b2, a, n, check_tele=check_tele, tele_hits=tele_hits
                        ):
                            if direct_yielded is not None and m_slide in direct_yielded:
                                continue
                            if slide_yielded is None:
                                slide_yielded = set()
                            if m_slide not in slide_yielded:
                                slide_yielded.add(m_slide)
                                yield m_slide
                    if step > step_h and (a > z or (-di, -dj) in buttress_fake_tops[(a2, b2, a)]):
                        for m_jump in _jump_up_buttress(
                            a2, b2, a, b, di, dj, n, top_here, step, custom_g, check_tele=check_tele
                        ):
                            if direct_yielded is not None and m_jump in direct_yielded:
                                continue
                            if slide_yielded is None:
                                slide_yielded = set()
                            if m_jump not in slide_yielded:
                                slide_yielded.add(m_jump)
                                yield m_jump
        if custom_g and max_gap is None:
            jump_h_g = _sp_jump_height(g_eff)
            if jump_h_g > 0.0:
                h_ceil_takeoff = max(0.0, float(top_here) - float(z + head_h))
                rise_hi = max(8.0, jump_h_g) if g_eff < DEFAULT_SP_GRAVITY else min(8.0, jump_h_g)
                drop_lo = min(512.0, 128.0 * (DEFAULT_SP_GRAVITY / g_eff)) if g_eff < DEFAULT_SP_GRAVITY else 128.0
                max_h_any = _sp_max_gap(g_eff, base_gap=96.0, dz=-drop_lo, h_ceil=h_ceil_takeoff)
                max_dist = int(max_h_any // C)
                if max_dist >= 2:
                    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        mid_spans = []
                        h_ceil_min = h_ceil_takeoff
                        for dist in range(2, max_dist + 1):
                            mi, mj = i + (dist - 1) * di, j + (dist - 1) * dj
                            p, q = i + dist * di, j + dist * dj
                            if not (0 <= p < NX and 0 <= q < NY):
                                break
                            # Plain walkable floor at intermediate cell: walking covers it
                            if any(
                                z - 24 < lo <= z + step_h and hi > z + head_h
                                and (mi, mj, lo) not in buttress_fake_tops
                                for lo, hi in PLAYER_AIR[mi][mj]
                            ):
                                break
                            span = next(
                                (
                                    (lo, hi) for lo, hi in PLAYER_AIR[mi][mj]
                                    if hi > z + head_h and hi - lo > head_h and lo <= z + rise_hi
                                ),
                                None,
                            )
                            if span is None:
                                break
                            mid_spans.append(span)
                            h_ceil_min = min(h_ceil_min, float(span[1]) - float(z + head_h))
                            if h_ceil_min <= 0.0:
                                break
                            land = [
                                a for a, b in PLAYER_AIR[p][q]
                                if z - drop_lo <= a <= z + rise_hi and b - a > head_h and (p, q, a) in nodes
                            ]
                            for a in land:
                                if a > z and h_ceil_min <= (a - z) + 1e-6:
                                    continue
                                h_reach = _sp_max_gap(g_eff, base_gap=96.0, dz=(a - z), h_ceil=h_ceil_min)
                                if dist * C > h_reach + 1e-6:
                                    continue
                                arc_ok = True
                                for k in range(1, dist):
                                    air_lo, air_hi = mid_spans[k - 1]
                                    zf = _jump_arc_z(z, a, k / dist, g=g_eff, h_ceil=h_ceil_min)
                                    if zf < air_lo - 1e-6 or zf + head_h > air_hi + 1e-6:
                                        arc_ok = False
                                        break
                                if arc_ok:
                                    if slide_yielded is not None and (p, q, a) in slide_yielded:
                                        continue
                                    yield (p, q, a)
        elif step > step_h:
            # running jump across a real gap (floor at least 24 lower): up to 96u in arena mode,
            # or up to max_gap clear pit width (default 256u) in race mode for bhop / pre-strafe jumps.
            if max_gap is None:
                max_dist = 96 // C
                drop_lo = 128
                rise_hi = 8
            else:
                # Clear pit width between takeoff cell i and landing cell i + dist is (dist - 1) * C,
                # so a 256u pit spans 16 empty cells between takeoff and landing (dist = 17).
                max_dist = (int(max_gap // C) + 1) if max_gap >= C else 0
                drop_lo = 256
                rise_hi = 32
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                for dist in range(2, max_dist + 1):
                    p, q = i + dist * di, j + dist * dj
                    if not (0 <= p < NX and 0 <= q < NY):
                        break
                    land = [a for a, b in PLAYER_AIR[p][q] if z - drop_lo <= a <= z + rise_hi and b - a > head_h and (p, q, a) in nodes]
                    mid_air = []
                    for k in range(1, dist):
                        mi, mj = i + k * di, j + k * dj
                        span = next(
                            (
                                (lo, hi) for lo, hi in PLAYER_AIR[mi][mj]
                                if hi > z + head_h and (
                                    lo <= z - 24
                                    or (
                                        lo <= z + rise_hi
                                        and hi > lo + head_h
                                        and (mi, mj, lo) in buttress_fake_tops
                                    )
                                    or (
                                        check_tele and lo <= z and (
                                            (mi, mj, lo) in TELE_ONLY
                                            or any(tz0 < lo + head_h and tz1 > lo
                                                   for _tidx, tz0, tz1, _ in TELE_BY_COL.get((mi, mj), ()))
                                        )
                                    )
                                )
                            ),
                            None,
                        )
                        if span is None:
                            mid_air = None
                            break
                        mid_air.append(span)
                    if mid_air is None:
                        break
                    has_high_mid = any(air_lo > z for air_lo, _ in mid_air)
                    for a in land:
                        if has_high_mid and any(
                            air_lo > z and (
                                air_lo > a
                                or _jump_arc_z(z, a, k / dist) < air_lo - 1e-6
                            )
                            for k, (air_lo, _air_hi) in enumerate(mid_air, 1)
                        ):
                            continue
                        if check_tele and TELE_BY_COL:
                            land_dests = {
                                dst_ for _tidx, tz0_, tz1_, dst_ in TELE_BY_COL.get((p, q), ())
                                if tz0_ < a + HEAD and tz1_ > a
                            }
                            arc_end = a
                            if a < z:
                                # On a descending jump, _race_neigh_weighted() redirects to the
                                # highest trigger over the landing column; match its effective
                                # destination and target height so earlier triggers cannot be
                                # skipped by matching a lower floor trigger beneath a portal.
                                m_hi = next((b_ for a_, b_ in PLAYER_AIR[p][q] if a_ == a), z + HEAD)
                                z_lim = min(z + HEAD, m_hi)
                                over = [
                                    ((tz1_ > z, min(tz1_, z)), dst_)
                                    for _tidx, tz0_, tz1_, dst_ in TELE_BY_COL.get((p, q), ())
                                    if tz0_ < z_lim and tz1_ > a
                                ]
                                if over:
                                    top = max(k_ for k_, _ in over)
                                    land_dests = {dst_ for k_, dst_ in over if k_ == top}
                                    if len(land_dests) != 1:
                                        continue
                                    arc_end = top[1]
                            hit_tele = False
                            for k in range(1, dist):
                                mi, mj = i + k * di, j + k * dj
                                tvols = TELE_BY_COL.get((mi, mj))
                                if not tvols:
                                    continue
                                air_lo, air_hi = mid_air[k - 1]
                                zf = _jump_arc_z(z, arc_end, k / dist)
                                hit_land = False
                                for _tidx, tz0, tz1, _dst in tvols:
                                    if tz0 >= air_hi or tz1 <= air_lo:
                                        continue
                                    touched = (
                                        (tz0 < zf + HEAD and tz1 > zf)
                                        or (tz0 < z + HEAD and tz1 > z and air_hi < tz1 + HEAD)
                                    )
                                    if not touched:
                                        continue
                                    if _dst in land_dests:
                                        hit_land = True
                                    else:
                                        hit_tele = True
                                        break
                                if hit_tele:
                                    break
                                if hit_land:
                                    # First trigger touched wins: accept only when every trigger at
                                    # the landing spot shares one destination (no competing reset).
                                    hit_tele = len(land_dests) != 1
                                    break
                            if hit_tele:
                                continue
                        if slide_yielded is not None and (p, q, a) in slide_yielded:
                            continue
                        yield (p, q, a)

    def _swim_over_buttress(n, top_here, w_top, di, dj, *, check_tele=False, tele_hits=None):
        """Swim from `n` in direction `(di, dj)` across consecutive steep buttress stand-in tops
        to the first real floor cell in `nodes`: up a sloped bank, or (from a dry ledge, with
        `w_top=None`) across a flooded channel whose sloped banks leave no flat floor."""
        i, j, z = n
        prev_lo, prev_hi = z, top_here
        # Phases:
        #   'entry'  (w_top is None): descending dry entry slope into a flooded V-channel
        #   'wet'    (in water): swimming along/up submerged slope cells (local wt required)
        #   'emerge' (above waterline): climbing monotonically up the dry bank lip to `nodes`
        phase = 'entry' if w_top is None else 'wet'
        z_max = z if w_top is None else min(w_top, top_here - head_h) + 32
        k = 0
        while True:
            k += 1
            p, q = i + k * di, j + k * dj
            if not (0 <= p < NX and 0 <= q < NY):
                return None
            lo, hi = next(((lo, hi) for lo, hi in PLAYER_AIR[p][q]
                           if BOT < lo <= z_max and min(hi, prev_hi) > max(lo, prev_lo) + head_h), (None, None))
            if lo is None:
                return None
            if _hazard_band(p, q, min(lo, prev_lo), max(lo, prev_lo) + head_h):
                return None
            if (p, q, lo) in nodes:
                if phase == 'entry':
                    return None
                dry = (phase == 'emerge') or ((p, q, lo) not in water_nodes)
                if lo > prev_lo:
                    head = head_h + (WATERJUMP_HEADROOM_EXTRA if dry else 0.0)
                    if not all(_clear_band(i + m * di, j + m * dj, lo, lo + head, strict_hi=not dry)
                               for m in range(k - 3, k + 1)):
                        return None
                if lo < prev_lo and (p, q, lo) not in water_nodes and not _clear_band(p + di, q + dj, lo, lo + head_h):
                    return None
                return (p, q, lo)
            fdirs = buttress_fake_tops.get((p, q, lo))
            if not fdirs:
                return None
            # Dry slope cells must align with the buttress slope axis (downhill entry / uphill
            # emerge); submerged cells allow swimming in any direction (e.g. down a sloped canal).
            is_downhill = (di, dj) in fdirs
            is_uphill = (-di, -dj) in fdirs
            wt = water_top_at(p, q, lo, hi)
            if phase == 'entry':
                if wt is not None:
                    if lo > prev_lo:
                        return None
                    phase = 'wet'
                    w_top = wt
                    z_max = min(wt, hi - head_h) + 32
                else:
                    if not is_downhill or lo > prev_lo:
                        return None
            elif phase == 'wet':
                if wt is not None:
                    w_top = wt
                    z_max = min(wt, hi - head_h) + 32
                else:
                    if lo < w_top or not is_uphill or lo < prev_lo:
                        return None
                    if lo > prev_lo:
                        head = head_h + WATERJUMP_HEADROOM_EXTRA
                        if not all(_clear_band(i + m * di, j + m * dj, lo, lo + head, strict_hi=False)
                                   for m in range(k - 3, k + 1)):
                            return None
                    phase = 'emerge'
            else:
                if wt is not None or not is_uphill or lo < prev_lo:
                    return None
                if lo > prev_lo:
                    head = head_h + WATERJUMP_HEADROOM_EXTRA
                    if not all(_clear_band(i + m * di, j + m * dj, lo, lo + head, strict_hi=False)
                               for m in range(k - 3, k + 1)):
                        return None
            if check_tele and TELE_BY_COL:
                hit, dests = _first_tele_hit(p, q, lo, min(max(lo, prev_lo) + head_h, hi), prev_lo)
                if hit:
                    if tele_hits is not None and len(dests) == 1:
                        dst = next(iter(dests))
                        if dst in nodes and dst not in tele_hits:
                            tele_hits.append(dst)
                    return None
            prev_lo, prev_hi = lo, hi

    def _neighbours_swim(n, *, check_tele=False, tele_hits=None):
        w_top = water_nodes.get(n)
        if w_top is None and not buttress_fake_tops:
            return
        i, j, z = n
        top_here = next((b for a, b in PLAYER_AIR[i][j] if a == z), None)
        if top_here is None:
            return
        if buttress_fake_tops:
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                if not (0 <= i + di < NX and 0 <= j + dj < NY):
                    continue
                if not any((i + di, j + dj, a) in buttress_fake_tops for a, _b in PLAYER_AIR[i + di][j + dj]):
                    continue
                m_swim = _swim_over_buttress(
                    n, top_here, w_top, di, dj, check_tele=check_tele, tele_hits=tele_hits
                )
                if m_swim is not None:
                    yield m_swim
        if w_top is None:
            return
        z_swim_max = min(w_top, top_here - head_h)
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a2, b2 = i + di, j + dj
            if not (0 <= a2 < NX and 0 <= b2 < NY):
                continue
            for a, b in PLAYER_AIR[a2][b2]:
                if a <= z + step_h or a > z_swim_max + 32:
                    continue
                if a >= w_top:
                    # Climbing out of water onto a dry lip (at or above waterline) uses a
                    # waterjump hop (v_z = 225 in NQ client.qc, 310 in QW pmove.c where
                    # PM_FlyMove restores primal_velocity during waterjumptime, 350 in Q2
                    # pmove.c). Keep a conservative +8u safety margin (>= head_h + 8, i.e.
                    # >= 64u for the 56u hull; matches 16-grid >56u and guards off-grid lips).
                    wj_head = head_h + WATERJUMP_HEADROOM_EXTRA
                    if b < a + wj_head or top_here < a + wj_head:
                        continue
                    if not (_clear_band(i - di, j - dj, a, a + wj_head, strict_hi=False)
                            and _clear_band(i - 2 * di, j - 2 * dj, a, a + wj_head, strict_hi=False)):
                        continue
                else:
                    # Submerged swim-up onto an underwater ledge: strict > head_h hull clearance.
                    if b <= a + head_h or top_here <= a + head_h:
                        continue
                    # Swim-out up onto a ledge: match _neighbours_walk's 32-wide hull rule
                    # (>32u clear behind the riser at [a, a + head_h]: 3 cells on the 16-grid).
                    if not (_clear_band(i - di, j - dj, a, a + head_h)
                            and _clear_band(i - 2 * di, j - 2 * dj, a, a + head_h)):
                        continue
                if (a2, b2, a) in nodes:
                    yield (a2, b2, a)

    def neighbours(n, step=step_h):
        yield from _neighbours_walk(n, step)
        yield from _neighbours_swim(n)
        tdst = TELEPORTS.get(n)
        if tdst is not None and tdst in nodes:
            yield tdst
        for dst in PUSH_EDGES.get(n, ()):
            if dst in nodes and dst != tdst:
                yield dst

    def _race_neigh_weighted(n, step=jump_h, max_gap=None):
        if n in TELE_ONLY:
            for dst in TELE_ONLY[n]:
                if dst in nodes:
                    yield dst, True
            return
        _ni, _nj, nz = n
        tele_hits = []
        for m in _neighbours_walk(n, step, max_gap=max_gap, check_tele=True, tele_hits=tele_hits):
            # First-trigger precedence on drops / descending jumps: an elevated trigger
            # above a lower floor (dry or trigger-covered) intercepts the fall first.
            if m[2] < nz:
                m_hi = next((b for a, b in PLAYER_AIR[m[0]][m[1]] if a == m[2]), nz + head_h)
                hit, caught_dests = _first_tele_hit(m[0], m[1], m[2], min(nz + head_h, m_hi), nz)
                if hit:
                    if len(caught_dests) == 1:
                        if not (m in TELE_ONLY and set(TELE_ONLY[m]) == caught_dests):
                            dst = next(iter(caught_dests))
                            if dst in nodes:
                                yield dst, True
                            continue
                    else:
                        # Competing triggers with different destinations tied at first touch.
                        continue
            yield m, False
        for m in _neighbours_swim(n, check_tele=True, tele_hits=tele_hits):
            if m[2] < nz:
                m_hi = next((b for a, b in PLAYER_AIR[m[0]][m[1]] if a == m[2]), nz + head_h)
                hit, caught_dests = _first_tele_hit(m[0], m[1], m[2], min(nz + head_h, m_hi), nz)
                if hit:
                    if len(caught_dests) == 1:
                        if not (m in TELE_ONLY and set(TELE_ONLY[m]) == caught_dests):
                            dst = next(iter(caught_dests))
                            if dst in nodes:
                                yield dst, True
                            continue
                    else:
                        continue
            yield m, False
        for dst in tele_hits:
            if dst in nodes:
                yield dst, True
        for dst in PUSH_EDGES.get(n, ()):
            if dst in nodes:
                yield dst, False

    def _race_neigh(n, step=jump_h, max_gap=None):
        for m, _is_tele in _race_neigh_weighted(n, step, max_gap=max_gap):
            yield m

    def race_walk_neighbours_weighted(n, step=jump_h):
        walk_gap = None if race_max_gap >= 96 else race_max_gap
        yield from _race_neigh_weighted(n, step, max_gap=walk_gap)

    def race_neighbours_weighted(n, step=jump_h):
        yield from _race_neigh_weighted(n, step, max_gap=race_max_gap)

    def race_neighbours(n, step=jump_h):
        yield from _race_neigh(n, step, max_gap=race_max_gap)

    def bfs(start, step=step_h):
        seen = {start: 0}
        q = deque([start])
        while q:
            n = q.popleft()
            for m in neighbours(n, step):
                if m not in seen:
                    seen[m] = seen[n] + 1
                    q.append(m)
        return seen

    def _dijk_grid(start, neigh_fn, step=40):
        if start not in nodes:
            return {}
        dist = {start: 0.0}
        h = [(0.0, start)]
        while h:
            du, u = heapq.heappop(h)
            if du > dist.get(u, 1e18):
                continue
            ui, uj, _uz = u
            for v, is_tele in neigh_fn(u, step):
                w = 0.0 if is_tele else math.hypot((v[0] - ui) * C, (v[1] - uj) * C)
                nd = du + w
                if nd < dist.get(v, 1e18):
                    dist[v] = nd
                    heapq.heappush(h, (nd, v))
        return dist

    def _bfs_multi(starts, neigh_fn, step=STEP, valid_nodes=None):
        vset = nodes if valid_nodes is None else valid_nodes
        seen = {}
        q = deque()
        for st in starts:
            if st in vset and st not in seen:
                seen[st] = 0
                q.append(st)
        while q:
            n = q.popleft()
            for m in neigh_fn(n, step):
                if m not in seen:
                    seen[m] = seen[n] + 1
                    q.append(m)
        return seen

    spawns = d['spawns']
    check_spawns = list(spawns)
    if not check_spawns and mode != 'sp' and d.get('player_start') is not None:
        ps_ = d['player_start']
        check_spawns = [(ps_[0], ps_[1], ps_[2], ps_[3] if len(ps_) > 3 else 0, 'player_start')]
    problems = list(liq_name_warnings)
    spawn_head = head_h + Q2_SPAWN_Z_OFFSET if is_q2 else head_h

    def _spawn_headroom_ok(ci, cj, cz):
        if (ci, cj, cz) not in nodes:
            return False
        if spawn_head <= head_h:
            return True
        return any(a == cz and b - a >= spawn_head for a, b in PLAYER_AIR[ci][cj])

    mp_hurt_boxes = []
    if mode != 'sp':
        for tr_h in (d.get('triggers') or ()):
            if tr_h.get('classname', '') != 'trigger_hurt' or 'rect' not in tr_h:
                continue
            hkeys_ = tr_h.get('keys') or {}
            hsf_ = int(hkeys_.get('spawnflags', 0) or 0)
            if hsf_ & 2048:  # NOT_DEATHMATCH
                continue
            if is_q2 and (hsf_ & 1):  # Q2 TRIGGER_HURT START_OFF
                continue
            hdmg_ = _parse_trigger_hurt_dmg(hkeys_.get('dmg'))
            if hdmg_ <= 0.0:
                continue
            hr_ = tr_h['rect']
            mp_hurt_boxes.append((
                (float(hr_[0]), float(hr_[1]), float(tr_h['z0']),
                 float(hr_[2]), float(hr_[3]), float(tr_h['z1'])),
                hdmg_,
            ))

    if is_q2:
        if not spawns:
            problems.append('no info_player_deathmatch spawns')
        if 'player_starts' in d:
            pstarts = d.get('player_starts') or []
            if not pstarts:
                problems.append('missing info_player_start (required by Yamagi Quake II)')
            else:
                for idx_ps, ps in enumerate(pstarts):
                    sx, sy, sz = ps[:3]
                    si, sj = int((sx - XMIN) // C), int((sy - YMIN) // C)
                    ps_ok = True
                    ps_haz = False
                    ps_sub = False
                    ps_low_ceil = False
                    for di in (-1, 0):
                        for dj in (-1, 0):
                            if hazard_at(si + di, sj + dj, sz):
                                ps_haz = True
                            wt = water_nodes.get((si + di, sj + dj, sz))
                            if wt is not None and wt > sz + 24:
                                ps_sub = True
                            if not _spawn_headroom_ok(si + di, sj + dj, sz):
                                ps_ok = False
                                if (si + di, sj + dj, sz) in nodes:
                                    ps_low_ceil = True
                    if not ps_ok:
                        if ps_haz:
                            reason = ' (in lava/slime)'
                        elif ps_low_ceil:
                            reason = f' (need >= {spawn_head}u headroom for Q2 +10u spawn offset)'
                        else:
                            reason = ''
                        problems.append(f'info_player_start #{idx_ps} at {sx},{sy},{sz} lacks floor/clearance{reason}')
                    elif ps_sub:
                        problems.append(f'info_player_start #{idx_ps} at {sx},{sy},{sz} is submerged in water')
                    if mp_hurt_boxes:
                        ps_hdmg = _hull_swept_hits_hurt(sx, sy, sz, sz, mp_hurt_boxes, head=spawn_head)
                        if ps_hdmg is not None:
                            problems.append(f'info_player_start #{idx_ps} at {sx},{sy},{sz} overlaps trigger_hurt (dmg={ps_hdmg:g})')
        ra2_arenas = d.get('ra2_arenas') or []
        spawn_meta = d.get('spawn_meta') or {}
        ra2_default = d.get('ra2_default_arena')
        has_spawn_arena = any(
            isinstance(v, dict) and v.get('arena') is not None
            for v in spawn_meta.values()
        )
        ra2_arena_groups = {}
        if ra2_arenas or has_spawn_arena or ra2_default is not None:
            declared = {}
            for ar_idx, ar in enumerate(ra2_arenas):
                raw_num = ar.get('arena') if isinstance(ar, dict) else None
                msg = (ar.get('message') or '').strip() if isinstance(ar, dict) else ''
                if isinstance(raw_num, bool) or not isinstance(raw_num, int) or not (1 <= raw_num <= 8):
                    problems.append(f'RA2 arena entry #{ar_idx} has invalid arena key {raw_num!r} (expected int 1..8)')
                    continue
                if raw_num in declared:
                    problems.append(f'RA2 duplicate arena number {raw_num} on info_player_intermission')
                declared[raw_num] = msg
                if not msg:
                    problems.append(f'RA2 arena {raw_num} info_player_intermission missing non-empty message name')
            if has_spawn_arena and not declared:
                problems.append('RA2 spawns set arena key without matching info_player_intermission arena entries')
            elif declared:
                actual_nums = sorted(declared)
                expected_nums = list(range(1, len(declared) + 1))
                if actual_nums != expected_nums:
                    problems.append(
                        f'RA2 arena numbers must be contiguous 1..{len(declared)} without gaps '
                        f'(got {actual_nums}; OpenRA2 g_spawn.c loads slots 1..arena_count)'
                    )
            per_arena_counts = {num: 0 for num in declared}
            for s_idx in range(len(spawns)):
                smeta = spawn_meta.get(str(s_idx)) or spawn_meta.get(s_idx) or {}
                s_arena = smeta.get('arena')
                if s_arena is None:
                    if declared:
                        problems.append(f'RA2 spawn #{s_idx} missing arena key (declared arenas: {sorted(declared)})')
                elif isinstance(s_arena, bool) or not isinstance(s_arena, int) or not (1 <= s_arena <= 8):
                    problems.append(f'RA2 spawn #{s_idx} has invalid arena key {s_arena!r} (expected int 1..8)')
                elif declared and s_arena not in declared:
                    problems.append(f'RA2 spawn #{s_idx} references undeclared arena {s_arena} (declared: {sorted(declared)})')
                elif s_arena in per_arena_counts:
                    per_arena_counts[s_arena] += 1
                    ra2_arena_groups.setdefault(s_arena, []).append(s_idx)
            for num, cnt in sorted(per_arena_counts.items()):
                if cnt < 2:
                    problems.append(f'RA2 arena {num} ({declared[num]!r}) has only {cnt} deathmatch spawn(s) (need >= 2)')
            if ra2_default is not None:
                if isinstance(ra2_default, bool) or not isinstance(ra2_default, int) or ra2_default not in declared:
                    problems.append(f'RA2 worldspawn default arena {ra2_default!r} not in declared arenas {sorted(declared)}')
    else:
        ra2_arena_groups = {}
    is_ra2_multi = (is_q2 and mode == 'arena' and len(ra2_arena_groups) > 1)
    snodes = []
    for x, y, z, ang, lab in check_spawns:
        i, j = int((x - XMIN) // C), int((y - YMIN) // C)
        ok = True
        in_hazard = False
        submerged = False
        low_ceil = False
        for di in (-1, 0):
            for dj in (-1, 0):
                if hazard_at(i + di, j + dj, z):
                    in_hazard = True
                wt = water_nodes.get((i + di, j + dj, z))
                if wt is not None and wt > z + 24:
                    submerged = True
                if not _spawn_headroom_ok(i + di, j + dj, z):
                    ok = False
                    if (i + di, j + dj, z) in nodes:
                        low_ceil = True
        if not ok:
            if in_hazard:
                reason = ' (in lava/slime)'
            elif low_ceil:
                reason = f' (need >= {spawn_head}u headroom for Q2 +10u spawn offset)'
            else:
                reason = ''
            problems.append(f'spawn {lab} at {x},{y},{z} lacks floor/clearance{reason}')
        elif submerged:
            problems.append(f'spawn {lab} at {x},{y},{z} is submerged in water')
        if mp_hurt_boxes:
            sp_hdmg = _hull_swept_hits_hurt(x, y, z, z, mp_hurt_boxes, head=spawn_head)
            if sp_hdmg is not None:
                problems.append(f'spawn {lab} at {x},{y},{z} overlaps trigger_hurt (dmg={sp_hdmg:g})')
        if (i, j, z) not in nodes:                    # v2: inside solid / off the floor - report, don't crash
            alt = [(i + di, j + dj, z) for di in (-1, 0) for dj in (-1, 0) if (i + di, j + dj, z) in nodes]
            problems.append(f'spawn {lab} at {x},{y},{z} is not on a floor cell' + (' (using a neighbour)' if alt else ''))
            snodes.append(alt[0] if alt else (i, j, z))
            continue
        snodes.append((i, j, z))

    race_routes_in = d.get('race_routes') or []
    race_route_reports = []
    race_problems = []
    race_node_cells = []
    race_poi_cells = set()
    race_live_goals = set()
    sp_problems = []
    sp_notes = []
    sp_budget = None
    sp_spawn_drops = []
    sp_elevated_tele_ok = set()
    sp_poi_cells = set()
    sp_secret_alcove_cells = set()
    sp_live_goals = set()
    sp_start_node = None
    sp_coop_nodes = []
    sp_active_neigh = neighbours
    sp_custom_g = (mode == 'sp' and abs(sp_gravity - DEFAULT_SP_GRAVITY) > 1e-6)
    sp_jump_h = _sp_jump_height(sp_gravity) if sp_custom_g else SP_DEFAULT_JUMP
    sp_step = max(float(STEP), sp_jump_h) if sp_custom_g else 40
    sp_max_gap = _sp_max_gap(sp_gravity, base_gap=96.0) if sp_custom_g else 96.0
    sp_open_pit_gap = min(1024.0, 128.0 * (DEFAULT_SP_GRAVITY / sp_gravity)) if sp_custom_g else 128.0
    sp_cut_jump_r = min(1024.0, 288.0 * (DEFAULT_SP_GRAVITY / sp_gravity)) if sp_custom_g else 288.0
    sp_retract_hop = min(256.0, 64.0 * (DEFAULT_SP_GRAVITY / sp_gravity)) if sp_custom_g else 64.0
    sp_lift_jump_h = sp_jump_h if sp_custom_g else 44.0
    sp_door_rise_hi = max(8.0, sp_jump_h) if (sp_custom_g and sp_gravity < DEFAULT_SP_GRAVITY) else (min(8.0, sp_jump_h) if sp_custom_g else 8.0)
    sp_door_drop_lo = min(512.0, 64.0 * (DEFAULT_SP_GRAVITY / sp_gravity)) if (sp_custom_g and sp_gravity < DEFAULT_SP_GRAVITY) else 64.0

    def _resolve_point_node(x, y, z):
        i, j = int((x - XMIN) // C), int((y - YMIN) // C)
        for di, dj in ((0, 0), (-1, 0), (0, -1), (-1, -1), (1, 0), (0, 1), (1, 1), (-1, 1), (1, -1)):
            cand = (i + di, j + dj, z)
            if cand in nodes:
                return cand
        return None

    def _los_clear(ax, ay, az, bx, by, bz):
        dist = math.dist((ax, ay, az), (bx, by, bz))
        steps = max(1, int(dist // 4))
        return all(
            not solid_at(ax + (bx - ax) * t / steps, ay + (by - ay) * t / steps, az + (bz - az) * t / steps)
            for t in range(1, steps)
        )

    if mode == 'race':
        if len(race_routes_in) > KTX_MAX_ROUTES:
            race_problems.append(
                f'too many race routes: {len(race_routes_in)} (KTX limit is {KTX_MAX_ROUTES})'
            )
        for ridx, rt in enumerate(race_routes_in):
            rname = rt.get('name') or f'route_{ridx + 1}'
            rnodes_raw = rt.get('nodes') or []
            wmode = rt.get('weapon_mode', 'no')
            fmode = rt.get('falsestart', 'no')
            timeout = rt.get('timeout', 60)
            if len(rnodes_raw) < 2:
                race_problems.append(f'route {rname!r}: needs at least 2 nodes (start and finish), got {len(rnodes_raw)}')
            elif len(rnodes_raw) > KTX_MAX_ROUTE_NODES:
                race_problems.append(
                    f'route {rname!r}: {len(rnodes_raw)} nodes exceeds KTX limit ({KTX_MAX_ROUTE_NODES})'
                )
            if wmode not in KTX_WEAPON_MODES:
                race_problems.append(f'route {rname!r}: invalid weapon_mode {wmode!r} (expected {KTX_WEAPON_MODES})')
            if fmode not in KTX_FALSESTART_MODES:
                race_problems.append(f'route {rname!r}: invalid falsestart {fmode!r} (expected {KTX_FALSESTART_MODES})')
            if not (1 <= float(timeout) <= 999):
                race_problems.append(f'route {rname!r}: timeout {timeout} out of KTX range 1..999')

            resolved = []
            for nidx, pt in enumerate(rnodes_raw):
                nx_, ny_, nz_ = pt[0], pt[1], pt[2]
                nlab = 'start' if nidx == 0 else ('finish' if nidx == len(rnodes_raw) - 1 else f'cp{nidx}')
                ci, cj = int((nx_ - XMIN) // C), int((ny_ - YMIN) // C)
                foot_ok = all((ci + di, cj + dj, nz_) in nodes for di in (-1, 0) for dj in (-1, 0))
                cell = _resolve_point_node(nx_, ny_, nz_)
                if cell is None:
                    race_problems.append(f'route {rname!r} {nlab} at ({nx_},{ny_},{nz_}): no walkable floor/clearance')
                elif not foot_ok:
                    race_problems.append(f'route {rname!r} {nlab} at ({nx_},{ny_},{nz_}): 32x32 footprint clips wall/hazard')
                if cell is not None:
                    race_node_cells.append(cell)
                    for di in (-1, 0):
                        for dj in (-1, 0):
                            if (ci + di, cj + dj, nz_) in nodes:
                                race_poi_cells.add((ci + di, cj + dj, nz_))
                    race_poi_cells.add(cell)
                resolved.append((nlab, (nx_, ny_, nz_), cell))

            segs = []
            for k in range(len(resolved) - 1):
                src_lab, src_pt, src_c = resolved[k]
                dst_lab, dst_pt, dst_c = resolved[k + 1]
                straight = math.hypot(dst_pt[0] - src_pt[0], dst_pt[1] - src_pt[1])
                dz_seg = dst_pt[2] - src_pt[2]
                via = 'unreached'
                dist_u = None
                if src_c is not None and dst_c is not None:
                    w_dist = _dijk_grid(src_c, race_walk_neighbours_weighted, step=jump_h)
                    if dst_c in w_dist:
                        via = 'walk'
                        dist_u = round(w_dist[dst_c])
                    else:
                        r_dist = _dijk_grid(src_c, race_neighbours_weighted, step=jump_h)
                        if dst_c in r_dist:
                            via = 'momentum-gap'
                            dist_u = round(r_dist[dst_c])
                if via == 'unreached':
                    race_problems.append(
                        f'route {rname!r} segment {src_lab}->{dst_lab} unreachable within {race_max_gap:g}u gap '
                        f'(straight {straight:.0f}u, dz={dz_seg:+g}u)'
                    )
                    if src_c is not None:
                        race_live_goals.add(src_c)
                segs.append(dict(
                    src=src_lab, dst=dst_lab, via=via,
                    straight=round(straight), dz=dz_seg, dist=dist_u,
                    walk_s=round(dist_u / RACE_WALK_SPEED, 1) if dist_u is not None else None,
                    bhop_s=round(dist_u / RACE_BHOP_SPEED, 1) if dist_u is not None else None,
                ))
            if resolved and resolved[-1][2] is not None:
                race_live_goals.add(resolved[-1][2])
            race_route_reports.append(dict(
                name=rname, desc=rt.get('desc', ''), nodes=len(rnodes_raw),
                weapon_mode=wmode, falsestart=fmode, timeout=timeout, segments=segs,
            ))

        reach_seeds = [s for s in snodes if s in nodes] + race_node_cells
        r0 = _bfs_multi(reach_seeds, race_neighbours, step=jump_h) if reach_seeds else {}
        area = len(r0) * C * C
        _perch = lambda n: any(r[0] <= XMIN + n[0] * C < r[2] and r[1] <= YMIN + n[1] * C < r[3] and n[2] == pz
                               for r, pz in d.get('perches', []))
        unreached = [n for n in nodes if n not in r0 and n[2] > BOT and not _perch(n)]
        out(f'race mode (max gap {race_max_gap:g}u): reachable course floor {area / 1e6:.2f} M sq units '
            f'({len(r0)} cells); unreached floor cells: {len(unreached)}')
        if unreached:
            zs = {}
            for n in unreached:
                zs[n[2]] = zs.get(n[2], 0) + 1
            out('  unreached by height:', dict(sorted(zs.items())))
        if len(spawns) >= 2:
            min_d = min((math.dist(p[:2], q[:2]), p[4], q[4]) for p, q in itertools.combinations(spawns, 2))
            out(f'spawns: {len(spawns)}; closest pair {min_d[1]} / {min_d[2]} at {min_d[0]:.0f} units (clustered start spawns allowed)')
        else:
            out(f'spawns: {len(spawns)}')
        if race_route_reports:
            for rr in race_route_reports:
                out(f"race route {rr['name']!r}: {rr['nodes']} nodes (weapon={rr['weapon_mode']}, falsestart={rr['falsestart']}, timeout={rr['timeout']}s)")
                for seg in rr['segments']:
                    if seg['dist'] is not None:
                        out(f"  {seg['src']} -> {seg['dst']}: {seg['via']} ({seg['dist']}u; ~{seg['walk_s']}s @320 / ~{seg['bhop_s']}s @550, dz={seg['dz']:+g})")
                    else:
                        out(f"  {seg['src']} -> {seg['dst']}: UNREACHED (straight {seg['straight']}u, dz={seg['dz']:+g})")
        else:
            out('race routes: none declared (add race_route() for directed start->finish and relaxed trap checks)')
        problems.extend(race_problems)
        out('PROBLEMS:' if problems else 'no spawn/route problems')
        for p in problems:
            out('  -', p)
    elif mode == 'sp':
        # Single-player directed progression: player_start (+ optional coop_spawns) ->
        # progressive lock-and-key / target-targetname / trigger_counter unlocking -> trigger_changelevel.
        movers_in = d.get('movers') or []
        triggers_in = d.get('triggers') or []
        items_in = d.get('items') or []
        item_meta_in = d.get('item_meta') or {}
        monsters_in = d.get('monsters') or []

        sp_nodes_by_col = {}
        for _n in nodes:
            sp_nodes_by_col.setdefault((_n[0], _n[1]), []).append(_n[2])

        def _door_delta_from_keys(box_, mkeys_, delta_=None):
            if delta_ is not None and len(delta_) == 3:
                return (float(delta_[0]), float(delta_[1]), float(delta_[2]))
            ang_ = float(mkeys_.get('angle', 0) or 0)
            lip_ = float(mkeys_.get('lip', 8) or 8)
            if lip_ == 0:
                lip_ = 8.0
            if ang_ == -1:
                vx_, vy_, vz_ = 0.0, 0.0, 1.0
            elif ang_ == -2:
                vx_, vy_, vz_ = 0.0, 0.0, -1.0
            else:
                rad_ = math.radians(ang_)
                vx_, vy_, vz_ = math.cos(rad_), math.sin(rad_), 0.0
            sx_, sy_, sz_ = box_[3] - box_[0], box_[4] - box_[1], box_[5] - box_[2]
            travel_ = abs(vx_) * sx_ + abs(vy_) * sy_ + abs(vz_) * sz_ - lip_
            if travel_ <= 0:
                return (0.0, 0.0, 0.0)
            return (vx_ * travel_, vy_ * travel_, vz_ * travel_)

        def _door_top_nodes(box_):
            bx0_, by0_, bz0_, bx1_, by1_, bz1_ = box_
            if (bx1_ - bx0_) < 16.0 or (by1_ - by0_) < 16.0:
                return set()
            z_top_ = int(round(bz1_)) if abs(bz1_ - round(bz1_)) < 1e-6 else float(bz1_)
            i0_ = max(0, int(math.floor((bx0_ - 4.0 - XMIN) / C)))
            i1_ = min(NX, int(math.ceil((bx1_ + 4.0 - XMIN) / C)))
            j0_ = max(0, int(math.floor((by0_ - 4.0 - YMIN) / C)))
            j1_ = min(NY, int(math.ceil((by1_ + 4.0 - YMIN) / C)))
            out_t = set()
            for ci_ in range(i0_, i1_):
                cx_ = XMIN + ci_ * C + C / 2.0
                if not (bx0_ - 4.0 <= cx_ <= bx1_ + 4.0):
                    continue
                for cj_ in range(j0_, j1_):
                    cy_ = YMIN + cj_ * C + C / 2.0
                    if not (by0_ - 4.0 <= cy_ <= by1_ + 4.0):
                        continue
                    if _clear_band(ci_, cj_, z_top_, z_top_ + HEAD) and not hazard_at(ci_, cj_, z_top_):
                        out_t.add((ci_, cj_, z_top_))
            return out_t

        # First pass over func_door movers: materialize real walkable floor nodes on door tops
        # (initial and activated positions) so buttons, items, triggers, lifts, and multi-door
        # bridges/staircases connect to them directly.
        door_node_owners = {}   # door-top node (not in static nodes) -> [(midx, 'init'|'act')]
        door_lift_edges = {}    # midx -> [(u, v), ...] ride edges gated on midx activation
        door_motion = {}        # midx -> (pos_init, pos_act, speed, mv_dx, mv_dy, mv_dz, t_move)
        init_door_boxes = []
        for midx, mv in enumerate(movers_in):
            if mv.get('classname', '') != 'func_door':
                continue
            mr = mv.get('rect')
            if not mr:
                continue
            mz0, mz1 = float(mv['z0']), float(mv['z1'])
            mkeys = mv.get('keys') or {}
            msf = int(mkeys.get('spawnflags', 0) or 0)
            start_open = bool(msf & 1)
            box_auth = (float(mr[0]), float(mr[1]), mz0, float(mr[2]), float(mr[3]), mz1)
            ddx, ddy, ddz = _door_delta_from_keys(box_auth, mkeys, mv.get('delta'))
            box_moved = (box_auth[0] + ddx, box_auth[1] + ddy, box_auth[2] + ddz,
                         box_auth[3] + ddx, box_auth[4] + ddy, box_auth[5] + ddz)
            pos_init, pos_act = (box_moved, box_auth) if start_open else (box_auth, box_moved)
            dspd = float(mkeys.get('speed', 100) or 100)
            if dspd <= 0:
                dspd = 100.0
            mv_dx = pos_act[0] - pos_init[0]
            mv_dy = pos_act[1] - pos_init[1]
            mv_dz = pos_act[2] - pos_init[2]
            mv_dist = math.sqrt(mv_dx * mv_dx + mv_dy * mv_dy + mv_dz * mv_dz)
            door_motion[midx] = (pos_init, pos_act, dspd, mv_dx, mv_dy, mv_dz, (mv_dist / dspd) if mv_dist > 1e-6 else 0.0)
            init_door_boxes.append(pos_init)
            init_nodes = _door_top_nodes(pos_init)
            act_nodes = _door_top_nodes(pos_act) if (ddx or ddy or ddz) else set()
            for dn_ in init_nodes:
                if dn_ not in nodes:
                    door_node_owners.setdefault(dn_, []).append((midx, 'init'))
            for dn_ in act_nodes:
                if dn_ not in nodes:
                    door_node_owners.setdefault(dn_, []).append((midx, 'act'))
            if (ddx or ddy or ddz) and init_nodes and act_nodes:
                # Ride edges carry a player standing on pos_init to the corresponding cell on pos_act
                move_dx = pos_act[0] - pos_init[0]
                move_dy = pos_act[1] - pos_init[1]
                dci = int(round(move_dx / C))
                dcj = int(round(move_dy / C))
                act_by_col = {(n_[0], n_[1]): n_ for n_ in act_nodes}
                dwait = float(mkeys.get('wait', 3) if mkeys.get('wait') is not None else 3)
                ledges = []
                for u_ in init_nodes:
                    ucx_ = XMIN + u_[0] * C + C / 2.0
                    ucy_ = YMIN + u_[1] * C + C / 2.0
                    if not (pos_init[0] <= ucx_ <= pos_init[3] and pos_init[1] <= ucy_ <= pos_init[4]):
                        continue
                    v_ = act_by_col.get((u_[0] + dci, u_[1] + dcj))
                    if v_ is not None and v_ != u_:
                        ledges.append((u_, v_))
                        if dwait >= 0:
                            ledges.append((v_, u_))
                if ledges:
                    door_lift_edges[midx] = ledges

        all_door_nodes = set(door_node_owners.keys())
        init_door_nodes = {
            dn_ for dn_, owners_ in door_node_owners.items()
            if any(ph_ == 'init' for _, ph_ in owners_)
        }
        sp_init_nodes = nodes | init_door_nodes
        all_sp_nodes = nodes | all_door_nodes
        for dn_ in all_door_nodes:
            sp_nodes_by_col.setdefault((dn_[0], dn_[1]), []).append(dn_[2])

        def _resolve_sp_point_node(x, y, z, valid_nodes=None):
            if valid_nodes is None:
                valid_nodes = all_sp_nodes
            i, j = int((x - XMIN) // C), int((y - YMIN) // C)
            for di, dj in ((0, 0), (-1, 0), (0, -1), (-1, -1), (1, 0), (0, 1), (1, 1), (-1, 1), (1, -1)):
                cand = (i + di, j + dj, z)
                if cand in valid_nodes:
                    return cand
            return None

        sp_prisms = d.get('prisms') or ()

        # Parse trigger_hurt brush triggers before resolving SP spawns and teleporter destinations
        # (dmg defaults to 5 per vanilla QuakeC triggers.qc; dmg >= 100 is single-touch lethal;
        # DM-only trigger_hurt with 256|512|1024 all set never spawns in SP).
        hurt_defs = []  # (tidx, box, dmg, tname, sf, lethal, tlabel)
        for tidx_h, tr_h in enumerate(triggers_in):
            if tr_h.get('classname', '') != 'trigger_hurt' or 'rect' not in tr_h:
                continue
            hkeys_ = tr_h.get('keys') or {}
            hsf_ = int(hkeys_.get('spawnflags', 0) or 0)
            if (hsf_ & 1792) == 1792:
                continue
            hdmg_ = _parse_trigger_hurt_dmg(hkeys_.get('dmg'))
            if hdmg_ <= 0.0:
                continue
            hr_ = tr_h['rect']
            hz0_, hz1_ = float(tr_h['z0']), float(tr_h['z1'])
            hbox_ = (float(hr_[0]), float(hr_[1]), hz0_, float(hr_[2]), float(hr_[3]), hz1_)
            htn_ = str(hkeys_.get('targetname') or '').strip()
            hlab_ = f'trigger_hurt #{tidx_h} at ({hr_[0]:g},{hr_[1]:g})..({hr_[2]:g},{hr_[3]:g})'
            hurt_defs.append((tidx_h, hbox_, hdmg_, htn_, hsf_, hdmg_ >= SP_TRIGGER_HURT_LETHAL_DMG, hlab_))

        sp_uncond_spawn_hurts = [
            (hb_, hdmg_) for _ht, hb_, hdmg_, _htn, hsf_, hleth_, _hl in hurt_defs
            if hleth_ and (hsf_ & 1792) == 0
        ]
        sp_uncond_tele_hurts = [
            (hb_, hdmg_) for _ht, hb_, hdmg_, htn_, hsf_, hleth_, _hl in hurt_defs
            if hleth_ and not htn_ and (hsf_ & 1792) == 0
        ]

        def _resolve_sp_drop_grid(sx, sy, sz, *, init_only=True, lethal_hurt_boxes=None):
            """Resolve an SP point (spawn or teleporter destination) at (sx, sy, floor_z=sz) directly
            or via unobstructed vertical drop onto the highest solid/initial-door/prism surface below.

            Returns (node, drop_seg, info) where info['kind'] is one of:
            'floor', 'drop', 'clipped', 'hazard', 'hurt', 'void', 'no_floor'.
            """
            if lethal_hurt_boxes is None:
                lethal_hurt_boxes = sp_uncond_spawn_hurts
            si, sj = int((sx - XMIN) // C), int((sy - YMIN) // C)
            cells = [(si + di, sj + dj) for di in (-1, 0) for dj in (-1, 0)]
            sbox = [
                (sx - 16.0, sy - 16.0), (sx + 16.0, sy - 16.0),
                (sx + 16.0, sy + 16.0), (sx - 16.0, sy + 16.0),
            ]
            valid_stand = sp_init_nodes if init_only else all_sp_nodes

            def _hits_init_door(z_lo, z_hi):
                if not init_only:
                    return False
                for bx0_, by0_, bz0_, bx1_, by1_, bz1_ in init_door_boxes:
                    if (bx0_ + 1e-3 < sx + 16.0 and sx - 16.0 < bx1_ - 1e-3
                            and by0_ + 1e-3 < sy + 16.0 and sy - 16.0 < by1_ - 1e-3
                            and bz0_ + 1e-3 < z_hi and z_lo < bz1_ - 1e-3):
                        return True
                return False

            def _hits_prism(z_lo, z_hi):
                for P, pz0_, pz1_, _ in sp_prisms:
                    if pz0_ + 1e-3 < z_hi and z_lo < pz1_ - 1e-3:
                        if poly_poly_dist(sbox, P) <= 1e-6 and poly_clip_area(sbox, P) > 1e-6:
                            return True
                return False

            ok_s, haz_s, sub_s = True, False, False
            for ci, cj in cells:
                if hazard_at(ci, cj, sz):
                    haz_s = True
                wt = water_nodes.get((ci, cj, sz))
                if wt is not None and wt > sz + 24:
                    sub_s = True
                if (ci, cj, sz) not in valid_stand:
                    ok_s = False

            if ok_s and not _hits_init_door(sz, sz + HEAD) and not _hits_prism(sz, sz + HEAD):
                if lethal_hurt_boxes:
                    hdmg_0 = _hull_swept_hits_hurt(float(sx), float(sy), float(sz), float(sz), lethal_hurt_boxes)
                    if hdmg_0 is not None:
                        return None, None, dict(kind='hurt', drop=0.0, landing_z=None, in_water=False, submerged=sub_s, cells=cells, land_cells=[], dmg=hdmg_0)
                snode = _resolve_sp_point_node(sx, sy, sz, valid_stand)
                if snode is None:
                    return None, None, dict(kind='no_floor', drop=0.0, landing_z=None, in_water=False, submerged=sub_s, cells=cells, land_cells=[])
                lcells = [(ci, cj, sz) for ci, cj in cells if (ci, cj, sz) in valid_stand]
                return snode, None, dict(kind='floor', drop=0.0, landing_z=float(sz), in_water=False, submerged=sub_s, cells=cells, land_cells=lcells)

            # Elevated mid-air drop check: all 4 footprint cells must be in-bounds with clear
            # hull-1 air at [sz, sz + HEAD], not inside an initial door/prism, and not in lava/slime
            # or lethal trigger_hurt.
            air_spans = []
            clipped = haz_s or _hits_init_door(sz, sz + HEAD) or _hits_prism(sz, sz + HEAD)
            if not clipped:
                for ci, cj in cells:
                    if not (0 <= ci < NX and 0 <= cj < NY):
                        clipped = True
                        break
                    span = next((s for s in PLAYER_AIR[ci][cj] if s[0] <= sz + 1e-6 and s[1] > sz + HEAD + 1e-6), None)
                    if span is None:
                        clipped = True
                        break
                    air_spans.append((ci, cj, span[0], span[1]))

            if clipped:
                return None, None, dict(kind=('hazard' if haz_s else 'clipped'), drop=0.0, landing_z=None, in_water=False, submerged=False, cells=cells, land_cells=[])

            if lethal_hurt_boxes:
                hdmg_s = _hull_swept_hits_hurt(float(sx), float(sy), float(sz), float(sz), lethal_hurt_boxes)
                if hdmg_s is not None:
                    return None, None, dict(kind='hurt', drop=0.0, landing_z=None, in_water=False, submerged=False, cells=cells, land_cells=[], dmg=hdmg_s)

            # Trace straight down inside the contiguous air span of each footprint cell to
            # find the highest solid surface (static floor, initial door top, or prism top).
            cell_floors = []
            for ci, cj, a_c, _b_c in air_spans:
                c_floor = a_c if a_c > BOT else None
                for dn_z in sp_nodes_by_col.get((ci, cj), ()):
                    if (ci, cj, dn_z) in init_door_nodes and a_c < dn_z <= sz + 1e-6:
                        if c_floor is None or dn_z > c_floor:
                            c_floor = dn_z
                cell_floors.append(c_floor)
            obstacle_tops = []
            min_a = min(a_c for _, _, a_c, _ in air_spans)
            for bx0_, by0_, _bz0, bx1_, by1_, bz1_ in init_door_boxes:
                if (bx0_ + 1e-3 < sx + 16.0 and sx - 16.0 < bx1_ - 1e-3
                        and by0_ + 1e-3 < sy + 16.0 and sy - 16.0 < by1_ - 1e-3
                        and min_a < bz1_ <= sz + 1e-6):
                    obstacle_tops.append(bz1_)
            for P, pz0_, pz1_, _ in sp_prisms:
                if min_a < pz1_ <= sz + 1e-6:
                    if poly_poly_dist(sbox, P) <= 1e-6 and poly_clip_area(sbox, P) > 1e-6:
                        obstacle_tops.append(pz1_)

            valid_floors = [f for f in cell_floors if f is not None] + obstacle_tops
            if not valid_floors:
                if lethal_hurt_boxes:
                    hdmg_v = _hull_swept_hits_hurt(float(sx), float(sy), float(BOT), float(sz), lethal_hurt_boxes)
                    if hdmg_v is not None:
                        return None, None, dict(kind='hurt', drop=max(0.0, float(sz) - float(BOT)), landing_z=None, in_water=False, submerged=False, cells=cells, land_cells=[], dmg=hdmg_v)
                return None, None, dict(kind='void', drop=0.0, landing_z=None, in_water=False, submerged=False, cells=cells, land_cells=[])

            z_land_raw = max(valid_floors)
            z_land = int(round(z_land_raw)) if abs(z_land_raw - round(z_land_raw)) < 1e-6 else float(z_land_raw)
            drop = float(sz) - float(z_land)
            if drop > 1e-6:
                drop_haz = any(
                    k in ('lava', 'slime') and lz0 < sz + HEAD and lz1 > z_land
                    for ci, cj in cells
                    for lz0, lz1, k in liq_cols.get((ci, cj), ())
                )
                if drop_haz:
                    return None, None, dict(kind='hazard', drop=drop, landing_z=float(z_land), in_water=False, submerged=False, cells=cells, land_cells=[])
                if lethal_hurt_boxes:
                    hdmg_d = _hull_swept_hits_hurt(float(sx), float(sy), float(z_land), float(sz), lethal_hurt_boxes)
                    if hdmg_d is not None:
                        return None, None, dict(kind='hurt', drop=drop, landing_z=float(z_land), in_water=False, submerged=False, cells=cells, land_cells=[], dmg=hdmg_d)

                land_cells = [(ci, cj, z_land) for ci, cj in cells if (ci, cj, z_land) in sp_init_nodes]
                if land_cells:
                    spawn_sub = any(
                        k == 'water' and lz0 <= sz + 24.0 < lz1
                        for ci, cj in cells
                        for lz0, lz1, k in liq_cols.get((ci, cj), ())
                    )
                    # Quake 1 SV_CheckWater tests only the player center at origin+mins+1
                    # (i.e. (sx, sy, z_land + 1)), not adjacent hull-edge footprint cells.
                    in_water = False
                    for _lentry in d.get('liquids', ()):
                        r, lz0, lz1, tex = _lentry[:4]
                        if (liquid_kind(tex) == 'water'
                                and r[0] <= sx < r[2] and r[1] <= sy < r[3]
                                and float(lz0) <= z_land + 1.0 < float(lz1)):
                            in_water = True
                            break
                    land_node = _resolve_sp_point_node(sx, sy, z_land, sp_init_nodes)
                    if land_node is None:
                        land_node = land_cells[0]
                    return (
                        land_node,
                        (float(sx), float(sy), float(sz), float(z_land)),
                        dict(kind='drop', drop=drop, landing_z=float(z_land), in_water=in_water, submerged=spawn_sub, cells=cells, land_cells=land_cells),
                    )
            return None, None, dict(kind='no_floor', drop=max(0.0, drop), landing_z=float(z_land), in_water=False, submerged=False, cells=cells, land_cells=[])

        def _resolve_sp_spawn_grid(label, sx, sy, sz):
            """Resolve an SP spawn at (sx, sy, floor_z=sz) directly or via unobstructed vertical drop.

            Rejects spawns clipped inside solid/doors/prisms/void or dropping into lava/slime/void,
            while resolving elevated mid-air drops (e.g. e1m8 low-gravity or water drops) onto the
            first walkable floor directly below and recording fall-height/water/gravity metadata.
            """
            pt_str = f'{sx},{sy},{sz}'
            node_r, drop_r, info_r = _resolve_sp_drop_grid(sx, sy, sz, init_only=True)
            kind = info_r['kind']
            cells = info_r['cells']
            if kind == 'floor' and node_r is not None:
                if info_r['submerged']:
                    sp_problems.append(f'{label} at {pt_str} is submerged in water')
                for c in info_r['land_cells']:
                    sp_poi_cells.add(c)
                sp_poi_cells.add(node_r)
                return node_r, None
            if kind == 'drop' and node_r is not None:
                if info_r['submerged']:
                    sp_problems.append(f'{label} at {pt_str} is submerged in water')
                for c in info_r['land_cells']:
                    sp_poi_cells.add(c)
                sp_poi_cells.add(node_r)
                drop = info_r['drop']
                z_land = info_r['landing_z']
                in_water = info_r['in_water']
                v_impact = math.sqrt(2.0 * sp_gravity * drop)
                fall_dmg = 0 if (in_water or v_impact <= SP_FALL_DAMAGE_SPEED) else 5
                sp_spawn_drops.append(dict(
                    label=label,
                    origin=(sx, sy, sz),
                    landing_z=float(z_land),
                    drop=round(drop, 1),
                    in_water=in_water,
                    gravity=sp_gravity,
                    impact_speed=round(v_impact, 1),
                    fall_damage=fall_dmg,
                ))
                if drop >= SP_DROP_NOTE_MIN or (in_water and drop >= 32.0) or fall_dmg > 0:
                    sp_notes.append(_format_sp_drop_note(label, pt_str, drop, z_land, in_water, sp_gravity))
                return node_r, drop_r
            if kind == 'void':
                sp_problems.append(f'{label} at {pt_str} lacks floor/clearance (drops into void)')
                sp_problems.append(f'{label} at {pt_str} is not on a walkable floor cell')
                return None, None
            if kind == 'hurt':
                dmg_s = f', dmg={info_r["dmg"]:g}' if info_r.get('dmg') is not None else ''
                verb_h = 'drops into' if info_r['drop'] > 1e-6 else 'in'
                sp_problems.append(f'{label} at {pt_str} lacks floor/clearance ({verb_h} lethal trigger_hurt{dmg_s})')
                sp_problems.append(f'{label} at {pt_str} is not on a walkable floor cell')
                return None, None
            if kind == 'hazard' and info_r['drop'] > 1e-6:
                sp_problems.append(f'{label} at {pt_str} lacks floor/clearance (drops into lava/slime)')
                sp_problems.append(f'{label} at {pt_str} is not on a walkable floor cell')
                return None, None
            reason = ' (in lava/slime)' if kind == 'hazard' else ''
            sp_problems.append(f'{label} at {pt_str} lacks floor/clearance{reason}')
            snode = _resolve_sp_point_node(sx, sy, sz, sp_init_nodes)
            if snode is None:
                sp_problems.append(f'{label} at {pt_str} is not on a walkable floor cell')
                return None, None
            for ci, cj in cells:
                if (ci, cj, sz) in sp_init_nodes:
                    sp_poi_cells.add((ci, cj, sz))
            sp_poi_cells.add(snode)
            return snode, None

        sp_start_drop = None
        pstart = d.get('player_start')
        if pstart is None and spawns:
            pstart = list(spawns[0][:4])
        if pstart is None:
            sp_problems.append('no player_start (info_player_start) declared')
        else:
            px, py, pz = pstart[0], pstart[1], pstart[2]
            sp_start_node, sp_start_drop = _resolve_sp_spawn_grid('player_start', px, py, pz)

        for cidx, cs in enumerate(d.get('coop_spawns') or ()):
            cx_, cy_, cz_ = cs[0], cs[1], cs[2]
            cnode, cdrop = _resolve_sp_spawn_grid(f'coop_spawn #{cidx}', cx_, cy_, cz_)
            if cnode is not None:
                sp_coop_nodes.append((cidx, (cx_, cy_, cz_), cnode, cdrop))

        sp_start2_node = None
        sp_start2_pt = None
        sp_start2_drop = None
        if d.get('player_start2') is not None:
            sx2, sy2, sz2 = d['player_start2'][:3]
            sp_start2_pt = (sx2, sy2, sz2)
            sp_start2_node, sp_start2_drop = _resolve_sp_spawn_grid('player_start2', sx2, sy2, sz2)

        # Build walk/step/jump/drop adjacency for all door-top nodes (door<->static & door<->door)
        door_adj = {}
        for u_ in all_door_nodes:
            ui_, uj_, uz_ = u_
            for di_, dj_ in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ni_, nj_ = ui_ + di_, uj_ + dj_
                if not (0 <= ni_ < NX and 0 <= nj_ < NY):
                    continue
                fls_ = sp_nodes_by_col.get((ni_, nj_))
                if fls_:
                    for vz_ in fls_:
                        v_ = (ni_, nj_, vz_)
                        # u_ (door) -> v_ (static or door)
                        if vz_ <= uz_ + sp_step:
                            zh_ = max(uz_, vz_)
                            z_up_lo = uz_ if (sp_custom_g and vz_ > uz_ + STEP) else zh_
                            if _clear_band(ui_, uj_, z_up_lo, zh_ + HEAD) and _clear_band(ni_, nj_, min(uz_, vz_), zh_ + HEAD):
                                door_adj.setdefault(u_, []).append(v_)
                        # v_ (static) -> u_ (door); door->door is covered when v_ is visited
                        if v_ not in all_door_nodes and uz_ <= vz_ + sp_step:
                            zh_ = max(vz_, uz_)
                            z_up_lo2 = vz_ if (sp_custom_g and uz_ > vz_ + STEP) else zh_
                            if _clear_band(ni_, nj_, z_up_lo2, zh_ + HEAD) and _clear_band(ui_, uj_, min(vz_, uz_), zh_ + HEAD):
                                door_adj.setdefault(v_, []).append(u_)
                # 2-cell hop across a 16u lip/gap between door and adjacent ledge/door
                ni2_, nj2_ = ui_ + 2 * di_, uj_ + 2 * dj_
                if 0 <= ni2_ < NX and 0 <= nj2_ < NY:
                    fls2_ = sp_nodes_by_col.get((ni2_, nj2_))
                    if fls2_:
                        for vz_ in fls2_:
                            v_ = (ni2_, nj2_, vz_)
                            if uz_ - sp_door_drop_lo <= vz_ <= uz_ + sp_door_rise_hi:
                                zh_ = max(uz_, vz_)
                                z_u0 = uz_ if (sp_custom_g and vz_ > uz_ + STEP) else zh_
                                if (_clear_band(ui_, uj_, z_u0, zh_ + HEAD)
                                        and _clear_band(ni_, nj_, zh_, zh_ + HEAD)
                                        and _clear_band(ni2_, nj2_, min(uz_, vz_), zh_ + HEAD)):
                                    door_adj.setdefault(u_, []).append(v_)
                            if v_ not in all_door_nodes and vz_ - sp_door_drop_lo <= uz_ <= vz_ + sp_door_rise_hi:
                                zh_ = max(vz_, uz_)
                                z_v0 = vz_ if (sp_custom_g and uz_ > vz_ + STEP) else zh_
                                if (_clear_band(ni2_, nj2_, z_v0, zh_ + HEAD)
                                        and _clear_band(ni_, nj_, zh_, zh_ + HEAD)
                                        and _clear_band(ui_, uj_, min(vz_, uz_), zh_ + HEAD)):
                                    door_adj.setdefault(v_, []).append(u_)

        def _rect_nodes(rect, rz0, rz1, pad_xy=0.0, pad_z_lo=HEAD, pad_z_hi=0.0):
            out_n = set()
            i0 = max(0, int(math.floor((rect[0] - pad_xy - XMIN) / C)))
            i1 = min(NX, int(math.ceil((rect[2] + pad_xy - XMIN) / C)))
            j0 = max(0, int(math.floor((rect[1] - pad_xy - YMIN) / C)))
            j1 = min(NY, int(math.ceil((rect[3] + pad_xy - YMIN) / C)))
            for ci in range(i0, i1):
                cx_ = XMIN + ci * C + C / 2.0
                if not (rect[0] - pad_xy <= cx_ <= rect[2] + pad_xy):
                    continue
                for cj in range(j0, j1):
                    cy_ = YMIN + cj * C + C / 2.0
                    if not (rect[1] - pad_xy <= cy_ <= rect[3] + pad_xy):
                        continue
                    for a in sp_nodes_by_col.get((ci, cj), ()):
                        if (rz0 - pad_z_lo) < a < (rz1 + pad_z_hi):
                            out_n.add((ci, cj, a))
            return out_n

        # Build gated teleporters & func_plat lift edges for SP progression.
        # Resolve elevated teleporter destinations via unobstructed vertical drop-to-floor,
        # rejecting clipped, lava/slime, lethal trigger_hurt, and void destinations.
        gated_tele_map = {}   # cell -> [(dest, targetname)]
        uncond_tele_map = {}  # cell -> [dest]
        tele_defs = []        # (tidx, tname, sf, box, src_cells, dst_cell, dest_drop, (tdx, tdy, tdz))
        rejected_teles = []   # (tidx, tname, sf, box, src_cells, (tdx, tdy, tdz), fail_kind, dmg_or_None)
        shaft_teles = []      # (tidx, tname, sf, box, dst_cell, dest_drop) for all teleporters (incl. mid-air)
        monster_teles = []    # (tname, sf, tr, tz0, tz1, dst_cell, (tdx, tdy, tdz), trig_cells)
        for tidx, (tr, tz, tdx, tdy, tdz, _tang) in enumerate(d.get('teleports', [])):
            tmeta = tele_meta_in.get(str(tidx)) or tele_meta_in.get(tidx) or {}
            tname = (tmeta.get('targetname') or '').strip()
            tsf_tele = int(tmeta.get('spawnflags', 0) or 0)
            th_tele = _tele_height(tidx)
            dst_cand = (int((tdx - XMIN) // C), int((tdy - YMIN) // C), tdz)
            dst_stand = dst_cand if dst_cand in all_sp_nodes else _resolve_sp_point_node(tdx, tdy, tdz)
            stand_hurt_dmg = (
                _hull_swept_hits_hurt(float(tdx), float(tdy), float(tdz), float(tdz), sp_uncond_tele_hurts)
                if sp_uncond_tele_hurts else None
            )
            fail_kind_t = None
            fail_dmg_t = None
            if dst_stand is not None and not hazard_at(dst_stand[0], dst_stand[1], dst_stand[2]) and stand_hurt_dmg is None:
                dst_valid = dst_stand
                dest_drop_t = None
            elif stand_hurt_dmg is not None and dst_stand is not None:
                dst_valid = None
                dest_drop_t = None
                fail_kind_t = 'hurt'
                fail_dmg_t = stand_hurt_dmg
            else:
                dst_valid, dest_drop_t, tinfo_d = _resolve_sp_drop_grid(
                    tdx, tdy, tdz, init_only=True, lethal_hurt_boxes=sp_uncond_tele_hurts,
                )
                if dst_valid is not None and tinfo_d.get('kind') == 'drop':
                    sp_elevated_tele_ok.add(tidx)
                elif dst_valid is None:
                    fail_kind_t = tinfo_d.get('kind')
                    fail_dmg_t = tinfo_d.get('dmg')
            tbox_s = (float(tr[0]), float(tr[1]), float(tz), float(tr[2]), float(tr[3]), float(tz) + th_tele)
            src_cells_t = [
                (ci, cj, tz)
                for ci in range((tr[0] - XMIN) // C, (tr[2] - XMIN) // C)
                for cj in range((tr[1] - YMIN) // C, (tr[3] - YMIN) // C)
            ]
            shaft_teles.append((tidx, tname, tsf_tele, tbox_s, dst_valid, dest_drop_t))
            tele_defs.append((tidx, tname, tsf_tele, tbox_s, src_cells_t, dst_valid, dest_drop_t, (float(tdx), float(tdy), float(tdz))))
            if dst_valid is None and fail_kind_t in ('hurt', 'hazard'):
                rejected_teles.append((tidx, tname, tsf_tele, tbox_s, src_cells_t, (float(tdx), float(tdy), float(tdz)), fail_kind_t, fail_dmg_t))
            tcells_m = _rect_nodes(tr, float(tz), float(tz) + th_tele, pad_xy=C, pad_z_lo=HEAD, pad_z_hi=0.0)
            if (tsf_tele & 1) == 0:  # not PLAYER_ONLY: monsters can use this teleporter
                monster_teles.append((tname, tsf_tele, tr, float(tz), float(tz) + th_tele, dst_valid,
                                      (float(tdx), float(tdy), float(tdz)), tcells_m))
            if dst_valid is None:
                continue
            for cell in src_cells_t:
                if tname:
                    gated_tele_map.setdefault(cell, []).append((dst_valid, tname))
                else:
                    uncond_tele_map.setdefault(cell, []).append(dst_valid)

        plat_defs = []  # (idx, tname, sf, src_cells, dst_cells, label)
        plat_ride_geo = {}  # idx -> (rect, z_low, z_top)
        door_defs = []  # (idx, cls, rect, z0, z1, key_req, tname, health, start_open, yes_shoot, sf, tgt, ktgt, label)
        door_stay_open = set()  # func_door indices with wait < 0 and not DOOR_TOGGLE (permanently leave init)
        button_defs = []  # (idx, rect, z0, z1, tname, tgt, ktgt, health, wait, sf, stance_cells, label)
        button_delay = {}
        door_delay = {}
        secret_door_boxes = []  # [(bmin, bmax)] for secret-alcove blind-pocket exemptions
        episode_gate_defs = []  # (idx, rect, z0, z1, ep_bits, tname, sf, label)
        boss_gate_defs = []     # (idx, rect, z0, z1, tname, sf, label)

        def _plat_edge_origin(mr_, cx_, cy_):
            """Return clamped interior plat point (px, py) nearest to exterior (cx, cy), or None if inside."""
            rx0_, ry0_, rx1_, ry1_ = float(mr_[0]), float(mr_[1]), float(mr_[2]), float(mr_[3])
            if rx0_ <= cx_ <= rx1_ and ry0_ <= cy_ <= ry1_:
                return None
            ix0_ = rx0_ + 1.0 if (rx1_ - rx0_) > 2.0 else 0.5 * (rx0_ + rx1_)
            ix1_ = rx1_ - 1.0 if (rx1_ - rx0_) > 2.0 else ix0_
            iy0_ = ry0_ + 1.0 if (ry1_ - ry0_) > 2.0 else 0.5 * (ry0_ + ry1_)
            iy1_ = ry1_ - 1.0 if (ry1_ - ry0_) > 2.0 else iy0_
            px_ = ix0_ if cx_ < ix0_ else (ix1_ if cx_ > ix1_ else cx_)
            py_ = iy0_ if cy_ < iy0_ else (iy1_ if cy_ > iy1_ else cy_)
            return px_, py_

        def _plat_edge_clear_cells(mr_, z_plat_, cand_cells_):
            """Filter plat boarding/disembarking cells to those with wall-free passage to/from the plat."""
            kept_ = set()
            for n_ in cand_cells_:
                cx_ = XMIN + n_[0] * C + C / 2.0
                cy_ = YMIN + n_[1] * C + C / 2.0
                pt_ = _plat_edge_origin(mr_, cx_, cy_)
                if pt_ is None:
                    kept_.add(n_)
                    continue
                px_, py_ = pt_
                z_hi_ = max(float(n_[2]), float(z_plat_))
                dist_ = math.hypot(cx_ - px_, cy_ - py_)
                steps_ = max(2, int(math.ceil(dist_ / 4.0)))
                clear_ = True
                for dz_ in (8.0, 28.0, HEAD - 4.0):
                    zz_ = z_hi_ + dz_
                    for t_ in range(0, steps_):
                        f_ = t_ / steps_
                        if solid_at(px_ + (cx_ - px_) * f_, py_ + (cy_ - py_) * f_, zz_):
                            clear_ = False
                            break
                    if not clear_:
                        break
                if clear_:
                    kept_.add(n_)
            return kept_

        for midx, mv in enumerate(movers_in):
            mcls = mv.get('classname', '')
            mr = mv.get('rect')
            if not mr:
                continue
            mz0, mz1 = float(mv['z0']), float(mv['z1'])
            mkeys = mv.get('keys') or {}
            msf = int(mkeys.get('spawnflags', 0) or 0)
            mtname = str(mkeys.get('targetname') or '').strip()
            mtgt = str(mkeys.get('target') or '').strip()
            mktgt = str(mkeys.get('killtarget') or '').strip()
            mhealth = float(mkeys.get('health', 0) or 0)
            mlabel = f'{mcls} #{midx} at ({mr[0]:g},{mr[1]:g})..({mr[2]:g},{mr[3]:g}) z={mz0:g}..{mz1:g}'
            if mcls == 'func_plat':
                delta = mv.get('delta') or (0, 0, -float(mkeys.get('height', 0) or 0))
                z_top = mz1
                z_low = z_top + float(delta[2])
                src_c = _plat_edge_clear_cells(
                    mr, z_low,
                    _rect_nodes(mr, z_low - 32.0, z_low + STEP + 1.0, pad_xy=32.0, pad_z_lo=0.0, pad_z_hi=0.0),
                )
                dst_c = _plat_edge_clear_cells(
                    mr, z_top,
                    _rect_nodes(mr, z_top - STEP - 1.0, z_top + STEP + 1.0, pad_xy=32.0, pad_z_lo=0.0, pad_z_hi=0.0),
                )
                plat_defs.append((midx, mtname, msf, src_c, dst_c, mlabel))
                plat_ride_geo[midx] = (mr, z_low, z_top)
            elif mcls == 'func_door':
                key_req = 'silver' if (msf & 16) else ('gold' if (msf & 8) else None)
                start_open = bool(msf & 1)
                mwait_d = float(mkeys.get('wait', 3) if mkeys.get('wait') is not None else 3)
                if mwait_d < 0 and not (msf & 32):
                    door_stay_open.add(midx)
                mdel_d = max(0.0, float(mkeys.get('delay', 0) or 0))
                if mdel_d > 0.0:
                    door_delay[midx] = mdel_d
                door_defs.append((midx, mcls, mr, mz0, mz1, key_req, mtname, mhealth, start_open, False, msf, mtgt, mktgt, mlabel))
            elif mcls == 'func_door_secret':
                yes_shoot = bool(msf & 16)
                mdel_s = max(0.0, float(mkeys.get('delay', 0) or 0))
                if mdel_s > 0.0:
                    door_delay[midx] = mdel_s
                door_defs.append((midx, mcls, mr, mz0, mz1, None, mtname, mhealth, False, yes_shoot, msf, mtgt, mktgt, mlabel))
                secret_door_boxes.append(((float(mr[0]), float(mr[1]), mz0 - HEAD), (float(mr[2]), float(mr[3]), mz1)))
            elif mcls == 'func_button':
                mwait = float(mkeys.get('wait', 1) if mkeys.get('wait') is not None else 1)
                mdel_b = max(0.0, float(mkeys.get('delay', 0) or 0))
                if mdel_b > 0.0:
                    button_delay[midx] = mdel_b
                stance = _rect_nodes(mr, mz0, mz1, pad_xy=48.0, pad_z_lo=HEAD + 8.0, pad_z_hi=32.0)
                sp_poi_cells.update(stance)
                button_defs.append((midx, mr, mz0, mz1, mtname, mtgt, mktgt, mhealth, mwait, msf, stance, mlabel))
            elif mcls == 'func_episodegate':
                episode_gate_defs.append((midx, mr, mz0, mz1, msf & 15, mtname, msf, mlabel))
            elif mcls == 'func_bossgate':
                boss_gate_defs.append((midx, mr, mz0, mz1, mtname, msf, mlabel))
                sp_poi_cells.update(_rect_nodes(mr, mz0, mz1, pad_xy=32.0, pad_z_lo=HEAD, pad_z_hi=0.0))

        exit_triggers = []  # (tidx, rect, z0, z1, sf, cells, label)
        brush_triggers = []  # (tidx, cls, rect, z0, z1, tname, tgt, ktgt, notouch, health, reusable, sf, cells, label)
        relay_triggers = []  # (tidx, tname, tgt, ktgt, sf, label)
        btrig_delay = {}     # tidx -> delay (s) for touch/shootable brush triggers
        relay_delay = {}     # tidx -> delay (s) for trigger_relay
        counter_delay = {}   # tidx -> delay (s) for trigger_counter
        counter_triggers = []  # (tidx, tname, tgt, ktgt, count, sf, label)
        for tidx, tr in enumerate(triggers_in):
            tcls = tr.get('classname', '')
            tkeys = tr.get('keys') or {}
            tsf = int(tkeys.get('spawnflags', 0) or 0)
            ttname = str(tkeys.get('targetname') or '').strip()
            ttgt = str(tkeys.get('target') or '').strip()
            tktgt = str(tkeys.get('killtarget') or '').strip()
            tdelay = max(0.0, float(tkeys.get('delay', 0) or 0))
            if 'rect' in tr:
                trr = tr['rect']
                tz0, tz1 = float(tr['z0']), float(tr['z1'])
                tcells = _rect_nodes(trr, tz0, tz1, pad_xy=C, pad_z_lo=HEAD, pad_z_hi=0.0)
                tlabel = f'{tcls} #{tidx} at ({trr[0]:g},{trr[1]:g})..({trr[2]:g},{trr[3]:g})'
                if tcls == 'trigger_changelevel':
                    exit_triggers.append((tidx, trr, tz0, tz1, tsf, tcells, tlabel))
                    sp_poi_cells.update(tcells)
                elif tcls == 'trigger_setskill':
                    sp_poi_cells.update(tcells)
                elif tcls == 'trigger_secret':
                    if tdelay > 0.0:
                        btrig_delay[tidx] = tdelay
                    sp_poi_cells.update(tcells)
                    brush_triggers.append((tidx, tcls, trr, tz0, tz1, ttname, ttgt, tktgt, bool(tsf & 1),
                                           float(tkeys.get('health', 0) or 0), False, tsf, tcells, tlabel))
                elif tcls in ('trigger_once', 'trigger_multiple'):
                    if tdelay > 0.0:
                        btrig_delay[tidx] = tdelay
                    twait = float(tkeys.get('wait', 0.2) if tkeys.get('wait') is not None else 0.2)
                    reusable = (tcls == 'trigger_multiple' and twait >= 0)
                    brush_triggers.append((tidx, tcls, trr, tz0, tz1, ttname, ttgt, tktgt, bool(tsf & 1),
                                           float(tkeys.get('health', 0) or 0), reusable, tsf, tcells, tlabel))
            elif tcls == 'trigger_relay':
                if tdelay > 0.0:
                    relay_delay[tidx] = tdelay
                relay_triggers.append((tidx, ttname, ttgt, tktgt, tsf, f'trigger_relay #{tidx}'))
            elif tcls == 'trigger_counter':
                if tdelay > 0.0:
                    counter_delay[tidx] = tdelay
                cnt = int(float(tkeys.get('count', 2) or 2))
                if cnt <= 0:
                    cnt = 2
                counter_triggers.append((tidx, ttname, ttgt, tktgt, cnt, tsf, f'trigger_counter #{tidx}'))

        if not exit_triggers:
            sp_problems.append('no trigger_changelevel exit found')

        key_items = []    # (iidx, key_kind, sf, cells, tgt, ktgt, label)
        wired_items = []  # (iidx, sf, cells, tgt, ktgt, label)
        for iidx, (icls, ix, iy, iz, iflags, ilab) in enumerate(items_in):
            imeta = item_meta_in.get(str(iidx)) or item_meta_in.get(iidx) or {}
            itgt = str(imeta.get('target') or '').strip()
            iktgt = str(imeta.get('killtarget') or '').strip()
            ii, ij = int((ix - XMIN) // C), int((iy - YMIN) // C)
            icells = {(ii + di, ij + dj, iz) for di in (-1, 0) for dj in (-1, 0) if (ii + di, ij + dj, iz) in all_sp_nodes}
            if icls == 'item_key1':
                key_items.append((iidx, 'silver', int(iflags or 0), icells, itgt, iktgt, f'{ilab} at ({ix},{iy},{iz})'))
            elif icls == 'item_key2':
                key_items.append((iidx, 'gold', int(iflags or 0), icells, itgt, iktgt, f'{ilab} at ({ix},{iy},{iz})'))
            elif itgt or iktgt:
                wired_items.append((iidx, int(iflags or 0), icells, itgt, iktgt, f'{ilab} at ({ix},{iy},{iz})'))

        wired_monsters = []  # (midx, cls, x, y, z, tname, tgt, ktgt, sf)
        for midx, mon in enumerate(monsters_in):
            mcls = mon.get('classname', '')
            msf = int(mon.get('spawnflags', 0) or 0)
            if mcls == 'monster_zombie' and (msf & 1):
                continue
            mkeys = mon.get('keys') or {}
            mtgt = str(mkeys.get('target') or '').strip()
            mktgt = str(mkeys.get('killtarget') or '').strip()
            if mtgt or mktgt:
                mtname = str(mkeys.get('targetname') or '').strip()
                wired_monsters.append((midx, mcls, float(mon['x']), float(mon['y']), float(mon['z']),
                                       mtname, mtgt, mktgt, msf))

        def _has_skill_flags():
            all_sfs = ([x[2] for x in key_items] + [x[1] for x in wired_items]
                       + [x[8] for x in wired_monsters] + [x[10] for x in door_defs]
                       + [x[9] for x in button_defs] + [x[2] for x in plat_defs]
                       + [x[6] for x in episode_gate_defs] + [x[5] for x in boss_gate_defs]
                       + [x[11] for x in brush_triggers] + [x[4] for x in relay_triggers]
                       + [x[5] for x in counter_triggers] + [x[4] for x in exit_triggers]
                       + [x[4] for x in hurt_defs])
            return any((sf & 1792) != 0 for sf in all_sfs)

        def _sp_neigh_fn(closed_boxes, fired_targets, active_plats, active_door_nodes=None, active_lift_adj=None, cut_jump_adj=None,
                         active_uncond_teles=None, active_gated_teles=None, hurt_boxes=(), blocked_tele_pairs=None):
            plat_adj = {}
            for pidx, ptname, _psf, psrc, pdst, _plab in active_plats:
                if ptname and ptname not in fired_targets:
                    continue
                if hurt_boxes and pidx in plat_ride_geo:
                    (rx0, ry0, rx1, ry1), zl_, zt_ = plat_ride_geo[pidx]
                    ix0, ix1 = (rx0 + 16.0, rx1 - 16.0) if (rx1 - rx0) >= 32.0 else (0.5 * (rx0 + rx1), 0.5 * (rx0 + rx1))
                    iy0, iy1 = (ry0 + 16.0, ry1 - 16.0) if (ry1 - ry0) >= 32.0 else (0.5 * (ry0 + ry1), 0.5 * (ry0 + ry1))
                    if any(
                        b0[0] <= ix0 and b1[0] >= ix1 and b0[1] <= iy0 and b1[1] >= iy1
                        and b0[2] < zt_ and b1[2] > zl_
                        for b0, b1 in hurt_boxes
                    ):
                        continue
                if psrc and pdst:
                    if closed_boxes and pidx in plat_ride_geo:
                        mr_p, zl_, zt_ = plat_ride_geo[pidx]
                        def _plat_step_blocked(n_, zp_):
                            cx_ = XMIN + n_[0] * C + C / 2.0
                            cy_ = YMIN + n_[1] * C + C / 2.0
                            fz_ = float(n_[2])
                            for bmin, bmax in closed_boxes:
                                if bmin[0] < cx_ < bmax[0] and bmin[1] < cy_ < bmax[1] and bmin[2] < fz_ < bmax[2]:
                                    return True
                            pt_ = _plat_edge_origin(mr_p, cx_, cy_)
                            if pt_ is None:
                                return False
                            px_, py_ = pt_
                            z_hi_ = fz_ if fz_ >= zp_ else zp_
                            p0_ = (px_, py_, z_hi_)
                            p1_ = (cx_, cy_, z_hi_)
                            return any(_seg_aabb_intersects(p0_, p1_, bmin, bmax) for bmin, bmax in closed_boxes)
                        src_list = [sc for sc in psrc if not _plat_step_blocked(sc, zl_)]
                        dst_list = [dc for dc in pdst if not _plat_step_blocked(dc, zt_)]
                    else:
                        src_list = psrc
                        dst_list = list(pdst)
                    if src_list and dst_list:
                        for sc in src_list:
                            plat_adj.setdefault(sc, []).extend(dst_list)
            if active_door_nodes is None:
                active_door_nodes = ()
            if active_lift_adj is None:
                active_lift_adj = {}
            if cut_jump_adj is None:
                cut_jump_adj = {}
            u_tmap = uncond_tele_map if active_uncond_teles is None else active_uncond_teles
            g_tmap = gated_tele_map if active_gated_teles is None else active_gated_teles

            def _node_blocked(n):
                if n in all_door_nodes and n not in active_door_nodes:
                    return True
                if not closed_boxes:
                    return False
                cx_ = XMIN + n[0] * C + C / 2.0
                cy_ = YMIN + n[1] * C + C / 2.0
                fz_ = float(n[2])
                for bmin, bmax in closed_boxes:
                    if bmin[0] < cx_ < bmax[0] and bmin[1] < cy_ < bmax[1] and bmin[2] < fz_ < bmax[2]:
                        return True
                return False

            def _edge_blocked(u, v):
                if not closed_boxes:
                    return False
                p0 = (XMIN + u[0] * C + C / 2.0, YMIN + u[1] * C + C / 2.0, float(u[2]))
                p1 = (XMIN + v[0] * C + C / 2.0, YMIN + v[1] * C + C / 2.0, float(v[2]))
                z_hi = p0[2] if p0[2] >= p1[2] else p1[2]
                p0h = (p0[0], p0[1], z_hi)
                p1h = (p1[0], p1[1], z_hi)
                for bmin, bmax in closed_boxes:
                    if p1[2] > p0[2] and _seg_aabb_intersects(p0, p0h, bmin, bmax):
                        return True
                    if _seg_aabb_intersects(p0h, p1h, bmin, bmax):
                        return True
                    if p1[2] < p0[2] and _seg_aabb_intersects(p1h, p1, bmin, bmax):
                        return True
                return False

            def _tele_land(dst):
                """Where a teleport to dst ends up: the floor below when the door floor at dst is gone (or None)."""
                if dst is None:
                    return None
                if dst not in all_door_nodes or dst in active_door_nodes:
                    return None if _node_blocked(dst) else dst
                for z_ in sorted((z_ for z_ in sp_nodes_by_col.get(dst[:2], ()) if z_ < dst[2]), reverse=True):
                    m = (dst[0], dst[1], z_)
                    if m in all_door_nodes and m not in active_door_nodes:
                        continue
                    if not _clear_band(dst[0], dst[1], z_, dst[2] + HEAD):
                        return None
                    return None if _node_blocked(m) or _edge_blocked(dst, m) else m
                return None

            def _fn(n, step=sp_step):
                if _node_blocked(n):
                    return
                step_eff = sp_step if (sp_custom_g and step == 40) else step
                for m in _neighbours_walk(n, step_eff, gravity=(sp_gravity if sp_custom_g else None)):
                    if not _node_blocked(m) and not _edge_blocked(n, m):
                        yield m
                for m in _neighbours_swim(n):
                    if not _node_blocked(m) and not _edge_blocked(n, m):
                        yield m
                for m in door_adj.get(n, ()):
                    if not _node_blocked(m) and not _edge_blocked(n, m):
                        yield m
                for dst in u_tmap.get(n, ()):
                    if blocked_tele_pairs and (n, dst) in blocked_tele_pairs:
                        continue
                    dst = _tele_land(dst)
                    if dst is not None:
                        yield dst
                for dst, tname in g_tmap.get(n, ()):
                    if blocked_tele_pairs and (n, dst) in blocked_tele_pairs:
                        continue
                    dst = _tele_land(dst) if tname in fired_targets else None
                    if dst is not None:
                        yield dst
                for dst in PUSH_EDGES.get(n, ()):
                    if dst in all_sp_nodes and not _node_blocked(dst):
                        yield dst
                for dst in plat_adj.get(n, ()):
                    if not _node_blocked(dst):
                        yield dst
                for dst in active_lift_adj.get(n, ()):
                    if not _node_blocked(dst):
                        yield dst
                for dst in cut_jump_adj.get(n, ()):
                    if not _node_blocked(dst) and not _edge_blocked(n, dst):
                        yield dst

            _fn.tele_land = _tele_land
            _fn.cut_jump_adj = cut_jump_adj
            _fn.node_blocked = _node_blocked
            _fn.active_door_nodes = active_door_nodes
            _fn.uncond_tele_map = u_tmap
            _fn.gated_tele_map = g_tmap
            return _fn

        def _plat_ride_of(u_, v_, fired=None):
            """Return (rect, z_low, z_top) when u_ -> v_ is a func_plat ride rather than walk/step."""
            if v_[2] - u_[2] <= 40:
                return None
            for pidx, ptname, _psf, psrc, pdst, _plab in plat_defs:
                if fired is not None and ptname and ptname not in fired:
                    continue
                if u_ in psrc and v_ in pdst and pidx in plat_ride_geo:
                    return plat_ride_geo[pidx]
            return None

        def _drop_hits_pbox(drop_seg, pmn, pmx):
            sx_, sy_, z_hi_, z_lo_ = drop_seg
            return _seg_aabb_intersects((sx_, sy_, z_hi_), (sx_, sy_, z_lo_), pmn, pmx)

        def _drop_hits_box(drop_seg, bx0_, by0_, bz0_, bx1_, by1_, bz1_):
            return _drop_hits_pbox(
                drop_seg,
                (bx0_ - 16.0, by0_ - 16.0, bz0_ - HEAD),
                (bx1_ + 16.0, by1_ + 16.0, bz1_),
            )

        def _resolve_drop_shaft_tele(drop_seg, base_node, active_on_fn, seen_teles=None):
            """Follow an elevated drop through any chained active untargeted trigger_teleport(s) in the shaft.
            Returns (final_landing_node, list_of_traversed_drop_segments)."""
            segs = []
            visited = set() if seen_teles is None else set(seen_teles)
            cur_drop = drop_seg
            cur_node = base_node
            while cur_drop is not None:
                sx_, sy_, z_hi_, z_lo_ = cur_drop
                best_z = None
                best_hit = None
                for tidx_t, tn_t, sf_t, box_t, dst_t, ddrop_t in shaft_teles:
                    if tn_t or not active_on_fn(sf_t):
                        continue
                    if _drop_hits_box(cur_drop, *box_t):
                        z_hit = max(z_lo_, min(z_hi_, box_t[5]))
                        if best_z is None or z_hit > best_z:
                            best_z = z_hit
                            best_hit = (tidx_t, dst_t, ddrop_t)
                if best_hit is None:
                    segs.append(cur_drop)
                    return cur_node, segs
                tidx_h, dst_h, ddrop_h = best_hit
                if z_hi_ > best_z + 1e-6:
                    segs.append((sx_, sy_, z_hi_, best_z))
                if tidx_h in visited:
                    return None, segs
                visited.add(tidx_h)
                cur_node = dst_h
                cur_drop = ddrop_h
            return cur_node, segs

        def _reach_without_touching(boxes, neigh, fired, enter=(), start_n=None, start_drop=None, tele_drop_edges=None):
            """Nodes reachable from start_n (default player_start) without touching any trigger volume in `boxes`
            (`enter` nodes also count when the trigger is first touched on them)."""
            st_n = sp_start_node if start_n is None else start_n
            pboxes = [
                ((b0[0] - 16.0, b0[1] - 16.0, b0[2] - HEAD), (b1[0] + 16.0, b1[1] + 16.0, b1[2]))
                for b0, b1 in boxes
            ]
            pt_ = lambda n: (XMIN + n[0] * C + C / 2.0, YMIN + n[1] * C + C / 2.0, float(n[2]))
            in_tbox = lambda p: any(
                pmn[0] < p[0] < pmx[0] and pmn[1] < p[1] < pmx[1] and pmn[2] < p[2] < pmx[2]
                for pmn, pmx in pboxes
            )
            seg_hits = lambda p0, p1: any(_seg_aabb_intersects(p0, p1, pmn, pmx) for pmn, pmx in pboxes)

            def _edge_hits(pu, pv):
                z_hi = max(pu[2], pv[2])
                pu2 = (pu[0], pu[1], z_hi)
                pm = (pv[0], pv[1], z_hi)
                return ((pv[2] > pu[2] and seg_hits(pu, pu2))
                        or seg_hits(pu2, pm)
                        or (pv[2] < pu[2] and seg_hits(pm, pv)))

            if st_n is None or not pboxes:
                return set()
            if start_drop is not None:
                s_drops = [start_drop] if (isinstance(start_drop, tuple) and len(start_drop) == 4 and not isinstance(start_drop[0], tuple)) else start_drop
                if any(_drop_hits_pbox(ds_, pmn, pmx) for ds_ in s_drops for pmn, pmx in pboxes):
                    return set()
            if in_tbox(pt_(st_n)):
                return {st_n} & set(enter)
            u_tmap_r = getattr(neigh, 'uncond_tele_map', uncond_tele_map)
            g_tmap_r = getattr(neigh, 'gated_tele_map', gated_tele_map)
            seen_ = {st_n}
            entered_ = set()
            dq_t = deque(seen_)
            while dq_t:
                u_ = dq_t.popleft()
                pu = pt_(u_)
                tele_u = set(u_tmap_r.get(u_, ()))
                for _td, _tn in g_tmap_r.get(u_, ()):
                    if _tn in fired:
                        tele_u.add(_td)
                if hasattr(neigh, 'tele_land'):
                    tele_u |= {d_l for d_l in (neigh.tele_land(d_) for d_ in tele_u) if d_l is not None}
                for v_ in neigh(u_, sp_step):
                    if v_ in seen_:
                        continue
                    pv = pt_(v_)
                    if v_ in tele_u and tele_drop_edges:
                        td_segs = tele_drop_edges.get((u_, v_))
                        if td_segs and any(_drop_hits_pbox(ds_, pmn, pmx) for ds_ in td_segs for pmn, pmx in pboxes):
                            continue
                    if in_tbox(pv):
                        if v_ in enter:
                            entered_.add(v_)
                        continue
                    if v_ not in tele_u:
                        ride = _plat_ride_of(u_, v_, fired)
                        if ride is not None:
                            (rx0, ry0, rx1, ry1), zl_, zt_ = ride
                            p_in = (min(max(pu[0], rx0), rx1), min(max(pu[1], ry0), ry1), float(zl_))
                            p_out = (min(max(pv[0], rx0), rx1), min(max(pv[1], ry0), ry1), float(zt_))
                            ix0, ix1 = (rx0 + 16.0, rx1 - 16.0) if (rx1 - rx0) >= 32.0 else (0.5 * (rx0 + rx1), 0.5 * (rx0 + rx1))
                            iy0, iy1 = (ry0 + 16.0, ry1 - 16.0) if (ry1 - ry0) >= 32.0 else (0.5 * (ry0 + ry1), 0.5 * (ry0 + ry1))
                            shaft_blocked = any(
                                pmn[0] <= ix0 and pmx[0] >= ix1 and pmn[1] <= iy0 and pmx[1] >= iy1
                                and pmn[2] < zt_ and pmx[2] > zl_
                                for pmn, pmx in pboxes
                            )
                            if shaft_blocked or _edge_hits(pu, p_in) or _edge_hits(p_out, pv):
                                continue
                        elif _edge_hits(pu, pv):
                            continue
                    seen_.add(v_)
                    dq_t.append(v_)
            return seen_ | entered_

        def _trigger_fall_nodes(
            trr, tz0, tz1, reach_nodes, cur_neigh,
            closed_raw=(), plat_rides=(), allow_open_pit=False, hurt_boxes=(),
            allow_runoff_land=False, runoff_live_nodes=None, runoff_pairs_out=None,
        ):
            """Return reachable nodes from which stepping/jumping/falling/riding touches a mid-air trigger box."""
            bx0_, by0_, bx1_, by1_ = float(trr[0]), float(trr[1]), float(trr[2]), float(trr[3])
            pmin = (bx0_ - 16.0, by0_ - 16.0, float(tz0) - HEAD)
            pmax = (bx1_ + 16.0, by1_ + 16.0, float(tz1))
            cut_j = getattr(cur_neigh, 'cut_jump_adj', None) or ()
            u_tmap_f = getattr(cur_neigh, 'uncond_tele_map', uncond_tele_map)
            g_tmap_f = getattr(cur_neigh, 'gated_tele_map', gated_tele_map)
            active_dn_f = getattr(cur_neigh, 'active_door_nodes', ())
            fall_pad = max(144.0, sp_max_gap + 16.0, (sp_open_pit_gap + 16.0) if (allow_open_pit or allow_runoff_land) else 0.0)
            cx_b = 0.5 * (bx0_ + bx1_)
            cy_b = 0.5 * (by0_ + by1_)

            def _runoff_landing_grid(tx_, ty_, z_ent_, uz_, a_air_, b_air_):
                ci_t_ = int((tx_ - XMIN) // C)
                cj_t_ = int((ty_ - YMIN) // C)
                if not (0 <= ci_t_ < NX and 0 <= cj_t_ < NY):
                    return None
                best_z = None
                for z_d in sp_nodes_by_col.get((ci_t_, cj_t_), ()):
                    if (ci_t_, cj_t_, z_d) in all_door_nodes:
                        if (ci_t_, cj_t_, z_d) not in active_dn_f:
                            continue
                        if a_air_ < z_d <= z_ent_ + 1e-6:
                            if best_z is None or z_d > best_z:
                                best_z = z_d
                if best_z is not None:
                    v_land = (ci_t_, cj_t_, best_z)
                elif a_air_ > BOT and (ci_t_, cj_t_, a_air_) in all_sp_nodes:
                    v_land = (ci_t_, cj_t_, a_air_)
                else:
                    return None
                z_land = float(v_land[2])
                if z_land >= uz_ - 1e-6:
                    return None
                if cur_neigh.node_blocked(v_land):
                    return None
                if closed_raw and any(_seg_aabb_intersects((tx_, ty_, z_ent_ + 28.0), (tx_, ty_, z_land + 28.0), b0, b1) for b0, b1 in closed_raw):
                    return None
                if hurt_boxes and any(_seg_aabb_intersects((tx_, ty_, z_ent_), (tx_, ty_, z_land), b0, b1) for b0, b1 in hurt_boxes):
                    return None
                if any(k in ('lava', 'slime') and lz0 < z_ent_ + HEAD and lz1 > z_land for lz0, lz1, k in liq_cols.get((ci_t_, cj_t_), ())):
                    return None
                if sp_prisms:
                    tbox_p = [(tx_ - 16.0, ty_ - 16.0), (tx_ + 16.0, ty_ - 16.0), (tx_ + 16.0, ty_ + 16.0), (tx_ - 16.0, ty_ + 16.0)]
                    if any(pz0_ < z_ent_ + HEAD and pz1_ > z_land and poly_poly_dist(tbox_p, P) <= 1e-6 and poly_clip_area(tbox_p, P) > 1e-6 for P, pz0_, pz1_, _ in sp_prisms):
                        return None
                if runoff_live_nodes is not None and v_land not in runoff_live_nodes:
                    return None
                return v_land

            hits = set()
            for u_ in reach_nodes:
                ux_ = XMIN + u_[0] * C + C / 2.0
                uy_ = YMIN + u_[1] * C + C / 2.0
                uz_ = float(u_[2])
                if u_ not in cut_j and not (bx0_ - fall_pad <= ux_ <= bx1_ + fall_pad and by0_ - fall_pad <= uy_ <= by1_ + fall_pad):
                    continue
                # Jump-up touch directly beneath trigger
                if pmin[0] <= ux_ <= pmax[0] and pmin[1] <= uy_ <= pmax[1] and (tz0 - HEAD - sp_jump_h) <= uz_ < tz1:
                    if _clear_band(u_[0], u_[1], uz_, min(tz0 + 1.0, uz_ + HEAD + sp_jump_h), strict_hi=False):
                        z_up_f = min(float(tz0) - HEAD + 1.0, uz_ + sp_jump_h)
                        if (not (closed_raw and any(_seg_aabb_intersects((ux_, uy_, uz_ + 28.0), (ux_, uy_, min(tz0 + 1.0, uz_ + sp_jump_h + 28.0)), b0, b1) for b0, b1 in closed_raw))
                                and not (hurt_boxes and any(_seg_aabb_intersects((ux_, uy_, uz_), (ux_, uy_, max(uz_, z_up_f)), b0, b1) for b0, b1 in hurt_boxes))):
                            hits.add(u_)
                            continue
                # Swept drop / gap / upward lift edge from u_ passing through trigger box
                hit_e = False
                tele_u = set(u_tmap_f.get(u_, ())) | {t_[0] for t_ in g_tmap_f.get(u_, ())}
                if hasattr(cur_neigh, 'tele_land'):
                    tele_u |= {d_l for d_l in (cur_neigh.tele_land(d_) for d_ in tele_u) if d_l is not None}
                for v_ in cur_neigh(u_, sp_step):
                    if v_ in tele_u or _plat_ride_of(u_, v_) is not None:
                        continue
                    vx_ = XMIN + v_[0] * C + C / 2.0
                    vy_ = YMIN + v_[1] * C + C / 2.0
                    vz_ = float(v_[2])
                    if ((vz_ <= uz_ and (_seg_aabb_intersects((ux_, uy_, uz_), (vx_, vy_, uz_), pmin, pmax)
                                         or _seg_aabb_intersects((vx_, vy_, uz_), (vx_, vy_, vz_), pmin, pmax)))
                            or (vz_ > uz_ and (_seg_aabb_intersects((ux_, uy_, uz_), (ux_, uy_, vz_), pmin, pmax)
                                               or _seg_aabb_intersects((ux_, uy_, vz_), (vx_, vy_, vz_), pmin, pmax)))):
                        hits.add(u_)
                        hit_e = True
                        break
                if hit_e:
                    continue
                # Open-pit fall-in (exits over lava/void) or horizontal run-off drop with landing-floor validation
                if (allow_open_pit or allow_runoff_land) and uz_ >= tz0 - HEAD:
                    tx0_ = min(max(ux_, bx0_ + 1.0), bx1_ - 1.0) if (bx1_ - bx0_) > 2.0 else cx_b
                    ty0_ = min(max(uy_, by0_ + 1.0), by1_ - 1.0) if (by1_ - by0_) > 2.0 else cy_b
                    t_cands = [(tx0_, ty0_)]
                    if not allow_open_pit and allow_runoff_land and (cx_b != tx0_ or cy_b != ty0_):
                        t_cands.append((cx_b, cy_b))
                    for tx_, ty_ in t_cands:
                        dist_h = math.hypot(tx_ - ux_, ty_ - uy_)
                        dist_eff = max(0.0, dist_h - 16.0) if (not allow_open_pit and allow_runoff_land) else dist_h
                        if not sp_custom_g and dist_eff > sp_open_pit_gap:
                            continue
                        z_ent = min(uz_, float(tz1) - 1.0)
                        v_land = None
                        ci_t = int((tx_ - XMIN) // C)
                        cj_t = int((ty_ - YMIN) // C)
                        if not allow_open_pit and allow_runoff_land:
                            if not (0 <= ci_t < NX and 0 <= cj_t < NY):
                                continue
                            best_ent = None
                            best_span = None
                            for alo_, ahi_ in PLAYER_AIR[ci_t][cj_t]:
                                if ahi_ - alo_ < HEAD:
                                    continue
                                lo_f = max(float(alo_), float(tz0) - HEAD + 1.0)
                                hi_f = min(float(ahi_) - HEAD, float(tz1) - 1.0, uz_)
                                if lo_f <= hi_f + 1e-6 and (best_ent is None or hi_f > best_ent):
                                    best_ent = hi_f
                                    best_span = (alo_, ahi_)
                            if best_ent is None:
                                continue
                            z_ent = best_ent
                            v_land = _runoff_landing_grid(tx_, ty_, z_ent, uz_, best_span[0], best_span[1])
                            if v_land is None:
                                continue
                        if not sp_custom_g:
                            if dist_eff <= sp_open_pit_gap:
                                clr_ok = (
                                    not (closed_raw and (any(_seg_aabb_intersects((ux_, uy_, uz_ + 28.0), (tx_, ty_, uz_ + 28.0), b0, b1) for b0, b1 in closed_raw)
                                                         or any(_seg_aabb_intersects((tx_, ty_, uz_ + 28.0), (tx_, ty_, z_ent + 28.0), b0, b1) for b0, b1 in closed_raw)))
                                    and not (hurt_boxes and (any(_seg_aabb_intersects((ux_, uy_, uz_), (tx_, ty_, uz_), b0, b1) for b0, b1 in hurt_boxes)
                                                             or any(_seg_aabb_intersects((tx_, ty_, uz_), (tx_, ty_, z_ent), b0, b1) for b0, b1 in hurt_boxes)))
                                    and _los_clear(ux_, uy_, uz_ + 28.0, tx_, ty_, uz_ + 28.0)
                                    and _los_clear(tx_, ty_, uz_ + 28.0, tx_, ty_, z_ent + 28.0)
                                )
                                if clr_ok and not allow_open_pit and allow_runoff_land:
                                    if dist_h > 1e-6:
                                        nseg_h = max(2, int(math.ceil(dist_h / (C * 0.5))))
                                        for seg_h in range(1, nseg_h + 1):
                                            u_sh = seg_h / nseg_h
                                            hx_ = ux_ + (tx_ - ux_) * u_sh
                                            hy_ = uy_ + (ty_ - uy_) * u_sh
                                            if not _clear_band(int((hx_ - XMIN) // C), int((hy_ - YMIN) // C), uz_ + 1e-6, uz_ + HEAD):
                                                clr_ok = False
                                                break
                                    if clr_ok and not _clear_band(ci_t, cj_t, z_ent + 1e-6, uz_ + HEAD):
                                        clr_ok = False
                                if clr_ok:
                                    hits.add(u_)
                                    if v_land is not None and runoff_pairs_out is not None:
                                        runoff_pairs_out.append((u_, v_land))
                                    if allow_open_pit or runoff_pairs_out is None or runoff_live_nodes is not None:
                                        break
                        else:
                            top_u = next((b for a, b in PLAYER_AIR[u_[0]][u_[1]] if a == u_[2]), uz_ + HEAD)
                            hr_u = max(0.0, float(top_u) - (uz_ + HEAD))
                            if allow_open_pit and 0 <= ci_t < NX and 0 <= cj_t < NY:
                                best_ent = None
                                for alo_, ahi_ in PLAYER_AIR[ci_t][cj_t]:
                                    if ahi_ - alo_ <= HEAD:
                                        continue
                                    lo_f = max(float(alo_), float(tz0) - HEAD + 1.0)
                                    hi_f = min(float(ahi_) - HEAD, float(tz1) - 1.0, uz_)
                                    if lo_f <= hi_f + 1e-6 and (best_ent is None or hi_f > best_ent):
                                        best_ent = hi_f
                                if best_ent is not None:
                                    z_ent = best_ent
                            dz_pit = z_ent - uz_
                            pit_lim = _sp_max_gap(sp_gravity, base_gap=128.0, dz=dz_pit, h_ceil=hr_u)

                            def _pit_arc_ok(walk_only=False):
                                if dist_h < 1e-6:
                                    if not _clear_band(u_[0], u_[1], z_ent + 1e-6, uz_ + HEAD):
                                        return False
                                    if closed_raw and any(_seg_aabb_intersects((ux_, uy_, uz_ + 28.0), (ux_, uy_, z_ent + 28.0), b0, b1) for b0, b1 in closed_raw):
                                        return False
                                    if hurt_boxes and any(_seg_aabb_intersects((ux_, uy_, uz_), (ux_, uy_, z_ent), b0, b1) for b0, b1 in hurt_boxes):
                                        return False
                                    return True
                                d_edge = min(float(C) * 0.5, dist_h) if walk_only else 0.0
                                rem_h = dist_h - d_edge
                                nseg_p = max(4, int(math.ceil(dist_h / (C * 0.5))))
                                qx0_, qy0_, qz0_, qf0_ = ux_, uy_, uz_ + 28.0, uz_
                                for seg_ in range(1, nseg_p + 1):
                                    u_s = seg_ / nseg_p
                                    d_s = dist_h * u_s
                                    qx1_ = ux_ + (tx_ - ux_) * u_s
                                    qy1_ = uy_ + (ty_ - uy_) * u_s
                                    if seg_ == nseg_p:
                                        zf1_ = z_ent
                                    elif walk_only:
                                        if d_s <= d_edge + 1e-6 or rem_h <= 1e-6:
                                            zf1_ = uz_
                                        else:
                                            u_d = (d_s - d_edge) / rem_h
                                            zf1_ = uz_ + dz_pit * u_d * u_d
                                    else:
                                        zf1_ = _jump_arc_z(uz_, z_ent, u_s, g=sp_gravity, h_ceil=hr_u)
                                    ci_ = int((qx1_ - XMIN) // C)
                                    cj_ = int((qy1_ - YMIN) // C)
                                    if not _clear_band(ci_, cj_, zf1_ + 1e-6, zf1_ + HEAD):
                                        return False
                                    qz1_ = zf1_ + 28.0
                                    if closed_raw and any(_seg_aabb_intersects((qx0_, qy0_, qz0_), (qx1_, qy1_, qz1_), b0, b1) for b0, b1 in closed_raw):
                                        return False
                                    if hurt_boxes and any(_seg_aabb_intersects((qx0_, qy0_, qf0_), (qx1_, qy1_, zf1_), b0, b1) for b0, b1 in hurt_boxes):
                                        return False
                                    qx0_, qy0_, qz0_, qf0_ = qx1_, qy1_, qz1_, zf1_
                                return True

                            arc_hit = (dist_eff <= pit_lim and _pit_arc_ok(walk_only=False))
                            if not arc_hit and dz_pit < -1e-6:
                                t_fall = math.sqrt(2.0 * (-dz_pit) / sp_gravity)
                                walk_lim = min(1024.0, 128.0 * (t_fall / (2.0 * JUMP_SPEED / DEFAULT_SP_GRAVITY)))
                                if dist_eff <= walk_lim and _pit_arc_ok(walk_only=True):
                                    arc_hit = True
                            if arc_hit:
                                hits.add(u_)
                                if v_land is not None and runoff_pairs_out is not None:
                                    runoff_pairs_out.append((u_, v_land))
                                if allow_open_pit or runoff_pairs_out is None or runoff_live_nodes is not None:
                                    break
            # Riding an active func_plat vertically through a mid-shaft trigger (even if a closed
            # door flush with the top of the shaft currently blocks stepping off onto dst_cells).
            for psrc, pmr, pz_low, pz_top in plat_rides:
                ix0_ = pmr[0] + 16.0 if (pmr[2] - pmr[0]) >= 32.0 else 0.5 * (pmr[0] + pmr[2])
                ix1_ = pmr[2] - 16.0 if (pmr[2] - pmr[0]) >= 32.0 else 0.5 * (pmr[0] + pmr[2])
                iy0_ = pmr[1] + 16.0 if (pmr[3] - pmr[1]) >= 32.0 else 0.5 * (pmr[1] + pmr[3])
                iy1_ = pmr[3] - 16.0 if (pmr[3] - pmr[1]) >= 32.0 else 0.5 * (pmr[1] + pmr[3])
                if not (ix0_ < pmax[0] and ix1_ > pmin[0] and iy0_ < pmax[1] and iy1_ > pmin[1]
                        and pz_low <= pmax[2] and pz_top >= pmin[2]):
                    continue
                r_src = psrc.intersection(reach_nodes)
                if not r_src:
                    continue
                rx_ = 0.5 * (max(float(ix0_), pmin[0]) + min(float(ix1_), pmax[0]))
                ry_ = 0.5 * (max(float(iy0_), pmin[1]) + min(float(iy1_), pmax[1]))
                z_hit_ = max(pz_low, min(pz_top, float(tz0) + 1.0))
                if closed_raw and any(_seg_aabb_intersects((rx_, ry_, pz_low + 28.0), (rx_, ry_, z_hit_ + 28.0), b0, b1) for b0, b1 in closed_raw):
                    continue
                if hurt_boxes and any(_seg_aabb_intersects((rx_, ry_, pz_low), (rx_, ry_, z_hit_), b0, b1) for b0, b1 in hurt_boxes):
                    continue
                hits.update(r_src)
            return hits

        def _los_from_reach(reach_nodes, tx, ty, tz, closed_raw=()):
            # Stratified sampling across distance bands (0..2048u) and azimuth sectors so
            # shootable buttons/triggers in high niches aren't occluded by only testing cells underneath.
            cands = []
            max_r2 = 2048.0 * 2048.0
            for ri, rj, rz in reach_nodes:
                rx, ry = XMIN + ri * C + C / 2.0, YMIN + rj * C + C / 2.0
                rez = rz + 46.0
                d2 = (rx - tx) ** 2 + (ry - ty) ** 2 + (rez - tz) ** 2
                if d2 <= max_r2:
                    cands.append((d2, rx, ry, rez))
            if not cands:
                return False
            cands.sort()
            tested = []
            for item in cands[:16]:
                tested.append(item)
            if len(cands) > 16:
                buckets = {}  # (sector_16, dist_band_8) -> [lo_z_cand, hi_z_cand]
                for item in cands[16:]:
                    d2, rx, ry, rez = item
                    ang_s = int(((math.atan2(ry - ty, rx - tx) + math.pi) / (2.0 * math.pi)) * 16.0) & 15
                    dband = min(7, int(math.sqrt(d2) // 256.0))
                    key = (ang_s, dband)
                    pair = buckets.get(key)
                    if pair is None:
                        buckets[key] = [item, item]
                    else:
                        if rez < pair[0][3] or (rez == pair[0][3] and d2 > pair[0][0]):
                            pair[0] = item
                        if rez > pair[1][3] or (rez == pair[1][3] and d2 > pair[1][0]):
                            pair[1] = item
                for lo_c, hi_c in buckets.values():
                    tested.append(lo_c)
                    if hi_c is not lo_c:
                        tested.append(hi_c)
            for _d2, rx, ry, rez in tested:
                if closed_raw and any(_seg_aabb_intersects((rx, ry, rez), (tx, ty, tz), bmin, bmax) for bmin, bmax in closed_raw):
                    continue
                if _los_clear(rx, ry, rez, tx, ty, tz):
                    return True
            return False

        def _button_touch_cells(mr_, mz0_, mz1_, stance_, reach_nodes, closed_raw=()):
            """Return reachable cells that can touch a func_button (standing stance, plus
            ceiling-checked gravity-scaled jump-up touch when `sp_jump_h > 40`)."""
            bcx_ = 0.5 * (mr_[0] + mr_[2])
            bcy_ = 0.5 * (mr_[1] + mr_[3])
            bcz_ = 0.5 * (mz0_ + mz1_)
            hits_ = set()
            rkeys_ = reach_nodes.keys() if isinstance(reach_nodes, dict) else reach_nodes
            for ci_, cj_, cz_ in (stance_ & rkeys_):
                px_, py_, pz_ = XMIN + ci_ * C + C / 2.0, YMIN + cj_ * C + C / 2.0, float(cz_) + 32.0
                if closed_raw and any(_seg_aabb_intersects((px_, py_, pz_), (bcx_, bcy_, bcz_), bmin, bmax) for bmin, bmax in closed_raw):
                    continue
                if _los_clear(px_, py_, pz_, bcx_, bcy_, bcz_):
                    hits_.add((ci_, cj_, cz_))
            if sp_jump_h > SP_DEFAULT_JUMP + 1e-6:
                jcands = _rect_nodes(mr_, mz0_, mz1_, pad_xy=48.0, pad_z_lo=HEAD + sp_jump_h, pad_z_hi=32.0) - stance_
                for ci_, cj_, cz_ in (jcands & rkeys_):
                    px_, py_ = XMIN + ci_ * C + C / 2.0, YMIN + cj_ * C + C / 2.0
                    z_top_j = min(float(mz0_) + 1.0, float(cz_) + HEAD + sp_jump_h)
                    if z_top_j < float(cz_) + HEAD:
                        continue
                    if not _clear_band(ci_, cj_, cz_, z_top_j, strict_hi=False):
                        continue
                    pz_j = min(float(mz0_) - 24.0, float(cz_) + sp_jump_h + 32.0)
                    if closed_raw and any(_seg_aabb_intersects((px_, py_, float(cz_) + 28.0), (px_, py_, pz_j), bmin, bmax) for bmin, bmax in closed_raw):
                        continue
                    if closed_raw and any(_seg_aabb_intersects((px_, py_, pz_j), (bcx_, bcy_, bcz_), bmin, bmax) for bmin, bmax in closed_raw):
                        continue
                    if _los_clear(px_, py_, pz_j, bcx_, bcy_, bcz_):
                        hits_.add((ci_, cj_, cz_))
            return hits_

        def _pt_rect_dist_xy(px_, py_, rx0_, ry0_, rx1_, ry1_):
            cx_ = rx0_ if px_ < rx0_ else (rx1_ if px_ > rx1_ else px_)
            cy_ = ry0_ if py_ < ry0_ else (ry1_ if py_ > ry1_ else py_)
            return math.hypot(px_ - cx_, py_ - cy_), cx_, cy_

        def _door_box_at(midx_d, tau_eff):
            pi_, pa_, _spd, mvx_, mvy_, mvz_, tm_ = door_motion[midx_d]
            if tau_eff <= 0.0:
                return pi_
            if tm_ <= 1e-9 or tau_eff >= tm_:
                return pa_
            a_ = tau_eff / tm_
            return (pi_[0] + a_ * mvx_, pi_[1] + a_ * mvy_, pi_[2] + a_ * mvz_,
                    pi_[3] + a_ * mvx_, pi_[4] + a_ * mvy_, pi_[5] + a_ * mvz_)

        def _eval_door_timing(removed_doors, seed_taus, trig_delay_boxes, pre_nodes, neigh_fn,
                              fired, active_lift_adj, closed_raw=(), new_neigh=None,
                              uncond_teles=None, gated_teles=None):
            """Unified delay/distance/motion timing check (320 u/s) for removed or wait<0 doors.

            `removed_doors`: {midx: (mode, dns_set, extra_delay)} where mode is 'kill' or 'retract'.
            `seed_taus`: iterable of (node, init_tau) where init_tau = -trigger_delay (or 0.0 when
                per-door delays are passed in `extra_delay`).
            Returns `(boardable_mids, cross_landings, crossed_mids)`.
            """
            if not removed_doors or not seed_taus:
                return set(), set(), set()
            all_rem_dns = set()
            node_doors = {}
            for m_, (mode_, dns_, ed_) in removed_doors.items():
                all_rem_dns.update(dns_)
                for dn_ in dns_:
                    node_doors.setdefault(dn_, []).append((m_, mode_, ed_))
            if not all_rem_dns:
                return set(), set(), set()

            u_tmap = getattr(neigh_fn, 'uncond_tele_map', None) if uncond_teles is None else uncond_teles
            g_tmap = getattr(neigh_fn, 'gated_tele_map', None) if gated_teles is None else gated_teles
            if u_tmap is None:
                u_tmap = {}
            if g_tmap is None:
                g_tmap = {}

            _pt_g = lambda n_: (XMIN + n_[0] * C + C / 2.0, YMIN + n_[1] * C + C / 2.0, float(n_[2]))

            # Start-side nodes reachable without using any phase (init or act) or ride edge of removed doors
            rem_all_phase_dns = {
                dn_ for dn_, owners_ in door_node_owners.items()
                if any(op_[0] in removed_doors for op_ in owners_)
            } | all_rem_dns
            rem_lift_pairs = {
                (lu_, lv_) for m_ in removed_doors for lu_, lv_ in door_lift_edges.get(m_, ())
            }
            start_side = set()
            dq_ss = deque()
            if pre_nodes:
                for pn_ in pre_nodes:
                    if pn_ not in rem_all_phase_dns and pn_ not in start_side:
                        start_side.add(pn_)
                        dq_ss.append(pn_)
            for s_, _t in seed_taus:
                if s_ is not None and s_ not in rem_all_phase_dns and s_ not in start_side:
                    start_side.add(s_)
                    dq_ss.append(s_)
            while dq_ss:
                u_ = dq_ss.popleft()
                for v_ in neigh_fn(u_, sp_step):
                    if v_ not in rem_all_phase_dns and v_ not in start_side and (u_, v_) not in rem_lift_pairs:
                        start_side.add(v_)
                        dq_ss.append(v_)

            has_new_ride_dest = {
                m_: (
                    mode_ == 'retract' and m_ in door_lift_edges and m_ in door_motion
                    and any(
                        (m_, 'act') in door_node_owners.get(lv_, ())
                        and lv_ not in all_rem_dns and lv_ not in start_side
                        for _lu, lv_ in door_lift_edges[m_]
                    )
                )
                for m_, (mode_, _dns, _ed) in removed_doors.items()
            }
            tau_limit = max(
                (ed_ + (min(30.0, door_motion[m_][6]) if (mode_ == 'retract' and m_ in door_motion) else 0.0))
                for m_, (mode_, _dns, ed_) in removed_doors.items()
            )
            pad_tboxes = [
                (((b0[0] - 16.0, b0[1] - 16.0, b0[2] - HEAD),
                  (b1[0] + 16.0, b1[1] + 16.0, b1[2])), float(d_b))
                for (b0, b1), d_b in (trig_delay_boxes or ())
            ]

            def _clamp_trig_tau(n_, tau_):
                if not pad_tboxes:
                    return tau_
                px_, py_, pz_ = _pt_g(n_)
                for (b0, b1), d_b in pad_tboxes:
                    if b0[0] < px_ < b1[0] and b0[1] < py_ < b1[1] and b0[2] < pz_ < b1[2]:
                        if -d_b > tau_:
                            tau_ = -d_b
                return tau_

            def _door_z_at(dn_, tau_, m_, mode_, ed_):
                vx_, vy_, vz_ = _pt_g(dn_)
                te_ = tau_ - ed_
                if mode_ == 'kill':
                    return vz_ if te_ <= 1e-9 else None
                if m_ not in door_motion:
                    return vz_ if te_ <= 1e-9 else None
                tm_ = door_motion[m_][6]
                if te_ >= tm_ - 1e-9 and (m_, 'act') not in door_node_owners.get(dn_, ()):
                    return None
                bx0, by0, _bz0, bx1, by1, bz1 = _door_box_at(m_, te_)
                pxy_ = 4.0 if te_ <= 1e-9 else 0.0
                if not (bx0 - pxy_ <= vx_ <= bx1 + pxy_ and by0 - pxy_ <= vy_ <= by1 + pxy_):
                    return None
                return bz1

            def _support_z(dn_, tau_, uz_prev=None):
                best_z = None
                for m_, mode_, ed_ in node_doors.get(dn_, ()):
                    zt_ = _door_z_at(dn_, tau_, m_, mode_, ed_)
                    if zt_ is None:
                        continue
                    if uz_prev is not None and zt_ > uz_prev + sp_lift_jump_h:
                        continue
                    if best_z is None or zt_ > best_z:
                        best_z = zt_
                return best_z

            def _jclear_t(a_, b_):
                return (
                    not (closed_raw and any(_seg_aabb_intersects(a_, b_, b0, b1) for b0, b1 in closed_raw))
                    and _los_clear(a_[0], a_[1], a_[2], b_[0], b_[1], b_[2])
                )

            def _can_board_moving_door(m_, u_, tau_board):
                pi_, pa_, _spd, mvx_, mvy_, mvz_, _tm = door_motion[m_]
                ux_, uy_, uz_ = _pt_g(u_)
                if abs(mvx_) <= 1e-6 and abs(mvy_) <= 1e-6:
                    bx_ = _door_box_at(m_, tau_board)
                    return bx_[5] <= uz_ + sp_lift_jump_h
                d0_xy, _, _ = _pt_rect_dist_xy(ux_, uy_, pi_[0], pi_[1], pi_[3], pi_[4])
                v_j = math.sqrt(2.0 * sp_gravity * sp_lift_jump_h) if sp_lift_jump_h > 0.0 else 0.0
                drop_e = max(0.0, uz_ - min(pi_[5], pa_[5]))
                dt_max = (
                    min(2.0, (v_j + math.sqrt(v_j * v_j + 2.0 * sp_gravity * drop_e)) / sp_gravity)
                    if sp_gravity > 0.0 else 0.0
                )
                for k_ in range(9):
                    dt_ = 0.0 if k_ == 0 else (dt_max * k_ / 8.0)
                    bx0, by0, _bz0, bx1, by1, bz1 = _door_box_at(m_, tau_board + dt_)
                    if k_ == 0:
                        if bz1 > uz_ + sp_lift_jump_h:
                            continue
                    else:
                        z_arc = uz_ + v_j * dt_ - 0.5 * sp_gravity * dt_ * dt_
                        if bz1 > z_arc:
                            continue
                    dh_, px_, py_ = _pt_rect_dist_xy(ux_, uy_, bx0, by0, bx1, by1)
                    if dh_ > d0_xy + 24.0 + 320.0 * dt_:
                        continue
                    if dh_ > d0_xy + 8.0:
                        zm_ = max(uz_, bz1) + 32.0
                        if not _jclear_t((ux_, uy_, zm_), (px_, py_, zm_)):
                            continue
                        pic_ = int((px_ - XMIN) // C)
                        pjc_ = int((py_ - YMIN) // C)
                        if not (0 <= pic_ < NX and 0 <= pjc_ < NY and _clear_band(pic_, pjc_, bz1, bz1 + HEAD)):
                            continue
                    return True
                return False

            boardable_mids = set()
            cross_landings = set()
            cross_sources = {}
            board_sources = []
            best_tau = {}
            parent_t = {}
            pq_t = []
            h_hop_cc = sp_retract_hop + 16.0
            tried_away_hop = set()

            seed_map = {}
            for s_, t0_ in seed_taus:
                if s_ is None:
                    continue
                tc_ = _clamp_trig_tau(s_, float(t0_))
                if s_ not in seed_map or tc_ < seed_map[s_]:
                    seed_map[s_] = tc_
            for s_, t0_ in seed_map.items():
                if s_ in all_rem_dns:
                    for m_, mode_, ed_ in node_doors.get(s_, ()):
                        if has_new_ride_dest.get(m_) and _support_z(s_, t0_) is not None:
                            boardable_mids.add(m_)
                    if _support_z(s_, t0_) is not None and t0_ <= tau_limit:
                        best_tau[(s_, 1)] = t0_
                        heapq.heappush(pq_t, (t0_, s_, 1))
                else:
                    if t0_ <= tau_limit:
                        best_tau[(s_, 0)] = t0_
                        heapq.heappush(pq_t, (t0_, s_, 0))

            hop_land = None
            while pq_t:
                while pq_t:
                    tau_u, u_, cr_ = heapq.heappop(pq_t)
                    if tau_u > best_tau.get((u_, cr_), 1e18) + 1e-9 or tau_u > tau_limit:
                        continue
                    ux_, uy_, uz_ = _pt_g(u_)
                    z_u_eff = _support_z(u_, tau_u) if cr_ == 1 else uz_
                    if cr_ == 1 and z_u_eff is None:
                        continue
                    tele_u = set(u_tmap.get(u_, ()))
                    for _td, _tn in g_tmap.get(u_, ()):
                        if _tn in fired:
                            tele_u.add(_td)
                    if hasattr(neigh_fn, 'tele_land'):
                        tele_u |= {d_l for d_l in (neigh_fn.tele_land(d_) for d_ in tele_u) if d_l is not None}
                    lift_u = set(active_lift_adj.get(u_, ())) if active_lift_adj else set()
                    for v_ in neigh_fn(u_, sp_step):
                        if v_ in tele_u or v_ in lift_u or _plat_ride_of(u_, v_, fired) is not None:
                            continue
                        vx_, vy_, vz_ = _pt_g(v_)
                        tau_v = tau_u + math.hypot(vx_ - ux_, vy_ - uy_) / 320.0
                        if v_ in all_rem_dns:
                            if cr_ == 0:
                                for m_, mode_, ed_ in node_doors.get(v_, ()):
                                    if has_new_ride_dest.get(m_) and m_ not in boardable_mids:
                                        if _can_board_moving_door(m_, u_, tau_v - 24.0 / 320.0 - ed_):
                                            boardable_mids.add(m_)
                                            board_sources.append((u_, 0))
                            if tau_v <= tau_limit and _support_z(v_, tau_v, uz_prev=z_u_eff) is not None:
                                if tau_v < best_tau.get((v_, 1), 1e18) - 1e-9:
                                    best_tau[(v_, 1)] = tau_v
                                    parent_t[(v_, 1)] = (u_, cr_)
                                    heapq.heappush(pq_t, (tau_v, v_, 1))
                            elif cr_ == 0:
                                # Horizontal bridge sliding away from start edge (e.g. angle=0): allow short hop onto moving bridge
                                for m_, mode_, ed_ in node_doors.get(v_, ()):
                                    if mode_ != 'retract' or (u_, m_) in tried_away_hop or m_ not in door_motion:
                                        continue
                                    tried_away_hop.add((u_, m_))
                                    for w_ in removed_doors[m_][1]:
                                        wx_, wy_, wz_ = _pt_g(w_)
                                        dh_w = math.hypot(wx_ - ux_, wy_ - uy_)
                                        if dh_w > h_hop_cc + max(0.0, uz_ - wz_):
                                            continue
                                        tau_w = tau_u + dh_w / 320.0
                                        if tau_w > tau_limit:
                                            continue
                                        zw_ = _support_z(w_, tau_w, uz_prev=uz_)
                                        if zw_ is not None and _jclear_t((ux_, uy_, max(uz_, zw_) + 32.0), (wx_, wy_, max(uz_, zw_) + 32.0)):
                                            if tau_w < best_tau.get((w_, 1), 1e18) - 1e-9:
                                                best_tau[(w_, 1)] = tau_w
                                                parent_t[(w_, 1)] = (u_, 0)
                                                heapq.heappush(pq_t, (tau_w, w_, 1))
                        else:
                            if cr_ == 0:
                                tau_v = _clamp_trig_tau(v_, tau_v)
                                if tau_v <= tau_limit and tau_v < best_tau.get((v_, 0), 1e18) - 1e-9:
                                    best_tau[(v_, 0)] = tau_v
                                    parent_t[(v_, 0)] = (u_, 0)
                                    heapq.heappush(pq_t, (tau_v, v_, 0))
                            else:
                                if (z_u_eff >= vz_ - sp_lift_jump_h and v_ not in start_side
                                        and (v_, 0) not in best_tau
                                        and (new_neigh is None or not new_neigh.node_blocked(v_))):
                                    cross_landings.add(v_)
                                    cross_sources.setdefault(v_, []).append(u_)
                                    # Keep running across intermediate static islands to time later removed segments
                                    tau_v = _clamp_trig_tau(v_, tau_v)
                                    if tau_v <= tau_limit and tau_v < best_tau.get((v_, 0), 1e18) - 1e-9:
                                        best_tau[(v_, 0)] = tau_v
                                        parent_t[(v_, 0)] = (u_, 1)
                                        heapq.heappush(pq_t, (tau_v, v_, 0))

                # Short hop (<= sp_retract_hop clear gap, gravity-scaled) off the last supported bridge cells;
                # re-enqueue newly hopped landings so multi-bridge runs continue across intermediate islands.
                reached_br = [
                    (u_, tau_u, _pt_g(u_), _support_z(u_, tau_u))
                    for (u_, cr_), tau_u in best_tau.items()
                    if cr_ == 1 and u_ in all_rem_dns
                ]
                reached_br = [(u_, tau_u, q_, zq_) for u_, tau_u, q_, zq_ in reached_br if zq_ is not None]
                if not reached_br:
                    break
                if hop_land is None:
                    hop_land = set()
                    for l_ in all_rem_dns:
                        tele_l = set(u_tmap.get(l_, ()))
                        for _td, _tn in g_tmap.get(l_, ()):
                            if _tn in fired:
                                tele_l.add(_td)
                        if hasattr(neigh_fn, 'tele_land'):
                            tele_l |= {d_l for d_l in (neigh_fn.tele_land(d_) for d_ in tele_l) if d_l is not None}
                        lift_l = set(active_lift_adj.get(l_, ())) if active_lift_adj else set()
                        cj_l = getattr(neigh_fn, 'cut_jump_adj', None)
                        cj_s = cj_l.get(l_, ()) if cj_l else ()
                        for v_ in neigh_fn(l_, sp_step):
                            if (v_ not in all_rem_dns and v_ not in start_side
                                    and v_ not in tele_l and v_ not in lift_l and v_ not in cj_s
                                    and _plat_ride_of(l_, v_, fired) is None
                                    and (new_neigh is None or not new_neigh.node_blocked(v_))):
                                hop_land.add(v_)
                land_ = {vn_ for vn_ in hop_land if vn_ not in cross_landings and (vn_, 0) not in best_tau}
                if not land_:
                    break
                for vn_ in land_:
                    p_ = _pt_g(vn_)
                    p32 = (p_[0], p_[1], p_[2] + 32.0)
                    cands_ = []
                    for un_, _tu, q_, zq_ in reached_br:
                        if zq_ >= p_[2] - sp_lift_jump_h:
                            dh_ = math.hypot(q_[0] - p_[0], q_[1] - p_[1])
                            if dh_ <= h_hop_cc + max(0.0, zq_ - p_[2]):
                                cands_.append((_tu + dh_ / 320.0, dh_, un_, q_, zq_))
                    cands_.sort()
                    for tau_h, _dh, un_, q_, zq_ in cands_:
                        q32 = (q_[0], q_[1], zq_ + 32.0)
                        if _jclear_t(q32, p32) or (
                            zq_ > p_[2]
                            and _jclear_t(q32, (p_[0], p_[1], zq_ + 32.0))
                            and _jclear_t((p_[0], p_[1], zq_ + 32.0), p32)
                        ):
                            cross_landings.add(vn_)
                            cross_sources.setdefault(vn_, []).append(un_)
                            tau_v = _clamp_trig_tau(vn_, tau_h)
                            if tau_v <= tau_limit and tau_v < best_tau.get((vn_, 0), 1e18) - 1e-9:
                                best_tau[(vn_, 0)] = tau_v
                                parent_t[(vn_, 0)] = (un_, 1)
                                heapq.heappush(pq_t, (tau_v, vn_, 0))
                            break

            crossed_mids = set()
            island_reach_cache = {}
            def _static_reach_from(src_):
                r_ = island_reach_cache.get(src_)
                if r_ is not None:
                    return r_
                r_ = {src_}
                dq_i = deque([src_])
                while dq_i:
                    ui_ = dq_i.popleft()
                    for vi_ in neigh_fn(ui_, sp_step):
                        if vi_ not in rem_all_phase_dns and vi_ not in r_ and (ui_, vi_) not in rem_lift_pairs:
                            r_.add(vi_)
                            dq_i.append(vi_)
                island_reach_cache[src_] = r_
                return r_

            def _credit_chain(start_st):
                seen_c = set()
                cur_ = start_st
                while cur_ is not None and cur_ not in seen_c:
                    seen_c.add(cur_)
                    wn_, wcr_ = cur_
                    if wcr_ == 1:
                        tw_ = best_tau.get((wn_, 1))
                        if tw_ is not None:
                            for m_, mode_, ed_ in node_doors.get(wn_, ()):
                                if _door_z_at(wn_, tw_, m_, mode_, ed_) is not None:
                                    crossed_mids.add(m_)
                    cur_ = parent_t.get(cur_)

            for v_land, us_ in cross_sources.items():
                for u_ in us_:
                    # Find the off-bridge entry node for this contiguous bridge run; ignore landings
                    # already reachable statically from that entry (e.g. stepping back onto an island or its pit).
                    cur_ = (u_, 1)
                    seen_r = set()
                    entry_0 = None
                    while cur_ is not None and cur_ not in seen_r:
                        seen_r.add(cur_)
                        if cur_[1] == 0:
                            entry_0 = cur_[0]
                            break
                        cur_ = parent_t.get(cur_)
                    if entry_0 is not None and entry_0 not in start_side:
                        if v_land in _static_reach_from(entry_0):
                            continue
                    _credit_chain((u_, 1))
            for bs_ in board_sources:
                _credit_chain(bs_)

            return boardable_mids, cross_landings, crossed_mids

        def _simulate_sp(skill_bit, ignore_keys=(), ignore_sources=(), serverflags=0,
                         start_node=None, start_drop=None, seal_doors=()):
            seal_door_set = set(seal_doors)
            active_on = lambda sf: skill_bit == 0 or (sf & skill_bit) == 0
            base_start = sp_start_node if start_node is None else start_node
            base_drop = sp_start_drop if start_node is None else start_drop
            sim_start, eff_drops = _resolve_drop_shaft_tele(base_drop, base_start, active_on)
            a_hurts = [h for h in hurt_defs if active_on(h[4])]
            start_hurt_hit = None
            if sim_start is not None:
                # Reject starts hitting any active lethal trigger_hurt at t=0 (skill-specific
                # hurts, or targetname-d hurts on a drop-shaft teleporter landing/drop; at t=0
                # nothing has been killtargeted yet).
                init_lethal_h = [(ht_, hb_, hdmg_) for ht_, hb_, hdmg_, _htn, _hsf, hleth_, _hl in a_hurts if hleth_]
                if init_lethal_h:
                    sx_0 = XMIN + sim_start[0] * C + C / 2.0
                    sy_0 = YMIN + sim_start[1] * C + C / 2.0
                    sf_0 = float(sim_start[2])
                    for ht_, hb_, hdmg_ in init_lethal_h:
                        if (_hull_swept_hits_hurt(sx_0, sy_0, sf_0, sf_0, [(hb_, hdmg_)]) is not None
                                or (eff_drops and any(_drop_hits_box(ds_, *hb_) for ds_ in eff_drops))):
                            start_hurt_hit = (ht_, hdmg_)
                            sim_start = None
                            eff_drops = []
                            break
            a_keys = [k for k in key_items if active_on(k[2])]
            a_witems = [w for w in wired_items if active_on(w[1])]
            a_wmons = [m for m in wired_monsters if active_on(m[8])]
            a_doors = [dr for dr in door_defs if active_on(dr[10])]
            a_buttons = [b for b in button_defs if active_on(b[9])]
            a_plats = [p for p in plat_defs if active_on(p[2])]
            a_egates = [eg for eg in episode_gate_defs if active_on(eg[6])]
            a_bgates = [bg for bg in boss_gate_defs if active_on(bg[5])]
            a_uncond_teles = {}
            a_gated_teles = {}
            a_teles = []
            tele_drop_edges = {}
            for tidx_t, tn_t, sf_t, _tbox, src_cells_t, dst_t, ddrop_t, _tdorig in tele_defs:
                if not active_on(sf_t):
                    continue
                eff_dst_t, eff_tdrops_t = _resolve_drop_shaft_tele(ddrop_t, dst_t, active_on, seen_teles={tidx_t})
                if src_cells_t:
                    a_teles.append((tidx_t, tn_t, set(src_cells_t), eff_dst_t, eff_tdrops_t))
                    if eff_dst_t is not None:
                        for sc_ in src_cells_t:
                            if tn_t:
                                a_gated_teles.setdefault(sc_, []).append((eff_dst_t, tn_t))
                            else:
                                a_uncond_teles.setdefault(sc_, []).append(eff_dst_t)
                            if eff_tdrops_t:
                                tele_drop_edges[(sc_, eff_dst_t)] = eff_tdrops_t
            a_btrigs = [t for t in brush_triggers if active_on(t[11])]
            a_relays = [r for r in relay_triggers if active_on(r[4])]
            a_counters = [c for c in counter_triggers if active_on(c[5])]
            a_exits = [e for e in exit_triggers if active_on(e[4])]

            unlocked_keys = set()
            collected_keys = {'silver': set(), 'gold': set()}
            fired_targets = set()
            killed_targets = set()
            imm_fired_targets = set()
            imm_killed_targets = set()
            # targetname -> set of activator IDs; targetname -> bool (reusable activator)
            target_sources = {}
            target_reusable = {}
            open_doors = set()
            activated_doors = set()
            open_key_groups = {'silver': set(), 'gold': set()}
            player_activated_buttons = set()
            player_activated_triggers = set()

            relay_by_tname = {}
            for ridx_, rtn_, rtg_, rkt_, _rsf, _rlab in a_relays:
                if rtn_:
                    relay_by_tname.setdefault(rtn_, []).append((rtg_, rkt_, relay_delay.get(ridx_, 0.0)))

            def _trigger_effects_timed(base_delay, tgt_, ktgt_):
                fires_d, kills_d = {}, {}
                pq_e = []
                if ktgt_:
                    kills_d[ktgt_] = base_delay
                if tgt_:
                    fires_d[tgt_] = base_delay
                    heapq.heappush(pq_e, (base_delay, tgt_))
                while pq_e:
                    d_cur, cur_t = heapq.heappop(pq_e)
                    if d_cur > fires_d.get(cur_t, 1e18) + 1e-9:
                        continue
                    for rtg_, rkt_, rdel_ in relay_by_tname.get(cur_t, ()):
                        dn_ = d_cur + rdel_
                        if rkt_ and dn_ < kills_d.get(rkt_, 1e18) - 1e-9:
                            kills_d[rkt_] = dn_
                        if rtg_ and dn_ < fires_d.get(rtg_, 1e18) - 1e-9:
                            fires_d[rtg_] = dn_
                            heapq.heappush(pq_e, (dn_, rtg_))
                return fires_d, kills_d

            kill_trigger_boxes = {}
            fire_trigger_boxes = {}
            for tidx_, _tcl, trr_, tz0_, tz1_, _ttn, ttg_, tkt_, notouch_, thealth_, _reus, _tsf, _tc, _tlb in a_btrigs:
                if notouch_ or thealth_ > 0 or f'trig_{tidx_}' in ignore_sources:
                    continue
                fmap, kmap = _trigger_effects_timed(btrig_delay.get(tidx_, 0.0), ttg_, tkt_)
                if kmap or fmap:
                    tbox_ = ((float(trr_[0]), float(trr_[1]), tz0_), (float(trr_[2]), float(trr_[3]), tz1_))
                    for kn_, kd_ in kmap.items():
                        kill_trigger_boxes.setdefault(kn_, []).append((tidx_, tbox_, kd_))
                    for fn_, fd_ in fmap.items():
                        fire_trigger_boxes.setdefault(fn_, []).append((tidx_, tbox_, fd_))
            kill_prune_sig = {}
            fire_prune_sig = {}

            # Group linked func_door brushes (QuakeC LinkDoors: touching AABBs, neither DOOR_DONT_LINK=4)
            n_ad = len(a_doors)
            d_parent = list(range(n_ad))
            def _dfind(x_):
                while d_parent[x_] != x_:
                    d_parent[x_] = d_parent[d_parent[x_]]
                    x_ = d_parent[x_]
                return x_
            for i_ in range(n_ad):
                if a_doors[i_][1] != 'func_door' or (a_doors[i_][10] & 4):
                    continue
                r1, z10, z11 = a_doors[i_][2], a_doors[i_][3], a_doors[i_][4]
                for j_ in range(i_ + 1, n_ad):
                    if a_doors[j_][1] != 'func_door' or (a_doors[j_][10] & 4):
                        continue
                    r2, z20, z21 = a_doors[j_][2], a_doors[j_][3], a_doors[j_][4]
                    if (r1[0] <= r2[2] + 1e-6 and r2[0] <= r1[2] + 1e-6
                            and r1[1] <= r2[3] + 1e-6 and r2[1] <= r1[3] + 1e-6
                            and z10 <= z21 + 1e-6 and z20 <= z11 + 1e-6):
                        ri_, rj_ = _dfind(i_), _dfind(j_)
                        if ri_ != rj_:
                            d_parent[rj_] = ri_
            door_groups = {}  # gid -> [dr, ...]
            for i_, dr_ in enumerate(a_doors):
                door_groups.setdefault(_dfind(i_), []).append(dr_)
            door_gid_by_midx = {}
            group_key_req = {}
            group_tnames = {}
            group_touch_cells = {}
            group_block_boxes = {}
            for gid, members in door_groups.items():
                gkey = None
                gtn = set()
                tcells = set()
                bboxes = []
                for dr_ in members:
                    door_gid_by_midx[dr_[0]] = gid
                    if dr_[5] is not None and gkey is None:
                        gkey = dr_[5]
                    if dr_[6]:
                        gtn.add(dr_[6])
                    mr_, mz0_, mz1_ = dr_[2], dr_[3], dr_[4]
                    tcells.update(_rect_nodes(mr_, mz0_, mz1_, pad_xy=32.0, pad_z_lo=HEAD, pad_z_hi=0.0))
                    bboxes.append(((float(mr_[0]), float(mr_[1]), mz0_ - HEAD), (float(mr_[2]), float(mr_[3]), mz1_)))
                group_key_req[gid] = gkey
                group_tnames[gid] = gtn
                group_touch_cells[gid] = tcells
                group_block_boxes[gid] = bboxes

            def _emit_target(src_id, tgt, ktgt, reusable=False, delay=0.0):
                if src_id in ignore_sources:
                    return False
                changed = False
                if tgt:
                    if tgt not in fired_targets:
                        fired_targets.add(tgt)
                        changed = True
                    if delay <= 0.0 and tgt not in imm_fired_targets:
                        imm_fired_targets.add(tgt)
                        changed = True
                    s = target_sources.setdefault(tgt, set())
                    if src_id not in s:
                        s.add(src_id)
                        changed = True
                    if reusable and not target_reusable.get(tgt):
                        target_reusable[tgt] = True
                        changed = True
                if ktgt:
                    if ktgt not in killed_targets:
                        killed_targets.add(ktgt)
                        changed = True
                    if delay <= 0.0 and ktgt not in imm_killed_targets:
                        imm_killed_targets.add(ktgt)
                        changed = True
                return changed

            def _min_key_crossings(kkind, cur_reach, cur_neigh):
                """0-1 BFS: minimum number of already-open kkind-key door groups crossed from start."""
                og_boxes = [(og, group_block_boxes[og]) for og in open_key_groups[kkind]]
                if not og_boxes or sim_start is None or sim_start not in cur_reach:
                    return {n_: 0 for n_ in cur_reach}
                def _node_groups(n_):
                    cx_ = XMIN + n_[0] * C + C / 2.0
                    cy_ = YMIN + n_[1] * C + C / 2.0
                    fz_ = float(n_[2])
                    out_g = ()
                    for og, bbs in og_boxes:
                        if any(b0[0] < cx_ < b1[0] and b0[1] < cy_ < b1[1] and b0[2] < fz_ < b1[2] for b0, b1 in bbs):
                            out_g = out_g + (og,)
                    return out_g
                ng_cache = {}
                dist_k = {sim_start: 0}
                dq_01 = deque([sim_start])
                while dq_01:
                    u_ = dq_01.popleft()
                    du = dist_k[u_]
                    gu = ng_cache.get(u_)
                    if gu is None:
                        gu = _node_groups(u_)
                        ng_cache[u_] = gu
                    pu = (XMIN + u_[0] * C + C / 2.0, YMIN + u_[1] * C + C / 2.0, float(u_[2]))
                    for v_ in cur_neigh(u_, sp_step):
                        if v_ not in cur_reach:
                            continue
                        gv = ng_cache.get(v_)
                        if gv is None:
                            gv = _node_groups(v_)
                            ng_cache[v_] = gv
                        pv = (XMIN + v_[0] * C + C / 2.0, YMIN + v_[1] * C + C / 2.0, float(v_[2]))
                        w = 0
                        for og, bbs in og_boxes:
                            if og in gu:
                                continue
                            if og in gv or any(_seg_aabb_intersects(pu, pv, b0, b1) for b0, b1 in bbs):
                                w = 1
                                break
                        nd = du + w
                        if nd < dist_k.get(v_, 10 ** 9):
                            dist_k[v_] = nd
                            if w == 0:
                                dq_01.appendleft(v_)
                            else:
                                dq_01.append(v_)
                return dist_k

            def _seed_taus_from_pre(entries_, pre_nodes, neigh_fn):
                """Boundary nodes entering `entries_` from `pre_nodes`, each seeded with -delay."""
                pad_e = [
                    (((b0[0] - 16.0, b0[1] - 16.0, b0[2] - HEAD),
                      (b1[0] + 16.0, b1[1] + 16.0, b1[2])), float(d_e))
                    for _ti, (b0, b1), d_e in entries_
                ]
                def _entry_delay(u_, v_):
                    pv_ = (XMIN + v_[0] * C + C / 2.0, YMIN + v_[1] * C + C / 2.0, float(v_[2]))
                    pu_ = (XMIN + u_[0] * C + C / 2.0, YMIN + u_[1] * C + C / 2.0, float(u_[2])) if u_ is not None else None
                    hit_d = []
                    for (b0, b1), d_e in pad_e:
                        if ((b0[0] < pv_[0] < b1[0] and b0[1] < pv_[1] < b1[1] and b0[2] < pv_[2] < b1[2])
                                or (pu_ is not None and _seg_aabb_intersects(pu_, pv_, b0, b1))):
                            hit_d.append(d_e)
                    return min(hit_d) if hit_d else min(d_e for _, d_e in pad_e)
                out_s = []
                if pre_nodes:
                    for u_ in pre_nodes:
                        for v_ in neigh_fn(u_, sp_step):
                            if v_ not in pre_nodes:
                                out_s.append((v_, -_entry_delay(u_, v_)))
                elif sim_start is not None:
                    out_s.append((sim_start, -_entry_delay(None, sim_start)))
                return out_s

            reach_cur = {}
            active_door_nodes = set()
            active_lift_adj = {}
            reached_door_phases = set()
            barred_phases = set()  # door floors removed before the player can reach them
            barred_runoff_trigs = set()  # non-exit triggers whose run-off-only landings cannot reach the exit
            runoff_only_trigs = {}  # tidx -> set of run-off landing nodes (only when fired solely via run-off)
            cut_floors = {}  # door phase -> nodes usable before a killtarget trigger touched on the door removes it
            cut_jumps = {}  # pre-trigger node -> {solid/surviving landing nodes} jumped to when the bridge vanishes

            def _restart_without(phases_):
                """Forget everything gained by crossing door floors that were gone before they could be reached."""
                barred_phases.update(phases_)
                for st_ in (unlocked_keys, fired_targets, killed_targets, imm_fired_targets, imm_killed_targets,
                            target_sources, target_reusable, open_doors,
                            activated_doors, player_activated_buttons, player_activated_triggers, reached_door_phases,
                            kill_prune_sig, fire_prune_sig, runoff_only_trigs,
                            *collected_keys.values(), *open_key_groups.values()):
                    st_.clear()

            neigh_cur = _sp_neigh_fn([], fired_targets, a_plats, active_door_nodes, active_lift_adj, cut_jumps,
                                     active_uncond_teles=a_uncond_teles, active_gated_teles=a_gated_teles)
            active_hurt_boxes = []
            blocked_tele_tidxs = set()
            blocked_tele_pairs = set()
            for _iter in range(64 + 64 * (len(a_doors) + len(a_btrigs))):
                closed_boxes = []
                closed_raw = []
                # Active lethal trigger_hurt volumes block player movement/drops (like lava/slime),
                # but are NOT added to closed_raw because trigger brushes do not block weapon LOS.
                # Widen Z by SP_TRIGGER_HURT_Z_PAD (2u) for Quake's SV_LinkEdict +/-1u absbox growth
                # on player + trigger so flush/<=2u-gap floor & overhead hurts trigger touch, while
                # keeping X/Y at +/-15.5 so walkway cells beside a pit stay open.
                hurt_zpad = SP_TRIGGER_HURT_Z_PAD + 1e-3
                active_hurt_boxes = [
                    ((hb_[0] - 15.5, hb_[1] - 15.5, hb_[2] - (HEAD + hurt_zpad)),
                     (hb_[3] + 15.5, hb_[4] + 15.5, hb_[5] + hurt_zpad))
                    for _ht, hb_, _hdmg, htn_, _hsf, hleth_, _hl in a_hurts
                    if hleth_ and not (htn_ and htn_ in killed_targets)
                ]
                if active_hurt_boxes:
                    closed_boxes.extend(active_hurt_boxes)
                # QuakeC hub gates: func_bossgate is solid whenever (serverflags & 15) != 15;
                # func_episodegate is solid whenever (serverflags & ep_bits) != 0.
                if (serverflags & 15) != 15:
                    for _bidx, bmr, bmz0, bmz1, bmtname, _bmsf, _bmlab in a_bgates:
                        if bmtname and bmtname in killed_targets:
                            continue
                        closed_boxes.append(((float(bmr[0]), float(bmr[1]), bmz0 - HEAD), (float(bmr[2]), float(bmr[3]), bmz1)))
                        closed_raw.append(((float(bmr[0]), float(bmr[1]), bmz0), (float(bmr[2]), float(bmr[3]), bmz1)))
                for _eidx, emr, emz0, emz1, ep_bits, emtname, _emsf, _emlab in a_egates:
                    if ep_bits and (serverflags & ep_bits) != 0:
                        if emtname and emtname in killed_targets:
                            continue
                        closed_boxes.append(((float(emr[0]), float(emr[1]), emz0 - HEAD), (float(emr[2]), float(emr[3]), emz1)))
                        closed_raw.append(((float(emr[0]), float(emr[1]), emz0), (float(emr[2]), float(emr[3]), emz1)))
                # Precompute non-free key-locked groups per color for key-consumption checks
                nonfree_key_groups = {'silver': set(), 'gold': set()}
                for gid, gkey in group_key_req.items():
                    if gkey is None:
                        continue
                    members = door_groups[gid]
                    if any(m[0] in seal_door_set for m in members):
                        continue
                    if (group_tnames[gid] & fired_targets) or any(m[8] or (m[6] and m[6] in killed_targets) for m in members):
                        continue
                    nonfree_key_groups[gkey].add(gid)
                prev_open_cnt = len(open_doors)
                prev_act_cnt = len(activated_doors)
                cross_cost_cache = {}
                for dr in a_doors:
                    midx, mcls, mr, mz0, mz1, key_req, mtname, mhealth, start_open, yes_shoot, _msf, _mtgt, _mktgt, _mlab = dr
                    gid = door_gid_by_midx[midx]
                    gkey = group_key_req[gid]
                    gtn = group_tnames[gid]
                    if midx in seal_door_set:
                        closed_boxes.append(((float(mr[0]), float(mr[1]), mz0 - HEAD), (float(mr[2]), float(mr[3]), mz1)))
                        closed_raw.append(((float(mr[0]), float(mr[1]), mz0), (float(mr[2]), float(mr[3]), mz1)))
                        continue
                    is_open = (midx in open_doors) or start_open
                    is_act = (midx in activated_doors)
                    if not is_open:
                        if gkey is not None:
                            members = door_groups[gid]
                            # QuakeC door_use() opens a key door without checking/consuming a key
                            # whenever its targetname is fired.
                            trig_open = bool(gtn & fired_targets)
                            free_open = trig_open or any(m[8] or (m[6] and m[6] in killed_targets) for m in members)
                            if free_open:
                                is_open = True
                                if trig_open:
                                    is_act = True
                            elif gid in open_key_groups[gkey]:
                                is_open = True
                                is_act = True
                            elif collected_keys[gkey]:
                                n_keys_have = len(collected_keys[gkey])
                                if n_keys_have >= len(nonfree_key_groups[gkey]):
                                    is_open = True
                                    is_act = True
                                    open_key_groups[gkey].add(gid)
                                elif reach_cur:
                                    tcells = group_touch_cells[gid] & reach_cur.keys()
                                    if tcells:
                                        if gkey not in cross_cost_cache:
                                            cross_cost_cache[gkey] = _min_key_crossings(gkey, reach_cur, neigh_cur)
                                        cc = cross_cost_cache[gkey]
                                        min_prev = min((cc.get(c_, 10 ** 9) for c_ in tcells), default=10 ** 9)
                                        if min_prev + 1 <= n_keys_have:
                                            is_open = True
                                            is_act = True
                                            open_key_groups[gkey].add(gid)
                        elif mcls == 'func_door':
                            # QuakeC LinkDoors propagates targetname to the linked door master,
                            # so naming one half locks all touching halves without DOOR_DONT_LINK.
                            if not gtn or (gtn & fired_targets) or (mtname and mtname in killed_targets):
                                is_open = True
                                is_act = not (mtname and mtname in killed_targets)
                            elif mhealth > 0 and reach_cur and _los_from_reach(
                                reach_cur, 0.5 * (mr[0] + mr[2]), 0.5 * (mr[1] + mr[3]), 0.5 * (mz0 + mz1)
                            ):
                                is_open = True
                                is_act = True
                        elif mcls == 'func_door_secret':
                            if not mtname or yes_shoot or mtname in fired_targets or mtname in killed_targets:
                                is_open = True
                                is_act = not (mtname and mtname in killed_targets)
                    elif start_open and not is_act and mcls == 'func_door':
                        # DOOR_START_OPEN starts retracted at pos_init and moves to pos_act when activated
                        if mtname and mtname in killed_targets:
                            is_act = False
                        elif not gtn or (gtn & fired_targets):
                            is_act = True
                        elif mhealth > 0 and reach_cur and _los_from_reach(
                            reach_cur, 0.5 * (mr[0] + mr[2]), 0.5 * (mr[1] + mr[3]), 0.5 * (mz0 + mz1)
                        ):
                            is_act = True
                        elif gkey is not None and gkey in unlocked_keys:
                            is_act = True
                    if is_open:
                        open_doors.add(midx)
                        if mcls == 'func_door' and not (mtname and mtname in killed_targets):
                            for m_ in door_groups[gid]:
                                open_doors.add(m_[0])
                    else:
                        closed_boxes.append(((float(mr[0]), float(mr[1]), mz0 - HEAD), (float(mr[2]), float(mr[3]), mz1)))
                        closed_raw.append(((float(mr[0]), float(mr[1]), mz0), (float(mr[2]), float(mr[3]), mz1)))
                    if is_act:
                        activated_doors.add(midx)
                        if mcls == 'func_door':
                            for m_ in door_groups[gid]:
                                if not (m_[6] and m_[6] in killed_targets):
                                    activated_doors.add(m_[0])

                active_door_phases = set()
                active_lift_adj = {}
                for dr in a_doors:
                    midx = dr[0]
                    mtname = dr[6]
                    if midx in seal_door_set:
                        active_door_phases.add((midx, 'init'))
                        continue
                    if mtname and mtname in killed_targets:
                        defer_k = (
                            mtname not in imm_killed_targets
                            and any(ei_ in player_activated_triggers and kd_ > 0.0
                                    for ei_, _, kd_ in kill_trigger_boxes.get(mtname, ()))
                        )
                        if (midx, 'init') in reached_door_phases or defer_k:
                            active_door_phases.add((midx, 'init'))
                        if (midx, 'act') in reached_door_phases or (defer_k and midx in activated_doors):
                            active_door_phases.add((midx, 'act'))
                        continue
                    gtn_ = group_tnames[door_gid_by_midx[midx]]
                    if midx in door_stay_open and gtn_ and (gtn_ & fired_targets):
                        defer_f = (
                            not (gtn_ & imm_fired_targets)
                            and any(ei_ in player_activated_triggers and fd_ > 0.0
                                    for fn_ in (gtn_ & fired_targets)
                                    for ei_, _, fd_ in fire_trigger_boxes.get(fn_, ()))
                        )
                        if (midx, 'init') in reached_door_phases or defer_f:
                            active_door_phases.add((midx, 'init'))
                    else:
                        active_door_phases.add((midx, 'init'))
                    if midx in activated_doors:
                        active_door_phases.add((midx, 'act'))
                active_door_phases -= barred_phases
                for dr in a_doors:
                    midx = dr[0]
                    if midx in activated_doors and (midx, 'init') in active_door_phases:
                        for lu_, lv_ in door_lift_edges.get(midx, ()):
                            active_lift_adj.setdefault(lu_, []).append(lv_)
                active_door_nodes = {
                    dn_ for dn_, owners_ in door_node_owners.items()
                    if any(op_ in active_door_phases and (op_ not in cut_floors or dn_ in cut_floors[op_]) for op_ in owners_)
                }

                blocked_tele_pairs = set()
                blocked_tele_tidxs = set()
                if active_hurt_boxes:
                    for tidx_b, _tn_b, sc_set_b, edst_b, etdrops_b in a_teles:
                        if edst_b is None:
                            continue
                        ex_b = XMIN + edst_b[0] * C + C / 2.0
                        ey_b = YMIN + edst_b[1] * C + C / 2.0
                        ef_b = float(edst_b[2])
                        dst_hit_h = any(
                            b0[0] < ex_b < b1[0] and b0[1] < ey_b < b1[1] and b0[2] < ef_b < b1[2]
                            for b0, b1 in active_hurt_boxes
                        )
                        drop_hit_h = bool(
                            etdrops_b and any(
                                _drop_hits_pbox(ds_, b0, b1)
                                for ds_ in etdrops_b for b0, b1 in active_hurt_boxes
                            )
                        )
                        if dst_hit_h or drop_hit_h:
                            blocked_tele_tidxs.add(tidx_b)
                            for sc_b in sc_set_b:
                                blocked_tele_pairs.add((sc_b, edst_b))

                neigh_cur = _sp_neigh_fn(
                    closed_boxes, fired_targets, a_plats, active_door_nodes, active_lift_adj, cut_jumps,
                    active_uncond_teles=a_uncond_teles, active_gated_teles=a_gated_teles,
                    hurt_boxes=active_hurt_boxes, blocked_tele_pairs=blocked_tele_pairs,
                )
                new_reach = (
                    _bfs_multi([sim_start], neigh_cur, step=sp_step, valid_nodes=all_sp_nodes)
                    if (sim_start is not None and not neigh_cur.node_blocked(sim_start))
                    else {}
                )
                progressed = (len(new_reach) != len(reach_cur)
                              or len(open_doors) != prev_open_cnt
                              or len(activated_doors) != prev_act_cnt)
                reach_cur = new_reach
                for dn_ in active_door_nodes:
                    if dn_ in reach_cur:
                        for op_ in door_node_owners[dn_]:
                            if op_ in active_door_phases:
                                reached_door_phases.add(op_)

                # Keys & wired items
                for iidx, kkind, _sf, icells, itgt, iktgt, _ilab in a_keys:
                    if icells & reach_cur.keys():
                        if kkind not in ignore_keys and iidx not in collected_keys[kkind]:
                            collected_keys[kkind].add(iidx)
                            unlocked_keys.add(kkind)
                            progressed = True
                        if _emit_target(f'item_{iidx}', itgt, iktgt):
                            progressed = True
                for iidx, _sf, icells, itgt, iktgt, _ilab in a_witems:
                    if icells & reach_cur.keys():
                        if _emit_target(f'item_{iidx}', itgt, iktgt):
                            progressed = True

                # Buttons (guard against pressing through a solid wall or closed door;
                # in QuakeC, func_button with a targetname can still be touched/shot AND
                # can also be fired remotely with no player nearby)
                for midx, mr, mz0, mz1, mtname, mtgt, mktgt, mhealth, mwait, _msf, stance, _mlab in a_buttons:
                    bcx, bcy, bcz = 0.5 * (mr[0] + mr[2]), 0.5 * (mr[1] + mr[3]), 0.5 * (mz0 + mz1)
                    remote_btn = bool(mtname and mtname in fired_targets)
                    reachable_btn = remote_btn
                    if not reachable_btn:
                        reachable_btn = bool(_button_touch_cells(mr, mz0, mz1, stance, reach_cur, closed_raw=closed_raw))
                    if not reachable_btn and mhealth > 0 and reach_cur:
                        reachable_btn = _los_from_reach(reach_cur, bcx, bcy, bcz, closed_raw=closed_raw)
                    if reachable_btn:
                        if not remote_btn and (mtgt or mktgt):
                            player_activated_buttons.add(midx)
                        b_del = button_delay.get(midx, 0.0)
                        if remote_btn and mtname not in imm_fired_targets:
                            b_del += 1.0
                        if _emit_target(f'btn_{midx}', mtgt, mktgt, reusable=(mwait >= 0), delay=b_del):
                            progressed = True

                # Brush triggers (standing inside, falling/jumping/riding through mid-air, or shootable)
                active_plat_rides = [
                    (psrc, *plat_ride_geo[pidx])
                    for pidx, ptname, _psf, psrc, _pdst, _plab in a_plats
                    if (not ptname or ptname in fired_targets) and psrc and pidx in plat_ride_geo
                ]
                active_tele_drops = [
                    ds_ for tidx_a, tn_t, sc_set, _edst, etdrops in a_teles
                    if (tidx_a not in blocked_tele_tidxs and etdrops
                        and (not tn_t or tn_t in fired_targets) and (sc_set & reach_cur.keys()))
                    for ds_ in etdrops
                ]
                active_drops = eff_drops + active_tele_drops if active_tele_drops else eff_drops
                for tidx, tcls, trr, tz0, tz1, ttname, ttgt, tktgt, notouch, thealth, reusable, _tsf, tcells, _tlab in a_btrigs:
                    remote_t = bool(ttname and ttname in fired_targets)
                    fired_t = remote_t
                    via_runoff_only = False
                    runoff_lands_t = None
                    if not fired_t and not notouch:
                        if tcells & reach_cur.keys():
                            fired_t = True
                        elif active_drops and any(_drop_hits_box(ds_, float(trr[0]), float(trr[1]), tz0, float(trr[2]), float(trr[3]), tz1) for ds_ in active_drops):
                            fired_t = True
                        elif reach_cur:
                            rpairs_t = []
                            fhits_t = _trigger_fall_nodes(
                                trr, tz0, tz1, reach_cur, neigh_cur,
                                closed_raw=closed_raw, plat_rides=active_plat_rides,
                                hurt_boxes=active_hurt_boxes,
                                allow_runoff_land=(tidx not in barred_runoff_trigs),
                                runoff_pairs_out=rpairs_t,
                            )
                            if fhits_t:
                                fired_t = True
                                runoff_u_t = {u_ for u_, _v in rpairs_t}
                                if not (fhits_t - runoff_u_t):
                                    if not (thealth > 0 and _los_from_reach(
                                        reach_cur, 0.5 * (trr[0] + trr[2]), 0.5 * (trr[1] + trr[3]), 0.5 * (tz0 + tz1),
                                        closed_raw=closed_raw,
                                    )):
                                        via_runoff_only = True
                                        runoff_lands_t = {v_ for _u, v_ in rpairs_t}
                            elif thealth > 0:
                                fired_t = _los_from_reach(
                                    reach_cur, 0.5 * (trr[0] + trr[2]), 0.5 * (trr[1] + trr[3]), 0.5 * (tz0 + tz1),
                                    closed_raw=closed_raw,
                                )
                    if fired_t:
                        # Sticky for this pass: a later non-run-off activation may only exist because of
                        # what this trigger itself unlocked (self/relay targetname, path behind its gate).
                        if via_runoff_only and f'trig_{tidx}' not in ignore_sources:
                            runoff_only_trigs.setdefault(tidx, set()).update(runoff_lands_t)
                        if not remote_t and not notouch and (ttgt or tktgt):
                            player_activated_triggers.add(tidx)
                        t_del = btrig_delay.get(tidx, 0.0)
                        if remote_t and ttname not in imm_fired_targets:
                            t_del += 1.0
                        if _emit_target(f'trig_{tidx}', ttgt, tktgt, reusable=reusable, delay=t_del):
                            progressed = True

                # Doors with outgoing target/killtarget
                for dr in a_doors:
                    midx, mcls, mr, mz0, mz1, key_req, mtname, _mh, start_open, _ys, _msf, mtgt, mktgt, _mlab = dr
                    if not (mtgt or mktgt):
                        continue
                    if midx in open_doors:
                        near_d = _rect_nodes(mr, mz0, mz1, pad_xy=32.0, pad_z_lo=HEAD, pad_z_hi=0.0)
                        if (near_d & reach_cur.keys()) or (mtname and mtname in fired_targets):
                            d_del = door_delay.get(midx, 0.0)
                            if not (near_d & reach_cur.keys()) and mtname not in imm_fired_targets:
                                d_del += 1.0
                            if _emit_target(f'door_{midx}', mtgt, mktgt, delay=d_del):
                                progressed = True

                # Monsters with target/killtarget (including monsters teleporting in from closets)
                for midx, mcls, mx, my, mz, mtname, mtgt, mktgt, _msf in a_wmons:
                    if mcls == 'monster_boss' and mtname and mtname not in fired_targets:
                        continue
                    mnode = _resolve_point_node(mx, my, mz)
                    killable = (mnode in reach_cur) if mnode is not None else False
                    if not killable and reach_cur:
                        killable = _los_from_reach(reach_cur, mx, my, mz + 32.0, closed_raw=closed_raw)
                    if not killable and monster_teles and reach_cur:
                        mspec_ = MONSTER_SPECS.get(mcls)
                        m_hxy = float(mspec_[1]) if mspec_ else 16.0
                        m_eh = float(mspec_[3]) if mspec_ else 64.0
                        closet_walk = None
                        for tname_m, tsf_m, tr_m, tz0_m, tz1_m, dst_m, (tdx_m, tdy_m, tdz_m), tcells_m in monster_teles:
                            if not active_on(tsf_m):
                                continue
                            if tname_m and tname_m not in fired_targets:
                                continue
                            # Monster either sits inside trigger_teleport or walks into it in its closet
                            can_enter = (tr_m[0] - m_hxy <= mx <= tr_m[2] + m_hxy
                                         and tr_m[1] - m_hxy <= my <= tr_m[3] + m_hxy
                                         and tz0_m - m_eh <= mz <= tz1_m)
                            if not can_enter and mnode is not None and tcells_m:
                                if closet_walk is None:
                                    closet_walk = _bfs_multi([mnode], _neighbours_walk, step=STEP)
                                can_enter = bool(tcells_m & closet_walk.keys())
                            if not can_enter:
                                continue
                            if ((dst_m is not None and dst_m in reach_cur)
                                    or _los_from_reach(reach_cur, tdx_m, tdy_m, tdz_m + 32.0, closed_raw=closed_raw)):
                                killable = True
                                break
                    if killable and _emit_target(f'mon_{midx}', mtgt, mktgt):
                        progressed = True

                # Relays & counters
                for tidx, ttname, ttgt, tktgt, _tsf, _tlab in a_relays:
                    if ttname and ttname in fired_targets:
                        r_del = relay_delay.get(tidx, 0.0) + (0.0 if ttname in imm_fired_targets else 1.0)
                        if _emit_target(f'relay_{tidx}', ttgt, tktgt, reusable=bool(target_reusable.get(ttname)), delay=r_del):
                            progressed = True
                for tidx, ttname, ttgt, tktgt, cnt, _tsf, _tlab in a_counters:
                    if not ttname:
                        continue
                    srcs = target_sources.get(ttname, set())
                    if target_reusable.get(ttname) or len(srcs) >= cnt:
                        c_del = counter_delay.get(tidx, 0.0) + (0.0 if ttname in imm_fired_targets else 1.0)
                        if _emit_target(f'counter_{tidx}', ttgt, tktgt, delay=c_del):
                            progressed = True

                if progressed:
                    continue  # judge removed door floors only once every other route is open

                # A door floor only outlives its killtarget if reachable without touching the killer trigger(s),
                # or crossable within the trigger/relay delay before removal.
                gone_ = set()
                recut_ = False
                if killed_targets and reached_door_phases:
                    for kt_name in killed_targets:
                        kentries = [
                            (tidx_, tbox_, kd_) for tidx_, tbox_, kd_ in kill_trigger_boxes.get(kt_name, ())
                            if tidx_ in player_activated_triggers
                        ]
                        if not kentries:
                            continue
                        ksig = frozenset((tidx_, kd_) for tidx_, _, kd_ in kentries)
                        if kill_prune_sig.get(kt_name) == ksig:
                            continue
                        kill_prune_sig[kt_name] = ksig
                        kd_ = {dr[0] for dr in a_doors if dr[6] == kt_name} & {m_ for m_, _ph in reached_door_phases}
                        if kd_:
                            kd_nodes = {dn_ for dn_ in active_door_nodes if any(op_[0] in kd_ for op_ in door_node_owners[dn_])}
                            pre_ = _reach_without_touching([tb_ for _, tb_, _ in kentries], neigh_cur, fired_targets, enter=kd_nodes, start_n=sim_start, start_drop=eff_drops, tele_drop_edges=tele_drop_edges)
                            keep_ = {op_ for dn_ in active_door_nodes if dn_ in pre_ for op_ in door_node_owners[dn_]}
                            lost_ = {dn_ for dn_ in kd_nodes if dn_ not in pre_}
                            unreached_kd = {op_ for op_ in reached_door_phases if op_[0] in kd_ and op_ not in keep_}
                            # Check whether a delayed killtarget still leaves time to cross to surviving far-side floor
                            if (unreached_kd or lost_) and any(kd_d > 0.0 for _, _, kd_d in kentries):
                                rem_map = {
                                    m_: ('kill', {dn_ for dn_ in kd_nodes if any(op_[0] == m_ and op_ in active_door_phases for op_ in door_node_owners[dn_])}, 0.0)
                                    for m_ in kd_
                                }
                                _bm, _cl, crossed_m = _eval_door_timing(
                                    rem_map, _seed_taus_from_pre(kentries, pre_, neigh_cur),
                                    [(tb_, kd_d) for _, tb_, kd_d in kentries],
                                    pre_, neigh_cur, fired_targets, active_lift_adj, closed_raw=closed_raw,
                                    uncond_teles=a_uncond_teles, gated_teles=a_gated_teles,
                                )
                                if crossed_m:
                                    unreached_kd = {op_ for op_ in unreached_kd if op_[0] not in crossed_m}
                                    lost_ = {dn_ for dn_ in lost_ if not any(op_[0] in crossed_m for op_ in door_node_owners[dn_])}
                                    if not unreached_kd and not lost_:
                                        continue
                            gone_ |= unreached_kd
                            # Past a killtarget trigger touched on the door, the floor is gone: drop all
                            # post-trigger bridge cells and add one-way running jumps (288u at g=800,
                            # gravity-scaled, more when dropping) from unobstructed pre-trigger nodes.
                            if lost_ and keep_:
                                land_ = set()
                                for l_ in lost_:
                                    tele_l = set(a_uncond_teles.get(l_, ()))
                                    for _td, _tn in a_gated_teles.get(l_, ()):
                                        if _tn in fired_targets:
                                            tele_l.add(_td)
                                    if hasattr(neigh_cur, 'tele_land'):
                                        tele_l |= {d_l for d_l in (neigh_cur.tele_land(d_) for d_ in tele_l) if d_l is not None}
                                    lift_l = set(active_lift_adj.get(l_, ()))
                                    cj_l = cut_jumps.get(l_, ())
                                    for v_ in neigh_cur(l_, sp_step):
                                        if (v_ not in kd_nodes and v_ not in pre_
                                                and v_ not in tele_l and v_ not in lift_l and v_ not in cj_l
                                                and _plat_ride_of(l_, v_, fired_targets) is None):
                                            land_.add(v_)
                                if land_:
                                    _kpos = lambda dn_: (XMIN + dn_[0] * C + C / 2.0, YMIN + dn_[1] * C + C / 2.0, float(dn_[2]))
                                    _in_kbox = lambda p_: any(
                                        b0[0] - 16.0 < p_[0] < b1[0] + 16.0 and b0[1] - 16.0 < p_[1] < b1[1] + 16.0
                                        and b0[2] - HEAD < p_[2] < b1[2] for _, (b0, b1), _ in kentries
                                    )
                                    _jclear = lambda a_, b_: (
                                        not (closed_raw and any(_seg_aabb_intersects(a_, b_, b0, b1) for b0, b1 in closed_raw))
                                        and _los_clear(a_[0], a_[1], a_[2], b_[0], b_[1], b_[2])
                                    )
                                    land_pts = [(vn_, _kpos(vn_)) for vn_ in land_]
                                    lx0 = min(p_[0] for _, p_ in land_pts)
                                    lx1 = max(p_[0] for _, p_ in land_pts)
                                    ly0 = min(p_[1] for _, p_ in land_pts)
                                    ly1 = max(p_[1] for _, p_ in land_pts)
                                    lz0 = min(p_[2] for _, p_ in land_pts)
                                    free_ = []
                                    for n_ in pre_:
                                        q_ = _kpos(n_)
                                        if n_ in kd_nodes and _in_kbox(q_):
                                            continue
                                        if q_[2] < lz0 - sp_lift_jump_h:
                                            continue
                                        max_r = sp_cut_jump_r + max(0.0, q_[2] - lz0)
                                        if lx0 - max_r <= q_[0] <= lx1 + max_r and ly0 - max_r <= q_[1] <= ly1 + max_r:
                                            free_.append((n_, q_))
                                    for vn_, p_ in land_pts:
                                        p32 = (p_[0], p_[1], p_[2] + 32.0)
                                        cands_ = []
                                        for un_, q_ in free_:
                                            if q_[2] >= p_[2] - sp_lift_jump_h:
                                                dh = math.hypot(q_[0] - p_[0], q_[1] - p_[1])
                                                if dh <= sp_cut_jump_r + max(0.0, q_[2] - p_[2]):
                                                    cands_.append((dh, un_, q_))
                                        cands_.sort()
                                        for _dh, un_, q_ in cands_:
                                            q32 = (q_[0], q_[1], q_[2] + 32.0)
                                            if _jclear(q32, p32) or (
                                                q_[2] > p_[2]
                                                and _jclear(q32, (p_[0], p_[1], q_[2] + 32.0))
                                                and _jclear((p_[0], p_[1], q_[2] + 32.0), p32)
                                            ):
                                                jset_ = cut_jumps.setdefault(un_, set())
                                                if vn_ not in jset_:
                                                    jset_.add(vn_)
                                                    recut_ = True
                                                break
                            for op_ in {op_ for dn_ in lost_ for op_ in door_node_owners[dn_]} & keep_:
                                if op_[0] in kd_:
                                    cur_op_nodes = {dn_ for dn_ in kd_nodes if op_ in door_node_owners[dn_]}
                                    new_cut = (cut_floors[op_] if op_ in cut_floors else cur_op_nodes) - lost_
                                    if op_ not in cut_floors or new_cut != cut_floors[op_]:
                                        cut_floors[op_] = new_cut
                                        recut_ = True

                # A wait<0 (non-toggle) door's init floor only outlives its target if reachable before
                # touching the firing trigger(s), or crossable/boardable under unified delay + motion timing.
                if fired_targets and reached_door_phases and door_stay_open:
                    for fn_name in fired_targets:
                        fentries = [
                            (tidx_, tbox_, fd_) for tidx_, tbox_, fd_ in fire_trigger_boxes.get(fn_name, ())
                            if tidx_ in player_activated_triggers
                        ]
                        if not fentries:
                            continue
                        fsig = frozenset((tidx_, fd_) for tidx_, _, fd_ in fentries)
                        if fire_prune_sig.get(fn_name) == fsig:
                            continue
                        fire_prune_sig[fn_name] = fsig
                        fd_ = {
                            dr[0] for dr in a_doors
                            if dr[0] in door_stay_open and fn_name in group_tnames[door_gid_by_midx[dr[0]]]
                        } & {m_ for m_, ph_ in reached_door_phases if ph_ == 'init'}
                        if not fd_:
                            continue
                        init_dns_by_m = {
                            m_: {dn_ for dn_ in active_door_nodes if (m_, 'init') in door_node_owners[dn_]}
                            for m_ in fd_
                        }
                        # Group doors sharing the same non-overlapping pre-trigger set (handles multi-piece bridges)
                        groups_by_pre = {}
                        for midx_f in fd_:
                            idns = init_dns_by_m[midx_f]
                            pre_e = tuple(
                                (ti_, tb_, td_) for ti_, tb_, td_ in fentries
                                if not any(
                                    tb_[0][0] - 16.0 < XMIN + dn_[0] * C + C / 2.0 < tb_[1][0] + 16.0
                                    and tb_[0][1] - 16.0 < YMIN + dn_[1] * C + C / 2.0 < tb_[1][1] + 16.0
                                    and tb_[0][2] - HEAD < float(dn_[2]) < tb_[1][2]
                                    for dn_ in idns
                                )
                            )
                            if pre_e:
                                groups_by_pre.setdefault(pre_e, []).append(midx_f)
                        for pre_e, mlist in groups_by_pre.items():
                            pre_ = _reach_without_touching([tb_ for _, tb_, _ in pre_e], neigh_cur, fired_targets, start_n=sim_start, start_drop=eff_drops, tele_drop_edges=tele_drop_edges)
                            unreached_m = [m_ for m_ in mlist if not any(dn_ in pre_ for dn_ in init_dns_by_m[m_])]
                            if not unreached_m:
                                continue
                            rem_map = {m_: ('retract', init_dns_by_m[m_], 0.0) for m_ in unreached_m}
                            boardable_m, _cl, crossed_m = _eval_door_timing(
                                rem_map, _seed_taus_from_pre(pre_e, pre_, neigh_cur),
                                [(tb_, td_) for _, tb_, td_ in pre_e],
                                pre_, neigh_cur, fired_targets, active_lift_adj, closed_raw=closed_raw,
                                uncond_teles=a_uncond_teles, gated_teles=a_gated_teles,
                            )
                            for m_ in unreached_m:
                                if m_ not in boardable_m and m_ not in crossed_m:
                                    gone_.add((m_, 'init'))

                if gone_ or recut_:
                    _restart_without(gone_)
                    reach_cur = {}
                    continue
                if a_exits and runoff_only_trigs:
                    chk_plat_rides = [
                        (psrc, *plat_ride_geo[pidx])
                        for pidx, ptname, _psf, psrc, _pdst, _plab in a_plats
                        if (not ptname or ptname in fired_targets) and psrc and pidx in plat_ride_geo
                    ]
                    chk_exits = set()
                    for _tidx, _trr, _tz0, _tz1, _tsf, tcells, _tlab in a_exits:
                        hit_ex = tcells & reach_cur.keys()
                        if not hit_ex and eff_drops and sim_start is not None and any(_drop_hits_box(ds_, float(_trr[0]), float(_trr[1]), _tz0, float(_trr[2]), float(_trr[3]), _tz1) for ds_ in eff_drops):
                            hit_ex = {sim_start}
                        if not hit_ex and a_teles:
                            for tidx_x, tn_t, sc_set, _edst, etdrops in a_teles:
                                if (tidx_x not in blocked_tele_tidxs and etdrops
                                        and (not tn_t or tn_t in fired_targets) and any(_drop_hits_box(ds_, float(_trr[0]), float(_trr[1]), _tz0, float(_trr[2]), float(_trr[3]), _tz1) for ds_ in etdrops)):
                                    hit_ex = hit_ex | (sc_set & reach_cur.keys())
                        if not hit_ex and reach_cur:
                            hit_ex = _trigger_fall_nodes(_trr, _tz0, _tz1, reach_cur, neigh_cur, closed_raw=closed_raw, plat_rides=chk_plat_rides, allow_open_pit=True, hurt_boxes=active_hurt_boxes)
                        chk_exits.update(hit_ex)
                    if chk_exits:
                        radj_chk = {}
                        for n_ in reach_cur:
                            for m_ in neigh_cur(n_, sp_step):
                                if m_ in reach_cur:
                                    radj_chk.setdefault(m_, []).append(n_)
                        live_chk = set(chk_exits)
                        dq_lc = deque(live_chk)
                        while dq_lc:
                            u_ = dq_lc.popleft()
                            for prev_ in radj_chk.get(u_, ()):
                                if prev_ not in live_chk:
                                    live_chk.add(prev_)
                                    dq_lc.append(prev_)
                        bad_runoff = {tidx_ for tidx_, lset_ in runoff_only_trigs.items() if not (lset_ & live_chk)}
                        if bad_runoff:
                            barred_runoff_trigs.update(bad_runoff)
                            barred_phases.clear()
                            cut_floors.clear()
                            cut_jumps.clear()
                            _restart_without(())
                            reach_cur = {}
                            continue
                break

            exit_reached = set()
            final_plat_rides = [
                (psrc, *plat_ride_geo[pidx])
                for pidx, ptname, _psf, psrc, _pdst, _plab in a_plats
                if (not ptname or ptname in fired_targets) and psrc and pidx in plat_ride_geo
            ]
            for _tidx, _trr, _tz0, _tz1, _tsf, tcells, _tlab in a_exits:
                hit_ex = tcells & reach_cur.keys()
                if not hit_ex and eff_drops and sim_start is not None and any(_drop_hits_box(ds_, float(_trr[0]), float(_trr[1]), _tz0, float(_trr[2]), float(_trr[3]), _tz1) for ds_ in eff_drops):
                    hit_ex = {sim_start}
                if not hit_ex and a_teles:
                    for tidx_x, tn_t, sc_set, _edst, etdrops in a_teles:
                        if (tidx_x not in blocked_tele_tidxs and etdrops
                                and (not tn_t or tn_t in fired_targets) and any(_drop_hits_box(ds_, float(_trr[0]), float(_trr[1]), _tz0, float(_trr[2]), float(_trr[3]), _tz1) for ds_ in etdrops)):
                            hit_ex = hit_ex | (sc_set & reach_cur.keys())
                if not hit_ex and reach_cur:
                    hit_ex = _trigger_fall_nodes(_trr, _tz0, _tz1, reach_cur, neigh_cur, closed_raw=closed_raw, plat_rides=final_plat_rides, allow_open_pit=True, hurt_boxes=active_hurt_boxes)
                exit_reached.update(hit_ex)

            # Final count of non-free key-locked door groups per color (excluding start_open / killed / triggered)
            final_key_groups = {'silver': set(), 'gold': set()}
            for gid, gkey in group_key_req.items():
                if gkey is None:
                    continue
                members = door_groups[gid]
                if (group_tnames[gid] & fired_targets) or any(m[8] or (m[6] and m[6] in killed_targets) for m in members):
                    continue
                final_key_groups[gkey].add(gid)

            floor_doors = (
                {op_[0] for ow_ in door_node_owners.values() for op_ in ow_}
                | set(door_lift_edges.keys())
            )
            init_floor_doors = (
                {op_[0] for ow_ in door_node_owners.values() for op_ in ow_ if op_[1] == 'init'}
                | set(door_lift_edges.keys())
            )
            sim_monotone = (
                not barred_phases
                and not cut_floors
                and not cut_jumps
                and not any(
                    dr_[0] in floor_doors and dr_[6] and dr_[6] in killed_targets
                    for dr_ in a_doors
                )
                and not any(
                    dr_[0] in door_stay_open and dr_[0] in init_floor_doors
                    and (dr_[0], 'init') not in active_door_phases
                    for dr_ in a_doors
                )
                and not any(
                    dr_[0] not in open_doors and group_key_req[door_gid_by_midx[dr_[0]]] is not None
                    for dr_ in a_doors
                )
            )

            return dict(
                reach=reach_cur, neigh=neigh_cur,
                sim_start=sim_start, eff_drops=eff_drops,
                sim_monotone=sim_monotone,
                tele_drop_edges=tele_drop_edges, a_teles=a_teles,
                a_uncond_teles=a_uncond_teles, a_gated_teles=a_gated_teles,
                active_door_nodes=active_door_nodes, active_lift_adj=active_lift_adj,
                closed_boxes=closed_boxes, closed_raw=closed_raw, unlocked_keys=unlocked_keys,
                collected_keys=collected_keys, key_door_groups=final_key_groups,
                open_key_groups=open_key_groups,
                door_groups=door_groups, group_touch_cells=group_touch_cells,
                group_block_boxes=group_block_boxes,
                reached_door_phases=reached_door_phases,
                door_gid_by_midx=door_gid_by_midx, group_key_req=group_key_req,
                group_tnames=group_tnames, fired_targets=fired_targets, killed_targets=killed_targets,
                target_sources=target_sources, target_reusable=target_reusable,
                open_doors=open_doors, exit_reached=exit_reached,
                player_activated_buttons=player_activated_buttons,
                player_activated_triggers=player_activated_triggers,
                a_keys=a_keys, a_witems=a_witems, a_wmons=a_wmons,
                a_doors=a_doors, a_buttons=a_buttons,
                a_btrigs=a_btrigs, a_relays=a_relays, a_plats=a_plats,
                a_egates=a_egates, a_bgates=a_bgates,
                a_counters=a_counters, a_exits=a_exits,
                a_hurts=a_hurts, active_hurt_boxes=active_hurt_boxes,
                start_hurt_hit=start_hurt_hit, blocked_tele_tidxs=blocked_tele_tidxs,
                blocked_tele_pairs=blocked_tele_pairs,
                plat_rides=final_plat_rides,
                serverflags=serverflags,
            )

        def _sp_order_search(sim, skill_bit, max_states=256, preserve_bridge_floors=()):
            """Bounded event-order / state search for:
            1) Multi-key wrong-order stranding (2+ same-color key doors where an optional/early
               door consumes a key needed to reach the exit).
            2) Return-trip stranding after an irreversible one-way bridge removal (killtarget or
               wait<0 target) that tracks player location and permanently removes door phases.
            Returns None when neither condition applies, else a dict with search verdicts.
            """
            sim_start = sim['sim_start']
            if sim_start is None or not sim['a_exits'] or not sim['exit_reached']:
                return None

            a_keys = sim['a_keys']
            a_witems = sim['a_witems']
            a_wmons = sim['a_wmons']
            a_doors = sim['a_doors']
            a_buttons = sim['a_buttons']
            a_btrigs = sim['a_btrigs']
            a_relays = sim['a_relays']
            a_plats = sim['a_plats']
            a_egates = sim['a_egates']
            a_bgates = sim['a_bgates']
            a_counters = sim['a_counters']
            a_exits = sim['a_exits']
            a_hurts = sim['a_hurts']
            a_teles = sim['a_teles']
            a_uncond_teles = sim['a_uncond_teles']
            a_gated_teles = sim['a_gated_teles']
            tele_drop_edges = sim['tele_drop_edges']
            eff_drops = sim['eff_drops']
            serverflags = sim['serverflags']
            door_groups = sim['door_groups']
            door_gid_by_midx = sim['door_gid_by_midx']
            group_key_req = sim['group_key_req']
            group_tnames = sim['group_tnames']
            group_touch_cells = sim['group_touch_cells']
            reached_phases = sim['reached_door_phases']
            active_on = lambda sf: skill_bit == 0 or (sf & skill_bit) == 0

            relays_by_tname = {}
            for ridx_, rtn_, rtg_, rkt_, _rsf, _rlab in a_relays:
                if rtn_:
                    relays_by_tname.setdefault(rtn_, []).append((rtg_, rkt_, relay_delay.get(ridx_, 0.0)))
            counter_by_tname = {}
            counter_tnames = set()
            for c_ in a_counters:
                if c_[1]:
                    counter_by_tname.setdefault(c_[1], []).append(c_)
                    counter_tnames.add(c_[1])
            btn_by_tname = {}
            for b_ in a_buttons:
                if b_[4] and (b_[5] or b_[6]):
                    btn_by_tname.setdefault(b_[4], []).append((b_[0], b_[5], b_[6], b_[8] >= 0))
            btrig_by_tname = {}
            for t_ in a_btrigs:
                if t_[5] and (t_[6] or t_[7]):
                    btrig_by_tname.setdefault(t_[5], []).append((t_[0], t_[6], t_[7], t_[10]))
            door_by_tname = {}
            for dr_ in a_doors:
                if dr_[11] or dr_[12]:
                    for tn_d in group_tnames[door_gid_by_midx[dr_[0]]]:
                        door_by_tname.setdefault(tn_d, []).append((dr_[0], dr_[11], dr_[12]))

            def _trans_effects_timed(base_delay, tgt_, ktgt_):
                fires_d, kills_d = {}, {}
                pq_e = []
                if ktgt_:
                    kills_d[ktgt_] = base_delay
                if tgt_:
                    fires_d[tgt_] = base_delay
                    heapq.heappush(pq_e, (base_delay, tgt_))
                while pq_e:
                    d_cur, cur_t = heapq.heappop(pq_e)
                    if d_cur > fires_d.get(cur_t, 1e18) + 1e-9:
                        continue
                    for rtg_, rkt_, rdel_ in relays_by_tname.get(cur_t, ()):
                        dn_ = d_cur + rdel_
                        if rkt_ and dn_ < kills_d.get(rkt_, 1e18) - 1e-9:
                            kills_d[rkt_] = dn_
                        if rtg_ and dn_ < fires_d.get(rtg_, 1e18) - 1e-9:
                            fires_d[rtg_] = dn_
                            heapq.heappush(pq_e, (dn_, rtg_))
                    for ci_, _ctn, ctg_, ckt_, _ccnt, _csf, _clab in counter_by_tname.get(cur_t, ()):
                        dn_ = d_cur + counter_delay.get(ci_, 0.0)
                        if ckt_ and dn_ < kills_d.get(ckt_, 1e18) - 1e-9:
                            kills_d[ckt_] = dn_
                        if ctg_ and dn_ < fires_d.get(ctg_, 1e18) - 1e-9:
                            fires_d[ctg_] = dn_
                            heapq.heappush(pq_e, (dn_, ctg_))
                    for bi_, btg_, bkt_, _breus in btn_by_tname.get(cur_t, ()):
                        dn_ = d_cur + button_delay.get(bi_, 0.0)
                        if bkt_ and dn_ < kills_d.get(bkt_, 1e18) - 1e-9:
                            kills_d[bkt_] = dn_
                        if btg_ and dn_ < fires_d.get(btg_, 1e18) - 1e-9:
                            fires_d[btg_] = dn_
                            heapq.heappush(pq_e, (dn_, btg_))
                    for ti_, ttg_, tkt_, _treus in btrig_by_tname.get(cur_t, ()):
                        dn_ = d_cur + btrig_delay.get(ti_, 0.0)
                        if tkt_ and dn_ < kills_d.get(tkt_, 1e18) - 1e-9:
                            kills_d[tkt_] = dn_
                        if ttg_ and dn_ < fires_d.get(ttg_, 1e18) - 1e-9:
                            fires_d[ttg_] = dn_
                            heapq.heappush(pq_e, (dn_, ttg_))
                    for di_, dtg_, dkt_ in door_by_tname.get(cur_t, ()):
                        dn_ = d_cur + door_delay.get(di_, 0.0)
                        if dkt_ and dn_ < kills_d.get(dkt_, 1e18) - 1e-9:
                            kills_d[dkt_] = dn_
                        if dtg_ and dn_ < fires_d.get(dtg_, 1e18) - 1e-9:
                            fires_d[dtg_] = dn_
                            heapq.heappush(pq_e, (dn_, dtg_))
                return fires_d, kills_d

            imm_fired_all = set()
            imm_killed_all = set()
            for tidx_, _tcl, _trr, _tz0, _tz1, _ttn, ttg_, tkt_, _nt, _th, _reus, _tsf, _tc, _tlb in a_btrigs:
                if ttg_ or tkt_:
                    f_, k_ = _trans_effects_timed(btrig_delay.get(tidx_, 0.0), ttg_, tkt_)
                    imm_fired_all |= f_.keys()
                    imm_killed_all |= k_.keys()
            for bi_, _br, _bz0, _bz1, _btn, btg_, bkt_, *_ in a_buttons:
                if btg_ or bkt_:
                    f_, k_ = _trans_effects_timed(button_delay.get(bi_, 0.0), btg_, bkt_)
                    imm_fired_all |= f_.keys()
                    imm_killed_all |= k_.keys()
            for _ki, _kk, _ksf, _kc, ktg_, kkt_, _klab in a_keys:
                if ktg_ or kkt_:
                    f_, k_ = _trans_effects_timed(0.0, ktg_, kkt_)
                    imm_fired_all |= f_.keys()
                    imm_killed_all |= k_.keys()
            for _wi, _wsf, _wc, wtg_, wkt_, _wlab in a_witems:
                if wtg_ or wkt_:
                    f_, k_ = _trans_effects_timed(0.0, wtg_, wkt_)
                    imm_fired_all |= f_.keys()
                    imm_killed_all |= k_.keys()
            for dr_ in a_doors:
                if dr_[11] or dr_[12]:
                    f_, k_ = _trans_effects_timed(door_delay.get(dr_[0], 0.0), dr_[11], dr_[12])
                    imm_fired_all |= f_.keys()
                    imm_killed_all |= k_.keys()
            for _mi, _mcl, _mx, _my, _mz, _mtn, mtg_, mkt_, _msf in a_wmons:
                if mtg_ or mkt_:
                    f_, k_ = _trans_effects_timed(0.0, mtg_, mkt_)
                    imm_fired_all |= f_.keys()
                    imm_killed_all |= k_.keys()

            preserve_set = set(preserve_bridge_floors)
            removable_doors = set()
            removable_kill_tnames = set()
            removable_retract_tnames = set()
            door_by_midx = {dr_[0]: dr_ for dr_ in a_doors}
            for dr_ in a_doors:
                midx_ = dr_[0]
                if midx_ in preserve_set:
                    continue
                mtname_ = dr_[6]
                gid_ = door_gid_by_midx[midx_]
                gtn_ = group_tnames[gid_]
                has_init_r = (midx_, 'init') in reached_phases
                has_act_r = (midx_, 'act') in reached_phases
                is_rem = False
                if (has_init_r or has_act_r) and mtname_ and mtname_ in imm_killed_all:
                    is_rem = True
                    removable_kill_tnames.add(mtname_)
                if has_init_r and midx_ in door_stay_open and gtn_ and (gtn_ & imm_fired_all):
                    is_rem = True
                    removable_retract_tnames.update(gtn_ & imm_fired_all)
                if has_init_r and midx_ in door_stay_open and group_key_req[gid_] is not None:
                    is_rem = True
                if is_rem:
                    removable_doors.add(midx_)

            # Targetnames relevant to state canonicalization (prune unused cosmetic targets)
            rel_fire_tnames = set(counter_tnames) | set(removable_retract_tnames)
            for gid_, gtn_ in group_tnames.items():
                rel_fire_tnames |= gtn_
            for p_ in a_plats:
                if p_[1]:
                    rel_fire_tnames.add(p_[1])
            for _ti, tn_t, *_ in a_teles:
                if tn_t:
                    rel_fire_tnames.add(tn_t)
            for b_ in a_buttons:
                if b_[4]:
                    rel_fire_tnames.add(b_[4])
            for t_ in a_btrigs:
                if t_[5]:
                    rel_fire_tnames.add(t_[5])
            for r_ in a_relays:
                if r_[1]:
                    rel_fire_tnames.add(r_[1])
            for m_ in a_wmons:
                if m_[5]:
                    rel_fire_tnames.add(m_[5])
            for m_t in monster_teles:
                if m_t[0]:
                    rel_fire_tnames.add(m_t[0])
            rel_kill_tnames = set(removable_kill_tnames)
            for dr_ in a_doors:
                if dr_[6]:
                    rel_kill_tnames.add(dr_[6])
            for h_ in a_hurts:
                if h_[3]:
                    rel_kill_tnames.add(h_[3])
            for eg_ in a_egates:
                if eg_[5]:
                    rel_kill_tnames.add(eg_[5])
            for bg_ in a_bgates:
                if bg_[4]:
                    rel_kill_tnames.add(bg_[4])

            def _key_rel_sig(itgt_, iktgt_):
                return (
                    itgt_ if (itgt_ and itgt_ in rel_fire_tnames) else '',
                    iktgt_ if (iktgt_ and iktgt_ in rel_kill_tnames) else '',
                )

            multi_sig_cols = {
                kk_ for kk_ in ('silver', 'gold')
                if len({
                    _key_rel_sig(k_[4], k_[5]) for k_ in a_keys
                    if k_[1] == kk_ and k_[0] in sim['collected_keys'][kk_]
                }) >= 2
            }
            # With removable bridges, identically wired keys are not interchangeable: where a key
            # lies decides whether it can still be fetched after a bridge is gone.
            loc_cols = {
                kk_ for kk_ in ('silver', 'gold')
                if removable_doors and len(sim['collected_keys'][kk_]) >= 2
            }
            multi_sig_cols |= loc_cols
            has_multi_key = any(
                len(sim['key_door_groups'][kk]) >= 2 and len(sim['collected_keys'][kk]) >= 1
                for kk in ('silver', 'gold')
            ) or bool(multi_sig_cols)

            if not has_multi_key and not removable_doors and not preserve_set:
                return None

            # Classify destructive sources (those that can remove a removable door floor)
            def _destr_targets(tgt_, ktgt_, base_delay=0.0):
                if not removable_doors or not (tgt_ or ktgt_):
                    return frozenset(), frozenset()
                f_, k_ = _trans_effects_timed(base_delay, tgt_, ktgt_)
                return frozenset(f_.keys() & removable_retract_tnames), frozenset(k_.keys() & removable_kill_tnames)

            destr_btrigs = {}   # tidx -> (retract_tnames, kill_tnames, tbox)
            destr_buttons = {}  # midx -> (retract_tnames, kill_tnames)
            destr_keys = {}     # iidx -> (retract_tnames, kill_tnames)
            destr_witems = {}   # iidx -> (retract_tnames, kill_tnames)
            destr_doors = {}    # midx -> (retract_tnames, kill_tnames)
            destr_wmons = {}    # midx -> (retract_tnames, kill_tnames)
            btrig_by_idx = {t_[0]: t_ for t_ in a_btrigs}
            button_by_midx = {b_[0]: b_ for b_ in a_buttons}
            key_by_iidx = {k_[0]: k_ for k_ in a_keys}
            witem_by_iidx = {w_[0]: w_ for w_ in a_witems}
            wmon_by_midx = {m_[0]: m_ for m_ in a_wmons}
            for t_ in a_btrigs:
                tidx_, _tcl, trr_, tz0_, tz1_, _ttn, ttg_, tkt_, _nt, _th, _reus, _tsf, _tc, _tlb = t_
                rf_, rk_ = _destr_targets(ttg_, tkt_, btrig_delay.get(tidx_, 0.0))
                if rf_ or rk_:
                    destr_btrigs[tidx_] = (rf_, rk_, ((float(trr_[0]), float(trr_[1]), tz0_), (float(trr_[2]), float(trr_[3]), tz1_)))
            for b_ in a_buttons:
                rf_, rk_ = _destr_targets(b_[5], b_[6], button_delay.get(b_[0], 0.0))
                if rf_ or rk_:
                    destr_buttons[b_[0]] = (rf_, rk_)
            for k_ in a_keys:
                rf_, rk_ = _destr_targets(k_[4], k_[5])
                if rf_ or rk_:
                    destr_keys[k_[0]] = (rf_, rk_)
            for w_ in a_witems:
                rf_, rk_ = _destr_targets(w_[3], w_[4])
                if rf_ or rk_:
                    destr_witems[w_[0]] = (rf_, rk_)
            for dr_ in a_doors:
                rf_, rk_ = _destr_targets(dr_[11], dr_[12], door_delay.get(dr_[0], 0.0))
                if rf_ or rk_:
                    destr_doors[dr_[0]] = (rf_, rk_)
            for m_ in a_wmons:
                rf_, rk_ = _destr_targets(m_[6], m_[7])
                if rf_ or rk_:
                    destr_wmons[m_[0]] = (rf_, rk_)

            key_color = {k_[0]: k_[1] for k_ in a_keys}
            door_phase_nodes = {}
            for dn_, owners_ in door_node_owners.items():
                for op_ in owners_:
                    door_phase_nodes.setdefault(op_, set()).add(dn_)

            def _still_destructive(rf_, rk_, fired_, killed_):
                return any(t_ not in fired_ for t_ in rf_) or any(t_ not in killed_ for t_ in rk_)

            def _pt(n_):
                return (XMIN + n_[0] * C + C / 2.0, YMIN + n_[1] * C + C / 2.0, float(n_[2]))

            def _los_nodes(node_set, tx_, ty_, tz_, closed_raw=()):
                hits_ = []
                for n_ in node_set:
                    rx_, ry_, rz_ = XMIN + n_[0] * C + C / 2.0, YMIN + n_[1] * C + C / 2.0, float(n_[2]) + 46.0
                    if (rx_ - tx_) ** 2 + (ry_ - ty_) ** 2 + (rz_ - tz_) ** 2 > 2048.0 * 2048.0:
                        continue
                    if closed_raw and any(_seg_aabb_intersects((rx_, ry_, rz_), (tx_, ty_, tz_), b0, b1) for b0, b1 in closed_raw):
                        continue
                    if _los_clear(rx_, ry_, rz_, tx_, ty_, tz_):
                        hits_.append(n_)
                return hits_

            def _apply_emit(src_id, tgt_, ktgt_, reusable_, fired_, killed_, csources_, creusable_, allow_destr=True):
                if not allow_destr:
                    if tgt_ and tgt_ in removable_retract_tnames and tgt_ not in fired_:
                        tgt_ = ''
                    if ktgt_ and ktgt_ in removable_kill_tnames and ktgt_ not in killed_:
                        ktgt_ = ''
                changed_ = False
                if tgt_:
                    if tgt_ in rel_fire_tnames and tgt_ not in fired_:
                        fired_.add(tgt_)
                        changed_ = True
                    if tgt_ in counter_tnames:
                        s_ = csources_.setdefault(tgt_, set())
                        if src_id not in s_:
                            s_.add(src_id)
                            changed_ = True
                        if reusable_ and tgt_ not in creusable_:
                            creusable_.add(tgt_)
                            changed_ = True
                if ktgt_ and ktgt_ in rel_kill_tnames and ktgt_ not in killed_:
                    killed_.add(ktgt_)
                    changed_ = True
                if not changed_:
                    return False
                # Propagate relays, counters, and remotely-triggered buttons/triggers/doors
                def _prop_one(s_id, eff_tg, eff_kt, reus_p):
                    did_ = False
                    if not allow_destr and ((eff_tg in removable_retract_tnames and eff_tg not in fired_)
                                            or (eff_kt in removable_kill_tnames and eff_kt not in killed_)):
                        return False
                    if eff_tg:
                        if eff_tg in rel_fire_tnames and eff_tg not in fired_:
                            fired_.add(eff_tg)
                            did_ = True
                        if eff_tg in counter_tnames:
                            s_ = csources_.setdefault(eff_tg, set())
                            if s_id not in s_:
                                s_.add(s_id)
                                did_ = True
                            if reus_p and eff_tg not in creusable_:
                                creusable_.add(eff_tg)
                                did_ = True
                    if eff_kt and eff_kt in rel_kill_tnames and eff_kt not in killed_:
                        killed_.add(eff_kt)
                        did_ = True
                    return did_

                prog_ = True
                while prog_:
                    prog_ = False
                    for ridx_, rtn_, rtg_, rkt_, _rsf, _rlab in a_relays:
                        if rtn_ and rtn_ in fired_:
                            if _prop_one(f'relay_{ridx_}', rtg_, rkt_, rtn_ in creusable_):
                                prog_ = True
                    for cidx_, ctn_, ctg_, ckt_, ccnt_, _csf, _clab in a_counters:
                        if ctn_ and (ctn_ in creusable_ or len(csources_.get(ctn_, ())) >= ccnt_):
                            if _prop_one(f'counter_{cidx_}', ctg_, ckt_, False):
                                prog_ = True
                    for btn_t, b_list in btn_by_tname.items():
                        if btn_t in fired_:
                            for bi_, btg_, bkt_, breus_ in b_list:
                                if _prop_one(f'btn_{bi_}', btg_, bkt_, breus_):
                                    prog_ = True
                    for bt_t, t_list in btrig_by_tname.items():
                        if bt_t in fired_:
                            for ti_, ttg_, tkt_, treus_ in t_list:
                                if _prop_one(f'trig_{ti_}', ttg_, tkt_, treus_):
                                    prog_ = True
                    for dr_t, d_list in door_by_tname.items():
                        if dr_t in fired_:
                            for di_, dtg_, dkt_ in d_list:
                                if _prop_one(f'door_{di_}', dtg_, dkt_, False):
                                    prog_ = True
                return True

            def _build_world_graph(fired_, killed_, key_spent_, shoot_open_doors_, fired_destr_trigs_):
                closed_boxes = []
                closed_raw = []
                hurt_zpad = SP_TRIGGER_HURT_Z_PAD + 1e-3
                active_hurt_boxes = [
                    ((hb_[0] - 15.5, hb_[1] - 15.5, hb_[2] - (HEAD + hurt_zpad)),
                     (hb_[3] + 15.5, hb_[4] + 15.5, hb_[5] + hurt_zpad))
                    for _ht, hb_, _hdmg, htn_, _hsf, hleth_, _hl in a_hurts
                    if hleth_ and not (htn_ and htn_ in killed_)
                ]
                if active_hurt_boxes:
                    closed_boxes.extend(active_hurt_boxes)
                if (serverflags & 15) != 15:
                    for _bidx, bmr, bmz0, bmz1, bmtname, _bmsf, _bmlab in a_bgates:
                        if bmtname and bmtname in killed_:
                            continue
                        closed_boxes.append(((float(bmr[0]), float(bmr[1]), bmz0 - HEAD), (float(bmr[2]), float(bmr[3]), bmz1)))
                        closed_raw.append(((float(bmr[0]), float(bmr[1]), bmz0), (float(bmr[2]), float(bmr[3]), bmz1)))
                for _eidx, emr, emz0, emz1, ep_bits, emtname, _emsf, _emlab in a_egates:
                    if ep_bits and (serverflags & ep_bits) != 0:
                        if emtname and emtname in killed_:
                            continue
                        closed_boxes.append(((float(emr[0]), float(emr[1]), emz0 - HEAD), (float(emr[2]), float(emr[3]), emz1)))
                        closed_raw.append(((float(emr[0]), float(emr[1]), emz0), (float(emr[2]), float(emr[3]), emz1)))

                open_doors = set()
                activated_doors = set()
                # First pass: resolve open/activated state across linked door groups so earlier halves
                # are not added to closed_boxes when a later linked half is already open.
                for dr_ in a_doors:
                    midx, mcls, mr, mz0, mz1, key_req, mtname, mhealth, start_open, yes_shoot, _msf, _mtgt, _mktgt, _mlab = dr_
                    gid = door_gid_by_midx[midx]
                    gkey = group_key_req[gid]
                    gtn = group_tnames[gid]
                    members = door_groups[gid]
                    is_killed = bool(mtname and mtname in killed_)
                    d_destr = (midx in destr_doors and _still_destructive(*destr_doors[midx], fired_, killed_))
                    is_open = start_open
                    is_act = False
                    if not is_open:
                        if gkey is not None:
                            trig_open = bool(gtn & fired_)
                            free_open = trig_open or any(m_[8] or (m_[6] and m_[6] in killed_) for m_ in members)
                            if free_open:
                                is_open = True
                                if trig_open:
                                    is_act = True
                            elif gid in key_spent_:
                                is_open = True
                                is_act = True
                        elif mcls == 'func_door':
                            if is_killed:
                                is_open = True
                                is_act = False
                            elif (gtn & fired_) or (not gtn and not d_destr) or (midx in shoot_open_doors_):
                                is_open = True
                                is_act = True
                        elif mcls == 'func_door_secret':
                            if is_killed:
                                is_open = True
                                is_act = False
                            elif (mtname and mtname in fired_) or ((not mtname or yes_shoot) and not d_destr) or (midx in shoot_open_doors_):
                                is_open = True
                                is_act = True
                    elif start_open and mcls == 'func_door':
                        if is_killed:
                            is_act = False
                        elif gkey is not None:
                            if (gtn & fired_) or (gid in key_spent_):
                                is_act = True
                        elif (gtn & fired_) or (not gtn and not d_destr) or (midx in shoot_open_doors_):
                            is_act = True
                    if is_open:
                        open_doors.add(midx)
                        if mcls == 'func_door' and not is_killed:
                            for m_ in members:
                                open_doors.add(m_[0])
                    if is_act:
                        activated_doors.add(midx)
                        if mcls == 'func_door':
                            for m_ in members:
                                if not (m_[6] and m_[6] in killed_):
                                    activated_doors.add(m_[0])
                for dr_ in a_doors:
                    midx, _mcls, mr, mz0, mz1 = dr_[0], dr_[1], dr_[2], dr_[3], dr_[4]
                    if midx not in open_doors:
                        closed_boxes.append(((float(mr[0]), float(mr[1]), mz0 - HEAD), (float(mr[2]), float(mr[3]), mz1)))
                        closed_raw.append(((float(mr[0]), float(mr[1]), mz0), (float(mr[2]), float(mr[3]), mz1)))

                # Strictly non-monotone door floor phases: removed doors STAY removed!
                # Untargeted wait<0 doors (not gtn, no key) stay active like _simulate_sp.
                active_door_phases = set()
                active_lift_adj = {}
                for dr_ in a_doors:
                    midx = dr_[0]
                    mtname = dr_[6]
                    if midx in preserve_set:
                        active_door_phases.add((midx, 'init'))
                        if midx in activated_doors or ((midx, 'act') in reached_phases and mtname and mtname in killed_):
                            active_door_phases.add((midx, 'act'))
                            for lu_, lv_ in door_lift_edges.get(midx, ()):
                                active_lift_adj.setdefault(lu_, []).append(lv_)
                        continue
                    if mtname and mtname in killed_:
                        continue
                    gid = door_gid_by_midx[midx]
                    gtn_ = group_tnames[gid]
                    stayed_gone = (
                        midx in door_stay_open
                        and (bool(gtn_ & fired_) or (group_key_req[gid] is not None and gid in key_spent_))
                    )
                    if not stayed_gone:
                        active_door_phases.add((midx, 'init'))
                    if midx in activated_doors:
                        active_door_phases.add((midx, 'act'))
                        if not stayed_gone:
                            for lu_, lv_ in door_lift_edges.get(midx, ()):
                                active_lift_adj.setdefault(lu_, []).append(lv_)

                active_door_nodes = {
                    dn_ for dn_, owners_ in door_node_owners.items()
                    if any(op_ in active_door_phases for op_ in owners_)
                }

                blocked_tele_pairs = set()
                blocked_tele_tidxs = set()
                if active_hurt_boxes:
                    for tidx_b, _tn_b, sc_set_b, edst_b, etdrops_b in a_teles:
                        if edst_b is None:
                            continue
                        ex_b, ey_b, ef_b = _pt(edst_b)
                        dst_hit_h = any(
                            b0[0] < ex_b < b1[0] and b0[1] < ey_b < b1[1] and b0[2] < ef_b < b1[2]
                            for b0, b1 in active_hurt_boxes
                        )
                        drop_hit_h = bool(
                            etdrops_b and any(
                                _drop_hits_pbox(ds_, b0, b1)
                                for ds_ in etdrops_b for b0, b1 in active_hurt_boxes
                            )
                        )
                        if dst_hit_h or drop_hit_h:
                            blocked_tele_tidxs.add(tidx_b)
                            for sc_b in sc_set_b:
                                blocked_tele_pairs.add((sc_b, edst_b))

                neigh_w = _sp_neigh_fn(
                    closed_boxes, fired_, a_plats, active_door_nodes, active_lift_adj, {},
                    active_uncond_teles=a_uncond_teles, active_gated_teles=a_gated_teles,
                    hurt_boxes=active_hurt_boxes, blocked_tele_pairs=blocked_tele_pairs,
                )

                # Active touchable destructive brush triggers that still remove an intact bridge
                avoid_tboxes = []
                for tidx_, (rf_, rk_, tbox_) in destr_btrigs.items():
                    if tidx_ in fired_destr_trigs_:
                        continue
                    t_ent = btrig_by_idx[tidx_]
                    if t_ent[8] or t_ent[9] > 0:  # notouch or shootable
                        continue
                    if _still_destructive(rf_, rk_, fired_, killed_):
                        pmin_ = (tbox_[0][0] - 16.0, tbox_[0][1] - 16.0, tbox_[0][2] - HEAD)
                        pmax_ = (tbox_[1][0] + 16.0, tbox_[1][1] + 16.0, tbox_[1][2])
                        avoid_tboxes.append((tidx_, pmin_, pmax_))

                return (neigh_w, closed_raw, active_hurt_boxes, active_door_phases, active_door_nodes,
                        active_lift_adj, open_doors, activated_doors, blocked_tele_tidxs, avoid_tboxes)

            def _safe_bfs_and_scc(start_n, neigh_w, fired_, avoid_tboxes, start_drops=()):
                """BFS from start_n avoiding `avoid_tboxes`, recording boundary touches and SCC(start_n)."""
                touched_ = {}  # tidx -> list of (kind, u, v)
                if start_n is None or neigh_w.node_blocked(start_n):
                    return set(), set(), {}, {}, touched_
                if start_drops and avoid_tboxes:
                    hit_s = []
                    for tidx_, pmn, pmx in avoid_tboxes:
                        if any(_drop_hits_pbox(ds_, pmn, pmx) for ds_ in start_drops):
                            hit_s.append(tidx_)
                    if hit_s:
                        for tidx_ in hit_s:
                            touched_.setdefault(tidx_, []).append(('drop', start_n, start_n))
                        return set(), set(), {}, {}, touched_
                ps_ = _pt(start_n)
                if avoid_tboxes:
                    hit_in = [
                        tidx_ for tidx_, pmn, pmx in avoid_tboxes
                        if pmn[0] < ps_[0] < pmx[0] and pmn[1] < ps_[1] < pmx[1] and pmn[2] < ps_[2] < pmx[2]
                    ]
                    if hit_in:
                        for tidx_ in hit_in:
                            touched_.setdefault(tidx_, []).append(('inside', start_n, start_n))
                        return set(), set(), {}, {}, touched_

                u_tmap_r = getattr(neigh_w, 'uncond_tele_map', a_uncond_teles)
                g_tmap_r = getattr(neigh_w, 'gated_tele_map', a_gated_teles)
                seen_ = {start_n}
                fwd_adj = {}
                fwd_nontele = {}
                dq_ = deque([start_n])
                while dq_:
                    u_ = dq_.popleft()
                    pu = _pt(u_)
                    tele_u = set(u_tmap_r.get(u_, ()))
                    for _td, _tn in g_tmap_r.get(u_, ()):
                        if _tn in fired_:
                            tele_u.add(_td)
                    if hasattr(neigh_w, 'tele_land'):
                        tele_u |= {d_l for d_l in (neigh_w.tele_land(d_) for d_ in tele_u) if d_l is not None}
                    out_u = []
                    out_nt = []
                    for v_ in neigh_w(u_, sp_step):
                        is_tele_e = (v_ in tele_u)
                        if avoid_tboxes:
                            pv = _pt(v_)
                            hit_ts = []
                            if is_tele_e and tele_drop_edges:
                                td_segs = tele_drop_edges.get((u_, v_))
                                if td_segs:
                                    for tidx_, pmn, pmx in avoid_tboxes:
                                        if any(_drop_hits_pbox(ds_, pmn, pmx) for ds_ in td_segs):
                                            hit_ts.append(tidx_)
                            for tidx_, pmn, pmx in avoid_tboxes:
                                if pmn[0] < pv[0] < pmx[0] and pmn[1] < pv[1] < pmx[1] and pmn[2] < pv[2] < pmx[2]:
                                    hit_ts.append(tidx_)
                            if not hit_ts and not is_tele_e:
                                ride = _plat_ride_of(u_, v_, fired_)
                                if ride is not None:
                                    (rx0, ry0, rx1, ry1), zl_, zt_ = ride
                                    p_in = (min(max(pu[0], rx0), rx1), min(max(pu[1], ry0), ry1), float(zl_))
                                    p_out = (min(max(pv[0], rx0), rx1), min(max(pv[1], ry0), ry1), float(zt_))
                                    ix0, ix1 = (rx0 + 16.0, rx1 - 16.0) if (rx1 - rx0) >= 32.0 else (0.5 * (rx0 + rx1), 0.5 * (rx0 + rx1))
                                    iy0, iy1 = (ry0 + 16.0, ry1 - 16.0) if (ry1 - ry0) >= 32.0 else (0.5 * (ry0 + ry1), 0.5 * (ry0 + ry1))
                                    for tidx_, pmn, pmx in avoid_tboxes:
                                        shaft_hit = (pmn[0] <= ix0 and pmx[0] >= ix1 and pmn[1] <= iy0 and pmx[1] >= iy1
                                                     and pmn[2] < zt_ and pmx[2] > zl_)
                                        if shaft_hit or _seg_aabb_intersects(pu, p_in, pmn, pmx) or _seg_aabb_intersects(p_out, pv, pmn, pmx):
                                            hit_ts.append(tidx_)
                                else:
                                    z_hi = max(pu[2], pv[2])
                                    pu2 = (pu[0], pu[1], z_hi)
                                    pm = (pv[0], pv[1], z_hi)
                                    for tidx_, pmn, pmx in avoid_tboxes:
                                        if ((pv[2] > pu[2] and _seg_aabb_intersects(pu, pu2, pmn, pmx))
                                                or _seg_aabb_intersects(pu2, pm, pmn, pmx)
                                                or (pv[2] < pu[2] and _seg_aabb_intersects(pm, pv, pmn, pmx))):
                                            hit_ts.append(tidx_)
                            if hit_ts:
                                k_hit = 'tele' if is_tele_e else 'edge'
                                for tidx_ in hit_ts:
                                    touched_.setdefault(tidx_, []).append((k_hit, u_, v_))
                                continue
                        out_u.append(v_)
                        if not is_tele_e:
                            out_nt.append(v_)
                        if v_ not in seen_:
                            seen_.add(v_)
                            dq_.append(v_)
                    if out_u:
                        fwd_adj[u_] = out_u
                    if out_nt:
                        fwd_nontele[u_] = out_nt

                # Compute SCC(start_n) = nodes in seen_ that can also reach start_n
                rev_adj = {}
                for u_, vlist_ in fwd_adj.items():
                    for v_ in vlist_:
                        rev_adj.setdefault(v_, []).append(u_)
                scc_ = {start_n}
                dq_r = deque([start_n])
                while dq_r:
                    u_ = dq_r.popleft()
                    for p_ in rev_adj.get(u_, ()):
                        if p_ not in scc_:
                            scc_.add(p_)
                            dq_r.append(p_)
                return seen_, scc_, fwd_adj, fwd_nontele, touched_

            def _held(coll_, spent_, kk_):
                return (sum(1 for ki_ in coll_ if key_color.get(ki_) == kk_)
                        - sum(1 for g_ in spent_ if group_key_req.get(g_) == kk_))

            a_keys_ord = sorted(a_keys, key=lambda k_: (0 if (k_[4] or k_[5]) else 1))

            def _pick_choices(coll_, spent_, scc_, fired_, killed_):
                # {color: {(rel_tgt, rel_ktgt, is_destr, loc_id): iidx}} when holding no key of a multi-signature color
                out_ = {}
                if not scc_ or not multi_sig_cols:
                    return out_
                for kk_ in multi_sig_cols:
                    if _held(coll_, spent_, kk_) > 0:
                        continue
                    sig_ = {}
                    for iidx_, kkind_, _sf_, icells_, itgt_, iktgt_, _il_ in a_keys:
                        if kkind_ != kk_ or iidx_ in coll_ or not (icells_ & scc_):
                            continue
                        dk_ = iidx_ in destr_keys and _still_destructive(*destr_keys[iidx_], fired_, killed_)
                        rtg_, rkt_ = _key_rel_sig(itgt_, iktgt_)
                        sig_.setdefault((rtg_, rkt_, dk_, iidx_ if kk_ in loc_cols else -1), iidx_)
                    if sig_:
                        out_[kk_] = sig_
                return out_

            def _close_state(pos_n, collected_, key_spent_, fired_, killed_, csources_, creusable_,
                             shoot_open_, fired_destr_trigs_, is_init=False):
                """Deterministically absorb all non-destructive, non-key-consuming progress inside SCC(pos_n)."""
                collected = set(collected_)
                fired = set(fired_)
                killed = set(killed_)
                csources = {k_: set(v_) for k_, v_ in csources_.items()}
                creusable = set(creusable_)
                shoot_open = set(shoot_open_)
                fired_destr_trigs = set(fired_destr_trigs_)
                start_drops = eff_drops if is_init else ()
                keys_ok = False

                for _it in range(64 + 16 * len(a_doors)):
                    (neigh_w, closed_raw, active_hurt_boxes, active_door_phases, active_door_nodes,
                     active_lift_adj, open_doors, activated_doors, blocked_tele_tidxs, avoid_tboxes) = _build_world_graph(
                        fired, killed, key_spent_, shoot_open, fired_destr_trigs,
                    )
                    r_fwd, scc, fwd_adj, fwd_nontele, touched_destr = _safe_bfs_and_scc(
                        pos_n, neigh_w, fired, avoid_tboxes, start_drops=start_drops,
                    )
                    progressed = False
                    amb_cols = _pick_choices(collected, key_spent_, scc, fired, killed)
                    # Non-destructive keys in SCC (QuakeC items.qc key_touch: at most one held key per color)
                    for iidx, kkind, _sf, icells, itgt, iktgt, _ilab in a_keys_ord:
                        if iidx in destr_keys and _still_destructive(*destr_keys[iidx], fired, killed):
                            continue
                        if icells & scc:
                            if iidx not in collected:
                                if not keys_ok or _held(collected, key_spent_, kkind) > 0 or kkind in amb_cols:
                                    continue
                                collected.add(iidx)
                                progressed = True
                            if _apply_emit(f'item_{iidx}', itgt, iktgt, False, fired, killed, csources, creusable, allow_destr=False):
                                progressed = True
                    # Non-destructive wired items in SCC
                    for iidx, _sf, icells, itgt, iktgt, _ilab in a_witems:
                        if iidx in destr_witems and _still_destructive(*destr_witems[iidx], fired, killed):
                            continue
                        if icells & scc:
                            if _apply_emit(f'item_{iidx}', itgt, iktgt, False, fired, killed, csources, creusable, allow_destr=False):
                                progressed = True
                    # Non-destructive buttons reachable/shootable from SCC (or remotely fired)
                    for midx, mr, mz0, mz1, mtname, mtgt, mktgt, mhealth, mwait, _msf, stance, _mlab in a_buttons:
                        if midx in destr_buttons and _still_destructive(*destr_buttons[midx], fired, killed):
                            continue
                        bcx, bcy, bcz = 0.5 * (mr[0] + mr[2]), 0.5 * (mr[1] + mr[3]), 0.5 * (mz0 + mz1)
                        hit_b = bool(mtname and mtname in fired)
                        if not hit_b and scc:
                            hit_b = bool(_button_touch_cells(mr, mz0, mz1, stance, scc, closed_raw=closed_raw))
                        if not hit_b and mhealth > 0 and scc:
                            hit_b = _los_from_reach(scc, bcx, bcy, bcz, closed_raw=closed_raw)
                        if hit_b:
                            if _apply_emit(f'btn_{midx}', mtgt, mktgt, mwait >= 0, fired, killed, csources, creusable, allow_destr=False):
                                progressed = True
                    # Non-destructive brush triggers in SCC (or initial start drop)
                    active_plat_rides = [
                        (psrc, *plat_ride_geo[pidx])
                        for pidx, ptname, _psf, psrc, _pdst, _plab in a_plats
                        if (not ptname or ptname in fired) and psrc and pidx in plat_ride_geo
                    ]
                    active_tele_drops_scc = [
                        ds_ for tidx_a, tn_t, sc_set, edst_a, etdrops in a_teles
                        if (tidx_a not in blocked_tele_tidxs and etdrops
                            and (not tn_t or tn_t in fired)
                            and (sc_set & scc) and (edst_a in scc))
                        for ds_ in etdrops
                    ]
                    active_drops_scc = (list(start_drops) + active_tele_drops_scc) if (start_drops and r_fwd) else active_tele_drops_scc
                    for tidx, _tcl, trr, tz0, tz1, ttname, ttgt, tktgt, notouch, thealth, reusable, _tsf, tcells, _tlab in a_btrigs:
                        if tidx in destr_btrigs and _still_destructive(*destr_btrigs[tidx][:2], fired, killed):
                            continue
                        hit_t = bool(ttname and ttname in fired)
                        if not hit_t and not notouch:
                            if tcells & scc:
                                hit_t = True
                            elif active_drops_scc and any(_drop_hits_box(ds_, float(trr[0]), float(trr[1]), tz0, float(trr[2]), float(trr[3]), tz1) for ds_ in active_drops_scc):
                                hit_t = True
                            elif scc:
                                rpairs_s = []
                                fhits_s = _trigger_fall_nodes(
                                    trr, tz0, tz1, scc, neigh_w,
                                    closed_raw=closed_raw, plat_rides=active_plat_rides,
                                    hurt_boxes=active_hurt_boxes,
                                    allow_runoff_land=True, runoff_live_nodes=scc,
                                    runoff_pairs_out=rpairs_s,
                                )
                                if rpairs_s:
                                    hit_t = True
                                elif fhits_s:
                                    # Only absorb fall-trigger eagerly when a jump-up or bidirectional edge within SCC hits it
                                    pmn_t = (float(trr[0]) - 16.0, float(trr[1]) - 16.0, float(tz0) - HEAD)
                                    pmx_t = (float(trr[2]) + 16.0, float(trr[3]) + 16.0, float(tz1))
                                    for u_ in scc:
                                        ux_, uy_, uz_ = _pt(u_)
                                        if pmn_t[0] <= ux_ <= pmx_t[0] and pmn_t[1] <= uy_ <= pmx_t[1] and (tz0 - HEAD - sp_jump_h) <= uz_ < tz1:
                                            hit_t = True
                                            break
                                        for v_ in fwd_nontele.get(u_, ()):
                                            if v_ not in scc:
                                                continue
                                            vx_, vy_, vz_ = _pt(v_)
                                            if ((vz_ <= uz_ and (_seg_aabb_intersects((ux_, uy_, uz_), (vx_, vy_, uz_), pmn_t, pmx_t)
                                                                 or _seg_aabb_intersects((vx_, vy_, uz_), (vx_, vy_, vz_), pmn_t, pmx_t)))
                                                    or (vz_ > uz_ and (_seg_aabb_intersects((ux_, uy_, uz_), (ux_, uy_, vz_), pmn_t, pmx_t)
                                                                       or _seg_aabb_intersects((ux_, uy_, vz_), (vx_, vy_, vz_), pmn_t, pmx_t)))):
                                                hit_t = True
                                                break
                                        if hit_t:
                                            break
                        if not hit_t and not notouch and thealth > 0 and scc:
                            hit_t = _los_from_reach(
                                scc, 0.5 * (trr[0] + trr[2]), 0.5 * (trr[1] + trr[3]), 0.5 * (tz0 + tz1),
                                closed_raw=closed_raw,
                            )
                        if hit_t:
                            if _apply_emit(f'trig_{tidx}', ttgt, tktgt, reusable, fired, killed, csources, creusable, allow_destr=False):
                                progressed = True
                    # Shootable non-key non-destructive doors & open doors with outgoing non-destructive targets
                    for dr_ in a_doors:
                        midx, mcls, mr, mz0, mz1, key_req, mtname, mhealth, start_open, _ys, _msf, mtgt, mktgt, _mlab = dr_
                        d_destr = (midx in destr_doors and _still_destructive(*destr_doors[midx], fired, killed))
                        if d_destr:
                            continue
                        gid = door_gid_by_midx[midx]
                        if (midx not in open_doors or (start_open and midx not in activated_doors)) and group_key_req[gid] is None and mcls == 'func_door' and mhealth > 0 and midx not in shoot_open and scc:
                            if _los_from_reach(scc, 0.5 * (mr[0] + mr[2]), 0.5 * (mr[1] + mr[3]), 0.5 * (mz0 + mz1), closed_raw=closed_raw):
                                shoot_open.add(midx)
                                progressed = True
                        if (mtgt or mktgt) and midx in open_doors:
                            near_d = _rect_nodes(mr, mz0, mz1, pad_xy=32.0, pad_z_lo=HEAD, pad_z_hi=0.0)
                            if (near_d & scc) or (mtname and mtname in fired):
                                if _apply_emit(f'door_{midx}', mtgt, mktgt, False, fired, killed, csources, creusable, allow_destr=False):
                                    progressed = True
                    # Non-destructive wired monsters killable from SCC
                    for midx, mcls, mx, my, mz, mtname, mtgt, mktgt, _msf in a_wmons:
                        if midx in destr_wmons and _still_destructive(*destr_wmons[midx], fired, killed):
                            continue
                        if mcls == 'monster_boss' and mtname and mtname not in fired:
                            continue
                        mnode = _resolve_point_node(mx, my, mz)
                        killable = (mnode in scc) if mnode is not None else False
                        if not killable and scc:
                            killable = _los_from_reach(scc, mx, my, mz + 32.0, closed_raw=closed_raw)
                        if not killable and monster_teles and scc:
                            mspec_ = MONSTER_SPECS.get(mcls)
                            m_hxy = float(mspec_[1]) if mspec_ else 16.0
                            m_eh = float(mspec_[3]) if mspec_ else 64.0
                            closet_walk = None
                            for tname_m, tsf_m, tr_m, tz0_m, tz1_m, dst_m, (tdx_m, tdy_m, tdz_m), tcells_m in monster_teles:
                                if not active_on(tsf_m) or (tname_m and tname_m not in fired):
                                    continue
                                can_enter = (tr_m[0] - m_hxy <= mx <= tr_m[2] + m_hxy
                                             and tr_m[1] - m_hxy <= my <= tr_m[3] + m_hxy
                                             and tz0_m - m_eh <= mz <= tz1_m)
                                if not can_enter and mnode is not None and tcells_m:
                                    if closet_walk is None:
                                        closet_walk = _bfs_multi([mnode], _neighbours_walk, step=STEP)
                                    can_enter = bool(tcells_m & closet_walk.keys())
                                if not can_enter:
                                    continue
                                if ((dst_m is not None and dst_m in scc)
                                        or _los_from_reach(scc, tdx_m, tdy_m, tdz_m + 32.0, closed_raw=closed_raw)):
                                    killable = True
                                    break
                        if killable and _apply_emit(f'mon_{midx}', mtgt, mktgt, False, fired, killed, csources, creusable, allow_destr=False):
                            progressed = True
                    if not progressed:
                        if keys_ok:
                            break
                        keys_ok = True
                        continue
                    keys_ok = False

                # Check exit reachability from r_fwd (including drops/falls/tele-drops)
                exit_hit = False
                if r_fwd:
                    plat_rides_f = [
                        (psrc, *plat_ride_geo[pidx])
                        for pidx, ptname, _psf, psrc, _pdst, _plab in a_plats
                        if (not ptname or ptname in fired) and psrc and pidx in plat_ride_geo
                    ]
                    for _tidx, _trr, _tz0, _tz1, _tsf, tcells, _tlab in a_exits:
                        if tcells & r_fwd:
                            exit_hit = True
                            break
                        if start_drops and any(_drop_hits_box(ds_, float(_trr[0]), float(_trr[1]), _tz0, float(_trr[2]), float(_trr[3]), _tz1) for ds_ in start_drops):
                            exit_hit = True
                            break
                        for tidx_x, tn_t, sc_set, _edst, etdrops in a_teles:
                            if (tidx_x not in blocked_tele_tidxs and etdrops
                                    and (not tn_t or tn_t in fired)
                                    and (sc_set & r_fwd)
                                    and any(_drop_hits_box(ds_, float(_trr[0]), float(_trr[1]), _tz0, float(_trr[2]), float(_trr[3]), _tz1) for ds_ in etdrops)):
                                exit_hit = True
                                break
                        if exit_hit:
                            break
                        if _trigger_fall_nodes(_trr, _tz0, _tz1, r_fwd, neigh_w, closed_raw=closed_raw, plat_rides=plat_rides_f, allow_open_pit=True, hurt_boxes=active_hurt_boxes):
                            exit_hit = True
                            break

                pos_rep = min(scc) if scc else pos_n
                c_key = tuple(
                    (c_[0], True if (c_[1] in creusable or len(csources.get(c_[1], ())) >= c_[4])
                     else frozenset(csources.get(c_[1], ())))
                    for c_ in a_counters if c_[1]
                )
                state_key = (
                    pos_rep,
                    frozenset(collected),
                    frozenset(key_spent_),
                    frozenset(fired),
                    frozenset(killed),
                    c_key,
                    frozenset(shoot_open),
                    frozenset(fired_destr_trigs),
                )
                return dict(
                    key=state_key, pos=pos_rep,
                    collected=frozenset(collected), key_spent=frozenset(key_spent_),
                    fired=frozenset(fired), killed=frozenset(killed),
                    csources={k_: frozenset(v_) for k_, v_ in csources.items()},
                    creusable=frozenset(creusable), shoot_open=frozenset(shoot_open),
                    fired_destr_trigs=frozenset(fired_destr_trigs),
                    neigh=neigh_w, closed_raw=closed_raw, active_hurt_boxes=active_hurt_boxes,
                    active_door_phases=active_door_phases, active_door_nodes=active_door_nodes,
                    active_lift_adj=active_lift_adj, open_doors=open_doors, activated_doors=activated_doors,
                    blocked_tele_tidxs=blocked_tele_tidxs, avoid_tboxes=avoid_tboxes,
                    r_fwd=r_fwd, scc=scc, fwd_adj=fwd_adj, fwd_nontele=fwd_nontele,
                    touched_destr=touched_destr, reached_exit=exit_hit,
                )

            def _cut_jump_landings(pre_r_fwd, pre_neigh, pre_fired, pre_lift_adj, rem_nodes, tbox_, new_neigh, new_closed_raw):
                """Surviving non-vanished ledges reachable by a running jump off a vanishing bridge."""
                lost_ = {dn_ for dn_ in rem_nodes if dn_ not in pre_r_fwd}
                if not lost_:
                    return []
                u_tmap_c = getattr(pre_neigh, 'uncond_tele_map', a_uncond_teles)
                g_tmap_c = getattr(pre_neigh, 'gated_tele_map', a_gated_teles)
                land_ = set()
                for l_ in lost_:
                    tele_l = set(u_tmap_c.get(l_, ()))
                    for _td, _tn in g_tmap_c.get(l_, ()):
                        if _tn in pre_fired:
                            tele_l.add(_td)
                    if hasattr(pre_neigh, 'tele_land'):
                        tele_l |= {d_l for d_l in (pre_neigh.tele_land(d_) for d_ in tele_l) if d_l is not None}
                    lift_l = set(pre_lift_adj.get(l_, ()))
                    for v_ in pre_neigh(l_, sp_step):
                        if (v_ not in rem_nodes and v_ not in pre_r_fwd
                                and v_ not in tele_l and v_ not in lift_l
                                and _plat_ride_of(l_, v_, pre_fired) is None
                                and not new_neigh.node_blocked(v_)):
                            land_.add(v_)
                if not land_:
                    return []
                b0t, b1t = tbox_
                _in_tb = lambda p_: (
                    b0t[0] - 16.0 < p_[0] < b1t[0] + 16.0
                    and b0t[1] - 16.0 < p_[1] < b1t[1] + 16.0
                    and b0t[2] - HEAD < p_[2] < b1t[2]
                )
                _jclr = lambda a_, b_: (
                    not (new_closed_raw and any(_seg_aabb_intersects(a_, b_, b0, b1) for b0, b1 in new_closed_raw))
                    and _los_clear(a_[0], a_[1], a_[2], b_[0], b_[1], b_[2])
                )
                land_pts = [(vn_, _pt(vn_)) for vn_ in land_]
                lx0 = min(p_[0] for _, p_ in land_pts)
                lx1 = max(p_[0] for _, p_ in land_pts)
                ly0 = min(p_[1] for _, p_ in land_pts)
                ly1 = max(p_[1] for _, p_ in land_pts)
                lz0 = min(p_[2] for _, p_ in land_pts)
                free_ = []
                for n_ in pre_r_fwd:
                    q_ = _pt(n_)
                    if n_ in rem_nodes and _in_tb(q_):
                        continue
                    if q_[2] < lz0 - sp_lift_jump_h:
                        continue
                    max_r = sp_cut_jump_r + max(0.0, q_[2] - lz0)
                    if lx0 - max_r <= q_[0] <= lx1 + max_r and ly0 - max_r <= q_[1] <= ly1 + max_r:
                        free_.append((n_, q_))
                out_l = []
                for vn_, p_ in land_pts:
                    p32 = (p_[0], p_[1], p_[2] + 32.0)
                    cands_ = []
                    for un_, q_ in free_:
                        if q_[2] >= p_[2] - sp_lift_jump_h:
                            dh = math.hypot(q_[0] - p_[0], q_[1] - p_[1])
                            if dh <= sp_cut_jump_r + max(0.0, q_[2] - p_[2]):
                                cands_.append((dh, un_, q_))
                    cands_.sort()
                    for _dh, _un, q_ in cands_:
                        q32 = (q_[0], q_[1], q_[2] + 32.0)
                        if _jclr(q32, p32) or (
                            q_[2] > p_[2]
                            and _jclr(q32, (p_[0], p_[1], q_[2] + 32.0))
                            and _jclr((p_[0], p_[1], q_[2] + 32.0), p32)
                        ):
                            out_l.append(vn_)
                            break
                return out_l

            # Run bounded BFS over canonical states
            s0 = _close_state(sim_start, (), (), (), (), {}, (), (), (), is_init=True)
            states = {s0['key']: s0}
            edges = {}          # src_key -> [(kind, meta, dst_key), ...]
            rev_edges = {}      # dst_key -> set(src_key)
            truncated = set()   # state keys not expanded because max_states was hit
            removed_bridge_mids = set()
            dq_s = deque([s0['key']])

            def _emit_post_states(st_cur, edge_kind, edge_meta, cand_nodes, new_collected, new_key_spent,
                                  new_fired, new_killed, new_csources, new_creusable, new_shoot_open,
                                  new_fired_destr, extra_landings=(), board_seeds=None, action_delays=None):
                nonlocal truncated
                (new_neigh, new_closed_raw, _hb, new_phases, _adn, _ala, _od, _ad, _bt, _av) = _build_world_graph(
                    new_fired, new_killed, new_key_spent, new_shoot_open, new_fired_destr,
                )
                newly_gone_phases = st_cur['active_door_phases'] - new_phases
                for m_g, _ph_g in newly_gone_phases:
                    if m_g in removable_doors:
                        removed_bridge_mids.add(m_g)

                lift_landings = []
                timing_cross = set()
                if newly_gone_phases:
                    b_seeds = [s_ for s_ in (cand_nodes if board_seeds is None else board_seeds) if s_ is not None]
                    f_d, k_d = action_delays if action_delays is not None else ({}, {})
                    rem_map = {}
                    for m_g, ph_g in newly_gone_phases:
                        dr_g = door_by_midx.get(m_g)
                        mtname_g = dr_g[6] if dr_g else ''
                        gtn_g = group_tnames[door_gid_by_midx[m_g]] if m_g in door_gid_by_midx else ()
                        kd_g = k_d.get(mtname_g) if (mtname_g and k_d) else None
                        fd_g = (
                            min((f_d[tn_] for tn_ in gtn_g if tn_ in f_d), default=None)
                            if (m_g in door_stay_open and f_d) else None
                        )
                        if edge_kind == 'key_door' and m_g in door_stay_open and door_gid_by_midx.get(m_g) == edge_meta[1]:
                            fd_g = 0.0 if fd_g is None else min(fd_g, 0.0)
                        if kd_g is not None and (fd_g is None or kd_g <= fd_g):
                            mode_g, del_g = 'kill', kd_g
                        elif fd_g is not None and ph_g == 'init':
                            mode_g, del_g = 'retract', fd_g
                        elif ph_g == 'init' and m_g in door_stay_open and not (mtname_g and mtname_g in new_killed):
                            mode_g, del_g = 'retract', 0.0
                        else:
                            mode_g, del_g = 'kill', 0.0
                        if ph_g != 'init' and mode_g != 'kill':
                            continue
                        p_dns = door_phase_nodes.get((m_g, ph_g), set()) & st_cur['active_door_nodes']
                        if not p_dns:
                            continue
                        if m_g in rem_map:
                            prev_m, prev_dns, prev_d = rem_map[m_g]
                            rem_map[m_g] = (prev_m, prev_dns | p_dns, min(prev_d, del_g))
                        else:
                            rem_map[m_g] = (mode_g, set(p_dns), del_g)
                    if rem_map and b_seeds:
                        boardable_m, timing_cross, _cm = _eval_door_timing(
                            rem_map, [(s_, 0.0) for s_ in b_seeds], (), st_cur['r_fwd'],
                            st_cur['neigh'], st_cur['fired'], st_cur['active_lift_adj'],
                            closed_raw=st_cur['closed_raw'], new_neigh=new_neigh,
                            uncond_teles=a_uncond_teles, gated_teles=a_gated_teles,
                        )
                        for m_b in boardable_m:
                            for _lu, lv_ in door_lift_edges.get(m_b, ()):
                                lift_landings.append(lv_)

                resolved = []
                for cn_ in cand_nodes:
                    if cn_ is None:
                        continue
                    if not new_neigh.node_blocked(cn_):
                        resolved.append(cn_)
                    elif hasattr(new_neigh, 'tele_land'):
                        dl_ = new_neigh.tele_land(cn_)
                        if dl_ is not None:
                            resolved.append(dl_)
                for el_ in extra_landings:
                    if el_ is not None and not new_neigh.node_blocked(el_):
                        resolved.append(el_)
                for cl_ in timing_cross:
                    if cl_ is not None and not new_neigh.node_blocked(cl_):
                        resolved.append(cl_)
                for ll_ in lift_landings:
                    if ll_ is not None and not new_neigh.node_blocked(ll_):
                        resolved.append(ll_)

                # Deduplicate candidate landings by post-event SCC
                covered = set()
                for rn_ in resolved:
                    if rn_ in covered:
                        continue
                    if len(states) >= max_states:
                        truncated.add(st_cur['key'])
                        return
                    ns_ = _close_state(
                        rn_, new_collected, new_key_spent, new_fired, new_killed,
                        new_csources, new_creusable, new_shoot_open, new_fired_destr,
                    )
                    covered.add(rn_)
                    covered.update(ns_['scc'])
                    nk_ = ns_['key']
                    if nk_ not in states:
                        states[nk_] = ns_
                        dq_s.append(nk_)
                    edges.setdefault(st_cur['key'], []).append((edge_kind, edge_meta, nk_))
                    rev_edges.setdefault(nk_, set()).add(st_cur['key'])

            while dq_s:
                if len(states) >= max_states:
                    truncated.update(dq_s)
                    dq_s.clear()
                    break
                cur_k = dq_s.popleft()
                st = states[cur_k]

                # 1) Key-consuming door openings within SCC (CDEFG-119; downstream doors are reached via move_oneway)
                r_fwd = st['r_fwd']
                scc = st['scc']
                if scc:
                    for gid, gkey in group_key_req.items():
                        if gkey is None or gid in st['key_spent']:
                            continue
                        members = door_groups[gid]
                        if any(m_[0] in st['open_doors'] for m_ in members):
                            continue
                        if _held(st['collected'], st['key_spent'], gkey) <= 0:
                            continue
                        t_hit = group_touch_cells[gid] & scc
                        if not t_hit:
                            continue
                        nf = set(st['fired'])
                        nk = set(st['killed'])
                        ncs = {k_: set(v_) for k_, v_ in st['csources'].items()}
                        ncr = set(st['creusable'])
                        nks = set(st['key_spent']) | {gid}
                        kd_fd, kd_kd = {}, {}
                        for m_ in members:
                            if m_[11] or m_[12]:
                                _apply_emit(f'door_{m_[0]}', m_[11], m_[12], False, nf, nk, ncs, ncr, allow_destr=True)
                                fm_, km_ = _trans_effects_timed(door_delay.get(m_[0], 0.0), m_[11], m_[12])
                                for k__, v__ in fm_.items():
                                    if v__ < kd_fd.get(k__, 1e18):
                                        kd_fd[k__] = v__
                                for k__, v__ in km_.items():
                                    if v__ < kd_kd.get(k__, 1e18):
                                        kd_kd[k__] = v__
                        opens_rem_bridge = any(
                            (m_[0] in removable_doors and m_[0] in door_stay_open)
                            for m_ in members
                        ) or bool((nf - set(st['fired'])) & removable_retract_tnames) or bool((nk - set(st['killed'])) & removable_kill_tnames)
                        cands = sorted(t_hit) if opens_rem_bridge else [st['pos']]
                        _emit_post_states(
                            st, 'key_door', (gkey, gid), cands,
                            st['collected'], nks, nf, nk, ncs, ncr, st['shoot_open'], st['fired_destr_trigs'],
                            board_seeds=t_hit, action_delays=(kd_fd, kd_kd),
                        )

                if st['reached_exit']:
                    continue

                # 1b) Which same-color key to pick up (one held key per color blocks other pickups)
                for kk_p, sig_p in _pick_choices(st['collected'], st['key_spent'], scc, st['fired'], st['killed']).items():
                    for (_rtg, _rkt, pdk_, _ploc), piidx in sig_p.items():
                        if pdk_:
                            continue  # destructive keys handled in 2c
                        ptg_, pkt_ = key_by_iidx[piidx][4], key_by_iidx[piidx][5]
                        nf = set(st['fired'])
                        nk = set(st['killed'])
                        ncs = {k_: set(v_) for k_, v_ in st['csources'].items()}
                        ncr = set(st['creusable'])
                        _apply_emit(f'item_{piidx}', ptg_, pkt_, False, nf, nk, ncs, ncr, allow_destr=False)
                        _emit_post_states(
                            st, 'key_pick', (kk_p, piidx), [st['pos']],
                            st['collected'] | {piidx}, st['key_spent'], nf, nk, ncs, ncr, st['shoot_open'], st['fired_destr_trigs'],
                        )

                # 2) Destructive bridge-removing events
                # 2a) Destructive brush triggers (remotely fired, touched on boundary, mid-air fall, or shootable)
                for tidx_, (rf_, rk_, tbox_) in destr_btrigs.items():
                    if tidx_ in st['fired_destr_trigs'] or not _still_destructive(rf_, rk_, st['fired'], st['killed']):
                        continue
                    t_ent = btrig_by_idx[tidx_]
                    _ti, _tcl, trr_, tz0_, tz1_, ttn_, ttg_, tkt_, notouch_, thealth_, reus_, _tsf, _tc, _tlb = t_ent
                    touches = st['touched_destr'].get(tidx_, ())
                    cands = []
                    hit_by_touch = False
                    board_s = None
                    if ttn_ and ttn_ in st['fired']:
                        cands.append(st['pos'])
                        board_s = [st['pos']]
                    if touches:
                        hit_by_touch = True
                        board_s = [v_t for _k, _u, v_t in touches]
                    if not hit_by_touch and not notouch_ and r_fwd:
                        if thealth_ <= 0:
                            plat_rides_s = [
                                (psrc, *plat_ride_geo[pidx])
                                for pidx, ptname, _psf, psrc, _pdst, _plab in a_plats
                                if (not ptname or ptname in st['fired']) and psrc and pidx in plat_ride_geo
                            ]
                            rpairs_d = []
                            f_hits = _trigger_fall_nodes(
                                trr_, tz0_, tz1_, r_fwd, st['neigh'], closed_raw=st['closed_raw'],
                                plat_rides=plat_rides_s, hurt_boxes=st['active_hurt_boxes'],
                                allow_runoff_land=True, runoff_pairs_out=rpairs_d,
                            )
                            if f_hits:
                                hit_by_touch = True
                                runoff_u_d = {u_ for u_, _v in rpairs_d}
                                direct_d = f_hits - runoff_u_d
                                # Run-off activations leave the player on the landing floor, not the ledge.
                                land_d = sorted(direct_d) + sorted({v_ for _u, v_ in rpairs_d})
                                cands.extend(land_d)
                                board_s = land_d
                        elif thealth_ > 0:
                            tx_, ty_, tz_ = 0.5 * (trr_[0] + trr_[2]), 0.5 * (trr_[1] + trr_[3]), 0.5 * (tz0_ + tz1_)
                            cands.extend(_los_nodes(r_fwd, tx_, ty_, tz_, closed_raw=st['closed_raw']))
                    if not touches and not cands:
                        continue
                    nf = set(st['fired'])
                    nk = set(st['killed'])
                    ncs = {k_: set(v_) for k_, v_ in st['csources'].items()}
                    ncr = set(st['creusable'])
                    nfd = set(st['fired_destr_trigs']) | {tidx_}
                    _apply_emit(f'trig_{tidx_}', ttg_, tkt_, reus_, nf, nk, ncs, ncr, allow_destr=True)
                    (new_neigh, new_closed_raw, _hb, new_phases, _adn, _ala, _od, _ad, _bt, _av) = _build_world_graph(
                        nf, nk, st['key_spent'], st['shoot_open'], nfd,
                    )
                    newly_gone = st['active_door_phases'] - new_phases
                    extra_l = []
                    if newly_gone and hit_by_touch:
                        rem_nodes = set()
                        for op_ in newly_gone:
                            rem_nodes.update(door_phase_nodes.get(op_, ()))
                        if rem_nodes:
                            extra_l.extend(_cut_jump_landings(
                                r_fwd, st['neigh'], st['fired'], st['active_lift_adj'],
                                rem_nodes, tbox_, new_neigh, new_closed_raw,
                            ))
                    if touches:
                        cands = list(cands) + [v_t for _k, _u, v_t in touches]
                        if not any(not new_neigh.node_blocked(v_t) for _k, _u, v_t in touches):
                            for kind_t, u_t, _vt in touches:
                                if kind_t == 'edge' and not new_neigh.node_blocked(u_t):
                                    cands.append(u_t)
                    _emit_post_states(
                        st, 'destr_trig', tidx_, cands,
                        st['collected'], st['key_spent'], nf, nk, ncs, ncr, st['shoot_open'], nfd,
                        extra_landings=extra_l, board_seeds=board_s,
                        action_delays=_trans_effects_timed(btrig_delay.get(tidx_, 0.0), ttg_, tkt_),
                    )

                # 2b) Destructive buttons
                if r_fwd:
                    for midx, mr, mz0, mz1, mtname, mtgt, mktgt, mhealth, mwait, _msf, stance, _mlab in a_buttons:
                        if midx not in destr_buttons or not _still_destructive(*destr_buttons[midx], st['fired'], st['killed']):
                            continue
                        bcx, bcy, bcz = 0.5 * (mr[0] + mr[2]), 0.5 * (mr[1] + mr[3]), 0.5 * (mz0 + mz1)
                        cands = []
                        if mtname and mtname in st['fired']:
                            cands.append(st['pos'])
                        else:
                            t_b = _button_touch_cells(mr, mz0, mz1, stance, r_fwd, closed_raw=st['closed_raw'])
                            if t_b:
                                cands.extend(sorted(t_b))
                            if mhealth > 0:
                                cands.extend(_los_nodes(r_fwd, bcx, bcy, bcz, closed_raw=st['closed_raw']))
                        if not cands:
                            continue
                        nf = set(st['fired'])
                        nk = set(st['killed'])
                        ncs = {k_: set(v_) for k_, v_ in st['csources'].items()}
                        ncr = set(st['creusable'])
                        if not _apply_emit(f'btn_{midx}', mtgt, mktgt, mwait >= 0, nf, nk, ncs, ncr, allow_destr=True):
                            continue
                        _emit_post_states(
                            st, 'destr_btn', midx, cands,
                            st['collected'], st['key_spent'], nf, nk, ncs, ncr, st['shoot_open'], st['fired_destr_trigs'],
                            action_delays=_trans_effects_timed(button_delay.get(midx, 0.0), mtgt, mktgt),
                        )

                    # 2c) Destructive keys & wired items
                    for iidx, kkind, _sf, icells, itgt, iktgt, _ilab in a_keys:
                        if iidx in st['collected'] or iidx not in destr_keys or not _still_destructive(*destr_keys[iidx], st['fired'], st['killed']):
                            continue
                        if _held(st['collected'], st['key_spent'], kkind) > 0:
                            continue
                        hit_k = icells & r_fwd
                        if not hit_k:
                            continue
                        nf = set(st['fired'])
                        nk = set(st['killed'])
                        ncs = {k_: set(v_) for k_, v_ in st['csources'].items()}
                        ncr = set(st['creusable'])
                        nc = set(st['collected']) | {iidx}
                        _apply_emit(f'item_{iidx}', itgt, iktgt, False, nf, nk, ncs, ncr, allow_destr=True)
                        _emit_post_states(
                            st, 'destr_key', iidx, sorted(hit_k),
                            nc, st['key_spent'], nf, nk, ncs, ncr, st['shoot_open'], st['fired_destr_trigs'],
                            action_delays=_trans_effects_timed(0.0, itgt, iktgt),
                        )
                    for iidx, _sf, icells, itgt, iktgt, _ilab in a_witems:
                        if iidx not in destr_witems or not _still_destructive(*destr_witems[iidx], st['fired'], st['killed']):
                            continue
                        hit_w = icells & r_fwd
                        if not hit_w:
                            continue
                        nf = set(st['fired'])
                        nk = set(st['killed'])
                        ncs = {k_: set(v_) for k_, v_ in st['csources'].items()}
                        ncr = set(st['creusable'])
                        if not _apply_emit(f'item_{iidx}', itgt, iktgt, False, nf, nk, ncs, ncr, allow_destr=True):
                            continue
                        _emit_post_states(
                            st, 'destr_item', iidx, sorted(hit_w),
                            st['collected'], st['key_spent'], nf, nk, ncs, ncr, st['shoot_open'], st['fired_destr_trigs'],
                            action_delays=_trans_effects_timed(0.0, itgt, iktgt),
                        )

                    # 2d) Destructive doors (non-key)
                    for dr_ in a_doors:
                        midx, mcls, mr, mz0, mz1, key_req, mtname, mhealth, start_open, yes_shoot, _msf, mtgt, mktgt, _mlab = dr_
                        if midx not in destr_doors or not _still_destructive(*destr_doors[midx], st['fired'], st['killed']):
                            continue
                        gid = door_gid_by_midx[midx]
                        if group_key_req[gid] is not None:
                            continue
                        gtn = group_tnames[gid]
                        remote_open = bool(gtn & st['fired'])
                        can_open = (not gtn) or remote_open or yes_shoot
                        cands = []
                        if remote_open:
                            cands.append(st['pos'])
                        near_d = _rect_nodes(mr, mz0, mz1, pad_xy=32.0, pad_z_lo=HEAD, pad_z_hi=0.0) & r_fwd
                        if can_open and near_d:
                            cands.extend(sorted(near_d))
                        if mhealth > 0 or (mcls == 'func_door_secret' and yes_shoot):
                            dcx, dcy, dcz = 0.5 * (mr[0] + mr[2]), 0.5 * (mr[1] + mr[3]), 0.5 * (mz0 + mz1)
                            cands.extend(_los_nodes(r_fwd, dcx, dcy, dcz, closed_raw=st['closed_raw']))
                        if not cands:
                            continue
                        nf = set(st['fired'])
                        nk = set(st['killed'])
                        ncs = {k_: set(v_) for k_, v_ in st['csources'].items()}
                        ncr = set(st['creusable'])
                        nso = set(st['shoot_open']) | {midx}
                        if not _apply_emit(f'door_{midx}', mtgt, mktgt, False, nf, nk, ncs, ncr, allow_destr=True):
                            continue
                        _emit_post_states(
                            st, 'destr_door', midx, cands,
                            st['collected'], st['key_spent'], nf, nk, ncs, ncr, nso, st['fired_destr_trigs'],
                            action_delays=_trans_effects_timed(door_delay.get(midx, 0.0), mtgt, mktgt),
                        )

                    # 2e) Destructive wired monsters (including closet teleporters)
                    for midx, mcls, mx, my, mz, mtname, mtgt, mktgt, _msf in a_wmons:
                        if midx not in destr_wmons or not _still_destructive(*destr_wmons[midx], st['fired'], st['killed']):
                            continue
                        if mcls == 'monster_boss' and mtname and mtname not in st['fired']:
                            continue
                        mnode = _resolve_point_node(mx, my, mz)
                        cands = []
                        if mnode is not None and mnode in r_fwd:
                            cands.append(mnode)
                        cands.extend(_los_nodes(r_fwd, mx, my, mz + 32.0, closed_raw=st['closed_raw']))
                        if monster_teles:
                            mspec_ = MONSTER_SPECS.get(mcls)
                            m_hxy = float(mspec_[1]) if mspec_ else 16.0
                            m_eh = float(mspec_[3]) if mspec_ else 64.0
                            closet_walk = None
                            for tname_m, tsf_m, tr_m, tz0_m, tz1_m, dst_m, (tdx_m, tdy_m, tdz_m), tcells_m in monster_teles:
                                if not active_on(tsf_m) or (tname_m and tname_m not in st['fired']):
                                    continue
                                can_enter = (tr_m[0] - m_hxy <= mx <= tr_m[2] + m_hxy
                                             and tr_m[1] - m_hxy <= my <= tr_m[3] + m_hxy
                                             and tz0_m - m_eh <= mz <= tz1_m)
                                if not can_enter and mnode is not None and tcells_m:
                                    if closet_walk is None:
                                        closet_walk = _bfs_multi([mnode], _neighbours_walk, step=STEP)
                                    can_enter = bool(tcells_m & closet_walk.keys())
                                if not can_enter:
                                    continue
                                if dst_m is not None and dst_m in r_fwd:
                                    cands.append(dst_m)
                                cands.extend(_los_nodes(r_fwd, tdx_m, tdy_m, tdz_m + 32.0, closed_raw=st['closed_raw']))
                        if not cands:
                            continue
                        nf = set(st['fired'])
                        nk = set(st['killed'])
                        ncs = {k_: set(v_) for k_, v_ in st['csources'].items()}
                        ncr = set(st['creusable'])
                        if not _apply_emit(f'mon_{midx}', mtgt, mktgt, False, nf, nk, ncs, ncr, allow_destr=True):
                            continue
                        _emit_post_states(
                            st, 'destr_mon', midx, cands,
                            st['collected'], st['key_spent'], nf, nk, ncs, ncr, st['shoot_open'], st['fired_destr_trigs'],
                            action_delays=_trans_effects_timed(0.0, mtgt, mktgt),
                        )

                # 3) One-way transitions into downstream SCCs containing useful objectives
                downstream = r_fwd - scc
                if downstream:
                    interesting = set()
                    for iidx, _kk, _sf, icells, _it, _ik, _il in a_keys:
                        if iidx not in st['collected']:
                            interesting.update(icells & downstream)
                    for iidx, _sf, icells, itgt, iktgt, _il in a_witems:
                        if (itgt and itgt in rel_fire_tnames and itgt not in st['fired']) or (iktgt and iktgt in rel_kill_tnames and iktgt not in st['killed']) or (itgt in counter_tnames):
                            interesting.update(icells & downstream)
                    for midx, mr, mz0, mz1, _mtn, mtgt, mktgt, mhealth, _mw, _msf, stance, _ml in a_buttons:
                        if (mtgt and mtgt in rel_fire_tnames and mtgt not in st['fired']) or (mktgt and mktgt in rel_kill_tnames and mktgt not in st['killed']) or (mtgt in counter_tnames):
                            interesting.update(_button_touch_cells(mr, mz0, mz1, stance, downstream, closed_raw=st['closed_raw']))
                            if mhealth > 0:
                                interesting.update(_los_nodes(downstream, 0.5 * (mr[0] + mr[2]), 0.5 * (mr[1] + mr[3]), 0.5 * (mz0 + mz1), closed_raw=st['closed_raw']))
                    for tidx, _tcl, trr, tz0, tz1, _ttn, ttgt, tktgt, notouch, thealth, _reus, _tsf, tcells, _tl in a_btrigs:
                        if notouch:
                            continue
                        if (ttgt and ttgt in rel_fire_tnames and ttgt not in st['fired']) or (tktgt and tktgt in rel_kill_tnames and tktgt not in st['killed']) or (ttgt in counter_tnames):
                            interesting.update(tcells & downstream)
                            if thealth > 0:
                                interesting.update(_los_nodes(downstream, 0.5 * (trr[0] + trr[2]), 0.5 * (trr[1] + trr[3]), 0.5 * (tz0 + tz1), closed_raw=st['closed_raw']))
                            else:
                                interesting.update(_trigger_fall_nodes(
                                    trr, tz0, tz1, downstream, st['neigh'],
                                    closed_raw=st['closed_raw'], hurt_boxes=st['active_hurt_boxes'],
                                    allow_runoff_land=True,
                                ))
                    for dr_ in a_doors:
                        midx, mcls, mr, mz0, mz1, _kr, _mtn, mhealth, _so, yes_shoot, _msf, mtgt, mktgt, _ml = dr_
                        gid = door_gid_by_midx[midx]
                        if group_key_req[gid] is not None and gid not in st['key_spent']:
                            interesting.update(group_touch_cells[gid] & downstream)
                        elif midx not in st['open_doors'] and mhealth > 0:
                            interesting.update(_los_nodes(downstream, 0.5 * (mr[0] + mr[2]), 0.5 * (mr[1] + mr[3]), 0.5 * (mz0 + mz1), closed_raw=st['closed_raw']))
                        if (mtgt and mtgt in rel_fire_tnames and mtgt not in st['fired']) or (mktgt and mktgt in rel_kill_tnames and mktgt not in st['killed']) or (mtgt in counter_tnames):
                            interesting.update(_rect_nodes(mr, mz0, mz1, pad_xy=32.0, pad_z_lo=HEAD, pad_z_hi=0.0) & downstream)
                    for midx, mcls, mx, my, mz, mtname, mtgt, mktgt, _msf in a_wmons:
                        if mcls == 'monster_boss' and mtname and mtname not in st['fired']:
                            continue
                        if (mtgt and mtgt in rel_fire_tnames and mtgt not in st['fired']) or (mktgt and mktgt in rel_kill_tnames and mktgt not in st['killed']) or (mtgt in counter_tnames):
                            mnode = _resolve_point_node(mx, my, mz)
                            if mnode is not None and mnode in downstream:
                                interesting.add(mnode)
                            interesting.update(_los_nodes(downstream, mx, my, mz + 32.0, closed_raw=st['closed_raw']))
                    for _tidx, touches in st['touched_destr'].items():
                        for _kt, u_t, _vt in touches:
                            if u_t in downstream:
                                interesting.add(u_t)
                    if interesting:
                        _emit_post_states(
                            st, 'move_oneway', None, sorted(interesting),
                            st['collected'], st['key_spent'], st['fired'], st['killed'],
                            st['csources'], st['creusable'], st['shoot_open'], st['fired_destr_trigs'],
                        )
                    # Also handle non-destructive mid-air triggers hit on a one-way non-tele edge or tele-drop into downstream
                    for tidx, _tcl, trr, tz0, tz1, _ttn, ttgt, tktgt, notouch, thealth, reus, _tsf, _tc, _tl in a_btrigs:
                        if notouch or thealth > 0:
                            continue
                        if tidx in destr_btrigs and _still_destructive(*destr_btrigs[tidx][:2], st['fired'], st['killed']):
                            continue
                        if not ((ttgt and ttgt in rel_fire_tnames and ttgt not in st['fired'])
                                or (tktgt and tktgt in rel_kill_tnames and tktgt not in st['killed'])
                                or (ttgt in counter_tnames)):
                            continue
                        pmn_t = (float(trr[0]) - 16.0, float(trr[1]) - 16.0, float(tz0) - HEAD)
                        pmx_t = (float(trr[2]) + 16.0, float(trr[3]) + 16.0, float(tz1))
                        land_vs = []
                        for u_, vlist_ in st['fwd_nontele'].items():
                            ux_, uy_, uz_ = _pt(u_)
                            for v_ in vlist_:
                                if v_ not in downstream:
                                    continue
                                vx_, vy_, vz_ = _pt(v_)
                                if ((vz_ <= uz_ and (_seg_aabb_intersects((ux_, uy_, uz_), (vx_, vy_, uz_), pmn_t, pmx_t)
                                                     or _seg_aabb_intersects((vx_, vy_, uz_), (vx_, vy_, vz_), pmn_t, pmx_t)))
                                        or (vz_ > uz_ and (_seg_aabb_intersects((ux_, uy_, uz_), (ux_, uy_, vz_), pmn_t, pmx_t)
                                                           or _seg_aabb_intersects((ux_, uy_, vz_), (vx_, vy_, vz_), pmn_t, pmx_t)))):
                                    land_vs.append(v_)
                        for tidx_x, tn_t, sc_set, edst_x, etdrops in a_teles:
                            if (tidx_x not in st['blocked_tele_tidxs'] and etdrops
                                    and edst_x in downstream and (sc_set & r_fwd)
                                    and (not tn_t or tn_t in st['fired'])
                                    and any(_drop_hits_box(ds_, float(trr[0]), float(trr[1]), tz0, float(trr[2]), float(trr[3]), tz1) for ds_ in etdrops)):
                                land_vs.append(edst_x)
                        rpairs_m = []
                        _trigger_fall_nodes(
                            trr, tz0, tz1, r_fwd, st['neigh'], closed_raw=st['closed_raw'],
                            hurt_boxes=st['active_hurt_boxes'], allow_runoff_land=True,
                            runoff_pairs_out=rpairs_m,
                        )
                        for _u_m, v_m in rpairs_m:
                            if v_m not in scc:
                                land_vs.append(v_m)
                        if land_vs:
                            nf = set(st['fired'])
                            nk = set(st['killed'])
                            ncs = {k_: set(v_) for k_, v_ in st['csources'].items()}
                            ncr = set(st['creusable'])
                            _apply_emit(f'trig_{tidx}', ttgt, tktgt, reus, nf, nk, ncs, ncr, allow_destr=False)
                            _emit_post_states(
                                st, 'move_fall_trig', tidx, land_vs,
                                st['collected'], st['key_spent'], nf, nk, ncs, ncr, st['shoot_open'], st['fired_destr_trigs'],
                            )

            # Backward reachability analysis on the state graph
            def_win = {k_ for k_, st_ in states.items() if st_['reached_exit']}
            dq_w = deque(def_win)
            while dq_w:
                u_k = dq_w.popleft()
                for p_k in rev_edges.get(u_k, ()):
                    if p_k not in def_win:
                        def_win.add(p_k)
                        dq_w.append(p_k)

            may_win = set(def_win) | set(truncated) | {k_ for k_ in dq_s}
            dq_m = deque(may_win)
            while dq_m:
                u_k = dq_m.popleft()
                for p_k in rev_edges.get(u_k, ()):
                    if p_k not in may_win:
                        may_win.add(p_k)
                        dq_m.append(p_k)

            s0_k = s0['key']
            exit_unreachable = (s0_k not in may_win)
            wrong_order_doors = []  # [(kkind, gid, door_label)]
            seen_wo = set()
            wrong_pick_keys = []  # [(kkind, key_label)]
            seen_wp = set()
            has_unresolved_key_branch = False
            avoidable_bridge_removals = []  # [(src_label, [bridge_labels])]
            seen_abr = set()
            if s0_k in def_win:
                for src_k, elist in edges.items():
                    if src_k not in def_win:
                        continue
                    destr_by_act = {}
                    for ekind, emeta, dst_k in elist:
                        if ekind == 'key_door':
                            if dst_k not in may_win:
                                gkey, gid = emeta
                                if len(sim['key_door_groups'][gkey]) >= 2 and (gkey, gid) not in seen_wo:
                                    seen_wo.add((gkey, gid))
                                    dlab = door_groups[gid][0][13]
                                    wrong_order_doors.append((gkey, gid, dlab))
                            elif dst_k not in def_win:
                                has_unresolved_key_branch = True
                        elif ekind == 'key_pick':
                            if dst_k not in may_win:
                                if emeta not in seen_wp:
                                    seen_wp.add(emeta)
                                    wrong_pick_keys.append((emeta[0], key_by_iidx[emeta[1]][6]))
                            elif dst_k not in def_win:
                                has_unresolved_key_branch = True
                        elif ekind.startswith('destr_'):
                            destr_by_act.setdefault((ekind, emeta), []).append(dst_k)
                    src_phases = states[src_k]['active_door_phases']
                    for (ekind, emeta), dsts_d in destr_by_act.items():
                        if (ekind, emeta) in seen_abr or not all(d_ not in may_win for d_ in dsts_d):
                            continue
                        gone_m = set()
                        for d_ in dsts_d:
                            for m_g, _ph_g in (src_phases - states[d_]['active_door_phases']):
                                if m_g in removable_doors and m_g in door_by_midx:
                                    gone_m.add(m_g)
                        if not gone_m:
                            continue
                        seen_abr.add((ekind, emeta))
                        if ekind == 'destr_trig' and emeta in btrig_by_idx:
                            s_lab = btrig_by_idx[emeta][13]
                        elif ekind == 'destr_btn' and emeta in button_by_midx:
                            s_lab = button_by_midx[emeta][11]
                        elif ekind == 'destr_key' and emeta in key_by_iidx:
                            s_lab = key_by_iidx[emeta][6]
                        elif ekind == 'destr_item' and emeta in witem_by_iidx:
                            s_lab = witem_by_iidx[emeta][5]
                        elif ekind == 'destr_door' and emeta in door_by_midx:
                            s_lab = door_by_midx[emeta][13]
                        elif ekind == 'destr_mon' and emeta in wmon_by_midx:
                            s_lab = f'{wmon_by_midx[emeta][1]} #{emeta}'
                        else:
                            s_lab = f'{ekind} #{emeta}'
                        blabs_d = [door_by_midx[m_][13] for m_ in sorted(gone_m)]
                        avoidable_bridge_removals.append((s_lab, blabs_d))

            rem_ids = tuple(m_ for m_ in sorted(removed_bridge_mids) if m_ in door_by_midx)
            bridge_labels = [door_by_midx[m_][13] for m_ in rem_ids]
            return dict(
                exit_unreachable=exit_unreachable,
                wrong_order_doors=wrong_order_doors,
                wrong_pick_keys=wrong_pick_keys,
                avoidable_bridge_removals=avoidable_bridge_removals,
                has_removable_bridges=bool(rem_ids),
                removed_bridge_ids=rem_ids,
                bridge_labels=bridge_labels,
                capped=((s0_k not in def_win and s0_k in may_win) or has_unresolved_key_branch),
                searched_keys=has_multi_key,
                truncated=bool(truncated),
            )

        skills_to_test = SP_SKILL_BITS if _has_skill_flags() else (('all', 0),)
        skill_issue_map = {}  # msg -> [skill_names]
        skill_note_map = {}   # msg -> [skill_names]
        skill_sig_cache = {}
        primary_sim = None
        primary_sbit = 0

        for sname, sbit in skills_to_test:
            active_on_s = lambda sf: sbit == 0 or (sf & sbit) == 0
            sig = (
                tuple(k[0] for k in key_items if active_on_s(k[2])),
                tuple(w[0] for w in wired_items if active_on_s(w[1])),
                tuple(m[0] for m in wired_monsters if active_on_s(m[8])),
                tuple(dr[0] for dr in door_defs if active_on_s(dr[10])),
                tuple(b[0] for b in button_defs if active_on_s(b[9])),
                tuple(p[0] for p in plat_defs if active_on_s(p[2])),
                tuple(eg[0] for eg in episode_gate_defs if active_on_s(eg[6])),
                tuple(bg[0] for bg in boss_gate_defs if active_on_s(bg[5])),
                tuple(td[0] for td in tele_defs if active_on_s(td[2])),
                tuple(t[0] for t in brush_triggers if active_on_s(t[11])),
                tuple(r[0] for r in relay_triggers if active_on_s(r[4])),
                tuple(c[0] for c in counter_triggers if active_on_s(c[5])),
                tuple(ex[0] for ex in exit_triggers if active_on_s(ex[4])),
                tuple(h[0] for h in hurt_defs if active_on_s(h[4])),
            )
            if sig in skill_sig_cache:
                sim, msgs, nmsgs = skill_sig_cache[sig]
                if primary_sim is None or sname == 'normal':
                    primary_sim = sim
                    primary_sbit = sbit
                for msg in msgs:
                    skill_issue_map.setdefault(msg, []).append(sname)
                for nmsg in nmsgs:
                    skill_note_map.setdefault(nmsg, []).append(sname)
                continue
            sim = _simulate_sp(sbit)
            if primary_sim is None or sname == 'normal':
                primary_sim = sim
                primary_sbit = sbit
            msgs = []
            nmsgs = []
            exit_ok = bool(sim['a_exits'] and sim['exit_reached'])
            sim_no_key = {}
            def _get_sim_nok(kk):
                if kk not in sim_no_key:
                    sim_no_key[kk] = _simulate_sp(sbit, ignore_keys=(kk,))
                return sim_no_key[kk]
            # Report key consumption deficits (in QuakeC, each unlinked key door consumes 1 key).
            # When the exit is reachable and either <= n_rkeys doors are reachable within budget
            # (extra doors lie strictly behind earlier key doors) or the exit is still reachable
            # without that key color at all (optional choice of closets), the player cannot waste
            # a required key -> report as an optional note rather than a softlock.
            key_deficit_optional = {}
            for kkind, kcls in (('silver', 'item_key1'), ('gold', 'item_key2')):
                n_groups = len(sim['key_door_groups'][kkind])
                n_rkeys = len(sim['collected_keys'][kkind])
                n_opened_k = len(sim['open_key_groups'][kkind])
                if n_groups > 0 and n_rkeys > 0 and n_groups > n_rkeys:
                    opt_k = bool(exit_ok and (n_opened_k <= n_rkeys or _get_sim_nok(kkind)['exit_reached']))
                    key_deficit_optional[kkind] = opt_k
                    if opt_k:
                        nmsgs.append(
                            f'unreachable optional: {n_groups} {kkind}-locked door(s) require {n_groups} {kcls}, '
                            f'but only {n_rkeys} reachable (keys are consumed on use)'
                        )
                    else:
                        msgs.append(
                            f'softlock: {n_groups} {kkind}-locked door(s) require {n_groups} {kcls}, '
                            f'but only {n_rkeys} reachable (keys are consumed on use)'
                        )
            # Report locked doors that never unlocked (note if exit is still reachable, softlock otherwise)
            reported_key_gids = set()
            reported_tname_gids = set()
            for dr in sim['a_doors']:
                midx, mcls, mr, mz0, mz1, key_req, mtname, _mh, start_open, _ys, _msf, _mtgt, _mktgt, mlabel = dr
                if midx in sim['open_doors']:
                    continue
                gid = sim['door_gid_by_midx'].get(midx)
                gkey = sim['group_key_req'].get(gid) if gid is not None else key_req
                gtn = sim['group_tnames'].get(gid) if gid is not None else ({mtname} if mtname else set())
                target_list = nmsgs if exit_ok else msgs
                pfx = 'unreachable optional: ' if exit_ok else 'softlock: '
                if gkey is not None:
                    if gid in reported_key_gids:
                        continue
                    reported_key_gids.add(gid)
                    has_key_ent = any(k[1] == gkey for k in sim['a_keys'])
                    n_rkeys = len(sim['collected_keys'][gkey])
                    n_groups = len(sim['key_door_groups'][gkey])
                    kcls = 'item_key1' if gkey == 'silver' else 'item_key2'
                    if not has_key_ent:
                        target_list.append(f'{pfx}{gkey}-locked {mlabel} cannot be opened (no {kcls} active)')
                    elif n_rkeys > 0 and n_groups > n_rkeys:
                        if key_deficit_optional.get(gkey, False):
                            nmsgs.append(
                                f'unreachable optional: {gkey}-locked {mlabel} cannot be opened '
                                f'(all {n_rkeys} reachable {kcls} consumed by earlier door(s))'
                            )
                        else:
                            msgs.append(
                                f'softlock: {gkey}-locked {mlabel} cannot be opened '
                                f'(all {n_rkeys} reachable {kcls} consumed by earlier door(s))'
                            )
                    else:
                        target_list.append(f'{pfx}{gkey}-locked {mlabel} cannot be opened ({kcls} unreachable without opening it)')
                elif gtn:
                    if gid in reported_tname_gids:
                        continue
                    reported_tname_gids.add(gid)
                    tn_show = mtname or sorted(gtn)[0]
                    target_list.append(f"{pfx}targeted {mlabel} (targetname={tn_show!r}) never unlocked from player_start")
            # Report targeted plats that never unlocked
            for pidx, ptname, _psf, psrc, pdst, plabel in sim['a_plats']:
                if ptname and ptname not in sim['fired_targets']:
                    if exit_ok:
                        nmsgs.append(f"unreachable optional: targeted {plabel} (targetname={ptname!r}) never triggered from player_start")
                    else:
                        msgs.append(f"softlock: targeted {plabel} (targetname={ptname!r}) never triggered from player_start")
            # Report trigger_counters that received partial activations (< count)
            for tidx, ttname, ttgt, _tktgt, cnt, _tsf, tlabel in sim['a_counters']:
                if not ttname:
                    continue
                got = len(sim['target_sources'].get(ttname, ()))
                if not sim['target_reusable'].get(ttname) and got < cnt:
                    if exit_ok:
                        nmsgs.append(
                            f"unreachable optional: {tlabel} (targetname={ttname!r}) only receives {got}/{cnt} reachable activation(s)"
                        )
                    else:
                        msgs.append(
                            f"softlock: {tlabel} (targetname={ttname!r}) only receives {got}/{cnt} reachable activation(s)"
                        )
            if sim.get('start_hurt_hit') is not None:
                ht_s, hdmg_s = sim['start_hurt_hit']
                msgs.append(f'player_start is in/drops into lethal trigger_hurt #{ht_s} (dmg={hdmg_s:g})')
            if (rejected_teles or sim.get('blocked_tele_tidxs')) and sp_start_node is not None:
                _dyn_hurt_teles = [
                    (tidx_d, tn_d, sf_d, tbox_d, sc_d, torig_d, 'hurt', None)
                    for tidx_d, tn_d, sf_d, tbox_d, sc_d, _dst_d, _ddrop_d, torig_d in tele_defs
                    if tidx_d in sim.get('blocked_tele_tidxs', ())
                ]
                for tidx_t, tn_t, sf_t, box_t, sc_t, orig_t, fk_t, fdmg_t in list(rejected_teles) + _dyn_hurt_teles:
                    if not active_on_s(sf_t) or (sf_t & 1792) == 1792:
                        continue
                    if tn_t and tn_t not in sim['fired_targets']:
                        continue
                    tbox_r = (box_t[0], box_t[1], box_t[3], box_t[4])
                    trig_hit = any(c_ in sim['reach'] for c_ in sc_t)
                    if not trig_hit and sim['eff_drops'] and any(_drop_hits_box(ds_, *box_t) for ds_ in sim['eff_drops']):
                        trig_hit = True
                    if not trig_hit and sim['a_teles']:
                        for tidx_o, tn_o, sc_o, _edst, etdrops in sim['a_teles']:
                            if (tidx_o not in sim.get('blocked_tele_tidxs', ()) and etdrops
                                    and (not tn_o or tn_o in sim['fired_targets'])
                                    and any(_drop_hits_box(ds_, *box_t) for ds_ in etdrops)
                                    and (sc_o & sim['reach'].keys())):
                                trig_hit = True
                                break
                    if not trig_hit and sim['reach']:
                        if _trigger_fall_nodes(
                            tbox_r, box_t[2], box_t[5], sim['reach'], sim['neigh'],
                            closed_raw=sim['closed_raw'], plat_rides=sim['plat_rides'],
                            allow_open_pit=False, hurt_boxes=sim['active_hurt_boxes'],
                        ):
                            trig_hit = True
                    if trig_hit:
                        pt_t = f'({orig_t[0]:g}, {orig_t[1]:g}, {orig_t[2]:g})'
                        if fk_t == 'hurt':
                            dmg_s = f', dmg={fdmg_t:g}' if fdmg_t is not None else ''
                            reason_t = f'in/drops into lethal trigger_hurt{dmg_s}'
                        else:
                            reason_t = 'in/drops into lava/slime'
                        nmsgs.append(
                            f'teleporter #{tidx_t}: destination at {pt_t} has no walkable floor ({reason_t})'
                        )
            for ht_, hb_, hdmg_, htn_, _hsf, hleth_, _hl in sim['a_hurts']:
                if hleth_ or (htn_ and htn_ in sim['killed_targets']):
                    continue
                hrect_ = (hb_[0], hb_[1], hb_[3], hb_[4])
                hzpad_ = SP_TRIGGER_HURT_Z_PAD + 1e-3
                hcells_ = _rect_nodes(hrect_, hb_[2], hb_[5], pad_xy=15.5, pad_z_lo=HEAD + hzpad_, pad_z_hi=hzpad_)
                h_hit = bool(hcells_ & sim['reach'].keys())
                hb_zpad_ = (hb_[0], hb_[1], hb_[2] - hzpad_, hb_[3], hb_[4], hb_[5] + hzpad_)
                if not h_hit and sim['eff_drops'] and any(_drop_hits_box(ds_, *hb_zpad_) for ds_ in sim['eff_drops']):
                    h_hit = True
                if not h_hit and sim['a_teles']:
                    for tidx_o, tn_o, sc_o, _edst, etdrops in sim['a_teles']:
                        if (tidx_o not in sim.get('blocked_tele_tidxs', ()) and etdrops
                                and (not tn_o or tn_o in sim['fired_targets'])
                                and any(_drop_hits_box(ds_, *hb_zpad_) for ds_ in etdrops)
                                and (sc_o & sim['reach'].keys())):
                            h_hit = True
                            break
                if not h_hit and sim['reach']:
                    if _trigger_fall_nodes(
                        hrect_, hb_[2] - hzpad_, hb_[5] + hzpad_, sim['reach'], sim['neigh'],
                        closed_raw=sim['closed_raw'], plat_rides=sim['plat_rides'],
                        allow_open_pit=False, hurt_boxes=sim['active_hurt_boxes'],
                    ):
                        h_hit = True
                if h_hit:
                    nmsgs.append(f'trigger_hurt #{ht_} (dmg={hdmg_:g}): non-lethal damage volume on reachable path')
            if sim['a_exits'] and sp_start_node is not None and not sim['exit_reached']:
                if sim['a_bgates']:
                    msgs.append('exit trigger_changelevel is unreachable from player_start (func_bossgate is solid at serverflags=0)')
                else:
                    msgs.append('exit trigger_changelevel is unreachable from player_start')
            # Bounded event-order / state search for multi-key wrong-order stranding (CDEFG-119)
            # and return-trip stranding after irreversible one-way bridge removal (CDEFG-121).
            order_exit_stranded = False
            if sim['a_exits'] and sim['exit_reached'] and sp_start_node is not None:
                order_res = _sp_order_search(sim, sbit)
                if order_res is not None:
                    if order_res['exit_unreachable']:
                        order_exit_stranded = True
                        rem_mids = order_res['removed_bridge_ids']
                        causal_labels = []
                        if rem_mids:
                            cf_all = _sp_order_search(sim, sbit, preserve_bridge_floors=rem_mids)
                            if cf_all is not None and not cf_all['exit_unreachable']:
                                if len(rem_mids) == 1:
                                    causal_labels = list(order_res['bridge_labels'])
                                elif len(rem_mids) <= 4:
                                    for m_cf, lab_cf in zip(rem_mids, order_res['bridge_labels']):
                                        cf_one = _sp_order_search(sim, sbit, preserve_bridge_floors=(m_cf,))
                                        if cf_one is not None and not cf_one['exit_unreachable']:
                                            causal_labels.append(lab_cf)
                                    if not causal_labels:
                                        causal_labels = list(order_res['bridge_labels'])
                                else:
                                    causal_labels = list(order_res['bridge_labels'])
                        if causal_labels:
                            bdesc = ', '.join(causal_labels[:3])
                            msgs.append(
                                f'softlock: return-trip stranding after one-way bridge removal ({bdesc}): '
                                f'exit trigger_changelevel is unreachable once bridge is removed'
                            )
                        else:
                            msgs.append(
                                'softlock: ordered progression stranding: '
                                'exit trigger_changelevel is unreachable under valid key/transition order'
                            )
                    else:
                        if not order_res['capped'] and not order_res.get('truncated') and order_res.get('searched_keys'):
                            wo_cols = {g_ for g_, _gi, _dl in order_res['wrong_order_doors']} | {g_ for g_, _kl in order_res['wrong_pick_keys']}
                            for kk_d in ('silver', 'gold'):
                                if kk_d in wo_cols or key_deficit_optional.get(kk_d, True):
                                    continue
                                for i_m, m_ in enumerate(msgs):
                                    if m_.startswith('softlock: ') and 'consumed' in m_ and (f'{kk_d}-locked' in m_):
                                        nmsgs.append('unreachable optional: ' + m_[len('softlock: '):])
                                        msgs[i_m] = None
                                msgs[:] = [m_ for m_ in msgs if m_ is not None]
                        for gkey_w, _gid_w, dlab_w in order_res['wrong_order_doors']:
                            if len(sim['collected_keys'][gkey_w]) >= 2 or key_deficit_optional.get(gkey_w, True):
                                msgs.append(
                                    f'softlock: wrong-order {gkey_w}-key stranding: '
                                    f'opening {dlab_w} consumes a {gkey_w} key needed to reach trigger_changelevel'
                                )
                        for gkey_p, klab_p in order_res['wrong_pick_keys']:
                            msgs.append(
                                f'softlock: wrong-order {gkey_p}-key stranding: '
                                f'picking up {klab_p} first leaves the {gkey_p} key needed to reach '
                                f'trigger_changelevel on the floor (one key per color)'
                            )
                        for src_lab_a, blabs_a in order_res.get('avoidable_bridge_removals', ()):
                            bdesc_a = ', '.join(blabs_a[:3])
                            nmsgs.append(
                                f'avoidable bridge removal: triggering {src_lab_a} removes {bdesc_a} '
                                f'and strands exit trigger_changelevel'
                            )
                    if order_res['capped']:
                        nmsgs.append('order search state cap reached before exhausting all key/bridge transitions')
            # Pre-objective one-way drop softlock check: if a key, button, or trigger is required
            # for the exit, verify no live-progression node reachable before activating it drops
            # into an area with no path back to that objective (excluding dead pits already
            # flagged by TRAPS that cannot reach the exit even after activating everything).
            if sim['a_exits'] and sim['exit_reached'] and not order_exit_stranded and sp_start_node is not None:
                radj_full = {}
                for n_ in sim['reach']:
                    for m_ in sim['neigh'](n_, sp_step):
                        if m_ in sim['reach']:
                            radj_full.setdefault(m_, []).append(n_)
                live_full = set(sim['exit_reached'])
                dq_lf = deque(live_full)
                while dq_lf:
                    u_ = dq_lf.popleft()
                    for prev_ in radj_full.get(u_, ()):
                        if prev_ not in live_full:
                            live_full.add(prev_)
                            dq_lf.append(prev_)

                def _check_drop_bypass(sim_wo, goal_cells, obj_desc, shoot_pt=None, touch_box=None):
                    goals = set(goal_cells)
                    if shoot_pt is not None and not goals:
                        # If shootable-only, seed goals from reachable nodes with clear LOS
                        tx_, ty_, tz_ = shoot_pt
                        for ri_, rj_, rz_ in sim_wo['reach']:
                            rx_, ry_ = XMIN + ri_ * C + C / 2.0, YMIN + rj_ * C + C / 2.0
                            if (rx_ - tx_) ** 2 + (ry_ - ty_) ** 2 + (rz_ + 46.0 - tz_) ** 2 <= 2048.0 * 2048.0:
                                if (not sim_wo['closed_raw'] or not any(
                                        _seg_aabb_intersects((rx_, ry_, rz_ + 46.0), (tx_, ty_, tz_), bmin, bmax)
                                        for bmin, bmax in sim_wo['closed_raw'])):
                                    if _los_clear(rx_, ry_, rz_ + 46.0, tx_, ty_, tz_):
                                        goals.add((ri_, rj_, rz_))
                    if not goals:
                        return
                    radj_wo = {}
                    for n_ in sim_wo['reach']:
                        for m_ in sim_wo['neigh'](n_, sp_step):
                            if m_ in sim_wo['reach']:
                                radj_wo.setdefault(m_, []).append(n_)
                    can_reach = set(goals)
                    dq_k = deque(goals)
                    while dq_k:
                        u_ = dq_k.popleft()
                        for prev_ in radj_wo.get(u_, ()):
                            if prev_ not in can_reach:
                                can_reach.add(prev_)
                                dq_k.append(prev_)
                    stranded = [n_ for n_ in sim_wo['reach'] if n_ in live_full and n_ not in can_reach]
                    if stranded and shoot_pt is not None:
                        tx_, ty_, tz_ = shoot_pt
                        if _los_from_reach(set(stranded), tx_, ty_, tz_, closed_raw=sim_wo['closed_raw']):
                            # Expand can_reach from any stranded node that can shoot the objective
                            extra = []
                            for n_ in stranded:
                                rx_, ry_ = XMIN + n_[0] * C + C / 2.0, YMIN + n_[1] * C + C / 2.0
                                if (rx_ - tx_) ** 2 + (ry_ - ty_) ** 2 + (n_[2] + 46.0 - tz_) ** 2 <= 2048.0 * 2048.0:
                                    if (not sim_wo['closed_raw'] or not any(
                                            _seg_aabb_intersects((rx_, ry_, n_[2] + 46.0), (tx_, ty_, tz_), bmin, bmax)
                                            for bmin, bmax in sim_wo['closed_raw'])):
                                        if _los_clear(rx_, ry_, n_[2] + 46.0, tx_, ty_, tz_):
                                            extra.append(n_)
                            if extra:
                                for n_ in extra:
                                    if n_ not in can_reach:
                                        can_reach.add(n_)
                                        dq_k.append(n_)
                                while dq_k:
                                    u_ = dq_k.popleft()
                                    for prev_ in radj_wo.get(u_, ()):
                                        if prev_ not in can_reach:
                                            can_reach.add(prev_)
                                            dq_k.append(prev_)
                                stranded = [n_ for n_ in sim_wo['reach'] if n_ in live_full and n_ not in can_reach]
                    if stranded and touch_box is not None:
                        # Only nodes reachable from player_start WITHOUT touching the trigger can be
                        # stranded by skipping it (unavoidable full-corridor / drop-shaft triggers pass).
                        seen_ = _reach_without_touching(
                            [touch_box], sim_wo['neigh'], sim_wo['fired_targets'],
                            start_n=sim_wo['sim_start'], start_drop=sim_wo['eff_drops'],
                            tele_drop_edges=sim_wo.get('tele_drop_edges'),
                        )
                        stranded = [n_ for n_ in stranded if n_ in seen_]
                    if stranded:
                        xs_ = [XMIN + n_[0] * C for n_ in stranded]
                        ys_ = [YMIN + n_[1] * C for n_ in stranded]
                        zs_ = sorted({n_[2] for n_ in stranded})
                        msgs.append(
                            f'softlock: one-way drop bypasses required {obj_desc} '
                            f'(floor z={zs_[0]}..{zs_[-1]}, x {min(xs_)}..{max(xs_) + C}, y {min(ys_)}..{max(ys_) + C})'
                        )

                for kkind in ('silver', 'gold'):
                    if kkind not in sim['unlocked_keys']:
                        continue
                    sim_nok = _get_sim_nok(kkind)
                    if sim_nok['exit_reached']:
                        continue  # key is optional for reaching exit
                    key_cells_nok = set()
                    for k in sim_nok['a_keys']:
                        if k[1] == kkind:
                            key_cells_nok.update(k[3] & sim_nok['reach'].keys())
                    _check_drop_bypass(sim_nok, key_cells_nok, f'{kkind} key')

                gating_targets = set()
                for dr_ in sim['a_doors']:
                    if dr_[6]:
                        gating_targets.add(dr_[6])
                for p_ in sim['a_plats']:
                    if p_[1]:
                        gating_targets.add(p_[1])
                for _c, g_list in gated_tele_map.items():
                    for _dst, tn_ in g_list:
                        if tn_:
                            gating_targets.add(tn_)
                for _ht, _hb, _hdmg, htn_, _hsf, hleth_, _hl in sim['a_hurts']:
                    if hleth_ and htn_:
                        gating_targets.add(htn_)
                rev_tlink = {}
                for _id, _r, _z0, _z1, tn_, tg_, kt_, *_ in sim['a_buttons']:
                    if tn_:
                        if tg_:
                            rev_tlink.setdefault(tg_, set()).add(tn_)
                        if kt_:
                            rev_tlink.setdefault(kt_, set()).add(tn_)
                for _id, _cl, _r, _z0, _z1, tn_, tg_, kt_, *_ in sim['a_btrigs']:
                    if tn_:
                        if tg_:
                            rev_tlink.setdefault(tg_, set()).add(tn_)
                        if kt_:
                            rev_tlink.setdefault(kt_, set()).add(tn_)
                for _id, tn_, tg_, kt_, _sf, _lb in relay_triggers:
                    if tn_:
                        if tg_:
                            rev_tlink.setdefault(tg_, set()).add(tn_)
                        if kt_:
                            rev_tlink.setdefault(kt_, set()).add(tn_)
                for _id, tn_, tg_, kt_, _cnt, _sf, _lb in sim['a_counters']:
                    if tn_:
                        if tg_:
                            rev_tlink.setdefault(tg_, set()).add(tn_)
                        if kt_:
                            rev_tlink.setdefault(kt_, set()).add(tn_)
                dq_gt = deque(gating_targets)
                while dq_gt:
                    gt_cur = dq_gt.popleft()
                    for prev_tn in rev_tlink.get(gt_cur, ()):
                        if prev_tn not in gating_targets:
                            gating_targets.add(prev_tn)
                            dq_gt.append(prev_tn)

                for midx, mr, mz0, mz1, mtname, mtgt, mktgt, mhealth, _mwait, _msf, stance, mlabel in sim['a_buttons']:
                    if midx not in sim['player_activated_buttons']:
                        continue
                    if mtgt not in gating_targets and mktgt not in gating_targets:
                        continue
                    sim_nob = _simulate_sp(sbit, ignore_sources=(f'btn_{midx}',))
                    if sim_nob['exit_reached']:
                        continue
                    bcx_, bcy_, bcz_ = 0.5 * (mr[0] + mr[2]), 0.5 * (mr[1] + mr[3]), 0.5 * (mz0 + mz1)
                    btn_cells = _button_touch_cells(mr, mz0, mz1, stance, sim_nob['reach'], closed_raw=sim_nob['closed_raw'])
                    _check_drop_bypass(
                        sim_nob, btn_cells, mlabel,
                        shoot_pt=(bcx_, bcy_, bcz_) if mhealth > 0 else None,
                    )

                for tidx, tcls, trr, tz0, tz1, ttname, ttgt, tktgt, notouch, thealth, _reus, _tsf, tcells, tlabel in sim['a_btrigs']:
                    if tidx not in sim['player_activated_triggers']:
                        continue
                    if ttgt not in gating_targets and tktgt not in gating_targets:
                        continue
                    sim_not = _simulate_sp(sbit, ignore_sources=(f'trig_{tidx}',))
                    if sim_not['exit_reached']:
                        continue
                    tcx_, tcy_, tcz_ = 0.5 * (trr[0] + trr[2]), 0.5 * (trr[1] + trr[3]), 0.5 * (tz0 + tz1)
                    trig_cells = (tcells & sim_not['reach'].keys())
                    if not trig_cells and sim_not['eff_drops'] and sim_not['sim_start'] is not None and any(_drop_hits_box(ds_, float(trr[0]), float(trr[1]), tz0, float(trr[2]), float(trr[3]), tz1) for ds_ in sim_not['eff_drops']):
                        trig_cells = {sim_not['sim_start']}
                    if not trig_cells and sim_not.get('a_teles'):
                        for tidx_t, tn_t, sc_set, _edst, etdrops in sim_not['a_teles']:
                            if (tidx_t not in sim_not.get('blocked_tele_tidxs', ()) and etdrops
                                    and (not tn_t or tn_t in sim_not['fired_targets'])
                                    and any(_drop_hits_box(ds_, float(trr[0]), float(trr[1]), tz0, float(trr[2]), float(trr[3]), tz1) for ds_ in etdrops)):
                                trig_cells = trig_cells | (sc_set & sim_not['reach'].keys())
                    if not trig_cells:
                        trig_cells = _trigger_fall_nodes(
                            trr, tz0, tz1, sim_not['reach'], sim_not['neigh'], closed_raw=sim_not['closed_raw'],
                            plat_rides=[
                                (p_[3], *plat_ride_geo[p_[0]])
                                for p_ in sim_not['a_plats']
                                if (not p_[1] or p_[1] in sim_not['fired_targets']) and p_[3] and p_[0] in plat_ride_geo
                            ],
                            hurt_boxes=sim_not['active_hurt_boxes'],
                            allow_runoff_land=True,
                            runoff_live_nodes=live_full,
                        )
                    _check_drop_bypass(
                        sim_not, trig_cells, tlabel,
                        shoot_pt=(tcx_, tcy_, tcz_) if thealth > 0 else None,
                        touch_box=((float(trr[0]), float(trr[1]), tz0), (float(trr[2]), float(trr[3]), tz1)) if thealth <= 0 else None,
                    )

            # Lock-and-key / locked-door bypass detection: seal each Silver/Gold/target-locked
            # func_door group (allowing earlier/other locks to open normally) and flag when both
            # opposite sides of the locked door — or a trigger_changelevel behind it — remain
            # reachable without unlocking it. Opt out via --allow-lock-bypass or per-door allow_bypass=True.
            if not allow_lock_bypass and sp_start_node is not None and sim['reach']:
                sealed_sim_cache = {}
                upper_reach_cache = {}

                def _get_sealed_sim(seal_mids_k):
                    if seal_mids_k not in sealed_sim_cache:
                        if not (seal_mids_k & sim['open_doors']):
                            sealed_sim_cache[seal_mids_k] = sim
                        else:
                            if _lock_bypass_stats is not None:
                                _lock_bypass_stats['exact_sims'] = _lock_bypass_stats.get('exact_sims', 0) + 1
                            sealed_sim_cache[seal_mids_k] = _simulate_sp(
                                sbit, seal_doors=seal_mids_k,
                            )
                    return sealed_sim_cache[seal_mids_k]

                def _get_upper_reach(seal_mids_k):
                    """Fast monotone upper bound on reachability with seal_mids_k closed."""
                    if seal_mids_k not in upper_reach_cache:
                        seal_gids_ = {sim['door_gid_by_midx'][m_id] for m_id in seal_mids_k}
                        seal_boxes_ = [
                            b_ for sg_ in seal_gids_
                            for b_ in (sim['group_block_boxes'].get(sg_) or ())
                        ]
                        neigh_u_ = _sp_neigh_fn(
                            list(sim['closed_boxes']) + seal_boxes_,
                            sim['fired_targets'], sim['a_plats'],
                            sim['active_door_nodes'], sim['active_lift_adj'],
                            active_uncond_teles=sim['a_uncond_teles'],
                            active_gated_teles=sim['a_gated_teles'],
                            hurt_boxes=sim['active_hurt_boxes'],
                            blocked_tele_pairs=sim['blocked_tele_pairs'],
                        )
                        r_u_ = (
                            _bfs_multi([sim['sim_start']], neigh_u_, step=sp_step, valid_nodes=all_sp_nodes)
                            if (sim['sim_start'] is not None and not neigh_u_.node_blocked(sim['sim_start']))
                            else {}
                        )
                        upper_reach_cache[seal_mids_k] = (r_u_, neigh_u_)
                    return upper_reach_cache[seal_mids_k]

                def _door_portal_sides(members_, bboxes_, gbounds_):
                    gx0, gy0, gz0, gx1, gy1, gz1 = gbounds_
                    bset_ = set(bboxes_)
                    if all(m_[0] in sim['open_doors'] for m_ in members_):
                        probe_closed = sim['closed_boxes']
                        probe_neigh = sim['neigh']
                    else:
                        probe_closed = [b_ for b_ in sim['closed_boxes'] if b_ not in bset_]
                        probe_neigh = _sp_neigh_fn(
                            probe_closed, sim['fired_targets'], sim['a_plats'],
                            sim['active_door_nodes'], sim['active_lift_adj'],
                            active_uncond_teles=sim['a_uncond_teles'],
                            active_gated_teles=sim['a_gated_teles'],
                            hurt_boxes=sim['active_hurt_boxes'],
                            blocked_tele_pairs=sim['blocked_tele_pairs'],
                        )

                    def _in_b(n_):
                        cx_ = XMIN + n_[0] * C + C / 2.0
                        cy_ = YMIN + n_[1] * C + C / 2.0
                        fz_ = float(n_[2])
                        return any(
                            b0[0] < cx_ < b1[0] and b0[1] < cy_ < b1[1] and b0[2] < fz_ < b1[2]
                            for b0, b1 in bboxes_
                        )

                    def _seg_in_boxes(u_, v_, box_list_):
                        if not box_list_:
                            return False
                        p0 = (XMIN + u_[0] * C + C / 2.0, YMIN + u_[1] * C + C / 2.0, float(u_[2]))
                        p1 = (XMIN + v_[0] * C + C / 2.0, YMIN + v_[1] * C + C / 2.0, float(v_[2]))
                        z_hi = p0[2] if p0[2] >= p1[2] else p1[2]
                        p0h = (p0[0], p0[1], z_hi)
                        p1h = (p1[0], p1[1], z_hi)
                        for b0, b1 in box_list_:
                            if p1[2] > p0[2] and _seg_aabb_intersects(p0, p0h, b0, b1):
                                return True
                            if _seg_aabb_intersects(p0h, p1h, b0, b1):
                                return True
                            if p1[2] < p0[2] and _seg_aabb_intersects(p1h, p1, b0, b1):
                                return True
                        return False

                    def _phys_neighbors(u_):
                        for m_ in _neighbours_walk(u_, sp_step, gravity=(sp_gravity if sp_custom_g else None)):
                            if not probe_neigh.node_blocked(m_) and not _seg_in_boxes(u_, m_, probe_closed):
                                yield m_
                        for m_ in _neighbours_swim(u_):
                            if not probe_neigh.node_blocked(m_) and not _seg_in_boxes(u_, m_, probe_closed):
                                yield m_
                        for m_ in door_adj.get(u_, ()):
                            if not probe_neigh.node_blocked(m_) and not _seg_in_boxes(u_, m_, probe_closed):
                                yield m_

                    pad_xy = max(48.0, sp_max_gap)
                    i0 = max(0, int(math.floor((gx0 - pad_xy - XMIN) / C)))
                    i1 = min(NX, int(math.ceil((gx1 + pad_xy - XMIN) / C)))
                    j0 = max(0, int(math.floor((gy0 - pad_xy - YMIN) / C)))
                    j1 = min(NY, int(math.ceil((gy1 + pad_xy - YMIN) / C)))
                    door_blocked = set()
                    local_unblocked = []
                    for ci_ in range(i0, i1):
                        for cj_ in range(j0, j1):
                            for fz_i in sp_nodes_by_col.get((ci_, cj_), ()):
                                n_ = (ci_, cj_, fz_i)
                                if probe_neigh.node_blocked(n_):
                                    continue
                                if _in_b(n_):
                                    door_blocked.add(n_)
                                else:
                                    local_unblocked.append(n_)

                    boundary = set()
                    for u_ in door_blocked:
                        for v_ in _phys_neighbors(u_):
                            if v_ not in door_blocked:
                                boundary.add(v_)
                    for u_ in local_unblocked:
                        cx_ = XMIN + u_[0] * C + C / 2.0
                        cy_ = YMIN + u_[1] * C + C / 2.0
                        if not (gx0 <= cx_ <= gx1 or gy0 <= cy_ <= gy1):
                            continue
                        for v_ in _phys_neighbors(u_):
                            if v_ in door_blocked:
                                boundary.add(u_)
                            elif _seg_in_boxes(u_, v_, bboxes_):
                                boundary.add(u_)
                                boundary.add(v_)

                    sides = {'x-': set(), 'x+': set(), 'y-': set(), 'y+': set(), 'z-': set(), 'z+': set()}
                    for n_ in boundary:
                        cx_ = XMIN + n_[0] * C + C / 2.0
                        cy_ = YMIN + n_[1] * C + C / 2.0
                        fz_ = float(n_[2])
                        if gy0 <= cy_ <= gy1:
                            if cx_ <= gx0:
                                sides['x-'].add(n_)
                            elif cx_ >= gx1:
                                sides['x+'].add(n_)
                        if gx0 <= cx_ <= gx1:
                            if cy_ <= gy0:
                                sides['y-'].add(n_)
                            elif cy_ >= gy1:
                                sides['y+'].add(n_)
                        if gx0 <= cx_ <= gx1 and gy0 <= cy_ <= gy1:
                            if fz_ < gz0:
                                sides['z-'].add(n_)
                            elif fz_ >= gz1:
                                sides['z+'].add(n_)
                    return [
                        (sides[a_], sides[b_])
                        for a_, b_ in (('x-', 'x+'), ('y-', 'y+'), ('z-', 'z+'))
                        if sides[a_] and sides[b_]
                    ]

                for gid, members in sim['door_groups'].items():
                    if any(m_[1] != 'func_door' or m_[8] for m_ in members):
                        continue
                    if any(movers_in[m_[0]].get('allow_bypass') for m_ in members):
                        continue
                    gkey = sim['group_key_req'].get(gid)
                    gtn = sim['group_tnames'].get(gid) or set()
                    if gkey is None and not gtn:
                        continue
                    gx0 = min(float(m_[2][0]) for m_ in members)
                    gy0 = min(float(m_[2][1]) for m_ in members)
                    gz0 = min(float(m_[3]) for m_ in members)
                    gx1 = max(float(m_[2][2]) for m_ in members)
                    gy1 = max(float(m_[2][3]) for m_ in members)
                    gz1 = max(float(m_[4]) for m_ in members)
                    # Skip horizontal bridge/floor slabs walked on at their initial position
                    if gkey is None and 2.0 * (gz1 - gz0) <= min(gx1 - gx0, gy1 - gy0):
                        m_ids = {m_[0] for m_ in members}
                        if any((m_id, 'init') in sim['reached_door_phases'] for m_id in m_ids):
                            continue
                    bboxes = sim['group_block_boxes'].get(gid) or []
                    if not bboxes:
                        continue
                    opp_pairs = _door_portal_sides(members, bboxes, (gx0, gy0, gz0, gx1, gy1, gz1))
                    if not opp_pairs:
                        continue
                    if gtn:
                        seal_mids = frozenset(
                            dr_[0] for dr_ in sim['a_doors']
                            if (sim['group_tnames'].get(sim['door_gid_by_midx'][dr_[0]]) or set()) & gtn
                        )
                    else:
                        seal_mids = frozenset(m_[0] for m_ in members)
                    # Monotone fast-path: when sim is monotone, sealing seal_mids on sim's final
                    # movement graph gives an exact reachability superset of _simulate_sp(..., seal_doors).
                    # If one BFS already proves neither both_sides nor exit_bypass can hold, skip the full sim.
                    if _lock_bypass_fast_path and sim.get('sim_monotone') and (seal_mids & sim['open_doors']):
                        r_u, neigh_u = _get_upper_reach(seal_mids)
                        both_u = any((neg_s & r_u.keys()) and (pos_s & r_u.keys()) for neg_s, pos_s in opp_pairs)
                        if not both_u:
                            ex_u = bool(r_u.keys() & sim['exit_reached'])
                            if not ex_u and sim['a_exits'] and r_u:
                                for _tidx, _trr, _tz0, _tz1, _tsf, tcells, _tlab in sim['a_exits']:
                                    if tcells & r_u.keys():
                                        ex_u = True
                                        break
                                    if _trigger_fall_nodes(
                                        _trr, _tz0, _tz1, r_u, neigh_u,
                                        closed_raw=sim['closed_raw'], plat_rides=sim['plat_rides'],
                                        allow_open_pit=True, hurt_boxes=sim['active_hurt_boxes'],
                                    ):
                                        ex_u = True
                                        break
                            if not ex_u:
                                if _lock_bypass_stats is not None:
                                    _lock_bypass_stats['skip_ex'] = _lock_bypass_stats.get('skip_ex', 0) + 1
                                continue
                            has_other_same_k = bool(
                                gkey is not None and (sim['open_key_groups'].get(gkey, set()) - {gid})
                            )
                            if not has_other_same_k:
                                back_u = set()
                                for neg_s, pos_s in opp_pairs:
                                    in_neg_u = bool(neg_s & r_u.keys())
                                    in_pos_u = bool(pos_s & r_u.keys())
                                    if in_neg_u and not in_pos_u:
                                        back_u.update(pos_s)
                                    elif in_pos_u and not in_neg_u:
                                        back_u.update(neg_s)
                                back_u = [n_ for n_ in back_u if not neigh_u.node_blocked(n_)]
                                if not back_u:
                                    if _lock_bypass_stats is not None:
                                        _lock_bypass_stats['skip_back'] = _lock_bypass_stats.get('skip_back', 0) + 1
                                    continue
                                if len(seal_mids) == len(members):
                                    neigh_bk_u = neigh_u
                                else:
                                    neigh_bk_u = _sp_neigh_fn(
                                        list(sim['closed_boxes']) + list(bboxes),
                                        sim['fired_targets'], sim['a_plats'],
                                        sim['active_door_nodes'], sim['active_lift_adj'],
                                        active_uncond_teles=sim['a_uncond_teles'],
                                        active_gated_teles=sim['a_gated_teles'],
                                        hurt_boxes=sim['active_hurt_boxes'],
                                        blocked_tele_pairs=sim['blocked_tele_pairs'],
                                    )
                                r_bk_u = _bfs_multi(back_u, neigh_bk_u, step=sp_step, valid_nodes=all_sp_nodes)
                                bk_ex_u = bool(r_bk_u.keys() & sim['exit_reached'])
                                if not bk_ex_u:
                                    closed_raw_bk_u = list(sim['closed_raw']) + [
                                        ((float(m_[2][0]), float(m_[2][1]), float(m_[3])),
                                         (float(m_[2][2]), float(m_[2][3]), float(m_[4])))
                                        for m_ in members
                                    ]
                                    for _tidx, _trr, _tz0, _tz1, _tsf, tcells, _tlab in sim['a_exits']:
                                        if tcells & r_bk_u.keys():
                                            bk_ex_u = True
                                            break
                                        if _trigger_fall_nodes(
                                            _trr, _tz0, _tz1, r_bk_u, neigh_bk_u,
                                            closed_raw=closed_raw_bk_u, plat_rides=sim['plat_rides'],
                                            allow_open_pit=True, hurt_boxes=sim['active_hurt_boxes'],
                                        ):
                                            bk_ex_u = True
                                            break
                                if not bk_ex_u:
                                    if _lock_bypass_stats is not None:
                                        _lock_bypass_stats['skip_bk_ex'] = _lock_bypass_stats.get('skip_bk_ex', 0) + 1
                                    continue
                    sim_s = _get_sealed_sim(seal_mids)
                    r_s = sim_s['reach']
                    if not r_s:
                        continue
                    other_same_key_gids = (
                        (sim_s['open_key_groups'].get(gkey, set()) - {gid})
                        if gkey is not None else set()
                    )
                    neigh_no_other_key = None
                    if other_same_key_gids:
                        extra_k_boxes = [
                            b_ for og_ in other_same_key_gids
                            for b_ in (sim_s['group_block_boxes'].get(og_) or ())
                        ]
                        if extra_k_boxes:
                            neigh_no_other_key = _sp_neigh_fn(
                                list(sim_s['closed_boxes']) + extra_k_boxes,
                                sim_s['fired_targets'], sim_s['a_plats'],
                                sim_s['active_door_nodes'], sim_s['active_lift_adj'],
                                active_uncond_teles=sim_s['a_uncond_teles'],
                                active_gated_teles=sim_s['a_gated_teles'],
                                hurt_boxes=sim_s['active_hurt_boxes'],
                                blocked_tele_pairs=sim_s['blocked_tele_pairs'],
                            )
                    both_sides = False
                    for neg_s, pos_s in opp_pairs:
                        neg_hits = neg_s & r_s.keys()
                        pos_hits = pos_s & r_s.keys()
                        if not (neg_hits and pos_hits):
                            continue
                        if neigh_no_other_key is None:
                            both_sides = True
                            break
                        # With multiple same-color key doors (e.g. parallel twin silver doors
                        # into one wing vs. series silver doors), confirm the two sides connect
                        # without walking through another open key door of the same color.
                        r_neg = _bfs_multi(list(neg_hits), neigh_no_other_key, step=sp_step, valid_nodes=all_sp_nodes)
                        if r_neg.keys() & pos_hits:
                            both_sides = True
                            break
                        r_pos = _bfs_multi(list(pos_hits), neigh_no_other_key, step=sp_step, valid_nodes=all_sp_nodes)
                        if r_pos.keys() & neg_hits:
                            both_sides = True
                            break
                    exit_bypass = False
                    if not both_sides and sim_s['exit_reached']:
                        # If another door of the same key color opened in sim_s (parallel key
                        # doors into the same wing), verify exit is reachable with NO gkey keys.
                        sim_ex_chk = sim_s
                        if other_same_key_gids:
                            sim_ex_chk = _get_sim_nok(gkey)
                        r_ex = sim_ex_chk['reach']
                        if sim_ex_chk['exit_reached'] and r_ex:
                            back_seeds = set()
                            for neg_s, pos_s in opp_pairs:
                                in_neg = bool(neg_s & r_ex.keys())
                                in_pos = bool(pos_s & r_ex.keys())
                                if in_neg and not in_pos:
                                    back_seeds.update(pos_s)
                                elif in_pos and not in_neg:
                                    back_seeds.update(neg_s)
                            back_seeds = [n_ for n_ in back_seeds if not sim_ex_chk['neigh'].node_blocked(n_)]
                            if back_seeds:
                                # Check whether trigger_changelevel lies downstream of gid's unreached
                                # back side (keeping gid sealed, while allowing later doors that open
                                # in sim to stay open so chained Silver -> Gold -> Exit bypasses catch).
                                neigh_only_gid = _sp_neigh_fn(
                                    list(sim['closed_boxes']) + list(bboxes),
                                    sim['fired_targets'], sim['a_plats'],
                                    sim['active_door_nodes'], sim['active_lift_adj'],
                                    active_uncond_teles=sim['a_uncond_teles'],
                                    active_gated_teles=sim['a_gated_teles'],
                                    hurt_boxes=sim['active_hurt_boxes'],
                                    blocked_tele_pairs=sim['blocked_tele_pairs'],
                                )
                                r_back = _bfs_multi(back_seeds, neigh_only_gid, step=sp_step, valid_nodes=all_sp_nodes)
                                if r_back.keys() & sim_ex_chk['exit_reached']:
                                    exit_bypass = True
                                else:
                                    closed_raw_only_gid = list(sim['closed_raw']) + [
                                        ((float(m_[2][0]), float(m_[2][1]), float(m_[3])),
                                         (float(m_[2][2]), float(m_[2][3]), float(m_[4])))
                                        for m_ in members
                                    ]
                                    for _tidx, _trr, _tz0, _tz1, _tsf, tcells, _tlab in sim['a_exits']:
                                        if tcells & r_back.keys():
                                            exit_bypass = True
                                            break
                                        if _trigger_fall_nodes(
                                            _trr, _tz0, _tz1, r_back, neigh_only_gid,
                                            closed_raw=closed_raw_only_gid, plat_rides=sim['plat_rides'],
                                            allow_open_pit=True, hurt_boxes=sim['active_hurt_boxes'],
                                        ):
                                            exit_bypass = True
                                            break
                    if both_sides or exit_bypass:
                        mlab_s = members[0][13]
                        if gkey is not None:
                            lock_desc = f'{gkey}-locked {mlab_s}'
                        else:
                            tn_show = members[0][6] or sorted(gtn)[0]
                            lock_desc = f"targeted {mlab_s} (targetname={tn_show!r})"
                        ex_reached_s = bool(
                            (_get_sim_nok(gkey)['exit_reached'] if other_same_key_gids else sim_s['exit_reached'])
                        )
                        if both_sides and ex_reached_s:
                            detail = 'both sides and trigger_changelevel reachable'
                        elif both_sides:
                            detail = 'both sides reachable'
                        else:
                            detail = 'trigger_changelevel reachable while sealed'
                        byp_msg = f'lock bypass: {lock_desc} can be bypassed without unlocking it ({detail})'
                        if gkey is not None and both_sides:
                            msgs.append(byp_msg)
                        else:
                            # Targeted doors (loopback shortcuts, alternate-route gates, ambush closets)
                            # and exit-only bypasses (indistinguishable in the graph from an optional
                            # key room with a one-way drop back to the hub) surface as advisory sp_notes.
                            nmsgs.append(byp_msg)
            skill_sig_cache[sig] = (sim, msgs, nmsgs)
            for msg in msgs:
                skill_issue_map.setdefault(msg, []).append(sname)
            for nmsg in nmsgs:
                skill_note_map.setdefault(nmsg, []).append(sname)

        all_skill_names = [s[0] for s in skills_to_test]
        for msg, snames in skill_issue_map.items():
            if snames == all_skill_names:
                sp_problems.append(msg)
            else:
                sp_problems.append(f"[{'/'.join(snames)}] {msg}")
        for nmsg, snames in skill_note_map.items():
            if snames == all_skill_names:
                sp_notes.append(nmsg)
            else:
                sp_notes.append(f"[{'/'.join(snames)}] {nmsg}")

        r0 = primary_sim['reach'] if primary_sim is not None else {}
        sp_active_neigh = primary_sim['neigh'] if primary_sim is not None else neighbours
        sp_live_goals = set(primary_sim['exit_reached']) if primary_sim is not None else set()
        sp_eff_start = primary_sim['sim_start'] if primary_sim is not None else sp_start_node
        _primary_active_on = lambda sf_: primary_sbit == 0 or (sf_ & primary_sbit) == 0

        # Co-op spawns and hub return start (player_start2) should also reach the exit / main progression
        p_hurt_boxes = primary_sim.get('active_hurt_boxes') if primary_sim is not None else ()
        if sp_coop_nodes and r0:
            for cidx, cpt, cnode, cdrop in sp_coop_nodes:
                c_eff, c_drops = _resolve_drop_shaft_tele(cdrop, cnode, _primary_active_on)
                if c_eff is not None and p_hurt_boxes and c_drops and any(_drop_hits_pbox(ds_, b0, b1) for ds_ in c_drops for b0, b1 in p_hurt_boxes):
                    c_eff = None
                if c_eff is None:
                    sp_problems.append(f'coop_spawn #{cidx} at {cpt} cannot reach trigger_changelevel')
                elif sp_live_goals:
                    creach = _bfs_multi([c_eff], sp_active_neigh, step=sp_step, valid_nodes=all_sp_nodes)
                    if not (set(creach.keys()) & sp_live_goals):
                        sp_problems.append(f'coop_spawn #{cidx} at {cpt} cannot reach trigger_changelevel')
                elif c_eff not in r0:
                    sp_problems.append(f'coop_spawn #{cidx} at {cpt} is cut off from player_start')
        s2_base_ok = True
        if sp_start2_node is not None and r0:
            s2_eff, s2_drops = _resolve_drop_shaft_tele(sp_start2_drop, sp_start2_node, _primary_active_on)
            if s2_eff is not None and p_hurt_boxes and s2_drops and any(_drop_hits_pbox(ds_, b0, b1) for ds_ in s2_drops for b0, b1 in p_hurt_boxes):
                s2_eff = None
            if s2_eff is None:
                s2_base_ok = False
                sp_problems.append(f'player_start2 at {sp_start2_pt} cannot reach trigger_changelevel')
            elif sp_live_goals:
                s2reach = _bfs_multi([s2_eff], sp_active_neigh, step=sp_step, valid_nodes=all_sp_nodes)
                if not (set(s2reach.keys()) & sp_live_goals):
                    s2_base_ok = False
                    sp_problems.append(f'player_start2 at {sp_start2_pt} cannot reach trigger_changelevel')
            elif s2_eff not in r0:
                s2_base_ok = False
                sp_problems.append(f'player_start2 at {sp_start2_pt} is cut off from player_start')

        # Hub return-state checks for func_episodegate / func_bossgate:
        # SelectSpawnPoint uses info_player_start2 whenever serverflags != 0 (falling back to
        # info_player_start if no info_player_start2 exists). Verify returning with each gated
        # episode rune still leaves an exit reachable, and verify returning once all gated runes
        # accumulate in serverflags (since func_episodegate only closes as runes are added).
        # When all 4 episode bits are gated alongside a func_bossgate, also check each 3-rune
        # subset (func_bossgate stays solid for serverflags != 15) before checking serverflags=15.
        if (episode_gate_defs or boss_gate_defs) and exit_triggers:
            ret_node = sp_start2_node if sp_start2_node is not None else sp_start_node
            ret_drop = sp_start2_drop if sp_start2_node is not None else sp_start_drop
            ret_label = f'player_start2 at {sp_start2_pt}' if sp_start2_node is not None else 'player_start'
            if ret_node is not None and (sp_start2_node is None or s2_base_ok):
                ep_bits_used = [
                    (b, lab) for b, lab in ((1, 'E1'), (2, 'E2'), (4, 'E3'), (8, 'E4'))
                    if any((eg[4] & b) != 0 for eg in episode_gate_defs)
                ]
                single_ep_failed = False
                for ep_b, ep_lab in ep_bits_used:
                    sim_ep = _simulate_sp(primary_sbit, serverflags=ep_b, start_node=ret_node, start_drop=ret_drop)
                    if sim_ep['a_exits'] and not sim_ep['exit_reached']:
                        single_ep_failed = True
                        sp_problems.append(
                            f'{ret_label} cannot reach trigger_changelevel with {ep_lab} rune held '
                            f'(blocked by func_episodegate)'
                        )
                all_ep_mask = 0
                for ep_b, _ in ep_bits_used:
                    all_ep_mask |= ep_b
                if len(ep_bits_used) > 1 and not single_ep_failed:
                    if all_ep_mask == 15 and boss_gate_defs:
                        for omit_b, _ in ep_bits_used:
                            mask3 = 15 ^ omit_b
                            labs3 = '+'.join(lab for b, lab in ep_bits_used if b != omit_b)
                            sim_3 = _simulate_sp(primary_sbit, serverflags=mask3, start_node=ret_node, start_drop=ret_drop)
                            if sim_3['a_exits'] and not sim_3['exit_reached']:
                                sp_problems.append(
                                    f'{ret_label} cannot reach trigger_changelevel with {labs3} runes held '
                                    f'(blocked by func_episodegate/func_bossgate)'
                                )
                    else:
                        all_ep_lab = '+'.join(lab for _, lab in ep_bits_used)
                        blocker = 'func_episodegate/func_bossgate' if boss_gate_defs else 'func_episodegate'
                        sim_all = _simulate_sp(primary_sbit, serverflags=all_ep_mask, start_node=ret_node, start_drop=ret_drop)
                        if sim_all['a_exits'] and not sim_all['exit_reached']:
                            sp_problems.append(
                                f'{ret_label} cannot reach trigger_changelevel with {all_ep_lab} runes held '
                                f'(blocked by {blocker})'
                            )
                if boss_gate_defs:
                    sim_boss = _simulate_sp(primary_sbit, serverflags=15, start_node=ret_node, start_drop=ret_drop)
                    if sim_boss['a_exits'] and not sim_boss['exit_reached']:
                        sp_problems.append(
                            f'{ret_label} cannot reach trigger_changelevel with all 4 runes held '
                            f'(func_episodegate closed, func_bossgate open)'
                        )

        # Secret-door alcove exemption for blind pockets: any cell in r0 that becomes unreachable
        # when all func_door_secret brushes are closed is inside a secret alcove.
        if secret_door_boxes and sp_eff_start is not None and r0:
            no_secret_neigh = _sp_neigh_fn(
                list(secret_door_boxes) + list(p_hurt_boxes),
                primary_sim['fired_targets'],
                primary_sim['a_plats'],
                primary_sim.get('active_door_nodes'),
                primary_sim.get('active_lift_adj'),
                active_uncond_teles=primary_sim.get('a_uncond_teles'),
                active_gated_teles=primary_sim.get('a_gated_teles'),
                hurt_boxes=p_hurt_boxes,
                blocked_tele_pairs=primary_sim.get('blocked_tele_pairs'),
            )
            r_no_secret = _bfs_multi([sp_eff_start], no_secret_neigh, step=sp_step, valid_nodes=all_sp_nodes)
            for cell in r0:
                if cell not in r_no_secret:
                    sp_poi_cells.add(cell)
                    sp_secret_alcove_cells.add(cell)

        # On hybrid SP+DM maps (info_player_deathmatch spawns present), vanilla Quake 1 / QW under
        # deathmatch > 0 ignores skill bits (256/512/1024) and filters only SPAWNFLAG_NOT_DEATHMATCH
        # (2048). Warn in sp_notes if SP-only keys, sigils, or key-locked doors lack bit 2048.
        if spawns:
            for cls_k, xk, yk, zk, fk, lab_k in d.get('items', []):
                if cls_k in ('item_key1', 'item_key2', 'item_sigil') and not (int(fk or 0) & 2048):
                    lab_s = f' ({lab_k})' if lab_k and lab_k != cls_k else ''
                    sp_notes.append(
                        f'deathmatch: {cls_k}{lab_s} at ({xk},{yk},{zk}) lacks spawnflag 2048 '
                        f'(NOT_DEATHMATCH) on SP+DM map'
                    )
            for _midx_d, mcls_d, _mr_d, _mz0_d, _mz1_d, key_req_d, _mtn_d, _mh_d, _so_d, _ys_d, msf_d, _mt_d, _mkt_d, mlab_d in door_defs:
                if mcls_d == 'func_door' and key_req_d is not None and not (msf_d & 2048):
                    sp_notes.append(
                        f'deathmatch: {key_req_d}-locked {mlab_d} lacks spawnflag 2048 '
                        f'(NOT_DEATHMATCH) on SP+DM map'
                    )

        area = len(r0) * C * C
        _perch = lambda n: any(r[0] <= XMIN + n[0] * C < r[2] and r[1] <= YMIN + n[1] * C < r[3] and n[2] == pz
                               for r, pz in d.get('perches', []))
        unreached = [n for n in nodes if n not in r0 and n[2] > BOT and not _perch(n)]
        out(f'sp mode: reachable floor {area / 1e6:.2f} M sq units ({len(r0)} cells); '
            f'unreached floor cells: {len(unreached)}')
        if unreached:
            zs = {}
            for n in unreached:
                zs[n[2]] = zs.get(n[2], 0) + 1
            out('  unreached by height:', dict(sorted(zs.items())))
        out(f"sp starts: {'1 player_start' if d.get('player_start') is not None else ('fallback spawns[0]' if spawns else 'MISSING')}"
            f"{f' + {len(sp_coop_nodes)} coop' if sp_coop_nodes else ''}; "
            f"exits: {len(exit_triggers)} ({'reachable' if sp_live_goals else 'UNREACHED' if exit_triggers else 'none'})")
        problems.extend(sp_problems)
        out('SP PROBLEMS:' if problems else 'no SP progression/spawn problems')
        for p in problems:
            out('  -', p)
        for n in sp_notes:
            out('  note:', n)
    else:
        reach_list = [bfs(s) for s in snodes]
        ra2_spawn_to_arena = {k: anum for anum, idxs in ra2_arena_groups.items() for k in idxs}
        if is_ra2_multi:
            for s_idx, (s, lab) in enumerate(zip(snodes, [sp_[4] for sp_ in check_spawns])):
                anum = ra2_spawn_to_arena.get(s_idx)
                if anum is None:
                    continue
                r = reach_list[s_idx]
                missing = [check_spawns[k][4] for k in ra2_arena_groups[anum] if snodes[k] not in r]
                if missing:
                    problems.append(f'from {lab} (arena {anum}) cannot walk to: {missing}')
            ra2_walk_seeds = [
                snodes[idxs[0]] for _, idxs in sorted(ra2_arena_groups.items()) if idxs
            ]
            r0 = _bfs_multi(ra2_walk_seeds, neighbours, step=18) if ra2_walk_seeds else {}
        else:
            for (s, lab), r in zip(zip(snodes, [s[4] for s in check_spawns]), reach_list):
                missing = [check_spawns[k][4] for k, t in enumerate(snodes) if t not in r]
                if missing:
                    problems.append(f'from {lab} cannot walk to: {missing}')
            r0 = reach_list[0] if reach_list else {}
        if is_q2 and d.get('team_spawns'):
            for idx_ts, ts in enumerate(d['team_spawns']):
                tx, ty, tz = ts[:3]
                team_id = ts[4] if len(ts) > 4 else idx_ts
                ti, tj = int((tx - XMIN) // C), int((ty - YMIN) // C)
                ts_ok = True
                ts_haz = False
                ts_sub = False
                ts_low_ceil = False
                for di in (-1, 0):
                    for dj in (-1, 0):
                        if hazard_at(ti + di, tj + dj, tz):
                            ts_haz = True
                        wt = water_nodes.get((ti + di, tj + dj, tz))
                        if wt is not None and wt > tz + 24:
                            ts_sub = True
                        if not _spawn_headroom_ok(ti + di, tj + dj, tz):
                            ts_ok = False
                            if (ti + di, tj + dj, tz) in nodes:
                                ts_low_ceil = True
                if not ts_ok:
                    if ts_haz:
                        reason = ' (in lava/slime)'
                    elif ts_low_ceil:
                        reason = f' (need >= {spawn_head}u headroom for Q2 +10u spawn offset)'
                    else:
                        reason = ''
                    problems.append(f'info_player_team{team_id} at {tx},{ty},{tz} lacks floor/clearance{reason}')
                elif ts_sub:
                    problems.append(f'info_player_team{team_id} at {tx},{ty},{tz} is submerged in water')
                elif r0 and (ti, tj, tz) not in r0:
                    problems.append(f'info_player_team{team_id} at {tx},{ty},{tz} is unreachable from deathmatch spawns')
        if mp_hurt_boxes and d.get('team_spawns'):
            for idx_ts, ts in enumerate(d['team_spawns']):
                tx, ty, tz = ts[:3]
                team_id = ts[4] if len(ts) > 4 else idx_ts
                ts_hdmg = _hull_swept_hits_hurt(tx, ty, tz, tz, mp_hurt_boxes, head=spawn_head)
                if ts_hdmg is not None:
                    problems.append(f'info_player_team{team_id} at {tx},{ty},{tz} overlaps trigger_hurt (dmg={ts_hdmg:g})')
        area = len(r0) * C * C
        _perch = lambda n: any(r[0] <= XMIN + n[0] * C < r[2] and r[1] <= YMIN + n[1] * C < r[3] and n[2] == pz
                               for r, pz in d.get('perches', []))
        unreached = [n for n in nodes if n not in r0 and n[2] > BOT and not _perch(n)]
        out(f'walkable floor reachable on foot: {area / 1e6:.2f} M sq units ({len(r0)} cells); '
            f'unreached floor cells: {len(unreached)}')
        if unreached:
            zs = {}
            for n in unreached:
                zs[n[2]] = zs.get(n[2], 0) + 1
            out('  unreached by height:', dict(sorted(zs.items())))

        # sightlines between spawns (eye = origin+22 = floor+46)
        vis_pairs = []
        spawn_pairs = (
            [(a, b) for a, b in itertools.combinations(range(len(spawns)), 2)
             if ra2_spawn_to_arena.get(a) == ra2_spawn_to_arena.get(b)]
            if is_ra2_multi else list(itertools.combinations(range(len(spawns)), 2))
        )
        for (a, b) in spawn_pairs:
            xa, ya, za = spawns[a][:3]
            xb, yb, zb = spawns[b][:3]
            za += 46
            zb += 46
            dist = math.dist((xa, ya, za), (xb, yb, zb))
            steps = max(1, int(dist // 4))
            clear = all(not solid_at(xa + (xb - xa) * t / steps, ya + (yb - ya) * t / steps, za + (zb - za) * t / steps)
                        for t in range(1, steps))
            if clear:
                vis_pairs.append((spawns[a][4], spawns[b][4], int(dist)))
        if spawn_pairs:
            min_d = min((math.dist(spawns[a][:2], spawns[b][:2]), spawns[a][4], spawns[b][4]) for a, b in spawn_pairs)
            out(f'spawns: {len(spawns)}; closest pair {min_d[1]} / {min_d[2]} at {min_d[0]:.0f} units')
        else:
            out(f'spawns: {len(spawns)}')
        out(f'spawn pairs with line of sight: {len(vis_pairs)}')
        for p in vis_pairs:
            out('   ', p)
        out('PROBLEMS:' if problems else 'no spawn/connectivity problems')
        for p in problems:
            out('  -', p)

    # ---------------------------------------------------------------- items
    items = d.get('items', [])
    iprob = []
    if items and (snodes or (mode == 'sp' and r0)):
        if mode in ('race', 'sp'):
            jump = r0
        elif is_ra2_multi:
            ra2_item_seeds = [snodes[idxs[0]] for _, idxs in sorted(ra2_arena_groups.items()) if idxs]
            jump = _bfs_multi(ra2_item_seeds, neighbours, step=jump_h) if ra2_item_seeds else {}
        else:
            jump = bfs(snodes[0], step=jump_h)
        prisms_ = d.get('prisms', [])
        item_floor_nodes = (nodes | set(r0.keys())) if mode == 'sp' else nodes
        resolved_items = []
        for cls, x, y, z, flags, lab in items:
            item_spec = gspec.resolve_item(cls, flags, include_ctf=True) if gspec is not None else None
            eff_lab = lab or (item_spec.label if item_spec is not None else cls)
            if is_q2:
                if cls == 'weapon_blaster':
                    iprob.append(f'{eff_lab} at {x},{y},{z}: weapon_blaster cannot be placed in Q2 (no world_model)')
                elif item_spec is None:
                    iprob.append(f'{eff_lab} at {x},{y},{z}: unknown Q2 item classname {cls!r}')
                if flags:
                    iprob.append(f'{eff_lab} at {x},{y},{z}: Q2 SpawnItem() zeroes spawnflags (flags={flags} on {cls})')
            resolved_items.append((cls, x, y, z, flags, eff_lab, item_spec))
            i, j = int((x - XMIN) // C), int((y - YMIN) // C)
            cells_ = [(i + di, j + dj, z) for di in (-1, 0) for dj in (-1, 0)]
            margin = [(i + di, j + dj, z) for di in (-2, -1, 0, 1) for dj in (-2, -1, 0, 1)]
            # Test item's pickup footprint directly against prism polygons (a later carve()
            # overlapping a prism erases its 'diag' grid stand-in while the brush remains).
            item_box = [(x - item_half, y - item_half), (x + item_half, y - item_half),
                        (x + item_half, y + item_half), (x - item_half, y + item_half)]
            prism_hit = None
            for pidx, (P, pz0, pz1, pkind) in enumerate(prisms_):
                if pz1 <= z or pz0 >= z + head_h:
                    continue
                dist = poly_poly_dist(item_box, P)
                if dist < 16.0 - 1e-6:
                    area = poly_clip_area(item_box, P) if dist <= 1e-6 else 0.0
                    cand = (dist, -area, pidx, pkind or 'wall', pz0, pz1)
                    if prism_hit is None or cand[:2] < prism_hit[:2]:
                        prism_hit = cand
            if prism_hit is not None and prism_hit[0] <= 1e-6:
                verb = 'clips' if -prism_hit[1] > 1e-6 else 'touches'
                iprob.append(f'{eff_lab} at {x},{y},{z}: {verb} prism #{prism_hit[2]} ({prism_hit[3]}, z={prism_hit[4]}..{prism_hit[5]})')
            elif not all(c in item_floor_nodes for c in cells_):
                iprob.append(f'{eff_lab} at {x},{y},{z}: no floor/clearance under item')
            elif not all(c in item_floor_nodes for c in margin):
                iprob.append(f'{eff_lab} at {x},{y},{z}: touches a wall/step edge (servers drop such items)')
            elif prism_hit is not None:
                iprob.append(f'{eff_lab} at {x},{y},{z}: within {prism_hit[0]:.1f}u of prism #{prism_hit[2]} ({prism_hit[3]}, z={prism_hit[4]}..{prism_hit[5]})')
            elif any(r[0] <= x < r[2] and r[1] <= y < r[3] and z == pz for r, pz in d.get('perches', [])):
                out(f'  note: {eff_lab} at {x},{y},{z} is on a hook-only perch (by design)')
            elif not any(c in jump for c in cells_):
                iprob.append(f'{eff_lab} at {x},{y},{z}: unreachable even with jumps')
            elif not any(c in r0 for c in cells_):
                out(f'  note: {eff_lab} at {x},{y},{z} needs a jump')
        for r, pz in d.get('perches', []):
            pc = [(i, j, pz) for i in range(int((r[0] - XMIN) // C), int((r[2] - XMIN) // C))
                  for j in range(int((r[1] - YMIN) // C), int((r[3] - YMIN) // C))]
            if not any(c in nodes for c in pc):
                iprob.append(f'perch {r} @{pz}: no standing room')
            elif any(c in jump for c in pc):
                iprob.append(f'perch {r} @{pz}: reachable with a plain jump (not hook-only)')
        for a, b in itertools.combinations(resolved_items, 2):
            if not (a[3] == b[3] and math.dist(a[1:3], b[1:3]) < 48):
                continue
            if mode == 'sp':
                sa, sb = int(a[4] or 0), int(b[4] or 0)
                sma = (0 if (sa & 256) else 1) | (0 if (sa & 512) else 2) | (0 if (sa & 1024) else 4)
                smb = (0 if (sb & 256) else 1) | (0 if (sb & 512) else 2) | (0 if (sb & 1024) else 4)
                if sma & smb:
                    iprob.append(f'items overlap: {a[5]} {a[1:4]} / {b[5]} {b[1:4]}')
                elif spawns and not (sa & 2048) and not (sb & 2048):
                    # Under Quake 1 / QW deathmatch > 0, ED_LoadFromFile ignores skill bits
                    # (256/512/1024) and filters only SPAWNFLAG_NOT_DEATHMATCH (2048).
                    iprob.append(
                        f'items overlap in deathmatch (missing spawnflag 2048): '
                        f'{a[5]} {a[1:4]} / {b[5]} {b[1:4]}'
                    )
                continue
            iprob.append(f'items overlap: {a[5]} {a[1:4]} / {b[5]} {b[1:4]}')
        for it in resolved_items:
            if mode == 'sp' and int(it[4] or 0) & 2048:
                continue
            for sp in spawns:
                if abs(it[3] - sp[2]) < 48 and math.dist(it[1:3], sp[:2]) < 72:
                    iprob.append(f'{it[5]} at {it[1:4]} sits on spawn {sp[4]}')
        # Item vs teleporter source pads/triggers/collars/frames and destinations
        tele_src_zones = []
        tele_dest_map = {}
        dest_half = 32.0 if is_q2 else 16.0
        dest_note = '64x64 Q2 dmspot' if is_q2 else '32x32 landing hull'
        fixture_by_idx = {
            fx['index']: fx for fx in (d.get('tele_fixtures') or []) if 'index' in fx
        }
        for tidx, entry in enumerate(d.get('teleports') or []):
            tr, tz = entry[0], float(entry[1])
            tx0, ty0, tx1, ty1 = float(tr[0]), float(tr[1]), float(tr[2]), float(tr[3])
            fx = fixture_by_idx.get(tidx)
            gkey = ('tele_src', tidx)
            if fx is None:
                zrect = (tx0, ty0, tx1, ty1)
                if is_q2:
                    tcx, tcy = (tx0 + tx1) / 2.0, (ty0 + ty1) / 2.0
                    zrect = (min(tx0, tcx - 32.0), min(ty0, tcy - 32.0),
                             max(tx1, tcx + 32.0), max(ty1, tcy + 32.0))
                tele_src_zones.append((
                    zrect, tz,
                    f'teleporter #{tidx} source ({tx0:g},{ty0:g})..({tx1:g},{ty1:g})',
                    gkey,
                ))
            elif fx.get('shape') == 'pad':
                px0, py0, px1, py1 = (float(v) for v in fx['rect'])
                pad_z = float(fx.get('pad_z', fx['z']))
                has_collar = bool(fx.get('frame')) and not fx.get('plinth', 0)
                if has_collar:
                    crect = (min(tx0, px0 - 16.0), min(ty0, py0 - 16.0),
                             max(tx1, px1 + 16.0), max(ty1, py1 + 16.0))
                    desc = f'tele_pad #{tidx} / 16u collar ({px0:g},{py0:g})..({px1:g},{py1:g})'
                else:
                    crect = (min(tx0, px0), min(ty0, py0), max(tx1, px1), max(ty1, py1))
                    desc = f'tele_pad #{tidx} ({px0:g},{py0:g})..({px1:g},{py1:g})'
                tele_src_zones.append((crect, pad_z, desc, gkey))
            elif fx.get('shape') == 'pit':
                px0, py0, px1, py1 = (float(v) for v in fx['rect'])
                rim_z = float(fx['z'])
                pit_floor = float(fx.get('pit_floor', rim_z - fx.get('depth', 0)))
                pit_rect = (min(tx0, px0), min(ty0, py0), max(tx1, px1), max(ty1, py1))
                tele_src_zones.append((
                    pit_rect, pit_floor,
                    f'tele_pit #{tidx} ({px0:g},{py0:g})..({px1:g},{py1:g})',
                    gkey,
                ))
                if fx.get('frame'):
                    tele_src_zones.append((
                        (px0 - 16.0, py0 - 16.0, px1 + 16.0, py1 + 16.0), rim_z,
                        f'tele_pit #{tidx} 16u rim collar ({px0:g},{py0:g})..({px1:g},{py1:g})',
                        gkey,
                    ))
            else:
                fkind = 'tele_recess' if fx.get('recess') else 'tele_gate'
                n_axis = 0 if fx['side'].endswith('x') else 1
                n_sign = -1 if fx['side'].startswith('-') else 1
                wall = float(fx['center'][n_axis])
                across = float(fx['center'][1 - n_axis])
                fz = float(fx['z'])
                frame_depth = 8.0 if fx.get('recess') else 16.0
                n0, n1 = sorted((wall, wall - n_sign * frame_depth))
                frame_rect = (
                    (n0, across - 48.0, n1, across + 48.0)
                    if n_axis == 0
                    else (across - 48.0, n0, across + 48.0, n1)
                )
                tele_src_zones.append((frame_rect, fz, f'{fkind} #{tidx} outer frame', gkey))
                tele_src_zones.append(((tx0, ty0, tx1, ty1), tz, f'{fkind} #{tidx} trigger', gkey))
                if is_q2 and not fx.get('recess'):
                    pad_n = wall - n_sign * 32.0
                    gpx, gpy = (pad_n, across) if n_axis == 0 else (across, pad_n)
                    tele_src_zones.append((
                        (gpx - 32.0, gpy - 32.0, gpx + 32.0, gpy + 32.0), fz,
                        f'{fkind} #{tidx} 64x64 Q2 dmspot pad',
                        gkey,
                    ))
            tdx, tdy, tdz = float(entry[2]), float(entry[3]), float(entry[4])
            dkey = (round(tdx, 2), round(tdy, 2), round(tdz, 2))
            tele_dest_map.setdefault(
                dkey,
                (tdx, tdy, tdz, f'teleporter #{tidx} destination at ({tdx:g},{tdy:g},{tdz:g}) ({dest_note})'),
            )
        for midx, mentry in enumerate(d.get('misc_teleporters') or []):
            mtx, mty, mtz, mdx, mdy, mdz, _mang = _parse_misc_teleporter(mentry)
            tele_src_zones.append((
                (float(mtx) - 32.0, float(mty) - 32.0, float(mtx) + 32.0, float(mty) + 32.0),
                float(mtz),
                f'misc_teleporter #{midx} pad ({mtx:g},{mty:g},{mtz:g})',
                ('misc_src', midx),
            ))
            dkey = (round(float(mdx), 2), round(float(mdy), 2), round(float(mdz), 2))
            tele_dest_map.setdefault(
                dkey,
                (float(mdx), float(mdy), float(mdz),
                 f'misc_teleporter #{midx} destination at ({mdx:g},{mdy:g},{mdz:g}) ({dest_note})'),
            )
        for dname, spec in sorted((d.get('tele_dests') or {}).items()):
            sdx, sdy, sdz = float(spec['dx']), float(spec['dy']), float(spec['dz'])
            dkey = (round(sdx, 2), round(sdy, 2), round(sdz, 2))
            tele_dest_map[dkey] = (
                sdx, sdy, sdz,
                f"tele_dest '{dname}' at ({sdx:g},{sdy:g},{sdz:g}) ({dest_note})",
            )
        tele_dest_zones = list(tele_dest_map.values())
        if tele_src_zones or tele_dest_zones:
            for _cls, ix, iy, iz, _flags, eff_lab, _spec in resolved_items:
                ix0, iy0 = float(ix) - item_half, float(iy) - item_half
                ix1, iy1 = float(ix) + item_half, float(iy) + item_half
                iz_f = float(iz)
                seen_src = set()
                for (zx0, zy0, zx1, zy1), zz, zdesc, gkey in tele_src_zones:
                    if gkey in seen_src:
                        continue
                    if (abs(iz_f - zz) < 48.0 - 1e-6
                            and ix0 < zx1 - 1e-6 and ix1 > zx0 + 1e-6
                            and iy0 < zy1 - 1e-6 and iy1 > zy0 + 1e-6):
                        seen_src.add(gkey)
                        iprob.append(f'{eff_lab} at ({ix},{iy},{iz}) overlaps {zdesc}')
                for dx, dy, dz, ddesc in tele_dest_zones:
                    if (abs(iz_f - dz) < 48.0 - 1e-6
                            and ix0 < dx + dest_half - 1e-6 and ix1 > dx - dest_half + 1e-6
                            and iy0 < dy + dest_half - 1e-6 and iy1 > dy - dest_half + 1e-6):
                        iprob.append(f'{eff_lab} at ({ix},{iy},{iz}) overlaps {ddesc}')
        out('items:', dict(Counter(it[5] for it in resolved_items)))
        groups = {}
        for cls, x, y, z, flags, eff_lab, item_spec in resolved_items:
            is_key_weapon = (cls.startswith('weapon_') and (not is_q2 or item_spec is not None))
            if is_key_weapon or eff_lab in key_item_labels:
                i, j = int((x - XMIN) // C), int((y - YMIN) // C)
                groups.setdefault(eff_lab, []).append((i, j, z))
        if snodes and spawns and mode != 'sp':
            out('walk distance from each spawn to nearest (units, jumps allowed):')
            hdr = sorted(groups)
            out('   %-12s' % 'spawn' + ''.join('%6s' % h for h in hdr))
            for sn, sp in zip(snodes, spawns):
                dist = bfs(sn, step=jump_h)
                row = []
                for h in hdr:
                    ds = [dist[c] for g in groups[h] for c in [(g[0] + di, g[1] + dj, g[2]) for di in (-1, 0) for dj in (-1, 0)] if c in dist]
                    row.append('%6d' % (min(ds) * C) if ds else '     -')
                out('   %-12s' % sp[4] + ''.join(row))
        out('ITEM PROBLEMS:' if iprob else 'no item problems')
        for p in iprob:
            out('  -', p)

    # ---------------------------------------------------------------- traps
    active_neigh = race_neighbours if mode == 'race' else (sp_active_neigh if mode == 'sp' else neighbours)
    if mode in ('race', 'sp'):
        reach = r0
    elif is_ra2_multi:
        ra2_all_seeds = [snodes[k] for _, idxs in sorted(ra2_arena_groups.items()) for k in idxs]
        reach = _bfs_multi(ra2_all_seeds, neighbours, step=jump_h) if ra2_all_seeds else {}
    else:
        reach = bfs(snodes[0], step=jump_h) if snodes else {}
    trap_groups = []
    reset_tele_problems = []
    if reach:
        radj = {}
        trap_step = sp_step if mode == 'sp' else jump_h
        for n in reach:
            for m in active_neigh(n, trap_step):
                radj.setdefault(m, []).append(n)
        if mode == 'race' and race_live_goals:
            live_seeds = [g for g in race_live_goals if g in reach]
        elif mode == 'sp' and sp_live_goals:
            live_seeds = [g for g in sp_live_goals if g in reach]
        elif mode == 'sp':
            live_seeds = [sp_eff_start] if (sp_eff_start is not None and sp_eff_start in reach) else []
        elif is_ra2_multi:
            # One representative main-floor spawn per RA2 arena (largest reverse-reachable set)
            live_seeds = []
            for _, idxs in sorted(ra2_arena_groups.items()):
                best_seed = None
                best_size = -1
                for k in idxs:
                    cand = snodes[k]
                    if cand not in reach:
                        continue
                    b_seen = {cand}
                    bq = deque([cand])
                    while bq:
                        u_ = bq.popleft()
                        for v_ in radj.get(u_, []):
                            if v_ not in b_seen:
                                b_seen.add(v_)
                                bq.append(v_)
                    if len(b_seen) > best_size:
                        best_size = len(b_seen)
                        best_seed = cand
                if best_seed is not None:
                    live_seeds.append(best_seed)
        else:
            live_seeds = [snodes[0]] if (snodes and snodes[0] in reach) else []
        back = set(live_seeds)
        q = deque(live_seeds)
        while q:
            n = q.popleft()
            for m in radj.get(n, []):
                if m not in back:
                    back.add(m)
                    q.append(m)
        traps = [n for n in reach if n not in back]
        if not traps:
            if mode == 'race' and race_live_goals:
                out('no traps: every reachable spot reaches course finish or a valid reset/stage exit')
            elif mode == 'sp' and sp_live_goals:
                out('no traps: every reachable spot reaches trigger_changelevel exit')
            else:
                out('no traps: every reachable spot has a walk/jump route back')
        else:
            trapset = set(traps)
            seen = set()
            for t in traps:
                if t in seen:
                    continue
                grp, qq = [], deque([t])
                seen.add(t)
                while qq:
                    n = qq.popleft()
                    grp.append(n)
                    i, j, z = n
                    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        m = (i + di, j + dj, z)
                        if m in trapset and m not in seen:
                            seen.add(m)
                            qq.append(m)
                trap_groups.append(grp)
            if mode == 'race' and race_live_goals:
                out(f'TRAPS: {len(trap_groups)} area(s) with no path to finish or reset teleporter:')
            elif mode == 'sp' and sp_live_goals:
                out(f'TRAPS: {len(trap_groups)} area(s) with no path to trigger_changelevel exit:')
            else:
                out(f'TRAPS: {len(trap_groups)} area(s) you can get into but not out of without a rocket jump:')
            for g in sorted(trap_groups, key=len, reverse=True):
                xs = [XMIN + i * C for i, j, z in g]
                ys = [YMIN + j * C for i, j, z in g]
                out(f'  - floor {g[0][2]}: x {min(xs)}..{max(xs) + C}, y {min(ys)}..{max(ys) + C} ({len(g)} cells)')
        if mode == 'race':
            reach_by_col = {}
            for ri, rj, rz in reach:
                reach_by_col.setdefault((ri, rj), []).append(rz)
            max_fall_k = max(8, int(math.ceil(race_max_gap / C)) + 1)

            def _tele_trigger_reachable(tr, tz0, tz1):
                i0 = max(0, int(math.floor((tr[0] - XMIN) / C)))
                i1 = min(NX, int(math.ceil((tr[2] - XMIN) / C)))
                j0 = max(0, int(math.floor((tr[1] - YMIN) / C)))
                j1 = min(NY, int(math.ceil((tr[3] - YMIN) / C)))
                trig_cols = []
                for ci in range(i0, i1):
                    cx_ = XMIN + ci * C + C / 2.0
                    if not (tr[0] <= cx_ < tr[2]):
                        continue
                    for cj in range(j0, j1):
                        cy_ = YMIN + cj * C + C / 2.0
                        if not (tr[1] <= cy_ < tr[3]):
                            continue
                        for rz in reach_by_col.get((ci, cj), ()):
                            if tz0 < rz + HEAD and tz1 > rz:
                                return True
                        air_spans = [(a, b) for a, b in PLAYER_AIR[ci][cj] if b - a > HEAD and a < tz1 and b > tz0]
                        if air_spans:
                            trig_cols.append((ci, cj, air_spans))
                # Check fall/jump-in entry from reachable floor (covers lava/slime pits & elevated triggers).
                for ci, cj, air_spans in trig_cols:
                    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        for k in range(1, max_fall_k + 1):
                            pi, pj = ci + k * di, cj + k * dj
                            if not (0 <= pi < NX and 0 <= pj < NY) or not PLAYER_AIR[pi][pj]:
                                break
                            rzs = reach_by_col.get((pi, pj))
                            if not rzs:
                                continue
                            for uz in rzs:
                                if not all(_clear_band(ci + m * di, cj + m * dj, uz, uz + HEAD) for m in range(1, k)):
                                    continue
                                top_u = next((ub for ua, ub in PLAYER_AIR[pi][pj] if ua == uz), None)
                                for a, b in air_spans:
                                    if a <= uz + 40 and b > max(a, uz) + HEAD and tz0 < uz + 40 + HEAD and tz1 > a:
                                        if tz0 < uz + HEAD or (top_u is not None and top_u > tz0 and b > tz0):
                                            return True
                return False

            for tidx, tr, tz0, tz1, _dest, (tdx, tdy, tdz) in TELE_VOLS:
                if not _tele_trigger_reachable(tr, tz0, tz1):
                    reset_tele_problems.append(
                        f'teleporter #{tidx}: source trigger {tr} @ z={tz0:g}..{tz1:g} is unreachable from the course'
                    )
                dest_cell = _resolve_point_node(tdx, tdy, tdz)
                if dest_cell is not None:
                    race_poi_cells.add(dest_cell)
                    if race_live_goals and dest_cell not in back:
                        reset_tele_problems.append(
                            f'teleporter #{tidx}: destination ({tdx}, {tdy}, {tdz}) cannot reach course finish'
                        )
            if reset_tele_problems:
                race_problems.extend(reset_tele_problems)
                problems.extend(reset_tele_problems)
                out(f'RACE TELEPORTER PROBLEMS ({len(reset_tele_problems)}):')
                for rp in reset_tele_problems:
                    out('  -', rp)

    # ---------------------------------------------------------------- stair feet & 16-unit slots
    def floor_cells(rect, z):
        bad = []
        for x in range(rect[0], rect[2], C):
            for y in range(rect[1], rect[3], C):
                i, j = int((x - XMIN) // C), int((y - YMIN) // C)
                if not (0 <= i < NX and 0 <= j < NY) or not any(a == z and b - a > head_h for a, b in PLAYER_AIR[i][j]):
                    bad.append((x, y))
        return bad

    foot_bad = []
    for rect, z in d.get('feet', []):
        b = floor_cells(rect, z)
        if b:
            foot_bad.append(f'stair foot {rect} @ {z}: {len(b)} of {((rect[2]-rect[0])//C)*((rect[3]-rect[1])//C)} cells blocked, e.g. {b[:3]}')
    diag_ramps = d.get('diag_ramps', [])
    diag_ramp_bad = []
    for dr in diag_ramps:
        ax0, ay0, ax1, ay1, w, z0 = dr[:6]
        z1 = dr[6] if len(dr) >= 7 else None
        gap_ok = bool(dr[9]) if len(dr) >= 10 else False
        apron = dr[10] if len(dr) >= 11 else None
        L = math.hypot(ax1 - ax0, ay1 - ay0)
        if L <= 1e-6:
            continue
        fx, fy = (ax1 - ax0) / L, (ay1 - ay0) / L
        lx, ly = -fy, fx
        hw = w / 2.0
        non_axial = abs(fx) > 1e-6 and abs(fy) > 1e-6
        apron_foot = apron in (True, 'foot', 'both') and non_axial
        apron_head = apron in (True, 'head', 'both') and non_axial

        def _strip_poly(t0, t1):
            return [
                (ax0 + fx * t0 - lx * hw, ay0 + fy * t0 - ly * hw),
                (ax0 + fx * t1 - lx * hw, ay0 + fy * t1 - ly * hw),
                (ax0 + fx * t1 + lx * hw, ay0 + fy * t1 + ly * hw),
                (ax0 + fx * t0 + lx * hw, ay0 + fy * t0 + ly * hw),
            ]

        def _format_cell_issue(tot_c, gap_tot, gap_c, blk_c):
            if tot_c == 0:
                return '0 cells inside map bounds'
            if gap_c and blk_c:
                return f'{len(gap_c)} gap + {len(blk_c)} blocked of {tot_c} cells, e.g. {(gap_c + blk_c)[:3]}'
            if gap_c:
                return f'{len(gap_c)} of {gap_tot} cells unsupported (gap/drop), e.g. {gap_c[:3]}'
            if blk_c:
                return f'{len(blk_c)} of {tot_c} cells blocked, e.g. {blk_c[:3]}'
            return None

        def _check_diag_end(t0, t1, ze, gap_t0, gap_t1):
            poly = _strip_poly(t0, t1)
            xs, ys = [p[0] for p in poly], [p[1] for p in poly]
            tot_c = gap_tot = 0
            blk_c, gap_c = [], []
            for i in range(max(0, int(math.floor((min(xs) - XMIN) / C))), min(NX, int(math.ceil((max(xs) - XMIN) / C)))):
                cx_ = XMIN + i * C + C / 2.0
                for j in range(max(0, int(math.floor((min(ys) - YMIN) / C))), min(NY, int(math.ceil((max(ys) - YMIN) / C)))):
                    cy_ = YMIN + j * C + C / 2.0
                    if poly_pt_dist(poly, cx_, cy_) > 1e-6:
                        continue
                    tot_c += 1
                    t_c = (cx_ - ax0) * fx + (cy_ - ay0) * fy
                    in_gap_band = (gap_t0 - 1e-6 <= t_c <= gap_t1 + 1e-6)
                    if in_gap_band:
                        gap_tot += 1
                    if any(abs(a - ze) <= step_h and b - a > head_h for a, b in PLAYER_AIR[i][j]):
                        continue
                    pt = (XMIN + i * C, YMIN + j * C)
                    if any(a < ze - step_h and b > ze + head_h for a, b in PLAYER_AIR[i][j]):
                        if not gap_ok and in_gap_band:
                            gap_c.append(pt)
                    else:
                        blk_c.append(pt)
            return _format_cell_issue(tot_c, gap_tot, gap_c, blk_c)

        def _check_apron_leg_rect(rx0, ry0, rx1, ry1, ze, gx0, gy0, gx1, gy1):
            tot_c = gap_tot = 0
            blk_c, gap_c = [], []
            for i in range(max(0, int(math.floor((rx0 - XMIN) / C))), min(NX, int(math.ceil((rx1 - XMIN) / C)))):
                cx_ = XMIN + i * C + C / 2.0
                if not (rx0 - 1e-6 <= cx_ <= rx1 + 1e-6):
                    continue
                for j in range(max(0, int(math.floor((ry0 - YMIN) / C))), min(NY, int(math.ceil((ry1 - YMIN) / C)))):
                    cy_ = YMIN + j * C + C / 2.0
                    if not (ry0 - 1e-6 <= cy_ <= ry1 + 1e-6):
                        continue
                    tot_c += 1
                    in_gap_band = (gx0 - 1e-6 <= cx_ <= gx1 + 1e-6 and gy0 - 1e-6 <= cy_ <= gy1 + 1e-6)
                    if in_gap_band:
                        gap_tot += 1
                    if any(abs(a - ze) <= step_h and b - a > head_h for a, b in PLAYER_AIR[i][j]):
                        continue
                    pt = (XMIN + i * C, YMIN + j * C)
                    if any(a < ze - step_h and b > ze + head_h for a, b in PLAYER_AIR[i][j]):
                        if not gap_ok and in_gap_band:
                            gap_c.append(pt)
                    else:
                        blk_c.append(pt)
            return _format_cell_issue(tot_c, gap_tot, gap_c, blk_c)

        def _check_apron_end(ex, ey, ox, oy, ze, block_depth):
            p_a = (ex - lx * hw, ey - ly * hw)
            p_b = (ex + lx * hw, ey + ly * hw)
            x_lo, x_hi = min(p_a[0], p_b[0]), max(p_a[0], p_b[0])
            y_lo, y_hi = min(p_a[1], p_b[1]), max(p_a[1], p_b[1])
            sx = 1 if ox > 0 else -1
            sy = 1 if oy > 0 else -1
            cx_edge = x_hi if sx > 0 else x_lo
            cy_edge = y_hi if sy > 0 else y_lo
            # First grid line strictly past the apron's 'diag' stand-in cells (_overlaps eps=0.5)
            x_g = math.ceil((cx_edge - 0.5) / C) * C if sx > 0 else math.floor((cx_edge + 0.5) / C) * C
            y_g = math.ceil((cy_edge - 0.5) / C) * C if sy > 0 else math.floor((cy_edge + 0.5) / C) * C
            gx0, gx1 = (x_g, x_g + C) if sx > 0 else (x_g - C, x_g)
            bx0, bx1 = (x_g, x_g + block_depth) if sx > 0 else (x_g - block_depth, x_g)
            leg_x = _check_apron_leg_rect(bx0, y_lo, bx1, y_hi, ze, gx0, y_lo, gx1, y_hi)
            gy0, gy1 = (y_g, y_g + C) if sy > 0 else (y_g - C, y_g)
            by0, by1 = (y_g, y_g + block_depth) if sy > 0 else (y_g - block_depth, y_g)
            leg_y = _check_apron_leg_rect(x_lo, by0, x_hi, by1, ze, x_lo, gy0, x_hi, gy1)
            if leg_x is None or leg_y is None:
                return None
            return f'neither apron leg meets floor (x-leg: {leg_x}; y-leg: {leg_y})'

        foot_issue = (
            _check_apron_end(ax0, ay0, -fx, -fy, z0, 32.0)
            if apron_foot else _check_diag_end(-32.0, 0.0, z0, -16.0, 0.0)
        )
        if foot_issue:
            msg = f'diag_ramp foot ({ax0:.0f},{ay0:.0f})->({ax1:.0f},{ay1:.0f}) @ {z0}: {foot_issue}'
            foot_bad.append(msg)
            diag_ramp_bad.append(msg)
        if z1 is not None:
            head_issue = (
                _check_apron_end(ax1, ay1, fx, fy, z1, 16.0)
                if apron_head else _check_diag_end(L, L + 16.0, z1, L, L + 16.0)
            )
            if head_issue:
                diag_ramp_bad.append(f'diag_ramp head ({ax0:.0f},{ay0:.0f})->({ax1:.0f},{ay1:.0f}) @ {z1}: {head_issue}')

    def wall_at(i, j, z):
        if not (0 <= i < NX and 0 <= j < NY):
            return True
        return not any(a <= z + step_h and b > z + head_h for a, b in PLAYER_AIR[i][j])

    prisms_slot = []
    for pr_ in (d.get('prisms') or ()):
        pts_ = pr_[0]
        if len(pts_) < 3:
            continue
        area2 = sum(
            pts_[k_][0] * pts_[(k_ + 1) % len(pts_)][1] - pts_[(k_ + 1) % len(pts_)][0] * pts_[k_][1]
            for k_ in range(len(pts_))
        )
        ccw = list(reversed(pts_)) if area2 < 0.0 else pts_
        prisms_slot.append((
            ccw, pr_[1], pr_[2],
            min(p_[0] for p_ in ccw), max(p_[0] for p_ in ccw),
            min(p_[1] for p_ in ccw), max(p_[1] for p_ in ccw),
        ))
    clips_slot = d.get('clips') or ()
    buttresses_slot = [b for b in (d.get('buttresses') or ()) if len(b) >= 8 and b[7]]
    _non_diag_air_cache = {}

    def _non_diag_wall_at(ni, nj, z):
        if not (0 <= ni < NX and 0 <= nj < NY):
            return True
        key = (ni, nj)
        spans = _non_diag_air_cache.get(key)
        if spans is None:
            segs = sorted((a, b) for a, b, m in cols[ni][nj] if m != 'diag')
            col_a, cur_z = [], BOT
            for a, b in segs:
                if a > cur_z:
                    col_a.append((cur_z, a))
                cur_z = max(cur_z, b)
            if cur_z < TOP:
                col_a.append((cur_z, TOP))
            if clips_slot:
                col_a = build_player_air([[col_a]], clips_slot, XMIN + ni * C, YMIN + nj * C, C, 1, 1)[0][0]
            spans = col_a
            _non_diag_air_cache[key] = spans
        if not any(a <= z + step_h and b > z + head_h for a, b in spans):
            return True
        if buttresses_slot:
            cx0_, cy0_ = XMIN + ni * C, YMIN + nj * C
            cx1_, cy1_ = cx0_ + C, cy0_ + C
            for b_ in buttresses_slot:
                br_, _sd, bz0_, bz1_ = b_[0], b_[1], b_[2], b_[3]
                if (bz0_ <= z + head_h and bz1_ > z + step_h
                        and br_[0] < cx1_ - 1e-6 and br_[2] > cx0_ + 1e-6
                        and br_[1] < cy1_ - 1e-6 and br_[3] > cy0_ + 1e-6):
                    return True
        return False

    def _box_hits_poly(pts, minx, maxx, miny, maxy, x0, y0, x1, y1):
        """True when a convex CCW polygon and an axis-aligned box overlap (touching is clear)."""
        if maxx <= x0 + 0.05 or minx >= x1 - 0.05 or maxy <= y0 + 0.05 or miny >= y1 - 0.05:
            return False
        n_ = len(pts)
        for k_ in range(n_):
            (ax, ay), (bx, by) = pts[k_], pts[(k_ + 1) % n_]
            ex, ey = bx - ax, by - ay
            ln = math.hypot(ex, ey)
            if ln and min((qx - ax) * ey - (qy - ay) * ex for qx in (x0, x1) for qy in (y0, y1)) >= -0.05 * ln:
                return False
        return True

    def _slot_clear_by_prisms(i, j, z, di, dj):
        if not prisms_slot:
            return False
        w_lo = _non_diag_wall_at(i - di, j - dj, z)
        w_hi = _non_diag_wall_at(i + di, j + dj, z)
        if w_lo and w_hi:
            return False
        # Axial width alone overstates a diagonal gap (a 24u-wide 45-degree corridor spans 34u along
        # x), so ask whether the player's 32x32 box really fits somewhere over this cell's centre.
        cx, cy = XMIN + i * C + C / 2.0, YMIN + j * C + C / 2.0
        near = [pr_ for pr_ in prisms_slot
                if pr_[1] <= z + head_h and pr_[2] > z + step_h
                and pr_[3] < cx + 2 * C and pr_[4] > cx - 2 * C
                and pr_[5] < cy + 2 * C and pr_[6] > cy - 2 * C]
        walls = [(XMIN + a_ * C, YMIN + b_ * C) for a_ in range(i - 2, i + 3) for b_ in range(j - 2, j + 3)
                 if _non_diag_wall_at(a_, b_, z)]
        for ox in range(-C, C + 1, 2):
            for oy in range(-C, C + 1, 2):
                x0, y0, x1, y1 = cx + ox - C, cy + oy - C, cx + ox + C, cy + oy + C
                if any(wx < x1 - 1e-6 and wx + C > x0 + 1e-6 and wy < y1 - 1e-6 and wy + C > y0 + 1e-6
                       for wx, wy in walls):
                    continue
                if not any(_box_hits_poly(pr_[0], pr_[3], pr_[4], pr_[5], pr_[6], x0, y0, x1, y1) for pr_ in near):
                    return True
        return False

    slots = set()
    for (i, j, z) in nodes:
        if any(
            wall_at(i + di, j + dj, z) and wall_at(i - di, j - dj, z)
            and not _slot_clear_by_prisms(i, j, z, di, dj)
            for di, dj in ((1, 0), (0, 1))
        ):
            slots.add((XMIN + i * C, YMIN + j * C, z))
    n_feet = len(d.get('feet', [])) + len(diag_ramps)
    out('stair feet: ' + (f'{len(foot_bad)} PROBLEMS' if foot_bad else f'all {n_feet} clear'))
    for t in foot_bad:
        out('  - ' + t)

    # ---------------------------------------------------------------- recorded stairs walkability
    def _stair_bfs_dist(sources, targets):
        if not sources or not targets:
            return None
        target_set = set(targets)
        seen_s = {}
        dq = deque()
        for s in sources:
            if s in target_set:
                return 0
            if s not in seen_s:
                seen_s[s] = 0
                dq.append(s)
        while dq:
            u = dq.popleft()
            du = seen_s[u]
            for v in _neighbours_walk(u, step_h):
                if abs(v[2] - u[2]) > step_h:
                    continue
                if v in target_set:
                    return (du + 1) * C
                if v not in seen_s:
                    seen_s[v] = du + 1
                    dq.append(v)
        return None

    blocked_stairs = []
    stairs_checked = 0
    for entry in d.get('stairs', []):
        if not isinstance(entry, (list, tuple)) or len(entry) < 4:
            continue
        r = entry[0]
        if not isinstance(r, (list, tuple)) or len(r) != 4:
            continue
        axis = entry[1]
        if axis not in ('x', 'y'):
            continue
        x0s, y0s, x1s, y1s = map(int, r)
        z_from, z_to = int(entry[2]), int(entry[3])
        rev = bool(entry[4]) if len(entry) >= 5 else False
        run = int(entry[5]) if len(entry) >= 6 else 32
        stair_len = (x1s - x0s) if axis == 'x' else (y1s - y0s)
        if stair_len <= 0 or z_to <= z_from or run <= 0:
            continue
        stairs_checked += 1
        max_dist = 2 * (stair_len + 64)
        top_span = min(stair_len, max(run, 32))
        if axis == 'x':
            foot_rect = (x1s, y0s, x1s + 32, y1s) if rev else (x0s - 32, y0s, x0s, y1s)
            top_rect = (x0s, y0s, x0s + top_span, y1s) if rev else (x1s - top_span, y0s, x1s, y1s)
        else:
            foot_rect = (x0s, y1s, x1s, y1s + 32) if rev else (x0s, y0s - 32, x1s, y0s)
            top_rect = (x0s, y0s, x1s, y0s + top_span) if rev else (x0s, y1s - top_span, x1s, y1s)
        foot_nodes = [
            (int((x - XMIN) // C), int((y - YMIN) // C), z_from)
            for x in range(foot_rect[0], foot_rect[2], C)
            for y in range(foot_rect[1], foot_rect[3], C)
            if (int((x - XMIN) // C), int((y - YMIN) // C), z_from) in nodes
        ]
        top_nodes = [
            (int((x - XMIN) // C), int((y - YMIN) // C), z_to)
            for x in range(top_rect[0], top_rect[2], C)
            for y in range(top_rect[1], top_rect[3], C)
            if (int((x - XMIN) // C), int((y - YMIN) // C), z_to) in nodes
        ]
        up_dist = _stair_bfs_dist(foot_nodes, top_nodes)
        down_dist = _stair_bfs_dist(top_nodes, foot_nodes)
        reasons = []
        # Verify every step cell across the stair's full width still has visible solid
        # tread geometry in pre-CLIP `AIR` (catches later `carve()` overlapping earlier
        # `stairs(..., clip=True)` or carving holes inside flanking uncarved steps).
        dz_s = z_to - z_from
        n_steps = dz_s // 16 if (dz_s > 0 and dz_s % 16 == 0) else 0
        if n_steps > 0 and stair_len == n_steps * run:
            carved_cells = []
            carved_steps = set()
            total_step_cells = 0
            for k in range(n_steps):
                h_step = z_from + 16 * ((n_steps - k) if rev else (k + 1))
                if axis == 'x':
                    sx0, sy0, sx1, sy1 = x0s + run * k, y0s, x0s + run * (k + 1), y1s
                else:
                    sx0, sy0, sx1, sy1 = x0s, y0s + run * k, x1s, y0s + run * (k + 1)
                ci0 = max(0, int(math.floor((sx0 - XMIN) / C)))
                ci1 = min(NX, int(math.ceil((sx1 - XMIN) / C)))
                cj0 = max(0, int(math.floor((sy0 - YMIN) / C)))
                cj1 = min(NY, int(math.ceil((sy1 - YMIN) / C)))
                for ci in range(ci0, ci1):
                    cx_m = XMIN + ci * C + 0.5 * C
                    if not (sx0 <= cx_m < sx1):
                        continue
                    for cj in range(cj0, cj1):
                        cy_m = YMIN + cj * C + 0.5 * C
                        if not (sy0 <= cy_m < sy1):
                            continue
                        total_step_cells += 1
                        if any(a < h_step - 0.5 and b > h_step - 0.5 for a, b in AIR[ci][cj]):
                            carved_cells.append((XMIN + ci * C, YMIN + cj * C, k, h_step))
                            carved_steps.add(k)
            if carved_cells:
                step_list = sorted(carved_steps)
                step_s = (f'{step_list[0]}..{step_list[-1]}'
                          if len(step_list) > 2 and step_list[-1] - step_list[0] + 1 == len(step_list)
                          else ','.join(str(s) for s in step_list[:6]) + ('...' if len(step_list) > 6 else ''))
                ex_x, ex_y, _ex_k, ex_h = carved_cells[0]
                reasons.append(
                    f'{len(carved_cells)}/{total_step_cells} step cell(s) carved away in visual geometry '
                    f'(step(s) {step_s}; e.g. ({ex_x},{ex_y}) missing solid at z={ex_h})'
                )
        if not foot_nodes:
            reasons.append(f'no walkable floor at foot (z={z_from})')
        if not top_nodes:
            reasons.append(f'no walkable floor at top step (z={z_to})')
        if foot_nodes and top_nodes:
            if up_dist is None:
                reasons.append('no walk path foot -> top')
            elif up_dist > max_dist:
                reasons.append(f'foot -> top {up_dist}u detour (limit {max_dist}u)')
            if down_dist is None:
                reasons.append('no walk path top -> foot')
            elif down_dist > max_dist:
                reasons.append(f'top -> foot {down_dist}u detour (limit {max_dist}u)')
        if reasons:
            dir_s = ('-' if rev else '+') + axis
            blocked_stairs.append(
                f'stair ({x0s}, {y0s})..({x1s}, {y1s}) {dir_s} z={z_from}->{z_to} '
                f'(len {stair_len}u, run {run}u): ' + '; '.join(reasons)
            )
    if stairs_checked:
        if blocked_stairs:
            out(f'BLOCKED STAIRS: {len(blocked_stairs)} of {stairs_checked} stair(s) not walkable:')
            for st in blocked_stairs:
                out('  - ' + st)
        else:
            out(f'stairs: all {stairs_checked} walkable')

    # ---------------------------------------------------------------- recorded axial ramps walkability
    blocked_ramps = []
    ramps_checked = 0
    for entry in d.get('ramps', []):
        if not isinstance(entry, (list, tuple)) or len(entry) < 5:
            continue
        r = entry[0]
        if not isinstance(r, (list, tuple)) or len(r) != 4:
            continue
        axis = entry[1]
        if axis not in ('x', 'y'):
            continue
        sg = int(entry[2])
        if sg == 0:
            continue
        x0r, y0r, x1r, y1r = map(int, r)
        z0, z1 = int(entry[3]), int(entry[4])
        ramp_len = (x1r - x0r) if axis == 'x' else (y1r - y0r)
        if ramp_len <= 0 or z1 <= z0:
            continue
        ramps_checked += 1
        rev = sg < 0
        max_dist = 2 * (ramp_len + 64)
        top_in = min(ramp_len, C)
        if axis == 'x':
            foot_rect = (x1r, y0r, x1r + 32, y1r) if rev else (x0r - 32, y0r, x0r, y1r)
            outer_head_rect = (x0r - 32, y0r, x0r, y1r) if rev else (x1r, y0r, x1r + 32, y1r)
            adj_head_rect = (x0r - C, y0r, x0r, y1r) if rev else (x1r, y0r, x1r + C, y1r)
            inner_head_rect = (x0r, y0r, x0r + top_in, y1r) if rev else (x1r - top_in, y0r, x1r, y1r)
        else:
            foot_rect = (x0r, y1r, x1r, y1r + 32) if rev else (x0r, y0r - 32, x1r, y0r)
            outer_head_rect = (x0r, y0r - 32, x1r, y0r) if rev else (x0r, y1r, x1r, y1r + 32)
            adj_head_rect = (x0r, y0r - C, x1r, y0r) if rev else (x0r, y1r, x1r, y1r + C)
            inner_head_rect = (x0r, y0r, x1r, y0r + top_in) if rev else (x0r, y1r - top_in, x1r, y1r)
        foot_nodes = [
            (int((x - XMIN) // C), int((y - YMIN) // C), z0)
            for x in range(foot_rect[0], foot_rect[2], C)
            for y in range(foot_rect[1], foot_rect[3], C)
            if (int((x - XMIN) // C), int((y - YMIN) // C), z0) in nodes
        ]
        head_nodes = [
            (int((x - XMIN) // C), int((y - YMIN) // C), z1)
            for x in range(outer_head_rect[0], outer_head_rect[2], C)
            for y in range(outer_head_rect[1], outer_head_rect[3], C)
            if (int((x - XMIN) // C), int((y - YMIN) // C), z1) in nodes
        ]
        # Only fall back to the top 16u row inside the ramp when there is no continuous
        # 32u-deep z1 landing immediately past the high edge (true side-exit ramps whose
        # high edge meets a wall, drop, or shallow 16u wall recess). Requiring z1 floor in
        # both adj_head_rect (0..16u) and the next 16u row out (16..32u) avoids mistaking
        # either an unrelated room behind a 16u wall or a shallow 16u low recess for an
        # outer landing, while still catching low headers over a straight-through landing.
        # Measure inner top-row headroom against the real BSP crest z1 (b > z1 + head_h),
        # not the lower stepped grid cell a.
        def _z1_floor(x, y):
            i, j = int((x - XMIN) // C), int((y - YMIN) // C)
            return 0 <= i < NX and 0 <= j < NY and any(a == z1 for a, _b in PLAYER_AIR[i][j])
        _ox = (-C if rev else C) if axis == 'x' else 0
        _oy = 0 if axis == 'x' else (-C if rev else C)
        outer_floor = any(
            _z1_floor(x, y) and _z1_floor(x + _ox, y + _oy)
            for x in range(adj_head_rect[0], adj_head_rect[2], C)
            for y in range(adj_head_rect[1], adj_head_rect[3], C)
        )
        if not outer_floor:
            head_lo = max(z0 + 1, z1 - step_h)
            for x in range(inner_head_rect[0], inner_head_rect[2], C):
                i = int((x - XMIN) // C)
                if not (0 <= i < NX):
                    continue
                for y in range(inner_head_rect[1], inner_head_rect[3], C):
                    j = int((y - YMIN) // C)
                    if not (0 <= j < NY):
                        continue
                    for a, b in PLAYER_AIR[i][j]:
                        if head_lo <= a <= z1 and b > z1 + head_h and (i, j, a) in nodes:
                            head_nodes.append((i, j, a))
        expects_standin = ramp_len > C and int(z0 + (z1 - z0) * (ramp_len - C) / ramp_len) > z0
        has_ramp_standin = (not expects_standin) or any(
            m == 'ramp' and b > z0 and a < z1
            for x in range(x0r, x1r, C)
            for y in range(y0r, y1r, C)
            if 0 <= int((x - XMIN) // C) < NX and 0 <= int((y - YMIN) // C) < NY
            for a, b, m in cols[int((x - XMIN) // C)][int((y - YMIN) // C)]
        )
        up_dist = _stair_bfs_dist(foot_nodes, head_nodes)
        down_dist = _stair_bfs_dist(head_nodes, foot_nodes)
        reasons = []
        if not foot_nodes:
            reasons.append(f'no walkable floor at foot (z={z0})')
        if not head_nodes:
            reasons.append(f'no walkable floor at top (z={z1})')
        if foot_nodes and head_nodes:
            walk_bad = (
                up_dist is None or up_dist > max_dist
                or down_dist is None or down_dist > max_dist
            )
            if walk_bad and not has_ramp_standin:
                reasons.append('ramp stand-in overwritten (carve after ramp?)')
            else:
                if up_dist is None:
                    reasons.append('no walk path foot -> top')
                elif up_dist > max_dist:
                    reasons.append(f'foot -> top {up_dist}u detour (limit {max_dist}u)')
                if down_dist is None:
                    reasons.append('no walk path top -> foot')
                elif down_dist > max_dist:
                    reasons.append(f'top -> foot {down_dist}u detour (limit {max_dist}u)')
        elif reasons and not has_ramp_standin:
            reasons.append('ramp stand-in overwritten (carve after ramp?)')
        if reasons:
            dir_s = ('+' if sg > 0 else '-') + axis
            blocked_ramps.append(
                f'ramp ({x0r}, {y0r})..({x1r}, {y1r}) {dir_s} z={z0}->{z1} '
                f'(len {ramp_len}u): ' + '; '.join(reasons)
            )
    if ramps_checked:
        if blocked_ramps:
            out(f'BLOCKED RAMPS: {len(blocked_ramps)} of {ramps_checked} ramp(s) not walkable:')
            for rm in blocked_ramps:
                out('  - ' + rm)
        else:
            out(f'ramps: all {ramps_checked} walkable')
    if diag_ramps:
        if diag_ramp_bad:
            out(f'DIAG RAMP CONTINUITY: {len(diag_ramp_bad)} PROBLEM(s) across {len(diag_ramps)} diag_ramp(s):')
            for dr_msg in diag_ramp_bad:
                out('  - ' + dr_msg)
        else:
            out(f'diag ramps: all {len(diag_ramps)} continuous (foot & head)')
    out('16-unit slots: ' + (f'{len(slots)} PROBLEM cells, e.g. {sorted(slots)[:6]}' if slots else 'none'))

    # ---------------------------------------------------------------- deceptive sub-hull vertical openings
    vertical_openings = check_vertical_openings(d, PLAYER_AIR, reach, water_nodes, game=gname)
    if not is_q2:
        if vertical_openings:
            out(f'DECEPTIVE VERTICAL OPENINGS: {len(vertical_openings)} wide sub-hull opening(s) '
                f'({DECEPTIVE_VOPEN_MIN}..{head_h}u, blocks hull 1):')
            for vo in vertical_openings:
                loc = (f"x={vo['x0']}, y {vo['y0']}..{vo['y1']}" if vo['x0'] == vo['x1'] else
                       f"y={vo['y0']}, x {vo['x0']}..{vo['x1']}" if vo['y0'] == vo['y1'] else
                       f"x {vo['x0']}..{vo['x1']}, y {vo['y0']}..{vo['y1']}")
                out(f"  - {loc} ({vo['span']}u wide), z {vo['z0']}..{vo['z1']} "
                    f"({vo['clearance']}u clear, {vo['kind']}) — "
                    f"raise headroom to >=64u or lower lintel/sill to <=36u")
        else:
            out(f'vertical openings ({DECEPTIVE_VOPEN_MIN}..{head_h}u): none')

    # ---------------------------------------------------------------- prism separation
    prisms = d.get('prisms', [])
    prism_bad = check_prism_separation(d, AIR, min_sep=min_prism_sep)
    if not prisms:
        out(f'prism separation (< {min_prism_sep:g}): none (no prisms)')
    elif prism_bad:
        out(f'prism separation (< {min_prism_sep:g}): {len(prism_bad)} PROBLEMS')
        for p in prism_bad:
            out('  - ' + p)
    else:
        out(f'prism separation (< {min_prism_sep:g}): all {len(prisms)} clear')

    # ---------------------------------------------------------------- blind pockets
    pocket_pois = race_poi_cells if mode == 'race' else (sp_poi_cells if mode == 'sp' else ())
    pockets = check_pockets(d, reach, active_neigh, jump_step=jump_h, extra_pois=pocket_pois) if reach else []
    if not pockets:
        out('blind pockets (depth > width, no item/spawn): none')
    else:
        out(f'BLIND POCKETS: {len(pockets)} empty dead-end(s) deeper than their opening is wide:')
        for pk in pockets:
            zr = f"{pk['zlo']}" if pk['zlo'] == pk['zhi'] else f"{pk['zlo']}..{pk['zhi']}"
            out(f"  - floor {zr}: x {pk['x0']}..{pk['x1']}, y {pk['y0']}..{pk['y1']} "
                f"(depth {pk['depth']} > opening {pk['width']}, {pk['cells']} cells)")

    # ---------------------------------------------------------------- floating structural solids
    floating_solids = check_floating_solids(d, mode=mode)
    if not floating_solids:
        out('floating structural solids: none')
    else:
        out(f'FLOATING SOLIDS: {len(floating_solids)} unsupported structural solid component(s):')
        for fs in floating_solids:
            mlabel = '/'.join(fs['mats'])
            out(f"  - x {fs['x0']}..{fs['x1']}, y {fs['y0']}..{fs['y1']}, "
                f"z {fs['z0']}..{fs['z1']} ({fs['cells']} cells, mat={mlabel})")

    # ---------------------------------------------------------------- invisible floating CLIP floors
    floating_clips = check_floating_clips(d, AIR, reach, step_h=step_h)
    if d.get('clips'):
        if not floating_clips:
            out('floating clip floors: none')
        else:
            out(f'FLOATING CLIP FLOORS: {len(floating_clips)} invisible walkable CLIP floor(s) over >{FLOATING_CLIP_MAX_GAP}u visual air:')
            for fc in floating_clips:
                zr = f"{fc['zlo']}" if fc['zlo'] == fc['zhi'] else f"{fc['zlo']}..{fc['zhi']}"
                out(f"  - z {zr}: x {fc['x0']}..{fc['x1']}, y {fc['y0']}..{fc['y1']} "
                    f"({fc['area']} sq units, max {fc['max_gap']:g}u over visual air)")

    # ---------------------------------------------------------------- trusses & buttresses backing
    arch_backing_bad = check_arch_backing(d)
    if d.get('trusses') or d.get('buttresses'):
        if arch_backing_bad:
            out(f'TRUSSES/BUTTRESSES: {len(arch_backing_bad)} PROBLEM(s):')
            for ab in arch_backing_bad:
                out('  - ' + ab)
        else:
            out(f"trusses/buttresses: all {len(d.get('trusses', []))} truss(es), "
                f"{len(d.get('buttresses', []))} buttress(es) backed")

    # ---------------------------------------------------------------- arch_door trim floor clearance
    arch_trim_bad = check_arch_trims(d, game=gname)
    if d.get('arch_trims'):
        if arch_trim_bad:
            out(f'ARCH TRIMS: {len(arch_trim_bad)} PROBLEM(s):')
            for at in arch_trim_bad:
                out('  - ' + at)
        else:
            out(f"arch trims: all {len(d['arch_trims'])} clear")

    # ---------------------------------------------------------------- panel() decals clearance
    panel_problems = check_panels(d)
    if d.get('decals'):
        if panel_problems:
            out(f'PANELS: {len(panel_problems)} PROBLEM(s):')
            for pm in panel_problems:
                out('  - ' + pm)
        else:
            out(f"panels: all {len(d['decals'])} clear")

    # ---------------------------------------------------------------- uncontained liquid() vertical faces
    uncontained_liquids = check_liquids(d, game=gname)
    if d.get('liquids'):
        if uncontained_liquids:
            out(f'UNCONTAINED LIQUIDS: {len(uncontained_liquids)} vertical liquid face(s) bordering open air:')
            for ul in uncontained_liquids:
                out('  - ' + ul)
        else:
            out(f"liquids: all {len(d['liquids'])} contained")

    # ---------------------------------------------------------------- vertical sky drop-curtains
    sky_curtains = check_sky_curtains(d)
    has_sky_cells = any(
        m == 'sky'
        for i in range(NX) for j in range(NY) for _a, _b, m in cols[i][j]
    )
    if sky_curtains:
        out(f'SKY CURTAINS: {len(sky_curtains)} vertical sky step(s) bordering taller adjacent air:')
        for sc in sky_curtains:
            kind = f"taller sky ceiling z={sc['adj_ceil']}" if sc['adj_sky'] else f"indoor ceiling z={sc['adj_ceil']}"
            out(f"  - {sc['axis']}={sc['plane']} (facing {sc['facing']}), "
                f"{sc['span_axis']} {sc['span0']}..{sc['span1']}, "
                f"z {sc['z0']}..{sc['z1']} ({sc['z1'] - sc['z0']}u tall, {kind})")
    elif has_sky_cells:
        out('sky curtains: none')

    # ---------------------------------------------------------------- cross-team symmetry themes
    team_sym_bad = check_team_symmetry(d)
    if team_sym_bad:
        out(f'TEAM SYMMETRY: {len(team_sym_bad)} cross-team theme leak(s):')
        for ts_msg in team_sym_bad:
            out('  - ' + ts_msg)
    elif d.get('team_pair') or (d.get('sym') in ('mirror', 'rotate') and d.get('team_spawns')):
        out('team symmetry: clean (no cross-team theme leaks)')

    # ---------------------------------------------------------------- monsters (hull-1 / hull-2 clearance)
    monster_problems = check_monsters(d, PLAYER_AIR, liq_cols)
    if d.get('monsters'):
        if monster_problems:
            out(f'MONSTER PROBLEMS ({len(monster_problems)}):')
            for mp_msg in monster_problems:
                out('  - ' + mp_msg)
        else:
            out(f"monsters: all {len(d['monsters'])} clear")

    if mode == 'sp':
        def _in_secret_alcove(ix, iy, iz, _sbit):
            if not sp_secret_alcove_cells:
                return False
            ci, cj = int((ix - XMIN) // C), int((iy - YMIN) // C)
            return any((ci + di, cj + dj, iz) in sp_secret_alcove_cells for di in (-1, 0) for dj in (-1, 0))

        sp_budget = compute_sp_budget_from_json(
            d, secret_item_fn=_in_secret_alcove, target_profile=sp_budget_profile,
        )
        for bline in format_sp_budget(sp_budget):
            out(bline)
        for bnote in sp_budget['notes']:
            out('  note: ' + bnote)

    mechanics_notes = []
    mechanics_bad = check_mechanics(
        d, game=gname,
        sp_elevated_tele_ok=(sp_elevated_tele_ok if mode == 'sp' else None),
        air=AIR, player_air=PLAYER_AIR,
        mode=mode,
        notes=mechanics_notes,
    )
    out('runtime mechanics: ' + (f'{len(mechanics_bad)} PROBLEMS' if mechanics_bad else 'clear (authoring-grid checks)'))
    for finding in mechanics_bad:
        out('  - ' + finding)
    for note in mechanics_notes:
        out('  note: ' + note)
    if d.get('movers'):
        if mode != 'sp':
            out('NOT SIMULATED: runtime movers are absent from this static reachability graph; test activation, waiting and riding in-client')
        else:
            unmodeled = sorted({m.get('classname', '') for m in d['movers']
                                if m.get('classname', '') not in ('func_door', 'func_door_secret', 'func_plat', 'func_button', 'func_episodegate', 'func_bossgate')})
            if unmodeled:
                out(f"NOT SIMULATED: {', '.join(unmodeled)} mover(s) are absent from SP reachability; test activation and riding in-client")

    zf_warns = list(d.get('zone_floor_warnings') or [])
    if zf_warns:
        out(f'ZONE_FLOOR WARNINGS: {len(zf_warns)} theme(s) anchored by a smaller carve:')
        for msg in zf_warns:
            out('  - ' + msg)

    wiring_warns = list(d.get('wiring_warnings') or [])
    if wiring_warns:
        out(f'WIRING WARNINGS ({len(wiring_warns)}):')
        for msg in wiring_warns:
            out('  - ' + msg)

    stair_warns = list(d.get('stair_warnings') or [])
    if stair_warns:
        out(f'STAIR WARNINGS ({len(stair_warns)}):')
        for msg in stair_warns:
            out('  - ' + msg)

    if push_warnings:
        out(f'PUSH VOLUME WARNINGS ({len(push_warnings)}):')
        for msg in push_warnings:
            out('  - ' + msg)

    rotunda_warns = list(d.get('rotunda_warnings') or [])
    if rotunda_warns:
        out(f'ROTUNDA WARNINGS ({len(rotunda_warns)}):')
        for msg in rotunda_warns:
            out('  - ' + msg)

    blockout_warns = check_blockout_textures(d)
    if blockout_warns:
        out(f'LEFTOVER BLOCKOUT TEXTURES ({len(blockout_warns)} warning(s) — mixed custom + blockout textures):')
        for msg in blockout_warns:
            out('  - ' + msg)

    return dict(
        game=gname,
        mode=mode,
        qw_coord_bounds_exceeded=qw_coord_bounds_exceeded,
        race_routes=race_route_reports,
        race_problems=race_problems,
        sp_problems=sp_problems,
        sp_notes=sp_notes,
        sp_budget=sp_budget,
        sp_gravity=sp_gravity,
        sp_spawn_drops=sp_spawn_drops,
        monster_problems=monster_problems,
        wiring_warnings=wiring_warns,
        mechanics=mechanics_bad,
        mechanics_notes=mechanics_notes,
        problems=problems,
        item_problems=iprob,
        traps=trap_groups,
        stair_feet=foot_bad,
        blocked_stairs=blocked_stairs,
        blocked_ramps=blocked_ramps,
        diag_ramps=diag_ramp_bad,
        slots=sorted(slots),
        vertical_openings=vertical_openings,
        prism_separation=prism_bad,
        pockets=pockets,
        floating_solids=floating_solids,
        floating_clips=floating_clips,
        arch_backing=arch_backing_bad,
        arch_trims=arch_trim_bad,
        panel_problems=panel_problems,
        uncontained_liquids=uncontained_liquids,
        sky_curtains=sky_curtains,
        team_symmetry=team_sym_bad,
        zone_floor_warnings=zf_warns,
        stair_warnings=stair_warns,
        push_warnings=push_warnings,
        rotunda_warnings=rotunda_warns,
        blockout_warnings=blockout_warns,
        env=dict(
            d=d, C=C, XMIN=XMIN, YMIN=YMIN, NX=NX, NY=NY, BOT=BOT, TOP=TOP,
            cols=cols, AIR=AIR, PLAYER_AIR=PLAYER_AIR, solid_at=solid_at, nodes=nodes, water_nodes=water_nodes,
            neighbours=neighbours, bfs=bfs, spawns=spawns, snodes=snodes,
            reach=reach, r0=r0, TELEPORTS=TELEPORTS,
        ),
    )


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    usage = 'usage: check.py <map.json> [--min-prism-sep 64] [--game q1|q2] [--mode arena|race|sp] [--race-max-gap 256] [--gravity 800] [--allow-lock-bypass] [--sp-budget-profile standalone|carryover]'
    if '-h' in args or '--help' in args:
        print(usage)
        if __doc__:
            print()
            print(__doc__.strip())
        sys.exit(0)
    min_prism_sep = DEFAULT_MIN_PRISM_SEP
    game = None
    mode = 'arena'
    race_max_gap = DEFAULT_RACE_MAX_GAP
    gravity = None
    allow_lock_bypass = False
    sp_budget_profile = 'standalone'
    if '--min-prism-sep' in args:
        idx = args.index('--min-prism-sep')
        min_prism_sep = float(args[idx + 1])
        del args[idx:idx + 2]
    if '--game' in args:
        idx = args.index('--game')
        game = args[idx + 1]
        del args[idx:idx + 2]
    if '--mode' in args:
        idx = args.index('--mode')
        mode = args[idx + 1]
        del args[idx:idx + 2]
    if '--race-max-gap' in args:
        idx = args.index('--race-max-gap')
        race_max_gap = float(args[idx + 1])
        del args[idx:idx + 2]
    if '--gravity' in args:
        idx = args.index('--gravity')
        gravity = float(args[idx + 1])
        del args[idx:idx + 2]
    while '--allow-lock-bypass' in args:
        args.remove('--allow-lock-bypass')
        allow_lock_bypass = True
    if '--sp-budget-profile' in args:
        idx = args.index('--sp-budget-profile')
        sp_budget_profile = args[idx + 1]
        del args[idx:idx + 2]
    if not args:
        print(usage, file=sys.stderr)
        sys.exit(1)
    with open(args[0]) as fh:
        d = json.load(fh)
    map_name = os.path.splitext(os.path.basename(args[0]))[0]
    try:
        return check_map(d, min_prism_sep=min_prism_sep, game=game, mode=mode, race_max_gap=race_max_gap,
                         gravity=gravity, map_name=map_name, allow_lock_bypass=allow_lock_bypass,
                         sp_budget_profile=sp_budget_profile)
    except NotImplementedError as exc:
        print(f'error: {exc}', file=sys.stderr)
        sys.exit(2)


if globals().get('__name__') in ('__main__', None):
    _res = main()
    # Populate module-level globals when run via exec(open('check.py').read(), g)
    # (used by routes.py, sightlines.py, contact.py, pick_spawns*.py).
    globals().update(_res['env'])
