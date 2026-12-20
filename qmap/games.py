"""Per-game physics, bounding-box, weapon, item, and entity tables for qmap-ai-toolkit.

Stdlib-only (no numpy) so both full analyzers and standalone scripts (such as check.py)
can import it directly. Every numeric constant and entity rule cites the primary engine
or game-code source file and line checked in QUAKE2_SPIKE.md section 4:

- QuakeWorld: id-Software/Quake (QW/progs/items.qc, QW/progs/weapons.qc,
  QW/progs/client.qc, QW/client/pmove.c, QW/server/sv_init.c, QW/server/sv_phys.c,
  QW/server/world.c, QW/client/snd_dma.c).
- Quake 2: q2pro 601a8df (src/game/*.c, src/common/pmove/*.c, src/server/main.c) and
  id-Software/Quake-2 372afde (ctf/g_items.c, ctf/g_spawn.c, ctf/g_ctf.c, ctf/g_ctf.h).
"""
from dataclasses import dataclass, field
import math
from typing import Dict, FrozenSet, Optional, Tuple


@dataclass(frozen=True)
class BBox:
    """Axis-aligned 3D bounding box relative to entity origin."""

    mins: Tuple[float, float, float]
    maxs: Tuple[float, float, float]

    @property
    def width(self) -> float:
        return self.maxs[0] - self.mins[0]

    @property
    def depth(self) -> float:
        return self.maxs[1] - self.mins[1]

    @property
    def height(self) -> float:
        return self.maxs[2] - self.mins[2]


@dataclass(frozen=True)
class WeaponSpec:
    """Per-weapon combat numbers used by analyzers."""

    name: str
    classname: str
    damage: float
    damage_rand: float = 0.0
    splash_damage: float = 0.0
    splash_radius: float = 0.0
    speed: Optional[float] = None       # None = hitscan
    ammo_per_shot: int = 0
    ammo_type: Optional[str] = None
    timer: Optional[float] = None       # fuse time in seconds (grenades)
    range_max: Optional[float] = None   # hitscan range cap (e.g. QW LG)
    self_damage_scale: float = 0.5      # self-splash multiplier (QW combat.qc:271, Q2 g_combat.c:747)
    self_knockback_per_point: float = 0.0  # velocity delta per splash point on self (Q2 g_combat.c:607: 1600/200 = 8.0)
    source: str = ''


@dataclass(frozen=True)
class MoverSpec:
    """Per-mover runtime defaults and spawnflag bit meanings (e.g. id Q2 g_func.c)."""

    classname: str
    default_speed: float
    default_accel: Optional[float] = None     # None = equals effective speed
    default_decel: Optional[float] = None     # None = equals effective speed
    default_lip: Optional[float] = None
    default_wait: Optional[float] = None
    default_distance: Optional[float] = None  # degrees for func_door_rotating
    dm_speed_mult: float = 1.0                # Q2 func_door doubles speed in deathmatch (g_func.c:1776)
    spawnflag_bits: Dict[int, str] = field(default_factory=dict)
    source: str = ''


@dataclass(frozen=True)
class ItemSpec:
    """Multiplayer pickup specification.

    `amount` is what the pickup grants (HP, armor points, ammo count, or linked ammo
    box granted on weapon pickup in Q2; 1 for binary powerups/utilities).
    `respawn` is the explicit deathmatch respawn delay in seconds (NOT blindly copied
    from Q2's `gitem_t.quantity`, which means ammo-per-shot on weapons and ammo count
    on ammo boxes).
    """

    classname: str
    kind: str                           # 'weapon' | 'ammo' | 'armor' | 'health' | 'powerup' | 'utility' | 'flag' | 'tech'
    label: str
    amount: int
    respawn: float                      # seconds in standard deathmatch
    respawn_rule: str = 'fixed'         # 'fixed' | 'after_holder_at_or_below_100' | 'ctf_drop_return'
    ammo_type: Optional[str] = None     # linked ammo label for weapons
    armor_max: Optional[int] = None     # max armor count (Q2 armor tiers)
    armor_save: Optional[float] = None  # normal damage absorption fraction
    power_screen_save: Optional[float] = None  # Q2 power-screen absorption fraction
    big_amount: Optional[int] = None    # QW spawnflags & 1 big ammo box amount
    ctf_only: bool = False
    source: str = ''


@dataclass(frozen=True)
class EntitySpec:
    """Spawn, teleporter, or movement-trigger entity metadata."""

    classname: str
    role: str                           # 'spawn' | 'team_spawn' | 'teleporter_trigger' | 'teleporter_dest' | 'push_trigger'
    is_brush: bool = False
    bbox: Optional[BBox] = None
    trigger_bbox: Optional[BBox] = None
    dest_z_offset: float = 0.0
    hold_ms: int = 0
    default_speed: Optional[float] = None
    ctf_only: bool = False
    required_by: Tuple[str, ...] = ()
    source: str = ''


@dataclass(frozen=True)
class GameSpec:
    """Complete per-game constants, physics, weapons, items, and entity vocabulary."""

    name: str                                    # 'qw' | 'q2'
    aliases: Tuple[str, ...]

    # Player boxes & eye/body offsets
    standing_box: BBox                           # relative to player origin
    ducked_box: Optional[BBox]                   # None in QW (no crouch); 28u tall in Q2
    view_height: float                           # standing view_ofs above player origin
    ducked_view_height: Optional[float]          # ducked view_ofs above player origin (Q2: -2)
    eye_height: float                            # standing eye height above feet (view_height - standing_box.mins[2])
    body_height: float                           # standing body aim height above feet

    # Pickup box & origin conventions
    pickup_box: BBox                             # standard centered pickup bbox
    pickup_origin_z: float                       # resting origin Z above floor after droptofloor()
    pickup_write_z: float                        # map-file spawn origin Z above floor (clears startsolid in droptofloor)
    corner_pickup_box: Optional[BBox]            # QW health/ammo corner-origin box; None in Q2
    artifact_pickup_box: Optional[BBox]          # QW artifact/key/sigil centered z=-24..32 box; None in Q2
    artifact_origin_z: float                     # QW artifact spawn Z above floor (32); Q2 same as pickup_write_z (16)
    corner_origin_classes: FrozenSet[str]        # QW CORNER set; empty frozenset in Q2
    corner_origin_shift: float                   # 16.0 in QW, 0.0 in Q2
    center_z24_prefixes: Tuple[str, ...]         # QW z=-24..32 item prefixes; () in Q2
    spawnflags_on_items: bool                    # True in QW (rotten/mega health, big ammo), False in Q2 (SpawnItem zeroes)

    # Movement & physics
    step_height: int
    jump_velocity: float
    jump_height: int                             # conservative standing jump-up height used by floor graph
    gravity: float
    max_speed: float
    max_velocity: float
    friction: float
    air_accelerate_friction: float               # Q2 switches friction 6 -> 4 when sv_airaccelerate > 0
    stop_speed: float
    duck_speed: Optional[float]
    accelerate: float
    water_accelerate: float
    water_speed: Optional[float]
    air_control: str                             # 'qw_air_accelerate' | 'q2_default'
    air_accelerate: float
    air_wishspeed_cap: float
    server_fps: int                              # default server physics tick rate (Hz)
    server_fps_variants: Tuple[int, ...]         # common server rates (e.g. Q2: 10 default, 40/60 on Q2PRO)
    sound_hear_dist: float                       # ATTN_NORM linear audio clip radius (3D units)
    push_default_speed: float                    # trigger_push default speed key (velocity = movedir * speed * 10)

    # Tables
    weapons: Dict[str, WeaponSpec]
    items: Dict[str, ItemSpec]                   # DM multiplayer items keyed by classname
    ctf_items: Dict[str, ItemSpec]               # CTF-only items (flags, techs)
    entities: Dict[str, EntitySpec]              # spawn, teleporter, and push entities

    # Analyzer label/grouping lookups
    spawn_classes: Tuple[str, ...]
    required_spawn_classes: Tuple[str, ...]
    team_spawn_classes: Tuple[str, ...]
    teleporter_triggers: Tuple[str, ...]
    teleporter_dests: Tuple[str, ...]
    ctf_teleporter_triggers: Tuple[str, ...]
    ctf_teleporter_dests: Tuple[str, ...]
    push_trigger: str

    key_labels: FrozenSet[str]
    armor_health_labels: FrozenSet[str]
    major_resource_labels: FrozenSet[str]
    check_key_labels: FrozenSet[str]
    vprofile_item_labels: Dict[str, str]
    ammo_quantities: Dict[str, Tuple[int, int]]
    ammo_matching_weapons: Dict[str, FrozenSet[str]]

    # Derived lookup views
    item_kinds: Dict[str, str] = field(init=False)
    # Mover specs (id g_func.c / QuakeC) and optional double-jump / entity-filter metadata
    movers: Dict[str, MoverSpec] = field(default_factory=dict)
    entity_filter_spawnflags: int = 0
    double_jump_carry_vel: float = 0.0  # Q2 PM_CatagorizePosition velocity[2] <= 180 ground threshold (pmove.c:705)

    def __post_init__(self):
        # Match itemprofile.KINDS: non-spawnflag-dispatched item classnames -> label
        if self.spawnflags_on_items:
            kinds = {cls: spec.label for cls, spec in self.items.items() if cls != 'item_health'}
        else:
            kinds = {cls: spec.label for cls, spec in self.items.items()}
        object.__setattr__(self, 'item_kinds', kinds)

    def rj_defaults(self) -> Dict[str, float]:
        """Compute game-calibrated rocket-jump defaults from this GameSpec's rocket & movement stats.

        Under QW, returns the established toolkit defaults (max_z=240, max_horiz=192,
        time_cost_s=0.25, health_cost=40, health_weight=4) so QW profiles stay unchanged.
        Under Q2, derives conservative self-damage and vertical climb directly from
        `weapons['rocket']` (speed=650, splash_damage=120, splash_radius=120,
        self_damage_scale=0.5, self_knockback_per_point=8.0 = 1600/200 mass;
        g_combat.c:412-414,517-527) and movement physics (`jump_velocity`, `gravity`,
        `standing_box`, `eye_height`). Note: `T_RadiusDamage` uses floor impact `ent->s.origin`
        (the `-0.02*vel` pullback in `g_weapon.c:547` is visual-only for `TE_ROCKET_EXPLOSION`),
        and `P_ProjectSource` launches straight-down rockets from `origin+6` (= `floor+30`) with
        an 8u right-hand lateral offset (`p_weapon.c:699-701`). Using `eye_height` (= `floor+46`)
        gives a deliberately conservative default (~244.5u / 48.7 HP, matching right-handed ~248u
        while staying below ideal center-handed / same-tick ~262-276u); pass `--rj-max-z` to override.
        """
        rw = self.weapons.get('rocket')
        if self.name != 'q2' or rw is None:
            return dict(
                max_z=240.0,
                max_horiz=192.0,
                time_cost_s=0.25,
                health_cost=40.0,
                health_weight=4.0,
                rocket_speed=float(rw.speed) if (rw and rw.speed) else 1000.0,
                splash_damage=float(rw.splash_damage) if rw else 120.0,
                splash_radius=float(rw.splash_radius) if rw else 160.0,
                self_damage=40.0,
            )
        r_speed = float(rw.speed or 650.0)
        splash_dmg = float(rw.splash_damage)
        splash_rad = float(rw.splash_radius)
        self_scale = float(rw.self_damage_scale)
        kb_per_pt = float(rw.self_knockback_per_point or 8.0)
        # Rocket fired downward from standing muzzle/eye height (~eye_height) explodes on floor
        # after t_det = eye_height / rocket_speed while the player jumps upward with jump_velocity.
        t_det = self.eye_height / max(1.0, r_speed)
        z_rise = max(0.0, self.jump_velocity * t_det - 0.5 * self.gravity * t_det * t_det)
        bbox_center_z = 0.5 * (self.standing_box.mins[2] + self.standing_box.maxs[2]) - self.standing_box.mins[2]
        d_exp = bbox_center_z + z_rise
        if splash_rad > 0.0 and d_exp < splash_rad:
            self_dmg = max(0.0, (splash_dmg - 0.5 * d_exp) * self_scale)
        else:
            self_dmg = 0.0
        vz_at_det = self.jump_velocity - self.gravity * t_det
        vz_total = max(self.jump_velocity, vz_at_det + kb_per_pt * self_dmg)
        apex = z_rise + (vz_total * vz_total) / (2.0 * max(1.0, self.gravity))
        # Conservatively keep max_z >= single jump + 1 only when splash actually boosts above a jump
        max_z = round(max(float(self.jump_height), apex), 1)
        t_air = (vz_total + math.sqrt(max(0.0, vz_total * vz_total + 2.0 * self.gravity * z_rise))) / max(1.0, self.gravity)
        max_horiz = round(min(192.0, self.max_speed * t_air * 0.65), 1)
        return dict(
            max_z=max_z,
            max_horiz=max(64.0, max_horiz),
            time_cost_s=0.25,
            health_cost=round(self_dmg, 1),
            health_weight=4.0,
            rocket_speed=r_speed,
            splash_damage=splash_dmg,
            splash_radius=splash_rad,
            self_damage=round(self_dmg, 1),
        )

    @property
    def standing_height(self) -> float:
        return self.standing_box.height

    @property
    def ducked_height(self) -> Optional[float]:
        return self.ducked_box.height if self.ducked_box is not None else None

    def item_center_xy(self, classname: str, origin_xy) -> Tuple[float, float]:
        """Return horizontal pickup center (cx, cy) from an entity's map origin.

        Under QW, corner-origin health/ammo classes shift by +16 on X and Y.
        Under Q2, every pickup is centered (corner_origin_classes is empty; shift is 0).
        """
        shift = self.corner_origin_shift if classname in self.corner_origin_classes else 0.0
        return float(origin_xy[0]) + shift, float(origin_xy[1]) + shift

    def item_write_origin(self, classname: str, cx: float, cy: float, floor_z: float) -> Tuple[float, float, float]:
        """Return map-file entity origin (ox, oy, oz) for a pickup centered at (cx, cy) on floor_z.

        Under QW, corner-origin boxes shift XY by -16 and sit at floor_z + 8 (artifacts + 32).
        Under Q2, every pickup is written centered at (cx, cy, floor_z + 16) with no CORNER shift:
        droptofloor() traces the -15..15 box downward and deletes startsolid items placed flush at +15
        (q2pro 601a8df src/game/g_items.c:866-885).
        """
        shift = self.corner_origin_shift if classname in self.corner_origin_classes else 0.0
        if self.center_z24_prefixes and classname.startswith(self.center_z24_prefixes):
            oz = float(floor_z) + self.artifact_origin_z
        else:
            oz = float(floor_z) + self.pickup_write_z
        return float(cx) - shift, float(cy) - shift, oz

    def item_hull1_z(self, classname: str, origin_z: float) -> float:
        """Return standing player-origin Z corresponding to an item's bottom plane."""
        if self.center_z24_prefixes:
            if classname.startswith(self.center_z24_prefixes):
                return float(origin_z)
            return float(origin_z) - self.standing_box.mins[2]
        # Centered pickup with bottom at origin_z + pickup_box.mins[2] (Q2: origin_z - 15);
        # standing player origin sits -standing_box.mins[2] (24) above floor.
        return float(origin_z) + self.pickup_box.mins[2] - self.standing_box.mins[2]

    def resolve_item(self, classname: str, spawnflags: int = 0, *, include_ctf: bool = True) -> Optional[ItemSpec]:
        """Look up an item spec by classname (and QW spawnflags when applicable).

        Under Q2, SpawnItem() zeroes spawnflags on ordinary items (g_items.c:985-993),
        so spawnflags are ignored and health variants are distinct classnames.
        """
        if self.spawnflags_on_items and classname == 'item_health':
            if spawnflags & 1:
                return _QW_HEALTH_ROTTEN
            if spawnflags & 2:
                return _QW_HEALTH_MEGA
            return self.items['item_health']
        spec = self.items.get(classname)
        if spec is None and include_ctf:
            spec = self.ctf_items.get(classname)
        return spec


# ------------------------------------------------------------------ QuakeWorld (QW / Q1)
_QW_HEALTH_ROTTEN = ItemSpec(
    classname='item_health',
    kind='health',
    label='H15',
    amount=15,       # QW/progs/items.qc:item_health (H_ROTTEN spawnflags & 1 -> healamount = 15)
    respawn=20.0,    # QW/progs/items.qc:health_touch (self.nextthink = time + 20)
    source='id-Software/Quake QW/progs/items.qc:item_health,health_touch',
)

_QW_HEALTH_MEGA = ItemSpec(
    classname='item_health',
    kind='health',
    label='MH',
    amount=100,      # QW/progs/items.qc:item_health (H_MEGA spawnflags & 2 -> healamount = 100)
    respawn=20.0,    # QW/progs/items.qc:item_megahealth_rot (20 s after holder rots back to <= 100)
    respawn_rule='after_holder_at_or_below_100',
    source='id-Software/Quake QW/progs/items.qc:item_health,item_megahealth_rot',
)

_QW_WEAPONS: Dict[str, WeaponSpec] = {
    'rocket': WeaponSpec(
        name='rocket',
        classname='weapon_rocketlauncher',
        damage=100.0,        # QW/progs/weapons.qc:T_MissileTouch (100 + random()*20 direct)
        damage_rand=20.0,    # QW/progs/weapons.qc:T_MissileTouch
        splash_damage=120.0, # QW/progs/weapons.qc:397 (T_RadiusDamage 120)
        splash_radius=160.0, # QW/progs/combat.qc:258 (findradius(inflictor.origin, damage + 40) = 160)
        speed=1000.0,        # QW/progs/weapons.qc:W_FireRocket (missile.velocity = v_forward * 1000)
        ammo_per_shot=1,
        ammo_type='rockets',
        source='id-Software/Quake QW/progs/weapons.qc:W_FireRocket,T_MissileTouch',
    ),
    'lightning': WeaponSpec(
        name='lightning',
        classname='weapon_lightning',
        damage=30.0,         # QW/progs/weapons.qc:W_FireLightning (30 per 0.1 s tick)
        speed=None,          # hitscan beam
        ammo_per_shot=1,
        ammo_type='cells',
        range_max=600.0,     # QW/progs/weapons.qc:W_FireLightning (org + v_forward*600)
        source='id-Software/Quake QW/progs/weapons.qc:W_FireLightning',
    ),
    'grenade_launcher': WeaponSpec(
        name='grenade_launcher',
        classname='weapon_grenadelauncher',
        damage=120.0,        # QW/progs/weapons.qc:GrenadeExplode (T_RadiusDamage 120)
        splash_damage=120.0,
        splash_radius=160.0, # QW/progs/combat.qc:258 (findradius(inflictor.origin, damage + 40) = 160)
        speed=600.0,         # QW/progs/weapons.qc:W_FireGrenade (v_forward*600 + up*200)
        ammo_per_shot=1,
        ammo_type='rockets',
        timer=2.5,           # QW/progs/weapons.qc:W_FireGrenade (nextthink = time + 2.5)
        source='id-Software/Quake QW/progs/weapons.qc:W_FireGrenade,GrenadeExplode',
    ),
}

_QW_ITEMS: Dict[str, ItemSpec] = {
    'item_armorInv': ItemSpec(
        classname='item_armorInv', kind='armor', label='RA',
        amount=200, respawn=20.0, armor_max=200, armor_save=0.80,
        source='id-Software/Quake QW/progs/items.qc:item_armorInv,armor_touch',
    ),
    'item_armor2': ItemSpec(
        classname='item_armor2', kind='armor', label='YA',
        amount=150, respawn=20.0, armor_max=150, armor_save=0.60,
        source='id-Software/Quake QW/progs/items.qc:item_armor2,armor_touch',
    ),
    'item_armor1': ItemSpec(
        classname='item_armor1', kind='armor', label='GA',
        amount=100, respawn=20.0, armor_max=100, armor_save=0.30,
        source='id-Software/Quake QW/progs/items.qc:item_armor1,armor_touch',
    ),
    'weapon_rocketlauncher': ItemSpec(
        classname='weapon_rocketlauncher', kind='weapon', label='RL',
        amount=5, respawn=30.0, ammo_type='rockets',
        source='id-Software/Quake QW/progs/items.qc:weapon_rocketlauncher,weapon_touch',
    ),
    'weapon_lightning': ItemSpec(
        classname='weapon_lightning', kind='weapon', label='LG',
        amount=15, respawn=30.0, ammo_type='cells',
        source='id-Software/Quake QW/progs/items.qc:weapon_lightning,weapon_touch',
    ),
    'weapon_grenadelauncher': ItemSpec(
        classname='weapon_grenadelauncher', kind='weapon', label='GL',
        amount=5, respawn=30.0, ammo_type='rockets',
        source='id-Software/Quake QW/progs/items.qc:weapon_grenadelauncher,weapon_touch',
    ),
    'weapon_supershotgun': ItemSpec(
        classname='weapon_supershotgun', kind='weapon', label='SSG',
        amount=5, respawn=30.0, ammo_type='shells',
        source='id-Software/Quake QW/progs/items.qc:weapon_supershotgun,weapon_touch',
    ),
    'weapon_supernailgun': ItemSpec(
        classname='weapon_supernailgun', kind='weapon', label='SNG',
        amount=30, respawn=30.0, ammo_type='nails',
        source='id-Software/Quake QW/progs/items.qc:weapon_supernailgun,weapon_touch',
    ),
    'weapon_nailgun': ItemSpec(
        classname='weapon_nailgun', kind='weapon', label='NG',
        amount=30, respawn=30.0, ammo_type='nails',
        source='id-Software/Quake QW/progs/items.qc:weapon_nailgun,weapon_touch',
    ),
    'item_artifact_super_damage': ItemSpec(
        classname='item_artifact_super_damage', kind='powerup', label='QUAD',
        amount=1, respawn=60.0,
        source='id-Software/Quake QW/progs/items.qc:item_artifact_super_damage,powerup_touch',
    ),
    'item_artifact_invulnerability': ItemSpec(
        classname='item_artifact_invulnerability', kind='powerup', label='PENT',
        amount=1, respawn=300.0,
        source='id-Software/Quake QW/progs/items.qc:item_artifact_invulnerability,powerup_touch',
    ),
    'item_artifact_invisibility': ItemSpec(
        classname='item_artifact_invisibility', kind='powerup', label='RING',
        amount=1, respawn=300.0,
        source='id-Software/Quake QW/progs/items.qc:item_artifact_invisibility,powerup_touch',
    ),
    'item_rockets': ItemSpec(
        classname='item_rockets', kind='ammo', label='rockets',
        amount=5, big_amount=10, respawn=30.0,
        source='id-Software/Quake QW/progs/items.qc:item_rockets,ammo_touch',
    ),
    'item_cells': ItemSpec(
        classname='item_cells', kind='ammo', label='cells',
        amount=6, big_amount=12, respawn=30.0,
        source='id-Software/Quake QW/progs/items.qc:item_cells,ammo_touch',
    ),
    'item_spikes': ItemSpec(
        classname='item_spikes', kind='ammo', label='nails',
        amount=25, big_amount=50, respawn=30.0,
        source='id-Software/Quake QW/progs/items.qc:item_spikes,ammo_touch',
    ),
    'item_shells': ItemSpec(
        classname='item_shells', kind='ammo', label='shells',
        amount=20, big_amount=40, respawn=30.0,
        source='id-Software/Quake QW/progs/items.qc:item_shells,ammo_touch',
    ),
    'item_health': ItemSpec(
        classname='item_health', kind='health', label='H25',
        amount=25, respawn=20.0,
        source='id-Software/Quake QW/progs/items.qc:item_health,health_touch',
    ),
}

_QW_CTF_ITEMS: Dict[str, ItemSpec] = {
    'item_flag_team1': ItemSpec(
        classname='item_flag_team1', kind='flag', label='flag',
        amount=1, respawn=0.0, respawn_rule='ctf_drop_return', ctf_only=True,
        source='ThreeWave QW CTF teamplay.qc:item_flag_team1',
    ),
    'item_flag_team2': ItemSpec(
        classname='item_flag_team2', kind='flag', label='flag',
        amount=1, respawn=0.0, respawn_rule='ctf_drop_return', ctf_only=True,
        source='ThreeWave QW CTF teamplay.qc:item_flag_team2',
    ),
}

_QW_ENTITIES: Dict[str, EntitySpec] = {
    'info_player_start': EntitySpec(
        classname='info_player_start', role='spawn',
        bbox=BBox((-16.0, -16.0, -24.0), (16.0, 16.0, 32.0)),
        source='id-Software/Quake QW/progs/client.qc:info_player_start',
    ),
    'info_player_deathmatch': EntitySpec(
        classname='info_player_deathmatch', role='spawn',
        bbox=BBox((-16.0, -16.0, -24.0), (16.0, 16.0, 32.0)),
        required_by=('qw',),
        source='id-Software/Quake QW/progs/client.qc:info_player_deathmatch',
    ),
    'info_player_team1': EntitySpec(
        classname='info_player_team1', role='team_spawn',
        bbox=BBox((-16.0, -16.0, -24.0), (16.0, 16.0, 32.0)),
        ctf_only=True,
        source='ThreeWave QW CTF teamplay.qc:info_player_team1',
    ),
    'info_player_team2': EntitySpec(
        classname='info_player_team2', role='team_spawn',
        bbox=BBox((-16.0, -16.0, -24.0), (16.0, 16.0, 32.0)),
        ctf_only=True,
        source='ThreeWave QW CTF teamplay.qc:info_player_team2',
    ),
    'info_player_coop': EntitySpec(
        classname='info_player_coop', role='spawn',
        bbox=BBox((-16.0, -16.0, -24.0), (16.0, 16.0, 32.0)),
        source='id-Software/Quake QW/progs/client.qc:info_player_coop',
    ),
    'trigger_teleport': EntitySpec(
        classname='trigger_teleport', role='teleporter_trigger', is_brush=True,
        source='id-Software/Quake QW/progs/triggers.qc:trigger_teleport',
    ),
    'info_teleport_destination': EntitySpec(
        classname='info_teleport_destination', role='teleporter_dest',
        dest_z_offset=27.0,  # QW/progs/triggers.qc:teleport_touch (t.origin + '0 0 27')
        source='id-Software/Quake QW/progs/triggers.qc:info_teleport_destination,teleport_touch',
    ),
    'trigger_push': EntitySpec(
        classname='trigger_push', role='push_trigger', is_brush=True,
        default_speed=1000.0,  # QW/progs/triggers.qc:trigger_push (self.speed = 1000)
        source='id-Software/Quake QW/progs/triggers.qc:trigger_push',
    ),
}

QW = GameSpec(
    name='qw',
    aliases=('qw', 'q1', 'quake', 'quake1', 'quakeworld'),
    # Player hull 1: id-Software/Quake QW/server/world.c (VEC_HULL_MIN / VEC_HULL_MAX)
    standing_box=BBox((-16.0, -16.0, -24.0), (16.0, 16.0, 32.0)),
    ducked_box=None,                  # QuakeWorld has no crouch state
    view_height=22.0,                 # QW/progs/client.qc:PutClientInServer (view_ofs = '0 0 22')
    ducked_view_height=None,
    eye_height=46.0,                  # 22 - (-24) = 46u above feet
    body_height=32.0,                 # hull center/mid-torso height above feet
    # Item boxes: id-Software/Quake QW/progs/items.qc
    pickup_box=BBox((-16.0, -16.0, 0.0), (16.0, 16.0, 56.0)),
    pickup_origin_z=8.0,              # template/_out.py:1645 (armor/weapon/health/ammo origin above floor)
    pickup_write_z=8.0,               # template/_out.py:1645 (writes 8u above floor before droptofloor)
    corner_pickup_box=BBox((0.0, 0.0, 0.0), (32.0, 32.0, 56.0)),
    artifact_pickup_box=BBox((-16.0, -16.0, -24.0), (16.0, 16.0, 32.0)),
    artifact_origin_z=32.0,           # template/_out.py:1643 (artifact bbox mins_z = -24 -> +32 drops 8u)
    corner_origin_classes=frozenset({
        'item_health', 'item_shells', 'item_spikes', 'item_rockets', 'item_cells',
    }),                               # QW/progs/items.qc (setsize 0..32)
    corner_origin_shift=16.0,         # half of 32x32 corner-origin box
    center_z24_prefixes=('item_artifact_', 'item_key', 'item_sigil'),
    spawnflags_on_items=True,         # QW uses spawnflags & 1 (rotten/big) and & 2 (mega)
    # Movement: id-Software/Quake QW/client/pmove.c, QW/server/sv_init.c, sv_phys.c
    step_height=18,                   # QW/client/pmove.c:STEPSIZE = 18
    jump_velocity=270.0,              # QW/client/pmove.c:PM_Jump (velocity[2] += 270)
    jump_height=44,                   # conservative standing jump-up height (270^2 / 1600 = 45.56)
    gravity=800.0,                    # QW/server/sv_init.c (sv_gravity 800)
    max_speed=320.0,                  # QW/server/sv_phys.c (sv_maxspeed 320)
    max_velocity=2000.0,              # QW/server/sv_phys.c (sv_maxvelocity 2000)
    friction=4.0,                     # QW/client/pmove.c (sv_friction 4)
    air_accelerate_friction=4.0,      # QW/client/pmove.c
    stop_speed=100.0,                 # QW/client/pmove.c (pm_stopspeed 100)
    duck_speed=None,
    accelerate=10.0,                  # QW/client/pmove.c (sv_accelerate 10)
    water_accelerate=10.0,            # QW/client/pmove.c (sv_wateraccelerate 10)
    water_speed=None,                 # QW scales max_speed by 0.7 in water (PM_WaterMove)
    air_control='qw_air_accelerate',  # QW/client/pmove.c:PM_AirAccelerate (cap 30, sv_airaccelerate 10)
    air_accelerate=10.0,              # QW/client/pmove.c (sv_airaccelerate 10)
    air_wishspeed_cap=30.0,           # QW/client/pmove.c:PM_AirAccelerate (if wishspd > 30: wishspd = 30)
    server_fps=77,                    # QW runs physics per client packet; 77 Hz is the usual competitive cl_maxfps/sv_mintic cap
    server_fps_variants=(77,),
    sound_hear_dist=1000.0,           # QW/client/snd_dma.c (ATTN_NORM linear clip = 1000u)
    push_default_speed=1000.0,        # QW/progs/triggers.qc:trigger_push
    weapons=_QW_WEAPONS,
    items=_QW_ITEMS,
    ctf_items=_QW_CTF_ITEMS,
    entities=_QW_ENTITIES,
    spawn_classes=(
        'info_player_deathmatch',
        'info_player_start',
        'info_player_team1',
        'info_player_team2',
        'info_player_coop',
    ),
    required_spawn_classes=('info_player_deathmatch',),
    team_spawn_classes=('info_player_team1', 'info_player_team2'),
    teleporter_triggers=('trigger_teleport',),
    teleporter_dests=('info_teleport_destination', 'info_notnull', 'info_null'),
    ctf_teleporter_triggers=('trigger_teleport',),
    ctf_teleporter_dests=('info_teleport_destination',),
    push_trigger='trigger_push',
    key_labels=frozenset({'RL', 'LG', 'RA', 'YA', 'GA', 'MH', 'QUAD', 'PENT', 'RING'}),
    armor_health_labels=frozenset({'RA', 'YA', 'GA', 'MH'}),
    major_resource_labels=frozenset({'RA', 'YA', 'MH'}),
    check_key_labels=frozenset({'RA', 'YA', 'MH', 'QUAD'}),
    vprofile_item_labels={
        'item_armorInv': 'RA',
        'item_armor2': 'YA',
        'item_armor1': 'GA',
        'item_artifact_super_damage': 'Quad',
        'item_artifact_invulnerability': 'Pent',
        'item_artifact_invisibility': 'Ring',
        'weapon_rocketlauncher': 'RL',
        'weapon_lightning': 'LG',
        'weapon_grenadelauncher': 'GL',
        'item_flag_team1': 'flag',
        'item_flag_team2': 'flag',
    },
    ammo_quantities={'rockets': (5, 10), 'cells': (6, 12), 'nails': (25, 50), 'shells': (20, 40)},
    ammo_matching_weapons={
        'rockets': frozenset({'RL', 'GL'}),
        'cells': frozenset({'LG'}),
        'nails': frozenset({'SNG', 'NG'}),
        'shells': frozenset({'SSG'}),
    },
)


# ------------------------------------------------------------------ Quake 2 (q2pro 601a8df / id 372afde)
_Q2_WEAPONS: Dict[str, WeaponSpec] = {
    'blaster': WeaponSpec(
        name='blaster',
        classname='weapon_blaster',
        damage=15.0,          # q2pro src/game/p_weapon.c:767-770 (15 in deathmatch, 10 in SP)
        speed=1000.0,         # q2pro src/game/p_weapon.c:749 (Blaster_Fire -> fire_blaster speed 1000)
        ammo_per_shot=0,      # q2pro src/game/g_items.c:1158-1162 (always owned, never in world)
        source='q2pro 601a8df src/game/p_weapon.c:749,767-770, g_items.c:1158-1162',
    ),
    'shotgun': WeaponSpec(
        name='shotgun',
        classname='weapon_shotgun',
        damage=48.0,          # 12 pellets * 4 damage (p_weapon.c:1063-1085)
        speed=None,           # hitscan
        ammo_per_shot=1,      # q2pro src/game/g_items.c:1193
        ammo_type='shells',
        source='q2pro 601a8df src/game/p_weapon.c:1063-1085, g_items.c:1182,1193',
    ),
    'supershotgun': WeaponSpec(
        name='supershotgun',
        classname='weapon_supershotgun',
        damage=120.0,         # 20 pellets * 6 damage (p_weapon.c:1116-1144)
        speed=None,           # hitscan
        ammo_per_shot=2,      # q2pro src/game/g_items.c:1218
        ammo_type='shells',
        source='q2pro 601a8df src/game/p_weapon.c:1116-1144, g_items.c:1207,1218',
    ),
    'machinegun': WeaponSpec(
        name='machinegun',
        classname='weapon_machinegun',
        damage=8.0,           # 8 damage per bullet (p_weapon.c:862)
        speed=None,           # hitscan
        ammo_per_shot=1,      # q2pro src/game/g_items.c:1242
        ammo_type='bullets',
        source='q2pro 601a8df src/game/p_weapon.c:862, g_items.c:1231,1242',
    ),
    'chaingun': WeaponSpec(
        name='chaingun',
        classname='weapon_chaingun',
        damage=6.0,           # 6 damage per bullet in DM (8 in SP; p_weapon.c:952-955)
        speed=None,           # hitscan
        ammo_per_shot=1,      # q2pro src/game/g_items.c:1270
        ammo_type='bullets',
        source='q2pro 601a8df src/game/p_weapon.c:952-955, g_items.c:1259,1270',
    ),
    'hand_grenade': WeaponSpec(
        name='hand_grenade',
        classname='ammo_grenades',
        damage=125.0,         # q2pro src/game/p_weapon.c:484-508 (GRENADE_DAMAGE 125)
        splash_damage=125.0,
        splash_radius=165.0,  # damage + 40 (p_weapon.c:485)
        speed=400.0,          # thrown 400..800 u/s depending on hold time (p_weapon.c:498)
        ammo_per_shot=1,
        ammo_type='grenades',
        timer=3.0,            # GRENADE_TIMER 3.0 s (p_weapon.c:484)
        source='q2pro 601a8df src/game/p_weapon.c:484-508',
    ),
    'grenade_launcher': WeaponSpec(
        name='grenade_launcher',
        classname='weapon_grenadelauncher',
        damage=120.0,         # q2pro src/game/p_weapon.c:633-647
        splash_damage=120.0,
        splash_radius=160.0,  # radius = damage + 40 = 160 (p_weapon.c:636)
        speed=600.0,          # q2pro src/game/p_weapon.c:647 (fire_grenade speed 600)
        ammo_per_shot=1,      # q2pro src/game/g_items.c:1331
        ammo_type='grenades',
        timer=2.5,            # q2pro src/game/p_weapon.c:647 (2.5 s timer)
        source='q2pro 601a8df src/game/p_weapon.c:633-647, g_items.c:1320,1331',
    ),
    'rocket': WeaponSpec(
        name='rocket',
        classname='weapon_rocketlauncher',
        damage=100.0,         # q2pro src/game/p_weapon.c:686 (100 + rand(20) direct)
        damage_rand=20.0,     # q2pro src/game/p_weapon.c:686
        splash_damage=120.0,  # q2pro src/game/p_weapon.c:687 (radius_damage = 120)
        splash_radius=120.0,  # q2pro src/game/p_weapon.c:688 (damage_radius = 120)
        speed=650.0,          # q2pro src/game/p_weapon.c:701 (fire_rocket speed 650)
        ammo_per_shot=1,      # q2pro src/game/g_items.c:1358
        ammo_type='rockets',
        self_damage_scale=0.5,        # id/yquake2 g_combat.c:747 (attacker self splash * 0.5)
        self_knockback_per_point=8.0, # id/yquake2 g_combat.c:607 (scale 1600 / player mass 200)
        source='q2pro 601a8df src/game/p_weapon.c:686-688,701, g_items.c:1347,1358, g_combat.c:607,747',
    ),
    'hyperblaster': WeaponSpec(
        name='hyperblaster',
        classname='weapon_hyperblaster',
        damage=15.0,          # q2pro src/game/p_weapon.c:811-814 (15 in DM, 20 in SP)
        speed=1000.0,         # q2pro src/game/p_weapon.c:749 (Blaster_Fire speed 1000)
        ammo_per_shot=1,      # q2pro src/game/g_items.c:1386
        ammo_type='cells',
        source='q2pro 601a8df src/game/p_weapon.c:749,811-814, g_items.c:1375,1386',
    ),
    'rail': WeaponSpec(
        name='rail',
        classname='weapon_railgun',
        damage=100.0,         # q2pro src/game/p_weapon.c:1185 (100 in deathmatch, 150 in SP)
        speed=None,           # hitscan
        ammo_per_shot=1,      # q2pro src/game/g_items.c:1415
        ammo_type='slugs',
        source='q2pro 601a8df src/game/p_weapon.c:1185, g_items.c:1404,1415',
    ),
    'bfg': WeaponSpec(
        name='bfg',
        classname='weapon_bfg',
        damage=200.0,         # q2pro src/game/p_weapon.c:1242-1245 (200 in DM, 500 in SP)
        splash_damage=200.0,
        splash_radius=1000.0, # q2pro src/game/p_weapon.c:1240 (damage_radius = 1000)
        speed=400.0,          # q2pro src/game/p_weapon.c:1281 (fire_bfg speed 400)
        ammo_per_shot=50,     # q2pro src/game/g_items.c:1440
        ammo_type='cells',
        source='q2pro 601a8df src/game/p_weapon.c:1240-1245,1281, g_items.c:1429,1440',
    ),
}

# Every placeable Q2 multiplayer classname (9 weapons, 6 ammo, 4 armor, 4 health,
# 7 powerups/power armors, 3 DM utilities = 33). `weapon_blaster` is intentionally excluded:
# it is always owned and has no world_model (g_items.c:1158-1160), so placing one crashes
# q2proded on map load with `PF_setmodel: NULL`.
# Respawn times are explicit per pickup function (NOT copied from gitem_t.quantity, which means
# ammo-per-shot on weapons and ammo box count on ammo); amount is what the pickup grants.
_Q2_ITEMS: Dict[str, ItemSpec] = {
    # --- 9 placeable weapons (Pickup_Weapon p_weapon.c:119-147 -> SetRespawn(ent, 30); grants 1 linked ammo box) ---
    'weapon_shotgun': ItemSpec(
        classname='weapon_shotgun', kind='weapon', label='SG',
        amount=10, respawn=30.0, ammo_type='shells',
        source='q2pro 601a8df src/game/g_items.c:1182,1463, p_weapon.c:119-147',
    ),
    'weapon_supershotgun': ItemSpec(
        classname='weapon_supershotgun', kind='weapon', label='SSG',
        amount=10, respawn=30.0, ammo_type='shells',
        source='q2pro 601a8df src/game/g_items.c:1207,1463, p_weapon.c:119-147',
    ),
    'weapon_machinegun': ItemSpec(
        classname='weapon_machinegun', kind='weapon', label='MG',
        amount=50, respawn=30.0, ammo_type='bullets',
        source='q2pro 601a8df src/game/g_items.c:1231,1479, p_weapon.c:119-147',
    ),
    'weapon_chaingun': ItemSpec(
        classname='weapon_chaingun', kind='weapon', label='CG',
        amount=50, respawn=30.0, ammo_type='bullets',
        source='q2pro 601a8df src/game/g_items.c:1259,1479, p_weapon.c:119-147',
    ),
    'weapon_grenadelauncher': ItemSpec(
        classname='weapon_grenadelauncher', kind='weapon', label='GL',
        amount=5, respawn=30.0, ammo_type='grenades',
        source='q2pro 601a8df src/game/g_items.c:1320,1290, p_weapon.c:119-147',
    ),
    'weapon_rocketlauncher': ItemSpec(
        classname='weapon_rocketlauncher', kind='weapon', label='RL',
        amount=5, respawn=30.0, ammo_type='rockets',
        source='q2pro 601a8df src/game/g_items.c:1347,1511, p_weapon.c:119-147',
    ),
    'weapon_hyperblaster': ItemSpec(
        classname='weapon_hyperblaster', kind='weapon', label='HB',
        amount=50, respawn=30.0, ammo_type='cells',
        source='q2pro 601a8df src/game/g_items.c:1375,1495, p_weapon.c:119-147',
    ),
    'weapon_railgun': ItemSpec(
        classname='weapon_railgun', kind='weapon', label='RG',
        amount=10, respawn=30.0, ammo_type='slugs',
        source='q2pro 601a8df src/game/g_items.c:1404,1527, p_weapon.c:119-147',
    ),
    'weapon_bfg': ItemSpec(
        classname='weapon_bfg', kind='weapon', label='BFG',
        amount=50, respawn=30.0, ammo_type='cells',
        source='q2pro 601a8df src/game/g_items.c:1429,1495, p_weapon.c:119-147',
    ),
    # --- 6 ammo types (Pickup_Ammo g_items.c:457-482 -> SetRespawn(ent, 30)) ---
    'ammo_shells': ItemSpec(
        classname='ammo_shells', kind='ammo', label='shells',
        amount=10, respawn=30.0,
        source='q2pro 601a8df src/game/g_items.c:1463-1474,482',
    ),
    'ammo_bullets': ItemSpec(
        classname='ammo_bullets', kind='ammo', label='bullets',
        amount=50, respawn=30.0,
        source='q2pro 601a8df src/game/g_items.c:1479-1490,482',
    ),
    'ammo_cells': ItemSpec(
        classname='ammo_cells', kind='ammo', label='cells',
        amount=50, respawn=30.0,
        source='q2pro 601a8df src/game/g_items.c:1495-1506,482',
    ),
    'ammo_grenades': ItemSpec(
        classname='ammo_grenades', kind='ammo', label='grenades',
        amount=5, respawn=30.0,
        source='q2pro 601a8df src/game/g_items.c:1290-1315,482',
    ),
    'ammo_rockets': ItemSpec(
        classname='ammo_rockets', kind='ammo', label='rockets',
        amount=5, respawn=30.0,
        source='q2pro 601a8df src/game/g_items.c:1511-1522,482',
    ),
    'ammo_slugs': ItemSpec(
        classname='ammo_slugs', kind='ammo', label='slugs',
        amount=10, respawn=30.0,
        source='q2pro 601a8df src/game/g_items.c:1527-1538,482',
    ),
    # --- 4 armors (Pickup_Armor g_items.c:574-642 -> SetRespawn(ent, 20); stats g_items.c:36-38,589-594) ---
    'item_armor_jacket': ItemSpec(
        classname='item_armor_jacket', kind='armor', label='JA',
        amount=25, respawn=20.0, armor_max=50, armor_save=0.30, power_screen_save=0.0,
        source='q2pro 601a8df src/game/g_items.c:36,642,1084',
    ),
    'item_armor_combat': ItemSpec(
        classname='item_armor_combat', kind='armor', label='CA',
        amount=50, respawn=20.0, armor_max=100, armor_save=0.60, power_screen_save=0.30,
        source='q2pro 601a8df src/game/g_items.c:37,642,1068',
    ),
    'item_armor_body': ItemSpec(
        classname='item_armor_body', kind='armor', label='BA',
        amount=100, respawn=20.0, armor_max=200, armor_save=0.80, power_screen_save=0.60,
        source='q2pro 601a8df src/game/g_items.c:38,642,1052',
    ),
    'item_armor_shard': ItemSpec(
        classname='item_armor_shard', kind='armor', label='SHARD',
        amount=2, respawn=20.0,
        source='q2pro 601a8df src/game/g_items.c:589-594,642,1100',
    ),
    # --- 4 health classnames (spawnflags zeroed by SpawnItem g_items.c:985-993; Pickup_Health :527-556) ---
    'item_health_small': ItemSpec(
        classname='item_health_small', kind='health', label='H2',
        amount=2, respawn=30.0,
        source='q2pro 601a8df src/game/g_items.c:1889-1901,549',
    ),
    'item_health': ItemSpec(
        classname='item_health', kind='health', label='H10',
        amount=10, respawn=30.0,
        source='q2pro 601a8df src/game/g_items.c:1874-1885,549',
    ),
    'item_health_large': ItemSpec(
        classname='item_health_large', kind='health', label='H25',
        amount=25, respawn=30.0,
        source='q2pro 601a8df src/game/g_items.c:1905-1916,549',
    ),
    'item_health_mega': ItemSpec(
        classname='item_health_mega', kind='health', label='MH',
        amount=100, respawn=20.0, respawn_rule='after_holder_at_or_below_100',
        source='q2pro 601a8df src/game/g_items.c:1920-1932,513-522',
    ),
    # --- 7 powerups & power armors (Pickup_Powerup :166, Pickup_PowerArmor :694) ---
    'item_quad': ItemSpec(
        classname='item_quad', kind='powerup', label='QUAD',
        amount=1, respawn=60.0,
        source='q2pro 601a8df src/game/g_items.c:1546-1556,166',
    ),
    'item_invulnerability': ItemSpec(
        classname='item_invulnerability', kind='powerup', label='INVULN',
        amount=1, respawn=300.0,
        source='q2pro 601a8df src/game/g_items.c:1569-1579,166',
    ),
    'item_enviro': ItemSpec(
        classname='item_enviro', kind='powerup', label='ENVIRO',
        amount=1, respawn=60.0,
        source='q2pro 601a8df src/game/g_items.c:1630-1640,166',
    ),
    'item_breather': ItemSpec(
        classname='item_breather', kind='powerup', label='BREATHER',
        amount=1, respawn=60.0,
        source='q2pro 601a8df src/game/g_items.c:1609-1619,166',
    ),
    'item_silencer': ItemSpec(
        classname='item_silencer', kind='powerup', label='SILENCER',
        amount=1, respawn=60.0,
        source='q2pro 601a8df src/game/g_items.c:1592-1602,166',
    ),
    'item_power_screen': ItemSpec(
        classname='item_power_screen', kind='powerup', label='PSCREEN',
        amount=1, respawn=60.0,
        source='q2pro 601a8df src/game/g_items.c:1115-1124,694',
    ),
    'item_power_shield': ItemSpec(
        classname='item_power_shield', kind='powerup', label='PSHIELD',
        amount=1, respawn=60.0,
        source='q2pro 601a8df src/game/g_items.c:1136-1145,694',
    ),
    # --- 3 DM utility pickups (Pickup_Adrenaline :195, Pickup_Bandolier :241, Pickup_Pack :313) ---
    'item_adrenaline': ItemSpec(
        classname='item_adrenaline', kind='utility', label='ADREN',
        amount=1, respawn=60.0,
        source='q2pro 601a8df src/game/g_items.c:1667-1675,186-198',
    ),
    'item_bandolier': ItemSpec(
        classname='item_bandolier', kind='utility', label='BANDO',
        amount=1, respawn=60.0,
        source='q2pro 601a8df src/game/g_items.c:1681-1689,210-244',
    ),
    'item_pack': ItemSpec(
        classname='item_pack', kind='utility', label='PACK',
        amount=1, respawn=180.0,
        source='q2pro 601a8df src/game/g_items.c:1695-1703,246-315',
    ),
}

_Q2_CTF_ITEMS: Dict[str, ItemSpec] = {
    'item_flag_team1': ItemSpec(
        classname='item_flag_team1', kind='flag', label='flag',
        amount=1, respawn=30.0, respawn_rule='ctf_drop_return', ctf_only=True,
        source='id-Software/Quake-2 372afde ctf/g_items.c:2211, ctf/g_ctf.h:84-101',
    ),
    'item_flag_team2': ItemSpec(
        classname='item_flag_team2', kind='flag', label='flag',
        amount=1, respawn=30.0, respawn_rule='ctf_drop_return', ctf_only=True,
        source='id-Software/Quake-2 372afde ctf/g_items.c:2234, ctf/g_ctf.h:84-101',
    ),
    'item_tech1': ItemSpec(
        classname='item_tech1', kind='tech', label='TECH1',
        amount=1, respawn=60.0, respawn_rule='ctf_drop_return', ctf_only=True,
        source='id-Software/Quake-2 372afde ctf/g_items.c:2256, ctf/g_ctf.h:84-101',
    ),
    'item_tech2': ItemSpec(
        classname='item_tech2', kind='tech', label='TECH2',
        amount=1, respawn=60.0, respawn_rule='ctf_drop_return', ctf_only=True,
        source='id-Software/Quake-2 372afde ctf/g_items.c:2278, ctf/g_ctf.h:84-101',
    ),
    'item_tech3': ItemSpec(
        classname='item_tech3', kind='tech', label='TECH3',
        amount=1, respawn=60.0, respawn_rule='ctf_drop_return', ctf_only=True,
        source='id-Software/Quake-2 372afde ctf/g_items.c:2300, ctf/g_ctf.h:84-101',
    ),
    'item_tech4': ItemSpec(
        classname='item_tech4', kind='tech', label='TECH4',
        amount=1, respawn=60.0, respawn_rule='ctf_drop_return', ctf_only=True,
        source='id-Software/Quake-2 372afde ctf/g_items.c:2322, ctf/g_ctf.h:84-101',
    ),
}

_Q2_ENTITIES: Dict[str, EntitySpec] = {
    'info_player_start': EntitySpec(
        classname='info_player_start', role='spawn',
        bbox=BBox((-16.0, -16.0, -24.0), (16.0, 16.0, 32.0)),
        required_by=('yamagi',),  # Yamagi SelectSpawnPoint errors without info_player_start (QUAKE2_SPIKE.md s8)
        source='q2pro 601a8df src/game/g_spawn.c:156; Yamagi src/game/player/client.c:SelectSpawnPoint',
    ),
    'info_player_deathmatch': EntitySpec(
        classname='info_player_deathmatch', role='spawn',
        bbox=BBox((-16.0, -16.0, -24.0), (16.0, 16.0, 32.0)),
        required_by=('q2pro', 'yamagi'),
        source='q2pro 601a8df src/game/g_spawn.c:157',
    ),
    'info_player_team1': EntitySpec(
        classname='info_player_team1', role='team_spawn',
        bbox=BBox((-16.0, -16.0, -24.0), (16.0, 16.0, 32.0)),
        ctf_only=True,
        source='id-Software/Quake-2 372afde ctf/g_spawn.c:159, ctf/g_ctf.c:441-509',
    ),
    'info_player_team2': EntitySpec(
        classname='info_player_team2', role='team_spawn',
        bbox=BBox((-16.0, -16.0, -24.0), (16.0, 16.0, 32.0)),
        ctf_only=True,
        source='id-Software/Quake-2 372afde ctf/g_spawn.c:160, ctf/g_ctf.c:441-509',
    ),
    'misc_teleporter': EntitySpec(
        classname='misc_teleporter', role='teleporter_trigger', is_brush=False,
        bbox=BBox((-32.0, -32.0, -24.0), (32.0, 32.0, -16.0)),        # g_misc.c:1680-1681
        trigger_bbox=BBox((-8.0, -8.0, 8.0), (8.0, 8.0, 24.0)),       # g_misc.c:1690-1691
        source='q2pro 601a8df src/game/g_misc.c:1660-1694, g_spawn.c:234',
    ),
    'misc_teleporter_dest': EntitySpec(
        classname='misc_teleporter_dest', role='teleporter_dest', is_brush=False,
        bbox=BBox((-32.0, -32.0, -24.0), (32.0, 32.0, -16.0)),        # g_misc.c:1706-1707
        dest_z_offset=10.0,                                           # g_misc.c:1634 (other->s.origin[2] += 10)
        hold_ms=160,                                                  # g_misc.c:1638 (pm_time = 160 >> PM_TIME_SHIFT)
        source='q2pro 601a8df src/game/g_misc.c:1616-1658,1696-1709, g_spawn.c:235',
    ),
    'trigger_push': EntitySpec(
        classname='trigger_push', role='push_trigger', is_brush=True,
        default_speed=1000.0,                                         # g_trigger.c:384 (velocity = movedir * speed * 10)
        source='q2pro 601a8df src/game/g_trigger.c:354-386, g_spawn.c:182',
    ),
    'trigger_teleport': EntitySpec(
        classname='trigger_teleport', role='teleporter_trigger', is_brush=True,
        ctf_only=True,                                                # does not exist in baseq2; ThreeWave CTF only
        source='id-Software/Quake-2 372afde ctf/g_spawn.c:249, ctf/g_ctf.c:3420-3457',
    ),
    'info_teleport_destination': EntitySpec(
        classname='info_teleport_destination', role='teleporter_dest', is_brush=False,
        dest_z_offset=16.0,                                           # ctf/g_ctf.c:3420-3457 (+16 units up)
        ctf_only=True,                                                # does not exist in baseq2; ThreeWave CTF only
        source='id-Software/Quake-2 372afde ctf/g_spawn.c:250, ctf/g_ctf.c:3420-3457',
    ),
}

_Q2_MOVERS: Dict[str, MoverSpec] = {
    'func_plat': MoverSpec(
        classname='func_plat',
        default_speed=200.0,    # g_func.c:486 (map key 200 * 0.1 = 20 u/frame -> 200 u/s at 10 Hz)
        default_accel=50.0,     # g_func.c:491 (map key 50 * 0.1 = 5 u/frame^2 -> 500 u/s^2 at 10 Hz)
        default_decel=50.0,     # g_func.c:496 (map key 50 * 0.1 = 5 u/frame^2 -> 500 u/s^2 at 10 Hz)
        default_lip=8.0,        # g_func.c:504
        default_wait=3.0,       # g_func.c:340 (plat_hit_top dwell = 3s)
        spawnflag_bits={
            1: 'PLAT_LOW_TRIGGER',
        },
        source='id-Software/Quake-2 372afde game/g_func.c:SP_func_plat',
    ),
    'func_door': MoverSpec(
        classname='func_door',
        default_speed=100.0,    # g_func.c:1773 (doubled in deathmatch :1776)
        default_accel=None,     # defaults to effective speed (g_func.c:1783)
        default_decel=None,     # defaults to effective speed (g_func.c:1788)
        default_lip=8.0,        # g_func.c:1798
        default_wait=3.0,       # g_func.c:1793
        dm_speed_mult=2.0,      # g_func.c:1776-1779
        spawnflag_bits={
            1: 'DOOR_START_OPEN',
            4: 'DOOR_CRUSHER',
            8: 'DOOR_NOMONSTER',
            16: 'DOOR_ANIMATED',
            32: 'DOOR_TOGGLE',
            64: 'DOOR_ANIMATED_FAST',
        },
        source='id-Software/Quake-2 372afde game/g_func.c:SP_func_door',
    ),
    'func_door_rotating': MoverSpec(
        classname='func_door_rotating',
        default_speed=100.0,    # g_func.c:1961
        default_accel=None,     # defaults to speed (g_func.c:1966)
        default_decel=None,     # defaults to speed (g_func.c:1971)
        default_wait=3.0,       # g_func.c:1976
        default_distance=90.0,  # g_func.c:1945 (degrees)
        spawnflag_bits={
            1: 'DOOR_START_OPEN',
            2: 'DOOR_REVERSE',
            4: 'DOOR_CRUSHER',
            8: 'DOOR_NOMONSTER',
            16: 'DOOR_ANIMATED',
            32: 'DOOR_TOGGLE',
            64: 'DOOR_X_AXIS',
            128: 'DOOR_Y_AXIS',
        },
        source='id-Software/Quake-2 372afde game/g_func.c:SP_func_door_rotating',
    ),
    'func_door_secret': MoverSpec(
        classname='func_door_secret',
        default_speed=50.0,     # g_func.c:2971 (hard-coded 50)
        default_accel=50.0,
        default_decel=50.0,
        default_wait=5.0,       # g_func.c:2967
        spawnflag_bits={
            1: 'SECRET_ALWAYS_SHOOT',
            2: 'SECRET_1ST_LEFT',
            4: 'SECRET_1ST_DOWN',
        },
        source='id-Software/Quake-2 372afde game/g_func.c:SP_func_door_secret',
    ),
    'func_button': MoverSpec(
        classname='func_button',
        default_speed=40.0,     # g_func.c:1193
        default_accel=None,     # defaults to speed (g_func.c:1198)
        default_decel=None,     # defaults to speed (g_func.c:1203)
        default_lip=4.0,        # g_func.c:1213
        default_wait=3.0,       # g_func.c:1208
        spawnflag_bits={},
        source='id-Software/Quake-2 372afde game/g_func.c:SP_func_button',
    ),
    'func_train': MoverSpec(
        classname='func_train',
        default_speed=100.0,    # g_func.c:2474
        default_accel=None,     # equals speed (g_func.c:2478)
        default_decel=None,     # equals speed (g_func.c:2478)
        spawnflag_bits={
            1: 'TRAIN_START_ON',
            2: 'TRAIN_TOGGLE',
            4: 'TRAIN_BLOCK_STOPS',
        },
        source='id-Software/Quake-2 372afde game/g_func.c:SP_func_train',
    ),
    'path_corner': MoverSpec(
        classname='path_corner',
        default_speed=0.0,
        default_wait=0.0,
        spawnflag_bits={
            1: 'PATH_CORNER_TELEPORT',
        },
        source='id-Software/Quake-2 372afde game/g_func.c:train_next, game/g_misc.c:SP_path_corner',
    ),
}

# Standard Q2 entity skill/mode filter spawnflags (g_local.h: SPAWNFLAG_NOT_EASY..COOP)
Q2_ENTITY_FILTER_SPAWNFLAGS = 0x100 | 0x200 | 0x400 | 0x800 | 0x1000

Q2 = GameSpec(
    name='q2',
    aliases=('q2', 'quake2'),
    # Player boxes: q2pro 601a8df src/game/p_client.c:1044-1045, src/common/pmove/template.c:847-870
    standing_box=BBox((-16.0, -16.0, -24.0), (16.0, 16.0, 32.0)),     # 56 tall
    ducked_box=BBox((-16.0, -16.0, -24.0), (16.0, 16.0, 4.0)),        # 28 tall (template.c:866)
    view_height=22.0,                 # q2pro src/common/pmove/template.c:760,870
    ducked_view_height=-2.0,          # q2pro src/common/pmove/template.c:867
    eye_height=46.0,                  # 22 - (-24) = 46u above feet
    body_height=32.0,                 # mid-torso height above feet
    # Pickup box: q2pro 601a8df src/game/g_items.c:866-885 (centred -15..15, rests at floor + 15;
    # map entities must be written at floor + 16 so droptofloor() does not startsolid and G_FreeEdict)
    pickup_box=BBox((-15.0, -15.0, -15.0), (15.0, 15.0, 15.0)),
    pickup_origin_z=15.0,             # q2pro src/game/g_items.c:866-867 (resting height after droptofloor)
    pickup_write_z=16.0,              # q2pro src/game/g_items.c:880-885 (+16 clears startsolid; matches .def -16..16)
    corner_pickup_box=None,
    artifact_pickup_box=None,
    artifact_origin_z=16.0,
    corner_origin_classes=frozenset(),  # empty: Q2 has no corner-origin items
    corner_origin_shift=0.0,
    center_z24_prefixes=(),
    spawnflags_on_items=False,        # SpawnItem() zeroes spawnflags (g_items.c:985-993)
    # Movement: q2pro 601a8df src/common/pmove/common.c:22-43, template.c:19-49,536-539,690-692
    step_height=18,                   # q2pro src/common/pmove/template.c:19
    jump_velocity=270.0,              # q2pro src/common/pmove/template.c:690-692 (velocity[2] += 270, floor 270)
    jump_height=56,                   # 45.56 apex + airborne 18u step (PM_AirMove -> PM_StepSlideMove); 58u measured at 8 ms
    gravity=800.0,                    # q2pro src/game/g_main.c:115 (sv_gravity 800)
    max_speed=300.0,                  # q2pro src/common/pmove/common.c:29 (pmp->maxspeed 300)
    max_velocity=2000.0,              # q2pro src/game/g_main.c:114 (sv_maxvelocity 2000)
    friction=6.0,                     # q2pro src/common/pmove/common.c:30 (6 default)
    air_accelerate_friction=4.0,      # q2pro src/common/pmove/common.c:43 (4 when air accelerate enabled)
    stop_speed=100.0,                 # q2pro src/common/pmove/template.c:45
    duck_speed=100.0,                 # q2pro src/common/pmove/template.c:46
    accelerate=10.0,                  # q2pro src/common/pmove/template.c:47
    water_accelerate=10.0,            # q2pro src/common/pmove/template.c:48
    water_speed=400.0,                # q2pro src/common/pmove/template.c:49
    air_control='q2_default',         # sv_airaccelerate 0 default (main.c:2220): PM_Accelerate(..., 1) (template.c:536-539)
    air_accelerate=0.0,               # q2pro src/server/main.c:2220 (sv_airaccelerate 0 default)
    air_wishspeed_cap=30.0,           # q2pro src/common/pmove/template.c:326-340 (when sv_airaccelerate > 0)
    server_fps=10,                    # q2pro src/server/main.c:2215 (sv_fps 10 default)
    server_fps_variants=(10, 40, 60), # 10 Hz stock default; 40 or 60 Hz on Q2PRO servers (main.c:2215)
    sound_hear_dist=2080.0,           # q2pro src/client/sound/main.c:638,854 (SOUND_FULLVOLUME 80 + 1/0.0005 = 2080u for ATTN_NORM; id client/snd_dma.c:569)
    push_default_speed=1000.0,        # q2pro src/game/g_trigger.c:384
    weapons=_Q2_WEAPONS,
    items=_Q2_ITEMS,
    ctf_items=_Q2_CTF_ITEMS,
    entities=_Q2_ENTITIES,
    spawn_classes=(
        'info_player_start',
        'info_player_deathmatch',
        'info_player_team1',
        'info_player_team2',
    ),
    required_spawn_classes=('info_player_start', 'info_player_deathmatch'),
    team_spawn_classes=('info_player_team1', 'info_player_team2'),
    teleporter_triggers=('misc_teleporter',),
    teleporter_dests=('misc_teleporter_dest',),
    ctf_teleporter_triggers=('trigger_teleport',),
    ctf_teleporter_dests=('info_teleport_destination',),
    push_trigger='trigger_push',
    key_labels=frozenset({'RL', 'RG', 'BA', 'CA', 'JA', 'MH', 'QUAD', 'INVULN', 'PSHIELD', 'PSCREEN'}),
    armor_health_labels=frozenset({'BA', 'CA', 'JA', 'MH'}),
    major_resource_labels=frozenset({'BA', 'CA', 'MH'}),
    check_key_labels=frozenset({'BA', 'CA', 'MH', 'QUAD'}),
    vprofile_item_labels={
        'item_armor_body': 'BA',
        'item_armor_combat': 'CA',
        'item_armor_jacket': 'JA',
        'item_quad': 'Quad',
        'item_invulnerability': 'Invuln',
        'weapon_rocketlauncher': 'RL',
        'weapon_railgun': 'RG',
        'weapon_grenadelauncher': 'GL',
        'weapon_hyperblaster': 'HB',
        'weapon_bfg': 'BFG',
        'item_health_mega': 'MH',
        'item_flag_team1': 'flag',
        'item_flag_team2': 'flag',
    },
    ammo_quantities={
        'shells': (10, 10),
        'bullets': (50, 50),
        'cells': (50, 50),
        'grenades': (5, 5),
        'rockets': (5, 5),
        'slugs': (10, 10),
    },
    ammo_matching_weapons={
        'shells': frozenset({'SG', 'SSG'}),
        'bullets': frozenset({'MG', 'CG'}),
        'cells': frozenset({'HB', 'BFG'}),
        'grenades': frozenset({'GL'}),
        'rockets': frozenset({'RL'}),
        'slugs': frozenset({'RG'}),
    },
    movers=_Q2_MOVERS,
    entity_filter_spawnflags=Q2_ENTITY_FILTER_SPAWNFLAGS,
    double_jump_carry_vel=180.0,  # pmove.c:705 (PM_CatagorizePosition velocity[2] <= 180 ground threshold)
)


GAMES: Dict[str, GameSpec] = {'qw': QW, 'q2': Q2}
_BY_ALIAS: Dict[str, GameSpec] = {
    alias: spec for spec in (QW, Q2) for alias in spec.aliases
}


def get_game(name: str = 'qw') -> GameSpec:
    """Return the GameSpec for a game name or alias ('qw', 'q1', 'q2', etc.)."""
    key = (name or 'qw').strip().lower()
    if key not in _BY_ALIAS:
        valid = ', '.join(sorted(GAMES))
        raise ValueError(f'Unknown game {name!r} (expected one of: {valid})')
    return _BY_ALIAS[key]
