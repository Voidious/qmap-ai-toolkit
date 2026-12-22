# Item diagnostics

These tools inform design review. They do not rate balance, establish pickup
availability under every mod, or replace a live match.

## Inventory, quantities and frequency

```bash
python3 qmap/itemprofile.py /path/to/map.bsp --inventory-only --json inventory.json
```

Inventory reads actual BSP29/BSP2/BSP2-RMQ or Quake 2 BSP38 (`IBSP:38`/`QBSP:38`)
entities, keeps distinct IDs for duplicates (RL1, RL2, GA1, GA2 / BA1, BA2), and
records class, flags, raw origin and XY pickup center. On Q2 BSPs, single and diff
reports begin with a one-line `game: q2` header so they cannot be mistaken for Q1
reports. `spawnflags & 2048` items are listed separately as not-deathmatch. Other
mode/mod conventions are not guessed. Unknown item classes and override fields
are reported rather than silently assigned invented quantities.

`supply` counts embedded pickups and estimates loose ammo/ordinary health from
`qmap/games.py` (`H15`/`H25` and small/big ammo splits in standard QuakeWorld;
`H2`/`H10`/`H25` and uniform ammo boxes in standard Quake 2). Weapon
pickup ammo, MH, armor absorption, backpacks, respawn timers, weapon-stay, and
player counts are not converted into a fictitious supply-per-minute total. Quantity definitions
and centered-versus-corner box conventions follow
[id Software's items.qc](https://github.com/id-Software/Quake/blob/master/QW/progs/items.qc)
(QW) and [q2pro `g_items.c`](https://github.com/q2pro/q2pro) (Q2, see table below).
For temporal frequency, record the server's real rules and actual pickup events;
the BSP alone cannot establish consumption or respawn pressure.

## Relative placement

```bash
python3 qmap/itemprofile.py /path/to/map.bsp --json placement.json --png placement.png
python3 qmap/itemprofile.py first.bsp second.bsp --json comparison.json --png-dir figures
```

Full mode uses the existing vprofile player-hull movement graph. The default
`vprofile.profile()` and CLI outputs are unchanged; a new explicit
`with_navigation=True` option exports an internal graph bundle for tools.
No AST instrumentation or absolute workspace paths are needed.

Main JSON fields:

- `items`: inventory plus `projection`, with `center_stance`, conservative
  `nearby_touch_stance`, or `unresolved`. A missing stance is not proof that a
  classic-map item is unavailable to a real player.
- `pairs`: **directed** key-item routes (QW: RL/LG/armor/MH/powerups; Q2:
  RL/RG/BA/CA/JA/MH/powerups — there is no lightning gun in Q2). `model_cost` is the
  existing graph's cost: horizontal movement plus jump/gap costs, lift rides,
  swim-out edges, and fixed teleporter/pad links. `est_walk_s` divides the full
  `model_cost` — including jump/gap penalties and fixed teleporter/pad link
  costs — by the game's walk speed (`320 u/s` QW, `300 u/s` Q2) for a rough walking
  transit estimate (bunnyhopping/strafe-jumping is faster on flat
  runs; this is still a model estimate, not demo-timed play). Ascent, descent,
  edge kinds and ratio to map travel median retain context. `--paths` adds
  stance coordinates for inspecting the actual modeled route.
- `world_eye_los`: world-BSP rays at the projected standing eye positions (Q1
  hull-0; Q2 `MASK_OPAQUE` via `qmap/trace.py`, matching Q2 `visible()` so glass
  `CONTENTS_WINDOW` does not block visual sightlines, while nearby touch
  projection still uses `MASK_SOLID`). It is not a complete projectile/splash or
  moving-door/func_wall visibility test.
- `nearest_matching_weapon`: nearest matching gun **to** an ammo cache by
  directed model cost. Shells can also support the spawn shotgun; not every
  distant reserve needs an SSG beside it.
- `rl_lg_resource_groups` (QW) / `rl_rg_resource_groups` (Q2): each RL + LG/RG +
  armor/MH trio. Minimum visit cost
  considers all orders, and cycle cost considers return to the start (both also
  reported as `minimum_visit_walk_s` and `cycle_walk_s` at `320`/`300 u/s`). These
  visit locations, not necessarily three simultaneously available pickups.
  Common-eye counts sample up to 256 reachable stances, seed 7, with a 1,200-unit
  three-dimensional radius to each target. Zero means no sampled common view,
  not no possible control position. An unresolved target gives `null`, not 0.
- CLI text output also summarizes directed major-resource (`RA`/`YA`/`MH` in QW;
  `BA`/`CA`/`MH` in Q2)
  transit legs, two-item and three-item round-trip cycles
  (walk-only, plus best-with-RJ physical transit with the `health_cost ×
  health_weight` penalty stripped when `--rj` is passed), and item-to-item 3D
  separation as a rough acoustic proxy against `ATTN_NORM` linear clip (`1,000u`
  QW / `2,080u` Q2, `±100u` edge band). Actual audibility depends on server
  PHS, linear falloff, and player/listener origins rather than item centers.
- `geometry_profile`: the input map's geometry/travel context, excluding old
  item-route measures that would become misleading after a hypothetical move.

Route costs are nullable. Unsupported endpoints and disconnected directions
are never silently treated as zero or straight-line substitutes. The movement
model includes ordinary steps/jumps, limited gap jumps, drops, `func_plat` lifts
(parsed from submodel bounds + `height`/bbox travel and `speed`), and the existing
teleport/pad approximations; it cannot certify all real QW movement tricks.
Floor reachability is the existing union from recognized starts, not a claim
that every modeled region belongs to one strongly connected arena.

## Rocket-jump augmented routing (`--rj`)

```bash
python3 qmap/itemprofile.py /path/to/map.bsp --rj --json placement_rj.json
python3 qmap/itemprofile.py /path/to/map.bsp --rj --rj-health-cost 0 --json placement_ca.json
```

Passing `--rj` builds a ceiling-checked rocket-jump graph (up to
`--rj-max-z`, per-game default `240`u QW / `~244.5`u Q2, and `--rj-max-horiz`, default `192`u, with
configurable `--rj-time-cost`, `--rj-health-cost` [default `40` QW / `~48.7` Q2; set `0` for Clan Arena], and `--rj-health-weight`) **alongside** the default walk+jump+lift
graph:

- `pairs[*].rj`: directed RJ route cost, `rj_hops`, `rj_health_cost`,
  `cost_delta`, `time_saved_s`, `cost_reduction_pct`, and `unlocked_by_rj`
  (routes newly opened from walk-unreachable perches).
- `rj_shortcuts`: map-level count of improved and unlocked pairs, median/max
  savings, `rj_only_items` (pickups resolved via `rj_projection` on RJ-only
  perches), and `top_shortcuts`.
- `rl_lg_resource_groups[*]`: adds `rj_minimum_visit_cost`, `rj_cycle_cost`,
  and `rj_visit_savings` alongside walk+jump+lift trio costs.
- `geometry_profile.high_ground_counterability`: high-ground platform
  classification (`walk`, `walk+rj`, `rj_only`, `none`) and paired
  control-inversion speed from `vprofile.py --rj`.

Projection looks below the spawn origin within the standard 256-unit item
drop range. Centered armor/weapons and corner-origin health/ammo are treated
differently. A nearby touch stance may be used only with horizontal trigger
overlap, vertical overlap and a clear world ray. That is a conservative
diagnostic, not an exact item-toss/trigger simulation. Inspect unresolved spots
in the client and retain them in inventory totals.

The figure places pickups over reachable floor, with unresolved ones marked x,
and shows a directed matrix. Gray entries are unknown. Stacked floors can
overlap in plan; use sections and actual views before judging control.

## Compare two builds (`--diff`)

```bash
python3 qmap/itemprofile.py --diff map_b1.bsp map_b2.bsp --json diff.json --png diff.png
```

`--diff` compares two builds of the same game (cross-game Q1 vs. Q2 diffs are
rejected). Pickups are paired across builds by `kind` and nearest 3D center
within `64u` rather than entity-list ID order (with a fallback pairing any
single leftover unmatched pickup of the same `kind` on both sides, so moving a
unique BA/MH/RL more than `64u` stays tracked as a move with route deltas
intact); inserting or reordering entities does not produce phantom moves or
mispaired route shifts, and remaining unmatched pickups are reported as added
or removed. The report tracks supply deltas, item moves/additions/removals,
numeric route-cost shifts (`>= 1u`), and `value <-> None` route availability
transitions (`[lost]`/`[gained]`). Diff PNGs show moved pickups (cyan dashed
arrows), added pickups (`+` green ring), removed pickups (`-` red ring), and
the matched route-cost delta matrix.

## Compare a proposed move without editing a map

```bash
python3 qmap/itemprofile.py map.bsp --move LG1=320,848,192 --json proposed.json
```

Coordinates are **pickup center X,Y and intended floor Z**, not entity origin.
The report is labeled hypothetical, retains the input BSP hash and records the
move. It never writes a BSP. A candidate settling on a different floor remains
unresolved. Moves do not check spawn margins, item overlap or every box edge;
the generator checker, compiled hull check and runtime still own those checks.
Compare candidates on the same geometry and sample, not against a universal
"minimum weapon distance". `prepare()` and `analyze()` can reuse one graph when
evaluating several candidate placements from Python.

The JSON has `schema_version: 1`, BSP SHA256 and tool-source hashes. Its quantity
basis is explicit. Figures use map-local scales. See
[`gallery/items/README.md`](../gallery/items/README.md) for reference evidence
and the substantial unsupported-endpoint caveats.

## Verify generated pickups in a real server

```bash
python3 qmap/itemcheck.py generated.json edicts.txt --json runtime.json
```

Capture a plain `edicts` dump from an authorized local MVDSV server **after item
settling**, in a mode where the generated items should exist. This checker is
offline: it starts no server, sends no RCON requests, and handles no credentials.
It matches class counts, one-to-one XY centers, bounding-box bottoms against
intended floors, and active `SOLID_TRIGGER`/pickup touch functions. Mismatches
exit nonzero. Runtime ammo/heal values and source hashes are retained.

This was exercised against MVDSV 0.33's text format. Mod-suppressed pickups,
custom classes/touch functions, a truncated dump or different output format
can fail intentionally; diagnose the mode/format before blaming the map.
The check does not simulate a player acquiring an item, prove approach fairness,
or validate timers/combat balance.

## Quake 2 items and respawn timers

Per-game constants and item tables live in `qmap/games.py` (`games.QW`, `games.Q2`).
All Quake 2 numbers below come from [q2pro](https://github.com/q2pro/q2pro) at `601a8df`
(`src/game/g_items.c`, `src/game/p_weapon.c`), matching id Software's Quake 2 3.21
(`id-Software/Quake-2` at `372afde`).

Key structural differences from QuakeWorld:

- **Centred pickup box (`droptofloor`, `g_items.c:861-885`)**: every Q2 pickup uses a
  centred `-15 -15 -15` to `15 15 15` bounding box that rests with its origin 15 units
  above the floor after `droptofloor()`. Map entities must be written at `floor + 16`
  (matching Q2 editor `.def` `-16..16` boxes), because placing a `-15..15` box flush at
  `floor + 15` triggers `startsolid` in `droptofloor()` and deletes the item via
  `G_FreeEdict`. There is no Q1-style corner-origin shift for health or ammo boxes
  (`GAME=q2` writes and analyses all items centred).
- **No spawnflags on ordinary items (`SpawnItem`, `g_items.c:985-993`)**: `SpawnItem()`
  zeroes `spawnflags` on ordinary pickups, so health variants are four distinct classnames
  (`item_health_small`, `item_health`, `item_health_large`, `item_health_mega`) rather than
  spawnflag bits on `item_health`.
- **Respawn vs. `quantity`**: respawn delays are per pickup handler, not blindly copied
  from `gitem_t.quantity` (on weapons `quantity` is ammo consumed per shot; on ammo boxes it
  is ammo count; only powerups, power armor, and DM utilities pass `ent->item->quantity` to
  `SetRespawn`). Dropped items never respawn.

| Classname | Kind | Label | Grants | DM respawn | Source (`q2pro` `601a8df`) |
| --- | --- | --- | --- | --- | --- |
| `weapon_shotgun` | weapon | `SG` | 10 shells | 30 s | `g_items.c:1182`, `p_weapon.c:119-147` |
| `weapon_supershotgun` | weapon | `SSG` | 10 shells | 30 s | `g_items.c:1207`, `p_weapon.c:119-147` |
| `weapon_machinegun` | weapon | `MG` | 50 bullets | 30 s | `g_items.c:1231`, `p_weapon.c:119-147` |
| `weapon_chaingun` | weapon | `CG` | 50 bullets | 30 s | `g_items.c:1259`, `p_weapon.c:119-147` |
| `weapon_grenadelauncher` | weapon | `GL` | 5 grenades | 30 s | `g_items.c:1320`, `p_weapon.c:119-147` |
| `weapon_rocketlauncher` | weapon | `RL` | 5 rockets | 30 s | `g_items.c:1347`, `p_weapon.c:119-147` |
| `weapon_hyperblaster` | weapon | `HB` | 50 cells | 30 s | `g_items.c:1375`, `p_weapon.c:119-147` |
| `weapon_railgun` | weapon | `RG` | 10 slugs | 30 s | `g_items.c:1404`, `p_weapon.c:119-147` |
| `weapon_bfg` | weapon | `BFG` | 50 cells | 30 s | `g_items.c:1429`, `p_weapon.c:119-147` |
| `ammo_shells` | ammo | `shells` | 10 | 30 s | `g_items.c:1463`, `:482` |
| `ammo_bullets` | ammo | `bullets` | 50 | 30 s | `g_items.c:1479`, `:482` |
| `ammo_cells` | ammo | `cells` | 50 | 30 s | `g_items.c:1495`, `:482` |
| `ammo_grenades` | ammo | `grenades` | 5 | 30 s | `g_items.c:1290`, `:482` |
| `ammo_rockets` | ammo | `rockets` | 5 | 30 s | `g_items.c:1511`, `:482` |
| `ammo_slugs` | ammo | `slugs` | 10 | 30 s | `g_items.c:1527`, `:482` |
| `item_armor_jacket` | armor | `JA` | 25 (max 50, 30% save) | 20 s | `g_items.c:36`, `:642`, `:1084` |
| `item_armor_combat` | armor | `CA` | 50 (max 100, 60% save) | 20 s | `g_items.c:37`, `:642`, `:1068` |
| `item_armor_body` | armor | `BA` | 100 (max 200, 80% save) | 20 s | `g_items.c:38`, `:642`, `:1052` |
| `item_armor_shard` | armor | `SHARD` | +2 | 20 s | `g_items.c:589-594`, `:642`, `:1100` |
| `item_health_small` | health | `H2` | +2 (ignores max) | 30 s | `g_items.c:1889-1901`, `:549` |
| `item_health` | health | `H10` | +10 | 30 s | `g_items.c:1874-1885`, `:549` |
| `item_health_large` | health | `H25` | +25 | 30 s | `g_items.c:1905-1916`, `:549` |
| `item_health_mega` | health | `MH` | +100 (decays 1/s after 5 s) | 20 s after holder ≤ 100 | `g_items.c:1920-1932`, `:513-522` |
| `item_quad` | powerup | `QUAD` | Quad Damage | 60 s | `g_items.c:1546-1556`, `:166` |
| `item_invulnerability` | powerup | `INVULN` | Invulnerability | 300 s | `g_items.c:1569-1579`, `:166` |
| `item_enviro` | powerup | `ENVIRO` | Environment Suit | 60 s | `g_items.c:1630-1640`, `:166` |
| `item_breather` | powerup | `BREATHER` | Rebreather | 60 s | `g_items.c:1609-1619`, `:166` |
| `item_silencer` | powerup | `SILENCER` | Silencer | 60 s | `g_items.c:1592-1602`, `:166` |
| `item_power_screen` | powerup | `PSCREEN` | Power Screen | 60 s | `g_items.c:1115-1124`, `:694` |
| `item_power_shield` | powerup | `PSHIELD` | Power Shield | 60 s | `g_items.c:1136-1145`, `:694` |
| `item_adrenaline` | utility | `ADREN` | full heal in DM (+1 max HP when `!deathmatch`) | 60 s | `g_items.c:1667-1675`, `:186-198` |
| `item_bandolier` | utility | `BANDO` | raised ammo caps + 50 bullets, 10 shells | 60 s | `g_items.c:1681-1689`, `:210-244` |
| `item_pack` | utility | `PACK` | raised ammo caps + 1 box of all 6 ammos | 180 s | `g_items.c:1695-1703`, `:246-315` |

Weapons respawn in 30 s unless `DF_WEAPONS_STAY` is enabled (`p_weapon.c:127`).
`weapon_blaster` is always owned and has no `world_model` (`g_items.c:1158-1160`), so it
cannot be placed in a map (doing so crashes `q2proded` with `PF_setmodel: NULL`) and is
excluded from the 33-item placeable pickup table above (its weapon stats remain in
`games.Q2.weapons['blaster']`). `item_ancient_head` and `key_*` entities are single-player
only and are likewise excluded from the multiplayer DM table.
ThreeWave CTF adds `item_flag_team1`/`item_flag_team2` (30 s dropped return) and
`item_tech1`..`item_tech4` (60 s dropped respawn; `id-Software/Quake-2` `372afde`
`ctf/g_items.c:2211-2322`, `ctf/g_ctf.h:84-101`).
