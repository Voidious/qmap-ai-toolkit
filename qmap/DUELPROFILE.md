# Duel Spawn Vulnerability, Recovery & Comeback-Loop Diagnostics

`duelprofile.py` evaluates 1v1 duel spawn placement, respawn vulnerability, out-of-control recovery, and the trailing player's comeback loop (`YA + MH` in QuakeWorld, `CA + MH` in Quake 2) on any compiled Quake 1 (`BSP29` / `BSP2`) or Quake 2 (`IBSP38` / `QBSP38`) map. It reuses `vprofile.py`'s player-hull movement graph (with game-calibrated rocket-jump routing enabled by default — disable with `--no-rj` — so RJ-gated perches like `naked3` RA/MH, `naked4` RA, `dapak12` MH, and `q2dm1`/`q2rdm2` MH resolve cleanly), `itemprofile.py`'s item projection, and exact raycasting (hull-0 + `func_wall` in QW, `trace.py` `MASK_SOLID` brush tracing in Q2).

For generator-side spawn picking before or between compiles, `pick_spawns.py --mode duel` selects a classic-sized duel spawn set (default `7`, matching the `5–7` `info_player_deathmatch` spawns of classic duel maps) rather than maximizing up to 16+ spots.

Requires Python 3, `numpy`, `numba`, and `matplotlib` (for PNG output) for `duelprofile.py`; `pick_spawns.py` is stdlib-only.

## Usage

```bash
# Compiled BSP duel spawn + YA+MH comeback profile (RJ routing enabled by default)
python3 qmap/duelprofile.py map_b1.bsp --json map_b1.duel.json --png map_b1.duel.png

# Batch multiple maps (walk-only mode disables RJ perch resolution with --no-rj)
python3 qmap/duelprofile.py map_a.bsp map_b.bsp --png-dir figs/ --json batch.duel.json

# Generator-JSON duel spawn solver (default 7 spawns, 320u min spacing, recovery-balanced)
python3 qmap/pick_spawns.py map_b1.json --mode duel --count 7
```

`duelprofile.py` exits **0** by default (advisory diagnostic); invalid inputs exit **2**.

## What It Measures

1. **Spawn Inventory & Spacing (`info_player_deathmatch`)**
   - Counts actual `info_player_deathmatch` entities separately from `info_player_start` (which QuakeWorld does not use for deathmatch respawns).
   - Measures mutual eye-level (`+46u`) LOS pairs between spawns, min/median 3D spacing, inter-spawn `1,000u` `ATTN_NORM` sound-range share, and median directed spawn-to-spawn walk time (`320 u/s`).

2. **Respawn Vulnerability from `RA` and `MH` Control Spots**
   - **Sound exposure (`1,000u` `ATTN_NORM` proxy):** 3D distance from `RA` and `MH` stances to each spawn (banded as `< 900u` within, `900–1,100u` near clip, `> 1,100u` beyond). Actual audibility is also gated by server PHS.
   - **Direct LOS:** eye-to-body (`+46u -> +32u`) hull-0 + `func_wall` visibility from `RA`, `MH`, and `RA`'s dominant local overlook vantage.
   - **Interception time (`intercept_min_s`):** fastest directed physical travel time (`model_cost / 320`, stripping synthetic RJ HP weights) from `RA` or `MH` to each spawn.
   - **Time-to-LOS (`time_to_los_s`):** minimum travel time from `RA` or `MH` to any reachable vantage (`<= 1,200u`) with direct eye-to-body LOS onto the spawn (`0.0s` when directly visible from `RA` or `MH`).

3. **Out-of-Control Recovery (Walk-Only from Each Spawn)**
   - A freshly respawned player has no Rocket Launcher to rocket-jump, so all spawn recovery paths run on the walk/step/jump/drop/lift/swim/teleporter graph:
     - **Nearest viable weapon** (`RL`, `LG`, `GL`, `SNG`, `SSG`), **nearest strong weapon** (`RL`, `LG`), **nearest recovery armor** (`YA`, `GA`), **nearest health** (`H15`, `H25`, `MH`), and **combined viable weapon + recovery armor** (`weapon_plus_armor_s`, in either order).
     - **Weapon-race margin (`race_margin_s`):** `min(RA -> W, MH -> W) - (spawn -> W)` in seconds. Positive values mean the freshly respawned player reaches their nearest viable weapon before the controller at `RA` or `MH` can beat them to it.
     - **Hot / trapped flags (shared thresholds with `pick_spawns.py --mode duel`):** `hot_spawn` flags spawns under immediate threat (`intercept_min_s < 1.0s` or direct LOS from `RA`/`MH` or Q2 `BA`/`MH`); `trapped_recovery` flags spawns stranded `> 4.0s` from `YA`/`GA` (`> 4.9s` from `CA`/`JA` in Q2), `> 2.5s` from a viable weapon (`> 3.5s` in Q2), unable to walk to any recovery armor or viable weapon walk-reachable from at least one spawn, or losing the weapon race while under `< 1.5s` controller pressure. All five QW classics have `1–3` hot spawns (`0–3` with direct `RA`/`MH` LOS) and `0–2` `trapped_recovery` flags (from contested weapon races near control items), whereas none exceeds `3.43s` armor or `3.89s` weapon+armor recovery.

4. **Trailing-Player `YA + MH` Comeback Loop vs. `RA`'s Dominant Overlook**
   - Locates `RA`'s **dominant local overlook**: the reachable vantage on `RA`'s connected room/ledge (within `160u` XY, `±32u` Z, and mutual eye LOS to `RA`) that overlooks the largest floor area `>= 64u` below within `1,200u`.
   - Measures the shortest `YA <-> MH` round-trip cycle, the fraction of each leg exposed to `RA`'s stance and `RA`'s dominant overlook, whether a **sheltered** `YA <-> MH` cycle exists avoiding `RA`'s overlook, whether `YA` or `MH` itself is directly overlooked, and the **`YA <-> MH` to `RA <-> YA` cycle ratio**.

5. **Dual-Purpose Quad Placement (`quad_placement`)**
   - When `item_artifact_super_damage` (`QUAD`) is present, records whether it sits on an RJ-only perch (`rj_only`), its 3D distance to every `RA`/`YA`/`MH`/`RL` stance, and whether it shares eye-level LOS with any of those major duel items (both classic Quad maps in `duel_refs.json`, `ztndm3` and `dapak12`, place `QUAD` on an `rj_only` perch with `any_eye_los_to_major = False`, `604–1,724u` from major duel items).

## Classic Reference Bands & `dm4` Negative Control

Measured across the five classic QuakeWorld duel maps (`aerowalk`, `ztndm3`, `dapak12`, `naked3`, `naked4`) plus `dm4` (*The Bad Place*, from nQuake's `gpl_maps.pk3`) as a negative control in [`gallery/profiles/duel_refs.json`](../gallery/profiles/duel_refs.json) (`schema_version`, `tool_sha256`, per-map `bsp_sha256`, and `source` provenance retained; `dm4` is excluded from `REFERENCE` bands):

| Map | Role | DM spawns | Mutual LOS | `intercept_min` med | `time_to_los` med | Max rec weap | Max rec YA/GA | Max weap+arm | Safe weap race | `YA <-> MH` cycle (sheltered) | `YA<->MH / RA<->YA` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `aerowalk` | classic | 6 | 0 | 1.89s | 0.23s | 1.68s | 3.02s | 3.89s | 5/6 (83%) | 2.60s *(2.60s)* | 0.30× |
| `ztndm3` | classic | 7 | 1 | 2.33s | 0.61s | 2.01s | 2.90s | 3.66s | 3/7 (43%) | 7.94s *(8.63s stance; ledge crosses MH pit)* | 1.04× |
| `dapak12` | classic | 6 | 1 | 2.32s | 1.20s | 1.75s | 2.30s | 2.84s | 4/6 (67%) | 5.34s *(5.34s)* | 0.85× |
| `naked3` | classic | 5 | 0 | 2.01s | 0.00s | 0.87s | 1.97s | 2.06s | 4/5 (80%) | 5.92s *(5.92s)* | 0.91× |
| `naked4` | classic | 6 | 0 | 2.00s | 1.11s | 1.42s | 3.43s | 3.82s | 5/6 (83%) | 5.17s *(5.17s; YA2 6.59s)* | 0.55× |
| **`dm4`** | **neg. control** | **6** | **1** | **2.86s (HIGH)** | **1.69s (HIGH)** | **1.59s** | **5.34s (HIGH)** | **5.76s (HIGH)** | **5/6 (83%)** | **14.87s *(15.49s, HIGH)*** | **3.23× (HIGH)** |

Note what separates `dm4` from the five classics — and what does **not**:
- **Median respawn exposure does *not* isolate `dm4`:** `dm4` grades `HIGH` on `intercept_min_median_s` (`2.86s` vs. `1.89–2.33s`) and `time_to_los_median_s` (`1.69s` vs. `0.00–1.20s`), meaning its *median* spawn is actually **slower** to intercept and **less** immediately exposed than the classics (four of its six spawns sit tucked down separate corridors, while only its extremes — `S4` `68u` from RA at `0.21s` intercept and `S0` dead-ended at MH — are severe). `dm4`'s failure shows up in recovery, the `YA + MH` comeback loop, and disengage geometry:
- **Broken `YA + MH` comeback engine:** on all five classics, `YA <-> MH` runs in **2.6–7.9s** (`0.30×–1.04×` of `RA <-> YA`), and on four of five (`aerowalk`, `dapak12`, `naked3`, `naked4`) with **0% exposure** to both `RA` and `RA`'s dominant overlook (`ztndm3`'s MH sits directly underneath `RA`'s balcony, still `8.6s` avoiding `RA`'s stance). On `dm4`, `RA + RL2 + YA` stack tightly (`RA <-> YA` `4.6s` w/ 1 RJ, `473u` 3D; `RA -> RL2` `0.2s`) while `MH` sits in a deep dead-end corridor (`YA <-> MH` `14.9s` / `15.5s` sheltered — **`3.23×` slower than `RA <-> YA`**).
- **Stranded armor recovery:** every spawn on all five classics reaches `YA` or `GA` in **`<= 3.43s`** and viable weapon + armor in **`<= 3.89s`**. On `dm4`, spawning at `MH` leaves the trailing player **`5.34s`** from the nearest armor (`GA1`) and **`5.76s`** from weapon + armor (`10.6s` walk / `8.4s` RJ from `YA1`), while the `RA` room spawn sits `68u` from `RA` in direct LOS (`0.21s` intercept).
- **Disengage collapse (via `combatprofile.py`):** paired with `combatprofile.py --ref duel`, `dm4` also trips `disengage_p90_s = 3.29s` (**EXTREME** vs. `0.89–1.25s` classic duel band) and `overlook_net_p95 = 0.152` (**HIGH** vs. `0.099–0.134`).

## Quake 2 (`IBSP38` / `QBSP38`) Mode & Reference Bands

When given a compiled Quake 2 BSP (`IBSP:38` or `QBSP:38`), `duelprofile.py` switches automatically to Q2 physics, audio, LOS tracing, item roles, and Q2 duel reference bands, printing a one-line `game: q2` header at the top of the report. On generator JSON with `game='q2'`, `pick_spawns.py --mode duel` uses the same Q2 speed (`300 u/s`), respawn sound radius (`1,080u` `ATTN_IDLE`), control/recovery item classes, and spawn-flag thresholds, checks Q2 duel recovery ceilings (`3.05s` weapon / `4.36s` CA/JA / `5.05s` combo from `q2duel1`–`q2duel8` and `koldduel1`), and enforces Q2's `66u` spawn headroom and `64×64` `dmspot` floor-pad footprint clearance.

### Q2 Parameter & Item Mapping

| Concept | QuakeWorld (`BSP29`) | Quake 2 (`IBSP38` / `QBSP38`) | Source (`qmap/games.py`) |
| --- | --- | --- | --- |
| Walk speed | `320 u/s` | `300 u/s` | `games.Q2.max_speed` (`pmp->maxspeed`) |
| Respawn sound radius | `1,000u` (`ATTN_NORM`, PHS-gated) | `1,080u` (`ATTN_IDLE`, PVS-gated; `±100u` edge band) | `EV_PLAYER_TELEPORT` (`misc/tele1.wav`, `80 + 1/(2×0.0005)`; item pickups use `2,080u` `ATTN_NORM` in `games.Q2`) |
| LOS kernel | Hull-0 + `func_wall` (`vprofile._los_multi_exact`) | Brush trace `MASK_SOLID` (`trace.q2_box_trace*`) | `qmap/trace.py` |
| Rocket-jump defaults | `240u` max Z, `40 HP` | `244.5u` max Z, `48.7 HP` | `games.Q2.rj_defaults()` |
| Control items (top armor + mega) | `RA`, `MH` | `BA` (`item_armor_body`), `MH` (`item_health_mega`) | `duel_model(games.Q2)` |
| Recovery armor | `YA`, `GA` | `CA` (`item_armor_combat`), `JA` (`item_armor_jacket`) | `Q2_RECOVERY_ARMOR` |
| Viable weapons | `RL`, `LG`, `GL`, `SNG`, `SSG` | `RL`, `RG`, `SSG`, `CG`, `HB`, `GL` | `Q2_VIABLE_WEAPONS` |
| Strong weapons | `RL`, `LG` | `RL`, `RG` | `Q2_STRONG_WEAPONS` |
| Health | `H15`, `H25`, `MH` | `H10`, `H25`, `MH` | `Q2_HEALTH_KINDS` |
| `trapped_recovery` thresholds | `> 2.5s` weapon, `> 4.0s` `YA`/`GA`, `< 1.5s` lost race | `> 3.5s` weapon, `> 4.9s` `CA`/`JA`, `< 1.5s` lost race | `duel_model()` (shared with `pick_spawns.py`) |
| Comeback loop | `YA <-> MH` vs. `RA <-> YA` (`RA` overlook) | `CA <-> MH` vs. `BA <-> CA` (`BA` overlook) | JSON metric keys stay unified with QW |

### Q2 Reference Bands (`gallery/profiles/q2_duel_refs.json`)

Measured across the 11 duel-tagged Q2 benchmark maps (`q2duel1`..`8`, `koldduel1`, `q2dm1`, `q2rdm2`) with Q2-calibrated RJ enabled in [`gallery/profiles/q2_duel_refs.json`](../gallery/profiles/q2_duel_refs.json) (`duelprofile.py` loads these bands automatically on BSP38 and degrades cleanly to `n/a` if the JSON is absent in a standalone `qmap/` copy):

| Map | Armor / MH | DM spawns | Mutual LOS | `intercept_min` med | `time_to_los` med | Max rec weap | Max rec CA/JA | Max weap+arm | Safe weap race | `CA <-> MH` cycle (sheltered) | `CA<->MH / BA<->CA` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `q2duel1` (Aerowalk) | `BA`, `2 JA`, `MH` | 6 | 0 | 1.66s | 0.43s | 1.83s | 3.17s | 3.69s | 5/6 (83%) | n/a *(no CA)* | n/a |
| `q2duel2` (GRIND) | `3 CA`, `MH` | 6 | 1 | 3.84s | 2.78s | 2.22s | 4.36s | 4.69s | 6/6 (100%) | 4.63s *(4.63s)* | n/a *(no BA)* |
| `q2duel3` (Brutal Force) | `CA`, `2 JA`, `MH` | 6 | 0 | 3.83s | 1.51s | 1.91s | 2.35s | 3.26s | 5/6 (83%) | 4.34s *(4.34s)* | n/a *(no BA)* |
| `q2duel4` (Out the Window) | `BA`, `CA`, `2 JA`, `MH`* | 6 | 1 | 6.40s | 3.44s | 2.72s | 3.83s | 5.05s | 6/6 (100%) | n/a *(MH1 unresolved)* | n/a |
| `q2duel5` (Mortal Coil) | `2 CA` *(no BA/MH)* | 8 | 1 | n/a | n/a | 1.81s | 3.21s | 3.32s | n/a | n/a | n/a |
| `q2duel6` (ikdm3) | `BA`, `CA`, `MH` | 5 | 0 | 4.17s | 2.04s | 2.93s | 12.78s | 12.92s | 2/5 (40%) | 8.95s *(8.95s)* | 0.71× |
| `q2duel7` (Gom Jabbar) | `BA`, `MH`* *(no CA/JA)* | 8 | 2 | 4.62s | 3.21s | 3.05s | n/a | n/a | 5/8 (63%) | n/a | n/a |
| `q2duel8` (The Rage) | `BA`, `2 CA`, `JA`, `MH` | 8 | 1 | 2.46s | 0.77s | 2.96s | 3.42s | 3.79s | 5/8 (63%) | 2.78s *(2.78s)* | 0.25× |
| `koldduel1` (Bio Rust) | `2 CA`, `JA`, `MH` | 6 | 0 | 3.66s | 2.36s | 2.27s | 3.90s | 4.38s | 5/6 (83%) | 9.46s *(9.46s)* | n/a *(no BA)* |
| `q2dm1` (The Edge) | `2 CA`, `JA`, `MH` | 10 | 0 | 6.28s | 2.72s | 6.59s | 7.67s | 10.36s | 9/10 (90%) | 4.74s *(4.74s, 2 RJ)* | n/a *(no BA)* |
| `q2rdm2` (Chastity Belt) | `2 CA`, `MH` | 10 | 1 | 3.31s | 2.15s | 3.96s | 8.62s | 8.66s | 6/10 (60%) | 5.26s *(5.26s, 3 RJ)* | n/a *(no BA)* |

Key Q2 caveats when reading these bands:
- **Q2 respawn sound is `ATTN_IDLE` (`1,080u`), PVS-gated (unlike `2,080u` `ATTN_NORM` item pickups):** Q2's `respawn()` sets `EV_PLAYER_TELEPORT`, which plays `misc/tele1.wav` client-side at `ATTN_IDLE` (`dist_mult = 2 × 0.0005 = 0.001`, `SOUND_FULLVOLUME = 80` → `1,080u` linear clip) and is only transmitted when the respawning player is in the listener's **PVS** (whereas item pickups use `ATTN_NORM` `2,080u` PHS-gated, as in `itemprofile.py`). Across the 11 Q2 references at `1,080u`, `10–96%` of spawn-to-spawn pairs and `17–100%` of spawns from `BA`/`MH` sit within linear clip (`q2duel4` 1/6, `q2dm1` 3/10, `q2duel6` 4/5, `q2duel8` 8/8). Treat the 3D distance proxy as an upper bound because PVS culls further.
- **Classic Q2 `2 CA + MH` layouts omit `BA`, leaving the sheltered loop metric with little signal in Q2:** 6 of the 11 reference maps (`q2duel2`, `q2duel3`, `q2duel5`, `koldduel1`, `q2dm1`, `q2rdm2`) have no `BA`, so there is no top-armor overlook to avoid and the sheltered `CA <-> MH` cycle trivially equals the shortest cycle. Even on the two `BA + CA + MH` references (`q2duel6`, `q2duel8`), `BA` does not overlook `CA <-> MH`, so `sheltered == shortest` on every Q2 reference map — treat the sheltered cycle figures as having little diagnostic signal in Q2 until Q2 maps with `BA`-overlooked loops (or an alternative control-armor role) are modeled. Likewise, because fewer than `5` reference maps populate `ya_mh_to_ra_ya_ratio` (`n=2`: `q2duel6` `0.71×`, `q2duel8` `0.25×`), `load_q2_reference()` skips grading it (`ref sparse / n/a`) rather than grading against a 2-map band.
- **Sparse/outlier edges:** `q2duel5` has neither `BA` nor `MH` (so control-spot metrics are `n/a`); `q2duel7` has no `CA`/`JA`; `q2duel4` and `q2duel7` have unresolved `MH1` stances under current stance modeling (`q2duel4` sets the high edge of `intercept_min_median_s` at `6.40s` with only `BA` as the controller); `q2duel6` (`2,674k` floor with a single `CA`) sets the high ceiling on `recovery_armor_max_s` (`12.78s`) and `weapon_plus_armor_max_s` (`12.92s`), while 10-spawn multi-mode maps (`q2dm1`, `q2rdm2`) widen `dm_spawns` (`10`) and `recovery_weapon_max_s` (`6.59s` on `q2dm1`).

## Model Limits & Caveats

- **Small five-map sample (`range` bands are narrow):** `REFERENCE` is the raw min–max of five classic maps, so the two `'range'` bands (`intercept_min_median_s` `1.89–2.33s` and `time_to_los_median_s` `0.00–1.20s`) are very narrow. Treat a `LOW` or `HIGH` grade there as a descriptive pacing cue (faster vs. slower respawn contact than those five maps) rather than an automatic failure; weight worst-case recovery (`recovery_armor_max_s`, `weapon_plus_armor_max_s`) and the `YA <-> MH` comeback loop (`ya_mh_best_cycle_s`, `ya_mh_to_ra_ya_ratio`) much more heavily.

- **Static graph & stock speed:** all times divide model cost by QuakeWorld's stock `320 u/s` walk speed (bunnyhopping at `~450–500 u/s` runs ~1.4–1.6× faster on open flats). Moving `func_door` brushes count as open; triggered `func_plat` lifts (`targetname`) are omitted.
- **Acoustic proxy:** `1,000u` 3D distance approximates stock QW `ATTN_NORM` linear attenuation, but actual audibility also depends on server PHS leaves and player/listener origins.
- **No live spawn-selector simulation:** KTX `/1on1` applies spawn-avoidance rules (avoiding the most recent spawn and nearby enemy spawns); `duelprofile.py` evaluates every spawn's static geometry and timing rather than simulating match state.
- **Diagnostic, not a hard gate:** `1–3` hot spawns (`aerowalk` 3, `naked3` 3, `ztndm3` 2, `naked4` 2, `dapak12` 1) or a deliberately risky `MH` pit under `RA` (like `ztndm3`) create lively duel tension when balanced by fast worst-case weapon/armor recovery and a viable `YA + MH` comeback loop.
