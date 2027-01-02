# 3D BSP Combat Exposure, Overlook Asymmetry & Disengage Analyzer

`combatprofile.py` runs `numba`-accelerated 3D visibility and time-to-cover diagnostics on any compiled Quake BSP29/BSP2 or Quake 2 BSP38 (`IBSP:38`/`QBSP:38`) map. It reuses `vprofile.py`'s walkable 16-unit player-hull floor nodes and exact BSP raycasting (Q1 hull-0; Q2 `MASK_SOLID` via `qmap/trace.py`, including static `func_wall` submodels) so every reachable floor cell is evaluated across all 3D azimuths and elevations — replacing `sightlines.py`'s 2D axial X/Y blind spots and extending `vprofile.py`'s map-wide overlook averages into spatial heatmaps and actionable hotspots.

Requires Python 3, `numpy`, `numba`, and `matplotlib` (for PNG heatmaps).

## Usage

```bash
# Single map with classic duel reference bands, JSON report, and floor-sliced PNG heatmap
python3 qmap/combatprofile.py map_b1.bsp --ref duel --json map_b1.combat.json --png map_b1.combat.png

# Larger 4v4 TDM / multi-player map against the 10-map large classic pool
python3 qmap/combatprofile.py map_b1.bsp --ref large --png-dir figs/

# Batch multiple maps (or compare against all 15 classics)
python3 qmap/combatprofile.py map_b1.bsp map_b2.bsp --ref all --png-dir figs/ --json batch.json

# Quake 2 BSP38 map (defaults to --ref q2duel; use --ref q2dm, q2all, or auto)
python3 qmap/combatprofile.py q2map_b1.bsp --ref auto --json q2map_b1.combat.json

# Instagib rail-only sightline report (longest hitscan lines, cross-arena LOS, spawn exposure)
python3 qmap/combatprofile.py map_b1.bsp --instagib --json map_b1.instagib.json

# Layout review diff mode (_b1 vs _b2) with metric deltas and spatial diff PNG
python3 qmap/combatprofile.py --diff map_b1.bsp map_b2.bsp --ref duel \
  --json diff.json --png map_b1_vs_b2.diff.png
```

Diagnostics exit **0** by default (advisory); invalid inputs or maps without reachable spawns exit **2**.

## Per-Cell Metrics

All metrics are computed on every reachable 16-unit player-hull floor node (`eye = floor + 46`, `body = floor + 32`), using exact iterative hull-0 BSP visibility against up to `--sample-cap` (default `1400`) deterministically bucketed, area-weighted 3D floor representatives (exact 16u all-pairs when reachable cells `<= sample_cap`):

1. **True 3D Combat Sightline Length (`sightline_3d_*`)**
   - Longest clear 3D distance (`sqrt(dx^2 + dy^2 + dz^2)`) from a reachable floor cell to any other reachable floor cell with unobstructed eye-to-body hull-0 LOS across arbitrary azimuths and elevations, up to `--max-sightline` (default `4096u`).
   - If any unobstructed line exceeds `--max-sightline`, per-cell summary metrics and heatmaps cap at `--max-sightline` (rather than silently dropping the line), JSON flags `sightline_capped` / `sightline_capped_cells`, and `top_sightlines` reports the true traced 3D/2D lengths tagged `[capped >Nu]` so you can raise `--max-sightline` on very large CTF or open maps.
   - Reports `p50`, `p90`, `max`, plus the top 5 spatially distinct sightlines with endpoints, 2D horizontal distance, `dz`, and elevation angle.

2. **Overlook Asymmetry (`overlooked_by_*`, `overlooks_*`, `overlook_net_*`)**
   - Within `--overlook-range` (default `1200u`, matching `vprofile.py`) and `--overlook-dz` (default `64u`), separates:
     - `overlooked_by`: reachable floor area `>= overlook_dz` **above** a cell that has direct eye-to-body LOS down onto it.
     - `overlooks`: reachable floor area `>= overlook_dz` **below** a cell that the cell can shoot down onto.
   - Signed asymmetry `overlook_net = overlooks_share - overlooked_by_share`:
     - **Strongly negative** (`overlook_net_p05` tail): **uncountered kill boxes** (low ground hammered from above with little counter-overlook).
     - **Strongly positive** (`overlook_net_p95` tail): **oppressive perches** (high ground dominating large floor area with little counter-overlook).
   - Also reports absolute high-ground area in thousands of square units (`overlooked_by_area_k_p90`, `overlooks_area_k_p90`) and clustered `killbox_share` / `perch_share` so kill-box and perch severity remain comparable across compact duel maps (`~1,080k–1,600k`) and large multi-player maps (`~1,400k–4,710k`).

3. **Disengage / Time-to-Cover (`disengage_*`)**
   - Minimum walking distance (and time at QuakeWorld's `320 u/s` `sv_maxspeed`) along `vprofile.build_floor_graph()`'s player-hull movement graph (walk/step, jump, drop, gap jump, lift, water swim, push pad, and teleporters at `48u` = `0.15s`) to reach real cover via **any** of:
     - **Regional overlooker escape**: break hull-0 LOS from **`>= 50%`** of the dominant overlooker's high-ground region (active overlooking samples within `192u` horizontally and `<= 48u` vertically of the highest-threat vantage) **and** cut total `overlooked_by` area by **`>= 50%`**, without stepping into significantly higher exposure (`<= 1.15×`, or `<= 1.5×` when eliminating all overlookers completely),
     - **Exposure halving**: cut total visible-floor exposure area by **`>= 50%`**,
     - **Active-watcher break**: break LOS from **`>= 50%`** of the floor currently watching the starting cell without stepping into significantly higher total exposure (`<= 1.15×`) or newly overlooked ground (so turning a 90° corridor corner counts as real cover while open shooting galleries stay exposed), or
     - **Sheltered cover**: reach un-overlooked floor (`dom_obs < 0`) with visible area `<= 64k` sq units (`--shelter-area-k`, roughly a `256×256` enclosed room, capped at 15% of map area on tiny synthetic maps); when starting overlooked, reaching shelter also requires breaking LOS from `>= 50%` of the starting dominant overlooker region so climbing level with shooters in full view does not count as cover.
   - Cells that start un-overlooked and already see `<= shelter_area` count as already in cover (`0.0s`).

## Choosing `--ref` and Classic Reference Bands

Match `--ref` to your map's floor area and target player count:

- **`--ref duel`** (`1,081k–1,600k` sq u): 5 compact 1v1 / small FFA classics (`aerowalk`, `dapak12`, `naked3`, `naked4`, `ztndm3`).
- **`--ref large`** (`1,394k–4,713k` sq u): 10 larger multi-player and 4v4 TDM classics (`skull`, `bravado`, `spinev2`, `ultrav`, `schloss`, `cmt4`, `dm3`, `e2m2tdm`, `cmt3`, `e1m2`). Use `--ref large` for **Clan Arena 6–12** (`~3,000k–4,200k` sq u), 4v4 TDM, and larger arenas — comparing them to `--ref duel` flags sightline and overlooked-by bands from map scale alone.
- **`--ref all`**: full 15-classic envelope.

Measured across all 15 classic QuakeWorld reference maps in `gallery/profiles/combat_refs.json` (spatial kill-box and oppressive-perch warnings are also calibrated above each pool's classic ceilings so healthy classics emit zero false warnings):

| Metric | Duel Healthy (`n=5`) | Duel Extreme | Large Healthy (`n=10`) | Large Extreme |
| --- | --- | --- | --- | --- |
| `sightline_3d_p90` (u) | `936..1236` | `> 1550` | `978..1310` | `> 1700` |
| `sightline_3d_max` (u) | `1176..1585` | `> 2000` | `1298..1888` | `> 2400` |
| `exposure_p90` (share) | `0.246..0.312` | `> 0.420` | `0.094..0.302` | `> 0.400` |
| `overlooked_by_area_k_p90` (k sq u) | `89.3..177.5` | `> 240.0` | `62.5..194.1` | `> 250.0` |
| `overlook_net_p05` (kill-box tail) | `-0.127..-0.072` | `< -0.180` | `-0.105..-0.022` | `< -0.160` |
| `overlook_net_p95` (perch tail) | `0.099..0.135` | `> 0.200` | `0.027..0.148` | `> 0.220` |
| `killbox_share` (share) | `0.061..0.211` | `> 0.300` | `0.018..0.295` | `> 0.380` |
| `perch_share` (share) | `0.036..0.074` | `> 0.140` | `0.014..0.098` | `> 0.160` |
| `disengage_p50_s` (s) | `0.40..0.49` | `> 0.70` | `0.37..0.47` | `> 0.68` |
| `disengage_p90_s` (s) | `0.89..1.24` | `> 1.70` | `0.91..1.36` | `> 1.95` |
| `disengage_overlooked_p90_s` (s) | `0.84..1.16` | `> 1.55` | `0.72..1.09` | `> 1.75` |

### Recalibrating `combat_refs.json`

Unlike `vprofile.py`'s `profiles.json` and `large_refs.json`, `gallery/profiles/combat_refs.json` stores a compact per-classic projection (pool, summary metrics, and worst kill-box / perch `hotspots`). If a change to `vprofile.py` or `combatprofile.py` shifts classic metrics, regenerate it from a local directory containing the 15 classic `.bsp` files:

```bash
python3 - <<'EOF' /path/to/classic-bsps
import json, pathlib, sys
sys.path.insert(0, 'qmap')
import combatprofile as cp

bsp_dir = pathlib.Path(sys.argv[1])
by_name = {p.stem.lower(): p for p in bsp_dir.iterdir() if p.is_file() and p.suffix.lower() == '.bsp'}
pools = [
    ('duel',  ['aerowalk', 'dapak12', 'naked3', 'naked4', 'ztndm3']),
    ('large', ['skull', 'bravado', 'spinev2', 'ultrav', 'schloss',
               'cmt4', 'dm3', 'e2m2tdm', 'cmt3', 'e1m2']),
]
rows = []
for pool, names in pools:
    for name in names:
        r = cp.combat_profile(str(by_name[name]), name=name, ref=pool)
        kb = r['killboxes'][0] if r['killboxes'] else {}
        pc = r['perches'][0] if r['perches'] else {}
        rows.append({
            'map': r['map'], 'pool': pool,
            **{k: r[k] for k in ('floor_area_k', 'eff_levels', 'spawns',
                                 'reachable_cells', 'observer_samples', 'sample_grid', 'metrics')},
            'hotspots': {
                'kb_overlooked_k': kb.get('max_overlooked_by_area_k', 0.0),
                'kb_area_k': kb.get('area_k', 0.0),
                'pc_overlooks_k': pc.get('max_overlooks_area_k', 0.0),
                'pc_overlooks_share': pc.get('max_overlooks', 0.0),
            },
        })
pathlib.Path('gallery/profiles/combat_refs.json').write_text(json.dumps(rows, indent=1) + '\n')
EOF
```

Then run `python3 -m unittest tests/test_combatprofile.py` — the parity tests will flag any `REFERENCE_DUEL`, `REFERENCE_LARGE`, or `HOTSPOT_CEILINGS` entry that needs updating.

## Quake 2 Mode (`IBSP:38` / `QBSP:38`)

When given a Quake 2 BSP38, `combatprofile.py` automatically switches to Q2 tracing (`trace.py` `MASK_SOLID`, so railgun lines stop at `CONTENTS_WINDOW` glass and static `func_wall` submodels), defaults to `--ref q2duel` (or accepts `--ref q2dm`, `--ref q2all`, and `--ref auto`), and prints a one-line `game: q2` header on single and `--diff` reports so they cannot be mistaken for Q1 output. Cross-game Q1 vs. Q2 `--diff` comparisons are rejected.

`combat_model(games.Q2)` (`calibrated: true`) combines movement and weapon constants from `qmap/games.py` with Q2 cover parameters calibrated against the 12 Quake 2 reference maps in `gallery/profiles/q2_refs.json`:

- **From `games.Q2`**: `walk_speed = 300 u/s`, `eye_height = 46u`, `body_height = 32u`, rocket `650 u/s` / `120u` splash, railgun `100 dmg` unlimited-range hitscan, and `shelter_max_sightline = 1.5 × rocket.speed = 975u` (keeping narrow corridors on `>= 975u` rail lanes from counting as already sheltered, and reporting `rail_sightline_share`).
- **Calibrated Q2 cover defaults**: CLI-overridable `--overlook-range` (`2000u`), `--exposure-cut-ratio` (`0.35`, i.e. 65% visible-floor/watcher cut), and `--shelter-area-k` (`48k` sq u), plus `killbox_disengage_s` (`0.25s`); slow-zone threshold comes from the active Q2 reference table's `disengage_p90_s` (`1.55s`). Pass `--shelter-max-sightline 0` to disable the railgun sightline shelter rule.

Measured across all 12 Quake 2 reference maps in `gallery/profiles/q2_refs.json` (`--ref q2duel`: 9 duel references `q2duel1`–`q2duel8`, `koldduel1`; `--ref q2dm`: 3 DM/TDM references `q2dm1`, `q2dm3`, `q2rdm2`; `--ref q2all`: all 12):

| Metric | Q2 Duel Healthy (`n=9`) | Q2 Duel Extreme | Q2 DM Healthy (`n=3`) | Q2 DM Extreme |
| --- | --- | --- | --- | --- |
| `sightline_3d_p90` (u) | `957..1528` | `> 1950` | `1235..1391` | `> 1800` |
| `sightline_3d_max` (u) | `1126..1765` | `> 2250` | `1653..1946` | `> 2500` |
| `exposure_p90` (share) | `0.213..0.318` | `> 0.430` | `0.191..0.338` | `> 0.450` |
| `overlooked_by_area_k_p90` (k sq u) | `78.3..173.1` | `> 235.0` | `58.5..258.6` | `> 340.0` |
| `overlook_net_p05` (kill-box tail) | `-0.121..-0.037` | `< -0.175` | `-0.134..-0.048` | `< -0.195` |
| `overlook_net_p95` (perch tail) | `0.059..0.137` | `> 0.205` | `0.063..0.166` | `> 0.245` |
| `killbox_share` (share) | `0.048..0.271` | `> 0.360` | `0.048..0.279` | `> 0.370` |
| `perch_share` (share) | `0.017..0.113` | `> 0.180` | `0.016..0.094` | `> 0.160` |
| `disengage_p50_s` (s) | `0.28..0.64` | `> 0.90` | `0.50..0.71` | `> 1.00` |
| `disengage_p90_s` (s) | `1.17..1.55` | `> 2.15` | `1.20..1.55` | `> 2.15` |
| `disengage_overlooked_p90_s` (s) | `0.50..1.14` | `> 1.65` | `0.96..1.53` | `> 2.15` |
| `rail_sightline_share` (share) | `0.083..0.686` | `> 0.850` | `0.337..0.574` | `> 0.750` |

### Instagib Rail-Only Sightline Report (`--instagib`)

Pass `--instagib` for a focused rail-only hitscan sightline report (`res['instagib']`). Because Instagib eliminates weapon/armor control and rocket splash, the report highlights the longest unobstructed 3D/2D hitscan lines, **cross-arena sightlines** spanning `>= 60%` of the arena diagonal (`--cross-arena-ratio`, plus the floor share exposed to cross-arena lines), `>= 975u` / `>= 1500u` rail lane shares, and pairwise `info_player_deathmatch` spawn-to-spawn instant-rail LOS.

## Heatmaps and Diff Mode

- **Floor-sliced PNG heatmaps (`--png` / `--png-dir`)** partition floor elevations into `1..4` natural Z bands (configurable with `--slices`) via 1D variance-minimizing breaks so stacked levels render on separate rows instead of hiding lower floors under bridges. Panels display world-coordinate `(x, y)` axes matching the coordinates printed in the text report, plotting 3D sightline length (with longest sightlines overlaid), diverging overlook asymmetry (`-killbox` red / `+perch` blue with yellow `x` and green `^` markers), and disengage time (with slow-zone `o` markers).
- **Layout diff mode (`--diff b1.bsp b2.bsp`)** compares every summary metric against the chosen reference pool (`improved`, `regressed`, `tighter`, `looser`, `unchanged`) using per-metric noise floors (`16u` lengths, `0.01` shares, `8k` sq u areas, `0.03s` times) to suppress sub-cell jitter. The shared-coordinate diff PNG uses a dark-centered diverging colormap (green = improved, dark slate = unchanged, red = worse) and overlays added-only floor in cyan and removed-only floor in violet so footprint changes stand out cleanly.

## Limitations

- Inherits `vprofile.py`'s static collision and movement model: `func_wall` submodels are solid and block LOS, free `func_plat` lifts contribute climb edges to `build_floor_graph()`, and `func_door` brushes count as open.
- Disengage uses walking/stepping/jumping/dropping/teleporter/pad travel at the game's walk speed (`320 u/s` in QW, `300 u/s` in Q2); bunnyhopping/strafe-jumping acceleration, rocket jumps, and CTF grapple hook disengages are not modeled.
- Outputs are layout diagnostics calibrated to classic QuakeWorld (`combat_refs.json`) and Quake 2 (`q2_refs.json`) reference maps, not rigid release gates — an intentional central bowl or arena sniper lane can legitimately exceed a classic band if cover and disengage stay healthy.
