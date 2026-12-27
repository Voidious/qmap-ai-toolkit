# Player-hull traffic and dead-wing analysis

`trafficprofile.py` predicts where mode-specific shortest routes concentrate on
the same **directed 16-unit player-hull graph** used by `vprofile.py` (supporting
both Quake 1 BSP29/BSP2 and Quake 2 BSP38 `IBSP:38`/`QBSP:38`). It reports
approximate demand-weighted betweenness, predicted dead wings and overloaded
choke candidates, not actual player traffic or a map-balance score. On Quake 2
BSPs, single and `--diff` reports start with a one-line `game: q2` header.

Requires the full toolkit Python environment: NumPy, SciPy, Numba, and Matplotlib
for PNGs. No engine, reference assets or demos are needed for ordinary analysis.

```bash
python3 qmap/trafficprofile.py map_b1.bsp --mode ca --json traffic.json --png traffic.png
python3 qmap/trafficprofile.py q2map_b1.bsp --mode OpenTDM --json traffic.json --png traffic.png
python3 qmap/trafficprofile.py q2ra2_b1.bsp --mode OpenRA2 --arena 1 --json traffic.json --png traffic.png
python3 qmap/trafficprofile.py map_b1.bsp map_b2.bsp --mode tdm --png-dir figures/
python3 qmap/trafficprofile.py --diff map_b1.bsp map_b2.bsp --mode ffa --json diff.json --png shift.png
python3 demos/traffic.py dm6.bsp match1.mvd match2.mvd --mode ca --json validation.json --png observed.png
python3 demos/traffic.py q2dm1.bsp match1.mvd2.gz --mode OpenFFA --whole-demo --json validation.json --png observed.png
```

Diagnostics exit **0** (advisory). Input/configuration errors and explicit budget
refusals exit **2**. An analysis without usable demand reports missing coverage;
it does not label all floor dead or claim the map passed. JSON includes every
floor cell, endpoint projection, sampled pair, unreachable route and warning.
Output paths cannot overwrite input BSPs/demos, and PNG/JSON paths must differ.
Both CLIs create missing parent directories for their JSON and PNG outputs.
Demo input validation completes before output parent directories are created.

## Movement and demand

The graph includes vprofile's walk/step, jump, directed drop, gap-jump, teleport
and simulated push-pad edges. Doors/plats count as open; `func_wall` is solid.
There is no new movement inference. Edge costs are vprofile model units, not
measured seconds: teleports cost 48 units rather than zero, preventing zero-cost
cycles from making shortest-path counts undefined. Parallel edges to the same
node use their minimum cost, not extra copies of the same route.

| Mode | Game | Demand families |
| --- | --- | --- |
| `ca` / `OpenRA2` | QW / Q2 | Ordered deathmatch spawn-to-spawn pairs (items ignored; `ra2` and `ca` alias `OpenRA2` on Q2; pass `--arena N` on multi-arena OpenRA2 maps to scope spawns and reachable floor to arena `N`). |
| `tdm` / `OpenTDM` | QW / Q2 | Ordered major-item pairs: QW RL/LG/armor/MH/powerups; Q2 RL/RG/BA/CA/JA/MH/powerups (`games.*.key_labels`). |
| `ffa` / `OpenFFA` | QW / Q2 | Both spawn and major-item families, each with equal total demand. |
| `ctf` / `CTF` | QW / Q2 | Flag-to-flag, each flag to/from its own base exits, and cross-base exit pairs; equal total mass per available family. |
| `auto` | QW / Q2 | `ctf`/`CTF` if team-1 flag exists, otherwise `ffa`/`OpenFFA`. Use an explicit mode for reproducible comparisons. |

Mode names are matched case-insensitively on the CLI. On Q2 BSPs, `ra2`/`ca`,
`tdm`, `ffa`, and `ctf` normalize to `OpenRA2`, `OpenTDM`, `OpenFFA`, and `CTF`;
on Q1 BSPs, Q2-only `OpenRA2`/`ra2`/`OpenTDM`/`OpenFFA` are rejected. Cross-game
Q1 vs. Q2 `--diff` comparisons are also rejected. On multi-arena OpenRA2 maps
(multiple distinct `arena` keys on `info_player_deathmatch`), pass `--arena N`
to analyze one arena at a time — both demand pairs and reachable floor are
scoped to that arena so chokes and densities match a standalone arena rather
than being diluted across disconnected arenas.

Demand is **not** weighted by respawn timers, weapon strength, team strategy,
player count or observed demo behavior. Missing families are reported, and
remaining available families share the demand mass. Duplicate endpoint positions
do not create self-routes. Spawnflags excluding deathmatch suppress that endpoint.
Pickup projection reuses itemprofile's supported floor/touch stance rules.

CTF exits are continuing components of a 384-unit **directed geodesic shell**
(16 units inward / 32 outward), with at least three floor cells. Continuation
must reach the opposing flag without returning inside the base shell. Nearby
floor cells connect a component only through local walk/jump/drop edges. This
is a fixed-radius base-boundary heuristic, not semantic room recognition; small
maps may provide only flag routes, while a wide open flag room can merge several
real exits into one shell component. Adaptive shell expansion is not implemented.
Flag projection is bounded to nearby supported floor (64 XY / 96 Z), but does
not test wall/LOS separation, so a stance across a thin partition remains a
possible false match. Wall-aware projection is not implemented.
CTF uses the shared floor/swim graph,
**not** ctfprofile's grapple graph. Hook-only travel is absent.

At most `--max-pairs 256` ordered pairs are sampled without replacement by
default, stratified across families with `--seed 0`. Family weight is preserved
after sampling. Pair enumeration is ordered by endpoint coordinates, avoiding
sampling changes from entity-list reordering. JSON records the possible/sample counts and selected IDs. Set a
larger cap (maximum 4096) to check convergence; no confidence interval is implied.
Refusals protect against over 512 endpoints, a million candidate pairs or 150,000
floor nodes. The underlying shared floor scan still runs before the node limit.

## What the scores mean

For each sampled source, Dijkstra distances define a shortest-path DAG. A
target-weighted [Brandes dependency accumulation](https://doi.org/10.1080/0022250X.2001.9990249)
splits demand in proportion to the number of equal shortest paths. Logarithmic
path counts avoid overflow in large grids. The absolute tie tolerance is 1e-7
model units. It does not distribute demand onto longer but tactically useful routes.

- `route_share`: fraction of **successfully routed** demand visiting a cell,
  including source/target cells. This is the heatmap quantity (0..1).
- `betweenness`: the same fractional demand excluding each pair's endpoints.
- `routed_weight` / `unreachable_weight`: successful versus missing selected
  demand. Disconnected directed pairs do not silently become zero-length routes.
- `relative_density`: mean route share on a local floor patch divided by mean
  route share on all spawn-reachable cells. This is not a probability.

All floor nodes are retained in JSON, with a separate spawn-reachable mask.
Maps without spawns or applicable endpoints remain inspectable but cannot
establish traffic/dead-wing coverage. Requesting TDM on an itemless CA map is
not a clean pass.

## Diagnostics and figures

Local floor patches lie within world-aligned `--patch-grid 128` XY squares and
64-unit height bands. They are split into actual local graph components, so two
rooms across a wall do not borrow one another's traffic. Diagnostic regions
join nearby walk/jump/drop cells (XY displacement at most 16 on each axis,
height change at most `44u` in QW / `56u` in Q2); teleports, long gaps and pads do not join regions.

- **Predicted dead wings:** contiguous low-density floor covering at least
  `--min-region-area 16384` square units, with patch density at most
  `--dead-fraction 0.05` of the map average.
- **Overloaded choke candidates:** connected patches with density at least
  `--choke-multiple 4` times average and peak endpoint-excluding cell betweenness
  at least `--choke-share 0.25`. A busy endpoint alone is not a choke. These can be hot hubs rather than narrow doorways;
  inspect geometry / vprofile passage widths before calling one a choke.

These are configurable **heuristics**, not thresholds calibrated to human
balance judgments. Near-wall floor, camping space or a longer alternate route
can be cold under shortest-path demand without being undesirable design.

PNGs show separate world-aligned 128-unit Z slices with a shared route-share
scale (up to 32 slices). A square-root color mapping (`--heatmap-gamma 0.5`)
makes secondary routes visible without changing scores or clipping peaks;
`--heatmap-gamma 1` restores linear colors. Before/after share the same mapping
and maximum, and colorbar ticks remain in raw route-share units. Signed shift
colors remain linear. Diffs use identical settings and resolved modes, common
world XY and floor height rounded to 4 units. Matched cells show signed raw
route-share shifts; added floor uses green hollow rings and removed floor small
gray crosses. Both remain visible at the same XY when floor Z changes. Before/after
use a common color scale and extent. Endpoint changes are reported explicitly:
different demand, unresolved mappings or sampled physical pairs are not a
geometry-only experiment; ID renaming alone does not change demand. Floor shifts across the
4-unit quantization boundary appear as added/removed, not forced matches.
Python callers may use `draw(after, destination, before=before)`; it computes
the comparison when `difference` is omitted, with the same compatibility checks.

## Human MVD comparison

`demos/traffic.py` compares alive **player-seconds**, not raw update counts, with
the prediction on the same reachable floor patches (auto-dispatching QuakeWorld
`.mvd` to `demos/mvd.py` and Q2PRO `.mvd2` / `.mvd2.gz` to `demos/mvd2.py`). On
QuakeWorld demos, CA uses complete KTX round windows (countdown + 5 through round
stats) and other modes use match-begun/over prints. On Quake 2 demos, OpenTDM
uses `Fight!` through `Match ended.` (including `Timelimit hit. Match ended.` and
`Tie game, N to M.`): overtime (`adding ... overtime.`) and sudden death keep the
window unbroken, timeout resumes (`Game resuming in ...` followed by `Fight!`) do
not split the match, timeout-paused frames (`PM_FREEZE`) are marked non-alive by
`demos/mvd2.py` and excluded from `eligible_player_seconds`, and aborted/empty
matches (`Match aborted.` from `vote abort`, `<name> has ended the match.` from
admin `break`, or `Match canceled, no players remaining.`) are excluded rather
than paired with their trailing end print (forfeit endings with `Match ended.`
remain complete windows). Plain DM, OpenFFA, OpenRA2, and CTF recordings without text
start/end prints require `--start`/`--end` or `--whole-demo`. Unfinished starts
are never paired with an end after the next match restart. There is no silent
whole-demo fallback: incomplete recordings refuse unless `--skip-incomplete`
explicitly records/omits them. `--start` / `--end` select explicit seconds;
`--whole-demo` opts into possible warmup contamination.

Player intervals require alive endpoints and a gap at most 0.25 seconds (matching
both QuakeWorld and Quake 2's fixed 10 Hz / 0.1 s MVD2 frame cadence). Player
origins are converted to feet (-24 units) and projected to nearby supported floor
(within 32 XY, floor at most 8 above / 96 below the feet). Rejected time and
matched fractions are reported; on Quake 2 demos, unmatched time typically comes
from high-airborne drops or grapple arcs (`dz > 96u`), mid-shaft `func_plat` lift
travel, and water/slime swimming. On multi-arena OpenRA2 demos analyzed with
`--arena N`, alive players in other arenas also fall outside arena `N`'s
reachable floor and count as unmatched time, reducing `matched_fraction` without
affecting arena `N`'s patch correlation or hot/cold ratio. Duplicate demo bytes are refused; filename map
tags, when present, must match the BSP stem, and `.mvd2` demos additionally check
embedded `mvd_serverdata` map names against the BSP stem (refusing wrong-map
demos and restricting multi-map recordings to segments matching the BSP). This
does not prove the recorded build matches the BSP. Final roster team/name state
and unknown message-block tails remain limitations of the minimal MVD reader. CA,
CTF, and QW TDM select named red/blue players by default, matching names
case-insensitively after trimming whitespace (on Q2 `.mvd2`, `ctf_r`/`ctf_b`
skins normalize to `red`/`blue` while other skins are exposed as their skin name
such as `male/grunt` or `female/jezebel`). Use `--teams clan1,clan2` (or
`--teams male/grunt,female/jezebel` on Q2 OpenTDM) for custom rosters; FFA,
OpenFFA, OpenTDM, and OpenRA2 include all named players unless a filter is supplied.
Coverage reports included/excluded player counts and excluded team names, with
CLI warnings for exclusions or empty runs.

For movement verticality (`demos/vert.py`) on 10 Hz Q2 `.mvd2` tracks, a standard
Q2 jump (`2 * 270 / 800 = 0.675 s`) spans 6–7 airborne samples (7 samples 75% of the
time, 6 otherwise), so `floor_z(..., win=0.6)` (±0.3 s / 7 samples) can leak small
apex floor lifts on flat-floor jumps in the 7-sample case while keeping cross-game
parity with QuakeWorld. Callers auditing flat strafe-jump chains can pass
`movement_height(per, win=0.8)` (±0.4 s / 9 samples) to suppress flat-jump apex lift
completely, noting that wider rolling-minimum windows increase stair/ramp/ledge-approach
lookahead in `airborne`.

Spearman rank correlation is tie-aware, over patches with at least four cells,
including zero-occupancy patches. A visited-only correlation is also reported.
Predicted upper/lower quartile occupancy densities provide a hot/cold check;
ties are retained and constant predictions have no defined correlation. Results
include pooled occupancy, per-demo median/range, parser unknown-message counts,
input hashes and exact windows. No frame-level p-values or independent-sample
claims are made: spatial neighbors and frames are highly dependent. Occupancy
also measures fighting/camping time, whereas topology predicts traversal demand.

The measured reference validation and its limits are in
[`gallery/traffic/VALIDATION.md`](../gallery/traffic/VALIDATION.md).
