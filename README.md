# qmap-ai-toolkit

**Procedural Quake 1 / QuakeWorld (multiplayer, race, and single-player) and Quake 2 (duel, TDM, FFA, CTF, RA2, Instagib, and Freeze Tag) map generation, texture synthesis, BSP verification, `.pak` packaging, and demo analysis — built for human + AI map-making workflows.**

> [!IMPORTANT]
> **AI agents building a Quake map with this toolkit: read [`GUIDE.md`](GUIDE.md) first.**
> Read **Section 3** (designing fresh skeletons, *Design for height*, item economy, duel layout & spawn design, interactive rhythm & sound cues, water & lava, CTF route structure, Quake 2 mode profiles, race map design & KTX `/race`, single-player map design, multi-map episodes & hubs, and sizing by travel distance) before designing anything, **Section 9** (40 hard-won gotchas) before texturing or running a visual pass, and **[Section 14](GUIDE.md#14-quake-2-design-pipeline-and-gotchas)** before building a Quake 2 map.

---

## What It Builds

Every map in this repository is generated from Python code — geometry, wall banding, ramps, angled prisms, lights, entities, and **every single texture** (synthesized procedurally with zero copied id Software or third-party assets: quantized to the 256-colour Quake palette into WAD2 for Quake 1 / QuakeWorld, or written directly as unquantized 24-bit RGB PNGs + `.wal_json` sidecars with no `baseq2` install for Quake 2 under `GAME=q2`).

The toolkit and [`GUIDE.md`](GUIDE.md) grew out of building **nine multiplayer maps** (Clan Arena, FFA, and CTF) for an active QuakeWorld group across **~85 delivered builds**, **29 analyzed MVD match demos**, and quantitative surveys against five classic QuakeWorld maps (`aerowalk`, `ztndm3`, `dapak12`, `naked3`, `naked4`).

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="gallery/ca_lyceum_views.jpg"><img src="gallery/ca_lyceum_views.jpg" alt="ca_lyceum preview renders: lamplit marble academy, night-sky observatory, and black fresco duel hall"></a><br>
      <sub><b><code>ca_lyceum</code></b> (Q1 Clan Arena / TDM 8–12) — error-diffused cream marble, sky oculus, hub + three distinct satellites. <a href="examples/ca_lyceum">Source</a></sub>
    </td>
    <td width="50%" valign="top">
      <a href="gallery/ctf_circuit_views.jpg"><img src="gallery/ctf_circuit_views.jpg" alt="ctf_circuit preview renders: desert sandstone citadel, glazed team tiles, and gilded cupola"></a><br>
      <sub><b><code>ctf_circuit</code></b> (Q1 CTF 8–12, mirror symmetry) — "theta" racetrack, glazed team-coloured tile, light strips climbing stairs, gilded cupola. <a href="examples/ctf_circuit">Source</a></sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="gallery/q2_duel_turbine_views.jpg"><img src="gallery/q2_duel_turbine_views.jpg" alt="q2_duel_turbine preview renders: Quake 2 industrial turbine hall, ochre catwalks, and teal condenser sump"></a><br>
      <sub><b><code>q2_duel_turbine</code></b> (Quake 2 Duel / OpenTDM 1v1) — 24-bit RGB industrial turbine hall, 4-tier asymmetric BA/CA/MH loop, lift &amp; <code>tele_pad</code>. <a href="examples/q2_duel_turbine">Source</a></sub>
    </td>
    <td width="50%" valign="top">
      <a href="gallery/q2_ctf_conduit_views.jpg"><img src="gallery/q2_ctf_conduit_views.jpg" alt="q2_ctf_conduit preview renders: Quake 2 ThreeWave CTF cobalt and crimson bases, gold central atrium, and grapple routes"></a><br>
      <sub><b><code>q2_ctf_conduit</code></b> (Quake 2 ThreeWave CTF 4v4–6v6, mirror) — cobalt vs. crimson bases, 3 LOS-independent mid lanes &amp; non-sky grapple routes. <a href="examples/q2_ctf_conduit">Source</a></sub>
    </td>
  </tr>
</table>

<p align="center">
  <a href="gallery/ca_lyceum_plan.jpg"><img src="gallery/ca_lyceum_plan.jpg" alt="ca_lyceum auto-generated two-level floor plan with heights, spawns, and items" width="100%"></a><br>
  <sub>Auto-generated multi-level floor plan (<code>template/plan.py</code>) for <code>ca_lyceum</code> — heights, spawns with facing arrows, weapons, armour, and health. See all nine Q1 maps and three Q2 examples in <a href="gallery/GALLERY.md"><code>gallery/GALLERY.md</code></a>.</sub>
</p>

---

## Getting Started

You don't need to write map generators or run BSP compilers by hand — your AI coding agent handles the Python code, compilation, geometry checks, and renders by following [`GUIDE.md`](GUIDE.md). Your job is directing the design, running around in each build, and giving playtest and visual feedback.

### What You Need

- An **AI coding agent** with shell and file access (e.g., Claude Code, Codex, or similar) running in an environment with **Python 3** (`numpy`, `pillow`, `scipy`, `matplotlib`, `numba`) and **[`ericw-tools`](https://github.com/ericwa/ericw-tools)** (`qbsp`, `vis`, `light`; `ericw-tools` 2.0 for Quake 2 `-q2bsp`, with optional `ERICW_Q2` override).
- A **QuakeWorld client** (such as [ezQuake](https://ezquake.com/)) for Q1 multiplayer/race maps, a **vanilla Quake 1 single-player engine** (such as [Ironwail](https://github.com/andrei-drexler/ironwail), [QuakeSpasm](https://quakespasm.sourceforge.net/), or [vkQuake](https://github.com/Novum/vkQuake)) for Q1 SP maps, or **Q2PRO** / **Yamagi Quake II** for Quake 2 (`IBSP:38`) builds — to load the generated `.bsp` builds, playtest, and grab screenshots for feedback.

### Example Prompts

Point your agent at this repository (the GitHub URL or a local clone) and tell it what kind of map you want to make. You can start with a single sentence or give detailed design goals up front:

#### Basic — mode, player count, and the repo link

```text
I'm looking to make a Clan Arena 8-12 player map that also supports TDM and FFA.
https://github.com/Voidious/qmap-ai-toolkit
```

That's enough for the agent to read `GUIDE.md`, ask any quick clarifying questions (like favourite or disliked maps), and pitch 3 distinct, equally viable layout concepts in plan and section before building anything.

#### Medium — adding symmetry, pacing references, and a visual direction

```text
Let's build a mirror-symmetric CTF map for 8-12 players using
https://github.com/Voidious/qmap-ai-toolkit. I'd like fast flag runs
(~10-12 seconds walking, with clean hook lines) and real vertical fights in mid
rather than flat corridors — closer to aerowalk or dapak12's height play than
stacked slabs. Keep the first builds in blockout textures until we're happy with
the layout, and aim for a volcanic basalt-and-copper look when we get to the
visual pass.
```

#### Complex — competitive layout, item economy, and review constraints

```text
Using https://github.com/Voidious/qmap-ai-toolkit, let's design an asymmetric
4v4 TDM map (also playable for 2v2 and 6-8 player FFA) sized around ztndm3 /
aerowalk travel times. Give it three distinct elevation tiers with strong
overlooks between a sunken red-armor pit, a high quad/mega balcony, and separate
RL and LG control routes — check the resource spacing with itemprofile.py and
keep straight sightlines under ~1200 units. Pitch 3 structurally different
concepts in both plan and section before building the first blockout.
```

---

## Choosing an AI Model

Building a good Quake map in Python asks a lot of an LLM at once: 3D spatial reasoning in code, disciplined multi-tool verification, procedural texture synthesis, and visual self-critique across many iterative builds. Frontier reasoning/coding models handle this well; smaller, faster, or older-generation models tend to stall or produce flat, broken geometry.

### Tested Models (as of November 2026)

| Status | Models |
|---|---|
| **Working** | Opus 5.5, GPT 6.x (Sol, Astra), Gemini 4 Neon, GLM 5.4 |
| **Not working** | GLM 5.3, GLM 5.3 Flash |

Even as newer models release, the sharp split between **GLM 5.4** and **GLM 5.3 / 5.3 Flash** is a useful baseline for the capability threshold this workflow needs.

### How to Evaluate a Model for Map-Making

If you're trying a newer or unlisted model, test it through one full concept → blockout → visual-pass cycle and watch for four things:

1. **3D spatial reasoning in code** — Can it hold multi-level coordinates, overlooks, ramps, stair headroom, and room connections in its head across Python geometry code, rather than collapsing into flat boxes or fighting recurring leaks and hull traps?
2. **Process & tool discipline** — Does it actually follow [`GUIDE.md`](GUIDE.md): sketching genuinely distinct concepts in plan *and* section before coding, running the full build/check pipeline (`check.py`, `vprofile.py`, `collide_cmp.py`), and computing distances/sightlines instead of guessing in prose?
3. **Visual self-critique** — Can it look at its own rendered plans, sections, preview shots (`views.py`), and your in-client ezQuake screenshots to diagnose lighting brightness, palette traps, and texture alignment bugs — fixing the whole class of bug rather than patching one wall?
4. **Endurance across iterations** — Can it carry a map through 5–15+ playtest and visual-polish builds without breaking earlier rooms, forgetting constraints, or silently altering gameplay collision during a texture pass?

---

## How the Workflow Works

The codebase is a **starting point, not a framework and not a cage**. Each new map starts fresh from `template/` rather than copying the previous map (copying anchored three early maps onto the same layout skeleton), and the agent extends the core whenever a design calls for a new architectural primitive.

The iterative human + AI loop (detailed in [`GUIDE.md` Section 2](GUIDE.md#2-working-with-the-human-the-process-that-worked)):

1. **Spec** — You share the mode (CA / FFA / TDM / CTF / duel / race / SP), player count (or target SP length/theme/skill curve), symmetry, and favourite or disliked maps. The agent sizes arena maps by **travel distance**, not floor area (or course stages/timing for race maps, and encounter beats/progression loops for SP maps).
2. **Concept in plan *and* section** — Before writing any geometry, the agent sketches 3 structurally distinct, equally viable skeletons (using [`gallery/GALLERY.md`](gallery/GALLERY.md) as reference, not a blacklist) showing vertical levels, overlooks, and climbing routes so you can pick the direction you like best up front.
3. **Layout blockout** — The agent generates a playable `.bsp` with neutral height-marked zone textures (`template/texgen_blockout.py`), runs automated geometry and player-hull checks, and delivers the build alongside a floor plan, vertical sections, an isometric cutaway, and software-rendered preview shots.
4. **Layout fix rounds** — You run around in-client and give layout feedback; the agent iterates on structure and verticality until the layout feels settled (structural edits after a visual pass force texture rework). Every build gets a new filename (`name_bN`) because QuakeWorld clients cache maps by name.
5. **Visual pass** — Once the layout is locked, you pick a visual theme from 3–4 concrete, equally viable proposals. The agent synthesizes an original procedural texture set and lighting pass (plus optional bounded decorative architecture like `≤ 16u` item plinths, column bases, arch frames, or wall reliefs), audits collision diffs with `qmap/collide_cmp.py` so only declared spots change (zero change on pure texture passes), and re-runs the full check suite if collision changed.
6. **In-client screenshot & demo rounds** — You send ezQuake screenshots of anything that looks off — the agent fixes whole classes of visual issues at once, and mocks up 2–3 unranked rendered options from your camera angle when a choice is subjective. Once your group plays real matches on the map, the `demos/` tools can analyze MVD recordings for pacing and movement verticality.

**Prefer to co-design hands-on?** The loop above is the default, not a rigid script — you can bring your own sketch, room ideas, or visual direction up front and steer the design directly while still using the same automated checks, renders, and build pipeline.

---

## Engineering Highlights

### 1. Quantitative Verticality & Sizing by Travel (`vprofile.py`, `section.py`, `iso.py`)

After nine maps, playtesters felt the layouts still played too flat. Profiling all nine compiled BSPs against five beloved QuakeWorld classics (`aerowalk`, `ztndm3`, `dapak12`, `naked3`, `naked4`) revealed why: in the classics, **item-to-item routes change height 252–552 units per 1,000 units travelled**, versus **61–229** in our nine maps.

Crucially, **stacked is not vertical**: `ctf_strata` stacks 32% of its footprint (more than any classic), yet scored just **61** on route height change because players mostly ran flat along two stacked slabs. Inspecting maps in section and isometric cutaway exposed the slab structure immediately — and measuring **travel distance** (`travel_median`, `travel_p90`) replaced floor area for sizing maps after stacked/teleporter-rich layouts proved far quicker to traverse than their square footage implied.

<p align="center">
  <a href="gallery/profiles/verticality_compare.jpg"><img src="gallery/profiles/verticality_compare.jpg" alt="Verticality metrics of our nine maps compared against five classic QuakeWorld maps" width="100%"></a><br>
  <sub><code>vprofile.py</code> benchmark comparing nine toolkit maps against five classic QW maps across stacking, effective levels, dominant-level share, overlooks, route height change, and angled walls.</sub>
</p>

<p align="center">
  <a href="gallery/profiles/ctf_strata_iso.png"><img src="gallery/profiles/ctf_strata_iso.png" alt="Isometric cutaways of ctf_strata at two cut heights showing stacked lower and upper levels" width="100%"></a><br>
  <sub><code>qmap/iso.py</code> cutaways of <code>ctf_strata</code> at two cut heights, illustrating its two stacked slabs and central open-sky atrium.</sub>
</p>

### 2. Dual-Hull Collision Audits for Visual Passes (`collide_cmp.py`)

When an agent retextures a settled layout — or adds bounded decorative architecture during a visual pass — verifying that no unintended gameplay collision or contents changed is subtler than comparing axis-aligned walls. `qmap/collide_cmp.py` models `ericw-tools qbsp`'s actual measured rules (verified by compiling a full entity × texture test matrix against live `qbsp`):

- **Player hull (hulls 1 & 2)** vs **projectile / point-trace hull (hull 0)** are checked independently across six classes (`solid`, `proj`, `sky`, `water`, `slime`, `lava`) — catching bugs like retexturing a wall to `clip` (identical to players, transparent to rockets), `sky*` (identical to players, deletes rockets), or swapping `*water` to `*lava` (same volume, lethal).
- **Exact convex half-space voxelization** handles ramps, chamfered prisms, and 1-unit wall veneers down to sub-unit steps (`--step 0.5`), using non-inflating ROI merging and exact lattice overlap masking so large maps stay fast and within memory bounds.
- Every ignored brush (such as `func_detail_illusionary` fixtures or runtime submodels like `trigger_teleport`) is explicitly accounted for on `stderr`, and the tool exits `0` only when every compared hull matches.

### 3. Item Economy Diagnostics (`itemprofile.py`, `itemcheck.py`)

For TDM and FFA maps, `qmap/itemprofile.py` computes embedded inventories, directed RL/LG/armor/MH route matrices on the compiled player-hull graph, world eye-ray checks, and hypothetical `--move` comparisons without editing a BSP. These outputs are **design diagnostics, not mandatory balance scores** — see [`qmap/ITEMS.md`](qmap/ITEMS.md) and [`gallery/items/README.md`](gallery/items/README.md) for the five-classic study and model caveats.

<p align="center">
  <a href="gallery/items/aerowalk.items.png"><img src="gallery/items/aerowalk.items.png" alt="aerowalk pickup locations and directed model-cost matrix from itemprofile.py" width="100%"></a><br>
  <sub><code>qmap/itemprofile.py</code> output on <code>aerowalk</code>: pickup locations over reachable floor and the directed movement-cost matrix between key resources.</sub>
</p>

---

## Doing Your Own Map & Demo Analysis

For compiled BSP previews (Q1 RGB `.lit` and Quake 2 BSP38 in-BSP RGB lightmaps + PNG textures with `--preset q2pro`), lightmap-calibrated contrast / floor-shadow diagnostics, camera-clearance warnings, and same-camera before/after build sheets, see [Rendering and camera comparisons](qmap/RENDERING.md).

The targets and pacing numbers in [`GUIDE.md`](GUIDE.md) came from one QuakeWorld group's 29 MVD demos and five classic reference maps (`aerowalk`, `ztndm3`, `dapak12`, `naked3`, `naked4`). If your group plays different maps, player counts, or mods (like CTF classics, 2v2/4v4 TDM, or FFA), you can run the same analysis on **your own `.bsp` maps and `.mvd` match demos** — both to calibrate design targets before building and to evaluate real playtests afterward.

### Profiling Your Favourite Maps (`.bsp`)

[`qmap/vprofile.py`](qmap/vprofile.py), [`qmap/ctfprofile.py`](qmap/ctfprofile.py), [`qmap/duelprofile.py`](qmap/duelprofile.py), [`qmap/combatprofile.py`](qmap/combatprofile.py), [`qmap/itemprofile.py`](qmap/itemprofile.py), [`qmap/trafficprofile.py`](qmap/trafficprofile.py), [`qmap/q2modes.py`](qmap/q2modes.py), and [`qmap/contact.py`](qmap/contact.py) all work directly on any compiled Quake 1 / QuakeWorld **BSP29** / **BSP2** / **BSP2rmq** and Quake 2 **IBSP:38** / **QBSP:38** file (with Q2 reference benchmarks in `gallery/profiles/q2_refs.json`, `gallery/profiles/q2_duel_refs.json`, and `gallery/profiles/q2_ctf_refs.json`, and full Q2 design guidance in [`GUIDE.md` Section 14](GUIDE.md#14-quake-2-design-pipeline-and-gotchas)) — you don't need `.map` source. Point your agent at your local copies of the maps your group loves (or hates):

- **Verticality, shape, lifts & rocket-jump routing (`vprofile.py`)** — Measure `travel_median`, `travel_p90`, effective levels, overlooks, route height change, angled walls, and advisory footprint/headroom shape (`footprint_fill`, `headroom_*`) on your reference pool (supports `--ref duel`, `--ref large`, `--ref q2duel`, `--ref q2dm`, and `--ref auto`), with `normal.z >= 0.7` steep-slope floor filtering, `func_plat` lift-climb, vertical/chained `trigger_push`, & water swim-out modeling and opt-in `--rj` rocket-jump routing & high-ground counterability.
- **Duel spawns, recovery & comeback loops (`duelprofile.py`)** — Measure `info_player_deathmatch` spacing/LOS, `1,000u` QW / `1,080u` Q2 respawn sound exposure, `RA`/`MH` (QW) or `BA`/`MH` (Q2) interception and time-to-LOS, per-spawn weapon/armor recovery & race margins, and sheltered `YA ↔ MH` (QW) / `CA ↔ MH` (Q2) comeback routing vs. top-armor dominant overlook, calibrated to five QW duel classics + `dm4` (`gallery/profiles/duel_refs.json`) and 11 Q2 duel references (`gallery/profiles/q2_duel_refs.json`; see [`qmap/DUELPROFILE.md`](qmap/DUELPROFILE.md)).
- **CTF route independence & hook/walk travel (`ctfprofile.py`)** — Measure bidirectional flag-to-flag time with hook off (walk/jump/lift/tele/pad/swim; `320 u/s` QW / `300 u/s` Q2) and hook on (QW grapple swings/climbs or Q2 ThreeWave `650/650 u/s` non-sky straight-line grapple), inventory Q2 `item_tech1..4` (`60s` respawn) and initial/dm spawns, count visually independent (LOS-separated) midfield routes, flag single-vantage center chokes, and check flag-room exits and sightlines (QW classics in `gallery/profiles/ctf_refs.json`; `q2ctf1`–`q2ctf5` in `gallery/profiles/q2_ctf_refs.json`).
- **3D combat exposure, overlook asymmetry & disengage (`combatprofile.py`)** — Measure exact 3D hull-0 / `MASK_SOLID` sightlines across all azimuths/elevations, spot uncountered kill boxes vs. oppressive perches, compute time-to-cover disengage calibrated to 15 classic QW maps (`gallery/profiles/combat_refs.json`) or parameterised for Q2 (`games.Q2` rocket/railgun cover model), and run `--instagib` rail-only sightline reports, with floor-sliced PNG heatmaps and `--diff` build comparisons (see [`qmap/COMBATPROFILE.md`](qmap/COMBATPROFILE.md)).
- **Item economy (`itemprofile.py`)** — Inspect embedded inventories, directed RL/LG/armor/MH (QW) or RL/RG/BA/CA/MH (Q2) route matrices and walk-time / major-resource transit diagnostics (with `func_plat` lifts, water swim edges, and optional `--rj` shortcut deltas & RJ-only perch resolution), pickup layouts, and `--diff` build comparisons across your favourite TDM/FFA maps, or test hypothetical moves on your own builds with `--move` (see [`qmap/ITEMS.md`](qmap/ITEMS.md) and [`gallery/items/README.md`](gallery/items/README.md)).
- **Topology traffic (`trafficprofile.py`)** — Inspect mode-specific route concentration (QW `ca`/`tdm`/`ffa`/`ctf`; Q2 `OpenRA2` with `--arena N` per-arena scoping, `OpenTDM`, `OpenFFA`, `CTF`), predicted dead wings and overloaded-choke candidates with floor-sliced figures and build diffs. Compare against alive MVD/MVD2 occupancy using [`demos/traffic.py`](demos/traffic.py); the [measured validation](gallery/traffic/VALIDATION.md) shows weak/mixed predictive agreement, not a reliable balance gate (see [`qmap/TRAFFICPROFILE.md`](qmap/TRAFFICPROFILE.md)).

### Analyzing Your Group's Match Demos (`.mvd` / `.mvd2`)

The [`demos/`](demos) folder provides a minimal QuakeWorld MVD parser ([`demos/mvd.py`](demos/mvd.py)) and a Q2PRO `.mvd2` / `.mvd2.gz` parser ([`demos/mvd2.py`](demos/mvd2.py)) plus working analyzers for Clan Arena ([`demos/ca_run.py`](demos/ca_run.py)), CTF ([`demos/ctf_run.py`](demos/ctf_run.py)), in-play movement verticality ([`demos/vert.py`](demos/vert.py)), and alive player-time occupancy vs. topology traffic ([`demos/traffic.py`](demos/traffic.py), auto-dispatching `.mvd` and `.mvd2`/`.mvd2.gz`):

- **What you get**: top-down heatmaps of player positions, kill lines by weapon, round lengths, time to first contact, 1vX endgame share, flag-carry paths, carrier pace and capture conversion, death zones, and in-play floor height change per 1,000 units (`floor_change_per_1000` and `airborne` share).
- **Best way to use them**: `ca_run.py` and `ctf_run.py` are **reference scripts** written around the original group's KTX demo filenames and directory layout rather than turn-key CLIs (and `mvd.py` expects standard short/8 coordinates). Drop a folder of your group's `.mvd` recordings into your workspace and ask your AI agent to run or adapt the scripts for your filenames, server mod, and questions — both on classic maps before designing and on your own custom maps after playtest nights.
- **Comparing apples to apples**: In-play verticality from `demos/vert.py` (~90–165 height units per 1,000 travelled in the original demos) is naturally lower than geometric item-route verticality from `vprofile.py` (252–552) because players linger and fight on a level. Always compare demo numbers to demo numbers and BSP numbers to BSP numbers.

```text
# Example prompt for analyzing your own references and playtest demos
I put our group's favourite CTF .bsp maps in ./ref_maps/ and ten recent KTX .mvd
demos in ./my_demos/ (including two playtest games on our new map). Profile the
reference maps with vprofile.py and ctfprofile.py, adapt demos/ctf_run.py +
vert.py to analyze our demos, and tell me how our new map's route independence,
flag-carry pace, death zones, and in-play verticality compare to the classics we play.
```

---

## What's Inside the Repository

```text
qmap-ai-toolkit/
├── GUIDE.md          Field guide for AI agents designing, building, verifying, and texturing maps
├── VERSION           Single source of truth for the toolkit version (SemVer)
├── CHANGES.md        Release history
├── template/         Clean starting point for a new map (builds as-is into a small demo map)
├── qmap/             Shared checks, verticality/duel/combat/traffic/item analytics, renderer, texture lint & WAD tools
├── examples/         Seven finished maps (4 Q1 + 3 Q2) that rebuild byte-identical from source
├── gallery/          Plans, preview renders, height/duel/CTF/combat/lighting benchmarks, item study, and traffic validation
├── demos/            QuakeWorld .mvd and Q2PRO .mvd2 demo parsers and match / verticality / occupancy analysis
└── tests/            Self-contained regression test suite (stdlib + NumPy + Pillow; full suite adds Numba/SciPy/Matplotlib)
```

### `template/` — Clean Starting Point for Each Map

A plain-Python map generator split into small composable files that `build.sh` concatenates and runs:

| File | Role |
|---|---|
| `_core.py` | Per-map settings (`NAME`, `WAD`, `TITLE`, `MODE`, `REF`, `WORLDTYPE`, `RACE_ROUTE_FORMAT`, `SYM`, `WALL_GRAMMAR`, `TEXSET`, `SKY`, `EDGE_TEX`, `LIQUID_TEX`, `TELE_WARP_TEX`, `TELE_MAT_TEX`, `PLAT_TEX`, `BUTTON_TEX`, `DOOR_TEX`, `SECRET_DOOR_TEX`, `MOVER_TEX_CENTER`, bounds, light scale), 16-unit multi-floor column grid, building primitives (`carve`, `fill`, `stairs` with off-grid `run` support, stacked-room warnings & opt-in `clip=True` ramp smoothing, `clip` for Q1 `CLIP` / Q2 `PLAYERCLIP` boxes/bevels/ramps, `terrace`, `pyramid`, `ramp`, `diag_ramp`, `prism`, `chamfer`, `diag_wall`, `sloped_ceil`, `gable_ceil`, `barrel_vault`, `arch_door`, `truss`, `buttress`, `curved_wall`, `curved_stairs`, `rotunda`, `cylinder`, `teleporter`, `tele_gate`, `tele_recess`, `tele_pair`, `tele_pit` with recessed trigger depth & `inset=`, `tele_pad` (Q2-native freestanding pad/plinth), `tele_dest` incl. shared destinations & Q1 `drop_in=True` elevated exits, `ra2_arena` & `spawn(..., arena=)` for OpenRA2, `reset_zone`, `race_route`, `plat`/`door` (single or multi-switch `button=`)/`button`/`secret_door`/`train`/`episode_gate`/`boss_gate` with per-face `side_tex`/`EDGE_TEX`, `center`, Valve 220 `fit`, & `world_u`, `player_start`, `player_start2`, `coop_spawn`, `monster`, `key`, `sigil`, `trigger_once`/`multiple`/`relay`/`counter`/`secret`/`hurt`/`changelevel`/`setskill`, `jumppad`, `push_volume`, `liquid` with `open_sides`/`waterfall` opt-outs, `panel` with `freestanding` opt-out, `inlay` with `seamless` opt-out, `oculus`, `strip_ramp`, `carve_pair` recording `TEAM_PAIR`, `split_halves`), wall-clear lamp-aware ceiling & `point_light()` `_color` helpers, `ambient()` soundscapes (Q1 `ambient_*` / Q2 `target_speaker`), and Q1/Q2 texture mapping (`map_tex()`) |
| `_layout.py` | Room layout, stairs/ramps, lamps, and spawns (ships with a demo exercising octagonal chamfers, sloped/gabled/barrel-vaulted ceilings, arched doorways, trusses, buttresses, rotundas, curved walls, circular columns, axial & diagonal ramps, clipped stairs & bevels, ambient soundscapes, fast MP touch/multi-switch doors, lifts, and one-way & two-way slipgates across all symmetry modes) |
| `_itemh.py`, `_items.py` | Item placement helper and pickup list (supports Q1 items — incl. `H15` health, `flags=1` big ammo crate labels `r10`/`c12`/`n50`/`s40`, and all four Q1 powerups — and centered Q2 multiplayer items under `GAME=q2`) |
| `_out.py` | `.map` + `.json` (+ opt-in KTX `.route`) writer with room-facing per-face texturing, opt-in wall-grammar presets (`banded`, `ashlar`, `ribbed`, `courtyard`, `fortress`) with non-solid vertical ribs, Valve 220 texture axes (and full Valve 220 + `.wal_json`-preserving `MIST\|DETAIL` overrides and Q2 worldspawn/lights/movers/teleporters/spawns/OpenRA2 `arena`/items under `GAME=q2`), Q1 `clip` / Q2 `PLAYERCLIP\|DETAIL`+`NODRAW` movement-smoothing brushes, `ambient_*`/`target_speaker` soundscapes, sloped/vaulted ceilings, pendant lamps, arch trims, trusses, buttresses, bottom-anchored low `rail` UVs, off-grid `stairs()` steps, axial & diagonal ramps, runtime movers (incl. `func_door_secret`, `func_train`/`path_corner`, `func_episodegate`, `func_bossgate`, with viewer-right UV orientation on `fit`/`center`), aligned non-solid slipgates, `tele_pit` / Q2 `tele_pad` pads & shared `tele_dest` entities, SP/episode entities (`worldtype`, `info_player_start`/`start2`/`coop`, monsters, keys, sigils, triggers & wiring warnings), KTX `race_route_start`/`race_route_marker` chains, off-grid inlays, `surface_textures`/`inlays`/`liquid_meta`/`push_meta` JSON exports, and 16-unit floor minlight skins |
| `texgen_blockout.py` | Colour-coded blockout zone textures (plus `bk_door`, warp-curtain, and landing-mat textures) with 32/64/128-unit height and grid marks (`--game q1` WAD PNGs + `wad_args.txt`; `--game q2` 24-bit RGB PNGs + `.wal_json` sidecars) |
| `build.sh` | End-to-end pipeline: generator (or explicit `.map` arg / `BUILD_MAP=`) → `qbsp` (`BSP2=1` for `-bsp2`, `GAME=q2` for `-q2bsp -path ... -nodefaultpaths` via `ERICW_Q2`/`ERICW`) → `vis` → `light` (`Q2_MINLIGHT` `0..1` for Q2) → `check.py` → `vprofile.py` (`--mode race` when `MODE=race`, `--mode sp` when `MODE=sp`, else `--check --targets --ref "$VPROFILE_REF"` defaulting to `_core.py`'s `REF` or `auto`; plus optional `TEXCHECK=1` texture lint) → `pak.py` (in `GAME=q2`, emits a drop-in `<NAME>.pak` by default; `PAK=0` skips) |
| `q2smoke/` | Standalone zero-asset one-room Quake 2 smoke harness (`maps/smoke.map`, deterministic procedural 24-bit RGB PNGs + `.wal_json` sidecars, `gen_textures.py`) verifying `IBSP:38`, `info_player_start` + `info_player_deathmatch`, `SURF_LIGHT`, `SURF_SKY`, non-solid `CONTENTS_MIST`, and 1:1 non-square PNG scaling |
| `plan.py`, `views.py` | Auto-level top-down floor plan (with `trigger_push` volumes/arrows, race route, SP monster/key/trigger overlays, and Q2 liquid/item styling + legend) and software-rendered preview sheet (Q1 RGB `.lit` & Q2 BSP38 RGB lightmaps, ezQuake & `--preset q2pro` calibration, brightness / dynamic-range / floor-shadow diagnostics, camera safety, `--before`/`--previous` comparisons) |

Symmetry modes in `_core.py`: `'none'` (asymmetric), `'rotate'` (180° rotation about origin), and `'mirror'` (mirror across `x = 0`, keeping north = north for both teams).

### `qmap/` — Shared Analysis, Verification & Asset Pipeline

| Category | Tool | What it does |
|---|---|---|
| **Core Formats & Tracing** | `games.py` | Stdlib-only per-game constants, physics, standing/ducked/pickup boxes, weapon specs, full QW & 33-entry Q2 multiplayer item/respawn tables, and spawn/teleporter/push entity metadata (`games.QW`, `games.Q2`, `get_game()`) |
| | `bsp.py` | Shared binary BSP reader for Quake 1 (`BSP29`, `BSP2`, `BSP2-RMQ`) and Quake 2 (`IBSP:38` and Qbism `QBSP:38`): version detection, lump access, entity parsing, zero-copy NumPy views, and flat Numba-ready collision arrays |
| | `numba_cache.py` | Content-addressed cross-module `@njit(cache=True)` dependency stamping (`bind_module_caches`) and `__main__`/`__mp_main__` cache-poisoning protection (`canonicalize_main_module` + self-healing load/save guard) so edits to shared Numba helpers invalidate caller caches automatically and direct CLI runs safely share `.nbc` caches with `multiprocessing` `spawn` workers without manual `__pycache__` clearing |
| | `trace.py` | Unified Numba `@njit` collision tracer (`BSPTracer`, `box_trace`, `point_contents`, `box_solid`, `scan_floors` with `FLOOR_NORMAL_Z = 0.7` dry steep-slope floor filtering & outward normals) for Quake 2 brush-plane tracing (`IBSP:38`/`QBSP:38`, standing/ducked/pickup/point boxes, optional closed area portals) and Quake 1 clipnodes/hull-0 |
| **Geometry & Collision** | `check.py` | Grid-level checks (`--game q1\|q2` or auto-detected from JSON): spawn clearance (incl. submerged spawns, Q2 66u headroom, active `trigger_hurt` volumes, and brush mover rest/swept volumes — lowered `func_plat` pits/rider shafts, closed/swept doors, gates, buttons, `func_train` paths, and Q2 `info_player_deathmatch` `64x64` `dmspot` pads; SP starts checked against initial mover solids only in `--mode sp` so lift starts pass while buried starts are caught) and mutual sightlines, walk/jump/swim/teleport/push reachability (32-wide hull-footprint steps, strict `> 56u` hull clearance, `clip()` `PLAYER_AIR` separation across reachability & player-hull mechanics checks keeping sightlines/backing/shootable buttons visual-only, Q2 56u jump height, `trigger_push`/`push_volume` shaft/chain/wall-slide simulation, thin teleporter trigger fallback, synthetic steep-buttress stand-in top filtering with downhill slides/low-ledge jumps/sloped-bank swims, lava/slime exclusion, uncontained vertical liquid faces `UNCONTAINED LIQUIDS:`, & `.wal_json`/liquid warnings), Q1 & Q2 items/labels (`RL`/`RG`/`BA`/`CA`/`MH`), Q2 `misc_teleporter` checks, one-way traps, blind pockets (`depth > width`, no item/spawn, with SP secret-alcove & touch-button exemptions), unreached floor at all heights, floating structural solids (incl. unanchored `bridge`/`canopy`/`overhang`/`perch` slabs with `mat='float'` and `--mode race` opt-outs, plus floating/open-sky `'lamp'` brushes), `truss()`/`buttress()` wall/ceiling backing, `arch_door(..., trim=True)` upper-floor protrusion, `panel()` decal clipping & solid wall backing (`freestanding=True` opt-out), vertical sky drop-curtains, cross-team symmetry theme leaks, leftover blockout texture (`bk_*` / `*_bk`) warnings on custom-textured maps, stair/ramp foot clearance, blocked & visually carved-away stairs (pre-`CLIP` step-solid check across full width) & axial `ramps`, invisible floating `CLIP` floors over `> 24u` visual air (`floating_clips`), `diag_ramp` head/foot continuity, 16-unit player-blocking slots (with `32×32` hull refinement on angled `'diag'` prisms), deceptive sub-hull vertical openings (`38..56u` wide `>= 48u` overhangs/lintels blocking Q1 hull 1), prism separation (`< 64`, with `kind='stair'` curved/half-turn wall-entry, flush structural wall/rail/bridge exemptions, & `fill()`/room gap parity), item margins, prism footprint clearance & teleporter pad/frame/destination overlap, hook-only perches, conservative mover/`func_button` backing & teleporter enclosure, backing-wall, `tele_pit` opening/enclosure/collar/recessed-trigger depth, room-side frame/mat clearance, exit-runway/ledge-drop, Q1 elevated `drop_in` clearance/fall-damage, & destination-vs-trigger loop diagnostics, `ZONE_FLOOR`, stacked-room `stairs()`, & wiring warnings, hull-1/hull-2 monster clearance & crucified zombie wall-backing, and Q1-only `--mode race` (directed start→finish checks, momentum gaps, relaxed one-way traps, reset-teleporter validation & QuakeWorld `±4096` network-coord notes) & `--mode sp [--gravity 800] [--allow-lock-bypass] [--sp-budget-profile standalone\|carryover]` (directed `player_start`→`trigger_changelevel` progression, gravity-scaled jumps/gaps & elevated spawn/teleporter drops, `trigger_hurt` hazards, lock-and-key/target-targetname/counter/per-skill/pre-key-drop & mid-air run-off softlock validation, locked-door & key bypass detection, bounded multi-key & one-way bridge order/timing search, hybrid SP+DM `deathmatch > 0` item-overlap & `NOT_DEATHMATCH (2048)` notes, per-skill monster HP vs. non-secret ammo damage ratio budget audit, and secret exemptions) |
| | `vprofile.py` | Real 32×32×56 player-hull check (`--check`: `normal.z >= 0.7` dry steep-slope floor filtering with downhill slides, low-ledge jumps, narrow dry V-ditch run-over, and submerged steep banks / flooded V-channels; cut-off spawns, MP spawns overlapping brush movers — lowered `func_plat` pits/rider shafts, closed/swept doors, trains, gates, buttons, and Q2 `info_player_deathmatch` `64x64` `dmspot` pads — or active `trigger_hurt` submodels, one-way traps, narrow passages below `--min-passage` with opposing solids, deceptive sub-hull vertical openings (`38..56u` in hull 0 blocked in Q1 hull 1), invisible floating `CLIP` / `PLAYERCLIP` floors over `> 24u` visual air (Q1 hull-0 vs hull-1 & Q2 `MASK_SOLID` vs `MASK_PLAYERSOLID`), blind pockets with SP secret-alcove & touch-button exemptions, item solid clearance — Q1 hull-1/hull-0 or Q2 centered `-15..15` pickup box — & slab drop-through, unreachable items, Q1 hull-1/hull-2 `64×64×88` monster clearance via `m['h'][2]` clipnodes, plus companion-JSON push-pad/shaft/chain landing, blocked-stair, axial-`ramp`, & `diag_ramp` continuity checks), Q1-only `--mode race` (directed KTX/JSON route & reset-teleporter validation with `--race-max-gap`) & `--mode sp [--gravity 800]` (directed `info_player_start`→`trigger_changelevel` progression, gravity-scaled jumps/gaps & elevated spawn/teleporter drops, `trigger_hurt` hazards, lock-and-key/counter/targeted-plat/per-skill/pre-key-drop & mid-air run-off softlock validation, bounded multi-key & one-way bridge order/timing search, and standalone BSP wiring lint), water swim-out modeling, Q1 & Q2 `func_plat` lift-climb, vertical `trigger_push` shaft step-offs / multi-brush chains / active-push wall sliding, Q2 `func_train` + `path_corner` timed edges, Q1 & Q2 opt-in `--rj` rocket-jump routing & high-ground counterability, opt-in Q2 `--double-jump` step/crate edges, verticality & advisory shape (`footprint_fill`, `headroom_*`) benchmark against compact QW duel (`--targets --ref duel`), larger QW classics (`--targets --ref large`), Q2 duel/DM pools from `gallery/profiles/q2_refs.json` (`--targets --ref q2duel|q2dm`), or game-and-size auto selection (`--targets --ref auto`), and travel-distance sizing (`travel_median` / `travel_p90`) on BSP29, BSP2, BSP2rmq, and Quake 2 `IBSP:38`/`QBSP:38` |
| | `collide_cmp.py` | Quake 1 & Quake 2 (`--game auto\|q1\|q2`, `--path`) static-world voxel collision comparator for visual-pass `.map` builds (rejects `.bsp` / binary inputs cleanly): checks player collision (`solid`), projectile collision (`proj`), `sky`, liquids (`water`, `slime`, `lava`), and Q2 `ladder` across boxes and convex brushes down to sub-unit `--step` (applying Q2 face ints, `.wal_json` sidecars, and `ericw-tools`' `face_get_contents()` rules); separately inventories excluded Q1 & Q2 runtime movers, triggers, monsters, keys, area portals, and teleport/path wiring |
| | `texcheck.py` | Quake 1 & Quake 2 texture course/corner/portal alignment (`*` in Q1, `SURF_WARP` in Q2), `func_plat`, `--panel-texture` & auto-discovered `inlay()` (`--json`, `seamless=True` opt-out) fractional panel tiling & UV origin checks (`panel-tile-fraction`), leftover `bk_*` blockout texture detection (`leftover-blockout`), uncontained vertical liquid faces (`uncontained-liquid`), WAD/PNG/content/sky hazards (`sky*` in Q1, `SURF_SKY` in Q2, incl. vertical sky drop-curtains `sky-curtain` and Q2 local custom skybox 12-edge seam checks `skybox-seam`), and compiled dark-floor lint on `.map` and BSP29/BSP2/BSP2rmq/BSP38 (`IBSP:38`/`QBSP:38`, in-BSP RGB lightmaps in Q2) with JSON reports (see [`qmap/TEXCHECK.md`](qmap/TEXCHECK.md)) |
| **Episodes & Packaging** | `pak.py` | Stdlib-only Quake 1 / Quake 2 `PACK` (`.pak`) archive reader/writer and `GAME=q2` drop-in `<NAME>.pak` packager (`pack`, `inspect`: `maps/<NAME>.bsp`, `textures/<TEXSET>/*.png` omitting `.wal_json`, optional local `env/<SKY>*`, deterministic sorted entries, 55-byte path limit & duplicate guards) |
| | `episode.py` | Multi-map Quake 1 SP episode scaffolding (`init` with `episode.json`, `build_episode.sh`, and fallback hub DM spawns), `trigger_changelevel` chain & `start.bsp` hub validation (`check` on JSON/BSP29/BSP2/MAP, incl. `info_player_start2`, `trigger_setskill`, `func_episodegate`, `func_bossgate`, `item_sigil`, hub DM spawn coverage, per-skill monster HP vs. non-secret ammo damage ratio budget audit, and pistol-start notes), and `-game <mod>/maps/` or Quake 1 `PACK` (`pak0.pak`, via `pak.py`) packaging (`package`, `inspect-pak`) |
| **Spawns, Routes & Pacing** | `pick_spawns.py`, `pick_spawns_sym.py` | Solvers for mutually invisible dry-floor spawns on QuakeWorld and Quake 2 (`66u` headroom, `64x64` `dmspot` pad clearance), clear of active MP brush movers (`func_plat` pits/shafts, closed/swept doors, gates, buttons, `func_train` paths), active `trigger_hurt` volumes, `trigger_push` volumes & `96u` `push_volume(..., dest=...)` landings, and Q1 teleporter `96u` forward exit runways: largest set (`--mode max`, asymmetric or `rotate`/`mirror` symmetric) or duel-scored 5–7 spawn sets (`--mode duel`) balancing fast weapon/armor recovery, zone/height spread, and soft `RA`/`MH` (`BA`/`MH`) pressure |
| | `duelprofile.py` | Compiled BSP29 (QW) and Q2 BSP38 (`IBSP:38`/`QBSP:38`) duel spawn vulnerability (`1,000u` QW / `1,080u` Q2 respawn sound/LOS, `RA`/`MH` or `BA`/`MH` intercept & time-to-LOS), per-spawn weapon/armor recovery & race margin, and `YA ↔ MH` (QW) / `CA ↔ MH` (Q2) comeback loop vs. top-armor dominant overlook (see [`qmap/DUELPROFILE.md`](qmap/DUELPROFILE.md)) |
| | `ctfprofile.py` | Compiled BSP29/BSP2 (QW) and Q2 BSP38 (`IBSP:38`/`QBSP:38`) CTF route-independence diagnostic: walk (hook-off) and grapple (QW hook-on / Q2 ThreeWave `650/650 u/s` non-sky grapple) flag times, Q2 `item_tech1..4` (`60s` respawn) & spawn inventory, LOS-separated midfield routes, single-vantage choke detection, flag exits/sightlines, and diagnostic plots |
| | `combatprofile.py` | Compiled BSP29/BSP2 and Q2 BSP38 (`IBSP:38`/`QBSP:38`) 3D exposure, overlook asymmetry (kill boxes & oppressive perches), disengage / time-to-cover analyzer, `--instagib` rail-only sightline report (longest hitscan lines, cross-arena LOS, spawn exposure), floor-sliced heatmaps, and `--diff` mode (see [`qmap/COMBATPROFILE.md`](qmap/COMBATPROFILE.md)) |
| | `q2modes.py` | Quake 2 mode profiles & BSP38 validator (`--mode duel\|tdm\|ffa\|ra2\|instagib\|freezetag`): Quake 2 reference area/spawn/spacing targets, OpenTDM & OpenFFA entity checks, OpenRA2 `arena` keys (with single-arena fallback), Instagib rail sightlines, and Freeze Tag thaw spots & grapple routes |
| | `trafficprofile.py` | Demand-weighted player-hull betweenness (QW `ca`/`tdm`/`ffa`/`ctf`; Q2 `OpenRA2` with `--arena N` per-arena scoping, `OpenTDM`, `OpenFFA`, `CTF`), predicted dead wings and overloaded-choke candidates; floor-sliced heatmaps, build diffs and human MVD/MVD2 rank comparison (see [`qmap/TRAFFICPROFILE.md`](qmap/TRAFFICPROFILE.md)) |
| | `routes.py` | Named walking routes and timings between flags or arbitrary coordinates (`320 u/s` walk / `460 u/s` solo hook in QW; `300 u/s` walk / `650 u/s` best-case grapple pull in Q2) |
| | `flagtime.py` | Legacy flag-to-flag route timing helper scaled to an early map's `b1` hook pace |
| | `sightlines.py` | Longest straight eye-level sightlines per floor level along X and Y |
| | `contact.py` | CA / RA2 / team-mode pacing proxy comparing spawn spread on Q1 & Q2 generator JSONs and compiled BSP29/BSP2/BSP38 maps (`300 u/s` walk timing on Q2, per-arena RA2 grouping) |
| **Item Economy** | `itemprofile.py` | BSP29 (QW) and Quake 2 BSP38 (`IBSP:38`/`QBSP:38`) pickup inventory (Q1 `H15`/`H25` & small/big ammo crate splits; Q2 `H2`/`H10`/`H25` & `item_armor_shard`), directed route matrices (QW RL/LG/armor/MH; Q2 RL/RG/BA/CA/MH) and walk-time / major-resource transit & sound-range diagnostics (`1000u` QW / `2080u` Q2, `func_plat` lifts, water swim edges, optional `--rj` shortcut deltas & RJ-only perch resolution), trio diagnostics, `--diff` build comparisons, and non-destructive `--move` what-if evaluation (see [`qmap/ITEMS.md`](qmap/ITEMS.md)) |
| | `itemcheck.py` | Offline verification of generated pickups against a captured MVDSV `edicts` dump after item settling |
| **Visualization** | `render.py`, `view_sheet.py` | BSP29/BSP2/BSP2rmq (companion RGB `.lit`, dual-layer `sky*` index-0 compositing) and Quake 2 `IBSP:38`/`QBSP:38` (in-BSP RGB lightmaps, PNG textures, local `env/<SKY>*` cubemap skybox projection) previews with ezQuake and `--preset q2pro` lighting controls, luminance contrast / floor-shadow diagnostics, camera diagnostics, and shared-camera before/after sheets (see [`qmap/RENDERING.md`](qmap/RENDERING.md)) |
| | `section.py`, `iso.py` | Vertical slice diagrams (with automatic centered orthogonal cuts when no cuts are passed) and multi-height isometric "dollhouse" cutaways from the generator's JSON |
| **Textures & WADs** | `q2tex.py` | Quake 2 unquantized 24-bit RGB PNG + `.wal_json` sidecar writer, surface-role presets (`solid_wall`, `floor`, `sky`, `light`, `mist`, `liquid`/`water`/`lava`/`slime`, `player_clip`), `textures/`-relative naming, sidecar animation chains, and seamless 6-face skybox writer (`save_q2_skybox()`, encoding Q2's `st_to_vec` face orientations; no palette, no `.wal`, no `baseq2`) |
| | `fsq.py` | 3×3-tiled serpentine Floyd-Steinberg error-diffusion quantizer over Quake palette subsets (synthesizes cream marble, plaster, and warm wood that nearest-colour quantization cannot hit) |
| | `makewad.py` | Packs palette-quantized PNGs (with `_fbr` fullbright support) into a Quake WAD2 using `quake_palette.lmp` |
| | `texgen.py`, `texgen_cistern.py`, `texgen_runic.py` | Reusable procedural texture generators (`--game q1` palette-quantized PNGs; `--game q2` 24-bit RGB PNGs + `.wal_json` sidecars) and palette quantization helpers |
| | `strip_ill.py` | Legacy helper for stripping illusionary entities from `.map` files |

### `examples/` — Seven Reproducible Reference Maps

Each folder rebuilds **byte-identical** `.map` source from this repository — useful as a cookbook for architectural and texturing techniques, rather than as layout templates:

- **`examples/ca_lyceum`** — Q1 Asymmetric Clan Arena / TDM (8–12); hub + three distinct satellites; error-diffused marble, sky oculus, columns with bases and capitals, close-up detail cameras (`details_lyceum.py`).
- **`examples/ctf_circuit`** — Q1 Mirror-symmetric CTF (8–12); "theta" racetrack around a solid core; sandstone + masked glazed team tile, light strips climbing stairs (`strip_ramp_pos`), banners, floor inlays, gilded cupola, route-timing figures (`routes_fig.py`).
- **`examples/ctf_strata`** — Q1 Rotational CTF (8–12); two stacked levels linked by light wells; `split_halves` team lighting, `SPLIT_Z`/`TRIM_Z` stratified walls, sunlight (`SUN`), two-ended direction signs with visibility checker (`signcheck.py`), texture contact sheet (`texsheet.py`).
- **`examples/ctf_bastion`** — Q1 Rotational CTF (8–12); rival forts with black-and-gold mid, undercroft, high route, emblems, and hook-only perches (early v1-era generator kept intact for reproducibility).
- **`examples/q2_duel_turbine`** — Quake 2 Asymmetric Duel (OpenTDM 1v1); 4-tier (`-96/0/+128/+256`) industrial turbine hall sized from `q2duel` benchmarks (`1,752k` sq u, `10/10` `vprofile`, `9/9` `duelprofile`); 24-bit RGB PNG + `.wal_json`, `tele_pad`, `func_plat`, 6-shard `item_armor_shard` run, and drop-in `.pak`.
- **`examples/q2_ffa_silo`** — Quake 2 Rotational FFA (OpenFFA 4–6p); 4-tier (`-128/0/+128/+256`) brutalist octagonal silo + Quad cross-bridge + upper control lofts + conduit undercrofts (`1,683k` sq u, `10` DM spawns, `0` `q2modes` issues); dual lifts, `tele_pad` return, 8-shard armor runs, and secondary Q2 DM pickups (`Adrenaline`, `Power Shield`, `Pack`).
- **`examples/q2_ctf_conduit`** — Quake 2 Mirror-symmetric ThreeWave CTF (4v4–6v6); cobalt vs. crimson turbine bases, 3 LOS-independent midfield lanes (`11.8s` walk / `11.4s` non-sky ThreeWave grapple), `8v8` `info_player_team1`/`2` + `12` DM spawns, and `Power Shield` / `Quad` / 8-shard runs.

### `gallery/` & `demos/`

- **`gallery/`** — Top-down plans and preview contact sheets for all nine Q1 maps (`ca_agora`, `ca_vigil`, `ca_crucible`, `relay`, `ca_cistern`, `ctf_bastion`, `ca_lyceum`, `ctf_circuit`, `ctf_strata`) and three Q2 examples (`q2_duel_turbine`, `q2_ffa_silo`, `q2_ctf_conduit`) documented in [`gallery/GALLERY.md`](gallery/GALLERY.md), plus the compact/large QW verticality, duel, CTF, combat, lighting-contrast, and Q2 (`q2_refs.json`, `q2_duel_refs.json`, `q2_ctf_refs.json`) benchmarks (`gallery/profiles/`), five-classic item-placement survey (`gallery/items/`), and MVD traffic-correlation validation (`gallery/traffic/`).
- **`demos/`** — Minimal QuakeWorld `.mvd` reader (`mvd.py`), Q2PRO `.mvd2` / `.mvd2.gz` reader (`mvd2.py`), Clan Arena (`ca_run.py`) and CTF (`ctf_run.py`) analysis scripts, `vert.py` for measuring in-play floor height change per 1,000 units travelled and airborne share, and `traffic.py` for comparing topology traffic predictions against alive in-play player-seconds on both QW `.mvd` and Q2 `.mvd2`/`.mvd2.gz` demos.

---

## Expanding the Toolkit & Guide

`qmap-ai-toolkit` was built iteratively: almost every primitive in [`template/`](template), check in [`qmap/`](qmap), and gotcha in [`GUIDE.md`](GUIDE.md) started as a real problem encountered while building one of the maps. You should treat your copy the same way — evolve it as your maps and your QuakeWorld group teach you new lessons.

### Extending the Generator & Tools

- **Let the map design lead**: Don't reshape a layout just to fit what `template/_core.py` already supports. Earlier maps added mirror symmetry, ramps, angled prisms, stair-climbing light strips, floor inlays, sky oculi, stratified walls, and team-split lighting because a specific map needed them. [`GUIDE.md` Section 3](GUIDE.md#3-design-fresh-takes-on-classics) now covers non-box architecture and interactive lifts, doors and slipgates; more complex trains and scripted machinery remain map-specific extensions.
- **Prototype in one map first, then promote**: Build a new primitive or texture/analysis helper inside your current map folder while iterating. Once it survives a full compile, playtest, and check cycle, ask your agent to fold the clean, general version back into `template/` or `qmap/`.
- **Keep reference maps reproducible & tests green**: Avoid modifying finished maps in `examples/` when evolving `template/` so they remain byte-identical build references, and run the regression suite (`tests/`) whenever you change shared tools in `qmap/` or versioning/documentation structure.

### Evolving `GUIDE.md` & `gallery/` for Your Group

- **Capture every real gotcha**: When a build wastes a feedback round on a subtle Quake, `ericw-tools`, ezQuake, or texture/lighting surprise, have your agent distill the root cause and fix into [`GUIDE.md`](GUIDE.md) (especially [Section 9](GUIDE.md#9-gotchas-each-cost-at-least-one-round-of-feedback)) so future map sessions don't repeat the same mistake.
- **Tailor the guide to your group**: If you maintain a fork for your own players, update `GUIDE.md` with your group's tastes — favourite and disliked maps, server mod settings (KTX, CA, TDM/FFA item rules), preferred lighting brightness, and calibration bands from your own map/demo analysis.
- **Log finished maps in `gallery/`**: Adding a plan, preview sheet, and one-line skeleton/look summary to [`gallery/GALLERY.md`](gallery/GALLERY.md) after each finished map gives your agent memory of what you've already built and what played well, helping future concepts stay intentional rather than drifting into copy-paste repeats.

---

## Running Tools & Tests Locally (Optional)

Normally your AI agent runs these commands directly using [`GUIDE.md`](GUIDE.md). If you'd like to verify your own environment, run the regression suite, or build the template demo by hand:

**Run the regression tests** (Python 3 + NumPy + Pillow; install Numba, SciPy, and Matplotlib to run the full suite without skips — no `ericw-tools` required):

```bash
python3 tests/run_parallel.py             # fast method-level parallel runner (up to 8 workers)
python3 -m unittest discover -s tests -v  # serial stdlib fallback
```

**Build the `template/` demo map and its figures** (requires Python dependencies + `ericw-tools`):

```bash
export ERICW=/path/to/ericw-tools/build
cd template
python3 texgen_blockout.py bktex
python3 ../qmap/makewad.py mymap_b1.wad $(cat wad_args.txt)
bash build.sh
python3 plan.py mymap_b1.json plan.png "Template demo"
python3 ../qmap/section.py mymap_b1.json section.png y=0 x=0
python3 ../qmap/iso.py mymap_b1.json iso.png cut=100 cut=300
python3 views.py mymap_b1.bsp views.png
```

**Build the `template/` demo map in Quake 2 mode** (requires Python dependencies + `ericw-tools` 2.0; no `baseq2` install needed):

```bash
export ERICW_Q2=/path/to/ericw-tools/build   # optional if ERICW already points to ericw-tools 2.0
cd template
python3 texgen_blockout.py textures/bktex --game q2
GAME=q2 bash build.sh
python3 plan.py mymap_b1.json plan.png "Q2 template demo"
python3 views.py mymap_b1.bsp views.png --strict-cameras
# Or smoke-test the hand-written one-room Q2 map directly:
GAME=q2 bash build.sh q2smoke/maps/smoke.map
```

To playtest in Q2PRO (including builds without `zlib`) or Yamagi Quake II (`r_retexturing 1`, the default), drop the emitted `<NAME>.pak` directly into `baseq2/` (pass `PAK=0` to skip `.pak` packaging). Each `<NAME>.pak` bundles `maps/<NAME>.bsp`, `textures/<TEXSET>/*.png` (omitting compile-time `.wal_json` sidecars), and any local custom `env/<SKY>*` skybox files; set a per-map `TEXSET` in `_core.py` (or `TEXSET = None` to use `NAME`, or `TEXSET=...` in the environment) when shipping custom textures so multiple `.pak` files in `baseq2/` never collide.

See [`GUIDE.md` Section 1](GUIDE.md#1-whats-in-the-box) and [Section 13](GUIDE.md#13-example-notes) for the commands to rebuild each finished map in `examples/` byte-for-byte.

---

## Versioning

Starting with **`4.0.0`**, `qmap-ai-toolkit` follows [Semantic Versioning](https://semver.org/) (`MAJOR.MINOR.PATCH`, git tags `vMAJOR.MINOR.PATCH`):

- **[`VERSION`](VERSION)** at the repository root is the single source of truth for the toolkit version.
- Documentation headers (`README.md`, `GUIDE.md`, `qmap/ITEMS.md`, `qmap/RENDERING.md`, `qmap/TEXCHECK.md`, `qmap/COMBATPROFILE.md`, `qmap/DUELPROFILE.md`, `qmap/TRAFFICPROFILE.md`) and `template/` file banners intentionally omit hardcoded release numbers so they never drift out of sync.
- Historical releases `v1` through `v3.7` remain as originally tagged; see **[`CHANGES.md`](CHANGES.md)** for the complete changelog.

---

## Licensing

- **Everything in this repository**: [MIT License](LICENSE), except [`qmap/quake_palette.lmp`](qmap/quake_palette.lmp) (LibreQuake, BSD-3-Clause; see below).
- **Textures**: all textures are generated procedurally from code — no id Software or third-party map textures are included.
- **Palette**: [`qmap/quake_palette.lmp`](qmap/quake_palette.lmp) is from [LibreQuake](https://github.com/MissLav/LibreQuake) (BSD-3-Clause; see [`qmap/quake_palette.LICENSE.txt`](qmap/quake_palette.LICENSE.txt)).
- **Map compilers**: requires [`ericw-tools`](https://github.com/ericwa/ericw-tools) (GPL, not included).
