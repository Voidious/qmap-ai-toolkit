# Gallery — maps built so far

Each map has a plan (`*_plan.jpg`) and a sheet of preview renders (`*_views.jpg`). The four Quake 1 maps with rebuildable source in [`examples/`](../examples) (`ca_lyceum`, `ctf_circuit`, `ctf_strata`, `ctf_bastion`) were rendered with the current `qmap/render.py` / `qmap/view_sheet.py` RGB `.lit` pipeline (`--gamma 0.5 --contrast 1.2`); the earlier five Q1 maps keep their original sheets from the older renderer (white lightmaps without RGB `.lit` and the legacy `raw^0.55` tone curve), since their source isn't in the repo. The three Quake 2 example maps in [`examples/`](../examples) (`q2_duel_turbine`, `q2_ffa_silo`, `q2_ctf_conduit`) were rendered directly from their compiled `IBSP:38` in-BSP RGB lightmaps and 24-bit PNG textures with `--preset q2pro --strict-cameras`. To reproduce the four refreshed Q1 sheets without altering the frozen `examples/` scripts, compile each map and run `python3 template/views.py <bsp> <out.png> --cameras <cameras.json> --gamma 0.5 --contrast 1.2 --strict-cameras` (then save as optimized JPEG quality 85), using the `views` list in `ca_lyceum/views_lyceum.py`, `ctf_circuit/views_circuit.py`, and `ctf_bastion/views_ctf.py`, and `CAMS` in `ctf_strata/views.py` — with `ctf_strata` camera 1 nudged out of the east atrium wall (`x=512`) from `(520, 0, 600)` to `(496, 0, 600)` to pass `--strict-cameras`.

**How to use this.** It is a reference, not a blacklist. Reuse the building blocks and broad
archetypes you see here freely — hubs, courts, cruciform halls, balconies, loops, broad stairs,
and high ground with two ways up are the vocabulary of every good map, and original Quake built
dozens of distinctive maps from just a few broad visual themes (base, gothic, runic, elder). What
to avoid is *copy-pasting* a previous map's room plan or textures out of habit — start fresh from
`template/`, pitch multiple genuinely distinct options, and aim for a fresh take on a classic form
(GUIDE section 3).

| Map | Mode | Symmetry | Skeleton | Look |
|---|---|---|---|---|
| ca_agora | CA 6–10 | rotation | Four quadrants of ground halls (0) and galleries (128) round a central court (0); upper walks (224) meet on a bridge over the court (RA on the bridge, Quad below it) | industrial base |
| ca_vigil | CA | rotation | Cruciform church: nave and aisles (0), chapels in the corners, a crypt (−128) under the crossing, upper galleries (224) along both sides of the nave with bridges across | gothic |
| ca_crucible | CA | two-sided (hammer / anvil) | One great foundry hall with a lava pool and an RA island in the middle; a conduit loop round the outside; furnace rooms at the ends linked by teleporters; two decks (192) joined by a bridge over the lava | runic foundry, lava |
| relay | FFA | none | Central atrium / reactor; a sunken yard (−64) along the south and west; a balcony and mezzanine (160) along the north with a vault (256) in the corner; teleporters and a jump pad | slipgate tech |
| ca_cistern | CA/TDM 8–12 | none | A row of halls (0); a sunken cistern band (−96) with tunnels along the south; a gallery and colonnade (160) along the north | drowned waterworks, teal |
| ctf_bastion | CTF 8–12 | rotation | Bases at the east and west ends; a central mid room; side routes; an undercroft (−128) and a high route (192); hook-only perches | rival forts, black and gold mid |
| ca_lyceum | CA/TDM 8–12 | none | A hub with three distinct satellites (tower with a 288 stand, sunken pit, duel hall); a balcony (160) over the hub leading to a gallery and to a climb up to the stand | lamplit academy: marble, an observatory under the night sky, a black fresco hall |
| ctf_circuit | CTF 8–12 | mirror | A "theta" racetrack round a solid core: a high arc (192) along the north, a low arc (−128) along the south, and a spine through the core and a mid chamber (Quad) | desert citadel: sandstone, glazed team-coloured tile, a gilded cupola |
| ctf_strata | CTF 8–12 | rotation | Two whole levels stacked base to base: lower halls (0) under upper decks (256); a tall open-sky atrium in the middle where the decks cross as bridges over the arena (Quad); covered side lanes (undercroft below each bridge, arcade wall beside it); a well through the slab in each half; flags on a mezzanine (128) between the levels | "The dig": banded ironstone, slate, chalk and flint strata, team-coloured cable strips and lamps by half, direction signs |

**A family resemblance to know about.** Relay, Cistern and Lyceum share one skeleton: a central
hall at floor level, a broad stair to a balcony strip along the north edge, a sunken band along
the south, a tall room in the west. It came from starting each map by copying the previous one.
Each is a good map — but a fourth in that family would not be news. Circuit broke the pattern by
sketching three different skeletons before building anything.

**What the group liked most:** Crucible, then Agora and Relay (before Lyceum and Circuit were
built); Lyceum's hub and observatory and Circuit's look were called out as striking. The most
recent maps (Circuit, Strata) are the group's favourites; Strata's light wells were singled out.
Disliked elsewhere: maze-like CTF with close flags (ctf6).

## Quake 2 example maps (`examples/q2_*`)

Three reproducible Quake 2 (`IBSP:38`) reference maps built with `template/` + `GAME=q2 bash build.sh`, 24-bit RGB PNG textures + `.wal_json` sidecars, and drop-in `<NAME>.pak` packaging (preview sheets via `--preset q2pro --strict-cameras` plus live in-client Q2PRO screenshots; full metrics and byte-identical `.map` checksums in each map's `profile.json`):

| Map | Mode | Symmetry | Skeleton | Look | Renders |
|---|---|---|---|---|---|
| [`q2_duel_turbine`](../examples/q2_duel_turbine) | Q2 Duel (OpenTDM 1v1) | none | Asymmetric 4-tier industrial turbine hall (`0`) + sunken coolant sump (`-96`, `MH`) + NW catwalk gallery & SE rail balcony (`+128`, `CA`/`RG`) + NE upper rail deck (`+256`, `BA`); sheltered `CA ↔ MH` comeback loop baffled from `BA`, `func_plat` lift + two `tele_pad`s | Gunmetal steel, warm ochre hazard trim, teal coolant pit, titanium upper catwalks | [plan](q2_duel_turbine_plan.jpg), [views](q2_duel_turbine_views.jpg), [Q2PRO](q2_duel_turbine_q2pro.jpg) |
| [`q2_ffa_silo`](../examples/q2_ffa_silo) | Q2 FFA (OpenFFA 4–6p) | rotation | Rotational 4-tier octagonal silo (`0`, `MH`) + twin conduit undercrofts (`-128`, `BA`/`Power Shield`) + `+128` Quad cross-bridge & catwalks + `+256` upper control lofts (`RG`/`Adrenaline`); `10` DM spawns, dual `func_plat` lifts, `tele_pad` return, `8×` `item_armor_shard` runs + `Pack` | Brutalist concrete, olive bulkhead panels, slate-blue upper galleries, mossy basalt undercrofts | [plan](q2_ffa_silo_plan.jpg), [views](q2_ffa_silo_views.jpg), [Q2PRO](q2_ffa_silo_q2pro.jpg) |
| [`q2_ctf_conduit`](../examples/q2_ctf_conduit) | Q2 CTF (ThreeWave 4v4–6v6) | mirror | Twin bases (`0` forecourt/chamber, `+128` flag mezzanine, `-128` undercroft) + three LOS-independent midfield routes (central atrium `Quad`/`Power Shield`, high `+128` north overpass `MH`, sunken `-128` south undercroft `BA`) with non-sky grapple trusses & dual `team1`/`team2` + DM spawns | Cobalt-blue vs. crimson-red turbine bases, graphite-and-gold atrium, titanium north, cyan south | [plan](q2_ctf_conduit_plan.jpg), [views](q2_ctf_conduit_views.jpg), [Q2PRO](q2_ctf_conduit_q2pro.jpg) |

## Height profiles (`profiles/`)

After nine maps the group asked why the layouts felt flat. `qmap/vprofile.py` measured our nine
maps against five classic QuakeWorld maps the group rates (aerowalk, ztndm3, dapak12, naked3,
naked4). The reference BSPs are not included; only their numbers are, in `profiles/profiles.json`.

| | stacked | levels | biggest level | overlook | cross-level sight | route height /1000 | angled walls | teleporters |
|---|---|---|---|---|---|---|---|---|
| **five classics** | 0.19–0.21 | 3.9–5.2 | 0.28–0.41 | 0.47–0.63 | 0.32–0.42 | 252–552 | 0.03–0.22 | 2–5 |
| ca_agora | 0.03 | 3.1 | 0.46 | 0.34 | 0.32 | 104 | 0 | 0 |
| ca_vigil | 0.29 | 3.8 | 0.57 | 0.41 | 0.36 | 128 | 0 | 0 |
| ca_crucible | 0.15 | 2.0 | 0.78 | 0.23 | 0.27 | 114 | 0 | 2 |
| relay | 0.00 | 4.1 | 0.48 | 0.55 | 0.40 | 229 | 0 | 2 |
| ca_cistern | 0.00 | 4.1 | 0.43 | 0.50 | 0.42 | 110 | 0 | 0 |
| ctf_bastion | 0.01 | 3.4 | 0.58 | 0.39 | 0.30 | 112 | 0 | 0 |
| ca_lyceum | 0.00 | 4.0 | 0.58 | 0.41 | 0.40 | 202 | 0 | 0 |
| ctf_circuit | 0.00 | 3.7 | 0.43 | 0.26 | 0.18 | 71 | 0 | 0 |
| ctf_strata | 0.32 | 2.5 | 0.56 | 0.31 | 0.17 | 61 | 0 | 0 |

What it says: the classics change height about **two to five times as often along their routes**
(item to item), spread their floor over **more levels with no level dominant**, let you **see
floor below you** from most places, and use **angled walls and teleporters**. Ours mostly stack
nothing, put half their floor on one level, and route along it. Strata stacks more than any
classic (0.32) and is still the flattest to *play*: two big level slabs, each crossed on its own
level (route height 61). **Stacked is not vertical**; what counts is how often a route climbs or
drops, and what you can see above and below you.

* `verticality_compare.jpg`: every measure, ours against the reference range.
* `verticality_refs.jpg`, `verticality_ours.jpg`: floor height maps of each map.
* `ctf_strata_section.png`, `ctf_strata_iso.png`: `qmap/section.py` and `qmap/iso.py` on Strata,
  which show the two slabs at a glance.

### Larger QuakeWorld reference maps (`profiles/large_refs.json`)

Because the original five classics are compact duel / small-team maps (`travel_median` 776–1,113),
`vprofile.py` also profiled **ten well-regarded larger QuakeWorld maps** — six custom multi-player
classics (`skull`, `bravado`, `spinev2`, `ultrav`, `schloss`, `cmt4`) and four canonical 4v4 TDM
classics (`dm3`, `e2m2tdm`, `cmt3`, `e1m2`). Their full JSON is in `profiles/large_refs.json`
(original BSPs are not included; use `vprofile.py map.bsp --targets --ref large` to compare against
this pool).

| Map | Travel med (p90) | Floor (k) | Spawns | Stacked | Eff levels | Dom level | Overlook | X-sight | Route vert /1000 | Level pairs | Angled walls | Teles / pads / plats |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **skull** | 938 (1888) | 2050 | 9 | 0.18 | 6.02 | 0.30 | 0.56 | 0.50 | 208 | 0.93 | 0.24 | 2 / 1 / 0 |
| **bravado** | 954 (1525) | 1551 | 9 | 0.07 | 4.30 | 0.36 | 0.66 | 0.38 | 216 | 0.95 | 0.19 | 2 / 0 / 1 |
| **spinev2** | 985 (1912) | 1553 | 7 | 0.07 | 4.76 | 0.38 | 0.47 | 0.27 | 131 | 0.75 | 0.08 | 4 / 0 / 0 |
| **ultrav** | 1356 (3256) | 1394 | 7 | 0.13 | 4.79 | 0.32 | 0.27 | 0.23 | 113 | 0.82 | 0.30 | 4 / 0 / 1 |
| **schloss** | 1690 (3053) | 2995 | 9 | 0.20 | 6.67 | 0.29 | 0.49 | 0.37 | 194 | 0.91 | 0.12 | 2 / 1 / 0 |
| **cmt4** | 1740 (2866) | 3616 | 11 | 0.25 | 7.85 | 0.31 | 0.39 | 0.26 | 253 | 0.98 | 0.04 | 3 / 0 / 2 |
| **dm3** | 2306 (4600) | 4713 | 7 | 0.21 | 8.77 | 0.24 | 0.43 | 0.29 | 180 | 0.98 | 0.09 | 2 / 0 / 3 |
| **e2m2tdm** | 1983 (3277) | 3039 | 7 | 0.19 | 4.90 | 0.44 | 0.24 | 0.16 | 128 | 0.89 | 0.22 | 2 / 0 / 5 |
| **cmt3** | 2242 (3802) | 3783 | 9 | 0.16 | 8.75 | 0.22 | 0.40 | 0.26 | 193 | 0.97 | 0.21 | 2 / 1 / 0 |
| **e1m2** | 2048 (3440) | 3902 | 14 | 0.22 | 5.33 | 0.36 | 0.44 | 0.17 | 210 | 0.90 | 0.03 | 7 / 0 / 1 |
| **10-map range** | 938–2306 | 1394–4713 | 7–14 | 0.07–0.25 | 4.30–8.77 | 0.22–0.44 | 0.24–0.66 | 0.16–0.50 | 113–253 | 0.75–0.98 | 0.03–0.30 | 2–7 / 0–1 / 0–5 |

Key contrast against the five compact classics: every larger classic keeps `dominant_level <= 0.44`
(`<= 0.38` on 9 of 10), adds more effective levels (`4.30–8.77`), uses angled walls (`0.03–0.30`)
and `2–7` teleporters, and keeps `route_level_pairs` high (`0.75–0.98`), while
`route_vert_per_1000` naturally drops to `113–253` as horizontal item-to-item runs lengthen.
Individual classics still vary widely across measures (`stacked_share 0.07–0.25`,
`overlook 0.24–0.66`, `cross_level_sight 0.16–0.50`), so treat the pool as a diagnostic spread
rather than a 9/9 checklist (see [`GUIDE.md` Section 3](../GUIDE.md#3-design-fresh-takes-on-classics)). `dm2` is omitted from the
table because significant floor remains button- and rocket-jump-gated in `vprofile`'s walk+lift+swim
model (visible with `--rj`).

### Classic CTF reference maps (`profiles/ctf_refs.json`)

To calibrate CTF scale, verticality, side-route independence, and hook-off vs. hook-on flag runs
from established maps only (omitting our own unplaytested CTF prototypes), `qmap/ctfprofile.py`
profiled **ten classic Threewave CTF maps** (`ctf1`, `ctf2`, `ctf3`, `ctf4`, `ctf5`, `ctf6`,
`ctf8`, `ctf2m1`, `ctf2m3`, `ctf2m4`). Original BSPs are not included; full JSON is in
`profiles/ctf_refs.json`.

| Map | Travel med (p90) | Eff levels / dom / stacked | Route vert /1000 | Flag walk (s) | Walk mid LOS routes | Flag hook model (s, speedup) | Hook mid LOS routes | Single mid vantage cuts all? (walk / hook) | Notes |
|---|---:|---|---:|---:|---:|---:|---:|---|---|
| **ctf2m1** (McKinley Station) | 2972 (5123) | 5.76 / 0.34 / 0.34 | 208 | 6220u (20.2s) | **3** (1.0 / 1.16 / 1.50×) | 14.4s (1.40×) | **3** (1.0 / 1.14 / 1.43×) | **No / No** (bypass 1.16× / 1.14×) | Gold-standard 3-lane split: mid + south wing + high north (`12` teles) |
| **ctf1** (McKinley Base) | 2608 (5320) | 5.91 / 0.32 / 0.31 | 329 | 5965u (19.0s) | 1 | 16.7s (1.13×) | 1 | Yes / Yes | Open central room + wide N/S kiting loops, single base-entry neck on plan |
| **ctf5** (Da Ancient War Grounds) | 2302 (4453) | 4.74 / 0.51 / 0.24 | 189 | 6096u (19.0s) | 1 | 11.6s (1.64×) | 1 | Yes / Yes | Open three-tier chasm (big hook speedup); single base gate on plan |
| **ctf2m3** (Spill the Blood) | 2098 (4878) | 3.88 / 0.51 / 0.29 | 139 | 7408u (23.2s) | 1 | 16.7s (1.39×) | **2** (1.0 / 1.03×) | Yes / **No** (bypass 1.11×) | Horseshoe U-layout (`5.3×` winding); hook splits upper/lower east crossing |
| **ctf8** (Strongbox) | 1806 (3418) | 3.00 / 0.54 / 0.15 | 120 | 4264u (13.3s) | 1 (2 spatial) | 11.0s (1.21×) | 1 | Yes / Yes | Open central court — two physical paths, one mid vantage sees both |
| **ctf3** (DySpHoRiA) | 1546 (2398) | 6.03 / 0.42 / 0.35 | 346 | 2720u (8.6s) | 1 | 6.8s (1.27×) | 1 | Yes / Yes | Narrow straight spine (`mid_sees_flag = true`) |
| **ctf4** (Forgotten Mines) | 2376 (4802) | 5.75 / 0.37 / 0.13 | 226 | 6234u (20.3s) | 1 | 17.7s (1.15×) | 1 | Yes / Yes | Narrow linear mine tunnel with single center choke |
| **ctf6** (Vertigo) | 2536 (5848) | 8.46 / 0.27 / 0.30 | 225 | 7121 / 4982u | 1 | 18.5 / 12.7s (1.21×) | 1 | Yes / Yes | `1.43×` one-way asymmetry (`3.17×` winding maze around close `1572u` flags) |
| **ctf2** (The Kiln) | 845 (1916) | 4.89 / 0.42 / 0.60 | 254 | 1-way (2310u) | — | 1-way (4.8s) | — | — | All 4 `func_plat` lifts modeled; return path still cut in static hull model (`func_door` counts as open) |
| **ctf2m4** (Ruins of NeoMinonk) | 4770 (10364) | 6.27 / 0.38 / 0.23 | 166 | 12311u (38.5s) | 1 | 26.5s (1.45×) | 1 | Yes / Yes | Lift-heavy (`18/20` `func_plat` lifts modeled); walk flag route connected via lifts, hook speeds up `1.45×` |

Takeaways: many early Threewave Episode 1 maps funnel through a single central room (`ctf8`), a
linear spine (`ctf3`, `ctf4`), or a single base-mouth neck (`ctf1`, `ctf5`), which makes
`ctf2m1` (*McKinley Station*) the sole 3-route walk outlier in the ten-map pool (`1.0 / 1.16 / 1.50×`
walk, `1.0 / 1.14 / 1.43×` hook). That is a strong reference point, not the only valid CTF shape —
contested central arenas with baffled flank bypasses and mid cross-links, two-route vertical splits,
and horseshoe layouts like `ctf2m3` all play well. Full-scale playable classics (`ctf1`, `ctf5`,
`ctf2m1`) cluster at **~5,900–6,700u flag-to-flag walking** (`~19–22 s`), **~11.6–16.7 s
`ctfprofile.py` hook model time** (`1.1–1.6×` speedup; uncalibrated `650 u/s` pull + `0.35 s` latch
model), and real multi-level verticality (`eff_levels 4.7–5.9`, `route_vert 189–329`), while
horseshoe `ctf2m3` walks `7,408u` (`23.2 s`; `16.7 s` hook) and still plays well at `eff_levels`
`3.9` (`route_vert 139`). See [`GUIDE.md` Section 3](../GUIDE.md#3-design-fresh-takes-on-classics)
(*CTF layout & route structure*).

### Classic duel, combat, lighting & traffic references (`profiles/duel_refs.json`, `profiles/combat_refs.json`, `profiles/render_refs.json`, `traffic/`)

- **Duel spawn vulnerability, recovery & `YA + MH` comeback loops (`profiles/duel_refs.json`)**: calibrated on the five compact duel classics (`aerowalk`, `ztndm3`, `dapak12`, `naked3`, `naked4`) with `dm4` stored separately as a `negative_control` via `qmap/duelprofile.py`; see [`qmap/DUELPROFILE.md`](../qmap/DUELPROFILE.md) for metric definitions and reference bands.
- **3D combat exposure, overlook asymmetry & disengage (`profiles/combat_refs.json`)**: calibrated across all 15 classic QuakeWorld reference maps (the 5 compact duel classics and 10 larger classics above) via `qmap/combatprofile.py`; see [`qmap/COMBATPROFILE.md`](../qmap/COMBATPROFILE.md) for healthy/extreme reference bands and hotspot ceilings.
- **Lighting contrast & floor-shadow envelope (`profiles/render_refs.json`)**: calibrated across all 15 classic QuakeWorld reference maps (105 safe DM spawn-eye views, 0/105 false flags) for `qmap/render.py` and `qmap/view_sheet.py` (`flat`, `washed-out`, `shadow-floor`, `crushed-shadows`); see [`qmap/RENDERING.md`](../qmap/RENDERING.md) for thresholds and recalibration steps.
- **Topology traffic vs. human MVD occupancy (`traffic/`)**: aggregate rank-correlation study across 38 checked recordings (40 candidates) on `dm6`, `ztndm3`, `ca_agora`, and `ctf1` in [`traffic/VALIDATION.md`](traffic/VALIDATION.md) and [`traffic/reference.json`](traffic/reference.json).

### Quake 2 reference benchmarks (`profiles/q2_refs.json`, `profiles/q2_duel_refs.json`, `profiles/q2_ctf_refs.json`)

Original Q2 BSPs are not included; only aggregate benchmark JSONs are checked in:

- **Verticality, travel & DM/Duel pools (`profiles/q2_refs.json`)**: profiles the 9-map `q2duel` pool (`q2duel1`–`q2duel8`, `koldduel1`: `1,014k–2,664k` sq u, `travel_median 808–1,395u`, `eff_levels 2.45–5.69`, `overlook 0.20–0.64`) and the 3-map `q2dm` pool (`q2dm1`, `q2dm3`, `q2rdm2`: `1,711k–3,571k` sq u, `eff_levels 2.83–10.12`, `stacked 0.11–0.24`), used directly by `vprofile.py --targets --ref q2duel|q2dm|auto` and `combatprofile.py --ref q2duel|q2dm|q2all|auto`.
- **Q2 duel spawn & comeback benchmarks (`profiles/q2_duel_refs.json`)**: 11 Q2 duel maps (`q2duel1`–`q2duel8`, `koldduel1`, `q2dm1`, `q2rdm2`) measured with `duelprofile.py` (`300 u/s` walk, `1,080u` `ATTN_IDLE` respawn sound, Q2 RJ enabled: `5–10` DM spawns, `0–2` mutual LOS pairs, `1.66–6.40s` median `BA`/`MH` intercept, `2.78–9.46s` `CA ↔ MH` cycle).
- **Q2 ThreeWave CTF benchmarks (`profiles/q2_ctf_refs.json`)**: all five id Software ThreeWave CTF maps (`q2ctf1`–`q2ctf5`: `2,964k–7,020k` sq u, `travel_median 2,098–3,193u`, walk flag runs `18.8–33.8s`, ThreeWave `650/650 u/s` non-sky grapple runs `17.9–33.6s` (`1.01–1.09×` speedup), `9–14` team initial spawns + `7–22` DM respawns).
