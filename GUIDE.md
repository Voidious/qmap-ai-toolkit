# Building Quake 1 / QuakeWorld & Quake 2 maps with an AI model — field guide

This guide and toolkit grew out of building nine initial multiplayer maps for one QuakeWorld group —
Clan Arena (Agora, Vigil, Crucible, Cistern, Lyceum), FFA (Relay), and CTF (Bastion, Circuit,
Strata) — followed by newer vertical layouts, ~85+ delivered builds of playtest and screenshot
feedback, demo analyses of the group's games, quantitative height and item surveys against
classic QuakeWorld maps, and full Quake 2 (`IBSP:38` / `QBSP:38`) map-making, analysis, and
packaging support benchmarked against 17 classic Q2 duel, DM, and CTF maps. Everything here was
learned the hard way.

Read section 3 before you design anything (especially *Design for height*), section 9 before
you texture anything, and [section 14](#14-quake-2-design-pipeline-and-gotchas) before building a
Quake 2 map. Treat the process, style notes, and numeric ranges here as **calibrated
starting points and diagnostics**, not rigid laws — adapt them to your mode, map concept, and
group's taste.

The code is a starting point, not a framework, and not a cage. Each map's layout and look are
written fresh on top of a shared core, and every map so far extended that core when the design
needed something it couldn't do. **The toolkit's limits are not the map's limits — extend
`template/`, `qmap/`, and this guide whenever a design or workflow outgrows them.**

---

## 1. What's in the box

```
template/               START HERE for a new map
  _core.py              settings (name, mode, REF, worldtype, route format, symmetry, wall grammar, TEXTURES defaults [EDGE_TEX, LIQUID_TEX, TELE_*, PLAT/BUTTON/DOOR/SECRET_DOOR_TEX], MOVER_TEX_CENTER, Q2 texset/sky, bounds, light scale), the grid,
                        building primitives (axial + sloped/vaulted ceilings, arches, trusses,
                        buttresses, curved walls/curved_stairs()/rotundas/cylinders, axial & diagonal ramps, off-grid stairs(), clip() / PLAYERCLIP & stairs(..., clip=True),
                        aligned one-way & two-way slipgates, tele_pit() [recessed depth & inset=]/tele_pad()/tele_dest()/Q1 drop_in exits, ra2_arena()/spawn(..., arena=), lifts/single- & multi-switch doors/Q2 train() with per-face side_tex/center/fit/world_u, reset_zone/race_route, SP/episode spawns/monsters/
                        keys/sigils/gates/secret_door/button/triggers/jumppad()/push_volume(), point_light(color=...) overrides, ambient() soundscapes (Q1 ambient_* / Q2 target_speaker), off-grid inlays (seamless=True opt-out), liquid(open_sides=/waterfall=), panel(freestanding=/seamless=), team halves via carve_pair/TEAM_PAIR & split_halves), Q1/Q2 texture mapping
  _layout.py            the map itself - a demo exercising axial, non-box, clip(), ambient() & mechanics primitives
  _itemh.py, _items.py  item helper / your items (supports Q1 incl. H15/big ammo crates/powerups and centered Q2 items under GAME=q2)
  _out.py               .map + .json (+ opt-in KTX .route) writer: per-face texturing, wall-grammar presets (banded,
                        ashlar, ribbed, courtyard, fortress), pendant lamps, Valve 220 axes (and GAME=q2 Valve 220 /
                        MIST|DETAIL / Q2 worldspawn, lights, movers, teleporters, spawns, OpenRA2 arena & centered items), Q1 clip / Q2 PLAYERCLIP|DETAIL+NODRAW brushes,
                        ambient_*/target_speaker soundscapes, off-grid stairs() step brushes, runtime movers (incl. func_door_secret, func_train/path_corner, func_episodegate, func_bossgate, viewer-right fit/center UVs),
                        aligned slipgates / tele_pit & Q2 tele_pad pads / shared tele_dest entities, SP/episode entities & wiring
                        warnings, KTX race_route_start/marker chains, bottom-anchored low rail UVs, off-grid inlays, surface_textures/inlays/decal_meta/liquid_meta/push_meta JSON exports, and 16-unit floor minlight skins
  texgen_blockout.py    plain zone-coloured textures for layout builds (height marks, bk_door, warp & mat; --game q2 for PNG + .wal_json)
  build.sh              generator -> qbsp (BSP2=1 for -bsp2; GAME=q2 for -q2bsp via ERICW_Q2/ERICW) -> vis -> light -> check.py -> vprofile.py (--check --targets --ref "$VPROFILE_REF"; --mode race|sp) -> pak.py (GAME=q2 default <NAME>.pak; PAK=0 skips)
  q2smoke/              standalone zero-asset one-room Quake 2 smoke harness (maps/smoke.map, PNG + .wal_json, gen_textures.py)
  plan.py, views.py     top-down plan image (with trigger_push volumes/arrows, race route, SP & Q2 liquid/item overlays/legend); preview renders with brightness/contrast/shadow readouts (ezQuake & --preset q2pro)
qmap/                   shared tools - reuse or extend as needed
  games.py              stdlib-only per-game constants, physics, standing/ducked/pickup boxes, weapon stats & QW/Q2 item tables
  bsp.py                shared binary BSP reader for Q1 (BSP29, BSP2, BSP2-RMQ) and Q2 (IBSP:38, QBSP:38) with Numba-ready collision arrays
  numba_cache.py        content-addressed cross-module @njit(cache=True) dependency stamping & __main__/__mp_main__ cache-poisoning guard (self-healing shared CLI/spawn caches)
  trace.py              Numba @njit collision tracer (BSPTracer, box_trace, point_contents, scan_floors with normal.z >= 0.7 dry steep-slope floor filtering & outward normals) for Q2 brush planes and Q1 clipnodes/hull-0
  check.py              reachability (--game q1|q2; walk / jump / swim / teleport / push, 32u hull steps, strict > 56u clearance, clip() PLAYER_AIR separation, Q2 56u jump & 66u headroom, trigger_push/push_volume shaft/chain/wall-slide simulation, thin teleporter fallback, synthetic steep-buttress stand-in filtering with slides/low-ledge jumps/sloped-bank swims, OpenRA2 per-arena scoping),
                        liquid checks (lava/slime exclusion, submerged spawns, uncontained vertical liquid faces, misnamed liquid textures / Q2 .wal_json contents),
                        Q1 & Q2 items/spawns (incl. MP spawns vs. brush movers, trigger_hurt & Q2 dmspot pads) / misc_teleporter & tele_pad(), one-way traps, blind pockets (with secret-alcove & touch-button exemptions),
                        floating structural solids (incl. unanchored slabs & floating/open-sky lamps), truss/buttress backing,
                        arch_door trim protrusion, panel() decal clipping & solid wall backing, sky curtains, cross-team symmetry leaks,
                        leftover blockout texture (bk_* / *_bk) warnings on custom-textured maps,
                        spawn sightlines, item placement & teleporter-pad/exit overlap, perches, stair (incl. carved-away pre-CLIP step solids) & axial-ramp walkability, invisible floating CLIP floors (> 24u over visual air), diagonal-ramp continuity,
                        16-unit slots (32x32 hull refinement on angled 'diag' prisms), deceptive 38..56u sub-hull vertical openings, grouped prism separation (< 64, incl. kind='stair' curved/half-turn wall-entry, flush rails/bridges & fill()/room gap parity),
                        mover (incl. Q2 g_func.c keys & func_train)/button backing & teleporter enclosure/backing/tele_pit (incl. recessed trigger depth)/frame-mat/runway/ledge/drop_in/loop clearances,
                        ZONE_FLOOR, stacked-room stair & wiring warnings, hull-1/hull-2 monster clearance & crucified zombie wall-backing,
                        and Q1-only --mode race (directed start->finish route checks, momentum gaps, relaxed one-way traps,
                        reset-teleporter validation & QuakeWorld +/-4096 notes) & --mode sp [--gravity 800] [--allow-lock-bypass] [--sp-budget-profile standalone|carryover]
                        (directed player_start->trigger_changelevel progression, gravity-scaled jumps/gaps &
                        elevated spawn/teleporter drops, trigger_hurt hazards, lock-and-key/target-targetname/
                        counter/per-skill/pre-key-drop & mid-air run-off softlock validation, lock-and-key /
                        locked-door bypass detection, bounded multi-key &
                        one-way bridge order/timing search, hybrid SP+DM deathmatch item-overlap & 2048 notes,
                        per-skill monster HP vs. non-secret ammo budget audit, and secret-alcove exemptions)
  pick_spawns.py        spawn solver (Q1 & Q2; excludes movers, trigger_hurt, trigger_push volumes / 96u push_volume dests & Q1 tele-runways; Q2 adds 66u headroom & 64x64 dmspot):
                        largest set (--mode max) or duel-scored 5-7 spot set (--mode duel) with zero mutual line of sight on dry floor
  pick_spawns_sym.py    the same for symmetric maps (SYM=rotate or SYM=mirror, Q1 & Q2)
  routes.py             walking & hook/grapple routes and times between flags or any two points (320/460 u/s QW; 300/650 u/s Q2), per run
  sightlines.py         longest straight sightline per floor level
  contact.py            CA / RA2 / team-mode spawn-spread pacing proxy (Q1 & Q2 JSON or compiled BSP29/BSP2/BSP38, with per-arena RA2 grouping)
  q2modes.py            Quake 2 mode profiles & validators (Duel/TDM OpenTDM, FFA OpenFFA, RA2 arena keys, Instagib rail sightlines, Freeze Tag thaw spots & grapple routes)
  collide_cmp.py        audit Q1 & Q2 visual-pass collision diffs (player, projectile, sky, liquids, Q2 ladder) and
                        report excluded Q1/Q2 runtime movers, triggers, monsters, keys, area portals & teleport wiring
  texcheck.py, TEXCHECK.md   Q1 & Q2 texture course/seam/portal alignment (`--seamless-texture` opt-out), func_plat / --panel-texture (any orientation) & auto-discovered inlay()/panel() (--json, seamless=True opt-out) fractional panel tiling & UV origin checks,
                        leftover bk_* blockout texture detection (leftover-blockout), uncontained vertical liquid faces (uncontained-liquid), WAD/PNG/content/sky hazards (incl. Q2 SURF_SKY, vertical sky drop-curtains & Q2 custom skybox 12-edge continuity `skybox-seam`), compiled standable-floor lightmap lint, and advisory vertical-wall lighting percentiles (`wall_lighting` / `--wall-dark-threshold`) (BSP29/BSP2/BSP2rmq & Q2 BSP38)
  render.py, view_sheet.py, RENDERING.md   BSP29/BSP2/BSP2rmq (.lit, dual-layer sky* compositing) & Q2 BSP38 (in-BSP RGB + PNG, local env/<SKY>* cubemap skybox projection) previews with
                        ezQuake & --preset q2pro calibration, contrast/floor-shadow diagnostics, camera checks & before/after sheets
  q2tex.py              Quake 2 unquantized 24-bit RGB PNG + .wal_json sidecar writer, surface-role presets, animation chains & seamless `save_q2_skybox()` writer
  texgen.py, texgen_runic.py, texgen_cistern.py   procedural texture helpers (--game q1 palette-quantised; --game q2 24-bit PNG + .wal_json)
  fsq.py                error-diffusion quantising for colours the palette lacks (cream, ivory)
  makewad.py            palette PNGs -> WAD2;  quake_palette.lmp (LibreQuake, BSD-3)
  pak.py                stdlib-only Q1/Q2 PACK (.pak) reader/writer & GAME=q2 drop-in <NAME>.pak packager (maps/<NAME>.bsp, textures/<TEXSET>/*.png omitting .wal_json, local custom env/<SKY>*)
  episode.py            multi-map Q1 SP episode scaffolding (init incl. fallback hub DM spawns), trigger_changelevel chain,
                        start.bsp hub / DM spawn coverage & per-skill SP ammo budget validation (check on JSON/BSP29/BSP2/MAP), and -game <mod>/maps/ or pak0.pak packaging
  vprofile.py           compiled BSP29/BSP2/BSP2rmq & Q2 BSP38 (IBSP:38/QBSP:38 via trace.py) player-hull check (--check: normal.z >= 0.7 dry steep-slope floor filtering with downhill slides, low-ledge jumps, dry V-ditches & submerged steep banks/flooded V-channels; connectivity, OpenRA2 per-arena scoping, traps, MP spawns vs. brush movers/dmspot/trigger_hurt, narrow
                        passages, deceptive 38..56u sub-hull vertical openings, invisible floating CLIP/PLAYERCLIP floors (> 24u over visual air), blind pockets with secret-alcove & touch-button exemptions, item solid/slab-drop clearance, Q1 hull-1/hull-2 monster clearance,
                        plus JSON-backed push-pad/shaft/chain landing, blocked-stair, axial-ramp & diag_ramp continuity checks),
                        Q1-only --mode race directed course & reset-teleporter checks & --mode sp [--gravity 800] directed
                        progression/gravity-scaled jumps & drops/trigger_hurt/lock-and-key/counter/targeted-plat/
                        per-skill/run-off/order-timing/wiring checks, arena deep horizontal drop-offs & hazard-floor slab guards, water swim edges, Q1/Q2 func_plat lifts, vertical trigger_push shaft step-offs/chains/active-push sliding, Q2 func_train edges,
                        opt-in Q2 --double-jump, & opt-in --rj routing & high-ground counterability, verticality, advisory shape (footprint_fill, headroom_*) & travel-distance profile (--targets --ref duel|large|q2duel|q2dm|auto; Q2 pools from gallery/profiles/q2_refs.json)
  ctfprofile.py         compiled BSP29/BSP2/BSP2rmq & Q2 BSP38 (IBSP:38/QBSP:38) CTF route-independence
                        diagnostics: walk (hook-off) & grapple (hook-on; ThreeWave Q2 650/650 u/s) flag routes,
                        LOS-separated lanes, single-vantage chokes, flag exits, advisory shape passthrough, Q2 techs (gallery/profiles/q2_ctf_refs.json)
  duelprofile.py, DUELPROFILE.md   compiled BSP29 (QW) & BSP38 (Q2) duel spawn vulnerability (1,000u QW / 1,080u Q2 sound/LOS & RA/MH or BA/MH
                        interception), out-of-control recovery & race margin, and YA+MH / CA+MH comeback loop vs.
                        top-armor dominant overlook (classic bands in gallery/profiles/duel_refs.json & q2_duel_refs.json)
  combatprofile.py, COMBATPROFILE.md   compiled BSP29/BSP2 & Q2 BSP38 3D sightlines, overlook asymmetry (kill boxes &
                        perches), disengage / time-to-cover heatmaps, --instagib rail-only sightline report, classic bands, and --diff mode
  trafficprofile.py, TRAFFICPROFILE.md   demand-weighted player-hull betweenness on BSP29 & Q2 BSP38 (incl. Q2 OpenRA2 with --arena N per-arena scoping), predicted dead
                        wings/chokes, floor-sliced heatmaps & build diffs (MVD/MVD2 evidence in gallery/traffic/)
  itemprofile.py, itemcheck.py, ITEMS.md   BSP29 & Q2 BSP38 item-economy diagnostics (inventories incl. Q1 H15/H25 & small/big ammo crates, Q2 H2/H10/H25 & shards, directed
                        routes with func_plat lifts, water swim edges, walk-time & major-resource
                        transit/sound-range summaries, optional --rj deltas, RL/LG or RL/RG resource
                        trios, hypothetical --move) and MVDSV edict verification
  section.py, iso.py    side-on slices (automatic centered orthogonal cuts when omitted) and isometric cutaways of a map from its JSON
  flagtime.py, strip_ill.py   older CTF timing / visual-build helpers
examples/               seven finished maps (4 Q1 + 3 Q2) whose Python sources rebuild byte-identical .map files from this folder
  ctf_bastion/          Q1 CTF, 180-degree rotation; rival forts; emblems, perches, side routes
  ctf_circuit/          Q1 CTF, mirror symmetry; "theta" racetrack; glazed-tile team colours,
                        strips that follow stairs, banners, inlays, a cupola, route timing
  ca_lyceum/            Q1 Clan Arena 8-12, asymmetric; hub + satellites; marble with error
                        diffusion, a sky oculus, columns with bases and capitals
  ctf_strata/           Q1 CTF, rotation; two stacked levels, covered side lanes, light wells;
                        stratified walls, team lights by half, direction signs, a sun
  q2_duel_turbine/      Q2 Duel (OpenTDM 1v1), asymmetric; industrial turbine hall + 4-tier (-96/0/+128/+256)
                        BA/CA/MH loop, lift, tele_pad loop, 24-bit RGB PNG + .wal_json + drop-in .pak
  q2_ffa_silo/          Q2 FFA (OpenFFA 4-6p), 180-degree rotation; 4-tier (-128/0/+128/+256) brutalist silo + Quad bridge,
                        control lofts, conduit undercrofts, shard trails & secondary Q2 DM pickups (Adrenaline, Power Shield, Pack)
  q2_ctf_conduit/       Q2 CTF (ThreeWave 4v4-6v6), mirror symmetry; cobalt vs crimson turbine bases,
                        3-lane mid with non-sky grapple routes, dual team1/2 + DM spawns & dynamic ThreeWave techs
gallery/                plans + preview sheets for the 9 Q1 maps and 3 Q2 example maps (GALLERY.md); profiles/: height, duel, CTF,
                        combat, lighting & Quake 2 surveys (JSON + comparison figures); items/: reference
                        item-placement survey; traffic/: MVD occupancy correlation evidence
demos/                  QuakeWorld MVD (mvd.py) & Q2PRO .mvd2/.mvd2.gz (mvd2.py) readers, in-play verticality (vert.py),
                        occupancy vs. topology traffic (traffic.py), and reference CA / CTF scripts
tests/                  checked-in unit & regression tests + parallel runner (run_parallel.py;
                        primitives, clip, mechanics, rj/plat, render, texcheck, duel/combat/traffic/ctf/vprofile,
                        race, sp, episode, collide_cmp, check, games, bsp, numba_cache, trace, mvd2, profilers_q2, q2_build/q2tex/q2_writer_check/vprofile_q2/q2modes/q2_examples, cli_hygiene, versioning)
VERSION                 canonical SemVer version file
LICENSE                 MIT License (covers the repository, except qmap/quake_palette.lmp)
```

Requirements: Python 3 with numpy, pillow, scipy, matplotlib, numba; **ericw-tools** (qbsp, vis, light;
2.0 for Quake 2 `-q2bsp`) built from source; a QuakeWorld client (`ezQuake`) for Q1 multiplayer/race
maps, a vanilla Quake 1 single-player engine (`Ironwail`, `QuakeSpasm`, or `vkQuake`) for Q1 SP maps,
or `Q2PRO` / `Yamagi Quake II` for Quake 2 builds (see [section 14](#14-quake-2-design-pipeline-and-gotchas)
for the Quake 2 workflow, benchmarks, and `.pak` packaging).

Verify the Python checks and test suite first (no `qbsp` required):

```
python3 tests/run_parallel.py          # fast parallel runner (or: python3 -m unittest discover -s tests)
```

Prove your full compile pipeline by rebuilding an example (each generates textures, compiles the BSP,
and runs `check.py` + `vprofile.py`; `ctf_strata` also lists its verified `.map` md5 in section 13):

```
export ERICW=/path/to/ericw-tools/build
cd examples/ca_lyceum
python3 texgen_lyceum.py ltex
python3 ../../qmap/makewad.py ca_lyceum_b5.wad $(sed 's/.*/&=ltex\/&.png/' ltex_names.txt)
bash build.sh
python3 views_lyceum.py ca_lyceum_b5.bsp views.png
```
(ctf_circuit: `texgen_citadel.py ctex`, `ctex_names.txt`, `ctf_circuit_b5.wad`;
ctf_bastion and ctf_strata: see their build notes in section 13.)

---

## 2. Working with the human (the process that worked)

1. **Spec.** Mode (CA / FFA / TDM / CTF / duel / race / SP), player count (target and soft max; or
   target play length, episode/worldtype vibe, and difficulty curve for SP), favourite and
   disliked maps, symmetric or not — plus any layout ideas, sketches, theme, or gimmick the human
   already has in mind. Keep the kickoff brief instead of interrogating the human with a long
   questionnaire before sketching, and mention briefly that if they'd rather co-design hands-on
   (bringing their own sketch, room ideas, or pacing) instead of picking from pitched concepts, you
   can adapt the loop to their lead while keeping the same checks, renders, and `_bN` build
   hygiene. Size arena maps for their mode and player count by **travel distance**, not floor area
   (section 3, *Sizing a map*), and size SP maps by encounter count and progression arc (section 3,
   *Single-player map design & vanilla Quake 1 workflow*).
2. **Concept.** Before any blockout, draw **three** *structurally different* overall shapes as
   equally viable options on a one-page sketch (see section 3), with rough route lengths and each
   option's distinct feel and trade-offs — **do not** mark one as "Recommended" or "(Default)"
   unless the human asks for a pick. Use the gallery as reference rather than a veto list —
   overlapping a fundamental form is fine as long as the design is built fresh rather than copied
   from a previous map. The human picks. **Draw each one in section (side-on) as well as in plan**:
   where the levels are, what looks down on what, which routes climb. A plan alone hides exactly
   the thing our maps were short of (section 3, *Design for height*).
3. **Layout blockout** with the blockout textures. Deliver `.bsp`, `.map`, `.wad` (for Quake 2
   builds, `GAME=q2 bash build.sh` emits a drop-in `<name>.pak` bundling `maps/<name>.bsp`,
   `textures/<texset>/*.png` without `.wal_json`, and any local custom `env/<sky>*` — drop
   `<name>.pak` directly into `baseq2/`; Yamagi needs `r_retexturing 1`, the default, and
   `PAK=0` skips packaging), a top-down **plan
   image**, **sections** and an **iso cutaway** (`section.py`, `iso.py`), **preview renders**, a
   README. The human runs around in game and reports.
4. **Layout fix rounds** — structural changes only. Re-run every check and read the height
   profile (`build.sh` prints it) each build. **Settle the layout before the visual pass**: signs,
   inlays, bands and lamps are anchored to the geometry, so a structural change after the visual
   pass costs a texture round as well.
5. **Visual pass** — ask the human to pick a style: pitch **3–4 concrete, distinct, equally viable
   options**, describing each style's material palette, lighting mood, and room-by-room identity —
   **do not** mark one as "Recommended" or "(Default)" unless the human asks for a pick. Don't rule
   out a broad theme category (gothic stone, industrial base, runic
   foundry, temple, etc.) just because a gallery map used it — original Quake made dozens of
   distinctive maps from only a few broad visual styles. Aim for original textures, lighting, and
   room-by-room identity rather than avoiding category overlap. Structural changes (rooms, doors,
   main floor heights, routes) stay in step 4, but **bounded decorative architecture is welcome**
   — raised item plinths (≤ 16 units so players step right up, or with their own steps), column
   bases and capitals, door/arch frames, buttresses, wall reliefs/statues, railings, overhead
   beams, and cupolas — as long as movement lanes stay smooth and snag-free. Still run
   `collide_cmp.py` as an audit (exit 0 on pure texture rounds; otherwise confirm every diff is
   declared and catch silent contents bugs — see section 5 and gotcha 31), list every collision
   change by location in the build notes, and re-run the full check suite whenever collision
   changes. For Quake 2 builds, switch `TEXSET` in `_core.py` from `'bktex'` to a short per-map
   name (keeping `<TEXSET>/<name>` within Quake 2's 31-character texinfo limit) before painting
   custom textures so multiple `.pak` files in `baseq2/` never collide.
6. **Texture touch-up rounds** driven by the human's in-client screenshots. They find what your
   renderer can't: palette tints, lightmap seams, misaligned edges. Fix the whole *class* of
   problem each time, not just the pictured spot.
7. **When the human dislikes something but can't say what**, don't describe alternatives:
   **mock up 2–3 options, render them from the human's own screenshot angles, and present them
   neutrally without recommending one** (unless asked). (Lyceum's duel hall: the pick was instant
   once three versions were on screen.)
8. **Every build gets a new filename** (`name_bN`). QuakeWorld clients cache maps by name and
   will not re-download a changed map that kept its name.
9. For each fix, send a **before/after render** of the exact spot and say what caused it.
10. Small decorative or gameplay-neutral additions (item plinths, frames, statues, perches,
    banners, a cupola) can ride along with a visual pass — list every change that touches
    collision by location in the build notes and re-run the full check suite so the human knows
    exactly what to re-test (section 5, *Visual-pass collision audit*).

---

## 3. Design: fresh takes on classics

**Hard invariants vs. advisory design guidance.** Keep these two categories separate:
* **Hard mechanical invariants** (non-negotiable): every mechanical defect
  [section 5](#5-checks--run-them-every-build) flags (qbsp leaks, mutual spawn LOS, spawn/item
  connectivity, unintended unreached floor, traps, empty blind pockets, floating structural solids,
  prism separation, narrow passages, stair/ramp walkability, 16-unit slots, item margins), plus
  hook-off traversability in CTF and audited visual-pass collision (`collide_cmp.py`).
* **Everything else in this section is advisory**: layout archetypes, route topologies, landmark
  habits, and reference metric ranges are calibrated starting points — not rigid rules or a
  conservative checklist. Bend, remix, or deliberately trade off individual targets whenever a
  clear spatial idea calls for it.

**What went wrong once (and newer habits to watch for).** Three early maps in a row (Relay,
Cistern, Lyceum) came out with the same skeleton: a central hall at floor level, a broad stair up
to a balcony strip along the north edge, a sunken band along the south, a tall room in the west.
Nobody chose it — starting each map by copying the previous one turned that layout into an
accidental default. Even when building from scratch, two subtler defaults now creep in when design
guidance is read too conservatively:
* **In Clan Arena / DM / TDM:** a *ring of rooms around a bridged central hall* (such as Agora,
  Helix, and several subsequent builds). It is a great archetype — which is why players keep
  picking it — and it effortlessly hits every verticality and sightline metric at once, so agents
  default to it too often. Keep it in the vocabulary, not as the default skeleton: across 3 pitched
  concepts, use a ring-around-center form in **at most one** option and push the other two into
  genuinely different spatial forms.
* **In CTF:** *three completely sealed parallel lanes with cross-connections only near each base*.
  Solid, but formulaic when repeated every map; see *CTF layout & route structure* below for richer
  topologies and mid-map cross-connections.

**What "fresh" means — and what it doesn't.** Freshness lives in designing deliberately from
scratch — how spaces connect, where levels sit, how routes loop, and each space's silhouette —
rather than sleepwalking into a copy-pasted room plan or the safest metric-pleasing archetype.
Proven vocabulary (hubs, galleries, loops, broad stairs, two-way high ground, covered low routes)
belongs in every good map; two maps sharing a broad form play completely differently once their
elevations, sightlines, and focal spaces differ. Creative risks and deliberate metric trade-offs
(see *Targets & reference variance* below) are welcome whenever the layout plays cleanly.

**The concept step:**
1. Skim `gallery/GALLERY.md` as reference for what worked (and its height profiles) — not as a
   blacklist.
2. Sketch **three** candidates that genuinely differ *in skeleton* **from each other** (or refine
   the human's own concept directly if they brought one). Ask: where is the high ground, where is
   the low ground, what is the outer outline (L, horseshoe, offset wings, twin-hub, terraced
   canyon — not packed rectangles), what is in the middle (solid void? canyon? shaft? no center
   room at all?), and what deliberate trade-off gives each concept its own feel?
3. Measure before drawing conclusions: route lengths (`routes.py` on a quick blockout, or grid
   distance on the sketch) and longest sightlines.
4. Present all three as **equally viable choices** — never label one "Recommended" or "(Default)"
   unless asked — with a 1–2 line summary of each option's identity and classic touchstone (if any).

**Skeletons worth exploring** *(seeds, not a menu — invent or combine forms freely)*:
* **Offset wings / L or horseshoe:** two or three staggered combat wings joined by multi-level
  links, leaving solid void in the middle — low footprint fill, natural spawn breaks, no center
  room.
* **Twin-hub dumbbell / figure-8:** two distinct arenas joined by staggered multi-level connectors
  or two loops sharing a junction.
* **Terraced canyon / stepped hillside:** a directional elevation cascade across 4–6 broad
  terraces, ledges, and underpasses with light stacking (like `bravado` or `spinev2`).
* **Vertical tower / shaft:** a compact footprint around a multi-storey well or spiral core with
  combat spaces opening off at staggered heights via drops, lifts, or teleporters.
* **Three-wing cloverleaf / split street / fortress trench:** three rooms in an offset Y, or an
  exterior courtyard/canal flanked by asymmetrical buildings and tight interior cut-throughs
  (closer to `dm3`, `e1m2`, or `ultrav`).
* **One great hall broken by bold structure / ring round a court:** a cathedral or foundry split
  by angled piers and suspended decks (Crucible), or perimeter galleries round a court (Agora;
  at most one of three concepts).
* **Diagonal, octagonal, or stacked-slab twists:** angled halls, `rotunda` chambers, or linked
  stacked decks (Strata's light wells).

**Starting from a copy anchors you.** Start from `template/` (an empty demo) — not by copying the
previous map's coordinates. Reuse techniques freely, or extend `_core.py` / `_out.py` when a
design outgrows existing primitives (see section 4, *Extending the toolkit*).

### Shape one unified 3D space, don't pack room boxes

Comparing 23 classic Q1/Q2 maps against 57 toolkit maps exposed two layout habits that show up in
plan and section even on vertical maps:

| shape measure (design survey) | 23 classics, median | 57 of our maps, median |
|---|---|---|
| `footprint_fill` (floor footprint / XY bounding box) | **0.49** (0.26–0.63) | **0.68** (0.47–0.97) |
| `headroom_p25` (25th-percentile floor-to-ceiling height) | **128u** | **192u** |
| `headroom_ratio` (`headroom_p90 / headroom_p25`) | **3.05** | **2.18** |

`vprofile.py --targets` prints `footprint_fill`, `headroom_p25`, `headroom_p50`, `headroom_p90`,
and `headroom_ratio` as **advisory (`info`)** values next to each pool's reference range — never
as pass/fail checks. Don't game `footprint_fill` with dead-end tails; use these numbers to catch
when a layout has collapsed into packed medium-height boxes:

* **Carve shared multi-level volumes with open-fronted galleries instead of walled rooms joined by
  `door=True` tunnels.** Carve tall primary spaces first (`384–640u`), carve `128u`-tall galleries
  directly open onto them, and hang interior decks (`fill(..., z-16, z, None)`) rather than
  sealing every zone behind `64u` walls and doorways.
* **Use an irregular outline (L, horseshoe, offset wings).** One big rectangular box shares height
  but packs its bounding rectangle (`footprint_fill` ~0.70–1.00). Offset wings, L-shapes, or
  horseshoes keep `footprint_fill` in the classic ~0.45–0.55 range and break cross-map sightlines
  without falling back on a central hall ringed by galleries (which is already overused).
* **Build tight-to-tall headroom contrast.** Run `128u`-tall links and open-fronted galleries
  directly into `384–640u` spaces (`headroom_ratio` ~3–5×) so transitions feel compressed then open.
* **Use what already works in `template/`:**
  * `strip=10**6` (or `WALL_GRAMMAR='ashlar'` / `'ribbed'`) turns off the default `z0 + 144` light
    strip so `128u` galleries and links stay clean instead of pushing ceilings up to 192u+.
  * `primary=True` on a theme's main tall `carve()` pins `ZONE_FLOOR` (and auto-defaulted wall
    bands/grammar) regardless of carve order so one theme can span multiple tiers cleanly without
    tripping `zone_floor_warnings()`.
  * `diag_ramp(..., thick=16, apron='both')` builds suspended angled ramps you can walk under
    (keep `>= 64u` clearance below; at 45° and `128u` wide, place each end centre `~45u` from the
    deck edge).

**Worked example** (drop into `template/_layout.py` and clear `template/_items.py` — offset
wings, `0/128/256` tiers, `128u` open galleries, angled
`diag_ramp(..., thick=16, apron='both')`, and a `128u` link into `448u`/`512u` halls; leak-free,
passes `check.py` and `vprofile.py --check`, `footprint_fill = 0.47`, `headroom = 128/240/512`,
`ratio = 4.0`):

```python
carve((-512, -128, -192, 576), 0, 448, 'hall', primary=True, strip=10**6) # 448u west hall
carve((-640, -64, -512, 448), 128, 256, 'hall')                           # 128u open-fronted gallery
stairs(-512, -64, -384, 192, 'y', 0, 128, clip=True)                      # 0 -> 128
fill((-512, 192, -384, 256), 112, 128, None)                              # 128 landing (open below)
fill((-512, 448, -192, 576), 240, 256, None)                              # 256 upper deck
diag_ramp(-467, 301, -365, 403, 128, 128, 256, thick=16, apron='both')    # 45° suspended (~45u inset)
carve((-192, -128, 192, 0), 0, 128, 'hall')                               # tight 128u link -> tall halls
carve((192, -512, 512, 128), 0, 512, 'east', primary=True, strip=10**6)   # 512u east hall
carve((512, -384, 640, 128), 128, 256, 'east')                            # 128u open-fronted gallery
stairs(384, -448, 512, -192, 'y', 0, 128, clip=True)                      # 0 -> 128
fill((384, -192, 512, -128), 112, 128, None)                              # 128 landing into gallery
carve((512, -128, 640, 128), 128, 384, 'east')                            # stair well 128 -> 256
stairs(512, -128, 640, 128, 'y', 128, 256, base=128, clip=True)
carve((192, 128, 640, 256), 256, 384, 'east')                             # 128u upper gallery (256)
carve((-192, 128, 192, 256), 256, 384, 'hall')                            # 128u upper bridge (256)
fill((-320, 128, -192, 448), 240, 256, None)                              # open-fronted 256 catwalk
room_lamps((-512, -128, -192, 576), 448, step=256, value=480)
room_lamps((192, -512, 512, 128), 512, step=256, value=500)
for _r, _c in (((-640, -64, -512, 448), 256), ((-192, -128, 192, 0), 128),
               ((512, -384, 640, 128), 256), ((-192, 128, 640, 256), 384)):
    room_lamps(_r, _c, step=256, value=300)
spawn(-256, 512, 256, 270, 'w_hi')
spawn(-448, 512, 0, 270, 'w_lo')
spawn(256, -448, 0, 90, 'e_lo')
spawn(64, 192, 256, 180, 'e_hi')
```

### Landmarks, silhouettes, and instant room identity (<0.5s)

When a player spawns or pops out of a teleporter, they should recognize *which space they are in
and which way they are facing* in under half a second — before reading a texture or spotting an
item. Uniform medium-bright lighting plus the same `kickplate / wall / glowing strip / cornice`
banding in every room makes even distinct floor plans blur together on first sight.

Aim to give each major combat space a couple of unmistakable differentiators from its neighbors:

1. **Ceiling profile and upper-frame silhouette.** Players read the ceiling line in peripheral
   vision on frame one. Contrast a tall flat central hall with a `barrel_vault`, a pitched
   `gable_ceil` with overhead `truss` bays, an open `oculus` or `sky=True` courtyard, a sloped
   side alcove (`sloped_ceil`), or a 12-sided `rotunda`, rather than capping every room at the same
   flat height.
2. **Wall grammar and structural rhythm.** Don't default every room into horizontal neon strips.
   Set `WALL_GRAMMAR` or per-room `ZONE_GRAMMAR` / `carve(..., grammar=...)` in `template/` to
   match each space's architecture: `'ashlar'` (clean stonework with plinth and cornice, no glowing
   strip), `'ribbed'` (non-glowing girder band plus vertical `func_detail_illusionary` wall ribs),
   `'courtyard'` (monolithic outdoor cliff/courtyard walls meeting ground and sky without indoor
   trim or automatic wall sconces), `'fortress'` (open-sky fortress/citadel courtyards with 32u
   kickplate, sills/architraves, non-solid pilasters, and wall sconces, but no indoor ceiling
   cornice or glowing strip), and reserve `'banded'` (or explicit `strip=`) for deliberate
   navigation spines or team-coded bases.
3. **One focal landmark per major room.** Anchor each arena around a single bold architectural
   form — a stepped plinth, an arched bridge, a sky well, a buttressed colonnade, a recessed
   slipgate, or a sunken lava/water basin — rather than scattering identical crates everywhere.
   Keep landmarks directional (asymmetric north vs. south wall treatments, distinct bay profiles,
   or warm vs. cool focal accents) so players never lose orientation, even in `SYM='rotate'` or
   `'mirror'` layouts.
4. **Distinct lighting mood across spaces.** Let adjacent spaces step clearly in brightness,
   contrast, and color temperature — for example, a sunlit or high-key central court opening onto
   dimmer vaulted flanks and a warm sconce-lit lower wing — so crossing a doorway registers as a
   spatial transition immediately.

**Greybox silhouette check:** before starting a visual pass, inspect `views.py` and `section.py`
mentally ignoring blockout colors (or view them in grayscale). If two combat rooms can't be told
apart in under half a second by silhouette, ceiling profile, and landmark alone, differentiate
their geometry and wall grammar before painting textures.

### Interactive rhythm and sound cues

Lifts, doors and teleporters are tactical commitments, not substitutes for an ordinary route.
Give a lift a stairs/ramp alternative and a clear landing; keep its waiting area out of a single
unanswerable firing lane. A door can briefly break LOS or announce a rotation, but avoid making
the only spawn escape or flag route depend on a remote button. Test blocked/reversing movers,
multiple players, server-mod round resets and both directions of travel in the real client.

Place the lift motor, door movement, button click and teleport exit where opponents can hear
the approach without seeing everything. A loud exit or lift beside an otherwise strong camping
position creates an information tradeoff: the holder must move or reveal the rotation. Keep
exits away from spawn bodies and give arrivals room to accelerate. Do not silence all machinery
or stack competing noises until the useful cue becomes unreadable. Stock platform dwell is
three seconds; changing a key named `wait` does not change that stock QW behavior.

**Pickup sound cues work the same way.** In stock QuakeWorld, item pickups (`ATTN_NORM` — armor
clanks, health/MH pulses, weapon and ammo clicks) are broadcast to clients in the server's
**Potentially Hearable Set (PHS)** — so sounds carry through walls within the PHS — and attenuate
linearly with 3D distance to silence at **`~1,000` units** (already faint by ~850–950u, measured
between the picking-up player's origin and the listener's position rather than item centers).
Item-to-item 3D distance is still a useful design proxy for acoustic tradeoffs:
* Placing small health, ammo, or GA along common approach lanes creates a stealth versus resupply
  choice — an out-of-control player must decide whether grabbing a 15- or 25-HP health pack or
  rockets is worth broadcasting their wing.
* **Use `H15` vs. `H25` for distinct pickup audio cues (especially in duels).** In stock Quake 1 /
  QuakeWorld (`items.qc`), the three health tiers each play a **different sound**: 15-HP rotten
  health (`item('item_health', ..., flags=1)`) plays `items/r_item1.wav`, 25-HP medkits (`flags=0`)
  play `items/health1.wav`, and 100-HP Megahealth (`flags=2`) plays `items/r_item2.wav` (Quake 2
  similarly separates `s_health.wav` / `n_health.wav` / `l_health.wav` / `m_health.wav`). Mixing
  `H15` and `H25` across different wings or tiers gives opponents sharper positional reads inside
  the `1,000u` hearing radius — hearing `r_item1.wav` vs. `health1.wav` pinpoints *which* health
  pocket was just taken instead of flattening every heal to the same tone.
* Spacing major resources comfortably inside versus near or beyond `1,000u` shapes who can hear
  whom without leaving post: in the five duel classics
  ([`gallery/items/README.md`](gallery/items/README.md)), `dapak12` puts `RA↔MH` beyond the clip
  (`1,290u`) while `YA` sits within range of both (`856u` / `537u`), `aerowalk` puts `RA↔YA` right
  near the clip (`1,077u`) while `MH` sits well inside range of both (`721u` / `416u`), and
  `ztndm3` keeps all three inside `1,000u` (`453–841u`). Across all five maps, every minor pickup
  sits within `1,000u` of at least one major resource (farthest is `869u` on `aerowalk`).

**One-way vs. two-way teleporters.** Don't default to one-way portals everywhere — mix one-way and
two-way teleporters deliberately to match each link's role:
* **Two-way teleporters** (paired portals where each exits directly in front of the other, facing
  out into the room via `tele_pair()`) create fast, readable bidirectional shortcuts between
  stacked tiers or distant wings without locking players into a one-way commitment. They also drive
  classic pursuit, baiting, and re-entry mindgames (a player chased through a two-way gate can be
  followed immediately or counter-ambushed on the return). Across our classic reference maps,
  two-way teleporters are a core pattern — **5 of 6 duel classics** (`aerowalk`, `dapak12`,
  `naked3`, `naked4`, `dm4`, accounting for **14 of 24** duel teleporter triggers; `naked3` and
  `naked4` are 100% two-way) plus `spinev2` (2/2 pairs), `dm6` (1 pair), and `ctf2m1` (5 pairs)
  rely on them.
* **One-way teleporters** (`tele_recess()` / `tele_gate()` / `tele_pit()`) excel for asymmetric
  commitments: pulling a player out of a low pit or hazard basin onto an upper ledge, dropping an
  attacker onto a contested overlook with no free retreat, or preserving drop-versus-climb
  asymmetry (`ztndm3`, `dm2`, `dm3`, `skull`).
* **Non-wall silhouettes, elevated drop-in exits & shared destinations:** vary teleporter
  silhouettes beyond vertical wall arches where the space calls for it — use `tele_pit()` for
  flush floor pads (`depth=0`) or recessed drop-in wells (`depth=16`/`32`/`48`, e.g., pit escapes
  and subterranean slipgates; pass `frame=None` in tight shafts or lava trenches), pass
  `drop_in=True` (Q1 only) on an exit to drop players from mid-air (`<= 224u` dry, or any height
  into water) for vertical surprise and risk/reward, and register a shared `tele_dest(name, ...)`
  when multiple triggers feed one arrival (e.g., two lava-escape pads sharing a single safe exit —
  classic pattern in `3/30` reference maps, emitting one `info_teleport_destination` /
  `misc_teleporter_dest` with zero duplicate-entity or wiring warnings).

**Ambient soundscapes (`ambient()` — Q1 `ambient_*` and Q2 `target_speaker`).** Positional ambient
loops appear across classic Quake levels (roughly `36–40%` of classic Q1 TDM/CTF maps use
`ambient_*` and `5/8` (`63%`) of stock Q2 DM maps use `target_speaker`, from local BSP entity
audits; BSPs not redistributed), giving distinct wings quiet acoustic identity without touching
gameplay geometry. Use `ambient(kind, x, y, z, sym=True, ...)` in `_layout.py`:
* **Engine mapping & symmetry:** in Quake 1 (`GAME=q1`), `ambient()` emits the nine stock `misc.qc`
  positional entities (`ambient_drip`, `ambient_drone`, `ambient_comp_hum`, `ambient_flouro_buzz`,
  `ambient_light_buzz`, `ambient_suck_wind`, `ambient_swamp1`, `ambient_swamp2`, `ambient_thunder`;
  short aliases like `'drip'`, `'drone'`, `'comp_hum'`, `'light_buzz'`, `'wind'` also work), each
  looping locally with `ATTN_STATIC` rapid falloff. In Quake 2 (`GAME=q2`), it emits
  `target_speaker` (`g_target.c`), mapping shared presets (`'drip'`, `'drone'`, `'comp_hum'`,
  `'flouro_buzz'`, `'light_buzz'`, `'wind'`, `'water'`, `'fan'`, `'lava'`, `'machinery'`) or any
  `sound/`-relative `.wav` path (`'world/amb10.wav'`). Q2 defaults to `spawnflags=1` (`looped-on`;
  vanilla Q2 / Q2PRO play looped `s.sound` at fixed `ATTN_STATIC` / volume `1.0` — Q2 rerelease
  honors `attenuation` while volume stays `1.0`, though `ambient()` rejects non-`3` on loops —
  and identical nearby loops sum volume); pass
  `looped='off'` (`spawnflags=2`) or `looped=False` with `targetname=` for toggleable or triggered
  one-shot speakers (`volume`, `attenuation`, and `reliable=True` apply to one-shot speakers).
  Symmetric copies deduplicate automatically on the center/axis. Keep origins in open air (`16u+`
  off floors, ceilings, and walls) and call `ambient()` after carving: in Quake 2, an in-solid
  `target_speaker` gets no BSP cluster and is culled silent by the server (`ambient()` prints a
  call-time stderr note in Q2 mode when an origin touches grid solid; sloped/vaulted ceilings
  aren't checked).
* **SP, CTF, and TDM — sparse room identity:** tie each emitter to a visible architectural source
  — `drip` in a cistern or flooded undercroft, `drone` / `comp_hum` / `fan` in a machinery bay or
  base generator room, `wind` in an exposed courtyard or shaft, `swamp1`/`swamp2`/`thunder` in
  outdoor SP pockets. One emitter per distinct landmark or wing is enough; never blanket every hall
  or stack duplicate Q2 loops on top of one another.
* **Duel (1on1) — keep combat audio clean:** on tight duel maps, every pickup click, lift motor,
  and jump inside the `1,000u` hearing radius is tactical information. Default to **no ambient
  loops** in duel — or, at most, a single soft `ATTN_STATIC` cue (`drip` / `light_buzz`, using
  `sym=False` in an outer corner or placing it on a symmetry-axis landmark since `ambient()`
  defaults to `sym=True`) well away from `RA`/`MH`/`YA` and main combat rooms. Avoid harsh or loud
  loops (`flouro_buzz`, `suck_wind`, heavy machinery) right beside major armor/weapon contests in
  any MP mode.

### Multiplayer doors & buttons (`func_door`, `func_button`)

`door()` and `button()` are not SP-only progression tools — interactive shutters, button-triggered
lifts, and shootable switches are a core multiplayer craft element across classic Quake:

* **Classic prevalence:** `func_door` appears in **3 of 6 duel classics** (`dapak12`, `naked3`,
  `naked4`), **6 of 10 larger QW classics** in [`gallery/items/README.md`](gallery/items/README.md)
  (`skull`, `spinev2`, `ultrav`, `cmt4`, `cmt3`, `e1m2`), **3 of 6** id1 `dm1`–`dm6` maps (`dm1`,
  `dm2`, `dm5`; `dm6` has only a shootable `func_door_secret`, and `dm3`/`dm4` have none), and
  **9 of 10** Threewave CTF classics in
  [`gallery/profiles/ctf_refs.json`](gallery/profiles/ctf_refs.json) (all except `ctf1`, which
  uses six `func_door_secret`s — 10/10 with doors; counts from a local BSP entity audit, BSPs not
  redistributed). `func_button` appears in **3/6 duel**, **5/10 larger** (shootable `health > 0` in
  `cmt3`, `e1m2`), **3/6 id1** (shootable in `dm2`), and **6/10 CTF** classics (shootable in
  `ctf2m4`; `ctf2` also uses shootable `func_door`s directly).
* **Classic MP roles:**
  - *LOS-breaking choke shutters & base gates* (`skull`, `ultrav`, `dm2`, Threewave CTF): break
    long corridor sightlines and broadcast an audible rotation cue (`sounds=1..4`) without
    permanently sealing a lane.
  - *Button-triggered fast lifts, item doors & traps* (`dapak12`, `naked3`, `naked4`, `spinev2`,
    `dm2` `dmg=1000` Yellow Armor crushers): a button-driven `func_door` (`angle=-1`,
    `speed=250–400`, `wait=2–4`) gives a deliberate activation sound cue and avoids `func_plat`
    auto-triggering underfoot (note: a `func_door` used as a lift moves by `brush_height - lip`,
    so its brush must be at least `rise + lip` tall); touch-button crusher traps (button `wait=5`,
    high door `dmg`) let nearby players punish an enemy committing to an item cubby.
  - *Shootable switches (`health=1`) for remote gates & bridges* (`dm2` Red Armor secret gate,
    `cmt3` `start_open=True` retractable lava bridge, `e1m2`, `ctf2m4`): lets players trigger or
    deny a bridge, trap, or item gate from across a room.
* **MP tuning (`speed`, `wait`, symmetry, Q2):**
  - Stock `door()` defaults (`speed=100, wait=3`) are SP-paced. For Q1/QW DM and duel flow, raise
    `speed` to **`200–400`** and keep `wait` tight (**`2–4 s`** for shutters and lifts; **`5–8 s`**
    for retractable bridges like `cmt3`).
  - Use `door(..., button=...)` so symmetric maps (`SYM='rotate'`/`'mirror'`) give each half
    independent door/button targets (standalone `button(..., sym=True)` shares one `target` across
    both halves); pass a single button dict for one switch, or a list of dicts when a door needs
    multiple switches (e.g., a touch switch on one side and a shootable switch above the opposite
    lintel, as in `template/_layout.py`).
  - In Quake 2 (`GAME=q2`), `g_func.c` doubles `func_door` speed in deathmatch (default `100` →
    `200`), so use roughly half the Q1 `speed` (`100–200`) in Q2 DM for the same opening pace
    (`200–400` effective); `door()` also automatically omits Q1's `DOOR_DONT_LINK` (`4`, which is
    `DOOR_CRUSHER` in Q2).
* **When to skip them:** pure Clan Arena (fast rocket-jump/air-control flow where closed shutters
  stall momentum) and ultra-compact minimalist duel arenas (`aerowalk`, `ztndm3`, `dm4`) play
  cleanly without doors — add a door or switch only when it serves a clear LOS-break, audio-cue, or
  risk/reward role, never just to fill an empty doorway.
* **Static checks vs. live playtest:** in MP mode, `check.py` verifies door closed-opening/bounds/open-passage
  clearance, button full-footprint solid backing and touch-stance / shootable-face exposure, and
  target/targetname wiring; both `check.py` and `vprofile.py --check` treat door openings as
  passable in static MP reachability and exempt touch `func_button` (`health=0`) alcoves from
  `BLIND POCKETS`. Live door timing, blocking/crushing, and button-lift rides are not simulated in
  MP mode — verify them in-client.

### Movement smoothing (`clip()`, `PLAYERCLIP`, clipped stairs)

`CLIP` / `PLAYERCLIP` brushes are a quiet staple of classic Quake multiplayer craft — appearing in
**5 of 6 duel classics (`83%`)** and **7 of 14 TDM/FFA classics (`50%`)** to turn stepped flights
into smooth ramps and flush out solid trim, doorway reveals, pillars, and wall protrusions so
high-speed strafejumping and wall-hugging never snag.

* **What to clip:**
  - *Stairs (`stairs(..., clip=True)`):* overlays an invisible player-clip ramp flush across the
    step noses (`z_from + 16` → `z_to`, strictly inside the stair footprint so bottom landings stay
    untouched). Players glide up and down as on a smooth slope while the visible steps — and
    rocket/grenade bounce against them — stay intact. Uses a 16u 45° entry bevel from step 0 to
    step 1's nose so players step cleanly onto the bottom tread without hitting Quake's 18u
    `STEPSIZE` limit; requires `run >= 24` and `flank=None` (open-flank stairs need per-step side
    walkability rather than an axial clip edge; off-grid runs such as `run=24` on `C=16` emit exact
    step brushes outside the 16u column grid with matching grid stand-ins for `check.py`).
  - *Solid wall protrusions, buttresses, pillars & recesses (`clip()`):* place a 45° triangular
    clip bevel (`clip([(x0, y0), ...], z0, z1)`) beside protruding solid buttresses
    (`buttress(..., solid=True)`) or square pillar corners on active strafe lanes (see `wing` in
    `template/_layout.py`), and box shims (`clip((x0, y0, x1, y1), z0, z1)`) to flush out narrow
    wall recesses, doorway reveals, or decorative `fill(..., 'ledge')` trim.
  - *Unintentional high shelves:* extend trim/ledge clips all the way to the ceiling (`z1 = ceil`)
    so rocket-jumping players cannot unexpectedly snag or perch on a 16u cornice lip.
* **What not to clip:**
  - *Already non-solid decorative primitives:* `arch_door(..., trim=True)`, `wall_ribs()`
    (`'ribbed'` / `'fortress'` wall grammars), `panel()`, and `tele_gate()` / `tele_recess()` /
    `tele_pair()` outer frames already compile to `func_detail_illusionary` (Q1) or
    `CONTENTS_MIST | CONTENTS_DETAIL` (Q2) — they have zero player collision and never need clip
    shims.
  - *Cover, sightlines & intentional trick ledges:* `CLIP` / `PLAYERCLIP` blocks **players only**
    — rockets, nails, hitscan, light, and visibility pass straight through. Never use `clip()` as
    invisible cover, and don't clip away intentional jump spots or skill perches.
* **Q1 vs. Q2, headroom & check behavior:**
  - `clip()` emits `'clip'` brushes into `worldspawn` in Q1 (solid in hulls 1 & 2, absent from
    hull 0 — zero visible faces, zero vis splits, zero lightmaps; `qbsp` allocates a harmless
    placeholder miptex when `clip` is not in the WAD, filtered by `build.sh`) and
    `map_tex('bk_clip')` into `worldspawn` in Q2 (inheriting on-disk `PLAYERCLIP` + `NODRAW`
    `.wal_json` when present, or emitting explicit `CONTENTS_PLAYERCLIP | CONTENTS_DETAIL`
    (`134283264`) and `SURF_NODRAW` (`128`) so it still works when a custom Q2 `TEXSET` omits
    `bk_clip.wal_json`, with the resulting harmless `qbsp` missing-texture warning filtered by
    `build.sh`). Both Q1 and Q2 `template/build.sh` runs pass `-verbose` to `qbsp` and **fail
    loudly** (`exit 1`; opt out only for debugging with `ALLOW_DROPPED_FACES=1`) whenever
    solid/visible faces are dropped (`sides not found` — live HOM voids); in Q2 builds with
    `PLAYERCLIP` brushes, `build.sh` classifies every logged `-verbose` portal against the
    compiled BSP38 tree so harmless `PLAYERCLIP`-only `MarkVisibleSides` noise is suppressed
    while real dropped solid/visible faces still fail with their exact coordinates.
  - A clipped stair rises up to `16u` higher than the back of each underlying tread — ensure
    ceilings stay `> 56u` above the slope (`vprofile.py --check` is authoritative near the `56u`
    limit, since `check.py`'s coarse 16u low-edge ramp grid overstates headroom by up to one
    cell's rise — `~8u` at `run=32`, `~10.7u` at `run=24`). Keep spawns and pickups clear of
    `clip()` volumes (in Q1, `droptofloor` runs in hull 1 — items that *start inside* `clip` are
    deleted as `allsolid`, while items placed above a clip drop onto the clip plane and float
    visibly above the underlying tread; in Q2, `droptofloor` uses `MASK_SOLID`, but players still
    cannot walk through `PLAYERCLIP` to collect an item).
  - `check.py` subtracts `clips` (`>= 8u` cell overlap, plus sloped clip ramps) on its player
    reachability graph and player-hull `check_mechanics()` checks (teleporter stance/runway/drop-in,
    `tele_pit` opening headroom, touch-button stance, and `func_plat` rider headroom) while keeping
    `AIR`, `solid_at()`, and structural backing/enclosure visual-only (so `clip()` never falsely
    blocks sightlines or shootable buttons, and never satisfies solid wall backing). `vprofile.py --check` tests exact compiled
    player-hull collision (Q1 hull 1 / Q2 `MASK_PLAYERSOLID`), and `texcheck.py` skips `'clip'`
    tool faces with zero spurious texture or dark-floor warnings.

### Water and lava (rare and purposeful)

Water and lava should stay **rare and purposeful** — reach for them when they strengthen a clear
spatial, acoustic, or visual idea, not as a new box to tick in every map.

* **Gameplay water** (most natural in CTF, TDM, and larger arenas — **7 of 10** classic Threewave
  CTF maps in [`gallery/profiles/ctf_refs.json`](gallery/profiles/ctf_refs.json), including `ctf1`,
  `ctf5`, and `ctf2m1`, use swimmable water):
  - *Sunken flank and escape tunnels*: visually isolated bypasses that trade slower swim speed
    (`~220 u/s`) and limited underwater combat for stealthy approach or carrier escape.
  - *Vertical swim-up shafts*: an alternative vertical climb without a mechanical lift — make the
    shaft at least `64×64` for clean 32×32 hull passage and keep the waterline within `≤ 16u` (at
    most `24u`) of the exit lip so players waterjump out reliably (QW waterjump caps out near
    `~28u`, while `check.py` and `vprofile.py --check` allow up to `32u` on the 16u grid when
    modeling swim-out edges so properly lipped pools won't flag as traps).
  - *Drop-in cushions and splash cues*: a deep pool beneath a high drop lets players bail safely
    while broadcasting a loud splash that tips off nearby defenders — the same sound/stealth
    trade-off as a lift or teleporter.
  - *Underwater risk-reward*: tucking Mega Health, armour, or ammo underwater adds a deliberate
    vulnerability window; keep spawns on dry ground (`pick_spawns*.py` skips water and hazardous
    liquids automatically, and `check.py` flags submerged spawns).
* **Decorative and hazard lava**:
  - *Recessed channels, moats, and grates*: keep decorative lava clearly below walkable decks with
    crisp kerbs, low parapets, or solid grated walkways (`fill(..., 'bridge')` over the basin) so
    players never snag or accidentally step in during strafe fights.
  - *Visual spectacle off the main lanes*: lava falls or glowing troughs behind arches, bars, or
    recessed wall bays anchor a room's silhouette and colour contrast without turning primary paths
    into instant-death traps.
  - *Readable drop hazards*: when lava is an intentional hazard (such as under a central bridge or
    powerup island like Crucible), make the edge unmistakable on sight and avoid blind landings over
    it. Both `check.py` and `vprofile.py` exclude `*lava*`/`*slime*` basins from walkable floor, so
    recessed lava pits won't trigger false trap warnings.

### Design for height

**What the surveys found.** After nine maps the group felt the layouts lacked vertical complexity.
`vprofile.py` measured all nine against **two classic QuakeWorld reference pools** from their
collision hulls alone:
* **Five compact / duel classics** (`aerowalk`, `ztndm3`, `dapak12`, `naked3`, `naked4`;
  `gallery/profiles/profiles.json`) — 1on1 / small-team maps (`travel_median` 776–1,113).
* **Ten larger QuakeWorld classics** (`gallery/profiles/large_refs.json`) — six well-regarded
  custom multi-player maps (`skull`, `bravado`, `spinev2`, `ultrav`, `schloss`, `cmt4`;
  `travel_median` 938–1,740) plus four canonical 4v4 TDM classics (`dm3`, `e2m2tdm`, `cmt3`,
  `e1m2`; `travel_median` 1,983–2,306). (`dm2` is omitted from the automated `vprofile` ranges
  because significant floor remains button- and rocket-jump-gated in the walk+lift+swim model.)

The full per-map tables are in [`gallery/GALLERY.md`](gallery/GALLERY.md).

| measure | 5 compact classics | 10 larger classics | our first nine maps |
|---|---|---|---|
| route height change per 1000 units, item to item | **252–552** | **113–253** *(6 customs: 113–253)* | 61–229 |
| item pairs whose route changes level | 0.89–0.96 | 0.75–0.98 *(8 of 10 ≥ 0.89)* | 0.65–0.95 |
| effective levels (64-unit bands) | 3.9–5.2 | **4.3–8.8** *(6 customs: 4.3–7.9)* | 2.0–4.1 |
| share of floor on the biggest level | 0.28–0.41 | **0.22–0.44** | 0.43–0.78 |
| stacked share (two floors ≥ 64 apart) | 0.19–0.21 | 0.07–0.25 | 0.00–0.32 |
| floor that can see floor ≥ 64 below it | 0.47–0.63 | 0.24–0.66 | 0.23–0.55 |
| of what you see, share ≥ 64 above or below | 0.32–0.42 | 0.16–0.50 | 0.17–0.42 |
| wall area that is not axis-aligned | 0.03–0.22 | 0.03–0.30 | 0 |
| teleporters | 2–5 | 2–7 | 0–2 |

**What holds at every scale — and what changes on larger maps:**
* **No classic puts half its floor on one flat slab:** `dominant_level` stays at **0.22–0.44**
  across all 15 QW references (0.22–0.44 on the 10 larger classics, with 9 of 10 at 0.22–0.38), while `eff_levels` climbs to
  **4.3–8.8** on larger maps rather than expanding one flat floor.
* **Every QW reference uses angled walls (`0.03–0.30`) and active teleporters (`2–7`)**, keeping
  large footprints tight (`skull`: 2,050k floor at `travel_median` 938).
* **Route height per 1,000u drops naturally with scale:** nine of ten larger classics sit at
  **113–216** (only `cmt4` reaches `253`), while `route_level_pairs` stays **0.89–0.98** on 8/10.
  Don't force duel-scale `>= 250` onto a large map.
* **Stacked is not vertical.** Strata has the highest stacking (0.32) yet the flattest play
  (route height 61, dominant level 0.56): two slabs with few links. Conversely, `bravado` and
  `spinev2` feel strongly vertical at `stacked_share = 0.07` through open terraces and sightlines
  (`bravado`: overlook 0.66), while `ultrav` and `e2m2tdm` trade wide overlooks (0.24–0.27) for
  tighter compartmentalized fights.

**Targets & reference variance.** `build.sh` runs `vprofile.py --check --targets --ref "$VPROFILE_REF"`
(`VPROFILE=0` skips it), defaulting `VPROFILE_REF` to `REF` in `_core.py` or `auto` (QW: `duel` at
`travel_median <= 1160`, else `large`; Q2: `q2dm` when `travel_median > 1400` or on multi-player
layouts with `floor_area_k >= 1700k` & `spawns >= 10` [or `>= 2000k` & `spawns >= 9`], else `q2duel`
from `gallery/profiles/q2_refs.json`). Pin via `REF` in `_core.py` or `VPROFILE_REF=...` when a compact
CTF/CA or medium Q2 TDM map wants another pool.

Each `--targets` row is a **small-sample min–max** (5 QW duel, 10 QW large, 9 Q2 duel, 3 Q2 DM),
plus the **advisory** `footprint_fill` / `headroom_*` lines (`info` only, never pass/fail). Treat
them as **diagnostics, never release gates or a 9/9 checklist** — never add token teleporters or
move good items just to clear a `LOW`/`HIGH` label (and remember CA plays without item incentives):
* **QW duel (5):** `dapak12` sets the low/worse edge on 5/9 bands (leaning on 5 teleporters);
  `stacked_share` clusters at `0.19–0.21` (so `0.18` prints `LOW`); `ztndm3` is nearly orthogonal
  (`angled_walls 0.03`); `naked3` spikes to `route_vert_per_1000 552`.
* **QW large (10) & CTF:** wide spreads (`stacked_share 0.07–0.25`, `overlook_share 0.24–0.66`,
  `angled_walls 0.03–0.30`); 3 of 4 playable Threewave classics (`ctf1`, `ctf5`, `ctf2m3`) miss
  `large_refs` on 1–2 rows (`ctf5`/`ctf2m3` `dominant_level 0.51`; `ctf1` `angled_walls 0.0`,
  `teleporters 1`).
* **Quake 2 (`q2_refs.json`):** `q2duel` spans unstacked `q2duel4` (`stacked_share 0.0`) to
  `q2duel8` (`eff_levels 5.69`) and accepts all three `q2dm` maps. In `q2dm`, **`q2dm3` is a weak
  anchor** (`travel_p90/median 3.91`, only 5 key items placed, yet sets the low/worse edge on 6/10
  bands) — compare 4v4 TDM layouts against `q2dm1` and `q2rdm2` directly.

**Use that freedom deliberately.** When a concept intentionally leans high or low on 1–2 metrics
(e.g., low stacking on a terraced hillside, tighter overlooks in a close-quarters fortress, or
near-orthogonal masonry), **state what the trade-off buys in play** rather than contorting
geometry to erase a label. Give high ground a local spatial counter (short break of LOS, sheltered
underpass, second approach, or drop interception).

**Techniques the classics use** *(mix to fit the concept)*:
1. **Stagger key items across levels**, with two ways up to each (one fast/exposed, one covered).
2. **Many medium levels (48–128u steps)** — terraces, sunken basins, raised decks — not two slabs.
3. **Vertical sightlines where the space wants them** (open-fronted galleries, floor wells, low
   walls) or tighter compartments for ambush pacing.
4. **Links inside spaces, not just between them:** ramps, suspended `diag_ramp(..., thick=16)`
   runs, broad stairs, one-way drops, jump-ups (≤ 44 standing), and pads.
5. **Teleporters** (2–5 compact, 2–7 large, 0–12 CTF) mixing one-way vertical escapes and two-way
   `tele_pair()` links (each pair counts as 2 `trigger_teleport` entities).
6. **Non-box geometry** where architecture wants it: chamfers, diagonal walls/ramps, curved walls,
   `rotunda` chambers, circular columns, arches, sloped/gabled/vaulted ceilings, trusses, buttresses.

**Section first.** Sketch in section before the plan, and check every blockout with `section.py`
and `iso.py` (see `gallery/profiles/` for Strata's two-slab section). If every section reads like a
layer cake, routes will run along the layers.

### Item economy and relative placement

For duel, TDM, and FFA, design a resource circuit, not a scatter of pickups. Mark RL, LG,
each armor, MH and powerups in plan **and section** before small supplies. Give
each a role: premium control, an alternate strong weapon, lower-tier recovery,
an exposed commitment, or an interceptable timing route. CA's mod may suppress
items, so resource incentives cannot repair its physical circulation.

**Respawn timing and cycling geometry.** Every major item sits on a real QuakeWorld clock —
**20 s** for armor (`RA`, `YA`, `GA`) and ordinary health (`H15`, `H25`), ammo **30 s** in
`dmm1` and **15 s** in `dmm3`, **30 s** for weapons in `dmm1` (standard QW KTX `/1on1` runs
`dmm3` weapon-stay, so guns remain on the floor), **floating 20 s after decay back to 100 HP** for
Megahealth (`MH`), and **60 s** for Quad & Biosuit / **300 s** for Pent & Ring. Judge spacing in **transit
seconds** (`model_cost / 320` walking; typical QW bunnyhop at `~450–500 u/s` runs ~1.4–1.6× faster
on flat runs) against those timers, not abstract units:
* **Five duel classics (`aerowalk`, `ztndm3`, `dapak12`/`ztndm6`, `naked3`, `naked4`):** full
  `itemprofile.py --rj` timing matrices in [`gallery/items/README.md`](gallery/items/README.md)
  show one-way major-to-major legs at **`~1.2–6.4 s` best w/ RJ** (`~1.2–6.5 s` walk-only on
  walk-connected legs; `~0.8–4.3 s` bhop), **2-item `RA↔YA` round-trips at `~6.3–9.5 s` best
  w/ RJ** (`5.6 s` via `naked4` `YA2`; `8.2–9.9 s` walk-only on `dapak12` and `ztndm3`), and
  **3-item `RA↔YA↔MH` cycles at `~8.6–12.0 s` best w/ RJ** (1–2 RJ hops in the model, default
  40 HP per RJ, on all five maps; `10.5 s` walk-only on `ztndm3`, the only map with a
  walk-connected 3-item loop in the model).
* **Use drop-versus-climb asymmetry — not extreme distance — to make cycles contestable.** At
  `~8.6–12.0 s` for a 3-item sweep against a `20 s` armor clock, raw transit time alone still
  leaves `~8–11 s` of slack: an uncontested player *can* sweep all three majors on these classics.
  What keeps control contestable is route asymmetry and climb cost: on `ztndm3` (`RA→YA` `3.5 s`
  vs. `YA→RA` `6.5 s` walk / `4.2 s` w/ 1 RJ) and `dapak12` (`1.8 s` vs. `6.4 s` walk / `4.5 s`
  w/ 1 RJ), dropping from RA to YA is fast while climbing back is slow or spends a rocket jump
  (`aerowalk`, `naked3`, `naked4` all require 1–2 RJs or tight gap jumps to return in the model,
  at the default 40 HP per RJ).
  Design contest points on those return climbs alongside MH's floating decay clock, rather than
  relying on transit distance alone to break a lockout.
* **Match the timing game to the mode.** **Duel** (KTX `/1on1`, `dmm3` weapon-stay on) revolves
  around the 20 s RA/YA clock, floating MH overstack, and positional control of RL/LG rooms plus
  15 s ammo and spawns — not a 30 s weapon respawn timer (the five duel classics all carry 2 RLs +
  1 LG + 3–4 armors). **4v4 TDM** (`dmm1`, weapon-stay off) hinges on scarce 30 s guns (1 RL +
  1 LG on `dm3`/`cmt3`/`e2m2tdm`), 60 s/300 s powerups, and deep recovery pockets. **FFA** needs
  tighter overlapping recovery and mid-tier weapon loops so spawning players stay active without
  letting one room snowball.

**Read clusters, not just pairs.** RL near RA can be intentional; adding the
only LG to the same easily controlled fight can remove the other team's strong
weapon option. Check the routes from each armor and MH to **both** strong guns,
the cost of visiting RL/LG/resource trios, drop-versus-climb asymmetry, and what
one position can actually see. Straight-line separation alone is not control.
Two RLs mean moving LG away from one can create a new cluster around the other.
Nearby GA can intentionally support a recovery weapon without duplicating a
premium RA/YA bundle; that tradeoff still needs actual games.

**Counts and quantities are different from frequency — and larger does not mean more RLs.**
The five compact classics carry 3–4 armors, two RLs and one LG, and the six larger custom classics
mostly follow that pattern (`skull`, `bravado`, `spinev2`, `cmt4`, `schloss`: 2–3 RLs, 0–1 LG,
2–3 armors, 1–2 MHs; `ultrav` drops RA/MH for 3 RLs, 2×YA, GA, Quad). By contrast, canonical 4v4
TDM maps (`dm3`, `cmt3`, `e2m2tdm`, `e1m2`) deliberately hold **only 1 RL and 1 LG** (0 LG on
`e1m2`) and **2–3 armors**, creating contested team control over scarce strong guns while putting
extra supply into **1–3 MHs, powerups (Quad, Pent, Ring), and deeper mid-tier recovery caches**
(145–600 ordinary HP, 100–375 nails/shells). Count small/big ammo separately. MH, ordinary health,
armor absorption, weapon pickup ammo, backpacks, and configured respawn rules are not
interchangeable — never multiply a duel map's inventory by floor area or player count.

**What holds across all reference sizes for trio control:** on every map with supported RL + LG +
RA/MH trios across both the compact survey (`aerowalk`, `ztndm3`, `dapak12`, `naked4` MH) and the
larger survey (`spinev2`, `skull`, `ultrav`, `dm3`, `cmt3`, `e2m2tdm`), `itemprofile.py` measures
**0 / 256 common-eye samples** — no single sampled standing position can lock down both strong
weapons plus RA or Megahealth (even on `RL + LG + YA`, only tiny slivers exist: `7 / 256` on
`ztndm3` and `4 / 256` on `naked4`). (On maps like `cmt4`, `schloss`, `bravado`, and `e1m2`, one
or more endpoints are unresolved in the walk+jump+lift model and stay reported as unknown rather than 0.)

**Powerups beyond Quad: Pent, Ring, and Biosuit (TDM, FFA, and CTF).** Do not default every
multiplayer map to Quad alone. Across the ten larger QW classics in
[`gallery/items/README.md`](gallery/items/README.md), **Quad appears on `8/10` (`80%`)**, **Pentagram
on `4/10` (`40%`)**, and **Ring of Shadows on `3/10` (`30%`)** (`dm3`, `cmt3`, and `schloss` run
all three; `cmt4` pairs Quad + Pent; `e2m2tdm`, `e1m2`, `bravado`, and `ultrav` run Quad alone;
`skull` and `spinev2` carry none) — adding the four non-duel id1 DM maps (`dm4` sits in the duel
set; `dm1` none, `dm2` Quad, `dm5` Pent, `dm6` Ring from a local BSP entity audit; BSPs not
redistributed) gives **Quad `9/14` (`64%`)**, **Pent `5/14` (`36%`)**, and **Ring `4/14` (`29%`)**.
Across the ten Threewave CTF classics in
[`gallery/profiles/ctf_refs.json`](gallery/profiles/ctf_refs.json), **Quad appears on `9/10`
(`90%`)**, **Pent on `2/10` (`20%`: `ctf3`, `ctf2m1`)**, and **Ring on `2/10` (`20%`: `ctf3`,
`ctf4`)**, plus **Biosuit on `1/10` (`10%`: `ctf4` with `2×` `item_artifact_envirosuit`, from a
local BSP entity audit of the same ten maps since `ctf_refs.json` tracks Quad/Pent/Ring only; BSPs
not redistributed)**. All four Q1 powerups (`item_artifact_super_damage` `QUAD`,
`item_artifact_invulnerability` `PENT`, `item_artifact_invisibility` `RING`,
`item_artifact_envirosuit` `SUIT`) last **30 s** and work out of the box in `template/_itemh.py`,
`_out.py`, `plan.py`, and `check.py` (`itemprofile.py` and `ctfprofile.py` track `QUAD`, `PENT`,
and `RING` in their item summaries):
* **Quad (`60 s`) + Pent (`300 s`) — classic 4v4 TDM and large CTF/FFA macro tension:** pairing
  Quad with Pentagram turns a single 60 s room fight into a multi-timer macro game. Because each
  respawn clock starts at pickup (`items.qc`), Pent's 300 s cycle drifts independently of Quad's
  60 s clock as a rarer high-impact macro event, periodically overlapping and forcing teams to
  split attention or contest two separate objectives; Pent also gives a trailing team a decisive
  counter to break an entrenched RA/RL hold or contest an enemy Quad, while still taking knockback
  (juggling, corner pins, water/lava knocks) and armor wear. Note that in QuakeWorld, Pent deflects
  incoming telefrags (`QW/progs/triggers.qc`: the incoming player dies, and only Pent-vs-Pent kills
  both; NetQuake id1 progs just block the telefrag), so avoid funneling key rotations through a
  single teleporter exit that a Pent holder can camp uncontested. Because Quad + Pent on one holder
  removes Quad's self-splash risk and snowballs fights, **separate Quad and Pent cleanly** — place
  them in distinct wings, elevation tiers, or approach types (never the same room, shared
  sightline, or quick one-hop chain).
* **Ring of Shadows (`300 s`) — contested flank or mid-connector play:** works well in 4v4 TDM,
  larger FFA (`dm3`, `cmt3`, `schloss`), and CTF (`ctf3`, `ctf4`) when tucked into a **contested
  flank, mid connector, or risky dip** away from the Quad–Pent axis. Ring reduces the holder to
  floating eyes for 30 s (still leaking ambient hum, weapon fire, pickup audio, and water
  splashes), rewarding flank ambushes and base infiltration without overshadowing Quad/Pent. Sharing
  Pent's 300 s respawn period makes it a distinct third long-timer contest point when separated from
  both.
* **Biosuit (`60 s`) — water- and slime-heavy CTF/TDM routes only:** grants 30 s of underwater
  breathing, slime immunity, and reduced lava tick rate (`client.qc`). Include Biosuit only when the
  map offers a genuine submerged or hazard payoff — a deep underwater flank tunnel, a slime-trench
  shortcut or supply cache, or a submerged powerup/flag approach — never as filler on a dry arena.
* **Respawn, separation, and mode rules:**
  - **Give every powerup a readable commitment and spawn buffer:** place powerups on exposed
    platforms, water dips, or multi-entry junctions rather than safe one-exit closets, and keep
    spawns out of immediate grab range or direct LOS of Quad, Pent, and Ring.
  - **CTF neutrality:** keep single powerups (`sym=False`) in **neutral, contested midfield** (or
    use mirrored outer flank sets like `ctf4`'s two Rings and four Quads) — never safely inside a
    base or flag room, and avoid putting Quad and Pent on the same mid lane where one push scoops
    both.
  - **Duel & CA caveats:** KTX `/1on1` strips powerups and Clan Arena ignores items, so on
    dual-purpose duel/FFA/TDM maps keep any Quad (or optional Pent/Ring) off the core duel loop
    (see *Duel layout, control & spawn design* below) and never build a dead-end room whose sole
    purpose is a powerup.
  - **Quake 2 (`GAME=q2`):** uses `item_quad` (`QUAD`, 60 s), `item_invulnerability` (`INVULN`,
    300 s), `item_enviro` (`ENVIRO`, 60 s), `item_breather` (`BREATHER`, 60 s), `item_silencer`
    (`SILENCER`, 60 s), plus `item_power_screen` / `item_power_shield` (60 s); see
    [`qmap/ITEMS.md`](qmap/ITEMS.md).

**Minor-item spatial craft: corners, dead ends, health/ammo mix, and transit lanes.** In our group's TDM demos,
spawn and mid-tier weapons (SG, SSG, SNG) account for ~36% of kills and combat distance shrinks
~80–100 units compared to CA (195–216u vs 291u) as teams fight over item pockets and recovery
routes. Use small health (`H15`/`H25`) and ammo with spatial intent rather than uniform scatter:
* **Mix 15-HP (`H15`) and 25-HP (`H25`) packs — don't default to 25-HP everywhere.** Because
  bare `item('item_health', x, y, z)` defaults to `flags=0` (`25 HP`), it is easy to stamp out
  25-HP packs everywhere, which collapses every health pickup to one sound and bloats total HP
  (`2×H25` forces 50 HP per alcove). Pass `flags=1` (`item('item_health', x, y, z, flags=1)`) for
  15-HP rotten packs (`items/r_item1.wav`) alongside 25-HP medkits (`flags=0`, `items/health1.wav`)
  and Megahealth (`flags=2`, `items/r_item2.wav`):
  - **Classic prevalence:** **5 of 6 duel classics** (`ztndm3` `9/4`, `dapak12` `7/2`, `dm4` `5/4`,
    `naked4` `4/6`, `naked3` `3/7`; only `aerowalk` is `0/8`) use `H15` — **28 `H15` vs. 31 `H25`
    (47.5% `H15`)** — and **8 of 10 larger QW classics** in
    [`gallery/items/README.md`](gallery/items/README.md) (`47 H15` vs. `80 H25`, 37.0% `H15`), plus
    all 6 id1 `dm1`–`dm6` maps (`24 H15` vs. `31 H25`, 43.6% `H15`), mix both, while the ten
    Threewave CTF classics in [`gallery/profiles/ctf_refs.json`](gallery/profiles/ctf_refs.json)
    lean mostly `H25` (2/10 — `ctf1` `6/14`, `ctf2m1` `12/18`; `18 H15` vs. `190 H25` from a local
    BSP entity audit, BSPs not redistributed).
  - **Granular HP budgets + distinct audio:** pairing `2×H15` (30 HP), `H15 + H25` (40 HP), or
    `3×H15` (45 HP) hallway runs lets a map stock 7–10 rewarding pockets while keeping total
    ordinary HP tight (`155–235` HP across the six duel classics; `105–310` HP across eight of the
    ten larger classics in `gallery/items/README.md`, from `ultrav` to `e2m2tdm`, with only `e1m2`
    at `480` and `cmt4` at `600` higher), and separating `H15` and `H25` by wing gives duelists
    distinct audio reads (`itemprofile.py` prints the exact `NxH15 + MxH25` split next to `regular
    health`).
  - **Quake 2 (`GAME=q2`):** health variants are distinct classnames rather than spawnflags —
    mix `item_health` (10 HP, `95/148` ≈ 64%), `item_health_small` (2 HP stimpack, `32/148` ≈ 22%),
    and `item_health_large` (25 HP, `21/148` ≈ 14%) instead of defaulting to `item_health_large`
    everywhere (counts from an entity audit of stock `q2dm1`–`q2dm8` in retail `baseq2/pak1.pak`;
    BSPs not redistributed).
* **Mix big (`flags=1`) and small (`flags=0`) Q1 ammo crates — don't default to small boxes everywhere.**
  Bare `item('item_rockets', ...)` / `item_cells` / `item_spikes` / `item_shells` defaults to
  `flags=0` (small box: `5` rockets / `6` cells / `25` nails / `20` shells; plan labels
  `r`/`c`/`n`/`s`). Pass `flags=1` (`WEAPON_BIG2`) for a big crate (`10` rockets / `12` cells /
  `50` nails / `40` shells; plan labels `r10`/`c12`/`n50`/`s40`):
  - **Classic prevalence:** **5 of 6 duel classics** (`ztndm3` `7/13`, `dapak12` `9/15`, `naked3`
    `7/14`, `naked4` `4/19`, `dm4` `5/15`; only `aerowalk` `0/12` is all-small) use big crates —
    **32 of 88 crates (36.4% big; `27/73` = 37.0% across the five in `gallery/items/README.md`)**,
    including `45.5%` (`10/22`) of cell crates and `30.8%` (`8/26`) of rocket crates. **8 of 10
    larger QW classics** in [`gallery/items/README.md`](gallery/items/README.md) (`46/173`, **26.6%
    big**; only `bravado` and `cmt4` use all-small), all **6 of 6** id1 `dm1`–`dm6` maps (`27/72`,
    **37.5% big**; `dm3`/`dm4` also appear in the sets above), and **5 of 10** Threewave CTF classics in
    [`gallery/profiles/ctf_refs.json`](gallery/profiles/ctf_refs.json) (`ctf1`, `ctf2`, `ctf5`,
    `ctf2m1`, `ctf2m4`; `61/291`, **21.0% big** from a local BSP entity audit; BSPs not
    redistributed) mix both sizes.
  - **Spatial & tactical trade-offs:** both crate sizes share the same `32×32×56` bounding box and
    the same `weapons/lock4.wav` pickup sound — unlike `H15` vs. `H25`, size is readable by sight
    (`items.qc` uses `b_*1.bsp` models for big crates vs. `b_*0.bsp` for small ones) rather than by
    audio. Compared with placing two small boxes side by side, a single big crate packs `10`
    rockets or `12` cells into one `32×32` spot with a single pickup cue — cleaner in
    tight alcoves and higher-stakes at a contested resupply point (like `ztndm3`'s two `c12` crates
    or `dapak12`'s three `r10` crates) — whereas two spaced small boxes split resupply along a
    transit route. `itemprofile.py` prints per-ammo `(Nsm+Mbig)` crate splits beside `standard loose
    ammo` and records `supply.loose_ammo_boxes` in JSON.
  - **Reference target:** aim for roughly **20–40% big crates overall** (the classic sets average
    `21–38%`, though individual maps range widely from `0%` to `60%` — e.g., `dapak12` at `9/15`
    and `e2m2tdm` at `8/15`); cells are the type most often big in duel, id1, and CTF (`34–62%`),
    whereas in the larger classics big crates are spread evenly across rockets, nails, and shells
    (`~29%` each vs. `18%` cells). An all-small layout (`aerowalk`, `bravado`, `cmt4`) remains a
    legitimate choice when you deliberately want supply spread across smaller steps.
  - **Quake 2 (`GAME=q2`):** ammo boxes are single-size (`ammo_shells` 10, `ammo_bullets` 50,
    `ammo_cells` 50, `ammo_grenades` 5, `ammo_rockets` 5, `ammo_slugs` 10) and `item()` rejects
    non-zero `flags` in Q2 mode.
* **Quake 2 armor shards (`item_armor_shard`) and secondary DM pickups (`item_adrenaline`,
  `item_power_shield`, `item_pack`, `weapon_bfg`):** across stock `q2dm1`–`q2dm8`,
  `item_armor_shard` appears on **7 of 8 (`88%`)** maps (and on **10 of 11** maps in
  `gallery/profiles/q2_duel_refs.json` — every map except `q2duel1`, e.g., `q2duel2` `9`,
  `q2duel3` `4`, `q2duel4` `11`, `q2duel5` `4`, `q2duel6` `15`, `q2dm1` `15`, `q2rdm2` `8`),
  while across stock `q2dm1`–`q2dm8` `weapon_bfg` appears on **4 of 8**, `item_pack` on **3 of 8**,
  `item_adrenaline` on **1 of 8** (`q2dm5`), and `item_power_shield` on **1 of 8** (`q2dm8`):
  - **Armor shards (`item_armor_shard`, +2 AP, 20 s respawn):** Q2's closest spatial analogue to
    Q1 `H15` trails, except shards **overstack past armor caps** (`g_items.c:589-594`, `:1100` —
    even an unarmored player picks up 2 AP of Jacket-tier armor, and a player holding BA/CA/JA
    stacks +2 AP on top with no hard cap). Place shards in **readable runs or pockets of 3–6**
    spaced `48–64u` along secondary connectors, ledge edges, stair landings, or flank alcoves
    (`template/_items.py` demos a 4-shard `+8 AP` trail in its Q2 branch) — never scatter isolated
    single shards in open fight rooms, and keep total shard counts modest (`4–12` in duel/small
    FFA, `8–16` in larger TDM/FFA) so shard runs reward smart rotations without replacing full
    armor timing.
  - **Adrenaline (`item_adrenaline`, 60 s respawn):** in deathmatch, refills health to
    `max_health` (`100 HP`) without raising the cap (`g_items.c:186-198` only increments
    `max_health` by `+1` when `deathmatch` is off). Place at most **1** per duel/FFA map
    in an off-loop commitment pocket, elevated ledge, or side drop where a surviving player must
    route off the main armor cycle to claim it (seen in `q2duel2`, `q2duel4`, `q2duel5`, `q2duel8`,
    `koldduel1`, and `q2dm5`).
  - **Power Shield (`item_power_shield`, 60 s respawn):** toggleable energy shield absorbing 66%
    of incoming damage at the cost of `ammo_cells` (`g_items.c:1136-1145`), creating strong
    cross-resource tension with the Hyperblaster and BFG. Best reserved for **FFA, TDM, and CTF**
    (placed away from large cell caches so holding it requires managing cell economy) rather than
    tight 1v1 duel loops.
  - **Ammo Pack (`item_pack`, 180 s respawn) & Bandolier (`item_bandolier`, 60 s):** `item_pack`
    raises all ammo caps and grants one box of every ammo type (`g_items.c:246-315`) on a long
    3-minute timer — useful as a single secondary contest point in a quiet wing on FFA/TDM maps
    (and occasionally duel, e.g., `q2duel2`).
  - **BFG10K (`weapon_bfg`, 30 s respawn, 50 cells/shot):** massive-area power weapon (`200 dmg`
    DM blast, `256u` in-flight laser radius in `g_weapon.c:770`, `1,000u` final explosion radius,
    `400 u/s` projectile). Omit from duel; in FFA, 4v4 TDM, or large CTF (`q2ctf1`, `q2ctf4`),
    place at most **1** on an exposed or risky commitment spot separated from major cell clusters.
* **Give dead ends and quiet corners a real commitment reward.** Tucking a paired health/ammo
  cache (`2×H15`, `H15 + H25`, `H15`/`H25 + rockets/cells`, `2×H25`, or `GA`) into a side alcove
  turns an otherwise dead corner into a meaningful risk-reward dip (and both `check.py` and
  `vprofile.py --check` already exempt item-holding alcoves from `BLIND POCKET` warnings). Do not
  answer every quiet corner with another premium item or bundle every useful resource in one safe spot.
* **Pace bare transit stretches without cluttering fight arenas.** Across the five duel classics
  (single-linkage 3D clustering at `≤ 128u` on pickup centers), **103 of 123 (~84%)** minor
  pickups live in **7–10 multi-item pockets per map** (2–5 items each, like `aerowalk`'s
  `2×H25`/`2×cells`/`2×rockets` alcoves or `ztndm3`'s `3×H15` corridor run), with only `2–7`
  single boxes per map (`10–15` total minor clusters) pacing longer empty hallways. Keep open
  duel/combat floors clean so players don't accidentally burn health or clip into unwanted pickups
  mid-fight; place trail pickups along connectors where they break visual emptiness and create
  clear audio cues.
* **Split local weapon ammo from rotation reserves.** Some ammo belongs beside its gun; some
  belongs along alternate routes paired with modest health so an out-of-control player or carrier
  has a real recovery loop away from RL/RA hot zones.

Use `qmap/itemprofile.py map.bsp --json items.json --png-dir figures` (add `--rj` to resolve
gap/RJ-gated perches and measure rocket-jump shortcut deltas) for inventories, directed matrices,
estimated walk seconds (`est_walk_s = model_cost / 320`), major-resource transit & `1,000u`
sound-range summaries, and diagnostic trios. `--inventory-only` is fast; `--move LG1=x,y,floor`
compares a hypothetical placement without editing a BSP. See [`qmap/ITEMS.md`](qmap/ITEMS.md) and
the evidence in [`gallery/items/README.md`](gallery/items/README.md). Unknown routes stay unknown;
a sampled eye ray is not a promise about splash, all vantages, or real movement. No single
distance or diagnostic score establishes good balance.

After an item pass, re-run the full generator/compiled collision checks and
spawn margins, inspect the updated plan/sections, and verify live item settling
where practical (`qmap/itemcheck.py` can check a captured MVDSV edict dump).
Then test actual TDM/FFA pickup pressure and control transitions. Item-route
verticality changes when the key-item set changes: adding GA can lower that
metric without flattening any geometry. Keep the item-set change explicit and
do not move good resources simply to maximize a height statistic.

### Duel layout, control & spawn design

Quake 1 / QuakeWorld 1v1 (KTX `/1on1`, `dmm3` weapon-stay on, powerups off) is a map-control game
governed by **20 s armor clocks (`RA`, `YA`, `GA`)**, a **floating Megahealth clock** (`20 s` after
overstack decays back to `100 HP`), positional control of strong weapons (`2×RL`, `1×LG`) and
`15 s` ammo, acoustic reads inside QuakeWorld's `1,000u` `ATTN_NORM` hearing radius, and crisp
respawn loops. The five duel classics profiled in this repo (`aerowalk`, `ztndm3`, `dapak12`/`ztndm6`,
`naked3`, `naked4`) share tight quantitative signatures — and comparing them against `dm4` (*The Bad
Place*) as a negative control makes the failure modes concrete.

* **Inventory & major-item timing baseline (`itemprofile.py --rj`):** stick close to the five-classic
  duel spec — **1 RA, 1–2 YA, 1–2 GA** (3–4 armors total), **1 MH**, **2 RLs, 1 LG**, mid-tier
  combat guns (`GL`, `SSG`, `SNG`), and `~155–235` ordinary HP mixing `H15` (`flags=1`,
  `items/r_item1.wav`) and `H25` (`flags=0`, `items/health1.wav`) across `7–10` compact minor
  pockets (`gallery/items/README.md`; 5 of 6 duel classics use `H15`, ~48% of duel packs, for
  distinct audio cues and tight HP budgets). Target `0 / 256` common-eye samples on every `RL + LG + RA/MH`
  trio, `~6.3–9.5 s` `RA ↔ YA` and `~8.6–12.0 s` 3-item `RA ↔ YA ↔ MH` cycles with `--rj`, and use
  **drop-versus-climb asymmetry** (fast drops from RA, slower or RJ-taxed climbs back up) so control
  is rewarding when uncontested yet always contestable on the return climb.
* **Compact scale, verticality & clean disengage (`vprofile.py --targets --ref duel` + `combatprofile.py --ref duel`):**
  aim for `travel_median ~775–1,115` (`floor_area_k ~1,081k–1,600k`), `stacked_share ~0.19–0.21`,
  `eff_levels 3.88–5.15`, `overlook_share 0.47–0.63`, `route_vert_per_1000 252–552`, and `2–5`
  teleporters. On `combatprofile.py --ref duel`, keep 90th-percentile 3D sightlines around
  `936–1,236u` (max `1,176–1,585u`), `overlook_net_p95 <= 0.135`, and `disengage_p90_s <= 1.24 s`.
  Notice why `dm4` feels oppressive even at `1,012k` sq u: `combatprofile.py` flags it at
  `disengage_p90_s = 3.19 s` (**EXTREME** vs. `0.89–1.24 s`) and `overlook_net_p95 = 0.153` (**HIGH**).
* **Protect the trailing player's `YA + MH` comeback loop (`duelprofile.py`):** obtainable `YA + MH`
  is what lets an out-of-control player build stack and swing a duel. Across all five classics
  ([`gallery/profiles/duel_refs.json`](gallery/profiles/duel_refs.json)), `YA ↔ MH` cycles in
  **`2.6–7.9 s`** — **`0.30×–1.04×`** the time of `RA ↔ YA` — and on four of five (`aerowalk`,
  `dapak12`, `naked3`, `naked4`), both legs have **0% exposure** to `RA` and `RA`'s dominant local
  overlook (`ztndm3` places MH beneath RA's balcony, so `YA ↔ MH` still runs in `7.9 s` / `8.6 s`
  avoiding RA's stance while making the MH pit dive a deliberate risk). By contrast, `dm4` stacks
  `RA + RL2 + YA` together (`RA ↔ YA` `4.6 s` w/ 1 RJ, `473u` 3D; `RA → RL2` `0.2 s`) while burying
  `MH` in a deep dead-end corridor, ballooning `YA ↔ MH` to **`14.9 s` (`15.5 s` sheltered) —
  `3.23×` slower than `RA ↔ YA`**. Never bury `MH` in a slow one-way wing opposite a tight `RA + YA`
  cluster, and check that neither `YA` nor `MH` sits in `RA`'s direct dominant overlook.
* **Duel spawn rules — 5–7 spawns, tension without helplessness (`pick_spawns.py --mode duel` + `duelprofile.py`):**
  - **Keep the spawn set compact (`5–7` `info_player_deathmatch` spawns):** `naked3` uses `5`,
    `aerowalk`/`dapak12`/`naked4` use `6`, and `ztndm3` uses `7` (`info_player_start` is separate
    and unused for QW deathmatch respawns). Do **not** use `pick_spawns.py`'s default 16-spawn `max`
    mode for duel; run `python3 qmap/pick_spawns.py map.json --mode duel --count 7` (or `--count 6`)
    instead.
  - **Zero (or at most 1) mutual spawn LOS pairs**, spread across zones and elevation tiers. The
    `1,000u` `ATTN_NORM` sound radius is a pacing knob rather than a hard floor: compact classics
    like `ztndm3` (`7/7`) and `naked3` (`5/5`) put every spawn inside `RA`'s `1,000u` ring, whereas
    `aerowalk` (`4/6`), `dapak12` (`3/6`), and `naked4` (`3/6`) leave `2–3` spawns outside `RA`'s
    ring (while `83–100%` remain within `1,000u` of *either* `RA` or `MH`).
  - **Fast, raceable recovery on every spawn (this is what separates the classics from `dm4`):**
    on the five classics, median `RA`/`MH` interception is `1.89–2.33 s` (`time_to_los` median
    `0.0–1.20 s`), and all five include **`1–3` hot spawns** (`dapak12` 1, `ztndm3`/`naked4` 2,
    `aerowalk`/`naked3` 3 — including `0–3` in direct LOS of `RA` or `MH`: `aerowalk` 3, `naked3` 3,
    `naked4` 2) plus `0–2` spawns that lose a contested weapon race under `< 1.5 s` pressure. Yet
    **every single classic spawn reaches a viable combat weapon (`RL`/`LG`/`GL`/`SNG`/`SSG`) in
    `<= 2.0 s` (`0.87–2.01 s` max), a recovery armor (`YA`/`GA`) in `<= 3.4 s` (`1.97–3.43 s` max),
    and weapon + armor in `<= 3.9 s` (`2.06–3.89 s` max)**, with `43–83%` of spawns beating
    `RA`/`MH` in the footrace to their nearest viable weapon. Don't sterilize a map trying to ban
    every hot or RA/MH-visible spawn; instead avoid stranding any spawn far from armor/weapon
    recovery (like `dm4`'s MH spawn at `5.34 s` to nearest armor and `5.76 s` to weapon + armor).
    `pick_spawns.py --mode duel` checks these three classic ceilings (`2.01 s` weapon, `3.43 s`
    armor, `3.89 s` weapon + armor) automatically — or the Q2 duel ceilings (`3.05 s` weapon,
    `4.36 s` CA/JA, `5.05 s` weapon + armor from `gallery/profiles/q2_duel_refs.json`) on Q2
    JSONs — and prints a `WARNING:` line (also recorded in `summary.recovery_warnings` with
    `--json`) whenever the selected set's worst spawn exceeds any of them.
* **Dual-purpose Quad placement (great for FFA/TDM, invisible in duel):** because KTX `/1on1`
  suppresses powerups, including a **Quad** makes a duel map double cleanly for FFA and 2v2/4v4 TDM
  — **provided Quad is never central to the duel layout.** Both profiled duel classics that ship
  Quad (`ztndm3` and `dapak12`/`ztndm6`, recorded in `quad_placement` in
  [`gallery/profiles/duel_refs.json`](gallery/profiles/duel_refs.json)) place it on an **off-loop
  RJ-only perch** (`rj_only = True`, zero eye-level LOS to `RA`, `YA`, `MH`, or either `RL`;
  `812–1,724u` away on `ztndm3` and `604–1,059u` on `dapak12`), overlooking or flanking a secondary
  fight space (such as `ztndm3`'s high ledge above LG/SNG). Alternatively, tuck Quad on a risky
  pedestal or in a side alcove that still holds a minor health/ammo/weapon role in duel. Never build
  a dedicated dead-end wing whose only occupant is Quad — when `/1on1` strips powerups, that room
  becomes wasted floor (and a `BLIND POCKET` in play).
* **Full duel diagnostic pass (run on every duel blockout):**
  ```bash
  python3 qmap/pick_spawns.py map_b1.json --mode duel --count 7
  python3 qmap/vprofile.py map_b1.bsp --check --targets --ref duel --rj
  python3 qmap/itemprofile.py map_b1.bsp --rj --json map_b1.items.json --png-dir figs/
  python3 qmap/combatprofile.py map_b1.bsp --ref duel --png figs/map_b1.combat.png
  python3 qmap/duelprofile.py map_b1.bsp --json map_b1.duel.json --png figs/map_b1.duel.png
  ```
  See [`qmap/DUELPROFILE.md`](qmap/DUELPROFILE.md) for metric definitions, classic reference bands,
  and `dm4` negative-control numbers.

### CTF layout & route structure

**Core CTF goals — not one fixed floor plan.** Good CTF maps give attackers and flag carriers
meaningful route choices, prevent a single mid defender from effortlessly watching or spamming
every crossing (`ctf8` Strongbox is the classic cautionary case: two physical paths across an open
central court, yet one central vantage sees both), keep flags out of mutual and central-mid LOS
(`flags_mutual_los = false`, `mid_sees_flag = false`), and play cleanly with both hook off and hook
on. Many different layouts satisfy those criteria.

**Route independence does not mean sealed tubes.** Three mostly separate parallel routes with
cross-connections only near each base is a solid default, **but repeating it every map makes CTF
formulaic** — and sealing lanes across all of midfield starves mid-run jukes and defender
rotations. Notice that among the ten classic Threewave CTF maps profiled in
[`gallery/profiles/ctf_refs.json`](gallery/profiles/ctf_refs.json) (table in
[`gallery/GALLERY.md`](gallery/GALLERY.md)), `ctf2m1` (*McKinley Station*) is the **only** one that
reports 3 walk LOS-independent midfield routes (`6,220u` / `7,188u` `1.16×` / `9,313u` `1.50×`,
`1,154u` lateral and `492u` vertical separation; grapple `14.4s` / `16.3s` `1.14×` / `20.5s`
`1.43×`). Eight of the other nine — including beloved classics like `ctf1` (*McKinley Base*, wide
N/S kiting loops around a big mid room) and `ctf5` (*Da Ancient War Grounds*, three-tier central
chasm) — report `1` on walk (with `ctf2m3` splitting to `2` with grapple), while `ctf2` (*The Kiln*)
is only one-way connected on foot in the static hull model. Treating `ctf2m1`'s 3-tube split as the
only valid shape leaves a huge amount of fun CTF design space unexplored.

* **Allow lively mid-map cross-connections — including into a big central arena.** You can have
  visually isolated bypasses *and* dynamic mid switching at the same time: **Z-baffled shoulder
  connectors** (offset doors or dogleg stairs that let players cross between side wings and center
  without leaking long sightlines), **one-way sally drops** from upper flank balconies into a
  central canyon or hall (grapple-climbable when hook is on), or **staggered mid bridges and
  underpasses** where carriers can dip into a central fight and peel back out onto a sheltered
  flank.
* **Explore varied CTF topologies** *(seeds, not a menu — invent or hybridize shapes freely rather
  than mechanically picking from the list)*:
  - **Central arena + baffled flank(s):** a bold contested mid room or canyon with cross-links into
    it, paired with one or two visually baffled outer wings or an underpass so a mid camper still
    cannot lock down every run.
  - **Two-route vertical/asymmetric split:** two genuinely distinct major routes (for instance, a
    high open ridge or bridge and a covered low canyon or undercroft) stitched together by mid
    crossovers and elevation switches, rather than forcing a token third lane.
  - **Split-core / no-center-room keep:** a solid central massif or stacked split halves with
    braided routes weaving over, under, and around it (such as a "theta" or figure-8 core).
  - **U-loop / horseshoe or offset bases:** bases placed side-by-side or diagonally rather than
    strictly east–west along one axis (like `ctf2m3`), opening up looping kiting paths and unusual
    flag approaches.
  - **Classic 3-lane split (`ctf2m1`-style):** three parallel corridors with strong vertical and
    lateral separation and deliberate base-to-mid transitions.
* **Keep alternate routes competitive in length.** Aim for secondary routes around **~1.05×–1.35×**
  the shortest flag-to-flag run (up to ~1.5× for a safer outer flank like `ctf2m1`'s high north
  wing). A 2× detour looks like a side route on a plan and gets ignored in play.
* **Give flag rooms and bases real exit options.** Multiple mid crossings lose value if every lane
  collapses into one tiny choke right outside each flag room — comparing `ctfprofile.py`'s midfield
  (`0.30..0.70`) and base-to-base (`0.15..0.85`) bands helps spot when mid routes merge back into a
  single neck near the base (even `ctf2m1` drops from 3 midfield routes to 2 base-to-base, and
  `ctf1`/`ctf5` funnel into a single base entry). Giving the flag room **2–3 exits** (verified
  visually on the plan — `ctfprofile.py`'s `flag_exits` is a heuristic outward-shell estimate) and
  varied base-perimeter links keeps flag escapes dynamic, though a deliberate contested mid-base
  vestibule or tiered base court can still work when it has width, cover, and vertical options.
* **Calibrate scale, verticality, and hook vs. walk together.** Across the playable full-scale
  Threewave classics (`ctf1`, `ctf5`, `ctf2m1`), flag-to-flag walking runs cluster around
  **~5,900–6,700 units** (`~18.8–21.6 s` on the walk/swim/tele/lift graph; `travel_median
  ~2,302–2,972`), while `ctfprofile.py`'s kinematic grapple model (`650 u/s` pull + `0.35 s` latch
  — an uncalibrated model estimate, not demo-timed play, though its ~430–490 u/s effective pace
  sits near the ~460 u/s solo hook pace from demos) shortens flag runs by **~1.1–1.6×**
  (`~11.7–16.7 s` model time) and opens an additional LOS-independent crossing on `ctf2m3` (and
  speeds up lift-heavy `ctf2m4` from `38.5 s` walk to `26.5 s`, `1.45×`). Avoid tiny straight-spine
  runs (`ctf3`: `2,720u` / `8.6 s` walk, `6.8 s` model hook) or accidental one-way asymmetry
  (`ctf6`: `1.43×`, `7,121u` vs. `4,982u` across a `3.17×`-winding maze around close `1,572u`
  flags). Aim for real height play rather than flat side tubes: `ctf1`, `ctf5`, `ctf2m1`,
  and `ctf2m3` span `eff_levels 3.9–5.9`, `stacked_share 0.24–0.34`, and `route_vert_per_1000`
  `139–329` — with plenty of room for intentional trade-offs on individual measures.
* **Place CTF powerups in contested neutral space — and consider Pent, Ring, or Biosuit beyond
  Quad.** Across the ten Threewave CTF classics (`gallery/profiles/ctf_refs.json`, plus local BSP
  audit for Biosuit), **Quad appears on `9/10` (`90%`)**, **Pent on `2/10` (`20%`: `ctf3`,
  `ctf2m1`)**, **Ring on `2/10` (`20%`: `ctf3`, `ctf4`)**, and **Biosuit on `1/10` (`10%`: `ctf4`
  `2×`)**. Put single powerups (`sym=False`) in neutral midfield (or
  use mirrored flank sets like `ctf4`'s two Rings and four Quads), separate Quad and Pent onto
  different lanes or tiers, and add Biosuit when deep water or slime routes give it a real shortcut
  payoff (see *Powerups beyond Quad* in *Item economy and relative placement* above).
* **Diagnose every CTF blockout with `qmap/ctfprofile.py`.** Run
  `python3 qmap/ctfprofile.py map.bsp --png-dir figs/` to measure walk (hook-off) and grapple
  (hook-on) flag times, LOS-independent route counts and length ratios, sampled single-vantage
  mid chokes (128-unit grid across the band, not an exhaustive proof over every 16u cell),
  flag-room exits, flag sightlines, and whether the grapple unlocks otherwise walk-disconnected
  flags. Treat the output as a **diagnostic, not a rigid gate** — 2 independent lanes with lively
  baffled mid crossings can play far better than 3 isolated tubes.
  Its movement model covers walk/jump/teleporter/pad/swim, free `func_plat` lifts (matching
  `vprofile.py`), and solid/sky grapple swings, while `func_door` brushes count as always open
  (optimistic for button-locked doors) and triggered `func_plat` (`targetname`) or other moving
  brush entities are omitted.

### Traffic and map sizing

**Reachable does not mean busy.** `python3 qmap/trafficprofile.py map.bsp --mode ca --png traffic.png`
flags predicted dead wings and overloaded route hotspots on the player-hull graph. Use `tdm`
for major-item demand, `ffa` for both spawn and item demand, or `ctf` for flag/base-exit demand;
`--diff map_b1.bsp map_b2.bsp` shows traffic shifts on matched floor. These are shortest-route
hypotheses, not judgments about camping space, tactical flanks or map balance. Human MVD
occupancy agreement is weak/mixed, including near-zero correlation on the tested ztndm3 CA
recording; inspect and playtest findings rather than treating them as a gate. See
[traffic definitions and demo comparison](qmap/TRAFFICPROFILE.md).

**Sizing a map: by travel and mode, not by floor area.** Helix (`2,070k` floor) and `skull`
(`2,050k` floor) both carry more floor than any of the five compact classics (`1,081k–1,600k`) yet
play at duel/compact travel speed (`797` and `938`): stacked floor adds area, not distance, and
pads, drops, and teleporters shorten trips. `vprofile.py` measures **travel** — the median and
90th-percentile walking distance between random spots on reachable floor (teleporters, pads, and
drops included) — and `build.sh` prints a size line.

| travel median (90%) | reference & toolkit maps | typical mode / player count |
|---|---|---|
| 776–950 (1234–1888) | helix, naked3, relay, skull, aerowalk | duel / FFA 2–6; Clan Arena 4–10 |
| 954–1160 (1525–2294) | bravado, spinev2, dapak12, naked4, crucible, lyceum, dm6, cistern, ztndm3 | duel / FFA 4–8; Clan Arena 6–12; compact 4v4 TDM |
| 1200–1400 (2095–3256) | agora, vigil, ultrav | Clan Arena / FFA / TDM 8–12+ |
| 1600–2306 (2866–4600) | schloss, cmt4, e2m2tdm, e1m2, cmt3, dm3 | full 4v4 TDM / large FFA (too slow for 8–12p CA) |
| 1806–3045 (3418–5320) | ctf8, ctf2m3, ctf5, ctf1, ctf2m1; bastion, strata, circuit | CTF (8–12+) |

**Mode changes the right travel band.** `travel_median` 1,600–2,306 is canonical 4v4 TDM territory
(`schloss` 1,690, `cmt4` 1,740, `e2m2tdm` 1,983, `e1m2` 2,048, `cmt3` 2,242, `dm3` 2,306) because
teams hold wings, time items, and regroup. In Clan Arena, where there are no item timers and rounds
end on elimination, that same scale drags: in our group's demos, 8-player CA on `cmt4` (1,740) ran
a **74 s** median round (longer than `ctf1` at 70 s), while `spinev2` (985), `dm6` (1,038),
`ztndm3` (1,113), and `ca_agora` (1,273) sat cleanly in the **35–45 s** sweet spot. For an 8–12p
CA map with strong verticality, aim travel at ~1,050–1,350 even if total floor area reaches
2,200k–2,800k, using teleporters, drops, and compact loops to keep transit brisk. For CTF, size
routes to play well with both hook off (clean on-foot travel) and hook on (big enough that grapple
runs don't turn into instant caps; see section 8). Adjust these bands as your own group plays more.

**In real play** (`demos/vert.py` on the group's demos): floor height changed per 1000 units
travelled was ~100–125 on dm6, 148 dm2, 91 dm4, ~150–165 ctf1, 159 ctf3, 138 ctf6, and ~100–118 on
ca_agora; players were airborne 17–26% of the time. These are lower than the route measure
(players linger and fight on a level), so compare in-play numbers only with in-play numbers.
Measure our new maps the same way once the group has played them.

### Quake 2 mode profiles (Duel, TDM, FFA, RA2, Instagib, Freeze Tag)

Every Quake 2 mode uses the same `300 u/s` movement, `32×32×56` standing box (`28u` ducked), and
`100 dmg` hitscan railgun, but differs sharply in target scale, spawn count, and special entity or
geometry needs. Area and spawn-spacing bands below are measured from the Quake 2 reference benchmarks
(`gallery/profiles/q2_refs.json`, `gallery/profiles/q2_duel_refs.json`; CTF benchmarks live in
`gallery/profiles/q2_ctf_refs.json`), and server-mod entity rules were verified directly against
upstream source (`qmap/q2modes.py` enforces them on compiled Q2 BSP38 maps):

| Mode | Reference server mod | Typical players | Recommended DM spawns & spacing | Recommended area & travel (Q2 refs) | Special entities & mode checks |
|---|---|---|---|---|---|
| **Duel** | **OpenTDM** (`packetflinger/opentdm` `e8fe97f`: match lock, ready-up, overtime) | `2` (1v1) | `5–8` DM spawns; min 3D `≥ 200u` (typical `240–330u`), median `600–1,250u`, `≤ 1` mutual-LOS pair | `1,000k–2,200k` sq u (`q2duel` med `1,725k`), travel `760–1,350u` | None beyond vanilla baseq2 (`info_player_deathmatch`, `info_player_start` for Yamagi, `info_player_intermission`; OpenTDM cap `64` spawns). Run `duelprofile.py`. |
| **TDM** | **OpenTDM** (`packetflinger/opentdm` `e8fe97f`: match lock, ready-up, overtime) | `4–8` (2v2–4v4) | `8–12` DM spawns (`6–8` for 2v2, `8–12` for 4v4); min 3D `≥ 200u`, median `900–1,250u` (`q2dm1` `1,048u`, `q2rdm2` `1,018u`) | `1,700k–3,600k` sq u (`q2rdm2` `2,024k`, `q2dm1` `3,571k`), travel `1,100–1,800u` | None beyond vanilla baseq2 (OpenTDM cap `64` spawns; match lock, ready-up, overtime, and item bans are server cvars/votes, not map keys). |
| **FFA** | **OpenFFA** (`q2pro/openffa` `92e680e`) | `4–12` (small `4–6`, full `6–12`) | `8–16` DM spawns (`≥` peak player count to avoid telefrags); min 3D `≥ 200u`, median `800–1,250u` | `1,350k–3,600k` sq u (`1,350k–2,100k` 4–6p; `2,000k–3,600k` 6–12p), travel `880–1,800u` | None beyond vanilla baseq2 (OpenFFA cap `64` spawns; farthest / avoid-two-closest / telefrag-avoidance spawn selection). |
| **Rocket Arena 2** ("Clan Arena") | **OpenRA2** (`packetflinger/openra2` `c718a59`) | `2–12` per arena (1v1–6v6; mod cap `10`/team, `5` teams, `8` arenas) | `8–12` DM spawns per arena; min 3D `≥ 256u`, median `800–1,200u` (check team split spread with `contact.py`) | `1,200k–2,600k` sq u per arena, travel `850–1,350u` | Multi-arena: contiguous integer `arena` (`1..N`, `N ≤ 8`, no gaps) + `message` (arena name) on each `info_player_intermission` and matching `arena` on each arena's `info_player_deathmatch` (optional `worldspawn` `arena` sets default). **No `arena` key** runs cleanly as a single arena (`#1`). Items ignored. |
| **Instagib** | OpenFFA / OpenTDM rail-only config | `4–12` (FFA or 2v2–4v4) | `8–16` DM spawns; min 3D `≥ 256u`, median `800–1,200u`, **0 mutual-LOS spawn pairs** | `1,350k–2,700k` sq u, travel `850–1,400u` | None beyond vanilla baseq2 (items ignored). Run `combatprofile.py map.bsp --instagib` (or `q2modes.py --mode instagib`) for the rail-only sightline report (longest hitscan lines, cross-arena LOS, spawn exposure). |
| **Freeze Tag** | **Freeze Tag** (`dbircsak/freeze-tag-quake2-rerelease` `4ea4325`) | `4–16` (2v2–8v8; `freeze.cfg` `maxclients 20`) | `10–16` DM spawns (optional `info_player_team1`/`2` fallback); min 3D `≥ 256u`, median `900–1,350u` | `1,700k–3,600k` sq u (`q2rdm2`/`q2dm1` to compact `q2ctf3` `2,964k`), travel `1,100–1,800u` | Vanilla spawns; geometry must leave clear **thaw spots** (`≥ 64u` space so a teammate can stand next to a frozen body within `MELEE_DISTANCE = 50u` for `3s`, `180s` auto-thaw) and non-sky (`!SURF_SKY`) **grapple routes** (`hook_max_len 1000u`, `hook_min_len 40u`, `hook_speed 1000 u/s`, `hook_rpf 50`). Run `q2modes.py --mode freezetag`. |

*(Player counts above state standard competitive/server formats and source-verified mod caps — OpenRA2 `MAX_TEAM_PLAYERS = 10` in `g_arena.h:26`, Freeze Tag `freeze.cfg` `maxclients 20` — rather than scraped live-server censuses; `quakehub.net` tracks mode share, not per-server player counts, as noted in `gallery/profiles/q2_refs.json`. Quake 2 CTF is covered separately in the CTF section and `gallery/profiles/q2_ctf_refs.json`: `q2ctf1`–`q2ctf5` span `2,964k–7,020k` sq u, travel `2,098–3,193u`, `9–14` `info_player_team1`/`2` initial spawns + `7–22` `info_player_deathmatch` respawns, `item_flag_team1`/`2`, and `item_tech1..4`.)*

* **OpenTDM & OpenFFA source audit (Duel / TDM / FFA):** Checked directly against
  `packetflinger/opentdm` (`e8fe97f`: `src/g_spawn.c:103-179`, `src/g_save.c:30-79`,
  `src/g_local.h:410`, `src/g_tdm_core.c:1302-1700, 2145-2167`) and `q2pro/openffa` (`92e680e`:
  `g_spawn.c:127-267, 604-611`, `g_local.h:405`, `p_client.c:682-915`). Neither mod adds any
  custom map entity classname or worldspawn/entity key — both read standard vanilla baseq2
  entities (`info_player_deathmatch`, `info_player_start`, `info_player_intermission`, standard
  items/movers/teleporters) and cap `info_player_deathmatch` at **64** spawns
  (`TDM_MAX_MAP_SPAWNPOINTS` / `MAX_SPAWNS`). OpenTDM's match lock, ready-up, and overtime
  (`g_overtime` / `g_tie_mode`) and OpenFFA's spawn selectors are purely server-configured.
* **Rocket Arena 2 (`arena` keys in `template/` and `check.py`):** In `packetflinger/openra2`
  (`c718a59`: `g_spawn.c:243, 868-957`, `g_arena.h:24-26`, `p_client.c:741`), there are no
  `arena_*` entities. A standard Q2 map with **no `arena` key** automatically emulates a single
  arena (`#1`). For multi-arena maps, declare each sub-arena in `template/_layout.py` with
  `ra2_arena(num, name, origin, angles, default=False)` (emitting `info_player_intermission` with
  contiguous integer `arena` `1..N` (`N ≤ 8`, no gaps — OpenRA2 `g_spawn.c:904` loads slots `1..arena_count`)
  and `message`, plus optional `worldspawn` `arena`) and bind spawns with
  `spawn(x, y, z, angle, ..., arena=num)`. Both `check.py` (JSON) and `qmap/q2modes.py --mode ra2`
  (BSP38) validate `arena` ranges/contiguity, arena names, per-arena floor area, and per-arena spawn coverage/connectivity.
* **Instagib rail-only sightlines (`combatprofile.py --instagib`):** Because Instagib removes
  weapon/armor control and rocket splash, run `python3 qmap/combatprofile.py map.bsp --instagib`
  (or `python3 qmap/q2modes.py map.bsp --mode instagib`) to inspect longest unobstructed hitscan
  lines, **cross-arena sightlines** (`≥ 60%` of the arena diagonal), `≥ 975u` / `≥ 1500u` rail
  floor shares, and pairwise `info_player_deathmatch` instant-rail spawn LOS.
* **Freeze Tag thaw spots & grapple routes (`qmap/q2modes.py --mode freezetag`):** Models
  `dbircsak/freeze-tag-quake2-rerelease` (`4ea4325`: `src/g_freeze.cpp:422-462, 852-1073,
  1152-1162`, `src/g_local.h:622`, `freeze.cfg`). Checks every reachable floor cell and spawn for
  clear non-overlapping standing thaw space (`max(|dx|, |dy|) ≥ 32u` within `MELEE_DISTANCE = 50u`
  with clear body-height `MASK_SOLID` LOS, flagging unthawable `< 64u` perches/alcoves and
  single-file corridors), and evaluates off-hand grapple routes (`hook_max_len 1000u`,
  `hook_min_len 40u`, `hook_speed 1000 u/s`, `hook_rpf 50` at the 2023 re-release `40 Hz` tick rate
  = `2,000 u/s` reel-in limit with `(chainlen - angle) * 5` pull acceleration, `MASK_SHOT`,
  `SURF_SKY` rejected) against walking spawn-to-spawn transit times.

### Race map design & KTX `/race` workflow

Race and jump maps are **directed `start → checkpoint → finish` movement courses**, not
strongly-connected arenas. Set `MODE = 'race'` in `template/_core.py` (and `SYM = 'none'` unless
building a parallel mirror course) so the build and check pipeline validates directed progression,
intentional one-way drops, hazard resets, and clustered start spawns instead of rejecting them as
arena traps or spawn sightlines.

* **Dual-compatible target contract (KTX `/race` + standalone):**
  - Call `race_route(name, nodes, desc=..., timeout=60, weapon_mode='no', falsestart='no')` in
    `_layout.py`, where each node is `(x, y, floor_z[, yaw[, pitch]])`. By default
    (`RACE_ROUTE_FORMAT = 'bsp'`), `_out.py` embeds KTX in-BSP entities (`race_route_start`
    chained via `target` → `targetname` through `race_route_marker` nodes, which KTX loads in
    `/race` mode and quietly ignores in standard DM/CA) and does **not** write a `.route` file.
  - **Do not install both on KTX:** KTX loads routes embedded in the BSP *and*
    `race/routes/<mapname>.route` without deduplicating, listing every route twice (and hitting
    KTX's 20-route cap at 11 routes). Set `RACE_ROUTE_FORMAT = 'route'` when you want an external
    `race/routes/<mapname>.route` file instead of embedded BSP entities (omits BSP route entities
    and preserves non-zero start `pitch`), or `RACE_ROUTE_FORMAT = 'both'` only for inspection —
    never ship both to the same KTX server.
  - **KTX limits & quirk:** KTX caps a map at **20 routes** (`MAX_ROUTES`) and **20 nodes per
    route** (`MAX_ROUTE_NODES`, counting start + checkpoints + finish), `timeout` in `1..999` s,
    `weapon_mode` in `('no', 'allowed', '2s')`, and `falsestart` in `('no', 'yes')`. Node origin
    Z is `floor_z + 24` (`VEC_HULL_MIN.z = -24`). Because KTX `src/g_spawn.c` maps
    `race_route_start_pitch` onto the same field offset as `race_route_start_yaw`, `_out.py`
    deliberately omits `race_route_start_pitch` on BSP entities; use `RACE_ROUTE_FORMAT = 'route'`
    when a route needs non-zero start pitch.
  - Use `reset_zone(r, z, dx, dy, dz, ang, height=48, fail_run=False)` for floor-covering fall-pit
    reset teleporters. Pass `fail_run=True` to set KTX `race_flags = 1`
    (`RACEFLAG_TOUCH_RACEFAIL`) so falling aborts the KTX run, or leave `fail_run=False` to
    return players to a stage checkpoint without resetting the timer. Keep `z + height <= deck_z`
    when you want full pit-width jump clearance (a trigger rising above the deck acts as a hurdle
    and forces an earlier takeoff; `check.py` only models takeoff from the pit rim, so a raised
    trigger lip can fail `check.py` one step narrower than `vprofile.py`, e.g. at `160u` on a
    `32u`-deep pit with default `height=48`). Always leave `≥ 128u` of
    clean runway ahead of reset destinations to absorb QuakeWorld's `300 u/s` teleport exit kick.
* **QuakeWorld race geometry & pacing numbers:**
  - **Speeds & gaps:** walk is `320 u/s`, pre-strafe/bunnyhop runs at `450–800+ u/s`, standing
    jump is `44u`, plain running gaps clear `~128u`, and bhop gaps comfortably span `~160–256u+`
    depending on approach runway and turn room. Give bhop runways `≥ 160–192u` overhead clearance
    (and `≥ 256–320u` on jumppad/RJ arcs) so players never clip ceilings mid-arc.
  - **Course readability & landmarks:** give each stage a distinct theme/colour zone, clear
    directional sightline into the next jump or turn, forgiving reset pits (cover the *entire* pit
    floor with `reset_zone` so no dry rim leaves a stuck player), and clustered start spawns
    facing the opening runway.
  - **Shallow water-skips:** a `16–32u` deep `*water*` basin lets racers bounce across the surface
    while still allowing easy swim-out if they drop in.
* **Verification (`--mode race`):**
  - `check.py map.json --mode race [--race-max-gap 256]` and
    `vprofile.py map.bsp --check --mode race [--race-max-gap 256] [--rj] [--route-file map.route]`
    validate directed `start → checkpoint → finish` segment reachability (measuring `--race-max-gap`
    as clear pit width in both tools, rejecting gap jumps whose arc clips a mid-air reset trigger,
    and classifying each leg as `walk`, `momentum-gap`, `rj`, or `UNREACHED`, with estimated times
    at `320 u/s` walk and `550 u/s` bhop), reset-teleporter source/destination liveness, real-hull
    narrow passages, push-pad landings, and stair/ramp continuity.
  - **Directed-liveness trap check:** intentional one-way drops toward later stages pass; any
    reachable floor (such as an unprotected pit or stuck ledge) that can reach **neither** the
    finish **nor** a reset teleporter leading back onto the course still fails as `TRAP`. Race
    route nodes and teleporter exits are registered as POIs so 1-exit start/finish rooms pass the
    blind-pocket check while unintended empty side alcoves are still caught.
  - Because static checks do not simulate full bhop air-accel or chained RJs, treat an `UNREACHED`
    segment on an intentional chained-RJ or `> 256u` high-speed gap as a cue to verify in-client
    (or raise `--race-max-gap` / add `--rj`); downstream stages are still seeded from route nodes
    so narrow-passage and trap checks never skip the rest of the course.
* **Long courses, `±4096` coordinates & BSP2:**
  - Standard QuakeWorld network coordinates are 16-bit (`1/8` unit), capping playable world
    coordinates at **`±4096`** regardless of BSP format. Prefer keeping courses inside `±4096`
    (using foldbacks, vertical stacking, or teleporter-linked stages); extending past `±4096`
    requires `sv_bigcoords 1` on `mvdsv` and clients with float-coordinate support. `check.py`
    prints a note whenever map bounds exceed `±4096`.
  - **BSP2 (`BSP2=1 bash build.sh`, `qbsp -bsp2`)** lifts BSP29's structural table limits (32k
    clipnodes, 64k faces/edges/vertices/nodes) for large or geometry-heavy maps — it does *not*
    lift QuakeWorld's `±4096` network coordinate limit. `vprofile.py`, `render.py`, `texcheck.py`,
    `itemprofile.py`, `duelprofile.py`, `combatprofile.py`, `trafficprofile.py`, and `ctfprofile.py`
    all read BSP29, BSP2, and BSP2rmq natively (`ctfprofile.py` also reads Q2 BSP38 `IBSP:38`/`QBSP:38`).

### Single-player map design & vanilla Quake 1 workflow

Single-player (SP) maps are **authored progression experiences** (`info_player_start` →
`trigger_changelevel`), not symmetrical respawn arenas. Set `MODE = 'sp'`, `SYM = 'none'`, and
`WORLDTYPE` (`0` medieval, `1` runic, `2` base — controls key models and pickup sounds in vanilla
Quake 1) in `template/_core.py`. `build.sh` automatically switches `check.py` and
`vprofile.py --check` to `--mode sp`, validating directed progression across all three skills
(`Easy`, `Normal`, `Hard`), lock-and-key softlocks, target/targetname wiring, hull-1/hull-2 monster
clearance, and secret-alcove blind-pocket exemptions.

* **Target engine & playtesting (`Ironwail` / `QuakeSpasm` / `vkQuake`, plus `ezQuake` / `nQuake`):**
  - Vanilla Quake 1 SP maps primarily target a **Quake 1 SP source port** (`Ironwail`, `QuakeSpasm`,
    or `vkQuake`) rather than QuakeWorld (`ezQuake`/`mvdsv`). Place `<map>.bsp` and `<map>.lit` in
    `id1/maps/` (or `<mod>/maps/` with `-game <mod>`), then test all three difficulties from the
    console: `skill 0; map <name>` (Easy), `skill 1; map <name>` (Normal), `skill 2; map <name>`
    (Hard), and optionally `skill 3` (Nightmare).
  - **Playing SP locally in `ezQuake` / `nQuake`:** copy `<mod>/` (containing `maps/*.bsp` + `.lit`
    or `pak0.pak`) next to `id1/` and run three console commands:
    `gamedir <mod>`, `deathmatch 0`, `map start` (or `map <name>`, optionally setting `skill 0|1|2`
    before `map`). Setting `deathmatch 0` is required because `ezQuake`/`nQuake` defaults to
    `deathmatch 1` (which strips monsters and spawns at `info_player_deathmatch` instead of
    `info_player_start`).
  - Place one explicit `player_start(x, y, z, angle)` (`info_player_start`) and 3 nearby
    `coop_spawn()` spots (`info_player_coop`, spaced `>= 48u` apart) so the level also supports
    4-player co-op cleanly.
  - Keep small-to-medium SP maps inside **`±4096` coordinates** (the vanilla Quake protocol 15
    coordinate limit — coordinates beyond `±4096` require an extended protocol such as
    `sv_protocol 999` in `Ironwail`/`QuakeSpasm`) and within **BSP29** limits for universal
    vanilla/limit-removing engine support. Pass `BSP2=1 bash build.sh` (`qbsp -bsp2`) when a
    larger or more detailed SP map exceeds BSP29 clipnode/face limits (`-bsp2` lifts geometry/hull
    index limits, not the protocol-15 coordinate cap; `Ironwail`, `QuakeSpasm`, and `vkQuake` all
    load BSP2 natively, as do `vprofile.py`, `render.py`, and `texcheck.py`).
* **Spatial pacing, visual teases & looping interconnect:**
  - **Avoid linear corridor-box-corridor chains.** Classic Episode 1 maps (`e1m1`–`e1m3`) stay
    memorable through **hub-and-loop geometry**: tease the locked Silver/Gold gate or an upper
    gallery right from the opening courtyard, send the player climbing through a side wing for the
    key, and **loop them back over an upper balcony or shortcut** that drops directly back beside
    the locked gate.
  - **Use intentional one-way drops deliberately:** dropping `64–128u` into a lower wing commits
    the player to a new combat chapter without backtracking — just ensure every prerequisite key
    or switch in the upper wing is already cleared before the drop (`check.py --mode sp` and
    `vprofile.py --check --mode sp` catch pre-key one-way drop softlocks automatically).
  - **Vary encounter beats & match geometry to monsters:** alternate tight skirmishes, vertical
    exploration, ambush spikes, puzzle breathers, and a climax arena. Design arenas around
    specific monster mechanics:
    - **Hull-2 monsters (`64×64×88`: Ogre, Fiend, Shambler, Vore; Dog has a `64×64×64` bbox, but
      clips as hull 2 `64×64×88` like the others)** need wide doorways (`>= 96–128u`), roomy
      closets (`>= 128×128×128`), and `>= 96u` ceiling headroom on ledges or under barrel
      vaults/gables (`z_spring - ledge_z >= 96`) so they don't spawn `allsolid` or wedge in doors.
    - **Shamblers** fire hitscan lightning: always provide sturdy columns or masonry piers for
      line-of-sight cover, and remember they take **50% damage from explosives** (supply SNG/LG/SSG
      before a Shambler fight, not just rockets).
    - **Zombies** revive unless gibbed by explosives (or lava/telefrag): always give the player a
      Grenade Launcher or Rocket Launcher (plus rockets) before or inside a live Zombie encounter
      (crucified wall-decor zombies use `monster('monster_zombie', ..., crucified=True)`).
    - **Rotfish (`monster_fish`)** must spawn completely inside `*water*` (`-24..+24` Z around
      `origin_z = z + 24`); **Scrags (`monster_wizard`)** shine in tall vaulted halls or open sky
      courts where they can swoop across elevations.
* **Monster closets & ambush scripting (two vanilla Quake 1 patterns):**
  - **Pattern A — Door-reveal closet:** Carve a sealed room behind a wall (`>= 128×128×128` for
    hull-2 monsters) closed by a fast `door(..., targetname='...', wait=-1, speed=200..300)` fired
    by `key(..., target=...)`, `button()`, or `trigger_once()`. Vanilla Quake has no sound-based
    waking: monsters wake on direct sight (`visible()` + range/facing, with nearby gunfire lifting
    only the facing test), by seeing another monster that just woke (`sight_entity`), or on taking
    damage (`T_Damage`). A closed closet door already blocks `visible()`; `ambush=True` disables
    the `sight_entity` relay so monsters wait for direct player line-of-sight (or damage) instead
    of chain-waking from each other once exposed. Put a small health or ammo box inside the closet
    so exploring it feels rewarding and opened closets never trip `BLIND POCKETS`.
  - **Pattern B — Teleport monster closet:** Place monsters in an isolated room outside player
    reach inside targeted `teleporter(..., targetname='...')` brushes (`teleport_use` activates for
    a `0.2 s` pulse with `force_retouch = 2`, warping stationary monsters straight into the arena —
    ideal for repopulating a hub on the return trip). **Give each monster its own `teleporter()`
    pad and its own destination:** a single pulse teleports every monster touching the same pad,
    and a teleported monster does not acquire an enemy or move off its destination until it sees
    the player, so staggering two arrivals onto one destination can still telefrag the first
    monster (use `trigger_relay(..., delay=...)` only as optional wave pacing on top of separate
    pads and destinations). Note that isolated teleport closets intentionally appear in
    `check.py`'s `unreached floor cells` count (expected, like pillar tops; `vprofile.py --mode
    sp` ignores unreachable sealed rooms).
* **Locks, switches, lifts & secrets:**
  - **Key-locked doors:** `door(..., key='silver'|'gold', wait=-1)` cannot also set `targetname=`,
    `button=`, or `health > 0` (in QuakeC, `door_use`/`door_killed` bypasses key checks; `door()`
    rejects those combinations).
  - **Targeted `func_plat`:** passing `targetname=` to `plat()` makes the lift start **raised and
    disabled**, lowering into active service once triggered — great behind a multi-switch
    `trigger_counter(count=2)` puzzle (mix a touch `button()` and a shootable `button(..., health=1)`
    with clean firing LOS).
  - **Secrets:** pair a subtly telegraphed `secret_door()` (e.g., cracked/weathered masonry,
    `open_once=True`; untargeted = shootable, targeted = trigger-only unless `yes_shoot=True`) or a
    hidden underwater/side alcove with a `trigger_secret()` brush (`sounds=1`) and a bonus reward
    (`YA`, `MH`, `Quad`, extra ammo) that is **never required** for main-path progression or ammo
    survival. Both `check.py --mode sp` and `vprofile.py --check --mode sp` automatically exempt
    `trigger_secret` alcoves and spaces gated behind `func_door_secret` from `BLIND POCKETS`.
* **Skill scaling (`Easy` / `Normal` / `Hard`):**
  - Use `skills=('normal', 'hard')`, `skills=('hard',)`, or `not_easy`/`not_normal`/`not_hard`
    (Quake spawnflags `256`/`512`/`1024`) on `monster()`, `item()`, `key()`, and triggers.
  - **Scale encounter texture, not just raw headcount:** swap a Knight on Easy for a Fiend on
    Normal/Hard (`skills=('easy',)` vs `skills=('normal', 'hard')` at the same spot), upgrade a
    climax Hell Knight to a Shambler on Normal (+ flanking Scrags on Hard), and tighten armor
    upgrades on Hard (`YA` on Easy/Normal swapped for `GA` on Hard). Both `check_monsters()` and
    `check.py --mode sp`'s item overlap check allow co-located disjoint-skill swaps while flagging
    same-skill overlaps.
  - Never drop a required `trigger_counter` input on Easy or Hard — both SP verifiers simulate
    progression independently on all three skill levels.
* **SP-in-DM / hybrid SP+DM best practices (`deathmatch > 0` & `not_dm=True`):**
  - **The engine `deathmatch` rule (`ED_LoadFromFile`):** when a map is loaded with
    `deathmatch != 0`, the vanilla Quake 1 / QuakeWorld engine (`pr_edict.c`) **ignores** all three
    SP skill-exclusion bits (`256`/`512`/`1024`) and honors **only** `SPAWNFLAG_NOT_DEATHMATCH`
    (`2048`, passed via `not_dm=True`). QuakeC monsters already remove themselves under
    `deathmatch != 0`, but items, keys, sigils, and locked doors do not.
  - **Best practices on SP maps that also place `info_player_deathmatch` spawns:**
    - **Skill-swap duplicates:** set `not_dm=True` (`2048`) on at least one item in every co-located
      skill-swap pair (e.g., Easy/Normal `YA` + Hard `GA`, or small + big ammo boxes) so both items
      do not spawn stacked on top of each other in Deathmatch (`check.py --mode sp` flags unflagged
      co-located pairs as `ITEM PROBLEMS`).
    - **Keys, key-locked doors, and `item_sigil`:** set `not_dm=True` (`2048`) on `key()`
      (`item_key1`/`item_key2`), key-locked `door(..., key='silver'|'gold', not_dm=True)`, and
      `sigil()` (`item_sigil`) so DM players are neither blocked by locked doors nor cluttered with
      unusable SP progression pickups (`check.py --mode sp` surfaces unflagged keys/sigils/key-locked
      doors in `SP NOTES`).
    - **Optional DM-only pickups:** pass `not_easy=True, not_normal=True, not_hard=True` (spawnflags
      `1792`) to add DM-only weapons/armor without affecting any SP skill.
    - **Hub DM spawn safety:** keep at least one fallback `spawn()` (`info_player_deathmatch`) in
      `start.bsp` hubs (scaffolded automatically by `episode.py init --hub`) so loading `start` under
      `deathmatch 1` does not spawn players stuck in the floor at `(0, 0, 0)`; any map reachable
      through a `trigger_changelevel` exit in DM needs DM spawns too.
* **Ammo & health budgeting (compute it per skill — never eyeball):**
  - Vanilla Quake 1 reference values (from id1 QuakeC):

    | Monster | HP | Hull | Drop / Note | Weapon / Pickup | Qty | Nominal dmg / unit |
    |---|---:|---|---|---|---:|---:|
    | Grunt (`monster_army`) | 30 | 1 | drops 5 shells | Start (Shotgun) | 25 shells | ~24–28 / shell |
    | Rottweiler (`monster_dog`) | 25 | 2 | `64×64×64` bbox (clips as hull 2) | `weapon_supershotgun` | +5 shells | 28 / shell (56/shot) |
    | Rotfish (`monster_fish`) | 25 | 1 | must be in `*water*` | `weapon_nailgun` / `SNG` | +30 nails | 9 / nail |
    | Zombie (`monster_zombie`) | 60 | 1 | needs explosive gib | `weapon_grenadelauncher` / `RL` | +5 rockets | ~100–120 / rocket |
    | Knight (`monster_knight`) | 75 | 1 | melee rush | `weapon_lightning` | +15 cells | 30 / cell |
    | Enforcer (`monster_enforcer`) | 80 | 1 | drops 5 cells | `item_shells` (`flags=0` small / `1` big) | 20 / 40 | |
    | Scrag (`monster_wizard`) | 80 | 1 | flying (`fly`) | `item_spikes` (`flags=0` small / `1` big) | 25 / 50 | |
    | Spawn (`monster_tarbaby`) | 80 | 1 | explodes on death | `item_rockets` (`flags=0` small / `1` big) | 5 / 10 | |
    | Ogre (`monster_ogre`) | 200 | 2 | drops 2 rockets | `item_cells` (`flags=0` small / `1` big) | 6 / 12 | |
    | Hell Knight (`monster_hell_knight`) | 250 | 1 | fan of fireballs | `item_health` (`flags=1` rot / `0` norm / `2` MH) | 15 / 25 / 100 | |
    | Fiend (`monster_demon1`) | 300 | 2 | wide leap | `item_armor1` / `2` / `Inv` | 100 / 150 / 200 | 30% / 60% / 80% |
    | Vore (`monster_shalrath`) | 400 | 2 | homing pod | | | |
    | Shambler (`monster_shambler`) | 600 | 2 | **50% explosive resist** | | | |

  - **Target non-secret nominal damage ratio:** budget placed non-secret ammo (pistol-start 25
    shells plus non-secret weapon/ammo pickups whose ammo type has a weapon on the map — ignore
    unusable placed ammo such as nail boxes with no NG/SNG or cells with no LG, and **exclude**
    secret caches and monster drops; usable drops such as Grunt shells and Ogre rockets add roughly
    `+0.3×–0.7×` cushion on top, while unusable drops like Enforcer cells without an LG do not
    count) to roughly **`2.5×–3.5×` total monster HP on Normal** and **`1.8×–2.5×` on Hard**
    (calibrated to classic id1 pistol-start pacing; covers ~55–65% real accuracy, shotgun spread,
    splash waste, zombie gibs, and Shambler explosive resistance without drowning Hard in surplus).
    Easy naturally sits higher (roughly `3.5×–5.0×` as a rule of thumb, though classic id1 spreads
    wider) because fewer or weaker monsters are placed with skill spawnflags (vanilla Quake skill
    never changes an individual monster's HP or damage).
  - **Health & armor pacing:** supply enough non-secret healing and armor to absorb ~2–3 real
    mistakes per encounter wing (on a compact 15–22 monster map, ~150–250 ordinary HP + 2–3 armors
    on the main path, with `YA`/`MH` upgrades tucked into secrets).
  - **Automated audit:** both `check.py --mode sp` (detecting `trigger_secret` volumes plus
    `func_door_secret` alcoves, noting any alcove items not covered by a `trigger_secret`; pass
    `--sp-budget-profile carryover` for standalone Map 2+ checks) and
    `episode.py check` (across `.bsp`, `.map`, and `.json`, using `trigger_secret` volumes only,
    with the `standalone` `2.5–3.5×` / `1.8–2.5×` band on Map 1 / episode-start maps and the
    `carryover` `2.0–2.5×` / `1.6–2.0×` band on Map 2+) automatically print the per-skill monster
    HP, non-secret usable nominal damage ratio, usable monster-drop cushion, health/armor totals,
    and advisory out-of-band / unusable-ammo notes.
* **SP lighting & visual telegraphing:**
  - Render SP previews with `render.py`'s defaults (`--gamma 1 --contrast 1`); the `lm`/floor stats
    are gamma-independent either way. Competitive multiplayer's bright `FLOOR_MINLIGHT = 30`
    washes out SP mood; drop `FLOOR_MINLIGHT` to **`14–20`** (e.g., `16`) and confirm in
    `views.py` that `floor min lm05` stays readable with `lm<4 = 0.0%` while `lm range` stays
    high (roughly `> 100` as a starting target).
  - **Use lighting and bespoke textures as silent navigation cues:** contrast color temperatures
    across wings (warm amber entry → cool moonlit courtyard → damp teal cistern → molten orange
    furnace → silver-blue sanctum), spotlight key pedestals, switches, locked gates, and the exit
    slipgate, and give locked doors (silver/gold trim), shootable secret panels (subtle masonry
    cracks), and buttons unmistakable visual identity.
* **SP verification workflow (`--mode sp`):**
  - `build.sh` runs `check.py <map>.json --mode sp` and `vprofile.py <map>.bsp --check --mode sp`
    automatically when `MODE = 'sp'` (pass `--gravity <val>` manually for custom low-gravity maps
    other than `e1m8`, or `--allow-lock-bypass` / per-door `allow_bypass=True` on `door()` for
    intentional speedrun or one-way shortcut bypasses). Confirm zero problems across progression,
    co-op starts, `trigger_hurt` hazards, lock-and-key/counter/targeted-plat/pre-key-drop/mid-air
    run-off softlocks, lock-and-key / locked-door bypass integrity, and multi-key / removable-bridge
    order & timing checks (all 3 skills), standalone BSP wiring
    warnings, hull-1/hull-2 monster clearance, traps, narrow passages, blind pockets, and items.
    Also read `SP NOTES` for any `lock bypass:` lines: targeted-door bypasses (buttons/triggers)
    and exit-only one-way-drop bypasses are reported as advisory notes rather than hard problems
    so intentional shortcuts don't fail `build.sh`, meaning an accidental leak around a
    button-opened door only surfaces there (mark verified intentional shortcut doors
    `allow_bypass=True` to keep the notes clean).
  - On visual passes, run `collide_cmp.py old.map new.map` as usual — it audits static world
    hulls/liquids and prints an explicit `RUNTIME` inventory covering SP movers, `func_door_secret`,
    triggers, monsters, and keys.

### Multi-map episodes & hub campaigns

Chaining multiple SP maps into a Quake 1 episode introduces three constraints beyond standalone SP
maps: **stable map filenames**, **start-hub scripting**, and **carry-over vs. pistol-start
balance**.

* **Multi-map project layout & stable map names (`qmap/episode.py`):**
  - Unlike QuakeWorld multiplayer (where every build bumps `_bN` because QW clients cache maps by
    filename), `trigger_changelevel` hardcodes its destination map stem (`"map" "ep1m2"`, no
    `.bsp` suffix) inside the compiled BSP. Episode maps therefore keep **stable names** (`start`,
    `ep1m1`, `ep1m2`, ...), while releases are versioned at the packaged mod folder or archive level.
  - Scaffold a new multi-map project with:
    ```bash
    python3 qmap/episode.py init my_episode --mod my_episode --maps ep1m1 ep1m2 --hub --worldtype 0
    ```
    This creates an `episode.json` manifest, one `template/`-based directory per map (plus an
    optional `start/` hub with skill corridors, `player_start2()`, and fallback
    `info_player_deathmatch` spawns), and a
    multi-map `build_episode.sh` that compiles each map, runs per-map `check.py --mode sp` and
    `vprofile.py --check --mode sp`, validates the whole episode chain, and stages the mod output.
  - Each map can build its own `<NAME>.wad` or share one episode WAD by setting `WAD = '../episode.wad'`
    in `_core.py` (`--shared-wad` on `init`). Because `qbsp` embeds used textures directly into each
    `.bsp`, `.wad` files are compile-time only and are never shipped in `<mod>/maps/` or `pak0.pak`.
* **Packaging & launching (`-game <mod>/maps/` or `pak0.pak`):**
  - Stage loose mod files (`dist/<mod>/maps/*.bsp` + `.lit`):
    ```bash
    python3 qmap/episode.py package episode.json --out dist --format dir
    ```
  - Or pack a standard Quake 1 `PACK` archive (`dist/<mod>/pak0.pak`):
    ```bash
    python3 qmap/episode.py package episode.json --out dist --format pak
    ```
    In Quake 1 (`COM_AddGameDirectory`), `pakN.pak` archives take precedence over loose files in
    `<mod>/maps/`, so a stale `pak0.pak` will shadow freshly built loose `.bsp`s. `episode.py
    package` avoids mixed outputs automatically — staging `dir` removes any existing `<mod>/pak0.pak`,
    and staging `pak` removes loose `<mod>/maps/*.bsp|.lit`.
  - Copy `<mod>/` next to `id1/` and launch:
    - `Ironwail` / `QuakeSpasm` / `vkQuake` with a `start.bsp` hub: `ironwail -game <mod>` (New Game
      automatically loads `start.bsp`).
    - `Ironwail` / `QuakeSpasm` / `vkQuake` hubless linear chain: `ironwail -game <mod> +map ep1m1`.
      (Avoid dropping a bare custom `quake.rc` just to auto-start a map: in Quake 1, a mod's
      `quake.rc` completely replaces `id1/quake.rc`, which skips `default.cfg`/`config.cfg`/
      `autoexec.cfg` unless you re-include them.)
    - `ezQuake` / `nQuake` console: `gamedir <mod>`, `deathmatch 0`, `map start` (or `map ep1m1`).
* **Start hub (`start.bsp`) primitives & chain validation:**
  - `player_start2(x, y, z, angle)` (`info_player_start2`): hub return spawn used automatically by
    vanilla QuakeC (`SelectSpawnPoint`) whenever `serverflags != 0` (returning after collecting a
    rune), skipping the initial skill-selection hall. Both `check.py --mode sp` and
    `vprofile.py --check --mode sp` verify its placement and reachability.
  - `trigger_setskill(rect, z0, z1, skill)`: sets the `skill` cvar on touch via `message` (`'0'`
    Easy, `'1'` Normal, `'2'` Hard, `'3'` Nightmare). Repeatable; has no `.use` handler and never
    fires targets; skill corridors are exempt from `BLIND POCKETS`.
  - `sigil(episode, x, y, z)` (`item_sigil`): awards episode rune `1`..`4` (spawnflags `1`/`2`/`4`/`8`),
    setting the matching `serverflags` bit on pickup.
  - `episode_gate(rect, z0, z1, episode)` (`func_episodegate`): starts **open/absent** when
    `!(serverflags & bits)` and turns **solid** once that episode's rune is held to seal completed
    episode portals. Because runes accumulate in `serverflags`, **at least one exit must remain
    open once every rune the hub gates is held** — either leave an ungated portal (e.g., for replay
    or a finale) or gate all 4 episodes and open a `func_bossgate` finale at `serverflags == 15`.
    Sealing every portal in a 1–3 episode hub softlocks returning players once all its runes are
    collected.
  - `boss_gate(rect, z0, z1)` (`func_bossgate`): starts **solid** and disappears only when **all
    four runes** are held (`(serverflags & 15) == 15` is hardcoded in vanilla QuakeC — do not gate
    a 1-episode finale behind `func_bossgate`). Both `check.py --mode sp` and
    `vprofile.py --check --mode sp` model `func_bossgate` (solid on fresh `serverflags == 0`, open
    at `serverflags == 15`) and `func_episodegate` (single-rune, combined-runes, and 3-rune
    pre-finale hub return states) in SP reachability.
  - Run `python3 qmap/episode.py check episode.json --source bsp` (or `--source json` before
    compiling) to verify every `trigger_changelevel` target resolves to a built map (or explicit
    `external_maps`), catch orphan/unreachable maps, dead ends (use `terminal_maps` or
    `monster_oldone` for intentional finales), invalid `trigger_setskill` messages, missing
    `info_player_start2`, missing hub `info_player_deathmatch` spawns when sibling maps include DM
    spawns, and `item_sigil` vs. `func_episodegate`/`func_bossgate` mismatches.
* **Cross-map weapon/ammo/armor carry-over vs. pistol-start fallback:**
  - **What vanilla Quake 1 carries over (`SetChangeParms` / `DecodeLevelParms`):** across normal
    `trigger_changelevel` transitions, the player keeps all owned **weapons**, all four **ammo
    pools** (with shells topped up to at least `25`), **armor value & type** (`GA`/`YA`/`RA`), and
    **`serverflags`** (runes). **Health** is clamped to **`[50, 100]`** (Megahealth over-100 does
    not carry over, and severely wounded players recover to 50 HP). **Keys** and **powerups** never
    carry over.
  - **When inventory resets to pistol-start (`100 HP`, `25 shells`, Shotgun + Axe, `0 armor`):**
    (1) entering **`maps/start.bsp` with `serverflags != 0`** (returning after collecting a rune —
    if you have no runes yet, `DecodeLevelParms()` keeps your carried inventory) calls
    `SetNewParms()` while keeping `serverflags`, and (2) players start or warp directly to a map
    via `map ep1m2` (a common way to test or replay individual maps). Note that in vanilla SP,
    dying and respawning (`restart`) reloads the map with the inventory you **entered** that level
    with rather than forcing pistol-start.
  - **Design for both continuous carry-over and pistol-start survival:**
    - **Pace new weapon introductions across the episode** (e.g., Map 1 introduces `SSG` + `NG`;
      Map 2 introduces `GL`/`SNG`; Map 3 introduces `RL`/`LG`) while placing early fallback pickups on
      Map 2+ so a pistol-starter recovers an `SSG`/`NG` within the opening encounter.
    - **Never depend purely on carry-over for hard monster counters:** every map with live
      `monster_zombie` must supply a local `GL`/`RL` (or lava/telefrag) before or in that encounter,
      and every map with a `monster_shambler` must supply a local non-explosive counter (`SSG`/`SNG`/`LG`).
      `episode.py check` prints pistol-start notes whenever a map omits these local counters or puts
      heavy monsters on a map with zero local weapons.
    - **Avoid over-feeding carry-over players:** on Map 2+, aim toward the lower edge of the single-map
      ammo band (roughly `2.0×–2.5×` Normal / `1.6×–2.0×` Hard non-secret placed ammo, assuming early
      weapons carry modest ammo rather than giant back-to-back caches), and place the first armor
      upgrade after the opening skirmish rather than right at spawn so pistol-starters earn protection
      quickly without giving already-armored carry-over players a free stack.
    - **Playtest both paths in-engine:** play Map 2+ continuously from Map 1 (`carry-over`) and
      directly from console via `skill 1; map ep1m2` / `skill 2; map ep1m2` (`pistol-start`).

---

## 4. Generator architecture (`template/`)

* **Grid**: 16-unit columns; `cols[i][j]` is a list of solid segments `[z0, z1, material]`. Rooms
  can stack (several air gaps per column). Greedy merging turns columns into brushes.
* **Symmetry** (`SYM` in `_core.py`): `'none'` (asymmetric — write everything), `'rotate'`
  (180-degree rotation; Bastion), `'mirror'` (about x = 0, north stays north; Circuit). With
  symmetry you write the x > 0 half; every primitive takes `sym=True` to add the copy, and things
  straddling the middle are written once with `sym=False`. Mirror keeps "the north route is the
  high route" true for both teams; rotation gives each team the same view of its own base.
* **Primitives**: `carve` (room; `door=True` for passages), `fill` (solid; `None` = structure,
  or a material), `stairs` (defaults `base=None` to fill down to `BOT`; pass `base=<upper_floor>`
  on stacked upper levels — `write_map()` / `check.py` warn via `stair_warnings` if `base=None`
  punches through lower carved air; pass `clip=True` to overlay a smooth player-clip ramp across
  the step noses), `clip` (invisible player-only movement-smoothing box shim, CCW convex bevel
  prism, or axial clip ramp — Q1 `clip` in `worldspawn`, Q2 `PLAYERCLIP|DETAIL` + `NODRAW`,
  symmetry-aware), `terrace` (wall-to-wall broad steps off a platform edge), `pyramid`
  (steps on several sides, corners wrap), `lamp`/`room_lamps`/`point_light` (bare symmetry-aware
  point lights with `LIGHT_SCALE` and `color=` — not `_color=`), `ambient` (positional
  ambient soundscapes: Q1 `ambient_*` / Q2 `target_speaker` with symmetry & validation), `spawn`,
  `team_spawn`,
  `carve_pair` (different theme on the copy: blue / red), `perch`, `teleporter`, `jumppad`,
  `push_volume` (arbitrary-height `trigger_push` volume with no floor pad, optional `dest=` for
  `vprofile.py --check` validation, and full symmetry/Q1/Q2 support),
  `liquid`, `panel` (non-solid picture: emblem, banner), `inlay` (floor/ceiling texture anchored
  to its own rect; its edges may sit off the 16-unit grid; a crate, stand or pad
  takes it only when the rect covers it wholly; pass `seamless=True` for plain repeating
  floor/ceiling zones to opt out of `texcheck.py` `panel-tile-fraction`), `oculus` (ceiling becomes sky;
  texture only), `strip_ramp` /
  `strip_ramp_pos` (light strips that follow stairs), `label` (plan text), plus **SP primitives**:
  `WORLDTYPE` (`0` medieval / `1` runic / `2` base), optional `WAD` override (for shared episode
  WADs), `player_start`, `player_start2` (`info_player_start2` hub return), `coop_spawn`, `monster`
  (all 15 vanilla Q1 monsters with `ambush`, `crucified` on zombies, skill flags `256`/`512`/`1024`/`2048`
  or `skills=`, and target/killtarget wiring), `key('silver'|'gold', ...)`, `sigil(1..4, ...)`
  (`item_sigil`), `button` (standalone `func_button`), `secret_door` (two-stage `func_door_secret`),
  `episode_gate` (`func_episodegate`), `boss_gate` (`func_bossgate`), key-locked/wired `door()`,
  `plat(..., targetname=...)`, `teleporter(..., targetname=...)`, and 8 trigger primitives
  (`trigger_once`, `trigger_multiple`, `trigger_relay`, `trigger_counter`, `trigger_secret`,
  `trigger_hurt`, `trigger_changelevel`, `trigger_setskill`), with automatic `wiring_warnings()` on
  stderr and JSON.
* **Themes**: every carved space has a theme. By default, the first carve of a theme sets its main
  floor (`ZONE_FLOOR`) and light-strip height (`STRIPE_Z`, default floor + 144). Pass `primary=True`
  on the main room's `carve()` if a smaller stairwell or ramp bay of the same theme is carved first
  — `write_map()` warns on stderr (and `dump()` / `check.py` echoes `zone_floor_warnings`) whenever
  another floor height for a theme covers `>= 4x` the area of the anchored floor without `primary=True`. `textures()` maps
  (kind, theme, band) to texture names — replace it in the visual pass.
* **Interactive mechanics** (place before lamps; see the mechanics bay in `_layout.py`):
  - `tele_gate(cx, cy, z, dx, dy, dz, ang, side='-y', th='room')` makes a wall-mounted
    64-wide, 128-tall chamfered arch, `*bk_tele` curtain, matched trigger, 64-deep front mat,
    beacon and 64-square exit mat. `side` points **into** the wall (`-x`, `+x`, `-y`, `+y`).
    `tele_recess(...)` has the same API and carves a sealed 64-deep recess to `z + height`
    with inner bevel spandrels running the full depth of the recess.
    `tele_pair(a, b=None, recess=True, th='room', height=128, ...)` builds a **two-way** slipgate
    linking portal `a` <-> portal `b` (recessed by default, or flush with `recess=False`). Each
    endpoint is `(cx, cy, z, side)`, `(cx, cy, z, side, th)`, or a `dict` with required
    `cx, cy, z, side` and optional per-end overrides (`th`, `recess`, `height`, `warp`, `frame`,
    `mat`, `ang`, `exit_offset`). Pass `b=None` under `SYM='rotate'|'mirror'` to pair `a` with its
    own symmetric twin across the map (and explicit self-symmetric `tele_pair(a, sym(a))` pairs
    automatically emit once rather than duplicating overlapping portals). `tele_pair()` snaps both
    centres to `32 mod 64` before placing each arrival cleanly in front of the partner portal
    facing outward (`32u` from `surface` in Q1 for `16u` player-hull clearance matching the
    classics; `48u` recessed / `80u` flush in Q2 so the 64×64 `misc_teleporter` and
    `misc_teleporter_dest` pads abut with zero overlap) and omits separate exit mats (the partner
    portal's threshold mat marks the arrival at the default offsets, and Q2 also places a visible
    `misc_teleporter_dest` pad).
    The across-wall centre snaps to **32 mod 64**, and the return value lists the actual
    centres (or `(center_a, center_b)` pairs for `tele_pair()`). On X-facing walls that coordinate
    is Y, otherwise X. This aligns the curtain's
    left edge to ezQuake's world-coordinate liquid UVs; texture shifts do not repair them.
    Leave `>= 80u` of solid wall depth behind `tele_recess()` (`64u` carved pocket + `>= 16u`
    solid backing), solid jambs out to `±48u` from the snapped `32 mod 64` centre (`>= 16u` past
    each edge of the 64u pocket — pass a centre already on `32 mod 64`, or plan for solid out to
    `±80u` from an unsnapped coordinate since the snap can shift up to `32u`), and `>= 16u` solid
    floor/ceiling seals; use `tele_gate()` on thin walls where a 64u pocket won't fit (keeping
    `>= 16u` solid backing across its 96u frame width and up to `height + 16u` behind the arch
    crown so it cannot straddle a doorway, low partition, or open corner).
    Source and destination floors must already exist. Leave a clear forward runway along `ang`
    (`>= 96u` center travel for the 32×32 player hull — i.e., front edge out to `112u` from the
    exit center — without hitting a wall/low ceiling or overhanging a `>= 48u` drop, accounting
    for QuakeWorld's `300 u/s` teleporter exit kick) and keep unblocked `>= 64u` drops at least
    `48u` clear of the 32×32 exit bbox — `check.py` (`check_mechanics()`) verifies enclosure/backing
    walls, room-side outer-frame (`96u × 8u/16u × height+16u`) & 64×64 threshold-mat clearance on
    fixtures, non-overlap with active `trigger_teleport` brushes (or Q2 `misc_teleporter` triggers
    and 64×64 pads, catching instant re-trigger loops), and exit runway / drop margins on every
    `teleporter()`, `tele_gate()`, `tele_recess()`, `tele_pit()`, and `tele_pair()`. Default `height=128` needs `144u` headroom (`height + 16` crown), so in a
    `128u` gallery pass `height=96` (`80` in `96–112u` rooms) or raise the end bay;
    `warp`, `frame`, `mat`, `sym`, `dest`, `drop_in` customize the fixture. The turbulent curtain is a runtime
    **`func_illusionary`**; ordinary-solid arch trim is **`func_detail_illusionary`**. Never put
    `*` or `sky*` textures on its frame/mats. Lamp volumes avoid the reserved fixture area.
  - `tele_pit(rect, z, dx=None, dy=None, dz=None, ang=None, th='room', depth=0, height=None, warp=TELE_WARP_TEX, frame=EDGE_TEX, mat=TELE_MAT_TEX, sym=True, dest=None, drop_in=False, exit_mat=True, inset=0)`
    builds a **floor or recessed pit** teleporter pad (`rect` on the 16-grid, `>= 64×64`; `64×64`
    remains valid for `depth=0` flush pads and Q2's fixed `64×64` `misc_teleporter` pad, while
    **`>= 96×96` (or `>= 80×80`) with `depth=32, height=16`** is recommended for Q1 walk-and-fall
    recessed drop-in wells — a `64×64` pit leaves only a `32×32` center drop window for a `32×32`
    player hull, so off-center or sprint approaches skim across the rim, whereas `96×96` drops
    cleanly from any angle and `depth=32, height=16` leaves a `16u` vertical margin below the rim
    even on `450+ u/s` QW bunnyhops; note that a `96×96` pit with its default `16u` non-solid rim
    collar occupies a **`128×128` dry footprint**): horizontal `TELE_WARP_TEX` warp pad, matched trigger
    (min `height=8` when `depth > 0`; defaults keep recessed trigger tops strictly below `z` —
    `depth=0 -> 32`, `depth=16 -> 8`, `depth=32 -> 16`, `depth >= 48 -> min(32, depth - 16)` — and
    optional integer `inset=` shrinks the Q1 trigger horizontally inside `rect` on `>= 80×80` pits,
    keeping trigger `>= 32×32`), optional 16u non-solid rim collar (`frame=None` omits the collar
    for tight wall-to-wall shafts or lava trenches), beacon light, and 64×64 exit mat (omitted when
    `dest=`, `drop_in=True`, or `exit_mat=False`). Pass `depth=16`/`32`/`48` to carve a sealed
    recessed well `[z - depth, z]` (checked by `check.py` for opening headroom, solid pit
    walls/bottom, collar clearance, trigger top more than `2u` below `rim_z` on recessed Q1 pits
    (accounting for Quake's `±1u` `SV_LinkEdict` touch-box padding), and an advisory note when a
    recessed Q1 pit is narrower than `80×80`).
  - `tele_dest(name, dx, dy, dz, ang, *, mat=None, drop_in=False, sym=True)` registers a **shared
    destination** (`info_teleport_destination` in Q1, `misc_teleporter_dest` in Q2) targeted by
    passing `dest=name` to `teleporter()`, `tele_gate()`, `tele_recess()`, `tele_pit()`, or
    `reset_zone()` (omitting inline `(dx, dy, dz, ang)`). Emits a single destination entity and at
    most one exit mat (`mat=`) with clean `wiring_warnings()` across multiple triggers. Under
    `SYM='rotate'|'mirror'` with `sym=True`, off-axis destinations register `f'{name}_sym'` while
    on-axis/center destinations (or `sym=False`) deduplicate so symmetric triggers feed one shared
    exit.
  - **Elevated drop-in exits (`drop_in=True`, Quake 1 only):** pass `drop_in=True` on `tele_dest()`,
    `teleporter()`, `tele_gate()`, `tele_recess()`, or `tele_pit()` to place a mid-air arrival
    above a lower floor (rejected in Q2 where `misc_teleporter_dest` spawns a solid 64×64 dmspot
    pad). `check.py` verifies `32×32` mid-air arrival clearance across Q1's actual spawn hull
    (`dz+35..dz+91` from `origin dz+32` + QuakeC `+27`, with margin), unobstructed drop onto a solid
    non-hazard floor, `<= 224u` dry fall (or water landing) to avoid Q1 fall damage, non-overlap
    with triggers/spawns along the drop shaft, and full forward `300 u/s` QW airborne arc plus
    post-landing ground-slide runway, and resolves reachability to the landing floor below. Note:
    `vprofile.py` does not follow elevated `drop_in` exits yet, so `build.sh` may report a false
    dead-end / blind pocket at the source pad until `vprofile.py` drop-resolution lands.
  - `plat(rect, z_low, z_high, thickness=16, speed=150, sounds=2, tex=None, side_tex=None, fit=False, center=None, tex_px=64)` emits a
    **`func_plat` drawn at the upper stop** (`tex` defaults to `PLAT_TEX`), with explicit `height=z_high-z_low`; it starts
    lowered and activates on entry. Carve its pit to `z_low-thickness` and the full shaft to
    at least `z_high+64`. Footprint must be >=64 in each direction. The stock implicit 8u
    platform lip is not a configurable `lip` key and is bypassed by this explicit height.
    Only the top deck (`+Z`) gets `tex`; the 4 vertical skirts and underside default to
    `EDGE_TEX` (override with `side_tex=`, or pass `side_tex=tex` to wrap all 6 faces). Pass
    `center=True` (using `tex_px`), `center=128`/`(w, h)`, or a map-wide `MOVER_TEX_CENTER[tex]`
    entry to center a single-slab deck texture at 1:1 scale on the top face, or `fit=True` (with
    `tex_px`, int or WAD `(width, height)` — note this is width-first, unlike `texgen`'s `(H, W)`
    array order; confirm the fit with `texcheck.py`) to Valve-220 stretch one tile across
    non-multiple footprints (e.g. `128×96`). `texcheck.py` flags non-multiple `func_plat` decks
    (and opt-in `--panel-texture` inlays) under advisory `panel-tile-fraction`: 1:1 `center=`
    keeps symmetric crops/slivers and is still reported — use `fit=True` for a clean single tile,
    or `--ignore panel-tile-fraction` when symmetric 1:1 centering is intentional.
  - `door(rect, z0, z1, angle=-1, speed=100, lip=8, wait=3, sounds=2, tex=None, button=None, side_tex=None, fit=False, center=None, tex_px=64, world_u=False)`
    emits a **`func_door`** (`tex` defaults to `DOOR_TEX`), touch-open by default. Narrow perimeter edges (thin sides +
    top/bottom on vertical doors, or 4 rim edges on horizontal bridges where `2 * dz <= min(dx, dy)`)
    default to `EDGE_TEX` when `world_u=False` (override with `side_tex=`); `center=` /
    `MOVER_TEX_CENTER[tex]` centers a single-slab door texture (e.g. `128×128`, `256×128`,
    `256×256`) on non-POT openings (`160×128`, `192×144`) at 1:1 scale, `fit=True` stretches one
    `tex` tile across broad faces using WAD `(width, height)` `tex_px`, and `world_u=True` keeps
    world-aligned horizontal U (`xo=0`), wall-anchored vertical V (`wall_anchor(th) % WALL_PERIOD`,
    fallback `z0 + 32`), and `tex` on all 6 faces for wall-disguised doors
    (`episode_gate()` and `boss_gate()` share the same `side_tex`/`center`/`fit`/`world_u`
    options; `secret_door()` defaults to `tex=SECRET_DOOR_TEX`, `world_u=True`, and
    `side_tex=None` so disguised walls stay flush with surrounding world masonry). Angles are cardinal yaw, `-1` up or `-2`
    down. Carve only its closed opening: the door may slide into a solid wall/lintel without
    an empty storage pocket. Keep its swept bounds inside the map envelope. `wait=-1`
    stays open; zero wait/lip are rejected because stock QW replaces zeros with defaults.
    Button-driven doors use `DOOR_DONT_LINK`; ordinary doors retain stock auto-linking and
    proximity activation (keep them physically separate if they should be independent).
    Reserve the `qmap_door_` target-name prefix.
    A button dict (or list/tuple of button dicts for two-sided / multi-switch MP doors, plus
    standalone `button()`) specifies `rect`, `z0`, `z1`, `angle`; optional `health=0` means touch,
    positive `health` means **shoot instead of touch**. Elevated/across-pit shoot buttons need
    an exposed activation face, not a touch stance; source checks do not prove firing LOS.
    For Q1/QW MP flow (shutters, button lifts, shoot gates), bump door `speed` to `200..400` and
    keep `wait` at `2..4` (see *Multiplayer doors & buttons* in section 3). Button defaults: speed
    40, lip 4, wait 1, sounds 2, tex `BUTTON_TEX`; `wait=-1` makes a one-shot button. Only the front
    activation face (normal opposite `angle`) gets `tex`, while the 4 housing sides and back default
    to `EDGE_TEX` (override with `side_tex=`; optional `center=`/`fit=`/`tex_px=` apply to the
    front face). It may retract into its mounting wall. For example:

    ```python
    door((544, -400, 672, -384), 0, 128, speed=250, wait=2, button=[
        {'rect': (544, -512, 552, -480), 'z0': 32, 'z1': 64, 'angle': 180},               # touch switch
        {'rect': (592, -320, 624, -312), 'z0': 160, 'z1': 192, 'angle': 270, 'health': 1},  # shootable switch
    ])
    ```

  All helpers support `sym=True` with correctly rewired copies and independent button targets. Mover/fixture
  metadata is included in generator JSON. `check.py` reports conservative grid/architectural
  lift swept-volume/rider headroom, door closed-opening/bounds, open-passage, button-stance and teleport-landing problems.
  Fixture destinations also warn on overlapping 32x32 / 56-unit standing bodies at deathmatch
  or team spawns; this is an overlap check, not a recommended tactical separation distance.
  These checks use coarse stand-ins for angled geometry; inspect any warning against the BSP.
  They do **not** simulate motion, waiting, obstruction reversal or exact trigger/hull margins.
  Offline previews show authored brush positions (including the raised lift), not live poses.
  `check.py`'s grid JSON reachability still omits lifts and treats doors as open; compiled BSP
  routing (`vprofile.py` and `itemprofile.py`) parses `func_plat` lifts (`height` / bounding-box
  travel and `speed`) into climb edges and supports `--rj` for hull-1 ceiling-checked rocket-jump
  routing, high-ground counterability, and item shortcut deltas. A clean graph still does not
  establish a usable timed route or cover door timing. `collide_cmp.py` separately inventories runtime
  movers/teleport wiring and reports changed declarations, but its exit codes remain about
  **static world hulls**: even exit 0 is not whole-map runtime equivalence. Test in-client.
  Defaults follow stock [QW plats](https://github.com/id-Software/Quake/blob/master/qw-qc/plats.qc),
  [doors](https://github.com/id-Software/Quake/blob/master/qw-qc/doors.qc) and
  [buttons](https://github.com/id-Software/Quake/blob/master/qw-qc/buttons.qc); mods can differ.
* **Faces are textured from the space they face**, not from the brush: a wall's texture comes
  from the room on that side. That keeps bands continuous round corners and lets one solid wall
  carry two rooms' looks.
* **Wall bands and wall-grammar presets** (`WALL_GRAMMAR` / `ZONE_GRAMMAR` / `carve(..., grammar=...)`
  in `template/_core.py` & `_out.py`):
  - `'banded'` *(default)*: kickplate (`base`), wall, glowing fullbright light strip (`strp`),
    wall, cornice (`trim`), plus sill trim under raised openings, gated overhang architraves
    (`NOARCH` / `noarch=True`), and sloped kickplate+strip overlays beside axial ramps.
  - `'ashlar'`: clean gothic/stonework grammar — 32u plinth (`base`), uninterrupted full-height
    wall courses, cornice, sills, and architraves, **without** glowing horizontal strips (unless
    explicitly overridden via `strip=` or `strip_ramp`). Ramps get sloped plinths only.
  - `'ribbed'`: industrial structural-bay grammar — 32u kickplate, non-glowing mid-height girder
    band (`band`, in rooms ≥ 192u tall unless `TRIM_Z` overrides it), cornice, and evenly spaced
    vertical `func_detail_illusionary` pilasters/ribs along straight wall runs (never collision;
    wall lamps automatically clear ribs).
  - `'courtyard'`: open courtyard / canyon grammar — monolithic wall/cliff face meeting ground and
    sky directly with no indoor kickplate, light strip, cornice, sill, architrave, ramp trim
    overlays, or automatic wall sconces (still honors `SPLIT_Z` geological strata and explicit
    `TRIM_Z` / `strip=` / `strip_ramp`).
  - `'fortress'`: open-sky fortress / citadel courtyard grammar — 32u kickplate (`base`), sills,
    architraves, sloped ramp kickplates, vertical `func_detail_illusionary` pilasters/ribs, and
    wall sconces (`torches`), with **no** glowing strip and **no** indoor ceiling cornice so stone
    courtyard walls meet open sky cleanly without turning into bare uniform-brick boxes (still
    honors `SPLIT_Z`, `TRIM_Z`, and explicit `strip=` / `strip_ramp`).
  - **Explicit strip overrides win over the grammar**: `carve(..., strip=...)`, `strip_ramp()`, and
    `strip_ramp_pos()` still emit fullbright strips even under `'ashlar'`, `'ribbed'`,
    `'courtyard'`, or `'fortress'` — useful for deliberate accent strips on a single stair run or navigation spine
    (in the demo `_layout.py`, the low room's `strip_ramp()` calls therefore stay lit under other
    `WALL_GRAMMAR` presets unless removed).
  - Custom tweaks accept a dict such as `{'base': 'ribbed', 'rib_spacing': 192, 'torches': False}`
    in `WALL_GRAMMAR` or `ZONE_GRAMMAR[theme]`, and `split_halves()` propagates `ZONE_GRAMMAR`
    and explicit strips to `_r` twin themes automatically.
  - Risers still appear on edges only a step tall. Wall texture stays anchored to
    `ZONE_FLOOR + 32` across all grammars so coplanar walls sharing a texture between e.g.
    `'courtyard'` and `'banded'` remain course-aligned.
* **Non-solid fixtures** (`func_detail_illusionary`): wall lamps, panels, banners, and light trim
  that should never snag movement or block rockets (avoid `*` liquids or `sky*` on illusionary
  brushes — see gotcha 31). Substantial decorative architecture within reach (item plinths, column
  bases, statues, arch frames) may be solid when kept snag-free; see section 5.
* **Ramps & diagonal ramps**: `ramp(rect, axis, z0, z1, rev=False, tex=None)` — the floor over rect rises
  from z0 to z1 along +axis (`rev`: along −axis), as one wedge brush. Rise ≤ run (45°, QW's
  walkable limit); 15–35° plays best. The grid holds a stepped stand-in (mat `'ramp'`, never
  written) so the checks see something walkable, and the ramp's foot is registered for the
  stair-feet check. Walls beside an axial ramp get a **sloped kickplate and strip** (illusionary
  overlays) from the foot room's strip to the head room's strip; give the head room its own
  `strip_ramp` / strip height so they meet. When an axial ramp's lateral side faces a differently
  themed room, `_out.py` slices off a 1-unit `worldspawn` veneer with that room's bands while
  keeping the walking wedge in the minlight floor skin. **`diag_ramp(x0, y0, x1, y1, width, z0, z1,
  base=None, thick=None, gap_ok=False, apron=None, tex=None)`** generalizes ramps to arbitrary angles (from
  low centre `(x0, y0, z0)` to high centre `(x1, y1, z1)`, Valve 220 walking surface in
  `EXTRA['skin']`, head & foot walk-continuity checks in `check.py` and `vprofile.py --check`). Pass
  `thick=` (e.g. `16` or `24`) for an elevated sloped walkway slab that players can pass underneath
  at the high end, `apron='head'|'foot'|'both'` (or `True` for both) to emit flush triangular
  bridge-head apron prisms (`kind='bridge'`) extending to the ramp edge's axis-aligned bounding box
  so an oblique ramp meets orthogonal decks that reach that bounding box without a corner jump-gap
  (both checkers pass once either outer apron leg meets a deck cleanly, so on an L-shaped corner
  make sure both decks reach the bounding box), or `gap_ok=True` for an intentional jump-gap ramp.
  Because large geometric floor motifs can't stay aligned at both ends of a slope, pass `tex=` on
  `ramp()` or `diag_ramp()` to give ramps a dedicated tread/stone texture when room floors are patterned.
* **Prisms, curved walls, rotundas & circular columns**: `prism(points, z0, z1, kind=None,
  wrap_u=False, fit_u=False)` — solid on a convex footprint, points counter-clockwise from above;
  `chamfer(rect, corner, size, z0, z1)` cuts a room corner at 45° (four make an octagon);
  `diag_wall(x0, y0, x1, y1, thick, z0, z1)`. Faces are written with **Valve 220 texture axes**
  (qbsp reads the format per face, so they mix with standard faces), so stone runs along an angled
  face without stretching. `kind=None`: each face is banded like the room it faces (outward air
  probes march in 8-unit steps past `'diag'` cells so kickplate, strip, and cornice continue round
  chamfers without reading through thin walls); axis-aligned faces on `kind=None` prisms use
  world-aligned `sface` so doorway jambs align seamlessly with adjoining walls. Set `wrap_u=True`
  (and `fit_u=True` on closed loops) to wrap U continuously by cumulative chord length around every
  facet. Built-in curved primitives use this automatically:
  - `cylinder(cx, cy, radius, z0, z1, sides=12, kind='pillar', parts=None, fit_u=True)` —
    multi-sided circular column with continuous UV wrap (and optional 32u base/shaft/capital when
    `PILLAR_PARTS` is on).
  - `curved_wall(cx, cy, r_in, r_out, a0, a1, z0, z1, segs=8, kind=None, fit_u=False)` —
    segmented curved wall arc with continuous UV wrapping on both inner and outer arcs; its
    segments share a `prism_groups` ID so `check.py` skips internal facet-to-facet pairs while
    still enforcing `< 64` separation against other solids. Leave `≥ ~80u` radial clearance
    between concentric curved walls (or between a curved baffle and its enclosing `rotunda()` wall)
    so the 32×32 axial player box still has `≥ 64u` effective width against angled facets in
    `vprofile.py --check`.
  - `curved_stairs(cx, cy, r_in, r_out, a0, a1, z_from, z_to, steps=None, step_h=16, thick=16, base=None, clearance=64)` —
    spiral or curved wedge flight around `(cx, cy)` ascending from `z_from` at `a0` to `z_to` at
    `a1` (CCW if `a1 > a0`, CW if `a1 < a0`); lower steps run solid to `base` (`z_from`) while
    higher steps open underneath once clearance reaches `clearance` (default `64u`, above the
    `56u` Q1/Q2 hull so zero deceptive-opening warnings fire). All steps share a `prism_groups` ID
    and `kind='stair'` so flush central drums (`cylinder(..., kind=None)`), rotunda walls, and
    upper landings pass `check.py` cleanly in all symmetry modes.
  - `rotunda(cx, cy, radius, z0, z1, th, sides=12, openings=(), fit_u=True, u_period=128, primary=False, grammar=None, per_arc_u=False)` —
    leak-safe circular room: carves the enclosing 16-grid box (forwarding `primary=` and
    `grammar=` to `carve()`, including the `TEAM_PAIR` symmetric copy) and tiles the outer
    spandrels with exact disjoint convex perimeter wedges (no hollow cavities behind the curved
    wall), preserving exact unclipped facet planes across doorway cuts so short chords never tilt
    into `qbsp` dropped faces. `openings` accepts 3-tuples `(side_or_angle, width, z_top)` or
    4-tuples `(side_or_angle, width, z_lo, z_top)` (where `z_top` and `z_lo` are **absolute world
    Z**, not opening height above `z0`; raises `ValueError` on `width <= 0`, `z_top <= z_lo`,
    openings completely outside `[z0, z1]`, or malformed tuples, and records a `rotunda_warnings`
    note when stacked openings on the same side differ by a narrow `< 8u`/side sliver). By default
    (`per_arc_u=False`), `fit_u=True` wraps U globally around the full uncut perimeter; for
    **focal-motif wall textures in opened rotundas**, pair plain doorway jambs with
    `per_arc_u=True` so U fits/centers independently on each doorway-split arc segment instead of
    slicing motifs at quadrant corners (with `fit_u=True`, bays `>= 0.75 * u_period` — e.g.
    `>= 96u` for `u_period=128` — fit whole tiles so upper doorway lintels stay seamless with
    adjacent wall arcs, while narrower bays center at unit scale to avoid squashing and leave a
    U-phase step on the lintel sides). Wide rotundas (`r >= 256`) need a **perimeter light ring**
    (e.g., 6–8 `point_light()` entities at `~60–70%` of the radius, plus an upper ring on tall
    shafts): central lights alone fall off to compiler minlight (`light0 = 2`) on the outer curved
    walls while `FLOOR_MINLIGHT` masks the falloff on floors.
* **Sloped, pitched & vaulted ceilings (lamp-aware)**: carve the room up to its **maximum height**
  (`top_z` / ridge / crown) first so the grid shell seals the void leak-free, then add ceiling
  wedges inside the carved air (all support `SYM='none'|'rotate'|'mirror'`, write `'ceil_slope'`
  grid stand-ins, and automatically suppress jagged stepped cornices on adjacent walls):
  - `sloped_ceil(r, axis, z_lo, z_hi, rev=False, top_z=None, tex=None)` — single-plane sloped
    ceiling or slanted overhang (`top_z > z_hi` extends solidly up to the room ceiling).
  - `gable_ceil(r, axis, z_eave, z_ridge, ridge=None, top_z=None, tex=None)` — pitched double-slope
    gable roof spanning across `axis`.
  - `barrel_vault(r, axis, z_spring, z_crown, segs=6, top_z=None, tex=None)` — segmented arched
    vault spanning across `axis` with continuous Valve 220 UV wrapping across facets.
  - **Lamp awareness**: call `room_lamps()` (or `lamp()`) *after* sloped ceilings and trusses.
    `ceil_height_at()` queries `SLOPED_CEILS` over the lamp's 32×32 footprint; beneath angled roofs,
    `lamp()` lowers the mount to a non-solid (`func_detail_illusionary`) pendant fixture + hanger
    stem tucked cleanly into the slope and puts the light entity 40u below the lowest roof corner.
    Truss dodging and the `≥ 96u` headroom filter are enforced by `room_lamps()` / `_lamp_spot()`,
    not by direct `lamp()` calls (a direct `lamp()` under a `< 96u` eave or without a flush solid
    non-sky ceiling at `z == ceil` still emits the fixture and prints a stderr note, and `check.py`
    flags floating or open-sky `'lamp'` brushes under `FLOATING SOLIDS`), so prefer `room_lamps()`,
    check `ceil_height_at()` before calling `lamp()` directly, or use `point_light()` for bare
    lights in open air / sky shafts.
* **Arched doorways, ceiling trusses & buttresses** (following section 5's bounded decorative
  collision policy):
  - `arch_door(r, axis, z0, z1, th, arch_h=None, segs=6, trim=False)` — carves a `door=True`
    passage and fills the upper spandrels via `barrel_vault`, enforcing jamb spring height
    `z_spring > z0 + 56` (`≥ z0 + 64` on the 16-unit grid; exact `56u` compiles solid in `qbsp`
    hull 1) so players never snag. `trim=True` adds thin non-solid
    (`func_detail_illusionary`) arch-ring trim proud of both doorway faces (extending `10u` above
    `z1`; emits a stderr note if an already-carved upper walkable floor is protruded, and
    `check.py` authoritatively flags `ARCH TRIMS` protrusions regardless of call order).
  - `truss(r, axis, z_bot, z_top=None, beam_h=16, knee=0, tie=True, solid=None)` — flat overhead
    beam or pitched king-post truss with optional diagonal knee braces. With `solid=None` (default),
    trusses whose tie-beam underside (`z_bot`) sits `≥ 96u` above the floor underneath and (when
    `knee > 0`) whose end knees (`z_bot - knee`) sit `≥ 96u` above the floor in the two end zones
    compile as solid `worldspawn` (with conservative `'ceil_slope'` grid stand-ins for both tie
    beam and knees), while lower beams drop to `func_detail_illusionary`. `check.py` verifies solid
    non-sky wall/pillar backing at both span ends (or continuous ceiling contact at `z_top` when
    `knee == 0`).
  - `buttress(r, side, z0, z1, top_depth=0, taper='top', solid=True)` — wall-mounted sloped
    buttress (`taper='top'`, wide at bottom) or overhead cantilevered corbel (`taper='bottom'`, wide
    at top). Set `solid=False` along tight strafe lanes for snag-free non-solid ribs. `check.py`
    verifies solid non-sky wall backing behind `side` over `[z0, z1]`.
* **Team halves** (v3, Strata): `carve_pair(r, z0, z1, th, th_copy)` carves opposing team themes on the two halves and records their bidirectional pairing in `TEAM_PAIR`, so subsequent symmetric `carve()` (including `door=True`), `arch_door()`, `tele_recess()`, `tele_pair()`, and `rotunda()` calls automatically substitute the paired theme on the copy half instead of leaking team textures across `x = 0`. For shared neutral themes, `split_halves(themes)` at the end of the layout renames each listed theme to `<theme>_r` on the copy half (x < 0) and copies its heights, so `textures()`, `fixture_tex()` and `light_color()` can colour strips and lamps by team: `side_of(th)` gives `'b'` or `'r'`; `th[:-2]` is the material.
* **More wall bands** (v3): `TRIM_Z[theme]` adds a string course `TRIM_H` tall (role `'band'`);
  `SPLIT_Z[theme]` gives walls below that height a second stone (role `'wall_lo'`), for tall
  rooms in layers. `SUN` holds the worldspawn sunlight keys for maps with sky. `room_lamps()`
  nudges ceiling lamps off pillars/baffles/trusses, hangs pendants cleanly under sloped roofs, and
  skips flush or recessed sky oculi.
* **Floor minlight**: walkable tops get a 16-unit skin brush in a `func_group` with `_minlight`
  so floors never go black while walls stay moody. Free-standing blocks (crates, columns —
  including `cylinder` and `'pillar'` prisms) get it too, so their sides aren't black.
* The generator writes a **JSON** (grid, themes, spawns, team spawns, items, perches, stair feet,
  stairs, lights, labels, teleports, pushes, liquids, decals, ramps, prisms, prism groups, sloped
  ceilings, arch trims, trusses, buttresses, diagonal ramps, clips) that the checker, solvers, route tools,
  and plan/section/iso renderers read.

### Extending the toolkit & evolving this guide

Treat `template/` and `qmap/` as an evolving workshop, not a frozen specification:

* **Let the map design lead.** When a layout wants geometry or mechanics the template lacks
  (doors, lifts, moving platforms, domed ceilings, or custom lighting/banding), prototype it
  directly in that map's generator rather than bending the design to fit the grid.
* **Add new checks and analyzers when real play reveals a blind spot.** Almost every tool in
  `qmap/` (`vprofile.py`, `itemprofile.py`, `collide_cmp.py`, `section.py`, `iso.py`, prism
  separation, passage width, blind pockets) was built because a real playtest caught something
  earlier checks missed.
* **Promote proven wins cleanly.** Once an extension or check proves useful, fold it back into
  `template/` or `qmap/`, add unit/regression tests in `tests/` (`python3 tests/run_parallel.py`
  or `python3 -m unittest discover -s tests`), keep `examples/` reproducible, and distill any
  general lesson or gotcha into this guide.

---

## 5. Checks — run them every build

* **qbsp leak** = failure. **Spawns**: no two can see each other (`pick_spawns*.py` solves for
  the largest set in default `--mode max` — ~16 is good headroom for 8–12 players — while
  `pick_spawns.py --mode duel --count 7` selects a classic 5–7 spawn duel set balancing fast
  weapon/armor recovery, zone/height spread, and soft RA/MH pressure); typical defaults are spacing ≥ ~256–288 (`320` in duel mode),
  ≥ 192 from weapons, armour and powerups, and out of flag rooms. Re-solve after any geometry change.
* **Duel spawn & comeback check** (`duelprofile.py map.bsp --png duel.png`): on compiled duel BSPs,
  measures `info_player_deathmatch` spacing/LOS, `1,000u` sound exposure, `RA`/`MH` interception and
  time-to-LOS, per-spawn walk recovery to a viable weapon + `YA`/`GA` (with weapon-race margin vs.
  the controller), and whether the trailing player can cycle `YA ↔ MH` without crossing `RA`'s
  dominant overlook (see section 3, *Duel layout, control & spawn design*, and [`qmap/DUELPROFILE.md`](qmap/DUELPROFILE.md)).
* **Exit codes vs diagnostic output**: `check.py` and `vprofile.py --check` exit 0 by default so
  `build.sh` (which runs under `set -e`) completes and prints every diagnostic section in one run
  — read their stdout headings (`PROBLEMS:`, `TRAPS:`, `BLIND POCKETS:`, `NARROW PASSAGE`, etc.)
  rather than relying on exit code alone. Conversely, `collide_cmp.py` and `itemcheck.py` signal
  failure via non-zero exit code.
* **Connectivity**: every spawn reaches every other; every item reachable. **Unreached floor**
  is reported at every height: crate tops and decoration are expected (say so), anything else
  is a bug.
* **Traps**: every reachable spot has a walk/jump/swim route back to the spawns (no one-way drops
  into dead pits; `*lava*`/`*slime*` basins are excluded from walkable floor, and `*water*` pools
  connect upward onto ledges within `≤ 32u` of the waterline).
* **Blind pockets**: reachable floor with only one way in or out, no item and no spawn, and
  geodesic depth greater than its opening width (`check.py` on the grid, and `vprofile.py --check`
  on the real player hull so prism-sealed halls are caught too). Either open a second exit, shorten
  the alcove, or put a deliberate reward in it.
* **Floating structural solids**: `check.py` (`check_floating_solids()`) warns (`FLOATING SOLIDS:`)
  when a structural solid component has an exposed air bottom face (`z0 > BOT`) and is neither
  grounded nor bridged laterally to a wall — catching undercut piers as well as completely
  unanchored mid-air slabs. In arena and SP modes it checks `mat=None`, pillar parts
  (`pillar`/`pbase`/`pcap`), and slab mats (`bridge`, `canopy`, `overhang`, `perch`; wall-bridged
  or pier-supported slabs pass automatically via the 3D support pass). Use `mat='float'` (wired into
  `template/_core.py:textures()`) to opt out an intentional mid-air void island in any mode, or
  `--mode race` (which skips slab mats while still flagging unanchored `mat=None` and pillar parts).
  Shallow (`< 64u`) `mat=None`, `canopy`, and `overhang` drops attached flush across their top to a
  supported solid ceiling are allowed as decorative ceiling coffers. Physical `'lamp'` ceiling
  fixtures remain non-load-bearing for structural support and are checked separately in all modes
  to verify every cell sits flush beneath a solid non-sky, non-lamp ceiling (flagging mid-air,
  open-sky, and oculus-straddling lamp brushes as `FLOATING SOLIDS` with `mat=lamp`).
* **Fixture backing & placement (`check.py`)**: verifies full-footprint solid non-sky backing behind
  every `func_button` push face (both touch and shootable, catching floating or overhanging switches
  under `runtime mechanics`), checks `panel()` decals (`PANELS:`) against flat ceilings, exact
  `sloped_ceils` planes, grid solids, and `prisms` as well as continuous solid non-sky wall
  backing behind one broad face (catching banners spanning doorways or floating mid-air unless
  `freestanding=True` is passed on `panel()`), and flags `arch_door(..., trim=True)` rings
  (`ARCH TRIMS:`) that protrude above walkable upper floors.
* **Sky curtains & cross-team symmetry**: `check.py` warns (`SKY CURTAINS:`) when a `sky=True`
  carve or `oculus()` borders taller adjacent air without a solid lintel lip (matched by
  `texcheck.py`'s `sky-curtain` check on `.map` and compiled BSPs; legitimate perimeter skybox
  walls sitting atop solid parapets up to a sky courtyard are allowed). Under `SYM` `'mirror'` or
  `'rotate'`, `check.py` also warns (`TEAM SYMMETRY:`) when paired `TEAM_PAIR` or `blue*`/`red*`
  room or doorway themes leak onto the opposite team's half.
* **Prism separation**: distance from every `prism()` obstacle footprint to every other prism,
  `fill()` rect, and wall at walkable height (`check.py`, fails below 64; configurable via
  `--min-prism-sep N`). Walkable `'bridge'` slabs are skipped; `kind='stair'` prisms group into a
  staircase component and are allowed flush contact with backing walls, upper landings, and
  `kind=None` structural walls (`curved_wall`, `rotunda`); wall-attached structural prisms
  (`chamfer`, `diag_wall`) are allowed flush contact with their mounting wall; freestanding prisms
  (pillars, cover blocks) must stay clear of every solid — so when wrapping a spiral prism stair
  flush around a central column, pass `kind=None` (e.g. `cylinder(..., kind=None)`) rather than
  the default `kind='pillar'`. Because an axis-aligned 32×32 player
  box loses effective width against angled facets, keep `≥ ~80u` radial clearance between
  concentric curved walls so `vprofile.py --check` (`--min-passage 64`) stays clear too.
* **Stair feet, stair/ramp walkability & `diag_ramp` continuity**: the floor in front of every stair's
  bottom step must be clear across its full width — catches stairs running into a pillar or a wall
  stub. `check.py` also enforces the 32-wide hull footprint on steps (3 grid cells clear to higher
  floor + `> 56` behind a riser), walks each flight recorded in `stairs` and each axial ramp recorded
  in `ramps` foot → top and back (reporting `BLOCKED STAIRS` / `BLOCKED RAMPS` when a flight or ramp
  cannot be climbed, has its stand-in overwritten by a later `carve()`, or detours beyond
  `2 × (length + 64)`), and checks every `diag_ramp`'s foot (`z0`) and head (`z1`) for continuous
  floor support and headroom (reporting `DIAG RAMP CONTINUITY` on unintended jump-gaps unless
  `gap_ok=True`).
* **16-unit slots & deceptive sub-hull vertical openings**: 16-unit horizontal gaps a player can
  see but not fit into (a notch between a stub and a step), plus wide (`>= 48u`) vertical openings
  in the deceptive `38..56u` band (`DECEPTIVE VERTICAL OPENINGS` in `check.py`, `VERTICAL OPENING`
  in `vprofile.py --check`, including step/water-lip-to-soffit overhang pinches and sloped
  ceilings; `vprofile.py`'s 5-point sub-cell hull-0 stencil guarantees `>= 8u` (`> 6.5u`) walls at
  any offset and `> 3u` (`>= 4u` on integer grids) grid-line-straddling partitions, while thinner
  walls strictly between samples (e.g. `<= 6u` inside a cell or `<= 2u` on a grid line) may be
  missed) that look passable in hull 0 but block Quake 1 hull 1 — raise headroom to
  `>= 64u` if passable, or pull the lintel/sill to `<= 36u` so it clearly reads as a sight/grenade
  window.
* **Items**: clear floor margin (QW servers drop items whose box starts in solid), not on a step
  edge, not on a spawn, and clear of teleporter source triggers/pads (including the `16u` rim collar
  on `tele_pad`/`tele_pit` and `tele_gate`/`tele_recess` outer frames) and destinations (`64×64`
  `dmspot` footprint in Q2, `32×32` landing hull in Q1). **Perches** must need the hook (not reachable with a plain jump).
* **Race mode (`--mode race`)**: for directed movement courses (`MODE = 'race'` in `_core.py`),
  `check.py map.json --mode race` and `vprofile.py map.bsp --check --mode race [--race-max-gap 256] [--rj]`
  replace mutual-spawn connectivity with directed `start → checkpoint → finish` segment checks
  (from in-BSP `race_route_start`/`race_route_marker` entities, sibling `<map>.route`, or JSON
  `race_routes`), allow clustered start spawns and intentional one-way drops while still catching
  unprotected dead pits (`TRAP`) and broken reset teleporters, and exclude 1-exit start/finish
  rooms from blind-pocket false positives. Stay within `±4096` world coordinates for default
  QuakeWorld servers (larger extents require `sv_bigcoords 1`), and use `BSP2=1 bash build.sh`
  when a large map hits BSP29 clipnode or geometry limits (see section 3, *Race map design &
  KTX `/race` workflow*; `vprofile.py`, `render.py`, `texcheck.py`, `itemprofile.py`,
  `duelprofile.py`, `combatprofile.py`, `trafficprofile.py`, and `ctfprofile.py` all read
  BSP2/BSP2rmq natively).
* **Single-player mode (`--mode sp [--gravity 800]`)**: for vanilla Quake 1 single-player maps (`MODE = 'sp'` in
  `_core.py`), `check.py map.json --mode sp` and `vprofile.py map.bsp --check --mode sp` validate
  directed `info_player_start` → `trigger_changelevel` progression independently across Easy,
  Normal, and Hard, co-op spawn reachability, elevated mid-air / low-gravity / water-drop SP spawns
  and elevated `info_teleport_destination` drops (using `--gravity` when supplied, vanilla
  `world.qc`'s `e1m8` `sv_gravity 100`, or default `800`; scaling SP vertical jump climb
  `v0^2 / (2g)`, ceiling-clipped jump arcs, horizontal gap reach, and vertical button/trigger jump
  bounds by `sv_gravity`, preserving QuakeC's `+27u` Z offset and drop-shaft triggers/teleporters,
  and emitting fall-height/water notes while still rejecting clipped, void, lava/slime, and lethal
  `trigger_hurt` drops), `trigger_hurt` hazard modeling (`dmg` defaults to `5` per vanilla QuakeC
  `triggers.qc`; `dmg >= 100` — lethal for a 100 HP player with no armor — excludes floor
  nodes/transitions/drops using Quake's ±2u vertical touch margin and supports
  `killtarget` removal & skill flags without blocking weapon LOS, while non-lethal `dmg < 100`
  remains traversable and emits an SP note when reachable),
  lock-and-key / target-targetname / `trigger_counter`
  / targeted `func_plat` / pre-key one-way drop softlocks (including horizontal run-off drop
  trajectories through mid-air non-exit triggers with landing-floor exit-reachability validation so
  deep drops with return paths pass while triggers over lava/void or dead pits stay flagged),
  lock-and-key / locked-door bypass integrity in `check.py --mode sp` (sealing each Silver, Gold,
  or target-locked `func_door` group in turn and reporting hard `sp_problems` when both opposite
  sides of a Silver/Gold key door are reachable without unlocking it, and advisory `sp_notes` for
  targeted-door bypasses or exit-only one-way-drop bypasses — read `SP NOTES` each build so real
  leaks around button/trigger-opened doors aren't missed, and opt out intentional shortcuts per-door
  via `door(..., allow_bypass=True)` or globally via `--allow-lock-bypass`),
  bounded event-order / state search
  detecting multi-key wrong-order stranding (when an optional or out-of-order same-color key door
  consumes a key needed to reach the exit, or when picking up the wrong key of the same color
  first — whether differently wired or separated across a removable bridge — blocks the needed key
  under QuakeC's one-key-per-color inventory rule) and
  return-trip stranding after irreversible one-way bridge removal (`func_door` removed via
  `killtarget` or `wait < 0` `target` on the far side when the exit requires crossing back;
  crossing and boarding windows are evaluated with a unified `320 u/s` delay + door-motion
  timing check combining trigger/relay `delay`, door `speed` and travel geometry — covering
  short- vs. long-delay bridges, deferred delayed removals behind button-opened gates, below-floor
  `wait < 0` rising lifts, slow-retracting horizontal bridges, and `func_door` ferry platforms;
  avoidable removal triggers that still leave a valid route emit a best-effort advisory note under
  SP notes when detected from an explored pre-exit state, since non-destructive SCC progress is
  collapsed eagerly and expansion stops once the exit is reached), standalone BSP wiring warnings,
  **hull-1 (`32×32×56`) and hull-2 (`64×64×88`) monster clearance** (including compiled `m['h'][2]`
  clipnodes, `droptofloor`, `monster_fish` in water, crucified zombie solid-wall backing within
  `16u` behind facing in `check.py`, and same-skill
  overlaps while permitting disjoint-skill monster and item swaps — plus a second `deathmatch > 0`
  item-overlap pass (`spawnflags & 2048`) and advisory key/sigil/key-door `2048` notes in
  `check.py --mode sp` whenever `info_player_deathmatch` spawns are present, plus a per-skill
  monster HP vs. non-secret usable ammo damage ratio budget audit), intentional one-way drops vs.
  dead pits (`TRAP`), and secret-alcove blind-pocket exemptions (`trigger_secret` and
  `func_door_secret`). See section 3, *Single-player map design & vanilla Quake 1 workflow*.
* **Episode chain, hub & packaging (`qmap/episode.py`)**: for multi-map SP episodes, run
  `python3 qmap/episode.py check episode.json --source bsp` (or `--source json` pre-compile) to
  verify every `trigger_changelevel` resolves to a built map, catch orphan maps and dead ends,
  validate `start.bsp` hub entities (`info_player_start2`, `trigger_setskill`, `func_episodegate`,
  `func_bossgate`, `item_sigil`, and hub DM spawn coverage when sibling maps include DM spawns),
  audit per-skill monster HP vs. non-secret usable ammo ratios (standalone Map 1 vs. carryover Map
  2+ bands), and surface pistol-start fallback notes; package with
  `python3 qmap/episode.py package episode.json --out dist --format dir|pak`. See section 3,
  *Multi-map episodes & hub campaigns*.
* **Routes** (`routes.py`): measure every distinct run between the flags with `--run`. Reports
  units and seconds at `320 u/s` (real carriers in our demos) and `460 u/s` (a solo hook run) on
  QuakeWorld JSONs, or `300 u/s` (walk) and `650 u/s` (grapple, best case) on Quake 2 JSONs.
* **CTF route independence & hook/walk travel** (`ctfprofile.py map.bsp --png-dir figs/`): on
  compiled CTF BSPs, checks bidirectional flag-to-flag time with **hook off** (walk/jump/tele/pad/swim)
  and **hook on** (grapple swings/climbs), counts visually independent (LOS-separated) midfield
  routes, tests whether a single standing defender can watch every crossing, and reports flag-room
  exits and flag sightlines (see section 3, *CTF layout & route structure*).
* **Sightlines** (`sightlines.py` on JSON, `combatprofile.py` on compiled BSP): a clear line the
  length of a route is usually a problem. On Circuit the first blockout had a line down the whole
  north arc; staggered rooms and offset lanes cut the longest to ~2,100 units within one half.
  Use `python3 qmap/combatprofile.py map.bsp --ref duel|large --png map.combat.png` for true 3D
  sightlines across diagonals and elevations, per-cell overlook asymmetry (kill boxes vs.
  oppressive perches), and disengage time-to-cover heatmaps (plus `--diff b1.bsp b2.bsp` between
  layout builds). Match `--ref` to map scale: use `--ref duel` for compact 1v1 / small FFA maps
  (`~1,080k–1,600k` sq u), and `--ref large` for Clan Arena 6–12, 4v4 TDM, and larger multi-player
  maps (`~1,400k–4,710k` sq u; running `--ref duel` on 3,000–4,200k CA maps trips sightline and
  overlooked-by bands from size alone). See [3D combat exposure](qmap/COMBATPROFILE.md).
* **Pacing** (`contact.py`, CA / RA2 / team modes): compare the spawn spread against a map the
  group likes. Works on Q1 and Q2 generator JSONs (`300 u/s` walk timing and `game: q2` header on
  Q2) as well as compiled BSP29/BSP2/BSP38 maps (e.g. `python3 qmap/contact.py q2dm1.bsp`), with
  automatic per-arena grouping and `--arena N` filtering for multi-arena Rocket Arena 2 maps.
* **Quake 2 mode profiles** (`qmap/q2modes.py map.bsp --mode duel|tdm|ffa|ra2|instagib|freezetag`):
  checks compiled Q2 BSP38 maps against mode-specific entity, spawn-count/spacing, and Quake 2 reference area
  targets (OpenTDM, OpenFFA, OpenRA2 `arena` keys, Instagib rail-only sightlines via
  `combatprofile.py --instagib`, and Freeze Tag thaw spots & grapple routes).
* **Visual-pass collision audit** (`collide_cmp.py old.map new.map`): the old "zero collision
  change" rule protected three real things — keeping the playtested layout intact, preventing
  movement snags from solid detail, and catching silent contents changes (retexturing to `clip`,
  `sky*`, or `*liquid` changes what rockets and players hit). You don't need zero change to protect
  all three; you need changes to be **bounded, snag-free, and declared**:
  - **Pure texture / lighting builds** (such as texture touch-up rounds): `collide_cmp.py` must
    **exit 0**.
  - **Visual passes with decorative architecture**: small, gameplay-neutral solid additions are
    allowed — raised item plinths/daises (keep a single step `≤ 16` units since QW's step height
    is `18`, or build steps onto it so pickups don't become jumps), column bases and capitals,
    door/arch frames, buttresses, wall reliefs/statues/niches, railings, skylight beams, and
    cupolas. Structural layout changes (rooms, connections, main floor heights, routes, major
    cover) still belong in layout rounds.
  - **Solid vs. non-solid boundary**: substantial detail within player reach (plinths, column
    bases, statues, sturdy frames) should usually be **solid** so players don't walk or shoot
    straight through solid-looking geometry — *provided* active strafe lanes stay smooth at player
    height (`0..72` units: recess wall ornaments, and avoid protruding pilasters, 16-unit notches,
    catch-lips, or squeezes). Keep thin surface trim, plaques/banners, low-profile detail along
    tight lanes, and light out-of-reach filigree/cornices **non-solid** (`func_detail_illusionary`,
    never with `*` or `sky*` textures) so they can't snag jumps or block rockets; structural
    overhead beams and arch lintels (`≥ 96` units above floor) may be solid when you want real
    cast shadows and solid rocket collision.
  - **Audit and re-verify every collision change**: run `collide_cmp.py` on every visual build and
    verify that every reported diff corresponds to a declared addition (any undeclared diff —
    especially hull-0 projectile, sky, or liquid contents — is a bug to fix). **List every
    intentional collision change by location** in the build notes so the human knows what to
    re-test, and **re-run the full check suite** whenever collision changes: `check.py` (traps,
    pockets, 16-unit slots, stair feet, prism separation, item margins & prism footprint clearance,
    and spawn sightlines — re-solving spawns if needed), `vprofile.py --check` (real 32×32×56
    player hull: narrow passages, traps, pockets, items in solid or dropping through slabs,
    unreachable items), plus `itemprofile.py` / `sightlines.py` if
    pickups or major sightlines moved.
  - **Reading `collide_cmp.py` output**: check the exit code, not just the first stdout line — it
    compares both the player hull (hulls 1/2) and hull 0 (projectile solid, sky, and
    water/slime/lava contents), so stdout can say "collision identical" on the player pass while
    `PROJECTILE COLLISION DIFFERS`, `SKY CONTENTS DIFFER`, or `LAVA CONTENTS DIFFER` on a later
    pass takes the exit code to 1 (`echo $?` or run under `set -e`). It counts every brush qbsp
    puts in the world hulls — `worldspawn`, `func_group`, `func_detail` / `func_detail_wall` /
    `func_detail_fence`, plus `func_detail_illusionary` liquids/sky and
    `func_illusionary_visblocker` `clip`, with face textures read for contents — and prints a
    `note:` line accounting for every ignored brush. Gotcha 31 has the full solidity rules —
    several are not what you would guess.
* **Brightness**: `views.py` prints an overall safe-camera mean for each build to stdout;
  per-view means appear on tile captions and in `--report` JSON. Unsafe cameras are excluded.
  Compare with the group's maps using the same explicit render settings.
* **Texture/visual lint**: `python3 qmap/texcheck.py map.map --bsp map.bsp --report lint.json`
  checks local wall-course/U seams (use `--seamless-texture GLOB` to skip patternless solid/metal
  wall textures), 64u `*` portal centers, `func_plat` / auto-discovered `inlay()` & vertical
  `panel()` decals (via companion `<NAME>.json` or `--json`; opt out repeating floor/wall surfaces via
  `inlay(..., seamless=True)` or `panel(..., seamless=True)`) / `--panel-texture` (horizontal, vertical, or angled) fractional
  panel tiling, `panel()` `tex_px` width matching, and inlay/panel UV
  origin alignment (`panel-tile-fraction`), uncontained vertical liquid faces (`uncontained-liquid`),
  leftover `bk_*` / `*_bk` blockout textures mixed into custom-textured maps (`leftover-blockout`),
  WAD textures, illusionary liquid/sky contents, sky overlays/curtains, compiled pitch-black
  standable floor samples (`dark-floor`), and advisory compiled vertical-wall lightmap percentiles
  (`wall_lighting`, plus opt-in `--wall-dark-threshold N` for `dark-wall` findings).
  `TEXCHECK=1 bash build.sh` adds advisory lint to the template build; pass extra `texcheck.py` CLI
  options via `TEXCHECK_FLAGS` (e.g. `TEXCHECK=1 TEXCHECK_FLAGS="--seamless-texture *bronze* --strict" bash build.sh`,
  forwarded safely without shell glob expansion in both Q1 and Q2 builds). With `--strict`, any
  non-ignored finding makes `build.sh` exit 1 — on Q2 this happens before packaging (after clearing
  any previous `.pak`), so no `.pak` is written. Review `NOT CHECKED` coverage and intentional seams.
  See [texture lint](qmap/TEXCHECK.md).
  `check.py` also automatically prints a `LEFTOVER BLOCKOUT TEXTURES` warning on every `build.sh` run
  (Q1 and Q2) whenever a custom-textured map leaves default `bk_*` / `*water_bk` / `sky_bk` blockout
  textures on movers (`plat()`/`door()`/`button()`/`secret_door()`), `EDGE_TEX` / `arch_door(..., trim=True)`,
  wall lamps (`fixture_tex()`), liquids, decals (`panel()`), inlays, or teleporter fixtures.
  Visual passes should rename textures rather than repainting `bk_*` names in place (repainted `bk_*`
  names read as leftover blockout to both tools; use `--ignore leftover-blockout` in `texcheck.py` if
  keeping `bk_*` names intentionally or testing a mixed WIP blockout).
* **Player-hull check** (`vprofile.py map.bsp --check`, run by `build.sh`, v3.1): connectivity,
  one-way traps, **narrow passages** (`--min-passage`, default `64` effective width = `32` units
  to spare on axial walls, reporting `(x, y, z)` and the two opposing solids), **blind pockets**,
  **item hull-1/hull-0 solid clearance & slab drop-through** (catching items trapped in hull-1
  solid, clipping hull-0 geometry, lacking floor support, or embedded in a solid slab and dropping
  through to a lower floor — reported as `authored base z -> landed floor z, <N>u drop`, and
  excluded from unreachable-item notes so slab-embedded items aren't misreported as perches),
  **push-pad landing accuracy** (comparing each simulated `trigger_push` landing against the
  destination in the companion JSON `pushes`, flagging misses more than `64` units away or on
  another floor), **blocked stairs & axial ramps** (walking each flight in companion JSON `stairs`
  and each axial ramp in `ramps` from foot to top and back on the floor graph, reporting
  `BLOCKED STAIRS` / `BLOCKED RAMPS` when there is no walk path or the path exceeds
  `2 × (length + 64)`), **`diag_ramp` head & foot walk-continuity**
  (verifying hull-0 floor support across the full walkable width at `z0` and `z1` plus walk-only
  foot ↔ head connectivity on companion JSON `diag_ramps`, so running-jump `'gap'` edges cannot
  silently mask an unintended corner drop unless `gap_ok=True`), and unreachable items on the compiled map's
  **real collision** with a 32×32×56
  player (walk, jump, gaps, drops, water swim, lifts, teleporters, pads; no rocket jumps). It is the authority on
  whether you can get somewhere and back: `check.py`'s grid treats the player as one 16-unit cell,
  so it cannot see a gap narrower than 32 next to an angled brush, a tight pinch between two solids
  where a 32×32 body barely fits, or a ceiling that catches a player still half on the step above.
  Hook-only perches and thin-edge/clip item support are listed as notes, not errors.
* **Height** (`vprofile.py map.bsp --targets [--ref duel|large|q2duel|q2dm|auto]`, run by `build.sh` with
  `--ref "$VPROFILE_REF"`, defaulting to `_core.py`'s `REF` or `auto`): each measure against the
  selected reference range (five compact QW duel classics, ten larger QW classics, nine Q2 duel
  references, or three Q2 DM/TDM references in `gallery/profiles/q2_refs.json`) — `ok`, `LOW`,
  `HIGH`, or `ok+` (past the range in the good direction). Works on any BSP29/BSP2/BSP2rmq or Q2
  BSP38, so you can profile a map the group names as a reference. `--json` writes the numbers;
  `--png FILE` or `--png-dir DIR` writes a height map.
* **Look at it side-on** every layout round: `section.py map.json out.png y=0 x=1200` (slices;
  floor you can stand on in white, air coloured by height, items and spawns near the cut) and
  `iso.py map.json out.png cut=200 cut=470 view=sw` (an isometric cutaway, one panel per cut
  height).

---

## 6. Textures (all original, generated in code)

* Generate RGB procedurally, then **quantise to the Quake palette**. Fullbright (glowing)
  colours are palette indices **224–254**; assign them directly for strips, lamps, glows. There
  is **no bright green fullbright**.
* **Palette traps**: dark greys come in two families — 0–15 neutral, 32–47 blue-grey; a "neutral
  charcoal" quantises blue (`neutralize()` in Bastion's generator). Low-saturation noise turns
  into **green or purple specks**. **There is no cream or ivory**: pale marble goes pink or grey
  under nearest-colour quantising. `qmap/fsq.py` (error diffusion over the grey and warm ramps)
  mixes them into cream — use it for stone, plaster, wood; **never for saturated colour** (reds
  speckle). For mixed textures (glazed tile set in sandstone) diffuse the stone and quantise the
  tile to nearest colour through a mask (`examples/ctf_circuit/texgen_citadel.py`).
* **Look at the quantised PNG**, as a contact sheet, before building. Then look at the in-game
  result: the light changes it again (Pompeian red read as muddy brown under lamplight).
* **Size textures to the object**, **anchor them to the object** on both axes: boxes and columns
  from their own corner and top (a column built from several brushes uses the whole column's
  corner); plates and medallions from their own rect (`inlay`, `stand`); wall stone from the
  room's common course origin (`ZONE_FLOOR + 32`), above and below strips. When carving sunken
  trenches or lift pits inside a room, reuse the parent room's `primary=True` theme (or align
  `ZONE_FLOOR % 128`) so `texcheck.py` doesn't report wall-course mismatches between sub-themes
  sharing a stone texture. Keep custom stair riser textures (`textures('stair', ...)[2]`, e.g.,
  `step_riser`) **`16px` tall** (such as `16×128` or `16×64`, matching `bk_riser`'s `16×32`): a
  `32px`-tall riser texture shifts out of phase every other `16u` step and triggers `texcheck.py`
  `wall-course` findings under `TEXCHECK=1`.
  **Floor patterns: centre them on the room** (`FLOOR_OFFSET`) — a pattern starting at one
  wall leaves a stray band along the other, and a pattern cut across a platform reads as an
  error; give platforms their own fitted texture.
* **Light strips that change level** must meet the strip in the room above and below at every
  corner. `strip_ramp` (floor + offset) works when the stairwell's walls line up with the rooms;
  when a neighbouring wall meets the stairwell part-way up, start the climb before the stairs with
  `strip_ramp_pos` (Circuit's cellar stairs). Both `strip_ramp`/`strip_ramp_pos` and explicit
  `carve(..., strip=...)` take precedence over the room's wall grammar (so they still emit glowing
  strips under `'ashlar'`, `'ribbed'`, `'courtyard'`, or `'fortress'` unless removed). Clamps every 32: shift
  strips by half a clamp (`STRIP_SHIFT`) when clamps should land on step corners.
* Pictures (`panel`): emblems and banners on non-solid panels, the right way round from both
  sides; size them about two thirds of first instinct.
* **Break wall-band monotony by grammar, not just hue.** Swapping textures while keeping the same
  `kickplate / wall / glowing strip / cornice` recipe in every room makes maps feel structurally
  identical. Reach for `grammar='ashlar'` (unbroken masonry), `grammar='ribbed'` (vertical
  structural bays + non-glowing girder band), `grammar='courtyard'` (raw rock/plaster faces), or
  `grammar='fortress'` (open-sky masonry courtyards with kickplate, pilasters, sills, and sconces
  but no ceiling cornice)
  where rooms don't want continuous neon trim, and reserve fullbright strips for intentional
  sightline guides, ramps, or team-half coding. Build value contrast between floor, lower dado,
  upper wall, and selective focal accents so shapes read clearly even without `.lit` color.
* **Water and lava textures**: `ericw-tools qbsp` assigns liquid contents strictly from the prefix
  right after `*` — `*lava*` → lava, `*slime*` → slime, any other `*` → water — so always lead
  liquid names with the content type (blockouts use `*water_bk` and `*lava_bk` in
  `template/texgen_blockout.py`; naming a blockout lava `*bk_lava` compiles as water and trips
  `collide_cmp.py` when renamed later). For custom visual passes, build water from dark-to-mid
  layered `fbm` ripples (`tex_water()` in `qmap/texgen_cistern.py`), and give lava strong contrast
  between cooled dark crust and bright orange/yellow fullbright veins (warm fullbright palette
  indices `224–243` and `247–254`, skipping the blue/cyan fullbrights `244–246`);
  remember `*` turbulent faces tile at 64u in world space and ignore `texinfo` shifts (gotcha 25).
* **Original look, not off-limits categories** — give each map its own synthesized textures,
  material palette, lighting mood, and room-by-room identity, and still pitch 3–4 concrete, equally
  viable style options (without marking one as recommended or default unless asked) for the human to
  pick from. Don't veto a broad theme category (gothic stone, industrial
  base, runic lava foundry, temple, etc.) just because a gallery or earlier map already used it:
  original Quake built dozens of memorable, distinct-looking maps out of only a handful of visual
  themes.

---

## 7. Lighting

* ericw `light` with `-extra4 -minlight 5 -minlight_dirt 0`; floors get their own minlight.
* The human's eye is the reference. `render.py` loads companion `.lit` colors and exposes
  ezQuake gamma, contrast, lightmode, and modulation; see [preview calibration](qmap/RENDERING.md).
  Match the client's settings explicitly (for example `--gamma 0.5 --contrast 1.2`) and measure
  preferred maps again with those settings. The old monochrome `**0.55` fit and its ~45–60
  target band are historical, not universal defaults. Our group's preference remains
  "as dark as gameplay allows; no black floors; not fiesta-bright."
* For a visual pass, `views.py new_bN.bsp diff.png --before old_bN.bsp` renders the same
  camera list on both builds. Camera-in-solid and near-clip warnings appear on stderr and
  in red on sheets; `--strict-cameras` refuses unsafe views rather than saving misleading
  comparisons. See [camera lists and diff sheets](qmap/RENDERING.md#shared-cameras-and-safe-sheets).
* **Design for contrast and dynamic range — mean brightness alone hides flat lighting.** A
  uniformly medium-bright room (`p10=70, p90=85`, mean `78`) and a crisp, dramatic room
  (`p10=25, p90=135`, mean `78`) report the exact same mean brightness, yet the first looks
  washed-out and featureless while the second gives players instant depth and silhouette contrast.
  `render.py` and `views.py` report non-sky Rec.601 luminance percentiles (`p05/p10/p50/p90/p95`),
  dynamic range (`p90 - p10` and `p90/p10` ratio), camera-to-camera mean spread across rooms, and
  gamma/texture-independent **lightmap** contrast and walkable-floor shadow percentiles
  (`lm range`, `floor lm p05`, `lm<4%`). Flags are calibrated strictly outside the 15-map classic
  QW spawn-eye envelope in `gallery/profiles/render_refs.json` (0/105 classic false positives):
  `[FLAT]` (compressed lightmap spread, `lm_range < 30` and ratio `< 1.4x`), `[WASHED-OUT]`
  (elevated lightmap shadow floor `lm_p10 >= 150`, `lm_mean >= 180`), and `[SHADOW-FLOOR]`
  (unreadable near-black floor lightmap pockets `floor_lm_p05 < 3` or `>= 6%` `< 4` — distinct
  from `texcheck.py`'s compiled-BSP `dark-floor` check at `lightmap <= 0`).
* **Build pools of light, not uniform grids.** Don't blanket every room with identical
  `room_lamps(..., step=256)` brightness. Anchor stronger pools over combat hubs, item stands,
  stairs, and junctions while letting peripheral walls, ceiling vaults, and recessed corners drop
  into readable shadow (`FLOOR_MINLIGHT` protects walkable footing without flattening wall
  contrast). Mix overhead pools (`wait 0.75`), localized low sconces (`TORCH_LIGHT`, `wait 1.2`),
  skylight/sun shafts (`sky=True` / `oculus` + `_sunlight`), and dimmer connecting passages so
  both within-view range (`p90 - p10`) and room-to-room mood spread stay strong without creating
  pitch-black floor pockets.
* **Material changes brightness**: pale marble needed the global lamp scale cut by a third to
  sit with the other maps; black-painted walls needed lamps raised. Re-measure after a visual
  pass, not only after layout changes.
* Tall rooms need stronger ceiling lamps; hang them 40 below the ceiling (no glare pool on it).
  Free-standing columns get unlit faces under a lamp directly above — light the lanes beside them.
  **Wide rotundas (`r >= 256`) need a perimeter light ring** (e.g., 6–8 `point_light()` entities
  around `~60–70%` of the radius at mid-height, and a second upper ring on tall shafts): central
  lamps or sky oculi alone fall off to near-black compiler minlight on the outer curved walls
  while `FLOOR_MINLIGHT` hides the drop on floors. Check `texcheck.py`'s advisory `wall lighting:`
  percentiles (or `--wall-dark-threshold`) after lighting builds.
* Lamp colour carries mood; **team colour lives in textures and fullbright strips**, not in
  coloured lightmaps (not every client loads `.lit`).
* **Lava and water basins need explicit lights**: `*lava*` renders fullbright in-engine and in
  `render.py`, but it does **not** cast bounce light onto surrounding stone or grates by itself —
  place warm orange-amber `light` entities via `point_light(x, y, z, value, color='1 0.45 0.15')`
  (or a 6-tuple `(x, y, z, value, wait, color)` in `lights`) along lava channels,
  beneath grated bridges, and inside lava-fall recesses so nearby geometry picks up real molten
  underglow. Give deep underwater tunnels subtle cool-tinted fill lights so submerged navigation
  stays legible without washing out the room above.
* **SP maps (`Ironwail` / `QuakeSpasm` / `vkQuake`):** render SP previews with `render.py`'s
  defaults (`--gamma 1 --contrast 1`; the `lm`/floor stats are gamma-independent either way).
  Lower `FLOOR_MINLIGHT` to `14–20` (instead of multiplayer's `30`) so dark stone alcoves keep
  dramatic Quake 1 contrast while `views.py`'s `floor min lm05` stays clear of `[SHADOW-FLOOR]`,
  and use warm/cool room transitions and spotlights to guide players toward keys, switches, locked
  gates, and exits.
* **Sky** is a texture on a ceiling; in CTF the **grapple sticks to sky**, so keep sky out of
  reach or accept it as an anchor.

---

## 8. Gameplay lessons

* **Stairs**: avoid jagged 16-unit zigzag side treads on open flanks (they look messy and snag
  movement) — use broad wall-to-wall steps, walled stairwells, clean plinth flanks, or ramps. Keep
  bottom steps from poking into doorways and leave clear floor across the stair foot. A stairwell
  opening must run at least one step past the bottom step — ending an overhead slab flush with the
  bottom step is not enough, because a 32-unit player hull on a 32-unit step has zero room to rise
  from step 1 to step 2 (everywhere else either the head hits the slab or the feet hit the next
  riser).
* Leave ≥ 64 behind cover near doors (32 = exactly a player, reads as blocked); no 16-unit notches.
* **trigger_push replaces velocity, and its `speed` key is in tenths** — id QC and KTX set
  `velocity = speed × 10` (capped at `sv_maxvelocity`, 2,000 u/s), so a raw entity key of `70`
  launches at 700 u/s while `700` sends the player out 10× too strong. Angle the push (pitch
  about −60 to −80) for jump pads. `jumppad()` in `template/_core.py` takes launch speed in u/s
  and writes `speed / 10`, or omit `speed` (and optionally `pitch`/`yaw`) to compute it from the
  destination and pitch. The solver does not inspect map geometry and assumes the destination is
  near the target ledge edge — if the destination sits back behind a solid ledge lip, pass
  `setback=<units>` (distance from the destination back toward the pad to the ledge edge) or a
  steeper `pitch`, and let `vprofile.py --check` have the final say on compiled geometry (it
  compares each pad's simulated landing against the companion JSON `pushes` and flags misses
  > 64 u away or on another floor). Steep auto pads need roughly `(v · sin pitch)² / 1600 + 104` u
  of ceiling clearance above the pad top (where launch speed `v` is 10 × the written `speed` key,
  and 104 u covers the 48 u trigger exit plus 56 u player hull); if `vprofile.py --check` reports
  a short landing under a low ceiling, move the pad back from the ledge or reduce `setback`.
  Standalone straight-up lifts (`angle=-1` / `angles="-90 0 0"`, without an overhead redirect
  trigger) are modeled by `check.py` and `vprofile.py` via apex height and clear bordering-ledge
  step-offs; weak, ceiling-blocked, or distant lifts still fail `--check`. Use
  `push_volume(rect, z0, z1, angles, speed, dest=None)` (launch speed in u/s, no floor pad) for
  tall push shafts players can enter partway up or multi-brush vertical+redirect chains (omit
  `dest` on lower brushes of a chain and put `dest=(dx, dy, dz)` on the final brush or standalone
  shaft so `vprofile.py --check` validates the landing). Keep three engine rules in mind when
  authoring `push_volume()`:
  - **Horizontal-velocity-overwrite snag hazard**: `trigger_push_touch` replaces the player's entire
    velocity vector on every frame their `32×32×56` hull overlaps the brush. A straight-up
    `angles=-1` shaft zeros `(vx, vy)` until the player's feet clear `z1`, so placing an upward
    `push_volume()` flush (`< 32` u horizontally) beside an upper or mid-height drop-off ledge
    (`z_ledge` in `(z0 + 48, z1]`) snags walk-offs, traps players mid-air, and captures drops from
    mid-height balconies. Keep `z1` strictly below upper drop-off ledges (or set the shaft back
    `>= 32` u horizontally / enclose with walls), leave clean exit headroom (`>= 32` u above `z1`
    below the ceiling) or add an upper redirect brush on wide/tall shafts, and **prefer setback
    angled `jumppad()`s for open-air single-ledge climbs** (their 48 u trigger ends well below upper
    ledges and carries players cleanly across the lip). `check.py` warns on upward `push_volume()`s
    within `< 32` u of an elevated drop-off ledge, and `vprofile.py --check` simulates multiple
    entry offsets across each footprint (center + 4 inset edges/corners) to catch off-center eave
    clips or missed redirects while warning on wide/tall standalone `angles=-1` shafts lacking a top
    redirect or clean exit margin.
  - **`> 180` u/s vertical unground threshold**: in both QuakeWorld (`pmove.c`) and Quake 2
    (`p_move.c`, `PM_CatagorizePosition`), a grounded player is not ungrounded unless
    `velocity[2] > 180` u/s. A floor-level upward push with `0 < vz <= 180` u/s (e.g. a straight-up
    lift at `150–180` u/s or a shallow `(-30, 0)` vent at `300` u/s, `vz = 150`) stays pinned on the
    floor and slides with ground friction instead of flying (intentional horizontal `vz == 0` pushes
    and mid-air chain entries are unaffected). Use `vz > 180` u/s (typically `300–800` u/s) for any
    floor-level lift or jump pad.
  - **Gap-crossing horizontal tunnels**: a purely horizontal (`pitch = 0`) `push_volume()` spanning
    a gap between equal-height ledges sinks a few units under gravity — Quake 2 (`PM_StepSlideMove`)
    steps up `<= 18` u onto the far lip while airborne, whereas Quake 1 / QuakeWorld has no airborne
    step-up and drops into the gap. Add a slight upward pitch (e.g. `(-5, yaw)`) so horizontal
    gap-crossing tunnels clear cleanly in both Q1 and Q2.
* Liquids need texture names starting `*water` / `*slime` / `*lava` right after `*` in Q1 (packed via
  `makewad.py` using `name=path.png` pairs, e.g. `*water_bk=bktex/liquid_water_bk.png` and
  `*lava_bk=bktex/liquid_lava_bk.png` in `wad_args.txt`), or `.wal_json` `WATER`/`SLIME`/`LAVA`
  contents in Q2 (`qmap/q2tex.py` `PRESETS['water']` emits opaque `flags=('WARP',)` matching Q1;
  use `flags=('WARP', 'TRANS33')` or `('WARP', 'TRANS66')` for translucent Q2 water). Span
  `liquid()` **wall-to-wall across a sealed basin** — letting `qbsp` clip the liquid cleanly against
  solid walls, islands, and stairs rather than splitting it into partial sub-boxes that stop short of
  solid geometry and leave freestanding vertical "aquarium walls". `check.py` (`UNCONTAINED LIQUIDS:`)
  and `texcheck.py` (`uncontained-liquid` on compiled Q1/Q2 BSPs) flag vertical liquid faces bordering
  open air; pass `open_sides=('-x', ...)` or `waterfall=True` on `liquid()` for intentional
  waterfalls. `check.py`, `pick_spawns*.py`, and `vprofile.py` all read liquid contents:
  `*lava*`/`*slime*` are excluded from walkable floor and spawns, while `*water*` adds swim-out
  edges and stays off automated spawn candidates.
* **KTX CTF**: flags `item_flag_team1/2`; base spawns `info_player_team1/2` (also written as
  `..._deathmatch` for `k_ctf_based_spawn 2`); `info_player_deathmatch` are respawns *and* rune
  spots. KTX `ctf` defaults: deathmatch 3 (weapons stay), based spawn 1, hook off, runes off, GA
  on spawn. Check in game: `status1`, `status2`. KTX names demos by mode — a demo called `ca_...`
  on a CTF map is a Clan Arena game.
* **Support both hook on and hook off in CTF**: KTX defaults to hook off, yet many groups play CTF
  with the grapple on — design every CTF layout to play well under **both** settings unless the
  human explicitly asks otherwise. For **hook off**, every flag route, base exit, and core resource
  must be cleanly traversable on foot (stairs, ramps, jumps, pads, or teleporters — no
  hook-required gaps or traps). For **hook on**, size flag-to-flag runs big enough that grapple
  carriers don't score instant caps (see section 3's CTF travel band and the carrier vs. solo hook
  paces below), leave headroom and clean swing lines in mid/lanes, and account for grapple sticking
  to sky (section 7).
* **Hook-only perches** are a good optional second layer when hook is on: slabs too high to jump
  to, stocked with ammo or small health — never flags, armour, or key weapons needed with hook off.

### What real demos showed (group CA, TDM, FFA, and CTF games)

* **Clan Arena** (initial 22 CA + follow-up 39 CA demos): ~80–85% of kills are rocket, ~15% LG;
  median kill distance ~290 units (range ~190–390); first kill ~6–12 s into a round; rounds ~35–55 s
  on well-sized maps (`spinev2` 35 s, `ca_agora` 40 s, `ztndm3` 42 s, `dm6` 45 s). Oversized maps
  drag CA rounds past a minute (`ctf1` 70 s, `cmt4` 74 s). Players live on high ground when it
  exists (high-ground killers >48u above victims reach 15–26% on overlook-rich maps like `ca_agora`,
  `spinev2`, and `dm2`); open floors and pits without cover become kill zones. *These are findings
  to design against, not a layout to copy.*
* **TDM & FFA** (10 TDM + 20 FFA demos, 3,755 kills): median kill distance shrinks ~80–100 units vs
  CA (**216 u** in TDM, **195 u** in FFA vs **291 u** in CA) because players contest item rooms and
  fight with close-range recovery weapons. In TDM, RL drops to 46% while spawn/mid-tier weapons
  (SG 25%, SNG 5%, SSG 5%) drive ~36% of kills; in FFA, RL is 59% and LG 17%. High-ground advantage
  stays prominent on vertical maps (`aerowalk` 24%, `ztndm3` 20%, `cmt4` 17%, `dm3` 15%). In-play
  floor height change sits around ~98–110 per 1,000 units travelled across modes (16–18% airborne).
* **CTF**: real carriers move ~250–350 u/s; solo hook runs are much faster — don't panic about
  fast solo times. Captures convert ~1 in 5 pickups. About half of carrier deaths happen at or
  near the enemy flag: give flag rooms 2–3 exits, and keep at least one route visually separated
  from the central room (section 3, *CTF layout & route structure*, verified with `ctfprofile.py`).
  Loops let carriers kite (ctf1); a single straight spine makes mid irrelevant (ctf3); a maze with
  close flags is disliked (ctf6). Our maps: Bastion ~5,500 units flag to flag (~12–14 s for the
  group's fast runs), Circuit 6,100–7,300 by three runs (~13–16 s solo, ~19–23 s carrier pace);
  ctf1 caps took 20–21 s.
* **In a "theta" (two arcs plus a middle route)**, a cross-over through the middle can never be a
  shortcut between arcs — it adds the distance between them. Make the middle its own direct run.

---

## 9. Gotchas (each cost at least one round of feedback)

1. Wall lamps placed per cell clip into corners, hang off pillars and sit on strips — place them
   on straight runs of room wall, centred, one height per wall, clear of every strip *including
   strips that follow stairs*.
2. A kickplate stepping down beside stairs looks bad — keep it level and end it.
3. The top step of a stair is the platform's edge — texture it as a step (riser), not wall.
4. A thin sliver of wall between a strip and an opening above wants a sill trim.
5. A face exactly 16 tall at a floor edge was half dark — the minlight skin must be 16, not 8.
6. Generator scripts that concatenate parts must be **regenerated** before building (a stale
   combined file silently rebuilt the old map). `build.sh` does it every time.
7. Rebuilding a WAD from a name list can drop hand-added textures (lava!) — diff WAD contents.
8. Changing geometry breaks the spawn set — re-solve.
9. The spawn solver must consider doorway passages, or it under-counts.
10. A floor pattern cut across a narrow ledge or a platform reads as an error — fit it (inlay) or
    centre it on the room.
11. **Never estimate in prose what you can compute**: routes, timings, brightness, sightlines.
12. A stair's bottom step 16 units from a pillar: the stair runs into it. The stair-feet check
    catches it now; move the pillar off the stair's corner rather than narrowing the stair.
13. A strip that follows stairs must meet both rooms' strips **at the corners**, and a corner can
    sit part-way up the stairs when a neighbouring room's wall is offset (Circuit's undercroft
    met its stairwell two steps up). Check every corner in a render.
14. Decals and inlays must skip sky faces (an oculus is a sky ceiling over the same rect).
15. Checker: "unreached floor" used to ignore everything below 0 — fixed; re-run old maps.
16. Pale materials and dark materials change perceived brightness by a lot — re-light after a
    visual pass.
17. Three maps in a row with the same skeleton — see section 3.
18. **Wall stone misaligned beside stairs** (Strata): walls were anchored to the strip, and the
    strip climbs with the stairs, so the stone slid up the wall step by step. Anchor wall stone to
    one room-floor course origin (`ZONE_FLOOR + 32`); only the strip itself climbs. The default
    strip top (`floor + 160`) agrees with that origin modulo 128; custom strips must not reset it.
19. A ramp whose foot runs into a wall (the template's own demo): the stair-feet check catches
    ramps too. Leave 32 of clear floor in front of the low end.
20. **Camera pitch in `render.py`: positive looks DOWN**, as in Quake. A preview that "looks too
    dark" may simply be pointing at the ceiling — check the sign before blaming the lighting.
21. Stacked is not vertical (section 3): a map can have two full storeys and play flat. Read the
    route height change, not the stacking.
22. Grid cells under a prism must all be stand-ins (`'diag'`), not structure: the lamp placer saw
    a structure cell's face beside a part-covered air cell as a wall and could hang a lamp inside
    the prism. Anything that only exists as a brush (ramp, prism) needs a grid stand-in the
    writer skips. Two more ways to get it wrong, both found on the first map built with v3:
    a stand-in must replace only *air* (a prism from `BOT` once replaced the floor under its
    part-covered edge cells and leaked to the void), and prisms go *after* the carves they sit
    in (a later carve hollowed a chamfer's stand-in and lamps went inside it).
23. **The player is 32 wide and 56 tall; the grid checker thinks in 16-unit cells.** Concept C (the
    quarry) passed `check.py` and was broken in game twice: a rock column 24 units from a tunnel
    mouth (the grid saw 32), and a stair dropping into an 80-tall tunnel - standing on the edge of
    the second step, your body is already under the tunnel's ceiling and too tall for it, so you
    can't step down. The player-hull check (section 5) catches both; read it every build.
    Stairs that run down under a ceiling need ceiling > (second step's top + 56) at the edge
    (≥ `+ 64` on the 16-unit grid; exact `56u` compiles solid in `qbsp` hull 1), or the tunnel's
    ceiling raised over the bottom steps.
24. **`trigger_teleport` brushes are invisible in-client** (`ca_saddle`): a bare `teleporter()`
    leaves players walking into unmarked wall patches. Pair each teleporter with a non-solid
    framed archway (`func_detail_illusionary`, locally anchored per face — not world-aligned
    `0 0`), an animated `*` warp curtain (`func_illusionary`), a threshold floor inlay with no
    frame depth over it (not buried under the threshold; its back edge may run flush to the
    swirl's face off the 16-unit grid, as `ca_tell` does), a beacon light, and an exit landing
    pad. Exclude teleporter gates in `torches()` so wall lamps never clip behind the
    lintel. Aim every teleporter exit along a clear `>= 96u` runway (`112u` to the 32×32 hull's
    front edge from the exit center — no walls/low ceilings or overhanging `>= 48u` drops under
    QW's `300 u/s` exit kick) and keep unblocked `>= 64u` drops `>= 48u` away from the exit bbox.
    For two-way teleporters, use `tele_pair()` (or keep hand-wired exits `>= 32u` in front of the
    partner trigger face in Q1 and `>= 64u` center-to-center from `misc_teleporter` pads in Q2) so
    arrivals never touch the return trigger and trigger an infinite teleport loop (`check.py` flags
    violations in `runtime mechanics`).
25. **ezQuake ignores `texinfo` translation offsets on `*` turbulent liquids** (`ca_saddle`):
    `render.py` now matches that world-coordinate projection, retaining the texture axes but
    ignoring shifts, with a 64-unit repeat. Earlier previews could falsely center a shifted
    swirl. Align 64-wide teleporter portals so `(cx - 32) % 64 == 0` and verify the animated
    result in-client; the preview shows the unwarped surface.
26. **Multi-tier wings with ramps need per-level sub-themes (and beware the `ZONE_FLOOR` first-carve trap)** (`ca_saddle`, `ca_splitlock`): the first `carve()`
    of a theme pins `ZONE_FLOOR` and `STRIPE_Z` to that floor, so a climbing flank sharing one theme drops its
    light strip into upper floors and breaks sloped ramp strips, and a small stairwell or ramp bay carved
    before the main room silently anchors every wall band and texture course to the wrong floor. Split tiers
    into sub-themes (`wing_lo/mid/hi`) or pass `primary=True` on the main room's `carve()` (`write_map()` warns
    on stderr and `check.py` echoes `zone_floor_warnings` from `<map>.json` when another floor height in a theme covers `>= 4x` the anchored floor's area without `primary=True`). Avoid baking continuous horizontal straps into wall textures on multi-tier
    or ramped hallways, and cover horizontal-to-slope light-strip bends with non-solid junction
    collars (`func_detail_illusionary`) so the 1–2u overlay parallax step never shows as a notch.
27. **Size crate/object textures to exact height and width GCD** (`ca_saddle`): a 48-tall crate
    using a 32×32 side tile shows 1.5 squares vertically (merging into the floor with no base
    rail) and 2.5 squares on an 80-wide side. Quake WAD2 allows any multiple of 16 (`64×48`,
    `96×64`, `16×64`, `64×16`) — make crate sides exact crate height with a bottom foot rail and a
    horizontal bay period that divides every crate width (16 divides both 64 and 80).
28. **Wood palette trap (olive end of the 80–95 ramp)**: in `qmap/quake_palette.lmp`, indices
    **80–85** are olive/dark-khaki (`(19,19,0)` to `(67,55,0)`), while 90–95 are warm mid-browns.
    Exclude 80–85 from error-diffusion wood palettes (`fsq.py`) or warm timber picks up a
    greenish cast under lamplight while keeping 90–95 for rich wood tones.
29. **Redundant overlapping `carve()` calls overwrite room themes**: carving a connecting stair
    rect with the adjacent room's theme inside an already-carved room carves zero new space while
    overwriting `theme`, bleeding the neighbour's ceiling and overhang textures into the main room.
30. **Ship `.lit` alongside `.bsp` when using colored lights**: `ericw-tools light` automatically
    writes colored lightmaps to `<map>.lit` whenever `_color` lights are present (see section 7);
    copy and package `.lit` with `.bsp` while keeping gameplay/team read clear without `.lit`.
31. **What is solid to a player — and to a rocket — is not what you would guess.** `collide_cmp.py`
    follows the rules below. They were measured by compiling a 128-unit cube per flavour and
    reading the BSP, never inferred from the qbsp source — which on its own is not enough twice
    over: it states one rule in a way that reads backwards (`hint`, below), and projectile /
    liquid rules live in a different hull from player collision, so the two need different
    instruments. **Player collision** is the clipnode count (hulls 1/2) against an empty control;
    **projectile collision, sky, and liquid contents** are leaf contents in hull 0 (what point
    traces and `SV_PointContents` read). Hulls 1/2 drop every non-solid brush, so clipnodes cannot
    see a liquid at all, and treat `clip` and `sky*` identically to a wall.
    * **Solid**: `worldspawn`, `func_group`, and the whole detail family — `func_detail`,
      `func_detail_wall`, `func_detail_fence`. Detail is *not* automatically non-solid; only
      `func_detail_illusionary` is. If you reach for `func_detail` to cut vis cost, it still
      blocks players and projectiles.
    * **No player collision**: `func_detail_illusionary`, and `func_illusionary_visblocker` — a
      trap, because it passes qbsp's own `IsWorldBrushEntity()` test yet has no collision for an
      ordinary textured brush (it blocks vis only, so its face count rises while its clipnode
      count does not). Both have exceptions, immediately below.
    * **But "no player collision" is not "no contents", in both directions.**
      `func_detail_illusionary` **still makes real lava and real sky in hull 0**: qbsp converts a
      brush there to illusionary mist only when `contents.is_any_solid()` is true, so neither a
      `*` liquid nor a `sky*` face is converted — a `*lava` brush keeps `CONTENTS_LAVA` (will
      still burn you) and a `sky*` brush keeps `CONTENTS_SKY` (will still swallow rockets), while
      adding zero clipnodes. Do not put a `*` or `sky*` texture on a decal or fixture brush.
      `func_illusionary_visblocker` discards every *visible* content, sky and liquids included,
      whatever the texture says — but `clip` is an **invisible** content, so it survives in hulls
      1/2, and a `clip` brush in a `func_illusionary_visblocker` **is as solid to a player as a
      wall** (while remaining hull-0 empty so projectiles pass through). Each entity therefore gets
      its own per-hull rule; there is no one "illusionary means non-solid".
    * **`*`-prefixed faces make a liquid, not a solid.** `template/_out.py` writes `liquid()`
      pools as plain `worldspawn` brushes, so a pool sits in the same brush list as the walls and
      is only distinguishable by its texture. `!water` is a Half-Life name: here it is solid in
      both hulls.
    * **`clip`, `skip`, `sky*` and `trigger` are all solid to a player — but diverge for
      projectiles.** In hulls 1/2 all four block players identically. In hull 0 (point traces:
      rockets, nails, hitscan), `skip` and `trigger` are still `CONTENTS_SOLID`, `clip` is absent
      (projectiles pass straight through), and `sky*` writes a `CONTENTS_SKY` leaf (blocks and
      deletes the missile). `hint`, `hintskip` and `origin` have no contents in any hull.
    * **A mixed-texture brush is decided by its first face in file order.** One `*lava` face in
      slot 1 turns a whole wall into a pool; the same face in slot 6 leaves it solid. qbsp warns
      `brush has multiple face contents`, and so does `collide_cmp.py` — including when the odd
      face is `clip` or `sky*`, which are as solid as a wall to players but differ in hull 0.
      It almost always means a texture landed in a wall or floor theme slot by mistake.
      The exception is `hint` / `hintskip`: **one such face anywhere** removes the brush from the
      collision hull entirely *and* empties its contents in hull 0, whatever the other five faces
      say — so it beats liquids and sky too. qbsp's `IsHintName()` treats the two names
      identically, so `hintskip` on its own drops a brush exactly as `hint` does.
    * `func_wall`, `func_illusionary` and `trigger_*` become separate BSP models with their own
      hulls, and their real solidity is set at runtime by the progs, not the BSP. `collide_cmp.py`
      lists them in its `note:` line instead of comparing them; a map that depends on one of them
      for collision needs checking by hand.
    * **`collide_cmp.py` compares both hulls independently.** A wall retextured `clip` reports
      player-identical and `PROJECTILE COLLISION DIFFERS` (exit 1); retextured `sky*`, it reports
      player-identical and both `PROJECTILE COLLISION DIFFERS` and `SKY CONTENTS DIFFER` (exit 1).
      Because each class is compared on its own, reshaping a liquid (or sky/clip) brush buried
      inside an unchanged solid wall reports a difference nobody can feel — a conservative false
      alarm rather than a miss.
32. **Pass/fail connectivity at 32×32 is not enough (`ca_mesas_b1`).** The next order of problem
    past gotcha 23 is when connectivity still passes and the layout is still broken in play: a
    column 5 units from a hall mouth seals the hall onto the mesa while the hall stays connected at
    its far end, columns merge into an unintended wall, a 320-long empty hall becomes a blind dead
    end, or a 40-unit squeeze lets a 32×32 player pass while reading as blocked. `check.py` now
    enforces prism separation (`< 64`, `--min-prism-sep`) and empty blind pockets (`depth > width`),
    and `vprofile.py --check` reports narrow passages (`--min-passage`, default `64`) with both
    opposing solids as well as real-hull blind pockets.
33. **Sloped ceilings, trusses, perches & lamp placement order.** Always `carve()` a room up to its
    maximum ridge/crown height (`top_z`) first, add `sloped_ceil` / `gable_ceil` / `barrel_vault`
    wedges and `truss` beams inside that carved air, and call `room_lamps()` *last*. Calling
    `room_lamps()` earlier lets lamps clip into sloped roofs or trusses; placing a hook `perch()`
    under a gable eave with `≤ 56u` clearance above it (`z_eave - perch_z <= 56`) leaves zero
    standing room (`check.py` catches it via `'ceil_slope'` grid stand-ins). Also remember
    `info()`'s ramp early-return path in `_out.py` must suppress cornices under `'ceil_slope'`,
    otherwise a wall beside a ramp under a barrel vault grows a jagged stepped cornice.
34. **Diagonal ramps meeting orthogonal decks: acute `< 64u` pinches and corner jump-gaps.** Running
    a solid `diag_ramp()` obliquely into a straight platform wall creates a sharp triangular pocket
    where the ramp's side approaches the cliff wall — triggering both `check.py` 16-unit slots and
    `vprofile.py --check` narrow-passage failures — while stopping an oblique ramp short of an
    axis-aligned deck leaves part of the top or bottom edge dropping into open air (caught by
    `check.py` and `vprofile.py --check` as `DIAG RAMP CONTINUITY` / `DIAG RAMPS`). Land diagonal
    ramps onto an open platform corner (obtuse angles on both sides), meet a 45° chamfered landing,
    fill the acute wedge solidly, use `apron='head'|'foot'|'both'` to add flush triangular
    bridge-head aprons (`kind='bridge'`) — sizing orthogonal decks to reach the ramp edge's
    axis-aligned bounding box so the apron's legs meet them cleanly (both checkers pass once either
    outer apron leg meets a deck, so on an L-shaped corner verify both decks reach the bounding
    box) — use `thick=` for an elevated sloped walkway slab with clear headroom
    underneath, or pass `gap_ok=True` when a jump-gap is intentional.
35. **Continuous Valve 220 UVs on curved walls and coplanar trim faces.** Resetting `u = 0` at each
    facet vertex creates a visible vertical seam on every chord of a curved wall, rotunda, or
    circular column. Accumulate chord length around the arc (`wrap_u=True`, and `fit_u=True` on
    closed rings like `cylinder` and `rotunda` so even the closing seam wraps modulo texture
    width), keep axis-aligned structural prism faces (such as rotunda doorway jambs) on world-aligned
    `sface` so they match adjoining walls, and keep coplanar vertical side faces on multi-member
    trusses and arch trim world-aligned rather than projecting per-rafter tilted UVs onto shared
    side planes (`texcheck.py` flags tilted coplanar seams immediately).
36. **`tele_recess()` needs `>= 80u` solid wall depth and solid jambs to `±48u` from the snapped centre (`ca_viaduct_b1`).**
    Because `tele_recess()` carves a 64u-wide, 64u-deep pocket into `side` and snaps its across-wall
    centre to `32 mod 64`, placing it against a thin wall or near an adjacent room/corridor can
    silently punch through the back, jamb, floor, or ceiling into neighboring air with zero leaks —
    leaving the `*warp` curtain and frame floating in an open wall cutaway. Leave at least `80u` of
    solid wall depth behind the mounting wall (`64u` recess + `>= 16u` solid backing), solid jambs
    out to `±48u` from the snapped `32 mod 64` centre (`>= 16u` past each pocket edge; pass a
    `32 mod 64` coordinate directly or leave solid out to `±80u` from an unsnapped coordinate since
    snapping can move the centre up to `32u`), and `>= 16u` solid floor/ceiling seals. On thin walls
    where a 64u pocket won't fit, use surface-mounted `tele_gate()` instead (which still needs
    `>= 16u` of solid wall backing across its 96u frame width and up to `height + 16u` behind the
    arch crown so it cannot straddle a doorway, low wall, or open corner). `check.py`
    (`check_mechanics()`) verifies `tele_recess()` enclosure walls, `tele_gate()` backing walls, and
    room-side outer-frame / threshold-mat clearance on every build.
37. **Hull-2 monsters (`64×64×88`: Ogre, Fiend, Shambler, Vore; Dog has a `64×64×64` bbox, but clips as hull 2 like the others) need `>= 96u` headroom and wider doorways/closets:**
    a ledge or closet that clears a `32×32×56` player can still trap a hull-2 monster `allsolid`
    under a low barrel vault (`z_spring - ledge_z < 96`) or wedge it in a `64u` doorway. Keep
    headroom `>= 96u` above every hull-2 monster floor (including under vaulted/gabled eaves), make
    monster-closet doorways `>= 96–128u` wide and closets `>= 128×128×128`, and verify with
    `check.py --mode sp` and `vprofile.py --check --mode sp` (which trace real compiled `m['h'][2]`
    clipnodes).
38. **Teleport monster closets need one pad and one destination per monster to avoid telefragging:**
    in vanilla QuakeC, a targeted `trigger_teleport` activates for a `0.2 s` pulse (`force_retouch
    = 2`), warping every stationary monster touching that pad immediately — and a teleported
    monster does not get an enemy or walk off its destination until it sees the player. Sharing a
    pad warps both on one pulse, and even a delayed arrival (`trigger_relay(..., delay=...)`) onto
    a shared destination can still telefrag a monster still standing there. Give each monster its
    own `teleporter()` pad + `info_teleport_destination` (using `trigger_relay` only for optional
    wave pacing on top). Sealed teleport closets also appear in `check.py`'s `unreached floor
    cells` count by design.
39. **Vanilla QuakeC SP entity flag traps (locked doors, secret doors, zombie ambush, targeted plats):**
    a key-locked `func_door` (`key='silver'|'gold'`) must not also have `targetname`, `button`, or
    `health > 0` (`door_use`/`door_killed` bypasses key checks); an untargeted `func_door_secret`
    is always shootable while a targeted one ignores gunfire unless `yes_shoot=True` (flag `16`);
    `monster_zombie` uses bit `1` for `crucified=True` and bit `2` for `ambush=True` (handled by
    `monster()`); and `func_plat` with a `targetname` starts **raised and disabled** until
    triggered.
40. **Vanilla Quake 1 episode & hub traps (`func_episodegate`, `func_bossgate`, `start.bsp` reset):**
    `func_episodegate` starts **open/absent** and turns solid *after* its episode rune is collected
    (blocking re-entry — never seal every hub portal without leaving an ungated exit or a 4-rune
    `func_bossgate` finale, because runes accumulate in `serverflags`), whereas `func_bossgate`
    starts **solid** and opens only when **all four**
    runes are held (`(serverflags & 15) == 15` is hardcoded in vanilla QuakeC — never gate a
    1-episode finale behind `func_bossgate`). Returning to `maps/start.bsp` **with at least one rune
    (`serverflags != 0`)** triggers `DecodeLevelParms()` → `SetNewParms()`, resetting weapons, ammo,
    health, and armor to pistol-start while keeping `serverflags` (with `serverflags == 0`,
    inventory carries over), and normal `trigger_changelevel` transitions clamp
    health to `[50, 100]` (stripping Megahealth overheal) and drop keys/powerups. Always keep
    episode BSP filenames stable (no `_bN` renames) and verify links with `qmap/episode.py check`.

---

## 10. Demo analysis (MVD)

`demos/mvd.py` reads QuakeWorld MVD demos: player positions (~70 Hz), dead state, effects (flag
carriers glow: effects bit 16/32), prints (obituaries, flag events, round results). Coords are
short/8 unless FTE float-coords is negotiated; unknown messages skip the rest of their block.
`demos/ca_run.py` and `demos/ctf_run.py` are reference scripts tailored to this group's KTX demo
filenames and match prints — adapt them for your own server's conventions. A top-down heatmap of
time spent reconstructs any map's layout without the BSP. Analyse demos of *your own* maps once
the group plays them — that is the best feedback there is.

`vert.py` (v3, used by both scripts) measures height in real play: `floor_change_per_1000` (the
floor under each player — a rolling minimum of height over 0.6 s, so jumps don't count — changed
per 1000 units travelled), `z_range`, and `airborne` (share of time off the floor). Numbers for
the group's games are in section 3.

For **Quake 2** matches, `demos/mvd2.py` reads Q2PRO `.mvd2` and `.mvd2.gz` recordings (MVD protocol
37, versions 2009–2013, legacy and `MVF_EXTLIMITS`/`MVF_EXTLIMITS_2` wire layouts, multi-map
`mvd_serverdata` resets) in `demos/mvd.py`'s exact 6-tuple shape. `demos/traffic.py` auto-dispatches
`.mvd2`/`.mvd2.gz` inputs, validates embedded map segments against the BSP, and parses OpenTDM match
windows (handling timeouts/`PM_FREEZE`, overtime, forfeits, and excluding `vote abort` / admin
`break` / empty-server cancellations); `demos/vert.py` runs directly on `.mvd2` tracks and exposes
`win=0.8` for 10 Hz Q2 flat-jump audits (see [`qmap/TRAFFICPROFILE.md`](qmap/TRAFFICPROFILE.md)).

---

## 11. Licensing

Everything in this repository is licensed under the MIT License (`LICENSE`), except
`qmap/quake_palette.lmp`. All textures here are generated from code. The palette is LibreQuake's
(BSD-3, notice included in `qmap/quake_palette.LICENSE.txt`). Don't copy id's or other maps'
textures; don't redraw known emblems, logos or characters. Release maps with their `.map` source.

---

## 12. Starting a new map

1. Copy `template/` to a new folder (or for a multi-map SP episode, scaffold with
   `python3 qmap/episode.py init <dir> --mod <mod> --maps ep1m1 ep1m2 [--hub]` so every map keeps
   stable filenames and shares `episode.json` + `build_episode.sh`). Set `NAME`, `TITLE`, `MODE`
   (`'arena'` / `'race'` / `'sp'`), `WORLDTYPE` (for SP: `0` medieval / `1` runic / `2` base),
   `SYM`, and bounds in `_core.py`.
2. Do the **concept step** (section 3) — plan *and* section for each candidate (or for the
   human's own concept if co-designing hands-on), with where the items sit in height — and align
   before building.
3. Delete the demo in `_layout.py` and `_items.py`; write the layout.
4. Blockout textures and build:
   ```
   python3 texgen_blockout.py bktex
   python3 ../qmap/makewad.py mymap_b1.wad $(cat wad_args.txt)
   bash build.sh
   python3 plan.py mymap_b1.json plan.png "My Map beta 1"
   python3 ../qmap/section.py mymap_b1.json section.png y=0 x=0
   python3 ../qmap/iso.py mymap_b1.json iso.png cut=100 cut=300
   python3 views.py mymap_b1.bsp views.png        # edit CAMS in views.py first
   ```
   `build.sh` does not generate the `.wad`, so run `makewad.py` first (`views.py` needs the `.wad`
   in the working directory). `build.sh` ends with `check.py` and `vprofile.py` (automatically
   passing `--mode race` when `MODE = 'race'`, `--mode sp` when `MODE = 'sp'`, or
   `--check --targets --ref "$VPROFILE_REF"` — defaulting to `_core.py`'s `REF` or `auto` — in
   arena mode); read both every build.
5. For multiplayer maps, solve spawns (`pick_spawns.py` or `pick_spawns_sym.py`), measure routes
   and sightlines, fix, rebuild, and deliver with the plan, sections, views, and README. For SP
   maps, audit per-skill monster HP vs. non-secret ammo/health across Easy/Normal/Hard and verify
   all progression/monster/wiring checks are clear before moving to the visual pass.
6. Visual pass: write `texgen_<style>.py` (borrow techniques from the examples' generators),
   replace the `TEXTURES` block in `_core.py` (`textures()`, `EDGE_TEX`, `LIQUID_TEX`,
   `TELE_WARP_TEX`, `TELE_MAT_TEX`, `PLAT_TEX`, `BUTTON_TEX`, `DOOR_TEX`, `SECRET_DOOR_TEX`,
   `fixture_tex()`, `light_color()`), and add any bounded
   decorative architecture (plinths, frames, columns, wall reliefs, overhead beams — see section
   5). Audit diffs with `collide_cmp.py` (gotcha 31: what counts as solid), list every intentional
   collision change by location in the build notes, and re-run the full check suite if collision
   changed.

High-leverage habits worth keeping: render and check before delivering; a new filename every build
(`_bN`) so QW/Q2 clients don't serve cached copies; and in-client screenshots from the human for every
visual round. For Quake 2 (`GAME=q2`, 24-bit RGB PNG + `.wal_json`, per-map `TEXSET`, and automatic
single-file `<NAME>.pak` packaging), follow the Q2 pipeline in
[section 14](#14-quake-2-design-pipeline-and-gotchas).

---

## 13. Example notes

* `ctf_bastion` (v1 example, unchanged): `python3 texgen_bastion.py btex`, then
  `python3 ../../qmap/makewad.py ctf_bastion_b19.wad $(for n in $(cat btex_names.txt); do printf "%s=btex/%s.png " $n $n; done)`, `bash build.sh`.
  Its `_out.py` predates some v2 fixes (8-unit floor skin, no sill bands) — prefer the template's.
* `ctf_circuit`: `routes.py` (named runs) and `routes_fig.py` draw the three runs;
  `pick_spawns_sym.py` with `SYM=mirror HALF_X0=128 HALF_X1=3104 FLAGR=512`.
* `ca_lyceum`: `details_lyceum.py` renders the close-ups used in texture rounds.
* `ctf_strata` (b6, written on the v3 core before ramps and prisms existed):
  `python3 texgen_dig.py dtex`, `python3 ../../qmap/makewad.py ctf_strata_b6.wad $(cat wad_args.txt)`,
  `bash build.sh` (the .map's md5 is `52657ae18a754e83ecc00f0f3a928723`). Techniques: `split_halves`
  for team lights by half, `SPLIT_Z`/`TRIM_Z` for stratified walls, two-ended direction signs
  (`signcheck.py` lists what you can see from each spawn), `SUN` for moonlight through the oculus,
  `views_lanes.py` / `views_first.py` / `views_detail.py` for lane, first-person and close-up renders,
  `texsheet.py` for a texture contact sheet.
* `q2_duel_turbine` (**Quake 2 Duel / OpenTDM 1v1**, asymmetric `SYM='none'`, `TEXSET='q2_duel_turbine'`):
  `python3 texgen_turbine.py textures/q2_duel_turbine && GAME=q2 bash build.sh`
  (byte-identical `.map` md5 `c137a906cfb399491881f49be4cd7bb1`, sha256 `f0cde2912aa34e55a4b9477711f4390952960efb284e291613ca39392c8654e8`).
  Sized from `gallery/profiles/q2_refs.json` & `q2_duel_refs.json` (`1,752k` sq u, `travel_median 821u`,
  `10/10` `vprofile --ref q2duel` ok, `9/9` `duelprofile` ok/ok+, `0` `q2modes --mode duel` problems/warnings,
  `0` `texcheck` findings). Demonstrates `tele_pad()` framed around Q2's `64×64×8` `dmspot` pad,
  `func_plat` lift, 6-shard `item_armor_shard` catwalk run, 4-pack `H2` stimpack run, and `qmap/pak.py` drop-in `.pak` packaging.
* `q2_ffa_silo` (**Quake 2 FFA / OpenFFA 4–6p**, `SYM='rotate'`, `TEXSET='q2_ffa_silo'`):
  `python3 texgen_silo.py textures/q2_ffa_silo && GAME=q2 bash build.sh`
  (byte-identical `.map` md5 `3e078e43d4be2b59276c2d8384d3bf27`, sha256 `931a46b4be016e8b5ea0401f40aeb05c783bb7454c776664ca192b38b45c8313`).
  `1,683k` sq u, `travel_median 955u`, `10` DM spawns (`min 3D 392.6u`, `med 978.2u`), `10/10`
  `vprofile --ref auto` ok, `0` `q2modes --mode ffa` problems/warnings, `contact.py` `4p 505u (1.7s)` /
  `6p 414u (1.4s)` / `8p 401u (1.3s)`. Demonstrates 24-bit RGB industrial brutalist textures, dual
  `func_plat` lifts, `tele_pad()` exit loop, 8-shard armor runs, and secondary Q2 DM pickups
  (`item_adrenaline`, `item_power_shield`, `item_pack`, `item_quad`).
* `q2_ctf_conduit` (**Quake 2 ThreeWave CTF 4v4–6v6**, `SYM='mirror'`, `TEXSET='q2_ctf_conduit'`):
  `python3 texgen_conduit.py textures/q2_ctf_conduit && GAME=q2 bash build.sh`
  (byte-identical `.map` md5 `3e529aed748951b13d3eb5a410299947`, sha256 `46bb9a1e6f80550fe5cdbedceb0b31131d55f0acf1bc92776a79a5d7c1a20679`).
  `3,705k` sq u, `travel_median 1,548u`, `8v8` `info_player_team1`/`2` initial spawns + `12`
  `info_player_deathmatch` respawns, `item_flag_team1`/`2` (`3,392u` gap, `4/5` exits, `mutual_los=False`,
  `mid_sees_flag=False`), `3` LOS-independent walk midfield routes (`11.8s`, `1.0 / 1.09 / 1.14×`) and `2`
  LOS-independent non-sky ThreeWave grapple routes (`11.4s`, `1.0 / 1.0×`), `item_power_shield` +
  `item_quad` + 8-shard armor runs (omitting static `item_tech1..4` like `q2ctf1`–`q2ctf5` so ThreeWave spawns techs dynamically at DM points), and `split_halves` cobalt/crimson base identity.
* Six of the examples (`ca_lyceum`, `ctf_circuit`, `ctf_strata`, `q2_duel_turbine`, `q2_ffa_silo`,
  `q2_ctf_conduit`) include their shipped `README.txt` (`ctf_bastion` predates that habit); all three
  Quake 2 examples also record their full metrics and checksums in `profile.json`.

---

## 14. Quake 2 design, pipeline, and gotchas

Quake 2 (`IBSP:38` / Qbism `QBSP:38`, targeting **Q2PRO** first with **Yamagi Quake II** as the
portability check) shares the same Python grid generator (`template/`), verification discipline,
and zero-third-party-asset rule as Quake 1 — **no `baseq2` install, no palette file, and no `.wal`
files are needed** — while changing physics, weapons, pickups, teleporters, textures, and packaging
in ways that must shape a map from the concept step onward.

### What differs from Quake 1 / QuakeWorld in design

* **Movement & player boxes (`qmap/games.py` `games.Q2`):**
  - Base run speed is **`300 u/s`** (vs. `320 u/s` in QW), `sv_gravity 800`, `sv_airaccelerate 0`
    by default (Q2 uses forward/diagonal **strafe-jumping**, not QW's tight air-steering), **`18u`
    step height**, **`56u` jump height** (`velocity[2] = 270`, vs. ~`45u` in QW), **`10 Hz`** server
    ticks (`40 Hz` in the 2023 re-release), and **crate/stair double-jumping** (touching a step or
    ledge edge on the way down triggers a second ground jump — opt-in `--double-jump` in
    `vprofile.py`, always excluded from `--check` so normal walk/jump reachability stays guaranteed).
  - Standing player box is still `32×32×56` (`-16 -16 -24` to `16 16 32`, eye height **`22u`**),
    and Q2 also supports **crouching** (`32×32×28`, `-16 -16 -24` to `16 16 4`, `100 u/s` duck
    speed). Keep normal corridors `>= 64u` wide and ceilings `>= 72u` above floors so players are
    never forced to crouch unless a duct is deliberate.
* **Weapon ranges & combat roles:**
  - **There is no Lightning Gun in Quake 2.** The primary combat triangle is **Rocket Launcher
    (`weapon_rocketlauncher`) + Railgun (`weapon_railgun`) + Super Shotgun / Hyperblaster /
    Chaingun**, with Grenade Launcher (`weapon_grenadelauncher`) for area denial and BFG10K
    (`weapon_bfg`) as a rare FFA/TDM/CTF power weapon.
  - **Railgun (`100 dmg` DM, unlimited-range hitscan, `1.5s` refire)** reshapes sightlines: long
    unbaffled corridors and exposed spawns that were tolerable against QW's `600u`-range LG become
    instant-kill rail galleries in Q2. Break cross-map sightlines with columns, bends, and elevation
    steps, and check rail lanes with `qmap/combatprofile.py` (or `--instagib` for rail-only maps).
  - **Rockets fly at `650 u/s`** (vs. `1,000 u/s` in QW; `100 + rand(20)` direct, `120` splash /
    `120` radius) and **Hyperblaster bolts fly at `1,000 u/s`**, which makes mid-range dodgeable
    projectile fights slightly wider and rewards height overlooks and corner splash.
  - **Sound ranges:** respawn sound (`ATTN_IDLE` `EV_PLAYER_TELEPORT`) carries **`1,080u`** (vs.
    `1,000u` in QW) and standard item pickups carry **`2,080u`** (`duelprofile.py` and
    `itemprofile.py` switch automatically on Q2 BSP38).
* **Item set & economy:**
  - **Four separate health classnames** (not spawnflags): `item_health_small` (`H2`, `+2`
    overstack), `item_health` (`H10`, `+10`), `item_health_large` (`H25`, `+25`), and
    `item_health_mega` (`MH`, `+100` overstack, decays `1/s` after `5s`, respawns `20s` after
    holder drops back to `<= 100`). All other health respawns in `30s`.
  - **Armour:** `item_armor_body` (`BA`, `100/200`, `80%`), `item_armor_combat` (`CA`, `50/100`,
    `60%`), `item_armor_jacket` (`JA`, `25/50`, `30%`), and **`item_armor_shard`** (`+2 AP`,
    overstacks past armor caps). All armor respawns in `20s`. See [Section 3](#3-design-fresh-takes-on-classics)
    (*Item economy and relative placement*) for `item_armor_shard` trail guidance and secondary Q2 DM
    pickups (`item_adrenaline`, `item_power_shield`, `item_pack`, `weapon_bfg`).
  - **Centered pickups:** every Q2 pickup uses a centered `-15 -15 -15` to `15 15 15` box (no Q1
    `CORNER` `+16,+16` shift) and `template/_itemh.py` writes its origin at **`floor + 16`**.
  - **Weapons & ammo:** `30s` respawn in DM (`weapon_rocketlauncher`, `weapon_railgun`,
    `weapon_supershotgun`, `weapon_chaingun`, `weapon_hyperblaster`, `weapon_grenadelauncher`,
    `weapon_shotgun`, `weapon_machinegun`, `weapon_bfg`; single-size ammo boxes `ammo_rockets` 5,
    `ammo_slugs` 10, `ammo_shells` 10, `ammo_bullets` 50, `ammo_cells` 50, `ammo_grenades` 5).
* **Mode profiles & scale:** See the **Quake 2 mode profiles** table in Section 3 for
  source-verified entity rules, typical player counts, spawn counts/spacing, and Quake 2 reference area/travel
  targets across **Duel (OpenTDM)**, **TDM (OpenTDM)**, **FFA (OpenFFA)**, **Rocket Arena 2
  (OpenRA2)**, **Instagib**, and **Freeze Tag**, enforced by `qmap/q2modes.py`.
* **ThreeWave CTF grapple, dual spawns & techs:**
  - The Q2 ThreeWave grapple (`weapon_grapple`, owned from spawn — never placed on the map) fires a
    straight projectile at **`650 u/s`**, latches to the first **non-sky solid surface** (**`SURF_SKY`
    immediately releases the hook**), and pulls the player at **`650 u/s`** into `HANG` within `64u`.
    Because sky releases the hook, frame outdoor/open-sky grapple lanes with solid overhead trusses,
    beams, arches, or side walls so carriers have reliable anchor geometry (verify with
    `qmap/ctfprofile.py`, which models ThreeWave grapple vs. walk flag times and LOS-independent
    lanes against `gallery/profiles/q2_ctf_refs.json`).
  - **Both spawn sets are required:** ThreeWave CTF spawns players on `info_player_team1` (red) /
    `info_player_team2` (blue) on their first spawn of the round, and on **`info_player_deathmatch`**
    for every subsequent respawn (`ctf/g_ctf.c:441-509`). Place `8–16` initial spawns per team plus
    `10–20` `info_player_deathmatch` respawns across the map (`examples/q2_ctf_conduit` uses `8v8`
    team spawns + `12` DM respawns).
  - **Tech runes (`item_tech1..4`, `60s` respawn):** Disruptor Shield, Power Amplifier, Time Accel,
    AutoDoc. In ThreeWave CTF (`ctf/g_ctf.c`), `SpawnTechs()` unconditionally spawns all four
    techs at deathmatch spawns unless the server disables techs and never checks for pre-placed
    `item_tech1..4`, so placing static techs in a map spawns extra duplicate copies. **Omit static
    `item_tech1..4`** on ThreeWave CTF maps (matching stock `q2ctf1`–`q2ctf5` and
    `examples/q2_ctf_conduit`).

### Built-in `64×64×8` `dmspot` floor pads (teleporters & spawns)

Unlike Quake 1 — where `trigger_teleport` brushes, `info_teleport_destination`, and
`info_player_deathmatch` are completely invisible in-client — Quake 2 renders a **visible, solid
`64×64×8` `dmspot` metal floor pad** underneath **`misc_teleporter`**, **`misc_teleporter_dest`**,
and **`info_player_deathmatch`**:

* **Frame teleporters around the floor pad, not Q1 vertical slipgate curtains.** In Q2,
  `misc_teleporter` is a point entity (`-32 -32 -24` to `32 32 -16`) that automatically spawns its
  own glowing particle pad and central touch trigger (`-8 -8 8` to `8 8 24`). Use **`tele_pad()`** in
  `template/_core.py` (with `plinth=0` for a flush border inlay/recess or `plinth=8` for a low curb
  around the pad) rather than Q1-style `tele_gate()` / `tele_recess()` vertical `*warp` curtains.
  **Never set `plinth >= 16`** under a `misc_teleporter` — `16u` plinth + `8u` `dmspot` = `24u`,
  exceeding Q2's `18u` step height so players can't walk onto the pad without jumping (`check.py`
  flags this).
* **Reserve `64×64` clear floor and `66u` headroom** at every `info_player_deathmatch`,
  `misc_teleporter`, and `misc_teleporter_dest` (`misc_teleporter_dest` materializes the arriving
  player `+10u` above its origin, requiring `66u` headroom above the pad floor, and clears velocity
  with a `160 ms` hold). Keep decorative trim, floor inlays, or recesses framed *outside* the
  `64×64` pad footprint so they don't z-fight with or clip into the built-in `dmspot` model.
* **Two-way teleporter separation:** keep every `misc_teleporter_dest` at least **`64u`
  center-to-center** from any return `misc_teleporter` so arriving players don't touch the return
  pad (`check.py` checks this automatically).

### Q2 build workflow, default `.pak` packaging & per-map `TEXSET`

Quake 2 maps use unquantized **24-bit RGB PNGs + `.wal_json` sidecars** (`qmap/q2tex.py`), compiled
directly by `ericw-tools` 2.0 (`-q2bsp -path ... -nodefaultpaths`) — no WAD2, no `fsq.py`, no
`makewad.py`, and no `baseq2` install:

1. Copy `template/` to a new map folder. In `_core.py`, set `NAME`, `TITLE`, `SYM`, `REF`
   (`'q2duel'`, `'q2dm'`, or `'auto'`), **`SKY`** (e.g. `'unit1_'`, or a custom `env/<SKY>*`
   skybox), and a **map-specific `TEXSET`** (see below).
2. Generate blockout textures, compile, verify, and preview:
   ```bash
   export ERICW_Q2=/path/to/ericw-tools/build   # optional if ERICW already points to ericw-tools 2.0
   python3 texgen_blockout.py textures/<TEXSET> --game q2
   GAME=q2 bash build.sh
   python3 plan.py <NAME>.json plan.png "<Title>"
   python3 ../qmap/section.py <NAME>.json section.png y=0 x=0
   python3 ../qmap/iso.py <NAME>.json iso.png cut=96 cut=256
   python3 views.py <NAME>.bsp views.png --preset q2pro --strict-cameras
   ```
3. **Default single-file `<NAME>.pak` packaging (`qmap/pak.py`):** `GAME=q2 bash build.sh`
   automatically packages a deterministic Quake `PACK` archive **`<NAME>.pak`** containing:
   - `maps/<NAME>.bsp`
   - `textures/<TEXSET>/*.png` (omitting compile-time `.wal_json` sidecars, which `qbsp` already
     baked into the BSP texinfos)
   - any local custom `env/<SKY>*` skybox files (if present)

   Playtesters simply **drop `<NAME>.pak` into `baseq2/`** and run `+map <NAME>` — no folder
   copying needed. Because Quake `PACK` is uncompressed, it works unconditionally in **Q2PRO** (even
   builds compiled without `zlib`/`.pkz` support) and **Yamagi Quake II** (`r_retexturing 1`, the
   default). Pass `PAK=0` to `build.sh` to skip `.pak` packaging during fast local iterations.
4. **Always use a map-specific `TEXSET` (and avoid beta `.pak` VFS shadowing):** Quake 2 mounts every `.pak` in `baseq2/` into one merged
   virtual filesystem. If two different maps both ship `textures/bktex/wall_a.png` (or
   `textures/custom/floor.png`), the later `.pak` silently overwrites the earlier map's textures for
   every player who has both installed. Always set `TEXSET` in `_core.py` to a unique per-map folder
   name (e.g., matching the map shortname like `q2_duel_turbine`, or `TEXSET = None` to default to
   `NAME`), and keep `<TEXSET>/<texname>` `<= 31` characters (`q2_texinfo_t::texture[32]` limit) and
   `textures/<TEXSET>/<texname>.png` `<= 55` bytes (the Quake `PACK` `name[56]` limit). Similarly,
   when testing iterative betas (`mymap_b1.pak`, `mymap_b2.pak`, `mymap_b3.pak`) side-by-side in
   `baseq2/`, reusing the same `TEXSET` or `SKY` prefix across beta `.pak`s can let an older `.pak`
   shadow updated textures or skyboxes in Q2's VFS — either set `TEXSET = None` (defaults to `NAME`)
   and version `SKY` during iteration, or remove superseded beta `.pak`s from `baseq2/`.
5. **Run the mode-appropriate Q2 verifiers every build:**
   - Always (`build.sh` runs these): `check.py <NAME>.json --game q2` and `vprofile.py <NAME>.bsp --check --targets --ref "$VPROFILE_REF"`.
   - Mode checks: `qmap/q2modes.py <NAME>.bsp --mode duel|tdm|ffa|ra2|instagib|freezetag`.
   - Duel: `qmap/duelprofile.py <NAME>.bsp` + `qmap/itemprofile.py <NAME>.bsp --rj`.
   - CTF: `qmap/ctfprofile.py <NAME>.bsp`.
   - FFA / TDM / RA2: `qmap/contact.py <NAME>.bsp`, `qmap/itemprofile.py <NAME>.bsp`, `qmap/combatprofile.py <NAME>.bsp [--instagib]`, `qmap/trafficprofile.py <NAME>.bsp`.
   - Visual pass: `qmap/texcheck.py <NAME>.map --bsp <NAME>.bsp --path .` (or `TEXCHECK=1 GAME=q2 bash build.sh`), `qmap/collide_cmp.py --game q2 --path . prev.map cur.map`, and `views.py <NAME>.bsp views.png --preset q2pro --strict-cameras`.
   - Playtest demos: `demos/mvd2.py` + `demos/vert.py` + `demos/traffic.py` on recorded Q2PRO `.mvd2` / `.mvd2.gz` matches.

### Quake 2 gotchas

1. **`info_player_start` is mandatory for Yamagi Quake II:** Q2PRO falls back to
   `info_player_deathmatch` when loading a map locally, but Yamagi aborts with
   `Couldn't find spawn point` unless an `info_player_start` exists. Always emit one (`template/_out.py`
   does automatically in Q2 mode; `check.py --game q2` enforces it).
2. **`light -minlight` is `0..1` in Q2, NOT Q1's `5`:** in Q2 mode, `-minlight 1.0` is roughly
   lightmap byte `128`; passing Q1's `-minlight 5` blew 99.6% of lightmap luxels to pure white in
   the M1 smoke build. `build.sh` uses `Q2_MINLIGHT` (default `0.04`) and refuses values `> 1.0`.
3. **Never place `weapon_blaster` as a map pickup:** placing `weapon_blaster` in a `.map` crashes
   `q2proded` (`template/_itemh.py` rejects it in Q2 mode).
4. **`SpawnItem()` zeroes item `spawnflags` in Q2:** Q1's `flags=1`/`flags=2` tricks for `H15`,
   `MH`, or big ammo crates do nothing in Q2 (`g_items.c:985-993`). Use the four distinct health
   classnames (`item_health_small`, `item_health`, `item_health_large`, `item_health_mega`) and
   single-size ammo boxes; `template/_itemh.py` rejects non-zero Q2 item `spawnflags`.
5. **Write Q2 pickups at `floor + 16` (centered `-15..15` box):** Q2 items have no Q1 corner shift.
   Writing at `floor + 15` risks `startsolid` deletion during `droptofloor`; `template/_itemh.py`
   writes `floor + 16` so every item settles cleanly 1u down onto the floor.
6. **`dmspot` pads (`64×64×8`) & `+10u` teleporter exit offset:** see the dedicated section above —
   use `tele_pad(..., plinth=0|8)` (never `plinth >= 16`), keep `64×64` clear floor + `66u`
   headroom on all spawns and teleporter pads, and keep return `misc_teleporter_dest` `>= 64u`
   center-to-center from `misc_teleporter`.
7. **`CONTENTS_MIST | DETAIL` replaces `func_illusionary`, with two rules:** Q2 has no illusionary
   entity — decorative non-solid brushes take `CONTENTS_MIST | DETAIL` (verified walk-through and
   shoot-through in both Q2PRO and Yamagi). Never mix `SOLID` and `MIST` faces on one brush (`qbsp`
   warns `brush has multiple face contents`), and **keep `MIST` brushes out of open-sky volumes**
   because Q2PRO's `remove_fake_sky_faces` treats `MIST` leaves as fog volumes and can cull sky
   faces behind them.
8. **`SURF_SKY` releases the grapple hook (and never pair `SKY` with `NODRAW`):** in both ThreeWave
   CTF and Freeze Tag, firing the grapple into a `SURF_SKY` brush immediately detaches it. Always
   frame sky courts/wells with solid trusses, ledges, or upper walls where players need grapple
   anchors, and never mark sky faces `SURF_NODRAW` (sky requires `SURF_SKY` alone).
9. **Never put `"syntax" "valve220"` in `worldspawn`:** `ericw-tools` detects Valve 220 from the
   face syntax automatically and copies unknown worldspawn keys verbatim into the BSP, causing
   Q2PRO to log `ED_ParseEdict: syntax is not a field`.
10. **Animated textures use `.wal_json` `"animation"` chains, not Q1 `+0..+9` prefixes:** use
    `qmap/q2tex.py`'s `write_anim_chain()` (setting `"animation": "<set>/<next>"` in each frame's
    `.wal_json`). Q1 `+0..+9` texture names do not animate in Q2. For Q2 water transparency, note
    that `q2tex.PRESETS['water']` emits opaque `flags=('WARP',)` (matching Q1); pass explicit
    `flags=('WARP', 'TRANS33')` or `('WARP', 'TRANS66')` to `q2tex.write_wal_json()` / `save_q2_texture()`
    for translucent water.
11. **31-char texinfo name limit & 55-byte `.pak` path limit:** Q2's `q2_texinfo_t::texture[32]`
    truncates `<TEXSET>/<name>` past 31 chars, and Quake `PACK` entries fail past 55 bytes
    (`textures/<TEXSET>/<name>.png`). Keep per-map `TEXSET` and texture names short and descriptive
    (e.g., `q2_duel_turbine/w_gun` = 21 chars; `textures/q2_duel_turbine/w_gun.png` = 34 bytes).
12. **Q2 mover & push-pad differences (`g_func.c`, `g_trigger.c`):** in deathmatch, Q2 `func_door`
    automatically doubles its `speed` and omits Q1's `DOOR_DONT_LINK=4` spawnflag; `trigger_push`
    is a directional velocity volume (`"pitch yaw 0"` → `movedir * speed * 10`, default `speed 1000`)
    rather than Q1's target-solving jump pad (`template/_core.py` handles both).
13. **Non-square PNGs keep 1:1 UV scaling in both Q2PRO and Yamagi:** verified in `template/q2smoke`
    with a `128×32` PNG — you can freely author trim strips (`128×32`, `128×16`) and exact-height
    crate textures (`64×48`, `128×64`) without distortion.
14. **Multi-arena Rocket Arena 2 numbering must be contiguous `1..N` (`N <= 8`):** OpenRA2 loops
    `1..level.arena_count` (`g_spawn.c:904`), so numbering arenas `1, 3` skips arena 3. Both
    `check.py --game q2` and `q2modes.py --mode ra2` catch gaps, and both `check.py` and
    `vprofile.py` scope reachability, traps, and spawn checks per arena automatically.
15. **Custom Q2 skyboxes — use `q2tex.save_q2_skybox()` and verify with `texcheck.py`:** Quake 2's
    `gl1_warp.c` / `gl3_warp.c` `st_to_vec` + `skytexorder` + `t = 1 - t` skybox convention uses
    non-obvious axis signs on `up` (`(+v, -u, +1)`) and `dn` (`(-v, -u, -1)`) relative to the four
    horizontal faces (`rt=(+1,-u,-v)`, `lf=(-1,+u,-v)`, `bk=(+u,+1,-v)`, `ft=(-u,-1,-v)` with
    image `u` left-to-right and `v` top-to-bottom). Flipping an `up`/`dn` sign produces glaring
    cube-edge seams in Q2PRO and Yamagi. Author procedural skyboxes with
    `q2tex.save_q2_skybox(env_dir, prefix, sample_dir_fn, size=256)` — pass a function
    `sample_dir_fn(dx, dy, dz)` taking unit 3D direction arrays and returning `(size, size, 3)` RGB —
    which writes seamless `env/<SKY>{rt,bk,lf,ft,up,dn}.tga` files (automatically bundled by
    `qmap/pak.py`). `qmap/texcheck.py` also inspects all 12 cube edges (`skybox-seam`, configurable
    via `--skybox-tolerance`) whenever worldspawn `"sky"` resolves to local `env/<SKY>*` files,
    and `qmap/render.py` / `views.py` project local `env/<SKY>*` cubemaps onto `SURF_SKY` surfaces
    using the same orientation (falling back cleanly to the 2D `SURF_SKY` PNG or sky gradient when
    no local skybox files are present).
