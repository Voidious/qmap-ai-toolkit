# v5.1.0 (verifier blind-spot checks, Q1/Q2 sky rendering parity, centralized template texture defaults & blockout ergonomics, OpenRA2 traffic mode, and CLI hygiene)

* **Migration note (syncing existing maps or scripts to 5.1.0)**:
  - **Centralized `TEXTURES` block & `bk_door` (`template/_core.py`, `template/texgen_blockout.py`)**: Re-syncing `_core.py` introduces `LIQUID_TEX`, `TELE_WARP_TEX`, `TELE_MAT_TEX`, `PLAT_TEX`, `BUTTON_TEX`, `DOOR_TEX` (`'bk_door'`), and `SECRET_DOOR_TEX` (`'bk_base'`) in the top `TEXTURES` block. Re-run `texgen_blockout.py` (or override `DOOR_TEX`) so the new `64×64` `bk_door` texture exists in blockout builds; replacing only the `TEXTURES` block in a visual pass now leaves zero leftover blockout textures. `_lamp_spot()` now enforces a `16u` wall margin plus a 1-cell non-solid border, and `zone(th)` unlocks `'z0'`/`'z7'` after six neutral themes on non-CTF maps (relocating auto-assigned neutral themes if `'blue'`/`'red'` are carved later).
  - **`tele_pit()` defaults & mover UV orientation (`template/_core.py`, `template/_out.py`)**: Re-syncing templates lowers recessed Q1 `tele_pit(depth > 0)` default trigger heights strictly below `rim_z` (`depth=16` → `8`, `depth=32` → `16`, `depth >= 48` → `min(32, depth - 16)`), places a single centered `64×64` floor mat under the pad in Q2 `tele_pit()` instead of tiling `mat` across the whole pit floor (pits larger than `64×64` show the theme floor around it), and orients `profile_brush()` `fit=True` and `center=` horizontal `U` along viewer-right on `-x` and `+y` faces (`world_u=True` stays unflipped for disguised walls and `secret_door()`).
  - **New checks & baseline changes on existing maps (no template re-sync needed)**: `qmap/check.py` now flags `panel()` decals lacking continuous solid non-sky wall backing, pickups overlapping teleporter pads/collars/frames/destinations under `ITEM PROBLEMS:`, uncontained `liquid()` vertical faces bordering open air under `UNCONTAINED LIQUIDS:`, and recessed Q1 `tele_pit()` triggers within `2u` of or above `rim_z` (including pits built with the 5.0.0 `depth=16` default, plus an advisory note on recessed Q1 pits narrower than `80×80`). `qmap/check.py` also now maps teleporter trigger cells symmetrically using `>= C/2` (`8u` on `C=16`) per-axis overlap (replacing the older asymmetric `<=`/`<` midpoint rule that dropped half-covered `+x`/`+y` cells on off-16-grid triggers), which can shorten reported `check.py` walk distances through off-grid teleporters by `16u`. `qmap/texcheck.py` now flags uncontained compiled BSP vertical liquid faces (`uncontained-liquid`).
  - **New checks and opt-outs that need `_core.py` + `_out.py` re-synced**: `qmap/texcheck.py` audits declared `inlay()` decals from the companion `<NAME>.json` (`panel-tile-fraction` + UV origin alignment), which only the 5.1.0 `_out.py` exports. The opt-outs `panel(..., freestanding=True)`, `liquid(..., open_sides=...)` / `waterfall=True`, and `inlay(..., seamless=True)` are also new arguments in 5.1.0 (passing them against a 5.0.0 `_core.py` raises `TypeError`).
  - **CLI contracts (`qmap/makewad.py`, `qmap/collide_cmp.py`, `qmap/trafficprofile.py`, `qmap/section.py`)**: `makewad.py` now requires at least one texture entry (`nargs='+'`, exiting `2` on empty inputs instead of writing a 12-byte WAD); `collide_cmp.py` now exits `2` cleanly on `.bsp` or binary inputs instead of raising `UnicodeDecodeError`; multi-arena Q2 `OpenRA2` maps now require `--arena N` in `trafficprofile.py` and `demos/traffic.py`; and `section.py` defaults to two centered orthogonal cuts when no `x=`/`y=` cuts are supplied while warning on `stderr` when skipping empty or out-of-range cuts.

* `template/_core.py`, `template/_out.py`, `qmap/check.py`, `GUIDE.md`, `tests/test_mechanics.py`, `tests/test_clip.py`, `tests/test_q2_writer_check.py`: **recessed `tele_pit()` trigger depth & `inset=`, centered Q2 pit mats, `-x`/`+y` mover UV orientation fix & off-grid `stairs()` runs**:
  - Allowed `height >= 8` on recessed `tele_pit(depth > 0)` (keeping `>= 16` for flush pads), lowered recessed defaults strictly below `rim_z` (`depth=16` → `8`, `depth=32` → `16`, `depth >= 48` → `min(32, depth - 16)`), added optional horizontal trigger `inset=` on Q1 pits (`>= 32×32` trigger with symmetric cell-overlap checks), enforced `> 2u` clearance below `rim_z` in `check_mechanics()` (matching Quake's `±1u` `SV_LinkEdict` absbox margin) with an advisory `< 80×80` recessed Q1 pit note, and documented `>= 96×96` (`>= 80×80`) drop-in wells in `GUIDE.md`.
  - Updated Q2 `tele_pit()` to place a single centered `64×64` floor mat under the `misc_teleporter` pad instead of tiling `mat` across the whole pit floor, so pits larger than `64×64` show the theme floor around the pad without cropping the ring artwork or tripping `texcheck.py`'s automatic inlay `panel-tile-fraction` lint.
  - Fixed horizontal UV mirroring on `-x` and `+y` mover primary faces in `template/_out.py:profile_brush()` by orienting Valve 220 `U` along viewer-right (`su > 0`) for `fit=True` and `center=` faces across Q1 and Q2 while keeping `world_u=True` unflipped for wall-disguised doors and `secret_door()`.
  - Supported integer off-grid `stairs(..., run=...)` values (`run >= C`, `run % C != 0`, e.g., `run=24` on `C=16`) via `OFFGRID_STAIRS`, `'stair_step'` grid stand-ins, exact step brushes in `EXTRA['world']`/`EXTRA['skin']`, and preserved lateral wall/kickplate continuity across `clip=True/False`, `rev=True/False`, stacked `base=`, open `flank=`, all symmetry modes (`none`/`rotate`/`mirror`), and Q1/Q2.
* `qmap/check.py`, `qmap/texcheck.py`, `qmap/q2tex.py`, `qmap/TEXCHECK.md`, `template/_core.py`, `template/_out.py`, `template/build.sh`, `GUIDE.md`, `tests/test_checks.py`, `tests/test_mechanics.py`, `tests/test_texcheck.py`: **panel wall-backing, item-vs-teleporter overlap, uncontained liquid checks & automatic `inlay()` lint**:
  - Extended `qmap/check.py:check_panels()` to verify continuous solid non-sky wall backing (grid solids, exact `prisms`, and `sloped_ceils`) behind at least one broad face of each `panel()` decal and added `panel(..., freestanding=True)` for intentional mid-air hanging banners.
  - Extended `qmap/check.py` item-clearance checks (`|dz| < 48u`) to flag pickups overlapping teleporter source triggers/pads (including `16u` `tele_pad()`/`tele_pit()` rim collars, `tele_gate()`/`tele_recess()` outer frames, and Q2 `64×64` `dmspot` pads) or teleporter destinations (`teleports`, `misc_teleporters`, and shared `tele_dests`) under `ITEM PROBLEMS:`.
  - Added uncontained vertical liquid-face detection in `qmap/check.py` (`check_liquids()` → `UNCONTAINED LIQUIDS:`) and compiled Q1/Q2 BSPs in `qmap/texcheck.py` (`uncontained_liquid_checks()` → `uncontained-liquid`, excluding `func_illusionary`, `CONTENTS_MIST`, and Q1 `*teleport`/`*portal` brushes), with `open_sides=` (symmetry-rotated via `SIDE_ROT`) and `waterfall=True` opt-outs serialized in `liquid_meta`, plus documented opaque vs. translucent Q2 water presets in `qmap/q2tex.py`, `qmap/TEXCHECK.md`, and `GUIDE.md`.
  - Exported declared `FLOOR_DECALS`/`CEIL_DECALS` into `<NAME>.json` as `inlays`, wired companion `<NAME>.json` auto-discovery and `--json` into `qmap/texcheck.py` and `template/build.sh` (with `--report` overwrite protection), audited declared inlays in `panel_tile_checks()` for fractional tiling, off-origin `(0, 0) mod (w, h)` UV anchors, and joined phase-compatible split fragments, and added per-inlay `inlay(..., seamless=True)` opt-outs.
* `qmap/render.py`, `qmap/RENDERING.md`, `GUIDE.md`, `AGENTS.md`, `tests/test_render.py`: **Quake 1 dual-layer `sky*` compositing & Quake 2 `env/<SKY>*` cubemap skybox projection**:
  - Composited dual-layer Quake 1 `sky*` textures (`w == 2 * h`, e.g., `256×128`) in `qmap/render.py` by layering the left foreground cloud half over the right opaque background half using palette index `0` as transparent, eliminating black cloud speckling and side-by-side tiling in previews while leaving square `sky*` and non-sky textures unchanged.
  - Added `load_q2_skybox()` and `sample_q2_skybox()` in `qmap/render.py` to discover local `env/<SKY>{rt,bk,lf,ft,up,dn}.{tga,png,pcx,jpg,jpeg}` skyboxes across `--texdir`, BSP/parent/output dirs, and `Q2_PATH` (fixing `abspath` search roots when running from `maps/` so both `../env/` and `../textures/` resolve) and project bilinearly sampled cubemaps onto Q2 `SURF_SKY` faces under Q2's `st_to_vec` orientation, with silent 2D PNG / gradient fallback when absent and per-face warnings on partial or damaged (`OSError`/`SyntaxError`/`ValueError`) files.
* `template/_core.py`, `template/_out.py`, `template/texgen_blockout.py`, `GUIDE.md`, `AGENTS.md`, `README.md`, `tests/test_mechanics.py`, `tests/test_primitives.py`: **centralized `TEXTURES` block defaults, `bk_door`, lamp wall clearance & 8-zone `zone(th)` allocation**:
  - Centralized primitive texture defaults in `_core.py`'s `TEXTURES` block (`LIQUID_TEX`, `TELE_WARP_TEX`, `TELE_MAT_TEX`, `PLAT_TEX`, `BUTTON_TEX`, `DOOR_TEX`, `SECRET_DOOR_TEX` alongside `EDGE_TEX`), replacing hardcoded `bk_*`/`*water_bk` defaults across liquid, teleporter, and mover primitives while preserving explicit `None` opt-outs so visual passes replacing only `TEXTURES` leave zero leftover blockout textures.
  - Added a dedicated `64×64` framed-panel `bk_door` texture in `template/texgen_blockout.py` (Q1 & Q2) as `DOOR_TEX` for doors/gates (eliminating `_b1` `wall-u-phase` findings on flush `16u` doorways off `64u` boundaries while keeping `secret_door()` disguised on `SECRET_DOOR_TEX = 'bk_base'` with `world_u=True`).
  - Added a `16u` room-wall margin and 1-cell cardinal non-solid border in `_lamp_spot()` so oculus-displaced `room_lamps()` stay clear of walls/pillars, updated `_wall_col()`/`info()`/`rib_brushes()` in `template/_out.py` to anchor wall cornices to the real ceiling above manual wall-adjacent `lamp()` calls, extended `zone(th)` to use all 8 `BK_ZONES` on non-CTF maps while preserving `'z0'`/`'z7'` for `'blue'`/`'red'` regardless of carve order (with least-used round-robin past 8), and documented `16px` height for custom `step_riser` textures in `GUIDE.md`.
* `qmap/trafficprofile.py`, `demos/traffic.py`, `qmap/TRAFFICPROFILE.md`, `qmap/collide_cmp.py`, `qmap/section.py`, `qmap/makewad.py`, `qmap/iso.py`, `qmap/check.py`, `qmap/flagtime.py`, `qmap/pick_spawns_sym.py`, `qmap/routes.py`, `qmap/sightlines.py`, `qmap/strip_ill.py`, `template/plan.py`, `template/q2smoke/gen_textures.py`, `demos/mvd.py`, `demos/mvd2.py`, `demos/ctf_run.py`, `AGENTS.md`, `tests/test_profilers_q2.py`, `tests/test_cli_hygiene.py`, `tests/test_collide_cmp.py`: **Q2 `OpenRA2` traffic mode with `--arena`, `--help` & missing-arg CLI hygiene, `section.py` default cuts & `collide_cmp.py` `.bsp` guard**:
  - Added `'OpenRA2': ('spawns',)` to `Q2_MODES` and `MODE_DEMAND_FAMILIES` in `qmap/trafficprofile.py` (aliasing `ra2` and `ca` to `OpenRA2` on Q2 BSPs while rejecting `OpenRA2`/`ra2` on Q1 BSPs) with `--arena N` per-arena scoping for multi-arena OpenRA2 maps (scoping both spawn endpoints and the reachable floor mask, appending `.arena<N>` under `--png-dir`, auto-scoping single-arena maps, defaulting keyless maps to arena `1` for `--diff` parity, and rejecting `--arena` on non-`OpenRA2` modes); synced `demos/traffic.py` (`--arena` forwarding and default skin/team handling) and documented multi-arena unmatched-time semantics in `qmap/TRAFFICPROFILE.md`.
  - Added clean `-h`/`--help` (exit `0`, zero files written — fixing stray `--help` WAD2/directory creation in `makewad.py` and `gen_textures.py`) and clean missing-argument usage errors across 15 non-`argparse` CLI scripts in `qmap/`, `template/`, and `demos/` while preserving `check.py`/`plan.py` `exec()` compatibility, updated `qmap/makewad.py` to require at least one texture entry (`nargs='+'`), and updated `qmap/section.py` to generate two centered orthogonal cuts (`y=<mid>`, `x=<mid>`) by default when no explicit cuts are given, accept both `--pad N` and `--pad=N`, warn on `stderr` when skipping empty/out-of-range cuts, and exit `1` cleanly when no non-empty cuts are produced.
  - Routed `.map` reads in `qmap/collide_cmp.py` (`main()`, `brushes()`, `runtime_entities()`) through `_read_map_text()` to reject `.bsp` paths, compiled BSP magic headers (`BSP29`/`BSP2`/`2PSB`/`IBSP`/`QBSP`), NUL bytes, and non-UTF-8 files with a clear `ValueError` (caught in `main()` to exit `2` without a traceback).

# v5.0.0 (Quake 2 Milestone 2: full Q2 profiling/lint/demo/packaging suite, Q2 mode profiles & 3 reproducible Q2 examples, deep drop-offs, spawn-mover & floating-CLIP safety checks, and cross-module Numba cache stamping)

* **Migration note (syncing existing maps or scripts to 5.0.0)**:
  - **Default Q2 `.pak` packaging & per-map `TEXSET` (`template/build.sh`, `template/_core.py`, `qmap/pak.py`)**: `GAME=q2 bash build.sh` now builds a drop-in `<NAME>.pak` by default (pass `PAK=0` to skip), passes absolute `.map`/`.bsp` paths to `ericw-tools` to prevent `-path` VFS shadowing, and warns on `stderr` when `Q2_PATH` conflicts with a local `textures/` directory. Set a unique per-map `TEXSET` in `_core.py` (or `TEXSET = None` to use `NAME`) so multiple custom `.pak` files in `baseq2/` never collide.
  - **Q2 teleporter pad visuals & mover validation (`template/_core.py`, `template/_out.py`, `qmap/check.py`)**: Re-syncing Q2 templates centers built-in `64×64` `dmspot` pads on `tele_recess()`/`tele_gate()`/`tele_pit()`/`tele_pair()`, replaces the clipping mid-portal swirl curtain with a flush back-wall `bk_tele` backdrop (`warp=None` to omit), and validates Q2 `g_func.c` mover keys (rejecting Q2 `door`/`button` `accel`/`decel`, `plat` `accel == decel == speed`, and `secret_door` `t_width`/`t_length`).
  - **New checks & updated baselines on existing Q1/Q2 maps (no template re-sync needed)**:
    - `qmap/check.py` now flags MP spawns overlapping brush movers or active `trigger_hurt` volumes under its `problems` and `mechanics` findings, flags carved-away `stairs()` steps in `blocked_stairs`, and flags invisible floating `CLIP` floors spanning `> 24u` of visual air in `floating_clips`; `qmap/vprofile.py --check` flags those MP spawn obstructions in `spawns_obstructed` and catches floating `CLIP` / `PLAYERCLIP` floors (including carved-away clipped stairs that leave a floating clip ramp) in `floating_clips`.
    - `qmap/pick_spawns.py` and `qmap/pick_spawns_sym.py` now exclude lifts, doors, other active brush movers, active `trigger_hurt` volumes, and Quake 1 teleporter `96u` forward exit runways (plus Q2 `64×64` `dmspot` clearance), so re-running them on an existing Quake 1 or Quake 2 map may suggest different spawns.
    - `qmap/vprofile.py` now models arena-mode deep horizontal drop-offs (`64u < drop <= 512u`) and blocks drop/gap edges from tunneling through slime/lava floor slabs; classic reference bands in `gallery/profiles/` were recalibrated accordingly, and Q2 `--targets` now grades against `gallery/profiles/q2_refs.json` (`--ref q2duel|q2dm|auto`).
    - `qmap/duelprofile.py` now reports `safe_weapon_race_share` as `None` (`n/a`) instead of `0.0` (`LOW`) when a map has no resolved control items, and `qmap/contact.py` now uses symmetric `min(d[a][b], d[b][a])` opposing-pair distances while excluding unreachable trials into `unreachable_trials` (re-run reference maps rather than comparing against pre-5.0.0 `contact.py` output).

* `qmap/pak.py`, `qmap/episode.py`, `template/build.sh`, `template/_core.py`, `template/_out.py`, `GUIDE.md`, `README.md`, `AGENTS.md`, `tests/test_q2_build.py`: **default Quake 2 `.pak` packaging, per-map `TEXSET` isolation & absolute `build.sh` compiler paths**:
  - Extracted stdlib-only `qmap/pak.py` (`write_pak`, `read_pak`, `read_pak_member`, `package_q2_map`, CLI `pack`/`inspect`, shared with `qmap/episode.py`) enforcing the 55-byte `PACK` `name[56]` limit and case-insensitive uniqueness, bundling `maps/<NAME>.bsp`, BSP-referenced local `textures/<TEXSET>/*.png` (omitting `.wal_json` sidecars and absent stock dirs), and optional local custom `env/<SKY>*` skyboxes into deterministic drop-in `<NAME>.pak` archives.
  - Enabled `PAK=1` by default in `GAME=q2` `template/build.sh` (`PAK=0` skips, removing stale `<NAME>.pak` before `qbsp`), added per-map `TEXSET` (`TEXSET = None` → `NAME`) and `SKY` support across `_core.py`/`_out.py`/`build.sh`, passed absolute `"$MAP_DIR/$N.map"` and `"$MAP_DIR/$N.bsp"` paths to `ericw-tools` (`qbsp`, `vis`, `light`) to prevent `-path` VFS map shadowing, filtered harmless `WARNING: Couldn't locate texture for <TEXSET>/bk_clip` warnings in `GAME=q2` builds when `PLAYERCLIP` brushes are present, and warned when explicit `Q2_PATH` conflicts with a local `textures/` directory.
* `qmap/texcheck.py`, `qmap/collide_cmp.py`, `qmap/q2tex.py`, `qmap/TEXCHECK.md`, `template/build.sh`, `GUIDE.md`, `README.md`, `AGENTS.md`, `tests/test_texcheck.py`, `tests/test_q2tex.py`, `tests/test_collide_cmp.py`, `tests/test_bsp.py`, `tests/test_q2_build.py`: **Quake 2 ports of `texcheck.py` & `collide_cmp.py`, `q2tex.save_q2_skybox()`, skybox 12-edge seam lint & `GAME=q2 TEXCHECK=1` integration**:
  - Ported `qmap/collide_cmp.py` (stdlib + NumPy) to Quake 2 (`--game auto|q1|q2`, repeatable `--path`, `Q2_PATH`) with Valve 220/QuakeEd/brushDef trailing Q2 face ints and `.wal_json` precedence, `ericw-tools` `GameDefQ2::face_get_contents()` parity, a live-calibrated 8×18 Q2 entity × contents/flags matrix (`WORLD_ENTITY_TYPES_Q2`), optional `ladder` class (`CONTENTS_LADDER`), and Q2 runtime entity inventory.
  - Ported `qmap/texcheck.py` to Q2 `.map` and compiled `IBSP:38`/`QBSP:38` (courses, seams, `func_plat`/`--panel-texture` tiling, leftover-blockout lint, `SURF_WARP` portals, `SURF_SKY` `sky-overlap`/`sky-curtain`, `func_detail_illusionary` contents, local custom `env/<SKY>*` 12-edge `skybox-seam` continuity under Q2's `st_to_vec` convention with `--skybox-tolerance`, and in-BSP38 RGB lightmap dark-floor checks with pure-NumPy Q2 `MASK_PLAYERSOLID` + clipped-stair standability), added `q2tex.save_q2_skybox()` (plus `skybox_face_dirs()`/`Q2_SKY_EDGES`) for seamless procedural Q2 skyboxes, wired `TEXCHECK=1` into `GAME=q2` `template/build.sh`, and documented Q2 mode and iterative beta `.pak` VFS shadowing in `qmap/TEXCHECK.md` and `GUIDE.md`.
* `qmap/games.py`, `qmap/check.py`, `qmap/vprofile.py`, `template/_core.py`, `template/_out.py`, `AGENTS.md`, `tests/test_games.py`, `tests/test_q2_writer_check.py`, `tests/test_vprofile_q2.py`: **Quake 2 runtime movers, `tele_pad()` & centered `dmspot` visuals, Q2 `--rj` & opt-in `--double-jump`**:
  - Added Q2 `MoverSpec` metadata (`g_func.c`), Q2 rocket physics (`rj_defaults()` → `244.5u` / `48.7 HP`), and `double_jump_carry_vel=180.0` to `qmap/games.py`; upgraded Q2 `check_mechanics()` to validate `g_func.c` mover keys/spawnflags, swept/rotated mover clearances (`±1` inline model spread), `func_train` + `path_corner` chains, and `tele_pad()` (`plinth + 8 <= 18`).
  - Enabled Q2 `func_plat` lifts (with accel/decel timing and `0.1×` `Move_Begin` crawl detection), `func_train` + `path_corner` timed edges, `misc_teleporter` pad triggers, `trigger_push` default `speed=1000`, Q2 `--rj` (Numba ceiling/arc/LOS checks via `trace.py`), and opt-in `--double-jump` (ceiling-checked, always excluded from `--check` traps/reachability) in `qmap/vprofile.py`.
  - Updated `template/_core.py` and `template/_out.py` with Q2 mover keys/spawnflag guards, Q2-only `train()` + `path_corner` emission, freestanding `tele_pad(..., plinth=0|8)`, centered `64×64` `dmspot` pads on `tele_recess()`/`tele_gate()`/`tele_pit()`/`tele_pair()`, and a flush back-wall `bk_tele` backdrop (`warp=None` to omit) replacing the Q1 mid-portal swirl curtain.
* `qmap/itemprofile.py`, `qmap/combatprofile.py`, `qmap/trafficprofile.py`, `qmap/ITEMS.md`, `qmap/COMBATPROFILE.md`, `qmap/TRAFFICPROFILE.md`, `AGENTS.md`, `tests/test_profilers_q2.py`, `tests/test_bsp.py`, `tests/test_numba_cache.py`: **Quake 2 ports of `itemprofile.py`, `combatprofile.py` & `trafficprofile.py` with `--diff` support**:
  - Ported `qmap/itemprofile.py` to `IBSP:38`/`QBSP:38` (`MASK_OPAQUE` sightlines through `CONTENTS_WINDOW` glass, `MASK_SOLID` touch stances, `NOT_DEATHMATCH` filtering, Q2 `RL`/`RG`/`BA`/`CA`/`JA`/`MH` matrices, `300 u/s` walk, `2080u` sound clip, `H2`/`H10`/`H25` health, `3-item cycle (BA/CA/MH)`, and spatial 1-to-1 `--diff` comparison with JSON/PNG output).
  - Ported `qmap/combatprofile.py` to `IBSP:38`/`QBSP:38` with Q2 `@njit(cache=True)` `trace.py` visibility/overlook kernels, `games.Q2`-parameterised rocket/railgun cover modeling (`rail_sightline_share`, `--exposure-cut-ratio`, `--shelter-max-sightline`, labeled uncalibrated Q2 defaults), and Q2 `--diff`, plus ported `qmap/trafficprofile.py` with `game.jump_height` reach, Q2 mode families (`OpenTDM`, `OpenFFA`, `CTF`, `auto`), cross-game diff guards, and `game: q2` report headers across all three tools.
* `gallery/profiles/q2_refs.json`, `qmap/vprofile.py`, `template/build.sh`, `template/_core.py`, `GUIDE.md`, `README.md`, `AGENTS.md`, `tests/test_checks.py`, `tests/test_vprofile_q2.py`, `tests/test_q2_build.py`: **Quake 2 reference benchmarks (`q2_refs.json`) & `vprofile.py --ref q2duel|q2dm|auto`**:
  - Benchmarked 12 Quake 2 reference maps (`q2duel`: `q2duel1`–`q2duel8` + `koldduel1`; `q2dm`: `q2dm1`, `q2dm3`, `q2rdm2`) in `gallery/profiles/q2_refs.json` (aggregate JSON only; no BSPs) with verticality, combat, item route matrices, spawn/bounds/floor counts, `quakehub.net` splits, and `tool_sha256` provenance.
  - Replaced the pending Q2 `--targets` placeholder in `qmap/vprofile.py` with `load_q2_ref_targets()`, `Q2_SIZE_BANDS`, `--ref q2duel` (Q2 default), `--ref q2dm`, and Q2 `--ref auto` (`<= 1500u` → `q2duel`, `> 1500u` → `q2dm`), and updated `template/build.sh` `VPROFILE_REF` validation.
* `qmap/duelprofile.py`, `qmap/pick_spawns.py`, `qmap/pick_spawns_sym.py`, `qmap/routes.py`, `qmap/check.py`, `gallery/profiles/q2_duel_refs.json`, `qmap/DUELPROFILE.md`, `GUIDE.md`, `README.md`, `AGENTS.md`, `tests/test_duelprofile.py`, `tests/test_bsp.py`, `tests/test_numba_cache.py`: **Quake 2 duel profiler (`q2_duel_refs.json`), Q2 spawn solvers (`pick_spawns*.py`) & Q2 `routes.py`**:
  - Ported `qmap/duelprofile.py` to `IBSP:38`/`QBSP:38` (and `BSP2`/`BSP2-RMQ`) with Q2 `@njit(cache=True)` LOS kernels, `300 u/s` walk, `1,080u` `ATTN_IDLE` PVS-gated respawn sound, Q2 `BA`/`CA`/`JA`/`MH` & weapon roles, calibrated Q2 `trapped_recovery` thresholds (`> 3.5s` weapon / `> 4.9s` CA/JA), `safe_weapon_race_share = None` (`n/a`) when no control items exist, sparse-band skipping, and 11-map Q2 duel reference bands in `gallery/profiles/q2_duel_refs.json`.
  - Ported `qmap/pick_spawns.py` and `qmap/pick_spawns_sym.py` to Q2 mode (`66u` headroom via clip-aware `PLAYER_AIR`, `64×64` `dmspot` flat solid floor & swept-mover clearance, `misc_teleporters`/`item_health_mega` exclusion, and Q2 duel ceilings/thresholds aligned with `duelprofile.py`), and updated `qmap/routes.py` to print `300 u/s` walk and `650 u/s (grapple, best case)` timings on Q2 JSONs.
* `qmap/ctfprofile.py`, `gallery/profiles/q2_ctf_refs.json`, `GUIDE.md`, `README.md`, `AGENTS.md`, `tests/test_ctfprofile.py`, `tests/test_bsp.py`, `tests/test_games.py`, `tests/test_numba_cache.py`: **Quake 2 ThreeWave CTF profiler & `q2ctf1`–`q2ctf5` benchmarks**:
  - Ported `qmap/ctfprofile.py` to `IBSP:38`/`QBSP:38` (and `BSP2`/`BSP2-RMQ`) with `games.py`-sourced physics, Q2 `@njit(cache=True)` `trace.py` LOS & ThreeWave grapple kernels (`650/650 u/s` flight + pull, `64u` hang distance, `SURF_SKY` anchor rejection, `150 u/s` swim, `0.16s` teleporter hold), `item_tech1..4` (`60s` respawn) & `info_player_team1/2` + DM respawn inventory, `game: q2` report headers, and five id ThreeWave CTF reference benchmarks (`q2ctf1`–`q2ctf5`) in `gallery/profiles/q2_ctf_refs.json`.
* `qmap/q2modes.py`, `qmap/combatprofile.py`, `qmap/contact.py`, `qmap/check.py`, `qmap/vprofile.py`, `template/_core.py`, `template/_out.py`, `qmap/COMBATPROFILE.md`, `GUIDE.md`, `README.md`, `AGENTS.md`, `tests/test_q2modes.py`, `tests/test_combatprofile.py`, `tests/test_games.py`, `tests/test_numba_cache.py`, `tests/test_trace.py`: **Quake 2 mode profiles (Duel/TDM/FFA/RA2/Instagib/Freeze Tag), `--instagib` rail report & Q2 `contact.py`**:
  - Added `qmap/q2modes.py` (`--mode duel|tdm|ffa|ra2|instagib|freezetag`) grounded in the Quake 2 reference benchmarks and verified against upstream OpenTDM, OpenFFA, OpenRA2, and Freeze Tag server sources: entity/cap/band validation, multi-arena OpenRA2 `arena` key validation (with single-arena `#1` fallback), Instagib rail sightline checks, and Freeze Tag Numba-accelerated `50u` `MELEE_DISTANCE` thaw-spot & `1000u` `40 Hz` non-sky grapple-route checks.
  - Added `ra2_arena()` and `spawn(..., arena=1..8)` in `template/_core.py`/`_out.py` with per-arena scoping in `qmap/check.py` and `qmap/vprofile.py`, added `combatprofile.py --instagib` rail-only sightline reports (longest hitscan lines, cross-arena sightlines, spawn-to-spawn rail LOS), and extended `qmap/contact.py` to Q2 JSON and compiled BSP29/BSP2/BSP38 maps with per-arena RA2 grouping and symmetric opposing-pair distances.
* `demos/mvd2.py`, `demos/traffic.py`, `demos/vert.py`, `qmap/TRAFFICPROFILE.md`, `GUIDE.md`, `README.md`, `AGENTS.md`, `tests/test_mvd2.py`: **Q2PRO `.mvd2`/`.mvd2.gz` demo reader, OpenTDM match-window handling & 10 Hz `vert.py` hardening**:
  - Added stdlib-only `demos/mvd2.py` reading Q2PRO `.mvd2` and `.mvd2.gz` demos across MVD protocol 37 versions `2009`–`2013` (legacy, `MVF_EXTLIMITS`, and `MVF_EXTLIMITS_2`/v2013 extended wire layouts, `mvd_serverdata` multi-map state resets, `svc_playerinfo` positions/health/armor/dead/weapon `gunindex`, CTF and skin-based team names, and full entity-delta sync) in `demos/mvd.py`'s exact 6-tuple shape.
  - Wired `.mvd2`/`.mvd2.gz` auto-dispatch, per-segment map verification/filtering, skin-based teams, and a hardened OpenTDM match-window state machine (handling timeouts/`PM_FREEZE`, overtime, forfeits, and excluding `vote abort`, admin `break`, and empty-server cancellations) into `demos/traffic.py`, and hardened `demos/vert.py` with `1e-9` boundary tolerance for uniform 10 Hz timestamps plus a configurable `win=` parameter (`win=0.8` option for Q2 flat-jump audits).
* `examples/q2_duel_turbine/`, `examples/q2_ffa_silo/`, `examples/q2_ctf_conduit/`, `gallery/q2_*_{plan,views,q2pro}.jpg`, `gallery/GALLERY.md`, `template/_items.py`, `template/_itemh.py`, `qmap/ITEMS.md`, `GUIDE.md`, `README.md`, `AGENTS.md`, `tests/test_q2_examples.py`, `tests/test_games.py`: **three reproducible Quake 2 example maps, `GUIDE.md` Quake 2 chapter & Q2 shard/pickup demos**:
  - Added three frozen, byte-identical Quake 2 (`IBSP:38`) reference maps with procedural 24-bit RGB `texgen_*.py`, `profile.json`, Q2PRO-calibrated software renders, and live Q2PRO screenshots in `gallery/`: `examples/q2_duel_turbine` (asymmetric 4-tier OpenTDM 1v1 duel), `examples/q2_ffa_silo` (rotational 4-tier OpenFFA 4–6p), and `examples/q2_ctf_conduit` (mirror ThreeWave CTF 4v4–6v6 with 3 LOS-independent mid lanes and non-sky grapple routes), guarded by `tests/test_q2_examples.py`.
  - Added **Section 14 (`Quake 2 design, pipeline, and gotchas`)** to `GUIDE.md` (Q1-vs-Q2 design differences, `64×64×8` `dmspot` pads, default `.pak` packaging, per-map `TEXSET` & beta `.pak` VFS shadowing, and 15 Quake 2 gotchas including `q2tex.save_q2_skybox()`), added a Q2 4-shard `item_armor_shard` trail and secondary DM pickup examples (`item_adrenaline`, `item_power_shield`, `item_pack`, `weapon_bfg`) to `template/_items.py` plus `item_tech1..4` to `template/_itemh.py`, and updated `gallery/GALLERY.md`, `qmap/ITEMS.md`, `README.md`, and `AGENTS.md`.
* `qmap/trace.py`, `qmap/vprofile.py`, `qmap/combatprofile.py`, `qmap/COMBATPROFILE.md`, `gallery/profiles/*.json`, `gallery/GALLERY.md`, `GUIDE.md`, `AGENTS.md`, `tests/test_trace.py`, `tests/test_checks.py`, `tests/test_vprofile_q2.py`, `tests/test_rj_plat.py`: **BSP38 leaf/probe accuracy, arena deep horizontal drop-offs & hazard-floor slab guards**:
  - Fixed `qmap/trace.py:q2_scan_floors()` so open floors in Q2 BSP38 leaves tagged with non-splitting `CONTENTS_PLAYERCLIP` or `CONTENTS_WINDOW` brushes are no longer dropped (restricting the void-shell post-check to `CONTENTS_SOLID`), and added `_q2_point_mask_solid()` in `qmap/vprofile.py` so `S0`, `_check_diag_ramps()`, and `_check_items_solid_q2()` test exact `MASK_SOLID` brush containment in `CONTENTS_WINDOW`-tagged leaves.
  - Modeled arena-mode deep horizontal run-off drop-offs (`64u < drop <= 512u`, `h_dist <= 256u`, batched `@njit` parabolic standing-box sweep with Q1/Q2 `trigger_hurt` dwell-time semantics) in `qmap/vprofile.py` for both Q1 and Q2, and guarded 1-cell `'drop'` and running `'gap'`/`'momentum_gap'` edges against tunneling through slime/lava pool solid floor slabs into dry rooms below (preserving slab-free hanging lava shafts); recalibrated classic reference baselines in `gallery/profiles/` (`profiles.json`, `large_refs.json`, `combat_refs.json`, `duel_refs.json`, `ctf_refs.json`) and docs.
* `qmap/check.py`, `qmap/vprofile.py`, `qmap/pick_spawns.py`, `qmap/pick_spawns_sym.py`, `README.md`, `AGENTS.md`, `tests/test_mechanics.py`, `tests/test_clip.py`, `tests/test_rj_plat.py`, `tests/test_vprofile_q2.py`, `tests/test_trace.py`: **spawn-vs-mover/`trigger_hurt`/runway guards & carved-away stair / floating `CLIP` floor detection**:
  - Excluded active MP brush movers (`func_plat` pits/shafts, closed/swept doors, gates, buttons, `func_train` paths), active `trigger_hurt` volumes, Q2 `dmspot` pads, and Q1 teleporter `96u` forward exit runways in `pick_spawns.py` and `pick_spawns_sym.py`, and flagged MP spawns overlapping brush movers, `dmspot` pads, or active `trigger_hurt` volumes in both `qmap/check.py` (preserving lift starts in `--mode sp` while catching buried initial starts) and `qmap/vprofile.py --check` (`spawns_obstructed`).
  - Extended `qmap/check.py` to verify every `(i, j)` cell across each recorded `STAIRS` entry's full width still has visible solid tread geometry in pre-`CLIP` `AIR` (flagging carved-away clipped or unclipped stairs in `blocked_stairs`) and added `check_floating_clips()` (`FLOATING CLIP FLOORS:`, `> 24u` over visual air with orthogonal-neighbor plank-bridge tolerance); added Numba-accelerated `_scan_floating_clip_floors()` (`FLOATING CLIP FLOOR:`, strict `> 24u` gap threshold) in `qmap/vprofile.py --check` for Q1 (hull-0 vs. hull-1 with `±20u` 2u-stepped support search and `f + 1.5` wall exclusion) and Q2 (`MASK_SOLID` vs. `MASK_PLAYERSOLID` full `32×32` box sweep).
* `qmap/numba_cache.py`, `qmap/vprofile.py`, `qmap/ctfprofile.py`, `qmap/combatprofile.py`, `qmap/duelprofile.py`, `qmap/q2modes.py`, `AGENTS.md`, `tests/test_numba_cache.py`, `tests/test_ctfprofile.py`, `tests/test_combatprofile.py`: **content-addressed cross-module `@njit(cache=True)` cache invalidation**:
  - Added `qmap/numba_cache.py` (`bind_module_caches`, `bind_dispatcher_cache`, `discover_dependency_files`) folding transitive cross-module `@njit` dependency SHA-256 digests into Numba's per-kernel `_source_stamp` so edits to shared helpers (`trace.py`, `vprofile.py`, `combatprofile.py`) automatically invalidate caller `.nbi`/`.nbc` caches without manual `__pycache__` clearing while preserving warm-run cache hits and unrelated sibling caches; parameterized cross-module scalar constants in `ctfprofile.py` and `combatprofile.py`, and added isolated subprocess + repo-wide invariant tests in `tests/test_numba_cache.py` (including same-second `.pyc` mtime+size flake hardening).

# v4.8.0 (two-way & pit/drop-in teleporters, clip() smoothing, ambient soundscapes, MP doors/items/powerups, SP ammo budgets, hub DM safety & leftover blockout checks)

* **Migration note (syncing existing maps or scripts to 4.8.0)**:
  - **Safe partial `_out.py` sync (`template/_out.py`)**: `CLIPS`, `AMBIENTS`, and `TELE_DESTS` are guarded with `'X' in globals()`, so re-syncing `_out.py` without `_core.py` will not break existing maps.
  - **Health & big-ammo labels (`template/_itemh.py`, `qmap/pick_spawns.py`)**: Re-syncing `_itemh.py` changes Q1 `flags=1` big-ammo plan labels from `s`/`n`/`r`/`c` to `s40`/`n50`/`r10`/`c12` and now raises `ValueError` for invalid `item('item_health', ..., flags=3)` (`H_ROTTEN | H_MEGA`); `pick_spawns.py` now labels `flags=3` as `H15` instead of `MH` to match QuakeC `H_ROTTEN`-before-`H_MEGA` precedence.
  - **Hub DM-spawn coverage (`qmap/episode.py check --strict`)**: Hub maps with zero active `info_player_deathmatch` spawns now emit a warning when sibling episode maps place DM spawns, causing `--strict` runs to fail until fallback DM spawns are added to the hub.
  - **Shared tools (no template re-sync needed)**: `qmap/check.py` now reports advisory `LEFTOVER BLOCKOUT TEXTURES` warnings on mixed custom + blockout maps and teleporter destination-vs-trigger overlap/loop findings as `runtime mechanics` `PROBLEMS` on existing maps; `qmap/texcheck.py` reports `leftover-blockout` findings (failing `--strict` unless fixed or `--ignore leftover-blockout` is passed); `qmap/itemprofile.py` report lines gained `(<h15>xH15 + <h25>xH25)` and `(<N>sm+<M>big)` suffixes (only relevant to scripts parsing its text output; `loose_ammo` totals are unchanged).

* `template/_core.py`, `template/_layout.py`, `template/_out.py`, `qmap/check.py`, `qmap/texcheck.py`, `GUIDE.md`, `AGENTS.md`, `README.md`, `tests/test_mechanics.py`, `tests/test_q2_writer_check.py`: **two-way `tele_pair()`, floor/pit `tele_pit()`, shared `tele_dest()`, elevated Q1 `drop_in=True` exits & loop/clearance checks**:
  - Added `tele_pair(a, b=None, ...)` supporting recessed, flush, and mixed per-end specs across Q1 and Q2: pre-snaps across-wall centers to `32 mod 64`, places outward-facing arrivals at safe clearance (`32u` in Q1, `48u` recessed / `80u` flush in Q2 so `64×64` `misc_teleporter` and `misc_teleporter_dest` pads abut without overlap), omits separate exit mats, records reciprocal `pair` indices in `TELE_FIXTURES`, propagates `TEAM_PAIR`, and deduplicates self-symmetric pairs under `SYM='rotate'|'mirror'`; exercised alongside one-way `tele_gate()` in `template/_layout.py`.
  - Added `tele_dest(name, dx, dy, dz, ang, *, mat=None, drop_in=False, sym=True)` for shared named destinations (`info_teleport_destination` in Q1, `misc_teleporter_dest` in Q2, exported in `dump_data()` and checked by `wiring_warnings()`) and `tele_pit(rect, z, ...)` for flush (`depth=0`) and carved recessed (`depth=16`/`32`/`48`...) floor/pit teleporter pads with optional 16u non-solid rim collar, horizontal warp pad, and matched sunk trigger; supported `dest=name` and Q1-only `drop_in=True` elevated mid-air arrivals (rejected in Q2) on `tele_pit()`, `teleporter()`, `tele_gate()`, and `tele_recess()`, and `dest=name` on `reset_zone()`.
  - Added destination-vs-trigger overlap/loop checks (Q1 `trigger_teleport` and Q2 `misc_teleporter` trigger & `64×64` pad collisions), `tele_pit` floor/headroom/5-face-enclosure/rim-collar validation, and Q1 `drop_in=True` elevated-exit checks (`dz+35..dz+91` arrival clearance, landing floor, `<= 224u` dry fall or water landing, drop-column loop/spawn-telefrag checks, `300 u/s` parabolic airborne arc + 96u post-landing runway requiring `waterlevel 2` at `feet + 28` to damp drift, and landing-floor reachability resolution) in `qmap/check.py`, plus skipped thin `< 16u` vertical edges of 4u `tele_pit` warp pads in `qmap/texcheck.py:portal_checks()`.
  - **Known limitation:** `qmap/vprofile.py` does not follow elevated `drop_in=True` exits yet, so `build.sh` may report a false dead-end or blind pocket at the source pad until `vprofile.py` drop-resolution lands.
* `template/_core.py`, `template/_layout.py`, `template/_out.py`, `template/build.sh`, `qmap/check.py`, `qmap/texcheck.py`, `GUIDE.md`, `AGENTS.md`, `tests/test_clip.py`, `tests/test_texcheck.py`, `tests/test_q2_writer_check.py`: **invisible player-only `clip()` / `PLAYERCLIP` movement smoothing & opt-in `stairs(..., clip=True)`**:
  - Added symmetry-aware `clip(geom, z0, z1, axis=None, rev=False, z_base=None, sym=True)` supporting axis-aligned box shims, CCW convex vertical bevel prisms (auto-reversing winding under `SYM='mirror'`), and axial clip ramps without mutating visual `cols`, plus opt-in `stairs(..., clip=True)` overlaying a flush interior clip ramp (`z_from + 16` → `z_to`) with a 16u 45° step-0 → step-1 entry bevel; exercised on both template demo staircases and a 45° buttress bevel in `template/_layout.py`.
  - Emitted `CLIPS` into `worldspawn` as Q1 `'clip'` brushes (solid in hulls 1 & 2, absent from hull 0) or Q2 `map_tex('bk_clip')` brushes (inheriting `.wal_json` when present or emitting explicit `CONTENTS_PLAYERCLIP | CONTENTS_DETAIL` and `SURF_NODRAW` trailing ints for custom Q2 `TEXSET`s), exported `'clips'` in `dump_data()`, and filtered harmless Q1/Q2 `qbsp` clip warnings in `template/build.sh`.
  - Separated `PLAYER_AIR` (`build_player_air()`) from visual `AIR` across `qmap/check.py` — including player-hull `check_mechanics()` checks (teleporter stance/runway/drop-in, `tele_pit` opening headroom, touch-button stance, and `func_plat` rider headroom) while keeping structural backing/enclosure, mover sweeps, sightlines, and shootable-button exposure visual-only (using a `0.5 * C * C` cell-overlap threshold so thin 4u flush wall shims don't shrink 16u doorways) — and added a dual-hull `_cell_standable()` fallback in `qmap/texcheck.py` so dark treads under clipped stair ramps stay covered without affecting plain visible steps or full-height clip barriers.
* `template/_core.py`, `template/_layout.py`, `template/_out.py`, `GUIDE.md`, `AGENTS.md`, `tests/test_primitives.py`, `tests/test_q2_writer_check.py`: **positional `ambient()` soundscape helper (`ambient_*` in Q1 / `target_speaker` in Q2) & soundscape guidance**:
  - Added symmetry-aware `ambient(kind, x, y, z, sym=True, ...)` (with center/axis deduplication, bounds validation, and Q2 in-solid stderr notice): maps short aliases or canonical classnames to all 9 vanilla Q1 `ambient_*` entities (rejecting Q2-only kwargs), or emits Q2 `target_speaker` entities from stock `baseq2/sound/world/` presets or clean `sound/`-relative `.wav` paths (looped-on default, looped-off, triggered one-shot with `volume`/`attenuation`/`reliable`/`targetname`, and valid Q2 speaker/rerelease spawnflags).
  - Emitted `AMBIENTS` in `template/_out.py`, exported `'ambients'` in `dump_data()`, included Q2 `target_speaker` `targetname`s in `wiring_warnings()`, exercised two demo emitters in `template/_layout.py`, and added Q1/Q2 soundscape design guidance in `GUIDE.md`.
* `template/_core.py`, `template/_layout.py`, `qmap/check.py`, `qmap/vprofile.py`, `GUIDE.md`, `tests/test_mechanics.py`, `tests/test_q2_build.py`: **multiplayer doors & multi-switch buttons (`func_door`, `func_button`) & touch-button blind-pocket exemptions**:
  - Extended `door(..., button=...)` to accept either a single button dict or a non-empty list/tuple of button dicts (preserving independent per-half targetnames under `sym=True` and Q2's omission of `DOOR_DONT_LINK=4`), exercised a fast touch-open MP choke shutter and a two-switch (touch + shootable) symmetric MP shutter in `template/_layout.py`, and documented classic MP door/button roles, prevalence, and speed/wait tuning in `GUIDE.md`.
  - Exempted touch `func_button` (`health=0`) front-activation alcoves (oriented by push `angle` so POIs cannot leak through backing walls, while keeping shootable buttons strict) from `BLIND POCKETS` in both `qmap/check.py:check_pockets()` and `qmap/vprofile.py:_bsp_pockets()`.
* `template/_itemh.py`, `template/_items.py`, `qmap/itemprofile.py`, `qmap/pick_spawns.py`, `qmap/ITEMS.md`, `gallery/items/README.md`, `GUIDE.md`, `tests/test_games.py`: **classic health (`H15`), big ammo crates (`flags=1`), `itemprofile.py` splits & TDM/CTF powerups beyond Quad**:
  - Surfaced Q1 `H15` (`item_health`, `flags=1`, rejecting invalid `flags=3` and aligning `pick_spawns._item_label()` with QuakeC `H_ROTTEN`-before-`H_MEGA` precedence) and Q1 big ammo crates (`flags=1` `WEAPON_BIG2`, with distinct `BIG_AMMO_SHORT` plan labels `r10`/`c12`/`n50`/`s40`), exercised mixed Q1/Q2 health tiers and big/small Q1 ammo crates in `template/_items.py`, and documented all four Q1 powerups (`QUAD`, `PENT`, `RING`, `SUIT`) in `template/_itemh.py`, `template/_items.py`, and `GUIDE.md`.
  - Extended `qmap/itemprofile.py` to report `(<h15>xH15 + <h25>xH25)` beside `regular health` and per-ammo `loose_ammo_boxes` (`(Nsm+Mbig)`) beside `standard loose ammo` without altering existing `loose_ammo` totals, updated `qmap/ITEMS.md` and `gallery/items/README.md` classic tables with `H15`/`H25` and big/total ammo columns, and added classic-calibrated `H15`/big-ammo/powerup guidance in `GUIDE.md`.
* `qmap/check.py`, `qmap/episode.py`, `GUIDE.md`, `README.md`, `AGENTS.md`, `tests/test_sp_verification.py`, `tests/test_episode.py`: **automated per-skill SP monster HP vs. ammo budget audit, hub DM spawn safety & SP-in-DM / ezQuake SP docs**:
  - Added stdlib-only Q1 SP combat-budget tables and helpers (`compute_sp_budget()`, `compute_sp_budget_from_json()`, `format_sp_budget()`) in `qmap/check.py`, wired into `check_map(..., mode='sp', sp_budget_profile='standalone'|'carryover')` (`--sp-budget-profile` CLI flag) and `qmap/episode.py check` (across `.bsp`, `.map`, and `.json` with exact 3-way parity, auto-selecting `carryover` for non-entry/non-hub maps with incoming non-hub `trigger_changelevel` links and `standalone` otherwise): computes per-skill live combat monster HP (excluding crucified zombies and mechanic-killed bosses, including `monster_ogre_marksman`), non-secret usable ammo nominal damage (excluding secret caches, unusable ammo without a matching weapon, and DM-only `1792` pickups), monster-drop cushion, health/armor totals, and non-blocking advisory ratio & unrecognized-monster notes. Both tools exclude `trigger_secret` caches, while `check.py` also excludes `func_door_secret` alcoves (and emits a divergence note when a `func_door_secret` alcove has no `trigger_secret` for `episode.py` to see).
  - Scaffolded two fallback `info_player_deathmatch` spawns in `episode.py init --hub`, tracked active DM spawn counts (`dm xN`, ignoring `spawnflags & 2048`) and hub DM spawn coverage warnings in `episode.py check` when sibling maps place DM spawns, and added dedicated SP-in-DM (`deathmatch > 0` / `not_dm=True`) best-practices and 3-command `ezQuake`/`nQuake` SP launch docs in `GUIDE.md`.
* `qmap/check.py`, `qmap/texcheck.py`, `template/_out.py`, `qmap/TEXCHECK.md`, `GUIDE.md`, `README.md`, `AGENTS.md`, `tests/test_checks.py`, `tests/test_texcheck.py`: **leftover `bk_*` / `*_bk` blockout texture warnings in visual passes**:
  - Added shared stdlib-only `is_blockout_texture()` and `is_tool_texture()` classifiers in `qmap/check.py` (imported by `texcheck.py`) covering `bk_*`, `*bk_tele`, `sky_bk`, `*water_bk`, `*lava_bk`, and `*slime_bk` across Q1 flat names and Q2 `<texset>/<name>` while excluding invisible compiler/clip tools (`clip`, `trigger`, `skip`, `hint`, `hintskip`, `origin`, and Q2 `bk_clip`).
  - Exported resolved `surface_textures` (sampling live air-span room themes — skipping overwritten/re-carved themes — and active `band`/`wall_lo`/`glass`/`strp`/`trim` wall roles, wall lamps, inlays, active `edge_tex`, ramps, and `diag_ramps`) in `template/_out.py:dump_data()`, and added `check_blockout_textures()` (`blockout_warnings`, printing `LEFTOVER BLOCKOUT TEXTURES` on Q1/Q2 builds across `surface_textures`, movers, liquids, decals, arch trims, teleporter fixtures, sloped ceilings, trusses, and buttresses, including legacy JSONs) in `qmap/check.py` and `blockout_texture_checks()` (`leftover-blockout`, supporting `--ignore leftover-blockout` and `--strict` over compiled BSP and `.map` faces including recessed mover jambs) in `qmap/texcheck.py`.

# v4.7.1 (collision & walkability guards, deceptive 38..56u openings, SP lock-bypass & hybrid DM checks, per-face mover UVs, sky-curtain & panel lint, and CLI ergonomics)

* **Migration note (syncing existing maps or scripts to 4.7.1)**:
  - **Per-face mover defaults (`template/_core.py`, `template/_out.py`)**: `button()` now applies `tex` only to its front activation face, `plat()` only to its `+Z` top deck, `door()`/`episode_gate()`/`boss_gate()` default narrow perimeter edges to `EDGE_TEX` (when `world_u=False`), and `secret_door()` defaults to `world_u=True, side_tex=None`. Re-syncing `_core.py`/`_out.py` changes how existing movers are textured (pass `side_tex=<tex>` or `world_u=False` where uniform/local texturing is desired).
  - **`build.sh` `--ref auto` (`template/build.sh`, `qmap/vprofile.py`)**: With no `REF` set in `_core.py`, arena and Q2 builds now run `vprofile.py --check --targets --ref auto`, evaluating large maps (`travel_median > 1160`) against the large classic reference pool instead of `duel` (pin `REF = 'duel'` in `_core.py` or pass `VPROFILE_REF=duel` to keep the compact duel pool).
  - **Strict CLI flag parsing (`qmap/*.py`)**: `vprofile.py` now exits `2` on unknown or abbreviated flags (previously silently ignored), and the other `qmap/*.py` CLIs reject abbreviated flags instead of prefix-matching — scripts with flag typos or abbreviations will now fail fast.
  - **Strict `> 56u` clearance (`qmap/check.py`, `template/_core.py`)**: Exact `56u` floor-to-ceiling gaps now count as blocked in `check.py`, and `arch_door()` springs at `<= z0 + 56` now fail the spring-height assertion.

* `qmap/check.py`, `qmap/vprofile.py`, `template/_core.py`, `GUIDE.md`, `AGENTS.md`, `tests/test_checks.py`, `tests/test_mechanics.py`, `tests/test_primitives.py`, `tests/test_sp_verification.py`: **strict `> 56u` hull clearance, `64u` dry-lip waterjump headroom & axial `ramp()` walkability validation**:
  - Tightened standing-hull clearance predicates across `qmap/check.py` and `template/_core.py:arch_door()` from `>= 56u` (`>= head_h`) to strictly `> head_h` (matching `qbsp` hull 1 and Q2 standing collision where exact `56u` gaps compile zero-volume solid, while preserving Q2's `>= 66u` spawn/teleporter-exit headroom), and added `WATERJUMP_HEADROOM_EXTRA = 8` (`>= 64u` total headroom) over dry swim-out lips in `check.py` and `vprofile.py` while keeping strict `> head_h` on submerged ledges.
  - Added bidirectional walk-only `BLOCKED RAMPS` validation for companion-JSON `ramps` entries in both `qmap/check.py` (including an `overwritten (carve after ramp?)` diagnostic when a later `carve()` erases a ramp stand-in) and `qmap/vprofile.py --check`, catching vault/ceiling overhangs at ramp mouths even when alternate routes exist.
* `qmap/check.py`, `qmap/vprofile.py`, `GUIDE.md`, `AGENTS.md`, `README.md`, `tests/test_checks.py`, `tests/test_primitives.py`, `tests/test_vprofile_q2.py`: **deceptive `38..56u` sub-hull vertical opening detection & 2D rotated/wide ramp taper exemption**:
  - Added `check_vertical_openings()` (`DECEPTIVE VERTICAL OPENINGS:`) in `qmap/check.py` and `_scan_vertical_openings()` (`VERTICAL OPENING`, using a cached Numba hull-0 5-point axial sub-cell stencil with 7-step bisection against real hull-1 reachability) in `qmap/vprofile.py --check` to flag wide (`>= 48u`) `[38..56u]` overhangs and lintels that look passable in hull 0 but block Quake 1 hull 1 (skipping Q2 crouching, `<= 36u` sight/grenade windows, unreachable clerestories, and lava/slime-bottomed gaps).
  - Added a 2D clearance-gradient taper detector (`_find_2d_taper_cells()`, sharing `min_taper_rate = 3.75` u/cell with 1D `_trim_taper_ends()`) in `qmap/vprofile.py` so freestanding rotated (`0–82.5°`) and wide diagonal (`1:2`–`1:4`) ramps are exempted cleanly while walled ramps, shallow `1:8`–`1:48` soffits, `flat + taper` hybrids, bevelled slabs, and crossing-sloped doorways remain flagged.
* `qmap/check.py`, `template/_core.py`, `template/_layout.py`, `template/_out.py`, `GUIDE.md`, `AGENTS.md`, `README.md`, `tests/test_checks.py`, `tests/test_mechanics.py`, `tests/test_primitives.py`, `tests/test_sp_primitives.py`, `tests/test_sp_verification.py`: **structural, fixture & placement guards (floating slabs & lamps, truss/buttress backing, teleporter room-side clearance, button backing, crucified zombies, clipped `panel()` decals & `arch_door` trim protrusion)**:
  - Made `truss(..., solid=None)` evaluate knee clearance piecewise over tie-beam vs. end knee zones (recording `'ceil_slope'` stand-ins for solid knees), lowered `tele_recess()`/`tele_gate()` minimum `height` from `96` to `80`, added room-side outer-frame and `64×64` threshold-mat clearance checks in `check_mechanics()`, and added `check_arch_backing()` (`TRUSSES/BUTTRESSES`) verifying solid non-sky wall/ceiling backing for `truss()` and `buttress()` (fixing a doorway-overlapping south buttress in `template/_layout.py`).
  - Expanded `check_floating_solids()` to flag unanchored `bridge`/`canopy`/`overhang`/`perch` slabs in arena/SP modes (with `mat='float'` and `--mode race` opt-outs plus shallow `< 64u` ceiling-flush `canopy`/`overhang` coffer exemptions) and added Pass 3 flagging physical `'lamp'` brushes lacking a flush solid non-sky/non-lamp ceiling above every cell in all modes (with matching `stderr` diagnostics on direct flat `lamp()` calls and tightened `_lamp_spot()`).
  - Hardened `is_solid()` against `NON_SUPPORT_MATS`, added full-footprint solid non-sky backing checks for touch and shootable `func_button` switches in `check_mechanics()`, replaced the unconditional crucified-zombie skip in `check_monsters()` with a `0..16u` solid wall-backing and `<= 4u` max-embed check, added `check_panels()` (`PANELS:`) flagging `panel()` decals clipped by flat/sloped ceilings, grid solids, or prisms, and added `check_arch_trims()` (`ARCH TRIMS:` + `ARCH_TRIMS` JSON export and call-time `arch_door()` `stderr` note) flagging `arch_door(..., trim=True)` ring brushes protruding through walkable upper floors.
* `qmap/check.py`, `template/_core.py`, `GUIDE.md`, `AGENTS.md`, `tests/test_sp_primitives.py`, `tests/test_sp_verification.py`: **SP locked-door & key bypass detection, `func_plat` boundary fix & hybrid SP+DM `deathmatch > 0` item/flag checks**:
  - Added per-skill lock-bypass detection in `qmap/check.py --mode sp` (hard `sp_problems` when both opposite sides of a sealed Silver/Gold key door remain reachable; advisory `sp_notes` for targeted doors and downstream exit-only bypasses), with a monotone BFS fast-path, `--allow-lock-bypass` CLI/API opt-out, and per-door `door(..., allow_bypass=True)` metadata opt-out, plus filtered `func_plat` boarding/disembarking edges against solid walls and flush closed doors (`_plat_edge_origin`).
  - Added a `deathmatch > 0` item-overlap pass in `qmap/check.py --mode sp` when `info_player_deathmatch` spawns are present (flagging disjoint-skill co-located items missing `SPAWNFLAG_NOT_DEATHMATCH (2048)`), skipped `not_dm` items in SP DM-spawn proximity checks, added advisory `NOT_DEATHMATCH (2048)` notes for keys, sigils, and key-locked doors on hybrid SP+DM maps, and added `not_dm=False` to `door()`.
* `template/_core.py`, `template/_out.py`, `qmap/check.py`, `GUIDE.md`, `AGENTS.md`, `qmap/TEXCHECK.md`, `tests/test_mechanics.py`, `tests/test_primitives.py`, `tests/test_q2_writer_check.py`: **per-face mover textures/centering/`world_u`, `point_light()` `_color` overrides & stacked `stairs()` warnings**:
  - Extended `profile_brush()` with `side_tex`, `fit`, `tex_px`, `broad_axis`, `face_normal`, `center`, `world_u`, and `world_v` (plus map-wide `MOVER_TEX_CENTER` alongside `EDGE_TEX`) across Q1 and Q2 modes: `button()` restricts `tex` to the front activation face, `plat()` restricts `tex` to the `+Z` deck, `door()`/`episode_gate()`/`boss_gate()` default narrow perimeter edges to `EDGE_TEX` with 1:1 `center=` and Valve 220 `fit=True` options, and `secret_door()` defaults to `world_u=True` and `side_tex=None` with per-face adjacent-room wall V-phase alignment so disguised walls stay flush with surrounding masonry.
  - Added per-light 6th-tuple `_color` overrides in `template/_out.py` and symmetry-aware `point_light(x, y, z, value, wait='0.75', color=None, sym=True)` in `template/_core.py`, plus stacked-room `STAIR_WARNINGS` (`stair_warnings()`, echoed under `STAIR WARNINGS` in `qmap/check.py`) when `stairs(..., base=None)` runs above already-carved lower air.
* `qmap/texcheck.py`, `qmap/check.py`, `template/_core.py`, `template/_out.py`, `qmap/TEXCHECK.md`, `GUIDE.md`, `AGENTS.md`, `README.md`, `tests/test_texcheck.py`, `tests/test_checks.py`, `tests/test_primitives.py`: **sky-curtain lint, `TEAM_PAIR` cross-team symmetry checks, `panel-tile-fraction` lint & `float32` lightmap-extent parity**:
  - Added vertical `sky*` drop-curtain detection in `qmap/texcheck.py` (`sky-curtain`, supporting both compiled BSPs and `.map`-only scans while allowing solid-parapet perimeter skybox walls) and grid-level `check_sky_curtains()` (`SKY CURTAINS:`) in `qmap/check.py`.
  - Added bidirectional `TEAM_PAIR` propagation from `carve_pair()` across symmetric `carve()`, `arch_door()`, `tele_recess()`, and `rotunda()` calls, exported `sym`, `team_pair`, and compact half-split `room_themes` in `template/_out.py:dump_data()`, and added `check_team_symmetry()` (`TEAM SYMMETRY:`) in `qmap/check.py` catching `team_pair`, `split_halves()` `<theme>`/`<theme>_r`, and unpaired `blue*`/`red*` cross-team leaks.
  - Added advisory `panel-tile-fraction` lint (`panel_tile_checks()`, auditing `func_plat` tops by default plus repeatable `--panel-texture GLOB`) in `qmap/texcheck.py`, and replaced the duplicated `float64` extent calculation in `dark_floor_checks()` with `render.face_lightmap_extents()` so UV coordinates round to `float32` before `floor`/`ceil`, preventing +1 luxel inflation, corrupted row strides, and lighting-lump over-read `ValueError`s.
* `qmap/vprofile.py`, `qmap/ctfprofile.py`, `qmap/itemprofile.py`, `qmap/combatprofile.py`, `qmap/duelprofile.py`, `qmap/trafficprofile.py`, `qmap/episode.py`, `qmap/itemcheck.py`, `qmap/pick_spawns.py`, `qmap/q2tex.py`, `qmap/render.py`, `qmap/texcheck.py`, `qmap/view_sheet.py`, `qmap/ITEMS.md`, `template/_core.py`, `template/build.sh`, `GUIDE.md`, `AGENTS.md`, `README.md`, `tests/test_checks.py`, `tests/test_ctfprofile.py`, `tests/test_rj_plat.py`, `tests/test_q2_build.py`: **unified `--png`/`--png-dir` profiler flags, `allow_abbrev=False` across `qmap/*.py` & `vprofile.py --ref auto`**:
  - Unified single-map `--png FILE` and multi-map `--png-dir DIR` (with mutual-exclusion and multi-BSP exit-2 guards) across all six `*profile.py` tools, migrated `qmap/vprofile.py` to `argparse` with `parse_intermixed_args()`, and set `allow_abbrev=False` on every `ArgumentParser` and subparser across `qmap/*.py` so abbreviated or unknown flags fail cleanly instead of being silently ignored (`vprofile.py`) or prefix-matching.
  - Added size-based `--ref auto` (`travel_median <= 1160` → `duel`, `> 1160` → `large`; direct CLI default remains `--ref duel`) to `qmap/vprofile.py`, `REF = 'auto'` to `template/_core.py`, and `VPROFILE_REF` resolution/validation (`env` > `_core.py` `REF` > `auto`) in `template/build.sh` for both Q1 and Q2 `--targets` runs.

# v4.7.0 (Quake 2 Milestone 1: build pipeline, PNG + .wal_json textures, Q2 writer/checks, shared BSP reader, Numba brush tracing, BSP38 vprofile & RGB renderer)

* `template/build.sh`, `template/q2smoke/`, `AGENTS.md`, `tests/test_q2_build.py`: **Quake 2 build pipeline (`GAME=q2`) & zero-asset `q2smoke` harness**:
  - Extended `template/build.sh` to accept `GAME=q1` (default, unchanged) or `GAME=q2` (`ERICW_Q2` with fallback to `ERICW`, `-q2bsp -path <dir> -nodefaultpaths` requiring no `baseq2` install, validated `0..1` `Q2_MINLIGHT` defaulting to `0.04` to match Q1's `5` on `ericw-tools`'s Q2 scale, optional explicit `.map` arg / `BUILD_MAP=`, and clear `SKIP:` messages for tools not yet supporting Q2 such as `TEXCHECK=1` `texcheck.py`).
  - Added the standalone one-room `template/q2smoke/` harness (`maps/smoke.map`, deterministic procedural 24-bit RGB PNGs + `.wal_json` sidecars under `textures/bktex/`, and stdlib-only `gen_textures.py` with zero id Software assets) exercising `IBSP:38` compilation, `info_player_start` + `info_player_deathmatch`, `SURF_LIGHT`, `SURF_SKY`, non-solid `CONTENTS_MIST`, and 1:1 UV scale on a non-square `128×32` PNG.
* `qmap/games.py`, `qmap/vprofile.py`, `qmap/check.py`, `qmap/combatprofile.py`, `qmap/itemprofile.py`, `qmap/ITEMS.md`, `template/_itemh.py`, `template/_out.py`, `AGENTS.md`, `tests/test_games.py`: **per-game constants, physics & Quake 2 multiplayer item vocabulary (`qmap/games.py`)**:
  - Added stdlib-only `qmap/games.py` (`games.QW`, `games.Q2`, `get_game()`) holding frozen `GameSpec` tables with primary-source citations: standing/ducked/pickup boxes (centered Q2 `-15..15` pickup box resting at `+15`, written at `floor + 16`, with no Q1 `CORNER` shift), movement/physics (`step_height`, `jump_height` `56u` matching Q2's airborne 18u step-up, `max_speed`, `gravity`, hearing distance), weapon numbers, spawn/teleporter/push entity metadata, and the complete 33-entry placeable Q2 multiplayer item & DM respawn table (documented in `qmap/ITEMS.md`, rejecting `weapon_blaster` and non-zero item `spawnflags`).
  - Replaced matching hardcoded literals across `vprofile.py`, `check.py`, `combatprofile.py`, and `itemprofile.py` (passing constants explicitly into cached `@njit` kernels and supporting centered Q2 items in `itemprofile` library helpers).
* `qmap/q2tex.py`, `template/texgen_blockout.py`, `qmap/texgen.py`, `qmap/texgen_cistern.py`, `qmap/texgen_runic.py`, `template/_core.py`, `AGENTS.md`, `tests/test_q2tex.py`: **Quake 2 24-bit RGB PNG + `.wal_json` texture pipeline**:
  - Added `qmap/q2tex.py` writing unquantized 24-bit RGB PNGs paired with validated `.wal_json` sidecars (`contents`, `flags`, `value`, `width`, `height`, sidecar `"animation"` chains replacing Q1 `+0..+9` prefixes, `textures/`-relative `<set>/<name>` validation up to 31 chars, and surface-role presets for `solid_wall`, `floor`, `sky`, `light`, `mist`, `liquid`/`water`/`lava`/`slime`, and `player_clip`) — no palette file, no `.wal`, no `.pak`, and no `fsq.py` or `makewad.py`.
  - Added `--game q2` / `GAME=q2` mode to `template/texgen_blockout.py` (58 blockout textures including `MIST`, `PLAYERCLIP`, liquids, and a looping sidecar-animated pair) and `qmap/texgen*.py` (lazy-loading `quake_palette.lmp` via `__getattr__`), plus `TEXSET`, `SKY`, and `map_tex()` in `template/_core.py`.
* `template/_core.py`, `template/_items.py`, `template/_out.py`, `template/plan.py`, `template/build.sh`, `qmap/check.py`, `qmap/q2tex.py`, `qmap/pick_spawns.py`, `qmap/pick_spawns_sym.py`, `AGENTS.md`, `tests/test_q2_writer_check.py`: **Quake 2 `.map` writer mode, `check.py --game q2` & Q2 plan/spawn helpers**:
  - Extended `template/_out.py` under `GAME=q2` to emit full Valve 220 brush faces omitting default trailing Q2 ints (inheriting `.wal_json` properties), sidecar-preserving `CONTENTS_MIST | DETAIL` brushes in `worldspawn` replacing `func_*illusionary`, Q2-only `worldspawn` keys (`sky`, `message`, lighting keys), `_color` lights, `0..1`-scaled `func_group` `_minlight`, `info_player_start` + `info_player_deathmatch` + `info_player_team1`/`2`, `info_player_intermission`, `misc_teleporter`/`misc_teleporter_dest`, full-angle `trigger_push`, Q2 `func_plat`/`func_door` (dropping Q1 `spawnflags=4` crusher collision), centered Q2 items, and Q2 demo items in `template/_items.py` — keeping Q1 `.map` and `.json` output byte-identical across `SYM='none'|'rotate'|'mirror'`.
  - Added `--game q1|q2` (auto-detected from generator JSON) to `qmap/check.py`: uses `games.Q2.jump_height` (`56u`) and `66u` spawn/teleporter-exit headroom (`+10u` Q2 placement offset), validates Q2 items/labels (`RL`, `RG`, `BA`, `CA`, `MH`, `QUAD`; no `LG`), Q2 spawns, `misc_teleporter` reachability/traps/exits, and `.wal_json`-backed `liquid_contents`, while explicitly refusing Quake 1-only `--mode race` and `--mode sp` on Q2 (exit `2`).
  - Updated `template/plan.py` to render Q2 liquids from `liquid_contents`, style Q2 `item_health_mega` and powerups distinctly, and keep the arena legend when a Q2 map declares `player_start()`, and updated `qmap/pick_spawns.py` and `qmap/pick_spawns_sym.py` to apply full `ITEMR` clearance to Q2 `item_health_mega`.
* `qmap/bsp.py`, `qmap/vprofile.py`, `qmap/render.py`, `qmap/texcheck.py`, `qmap/itemprofile.py`, `qmap/ctfprofile.py`, `qmap/duelprofile.py`, `qmap/combatprofile.py`, `qmap/trafficprofile.py`, `qmap/episode.py`, `AGENTS.md`, `tests/test_bsp.py`, `tests/test_duelprofile.py`, `tests/test_episode.py`: **shared binary BSP reader (`qmap/bsp.py`) across Q1 & Q2 formats**:
  - Added `qmap/bsp.py` reading Quake 1 (`BSP29`, `BSP2`, `BSP2-RMQ`) and Quake 2 (`IBSP:38` with 4-byte `uint16` edges and Qbism `QBSP:38` with 8-byte `uint32` edges): version detection with descriptive `UnsupportedBSPVersionError` (naming file and version), canonical lump access, shared entity parsing (`parse_entities`/`read_entities`), zero-copy NumPy structured views (including Q2 `brushes`, signed `brushsides`, `areas`, and `areaportals`), extended BSP29 clipnodes up to `65,520`, and flat writable C-contiguous Numba-ready `collision_arrays()`.
  - Routed all BSP loaders through `qmap/bsp.py`, ensuring Q1-only analyzers (`texcheck.py`, `duelprofile.py`, `ctfprofile.py`, `combatprofile.py`, `itemprofile.py`, `trafficprofile.py`, and `episode.py`) reject BSP38/Q2 cleanly up front with descriptive errors and no stray warnings.
* `qmap/trace.py`, `qmap/vprofile.py`, `template/build.sh`, `AGENTS.md`, `tests/test_trace.py`, `tests/test_vprofile_q2.py`: **Numba brush-based collision tracing (`qmap/trace.py`) & `vprofile.py` Quake 2 BSP38 mode**:
  - Added `qmap/trace.py` (`BSPTracer`, `box_trace`, `point_contents`, `box_solid`, `scan_floors`) with `@njit(cache=True)` Q2 brush-plane box tracing (`CM_BoxTrace` / `CM_PointContents`, standing/ducked/pickup/point presets from `qmap/games.py`, optional closed area portals, and analytical column floor scanning with `+1/32` half-grid corridor parity) unified with Q1 clipnode/hull-0 tracing under shared `CONTENTS_*` / `MASK_*` bitmasks.
  - Extended `qmap/vprofile.py` to build Q2 floor graphs and run `--check` on `IBSP:38`/`QBSP:38` (traps, half-grid narrow passages, blind pockets with Q2 `ammo_*` POIs, centered `-15..15` pickup box `droptofloor` clearance & `MOVETYPE_TOSS` drops, `misc_teleporter` & `trigger_push` links, water swim-out edges, and companion-JSON push-pad/stair/`diag_ramp` checks) and enabled `vprofile.py --check --targets` in `template/build.sh` under `GAME=q2`.
  - Kept Q1 reports unchanged while cleanly refusing Q1-only or deferred features on BSP38 (`--mode race`, `--mode sp`, and `--rj` exit `2`; `func_plat` lift edges skipped with a clear note; `--targets` prints a pending Q2 benchmark notice and exits `0`).
* `qmap/render.py`, `qmap/view_sheet.py`, `qmap/RENDERING.md`, `README.md`, `GUIDE.md`, `AGENTS.md`, `tests/test_render.py`: **Quake 2 BSP38 RGB lightmaps, PNG textures & `--preset q2pro` renderer**:
  - Extended `qmap/render.py` to load `IBSP:38`/`QBSP:38` in-BSP RGB lightmaps (up to 4 light styles summed with hue-preserving clamp and `float32`-rounded extents), external 24-bit PNG textures (`--texdir`, BSP/output directories, `Q2_PATH`, neutral grey fallback + missing-texture warning), `SURF_SKY` / `SURF_WARP` / hidden `SURF_NODRAW|HINT|SKIP` faces, and Q2 `CONTENTS_SOLID` camera checks.
  - Added `--preset q2pro` / `q2` (auto-selected on BSP38, matching Q2PRO defaults `gl_modulate=1`, `intensity=2`, `vid_gamma=1`, `gl_znear=2`) and `--intensity`, kept luminance contrast and floor-shadow diagnostics working on Q2 maps, and updated `qmap/view_sheet.py` (`--before`/`--previous`, `--texdir`, `--preset`, `--intensity`), `qmap/RENDERING.md`, `README.md`, `GUIDE.md`, and `AGENTS.md` (stock `.wal`/palette rendering remains out of scope).

# v4.6.0 (Quake 1 single-player & multi-map episode support, SP verification & parallel test runner)

* `template/_core.py`, `template/_itemh.py`, `template/_layout.py`, `template/_out.py`, `template/plan.py`, `qmap/check.py`, `AGENTS.md`, `tests/test_sp_primitives.py`: **Quake 1 single-player entities, generator primitives & SP floor-plan overlays**:
  - Added `WORLDTYPE` (`0` medieval / `1` runic / `2` base, default `2`, written to `worldspawn` and JSON), explicit `player_start()` (`info_player_start`, preserving the `spawns[0]` fallback when omitted), `coop_spawn()` (`info_player_coop`), and `monster()` covering all 15 vanilla Quake 1 monsters (`MONSTER_DEFS` with hull-1/hull-2 metadata, `ambush=True` / `monster_zombie` `crucified=True` guard, skill/DM flags `256`/`512`/`1024`/`2048` via `spawnflags`, `not_easy`/`not_normal`/`not_hard`/`not_dm`, or `skills=(...)`, and `target`/`targetname`/`killtarget`/`delay`/`message` wiring).
  - Added `key('silver'|'gold', ...)` and `_itemh.py` `SHORT` entries (`item_key1`, `item_key2`, `item_sigil`, `item_artifact_envirosuit`), fixed `_out.py` origin Z offsets to `z + 32` for `item_key*` / `item_sigil` (matching QuakeC `mins_z = -24`), preserved strict 6-tuple `items` JSON compatibility (`itemcheck.py`) with an `ITEM_META` sidecar and skill spawnflags on `item()`.
  - Extended `door()` with Silver (`16`) and Gold (`8`) key locks (rejecting combined keys and key-lock bypasses with `button=`, `targetname=`, or `health > 0`), `start_open`, `dont_link`, `toggle`, `health`, `dmg`, and generic wiring; added standalone `button()`, `targetname`/spawnflag options on `plat()` (`low_trigger`) and `teleporter()` (`player_only`, `silent`), and `secret_door()` (`func_door_secret` with two-stage `delta1`/`delta2`, mirror handedness flip, and per-leg `check_mechanics()` clearance).
  - Added all seven Quake 1 triggers (`trigger_once`, `trigger_multiple`, `trigger_secret`, `trigger_hurt`, `trigger_changelevel`, `trigger_relay`, `trigger_counter`), generator-time `wiring_warnings()` (dangling `target`/`killtarget`, unreferenced `targetname`, targets aimed at no-`.use` entities, untargeted `monster_boss`, and `target` + `killtarget` conflicts), and `template/plan.py` SP overlays/legend (including `24u` proximity item-label stacking and dark text strokes).
* `qmap/check.py`, `qmap/vprofile.py`, `qmap/collide_cmp.py`, `template/build.sh`, `template/_core.py`, `template/_out.py`, `AGENTS.md`, `tests/test_sp_verification.py`: **single-player verification (`--mode sp`), hull-1/hull-2 monster clearance & expanded runtime inventory**:
  - Wired `MODE = 'sp'` in `template/build.sh` to run `check.py --mode sp` and `vprofile.py --check --mode sp` (with `player_start` fallback seeding when `spawns` is empty, `coop_spawns` validation, directed `info_player_start` → `trigger_changelevel` progression across Easy/Normal/Hard skill masks, intentional one-way drops vs. dead-pit `TRAPS`, and standalone BSP wiring lint in `vprofile.py`).
  - Modeled fixed-point progressive unlocking across Silver/Gold key-locked doors (with key consumption and linked double-door grouping), targeted doors and secret doors, targeted `func_plat` lifts, targeted `trigger_teleport`s (`+27u` QuakeC destination Z offset), touch/shootable/remote `func_button`s (stratified LOS guarded against walls and closed doors), brush/point triggers (`trigger_counter` shortfalls per skill), monster/item target chains, and walkable `func_door` bridges/lifts/trapdoors — catching key-behind-own-door, missing-key, untriggered-gate, and pre-key one-way drop softlocks while reporting unopened optional paths as notes.
  - Added hull-1 (`32×32×56`) and hull-2 (`64×64×88`, via compiled `m['h'][2]` clipnodes in `vprofile.py` and grid + prism footprints in `check.py`) clearance across all 15 vanilla Quake 1 monsters (`walk`/`fly`/`swim`/`boss` rules, `droptofloor`, `monster_fish` in water, crucified zombie skip, same-skill overlap checks permitting disjoint-skill monster and item swaps), secret-alcove `BLIND POCKETS` exemptions (`trigger_secret`, `func_door_secret`, and SP POIs), and expanded `qmap/collide_cmp.py` `runtime_entities()` (`func_door_secret`, `func_train`, `func_wall`, `func_bossgate`, `func_episodegate`, all `trigger_*`, all `monster_*`, `path_corner`, and `item_key1`/`item_key2`/`item_sigil`).
* `qmap/check.py`, `qmap/vprofile.py`, `GUIDE.md`, `AGENTS.md`, `tests/test_sp_verification.py`: **low-gravity SP movement physics, elevated spawn & teleporter drops, and `trigger_hurt` hazard modeling**:
  - Added `--gravity <val>` / `gravity=` override (explicit `--gravity` > vanilla `world.qc` `e1m8` `100` > default `800`) and unobstructed vertical drop-to-floor resolution for elevated / low-gravity / water-drop SP spawns (`info_player_start`, `info_player_coop`, `info_player_start2`, matching `SV_CheckStuck` `0..17u` unstuck tolerance in `vprofile.py`) and elevated `info_teleport_destination` targets (`+27u` Z offset), sweeping drop-shaft triggers and chained shaft teleporters, distinguishing water cushioning from void/lava/slime drops without slab tunneling, and emitting Quake 1 `650 u/s` fall-damage notes.
  - Scaled SP jump height (`v0^2 / (2g)`), ceiling-clipped parabolic jump arcs, horizontal gap reach (`@njit _sp_gap_arc_clear()` and long-gap closed-door indexing in `vprofile.py`), vertical button/trigger jump bounds, `func_door` bridge/lift edges, and `trigger_push` gravity by effective `sv_gravity` while keeping `g = 800` and non-SP modes unchanged.
  - Modeled `trigger_hurt` brush volumes (`dmg` defaulting to `5` per vanilla `triggers.qc`, `±2u` vertical touch margin matching `SV_LinkEdict`, skill flags and DM-only filtering): `dmg >= 100` blocks SP spawns, drops, traversal, `func_plat` shafts, teleporter landings, and progression unless disarmed via `killtarget` (without blocking weapon LOS), while `dmg < 100` remains traversable and emits an SP note when player-reachable.
* `qmap/check.py`, `qmap/vprofile.py`, `GUIDE.md`, `AGENTS.md`, `tests/test_sp_verification.py`: **SP event-order search, unified door/bridge timing & mid-air run-off trigger validation**:
  - Added bounded event-order / state search (`_sp_order_search` / `_sp_order_search_bsp`, `max_states=256`) detecting multi-key wrong-order door stranding, one-key-per-color inventory pickup stranding (`items.qc` `key_touch`), and irreversible one-way removable bridge return-trip stranding (`killtarget` or non-toggle `wait < 0` `target`) with counterfactual bridge-causality attribution, key-deficit downgrading on uncapped clean runs, and best-effort `avoidable bridge removal` advisory notes.
  - Replaced separate delayed-trigger and flush-lift heuristics with a unified `320 u/s` delay + door-motion timing check (`_eval_door_timing` / `_bsp_eval_door_timing`) combining cumulative trigger/relay/counter/button/door `delay` with `func_door` `speed` and travel geometry across short/long-delay bridges, multi-bridge intermediate islands, below-floor `wait < 0` rising lifts, slow-retracting horizontal bridges, and `func_door` ferries, while deferring delayed removals behind button-opened gates until gated routes unlock.
  - Modeled horizontal run-off drop trajectories through mid-air non-exit brush triggers over deep drops (`> drop_lo`) across the fixpoint pass, order search, and drop-bypass checks — counting run-off activations only when the landing floor directly under the trigger (clear of lava/slime/lethal `trigger_hurt`/closed movers/prisms) can still reach the exit, and barring unrecoverable dead-pit triggers on re-simulation.
* `qmap/episode.py`, `template/_core.py`, `template/_out.py`, `template/plan.py`, `qmap/check.py`, `qmap/vprofile.py`, `GUIDE.md`, `README.md`, `AGENTS.md`, `tests/test_episode.py`: **multi-map SP episodes, `start.bsp` hub support & SP design guide**:
  - Added stdlib-only `qmap/episode.py` CLI (`init`, `check`, `package`, `inspect-pak`) for stable-filename multi-map episodes (`episode.json`, per-map `template/` dirs, optional `start/` hub, `build_episode.sh`), cross-map `trigger_changelevel` chain, reachability/orphan/dead-end, hub-entity, and pistol-start fallback validation across JSON/MAP/BSP29/BSP2/BSP2rmq, and `-game <mod>/maps/` or Quake 1 `PACK` (`pak0.pak`) packaging (cleaning stale artifacts when switching formats).
  - Added hub & episode authoring primitives (`player_start2()`, `sigil()`, `trigger_setskill()`, `episode_gate()`, `boss_gate()`, optional `WAD` override, and `template/plan.py` hub markers/legend) and modeled `info_player_start2`, `func_episodegate`, and `func_bossgate` reachability across `serverflags` states (`0`, single/combined runes, 3-rune subsets, and `15`) plus `trigger_setskill` blind-pocket exemptions in `check.py --mode sp` and `vprofile.py --check --mode sp`.
  - Added **Section 3 → Single-player map design & vanilla Quake 1 workflow** and **Multi-map episodes & hub campaigns**, Gotchas 37–40, and SP/episode workflow updates across `GUIDE.md`, `README.md`, and `AGENTS.md`, plus `tests/test_episode.py`.
* `tests/run_parallel.py`, `tests/test_run_parallel.py`, `tests/_helpers.py`, `qmap/vprofile.py`, `template/_out.py`, `tests/test_*.py`, `AGENTS.md`, `README.md`, `GUIDE.md`: **method-level parallel test runner & `vprofile`/test-suite performance**:
  - Added stdlib-only `tests/run_parallel.py` (`-j`, `-p`, `-k`, `--durations`, `-v`, `--shuffle`, `--seed`, `--no-warmup`) sharding tests at the method level across `spawn` workers with LPT ordering, `setUpClass`/`tearDownClass`/`setUpModule`/`tearDownModule` grouping, parent-process `vprofile.py` Numba cache warmup, per-worker native/JIT thread caps (`OMP`/`OPENBLAS`/`MKL`/`NUMBA_NUM_THREADS=1`), and parent-death / interrupt worker cleanup, plus `tests/test_run_parallel.py` and the two-tier test workflow in `AGENTS.md`.
  - Moved `vprofile.profile()`'s sampled overlook / cross-level sight LOS sweep into `@njit(cache=True) _overlook_sight_batch()` (bit-for-bit identical results), added an `O(1)` `_rj_tag` short-circuit and `profile(..., check_only=True)` fast path (leaving CLI `--check` unchanged), extracted `dump_data()` from `template/_out.py`, and added lightweight cached `tests/_helpers.py` (`bounds='auto'` tight grids + in-memory JSON without `.map`/disk I/O), cutting full-suite runtime from ~46 min serially to ~2 min in parallel (`-j 8`) with parity tests in `tests/test_checks.py` and `tests/test_sp_verification.py`.

# v4.5.0 (race map support, KTX /race & BSP2 parsing, duel spawn profiler & duel spawn solver)

* `template/_core.py`, `template/_out.py`, `template/build.sh`, `template/plan.py`, `qmap/check.py`, `qmap/vprofile.py`, `qmap/render.py`, `qmap/texcheck.py`, `GUIDE.md`, `README.md`, `AGENTS.md`, `tests/test_race.py`: **race map authoring primitives, KTX `/race` integration, `--mode race` verification & native BSP2/BSP2rmq parsing**:
  - Added `MODE = 'arena' | 'race'`, `RACE_ROUTE_FORMAT = 'bsp' | 'route' | 'both'` (default `'bsp'` so KTX does not load duplicate routes, with a stderr warning if a stale `<NAME>.route` exists under `'bsp'`), `reset_zone(...)` (floor-covering `trigger_teleport` hazard reset with optional `fail_run=True` → KTX `race_flags=1`), and `race_route(...)` (KTX limit checks for `<= 20` routes, `2..20` nodes, `1..999s` timeout, weapon/falsestart modes, plus quote/newline validation and entity/route writer sanitization) in `template/_core.py` and `template/_out.py`.
  - Emitted KTX in-BSP `race_route_start` → `race_route_marker` entity chains by default (deliberately omitting `race_route_start_pitch` to avoid KTX `g_spawn.c`'s field-offset bug aliasing it onto `race_route_start_yaw`), with opt-in `<NAME>.route` emission (`RACE_ROUTE_FORMAT = 'route' | 'both'`, preserving start pitch); added `MODE` auto-detection and `BSP2=1` (`qbsp -bsp2`) support to `template/build.sh` and directed route node (`S`/`C1..`/`F`) and arrow overlays to `template/plan.py`.
  - Added `--mode arena|race` and `--race-max-gap` (default `256u`, measured by clear pit width) to `qmap/check.py` and `qmap/vprofile.py --check`, plus `--route-file` and route auto-discovery (in-BSP entities → sibling `<stem>.route` → JSON `race_routes`) in `vprofile.py`: validates directed `start → checkpoint → finish` reachability (`walk`, `momentum-gap`, `rj`, or `UNREACHED` with `320` / `550 u/s` timing), allows clustered start spawns and intentional one-way drops while catching unprotected dead pits via directed-liveness trap checks, treats teleporters as exclusive exits (with zero-cost hops in `check.py`, elevated triggers, reset zones over lava/slime, and `--rj`-reachable portals), enforces first-trigger precedence across gap jumps, drops, and `--rj` arcs (allowing single- and multi-brush overhanging portals while blocking mid-air/curtain/stacked resets and ignoring triggers above the room ceiling), treats route nodes and teleporter exits as blind-pocket POIs, and notes in `check.py` when bounds exceed the standard QuakeWorld `±4096` 16-bit network coordinate limit (`sv_bigcoords 1` and float-coord clients).
  - Added native `BSP29` (`29`), `BSP2` (`b'BSP2'`), and `BSP2rmq` (`b'2PSB'`) parsing to `qmap/vprofile.py`, `qmap/render.py`, and `qmap/texcheck.py` so long or detailed courses are not boxed into BSP29 geometry/clipnode table limits.
  - Added **Section 3 → Race map design & KTX `/race` workflow** and Section 5 notes in `GUIDE.md`, updated `README.md` and `AGENTS.md`, and added 46 self-contained tests in `tests/test_race.py`.
* `qmap/duelprofile.py`, `qmap/DUELPROFILE.md`, `gallery/profiles/duel_refs.json`, `qmap/pick_spawns.py`, `GUIDE.md`, `README.md`, `AGENTS.md`, `tests/test_duelprofile.py`, `tests/test_version.py`: **duel spawn & comeback-loop profiler, duel spawn solver mode & GUIDE duel design section**:
  - Added `numba`-accelerated `qmap/duelprofile.py` (documented in `qmap/DUELPROFILE.md`): counts `info_player_deathmatch` separately from `info_player_start`, measures mutual eye-level LOS pairs, 3D spacing, inter-spawn `1,000u` `ATTN_NORM` sound reach, respawn vulnerability (`1,000u` sound exposure, direct eye-to-body LOS from `RA`, `MH`, and `RA`'s dominant overlook, directed interception time with rocket-jump routing on by default (`--no-rj` for walk-only), and physical `time_to_los_s` stripping synthetic RJ HP penalties), out-of-control walk recovery and controller weapon-race margin (`min(RA→W, MH→W) - (spawn→W)`), trailing-player fastest vs. RA-overlook-sheltered `YA ↔ MH` comeback loops against `RA ↔ YA`, and `quad_placement` diagnostics (`rj_only`, `eye_los_to_major`, `dist_to_major_3d`), with two-panel PNG plots (`--png` / `--png-dir`) and structured `--json`.
  - Calibrated `gallery/profiles/duel_refs.json` on the five duel classics (`aerowalk`, `ztndm3`, `dapak12`, `naked3`, `naked4`) with `dm4` stored separately as a `negative_control` (with `schema_version`, `tool_sha256`, per-map `bsp_sha256`, and `source` provenance).
  - Added stdlib-only `qmap/pick_spawns.py --mode duel [--count 7]` (preserving exact `--mode max` parity) sharing `duelprofile.py`'s hot/trapped recovery thresholds and prioritizing zero mutual LOS, zero stranded recovery, classic worst-spawn recovery ceilings, positive weapon-race margins, and zone/height spread, with automatic `WARNING:` / `summary.recovery_warnings` alerts when worst-spawn recovery exceeds classic ceilings (`2.01s` weapon, `3.43s` armor, `3.89s` weapon+armor).
  - Added **Section 3 → Duel layout, control & spawn design** and Section 5 notes in `GUIDE.md`, updated `README.md` and `AGENTS.md`, and added `tests/test_duelprofile.py` plus `qmap/DUELPROFILE.md` hygiene coverage in `tests/test_version.py`.

# v4.4.0 (liquid tooling & water/lava guidance, item walk-time diagnostics, teleporter wall checks & layout/concept workflow refinements)

* `qmap/check.py`, `GUIDE.md`, `tests/test_mechanics.py`: **`tele_recess()` enclosure walls & `tele_gate()` backing wall verification**:
  - Added `is_solid()` inside `check_mechanics()` (checking map-envelope bounds, air intervals, and `'sky'` cells) and verified `>= 1` solid grid cell (`16u`) encloses every `tele_recess()` pocket on all five sealed faces (`back`, `left/right jamb`, `floor`, `ceiling`), emitting tailored per-face remediation hints.
  - Verified `>= 1` solid grid cell behind every surface-mounted `tele_gate()` across its full 96u frame width (`across ± 48`, `z .. z + height`) and `height + 16u` arch crown (`across ± 32`, `z + height .. z + height + 16`), naming breached sections (`portal`, `crown`, `left jamb`, `right jamb`) with tailored hints.
  - Documented `tele_recess()` wall-margin requirements (`>= 80u` solid wall depth, solid jambs out to `±48u` from the snapped `32 mod 64` centre / `>= 16u` past each pocket edge, and `>= 16u` floor/ceiling seals) and thin-wall `tele_gate()` guidance (`>= 16u` backing across its 96u frame width and `height + 16u` arch crown) in `GUIDE.md` (§4 & §9 Gotcha 36), and added four-orientation regression tests in `tests/test_mechanics.py`.
* `qmap/itemprofile.py`, `qmap/ITEMS.md`, `gallery/items/README.md`, `GUIDE.md`, `tests/test_rj_plat.py`: **item walk-time & major-resource transit diagnostics and empirical duel item-placement guidance**:
  - Added `est_walk_s` (`model_cost / 320`), `minimum_visit_walk_s`, and `cycle_walk_s` (nullable on unresolved routes) to `itemprofile.py` JSON output, surfaced estimated walk seconds and both walk and `--rj` unresolved stances in CLI text output, and added a compact **major resource transit** (`RA`/`YA`/`MH`) summary reporting directed walk/RJ legs (with inline RJ shortcuts and `via RJ stance` labeling), 2- and 3-item walk/RJ cycles, and banded 3D separation (`within 1000u` / `near 1000u clip` / `beyond 1000u`) against QuakeWorld's PHS-gated `1,000u` (`ATTN_NORM`) pickup sound clip.
  - Expanded `gallery/items/README.md` with a five-classic duel `--rj` timing, cycling, sound-range, and minor-pocket addendum (clarifying common-eye wording while keeping `gallery/items/reference.json` unchanged) and updated `GUIDE.md` §3 with pickup sound cues, respawn timing & cycling geometry across duel/TDM/FFA, and minor-item spatial craft.
  - Added regression tests in `tests/test_rj_plat.py` covering `est_walk_s`, sound-range bands, and `rj=True` major-resource transit/cycle formatting (`via RJ stance`).
* `template/texgen_blockout.py`, `template/_core.py`, `template/plan.py`, `qmap/vprofile.py`, `qmap/ctfprofile.py`, `qmap/check.py`, `qmap/pick_spawns.py`, `qmap/pick_spawns_sym.py`, `qmap/combatprofile.py`, `qmap/COMBATPROFILE.md`, `qmap/TRAFFICPROFILE.md`, `gallery/GALLERY.md`, `gallery/profiles/large_refs.json`, `gallery/profiles/ctf_refs.json`, `gallery/profiles/combat_refs.json`, `GUIDE.md`, `tests/test_checks.py`, `tests/test_primitives.py`, `tests/test_ctfprofile.py`: **liquid tooling fixes, shared water swim-out edges & Water/Lava craft guidance**:
  - **Migration note:** Renamed blockout liquids from `*bk_water` / `*bk_lava` to `*water_bk` / `*lava_bk` (defaulting `liquid()` to `'*water_bk'`) so `ericw-tools qbsp` compiles blockout lava as `CONTENTS_LAVA` (`-5`) instead of `CONTENTS_WATER` (`-3`). When syncing an existing map, update `template/_core.py` and `template/texgen_blockout.py` together and rename any explicit `'*bk_water'` / `'*bk_lava'` `tex=` arguments (`check.py` now flags `*bk_lava`). Also rendered `*water*`, `*lava*`, and `*slime*` distinctly on overlapping panels in `template/plan.py`.
  - Lifted `_add_water_swim_edges()` (with ceiling and diagonal-corner clearance checks) into `vprofile.build_floor_graph()`, exporting `swim_edges` in `G` and `_navigation`, simplifying `ctfprofile.py` to reuse it directly, and eliminating false `TRAP` and unreachable-item errors in water basins across `vprofile`, `itemprofile`, `combatprofile`, `trafficprofile`, and `ctfprofile`.
  - Added stdlib-only `liquid_kind()` and `d['liquids']` handling in `qmap/check.py` (excluding `*lava*`/`*slime*` basins from walkable floor `nodes`, adding `*water*` swim-out edges, flagging submerged spawns and misnamed lava/slime textures, and exporting `water_nodes` in `env`) and updated `pick_spawns.py` / `pick_spawns_sym.py` to skip `water_nodes`.
  - Regenerated `large_refs.json`, `ctf_refs.json`, and `combat_refs.json` with `vprofile` swim edges active (syncing `REFERENCE_LARGE`, `COMBATPROFILE.md`, `TRAFFICPROFILE.md`, `GALLERY.md`, and `GUIDE.md`), added rare/purposeful **Water and lava** layout, procedural texture/fullbright palette, and lighting guidance to `GUIDE.md` (§3/§5/§6/§7/§8), and added 9 regression tests.
* `GUIDE.md`, `gallery/GALLERY.md`: **layout variety, hard invariants vs. advisory guidance & deliberate metric trade-offs**:
  - Separated non-negotiable mechanical invariants from advisory layout patterns and metric bands in `GUIDE.md` §3, clarified that `build.sh` prints `--ref duel` by default (`--ref large` for 8–12p CA/TDM/CTF), and encouraged trading off 1–2 metrics to realize a strong spatial concept instead of chasing 9/9 `ok`/`ok+`.
  - Called out the recurring ring-of-rooms default (at most 1 of 3 pitched concepts) with diverse CA/DM/TDM structural seeds, and expanded CTF route-variety guidance (mid-map cross-connections, diverse CTF topologies, and `ctf2m1`/`ctf2m3` classic variance notes aligned in `gallery/GALLERY.md`).
* `GUIDE.md`, `README.md`: **neutral, unranked concept, visual-style, and mockup options**:
  - Standardized `GUIDE.md` (§2, §3, §6) and `README.md` on presenting **3** structurally distinct layout concepts, **3–4** concrete visual style proposals, and **2–3** subjective camera-angle visual mockups as equally viable choices with summarized trade-offs, without labeling one `"Recommended"` or `"(Default)"` unless asked.

# v4.3.3 (jumppad auto-solver, stair/diag-ramp/teleporter/floating-solid checks, fortress grammar & seam fixes)

* `template/_core.py`, `qmap/vprofile.py`, `GUIDE.md`, `tests/test_mechanics.py`, `tests/test_checks.py`: **`jumppad()` u/s speed scaling, destination auto-solver & compiled `vprofile.py --check` pad landing verification**:
  - **Breaking / migration note:** `jumppad(r, z, dx, dy, dz, speed=None, pitch=None, yaw=None, sym=True, setback=0)` now takes launch `speed` in **units/second** and writes `speed / 10` to `trigger_push` (matching id QC and KTX `velocity = speed * 10`), rejecting `< 150` u/s legacy raw keys, out-of-range pitches, per-axis `sv_maxvelocity` (`> 2000` u/s) overflows, and `setback > 0` with explicit `speed` (update existing maps that passed raw tenths like `speed=65` to `speed=650` or omit `speed` to auto-solve; straight-up `pitch=-90` launchers remain allowed when `speed` is given explicitly).
  - Omitting `speed` (and optionally `pitch`/`yaw`) solves launch parameters from `(dx, dy, dz)` via `_jumppad_params()`, accounting for the 48u trigger-volume exit point and enforcing a descending landing, `>= 48u` apex clearance, and (`setback > 0`) `>= 16u` hull clearance over recessed ledge lips (documented in `GUIDE.md` §8: steep auto-solved pads need roughly `(v * sin pitch)^2 / 1600 + 104` u of ceiling headroom above the pad top).
  - Extended `qmap/vprofile.py --check` to record simulated `trigger_push` landings (`pad_specs`), auto-load companion `<stem>.json` (or explicit `--map-json <path>`), and verify each JSON `pushes` target lands within `64u` horizontally and `<= 18u` vertically (`PUSH PAD` miss on deviation/missing entity; `; push pads on target` when clean; standalone `pitch=-90` launchers without an overhead redirect trigger rely on air-control and report as `no landing` misses under `vprofile`'s zero-input sim; classic BSPs without generator JSON unaffected).
* `template/_core.py`, `template/_out.py`, `qmap/check.py`, `qmap/vprofile.py`, `GUIDE.md`, `tests/test_checks.py`, `tests/test_primitives.py`: **stair recording, blocked-stair detection & 32-wide hull-footprint step checks**:
  - Recorded every `stairs()` flight as `(rect, axis, z_from, z_to, rev, run)` in `STAIRS` (symmetry-aware across `none`/`rotate`/`mirror`) and dumped it as `stairs` in generator JSON.
  - Updated `qmap/check.py` `_neighbours_walk()` to require 3 cells clear to `higher floor + 56` behind/past risers (modeling the 32-wide player hull pre-compile — this tighter step clearance applies map-wide across connectivity, traps, pockets, and walk distances) and skipped `<= 32u` narrow gutters in `check_pockets()`.
  - Added `BLOCKED STAIRS` checks in both `qmap/check.py` and `qmap/vprofile.py --check` (walking recorded stair foot ↔ top on walk-only edges, with step-1 fallback for side-entered 32-deep-foot stairs, catching flush-slab stairwells even when an alternate route connects the rooms).
* `template/_core.py`, `template/_out.py`, `qmap/check.py`, `qmap/vprofile.py`, `GUIDE.md`, `tests/test_primitives.py`, `tests/test_checks.py`: **`diag_ramp()` head & foot walk-continuity checks and flush `apron=` helper**:
  - Extended `diag_ramp()` with `gap_ok=False` (element 9 in `DIAG_RAMPS`) and `apron='head'|'foot'|'both'|True` (element 10, emitting flush CCW right-triangular `kind='bridge'` apron prisms extending to the ramp edge's axis-aligned bounding box so oblique ramps join orthogonal decks cleanly).
  - Extended `qmap/check.py` and `qmap/vprofile.py --check` to verify continuous walkable floor support and walk-only connectivity across both ends of every `diag_ramp` (or outside the apron's axis-aligned outer legs when `apron=` is set), distinguishing `unsupported (gap/drop)` from solid `blocked` obstructions and honoring `gap_ok=True` for intentional jump gaps (`check.py`'s `diag_ramp` foot check now accepts floor within `±18u` / `STEP` of `z0`).
* `qmap/check.py`, `GUIDE.md`, `tests/test_mechanics.py`: **teleporter exit runway & nearby ledge-drop clearance checks**:
  - Extended `check_mechanics()` to run all teleporter destination checks — stance, spawn-telefrag overlap, forward runway, and nearby ledge-drop margin — across every entry in `d['teleports']` (covering bare `teleporter()`, `tele_gate()`, and `tele_recess()`, not only `d['tele_fixtures']`): verifies a clear forward runway along `angle` (`96u` center travel / `112u` hull front-edge reach under QW's `300 u/s` exit kick, free of walls/low ceilings and overhanging `>= 48u` drops while allowing `<= 18u` upward steps) and `>= 48u` margin from any unblocked `>= 64u` ledge drop.
* `qmap/check.py`, `GUIDE.md`, `tests/test_checks.py`: **unintended floating structural solid detection**:
  - Added `check_floating_solids()` to `qmap/check.py` (3D gravity + lateral-bridge support BFS over load-bearing solids plus a ceiling-merged undercut pass for uncarved columns undercut by later `carve()` calls), reporting `FLOATING SOLIDS:` only on unsupported `mat=None` and pillar (`pillar`/`pbase`/`pcap`) components with exposed air bottoms (all other mats — such as `bridge`, `perch`, and `overhang` — are skipped) while exempting shallow (`< 64u`) ceiling-attached `mat=None` decorative coffers.
* `template/_core.py`, `template/_out.py`, `template/_layout.py`, `qmap/check.py`, `GUIDE.md`, `AGENTS.md`, `README.md`, `tests/test_primitives.py`: **`ZONE_FLOOR` first-carve trap detection, `carve(..., primary=True)` & built-in `'fortress'` wall-grammar preset**:
  - Added `primary=False` to `carve()` (forwarded by `carve_pair()` and propagated by `split_halves()`) to pin `ZONE_FLOOR[th]` (plus auto-defaulted `STRIPE_Z[th]` and `ZONE_GRAMMAR[th]` while preserving explicit `strip=` or manual `STRIPE_Z` overrides), rejecting `door=True, primary=True` with `ValueError`.
  - Tracked non-door carved cells per `(theme, z0)` in `ZONE_CARVES` and added `zone_floor_warnings()` (`>= 4x` area ratio check), printed to `stderr` from `write_map()`, written to `<map>.json` by `dump()`, and echoed under `ZONE_FLOOR WARNINGS:` in `qmap/check.py`.
  - Added the built-in open-sky `'fortress'` preset to `WALL_GRAMMARS` (`base_h=32`, `strip=False`, `cornice=False`, `sill=True`, `architrave=True`, `ribs=True`, `torches=True`, `ramp_bands=('base',)`) for articulated open-sky stone courtyards without an indoor ceiling cornice.
* `qmap/makewad.py`, `template/_core.py`, `template/_out.py`, `template/_layout.py`, `qmap/texcheck.py`, `GUIDE.md`, `tests/test_primitives.py`, `tests/test_texcheck.py`: **Pillow 14 `makewad.py` deprecation fix, ramp `tex=` override & wall seam cleanup**:
  - Updated `qmap/makewad.py` to read pixels via `Image.get_flattened_data()` with fallback to `Image.getdata()` (silencing Pillow 14 deprecation warnings) and open PNGs with a context manager.
  - Updated `template/_out.py` to use world-aligned `sface(..., 0, voff)` on axis-aligned side faces of non-own-corner prisms (fixing `wall-u-phase` on `prism(..., kind='bridge')` aprons) and to read wall-facing air past `'ceil_slope'` stand-ins (keeping `nocap=True`, eliminating ceiling-texture leaks and `wall-course` seams on sloped/gabled walls); updated `qmap/texcheck.py` `alignment_checks()` to skip anti-parallel back-to-back faces (`dot <= -1 + EPSILON`) in `.map`-only scans.
  - Added optional `tex=None` to `ramp()` and `diag_ramp()` (stored in `RAMP_TEX` / `DIAG_RAMP_TEX` to keep `RAMPS` 6-tuples and `DIAG_RAMPS` 11-tuples compatible) so slopes can use dedicated ramp/tread textures when room floors use large geometric motifs.

# v4.3.2 (item solid/slab-drop checks, sealed tele_recess() bevels & refreshed RGB gallery renders)

* `qmap/vprofile.py`, `qmap/check.py`, `README.md`, `GUIDE.md`, `AGENTS.md`, `tests/test_checks.py`: **item solid clearance, slab drop-through detection & corner-origin accuracy**:
  - Fixed item corner-origin classification in `qmap/vprofile.py` (`ITEM_CORNER_CLASSES`: `item_health`, `item_shells`, `item_spikes`, `item_rockets`, `item_cells`; `ITEM_CENTER_Z24_PREFIXES`: `item_artifact_`, `item_key`, `item_sigil`) across `_bsp_pockets()`, `--check`, and routing so `item_armor*` is no longer mis-offset and ammo boxes use their true QuakeWorld corner-origin centers.
  - Added compiled-BSP item clearance checking (`_check_items_solid()`) across world + `func_wall` for every `item_*`/`weapon_*` entity: exact iterative QuakeWorld `SV_RecursiveHullCheck` hull-1 `droptofloor()` (`startsolid` vs. `allsolid` semantics), hull-0 `32×32` solid box sampling, slab drop-through detection along the vertical drop via hull-0 visibility (`_los_multi_exact()`, reporting authored Z, landed Z, and drop distance while excluding flagged items from `items_unreached`), and non-failing edge/clip-support and clipnode-depth notes in `check_report()`.
  - Extended `qmap/check.py` to test every item's `32×32` footprint directly against vertically overlapping `d['prisms']` polygons (`clips prism`, `touches prism`, `< 16u` proximity) even after `carve()` strips `'diag'` stand-ins, and added synthetic BSP29 and `MiniGrid` regressions in `tests/test_checks.py`.
* `template/_core.py`, `template/_out.py`, `GUIDE.md`, `AGENTS.md`, `tests/test_mechanics.py`: **sealed `tele_recess()` arch corners & full-depth inner bevel spandrels**:
  - Capped `tele_recess()`'s carved wall recess ceiling at `z + height` instead of `z + height + 16` in `template/_core.py` so solid worldspawn wall seals cleanly behind the chamfered arch shoulders.
  - Emitted two CCW inner bevel spandrel triangles in `template/_out.py` spanning the full 64-unit recess depth (`sorted((wall, wall + sign * 64))`) with `fixture['frame']` anchored to the arch frame's `texture_bounds` — filling the front reveal and continuing seamlessly behind the 4-unit `*` warp curtain under translucent teleporter rendering (`r_telealpha < 1`) with zero extra brushes, continuous UVs, and exact opposite-normal separation from the hexagonal curtain.
  - Updated `GUIDE.md` and added four-orientation geometry, curtain-separation, UV-continuity, and zero-finding `texcheck.audit()` regressions in `tests/test_mechanics.py`.
* `gallery/ca_lyceum_views.jpg`, `gallery/ctf_circuit_views.jpg`, `gallery/ctf_strata_views.jpg`, `gallery/ctf_bastion_views.jpg`, `gallery/GALLERY.md`: **refreshed rebuildable gallery & `README.md` preview sheets with the RGB `.lit` renderer**:
  - Recompiled the four frozen `examples/` maps and re-rendered their `gallery/*_views.jpg` sheets (including both hero preview sheets in `README.md`) via `template/views.py` (`--gamma 0.5 --contrast 1.2 --strict-cameras`, `lightmode=1`, RGB `.lit` lightmaps, optimized JPEG quality 85; `40/40` safe cameras, 0 lighting flags).
  - Updated `gallery/GALLERY.md` to document the RGB `.lit` refresh, clarify that the five earlier sourceless maps keep their original sheets from the older white-lightmap renderer, and record the exact regeneration command, explicit example camera lists, and the `ctf_strata` camera 1 nudge (`x=520` → `x=496`).

# v4.3.1 (MIT license)

* `LICENSE`, `README.md`, `GUIDE.md`, `AGENTS.md`, `qmap/makewad.py`, `VERSION`: **license the toolkit under the MIT License**:
  - Added root `LICENSE` (MIT License) covering the repository while keeping `qmap/quake_palette.lmp` under its included LibreQuake BSD-3-Clause notice (`qmap/quake_palette.LICENSE.txt`).
  - Updated licensing sections and repo inventories in `README.md` (`## Licensing`), `GUIDE.md` (sections 1 & 11), and `AGENTS.md`, and updated the stale `qmap/makewad.py` docstring that still referenced LibreQuake PNGs instead of generic PNGs quantized to the LibreQuake palette.

# v4.3.0 (non-box architectural primitives, reusable QW mechanics, func_plat/--rj routing, wall-grammar presets & lighting contrast diagnostics)

* `template/_core.py`, `template/_out.py`, `template/_layout.py`, `template/_items.py`, `template/views.py`, `qmap/check.py`, `GUIDE.md`, `AGENTS.md`, `tests/test_primitives.py`: **non-box architectural primitives — sloped/vaulted ceilings, arches, trusses, buttresses, curved walls/rotundas/cylinders & diagonal ramps**:
  - Added leak-safe, symmetry-aware (`SYM='none'|'rotate'|'mirror'`) ceiling primitives (`sloped_ceil()`, `gable_ceil()`, and `barrel_vault()` with continuous Valve 220 UV wrap across vault facets), conservative `'ceil_slope'` grid stand-ins, automatic cornice suppression (`nocap`) on adjoining/ramped walls, and slope-aware lighting (`ceil_height_at()` / `lamp()` hang non-solid `func_detail_illusionary` pendant fixtures with ceiling stems beneath angled roofs, with direct `lamp()` emitting a `stderr` note on `< 96u` headroom, while `_lamp_spot()` / `room_lamps()` dodge trusses and skip low eaves `< 96u`).
  - Added `arch_door()` (solid vault spandrels enforcing jamb spring height `>= z0 + 56`, optional non-solid `trim=True` arch rings), `truss()` (flat beams or pitched king-post trusses with optional knee braces; `solid=None` defaults to solid `worldspawn` at `>= floor + 96` and `func_detail_illusionary` below), and `buttress()` (`taper='top'` wall buttresses or `taper='bottom'` cantilevered corbels; `solid=True|False`) following the bounded decorative collision policy.
  - Extended `prism()` with continuous Valve 220 UV wrapping (`wrap_u`/`fit_u`/`u_period`), world-aligned `sface` on axis-aligned faces, and parallel `PRISM_META`/`prism_groups` (preserving 4-tuple `prisms` JSON compatibility); added `cylinder()`, `curved_wall()`, and `rotunda()` (snapped bounding carve tiled with disjoint convex spandrel wedges and cardinal/arbitrary-angle `openings`).
  - Added `diag_ramp()` supporting arbitrary angles (`0 < rise <= run`), solid or elevated `thick=` slabs, Valve 220 walking surfaces in `EXTRA['skin']`, and stepped `'ramp'` grid stand-ins.
  - Updated `qmap/check.py` for grouped curved-wall/rotunda prism separation and angled `diag_ramp` foot clearance, showcased all new primitives in the `template/` demo across all three symmetry modes, added gotchas #33–#35 in `GUIDE.md`, and added `tests/test_primitives.py`.
* `template/_core.py`, `template/_out.py`, `template/_layout.py`, `template/texgen_blockout.py`, `template/views.py`, `qmap/check.py`, `qmap/collide_cmp.py`, `GUIDE.md`, `README.md`, `AGENTS.md`, `tests/test_mechanics.py`: **reusable QuakeWorld mechanics — aligned recessed slipgates, `func_plat` lifts & `func_door` doors**:
  - Added `tele_gate()` and `tele_recess()` (aligned non-solid `*` turbulent warp curtains, locally anchored arch frames with continuous trim joints, landing mats, beacons, and fixture-aware lamps) plus `plat()` (`func_plat` lifts) and `door()` (native proximity or touch/shoot `func_button`-driven `func_door`, supporting `wait=-1` one-shot buttons, with independent target wiring and stock QW defaults).
  - Added conservative authoring clearance diagnostics in `qmap/check.py` (lift shaft/pit clearance, bidirectional door passage clearance allowing solid-wall retraction, exposed-face shoot-button checks, swept mover/button overlap diagnostics, and landing-body separation from spawns and exact ramp footprints).
  - Extended `qmap/collide_cmp.py` with explicit excluded-runtime entity inventories (reporting counts and changed runtime entity classes without changing static-hull exit-code contracts), added procedural warp-curtain and landing-mat blockout textures in `template/texgen_blockout.py`, updated `template/_layout.py` and `GUIDE.md`, and added `tests/test_mechanics.py`.
* `qmap/vprofile.py`, `qmap/itemprofile.py`, `qmap/combatprofile.py`, `qmap/ITEMS.md`, `qmap/COMBATPROFILE.md`, `gallery/GALLERY.md`, `gallery/profiles/large_refs.json`, `gallery/profiles/ctf_refs.json`, `gallery/profiles/combat_refs.json`, `gallery/traffic/VALIDATION.md`, `GUIDE.md`, `AGENTS.md`, `tests/test_rj_plat.py`, `tests/test_checks.py`: **`func_plat` lift-climb modeling and opt-in `--rj` rocket-jump routing**:
  - Updated `vprofile.build_floor_graph()` to parse `func_plat` submodels (exact face vertex bounds with `dmodel` fallback), apply stock QuakeWorld `plats.qc` travel rules (`height > 0`, else `size_z - 8`) and `speed` scaling (default `150 u/s`), check hull-1 shaft/boarding/landing clearance, emit upward `'plat'` climb edges, and report `plats` in `vprofile.profile()`.
  - Added opt-in `--rj` rocket-jump routing to `qmap/vprofile.py` (configurable `--rj-max-z`, `--rj-max-horiz`, `--rj-time-cost`, `--rj-health-cost`, `--rj-health-weight`) using a Numba hull-1 trajectory/ceiling check (vertical-first ledge climb + 6-segment ballistic arc fallback) and high-ground counterability classification (`walk`, `walk+rj`, `rj_only`, `none`, control-inversion speed, and walk/RJ entry clusters), keeping default non-`--rj` schemas backward-compatible.
  - Extended `qmap/itemprofile.py --rj` (exposing the same `--rj-*` flags) with per-pair RJ route costs, `cost_delta`, `time_saved_s`, `cost_reduction_pct`, `rj_hops`, `rj_health_cost`, `unlocked_by_rj`, RJ-only perch pickup resolution (`rj_projection`), top map shortcuts (`rj_shortcuts`), and RL/LG/resource trio RJ savings.
  - Refreshed classic benchmark tables and JSON profiles (`large_refs.json`, `ctf_refs.json`, `combat_refs.json`, `gallery/GALLERY.md`, `gallery/traffic/VALIDATION.md`) with modeled `func_plat` lifts, updated `GUIDE.md` and `qmap/ITEMS.md`, and added `tests/test_rj_plat.py`.
* `template/_core.py`, `template/_out.py`, `template/_layout.py`, `qmap/render.py`, `qmap/view_sheet.py`, `qmap/RENDERING.md`, `gallery/profiles/render_refs.json`, `GUIDE.md`, `AGENTS.md`, `tests/test_primitives.py`, `tests/test_render.py`: **opt-in wall-grammar presets & lightmap-calibrated lighting contrast / floor-shadow diagnostics**:
  - Added opt-in wall-grammar presets in `template/` (`WALL_GRAMMAR = 'banded'`, per-theme `ZONE_GRAMMAR`, `carve(..., grammar=...)`, custom dict overrides, `split_halves()` propagation, and JSON metadata): `'banded'` (byte-identical default), `'ashlar'` (plinth/cornice stonework without glowing strips), `'ribbed'` (non-glowing girder band + evenly spaced non-solid `func_detail_illusionary` vertical wall ribs avoiding torches, perches, solids, prisms, trusses, arch trims, and diagonal ramps), and `'courtyard'` (monolithic outdoor/cliff walls with phase-aligned `wall_anchor()`).
  - Extended `qmap/render.py` (`render(..., return_meta=True)`, `brightness_stats()`, `classify_brightness()`, `RENDER_FLAG_THRESHOLDS`, `format_brightness_summary()`) and `qmap/view_sheet.py` (`template/views.py`) to compute non-sky luminance percentiles, lightmap contrast ratios, room-to-room spread, and gamma/texture-invariant visible-floor lightmap shadow metrics (`floor_lm_p05`, `floor_lm_dark_share`), surfacing `flat`, `washed-out`, `shadow-floor`, and `crushed-shadows` flags in CLI output, sheet captions, and `--report` JSON.
  - Calibrated `RENDER_FLAG_THRESHOLDS` strictly outside the 15-classic QuakeWorld envelope (`gallery/profiles/render_refs.json`, 105 safe DM spawn-eye views, 0/105 false flags; recalibration recipe in `qmap/RENDERING.md`), expanded `GUIDE.md` with `<0.5s` room silhouette, landmark, and lighting-contrast craft, and added `TestWallGrammars` and lightmap contrast tests.
* `template/_out.py`, `template/_layout.py`, `AGENTS.md`, `tests/test_primitives.py`: **preserve `FLOOR_MINLIGHT` floor skins under prism & buttress stand-ins**:
  - Fixed `template/_out.py` so `floor_at` strips never-written `'diag'` stand-ins before checking floor tops, ensuring exposed walkable collar slivers around `prism()`, `cylinder()`, `chamfer()`, `diag_wall()`, `curved_wall()`, and floor-reaching `buttress()` receive `FLOOR_MINLIGHT` skins (`func_group`) instead of staying dim worldspawn (eliminating dark collar rings and spurious `shadow-floor` flags, and restoring the `template/_layout.py` low-room lamp value to `420`). Added collar-skin regression tests in `tests/test_primitives.py`.
* `template/_core.py`, `template/_out.py`, `GUIDE.md`, `tests/test_primitives.py`: **off-grid floor and ceiling inlays**:
  - Updated `template/_out.py` (`brushes()` and `_split_offgrid_decals()`) so `inlay()` rects with integer edges off the 16-unit grid split partially covered floor/ceiling brushes cleanly at exact inlay edges (collision-identical, anchored to the inlay corner, skipping sky faces) instead of snapping to the next grid line.
  - Preserved own-corner blocks (`crate`, `machine`, `stand`, `pad`, `lamp`, `column`) whole when an inlay only partly overlaps them (avoiding mid-side UV restarts and emitting a `stderr` note), added integer-edge assertions in `inlay()`, updated `GUIDE.md`, and added off-grid inlay regression tests in `tests/test_primitives.py`.

# v4.2.0 (RGB .lit previews & safe camera sheets, texture/visual lint, 3D combat exposure & disengage, & player-hull traffic centrality)

* `qmap/render.py`, `qmap/view_sheet.py`, `qmap/RENDERING.md`, `template/views.py`, `GUIDE.md`, `README.md`, `AGENTS.md`, `tests/test_render.py`: **RGB `.lit` preview lighting, ezQuake calibration, liquid UV matching, and safe shared-camera comparison sheets**:
  - Upgraded `qmap/render.py` to load and validate companion RGB `.lit` (QLIT v1) lightmaps automatically (with `--no-lit` and explicit warnings + monochrome fallback on invalid/unreadable files), match ezQuake 3.6.9 light normalization and post-processing (`--gamma`, `--contrast`, `--lightmode`, `--modulate`), and match ezQuake's world-projected 64-unit turbulent `*` liquid UVs (`EmitWaterPolys`) so misaligned teleporters show up in previews.
  - Added hull-0 camera safety checks (solid and sky leaf containment including visible brush submodels, plus eye-to-near-plane viewing-volume clipping against `--near`, default `2u`) and linear-copy BSP lump parsing.
  - Added `qmap/view_sheet.py` and refactored `template/views.py` to render single-build sheets and side-by-side before/after comparison sheets from identical cameras (`--before`, `--previous`, `--cameras`, `--views`, `--strict-cameras` reporting all unsafe build/camera pairs before refusing with exit 2, and optional `--report` JSON with per-view safe-camera brightness).
  - Documented calibration, controlled ezQuake 3.6.9 comparison checks, and static-preview limits in `qmap/RENDERING.md`, and added `tests/test_render.py`.
* `qmap/texcheck.py`, `qmap/TEXCHECK.md`, `qmap/collide_cmp.py`, `template/_core.py`, `template/_layout.py`, `template/_out.py`, `template/build.sh`, `GUIDE.md`, `README.md`, `AGENTS.md`, `tests/test_texcheck.py`, `tests/test_collide_cmp.py`: **automated texture-alignment & visual lint and aligned template wall courses**:
  - Added `qmap/texcheck.py` auditing QuakeEd/Valve 220 `.map` source and compiled BSP29 files for vertical wall-course phase mismatches (`wall-course`), coplanar U phase/drift (`wall-u-phase`), opt-in corner U phase (`--corner-u` / `corner-u-phase`), 64-unit turbulent `*` portal centering (`portal-alignment`), missing WADs/textures (`missing-wad`, `missing-texture`), `func_detail_illusionary` liquid/sky hull-0 contents (`illusionary-contents`), sky decal overlaps (`sky-overlap`), and pitch-black standable floors (`dark-floor`, testing hull-1 player clearance, RGB `.lit` luxels, and omitted lightmaps on lit BSPs). Supports `--report` JSON, `--strict` (exit 1 on non-ignored findings), `--ignore`, `--wall-texture`, `--portal-texture`, `--band-gap`, `--dark-threshold`, explicit `NOT CHECKED` coverage reporting, and opt-in `TEXCHECK=1` integration in `template/build.sh`.
  - Updated `template/_core.py`, `template/_out.py`, and `template/_layout.py` so wall and ramp side courses share a room-floor anchor (`wall_anchor(th)` respecting `WALL_PERIOD`), moving the default light strip to `floor + 144..160` (congruent to `floor + 32` mod 128) so wall courses stay continuous across strips. Exposed exact brush spans and numeric plane-coordinate handling in `qmap/collide_cmp.py`.
  - Documented checks, limitations, and template anchors in `qmap/TEXCHECK.md`, and added `tests/test_texcheck.py` and parser-span tests in `tests/test_collide_cmp.py`.
* `qmap/combatprofile.py`, `qmap/COMBATPROFILE.md`, `qmap/vprofile.py`, `gallery/profiles/combat_refs.json`, `GUIDE.md`, `README.md`, `AGENTS.md`, `tests/test_combatprofile.py`: **3D BSP combat exposure, overlook asymmetry & disengage analyzer**:
  - Extracted `vprofile.build_floor_graph()` so `combatprofile.py` (and `trafficprofile.py`) reuse `vprofile.py`'s exact 16-unit player-hull floor scan, movement edges (walk/step, jump, drop, gap jump, teleport, push pad), `func_wall` roots, and spawn reachability without duplication.
  - Added `numba`-accelerated `qmap/combatprofile.py` computing exact hull-0 3D sightlines across all azimuths and elevations (`sightline_3d_*`, with `--max-sightline` cap reporting), signed overlook asymmetry (`overlooked_by_*`, `overlooks_*`, `overlook_net_*`, and spatial kill-box / oppressive-perch clusters), and disengage / time-to-cover at `320 u/s` (`disengage_*`, requiring regional high-ground overlooker escape, exposure halving, active-watcher break, or un-overlooked shelter). Supports floor-sliced PNG heatmaps (`--png` / `--png-dir`, `--slices`), structured JSON (`--json`), and `_b1` vs. `_b2` `--diff` mode with per-metric noise floors and added/removed floor overlays.
  - Calibrated `--ref duel`, `--ref large`, and `--ref all` healthy/extreme bands and hotspot ceilings against all 15 classic QuakeWorld reference maps (5 compact duel + 10 large/4v4 TDM) in `gallery/profiles/combat_refs.json` (aggregate JSON only, no BSPs redistributed). Documented metrics and caveats in `qmap/COMBATPROFILE.md` and added `tests/test_combatprofile.py`.
* `qmap/trafficprofile.py`, `qmap/TRAFFICPROFILE.md`, `demos/traffic.py`, `gallery/traffic/VALIDATION.md`, `gallery/traffic/reference.json`, `GUIDE.md`, `README.md`, `AGENTS.md`, `tests/test_trafficprofile.py`: **player-hull traffic centrality, predicted dead-wing/choke diagnostics & MVD occupancy comparison**:
  - Added `qmap/trafficprofile.py` computing mode-specific demand-weighted betweenness and route share on `vprofile.build_floor_graph()` via log-space Brandes shortest-path multiplicity (spawn pairs for `ca`, major-item pairs via `itemprofile` for `tdm`, both for `ffa`, and flag / 384-unit directed geodesic base-exit pairs for `ctf`, with coordinate-sorted deterministic stratified sampling and explicit missing-demand / unresolved-endpoint coverage). Flags predicted dead wings and overloaded-choke candidates on graph-connected floor patches, renders floor-sliced PNG heatmaps (`--heatmap-gamma`, default `0.5` sqrt; `1` linear) and `_b1` vs. `_b2` `--diff` comparisons with distinct Z-shifted added/removed floor markers, and exports full-cell JSON.
  - Added `demos/traffic.py` comparing topology predictions against alive in-play MVD player-seconds (restart-bounded match/round windows, case-insensitive `--teams` filtering with player-exclusion coverage and warnings, bounded floor projection, and tie-aware Spearman rank correlation + hot/cold quartile ratios).
  - Recorded empirical correlation evidence across 6 map/mode evaluations (38 checked recordings of 40 candidates on `dm6`, `ztndm3`, `ca_agora`, and `ctf1`) in `gallery/traffic/reference.json` and `gallery/traffic/VALIDATION.md`, candidly documenting weak/mixed human occupancy agreement so the tool serves as a structural hypothesis generator rather than a validated balance gate. Added `tests/test_trafficprofile.py`.

# v4.1.0 (CTF route-independence diagnostics, classic CTF benchmarks, & GUIDE workflow updates)

* `qmap/ctfprofile.py`, `gallery/profiles/ctf_refs.json`, `GUIDE.md`, `gallery/GALLERY.md`, `README.md`, `AGENTS.md`, `tests/test_ctfprofile.py`: **CTF route-independence diagnostics, classic CTF benchmarks, and side-route guidance**:
  - Added `qmap/ctfprofile.py` (`numba`-accelerated): profiles compiled CTF BSP29 maps for **both hook-off** (walk/jump/teleporter/pad/swim) and **hook-on** (uncalibrated kinematic grapple swings/climbs anchored to solid or sky) flag-to-flag routes, timing, and speedup. Measures visually independent (LOS-separated) routes across midfield (`0.30..0.70`) and base-to-base (`0.15..0.85`) geodesic bands (surfacing base-perimeter merges and handling U-shaped/curved maps cleanly), 384-unit spatially-separated routes, sampled single-vantage mid chokes (128-unit band grid, tunable with `--vantage-grid`), heuristic flag-room exits, flag sightline exposure (`flag_max_los`, `flags_mutual_los`, `mid_sees_flag`), and `unlocks_flags` warnings when grapple is required to connect flags. Supports `--json`, `--png-dir` (two-panel walk vs. hook diagnostic plots), `--no-hook`, and `--vantage-grid`.
  - Profiled **ten established classic Threewave CTF maps** (`ctf1`, `ctf2`, `ctf3`, `ctf4`, `ctf5`, `ctf6`, `ctf8`, `ctf2m1`, `ctf2m3`, `ctf2m4`) into `gallery/profiles/ctf_refs.json` and added the benchmark table to `gallery/GALLERY.md` (aggregate JSON/tables only, no BSPs redistributed).
  - Added `GUIDE.md` section 3 (*CTF layout & route structure*), section 5 (`ctfprofile.py` check), and section 8 updates calling out the single-open-center failure mode, designing 2–3 distinct flag-to-flag routes with at least one visually isolated bypass at competitive length ratios (`~1.05×–1.35×`, up to `~1.5×` for a third flank), separating base-mouth exits from midfield splits, and calibrating CTF scale/verticality and hook vs. walk times against the classic benchmarks.
  - Added `tests/test_ctfprofile.py` covering `ctf_refs.json` schema/classic-only invariants, single open center vs. walled side tunnels, off-route 128-unit vantage-grid choke detection and route-1 pre-filtering, geodesic U-shape progress, large-room/corner-pruning and narrow-doorway flag-exit counting, walk-time swim/teleporter graph consistency, `func_wall` hull-0 LOS blocking, hook-edge and anchor `max_range` kernels against synthetic clipnode rooms, CLI batch skipping of non-CTF maps (with fast BSP entity-lump pre-check) and `--vantage-grid`, report formatting, and an end-to-end synthetic BSP test (`ctf_profile()`, water swim edges, JSON round-trip, and `draw()`).
* `GUIDE.md` (sections 3 & 8): **design CTF layouts to support both hook on and hook off** — clarifies that although KTX CTF defaults to hook off, CTF maps should play well under both settings unless requested otherwise: every flag route, base exit, and core resource stays cleanly traversable on foot with hook off (hook-only perches hold only optional ammo/small health), while flag runs are sized large enough for hook on with clean swing headroom and sky-anchor awareness.
* `GUIDE.md` (sections 1, 2, 4, 5, & 12), `README.md`, `AGENTS.md`: **allow bounded decorative collision changes in visual passes** — replaces the absolute zero-collision ban with an audited, declared-change policy. Pure texture/lighting rounds still require `collide_cmp.py` exit `0`, while visual passes may add gameplay-neutral decorative solid architecture (`<= 16u` raised item plinths or stepped daises, column bases/capitals, door/arch frames, buttresses, wall reliefs/statues/niches, railings, skylight beams, cupolas) while keeping structural layout changes in layout rounds. Defines the solid vs. non-solid boundary (keeping `0..72u` strafe lanes smooth and snag-free), keeps `collide_cmp.py` mandatory as a collision audit, requires listing every intentional collision change by location in build notes, and requires re-running the full check suite whenever collision changes.
* `GUIDE.md` (sections 2, 3, & 6), `gallery/GALLERY.md`, `README.md`: **treat gallery layouts and visual themes as reference, not a blacklist** — keeps pitching 2–3 genuinely distinct skeletons (built fresh from `template/`, not copy-pasted from an earlier map) and 3–4 concrete visual options with original synthesized textures and lighting, without vetoing proven classic layout archetypes or broad theme categories already represented in the gallery.
* `GUIDE.md` (sections 2, 3, & 12), `README.md`: **lightweight hands-on co-design option alongside the default workflow** — invites layout ideas, sketches, or themes up front in step 1 and gives agents explicit permission to follow a hands-on human's lead (refining a human-supplied concept directly in plan and section rather than forcing unrelated alternatives) while keeping the same automated checks, renders, and `_bN` build hygiene.

# v4.0.0 (SemVer, README & GUIDE overhaul, AGENTS.md, larger-map benchmarks, layout checks)

* **Semantic Versioning (`VERSION` single source of truth)**: switched from ad-hoc 1- and 2-part
  versions (`v1`..`v3.7`) to 3-part SemVer (`MAJOR.MINOR.PATCH`, git tags `vMAJOR.MINOR.PATCH`),
  starting at `4.0.0`.
  - Added root `VERSION` file (`4.0.0`) as the canonical version source.
  - Removed stale hardcoded release numbers from top-level doc headings (`README.md`, `GUIDE.md`,
    `qmap/ITEMS.md`) and `template/` file banners (`_core.py`, `_out.py`, `plan.py`,
    `texgen_blockout.py`, `views.py`), standardizing template headers on `qmap-ai-toolkit`.
  - Added `tests/test_version.py` to enforce SemVer formatting in `VERSION`, alignment with the top
    `CHANGES.md` release heading, no stale version headers in docs/template banners, and valid local
    links/images in `README.md`.
* `README.md`: expanded from a brief placeholder into a full human-oriented project
  overview while keeping a prominent top callout directing AI map-building agents to `GUIDE.md`.
  Covers visual gallery previews, getting started with basic/medium/complex example prompts, the
  human + AI workflow, engineering highlights (verticality benchmarking and travel-distance sizing,
  dual-hull voxel collision proofs, item economy diagnostics), repository and tool reference
  (`template/`, `qmap/`, `examples/`, `gallery/`, `demos/`, `tests/`), optional local build/test
  commands, SemVer policy, and licensing.
  - Added LLM compatibility guidance and evaluation criteria (`Choosing an AI Model`).
  - Added guidance for running your own BSP map and MVD demo analysis (`Doing Your Own Map & Demo Analysis`).
  - Added guidance for extending the toolkit and evolving `GUIDE.md` (`Expanding the Toolkit & Guide`).
* `qmap/check.py`, `qmap/vprofile.py`, `GUIDE.md`, `tests/test_checks.py`: **passage-width, prism-separation, and blind-pocket layout checks** (motivated by `ca_mesas_b1`, where sealed hall mouths, merged columns, and a 320-long empty dead-end corridor all passed connectivity):
  - `qmap/vprofile.py --check`: measures lateral clearance on the compiled BSP's real 32×32×56 player hull (exact iterative clipnode trace stepping over walkable `<= 18u` treads, opposing-normal filtered to reject room corners) and reports narrow passages below `--min-passage` (default `64` effective width = `32` spare on axial walls) with `(x, y, z)` and the two opposing solids (position, normal, and BSP face texture/owner). Also runs real-hull blind-pocket detection so angled/prism-sealed dead-end halls are caught even when the 16-unit grid missed them.
  - `qmap/check.py`: refactored into importable functions (`check_map`, `check_prism_separation`, `check_pockets`), updated the module docstring to distinguish one-way traps from blind pockets, added prism-separation checking (`--min-prism-sep`, default `64` — flags freestanding prisms touching or within `< 64` of any other prism, `fill()` rect, or wall at walkable heights while allowing flush mounting on wall-attached chamfers/diagonal walls and skipping `'bridge'` slabs), and added blind-pocket detection (reachable floor with one way in/out across walk/jump/drop/teleports/pads, no item or spawn, and geodesic depth greater than opening width).
  - `GUIDE.md` & `README.md`: documented the new checks in sections 1 and 5 and added gotcha 32.
  - `tests/test_checks.py`: unit and CLI regression tests covering prism separation, blind pockets, docstring accuracy, and (when `numba` is available) `vprofile.py` passage-width and real-hull pocket checks.
* `GUIDE.md`: full review for correctness, completeness, prescriptiveness, and toolkit extensibility:
  - Fixed drift against the current repo: added `itemprofile.py`, `itemcheck.py`, `ITEMS.md`, `gallery/items/`, `tests/`, and `VERSION` to section 1; fixed `build.sh` summary (`--check --targets`), prism stand-in behavior (any overlapping cell, not centre-only; named-kind interior cells; 8-unit outward air probes), exposed-ramp veneers, gated overhang architraves, sky-safe `room_lamps()`, `examples/` verification wording (no shipped `.map` files; `ctf_bastion` has no `README.txt`), `makewad.py` prerequisite before `views.py`, exit-code vs stdout diagnostic conventions, and KTX-specific caveats on `demos/ca_run.py` / `ctf_run.py`.
  - Softened overly prescriptive wording across sections 2, 3, 5, 6, 7, 8, and 12 so targets, brightness bands, spawn counts, and wall-band defaults read clearly as calibrated starting points rather than rigid rules, and added the spatial-counter / combat-situation design principle in section 3.
  - Added a dedicated *Extending the toolkit & evolving this guide* subsection in section 4 emphasizing that `template/`, `qmap/`, and `GUIDE.md` are meant to be expanded when map designs or playtests outgrow them.
* `GUIDE.md`, `qmap/vprofile.py`, `gallery/profiles/large_refs.json`, `gallery/GALLERY.md`, `gallery/items/README.md`, `README.md`: **larger QuakeWorld reference map benchmarks and design guidelines**:
  - Profiled ten well-regarded larger QW classics — six custom multi-player maps (`skull`, `bravado`, `spinev2`, `ultrav`, `schloss`, `cmt4`) plus four canonical 4v4 TDM classics (`dm3`, `e2m2tdm`, `cmt3`, `e1m2`) — with `vprofile.py` and `itemprofile.py`, storing full geometry profiles in `gallery/profiles/large_refs.json` (no BSPs redistributed).
  - Integrated the ten larger classics alongside the five compact classics on equal footing across `GUIDE.md` section 3 (*Design for height*, *Item economy*, *Sizing a map*), section 8 (group TDM/FFA/CA demo findings), `gallery/GALLERY.md`, and `gallery/items/README.md`: documents invariants that hold at every scale (`dominant_level <= 0.37`, `eff_levels 4.3–9.0`, angled walls, `2–7` teleporters, `0/256` common-eye RL/LG/resource trios) vs metrics that scale down with map size (`route_vert_per_1000` naturally drops to `87–215` while `route_level_pairs` stays `0.75–0.98`; 4v4 TDM travel `1,600–2,300` vs 8–12p CA sweet spot `1,050–1,350`; 4v4 TDM keeping 1 RL + deeper powerup/MH/recovery supply).
  - `qmap/vprofile.py`: added `REFERENCE_LARGE` and `--ref duel|large` (default `duel`) for `--targets`, and updated `SIZE_BANDS` labels to include the larger classics.
* `AGENTS.md`: added repository guidance for coding agents working on the toolkit codebase (environment/dependencies, test and `template/` smoke-build commands, script/concatenation/versioning conventions, key invariants, architecture map, and test guidelines).

# v3.7 (collide_cmp hull-0 pass, non-inflating ROI merge, parser hardening)

* `qmap/collide_cmp.py` & `GUIDE.md`: **compare hull 0 (projectile solid + sky) alongside the
  player collision hull** (`CDEFG-5`). In hulls 1/2, `clip` and `sky*` are byte-for-byte as solid
  as a wall, so retexturing a wall to either used to report `collision identical` and exit 0 while
  rockets, nails and hitscan started passing through (`clip`) or vanishing (`sky*`). Verified
  across the full 7×10 `(entity × texture)` matrix against live `qbsp` (clipnode counts for hulls
  1/2, hull-0 node-tree walk at cube centre):
  - `worldspawn`, `func_group`, `func_detail`, `func_detail_wall`, `func_detail_fence`: player
    hull keeps `{solid, clip, sky}`; hull 0 keeps `{solid, sky, water, slime, lava}` (`skip` and
    `trigger` stay `CONTENTS_SOLID` in both hulls, while `clip` is hull-0 `EMPTY`).
  - `func_detail_illusionary`: player hull drops everything, while hull 0 keeps **both liquids
    and `sky*`** — neither satisfies `contents.is_any_solid()` (`qbsp/brush.cc`), so a `sky1` cube
    in `func_detail_illusionary` adds 0 clipnodes yet writes a `CONTENTS_SKY` leaf that swallows
    projectiles.
  - `func_illusionary_visblocker`: player hull keeps `{clip}` only; hull 0 drops everything
    (visible contents stripped, `clip` stays hull-0 `EMPTY`).
  - `WORLD_ENTITY_TYPES` now maps each world entity to `(player_hull_types, hull0_types)`, and
    `compare()` checks six independent classes (`solid`, `proj`, `sky`, `water`, `slime`, `lava`).
    Player collision (`solid`) always prints its full verdict line; other checked classes print
    full lines on a difference or under-resolution and collapse into one `hull-0/contents
    identical: ...` summary line when clean. A wall retextured `clip` now reports
    `collision identical` + `PROJECTILE COLLISION DIFFERS` (exit 1); retextured `sky1`, it also
    reports `SKY CONTENTS DIFFER` (exit 1); retextured `skip`, it stays exit 0. When excluded
    `clip`/`sky` brushes are geometry-identical between both maps and never intersect `solid`'s
    diff ROIs, `proj` reuses `solid`'s voxel result directly instead of sweeping the same grid
    twice. `GUIDE.md` section 5 and gotcha 31 are updated accordingly (removing the v3.6 caveat
    that projectile collision had to be checked by hand).
* `qmap/collide_cmp.py`: **non-inflating ROI merge with exact lattice overlap masking**
  (`CDEFG-6`). `merge_boxes()` previously merged overlapping AABBs unconditionally to a fixed
  point, which could inflate L-shaped / corner-overlapping diffs across empty space and push
  resolvable sub-unit comparisons over `MAX_TOTAL_VOXELS` (exit 2). Each component now tracks its
  non-compounding original input volume (`orig_vol`) and merges only containments or overlaps
  whose enclosing box is at most 1.5× the sum of the two components' original volumes (with
  `roi_grid()` snapping at `max_bloat=1.0` so the two passes never compound, and `max_area =
  MAX_SLICE` so merging never creates an oversized slice). Remaining ROI overlaps on the shared
  integer lattice are masked out inside `compare()`'s Z-slice loop so every differing voxel is
  counted at most once, and the per-ROI `subA`/`subB` AABB prefilter is vectorized in NumPy.
  - Synthetic L-shaped corner overlap: **20.8× fewer voxels** (`65.54G -> 3.15G` at `--step 0.25`,
    turning an exit-2 budget refusal into a clean run).
  - 4,000 randomized overlapping box configurations: 0 volume inflations over the 1.5× bound, 0
    regressions vs v3.6, 2,226 improved (median 3.44×, p90 11.79×, max 84.56×); 100/100 randomized
    multi-brush overlap comparisons match a brute-force full-bbox sweep to the exact voxel.
  - Real `ca_saddle` pairs at `--step 0.5`: `b1->b4` drops `26.36G -> 2.14G` (**12.3×**, turning
    an exit-2 refusal into an exact 786,432-voxel diff matching `192 × 16³`), and `b5->b6` drops
    `17.75G -> 5.11G` (**3.5×**, back inside the 10G budget). Across 25 sequential pairs of
    `ca_saddle`, `ca_crosscut`, and `ca_offset` at `--step 8`, 25/25 match v3.6 verdicts and voxel
    counts exactly at equal or faster wall-clock time.
* `qmap/collide_cmp.py`: **brush-block parser hardening** (`CDEFG-17`, verified against live `qbsp`):
  - Strip `//` and `;` comments in `parse_brush()` and the empty-block `skipped` check by reusing
    `TOKEN_RE` (preserving `parse_token()`'s comment / quoted-token / bare-token precedence,
    newlines, mid-token `//`, `//` inside quoted texture names, and quotes embedded inside bare
    tokens such as `wall"mark`), so a commented-out face line (`// ( ... ) *lava ...` or
    `; ( ... ) hint ...`) cannot spoof brush contents or trigger a spurious degenerate-brush
    warning on an empty block.
  - Skip the brush-primitives `( ( a b c ) ( d e f ) )` texture matrix after the third plane point
    in `parse_brush()`, and unquote quoted face texture tokens (`"*lava"`, `"hint"`, `"clip"`,
    `"sky1"`, `"*lava //x"`) using `TOKEN_RE` so both `brushDef` and quoted special textures
    classify identically to `qbsp`.
  - Follow `map_entity_t::parse_brush()` / `parse_brush_face()` structure inside `depth >= 2` in
    `entities()` so `{` / `}` (quoted or unquoted) are structural only at brush-header and
    between-face positions — supporting quoted brush delimiters (`"{" ... "}"`,
    `"{" "brushDef" "{" ... "}" "}"`) while never letting a `{` / `}` / `"{"` / `"}"` face texture
    name alter brush nesting depth and hide collision.
  - Zero new warnings and 0 count/note diffs across all real `.map` files in the tree (73,025
    solid brushes, 22 sky brushes).
* `tests/test_collide_cmp.py`: **checked-in regression test suite** (`python3 -m unittest discover
  -s tests`, stdlib + numpy only, no `qbsp` required). Covers the full 7×11 `(entity × texture)`
  hull-0 / player-hull matrix, 15 CLI hull-0 scenarios, randomized `proj`-reuse equivalence,
  L-shaped ROI non-inflation + 500 bounded-bloat configs + 60 randomized overlap-masking
  comparisons against brute-force occupancy, and parser hardening (comments, `brushDef`, quoted
  delimiters, quoted/unquoted `{` / `}` face texture names, quoted special textures, and core
  token-walk rules).

# v3.6 (collide_cmp solidity rules)

* `GUIDE.md`: new gotcha 31, **what is solid to a player is not what you would guess** — the full
  measured solidity table `collide_cmp.py` now implements: which brush entities are in the player
  collision hull, that `*`-prefixed faces make a liquid rather than a solid, that `clip` / `skip` /
  `sky*` / `trigger` are all solid despite their names, and that a mixed-texture brush is decided
  by its first face in file order except for `hint` / `hintskip`, one of which anywhere drops the
  whole brush. It also names the two reasons reading the qbsp source is not enough on its own, so
  that the next person extending the tool starts from a compile: `face_get_contents()` states the
  `hint` rule in a way that reads backwards (it returns *empty* contents, which the first-face
  rule skips over, predicting solid), and the liquid rules live in hull 0 while the solid ones live
  in hulls 1/2, so the two need different instruments — clipnode counts cannot see a liquid at
  all. Section 5 points at it and now states the pass criterion as **exit 0** rather than the
  words "collision identical", because with four content classes the solid pass can print
  "collision identical" while a later class takes the exit code to 1.
* `qmap/collide_cmp.py`: count solid brushes in every entity qbsp merges into the world collision
  hull, not just `worldspawn`/`func_group`. `func_detail`, `func_detail_wall` and
  `func_detail_fence` are all solid to players (measured: one 128-unit cube per entity flavour in
  a sealed room, compared by clipnode count against an empty control), so a solid brush added in
  any of them used to land on the identical-geometry fast path and report "collision identical"
  at every `--step`. An ordinary wall brush in either illusionary entity is excluded from the
  *solid* space — `func_illusionary_visblocker` explicitly, because it passes qbsp's
  `IsWorldBrushEntity()` but has its visible contents replaced with `ILLUSIONARY_VISBLOCKER`, so
  deriving the set from that predicate would wrongly add it. Neither exclusion is unconditional:
  `func_detail_illusionary` still contributes its *liquids* and `func_illusionary_visblocker` its
  `clip` brushes, both below — so what the tool carries is a per-entity table of which content
  types survive, not an allowlist of classnames. Classname values are matched case-insensitively,
  as qbsp does. Every ignored brush is accounted for in a stderr `note:` line, split by reason,
  which is what stops the blind spot returning:

      note: ca_saddle_b7.map: ignored 123 brush(es) whose entity drops them from every
            collision hull: func_detail_illusionary x123
      note: ca_saddle_b7.map: ignored 8 brush(es) in submodel entities (own collision hull,
            solidity set at runtime): func_illusionary x3, trigger_teleport x3, trigger_push x2

  Submodel brush entities (`func_wall`, `func_illusionary`, `trigger_*`) remain out of scope:
  each becomes its own BSP model with its own hull, so comparing them means per-model comparison
  rather than a table entry.
* `qmap/collide_cmp.py`: **`func_detail_illusionary` is only non-solid, not contentless** — its
  liquids are now compared. qbsp converts a brush there to illusionary mist behind
  `if (contents.is_any_solid())` (`qbsp/brush.cc`), so a `*water`/`*slime`/`*lava` brush is never
  converted and keeps real `CONTENTS_LAVA`/`WATER`/`SLIME` in hull 0 — the hull `SV_PointContents`
  reads. Skipping the whole entity before looking at face textures therefore tallied a lava pool
  dropped into a decal entity as just another ignored brush and exited 0.
  It adds no clipnodes, so the clipnode probe behind the rest of these rules could not see it;
  measured instead by counting hull-0 leaf contents, where a `*lava` cube in
  `func_detail_illusionary` yields a `CONTENTS_LAVA` leaf exactly as it does in `worldspawn`.
  `func_illusionary_visblocker` is the contrast that makes this a per-entity rule:
  `Brush_GetContents()` strips every visible content there and substitutes
  `ILLUSIONARY_VISBLOCKER` whatever the textures say, so a liquid really does vanish (measured:
  no liquid leaf, no clipnodes). A `hint` face still wins over a liquid in either entity — hull 0
  forces hint brushes to empty contents too, not just the clip hulls.
* `qmap/collide_cmp.py`: **a `clip` brush in a `func_illusionary_visblocker` is as solid to a
  player as a wall**, and was being ignored along with the rest of that entity. The substitution
  above masks off `EWT_ALL_VISIBLE_CONTENTS` only, and `PLAYERCLIP` is an *invisible* content, so
  it survives — and unlike `func_detail_illusionary`, a visblocker is not `continue`d out of hulls
  1/2 before `qbsp/brush.cc` converts `clip` to `CONTENTS_SOLID` there. Measured: a `clip` cube in
  a `func_illusionary_visblocker` gives a full clipnode count, identical to the same cube in
  `worldspawn`, while the same entity holding a plain, `*lava` or `sky1` cube measures at the empty
  control. The two illusionary entities therefore need opposite rules — `func_detail_illusionary`
  keeps its liquids and drops its `clip`, `func_illusionary_visblocker` the reverse — which is why
  the classname sets became one table of per-entity content types. The first-face and any-`hint`
  rules apply inside a visblocker as everywhere else (measured: `clip` in slot 1 of 6 is solid,
  `clip` in slots 2–6 behind a wall face is not, and a `hint` face anywhere drops it).
* `qmap/collide_cmp.py`: **only read contents off the faces qbsp keeps.** `parse_brush()` recorded
  every face's texture before checking whether its three plane points gave a normal, on the stated
  belief that "qbsp reads the contents of every face regardless". It does not:
  `ParseBrushFace()` returns `std::nullopt` for a face with no normal and `ParseBrush()` skips it,
  so the face never reaches `brush.faces` and neither `MapBrush_IsHint()` nor `Brush_GetContents()`
  can see it. Measured with a 7-face brush whose face 1 has three collinear points — a degenerate
  `*lava` face ahead of six wall faces compiles **solid** (180 clipnodes, no lava leaf), and a
  degenerate `hint` face does **not** drop the brush — so the old order got it wrong in both
  directions at once: it would call that brush a pool, and drop a solid brush that qbsp keeps.
  A face with no normal is now counted and reported on stderr rather than silently ignored, since
  a generator emitting one is a bug even though it changes nothing downstream.
* `qmap/collide_cmp.py`: **the mixed-contents warning now fires exactly where qbsp's does.**
  `face_class()` returns qbsp's content *type* rather than this tool's comparison class, so `clip`
  and `sky*` are distinct from ordinary solid (a new `SOLID_TYPES` folds all three into the solid
  space, which is still exactly right for the player hull). They had been lumped together, so a
  `clip` or `sky*` face landing in a wall or floor theme slot — the same theme-slot mistake the
  warning exists to catch — passed silently while qbsp warned. Measured against qbsp on the whole
  cross product: `clip`, `sky*`, `*lava` and `origin` mixed with solid all warn; `skip` and
  `trigger` do not, because they genuinely *are* `CONTENTS_SOLID`. The warning is also now
  computed over the faces `Brush_GetContents()` weighs — every face except `hint`/`hintskip`,
  which return empty contents — so it fires on a hint brush over its remaining faces, as qbsp's
  does, while `*lava`×5 + `hint` stays quiet because those faces agree. Zero real maps in the tree
  contain a mixed-contents brush, so this adds no noise to existing builds.
* `qmap/collide_cmp.py`: **split entities, find brushes and read classnames by walking .map
  tokens**, instead of counting brace characters, matching brushes with `\{\n(\(.*?)\n\}` and
  searching the text for a key. All three guessed at where the tokens were, and each wrong guess
  had the same consequence — a solid entity or brush dropped from the comparison, or a submodel
  counted as world geometry, reported as `collision identical` with exit 0 on the geometry-key
  fast path. One regex now spells out the whole lexical grammar in `parse_token()`'s precedence
  order (`common/parser.cc`) and one walk consumes it in `map_entity_t::parse()`'s
  (`common/mapfile.cc`), doing the entity split, the brush find and the classname read in a
  single pass. Everything below is measured by compiling a 128-unit cube in a sealed room — 180
  clipnodes means the entity merged into the world as `func_detail` and the cube is solid, 24 means
  it became its own BSP model, 12 means the cube reached no hull — and every one of them was a
  wrong answer first:
    * **A key and a value are the same kind of token**, so only position tells them apart.
      `"target" "classname"` ahead of a real `"classname" "func_detail"` compiles solid (180) but
      a key search read the classname as `origin`; the same decoy ahead of `"func_detail" "1"`
      and no real classname is a submodel (24) but read as `func_detail`.
    * **A comment is not a token at all**, so it has to be consumed rather than ignored:
      `parse_token()` tests for `//` or `;` before it tests for a quote, so a double quote in a
      comment would shift the pairing for the rest of the entity. Scanning the alternatives in
      its order gets both directions right — `// a "comment"` above a classname reads correctly
      (180), and `"wad" "a//b.wad"` is still an ordinary epair, because a quote swallows the `//`
      after it just as a comment marker swallows the quotes after it.
    * **A quoted token runs to its closing quote across newlines**, which is a different thing
      from a value sitting on another line than its key: `"message" "line1⏎line2"` is one value
      (180), where ending the token at the newline produced two half-tokens.
    * **A `\` takes the next character into the token**, whatever it is, so an escaped quote does
      not end it — `"message" "say \"hi\" now"` is one value (180). What it takes may be a second
      `\`, which then escapes nothing, so the *parity* of a run of backslashes decides: an odd run
      before the closing quote escapes it, an even run leaves it as the terminator. Measured
      across runs 1–5 long in four trailing contexts: with anything following on the line, a value
      ending `\\"` is closed (180) where one ending `\"` runs on and loses the classname (24, a
      submodel). Enumerating the two-character escapes instead of
      applying that one rule read every even run one short — the last backslash paired with the
      terminator, the value ran on, and the entity reported no classname. The exception is `\"` at
      end of line, which qbsp warns about and treats as the terminator; that is the
      `"wad" "c:\foo\"` shape some editors emit, and it reads at 180 as well.
    * **A token need not be quoted.** `parse_token()`'s other branch takes any run of characters
      above ASCII 32, so `classname func_detail` is a valid epair (180) — and a quote-only scan
      did not merely miss one, since `message "hi"` leaves an odd number of quoted tokens and
      mis-pairs everything after it.
    * **`{` and `}` are structural by position, not spelling.** `map_entity_t::parse()` compares
      the token text in a key slot without asking whether it was quoted, and a value slot takes a
      brace like any other token. So a brace inside a quoted value is text: `"message" "a{b"`
      compiles at 180, where counting brace characters collapsed the whole file into one entity
      block.
    * **A brush is a `{` in that same key slot, and its layout marks nothing.** `parse_brush()`
      opens with `parse_token(PARSE_PEEK)`, which skips whitespace and comments before deciding
      anything, so qbsp keeps a brush whose `{` is followed by a comment, a blank line, a trailing
      space, or its own first face on the same line (measured: 180 clipnodes for all four, as for
      the plain layout). The old `\{\n(\(.*?)\n\}` found no brush at all in those, so the tool
      reported `collision identical` and exit 0 with the same brush count on both sides — and,
      unlike every other way a brush can leave this comparison, no `note:` naming it. A blank line
      or a trailing space after `{` is not an exotic thing to find in a hand-edited `.map`.
    * **A key is whitespace-trimmed, a value is not.** `parse_entity_dict()` erases leading and
      trailing `std::isspace` from the key before storing it, so `" classname "` and a
      tab-padded key both mean classname (180). Internal whitespace is untouched, so
      `"class name"` is a different key (24).
    * **A repeated key keeps its last value.** `parse_entity_dict()` stores pairs with
      `entdict_t::set()` (`common/entdata.cc`), which overwrites `it->second` in place rather than
      appending, so `find()` returning the first match returns the overwritten one. `"classname"
      "func_illusionary"` then `"classname" "func_detail"` is merged into the world (180) and the
      same two reversed is a submodel (24): stopping at the first match is wrong both ways.
    * **The key stays case-sensitive**, because `entdict_t::find()` compares with
      `key == it->first`. qbsp does not read `"CLASSNAME"` as a classname at all (24, not 180),
      and a `"CLASSNAME"` repeat does not overwrite a real one (180). Only the classname *value*
      is case-insensitive, which is where qbsp uses `Q_strcasecmp`.
    * **`PARSE_SAMELINE` still holds the value to the key's line.** A newline between the two
      makes qbsp refuse the map outright (`parse_token: line is incomplete`), as does a comment
      there, so reading across one would describe maps that cannot compile. Tabs, runs of spaces,
      several epairs on one line and an entity header sharing the line with its opening brace are
      all fine (180), so a line-anchored pattern would have missed a solid entity.
  Checked against every entity of all 22 real maps in the tree (4,449 of them): the walk splits
  every file into the same blocks as before, finds the same 50,136 brushes with the same face
  lines in each, and reads the same classname for every entity, so nothing in anyone's build
  moves. One pass now does the work of three, so parsing costs 1.59× the old scan-plus-search and
  a full run on the heaviest real pair goes 2.11s → 2.42s. Voxelization still dominates.
* `qmap/collide_cmp.py` module docstring and `GUIDE.md` gotcha 31: state the two things the tool
  does **not** claim, so "exit 0" cannot be read as more than it means. It compares the player
  collision hull and liquid contents — not projectile collision, where `clip` and `sky*` diverge
  from a wall even though all three are identically solid to a player (a `clip` brush is absent
  from hull 0, so rockets pass through; `sky*` makes a SKY leaf that swallows them). Covering that
  needs a second hull-0 pass and is its own ticket. The other gap is a false positive rather than
  a false negative: because each liquid class is compared independently, reshaping a liquid brush
  buried inside an unchanged solid wall reports a difference that solid CSG makes unreachable.
  That direction is the safe one for a tool whose job is to refuse to certify.
* `qmap/collide_cmp.py`: read face textures for contents, so `*`-prefixed liquids are no longer
  counted as solid. `parse_brush()` now returns each brush's face texture names in file order and
  `brush_contents()` classifies the brush the way qbsp does. This fixes a false positive
  (retexturing a solid wall `*lava` turned a wall into a lava volume and still reported "collision
  identical") and a false negative (a `liquid()` pool counted as solid both masked real solid
  changes inside it and reported `COLLISION DIFFERS` for a pool added to open air). The rules,
  measured the same way as above rather than read off the source:
  - `*water` / `*slime` / `*lava` (any `*` name) are liquid, not solid. `!`-prefixed names are
    Half-Life only and are solid here. `clip`, `skip`, `sky*` and `trigger` are all solid — none
    of them may be excluded on the strength of the name. `hint` / `hintskip` and `origin` are not.
  - **Mixed-face brushes follow qbsp exactly: the first face in file order decides.** One `*lava`
    face in slot 1 makes a whole wall a pool; the same face in slot 6 leaves it solid. Such
    brushes also get a loud stderr warning, since a `*` texture in a wall or floor theme slot is
    almost always a mistake.
  - The one rule that source-reading gets backwards: **a single `hint` or `hintskip` face
    anywhere** drops the whole brush from the collision hulls, whatever the other faces say.
    `face_get_contents()` returns *empty* for both names, which the first-face rule skips over,
    predicting solid; `MapBrush_IsHint()` tests *any* face and wins. Only a compile shows this.

  Water, slime and lava are then compared as three separate content classes alongside the solid
  space, each with its own ROI set, reporting e.g. `WATER CONTENTS DIFFER` / `LAVA CONTENTS
  DIFFER` and exiting 1. Separate classes rather than one "non-solid" space on purpose: a `*water`
  pool retextured `*lava` fills exactly the same volume, so a combined pass would report nothing
  while the room became lethal. The solid pass's own wording is unchanged, but **the pass
  criterion is the exit code, not the string** — on a `*water` → `*lava` swap stdout prints
  `collision identical` for the solid pass and `WATER`/`LAVA CONTENTS DIFFER` after it, and the
  process exits 1. GUIDE section 5 says so explicitly now.

# v3.5 (template texture & alignment fixes, collide_cmp half-space support, GUIDE gotchas)

Fixes and lessons found while building `ca_saddle`:

* `qmap/collide_cmp.py`: fixed float coordinate parsing (`%.3f` on `sface`/`vface` brushes was
  previously split at the decimal point and silently dropped), extended voxelization from
  axis-aligned boxes to general convex half-space brushes (ramps, prisms, chamfers, veneers),
  and added exact differing-brush ROI prefiltering so sub-unit `--step` (e.g. `--step 0.5`)
  runs in megabytes instead of gigabytes, with CLI/memory guards and stderr warnings on
  degenerate/skipped brushes.
* `template/_core.py`: `_lamp_spot()` requires a non-sky solid ceiling at `z == ceil`, preventing
  `room_lamps()` from mounting ceiling lamp boxes on flush or recessed sky oculi, and logs a
  stderr note if `room_lamps()` finds zero valid ceiling spots.
* `template/_out.py`: `brush_text()` checks rect bounds and surface height when matching
  `FLOOR_DECALS` / `CEIL_DECALS` so multiple inlays sharing a texture each anchor to their own
  rect instead of the last decal's corner.
* `template/_out.py`: prism outward air probes march in 8-unit steps (`8..40`) and stop at the
  first non-`'diag'` solid cell so chamfered corners pick up room bands (`base`, `strp`, `trim`,
  `SPLIT_Z`, `TRIM_Z`) without ever reading through a thin wall.
* `template/_out.py`: ramp texturing and alignment fixes (verified voxel-identical with the fixed
  `qmap/collide_cmp.py` down to `--step 0.5` against single-wedge ramps):
  - `info()` detects the first 16-unit cell (`d = 0`, exact `f == rz0`) of every ramp (including
    `bands=False`), eliminating horizontal wall light-strip bleed at ramp feet without matching
    stacked mezzanines above `rz0`.
  - Wall courses above/beside ramps compare `mid` against nominal `STRIPE_Z[th]` so stone stays
    vertically aligned with the main room.
  - When a ramp's lateral face borders a differently-themed room, the main walking wedge stays in
    `EXTRA['skin']` (preserving `FLOOR_MINLIGHT` across the walkable slope except the 1-unit wall
    sliver) while a 1-unit outer veneer is partitioned by contiguous adjacent rooms and
    `band_cuts(adj)` in `worldspawn` (matching lower/upper wall courses, strips, and worldspawn
    lightmaps seamlessly).
* `template/_out.py`: sloped ramp band overlays thinned from 2 units to 1 unit proud to reduce
  visual parallax at horizontal-to-slope bends.
* `template/_core.py` & `template/_out.py`: structural walls over open air (`zbot is not None`)
  get a gated bottom 16-unit architrave `'trim'` band (only cutting brushes where a face actually
  takes the architrave role, preserving intersecting light strips, with `NOARCH` /
  `carve(..., noarch=False)` opt-out mirroring `NOCAP`).
* `template/_layout.py`: added a small side alcove beside the demo's ramp so both the exposed-ramp
  1-unit veneer and the gated overhang architrave paths are exercised in-repo.
* `GUIDE.md`: added Gotchas 24–30 (visible slipgate teleporter framing and torch clearance,
  ezQuake's world-UV liquid rendering requiring 64-unit alignment on `*` teleporter portals,
  per-level sub-themes and bend junction collars on ramped wings, exact-height multiple-of-16
  crate/object textures, excluding olive-green indices 80–85 from wood palettes, redundant
  overlapping `carve()` theme pollution, and shipping `.lit` alongside `.bsp`).

# v3.4 (item economy and relative placement)

* `qmap/itemprofile.py`: BSP29 inventories, standard loose quantities, distinct
  duplicate pickup IDs, directed RL/LG/armor/MH/powerup matrices, ascent/descent,
  world eye rays and neutral three-location visit/cycle diagnostics. Optional
  hypothetical moves do not edit BSPs. Unsupported endpoints remain explicit.
* `qmap/itemcheck.py`: offline comparison of generated item JSON with a captured
  authorized MVDSV `edicts` dump: exact counts, positions/floors and touch setup.
* A small explicit `vprofile.profile(..., with_navigation=True)` export replaces
  research-only AST instrumentation. Existing default metrics and CLI behavior
  are preserved.
* GUIDE adds mode-aware item economy: separate premium control from recovery,
  check strong-weapon/resource clusters, give supply caches route roles, and
  distinguish item count/quantity from mod-dependent respawn frequency.
* `gallery/items/` and `qmap/ITEMS.md` document the five-map evidence, reproducible
  commands, schema and model limits. These are diagnostics, not balance grades;
  no universal minimum RL/LG distance or per-player armor formula is prescribed.

# v3.3 (map sizing, bug fix)

* **Size by travel**: vprofile measures the median and 90th-percentile walking distance between
  random spots (`travel_median`, `travel_p90`), and `build.sh` prints a size line with a suggested
  player range. Floor area overrated Helix (more floor than any classic duel map, the shortest
  travel of all fifteen maps); GUIDE section 3 has the bands.
* Preview renders no longer draw trigger brushes (teleporters, pads).

# v3.2 (first map built on v3)

* **Player-hull check**: `vprofile.py --check` (run by `build.sh`) reports cut-off spawns, traps and
  unreachable items on the compiled map's real collision with a 32x32x56 player. Concept C passed
  `check.py` and still trapped players in a tunnel in game: a rock column left a 24-unit gap at
  one end (the grid read it as 32), and the stair at the other end ran down under an 80-tall
  ceiling that caught a player still standing on the second step. The hull check finds both.
* vprofile's walk moves now need headroom at the higher of the two heights (the stair case above);
  push pads push on every frame they are touched, chained pads included (aerowalk's lift); the main
  area for the check is the biggest two-way-reachable one. The height measures of all fourteen
  profiled maps are unchanged.
* Prism stand-ins now cover every cell the prism overlaps (not only cells whose centre is inside),
  so the grid checks never see a gap wider than it is.

# v3.1 (bug fix)

Bug fixes for angled walls:

* An angled pillar standing on the floor could leave a hole in the floor at its edges.
* A corner cut made before the room around it was carved got hollowed out again, and a lamp could
  end up inside it.

# Changes from v2 to v3

Why: after nine maps the group felt our layouts lacked vertical complexity. v3 measures height,
adds the geometry the core was missing for it, and puts height into the process.

## Design and process (GUIDE sections 2-3)
* New **Design for height** section: a survey of our nine maps against five classic QW maps
  (aerowalk, ztndm3, dapak12, naked3, naked4). The classics change height two to five times as
  much item to item, spread floor over more levels, overlook more, use angled walls and
  teleporters. Targets, techniques, and the Strata lesson: stacked is not vertical.
* Concepts are drawn **in section as well as plan**; blockouts are delivered with sections and an
  iso cutaway; the height profile is read every build; the layout is settled before the visual pass.
* Gallery: ctf_strata added; `gallery/profiles/` holds the survey (figures, numbers as JSON; the
  reference BSPs themselves are not included).

## Generator (`template/`)
* **Ramps**: `ramp(rect, axis, z0, z1, rev)` writes a true wedge brush (rise <= run). Walls beside
  it get a sloped kickplate and light strip from the foot room's strip to the head room's. The
  grid holds a stepped stand-in for the checks; the foot is registered for the stair-feet check.
* **Angled walls**: `prism(points, z0, z1, kind)` (convex), `chamfer(rect, corner, size, z0, z1)`,
  `diag_wall(x0, y0, x1, y1, thick, z0, z1)`. Faces use Valve 220 texture axes so textures run
  along the face; bands continue round chamfered corners. The air in covered cells becomes a grid
  stand-in (`'diag'`) that is never written and never gets a lamp; solid already there stays, so a
  prism can start below the floor. Call prisms after the carves they stand in.
* From Strata: `split_halves` / `side_of` (team colours by half), `TRIM_Z` + `TRIM_H` (string
  course), `SPLIT_Z` (a second wall stone below a height), `SUN` (worldspawn sunlight), wall stone
  anchored to the room's nominal strip (fixes stone sliding beside stairs).
* The demo map now has an octagonal hall (four chamfers), a ramp up to a ledge with sloped bands,
  and an octagonal pillar; `views.py` has a camera on them.
* `build.sh` ends with `vprofile.py --targets` (`VPROFILE=0` skips it).

## Tools
* `qmap/vprofile.py`: height profile of any compiled BSP29 from its collision hulls: stacking,
  effective levels, biggest level, overlooks, cross-level sight, route height change and level
  changes between items, angled walls, teleporters, pads, rocket-jump-only floor. `--targets`
  rates each against the classics. Needs numba.
* `qmap/section.py`: vertical slices of a generated map; `qmap/iso.py`: isometric cutaways.
* `demos/vert.py`: height change in real play (floor change per 1000 units travelled, airborne
  share); `ca_run.py` and `ctf_run.py` report it.

## Examples
* New `examples/ctf_strata` (b6): two stacked levels, side lanes, light wells, "The dig" textures,
  team lights by half, direction signs and `signcheck.py`. Rebuilds byte-identical.
* ctf_bastion, ctf_circuit, ca_lyceum unchanged.

# Changes from v1 to v2

## Process and design
* New **concept step** before any blockout: sketch 2-3 structurally different overall shapes,
  compare with the gallery, recommend one (GUIDE sections 2-3). Framed as *fresh takes on
  classic forms*: reuse proven building blocks freely; vary the skeleton and the identity.
* New `gallery/`: plans and preview sheets of all eight maps, with what each skeleton is and the
  family resemblance between three of them (and why it happened).
* New maps start from `template/`, not from a copy of the last map (copying anchored three
  layouts in a row). The guide says plainly that the toolkit's limits are not the map's limits,
  and lists the core's known gaps.
* Option mockups rendered from the human's own screenshot angles when they dislike something.

## Generator (`template/`, new)
* One generic core: `SYM = 'none' | 'rotate' | 'mirror'` (mirror is new), every primitive
  symmetry-aware; zone / floor / strip heights set by the first `carve` of a theme.
* Merged the best of the two v1-era output writers: sill bands under raised openings, risers on
  step-tall edges, sunken-channel kickplates, walls anchored to the band below (Cistern line) +
  per-cell strip heights, panels, teleports, pushes, perches, team spawns (Bastion line).
* New primitives: `strip_ramp` / `strip_ramp_pos` (light strips that follow stairs, including
  starting the climb before the stairs), `inlay` (floor/ceiling textures anchored to their own
  rect), `panel` (pictures on either axis, scaled by texture width), `oculus` (sky ceiling),
  columns with base and capital, `carve_pair`, generic `liquid`, symmetric `jumppad`.
* Floor minlight skin 16 by default; free-standing blocks lit like floors.
* Blockout texture set (`texgen_blockout.py`): eight distinct zone colours with height marks,
  so no earlier map's look leaks into a layout build.
* Generic `plan.py` (auto levels, legend from the main floors) and `views.py` (brightness readout).

## Checks and tools (`qmap/`)
* `check.py`: stair-feet check (stairs running into pillars or stubs), 16-unit slot check,
  unreached floor reported at **all** heights (v1 silently ignored floors below 0), perches
  excluded from "unreached", spawns inside solid reported instead of crashing.
* New `routes.py` (named runs between flags or any two points), `sightlines.py`, `contact.py`
  (CA pacing proxy), `fsq.py` (error-diffusion quantising for colours the palette lacks).
* `pick_spawns_sym.py`: `SYM=rotate|mirror`, written-half bounds, flag radius and exclusion
  rectangles by environment variable (v1 had Bastion's coordinates hard-coded).
* `collide_cmp.py`: bounds read from the maps (v1 had one map's bounds hard-coded).

## Examples
* Added `ctf_circuit` (b5) and `ca_lyceum` (b5) beside `ctf_bastion` (b19); all three verified to
  rebuild byte-identical maps and WADs from a clean copy of this folder.

## Guide
* Rewritten around the above; new gotchas 12-17; demo findings updated (29 demos, CA on a
  CTF-sized map, theta-route arithmetic); lighting notes on pale and dark materials.

## v2.1 (fixes found while building ctf_strata)
* `routes.py`: no longer crashes when nothing is reachable near the target point; it reports
  "unreachable with these rectangles forbidden" instead.
* Template `zone()`: blockout themes named `blue` and `red` always get the blue and red zone
  colours, whatever order the rooms are carved in (before, two bases could come out the same colour).
* Template `room_lamps()`: a ceiling lamp that would land inside a pillar, baffle or pier now moves to
  the nearest clear spot in the room (before, the light compiler warned "couldn't nudge light out of
  solid" and the lamp was lost). Call `room_lamps` after the room's pillars, as the demo does.
* Template `views.py`: the docstring had the pitch sign backwards. In the renderer, as in Quake,
  a positive pitch looks DOWN and a negative one looks up.
