# AGENTS.md

Instructions for coding agents working *in* the `qmap-ai-toolkit` repository.

- **`README.md`** is the human-facing overview (workflow, example prompts, model notes, licensing).
- **`GUIDE.md`** is the field guide for **designing, building, verifying, and texturing Quake 1 /
  QuakeWorld and Quake 2 maps** with this toolkit. If your task is building a map, read `GUIDE.md` first
  (especially Section 3 before designing, Section 9 before texturing, and Section 14 for Quake 2).
- **This file (`AGENTS.md`)** is about how to maintain, test, and extend the toolkit codebase
  itself.

## Setup & environment

There is no `pyproject.toml`, packaging step, or virtual-env lockfile -- tools are plain Python 3
scripts run directly from the repo (`python3 qmap/<tool>.py ...`).

- **Unit tests**: Python 3 stdlib + `numpy` + `pillow` (renderer tests). `collide_cmp.py`
  needs only stdlib + `numpy`. No `ericw-tools` or external `.bsp` files are required for tests.
- **Full toolkit** (`vprofile.py`, `ctfprofile.py`, `duelprofile.py`, `combatprofile.py`, `trafficprofile.py`, `itemprofile.py`, `q2modes.py`, `texcheck.py`, `render.py`, `view_sheet.py`, `section.py`,
  `iso.py`, `makewad.py`, `texgen*.py`, `plan.py`, `views.py`, `demos/`): `numpy`, `pillow`,
  `scipy`, `matplotlib`, `numba`.
  - `qmap/trace.py` and `qmap/vprofile.py` (and `qmap/ctfprofile.py` / `qmap/duelprofile.py` / `qmap/combatprofile.py` / `qmap/itemprofile.py` / `qmap/trafficprofile.py` / `qmap/q2modes.py` BSP38 checks, which import `vprofile`/`trace`) require
    `numba`. Without `numba`, the `TestVprofile*` tests in `tests/test_checks.py`,
    `tests/test_trace.py`, `tests/test_vprofile_q2.py`, the analyzer/kernel tests in `tests/test_games.py`,
    the Numba collision-array & BSP29-analyzer sub-checks in `tests/test_bsp.py`,
    `TestCtfRouteIndependence` tests in `tests/test_ctfprofile.py`,
    `TestDuelProfile` tests in `tests/test_duelprofile.py`,
    `TestCombatProfile` tests in `tests/test_combatprofile.py`,
    `TestVprofile*` (and the `vprofile` BSP2 test) in `tests/test_race.py`,
    `TestVprofileSpVerification` in `tests/test_sp_verification.py`,
    the `vprofile` hub tests in `tests/test_episode.py`,
    `TestClipVprofileQ2` in `tests/test_clip.py`,
    `test_vprofile_bsp_pockets_exempts_touch_button_front_only` in `tests/test_mechanics.py`,
    `test_warm_numba_cache_succeeds_with_real_vprofile` in `tests/test_run_parallel.py`,
    `tests/test_numba_cache.py` (`TestNumbaCrossModuleCache`),
    `tests/test_profilers_q2.py`,
    `tests/test_q2modes.py` (`TestQ2ModesBsp`, `TestContactQ2Bsp`),
    `tests/test_rj_plat.py`, traffic tests in
    `tests/test_trafficprofile.py`, and the Q2 `demos/traffic.py` integration tests in
    `tests/test_mvd2.py` are skipped rather than failing. Traffic analysis also
    needs SciPy, and PNG tests require Matplotlib (the full toolkit environment).
    Run in a Python environment with `numba` installed whenever you touch `numba_cache.py`, `trace.py`, `vprofile.py`,
    `ctfprofile.py`, `duelprofile.py`, `combatprofile.py`, `trafficprofile.py`, `itemprofile.py`, `q2modes.py`, or `gallery/profiles/`.
  - **Cross-module `@njit(cache=True)` cache invalidation & `__main__` isolation**: Numba's native `.nbi`/`.nbc` cache
    only hashes the file defining each cached function, not imported `@njit` helpers, and names cache files by
    filename stem rather than `mod.__name__`. `qmap/numba_cache.py` fixes both by discovering transitive
    cross-module `@njit` dependencies per dispatcher (folding their SHA-256 digests into Numba's `_source_stamp`),
    guarding cached dispatchers against reading/writing `__main__`/`__mp_main__` environments, and promoting
    directly-run CLI scripts in-place to their canonical module name. Every `qmap/*.py` module defining
    `@njit(cache=True)` kernels must call `numba_cache.bind_module_caches(globals())` at import time (after all
    `@njit` definitions, before `if __name__ == '__main__':`), and directly-runnable CLI scripts must call
    `numba_cache.canonicalize_main_module(globals())` at the start of `if __name__ == '__main__':`
    (`tests/test_numba_cache.py` enforces both invariants). Pass cross-module constants into `@njit(cache=True)` kernels as arguments
    rather than reading copied module globals (Numba freezes plain scalar globals at compile time); if a
    cached kernel must read a constant copied from another module, pass the module where that constant is
    *defined* — not merely an intermediate module it was copied through — via `extra_deps=(...)`.
- **Map compilation** (only needed to smoke-test `template/build.sh` or rebuild `examples/`):
  [`ericw-tools`](https://github.com/ericwa/ericw-tools) built from source with `ERICW` pointing
  to the build directory containing `qbsp/qbsp`, `vis/vis`, and `light/light`, plus `bash`. For
  Quake 2 builds (`GAME=q2`), `template/build.sh` uses `ERICW_Q2` when set and falls back to
  `ERICW` otherwise, keeping Q1 and Q2 compiler lines separate while letting a single ericw-tools
  2.0 checkout work unchanged; it passes `-q2bsp`, `-path`, and `-nodefaultpaths` (no `baseq2`
  install needed) and uses a `0..1` `-minlight` scale (`Q2_MINLIGHT`, default `0.04`; in Q2 mode
  `1.0` is roughly lightmap byte `128`, so `0.04` matches Q1's `5`). On
  Windows, run `build.sh` (and `numba`-dependent checks if `numba` is installed in WSL) from
  WSL/Linux.
- **Optional playtest tools**: a QuakeWorld client (such as `ezQuake`) for multiplayer/race visual
  inspection and screenshots, `mvdsv` for capturing `edicts` dumps for `qmap/itemcheck.py`, a
  vanilla Quake 1 SP engine (`Ironwail`, `QuakeSpasm`, `vkQuake`) for single-player playtesting,
  and Q2PRO / Yamagi Quake II for checking Q2 BSP38 builds.

## Build / test / verify

Use a two-tier test workflow from the repository root:

- **Iterate** (fast feedback on targeted test(s) while editing):

  ```bash
  python3 tests/run_parallel.py -k <name>
  # combine with -p to avoid importing unrelated modules (e.g. focused SP checks):
  python3 tests/run_parallel.py -p 'test_sp*.py' -k trigger_hurt
  # or run a single test class/method directly:
  python3 -m unittest tests.test_sp_verification.TestCheckSpVerification.test_sp_trigger_hurt_progression_killtarget_skills_and_nonlethal -v
  ```

- **Done / hand-off** (full regression suite across workers):

  ```bash
  python3 tests/run_parallel.py
  ```

- **Serial CI / fallback** (plain stdlib `unittest`):

  ```bash
  python3 -m unittest discover -s tests -v
  ```

`tests/run_parallel.py` supports `-j N` (defaults to `min(os.cpu_count() or 1, 8)`), `-p PATTERN`,
`-k PATTERN` (repeatable substring/glob filter matching `unittest -k`), `-s DIR`, `-t DIR`,
`--durations N`, `-v`, `--shuffle`, `--seed N`, and `--no-warmup`. It warms the `qmap/vprofile.py`
Numba cache once in the parent process before spawning workers and caps per-worker native/JIT
threads (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`,
`NUMBA_NUM_THREADS=1`).

A change isn't done until the full `tests/` suite passes. Check the test output for skipped
`numba` tests whenever your change touches `qmap/numba_cache.py`, `qmap/trace.py`, `qmap/vprofile.py`, `qmap/ctfprofile.py`,
`qmap/duelprofile.py`, `qmap/combatprofile.py`, `qmap/trafficprofile.py`, `qmap/itemprofile.py`, or `qmap/q2modes.py`.

When changing `template/` or the compilation/check pipeline (`qmap/check.py`, `qmap/vprofile.py`,
`qmap/makewad.py`, `qmap/render.py`), also run an end-to-end `template/` smoke build if `ERICW`
is available:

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

Clean up all generated files in `template/` afterwards (`gen_map.py`, `bktex/`, `wad_args.txt`,
`*.wad`, `*.map`, `*.bsp`, `*.json`, `*.log`, `*.prt`, `*.lit`, `*.vis`, `*.pts`, `*.png`) --
there is no `.gitignore` filtering build outputs, so check `git status` before committing.

To smoke-test the Q2 build pipeline (`IBSP` version 38, PNG textures + `.wal_json` sidecars, no
`baseq2`):

```bash
export ERICW_Q2=/path/to/ericw-tools/build   # optional if ERICW already points to ericw-tools 2.0
GAME=q2 bash template/build.sh template/q2smoke/maps/smoke.map
```

To smoke-test the full Q2 `template/` generator, checks, plan, and BSP38 RGB renders (24-bit RGB
PNGs + `.wal_json` sidecars — no `fsq.py`, no `makewad.py`, no `wad_args.txt`):

```bash
cd template
python3 texgen_blockout.py textures/bktex --game q2
GAME=q2 bash build.sh
python3 plan.py mymap_b1.json plan.png "Q2 template demo"
python3 views.py mymap_b1.bsp views.png --strict-cameras
```

To install/playtest a Q2 build in Q2PRO (including builds without `zlib`) or Yamagi Quake II (`r_retexturing 1`, the default), drop the emitted `<NAME>.pak` directly into `baseq2/` (pass `PAK=0` to skip `.pak` packaging). Each `<NAME>.pak` is a deterministic `PACK` archive containing `maps/<NAME>.bsp`, `textures/<TEXSET>/*.png` (omitting compile-time `.wal_json` sidecars), and any local custom `env/<SKY>*` skybox files; set a per-map `TEXSET` in `_core.py` (or `TEXSET = None` to use `NAME`, or `TEXSET=...` in the environment) when shipping custom textures so multiple `<NAME>.pak` files dropped into `baseq2/` never collide.

Clean up the generated files under `template/` (`gen_map.py`, `textures/`, `*.map`, `*.bsp`,
`*.pak`, `*.json`, `*.log`, `*.prt`, `*.pts`, `*.png`) and `template/q2smoke/maps/` (`smoke.bsp`,
`smoke.pak`, `smoke.prt`, `smoke.pts`, `smoke.texinfo.json`, `smoke.content.json`, `*.log`) afterwards.

There is no configured formatter, linter, or pre-commit hook yet. Match the style of the
surrounding file and keep diffs clean and scoped.

## Code conventions

- **Flat `qmap/` script imports**: scripts under `qmap/` import siblings directly (`import
  vprofile`, `import texgen`, `import render`), expecting either direct CLI execution
  (`python3 qmap/<script>.py`) or `qmap/` on `sys.path` (as `tests/` does).
- **Template concatenation model**: `template/build.sh` concatenates `_core.py _layout.py
  _itemh.py _items.py _out.py > gen_map.py` and runs `gen_map.py`. Those five files share one
  flat global namespace at runtime rather than importing each other, so keep helper names,
  settings (`NAME`, `SYM`, `XMIN`/`XMAX`, etc.), and globals consistent across all five.
- **Versioning (`VERSION` is single source of truth)**:
  - Root `VERSION` holds 3-part SemVer (`MAJOR.MINOR.PATCH`, trailing newline required).
  - The top heading in `CHANGES.md` must match `VERSION` (`# v<VERSION> ...`). Keep ticket IDs
    out of `CHANGES.md` bullets.
  - Top-level doc headings (`README.md`, `GUIDE.md`, `qmap/ITEMS.md`, `qmap/RENDERING.md`, `qmap/TEXCHECK.md`, `qmap/COMBATPROFILE.md`, `qmap/DUELPROFILE.md`, `qmap/TRAFFICPROFILE.md`)
    and `template/` file banners (`_core.py`, `_out.py`, `plan.py`, `texgen_blockout.py`, `views.py`) must not
    hardcode release numbers or the old name `qmap-toolkit`. `tests/test_version.py` enforces
    all of these plus valid relative links/anchors in `README.md`.
- **CLI exit-code vs stdout conventions**:
  - `qmap/collide_cmp.py` signals results via exit codes (`0` identical, `1` collision/contents
    differ, `2` under-resolved or voxel-budget refusal).
  - `qmap/episode.py` exits `0` when clean and `1` on hard chain/hub validation, packaging, or
    input errors (so `build_episode.sh` stops before staging a broken mod or `.pak`).
  - `qmap/check.py` and `qmap/vprofile.py --check` print diagnostics (`PROBLEMS`, `TRAPS`,
    `BLIND POCKETS`, narrow passages) to stdout and exit `0` so `template/build.sh` (which runs
    with `set -e`) completes both checks in one run. Don't silently change these exit-code
    contracts without updating `template/build.sh` and `GUIDE.md`.
- **Extending the toolkit**: `template/`, `qmap/`, and `GUIDE.md` are meant to grow as real map
  designs and playtests outgrow them. Prototype map-specific primitives inside a map folder
  first, then fold the clean, general version into `template/` or `qmap/` (and document any
  hard-won gotcha in `GUIDE.md` Section 9).

## Invariants (don't relax these without asking)

- **`qmap/check.py` `exec()` globals compatibility**: `contact.py`, `sightlines.py`, `routes.py`,
  `flagtime.py`, `pick_spawns.py`, and `pick_spawns_sym.py` load `check.py` via
  `exec(open('check.py').read(), g)` (where `g` has no `'__name__'` key) and read its
  module-level globals (`d`, `C`, `XMIN`, `YMIN`, `NX`, `NY`, `BOT`, `TOP`, `cols`, `AIR`,
  `solid_at`, `nodes`, `neighbours`, `bfs`, `spawns`, `snodes`, `reach`, `r0`, `TELEPORTS`).
  Keep the `if globals().get('__name__') in ('__main__', None):` block and
  `globals().update(_res['env'])` intact -- `test_exec_compat_for_contact_sightlines_and_routes`
  guards this.
- **Zero third-party or id Software assets**: never commit third-party or id Software `.bsp`,
  `.wad`, `.wal`, `.pak`, palette (`colormap.pcx`), texture, or map files. All textures are
  synthesized procedurally from code:
  - **Quake 1 / QuakeWorld**: quantized to `qmap/quake_palette.lmp` (LibreQuake, BSD-3-Clause;
    keep `qmap/quake_palette.LICENSE.txt`) and packed into a WAD2 via `qmap/makewad.py`.
  - **Quake 2**: written directly as unquantized 24-bit RGB `.png` files paired with `.wal_json`
    sidecars under `textures/<set>/` (`qmap/q2tex.py`, `--game q2` / `GAME=q2`) — no palette
    file, no `.wal`, no `.pak`, and no `baseq2` install (`fsq.py` and `makewad.py` are not
    involved; `ericw-tools` compiles PNG + `.wal_json` with `-path <dir> -nodefaultpaths` and
    Q2PRO / Yamagi load the `.png` directly when no `.wal` exists).

  Reference benchmarks in `gallery/profiles/`, `gallery/items/`, and `gallery/traffic/` store
  aggregate measurement JSON/tables only -- never redistribute reference BSPs.
- **Keep `examples/` reproducible**: `examples/ca_lyceum`, `examples/ctf_circuit`,
  `examples/ctf_strata`, `examples/ctf_bastion`, `examples/q2_duel_turbine`,
  `examples/q2_ffa_silo`, and `examples/q2_ctf_conduit` are frozen reference snapshots that rebuild
  cleanly (with byte-identical `.map` output) from this repo. Do not edit `examples/` when
  evolving `template/` unless intentionally fixing a broken example build.
- **`qmap/collide_cmp.py` matches live `ericw-tools qbsp`**: `WORLD_ENTITY_TYPES`, brush/comment
  parsing, and the 6-class hull-0 + player-hull comparison (`solid`, `proj`, `sky`, `water`,
  `slime`, `lava`) are calibrated against live `qbsp` output. Don't alter entity/texture
  classification or parser rules without verifying against real `qbsp` and updating
  `tests/test_collide_cmp.py`.
- **Keep `template/` clean and buildable**: `template/` must compile cleanly as-is into its small
  demo map and must not accumulate generated build artifacts in git.

## Architecture map

### Root & documentation

| Path | Responsibility |
| --- | --- |
| `README.md` | Human-facing overview, example prompts, workflow summary, model table, licensing. |
| `GUIDE.md` | End-to-end map-making field guide (process, design, verticality, sizing, item economy, Q2 mode profiles, gotchas, and Quake 2 design/pipeline chapter). |
| `VERSION` | Single source of truth for toolkit SemVer (`MAJOR.MINOR.PATCH`). |
| `LICENSE` | MIT License (covers the repository, except `qmap/quake_palette.lmp`). |
| `CHANGES.md` | Release changelog (top heading must match `VERSION`). |
| `gallery/` | Plans and renders for the nine Q1 maps and three Q2 examples (`GALLERY.md`), verticality, duel, CTF, combat, lighting & Quake 2 benchmarks (`profiles/profiles.json`, `profiles/large_refs.json`, `profiles/duel_refs.json`, `profiles/ctf_refs.json`, `profiles/combat_refs.json`, `profiles/render_refs.json`, `profiles/q2_refs.json`, `profiles/q2_duel_refs.json`, `profiles/q2_ctf_refs.json`), item-placement study (`items/`), and traffic MVD validation (`traffic/`). |
| `examples/` | Seven frozen, reproducible reference maps: four Q1 (`ca_lyceum`, `ctf_circuit`, `ctf_strata`, `ctf_bastion`) and three Q2 (`q2_duel_turbine`, `q2_ffa_silo`, `q2_ctf_conduit`). |

### `template/` -- starting point for each new map

| File | Responsibility |
| --- | --- |
| `_core.py` | Per-map settings (`NAME`, `WAD`, `TITLE`, `MODE`, `REF`, `WORLDTYPE`, `RACE_ROUTE_FORMAT`, `SYM`, `WALL_GRAMMAR`, `TEXSET`, `SKY`, `EDGE_TEX`, `LIQUID_TEX`, `TELE_WARP_TEX`, `TELE_MAT_TEX`, `PLAT_TEX`, `BUTTON_TEX`, `DOOR_TEX`, `SECRET_DOOR_TEX`, `MOVER_TEX_CENTER`, bounds, light scale), 16-unit multi-floor column grid, building primitives (`carve`, `fill`, `stairs` with off-grid `run` support, stacked-room `STAIR_WARNINGS`, and opt-in `clip=True` ramp smoothing, `clip` for Q1 `CLIP` / Q2 `PLAYERCLIP` movement-smoothing boxes, bevel prisms, & ramps, `terrace`, `pyramid`, `ramp`, `diag_ramp`, `prism`, `chamfer`, `diag_wall`, `sloped_ceil`, `gable_ceil`, `barrel_vault`, `arch_door`, `truss`, `buttress`, `curved_wall`, `curved_stairs`, `rotunda`, `cylinder`, `teleporter`, `tele_gate`, `tele_recess`, `tele_pair`, `tele_pit` with recessed trigger depth & `inset=`, `tele_pad` (Q2-native freestanding pad/plinth), `tele_dest` (shared destinations & Q1 `drop_in=True` elevated exits), `ra2_arena` & `spawn(..., arena=)` for OpenRA2, `reset_zone`, `race_route`, `plat`/`door` (single or multi-switch `button=`)/`button`/`secret_door`/`train`/`episode_gate`/`boss_gate` with Q1 & Q2 `g_func.c` keys/spawnflags, per-face `side_tex` / `EDGE_TEX` defaults, `center`, Valve 220 `fit`, & `world_u`, `player_start`, `player_start2`, `coop_spawn`, `monster`, `key`, `sigil`, `trigger_once`, `trigger_multiple`, `trigger_relay`, `trigger_counter`, `trigger_secret`, `trigger_hurt`, `trigger_changelevel`, `trigger_setskill`, `jumppad`, `push_volume`, `liquid` with `open_sides`/`waterfall` opt-outs, `panel` with `freestanding` & `seamless` opt-outs, `inlay` with `seamless` opt-out, `oculus`, `strip_ramp`, `carve_pair` recording `TEAM_PAIR`, `split_halves`), wall-clear lamp-aware ceiling & `point_light()` per-light `_color` helpers, `ambient()` soundscapes (Q1 `ambient_*` / Q2 `target_speaker`), and Q1/Q2 texture mapping (`map_tex()`). |
| `_layout.py` | Demo room layout exercising axial, non-box, clipped-stair/bevel, ambient-soundscape, and mechanics primitives across all symmetry modes (replaced per map). |
| `_itemh.py`, `_items.py` | Pickup placement helper and item list (supports Q1 items — incl. `H15` health, `BIG_AMMO_SHORT` `flags=1` crate labels `r10`/`c12`/`n50`/`s40`, and all four Q1 powerups — and centered Q2 multiplayer items under `GAME=q2`, `Q2_SHORT`, rejecting `weapon_blaster`, Q1 `item_health` `flags=3`, and non-zero Q2 item `spawnflags`). |
| `_out.py` | `.map` + `.json` (+ opt-in KTX `.route`) writer: per-face texturing, opt-in wall-grammar presets (`banded`, `ashlar`, `ribbed`, `courtyard`, `fortress`) with vertical non-solid ribs, Valve 220 axes (and full Valve 220 + `.wal_json`-preserving `MIST\|DETAIL` overrides, Q2 worldspawn/lights/movers/teleporters/spawns/OpenRA2 `arena`/items under `GAME=q2`), Q1 `clip` / Q2 `PLAYERCLIP\|DETAIL`+`NODRAW` movement-smoothing brushes, `ambient_*`/`target_speaker` soundscapes, sloped/vaulted ceilings, pendant lamps (with wall cornices anchored above manual wall-adjacent lamps), arch trims, trusses, buttresses, bottom-anchored low `rail` UVs, off-grid `stairs()` step brushes, axial & diagonal ramps, runtime movers (including `func_door_secret`, `func_train`/`path_corner`, `func_episodegate`, `func_bossgate`, with viewer-right UV orientation on `fit`/`center`), aligned non-solid slipgate fixtures, `tele_pit` / Q2 `tele_pad` pads & shared `tele_dest` entities, SP/episode entities (`worldtype`, explicit `info_player_start`, `info_player_start2`, `info_player_coop`, Quake 1 monsters, keys & sigils with `z + 32` origin, brush & point triggers incl. `trigger_setskill`, target/targetname wiring warnings), KTX `race_route_start`/`race_route_marker` chains, off-grid floor/ceiling inlays, resolved `surface_textures`/`inlays`/`decal_meta`/`liquid_meta`/`push_meta` JSON exports, and 16-unit floor minlight skins. |
| `texgen_blockout.py` | Procedural zone-coloured blockout textures (incl. `bk_door` door panels) with 32/64/128-unit height marks (`--game q1` WAD PNGs + `wad_args.txt`; `--game q2` 24-bit RGB PNGs + `.wal_json` sidecars covering walls, floors, doors, sky, lights, `MIST`, liquids, `PLAYERCLIP`, and sidecar-linked animations). |
| `build.sh` | Concatenates `_core.._out` -> `gen_map.py` (or compiles an explicit `.map` arg / `BUILD_MAP=`) -> `qbsp` (`BSP2=1` for `-bsp2`) -> `vis` -> `light` -> `check.py` -> `vprofile.py` (`--mode race` when `MODE=race`, `--mode sp` when `MODE=sp`, else `--check --targets --ref "$VPROFILE_REF"` defaulting to `_core.py`'s `REF` or `auto`; plus optional `TEXCHECK=1` `texcheck.py --json "$N.json"` lint with `TEXCHECK_FLAGS` passthrough). Accepts `GAME=q1` (default) or `GAME=q2` (`ERICW_Q2` fallback to `ERICW`, `-q2bsp -path ... -nodefaultpaths`, `0..1` `-minlight`, runs `check.py --game q2` when JSON is present, `vprofile.py --check --targets --ref "$VPROFILE_REF"`, optional `TEXCHECK=1` `texcheck.py <N>.map --bsp <N>.bsp --json "$N.json" --path "$Q2_SEARCH_PATH"` with `TEXCHECK_FLAGS` passthrough, and emits a deterministic drop-in `<NAME>.pak` via `qmap/pak.py` by default with per-map `TEXSET` and optional `env/<SKY>*`; pass `PAK=0` to skip). |
| `q2smoke/` | Hand-written one-room Q2 smoke harness (`maps/smoke.map`, procedural 24-bit PNGs + `.wal_json` sidecars under `textures/bktex/`, and `gen_textures.py` with zero id assets) covering `IBSP` v38 compile, `info_player_start` + `info_player_deathmatch`, `SURF_LIGHT`, `SURF_SKY`, non-solid `CONTENTS_MIST`, and 1:1 scale on a non-square 128x32 PNG. |
| `plan.py`, `views.py` | Top-down multi-level floor plan (with `trigger_push` volumes/arrows, race route, SP overlays/legend, and Q2 liquid/Mega/powerup styling) and software-rendered preview sheet with ezQuake & Q2PRO (`--preset q2pro`) brightness, dynamic-range, and floor-shadow diagnostics. |

### `qmap/` -- shared verification, analytics, rendering & texture tools

| Module | Responsibility |
| --- | --- |
| `games.py` | Stdlib-only per-game constants, physics, standing/ducked/pickup boxes, weapon stats, full QW & Q2 multiplayer item/respawn tables, and spawn/teleporter/push entity metadata (`games.QW`, `games.Q2`, `get_game()`), with primary-source citations. |
| `bsp.py` | Shared binary BSP reader for Quake 1 (`BSP29`, `BSP2`, `BSP2-RMQ`) and Quake 2 (`IBSP:38` with 4-byte `uint16` edges, `QBSP:38` Qbism with 8-byte `uint32` edges): version detection with file+version error messages, lump access by name, entity-text parser (`parse_entities`/`read_entities`), zero-copy NumPy structured views for geometry/models/clipnodes/brushes/brushsides/areas/areaportals, and flat C-contiguous Numba-ready collision arrays (`collision_arrays()`). Routed through by `vprofile.py`, `render.py`, `texcheck.py`, `itemprofile.py`, `ctfprofile.py`, `duelprofile.py`, `combatprofile.py`, and `trafficprofile.py`. |
| `numba_cache.py` | Content-addressed dependency stamping (`bind_module_caches`, `discover_dependency_files`) and `__main__`/`__mp_main__` cache-poisoning protection (`canonicalize_main_module` + load/save guard) across all 7 Numba modules in `qmap/` (`trace.py`, `vprofile.py`, `ctfprofile.py`, `combatprofile.py`, `duelprofile.py`, `trafficprofile.py`, `q2modes.py`): folds transitive cross-module `@njit(cache=True)` dependency SHA-256 digests into Numba's `.nbi` `_source_stamp` so helper edits invalidate caller caches automatically without manual `__pycache__` deletion or warm-run recompilation, promotes directly-run CLI scripts in-place to their canonical module name so CLI and `spawn` worker runs safely share `.nbc` caches, refuses to persist ephemeral `__main__`/`__mp_main__` environments, and self-heals pre-existing stale or poisoned `.nbc` files as cache misses. |
| `trace.py` | Shared Numba `@njit` collision tracer (`BSPTracer`, `box_trace`, `point_contents`, `box_solid`, `scan_floors` with `FLOOR_NORMAL_Z = 0.7` dry steep-slope floor filtering & `q1/q2_scan_floors_with_normals()`) over `qmap/bsp.py` flat collision arrays: Q2 (`IBSP:38`/`QBSP:38`) brush-plane box tracing (`CM_BoxTrace` / `CM_PointContents` / optional closed area portals / analytical column floor scan with plane normals) with standing, ducked, and point presets from `qmap/games.py`, plus unified Q1 (`BSP29`/`BSP2`) clipnode and hull-0 tracing (`numba` required). |
| `check.py` | Grid-level checks on generator JSON (`--game q1\|q2` or auto-detected from JSON): reachability (32-wide hull-footprint steps, strict `> 56u` hull clearance, `clip()` `PLAYER_AIR` separation across reachability & player-hull mechanics checks keeping sightlines/backing/shootable buttons visual-only, Q2 `56u` jump height & `66u` spawn/teleporter-exit headroom, `trigger_push`/`push_volume` shaft/chain/wall-slide simulation & non-SP `PUSH_ONCE`/`NOT_DEATHMATCH` filtering, thin teleporter trigger max-overlap fallback, synthetic steep (`normal.z < 0.7`) solid `buttress()` stand-in top filtering with downhill slides/low-ledge jumps/sloped-bank swims, water swim-out edges, lava/slime exclusion, OpenRA2 per-arena scoping), Q1 & Q2 spawns (`info_player_start` + `info_player_deathmatch` + `info_player_team1/2`, flagging MP spawns overlapping active `trigger_hurt` volumes and brush movers — lowered `func_plat` pits/rider shafts, closed/swept doors, gates, buttons, and `func_train` paths, plus Q2 `info_player_deathmatch` `64x64` `dmspot` pads, while checking SP starts against initial mover solids only in `--mode sp` so lift starts pass but buried starts are still caught), Q1 & Q2 items/labels (RL/RG/BA/CA/MH; no LG in Q2), Q2 `misc_teleporter` & `tele_pad()` reachability/traps/plinth checks, submerged spawns, liquid texture / `.wal_json` warnings & uncontained `liquid()` vertical face checks (`UNCONTAINED LIQUIDS:`), one-way traps, blind pockets (with secret-alcove & touch-button exemptions), floating structural solids (incl. unanchored `bridge`/`canopy`/`overhang`/`perch` slabs in arena/SP, with `mat='float'` and `--mode race` opt-outs, plus physical `'lamp'` fixtures lacking a flush solid non-sky ceiling in all modes), `truss()`/`buttress()` solid wall/ceiling backing, `arch_door(..., trim=True)` upper-floor protrusion, `panel()` decal ceiling/solid/prism clipping & solid non-sky wall backing (`freestanding=True` opt-out), vertical sky drop-curtains, cross-team symmetry (`TEAM_PAIR` / `blue*` vs `red*`) theme leaks, leftover blockout texture (`bk_*` / `*_bk`) warnings on custom-textured maps (`blockout_warnings`), spawn sightlines, item margins, prism footprint clearance & teleporter pad/frame/destination overlap, perches, stair feet, blocked & visually carved-away stairs (pre-`CLIP` step-solid check across full width) & axial `ramps`, invisible floating `CLIP` floors over `> 24u` visual air (`floating_clips`), `diag_ramp` head/foot continuity, 16-unit slots (with `32x32` hull refinement on angled `'diag'` prisms), deceptive sub-hull vertical openings (`38..56u` wide `>= 48u` overhangs/lintels blocking Q1 hull 1), prism separation (`--min-prism-sep`, with local floor scoping, `kind='stair'` curved/half-turn wall-entry, flush structural wall/rail/bridge exemptions, & `fill()`/room gap parity), conservative runtime-mechanics (incl. Q2 `g_func.c` mover key/spawnflag/swept-clearance & `func_train` checks and `func_button` full-footprint solid non-sky backing), `tele_recess` enclosure / `tele_gate` backing-wall, `tele_pit` opening/enclosure/collar/recessed-trigger depth, room-side outer-frame & threshold-mat clearance, & teleporter exit runway/ledge-drop, elevated `drop_in` clearance/fall-damage, & destination-vs-trigger loop diagnostics, `ZONE_FLOOR`, stacked-room `stairs()`, & wiring warning echoes, hull-1/hull-2 monster clearance & crucified zombie wall-backing checks, and Q1-only `--mode race` (directed start->finish route checks, `--race-max-gap` clear-pit momentum gaps, relaxed one-way traps, exclusive reset-teleporter & first-trigger clearance checks, and QuakeWorld `±4096` network-coord notices; refused on Q2) & `--mode sp [--gravity 800] [--allow-lock-bypass] [--sp-budget-profile standalone\|carryover]` (directed `player_start`->`trigger_changelevel` progression, gravity-scaled SP jump height/ceiling-clipped arcs/gap reach/vertical touch bounds, elevated / low-gravity / water-drop SP spawn & teleporter destination drop resolution with fall-height awareness, lethal vs. non-lethal `trigger_hurt` hazard modeling with `killtarget` & skill flags, lock-and-key / target-targetname / `trigger_counter` / per-skill / pre-key-drop softlock validation (including horizontal run-off drop trajectories through mid-air non-exit triggers with landing-floor exit-reachability validation), lock-and-key / locked-door bypass detection (hard `sp_problems` when both sides of a Silver/Gold key door are reachable sealed, advisory `sp_notes` for targeted doors & exit-only bypasses; `--allow-lock-bypass` / per-door `allow_bypass=True` opt-out), bounded event-order / state search for multi-key wrong-order & one-key-per-color pickup stranding and irreversible one-way bridge return-trip stranding (with unified `320 u/s` delay + door-motion timing across delayed/gated bridges, below-floor rising lifts, slow-retracting bridges & `func_door` ferries, plus best-effort `avoidable bridge removal` notes), hybrid SP+DM `deathmatch > 0` item-overlap checks & `NOT_DEATHMATCH (2048)` key/sigil/key-door notes when `info_player_deathmatch` spawns are present, per-skill monster HP vs. non-secret usable ammo nominal damage ratio budget audit (`sp_budget`), relaxed one-way drops with dead-pit traps, and secret-alcove blind-pocket exemptions; refused on Q2). |
| `vprofile.py` | Compiled BSP29/BSP2/BSP2rmq and Quake 2 BSP38 (`IBSP:38`/`QBSP:38`, via `qmap/trace.py`) player-hull check (`--check`: `normal.z >= 0.7` dry steep-slope floor filtering with downhill slides, low steep-ledge jumps, narrow dry V-ditch run-over, and waist-deep submerged steep banks / narrow flooded V-channels; traps, OpenRA2 per-arena scoping, MP spawns overlapping brush movers — lowered `func_plat` pits/rider shafts, closed/swept doors, trains, gates, buttons, plus Q2 `info_player_deathmatch` `64x64` `dmspot` pads — or active `trigger_hurt` submodels, narrow passages `--min-passage`, deceptive sub-hull vertical openings `38..56u` in hull 0 blocked in Q1 hull 1, invisible floating `CLIP` / `PLAYERCLIP` floors over `> 24u` visual air (Q1 hull-0 vs hull-1 & Q2 `MASK_SOLID` vs `MASK_PLAYERSOLID`), blind pockets with secret-alcove & touch-button exemptions, item solid clearance — Q1 hull-1/hull-0 or Q2 centered `-15..15` pickup box — hull-1 `32x32x56` & hull-2 `64x64x88` monster clearance via `m['h'][2]` clipnodes, slab drop-through & floor support, unreachable items, plus companion-JSON push-pad/shaft/chain landing, blocked-stair, axial-`ramp`, & `diag_ramp` continuity checks), `--mode race` (Q1 in-BSP `race_route_start`/`.route`/JSON route & reset-teleporter validation, `--race-max-gap`; refused on BSP38), `--mode sp [--gravity 800]` (Q1 directed `info_player_start`->`trigger_changelevel` progression, gravity-scaled SP jump height/ceiling-clipped arcs/gap reach/vertical touch bounds, elevated / low-gravity / water-drop SP spawn & `info_teleport_destination` drop resolution with fall-height awareness, lethal vs. non-lethal `trigger_hurt` hazard modeling with `killtarget` & skill flags, lock-and-key / target-targetname / `trigger_counter` / targeted `func_plat` / skill-flag / pre-key-drop softlock validation (including horizontal run-off drop trajectories through mid-air non-exit triggers with landing-floor exit-reachability validation), bounded event-order / state search for multi-key wrong-order & one-key-per-color pickup stranding and irreversible one-way bridge return-trip stranding (with unified `320 u/s` delay + door-motion timing across delayed/gated bridges, below-floor rising lifts, slow-retracting bridges & `func_door` ferries, plus best-effort `avoidable bridge removal` notes), and standalone BSP wiring lint; refused on BSP38), arena-mode deep horizontal drop-offs (`64u < drop <= 512u`) and hazard-floor solid-slab drop/gap guards, water swim-out modeling, Q1 & Q2 `func_plat` lift-climb, vertical `trigger_push` shaft step-offs / multi-brush chains / active-push sliding / non-SP `PUSH_ONCE` & `NOT_DEATHMATCH` filtering, Q2 `func_train` + `path_corner` timed edges, Q1 & Q2 `--rj` ceiling-checked rocket-jump routing & high-ground counterability (Q2 via `games.Q2` rocket physics and `trace.py`), opt-in Q2 `--double-jump` step/crate edges (always excluded from `--check`), verticality & advisory shape (`footprint_fill`, `headroom_p25`/`p50`/`p90`/`ratio`) benchmark (`--targets --ref duel\|large\|q2duel\|q2dm\|auto`; loads Q2 pools from `gallery/profiles/q2_refs.json`), and travel-distance sizing (`numba` required). |
| `ctfprofile.py` | Compiled BSP29/BSP2 (QuakeWorld) and Quake 2 BSP38 (`IBSP:38`/`QBSP:38`, via `qmap/trace.py`) CTF route-independence diagnostic: walk (`320 u/s` QW / `300 u/s` Q2, hook-off) and grapple (`650 u/s + 0.35s` QW / ThreeWave `650 u/s` non-sky flight + `650 u/s` pull within `64u` in Q2) flag routes, Q2 `item_tech1..4` (`60s` respawn) & initial/dm spawn inventory, LOS-separated midfield lanes, single-vantage choke detection, flag exits/sightlines, advisory shape field passthrough (`footprint_fill`, `headroom_*`), `game: q2` header, and two-panel PNG plots (QW classics in `gallery/profiles/ctf_refs.json`; `q2ctf1`–`q2ctf5` benchmarks in `gallery/profiles/q2_ctf_refs.json`; `numba` required). |
| `duelprofile.py`, `DUELPROFILE.md` | Compiled BSP29 (QuakeWorld) and Q2 BSP38 (`IBSP:38`/`QBSP:38`) duel spawn vulnerability (`1,000u` QW `ATTN_NORM` / `1,080u` Q2 `ATTN_IDLE` respawn sound & LOS, `RA`/`MH` or `BA`/`MH` interception & time-to-LOS), per-spawn walk recovery (`320 u/s` QW / `300 u/s` Q2) & weapon-race margin, and comeback loop (`YA ↔ MH` vs. `RA` overlook in QW, `CA ↔ MH` vs. `BA` overlook in Q2), calibrated to 5 QW duel classics + `dm4` negative control in `gallery/profiles/duel_refs.json` and 11 Q2 duel references in `gallery/profiles/q2_duel_refs.json` (`numba` required). |
| `combatprofile.py`, `COMBATPROFILE.md` | Compiled BSP29 and Quake 2 BSP38 (`IBSP:38`/`QBSP:38`) 3D exposure, overlook asymmetry (kill boxes & oppressive perches), and disengage / time-to-cover analyzer (QW calibrated against 15 classic maps in `combat_refs.json`; Q2 calibrated against 12 Q2 references in `q2_refs.json` via `--ref q2duel\|q2dm\|q2all\|auto`, parameterised from `games.Q2` weapons/movement including railgun hitscan cover/sightline rules and `game: q2` header), with `--instagib` rail-only sightline report (longest hitscan lines, cross-arena sightlines, spawn-to-spawn rail LOS), floor-sliced PNG heatmaps, and `--diff` mode (`numba` required). |
| `q2modes.py` | Quake 2 mode profile definitions & BSP38 validator (`--mode duel\|tdm\|ffa\|ra2\|instagib\|freezetag`): Quake 2 reference area/spawn/spacing bands, source-verified OpenTDM & OpenFFA entity/cap checks (`64` spawns), OpenRA2 `arena` key validation & single-arena fallback, Instagib rail-only sightline check via `combatprofile.py --instagib`, and Freeze Tag (`dbircsak/freeze-tag-quake2-rerelease`) `MELEE_DISTANCE = 50u` standing thaw-spot (`@njit` via `trace.py`) & `1000u` non-sky grapple-route checks (`numba` required for BSP38 analysis; stdlib entity/profile checks work without `numba`). |
| `trafficprofile.py`, `TRAFFICPROFILE.md` | Directed demand-weighted shortest-path betweenness on BSP29 and Quake 2 BSP38 (`IBSP:38`/`QBSP:38`) with QW (`ca`/`tdm`/`ffa`/`ctf`) and Q2 (`OpenRA2`/`OpenTDM`/`OpenFFA`/`CTF`; `ra2`/`ca` alias `OpenRA2` on Q2, with `--arena N` per-arena scoping for multi-arena OpenRA2 maps) mode families, `game: q2` header, predicted dead wings and overloaded-choke candidates, floor-sliced PNGs and `--diff` build diffs; human-demo correlation evidence in `gallery/traffic/`. |
| `collide_cmp.py` | Quake 1 & Quake 2 (`--game auto\|q1\|q2`, `--path`) static-world voxel comparator (`solid`, `proj`, `sky`, `water`, `slime`, `lava`, plus Q2 `ladder`) auditing visual-pass `.map` collision diffs (rejects `.bsp` / binary inputs with exit `2`; applies Q1 texture/hull rules and Q2 face ints + `.wal_json` + `face_get_contents()` + live-calibrated `WORLD_ENTITY_TYPES_Q2`); separately inventories excluded Q1 & Q2 runtime movers, triggers, monsters, keys, area portals, and teleport/path wiring. |
| `texcheck.py`, `TEXCHECK.md` | Quake 1 & Quake 2 source (`.map` incl. Q2 face ints & `.wal_json`) and compiled BSP29/BSP2/BSP2rmq/BSP38 (`IBSP:38`/`QBSP:38`) texture alignment and visual hazards: courses, seams, portals (Q1 `*` / Q2 `SURF_WARP`), `func_plat`, opt-in `--panel-texture` & auto-discovered `inlay()`/`panel()` (`--json`, `seamless=True` opt-out) fractional panel tiling & UV origin checks (`panel-tile-fraction`), leftover blockout texture detection (`leftover-blockout`), uncontained vertical liquid faces (`uncontained-liquid`), Q1 WADs / Q2 local PNGs, illusionary contents, sky overlaps & vertical sky drop-curtains (`sky*` in Q1, `SURF_SKY` in Q2), Q2 local custom `env/<SKY>*` skybox 12-edge seam checks (`skybox-seam`, `--skybox-tolerance`), and dark standable floors (`.lit` in Q1, in-BSP38 RGB lightmaps & brush standability in Q2); opt-in `TEXCHECK=1` build integration. |
| `pak.py` | Stdlib-only Quake 1 / Quake 2 `PACK` (`.pak`) archive reader/writer (`write_pak`, `read_pak`, `read_pak_member`, `_validate_pak_name`, enforcing the 55-byte `name[56]` limit and case-insensitive uniqueness) shared with `episode.py`, plus `package_q2_map()` and CLI (`pack`, `inspect`) emitting deterministic drop-in `<NAME>.pak` archives (`maps/<NAME>.bsp`, `textures/<TEXSET>/*.png` omitting `.wal_json`, and local custom `env/<SKY>*` skyboxes). |
| `episode.py` | Multi-map Quake 1 SP episode scaffolding (`init` with `episode.json`, `build_episode.sh`, and fallback hub DM spawns), `trigger_changelevel` chain & `start.bsp` hub validation (`check` on JSON/BSP29/BSP2/MAP, incl. `info_player_start2`, `trigger_setskill`, `func_episodegate`, `func_bossgate`, `item_sigil`, hub DM spawn coverage, per-skill monster HP vs. non-secret ammo damage ratio budget audit, and pistol-start notes), and `-game <mod>/maps/` or Quake 1 `PACK` (`pak0.pak`, via `pak.py`) packaging (`package`, `inspect-pak`). |
| `pick_spawns.py`, `pick_spawns_sym.py` | Spawn solvers finding mutually invisible dry-floor spots on QuakeWorld and Quake 2 (`game='q2'`, enforcing `66u` spawn headroom, `64x64` `dmspot` floor-pad footprint clearance, and `misc_teleporters`/`item_health_mega` exclusion), clear of active MP brush movers (`func_plat` pits/shafts, closed/swept doors, gates, buttons, `func_train` paths), active `trigger_hurt` volumes, `trigger_push` volumes & `96u` `push_volume(..., dest=...)` landings, and Q1 teleporter `96u` forward exit runways (including symmetric copies in `pick_spawns_sym.py`): maximum set (`--mode max`, asymmetric or `rotate`/`mirror`) or duel-scored 5–7 spawn sets (`--mode duel`) balancing fast weapon/armor recovery (`320 u/s` QW / `300 u/s` Q2), zone/height spread, and soft `RA`/`MH` (`BA`/`MH`) pressure. |
| `routes.py` | 8-way Dijkstra walking routes and timings on `check.py`'s floor graph (`320 u/s` walk / `460 u/s` solo hook in QW; `300 u/s` walk / `650 u/s` best-case grapple pull in Q2). |
| `flagtime.py` | Legacy flag-to-flag route timing helper scaled to an early map's `b1` hook pace. |
| `sightlines.py` | Longest straight eye-level sightlines per floor level along X and Y. |
| `contact.py` | CA / RA2 / team-mode pacing proxy comparing spawn spread across random team splits on Q1 & Q2 generator JSONs (`300 u/s` walk time + `game: q2` header on Q2) and compiled BSP29/BSP2/BSP38 maps, with per-arena Rocket Arena 2 grouping (`--arena N`). |
| `itemprofile.py`, `ITEMS.md` | BSP29 and Quake 2 BSP38 (`IBSP:38`/`QBSP:38`) pickup inventory (QW `H15`/`H25` & small/big ammo splits; Q2 `H2`/`H10`/`H25` & centered pickups), directed route matrices (QW RL/LG/armor/MH; Q2 RL/RG/BA/CA/MH with no LG) and walk-time / major-resource transit & sound-range diagnostics (`1000u` QW / `2080u` Q2, `func_plat` lifts, water swim edges, optional `--rj` shortcut deltas & RJ-only perch resolution), trio diagnostics, `--diff` build comparisons, `game: q2` header, and non-destructive `--move` evaluation. |
| `itemcheck.py` | Offline verification of generated pickup coordinates against a captured MVDSV `edicts` dump. |
| `render.py`, `view_sheet.py`, `RENDERING.md` | BSP29/BSP2/BSP2rmq (companion `.lit` RGB, dual-layer `256x128` `sky*` index-0 compositing) and Quake 2 BSP38 (`IBSP:38`/`QBSP:38`, in-BSP RGB lightmaps, PNG textures, `SURF_SKY` with local `env/<SKY>*` cubemap skybox projection and 2D/gradient fallbacks) previews with ezQuake and `--preset q2pro` Q2PRO lighting controls, camera checks, luminance contrast / floor-shadow diagnostics, and shared-camera before/after sheets. |
| `section.py`, `iso.py` | Vertical slice diagrams (defaulting to two centered orthogonal cuts when no cuts are given) and multi-height isometric cutaways from generator JSON. |
| `makewad.py` | Packs palette-quantized PNGs (including `_fbr` fullbrights) into a Quake WAD2 using `quake_palette.lmp`. |
| `fsq.py` | 3x3-tiled serpentine Floyd-Steinberg error-diffusion quantizer over Quake palette subsets. |
| `q2tex.py` | Quake 2 24-bit RGB PNG + `.wal_json` sidecar writer, surface-role presets (`solid_wall`, `floor`, `sky`, `light`, `mist`, `liquid`/`water`/`lava`/`slime`, `player_clip`), `textures/`-relative `.map` texture naming (`<set>/<name>`), sidecar `"animation"` chain writer, and seamless 6-face skybox writer (`save_q2_skybox()` encoding Q2's `st_to_vec` face orientations, plus `skybox_face_dirs()`/`Q2_SKY_EDGES`; no palette, no `.wal`, no `fsq.py`/`makewad.py`). |
| `texgen.py`, `texgen_cistern.py`, `texgen_runic.py` | Reusable procedural texture generators (`--game q1` palette-quantized PNGs; `--game q2` unquantized 24-bit RGB PNGs + `.wal_json` sidecars) and palette quantization helpers. |
| `strip_ill.py` | Legacy helper for stripping illusionary entities from `.map` files. |

### `demos/` -- QuakeWorld `.mvd` & Quake 2 `.mvd2` analysis

| Module | Responsibility |
| --- | --- |
| `mvd.py` | Minimal QuakeWorld `.mvd` reader (standard short/8 coordinates, player positions, frags, flag prints). |
| `mvd2.py` | Q2PRO `.mvd2` / `.mvd2.gz` reader (MVD protocol 37, versions 2009–2013, legacy and `MVF_EXTLIMITS`/`MVF_EXTLIMITS_2` wire layouts, `mvd_serverdata` state reset, `svc_playerinfo` positions/health/armor/dead/weapon `gunindex`, full entity-delta consumption for message sync), returning the same 6-tuple shape as `mvd.py`. |
| `vert.py` | In-play movement verticality (`floor_change_per_1000`, `airborne` share, configurable `win=0.6` with float-boundary precision for 10 Hz `.mvd2`) from parsed `.mvd` / `.mvd2` demos. |
| `traffic.py` | Alive player-time occupancy, complete play windows, bounded floor projection and per-demo/pooled rank comparison with topology traffic (auto-dispatches QW `.mvd` and Q2 `.mvd2`/`.mvd2.gz`). |
| `ca_run.py`, `ctf_run.py` | Reference Clan Arena and CTF match analysis scripts (written around KTX demo naming; meant to be adapted per group). |

## Tests

Unit and regression tests live in `tests/` using Python's stdlib `unittest`:

- `tests/test_mechanics.py` -- symmetric aligned gate/recess fixtures (including sealed arch
  corners & full-depth inner bevel spandrels), `tele_recess` enclosure, `tele_gate` backing-wall
  (incl. arch crown), room-side outer frame/threshold-mat clearance & `height=80` checks, `jumppad()` u/s scaling & destination auto-solver, `push_volume()` API/angles/speed/symmetry/Q1+Q2, push-shaft/chain/wind-tunnel/wall-slide simulation, `push_meta` & non-SP `PUSH_ONCE`/`NOT_DEATHMATCH` filtering,
  runtime plat/door/button/secret_door/gate entities (including multi-switch `door(..., button=[...])`, `func_button` full-footprint solid non-sky backing, touch-button blind-pocket exemptions in `check.py` & `numba`-gated `vprofile.py`, mover `side_tex` / `EDGE_TEX` / `TEXTURES` block defaults, `bk_door`, `center` / `MOVER_TEX_CENTER`, viewer-right `-x`/`+y` UV orientation, Valve 220 `fit`, & `world_u`) and target wiring, `tele_pair()` two-way slipgate fixtures, `tele_pit()` flush/recessed pads (incl. recessed trigger depth & `inset=`), shared `tele_dest()` destinations, Q1 elevated `drop_in=True` exits (clearance, parabolic airborne arc + runway, fall-damage, loop/spawn checks), teleporter exit runway/ledge-drop, destination-vs-trigger loop, item-vs-teleporter pad/frame/destination overlap & source
  clearance diagnostics, spawn-vs-mover / `trigger_hurt` / `trigger_push` / Q2 `dmspot` checks (incl. `--mode sp` lift-start exemptions) & `pick_spawns*.py` mover/`trigger_hurt`/`trigger_push`/runway exclusion, and explicit runtime collision inventory.
- `tests/test_rj_plat.py` -- `numba`-gated synthetic BSP29 tests for `func_plat` lift-climb edges
  (explicit `height`, implicit `size_z - 8`, `speed` cost scaling, blocked-shaft rejection),
  `--rj` hull-1 ceiling-checked rocket-jump routing and configurable time/health costs,
  high-ground counterability classifications, `vprofile.py` MP spawn-vs-mover/`trigger_hurt` obstruction checks, and `itemprofile.py` walk-time, major-resource
  transit/sound-range, and `--rj` shortcut deltas & CLI (`via RJ stance`).
- `tests/test_primitives.py` -- non-box architectural primitives (`sloped_ceil`, `gable_ceil`,
  `barrel_vault`, pendant lamp placement, `arch_door`, `truss`, `buttress`, `curved_wall`,
  `rotunda`, `cylinder` continuous Valve 220 UV wrap, `diag_ramp` with `apron=` & `tex=`), v4.1
  collision policy, grouped prism separation, `diag_ramp` head/foot continuity & bridge apron
  U-phase, gable/sloped wall course alignment, opt-in wall-grammar presets (`banded`, `ashlar`,
  `ribbed`, `courtyard`, `fortress`), `point_light()` / per-light `_color` overrides, `ambient()` Q1 `ambient_*` soundscapes, direct `lamp()` floating/sky warnings, `_lamp_spot()` wall clearance & wall-adjacent cornice continuity, `TEAM_PAIR` symmetric theme propagation, 8-zone `zone()` allocation & CTF team-color preservation, centralized `TEXTURES` block `_b1 -> _b2` replacement, stacked `stairs(..., base=None)` warnings, `ZONE_FLOOR` first-carve trap warnings & `carve(..., primary=True)`, `FLOOR_MINLIGHT` skin coverage on floor cells under `'diag'`
  stand-ins (prisms, `cylinder`, `chamfer`, floor-reaching `buttress`), off-grid floor/ceiling
  inlays (brush splitting, sky exclusion, whole own-corner preservation), blockout liquid
  texture prefixes (`*water_bk`/`*lava_bk`), and full `template/`
  demo validation across `SYM='none'|'rotate'|'mirror'`.
- `tests/test_clip.py` -- `clip()` movement-smoothing primitive (box shims, CCW convex bevel prisms, axial ramps with `z_base`), off-grid `stairs(..., run=24)` step brushes & lateral wall continuity, and `stairs(..., clip=True)` across `SYM='none'|'rotate'|'mirror'` in Q1 (`worldspawn` `clip`, zero `texcheck` findings, `collide_cmp` player-solid / hull-0 empty) and Q2 (`PLAYERCLIP|DETAIL` + `NODRAW`, custom `TEXSET` without `bk_clip.wal_json`), `check.py` `PLAYER_AIR` reachability / sightline pass-through / blind-pocket sealing / 4u flush shim tolerance / `check_mechanics()` player-hull vs. visual backing & shootable-button separation / carved-away stair & floating `CLIP` floor detection, and `numba`-gated Q1/Q2 `vprofile.py` `CLIP`/`PLAYERCLIP` floating-floor & `MASK_SHOT` / `MASK_SOLID` checks.
- `tests/test_texcheck.py` -- Q1 & Q2 texture transforms (incl. Q2 Valve 220/QuakeEd 3 trailing ints & `.wal_json`), course/seam/portal phase (incl. anti-parallel back-to-back face exclusion, bottom-anchored 16u/24u/32u `rail` walls, & Q2 `SURF_WARP` portals), `func_plat`, opt-in `--panel-texture` & auto-discovered `inlay()` (`--json`, `seamless=True`, UV origin alignment & split-fragment joining) fractional panel tiling (`panel-tile-fraction`), leftover blockout texture detection (`leftover-blockout`), uncontained vertical liquid faces (`uncontained-liquid`), Q1 WAD / Q2 PNG source parsing (incl. damaged/corrupt PNG `ValueError`/`SyntaxError`/`IndexError`/`DecompressionBombError` handling), `makewad.py` Pillow 14 deprecation silence, sky overlap & vertical sky drop-curtains (Q1 `sky*` / Q2 `SURF_SKY`), Q2 local custom skybox 12-edge continuity (`skybox-seam`, `.tga`/`.png`/`.pcx`, partial/corrupt faces, `--skybox-tolerance`), dark compiled floors on BSP29/BSP2/BSP2rmq (`.lit`) and `IBSP:38`/`QBSP:38` (in-BSP RGB lightmaps & Q2 `MASK_PLAYERSOLID` / `PLAYERCLIP` ramp standability), CLI contracts, and template anchor consistency.
- `tests/test_render.py` -- synthetic BSP29/.lit and BSP38 (`IBSP:38`/`QBSP:38`) RGB lightmap & PNG texture parsing (incl. damaged/corrupt PNG `ValueError`/`SyntaxError`/`IndexError`/`DecompressionBombError` fallbacks), decoded luxel colour assertions, up to 4 light styles, Q1 dual-layer `256x128` `sky*` index-0 compositing, `SURF_SKY`/`SURF_NODRAW`/`SURF_WARP` handling, Q2 `env/<SKY>*` cubemap skybox projection (all 6 faces, cube-edge/corner continuity, `--texdir`/`Q2_PATH`/relative `maps/` lookup, stock/partial/corrupt fallbacks), ezQuake and `--preset q2pro` response, liquid UVs, fullbrights, Q1/Q2 camera solidity/near-plane checks, lightmap contrast / floor-shadow diagnostics & `render_refs.json` classic-envelope parity, and Q1/Q2 before/after sheets.
- `tests/test_checks.py` -- `check.py` (prism separation incl. `curved_stairs()`/`kind='stair'` curved/half-turn/sunk/flush-rail-bridge/`fill()`-gap parity, angled-prism `32x32` `16-unit slots`, item-vs-prism footprint clearance,
  blind pockets, floating structural solids incl. slabs & floating/open-sky lamps, truss/buttress backing, synthetic steep buttress stand-in top filtering & slide/jump/swim/race/push parity, `arch_door` trim protrusion,
  `panel()` decal clipping & solid wall backing (`freestanding=True`), vertical sky drop-curtains,
  cross-team symmetry theme leaks, leftover blockout texture (`bk_*` / `*_bk`) warnings, thin teleporter trigger max-overlap fallback, deceptive sub-hull vertical openings, blocked stairs & axial ramps, liquid handling, uncontained vertical liquid faces (`UNCONTAINED LIQUIDS:`, `open_sides`/`waterfall`) & misnamed lava/slime
  warnings, `pick_spawns*.py` dry-floor filtering, `exec()` globals compatibility,
  docstring coverage), `gallery/profiles/large_refs.json`, `gallery/profiles/q2_refs.json`, and `gallery/profiles/q2_ctf_refs.json` invariants, CLI `allow_abbrev=False` & `--png`/`--png-dir` contracts, and `numba`-gated
  `vprofile.py` checks (synthetic clipnode passage width, deceptive sub-hull vertical openings incl. 2D rotated/wide ramp taper exemption, real-hull blind pockets, water swim-out
  edges, deep horizontal drop-offs, hazard-floor solid-slab drop/gap blocking, steep-slope `normal.z < 0.7` filtering / downhill slides / low steep-ledge jumps / flooded V-channels / dry V-ditches, vertical `trigger_push` shaft step-offs / multi-brush chains / wall-drop landings / wind tunnels, blocked-stair, axial-ramp & `diag_ramp` continuity checks, compiled-BSP item
  hull-1/hull-0 clearance, slab drop-through & corner-origin accuracy, batch overlook kernel &
  `check_only` parity, advisory shape `footprint_fill`/`headroom_*` diagnostics, `--targets --ref duel|large|q2duel|q2dm|auto`).
- `tests/test_combatprofile.py` -- `gallery/profiles/combat_refs.json` schema, classic-only
  invariant, and `REFERENCE_*` min..max parity, plus `numba`-gated `combatprofile.py` checks
  (shared `vprofile.build_floor_graph()` parity + teleporters/push pads, exact hull-0 raycasting +
  `func_wall` blocking, 3D diagonal & cross-elevation sightlines, `--max-sightline` cap reporting,
  `--overlook-dz`, sampled-representative bucketing, overlook asymmetry kill box vs. perch,
  regional overlooker disengage & unoverlooked shelter, floor slicing, diff noise floors &
  added/removed floor overlays, JSON/PNG CLI outputs).
- `tests/test_trafficprofile.py` -- tied shortest-path multiplicity, directed missing demand,
  log-count overflow, mode families/base exits, connected floor regions, source-safe JSON/PNG
  diffs, no-demand coverage, and synthetic MVD windows/occupancy/correlation/CLI behavior.
- `tests/test_duelprofile.py` -- `gallery/profiles/duel_refs.json` & `gallery/profiles/q2_duel_refs.json`
  schemas, 5-classic + `dm4` negative-control invariant, Q2 11-map reference band parity,
  `pick_spawns.py --mode duel` (QW & Q2 `300 u/s`, `1,080u` respawn sound, `BA`/`CA`/`JA`/`MH` items, `66u` headroom, `64x64` `dmspot` clearance), `pick_spawns_sym.py` Q2 checks, `routes.py` Q2 `300 u/s` / `650 u/s` grapple timings, and JSON/CLI
  behavior, plus `numba`-gated synthetic BSP29 and Q2 `IBSP:38`/`QBSP:38` `duelprofile.py` checks
  (DM vs `info_player_start` counting, `1,000u` QW / `1,080u` Q2 respawn sound & LOS vulnerability,
  `300 u/s` Q2 walk recovery, `BA`/`CA`/`JA`/`MH` & Q2 weapon mapping, Q2 `--rj` vs `--no-rj`,
  sheltered vs. overlooked comeback loops, `game: q2` CLI header, missing-refs fallback, and
  JSON/PNG CLI outputs).
- `tests/test_ctfprofile.py` -- `gallery/profiles/ctf_refs.json` (QW classics) & `gallery/profiles/q2_ctf_refs.json` (`q2ctf1`–`q2ctf5`) schema invariants (incl. advisory shape `footprint_fill`/`headroom_*` fields),
  plus `numba`-gated `ctfprofile.py` checks (single open center vs. walled side tunnels, off-route
  vantage-grid chokes and route-1 pre-filtering, geodesic U-shape progress, flag exits, QW & Q2 walk-time
  swim/tele graphs, `func_wall` hull-0 LOS, QW hook-edge & anchor-range kernels, Q2 grapple non-sky /
  `64u`-hang / flight+pull cost & `IBSP:38`/`QBSP:38` end-to-end tech/lane/choke/shape/PNG coverage, CLI batch/fast-skip
  handling, report formatting, and end-to-end synthetic BSP `ctf_profile()` + `draw()`).
- `tests/test_collide_cmp.py` -- `collide_cmp.py` (Q1 7x11 entity x texture matrix & Q2 8x18 live-calibrated entity x contents/flags matrix, `.wal_json` precedence, hull-0/player-hull & Q2 CLI scenarios, Q2 runtime mover/mechanics inventory, ROI merging/overlap masking against brute force, `.map` parser comment/brushDef/quoting hardening, and clean `.bsp` / binary input rejection).
- `tests/test_race.py` -- `template/` race primitives (`race_route` quote/newline validation & sanitization, `reset_zone`, `RACE_ROUTE_FORMAT` `'bsp'|'route'|'both'` & stale `.route` warning, in-BSP `race_route_start`/`race_route_marker` emission without `race_route_start_pitch`), `check.py --mode race` (clustered spawns, clear-pit `--race-max-gap` momentum gaps, directed start->checkpoint->finish reachability, zero-cost teleporter hops, exclusive teleporter exits, lava/slime & elevated resets, first-trigger precedence on gap jumps/drops/overhanging portals/curtain resets/ceiling triggers, relaxed one-way drops vs. unprotected pit traps, blind-pocket POI exclusion, QuakeWorld `±4096` network-coord warning), synthetic BSP29 / BSP2 / BSP2rmq parsing in `vprofile.py`, `render.py`, and `texcheck.py`, and `numba`-gated `vprofile.py --check --mode race` tests (BSP entity & `.route` file loading, directed traps, momentum gaps, exclusive exits & first-trigger precedence across gap jumps/drops/`--rj` arcs, single/multi-brush overhanging portals, and blind-pocket POIs).
- `tests/test_sp_primitives.py` -- `template/` Quake 1 single-player entities and generator primitives (`WORLDTYPE` 0/1/2, explicit `player_start()` & `coop_spawn()`, `monster()` hull-1/hull-2 catalog + `ambush` + zombie `crucified` guard + skill spawnflags `256`/`512`/`1024`/`2048` & `skills=`, `key()` & `item()` `item_key1`/`item_key2`/`item_sigil` `z + 32` origins + 6-tuple `itemcheck.py` compatibility + `ITEM_META`, locked `door()` flags `16`/`8`, `not_dm`, & generic wiring/flags, standalone `button()`, `plat()`/`teleporter()` targetname wiring, `secret_door()` two-stage deltas & mirror symmetry, 7 trigger primitives `trigger_once`/`trigger_multiple`/`trigger_relay`/`trigger_counter`/`trigger_secret`/`trigger_hurt`/`trigger_changelevel`, `plan.py` SP rendering, and `wiring_warnings()`).
- `tests/test_sp_verification.py` -- `check.py --mode sp`, `numba`-gated `vprofile.py --check --mode sp` (synthetic BSP29 with real hull-2 `64x64x88` clipnodes), and `collide_cmp.py` expanded SP runtime inventory: directed start->`trigger_changelevel` progression, intentional one-way drops vs. dead pits, elevated / low-gravity / water-drop SP spawn & `info_teleport_destination` drops (`--gravity`, `e1m8` default `100`, gravity-scaled jump height / ceiling-clipped arcs / gap reach), lethal vs. non-lethal `trigger_hurt` hazards (`killtarget`, skill flags, `±2u` vertical touch margin), lock-and-key / targeted door / targeted `func_plat` / `trigger_counter` / per-skill / pre-key-drop softlocks (including horizontal run-off drop trajectories through mid-air non-exit triggers with landing-floor exit-reachability validation), locked-door & key bypass detection (`--allow-lock-bypass` / per-door `allow_bypass=True`) & `func_plat` wall/closed-door boundary checks, bounded event-order / state search for multi-key wrong-order & one-key-per-color pickup stranding and one-way bridge return-trip stranding (`killtarget` and `wait < 0` `target`, unified `320 u/s` delay + door-motion timing for delayed/gated bridges, below-floor rising lifts, slow-retracting bridges & `func_door` ferries, plus best-effort `avoidable bridge removal` notes), hybrid SP+DM `deathmatch > 0` item-overlap & `NOT_DEATHMATCH (2048)` key/sigil/key-door checks, per-skill SP monster HP vs. non-secret ammo budget audit (`sp_budget`), hull-1/hull-2 monster clearance + liquids + crucified zombie wall-backing checks + same-skill overlaps (permitting disjoint-skill item/monster swaps on pure SP maps), secret-alcove blind-pocket exemptions (`trigger_secret` & `func_door_secret`), standalone BSP wiring lint, and `_helpers` JSON parity / `bounds='auto'` fallback.
- `tests/test_episode.py` -- hub & episode primitives (`player_start2`, `sigil`, `trigger_setskill`, `episode_gate`, `boss_gate`, optional `WAD` override), `check.py --mode sp` & `numba`-gated `vprofile.py --check --mode sp` hub checks, `episode.py init` scaffolding (incl. fallback hub DM spawns), `episode.py check` chain/hub/sigil/hub DM spawn coverage/per-skill ammo budget/pistol-start validation across JSON and synthetic BSP29/BSP2/BSP2rmq, and `episode.py package` (`-game <mod>/maps/` and Quake 1 `PACK` `pak0.pak` round-trip & path guards).
- `tests/test_games.py` -- `qmap/games.py` QW and Q2 physics, bounding boxes, weapon numbers,
  all 33 placeable Q2 multiplayer items and respawn timers, spawn/teleporter/push entity tables, centered
  Q2 item writing/analysis with no `CORNER` shift, Q1 `H15`/`H25`/`MH` health & `flags=1` big ammo crate emission/plan labels (`r10`/`c12`/`n50`/`s40`) + `itemprofile` report splits, analyzer constant parity (`vprofile`, `check`,
  `combatprofile`, `itemprofile`), stdlib-only isolation, and `qmap/ITEMS.md` Q2 respawn table.
- `tests/test_q2_build.py` -- `template/q2smoke/` fixture integrity (valid Q2 worldspawn/spawn/item
  entities, `.wal_json` sidecars, deterministic procedural PNGs, pure `MIST` brush, 128x32
  non-square PNG), stubbed `template/build.sh` plumbing (`GAME=q2`, `ERICW_Q2`/`ERICW`
  selection, `-q2bsp`/`-path`/`-nodefaultpaths`, `0..1` `-minlight` validation, `VPROFILE_REF`/`REF` resolution, Q2 `PLAYERCLIP` / `bk_clip` warning filtering, `PAK=0` opt-out, clear Q2 skip
  messages, and unchanged Q1 defaults), and `qmap/pak.py` + `build.sh` `.pak` packaging regression tests (`read_pak()` validation of `maps/<NAME>.bsp`, per-map `TEXSET` PNGs via `_core.py`/`None`/env/BSP38, optional local `env/<SKY>*` skyboxes, `.wal_json` exclusion, byte-for-byte determinism, duplicate rejection, and 55-byte `name[56]` limit enforcement).
- `tests/test_q2tex.py` -- `qmap/q2tex.py` presets, `.wal_json` schema/validation, `textures/`-relative
  `.map` naming, sidecar `"animation"` chains (rejecting Q1 `+0..+9` prefixes), `save_q2_skybox()`
  12-edge `st_to_vec` continuity & validation guards, unquantized 24-bit
  RGB PNG output across `texgen_blockout.py` and `qmap/texgen*.py` in Q2 mode without touching
  `quake_palette.lmp`/`fsq.py`/`makewad.py`, `template/_core.py` Q2 texture mapping, and
  `AGENTS.md` zero-id-assets Q2 documentation.
- `tests/test_q2_writer_check.py` -- `qmap/q2tex.py` `face_override_ints()` sidecar preservation,
  Q2 `.map` writer (`template/_core.py`, `_items.py`, `_out.py`: Valve 220 faces omitting default
  trailing ints, `MIST|DETAIL` decorative brushes replacing `func_*illusionary`, Q2 worldspawn/
  lights/`func_group` `_minlight`/movers/`misc_teleporter`/`trigger_push`/`info_player_start`/
  `info_player_intermission`/`target_speaker` (`ambient()`)/centered items across all `SYM` modes, unchanged Q1 output), and
  `qmap/check.py` Q2 items/labels, spawns, teleporters (`tele_pair`/`tele_pit`/`tele_dest` & `drop_in=True` rejection, pad/loop checks), liquids, reachability, and trap checks.
- `tests/test_bsp.py` -- synthetic in-memory `IBSP:38`, `QBSP:38`, `BSP29`, `BSP2`, and `BSP2-RMQ`
  parsing (record sizes, lump counts, known values, 4-byte vs 8-byte edges, signed `brushsides`
  `texinfo`), flat C-contiguous Numba-ready `Q2CollisionArrays`/`Q1CollisionArrays`, descriptive
  file+version errors without bare `AssertionError`, and BSP loaders rejecting unsupported
  versions cleanly.
- `tests/test_trace.py` -- `numba`-gated synthetic `IBSP:38`/`QBSP:38` and `BSP29`/`BSP2` collision
  worlds (flat floor, 18-unit step, 24-unit ledge, 48-unit low ceiling blocking standing vs allowing
  ducked, 32-unit vs 34-unit doorway, water point contents and masks, Q2 area portals open/closed,
  `MIST|DETAIL`/`PLAYERCLIP`/`SURF_SKY`/bevel `texinfo=-1`, 45-degree sloped ramp, `normal.z < 0.7` (`FLOOR_NORMAL_Z`) steep-slope floor filtering & outward normals via `q1/q2_scan_floors_with_normals`, `func_wall`
  submodel origins, and `scan_floors` parity) verified against hand-computed trace values and Q1/Q2
  agreement.
- `tests/test_profilers_q2.py` -- `numba`-gated synthetic `IBSP:38`/`QBSP:38` regression tests for Q2 `itemprofile.py`, `combatprofile.py`, and `trafficprofile.py` (single and `--diff` JSON/PNG runs, `game: q2` headers, `RL`/`RG`/`BA`/`MH` matrices, Q2 `--rj`, spatial item `--diff` matching & unresolved-stance diffs, `CONTENTS_WINDOW` sightline vs. touch-stance behavior, Q2 railgun cover model & CLI overrides, `func_wall` LOS, `OpenRA2`/`OpenTDM`/`OpenFFA`/`CTF`/`auto` mode families + `ra2`/`ca` Q2 aliasing, Q1 rejection, multi-arena `--arena N` scoping/validation, keyless-vs-`arena 1` `--diff` parity, and cross-game diff rejection).
- `tests/test_q2modes.py` -- `qmap/q2modes.py` mode profile table & `GUIDE.md` Q2 mode-table parity,
  stdlib OpenTDM/OpenFFA/RA2/Instagib/Freeze Tag entity validation, `template/` `ra2_arena()` &
  `spawn(..., arena=)` emission + `check.py` RA2 validation, `contact.py` Q2 generator JSON &
  `numba`-gated Q2 BSP38 (single-arena and multi-arena RA2) spawn-spread proxy, and `numba`-gated
  `q2modes.py` BSP38 checks (OpenTDM/OpenFFA, RA2 multi-arena & single-arena fallback, Instagib
  cross-arena rail sightlines, and Freeze Tag unthawable perch / single-file thaw-spot & non-sky
  `1000u` grapple-route checks).
- `tests/test_q2_examples.py` -- regression tests verifying the three Quake 2 example
  maps (`examples/q2_duel_turbine`, `examples/q2_ffa_silo`, `examples/q2_ctf_conduit`) run their
  procedural `texgen_*.py`, rebuild byte-identical `.map` files matching `profile.json`
  SHA-256/MD5, pass `check.py --game q2` cleanly, maintain unique per-map `TEXSET` and clean
  directories with gallery renders, and stay documented in `GUIDE.md` Section 14,
  `gallery/GALLERY.md`, `README.md`, and `AGENTS.md`.
- `tests/test_numba_cache.py` -- `numba`-gated subprocess & structural regression tests for
  `qmap/numba_cache.py`: automatic invalidation of direct, transitive intra-module, aliased,
  `parallel=True`, and 3-hop cross-module `@njit(cache=True)` callers (including stdlib-shadowing
  module names like `trace.py`, preserved-mtime edits/reverts, both in-tree `__pycache__` and
  `NUMBA_CACHE_DIR`, and script-vs-import cache sharing) without manual `__pycache__` clearing,
  warm-run cache-hit verification, preservation of unrelated sibling caches, defensive fallback when
  cache internals are absent, CLI -> `tests/run_parallel.py` `spawn` worker -> CLI shared-cache
  regression (intra-module and cross-module), stale `__main__` / poisoned `__mp_main__` `.nbc`
  self-healing, uncanonicalized `__main__` save refusal, `canonicalize_main_module()` edge cases,
  and a repo-wide invariant asserting every `@njit(cache=True)` kernel in `qmap/` carries both its
  cross-module dependency stamp and ephemeral-`__main__` guard and every directly-runnable Numba
  script canonicalizes `__main__`.
- `tests/test_vprofile_q2.py` -- `numba`-gated synthetic `IBSP:38`/`QBSP:38` tests for
  `vprofile.py` Q2 mode: standing box, `games.Q2` step/standing heights, traps, half-grid narrow
  passages, blind pockets (with Q2 `ammo_*` POIs), centered `-15..15` pickup box `droptofloor`
  checks and unreachable items, `misc_teleporter` point triggers, `trigger_push` pad/shaft/vertical-step-off/chain/wind-tunnel edges,
  `func_plat` lift edges, `func_train` + `path_corner` timed edges, Q2 `--rj` (`games.Q2` rocket
  physics + `trace.py` ceiling checks), opt-in `--double-jump` (off in `--check`), water swim-out
  edges, deep horizontal drop-offs under overhanging lintels (plus blocked/over-wide/deep/lethal
  controls), hazard-floor solid-slab drop/gap blocking, Q2 `normal.z < 0.7` steep-slope floor filtering / slides / low steep-ledge jumps / flooded V-channels / dry low-ceiling steep notches, exact `MASK_SOLID` brush point probes in non-splitting `CONTENTS_WINDOW`-tagged leaves
  (`S0`, `_check_diag_ramps`, and `_check_items_solid_q2` `thin_floor`), MP spawn-vs-mover / `dmspot` / `trigger_hurt` obstruction checks (without applying `dmspot` to `info_player_team1/2`), advisory shape (`footprint_fill`/`headroom_*`), Q2 `--targets`
  (`--ref q2duel|q2dm|auto`), and `--mode race` / `--mode sp` refusal.
- `tests/test_mvd2.py` -- synthetic in-memory Q2PRO `.mvd2` / `.mvd2.gz` tests covering MVD versions 2009–2013 across legacy, `MVF_EXTLIMITS`-only (`2011`/`2012`), and full extended (`MVF_EXTLIMITS`/`MVF_EXTLIMITS_2`, 23-bit delta coords, varint64 stats, 3-byte `PPS_MOREBITS`/`PPS_FOG`, extended entity deltas) layouts, `mvd_serverdata` state reset and segment timing on map changes, `sv_mvd_nogun` `'unknown'` vs. `gunindex` weapon resolution, `demos/vert.py` 10 Hz boundary precision and `win=` parameter, and `numba`/`scipy`-gated Q2 BSP38 `demos/traffic.py` integration (OpenTDM match windows incl. timeout `PM_FREEZE`/resume/overtime/sudden-death/`vote abort`/cancel, skin-based teams, multi-map segment filtering, wrong-map rejection, and `--mode auto` refusal).
- `tests/test_cli_hygiene.py` -- `-h`/`--help` hygiene (zero exit, no stray files written to cwd)
  across 16 `qmap/`, `template/`, and `demos/` CLIs and missing-arg handling across 13 of them,
  `makewad.py` empty/missing-texture validation, `section.py` default orthogonal cuts, `--pad`
  variants, skipped-cut stderr warnings & empty-cut handling, and `iso.py` CLI validation.
- `tests/test_version.py` -- `VERSION` SemVer format, `CHANGES.md` heading alignment, absence of
  hardcoded version numbers or `qmap-toolkit` in doc titles and `template/` banners, and
  `README.md` local link/anchor validation.
- `tests/run_parallel.py` & `tests/test_run_parallel.py` -- stdlib-only method-level parallel
  `unittest` runner (`spawn` workers, grouping classes with custom `setUpClass`/`tearDownClass` or
  modules with `setUpModule`/`tearDownModule`, Numba cache warmup, and per-worker thread caps) and
  its self-contained sharding, merge, traceback, exit-code, and CLI regression tests.
- `tests/_helpers.py` -- shared lightweight template loader/builder helpers (cached compiled
  template code objects, in-memory JSON builder with optional tight grid bounds, and
  `collide_cmp`-only `.map` helpers decoupled from `texcheck`/`render`/`PIL`).

Keep all tests self-contained: no `ericw-tools`/`qbsp` binaries, no external `.bsp` or `.mvd`
files, and no network access. Build synthetic grids (`MiniGrid`), synthetic `.map` inputs, or
synthetic clipnode trees in memory / temporary directories, and add regression tests whenever
changing logic in `qmap/` or doc/versioning invariants.
