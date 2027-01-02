# Texture alignment and visual lint

`texcheck.py` audits QuakeEd/Valve 220 `.map` source and compiled BSP29/BSP2/BSP2rmq/BSP38
(`IBSP:38`, `QBSP:38`) files across Quake 1 and Quake 2.
It prints actionable face identifiers, textures, coordinates, and coverage;
`--report` writes every finding and sampled dark-cell coordinate as JSON.
Requires Python 3, NumPy, and Pillow (no `numba` required): the shared BSP/lightmap reader imports
the renderer's image dependency even though this tool does not create images.
A NumPy-only installation is not currently supported.

```bash
python3 qmap/texcheck.py map_b4.map --report texture_lint.json
python3 qmap/texcheck.py map_b4.map --bsp builds/map_b4.bsp --strict
python3 qmap/texcheck.py builds/map_b4.bsp --map source/map_b4.map
python3 qmap/texcheck.py map_b4.map --wad textures/stone.wad --wad textures/signs.wad
python3 qmap/texcheck.py map_b4.bsp --wall-texture '*stone*' --wall-texture '*wall*'
python3 qmap/texcheck.py map_b4.bsp --seamless-texture '*metal*' --seamless-texture '*trim*'
python3 qmap/texcheck.py map_b4.bsp --wall-dark-threshold 6 --strict
python3 qmap/texcheck.py q2map_b1.map --bsp q2map_b1.bsp --path . --strict
TEXCHECK=1 bash template/build.sh
TEXCHECK=1 TEXCHECK_FLAGS="--seamless-texture *bronze* --wall-dark-threshold 6 --strict" bash template/build.sh
TEXCHECK=1 GAME=q2 bash template/build.sh
```

The matching `.map`/`.bsp` beside the input is discovered automatically. Explicit
`--map`/`--bsp` paths must exist. Use matching artifacts from the same build: BSP
files do not contain a source hash, so the checker cannot prove that they match.
When a BSP is available, alignment uses its compiled faces; source remains
necessary for WAD references and original brush entity classification.

Exit codes are **0** for completed advisory checks, **1** for non-ignored
findings with `--strict`, and **2** for input errors or a sampling-budget refusal.
Missing coverage is printed as `NOT CHECKED` and recorded in JSON; exit 0 alone
does not establish that every check ran. The optional build integration (`TEXCHECK=1`) runs
advisory checks after compilation and writes `<map>.texcheck.json`, preserving
the existing build/check exit-code conventions. Pass extra CLI flags (such as
`--seamless-texture GLOB`, `--wall-dark-threshold N`, `--panel-texture GLOB`,
`--ignore CODE`, or `--strict`) through `TEXCHECK_FLAGS` in both Q1 and Q2 builds;
`TEXCHECK_FLAGS` is split using shell quoting rules without pathname expansion so
wildcard globs like `*bronze*` or `'*bronze*'` are forwarded literally. With `--strict`,
any non-ignored finding makes `build.sh` exit 1; on Q2 this happens before packaging
(after removing any previous `.pak`), so no `<map>.pak` is written.

## Checks

| Code | What it detects |
| --- | --- |
| `wall-course` | Adjoining vertical faces of the same texture whose V coordinates disagree modulo texture height, including corners and walls separated by a narrow band. |
| `wall-u-phase` | U coordinate disagreement modulo texture width along a coplanar seam or across a narrow band. |
| `corner-u-phase` | Opt-in U phase comparison across independent non-coplanar projections (`--corner-u`). |
| `portal-alignment` | A 64-unit-wide Q1 `*` or Q2 `SURF_WARP` portal whose projected world-U center is not 32 modulo 64. |
| `panel-tile-fraction` | A `func_plat` top face, auto-discovered `inlay()` floor/ceiling surface or vertical `panel()` decal from companion `<NAME>.json` (`inlays`/`decals`, checking integer tile span, `(0, 0) mod (w, h)` UV origin alignment, and `panel()` `tex_px` vs actual texture width; opt out plain repeating inlays or vertical panels with `inlay(..., seamless=True)` or `panel(..., seamless=True)`), or opt-in `--panel-texture GLOB` surface (horizontal, vertical, or angled; non-horizontal glob matches skip thin `<= 16u` slab/lift rim faces) whose projected UV span is not an integer multiple of its texture period. |
| `leftover-blockout` | A leftover `bk_*`, `*bk_tele`, `sky_bk`, `*water_bk`, `*lava_bk`, or `*slime_bk` blockout texture mixed into a map that also uses custom non-blockout textures (tool textures `clip`/`trigger`/`skip`/`hint`/`bk_clip` and pure blockout maps are never flagged). |
| `missing-wad` | A Q1 source WAD reference that cannot be resolved. |
| `missing-texture` | Source texture absent from the supplied Q1 WAD set or Q2 `textures/` tree, or a compiled face without texture pixels/dimensions. |
| `illusionary-contents` | A `func_detail_illusionary` brush containing Q1 `*`/`sky*` faces or Q2 `WINDOW`/`PLAYERCLIP`/liquid contents that retain real collision or liquid contents. |
| `sky-overlap` | Positive-area overlap of an ordinary face with a same-facing sky polygon (`sky*` in Q1, `SURF_SKY` in Q2) within the decal clearance. |
| `sky-curtain` | Visible non-horizontal sky face (`sky*` in Q1, `SURF_SKY` in Q2) hanging below an adjacent room's ceiling (occluding taller indoor ceilings or structures behind it). |
| `uncontained-liquid` | Near-vertical (`\|nz\| < 0.25`) visible compiled BSP worldspawn liquid face (`*water`/`*lava`/`*slime` in Q1, skipping classic `*teleport`/`*portal` curtains; `CONTENTS_WATER\|LAVA\|SLIME` in Q2) bordering an empty air leaf on the outside (freestanding "aquarium wall"). Opt out intentional waterfalls via `liquid(..., open_sides=...)` / `waterfall=True` or `--ignore uncontained-liquid`. |
| `skybox-seam` | Q2 local custom skybox (`env/<SKY>{rt,bk,lf,ft,up,dn}.{tga,png,pcx,jpg}`) whose adjacent faces disagree across any of the 12 cube edges by a mean per-channel RGB difference above `--skybox-tolerance` (default `8`) under Q2's `st_to_vec` orientation. |
| `dark-floor` | Exactly black lightmap illumination at grid centers on standable upward-facing floor polygons. |
| `dark-wall` | Opt-in (`--wall-dark-threshold N`) substantial near-vertical solid-model wall face (`area >= 4096 u^2`, height `>= 48u`) whose 90th-percentile lightmap luminance is `<= N`. Regardless of flags, lit BSP audits always compute and print an advisory `wall_lighting` percentile/floor summary (`min`, `p05/10/25/50/90`, dark share at `<= 6`, and darkest large wall faces). |

### Courses and seams

Texture dimensions come from WAD miptex records or embedded BSP textures.
Offsets are compared modulo the actual dimensions: two phases of 32 and 160
are equivalent on a 128-high texture; neither must be zero. QuakeEd rotations,
negative/non-unit scales, and Valve 220 axes participate in the comparison.
Phase variation along the seam also warns, so a scale mismatch cannot hide by
matching only at periodic endpoints. JSON `phase_delta` is the signed modular
offset at the first comparison point; `phase_drift` is the unwrapped offset
range along the seam. A zero modular offset with nonzero drift still warns,
and the message names that variation. Comparisons use the same texture name,
case-insensitively; different material names are not assumed to share courses.

Shared edges are matched by line and overlapping segment, including split BSP
edges. Coplanar walls with overlapping horizontal extents are also compared
across a band up to `--band-gap 32` units high. Set `--band-gap 0` to restrict
these comparisons to touching surfaces. Disconnected walls are not compared
against a whole-map zero-offset rule.

The band-gap check is a geometric proximity heuristic, not a room/storey
classifier. Coplanar walls in separate storeys across a 16-32-unit slab can
therefore be compared when their material names match. Use `--band-gap 0` for
such maps if independent storey anchors are intentional; shared-edge checks
remain enabled, but separated decorative-band checks are then disabled.
Automatic storey separation is not implemented.

V courses are checked across corners by default. U phases on independent
non-coplanar projections are not directly comparable: ordinary QuakeEd walls
can project X on one wall and Y on the next without a design error. Use
`--corner-u` when the material is deliberately intended to match U at corners;
these findings have the separate `corner-u-phase` code. Restrict the material
set with repeatable `--wall-texture GLOB`, exclude plain/patternless wall
textures (such as flat metal or solid panels) with repeatable
`--seamless-texture GLOB`, or use `--ignore wall-u-phase` when
reviewing only horizontal courses. Both `--wall-texture` and
`--seamless-texture` match against the full texture name (and in Quake 2 also
against the leaf name after `/` when the glob contains no `/`). Ignored findings remain in the JSON report,
alongside `ignored_codes`; they do not trigger strict failure. Texture pixel
content is not analyzed for whether a pattern makes a seam noticeable.

Source-only exposure uses the face center and inset vertex probes against
solid brushes. It removes fully buried candidates, but does not replace qbsp
CSG/visibility. Prefer a compiled BSP when checking complex intersections.
Brush-primitives source is refused explicitly; compile it to BSP or convert
it to Valve 220. The QuakeEd axis convention follows ericw-tools' default old
axis selection; use the compiled BSP for maps built with different options.
Brush locations come from the collision parser's token walk, not a substring
search through comments or quoted properties. Empty brushes are skipped;
signed decimal and scientific plane coordinates are accepted.

### Portals and sky

By default, portal candidates are vertical `*` textures with `tele` or `portal`
in their names. Repeat `--portal-texture GLOB` to select other names. Connected
coplanar fragments with the same U axis are grouped before measuring width.
Only a projected 64-unit span is tested; larger multi-repeat liquid panels are
not assumed to contain one centered swirl.

The test uses `dot(world_position, U_axis)` and ignores texture translation,
matching ezQuake's turbulent world projection. Thus shifting the texture
cannot repair a misplaced portal. For an ordinary X-projected portal, the
condition is `(cx - 32) % 64 == 0`; rotated portals use their actual U axis.
See [rendering and liquid projection](RENDERING.md#liquid-surfaces-and-preview-limits)
and GUIDE Gotcha 25. Width and phase refer to the static unwarped projection.

### Panel and platform tiling

`panel-tile-fraction` is an advisory style lint (not a classic-calibrated pass/fail check —
classic/id maps such as `e1m1`/`e1m3`/`e2m2` frequently slice `func_plat` tops or use
multi-brush trim tops). It audits `func_plat` top faces, any `inlay()` floor/ceiling decals
declared in the companion `<NAME>.json` (`inlays`), and any vertical `panel()` wall decals
declared in `<NAME>.json` (`decals`, auto-discovered beside the `.map`/`.bsp` or passed via
`--json`, checking integer tile multiples, `(0, 0) mod (w, h)` UV origin alignment, and
whether `panel()`'s `tex_px` matches the actual texture width in the WAD or Q2 PNG) by default —
plus any additional surfaces (horizontal, vertical, or angled; non-horizontal `--panel-texture`
glob matches skip thin `<= 16u` edge faces such as lift-deck or medallion-slab rims, while
JSON-declared `decals` are audited at any size) matching repeatable
`--panel-texture GLOB` — catching bordered lift decks, medallions, or wall plaques sliced
mid-tile, cropped by a wrong `tex_px`, or shifted off-center (e.g. a `128×96` lift using a
`64×64` bordered deck at `2.0 × 1.5`, a `128×128` medallion placed on a `96×96` `inlay()`, or
a `96×96` wall `panel(..., tex_px=96)` cropping 32px off a `128×128` plaque). Plain worldspawn
floors/walls outside declared `inlay()`/`panel()` rects are not flagged unless selected via
`--panel-texture`. Fix by sizing the platform or `inlay()` rect to an integer multiple of the
texture size, passing the texture's true pixel width as `tex_px=` on `panel()`, passing
`fit=True` (with `tex_px`) on `plat()` for a clean single tile, passing `seamless=True` on
`inlay()` or `panel()` for plain repeating floor/ceiling/wall surfaces (persisted in `<NAME>.json`
via `inlays` / `decal_meta`), or ignoring intentionally
seamless/centered decks via `--ignore panel-tile-fraction`.

### Leftover blockout textures

`leftover-blockout` catches visual-pass oversights where a map has moved to custom textures but
still carries leftover blockout faces (`bk_*`, `*bk_tele`, `sky_bk`, `*water_bk`, `*lava_bk`, or
`*slime_bk` — for example, a `plat()`/`door()`/`button()`/`secret_door()`/`liquid()` call whose
`tex=` was omitted, or an un-updated `EDGE_TEX`). Pure blockout maps (zero non-tool custom
textures) and invisible compiler/clip tools (`clip`, `skip`, `hint`, `hintskip`, `origin`,
`trigger`, `bk_clip`, plus `trigger_*` brush entities) are never flagged. In source-only `.map`
audits, non-world brush entities (movers) are checked even on faces currently flush against a solid
jamb so forgotten `EDGE_TEX` skirts/rims are caught before compiling. Visual passes should rename
textures rather than repainting the `bk_*` names in place in the WAD, since repainted `bk_*` names
read as leftover blockout to both `check.py` and `texcheck.py`. Any single custom non-tool texture
activates the mixed-map check (so a blockout with one WIP real-texture panel will warn on remaining
defaults); suppress intentionally mixed WIP passes or repainted-`bk_*` WADs in `texcheck.py` with
`--ignore leftover-blockout` (`check.py` still prints its non-failing advisory warning on builds).

Sky overlap uses source polygons when available, so a decal that caused qbsp
to hide the underlying sky face can still be found. `--sky-gap 8` controls the
maximum distance between the projected polygons; edge-only contact is allowed.
Source polygons are clipped without expanding their borders, and invisible
trigger brush entities are excluded from overlap candidates.
The checker needs surviving sky geometry: if a generator replaced every trace
of a sky surface with another texture, compiled/source geometry alone cannot
recover that original intent. See GUIDE Gotchas 14 and 31.

`sky-curtain` checks visible non-horizontal `sky*` faces (using compiled BSP faces
when available, or source brush exposure otherwise) that sit below an adjacent
room's ceiling — for example, when a lower `sky=True` room borders a taller indoor
room or taller outdoor courtyard without a solid lintel wall between them. Legitimate
perimeter skybox walls sitting on top of solid parapets up to a courtyard sky ceiling
are allowed.

### WADs

Source `worldspawn` WAD lists are split on semicolons. Paths are resolved
relative to the source map, then the current directory, then by portable
basename beside the source map (including old Windows paths on Linux).
Repeatable `--wad` replaces that list; a same-stem WAD is used if no list exists.
The first matching texture in WAD order supplies its dimensions. Names are
case-insensitive. Compiler textures `clip`, `skip`, `hint`, `hintskip`, `origin`,
and `trigger` do not require a WAD entry. WAD2/WAD3 uncompressed miptex directories
are supported; malformed/compressed entries fail clearly.

A BSP-only audit can check embedded texture availability, but cannot recover
the source WAD paths or distinguish merged detail brush classes. These source
checks appear under missing coverage rather than silently passing.

### Dark floors

Samples use a world-aligned 16-unit XY grid by default (`--floor-step`). Only
ordinary upward-facing polygons with normal Z at least 0.7 are sampled.
On an otherwise lit BSP, omitted face lightmaps (`lightofs = -1` or no styles)
are treated as zero illumination: the compiler can omit completely black faces.
`TEX_SPECIAL` faces are excluded. The compiled Quake hull 1 tests whether a 32x32x56 player can stand at
that point against the world and static `func_wall` models, including clearance
above and support immediately below; slopes
include the hull's horizontal footprint. The test does not establish spawn
reachability or replace `vprofile.py --check`.

All stored light styles are combined at their normal intensity and luxels are
bilinearly sampled using the renderer's RGB `.lit` normalization. Display
gamma/contrast is not involved. Fullbright texture texels, liquids, sky, and
maps without lighting are excluded. The default threshold is exactly zero;
`--dark-threshold N` also diagnoses dim samples in the lightmap's 0..255 range.
Floor findings group the dark coordinates by face; JSON retains every cell.

Non-solid illusionary brush models are excluded from floor/support tests.
The checker samples compiled brush poses, not runtime door/platform movement,
dynamic lights, switches, or entity models. Grid centers can miss small dark
patches; lower `--floor-step` when investigating one. `--max-floor-cells`
defaults to 1,000,000 candidate cells and refuses oversized runs explicitly.

### Dark vertical walls

Because `FLOOR_MINLIGHT` protects walkable floors while leaving walls unboosted,
dark-floor checks alone can miss near-black vertical walls (such as outer walls of
a wide `r >= 256` `rotunda()` lit only from the center, which fall back to compiler
`-minlight`). On every lit compiled BSP (Q1 or Q2), `texcheck.py` audits exposed
near-vertical solid-model faces (`|normal.z| < 0.7`, excluding sky, warp/liquid,
hidden/special, and predominantly fullbright Q1 textures) on the same `0..255`
Rec.601 lightmap luminance scale as `dark-floor`:

- **Always-on advisory summary (`wall_lighting`)**: reports `min`, `p05`, `p10`,
  `p25`, `p50`, `p90`, `mean`, `dark_share` (fraction of luxels `<= 6`, catching
  both Q1 `-minlight 5` at `3.0` and Q2 `-minlight 0.04` at `5.0`), the count and
  wall-area share of substantial near-black vertical walls (`area >= 4096 u^2`,
  height `>= 48u`, lightmap `p90 <= 6`), and up to 5 darkest wall faces. When
  broadly under-lit walls are detected (`dark_area_share >= 5%`),
  CLI prints an `ADVISORY dark-wall:` line naming the worst faces without failing
  `--strict`.
- **Opt-in strict threshold (`--wall-dark-threshold N`)**: emit `dark-wall`
  findings into `findings` for every substantial vertical wall face with lightmap
  `p90 <= N` (0..255), which fails `--strict` unless suppressed with `--ignore dark-wall`.

## Quake 2 (BSP38)

`texcheck.py` supports Quake 2 `.map` files and compiled BSP38 (`IBSP:38` and `QBSP:38`) files.
Game mode defaults to `--game auto` (inferred from the companion BSP header when present, or from
Q2 extended face ints, Q2 `<set>/<name>` texture paths, or Q2-only classnames when `worldspawn` has
no `wad`); pass `--game q2` to force Q2 mode on minimal test maps.

- **Source `.map` faces and `.wal_json` sidecars:** Both Valve 220 and QuakeEd faces accept the
  three optional trailing Q2 integers (`contents flags value`). When omitted, `contents`, `flags`,
  and `value` are loaded from `<root>/textures/<tex>.wal_json` across `--path` (repeatable),
  `Q2_PATH`, the map's directory, and its parent directory (matching `template/build.sh`'s
  `Q2_SEARCH_PATH`). Explicit trailing ints override `.wal_json` even when `0 0 0`, matching
  `ericw-tools qbsp`.
- **BSP38 `texinfo` and texture periods:** BSP38 `texinfo` records supply projection axes, shifts,
  surface `flags`, `value`, and `texture_name[32]`. Because BSP38 does not embed miptex pixels,
  texture `(width, height)` periods are read from local `textures/<name>.png` files (with a
  `.wal_json` `width`/`height` fallback). WAD references are not used in Q2 mode; missing local
  PNGs are reported as `missing-texture` when a `textures/` root exists (hidden `SURF_NODRAW` /
  `SURF_HINT` / `SURF_SKIP` and `SURF_SKY` faces are exempt).
- **Courses, seams, portals, panels, and blockout lint:** Wall courses (`wall-course`), coplanar
  and corner U phases (`wall-u-phase`, `--corner-u`, `--seamless-texture`), `func_plat` / JSON
  `inlays` & `decals` / `--panel-texture` tiling (`panel-tile-fraction`), and `leftover-blockout`
  run identically to Q1 on visible non-warp, non-sky faces (matching both full `<set>/<name>`
  and leaf `<name>` when a glob has no `/`). Portal alignment (`portal-alignment`) matches vertical
  `SURF_WARP` faces whose leaf name contains `tele` or `portal` (or matches `--portal-texture`).
- **Sky overlap and sky curtains:** Both `sky-overlap` and `sky-curtain` identify sky surfaces by
  the Q2 `SURF_SKY` surface flag (`1 << 2`) rather than the Q1 `sky*` texture-name prefix, so any
  sky texture name works.
- **Custom skybox cube-edge seams (`skybox-seam`):** When `worldspawn`'s `"sky"` key resolves to
  local `env/<SKY>{rt,bk,lf,ft,up,dn}.{tga,png,pcx,jpg}` files under the Q2 search paths (`--path`,
  `Q2_PATH`, map/BSP dir, and parent dir), `texcheck.py` checks pixel continuity across all 12 cube
  edges under Quake 2's exact `gl1_warp.c` / `gl3_warp.c` `st_to_vec` + `skytexorder` + `t = 1 - t`
  orientation (`q2tex.Q2_SKY_EDGES`) and flags any edge whose mean per-channel RGB discontinuity exceeds
  `--skybox-tolerance` (default `8`; max discontinuity is also printed and recorded in JSON). Absent stock skyboxes (e.g. `unit1_`) are skipped quietly;
  partial or unreadable local skybox face sets report `missing-texture` while still auditing all
  remaining edges. Generate seamless procedural skyboxes with `q2tex.save_q2_skybox()`.
- **Dark floors without `.lit` or `numba`:** Standable upward-facing floor polygons (`normal.z >= 0.7`,
  excluding `SURF_SKY`, `SURF_WARP`, `SURF_TRANS33`, `SURF_TRANS66`, `SURF_NODRAW`, `SURF_HINT`,
  and `SURF_SKIP`) are tested against compiled BSP38 brushes (`MASK_PLAYERSOLID` = `SOLID | WINDOW |
  PLAYERCLIP` across world model `*0` and static `func_wall` models, with the same `<= 20u`
  clipped-stair `PLAYERCLIP` ramp fallback as Q1) using a pure-NumPy box-vs-brush test (no `numba`
  required). Luminance is bilinearly sampled directly from the in-BSP38 RGB lightmap lump via
  `render.build_q2_lightmap()` (no external `.lit` file, no Q1 palette fullbright exclusion).
- **`func_detail_illusionary` hazard (`illusionary-contents`):** In Q2, `ericw-tools qbsp` turns
  `SOLID` in `func_detail_illusionary` into `MIST`, while `WINDOW` (including `SOLID + TRANS33 /
  TRANS66 / ALPHATEST`), `PLAYERCLIP`, and liquids (`WATER`, `SLIME`, `LAVA`) remain active in
  compiled BSP38 brushes; `texcheck.py` flags those active contents on `func_detail_illusionary`.
- **Build integration:** `TEXCHECK=1 GAME=q2 bash template/build.sh` runs `texcheck.py` with
  `--bsp "$N.bsp" --path "$Q2_SEARCH_PATH" --report "$N.texcheck.json"` (plus `--json "$N.json"`
  when present and any extra options in `TEXCHECK_FLAGS`, forwarded without shell glob expansion).
  With `--strict` in `TEXCHECK_FLAGS`, any non-ignored finding makes `build.sh` exit 1 before
  packaging (after clearing any prior `<NAME>.pak`), so no `.pak` is written.

## Template course anchors

The default strip now starts at `floor + 144`, ending at `floor + 160`, which
is congruent to the lower wall's `floor + 32` modulo 128. Both the grid wall
writer and `band_role()` (used by prism/ramp details) share `wall_anchor(th)`.
Stone above and below strips therefore keeps the same room-floor course origin
even with explicit strip heights or a custom `WALL_PERIOD`. Strips can move
without resetting the wall pattern. A distinct room/sub-theme remains the way
to choose an independent floor/course origin.
