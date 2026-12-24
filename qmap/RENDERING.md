# BSP previews and camera comparisons

`render.py` loads Quake 1 (`BSP29`, `BSP2`, `BSP2rmq`) textures with companion
`<map>.lit` lighting and Quake 2 (`IBSP:38`, `QBSP:38`) in-BSP RGB lightmaps with
PNG textures automatically.
For Q1, QLIT version 1 files must contain exactly three RGB bytes for every sample in
the BSP lighting lump. A missing companion uses monochrome lighting; an invalid
or unreadable companion emits a warning and falls back to monochrome. An empty
BSP lighting lump skips companion loading. Use
`--no-lit` to check how a Q1 map reads without colored lighting. Standard Q1
dual-layer `sky*` textures (`2×H × H`, typically `256×128`) composite the left
foreground layer (palette index `0` transparent) over the right opaque background
layer using the unbrightened palette.

For Q2 BSP38, textures are loaded from PNGs next to the BSP (`textures/<name>.png`,
`../textures/<name>.png`, or `<name>.png`), in the output directory, or via `--texdir`
/ `Q2_PATH` (`.wal` and the Q2 palette are intentionally out of scope). Sky faces
(`SURF_SKY` in `texinfo`) draw unlit as sky: when `worldspawn`'s `"sky"` key resolves
to local `env/<SKY>{rt,bk,lf,ft,up,dn}.{tga,png,pcx,jpg,jpeg}` files along those search
paths, `render.py` / `views.py` project the 6-face cubemap using Quake 2's `st_to_vec` +
`skytexorder` + `t = 1 - t` orientation; otherwise they fall back cleanly to the 2D
`SURF_SKY` PNG (when present) or a blue sky gradient. `SURF_NODRAW`/`SURF_SKIP`/`SURF_HINT`
faces are hidden from both rendering and near-clip camera checks.

```bash
python3 qmap/render.py map_b4.bsp view.png -470 -40 -30 90 0 106.2602 \
  --width 640 --height 360 --gamma 0.5 --contrast 1.2
python3 template/views.py map_b4.bsp views.png --gamma 0.5 --contrast 1.2
python3 template/views.py map_b4.bsp comparison.png --before map_b3.bsp \
  --gamma 0.5 --contrast 1.2 --strict-cameras --report comparison.json
```

## Shared cameras and safe sheets

Edit `CAMS` in your map's copy of `views.py`, or pass `--cameras cameras.json`:

```json
[
  ["north wall", [-470, -40, -30], 90, 0],
  ["teleporter", [-960, 736, 14], 180, 30]
]
```

Positions are eye coordinates; yaw 0 faces +X, yaw 90 faces +Y, positive pitch
looks down. `--views 0 1` selects an ordered subset. Both builds are rendered
afresh with the same camera list, FOV, image size, gamma, contrast, and lighting
settings. Each row places the old build on the left and the new build on the
right; neither image is taken from an earlier sheet with potentially different
cameras. Each BSP independently loads its own `.lit` companion. `--previous`
looks for `_b(N-1).bsp` beside `_bN.bsp` and may appear before or after the
positional paths. Bare `--before` also infers the previous build when placed
after `bsp out`; before those paths its optional value consumes the next path.
Use `--before older.bsp` or `--before=older.bsp` when builds are in separate
directories. For Quake 2 maps, textures live in external PNGs rather than inside
the BSP, so `--previous` in a single folder shares the current PNGs and cannot
show texture changes; to compare texture updates, keep the older build in its
own folder with its `textures/` directory and pass `--before old_dir/map.bsp`
(without a shared `--texdir` override).

The renderer checks the eye against solid and sky hull-0 leaves, including visible
brush submodels, excluding invisible triggers. It also clips every visible
face against the whole eye-to-near-plane viewing volume, catching thin
obstructions that can fall between sampled rays. The default near plane is 2u,
matching ezQuake's `r_nearclip`; `--near` changes both clipping and the check.
Water contents are not solid. Checks use the compiled brush pose, not runtime
door/platform movement or entity rotations.

Warnings go to stderr with the build and camera. Unsafe tiles have a red border
and warning label; their brightness is excluded from the mean. `--strict-cameras`
exits with code 2 before saving the sheet if any selected camera is unsafe in
either build, reporting every unsafe build/camera pair in one run. Cameras are
never moved automatically. A safe camera can still
face a wall or give a poor composition; these checks establish clearance, not
whether a screenshot is useful. The optional JSON report records the exact
cameras, render settings, warnings, per-view mean brightness (`means`), full
per-view contrast/percentile diagnostics (`brightness`, `null` for unsafe
views), and per-build aggregates (`summary`).

## Brightness contrast and shadow-floor diagnostics

Mean brightness alone cannot tell a flat, uniformly lit room apart from a
high-contrast space with crisp pools and shadows. Both `render.py` and
`views.py` (`view_sheet.py`) compute surface luminance statistics on a single
consistent basis (visible non-sky hits) plus raw lightmap luminance (`0..255`
scale, independent of client `--gamma`/`--contrast` and dark texture detail):

- **Textured surface percentiles & dynamic range**: `mean`, `p05`, `p10`,
  `p50`, `p90`, `p95`, dynamic range `range_p90_p10` (`p90 - p10`),
  `contrast_ratio` (`(p90 + 1) / (p10 + 1)`), and `rel_range`
  (`(p90 - p10) / max(p50, 1)`) over non-sky hit pixels (`image_mean` records
  the whole-frame Rec.601 mean), plus `camera_mean_spread` across safe cameras
  on a sheet.
- **Lightmap contrast & visible floor shadows**: `render(..., return_meta=True)`
  records per-pixel interpolated lightmap luminance (`lightmap_lum`, fullbright
  pixels treated as `255`, liquids excluded from non-sky lightmap contrast),
  reporting `lm_mean`, `lm_p10/p50/p90`, `lm_range`, `lm_contrast_ratio`, and
  visible walkable-floor (`normal_z >= 0.7`, non-sky, non-liquid) metrics
  `floor_share`, `floor_p05/p10/p25/p50/p90`, `floor_lm_p05/p10/p25/p50/p90`,
  and `floor_lm_dark_share` (fraction of visible floor pixels with lightmap
  `< 4`). Measuring floor shadows on the lightmap avoids false alarms from
  dark grout lines or stone seams.
- **Classic-calibrated advisory flags** (calibrated strictly outside the 15-map
  classic QuakeWorld spawn-eye envelope in `gallery/profiles/render_refs.json`,
  105 safe views, 0/105 false positives; shown on tile captions, CLI stdout,
  and JSON `flags`):
  - `flat`: compressed lightmap spread (`lm_mean >= 20`, `lm_range < 30`, and
    `lm_contrast_ratio < 1.40`) — catches uniformly lit rooms even with busy
    wall textures.
  - `washed-out`: elevated lightmap shadow floor (`lm_p10 >= 150` and
    `lm_mean >= 180`).
  - `shadow-floor`: visible walkable floor (`floor_share >= 2%`) with
    unreadable near-black lightmap pockets (`floor_lm_p05 < 3` or
    `floor_lm_dark_share >= 6%`). Named `shadow-floor` to stay distinct from
    `texcheck.py`'s compiled-BSP `dark-floor` check (`lightmap <= 0`).
  - `crushed-shadows`: fallback when no walkable floor is in frame and
    `>= 25%` of visible non-sky pixels have lightmap `< 4` (or `lm_mean < 12`
    and `lm_p90 < 30`).
  - Standalone image-only `brightness_stats(image)` calls (without
    `lightmap_lum`) fall back to Rec.601 pixel thresholds.

### Recalibrating `render_refs.json`

`gallery/profiles/render_refs.json` summarizes the same 15 classic QuakeWorld
maps as `gallery/profiles/combat_refs.json`. Each map is sampled from every
safe `info_player_deathmatch` spawn at eye height `origin_z + 22`, facing the
spawn's `angle` (`pitch 0`), `105°` horizontal FOV, `320×180`, monochrome BSP
lighting (`use_lit=False`), `gamma=1`, `contrast=1`, `lightmode=1` (unsafe
spawn cameras skipped via `render.check_camera()`).

If a renderer or lightmap-scaling change shifts these metrics, regenerate
`gallery/profiles/render_refs.json` from a local directory containing the 15
classic `.bsp` files:

```bash
python3 - <<'EOF' /path/to/classic-bsps
import json, pathlib, re, struct, sys
import numpy as np
sys.path.insert(0, 'qmap')
import render

bsp_dir = pathlib.Path(sys.argv[1])
by_name = {p.stem.lower(): p for p in bsp_dir.iterdir()
           if p.is_file() and p.suffix.lower() == '.bsp'}
pools = [
    ('duel',  ['aerowalk', 'dapak12', 'naked3', 'naked4', 'ztndm3']),
    ('large', ['skull', 'bravado', 'spinev2', 'ultrav', 'schloss',
               'cmt4', 'dm3', 'e2m2tdm', 'cmt3', 'e1m2']),
]

def dm_spawns(bsp_path):
    raw = bsp_path.read_bytes()
    off, length = struct.unpack_from('<ii', raw, 4)
    ents = raw[off:off + length].decode('latin1')
    out = []
    for blk in re.findall(r'\{([^}]*)\}', ents):
        kv = dict(re.findall(r'"([^"]*)"\s*"([^"]*)"', blk))
        if kv.get('classname') == 'info_player_deathmatch' and 'origin' in kv:
            x, y, z = [float(v) for v in kv['origin'].split()]
            out.append(((x, y, z + 22.0), float(kv.get('angle', 0.0))))
    return out

rows = []
for pool, names in pools:
    for name in names:
        p = by_name[name]
        bsp = render.BSP(p, use_lit=False)
        views = []
        for eye, yaw in dm_spawns(p):
            if render.check_camera(bsp, eye, yaw, 0.0, 105.0, 320, 180):
                continue
            img, meta = render.render(bsp, eye, yaw, 0.0, 105.0, 320, 180,
                                      gamma=1.0, contrast=1.0, lightmode=1,
                                      camera_check='off', return_meta=True)
            views.append(render.brightness_stats(img, **meta))
        fl = [v for v in views
              if (v['floor_share'] or 0.0) >= render.RENDER_FLAG_THRESHOLDS['shadow_floor_share_min']]
        med = lambda k: round(float(np.median([v[k] for v in views])), 2)
        rows.append({
            'map': name, 'pool': pool,
            'cameras': len(views), 'floor_cameras': len(fl),
            'flagged_cameras': sum(1 for v in views if v['flags']),
            'metrics': {
                'mean_median': med('mean'),
                'p10_median': med('p10'),
                'p50_median': med('p50'),
                'p90_median': med('p90'),
                'range_p90_p10_median': med('range_p90_p10'),
                'contrast_ratio_median': med('contrast_ratio'),
                'lm_mean_median': med('lm_mean'),
                'lm_mean_max': round(max(v['lm_mean'] for v in views), 2),
                'lm_p10_median': med('lm_p10'),
                'lm_p10_max': round(max(v['lm_p10'] for v in views), 2),
                'lm_p50_median': med('lm_p50'),
                'lm_p90_median': med('lm_p90'),
                'lm_range_median': med('lm_range'),
                'lm_range_min': round(min(v['lm_range'] for v in views), 2),
                'lm_contrast_ratio_median': med('lm_contrast_ratio'),
                'lm_contrast_ratio_min': round(min(v['lm_contrast_ratio'] for v in views), 2),
                'lm_dark_share_max': round(max(v['lm_dark_share'] for v in views), 4),
                'floor_lm_p05_min': round(min(v['floor_lm_p05'] for v in fl), 2),
                'floor_lm_p05_median': round(float(np.median([v['floor_lm_p05'] for v in fl])), 2),
                'floor_lm_p10_min': round(min(v['floor_lm_p10'] for v in fl), 2),
                'floor_lm_p25_min': round(min(v['floor_lm_p25'] for v in fl), 2),
                'floor_lm_dark_share_max': round(max(v['floor_lm_dark_share'] for v in fl), 4),
            },
        })

pathlib.Path('gallery/profiles/render_refs.json').write_text(json.dumps(rows, indent=1) + '\n')
EOF
```

Then run `python3 -m unittest tests/test_render.py` — the parity test enforces
zero classic false positives and checks every `RENDER_FLAG_THRESHOLDS` gate
against the classic envelope. Note that `flat` has tight headroom on `skull`
(`lm_range_min = 30.16` vs `< 30.0`, with `lm_contrast_ratio_min = 1.21`
already below `< 1.40`), so re-check `skull` first if renderer sampling or
lightmap filtering changes.

## Client response and calibration

Defaults are `--gamma 1 --contrast 1 --lightmode 1 --modulate 1`, with `--preset`
auto-selecting `ezquake` for Q1 BSPs and `q2pro` (`--preset q2pro` / `q2`) for Q2 BSP38.
`--lightmode 1` and `2` match ezQuake's nonzero `gl_lightmode`; `0` selects its
alternate response. `--modulate` corresponds to `gl_modulate` (0.5 to 3).
Contrast is applied before the gamma exponent. `render()` returns an image with
those settings already applied; do not apply the old `**0.55` sheet curve again.
Existing map scripts that still apply that curve should migrate to this
template or remove their separate gamma step.

### Quake 2 (`--preset q2pro`)

The named `q2pro` preset (auto-selected on `IBSP:38`/`QBSP:38`, or explicit via
`--preset q2pro` / `--preset q2`) models [Q2PRO `601a8df`](https://github.com/q2pro/q2pro/tree/601a8df)
defaults (`gl_modulate 1`, `gl_modulate_world 1`, `gl_brightness 0`, `intensity 2`,
`vid_gamma 1`, `gl_znear 2`):

- Up to four stored light styles per face are summed at normal `'m'` intensity (`1.0`,
  `src/client/effects.c`) and hue-preserving normalized to `[0, 255]` (`adjust_color_f`,
  `src/refresh/surf.c`, matching default `gl_shaders 1`) before bilinear luxel filtering;
  `--modulate` is then multiplied post-filter in the shader (`src/refresh/shader.c`), so
  bright areas keep brightening above `--modulate 1` rather than clamping early in the lightmap.
- Ordinary opaque faces (including unlit maps compiled without `light`) multiply by
  `--intensity` (default `2`, matching Q2PRO's `intensity` in `src/refresh/texture.c` and
  `src/refresh/shader.c`); `SURF_SKY` and `SURF_WARP` faces render unlit without the
  intensity multiplier, except opaque surfaces with `lava` in the texture name, which
  receive `--intensity` (`src/refresh/surf.c`).
- `--gamma` (post-process display gamma, matching ezQuake `gl_gamma` rather than Q2PRO's
  texture-upload `vid_gamma`), `--contrast`, `--modulate`, `--intensity`, and the luminance
  contrast / floor-shadow diagnostics (`brightness_stats`) apply on top of the Q2PRO
  lightmap pipeline, with `lightmap_lum` remaining invariant to `--gamma` and `--contrast`.

The example `0.5 / 1.2` settings match the client configuration used for the
validation. They are not ezQuake defaults, and old brightness targets measured
with monochrome lighting and the fitted `0.55` curve are not directly comparable.
Measure preferred maps again using the same explicit settings as the new map.

The reference implementation is [ezQuake 3.6.9](https://github.com/QW-Group/ezquake-source/tree/3.6.9):

- [`Mod_LoadLighting`](https://github.com/QW-Group/ezquake-source/blob/3.6.9/src/r_brushmodel_load.c)
  rescales RGB samples to the BSP sample's perceived brightness using
  `sqrt(0.241 R² + 0.691 G² + 0.068 B²)`. It uniformly limits their peak to 170
  (nonzero lightmode) or 128 (zero), retaining hue; black RGB samples fall back
  to the BSP sample.
- [`VID_SetPalette`](https://github.com/QW-Group/ezquake-source/blob/3.6.9/src/r_palette.c)
  brightens ordinary brush textures by 4/3, with per-channel clipping, in
  nonzero lightmode. Turbulent textures and fullbright overlays use the original
  palette.
- [`R_BuildLightMap`](https://github.com/QW-Group/ezquake-source/blob/3.6.9/src/r_lightmaps.c)
  multiplies by 1.5 (nonzero lightmode) or 2 (zero), times modulation. The preview
  combines all stored styles at normal `m` intensity (264/256), performs the
  client's integer hue-preserving limit, then bilinearly filters luxels.
  Switchable and animated styles are shown steadily on, rather than simulating
  server state.
- The [post-process shader](https://github.com/QW-Group/ezquake-source/blob/3.6.9/src/glsl/post_process_screen.fragment.glsl)
  applies contrast then gamma. Fullbright texels bypass lightmaps, but still
  receive the display adjustment.

Renderer FOV is **horizontal**. ezQuake's `fov` is specified for a 4:3 view;
at 640x360, client `fov 90` corresponds to horizontal FOV 106.2602. For a
widescreen image, use `2*atan(tan(client_fov/2)*(width/height)/(4/3))`, in degrees.
Match eye position, angles, FOV, viewport, palette, and cvars before attributing
a pixel difference to lighting. Hardware gamma, external textures, and dynamic
lights can also change client screenshots.

### Measured client checks

Controlled ezQuake 3.6.9 captures of `ca_tell_b4` were compared at 640x360,
client `fov 90`, `gl_lightmode 2`, `gl_oldlitscaling 0`, `gl_loadlitfiles 1`,
`gl_texturemode gl_nearest`, `vid_gammacorrection 0`, and no dynamic lights.
Post-processing supplied gamma/contrast; hardware gamma was disabled.
SDL offscreen rendering used Mesa llvmpipe. The same local palette was verified
for both renderers. Mean absolute error is per RGB channel on a 0–255 scale:

| View / settings | Original preview | Updated preview |
| --- | ---: | ---: |
| North tunnel wall, gamma 1 / contrast 1 | 3.91 | 2.05 |
| North tunnel wall, gamma 0.5 / contrast 1.2 | 16.70 | 4.28 |
| NW portal, gamma 0.5 / contrast 1.2 | 13.70 | 3.60 |
| South tunnel, gamma 1 / contrast 1 / modulation 3 | n/a | 2.97 |

For the tunnel wall rectangle `x=8:632, y=8:240`, excluding the client-only
health pickup and cursor, errors were 0.73 (neutral display) and 1.60
(gamma/contrast), down from 3.42 and 14.31. Whole-image results retain the
unrendered health model and animated portal; they are not claims of pixel-exact
engine equivalence. The original gamma-adjusted preview used its historical
`**0.55` fit; the raw comparison used its unadjusted output. It had no modulation
control, so no baseline is reported for modulation 3.

Eye coordinates (including ezQuake's 1/16u anti-plane offset) were
`(-469.9375, -39.9375, -29.9375), yaw 90, pitch 0` for the north wall;
`(-959.9375, 736.0625, 14.0625), yaw 180, pitch 30` for the portal; and
`(-419.9375, 40.0625, -29.9375), yaw 270, pitch 0` for the bright south wall.
The local server's spectator view adds 22u to `cam_pos` Z before that offset.
Results are specific to these settings: `vid_gammacorrection 1` enables a
different sRGB pipeline and is not modeled by this preview.

## Liquid surfaces and preview limits

`*` textures retain the `texinfo` axes but ignore its translation offsets, using
`dot(world_position, axis) / 64` for normalized texture coordinates, as in
[`EmitWaterPolys`' surface builder](https://github.com/QW-Group/ezquake-source/blob/3.6.9/src/r_brushmodel_warpsurfaces.c).
Repeat distance is 64 units even for a texture image that is not 64x64. This
exposes the shifted teleporter alignment that the old renderer hid. Ordinary
textures still honor their offsets. Liquids without lightmaps are fullbright;
liquids with compiled lightmaps use them.

These are static previews: liquid ripple animation, transparency, scrolling
skies, dynamic lights, sprites, models, external replacement textures, and
runtime brush movement are not simulated. Texture sampling uses nearest
filtering without mipmaps. Inspect liquid alignment in this unwarped view and
verify the moving surface in-client. The classic and modern ezQuake liquid
animation paths differ; a static preview cannot reproduce every animation frame.
