"""Shared-camera BSP preview and before/after sheets, used by template/views.py."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw

from render import (
    BSP,
    add_render_arguments,
    brightness_stats,
    check_camera,
    render,
    render_options,
    report_camera,
    resolve_render_preset,
)


def summarize_build_brightness(entries):
    """Aggregate per-camera brightness, lightmap contrast, and floor shadow stats for one build."""
    valid = [entry for entry in entries if entry is not None]
    if not valid:
        return None
    means = [entry['mean'] for entry in valid]
    lm_valid = [entry for entry in valid if entry.get('lm_range') is not None]
    floor_valid = [entry for entry in valid if entry.get('floor_p05') is not None and (entry.get('floor_share') or 0) >= 0.02]
    floor_lm_valid = [entry for entry in floor_valid if entry.get('floor_lm_p05') is not None]
    flagged = [
        {'camera': idx, 'flags': list(entry['flags'])}
        for idx, entry in enumerate(entries)
        if entry is not None and entry.get('flags')
    ]
    summary = {
        'safe_cameras': len(valid),
        'total_cameras': len(entries),
        'mean': round(float(np.mean(means)), 2),
        'mean_min': round(float(min(means)), 2),
        'mean_max': round(float(max(means)), 2),
        'camera_mean_spread': round(float(max(means) - min(means)), 2),
        'p05_min': round(float(min(entry['p05'] for entry in valid)), 2),
        'p05': round(float(np.median([entry['p05'] for entry in valid])), 2),
        'p10': round(float(np.median([entry['p10'] for entry in valid])), 2),
        'p50': round(float(np.median([entry['p50'] for entry in valid])), 2),
        'p90': round(float(np.median([entry['p90'] for entry in valid])), 2),
        'p95': round(float(np.median([entry['p95'] for entry in valid])), 2),
        'range_p90_p10': round(float(np.median([entry['range_p90_p10'] for entry in valid])), 2),
        'contrast_ratio': round(float(np.median([entry['contrast_ratio'] for entry in valid])), 2),
        'lm_range': round(float(np.median([entry['lm_range'] for entry in lm_valid])), 2) if lm_valid else None,
        'lm_contrast_ratio': round(float(np.median([entry['lm_contrast_ratio'] for entry in lm_valid])), 2) if lm_valid else None,
        'floor_p05_min': round(float(min(entry['floor_p05'] for entry in floor_valid)), 2) if floor_valid else None,
        'floor_p10_min': round(float(min(entry['floor_p10'] for entry in floor_valid)), 2) if floor_valid else None,
        'floor_dark_share_max': round(float(max(entry['floor_dark_share'] for entry in floor_valid)), 4) if floor_valid else None,
        'floor_lm_p05_min': round(float(min(entry['floor_lm_p05'] for entry in floor_lm_valid)), 2) if floor_lm_valid else None,
        'floor_lm_dark_share_max': round(float(max(entry['floor_lm_dark_share'] for entry in floor_lm_valid)), 4) if floor_lm_valid else None,
        'flagged_cameras': flagged,
    }
    return summary


def previous_build(path):
    path = Path(path)
    match = re.fullmatch(r'(.*_b)(\d+)', path.stem)
    if not match or int(match[2]) < 2:
        raise ValueError('cannot infer previous build; provide --before path/to/older.bsp')
    previous = path.with_name(f'{match[1]}{int(match[2]) - 1}{path.suffix}')
    if not previous.is_file():
        raise ValueError(f'previous build not found: {previous}; provide --before explicitly')
    return previous


def camera_list(cameras):
    validated = []
    for index, camera in enumerate(cameras):
        try:
            label, position, yaw, pitch = camera
            if not isinstance(label, str) or len(position) != 3:
                raise ValueError()
            position = tuple(float(value) for value in position)
            yaw, pitch = float(yaw), float(pitch)
            if not np.isfinite([*position, yaw, pitch]).all():
                raise ValueError()
        except (TypeError, ValueError):
            raise ValueError(f'camera {index}: expected [label, [x, y, z], yaw, pitch] with finite coordinates') from None
        validated.append((label, position, yaw, pitch))
    if not validated:
        raise ValueError('camera list is empty')
    return validated


def _format_option_value(value):
    return f'{value:g}' if isinstance(value, (int, float)) and not isinstance(value, bool) else str(value)


def make_sheet(bsp, out, cameras, *, before=None, fov=105, width=640, height=360,
               strict=False, strict_cameras=False, use_lit=True, tex_dirs=None, **options):
    strict = bool(strict or strict_cameras)
    options = {k: v for k, v in {'gamma': 1, 'contrast': 1, 'lightmode': 1, 'modulate': 1, 'near': 2, **options}.items()
               if v is not None}
    cameras = camera_list(cameras)
    paths = [Path(before), Path(bsp)] if before else [Path(bsp)]
    if Path(out).resolve() in {path.resolve() for path in paths}:
        raise ValueError('sheet output must not overwrite an input BSP')
    out_dir = Path(out).parent
    builds = [BSP(path, use_lit=use_lit, tex_dirs=tex_dirs, fallback_tex_dirs=[out_dir]) for path in paths]
    if 'preset' in options:
        resolve_render_preset(builds[0], options['preset'])
    diagnostics = []
    unsafe_cameras = []
    for build in builds:
        build_issues = []
        for label, position, yaw, pitch in cameras:
            issues = check_camera(build, position, yaw, pitch, fov, width, height, options.get('near', 2))
            camera_label = f'{build.path.name} / {label}'
            if strict and issues:
                unsafe_cameras.append(f'UNSAFE CAMERA {camera_label}: ' + '; '.join(issues))
            else:
                report_camera(issues, camera_label)
            build_issues.append(issues)
        diagnostics.append(build_issues)
    if unsafe_cameras:
        raise ValueError('\n'.join(unsafe_cameras))
    header_height = 52
    label_height = 42
    tile_height = height + label_height
    rows = len(cameras) if before else (len(cameras) + 1) // 2
    sheet = Image.new('RGB', (2 * width, header_height + rows * tile_height), (16, 18, 22))
    draw = ImageDraw.Draw(sheet)
    header_options = dict(options)
    if any(build.is_q2 for build in builds) and 'preset' not in header_options:
        header_options['preset'] = 'q2pro'
    settings = ', '.join(f'{name}={_format_option_value(value)}' for name, value in header_options.items())
    draw.text((8, 5), f'Horizontal FOV {fov:g}; {settings}', fill='white')
    for build_index, build in enumerate(builds):
        title_x = build_index * width if before else 0
        prefix = ('BEFORE' if build_index == 0 else 'AFTER') if before else 'PREVIEW'
        draw.text((title_x + 8, 25), f'{prefix}: {build.path.name} ({build.lighting})', fill=(255, 230, 80))
    means = [[] for _ in builds]
    brightness = [[] for _ in builds]
    for camera_index, (label, position, yaw, pitch) in enumerate(cameras):
        for build_index, build in enumerate(builds):
            issues = diagnostics[build_index][camera_index]
            tile, meta = render(build, position, yaw, pitch, fov, width, height,
                                camera_check='off', return_meta=True, **options)
            if not issues:
                mean = float((np.asarray(tile) @ [0.299, 0.587, 0.114]).mean())
                stats = brightness_stats(tile, **meta)
            else:
                mean = None
                stats = None
            means[build_index].append(mean)
            brightness[build_index].append(stats)
            column = build_index if before else camera_index % 2
            row = camera_index if before else camera_index // 2
            left, top = column * width, header_height + row * tile_height
            sheet.paste(tile, (left, top + label_height))
            caption = Image.new('RGB', (width, label_height), (110, 0, 0) if issues else (16, 18, 22))
            caption_draw = ImageDraw.Draw(caption)
            flag_badge = ''
            title_fill = 'white'
            if stats and stats['flags']:
                flag_badge = ' [' + ', '.join(flag.upper() for flag in stats['flags']) + ']'
                title_fill = (255, 170, 70)
            caption_draw.text((6, 3), f'{camera_index}: {label}{flag_badge}', fill=title_fill)
            if issues:
                detail = 'UNSAFE CAMERA: ' + issues[0]
            else:
                if stats.get('floor_lm_p05') is not None:
                    flr_part = f"  flr lm05 {stats['floor_lm_p05']:.0f}"
                elif stats['floor_p05'] is not None:
                    flr_part = f"  flr p05 {stats['floor_p05']:.0f}"
                else:
                    flr_part = ''
                detail = (f"mean {stats['mean']:.1f}  p05/10/50/90 {stats['p05']:.0f}/{stats['p10']:.0f}/"
                          f"{stats['p50']:.0f}/{stats['p90']:.0f}  rng {stats['range_p90_p10']:.0f}"
                          f"{flr_part}  yaw {yaw:g}, pitch {pitch:g}")
            caption_draw.text((6, 22), detail, fill=(255, 220, 80))
            sheet.paste(caption, (left, top))
            if issues:
                draw.rectangle((left, top, left + width - 1, top + tile_height - 1), outline=(255, 40, 40), width=3)
    sheet.save(out)
    summaries = [summarize_build_brightness(entries) for entries in brightness]
    for build, values, summary in zip(builds, means, summaries):
        valid = [value for value in values if value is not None]
        mean_str = f'{np.mean(valid):.1f}' if valid else 'n/a'
        print(f'{build.path.name}: mean brightness {mean_str} ({len(valid)}/{len(cameras)} safe cameras); {build.lighting}')
        if summary is not None:
            lm_str = (f", lm range {summary['lm_range']:.1f} ({summary['lm_contrast_ratio']:.1f}x)"
                      if summary.get('lm_range') is not None else '')
            if summary.get('floor_lm_p05_min') is not None:
                flr_str = f"; floor min lm05 {summary['floor_lm_p05_min']:.1f}, max lm<4 {summary['floor_lm_dark_share_max'] * 100:.1f}%"
            elif summary['floor_p05_min'] is not None:
                flr_str = f"; floor min p05 {summary['floor_p05_min']:.1f}, max dark<12 {summary['floor_dark_share_max'] * 100:.1f}%"
            else:
                flr_str = ''
            print(f"  contrast: p05/p10/p50/p90/p95 {summary['p05']:.0f}/{summary['p10']:.0f}/"
                  f"{summary['p50']:.0f}/{summary['p90']:.0f}/{summary['p95']:.0f}, "
                  f"range {summary['range_p90_p10']:.1f} ({summary['contrast_ratio']:.1f}x){lm_str}, "
                  f"cam spread {summary['camera_mean_spread']:.1f}{flr_str}")
            if summary['flagged_cameras']:
                flagged_str = ', '.join(
                    f"cam {item['camera']} ({'/'.join(item['flags'])})"
                    for item in summary['flagged_cameras']
                )
                print(f'  lighting flags: {flagged_str}')
    return {'builds': [str(path) for path in paths], 'cameras': cameras, 'means': means,
            'brightness': brightness, 'summary': summaries, 'warnings': diagnostics,
            'settings': dict(fov=fov, width=width, height=height, use_lit=use_lit, **options)}


def main(cameras, argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('bsp', help='current build')
    parser.add_argument('out', help='output sheet PNG')
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument('--before', nargs='?', const='previous',
                            help='older BSP; put bare --before after bsp/out to infer _b(N-1).bsp')
    comparison.add_argument('--previous', dest='before', action='store_const', const='previous',
                            help='infer _b(N-1).bsp; may appear before or after bsp/out')
    parser.add_argument('--cameras', help='JSON array of [label, [x,y,z], yaw, pitch]; overrides CAMS')
    parser.add_argument('--views', type=int, nargs='+', help='zero-based camera indices, in desired order')
    parser.add_argument('--fov', type=float, default=105, help='horizontal field of view')
    parser.add_argument('--width', type=int, default=640, help='width per camera')
    parser.add_argument('--height', type=int, default=360, help='height per camera')
    parser.add_argument('--report', help='optional JSON settings, brightness, and camera warnings')
    add_render_arguments(parser)
    args = parser.parse_args(argv)
    try:
        if args.cameras:
            cameras = json.loads(Path(args.cameras).read_text(encoding='utf-8'))
        cameras = camera_list(cameras)
        if args.views is not None:
            if any(index < 0 or index >= len(cameras) for index in args.views):
                raise ValueError(f'--views indices must be between 0 and {len(cameras) - 1}')
            cameras = [cameras[index] for index in args.views]
        before = previous_build(args.bsp) if args.before == 'previous' else args.before
        report = make_sheet(args.bsp, args.out, cameras, before=before, fov=args.fov,
                            width=args.width, height=args.height, strict=args.strict_cameras,
                            use_lit=not args.no_lit, tex_dirs=args.texdir, **render_options(args))
        if args.report:
            Path(args.report).write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    except (OSError, ValueError, TypeError) as error:
        parser.exit(2, f'{error}\n')
