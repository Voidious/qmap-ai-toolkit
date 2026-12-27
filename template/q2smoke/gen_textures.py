"""Procedural PNG generator for the Q2 smoke harness (qmap-ai-toolkit).

Generates 24-bit RGB PNG textures under textures/bktex/ using Python stdlib only
(no external assets, no id Software palette or WAL files).

Run directly from template/q2smoke/ or pass an output directory:
    python3 gen_textures.py [out_dir]
"""
import pathlib
import struct
import sys
import zlib


def _png_chunk(tag, data):
    return (
        struct.pack('>I', len(data))
        + tag
        + data
        + struct.pack('>I', zlib.crc32(tag + data) & 0xFFFFFFFF)
    )


def encode_rgb_png(width, height, rows):
    """Encode an iterable of height RGB scanlines (each 3*width bytes) to PNG bytes."""
    raw = bytearray()
    for row in rows:
        raw.append(0)  # filter type 0 (None)
        raw.extend(row)
    ihdr = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=9)
    return (
        b'\x89PNG\r\n\x1a\n'
        + _png_chunk(b'IHDR', ihdr)
        + _png_chunk(b'IDAT', idat)
        + _png_chunk(b'IEND', b'')
    )


def _grid_tile(width, height, base_rgb, border_rgb, accent_rgb=None):
    rows = []
    for y in range(height):
        row = bytearray()
        for x in range(width):
            if x in (0, width - 1) or y in (0, height - 1):
                c = border_rgb
            elif accent_rgb is not None and ((x // 16 + y // 16) % 2 == 1):
                c = accent_rgb
            else:
                c = base_rgb
            row.extend(c)
        rows.append(row)
    return encode_rgb_png(width, height, rows)


def _wide_circles(width=128, height=32):
    """128x32 non-square texture: thin blue top line and four round yellow circles."""
    bg = (30, 34, 44)
    border = (60, 68, 82)
    top_line = (80, 200, 255)
    circle = (230, 200, 45)
    radius_sq = 10 * 10
    centers = (16, 48, 80, 112)
    cy = 17
    rows = []
    for y in range(height):
        row = bytearray()
        for x in range(width):
            if y < 2:
                c = top_line
            elif x in (0, width - 1) or y == height - 1:
                c = border
            elif any((x - cx) ** 2 + (y - cy) ** 2 <= radius_sq for cx in centers):
                c = circle
            else:
                c = bg
            row.extend(c)
        rows.append(row)
    return encode_rgb_png(width, height, rows)


def build_smoke_textures():
    """Return {filename: png_bytes} for all six Q2 smoke textures."""
    return {
        'floor_a.png': _grid_tile(64, 64, (90, 100, 110), (75, 85, 95), (100, 110, 120)),
        'wall_a.png': _grid_tile(64, 64, (150, 120, 90), (130, 100, 72), (160, 130, 100)),
        'sky_a.png': _grid_tile(64, 64, (90, 140, 230), (75, 125, 215), (100, 150, 240)),
        'lamp_a.png': _grid_tile(64, 64, (252, 242, 202), (235, 220, 180)),
        'mist_a.png': _grid_tile(64, 64, (40, 160, 40), (26, 135, 26), (52, 174, 52)),
        'wide_a.png': _wide_circles(128, 32),
    }


def write_smoke_textures(out_dir):
    out_path = pathlib.Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    written = []
    for name, data in build_smoke_textures().items():
        target = out_path / name
        target.write_bytes(data)
        written.append(target)
    return written


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    usage = 'usage: gen_textures.py [out_dir]'
    if any(a in ('-h', '--help') for a in args):
        print(usage)
        if __doc__:
            print()
            print(__doc__.strip())
        return 0
    default_dir = pathlib.Path(__file__).resolve().parent / 'textures' / 'bktex'
    out_dir = pathlib.Path(args[0]) if args else default_dir
    written = write_smoke_textures(out_dir)
    for path in written:
        print(f'wrote {path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
