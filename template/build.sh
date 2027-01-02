#!/bin/bash
# generator -> qbsp -> vis -> light -> checks.
# Q1 (default): ERICW must point at your ericw-tools build.
# Q2 (GAME=q2): uses ERICW_Q2 when set, falling back to ERICW.
# Optional positional arg (or BUILD_MAP=<path>) compiles an existing .map directly instead of running gen_map.py.
set -e
ORIG_DIR=$(pwd)
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
GAME=${GAME:-q1}
case "$GAME" in
    q1|q2) ;;
    *) echo "Unsupported GAME='$GAME' (expected q1 or q2)" >&2; exit 1 ;;
esac

if [ "$GAME" = "q2" ]; then
    PAK=${PAK:-1}
    case "$PAK" in
        0|1) ;;
        *) echo "Unsupported PAK='$PAK' (expected 0 or 1)" >&2; exit 1 ;;
    esac
    T=${ERICW_Q2:-${ERICW:?set ERICW_Q2 or ERICW to your ericw-tools build dir (with qbsp/ vis/ light/)}}
    if [ -n "${Q2_PATH:-}" ]; then
        case "$Q2_PATH" in
            /*|[A-Za-z]:/*|[A-Za-z]:\\*) ;;
            *) Q2_PATH=$(cd "$ORIG_DIR" && cd "$Q2_PATH" && pwd) ;;
        esac
        export Q2_PATH
    fi
else
    T=${ERICW:?set ERICW to your ericw-tools build dir (with qbsp/ vis/ light/)}
fi

QMAP=${QMAP_CORE:-$(cd "$SCRIPT_DIR/../qmap" && pwd)}
MAP_ARG=${1:-${BUILD_MAP:-}}
MODE_FILE=""
REF_FILE=""

run_texcheck() {
    if [ -n "${TEXCHECK_FLAGS:-}" ]; then
        TEXCHECK_FLAGS="$TEXCHECK_FLAGS" python3 -c 'import os, shlex, subprocess, sys
try:
    extra = shlex.split(os.environ["TEXCHECK_FLAGS"])
except ValueError as exc:
    sys.exit(f"Invalid TEXCHECK_FLAGS: {exc}")
sys.exit(subprocess.call([sys.executable, sys.argv[1], *sys.argv[2:], *extra]))' "$QMAP/texcheck.py" "$@"
    else
        python3 "$QMAP/texcheck.py" "$@"
    fi
}

if [ -n "$MAP_ARG" ]; then
    if [ -f "$MAP_ARG" ]; then
        MAP_FILE="$MAP_ARG"
    elif [ -f "$SCRIPT_DIR/$MAP_ARG" ]; then
        MAP_FILE="$SCRIPT_DIR/$MAP_ARG"
    else
        echo "Map file not found: $MAP_ARG" >&2
        exit 1
    fi
    MAP_DIR=$(cd "$(dirname "$MAP_FILE")" && pwd)
    N=$(basename "$MAP_FILE" .map)
    cd "$MAP_DIR"
else
    cd "$SCRIPT_DIR"
    MAP_DIR="$SCRIPT_DIR"
    N=$(sed -n "s/^NAME = '\([^']*\)'.*/\1/p" _core.py)
    MODE_FILE=$(sed -n "s/^MODE = '\([^']*\)'.*/\1/p" _core.py)
    REF_FILE=$(sed -n "s/^REF = '\([^']*\)'.*/\1/p; s/^REF = \"\([^\"]*\)\".*/\1/p" _core.py | head -n 1)
    cat _core.py _layout.py _itemh.py _items.py _out.py > gen_map.py
    GAME="$GAME" python3 gen_map.py .
fi
MODE=${MODE:-${MODE_FILE:-arena}}
VPROFILE_REF=${VPROFILE_REF:-${REF_FILE:-auto}}
if [ "${VPROFILE:-1}" != "0" ] && { [ "$GAME" = "q2" ] || { [ "$MODE" != "race" ] && [ "$MODE" != "sp" ]; }; }; then
    case "$VPROFILE_REF" in
        auto|duel|large|q2duel|q2dm) ;;
        *) echo "Unsupported VPROFILE_REF='$VPROFILE_REF' (expected auto, duel, large, q2duel, or q2dm)" >&2; exit 1 ;;
    esac
fi

rm -f "$N.pts"
if [ "$GAME" = "q2" ]; then
    Q2_MINLIGHT=${Q2_MINLIGHT:-0.04}
    awk -v v="$Q2_MINLIGHT" 'BEGIN { exit !(v ~ /^([0-9]+(\.[0-9]*)?|\.[0-9]+)$/ && v + 0 >= 0 && v + 0 <= 1) }' || {
        echo "Invalid Q2_MINLIGHT='$Q2_MINLIGHT' (Q2 -minlight must be in 0..1)" >&2
        exit 1
    }
    rm -f "$N.pak"
    if [ -n "${Q2_PATH:-}" ]; then
        Q2_SEARCH_PATH="$Q2_PATH"
    elif [ ! -d "$MAP_DIR/textures" ] && [ -d "$MAP_DIR/../textures" ]; then
        Q2_SEARCH_PATH=".."
    else
        Q2_SEARCH_PATH="."
    fi
    if [ -n "${Q2_PATH:-}" ] && [ -d "$MAP_DIR/textures" ] \
        && ! [ "$MAP_DIR/textures" -ef "$Q2_SEARCH_PATH/textures" ]; then
        echo "warning: Q2_PATH='$Q2_SEARCH_PATH' is set while local '$MAP_DIR/textures' exists; ericw-tools resolves local textures/ before -path while generator/texcheck/pak use Q2_PATH" >&2
    fi
    # Pass absolute "$MAP_DIR/$N.{map,bsp}" so ericw-tools' VFS (-path) cannot shadow a local file
    "$T/qbsp/qbsp" -q2bsp -path "$Q2_SEARCH_PATH" -nodefaultpaths -nopercent -verbose "$MAP_DIR/$N.map" > qbsp.log 2>&1
    [ -f "$N.pts" ] && { echo "LEAK - see $N.pts (a line from the void into the map)"; exit 1; }
    Q2_CLIP_ONLY_DROPS=0
    if grep -qiE "[1-9][0-9]*[[:space:]]+sides not found" qbsp.log; then
        if ! grep -q "PLAYERCLIP" qbsp.log; then
            echo "ERROR: qbsp dropped visible face(s) ('sides not found') — live HOM void:" >&2
            grep -iE "sides not found|couldn't find portal side at" qbsp.log | head -n 20 >&2
            [ "${ALLOW_DROPPED_FACES:-0}" = "1" ] || exit 1
        else
            if python3 - "$N.bsp" qbsp.log <<'PY'
import re, struct, sys

bsp_path, log_path = sys.argv[1], sys.argv[2]
with open(log_path, encoding='utf-8', errors='replace') as fh:
    log_text = fh.read()
reported = sum(int(m.group(1)) for m in re.finditer(r'WARNING:\s+(\d+)\s+sides not found', log_text, re.I))
pts = [
    tuple(float(v) for v in m.groups())
    for m in re.finditer(r"couldn't find portal side at ([-\d.eE+]+) ([-\d.eE+]+) ([-\d.eE+]+)", log_text)
]
if reported <= 0:
    sys.exit(0)
if len(pts) != reported:
    print(
        f"ERROR: qbsp reported {reported} 'sides not found' with PLAYERCLIP, "
        f"but only {len(pts)} '-verbose' portal coordinate(s) were logged — cannot verify clip-only (refusing to suppress).",
        file=sys.stderr,
    )
    sys.exit(2)
try:
    with open(bsp_path, 'rb') as fh:
        data = fh.read()
except OSError as exc:
    print(f"ERROR: could not read {bsp_path} to classify 'sides not found': {exc}", file=sys.stderr)
    sys.exit(2)
if len(data) < 8 + 19 * 8:
    print(f"ERROR: {bsp_path} is not a valid Q2 BSP38 file — cannot classify {reported} 'sides not found'.", file=sys.stderr)
    sys.exit(2)
magic, ver = struct.unpack_from('<4sI', data, 0)
if magic not in (b'IBSP', b'QBSP') or ver != 38:
    print(f"ERROR: {bsp_path} has unexpected header {magic!r}:{ver} — cannot classify {reported} 'sides not found'.", file=sys.stderr)
    sys.exit(2)

def lump(idx):
    off, ln = struct.unpack_from('<II', data, 8 + idx * 8)
    if off + ln > len(data):
        raise ValueError(f'lump {idx} out of bounds')
    return data[off:off + ln]

try:
    raw_planes = lump(1)
    raw_nodes = lump(4)
    raw_leafs = lump(8)
    raw_models = lump(13)
except ValueError as exc:
    print(f"ERROR: malformed Q2 BSP38 ({exc}) — cannot classify {reported} 'sides not found'.", file=sys.stderr)
    sys.exit(2)
if len(raw_models) < 48 or not raw_planes or not raw_leafs:
    print(f"ERROR: Q2 BSP38 missing geometry lumps — cannot classify {reported} 'sides not found'.", file=sys.stderr)
    sys.exit(2)
node_sz = 44 if magic == b'QBSP' else 28
leaf_sz = 52 if magic == b'QBSP' else 28
planes = [struct.unpack_from('<ffff', raw_planes, i) for i in range(0, len(raw_planes) - (len(raw_planes) % 20), 20)]
nodes = [struct.unpack_from('<iii', raw_nodes, i) for i in range(0, len(raw_nodes) - (len(raw_nodes) % node_sz), node_sz)]
leaf_contents = [struct.unpack_from('<i', raw_leafs, i)[0] for i in range(0, len(raw_leafs) - (len(raw_leafs) % leaf_sz), leaf_sz)]
headnode = struct.unpack_from('<i', raw_models, 36)[0]

Q2_VIS_MASK = 0x7F  # SOLID|WINDOW|AUX|LAVA|SLIME|WATER|MIST
Q2_CLIP_MASK = (1 << 16) | (1 << 17)  # PLAYERCLIP|MONSTERCLIP

def point_contents(x, y, z):
    ni = headnode
    while ni >= 0:
        if ni >= len(nodes):
            return 0
        pnum, c0, c1 = nodes[ni]
        if pnum < 0 or pnum >= len(planes):
            return 0
        nx, ny, nz, dist = planes[pnum]
        d = nx * x + ny * y + nz * z - dist
        ni = c0 if d >= 0.0 else c1
    li = ~ni
    return leaf_contents[li] if 0 <= li < len(leaf_contents) else 0

def is_clip_only(x, y, z):
    eps = 0.25
    on_planes = []
    stack = [headnode]
    while stack:
        ni = stack.pop()
        if ni < 0 or ni >= len(nodes):
            continue
        pnum, c0, c1 = nodes[ni]
        if pnum < 0 or pnum >= len(planes):
            continue
        nx, ny, nz, dist = planes[pnum]
        d = nx * x + ny * y + nz * z - dist
        ad = abs(d)
        if ad <= eps:
            on_planes.append((ad, (nx, ny, nz)))
            stack.append(c0)
            stack.append(c1)
        elif d > 0.0:
            stack.append(c0)
        else:
            stack.append(c1)
    if not on_planes:
        return False
    min_d = min(ad for ad, _ in on_planes)
    cutoff = max(min_d + 1e-3, 0.01)
    active = [n for ad, n in on_planes if ad <= cutoff]
    saw_clip_diff = False
    for nx, ny, nz in active:
        cf = cb = 0
        for step in (0.05, 0.25):
            cf = point_contents(x + nx * step, y + ny * step, z + nz * step)
            cb = point_contents(x - nx * step, y - ny * step, z - nz * step)
            if cf != cb:
                break
        if (cf & Q2_VIS_MASK) != (cb & Q2_VIS_MASK):
            return False
        if ((cf ^ cb) & Q2_CLIP_MASK) != 0:
            saw_clip_diff = True
    return saw_clip_diff

real_drops = [p for p in pts if not is_clip_only(*p)]
if real_drops:
    print(
        f"ERROR: qbsp dropped {len(real_drops)} solid/visible face(s) "
        f"(of {reported} 'sides not found') — live HOM void:",
        file=sys.stderr,
    )
    for x, y, z in real_drops[:20]:
        print(f"  dropped visible portal side at ({x:.2f}, {y:.2f}, {z:.2f})", file=sys.stderr)
    if len(real_drops) > 20:
        print(f"  ... ({len(real_drops) - 20} more)", file=sys.stderr)
    sys.exit(1)
sys.exit(0)
PY
            then
                Q2_CLIP_ONLY_DROPS=1
            else
                [ "${ALLOW_DROPPED_FACES:-0}" = "1" ] || exit 1
            fi
        fi
    fi
    "$T/vis/vis" -path "$Q2_SEARCH_PATH" -nodefaultpaths -nopercent "$MAP_DIR/$N.bsp" > vis.log 2>&1
    "$T/light/light" -path "$Q2_SEARCH_PATH" -nodefaultpaths -nopercent -extra4 -minlight "$Q2_MINLIGHT" -minlight_dirt 0 "$MAP_DIR/$N.bsp" > light.log 2>&1
    Q2_WARN_OUT=$(grep -hiE "warn|error" qbsp.log vis.log light.log | grep -v "texture skip" | grep -v "texture for skip" | grep -v "invalid size data for $" || true)
    if grep -q "PLAYERCLIP" qbsp.log; then
        Q2_WARN_OUT=$(printf '%s\n' "$Q2_WARN_OUT" | grep -vE "texture for ([^[:space:]]+/)?bk_clip[[:space:]]*$" || true)
        if [ "$Q2_CLIP_ONLY_DROPS" = "1" ]; then
            Q2_WARN_OUT=$(printf '%s\n' "$Q2_WARN_OUT" | grep -v "sides not found (use -verbose to display)" || true)
        fi
    fi
    if [ -n "$Q2_WARN_OUT" ]; then
        printf '%s\n' "$Q2_WARN_OUT"
    fi
    if [ -z "$MAP_ARG" ] || [ -f "$N.json" ]; then
        python3 "$QMAP/check.py" "$N.json" --game q2
    else
        echo "SKIP: check.py (no $N.json alongside explicit .map)"
    fi
    [ "${VPROFILE:-1}" = "0" ] || python3 "$QMAP/vprofile.py" "$N.bsp" --check --targets --ref "$VPROFILE_REF"
    if [ "${TEXCHECK:-0}" = "1" ]; then
        TEXCHECK_ARGS=("$N.map" --bsp "$N.bsp" --path "$Q2_SEARCH_PATH" --report "$N.texcheck.json")
        [ -f "$N.json" ] && TEXCHECK_ARGS+=(--json "$N.json")
        run_texcheck "${TEXCHECK_ARGS[@]}"
    elif [ -n "${TEXCHECK_FLAGS:-}" ] && [ -n "${TEXCHECK_FLAGS//[[:space:]]/}" ]; then
        echo "note: ignoring TEXCHECK_FLAGS='$TEXCHECK_FLAGS' (set TEXCHECK=1 to run texcheck.py)" >&2
    fi
    if [ "$PAK" != "0" ]; then
        PAK_ARGS=(pack "$N.bsp" --path "$Q2_SEARCH_PATH")
        [ -f "$N.json" ] && PAK_ARGS+=(--json "$N.json")
        if [ -z "$MAP_ARG" ]; then
            [ -n "${TEXSET:-}" ] && PAK_ARGS+=(--texset "$TEXSET")
            [ -n "${SKY:-}" ] && PAK_ARGS+=(--sky "$SKY")
        else
            [ -n "${SKY:-}" ] && echo "note: ignoring SKY='$SKY' in explicit .map mode (compiled worldspawn sky is unchanged)" >&2
            [ -n "${TEXSET:-}" ] && echo "note: ignoring TEXSET='$TEXSET' in explicit .map mode (packaging textures referenced by $N.bsp)" >&2
        fi
        python3 "$QMAP/pak.py" "${PAK_ARGS[@]}"
    fi
else
    QBSP_FLAGS="-nopercent -verbose"
    [ "${BSP2:-0}" = "1" ] && QBSP_FLAGS="-bsp2 $QBSP_FLAGS"
    "$T/qbsp/qbsp" $QBSP_FLAGS "$N.map" > qbsp.log 2>&1
    [ -f "$N.pts" ] && { echo "LEAK - see $N.pts (a line from the void into the map)"; exit 1; }
    if grep -qiE "[1-9][0-9]*[[:space:]]+sides not found" qbsp.log; then
        echo "ERROR: qbsp dropped visible face(s) ('sides not found') — live HOM void:" >&2
        grep -iE "sides not found|couldn't find portal side at" qbsp.log | head -n 20 >&2
        [ "${ALLOW_DROPPED_FACES:-0}" = "1" ] || exit 1
    fi
    "$T/vis/vis" -nopercent "$N.bsp" > vis.log 2>&1
    "$T/light/light" -nopercent -extra4 -minlight 5 -minlight_dirt 0 "$N.bsp" > light.log 2>&1
    grep -hiE "warn|error" qbsp.log vis.log light.log | grep -v "texture skip" | grep -v "texture clip" | grep -v "ConvertTextures: WARNING: Texture  duplicated" | grep -v "invalid size data for $" || true
    if [ "$MODE" = "race" ]; then
        if [ -z "$MAP_ARG" ] || [ -f "$N.json" ]; then
            python3 "$QMAP/check.py" "$N.json" --mode race
        else
            echo "SKIP: check.py (no $N.json alongside explicit .map)"
        fi
        [ "${VPROFILE:-1}" = "0" ] || python3 "$QMAP/vprofile.py" "$N.bsp" --check --mode race
    elif [ "$MODE" = "sp" ]; then
        if [ -z "$MAP_ARG" ] || [ -f "$N.json" ]; then
            python3 "$QMAP/check.py" "$N.json" --mode sp
        else
            echo "SKIP: check.py (no $N.json alongside explicit .map)"
        fi
        [ "${VPROFILE:-1}" = "0" ] || python3 "$QMAP/vprofile.py" "$N.bsp" --check --mode sp
    else
        if [ -z "$MAP_ARG" ] || [ -f "$N.json" ]; then
            python3 "$QMAP/check.py" "$N.json"
        else
            echo "SKIP: check.py (no $N.json alongside explicit .map)"
        fi
        # v3: player-hull check (connectivity and traps on the real collision) + how vertical is it,
        # auto-selecting the QW (duel/large) or Q2 (q2duel/q2dm) reference pool from travel_median
        # (override via VPROFILE_REF=duel|large|q2duel|q2dm|auto or REF in _core.py; VPROFILE=0 skips both)
        [ "${VPROFILE:-1}" = "0" ] || python3 "$QMAP/vprofile.py" "$N.bsp" --check --targets --ref "$VPROFILE_REF"
    fi
    if [ "${TEXCHECK:-0}" = "1" ]; then
        TEXCHECK_ARGS=("$N.map" --bsp "$N.bsp" --report "$N.texcheck.json")
        [ -f "$N.json" ] && TEXCHECK_ARGS+=(--json "$N.json")
        run_texcheck "${TEXCHECK_ARGS[@]}"
    elif [ -n "${TEXCHECK_FLAGS:-}" ] && [ -n "${TEXCHECK_FLAGS//[[:space:]]/}" ]; then
        echo "note: ignoring TEXCHECK_FLAGS='$TEXCHECK_FLAGS' (set TEXCHECK=1 to run texcheck.py)" >&2
    fi
fi
