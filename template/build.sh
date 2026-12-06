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
    T=${ERICW_Q2:-${ERICW:?set ERICW_Q2 or ERICW to your ericw-tools build dir (with qbsp/ vis/ light/)}}
else
    T=${ERICW:?set ERICW to your ericw-tools build dir (with qbsp/ vis/ light/)}
fi

QMAP=${QMAP_CORE:-$(cd "$SCRIPT_DIR/../qmap" && pwd)}
MAP_ARG=${1:-${BUILD_MAP:-}}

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
    if [ "$GAME" = "q2" ]; then
        echo "GAME=q2 requires an explicit .map path (template generator Q2 output is not implemented yet); e.g. GAME=q2 bash template/build.sh template/q2smoke/maps/smoke.map" >&2
        exit 1
    fi
    cd "$SCRIPT_DIR"
    MAP_DIR="$SCRIPT_DIR"
    N=$(sed -n "s/^NAME = '\([^']*\)'.*/\1/p" _core.py)
    cat _core.py _layout.py _itemh.py _items.py _out.py > gen_map.py
    python3 gen_map.py .
fi

rm -f "$N.pts"
if [ "$GAME" = "q2" ]; then
    Q2_MINLIGHT=${Q2_MINLIGHT:-0.04}
    awk -v v="$Q2_MINLIGHT" 'BEGIN { exit !(v ~ /^([0-9]+(\.[0-9]*)?|\.[0-9]+)$/ && v + 0 >= 0 && v + 0 <= 1) }' || {
        echo "Invalid Q2_MINLIGHT='$Q2_MINLIGHT' (Q2 -minlight must be in 0..1)" >&2
        exit 1
    }
    if [ -n "${Q2_PATH:-}" ]; then
        case "$Q2_PATH" in
            /*|[A-Za-z]:/*|[A-Za-z]:\\*) Q2_SEARCH_PATH="$Q2_PATH" ;;
            *) Q2_SEARCH_PATH=$(cd "$ORIG_DIR" && cd "$Q2_PATH" && pwd) ;;
        esac
    elif [ ! -d "$MAP_DIR/textures" ] && [ -d "$MAP_DIR/../textures" ]; then
        Q2_SEARCH_PATH=".."
    else
        Q2_SEARCH_PATH="."
    fi
    "$T/qbsp/qbsp" -q2bsp -path "$Q2_SEARCH_PATH" -nodefaultpaths -nopercent "$N.map" > qbsp.log 2>&1
    [ -f "$N.pts" ] && { echo "LEAK - see $N.pts (a line from the void into the map)"; exit 1; }
    "$T/vis/vis" -path "$Q2_SEARCH_PATH" -nodefaultpaths -nopercent "$N.bsp" > vis.log 2>&1
    "$T/light/light" -path "$Q2_SEARCH_PATH" -nodefaultpaths -nopercent -extra4 -minlight "$Q2_MINLIGHT" -minlight_dirt 0 "$N.bsp" > light.log 2>&1
    grep -hiE "warn|error" qbsp.log vis.log light.log | grep -v "texture skip" | grep -v "texture for skip" | grep -v "invalid size data for $" || true
    echo "SKIP: check.py does not support GAME=q2 yet"
    [ "${VPROFILE:-1}" = "0" ] || echo "SKIP: vprofile.py does not support GAME=q2 yet"
    if [ "${TEXCHECK:-0}" = "1" ]; then
        echo "SKIP: texcheck.py does not support GAME=q2 yet"
    fi
else
    "$T/qbsp/qbsp" -nopercent "$N.map" > qbsp.log 2>&1
    [ -f "$N.pts" ] && { echo "LEAK - see $N.pts (a line from the void into the map)"; exit 1; }
    "$T/vis/vis" -nopercent "$N.bsp" > vis.log 2>&1
    "$T/light/light" -nopercent -extra4 -minlight 5 -minlight_dirt 0 "$N.bsp" > light.log 2>&1
    grep -hiE "warn|error" qbsp.log vis.log light.log | grep -v "texture skip" | grep -v "invalid size data for $" || true
    if [ -z "$MAP_ARG" ] || [ -f "$N.json" ]; then
        python3 "$QMAP/check.py" "$N.json"
    else
        echo "SKIP: check.py (no $N.json alongside explicit .map)"
    fi
    # v3: player-hull check (connectivity and traps on the real collision) + how vertical is it, each
    # measure against the range of five classic QW maps (VPROFILE=0 skips both)
    [ "${VPROFILE:-1}" = "0" ] || python3 "$QMAP/vprofile.py" "$N.bsp" --check --targets
    if [ "${TEXCHECK:-0}" = "1" ]; then
        python3 "$QMAP/texcheck.py" "$N.map" --bsp "$N.bsp" --report "$N.texcheck.json"
    fi
fi
