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
    "$T/qbsp/qbsp" -q2bsp -path "$Q2_SEARCH_PATH" -nodefaultpaths -nopercent "$MAP_DIR/$N.map" > qbsp.log 2>&1
    [ -f "$N.pts" ] && { echo "LEAK - see $N.pts (a line from the void into the map)"; exit 1; }
    "$T/vis/vis" -path "$Q2_SEARCH_PATH" -nodefaultpaths -nopercent "$MAP_DIR/$N.bsp" > vis.log 2>&1
    "$T/light/light" -path "$Q2_SEARCH_PATH" -nodefaultpaths -nopercent -extra4 -minlight "$Q2_MINLIGHT" -minlight_dirt 0 "$MAP_DIR/$N.bsp" > light.log 2>&1
    Q2_WARN_OUT=$(grep -hiE "warn|error" qbsp.log vis.log light.log | grep -v "texture skip" | grep -v "texture for skip" | grep -v "invalid size data for $" || true)
    if grep -q "PLAYERCLIP" qbsp.log; then
        Q2_WARN_OUT=$(printf '%s\n' "$Q2_WARN_OUT" | grep -v "sides not found (use -verbose to display)" | grep -vE "texture for ([^[:space:]]+/)?bk_clip[[:space:]]*$" || true)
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
        python3 "$QMAP/texcheck.py" "${TEXCHECK_ARGS[@]}"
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
    QBSP_FLAGS="-nopercent"
    [ "${BSP2:-0}" = "1" ] && QBSP_FLAGS="-bsp2 $QBSP_FLAGS"
    "$T/qbsp/qbsp" $QBSP_FLAGS "$N.map" > qbsp.log 2>&1
    [ -f "$N.pts" ] && { echo "LEAK - see $N.pts (a line from the void into the map)"; exit 1; }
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
        python3 "$QMAP/texcheck.py" "${TEXCHECK_ARGS[@]}"
    fi
fi
