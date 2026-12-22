#!/bin/bash
# Rebuilds q2_ctf_conduit_b1 (Quake 2 ThreeWave CTF IBSP:38 + drop-in .pak).
# Requires ERICW_Q2 (or ERICW) pointing to ericw-tools 2.0 build dir (qbsp/ vis/ light/).
set -e
cd "$(dirname "$0")"
T=${ERICW_Q2:-${ERICW:?set ERICW_Q2 or ERICW to your ericw-tools 2.0 build dir}}
QMAP=${QMAP_CORE:-$(cd "$(dirname "$0")/../../qmap" && pwd)}
N=q2_ctf_conduit_b1
TEXSET=q2_ctf_conduit
Q2_MINLIGHT=${Q2_MINLIGHT:-0.04}
PAK=${PAK:-1}

if [ ! -d "textures/$TEXSET" ]; then
    python3 texgen_conduit.py "textures/$TEXSET"
fi
cat _core.py _layout.py _itemh.py _items.py _out.py > gen_map.py
GAME=q2 TEXSET="$TEXSET" python3 gen_map.py .
rm -f "$N.pts" "$N.pak"
"$T/qbsp/qbsp" -q2bsp -path . -nodefaultpaths -nopercent "$N.map" > qbsp.log 2>&1
[ -f "$N.pts" ] && { echo "LEAK - see $N.pts"; exit 1; }
"$T/vis/vis" -path . -nodefaultpaths -nopercent "$N.bsp" > vis.log 2>&1
"$T/light/light" -path . -nodefaultpaths -nopercent -extra4 -minlight "$Q2_MINLIGHT" -minlight_dirt 0 "$N.bsp" > light.log 2>&1
Q2_WARN_OUT=$(grep -hiE "warn|error" qbsp.log vis.log light.log | grep -v "texture skip" | grep -v "texture for skip" | grep -v "invalid size data for $" || true)
if grep -q "PLAYERCLIP" qbsp.log; then
    Q2_WARN_OUT=$(printf '%s\n' "$Q2_WARN_OUT" | grep -v "sides not found (use -verbose to display)" || true)
fi
[ -n "$Q2_WARN_OUT" ] && printf '%s\n' "$Q2_WARN_OUT"
python3 "$QMAP/check.py" "$N.json" --game q2
[ "${VPROFILE:-1}" = "0" ] || python3 "$QMAP/vprofile.py" "$N.bsp" --check --targets --ref q2dm
if [ "${TEXCHECK:-0}" = "1" ]; then
    python3 "$QMAP/texcheck.py" "$N.map" --bsp "$N.bsp" --path . --report "$N.texcheck.json"
fi
if [ "$PAK" != "0" ]; then
    python3 "$QMAP/pak.py" pack "$N.bsp" --path . --json "$N.json" --texset "$TEXSET"
fi
