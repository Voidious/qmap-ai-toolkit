q2_ctf_conduit_b1 - Quake 2 ThreeWave CTF map ("Power Conduit"), BETA 1
============================================================================
Target: 8-12 players (4v4 to 6v6 ThreeWave CTF).
Spawns: Both ThreeWave CTF spawn sets:
          - 16 initial team starts (8 info_player_team1 Red + 8 info_player_team2 Blue)
          - 12 info_player_deathmatch respawns across forecourts and all 3 lanes
          - 1 info_player_start (Yamagi) + 1 info_player_intermission
Install: drop q2_ctf_conduit_b1.pak into baseq2/ (or ctf/) and launch Q2PRO
         with +set game ctf +set ctf 1 +set deathmatch 1 +map q2_ctf_conduit_b1.

REBUILD (byte-identical .map verified)
  export ERICW_Q2=/path/to/ericw-tools/build
  bash build.sh
  q2_ctf_conduit_b1.map md5:    3e529aed748951b13d3eb5a410299947
  q2_ctf_conduit_b1.map sha256: 46bb9a1e6f80550fe5cdbedceb0b31131d55f0acf1bc92776a79a5d7c1a20679

DESIGN (deliberately compact mirror-symmetric 3-lane 4v4-6v6 Q2 CTF)
  - Intentionally more compact than stock q2ctf1-q2ctf5 in q2_ctf_refs.json
    (11.8s walk / 11.4s grapple flag run and 1,548u median travel vs. 19.1-28.8s
    walk and 2,213-3,190u median travel on q2ctf1-q2ctf5) to favor brisk 4v4-6v6
    pacing while testing full 3-lane route independence; adjust length after
    in-client playtesting if slower flag runs are preferred.
  - Three completely separate, solid-walled midfield lanes across x = 0 so no
    single mid vantage cuts all flag routes (walk OR ThreeWave grapple):
      1. Center Conduit Atrium (0..448): solid coffered ceiling + overhead
         girders/trusses (no SURF_SKY over main swing lanes so ThreeWave's
         650 u/s non-sky grapple sticks reliably), central +128 Quad island
         with Power Shield underneath at 0, and +224 side hook perches.
      2. North High Overpass Lane (+128..384): separated by a 192u solid wall,
         carrying Megahealth (MH) at x=0 and two 4-shard item_armor_shard runs,
         joining directly into each base's north +128 flag gallery.
      3. South Low Undercroft (-128..128): barrel-vaulted subterranean lane
         carrying Body Armor (BA) at x=0, linking into each forecourt via
         clipped stairs (-128 -> 0) and into each base's south +128 gallery
         via a 64x64 func_plat lift (-128 -> +128) and Q2-native tele_pad.
  - Twin Bases (Blue x > 0 cobalt-steel / Red x < 0 crimson-iron via carve_pair
    + TEAM_PAIR): each flag sits on a +128 rear mezzanine with broad central
    grand stairs, north +128 gallery, and south +128 gallery (no direct mid
    sightline to either flag; baffled forecourt columns).
  - Static item_tech1..4 are omitted so ThreeWave CTF spawns all 4 techs
    dynamically at DM respawns (60s respawn), matching stock q2ctf1..5.

CHECKED IN THIS BUILD (profile.json)
  - IBSP:38 compiles with 0 leaks, 0 qbsp/vis/light warnings; TEXSET='q2_ctf_conduit'
  - check.py --game q2: 0 spawn/item/trap/stair/prism/blind-pocket/mechanics issues;
      team symmetry clean (0 cross-team theme leaks)
  - vprofile.py --check: every spawn reaches every other; no traps; no narrow
      passages; no blind pockets; every item reachable & clear; stairs walkable
      (floor 3705k sq u, travel med 1548u, eff_levels 3.32, dom 0.41,
       stacked 0.11, overlook 0.38, cross_level_sight 0.20, teles 2, plats 2)
  - ctfprofile.py (Q2 walk 300 u/s + ThreeWave grapple 650/650 u/s non-sky):
      spawns: 8v8 initial + 12 dm respawns | flags: gap 3392u, exits 4/5,
      mutual_los=False, mid_sees_flag=False, asym=1.0x
      walk:    3551u (11.8s), 3 LOS-indep midfield routes [1.0, 1.09, 1.14x],
               single-vantage bypass 4068u (1.15x), sep 532u xy / 128u z
      grapple: 11.4s / 11.3s (1.04x faster than walk), 2 LOS-indep midfield
               routes [1.0, 1.0x], single-vantage bypass 11.4s (1.0x)
  - texcheck.py --bsp: 0 findings across 4,805 faces & 13,526 standable cells
  - render.py --preset q2pro --strict-cameras: 6/6 safe cameras, mean brightness
      90.9, 0 lighting flags, 0.0% dark floor
  - pak.py: q2_ctf_conduit_b1.pak (36 entries: 1 BSP + 35 PNGs, no .wal_json)

TEXTURES
  All 35 textures are 24-bit RGB PNGs + .wal_json sidecars generated from code
  (texgen_conduit.py) under textures/q2_ctf_conduit/. Zero id Software assets.

Q2PRO PLAYTEST
  Drop q2_ctf_conduit_b1.pak into ctf/ (or baseq2/) and launch with a 64-bit
  ThreeWave CTF server game library (ctf/gamex86_64.dll + ctf/pak0.pak):
    q2pro64.exe +set game ctf +set ctf 1 +set deathmatch 1 +map q2_ctf_conduit_b1
  Verified in Q2PRO 64-bit with ThreeWave CTF: loads cleanly from the single-file
  .pak with crisp 24-bit PNG textures, RGB lightmaps, mid conduit atrium overhead
  grapple trusses and +128 Quad island, and ThreeWave team flags mounted on the
  +128 base mezzanines (see ../../gallery/q2_ctf_conduit_q2pro.jpg).
  Functional playtest confirmed ThreeWave grapple swings on the mid atrium
  ceiling/trusses, South Undercroft -128 -> +128 func_plat lifts and tele_pad
  warps, clipped stairs, team flag pickups, and dynamic ThreeWave tech spawns
  all work cleanly in-client.

FILES
  _core.py, _layout.py, _itemh.py, _items.py, _out.py, texgen_conduit.py,
  build.sh, plan.py, views.py, profile.json, README.txt
  Renders: ../../gallery/q2_ctf_conduit_plan.jpg, ../../gallery/q2_ctf_conduit_views.jpg,
           ../../gallery/q2_ctf_conduit_q2pro.jpg
