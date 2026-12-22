q2_duel_turbine_b1 - Quake 2 1v1 Duel map ("Turbine Hall"), BETA 1
============================================================================
Target: 2 players (1v1 OpenTDM duel; also playable for 2-4p FFA).
Spawns: 6 info_player_deathmatch + 1 info_player_start (Yamagi) + 1 info_player_intermission.
Install: drop q2_duel_turbine_b1.pak into baseq2/ (Q2PRO or Yamagi with r_retexturing 1).
         Then in console: map q2_duel_turbine_b1

REBUILD (byte-identical .map verified)
  export ERICW_Q2=/path/to/ericw-tools/build
  bash build.sh
  q2_duel_turbine_b1.map md5:    c137a906cfb399491881f49be4cd7bb1
  q2_duel_turbine_b1.map sha256: f0cde2912aa34e55a4b9477711f4390952960efb284e291613ca39392c8654e8

DESIGN (sized from gallery/profiles/q2_refs.json q2duel & q2_duel_refs.json)
  - Four interconnected elevation tiers (-96, 0, +128, +256) around an octagonal
    central turbine atrium with a sky oculus and a stacked +128 overlook bridge:
      -96 : SW Coolant Sump (MH, shallow wading drain, stairs up to West 0 &
            South 0, and a Q2-native tele_pad warping straight to NE +256).
        0 : Central Turbine Hub (JA on stepped plinth), West Boiler Bay (gabled
            roof + trusses, RL), South Generator Hall (barrel vault, SSG, CG),
            East Reactor Shaft (GL, 64x64 func_plat lift 0 -> +256, tele_pad
            0 -> NW +128), and a stacked North Underpass (0..112, 4x H2 trail).
     +128 : NW Catwalk Gallery (CA, HB; sheltered CA <-> MH comeback loop away
            from BA's overlook), Hub +128 north catwalk (6-shard +12 AP
            item_armor_shard trail), and SE Rail Balcony (RG).
     +256 : NE Upper Rail Deck (BA, lift arrival, Sump tele_pad arrival, and
            clipped stairs down to both NW +128 and SE +128).
  - Five major anchors (RL, RG, BA, CA, MH) sit in distinct quadrants and tiers
    with 0/256 common-eye overlap across all RL + RG + BA/CA/JA/MH trios.
  - Q2-native tele_pad() fixtures frame the engine's built-in 64x64x8 dmspot
    floor pads on recessed pad_mat inlays instead of Q1 vertical slipgate frames.

CHECKED IN THIS BUILD (profile.json)
  - IBSP:38 compiles with 0 leaks, 0 qbsp/vis/light warnings; TEXSET='q2_duel_turbine'
  - check.py --game q2: 0 spawn/item/trap/stair/prism/mechanics/blockout issues
  - vprofile.py --check --targets --ref q2duel: 10/10 ok
      floor 1752k sq u (q2duel med 1725k), travel median 821u (p90 1307u),
      stacked 0.16, eff_levels 3.95, dominant 0.50, overlook 0.48,
      cross_level_sight 0.29, route_vert 249, route_level_pairs 0.86,
      angled_walls 0.03, teleporters 2, plats 1
  - q2modes.py --mode duel: 0 problems, 0 warnings
  - duelprofile.py: 9/9 graded metrics ok/ok+ (6 spawns, 1 mutual LOS pair,
      intercept med 2.19s, time-to-LOS med 0.72s, safe weapon race 6/6,
      trapped 0, CA <-> MH cycle 7.60s, sheltered 7.76s vs BA overlook)
  - texcheck.py --bsp: 0 findings across 3,220 faces & 6,318 standable cells
  - render.py --preset q2pro --strict-cameras: 6/6 safe cameras, mean brightness
      96.2, 0 lighting flags, 0.0% dark floor
  - pak.py: q2_duel_turbine_b1.pak (40 entries: 1 BSP + 39 PNGs, no .wal_json)

TEXTURES
  All 39 textures are 24-bit RGB PNGs + .wal_json sidecars generated from code
  (texgen_turbine.py) under textures/q2_duel_turbine/. Zero id Software assets.

Q2PRO PLAYTEST
  Drop q2_duel_turbine_b1.pak into baseq2/ and launch:
    q2pro64.exe +set deathmatch 1 +map q2_duel_turbine_b1
  Verified in Q2PRO 64-bit: loads directly from the single-file .pak with crisp
  24-bit PNG textures, procedural caustic coolant water, and RGB lightmaps
  across the central turbine atrium, sky oculus, +128 6-shard catwalk, coolant
  sump, and recessed tele_pad dmspot fixtures (see ../../gallery/q2_duel_turbine_q2pro.jpg).
  Functional playtest confirmed the East Reactor Shaft func_plat lift (0 -> +256),
  both tele_pad warps, the +128 Hub north bridge, clipped stairs, and pickups
  all work cleanly in-client.

FILES
  _core.py, _layout.py, _itemh.py, _items.py, _out.py, texgen_turbine.py,
  build.sh, plan.py, views.py, profile.json, README.txt
  Renders: ../../gallery/q2_duel_turbine_plan.jpg, ../../gallery/q2_duel_turbine_views.jpg,
           ../../gallery/q2_duel_turbine_q2pro.jpg
