q2_ffa_silo_b1 - Quake 2 4-6p FFA map ("Storage Silo"), BETA 1
============================================================================
Target: 4-6 players (OpenFFA; also supports 2v2 TDM & 8p casual FFA).
Spawns: 10 info_player_deathmatch (5 x SYM='rotate') + 1 info_player_start
        (Yamagi) + 1 info_player_intermission.
Install: drop q2_ffa_silo_b1.pak into baseq2/ (Q2PRO or Yamagi with r_retexturing 1).
         Then in console: map q2_ffa_silo_b1

REBUILD (byte-identical .map verified)
  export ERICW_Q2=/path/to/ericw-tools/build
  bash build.sh
  q2_ffa_silo_b1.map md5:    3e078e43d4be2b59276c2d8384d3bf27
  q2_ffa_silo_b1.map sha256: 931a46b4be016e8b5ea0401f40aeb05c783bb7454c776664ca192b38b45c8313

DESIGN (4-6p Q2 FFA profile + Q2 armor shard & secondary DM pickup showcase)
  - Rotational four-tier layout (-128, 0, +128, +256) around a central octagonal
    concrete silo with a sky oculus and a stacked +128 Quad cross-bridge directly
    above a ground-level Megahealth (MH) at (0, 0, 0):
      -128 : Twin Conduit Undercrofts (BA east / Power Shield west, GL x2) with
             clipped stairs into Cargo Bays (0), 64x64 func_plat lifts (-128 ->
             +128 Catwalk Links), and Q2-native tele_pad fixtures (-128 -> +256
             Control Lofts).
        0  : Central Octagonal Silo (MH, JA x2, 6x H2 stimpacks) + twin gabled
             Cargo Bays with cover crates (RL x2, SSG x2, Ammo Pack east).
      +128 : Silo Quad cross-bridge, Cargo Bay perimeter catwalks (CA x2), and
             N/S Catwalk Links carrying two 4-shard (+8 AP each) item_armor_shard
             trails (8 shards total) and HB x2.
      +256 : Twin Upper Control Lofts overlooking the Cargo Bays (RG east,
             Adrenaline west, CG x2).
  - Showcases Q2's full DM pickup vocabulary: item_armor_shard trails,
    item_adrenaline, item_power_shield, item_pack, item_quad, and mixed
    H2 / H10 / H25 health tiers.

CHECKED IN THIS BUILD (profile.json)
  - IBSP:38 compiles with 0 leaks, 0 qbsp/vis/light warnings; TEXSET='q2_ffa_silo'
  - check.py --game q2: 0 spawn/item/trap/stair/prism/blind-pocket/mechanics issues
  - vprofile.py --check --targets --ref auto: 10/10 ok
      floor 1683k sq u, travel median 955u (p90 1622u), stacked 0.12,
      eff_levels 4.40, dominant 0.40, overlook 0.41, cross_level_sight 0.30,
      route_vert 365, route_level_pairs 0.86, angled_walls 0.09,
      teleporters 2, plats 2
  - q2modes.py --mode ffa: 0 problems, 0 warnings (10 DM spawns, min 3D 392.6u,
      median 3D 978.2u)
  - contact.py (seed 7, 300 u/s): 4p med 505u (1.7s), 6p med 414u (1.4s),
      8p med 401u (1.3s)
  - itemprofile.py: 0 unresolved stances, 0/256 common eye on RL+RG+BA/MH/JA trios
  - texcheck.py --bsp: 0 findings across 3,560 faces & 6,052 standable cells
  - render.py --preset q2pro --strict-cameras: 6/6 safe cameras, mean brightness
      94.6, 0 lighting flags, 0.0% dark floor
  - pak.py: q2_ffa_silo_b1.pak (31 entries: 1 BSP + 30 PNGs, no .wal_json)

TEXTURES
  All 30 textures are 24-bit RGB PNGs + .wal_json sidecars generated from code
  (texgen_silo.py) under textures/q2_ffa_silo/. Zero id Software assets.

Q2PRO PLAYTEST
  Drop q2_ffa_silo_b1.pak into baseq2/ and launch:
    q2pro64.exe +set deathmatch 1 +map q2_ffa_silo_b1
  Verified in Q2PRO 64-bit: loads directly from the single-file .pak with clean
  24-bit PNG textures, RGB lightmaps, octagonal silo Quad cross-bridge, +128
  armor shard catwalk trails, dmspot pads, and clear multi-tier color coding
  between the slate-blue upper catwalks, olive cargo bays, and emerald-lit
  undercroft entries (see ../../gallery/q2_ffa_silo_q2pro.jpg).
  Functional playtest confirmed the -128 -> +128 Conduit Undercroft func_plat
  lifts, -128 -> +256 tele_pad warps, clipped stairs, armor shard trails, and
  secondary Q2 DM pickups (item_adrenaline, item_power_shield, item_pack, and
  repositioned NW Conduit ammo_cells) all work cleanly in-client.

FILES
  _core.py, _layout.py, _itemh.py, _items.py, _out.py, texgen_silo.py,
  build.sh, plan.py, views.py, profile.json, README.txt
  Renders: ../../gallery/q2_ffa_silo_plan.jpg, ../../gallery/q2_ffa_silo_views.jpg,
           ../../gallery/q2_ffa_silo_q2pro.jpg
