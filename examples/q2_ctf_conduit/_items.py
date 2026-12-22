# =========================================================================
# q2_ctf_conduit items — Quake 2 ThreeWave CTF Economy
#
# Flags (sym=False):
#   item_flag_team2 (Blue) at (1680, 0, 128)
#   item_flag_team1 (Red)  at (-1680, 0, 128)
# Neutral Midfield (sym=False):
#   QUAD    : Center Conduit Atrium +128 island
#   PSHIELD : Center Conduit Atrium 0 under Quad island
#   MH      : North High Overpass center (+128)
#   BA      : South Low Undercroft center (-128)
# Per-half mirrored armament (sym=True -> x2):
#   RL, RG, SSG, CG, GL, HB, CA, JA, 4-shard item_armor_shard run (8 total),
#   mixed H2/H10/H25 health & ammo. Static item_tech1..4 omitted so ThreeWave
#   CTF spawns all 4 techs dynamically at DM points (matching q2ctf1..5).
# =========================================================================

# Team flags (sym=False)
item('item_flag_team2', 1696, 0, 128, sym=False)        # Blue Flag (+128 East)
item('item_flag_team1', -1696, 0, 128, sym=False)       # Red Flag (+128 West)

# Neutral midfield objectives (sym=False, one per lane!)
item('item_quad', 0, 0, 128, sym=False)                 # Quad on Center Atrium +128 island
item('item_power_shield', 0, 0, 0, sym=False)           # Power Shield under Center Atrium island
item('item_health_mega', 0, 608, 128, sym=False)        # Megahealth at North Overpass center
item('item_armor_body', 0, -608, -128, sym=False)       # Body Armor at South Undercroft center

# Per-half mirrored weapons & armor (x2 via SYM='mirror')
item('weapon_rocketlauncher', 1024, 0, 0)               # RL in Forecourt east
item('weapon_railgun', 1280, 576, 128)                  # RG in Base North +128 approach
item('weapon_supershotgun', 1504, -192, 0)              # SSG in Base ground south
item('weapon_chaingun', 1504, 192, 0)                   # CG in Base ground north
item('weapon_grenadelauncher', 576, -576, -128)         # GL in South Undercroft
item('weapon_hyperblaster', 576, 576, 128)              # HB in North Overpass
item('item_armor_combat', 1440, -624, 128)              # CA on Base South +128 gallery
item('item_armor_jacket', 640, 0, 0)                    # JA in Forecourt mid entrance

# Two 4-shard (+8 AP each = 8 shards total) armor shard runs along North Overpass approaches
for _sx in (224, 288, 352, 416):
    item('item_armor_shard', _sx, 576, 128)

# Stimpack (H2) run along Center Atrium side decks (x2)
for _hx in (224, 288, 352):
    item('item_health_small', _hx, 0, 0)

# Mixed health & ammo caches per half (x2)
item('item_health_large', 1696, -160, 128)              # Flag Mezzanine south
item('item_health_large', 1696, 160, 128)               # Flag Mezzanine north
item('item_health', 960, -144, 0)                       # Forecourt south
item('item_health', 960, 144, 0)                        # Forecourt north
item('item_health', 320, -576, -128)                    # South Undercroft
item('item_health', 384, -576, -128)
item('item_health', 1200, 576, 128)                     # North approach

item('ammo_rockets', 1088, -64, 0)                      # beside RL
item('ammo_rockets', 352, -128, 0)                      # Center Atrium east/west
item('ammo_slugs', 1344, 576, 128)                      # beside RG
item('ammo_shells', 1440, -256, 0)                      # beside SSG
item('ammo_bullets', 1440, 256, 0)                      # beside CG
item('ammo_grenades', 640, -576, -128)                  # beside GL
item('ammo_cells', 640, 576, 128)                       # beside HB
item('ammo_cells', 352, 128, 0)                         # Center Atrium cell reserve
