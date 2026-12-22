# =========================================================================
# q2_duel_turbine items — Quake 2 1v1 Duel Economy
#
# Five separated quadrant/tier anchors (0/256 common eye on RL+RG+BA/MH):
#   RL  : West Boiler Bay (0)
#   RG  : SE Rail Balcony (+128)
#   BA  : NE Upper Rail Deck (+256)
#   CA  : NW Catwalk Gallery (+128) — sheltered CA<->MH comeback loop
#   MH  : SW Coolant Sump (-96)
# Plus 6-shard item_armor_shard catwalk trail (+12 AP overstack), JA,
# mid-tier weapons (SSG, CG, GL, HB), mixed H2/H10/H25 health, and ammo.
# =========================================================================

# Major resources & primary weapons
item('weapon_rocketlauncher', -512, 80, 0)         # RL in West Boiler Bay
item('weapon_railgun', 576, -624, 128)             # RG on SE Rail Balcony
item('item_armor_body', 608, 336, 256)             # BA on NE Upper Rail Deck
item('item_armor_combat', -384, 384, 128)          # CA on NW Catwalk Gallery (sheltered from BA!)
item('item_health_mega', -384, -624, -96)          # MH in SW Coolant Sump

# Mid-tier weapons & Jacket Armor
item('weapon_supershotgun', 16, -400, 0)           # SSG in South Generator Hall
item('weapon_chaingun', 272, -384, 0)              # CG in South Generator Hall east
item('weapon_grenadelauncher', 464, 176, 0)        # GL in East Reactor Shaft
item('weapon_hyperblaster', -240, 560, 128)        # HB in North Gallery
item('item_armor_jacket', 0, 0, 32)                # JA on Central Turbine Plinth

# 6-shard (+12 AP) overstackable armor shard run along the Hub/North Catwalk (+128)
for _sx in (-160, -96, -32, 32, 96, 160):
    item('item_armor_shard', _sx, 208, 128)

# 4-pack (+8 HP) overstackable stimpack (H2) run along the stacked North Underpass (0)
for _hx in (-96, -32, 32, 96):
    item('item_health_small', _hx, 336, 0)

# Mixed ordinary health pockets (H10 & H25 — never all-H25)
item('item_health_large', -624, 160, 0)            # West Boiler Bay north pocket
item('item_health', -624, -464, -96)               # Coolant Sump west pocket (clear of stair foot)
item('item_health', -560, -464, -96)
item('item_health', 192, -384, 0)                  # South Generator Hall
item('item_health', 432, -416, 0)                  # East Shaft south
item('item_health_large', 624, -400, 128)          # SE Rail Balcony
item('item_health', 624, 592, 256)                 # NE Upper Deck east
item('item_health', -256, 352, 128)                # NW Gallery

# Split weapon ammo & rotation reserves
item('ammo_rockets', -624, 64, 0)                  # beside RL
item('ammo_rockets', 512, 480, 256)                # NE Upper Deck reserve (clear of spawn)
item('ammo_rockets', 0, -512, 0)                   # South Generator Hall reserve
item('ammo_slugs', 640, -624, 128)                 # beside RG
item('ammo_slugs', -464, 560, 128)                 # NW Gallery reserve
item('ammo_shells', -32, -448, 0)                  # beside SSG
item('ammo_shells', -320, -384, -96)               # Sump north reserve
item('ammo_bullets', 320, -384, 0)                 # beside CG
item('ammo_bullets', 448, 224, 0)                  # East Shaft reserve
item('ammo_grenades', 464, 112, 0)                 # beside GL
item('ammo_cells', -176, 560, 128)                 # beside HB
item('ammo_cells', 608, 0, 256)                    # East Upper Deck reserve
