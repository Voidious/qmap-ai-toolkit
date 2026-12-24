# =========================================================================
# q2_ffa_silo items — 4-6 Player Quake 2 FFA Economy (armor shards & secondary pickups)
#
# Contested central stack:
#   QUAD  : Central Silo +128 cross-bridge (sym=False)
#   MH    : Central Silo 0 directly below the Quad bridge (sym=False)
# Rotational wing armament + subtle asymmetric secondary Q2 DM pickups:
#   RL x2 (Cargo Bays 0), SSG x2, CG x2, GL x2, HB x2, CA x2 (+128 catwalks),
#   JA x2 (Cargo Bays 0), plus single RG (+256 E Loft), BA (-128 SE Conduit),
#   item_adrenaline (+256 W Loft), item_power_shield (-128 NW Conduit),
#   item_pack (E bay alcove), and 8x item_armor_shard (two 4-shard catwalk runs).
# =========================================================================

# Contested central stack (sym=False)
item('item_quad', 0, 0, 128, sym=False)                 # Quad on Silo +128 bridge
item('item_health_mega', 0, 0, 0, sym=False)            # MH directly under bridge

# Asymmetric high-value anchors (one per rotational wing so both halves reward rotation)
item('weapon_railgun', 672, 576, 256, sym=False)        # RG on NE Control Loft (+256)
item('item_adrenaline', -672, -576, 256, sym=False)     # Adrenaline on SW Control Loft (+256)
item('item_armor_body', 288, -576, -128, sym=False)     # BA in SE Conduit (-128)
item('item_power_shield', -288, 576, -128, sym=False)   # Power Shield in NW Conduit (-128)
item('item_pack', 704, -224, 0, sym=False)              # Ammo Pack in E Cargo Bay SE alcove

# Rotational symmetric weapons & armors (x2 via SYM='rotate')
item('weapon_rocketlauncher', 576, -96, 0)              # RL in Cargo Bay (x2)
item('weapon_supershotgun', 464, 176, 0)                # SSG in Cargo Bay north (x2)
item('weapon_chaingun', 480, 512, 256)                  # CG on Control Loft west (x2)
item('weapon_grenadelauncher', 320, -688, -128)         # GL in Conduit (x2)
item('weapon_hyperblaster', 32, 640, 128)               # HB on Catwalk Link north landing (x2)
item('item_armor_combat', 688, 320, 128)                # CA on Cargo Bay +128 catwalk (x2)
item('item_armor_jacket', 160, 0, 0)                    # JA in Silo east/west alcoves (x2)

# Two 4-shard (+8 AP each = 8 shards total) item_armor_shard runs along N/S Catwalk Links (+128)
for _sx in (32, 96, 160, 224):
    item('item_armor_shard', _sx, 480, 128)

# Stimpack (H2) pockets along Silo side floor (3 per side = 6 total)
for _hy in (-64, 0, 64):
    item('item_health_small', 208, _hy, 0)

# Mixed ordinary health (H10 & H25, x2 via rotate)
item('item_health_large', 688, -96, 0)                  # Cargo Bay east (x2)
item('item_health', 672, 320, 0)                        # Under-catwalk recovery pocket (x2)
item('item_health', 576, -288, 0)                       # Cargo Bay south (x2)
item('item_health', 560, 320, 128)                      # Cargo Bay catwalk (x2)
item('item_health_large', 592, 640, 256)                # Control Loft north (x2)
item('item_health', 64, -640, -128)                     # Conduit west (x2)
item('item_health', 128, -560, -128)                    # Conduit lift waiting area (x2)

# Ammo caches (x2 via rotate)
item('ammo_rockets', 624, -192, 0)                      # Cargo Bay rockets
item('ammo_rockets', 208, 432, 128)                     # Catwalk Link rockets
item('ammo_slugs', 688, 496, 256)                       # Control Loft slugs
item('ammo_shells', 528, 176, 0)                        # beside SSG
item('ammo_bullets', 560, 496, 256)                     # beside CG on Control Loft
item('ammo_grenades', 240, -704, -128)                  # beside GL
item('ammo_cells', -64, 640, 128)                       # beside HB on Catwalk north landing
item('ammo_cells', -352, 576, -128, sym=False)          # NW Conduit cell reserve beside Power Shield (clear of tele_pad)
