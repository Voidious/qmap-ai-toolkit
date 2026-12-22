
# --- items (DEMO - delete) -----------------------------------------------------------------
if _is_q2_mode():
    item('weapon_rocketlauncher', 0, 0, 48, sym=False)         # on the plinth
    item('item_armor_combat', 960, 0, 128)                     # gallery (+ copy)
    item('item_health_mega', 0, 1024, 0, sym=False)            # Mega on the low room's ledge
    item('ammo_rockets', 640, -256, 0)
    item('item_health_large', 320, 0, 0)                       # 25 HP large health
    item('item_health', -448, 832, -96, sym=False)             # 10 HP medium health in low alcove
    item('weapon_railgun', 1248, 704, 0)                       # NE annex sloped alcove (+ copy)
    item('item_armor_body', -128, -736, 0, sym=False)          # BA inside the south rotunda
    for _sx in (-96, -32, 32, 96):                             # 4-shard (+8 AP) overstackable trail across hall north lane
        item('item_armor_shard', _sx, 256, 0, sym=False)
    # Secondary Q2 DM pickups (see GUIDE.md "Quake 2" & Item economy):
    #   item('item_adrenaline', x, y, z, sym=False)            # ADREN (60 s) — full heal to max HP in DM (+1 max HP in SP/coop only)
    #   item('item_power_shield', x, y, z, sym=False)          # PSHIELD (60 s) — cell-draining 66% energy armor
    #   item('item_pack', x, y, z, sym=False)                  # PACK (180 s) — raised ammo caps + 1 box of all 6 ammos
    #   item('weapon_bfg', x, y, z, sym=False)                 # BFG (30 s) — contested heavy power weapon in FFA/TDM/CTF
else:
    item('weapon_rocketlauncher', 0, 0, 48, sym=False)         # on the plinth
    item('item_armor2', 960, 0, 128)                           # gallery (+ copy)
    item('item_health', 0, 1024, 0, flags=2, sym=False)        # Mega on the low room's ledge
    item('item_rockets', 640, -256, 0, flags=1)                # big rocket crate (10 rockets)
    item('item_health', 320, 0, 0)                             # 25 HP medkit (items/health1.wav)
    item('item_health', -448, 832, -96, flags=1, sym=False)    # 15 HP rotten health (items/r_item1.wav)
    item('item_shells', 1248, 704, 0)                          # small shells box (20 shells) in NE annex alcove (+ copy)
    item('item_armor1', -128, -736, 0, sym=False)              # GA inside the south rotunda
    # Q1 powerups (30 s duration; suppressed in KTX /1on1 duel and ignored in CA;
    # see GUIDE.md "Powerups beyond Quad" under Item economy and relative placement):
    #   item('item_artifact_super_damage', x, y, z, sym=False)     # QUAD (60 s) — FFA/TDM/CTF; keep off-loop on dual-purpose duel maps
    #   item('item_artifact_invulnerability', x, y, z, sym=False)  # PENT (300 s) — pair with Quad in 4v4 TDM & large CTF/FFA, separated in another wing/tier
    #   item('item_artifact_invisibility', x, y, z, sym=False)     # RING (300 s) — contested flank or mid connector in TDM/FFA/CTF
    #   item('item_artifact_envirosuit', x, y, z, sym=False)       # SUIT (60 s) — only when deep water or slime routes offer a real payoff
