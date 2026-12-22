# --- items --------------------------------------------------------------------------------
# Positions are item centres on the floor. With symmetry, sym=True adds the copy (rotated or
# mirrored per SYM). Clan Arena ignores items, but CA maps usually double as TDM/FFA: place them.
if 'items' not in globals():
    items = []   # (classname, x, y, floor_z, spawnflags, label)
if 'ITEM_META' not in globals():
    ITEM_META = {}   # items list index -> optional wiring dict (do not reorder/filter `items` in place without remapping indices)

# origin offset from (centre, floor) for each item's bounding box
CORNER = ('item_health', 'item_shells', 'item_spikes', 'item_rockets', 'item_cells')
SHORT = {
    'weapon_supershotgun': 'SSG', 'weapon_nailgun': 'NG', 'weapon_supernailgun': 'SNG',
    'weapon_grenadelauncher': 'GL', 'weapon_rocketlauncher': 'RL', 'weapon_lightning': 'LG',
    'item_armor1': 'GA', 'item_armor2': 'YA', 'item_armorInv': 'RA',
    'item_artifact_super_damage': 'QUAD', 'item_artifact_envirosuit': 'SUIT',
    'item_health': 'h', 'item_shells': 's',
    'item_spikes': 'n', 'item_rockets': 'r', 'item_cells': 'c',
    'item_key1': 'SKEY', 'item_key2': 'GKEY', 'item_sigil': 'SIGIL',
    'item_flag_team1': 'RED', 'item_flag_team2': 'BLUE', 'item_artifact_invulnerability': 'PENT',
    'item_artifact_invisibility': 'RING',
}
BIG_AMMO_SHORT = {
    'item_shells': 's40',
    'item_spikes': 'n50',
    'item_rockets': 'r10',
    'item_cells': 'c12',
}


Q2_SHORT = {
    'weapon_shotgun': 'SG', 'weapon_supershotgun': 'SSG',
    'weapon_machinegun': 'MG', 'weapon_chaingun': 'CG', 'weapon_grenadelauncher': 'GL',
    'weapon_rocketlauncher': 'RL', 'weapon_hyperblaster': 'HB', 'weapon_railgun': 'RG',
    'weapon_bfg': 'BFG',
    'ammo_shells': 'shells', 'ammo_bullets': 'bullets', 'ammo_cells': 'cells',
    'ammo_grenades': 'grenades', 'ammo_rockets': 'rockets', 'ammo_slugs': 'slugs',
    'item_armor_jacket': 'JA', 'item_armor_combat': 'CA', 'item_armor_body': 'BA',
    'item_armor_shard': 'SHARD',
    'item_health_small': 'H2', 'item_health': 'H10', 'item_health_large': 'H25',
    'item_health_mega': 'MH',
    'item_quad': 'QUAD', 'item_invulnerability': 'INVULN', 'item_enviro': 'ENVIRO',
    'item_breather': 'BREATHER', 'item_silencer': 'SILENCER',
    'item_power_screen': 'PSCREEN', 'item_power_shield': 'PSHIELD',
    'item_adrenaline': 'ADREN', 'item_bandolier': 'BANDO', 'item_pack': 'PACK',
    'item_flag_team1': 'RED', 'item_flag_team2': 'BLUE',
    'item_tech1': 'TECH1', 'item_tech2': 'TECH2', 'item_tech3': 'TECH3', 'item_tech4': 'TECH4',
}


def item(cls, x, y, z, flags=0, sym=True, target=None, targetname=None, killtarget=None,
         delay=None, message=None, not_easy=False, not_normal=False, not_hard=False,
         not_dm=False, skills=None):
    """Place an item centred at (x, y) on floor z.

    Q1 `item_health` variants use `flags`: 0 = 25 HP medkit (`items/health1.wav`),
    1 = 15 HP rotten health (`items/r_item1.wav`), 2 = 100 HP Megahealth
    (`items/r_item2.wav`).
    Q1 ammo boxes (`item_shells`, `item_spikes`, `item_rockets`, `item_cells`) use
    `flags=0` for small boxes (20 shells / 25 nails / 5 rockets / 6 cells; plan
    labels `s`/`n`/`r`/`c`) and `flags=1` (`WEAPON_BIG2`) for big crates
    (40 shells / 50 nails / 10 rockets / 12 cells; plan labels `s40`/`n50`/`r10`/`c12`).
    Q1 powerups (`flags=0`, 30 s active): `item_artifact_super_damage` (`QUAD`, 60 s),
    `item_artifact_invulnerability` (`PENT`, 300 s), `item_artifact_invisibility`
    (`RING`, 300 s), and `item_artifact_envirosuit` (`SUIT`, 60 s).
    Q2's `SpawnItem()` zeroes spawnflags on ordinary items, so `item()` rejects
    non-zero `flags` in Q2 mode; Q2 ammo boxes are single-size (`ammo_*`) and
    health uses distinct classnames (`item_health_small` 2 HP, `item_health`
    10 HP, `item_health_large` 25 HP, `item_health_mega` 100 HP).
    """
    import os
    game_mode = (globals().get('GAME') or os.environ.get('GAME') or 'q1').strip().lower()
    total_flags = _skill_spawnflags(flags, not_easy=not_easy, not_normal=not_normal,
                                    not_hard=not_hard, not_dm=not_dm, skills=skills)
    meta = _wiring_keys(target=target, targetname=targetname, killtarget=killtarget,
                        delay=delay, message=message)
    if game_mode == 'q2':
        if cls == 'weapon_blaster':
            raise ValueError(
                'weapon_blaster cannot be placed in a Q2 map: it is always owned and has no '
                'world_model (g_items.c:1158-1160), so placing it crashes q2proded with PF_setmodel: NULL'
            )
        if total_flags:
            hint = ' (use item_health_small / item_health_large / item_health_mega)' if cls == 'item_health' else ''
            raise ValueError(
                f'Q2 SpawnItem() zeroes spawnflags on ordinary items: {cls!r} got flags={total_flags}{hint}'
            )
        lab = Q2_SHORT[cls]
    else:
        if cls == 'item_sigil' and (total_flags & 15) not in (1, 2, 4, 8):
            raise ValueError(
                f'item_sigil requires exactly one episode spawnflag (1=E1, 2=E2, 4=E3, 8=E4), got flags={flags!r}'
            )
        if cls == 'item_health' and (total_flags & 3) == 3:
            raise ValueError(
                f'item_health cannot set both flags=1 (15 HP rotten) and flags=2 (100 HP Mega), got flags={flags!r}'
            )
        lab = SHORT[cls]
        if cls == 'item_health' and total_flags & 1:
            lab = 'h15'
        elif cls == 'item_health' and total_flags & 2:
            lab = 'MH'
        elif cls in BIG_AMMO_SHORT and total_flags & 1:
            lab = BIG_AMMO_SHORT[cls]
    idx = len(items)
    items.append((cls, x, y, z, total_flags, lab))
    if meta:
        ITEM_META[idx] = dict(meta)
    if symmetric(sym):
        sidx = len(items)
        items.append((cls, *sym_pt(x, y), z, total_flags, lab))
        if meta:
            ITEM_META[sidx] = dict(meta)

