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


def item(cls, x, y, z, flags=0, sym=True, target=None, targetname=None, killtarget=None,
         delay=None, message=None, not_easy=False, not_normal=False, not_hard=False,
         not_dm=False, skills=None):
    total_flags = _skill_spawnflags(flags, not_easy=not_easy, not_normal=not_normal,
                                    not_hard=not_hard, not_dm=not_dm, skills=skills)
    if cls == 'item_sigil' and (total_flags & 15) not in (1, 2, 4, 8):
        raise ValueError(
            f'item_sigil requires exactly one episode spawnflag (1=E1, 2=E2, 4=E3, 8=E4), got flags={flags!r}'
        )
    meta = _wiring_keys(target=target, targetname=targetname, killtarget=killtarget,
                        delay=delay, message=message)
    lab = SHORT[cls]
    if cls == 'item_health' and total_flags & 2:
        lab = 'MH'
    elif cls == 'item_health' and total_flags & 1:
        lab = 'h15'
    idx = len(items)
    items.append((cls, x, y, z, total_flags, lab))
    if meta:
        ITEM_META[idx] = dict(meta)
    if symmetric(sym):
        sidx = len(items)
        items.append((cls, *sym_pt(x, y), z, total_flags, lab))
        if meta:
            ITEM_META[sidx] = dict(meta)

