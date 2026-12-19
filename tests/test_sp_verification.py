"""Self-contained unit & regression tests for Quake 1 single-player verification & hull-2 checks:
- qmap/check.py --mode sp:
  - player_start & coop_spawns validation (and arena-mode player_start fallback when spawns empty)
  - directed start -> trigger_changelevel progression with intentional one-way drops vs dead pits
  - lock-and-key softlock detection (key behind own door, missing key, pre-key one-way drop)
  - target/targetname, shootable/touch button through-door guard, trigger_counter, targeted plat,
    and per-skill (256/512/1024) softlock detection
  - hull-1 (32x32x56) & hull-2 (64x64x88) monster clearance, liquids, crucified zombie skip,
    and same-skill vs disjoint-skill overlap checks
  - secret-alcove exemptions from BLIND POCKETS (trigger_secret & func_door_secret)
- qmap/vprofile.py --check --mode sp (numba-gated synthetic BSP29 with real hull-2 clipnodes):
  - hull-2 (64x64x88) vs hull-1 (32x32x56) monster clearance, walk/fly/swim/boss, crucified skip
  - directed progression, lock-and-key, targeted func_plat lifts, trigger_counter skill softlocks,
    pre-key one-way drop softlocks, dead-pit traps, secret-alcove blind-pocket exemptions, and
    standalone BSP wiring warnings
- qmap/collide_cmp.py:
  - expanded runtime_entities() inventory covering SP movers, triggers, monsters, path_corner, and keys

Run from the repository root:
    python3 -m unittest discover -s tests -v
"""
import importlib.util
import io
import json
import pathlib
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
QMAP_DIR = REPO_ROOT / 'qmap'
TEMPLATE_DIR = REPO_ROOT / 'template'
TESTS_DIR = pathlib.Path(__file__).resolve().parent
for _d in (str(QMAP_DIR), str(TESTS_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import check  # noqa: E402
import collide_cmp  # noqa: E402
from _helpers import _build_and_dump, _dump_template_data, _load_sp_template, _load_template  # noqa: E402

HAS_NUMBA = importlib.util.find_spec('numba') is not None
if HAS_NUMBA:
    import vprofile  # noqa: E402


def _build_sp_json(layout_src, items_src='', *, mode='sp', bounds='auto'):
    ns = _load_sp_template(mode=mode, layout_src=layout_src, items_src=items_src, bounds=bounds)
    return _dump_template_data(ns)


def _write_synthetic_sp_bsp(
    path,
    *,
    room=(0.0, 0.0, 0.0, 1024.0, 512.0, 256.0),
    world_boxes=(),
    water_boxes=(),
    slime_boxes=(),
    lava_boxes=(),
    submodels=(),
    point_ents=(),
    world_keys=None,
):
    """Write a self-contained BSP29 with exact hull-0, hull-1 (32x32x56), and hull-2 (64x64x88)
    clipnode trees plus arbitrary brush submodels (doors, secret doors, buttons, plats, triggers).

    submodels: list of dicts with keys:
      classname: entity classname (e.g. 'func_door', 'func_plat', 'trigger_changelevel')
      box: (x0, y0, z0, x1, y1, z1) brush AABB
      keys: optional dict of extra string/numeric entity key-value pairs
    """
    rx0, ry0, rz0, rx1, ry1, rz1 = room
    planes = []

    def add_plane(nx, ny, nz, d):
        idx = len(planes)
        ptype = 0 if abs(nx) == 1 else (1 if abs(ny) == 1 else (2 if abs(nz) == 1 else 3))
        planes.append((float(nx), float(ny), float(nz), float(d), ptype))
        return idx

    nodes = []
    clipnodes = []

    def _box_bsp(boxes, is_hull0, expand_xy=0.0, expand_z_lo=0.0, expand_z_hi=0.0,
                 outer_empty=True, leaf_for_box=None):
        empty_leaf = -1
        solid_leaf = -2

        def add_node(p_idx, front, back):
            arr = nodes if is_hull0 else clipnodes
            idx = len(arr)
            arr.append((p_idx, front, back))
            return idx

        def box_chain(box, inside_leaf, fallback_leaf):
            x0, y0, z0, x1, y1, z1 = box
            cur = inside_leaf
            for (nx, ny, nz, d), inside_is_back in (
                ((1, 0, 0, x1), True),
                ((1, 0, 0, x0), False),
                ((0, 1, 0, y1), True),
                ((0, 1, 0, y0), False),
                ((0, 0, 1, z1), True),
                ((0, 0, 1, z0), False),
            ):
                p = add_plane(nx, ny, nz, d)
                cur = add_node(p, fallback_leaf, cur) if inside_is_back else add_node(p, cur, fallback_leaf)
            return cur

        cur = empty_leaf
        for entry in reversed(boxes):
            if leaf_for_box is not None:
                b, lf = entry
            else:
                b, lf = entry, solid_leaf
            eb = (b[0] - expand_xy, b[1] - expand_xy, b[2] - expand_z_lo,
                  b[3] + expand_xy, b[4] + expand_xy, b[5] + expand_z_hi)
            cur = box_chain(eb, lf, cur)
        if outer_empty:
            return cur

        ox0, oy0, oz0 = rx0 + expand_xy, ry0 + expand_xy, rz0 + expand_z_hi
        ox1, oy1, oz1 = rx1 - expand_xy, ry1 - expand_xy, rz1 - expand_z_lo
        if ox0 >= ox1 or oy0 >= oy1 or oz0 >= oz1:
            return solid_leaf
        for (nx, ny, nz, d), inside_is_back in (
            ((1, 0, 0, ox1), True),
            ((1, 0, 0, ox0), False),
            ((0, 1, 0, oy1), True),
            ((0, 1, 0, oy0), False),
            ((0, 0, 1, oz1), True),
            ((0, 0, 1, oz0), False),
        ):
            p = add_plane(nx, ny, nz, d)
            cur = add_node(p, solid_leaf, cur) if inside_is_back else add_node(p, cur, solid_leaf)
        return cur

    # Leaf indices in LUMP_LEAFS:
    #   leaf 0 = EMPTY (-1), leaf 1 = SOLID (-2), leaf 2 = WATER (-3),
    #   leaf 3 = SLIME (-4), leaf 4 = LAVA (-5).
    # In hull-0 BSP nodes, negative child c encodes leaf index (-1 - c):
    #   c == -1 -> EMPTY, c == -2 -> SOLID, c == -3 -> WATER, c == -4 -> SLIME, c == -5 -> LAVA.
    h0_entries = (
        [(b, -2) for b in world_boxes]
        + [(b, -3) for b in water_boxes]
        + [(b, -4) for b in slime_boxes]
        + [(b, -5) for b in lava_boxes]
    )
    w_h0 = _box_bsp(h0_entries, is_hull0=True, outer_empty=False, leaf_for_box=True)
    w_h1 = _box_bsp(world_boxes, is_hull0=False, expand_xy=16.0, expand_z_lo=32.0, expand_z_hi=24.0, outer_empty=False)
    w_h2 = _box_bsp(world_boxes, is_hull0=False, expand_xy=32.0, expand_z_lo=64.0, expand_z_hi=24.0, outer_empty=False)

    models = [
        ((rx0, ry0, rz0), (rx1, ry1, rz1), (0.0, 0.0, 0.0), (w_h0, w_h1, w_h2, 0), 5, 0, 0),
    ]
    wkv = {'classname': 'worldspawn', 'worldtype': '0'}
    if world_keys:
        wkv.update(world_keys)
    ents = ['{\n' + '\n'.join(f'"{k}" "{v}"' for k, v in wkv.items()) + '\n}\n']
    for pe in point_ents:
        lines = [f'"{k}" "{v}"' for k, v in pe.items()]
        ents.append('{\n' + '\n'.join(lines) + '\n}\n')
    for sm in submodels:
        box = sm['box']
        sh0 = _box_bsp([(box, -2)], is_hull0=True, outer_empty=True, leaf_for_box=True)
        sh1 = _box_bsp([box], is_hull0=False, expand_xy=16.0, expand_z_lo=32.0, expand_z_hi=24.0, outer_empty=True)
        sh2 = _box_bsp([box], is_hull0=False, expand_xy=32.0, expand_z_lo=64.0, expand_z_hi=24.0, outer_empty=True)
        mi = len(models)
        models.append((
            (float(box[0]), float(box[1]), float(box[2])),
            (float(box[3]), float(box[4]), float(box[5])),
            (0.0, 0.0, 0.0),
            (sh0, sh1, sh2, 0),
            0, 0, 0,
        ))
        kv = {'classname': sm['classname'], 'model': f'*{mi}'}
        kv.update(sm.get('keys') or {})
        lines = [f'"{k}" "{v}"' for k, v in kv.items()]
        ents.append('{\n' + '\n'.join(lines) + '\n}\n')

    lump_ents = ''.join(ents).encode('latin1') + b'\x00'
    lump_planes = b''.join(struct.pack('<4fi', *p) for p in planes)
    lump_miptex = struct.pack('<i', 0)
    lump_nodes = b''.join(
        struct.pack('<i2h6h2H', p, f, b, 0, 0, 0, 0, 0, 0, 0, 0)
        for p, f, b in nodes
    )
    lump_clipnodes = b''.join(struct.pack('<i2h', p, f, b) for p, f, b in clipnodes)
    lump_leafs = (
        struct.pack('<2i6h2H4B', -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        + struct.pack('<2i6h2H4B', -2, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        + struct.pack('<2i6h2H4B', -3, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        + struct.pack('<2i6h2H4B', -4, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        + struct.pack('<2i6h2H4B', -5, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    )
    lump_models = b''.join(
        struct.pack('<3f3f3f4i3i', *mn, *mx, *org, *hd, vl, ff, nf)
        for mn, mx, org, hd, vl, ff, nf in models
    )
    lumps = [b''] * 15
    lumps[0] = lump_ents
    lumps[1] = lump_planes
    lumps[2] = lump_miptex
    lumps[5] = lump_nodes
    lumps[9] = lump_clipnodes
    lumps[10] = lump_leafs
    lumps[14] = lump_models

    header_size = 4 + 15 * 8
    dir_entries = []
    body = bytearray()
    for lp in lumps:
        off = header_size + len(body)
        dir_entries.append((off, len(lp)))
        body.extend(lp)
        while len(body) % 4:
            body.append(0)
    header = struct.pack('<i', 29) + b''.join(struct.pack('<2i', o, sz) for o, sz in dir_entries)
    pathlib.Path(path).write_bytes(header + bytes(body))


class TestCheckSpVerification(unittest.TestCase):
    def test_sp_valid_directed_progression_with_one_way_drop_keys_and_targeted_plat(self):
        layout = """
# Upper start room (z=128) -> one-way drop to mid room (z=0) with Silver key ->
# Silver-locked door -> lower lift hall (z=0) with button -> targeted plat -> exit deck (z=128)
carve((-512, -192, -256, 192), 128, 320, 'blue', sym=False)
carve((-256, -192, 0, 192), 0, 320, 'blue', sym=False)
carve((0, -64, 32, 64), 0, 160, 'blue', sym=False)
carve((32, -192, 224, 192), 0, 320, 'red', sym=False)
carve((128, -64, 224, 32), -16, 320, 'red', sym=False)
carve((224, -192, 512, 192), 128, 320, 'red', sym=False)
# Secret alcove with trigger_secret (dead-end deeper than opening)
carve((-192, 192, -128, 384), 0, 160, 'blue', sym=False)

player_start(-384, 0, 128, angle=0)
coop_spawn(-384, 96, 128, angle=0)
key('silver', -128, -96, 0)
door((0, -64, 32, 64), 0, 160, angle=-1, key='silver', sym=False)
button((40, 176, 88, 192), 32, 64, angle=90, target='exit_lift', sym=False)
plat((128, -64, 224, 32), 0, 128, targetname='exit_lift', sym=False)
trigger_secret((-192, 224, -128, 368), 0, 128)
trigger_changelevel((416, -64, 496, 64), 128, 256, next_map='e1m2')
monster('monster_army', -128, 64, 0, angle=180)
monster('monster_shambler', 384, 96, 128, angle=180)
"""
        data = _build_sp_json(layout)
        res = check.check_map(data, quiet=True, mode='sp')
        self.assertEqual(res['mode'], 'sp')
        self.assertEqual(res['sp_problems'], [])
        self.assertEqual(res['monster_problems'], [])
        self.assertEqual(res['traps'], [])
        self.assertEqual(res['pockets'], [])
        self.assertEqual(res['item_problems'], [])
        self.assertEqual(res['wiring_warnings'], [])

    def test_sp_key_behind_own_locked_door_softlock(self):
        layout = """
carve((-384, -128, 0, 128), 0, 192, 'blue', sym=False)
carve((0, -64, 32, 64), 0, 128, 'blue', sym=False)
carve((32, -128, 384, 128), 0, 192, 'red', sym=False)
player_start(-256, 0, 0)
door((0, -64, 32, 64), 0, 128, angle=-1, key='silver', sym=False)
key('silver', 160, 0, 0)
trigger_changelevel((288, -64, 352, 64), 0, 128, next_map='e1m2')
"""
        data = _build_sp_json(layout)
        res = check.check_map(data, quiet=True, mode='sp')
        joined = '\n'.join(res['sp_problems'])
        self.assertIn('silver-locked', joined)
        self.assertIn('unreachable without opening it', joined)
        self.assertIn('trigger_changelevel is unreachable', joined)

    def test_sp_missing_key_and_button_behind_own_door_softlock(self):
        layout = """
carve((-384, -128, 0, 128), 0, 192, 'blue', sym=False)
carve((0, -64, 32, 64), 0, 128, 'blue', sym=False)
carve((32, -128, 384, 128), 0, 192, 'red', sym=False)
player_start(-256, 0, 0)
# Targeted door whose button sits right behind the closed door (within 48u, must NOT pass through door!)
door((0, -64, 32, 64), 0, 128, angle=-1, targetname='gate1', sym=False)
button((48, 32, 56, 64), 32, 64, angle=90, target='gate1', sym=False)
trigger_changelevel((288, -64, 352, 64), 0, 128, next_map='e1m2')
"""
        data = _build_sp_json(layout)
        res = check.check_map(data, quiet=True, mode='sp')
        joined = '\n'.join(res['sp_problems'])
        self.assertIn("targetname='gate1'", joined)
        self.assertIn('trigger_changelevel is unreachable', joined)

        layout_nokey = """
carve((-384, -128, 0, 128), 0, 192, 'blue', sym=False)
carve((0, -64, 32, 64), 0, 128, 'blue', sym=False)
carve((32, -128, 384, 128), 0, 192, 'red', sym=False)
player_start(-256, 0, 0)
door((0, -64, 32, 64), 0, 128, angle=-1, key='gold', sym=False)
trigger_changelevel((288, -64, 352, 64), 0, 128, next_map='e1m2')
"""
        res2 = check.check_map(_build_sp_json(layout_nokey), quiet=True, mode='sp')
        self.assertIn('no item_key2 active', '\n'.join(res2['sp_problems']))

    def test_sp_trigger_counter_skill_specific_softlock(self):
        layout = """
carve((-384, -192, 0, 192), 0, 192, 'blue', sym=False)
carve((0, -64, 32, 64), 0, 128, 'blue', sym=False)
carve((32, -192, 384, 192), 0, 192, 'red', sym=False)
player_start(-256, 0, 0)
monster('monster_army', -128, -96, 0, target='arena_cnt')
monster('monster_army', -128, 96, 0, not_easy=True, target='arena_cnt')
trigger_counter(-64, 0, 64, count=2, targetname='arena_cnt', target='exit_gate')
door((0, -64, 32, 64), 0, 128, angle=-1, targetname='exit_gate', sym=False)
trigger_changelevel((256, -64, 352, 64), 0, 128, next_map='e1m2')
"""
        data = _build_sp_json(layout)
        res = check.check_map(data, quiet=True, mode='sp')
        joined = '\n'.join(res['sp_problems'])
        self.assertIn('[easy]', joined)
        self.assertIn('1/2 reachable activation', joined)
        self.assertNotIn('[normal]', joined)
        self.assertNotIn('[hard]', joined)

    def test_sp_pre_key_one_way_drop_softlock(self):
        layout = """
# Upper start room (z=128) holds Silver key; open one-way drop into lower room (z=0)
# with Silver-locked door to exit -> dropping before grabbing the key is a softlock!
carve((-512, -192, -256, 192), 128, 320, 'blue', sym=False)
carve((-256, -192, 0, 192), 0, 320, 'blue', sym=False)
carve((0, -64, 32, 64), 0, 160, 'blue', sym=False)
carve((32, -192, 320, 192), 0, 320, 'red', sym=False)
player_start(-384, -96, 128)
key('silver', -384, 96, 128)
door((0, -64, 32, 64), 0, 160, angle=-1, key='silver', sym=False)
trigger_changelevel((192, -64, 288, 64), 0, 128, next_map='e1m2')
"""
        data = _build_sp_json(layout)
        res = check.check_map(data, quiet=True, mode='sp')
        self.assertTrue(
            any('one-way drop bypasses required silver key' in p for p in res['sp_problems']),
            res['sp_problems'],
        )

    def test_sp_dead_pit_trap_flagged_while_progression_drop_allowed(self):
        layout = """
carve((-384, -192, -192, 192), 128, 320, 'blue', sym=False)
carve((-192, -192, 256, 192), 0, 320, 'blue', sym=False)
# Separate deep dead pit at z=-128 with no escape and no exit
carve((-64, 192, 64, 320), -128, 192, 'red', sym=False)
player_start(-288, 0, 128)
trigger_changelevel((160, -64, 224, 64), 0, 128, next_map='e1m2')
"""
        data = _build_sp_json(layout)
        res = check.check_map(data, quiet=True, mode='sp')
        self.assertEqual(res['sp_problems'], [])
        self.assertEqual(len(res['traps']), 1)
        self.assertEqual(res['traps'][0][0][2], -128)

    def test_sp_secret_alcove_exemptions_and_true_blind_pocket(self):
        layout = """
carve((-384, -192, 384, 192), 0, 256, 'blue', sym=False)
# 1) Secret alcove marked by trigger_secret (64 wide x 192 deep)
carve((-256, 192, -192, 384), 0, 160, 'blue', sym=False)
trigger_secret((-256, 224, -192, 368), 0, 128)
# 2) Secret alcove gated by func_door_secret (64 wide x 192 deep, no trigger_secret/item)
carve((0, 192, 64, 384), 0, 160, 'blue', sym=False)
secret_door((0, 192, 64, 208), 0, 128, angle=90, sym=False)
# 3) True empty blind pocket (64 wide x 192 deep, no secret or item)
carve((192, -384, 256, -192), 0, 160, 'red', sym=False)

player_start(-288, 0, 0)
trigger_changelevel((288, -64, 352, 64), 0, 128, next_map='e1m2')
"""
        data = _build_sp_json(layout)
        res = check.check_map(data, quiet=True, mode='sp')
        self.assertEqual(len(res['pockets']), 1, res['pockets'])
        pk = res['pockets'][0]
        self.assertLess(pk['y1'], -128)  # only the empty south dead-end is flagged

    def test_sp_monster_clearance_hull1_hull2_liquids_and_skill_overlaps(self):
        layout = """
carve((-512, -256, 512, 256), 0, 256, 'blue', sym=False)
# Low ceiling alcove (72u tall: fits hull-1 56u, blocks hull-2 88u!)
carve((-512, 256, -256, 448), 0, 72, 'blue', sym=False)
# Water pool for Rotfish
carve((256, 256, 448, 448), -96, 160, 'blue', sym=False)
liquid((256, 256, 448, 448), -96, -16, '*water_bk', sym=False)
# Lava pool for Chthon
carve((0, 256, 192, 448), -96, 256, 'red', sym=False)
liquid((0, 256, 192, 448), -96, -16, '*lava_bk', sym=False)

player_start(-384, -128, 0)
trigger_changelevel((416, -64, 480, 64), 0, 128, next_map='e1m2')

# Valid placements:
monster('monster_army', -384, 320, 0)                     # hull-1 fits in 72u alcove
monster('monster_ogre', -128, 0, 0)                       # hull-2 clear in main room
monster('monster_wizard', 128, 0, 128)                    # fly monster in mid-air
monster('monster_fish', 352, 352, -80)                    # swim monster in *water*
monster('monster_zombie', -512, 0, 48, crucified=True)    # crucified zombie embedded in wall -> skipped
monster('monster_boss', 96, 352, -64, targetname='boss1') # Chthon in lava -> exempt from lava/floor
trigger_once((-256, -64, -192, 64), 0, 128, target='boss1')
# Disjoint-skill monster swap at same spot (Easy vs Hard) -> valid!
monster('monster_knight', 256, -128, 0, skills=('easy',))
monster('monster_hell_knight', 256, -128, 0, skills=('hard',))

# Invalid placements:
monster('monster_shambler', -488, 128, 0)                 # 24u from west wall: clear in hull-1, clips hull-2!
monster('monster_dog', -320, 320, 0)                      # hull-2 (88u tall) under 72u ceiling!
monster('monster_fish', 0, -128, 0)                       # swim monster in dry air!
monster('monster_army', 128, -128, 0)                     # overlaps next grunt on shared skill!
monster('monster_army', 144, -128, 0)
"""
        data = _build_sp_json(layout)
        res = check.check_map(data, quiet=True, mode='sp')
        mp = '\n'.join(res['monster_problems'])
        self.assertIn('monster_shambler', mp)
        self.assertIn('hull-2', mp)
        self.assertIn('monster_dog', mp)
        self.assertIn('swim monster not in *water*', mp)
        self.assertIn('monsters overlap on shared skill', mp)
        # Valid ones must NOT appear in monster_problems
        self.assertNotIn('monster_ogre', mp)
        self.assertNotIn('monster_wizard', mp)
        self.assertNotIn('monster_zombie', mp)
        self.assertNotIn('monster_boss', mp)
        self.assertNotIn('monster_knight', mp)
        self.assertNotIn('monster_hell_knight', mp)

    def test_crucified_zombie_wall_backing_checks(self):
        # Valid placements: flush on wall (0u), 8u off wall (d1m3 fixed), 16u off wall (bbox flush),
        # all 4 cardinal walls, and mounted on a 45-degree chamfer prism wall.
        layout_ok = """
carve((-256, -256, 256, 256), 0, 256, 'crypt', sym=False)
chamfer((-256, -256, 256, 256), 'nw', 96, 0, 256, sym=False)
player_start(0, 0, 0)
trigger_changelevel((160, -48, 224, 48), 0, 128, next_map='e1m2')
monster('monster_zombie', -256, -64, 48, angle=0, crucified=True)
monster('monster_zombie', -259, -128, 48, angle=0, crucified=True)
monster('monster_zombie', -248, 0, 48, angle=0, crucified=True)
monster('monster_zombie', -240, 64, 48, angle=0, crucified=True)
monster('monster_zombie', 248, 0, 48, angle=180, crucified=True)
monster('monster_zombie', 0, -248, 48, angle=90, crucified=True)
monster('monster_zombie', 0, 248, 48, angle=270, crucified=True)
monster('monster_zombie', -200, 200, 48, angle=315, crucified=True)
"""
        res_ok = check.check_map(_build_sp_json(layout_ok), quiet=True, mode='sp')
        self.assertEqual(res_ok['monster_problems'], [])

        # Invalid placements: 32u off wall (d1m3 b1), 17u off wall (> 16u), wrong facing into wall,
        # mid-room floating, sky-backed wall, and origin buried >4u deep inside solid wall.
        layout_bad = """
carve((-256, -256, 256, 256), 0, 256, 'crypt', sym=False)
fill((-256, 64, -240, 128), 0, 256, 'sky', sym=False)
player_start(0, 0, 0)
trigger_changelevel((160, -48, 224, 48), 0, 128, next_map='e1m2')
monster('monster_zombie', -224, -64, 48, angle=0, crucified=True)
monster('monster_zombie', -239, 0, 48, angle=0, crucified=True)
monster('monster_zombie', -248, -128, 48, angle=180, crucified=True)
monster('monster_zombie', 0, 0, 48, angle=0, crucified=True)
monster('monster_zombie', -232, 96, 48, angle=0, crucified=True)
monster('monster_zombie', -268, -64, 48, angle=0, crucified=True)
"""
        res_bad = check.check_map(_build_sp_json(layout_bad), quiet=True, mode='sp')
        mp = res_bad['monster_problems']
        self.assertEqual(len(mp), 6, mp)
        self.assertTrue(any('#0 (crucified)' in m and '32u away' in m for m in mp), mp)
        self.assertTrue(any('#1 (crucified)' in m and '17u away' in m for m in mp), mp)
        self.assertTrue(any('#2 (crucified)' in m and 'no solid non-sky wall' in m for m in mp), mp)
        self.assertTrue(any('#3 (crucified)' in m and 'no solid non-sky wall' in m for m in mp), mp)
        self.assertTrue(any('#4 (crucified)' in m and '24u away' in m for m in mp), mp)
        self.assertTrue(any('#5 (crucified)' in m and 'buried inside solid' in m for m in mp), mp)

    def test_arena_mode_fallback_seeds_player_start_when_spawns_empty(self):
        layout = """
carve((-256, -256, 256, 256), 0, 192, 'blue', sym=False)
player_start(-128, 0, 0)
"""
        items_src = "item('item_health', 128, 0, 0, sym=False)\n"
        data = _build_sp_json(layout, items_src=items_src, mode='arena')
        res = check.check_map(data, quiet=True, mode='arena')
        self.assertGreater(len(res['env']['r0']), 0)
        self.assertEqual(res['item_problems'], [])

    def test_sp_button_with_targetname_touchable_and_remotely_triggerable(self):
        # 1) Button with targetname can still be touched directly by the player
        layout_touch = """
carve((-384, -128, 0, 128), 0, 192, 'blue', sym=False)
carve((0, -64, 32, 64), 0, 128, 'blue', sym=False)
carve((32, -128, 384, 128), 0, 192, 'red', sym=False)
player_start(-256, 0, 0)
button((-128, 112, -96, 128), 32, 64, angle=90, targetname='named_btn', target='gate1', sym=False)
door((0, -64, 32, 64), 0, 128, angle=-1, targetname='gate1', sym=False)
trigger_changelevel((288, -64, 352, 64), 0, 128, next_map='e1m2')
"""
        res = check.check_map(_build_sp_json(layout_touch), quiet=True, mode='sp')
        self.assertEqual(res['sp_problems'], [])

        # 2) Button behind closed door can still be fired remotely via its targetname
        layout_remote = """
carve((-384, -128, 0, 128), 0, 192, 'blue', sym=False)
carve((0, -64, 32, 64), 0, 128, 'blue', sym=False)
carve((32, -128, 384, 128), 0, 192, 'red', sym=False)
player_start(-256, 0, 0)
trigger_once((-192, -64, -128, 64), 0, 128, target='remote_btn')
button((192, 112, 224, 128), 32, 64, angle=90, targetname='remote_btn', target='gate1', sym=False)
door((0, -64, 32, 64), 0, 128, angle=-1, targetname='gate1', sym=False)
trigger_changelevel((288, -64, 352, 64), 0, 128, next_map='e1m2')
"""
        res2 = check.check_map(_build_sp_json(layout_remote), quiet=True, mode='sp')
        self.assertEqual(res2['sp_problems'], [])

    def test_sp_key_consumption_and_linked_double_doors(self):
        # 1) Two sequential silver doors with only 1 silver key -> softlock
        layout_seq = """
carve((-512, -128, -128, 128), 0, 192, 'blue', sym=False)
carve((-128, -64, -96, 64), 0, 128, 'blue', sym=False)
carve((-96, -128, 128, 128), 0, 192, 'blue', sym=False)
carve((128, -64, 160, 64), 0, 128, 'blue', sym=False)
carve((160, -128, 512, 128), 0, 192, 'red', sym=False)
player_start(-384, 0, 0)
key('silver', -256, 0, 0)
door((-128, -64, -96, 64), 0, 128, angle=-1, key='silver', sym=False)
door((128, -64, 160, 64), 0, 128, angle=-1, key='silver', sym=False)
trigger_changelevel((384, -64, 448, 64), 0, 128, next_map='e1m2')
"""
        res_seq = check.check_map(_build_sp_json(layout_seq), quiet=True, mode='sp')
        j_seq = '\n'.join(res_seq['sp_problems'])
        self.assertIn('2 silver-locked door(s) require 2 item_key1', j_seq)
        self.assertIn('trigger_changelevel is unreachable', j_seq)

        # 2) One silver key shared between a side closet door and the exit door -> softlock
        layout_par = """
carve((-384, -128, 0, 128), 0, 192, 'blue', sym=False)
carve((0, -64, 32, 64), 0, 128, 'blue', sym=False)
carve((32, -128, 384, 128), 0, 192, 'red', sym=False)
carve((-256, 128, -128, 160), 0, 128, 'blue', sym=False)
carve((-256, 160, -128, 288), 0, 192, 'blue', sym=False)
player_start(-256, 0, 0)
key('silver', -128, 0, 0)
door((-256, 128, -128, 160), 0, 128, angle=-1, key='silver', sym=False)
door((0, -64, 32, 64), 0, 128, angle=-1, key='silver', sym=False)
trigger_changelevel((288, -64, 352, 64), 0, 128, next_map='e1m2')
"""
        res_par = check.check_map(_build_sp_json(layout_par), quiet=True, mode='sp')
        self.assertIn('2 silver-locked door(s) require 2 item_key1', '\n'.join(res_par['sp_problems']))

        # 3) Linked double silver door (two touching halves, no dont_link) with 1 silver key -> valid
        layout_dbl = """
carve((-384, -128, 0, 128), 0, 192, 'blue', sym=False)
carve((0, -64, 32, 64), 0, 128, 'blue', sym=False)
carve((32, -128, 384, 128), 0, 192, 'red', sym=False)
player_start(-256, 0, 0)
key('silver', -128, 0, 0)
door((0, -64, 32, 0), 0, 128, angle=270, key='silver', sym=False)
door((0, 0, 32, 64), 0, 128, angle=90, key='silver', sym=False)
trigger_changelevel((288, -64, 352, 64), 0, 128, next_map='e1m2')
"""
        res_dbl = check.check_map(_build_sp_json(layout_dbl), quiet=True, mode='sp')
        self.assertEqual(res_dbl['sp_problems'], [])

        # 4) Two sequential silver doors with 2 keys (2nd key between doors) -> valid
        layout_2k = layout_seq + "\nkey('silver', 0, 0, 0)\n"
        res_2k = check.check_map(_build_sp_json(layout_2k), quiet=True, mode='sp')
        self.assertEqual(res_2k['sp_problems'], [])

    def test_sp_doors_used_as_floors_bridges_and_lifts(self):
        # 1) Closed door spanning a deep chasm acts as a walkable floor/bridge
        layout_closed_bridge = """
carve((-384, -128, -96, 128), 0, 192, 'blue', sym=False)
carve((-96, -128, 96, 128), -128, 192, 'blue', sym=False)
carve((96, -128, 384, 128), 0, 192, 'red', sym=False)
player_start(-256, 0, 0)
door((-96, -64, 96, 64), -16, 0, angle=-2, targetname='drop_bridge', sym=False)
trigger_once((-256, -64, -192, 64), 0, 128, target='drop_bridge')
trigger_changelevel((256, -64, 320, 64), 0, 128, next_map='e1m2')
"""
        res_cb = check.check_map(_build_sp_json(layout_closed_bridge), quiet=True, mode='sp')
        self.assertEqual(res_cb['sp_problems'], [])

        # 2) DOOR_START_OPEN bridge retracted at start, extends across chasm when button fires
        layout_ext_bridge = """
carve((-384, -128, -96, 128), 0, 192, 'blue', sym=False)
carve((-96, -128, 96, 128), -128, 192, 'blue', sym=False)
carve((96, -128, 384, 128), 0, 192, 'red', sym=False)
player_start(-256, 0, 0)
button((-200, 112, -168, 128), 32, 64, angle=90, target='ext_br', sym=False)
door((-96, -64, 96, 64), -16, 0, angle=180, lip=8, start_open=True, wait=-1, targetname='ext_br', sym=False)
trigger_changelevel((256, -64, 320, 64), 0, 128, next_map='e1m2')
"""
        res_eb = check.check_map(_build_sp_json(layout_ext_bridge), quiet=True, mode='sp')
        self.assertEqual(res_eb['sp_problems'], [])

        # 3) Vertical func_door (angle=-1) acting as a lift from z=0 to z=112
        layout_lift = """
carve((-384, -128, 0, 128), 0, 256, 'blue', sym=False)
carve((0, -64, 96, 64), -128, 256, 'blue', sym=False)
carve((96, -128, 384, 128), 112, 256, 'red', sym=False)
player_start(-256, 0, 0)
button((-128, 112, -96, 128), 32, 64, angle=90, target='lift_door', sym=False)
door((0, -64, 96, 64), -120, 0, angle=-1, lip=8, targetname='lift_door', sym=False)
trigger_changelevel((256, -64, 320, 64), 112, 224, next_map='e1m2')
"""
        res_lift = check.check_map(_build_sp_json(layout_lift), quiet=True, mode='sp')
        self.assertEqual(res_lift['sp_problems'], [])

    def test_sp_one_way_drop_bypasses_required_button_and_trigger(self):
        # 1) Required button on upper ledge above one-way drop -> softlock if dropped first
        layout_btn = """
carve((-512, -192, -256, 192), 128, 320, 'blue', sym=False)
carve((-256, -192, 0, 192), 0, 320, 'blue', sym=False)
carve((0, -64, 32, 64), 0, 160, 'blue', sym=False)
carve((32, -192, 320, 192), 0, 320, 'red', sym=False)
player_start(-384, -96, 128)
button((-400, 176, -368, 192), 160, 192, angle=90, target='exit_gate', sym=False)
door((0, -64, 32, 64), 0, 160, angle=-1, targetname='exit_gate', sym=False)
trigger_changelevel((192, -64, 288, 64), 0, 128, next_map='e1m2')
"""
        res_btn = check.check_map(_build_sp_json(layout_btn), quiet=True, mode='sp')
        self.assertTrue(
            any('one-way drop bypasses required func_button' in p for p in res_btn['sp_problems']),
            res_btn['sp_problems'],
        )

        # 2) Required trigger_once on upper ledge above one-way drop -> softlock if bypassed
        layout_trig = """
carve((-512, -192, -256, 192), 128, 320, 'blue', sym=False)
carve((-256, -192, 0, 192), 0, 320, 'blue', sym=False)
carve((0, -64, 32, 64), 0, 160, 'blue', sym=False)
carve((32, -192, 320, 192), 0, 320, 'red', sym=False)
player_start(-384, -96, 128)
trigger_once((-416, 96, -352, 160), 128, 224, target='exit_gate')
door((0, -64, 32, 64), 0, 160, angle=-1, targetname='exit_gate', sym=False)
trigger_changelevel((192, -64, 288, 64), 0, 128, next_map='e1m2')
"""
        res_trig = check.check_map(_build_sp_json(layout_trig), quiet=True, mode='sp')
        self.assertTrue(
            any('one-way drop bypasses required trigger_once' in p for p in res_trig['sp_problems']),
            res_trig['sp_problems'],
        )

    def test_sp_monster_closet_teleport_in_counts_as_killable(self):
        # Sealed closet holds 2 grunts + triggered teleporter into arena; killing both opens exit door.
        layout = """
carve((-384, -128, 0, 128), 0, 192, 'blue', sym=False)
carve((0, -64, 32, 64), 0, 128, 'blue', sym=False)
carve((32, -128, 384, 128), 0, 192, 'red', sym=False)
# Sealed monster closet north of main room (no walk path or LOS to player)
carve((-320, 256, -128, 384), 0, 192, 'blue', sym=False)
player_start(-256, 0, 0)
trigger_once((-192, -64, -128, 64), 0, 128, target='ambush_tele')
teleporter((-224, 288, -160, 352), 0, -96, 0, 0, 180, targetname='ambush_tele', sym=False)
monster('monster_army', -272, 304, 0, target='wave_cnt')
monster('monster_army', -192, 320, 0, target='wave_cnt')
trigger_counter(-64, 0, 64, count=2, targetname='wave_cnt', target='exit_gate')
door((0, -64, 32, 64), 0, 128, angle=-1, targetname='exit_gate', sym=False)
trigger_changelevel((288, -64, 352, 64), 0, 128, next_map='e1m2')
"""
        res = check.check_map(_build_sp_json(layout), quiet=True, mode='sp')
        self.assertEqual(res['sp_problems'], [])

        # If teleporter is PLAYER_ONLY (spawnflags=1), monsters stay trapped -> counter softlock
        layout_po = layout.replace("targetname='ambush_tele'", "targetname='ambush_tele', spawnflags=1")
        res_po = check.check_map(_build_sp_json(layout_po), quiet=True, mode='sp')
        self.assertIn('0/2 reachable activation', '\n'.join(res_po['sp_problems']))

    def test_sp_monster_standing_on_mover_not_flagged_as_hovering(self):
        layout = """
carve((-256, -128, 256, 128), 0, 256, 'blue', sym=False)
player_start(-192, 0, 0)
door((-64, -64, 64, 64), 48, 64, angle=-2, sym=False)
monster('monster_army', 0, 0, 64)
trigger_changelevel((160, -64, 224, 64), 0, 128, next_map='e1m2')
"""
        res = check.check_map(_build_sp_json(layout), quiet=True, mode='sp')
        self.assertEqual(res['monster_problems'], [])

    def test_sp_shootable_button_in_high_recessed_niche_found(self):
        # High niche (z=160..224, recessed 64u deep into north wall) hides the shootable button
        # from the >64 nearest floor cells directly underneath it, while cells across the room see it.
        layout = """
carve((-256, -384, 256, 128), 0, 256, 'blue', sym=False)
carve((-32, 128, 32, 192), 160, 224, 'blue', sym=False)
carve((256, -64, 288, 64), 0, 128, 'blue', sym=False)
carve((288, -128, 512, 128), 0, 192, 'red', sym=False)
player_start(0, -256, 0)
button((-16, 176, 16, 192), 176, 208, angle=90, health=1, target='niche_gate', sym=False)
door((256, -64, 288, 64), 0, 128, angle=-1, targetname='niche_gate', sym=False)
trigger_changelevel((416, -64, 480, 64), 0, 128, next_map='e1m2')
"""
        res = check.check_map(_build_sp_json(layout), quiet=True, mode='sp')
        self.assertEqual(res['sp_problems'], [])

    def test_sp_midair_trigger_in_drop_shaft_fires(self):
        # Upper start ledge (z=256) drops into lower room (z=0); mid-air trigger_once at z=96..128
        # spans the drop shaft with no floor inside it, opening the exit door below.
        layout = """
carve((-384, -128, -192, 128), 256, 384, 'blue', sym=False)
carve((-192, -128, 0, 128), 0, 384, 'blue', sym=False)
carve((0, -64, 32, 64), 0, 128, 'blue', sym=False)
carve((32, -128, 320, 128), 0, 192, 'red', sym=False)
player_start(-288, 0, 256)
trigger_once((-192, -128, -128, 128), 96, 128, target='shaft_gate')
door((0, -64, 32, 64), 0, 128, angle=-1, targetname='shaft_gate', sym=False)
trigger_changelevel((224, -64, 288, 64), 0, 128, next_map='e1m2')
"""
        res = check.check_map(_build_sp_json(layout), quiet=True, mode='sp')
        self.assertEqual(res['sp_problems'], [])

    def test_sp_target_plus_killtarget_emits_wiring_warning(self):
        layout = """
carve((-256, -128, 256, 128), 0, 192, 'blue', sym=False)
player_start(-192, 0, 0)
trigger_once((-128, -64, -64, 64), 0, 128, target='d1', killtarget='h1')
door((0, -64, 32, 64), 0, 128, angle=-1, targetname='d1', sym=False)
trigger_hurt((64, -64, 128, 64), 0, 64, dmg=10, targetname='h1')
trigger_changelevel((160, -64, 224, 64), 0, 128, next_map='e1m2')
"""
        res = check.check_map(_build_sp_json(layout), quiet=True, mode='sp')
        warns = '\n'.join(res['wiring_warnings'])
        self.assertIn("sets both target='d1' and killtarget='h1'", warns)
        self.assertIn('SUB_UseTargets', warns)

    def test_sp_optional_unopened_door_is_note_when_exit_reachable(self):
        # Optional side monster-closet door only triggered on Hard; exit is reachable on all skills.
        layout = """
carve((-256, -128, 256, 128), 0, 192, 'blue', sym=False)
carve((-64, 128, 64, 160), 0, 128, 'blue', sym=False)
carve((-64, 160, 64, 288), 0, 192, 'blue', sym=False)
player_start(-192, 0, 0)
trigger_once((-128, -64, -64, 64), 0, 128, target='hard_closet', skills=('hard',))
door((-64, 128, 64, 160), 0, 128, angle=-1, targetname='hard_closet', sym=False)
trigger_changelevel((160, -64, 224, 64), 0, 128, next_map='e1m2')
"""
        res = check.check_map(_build_sp_json(layout), quiet=True, mode='sp')
        self.assertEqual(res['sp_problems'], [])
        notes = '\n'.join(res['sp_notes'])
        self.assertIn('[easy/normal]', notes)
        self.assertIn("targetname='hard_closet'", notes)
        self.assertNotIn('softlock:', notes)

    def test_sp_mode_still_checks_deathmatch_spawn_clearance(self):
        layout = """
carve((-256, -128, 256, 128), 0, 192, 'blue', sym=False)
fill((-32, -32, 32, 32), 0, 64, 'crate', sym=False)
player_start(-192, 0, 0)
spawn(0, 0, 0, 0, 'dm_crate', sym=False)
trigger_changelevel((160, -64, 224, 64), 0, 128, next_map='e1m2')
"""
        res = check.check_map(_build_sp_json(layout), quiet=True, mode='sp')
        self.assertTrue(
            any('spawn dm_crate' in p and 'lacks floor/clearance' in p for p in res['problems']),
            res['problems'],
        )

    def test_sp_monster_flush_touching_prism_not_flagged_as_clipping(self):
        layout = """
carve((-256, -128, 256, 128), 0, 192, 'blue', sym=False)
# Axis-aligned prism occupying x=0..64, y=-64..64
prism([(0, -64), (64, -64), (64, 64), (0, 64)], 0, 128, sym=False)
player_start(-192, 0, 0)
# Flush-touching grunt: hull x=-32..0 touches prism x=0 exactly (0 overlap area) -> valid!
monster('monster_army', -16, 0, 0)
# Overlapping grunt: hull x=60..92 penetrates prism x=0..64 -> flagged as clipping!
monster('monster_army', 76, 0, 0)
trigger_changelevel((160, -64, 224, 64), 0, 128, next_map='e1m2')
"""
        res = check.check_map(_build_sp_json(layout), quiet=True, mode='sp')
        mp = '\n'.join(res['monster_problems'])
        self.assertNotIn('(-16,0,0)', mp)
        self.assertIn('(76,0,0)', mp)
        self.assertIn('clips prism', mp)

    def test_sp_unavoidable_corridor_and_shaft_triggers_not_flagged_as_skippable(self):
        base = """
carve((-768, -128, -512, 128), 128, 320, 'blue', sym=False)
carve((-512, -64, -256, 64), 128, 256, 'blue', sym=False)
carve((-256, -192, 0, 192), 0, 320, 'blue', sym=False)
carve((0, -64, 32, 64), 0, 128, 'blue', sym=False)
carve((32, -192, 320, 192), 0, 320, 'red', sym=False)
player_start(-640, 0, 128)
door((0, -64, 32, 64), 0, 128, angle=-1, wait=-1, targetname='gate', sym=False)
trigger_changelevel((192, -64, 288, 64), 0, 128, next_map='e1m2')
"""
        # Full-width corridor trigger before one-way drop: unavoidable -> no softlock
        res_full = check.check_map(
            _build_sp_json(base + "trigger_once((-416, -64, -352, 64), 128, 256, target='gate')\n"),
            quiet=True, mode='sp',
        )
        self.assertEqual(res_full['sp_problems'], [])

        # High mid-air trigger filling drop shaft (z=112..128, above jump height from z=0): unavoidable -> no softlock
        res_shaft = check.check_map(
            _build_sp_json(base + "trigger_once((-256, -192, 0, 192), 112, 128, target='gate')\n"),
            quiet=True, mode='sp',
        )
        self.assertEqual(res_shaft['sp_problems'], [])

        # Half-width corridor trigger before one-way drop: player can walk past -> softlock caught
        res_half = check.check_map(
            _build_sp_json(base + "trigger_once((-416, -64, -352, -16), 128, 256, target='gate')\n"),
            quiet=True, mode='sp',
        )
        self.assertTrue(
            any('one-way drop bypasses required trigger_once' in p for p in res_half['sp_problems']),
            res_half['sp_problems'],
        )

    def test_sp_door_top_floor_nodes_bridge_halves_stairs_lift_button_and_key(self):
        # 1) Two-piece bridge (two door halves meeting at x=0) + Silver key in the middle of the bridge
        pit_bridge = """
carve((-512, -128, -192, 128), 0, 256, 'blue', sym=False)
carve((-192, -128, 192, 128), -192, 256, 'blue', sym=False)
carve((192, -128, 640, 128), 0, 256, 'red', sym=False)
player_start(-400, 0, 0)
door((-192, -64, 0, 64), -16, 0, angle=90, targetname='br', wait=-1, sym=False)
door((0, -64, 192, 64), -16, 0, angle=90, targetname='br', wait=-1, sym=False)
key('silver', 0, 0, 0)
door((352, -128, 368, 128), 0, 256, angle=-1, key='silver', sym=False)
trigger_once((400, -64, 440, 64), 0, 128, target='br')
trigger_changelevel((520, -64, 600, 64), 0, 128, next_map='e1m2')
"""
        res_br = check.check_map(_build_sp_json(pit_bridge), quiet=True, mode='sp')
        self.assertEqual(res_br['sp_problems'], [])
        self.assertEqual(res_br['item_problems'], [])

        # 2) 4-step door staircase (each 16u higher up to z=80 ledge)
        stairs = """
carve((-384, -128, 0, 128), 0, 320, 'blue', sym=False)
carve((0, -128, 256, 128), 0, 320, 'blue', sym=False)
carve((256, -128, 512, 128), 80, 320, 'red', sym=False)
player_start(-256, 0, 0)
trigger_changelevel((360, -64, 440, 64), 80, 200, next_map='e1m2')
""" + "".join(
            f"door(({k * 64}, -128, {k * 64 + 64}, 128), 0, {16 * (k + 1)}, angle=90, targetname='nope', wait=-1, sym=False)\n"
            for k in range(4)
        )
        res_st = check.check_map(_build_sp_json(stairs), quiet=True, mode='sp')
        self.assertEqual(res_st['sp_problems'], [])

        # 3) Vertical func_door lift with button on shaft wall and trigger in middle of lift
        lift_base = """
carve((-384, -128, 0, 128), 0, 256, 'blue', sym=False)
carve((0, -128, 256, 128), -192, 256, 'blue', sym=False)
carve((256, -64, 512, 64), -192, -64, 'red', sym=False)
player_start(-256, 0, 0)
door((0, -128, 256, 128), -192, 0, angle=-2, targetname='lift', wait=5, sym=False)
trigger_changelevel((400, -48, 480, 48), -192, -92, next_map='e1m2')
"""
        res_btn = check.check_map(
            _build_sp_json(lift_base + "button((248, -24, 256, 24), 32, 64, angle=0, target='lift', sym=False)\n"),
            quiet=True, mode='sp',
        )
        self.assertEqual(res_btn['sp_problems'], [])
        res_trig = check.check_map(
            _build_sp_json(lift_base + "trigger_multiple((112, -32, 176, 32), 0, 64, target='lift')\n"),
            quiet=True, mode='sp',
        )
        self.assertEqual(res_trig['sp_problems'], [])

    def test_sp_linked_double_door_with_one_targetname_locks_both_halves(self):
        base = """
carve((-384, -128, 0, 128), 0, 192, 'blue', sym=False)
carve((0, -64, 32, 64), 0, 128, 'blue', sym=False)
carve((32, -128, 384, 128), 0, 192, 'red', sym=False)
player_start(-256, 0, 0)
door((0, -64, 32, 0), 0, 128, angle=270, targetname='gate', sym=False)
door((0, 0, 32, 64), 0, 128, angle=90, sym=False)
trigger_changelevel((256, -64, 352, 64), 0, 128, next_map='e1m2')
"""
        # Trigger behind the linked door: neither half should open -> softlock caught
        res_bad = check.check_map(
            _build_sp_json(base + "trigger_once((96, -64, 160, 64), 0, 128, target='gate')\n"),
            quiet=True, mode='sp',
        )
        self.assertTrue(
            any('exit trigger_changelevel is unreachable' in p for p in res_bad['sp_problems']),
            res_bad['sp_problems'],
        )
        # Trigger before the linked door: firing 'gate' unlocks both halves -> passes
        res_ok = check.check_map(
            _build_sp_json(base + "trigger_once((-160, -64, -96, 64), 0, 128, target='gate')\n"),
            quiet=True, mode='sp',
        )
        self.assertEqual(res_ok['sp_problems'], [])

    def test_sp_key_door_opened_by_trigger_does_not_require_key(self):
        layout = """
carve((-384, -128, 0, 128), 0, 192, 'blue', sym=False)
carve((0, -64, 32, 64), 0, 128, 'blue', sym=False)
carve((32, -128, 384, 128), 0, 192, 'red', sym=False)
player_start(-256, 0, 0)
door((0, -64, 32, 64), 0, 128, angle=-1, key='silver', sym=False)
trigger_once((-160, -64, -96, 64), 0, 128, target='gate')
trigger_changelevel((256, -64, 352, 64), 0, 128, next_map='e1m2')
"""
        data = _build_sp_json(layout)
        # External maps can set both key spawnflag and targetname; firing targetname opens it without a key
        for mv in data['movers']:
            if mv.get('classname') == 'func_door':
                mv.setdefault('keys', {})['targetname'] = 'gate'
        res = check.check_map(data, quiet=True, mode='sp')
        self.assertEqual(res['sp_problems'], [])

    def test_sp_optional_second_key_door_beyond_first_is_note_not_softlock(self):
        layout = """
carve((-384, -128, 0, 128), 0, 192, 'blue', sym=False)
carve((0, -64, 32, 64), 0, 128, 'blue', sym=False)
carve((32, -128, 384, 128), 0, 192, 'red', sym=False)
carve((96, 128, 224, 160), 0, 128, 'blue', sym=False)
carve((64, 160, 256, 320), 0, 192, 'red', sym=False)
player_start(-256, 0, 0)
key('silver', -128, 0, 0)
door((0, -64, 32, 64), 0, 128, angle=-1, key='silver', sym=False)
door((96, 128, 224, 160), 0, 128, angle=-1, key='silver', sym=False)
trigger_changelevel((256, -64, 352, 64), 0, 128, next_map='e1m2')
"""
        res = check.check_map(_build_sp_json(layout), quiet=True, mode='sp')
        self.assertEqual(res['sp_problems'], [])
        notes = '\n'.join(res['sp_notes'])
        self.assertIn('unreachable optional:', notes)
        self.assertIn('2 silver-locked door(s)', notes)

    def test_sp_midair_trigger_ridden_up_on_lift_and_not_touched_via_teleporter(self):
        # 1) Riding a func_plat up through a mid-shaft trigger opens the upper gate
        lift_layout = """
carve((-384, -128, 0, 128), 0, 512, 'blue', sym=False)
carve((0, -64, 128, 64), 0, 512, 'blue', sym=False)
carve((128, -64, 160, 64), 256, 384, 'blue', sym=False)
carve((160, -64, 512, 64), 256, 512, 'red', sym=False)
player_start(-256, 0, 0)
plat((0, -64, 128, 64), 0, 256, sym=False)
trigger_once((0, -64, 128, 64), 144, 160, target='gate')
door((128, -64, 160, 64), 256, 384, angle=-1, wait=-1, targetname='gate', sym=False)
trigger_changelevel((400, -48, 480, 48), 256, 356, next_map='e1m2')
"""
        res_lift = check.check_map(_build_sp_json(lift_layout), quiet=True, mode='sp')
        self.assertEqual(res_lift['sp_problems'], [])

        # 2) High overhead trigger without a lift must NOT fire via jump-up touch
        high_layout = """
carve((-384, -128, 0, 128), 0, 320, 'blue', sym=False)
carve((0, -64, 32, 64), 0, 128, 'blue', sym=False)
carve((32, -128, 384, 128), 0, 320, 'red', sym=False)
player_start(-256, 0, 0)
trigger_once((-192, -64, -128, 64), 160, 192, target='gate')
door((0, -64, 32, 64), 0, 128, angle=-1, wait=-1, targetname='gate', sym=False)
trigger_changelevel((256, -48, 336, 48), 0, 128, next_map='e1m2')
"""
        res_high = check.check_map(_build_sp_json(high_layout), quiet=True, mode='sp')
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in res_high['sp_problems']),
                        res_high['sp_problems'])

        # 3) Teleporting over a sealed room containing a required trigger must NOT touch it
        tele_layout = """
carve((-384, -128, -128, 128), 0, 192, 'blue', sym=False)
carve((-64, -128, 64, 128), 0, 192, 'blue', sym=False)
carve((128, -128, 320, 128), 0, 192, 'blue', sym=False)
carve((320, -64, 352, 64), 0, 128, 'blue', sym=False)
carve((352, -128, 576, 128), 0, 192, 'red', sym=False)
player_start(-320, 0, 0)
teleporter((-192, -64, -144, 64), 0, 224, 0, 0, 0, sym=False)
teleporter((240, 64, 288, 112), 0, -320, 0, 0, 0, sym=False)
trigger_once((-32, -64, 32, 64), 0, 128, target='gate')
door((320, -64, 352, 64), 0, 128, angle=-1, wait=-1, targetname='gate', sym=False)
trigger_changelevel((448, -48, 528, 48), 0, 128, next_map='e1m2')
"""
        res_tele = check.check_map(_build_sp_json(tele_layout), quiet=True, mode='sp')
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in res_tele['sp_problems']),
                        res_tele['sp_problems'])

    def test_sp_player_start_on_door_lift_and_not_on_unactivated_door(self):
        # 1) Player starts on a func_door lift; trigger on the lift sends it down to the exit
        lift_start = """
carve((0, -128, 256, 128), -192, 256, 'blue', sym=False)
carve((256, -64, 512, 64), -192, -64, 'red', sym=False)
player_start(128, 0, 0)
coop_spawn(64, 0, 0)
door((0, -128, 256, 128), -192, 0, angle=-2, targetname='lift', wait=-1, sym=False)
trigger_once((64, -64, 192, 64), 0, 64, target='lift')
trigger_changelevel((400, -48, 480, 48), -192, -92, next_map='e1m2')
"""
        res = check.check_map(_build_sp_json(lift_start), quiet=True, mode='sp')
        self.assertEqual(res['sp_problems'], [])
        self.assertEqual(res['traps'], [])

        # 2) Player floating above a retracted DOOR_START_OPEN bridge (not present at t=0) must NOT
        # snap onto the unactivated bridge: over a dry pit they drop into the inescapable pit, and
        # over a lava pit they fail with drops into lava/slime.
        retracted_start = """
carve((-256, -128, 0, 128), 0, 256, 'blue', sym=False)
carve((0, -128, 256, 128), -192, 256, 'blue', sym=False)
carve((256, -128, 512, 128), 0, 256, 'red', sym=False)
player_start(128, 0, 0)
door((0, -64, 256, 64), -16, 0, angle=90, spawnflags=1, targetname='ext', wait=-1, sym=False)
trigger_changelevel((400, -48, 480, 48), 0, 128, next_map='e1m2')
"""
        res_bad = check.check_map(_build_sp_json(retracted_start), quiet=True, mode='sp')
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in res_bad['sp_problems']),
                        res_bad['sp_problems'])
        self.assertEqual(len(res_bad['sp_spawn_drops']), 1)
        self.assertEqual(res_bad['sp_spawn_drops'][0]['landing_z'], -192.0)

        retracted_lava = retracted_start + "liquid((0, -128, 256, 128), -192, -144, '*lava1', sym=False)\n"
        res_lava = check.check_map(_build_sp_json(retracted_lava), quiet=True, mode='sp')
        self.assertTrue(any('drops into lava/slime' in p for p in res_lava['sp_problems']),
                        res_lava['sp_problems'])

    def test_sp_teleporter_landing_on_door_built_floor(self):
        # 1) Teleporter lands directly on an initial func_door bridge floor -> exit reachable
        layout_ok = """
carve((-512, -128, -192, 128), 0, 256, 'blue', sym=False)
carve((0, -128, 256, 128), -192, 256, 'blue', sym=False)
carve((256, -128, 640, 128), 0, 256, 'red', sym=False)
player_start(-400, 0, 0)
teleporter((-256, -64, -208, 64), 0, 128, 0, 0, 0, sym=False)
door((0, -128, 256, 128), -16, 0, angle=-2, targetname='nope', sym=False)
trigger_changelevel((520, -64, 600, 64), 0, 128, next_map='e1m2')
"""
        res_ok = check.check_map(_build_sp_json(layout_ok), quiet=True, mode='sp')
        self.assertEqual(res_ok['sp_problems'], [])

        # 2) Teleporter landing on a retracted DOOR_START_OPEN floor stays blocked until extended
        layout_retracted = """
carve((-512, -128, -192, 128), 0, 256, 'blue', sym=False)
carve((0, -128, 256, 128), -192, 256, 'blue', sym=False)
carve((256, -128, 640, 128), 0, 256, 'red', sym=False)
player_start(-400, 0, 0)
teleporter((-256, -64, -208, 64), 0, 128, 0, 0, 0, sym=False)
door((0, -64, 256, 64), -16, 0, angle=90, spawnflags=1, targetname='ext', sym=False)
trigger_changelevel((520, -64, 600, 64), 0, 128, next_map='e1m2')
"""
        res_ret = check.check_map(_build_sp_json(layout_retracted), quiet=True, mode='sp')
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in res_ret['sp_problems']),
                        res_ret['sp_problems'])

    def test_sp_bridge_killtargeted_after_crossing_stays_reachable(self):
        # 1) Crossing a func_door bridge and then destroying it via killtarget -> exit still reachable
        layout_after = """
carve((-512, -128, -192, 128), 0, 256, 'blue', sym=False)
carve((-192, -128, 192, 128), -192, 256, 'blue', sym=False)
carve((192, -128, 640, 128), 0, 256, 'red', sym=False)
player_start(-400, 0, 0)
door((-192, -64, 192, 64), -16, 0, angle=90, targetname='br', wait=-1, sym=False)
trigger_once((300, -128, 340, 128), 0, 128, killtarget='br')
trigger_changelevel((520, -64, 600, 64), 0, 128, next_map='e1m2')
"""
        res_ok = check.check_map(_build_sp_json(layout_after), quiet=True, mode='sp')
        self.assertEqual(res_ok['sp_problems'], [])
        # Only the dry pit floor at z=-192 may be trapped; the start ledge at z=0 reaches the exit
        self.assertTrue(all(n[2] < 0 for grp in res_ok['traps'] for n in grp), res_ok['traps'])

        # 2) Bridge behind a locked gate that is killed before the gate opens -> softlock
        layout_killed_early = """
carve((-512, -128, -224, 128), 0, 256, 'blue', sym=False)
carve((-224, -64, -192, 64), 0, 128, 'blue', sym=False)
carve((-192, -128, 192, 128), -192, 256, 'blue', sym=False)
carve((192, -128, 640, 128), 0, 256, 'red', sym=False)
player_start(-448, 0, 0)
trigger_once((-384, -64, -320, 64), 0, 128, target='gate')
trigger_once((-320, -64, -256, 64), 0, 128, killtarget='br')
door((-224, -64, -192, 64), 0, 128, angle=-1, targetname='gate', wait=-1, dont_link=True, sym=False)
door((-192, -64, 192, 64), -16, 0, angle=90, targetname='br', wait=-1, sym=False)
trigger_changelevel((520, -64, 600, 64), 0, 128, next_map='e1m2')
"""
        res_bad = check.check_map(_build_sp_json(layout_killed_early), quiet=True, mode='sp')
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in res_bad['sp_problems']),
                        res_bad['sp_problems'])

    def test_sp_one_key_choice_of_two_optional_closets_is_note_not_softlock(self):
        # 1) Exit needs NO key; 1 silver key with 2 parallel optional silver closets -> note, not softlock
        layout_opt = """
carve((-384, -128, 0, 128), 0, 192, 'blue', sym=False)
carve((0, -64, 384, 64), 0, 192, 'red', sym=False)
carve((-320, 128, -224, 160), 0, 128, 'blue', sym=False)
carve((-352, 160, -192, 320), 0, 192, 'red', sym=False)
carve((-160, 128, -64, 160), 0, 128, 'blue', sym=False)
carve((-176, 160, -32, 320), 0, 192, 'red', sym=False)
player_start(-256, 0, 0)
key('silver', -128, 0, 0)
door((-320, 128, -224, 160), 0, 128, angle=-1, key='silver', sym=False)
door((-160, 128, -64, 160), 0, 128, angle=-1, key='silver', sym=False)
trigger_changelevel((256, -48, 352, 48), 0, 128, next_map='e1m2')
"""
        res_opt = check.check_map(_build_sp_json(layout_opt), quiet=True, mode='sp')
        self.assertEqual(res_opt['sp_problems'], [])
        notes = '\n'.join(res_opt['sp_notes'])
        self.assertIn('unreachable optional:', notes)
        self.assertIn('2 silver-locked door(s)', notes)

        # 2) Competing parallel doors when the exit IS behind one of them -> still softlock
        layout_req = layout_opt.replace(
            "carve((0, -64, 384, 64), 0, 192, 'red', sym=False)",
            "carve((0, -64, 32, 64), 0, 128, 'blue', sym=False)\ncarve((32, -64, 384, 64), 0, 192, 'red', sym=False)",
        ).replace(
            "door((-160, 128, -64, 160), 0, 128, angle=-1, key='silver', sym=False)",
            "door((0, -64, 32, 64), 0, 128, angle=-1, key='silver', sym=False)",
        )
        res_req = check.check_map(_build_sp_json(layout_req), quiet=True, mode='sp')
        self.assertTrue(any('2 silver-locked door(s)' in p for p in res_req['sp_problems']),
                        res_req['sp_problems'])

    def test_sp_lift_ride_traced_inside_shaft(self):
        # 1) Shaft-filling trigger -> ledge -> one-way drop -> gate -> exit is unavoidable (no false softlock)
        base_drop = """
carve((-384, -64, 0, 64), 0, 512, 'blue', sym=False)
carve((0, -64, 128, 64), 0, 512, 'blue', sym=False)
carve((128, -64, 320, 64), 256, 512, 'red', sym=False)
carve((320, -64, 512, 64), 0, 512, 'red', sym=False)
carve((512, -64, 544, 64), 0, 128, 'red', sym=False)
carve((544, -64, 768, 64), 0, 192, 'red', sym=False)
player_start(-256, 0, 0)
plat((0, -64, 128, 64), 0, 256, sym=False)
door((512, -64, 544, 64), 0, 128, angle=-1, wait=-1, targetname='gate', sym=False)
trigger_changelevel((660, -48, 720, 48), 0, 100, next_map='e1m2')
"""
        res_ok = check.check_map(
            _build_sp_json(base_drop + "trigger_once((0, -64, 128, 64), 144, 160, target='gate')\n"),
            quiet=True, mode='sp',
        )
        self.assertEqual(res_ok['sp_problems'], [])

        # Control: skippable half-width trigger on upper ledge still reports one-way drop bypass
        res_skip = check.check_map(
            _build_sp_json(base_drop + "trigger_once((200, -64, 240, -24), 256, 400, target='gate')\n"),
            quiet=True, mode='sp',
        )
        self.assertTrue(any('one-way drop bypasses' in p for p in res_skip['sp_problems']),
                        res_skip['sp_problems'])

        # 2) Required trigger sealed in an unreachable room beside the shaft above the lift approach -> softlock
        layout_sealed = """
carve((-384, -64, 0, 64), 0, 128, 'blue', sym=False)
carve((0, -64, 128, 64), 0, 704, 'blue', sym=False)
carve((-256, -64, -16, 64), 192, 320, 'red', sym=False)
carve((128, -64, 384, 64), 512, 704, 'red', sym=False)
carve((384, -64, 416, 64), 512, 640, 'red', sym=False)
carve((416, -64, 640, 64), 512, 704, 'red', sym=False)
player_start(-256, 0, 0)
plat((0, -64, 128, 64), 0, 512, sym=False)
door((384, -64, 416, 64), 512, 640, angle=-1, wait=-1, targetname='gate', sym=False)
trigger_once((-64, -64, -16, 64), 192, 300, target='gate')
trigger_changelevel((540, -48, 600, 48), 512, 612, next_map='e1m2')
"""
        res_sealed = check.check_map(_build_sp_json(layout_sealed), quiet=True, mode='sp')
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in res_sealed['sp_problems']),
                        res_sealed['sp_problems'])

    def test_sp_bridge_killtargeted_before_crossing_is_softlock(self):
        base = """
carve((-512, -128, -192, 128), 0, 256, 'blue', sym=False)
carve((-192, -128, 192, 128), -192, 256, 'blue', sym=False)
carve((192, -128, 640, 128), 0, 256, 'red', sym=False)
player_start(-448, 0, 0)
door((-192, -64, 192, 64), -16, 0, angle=90, targetname='br', wait=-1, sym=False)
trigger_changelevel((520, -64, 600, 64), 0, 128, next_map='e1m2')
"""
        # 1) Full-width killtarget trigger blocking the only path to the bridge -> softlock
        res_direct = check.check_map(
            _build_sp_json(base + "trigger_once((-320, -128, -280, 128), 0, 128, killtarget='br')\n"),
            quiet=True, mode='sp',
        )
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in res_direct['sp_problems']),
                        res_direct['sp_problems'])

        # 2) Same via trigger_relay -> softlock
        res_relay = check.check_map(
            _build_sp_json(base + "trigger_once((-320, -128, -280, 128), 0, 128, target='r_kill')\n"
                                  "trigger_relay(-300, 0, 64, targetname='r_kill', killtarget='br')\n"),
            quiet=True, mode='sp',
        )
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in res_relay['sp_problems']),
                        res_relay['sp_problems'])

        # 3) Avoidable half-width killtarget trigger before the bridge -> still reachable
        res_half = check.check_map(
            _build_sp_json(base + "trigger_once((-320, -128, -280, -32), 0, 128, killtarget='br')\n"),
            quiet=True, mode='sp',
        )
        self.assertEqual(res_half['sp_problems'], [])

    def test_sp_one_way_drop_bypasses_lift_only_midshaft_trigger(self):
        # Side one-way drop into a live room gated by the same target as a lift-only mid-shaft trigger
        # (flush gate at top of lift blocks stepping off until the lift ride fires the trigger).
        layout = """
carve((-384, -128, 0, 128), 0, 512, 'blue', sym=False)
carve((0, -64, 128, 64), 0, 512, 'blue', sym=False)
carve((128, -64, 160, 64), 256, 384, 'blue', sym=False)
carve((160, -64, 512, 64), 256, 512, 'red', sym=False)
carve((-384, 128, -256, 256), -192, 256, 'blue', sym=False)
carve((-384, 256, -256, 288), -192, -64, 'blue', sym=False)
carve((-384, 288, -256, 480), -192, 64, 'red', sym=False)
player_start(-256, 0, 0)
plat((0, -64, 128, 64), 0, 256, sym=False)
door((128, -64, 160, 64), 256, 384, angle=-1, wait=-1, targetname='gate', sym=False)
door((-384, 256, -256, 288), -192, -64, angle=-1, wait=-1, targetname='gate', sym=False)
trigger_once((0, -64, 128, 64), 144, 160, target='gate')
trigger_changelevel((400, -48, 480, 48), 256, 356, next_map='e1m2')
trigger_changelevel((-360, 400, -280, 460), -192, -92, next_map='e1m3')
"""
        res = check.check_map(_build_sp_json(layout), quiet=True, mode='sp')
        self.assertTrue(any('one-way drop bypasses' in p for p in res['sp_problems']), res['sp_problems'])

    def test_sp_wait_neg1_bridge_retracted_before_crossing_is_softlock(self):
        base = """
carve((-512, -128, -192, 128), 0, 256, 'blue', sym=False)
carve((-192, -128, 192, 128), -192, 256, 'blue', sym=False)
carve((192, -128, 640, 128), 0, 256, 'red', sym=False)
player_start(-448, 0, 0)
trigger_changelevel((520, -64, 600, 64), 0, 128, next_map='e1m2')
"""
        br_perm = "door((-192, -64, 192, 64), -16, 0, angle=180, targetname='br', wait=-1, sym=False)\n"
        # 1) Full-width target trigger retracts wait=-1 bridge permanently before crossing -> softlock
        res_bad = check.check_map(
            _build_sp_json(base + br_perm + "trigger_once((-320, -128, -280, 128), 0, 128, target='br')\n"),
            quiet=True, mode='sp',
        )
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in res_bad['sp_problems']),
                        res_bad['sp_problems'])

        # 2) Same via trigger_relay -> softlock
        res_rel = check.check_map(
            _build_sp_json(base + br_perm + "trigger_once((-320, -128, -280, 128), 0, 128, target='r_br')\n"
                                            "trigger_relay(-300, 0, 64, targetname='r_br', target='br')\n"),
            quiet=True, mode='sp',
        )
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in res_rel['sp_problems']),
                        res_rel['sp_problems'])

        # 3) Retracted AFTER crossing -> still OK
        res_after = check.check_map(
            _build_sp_json(base + br_perm + "trigger_once((320, -128, 360, 128), 0, 128, target='br')\n"),
            quiet=True, mode='sp',
        )
        self.assertEqual(res_after['sp_problems'], [])

        # 4) Timed bridge (wait=3) returns after retracting -> still OK
        br_timed = "door((-192, -64, 192, 64), -16, 0, angle=180, targetname='br', wait=3, sym=False)\n"
        res_timed = check.check_map(
            _build_sp_json(base + br_timed + "trigger_once((-320, -128, -280, 128), 0, 128, target='br')\n"),
            quiet=True, mode='sp',
        )
        self.assertEqual(res_timed['sp_problems'], [])

        # 5) Trapdoor with trigger covering the entire trapdoor top itself -> still opens and drops to exit
        layout_td = """
carve((-512, -128, -192, 128), 0, 256, 'blue', sym=False)
carve((0, -128, 256, 128), -240, 256, 'blue', sym=False)
player_start(-400, 0, 0)
teleporter((-256, -64, -208, 64), 0, 128, 128, 0, 0, sym=False)
door((0, -128, 256, 128), -16, 0, angle=90, targetname='td', wait=-1, sym=False)
trigger_once((0, -128, 256, 128), 0, 64, target='td')
trigger_changelevel((60, -64, 200, 64), -240, -140, next_map='e1m2')
"""
        res_td = check.check_map(_build_sp_json(layout_td), quiet=True, mode='sp')
        self.assertEqual(res_td['sp_problems'], [])

    def test_sp_delayed_trigger_allows_crossing_bridge(self):
        base = """
carve((-512, -128, -192, 128), 0, 256, 'blue', sym=False)
carve((-192, -128, 192, 128), -192, 256, 'blue', sym=False)
carve((192, -128, 640, 128), 0, 256, 'red', sym=False)
player_start(-448, 0, 0)
trigger_changelevel((520, -64, 600, 64), 0, 128, next_map='e1m2')
door((-192, -64, 192, 64), -16, 0, angle=180, targetname='br', wait=-1, sym=False)
"""
        for extra in (
            "trigger_once((-320, -128, -280, 128), 0, 128, target='br', delay=5)\n",
            "trigger_once((-320, -128, -280, 128), 0, 128, killtarget='br', delay=5)\n",
            "trigger_once((-320, -128, -280, 128), 0, 128, target='r_br')\n"
            "trigger_relay(-300, 0, 64, targetname='r_br', target='br', delay=5)\n",
        ):
            res = check.check_map(_build_sp_json(base + extra), quiet=True, mode='sp')
            self.assertEqual(res['sp_problems'], [], extra)

    def test_sp_removed_trapdoor_teleport_and_start_drop_to_floor_below(self):
        td = """
carve((-512, -128, -192, 128), 0, 256, 'blue', sym=False)
carve((0, -128, 256, 128), -240, 256, 'blue', sym=False)
door((0, -128, 256, 128), -16, 0, angle=90, targetname='td', wait=-1, sym=False)
trigger_changelevel((60, -64, 200, 64), -240, -140, next_map='e1m2')
"""
        for label, extra in (
            ('start_kill', "player_start(128, 0, 0)\ntrigger_once((0, -128, 256, 128), 0, 64, killtarget='td')\n"),
            ('start_target', "player_start(128, 0, 0)\ntrigger_once((0, -128, 256, 128), 0, 64, target='td')\n"),
            ('tele_on_kill', "player_start(-400, 0, 0)\nteleporter((-256, -64, -208, 64), 0, 128, 128, 0, 0, sym=False)\n"
                             "trigger_once((0, -128, 256, 128), 0, 64, killtarget='td')\n"),
            ('tele_pre_target', "player_start(-400, 0, 0)\nteleporter((-256, -64, -208, 64), 0, 128, 128, 0, 0, sym=False)\n"
                                "trigger_once((-340, -128, -300, 128), 0, 64, target='td')\n"),
            ('tele_pre_kill', "player_start(-400, 0, 0)\nteleporter((-256, -64, -208, 64), 0, 128, 128, 0, 0, sym=False)\n"
                              "trigger_once((-340, -128, -300, 128), 0, 64, killtarget='td')\n"),
        ):
            res = check.check_map(_build_sp_json(td + extra), quiet=True, mode='sp')
            self.assertEqual(res['sp_problems'], [], label)

        # Negative control: trapdoor never opened -> still softlock
        res_bad = check.check_map(
            _build_sp_json(td + "player_start(-400, 0, 0)\nteleporter((-256, -64, -208, 64), 0, 128, 128, 0, 0, sym=False)\n"),
            quiet=True, mode='sp',
        )
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in res_bad['sp_problems']),
                        res_bad['sp_problems'])

    def test_sp_rising_door_lift_approach_trigger_boarding_window(self):
        lift = """
carve((-512, -128, 0, 128), 0, 512, 'blue', sym=False)
carve((0, -64, 128, 64), 0, 512, 'blue', sym=False)
carve((128, -128, 512, 128), 256, 512, 'red', sym=False)
player_start(-448, 0, 0)
trigger_changelevel((400, -64, 480, 64), 256, 356, next_map='e1m2')
"""
        dl = "door((0, -64, 128, 64), -248, 8, angle=-1, lip=8, wait=-1, targetname='lf', sym=False)\n"
        # Trigger 20u and 40u in front of rising door-lift -> player can still step/jump on as it rises
        for trig in (
            "trigger_once((-40, -128, -20, 128), 0, 72, target='lf')\n",
            "trigger_once((-60, -128, -40, 128), 0, 72, target='lf')\n",
        ):
            res = check.check_map(_build_sp_json(lift + dl + trig), quiet=True, mode='sp')
            self.assertEqual(res['sp_problems'], [], trig)

        # Negative control 1: trigger 200u back -> lift rises out of jump reach before arrival -> softlock
        res_far = check.check_map(
            _build_sp_json(lift + dl + "trigger_once((-220, -128, -200, 128), 0, 72, target='lf')\n"),
            quiet=True, mode='sp',
        )
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in res_far['sp_problems']),
                        res_far['sp_problems'])

        # Negative control 2: fast lift (speed=400) triggered 40u away -> rises past jump reach -> softlock
        dl_fast = "door((0, -64, 128, 64), -248, 8, angle=-1, lip=8, wait=-1, speed=400, targetname='lf', sym=False)\n"
        res_fast = check.check_map(
            _build_sp_json(lift + dl_fast + "trigger_once((-60, -128, -40, 128), 0, 72, target='lf')\n"),
            quiet=True, mode='sp',
        )
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in res_fast['sp_problems']),
                        res_fast['sp_problems'])

    def test_sp_unified_timing_short_delay_below_floor_lift_slow_bridge_and_ferry(self):
        # 1) Short-delay killtarget/target triggers (direct, relay, chained) vs long-enough delays
        br_base = """
carve((-512, -128, -192, 128), 0, 256, 'blue', sym=False)
carve((-192, -128, 192, 128), -192, 256, 'blue', sym=False)
carve((192, -128, 640, 128), 0, 256, 'red', sym=False)
player_start(-448, 0, 0)
trigger_changelevel((520, -64, 600, 64), 0, 128, next_map='e1m2')
door((-192, -64, 192, 64), -16, 0, angle=180, targetname='br', wait=-1, sym=False)
"""
        for nm, extra in (
            ('kill_0.1', "trigger_once((-320, -128, -280, 128), 0, 128, killtarget='br', delay=0.1)\n"),
            ('kill_0.5', "trigger_once((-320, -128, -280, 128), 0, 128, killtarget='br', delay=0.5)\n"),
            ('target_0.5', "trigger_once((-320, -128, -280, 128), 0, 128, target='br', delay=0.5)\n"),
            ('relay_0.2', "trigger_once((-320, -128, -280, 128), 0, 128, target='r_br')\n"
                          "trigger_relay(-300, 0, 64, targetname='r_br', killtarget='br', delay=0.2)\n"),
            ('chain_0.4', "trigger_once((-320, -128, -280, 128), 0, 128, target='r_br', delay=0.2)\n"
                          "trigger_relay(-300, 0, 64, targetname='r_br', killtarget='br', delay=0.2)\n"),
        ):
            res = check.check_map(_build_sp_json(br_base + extra), quiet=True, mode='sp')
            self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in res['sp_problems']),
                            (nm, res['sp_problems']))

        for nm, extra in (
            ('kill_2.0', "trigger_once((-320, -128, -280, 128), 0, 128, killtarget='br', delay=2.0)\n"),
            ('target_2.0', "trigger_once((-320, -128, -280, 128), 0, 128, target='br', delay=2.0)\n"),
            ('chain_2.0', "trigger_once((-320, -128, -280, 128), 0, 128, target='r_br', delay=1.0)\n"
                          "trigger_relay(-300, 0, 64, targetname='r_br', killtarget='br', delay=1.0)\n"),
        ):
            res = check.check_map(_build_sp_json(br_base + extra), quiet=True, mode='sp')
            self.assertEqual(res['sp_problems'], [], (nm, res['sp_problems']))

        # Delayed bridge trigger allowing one-way crossing but stranding return trip -> softlock
        br_ret = """
carve((-640, -128, -192, 128), 0, 256, 'blue', sym=False)
carve((-192, -128, 192, 128), -192, 256, 'blue', sym=False)
carve((192, -128, 640, 128), 0, 256, 'red', sym=False)
carve((-640, 128, -512, 160), 0, 128, 'blue', sym=False)
carve((-640, 160, -512, 448), 0, 192, 'red', sym=False)
player_start(-576, 0, 0)
door((-640, 128, -512, 160), 0, 128, angle=-1, key='silver', sym=False)
trigger_changelevel((-620, 360, -540, 420), 0, 100, next_map='e1m2')
door((-192, -64, 192, 64), -16, 0, angle=180, targetname='br', wait=-1, sym=False)
key('silver', 440, 0, 0)
trigger_once((-320, -128, -280, 128), 0, 128, killtarget='br', delay=2.0)
"""
        res_ret = check.check_map(_build_sp_json(br_ret), quiet=True, mode='sp')
        self.assertTrue(any('return-trip stranding' in p for p in res_ret['sp_problems']), res_ret['sp_problems'])

        # 2) Below-floor wait=-1 rising lift (top starts 120u below approach floor at 100 u/s -> +1.2s window)
        sub_lift = """
carve((-768, -128, 0, 128), 0, 512, 'blue', sym=False)
carve((0, -64, 128, 64), -240, 512, 'blue', sym=False)
carve((128, -128, 512, 128), 256, 512, 'red', sym=False)
player_start(-704, 0, 0)
trigger_changelevel((400, -64, 480, 64), 256, 356, next_map='e1m2')
door((0, -64, 128, 64), -504, -120, angle=-1, lip=8, wait=-1, speed=100, targetname='lf', sym=False)
"""
        for nm, trig in (
            ('below_200', "trigger_once((-220, -128, -200, 128), 0, 72, target='lf')\n"),
            ('below_400', "trigger_once((-420, -128, -400, 128), 0, 72, target='lf')\n"),
            ('below_600_d1', "trigger_once((-620, -128, -600, 128), 0, 72, target='lf', delay=1.0)\n"),
        ):
            res = check.check_map(_build_sp_json(sub_lift + trig), quiet=True, mode='sp')
            self.assertEqual(res['sp_problems'], [], (nm, res['sp_problems']))
        res_sub_far = check.check_map(
            _build_sp_json(sub_lift + "trigger_once((-620, -128, -600, 128), 0, 72, target='lf')\n"),
            quiet=True, mode='sp',
        )
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in res_sub_far['sp_problems']),
                        res_sub_far['sp_problems'])

        # 3) Slow-retracting horizontal bridges (speed=30): longitudinal (angle=180) & sideways (angle=90)
        slow_long = """
carve((-512, -128, -192, 128), 0, 256, 'blue', sym=False)
carve((-192, -128, 192, 128), -192, 256, 'blue', sym=False)
carve((192, -128, 640, 128), 0, 256, 'red', sym=False)
player_start(-448, 0, 0)
trigger_changelevel((520, -64, 600, 64), 0, 128, next_map='e1m2')
door((-192, -64, 192, 64), -16, 0, angle=180, targetname='br', wait=-1, speed=30, sym=False)
trigger_once((-320, -128, -280, 128), 0, 128, target='br')
"""
        self.assertEqual(check.check_map(_build_sp_json(slow_long), quiet=True, mode='sp')['sp_problems'], [])

        side_base = """
carve((-512, -128, -192, 128), 0, 256, 'blue', sym=False)
carve((-192, -64, 192, 64), -192, 256, 'blue', sym=False)
carve((192, -128, 640, 128), 0, 256, 'red', sym=False)
player_start(-448, 0, 0)
trigger_changelevel((520, -64, 600, 64), 0, 128, next_map='e1m2')
trigger_once((-320, -128, -280, 128), 0, 128, target='br')
"""
        res_side_ok = check.check_map(
            _build_sp_json(side_base + "door((-192, -64, 192, 80), -16, 0, angle=90, targetname='br', wait=-1, speed=30, sym=False)\n"),
            quiet=True, mode='sp',
        )
        self.assertEqual(res_side_ok['sp_problems'], [], res_side_ok['sp_problems'])
        res_side_bad = check.check_map(
            _build_sp_json(side_base + "door((-192, -64, 192, 80), -16, 0, angle=90, targetname='br', wait=-1, speed=100, sym=False)\n"),
            quiet=True, mode='sp',
        )
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in res_side_bad['sp_problems']),
                        res_side_bad['sp_problems'])

        # 4) func_door ferry platform triggered 20-40u ahead vs fast/far controls & return-trip stranding
        ferry_base = """
carve((-768, -128, 0, 128), 0, 256, 'blue', sym=False)
carve((0, -128, 512, 128), -192, 256, 'blue', sym=False)
carve((512, -128, 896, 128), 0, 256, 'red', sym=False)
player_start(-704, 0, 0)
trigger_changelevel((768, -64, 848, 64), 0, 128, next_map='e1m2')
"""
        ferry_100 = "door((0, -64, 256, 64), -16, 0, angle=0, lip=8, wait=-1, speed=100, targetname='fy', sym=False)\n"
        ferry_400 = "door((0, -64, 256, 64), -16, 0, angle=0, lip=8, wait=-1, speed=400, targetname='fy', sym=False)\n"
        for nm, fd, trig in (
            ('ferry_20', ferry_100, "trigger_once((-40, -128, -20, 128), 0, 72, target='fy')\n"),
            ('ferry_40', ferry_100, "trigger_once((-60, -128, -40, 128), 0, 72, target='fy')\n"),
            ('ferry_600_d2', ferry_100, "trigger_once((-620, -128, -600, 128), 0, 72, target='fy', delay=2.0)\n"),
        ):
            res = check.check_map(_build_sp_json(ferry_base + fd + trig), quiet=True, mode='sp')
            self.assertEqual(res['sp_problems'], [], (nm, res['sp_problems']))
        for nm, fd, trig in (
            ('ferry_fast_40', ferry_400, "trigger_once((-60, -128, -40, 128), 0, 72, target='fy')\n"),
            ('ferry_far_600', ferry_100, "trigger_once((-620, -128, -600, 128), 0, 72, target='fy')\n"),
        ):
            res = check.check_map(_build_sp_json(ferry_base + fd + trig), quiet=True, mode='sp')
            self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in res['sp_problems']),
                            (nm, res['sp_problems']))

        ferry_ret = """
carve((-512, -128, 0, 128), 0, 256, 'blue', sym=False)
carve((0, -128, 512, 128), -192, 256, 'blue', sym=False)
carve((512, -128, 896, 128), 0, 256, 'red', sym=False)
carve((-512, 128, -384, 160), 0, 128, 'blue', sym=False)
carve((-512, 160, -384, 448), 0, 192, 'red', sym=False)
player_start(-448, 0, 0)
door((-512, 128, -384, 160), 0, 128, angle=-1, key='silver', sym=False)
trigger_changelevel((-492, 360, -412, 420), 0, 100, next_map='e1m2')
door((0, -64, 256, 64), -16, 0, angle=0, lip=8, wait=-1, speed=100, targetname='fy', sym=False)
trigger_once((-60, -128, -40, 128), 0, 72, target='fy')
key('silver', 700, 0, 0)
"""
        res_fret = check.check_map(_build_sp_json(ferry_ret), quiet=True, mode='sp')
        self.assertTrue(any('return-trip stranding' in p for p in res_fret['sp_problems']), res_fret['sp_problems'])

    def test_sp_delayed_bridge_trigger_before_button_opened_gate(self):
        gated = """
carve((-512, -128, -224, 128), 0, 256, 'blue', sym=False)
carve((-224, -64, -192, 64), 0, 128, 'blue', sym=False)
carve((-192, -128, 192, 128), -192, 256, 'blue', sym=False)
carve((192, -128, 640, 128), 0, 256, 'red', sym=False)
player_start(-448, 0, 0)
button((-512, -32, -504, 32), 32, 64, angle=180, target='gate', wait=-1, sym=False)
door((-224, -64, -192, 64), 0, 128, angle=-1, targetname='gate', wait=-1, dont_link=True, sym=False)
door((-192, -64, 192, 64), -16, 0, angle=180, targetname='br', wait=-1, sym=False)
trigger_changelevel((520, -64, 600, 64), 0, 128, next_map='e1m2')
"""
        # Long-enough delayed triggers before the button-opened gate -> press button, open gate, cross -> OK
        for nm, extra in (
            ('kill_5', "trigger_once((-320, -128, -280, 128), 0, 128, killtarget='br', delay=5)\n"),
            ('target_5', "trigger_once((-320, -128, -280, 128), 0, 128, target='br', delay=5)\n"),
            ('relay_kill_5', "trigger_once((-320, -128, -280, 128), 0, 128, target='r_br')\n"
                             "trigger_relay(-300, 0, 64, targetname='r_br', killtarget='br', delay=5)\n"),
            ('relay_target_5', "trigger_once((-320, -128, -280, 128), 0, 128, target='r_br')\n"
                               "trigger_relay(-300, 0, 64, targetname='r_br', target='br', delay=5)\n"),
        ):
            res = check.check_map(_build_sp_json(gated + extra), quiet=True, mode='sp')
            self.assertEqual(res['sp_problems'], [], (nm, res['sp_problems']))

        # Short-delay triggers before the button-opened gate -> too short to cross -> softlock
        for nm, extra in (
            ('kill_0.2', "trigger_once((-320, -128, -280, 128), 0, 128, killtarget='br', delay=0.2)\n"),
            ('target_0.2', "trigger_once((-320, -128, -280, 128), 0, 128, target='br', delay=0.2)\n"),
            ('relay_kill_0.2', "trigger_once((-320, -128, -280, 128), 0, 128, target='r_br')\n"
                               "trigger_relay(-300, 0, 64, targetname='r_br', killtarget='br', delay=0.2)\n"),
        ):
            res = check.check_map(_build_sp_json(gated + extra), quiet=True, mode='sp')
            self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in res['sp_problems']),
                            (nm, res['sp_problems']))

    def test_sp_multi_bridge_island_and_short_hop_timing(self):
        # 1) One delayed trigger removes two bridges separated by a static island
        two_br = """
carve((-512, -128, -192, 128), 0, 256, 'blue', sym=False)
carve((-192, -128, 192, 128), -192, 256, 'blue', sym=False)
carve((192, -128, 320, 128), 0, 256, 'red', sym=False)
carve((320, -128, 704, 128), -192, 256, 'blue', sym=False)
carve((704, -128, 1152, 128), 0, 256, 'red', sym=False)
player_start(-448, 0, 0)
trigger_changelevel((1040, -64, 1120, 64), 0, 128, next_map='e1m2')
door((-192, -64, 192, 64), -16, 0, angle=180, targetname='br', wait=-1, sym=False)
door((320, -64, 704, 64), -16, 0, angle=180, targetname='br', wait=-1, sym=False)
"""
        for kind in ('killtarget', 'target'):
            res_ok = check.check_map(
                _build_sp_json(two_br + f"trigger_once((-320, -128, -280, 128), 0, 128, {kind}='br', delay=5)\n"),
                quiet=True, mode='sp',
            )
            self.assertEqual(res_ok['sp_problems'], [], (kind, 'd=5', res_ok['sp_problems']))
            res_bad = check.check_map(
                _build_sp_json(two_br + f"trigger_once((-320, -128, -280, 128), 0, 128, {kind}='br', delay=1.6)\n"),
                quiet=True, mode='sp',
            )
            self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in res_bad['sp_problems']),
                            (kind, 'd=1.6', res_bad['sp_problems']))
            self.assertFalse(any('return-trip stranding' in p for p in res_bad['sp_problems']),
                             (kind, 'd=1.6', res_bad['sp_problems']))

        # 2) Short-hop landing off a retracting first bridge onto a static island continues to time a second bridge
        hop_two = """
carve((-512, -128, -192, 128), 0, 256, 'blue', sym=False)
carve((-192, -128, 192, 128), -192, 256, 'blue', sym=False)
carve((192, -128, 320, 128), 0, 256, 'red', sym=False)
carve((320, -128, 704, 128), -192, 256, 'blue', sym=False)
carve((704, -128, 1152, 128), 0, 256, 'red', sym=False)
player_start(-448, 0, 0)
trigger_changelevel((1040, -64, 1120, 64), 0, 128, next_map='e1m2')
door((-192, -64, 192, 64), -16, 0, angle=180, speed=60, targetname='br1', wait=-1, sym=False)
door((320, -64, 704, 64), -16, 0, angle=180, targetname='br2', wait=-1, sym=False)
trigger_once((-240, -128, -216, 128), 0, 128, target='both')
trigger_relay(-240, 0, 64, targetname='both', target='br1', delay=0)
"""
        res_hop_ok = check.check_map(
            _build_sp_json(hop_two + "trigger_relay(-240, 32, 64, targetname='both', killtarget='br2', delay=4.5)\n"),
            quiet=True, mode='sp',
        )
        self.assertEqual(res_hop_ok['sp_problems'], [], res_hop_ok['sp_problems'])
        res_hop_bad = check.check_map(
            _build_sp_json(hop_two + "trigger_relay(-240, 32, 64, targetname='both', killtarget='br2', delay=2.0)\n"),
            quiet=True, mode='sp',
        )
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in res_hop_bad['sp_problems']),
                        res_hop_bad['sp_problems'])
        self.assertFalse(any('return-trip stranding' in p for p in res_hop_bad['sp_problems']),
                         res_hop_bad['sp_problems'])

    def test_sp_items_and_triggers_across_removed_bridge_are_not_kept(self):
        hub = """
carve((-640, -128, -192, 128), 0, 256, 'blue', sym=False)
carve((-192, -128, 192, 128), -192, 256, 'blue', sym=False)
carve((192, -128, 640, 128), 0, 256, 'red', sym=False)
carve((-640, 128, -512, 160), 0, 128, 'blue', sym=False)
carve((-640, 160, -512, 448), 0, 192, 'red', sym=False)
player_start(-576, 0, 0)
trigger_changelevel((-620, 360, -540, 420), 0, 100, next_map='e1m2')
door((-192, -64, 192, 64), -16, 0, angle=180, targetname='br', wait=-1, sym=False)
"""
        sil = "door((-640, 128, -512, 160), 0, 128, angle=-1, key='silver', sym=False)\nkey('silver', 400, 0, 0)\n"
        gate = ("door((-640, 128, -512, 160), 0, 128, angle=-1, wait=-1, targetname='gate', sym=False)\n"
                "trigger_once((400, -64, 460, 64), 0, 100, target='gate')\n")
        for nm, trig in (
            ('kill', "trigger_once((-320, -128, -280, 128), 0, 128, killtarget='br')\n"),
            ('target', "trigger_once((-320, -128, -280, 128), 0, 128, target='br')\n"),
        ):
            res_k = check.check_map(_build_sp_json(hub + sil + trig), quiet=True, mode='sp')
            self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in res_k['sp_problems']),
                            (nm, 'key', res_k['sp_problems']))
            res_g = check.check_map(_build_sp_json(hub + gate + trig), quiet=True, mode='sp')
            self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in res_g['sp_problems']),
                            (nm, 'gate', res_g['sp_problems']))

        # Positive control: bridge stays -> key across bridge opens exit door on start side
        res_ok = check.check_map(_build_sp_json(hub + sil), quiet=True, mode='sp')
        self.assertEqual(res_ok['sp_problems'], [])

    def test_sp_kill_trigger_on_bridge_cuts_past_trigger_and_allows_gated_alt_path(self):
        base = """
carve((-512, -128, -192, 128), 0, 256, 'blue', sym=False)
carve((-192, -128, 192, 128), -192, 256, 'blue', sym=False)
carve((192, -128, 640, 128), 0, 256, 'red', sym=False)
player_start(-448, 0, 0)
trigger_changelevel((520, -64, 600, 64), 0, 128, next_map='e1m2')
door((-192, -64, 192, 64), -16, 0, angle=180, targetname='br', wait=-1, sym=False)
"""
        # Kill triggers near the start or middle of a 384u bridge remove the rest -> softlock
        for nm, x0, x1 in (
            ('near_end', -192, -140),
            ('whole_bridge', -192, 192),
            ('60u_in', -132, -100),
            ('ledge_lip', -200, -150),
        ):
            res = check.check_map(
                _build_sp_json(base + f"trigger_once(({x0}, -128, {x1}, 128), 0, 128, killtarget='br')\n"),
                quiet=True, mode='sp',
            )
            self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in res['sp_problems']),
                            (nm, res['sp_problems']))

        # Kill trigger on the last 90u of the bridge can be cleared with a running jump -> OK
        res_jump = check.check_map(
            _build_sp_json(base + "trigger_once((100, -128, 140, 128), 0, 128, killtarget='br')\n"),
            quiet=True, mode='sp',
        )
        self.assertEqual(res_jump['sp_problems'], [])

        # Short path has killer/retractor trigger, long path behind button-opened gate -> OK
        alt = """
carve((-800, -128, -672, 384), 0, 256, 'blue', sym=False)
carve((-672, -128, -320, -32), 0, 128, 'blue', sym=False)
carve((-672, 256, -320, 384), 0, 128, 'blue', sym=False)
carve((-320, -128, -192, 384), 0, 256, 'blue', sym=False)
carve((-192, -128, 192, 128), -192, 256, 'blue', sym=False)
carve((192, -128, 640, 128), 0, 256, 'red', sym=False)
player_start(-760, 0, 0)
button((-800, -32, -792, 32), 32, 64, angle=180, target='g', wait=-1, sym=False)
door((-496, 256, -464, 384), 0, 128, angle=-1, wait=-1, targetname='g', sym=False)
door((-192, -64, 192, 64), -16, 0, angle=180, targetname='br', wait=-1, sym=False)
trigger_changelevel((520, -64, 600, 64), 0, 128, next_map='e1m2')
"""
        for nm, trig in (
            ('kill', "trigger_once((-500, -128, -460, -32), 0, 128, killtarget='br')\n"),
            ('target', "trigger_once((-500, -128, -460, -32), 0, 128, target='br')\n"),
        ):
            res_alt = check.check_map(_build_sp_json(alt + trig), quiet=True, mode='sp')
            self.assertEqual(res_alt['sp_problems'], [], (nm, res_alt['sp_problems']))

    def test_sp_kill_trigger_on_bridge_drops_post_trigger_key_and_gate_trigger(self):
        hub = """
carve((-640, -128, -192, 128), 0, 256, 'blue', sym=False)
carve((-192, -128, 192, 128), -192, 256, 'blue', sym=False)
carve((192, -128, 640, 128), 0, 256, 'red', sym=False)
carve((-640, 128, -512, 160), 0, 128, 'blue', sym=False)
carve((-640, 160, -512, 448), 0, 192, 'red', sym=False)
player_start(-576, 0, 0)
trigger_changelevel((-620, 360, -540, 420), 0, 100, next_map='e1m2')
door((-192, -64, 192, 64), -16, 0, angle=180, targetname='br', wait=-1, sym=False)
"""
        kt = "trigger_once((-100, -128, -60, 128), 0, 128, killtarget='br')\n"
        sil_door = "door((-640, 128, -512, 160), 0, 128, angle=-1, key='silver', sym=False)\n"
        # Keys on the vanished bridge past the kill trigger (even within 288u jump range) -> softlock
        for kx in (0, 100, 180):
            res = check.check_map(
                _build_sp_json(hub + sil_door + f"key('silver', {kx}, 0, 0)\n" + kt),
                quiet=True, mode='sp',
            )
            self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in res['sp_problems']),
                            (kx, res['sp_problems']))

        # Gate trigger on the vanished bridge past the kill trigger -> softlock (cannot fall into dead pit and return)
        gate_post = (
            "door((-640, 128, -512, 160), 0, 128, angle=-1, wait=-1, targetname='gate', sym=False)\n"
            "trigger_once((0, -128, 40, 128), 0, 100, target='gate')\n"
        )
        res_gate = check.check_map(_build_sp_json(hub + gate_post + kt), quiet=True, mode='sp')
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in res_gate['sp_problems']),
                        res_gate['sp_problems'])

        # Positive controls: key placed before the kill trigger, or no kill trigger at all -> OK
        res_before = check.check_map(
            _build_sp_json(hub + sil_door + "key('silver', -150, 0, 0)\n" + kt),
            quiet=True, mode='sp',
        )
        self.assertEqual(res_before['sp_problems'], [])
        res_ctrl = check.check_map(
            _build_sp_json(hub + sil_door + "key('silver', 0, 0, 0)\n"),
            quiet=True, mode='sp',
        )
        self.assertEqual(res_ctrl['sp_problems'], [])

    def test_sp_elevated_spawn_drops_gravity_water_and_invalid_guards(self):
        # 1) Tall dry drop (400u) at default sv_gravity=800 vs e1m8 auto-gravity (100) vs explicit gravity=100
        tall_drop = """
carve((-256, -128, 512, 128), 0, 512, 'blue', sym=False)
player_start(-128, 0, 400)
coop_spawn(-64, 0, 400)
player_start2(0, 0, 400)
trigger_changelevel((384, -64, 464, 64), 0, 128, next_map='e1m2')
"""
        d_tall = _build_sp_json(tall_drop)
        # Default sv_gravity=800: 400u dry drop resolves cleanly and notes 5 HP Quake 1 fall damage
        res_800 = check.check_map(d_tall, quiet=True, mode='sp')
        self.assertEqual(res_800['sp_problems'], [])
        self.assertEqual(res_800['sp_gravity'], 800.0)
        self.assertEqual(len(res_800['sp_spawn_drops']), 3)
        self.assertEqual(res_800['sp_spawn_drops'][0]['drop'], 400.0)
        self.assertEqual(res_800['sp_spawn_drops'][0]['fall_damage'], 5)
        self.assertFalse(res_800['sp_spawn_drops'][0]['in_water'])
        self.assertTrue(any('5 HP Quake 1 fall damage' in n for n in res_800['sp_notes']), res_800['sp_notes'])

        # e1m8 map_name auto-selects sv_gravity=100 -> 0 fall damage (~283 u/s)
        res_e1m8 = check.check_map(d_tall, quiet=True, mode='sp', map_name='e1m8')
        self.assertEqual(res_e1m8['sp_problems'], [])
        self.assertEqual(res_e1m8['sp_gravity'], 100.0)
        self.assertEqual(res_e1m8['sp_spawn_drops'][0]['fall_damage'], 0)
        self.assertTrue(any('sv_gravity=100; 0 fall damage' in n for n in res_e1m8['sp_notes']), res_e1m8['sp_notes'])

        # Vanilla progs ignore JSON/worldspawn gravity keys (world.qc forces 800 outside e1m8);
        # only explicit gravity override or e1m8 changes effective sv_gravity.
        d_lowg = dict(d_tall, gravity=100)
        res_lowg = check.check_map(d_lowg, quiet=True, mode='sp')
        self.assertEqual(res_lowg['sp_problems'], [])
        self.assertEqual(res_lowg['sp_gravity'], 800.0)
        self.assertEqual(res_lowg['sp_spawn_drops'][0]['fall_damage'], 5)

        res_ovr = check.check_map(d_tall, quiet=True, mode='sp', gravity=100)
        self.assertEqual(res_ovr['sp_gravity'], 100.0)
        self.assertEqual(res_ovr['sp_spawn_drops'][0]['fall_damage'], 0)

        # Small 8u drop stays quiet in sp_notes (matching vprofile's SP_DROP_NOTE_MIN=64u threshold)
        small_drop = """
carve((-256, -128, 512, 128), 0, 256, 'blue', sym=False)
player_start(-128, 0, 8)
trigger_changelevel((384, -64, 464, 64), 0, 128, next_map='e1m2')
"""
        res_small = check.check_map(_build_sp_json(small_drop), quiet=True, mode='sp')
        self.assertEqual(res_small['sp_problems'], [])
        self.assertEqual(len(res_small['sp_spawn_drops']), 1)
        self.assertEqual(res_small['sp_spawn_drops'][0]['drop'], 8.0)
        self.assertEqual(res_small['sp_notes'], [])

        # 2) Elevated drop (400u) from dry air into a *water* pool at sv_gravity=800 -> 0 fall damage,
        # NOT flagged as submerged, and player swims out to reach the exit
        water_drop = """
carve((-256, -128, 64, 128), 0, 512, 'blue', sym=False)
carve((64, -128, 512, 128), 96, 512, 'red', sym=False)
liquid((-256, -128, 64, 128), 0, 128, '*water1', sym=False)
player_start(-128, 0, 400)
trigger_changelevel((384, -64, 464, 64), 96, 224, next_map='e1m2')
"""
        res_w = check.check_map(_build_sp_json(water_drop), quiet=True, mode='sp')
        self.assertEqual(res_w['sp_problems'], [])
        self.assertEqual(len(res_w['sp_spawn_drops']), 1)
        self.assertTrue(res_w['sp_spawn_drops'][0]['in_water'])
        self.assertEqual(res_w['sp_spawn_drops'][0]['fall_damage'], 0)
        self.assertTrue(any('into water' in n and '0 fall damage' in n for n in res_w['sp_notes']), res_w['sp_notes'])

        # 3) Mid-air water curtain above dry floor must NOT falsely count as a water-cushioned landing
        curtain_drop = """
carve((-256, -128, 512, 128), 0, 512, 'blue', sym=False)
liquid((-256, -128, 0, 128), 256, 320, '*water1', sym=False)
player_start(-128, 0, 400)
trigger_changelevel((384, -64, 464, 64), 0, 128, next_map='e1m2')
"""
        res_curt = check.check_map(_build_sp_json(curtain_drop), quiet=True, mode='sp')
        self.assertEqual(res_curt['sp_problems'], [])
        self.assertFalse(res_curt['sp_spawn_drops'][0]['in_water'])
        self.assertEqual(res_curt['sp_spawn_drops'][0]['fall_damage'], 5)

        # 3b) Water touching only an edge footprint cell (center on dry floor) must NOT mark in_water
        edge_water_drop = """
carve((-256, -128, 512, 128), 0, 512, 'blue', sym=False)
liquid((-256, -128, 0, 128), 0, 128, '*water1', sym=False)
player_start(8, 0, 400)
trigger_changelevel((384, -64, 464, 64), 0, 128, next_map='e1m2')
"""
        res_ew = check.check_map(_build_sp_json(edge_water_drop), quiet=True, mode='sp')
        self.assertEqual(res_ew['sp_problems'], [])
        self.assertFalse(res_ew['sp_spawn_drops'][0]['in_water'])
        self.assertEqual(res_ew['sp_spawn_drops'][0]['fall_damage'], 5)

        # 4) Negative controls: clipped in ceiling, void/out-of-bounds, open-bottom void, lava drop
        # above a dry lower room (no slab tunneling), and clipped inside initial closed func_door
        clipped_ceil = """
carve((-256, -128, 512, 128), 0, 256, 'blue', sym=False)
player_start(-128, 0, 288)
trigger_changelevel((384, -64, 464, 64), 0, 128, next_map='e1m2')
"""
        res_clip = check.check_map(_build_sp_json(clipped_ceil), quiet=True, mode='sp')
        self.assertTrue(any('lacks floor/clearance' in p for p in res_clip['sp_problems']), res_clip['sp_problems'])
        self.assertEqual(res_clip['sp_spawn_drops'], [])

        # Exact 56u clearance above an SP spawn (both floor-level fallthrough and mid-air drop)
        # must be rejected as clipped; 57u passes.
        for sz_sp, ceil_z, expect_ok in (
            (0, 56, False),
            (0, 57, True),
            (128, 184, False),
            (128, 185, True),
        ):
            with self.subTest(sp_spawn_sz=sz_sp, ceil_z=ceil_z):
                layout_56 = f"""
carve((-192, -128, 64, 128), 0, {ceil_z}, 'blue', sym=False)
carve((64, -128, 320, 128), 0, 224, 'blue', sym=False)
player_start(-128, 0, {sz_sp})
trigger_changelevel((160, -64, 256, 64), 0, 128, next_map='e1m2')
"""
                res_56 = check.check_map(_build_sp_json(layout_56), quiet=True, mode='sp')
                if expect_ok:
                    self.assertEqual(res_56['sp_problems'], [], res_56['sp_problems'])
                else:
                    self.assertTrue(
                        any('lacks floor/clearance' in p for p in res_56['sp_problems']),
                        res_56['sp_problems'],
                    )

        # SP custom-gravity jump-arc mid-air: exact 56u mid-air slot (air_lo=20, air_hi=76 with
        # lava floor so it must be jumped over, not walked on) and exact 56u ceiling pinch over
        # a raised landing (land_z=24, air_hi=80) must both fail; 57u passes, and a valid
        # ceiling-bonk jump over a deep pit (air_lo=-64, air_hi=80, land_z=0) still passes.
        for mid_lo, mid_hi, land_z, expect_ok in (
            (20, 76, 18, False),
            (20, 77, 18, True),
            (-64, 80, 24, False),
            (-64, 81, 24, True),
            (-64, 80, 0, True),
        ):
            with self.subTest(sp_jump_mid=(mid_lo, mid_hi), land_z=land_z):
                layout_jp = f"""
carve((-192, -128, 0, 128), 0, 192, 'blue', sym=False)
carve((0, -128, 16, 128), {mid_lo}, {mid_hi}, 'blue', sym=False)
liquid((0, -128, 16, 128), {mid_lo}, {mid_lo + 4}, '*lava_bk', sym=False)
carve((16, -128, 320, 128), {land_z}, 192, 'red', sym=False)
player_start(-128, 0, 0)
trigger_changelevel((160, -64, 256, 64), {land_z}, {land_z + 128}, next_map='e1m2')
"""
                res_jp = check.check_map(_build_sp_json(layout_jp), quiet=True, mode='sp', gravity=100)
                if expect_ok:
                    self.assertEqual(res_jp['sp_problems'], [], res_jp['sp_problems'])
                else:
                    self.assertTrue(
                        any('exit trigger_changelevel is unreachable' in p for p in res_jp['sp_problems']),
                        res_jp['sp_problems'],
                    )

        oob_void = """
carve((-256, -128, 512, 128), 0, 256, 'blue', sym=False)
player_start(2000, 2000, 128)
trigger_changelevel((384, -64, 464, 64), 0, 128, next_map='e1m2')
"""
        res_oob = check.check_map(_build_sp_json(oob_void), quiet=True, mode='sp')
        self.assertTrue(any('lacks floor/clearance' in p for p in res_oob['sp_problems']), res_oob['sp_problems'])

        # Lava floor at z=256 above a dry lower room at z=0: must stop at z=256 lava, NOT tunnel to z=0
        lava_over_room = """
carve((-256, -128, 512, 128), 0, 192, 'blue', sym=False)
carve((-256, -128, 512, 128), 256, 512, 'red', sym=False)
liquid((-256, -128, 0, 128), 256, 288, '*lava1', sym=False)
player_start(-128, 0, 448)
trigger_changelevel((384, -64, 464, 64), 0, 128, next_map='e1m2')
"""
        res_lv = check.check_map(_build_sp_json(lava_over_room), quiet=True, mode='sp')
        self.assertTrue(any('drops into lava/slime' in p for p in res_lv['sp_problems']), res_lv['sp_problems'])
        self.assertEqual(res_lv['sp_spawn_drops'], [])

        # Clipped inside an initial closed func_door at t=0
        in_door = """
carve((-256, -128, 512, 128), 0, 256, 'blue', sym=False)
door((-160, -64, -96, 64), 0, 128, angle=-1, targetname='d', sym=False)
player_start(-128, 0, 32)
trigger_changelevel((384, -64, 464, 64), 0, 128, next_map='e1m2')
"""
        res_id = check.check_map(_build_sp_json(in_door), quiet=True, mode='sp')
        self.assertTrue(any('lacks floor/clearance' in p for p in res_id['sp_problems']), res_id['sp_problems'])

        # Open-bottom void (carved all the way down to BOT)
        d_void = _build_sp_json(tall_drop)
        bot = d_void['BOT']
        # Clear floor under player_start (-128, 0) down to BOT so there is no solid floor below
        pi = int((-128 - d_void['XMIN']) // d_void['C'])
        pj = int((0 - d_void['YMIN']) // d_void['C'])
        for di in (-1, 0):
            for dj in (-1, 0):
                d_void['cols'][pi + di][pj + dj] = [[512, d_void['TOP'], None]]
        res_v = check.check_map(d_void, quiet=True, mode='sp')
        self.assertTrue(any('drops into void' in p for p in res_v['sp_problems']), res_v['sp_problems'])

    def test_sp_drop_shaft_triggers_and_teleporter(self):
        # 1) Mid-air trigger_once at z=160..192 in the spawn drop shaft opens the only exit gate -> passes
        shaft_trig = """
carve((-256, -128, 128, 128), 0, 512, 'blue', sym=False)
carve((128, -64, 256, 64), 0, 128, 'blue', sym=False)
carve((256, -128, 512, 128), 0, 256, 'red', sym=False)
door((144, -64, 176, 64), 0, 128, angle=-1, targetname='exit_gate', wait=-1, sym=False)
trigger_once((-192, -64, -64, 64), 160, 192, target='exit_gate')
player_start(-128, 0, 400)
trigger_changelevel((384, -64, 464, 64), 0, 128, next_map='e1m2')
"""
        res_ok = check.check_map(_build_sp_json(shaft_trig), quiet=True, mode='sp')
        self.assertEqual(res_ok['sp_problems'], [])

        # 2) Mid-air trigger_teleport in the spawn drop shaft leading to a sealed closet -> softlock!
        shaft_tele_trap = """
carve((-256, -128, 512, 128), 0, 512, 'blue', sym=False)
carve((-256, 256, -64, 448), 0, 160, 'red', sym=False)
teleporter((-192, -64, -64, 64), 160, -160, 352, 0, 0, height=64)
player_start(-128, 0, 400)
trigger_changelevel((384, -64, 464, 64), 0, 128, next_map='e1m2')
"""
        res_trap = check.check_map(_build_sp_json(shaft_tele_trap), quiet=True, mode='sp')
        self.assertTrue(
            any('exit trigger_changelevel is unreachable' in p for p in res_trap['sp_problems']),
            res_trap['sp_problems'],
        )

        # 3) Shaft teleporter to exit room with trigger_once ABOVE teleporter -> fires & passes;
        #    trigger_once BELOW teleporter -> never reached before teleporting -> softlock!
        for z_t0, z_t1, expect_ok in ((280, 312, True), (48, 80, False)):
            layout = f"""
carve((-256, -128, 0, 128), 0, 512, 'blue', sym=False)
carve((-256, 256, 128, 448), 0, 160, 'red', sym=False)
carve((128, 288, 256, 416), 0, 128, 'red', sym=False)
carve((256, 256, 512, 448), 0, 160, 'red', sym=False)
door((144, 288, 176, 416), 0, 128, angle=-1, targetname='dst_gate', wait=-1, sym=False)
teleporter((-192, -64, -64, 64), 160, -160, 352, 0, 0, height=64)
trigger_once((-192, -64, -64, 64), {z_t0}, {z_t1}, target='dst_gate')
player_start(-128, 0, 400)
trigger_changelevel((384, 288, 464, 416), 0, 128, next_map='e1m2')
"""
            res_t = check.check_map(_build_sp_json(layout), quiet=True, mode='sp')
            if expect_ok:
                self.assertEqual(res_t['sp_problems'], [], f'z={z_t0}..{z_t1}')
            else:
                self.assertTrue(
                    any('exit trigger_changelevel is unreachable' in p for p in res_t['sp_problems']),
                    (z_t0, z_t1, res_t['sp_problems']),
                )

    def test_sp_gravity_scaled_jump_height_ceiling_clip_and_gap_reach(self):
        # 1) Vertical jump climb: 256u high ledge fails at g=800, passes at g=100 & map_name='e1m8',
        #    while a 400u ledge (> ~362u peak at g=100) still fails at g=100.
        ledge_256 = """
carve((-256, -128, 0, 128), 0, 512, 'blue', sym=False)
carve((0, -128, 256, 128), 256, 512, 'red', sym=False)
player_start(-128, 0, 0)
trigger_changelevel((128, -64, 224, 64), 256, 384, next_map='e1m2')
"""
        d_256 = _build_sp_json(ledge_256)
        res_800 = check.check_map(d_256, quiet=True, mode='sp', gravity=800)
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in res_800['sp_problems']), res_800['sp_problems'])
        res_100 = check.check_map(d_256, quiet=True, mode='sp', gravity=100)
        self.assertEqual(res_100['sp_problems'], [])
        self.assertEqual(res_100['traps'], [])
        res_e1m8 = check.check_map(d_256, quiet=True, mode='sp', map_name='e1m8')
        self.assertEqual(res_e1m8['sp_gravity'], 100.0)
        self.assertEqual(res_e1m8['sp_problems'], [])

        ledge_400 = """
carve((-256, -128, 0, 128), 0, 608, 'blue', sym=False)
carve((0, -128, 256, 128), 400, 608, 'red', sym=False)
player_start(-128, 0, 0)
trigger_changelevel((128, -64, 224, 64), 400, 528, next_map='e1m2')
"""
        res_400 = check.check_map(_build_sp_json(ledge_400), quiet=True, mode='sp', gravity=100)
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in res_400['sp_problems']), res_400['sp_problems'])

        # 2) Ceiling-clipped vertical climb: solid slab at z=160..176 blocks 256u climb even at g=100.
        ledge_ceil_blk = """
carve((-256, -128, 0, 128), 0, 512, 'blue', sym=False)
fill((-256, -128, 0, 128), 160, 176, None, sym=False)
carve((0, -128, 256, 128), 256, 512, 'red', sym=False)
player_start(-128, 0, 0)
trigger_changelevel((128, -64, 224, 64), 256, 384, next_map='e1m2')
"""
        res_cblk = check.check_map(_build_sp_json(ledge_ceil_blk), quiet=True, mode='sp', gravity=100)
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in res_cblk['sp_problems']), res_cblk['sp_problems'])

        # 3) Horizontal gap reach & low-ceiling air-time clipping + high-gravity tightening.
        def _gap_layout(gap_w, ceil_z):
            gx0 = -((gap_w // 32) * 16)
            gx1 = gx0 + gap_w
            return f"""
carve(({gx0 - 192}, -128, {gx0}, 128), 0, {ceil_z}, 'blue', sym=False)
carve(({gx0}, -128, {gx1}, 128), -128, {ceil_z}, 'blue', sym=False)
carve(({gx1}, -128, {gx1 + 192}, 128), 0, {ceil_z}, 'red', sym=False)
liquid(({gx0}, -128, {gx1}, 128), -128, -64, '*lava_bk')
player_start({gx0 - 96}, 0, 0)
trigger_changelevel(({gx1 + 64}, -64, {gx1 + 144}, 64), 0, min(112, {ceil_z}), next_map='e1m2')
"""
        d_gap_tall = _build_sp_json(_gap_layout(256, 512))
        self.assertTrue(
            any('exit trigger_changelevel is unreachable' in p
                for p in check.check_map(d_gap_tall, quiet=True, mode='sp', gravity=800)['sp_problems'])
        )
        self.assertEqual(check.check_map(d_gap_tall, quiet=True, mode='sp', gravity=100)['sp_problems'], [])
        # Low ceiling (z=112 -> h_ceil=56u) clips air time so 256u gap fails even at g=100
        d_gap_low = _build_sp_json(_gap_layout(256, 112))
        self.assertTrue(
            any('exit trigger_changelevel is unreachable' in p
                for p in check.check_map(d_gap_low, quiet=True, mode='sp', gravity=100)['sp_problems'])
        )
        # High gravity (g=1600): 64u clear pit (80u center-to-center) passes at g=800 (<=96u) but fails at g=1600 (<=48u)
        d_gap_64 = _build_sp_json(_gap_layout(64, 256))
        self.assertEqual(check.check_map(d_gap_64, quiet=True, mode='sp', gravity=800)['sp_problems'], [])
        self.assertTrue(
            any('exit trigger_changelevel is unreachable' in p
                for p in check.check_map(d_gap_64, quiet=True, mode='sp', gravity=1600)['sp_problems'])
        )

        # 4) Gravity-scaled jumpable wall button & mid-air trigger_once (with ceiling guard)
        high_btn = """
carve((-256, -128, 0, 128), 0, 384, 'blue', sym=False)
carve((0, -64, 128, 64), 0, 128, 'blue', sym=False)
carve((128, -128, 320, 128), 0, 192, 'red', sym=False)
door((16, -64, 48, 64), 0, 128, angle=-1, targetname='g1', wait=-1, sym=False)
button((-144, 112, -112, 128), 200, 232, angle=90, target='g1', sym=False)
player_start(-128, 0, 0)
trigger_changelevel((208, -64, 288, 64), 0, 128, next_map='e1m2')
"""
        d_hbtn = _build_sp_json(high_btn)
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p
                            for p in check.check_map(d_hbtn, quiet=True, mode='sp', gravity=800)['sp_problems']))
        self.assertEqual(check.check_map(d_hbtn, quiet=True, mode='sp', gravity=100)['sp_problems'], [])

        high_btn_blk = high_btn + "\nfill((-256, -128, 0, 128), 128, 144, None, sym=False)\n"
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p
                            for p in check.check_map(_build_sp_json(high_btn_blk), quiet=True, mode='sp', gravity=100)['sp_problems']))

        high_trig = """
carve((-256, -128, 0, 128), 0, 384, 'blue', sym=False)
carve((0, -64, 128, 64), 0, 128, 'blue', sym=False)
carve((128, -128, 320, 128), 0, 192, 'red', sym=False)
door((16, -64, 48, 64), 0, 128, angle=-1, targetname='g1', wait=-1, sym=False)
trigger_once((-160, -48, -96, 48), 200, 232, target='g1')
player_start(-128, 0, 0)
trigger_changelevel((208, -64, 288, 64), 0, 128, next_map='e1m2')
"""
        d_htrig = _build_sp_json(high_trig)
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p
                            for p in check.check_map(d_htrig, quiet=True, mode='sp', gravity=800)['sp_problems']))
        self.assertEqual(check.check_map(d_htrig, quiet=True, mode='sp', gravity=100)['sp_problems'], [])

    def test_sp_low_gravity_open_pit_exit_uses_parabolic_arc(self):
        # 1) Plain-view exit inside a low corridor (16u spare) across a 96u lava pit with 32u overhang
        #    must NOT pass via a flat-line open-pit trace at g=100.
        low_ov_plain = """
carve((-240, -128, -48, 128), 0, 512, 'blue', sym=False)
carve((-48, -128, 48, 128), -128, 512, 'blue', sym=False)
carve((48, -128, 240, 128), 0, 512, 'red', sym=False)
liquid((-48, -128, 48, 128), -128, -64, '*lava_bk')
fill((16, -128, 240, 128), 72, 512, None, sym=False)
player_start(-144, 0, 0)
trigger_changelevel((112, -64, 192, 64), 0, 72, next_map='e1m2')
"""
        probs_ov = check.check_map(_build_sp_json(low_ov_plain), quiet=True, mode='sp', gravity=100)['sp_problems']
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in probs_ov), probs_ov)

        # 2) Genuine suspended open-pit exit over a wide lava pit (no floor node beneath trigger):
        #    unreachable at g=800, reachable via parabolic jump arc at g=100, blocked by mid-pit beam.
        open_pit_exit = """
carve((-256, -128, 0, 128), 0, 512, 'blue', sym=False)
carve((0, -128, 320, 128), -128, 512, 'red', sym=False)
liquid((0, -128, 320, 128), -128, -64, '*lava_bk')
player_start(-128, 0, 0)
trigger_changelevel((224, -64, 288, 64), 0, 72, next_map='e1m2')
"""
        d_pit = _build_sp_json(open_pit_exit)
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p
                            for p in check.check_map(d_pit, quiet=True, mode='sp', gravity=800)['sp_problems']))
        self.assertEqual(check.check_map(d_pit, quiet=True, mode='sp', gravity=100)['sp_problems'], [])

        beam_pit_exit = open_pit_exit + "\nfill((96, -128, 128, 128), 72, 512, None, sym=False)\n"
        probs_beam = check.check_map(_build_sp_json(beam_pit_exit), quiet=True, mode='sp', gravity=100)['sp_problems']
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in probs_beam), probs_beam)

        # 3) Strictly lower suspended exit under a low overhang remains reachable via walk-off drop
        walkoff_exit = """
carve((-256, -128, 0, 128), 0, 512, 'blue', sym=False)
carve((0, -128, 192, 128), -128, 512, 'red', sym=False)
liquid((0, -128, 192, 128), -128, -96, '*lava_bk')
fill((32, -128, 192, 128), 72, 512, None, sym=False)
player_start(-128, 0, 0)
trigger_changelevel((64, -64, 128, 64), -96, -32, next_map='e1m2')
"""
        self.assertEqual(check.check_map(_build_sp_json(walkoff_exit), quiet=True, mode='sp', gravity=100)['sp_problems'], [])

    def test_sp_elevated_teleporter_destinations_floor_and_shaft(self):
        # 1) Floor teleporter -> elevated destination (224u above exit deck) resolves cleanly
        floor_elev = """
carve((-256, -128, 0, 128), 0, 192, 'blue', sym=False)
carve((256, -128, 512, 128), 0, 384, 'red', sym=False)
teleporter((-96, -48, -32, 48), 0, 320, 0, 224, 0, height=72)
player_start(-192, 0, 0)
trigger_changelevel((416, -64, 480, 64), 0, 128, next_map='e1m2')
"""
        res_fe = check.check_map(_build_sp_json(floor_elev), quiet=True, mode='sp')
        self.assertEqual(res_fe['sp_problems'], [])
        self.assertEqual(res_fe['mechanics'], [])

        # 2) Shaft teleporter -> elevated destination (224u above exit deck) resolves cleanly
        shaft_elev = """
carve((-256, -128, 0, 128), 0, 512, 'blue', sym=False)
carve((256, -128, 512, 128), 0, 384, 'red', sym=False)
teleporter((-192, -64, -64, 64), 160, 320, 0, 224, 0, height=64)
player_start(-128, 0, 400)
trigger_changelevel((416, -64, 480, 64), 0, 128, next_map='e1m2')
"""
        res_se = check.check_map(_build_sp_json(shaft_elev), quiet=True, mode='sp')
        self.assertEqual(res_se['sp_problems'], [])
        self.assertEqual(res_se['mechanics'], [])

        # 3) Mid-air trigger_once inside destination drop shaft opens the exit gate
        dest_shaft_trig = """
carve((-256, -128, 0, 128), 0, 192, 'blue', sym=False)
carve((256, -128, 448, 128), 0, 384, 'red', sym=False)
carve((448, -64, 576, 64), 0, 128, 'red', sym=False)
carve((576, -128, 768, 128), 0, 192, 'red', sym=False)
door((480, -64, 512, 64), 0, 128, angle=-1, targetname='ex_gate', wait=-1, sym=False)
teleporter((-96, -48, -32, 48), 0, 320, 0, 240, 0, height=72)
trigger_once((272, -48, 368, 48), 112, 144, target='ex_gate')
player_start(-192, 0, 0)
trigger_changelevel((640, -64, 720, 64), 0, 128, next_map='e1m2')
"""
        self.assertEqual(check.check_map(_build_sp_json(dest_shaft_trig), quiet=True, mode='sp')['sp_problems'], [])

        # 4) Chained shaft teleporter in Dest 1's drop shaft redirects to Room 3 and truncates triggers below it
        for z_t0, z_t1, expect_ok in ((192, 224, True), (32, 64, False)):
            chained = f"""
carve((-256, -128, 0, 128), 0, 192, 'blue', sym=False)
carve((256, -128, 448, 128), 0, 384, 'red', sym=False)
carve((576, -128, 768, 128), 0, 192, 'blue', sym=False)
carve((768, -64, 896, 64), 0, 128, 'blue', sym=False)
carve((896, -128, 1088, 128), 0, 192, 'red', sym=False)
door((800, -64, 832, 64), 0, 128, angle=-1, targetname='c_gate', wait=-1, sym=False)
teleporter((-96, -48, -32, 48), 0, 320, 0, 280, 0, height=72)
teleporter((272, -48, 368, 48), 112, 640, 0, 0, 0, height=64)
trigger_once((272, -48, 368, 48), {z_t0}, {z_t1}, target='c_gate')
player_start(-192, 0, 0)
trigger_changelevel((960, -64, 1040, 64), 0, 128, next_map='e1m2')
"""
            res_ch = check.check_map(_build_sp_json(chained), quiet=True, mode='sp')
            if expect_ok:
                self.assertEqual(res_ch['sp_problems'], [], f'chained z={z_t0}..{z_t1}')
            else:
                self.assertTrue(
                    any('exit trigger_changelevel is unreachable' in p for p in res_ch['sp_problems']),
                    (z_t0, z_t1, res_ch['sp_problems']),
                )

        # 5) Negative controls: clipped in solid, drops into lava, drops into void; positive: water landing
        dest_clipped = """
carve((-256, -128, 0, 128), 0, 192, 'blue', sym=False)
carve((256, -128, 512, 128), 0, 384, 'red', sym=False)
teleporter((-96, -48, -32, 48), 0, 128, 0, 224, 0, height=72)
player_start(-192, 0, 0)
trigger_changelevel((416, -64, 480, 64), 0, 128, next_map='e1m2')
"""
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p
                            for p in check.check_map(_build_sp_json(dest_clipped), quiet=True, mode='sp')['sp_problems']))

        dest_lava = """
carve((-256, -128, 0, 128), 0, 192, 'blue', sym=False)
carve((256, -128, 512, 128), 0, 384, 'red', sym=False)
liquid((256, -128, 384, 128), 0, 48, '*lava_bk')
teleporter((-96, -48, -32, 48), 0, 320, 0, 224, 0, height=72)
player_start(-192, 0, 0)
trigger_changelevel((416, -64, 480, 64), 0, 128, next_map='e1m2')
"""
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p
                            for p in check.check_map(_build_sp_json(dest_lava), quiet=True, mode='sp')['sp_problems']))

        dest_void = """
carve((-256, -128, 0, 128), 0, 192, 'blue', sym=False)
carve((256, -128, 512, 128), 0, 384, 'red', sym=False)
carve((272, -80, 368, 80), BOT, 384, 'red', sym=False)
teleporter((-96, -48, -32, 48), 0, 320, 0, 224, 0, height=72)
player_start(-192, 0, 0)
trigger_changelevel((416, -64, 480, 64), 0, 128, next_map='e1m2')
"""
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p
                            for p in check.check_map(_build_sp_json(dest_void), quiet=True, mode='sp')['sp_problems']))

        dest_water = """
carve((-256, -128, 0, 128), 0, 192, 'blue', sym=False)
carve((256, -128, 512, 128), 0, 384, 'red', sym=False)
liquid((256, -128, 384, 128), 0, 64, '*water_bk')
teleporter((-96, -48, -32, 48), 0, 320, 0, 224, 0, height=72)
player_start(-192, 0, 0)
trigger_changelevel((416, -64, 480, 64), 0, 128, next_map='e1m2')
"""
        self.assertEqual(check.check_map(_build_sp_json(dest_water), quiet=True, mode='sp')['sp_problems'], [])

    def test_sp_trigger_hurt_spawns_and_teleporter_drops(self):
        # 1) Standing player_start inside lethal trigger_hurt (dmg=500 and boundary dmg=100) rejected
        for dmg_val in (500, 100):
            stand_hurt = f"""
carve((-256, -128, 256, 128), 0, 192, 'blue', sym=False)
player_start(-160, 0, 0)
trigger_hurt((-224, -64, -96, 64), 0, 64, dmg={dmg_val})
trigger_changelevel((160, -64, 224, 64), 0, 128, next_map='e1m2')
"""
            res = check.check_map(_build_sp_json(stand_hurt), quiet=True, mode='sp')
            self.assertTrue(
                any('lethal trigger_hurt' in p and f'dmg={dmg_val}' in p for p in res['sp_problems']),
                res['sp_problems'],
            )
            self.assertEqual(len(res['env']['reach']), 0)

        # 2) coop_spawn and player_start2 inside lethal trigger_hurt rejected
        coop_s2_hurt = """
carve((-256, -128, 384, 128), 0, 192, 'blue', sym=False)
player_start(-192, 0, 0)
coop_spawn(0, -64, 0)
player_start2(0, 64, 0)
trigger_hurt((-64, -128, 64, 128), 0, 64, dmg=500)
trigger_changelevel((288, -64, 352, 64), 0, 128, next_map='e1m2')
"""
        res_cs2 = check.check_map(_build_sp_json(coop_s2_hurt), quiet=True, mode='sp')
        self.assertTrue(any('coop_spawn #0' in p and 'lethal trigger_hurt' in p for p in res_cs2['sp_problems']), res_cs2['sp_problems'])
        self.assertTrue(any('player_start2' in p and 'lethal trigger_hurt' in p for p in res_cs2['sp_problems']), res_cs2['sp_problems'])

        # 3) Elevated player_start dropping into pit-bottom lethal trigger_hurt rejected
        drop_bottom = """
carve((-256, -128, 256, 128), 0, 384, 'blue', sym=False)
player_start(-128, 0, 256)
trigger_hurt((-192, -64, -64, 64), 0, 48, dmg=500)
trigger_changelevel((160, -64, 224, 64), 0, 128, next_map='e1m2')
"""
        res_db = check.check_map(_build_sp_json(drop_bottom), quiet=True, mode='sp')
        self.assertTrue(any('drops into lethal trigger_hurt' in p for p in res_db['sp_problems']), res_db['sp_problems'])

        # 4) Elevated player_start falling through a mid-air lethal trigger_hurt curtain above safe floor rejected
        drop_midair = """
carve((-256, -128, 256, 128), 0, 384, 'blue', sym=False)
player_start(-128, 0, 256)
trigger_hurt((-192, -64, -64, 64), 96, 128, dmg=500)
trigger_changelevel((160, -64, 224, 64), 0, 128, next_map='e1m2')
"""
        res_dm = check.check_map(_build_sp_json(drop_midair), quiet=True, mode='sp')
        self.assertTrue(any('drops into lethal trigger_hurt' in p for p in res_dm['sp_problems']), res_dm['sp_problems'])

        # 5) Blocking elevated & floor teleporters into lethal trigger_hurt fail exit reachability + note
        for dest_z in (224, 0):
            tele_block = f"""
carve((-256, -128, 0, 128), 0, 192, 'blue', sym=False)
carve((256, -128, 512, 128), 0, 384, 'red', sym=False)
trigger_hurt((272, -80, 368, 80), 0, 48, dmg=500)
teleporter((-96, -48, -32, 48), 0, 320, 0, {dest_z}, 0, height=72)
player_start(-192, 0, 0)
trigger_changelevel((416, -64, 480, 64), 0, 128, next_map='e1m2')
"""
            res_tb = check.check_map(_build_sp_json(tele_block), quiet=True, mode='sp')
            self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in res_tb['sp_problems']), res_tb['sp_problems'])
            self.assertTrue(any('lethal trigger_hurt' in n for n in res_tb['sp_notes']), res_tb['sp_notes'])

        # 6) Deliberate side death-teleporter into lethal trigger_hurt with reachable exit -> 0 sp_problems + note
        tele_side = """
carve((-256, -128, 512, 128), 0, 384, 'blue', sym=False)
carve((256, 256, 512, 512), 0, 384, 'red', sym=False)
trigger_hurt((304, 304, 464, 464), 0, 64, dmg=500)
teleporter((-96, -48, -32, 48), 0, 384, 384, 224, 0, height=72)
player_start(-192, 0, 0)
trigger_changelevel((416, -64, 480, 64), 0, 128, next_map='e1m2')
"""
        res_ts = check.check_map(_build_sp_json(tele_side), quiet=True, mode='sp')
        self.assertEqual(res_ts['sp_problems'], [])
        self.assertTrue(any('lethal trigger_hurt' in n for n in res_ts['sp_notes']), res_ts['sp_notes'])

    def test_sp_trigger_hurt_progression_killtarget_skills_and_nonlethal(self):
        # 1) Safe jump across 64u pit with lethal trigger_hurt at bottom -> 0 SP problems, 0 traps
        jump_pit = """
carve((-256, -128, 256, 128), 0, 192, 'blue', sym=False)
carve((-32, -128, 32, 128), -128, 0, 'red', sym=False)
trigger_hurt((-32, -128, 32, 128), -128, -16, dmg=500)
player_start(-192, 0, 0)
trigger_changelevel((160, -64, 224, 64), 0, 128, next_map='e1m2')
"""
        res_jp = check.check_map(_build_sp_json(jump_pit), quiet=True, mode='sp')
        self.assertEqual(res_jp['sp_problems'], [])
        self.assertEqual(res_jp['traps'], [])

        # 2) Wide/full-corridor lethal trigger_hurt cannot be routed through -> exit unreachable
        blocked_pit = """
carve((-256, -128, 384, 128), 0, 192, 'blue', sym=False)
carve((-64, -128, 128, 128), -128, 0, 'red', sym=False)
trigger_hurt((-64, -128, 128, 128), -128, -16, dmg=500)
player_start(-192, 0, 0)
trigger_changelevel((288, -64, 352, 64), 0, 128, next_map='e1m2')
"""
        res_bp = check.check_map(_build_sp_json(blocked_pit), quiet=True, mode='sp')
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in res_bp['sp_problems']), res_bp['sp_problems'])

        # 3) Dry one-way pit whose only walk-out corridor is blocked by lethal trigger_hurt -> caught as TRAP
        dry_pit_blocked = """
carve((-256, -128, 384, 128), 0, 192, 'blue', sym=False)
carve((-64, 128, 128, 384), -96, 192, 'red', sym=False)
carve((128, 128, 256, 384), -96, 192, 'red', sym=False)
stairs(128, 128, 256, 320, 'y', -96, 0, sym=False, rev=True)
trigger_hurt((112, 128, 160, 384), -96, 192, dmg=500)
player_start(-192, 0, 0)
trigger_changelevel((288, -64, 352, 64), 0, 128, next_map='e1m2')
"""
        res_dp = check.check_map(_build_sp_json(dry_pit_blocked), quiet=True, mode='sp')
        self.assertEqual(res_dp['sp_problems'], [])
        self.assertTrue(len(res_dp['traps']) >= 1, res_dp)

        # 4) Lethal trigger_hurt disarmed via killtarget opens path, and weapon LOS crosses lethal trigger_hurt
        killtarget_ok = """
carve((-256, -128, 384, 128), 0, 192, 'blue', sym=False)
trigger_hurt((0, -128, 64, 128), 0, 192, dmg=500, targetname='laser_wall')
trigger_relay(0, 0, 64, targetname='off_rel', killtarget='laser_wall')
button((192, 112, 224, 128), 32, 64, 90, 'off_rel', health=1, sym=False)
player_start(-192, 0, 0)
trigger_changelevel((288, -64, 352, 64), 0, 128, next_map='e1m2')
"""
        res_kt = check.check_map(_build_sp_json(killtarget_ok), quiet=True, mode='sp')
        self.assertEqual(res_kt['sp_problems'], [])

        # 5) One-way drop bypassing required shutoff button for lethal trigger_hurt -> softlock
        drop_bypass = """
carve((-256, -128, 0, 128), 128, 288, 'blue', sym=False)
carve((0, -128, 384, 128), 0, 288, 'red', sym=False)
trigger_relay(0, 0, 64, targetname='off_rel', killtarget='laser_wall')
button((-224, 112, -192, 128), 160, 192, 90, 'off_rel', sym=False)
trigger_hurt((128, -128, 192, 128), 0, 288, dmg=500, targetname='laser_wall')
player_start(-128, 0, 128)
trigger_changelevel((288, -64, 352, 64), 0, 128, next_map='e1m2')
"""
        res_by = check.check_map(_build_sp_json(drop_bypass), quiet=True, mode='sp')
        self.assertTrue(any('bypasses required func_button' in p for p in res_by['sp_problems']), res_by['sp_problems'])

        # 6) Open-pit exit buried under lethal trigger_hurt fails; exit suspended above lethal trigger_hurt passes
        exit_below = """
carve((-256, -128, 0, 128), 0, 192, 'blue', sym=False)
carve((0, -128, 256, 128), -160, 192, 'red', sym=False)
trigger_hurt((0, -128, 256, 128), -64, 0, dmg=500)
trigger_changelevel((32, -64, 128, 64), -160, -80, next_map='e1m2')
player_start(-192, 0, 0)
"""
        res_eb = check.check_map(_build_sp_json(exit_below), quiet=True, mode='sp')
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in res_eb['sp_problems']), res_eb['sp_problems'])

        exit_above = """
carve((-256, -128, 0, 128), 0, 192, 'blue', sym=False)
carve((0, -128, 256, 128), -160, 192, 'red', sym=False)
trigger_hurt((0, -128, 256, 128), -160, -96, dmg=500)
trigger_changelevel((32, -64, 128, 64), -48, 32, next_map='e1m2')
player_start(-192, 0, 0)
"""
        res_ea = check.check_map(_build_sp_json(exit_above), quiet=True, mode='sp')
        self.assertEqual(res_ea['sp_problems'], [])

        # 7) Hard-only lethal trigger_hurt fails ONLY [hard]; DM-only lethal trigger_hurt is ignored
        hard_only = """
carve((-256, -128, 256, 128), 0, 192, 'blue', sym=False)
trigger_hurt((0, -128, 64, 128), 0, 192, dmg=500, skills=('hard',))
player_start(-192, 0, 0)
trigger_changelevel((160, -64, 224, 64), 0, 128, next_map='e1m2')
"""
        res_ho = check.check_map(_build_sp_json(hard_only), quiet=True, mode='sp')
        self.assertEqual(res_ho['sp_problems'], ['[hard] exit trigger_changelevel is unreachable from player_start'])

        dm_only = _build_sp_json("""
carve((-256, -128, 256, 128), 0, 192, 'blue', sym=False)
trigger_hurt((0, -128, 64, 128), 0, 192, dmg=500)
player_start(-192, 0, 0)
trigger_changelevel((160, -64, 224, 64), 0, 128, next_map='e1m2')
""")
        for tr in dm_only['triggers']:
            if tr.get('classname') == 'trigger_hurt':
                tr['keys']['spawnflags'] = 256 | 512 | 1024
        res_dm = check.check_map(dm_only, quiet=True, mode='sp')
        self.assertEqual(res_dm['sp_problems'], [])
        self.assertEqual(res_dm['sp_notes'], [])

        # 8) Non-lethal trigger_hurt (omitted dmg -> default 5, dmg=0 -> default 5, dmg=20, dmg=50) passes with note;
        #    unreachable sealed closet non-lethal trigger_hurt emits no note.
        nonlethal_base = _build_sp_json("""
carve((-256, -128, 256, 128), 0, 192, 'blue', sym=False)
carve((-256, 256, -128, 384), 0, 192, 'red', sym=False)
trigger_hurt((0, -128, 64, 128), 0, 64, dmg=20)
trigger_hurt((-224, 288, -160, 352), 0, 64, dmg=15)
player_start(-192, 0, 0)
trigger_changelevel((160, -64, 224, 64), 0, 128, next_map='e1m2')
""")
        res_nl = check.check_map(nonlethal_base, quiet=True, mode='sp')
        self.assertEqual(res_nl['sp_problems'], [])
        self.assertEqual(len(res_nl['sp_notes']), 1, res_nl['sp_notes'])
        self.assertIn('dmg=20', res_nl['sp_notes'][0])
        self.assertIn('non-lethal', res_nl['sp_notes'][0])

        # Verify omitted dmg and dmg=0 default to 5 per vanilla QuakeC triggers.qc
        for raw_dmg in (None, 0):
            d_def = _build_sp_json("""
carve((-256, -128, 256, 128), 0, 192, 'blue', sym=False)
trigger_hurt((0, -128, 64, 128), 0, 64, dmg=5)
player_start(-192, 0, 0)
trigger_changelevel((160, -64, 224, 64), 0, 128, next_map='e1m2')
""")
            for tr in d_def['triggers']:
                if tr.get('classname') == 'trigger_hurt':
                    if raw_dmg is None:
                        tr['keys'].pop('dmg', None)
                    else:
                        tr['keys']['dmg'] = raw_dmg
            res_def = check.check_map(d_def, quiet=True, mode='sp')
            self.assertEqual(res_def['sp_problems'], [])
            self.assertTrue(any('dmg=5' in n and 'non-lethal' in n for n in res_def['sp_notes']), res_def['sp_notes'])

        # 9) Hard-only lethal trigger_hurt on player_start fails ONLY [hard]
        start_hard_hurt = """
carve((-256, -128, 256, 128), 0, 192, 'blue', sym=False)
player_start(-160, 0, 0)
trigger_hurt((-224, -64, -96, 64), 0, 64, dmg=500, skills=('hard',))
trigger_changelevel((160, -64, 224, 64), 0, 128, next_map='e1m2')
"""
        res_sh = check.check_map(_build_sp_json(start_hard_hurt), quiet=True, mode='sp')
        self.assertTrue(any(p.startswith('[hard] ') and 'lethal trigger_hurt' in p for p in res_sh['sp_problems']), res_sh['sp_problems'])
        self.assertFalse(any('[easy' in p or '[normal' in p for p in res_sh['sp_problems']), res_sh['sp_problems'])

        # 10) Untargeted func_plat whose shaft crosses a mid-air lethal trigger_hurt is blocked
        plat_shaft_hurt = """
carve((-256, -128, 0, 128), 0, 320, 'blue', sym=False)
carve((0, -128, 256, 128), 160, 320, 'red', sym=False)
carve((-128, -64, 0, 64), -16, 0, 'blue', sym=False)
plat((-128, -64, 0, 64), 0, 160, sym=False)
trigger_hurt((-128, -64, 0, 64), 72, 104, dmg=500)
player_start(-192, 0, 0)
trigger_changelevel((128, -64, 224, 64), 160, 288, next_map='e1m2')
"""
        res_ps = check.check_map(_build_sp_json(plat_shaft_hurt), quiet=True, mode='sp')
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in res_ps['sp_problems']), res_ps['sp_problems'])

        # 11) Quake SV_LinkEdict +/-2u vertical touch margin: flush/<=2u-gap floor & overhead hurts
        #     trigger touch (bridge over pit, flush floor spawn, overhead hurt), >2u gap stays safe,
        #     X/Y margin stays unexpanded so adjacent walkway cells stay open, and flush non-lethal notes fire.
        for top_z, expect_ok in ((0, False), (-1, False), (-2, False), (-3, True), (-8, True)):
            bridge_src = f"""
carve((-256, -128, 512, 128), 0, 192, 'blue', sym=False)
carve((96, -128, 224, -32), -128, 0, 'red', sym=False)
carve((96, 32, 224, 128), -128, 0, 'red', sym=False)
trigger_hurt((96, -128, 224, 128), -128, {top_z}, dmg=500)
player_start(-192, 0, 0)
trigger_changelevel((416, -64, 480, 64), 0, 128, next_map='e1m2')
"""
            res_br = check.check_map(_build_sp_json(bridge_src), quiet=True, mode='sp')
            if expect_ok:
                self.assertEqual(res_br['sp_problems'], [], (top_z, res_br['sp_problems']))
            else:
                self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in res_br['sp_problems']),
                                (top_z, res_br['sp_problems']))

        for bot_z, expect_ok in ((57, False), (58, False), (59, True)):
            ov_src = f"""
carve((-256, -128, 512, 128), 0, 192, 'blue', sym=False)
trigger_hurt((96, -128, 160, 128), {bot_z}, 128, dmg=500)
player_start(-192, 0, 0)
trigger_changelevel((416, -64, 480, 64), 0, 128, next_map='e1m2')
"""
            res_ov = check.check_map(_build_sp_json(ov_src), quiet=True, mode='sp')
            if expect_ok:
                self.assertEqual(res_ov['sp_problems'], [], (bot_z, res_ov['sp_problems']))
            else:
                self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in res_ov['sp_problems']),
                                (bot_z, res_ov['sp_problems']))

        half_w = """
carve((-256, -128, 512, 128), 0, 192, 'blue', sym=False)
trigger_hurt((96, -128, 160, 0), 0, 64, dmg=500)
player_start(-192, 0, 0)
trigger_changelevel((416, -64, 480, 64), 0, 128, next_map='e1m2')
"""
        self.assertEqual(check.check_map(_build_sp_json(half_w), quiet=True, mode='sp')['sp_problems'], [])

        flush_spawn = """
carve((-256, -128, 256, 128), 0, 192, 'blue', sym=False)
trigger_hurt((-224, -64, -160, 64), -16, 0, dmg=500)
player_start(-192, 0, 0)
trigger_changelevel((160, -64, 224, 64), 0, 128, next_map='e1m2')
"""
        res_fs = check.check_map(_build_sp_json(flush_spawn), quiet=True, mode='sp')
        self.assertTrue(any('lethal trigger_hurt' in p for p in res_fs['sp_problems']), res_fs['sp_problems'])

        flush_nl = """
carve((-256, -128, 256, 128), 0, 192, 'blue', sym=False)
trigger_hurt((0, -128, 64, 128), -16, 0, dmg=10)
player_start(-192, 0, 0)
trigger_changelevel((160, -64, 224, 64), 0, 128, next_map='e1m2')
"""
        res_fnl = check.check_map(_build_sp_json(flush_nl), quiet=True, mode='sp')
        self.assertEqual(res_fnl['sp_problems'], [])
        self.assertTrue(any('dmg=10' in n and 'non-lethal' in n for n in res_fnl['sp_notes']), res_fnl['sp_notes'])

    def test_sp_multi_key_wrong_order_stranding_search(self):
        # 1) 2 silver keys, 2 silver doors (n_groups == n_rkeys == 2):
        #    K1 in start room, K2 + exit behind required Door A, optional dead-end Door B in start room.
        #    Opening Door B first consumes K1 and strands the player from Door A / K2 / exit.
        layout_2k2d = """
carve((-384, -128, 0, 128), 0, 192, 'blue', sym=False)
carve((0, -64, 32, 64), 0, 128, 'blue', sym=False)
carve((32, -128, 384, 128), 0, 192, 'red', sym=False)
carve((-256, 128, -128, 160), 0, 128, 'blue', sym=False)
carve((-256, 160, -128, 320), 0, 192, 'blue', sym=False)
player_start(-256, 0, 0)
key('silver', -128, 0, 0)
key('silver', 160, 0, 0)
door((-256, 128, -128, 160), 0, 128, angle=-1, key='silver', sym=False)
door((0, -64, 32, 64), 0, 128, angle=-1, key='silver', sym=False)
trigger_changelevel((288, -64, 352, 64), 0, 128, next_map='e1m2')
"""
        res_2k2d = check.check_map(_build_sp_json(layout_2k2d), quiet=True, mode='sp')
        self.assertTrue(any('wrong-order silver-key stranding' in p for p in res_2k2d['sp_problems']),
                        res_2k2d['sp_problems'])

        # 2) 2 silver keys, 2 silver doors cross-branch dependency:
        #    Door A -> K2 + gate button; Door B -> gate -> exit. Opening Door B first strands!
        layout_xbranch = """
carve((-384, -128, 0, 128), 0, 192, 'blue', sym=False)
carve((-256, 128, -128, 160), 0, 128, 'blue', sym=False)
carve((-256, 160, -128, 352), 0, 192, 'blue', sym=False)
carve((0, -64, 32, 64), 0, 128, 'blue', sym=False)
carve((32, -128, 256, 128), 0, 192, 'red', sym=False)
carve((256, -64, 288, 64), 0, 128, 'red', sym=False)
carve((288, -128, 512, 128), 0, 192, 'red', sym=False)
player_start(-256, 0, 0)
key('silver', -128, 0, 0)
key('silver', -192, 240, 0)
button((-208, 344, -176, 352), 32, 64, angle=90, target='exit_gate', wait=-1, sym=False)
door((-256, 128, -128, 160), 0, 128, angle=-1, key='silver', sym=False)
door((0, -64, 32, 64), 0, 128, angle=-1, key='silver', sym=False)
door((256, -64, 288, 64), 0, 128, angle=-1, targetname='exit_gate', wait=-1, sym=False)
trigger_changelevel((400, -64, 480, 64), 0, 128, next_map='e1m2')
"""
        res_xb = check.check_map(_build_sp_json(layout_xbranch), quiet=True, mode='sp')
        self.assertTrue(any('wrong-order silver-key stranding' in p for p in res_xb['sp_problems']),
                        res_xb['sp_problems'])

        # 3) 3 silver keys, 2 silver doors (n_rkeys > n_groups!): K2 & K3 both behind Door A -> still strands!
        res_3k2d = check.check_map(
            _build_sp_json(layout_2k2d + "key('silver', 224, 0, 0)\n"),
            quiet=True, mode='sp',
        )
        self.assertTrue(any('wrong-order silver-key stranding' in p for p in res_3k2d['sp_problems']),
                        res_3k2d['sp_problems'])

        # 4) 2-step wrong-order stranding (3 keys, 3 doors):
        #    Start has K1; Door A -> K2 + optional Door C; Door B -> K3 + exit.
        #    Opening A (gets K2) then opening C consumes K2 and strands from B!
        layout_2step = """
carve((-384, -128, 0, 128), 0, 192, 'blue', sym=False)
carve((-256, 128, -128, 160), 0, 128, 'blue', sym=False)
carve((-256, 160, -128, 352), 0, 192, 'blue', sym=False)
carve((-256, 352, -128, 384), 0, 128, 'blue', sym=False)
carve((-256, 384, -128, 512), 0, 192, 'blue', sym=False)
carve((0, -64, 32, 64), 0, 128, 'blue', sym=False)
carve((32, -128, 384, 128), 0, 192, 'red', sym=False)
player_start(-256, 0, 0)
key('silver', -128, 0, 0)
key('silver', -192, 240, 0)
key('silver', 160, 0, 0)
door((-256, 128, -128, 160), 0, 128, angle=-1, key='silver', sym=False)
door((-256, 352, -128, 384), 0, 128, angle=-1, key='silver', sym=False)
door((0, -64, 32, 64), 0, 128, angle=-1, key='silver', sym=False)
trigger_changelevel((288, -64, 352, 64), 0, 128, next_map='e1m2')
"""
        res_2step = check.check_map(_build_sp_json(layout_2step), quiet=True, mode='sp')
        self.assertTrue(any('wrong-order silver-key stranding' in p for p in res_2step['sp_problems']),
                        res_2step['sp_problems'])

        # 5) Gold key wrong-order stranding
        layout_gold = layout_2k2d.replace("'silver'", "'gold'")
        res_gold = check.check_map(_build_sp_json(layout_gold), quiet=True, mode='sp')
        self.assertTrue(any('wrong-order gold-key stranding' in p for p in res_gold['sp_problems']),
                        res_gold['sp_problems'])

        # 6) Cross-color interaction: Start has S1 + G1, optional SD_opt, required SD_req -> exit,
        #    and Gold Door GD -> S2 (backup silver key -> SAFE) vs GD -> G2 (no backup -> SOFTLOCK).
        layout_cross_base = """
carve((-384, -128, 0, 128), 0, 192, 'blue', sym=False)
carve((0, -64, 32, 64), 0, 128, 'blue', sym=False)
carve((32, -128, 384, 128), 0, 192, 'red', sym=False)
carve((-320, 128, -224, 160), 0, 128, 'blue', sym=False)
carve((-320, 160, -224, 288), 0, 192, 'blue', sym=False)
carve((-160, -160, -64, -128), 0, 128, 'blue', sym=False)
carve((-160, -288, -64, -160), 0, 192, 'blue', sym=False)
player_start(-256, 0, 0)
key('silver', -160, 0, 0)
key('gold', -96, 0, 0)
door((-320, 128, -224, 160), 0, 128, angle=-1, key='silver', sym=False)
door((0, -64, 32, 64), 0, 128, angle=-1, key='silver', sym=False)
door((-160, -160, -64, -128), 0, 128, angle=-1, key='gold', sym=False)
trigger_changelevel((288, -64, 352, 64), 0, 128, next_map='e1m2')
"""
        res_x_ok = check.check_map(
            _build_sp_json(layout_cross_base + "key('silver', -112, -224, 0)\n"),
            quiet=True, mode='sp',
        )
        self.assertEqual(res_x_ok['sp_problems'], [])
        res_x_bad = check.check_map(
            _build_sp_json(layout_cross_base + "key('gold', -112, -224, 0)\nkey('silver', 160, 0, 0)\n"),
            quiet=True, mode='sp',
        )
        self.assertTrue(any('wrong-order silver-key stranding' in p for p in res_x_bad['sp_problems']),
                        res_x_bad['sp_problems'])

        # 7) Positive controls:
        #    a) Both K1 and K2 in start room -> either order works -> SAFE
        layout_both_start = layout_2k2d.replace("key('silver', 160, 0, 0)", "key('silver', -64, 0, 0)")
        self.assertEqual(check.check_map(_build_sp_json(layout_both_start), quiet=True, mode='sp')['sp_problems'], [])

        #    b) Optional Door B refunds K2 (no extra locked door behind B) -> SAFE
        layout_refund = layout_2k2d.replace("key('silver', 160, 0, 0)", "key('silver', -192, 240, 0)")
        self.assertEqual(check.check_map(_build_sp_json(layout_refund), quiet=True, mode='sp')['sp_problems'], [])

        # 8) Skill-specific wrong-order stranding: backup K2 in start room only on easy/normal
        layout_skill = layout_2k2d + "key('silver', -64, 0, 0, skills=('easy', 'normal'))\n"
        res_sk = check.check_map(_build_sp_json(layout_skill), quiet=True, mode='sp')
        self.assertTrue(
            any('[hard]' in p and 'wrong-order silver-key stranding' in p for p in res_sk['sp_problems']),
            res_sk['sp_problems'],
        )

        # 9) Untargeted wait=-1 rising door-lift in a valid multi-key map stays walkable & boardable (no FP)
        layout_lift_mk = """
carve((-384, -128, 0, 128), 0, 512, 'blue', sym=False)
carve((0, -64, 128, 64), 0, 512, 'blue', sym=False)
carve((128, -128, 512, 128), 256, 512, 'red', sym=False)
carve((512, -64, 544, 64), 256, 384, 'red', sym=False)
carve((544, -128, 768, 128), 256, 512, 'red', sym=False)
carve((-256, 128, -128, 160), 0, 128, 'blue', sym=False)
carve((-256, 160, -128, 288), 0, 192, 'blue', sym=False)
player_start(-320, 0, 0)
key('silver', -192, 0, 0)
key('silver', -96, 0, 0)
door((-256, 128, -128, 160), 0, 128, angle=-1, key='silver', sym=False)
door((0, -64, 128, 64), -248, 8, angle=-1, lip=8, wait=-1, sym=False)
door((512, -64, 544, 64), 256, 384, angle=-1, key='silver', sym=False)
trigger_changelevel((640, -64, 720, 64), 256, 384, next_map='e1m2')
"""
        self.assertEqual(check.check_map(_build_sp_json(layout_lift_mk), quiet=True, mode='sp')['sp_problems'], [])

        # 10) One-way drop into a dead pit holding an optional key door with spare keys must not blame key order
        layout_pit_kd = """
carve((-384, -128, 0, 128), 128, 320, 'blue', sym=False)
carve((0, -64, 32, 64), 128, 256, 'blue', sym=False)
carve((32, -128, 384, 128), 128, 320, 'red', sym=False)
carve((-384, 128, -128, 320), 0, 320, 'blue', sym=False)
carve((-320, 320, -192, 352), 0, 128, 'blue', sym=False)
carve((-320, 352, -192, 480), 0, 192, 'blue', sym=False)
player_start(-256, 0, 128)
key('silver', -160, 0, 128)
key('silver', -96, 0, 128)
door((0, -64, 32, 64), 128, 256, angle=-1, key='silver', sym=False)
door((-320, 320, -192, 352), 0, 128, angle=-1, key='silver', sym=False)
trigger_changelevel((256, -64, 352, 64), 128, 256, next_map='e1m2')
"""
        res_pkd = check.check_map(_build_sp_json(layout_pit_kd), quiet=True, mode='sp')
        self.assertFalse(any('wrong-order' in p for p in res_pkd['sp_problems']), res_pkd['sp_problems'])

        # 11) Uncapped order search overrules key-deficit heuristic when no wrong-order door exists:
        #     3 gold doors (1 optional outer closet, 1 exit door, 1 optional inner door behind exit room)
        #     with 2 gold keys in hub -> every order reaches exit -> 0 sp_problems, downgraded to note;
        #     moving the 3rd gold door to the hub (2 optional outer closets + 1 exit door, 2 keys) -> STILL flags!
        layout_def_ok = """
carve((-384, -128, 0, 128), 0, 192, 'blue', sym=False)
carve((-256, 128, -128, 160), 0, 128, 'blue', sym=False)
carve((-256, 160, -128, 320), 0, 192, 'blue', sym=False)
carve((0, -64, 32, 64), 0, 128, 'blue', sym=False)
carve((32, -128, 320, 128), 0, 192, 'red', sym=False)
carve((320, -64, 352, 64), 0, 128, 'red', sym=False)
carve((352, -128, 512, 128), 0, 192, 'red', sym=False)
player_start(-320, 0, 0)
key('gold', -192, 0, 0)
key('gold', -96, 0, 0)
door((-256, 128, -128, 160), 0, 128, angle=-1, key='gold', sym=False)
door((0, -64, 32, 64), 0, 128, angle=-1, key='gold', sym=False)
door((320, -64, 352, 64), 0, 128, angle=-1, key='gold', sym=False)
trigger_changelevel((128, -64, 224, 64), 0, 100, next_map='e1m2')
"""
        res_def_ok = check.check_map(_build_sp_json(layout_def_ok), quiet=True, mode='sp')
        self.assertEqual(res_def_ok['sp_problems'], [], res_def_ok['sp_problems'])
        self.assertTrue(
            any('unreachable optional:' in n and '3 gold-locked door(s)' in n for n in res_def_ok['sp_notes']),
            res_def_ok['sp_notes'],
        )
        # Negative control: 3 gold doors all off the hub with only 2 gold keys -> wasting both strands exit!
        layout_def_bad = """
carve((-384, -128, 0, 128), 0, 192, 'blue', sym=False)
carve((-352, 128, -224, 160), 0, 128, 'blue', sym=False)
carve((-352, 160, -224, 320), 0, 192, 'blue', sym=False)
carve((-160, 128, -32, 160), 0, 128, 'blue', sym=False)
carve((-160, 160, -32, 320), 0, 192, 'blue', sym=False)
carve((0, -64, 32, 64), 0, 128, 'blue', sym=False)
carve((32, -128, 320, 128), 0, 192, 'red', sym=False)
player_start(-320, 0, 0)
key('gold', -192, 0, 0)
key('gold', -96, 0, 0)
door((-352, 128, -224, 160), 0, 128, angle=-1, key='gold', sym=False)
door((-160, 128, -32, 160), 0, 128, angle=-1, key='gold', sym=False)
door((0, -64, 32, 64), 0, 128, angle=-1, key='gold', sym=False)
trigger_changelevel((128, -64, 224, 64), 0, 100, next_map='e1m2')
"""
        res_def_bad = check.check_map(_build_sp_json(layout_def_bad), quiet=True, mode='sp')
        self.assertTrue(
            any('wrong-order gold-key stranding' in p or '3 gold-locked door(s)' in p for p in res_def_bad['sp_problems']),
            res_def_bad['sp_problems'],
        )

    def test_sp_return_trip_stranding_after_one_way_bridge_removal(self):
        hub = """
carve((-640, -128, -192, 128), 0, 256, 'blue', sym=False)
carve((-192, -128, 192, 128), -192, 256, 'blue', sym=False)
carve((192, -128, 640, 128), 0, 256, 'red', sym=False)
carve((-640, 128, -512, 160), 0, 128, 'blue', sym=False)
carve((-640, 160, -512, 448), 0, 192, 'red', sym=False)
player_start(-576, 0, 0)
trigger_changelevel((-620, 360, -540, 420), 0, 100, next_map='e1m2')
"""
        br_perm = "door((-192, -64, 192, 64), -16, 0, angle=180, targetname='br', wait=-1, sym=False)\n"
        sil_door = "door((-640, 128, -512, 160), 0, 128, angle=-1, key='silver', sym=False)\n"
        gate_door = "door((-640, 128, -512, 160), 0, 128, angle=-1, wait=-1, targetname='gate', sym=False)\n"

        # 1) Far-side full-width killtarget before silver key, exit on start side -> return-trip softlock
        res_kill_k = check.check_map(
            _build_sp_json(hub + br_perm + sil_door
                           + "trigger_once((280, -128, 320, 128), 0, 128, killtarget='br')\n"
                           + "key('silver', 480, 0, 0)\n"),
            quiet=True, mode='sp',
        )
        self.assertTrue(any('return-trip stranding' in p for p in res_kill_k['sp_problems']),
                        res_kill_k['sp_problems'])

        # 2) Far-side full-width wait<0 target='br' before gate button, exit on start side -> return-trip softlock
        res_tgt_g = check.check_map(
            _build_sp_json(hub + br_perm + gate_door
                           + "trigger_once((280, -128, 320, 128), 0, 128, target='br')\n"
                           + "button((632, -32, 640, 32), 32, 64, angle=0, target='gate', wait=-1, sym=False)\n"),
            quiet=True, mode='sp',
        )
        self.assertTrue(any('return-trip stranding' in p for p in res_tgt_g['sp_problems']),
                        res_tgt_g['sp_problems'])

        # 3) Far-side gate switch itself removes the bridge via relay (both killtarget and wait<0 target)
        for nm, rel_arg in (('kill', "killtarget='br'"), ('target', "target='br'")):
            res_rel = check.check_map(
                _build_sp_json(hub + br_perm + gate_door
                               + "button((632, -32, 640, 32), 32, 64, angle=0, target='r_both', wait=-1, sym=False)\n"
                               + "trigger_relay(500, 0, 64, targetname='r_both', target='gate')\n"
                               + f"trigger_relay(500, 32, 64, targetname='r_both', {rel_arg})\n"),
                quiet=True, mode='sp',
            )
            self.assertTrue(any('return-trip stranding' in p for p in res_rel['sp_problems']),
                            (nm, res_rel['sp_problems']))

        # 4) Far-side kill trigger overlapping the silver key itself -> return-trip softlock
        res_ov = check.check_map(
            _build_sp_json(hub + br_perm + sil_door
                           + "key('silver', 480, 0, 0)\n"
                           + "trigger_once((448, -48, 512, 48), 0, 128, killtarget='br')\n"),
            quiet=True, mode='sp',
        )
        self.assertTrue(any('return-trip stranding' in p for p in res_ov['sp_problems']),
                        res_ov['sp_problems'])

        # 5) On-bridge kill trigger near far end (jumpable onto E, cannot return to W) -> return-trip softlock
        res_jump_ret = check.check_map(
            _build_sp_json(hub + br_perm + sil_door
                           + "trigger_once((100, -128, 140, 128), 0, 128, killtarget='br')\n"
                           + "key('silver', 480, 0, 0)\n"),
            quiet=True, mode='sp',
        )
        self.assertTrue(any('return-trip stranding' in p for p in res_jump_ret['sp_problems']),
                        res_jump_ret['sp_problems'])

        # 6) Positive controls:
        #    a) Return teleporter on far side back to start side -> SAFE
        res_ret_tele = check.check_map(
            _build_sp_json(hub + br_perm + sil_door
                           + "trigger_once((280, -128, 320, 128), 0, 128, killtarget='br')\n"
                           + "key('silver', 480, 0, 0)\n"
                           + "teleporter((560, -48, 624, 48), 0, -320, 0, 0, 180, sym=False)\n"),
            quiet=True, mode='sp',
        )
        self.assertEqual(res_ret_tele['sp_problems'], [])

        #    b) Timed bridge (wait=3) returns after retracting -> SAFE
        br_timed = "door((-192, -64, 192, 64), -16, 0, angle=180, targetname='br', wait=3, sym=False)\n"
        res_timed = check.check_map(
            _build_sp_json(hub + br_timed + gate_door
                           + "trigger_once((280, -128, 320, 128), 0, 128, target='br')\n"
                           + "button((632, -32, 640, 32), 32, 64, angle=0, target='gate', wait=-1, sym=False)\n"),
            quiet=True, mode='sp',
        )
        self.assertEqual(res_timed['sp_problems'], [])

        #    c) Avoidable half-width killtarget on far side -> SAFE (no hard softlock, emits advisory note)
        res_half = check.check_map(
            _build_sp_json(hub + br_perm + sil_door
                           + "trigger_once((280, -128, 320, -32), 0, 128, killtarget='br')\n"
                           + "key('silver', 480, 0, 0)\n"),
            quiet=True, mode='sp',
        )
        self.assertEqual(res_half['sp_problems'], [])
        self.assertTrue(
            any('avoidable bridge removal:' in n for n in res_half['sp_notes']),
            res_half['sp_notes'],
        )

        #    d) Shootable button on far side visible from start side -> player shoots without crossing -> SAFE
        res_shoot = check.check_map(
            _build_sp_json(hub + br_perm + gate_door
                           + "button((632, -32, 640, 32), 32, 64, angle=0, target='r_both', health=1, wait=-1, sym=False)\n"
                           + "trigger_relay(500, 0, 64, targetname='r_both', target='gate')\n"
                           + "trigger_relay(500, 32, 64, targetname='r_both', killtarget='br')\n"),
            quiet=True, mode='sp',
        )
        self.assertEqual(res_shoot['sp_problems'], [])
        self.assertFalse(any('avoidable bridge removal:' in n for n in res_shoot['sp_notes']), res_shoot['sp_notes'])

        #    e) Shootable button tucked in a side alcove on far side (NO LOS from start side) -> STILL softlock
        res_shoot_hid = check.check_map(
            _build_sp_json(hub + br_perm + gate_door
                           + "carve((480, 128, 640, 320), 0, 192, 'red', sym=False)\n"
                           + "button((632, 224, 640, 288), 32, 64, angle=0, target='r_both', health=1, wait=-1, sym=False)\n"
                           + "trigger_relay(500, 0, 64, targetname='r_both', target='gate')\n"
                           + "trigger_relay(500, 32, 64, targetname='r_both', killtarget='br')\n"),
            quiet=True, mode='sp',
        )
        self.assertTrue(any('return-trip stranding' in p for p in res_shoot_hid['sp_problems']),
                        res_shoot_hid['sp_problems'])

        # 7) Combined CDEFG-119 + CDEFG-121:
        #    Start side has K1, required silver exit door, and optional silver closet.
        #    K2 is on far side past killtarget='br' (no return path). Opening closet wastes K1!
        comb = (
            hub + br_perm + sil_door
            + "carve((-416, 128, -320, 160), 0, 128, 'blue', sym=False)\n"
            + "carve((-416, 160, -320, 320), 0, 192, 'blue', sym=False)\n"
            + "door((-416, 128, -320, 160), 0, 128, angle=-1, key='silver', sym=False)\n"
            + "key('silver', -448, 0, 0)\n"
            + "trigger_once((280, -128, 320, 128), 0, 128, killtarget='br')\n"
            + "key('silver', 480, 0, 0)\n"
        )
        res_comb = check.check_map(_build_sp_json(comb), quiet=True, mode='sp')
        self.assertTrue(any('wrong-order silver-key stranding' in p for p in res_comb['sp_problems']),
                        res_comb['sp_problems'])

        # 8) Chained remote trigger -> targeted button with killtarget='br' + gate on far side -> return-trip softlock
        res_chain = check.check_map(
            _build_sp_json(hub + br_perm + gate_door
                           + "trigger_once((280, -128, 320, 128), 0, 128, target='b_rem')\n"
                           + "button((632, -32, 640, 32), 32, 64, angle=0, targetname='b_rem', target='r_both', wait=-1, sym=False)\n"
                           + "trigger_relay(500, 0, 64, targetname='r_both', target='gate')\n"
                           + "trigger_relay(500, 32, 64, targetname='r_both', killtarget='br')\n"),
            quiet=True, mode='sp',
        )
        self.assertTrue(any('return-trip stranding' in p for p in res_chain['sp_problems']),
                        res_chain['sp_problems'])

        # 9) Button-activated wait=-1 rising door-lift within boarding window -> SAFE (no FP)
        layout_btn_lift = """
carve((-512, -128, 0, 128), 0, 512, 'blue', sym=False)
carve((0, -64, 128, 64), 0, 512, 'blue', sym=False)
carve((128, -128, 512, 128), 256, 512, 'red', sym=False)
player_start(-448, 0, 0)
button((-40, 120, -8, 128), 32, 64, angle=90, target='lf', wait=-1, sym=False)
door((0, -64, 128, 64), -248, 8, angle=-1, lip=8, wait=-1, targetname='lf', sym=False)
trigger_changelevel((400, -64, 480, 64), 256, 356, next_map='e1m2')
"""
        self.assertEqual(check.check_map(_build_sp_json(layout_btn_lift), quiet=True, mode='sp')['sp_problems'], [])

        # 10) QuakeC one-key-per-color inventory limit across irreversible bridge removal:
        #     2 silver keys on start side, full-width killtarget='br' on far side, 2 silver doors in series -> FLAG;
        #     controls (1 far door, 2nd key between doors, no bridge kill, or silver+gold) -> PASS.
        br_onekey = """
carve((-640, -128, -192, 128), 0, 256, 'blue', sym=False)
carve((-192, -128, 192, 128), -192, 256, 'blue', sym=False)
carve((192, -128, 400, 128), 0, 256, 'red', sym=False)
carve((400, -64, 432, 64), 0, 128, 'red', sym=False)
carve((432, -128, 560, 128), 0, 192, 'red', sym=False)
carve((560, -64, 592, 64), 0, 128, 'red', sym=False)
carve((592, -128, 720, 128), 0, 192, 'blue', sym=False)
player_start(-576, 0, 0)
door((-192, -64, 192, 64), -16, 0, angle=180, targetname='br', wait=-1, sym=False)
trigger_once((216, -128, 256, 128), 0, 128, killtarget='br')
door((400, -64, 432, 64), 0, 128, angle=-1, key='silver', sym=False)
trigger_changelevel((640, -64, 700, 64), 0, 100, next_map='e1m2')
"""
        door_b = "door((560, -64, 592, 64), 0, 128, angle=-1, key='silver', sym=False)\n"
        keys2 = "key('silver', -560, -64, 0)\nkey('silver', -400, 64, 0)\n"
        res_ok_bad = check.check_map(_build_sp_json(br_onekey + door_b + keys2), quiet=True, mode='sp')
        self.assertTrue(any('stranding' in p for p in res_ok_bad['sp_problems']), res_ok_bad['sp_problems'])
        self.assertEqual(check.check_map(_build_sp_json(br_onekey + keys2), quiet=True, mode='sp')['sp_problems'], [])
        self.assertEqual(
            check.check_map(
                _build_sp_json(br_onekey + door_b + "key('silver', -560, -64, 0)\nkey('silver', 496, 0, 0)\n"),
                quiet=True, mode='sp',
            )['sp_problems'],
            [],
        )
        self.assertEqual(
            check.check_map(
                _build_sp_json(
                    br_onekey.replace("trigger_once((216, -128, 256, 128), 0, 128, killtarget='br')\n", "")
                    + door_b + keys2
                ),
                quiet=True, mode='sp',
            )['sp_problems'],
            [],
        )
        self.assertEqual(
            check.check_map(
                _build_sp_json(
                    br_onekey
                    + door_b.replace("key='silver'", "key='gold'")
                    + "key('silver', -560, -64, 0)\nkey('gold', -400, 64, 0)\n"
                ),
                quiet=True, mode='sp',
            )['sp_problems'],
            [],
        )

        # 11) Causal bridge attribution: map stranded by 2 silver keys on a high ledge above a one-way
        #     drop (2 silver doors in series below) that ALSO has an unrelated killtargeted side bridge
        #     must report 'ordered progression stranding', NOT blame 'one-way bridge removal'.
        ledge_plus_side_br = """
carve((-640, -128, -128, 128), 128, 320, 'blue', sym=False)
carve((-128, -128, 256, 128), 0, 320, 'red', sym=False)
carve((256, -64, 288, 64), 0, 128, 'red', sym=False)
carve((288, -128, 448, 128), 0, 192, 'red', sym=False)
carve((448, -64, 480, 64), 0, 128, 'red', sym=False)
carve((480, -128, 640, 128), 0, 192, 'blue', sym=False)
carve((-512, 128, -256, 384), -64, 320, 'blue', sym=False)
carve((-512, 384, -256, 512), 128, 320, 'blue', sym=False)
player_start(-576, 0, 128)
key('silver', -480, -64, 128)
key('silver', -352, 64, 128)
door((-448, 128, -320, 384), 112, 128, angle=180, targetname='side_br', wait=-1, sym=False)
trigger_once((-512, 416, -256, 464), 128, 240, killtarget='side_br')
door((256, -64, 288, 64), 0, 128, angle=-1, key='silver', sym=False)
door((448, -64, 480, 64), 0, 128, angle=-1, key='silver', sym=False)
trigger_changelevel((560, -64, 620, 64), 0, 100, next_map='e1m2')
"""
        res_unrel_br = check.check_map(_build_sp_json(ledge_plus_side_br), quiet=True, mode='sp')
        self.assertTrue(
            any('ordered progression stranding' in p for p in res_unrel_br['sp_problems']),
            res_unrel_br['sp_problems'],
        )
        self.assertFalse(
            any('return-trip stranding after one-way bridge removal' in p for p in res_unrel_br['sp_problems']),
            res_unrel_br['sp_problems'],
        )

        # 12) Same-color key pickup choice under QuakeC one-key-per-color rule:
        #     two differently-wired silver keys in hub where only one opens the gate to the exit;
        #     picking the wrong key first leaves the gate key unpickable even with only 1 silver door
        #     (and regardless of entity order), while an optional silver closet makes either order safe.
        hub_pick = """
carve((-640, -128, 640, 128), 0, 192, 'blue', sym=False)
player_start(-600, 0, 0)
carve((-544, 128, -416, 160), 0, 128, 'blue', sym=False)
carve((-544, 160, -416, 352), 0, 192, 'red', sym=False)
door((-544, 128, -416, 160), 0, 128, angle=-1, targetname='t1', wait=-1, sym=False)
carve((96, 128, 224, 160), 0, 128, 'blue', sym=False)
carve((96, 160, 224, 352), 0, 192, 'red', sym=False)
door((96, 128, 224, 160), 0, 128, angle=-1, targetname='gate', wait=-1, sym=False)
carve((96, 352, 224, 384), 0, 128, 'red', sym=False)
carve((96, 384, 224, 576), 0, 192, 'blue', sym=False)
door((96, 352, 224, 384), 0, 128, angle=-1, key='silver', sym=False)
trigger_changelevel((120, 520, 200, 560), 0, 100, next_map='e1m2')
"""
        k_harm = "key('silver', -300, -64, 0, target='t1')\n"
        k_gate = "key('silver', 300, -64, 0, target='gate')\n"
        k_plain = "key('silver', -300, -64, 0)\n"
        k_closet = """
carve((416, 128, 544, 160), 0, 128, 'blue', sym=False)
carve((416, 160, 544, 352), 0, 192, 'red', sym=False)
door((416, 128, 544, 160), 0, 128, angle=-1, key='silver', sym=False)
"""
        for variant in (k_harm + k_gate, k_gate + k_harm, k_plain + k_gate, k_gate + k_plain):
            res_pk = check.check_map(_build_sp_json(hub_pick + variant), quiet=True, mode='sp')
            self.assertTrue(
                any('wrong-order silver-key stranding' in p and 'one key per color' in p for p in res_pk['sp_problems']),
                res_pk['sp_problems'],
            )
        # Controls: gate key alone, or extra silver closet allowing wrong key to be spent first -> SAFE
        self.assertEqual(check.check_map(_build_sp_json(hub_pick + k_gate), quiet=True, mode='sp')['sp_problems'], [])
        self.assertEqual(
            check.check_map(_build_sp_json(hub_pick + k_closet + k_harm + k_gate), quiet=True, mode='sp')['sp_problems'],
            [],
        )
        self.assertEqual(
            check.check_map(_build_sp_json(hub_pick + k_closet + k_plain + k_gate), quiet=True, mode='sp')['sp_problems'],
            [],
        )
        # Two silver doors in series behind the gate (+ 3rd key between doors): both entity orders flag wrong-pick
        hub_pick_2d = hub_pick.replace(
            "trigger_changelevel((120, 520, 200, 560), 0, 100, next_map='e1m2')\n",
            """
carve((96, 576, 224, 608), 0, 128, 'blue', sym=False)
carve((96, 608, 224, 800), 0, 192, 'red', sym=False)
door((96, 576, 224, 608), 0, 128, angle=-1, key='silver', sym=False)
trigger_changelevel((120, 740, 200, 780), 0, 100, next_map='e1m2')
key('silver', 160, 480, 0)
""",
        )
        for variant in (k_harm + k_gate, k_gate + k_harm, k_plain + k_gate):
            res_pk2 = check.check_map(_build_sp_json(hub_pick_2d + variant), quiet=True, mode='sp')
            self.assertTrue(
                any('wrong-order silver-key stranding' in p and 'picking up' in p for p in res_pk2['sp_problems']),
                res_pk2['sp_problems'],
            )
            self.assertFalse(
                any('ordered progression stranding' in p for p in res_pk2['sp_problems']),
                res_pk2['sp_problems'],
            )
        self.assertEqual(
            check.check_map(_build_sp_json(hub_pick_2d + k_closet + k_harm + k_gate), quiet=True, mode='sp')['sp_problems'],
            [],
        )

        # 13) Same-wired same-color keys separated across a removable bridge:
        #     H (start, plain key A) --bridge 'br'--> M (plain key B) --bridge 'br'--> R (kills 'br')
        #     --silver D2--> T (opens 'gate' in H, teleports back to H) -> gate -> silver D3 -> exit.
        #     Picking up A first leaves B unpickable in M before the bridges disappear -> wrong-pick softlock
        #     regardless of entity order; controls without bridge kill or with a spare key behind gate pass.
        br_pick_base = """
carve((-640, -128, -192, 128), 0, 256, 'blue', sym=False)
carve((-192, -128, 192, 128), -192, 256, 'blue', sym=False)
carve((192, -128, 448, 128), 0, 256, 'red', sym=False)
carve((448, -128, 704, 128), -192, 256, 'blue', sym=False)
carve((704, -128, 960, 128), 0, 256, 'red', sym=False)
carve((960, -64, 992, 64), 0, 128, 'blue', sym=False)
carve((992, -128, 1280, 128), 0, 256, 'red', sym=False)
player_start(-600, 0, 0)
door((-192, -64, 192, 64), -16, 0, angle=90, targetname='br', wait=-1, sym=False)
door((448, -64, 704, 64), -16, 0, angle=90, targetname='br', wait=-1, sym=False)
door((960, -64, 992, 64), 0, 128, angle=-1, key='silver', sym=False)
trigger_once((736, -128, 768, 128), 0, 128, killtarget='br')
trigger_once((1088, -128, 1120, 128), 0, 128, target='gate')
teleporter((1184, -64, 1248, 64), 0, -400, 0, 0, 0, sym=False)
carve((-480, 128, -352, 160), 0, 128, 'blue', sym=False)
carve((-480, 160, -352, 352), 0, 192, 'red', sym=False)
door((-480, 128, -352, 160), 0, 128, angle=-1, targetname='gate', wait=-1, sym=False)
carve((-480, 352, -352, 384), 0, 128, 'red', sym=False)
carve((-480, 384, -352, 576), 0, 192, 'blue', sym=False)
door((-480, 352, -352, 384), 0, 128, angle=-1, key='silver', sym=False)
trigger_changelevel((-456, 500, -376, 540), 0, 100, next_map='e1m2')
"""
        br_kA = "key('silver', -520, -64, 0)\n"
        br_kB = "key('silver', 272, -64, 0)\n"
        br_spare = "key('silver', -416, 256, 0)\n"
        br_nokill = br_pick_base.replace("trigger_once((736, -128, 768, 128), 0, 128, killtarget='br')\n", '')
        for variant in (br_kA + br_kB, br_kB + br_kA):
            res_brpk = check.check_map(_build_sp_json(br_pick_base + variant), quiet=True, mode='sp')
            self.assertTrue(
                any('wrong-order silver-key stranding' in p and 'picking up' in p and 'one key per color' in p
                    for p in res_brpk['sp_problems']),
                res_brpk['sp_problems'],
            )
            self.assertFalse(
                any('return-trip stranding' in p for p in res_brpk['sp_problems']),
                res_brpk['sp_problems'],
            )
        for ctrl in (br_nokill + br_kA + br_kB, br_nokill + br_kB + br_kA,
                     br_pick_base + br_kA + br_kB + br_spare, br_pick_base + br_kB + br_kA + br_spare):
            self.assertEqual(check.check_map(_build_sp_json(ctrl), quiet=True, mode='sp')['sp_problems'], [])

    def test_sp_runoff_drop_through_midair_trigger_with_landing_validation(self):
        # Upper ledge x=-512..0 at z=256 drops 384u (> drop_lo=128) into lower room x=0..512 at z=-128;
        # exit gate at x=512..544 and trigger_changelevel beyond.
        dr = """
carve((-512, -128, 0, 128), 256, 512, 'blue', sym=False)
carve((0, -128, 512, 128), -128, 512, 'blue', sym=False)
carve((512, -64, 544, 64), -128, 0, 'blue', sym=False)
carve((544, -128, 800, 128), -128, 64, 'red', sym=False)
player_start(-448, 0, 256)
door((512, -64, 544, 64), -128, 0, angle=-1, wait=-1, targetname='gate', sym=False)
trigger_changelevel((640, -64, 720, 64), -128, -28, next_map='e1m2')
"""
        # 1) Mid-air trigger 96u and 128u out from upper ledge with NO return path:
        #    flags accurate one-way drop bypass instead of never-unlocked + exit-unreachable.
        for x0, x1 in ((96, 160), (128, 192)):
            probs = check.check_map(
                _build_sp_json(dr + f"trigger_once(({x0}, -128, {x1}, 128), 0, 96, target='gate')\n"),
                quiet=True, mode='sp',
            )['sp_problems']
            self.assertTrue(any('one-way drop bypasses required trigger_once' in p for p in probs), (x0, probs))
            self.assertFalse(any('never unlocked' in p or 'exit trigger_changelevel is unreachable' in p for p in probs), (x0, probs))

        # 2) Same mid-air triggers WITH a return path (teleporter or func_plat) -> genuinely finishable!
        ret_tele = "teleporter((400, 64, 464, 128), -128, -384, 0, 256, 0, sym=False)\n"
        ret_plat = "plat((0, 64, 96, 128), -128, 256, sym=False)\n"
        for x0, x1, ret_s in ((96, 160, ret_tele), (128, 192, ret_tele), (96, 160, ret_plat)):
            res_ok = check.check_map(
                _build_sp_json(dr + f"trigger_once(({x0}, -128, {x1}, 128), 0, 96, target='gate')\n" + ret_s),
                quiet=True, mode='sp',
            )
            self.assertEqual(res_ok['sp_problems'], [], (x0, res_ok['sp_problems']))

        # 3) Full-width drop-room trigger (control) -> unavoidable, no softlock
        res_full = check.check_map(
            _build_sp_json(dr + "trigger_once((0, -128, 512, 128), 0, 96, target='gate')\n"),
            quiet=True, mode='sp',
        )
        self.assertEqual(res_full['sp_problems'], [])

        # 4) Beyond 128u horizontal reach (x=200..264) at g=800 -> unreachable; at low gravity g=200
        #    (trigger z=160..224, above g=200 jump reach from z=-128): bypass without return, ok with return.
        far_tr = dr + "trigger_once((200, -128, 264, 128), 160, 224, target='gate')\n"
        probs_far_800 = check.check_map(_build_sp_json(far_tr), quiet=True, mode='sp', gravity=800)['sp_problems']
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in probs_far_800), probs_far_800)
        probs_far_200_noret = check.check_map(_build_sp_json(far_tr), quiet=True, mode='sp', gravity=200)['sp_problems']
        self.assertTrue(any('one-way drop bypasses required trigger_once' in p for p in probs_far_200_noret), probs_far_200_noret)
        self.assertEqual(
            check.check_map(_build_sp_json(far_tr + ret_tele), quiet=True, mode='sp', gravity=200)['sp_problems'],
            [],
        )

        # 5) Landing-floor & path obstructions must preserve softlock detection:
        #    (a) lava pit directly beneath trigger
        probs_lava = check.check_map(
            _build_sp_json(dr + "trigger_once((96, -128, 160, 128), 0, 96, target='gate')\nliquid((0, -128, 256, 128), -128, -64, '*lava_bk')\n"),
            quiet=True, mode='sp',
        )['sp_problems']
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in probs_lava), probs_lava)
        #    (b) lethal trigger_hurt directly beneath trigger
        probs_hurt = check.check_map(
            _build_sp_json(dr + "trigger_once((96, -128, 160, 128), 0, 96, target='gate')\ntrigger_hurt((64, -128, 192, 128), -128, -64, dmg=1000)\n"),
            quiet=True, mode='sp',
        )['sp_problems']
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in probs_hurt), probs_hurt)
        #    (c) ceiling/beam blocking horizontal run-off from upper ledge
        probs_beam = check.check_map(
            _build_sp_json(dr + "trigger_once((96, -128, 160, 128), 0, 96, target='gate')\nfill((48, -128, 64, 128), 256, 512, None, sym=False)\n" + ret_tele),
            quiet=True, mode='sp',
        )['sp_problems']
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in probs_beam), probs_beam)
        #    (d) sealed dead pit (gate + exit on upper ledge, no way back from lower room) -> softlock;
        #        control adding a return teleporter makes the upper-ledge exit reachable -> passes!
        deadpit = """
carve((-512, -128, 0, 128), 256, 512, 'blue', sym=False)
carve((-544, -64, -512, 64), 256, 384, 'blue', sym=False)
carve((-800, -128, -544, 128), 256, 448, 'red', sym=False)
carve((0, -128, 512, 128), -128, 512, 'blue', sym=False)
player_start(-256, 0, 256)
door((-544, -64, -512, 64), 256, 384, angle=-1, wait=-1, targetname='gate', sym=False)
trigger_changelevel((-720, -64, -640, 64), 256, 356, next_map='e1m2')
trigger_once((96, -128, 160, 128), 0, 96, target='gate')
"""
        probs_dp = check.check_map(_build_sp_json(deadpit), quiet=True, mode='sp')['sp_problems']
        self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in probs_dp), probs_dp)
        self.assertEqual(
            check.check_map(_build_sp_json(deadpit + ret_tele), quiet=True, mode='sp')['sp_problems'],
            [],
        )
        #        dead-pit trigger that re-fires itself once its own target opens (self targetname, or a relay
        #        behind the gate pointing back at it) must not bootstrap past the dead-pit check.
        for nm, extra in (
            ('self_tn', "trigger_once((96, -128, 160, 128), 0, 96, target='gate', targetname='gate')\n"),
            ('relay_back', "trigger_once((96, -128, 160, 128), 0, 96, target='gate', targetname='tt')\n"
                           "trigger_relay(-256, 64, 300, targetname='gate', target='tt')\n"),
        ):
            dp_boot = deadpit.replace("trigger_once((96, -128, 160, 128), 0, 96, target='gate')\n", extra)
            probs_boot = check.check_map(_build_sp_json(dp_boot), quiet=True, mode='sp')['sp_problems']
            self.assertTrue(any('exit trigger_changelevel is unreachable' in p for p in probs_boot), (nm, probs_boot))

        # 6) Combined with multi-key order search (_sp_order_search): return path passes cleanly,
        #    no return path reports accurate one-way drop bypass (not false ordered stranding).
        mk_base = """
carve((-512, -128, 0, 128), 256, 512, 'blue', sym=False)
carve((0, -128, 512, 128), -128, 512, 'blue', sym=False)
carve((512, -64, 544, 64), -128, 0, 'blue', sym=False)
carve((544, -128, 800, 128), -128, 64, 'red', sym=False)
carve((800, -64, 832, 64), -128, 0, 'blue', sym=False)
carve((832, -128, 1088, 128), -128, 64, 'red', sym=False)
carve((544, 128, 672, 160), -128, 0, 'blue', sym=False)
carve((544, 160, 672, 288), -128, 64, 'red', sym=False)
player_start(-448, 0, 256)
key('silver', -320, 0, 256)
key('silver', 320, 0, -128)
door((512, -64, 544, 64), -128, 0, angle=-1, wait=-1, targetname='gate', sym=False)
door((800, -64, 832, 64), -128, 0, angle=-1, key='silver', sym=False)
door((544, 128, 672, 160), -128, 0, angle=-1, key='silver', sym=False)
trigger_changelevel((928, -64, 1024, 64), -128, -28, next_map='e1m2')
trigger_once((96, -128, 160, 128), 0, 96, target='gate')
"""
        self.assertEqual(check.check_map(_build_sp_json(mk_base + ret_tele), quiet=True, mode='sp')['sp_problems'], [])
        probs_mk_noret = check.check_map(_build_sp_json(mk_base), quiet=True, mode='sp')['sp_problems']
        self.assertTrue(any('one-way drop bypasses required trigger_once' in p for p in probs_mk_noret), probs_mk_noret)
        self.assertFalse(any('ordered progression stranding' in p for p in probs_mk_noret), probs_mk_noret)

        # 7) Order-search door timing seeds from the run-off landing, not the upper-ledge launch node:
        #    mid-air trigger raises the only lift to the exit deck (delay=1.2s) back on the upper ledge;
        #    after landing below, the player cannot get back to the lift in time -> same return-trip
        #    stranding as a floor trigger at the same XY on the lower floor.
        lift_deck = """
carve((-896, -128, -512, 128), 448, 640, 'red', sym=False)
carve((-512, -64, -384, 64), 192, 640, 'blue', sym=False)
carve((-384, -128, 0, 128), 192, 640, 'blue', sym=False)
carve((0, -128, 896, 128), -192, 640, 'blue', sym=False)
player_start(-320, 0, 192)
trigger_changelevel((-800, -64, -720, 64), 448, 548, next_map='e1m2')
door((-512, -64, -384, 64), -56, 200, angle=-1, lip=8, wait=-1, speed=100, targetname='lf', sym=False)
teleporter((832, -64, 896, 64), -192, -260, 0, 192, 180, sym=False)
"""
        for nm, z0, z1 in (('floor', -192, -96), ('midair', -64, 32)):
            probs_ld = check.check_map(
                _build_sp_json(lift_deck + f"trigger_once((128, -128, 192, 128), {z0}, {z1}, target='lf', delay=1.2)\n"),
                quiet=True, mode='sp',
            )['sp_problems']
            self.assertTrue(any('return-trip stranding' in p for p in probs_ld), (nm, probs_ld))

    def test_sp_lock_and_key_door_bypass_detection(self):
        # 1) d1m2-style Gold Door bypass after an intact Silver Door: stair landing clips
        #    EXIT_HALL so the player can walk around the Gold Door without the Gold Key.
        d1m2_base = """
carve((-512, -128, -256, 128), 0, 192, 'blue', sym=False)
carve((-256, -64, -240, 64), 0, 128, 'blue', sym=False)
carve((-240, -128, 128, 128), 0, 192, 'red', sym=False)
carve((128, -64, 144, 64), 0, 128, 'red', sym=False)
carve((144, -128, 448, 128), 0, 192, 'gold', sym=False)
player_start(-448, 0, 0)
key('silver', -352, 0, 0)
door((-256, -64, -240, 64), 0, 128, angle=-1, key='silver', sym=False)
key('gold', -64, 0, 0)
{gold_door}
trigger_changelevel((320, -64, 416, 64), 0, 128, next_map='e1m2')
"""
        gold_normal = "door((128, -64, 144, 64), 0, 128, angle=-1, key='gold', sym=False)"
        gold_optout = "door((128, -64, 144, 64), 0, 128, angle=-1, key='gold', allow_bypass=True, sym=False)"
        stair_clip = """
carve((64, 128, 224, 192), 0, 128, 'red', sym=False)
"""
        # Intact progression -> 0 problems
        self.assertEqual(
            check.check_map(_build_sp_json(d1m2_base.format(gold_door=gold_normal)), quiet=True, mode='sp')['sp_problems'],
            [],
        )
        # Clipped corner around Gold Door -> flags Gold Door (both sides + exit), NOT Silver Door
        d1m2_leak_data = _build_sp_json(d1m2_base.format(gold_door=gold_normal) + stair_clip)
        res_d1m2 = check.check_map(d1m2_leak_data, quiet=True, mode='sp')
        self.assertTrue(
            any('lock bypass: gold-locked func_door' in p and 'both sides and trigger_changelevel reachable' in p
                for p in res_d1m2['sp_problems']),
            res_d1m2['sp_problems'],
        )
        self.assertFalse(
            any('silver-locked' in p for p in res_d1m2['sp_problems']),
            res_d1m2['sp_problems'],
        )
        # Global opt-out via check_map(..., allow_lock_bypass=True) and CLI --allow-lock-bypass
        self.assertEqual(
            check.check_map(d1m2_leak_data, quiet=True, mode='sp', allow_lock_bypass=True)['sp_problems'],
            [],
        )
        with tempfile.TemporaryDirectory() as tmp:
            jp = pathlib.Path(tmp) / 'd1m2_leak.json'
            jp.write_text(json.dumps(d1m2_leak_data))
            with io.StringIO() as buf, redirect_stdout(buf):
                cli_bad = check.main([str(jp), '--mode', 'sp'])
            self.assertTrue(any('lock bypass: gold-locked' in p for p in cli_bad['sp_problems']), cli_bad['sp_problems'])
            with io.StringIO() as buf, redirect_stdout(buf):
                cli_ok = check.main([str(jp), '--mode', 'sp', '--allow-lock-bypass'])
            self.assertEqual(cli_ok['sp_problems'], [])
        # Per-door opt-out via door(..., allow_bypass=True) and confirm metadata does not leak into .map
        with tempfile.TemporaryDirectory() as tmp:
            ns_opt = _load_sp_template(mode='sp', layout_src=d1m2_base.format(gold_door=gold_optout) + stair_clip, bounds='auto')
            mp_opt = pathlib.Path(tmp) / 'opt.map'
            ns_opt['write_map'](str(mp_opt))
            d1m2_opt_data = _dump_template_data(ns_opt)
            d1m2_opt_map = mp_opt.read_text()
        self.assertEqual(
            check.check_map(d1m2_opt_data, quiet=True, mode='sp')['sp_problems'],
            [],
        )
        self.assertNotIn('allow_bypass', d1m2_opt_map)

        # 2) d1m3-style Silver Door bypass via upper loft sharing an 80u edge into Foundry
        #    while Gold Door still seals the exit room.
        d1m3_base = """
carve((-512, -128, -128, 128), 0, 256, 'blue', sym=False)
carve((-128, -64, -112, 64), 0, 128, 'blue', sym=False)
carve((-112, -128, 256, 128), 0, 256, 'red', sym=False)
carve((256, -64, 272, 64), 0, 128, 'red', sym=False)
carve((272, -128, 512, 128), 0, 192, 'gold', sym=False)
carve((-384, 128, -128, 256), 0, 256, 'blue', sym=False)
stairs(-384, 128, -192, 256, 'x', 0, 96, sym=False)
carve((-192, 128, -112, 256), 96, 256, 'blue', sym=False)
player_start(-448, 0, 0)
key('silver', -320, 0, 0)
door((-128, -64, -112, 64), 0, 128, angle=-1, key='silver', sym=False)
key('gold', 64, 0, 0)
door((256, -64, 272, 64), 0, 128, angle=-1, key='gold', sym=False)
trigger_changelevel((384, -64, 480, 64), 0, 128, next_map='e1m2')
"""
        self.assertEqual(check.check_map(_build_sp_json(d1m3_base), quiet=True, mode='sp')['sp_problems'], [])
        loft_leak = "carve((-112, 128, -32, 256), 96, 256, 'red', sym=False)\n"
        res_d1m3 = check.check_map(_build_sp_json(d1m3_base + loft_leak), quiet=True, mode='sp')
        self.assertTrue(
            any('lock bypass: silver-locked func_door' in p and 'both sides' in p
                for p in res_d1m3['sp_problems']),
            res_d1m3['sp_problems'],
        )
        self.assertFalse(any('gold-locked' in p for p in res_d1m3['sp_problems']), res_d1m3['sp_problems'])

        # 3) Target-locked door bypass + twin doors sharing a targetname (intact vs leaked),
        #    plus far-side loopback shortcut & trigger_once alternate-route patterns:
        #    targeted doors report advisory sp_notes (not hard sp_problems) and respect allow_bypass=True.
        twin_base = """
carve((-384, -192, -128, 192), 0, 192, 'blue', sym=False)
carve((-128, -160, -112, -64), 0, 128, 'blue', sym=False)
carve((-128, 64, -112, 160), 0, 128, 'blue', sym=False)
carve((-112, -192, 256, 192), 0, 192, 'red', sym=False)
player_start(-320, 0, 0)
button((-384, -32, -376, 32), 32, 64, angle=180, target='arena_gate', wait=-1, sym=False)
door((-128, -160, -112, -64), 0, 128, angle=-1, targetname='arena_gate', wait=-1, dont_link=True, sym=False)
door((-128, 64, -112, 160), 0, 128, angle=-1, targetname='arena_gate', wait=-1, dont_link=True, sym=False)
trigger_changelevel((128, -64, 224, 64), 0, 128, next_map='e1m2')
"""
        # Intact twin doors sharing targetname='arena_gate' -> 0 problems and 0 bypass notes
        res_twin_ok = check.check_map(_build_sp_json(twin_base), quiet=True, mode='sp')
        self.assertEqual(res_twin_ok['sp_problems'], [])
        self.assertFalse(any('lock bypass:' in n for n in res_twin_ok['sp_notes']), res_twin_ok['sp_notes'])
        # Leak into arena around both twin doors -> advisory sp_note, not a hard sp_problem
        twin_leak = "carve((-192, 192, 0, 256), 0, 128, 'blue', sym=False)\n"
        res_twin = check.check_map(_build_sp_json(twin_base + twin_leak), quiet=True, mode='sp')
        self.assertEqual(res_twin['sp_problems'], [])
        self.assertTrue(
            any("lock bypass: targeted func_door" in n and "targetname='arena_gate'" in n
                for n in res_twin['sp_notes']),
            res_twin['sp_notes'],
        )
        # Far-side button loopback shortcut & trigger_once door with alternate corridor -> no sp_problems
        loopback_base = """
carve((-512, -128, -256, 128), 0, 192, 'blue', sym=False)
carve((-256, -64, -240, 64), 0, 128, 'blue', sym=False)
carve((-240, -128, 256, 128), 0, 192, 'red', sym=False)
carve((-448, 128, -384, 384), 0, 128, 'blue', sym=False)
carve((-448, 320, 64, 384), 0, 128, 'blue', sym=False)
carve((0, 128, 64, 320), 0, 128, 'red', sym=False)
player_start(-448, 0, 0)
{door_line}
{act_line}
trigger_changelevel((160, -64, 240, 64), 0, 128, next_map='e1m2')
"""
        for label_l, act_l, tn_l in (
            ('far_side_button', "button((-232, 80, -224, 112), 32, 64, angle=0, target='sc', wait=-1, sym=False)", 'sc'),
            ('trigger_once_alt', "trigger_once((-352, -64, -320, 64), 0, 128, target='amb', sym=False)", 'amb'),
        ):
            d_ln = f"door((-256, -64, -240, 64), 0, 128, angle=-1, wait=-1, targetname={tn_l!r}, sym=False)"
            res_lb = check.check_map(_build_sp_json(loopback_base.format(door_line=d_ln, act_line=act_l)), quiet=True, mode='sp')
            self.assertEqual(res_lb['sp_problems'], [], (label_l, res_lb['sp_problems']))
            self.assertTrue(
                any("lock bypass: targeted func_door" in n and f"targetname={tn_l!r}" in n for n in res_lb['sp_notes']),
                (label_l, res_lb['sp_notes']),
            )
            d_opt = f"door((-256, -64, -240, 64), 0, 128, angle=-1, wait=-1, targetname={tn_l!r}, allow_bypass=True, sym=False)"
            res_lb_opt = check.check_map(_build_sp_json(loopback_base.format(door_line=d_opt, act_line=act_l)), quiet=True, mode='sp')
            self.assertEqual(res_lb_opt['sp_problems'], [], label_l)
            self.assertFalse(any('lock bypass:' in n for n in res_lb_opt['sp_notes']), (label_l, res_lb_opt['sp_notes']))
        # Shared targetname on both a door and a func_plat: sealing the door must NOT suppress the
        # plat, so a bypass that rides the shared-targetname plat around the sealed door is still caught.
        shared_tn_bypass = """
carve((-512, -128, -128, 128), 0, 256, 'blue', sym=False)
carve((-128, -64, -112, 64), 0, 128, 'blue', sym=False)
carve((-112, -128, 256, 128), 0, 256, 'red', sym=False)
carve((-384, 128, -256, 256), 0, 256, 'blue', sym=False)
carve((-256, 128, 64, 256), 128, 256, 'red', sym=False)
player_start(-448, 0, 0)
button((-512, -32, -504, 32), 32, 64, angle=180, target='shared_sw', wait=-1, sym=False)
door((-128, -64, -112, 64), 0, 128, angle=-1, wait=-1, targetname='shared_sw', sym=False)
plat((-384, 128, -256, 256), z_low=0, z_high=128, thickness=16, targetname='shared_sw', sym=False)
trigger_changelevel((128, -64, 224, 64), 0, 128, next_map='e1m2')
"""
        res_stn = check.check_map(_build_sp_json(shared_tn_bypass), quiet=True, mode='sp')
        self.assertEqual(res_stn['sp_problems'], [], res_stn['sp_problems'])
        self.assertTrue(
            any("lock bypass: targeted func_door" in n and "targetname='shared_sw'" in n for n in res_stn['sp_notes']),
            res_stn['sp_notes'],
        )

        # 4) Linked double door (no dont_link): intact passes; leaked reports once for the pair
        dbl_base = """
carve((-384, -128, -128, 128), 0, 192, 'blue', sym=False)
carve((-128, -64, -112, 64), 0, 128, 'blue', sym=False)
carve((-112, -128, 256, 128), 0, 192, 'red', sym=False)
player_start(-320, 0, 0)
key('silver', -256, 0, 0)
door((-128, -64, -112, 0), 0, 128, angle=270, key='silver', sym=False)
door((-128, 0, -112, 64), 0, 128, angle=90, key='silver', sym=False)
trigger_changelevel((128, -64, 224, 64), 0, 128, next_map='e1m2')
"""
        self.assertEqual(check.check_map(_build_sp_json(dbl_base), quiet=True, mode='sp')['sp_problems'], [])
        res_dbl = check.check_map(
            _build_sp_json(dbl_base + "carve((-192, 128, 0, 192), 0, 128, 'blue', sym=False)\n"),
            quiet=True, mode='sp',
        )
        dbl_byp = [p for p in res_dbl['sp_problems'] if p.startswith('lock bypass:')]
        self.assertEqual(len(dbl_byp), 1, res_dbl['sp_problems'])

        # 5) Downstream exit bypass via one-way drop directly to trigger_changelevel (back face
        #    of Gold Door sits on an unreachable high ledge at z=128, yet exit pit at z=0 is leaked).
        drop_exit_base = """
carve((-384, -128, -128, 128), 128, 320, 'blue', sym=False)
carve((-128, -64, -112, 64), 128, 256, 'blue', sym=False)
carve((-112, -128, 64, 128), 128, 320, 'red', sym=False)
carve((64, -128, 320, 128), 0, 320, 'gold', sym=False)
player_start(-320, 0, 128)
key('gold', -224, 0, 128)
door((-128, -64, -112, 64), 128, 256, angle=-1, key='gold', sym=False)
trigger_changelevel((160, -64, 256, 64), 0, 128, next_map='e1m2')
"""
        self.assertEqual(check.check_map(_build_sp_json(drop_exit_base), quiet=True, mode='sp')['sp_problems'], [])
        # Accidental one-way drop corridor from Start (z=128) into Exit Pit (z=0) without touching
        # the High Ledge at z=128 behind the Gold Door (64u wall separates y=128..192).
        drop_exit_leak = """
carve((-256, 128, -192, 256), 128, 256, 'blue', sym=False)
carve((-192, 192, 192, 256), 128, 256, 'blue', sym=False)
carve((128, 128, 192, 192), 0, 256, 'gold', sym=False)
"""
        res_de = check.check_map(_build_sp_json(drop_exit_base + drop_exit_leak), quiet=True, mode='sp')
        self.assertEqual(res_de['sp_problems'], [], res_de['sp_problems'])
        self.assertTrue(
            any('lock bypass: gold-locked func_door' in n and 'trigger_changelevel reachable while sealed' in n
                for n in res_de['sp_notes']),
            res_de['sp_notes'],
        )
        #    Optional Silver-key balcony room with a one-way drop back into the hub (exit in hub):
        #    must NOT block sp_problems (emits advisory sp_note, silenceable via allow_bypass=True).
        opt_drop_back = """
carve((-512, -192, 256, 128), 0, 320, 'blue', sym=False)
carve((-512, 128, 256, 192), 128, 320, 'blue', sym=False)
stairs(-448, -128, -384, 128, 'y', 0, 128, sym=False)
carve((-64, 192, 64, 208), 128, 256, 'blue', sym=False)
carve((-192, 208, 192, 448), 128, 320, 'red', sym=False)
carve((128, 384, 192, 448), 0, 320, 'red', sym=False)
carve((192, 384, 320, 448), 0, 128, 'red', sym=False)
carve((256, -64, 320, 384), 0, 128, 'red', sym=False)
player_start(-256, -128, 0)
key('silver', -256, 0, 0)
{sdoor}
trigger_changelevel((0, -160, 96, -64), 0, 128, next_map='e1m2')
"""
        res_p2 = check.check_map(
            _build_sp_json(opt_drop_back.format(
                sdoor="door((-64, 192, 64, 208), 128, 256, angle=-1, key='silver', sym=False)"
            )),
            quiet=True, mode='sp',
        )
        self.assertEqual(res_p2['sp_problems'], [], res_p2['sp_problems'])
        self.assertTrue(
            any('lock bypass: silver-locked func_door' in n and 'trigger_changelevel reachable while sealed' in n
                for n in res_p2['sp_notes']),
            res_p2['sp_notes'],
        )
        res_p2_opt = check.check_map(
            _build_sp_json(opt_drop_back.format(
                sdoor="door((-64, 192, 64, 208), 128, 256, angle=-1, key='silver', allow_bypass=True, sym=False)"
            )),
            quiet=True, mode='sp',
        )
        self.assertEqual(res_p2_opt['sp_problems'], [])
        self.assertFalse(any('lock bypass:' in n for n in res_p2_opt['sp_notes']), res_p2_opt['sp_notes'])

        # 6) Negative controls:
        #    (a) Parallel twin Silver Doors into one properly-sealed Silver Wing (2 Silver Keys) -> 0 problems
        par_silver = """
carve((-384, -192, -128, 192), 0, 192, 'blue', sym=False)
carve((-128, -160, -112, -64), 0, 128, 'blue', sym=False)
carve((-128, 64, -112, 160), 0, 128, 'blue', sym=False)
carve((-112, -192, 256, 192), 0, 192, 'red', sym=False)
player_start(-320, 0, 0)
key('silver', -256, -64, 0)
key('silver', -256, 64, 0)
door((-128, -160, -112, -64), 0, 128, angle=-1, key='silver', dont_link=True, sym=False)
door((-128, 64, -112, 160), 0, 128, angle=-1, key='silver', dont_link=True, sym=False)
trigger_changelevel((128, -64, 224, 64), 0, 128, next_map='e1m2')
"""
        self.assertEqual(check.check_map(_build_sp_json(par_silver), quiet=True, mode='sp')['sp_problems'], [])
        #    (b) Series Silver Doors (S1 -> S2 -> Exit): intact passes; leak around S2 catches S2 only
        ser_silver = """
carve((-512, -128, -256, 128), 0, 192, 'blue', sym=False)
carve((-256, -64, -240, 64), 0, 128, 'blue', sym=False)
carve((-240, -128, 128, 128), 0, 192, 'red', sym=False)
carve((128, -64, 144, 64), 0, 128, 'red', sym=False)
carve((144, -128, 448, 128), 0, 192, 'gold', sym=False)
player_start(-448, 0, 0)
key('silver', -352, 0, 0)
door((-256, -64, -240, 64), 0, 128, angle=-1, key='silver', dont_link=True, sym=False)
key('silver', -64, 0, 0)
door((128, -64, 144, 64), 0, 128, angle=-1, key='silver', dont_link=True, sym=False)
trigger_changelevel((320, -64, 416, 64), 0, 128, next_map='e1m2')
"""
        self.assertEqual(check.check_map(_build_sp_json(ser_silver), quiet=True, mode='sp')['sp_problems'], [])
        res_ser = check.check_map(
            _build_sp_json(ser_silver + "carve((64, 128, 224, 192), 0, 128, 'red', sym=False)\n"),
            quiet=True, mode='sp',
        )
        ser_byp = [p for p in res_ser['sp_problems'] if p.startswith('lock bypass:')]
        self.assertEqual(len(ser_byp), 1, res_ser['sp_problems'])
        self.assertIn('(128,-64)..(144,64)', ser_byp[0])
        #    (c) func_door_secret shortcut between two already-connected rooms -> 0 problems
        sec_shortcut = """
carve((-384, -128, 384, 128), 0, 192, 'blue', sym=False)
carve((-384, 192, 384, 320), 0, 192, 'red', sym=False)
carve((256, 128, 384, 192), 0, 192, 'red', sym=False)
carve((-64, 128, 64, 192), 0, 128, 'blue', sym=False)
player_start(-320, 0, 0)
secret_door((-64, 128, 64, 192), 0, 128, angle=0, sym=False)
trigger_changelevel((256, 208, 352, 304), 0, 128, next_map='e1m2')
"""
        self.assertEqual(check.check_map(_build_sp_json(sec_shortcut), quiet=True, mode='sp')['sp_problems'], [])
        #    (d) Skill-specific locked door bypass -> tagged with active skills only
        skill_byp = """
carve((-384, -128, -128, 128), 0, 192, 'blue', sym=False)
carve((-128, -64, -112, 64), 0, 128, 'blue', sym=False)
carve((-112, -128, 256, 128), 0, 192, 'red', sym=False)
carve((-192, 128, 0, 192), 0, 128, 'blue', sym=False)
player_start(-320, 0, 0)
key('silver', -256, 0, 0)
door((-128, -64, -112, 64), 0, 128, angle=-1, key='silver', spawnflags=256, sym=False)
trigger_changelevel((128, -64, 224, 64), 0, 128, next_map='e1m2')
"""
        res_sk = check.check_map(_build_sp_json(skill_byp), quiet=True, mode='sp')
        self.assertTrue(
            any(p.startswith('[normal/hard] lock bypass: silver-locked func_door') for p in res_sk['sp_problems']),
            res_sk['sp_problems'],
        )

    def test_sp_func_plat_respects_solid_walls_and_closed_doors(self):
        # 1) Sealed exit room behind a 16u solid wall adjacent to a func_plat must remain unreachable
        plat_wall_exit = """
carve((-512, -128, 256, 64), 0, 320, 'blue', sym=False)
player_start(-448, 0, 0)
plat((128, -64, 256, 64), z_low=0, z_high=160, thickness=16, sym=False)
carve((128, 80, 256, 256), 160, 304, 'red', sym=False)
trigger_changelevel((160, 160, 224, 240), 160, 288, next_map='e1m2')
"""
        res_wall = check.check_map(_build_sp_json(plat_wall_exit), quiet=True, mode='sp')
        self.assertTrue(
            any('exit trigger_changelevel is unreachable' in p for p in res_wall['sp_problems']),
            res_wall['sp_problems'],
        )

        # 2) Ambush closet behind a 16u solid wall next to a func_plat (sp_quench Forge Lift pattern):
        #    plat must not clip across the wall into the closet and trigger a spurious lock bypass.
        plat_closet = """
carve((128, -128, 512, 64), 0, 320, 'blue', sym=False)
carve((-128, -64, 128, 64), 160, 304, 'blue', sym=False)
carve((-128, 64, 0, 256), 160, 304, 'blue', sym=False)
carve((0, 112, 16, 224), 160, 288, 'red', sym=False)
carve((16, 80, 256, 256), 160, 304, 'red', sym=False)
player_start(448, 0, 0)
plat((128, -64, 256, 64), z_low=0, z_high=160, thickness=16, sym=False)
button((-128, 128, -120, 192), 192, 224, angle=180, target='amb_closet', wait=-1, sym=False)
door((0, 112, 16, 224), 160, 288, angle=-1, wait=-1, targetname='amb_closet', sym=False)
trigger_changelevel((-96, 160, -32, 240), 160, 288, next_map='e1m2')
"""
        res_cl = check.check_map(_build_sp_json(plat_closet), quiet=True, mode='sp')
        self.assertEqual(res_cl['sp_problems'], [], res_cl['sp_problems'])
        self.assertFalse(any('lock bypass:' in n for n in res_cl['sp_notes']), res_cl['sp_notes'])

        # 3) Locked Silver Door flush against the top edge of a func_plat:
        #    with Silver Key present -> clean pass (no false bypass through the door);
        #    without Silver Key -> exit unreachable (plat cannot hop through the closed door).
        plat_door = """
carve((-512, -128, 256, 64), 0, 320, 'blue', sym=False)
carve((128, 64, 256, 80), 160, 288, 'blue', sym=False)
carve((128, 80, 256, 256), 160, 304, 'red', sym=False)
player_start(-448, 0, 0)
{key_line}
plat((128, -64, 256, 64), z_low=0, z_high=160, thickness=16, sym=False)
door((128, 64, 256, 80), 160, 288, angle=-1, key='silver', sym=False)
trigger_changelevel((160, 160, 224, 240), 160, 288, next_map='e1m2')
"""
        res_pd_ok = check.check_map(
            _build_sp_json(plat_door.format(key_line="key('silver', -320, 0, 0)")),
            quiet=True, mode='sp',
        )
        self.assertEqual(res_pd_ok['sp_problems'], [], res_pd_ok['sp_problems'])
        res_pd_nok = check.check_map(
            _build_sp_json(plat_door.format(key_line="")),
            quiet=True, mode='sp',
        )
        self.assertTrue(
            any('exit trigger_changelevel is unreachable' in p for p in res_pd_nok['sp_problems']),
            res_pd_nok['sp_problems'],
        )

    def test_sp_lock_bypass_monotone_fast_path_parity(self):
        # Verify the monotone upper-bound BFS fast-path produces identical sp_problems and
        # sp_notes to forcing the full sealed simulation across intact chains, real leaks,
        # optional dead-end closets (not bk_ex_u), drop-back balconies, parallel same-key doors,
        # shared-targetname twin doors, drop-into-exit triggers, and non-monotone bridges.
        def _assert_parity(name, layout_code, expect_skips=None, expect_exact_sims=None):
            data = _build_sp_json(layout_code)
            stats_fast = {}
            res_fast = check.check_map(
                data, quiet=True, mode='sp',
                _lock_bypass_fast_path=True, _lock_bypass_stats=stats_fast,
            )
            stats_exact = {}
            res_exact = check.check_map(
                data, quiet=True, mode='sp',
                _lock_bypass_fast_path=False, _lock_bypass_stats=stats_exact,
            )
            self.assertEqual(res_fast['sp_problems'], res_exact['sp_problems'], f'{name} sp_problems mismatch')
            self.assertEqual(res_fast['sp_notes'], res_exact['sp_notes'], f'{name} sp_notes mismatch')
            for sk_k in ('skip_ex', 'skip_back', 'skip_bk_ex'):
                self.assertEqual(stats_exact.get(sk_k, 0), 0, f'{name} exact run must not take {sk_k}')
            if expect_skips is not None:
                got_skips = {k: stats_fast.get(k, 0) for k in ('skip_ex', 'skip_back', 'skip_bk_ex')}
                want_skips = {k: expect_skips.get(k, 0) for k in ('skip_ex', 'skip_back', 'skip_bk_ex')}
                self.assertEqual(got_skips, want_skips, f'{name} skip breakdown mismatch (stats={stats_fast})')
            if expect_exact_sims is not None:
                lo, hi = expect_exact_sims
                got = stats_fast.get('exact_sims', 0)
                self.assertTrue(lo <= got <= hi, f'{name} exact_sims={got} not in [{lo}, {hi}] (stats={stats_fast})')
            return res_fast

        # 1) Intact Silver -> Gold -> Exit chain: fast-path skips both doors via skip_ex
        intact_chain = """
carve((-512, -128, -256, 128), 0, 192, 'blue', sym=False)
carve((-256, -64, -240, 64), 0, 128, 'blue', sym=False)
carve((-240, -128, 128, 128), 0, 192, 'red', sym=False)
carve((128, -64, 144, 64), 0, 128, 'red', sym=False)
carve((144, -128, 448, 128), 0, 192, 'gold', sym=False)
player_start(-448, 0, 0)
key('silver', -352, 0, 0)
door((-256, -64, -240, 64), 0, 128, angle=-1, key='silver', sym=False)
key('gold', -64, 0, 0)
door((128, -64, 144, 64), 0, 128, angle=-1, key='gold', sym=False)
trigger_changelevel((320, -64, 416, 64), 0, 128, next_map='e1m2')
"""
        res1 = _assert_parity('intact_chain', intact_chain, expect_skips={'skip_ex': 2}, expect_exact_sims=(0, 0))
        self.assertEqual(res1['sp_problems'], [])

        # 2) Intact Silver Door + Gold Door bypass: Silver skipped via skip_ex, Gold detected identically
        gold_leak = intact_chain + "carve((64, 128, 224, 192), 0, 128, 'red', sym=False)\n"
        res2 = _assert_parity('gold_leak', gold_leak, expect_skips={'skip_ex': 1}, expect_exact_sims=(1, 1))
        self.assertEqual(len([p for p in res2['sp_problems'] if p.startswith('lock bypass:')]), 1)

        # 3) Main Gold Door to Exit (skip_ex) + optional dead-end Silver closet (skip_bk_ex)
        optional_closet = """
carve((-384, -128, 128, 128), 0, 192, 'blue', sym=False)
carve((128, -64, 144, 64), 0, 128, 'blue', sym=False)
carve((144, -128, 384, 128), 0, 192, 'gold', sym=False)
carve((-192, 128, -64, 144), 0, 128, 'blue', sym=False)
carve((-256, 144, 0, 320), 0, 192, 'red', sym=False)
player_start(-320, 0, 0)
key('silver', -256, -64, 0)
key('gold', -128, -64, 0)
door((-192, 128, -64, 144), 0, 128, angle=-1, key='silver', sym=False)
door((128, -64, 144, 64), 0, 128, angle=-1, key='gold', sym=False)
trigger_changelevel((256, -64, 352, 64), 0, 128, next_map='e1m2')
"""
        res3 = _assert_parity(
            'optional_closet', optional_closet,
            expect_skips={'skip_ex': 1, 'skip_bk_ex': 1}, expect_exact_sims=(0, 0),
        )
        self.assertEqual(res3['sp_problems'], [])

        # 4) Optional Silver-key balcony with one-way drop back into hub (bk_ex_u=True -> exact sim -> sp_note)
        optional_drop_back = """
carve((-384, -128, 256, 128), 0, 256, 'blue', sym=False)
carve((-256, 128, -128, 256), 0, 256, 'blue', sym=False)
stairs(-256, 128, -128, 256, 'y', 0, 64, sym=False)
carve((-256, 256, -128, 384), 64, 256, 'blue', sym=False)
carve((-128, 288, -112, 352), 64, 192, 'blue', sym=False)
carve((-112, 256, 128, 384), 64, 256, 'red', sym=False)
carve((0, 128, 128, 256), 64, 256, 'red', sym=False)
player_start(-320, 0, 0)
key('silver', -192, 0, 0)
door((-128, 288, -112, 352), 64, 192, angle=-1, key='silver', sym=False)
trigger_changelevel((128, -64, 224, 64), 0, 128, next_map='e1m2')
"""
        res4 = _assert_parity('optional_drop_back', optional_drop_back, expect_skips={}, expect_exact_sims=(1, 1))
        self.assertEqual(res4['sp_problems'], [])
        self.assertTrue(any('lock bypass: silver-locked func_door' in n for n in res4['sp_notes']))

        # 5) Parallel same-color Silver doors (has_other_same_k=True -> exact sim, no false positive)
        parallel_silver = """
carve((-384, -192, -128, 192), 0, 192, 'blue', sym=False)
carve((-128, 64, -112, 160), 0, 128, 'blue', sym=False)
carve((-128, -160, -112, -64), 0, 128, 'blue', sym=False)
carve((-112, -192, 256, 192), 0, 192, 'red', sym=False)
player_start(-320, 0, 0)
key('silver', -256, 0, 0)
door((-128, 64, -112, 160), 0, 128, angle=-1, key='silver', dont_link=True, sym=False)
door((-128, -160, -112, -64), 0, 128, angle=-1, key='silver', dont_link=True, sym=False)
trigger_changelevel((128, -64, 224, 64), 0, 128, next_map='e1m2')
"""
        res5 = _assert_parity('parallel_silver', parallel_silver, expect_skips={}, expect_exact_sims=(2, 2))
        self.assertEqual(res5['sp_problems'], [])

        # 6) Shared-targetname twin dead-end closets (len(seal_mids) > len(members) -> two skip_bk_ex)
        twin_closets = """
carve((-384, -128, 256, 128), 0, 192, 'blue', sym=False)
carve((-192, 128, -64, 144), 0, 128, 'blue', sym=False)
carve((-256, 144, 0, 320), 0, 192, 'red', sym=False)
carve((-192, -144, -64, -128), 0, 128, 'blue', sym=False)
carve((-256, -320, 0, -144), 0, 192, 'red', sym=False)
player_start(-320, 0, 0)
button((-384, -32, -376, 32), 32, 64, angle=180, target='twins', wait=-1, sym=False)
door((-192, 128, -64, 144), 0, 128, angle=-1, targetname='twins', wait=-1, sym=False)
door((-192, -144, -64, -128), 0, 128, angle=-1, targetname='twins', wait=-1, sym=False)
trigger_changelevel((128, -64, 224, 64), 0, 128, next_map='e1m2')
"""
        res6 = _assert_parity('twin_closets', twin_closets, expect_skips={'skip_bk_ex': 2}, expect_exact_sims=(0, 0))
        self.assertEqual(res6['sp_problems'], [])
        self.assertEqual([n for n in res6['sp_notes'] if 'lock bypass:' in n], [])

        # 6b) Nested shared-targetname airlock doors off a hub with the exit:
        #     sealing the shared targetname isolates the inner door so r_u reaches neither side of it
        #     (back_u is empty -> skip_back=1), while the outer door takes skip_bk_ex=1.
        nested_airlock = """
carve((-384, -128, 256, 128), 0, 192, 'blue', sym=False)
carve((-192, 128, -64, 144), 0, 128, 'blue', sym=False)
carve((-256, 144, 0, 256), 0, 192, 'red', sym=False)
carve((-192, 256, -64, 272), 0, 128, 'red', sym=False)
carve((-256, 272, 0, 384), 0, 192, 'gold', sym=False)
player_start(-320, 0, 0)
button((-384, -32, -376, 32), 32, 64, angle=180, target='airlock', wait=-1, sym=False)
door((-192, 128, -64, 144), 0, 128, angle=-1, targetname='airlock', wait=-1, sym=False)
door((-192, 256, -64, 272), 0, 128, angle=-1, targetname='airlock', wait=-1, sym=False)
trigger_changelevel((128, -64, 224, 64), 0, 128, next_map='e1m2')
"""
        res6b = _assert_parity(
            'nested_airlock', nested_airlock,
            expect_skips={'skip_bk_ex': 1, 'skip_back': 1}, expect_exact_sims=(0, 0),
        )
        self.assertEqual(res6b['sp_problems'], [])
        self.assertEqual([n for n in res6b['sp_notes'] if 'lock bypass:' in n], [])

        # 7) One-way drop through a mid-air exit trigger in a pit behind a Gold Door (exercises _trigger_fall_nodes)
        drop_exit = """
carve((-384, -128, -128, 128), 128, 320, 'blue', sym=False)
carve((-128, -64, -112, 64), 128, 256, 'blue', sym=False)
carve((-112, -128, 64, 128), 128, 320, 'red', sym=False)
carve((64, -128, 256, 128), 0, 320, 'gold', sym=False)
carve((-256, 128, -192, 256), 128, 256, 'blue', sym=False)
carve((-192, 192, 192, 256), 128, 256, 'blue', sym=False)
carve((96, 128, 192, 192), 128, 256, 'blue', sym=False)
player_start(-320, 0, 128)
key('gold', -224, 0, 128)
door((-128, -64, -112, 64), 128, 256, angle=-1, key='gold', sym=False)
trigger_changelevel((96, -64, 192, 64), 64, 112, next_map='e1m2')
"""
        res7 = _assert_parity('drop_exit', drop_exit, expect_skips={}, expect_exact_sims=(1, 1))
        self.assertEqual(res7['sp_problems'], [])
        self.assertTrue(
            any('lock bypass: gold-locked func_door' in n and 'trigger_changelevel reachable while sealed' in n
                for n in res7['sp_notes']),
            res7['sp_notes'],
        )

        # 8) Non-monotone bridges: sim_monotone is False so fast-path must safely fall back to exact sim.
        #    (a) killtarget-removed horizontal bridge + Gold Door
        non_monotone_kill = """
carve((-512, -128, -256, 128), 128, 320, 'blue', sym=False)
carve((-256, -128, 0, 128), 0, 320, 'blue', sym=False)
carve((0, -128, 256, 128), 128, 320, 'red', sym=False)
carve((256, -64, 272, 64), 128, 256, 'red', sym=False)
carve((272, -128, 512, 128), 128, 320, 'gold', sym=False)
player_start(-448, 0, 128)
door((-256, -64, 0, 64), 112, 128, angle=-2, targetname='drop_br', wait=-1, sym=False)
trigger_once((32, -64, 96, 64), 128, 256, killtarget='drop_br', sym=False)
key('gold', 160, 0, 128)
door((256, -64, 272, 64), 128, 256, angle=-1, key='gold', sym=False)
trigger_changelevel((384, -64, 480, 64), 128, 256, next_map='e1m2')
"""
        res8a = _assert_parity('non_monotone_kill', non_monotone_kill, expect_skips={}, expect_exact_sims=(1, 1))
        self.assertEqual(res8a['sp_problems'], [])

        #    (b) wait=-1 rising bridge whose unreached init phase leaves active_door_phases (d1m3 pattern)
        non_monotone_rise = """
carve((-512, -128, -256, 128), 256, 448, 'blue', sym=False)
carve((-256, -64, -240, 64), 256, 384, 'blue', sym=False)
carve((-240, -128, -192, 128), 256, 448, 'blue', sym=False)
carve((-192, -128, 0, 128), 128, 448, 'blue', sym=False)
carve((0, -128, 256, 128), 256, 448, 'red', sym=False)
carve((256, -64, 272, 64), 256, 384, 'red', sym=False)
carve((272, -128, 512, 128), 256, 448, 'gold', sym=False)
player_start(-448, 0, 256)
key('silver', -384, 0, 256)
button((-512, -32, -504, 32), 288, 320, angle=180, target='rise_br', wait=-1, sym=False)
door((-256, -64, -240, 64), 256, 384, angle=-1, key='silver', sym=False)
door((-192, -64, 0, 64), 16, 144, angle=-1, lip=16, targetname='rise_br', wait=-1, sym=False)
key('gold', 160, 0, 256)
door((256, -64, 272, 64), 256, 384, angle=-1, key='gold', sym=False)
trigger_changelevel((384, -64, 480, 64), 256, 384, next_map='e1m2')
"""
        res8b = _assert_parity('non_monotone_rise', non_monotone_rise, expect_skips={}, expect_exact_sims=(2, 3))
        self.assertEqual(res8b['sp_problems'], [])



@unittest.skipUnless(HAS_NUMBA, 'vprofile.py requires numba')
class TestVprofileSpVerification(unittest.TestCase):
    def test_bsp_hull2_monster_clearance_and_liquids(self):
        # Room x=0..512, y=0..512, z=0..256; low overhang box at x=256..512, y=256..512, z=72..256 (72u headroom)
        # Water pool box at x=320..448, y=64..192, z=0..96
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / 'sp_hull2.bsp'
            _write_synthetic_sp_bsp(
                p,
                room=(0.0, 0.0, 0.0, 512.0, 512.0, 256.0),
                world_boxes=[(256.0, 256.0, 72.0, 512.0, 512.0, 256.0)],
                water_boxes=[(320.0, 64.0, 0.0, 448.0, 192.0, 96.0)],
                submodels=[
                    dict(classname='trigger_changelevel', box=(128.0, 400.0, 0.0, 192.0, 464.0, 128.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '128 128 24'},
                    # Valid hull-1 under 72u ceiling (fits 56u hull-1)
                    {'classname': 'monster_army', 'origin': '352 384 24'},
                    # Valid hull-2 in open 256u room
                    {'classname': 'monster_ogre', 'origin': '192 256 24'},
                    # Valid fly monster in mid-air
                    {'classname': 'monster_wizard', 'origin': '192 128 160'},
                    # Valid swim monster in water
                    {'classname': 'monster_fish', 'origin': '384 128 48'},
                    # Crucified zombie embedded at x=4 (must be skipped!)
                    {'classname': 'monster_zombie', 'origin': '4 256 64', 'spawnflags': '1'},
                    # Disjoint-skill pair at same coords (valid)
                    {'classname': 'monster_knight', 'origin': '128 320 24', 'spawnflags': '1536'},
                    {'classname': 'monster_hell_knight', 'origin': '128 320 24', 'spawnflags': '768'},
                    # INVALID: hull-2 Shambler at x=24 (clear in hull-1 x>=16, STUCK in hull-2 x<32!)
                    {'classname': 'monster_shambler', 'origin': '24 128 24'},
                    # INVALID: hull-2 Dog under 72u overhang (clear in hull-1 56u, STUCK in hull-2 88u!)
                    {'classname': 'monster_dog', 'origin': '416 384 24'},
                    # INVALID: swim monster in dry air
                    {'classname': 'monster_fish', 'origin': '128 224 48'},
                ],
            )
            res = vprofile.profile(str(p), mode='sp', map_json=False, check_only=True)
            chk = res['_check']
            self.assertEqual(chk['sp_problems'], [])
            bad_classes = {m['classname']: '; '.join(m['reasons']) for m in chk['monsters_clipped']}
            self.assertIn('monster_shambler', bad_classes)
            self.assertIn('hull-2', bad_classes['monster_shambler'])
            self.assertIn('monster_dog', bad_classes)
            self.assertIn('hull-2', bad_classes['monster_dog'])
            self.assertIn('monster_fish', bad_classes)
            self.assertIn('not in water', bad_classes['monster_fish'])
            self.assertNotIn('monster_army', bad_classes)
            self.assertNotIn('monster_ogre', bad_classes)
            self.assertNotIn('monster_wizard', bad_classes)
            self.assertNotIn('monster_zombie', bad_classes)
            self.assertNotIn('monster_knight', bad_classes)
            self.assertNotIn('monster_hell_knight', bad_classes)

    def test_bsp_sp_progression_lock_and_key_targeted_plat_and_one_way_drop(self):
        # Layout (x=0..896, y=0..384, z=0..320):
        # - Start ledge x=0..192, z=128 (solid pedestal z=0..128) -> one-way drop to x=192..384, z=0 (Silver key)
        # - Dividing wall at x=384..416 with doorway y=128..256 sealed by Silver-locked func_door
        # - Lift hall x=416..640, z=0 with button triggering func_plat (x=544..640, y=128..256, z=0->128)
        # - Upper exit deck x=640..896, z=128 (solid pedestal z=0..128) with trigger_changelevel
        # - Dead-end secret alcove along south wall behind func_door_secret (no items/triggers)
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / 'sp_prog.bsp'
            _write_synthetic_sp_bsp(
                p,
                room=(0.0, 0.0, 0.0, 896.0, 384.0, 320.0),
                world_boxes=[
                    (0.0, 0.0, 0.0, 192.0, 384.0, 128.0),      # upper start deck (one-way drop)
                    (384.0, 0.0, 0.0, 416.0, 128.0, 320.0),    # south half of divider wall
                    (384.0, 256.0, 0.0, 416.0, 384.0, 320.0),  # north half of divider wall
                    (640.0, 0.0, 0.0, 896.0, 384.0, 128.0),    # upper exit deck
                ],
                submodels=[
                    dict(classname='func_door', box=(384.0, 128.0, 0.0, 416.0, 256.0, 128.0),
                         keys={'spawnflags': '16', 'angle': '-1'}),
                    dict(classname='func_button', box=(416.0, 64.0, 32.0, 424.0, 96.0, 64.0),
                         keys={'angle': '180', 'target': 'exit_lift'}),
                    dict(classname='func_plat', box=(544.0, 128.0, 112.0, 640.0, 256.0, 128.0),
                         keys={'height': '128', 'speed': '150', 'targetname': 'exit_lift'}),
                    dict(classname='trigger_changelevel', box=(768.0, 128.0, 128.0, 864.0, 256.0, 256.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 192 152'},
                    {'classname': 'info_player_coop', 'origin': '96 96 152'},
                    {'classname': 'item_key1', 'origin': '288 192 32'},
                    {'classname': 'monster_ogre', 'origin': '720 192 152'},
                ],
            )
            res = vprofile.profile(str(p), mode='sp', map_json=False, check_only=True)
            chk = res['_check']
            self.assertEqual(chk['sp_problems'], [])
            self.assertEqual(chk['sp_wiring_warnings'], [])
            self.assertEqual(chk['monsters_clipped'], [])
            self.assertEqual(chk['trapped'], [])
            self.assertEqual(chk['pockets'], [])
            buf = io.StringIO()
            with redirect_stdout(buf):
                vprofile.check_report(res)
            self.assertIn('SP progression & lock-and-key checks clear', buf.getvalue())

    def test_bsp_sp_softlocks_key_behind_door_skill_counter_and_pre_key_drop(self):
        # 1) Key behind its own Silver door -> softlock
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / 'softlock_key.bsp'
            _write_synthetic_sp_bsp(
                p,
                room=(0.0, 0.0, 0.0, 640.0, 256.0, 192.0),
                world_boxes=[
                    (288.0, 0.0, 0.0, 320.0, 64.0, 192.0),
                    (288.0, 192.0, 0.0, 320.0, 256.0, 192.0),
                ],
                submodels=[
                    dict(classname='func_door', box=(288.0, 64.0, 0.0, 320.0, 192.0, 128.0),
                         keys={'spawnflags': '16', 'angle': '-1'}),
                    dict(classname='trigger_changelevel', box=(512.0, 64.0, 0.0, 608.0, 192.0, 128.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 128 24'},
                    {'classname': 'item_key1', 'origin': '448 128 32'},
                ],
            )
            res = vprofile.profile(str(p), mode='sp', map_json=False, check_only=True)
            joined = '\n'.join(res['_check']['sp_problems'])
            self.assertIn('silver-locked', joined)
            self.assertIn('trigger_changelevel is unreachable', joined)
            self.assertIn(('item_key1', (448, 128, 32), False), res['_check']['items_unreached'])

        # 2) Skill-specific trigger_counter softlock (1 of 2 grunts has not_easy=256)
        with tempfile.TemporaryDirectory() as tmp:
            p2 = pathlib.Path(tmp) / 'softlock_skill.bsp'
            _write_synthetic_sp_bsp(
                p2,
                room=(0.0, 0.0, 0.0, 640.0, 256.0, 192.0),
                world_boxes=[
                    (288.0, 0.0, 0.0, 320.0, 64.0, 192.0),
                    (288.0, 192.0, 0.0, 320.0, 256.0, 192.0),
                ],
                submodels=[
                    dict(classname='func_door', box=(288.0, 64.0, 0.0, 320.0, 192.0, 128.0),
                         keys={'targetname': 'exit_gate', 'angle': '-1'}),
                    dict(classname='trigger_changelevel', box=(512.0, 64.0, 0.0, 608.0, 192.0, 128.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 128 24'},
                    {'classname': 'monster_army', 'origin': '192 64 24', 'target': 'cnt1'},
                    {'classname': 'monster_army', 'origin': '192 192 24', 'spawnflags': '256', 'target': 'cnt1'},
                    {'classname': 'trigger_counter', 'origin': '160 128 64',
                     'targetname': 'cnt1', 'target': 'exit_gate', 'count': '2'},
                ],
            )
            res2 = vprofile.profile(str(p2), mode='sp', map_json=False, check_only=True)
            joined2 = '\n'.join(res2['_check']['sp_problems'])
            self.assertIn('[easy]', joined2)
            self.assertIn('1/2 reachable activation', joined2)
            self.assertNotIn('[normal]', joined2)

        # 3) Pre-key one-way drop softlock
        with tempfile.TemporaryDirectory() as tmp:
            p3 = pathlib.Path(tmp) / 'softlock_drop.bsp'
            _write_synthetic_sp_bsp(
                p3,
                room=(0.0, 0.0, 0.0, 768.0, 256.0, 320.0),
                world_boxes=[
                    (0.0, 0.0, 0.0, 224.0, 256.0, 128.0),      # upper start + Silver key deck
                    (448.0, 0.0, 0.0, 480.0, 64.0, 320.0),
                    (448.0, 192.0, 0.0, 480.0, 256.0, 320.0),
                ],
                submodels=[
                    dict(classname='func_door', box=(448.0, 64.0, 0.0, 480.0, 192.0, 128.0),
                         keys={'spawnflags': '16', 'angle': '-1'}),
                    dict(classname='trigger_changelevel', box=(640.0, 64.0, 0.0, 736.0, 192.0, 128.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 64 152'},
                    {'classname': 'item_key1', 'origin': '96 192 160'},
                ],
            )
            res3 = vprofile.profile(str(p3), mode='sp', map_json=False, check_only=True)
            self.assertTrue(
                any('one-way drop bypasses required silver key' in s for s in res3['_check']['sp_problems']),
                res3['_check']['sp_problems'],
            )

    def test_bsp_sp_wiring_warnings_and_secret_alcove_exemption(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / 'sp_wiring_secret.bsp'
            # Main room x=0..512, y=0..256 + deep secret alcove x=64..128, y=256..480 (64 wide x 224 deep)
            # bounded by solid wings x=0..64, y=256..480 and x=128..512, y=256..480
            _write_synthetic_sp_bsp(
                p,
                room=(0.0, 0.0, 0.0, 512.0, 480.0, 256.0),
                world_boxes=[
                    (0.0, 256.0, 0.0, 64.0, 480.0, 256.0),
                    (128.0, 256.0, 0.0, 512.0, 480.0, 256.0),
                ],
                submodels=[
                    dict(classname='trigger_secret', box=(64.0, 320.0, 0.0, 128.0, 448.0, 128.0)),
                    dict(classname='trigger_hurt', box=(256.0, 160.0, 0.0, 320.0, 224.0, 64.0),
                         keys={'targetname': 'lava_hurt', 'dmg': '20'}),
                    dict(classname='trigger_once', box=(192.0, 64.0, 0.0, 256.0, 128.0, 128.0),
                         keys={'target': 'lava_hurt'}),
                    dict(classname='trigger_once', box=(192.0, 144.0, 0.0, 256.0, 208.0, 128.0),
                         keys={'target': 'both_tgt', 'killtarget': 'lava_hurt'}),
                    dict(classname='trigger_changelevel', box=(416.0, 64.0, 0.0, 480.0, 192.0, 128.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 128 24'},
                    {'classname': 'trigger_relay', 'origin': '160 128 64', 'targetname': 'orphan_tn', 'target': 'missing_tgt'},
                    {'classname': 'trigger_relay', 'origin': '160 160 64', 'targetname': 'both_tgt'},
                    {'classname': 'monster_boss', 'origin': '352 128 24'},
                ],
            )
            res = vprofile.profile(str(p), mode='sp', map_json=False, check_only=True)
            chk = res['_check']
            self.assertEqual(chk['pockets'], [])  # secret alcove exempted by trigger_secret!
            warns = '\n'.join(chk['sp_wiring_warnings'])
            self.assertIn("dangling target 'missing_tgt'", warns)
            self.assertIn("target 'lava_hurt' only hits entity with no .use handler", warns)
            self.assertIn("unreferenced targetname 'orphan_tn'", warns)
            self.assertIn("sets both target='both_tgt' and killtarget='lava_hurt'", warns)
            self.assertIn('monster_boss has no targetname', warns)

    def test_arena_teleporter_count_preserved_for_midair_dest(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / 'tele_count.bsp'
            _write_synthetic_sp_bsp(
                p,
                room=(0.0, 0.0, 0.0, 512.0, 256.0, 256.0),
                submodels=[
                    dict(classname='trigger_teleport', box=(64.0, 64.0, 0.0, 128.0, 128.0, 64.0),
                         keys={'target': 't_air'}),
                    dict(classname='trigger_teleport', box=(192.0, 64.0, 0.0, 256.0, 128.0, 64.0),
                         keys={'target': 't_gated', 'targetname': 'gate_tele'}),
                ],
                point_ents=[
                    {'classname': 'info_player_deathmatch', 'origin': '320 128 24'},
                    {'classname': 'info_teleport_destination', 'origin': '384 128 192', 'targetname': 't_air'},
                    {'classname': 'info_teleport_destination', 'origin': '384 192 24', 'targetname': 't_gated'},
                ],
            )
            res_arena = vprofile.profile(str(p), mode='arena', map_json=False, check_only=True)
            self.assertEqual(res_arena['teleporters'], 2)
            res_sp = vprofile.profile(str(p), mode='sp', map_json=False, check_only=True)
            self.assertEqual(res_sp['teleporters'], 1)

    def test_bsp_sp_button_with_targetname_touchable_and_remote(self):
        # 1) Button with targetname can still be touched directly
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / 'btn_tname.bsp'
            _write_synthetic_sp_bsp(
                p,
                room=(0.0, 0.0, 0.0, 640.0, 256.0, 192.0),
                world_boxes=[
                    (288.0, 0.0, 0.0, 320.0, 64.0, 192.0),
                    (288.0, 192.0, 0.0, 320.0, 256.0, 192.0),
                ],
                submodels=[
                    dict(classname='func_button', box=(160.0, 240.0, 32.0, 192.0, 256.0, 64.0),
                         keys={'angle': '90', 'targetname': 'named_btn', 'target': 'gate1'}),
                    dict(classname='func_door', box=(288.0, 64.0, 0.0, 320.0, 192.0, 128.0),
                         keys={'targetname': 'gate1', 'angle': '-1'}),
                    dict(classname='trigger_changelevel', box=(512.0, 64.0, 0.0, 608.0, 192.0, 128.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 128 24'},
                ],
            )
            res = vprofile.profile(str(p), mode='sp', map_json=False, check_only=True)
            self.assertEqual(res['_check']['sp_problems'], [])

        # 2) Button behind closed door can be fired remotely via targetname without a player nearby
        with tempfile.TemporaryDirectory() as tmp:
            p2 = pathlib.Path(tmp) / 'btn_remote.bsp'
            _write_synthetic_sp_bsp(
                p2,
                room=(0.0, 0.0, 0.0, 640.0, 256.0, 192.0),
                world_boxes=[
                    (288.0, 0.0, 0.0, 320.0, 64.0, 192.0),
                    (288.0, 192.0, 0.0, 320.0, 256.0, 192.0),
                ],
                submodels=[
                    dict(classname='trigger_once', box=(160.0, 96.0, 0.0, 224.0, 160.0, 128.0),
                         keys={'target': 'remote_btn'}),
                    dict(classname='func_button', box=(416.0, 240.0, 32.0, 448.0, 256.0, 64.0),
                         keys={'angle': '90', 'targetname': 'remote_btn', 'target': 'gate1'}),
                    dict(classname='func_door', box=(288.0, 64.0, 0.0, 320.0, 192.0, 128.0),
                         keys={'targetname': 'gate1', 'angle': '-1'}),
                    dict(classname='trigger_changelevel', box=(512.0, 64.0, 0.0, 608.0, 192.0, 128.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 128 24'},
                ],
            )
            res2 = vprofile.profile(str(p2), mode='sp', map_json=False, check_only=True)
            self.assertEqual(res2['_check']['sp_problems'], [])

    def test_bsp_sp_key_consumption_and_linked_double_doors(self):
        # 1) Two sequential silver doors with 1 silver key -> softlock + unreachable exit
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / 'two_silver.bsp'
            _write_synthetic_sp_bsp(
                p,
                room=(0.0, 0.0, 0.0, 896.0, 256.0, 192.0),
                world_boxes=[
                    (256.0, 0.0, 0.0, 288.0, 64.0, 192.0),
                    (256.0, 192.0, 0.0, 288.0, 256.0, 192.0),
                    (544.0, 0.0, 0.0, 576.0, 64.0, 192.0),
                    (544.0, 192.0, 0.0, 576.0, 256.0, 192.0),
                ],
                submodels=[
                    dict(classname='func_door', box=(256.0, 64.0, 0.0, 288.0, 192.0, 128.0),
                         keys={'spawnflags': '16', 'angle': '-1'}),
                    dict(classname='func_door', box=(544.0, 64.0, 0.0, 576.0, 192.0, 128.0),
                         keys={'spawnflags': '16', 'angle': '-1'}),
                    dict(classname='trigger_changelevel', box=(768.0, 64.0, 0.0, 864.0, 192.0, 128.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '64 128 24'},
                    {'classname': 'item_key1', 'origin': '160 128 32'},
                ],
            )
            res = vprofile.profile(str(p), mode='sp', map_json=False, check_only=True)
            joined = '\n'.join(res['_check']['sp_problems'])
            self.assertIn('2 silver-locked door(s) require 2 item_key1', joined)
            self.assertIn('trigger_changelevel is unreachable', joined)

        # 2) Linked double silver door (two touching halves) with 1 silver key -> valid
        with tempfile.TemporaryDirectory() as tmp:
            p2 = pathlib.Path(tmp) / 'double_silver.bsp'
            _write_synthetic_sp_bsp(
                p2,
                room=(0.0, 0.0, 0.0, 640.0, 256.0, 192.0),
                world_boxes=[
                    (288.0, 0.0, 0.0, 320.0, 64.0, 192.0),
                    (288.0, 192.0, 0.0, 320.0, 256.0, 192.0),
                ],
                submodels=[
                    dict(classname='func_door', box=(288.0, 64.0, 0.0, 320.0, 128.0, 128.0),
                         keys={'spawnflags': '16', 'angle': '270'}),
                    dict(classname='func_door', box=(288.0, 128.0, 0.0, 320.0, 192.0, 128.0),
                         keys={'spawnflags': '16', 'angle': '90'}),
                    dict(classname='trigger_changelevel', box=(512.0, 64.0, 0.0, 608.0, 192.0, 128.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '64 128 24'},
                    {'classname': 'item_key1', 'origin': '160 128 32'},
                ],
            )
            res2 = vprofile.profile(str(p2), mode='sp', map_json=False, check_only=True)
            self.assertEqual(res2['_check']['sp_problems'], [])

    def test_bsp_sp_doors_used_as_bridges_and_lifts(self):
        # 1) DOOR_START_OPEN extending bridge across a 192u pit (too wide to jump)
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / 'door_bridge.bsp'
            _write_synthetic_sp_bsp(
                p,
                room=(0.0, 0.0, 0.0, 768.0, 256.0, 256.0),
                world_boxes=[
                    (0.0, 0.0, 0.0, 256.0, 256.0, 128.0),      # west deck z=128
                    (448.0, 0.0, 0.0, 768.0, 256.0, 128.0),    # east deck z=128 (192u chasm)
                ],
                submodels=[
                    dict(classname='func_button', box=(128.0, 240.0, 160.0, 160.0, 256.0, 192.0),
                         keys={'angle': '90', 'target': 'ext_bridge'}),
                    dict(classname='func_door', box=(256.0, 64.0, 112.0, 448.0, 192.0, 128.0),
                         keys={'spawnflags': '1', 'angle': '180', 'lip': '8', 'wait': '-1', 'targetname': 'ext_bridge'}),
                    dict(classname='trigger_changelevel', box=(640.0, 64.0, 128.0, 736.0, 192.0, 224.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 128 152'},
                ],
            )
            res = vprofile.profile(str(p), mode='sp', map_json=False, check_only=True)
            self.assertEqual(res['_check']['sp_problems'], [])

        # 2) Vertical func_door lift raising from z=0 to z=112
        with tempfile.TemporaryDirectory() as tmp:
            p2 = pathlib.Path(tmp) / 'door_lift.bsp'
            _write_synthetic_sp_bsp(
                p2,
                room=(0.0, 0.0, 0.0, 640.0, 256.0, 256.0),
                world_boxes=[
                    (384.0, 0.0, 0.0, 640.0, 256.0, 112.0),    # upper east deck z=112
                ],
                submodels=[
                    dict(classname='func_button', box=(128.0, 240.0, 32.0, 160.0, 256.0, 64.0),
                         keys={'angle': '90', 'target': 'lift1'}),
                    dict(classname='func_door', box=(288.0, 64.0, -120.0, 384.0, 192.0, 0.0),
                         keys={'angle': '-1', 'lip': '8', 'targetname': 'lift1'}),
                    dict(classname='trigger_changelevel', box=(512.0, 64.0, 112.0, 608.0, 192.0, 224.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 128 24'},
                ],
            )
            res2 = vprofile.profile(str(p2), mode='sp', map_json=False, check_only=True)
            self.assertEqual(res2['_check']['sp_problems'], [])

    def test_bsp_sp_one_way_drop_bypasses_required_button(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / 'drop_btn.bsp'
            _write_synthetic_sp_bsp(
                p,
                room=(0.0, 0.0, 0.0, 768.0, 256.0, 320.0),
                world_boxes=[
                    (0.0, 0.0, 0.0, 224.0, 256.0, 128.0),      # upper start + button deck
                    (448.0, 0.0, 0.0, 480.0, 64.0, 320.0),
                    (448.0, 192.0, 0.0, 480.0, 256.0, 320.0),
                ],
                submodels=[
                    dict(classname='func_button', box=(64.0, 240.0, 160.0, 96.0, 256.0, 192.0),
                         keys={'angle': '90', 'target': 'exit_gate'}),
                    dict(classname='func_door', box=(448.0, 64.0, 0.0, 480.0, 192.0, 128.0),
                         keys={'targetname': 'exit_gate', 'angle': '-1'}),
                    dict(classname='trigger_changelevel', box=(640.0, 64.0, 0.0, 736.0, 192.0, 128.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 64 152'},
                ],
            )
            res = vprofile.profile(str(p), mode='sp', map_json=False, check_only=True)
            self.assertTrue(
                any('one-way drop bypasses required func_button' in s for s in res['_check']['sp_problems']),
                res['_check']['sp_problems'],
            )

    def test_bsp_sp_monster_closet_teleport_in_counts_as_killable(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / 'monster_closet.bsp'
            # Main arena y=0..256 (x=0..640) + sealed closet y=320..448 (x=64..256) separated by solid wall y=256..320
            _write_synthetic_sp_bsp(
                p,
                room=(0.0, 0.0, 0.0, 640.0, 448.0, 192.0),
                world_boxes=[
                    (0.0, 256.0, 0.0, 640.0, 320.0, 192.0),    # solid divider sealing closet
                    (288.0, 0.0, 0.0, 320.0, 64.0, 192.0),
                    (288.0, 192.0, 0.0, 320.0, 256.0, 192.0),
                ],
                submodels=[
                    dict(classname='trigger_once', box=(128.0, 96.0, 0.0, 192.0, 160.0, 128.0),
                         keys={'target': 'ambush_tele'}),
                    dict(classname='trigger_teleport', box=(160.0, 352.0, 0.0, 224.0, 416.0, 96.0),
                         keys={'targetname': 'ambush_tele', 'target': 'ambush_dst'}),
                    dict(classname='func_door', box=(288.0, 64.0, 0.0, 320.0, 192.0, 128.0),
                         keys={'targetname': 'exit_gate', 'angle': '-1'}),
                    dict(classname='trigger_changelevel', box=(512.0, 64.0, 0.0, 608.0, 192.0, 128.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '64 128 24'},
                    {'classname': 'info_teleport_destination', 'origin': '224 128 32', 'targetname': 'ambush_dst'},
                    {'classname': 'monster_army', 'origin': '96 384 24', 'target': 'wave_cnt'},
                    {'classname': 'monster_army', 'origin': '192 384 24', 'target': 'wave_cnt'},
                    {'classname': 'trigger_counter', 'origin': '160 128 64',
                     'targetname': 'wave_cnt', 'target': 'exit_gate', 'count': '2'},
                ],
            )
            res = vprofile.profile(str(p), mode='sp', map_json=False, check_only=True)
            self.assertEqual(res['_check']['sp_problems'], [])

    def test_bsp_monster_standing_on_door_or_train_has_floor_support(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / 'mon_mover.bsp'
            # Tall 512u room so monsters at z=320 have NO static world floor within 256u below!
            _write_synthetic_sp_bsp(
                p,
                room=(0.0, 0.0, 0.0, 512.0, 256.0, 512.0),
                submodels=[
                    dict(classname='func_door', box=(64.0, 64.0, 304.0, 192.0, 192.0, 320.0),
                         keys={'angle': '-2'}),
                    # func_train authored at (0,0,0)..(128,128,16) moves to path_corner p1 at (256, 64, 304)
                    dict(classname='func_train', box=(0.0, 0.0, 0.0, 128.0, 128.0, 16.0),
                         keys={'target': 'p1'}),
                    dict(classname='trigger_changelevel', box=(416.0, 64.0, 0.0, 480.0, 192.0, 128.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '64 128 24'},
                    {'classname': 'path_corner', 'origin': '256 64 304', 'targetname': 'p1'},
                    {'classname': 'monster_army', 'origin': '128 128 344'},  # stands on func_door top z=320
                    {'classname': 'monster_army', 'origin': '320 128 344'},  # stands on func_train top z=320
                    {'classname': 'monster_army', 'origin': '448 128 344'},  # genuinely hovering >256u over air!
                ],
            )
            res = vprofile.profile(str(p), mode='sp', map_json=False, check_only=True)
            clipped = res['_check']['monsters_clipped']
            self.assertEqual(len(clipped), 1, clipped)
            self.assertEqual(clipped[0]['origin'], (448, 128, 344))

    def test_bsp_sp_shootable_button_in_high_recessed_niche_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / 'niche_btn.bsp'
            # Main hall y=0..448, high recessed niche y=448..512 at z=160..224 (solid lip below z=160)
            _write_synthetic_sp_bsp(
                p,
                room=(0.0, 0.0, 0.0, 768.0, 512.0, 256.0),
                world_boxes=[
                    (0.0, 448.0, 0.0, 448.0, 512.0, 160.0),    # solid wall beneath niche (blocks underneath!)
                    (0.0, 448.0, 160.0, 192.0, 512.0, 256.0),  # west niche cheek
                    (256.0, 448.0, 160.0, 448.0, 512.0, 256.0),# east niche cheek
                    (448.0, 0.0, 0.0, 480.0, 160.0, 256.0),    # south divider
                    (448.0, 288.0, 0.0, 480.0, 512.0, 256.0),  # north divider
                ],
                submodels=[
                    dict(classname='func_button', box=(208.0, 496.0, 176.0, 240.0, 512.0, 208.0),
                         keys={'angle': '90', 'health': '1', 'target': 'niche_gate'}),
                    dict(classname='func_door', box=(448.0, 160.0, 0.0, 480.0, 288.0, 128.0),
                         keys={'targetname': 'niche_gate', 'angle': '-1'}),
                    dict(classname='trigger_changelevel', box=(640.0, 160.0, 0.0, 736.0, 288.0, 128.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '224 96 24'},
                ],
            )
            res = vprofile.profile(str(p), mode='sp', map_json=False, check_only=True)
            self.assertEqual(res['_check']['sp_problems'], [])

    def test_bsp_sp_midair_trigger_in_drop_shaft_fires(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / 'midair_trig.bsp'
            _write_synthetic_sp_bsp(
                p,
                room=(0.0, 0.0, 0.0, 640.0, 256.0, 384.0),
                world_boxes=[
                    (0.0, 0.0, 0.0, 160.0, 256.0, 224.0),      # upper start ledge z=224
                    (320.0, 0.0, 0.0, 352.0, 64.0, 384.0),
                    (320.0, 192.0, 0.0, 352.0, 256.0, 384.0),
                ],
                submodels=[
                    # Mid-air trigger_once suspended across drop shaft at z=96..128 (no floor inside!)
                    dict(classname='trigger_once', box=(160.0, 0.0, 96.0, 256.0, 256.0, 128.0),
                         keys={'target': 'shaft_gate'}),
                    dict(classname='func_door', box=(320.0, 64.0, 0.0, 352.0, 192.0, 128.0),
                         keys={'targetname': 'shaft_gate', 'angle': '-1'}),
                    dict(classname='trigger_changelevel', box=(512.0, 64.0, 0.0, 608.0, 192.0, 128.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '80 128 248'},
                ],
            )
            res = vprofile.profile(str(p), mode='sp', map_json=False, check_only=True)
            self.assertEqual(res['_check']['sp_problems'], [])

    def test_bsp_sp_optional_unopened_door_is_note_when_exit_reachable(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / 'opt_closet.bsp'
            _write_synthetic_sp_bsp(
                p,
                room=(0.0, 0.0, 0.0, 512.0, 384.0, 192.0),
                world_boxes=[
                    (0.0, 256.0, 0.0, 192.0, 288.0, 192.0),
                    (320.0, 256.0, 0.0, 512.0, 288.0, 192.0),
                ],
                submodels=[
                    # Trigger only active on Hard (not_easy=256 | not_normal=512 = 768)
                    dict(classname='trigger_once', box=(160.0, 96.0, 0.0, 224.0, 160.0, 128.0),
                         keys={'target': 'hard_closet', 'spawnflags': '768'}),
                    dict(classname='func_door', box=(192.0, 256.0, 0.0, 320.0, 288.0, 128.0),
                         keys={'targetname': 'hard_closet', 'angle': '-1'}),
                    dict(classname='trigger_changelevel', box=(384.0, 64.0, 0.0, 480.0, 192.0, 128.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 128 24'},
                ],
            )
            res = vprofile.profile(str(p), mode='sp', map_json=False, check_only=True)
            self.assertEqual(res['_check']['sp_problems'], [])
            notes = '\n'.join(res['_check']['sp_notes'])
            self.assertIn('[easy/normal]', notes)
            self.assertIn("targetname='hard_closet'", notes)
            self.assertNotIn('softlock:', notes)

    def test_bsp_sp_unavoidable_corridor_and_shaft_triggers_not_flagged_as_skippable(self):
        # Upper ledge x=0..400, z=128; one-way drop to z=0; door at x=640; exit beyond
        world_boxes = [
            (0.0, 0.0, 0.0, 400.0, 512.0, 128.0),
            (640.0, 0.0, 0.0, 672.0, 192.0, 384.0),
            (640.0, 320.0, 0.0, 672.0, 512.0, 384.0),
            (640.0, 192.0, 128.0, 672.0, 320.0, 384.0),
        ]
        common_subs = [
            dict(classname='func_door', box=(640.0, 192.0, 0.0, 672.0, 320.0, 128.0),
                 keys={'targetname': 'gate', 'wait': '-1', 'angle': '-1'}),
            dict(classname='trigger_changelevel', box=(864.0, 192.0, 0.0, 960.0, 320.0, 128.0),
                 keys={'map': 'e1m2'}),
        ]
        pts = [{'classname': 'info_player_start', 'origin': '96 256 152'}]
        with tempfile.TemporaryDirectory() as tmp:
            # 1) Full-width corridor trigger on ledge before drop -> unavoidable -> OK
            p1 = pathlib.Path(tmp) / 'unavoid_corr.bsp'
            _write_synthetic_sp_bsp(
                p1, room=(0.0, 0.0, 0.0, 1024.0, 512.0, 384.0),
                world_boxes=world_boxes,
                submodels=common_subs + [
                    dict(classname='trigger_once', box=(240.0, 0.0, 128.0, 300.0, 512.0, 300.0),
                         keys={'target': 'gate'}),
                ],
                point_ents=pts,
            )
            self.assertEqual(vprofile.profile(str(p1), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [])

            # 2) High mid-air trigger spanning the entire drop shaft (z=112..128) -> unavoidable -> OK
            p2 = pathlib.Path(tmp) / 'unavoid_shaft.bsp'
            _write_synthetic_sp_bsp(
                p2, room=(0.0, 0.0, 0.0, 1024.0, 512.0, 384.0),
                world_boxes=world_boxes,
                submodels=common_subs + [
                    dict(classname='trigger_once', box=(400.0, 0.0, 112.0, 640.0, 512.0, 128.0),
                         keys={'target': 'gate'}),
                ],
                point_ents=pts,
            )
            self.assertEqual(vprofile.profile(str(p2), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [])

            # 3) Half-width corridor trigger on ledge -> skippable -> softlock caught
            p3 = pathlib.Path(tmp) / 'skip_corr.bsp'
            _write_synthetic_sp_bsp(
                p3, room=(0.0, 0.0, 0.0, 1024.0, 512.0, 384.0),
                world_boxes=world_boxes,
                submodels=common_subs + [
                    dict(classname='trigger_once', box=(240.0, 0.0, 128.0, 300.0, 224.0, 300.0),
                         keys={'target': 'gate'}),
                ],
                point_ents=pts,
            )
            probs = vprofile.profile(str(p3), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
            self.assertTrue(
                any('one-way drop bypasses required trigger_once' in pr for pr in probs),
                probs,
            )

    def test_bsp_sp_door_top_floor_nodes_bridge_halves_lift_button_and_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1) Two-piece door bridge with Silver key in the middle of the bridge
            p1 = pathlib.Path(tmp) / 'two_piece_bridge_key.bsp'
            _write_synthetic_sp_bsp(
                p1,
                room=(0.0, 0.0, 0.0, 1024.0, 512.0, 512.0),
                world_boxes=[
                    (0.0, 0.0, 0.0, 256.0, 512.0, 256.0),
                    (640.0, 0.0, 0.0, 1024.0, 512.0, 256.0),
                    (768.0, 0.0, 256.0, 800.0, 192.0, 512.0),
                    (768.0, 320.0, 256.0, 800.0, 512.0, 512.0),
                    (768.0, 192.0, 384.0, 800.0, 320.0, 512.0),
                ],
                submodels=[
                    dict(classname='func_door', box=(256.0, 192.0, 240.0, 448.0, 320.0, 256.0),
                         keys={'targetname': 'br', 'wait': '-1', 'angle': '90'}),
                    dict(classname='func_door', box=(448.0, 192.0, 240.0, 640.0, 320.0, 256.0),
                         keys={'targetname': 'br', 'wait': '-1', 'angle': '90'}),
                    dict(classname='func_door', box=(768.0, 192.0, 256.0, 800.0, 320.0, 384.0),
                         keys={'spawnflags': '16', 'angle': '-1'}),
                    dict(classname='trigger_changelevel', box=(864.0, 192.0, 256.0, 960.0, 320.0, 384.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 256 280'},
                    {'classname': 'item_key1', 'origin': '448 256 288'},
                ],
            )
            res1 = vprofile.profile(str(p1), mode='sp', map_json=False, check_only=True)['_check']
            self.assertEqual(res1['sp_problems'], [])
            self.assertFalse(any(cl == 'item_key1' for cl, _, _ in res1['items_unreached']), res1['items_unreached'])

            # 2) Vertical func_door lift with button mounted on shaft wall (e1m1 pattern)
            p2 = pathlib.Path(tmp) / 'lift_shaft_button.bsp'
            _write_synthetic_sp_bsp(
                p2,
                room=(0.0, 0.0, 0.0, 896.0, 512.0, 512.0),
                world_boxes=[
                    (0.0, 0.0, 0.0, 256.0, 512.0, 256.0),
                    (512.0, 0.0, 128.0, 896.0, 512.0, 512.0),
                    (256.0, 0.0, 0.0, 512.0, 128.0, 512.0),
                    (256.0, 384.0, 0.0, 512.0, 512.0, 512.0),
                ],
                submodels=[
                    dict(classname='func_door', box=(256.0, 128.0, 0.0, 512.0, 384.0, 256.0),
                         keys={'angle': '-2', 'targetname': 'lift', 'wait': '5'}),
                    dict(classname='func_button', box=(504.0, 224.0, 288.0, 512.0, 288.0, 320.0),
                         keys={'angle': '0', 'target': 'lift'}),
                    dict(classname='trigger_changelevel', box=(704.0, 192.0, 0.0, 832.0, 320.0, 120.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 256 280'},
                ],
            )
            res2 = vprofile.profile(str(p2), mode='sp', map_json=False, check_only=True)['_check']
            self.assertEqual(res2['sp_problems'], [])

            # 3) Closed trapdoor func_door over a pit cannot be dropped through until triggered
            p3 = pathlib.Path(tmp) / 'closed_trapdoor.bsp'
            _write_synthetic_sp_bsp(
                p3,
                room=(0.0, 0.0, 0.0, 512.0, 512.0, 384.0),
                world_boxes=[
                    (0.0, 0.0, 0.0, 256.0, 512.0, 192.0),
                ],
                submodels=[
                    dict(classname='func_door', box=(256.0, 0.0, 176.0, 512.0, 512.0, 192.0),
                         keys={'angle': '0', 'targetname': 'never_fired', 'wait': '-1'}),
                    dict(classname='trigger_changelevel', box=(320.0, 192.0, 0.0, 448.0, 320.0, 128.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 256 216'},
                ],
            )
            res3 = vprofile.profile(str(p3), mode='sp', map_json=False, check_only=True)['_check']
            self.assertTrue(
                any('exit trigger_changelevel is unreachable' in pr for pr in res3['sp_problems']),
                res3['sp_problems'],
            )

    def test_bsp_sp_low_teleport_destination_adds_27u_quakec_offset(self):
        # Two disconnected rooms linked only by trigger_teleport -> info_teleport_destination at floor + 8u.
        # QuakeC info_teleport_destination adds +27u to origin.z at spawn; SP mode must resolve it.
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / 'low_tele_dest.bsp'
            _write_synthetic_sp_bsp(
                p,
                room=(0.0, 0.0, 0.0, 1024.0, 512.0, 256.0),
                world_boxes=[(480.0, 0.0, 0.0, 544.0, 512.0, 256.0)],
                submodels=[
                    dict(classname='trigger_teleport', box=(320.0, 192.0, 0.0, 384.0, 320.0, 128.0),
                         keys={'target': 't_low'}),
                    dict(classname='trigger_changelevel', box=(832.0, 192.0, 0.0, 928.0, 320.0, 128.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 256 24'},
                    {'classname': 'info_teleport_destination', 'origin': '640 256 8', 'targetname': 't_low'},
                ],
            )
            res = vprofile.profile(str(p), mode='sp', map_json=False, check_only=True)['_check']
            self.assertEqual(res['sp_problems'], [])

    def test_bsp_sp_linked_double_door_with_one_targetname_locks_both_halves(self):
        wall_boxes = [
            (320.0, 0.0, 0.0, 352.0, 192.0, 256.0),
            (320.0, 320.0, 0.0, 352.0, 512.0, 256.0),
            (320.0, 192.0, 128.0, 352.0, 320.0, 256.0),
        ]
        doors = [
            dict(classname='func_door', box=(320.0, 192.0, 0.0, 352.0, 256.0, 128.0),
                 keys={'targetname': 'gate', 'angle': '270'}),
            dict(classname='func_door', box=(320.0, 256.0, 0.0, 352.0, 320.0, 128.0),
                 keys={'angle': '90'}),
            dict(classname='trigger_changelevel', box=(800.0, 192.0, 0.0, 928.0, 320.0, 128.0),
                 keys={'map': 'e1m2'}),
        ]
        pts = [{'classname': 'info_player_start', 'origin': '96 256 24'}]
        with tempfile.TemporaryDirectory() as tmp:
            p_bad = pathlib.Path(tmp) / 'linked_tn_bad.bsp'
            _write_synthetic_sp_bsp(
                p_bad, world_boxes=wall_boxes,
                submodels=doors + [
                    dict(classname='trigger_once', box=(480.0, 192.0, 0.0, 544.0, 320.0, 128.0),
                         keys={'target': 'gate'}),
                ],
                point_ents=pts,
            )
            probs = vprofile.profile(str(p_bad), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs), probs)

            p_ok = pathlib.Path(tmp) / 'linked_tn_ok.bsp'
            _write_synthetic_sp_bsp(
                p_ok, world_boxes=wall_boxes,
                submodels=doors + [
                    dict(classname='trigger_once', box=(160.0, 192.0, 0.0, 224.0, 320.0, 128.0),
                         keys={'target': 'gate'}),
                ],
                point_ents=pts,
            )
            self.assertEqual(vprofile.profile(str(p_ok), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [])

    def test_bsp_sp_key_door_opened_by_trigger_does_not_require_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / 'trig_key_door.bsp'
            _write_synthetic_sp_bsp(
                p,
                world_boxes=[
                    (320.0, 0.0, 0.0, 352.0, 192.0, 256.0),
                    (320.0, 320.0, 0.0, 352.0, 512.0, 256.0),
                    (320.0, 192.0, 128.0, 352.0, 320.0, 256.0),
                ],
                submodels=[
                    dict(classname='func_door', box=(320.0, 192.0, 0.0, 352.0, 320.0, 128.0),
                         keys={'spawnflags': '16', 'targetname': 'gate', 'angle': '-1'}),
                    dict(classname='trigger_once', box=(160.0, 192.0, 0.0, 224.0, 320.0, 128.0),
                         keys={'target': 'gate'}),
                    dict(classname='trigger_changelevel', box=(800.0, 192.0, 0.0, 928.0, 320.0, 128.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 256 24'},
                ],
            )
            self.assertEqual(vprofile.profile(str(p), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [])

    def test_bsp_sp_optional_second_key_door_beyond_first_is_note_not_softlock(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / 'opt_second_key_door.bsp'
            _write_synthetic_sp_bsp(
                p,
                room=(0.0, 0.0, 0.0, 1024.0, 512.0, 256.0),
                world_boxes=[
                    (320.0, 0.0, 0.0, 352.0, 128.0, 256.0),
                    (320.0, 256.0, 0.0, 352.0, 512.0, 256.0),
                    (320.0, 128.0, 128.0, 352.0, 256.0, 256.0),
                    (352.0, 320.0, 0.0, 512.0, 352.0, 256.0),
                    (640.0, 320.0, 0.0, 1024.0, 352.0, 256.0),
                    (512.0, 320.0, 128.0, 640.0, 352.0, 256.0),
                ],
                submodels=[
                    dict(classname='func_door', box=(320.0, 128.0, 0.0, 352.0, 256.0, 128.0),
                         keys={'spawnflags': '16', 'angle': '-1'}),
                    dict(classname='func_door', box=(512.0, 320.0, 0.0, 640.0, 352.0, 128.0),
                         keys={'spawnflags': '16', 'angle': '-1'}),
                    dict(classname='trigger_changelevel', box=(800.0, 128.0, 0.0, 928.0, 256.0, 128.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 192 24'},
                    {'classname': 'item_key1', 'origin': '192 192 32'},
                ],
            )
            chk = vprofile.profile(str(p), mode='sp', map_json=False, check_only=True)['_check']
            self.assertEqual(chk['sp_problems'], [])
            notes = '\n'.join(chk['sp_notes'])
            self.assertIn('unreachable optional:', notes)
            self.assertIn('2 silver-locked door(s)', notes)

    def test_bsp_sp_midair_trigger_ridden_up_on_lift_and_not_touched_via_teleporter(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1) Riding a func_plat up through a mid-shaft trigger opens the upper gate
            p_lift = pathlib.Path(tmp) / 'lift_midair_trig.bsp'
            _write_synthetic_sp_bsp(
                p_lift,
                room=(0.0, 0.0, 0.0, 896.0, 384.0, 512.0),
                world_boxes=[
                    (448.0, 0.0, 0.0, 896.0, 384.0, 256.0),     # upper deck z=256
                    (448.0, 0.0, 256.0, 480.0, 128.0, 512.0),   # upper doorway south jamb
                    (448.0, 256.0, 256.0, 480.0, 384.0, 512.0), # upper doorway north jamb
                    (448.0, 128.0, 384.0, 480.0, 256.0, 512.0), # upper doorway lintel
                ],
                submodels=[
                    dict(classname='func_plat', box=(320.0, 128.0, 240.0, 448.0, 256.0, 256.0),
                         keys={'height': '256'}),
                    dict(classname='trigger_once', box=(320.0, 128.0, 144.0, 448.0, 256.0, 160.0),
                         keys={'target': 'gate'}),
                    dict(classname='func_door', box=(448.0, 128.0, 256.0, 480.0, 256.0, 384.0),
                         keys={'targetname': 'gate', 'angle': '-1', 'wait': '-1'}),
                    dict(classname='trigger_changelevel', box=(704.0, 128.0, 256.0, 800.0, 256.0, 384.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[{'classname': 'info_player_start', 'origin': '128 192 24'}],
            )
            self.assertEqual(vprofile.profile(str(p_lift), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [])

            # 2) High overhead trigger without a lift must NOT fire via jump-up touch
            p_high = pathlib.Path(tmp) / 'high_overhead_trig.bsp'
            _write_synthetic_sp_bsp(
                p_high,
                room=(0.0, 0.0, 0.0, 768.0, 384.0, 384.0),
                world_boxes=[
                    (384.0, 0.0, 0.0, 416.0, 128.0, 384.0),
                    (384.0, 256.0, 0.0, 416.0, 384.0, 384.0),
                    (384.0, 128.0, 128.0, 416.0, 256.0, 384.0),
                ],
                submodels=[
                    dict(classname='trigger_once', box=(160.0, 128.0, 160.0, 224.0, 256.0, 192.0),
                         keys={'target': 'gate'}),
                    dict(classname='func_door', box=(384.0, 128.0, 0.0, 416.0, 256.0, 128.0),
                         keys={'targetname': 'gate', 'angle': '-1', 'wait': '-1'}),
                    dict(classname='trigger_changelevel', box=(608.0, 128.0, 0.0, 704.0, 256.0, 128.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[{'classname': 'info_player_start', 'origin': '96 192 24'}],
            )
            probs_h = vprofile.profile(str(p_high), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs_h), probs_h)

            # 3) Teleporting past a sealed room containing a required trigger must NOT touch it
            p_tele = pathlib.Path(tmp) / 'tele_sealed_trig.bsp'
            _write_synthetic_sp_bsp(
                p_tele,
                room=(0.0, 0.0, 0.0, 1024.0, 512.0, 256.0),
                world_boxes=[
                    (288.0, 0.0, 0.0, 320.0, 512.0, 256.0),
                    (440.0, 0.0, 0.0, 472.0, 512.0, 256.0),
                    (720.0, 0.0, 0.0, 752.0, 192.0, 256.0),
                    (720.0, 320.0, 0.0, 752.0, 512.0, 256.0),
                    (720.0, 192.0, 128.0, 752.0, 320.0, 256.0),
                ],
                submodels=[
                    dict(classname='trigger_teleport', box=(224.0, 192.0, 0.0, 256.0, 320.0, 100.0),
                         keys={'target': 'd_a'}),
                    dict(classname='trigger_teleport', box=(500.0, 192.0, 0.0, 532.0, 320.0, 100.0),
                         keys={'target': 'd_b'}),
                    dict(classname='trigger_once', box=(340.0, 192.0, 0.0, 400.0, 320.0, 100.0),
                         keys={'target': 'gate'}),
                    dict(classname='func_door', box=(720.0, 192.0, 0.0, 752.0, 320.0, 128.0),
                         keys={'targetname': 'gate', 'angle': '-1', 'wait': '-1'}),
                    dict(classname='trigger_changelevel', box=(864.0, 192.0, 0.0, 960.0, 320.0, 128.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 256 24'},
                    {'classname': 'info_teleport_destination', 'origin': '620 400 24', 'targetname': 'd_a'},
                    {'classname': 'info_teleport_destination', 'origin': '100 400 24', 'targetname': 'd_b'},
                ],
            )
            probs_t = vprofile.profile(str(p_tele), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs_t), probs_t)

    def test_bsp_sp_player_start_on_door_floor_and_not_on_unactivated_door(self):
        pit_boxes = [(0.0, 0.0, 0.0, 300.0, 512.0, 256.0), (700.0, 0.0, 0.0, 1024.0, 512.0, 256.0)]
        with tempfile.TemporaryDirectory() as tmp:
            # 1) info_player_start directly on a func_door floor over a pit -> clean
            p_ok = pathlib.Path(tmp) / 'start_on_door.bsp'
            _write_synthetic_sp_bsp(
                p_ok,
                room=(0.0, 0.0, 0.0, 1024.0, 512.0, 512.0),
                world_boxes=pit_boxes,
                submodels=[
                    dict(classname='func_door', box=(300.0, 192.0, 240.0, 700.0, 320.0, 256.0),
                         keys={'targetname': 'br', 'wait': '-1', 'angle': '90'}),
                    dict(classname='trigger_once', box=(800.0, 0.0, 256.0, 840.0, 512.0, 360.0),
                         keys={'target': 'br'}),
                    dict(classname='trigger_changelevel', box=(900.0, 192.0, 256.0, 980.0, 320.0, 360.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[{'classname': 'info_player_start', 'origin': '500 256 280'}],
            )
            chk_ok = vprofile.profile(str(p_ok), mode='sp', map_json=False, check_only=True)['_check']
            self.assertEqual(chk_ok['sp_problems'], [])
            self.assertEqual(chk_ok['spawns_off_floor'], [])

            # 2) info_player_start floating above a retracted DOOR_START_OPEN bridge must NOT snap
            # onto the unactivated bridge: over a dry pit it drops to z=0 (exit unreachable); over
            # a lava pit it fails with not standing on walkable floor (drops into lava/slime).
            p_bad = pathlib.Path(tmp) / 'start_on_retracted_door.bsp'
            _write_synthetic_sp_bsp(
                p_bad,
                room=(0.0, 0.0, 0.0, 1024.0, 512.0, 512.0),
                world_boxes=pit_boxes,
                submodels=[
                    dict(classname='func_door', box=(300.0, 192.0, 240.0, 700.0, 320.0, 256.0),
                         keys={'targetname': 'br', 'wait': '-1', 'angle': '90', 'spawnflags': '1'}),
                    dict(classname='trigger_changelevel', box=(900.0, 192.0, 256.0, 980.0, 320.0, 360.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[{'classname': 'info_player_start', 'origin': '500 256 280'}],
            )
            chk_bad = vprofile.profile(str(p_bad), mode='sp', map_json=False, check_only=True)['_check']
            self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in chk_bad['sp_problems']),
                            chk_bad['sp_problems'])
            self.assertEqual(len(chk_bad['sp_spawn_drops']), 1)
            self.assertEqual(chk_bad['sp_spawn_drops'][0]['landing_z'], 0.0)

            p_lava = pathlib.Path(tmp) / 'start_on_retracted_door_lava.bsp'
            _write_synthetic_sp_bsp(
                p_lava,
                room=(0.0, 0.0, 0.0, 1024.0, 512.0, 512.0),
                world_boxes=pit_boxes,
                lava_boxes=[(300.0, 0.0, 0.0, 700.0, 512.0, 48.0)],
                submodels=[
                    dict(classname='func_door', box=(300.0, 192.0, 240.0, 700.0, 320.0, 256.0),
                         keys={'targetname': 'br', 'wait': '-1', 'angle': '90', 'spawnflags': '1'}),
                    dict(classname='trigger_changelevel', box=(900.0, 192.0, 256.0, 980.0, 320.0, 360.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[{'classname': 'info_player_start', 'origin': '500 256 280'}],
            )
            chk_lava = vprofile.profile(str(p_lava), mode='sp', map_json=False, check_only=True)['_check']
            self.assertTrue(any('not standing on walkable floor' in pr and 'lava/slime' in pr
                                for pr in chk_lava['sp_problems']), chk_lava['sp_problems'])
            self.assertTrue(bool(chk_lava['spawns_off_floor']))

    def test_bsp_sp_teleporter_landing_on_door_built_floor(self):
        pit_boxes = [(0.0, 0.0, 0.0, 300.0, 512.0, 256.0), (700.0, 0.0, 0.0, 1024.0, 512.0, 256.0)]
        with tempfile.TemporaryDirectory() as tmp:
            # 1) Teleporter lands on a func_door floor over a pit -> exit reachable
            p_ok = pathlib.Path(tmp) / 'tele_onto_door.bsp'
            _write_synthetic_sp_bsp(
                p_ok,
                room=(0.0, 0.0, 0.0, 1024.0, 512.0, 512.0),
                world_boxes=pit_boxes,
                submodels=[
                    dict(classname='func_door', box=(480.0, 192.0, 240.0, 700.0, 320.0, 256.0),
                         keys={'targetname': 'br', 'wait': '-1', 'angle': '90'}),
                    dict(classname='trigger_teleport', box=(20.0, 20.0, 256.0, 60.0, 60.0, 360.0),
                         keys={'target': 'd'}),
                    dict(classname='trigger_once', box=(800.0, 0.0, 256.0, 840.0, 512.0, 360.0),
                         keys={'target': 'br'}),
                    dict(classname='trigger_changelevel', box=(900.0, 192.0, 256.0, 980.0, 320.0, 360.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 256 280'},
                    {'classname': 'info_teleport_destination', 'origin': '600 256 264', 'targetname': 'd'},
                ],
            )
            self.assertEqual(vprofile.profile(str(p_ok), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [])

            # 2) Teleporter landing on a retracted DOOR_START_OPEN bridge stays blocked until extended
            p_ret = pathlib.Path(tmp) / 'tele_onto_retracted_door.bsp'
            _write_synthetic_sp_bsp(
                p_ret,
                room=(0.0, 0.0, 0.0, 1024.0, 512.0, 512.0),
                world_boxes=pit_boxes,
                submodels=[
                    dict(classname='func_door', box=(480.0, 192.0, 240.0, 700.0, 320.0, 256.0),
                         keys={'targetname': 'br', 'wait': '-1', 'angle': '90', 'spawnflags': '1'}),
                    dict(classname='trigger_teleport', box=(20.0, 20.0, 256.0, 60.0, 60.0, 360.0),
                         keys={'target': 'd'}),
                    dict(classname='trigger_changelevel', box=(900.0, 192.0, 256.0, 980.0, 320.0, 360.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 256 280'},
                    {'classname': 'info_teleport_destination', 'origin': '600 256 264', 'targetname': 'd'},
                ],
            )
            probs_r = vprofile.profile(str(p_ret), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs_r), probs_r)

    def test_bsp_sp_bridge_killtargeted_after_crossing_stays_reachable(self):
        pit_boxes = [(0.0, 0.0, 0.0, 300.0, 512.0, 256.0), (700.0, 0.0, 0.0, 1024.0, 512.0, 256.0)]
        with tempfile.TemporaryDirectory() as tmp:
            # 1) Crossing a func_door bridge then hitting killtarget='br' -> exit stays reachable
            p_ok = pathlib.Path(tmp) / 'bridge_kill_after.bsp'
            _write_synthetic_sp_bsp(
                p_ok,
                room=(0.0, 0.0, 0.0, 1024.0, 512.0, 512.0),
                world_boxes=pit_boxes,
                submodels=[
                    dict(classname='func_door', box=(300.0, 192.0, 240.0, 700.0, 320.0, 256.0),
                         keys={'targetname': 'br', 'wait': '-1', 'angle': '90'}),
                    dict(classname='trigger_once', box=(800.0, 0.0, 256.0, 840.0, 512.0, 360.0),
                         keys={'killtarget': 'br'}),
                    dict(classname='trigger_changelevel', box=(900.0, 192.0, 256.0, 980.0, 320.0, 360.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[{'classname': 'info_player_start', 'origin': '96 256 280'}],
            )
            chk_ok = vprofile.profile(str(p_ok), mode='sp', map_json=False, check_only=True)['_check']
            self.assertEqual(chk_ok['sp_problems'], [])
            # Only the dry pit floor at z=0 may be trapped; the start ledge at z=256 reaches the exit
            self.assertTrue(all(t[4] < 256 for t in chk_ok['trapped']), chk_ok['trapped'])

            # 2) Bridge behind a locked gate killed before the gate opens -> softlock
            p_bad = pathlib.Path(tmp) / 'bridge_kill_before_gate.bsp'
            _write_synthetic_sp_bsp(
                p_bad,
                room=(0.0, 0.0, 0.0, 1024.0, 512.0, 512.0),
                world_boxes=pit_boxes + [
                    (268.0, 0.0, 256.0, 300.0, 192.0, 512.0),
                    (268.0, 320.0, 256.0, 300.0, 512.0, 512.0),
                    (268.0, 192.0, 384.0, 300.0, 320.0, 512.0),
                ],
                submodels=[
                    dict(classname='func_door', box=(268.0, 192.0, 256.0, 300.0, 320.0, 384.0),
                         keys={'targetname': 'gate', 'wait': '-1', 'angle': '-1'}),
                    dict(classname='func_door', box=(300.0, 192.0, 240.0, 700.0, 320.0, 256.0),
                         keys={'targetname': 'br', 'wait': '-1', 'angle': '90'}),
                    dict(classname='trigger_once', box=(128.0, 192.0, 256.0, 176.0, 320.0, 360.0),
                         keys={'target': 'gate'}),
                    dict(classname='trigger_once', box=(192.0, 192.0, 256.0, 240.0, 320.0, 360.0),
                         keys={'killtarget': 'br'}),
                    dict(classname='trigger_changelevel', box=(900.0, 192.0, 256.0, 980.0, 320.0, 360.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[{'classname': 'info_player_start', 'origin': '64 256 280'}],
            )
            probs_b = vprofile.profile(str(p_bad), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs_b), probs_b)

    def test_bsp_sp_one_key_choice_of_two_optional_closets_is_note_not_softlock(self):
        def _closet_walls(cx):
            return [
                (cx - 64.0, 352.0, 0.0, cx - 32.0, 512.0, 256.0),
                (cx + 96.0, 352.0, 0.0, cx + 128.0, 512.0, 256.0),
                (cx - 32.0, 352.0, 0.0, cx, 384.0, 256.0),
                (cx + 64.0, 352.0, 0.0, cx + 96.0, 384.0, 256.0),
                (cx, 352.0, 128.0, cx + 64.0, 384.0, 256.0),
            ]
        with tempfile.TemporaryDirectory() as tmp:
            # 1) Exit open (needs no key), 1 silver key, 2 parallel silver closets -> note, not softlock
            p_opt = pathlib.Path(tmp) / 'two_opt_closets.bsp'
            _write_synthetic_sp_bsp(
                p_opt,
                room=(0.0, 0.0, 0.0, 1024.0, 512.0, 256.0),
                world_boxes=_closet_walls(300.0) + _closet_walls(600.0),
                submodels=[
                    dict(classname='func_door', box=(300.0, 352.0, 0.0, 364.0, 384.0, 128.0),
                         keys={'spawnflags': '16', 'angle': '-1'}),
                    dict(classname='func_door', box=(600.0, 352.0, 0.0, 664.0, 384.0, 128.0),
                         keys={'spawnflags': '16', 'angle': '-1'}),
                    dict(classname='trigger_changelevel', box=(864.0, 128.0, 0.0, 960.0, 256.0, 128.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 192 24'},
                    {'classname': 'item_key1', 'origin': '200 192 32'},
                ],
            )
            chk_opt = vprofile.profile(str(p_opt), mode='sp', map_json=False, check_only=True)['_check']
            self.assertEqual(chk_opt['sp_problems'], [])
            notes = '\n'.join(chk_opt['sp_notes'])
            self.assertIn('unreachable optional:', notes)
            self.assertIn('2 silver-locked door(s)', notes)

            # 2) Competing parallel doors when the exit IS behind one of them -> still softlock
            p_req = pathlib.Path(tmp) / 'competing_exit_and_closet.bsp'
            _write_synthetic_sp_bsp(
                p_req,
                room=(0.0, 0.0, 0.0, 1024.0, 512.0, 256.0),
                world_boxes=_closet_walls(300.0) + [
                    (736.0, 0.0, 0.0, 768.0, 128.0, 256.0),
                    (736.0, 256.0, 0.0, 768.0, 512.0, 256.0),
                    (736.0, 128.0, 128.0, 768.0, 256.0, 256.0),
                ],
                submodels=[
                    dict(classname='func_door', box=(300.0, 352.0, 0.0, 364.0, 384.0, 128.0),
                         keys={'spawnflags': '16', 'angle': '-1'}),
                    dict(classname='func_door', box=(736.0, 128.0, 0.0, 768.0, 256.0, 128.0),
                         keys={'spawnflags': '16', 'angle': '-1'}),
                    dict(classname='trigger_changelevel', box=(864.0, 128.0, 0.0, 960.0, 256.0, 128.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 192 24'},
                    {'classname': 'item_key1', 'origin': '200 192 32'},
                ],
            )
            probs_req = vprofile.profile(str(p_req), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('2 silver-locked door(s)' in pr for pr in probs_req), probs_req)

    def test_bsp_sp_lift_ride_traced_inside_shaft(self):
        room = (0.0, 0.0, 0.0, 1024.0, 512.0, 640.0)
        side = [(0.0, 0.0, 0.0, 1024.0, 192.0, 640.0), (0.0, 320.0, 0.0, 1024.0, 512.0, 640.0)]
        pl = dict(classname='func_plat', box=(256.0, 192.0, 0.0, 384.0, 320.0, 256.0), keys={'height': '248'})
        s0 = {'classname': 'info_player_start', 'origin': '64 256 24'}
        with tempfile.TemporaryDirectory() as tmp:
            # 1) Shaft-filling trigger -> ledge -> one-way drop -> gate -> exit is unavoidable (no false softlock)
            w_drop = side + [(384.0, 192.0, 0.0, 560.0, 320.0, 256.0), (752.0, 192.0, 128.0, 784.0, 320.0, 640.0)]
            gate = dict(classname='func_door', box=(752.0, 192.0, 0.0, 784.0, 320.0, 128.0),
                        keys={'targetname': 'gate', 'wait': '-1', 'angle': '-1'})
            ex = dict(classname='trigger_changelevel', box=(900.0, 200.0, 0.0, 980.0, 312.0, 100.0),
                      keys={'map': 'e1m2'})
            p_ok = pathlib.Path(tmp) / 'lift_shaft_trigger_drop.bsp'
            _write_synthetic_sp_bsp(
                p_ok, room=room, world_boxes=w_drop,
                submodels=[pl, gate, ex, dict(classname='trigger_once',
                                              box=(256.0, 192.0, 144.0, 384.0, 320.0, 160.0),
                                              keys={'target': 'gate'})],
                point_ents=[s0],
            )
            self.assertEqual(vprofile.profile(str(p_ok), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [])

            # Control: half-width trigger on upper ledge still reports one-way drop bypass
            p_skip = pathlib.Path(tmp) / 'lift_half_ledge_drop.bsp'
            _write_synthetic_sp_bsp(
                p_skip, room=room, world_boxes=w_drop,
                submodels=[pl, gate, ex, dict(classname='trigger_once',
                                              box=(450.0, 192.0, 256.0, 490.0, 232.0, 400.0),
                                              keys={'target': 'gate'})],
                point_ents=[s0],
            )
            probs_s = vprofile.profile(str(p_skip), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('one-way drop bypasses' in pr for pr in probs_s), probs_s)

            # 2) Required trigger sealed in an unreachable room beside the shaft above approach -> softlock
            w_seal = side + [
                (384.0, 192.0, 0.0, 752.0, 320.0, 256.0),
                (0.0, 192.0, 112.0, 256.0, 320.0, 192.0),
                (240.0, 192.0, 192.0, 256.0, 320.0, 640.0),
                (752.0, 192.0, 0.0, 1024.0, 320.0, 256.0),
                (752.0, 192.0, 384.0, 784.0, 320.0, 640.0),
            ]
            gate1 = dict(classname='func_door', box=(752.0, 192.0, 256.0, 784.0, 320.0, 384.0),
                         keys={'targetname': 'gate', 'wait': '-1', 'angle': '-1'})
            ex1 = dict(classname='trigger_changelevel', box=(900.0, 200.0, 256.0, 980.0, 312.0, 356.0),
                       keys={'map': 'e1m2'})
            p_seal = pathlib.Path(tmp) / 'lift_sealed_beside.bsp'
            _write_synthetic_sp_bsp(
                p_seal, room=room, world_boxes=w_seal,
                submodels=[pl, gate1, ex1, dict(classname='trigger_once',
                                                box=(180.0, 192.0, 192.0, 240.0, 320.0, 230.0),
                                                keys={'target': 'gate'})],
                point_ents=[s0],
            )
            probs_seal = vprofile.profile(str(p_seal), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs_seal), probs_seal)

    def test_bsp_sp_bridge_killtargeted_before_crossing_is_softlock(self):
        room = (0.0, 0.0, 0.0, 1024.0, 512.0, 512.0)
        pit_boxes = [(0.0, 0.0, 0.0, 300.0, 512.0, 256.0), (700.0, 0.0, 0.0, 1024.0, 512.0, 256.0)]
        bridge = dict(classname='func_door', box=(300.0, 192.0, 240.0, 700.0, 320.0, 256.0),
                      keys={'targetname': 'br', 'wait': '-1', 'angle': '90'})
        ex = dict(classname='trigger_changelevel', box=(900.0, 192.0, 256.0, 980.0, 320.0, 360.0),
                  keys={'map': 'e1m2'})
        s0 = {'classname': 'info_player_start', 'origin': '96 256 280'}
        with tempfile.TemporaryDirectory() as tmp:
            # 1) Full-width killtarget trigger before crossing -> softlock
            p_dir = pathlib.Path(tmp) / 'bridge_kill_before.bsp'
            _write_synthetic_sp_bsp(
                p_dir, room=room, world_boxes=pit_boxes,
                submodels=[bridge, ex, dict(classname='trigger_once',
                                            box=(180.0, 0.0, 256.0, 220.0, 512.0, 360.0),
                                            keys={'killtarget': 'br'})],
                point_ents=[s0],
            )
            probs_d = vprofile.profile(str(p_dir), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs_d), probs_d)

            # 2) Same via trigger_relay -> softlock
            p_rel = pathlib.Path(tmp) / 'bridge_kill_before_relay.bsp'
            _write_synthetic_sp_bsp(
                p_rel, room=room, world_boxes=pit_boxes,
                submodels=[bridge, ex, dict(classname='trigger_once',
                                            box=(180.0, 0.0, 256.0, 220.0, 512.0, 360.0),
                                            keys={'target': 'r_kill'})],
                point_ents=[s0, {'classname': 'trigger_relay', 'origin': '200 256 320',
                                 'targetname': 'r_kill', 'killtarget': 'br'}],
            )
            probs_r = vprofile.profile(str(p_rel), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs_r), probs_r)

            # 3) Avoidable half-width killtarget trigger before crossing -> still reachable
            p_half = pathlib.Path(tmp) / 'bridge_kill_before_half.bsp'
            _write_synthetic_sp_bsp(
                p_half, room=room, world_boxes=pit_boxes,
                submodels=[bridge, ex, dict(classname='trigger_once',
                                            box=(180.0, 0.0, 256.0, 220.0, 200.0, 360.0),
                                            keys={'killtarget': 'br'})],
                point_ents=[s0],
            )
            self.assertEqual(vprofile.profile(str(p_half), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [])

    def test_bsp_sp_one_way_drop_bypasses_lift_only_midshaft_trigger(self):
        room = (0.0, 0.0, 0.0, 1024.0, 512.0, 768.0)
        w = [
            (0.0, 0.0, 0.0, 1024.0, 192.0, 768.0),
            (0.0, 192.0, 0.0, 256.0, 320.0, 128.0),
            (256.0, 192.0, 0.0, 384.0, 320.0, 128.0),
            (384.0, 192.0, 0.0, 1024.0, 320.0, 384.0),
            (128.0, 320.0, 0.0, 1024.0, 512.0, 768.0),
            (0.0, 400.0, 128.0, 128.0, 432.0, 768.0),
            (384.0, 192.0, 512.0, 400.0, 320.0, 768.0),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / 'drop_bypass_lift_only_trigger.bsp'
            _write_synthetic_sp_bsp(
                p, room=room, world_boxes=w,
                submodels=[
                    dict(classname='func_plat', box=(256.0, 192.0, 128.0, 384.0, 320.0, 384.0), keys={'height': '248'}),
                    dict(classname='func_door', box=(384.0, 192.0, 384.0, 400.0, 320.0, 512.0),
                         keys={'targetname': 'gate', 'wait': '-1', 'angle': '-1'}),
                    dict(classname='func_door', box=(0.0, 400.0, 0.0, 128.0, 432.0, 128.0),
                         keys={'targetname': 'gate', 'wait': '-1', 'angle': '-1'}),
                    dict(classname='trigger_once', box=(256.0, 192.0, 240.0, 384.0, 320.0, 260.0),
                         keys={'target': 'gate'}),
                    dict(classname='trigger_changelevel', box=(900.0, 200.0, 384.0, 980.0, 312.0, 484.0),
                         keys={'map': 'e1m2'}),
                    dict(classname='trigger_changelevel', box=(20.0, 460.0, 0.0, 100.0, 500.0, 100.0),
                         keys={'map': 'e1m3'}),
                ],
                point_ents=[{'classname': 'info_player_start', 'origin': '200 256 152'}],
            )
            probs = vprofile.profile(str(p), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('one-way drop bypasses' in pr for pr in probs), probs)

    def test_bsp_sp_wait_neg1_bridge_retracted_before_crossing_is_softlock(self):
        room = (0.0, 0.0, 0.0, 1024.0, 512.0, 512.0)
        pit_boxes = [(0.0, 0.0, 0.0, 300.0, 512.0, 256.0), (700.0, 0.0, 0.0, 1024.0, 512.0, 256.0)]
        br_perm = dict(classname='func_door', box=(300.0, 192.0, 240.0, 700.0, 320.0, 256.0),
                       keys={'targetname': 'br', 'wait': '-1', 'angle': '180'})
        br_timed = dict(classname='func_door', box=(300.0, 192.0, 240.0, 700.0, 320.0, 256.0),
                        keys={'targetname': 'br', 'wait': '3', 'angle': '180'})
        ex = dict(classname='trigger_changelevel', box=(900.0, 192.0, 256.0, 980.0, 320.0, 360.0),
                  keys={'map': 'e1m2'})
        s0 = {'classname': 'info_player_start', 'origin': '96 256 280'}
        with tempfile.TemporaryDirectory() as tmp:
            # 1) Full-width target trigger retracts wait=-1 bridge permanently before crossing -> softlock
            p_bad = pathlib.Path(tmp) / 'bridge_target_before.bsp'
            _write_synthetic_sp_bsp(
                p_bad, room=room, world_boxes=pit_boxes,
                submodels=[br_perm, ex, dict(classname='trigger_once',
                                             box=(180.0, 0.0, 256.0, 220.0, 512.0, 360.0),
                                             keys={'target': 'br'})],
                point_ents=[s0],
            )
            probs_b = vprofile.profile(str(p_bad), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs_b), probs_b)

            # 2) Same via trigger_relay -> softlock
            p_rel = pathlib.Path(tmp) / 'bridge_target_before_relay.bsp'
            _write_synthetic_sp_bsp(
                p_rel, room=room, world_boxes=pit_boxes,
                submodels=[br_perm, ex, dict(classname='trigger_once',
                                             box=(180.0, 0.0, 256.0, 220.0, 512.0, 360.0),
                                             keys={'target': 'r_br'})],
                point_ents=[s0, {'classname': 'trigger_relay', 'origin': '200 256 320',
                                 'targetname': 'r_br', 'target': 'br'}],
            )
            probs_r = vprofile.profile(str(p_rel), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs_r), probs_r)

            # 3) Retracted AFTER crossing -> still OK
            p_after = pathlib.Path(tmp) / 'bridge_target_after.bsp'
            _write_synthetic_sp_bsp(
                p_after, room=room, world_boxes=pit_boxes,
                submodels=[br_perm, ex, dict(classname='trigger_once',
                                             box=(800.0, 0.0, 256.0, 840.0, 512.0, 360.0),
                                             keys={'target': 'br'})],
                point_ents=[s0],
            )
            self.assertEqual(vprofile.profile(str(p_after), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [])

            # 4) Timed bridge (wait=3) returns after retracting -> still OK
            p_timed = pathlib.Path(tmp) / 'bridge_target_timed.bsp'
            _write_synthetic_sp_bsp(
                p_timed, room=room, world_boxes=pit_boxes,
                submodels=[br_timed, ex, dict(classname='trigger_once',
                                              box=(180.0, 0.0, 256.0, 220.0, 512.0, 360.0),
                                              keys={'target': 'br'})],
                point_ents=[s0],
            )
            self.assertEqual(vprofile.profile(str(p_timed), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [])

    def test_bsp_sp_delayed_trigger_allows_crossing_bridge(self):
        room = (0.0, 0.0, 0.0, 1024.0, 512.0, 512.0)
        pit_boxes = [(0.0, 0.0, 0.0, 300.0, 512.0, 256.0), (700.0, 0.0, 0.0, 1024.0, 512.0, 256.0)]
        br_perm = dict(classname='func_door', box=(300.0, 192.0, 240.0, 700.0, 320.0, 256.0),
                       keys={'targetname': 'br', 'wait': '-1', 'angle': '180'})
        ex = dict(classname='trigger_changelevel', box=(900.0, 192.0, 256.0, 980.0, 320.0, 360.0),
                  keys={'map': 'e1m2'})
        s0 = {'classname': 'info_player_start', 'origin': '96 256 280'}
        with tempfile.TemporaryDirectory() as tmp:
            for name, tkeys, extra_ents in (
                ('delay_target.bsp', {'target': 'br', 'delay': '5'}, []),
                ('delay_kill.bsp', {'killtarget': 'br', 'delay': '5'}, []),
                ('delay_relay.bsp', {'target': 'r_br'},
                 [{'classname': 'trigger_relay', 'origin': '200 256 320',
                   'targetname': 'r_br', 'killtarget': 'br', 'delay': '5'}]),
            ):
                p = pathlib.Path(tmp) / name
                _write_synthetic_sp_bsp(
                    p, room=room, world_boxes=pit_boxes,
                    submodels=[br_perm, ex, dict(classname='trigger_once',
                                                 box=(180.0, 0.0, 256.0, 220.0, 512.0, 360.0),
                                                 keys=tkeys)],
                    point_ents=[s0, *extra_ents],
                )
                self.assertEqual(vprofile.profile(str(p), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [], name)

    def test_bsp_sp_removed_trapdoor_teleport_and_start_drop_to_floor_below(self):
        room = (0.0, 0.0, 0.0, 1024.0, 512.0, 512.0)
        full = [
            (0.0, 0.0, 0.0, 300.0, 512.0, 256.0),
            (700.0, 0.0, 0.0, 1024.0, 512.0, 256.0),
            (300.0, 0.0, 0.0, 700.0, 192.0, 256.0),
            (300.0, 320.0, 0.0, 700.0, 512.0, 256.0),
            (240.0, 0.0, 256.0, 256.0, 512.0, 512.0),
        ]
        td = dict(classname='func_door', box=(300.0, 192.0, 240.0, 700.0, 320.0, 256.0),
                  keys={'targetname': 'td', 'wait': '-1', 'angle': '0'})
        tele = dict(classname='trigger_teleport', box=(200.0, 200.0, 256.0, 232.0, 312.0, 360.0),
                    keys={'target': 'td_dst'})
        dst = {'classname': 'info_teleport_destination', 'origin': '500 256 264', 'targetname': 'td_dst'}
        ex = dict(classname='trigger_changelevel', box=(320.0, 220.0, 0.0, 400.0, 300.0, 100.0),
                  keys={'map': 'e1m2'})
        st_side = {'classname': 'info_player_start', 'origin': '60 256 280'}
        st_td = {'classname': 'info_player_start', 'origin': '500 256 280'}
        on_box = (300.0, 192.0, 256.0, 700.0, 320.0, 320.0)
        pre_box = (110.0, 0.0, 256.0, 150.0, 512.0, 360.0)
        with tempfile.TemporaryDirectory() as tmp:
            for nm, tkeys in (('kill', {'killtarget': 'td'}), ('target', {'target': 'td'})):
                for tag, subs, pents in (
                    (f'tele_on_{nm}', [td, ex, tele, dict(classname='trigger_once', box=on_box, keys=tkeys)], [st_side, dst]),
                    (f'tele_pre_{nm}', [td, ex, tele, dict(classname='trigger_once', box=pre_box, keys=tkeys)], [st_side, dst]),
                    (f'start_on_{nm}', [td, ex, dict(classname='trigger_once', box=on_box, keys=tkeys)], [st_td]),
                ):
                    p = pathlib.Path(tmp) / f'{tag}.bsp'
                    _write_synthetic_sp_bsp(p, room=room, world_boxes=full, submodels=subs, point_ents=pents)
                    self.assertEqual(vprofile.profile(str(p), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [], tag)

            # Negative control: trapdoor never opened -> still softlock
            p_bad = pathlib.Path(tmp) / 'tele_closed_td.bsp'
            _write_synthetic_sp_bsp(p_bad, room=room, world_boxes=full, submodels=[td, ex, tele], point_ents=[st_side, dst])
            probs = vprofile.profile(str(p_bad), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs), probs)

    def test_bsp_sp_rising_door_lift_approach_trigger_boarding_window(self):
        room = (0.0, 0.0, 0.0, 1024.0, 512.0, 768.0)
        wl = [
            (0.0, 0.0, 0.0, 400.0, 512.0, 256.0),
            (528.0, 0.0, 0.0, 1024.0, 512.0, 512.0),
            (400.0, 0.0, 0.0, 528.0, 192.0, 768.0),
            (400.0, 320.0, 0.0, 528.0, 512.0, 768.0),
        ]
        lf = dict(classname='func_door', box=(400.0, 192.0, 8.0, 528.0, 320.0, 264.0),
                  keys={'targetname': 'lf', 'wait': '-1', 'angle': '-1', 'lip': '8'})
        lf_fast = dict(classname='func_door', box=(400.0, 192.0, 8.0, 528.0, 320.0, 264.0),
                       keys={'targetname': 'lf', 'wait': '-1', 'angle': '-1', 'lip': '8', 'speed': '400'})
        ex = dict(classname='trigger_changelevel', box=(900.0, 192.0, 512.0, 980.0, 320.0, 612.0),
                  keys={'map': 'e1m2'})
        s0 = {'classname': 'info_player_start', 'origin': '120 256 280'}
        tb = lambda a, b: dict(classname='trigger_once', box=(a, 0.0, 256.0, b, 512.0, 330.0), keys={'target': 'lf'})
        with tempfile.TemporaryDirectory() as tmp:
            for name, x0_, x1_ in (('near_20.bsp', 360.0, 380.0), ('near_40.bsp', 340.0, 360.0)):
                p = pathlib.Path(tmp) / name
                _write_synthetic_sp_bsp(p, room=room, world_boxes=wl, submodels=[lf, ex, tb(x0_, x1_)], point_ents=[s0])
                self.assertEqual(vprofile.profile(str(p), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [], name)

            # Negative controls: far trigger (200u back) and fast lift (speed=400, 40u back) -> softlock
            for name, door_, x0_, x1_ in (('far_200.bsp', lf, 180.0, 200.0), ('fast_40.bsp', lf_fast, 340.0, 360.0)):
                p = pathlib.Path(tmp) / name
                _write_synthetic_sp_bsp(p, room=room, world_boxes=wl, submodels=[door_, ex, tb(x0_, x1_)], point_ents=[s0])
                probs = vprofile.profile(str(p), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
                self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs), (name, probs))

    def test_bsp_sp_unified_timing_short_delay_below_floor_lift_slow_bridge_and_ferry(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1) Short vs long delay (direct, relay, chained) on 400u bridge
            room_br = (0.0, 0.0, 0.0, 1024.0, 512.0, 512.0)
            pit_br = [(0.0, 0.0, 0.0, 300.0, 512.0, 256.0), (700.0, 0.0, 0.0, 1024.0, 512.0, 256.0)]
            br_perm = dict(classname='func_door', box=(300.0, 192.0, 240.0, 700.0, 320.0, 256.0),
                           keys={'targetname': 'br', 'wait': '-1', 'angle': '180'})
            ex_br = dict(classname='trigger_changelevel', box=(900.0, 192.0, 256.0, 980.0, 320.0, 360.0),
                         keys={'map': 'e1m2'})
            s0_br = {'classname': 'info_player_start', 'origin': '96 256 280'}
            for nm, tkeys, extras, expect_ok in (
                ('kill_0.1.bsp', {'killtarget': 'br', 'delay': '0.1'}, [], False),
                ('kill_0.5.bsp', {'killtarget': 'br', 'delay': '0.5'}, [], False),
                ('target_0.5.bsp', {'target': 'br', 'delay': '0.5'}, [], False),
                ('relay_0.2.bsp', {'target': 'r_br'},
                 [{'classname': 'trigger_relay', 'origin': '200 256 320',
                   'targetname': 'r_br', 'killtarget': 'br', 'delay': '0.2'}], False),
                ('chain_0.4.bsp', {'target': 'r_br', 'delay': '0.2'},
                 [{'classname': 'trigger_relay', 'origin': '200 256 320',
                   'targetname': 'r_br', 'killtarget': 'br', 'delay': '0.2'}], False),
                ('kill_2.0.bsp', {'killtarget': 'br', 'delay': '2.0'}, [], True),
                ('target_2.0.bsp', {'target': 'br', 'delay': '2.0'}, [], True),
                ('chain_2.0.bsp', {'target': 'r_br', 'delay': '1.0'},
                 [{'classname': 'trigger_relay', 'origin': '200 256 320',
                   'targetname': 'r_br', 'killtarget': 'br', 'delay': '1.0'}], True),
            ):
                p = pathlib.Path(tmp) / nm
                _write_synthetic_sp_bsp(
                    p, room=room_br, world_boxes=pit_br,
                    submodels=[br_perm, ex_br, dict(classname='trigger_once',
                                                    box=(180.0, 0.0, 256.0, 220.0, 512.0, 360.0),
                                                    keys=tkeys)],
                    point_ents=[s0_br, *extras],
                )
                probs = vprofile.profile(str(p), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
                if expect_ok:
                    self.assertEqual(probs, [], (nm, probs))
                else:
                    self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs), (nm, probs))

            # 2) Below-floor wait=-1 rising lift (top starts 120u below approach floor at 100 u/s)
            room_lf = (0.0, 0.0, 0.0, 1408.0, 512.0, 768.0)
            wl_lf = [
                (0.0, 0.0, 0.0, 800.0, 512.0, 256.0),
                (928.0, 0.0, 0.0, 1408.0, 512.0, 512.0),
                (800.0, 0.0, 0.0, 928.0, 192.0, 768.0),
                (800.0, 320.0, 0.0, 928.0, 512.0, 768.0),
            ]
            lf_sub = dict(classname='func_door', box=(800.0, 192.0, 0.0, 928.0, 320.0, 136.0),
                          keys={'targetname': 'lf', 'wait': '-1', 'angle': '-1', 'lip': '-240', 'speed': '100'})
            ex_lf = dict(classname='trigger_changelevel', box=(1260.0, 192.0, 512.0, 1340.0, 320.0, 612.0),
                         keys={'map': 'e1m2'})
            s0_lf = {'classname': 'info_player_start', 'origin': '64 256 280'}
            for nm, x0_, x1_, dly_, expect_ok in (
                ('sub_200.bsp', 580.0, 600.0, None, True),
                ('sub_400.bsp', 380.0, 400.0, None, True),
                ('sub_600.bsp', 180.0, 200.0, None, False),
                ('sub_600_d1.bsp', 180.0, 200.0, '1.0', True),
            ):
                tk = {'target': 'lf'} if dly_ is None else {'target': 'lf', 'delay': dly_}
                p = pathlib.Path(tmp) / nm
                _write_synthetic_sp_bsp(
                    p, room=room_lf, world_boxes=wl_lf,
                    submodels=[lf_sub, ex_lf, dict(classname='trigger_once',
                                                   box=(x0_, 0.0, 256.0, x1_, 512.0, 330.0), keys=tk)],
                    point_ents=[s0_lf],
                )
                probs = vprofile.profile(str(p), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
                if expect_ok:
                    self.assertEqual(probs, [], (nm, probs))
                else:
                    self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs), (nm, probs))

            # 3) Slow-retracting horizontal bridges (speed=30): longitudinal & sideways vs fast sideways
            br_slow_long = dict(classname='func_door', box=(300.0, 192.0, 240.0, 700.0, 320.0, 256.0),
                                keys={'targetname': 'br', 'wait': '-1', 'angle': '180', 'speed': '30'})
            trig_br = dict(classname='trigger_once', box=(180.0, 0.0, 256.0, 220.0, 512.0, 360.0),
                           keys={'target': 'br'})
            p_sl = pathlib.Path(tmp) / 'slow_long.bsp'
            _write_synthetic_sp_bsp(p_sl, room=room_br, world_boxes=pit_br,
                                    submodels=[br_slow_long, ex_br, trig_br], point_ents=[s0_br])
            self.assertEqual(vprofile.profile(str(p_sl), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [])

            pit_side = pit_br + [
                (300.0, 0.0, 0.0, 700.0, 192.0, 512.0),
                (300.0, 320.0, 0.0, 700.0, 512.0, 512.0),
            ]
            for nm, spd_, expect_ok in (('slow_side.bsp', '30', True), ('fast_side.bsp', '100', False)):
                br_sd = dict(classname='func_door', box=(300.0, 192.0, 240.0, 700.0, 320.0, 256.0),
                             keys={'targetname': 'br', 'wait': '-1', 'angle': '90', 'speed': spd_})
                p = pathlib.Path(tmp) / nm
                _write_synthetic_sp_bsp(p, room=room_br, world_boxes=pit_side,
                                        submodels=[br_sd, ex_br, trig_br], point_ents=[s0_br])
                probs = vprofile.profile(str(p), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
                if expect_ok:
                    self.assertEqual(probs, [], (nm, probs))
                else:
                    self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs), (nm, probs))

            # 4) func_door ferry platform triggered 20-40u ahead vs fast/far controls
            room_fy = (0.0, 0.0, 0.0, 1664.0, 512.0, 512.0)
            wl_fy = [(0.0, 0.0, 0.0, 768.0, 512.0, 256.0), (1280.0, 0.0, 0.0, 1664.0, 512.0, 256.0)]
            ex_fy = dict(classname='trigger_changelevel', box=(1500.0, 192.0, 256.0, 1580.0, 320.0, 360.0),
                         keys={'map': 'e1m2'})
            s0_fy = {'classname': 'info_player_start', 'origin': '64 256 280'}
            for nm, spd_, x0_, x1_, dly_, expect_ok in (
                ('ferry_20.bsp', '100', 728.0, 748.0, None, True),
                ('ferry_40.bsp', '100', 708.0, 728.0, None, True),
                ('ferry_fast_40.bsp', '400', 708.0, 728.0, None, False),
                ('ferry_far_600.bsp', '100', 148.0, 168.0, None, False),
                ('ferry_far_600_d2.bsp', '100', 148.0, 168.0, '2.0', True),
            ):
                fy = dict(classname='func_door', box=(768.0, 192.0, 240.0, 896.0, 320.0, 256.0),
                          keys={'targetname': 'fy', 'wait': '-1', 'angle': '0', 'lip': '-256', 'speed': spd_})
                tk = {'target': 'fy'} if dly_ is None else {'target': 'fy', 'delay': dly_}
                p = pathlib.Path(tmp) / nm
                _write_synthetic_sp_bsp(
                    p, room=room_fy, world_boxes=wl_fy,
                    submodels=[fy, ex_fy, dict(classname='trigger_once',
                                               box=(x0_, 0.0, 256.0, x1_, 512.0, 330.0), keys=tk)],
                    point_ents=[s0_fy],
                )
                probs = vprofile.profile(str(p), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
                if expect_ok:
                    self.assertEqual(probs, [], (nm, probs))
                else:
                    self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs), (nm, probs))

    def test_bsp_sp_delayed_bridge_trigger_before_button_opened_gate(self):
        room = (0.0, 0.0, 0.0, 1024.0, 512.0, 512.0)
        w = [
            (0.0, 0.0, 0.0, 300.0, 512.0, 256.0),
            (700.0, 0.0, 0.0, 1024.0, 512.0, 256.0),
            (268.0, 0.0, 256.0, 300.0, 192.0, 512.0),
            (268.0, 320.0, 256.0, 300.0, 512.0, 512.0),
            (268.0, 192.0, 384.0, 300.0, 320.0, 512.0),
        ]
        btn = dict(classname='func_button', box=(0.0, 224.0, 288.0, 16.0, 288.0, 320.0),
                   keys={'angle': '180', 'target': 'gate', 'wait': '-1'})
        gate = dict(classname='func_door', box=(268.0, 192.0, 256.0, 300.0, 320.0, 384.0),
                    keys={'targetname': 'gate', 'wait': '-1', 'angle': '-1', 'spawnflags': '4'})
        br = dict(classname='func_door', box=(300.0, 192.0, 240.0, 700.0, 320.0, 256.0),
                  keys={'targetname': 'br', 'wait': '-1', 'angle': '180'})
        ex = dict(classname='trigger_changelevel', box=(900.0, 192.0, 256.0, 980.0, 320.0, 360.0),
                  keys={'map': 'e1m2'})
        s0 = {'classname': 'info_player_start', 'origin': '80 256 280'}
        with tempfile.TemporaryDirectory() as tmp:
            for nm, tkeys, extras, expect_ok in (
                ('gated_kill_5.bsp', {'killtarget': 'br', 'delay': '5'}, [], True),
                ('gated_target_5.bsp', {'target': 'br', 'delay': '5'}, [], True),
                ('gated_relay_kill_5.bsp', {'target': 'r_br'},
                 [{'classname': 'trigger_relay', 'origin': '200 256 320',
                   'targetname': 'r_br', 'killtarget': 'br', 'delay': '5'}], True),
                ('gated_relay_target_5.bsp', {'target': 'r_br'},
                 [{'classname': 'trigger_relay', 'origin': '200 256 320',
                   'targetname': 'r_br', 'target': 'br', 'delay': '5'}], True),
                ('gated_kill_0.2.bsp', {'killtarget': 'br', 'delay': '0.2'}, [], False),
                ('gated_target_0.2.bsp', {'target': 'br', 'delay': '0.2'}, [], False),
                ('gated_relay_kill_0.2.bsp', {'target': 'r_br'},
                 [{'classname': 'trigger_relay', 'origin': '200 256 320',
                   'targetname': 'r_br', 'killtarget': 'br', 'delay': '0.2'}], False),
            ):
                p = pathlib.Path(tmp) / nm
                _write_synthetic_sp_bsp(
                    p, room=room, world_boxes=w,
                    submodels=[btn, gate, br, ex, dict(classname='trigger_once',
                                                       box=(180.0, 0.0, 256.0, 220.0, 512.0, 360.0),
                                                       keys=tkeys)],
                    point_ents=[s0, *extras],
                )
                probs = vprofile.profile(str(p), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
                if expect_ok:
                    self.assertEqual(probs, [], (nm, probs))
                else:
                    self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs), (nm, probs))

    def test_bsp_sp_multi_bridge_island_and_short_hop_timing(self):
        room = (0.0, 0.0, 0.0, 1664.0, 512.0, 512.0)
        w = [
            (0.0, 0.0, 0.0, 320.0, 512.0, 256.0),
            (704.0, 0.0, 0.0, 832.0, 512.0, 256.0),
            (1216.0, 0.0, 0.0, 1664.0, 512.0, 256.0),
        ]
        ex = dict(classname='trigger_changelevel', box=(1536.0, 192.0, 256.0, 1616.0, 320.0, 360.0),
                  keys={'map': 'e1m2'})
        s0 = {'classname': 'info_player_start', 'origin': '64 256 280'}
        with tempfile.TemporaryDirectory() as tmp:
            # 1) One delayed trigger removes two bridges separated by a static island
            br1 = dict(classname='func_door', box=(320.0, 192.0, 240.0, 704.0, 320.0, 256.0),
                       keys={'targetname': 'br', 'wait': '-1', 'angle': '180'})
            br2 = dict(classname='func_door', box=(832.0, 192.0, 240.0, 1216.0, 320.0, 256.0),
                       keys={'targetname': 'br', 'wait': '-1', 'angle': '180'})
            for kind in ('killtarget', 'target'):
                for dly_, expect_ok in (('5', True), ('1.6', False)):
                    p = pathlib.Path(tmp) / f'two_{kind}_{dly_}.bsp'
                    _write_synthetic_sp_bsp(
                        p, room=room, world_boxes=w,
                        submodels=[br1, br2, ex, dict(classname='trigger_once',
                                                      box=(192.0, 0.0, 256.0, 232.0, 512.0, 360.0),
                                                      keys={kind: 'br', 'delay': dly_})],
                        point_ents=[s0],
                    )
                    probs = vprofile.profile(str(p), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
                    if expect_ok:
                        self.assertEqual(probs, [], (kind, dly_, probs))
                    else:
                        self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs),
                                        (kind, dly_, probs))
                        self.assertFalse(any('return-trip stranding' in pr for pr in probs),
                                         (kind, dly_, probs))

            # 2) Short-hop landing off a retracting first bridge onto a static island continues to time a second bridge
            hbr1 = dict(classname='func_door', box=(320.0, 192.0, 240.0, 704.0, 320.0, 256.0),
                        keys={'targetname': 'br1', 'wait': '-1', 'angle': '180', 'speed': '60'})
            hbr2 = dict(classname='func_door', box=(832.0, 192.0, 240.0, 1216.0, 320.0, 256.0),
                        keys={'targetname': 'br2', 'wait': '-1', 'angle': '180'})
            htrig = dict(classname='trigger_once', box=(272.0, 0.0, 256.0, 296.0, 512.0, 360.0),
                         keys={'target': 'both'})
            r1 = {'classname': 'trigger_relay', 'origin': '280 256 320',
                  'targetname': 'both', 'target': 'br1', 'delay': '0'}
            for dly_, expect_ok in (('4.5', True), ('2.0', False)):
                p = pathlib.Path(tmp) / f'hop_two_{dly_}.bsp'
                r2 = {'classname': 'trigger_relay', 'origin': '280 288 320',
                      'targetname': 'both', 'killtarget': 'br2', 'delay': dly_}
                _write_synthetic_sp_bsp(
                    p, room=room, world_boxes=w,
                    submodels=[hbr1, hbr2, ex, htrig],
                    point_ents=[s0, r1, r2],
                )
                probs = vprofile.profile(str(p), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
                if expect_ok:
                    self.assertEqual(probs, [], ('hop', dly_, probs))
                else:
                    self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs),
                                    ('hop', dly_, probs))
                    self.assertFalse(any('return-trip stranding' in pr for pr in probs),
                                     ('hop', dly_, probs))

    def test_bsp_sp_items_and_triggers_across_removed_bridge_are_not_kept(self):
        room = (0.0, 0.0, 0.0, 1024.0, 512.0, 512.0)
        w = [
            (0.0, 0.0, 0.0, 300.0, 512.0, 256.0),
            (700.0, 0.0, 0.0, 1024.0, 512.0, 256.0),
            (64.0, 0.0, 256.0, 80.0, 192.0, 512.0),
            (64.0, 320.0, 256.0, 80.0, 512.0, 512.0),
            (64.0, 192.0, 384.0, 80.0, 320.0, 512.0),
        ]
        br = dict(classname='func_door', box=(300.0, 192.0, 240.0, 700.0, 320.0, 256.0),
                  keys={'targetname': 'br', 'wait': '-1', 'angle': '180'})
        ex = dict(classname='trigger_changelevel', box=(4.0, 200.0, 256.0, 40.0, 312.0, 356.0),
                  keys={'map': 'e1m2'})
        sil = dict(classname='func_door', box=(64.0, 192.0, 256.0, 80.0, 320.0, 384.0),
                   keys={'spawnflags': '16', 'angle': '-1'})
        gate = dict(classname='func_door', box=(64.0, 192.0, 256.0, 80.0, 320.0, 384.0),
                    keys={'targetname': 'gate', 'wait': '-1', 'angle': '-1'})
        far_t = dict(classname='trigger_once', box=(800.0, 0.0, 256.0, 860.0, 512.0, 360.0),
                     keys={'target': 'gate'})
        s0 = {'classname': 'info_player_start', 'origin': '120 256 280'}
        key1 = {'classname': 'item_key1', 'origin': '860 256 280'}
        with tempfile.TemporaryDirectory() as tmp:
            for nm, tkeys in (('kill', {'killtarget': 'br'}), ('target', {'target': 'br'})):
                pre_t = dict(classname='trigger_once', box=(180.0, 0.0, 256.0, 220.0, 512.0, 360.0), keys=tkeys)
                p_k = pathlib.Path(tmp) / f'key_{nm}.bsp'
                _write_synthetic_sp_bsp(p_k, room=room, world_boxes=w, submodels=[br, sil, ex, pre_t], point_ents=[s0, key1])
                probs_k = vprofile.profile(str(p_k), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
                self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs_k), (nm, 'key', probs_k))

                p_g = pathlib.Path(tmp) / f'gate_{nm}.bsp'
                _write_synthetic_sp_bsp(p_g, room=room, world_boxes=w, submodels=[br, gate, ex, pre_t, far_t], point_ents=[s0])
                probs_g = vprofile.profile(str(p_g), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
                self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs_g), (nm, 'gate', probs_g))

            # Positive control: bridge stays -> key across bridge opens exit door on start side
            p_ok = pathlib.Path(tmp) / 'bridge_ok.bsp'
            _write_synthetic_sp_bsp(p_ok, room=room, world_boxes=w, submodels=[br, sil, ex], point_ents=[s0, key1])
            self.assertEqual(vprofile.profile(str(p_ok), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [])

    def test_bsp_sp_kill_trigger_on_bridge_cuts_past_trigger_and_allows_gated_alt_path(self):
        room = (0.0, 0.0, 0.0, 1024.0, 512.0, 512.0)
        pit = [(0.0, 0.0, 0.0, 300.0, 512.0, 256.0), (700.0, 0.0, 0.0, 1024.0, 512.0, 256.0)]
        br = dict(classname='func_door', box=(300.0, 192.0, 240.0, 700.0, 320.0, 256.0),
                  keys={'targetname': 'br', 'wait': '-1', 'angle': '180'})
        ex = dict(classname='trigger_changelevel', box=(900.0, 192.0, 256.0, 980.0, 320.0, 360.0),
                  keys={'map': 'e1m2'})
        s0 = {'classname': 'info_player_start', 'origin': '60 256 280'}
        with tempfile.TemporaryDirectory() as tmp:
            for nm, x0, x1 in (
                ('near_end', 300.0, 350.0),
                ('8u_in', 318.0, 350.0),
                ('60u_in', 360.0, 400.0),
                ('whole_bridge', 300.0, 700.0),
            ):
                p = pathlib.Path(tmp) / f'{nm}.bsp'
                t = dict(classname='trigger_once', box=(x0, 0.0, 256.0, x1, 512.0, 360.0),
                         keys={'killtarget': 'br'})
                _write_synthetic_sp_bsp(p, room=room, world_boxes=pit, submodels=[br, ex, t], point_ents=[s0])
                probs = vprofile.profile(str(p), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
                self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs), (nm, probs))

            # Kill trigger on the last 100u of the 400u bridge -> jumpable -> OK
            p_jump = pathlib.Path(tmp) / 'last_100u.bsp'
            t_jump = dict(classname='trigger_once', box=(600.0, 0.0, 256.0, 650.0, 512.0, 360.0),
                          keys={'killtarget': 'br'})
            _write_synthetic_sp_bsp(p_jump, room=room, world_boxes=pit, submodels=[br, ex, t_jump], point_ents=[s0])
            self.assertEqual(vprofile.profile(str(p_jump), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [])

            # Short lower corridor has killer/retractor trigger; upper corridor behind button-opened gate -> OK
            alt_w = list(pit) + [
                (128.0, 144.0, 256.0, 224.0, 368.0, 512.0),  # center divider splitting y=0..144 and y=368..512
                (160.0, 368.0, 384.0, 192.0, 512.0, 512.0),  # lintel above upper gate
            ]
            gate = dict(classname='func_door', box=(160.0, 368.0, 256.0, 192.0, 512.0, 384.0),
                        keys={'targetname': 'g', 'wait': '-1', 'angle': '-1'})
            btn = dict(classname='func_button', box=(0.0, 224.0, 288.0, 16.0, 288.0, 320.0),
                       keys={'target': 'g', 'wait': '-1', 'angle': '180'})
            for nm, tkeys in (('kill', {'killtarget': 'br'}), ('target', {'target': 'br'})):
                p_alt = pathlib.Path(tmp) / f'alt_{nm}.bsp'
                t_short = dict(classname='trigger_once', box=(160.0, 0.0, 256.0, 192.0, 144.0, 360.0), keys=tkeys)
                _write_synthetic_sp_bsp(p_alt, room=room, world_boxes=alt_w,
                                        submodels=[br, gate, btn, ex, t_short], point_ents=[s0])
                self.assertEqual(vprofile.profile(str(p_alt), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [], nm)

    def test_bsp_sp_kill_trigger_on_bridge_drops_post_trigger_key_and_gate_trigger(self):
        room = (0.0, 0.0, 0.0, 1024.0, 512.0, 512.0)
        w = [
            (0.0, 0.0, 0.0, 300.0, 512.0, 256.0),
            (700.0, 0.0, 0.0, 1024.0, 512.0, 256.0),
            (64.0, 0.0, 256.0, 80.0, 192.0, 512.0),
            (64.0, 320.0, 256.0, 80.0, 512.0, 512.0),
            (64.0, 192.0, 384.0, 80.0, 320.0, 512.0),
        ]
        br = dict(classname='func_door', box=(300.0, 192.0, 240.0, 700.0, 320.0, 256.0),
                  keys={'targetname': 'br', 'wait': '-1', 'angle': '180'})
        sil = dict(classname='func_door', box=(64.0, 192.0, 256.0, 80.0, 320.0, 384.0),
                   keys={'spawnflags': '16', 'angle': '-1'})
        gate = dict(classname='func_door', box=(64.0, 192.0, 256.0, 80.0, 320.0, 384.0),
                    keys={'targetname': 'gate', 'wait': '-1', 'angle': '-1'})
        ex = dict(classname='trigger_changelevel', box=(4.0, 200.0, 256.0, 40.0, 312.0, 356.0),
                  keys={'map': 'e1m2'})
        kt = dict(classname='trigger_once', box=(360.0, 0.0, 256.0, 400.0, 512.0, 360.0),
                  keys={'killtarget': 'br'})
        s0 = {'classname': 'info_player_start', 'origin': '120 256 280'}
        with tempfile.TemporaryDirectory() as tmp:
            # Keys on the vanished bridge past the kill trigger -> softlock
            for kx in (500, 560, 680):
                p = pathlib.Path(tmp) / f'key_{kx}.bsp'
                k_ent = {'classname': 'item_key1', 'origin': f'{kx} 256 280'}
                _write_synthetic_sp_bsp(p, room=room, world_boxes=w, submodels=[br, sil, ex, kt],
                                        point_ents=[s0, k_ent])
                probs = vprofile.profile(str(p), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
                self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs), (kx, probs))

            # Gate trigger on the vanished bridge past the kill trigger -> softlock
            p_g = pathlib.Path(tmp) / 'gate_post.bsp'
            t_gate = dict(classname='trigger_once', box=(480.0, 192.0, 256.0, 520.0, 320.0, 330.0),
                          keys={'target': 'gate'})
            _write_synthetic_sp_bsp(p_g, room=room, world_boxes=w, submodels=[br, gate, ex, kt, t_gate],
                                    point_ents=[s0])
            probs_g = vprofile.profile(str(p_g), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs_g), probs_g)

            # Positive controls: key before the kill trigger, or no kill trigger -> OK
            p_pre = pathlib.Path(tmp) / 'key_pre.bsp'
            _write_synthetic_sp_bsp(
                p_pre, room=room, world_boxes=w, submodels=[br, sil, ex, kt],
                point_ents=[s0, {'classname': 'item_key1', 'origin': '330 256 280'}],
            )
            self.assertEqual(vprofile.profile(str(p_pre), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [])

            p_ctrl = pathlib.Path(tmp) / 'key_ctrl.bsp'
            _write_synthetic_sp_bsp(
                p_ctrl, room=room, world_boxes=w, submodels=[br, sil, ex],
                point_ents=[s0, {'classname': 'item_key1', 'origin': '500 256 280'}],
            )
            self.assertEqual(vprofile.profile(str(p_ctrl), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [])

    def test_bsp_sp_elevated_spawn_drops_gravity_water_and_invalid_guards(self):
        tall_room = (0.0, 0.0, 0.0, 1024.0, 512.0, 640.0)
        ex = dict(classname='trigger_changelevel', box=(860.0, 192.0, 0.0, 960.0, 320.0, 128.0),
                  keys={'map': 'e1m2'})
        sp_high = [
            {'classname': 'info_player_start', 'origin': '128 256 424'},
            {'classname': 'info_player_coop', 'origin': '192 256 424'},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            # 1) e1m8.bsp auto-detects sv_gravity=100; 400u drop resolves cleanly with 0 fall damage
            p_e1m8 = pathlib.Path(tmp) / 'e1m8.bsp'
            _write_synthetic_sp_bsp(p_e1m8, room=tall_room, submodels=[ex], point_ents=sp_high)
            res_e1m8 = vprofile.profile(str(p_e1m8), mode='sp', map_json=False, check_only=True)
            chk_e1m8 = res_e1m8['_check']
            self.assertEqual(chk_e1m8['sp_problems'], [])
            self.assertEqual(chk_e1m8['spawns_off_floor'], [])
            self.assertEqual(chk_e1m8['sp_gravity'], 100.0)
            self.assertGreaterEqual(res_e1m8['spawns'], 1)
            self.assertEqual(len(chk_e1m8['sp_spawn_drops']), 2)
            self.assertEqual(chk_e1m8['sp_spawn_drops'][0]['drop'], 400.0)
            self.assertEqual(chk_e1m8['sp_spawn_drops'][0]['fall_damage'], 0)
            self.assertTrue(any('sv_gravity=100; 0 fall damage' in n for n in chk_e1m8['sp_notes']),
                            chk_e1m8['sp_notes'])

            # 2) Non-e1m8 map at default sv_gravity=800 resolves 400u dry drop with 5 HP fall-damage note;
            # vanilla world.qc ignores worldspawn "gravity", so only explicit gravity=100 clears fall damage
            p_dry = pathlib.Path(tmp) / 'tall_dry.bsp'
            _write_synthetic_sp_bsp(p_dry, room=tall_room, submodels=[ex], point_ents=sp_high[:1])
            chk_800 = vprofile.profile(str(p_dry), mode='sp', map_json=False, check_only=True)['_check']
            self.assertEqual(chk_800['sp_problems'], [])
            self.assertEqual(chk_800['spawns_off_floor'], [])
            self.assertEqual(chk_800['sp_gravity'], 800.0)
            self.assertEqual(chk_800['sp_spawn_drops'][0]['fall_damage'], 5)
            self.assertTrue(any('5 HP Quake 1 fall damage' in n for n in chk_800['sp_notes']), chk_800['sp_notes'])

            chk_ovr = vprofile.profile(str(p_dry), mode='sp', map_json=False, gravity=100, check_only=True)['_check']
            self.assertEqual(chk_ovr['sp_gravity'], 100.0)
            self.assertEqual(chk_ovr['sp_spawn_drops'][0]['fall_damage'], 0)

            p_wg = pathlib.Path(tmp) / 'world_lowgrav.bsp'
            _write_synthetic_sp_bsp(
                p_wg, room=tall_room, submodels=[ex], point_ents=sp_high[:1],
                world_keys={'gravity': '100'},
            )
            chk_wg = vprofile.profile(str(p_wg), mode='sp', map_json=False, check_only=True)['_check']
            self.assertEqual(chk_wg['sp_problems'], [])
            self.assertEqual(chk_wg['sp_gravity'], 800.0)
            self.assertEqual(chk_wg['sp_spawn_drops'][0]['fall_damage'], 5)

            # 3) Elevated drop into *water* pool at sv_gravity=800 -> 0 fall damage & swims out to exit
            p_water = pathlib.Path(tmp) / 'water_drop.bsp'
            _write_synthetic_sp_bsp(
                p_water,
                room=tall_room,
                world_boxes=[(320.0, 0.0, 0.0, 1024.0, 512.0, 96.0)],
                water_boxes=[(0.0, 0.0, 0.0, 320.0, 512.0, 128.0)],
                submodels=[dict(classname='trigger_changelevel', box=(860.0, 192.0, 96.0, 960.0, 320.0, 224.0),
                                keys={'map': 'e1m2'})],
                point_ents=[{'classname': 'info_player_start', 'origin': '128 256 424'}],
            )
            chk_w = vprofile.profile(str(p_water), mode='sp', map_json=False, check_only=True)['_check']
            self.assertEqual(chk_w['sp_problems'], [])
            self.assertEqual(chk_w['spawns_off_floor'], [])
            self.assertTrue(chk_w['sp_spawn_drops'][0]['in_water'])
            self.assertEqual(chk_w['sp_spawn_drops'][0]['fall_damage'], 0)
            self.assertTrue(any('into water' in n and '0 fall damage' in n for n in chk_w['sp_notes']),
                            chk_w['sp_notes'])

            # 4) Mid-air water curtain above dry floor must NOT falsely mark landing as in_water
            p_curt = pathlib.Path(tmp) / 'water_curtain.bsp'
            _write_synthetic_sp_bsp(
                p_curt, room=tall_room,
                water_boxes=[(0.0, 0.0, 240.0, 320.0, 512.0, 300.0)],
                submodels=[ex],
                point_ents=[{'classname': 'info_player_start', 'origin': '128 256 424'}],
            )
            chk_curt = vprofile.profile(str(p_curt), mode='sp', map_json=False, check_only=True)['_check']
            self.assertEqual(chk_curt['sp_problems'], [])
            self.assertFalse(chk_curt['sp_spawn_drops'][0]['in_water'])
            self.assertEqual(chk_curt['sp_spawn_drops'][0]['fall_damage'], 5)

            # 5) Negative controls: clipped inside solid brush above floor, outside map in void,
            # lava floor above dry lower room (no tunneling), and clipped inside initial closed func_door
            p_clip = pathlib.Path(tmp) / 'clipped_above_floor.bsp'
            _write_synthetic_sp_bsp(
                p_clip, room=tall_room,
                world_boxes=[(64.0, 192.0, 192.0, 256.0, 320.0, 320.0)],
                submodels=[ex],
                point_ents=[{'classname': 'info_player_start', 'origin': '160 256 256'}],
            )
            chk_clip = vprofile.profile(str(p_clip), mode='sp', map_json=False, check_only=True)['_check']
            self.assertTrue(any('not standing on walkable floor' in pr and 'clipped' in pr
                                for pr in chk_clip['sp_problems']), chk_clip['sp_problems'])
            self.assertTrue(bool(chk_clip['spawns_off_floor']))

            p_void = pathlib.Path(tmp) / 'void_spawn.bsp'
            _write_synthetic_sp_bsp(
                p_void, room=tall_room, submodels=[ex],
                point_ents=[{'classname': 'info_player_start', 'origin': '-500 256 128'}],
            )
            chk_void = vprofile.profile(str(p_void), mode='sp', map_json=False, check_only=True)['_check']
            self.assertTrue(any('not standing on walkable floor' in pr for pr in chk_void['sp_problems']),
                            chk_void['sp_problems'])
            self.assertTrue(bool(chk_void['spawns_off_floor']))

            # Two-story room: upper floor slab at z=224..256 topped with lava z=256..288 over dry lower z=0.
            # Spawn at z=480 must stop at the upper lava slab and fail (never tunnel to z=0).
            p_lava_slab = pathlib.Path(tmp) / 'lava_above_dry.bsp'
            _write_synthetic_sp_bsp(
                p_lava_slab, room=tall_room,
                world_boxes=[(0.0, 0.0, 224.0, 512.0, 512.0, 256.0)],
                lava_boxes=[(0.0, 0.0, 256.0, 512.0, 512.0, 288.0)],
                submodels=[ex],
                point_ents=[{'classname': 'info_player_start', 'origin': '128 256 480'}],
            )
            chk_ls = vprofile.profile(str(p_lava_slab), mode='sp', map_json=False, check_only=True)['_check']
            self.assertTrue(any('not standing on walkable floor' in pr and 'lava/slime' in pr
                                for pr in chk_ls['sp_problems']), chk_ls['sp_problems'])
            self.assertTrue(bool(chk_ls['spawns_off_floor']))

            # Spawn clipped inside an initial closed func_door at t=0
            p_door_clip = pathlib.Path(tmp) / 'door_clip.bsp'
            _write_synthetic_sp_bsp(
                p_door_clip, room=tall_room,
                submodels=[
                    dict(classname='func_door', box=(96.0, 192.0, 0.0, 160.0, 320.0, 128.0),
                         keys={'targetname': 'd', 'angle': '-1'}),
                    ex,
                ],
                point_ents=[{'classname': 'info_player_start', 'origin': '128 256 56'}],
            )
            chk_dc = vprofile.profile(str(p_door_clip), mode='sp', map_json=False, check_only=True)['_check']
            self.assertTrue(any('not standing on walkable floor' in pr and 'clipped' in pr
                                for pr in chk_dc['sp_problems']), chk_dc['sp_problems'])
            self.assertTrue(bool(chk_dc['spawns_off_floor']))

    def test_bsp_sp_sunk_spawns_within_checkstuck_tolerance_pass(self):
        room = (0.0, 0.0, 0.0, 1024.0, 512.0, 512.0)
        ex = dict(classname='trigger_changelevel', box=(860.0, 192.0, 0.0, 960.0, 320.0, 128.0),
                  keys={'map': 'e1m2'})
        with tempfile.TemporaryDirectory() as tmp:
            # 1) Spawn 4u, 8u, or 17u low on an initial func_door top -> SV_CheckStuck lifts cleanly
            door_plat = dict(classname='func_door', box=(64.0, 192.0, 0.0, 256.0, 320.0, 64.0),
                             keys={'targetname': 'd', 'angle': '-1'})
            for sink_u in (4, 8, 17):
                p_door = pathlib.Path(tmp) / f'door_sunk_{sink_u}.bsp'
                _write_synthetic_sp_bsp(
                    p_door, room=room, submodels=[door_plat, ex],
                    point_ents=[{'classname': 'info_player_start', 'origin': f'160 256 {64 + 24 - sink_u}'}],
                )
                chk_d = vprofile.profile(str(p_door), mode='sp', map_json=False, check_only=True)['_check']
                self.assertEqual(chk_d['sp_problems'], [], f'door sink={sink_u}')
                self.assertEqual(chk_d['spawns_off_floor'], [], f'door sink={sink_u}')

            # Exact boundary & deeper negative controls on initial func_door top (18u and 24u > 17u)
            for sink_u in (18, 24):
                p_door_deep = pathlib.Path(tmp) / f'door_sunk_{sink_u}.bsp'
                _write_synthetic_sp_bsp(
                    p_door_deep, room=room, submodels=[door_plat, ex],
                    point_ents=[{'classname': 'info_player_start', 'origin': f'160 256 {64 + 24 - sink_u}'}],
                )
                chk_dd = vprofile.profile(str(p_door_deep), mode='sp', map_json=False, check_only=True)['_check']
                self.assertTrue(any('clipped' in pr for pr in chk_dd['sp_problems']),
                                f'door sink={sink_u}: {chk_dd["sp_problems"]}')
                self.assertTrue(bool(chk_dd['spawns_off_floor']), f'door sink={sink_u}')

            # Exact SV_CheckStuck boundary on a static world ledge: 17u passes, 18u fails
            ledge = [(64.0, 192.0, 0.0, 256.0, 320.0, 64.0)]
            p_ledge_17 = pathlib.Path(tmp) / 'ledge_sunk_17.bsp'
            _write_synthetic_sp_bsp(
                p_ledge_17, room=room, world_boxes=ledge, submodels=[ex],
                point_ents=[{'classname': 'info_player_start', 'origin': f'160 256 {64 + 24 - 17}'}],
            )
            chk_l17 = vprofile.profile(str(p_ledge_17), mode='sp', map_json=False, check_only=True)['_check']
            self.assertEqual(chk_l17['sp_problems'], [])
            self.assertEqual(chk_l17['spawns_off_floor'], [])

            p_ledge_18 = pathlib.Path(tmp) / 'ledge_sunk_18.bsp'
            _write_synthetic_sp_bsp(
                p_ledge_18, room=room, world_boxes=ledge, submodels=[ex],
                point_ents=[{'classname': 'info_player_start', 'origin': f'160 256 {64 + 24 - 18}'}],
            )
            chk_l18 = vprofile.profile(str(p_ledge_18), mode='sp', map_json=False, check_only=True)['_check']
            self.assertTrue(any('clipped' in pr for pr in chk_l18['sp_problems']), chk_l18['sp_problems'])
            self.assertTrue(bool(chk_l18['spawns_off_floor']))

            # 2) Spawn at z=24 straddling a 16u step edge (like e3m7 DM spawn) -> passes and counted
            p_step = pathlib.Path(tmp) / 'step_straddle.bsp'
            _write_synthetic_sp_bsp(
                p_step, room=room,
                world_boxes=[(256.0, 0.0, 0.0, 512.0, 512.0, 16.0)],
                submodels=[ex],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '128 256 24'},
                    {'classname': 'info_player_deathmatch', 'origin': '252 256 24'},
                ],
            )
            res_st = vprofile.profile(str(p_step), mode='sp', map_json=False, check_only=True)
            chk_st = res_st['_check']
            self.assertEqual(chk_st['sp_problems'], [])
            self.assertEqual(chk_st['spawns_off_floor'], [])
            self.assertEqual(res_st['spawns'], 2)

    def test_bsp_sp_elevated_start2_lands_on_initial_closed_door_bridge_over_lava(self):
        room = (0.0, 0.0, 0.0, 1024.0, 512.0, 512.0)
        ledges = [
            (0.0, 0.0, 0.0, 300.0, 512.0, 128.0),
            (700.0, 0.0, 0.0, 1024.0, 512.0, 128.0),
        ]
        lava_pit = [(300.0, 0.0, 0.0, 700.0, 512.0, 64.0)]
        bridge = dict(classname='func_door', box=(300.0, 192.0, 112.0, 700.0, 320.0, 128.0),
                      keys={'targetname': 'br', 'angle': '180'})
        ex = dict(classname='trigger_changelevel', box=(860.0, 192.0, 128.0, 960.0, 320.0, 256.0),
                  keys={'map': 'e1m2'})
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / 'start2_bridge_drop.bsp'
            _write_synthetic_sp_bsp(
                p, room=room, world_boxes=ledges, lava_boxes=lava_pit,
                submodels=[bridge, ex],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '128 256 152'},
                    {'classname': 'info_player_start2', 'origin': '500 256 328'},
                ],
            )
            chk = vprofile.profile(str(p), mode='sp', map_json=False, check_only=True)['_check']
            self.assertEqual(chk['sp_problems'], [])
            self.assertEqual(chk['spawns_off_floor'], [])
            self.assertEqual(len(chk['sp_spawn_drops']), 1)
            self.assertEqual(chk['sp_spawn_drops'][0]['label'], 'info_player_start2 #0')
            self.assertEqual(chk['sp_spawn_drops'][0]['landing_z'], 128.0)
            self.assertEqual(chk['sp_spawn_drops'][0]['drop'], 176.0)

    def test_bsp_sp_drop_shaft_triggers_and_teleporter(self):
        tall_room = (0.0, 0.0, 0.0, 1024.0, 512.0, 640.0)
        # Partition wall at x=512..544 with doorway at y=192..320 z=0..128
        gate_wall = [
            (512.0, 0.0, 0.0, 544.0, 192.0, 640.0),
            (512.0, 320.0, 0.0, 544.0, 512.0, 640.0),
            (512.0, 192.0, 128.0, 544.0, 320.0, 640.0),
        ]
        gate = dict(classname='func_door', box=(512.0, 192.0, 0.0, 544.0, 320.0, 128.0),
                    keys={'targetname': 'exit_gate', 'wait': '-1', 'angle': '-1'})
        ex = dict(classname='trigger_changelevel', box=(860.0, 192.0, 0.0, 960.0, 320.0, 128.0),
                  keys={'map': 'e1m2'})
        s_hi = {'classname': 'info_player_start', 'origin': '128 256 424'}
        with tempfile.TemporaryDirectory() as tmp:
            # 1) Mid-air trigger_once at z=160..192 in spawn drop shaft opens exit gate -> passes
            p_trig = pathlib.Path(tmp) / 'shaft_trig.bsp'
            _write_synthetic_sp_bsp(
                p_trig, room=tall_room, world_boxes=gate_wall,
                submodels=[
                    gate, ex,
                    dict(classname='trigger_once', box=(64.0, 192.0, 160.0, 192.0, 320.0, 192.0),
                         keys={'target': 'exit_gate'}),
                ],
                point_ents=[s_hi],
            )
            self.assertEqual(vprofile.profile(str(p_trig), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [])

            # 2) Mid-air trigger_teleport in spawn drop shaft leading to a sealed closet -> softlock
            closet_wall = [(512.0, 0.0, 0.0, 544.0, 512.0, 640.0)]
            p_trap = pathlib.Path(tmp) / 'shaft_tele_trap.bsp'
            _write_synthetic_sp_bsp(
                p_trap, room=tall_room, world_boxes=closet_wall,
                submodels=[
                    dict(classname='trigger_changelevel', box=(320.0, 192.0, 0.0, 420.0, 320.0, 128.0),
                         keys={'map': 'e1m2'}),
                    dict(classname='trigger_teleport', box=(64.0, 192.0, 160.0, 192.0, 320.0, 224.0),
                         keys={'target': 'closet_dst'}),
                ],
                point_ents=[
                    s_hi,
                    {'classname': 'info_teleport_destination', 'origin': '768 256 24', 'targetname': 'closet_dst'},
                ],
            )
            probs_trap = vprofile.profile(str(p_trap), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
            self.assertTrue(
                any('exit trigger_changelevel is unreachable' in pr for pr in probs_trap),
                probs_trap,
            )

            # 3) Shaft teleporter to gated room: trigger_once ABOVE teleporter fires & opens gate;
            #    trigger_once BELOW teleporter never fires before teleporting -> softlock
            split_and_gate = [
                (384.0, 0.0, 0.0, 416.0, 512.0, 640.0),  # seals shaft from destination room
                (704.0, 0.0, 0.0, 736.0, 192.0, 640.0),
                (704.0, 320.0, 0.0, 736.0, 512.0, 640.0),
                (704.0, 192.0, 128.0, 736.0, 320.0, 640.0),
            ]
            dst_gate = dict(classname='func_door', box=(704.0, 192.0, 0.0, 736.0, 320.0, 128.0),
                            keys={'targetname': 'dst_gate', 'wait': '-1', 'angle': '-1'})
            shaft_tele = dict(classname='trigger_teleport', box=(64.0, 192.0, 160.0, 192.0, 320.0, 224.0),
                              keys={'target': 'main_dst'})
            dst_ent = {'classname': 'info_teleport_destination', 'origin': '560 256 24', 'targetname': 'main_dst'}
            for tag, z0_, z1_, expect_ok in (('above', 280.0, 312.0, True), ('below', 48.0, 80.0, False)):
                p_ord = pathlib.Path(tmp) / f'shaft_tele_{tag}.bsp'
                _write_synthetic_sp_bsp(
                    p_ord, room=tall_room, world_boxes=split_and_gate,
                    submodels=[
                        dst_gate, ex, shaft_tele,
                        dict(classname='trigger_once', box=(64.0, 192.0, z0_, 192.0, 320.0, z1_),
                             keys={'target': 'dst_gate'}),
                    ],
                    point_ents=[s_hi, dst_ent],
                )
                probs_o = vprofile.profile(str(p_ord), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
                if expect_ok:
                    self.assertEqual(probs_o, [], tag)
                else:
                    self.assertTrue(
                        any('exit trigger_changelevel is unreachable' in pr for pr in probs_o),
                        (tag, probs_o),
                    )

    def test_vprofile_sp_gravity_scaled_jump_height_ceiling_clip_and_gap_reach(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1) 256u high tier: fails at g=800, passes at gravity=100 & e1m8.bsp auto-gravity;
            #    arena mode on e1m8.bsp stays at g=800 (does not reach z=256).
            p_def = pathlib.Path(tmp) / 'tier256.bsp'
            p_e1m8 = pathlib.Path(tmp) / 'e1m8.bsp'
            room_t = (0.0, 0.0, 0.0, 768.0, 384.0, 512.0)
            ledge_256 = [(384.0, 0.0, 0.0, 768.0, 384.0, 256.0)]
            ex_256 = dict(classname='trigger_changelevel', box=(576.0, 128.0, 256.0, 704.0, 256.0, 384.0),
                          keys={'map': 'e1m2'})
            st_lo = {'classname': 'info_player_start', 'origin': '128 192 24'}
            dm_lo = {'classname': 'info_player_deathmatch', 'origin': '128 192 24'}
            for p_ in (p_def, p_e1m8):
                _write_synthetic_sp_bsp(p_, room=room_t, world_boxes=ledge_256,
                                        submodels=[ex_256], point_ents=[st_lo, dm_lo])
            probs_800 = vprofile.profile(str(p_def), mode='sp', map_json=False, gravity=800, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs_800), probs_800)
            self.assertEqual(vprofile.profile(str(p_def), mode='sp', map_json=False, gravity=100, check_only=True)['_check']['sp_problems'], [])
            res_e1m8 = vprofile.profile(str(p_e1m8), mode='sp', map_json=False, check_only=True)
            self.assertEqual(res_e1m8['_check']['sp_gravity'], 100.0)
            self.assertEqual(res_e1m8['_check']['sp_problems'], [])
            # Non-SP arena mode ignores e1m8 low gravity
            res_arena = vprofile.profile(str(p_e1m8), mode='arena', map_json=False, check_only=True)
            self.assertEqual(res_arena['height_full'], 0)

            # 400u tier (> ~363u peak at g=100) still unreachable at gravity=100
            p_400 = pathlib.Path(tmp) / 'tier400.bsp'
            _write_synthetic_sp_bsp(
                p_400, room=(0.0, 0.0, 0.0, 768.0, 384.0, 640.0),
                world_boxes=[(384.0, 0.0, 0.0, 768.0, 384.0, 400.0)],
                submodels=[dict(classname='trigger_changelevel', box=(576.0, 128.0, 400.0, 704.0, 256.0, 528.0),
                                keys={'map': 'e1m2'})],
                point_ents=[st_lo],
            )
            probs_400 = vprofile.profile(str(p_400), mode='sp', map_json=False, gravity=100, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs_400), probs_400)

            # 2) Ceiling-clipped vertical climb: solid slab at z=160..192 blocks 256u climb at g=100
            p_cblk = pathlib.Path(tmp) / 'tier256_cblk.bsp'
            _write_synthetic_sp_bsp(
                p_cblk, room=room_t,
                world_boxes=ledge_256 + [(0.0, 0.0, 160.0, 384.0, 384.0, 192.0)],
                submodels=[ex_256], point_ents=[st_lo],
            )
            probs_cblk = vprofile.profile(str(p_cblk), mode='sp', map_json=False, gravity=100, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs_cblk), probs_cblk)

            # 3) Horizontal gap reach & low-ceiling air-time clipping + high-gravity tightening
            def _write_gap_bsp(path_, gap_w, ceil_z):
                gx1 = 256.0 + gap_w
                _write_synthetic_sp_bsp(
                    path_, room=(0.0, 0.0, 0.0, gx1 + 256.0, 384.0, float(ceil_z)),
                    world_boxes=[
                        (0.0, 0.0, 0.0, 256.0, 384.0, 128.0),
                        (gx1, 0.0, 0.0, gx1 + 256.0, 384.0, 128.0),
                    ],
                    lava_boxes=[(256.0, 0.0, 0.0, gx1, 384.0, 64.0)],
                    submodels=[dict(classname='trigger_changelevel',
                                    box=(gx1 + 96.0, 128.0, 128.0, gx1 + 192.0, 256.0, min(float(ceil_z), 256.0)),
                                    keys={'map': 'e1m2'})],
                    point_ents=[{'classname': 'info_player_start', 'origin': '128 192 152'}],
                )

            p_gap_tall = pathlib.Path(tmp) / 'gap320_tall.bsp'
            _write_gap_bsp(p_gap_tall, 320.0, 512.0)
            self.assertTrue(any('exit trigger_changelevel is unreachable' in pr
                                for pr in vprofile.profile(str(p_gap_tall), mode='sp', map_json=False, gravity=800, check_only=True)['_check']['sp_problems']))
            self.assertEqual(vprofile.profile(str(p_gap_tall), mode='sp', map_json=False, gravity=100, check_only=True)['_check']['sp_problems'], [])

            # Low ceiling (128u above deck -> h_ceil=72u, max reach ~281u < 320u) clips air time -> fails at g=100
            p_gap_low = pathlib.Path(tmp) / 'gap320_low.bsp'
            _write_gap_bsp(p_gap_low, 320.0, 256.0)
            probs_glow = vprofile.profile(str(p_gap_low), mode='sp', map_json=False, gravity=100, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs_glow), probs_glow)

            # High gravity (g=1600): 96u chasm passes at g=800 (<=128u) but fails at g=1600 (<=64u)
            p_gap_96 = pathlib.Path(tmp) / 'gap96.bsp'
            _write_gap_bsp(p_gap_96, 96.0, 384.0)
            self.assertEqual(vprofile.profile(str(p_gap_96), mode='sp', map_json=False, gravity=800, check_only=True)['_check']['sp_problems'], [])
            probs_g1600 = vprofile.profile(str(p_gap_96), mode='sp', map_json=False, gravity=1600, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs_g1600), probs_g1600)

            # 4) Gravity-scaled jumpable wall button & mid-air trigger (with ceiling guard)
            gate_wall = [
                (384.0, 0.0, 0.0, 416.0, 128.0, 384.0),
                (384.0, 256.0, 0.0, 416.0, 384.0, 384.0),
                (384.0, 128.0, 128.0, 416.0, 256.0, 384.0),
            ]
            gate_dr = dict(classname='func_door', box=(384.0, 128.0, 0.0, 416.0, 256.0, 128.0),
                           keys={'targetname': 'g1', 'wait': '-1', 'angle': '-1'})
            ex_g = dict(classname='trigger_changelevel', box=(576.0, 128.0, 0.0, 704.0, 256.0, 128.0),
                        keys={'map': 'e1m2'})
            hi_btn = dict(classname='func_button', box=(160.0, 368.0, 200.0, 224.0, 384.0, 232.0),
                          keys={'target': 'g1', 'angle': '90'})
            p_hbtn = pathlib.Path(tmp) / 'high_btn.bsp'
            _write_synthetic_sp_bsp(p_hbtn, room=(0.0, 0.0, 0.0, 768.0, 384.0, 384.0),
                                    world_boxes=gate_wall, submodels=[gate_dr, ex_g, hi_btn], point_ents=[st_lo])
            self.assertTrue(any('exit trigger_changelevel is unreachable' in pr
                                for pr in vprofile.profile(str(p_hbtn), mode='sp', map_json=False, gravity=800, check_only=True)['_check']['sp_problems']))
            self.assertEqual(vprofile.profile(str(p_hbtn), mode='sp', map_json=False, gravity=100, check_only=True)['_check']['sp_problems'], [])

            p_hbtn_blk = pathlib.Path(tmp) / 'high_btn_blk.bsp'
            _write_synthetic_sp_bsp(p_hbtn_blk, room=(0.0, 0.0, 0.0, 768.0, 384.0, 384.0),
                                    world_boxes=gate_wall + [(0.0, 0.0, 128.0, 384.0, 384.0, 160.0)],
                                    submodels=[gate_dr, ex_g, hi_btn], point_ents=[st_lo])
            self.assertTrue(any('exit trigger_changelevel is unreachable' in pr
                                for pr in vprofile.profile(str(p_hbtn_blk), mode='sp', map_json=False, gravity=100, check_only=True)['_check']['sp_problems']))

            hi_trig = dict(classname='trigger_once', box=(160.0, 160.0, 200.0, 224.0, 224.0, 232.0),
                           keys={'target': 'g1'})
            p_htrig = pathlib.Path(tmp) / 'high_trig.bsp'
            _write_synthetic_sp_bsp(p_htrig, room=(0.0, 0.0, 0.0, 768.0, 384.0, 384.0),
                                    world_boxes=gate_wall, submodels=[gate_dr, ex_g, hi_trig], point_ents=[st_lo])
            self.assertTrue(any('exit trigger_changelevel is unreachable' in pr
                                for pr in vprofile.profile(str(p_htrig), mode='sp', map_json=False, gravity=800, check_only=True)['_check']['sp_problems']))
            self.assertEqual(vprofile.profile(str(p_htrig), mode='sp', map_json=False, gravity=100, check_only=True)['_check']['sp_problems'], [])

    def test_vprofile_sp_low_gravity_overhang_does_not_lower_takeoff_arc(self):
        # Two z=128 decks across a lava pit with a low ceiling (16u hull headroom, z=200) over the far
        # deck overhanging the pit by `ov`, and the exit tucked around a corner wall so only gap edges
        # can reach it. Downstream overhangs must not retroactively lower takeoff h_ceil_min.
        def _write_overhang_bsp(path, gap_w, ov):
            gx1 = 256.0 + gap_w
            boxes = [
                (0.0, 0.0, 0.0, 256.0, 384.0, 128.0),
                (gx1, 0.0, 0.0, gx1 + 256.0, 384.0, 128.0),
                (gx1 + 64.0, 0.0, 128.0, gx1 + 80.0, 256.0, 512.0),
            ]
            if ov is not None:
                boxes.append((gx1 - ov, 0.0, 200.0, gx1 + 256.0, 384.0, 512.0))
            _write_synthetic_sp_bsp(
                path,
                room=(0.0, 0.0, 0.0, gx1 + 256.0, 384.0, 512.0),
                world_boxes=boxes,
                lava_boxes=[(256.0, 0.0, 0.0, gx1, 384.0, 64.0)],
                submodels=[dict(classname='trigger_changelevel',
                                box=(gx1 + 96.0, 16.0, 128.0, gx1 + 192.0, 112.0, 200.0),
                                keys={'map': 'e1m2'})],
                point_ents=[{'classname': 'info_player_start', 'origin': '128 192 152'}],
            )

        with tempfile.TemporaryDirectory() as tmp:
            # Downstream overhangs (past takeoff hull reach) block the rising low-gravity jump arc
            for tag, gap_w, ov in (('w128_ov32', 128.0, 32.0), ('w128_ov64', 128.0, 64.0), ('w96_ov32', 96.0, 32.0)):
                p_bad = pathlib.Path(tmp) / f'{tag}.bsp'
                _write_overhang_bsp(p_bad, gap_w, ov)
                probs = vprofile.profile(str(p_bad), mode='sp', map_json=False, gravity=100, check_only=True)['_check']['sp_problems']
                self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs), (tag, probs))

            # Overhang reaching the first column past takeoff (W=96, ov=64) legitimately clips takeoff at g=100
            p_ok_clip = pathlib.Path(tmp) / 'w96_ov64.bsp'
            _write_overhang_bsp(p_ok_clip, 96.0, 64.0)
            self.assertEqual(vprofile.profile(str(p_ok_clip), mode='sp', map_json=False, gravity=100, check_only=True)['_check']['sp_problems'], [])
            probs_800 = vprofile.profile(str(p_ok_clip), mode='sp', map_json=False, gravity=800, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs_800), probs_800)

            # Open sky (no low overhang) passes cleanly across W=128 at g=100
            p_open = pathlib.Path(tmp) / 'w128_open.bsp'
            _write_overhang_bsp(p_open, 128.0, None)
            self.assertEqual(vprofile.profile(str(p_open), mode='sp', map_json=False, gravity=100, check_only=True)['_check']['sp_problems'], [])

    def test_vprofile_sp_low_gravity_open_pit_exit_uses_parabolic_arc(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1) Plain-view exit in low corridor (16u spare) across lava pit with downstream overhang
            #    or mid-pit hanging beam must NOT pass via flat-line open-pit trace at g=100.
            for tag, gap_w, ov, beam in (
                ('plain_w128_ov32', 128.0, 32.0, False),
                ('plain_w96_ov32', 96.0, 32.0, False),
                ('plain_w128_beam', 128.0, None, True),
            ):
                gx1 = 256.0 + gap_w
                boxes = [
                    (0.0, 0.0, 0.0, 256.0, 384.0, 128.0),
                    (gx1, 0.0, 0.0, gx1 + 256.0, 384.0, 128.0),
                ]
                if beam:
                    mid = 256.0 + gap_w / 2.0
                    boxes.append((mid - 16.0, 0.0, 200.0, mid + 16.0, 384.0, 512.0))
                else:
                    boxes.append((gx1 - ov, 0.0, 200.0, gx1 + 256.0, 384.0, 512.0))
                p_bad = pathlib.Path(tmp) / f'{tag}.bsp'
                _write_synthetic_sp_bsp(
                    p_bad,
                    room=(0.0, 0.0, 0.0, gx1 + 256.0, 384.0, 512.0),
                    world_boxes=boxes,
                    lava_boxes=[(256.0, 0.0, 0.0, gx1, 384.0, 64.0)],
                    submodels=[dict(classname='trigger_changelevel',
                                    box=(gx1 + 96.0, 128.0, 128.0, gx1 + 192.0, 256.0, 200.0),
                                    keys={'map': 'e1m2'})],
                    point_ents=[{'classname': 'info_player_start', 'origin': '128 192 152'}],
                )
                probs = vprofile.profile(str(p_bad), mode='sp', map_json=False, gravity=100, check_only=True)['_check']['sp_problems']
                self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs), (tag, probs))

            # 2) Genuine suspended open-pit exit over lava: unreachable at g=800, reachable at g=100,
            #    and rejected when a hanging beam blocks the parabolic jump arc.
            pit_ex = dict(classname='trigger_changelevel', box=(480.0, 128.0, 128.0, 560.0, 256.0, 200.0),
                          keys={'map': 'e1m2'})
            p_open = pathlib.Path(tmp) / 'open_pit_exit.bsp'
            _write_synthetic_sp_bsp(
                p_open,
                room=(0.0, 0.0, 0.0, 640.0, 384.0, 512.0),
                world_boxes=[(0.0, 0.0, 0.0, 256.0, 384.0, 128.0)],
                lava_boxes=[(256.0, 0.0, 0.0, 640.0, 384.0, 64.0)],
                submodels=[pit_ex],
                point_ents=[{'classname': 'info_player_start', 'origin': '128 192 152'}],
            )
            probs_800 = vprofile.profile(str(p_open), mode='sp', map_json=False, gravity=800, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs_800), probs_800)
            self.assertEqual(vprofile.profile(str(p_open), mode='sp', map_json=False, gravity=100, check_only=True)['_check']['sp_problems'], [])

            p_beam = pathlib.Path(tmp) / 'open_pit_exit_beam.bsp'
            _write_synthetic_sp_bsp(
                p_beam,
                room=(0.0, 0.0, 0.0, 640.0, 384.0, 512.0),
                world_boxes=[(0.0, 0.0, 0.0, 256.0, 384.0, 128.0), (352.0, 0.0, 200.0, 384.0, 384.0, 512.0)],
                lava_boxes=[(256.0, 0.0, 0.0, 640.0, 384.0, 64.0)],
                submodels=[pit_ex],
                point_ents=[{'classname': 'info_player_start', 'origin': '128 192 152'}],
            )
            probs_bm = vprofile.profile(str(p_beam), mode='sp', map_json=False, gravity=100, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs_bm), probs_bm)

            # 3) Strictly lower suspended exit under a low overhang remains reachable via walk-off drop
            p_walkoff = pathlib.Path(tmp) / 'open_pit_walkoff.bsp'
            _write_synthetic_sp_bsp(
                p_walkoff,
                room=(0.0, 0.0, 0.0, 512.0, 384.0, 512.0),
                world_boxes=[(0.0, 0.0, 0.0, 256.0, 384.0, 128.0), (288.0, 0.0, 200.0, 512.0, 384.0, 512.0)],
                lava_boxes=[(256.0, 0.0, 0.0, 512.0, 384.0, 32.0)],
                submodels=[dict(classname='trigger_changelevel',
                                box=(320.0, 128.0, 32.0, 384.0, 256.0, 96.0),
                                keys={'map': 'e1m2'})],
                point_ents=[{'classname': 'info_player_start', 'origin': '128 192 152'}],
            )
            self.assertEqual(vprofile.profile(str(p_walkoff), mode='sp', map_json=False, gravity=100, check_only=True)['_check']['sp_problems'], [])

    def test_vprofile_sp_elevated_teleporter_destinations_floor_and_shaft(self):
        room_two = (0.0, 0.0, 0.0, 960.0, 384.0, 512.0)
        split_wall = [(384.0, 0.0, 0.0, 416.0, 384.0, 512.0)]
        ex_r2 = dict(classname='trigger_changelevel', box=(768.0, 128.0, 0.0, 896.0, 256.0, 128.0),
                     keys={'map': 'e1m2'})
        dst_elev = {'classname': 'info_teleport_destination', 'origin': '560 192 224', 'targetname': 'tdst'}

        with tempfile.TemporaryDirectory() as tmp:
            # 1) Floor teleporter -> elevated info_teleport_destination (224u above deck, +27u QuakeC offset)
            p_fe = pathlib.Path(tmp) / 'floor_elev_tele.bsp'
            _write_synthetic_sp_bsp(
                p_fe, room=room_two, world_boxes=split_wall,
                submodels=[
                    ex_r2,
                    dict(classname='trigger_teleport', box=(224.0, 128.0, 0.0, 320.0, 256.0, 96.0),
                         keys={'target': 'tdst'}),
                ],
                point_ents=[{'classname': 'info_player_start', 'origin': '128 192 24'}, dst_elev],
            )
            self.assertEqual(vprofile.profile(str(p_fe), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [])

            # 2) Shaft teleporter -> elevated info_teleport_destination (224u above deck)
            p_se = pathlib.Path(tmp) / 'shaft_elev_tele.bsp'
            _write_synthetic_sp_bsp(
                p_se, room=room_two, world_boxes=split_wall,
                submodels=[
                    ex_r2,
                    dict(classname='trigger_teleport', box=(64.0, 128.0, 160.0, 192.0, 256.0, 224.0),
                         keys={'target': 'tdst'}),
                ],
                point_ents=[{'classname': 'info_player_start', 'origin': '128 192 400'}, dst_elev],
            )
            self.assertEqual(vprofile.profile(str(p_se), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [])

            # 3) Mid-air trigger_once in elevated teleporter destination's drop shaft opens exit gate
            r2_gate_walls = split_wall + [
                (672.0, 0.0, 0.0, 704.0, 128.0, 512.0),
                (672.0, 256.0, 0.0, 704.0, 384.0, 512.0),
                (672.0, 128.0, 128.0, 704.0, 256.0, 512.0),
            ]
            r2_gate = dict(classname='func_door', box=(672.0, 128.0, 0.0, 704.0, 256.0, 128.0),
                           keys={'targetname': 'ex_gate', 'wait': '-1', 'angle': '-1'})
            p_dtrig = pathlib.Path(tmp) / 'dest_shaft_trig.bsp'
            _write_synthetic_sp_bsp(
                p_dtrig, room=room_two, world_boxes=r2_gate_walls,
                submodels=[
                    r2_gate, ex_r2,
                    dict(classname='trigger_teleport', box=(224.0, 128.0, 0.0, 320.0, 256.0, 96.0),
                         keys={'target': 'tdst'}),
                    dict(classname='trigger_once', box=(496.0, 128.0, 112.0, 624.0, 256.0, 144.0),
                         keys={'target': 'ex_gate'}),
                ],
                point_ents=[{'classname': 'info_player_start', 'origin': '128 192 24'}, dst_elev],
            )
            self.assertEqual(vprofile.profile(str(p_dtrig), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [])

            # 4) Chained shaft teleporter in Dest 1's drop shaft: trigger ABOVE fires, trigger BELOW truncated
            room_three = (0.0, 0.0, 0.0, 1344.0, 384.0, 512.0)
            three_walls = [
                (384.0, 0.0, 0.0, 416.0, 384.0, 512.0),
                (672.0, 0.0, 0.0, 704.0, 384.0, 512.0),
                (992.0, 0.0, 0.0, 1024.0, 128.0, 512.0),
                (992.0, 256.0, 0.0, 1024.0, 384.0, 512.0),
                (992.0, 128.0, 128.0, 1024.0, 256.0, 512.0),
            ]
            c_gate = dict(classname='func_door', box=(992.0, 128.0, 0.0, 1024.0, 256.0, 128.0),
                          keys={'targetname': 'c_gate', 'wait': '-1', 'angle': '-1'})
            ex_r3 = dict(classname='trigger_changelevel', box=(1152.0, 128.0, 0.0, 1280.0, 256.0, 128.0),
                         keys={'map': 'e1m2'})
            for tag, tz0, tz1, expect_ok in (('above', 224.0, 256.0, True), ('below', 32.0, 64.0, False)):
                p_ch = pathlib.Path(tmp) / f'chained_tele_{tag}.bsp'
                _write_synthetic_sp_bsp(
                    p_ch, room=room_three, world_boxes=three_walls,
                    submodels=[
                        c_gate, ex_r3,
                        dict(classname='trigger_teleport', box=(224.0, 128.0, 0.0, 320.0, 256.0, 96.0),
                             keys={'target': 'tdst1'}),
                        dict(classname='trigger_teleport', box=(480.0, 128.0, 128.0, 624.0, 256.0, 176.0),
                             keys={'target': 'tdst2'}),
                        dict(classname='trigger_once', box=(480.0, 128.0, tz0, 624.0, 256.0, tz1),
                             keys={'target': 'c_gate'}),
                    ],
                    point_ents=[
                        {'classname': 'info_player_start', 'origin': '128 192 24'},
                        {'classname': 'info_teleport_destination', 'origin': '560 192 320', 'targetname': 'tdst1'},
                        {'classname': 'info_teleport_destination', 'origin': '832 192 24', 'targetname': 'tdst2'},
                    ],
                )
                probs_ch = vprofile.profile(str(p_ch), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
                if expect_ok:
                    self.assertEqual(probs_ch, [], tag)
                else:
                    self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs_ch), (tag, probs_ch))

            # 5) Negative controls: clipped in solid, drops into lava, slab non-tunneling; positive: water landing
            p_clip = pathlib.Path(tmp) / 'elev_tele_clipped.bsp'
            _write_synthetic_sp_bsp(
                p_clip, room=room_two, world_boxes=split_wall,
                submodels=[
                    ex_r2,
                    dict(classname='trigger_teleport', box=(224.0, 128.0, 0.0, 320.0, 256.0, 96.0),
                         keys={'target': 'tdst'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '128 192 24'},
                    {'classname': 'info_teleport_destination', 'origin': '400 192 224', 'targetname': 'tdst'},
                ],
            )
            probs_clip = vprofile.profile(str(p_clip), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs_clip), probs_clip)
            self.assertTrue(any('trigger_teleport' in pr and 'clipped inside solid/void' in pr for pr in probs_clip), probs_clip)

            p_lava = pathlib.Path(tmp) / 'elev_tele_lava.bsp'
            _write_synthetic_sp_bsp(
                p_lava, room=room_two, world_boxes=split_wall,
                lava_boxes=[(448.0, 0.0, 0.0, 672.0, 384.0, 64.0)],
                submodels=[
                    ex_r2,
                    dict(classname='trigger_teleport', box=(224.0, 128.0, 0.0, 320.0, 256.0, 96.0),
                         keys={'target': 'tdst'}),
                ],
                point_ents=[{'classname': 'info_player_start', 'origin': '128 192 24'}, dst_elev],
            )
            res_lava = vprofile.profile(str(p_lava), mode='sp', map_json=False, check_only=True)['_check']
            probs_lava = res_lava['sp_problems']
            notes_lava = res_lava['sp_notes']
            self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs_lava), probs_lava)
            self.assertFalse(any('trigger_teleport' in pr for pr in probs_lava), probs_lava)
            self.assertTrue(any('trigger_teleport' in nt and 'lava/slime' in nt for nt in notes_lava), notes_lava)

            # Deliberate side death-teleporter trap (exit reachable in start room, reachable side
            # teleporter drops into lava): passes --check with 0 SP problems and emits an SP note
            p_death_trap = pathlib.Path(tmp) / 'side_death_tele_lava.bsp'
            _write_synthetic_sp_bsp(
                p_death_trap, room=room_two, world_boxes=split_wall,
                lava_boxes=[(448.0, 0.0, 0.0, 672.0, 384.0, 64.0)],
                submodels=[
                    dict(classname='trigger_changelevel', box=(288.0, 192.0, 0.0, 352.0, 320.0, 128.0),
                         keys={'map': 'e1m2'}),
                    dict(classname='trigger_teleport', box=(192.0, 64.0, 0.0, 256.0, 128.0, 96.0),
                         keys={'target': 'tdst'}),
                ],
                point_ents=[{'classname': 'info_player_start', 'origin': '96 256 24'}, dst_elev],
            )
            res_trap = vprofile.profile(str(p_death_trap), mode='sp', map_json=False, check_only=True)['_check']
            self.assertEqual(res_trap['sp_problems'], [])
            self.assertTrue(any('trigger_teleport' in nt and 'lava/slime' in nt for nt in res_trap['sp_notes']), res_trap['sp_notes'])

            # Side teleporter clipped inside solid still fails --check (softlocks the player) even when exit is reachable
            p_side_clip = pathlib.Path(tmp) / 'side_tele_clipped.bsp'
            _write_synthetic_sp_bsp(
                p_side_clip, room=room_two, world_boxes=split_wall,
                submodels=[
                    dict(classname='trigger_changelevel', box=(288.0, 192.0, 0.0, 352.0, 320.0, 128.0),
                         keys={'map': 'e1m2'}),
                    dict(classname='trigger_teleport', box=(192.0, 64.0, 0.0, 256.0, 128.0, 96.0),
                         keys={'target': 'tdst'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 256 24'},
                    {'classname': 'info_teleport_destination', 'origin': '400 192 224', 'targetname': 'tdst'},
                ],
            )
            probs_sclip = vprofile.profile(str(p_side_clip), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('trigger_teleport' in pr and 'clipped inside solid/void' in pr for pr in probs_sclip), probs_sclip)

            # Sealed unreachable monster-closet teleporter targeting lava must NOT flag as an SP problem or note
            p_mcloset = pathlib.Path(tmp) / 'monster_closet_lava_tele.bsp'
            _write_synthetic_sp_bsp(
                p_mcloset, room=room_two, world_boxes=split_wall,
                lava_boxes=[(160.0, 0.0, 0.0, 256.0, 128.0, 48.0)],
                submodels=[
                    dict(classname='trigger_changelevel', box=(288.0, 192.0, 0.0, 352.0, 320.0, 128.0),
                         keys={'map': 'e1m2'}),
                    dict(classname='trigger_teleport', box=(512.0, 128.0, 0.0, 640.0, 256.0, 96.0),
                         keys={'target': 'mdst'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 256 24'},
                    {'classname': 'info_teleport_destination', 'origin': '208 64 200', 'targetname': 'mdst'},
                ],
            )
            res_mcloset = vprofile.profile(str(p_mcloset), mode='sp', map_json=False, check_only=True)['_check']
            self.assertEqual(res_mcloset['sp_problems'], [])
            self.assertEqual(res_mcloset['sp_notes'], [])

            # Slab non-tunneling: solid slab at z=128..160 seals upper pocket from lower z=0 exit room
            p_slab = pathlib.Path(tmp) / 'elev_tele_slab.bsp'
            _write_synthetic_sp_bsp(
                p_slab, room=room_two,
                world_boxes=split_wall + [(416.0, 0.0, 128.0, 960.0, 384.0, 160.0)],
                submodels=[
                    ex_r2,
                    dict(classname='trigger_teleport', box=(224.0, 128.0, 0.0, 320.0, 256.0, 96.0),
                         keys={'target': 'tdst'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '128 192 24'},
                    {'classname': 'info_teleport_destination', 'origin': '560 192 320', 'targetname': 'tdst'},
                ],
            )
            self.assertTrue(any('exit trigger_changelevel is unreachable' in pr
                                for pr in vprofile.profile(str(p_slab), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']))

            # Water landing: elevated destination drops into water and swims out to exit
            p_wat = pathlib.Path(tmp) / 'elev_tele_water.bsp'
            _write_synthetic_sp_bsp(
                p_wat, room=room_two, world_boxes=split_wall,
                water_boxes=[(448.0, 0.0, 0.0, 672.0, 384.0, 64.0)],
                submodels=[
                    ex_r2,
                    dict(classname='trigger_teleport', box=(224.0, 128.0, 0.0, 320.0, 256.0, 96.0),
                         keys={'target': 'tdst'}),
                ],
                point_ents=[{'classname': 'info_player_start', 'origin': '128 192 24'}, dst_elev],
            )
            self.assertEqual(vprofile.profile(str(p_wat), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [])

    def test_vprofile_sp_trigger_hurt_spawns_and_teleporter_drops(self):
        room = (0.0, 0.0, 0.0, 512.0, 256.0, 384.0)
        ex = dict(classname='trigger_changelevel', box=(416.0, 64.0, 0.0, 480.0, 192.0, 128.0), keys={'map': 'e1m2'})
        with tempfile.TemporaryDirectory() as tmp:
            # 1) Standing info_player_start inside lethal trigger_hurt (dmg=500 and boundary dmg=100) rejected
            for dmg_val in ('500', '100'):
                p_st = pathlib.Path(tmp) / f'stand_hurt_{dmg_val}.bsp'
                _write_synthetic_sp_bsp(
                    p_st, room=room,
                    submodels=[
                        ex,
                        dict(classname='trigger_hurt', box=(32.0, 64.0, 0.0, 160.0, 192.0, 64.0), keys={'dmg': dmg_val}),
                    ],
                    point_ents=[{'classname': 'info_player_start', 'origin': '96 128 24'}],
                )
                chk_st = vprofile.profile(str(p_st), mode='sp', map_json=False, check_only=True)['_check']
                self.assertTrue(
                    any('lethal trigger_hurt' in pr and f'dmg={dmg_val}' in pr for pr in chk_st['sp_problems']),
                    chk_st['sp_problems'],
                )

            # 2) info_player_coop and info_player_start2 inside lethal trigger_hurt rejected
            p_cs2 = pathlib.Path(tmp) / 'coop_s2_hurt.bsp'
            _write_synthetic_sp_bsp(
                p_cs2, room=room,
                submodels=[
                    ex,
                    dict(classname='trigger_hurt', box=(192.0, 32.0, 0.0, 320.0, 224.0, 64.0), keys={'dmg': '500'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 128 24'},
                    {'classname': 'info_player_coop', 'origin': '256 96 24'},
                    {'classname': 'info_player_start2', 'origin': '256 160 24'},
                ],
            )
            chk_cs2 = vprofile.profile(str(p_cs2), mode='sp', map_json=False, check_only=True)['_check']
            self.assertTrue(any('info_player_coop #0' in pr and 'lethal trigger_hurt' in pr for pr in chk_cs2['sp_problems']), chk_cs2['sp_problems'])
            self.assertTrue(any('info_player_start2 #0' in pr and 'lethal trigger_hurt' in pr for pr in chk_cs2['sp_problems']), chk_cs2['sp_problems'])

            # 3) Elevated info_player_start dropping into pit-bottom or through mid-air lethal trigger_hurt rejected
            for tag, hz0, hz1 in (('bottom', 0.0, 48.0), ('midair', 96.0, 128.0)):
                p_dr = pathlib.Path(tmp) / f'drop_hurt_{tag}.bsp'
                _write_synthetic_sp_bsp(
                    p_dr, room=room,
                    submodels=[
                        ex,
                        dict(classname='trigger_hurt', box=(32.0, 64.0, hz0, 160.0, 192.0, hz1), keys={'dmg': '500'}),
                    ],
                    point_ents=[{'classname': 'info_player_start', 'origin': '96 128 280'}],
                )
                chk_dr = vprofile.profile(str(p_dr), mode='sp', map_json=False, check_only=True)['_check']
                self.assertTrue(any('lethal trigger_hurt' in pr for pr in chk_dr['sp_problems']), chk_dr['sp_problems'])

            # 4) Floor & elevated teleporter into lethal trigger_hurt: blocking fails exit + note;
            #    deliberate side death-teleporter is a note with 0 SP problems; sealed closet is silent.
            room_two = (0.0, 0.0, 0.0, 960.0, 384.0, 512.0)
            split_wall = [(384.0, 0.0, 0.0, 416.0, 384.0, 512.0)]
            ex_r2 = dict(classname='trigger_changelevel', box=(768.0, 128.0, 0.0, 896.0, 256.0, 128.0), keys={'map': 'e1m2'})
            for dest_z in (224, 24):
                p_tb = pathlib.Path(tmp) / f'tele_hurt_block_{dest_z}.bsp'
                _write_synthetic_sp_bsp(
                    p_tb, room=room_two, world_boxes=split_wall,
                    submodels=[
                        ex_r2,
                        dict(classname='trigger_hurt', box=(480.0, 128.0, 0.0, 640.0, 256.0, 64.0), keys={'dmg': '500'}),
                        dict(classname='trigger_teleport', box=(224.0, 128.0, 0.0, 320.0, 256.0, 96.0), keys={'target': 'tdst'}),
                    ],
                    point_ents=[
                        {'classname': 'info_player_start', 'origin': '128 192 24'},
                        {'classname': 'info_teleport_destination', 'origin': f'560 192 {dest_z}', 'targetname': 'tdst'},
                    ],
                )
                chk_tb = vprofile.profile(str(p_tb), mode='sp', map_json=False, check_only=True)['_check']
                self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in chk_tb['sp_problems']), chk_tb['sp_problems'])
                self.assertTrue(any('trigger_teleport' in n and 'lethal trigger_hurt' in n for n in chk_tb['sp_notes']), chk_tb['sp_notes'])

            p_ts = pathlib.Path(tmp) / 'tele_hurt_side.bsp'
            _write_synthetic_sp_bsp(
                p_ts, room=room_two, world_boxes=split_wall,
                submodels=[
                    dict(classname='trigger_changelevel', box=(256.0, 256.0, 0.0, 352.0, 352.0, 128.0), keys={'map': 'e1m2'}),
                    dict(classname='trigger_hurt', box=(480.0, 128.0, 0.0, 640.0, 256.0, 64.0), keys={'dmg': '500'}),
                    dict(classname='trigger_teleport', box=(224.0, 64.0, 0.0, 320.0, 160.0, 96.0), keys={'target': 'tdst'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '128 192 24'},
                    {'classname': 'info_teleport_destination', 'origin': '560 192 224', 'targetname': 'tdst'},
                ],
            )
            chk_ts = vprofile.profile(str(p_ts), mode='sp', map_json=False, check_only=True)['_check']
            self.assertEqual(chk_ts['sp_problems'], [])
            self.assertTrue(any('trigger_teleport' in n and 'lethal trigger_hurt' in n for n in chk_ts['sp_notes']), chk_ts['sp_notes'])

            # Sealed monster-closet teleporter into lethal trigger_hurt stays completely silent
            p_cl = pathlib.Path(tmp) / 'tele_hurt_closet.bsp'
            _write_synthetic_sp_bsp(
                p_cl, room=room_two, world_boxes=split_wall,
                submodels=[
                    dict(classname='trigger_changelevel', box=(256.0, 256.0, 0.0, 352.0, 352.0, 128.0), keys={'map': 'e1m2'}),
                    dict(classname='trigger_hurt', box=(704.0, 128.0, 0.0, 864.0, 256.0, 64.0), keys={'dmg': '500'}),
                    dict(classname='trigger_teleport', box=(480.0, 128.0, 0.0, 576.0, 256.0, 96.0), keys={'target': 'tdst'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '128 192 24'},
                    {'classname': 'info_teleport_destination', 'origin': '768 192 224', 'targetname': 'tdst'},
                ],
            )
            chk_cl = vprofile.profile(str(p_cl), mode='sp', map_json=False, check_only=True)['_check']
            self.assertEqual(chk_cl['sp_problems'], [])
            self.assertEqual(chk_cl['sp_notes'], [])

            # 5) Two valid spawns resolving to the same floor cell preserve spawns==2 (no deduplication),
            #    while a spawn rejected by lethal trigger_hurt is excluded from res['spawns'].
            p_spn = pathlib.Path(tmp) / 'spawn_count_parity.bsp'
            _write_synthetic_sp_bsp(
                p_spn, room=room,
                submodels=[
                    ex,
                    dict(classname='trigger_hurt', box=(192.0, 32.0, 0.0, 320.0, 224.0, 64.0), keys={'dmg': '500'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 128 24'},
                    {'classname': 'info_player_coop', 'origin': '96 128 88'},
                    {'classname': 'info_player_coop', 'origin': '256 128 24'},
                ],
            )
            res_spn = vprofile.profile(str(p_spn), mode='sp', map_json=False, check_only=True)
            self.assertEqual(res_spn['spawns'], 2)
            self.assertTrue(any('info_player_coop #1' in pr and 'lethal trigger_hurt' in pr
                                for pr in res_spn['_check']['sp_problems']), res_spn['_check']['sp_problems'])

    def test_vprofile_sp_trigger_hurt_progression_killtarget_skills_and_nonlethal(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1) Safe 64u jump over pit with lethal trigger_hurt at bottom -> 0 SP problems, 0 trapped
            p_jp = pathlib.Path(tmp) / 'jump_pit_hurt.bsp'
            _write_synthetic_sp_bsp(
                p_jp,
                room=(0.0, 0.0, -128.0, 640.0, 256.0, 192.0),
                world_boxes=[
                    (0.0, 0.0, -128.0, 256.0, 256.0, 0.0),
                    (320.0, 0.0, -128.0, 640.0, 256.0, 0.0),
                ],
                submodels=[
                    dict(classname='trigger_hurt', box=(256.0, 0.0, -128.0, 320.0, 256.0, -16.0), keys={'dmg': '500'}),
                    dict(classname='trigger_changelevel', box=(512.0, 64.0, 0.0, 576.0, 192.0, 128.0), keys={'map': 'e1m2'}),
                ],
                point_ents=[{'classname': 'info_player_start', 'origin': '96 128 24'}],
            )
            chk_jp = vprofile.profile(str(p_jp), mode='sp', map_json=False, check_only=True)['_check']
            self.assertEqual(chk_jp['sp_problems'], [])
            self.assertEqual(chk_jp['trapped'], [])

            # 2) Wide unjumpable pit with lethal trigger_hurt -> exit unreachable (does not route through pit)
            p_bp = pathlib.Path(tmp) / 'wide_pit_hurt.bsp'
            _write_synthetic_sp_bsp(
                p_bp,
                room=(0.0, 0.0, -128.0, 768.0, 256.0, 192.0),
                world_boxes=[
                    (0.0, 0.0, -128.0, 256.0, 256.0, 0.0),
                    (448.0, 0.0, -128.0, 768.0, 256.0, 0.0),
                ],
                submodels=[
                    dict(classname='trigger_hurt', box=(256.0, 0.0, -128.0, 448.0, 256.0, -16.0), keys={'dmg': '500'}),
                    dict(classname='trigger_changelevel', box=(640.0, 64.0, 0.0, 704.0, 192.0, 128.0), keys={'map': 'e1m2'}),
                ],
                point_ents=[{'classname': 'info_player_start', 'origin': '96 128 24'}],
            )
            chk_bp = vprofile.profile(str(p_bp), mode='sp', map_json=False, check_only=True)['_check']
            self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in chk_bp['sp_problems']), chk_bp['sp_problems'])

            # 2b) Dry one-way pit whose only exit teleporter is blocked by lethal trigger_hurt -> caught as TRAP
            p_dp = pathlib.Path(tmp) / 'dry_pit_hurt_trap.bsp'
            _write_synthetic_sp_bsp(
                p_dp,
                room=(0.0, 0.0, -96.0, 640.0, 512.0, 192.0),
                world_boxes=[(0.0, 0.0, -96.0, 640.0, 256.0, 0.0)],
                submodels=[
                    dict(classname='trigger_hurt', box=(352.0, 256.0, -96.0, 416.0, 512.0, 192.0), keys={'dmg': '500'}),
                    dict(classname='trigger_teleport', box=(480.0, 320.0, -96.0, 576.0, 448.0, 0.0), keys={'target': 'back_up'}),
                    dict(classname='trigger_changelevel', box=(512.0, 64.0, 0.0, 576.0, 192.0, 128.0), keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 128 24'},
                    {'classname': 'info_teleport_destination', 'origin': '192 128 24', 'targetname': 'back_up'},
                ],
            )
            chk_dp = vprofile.profile(str(p_dp), mode='sp', map_json=False, check_only=True)['_check']
            self.assertEqual(chk_dp['sp_problems'], [])
            self.assertTrue(len(chk_dp['trapped']) >= 1, chk_dp)

            # 3) Lethal trigger_hurt disarmed via killtarget + shootable button LOS across lethal trigger_hurt
            p_kt = pathlib.Path(tmp) / 'hurt_killtarget_los.bsp'
            _write_synthetic_sp_bsp(
                p_kt,
                room=(0.0, 0.0, 0.0, 640.0, 256.0, 192.0),
                submodels=[
                    dict(classname='trigger_hurt', box=(256.0, 0.0, 0.0, 320.0, 256.0, 192.0),
                         keys={'dmg': '500', 'targetname': 'laser_wall'}),
                    dict(classname='func_button', box=(448.0, 240.0, 32.0, 480.0, 256.0, 64.0),
                         keys={'angle': '90', 'health': '1', 'killtarget': 'laser_wall'}),
                    dict(classname='trigger_changelevel', box=(512.0, 64.0, 0.0, 576.0, 192.0, 128.0), keys={'map': 'e1m2'}),
                ],
                point_ents=[{'classname': 'info_player_start', 'origin': '96 128 24'}],
            )
            chk_kt = vprofile.profile(str(p_kt), mode='sp', map_json=False, check_only=True)['_check']
            self.assertEqual(chk_kt['sp_problems'], [])

            # 4) One-way drop bypassing required shutoff button for lethal trigger_hurt -> softlock
            p_by = pathlib.Path(tmp) / 'hurt_drop_bypass.bsp'
            _write_synthetic_sp_bsp(
                p_by,
                room=(0.0, 0.0, 0.0, 640.0, 256.0, 288.0),
                world_boxes=[(0.0, 0.0, 0.0, 256.0, 256.0, 128.0)],
                submodels=[
                    dict(classname='func_button', box=(32.0, 240.0, 160.0, 64.0, 256.0, 192.0),
                         keys={'angle': '90', 'killtarget': 'laser_wall'}),
                    dict(classname='trigger_hurt', box=(384.0, 0.0, 0.0, 448.0, 256.0, 288.0),
                         keys={'dmg': '500', 'targetname': 'laser_wall'}),
                    dict(classname='trigger_changelevel', box=(512.0, 64.0, 0.0, 576.0, 192.0, 128.0), keys={'map': 'e1m2'}),
                ],
                point_ents=[{'classname': 'info_player_start', 'origin': '128 128 152'}],
            )
            chk_by = vprofile.profile(str(p_by), mode='sp', map_json=False, check_only=True)['_check']
            self.assertTrue(any('bypasses required func_button' in pr for pr in chk_by['sp_problems']), chk_by['sp_problems'])

            # 5) Open-pit exit buried under lethal trigger_hurt fails; exit suspended above lethal trigger_hurt passes
            for tag, ex_z0, ex_z1, h_z0, h_z1, expect_ok in (
                ('below', -160.0, -80.0, -64.0, 0.0, False),
                ('above', -48.0, 32.0, -160.0, -96.0, True),
            ):
                p_ex = pathlib.Path(tmp) / f'pit_exit_{tag}.bsp'
                _write_synthetic_sp_bsp(
                    p_ex,
                    room=(0.0, 0.0, -160.0, 512.0, 256.0, 192.0),
                    world_boxes=[(0.0, 0.0, -160.0, 256.0, 256.0, 0.0)],
                    submodels=[
                        dict(classname='trigger_hurt', box=(256.0, 0.0, h_z0, 512.0, 256.0, h_z1), keys={'dmg': '500'}),
                        dict(classname='trigger_changelevel', box=(288.0, 64.0, ex_z0, 384.0, 192.0, ex_z1), keys={'map': 'e1m2'}),
                    ],
                    point_ents=[{'classname': 'info_player_start', 'origin': '96 128 24'}],
                )
                chk_ex = vprofile.profile(str(p_ex), mode='sp', map_json=False, check_only=True)['_check']
                if expect_ok:
                    self.assertEqual(chk_ex['sp_problems'], [])
                else:
                    self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in chk_ex['sp_problems']), chk_ex['sp_problems'])

            # 6) Hard-only lethal trigger_hurt fails ONLY [hard]; DM-only ignored
            p_ho = pathlib.Path(tmp) / 'hurt_hard_only.bsp'
            _write_synthetic_sp_bsp(
                p_ho,
                room=(0.0, 0.0, 0.0, 512.0, 256.0, 192.0),
                submodels=[
                    dict(classname='trigger_hurt', box=(224.0, 0.0, 0.0, 288.0, 256.0, 192.0),
                         keys={'dmg': '500', 'spawnflags': str(256 | 512)}),
                    dict(classname='trigger_changelevel', box=(416.0, 64.0, 0.0, 480.0, 192.0, 128.0), keys={'map': 'e1m2'}),
                ],
                point_ents=[{'classname': 'info_player_start', 'origin': '96 128 24'}],
            )
            chk_ho = vprofile.profile(str(p_ho), mode='sp', map_json=False, check_only=True)['_check']
            self.assertEqual(chk_ho['sp_problems'], ['[hard] exit trigger_changelevel is unreachable from info_player_start'])

            p_dm = pathlib.Path(tmp) / 'hurt_dm_only.bsp'
            _write_synthetic_sp_bsp(
                p_dm,
                room=(0.0, 0.0, 0.0, 512.0, 256.0, 192.0),
                submodels=[
                    dict(classname='trigger_hurt', box=(224.0, 0.0, 0.0, 288.0, 256.0, 192.0),
                         keys={'dmg': '500', 'spawnflags': str(256 | 512 | 1024)}),
                    dict(classname='trigger_changelevel', box=(416.0, 64.0, 0.0, 480.0, 192.0, 128.0), keys={'map': 'e1m2'}),
                ],
                point_ents=[{'classname': 'info_player_start', 'origin': '96 128 24'}],
            )
            chk_dm = vprofile.profile(str(p_dm), mode='sp', map_json=False, check_only=True)['_check']
            self.assertEqual(chk_dm['sp_problems'], [])
            self.assertEqual(chk_dm['sp_notes'], [])

            # 7) Non-lethal trigger_hurt (omitted dmg -> 5, dmg='0' -> 5, dmg='20') passes with note;
            #    unreachable sealed closet non-lethal trigger_hurt emits no note.
            for tag, hkeys, exp_dmg in (('omit', {}, '5'), ('zero', {'dmg': '0'}, '5'), ('d20', {'dmg': '20'}, '20')):
                p_nl = pathlib.Path(tmp) / f'hurt_nonlethal_{tag}.bsp'
                _write_synthetic_sp_bsp(
                    p_nl,
                    room=(0.0, 0.0, 0.0, 768.0, 256.0, 192.0),
                    world_boxes=[(512.0, 0.0, 0.0, 544.0, 256.0, 192.0)],
                    submodels=[
                        dict(classname='trigger_hurt', box=(224.0, 0.0, 0.0, 288.0, 256.0, 64.0), keys=hkeys),
                        dict(classname='trigger_hurt', box=(608.0, 64.0, 0.0, 672.0, 192.0, 64.0), keys={'dmg': '15'}),
                        dict(classname='trigger_changelevel', box=(416.0, 64.0, 0.0, 480.0, 192.0, 128.0), keys={'map': 'e1m2'}),
                    ],
                    point_ents=[{'classname': 'info_player_start', 'origin': '96 128 24'}],
                )
                chk_nl = vprofile.profile(str(p_nl), mode='sp', map_json=False, check_only=True)['_check']
                self.assertEqual(chk_nl['sp_problems'], [])
                self.assertEqual(len(chk_nl['sp_notes']), 1, chk_nl['sp_notes'])
                self.assertIn(f'dmg={exp_dmg}', chk_nl['sp_notes'][0])
                self.assertIn('non-lethal', chk_nl['sp_notes'][0])

            # 8) Hard-only lethal trigger_hurt on info_player_start fails ONLY [hard]
            p_sh = pathlib.Path(tmp) / 'hurt_start_hard.bsp'
            _write_synthetic_sp_bsp(
                p_sh,
                room=(0.0, 0.0, 0.0, 512.0, 256.0, 192.0),
                submodels=[
                    dict(classname='trigger_hurt', box=(32.0, 64.0, 0.0, 160.0, 192.0, 64.0),
                         keys={'dmg': '500', 'spawnflags': str(256 | 512)}),
                    dict(classname='trigger_changelevel', box=(416.0, 64.0, 0.0, 480.0, 192.0, 128.0), keys={'map': 'e1m2'}),
                ],
                point_ents=[{'classname': 'info_player_start', 'origin': '96 128 24'}],
            )
            chk_sh = vprofile.profile(str(p_sh), mode='sp', map_json=False, check_only=True)['_check']
            self.assertTrue(any(pr.startswith('[hard] ') and 'lethal trigger_hurt' in pr for pr in chk_sh['sp_problems']), chk_sh['sp_problems'])
            self.assertFalse(any('[easy' in pr or '[normal' in pr for pr in chk_sh['sp_problems']), chk_sh['sp_problems'])

            # 9) Untargeted func_plat whose shaft crosses a mid-air lethal trigger_hurt is blocked
            p_ps = pathlib.Path(tmp) / 'hurt_untargeted_plat_shaft.bsp'
            _write_synthetic_sp_bsp(
                p_ps,
                room=(0.0, 0.0, 0.0, 512.0, 256.0, 384.0),
                world_boxes=[(320.0, 0.0, 0.0, 512.0, 256.0, 160.0)],
                submodels=[
                    dict(classname='func_plat', box=(192.0, 64.0, 144.0, 320.0, 192.0, 160.0), keys={'height': '160'}),
                    dict(classname='trigger_hurt', box=(192.0, 64.0, 72.0, 320.0, 192.0, 104.0), keys={'dmg': '500'}),
                    dict(classname='trigger_changelevel', box=(416.0, 64.0, 160.0, 480.0, 192.0, 288.0), keys={'map': 'e1m2'}),
                ],
                point_ents=[{'classname': 'info_player_start', 'origin': '64 128 24'}],
            )
            chk_ps = vprofile.profile(str(p_ps), mode='sp', map_json=False, check_only=True)['_check']
            self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in chk_ps['sp_problems']), chk_ps['sp_problems'])

            # 10) Quake SV_LinkEdict +/-2u vertical touch margin: flush/<=2u-gap floor & overhead hurts
            #     block bridge/corridor/spawn, >2u gap stays safe, X/Y margin leaves adjacent walkway open,
            #     and flush non-lethal hurt emits an SP note.
            ex_br = dict(classname='trigger_changelevel', box=(640.0, 64.0, 0.0, 704.0, 192.0, 128.0), keys={'map': 'e1m2'})
            st_br = {'classname': 'info_player_start', 'origin': '96 128 24'}
            for top_z, expect_ok in ((0.0, False), (-1.0, False), (-2.0, False), (-3.0, True), (-8.0, True)):
                p_br = pathlib.Path(tmp) / f'hurt_bridge_{int(top_z)}.bsp'
                _write_synthetic_sp_bsp(
                    p_br,
                    room=(0.0, 0.0, -128.0, 768.0, 256.0, 192.0),
                    world_boxes=[
                        (0.0, 0.0, -128.0, 256.0, 256.0, 0.0),
                        (384.0, 0.0, -128.0, 768.0, 256.0, 0.0),
                        (256.0, 96.0, -128.0, 384.0, 160.0, 0.0),
                    ],
                    submodels=[
                        ex_br,
                        dict(classname='trigger_hurt', box=(256.0, 0.0, -128.0, 384.0, 256.0, top_z), keys={'dmg': '500'}),
                    ],
                    point_ents=[st_br],
                )
                chk_br = vprofile.profile(str(p_br), mode='sp', map_json=False, check_only=True)['_check']
                if expect_ok:
                    self.assertEqual(chk_br['sp_problems'], [], (top_z, chk_br['sp_problems']))
                else:
                    self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in chk_br['sp_problems']),
                                    (top_z, chk_br['sp_problems']))

            room_fl = (0.0, 0.0, 0.0, 768.0, 256.0, 192.0)
            for bot_z, expect_ok in ((57.0, False), (58.0, False), (59.0, True)):
                p_ov = pathlib.Path(tmp) / f'hurt_overhead_{int(bot_z)}.bsp'
                _write_synthetic_sp_bsp(
                    p_ov, room=room_fl,
                    submodels=[
                        ex_br,
                        dict(classname='trigger_hurt', box=(256.0, 0.0, bot_z, 320.0, 256.0, 128.0), keys={'dmg': '500'}),
                    ],
                    point_ents=[st_br],
                )
                chk_ov = vprofile.profile(str(p_ov), mode='sp', map_json=False, check_only=True)['_check']
                if expect_ok:
                    self.assertEqual(chk_ov['sp_problems'], [], (bot_z, chk_ov['sp_problems']))
                else:
                    self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in chk_ov['sp_problems']),
                                    (bot_z, chk_ov['sp_problems']))

            p_hw = pathlib.Path(tmp) / 'hurt_half_width.bsp'
            _write_synthetic_sp_bsp(
                p_hw, room=room_fl,
                submodels=[
                    ex_br,
                    dict(classname='trigger_hurt', box=(256.0, 0.0, 0.0, 320.0, 128.0, 64.0), keys={'dmg': '500'}),
                ],
                point_ents=[st_br],
            )
            self.assertEqual(vprofile.profile(str(p_hw), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [])

            p_fs = pathlib.Path(tmp) / 'hurt_flush_spawn.bsp'
            _write_synthetic_sp_bsp(
                p_fs, room=room_fl,
                submodels=[
                    ex_br,
                    dict(classname='trigger_hurt', box=(32.0, 64.0, -16.0, 160.0, 192.0, 0.0), keys={'dmg': '500'}),
                ],
                point_ents=[st_br],
            )
            chk_fs = vprofile.profile(str(p_fs), mode='sp', map_json=False, check_only=True)['_check']
            self.assertTrue(any('lethal trigger_hurt' in pr for pr in chk_fs['sp_problems']), chk_fs['sp_problems'])

            p_fnl = pathlib.Path(tmp) / 'hurt_flush_nonlethal.bsp'
            _write_synthetic_sp_bsp(
                p_fnl, room=room_fl,
                submodels=[
                    ex_br,
                    dict(classname='trigger_hurt', box=(256.0, 0.0, -16.0, 320.0, 256.0, 0.0), keys={'dmg': '10'}),
                ],
                point_ents=[st_br],
            )
            chk_fnl = vprofile.profile(str(p_fnl), mode='sp', map_json=False, check_only=True)['_check']
            self.assertEqual(chk_fnl['sp_problems'], [])
            self.assertTrue(any('dmg=10' in n and 'non-lethal' in n for n in chk_fnl['sp_notes']), chk_fnl['sp_notes'])

    def test_bsp_sp_multi_key_wrong_order_stranding_search(self):
        def _closet_walls(cx):
            return [
                (cx - 64.0, 352.0, 0.0, cx - 32.0, 512.0, 256.0),
                (cx + 96.0, 352.0, 0.0, cx + 128.0, 512.0, 256.0),
                (cx - 32.0, 352.0, 0.0, cx, 384.0, 256.0),
                (cx + 64.0, 352.0, 0.0, cx + 96.0, 384.0, 256.0),
                (cx, 352.0, 128.0, cx + 64.0, 384.0, 256.0),
            ]
        exit_wall = [
            (736.0, 0.0, 0.0, 768.0, 128.0, 256.0),
            (736.0, 256.0, 0.0, 768.0, 512.0, 256.0),
            (736.0, 128.0, 128.0, 768.0, 256.0, 256.0),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            # 1) 2 silver keys, 2 silver doors (n_groups == n_rkeys == 2):
            #    K1 in start room, K2 + exit behind Door A, optional Door B in start room -> wrong-order softlock
            p_2k2d = pathlib.Path(tmp) / 'multi_key_2k2d.bsp'
            _write_synthetic_sp_bsp(
                p_2k2d,
                room=(0.0, 0.0, 0.0, 1024.0, 512.0, 256.0),
                world_boxes=_closet_walls(300.0) + exit_wall,
                submodels=[
                    dict(classname='func_door', box=(300.0, 352.0, 0.0, 364.0, 384.0, 128.0),
                         keys={'spawnflags': '16', 'angle': '-1'}),
                    dict(classname='func_door', box=(736.0, 128.0, 0.0, 768.0, 256.0, 128.0),
                         keys={'spawnflags': '16', 'angle': '-1'}),
                    dict(classname='trigger_changelevel', box=(864.0, 128.0, 0.0, 960.0, 256.0, 128.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 192 24'},
                    {'classname': 'item_key1', 'origin': '200 192 32'},
                    {'classname': 'item_key1', 'origin': '816 192 32'},
                ],
            )
            probs = vprofile.profile(str(p_2k2d), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('wrong-order silver-key stranding' in pr for pr in probs), probs)

            # 2) Gold key variant -> wrong-order gold-key stranding
            p_gold = pathlib.Path(tmp) / 'multi_key_gold.bsp'
            _write_synthetic_sp_bsp(
                p_gold,
                room=(0.0, 0.0, 0.0, 1024.0, 512.0, 256.0),
                world_boxes=_closet_walls(300.0) + exit_wall,
                submodels=[
                    dict(classname='func_door', box=(300.0, 352.0, 0.0, 364.0, 384.0, 128.0),
                         keys={'spawnflags': '8', 'angle': '-1'}),
                    dict(classname='func_door', box=(736.0, 128.0, 0.0, 768.0, 256.0, 128.0),
                         keys={'spawnflags': '8', 'angle': '-1'}),
                    dict(classname='trigger_changelevel', box=(864.0, 128.0, 0.0, 960.0, 256.0, 128.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 192 24'},
                    {'classname': 'item_key2', 'origin': '200 192 32'},
                    {'classname': 'item_key2', 'origin': '816 192 32'},
                ],
            )
            probs_g = vprofile.profile(str(p_gold), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('wrong-order gold-key stranding' in pr for pr in probs_g), probs_g)

            # 3) Cross-branch 2k2d: Door A (closet) -> K2 + gate trigger; Door B -> gate -> exit
            p_xb = pathlib.Path(tmp) / 'multi_key_xbranch.bsp'
            _write_synthetic_sp_bsp(
                p_xb,
                room=(0.0, 0.0, 0.0, 1280.0, 512.0, 256.0),
                world_boxes=_closet_walls(300.0) + exit_wall + [
                    (960.0, 0.0, 0.0, 992.0, 128.0, 256.0),
                    (960.0, 256.0, 0.0, 992.0, 512.0, 256.0),
                    (960.0, 128.0, 128.0, 992.0, 256.0, 256.0),
                ],
                submodels=[
                    dict(classname='func_door', box=(300.0, 352.0, 0.0, 364.0, 384.0, 128.0),
                         keys={'spawnflags': '16', 'angle': '-1'}),
                    dict(classname='trigger_once', box=(300.0, 420.0, 0.0, 364.0, 480.0, 128.0),
                         keys={'target': 'exit_gate'}),
                    dict(classname='func_door', box=(736.0, 128.0, 0.0, 768.0, 256.0, 128.0),
                         keys={'spawnflags': '16', 'angle': '-1'}),
                    dict(classname='func_door', box=(960.0, 128.0, 0.0, 992.0, 256.0, 128.0),
                         keys={'targetname': 'exit_gate', 'wait': '-1', 'angle': '-1'}),
                    dict(classname='trigger_changelevel', box=(1088.0, 128.0, 0.0, 1184.0, 256.0, 128.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 192 24'},
                    {'classname': 'item_key1', 'origin': '200 192 32'},
                    {'classname': 'item_key1', 'origin': '332 450 32'},
                ],
            )
            probs_xb = vprofile.profile(str(p_xb), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('wrong-order silver-key stranding' in pr for pr in probs_xb), probs_xb)

            # 4) Cross-color interaction: Gold door holds backup silver key -> SAFE; holds gold key -> SOFTLOCK
            p_xok = pathlib.Path(tmp) / 'multi_key_cross_ok.bsp'
            _write_synthetic_sp_bsp(
                p_xok,
                room=(0.0, 0.0, 0.0, 1024.0, 512.0, 256.0),
                world_boxes=_closet_walls(200.0) + _closet_walls(500.0) + exit_wall,
                submodels=[
                    dict(classname='func_door', box=(200.0, 352.0, 0.0, 264.0, 384.0, 128.0),
                         keys={'spawnflags': '16', 'angle': '-1'}),
                    dict(classname='func_door', box=(500.0, 352.0, 0.0, 564.0, 384.0, 128.0),
                         keys={'spawnflags': '8', 'angle': '-1'}),
                    dict(classname='func_door', box=(736.0, 128.0, 0.0, 768.0, 256.0, 128.0),
                         keys={'spawnflags': '16', 'angle': '-1'}),
                    dict(classname='trigger_changelevel', box=(864.0, 128.0, 0.0, 960.0, 256.0, 128.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 192 24'},
                    {'classname': 'item_key1', 'origin': '200 192 32'},
                    {'classname': 'item_key2', 'origin': '320 192 32'},
                    {'classname': 'item_key1', 'origin': '532 448 32'},
                ],
            )
            self.assertEqual(vprofile.profile(str(p_xok), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [])

            p_xbad = pathlib.Path(tmp) / 'multi_key_cross_bad.bsp'
            _write_synthetic_sp_bsp(
                p_xbad,
                room=(0.0, 0.0, 0.0, 1024.0, 512.0, 256.0),
                world_boxes=_closet_walls(200.0) + _closet_walls(500.0) + exit_wall,
                submodels=[
                    dict(classname='func_door', box=(200.0, 352.0, 0.0, 264.0, 384.0, 128.0),
                         keys={'spawnflags': '16', 'angle': '-1'}),
                    dict(classname='func_door', box=(500.0, 352.0, 0.0, 564.0, 384.0, 128.0),
                         keys={'spawnflags': '8', 'angle': '-1'}),
                    dict(classname='func_door', box=(736.0, 128.0, 0.0, 768.0, 256.0, 128.0),
                         keys={'spawnflags': '16', 'angle': '-1'}),
                    dict(classname='trigger_changelevel', box=(864.0, 128.0, 0.0, 960.0, 256.0, 128.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 192 24'},
                    {'classname': 'item_key1', 'origin': '200 192 32'},
                    {'classname': 'item_key2', 'origin': '320 192 32'},
                    {'classname': 'item_key2', 'origin': '532 448 32'},
                    {'classname': 'item_key1', 'origin': '816 192 32'},
                ],
            )
            probs_xbad = vprofile.profile(str(p_xbad), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('wrong-order silver-key stranding' in pr for pr in probs_xbad), probs_xbad)

            # 5) Positive controls: both keys in start room -> SAFE; optional closet refunds key -> SAFE
            for nm, k2_orig in (('both_start', '320 192 32'), ('refund', '332 448 32')):
                p_ok = pathlib.Path(tmp) / f'multi_key_{nm}.bsp'
                _write_synthetic_sp_bsp(
                    p_ok,
                    room=(0.0, 0.0, 0.0, 1024.0, 512.0, 256.0),
                    world_boxes=_closet_walls(300.0) + exit_wall,
                    submodels=[
                        dict(classname='func_door', box=(300.0, 352.0, 0.0, 364.0, 384.0, 128.0),
                             keys={'spawnflags': '16', 'angle': '-1'}),
                        dict(classname='func_door', box=(736.0, 128.0, 0.0, 768.0, 256.0, 128.0),
                             keys={'spawnflags': '16', 'angle': '-1'}),
                        dict(classname='trigger_changelevel', box=(864.0, 128.0, 0.0, 960.0, 256.0, 128.0),
                             keys={'map': 'e1m2'}),
                    ],
                    point_ents=[
                        {'classname': 'info_player_start', 'origin': '96 192 24'},
                        {'classname': 'item_key1', 'origin': '200 192 32'},
                        {'classname': 'item_key1', 'origin': k2_orig},
                    ],
                )
                self.assertEqual(vprofile.profile(str(p_ok), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [], nm)

            # 6) Uncapped order search overrules key-deficit heuristic when no wrong-order door exists:
            #    3 gold doors (1 optional hub closet, 1 exit door, 1 optional inner door behind exit room)
            #    with 2 gold keys in hub -> 0 sp_problems and downgraded to unreachable optional note.
            inner_wall = [
                (992.0, 0.0, 0.0, 1024.0, 128.0, 256.0),
                (992.0, 256.0, 0.0, 1024.0, 512.0, 256.0),
                (992.0, 128.0, 128.0, 1024.0, 256.0, 256.0),
            ]
            p_def_ok = pathlib.Path(tmp) / 'multi_key_deficit_overrule.bsp'
            _write_synthetic_sp_bsp(
                p_def_ok,
                room=(0.0, 0.0, 0.0, 1280.0, 512.0, 256.0),
                world_boxes=_closet_walls(300.0) + exit_wall + inner_wall,
                submodels=[
                    dict(classname='func_door', box=(300.0, 352.0, 0.0, 364.0, 384.0, 128.0),
                         keys={'spawnflags': '8', 'angle': '-1'}),
                    dict(classname='func_door', box=(736.0, 128.0, 0.0, 768.0, 256.0, 128.0),
                         keys={'spawnflags': '8', 'angle': '-1'}),
                    dict(classname='func_door', box=(992.0, 128.0, 0.0, 1024.0, 256.0, 128.0),
                         keys={'spawnflags': '8', 'angle': '-1'}),
                    dict(classname='trigger_changelevel', box=(832.0, 128.0, 0.0, 928.0, 256.0, 128.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 192 24'},
                    {'classname': 'item_key2', 'origin': '200 192 32'},
                    {'classname': 'item_key2', 'origin': '320 192 32'},
                ],
            )
            chk_def_ok = vprofile.profile(str(p_def_ok), mode='sp', map_json=False, check_only=True)['_check']
            self.assertEqual(chk_def_ok['sp_problems'], [], chk_def_ok['sp_problems'])
            self.assertTrue(
                any('unreachable optional:' in n and '3 gold-locked door(s)' in n for n in chk_def_ok['sp_notes']),
                chk_def_ok['sp_notes'],
            )

    def test_bsp_sp_return_trip_stranding_after_one_way_bridge_removal(self):
        # Start side x=0..300 (z=256), chasm x=300..700 (z=0), far side x=700..1024 (z=256).
        # Exit room behind locked door at y=384..512 on start side (x=0..192, z=256).
        hub_boxes = [
            (0.0, 0.0, 0.0, 300.0, 512.0, 256.0),
            (700.0, 0.0, 0.0, 1024.0, 512.0, 256.0),
            # Exit alcove walls on start side (door opening x=64..160 at y=352..384)
            (0.0, 352.0, 256.0, 64.0, 384.0, 512.0),
            (160.0, 352.0, 256.0, 300.0, 384.0, 512.0),
            (64.0, 352.0, 384.0, 160.0, 384.0, 512.0),
            (192.0, 384.0, 256.0, 224.0, 512.0, 512.0),
        ]
        br_perm = dict(classname='func_door', box=(300.0, 192.0, 240.0, 700.0, 320.0, 256.0),
                       keys={'targetname': 'br', 'wait': '-1', 'angle': '180'})
        sil_door = dict(classname='func_door', box=(64.0, 352.0, 256.0, 160.0, 384.0, 384.0),
                        keys={'spawnflags': '16', 'angle': '-1'})
        gate_door = dict(classname='func_door', box=(64.0, 352.0, 256.0, 160.0, 384.0, 384.0),
                         keys={'targetname': 'gate', 'wait': '-1', 'angle': '-1'})
        ex_trig = dict(classname='trigger_changelevel', box=(64.0, 416.0, 256.0, 160.0, 480.0, 360.0),
                       keys={'map': 'e1m2'})
        st_ent = {'classname': 'info_player_start', 'origin': '96 192 280'}

        with tempfile.TemporaryDirectory() as tmp:
            # 1) Far-side full-width killtarget before silver key, exit on start side -> return-trip softlock
            p_kill = pathlib.Path(tmp) / 'ret_kill.bsp'
            _write_synthetic_sp_bsp(
                p_kill, room=(0.0, 0.0, 0.0, 1024.0, 512.0, 512.0), world_boxes=hub_boxes,
                submodels=[
                    br_perm, sil_door, ex_trig,
                    dict(classname='trigger_once', box=(760.0, 0.0, 256.0, 800.0, 512.0, 360.0),
                         keys={'killtarget': 'br'}),
                ],
                point_ents=[st_ent, {'classname': 'item_key1', 'origin': '900 256 288'}],
            )
            probs_k = vprofile.profile(str(p_kill), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('return-trip stranding' in pr for pr in probs_k), probs_k)

            # 2) Far-side full-width wait<0 target='br' before gate trigger -> return-trip softlock
            p_tgt = pathlib.Path(tmp) / 'ret_tgt.bsp'
            _write_synthetic_sp_bsp(
                p_tgt, room=(0.0, 0.0, 0.0, 1024.0, 512.0, 512.0), world_boxes=hub_boxes,
                submodels=[
                    br_perm, gate_door, ex_trig,
                    dict(classname='trigger_once', box=(760.0, 0.0, 256.0, 800.0, 512.0, 360.0),
                         keys={'target': 'br'}),
                    dict(classname='trigger_once', box=(880.0, 192.0, 256.0, 940.0, 320.0, 360.0),
                         keys={'target': 'gate'}),
                ],
                point_ents=[st_ent],
            )
            probs_t = vprofile.profile(str(p_tgt), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('return-trip stranding' in pr for pr in probs_t), probs_t)

            # 3) Far-side gate button triggers relay firing gate + killtarget='br' -> return-trip softlock
            p_rel = pathlib.Path(tmp) / 'ret_rel.bsp'
            _write_synthetic_sp_bsp(
                p_rel, room=(0.0, 0.0, 0.0, 1024.0, 512.0, 512.0), world_boxes=hub_boxes,
                submodels=[
                    br_perm, gate_door, ex_trig,
                    dict(classname='func_button', box=(1008.0, 224.0, 288.0, 1024.0, 288.0, 336.0),
                         keys={'target': 'r_both', 'wait': '-1', 'angle': '0'}),
                ],
                point_ents=[
                    st_ent,
                    {'classname': 'trigger_relay', 'origin': '900 200 320', 'targetname': 'r_both', 'target': 'gate'},
                    {'classname': 'trigger_relay', 'origin': '900 240 320', 'targetname': 'r_both', 'killtarget': 'br'},
                ],
            )
            probs_r = vprofile.profile(str(p_rel), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('return-trip stranding' in pr for pr in probs_r), probs_r)

            # 4) On-bridge kill trigger near far end (jumpable onto far side, cannot return) -> return-trip softlock
            p_jmp = pathlib.Path(tmp) / 'ret_jump.bsp'
            _write_synthetic_sp_bsp(
                p_jmp, room=(0.0, 0.0, 0.0, 1024.0, 512.0, 512.0), world_boxes=hub_boxes,
                submodels=[
                    br_perm, sil_door, ex_trig,
                    dict(classname='trigger_once', box=(600.0, 0.0, 256.0, 640.0, 512.0, 360.0),
                         keys={'killtarget': 'br'}),
                ],
                point_ents=[st_ent, {'classname': 'item_key1', 'origin': '900 256 288'}],
            )
            probs_j = vprofile.profile(str(p_jmp), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('return-trip stranding' in pr for pr in probs_j), probs_j)

            # 5) Positive controls:
            #    a) Return teleporter from far side back to start side -> SAFE
            p_tele = pathlib.Path(tmp) / 'ret_tele_ok.bsp'
            _write_synthetic_sp_bsp(
                p_tele, room=(0.0, 0.0, 0.0, 1024.0, 512.0, 512.0), world_boxes=hub_boxes,
                submodels=[
                    br_perm, sil_door, ex_trig,
                    dict(classname='trigger_once', box=(760.0, 0.0, 256.0, 800.0, 512.0, 360.0),
                         keys={'killtarget': 'br'}),
                    dict(classname='trigger_teleport', box=(940.0, 192.0, 256.0, 1004.0, 320.0, 360.0),
                         keys={'target': 'ret_dst'}),
                ],
                point_ents=[
                    st_ent,
                    {'classname': 'item_key1', 'origin': '880 256 288'},
                    {'classname': 'info_teleport_destination', 'origin': '200 192 280', 'targetname': 'ret_dst'},
                ],
            )
            self.assertEqual(vprofile.profile(str(p_tele), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [])

            #    b) Timed bridge (wait=3) -> SAFE
            br_timed = dict(classname='func_door', box=(300.0, 192.0, 240.0, 700.0, 320.0, 256.0),
                            keys={'targetname': 'br', 'wait': '3', 'angle': '180'})
            p_timed = pathlib.Path(tmp) / 'ret_timed_ok.bsp'
            _write_synthetic_sp_bsp(
                p_timed, room=(0.0, 0.0, 0.0, 1024.0, 512.0, 512.0), world_boxes=hub_boxes,
                submodels=[
                    br_timed, gate_door, ex_trig,
                    dict(classname='trigger_once', box=(760.0, 0.0, 256.0, 800.0, 512.0, 360.0),
                         keys={'target': 'br'}),
                    dict(classname='trigger_once', box=(880.0, 192.0, 256.0, 940.0, 320.0, 360.0),
                         keys={'target': 'gate'}),
                ],
                point_ents=[st_ent],
            )
            self.assertEqual(vprofile.profile(str(p_timed), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [])

            #    c) Avoidable half-width killtarget on far side -> SAFE (no hard softlock, emits advisory note)
            p_half = pathlib.Path(tmp) / 'ret_half_ok.bsp'
            _write_synthetic_sp_bsp(
                p_half, room=(0.0, 0.0, 0.0, 1024.0, 512.0, 512.0), world_boxes=hub_boxes,
                submodels=[
                    br_perm, sil_door, ex_trig,
                    dict(classname='trigger_once', box=(760.0, 0.0, 256.0, 800.0, 128.0, 360.0),
                         keys={'killtarget': 'br'}),
                ],
                point_ents=[st_ent, {'classname': 'item_key1', 'origin': '900 256 288'}],
            )
            chk_half = vprofile.profile(str(p_half), mode='sp', map_json=False, check_only=True)['_check']
            self.assertEqual(chk_half['sp_problems'], [])
            self.assertTrue(any('avoidable bridge removal:' in n for n in chk_half['sp_notes']), chk_half['sp_notes'])

            # 6) Combined CDEFG-119 + CDEFG-121: start side has K1 + required exit door + optional closet,
            #    while K2 is on far side past killtarget='br' (no return path) -> wrong-order stranding!
            p_comb = pathlib.Path(tmp) / 'ret_plus_multikey.bsp'
            _write_synthetic_sp_bsp(
                p_comb, room=(0.0, 0.0, 0.0, 1024.0, 512.0, 512.0),
                world_boxes=hub_boxes + [
                    (0.0, 128.0, 256.0, 64.0, 160.0, 512.0),
                    (160.0, 128.0, 256.0, 224.0, 160.0, 512.0),
                    (64.0, 128.0, 384.0, 160.0, 160.0, 512.0),
                    (192.0, 0.0, 256.0, 224.0, 128.0, 512.0),
                ],
                submodels=[
                    br_perm, sil_door, ex_trig,
                    dict(classname='func_door', box=(64.0, 128.0, 256.0, 160.0, 160.0, 384.0),
                         keys={'spawnflags': '16', 'angle': '-1'}),
                    dict(classname='trigger_once', box=(760.0, 0.0, 256.0, 800.0, 512.0, 360.0),
                         keys={'killtarget': 'br'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 256 280'},
                    {'classname': 'item_key1', 'origin': '240 256 288'},
                    {'classname': 'item_key1', 'origin': '900 256 288'},
                ],
            )
            probs_c = vprofile.profile(str(p_comb), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('wrong-order silver-key stranding' in pr for pr in probs_c), probs_c)

            # 7) QuakeC one-key-per-color inventory limit across bridge removal:
            #    2 silver keys on start side, killtarget='br' on far side, 2 silver doors in series -> FLAG;
            #    controls (no bridge kill -> 2 trips, or 2nd key between doors) -> PASS.
            ok_boxes = [
                (0.0, 0.0, 0.0, 300.0, 256.0, 256.0),
                (700.0, 0.0, 0.0, 1280.0, 256.0, 256.0),
                # Door 1 wall at x=864..896 (opening y=64..192)
                (864.0, 0.0, 256.0, 896.0, 64.0, 512.0),
                (864.0, 192.0, 256.0, 896.0, 256.0, 512.0),
                (864.0, 64.0, 384.0, 896.0, 192.0, 512.0),
                # Door 2 wall at x=1056..1088 (opening y=64..192)
                (1056.0, 0.0, 256.0, 1088.0, 64.0, 512.0),
                (1056.0, 192.0, 256.0, 1088.0, 256.0, 512.0),
                (1056.0, 64.0, 384.0, 1088.0, 192.0, 512.0),
            ]
            ok_br = dict(classname='func_door', box=(300.0, 64.0, 240.0, 700.0, 192.0, 256.0),
                         keys={'targetname': 'br', 'wait': '-1', 'angle': '180'})
            ok_d1 = dict(classname='func_door', box=(864.0, 64.0, 256.0, 896.0, 192.0, 384.0),
                         keys={'spawnflags': '16', 'angle': '-1'})
            ok_d2 = dict(classname='func_door', box=(1056.0, 64.0, 256.0, 1088.0, 192.0, 384.0),
                         keys={'spawnflags': '16', 'angle': '-1'})
            ok_ex = dict(classname='trigger_changelevel', box=(1160.0, 64.0, 256.0, 1240.0, 192.0, 384.0),
                         keys={'map': 'e1m2'})
            ok_kill = dict(classname='trigger_once', box=(740.0, 0.0, 256.0, 780.0, 256.0, 384.0),
                           keys={'killtarget': 'br'})
            ok_st = {'classname': 'info_player_start', 'origin': '80 128 280'}
            p_ok1 = pathlib.Path(tmp) / 'one_key_limit_bad.bsp'
            _write_synthetic_sp_bsp(
                p_ok1, room=(0.0, 0.0, 0.0, 1280.0, 256.0, 512.0), world_boxes=ok_boxes,
                submodels=[ok_br, ok_d1, ok_d2, ok_ex, ok_kill],
                point_ents=[
                    ok_st,
                    {'classname': 'item_key1', 'origin': '160 80 288'},
                    {'classname': 'item_key1', 'origin': '220 176 288'},
                ],
            )
            probs_ok1 = vprofile.profile(str(p_ok1), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('stranding' in pr for pr in probs_ok1), probs_ok1)

            p_ok2 = pathlib.Path(tmp) / 'one_key_limit_2trips.bsp'
            _write_synthetic_sp_bsp(
                p_ok2, room=(0.0, 0.0, 0.0, 1280.0, 256.0, 512.0), world_boxes=ok_boxes,
                submodels=[ok_br, ok_d1, ok_d2, ok_ex],
                point_ents=[
                    ok_st,
                    {'classname': 'item_key1', 'origin': '160 80 288'},
                    {'classname': 'item_key1', 'origin': '220 176 288'},
                ],
            )
            self.assertEqual(vprofile.profile(str(p_ok2), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [])

            p_ok3 = pathlib.Path(tmp) / 'one_key_limit_between.bsp'
            _write_synthetic_sp_bsp(
                p_ok3, room=(0.0, 0.0, 0.0, 1280.0, 256.0, 512.0), world_boxes=ok_boxes,
                submodels=[ok_br, ok_d1, ok_d2, ok_ex, ok_kill],
                point_ents=[
                    ok_st,
                    {'classname': 'item_key1', 'origin': '160 80 288'},
                    {'classname': 'item_key1', 'origin': '976 128 288'},
                ],
            )
            self.assertEqual(vprofile.profile(str(p_ok3), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [])

            # 8) Causal bridge attribution: ledge drop + 2 silver keys / 2 silver doors below + unrelated
            #    killtargeted side bridge must report 'ordered progression stranding', not blame the bridge.
            unrel_boxes = [
                # Upper start ledge x=0..320, y=0..256, z=0..160
                (0.0, 0.0, 0.0, 320.0, 256.0, 160.0),
                # Side alcove beyond side bridge: y=448..576, x=0..320, z=0..160 (chasm at y=256..448)
                (0.0, 448.0, 0.0, 320.0, 576.0, 160.0),
                # Solid wall separating lower hall (x=320..1024) from side chasm/alcove (y=256..576)
                (320.0, 256.0, 0.0, 1024.0, 576.0, 384.0),
                # Door 1 wall at x=576..608 (opening y=64..192)
                (576.0, 0.0, 0.0, 608.0, 64.0, 384.0),
                (576.0, 192.0, 0.0, 608.0, 256.0, 384.0),
                (576.0, 64.0, 128.0, 608.0, 192.0, 384.0),
                # Door 2 wall at x=768..800 (opening y=64..192)
                (768.0, 0.0, 0.0, 800.0, 64.0, 384.0),
                (768.0, 192.0, 0.0, 800.0, 256.0, 384.0),
                (768.0, 64.0, 128.0, 800.0, 192.0, 384.0),
            ]
            p_unrel = pathlib.Path(tmp) / 'unrel_bridge_stranding.bsp'
            _write_synthetic_sp_bsp(
                p_unrel, room=(0.0, 0.0, 0.0, 1024.0, 576.0, 384.0), world_boxes=unrel_boxes,
                submodels=[
                    dict(classname='func_door', box=(96.0, 256.0, 144.0, 224.0, 448.0, 160.0),
                         keys={'targetname': 'side_br', 'wait': '-1', 'angle': '180'}),
                    dict(classname='trigger_once', box=(0.0, 480.0, 160.0, 320.0, 528.0, 288.0),
                         keys={'killtarget': 'side_br'}),
                    dict(classname='func_door', box=(576.0, 64.0, 0.0, 608.0, 192.0, 128.0),
                         keys={'spawnflags': '16', 'angle': '-1'}),
                    dict(classname='func_door', box=(768.0, 64.0, 0.0, 800.0, 192.0, 128.0),
                         keys={'spawnflags': '16', 'angle': '-1'}),
                    dict(classname='trigger_changelevel', box=(896.0, 64.0, 0.0, 976.0, 192.0, 128.0),
                         keys={'map': 'e1m2'}),
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '64 128 184'},
                    {'classname': 'item_key1', 'origin': '160 80 192'},
                    {'classname': 'item_key1', 'origin': '224 176 192'},
                ],
            )
            probs_unrel = vprofile.profile(str(p_unrel), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('ordered progression stranding' in pr for pr in probs_unrel), probs_unrel)
            self.assertFalse(
                any('return-trip stranding after one-way bridge removal' in pr for pr in probs_unrel),
                probs_unrel,
            )

            # 9) Same-color key pickup choice under QuakeC one-key-per-color rule:
            #    Hub (x=0..768, y=0..256) with harmless closet 't1' (x=64..192, y=288..448),
            #    gate 'gate' (x=320..448, y=256..288) -> mid room -> silver door (y=448..480) -> exit,
            #    plus optional silver closet (x=576..704, y=288..448) for safe controls.
            pk_boxes = [
                # North wall of hub (y=256..288) with 3 doorways: x=64..192, x=320..448, x=576..704
                (0.0, 256.0, 0.0, 64.0, 288.0, 256.0),
                (192.0, 256.0, 0.0, 320.0, 288.0, 256.0),
                (448.0, 256.0, 0.0, 576.0, 288.0, 256.0),
                (704.0, 256.0, 0.0, 768.0, 288.0, 256.0),
                # Door lintels at z=128..256
                (64.0, 256.0, 128.0, 192.0, 288.0, 256.0),
                (320.0, 256.0, 128.0, 448.0, 288.0, 256.0),
                (576.0, 256.0, 128.0, 704.0, 288.0, 256.0),
                # Partition walls north of y=288 separating the 3 wings
                (0.0, 288.0, 0.0, 64.0, 640.0, 256.0),
                (192.0, 288.0, 0.0, 320.0, 640.0, 256.0),
                (448.0, 288.0, 0.0, 576.0, 640.0, 256.0),
                (704.0, 288.0, 0.0, 768.0, 640.0, 256.0),
                # Back walls for side closets at y=448..640
                (64.0, 448.0, 0.0, 192.0, 640.0, 256.0),
                (576.0, 448.0, 0.0, 704.0, 640.0, 256.0),
                # Lintel over middle silver door at y=448..480
                (320.0, 448.0, 128.0, 448.0, 480.0, 256.0),
            ]
            pk_wall_opt = (576.0, 256.0, 0.0, 704.0, 288.0, 256.0)
            pk_sub_base = [
                dict(classname='func_door', box=(64.0, 256.0, 0.0, 192.0, 288.0, 128.0),
                     keys={'targetname': 't1', 'wait': '-1', 'angle': '-1'}),
                dict(classname='func_door', box=(320.0, 256.0, 0.0, 448.0, 288.0, 128.0),
                     keys={'targetname': 'gate', 'wait': '-1', 'angle': '-1'}),
                dict(classname='func_door', box=(320.0, 448.0, 0.0, 448.0, 480.0, 128.0),
                     keys={'spawnflags': '16', 'angle': '-1'}),
                dict(classname='trigger_changelevel', box=(344.0, 560.0, 0.0, 424.0, 624.0, 128.0),
                     keys={'map': 'e1m2'}),
            ]
            pk_opt_door = dict(classname='func_door', box=(576.0, 256.0, 0.0, 704.0, 288.0, 128.0),
                               keys={'spawnflags': '16', 'angle': '-1'})
            pk_st = {'classname': 'info_player_start', 'origin': '128 128 24'}
            pk_kgate = {'classname': 'item_key1', 'origin': '512 128 32', 'target': 'gate'}
            pk_kharm = {'classname': 'item_key1', 'origin': '256 128 32', 'target': 't1'}
            pk_kplain = {'classname': 'item_key1', 'origin': '256 128 32'}
            for nm_, pents_ in (
                ('pk_harm_gate', [pk_st, pk_kharm, pk_kgate]),
                ('pk_gate_harm', [pk_st, pk_kgate, pk_kharm]),
                ('pk_plain_gate', [pk_st, pk_kplain, pk_kgate]),
                ('pk_gate_plain', [pk_st, pk_kgate, pk_kplain]),
            ):
                p_pk = pathlib.Path(tmp) / f'{nm_}.bsp'
                _write_synthetic_sp_bsp(
                    p_pk, room=(0.0, 0.0, 0.0, 768.0, 640.0, 256.0),
                    world_boxes=pk_boxes + [pk_wall_opt], submodels=pk_sub_base, point_ents=pents_,
                )
                probs_pk = vprofile.profile(str(p_pk), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
                self.assertTrue(
                    any('wrong-order silver-key stranding' in pr and 'one key per color' in pr for pr in probs_pk),
                    (nm_, probs_pk),
                )
            # Controls: gate key only, or extra silver closet in hub -> PASS
            p_pk_only = pathlib.Path(tmp) / 'pk_gate_only.bsp'
            _write_synthetic_sp_bsp(
                p_pk_only, room=(0.0, 0.0, 0.0, 768.0, 640.0, 256.0),
                world_boxes=pk_boxes + [pk_wall_opt], submodels=pk_sub_base, point_ents=[pk_st, pk_kgate],
            )
            self.assertEqual(vprofile.profile(str(p_pk_only), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [])
            p_pk_safe = pathlib.Path(tmp) / 'pk_with_closet.bsp'
            _write_synthetic_sp_bsp(
                p_pk_safe, room=(0.0, 0.0, 0.0, 768.0, 640.0, 256.0),
                world_boxes=pk_boxes, submodels=pk_sub_base + [pk_opt_door],
                point_ents=[pk_st, pk_kharm, pk_kgate],
            )
            self.assertEqual(vprofile.profile(str(p_pk_safe), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [])

            # 10) Same-wired same-color keys separated across a removable bridge:
            #     H (plain key A) --br--> M (plain key B) --br--> R (killtarget='br') --silver D2--> T
            #     (fires 'gate', teleports back to H) -> gate -> silver D3 -> exit.
            bp_boxes = [
                # Hub H, middle island M, right rooms R+T, and north wing floor slabs (top at z=256)
                (0.0, 0.0, 0.0, 320.0, 640.0, 256.0),
                (512.0, 0.0, 0.0, 704.0, 256.0, 256.0),
                (896.0, 0.0, 0.0, 1408.0, 256.0, 256.0),
                # Solid filler north of south corridor east of H
                (320.0, 256.0, 0.0, 1408.0, 640.0, 512.0),
                # Wall + silver door D2 at x=1120..1152 (opening y=64..192, z=256..384)
                (1120.0, 0.0, 256.0, 1152.0, 64.0, 512.0),
                (1120.0, 192.0, 256.0, 1152.0, 256.0, 512.0),
                (1120.0, 64.0, 384.0, 1152.0, 192.0, 512.0),
                # Wall + gate at y=256..288 (opening x=96..224, z=256..384)
                (0.0, 256.0, 256.0, 96.0, 288.0, 512.0),
                (224.0, 256.0, 256.0, 320.0, 288.0, 512.0),
                (96.0, 256.0, 384.0, 224.0, 288.0, 512.0),
                # Wall + silver door D3 at y=448..480 (opening x=96..224, z=256..384)
                (0.0, 448.0, 256.0, 96.0, 480.0, 512.0),
                (224.0, 448.0, 256.0, 320.0, 480.0, 512.0),
                (96.0, 448.0, 384.0, 224.0, 480.0, 512.0),
            ]
            bp_subs_nokill = [
                dict(classname='func_door', box=(320.0, 64.0, 240.0, 512.0, 192.0, 256.0),
                     keys={'targetname': 'br', 'wait': '-1', 'angle': '90'}),
                dict(classname='func_door', box=(704.0, 64.0, 240.0, 896.0, 192.0, 256.0),
                     keys={'targetname': 'br', 'wait': '-1', 'angle': '90'}),
                dict(classname='func_door', box=(1120.0, 64.0, 256.0, 1152.0, 192.0, 384.0),
                     keys={'spawnflags': '16', 'angle': '-1'}),
                dict(classname='trigger_once', box=(1200.0, 0.0, 256.0, 1232.0, 256.0, 384.0),
                     keys={'target': 'gate'}),
                dict(classname='trigger_teleport', box=(1312.0, 64.0, 256.0, 1376.0, 192.0, 384.0),
                     keys={'target': 'ret_h'}),
                dict(classname='func_door', box=(96.0, 256.0, 256.0, 224.0, 288.0, 384.0),
                     keys={'targetname': 'gate', 'wait': '-1', 'angle': '-1'}),
                dict(classname='func_door', box=(96.0, 448.0, 256.0, 224.0, 480.0, 384.0),
                     keys={'spawnflags': '16', 'angle': '-1'}),
                dict(classname='trigger_changelevel', box=(120.0, 528.0, 256.0, 200.0, 608.0, 384.0),
                     keys={'map': 'e1m2'}),
            ]
            bp_kill = dict(classname='trigger_once', box=(928.0, 0.0, 256.0, 960.0, 256.0, 384.0),
                           keys={'killtarget': 'br'})
            bp_base_ents = [
                {'classname': 'info_player_start', 'origin': '64 128 280'},
                {'classname': 'info_teleport_destination', 'origin': '160 128 280', 'targetname': 'ret_h'},
            ]
            bp_kA = {'classname': 'item_key1', 'origin': '240 128 288'}
            bp_kB = {'classname': 'item_key1', 'origin': '608 128 288'}
            bp_spare = {'classname': 'item_key1', 'origin': '160 368 288'}
            for nm_, korder_ in (('bp_a_first', [bp_kA, bp_kB]), ('bp_b_first', [bp_kB, bp_kA])):
                p_bp = pathlib.Path(tmp) / f'{nm_}.bsp'
                _write_synthetic_sp_bsp(
                    p_bp, room=(0.0, 0.0, 0.0, 1408.0, 640.0, 512.0), world_boxes=bp_boxes,
                    submodels=bp_subs_nokill + [bp_kill], point_ents=bp_base_ents + korder_,
                )
                probs_bp = vprofile.profile(str(p_bp), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
                self.assertTrue(
                    any('wrong-order silver-key stranding' in pr and 'picking up' in pr and 'one key per color' in pr
                        for pr in probs_bp),
                    (nm_, probs_bp),
                )
                self.assertFalse(
                    any('return-trip stranding' in pr for pr in probs_bp),
                    (nm_, probs_bp),
                )
            for nm_, subs_, korder_ in (
                ('bp_nokill_a', bp_subs_nokill, [bp_kA, bp_kB]),
                ('bp_nokill_b', bp_subs_nokill, [bp_kB, bp_kA]),
                ('bp_spare_a', bp_subs_nokill + [bp_kill], [bp_kA, bp_kB, bp_spare]),
                ('bp_spare_b', bp_subs_nokill + [bp_kill], [bp_kB, bp_kA, bp_spare]),
            ):
                p_bp_c = pathlib.Path(tmp) / f'{nm_}.bsp'
                _write_synthetic_sp_bsp(
                    p_bp_c, room=(0.0, 0.0, 0.0, 1408.0, 640.0, 512.0), world_boxes=bp_boxes,
                    submodels=subs_, point_ents=bp_base_ents + korder_,
                )
                self.assertEqual(
                    vprofile.profile(str(p_bp_c), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'],
                    [],
                    nm_,
                )

    def test_bsp_sp_runoff_drop_through_midair_trigger_with_landing_validation(self):
        # Upper start ledge x=0..256 at z=384 drops 384u (> drop_lo=64) into lower room x=256..768 at z=0;
        # gated door at x=768..800 and exit at x=896..992.
        base_world = [
            (0.0, 0.0, 0.0, 256.0, 256.0, 384.0),
            (768.0, 0.0, 0.0, 800.0, 64.0, 512.0),
            (768.0, 192.0, 0.0, 800.0, 256.0, 512.0),
            (768.0, 64.0, 128.0, 800.0, 192.0, 512.0),
        ]
        base_subs = [
            dict(classname='func_door', box=(768.0, 64.0, 0.0, 800.0, 192.0, 128.0),
                 keys={'targetname': 'gate', 'wait': '-1', 'angle': '-1'}),
            dict(classname='trigger_changelevel', box=(896.0, 64.0, 0.0, 992.0, 192.0, 128.0),
                 keys={'map': 'e1m2'}),
        ]
        base_ents = [{'classname': 'info_player_start', 'origin': '224 128 408'}]
        ret_tele_sub = dict(classname='trigger_teleport', box=(640.0, 176.0, 0.0, 704.0, 240.0, 96.0),
                            keys={'target': 'ret'})
        ret_tele_ent = {'classname': 'info_teleport_destination', 'origin': '128 128 408', 'targetname': 'ret'}

        with tempfile.TemporaryDirectory() as tmp:
            # 1) Mid-air trigger 96u (x=352..416) and 128u (x=384..448) out from ledge with NO return path ->
            #    flags one-way drop bypass (not never-unlocked / exit-unreachable).
            for label, x0, x1 in (('t96', 352.0, 416.0), ('t128', 384.0, 448.0)):
                p = pathlib.Path(tmp) / f'{label}_noret.bsp'
                _write_synthetic_sp_bsp(
                    p, room=(0.0, 0.0, 0.0, 1024.0, 256.0, 576.0), world_boxes=base_world,
                    submodels=base_subs + [
                        dict(classname='trigger_once', box=(x0, 0.0, 128.0, x1, 256.0, 224.0), keys={'target': 'gate'}),
                    ],
                    point_ents=base_ents,
                )
                probs = vprofile.profile(str(p), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
                self.assertTrue(any('one-way drop bypasses required trigger_once' in pr for pr in probs), (label, probs))
                self.assertFalse(any('never unlocked' in pr or 'exit trigger_changelevel is unreachable' in pr for pr in probs), (label, probs))

                # 2) Same mid-air triggers WITH return teleporter -> genuinely finishable!
                p_ret = pathlib.Path(tmp) / f'{label}_ret.bsp'
                _write_synthetic_sp_bsp(
                    p_ret, room=(0.0, 0.0, 0.0, 1024.0, 256.0, 576.0), world_boxes=base_world,
                    submodels=base_subs + [
                        dict(classname='trigger_once', box=(x0, 0.0, 128.0, x1, 256.0, 224.0), keys={'target': 'gate'}),
                        ret_tele_sub,
                    ],
                    point_ents=base_ents + [ret_tele_ent],
                )
                self.assertEqual(vprofile.profile(str(p_ret), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [], label)

            # 3) Mid-air trigger with func_plat return on a 192u drop (> drop_lo=64) -> passes cleanly!
            p_plat = pathlib.Path(tmp) / 'plat_ret.bsp'
            _write_synthetic_sp_bsp(
                p_plat, room=(0.0, 0.0, 0.0, 1024.0, 256.0, 384.0),
                world_boxes=[
                    (0.0, 0.0, 0.0, 256.0, 256.0, 192.0),
                    (768.0, 0.0, 0.0, 800.0, 64.0, 384.0),
                    (768.0, 192.0, 0.0, 800.0, 256.0, 384.0),
                    (768.0, 64.0, 128.0, 800.0, 192.0, 384.0),
                ],
                submodels=base_subs + [
                    dict(classname='trigger_once', box=(352.0, 0.0, 64.0, 416.0, 128.0, 128.0), keys={'target': 'gate'}),
                    dict(classname='func_plat', box=(256.0, 160.0, 176.0, 352.0, 256.0, 192.0),
                         keys={'height': '192', 'speed': '150'}),
                ],
                point_ents=[{'classname': 'info_player_start', 'origin': '128 128 216'}],
            )
            self.assertEqual(vprofile.profile(str(p_plat), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [])

            # 4) Full-width drop-room trigger (control) -> unavoidable, no softlock
            p_full = pathlib.Path(tmp) / 'full_noret.bsp'
            _write_synthetic_sp_bsp(
                p_full, room=(0.0, 0.0, 0.0, 1024.0, 256.0, 576.0), world_boxes=base_world,
                submodels=base_subs + [
                    dict(classname='trigger_once', box=(256.0, 0.0, 128.0, 768.0, 256.0, 224.0), keys={'target': 'gate'}),
                ],
                point_ents=base_ents,
            )
            self.assertEqual(vprofile.profile(str(p_full), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [])

            # 5) 200u out (x=456..520): unreachable at g=800, reachable at low gravity g=200
            p_far = pathlib.Path(tmp) / 'far_ret.bsp'
            _write_synthetic_sp_bsp(
                p_far, room=(0.0, 0.0, 0.0, 1024.0, 256.0, 576.0), world_boxes=base_world,
                submodels=base_subs + [
                    dict(classname='trigger_once', box=(456.0, 0.0, 128.0, 520.0, 256.0, 224.0), keys={'target': 'gate'}),
                    ret_tele_sub,
                ],
                point_ents=base_ents + [ret_tele_ent],
            )
            probs_far_800 = vprofile.profile(str(p_far), mode='sp', map_json=False, gravity=800.0, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs_far_800), probs_far_800)
            self.assertEqual(
                vprofile.profile(str(p_far), mode='sp', map_json=False, gravity=200.0, check_only=True)['_check']['sp_problems'],
                [],
            )

            # 6) Landing-floor & path obstructions preserve softlock detection:
            #    (a) lava pit directly beneath trigger
            p_lava = pathlib.Path(tmp) / 'lava.bsp'
            _write_synthetic_sp_bsp(
                p_lava, room=(0.0, 0.0, 0.0, 1024.0, 256.0, 576.0), world_boxes=base_world,
                lava_boxes=[(256.0, 0.0, 0.0, 512.0, 256.0, 64.0)],
                submodels=base_subs + [
                    dict(classname='trigger_once', box=(352.0, 0.0, 128.0, 416.0, 256.0, 224.0), keys={'target': 'gate'}),
                ],
                point_ents=base_ents,
            )
            probs_lava = vprofile.profile(str(p_lava), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs_lava), probs_lava)

            #    (b) lethal trigger_hurt directly beneath trigger
            p_hurt = pathlib.Path(tmp) / 'hurt.bsp'
            _write_synthetic_sp_bsp(
                p_hurt, room=(0.0, 0.0, 0.0, 1024.0, 256.0, 576.0), world_boxes=base_world,
                submodels=base_subs + [
                    dict(classname='trigger_once', box=(352.0, 0.0, 128.0, 416.0, 256.0, 224.0), keys={'target': 'gate'}),
                    dict(classname='trigger_hurt', box=(320.0, 0.0, 0.0, 448.0, 256.0, 64.0), keys={'dmg': '1000'}),
                ],
                point_ents=base_ents,
            )
            probs_hurt = vprofile.profile(str(p_hurt), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs_hurt), probs_hurt)

            #    (c) beam blocking horizontal run-off
            p_beam = pathlib.Path(tmp) / 'beam.bsp'
            _write_synthetic_sp_bsp(
                p_beam, room=(0.0, 0.0, 0.0, 1024.0, 256.0, 576.0),
                world_boxes=base_world + [(304.0, 0.0, 384.0, 320.0, 256.0, 576.0)],
                submodels=base_subs + [
                    dict(classname='trigger_once', box=(352.0, 0.0, 128.0, 416.0, 256.0, 224.0), keys={'target': 'gate'}),
                    ret_tele_sub,
                ],
                point_ents=base_ents + [ret_tele_ent],
            )
            probs_beam = vprofile.profile(str(p_beam), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs_beam), probs_beam)

            #    (d) sealed dead pit (gate + exit on upper ledge, no way back up) -> softlock;
            #        control with return teleporter passes cleanly!
            dp_world = [
                (0.0, 0.0, 0.0, 384.0, 256.0, 384.0),
                (128.0, 0.0, 384.0, 160.0, 64.0, 512.0),
                (128.0, 192.0, 384.0, 160.0, 256.0, 512.0),
            ]
            dp_subs = [
                dict(classname='func_door', box=(128.0, 64.0, 384.0, 160.0, 192.0, 512.0),
                     keys={'targetname': 'gate', 'wait': '-1', 'angle': '-1'}),
                dict(classname='trigger_changelevel', box=(16.0, 64.0, 384.0, 96.0, 192.0, 480.0),
                     keys={'map': 'e1m2'}),
                dict(classname='trigger_once', box=(480.0, 0.0, 128.0, 544.0, 256.0, 224.0),
                     keys={'target': 'gate'}),
            ]
            p_dp = pathlib.Path(tmp) / 'deadpit.bsp'
            _write_synthetic_sp_bsp(
                p_dp, room=(0.0, 0.0, 0.0, 1024.0, 256.0, 576.0), world_boxes=dp_world,
                submodels=dp_subs, point_ents=base_ents,
            )
            probs_dp = vprofile.profile(str(p_dp), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs_dp), probs_dp)

            p_dp_ret = pathlib.Path(tmp) / 'deadpit_ret.bsp'
            _write_synthetic_sp_bsp(
                p_dp_ret, room=(0.0, 0.0, 0.0, 1024.0, 256.0, 576.0), world_boxes=dp_world,
                submodels=dp_subs + [
                    dict(classname='trigger_teleport', box=(800.0, 160.0, 0.0, 864.0, 224.0, 96.0), keys={'target': 'ret'}),
                ],
                point_ents=base_ents + [{'classname': 'info_teleport_destination', 'origin': '224 128 408', 'targetname': 'ret'}],
            )
            self.assertEqual(vprofile.profile(str(p_dp_ret), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [])
            #        dead-pit trigger re-fired by its own target (self targetname / relay back) -> still softlock
            for nm, t_keys, x_ents in (
                ('self_tn', {'target': 'gate', 'targetname': 'gate'}, []),
                ('relay_back', {'target': 'gate', 'targetname': 'tt'},
                 [{'classname': 'trigger_relay', 'origin': '224 32 424', 'targetname': 'gate', 'target': 'tt'}]),
            ):
                p_boot = pathlib.Path(tmp) / f'deadpit_{nm}.bsp'
                _write_synthetic_sp_bsp(
                    p_boot, room=(0.0, 0.0, 0.0, 1024.0, 256.0, 576.0), world_boxes=dp_world,
                    submodels=dp_subs[:2] + [
                        dict(classname='trigger_once', box=(480.0, 0.0, 128.0, 544.0, 256.0, 224.0), keys=t_keys),
                    ],
                    point_ents=base_ents + x_ents,
                )
                probs_boot = vprofile.profile(str(p_boot), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
                self.assertTrue(any('exit trigger_changelevel is unreachable' in pr for pr in probs_boot), (nm, probs_boot))

            # 7) Combined with multi-key order search (_sp_order_search_bsp): return path passes cleanly,
            #    no return path reports accurate one-way drop bypass (not false ordered stranding).
            mk_world = [
                (0.0, 0.0, 0.0, 256.0, 256.0, 384.0),        # upper start ledge z=384
                (768.0, 0.0, 0.0, 800.0, 64.0, 512.0),       # gate divider south
                (768.0, 192.0, 0.0, 800.0, 256.0, 512.0),    # gate divider north
                (768.0, 64.0, 128.0, 800.0, 192.0, 512.0),   # gate header
                (1024.0, 0.0, 0.0, 1056.0, 64.0, 512.0),     # exit silver door divider south
                (1024.0, 192.0, 0.0, 1056.0, 256.0, 512.0),  # exit silver door divider north
                (1024.0, 64.0, 128.0, 1056.0, 192.0, 512.0),
                (800.0, 256.0, 0.0, 864.0, 288.0, 512.0),    # side silver door wall west
                (960.0, 256.0, 0.0, 1024.0, 288.0, 512.0),   # side silver door wall east
                (864.0, 256.0, 128.0, 960.0, 288.0, 512.0),
                (0.0, 256.0, 0.0, 800.0, 448.0, 576.0),      # solid north filler west of alcove
                (1024.0, 256.0, 0.0, 1280.0, 448.0, 576.0),  # solid north filler east of alcove
            ]
            mk_subs = [
                dict(classname='func_door', box=(768.0, 64.0, 0.0, 800.0, 192.0, 128.0),
                     keys={'targetname': 'gate', 'wait': '-1', 'angle': '-1'}),
                dict(classname='func_door', box=(1024.0, 64.0, 0.0, 1056.0, 192.0, 128.0),
                     keys={'spawnflags': '16', 'angle': '-1'}),
                dict(classname='func_door', box=(864.0, 256.0, 0.0, 960.0, 288.0, 128.0),
                     keys={'spawnflags': '16', 'angle': '-1'}),
                dict(classname='trigger_changelevel', box=(1152.0, 64.0, 0.0, 1248.0, 192.0, 128.0),
                     keys={'map': 'e1m2'}),
                dict(classname='trigger_once', box=(352.0, 0.0, 128.0, 416.0, 256.0, 224.0),
                     keys={'target': 'gate'}),
            ]
            mk_ents = [
                {'classname': 'info_player_start', 'origin': '128 128 408'},
                {'classname': 'item_key1', 'origin': '192 128 416'},
                {'classname': 'item_key1', 'origin': '560 128 32'},
            ]
            p_mk_ret = pathlib.Path(tmp) / 'mk_ret.bsp'
            _write_synthetic_sp_bsp(
                p_mk_ret, room=(0.0, 0.0, 0.0, 1280.0, 448.0, 576.0), world_boxes=mk_world,
                submodels=mk_subs + [ret_tele_sub], point_ents=mk_ents + [ret_tele_ent],
            )
            self.assertEqual(vprofile.profile(str(p_mk_ret), mode='sp', map_json=False, check_only=True)['_check']['sp_problems'], [])

            p_mk_noret = pathlib.Path(tmp) / 'mk_noret.bsp'
            _write_synthetic_sp_bsp(
                p_mk_noret, room=(0.0, 0.0, 0.0, 1280.0, 448.0, 576.0), world_boxes=mk_world,
                submodels=mk_subs, point_ents=mk_ents,
            )
            probs_mk_noret = vprofile.profile(str(p_mk_noret), mode='sp', map_json=False, check_only=True)['_check']['sp_problems']
            self.assertTrue(any('one-way drop bypasses required trigger_once' in pr for pr in probs_mk_noret), probs_mk_noret)
            self.assertFalse(any('ordered progression stranding' in pr for pr in probs_mk_noret), probs_mk_noret)


class TestCollideCmpSpRuntimeInventory(unittest.TestCase):
    def test_runtime_inventory_covers_sp_movers_triggers_monsters_and_keys(self):
        layout = """
carve((-512, -256, 512, 256), 0, 256, 'blue', sym=False)
player_start(-384, 0, 0)
key('silver', -256, 0, 0)
door((0, -64, 32, 64), 0, 128, angle=-1, key='silver', sym=False)
secret_door((-128, 240, -64, 256), 0, 128, angle=90, sym=False)
button((64, 240, 96, 256), 32, 64, angle=90, target='rel1', sym=False)
trigger_once((-192, -64, -128, 64), 0, 128, target='rel1')
trigger_relay(0, 0, 64, targetname='rel1', target='cnt1')
trigger_counter(32, 0, 64, count=2, targetname='cnt1', killtarget='hurt1')
trigger_secret((-128, 176, -64, 224), 0, 128)
trigger_hurt((192, -192, 256, -128), 0, 64, dmg=15, targetname='hurt1')
trigger_changelevel((384, -64, 448, 64), 0, 128, next_map='e1m2')
monster('monster_ogre', 256, 0, 0, ambush=True)
"""
        with tempfile.TemporaryDirectory() as tmp:
            ns = _load_sp_template(mode='sp', layout_src=layout)
            first, _, _ = _build_and_dump(ns, tmp, 'sp_first')
            inv = collide_cmp.runtime_entities(first)
            classes = {rec[0] for rec in inv}
            expected = {
                'func_door', 'func_door_secret', 'func_button',
                'trigger_once', 'trigger_relay', 'trigger_counter',
                'trigger_secret', 'trigger_hurt', 'trigger_changelevel',
                'monster_ogre', 'item_key1',
            }
            self.assertTrue(expected.issubset(classes), f'missing: {expected - classes}')
            self.assertNotIn('info_player_start', classes)

            # Ordinary retexturing of SP brush movers/triggers leaves inventory identical
            retex = pathlib.Path(tmp) / 'sp_retex.map'
            retex.write_text(first.read_text().replace('bk_trim', 'bk_base'))
            self.assertEqual(collide_cmp.runtime_entities(first), collide_cmp.runtime_entities(retex))

            # Changing monster ambush/skill flag or trigger_changelevel map surfaces RUNTIME DECLARATIONS CHANGED
            altered = pathlib.Path(tmp) / 'sp_altered.map'
            altered.write_text(first.read_text().replace('"map" "e1m2"', '"map" "e1m3"'))
            buf = io.StringIO()
            with redirect_stdout(buf):
                collide_cmp.report_runtime(first, altered)
            self.assertIn('RUNTIME DECLARATIONS CHANGED: +1/-1', buf.getvalue())
            self.assertIn('trigger_changelevel +1/-1', buf.getvalue())

    def test_runtime_inventory_tracks_func_wall_and_excludes_func_illusionary(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = pathlib.Path(tmp) / 'a.map'
            b = pathlib.Path(tmp) / 'b.map'
            base = (
                '{\n"classname" "worldspawn"\n}\n'
                '{\n"classname" "info_player_start"\n"origin" "0 0 24"\n}\n'
            )
            a.write_text(base + '{\n"classname" "func_illusionary"\n}\n')
            b.write_text(base + '{\n"classname" "func_wall"\n"targetname" "w1"\n}\n'
                         '{\n"classname" "path_corner"\n"targetname" "p1"\n}\n')
            self.assertEqual(len(collide_cmp.runtime_entities(a)), 0)
            classes_b = {rec[0] for rec in collide_cmp.runtime_entities(b)}
            self.assertEqual(classes_b, {'func_wall', 'path_corner'})


class TestCheckSpItemSkillSwaps(unittest.TestCase):
    def test_disjoint_skill_item_swap_allowed_but_shared_skill_overlap_flagged(self):
        layout = """
carve((-256, -128, 256, 128), 0, 160, 'blue', sym=False)
player_start(-192, 0, 0)
trigger_changelevel((160, -64, 224, 64), 0, 128, next_map='e1m2')
"""
        disjoint_items = """
item('item_armor2', 0, 0, 0, sym=False, skills=('easy', 'normal'))
item('item_armor1', 0, 0, 0, sym=False, skills=('hard',))
"""
        shared_items = """
item('item_armor2', 0, 0, 0, sym=False, skills=('easy', 'normal'))
item('item_armor1', 0, 0, 0, sym=False, skills=('normal', 'hard'))
"""
        ns_ok = _load_sp_template(mode='sp', layout_src=layout, items_src=disjoint_items, bounds='auto')
        d_ok = _dump_template_data(ns_ok)
        res_ok = check.check_map(d_ok, mode='sp', quiet=True)
        self.assertEqual(res_ok['item_problems'], [])

        ns_bad = _load_sp_template(mode='sp', layout_src=layout, items_src=shared_items, bounds='auto')
        d_bad = _dump_template_data(ns_bad)
        res_bad = check.check_map(d_bad, mode='sp', quiet=True)
        self.assertTrue(
            any('items overlap' in p for p in res_bad['item_problems']),
            f'expected items overlap on shared skill, got {res_bad["item_problems"]}',
        )

        # In arena mode, QuakeWorld DM ignores SP skill flags so co-located items still flag
        res_arena = check.check_map(d_ok, mode='arena', quiet=True)
        self.assertTrue(
            any('items overlap' in p for p in res_arena['item_problems']),
            f'expected arena overlap warning, got {res_arena["item_problems"]}',
        )

    def test_sp_dm_hybrid_item_overlap_enforces_not_deathmatch_2048(self):
        dm_layout = """
carve((-256, -128, 256, 128), 0, 160, 'blue', sym=False)
player_start(-192, 0, 0)
spawn(-128, 64, 0, 0, 'dm1', sym=False)
trigger_changelevel((160, -64, 224, 64), 0, 128, next_map='e1m2')
"""
        pure_sp_layout = """
carve((-256, -128, 256, 128), 0, 160, 'blue', sym=False)
player_start(-192, 0, 0)
trigger_changelevel((160, -64, 224, 64), 0, 128, next_map='e1m2')
"""
        # 1. Hybrid SP+DM map: disjoint-skill swaps lacking 2048 both spawn in deathmatch > 0
        disjoint_no_2048 = """
item('item_armor2', 0, 0, 0, sym=False, skills=('easy', 'normal'))
item('item_armor1', 0, 0, 0, sym=False, skills=('hard',))
item('item_shells', 64, 0, 0, flags=1, sym=False, skills=('easy', 'normal'))
item('item_shells', 64, 0, 0, flags=0, sym=False, skills=('hard',))
"""
        res_dm_bad = check.check_map(_build_sp_json(dm_layout, disjoint_no_2048), mode='sp', quiet=True)
        dm_ov = [p for p in res_dm_bad['item_problems'] if 'items overlap in deathmatch' in p]
        self.assertEqual(len(dm_ov), 2, res_dm_bad['item_problems'])
        self.assertTrue(any('YA' in p and 'GA' in p and '2048' in p for p in dm_ov), dm_ov)
        self.assertTrue(any('(64, 0, 0)' in p and '2048' in p for p in dm_ov), dm_ov)

        # Same disjoint-skill swaps pass cleanly on a pure SP map (no info_player_deathmatch)
        res_pure = check.check_map(_build_sp_json(pure_sp_layout, disjoint_no_2048), mode='sp', quiet=True)
        self.assertEqual(res_pure['item_problems'], [])

        # 2. Setting not_dm=True (spawnflag 2048) on one item per pair resolves the DM overlap
        one_2048 = """
item('item_armor2', 0, 0, 0, sym=False, skills=('easy', 'normal'))
item('item_armor1', 0, 0, 0, sym=False, skills=('hard',), not_dm=True)
item('item_shells', 64, 0, 0, flags=1, sym=False, skills=('easy', 'normal'), not_dm=True)
item('item_shells', 64, 0, 0, flags=0, sym=False, skills=('hard',))
"""
        res_one = check.check_map(_build_sp_json(dm_layout, one_2048), mode='sp', quiet=True)
        self.assertEqual(res_one['item_problems'], [])

        # 3. Setting not_dm=True on both items is also clean
        both_2048 = """
item('item_armor2', 0, 0, 0, sym=False, skills=('easy', 'normal'), not_dm=True)
item('item_armor1', 0, 0, 0, sym=False, skills=('hard',), not_dm=True)
"""
        res_both = check.check_map(_build_sp_json(dm_layout, both_2048), mode='sp', quiet=True)
        self.assertEqual(res_both['item_problems'], [])

        # 4. SP-only (2048) + DM-only (1792 = 256|512|1024) at same spot is disjoint in both SP and DM
        sp_dm_swap = """
item('item_armor1', 0, 0, 0, sym=False, not_dm=True)
item('item_armor2', 0, 0, 0, sym=False, not_easy=True, not_normal=True, not_hard=True)
"""
        res_swap = check.check_map(_build_sp_json(dm_layout, sp_dm_swap), mode='sp', quiet=True)
        self.assertEqual(res_swap['item_problems'], [])

        # 5. Two DM-only items (1792 + 1792) or all-skill (0) + DM-only (1792) overlap in deathmatch
        dm_only_pair = """
item('item_armor2', 0, 0, 0, sym=False, not_easy=True, not_normal=True, not_hard=True)
item('item_armor1', 0, 0, 0, sym=False, not_easy=True, not_normal=True, not_hard=True)
item('item_shells', 64, 0, 0, sym=False)
item('item_rockets', 64, 0, 0, sym=False, not_easy=True, not_normal=True, not_hard=True)
"""
        res_dm_only = check.check_map(_build_sp_json(dm_layout, dm_only_pair), mode='sp', quiet=True)
        dm_only_ov = [p for p in res_dm_only['item_problems'] if 'items overlap in deathmatch' in p]
        self.assertEqual(len(dm_only_ov), 2, res_dm_only['item_problems'])

        # 6. Shared-skill overlap on an SP+DM map is reported once (not duplicated for DM)
        shared_dm = """
item('item_armor2', 0, 0, 0, sym=False, skills=('easy', 'normal'))
item('item_armor1', 0, 0, 0, sym=False, skills=('normal', 'hard'))
"""
        res_shared = check.check_map(_build_sp_json(dm_layout, shared_dm), mode='sp', quiet=True)
        ov_msgs = [p for p in res_shared['item_problems'] if 'items overlap' in p]
        self.assertEqual(len(ov_msgs), 1, res_shared['item_problems'])
        self.assertNotIn('deathmatch', ov_msgs[0])

    def test_sp_dm_spawn_overlap_skips_not_deathmatch_items(self):
        dm_layout = """
carve((-256, -128, 256, 128), 0, 160, 'blue', sym=False)
player_start(-192, -64, 0)
spawn(0, 0, 0, 0, 'dm1', sym=False)
trigger_changelevel((160, -64, 224, 64), 0, 128, next_map='e1m2')
"""
        # Items with not_dm=True (spawnflag 2048) never spawn under deathmatch > 0,
        # so proximity to an info_player_deathmatch spawn must not flag in --mode sp.
        not_dm_near_spawn = """
key('silver', 32, 0, 0, not_dm=True)
item('item_armor1', -32, 0, 0, sym=False, skills=('hard',), not_dm=True)
"""
        res_ok = check.check_map(_build_sp_json(dm_layout, not_dm_near_spawn), mode='sp', quiet=True)
        self.assertEqual(res_ok['item_problems'], [])

        # Items lacking bit 2048 (all-skill or DM-only 1792) still spawn in DM and must flag.
        live_in_dm = """
key('silver', 32, 0, 0)
item('item_armor2', -32, 0, 0, sym=False, not_easy=True, not_normal=True, not_hard=True)
"""
        res_bad = check.check_map(_build_sp_json(dm_layout, live_in_dm), mode='sp', quiet=True)
        spawn_hits = [p for p in res_bad['item_problems'] if 'sits on spawn dm1' in p]
        self.assertEqual(len(spawn_hits), 2, res_bad['item_problems'])
        self.assertTrue(any('SKEY' in p for p in spawn_hits), spawn_hits)
        self.assertTrue(any('YA' in p for p in spawn_hits), spawn_hits)

    def test_sp_dm_hybrid_key_sigil_and_key_door_not_deathmatch_notes(self):
        def _make_layout(*, with_dm_spawn, with_2048):
            dm_line = "spawn(-288, 64, 0, 0, 'dm1', sym=False)" if with_dm_spawn else ""
            ndm_arg = ", not_dm=True" if with_2048 else ""
            door_sf = ", spawnflags=2048" if with_2048 else ""
            return f"""
carve((-384, -128, 0, 128), 0, 192, 'hub', sym=False)
carve((0, -64, 16, 64), 0, 128, 'hub', sym=False)
carve((16, -128, 192, 128), 0, 192, 'mid', sym=False)
carve((192, -64, 208, 64), 0, 128, 'mid', sym=False)
carve((208, -128, 384, 128), 0, 192, 'exit_rm', sym=False)
carve((-384, -256, -256, -128), 0, 192, 'side', sym=False)
carve((-336, -128, -288, -112), 0, 128, 'side', sym=False)
player_start(-288, 0, 0, 0)
{dm_line}
key('silver', -128, 0, 0{ndm_arg})
door((0, -64, 16, 64), 0, 128, angle=-1, key='silver', sym=False{ndm_arg})
key('gold', 96, 0, 0{ndm_arg})
door((192, -64, 208, 64), 0, 128, angle=-1, key='gold', sym=False{door_sf})
sigil(1, 256, 64, 0{ndm_arg})
# Regular unlocked door should never emit a deathmatch 2048 note
door((-336, -128, -288, -112), 0, 128, angle=-1, sym=False)
trigger_changelevel((304, -64, 368, 64), 0, 128, next_map='e1m2')
"""

        # Pure SP map (no info_player_deathmatch): no deathmatch notes
        res_pure = check.check_map(
            _build_sp_json(_make_layout(with_dm_spawn=False, with_2048=False)),
            mode='sp', quiet=True,
        )
        self.assertEqual(res_pure['sp_problems'], [])
        self.assertFalse(any(n.startswith('deathmatch:') for n in res_pure['sp_notes']), res_pure['sp_notes'])

        # Hybrid SP+DM map lacking 2048: advisory sp_notes for both keys, sigil, and both key doors
        res_warn = check.check_map(
            _build_sp_json(_make_layout(with_dm_spawn=True, with_2048=False)),
            mode='sp', quiet=True,
        )
        self.assertEqual(res_warn['sp_problems'], [])
        dm_notes = [n for n in res_warn['sp_notes'] if n.startswith('deathmatch:')]
        self.assertEqual(len(dm_notes), 5, dm_notes)
        self.assertTrue(any('item_key1' in n and '2048' in n for n in dm_notes), dm_notes)
        self.assertTrue(any('item_key2' in n and '2048' in n for n in dm_notes), dm_notes)
        self.assertTrue(any('item_sigil' in n and '2048' in n for n in dm_notes), dm_notes)
        self.assertTrue(any('silver-locked func_door' in n and '2048' in n for n in dm_notes), dm_notes)
        self.assertTrue(any('gold-locked func_door' in n and '2048' in n for n in dm_notes), dm_notes)

        # Hybrid SP+DM map with 2048 set on keys, sigil, and key-locked doors: clean
        res_clean = check.check_map(
            _build_sp_json(_make_layout(with_dm_spawn=True, with_2048=True)),
            mode='sp', quiet=True,
        )
        self.assertEqual(res_clean['sp_problems'], [])
        self.assertFalse(any(n.startswith('deathmatch:') for n in res_clean['sp_notes']), res_clean['sp_notes'])

    def test_sp_helpers_json_parity_bounds_fallback_and_lightweight_imports(self):
        import subprocess

        # 1. Tight auto-bounds in-memory builder matches full-grid _build_and_dump check_map output
        layout = """
carve((-256, -128, 256, 128), 0, 192, 'hall', sym=False)
player_start(-192, 0, 0, 0)
key('silver', -64, 0, 0)
door((0, -64, 16, 64), 0, 128, angle=-1, key='silver', sym=False)
trigger_changelevel((128, -64, 192, 64), 0, 128, next_map='e1m2')
"""
        fast_data = _build_sp_json(layout)
        self.assertLess(fast_data['NX'], 192)
        with tempfile.TemporaryDirectory() as tmp:
            ns_full = _load_sp_template(mode='sp', layout_src=layout)
            _, _, full_data = _build_and_dump(ns_full, tmp, 'parity')
        res_fast = check.check_map(fast_data, mode='sp', quiet=True)
        res_full = check.check_map(full_data, mode='sp', quiet=True)
        for key in ('problems', 'traps', 'pockets', 'mechanics', 'sp_problems', 'sp_notes', 'monster_problems', 'item_problems'):
            self.assertEqual(res_fast[key], res_full[key], key)

        # 2. Computed coordinates exceeding the inferred literal bucket fall back cleanly to full bounds
        dyn_layout = """
far = 16 * 60
carve((-far, -128, far, 128), 0, 192, 'long', sym=False)
player_start(-far + 64, 0, 0, 0)
trigger_changelevel((far - 128, -64, far - 64, 64), 0, 128, next_map='e1m2')
"""
        dyn_data = _build_sp_json(dyn_layout)
        self.assertEqual(dyn_data['NX'], 192)
        self.assertEqual(check.check_map(dyn_data, mode='sp', quiet=True)['sp_problems'], [])

        # 3. bounds='auto' with items_src=None accounts for default template/_items.py coords
        ns_default_items = _load_template(layout_src=layout, items_src=None, mode='sp', bounds='auto')
        self.assertEqual(ns_default_items['NX'], 192)

        # 4. Importing test_sp_verification stays decoupled from texcheck / render / PIL
        proc = subprocess.run(
            [
                sys.executable, '-c',
                (
                    f"import sys; sys.path.insert(0, {str(TESTS_DIR)!r}); "
                    "import test_sp_verification; "
                    "bad = [m for m in ('texcheck', 'render', 'PIL') if m in sys.modules]; "
                    "assert not bad, bad"
                ),
            ],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_sp_ammo_budget_per_skill_secrets_unusable_ammo_and_drops(self):
        import io
        from contextlib import redirect_stdout

        layout = """
carve((-384, -256, 384, 256), 0, 256, 'main', sym=False)
# Secret alcove 1: behind func_door_secret (no trigger_secret over deep items)
carve((384, -256, 576, -128), 0, 192, 'sec_door', sym=False)
secret_door((384, -256, 400, -128), 0, 160, angle=90, sym=False)
# Secret alcove 2: trigger_secret separated by a 16u wall (y=256..272) from main room
carve((-384, 272, -192, 384), 0, 192, 'sec_trig', sym=False)
carve((-320, 256, -256, 272), 0, 128, 'sec_link', sym=False)
trigger_secret((-384, 272, -192, 384), 0, 128)
player_start(-320, 0, 0, 0)
trigger_changelevel((288, -64, 352, 64), 0, 128, next_map='e1m2')

# Per-skill combat monsters + crucified zombie (excluded from HP)
monster('monster_army', -128, 0, 0)
monster('monster_ogre', 0, 0, 0)
monster('monster_enforcer', 0, 96, 0, skills=('normal', 'hard'))
monster('monster_hell_knight', 128, 96, 0, skills=('normal', 'hard'))
monster('monster_demon1', 128, -96, 0, skills=('hard',))
monster('monster_zombie', -368, 128, 0, angle=0, crucified=True)
"""
        items_src = """
# Main-path weapons, usable/unusable ammo, health, skill-swapped armor, and DM-only weapon
item('weapon_supershotgun', -256, -96, 0, sym=False)
item('weapon_grenadelauncher', -128, -96, 0, sym=False)
item('item_shells', -224, 208, 0, sym=False)     # main-path across 16u wall from trigger_secret
item('item_cells', -64, -96, 0, sym=False)       # unusable without non-secret LG
item('item_health', -256, 96, 0, flags=1, sym=False)   # 15 HP rotten
item('item_health', -192, 96, 0, flags=0, sym=False)   # 25 HP normal
item('item_armor1', -128, 96, 0, sym=False)
item('item_armor2', -64, 96, 0, skills=('easy', 'normal'), not_dm=True, sym=False)
item('item_armor1', -64, 96, 0, skills=('hard',), sym=False)
item('weapon_rocketlauncher', 64, -160, 0, not_easy=True, not_normal=True, not_hard=True, sym=False)

# Secret items: inside func_door_secret alcove (LG + MH) and inside trigger_secret (big rockets)
item('weapon_lightning', 496, -192, 0, sym=False)
item('item_health', 448, -192, 0, flags=2, sym=False)
item('item_rockets', -288, 320, 0, flags=1, sym=False)
"""
        data = _build_sp_json(layout, items_src=items_src)
        buf = io.StringIO()
        with redirect_stdout(buf):
            res = check.check_map(data, mode='sp', quiet=False)
        out_text = buf.getvalue()
        self.assertEqual(res['sp_problems'], [])
        self.assertIn('sp budget (standalone non-secret ammo; targets Normal 2.5-3.5x, Hard 1.8-2.5x):', out_text)

        budget = res['sp_budget']
        self.assertTrue(budget['has_combat_monsters'])
        self.assertEqual(budget['target_profile'], 'standalone')
        self.assertEqual(budget['secret_count'], 1)

        # Easy: army(30)+ogre(200)=230 HP; shells=25+5+20=50*28=1400 + GL 5*110=550 -> 1950 dmg
        sk_e = budget['skills']['easy']
        self.assertEqual((sk_e['monster_count'], sk_e['monster_hp']), (2, 230))
        self.assertEqual(sk_e['usable_dmg'], 1950)
        self.assertEqual(sk_e['ratio'], round(1950 / 230, 2))
        self.assertEqual(sk_e['unusable_ammo'], {'cells': 6})
        self.assertEqual(sk_e['health_ordinary'], 40)
        self.assertEqual(sk_e['health_mega'], 0)
        self.assertEqual(sk_e['armors'], ['GA', 'YA'])
        self.assertEqual(len(sk_e['secret_items']), 3)  # LG + MH behind secret door + R in trigger_secret

        # Normal: +enforcer(80)+hell_knight(250)=560 HP; ratio=3.48x [ok]; usable drops=5*28+2*110=360 (enforcer cells ignored!)
        sk_n = budget['skills']['normal']
        self.assertEqual((sk_n['monster_count'], sk_n['monster_hp']), (4, 560))
        self.assertEqual(sk_n['usable_dmg'], 1950)
        self.assertEqual(sk_n['ratio'], 3.48)
        self.assertEqual(sk_n['status'], 'ok')
        self.assertEqual(sk_n['usable_drop_dmg'], 360)
        self.assertEqual(sk_n['drop_ratio'], round(360 / 560, 2))

        # Hard: +demon1(300)=860 HP; ratio=2.27x [ok]; armor swaps YA -> GA
        sk_h = budget['skills']['hard']
        self.assertEqual((sk_h['monster_count'], sk_h['monster_hp']), (5, 860))
        self.assertEqual(sk_h['ratio'], 2.27)
        self.assertEqual(sk_h['status'], 'ok')
        self.assertEqual(sk_h['armors'], ['GA', 'GA'])

        # Unusable cells & func_door_secret-only items noted in sp_budget['notes'] without polluting sp_notes
        self.assertTrue(any('unusable non-secret ammo' in n and 'cells=6' in n for n in budget['notes']), budget['notes'])
        self.assertTrue(
            any('2 item(s) secret via func_door_secret only' in n and 'trigger_secret' in n for n in budget['notes']),
            budget['notes'],
        )
        self.assertFalse(any('ammo' in n for n in res['sp_notes']), res['sp_notes'])

        # Covering the func_door_secret alcove with a trigger_secret clears the door-only divergence note
        layout_covered = layout + "\ntrigger_secret((400, -256, 576, -128), 0, 128)\n"
        res_cov = check.check_map(_build_sp_json(layout_covered, items_src=items_src), mode='sp', quiet=True)
        self.assertFalse(
            any('func_door_secret only' in n for n in res_cov['sp_budget']['notes']),
            res_cov['sp_budget']['notes'],
        )

        # Direct unit checks: SG-only 24/shell rate, low/high/carryover bands & hint, and boss exclusion
        b_no_ssg = check.compute_sp_budget([('monster_demon1', 0)], [], target_profile='standalone')
        self.assertEqual(b_no_ssg['skills']['normal']['usable_dmg'], 25 * 24)  # 600 dmg / 300 HP = 2.00x
        self.assertEqual(b_no_ssg['skills']['normal']['ratio'], 2.0)
        self.assertEqual(b_no_ssg['skills']['normal']['status'], 'low')
        self.assertTrue(
            any('); hint: within Map 2+ carryover band' in n for n in b_no_ssg['notes']),
            b_no_ssg['notes'],
        )
        b_carry = check.compute_sp_budget([('monster_demon1', 0)], [], target_profile='carryover')
        self.assertEqual(b_carry['skills']['normal']['status'], 'ok')  # 2.00x inside 2.0-2.5x carryover
        self.assertEqual(b_carry['skills']['hard']['status'], 'ok')    # 2.00x inside 1.6-2.0x carryover

        # check_map(..., sp_budget_profile='carryover') & CLI --sp-budget-profile carryover
        layout_m2 = """
carve((-256, -128, 256, 128), 0, 192, 'hall', sym=False)
player_start(-192, 0, 0, 0)
monster('monster_demon1', 0, 0, 0)
trigger_changelevel((128, -64, 192, 64), 0, 128, next_map='e1m3')
"""
        d_m2 = _build_sp_json(layout_m2)
        res_m2_std = check.check_map(d_m2, mode='sp', quiet=True)
        self.assertEqual(res_m2_std['sp_budget']['skills']['normal']['status'], 'low')
        self.assertTrue(any('carryover band' in n for n in res_m2_std['sp_budget']['notes']))
        res_m2_car = check.check_map(d_m2, mode='sp', quiet=True, sp_budget_profile='carryover')
        self.assertEqual(res_m2_car['sp_budget']['target_profile'], 'carryover')
        self.assertEqual(res_m2_car['sp_budget']['skills']['normal']['status'], 'ok')
        self.assertEqual(res_m2_car['sp_budget']['notes'], [])
        with tempfile.TemporaryDirectory() as tmp:
            jpath = pathlib.Path(tmp) / 'm2.json'
            jpath.write_text(json.dumps(d_m2), encoding='utf-8')
            buf_cli = io.StringIO()
            with redirect_stdout(buf_cli):
                res_cli = check.main([str(jpath), '--mode', 'sp', '--sp-budget-profile', 'carryover'])
            self.assertEqual(res_cli['sp_budget']['target_profile'], 'carryover')
            self.assertIn('carryover non-secret ammo; targets Normal 2.0-2.5x, Hard 1.6-2.0x', buf_cli.getvalue())

        b_boss_only = check.compute_sp_budget([('monster_boss', 0), ('monster_oldone', 0)], [])
        self.assertFalse(b_boss_only['has_combat_monsters'])
        self.assertEqual(b_boss_only['skills']['normal']['boss_count'], 2)
        self.assertIsNone(b_boss_only['skills']['normal']['ratio'])
        self.assertEqual(b_boss_only['notes'], [])
        self.assertEqual(
            check.format_sp_budget(b_boss_only),
            ['sp budget: boss-only (mechanic kill), no weapon-ammo budget'],
        )

        # id1 ogre.qc alias monster_ogre_marksman counts as 200 HP and drops 2 rockets (no unknown warning)
        b_marksman = check.compute_sp_budget(
            [('monster_ogre_marksman', 0), ('monster_army', 0)],
            [('weapon_grenadelauncher', 0, 0, 0, 0, 'GL')],
        )
        self.assertEqual(b_marksman['skills']['normal']['monster_hp'], 230)
        self.assertEqual(b_marksman['skills']['normal']['unknown_monsters'], [])
        self.assertEqual(b_marksman['skills']['normal']['drop_ammo'], {'shells': 5, 'spikes': 0, 'rockets': 2, 'cells': 0})
        self.assertEqual(b_marksman['skills']['normal']['usable_drop_dmg'], 5 * 24 + 2 * 110)
        self.assertFalse(any('unrecognized monster' in n for n in b_marksman['notes']), b_marksman['notes'])

        b_unk = check.compute_sp_budget([('monster_custom_fiend', 256 | 512)], [])
        self.assertEqual(b_unk['skills']['normal']['unknown_monsters'], [])
        self.assertEqual(b_unk['skills']['hard']['unknown_monsters'], ['monster_custom_fiend'])
        self.assertEqual(
            b_unk['notes'],
            ['hard: unrecognized monster class(es) excluded from ammo HP: monster_custom_fiend'],
        )
        self.assertEqual(
            check.format_sp_budget(b_unk),
            ['sp budget: no recognized weapon-ammo monsters (unrecognized monster class(es))'],
        )

        # Unknown monster present on all skills collapses to a single note; boss + unknown avoids "boss-only"
        b_unk_all = check.compute_sp_budget([('monster_boss', 0), ('monster_custom_fiend', 0)], [])
        self.assertEqual(
            b_unk_all['notes'],
            ['unrecognized monster class(es) excluded from ammo HP: monster_custom_fiend'],
        )
        self.assertEqual(
            check.format_sp_budget(b_unk_all),
            ['sp budget: no recognized weapon-ammo monsters (boss + unrecognized monster class(es))'],
        )

        # On mixed maps, unrecognized-monster note precedes ratio notes that it explains
        b_mixed = check.compute_sp_budget([('monster_army', 0), ('monster_custom_fiend', 0)], [])
        self.assertGreaterEqual(len(b_mixed['notes']), 2)
        self.assertTrue(b_mixed['notes'][0].startswith('unrecognized monster class(es)'), b_mixed['notes'])
        self.assertIn('above standalone target', b_mixed['notes'][1])


if __name__ == '__main__':
    unittest.main()
