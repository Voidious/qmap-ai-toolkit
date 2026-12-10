"""Self-contained unit & regression tests for Quake 1 single-player entities and generator primitives
in template/ (_core.py, _itemh.py, _out.py):
- WORLDTYPE setting (0 medieval / 1 runic / 2 base)
- Explicit player_start() & optional coop_spawn()
- monster() with hull-1/hull-2 catalog, ambush (1), zombie crucified guard, skill spawnflags (256/512/1024/2048)
- Keys (item_key1 / item_key2) via key() and item() with z+32 origin & 6-tuple compatibility + ITEM_META
- Locked door() flags (Silver 16 / Gold 8) + start_open/dont_link/toggle + generic target/targetname/message/health/dmg
- Standalone button(), plat()/teleporter() targetname wiring, and secret_door() (func_door_secret)
- All 7 triggers (trigger_once, trigger_multiple, trigger_relay, trigger_counter, trigger_secret, trigger_hurt, trigger_changelevel)
- Target/targetname wiring end-to-end & wiring_warnings() diagnostics

Run from the repository root:
    python3 -m unittest discover -s tests -v
"""
import contextlib
import importlib.util
import io
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
QMAP_DIR = REPO_ROOT / 'qmap'
TEMPLATE_DIR = REPO_ROOT / 'template'
TESTS_DIR = pathlib.Path(__file__).resolve().parent
for _d in (str(QMAP_DIR), str(TESTS_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import check  # noqa: E402
import collide_cmp  # noqa: E402
import itemcheck  # noqa: E402
from test_primitives import _build_and_dump, _load_template, _parse_map_clean  # noqa: E402


def _load_sp_template(*, sym='none', worldtype=None, mode='sp', layout_src='', items_src=''):
    """Execute concatenated template with optional WORLDTYPE/MODE/SYM overrides."""
    core_src = (TEMPLATE_DIR / '_core.py').read_text(encoding='utf-8')
    core_src = core_src.replace("SYM = 'none'", f"SYM = '{sym}'", 1)
    core_src = core_src.replace("MODE = 'arena'", f"MODE = '{mode}'", 1)
    if worldtype is not None:
        core_src = core_src.replace("WORLDTYPE = 2", f"WORLDTYPE = {worldtype!r}", 1)
    itemh_src = (TEMPLATE_DIR / '_itemh.py').read_text(encoding='utf-8')
    out_src = (TEMPLATE_DIR / '_out.py').read_text(encoding='utf-8')
    ns = {'__name__': 'template_sp_test_mod'}
    combined = '\n'.join((core_src, layout_src, itemh_src, items_src, out_src))
    exec(compile(combined, '<template>', 'exec'), ns)
    return ns


def _entities_by_class(map_path):
    """Return dict classname -> list of (brushes, keys) parsed from a .map file."""
    out = {}
    for brushes, cls, keys in collide_cmp.entities(pathlib.Path(map_path).read_text(encoding='utf-8'), with_keys=True):
        out.setdefault(cls, []).append((brushes, keys))
    return out


class TestWorldtypeAndSpawns(unittest.TestCase):
    def test_worldtype_default_and_values(self):
        layout = "carve((-256, -256, 256, 256), 0, 256, 'room', sym=False)\nplayer_start(0, 0, 0, 90)\n"
        for wt in (0, 1, 2):
            with self.subTest(worldtype=wt), tempfile.TemporaryDirectory() as td:
                ns = _load_sp_template(worldtype=wt, layout_src=layout)
                mp, _, data = _build_and_dump(ns, td)
                ents = _entities_by_class(mp)
                self.assertEqual(ents['worldspawn'][0][1]['worldtype'], str(wt))
                self.assertEqual(data['worldtype'], wt)

        # Default remains 2 (base) for backward compatibility
        with tempfile.TemporaryDirectory() as td:
            ns = _load_template('none', layout_src=layout, items_src='')
            mp, _, data = _build_and_dump(ns, td)
            ents = _entities_by_class(mp)
            self.assertEqual(ents['worldspawn'][0][1]['worldtype'], '2')
            self.assertEqual(data['worldtype'], 2)

        # Invalid worldtype values rejected
        for bad in (-1, 3, '2', True):
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as td:
                ns = _load_sp_template(worldtype=bad, layout_src=layout)
                with self.assertRaises(ValueError):
                    _build_and_dump(ns, td)

    def test_player_start_overrides_fallback_and_coop_spawns(self):
        layout = """
carve((-384, -256, 384, 256), 0, 256, 'hall', sym=False)
spawn(200, 0, 0, 180, 'dm1', sym=False)
player_start(-200, 64, 0, 45)
coop_spawn(-200, -64, 0, 0)
coop_spawn(-128, -64, 0, 90)
"""
        with tempfile.TemporaryDirectory() as td:
            ns = _load_sp_template(layout_src=layout)
            mp, _, data = _build_and_dump(ns, td)
            ents = _entities_by_class(mp)
            self.assertEqual(len(ents['info_player_start']), 1)
            ps = ents['info_player_start'][0][1]
            self.assertEqual(ps['origin'], '-200 64 24')
            self.assertEqual(ps['angle'], '45')
            self.assertEqual(data['player_start'], [-200, 64, 0, 45])

            coops = [kv for _, kv in ents['info_player_coop']]
            self.assertEqual(len(coops), 2)
            self.assertEqual(coops[0]['origin'], '-200 -64 24')
            self.assertEqual(coops[0]['angle'], '0')
            self.assertEqual(coops[1]['origin'], '-128 -64 24')
            self.assertEqual(coops[1]['angle'], '90')
            self.assertEqual(len(data['coop_spawns']), 2)

            # Duplicate player_start() is rejected
            with self.assertRaises(ValueError):
                ns['player_start'](0, 0, 0, 0)

    def test_player_start_fallback_when_omitted_and_coop_symmetry(self):
        layout = """
carve((-384, -256, 384, 256), 0, 256, 'hall', sym=False)
spawn(128, 64, 0, 90, 'dm1', sym=False)
coop_spawn(128, -64, 0, 45, sym=True)
"""
        with tempfile.TemporaryDirectory() as td:
            ns = _load_sp_template(sym='mirror', layout_src=layout)
            mp, _, data = _build_and_dump(ns, td)
            ents = _entities_by_class(mp)
            self.assertEqual(ents['info_player_start'][0][1]['origin'], '128 64 24')
            self.assertIsNone(data['player_start'])
            coops = [kv for _, kv in ents['info_player_coop']]
            self.assertEqual(len(coops), 2)
            self.assertEqual(coops[1]['origin'], '-128 -64 24')
            self.assertEqual(coops[1]['angle'], '135')


class TestMonstersAndSkillFlags(unittest.TestCase):
    def test_monsters_ambush_skill_flags_and_hull_metadata(self):
        layout = """
carve((-512, -384, 512, 384), 0, 256, 'arena', sym=False)
player_start(-384, 0, 0, 0)
monster('monster_army', -128, 0, 0, angle=180)
monster('monster_ogre', 0, 128, 0, angle=270, ambush=True, not_easy=True)
monster('monster_shambler', 128, 0, 0, angle=180, skills=('hard',), not_dm=True, target='boss_dead')
monster('monster_demon1', 128, -128, 0, angle=90, spawnflags=SPAWNFLAG_NOT_NORMAL | SPAWNFLAG_NOT_HARD)
monster('monster_shalrath', 256, 128, 0, angle=180, ambush=True, skills=('normal', 'hard'))
monster('monster_zombie', -128, -128, 0, angle=0, crucified=True)
monster('monster_zombie', -192, -128, 0, angle=90, ambush=True)
monster('monster_wizard', 0, -128, 96, angle=90, ambush=True)
monster('monster_fish', 256, -128, 0, angle=180)
trigger_relay(0, 0, 64, targetname='boss_dead', message='Shambler defeated!')
"""
        with tempfile.TemporaryDirectory() as td:
            ns = _load_sp_template(layout_src=layout)
            mp, _, data = _build_and_dump(ns, td)
            self.assertEqual(data['wiring_warnings'], [])
            ents = _entities_by_class(mp)

            army = ents['monster_army'][0][1]
            self.assertEqual(army['origin'], '-128 0 24')
            self.assertEqual(army['angle'], '180')
            self.assertNotIn('spawnflags', army)

            ogre = ents['monster_ogre'][0][1]
            self.assertEqual(ogre['origin'], '0 128 24')
            self.assertEqual(int(ogre['spawnflags']), 1 | 256)

            shambler = ents['monster_shambler'][0][1]
            self.assertEqual(int(shambler['spawnflags']), 256 | 512 | 2048)
            self.assertEqual(shambler['target'], 'boss_dead')

            fiend = ents['monster_demon1'][0][1]
            self.assertEqual(int(fiend['spawnflags']), 512 | 1024)

            vore = ents['monster_shalrath'][0][1]
            self.assertEqual(int(vore['spawnflags']), 1 | 256)

            zombie_cruc = ents['monster_zombie'][0][1]
            self.assertEqual(int(zombie_cruc['spawnflags']), 1)
            zombie_ambush = ents['monster_zombie'][1][1]
            self.assertEqual(int(zombie_ambush['spawnflags']), 2)

            wizard = ents['monster_wizard'][0][1]
            self.assertEqual(wizard['origin'], '0 -128 120')
            self.assertEqual(int(wizard['spawnflags']), 1)

            by_cls = {m['classname']: m for m in data['monsters']}
            self.assertEqual(by_cls['monster_army']['hull'], 1)
            self.assertEqual(by_cls['monster_wizard']['hull'], 1)
            self.assertEqual(by_cls['monster_fish']['hull'], 1)
            self.assertEqual(by_cls['monster_ogre']['hull'], 2)
            self.assertEqual(by_cls['monster_shambler']['hull'], 2)
            self.assertEqual(by_cls['monster_demon1']['hull'], 2)
            self.assertEqual(by_cls['monster_shalrath']['hull'], 2)

    def test_monster_validation_errors(self):
        ns = _load_sp_template(layout_src="carve((-256,-256,256,256),0,256,'r',sym=False)")
        with self.assertRaises(ValueError):
            ns['monster']('monster_bogus', 0, 0, 0)
        with self.assertRaises(ValueError):
            ns['monster']('monster_zombie', 0, 0, 0, ambush=True, crucified=True)
        with self.assertRaises(ValueError):
            ns['monster']('monster_army', 0, 0, 0, crucified=True)
        with self.assertRaises(ValueError):
            ns['monster']('monster_ogre', 0, 0, 0, skills=())
        with self.assertRaises(ValueError):
            ns['monster']('monster_ogre', 0, 0, 0, skills=('nightmare',))
        with self.assertRaises(ValueError):
            ns['monster']('monster_ogre', 0, 0, 0, skills=('hard',), not_easy=True)
        with self.assertRaises(ValueError):
            ns['monster']('monster_ogre', 0, 0, 0, spawnflags=-1)


class TestKeysAndLockedDoors(unittest.TestCase):
    def test_keys_z32_origin_meta_and_item_compatibility(self):
        layout = """
carve((-512, -256, 512, 256), 0, 256, 'hall', sym=False)
player_start(-384, 0, 0, 0)
key('silver', -128, 0, 0, target='key_ambush', message='You got the silver key!')
trigger_relay(0, 0, 64, targetname='key_ambush', message='Ambush!')
"""
        items_src = """
item('item_key2', 128, 0, 0, sym=False, not_easy=True)
item('item_sigil', 256, 0, 0, flags=1, sym=False)
item('item_artifact_envirosuit', 256, 128, 0, sym=False)
item('item_health', 0, 128, 0, flags=2, sym=False, not_hard=True)
"""
        with tempfile.TemporaryDirectory() as td:
            ns = _load_sp_template(worldtype=1, layout_src=layout, items_src=items_src)
            mp, _, data = _build_and_dump(ns, td)
            self.assertEqual(data['wiring_warnings'], [])
            # Every items entry stays a strict 6-tuple (itemcheck.py compatibility)
            self.assertEqual(len(data['items']), 5)
            for row in data['items']:
                self.assertEqual(len(row), 6)

            ents = _entities_by_class(mp)
            k1 = ents['item_key1'][0][1]
            self.assertEqual(k1['origin'], '-128 0 32')
            self.assertEqual(k1['target'], 'key_ambush')
            self.assertEqual(k1['message'], 'You got the silver key!')

            k2 = ents['item_key2'][0][1]
            self.assertEqual(k2['origin'], '128 0 32')
            self.assertEqual(int(k2['spawnflags']), 256)

            sigil = ents['item_sigil'][0][1]
            self.assertEqual(sigil['origin'], '256 0 32')
            self.assertEqual(int(sigil['spawnflags']), 1)

            suit = ents['item_artifact_envirosuit'][0][1]
            self.assertEqual(suit['origin'], '256 128 32')

            mh = ents['item_health'][0][1]
            self.assertEqual(int(mh['spawnflags']), 2 | 1024)
            # Label keeps 'MH' even when skill bits are set
            mh_row = [row for row in data['items'] if row[0] == 'item_health'][0]
            self.assertEqual(mh_row[5], 'MH')

            # Verify itemcheck.py audit accepts the 6-tuple items JSON and settled origins
            edicts = []
            for idx, (cls, ix, iy, iz, _fl, _lb) in enumerate(data['items'], start=1):
                if cls in itemcheck.CORNER:
                    ox, oy, oz, mn = ix - 16, iy - 16, iz, '0 0 0'
                elif cls.startswith(('item_artifact', 'item_key', 'item_sigil')):
                    ox, oy, oz, mn = ix, iy, iz + 24, '-16 -16 -24'
                else:
                    ox, oy, oz, mn = ix, iy, iz, '-16 -16 0'
                edicts.append(
                    f"EDICT {idx}:\n"
                    f"classname {cls}\n"
                    f"origin '{ox} {oy} {oz}'\n"
                    f"mins '{mn}'\n"
                    f"solid 1\n"
                    f"touch item_touch()\n"
                )
            dump_path = pathlib.Path(td) / 'edicts.txt'
            dump_path.write_text('\n'.join(edicts), encoding='utf-8')
            report = itemcheck.audit(pathlib.Path(td) / 'testmap.json', dump_path)
            self.assertEqual(report['runtime_pickups'], 5)
            self.assertTrue(report['all_intended_floors'])

        # item_sigil requires exactly one episode bit (1/2/4/8); 0 or skill-only triggers QuakeC objerror/missing model
        ns_sig = _load_sp_template(layout_src="carve((-256,-256,256,256),0,256,'r',sym=False)")
        with self.assertRaises(ValueError):
            ns_sig['item']('item_sigil', 0, 0, 0, sym=False)
        with self.assertRaises(ValueError):
            ns_sig['item']('item_sigil', 0, 0, 0, not_easy=True, sym=False)
        with self.assertRaises(ValueError):
            ns_sig['item']('item_sigil', 0, 0, 0, flags=3, sym=False)

    def test_locked_doors_wiring_and_standalone_button(self):
        layout = """
carve((-512, -256, 512, 256), 0, 256, 'room', sym=False)
player_start(-384, 0, 0, 0)
door((-128, -64, -112, 64), 0, 128, angle=-1, key='silver', wait=-1,
     message='Requires Silver Key', target='after_silver', sym=False)
door((128, -64, 144, 64), 0, 128, angle=-1, key='gold', wait=-1, sym=False)
door((256, -64, 272, 64), 0, 128, angle=-1, targetname='btn_door',
     start_open=True, toggle=True, health=10, dmg=5, sym=False)
button((-256, 128, -248, 160), 32, 64, angle=180, target='btn_door', health=1, message='Gate toggled')
trigger_relay(0, 0, 64, targetname='after_silver', message='Silver gate opened')
"""
        with tempfile.TemporaryDirectory() as td:
            ns = _load_sp_template(layout_src=layout)
            mp, _, data = _build_and_dump(ns, td)
            self.assertEqual(data['wiring_warnings'], [])
            self.assertEqual(check.check_mechanics(data), [])
            _, warnings, _ = _parse_map_clean(mp)
            self.assertEqual(warnings, [])

            ents = _entities_by_class(mp)
            doors = [kv for _, kv in ents['func_door']]
            self.assertEqual(len(doors), 3)
            self.assertEqual(int(doors[0]['spawnflags']), 16)
            self.assertEqual(doors[0]['message'], 'Requires Silver Key')
            self.assertEqual(doors[0]['target'], 'after_silver')
            self.assertEqual(int(doors[1]['spawnflags']), 8)
            self.assertEqual(int(doors[2]['spawnflags']), 1 | 32)
            self.assertEqual(doors[2]['targetname'], 'btn_door')
            self.assertEqual(doors[2]['health'], '10')
            self.assertEqual(doors[2]['dmg'], '5')

            btns = [kv for _, kv in ents['func_button']]
            self.assertEqual(len(btns), 1)
            self.assertEqual(btns[0]['target'], 'btn_door')
            self.assertEqual(btns[0]['health'], '1')
            self.assertEqual(btns[0]['message'], 'Gate toggled')

    def test_door_invalid_key_combinations_rejected(self):
        ns = _load_sp_template(layout_src="carve((-256,-256,256,256),0,256,'r',sym=False)")
        with self.assertRaises(ValueError):
            ns['door']((0, -64, 16, 64), 0, 128, key='bronze', sym=False)
        with self.assertRaises(ValueError):
            ns['door']((0, -64, 16, 64), 0, 128, key='silver', spawnflags=8, sym=False)
        with self.assertRaises(ValueError):
            ns['door']((0, -64, 16, 64), 0, 128, key='gold',
                       button={'rect': (-64, 0, -56, 32), 'z0': 16, 'z1': 48, 'angle': 0}, sym=False)
        with self.assertRaises(ValueError):
            ns['door']((0, -64, 16, 64), 0, 128, key='silver', targetname='bypass_lock', sym=False)
        with self.assertRaises(ValueError):
            ns['door']((0, -64, 16, 64), 0, 128, key='gold', health=10, sym=False)
        with self.assertRaises(ValueError):
            ns['door']((0, -64, 16, 64), 0, 128, spawnflags=16, targetname='bypass_raw', sym=False)


class TestSecretDoorAndTriggers(unittest.TestCase):
    def test_secret_door_flags_two_stage_deltas_and_mirror_symmetry(self):
        layout = """
carve((-512, -384, 512, 384), 0, 256, 'hall', sym=False)
secret_door((128, -64, 144, 64), 0, 128, angle=90, open_once=True, first_left=True,
            no_shoot=True, targetname='sec1', target='sec_found', sym=True)
secret_door((-128, 224, -64, 240), 0, 128, angle=180, first_down=True,
            yes_shoot=True, t_width=16, t_length=64, sym=False)
trigger_relay(0, 0, 64, targetname='sec_found', message='Secret opened!')
button((256, -128, 264, -96), 32, 64, angle=0, target='sec1')
"""
        with tempfile.TemporaryDirectory() as td:
            ns = _load_sp_template(sym='mirror', layout_src=layout)
            mp, _, data = _build_and_dump(ns, td)
            self.assertEqual(data['wiring_warnings'], [])
            self.assertEqual(check.check_mechanics(data), [])
            _, warnings, _ = _parse_map_clean(mp)
            self.assertEqual(warnings, [])

            sec_movers = [m for m in data['movers'] if m['classname'] == 'func_door_secret']
            self.assertEqual(len(sec_movers), 3)
            # First copy: angle=90 (fwd=(0,1,0), right=(1,0,0)), first_left -> delta1=(-16,0,0), delta2=(0,128,0)
            self.assertEqual(sec_movers[0]['delta1'], [-16, 0, 0])
            self.assertEqual(sec_movers[0]['delta2'], [0, 128, 0])
            self.assertEqual(sec_movers[0]['delta'], [-16, 128, 0])
            self.assertEqual(sec_movers[0]['keys']['spawnflags'], 1 | 2 | 8)
            # Mirror copy: angle=90 stays 90, first_left flips OFF so it retreats symmetrically (+16,0,0)
            self.assertEqual(sec_movers[1]['delta1'], [16, 0, 0])
            self.assertEqual(sec_movers[1]['delta2'], [0, 128, 0])
            self.assertEqual(sec_movers[1]['keys']['spawnflags'], 1 | 8)
            # Third: first_down with explicit t_width=16, t_length=64
            self.assertEqual(sec_movers[2]['delta1'], [0, 0, -16])
            self.assertEqual(sec_movers[2]['delta2'], [-64, 0, 0])
            self.assertEqual(sec_movers[2]['keys']['spawnflags'], 4 | 16)
            self.assertEqual(sec_movers[2]['keys']['t_width'], 16)
            self.assertEqual(sec_movers[2]['keys']['t_length'], 64)

            ents = _entities_by_class(mp)
            self.assertEqual(len(ents['func_door_secret']), 3)
            self.assertTrue(all(len(brushes) == 1 for brushes, _ in ents['func_door_secret']))
            self.assertTrue(all('speed' not in kv for _, kv in ents['func_door_secret']))

        # Invalid secret_door args rejected
        ns = _load_sp_template(layout_src="carve((-256,-256,256,256),0,256,'r',sym=False)")
        with self.assertRaises(ValueError):
            ns['secret_door']((0, 0, 16, 64), 0, 128, angle=-1)
        with self.assertRaises(ValueError):
            ns['secret_door']((0, 0, 16, 64), 0, 128, angle=0, no_shoot=True, yes_shoot=True)
        with self.assertRaises(ValueError):
            ns['secret_door']((0, 0, 16, 64), 0, 128, angle=0, no_shoot=True)
        with self.assertRaises(ValueError):
            ns['secret_door']((0, 0, 16, 64), 0, 128, angle=0, first_left=True, first_down=True)

    def test_secret_door_check_mechanics_two_leg_sweep_and_fixture_exclusions(self):
        # Realistic flush wall secret door: sits in carved opening (0..16, -64..64),
        # retreats -16 into passage (-128..0), then slides +y 128 into carved pocket (-16..0, 64..192).
        # The never-occupied corner (0..16, 64..192) stays solid wall.
        layout = """
carve((-256, -128, 0, 192), 0, 192, 'hall', sym=False)
carve((0, -64, 16, 64), 0, 128, 'hall', door=True, sym=False)
carve((16, -64, 192, 64), 0, 192, 'alcove', sym=False)
secret_door((0, -64, 16, 64), 0, 128, angle=90, first_left=True, sym=False)
"""
        with tempfile.TemporaryDirectory() as td:
            ns = _load_sp_template(layout_src=layout)
            _, _, data = _build_and_dump(ns, td)
            self.assertEqual(check.check_mechanics(data), [])
            # Never-occupied corner (0..16, 64..192) is NOT blocked in FIXTURE_EXCLUSIONS
            self.assertFalse(ns['fixture_blocked']((0, 80, 16, 112), 0, 128))
            # Leg 1 (-16..16, -64..64) and Leg 2 (-16..0, -64..192) ARE blocked
            self.assertTrue(ns['fixture_blocked']((-16, -16, 0, 16), 0, 128))
            self.assertTrue(ns['fixture_blocked']((-16, 96, 0, 128), 0, 128))

            # Buried closed brush is flagged
            bad_closed = json.loads(json.dumps(data))
            bad_closed['movers'][0]['rect'] = [0, 64, 16, 192]
            self.assertTrue(any('closed brush' in f for f in check.check_mechanics(bad_closed)))

            # Out-of-bounds second leg is flagged
            bad_oob = json.loads(json.dumps(data))
            bad_oob['movers'][0]['delta2'] = [0, 4096, 0]
            self.assertTrue(any('leaves map bounds' in f for f in check.check_mechanics(bad_oob)))

            # Insufficient passage clearance is flagged
            bad_clear = json.loads(json.dumps(data))
            bad_clear['movers'][0]['delta'] = [-16, 16, 0]
            bad_clear['movers'][0]['delta2'] = [0, 16, 0]
            self.assertTrue(any('player-sized passage' in f for f in check.check_mechanics(bad_clear)))

        # Solid-wall retraction (no carved pocket for leg 2) + mover in never-occupied corner
        layout_solid = """
carve((-256, -128, 0, 64), 0, 192, 'hall', sym=False)
carve((0, -64, 16, 64), 0, 128, 'hall', door=True, sym=False)
carve((16, -64, 192, 64), 0, 192, 'alcove', sym=False)
carve((0, 96, 16, 160), 0, 128, 'other', sym=False)
secret_door((0, -64, 16, 64), 0, 128, angle=90, first_left=True, sym=False)
door((0, 96, 16, 160), 0, 128, angle=-1, sym=False)
"""
        with tempfile.TemporaryDirectory() as td:
            ns2 = _load_sp_template(layout_src=layout_solid)
            _, _, data2 = _build_and_dump(ns2, td)
            # Second door sits in never-occupied corner (0..16, 96..160): no false overlap!
            self.assertEqual(check.check_mechanics(data2), [])
            # Moving that door into Leg 2 (-16..0, 96..160) triggers real overlap
            data2['movers'][1]['rect'] = [-16, 96, 0, 160]
            self.assertTrue(any('swept mover volumes overlap' in f for f in check.check_mechanics(data2)))

    def test_all_seven_triggers_and_end_to_end_sp_wiring(self):
        layout = """
carve((-640, -384, 640, 384), 0, 256, 'vault', sym=False)
player_start(-512, 0, 0, 0)
# Walk-in ambush trigger -> relay (with delay) -> gated monster closet teleporter
trigger_once((-384, -64, -320, 64), 0, 128, target='ambush_r', sounds=2, message='Watch out!')
trigger_relay(-320, 0, 64, targetname='ambush_r', target='closet_tele', delay=0.5)
teleporter((-512, 256, -448, 320), 0, 0, 0, 0, 180, sym=False, targetname='closet_tele', silent=True)
# Repeatable trigger + triggered plat
trigger_multiple((-192, -64, -128, 64), 0, 128, target='lift1', wait=2.5, notouch=False)
carve((128, 128, 224, 224), -16, 256, 'vault', door=True, sym=False)
plat((128, 128, 224, 224), 0, 96, sym=False, targetname='lift1', low_trigger=True)
# Two monsters -> counter -> exit door
monster('monster_knight', 0, -128, 0, angle=180, target='wave_cnt')
monster('monster_ogre', 64, -128, 0, angle=180, ambush=True, target='wave_cnt')
trigger_counter(0, -64, 64, targetname='wave_cnt', target='exit_gate', count=2, no_message=True, delay=1)
door((384, -64, 400, 64), 0, 128, angle=-1, targetname='exit_gate', wait=-1, sym=False)
# Secret area + hazard + exit changelevel
trigger_secret((-256, 192, -192, 256), 0, 128, message='You found the vault stash!')
trigger_hurt((0, 256, 128, 320), 0, 48, dmg=20)
trigger_changelevel((448, -64, 512, 64), 0, 128, 'e1m2', no_intermission=True)
"""
        with tempfile.TemporaryDirectory() as td:
            ns = _load_sp_template(worldtype=0, layout_src=layout)
            mp, _, data = _build_and_dump(ns, td)
            self.assertEqual(data['wiring_warnings'], [])
            _, warnings, _ = _parse_map_clean(mp)
            self.assertEqual(warnings, [])

            ents = _entities_by_class(mp)
            # Brush triggers each have 1 brush; point triggers have 0 brushes
            for bcls in ('trigger_once', 'trigger_multiple', 'trigger_secret', 'trigger_hurt', 'trigger_changelevel'):
                self.assertEqual(len(ents[bcls]), 1, bcls)
                self.assertEqual(len(ents[bcls][0][0]), 1, bcls)
            for pcls in ('trigger_relay', 'trigger_counter'):
                self.assertEqual(len(ents[pcls]), 1, pcls)
                self.assertEqual(len(ents[pcls][0][0]), 0, pcls)

            self.assertEqual(ents['trigger_once'][0][1]['target'], 'ambush_r')
            self.assertEqual(ents['trigger_once'][0][1]['sounds'], '2')
            self.assertEqual(ents['trigger_relay'][0][1]['origin'], '-320 0 64')
            self.assertEqual(ents['trigger_relay'][0][1]['delay'], '0.5')
            self.assertEqual(ents['trigger_teleport'][0][1]['targetname'], 'closet_tele')
            self.assertEqual(ents['trigger_teleport'][0][1]['spawnflags'], '2')
            self.assertEqual(ents['trigger_multiple'][0][1]['wait'], '2.5')
            self.assertEqual(ents['func_plat'][0][1]['targetname'], 'lift1')
            self.assertEqual(ents['func_plat'][0][1]['spawnflags'], '1')
            self.assertEqual(ents['trigger_counter'][0][1]['count'], '2')
            self.assertEqual(ents['trigger_counter'][0][1]['spawnflags'], '1')
            self.assertEqual(ents['trigger_secret'][0][1]['sounds'], '1')
            self.assertEqual(ents['trigger_hurt'][0][1]['dmg'], '20')
            self.assertEqual(ents['trigger_changelevel'][0][1]['map'], 'e1m2')
            self.assertEqual(ents['trigger_changelevel'][0][1]['spawnflags'], '1')
            self.assertEqual(len(data['triggers']), 7)

            # plan.py renders SP JSON (player_start, monsters, triggers, co-located & near-neighbour items) cleanly
            if importlib.util.find_spec('matplotlib') is not None:
                plan_data = json.loads((pathlib.Path(td) / 'testmap.json').read_text(encoding='utf-8'))
                plan_data['items'].extend([
                    ['item_armor2', 192, -64, 0, 1024, 'YA'],
                    ['item_armor1', 192, -64, 0, 768, 'GA'],
                    ['item_armor2', 200, 0, 0, 1024, 'YA'],
                    ['item_armor1', 216, 0, 0, 768, 'GA'],
                    ['item_key1', -128, 128, 32, 0, 'SKEY'],
                    ['item_artifact_super_damage', 64, 128, 0, 0, 'Q'],
                ])
                plan_json = pathlib.Path(td) / 'testmap_plan.json'
                plan_json.write_text(json.dumps(plan_data), encoding='utf-8')
                png_path = pathlib.Path(td) / 'sp_plan.png'
                subprocess.run(
                    [sys.executable, str(TEMPLATE_DIR / 'plan.py'), str(plan_json),
                     str(png_path), 'SP plan'],
                    check=True, capture_output=True, text=True,
                )
                self.assertTrue(png_path.is_file() and png_path.stat().st_size > 0)

    def test_trigger_changelevel_map_kwarg_and_conflict(self):
        layout = """
carve((-256, -256, 256, 256), 0, 256, 'r', sym=False)
trigger_changelevel((-64, -64, 64, 64), 0, 128, map='e1m3')
"""
        with tempfile.TemporaryDirectory() as td:
            ns = _load_sp_template(layout_src=layout)
            mp, _, _ = _build_and_dump(ns, td)
            ents = _entities_by_class(mp)
            self.assertEqual(ents['trigger_changelevel'][0][1]['map'], 'e1m3')
            with self.assertRaises(ValueError):
                ns['trigger_changelevel']((-64, -64, 64, 64), 0, 128, 'e1m2', map='e1m3')
            with self.assertRaises(ValueError):
                ns['trigger_changelevel']((-64, -64, 64, 64), 0, 128)

    def test_trigger_validation_and_wiring_warnings(self):
        ns = _load_sp_template(layout_src="carve((-256,-256,256,256),0,256,'r',sym=False)")
        with self.assertRaises(ValueError):
            ns['trigger_once']((-64, -64, 64, 64), 0, 128)  # needs target/message/killtarget
        with self.assertRaises(ValueError):
            ns['trigger_multiple']((-64, -64, 64, 64), 0, 128, target='x', wait=0)
        with self.assertRaises(ValueError):
            ns['trigger_hurt']((-64, -64, 64, 64), 0, 128, dmg=0)
        with self.assertRaises(ValueError):
            ns['trigger_counter'](0, 0, 64, targetname='c', target='d', count=0)
        with self.assertRaises(ValueError):
            ns['trigger_relay'](0, 0, 64, targetname='', target='d')
        with self.assertRaises(ValueError):
            ns['trigger_changelevel']((-64, -64, 64, 64), 0, 128, 'bad map')
        with self.assertRaises(ValueError):
            ns['trigger_once']((-64, -64, 64, 64), 0, 128, target='x', message='bad "quote"')
        with self.assertRaises(ValueError):
            ns['trigger_once']((-64, -64, 64, 64), 0, 128, target='x', health=10, notouch=True)
        with self.assertRaises(ValueError):
            ns['trigger_multiple']((-64, -64, 64, 64), 0, 128, target='x', health=10, notouch=True)
        with self.assertRaises(ValueError):
            ns['trigger_multiple']((-64, -64, 64, 64), 0, 128, target='x', health=10, spawnflags=1)
        # Inert vanilla-Quake parameters are rejected (TypeError on removed kwargs)
        with self.assertRaises(TypeError):
            ns['plat']((0, 0, 64, 64), 0, 96, target='x', sym=False)
        with self.assertRaises(TypeError):
            ns['trigger_hurt']((-64, -64, 64, 64), 0, 128, target='x')
        with self.assertRaises(TypeError):
            ns['trigger_relay'](0, 0, 64, targetname='r', target='d', sounds=1)

        # Dangling target, unreferenced targetname, and target= on no-.use trigger_hurt/trigger_changelevel warn;
        # killtarget= on trigger_hurt/trigger_changelevel is valid (disables hazard/exit) and emits no warning.
        layout = """
carve((-256, -256, 256, 256), 0, 256, 'r', sym=False)
trigger_once((-64, -64, 64, 64), 0, 128, target='missing_door')
door((128, -64, 144, 64), 0, 128, targetname='orphan_door', sym=False)
trigger_hurt((-192, -64, -128, 64), 0, 64, dmg=10, targetname='laser_on')
trigger_once((-128, 128, -64, 192), 0, 128, target='laser_on')
trigger_hurt((64, 128, 128, 192), 0, 64, dmg=10, targetname='laser_off')
trigger_once((0, 128, 64, 192), 0, 128, killtarget='laser_off')
trigger_changelevel((-192, -192, -128, -128), 0, 128, 'e1m2', targetname='exit_use')
trigger_once((-128, -192, -64, -128), 0, 128, target='exit_use')
trigger_changelevel((64, -192, 128, -128), 0, 128, 'e1m2', targetname='exit_kill')
trigger_once((0, -192, 64, -128), 0, 128, killtarget='exit_kill')
monster('monster_boss', 0, 0, 0)
"""
        with tempfile.TemporaryDirectory() as td:
            ns2 = _load_sp_template(layout_src=layout)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                mp, _, data = _build_and_dump(ns2, td)
            self.assertEqual(len(data['wiring_warnings']), 5)
            self.assertTrue(any('dangling target' in w and 'missing_door' in w for w in data['wiring_warnings']))
            self.assertTrue(any('unreferenced targetname' in w and 'orphan_door' in w for w in data['wiring_warnings']))
            self.assertTrue(any('has a .use handler' in w and 'laser_on' in w for w in data['wiring_warnings']))
            self.assertTrue(any('has a .use handler' in w and 'exit_use' in w for w in data['wiring_warnings']))
            self.assertTrue(any('monster_boss' in w and 'targetname' in w for w in data['wiring_warnings']))
            self.assertFalse(any('laser_off' in w for w in data['wiring_warnings']))
            self.assertFalse(any('exit_kill' in w for w in data['wiring_warnings']))
            self.assertIn('missing_door', err.getvalue())
            self.assertIn('orphan_door', err.getvalue())
            ents = _entities_by_class(mp)
            chg_tnames = {kv.get('targetname') for _, kv in ents['trigger_changelevel']}
            self.assertEqual(chg_tnames, {'exit_use', 'exit_kill'})


if __name__ == '__main__':
    unittest.main()
