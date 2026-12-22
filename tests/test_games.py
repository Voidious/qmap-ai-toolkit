"""Unit tests for qmap/games.py, analyzer constant lookups, and Q2 centered item rules.

Self-contained: requires no ericw-tools binaries, no external BSPs, and no network access.

Run from the repository root:
    python3 -m unittest tests/test_games.py -v
"""
import ast
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
QMAP_DIR = REPO_ROOT / 'qmap'
TESTS_DIR = pathlib.Path(__file__).resolve().parent
for _p in (str(QMAP_DIR), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import check
import games

try:
    import numba  # noqa: F401
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False


class TestGameSpecs(unittest.TestCase):
    def test_get_game_aliases_and_errors(self):
        self.assertIs(games.get_game(), games.QW)
        self.assertIs(games.get_game('qw'), games.QW)
        self.assertIs(games.get_game('q1'), games.QW)
        self.assertIs(games.get_game('Q2'), games.Q2)
        self.assertIs(games.get_game('quake2'), games.Q2)
        with self.assertRaises(ValueError):
            games.get_game('q3')

    def test_boxes_and_movement_constants(self):
        qw, q2 = games.QW, games.Q2

        # Standing and ducked boxes
        self.assertEqual(qw.standing_box.mins, (-16.0, -16.0, -24.0))
        self.assertEqual(qw.standing_box.maxs, (16.0, 16.0, 32.0))
        self.assertEqual(qw.standing_height, 56.0)
        self.assertIsNone(qw.ducked_box)

        self.assertEqual(q2.standing_box.mins, (-16.0, -16.0, -24.0))
        self.assertEqual(q2.standing_box.maxs, (16.0, 16.0, 32.0))
        self.assertEqual(q2.standing_height, 56.0)
        self.assertEqual(q2.ducked_box.mins, (-16.0, -16.0, -24.0))
        self.assertEqual(q2.ducked_box.maxs, (16.0, 16.0, 4.0))
        self.assertEqual(q2.ducked_height, 28.0)

        # Pickup boxes: Q2 centered -15..15 rests at +15, written at +16 to clear droptofloor startsolid; QW keeps CORNER
        self.assertEqual(q2.pickup_box.mins, (-15.0, -15.0, -15.0))
        self.assertEqual(q2.pickup_box.maxs, (15.0, 15.0, 15.0))
        self.assertEqual(q2.pickup_origin_z, 15.0)
        self.assertEqual(q2.pickup_write_z, 16.0)
        self.assertEqual(q2.corner_origin_classes, frozenset())
        self.assertEqual(q2.corner_origin_shift, 0.0)
        self.assertFalse(q2.spawnflags_on_items)

        self.assertEqual(
            qw.corner_origin_classes,
            frozenset({'item_health', 'item_shells', 'item_spikes', 'item_rockets', 'item_cells'}),
        )
        self.assertEqual(qw.corner_origin_shift, 16.0)
        self.assertTrue(qw.spawnflags_on_items)

        # Physics & server frame rate
        self.assertEqual(qw.view_height, 22.0)
        self.assertEqual(q2.view_height, 22.0)
        self.assertEqual(q2.ducked_view_height, -2.0)
        self.assertEqual(qw.eye_height, 46.0)
        self.assertEqual(q2.eye_height, 46.0)
        self.assertEqual(qw.step_height, 18)
        self.assertEqual(q2.step_height, 18)
        self.assertEqual(qw.jump_velocity, 270.0)
        self.assertEqual(q2.jump_velocity, 270.0)
        self.assertEqual(qw.jump_height, 44)
        self.assertEqual(q2.jump_height, 56)
        self.assertEqual(qw.gravity, 800.0)
        self.assertEqual(q2.gravity, 800.0)
        self.assertEqual(qw.max_speed, 320.0)
        self.assertEqual(q2.max_speed, 300.0)
        self.assertEqual(qw.friction, 4.0)
        self.assertEqual(q2.friction, 6.0)
        self.assertEqual(q2.air_accelerate_friction, 4.0)
        self.assertEqual(qw.accelerate, 10.0)
        self.assertEqual(q2.accelerate, 10.0)
        self.assertEqual(q2.water_accelerate, 10.0)
        self.assertEqual(q2.water_speed, 400.0)
        self.assertEqual(q2.stop_speed, 100.0)
        self.assertEqual(q2.duck_speed, 100.0)
        self.assertEqual(qw.air_control, 'qw_air_accelerate')
        self.assertEqual(q2.air_control, 'q2_default')
        self.assertEqual(q2.air_accelerate, 0.0)
        self.assertEqual(q2.air_wishspeed_cap, 30.0)
        self.assertEqual(q2.server_fps, 10)
        self.assertEqual(q2.server_fps_variants, (10, 40, 60))
        self.assertEqual(qw.sound_hear_dist, 1000.0)
        self.assertEqual(q2.sound_hear_dist, 2080.0)

    def test_q2_weapon_numbers(self):
        w = games.Q2.weapons
        self.assertEqual(w['rocket'].speed, 650.0)
        self.assertEqual(w['rocket'].damage, 100.0)
        self.assertEqual(w['rocket'].damage_rand, 20.0)
        self.assertEqual(w['rocket'].splash_damage, 120.0)
        self.assertEqual(w['rocket'].splash_radius, 120.0)
        self.assertEqual(w['rail'].damage, 100.0)
        self.assertIsNone(w['rail'].speed)
        self.assertEqual(w['grenade_launcher'].damage, 120.0)
        self.assertEqual(w['grenade_launcher'].speed, 600.0)
        self.assertEqual(w['grenade_launcher'].timer, 2.5)
        self.assertEqual(w['blaster'].speed, 1000.0)
        self.assertEqual(w['hyperblaster'].speed, 1000.0)
        self.assertEqual(w['bfg'].damage, 200.0)
        self.assertEqual(w['bfg'].speed, 400.0)
        self.assertEqual(w['bfg'].splash_radius, 1000.0)
        self.assertEqual(w['bfg'].ammo_per_shot, 50)
        for spec in w.values():
            self.assertTrue(spec.source, f'Missing source citation on weapon {spec.name}')

        qw_w = games.QW.weapons
        self.assertEqual(qw_w['rocket'].speed, 1000.0)
        self.assertEqual(qw_w['rocket'].splash_radius, 160.0)
        self.assertEqual(qw_w['grenade_launcher'].splash_radius, 160.0)


class TestQ2ItemAndEntityTables(unittest.TestCase):
    def test_q2_complete_multiplayer_item_table_and_respawns(self):
        expected = {
            # 9 placeable weapons (30 s respawn; amount = linked ammo box granted; weapon_blaster is never in world)
            'weapon_shotgun': ('weapon', 'SG', 10, 30.0),
            'weapon_supershotgun': ('weapon', 'SSG', 10, 30.0),
            'weapon_machinegun': ('weapon', 'MG', 50, 30.0),
            'weapon_chaingun': ('weapon', 'CG', 50, 30.0),
            'weapon_grenadelauncher': ('weapon', 'GL', 5, 30.0),
            'weapon_rocketlauncher': ('weapon', 'RL', 5, 30.0),
            'weapon_hyperblaster': ('weapon', 'HB', 50, 30.0),
            'weapon_railgun': ('weapon', 'RG', 10, 30.0),
            'weapon_bfg': ('weapon', 'BFG', 50, 30.0),
            # 6 ammo types (30 s respawn)
            'ammo_shells': ('ammo', 'shells', 10, 30.0),
            'ammo_bullets': ('ammo', 'bullets', 50, 30.0),
            'ammo_cells': ('ammo', 'cells', 50, 30.0),
            'ammo_grenades': ('ammo', 'grenades', 5, 30.0),
            'ammo_rockets': ('ammo', 'rockets', 5, 30.0),
            'ammo_slugs': ('ammo', 'slugs', 10, 30.0),
            # 4 armors (20 s respawn)
            'item_armor_jacket': ('armor', 'JA', 25, 20.0),
            'item_armor_combat': ('armor', 'CA', 50, 20.0),
            'item_armor_body': ('armor', 'BA', 100, 20.0),
            'item_armor_shard': ('armor', 'SHARD', 2, 20.0),
            # 4 health classnames (30 s; mega 20 s after holder <= 100)
            'item_health_small': ('health', 'H2', 2, 30.0),
            'item_health': ('health', 'H10', 10, 30.0),
            'item_health_large': ('health', 'H25', 25, 30.0),
            'item_health_mega': ('health', 'MH', 100, 20.0),
            # 7 powerups & power armors
            'item_quad': ('powerup', 'QUAD', 1, 60.0),
            'item_invulnerability': ('powerup', 'INVULN', 1, 300.0),
            'item_enviro': ('powerup', 'ENVIRO', 1, 60.0),
            'item_breather': ('powerup', 'BREATHER', 1, 60.0),
            'item_silencer': ('powerup', 'SILENCER', 1, 60.0),
            'item_power_screen': ('powerup', 'PSCREEN', 1, 60.0),
            'item_power_shield': ('powerup', 'PSHIELD', 1, 60.0),
            # 3 DM utility pickups
            'item_adrenaline': ('utility', 'ADREN', 1, 60.0),
            'item_bandolier': ('utility', 'BANDO', 1, 60.0),
            'item_pack': ('utility', 'PACK', 1, 180.0),
        }
        self.assertEqual(set(games.Q2.items.keys()), set(expected.keys()))
        self.assertEqual(len(games.Q2.items), 33)
        self.assertNotIn('weapon_blaster', games.Q2.items)
        self.assertIn('blaster', games.Q2.weapons)
        self.assertNotIn('item_ancient_head', games.Q2.items)

        for cls, (kind, label, amount, respawn) in expected.items():
            spec = games.Q2.items[cls]
            self.assertEqual((spec.kind, spec.label, spec.amount, spec.respawn), (kind, label, amount, respawn), cls)
            self.assertTrue(spec.source, f'Missing source citation on {cls}')

        # Mega health uses the post-decay respawn rule
        self.assertEqual(games.Q2.items['item_health_mega'].respawn_rule, 'after_holder_at_or_below_100')
        # Armor tier caps & saves
        self.assertEqual((games.Q2.items['item_armor_jacket'].armor_max, games.Q2.items['item_armor_jacket'].armor_save), (50, 0.30))
        self.assertEqual((games.Q2.items['item_armor_combat'].armor_max, games.Q2.items['item_armor_combat'].armor_save), (100, 0.60))
        self.assertEqual((games.Q2.items['item_armor_body'].armor_max, games.Q2.items['item_armor_body'].armor_save), (200, 0.80))

    def test_spawnflags_ignored_for_q2_items_but_honored_for_qw(self):
        # Q2 SpawnItem() zeroes spawnflags: item_health with flags=2 is STILL H10 (+10), not MH
        for sf in (0, 1, 2, 2048):
            spec = games.Q2.resolve_item('item_health', spawnflags=sf)
            self.assertEqual((spec.label, spec.amount, spec.respawn), ('H10', 10, 30.0))
        # QW keeps spawnflags dispatch on item_health
        self.assertEqual(games.QW.resolve_item('item_health', 0).label, 'H25')
        self.assertEqual(games.QW.resolve_item('item_health', 1).label, 'H15')
        self.assertEqual(games.QW.resolve_item('item_health', 2).label, 'MH')

    def test_q2_spawn_and_point_entity_tables(self):
        ents = games.Q2.entities
        required_ents = {
            'info_player_start',
            'info_player_deathmatch',
            'info_player_team1',
            'info_player_team2',
            'misc_teleporter',
            'misc_teleporter_dest',
            'trigger_push',
            'trigger_teleport',
            'info_teleport_destination',
        }
        self.assertTrue(required_ents.issubset(ents.keys()))
        self.assertIn('yamagi', ents['info_player_start'].required_by)
        self.assertIn('info_player_start', games.Q2.required_spawn_classes)
        self.assertIn('info_player_deathmatch', games.Q2.required_spawn_classes)

        self.assertFalse(ents['misc_teleporter'].is_brush)
        self.assertEqual(ents['misc_teleporter'].bbox.mins, (-32.0, -32.0, -24.0))
        self.assertEqual(ents['misc_teleporter'].bbox.maxs, (32.0, 32.0, -16.0))
        self.assertEqual(ents['misc_teleporter'].trigger_bbox.mins, (-8.0, -8.0, 8.0))
        self.assertEqual(ents['misc_teleporter'].trigger_bbox.maxs, (8.0, 8.0, 24.0))
        self.assertEqual(ents['misc_teleporter_dest'].dest_z_offset, 10.0)
        self.assertEqual(ents['misc_teleporter_dest'].hold_ms, 160)

        self.assertTrue(ents['trigger_push'].is_brush)
        self.assertEqual(ents['trigger_push'].default_speed, 1000.0)

        # trigger_teleport & info_teleport_destination are CTF-only in Q2
        self.assertTrue(ents['trigger_teleport'].ctf_only)
        self.assertTrue(ents['info_teleport_destination'].ctf_only)
        self.assertEqual(ents['info_teleport_destination'].dest_z_offset, 16.0)
        self.assertNotIn('trigger_teleport', games.Q2.teleporter_triggers)
        self.assertIn('trigger_teleport', games.Q2.ctf_teleporter_triggers)
        for spec in ents.values():
            self.assertTrue(spec.source, f'Missing source citation on entity {spec.classname}')


class TestCenteredQ2ItemsAndWriter(unittest.TestCase):
    def test_q2_item_center_and_write_origin_have_no_corner_shift(self):
        for cls in ('item_health', 'item_health_large', 'ammo_rockets', 'weapon_rocketlauncher', 'item_quad'):
            self.assertEqual(games.Q2.item_center_xy(cls, (128, -64, 15)), (128.0, -64.0))
            self.assertEqual(games.Q2.item_write_origin(cls, 128, -64, 0), (128.0, -64.0, 16.0))
            self.assertEqual(games.Q2.item_hull1_z(cls, 15.0), 24.0)

        # QW retains CORNER +/-16 shift on health/ammo and +32 Z on artifacts
        self.assertEqual(games.QW.item_center_xy('item_health', (112, -80, 8)), (128.0, -64.0))
        self.assertEqual(games.QW.item_write_origin('item_health', 128, -64, 0), (112.0, -80.0, 8.0))
        self.assertEqual(games.QW.item_write_origin('item_artifact_super_damage', 128, -64, 0), (128.0, -64.0, 32.0))
        self.assertEqual(games.QW.item_write_origin('weapon_rocketlauncher', 128, -64, 0), (128.0, -64.0, 8.0))

    def test_template_writer_uses_centered_box_under_game_q2(self):
        tpl_dir = REPO_ROOT / 'template'
        core_src = (tpl_dir / '_core.py').read_text(encoding='utf-8')
        itemh_src = (tpl_dir / '_itemh.py').read_text(encoding='utf-8')
        out_src = (tpl_dir / '_out.py').read_text(encoding='utf-8')
        layout = "carve((-256, -256, 256, 256), 0, 256, 'room', sym=False)\nspawn(0, -128, 0, 90, 's1', sym=False)\n"

        def run_template(items_src):
            ns = {'__name__': 'template_test'}
            src = '\n'.join([core_src, layout, itemh_src, items_src, out_src])
            exec(compile(src, '<template>', 'exec'), ns)
            with tempfile.TemporaryDirectory() as td:
                mp = pathlib.Path(td) / 'testmap.map'
                ns['write_map'](str(mp))
                return mp.read_text(encoding='utf-8')

        q2_items = (
            "GAME = 'q2'\n"
            "item('item_health', 64, 32, 0, sym=False)\n"
            "item('item_health_mega', 96, 32, 0, sym=False)\n"
            "item('ammo_rockets', -64, 32, 0, sym=False)\n"
            "item('weapon_railgun', 0, 64, 0, sym=False)\n"
            "item('item_quad', 0, 0, 0, sym=False)\n"
        )
        map_q2 = run_template(q2_items)
        # No -16 CORNER shift, origin z = floor + 16 (clears droptofloor startsolid), no spawnflags
        self.assertIn('"classname" "item_health"\n"origin" "64 32 16"\n}', map_q2)
        self.assertIn('"classname" "item_health_mega"\n"origin" "96 32 16"\n}', map_q2)
        self.assertIn('"classname" "ammo_rockets"\n"origin" "-64 32 16"\n}', map_q2)
        self.assertIn('"classname" "weapon_railgun"\n"origin" "0 64 16"\n}', map_q2)
        self.assertIn('"classname" "item_quad"\n"origin" "0 0 16"\n}', map_q2)

        # Passing Q1-style spawnflags under GAME=q2 raises a clear error pointing at Q2 health classnames
        with self.assertRaises(ValueError) as ctx:
            run_template("GAME = 'q2'\nitem('item_health', 64, 32, 0, flags=2, sym=False)\n")
        self.assertIn('item_health_mega', str(ctx.exception))

        # Placing weapon_blaster under GAME=q2 raises a clear error (no world_model -> q2proded crash)
        with self.assertRaises(ValueError) as ctx_bl:
            run_template("GAME = 'q2'\nitem('weapon_blaster', 64, 32, 0, sym=False)\n")
        self.assertIn('world_model', str(ctx_bl.exception))

        # Default Q1 keeps CORNER shift and spawnflags unchanged
        q1_items = (
            "item('item_health', 64, 32, 0, flags=2, sym=False)\n"
            "item('item_health', 128, 32, 0, flags=1, sym=False)\n"
            "item('item_health', 192, 32, 0, sym=False)\n"
            "item('item_rockets', 256, 32, 0, flags=1, sym=False)\n"
            "item('item_cells', 320, 32, 0, flags=1, sym=False, not_easy=True)\n"
            "item('item_shells', 384, 32, 0, sym=False)\n"
            "item('item_spikes', 448, 32, 0, flags=1, sym=False)\n"
        )
        map_q1 = run_template(q1_items)
        self.assertIn('"classname" "item_health"\n"origin" "48 16 8"\n"spawnflags" "2"\n}', map_q1)
        self.assertIn('"classname" "item_health"\n"origin" "112 16 8"\n"spawnflags" "1"\n}', map_q1)
        self.assertIn('"classname" "item_health"\n"origin" "176 16 8"\n}', map_q1)
        self.assertIn('"classname" "item_rockets"\n"origin" "240 16 8"\n"spawnflags" "1"\n}', map_q1)
        self.assertIn('"classname" "item_cells"\n"origin" "304 16 8"\n"spawnflags" "257"\n}', map_q1)
        self.assertIn('"classname" "item_shells"\n"origin" "368 16 8"\n}', map_q1)
        self.assertIn('"classname" "item_spikes"\n"origin" "432 16 8"\n"spawnflags" "1"\n}', map_q1)

        # Big vs small Q1 ammo plan labels (preserving big label when combined with skill flags)
        ns_ammo = {'__name__': 'template_ammo_labels'}
        exec(compile('\n'.join([core_src, layout, itemh_src, q1_items]), '<ammo_labels>', 'exec'), ns_ammo)
        ammo_labs = {(it[0], it[4] & 1): it[5] for it in ns_ammo['items'] if it[0] != 'item_health'}
        self.assertEqual(ammo_labs, {
            ('item_rockets', 1): 'r10',
            ('item_cells', 1): 'c12',
            ('item_shells', 0): 's',
            ('item_spikes', 1): 'n50',
        })
        # Also verify big shells and small rockets/cells/spikes labels
        ns_ammo2 = {'__name__': 'template_ammo_labels_2'}
        ammo2_src = (
            "item('item_shells', 64, 32, 0, flags=1, sym=False)\n"
            "item('item_rockets', 128, 32, 0, sym=False)\n"
            "item('item_cells', 192, 32, 0, sym=False)\n"
            "item('item_spikes', 256, 32, 0, sym=False)\n"
        )
        exec(compile('\n'.join([core_src, layout, itemh_src, ammo2_src]), '<ammo_labels_2>', 'exec'), ns_ammo2)
        ammo_labs2 = {(it[0], it[4] & 1): it[5] for it in ns_ammo2['items']}
        self.assertEqual(ammo_labs2, {
            ('item_shells', 1): 's40',
            ('item_rockets', 0): 'r',
            ('item_cells', 0): 'c',
            ('item_spikes', 0): 'n',
        })

        # Combining H_ROTTEN (1) and H_MEGA (2) on Q1 item_health raises a clear error
        with self.assertRaises(ValueError) as ctx_hp:
            run_template("item('item_health', 64, 32, 0, flags=3, sym=False)\n")
        self.assertIn('15 HP rotten', str(ctx_hp.exception))

        # Default template/_items.py exercises mixed health tiers AND small + big Q1 ammo crates
        demo_items_src = (tpl_dir / '_items.py').read_text(encoding='utf-8')
        ns_q1 = {'__name__': 'template_demo_q1'}
        exec(compile('\n'.join([core_src, layout, itemh_src, demo_items_src]), '<demo_q1>', 'exec'), ns_q1)
        q1_health_labs = {it[5] for it in ns_q1['items'] if it[0] == 'item_health'}
        self.assertTrue({'h', 'h15', 'MH'}.issubset(q1_health_labs), q1_health_labs)
        q1_ammo_labs = {it[5] for it in ns_q1['items'] if it[0] in ('item_rockets', 'item_cells', 'item_shells', 'item_spikes')}
        self.assertTrue({'r10', 's'}.issubset(q1_ammo_labs), q1_ammo_labs)

        ns_q2 = {'__name__': 'template_demo_q2'}
        exec(compile('\n'.join([core_src, "GAME = 'q2'", layout, itemh_src, demo_items_src]), '<demo_q2>', 'exec'), ns_q2)
        q2_health_cls = {it[0] for it in ns_q2['items'] if it[0].startswith('item_health')}
        self.assertTrue({'item_health', 'item_health_large', 'item_health_mega'}.issubset(q2_health_cls), q2_health_cls)
        q2_shards = [it for it in ns_q2['items'] if it[0] == 'item_armor_shard']
        self.assertGreaterEqual(len(q2_shards), 3, 'template/_items.py Q2 branch should demo an item_armor_shard trail')
        self.assertTrue(all(it[5] == 'SHARD' for it in q2_shards), q2_shards)
        guide_txt = (REPO_ROOT / 'GUIDE.md').read_text(encoding='utf-8')
        for tok in ('item_armor_shard', 'item_adrenaline', 'item_power_shield', 'item_pack', 'weapon_bfg'):
            self.assertIn(tok, guide_txt, f'GUIDE.md missing Q2 pickup guidance for {tok}')

        # pick_spawns._item_label matches QuakeC precedence (H_ROTTEN before H_MEGA)
        import pick_spawns
        self.assertEqual(pick_spawns._item_label('item_health', 0), 'H25')
        self.assertEqual(pick_spawns._item_label('item_health', 1), 'H15')
        self.assertEqual(pick_spawns._item_label('item_health', 2), 'MH')
        self.assertEqual(pick_spawns._item_label('item_health', 3), 'H15')


class TestAnalyzerParityAndDocs(unittest.TestCase):
    def test_games_module_is_stdlib_only(self):
        code = (
            f"import sys; sys.path.insert(0, {str(QMAP_DIR)!r}); "
            "import games; assert 'numpy' not in sys.modules; "
            "assert games.get_game('q2').max_speed == 300.0"
        )
        proc = subprocess.run([sys.executable, '-I', '-S', '-c', code], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)

    def test_check_py_uses_games_qw_constants(self):
        self.assertEqual(check.STEP, games.QW.step_height)
        self.assertEqual(check.HEAD, int(games.QW.standing_height))
        self.assertEqual(check.KEY_ITEM_LABELS, games.QW.check_key_labels)

    @unittest.skipUnless(HAS_NUMBA, 'numba not installed')
    def test_vprofile_combatprofile_itemprofile_parity_and_q2_inventory(self):
        import combatprofile
        import itemprofile
        import vprofile

        self.assertEqual(vprofile.STEP, games.QW.step_height)
        self.assertEqual(vprofile.JUMP, games.QW.jump_height)
        self.assertEqual(vprofile.EYE, int(games.QW.eye_height))
        self.assertEqual(vprofile.BODY, int(games.QW.body_height))
        self.assertEqual(vprofile.WALK_SPEED, games.QW.max_speed)
        self.assertEqual(vprofile.GRAVITY, games.QW.gravity)
        self.assertEqual(vprofile.ITEM_CORNER_CLASSES, games.QW.corner_origin_classes)

        self.assertEqual(combatprofile.EYE, float(games.QW.eye_height))
        self.assertEqual(combatprofile.BODY, float(games.QW.body_height))
        self.assertEqual(combatprofile.WALK_SPEED, games.QW.max_speed)

        self.assertEqual(itemprofile.CORNER, set(games.QW.corner_origin_classes))
        self.assertEqual(itemprofile.KINDS, games.QW.item_kinds)
        self.assertEqual(itemprofile.AMMO, games.QW.ammo_quantities)
        self.assertEqual(itemprofile.SOUND_HEAR_DIST, games.QW.sound_hear_dist)

        # Q2 inventory & apply_moves apply zero CORNER shift and resolve all Q2 classes
        q2_ents = [
            {'classname': 'item_health', 'origin': '100 200 15', 'spawnflags': '2'},
            {'classname': 'item_health_mega', 'origin': '0 0 15'},
            {'classname': 'ammo_rockets', 'origin': '-50 40 15'},
            {'classname': 'weapon_railgun', 'origin': '32 64 15'},
            {'classname': 'item_armor_body', 'origin': '16 -16 15'},
        ]
        inv, excluded = itemprofile.inventory(q2_ents, game=games.Q2)
        self.assertEqual(excluded, [])
        by_cls = {r['classname']: r for r in inv}
        self.assertEqual(by_cls['item_health']['kind'], 'H10')
        self.assertEqual(by_cls['item_health']['center_xy'], [100.0, 200.0])
        self.assertEqual(by_cls['ammo_rockets']['kind'], 'rockets')
        self.assertEqual(by_cls['ammo_rockets']['center_xy'], [-50.0, 40.0])
        self.assertEqual(by_cls['weapon_railgun']['kind'], 'RG')
        self.assertEqual(by_cls['item_armor_body']['kind'], 'BA')
        self.assertEqual(by_cls['item_health_mega']['kind'], 'MH')

        itemprofile.apply_moves(inv, {'H101': (128.0, 256.0, 0.0)}, game=games.Q2)
        self.assertEqual(by_cls['item_health']['origin'], [128.0, 256.0, 16.0])
        self.assertEqual(by_cls['item_health']['center_xy'], [128.0, 256.0])

        # itemprofile.supply() tracks small/big ammo crates alongside loose_ammo totals,
        # and print_report() breaks out both H15/H25 and small/big ammo counts
        qw_ents = [
            {'classname': 'item_health', 'origin': '0 0 8', 'spawnflags': '1'},
            {'classname': 'item_health', 'origin': '64 0 8', 'spawnflags': '0'},
            {'classname': 'item_rockets', 'origin': '128 0 8', 'spawnflags': '0'},
            {'classname': 'item_rockets', 'origin': '192 0 8', 'spawnflags': '1'},
            {'classname': 'item_rockets', 'origin': '256 0 8', 'spawnflags': '1'},
            {'classname': 'item_cells', 'origin': '320 0 8', 'spawnflags': '1'},
            {'classname': 'item_spikes', 'origin': '384 0 8', 'spawnflags': '0'},
            {'classname': 'item_shells', 'origin': '448 0 8', 'spawnflags': '1'},
            {'classname': 'item_shells', 'origin': '512 0 8', 'spawnflags': '0'},
        ]
        qw_inv, qw_excl = itemprofile.inventory(qw_ents, game=games.QW)
        self.assertEqual(qw_excl, [])
        qw_sup = itemprofile.supply(qw_inv)
        self.assertEqual(qw_sup['regular_health'], 40)
        self.assertEqual(qw_sup['loose_ammo'], {'rockets': 25, 'cells': 12, 'nails': 25, 'shells': 60})
        self.assertEqual(qw_sup['loose_ammo_boxes'], {
            'rockets': {'small': 1, 'big': 2},
            'cells': {'small': 0, 'big': 1},
            'nails': {'small': 1, 'big': 0},
            'shells': {'small': 1, 'big': 1},
        })

        import contextlib, io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            itemprofile.print_report({
                'map': 'test_health_ammo_mix',
                'hypothetical': False,
                'supply': qw_sup,
            })
        out_mix = buf.getvalue()
        self.assertIn('regular health 40 (1xH15 + 1xH25)', out_mix)
        self.assertIn(
            'standard loose ammo rockets 25 (1sm+2big), cells 12 (0sm+1big), nails 25 (1sm+0big), shells 60 (1sm+1big)',
            out_mix,
        )

        # print_report() stays backward-compatible with reports lacking loose_ammo_boxes
        buf_legacy = io.StringIO()
        with contextlib.redirect_stdout(buf_legacy):
            itemprofile.print_report({
                'map': 'test_health_mix',
                'hypothetical': False,
                'supply': {
                    'counts': {'H15': 3, 'H25': 4, 'MH': 1},
                    'regular_health': 145,
                    'loose_ammo': {'shells': 0, 'nails': 0, 'rockets': 0, 'cells': 0},
                },
            })
        self.assertIn('regular health 145 (3xH15 + 4xH25)', buf_legacy.getvalue())

    @unittest.skipUnless(HAS_NUMBA, 'numba not installed')
    def test_cached_numba_kernels_do_not_bake_games_constants(self):
        import numpy as np
        import vprofile

        game_globals = {
            'STEP', 'JUMP', 'EYE', 'BODY', 'HULL_Z', 'HULL_TOP', 'HULL_HALF',
            'HEAD', 'WALK_SPEED', 'GRAVITY', 'MAX_VELOCITY', 'PUSH_DEFAULT_SPEED',
        }
        for fname in ('vprofile.py', 'combatprofile.py', 'ctfprofile.py', 'q2modes.py'):
            tree = ast.parse((QMAP_DIR / fname).read_text(encoding='utf-8'))
            for node in ast.walk(tree):
                if not isinstance(node, ast.FunctionDef):
                    continue
                is_njit = any(
                    (isinstance(d, ast.Name) and d.id == 'njit')
                    or (isinstance(d, ast.Call) and isinstance(d.func, ast.Name) and d.func.id == 'njit')
                    for d in node.decorator_list
                )
                if not is_njit:
                    continue
                leaked = sorted({
                    n.id for n in ast.walk(node)
                    if isinstance(n, ast.Name) and n.id in game_globals
                })
                self.assertEqual(
                    leaked, [],
                    f'{fname}:{node.lineno} @njit {node.name} closes over games.py globals {leaked}',
                )

        # Runtime check: a 40u step wall at x=16 blocks at step=18 but is stepped over at step=60
        # using the exact same compiled/cached _trace_wall1 kernel.
        # Solid block occupies x >= 16 AND z <= 64 (hull-1 ceiling of a 40u step above floor f=0).
        pn = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        pd = np.array([16.0, 64.0], dtype=np.float64)
        # Clipnode 0: x >= 16 (front=child 0 -> node 1; back=child 1 -> empty -1)
        # Clipnode 1: z >= 64 (front=child 0 -> empty -1; back=child 1 -> solid -2)
        cplane = np.array([0, 1], dtype=np.int32)
        cchild = np.array([[1, -1], [-1, -2]], dtype=np.int32)
        roots = np.array([0], dtype=np.int64)

        hit18, d18, _, _, _, _ = vprofile._trace_wall1(
            roots, cplane, cchild, pn, pd, 0.0, 0.0, 0.0, 1.0, 0.0, 64.0, 24.0, 18.0
        )
        hit60, d60, _, _, _, _ = vprofile._trace_wall1(
            roots, cplane, cchild, pn, pd, 0.0, 0.0, 0.0, 1.0, 0.0, 64.0, 24.0, 60.0
        )
        self.assertTrue(hit18)
        self.assertAlmostEqual(d18, 16.0, delta=0.2)
        self.assertFalse(hit60)
        self.assertAlmostEqual(d60, 64.0, delta=0.2)

    def test_items_md_documents_q2_respawn_table_and_sources(self):
        text = (QMAP_DIR / 'ITEMS.md').read_text(encoding='utf-8')
        self.assertIn('Quake 2 items and respawn timers', text)
        self.assertIn('601a8df', text)
        self.assertNotIn('| `weapon_blaster` |', text)
        for cls in games.Q2.items:
            self.assertIn(f'`{cls}`', text, f'{cls} missing from qmap/ITEMS.md')

    def test_q2_movers_double_jump_and_rj_defaults(self):
        # Q2 g_func.c mover defaults & spawnflag bit meanings
        self.assertEqual(games.Q2.movers['func_plat'].default_speed, 200.0)
        self.assertEqual(games.Q2.movers['func_plat'].default_accel, 50.0)
        self.assertEqual(games.Q2.movers['func_plat'].default_decel, 50.0)
        self.assertEqual(games.Q2.movers['func_plat'].spawnflag_bits, {1: 'PLAT_LOW_TRIGGER'})
        self.assertEqual(games.Q2.movers['func_door'].spawnflag_bits[4], 'DOOR_CRUSHER')
        self.assertNotIn(2, games.Q2.movers['func_door'].spawnflag_bits)
        self.assertEqual(games.Q2.movers['func_door_rotating'].default_distance, 90.0)
        self.assertEqual(games.Q2.movers['func_door_rotating'].spawnflag_bits[64], 'DOOR_X_AXIS')
        self.assertEqual(games.Q2.movers['func_door_rotating'].spawnflag_bits[128], 'DOOR_Y_AXIS')
        self.assertEqual(games.Q2.movers['func_door_secret'].spawnflag_bits[1], 'SECRET_ALWAYS_SHOOT')
        self.assertEqual(games.Q2.movers['func_train'].spawnflag_bits, {1: 'TRAIN_START_ON', 2: 'TRAIN_TOGGLE', 4: 'TRAIN_BLOCK_STOPS'})
        self.assertEqual(games.Q2.double_jump_carry_vel, 180.0)

        # Q2 RJ defaults derive from games.Q2.weapons['rocket']
        q2_rj = games.Q2.rj_defaults()
        self.assertEqual(q2_rj['rocket_speed'], 650.0)
        self.assertEqual(q2_rj['splash_damage'], 120.0)
        self.assertEqual(q2_rj['splash_radius'], 120.0)
        self.assertGreater(q2_rj['self_damage'], 40.0)
        self.assertGreater(q2_rj['max_z'], 200.0)
        # QW defaults stay unchanged
        qw_rj = games.QW.rj_defaults()
        self.assertEqual(qw_rj['max_z'], 240.0)
        self.assertEqual(qw_rj['health_cost'], 40.0)


if __name__ == '__main__':
    unittest.main()
