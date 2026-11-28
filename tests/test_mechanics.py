"""Self-contained generated-map mechanics, clearance and runtime audit regressions."""
from contextlib import redirect_stdout
import io
import math
from pathlib import Path
import tempfile
import unittest

from test_primitives import _load_template, _build_and_dump, _parse_map_clean
import check
import collide_cmp
import texcheck


class TestMechanics(unittest.TestCase):
    def test_profile_uvs_are_local_but_turbulent_curtains_remain_world_aligned(self):
        template = _load_template(layout_src='', items_src='')
        profiles = [[(16, 32), (48, 32), (48, 64), (16, 64)],
                    [(16, 32), (32, 32), (48, 48), (48, 64)]]
        for axis in ('x', 'y'):
            for profile in profiles:
                with self.subTest(axis=axis, profile=profile), tempfile.TemporaryDirectory() as temporary:
                    first = template['profile_brush'](profile, axis, 71, 79, 'bk_wlamp')
                    translated = [(across + 113, height + 37) for across, height in profile]
                    second = template['profile_brush'](translated, axis, 142, 150, 'bk_wlamp')
                    first_path, second_path = Path(temporary) / 'first.map', Path(temporary) / 'second.map'
                    for path, brush in ((first_path, first), (second_path, second)):
                        path.write_text('{ "classname" "func_button"\n' + brush + '\n}')
                    first_faces, *_ = texcheck.map_data(first_path)
                    second_faces, *_ = texcheck.map_data(second_path)
                    for before, after in zip(first_faces, second_faces):
                        self.assertTrue(abs(before.uv(before.vertices.mean(axis=0)) - after.uv(after.vertices.mean(axis=0))).max() < 0.01)
                        if len(profile) == 4 and profile[1][1] == profile[0][1] and profile[2][0] == profile[1][0]:
                            self.assertTrue(abs(before.uv(before.vertices).min(axis=0)).max() < 0.01)
        template['tele_gate'](32, 128, 0, 0, 0, 0, 0, side='+y', sym=False)
        with tempfile.TemporaryDirectory() as temporary:
            source, _, _ = _build_and_dump(template, temporary)
            faces, *_ = texcheck.map_data(source)
            self.assertTrue(all(not face.shifts.any() for face in faces if face.texture.startswith('*')))
            report = texcheck.audit(source, wad_paths=[])
            self.assertFalse(any(finding['code'] == 'wall-u-phase' and
                                 all(face['texture'] == 'bk_trim' for face in finding.get('faces', []))
                                 for finding in report['findings']))

    def test_gate_curtain_is_inside_frame_and_trigger_stays_in_front_of_wall(self):
        for side in ('-x', '+x', '-y', '+y'):
            with self.subTest(side=side), tempfile.TemporaryDirectory() as temporary:
                template = _load_template(layout_src='', items_src='')
                axis = 0 if side.endswith('x') else 1
                sign = -1 if side.startswith('-') else 1
                center = [32, 32]
                center[axis] = sign * 1504
                template['tele_gate'](*center, 0, 0, 0, 0, 0, side=side, sym=False)
                source, _, data = _build_and_dump(template, temporary)
                entities = list(collide_cmp.entities(source.read_text(), with_keys=True))
                curtain = next(brushes for brushes, classname, _keys in entities if classname == 'func_illusionary')
                frames = next(brushes for brushes, classname, _keys in entities if classname == 'func_detail_illusionary')
                curtain_bounds = collide_cmp.parse_brush(curtain[0])[:2]
                for brush in frames:
                    frame_bounds = collide_cmp.parse_brush(brush)[:2]
                    self.assertLessEqual(frame_bounds[0][axis], curtain_bounds[0][axis])
                    self.assertGreaterEqual(frame_bounds[1][axis], curtain_bounds[1][axis])
                trigger = data['teleports'][0][0]
                wall = center[axis]
                self.assertEqual(sorted((wall, wall - sign * 16)), [trigger[axis], trigger[axis + 2]])
                mat = template['FLOOR_DECALS'][0][:4]
                self.assertIn(wall - sign * 16, (mat[axis], mat[axis + 2]))

    def test_fixture_alignment_symmetry_contents_and_clearance(self):
        for symmetry in ('none', 'rotate', 'mirror'):
            with self.subTest(symmetry=symmetry):
                layout = """
carve((-640, -512, 640, 512), 0, 192, 'room', sym=False)
tele_recess(640, 0, 0, 128, 128, 0, 180, side='+x')
tele_gate(128, -512, 0, 128, 128, 0, 0, side='-y')
spawn(0, 256, 0, 0, sym=False)
"""
                template = _load_template(symmetry, layout_src=layout, items_src='')
                expected = 2 if symmetry == 'none' else 4
                self.assertEqual(len(template['TELE_FIXTURES']), expected)
                for fixture in template['TELE_FIXTURES']:
                    across_axis = 1 if fixture['side'].endswith('x') else 0
                    self.assertEqual((fixture['center'][across_axis] - 32) % 64, 0)
                with tempfile.TemporaryDirectory() as temporary:
                    source, _, data = _build_and_dump(template, temporary)
                    _, warnings, _ = _parse_map_clean(source)
                    self.assertEqual(warnings, [])
                    self.assertEqual(check.check_mechanics(data), [])
                    entities = list(collide_cmp.entities(source.read_text(), with_keys=True))
                    curtains = [entity for entity in entities if entity[1] == 'func_illusionary']
                    self.assertEqual(len(curtains), expected)
                    for brushes, _classname, _properties in curtains:
                        self.assertTrue(all(tex.startswith('*') for brush in brushes for tex in collide_cmp.parse_brush(brush)[5]))
                    for brushes, classname, _properties in entities:
                        if classname == 'func_detail_illusionary':
                            self.assertFalse(any(tex.startswith('*') or tex.startswith('sky') for brush in brushes for tex in collide_cmp.parse_brush(brush)[5]))
                    report = texcheck.audit(source, wad_paths=[])
                    self.assertFalse(any(finding['code'] == 'illusionary-contents' for finding in report['findings']))
                self.assertIsNone(template['_lamp_spot']((560, -64, 640, 128), 608, 32, 192, reach=0))
                data['teleports'][0][4] += 16
                self.assertTrue(any('destination' in finding for finding in check.check_mechanics(data)))

    def test_fixture_exit_warns_on_spawn_body_overlap_not_touching_or_stacked_bodies(self):
        layout = """
carve((-512,-512,512,512),0,256,'room',sym=False)
tele_gate(512,0,0,128,128,0,180,side='+x',sym=False)
"""
        template = _load_template(layout_src=layout, items_src='')
        with tempfile.TemporaryDirectory() as temporary:
            _, _, data = _build_and_dump(template, temporary)
        self.assertEqual(check.check_mechanics(data), [])
        cases = [(0, 0, 0, True), (31, 31, 0, True), (32, 0, 0, False), (0, 32, 0, False),
                 (0, 0, 55, True), (0, 0, 56, False), (0, 0, -55, True), (0, 0, -56, False), (128, 0, 0, False)]
        for kind, key in (('spawn', 'spawns'), ('team spawn', 'team_spawns')):
            for offset_x, offset_y, floor, overlaps in cases:
                with self.subTest(kind=kind, offset=(offset_x, offset_y, floor)):
                    data[key] = [[128 + offset_x, 128 + offset_y, floor, 0, 'test' if key == 'spawns' else 2]]
                    findings = check.check_mechanics(data)
                    expected = f'teleporter #0: destination overlaps {kind} #0 standing player body (telefrag risk)'
                    self.assertEqual(findings, [expected] if overlaps else [])
            data[key] = []

    def test_movers_are_runtime_submodels_with_independent_symmetric_targets(self):
        layout = """
carve((-768, -384, 768, 384), -16, 384, 'room', sym=False)
plat((128, -128, 224, -32), 0, 128)
door((384, -64, 512, -48), -16, 112,
     button={'rect': (384, 64, 392, 96), 'z0': 16, 'z1': 48, 'angle': 0, 'health': 1})
"""
        for symmetry in ('none', 'rotate', 'mirror'):
            with self.subTest(symmetry=symmetry), tempfile.TemporaryDirectory() as temporary:
                template = _load_template(symmetry, layout_src=layout, items_src='')
                source, _, data = _build_and_dump(template, temporary)
                self.assertEqual(check.check_mechanics(data), [])
                entities = [entity for entity in collide_cmp.entities(source.read_text(), with_keys=True)
                            if entity[1] in ('func_plat', 'func_door', 'func_button')]
                self.assertEqual(len(entities), 3 if symmetry == 'none' else 6)
                doors = [keys for _brushes, classname, keys in entities if classname == 'func_door']
                buttons = [keys for _brushes, classname, keys in entities if classname == 'func_button']
                self.assertEqual({keys['targetname'] for keys in doors}, {keys['target'] for keys in buttons})
                self.assertEqual(len({keys['targetname'] for keys in doors}), len(doors))
                self.assertTrue(all(keys['health'] == '1' for keys in buttons))
                self.assertTrue(all(keys['height'] == '128' for _brushes, classname, keys in entities if classname == 'func_plat'))
                self.assertTrue(all(keys['spawnflags'] == '4' for keys in doors))
                data['cols'][int((128 - data['XMIN']) / 16)][int((-128 - data['YMIN']) / 16)].append([160, 176, None])
                findings = check.check_mechanics(data)
                self.assertTrue(any('rider shaft' in finding for finding in findings))

    def test_invalid_settings_and_unsafe_travel_are_rejected_or_reported(self):
        template = _load_template(layout_src="carve((-512,-512,512,512),0,256,'room',sym=False)", items_src='')
        with self.assertRaises(AssertionError):
            template['plat']((0, 0, 32, 32), 0, 128)
        with self.assertRaises(AssertionError):
            template['door']((0, 0, 128, 16), 0, 128, lip=0)
        with self.assertRaises(AssertionError):
            template['door']((0, 0, 128, 16), 0, 128,
                             button={'rect': (0, 64, 8, 96), 'z0': 32, 'z1': 64, 'angle': 0, 'lip': 16})
        self.assertEqual(template['MOVERS'], [])
        with self.assertRaises(AssertionError):
            template['tele_gate'](0, 0, 0, 0, 0, 0, 0, frame='*water')
        template['plat']((128, 128, 224, 224), 0, 240)
        template['door']((-256, -128, -240, 0), 0, 64, angle=0)
        with tempfile.TemporaryDirectory() as temporary:
            _, _, data = _build_and_dump(template, temporary)
        findings = check.check_mechanics(data)
        self.assertTrue(any('swept brush' in finding for finding in findings))
        self.assertTrue(any('rider shaft' in finding for finding in findings))
        self.assertTrue(any('player-sized passage' in finding for finding in findings))

    def test_vertical_door_clearance_handles_both_travel_directions(self):
        for angle in (-1, -2):
            for height in (48, 128):
                with self.subTest(angle=angle, height=height), tempfile.TemporaryDirectory() as temporary:
                    layout = f"""
carve((-256,-256,256,256),-128,384,'room',sym=False)
door((-64,0,64,16),0,{height},angle={angle},sym=False)
"""
                    template = _load_template(layout_src=layout, items_src='')
                    _, _, data = _build_and_dump(template, temporary)
                    findings = check.check_mechanics(data)
                    self.assertEqual(any('player-sized passage' in finding for finding in findings), height == 48)
                    if height == 128:
                        self.assertEqual(findings, [])

    def test_horizontal_door_can_retract_into_a_solid_wall_without_a_pocket(self):
        for angle in (0, 180):
            with self.subTest(angle=angle), tempfile.TemporaryDirectory() as temporary:
                layout = f"""
carve((-256,-256,256,-16),0,192,'room',sym=False)
carve((-256,0,256,256),0,192,'room',sym=False)
carve((-64,-16,64,0),0,128,'room',door=True,sym=False)
door((-64,-16,64,0),0,128,angle={angle},sym=False)
spawn(0,-128,0,90,sym=False)
spawn(0,128,0,270,sym=False)
"""
                template = _load_template(layout_src=layout, items_src='')
                _, _, data = _build_and_dump(template, temporary)
                result = check.check_map(data, quiet=True)
                for key in ('mechanics', 'problems', 'slots', 'pockets'):
                    self.assertEqual(result[key], [], key)
                data['movers'][0]['delta'][0] = data['NX'] * data['C']
                self.assertTrue(any('leaves map bounds' in finding for finding in check.check_mechanics(data)))
                data['movers'][0]['delta'][0] = 120
                data['movers'][0]['rect'][0] -= 16
                self.assertTrue(any('closed brush' in finding for finding in check.check_mechanics(data)))

    def test_shoot_buttons_need_an_exposed_face_not_a_touch_stance(self):
        for angle in (0, 90, 180, 270):
            with self.subTest(angle=angle), tempfile.TemporaryDirectory() as temporary:
                layout = f"""
carve((-512,-512,512,512),0,256,'room',sym=False)
carve((64,64,256,256),-128,256,'room',sym=False)
door((-128,-128,0,-112),0,128,
     button={{'rect':(128,128,160,160),'z0':96,'z1':128,'angle':{angle},'health':1}},sym=False)
"""
                template = _load_template(layout_src=layout, items_src='')
                _, _, data = _build_and_dump(template, temporary)
                self.assertEqual(check.check_mechanics(data), [])
                data['movers'][1]['keys']['health'] = 0
                self.assertTrue(any('standing activation' in finding for finding in check.check_mechanics(data)))
                data['movers'][1]['keys']['health'] = 1
                data['cols'][int((128 - data['XMIN']) / 16) - 1][int((128 - data['YMIN']) / 16)].append([96, 128, None])
                data['cols'][int((160 - data['XMIN']) / 16)][int((128 - data['YMIN']) / 16)].append([96, 128, None])
                data['cols'][int((128 - data['XMIN']) / 16)][int((128 - data['YMIN']) / 16) - 1].append([96, 128, None])
                data['cols'][int((128 - data['XMIN']) / 16)][int((160 - data['YMIN']) / 16)].append([96, 128, None])
                self.assertTrue(any('activation face is buried' in finding for finding in check.check_mechanics(data)))

    def test_runtime_inventory_tracks_wiring_not_textures_and_preserves_static_policy(self):
        layout = """
carve((-256,-256,256,256),0,256,'room',sym=False)
door((-64,0,64,16),0,128,sym=False)
"""
        with tempfile.TemporaryDirectory() as temporary:
            template = _load_template(layout_src=layout, items_src='')
            first, _, _ = _build_and_dump(template, temporary, 'first')
            doors = [keys for _brushes, classname, keys in collide_cmp.entities(first.read_text(), with_keys=True)
                     if classname == 'func_door']
            self.assertEqual(doors[0]['spawnflags'], '0')
            template['lamp'](0, 8, 256, sym=False)
            self.assertEqual(template['lights'], [])
            second = Path(temporary) / 'second.map'
            second.write_text(first.read_text().replace('"speed" "100"', '"speed" "200"'))
            output = io.StringIO()
            with redirect_stdout(output):
                collide_cmp.report_runtime(first, second)
            self.assertIn('RUNTIME DECLARATIONS CHANGED: +1/-1', output.getvalue())
            self.assertIn('RUNTIME CHANGES BY CLASS: func_door +1/-1', output.getvalue())
            self.assertIn('EXCLUDED from static collision result', output.getvalue())
            second.write_text(first.read_text().replace('bk_base', 'bk_trim'))
            self.assertEqual(collide_cmp.runtime_entities(first), collide_cmp.runtime_entities(second))
            second.write_text(first.read_text().replace('bk_base', 'clip'))
            self.assertNotEqual(collide_cmp.runtime_entities(first), collide_cmp.runtime_entities(second))
            records = list(collide_cmp.entities('{ " classname " "func_plat" "speed" "100" "speed" "150" }', with_keys=True))
            self.assertEqual(records[0][2]['speed'], '150')
            self.assertEqual(records[0][1], 'func_plat')

    def test_runtime_report_names_changed_classes_and_empty_inventory(self):
        layout = """
door((-64,0,64,16),0,128,button={'rect':(128,64,136,96),'z0':32,'z1':64,'angle':0},sym=False)
"""
        with tempfile.TemporaryDirectory() as temporary:
            template = _load_template(layout_src=layout, items_src='')
            populated, _, _ = _build_and_dump(template, temporary)
            empty = Path(temporary) / 'empty.map'
            empty.write_text('{ "classname" "worldspawn" }')
            for before, after, label, counts in ((empty, populated, 'before', '+1/-0'), (populated, empty, 'after', '+0/-1')):
                output = io.StringIO()
                with redirect_stdout(output):
                    collide_cmp.report_runtime(before, after)
                self.assertIn(f'RUNTIME {label}: none', output.getvalue())
                self.assertIn(f'RUNTIME CHANGES BY CLASS: func_button {counts}, func_door {counts}', output.getvalue())
                self.assertTrue(all(line == line.rstrip() for line in output.getvalue().splitlines()))

    def test_default_demo_mechanics_are_clear_in_all_symmetry_modes(self):
        for symmetry in ('none', 'rotate', 'mirror'):
            with self.subTest(symmetry=symmetry), tempfile.TemporaryDirectory() as temporary:
                template = _load_template(symmetry)
                _, _, data = _build_and_dump(template, temporary)
                self.assertTrue(data['movers'])
                self.assertTrue(data['tele_fixtures'])
                doors = [mover for mover in data['movers'] if mover['classname'] == 'func_door']
                self.assertTrue(doors)
                self.assertTrue(all(mover['keys']['spawnflags'] == 0 and 'targetname' not in mover['keys'] for mover in doors))
                self.assertEqual(check.check_map(data, quiet=True)['mechanics'], [])
                for fixture in data['tele_fixtures']:
                    _rect, _floor, dx, dy, dz, _angle = data['teleports'][fixture['index']]
                    for spawn_x, spawn_y, spawn_z, *_rest in data['spawns'] + data['team_spawns']:
                        self.assertFalse(abs(dx - spawn_x) < 32 and abs(dy - spawn_y) < 32 and
                                         dz < spawn_z + check.HEAD and dz + check.HEAD > spawn_z)
                    pad = [(dx - 32, dy - 32), (dx + 32, dy - 32), (dx + 32, dy + 32), (dx - 32, dy + 32)]
                    for ax0, ay0, ax1, ay1, width, *_rest in data['diag_ramps']:
                        run = math.hypot(ax1 - ax0, ay1 - ay0)
                        across_x = -(ay1 - ay0) / run * width / 2
                        across_y = (ax1 - ax0) / run * width / 2
                        footprint = [(ax0 - across_x, ay0 - across_y), (ax1 - across_x, ay1 - across_y),
                                     (ax1 + across_x, ay1 + across_y), (ax0 + across_x, ay0 + across_y)]
                        self.assertAlmostEqual(check.poly_clip_area(pad, footprint), 0)

    def test_blocked_button_stance_and_overlapping_movers_are_reported(self):
        layout = """
carve((-512,-512,512,512),-16,384,'room',sym=False)
plat((128,-128,224,-32),0,128,sym=False)
door((384,-64,512,-48),-16,112,
     button={'rect':(384,64,392,96),'z0':16,'z1':48,'angle':0},sym=False)
"""
        template = _load_template(layout_src=layout, items_src='')
        with tempfile.TemporaryDirectory() as temporary:
            source, _, data = _build_and_dump(template, temporary)
            buttons = [keys for _brushes, classname, keys in collide_cmp.entities(source.read_text(), with_keys=True)
                       if classname == 'func_button']
            self.assertNotIn('health', buttons[0])
        data['movers'].append(dict(data['movers'][0]))
        horizontal = int((360 - data['XMIN']) / data['C'])
        vertical = int((80 - data['YMIN']) / data['C'])
        data['cols'][horizontal][vertical].append([-16, 320, None])
        findings = check.check_mechanics(data)
        self.assertTrue(any('standing activation' in finding for finding in findings))
        self.assertTrue(any('swept mover volumes overlap' in finding for finding in findings))

    def test_button_sweeps_participate_in_mover_overlap_checks(self):
        layout = """
carve((-512,-512,512,512),-16,384,'room',sym=False)
plat((128,-128,224,-32),0,128,sym=False)
door((-128,-64,0,-48),0,128,
     button={'rect':(320,64,328,96),'z0':32,'z1':64,'angle':0,'health':1},sym=False)
"""
        template = _load_template(layout_src=layout, items_src='')
        with tempfile.TemporaryDirectory() as temporary:
            _, _, data = _build_and_dump(template, temporary)
        self.assertEqual(check.check_mechanics(data), [])
        for target in data['movers'][:2]:
            with self.subTest(classname=target['classname']):
                data['movers'][2]['rect'] = list(target['rect'])
                findings = check.check_mechanics(data)
                self.assertTrue(any('swept mover volumes overlap' in finding and 'func_button' in finding and
                                    target['classname'] in finding for finding in findings))

    def test_one_shot_button_wait_is_preserved_and_other_nonpositive_values_rejected(self):
        button = dict(rect=(128, 64, 136, 96), z0=32, z1=64, angle=0, wait=-1)
        for symmetry in ('none', 'rotate', 'mirror'):
            with self.subTest(symmetry=symmetry), tempfile.TemporaryDirectory() as temporary:
                template = _load_template(symmetry, layout_src='', items_src='')
                for wait in (0, -2):
                    with self.assertRaises(AssertionError):
                        template['door']((128, -64, 256, -48), 0, 128, button=dict(button, wait=wait))
                    self.assertEqual(template['MOVERS'], [])
                template['door']((128, -64, 256, -48), 0, 128, button=button)
                source, _, _ = _build_and_dump(template, temporary)
                buttons = [keys for _brushes, classname, keys in collide_cmp.entities(source.read_text(), with_keys=True)
                           if classname == 'func_button']
                self.assertEqual(len(buttons), 1 if symmetry == 'none' else 2)
                self.assertTrue(all(keys['wait'] == '-1' for keys in buttons))


if __name__ == '__main__':
    unittest.main()
