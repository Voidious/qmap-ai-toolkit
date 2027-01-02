"""Self-contained generated-map mechanics, clearance and runtime audit regressions."""
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import math
from pathlib import Path
import re
import tempfile
import unittest

from _helpers import _build_and_dump, _dump_template_data, _load_template, _parse_map_clean
import check
import collide_cmp
import texcheck

_HAS_NUMBA = importlib.util.find_spec('numba') is not None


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
                self.assertEqual(len(frames), 5)
                for brush in frames:
                    frame_bounds = collide_cmp.parse_brush(brush)[:2]
                    self.assertLessEqual(frame_bounds[0][axis], curtain_bounds[0][axis])
                    self.assertGreaterEqual(frame_bounds[1][axis], curtain_bounds[1][axis])
                trigger = data['teleports'][0][0]
                wall = center[axis]
                self.assertEqual(sorted((wall, wall - sign * 16)), [trigger[axis], trigger[axis + 2]])
                mat = template['FLOOR_DECALS'][0][:4]
                self.assertIn(wall - sign * 16, (mat[axis], mat[axis + 2]))

    def test_tele_recess_caps_ceiling_at_height_and_emits_full_depth_inner_spandrels(self):
        floor, height = 16, 112
        for side in ('-x', '+x', '-y', '+y'):
            with self.subTest(side=side), tempfile.TemporaryDirectory() as temporary:
                axis = 0 if side.endswith('x') else 1
                across_axis = 1 - axis
                sign = -1 if side.startswith('-') else 1
                wall = sign * 256
                along = 32
                center = [wall, along] if axis == 0 else [along, wall]
                layout = f"""
carve((-256, -256, 256, 256), {floor}, {floor + height + 96}, 'room', sym=False)
tele_recess({center[0]}, {center[1]}, {floor}, 0, 0, {floor}, 0, side='{side}', height={height}, sym=False)
"""
                template = _load_template(layout_src=layout, items_src='')
                source, _, data = _build_and_dump(template, temporary)
                _, warnings, _ = _parse_map_clean(source)
                self.assertEqual(warnings, [])
                self.assertEqual(check.check_mechanics(data), [])

                # Carved recess ceiling sits flush at z + height (not z + height + 16)
                air = check.build_air(data['cols'], data['NX'], data['NY'], data['BOT'], data['TOP'])
                r_lo, r_hi = sorted((wall, wall + sign * 64))
                c_step, xmin, ymin = data['C'], data['XMIN'], data['YMIN']
                recess_cells = 0
                for n_coord in range(r_lo, r_hi, c_step):
                    for a_coord in range(along - 32, along + 32, c_step):
                        x_coord, y_coord = (n_coord, a_coord) if axis == 0 else (a_coord, n_coord)
                        ci = int((x_coord - xmin) // c_step)
                        cj = int((y_coord - ymin) // c_step)
                        self.assertEqual(air[ci][cj], [(floor, floor + height)])
                        recess_cells += 1
                self.assertEqual(recess_cells, 16)

                # Arch frame (5 brushes) + 2 inner bevel spandrels running the full 64u recess depth
                surface = wall + sign * 16
                frame_span = tuple(sorted((wall, wall - sign * 8)))
                recess_span = tuple(sorted((wall, wall + sign * 64)))
                curtain_span = tuple(sorted((surface, surface + sign * 4)))
                entities = list(collide_cmp.entities(source.read_text(), with_keys=True))
                frames = next(brushes for brushes, classname, _keys in entities if classname == 'func_detail_illusionary')
                self.assertEqual(len(frames), 7)

                outer_frames, spandrels = [], []
                for brush in frames:
                    parsed = collide_cmp.parse_brush(brush)
                    self.assertIsNotNone(parsed)
                    lo, hi, (normals, _dists), _is_aabb, _geom, textures, no_normal = parsed
                    self.assertEqual(no_normal, 0)
                    self.assertTrue(all(tex == 'bk_trim' for tex in textures))
                    span = (round(float(lo[axis])), round(float(hi[axis])))
                    if span == frame_span:
                        outer_frames.append(parsed)
                    elif span == recess_span:
                        spandrels.append(parsed)
                    else:
                        self.fail(f'unexpected func_detail_illusionary normal span {span}')
                self.assertEqual(len(outer_frames), 5)
                self.assertEqual(len(spandrels), 2)

                spandrel_boxes = sorted(
                    ((round(float(lo[across_axis])), round(float(hi[across_axis])),
                      round(float(lo[2])), round(float(hi[2])), len(textures))
                     for lo, hi, _planes, _is_aabb, _geom, textures, _nn in spandrels)
                )
                self.assertEqual(spandrel_boxes, [
                    (along - 32, along - 16, floor + height - 16, floor + height, 5),
                    (along + 16, along + 32, floor + height - 16, floor + height, 5),
                ])

                # Both spandrels expose inward-downward 45-degree bevel faces (CCW outward normals)
                # and share an exact opposite-normal separating plane with the chamfered warp curtain
                # (zero interior volume overlap across the curtain span).
                curtain_brushes = next(brushes for brushes, classname, _keys in entities if classname == 'func_illusionary')
                self.assertEqual(len(curtain_brushes), 1)
                c_lo, c_hi, (c_normals, c_dists), *_c_rest = collide_cmp.parse_brush(curtain_brushes[0])
                self.assertEqual((round(float(c_lo[axis])), round(float(c_hi[axis]))), curtain_span)
                self.assertGreaterEqual(curtain_span[0], recess_span[0])
                self.assertLessEqual(curtain_span[1], recess_span[1])

                inv_sqrt2 = 1.0 / math.sqrt(2.0)
                diag_signs = set()
                for _lo, _hi, (normals, dists), *_rest in spandrels:
                    diags = [
                        (n, d) for n, d in zip(normals, dists)
                        if abs(n[2] + inv_sqrt2) < 1e-4 and abs(abs(n[across_axis]) - inv_sqrt2) < 1e-4
                    ]
                    self.assertEqual(len(diags), 1)
                    s_n, s_d = diags[0]
                    diag_signs.add(1 if s_n[across_axis] > 0 else -1)
                    opposing = [
                        (cn, cd) for cn, cd in zip(c_normals, c_dists)
                        if abs(float(cn @ s_n) + 1.0) < 1e-4 and abs(float(cd) + float(s_d)) < 1e-4
                    ]
                    self.assertEqual(len(opposing), 1)
                self.assertEqual(diag_signs, {-1, 1})

                # Spandrel bevel UV matches arch-frame shoulder inner bevel across the wall seam
                faces, *_ = texcheck.map_data(source)
                bevel_faces = [
                    face for face in faces
                    if face.texture == 'bk_trim'
                    and abs(face.normal[2] + inv_sqrt2) < 1e-4
                    and abs(abs(face.normal[across_axis]) - inv_sqrt2) < 1e-4
                ]
                self.assertEqual(len(bevel_faces), 4)
                for across_sign, sample_across in ((1, along - 24.0), (-1, along + 24.0)):
                    pair = [f for f in bevel_faces if (1 if f.normal[across_axis] > 0 else -1) == across_sign]
                    self.assertEqual(len(pair), 2)
                    seam_pt = (float(wall), sample_across, floor + height - 8.0) if axis == 0 else (sample_across, float(wall), floor + height - 8.0)
                    self.assertTrue(abs(pair[0].uv(seam_pt) - pair[1].uv(seam_pt)).max() < 0.01)

                report = texcheck.audit(source, wad_paths=[])
                self.assertEqual(report['findings'], [])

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
        template = _load_template(layout_src=layout, items_src='', bounds='auto')
        data = _dump_template_data(template)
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
     button={'rect': (760, 64, 768, 96), 'z0': 16, 'z1': 48, 'angle': 0, 'health': 1})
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
        template = _load_template(layout_src="carve((-512,-512,512,512),0,256,'room',sym=False)", items_src='', bounds='auto')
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
        data = _dump_template_data(template)
        findings = check.check_mechanics(data)
        self.assertTrue(any('swept brush' in finding for finding in findings))
        self.assertTrue(any('rider shaft' in finding for finding in findings))
        self.assertTrue(any('player-sized passage' in finding for finding in findings))

    def test_vertical_door_clearance_handles_both_travel_directions(self):
        for angle in (-1, -2):
            for height in (48, 64, 128):
                # Default lip=8: height=64 retracts by exact 56u (solid in qbsp hull 1) -> flagged.
                with self.subTest(angle=angle, height=height), tempfile.TemporaryDirectory() as temporary:
                    layout = f"""
carve((-256,-256,256,256),-128,384,'room',sym=False)
door((-64,0,64,16),0,{height},angle={angle},sym=False)
"""
                    template = _load_template(layout_src=layout, items_src='', bounds='auto')
                    data = _dump_template_data(template)
                    findings = check.check_mechanics(data)
                    self.assertEqual(any('player-sized passage' in finding for finding in findings), height in (48, 64))
                    if height == 128:
                        self.assertEqual(findings, [])

    def test_mechanics_rejects_exact_56u_headroom_and_accepts_57u(self):
        for ceil_z, expect_ok in ((56, False), (57, True)):
            with self.subTest(ceil_z=ceil_z):
                layout = f"""
carve((-256, -256, 256, 256), 0, {ceil_z}, 'room', sym=False)
teleporter((-192, -64, -128, 64), 0, 64, 0, 0, 0, sym=False)
"""
                template = _load_template(layout_src=layout, items_src='', bounds='auto')
                data = _dump_template_data(template)
                findings = check.check_mechanics(data)
                if expect_ok:
                    self.assertEqual(findings, [], findings)
                else:
                    self.assertTrue(
                        any('destination lacks supported' in f for f in findings),
                        f'exact 56u headroom must fail teleporter destination stance: {findings}',
                    )

        # func_plat rider shaft: exact 56u above raised top (z=128 -> ceil=184) fails; 57u (185) passes.
        for ceil_z, expect_ok in ((184, False), (185, True)):
            with self.subTest(plat_ceil=ceil_z):
                layout = f"""
carve((-256, -256, 256, 256), -16, {ceil_z}, 'room', sym=False)
plat((0, -48, 96, 48), 0, 128, sym=False)
"""
                template = _load_template(layout_src=layout, items_src='', bounds='auto')
                data = _dump_template_data(template)
                findings = check.check_mechanics(data)
                self.assertEqual(any('rider shaft' in f for f in findings), not expect_ok, findings)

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
                template = _load_template(layout_src=layout, items_src='', bounds='auto')
                data = _dump_template_data(template)
                result = check.check_map(data, quiet=True)
                for key in ('mechanics', 'problems', 'slots', 'pockets'):
                    self.assertEqual(result[key], [], key)
                data['movers'][0]['delta'][0] = data['NX'] * data['C']
                self.assertTrue(any('leaves map bounds' in finding for finding in check.check_mechanics(data)))
                data['movers'][0]['delta'][0] = 120
                data['movers'][0]['rect'][0] -= 16
                self.assertTrue(any('closed brush' in finding for finding in check.check_mechanics(data)))

    def test_shoot_buttons_need_an_exposed_face_not_a_touch_stance(self):
        back_fills = {
            0: (160, 128, 176, 160),
            90: (128, 160, 160, 176),
            180: (112, 128, 128, 160),
            270: (128, 112, 160, 128),
        }
        for angle in (0, 90, 180, 270):
            with self.subTest(angle=angle), tempfile.TemporaryDirectory() as temporary:
                layout = f"""
carve((-512,-512,512,512),0,256,'room',sym=False)
carve((64,64,256,256),-128,256,'room',sym=False)
fill({back_fills[angle]},-128,160,'pillar',sym=False)
door((-128,-128,0,-112),0,128,
     button={{'rect':(128,128,160,160),'z0':96,'z1':128,'angle':{angle},'health':1}},sym=False)
"""
                template = _load_template(layout_src=layout, items_src='', bounds='auto')
                data = _dump_template_data(template)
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
            second.write_text(first.read_text().replace('bk_door', 'bk_trim'))
            self.assertEqual(collide_cmp.runtime_entities(first), collide_cmp.runtime_entities(second))
            second.write_text(first.read_text().replace('bk_door', 'clip').replace('bk_trim', 'clip'))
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
            with self.subTest(symmetry=symmetry):
                template = _load_template(symmetry)
                data = _dump_template_data(template)
                self.assertTrue(data['movers'])
                self.assertTrue(data['tele_fixtures'])
                doors = [mover for mover in data['movers'] if mover['classname'] == 'func_door']
                buttons = [mover for mover in data['movers'] if mover['classname'] == 'func_button']
                self.assertTrue(doors)
                self.assertTrue(buttons)
                untargeted_doors = [m for m in doors if 'targetname' not in m['keys']]
                targeted_doors = [m for m in doors if 'targetname' in m['keys']]
                expected_targeted = 1 if symmetry == 'none' else 2
                self.assertEqual(len(untargeted_doors), 1)
                self.assertEqual(len(targeted_doors), expected_targeted)
                self.assertEqual(len(buttons), 2 * expected_targeted)
                self.assertTrue(all(m['keys']['spawnflags'] == 0 for m in untargeted_doors))
                self.assertTrue(all(m['keys']['spawnflags'] == 4 for m in targeted_doors))
                door_targets = [m['keys']['targetname'] for m in targeted_doors]
                self.assertEqual(len(set(door_targets)), expected_targeted)
                self.assertEqual(set(door_targets), {b['keys']['target'] for b in buttons})
                self.assertTrue(any(not b['keys'].get('health') for b in buttons))
                self.assertTrue(any(b['keys'].get('health', 0) > 0 for b in buttons))
                res = check.check_map(data, quiet=True)
                self.assertEqual(res['mechanics'], [])
                self.assertEqual(res['problems'], [])
                self.assertEqual(res['traps'], [])
                self.assertEqual(res['pockets'], [])
                self.assertEqual(res['wiring_warnings'], [])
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
     button={'rect':(504,64,512,96),'z0':32,'z1':64,'angle':0,'health':1},sym=False)
"""
        template = _load_template(layout_src=layout, items_src='', bounds='auto')
        data = _dump_template_data(template)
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

    def test_jumppad_explicit_speed_writes_tenths_and_preserves_json_pushes(self):
        layout = """
carve((-512, -256, 512, 256), 0, 384, 'room', sym=False)
jumppad((64, -32, 128, 32), 0, 320, 0, 128, 650, -70, 0)
"""
        for symmetry, expected_yaws in (('none', [0.0]), ('rotate', [0.0, 180.0]), ('mirror', [0.0, 180.0])):
            with self.subTest(symmetry=symmetry), tempfile.TemporaryDirectory() as temporary:
                template = _load_template(symmetry, layout_src=layout, items_src='')
                source, _, data = _build_and_dump(template, temporary)
                push_ents = [keys for _brushes, classname, keys in collide_cmp.entities(source.read_text(), with_keys=True)
                             if classname == 'trigger_push']
                self.assertEqual(len(push_ents), len(expected_yaws))
                self.assertEqual(len(data['pushes']), len(expected_yaws))
                for ent_keys, exp_yaw in zip(push_ents, expected_yaws):
                    # 650 u/s launch speed -> trigger_push speed key = 65 (x10 in id QC / KTX)
                    self.assertEqual(ent_keys['speed'], '65')
                    p, yw, roll = [float(v) for v in ent_keys['angles'].split()]
                    self.assertEqual((p, yw, roll), (-70.0, exp_yaw, 0.0))
                # JSON pushes keep [r, z, dx, dy, dz, ang] schema
                self.assertEqual(data['pushes'][0][:5], [[64, -32, 128, 32], 0, 320, 0, 128])
                self.assertNotIn('push_meta', data)

    def test_jumppad_push_once_and_not_deathmatch_export_push_meta_and_check_parity(self):
        # Upper gallery at z=160 reachable only via jumppad; push_once=True (1) and
        # NOT_DEATHMATCH (2048) must be exported in JSON `push_meta` and skipped by check.py
        # in non-SP modes (matching vprofile.py), while remaining active in --mode sp.
        for label, extra_kw, exp_sf in (
            ('active', '', None),
            ('push_once', ', push_once=True', 1),
            ('not_dm', ', spawnflags=2048', 2048),
            ('both', ', push_once=True, spawnflags=2048', 2049),
        ):
            layout = f"""
carve((-256, -128, 128, 128), 0, 384, 'low', sym=False)
carve((128, -128, 384, 128), 160, 384, 'high', sym=False)
jumppad((-64, -32, 0, 32), 0, 224, 0, 160, sym=False{extra_kw})
spawn(-160, 0, 0, 0, sym=False)
spawn(288, 0, 160, 180, sym=False)
player_start(-160, 0, 0, 0)
trigger_changelevel((256, -64, 352, 64), 160, 288, next_map='e1m2')
"""
            with self.subTest(case=label), tempfile.TemporaryDirectory() as temporary:
                template = _load_template('none', layout_src=layout, items_src='')
                _, jpath, data = _build_and_dump(template, temporary)
                res_arena = check.check_map(data, quiet=True)
                if exp_sf is None:
                    self.assertNotIn('push_meta', data)
                    self.assertEqual(res_arena['problems'], [])
                else:
                    self.assertEqual(data.get('push_meta'), {'0': {'spawnflags': exp_sf}})
                    self.assertTrue(res_arena['problems'], f'arena {label} should flag unreachable gallery')
                res_sp = check.check_map(data, quiet=True, mode='sp')
                self.assertEqual(res_sp['sp_problems'], [], f'sp {label} should allow push pad')

    def test_jumppad_auto_computes_speed_pitch_yaw_and_rejects_invalid_inputs(self):
        template = _load_template('none', layout_src='', items_src='')
        # Auto-computed speed from destination + explicit pitch (ca_drydock_b1 geometry:
        # pad (672, 176, 736, 240) centered at (704, 208, -120) -> destination (448, 64, +160))
        sp_key, pitch, yaw = template['_jumppad_params']((672, 176, 736, 240), -120, 448, 64, 160, pitch=-80)
        self.assertEqual(pitch, -80.0)
        self.assertAlmostEqual(yaw, 209.4, places=1)
        self.assertTrue(85.0 < sp_key < 92.0, f'expected tenths key ~88.3, got {sp_key}')

        # Auto-computed speed + pitch + yaw (all omitted)
        sp_auto, p_auto, y_auto = template['_jumppad_params']((672, 176, 736, 240), -120, 448, 64, 160)
        self.assertLess(p_auto, -68.0)
        self.assertAlmostEqual(y_auto, 209.4, places=1)
        self.assertTrue(65.0 < sp_auto < 76.0, f'expected tenths key ~70.9, got {sp_auto}')

        # Too-shallow pitch for steep climb (ascending-only at destination) raises ValueError
        with self.assertRaises(ValueError):
            template['_jumppad_params']((672, 176, 736, 240), -120, 448, 64, 160, pitch=-55)
        # Non-negative pitch raises ValueError when solving speed
        with self.assertRaises(ValueError):
            template['_jumppad_params']((-32, -32, 32, 32), 0, 256, 0, 128, pitch=70)
        # Non-positive explicit speed raises ValueError
        with self.assertRaises(ValueError):
            template['_jumppad_params']((-32, -32, 32, 32), 0, 256, 0, 128, speed=0, pitch=-70, yaw=0)
        # Raw trigger_push key (< 150 u/s) raises ValueError instead of silently writing 10x weaker pad
        for legacy_key in (58, 68, 91, 149):
            with self.subTest(legacy_key=legacy_key), self.assertRaisesRegex(ValueError, 'raw trigger_push key'):
                template['_jumppad_params']((-32, -32, 32, 32), 0, 256, 0, 128, speed=legacy_key, pitch=-70, yaw=0)
        sp_min, _, _ = template['_jumppad_params']((-32, -32, 32, 32), 0, 256, 0, 128, speed=150, pitch=-70, yaw=0)
        self.assertEqual(sp_min, 15)
        # Exceeding sv_maxvelocity (2000 u/s) raises ValueError (both auto and explicit speed)
        with self.assertRaises(ValueError):
            template['_jumppad_params']((-32, -32, 32, 32), 0, 4096, 0, 128, pitch=-70)
        with self.assertRaisesRegex(ValueError, 'sv_maxvelocity'):
            template['_jumppad_params']((-32, -32, 32, 32), 0, 256, 0, 128, speed=3000, pitch=-70, yaw=0)
        # Explicit speed enforces pitch in [-90, 0) (allowing straight-up launchers) and finite inputs
        for bad_pitch in (70, 0, -90.1, float('nan')):
            with self.subTest(bad_pitch=bad_pitch), self.assertRaises(ValueError):
                template['_jumppad_params']((-32, -32, 32, 32), 0, 256, 0, 128, speed=700, pitch=bad_pitch, yaw=0)
        # Straight-up (-90) works with explicit speed (even with destination directly overhead),
        # but is still rejected when auto-solving speed
        self.assertEqual(
            template['_jumppad_params']((-32, -32, 32, 32), 0, 0, 0, 256, speed=700, pitch=-90),
            (70, -90.0, 0.0),
        )
        with self.assertRaises(ValueError):
            template['_jumppad_params']((-32, -32, 32, 32), 0, 256, 0, 128, pitch=-90)
        with self.assertRaises(ValueError):
            template['_jumppad_params']((-32, -32, 32, 32), 0, 256, 0, 128, speed=float('inf'), pitch=-70, yaw=0)

    def test_jumppad_setback_clears_recessed_ledge_lip_and_validates(self):
        template = _load_template('none', layout_src='', items_src='')
        # Opus repro: pad (-704, 544, -640, 608) at z=8 -> dest (-896, 576, 224),
        # solid ledge edge at x=-768 (128u in front of destination).
        sp0, p0, y0 = template['_jumppad_params']((-704, 544, -640, 608), 8, -896, 576, 224)
        sp_s, p_s, y_s = template['_jumppad_params']((-704, 544, -640, 608), 8, -896, 576, 224, setback=128)
        self.assertEqual(y0, 180.0)
        self.assertEqual(y_s, 180.0)
        self.assertLess(p_s, p0)
        self.assertGreater(sp_s, sp0)
        # Explicit shallow pitch (-70) clips the ledge face at setback=128 and raises
        with self.assertRaisesRegex(ValueError, 'clips ledge face'):
            template['_jumppad_params']((-704, 544, -640, 608), 8, -896, 576, 224, pitch=-70, setback=128)
        # Near-zero clearance explicit pitches (within 16u margin) also raise, and following
        # the reported 'need pitch steeper than -X.Y' advice succeeds
        for gap, sb, bad_pitch in ((96, 64, -71.0), (160, 64, -63.5), (160, 128, -61.0)):
            pad_r = (160, 160, 224, 224)  # center x=192
            dest = (192 + gap + sb, 192, 224)
            with self.subTest(gap=gap, setback=sb, pitch=bad_pitch):
                with self.assertRaisesRegex(ValueError, r'clips ledge face.*16u margin') as ctx:
                    template['_jumppad_params'](pad_r, 8, *dest, pitch=bad_pitch, setback=sb)
                m = re.search(r'steeper than -(\d+\.\d+)', str(ctx.exception))
                self.assertIsNotNone(m, str(ctx.exception))
                advised_pitch = -round(float(m.group(1)) + 0.1, 1)
                sp_adv, p_adv, _ = template['_jumppad_params'](pad_r, 8, *dest, pitch=advised_pitch, setback=sb)
                self.assertEqual(p_adv, advised_pitch)
                self.assertGreater(sp_adv, 50.0)
        # Auto solver must always pick a pitch that satisfies its own edge check (no oscillation):
        # 64x64 pad at z=8, 8u gap to a 48u ledge (top z=56), auto with setback 64/128/192.
        pad_low = (160, 160, 224, 224)  # right edge x=224 -> 8u gap -> ledge edge x=232
        for sb in (64, 128, 192):
            with self.subTest(low_ledge_setback=sb):
                sp_l, p_l, y_l = template['_jumppad_params'](pad_low, 8, 232 + sb, 192, 56, setback=sb)
                self.assertEqual(y_l, 0.0)
                self.assertTrue(-88.5 <= p_l <= -65.0, p_l)
                self.assertGreater(sp_l, 25.0)
                # Explicit re-check with the returned pitch must agree identically
                self.assertEqual(
                    template['_jumppad_params'](pad_low, 8, 232 + sb, 192, 56, pitch=p_l, setback=sb),
                    (sp_l, p_l, y_l),
                )
        # Steeper explicit pitch (-78) clears the ledge lip at setback=128
        sp_ok, p_ok, _ = template['_jumppad_params']((-704, 544, -640, 608), 8, -896, 576, 224, pitch=-78, setback=128)
        self.assertEqual(p_ok, -78.0)
        self.assertGreater(sp_ok, 60.0)
        # Negative or excessive setback raises ValueError
        with self.assertRaises(ValueError):
            template['_jumppad_params']((-704, 544, -640, 608), 8, -896, 576, 224, setback=-16)
        with self.assertRaises(ValueError):
            template['_jumppad_params']((-704, 544, -640, 608), 8, -896, 576, 224, setback=240)
        # Auto-solver failure messages should explain the [-65, -88.5] scan failed rather than
        # blaming an unpassed pitch or advising "steeper than -88.5"
        with self.assertRaisesRegex(
            ValueError,
            r'auto-solver found no pitch in \[-65, -88\.5\] that clears the ledge lip.*reduce setback or move the pad back',
        ) as ctx_lip:
            template['_jumppad_params']((0, 0, 32, 32), 0, -123, 191, 320, setback=192)
        self.assertNotIn('steeper than', str(ctx_lip.exception))
        with self.assertRaisesRegex(
            ValueError,
            r'auto-solver found no pitch in \[-65, -88\.5\] exiting before the ledge edge.*reduce setback or move the pad back',
        ):
            # center=(16,16), d_total=80, hull_r=16 -> d_total - setback - hull_r = 0.5 > 0,
            # but horizontal exit shift at -88.5 (~1.26u) pushes d_edge <= 0
            template['_jumppad_params']((0, 0, 32, 32), 0, 96, 16, 128, setback=63.5)
        with self.assertRaisesRegex(
            ValueError,
            r'auto-solver found no pitch in \[-65, -88\.5\] to land descending.*move the pad back or lower the destination',
        ) as ctx_desc:
            template['_jumppad_params']((0, 0, 32, 32), 0, 24, 16, 500)
        self.assertNotIn('steeper than', str(ctx_desc.exception))
        # When no pitch in [-65, -88.5] achieves 48u apex clearance (nearly straight-up tall climb),
        # auto-pitch raises instead of silently falling back to -88.5; explicit pitch=-88.5 still works
        with self.assertRaisesRegex(
            ValueError,
            r'auto-solver found no pitch in \[-65, -88\.5\] with 48u apex clearance.*move the pad back or lower the destination',
        ):
            template['_jumppad_params']((0, 0, 96, 32), 8, 23, 18, 408)
        sp_exp885, p_exp885, y_exp885 = template['_jumppad_params']((0, 0, 96, 32), 8, 23, 18, 408, pitch=-88.5)
        self.assertEqual((p_exp885, y_exp885), (-88.5, 175.4))
        self.assertGreater(sp_exp885, 70.0)
        # Positive setback with explicit speed raises instead of silently ignoring setback
        for sb in (128, 9999):
            with self.subTest(setback=sb), self.assertRaisesRegex(ValueError, 'auto-computed speed'):
                template['_jumppad_params']((-704, 544, -640, 608), 8, -896, 576, 224, speed=700, pitch=-70, setback=sb)
        sp_zero_sb, _, _ = template['_jumppad_params']((-704, 544, -640, 608), 8, -896, 576, 224, speed=700, pitch=-70, setback=0)
        self.assertEqual(sp_zero_sb, 70)

    def test_push_volume_arbitrary_height_no_pad_angles_speed_and_symmetry(self):
        # 1. Arbitrary height (-64..240), no floor pad, u/s -> tenths, dest + simulate, Q1 and Q2
        for game in ('q1', 'q2'):
            layout = f"""
GAME = {game!r}
carve((-256, -192, 256, 192), -64, 448, 'hall', sym=False)
push_volume((-32, -32, 32, 32), -64, 240, -1, 500, dest=(96, 0, 256), sym=False)
push_volume((64, -32, 128, 32), 0, 128, (0, 0, 0), 400, push_once=True, sym=False)
"""
            ns = _load_template('none', layout_src=layout, items_src='')
            data = _dump_template_data(ns)
            self.assertEqual(data['pushes'], [])  # push_volume emits into triggers, not 48u pushes
            # No 'pad' solid filled under the volume
            self.assertFalse(
                any(m == 'pad' for col in data['cols'] for cell in col for _, _, m in cell),
                game,
            )
            trigs = [t for t in data['triggers'] if t['classname'] == 'trigger_push']
            self.assertEqual(len(trigs), 2, game)
            t0, t1 = trigs
            self.assertEqual((t0['rect'], t0['z0'], t0['z1']), ([-32, -32, 32, 32], -64, 240))
            self.assertEqual(t0['keys'], {'angles': '-90 0 0', 'speed': 50})
            self.assertEqual(t0['dest'], [96, 0, 256])
            self.assertTrue(t0.get('simulate'))
            # Pure east (0, 0, 0) normalized to '0 360 0' so Q1/Q2 InitTrigger calls SetMovedir
            self.assertEqual(t1['keys'], {'angles': '0 360 0', 'speed': 40, 'spawnflags': 1})
            self.assertNotIn('dest', t1)
            # Compiled .map contains exact z0=-64..z1=240 brush and angles/speed keys
            with tempfile.TemporaryDirectory() as td:
                mpath = Path(td) / f'pv_{game}.map'
                ns['write_map'](str(mpath))
                txt = mpath.read_text(encoding='utf-8')
                self.assertIn('"classname" "trigger_push"', txt)
                self.assertIn('"angles" "-90 0 0"', txt)
                self.assertIn('"angles" "0 360 0"', txt)
                self.assertIn('"speed" "50"', txt)
                self.assertIn('240 )', txt)
                self.assertIn('-64 )', txt)

        # 2. All three symmetry modes: vertical stays '-90 0 0', west '0 180 0' flips to east '0 360 0',
        #    and dest transforms via sym_pt
        for sym_mode, exp_rect, exp_yaw_ang, exp_dest in (
            ('none', None, None, None),
            ('rotate', (-128, -96, -64, -32), '0 360 0', [-192, -64, 128]),
            ('mirror', (-128, 32, -64, 96), '0 360 0', [-192, 64, 128]),
        ):
            layout = """
carve((-256, -256, 256, 256), -64, 384, 'hall', sym=False)
push_volume((64, 32, 128, 96), -64, 240, '-90 0 0', 550, dest=(192, 64, 128))
push_volume((64, 32, 128, 96), 240, 288, '0 180 0', 450)
"""
            ns = _load_template(sym_mode, layout_src=layout, items_src='')
            trigs = [t for t in ns['TRIGGERS'] if t['classname'] == 'trigger_push']
            if sym_mode == 'none':
                self.assertEqual(len(trigs), 2)
                self.assertEqual(trigs[0]['keys']['angles'], '-90 0 0')
                self.assertEqual(trigs[1]['keys']['angles'], '0 180 0')
            else:
                self.assertEqual(len(trigs), 4, sym_mode)
                self.assertEqual(trigs[1]['rect'], exp_rect, sym_mode)
                self.assertEqual(trigs[1]['keys']['angles'], '-90 0 0', sym_mode)
                self.assertEqual(trigs[1]['dest'], exp_dest, sym_mode)
                self.assertEqual(trigs[3]['rect'], exp_rect, sym_mode)
                self.assertEqual(trigs[3]['keys']['angles'], exp_yaw_ang, sym_mode)

        # 3. Angle forms (-2 down, scalar yaw, 2-tuple, 3-string) and input validation
        ns_v = _load_template('none', layout_src='', items_src='')
        pv = ns_v['push_volume']
        pv((0, 0, 64, 64), 0, 64, -2, 300, sym=False)
        pv((0, 0, 64, 64), 0, 64, 90, 300, sym=False)
        pv((0, 0, 64, 64), 0, 64, (-70, 45), 600, sym=False)
        pv((0, 0, 64, 64), 0, 64, '0 -1 0', 500, sym=False)
        angs = [t['keys']['angles'] for t in ns_v['TRIGGERS']]
        self.assertEqual(angs, ['90 0 0', '0 90 0', '-70 45 0', '-90 0 0'])
        with self.assertRaisesRegex(ValueError, 'below 150 u/s'):
            pv((0, 0, 64, 64), 0, 64, -1, 50, sym=False)
        with self.assertRaises(ValueError):
            pv((0, 0, 64, 64), 64, 64, -1, 500, sym=False)
        with self.assertRaises(ValueError):
            pv((0, 0, 64, 64), 0, 64, -1, 500, dest=(10, 20), sym=False)

        # 4. CDEFG-229: 0 < vz <= 180 u/s emits advisory stderr note; horizontal vz==0 & vz>180 stay quiet
        buf_lo = io.StringIO()
        with redirect_stderr(buf_lo):
            pv((0, 0, 64, 64), 0, 64, -1, 160, sym=False)
        self.assertIn('<= 180 u/s', buf_lo.getvalue())
        buf_ok = io.StringIO()
        with redirect_stderr(buf_ok):
            pv((0, 0, 64, 64), 0, 64, 0, 400, sym=False)
            pv((0, 0, 64, 64), 0, 64, -1, 500, sym=False)
        self.assertEqual(buf_ok.getvalue(), '')

    def test_pick_spawns_avoids_push_volume(self):
        import pick_spawns
        ns = _load_template('none', layout_src="""
carve((-256, -256, 256, 256), 0, 384, 'hall', sym=False)
push_volume((-64, -64, 64, 64), 0, 200, -1, 500, dest=(224, 0, 192), sym=False)
push_volume((-224, 160, -160, 224), 0, 128, -1, 500, spawnflags=2048, sym=False)
""", items_src='')
        data = _dump_template_data(ns)
        self.assertTrue(pick_spawns._tele_push_too_close(data, 0, 0, 0))
        self.assertTrue(pick_spawns._tele_push_too_close(data, 80, 80, 0))
        self.assertTrue(pick_spawns._tele_push_too_close(data, 80, 0, 192))
        self.assertFalse(pick_spawns._tele_push_too_close(data, 160, 0, 0))
        self.assertFalse(pick_spawns._tele_push_too_close(data, 0, 0, 256))
        # Destination landing spot is avoided at its floor, not unrelated floors
        self.assertTrue(pick_spawns._tele_push_too_close(data, 200, 0, 192))
        self.assertFalse(pick_spawns._tele_push_too_close(data, 200, 0, 0))
        # NOT_DEATHMATCH (2048) push triggers do not exclude MP spawns
        self.assertFalse(pick_spawns._tele_push_too_close(data, -192, 192, 0))

    def test_curved_stairs_solid_lower_open_upper_groups_and_symmetry(self):
        # 1. 14-step spiral (like Spillway): solid lower steps up to clearance=64, open upper steps
        #    thick=16, all sharing one prism_groups ID; works on Q1 and Q2.
        for game in ('q1', 'q2'):
            layout = f"""
GAME = {game!r}
carve((-512, -512, 512, 512), -96, 384, 'rot', sym=False)
curved_stairs(0, 0, 128, 288, 135, 345, -96, 128, sym=False)
"""
            ns = _load_template('none', layout_src=layout, items_src='')
            data = _dump_template_data(ns)
            prisms = data['prisms']
            self.assertEqual(len(prisms), 14, game)
            self.assertTrue(all(p[3] == 'stair' for p in prisms), game)
            # First 4 steps (-80, -64, -48, -32) have underside gap < 64u -> solid down to -96
            for k in range(4):
                self.assertEqual((prisms[k][1], prisms[k][2]), (-96, -96 + 16 * (k + 1)), (game, k))
            # Remaining 10 steps (-16..128) have underside gap >= 64u -> open thick=16
            for k in range(4, 14):
                z_top = -96 + 16 * (k + 1)
                self.assertEqual((prisms[k][1], prisms[k][2]), (z_top - 16, z_top), (game, k))
            # All 14 steps share one group ID
            groups = data['prism_groups']
            self.assertEqual(len(set(groups)), 1, game)
            self.assertIsNotNone(groups[0], game)

        # 2. CW sweep (a1 < a0), thick=None (all solid), explicit steps= and base=
        layout_cw = """
carve((-512, -512, 512, 512), 0, 256, 'hall', sym=False)
curved_stairs(0, 0, 96, 192, 90, 0, 0, 96, steps=8, thick=None, base=-16, sym=False)
"""
        ns_cw = _load_template('none', layout_src=layout_cw, items_src='')
        self.assertEqual(len(ns_cw['PRISMS']), 8)
        self.assertTrue(all(p[1] == -16 for p in ns_cw['PRISMS']))
        self.assertEqual([p[2] for p in ns_cw['PRISMS']], [12, 24, 36, 48, 60, 72, 84, 96])

        # 3. Symmetry modes ('none', 'rotate', 'mirror'): mirror flips CCW -> CW while preserving
        #    bottom-to-top Z ordering and positive CCW polygon winding
        for sym_mode in ('none', 'rotate', 'mirror'):
            layout_s = """
carve((-640, -640, 640, 640), 0, 384, 'hall', sym=False)
curved_stairs(256, 64, 64, 160, 0, 90, 0, 128)
"""
            ns_s = _load_template(sym_mode, layout_src=layout_s, items_src='')
            prisms = ns_s['PRISMS']
            if sym_mode == 'none':
                self.assertEqual(len(prisms), 8)
            else:
                self.assertEqual(len(prisms), 16, sym_mode)
                # Separate group IDs for original and symmetric copy
                g_orig = {m['group'] for m in ns_s['PRISM_META'][:8]}
                g_copy = {m['group'] for m in ns_s['PRISM_META'][8:]}
                self.assertEqual(len(g_orig), 1)
                self.assertEqual(len(g_copy), 1)
                self.assertNotEqual(g_orig, g_copy)
                # Step 0 (lowest) and step 7 (highest) on copy are exact sym_pt of original steps
                sym_pt = ns_s['sym_pt']
                for k in (0, 7):
                    self.assertEqual(prisms[k][1:3], prisms[8 + k][1:3], (sym_mode, k))
                    orig_cx = sum(p[0] for p in prisms[k][0]) / 4.0
                    orig_cy = sum(p[1] for p in prisms[k][0]) / 4.0
                    copy_cx = sum(p[0] for p in prisms[8 + k][0]) / 4.0
                    copy_cy = sum(p[1] for p in prisms[8 + k][0]) / 4.0
                    exp_x, exp_y = sym_pt(orig_cx, orig_cy)
                    self.assertAlmostEqual(copy_cx, exp_x, places=1, msg=(sym_mode, k))
                    self.assertAlmostEqual(copy_cy, exp_y, places=1, msg=(sym_mode, k))

        # 4. Input validation
        ns_err = _load_template('none', layout_src='', items_src='')
        cs = ns_err['curved_stairs']
        with self.assertRaises(ValueError):
            cs(0, 0, 128, 128, 0, 90, 0, 64, sym=False)     # r_in >= r_out
        with self.assertRaises(ValueError):
            cs(0, 0, 64, 128, 45, 45, 0, 64, sym=False)     # a0 == a1
        with self.assertRaises(ValueError):
            cs(0, 0, 64, 128, 0, 90, 64, 0, sym=False)      # z_to <= z_from
        with self.assertRaises(ValueError):
            cs(0, 0, 64, 128, 0, 90, 0, 128, steps=4, sym=False)  # 32u step rise > 18u
        with self.assertRaises(ValueError):
            cs(0, 0, 64, 128, 0, 90, 0, 128, thick=8, sym=False)  # thick < step_h
        with self.assertRaisesRegex(ValueError, '360 deg'):
            cs(0, 0, 64, 128, 0, 405, 0, 288, thick=None, sym=False)  # all-solid > 1 full turn
        # Exact 360-degree solid turn and > 360-degree open-riser spiral remain allowed
        cs(0, 0, 64, 128, 0, 360, 0, 256, thick=None, sym=False)
        cs(0, 0, 64, 128, 0, 450, 0, 320, thick=16, sym=False)

    def test_teleporter_exit_runway_drop_repro_and_safe_angle(self):
        # Reproduce ca_splitlock_b1 tele_recess #2: exit 64u north of a 192u pit edge (48u from exit
        # bbox), aimed 315 deg toward the pit -> flagged for dropping >=48u within 96u along angle.
        # Turning angle to 0 deg (parallel to the pit, >=48u margin from exit bbox) passes cleanly.
        tpl = """
carve((-512, -512, 512, 512), -64, 384, 'hall', sym=False)
fill((-512, 192, 512, 512), BOT, 128, None, sym=False)
tele_recess(-512, 352, 128, -256, 256, 128, {ang}, side='-x', sym=False)
"""
        ns_bad = _load_template(layout_src=tpl.format(ang=315), items_src='', bounds='auto')
        data_bad = _dump_template_data(ns_bad)
        findings_bad = check.check_mechanics(data_bad)
        self.assertTrue(
            any('exit runway drops 192u' in f and 'angle 315' in f for f in findings_bad),
            findings_bad,
        )

        ns_ok = _load_template(layout_src=tpl.format(ang=0), items_src='', bounds='auto')
        data_ok = _dump_template_data(ns_ok)
        self.assertEqual(check.check_mechanics(data_ok), [])

    def test_teleporter_exit_runway_wall_low_ceiling_and_walkable_up_stair(self):
        # 1. Wall 64u ahead of exit center (player hits wall before 96u runway) -> flagged
        layout_wall = """
carve((-256, -256, 256, 256), 0, 256, 'hall', sym=False)
fill((64, -128, 128, 128), 0, 256, 'crate', sym=False)
tele_recess(-256, 32, 0, 0, 0, 0, 0, side='-x', sym=False)
"""
        # 2. Low ceiling (only 48u headroom) 64u ahead along runway -> flagged
        layout_low_ceil = """
carve((-256, -256, 256, 256), 0, 256, 'hall', sym=False)
fill((64, -128, 128, 128), 48, 256, 'bridge', sym=False)
tele_recess(-256, 32, 0, 0, 0, 0, 0, side='-x', sym=False)
"""
        # 3. Wall starting at x=112 (exact 96u center travel: front edge stops flush at 112) -> clear
        layout_exact = """
carve((-256, -256, 256, 256), 0, 256, 'hall', sym=False)
fill((112, -128, 160, 128), 0, 256, 'crate', sym=False)
tele_recess(-256, 32, 0, 0, 0, 0, 0, side='-x', sym=False)
"""
        # 4. Walkable upward stair (+16u per 32u run) along the exit runway -> NOT flagged as a wall
        layout_stair = """
carve((-256, -256, 512, 256), 0, 256, 'hall', sym=False)
fill((160, -256, 512, 256), BOT, 64, None, sym=False)
stairs(32, -128, 160, 128, 'x', 0, 64, run=32, sym=False)
tele_recess(-256, 32, 0, 0, 0, 0, 0, side='-x', sym=False)
"""
        for tag, src in (('wall', layout_wall), ('low_ceil', layout_low_ceil)):
            data = _dump_template_data(_load_template(layout_src=src, items_src='', bounds='auto'))
            findings = check.check_mechanics(data)
            self.assertTrue(
                any('exit runway blocked by wall/low ceiling' in f for f in findings),
                f'{tag}: {findings}',
            )
        for tag, src in (('exact96', layout_exact), ('up_stair', layout_stair)):
            data = _dump_template_data(_load_template(layout_src=src, items_src='', bounds='auto'))
            self.assertEqual(check.check_mechanics(data), [], tag)

    def test_teleporter_exit_nearby_drop_margin_and_parapet_wall(self):
        # Exit facing parallel (angle=0) with a clear forward runway, next to a 96u drop on the south:
        # 1. Open drop 32u from exit bbox (< 48u) -> flagged
        layout_near = """
carve((-512, -512, 512, 512), 0, 320, 'hall', sym=False)
fill((-512, -48, 512, 512), BOT, 96, None, sym=False)
tele_recess(-512, 32, 96, 0, 0, 96, 0, side='-x', sym=False)
"""
        # 2. Same 32u drop separated by a 32u-tall solid parapet wall -> NOT flagged
        layout_parapet = layout_near + "fill((-512, -48, 512, -32), 96, 128, 'ledge', sym=False)\n"
        # 3. Drop at 48u from exit bbox (y = -64, exit bbox y = -16) -> passes (>= 48u margin)
        layout_safe_margin = """
carve((-512, -512, 512, 512), 0, 320, 'hall', sym=False)
fill((-512, -64, 512, 512), BOT, 96, None, sym=False)
tele_recess(-512, 32, 96, 0, 0, 96, 0, side='-x', sym=False)
"""
        # 4. Shallow 48u drop (< 64u) 32u to the side -> passes (nearby margin targets >= 64u drops)
        layout_shallow = """
carve((-512, -512, 512, 512), 48, 320, 'hall', sym=False)
fill((-512, -48, 512, 512), BOT, 96, None, sym=False)
tele_recess(-512, 32, 96, 0, 0, 96, 0, side='-x', sym=False)
"""
        d_near = _dump_template_data(_load_template(layout_src=layout_near, items_src='', bounds='auto'))
        f_near = check.check_mechanics(d_near)
        self.assertTrue(
            any('drop of 96u sits 32u from exit bbox' in f for f in f_near),
            f_near,
        )
        for tag, src in (('parapet', layout_parapet), ('margin48', layout_safe_margin), ('shallow48', layout_shallow)):
            data = _dump_template_data(_load_template(layout_src=src, items_src='', bounds='auto'))
            self.assertEqual(check.check_mechanics(data), [], tag)

    def test_bare_teleporter_and_symmetry_copies_checked_for_exit_runway(self):
        # 1. Plain teleporter() (no tele_fixtures) gets runway & nearby-drop checks too
        layout_raw = """
carve((-512, -512, 512, 512), 0, 320, 'hall', sym=False)
fill((-512, -512, 64, 512), BOT, 128, None, sym=False)
teleporter((-448, -32, -384, 32), 128, 0, 0, 128, 0, sym=False)
"""
        data_raw = _dump_template_data(_load_template(layout_src=layout_raw, items_src='', bounds='auto'))
        self.assertEqual(data_raw['tele_fixtures'], [])
        f_raw = check.check_mechanics(data_raw)
        self.assertTrue(any('exit runway drops 128u' in f for f in f_raw), f_raw)

        # 2. Both symmetric copies flagged in rotate and mirror modes
        for sym in ('rotate', 'mirror'):
            layout_sym = """
carve((-512, -512, 512, 512), 0, 320, 'hall', sym=False)
fill((-512, 192, -64, 512), BOT, 128, None)
tele_recess(-512, 352, 128, -128, 256, 128, 0, side='-x')
"""
            with self.subTest(sym=sym):
                data_sym = _dump_template_data(_load_template(sym, layout_src=layout_sym, items_src='', bounds='auto'))
                f_sym = check.check_mechanics(data_sym)
                runway_hits = [f for f in f_sym if 'exit runway drops 128u' in f]
                self.assertEqual(len(runway_hits), 2, f'{sym}: {f_sym}')

    def test_tele_recess_enclosure_sealed_and_exact_margins(self):
        # Exact minimum solid enclosure around tele_recess() on all four sides:
        # 16u back wall (wall + sign*80), 16u side jambs (along +/- 48), 16u floor (z - 16),
        # and 16u ceiling (z + height + 16) all pass cleanly.
        floor, height = 64, 128
        for side in ('-x', '+x', '-y', '+y'):
            axis = 0 if side.endswith('x') else 1
            sign = -1 if side.startswith('-') else 1
            wall = sign * 256
            along = 32
            center = [wall, along] if axis == 0 else [along, wall]

            def rect_at(n0, n1, a0, a1):
                nl, nh = sorted((n0, n1))
                al, ah = sorted((a0, a1))
                return (nl, al, nh, ah) if axis == 0 else (al, nl, ah, nh)

            back_room = rect_at(wall + sign * 80, wall + sign * 208, along - 128, along + 128)
            side_neg = rect_at(wall, wall + sign * 64, along - 176, along - 48)
            side_pos = rect_at(wall, wall + sign * 64, along + 48, along + 176)
            stack_rect = rect_at(wall, wall + sign * 64, along - 64, along + 64)
            layout = f"""
carve((-256, -256, 256, 256), {floor}, {floor + height + 128}, 'room', sym=False)
carve({back_room}, {floor}, {floor + height}, 'back', sym=False)
carve({side_neg}, {floor}, {floor + height}, 'side_neg', sym=False)
carve({side_pos}, {floor}, {floor + height}, 'side_pos', sym=False)
carve({stack_rect}, {floor - 128}, {floor - 16}, 'below', sym=False)
carve({stack_rect}, {floor + height + 16}, {floor + height + 144}, 'above', sym=False)
tele_recess({center[0]}, {center[1]}, {floor}, 0, 0, {floor}, 0, side='{side}', height={height}, sym=False)
"""
            with self.subTest(side=side):
                data = _dump_template_data(_load_template(layout_src=layout, items_src='', bounds='auto'))
                self.assertEqual(check.check_mechanics(data), [])

    def test_tele_recess_enclosure_breaches_and_viaduct_repro(self):
        # 1. Real repro from ca_viaduct_b1: tele_recess at (544, -640, 64, side='-y') punches
        # into SE tunnel on the back wall (y=-720..-704) and South Vault on the west (-x) jamb.
        layout_repro = """
carve((448, -640, 1344, 640), 64, 512, 'nave', sym=False)
carve((-512, -1024, 512, -576), 0, 256, 'vault', sym=False)
carve((512, -896, 768, -704), 0, 224, 'tunnel', sym=False)
tele_recess(544, -640, 64, 704, 0, 64, 0, side='-y', sym=False)
"""
        data = _dump_template_data(_load_template(layout_src=layout_repro, items_src='', bounds='auto'))
        findings = check.check_mechanics(data)
        self.assertEqual(len(findings), 1, findings)
        self.assertEqual(
            findings[0],
            'teleporter #0: tele_recess enclosure breached on back, right jamb (-x) '
            '(need >= 80u solid wall depth; >= 16u solid past pocket sides (+/-48u from snapped center))',
        )

        # 2. Individual side breaches across all four orientations (back, left jamb, right jamb,
        # partial-height duct, floor, ceiling, combined floor+ceiling, and sky ceiling)
        floor, height = 64, 128
        for side in ('-x', '+x', '-y', '+y'):
            axis = 0 if side.endswith('x') else 1
            sign = -1 if side.startswith('-') else 1
            left_sign = sign if axis == 0 else -sign
            right_sign = -left_sign
            along_name = 'y' if axis == 0 else 'x'
            left_dir = f'{"+" if left_sign > 0 else "-"}{along_name}'
            right_dir = f'{"+" if right_sign > 0 else "-"}{along_name}'
            wall = sign * 256
            along = 32
            center = [wall, along] if axis == 0 else [along, wall]

            def rect_at(n0, n1, a0, a1):
                nl, nh = sorted((n0, n1))
                al, ah = sorted((a0, a1))
                return (nl, al, nh, ah) if axis == 0 else (al, nl, ah, nh)

            cases = [
                ('back', f"carve({rect_at(wall + sign * 64, wall + sign * 192, along - 64, along + 64)}, {floor}, {floor + height}, 'adj', sym=False)", 'back', 'need >= 80u solid wall depth'),
                ('back_duct', f"carve({rect_at(wall + sign * 64, wall + sign * 192, along - 16, along + 16)}, {floor + 48}, {floor + 80}, 'duct', sym=False)", 'back', 'need >= 80u solid wall depth'),
                ('left', f"carve({rect_at(wall, wall + sign * 64, along + left_sign * 32, along + left_sign * 160)}, {floor}, {floor + height}, 'adj', sym=False)", f'left jamb ({left_dir})', 'need >= 16u solid past pocket sides (+/-48u from snapped center)'),
                ('right', f"carve({rect_at(wall, wall + sign * 64, along + right_sign * 32, along + right_sign * 160)}, {floor}, {floor + height}, 'adj', sym=False)", f'right jamb ({right_dir})', 'need >= 16u solid past pocket sides (+/-48u from snapped center)'),
                ('floor', f"carve({rect_at(wall + sign * 16, wall + sign * 64, along - 32, along + 32)}, {floor - 64}, {floor}, 'below', sym=False)", 'floor', 'need >= 16u solid seal below pocket'),
                ('ceiling', f"carve({rect_at(wall, wall + sign * 64, along - 32, along + 32)}, {floor + height}, {floor + height + 64}, 'above', sym=False)", 'ceiling', 'need >= 16u solid seal above pocket'),
                (
                    'floor_ceiling',
                    f"carve({rect_at(wall + sign * 16, wall + sign * 64, along - 32, along + 32)}, {floor - 64}, {floor}, 'below', sym=False)\n"
                    f"carve({rect_at(wall, wall + sign * 64, along - 32, along + 32)}, {floor + height}, {floor + height + 64}, 'above', sym=False)",
                    'floor, ceiling',
                    'need >= 16u solid seals below/above pocket',
                ),
            ]
            for tag, extra_carve, expected_side, expected_hint in cases:
                layout = f"""
carve((-256, -256, 256, 256), {floor}, {floor + height + 128}, 'room', sym=False)
{extra_carve}
tele_recess({center[0]}, {center[1]}, {floor}, 0, 0, {floor}, 0, side='{side}', height={height}, sym=False)
"""
                with self.subTest(side=side, case=tag):
                    data = _dump_template_data(_load_template(layout_src=layout, items_src='', bounds='auto'))
                    findings = check.check_mechanics(data)
                    self.assertEqual(len(findings), 1, findings)
                    self.assertEqual(
                        findings[0],
                        f'teleporter #0: tele_recess enclosure breached on {expected_side} ({expected_hint})',
                    )

        # 3. Open sky directly capping the recess ceiling is caught as a ceiling breach
        layout_sky = """
carve((-256, -256, 256, 256), 0, 256, 'room', sym=False)
tele_recess(256, 32, 0, 0, 0, 0, 0, side='+x', height=128, sym=False)
"""
        data_sky = _dump_template_data(_load_template(layout_src=layout_sky, items_src='', bounds='auto'))
        gi = int((256 - data_sky['XMIN']) // data_sky['C'])
        gj = int((32 - data_sky['YMIN']) // data_sky['C'])
        data_sky['cols'][gi][gj] = [[data_sky['BOT'], 0, None], [128, data_sky['TOP'], 'sky']]
        findings = check.check_mechanics(data_sky)
        self.assertEqual(len(findings), 1, findings)
        self.assertEqual(
            findings[0],
            'teleporter #0: tele_recess enclosure breached on ceiling (need >= 16u solid seal above pocket)',
        )

        # 4. Both symmetric copies flagged in rotate and mirror modes
        for sym in ('rotate', 'mirror'):
            layout_sym = """
carve((-256, -256, 256, 256), 0, 256, 'room', sym=False)
carve((320, -128, 448, 128), 0, 128, 'back')
tele_recess(256, 32, 0, 0, 0, 0, 0, side='+x')
"""
            with self.subTest(sym=sym):
                data_sym = _dump_template_data(_load_template(sym, layout_src=layout_sym, items_src='', bounds='auto'))
                hits = [f for f in check.check_mechanics(data_sym) if 'tele_recess enclosure breached on back' in f]
                self.assertEqual(len(hits), 2, f'{sym}: {hits}')

    def test_tele_gate_backing_wall_thin_wall_doorway_and_open_corner(self):
        # 1. Surface-mounted tele_gate on a 16u-thin solid wall (too thin for tele_recess) passes
        floor, height = 0, 128
        for side in ('-x', '+x', '-y', '+y'):
            axis = 0 if side.endswith('x') else 1
            sign = -1 if side.startswith('-') else 1
            left_sign = sign if axis == 0 else -sign
            right_sign = -left_sign
            along_name = 'y' if axis == 0 else 'x'
            left_dir = f'{"+" if left_sign > 0 else "-"}{along_name}'
            right_dir = f'{"+" if right_sign > 0 else "-"}{along_name}'
            wall = sign * 256
            along = 32
            center = [wall, along] if axis == 0 else [along, wall]

            def rect_at(n0, n1, a0, a1):
                nl, nh = sorted((n0, n1))
                al, ah = sorted((a0, a1))
                return (nl, al, nh, ah) if axis == 0 else (al, nl, ah, nh)

            layout_thin = f"""
carve((-256, -256, 256, 256), {floor}, {floor + height + 128}, 'room', sym=False)
carve({rect_at(wall + sign * 16, wall + sign * 144, along - 128, along + 128)}, {floor}, {floor + height + 128}, 'behind', sym=False)
tele_gate({center[0]}, {center[1]}, {floor}, 0, 0, {floor}, 0, side='{side}', height={height}, sym=False)
"""
            # 2. Mounted across an open doorway (64u portal opening) -> fails on portal
            layout_door = f"""
carve((-256, -256, 256, 256), {floor}, {floor + height + 128}, 'room', sym=False)
carve({rect_at(wall, wall + sign * 128, along - 32, along + 32)}, {floor}, {floor + height}, 'doorway', door=True, sym=False)
tele_gate({center[0]}, {center[1]}, {floor}, 0, 0, {floor}, 0, side='{side}', height={height}, sym=False)
"""
            # 3. Mounted across a wide 128u opening -> fails on portal, left jamb, right jamb
            layout_wide = f"""
carve((-256, -256, 256, 256), {floor}, {floor + height + 128}, 'room', sym=False)
carve({rect_at(wall, wall + sign * 128, along - 64, along + 64)}, {floor}, {floor + height}, 'opening', door=True, sym=False)
tele_gate({center[0]}, {center[1]}, {floor}, 0, 0, {floor}, 0, side='{side}', height={height}, sym=False)
"""
            # 4. Hanging off an open corner on the left or right jamb -> fails naming that jamb
            layout_left_corner = f"""
carve((-256, -256, 256, 256), {floor}, {floor + height + 128}, 'room', sym=False)
carve({rect_at(wall, wall + sign * 128, along + left_sign * 32, along + left_sign * 128)}, {floor}, {floor + height}, 'corner', sym=False)
tele_gate({center[0]}, {center[1]}, {floor}, 0, 0, {floor}, 0, side='{side}', height={height}, sym=False)
"""
            layout_right_corner = f"""
carve((-256, -256, 256, 256), {floor}, {floor + height + 128}, 'room', sym=False)
carve({rect_at(wall, wall + sign * 128, along + right_sign * 32, along + right_sign * 128)}, {floor}, {floor + height}, 'corner', sym=False)
tele_gate({center[0]}, {center[1]}, {floor}, 0, 0, {floor}, 0, side='{side}', height={height}, sym=False)
"""
            with self.subTest(side=side):
                d_thin = _dump_template_data(_load_template(layout_src=layout_thin, items_src='', bounds='auto'))
                self.assertEqual(check.check_mechanics(d_thin), [])

                d_door = _dump_template_data(_load_template(layout_src=layout_door, items_src='', bounds='auto'))
                f_door = check.check_mechanics(d_door)
                self.assertEqual(len(f_door), 1, f_door)
                self.assertIn('tele_gate backing wall breached on portal ', f_door[0])

                d_wide = _dump_template_data(_load_template(layout_src=layout_wide, items_src='', bounds='auto'))
                f_wide = check.check_mechanics(d_wide)
                self.assertEqual(len(f_wide), 1, f_wide)
                self.assertIn(
                    f'tele_gate backing wall breached on portal, left jamb ({left_dir}), right jamb ({right_dir}) ',
                    f_wide[0],
                )

                d_lc = _dump_template_data(_load_template(layout_src=layout_left_corner, items_src='', bounds='auto'))
                f_lc = check.check_mechanics(d_lc)
                self.assertEqual(len(f_lc), 1, f_lc)
                self.assertIn(f'tele_gate backing wall breached on left jamb ({left_dir}) ', f_lc[0])

                d_rc = _dump_template_data(_load_template(layout_src=layout_right_corner, items_src='', bounds='auto'))
                f_rc = check.check_mechanics(d_rc)
                self.assertEqual(len(f_rc), 1, f_rc)
                self.assertIn(f'tele_gate backing wall breached on right jamb ({right_dir}) ', f_rc[0])

        # 5. Partial-height window behind tele_gate portal is caught
        layout_window = """
carve((-256, -256, 256, 256), 0, 256, 'room', sym=False)
carve((256, 16, 384, 48), 48, 96, 'window', door=True, sym=False)
tele_gate(256, 32, 0, 0, 0, 0, 0, side='+x', height=128, sym=False)
"""
        d_win = _dump_template_data(_load_template(layout_src=layout_window, items_src='', bounds='auto'))
        f_win = check.check_mechanics(d_win)
        self.assertEqual(len(f_win), 1, f_win)
        self.assertEqual(
            f_win[0],
            'teleporter #0: tele_gate backing wall breached on portal '
            '(need >= 16u solid wall backing across 96u frame width)',
        )

        # 6. Arch crown backing (z+height..z+height+16 across along +/- 32):
        #    - Wall stopping at z+height (balcony / upper room behind it) fails on crown
        #    - Wall reaching exact z+height+16 passes
        #    - Full-height opening fails on portal, crown, left jamb, right jamb with both hints
        for side in ('-x', '+x', '-y', '+y'):
            axis = 0 if side.endswith('x') else 1
            sign = -1 if side.startswith('-') else 1
            left_sign = sign if axis == 0 else -sign
            right_sign = -left_sign
            along_name = 'y' if axis == 0 else 'x'
            left_dir = f'{"+" if left_sign > 0 else "-"}{along_name}'
            right_dir = f'{"+" if right_sign > 0 else "-"}{along_name}'
            wall = sign * 256
            along = 32
            center = [wall, along] if axis == 0 else [along, wall]

            def rect_at(n0, n1, a0, a1):
                nl, nh = sorted((n0, n1))
                al, ah = sorted((a0, a1))
                return (nl, al, nh, ah) if axis == 0 else (al, nl, ah, nh)

            layout_crown_breach = f"""
carve((-256, -256, 256, 256), {floor}, {floor + height + 128}, 'room', sym=False)
carve({rect_at(wall, wall + sign * 128, along - 64, along + 64)}, {floor + height}, {floor + height + 128}, 'balcony', sym=False)
tele_gate({center[0]}, {center[1]}, {floor}, 0, 0, {floor}, 0, side='{side}', height={height}, sym=False)
"""
            layout_crown_exact = f"""
carve((-256, -256, 256, 256), {floor}, {floor + height + 128}, 'room', sym=False)
carve({rect_at(wall, wall + sign * 128, along - 64, along + 64)}, {floor + height + 16}, {floor + height + 128}, 'balcony', sym=False)
tele_gate({center[0]}, {center[1]}, {floor}, 0, 0, {floor}, 0, side='{side}', height={height}, sym=False)
"""
            layout_full_open = f"""
carve((-256, -256, 256, 256), {floor}, {floor + height + 128}, 'room', sym=False)
carve({rect_at(wall, wall + sign * 128, along - 64, along + 64)}, {floor}, {floor + height + 64}, 'open', door=True, sym=False)
tele_gate({center[0]}, {center[1]}, {floor}, 0, 0, {floor}, 0, side='{side}', height={height}, sym=False)
"""
            with self.subTest(crown_side=side):
                d_cb = _dump_template_data(_load_template(layout_src=layout_crown_breach, items_src='', bounds='auto'))
                f_cb = check.check_mechanics(d_cb)
                self.assertEqual(len(f_cb), 1, f_cb)
                self.assertEqual(
                    f_cb[0],
                    'teleporter #0: tele_gate backing wall breached on crown '
                    '(need >= 16u solid backing behind arch crown (height + 16u))',
                )

                d_ce = _dump_template_data(_load_template(layout_src=layout_crown_exact, items_src='', bounds='auto'))
                self.assertEqual(check.check_mechanics(d_ce), [])

                d_fo = _dump_template_data(_load_template(layout_src=layout_full_open, items_src='', bounds='auto'))
                f_fo = check.check_mechanics(d_fo)
                self.assertEqual(len(f_fo), 1, f_fo)
                self.assertEqual(
                    f_fo[0],
                    f'teleporter #0: tele_gate backing wall breached on portal, crown, left jamb ({left_dir}), right jamb ({right_dir}) '
                    '(need >= 16u solid wall backing across 96u frame width; >= 16u solid backing behind arch crown (height + 16u))',
                )

    def test_tele_fixture_height_80_and_room_side_frame_and_mat_clearance(self):
        # 1. height=80 is now accepted (for compact rooms), while <80 or non-16 multiples still fail
        tpl = _load_template(layout_src="carve((-256, -256, 256, 256), -48, 64, 'undercroft', sym=False)\n",
                             items_src='', bounds='auto')
        for bad_h in (64, 72, 88):
            with self.subTest(bad_height=bad_h):
                with self.assertRaises(AssertionError):
                    tpl['tele_recess'](256, 32, -48, 0, 0, -48, 180, side='+x', height=bad_h, sym=False)

        # 2. Reproduce tdm_canal_b1 T3 (Keep Undercroft -48..+64, 112u tall):
        #    height=112 pushes outer crown to +80 (inside ceiling slab) -> flagged;
        #    height=80 puts outer crown at +48 (16u clear below ceiling) -> passes and compiles clean.
        layout_low_bad = """
carve((-256, -256, 256, 256), -48, 64, 'undercroft', sym=False)
tele_recess(256, 32, -48, 0, 0, -48, 180, side='+x', height=112, sym=False)
"""
        d_low_bad = _dump_template_data(_load_template(layout_src=layout_low_bad, items_src='', bounds='auto'))
        f_low_bad = check.check_mechanics(d_low_bad)
        self.assertTrue(any('tele_recess room-side outer frame' in f and 'z=-48..80' in f for f in f_low_bad), f_low_bad)

        for kind_fn in ('tele_recess', 'tele_gate'):
            layout_h80 = f"""
carve((-256, -256, 256, 256), -48, 64, 'undercroft', sym=False)
{kind_fn}(256, 32, -48, 0, 0, -48, 180, side='+x', height=80, sym=False)
"""
            with self.subTest(height80=kind_fn):
                ns_ok = _load_template(layout_src=layout_h80, items_src='', bounds='auto')
                with tempfile.TemporaryDirectory() as td:
                    src, _, d_ok = _build_and_dump(ns_ok, td)
                    _, warns, _ = _parse_map_clean(src)
                    self.assertEqual(warns, [])
                    self.assertEqual(check.check_mechanics(d_ok), [])

        # 3. Sloped ceiling dipping into the outer arch crown is caught; raising it clears, and an
        #    unrelated sloped ceiling in a lower room below floor does not false-positive.
        layout_slope_bad = """
carve((-256, -256, 256, 256), 0, 256, 'hall', sym=False)
sloped_ceil((128, -256, 256, 256), 'x', 112, 256, rev=True, sym=False)
tele_recess(256, 32, 0, 0, 0, 0, 180, side='+x', height=112, sym=False)
"""
        d_sb = _dump_template_data(_load_template(layout_src=layout_slope_bad, items_src='', bounds='auto'))
        f_sb = check.check_mechanics(d_sb)
        self.assertTrue(any('room-side outer frame' in f and 'sloped ceiling' in f for f in f_sb), f_sb)

        layout_slope_below_ok = """
carve((-256, -256, 256, 256), 128, 320, 'upper', sym=False)
carve((-256, -256, 256, 256), -128, 64, 'lower', sym=False)
sloped_ceil((128, -256, 256, 256), 'x', 0, 64, rev=True, sym=False)
tele_recess(256, 32, 128, 0, 0, 128, 180, side='+x', height=112, sym=False)
"""
        d_sbo = _dump_template_data(_load_template(layout_src=layout_slope_below_ok, items_src='', bounds='auto'))
        self.assertEqual(check.check_mechanics(d_sbo), [])

        # 4. Reproduce tdm_canal_b2 T2: stairs encroaching 16u over the left jamb and threshold mat
        #    (leaving central 32x32 stance clear) -> caught on BOTH outer frame and threshold mat
        #    for both tele_recess and tele_gate across all 4 wall sides.
        for kind_fn in ('tele_recess', 'tele_gate'):
            for side in ('-x', '+x', '-y', '+y'):
                axis = 0 if side.endswith('x') else 1
                sign = -1 if side.startswith('-') else 1
                wall = sign * 256
                along = 32
                center = [wall, along] if axis == 0 else [along, wall]

                def rect_at(n0, n1, a0, a1):
                    nl, nh = sorted((n0, n1))
                    al, ah = sorted((a0, a1))
                    return (nl, al, nh, ah) if axis == 0 else (al, nl, ah, nh)

                # Encroaching step covers [wall, wall - sign*32] x [along - 48, along - 16] (16u into mat, 32u into frame)
                step_box = rect_at(wall, wall - sign * 32, along - 48, along - 16)
                # Outer-only plinth covers only [surface - sign*64, surface - sign*48] x [along - 32, along - 16]
                surf = wall + sign * (16 if kind_fn == 'tele_recess' else -16)
                outer_mat_box = rect_at(surf - sign * 64, surf - sign * 48, along - 32, along - 16)
                # Side-jamb-only plinth covers [wall, wall - sign*16] x [along + 32, along + 48]
                jamb_only_box = rect_at(wall, wall - sign * 16, along + 32, along + 48)

                with self.subTest(kind=kind_fn, side=side):
                    lay_both = f"""
carve((-256, -256, 256, 256), 0, 256, 'room', sym=False)
fill({step_box}, 0, 16, 'stair', sym=False)
{kind_fn}({center[0]}, {center[1]}, 0, 0, 0, 0, 0, side='{side}', height=112, sym=False)
"""
                    f_both = check.check_mechanics(_dump_template_data(_load_template(layout_src=lay_both, items_src='', bounds='auto')))
                    self.assertTrue(any(f'{kind_fn} room-side outer frame' in f for f in f_both), f_both)
                    self.assertTrue(any(f'{kind_fn} room-side threshold mat' in f for f in f_both), f_both)

                    lay_mat = f"""
carve((-256, -256, 256, 256), 0, 256, 'room', sym=False)
fill({outer_mat_box}, 0, 16, 'stand', sym=False)
{kind_fn}({center[0]}, {center[1]}, 0, 0, 0, 0, 0, side='{side}', height=112, sym=False)
"""
                    f_mat = check.check_mechanics(_dump_template_data(_load_template(layout_src=lay_mat, items_src='', bounds='auto')))
                    self.assertFalse(any(f'{kind_fn} room-side outer frame' in f for f in f_mat), f_mat)
                    self.assertTrue(any(f'{kind_fn} room-side threshold mat' in f for f in f_mat), f_mat)

                    lay_jamb = f"""
carve((-256, -256, 256, 256), 0, 256, 'room', sym=False)
fill({jamb_only_box}, 0, 64, 'crate', sym=False)
{kind_fn}({center[0]}, {center[1]}, 0, 0, 0, 0, 0, side='{side}', height=112, sym=False)
"""
                    f_jamb = check.check_mechanics(_dump_template_data(_load_template(layout_src=lay_jamb, items_src='', bounds='auto')))
                    self.assertTrue(any(f'{kind_fn} room-side outer frame' in f for f in f_jamb), f_jamb)
                    self.assertFalse(any(f'{kind_fn} room-side threshold mat' in f for f in f_jamb), f_jamb)

    def test_plat_and_door_side_tex_and_fit_valve220_uvs(self):
        import texcheck
        layout = """
carve((-512, -512, 512, 512), -32, 384, 'room', sym=False)
plat((-128, -96, 0, 0), 0, 192, tex='cw_lift', side_tex='cw_trim', fit=True, tex_px=64, sym=False)
plat((64, -96, 192, 0), 0, 192, tex='cw_lift', side_tex='cw_trim', sym=False)
door((-128, 128, 0, 144), 0, 128, tex='cw_door', side_tex='cw_edge', fit=True, tex_px=(128, 128), sym=False)
door((128, 64, 144, 192), 0, 128, tex='cw_door', side_tex='cw_edge', sym=False)
spawn(-384, 0, 0, 0, 's1', sym=False)
"""
        for game_mode in ('q1', 'q2'):
            with self.subTest(game=game_mode):
                extra = "GAME = 'q2'\n" if game_mode == 'q2' else ''
                ns = _load_template('none', layout_src=extra + layout, items_src='', bounds='auto')
                with tempfile.TemporaryDirectory() as td:
                    mp, _, _ = _build_and_dump(ns, td, f'mover_tex_{game_mode}')
                    faces, brushes, _ = texcheck.map_data(mp)
                plat_brushes = [b for b in brushes if b['classname'] == 'func_plat']
                door_brushes = [b for b in brushes if b['classname'] == 'func_door']
                self.assertEqual(len(plat_brushes), 2)
                self.assertEqual(len(door_brushes), 2)
                # First plat: fitted 128x96 top deck with 64x64 tex_px -> exact 64x64 UV span;
                # 4 vertical skirts + underside get side_tex
                b_fit, b_tile = sorted(plat_brushes, key=lambda b: b['lower'][0])
                for f in b_fit['faces']:
                    if f.normal[2] > 0.9:
                        self.assertTrue(f.texture.endswith('cw_lift'), f.texture)
                        uv = f.uv(f.vertices)
                        self.assertAlmostEqual(float(uv[:, 0].max() - uv[:, 0].min()), 64.0, places=3)
                        self.assertAlmostEqual(float(uv[:, 1].max() - uv[:, 1].min()), 64.0, places=3)
                        self.assertAlmostEqual(float(uv[:, 0].min()), 0.0, places=3)
                        self.assertAlmostEqual(float(uv[:, 1].min()), 0.0, places=3)
                    else:
                        self.assertTrue(f.texture.endswith('cw_trim'), f.texture)
                # Second plat: unfitted 128x96 top deck -> 128x96 UV span; skirts + underside get side_tex
                for f in b_tile['faces']:
                    if f.normal[2] > 0.9:
                        self.assertTrue(f.texture.endswith('cw_lift'), f.texture)
                        uv = f.uv(f.vertices)
                        self.assertAlmostEqual(float(uv[:, 0].max() - uv[:, 0].min()), 128.0, places=3)
                        self.assertAlmostEqual(float(uv[:, 1].max() - uv[:, 1].min()), 96.0, places=3)
                    else:
                        self.assertTrue(f.texture.endswith('cw_trim'), f.texture)
                # Doors: broad faces get cw_door, narrow edges + top/bottom get cw_edge
                d_y, d_x = sorted(door_brushes, key=lambda b: b['lower'][0])
                for f in d_y['faces']:
                    if abs(f.normal[1]) > 0.9:
                        self.assertTrue(f.texture.endswith('cw_door'), f.texture)
                        uv = f.uv(f.vertices)
                        self.assertAlmostEqual(float(uv[:, 0].max() - uv[:, 0].min()), 128.0, places=3)
                        self.assertAlmostEqual(float(uv[:, 1].max() - uv[:, 1].min()), 128.0, places=3)
                    else:
                        self.assertTrue(f.texture.endswith('cw_edge'), f.texture)
                for f in d_x['faces']:
                    if abs(f.normal[0]) > 0.9:
                        self.assertTrue(f.texture.endswith('cw_door'), f.texture)
                    else:
                        self.assertTrue(f.texture.endswith('cw_edge'), f.texture)

    def test_mover_per_face_defaults_centering_and_world_u(self):
        """Verify CDEFG-150 per-face mover defaults, centering, MOVER_TEX_CENTER, and world_u."""
        layout = """
EDGE_TEX = 'mv_trim'
MOVER_TEX_CENTER['md_plat'] = (128, 128)
MOVER_TEX_CENTER['bs_boss'] = 256
carve((-512, -512, 512, 512), -32, 384, 'room', sym=False)
# 1) func_button across all 4 angles (front activation face opposite angle gets tex, other 5 get EDGE_TEX)
button((400, -176, 416, -112), 32, 96, angle=0, target='d1', tex='btn_a', sym=False)
button((128, 304, 192, 320), 32, 96, angle=90, target='d1', tex='btn_b', center=64, sym=False)
button((-416, -176, -400, -112), 32, 96, angle=180, target='d1', tex='btn_c', side_tex='btn_box', fit=True, tex_px=64, sym=False)
button((128, -320, 192, -304), 32, 96, angle=270, target='d1', tex='btn_d', sym=False)
# 2) func_plat: top deck centered via MOVER_TEX_CENTER (96x80 over 128x128), plus explicit center=False opt-out
plat((240, 160, 336, 240), 0, 160, tex='md_plat', sym=False)
plat((-336, 160, -240, 240), 0, 160, tex='md_plat', center=False, sym=False)
# 3) Wide/monolithic doors, horizontal bridge door, chunky low barricade door, episode_gate, boss_gate
door((320, -80, 336, 80), 0, 128, targetname='d1', tex='md_door_gld', center=(256, 128), sym=False)
door((-192, -288, 0, -176), 0, 16, angle=0, tex='bs_bridge', sym=False)
door((-352, -400, -288, -272), 0, 48, angle=-2, tex='bs_barricade', sym=False)
episode_gate((-336, -80, -320, 80), 0, 144, episode=1, tex='bs_epgate', center=256, sym=False)
boss_gate((-80, 320, 80, 336), 0, 144, tex='bs_boss', sym=False)
# 4) secret_door (world_u=True default, all 6 faces tex) & wall-disguised door (world_u=True)
secret_door((-448, 16, -432, 112), 0, 112, angle=90, tex='bs_wall', sym=False)
secret_door((-448, 160, -432, 256), 0, 112, angle=90, tex='bs_panel', world_u=False, side_tex='mv_trim', sym=False)
door((-208, 288, -112, 304), 0, 112, tex='bs_wall', world_u=True, sym=False)
spawn(0, 0, 0, 0, 's1', sym=False)
"""
        for game_mode in ('q1', 'q2'):
            with self.subTest(game=game_mode):
                extra = "GAME = 'q2'\n" if game_mode == 'q2' else ''
                ns = _load_template('none', layout_src=extra + layout, items_src='', bounds='auto')
                with tempfile.TemporaryDirectory() as td:
                    mp, _, _ = _build_and_dump(ns, td, f'mover_cdefg150_{game_mode}')
                    _faces, brushes, _ = texcheck.map_data(mp)

                # 1) Buttons: only front activation face opposite angle gets tex; other 5 get EDGE_TEX / side_tex
                btns = [b for b in brushes if b['classname'] == 'func_button']
                self.assertEqual(len(btns), 4)
                expected_btn = {
                    'btn_a': ((-1, 0, 0), 'mv_trim'),
                    'btn_b': ((0, -1, 0), 'mv_trim'),
                    'btn_c': ((1, 0, 0), 'btn_box'),
                    'btn_d': ((0, 1, 0), 'mv_trim'),
                }
                for b in btns:
                    texs = [f.texture.rsplit('/', 1)[-1] for f in b['faces']]
                    front_tex = next(t for t in texs if t in expected_btn)
                    exp_n, exp_side = expected_btn[front_tex]
                    for f in b['faces']:
                        leaf = f.texture.rsplit('/', 1)[-1]
                        dot = sum(a * c for a, c in zip(f.normal, exp_n))
                        if dot > 0.9:
                            self.assertEqual(leaf, front_tex)
                            if front_tex in ('btn_b', 'btn_c'):
                                uv = f.uv(f.vertices)
                                self.assertAlmostEqual(float(uv[:, 0].mean()), 32.0, places=3)
                                self.assertAlmostEqual(float(uv[:, 1].mean()), 32.0, places=3)
                        else:
                            self.assertEqual(leaf, exp_side)

                # 2) Plats: top deck only gets md_plat; 4 skirts + bottom get mv_trim; center vs center=False
                plats = sorted([b for b in brushes if b['classname'] == 'func_plat'], key=lambda b: b['lower'][0])
                self.assertEqual(len(plats), 2)
                p_optout, p_centered = plats
                for f in p_centered['faces']:
                    leaf = f.texture.rsplit('/', 1)[-1]
                    if f.normal[2] > 0.9:
                        self.assertEqual(leaf, 'md_plat')
                        uv = f.uv(f.vertices)
                        # 96x80 deck centered in 128x128 -> u in [16, 112], v in [24, 104], center (64, 64)
                        self.assertAlmostEqual(float(uv[:, 0].min()), 16.0, places=3)
                        self.assertAlmostEqual(float(uv[:, 0].max()), 112.0, places=3)
                        self.assertAlmostEqual(float(uv[:, 1].min()), 24.0, places=3)
                        self.assertAlmostEqual(float(uv[:, 1].max()), 104.0, places=3)
                    else:
                        self.assertEqual(leaf, 'mv_trim')
                for f in p_optout['faces']:
                    leaf = f.texture.rsplit('/', 1)[-1]
                    if f.normal[2] > 0.9:
                        self.assertEqual(leaf, 'md_plat')
                        uv = f.uv(f.vertices)
                        # center=False opts out of MOVER_TEX_CENTER -> corner-anchored [0, 96] x [0, 80]
                        self.assertAlmostEqual(float(uv[:, 0].min()), 0.0, places=3)
                        self.assertAlmostEqual(float(uv[:, 1].min()), 0.0, places=3)
                    else:
                        self.assertEqual(leaf, 'mv_trim')

                # 3) Wide/monolithic door, horizontal bridge door, chunky low barricade door, episode_gate, boss_gate
                doors = [b for b in brushes if b['classname'] == 'func_door']
                self.assertEqual(len(doors), 4)
                d_wide = next(b for b in doors if any(f.texture.endswith('md_door_gld') for f in b['faces']))
                for f in d_wide['faces']:
                    leaf = f.texture.rsplit('/', 1)[-1]
                    if abs(f.normal[0]) > 0.9:
                        self.assertEqual(leaf, 'md_door_gld')
                        uv = f.uv(f.vertices)
                        # 160x128 opening centered in 256x128 -> u in [48, 208], v in [0, 128]
                        self.assertAlmostEqual(float(uv[:, 0].min()), 48.0, places=3)
                        self.assertAlmostEqual(float(uv[:, 0].max()), 208.0, places=3)
                        self.assertAlmostEqual(float(uv[:, 1].min()), 0.0, places=3)
                        self.assertAlmostEqual(float(uv[:, 1].max()), 128.0, places=3)
                    else:
                        self.assertEqual(leaf, 'mv_trim')

                d_bridge = next(b for b in doors if any(f.texture.endswith('bs_bridge') for f in b['faces']))
                for f in d_bridge['faces']:
                    leaf = f.texture.rsplit('/', 1)[-1]
                    # Horizontal bridge (192x112x16): broad +/-Z gets bs_bridge, 4 thin rim edges get mv_trim
                    self.assertEqual(leaf, 'bs_bridge' if abs(f.normal[2]) > 0.9 else 'mv_trim')

                d_barricade = next(b for b in doors if any(f.texture.endswith('bs_barricade') for f in b['faces']))
                for f in d_barricade['faces']:
                    leaf = f.texture.rsplit('/', 1)[-1]
                    # Chunky low barricade (64x128x48, 2*dz > dx): keeps bs_barricade on visible 128x48 +/-X faces
                    self.assertEqual(leaf, 'bs_barricade' if abs(f.normal[0]) > 0.9 else 'mv_trim')

                ep_gates = [b for b in brushes if b['classname'] == 'func_episodegate']
                self.assertEqual(len(ep_gates), 1)
                for f in ep_gates[0]['faces']:
                    leaf = f.texture.rsplit('/', 1)[-1]
                    if abs(f.normal[0]) > 0.9:
                        self.assertEqual(leaf, 'bs_epgate')
                        uv = f.uv(f.vertices)
                        # 160x144 opening centered in 256x256 -> u in [48, 208], v in [56, 200]
                        self.assertAlmostEqual(float(uv[:, 0].min()), 48.0, places=3)
                        self.assertAlmostEqual(float(uv[:, 0].max()), 208.0, places=3)
                        self.assertAlmostEqual(float(uv[:, 1].min()), 56.0, places=3)
                        self.assertAlmostEqual(float(uv[:, 1].max()), 200.0, places=3)
                    else:
                        self.assertEqual(leaf, 'mv_trim')

                boss_gates = [b for b in brushes if b['classname'] == 'func_bossgate']
                self.assertEqual(len(boss_gates), 1)
                for f in boss_gates[0]['faces']:
                    leaf = f.texture.rsplit('/', 1)[-1]
                    if abs(f.normal[1]) > 0.9:
                        self.assertEqual(leaf, 'bs_boss')
                        uv = f.uv(f.vertices)
                        self.assertAlmostEqual(float(uv[:, 0].mean()), 128.0, places=3)
                        self.assertAlmostEqual(float(uv[:, 1].mean()), 128.0, places=3)
                    else:
                        self.assertEqual(leaf, 'mv_trim')

                # 4) secret_door (default world_u=True) and wall-disguised func_door (world_u=True)
                secrets = [b for b in brushes if b['classname'] == 'func_door_secret']
                self.assertEqual(len(secrets), 2)
                s_wall = next(b for b in secrets if any(f.texture.endswith('bs_wall') for f in b['faces']))
                for f in s_wall['faces']:
                    self.assertTrue(f.texture.endswith('bs_wall'), f.texture)
                    if abs(f.normal[0]) > 0.9:
                        # y in [16, 112], ZONE_FLOOR['room'] = -32 -> wall_anchor = 0 -> V = -z + 0 in [-112, 0]
                        uv = f.uv(f.vertices)
                        self.assertAlmostEqual(float(uv[:, 0].min()), 16.0, places=3)
                        self.assertAlmostEqual(float(uv[:, 0].max()), 112.0, places=3)
                        self.assertAlmostEqual(float(uv[:, 1].min()), -112.0, places=3)
                        self.assertAlmostEqual(float(uv[:, 1].max()), 0.0, places=3)

                s_local = next(b for b in secrets if any(f.texture.endswith('bs_panel') for f in b['faces']))
                for f in s_local['faces']:
                    leaf = f.texture.rsplit('/', 1)[-1]
                    if abs(f.normal[0]) > 0.9:
                        self.assertEqual(leaf, 'bs_panel')
                        uv = f.uv(f.vertices)
                        self.assertAlmostEqual(float(uv[:, 0].min()), 0.0, places=3)
                    else:
                        self.assertEqual(leaf, 'mv_trim')

                d_wall = next(b for b in doors if any(f.texture.endswith('bs_wall') for f in b['faces']))
                for f in d_wall['faces']:
                    # wall-disguised door keeps bs_wall on all 6 faces and world-aligned horizontal U
                    self.assertTrue(f.texture.endswith('bs_wall'), f.texture)
                    if abs(f.normal[1]) > 0.9:
                        uv = f.uv(f.vertices)
                        self.assertAlmostEqual(float(uv[:, 0].min()), -208.0, places=3)
                        self.assertAlmostEqual(float(uv[:, 0].max()), -112.0, places=3)

        # world_u V anchor matches surrounding world walls regardless of door height (z1=112 vs z1=128)
        # and honours WALL_PERIOD, while direct profile_brush(..., world_u=True) falls back to lower[2] + 32.
        for zone_floor, wall_period in ((0, 128), (0, 80), (-32, 128)):
            flush_layout = f"""
carve((-256, -256, 256, 256), {zone_floor}, {zone_floor + 256}, 'room', sym=False)
secret_door((240, -128, 256, -32), {zone_floor}, {zone_floor + 112}, angle=90, tex='bk_z0_wall', sym=False)
secret_door((240, 32, 256, 128), {zone_floor}, {zone_floor + 128}, angle=90, tex='bk_z0_wall', sym=False)
door((-128, 240, -32, 256), {zone_floor}, {zone_floor + 112}, tex='bk_z0_wall', world_u=True, sym=False)
spawn(0, 0, {zone_floor}, 0, 's1', sym=False)
"""
            with self.subTest(zone_floor=zone_floor, wall_period=wall_period):
                ns_fl = _load_template('none', layout_src=flush_layout, items_src='', bounds='auto')
                z_key = ns_fl['zone']('room')
                wall_tex = ns_fl['textures']('wall', 'room', 'wall')[2]
                ns_fl['WALL_PERIOD'][z_key] = wall_period
                with tempfile.TemporaryDirectory() as td:
                    mp, _, _ = _build_and_dump(ns_fl, td, f'mover_flush_{zone_floor}_{wall_period}')
                    all_faces, fl_brushes, _ = texcheck.map_data(mp)
                expected_yo = (zone_floor + 32) % wall_period
                # Find an ordinary world wall face on +X wall (normal -X) in the main wall band
                wall_face = next(
                    f for f in all_faces
                    if fl_brushes[f.owner]['classname'] == 'worldspawn'
                    and f.normal[0] < -0.9 and f.texture == wall_tex
                    and float(f.vertices[:, 2].max()) - float(f.vertices[:, 2].min()) >= 64
                )
                self.assertAlmostEqual(float(wall_face.shifts[0]) % wall_period, 0.0, places=3)
                self.assertAlmostEqual(float(wall_face.shifts[1]) % wall_period, float(expected_yo), places=3)
                for cls in ('func_door_secret', 'func_door'):
                    m_brushes = [b for b in fl_brushes if b['classname'] == cls]
                    self.assertTrue(m_brushes, cls)
                    for mb in m_brushes:
                        for f in mb['faces']:
                            if abs(f.normal[2]) < 0.5:
                                self.assertAlmostEqual(float(f.shifts[0]), 0.0, places=3)
                                self.assertAlmostEqual(float(f.shifts[1]) % wall_period,
                                                       float(wall_face.shifts[1]) % wall_period, places=3)
        # Per-face world_v: when a secret_door sits in a doorway carved with the hidden room's theme
        # (different ZONE_FLOOR or WALL_PERIOD), each exposed vertical face anchors to the air it
        # looks into (matching the room's world walls), not the doorway's own theme.
        for case, hall_z, vault_z, door_th, hall_per, exp_hall_yo, exp_back_yo in (
            ('stepped_vault_doorway', 0, -32, 'vault', 128, 32, 0),
            ('hall_wall_period_80', 128, 128, 'vault', 80, 0, 32),
            ('hall_themed_doorway', 0, -32, 'hall', 128, 32, 32),
        ):
            door_layout = f"""
carve((-256, -128, 0, 128), {hall_z}, {hall_z + 256}, 'hall', sym=False)
carve((32, -128, 256, 128), {vault_z}, {vault_z + 160}, 'vault', sym=False)
carve((0, -64, 32, 64), {vault_z}, {hall_z + 128}, {door_th!r}, door=True, sym=False)
secret_door((0, -64, 16, 64), {hall_z}, {hall_z + 128}, angle=90, tex='bk_z0_wall', sym=False)
carve((-192, 160, -64, 288), {vault_z}, {vault_z + 160}, 'vault', sym=False)
carve((-160, 128, -96, 160), {vault_z}, {hall_z + 128}, {door_th!r}, door=True, sym=False)
secret_door((-160, 128, -96, 144), {hall_z}, {hall_z + 128}, angle=0, tex='bk_z0_wall', sym=False)
spawn(-128, 0, {hall_z}, 0, 's1', sym=False)
"""
            with self.subTest(world_v_doorway=case):
                ns_dv = _load_template('none', layout_src=door_layout, items_src='', bounds='auto')
                hall_tex = ns_dv['textures']('wall', 'hall', 'wall')[2]
                if hall_per != 128:
                    ns_dv['WALL_PERIOD'][ns_dv['zone']('hall')] = hall_per
                with tempfile.TemporaryDirectory() as td:
                    mp, _, _ = _build_and_dump(ns_dv, td, f'mover_doorway_{case}')
                    all_faces, dv_brushes, _ = texcheck.map_data(mp)
                hall_wall = next(
                    f for f in all_faces
                    if dv_brushes[f.owner]['classname'] == 'worldspawn'
                    and f.normal[0] < -0.9 and f.texture == hall_tex
                    and float(f.vertices[:, 2].max()) - float(f.vertices[:, 2].min()) >= 64
                )
                self.assertAlmostEqual(float(hall_wall.shifts[1]) % hall_per, float(exp_hall_yo), places=3)
                sec_brushes = [b for b in dv_brushes if b['classname'] == 'func_door_secret']
                self.assertEqual(len(sec_brushes), 2)
                # East doorway door (normal -X faces hall, +X faces doorway interior)
                x_door = next(b for b in sec_brushes if b['lower'][0] == 0)
                f_hall_x = next(f for f in x_door['faces'] if f.normal[0] < -0.9)
                f_back_x = next(f for f in x_door['faces'] if f.normal[0] > 0.9)
                self.assertAlmostEqual(float(f_hall_x.shifts[0]), 0.0, places=3)
                self.assertAlmostEqual(float(f_hall_x.shifts[1]) % hall_per,
                                       float(hall_wall.shifts[1]) % hall_per, places=3)
                self.assertAlmostEqual(float(f_back_x.shifts[1]) % 128, float(exp_back_yo), places=3)
                # North doorway door (normal -Y faces hall, +Y faces doorway interior)
                y_door = next(b for b in sec_brushes if b['lower'][1] == 128)
                f_hall_y = next(f for f in y_door['faces'] if f.normal[1] < -0.9)
                f_back_y = next(f for f in y_door['faces'] if f.normal[1] > 0.9)
                self.assertAlmostEqual(float(f_hall_y.shifts[0]), 0.0, places=3)
                self.assertAlmostEqual(float(f_hall_y.shifts[1]) % hall_per,
                                       float(hall_wall.shifts[1]) % hall_per, places=3)
                self.assertAlmostEqual(float(f_back_y.shifts[1]) % 128, float(exp_back_yo), places=3)
        # Validation guards: conflicting fit/center/world_u and invalid sizes / face_normal
        ns_val = _load_template('none', layout_src='', items_src='', bounds='auto')
        raw_pb = ns_val['profile_brush']([(0, 16), (64, 16), (64, 128), (0, 128)], 'x', 0, 16, 'bk_base',
                                         world_u=True)
        # Direct profile_brush(..., world_u=True) without world_v defaults to yo = lower[2] + 32 = 48
        self.assertIn(' bk_base 0 48 0 1 1', raw_pb)
        for bad_call in (
            lambda: ns_val['plat']((-64, -64, 64, 64), 0, 128, fit=True, center=128, sym=False),
            lambda: ns_val['door']((-64, 0, 64, 16), 0, 128, world_u=True, fit=True, sym=False),
            lambda: ns_val['door']((-64, 0, 64, 16), 0, 128, world_u=True, center=128, sym=False),
            lambda: ns_val['secret_door']((-64, 0, 64, 16), 0, 128, 0, world_u=True, fit=True, sym=False),
            lambda: ns_val['button']((0, 0, 16, 32), 32, 64, 0, 't', center=0, sym=False),
            lambda: ns_val['episode_gate']((-64, 0, 64, 16), 0, 128, 1, center=-64, sym=False),
            lambda: ns_val['boss_gate']((-64, 0, 64, 16), 0, 128, center=(128, 0), sym=False),
            lambda: ns_val['profile_brush']([(0, 0), (64, 0), (64, 64), (0, 64)], 'x', 0, 16, 'bk_base',
                                            face_normal=(0, 0, 0)),
        ):
            with self.assertRaises(ValueError):
                bad_call()
        # secret_door(..., fit=True) and secret_door(..., center=128) cleanly auto-disable default world_u
        ns_val['secret_door']((-64, 0, 64, 16), 0, 128, 0, fit=True, tex_px=128, sym=False)
        ns_val['secret_door']((-64, 64, 64, 80), 0, 128, 0, center=128, sym=False)
        self.assertEqual(ns_val['MOVERS'][-2]['world_u'], False)
        self.assertEqual(ns_val['MOVERS'][-1]['world_u'], False)

        # door(..., button={...}) forwards side_tex/center across symmetric copies with mirrored front normals
        sym_layout = """
carve((-512, -512, 512, 512), 0, 256, 'room', sym=False)
door((128, -64, 144, 64), 0, 128, tex='d_face',
     button={'rect': (240, -32, 256, 32), 'z0': 32, 'z1': 96, 'angle': 0,
             'tex': 'b_face', 'side_tex': 'b_trim', 'center': 64}, sym=True)
spawn(0, 0, 0, 0, 's1', sym=False)
"""
        ns_sym = _load_template('rotate', layout_src=sym_layout, items_src='', bounds='auto')
        with tempfile.TemporaryDirectory() as td:
            mp, _, _ = _build_and_dump(ns_sym, td, 'mover_sym_btn')
            _, sym_brushes, _ = texcheck.map_data(mp)
        sym_btns = sorted([b for b in sym_brushes if b['classname'] == 'func_button'], key=lambda b: b['lower'][0])
        self.assertEqual(len(sym_btns), 2)
        # Rotated copy at x < 0 pushes -x (angle=180) -> front face normal (+1, 0, 0);
        # original at x > 0 pushes +x (angle=0) -> front face normal (-1, 0, 0)
        for btn, exp_nx in zip(sym_btns, (1.0, -1.0)):
            for f in btn['faces']:
                if f.normal[0] * exp_nx > 0.9:
                    self.assertEqual(f.texture, 'b_face')
                else:
                    self.assertEqual(f.texture, 'b_trim')

    def test_button_backing_flags_floating_overhanging_and_sky_backed_buttons(self):
        # 1. Valid touch & shootable buttons flush against all 4 cardinal walls + solid pillar pass.
        ok_layout = """
carve((-256, -256, 256, 256), 0, 256, 'room', sym=False)
fill((-64, -64, 0, 0), 0, 128, 'pillar', sym=False)
door((-16, -256, 16, -240), 0, 128, targetname='d_ok', sym=False)
button((240, -32, 256, 32), 32, 96, angle=0, target='d_ok', sym=False)
button((-32, 240, 32, 256), 32, 96, angle=90, target='d_ok', health=1, sym=False)
button((-256, -32, -240, 32), 32, 96, angle=180, target='d_ok', sym=False)
button((64, -256, 128, -240), 32, 96, angle=270, target='d_ok', health=1, sym=False)
button((0, -64, 16, 0), 32, 96, angle=180, target='d_ok', sym=False)
"""
        ns_ok = _load_template('none', layout_src=ok_layout, items_src='', bounds='auto')
        self.assertEqual(check.check_mechanics(_dump_template_data(ns_ok)), [])

        # 2. Floating touch button, floating shootable button, 16u overhanging button (d1m3 pattern),
        #    parapet-overhanging button, and sky-backed button are all flagged.
        bad_layout = """
carve((-256, -256, 256, 256), 0, 256, 'room', sym=False)
fill((-64, -128, -32, -64), 0, 128, 'pillar', sym=False)
fill((64, 128, 96, 192), 0, 64, 'pillar', sym=False)
fill((-256, 128, -240, 192), 0, 256, 'sky', sym=False)
door((-16, -256, 16, -240), 0, 128, targetname='d_bad', sym=False)
button((0, 0, 16, 64), 32, 96, angle=0, target='d_bad', sym=False)
button((0, -160, 16, -96), 32, 96, angle=0, target='d_bad', health=1, sym=False)
button((-32, -144, -16, -80), 32, 96, angle=180, target='d_bad', sym=False)
button((96, 128, 112, 192), 32, 96, angle=180, target='d_bad', sym=False)
button((-240, 128, -224, 192), 32, 96, angle=180, target='d_bad', sym=False)
"""
        ns_bad = _load_template('none', layout_src=bad_layout, items_src='', bounds='auto')
        findings = check.check_mechanics(_dump_template_data(ns_bad))
        backing_hits = [f for f in findings if 'back face lacks full solid non-sky backing' in f]
        self.assertEqual(len(backing_hits), 5, findings)
        self.assertTrue(any('func_button #1' in f and '+x face' in f for f in backing_hits), backing_hits)
        self.assertTrue(any('func_button #2' in f and '+x face' in f for f in backing_hits), backing_hits)
        self.assertTrue(any('func_button #3' in f and '-x face' in f for f in backing_hits), backing_hits)
        self.assertTrue(any('func_button #4' in f and '-x face' in f for f in backing_hits), backing_hits)
        self.assertTrue(any('func_button #5' in f and '-x face' in f for f in backing_hits), backing_hits)

    def test_tele_pair_snaps_exits_avoids_duplicate_mats_and_handles_recess_gate_and_mixed(self):
        # Two completely separate rooms connected ONLY by tele_pair() — proves bidirectional
        # reachability (zero traps), pre-snap destination alignment, clean outward angles,
        # no duplicate exit mats, reciprocal fixture pair links, and clean texcheck.
        cases = [
            ('recess', """
carve((-512, -256, -128, 256), 0, 256, 'west', sym=False)
carve((128, -256, 512, 256), 64, 320, 'east', sym=False)
spawn(-320, 0, 0, 0, 'sW', sym=False)
spawn(320, 0, 64, 180, 'sE', sym=False)
placed = tele_pair((-512, 16, 0, '-x', 'west'), (512, -16, 64, '+x', 'east'), sym=False)
""", (-512, 32), (512, -32), (496, -32, 64, 180), (-496, 32, 0, 0)),
            ('gate', """
carve((-512, -256, -128, 256), 0, 256, 'west', sym=False)
carve((128, -256, 512, 256), 0, 256, 'east', sym=False)
spawn(-320, 0, 0, 0, 'sW', sym=False)
spawn(320, 0, 0, 180, 'sE', sym=False)
placed = tele_pair((-512, 32, 0, '-x', 'west'), (512, 32, 0, '+x', 'east'), recess=False, sym=False)
""", (-512, 32), (512, 32), (464, 32, 0, 180), (-464, 32, 0, 0)),
            ('mixed_dict', """
carve((-512, -256, -128, 256), 0, 256, 'west', sym=False)
carve((128, -256, 512, 256), 0, 112, 'east', sym=False)
spawn(-320, 0, 0, 0, 'sW', sym=False)
spawn(320, 0, 0, 180, 'sE', sym=False)
placed = tele_pair(
    dict(cx=-512, cy=32, z=0, side='-x', th='west', recess=True, height=128, exit_offset=48),
    dict(cx=320, cy=256, z=0, side='+y', th='east', recess=False, height=80),
    sym=False,
)
""", (-512, 32), (352, 256), (352, 208, 0, 270), (-480, 32, 0, 0)),
        ]
        for label, layout, exp_a, exp_b, exp_dest_a, exp_dest_b in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as temporary:
                tpl = _load_template('none', layout_src=layout, items_src='', bounds='auto')
                self.assertEqual(tpl['placed'], [(exp_a, exp_b)])
                self.assertEqual(len(tpl['TELE_FIXTURES']), 2)
                self.assertEqual(tpl['TELE_FIXTURES'][0]['pair'], 1)
                self.assertEqual(tpl['TELE_FIXTURES'][1]['pair'], 0)
                # Only 2 threshold mats (no duplicate exit mats overlaid on partner thresholds)
                self.assertEqual(len(tpl['FLOOR_DECALS']), 2)
                source, _, data = _build_and_dump(tpl, temporary)
                _, warnings, _ = _parse_map_clean(source)
                self.assertEqual(warnings, [])
                self.assertEqual(tuple(data['teleports'][0][2:6]), exp_dest_a)
                self.assertEqual(tuple(data['teleports'][1][2:6]), exp_dest_b)
                res = check.check_map(data, quiet=True)
                self.assertEqual(res['problems'], [])
                self.assertEqual(res['traps'], [])
                self.assertEqual(res['mechanics'], [])
                report = texcheck.audit(source, wad_paths=[])
                self.assertEqual(report['findings'], [])

    def test_tele_pair_symmetry_self_symmetric_team_pair_and_validation(self):
        # 1. Intra-half pair duplicates cleanly across rotate/mirror and propagates TEAM_PAIR
        for sym_mode in ('rotate', 'mirror'):
            with self.subTest(kind='intra_half', sym=sym_mode):
                layout = """
carve_pair((128, -384, 512, 384), 0, 256, 'blue_bay', 'red_bay')
spawn(320, 0, 0, 180, 'sB')
placed = tele_pair((512, -160, 0, '+x', 'blue_bay'), (512, 160, 0, '+x', 'blue_bay'))
"""
                tpl = _load_template(sym_mode, layout_src=layout, items_src='', bounds='auto')
                self.assertEqual(len(tpl['placed']), 2)
                self.assertEqual(len(tpl['TELE_FIXTURES']), 4)
                self.assertEqual(tpl['TELE_FIXTURES'][0]['pair'], 1)
                self.assertEqual(tpl['TELE_FIXTURES'][1]['pair'], 0)
                self.assertEqual(tpl['TELE_FIXTURES'][2]['pair'], 3)
                self.assertEqual(tpl['TELE_FIXTURES'][3]['pair'], 2)
                data = _dump_template_data(tpl)
                res = check.check_map(data, quiet=True)
                self.assertEqual(res['mechanics'], [])
                self.assertEqual(res['team_symmetry'], [])
                self.assertEqual(res['traps'], [])

        # 2. Self-symmetric shorthand (b=None) and explicit self-symmetric (b=sym(a)) both emit
        #    a single cross-half pair (2 portals, never 4 duplicates) with TEAM_PAIR substitution.
        for sym_mode in ('rotate', 'mirror'):
            partner = "(-512, -32, 0, '-x', 'red_bay')" if sym_mode == 'rotate' else "(-512, 32, 0, '-x', 'red_bay')"
            for variant, call in (
                ('shorthand_none', "tele_pair((512, 32, 0, '+x', 'blue_bay'), None)"),
                ('explicit_self_sym', f"tele_pair((512, 32, 0, '+x', 'blue_bay'), {partner})"),
            ):
                with self.subTest(kind=variant, sym=sym_mode):
                    layout = f"""
carve_pair((128, -256, 512, 256), 0, 256, 'blue_bay', 'red_bay')
spawn(320, 0, 0, 180, 'sB')
placed = {call}
"""
                    tpl = _load_template(sym_mode, layout_src=layout, items_src='', bounds='auto')
                    self.assertEqual(len(tpl['placed']), 1)
                    self.assertEqual(len(tpl['TELE_FIXTURES']), 2)
                    self.assertEqual(tpl['TELE_FIXTURES'][0]['pair'], 1)
                    self.assertEqual(tpl['TELE_FIXTURES'][1]['pair'], 0)
                    data = _dump_template_data(tpl)
                    res = check.check_map(data, quiet=True)
                    self.assertEqual(res['problems'], [])
                    self.assertEqual(res['traps'], [])
                    self.assertEqual(res['mechanics'], [])
                    self.assertEqual(res['team_symmetry'], [])

        # 3. Validation errors fail loudly
        tpl_none = _load_template('none', layout_src="carve((-512, -256, 512, 256), 0, 256, 'room', sym=False)\n", items_src='', bounds='auto')
        with self.assertRaises(ValueError):
            tpl_none['tele_pair']((512, 32, 0, '+x'), None)  # SYM == 'none'
        with self.assertRaises(ValueError):
            tpl_none['tele_pair']((512, 32, 0, '+x'), (512, 16, 0, '+x'), sym=False)  # snaps to same portal
        with self.assertRaises(ValueError):
            tpl_none['tele_pair'](dict(cx=512, cy=32, z=0, side='+x', bogus=1), (-512, 32, 0, '-x'), sym=False)
        with self.assertRaises(ValueError):
            tpl_none['tele_pair'](dict(cx=512, cy=32, z=0), (-512, 32, 0, '-x'), sym=False)
        with self.assertRaises(ValueError):
            tpl_none['tele_pair'](dict(cx=512, cy=32, z=0, side='+x', exit_offset=16), (-512, 32, 0, '-x'), sym=False)
        with self.assertRaises(ValueError):
            tpl_none['tele_pair'](dict(cx=512, cy=32, z=0, side='+x', exit_offset=40), (-512, 32, 0, '-x'), sym=False)
        with self.assertRaises(ValueError):
            tpl_none['tele_pair']((512, 32, 0), (-512, 32, 0, '-x'), sym=False)  # 3-tuple missing side

        tpl_rot = _load_template('rotate', layout_src="carve((-512, -256, 512, 256), 0, 256, 'room', sym=False)\n", items_src='', bounds='auto')
        with self.assertRaises(ValueError):
            tpl_rot['tele_pair']((512, 32, 0, '+x'), None, sym=False)  # b=None with sym=False

    def test_check_mechanics_flags_teleporter_destination_trigger_overlap_and_allows_clear_and_gated(self):
        # 1. Self-overlap -> infinite teleport loop
        layout_self = """
carve((-256, -256, 256, 256), 0, 256, 'room', sym=False)
teleporter((-192, -32, -128, 32), 0, -160, 0, 0, 0, sym=False)
"""
        data_self = _dump_template_data(_load_template('none', layout_src=layout_self, items_src='', bounds='auto'))
        f_self = check.check_mechanics(data_self)
        self.assertTrue(any('overlaps own trigger_teleport (infinite teleport loop)' in f for f in f_self), f_self)

        # 2. Cross-teleporter overlap (inside AND flush-touching 0u gap) -> instant re-trigger / loop risk
        for dx, should_flag in ((128, True), (112, True), (96, False)):
            # Trigger #1 spans x=128..192; player bbox is [dx-16, dx+16].
            # dx=128 -> inside; dx=112 -> edge at 128 (0u gap, triggers SV_TouchLinks); dx=96 -> 16u clear!
            with self.subTest(dx=dx):
                layout_cross = f"""
carve((-384, -256, 384, 256), 0, 256, 'room', sym=False)
teleporter((-192, -32, -128, 32), 0, {dx}, 0, 0, 180, sym=False)
teleporter((128, -32, 192, 32), 0, -96, 0, 0, 0, sym=False)
"""
                data_cross = _dump_template_data(_load_template('none', layout_src=layout_cross, items_src='', bounds='auto'))
                f_cross = check.check_mechanics(data_cross)
                hit = [f for f in f_cross if 'overlaps teleporter #1 trigger_teleport' in f]
                self.assertEqual(bool(hit), should_flag, f_cross)

        # 3. Gated SP trigger_teleport (targetname set) and vertically separated trigger are ignored
        layout_ok = """
carve((-384, -256, 384, 256), 0, 256, 'room', sym=False)
teleporter((-192, -32, -128, 32), 0, 160, 0, 0, 180, sym=False)
teleporter((128, -32, 192, 32), 0, -96, 0, 0, 0, targetname='ambush', sym=False)
teleporter((128, -32, 192, 32), 128, -96, 0, 0, 0, sym=False)
"""
        data_ok = _dump_template_data(_load_template('none', layout_src=layout_ok, items_src='', bounds='auto'))
        f_ok = check.check_mechanics(data_ok)
        self.assertFalse(any('trigger_teleport' in f for f in f_ok), f_ok)

    def test_door_multi_button_list_independent_sym_targets_and_q2(self):
        layout = """
carve((-512, -256, 512, 256), 0, 256, 'room', sym=False)
door((256, -64, 384, -48), 0, 128, speed=250, wait=2, button=[
    {'rect': (504, -160, 512, -128), 'z0': 32, 'z1': 64, 'angle': 0},
    {'rect': (504, 128, 512, 160), 'z0': 144, 'z1': 176, 'angle': 0, 'health': 1},
])
"""
        for symmetry in ('none', 'rotate', 'mirror'):
            with self.subTest(symmetry=symmetry), tempfile.TemporaryDirectory() as temporary:
                tpl = _load_template(symmetry, layout_src=layout, items_src='', bounds='auto')
                source, _, data = _build_and_dump(tpl, temporary)
                self.assertEqual(check.check_mechanics(data), [])
                self.assertEqual(data['wiring_warnings'], [])
                ents = [e for e in collide_cmp.entities(source.read_text(), with_keys=True)
                        if e[1] in ('func_door', 'func_button')]
                doors = [k for _, c, k in ents if c == 'func_door']
                btns = [k for _, c, k in ents if c == 'func_button']
                n_doors = 1 if symmetry == 'none' else 2
                self.assertEqual(len(doors), n_doors)
                self.assertEqual(len(btns), 2 * n_doors)
                door_targets = [d['targetname'] for d in doors]
                self.assertEqual(len(set(door_targets)), n_doors)
                for tn in door_targets:
                    paired = [b for b in btns if b['target'] == tn]
                    self.assertEqual(len(paired), 2)
                    self.assertEqual(sum(1 for b in paired if int(b.get('health', 0)) > 0), 1)

        # Q2 mode omits Q1 DOOR_DONT_LINK (4) on multi-button doors
        tpl_q2 = _load_template('rotate', layout_src="GAME = 'q2'\n" + layout, items_src='', bounds='auto')
        data_q2 = _dump_template_data(tpl_q2)
        q2_doors = [m for m in data_q2['movers'] if m['classname'] == 'func_door']
        self.assertEqual(len(q2_doors), 2)
        self.assertTrue(all('spawnflags' not in m['keys'] for m in q2_doors), q2_doors)

        # Empty button list is rejected cleanly without mutating MOVERS
        tpl_bad = _load_template('none', layout_src="carve((-256,-256,256,256),0,256,'room',sym=False)\n", items_src='', bounds='auto')
        with self.assertRaises(AssertionError):
            tpl_bad['door']((0, 0, 128, 16), 0, 128, button=[], sym=False)
        self.assertEqual(tpl_bad['MOVERS'], [])

    def test_mp_touch_button_alcove_blind_pocket_exemption_and_controls(self):
        # Main hall (-256..256, -256..256) with a 64u-wide, 192u-deep east switch alcove (256..448, -32..32)
        # and a separate empty blind pocket just beyond the east backing wall (464..656, -32..32) entered
        # from a south bypass corridor so the backing wall is only 16u thick (448..464).
        base = """
carve((-256, -256, 256, 256), 0, 256, 'hall', sym=False)
carve((256, -32, 448, 32), 0, 128, 'alcove', sym=False)
door((256, -32, 272, 32), 0, 128, speed=250, wait=2, targetname='gate', sym=False)
spawn(-128, 0, 0, 0, 's1', sym=False)
spawn(0, 128, 0, 270, 's2', sym=False)
"""
        # 1. Control: empty dead-end alcove is flagged as a blind pocket (and MP door stays passable)
        d_empty = _dump_template_data(_load_template('none', layout_src=base, items_src='', bounds='auto'))
        res_empty = check.check_map(d_empty, quiet=True)
        self.assertEqual(res_empty['problems'], [])
        self.assertEqual(len(res_empty['pockets']), 1, res_empty['pockets'])

        # 2. Touch func_button mounted inside alcove clears blind pocket with zero SP false positives
        with_touch = base + "button((440, -16, 448, 16), 32, 64, 0, 'gate', sym=False)\n"
        d_touch = _dump_template_data(_load_template('none', layout_src=with_touch, items_src='', bounds='auto'))
        res_touch = check.check_map(d_touch, quiet=True)
        self.assertEqual(res_touch['problems'], [])
        self.assertEqual(res_touch['mechanics'], [])
        self.assertEqual(res_touch['wiring_warnings'], [])
        self.assertEqual(res_touch['pockets'], [], res_touch['pockets'])

        # 3. Shootable func_button (health=1) does NOT exempt an empty dead-end alcove
        with_shoot = base + "button((440, -16, 448, 16), 32, 64, 0, 'gate', health=1, sym=False)\n"
        d_shoot = _dump_template_data(_load_template('none', layout_src=with_shoot, items_src='', bounds='auto'))
        res_shoot = check.check_map(d_shoot, quiet=True)
        self.assertEqual(len(res_shoot['pockets']), 1, res_shoot['pockets'])

        # 4. Touch button mounted on the BACK side of a 16u wall (facing into main hall, not alcove)
        # must NOT leak through the 16u wall to exempt an empty blind pocket behind it.
        back_leak = """
carve((-256, -256, 256, 256), 0, 256, 'hall', sym=False)
carve((272, -32, 464, 32), 0, 128, 'pocket', sym=False)
carve((272, -256, 336, -32), 0, 128, 'link', sym=False)
carve((256, -256, 272, -192), 0, 128, 'entry', sym=False)
door((256, -256, 272, -192), 0, 128, speed=250, wait=2, targetname='gate', sym=False)
button((248, -16, 256, 16), 32, 64, 0, 'gate', sym=False)
spawn(-128, 0, 0, 0, 's1', sym=False)
spawn(0, 128, 0, 270, 's2', sym=False)
"""
        d_back = _dump_template_data(_load_template('none', layout_src=back_leak, items_src='', bounds='auto'))
        res_back = check.check_map(d_back, quiet=True)
        self.assertEqual(len(res_back['pockets']), 1, res_back['pockets'])

    @unittest.skipUnless(_HAS_NUMBA, 'numba not installed')
    def test_vprofile_bsp_pockets_exempts_touch_button_front_only(self):
        import numpy as np
        import vprofile

        # Main hall: i in 0..3 (x=0..64), j in 0..7 (y=0..128)
        # Dead-end alcove: i in 4..11 (x=64..192), j in 2..3 (y=32..64) -> 32u wide, 128u deep
        nodes = []
        idx_map = {}
        for i in range(4):
            for j in range(8):
                idx_map[(i, j)] = len(nodes)
                nodes.append((i, j, 0.0))
        for i in range(4, 12):
            for j in (2, 3):
                idx_map[(i, j)] = len(nodes)
                nodes.append((i, j, 0.0))
        R = np.ones(len(nodes), dtype=bool)
        adj = {u: [] for u in range(len(nodes))}
        for (i, j), u in idx_map.items():
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                v = idx_map.get((i + di, j + dj))
                if v is not None:
                    adj[u].append((v, 16.0, 'walk'))

        class DummyBSP:
            models = [None, {'h': [0]}]
            model_bounds = [
                (np.array([0.0, 0.0, 0.0]), np.array([192.0, 128.0, 128.0])),
                (np.array([184.0, 32.0, 32.0]), np.array([192.0, 64.0, 64.0])),
            ]
            def __init__(self, ents):
                self.ents = ents

        # Control: no button -> 1 blind pocket
        self.assertEqual(len(vprofile._bsp_pockets(DummyBSP([]), nodes, R, adj, 0.0, 0.0)), 1)

        # Touch button at east wall (x=184..192, angle=0 pushes +x -> front faces -x into alcove) -> clears pocket
        ent_touch = {'classname': 'func_button', 'model': '*1', 'angle': '0', 'target': 'gate'}
        self.assertEqual(vprofile._bsp_pockets(DummyBSP([ent_touch]), nodes, R, adj, 0.0, 0.0), [])

        # Shootable button (health=1) -> does NOT clear blind pocket
        ent_shoot = {'classname': 'func_button', 'model': '*1', 'angle': '0', 'health': '1', 'target': 'gate'}
        self.assertEqual(len(vprofile._bsp_pockets(DummyBSP([ent_shoot]), nodes, R, adj, 0.0, 0.0)), 1)

        # Button facing AWAY from alcove (angle=180 pushes -x, front faces +x outside alcove) -> does NOT clear
        ent_away = {'classname': 'func_button', 'model': '*1', 'angle': '180', 'target': 'gate'}
        self.assertEqual(len(vprofile._bsp_pockets(DummyBSP([ent_away]), nodes, R, adj, 0.0, 0.0)), 1)

    def test_tele_pit_flush_and_recessed_geometry_uvs_reachability_and_checks(self):
        # 1. Flush (depth=0), recessed (depth=32), deep non-jumpable (depth=64), and tight shaft (frame=None)
        layout = """
carve((-512, -256, -128, 256), 0, 256, 'west', sym=False)
carve((128, -256, 512, 256), 0, 256, 'east', sym=False)
carve((-64, -64, 0, 0), 0, 192, 'shaft', sym=False)
carve((-128, -64, -64, 0), 0, 128, 'west', door=True, sym=False)
spawn(-416, 0, 0, 0, 'sW', sym=False)
spawn(416, 0, 0, 180, 'sE', sym=False)
placed_flush = tele_pit((-320, -160, -256, -96), 0, 256, -128, 0, 0, depth=0, sym=False)
placed_recess = tele_pit((-320, 96, -256, 160), 0, 256, 128, 0, 0, th='west', depth=32, sym=False)
placed_deep = tele_pit((192, -32, 256, 32), 0, -256, 0, 0, 180, th='east', depth=64, sym=False)
placed_shaft = tele_pit((-64, -64, 0, 0), 0, 320, 0, 0, 0, depth=0, frame=None, sym=False)
"""
        with tempfile.TemporaryDirectory() as temporary:
            tpl = _load_template('none', layout_src=layout, items_src='', bounds='auto')
            self.assertEqual(tpl['placed_flush'], [(-320, -160, -256, -96)])
            self.assertEqual(tpl['placed_recess'], [(-320, 96, -256, 160)])
            self.assertEqual(tpl['placed_deep'], [(192, -32, 256, 32)])
            self.assertEqual(tpl['placed_shaft'], [(-64, -64, 0, 0)])
            self.assertEqual(len(tpl['TELE_FIXTURES']), 4)
            self.assertTrue(all(fx['shape'] == 'pit' for fx in tpl['TELE_FIXTURES']))
            self.assertEqual([fx['height'] for fx in tpl['TELE_FIXTURES']], [32, 16, 32, 32])
            source, _, data = _build_and_dump(tpl, temporary)
            _, warnings, _ = _parse_map_clean(source)
            self.assertEqual(warnings, [])
            res = check.check_map(data, quiet=True)
            self.assertEqual(res['problems'], [])
            self.assertEqual(res['traps'], [])
            self.assertEqual(res['pockets'], [])
            self.assertEqual(res['mechanics'], [])
            self.assertEqual(res['wiring_warnings'], [])
            report = texcheck.audit(source, wad_paths=[])
            self.assertEqual(report['findings'], [])
            # Verify 4 warp pads (func_illusionary) and 3*4 = 12 collar bars (func_detail_illusionary)
            entities = list(collide_cmp.entities(source.read_text(), with_keys=True))
            pads = [e for e in entities if e[1] == 'func_illusionary']
            self.assertEqual(len(pads), 4)
            collars = next(b for b, c, _k in entities if c == 'func_detail_illusionary')
            self.assertEqual(len(collars), 12)

        # 2. Failure modes caught by check_mechanics()
        # 2a. Rim collar obstructed against wall (passes only with frame=None)
        layout_collar = """
carve((-256, -256, 256, 256), 0, 256, 'room', sym=False)
tele_pit((-256, -32, -192, 32), 0, 64, 0, 0, 0, depth=0, sym=False)
"""
        d_collar = _dump_template_data(_load_template('none', layout_src=layout_collar, items_src='', bounds='auto'))
        f_collar = check.check_mechanics(d_collar)
        self.assertTrue(any('tele_pit rim collar obstructed' in f and '-x' in f for f in f_collar), f_collar)

        # 2b. Recessed pit bottom breached into lower room
        layout_breach = """
carve((-256, -256, 256, 256), 0, 256, 'upper', sym=False)
carve((-256, -256, 256, 256), -160, -32, 'lower', sym=False)
tele_pit((-32, -32, 32, 32), 0, 128, 0, 0, 0, depth=32, sym=False)
"""
        d_breach = _dump_template_data(_load_template('none', layout_src=layout_breach, items_src='', bounds='auto'))
        f_breach = check.check_mechanics(d_breach)
        self.assertTrue(any('tele_pit recessed enclosure breached on bottom' in f for f in f_breach), f_breach)

        # 2c. Low ceiling / obstructed pit opening
        layout_low = """
carve((-256, -256, 256, 256), 0, 48, 'room', sym=False)
tele_pit((-32, -32, 32, 32), 0, 128, 0, 0, 0, depth=0, sym=False)
"""
        d_low = _dump_template_data(_load_template('none', layout_src=layout_low, items_src='', bounds='auto'))
        f_low = check.check_mechanics(d_low)
        self.assertTrue(any('tele_pit opening obstructed' in f for f in f_low), f_low)

    def test_tele_pit_recessed_trigger_defaults_height_inset_and_checks(self):
        """Regression tests for CDEFG-173: recessed tele_pit defaults, height>=8, inset, and check_mechanics()."""
        # 1. Defaults keep recessed trigger tops strictly below rim_z across depth=16/32/48/64,
        #    and inset=8 / inset=16 shrink trigger_teleport cleanly inside >=80x80 pits.
        layout = """
carve((-512, -512, 512, 512), 0, 256, 'hall', sym=False)
spawn(-416, 0, 0, 0, 'sW', sym=False)
spawn(416, 0, 0, 180, 'sE', sym=False)
tele_dest('exit_n', 0, 384, 0, 270, mat='bk_telemat', sym=False)
tele_pit((-352, -352, -256, -256), 0, dest='exit_n', depth=16, sym=False)
tele_pit((-192, -352, -96, -256), 0, dest='exit_n', depth=32, sym=False)
tele_pit((-32, -352, 64, -256), 0, dest='exit_n', depth=48, sym=False)
tele_pit((128, -352, 224, -256), 0, dest='exit_n', depth=64, sym=False)
tele_pit((-352, 128, -256, 224), 0, dest='exit_n', depth=32, inset=16, sym=False)
tele_pit((-176, 128, -96, 208), 0, dest='exit_n', depth=32, height=18, inset=8, sym=False)
"""
        with tempfile.TemporaryDirectory() as td:
            tpl = _load_template('none', layout_src=layout, items_src='', bounds='auto')
            self.assertEqual([fx['height'] for fx in tpl['TELE_FIXTURES']], [8, 16, 32, 32, 16, 18])
            self.assertEqual([fx['inset'] for fx in tpl['TELE_FIXTURES']], [0, 0, 0, 0, 16, 8])
            source, _, data = _build_and_dump(tpl, td, 'tele_pit_cdefg173')
            _, warnings, _ = _parse_map_clean(source)
            self.assertEqual(warnings, [])
            _, brushes, _ = texcheck.map_data(source)
            trigs = [b for b in brushes if b['classname'] == 'trigger_teleport']
            self.assertEqual(len(trigs), 6)
            expected_boxes = [
                ((-352, -352, -16), (-256, -256, -8)),
                ((-192, -352, -32), (-96, -256, -16)),
                ((-32, -352, -48), (64, -256, -16)),
                ((128, -352, -64), (224, -256, -32)),
                ((-336, 144, -32), (-272, 208, -16)),
                ((-168, 136, -32), (-104, 200, -14)),
            ]
            for b, (exp_lo, exp_hi) in zip(trigs, expected_boxes):
                for c_idx in range(3):
                    self.assertAlmostEqual(float(b['lower'][c_idx]), float(exp_lo[c_idx]), places=3)
                    self.assertAlmostEqual(float(b['upper'][c_idx]), float(exp_hi[c_idx]), places=3)
            res = check.check_map(data, quiet=True)
            self.assertEqual(res['problems'], [])
            self.assertEqual(res['traps'], [])
            self.assertEqual(res['mechanics'], [])
            # All 6 pits are >= 80x80 -> zero narrow-pit advisory notes
            self.assertEqual(res['mechanics_notes'], [])
            self.assertEqual(texcheck.audit(source, wad_paths=[])['findings'], [])

        # 2. Symmetric inset pit preserves inset on both halves and stays trap-free
        for sym_mode in ('rotate', 'mirror'):
            with self.subTest(sym=sym_mode):
                layout_sym = """
carve((-512, -384, 512, 384), 0, 256, 'hall', sym=False)
spawn(384, 0, 0, 180, 's1')
tele_dest('mid', 0, 0, 0, 90, mat='bk_telemat', sym=True)
tele_pit((160, -160, 256, -64), 0, depth=64, inset=16, dest='mid', sym=True)
"""
                tpl_s = _load_template(sym_mode, layout_src=layout_sym, items_src='', bounds='auto')
                self.assertEqual(len(tpl_s['teleports']), 2)
                for trect, tfloor, *_ in tpl_s['teleports']:
                    self.assertEqual(trect[2] - trect[0], 64)
                    self.assertEqual(trect[3] - trect[1], 64)
                    self.assertEqual(tfloor, -64)
                res_s = check.check_map(_dump_template_data(tpl_s), quiet=True)
                self.assertEqual(res_s['problems'], [])
                self.assertEqual(res_s['traps'], [])
                self.assertEqual(res_s['mechanics'], [])
                self.assertEqual(res_s['mechanics_notes'], [])

        # 3. check_mechanics() flags flush/over-tall/within-2u trigger on recessed Q1 tele_pit
        #    (Quake SV_LinkEdict expands player and trigger absboxes by 1u each on Z),
        #    and emits an advisory note (not a hard failure) on narrow 64x64 recessed pits.
        for depth_val, height_val, expect_err in (
            (16, 16, True),
            (16, 24, True),
            (16, 15, True),
            (16, 14, True),
            (16, 13, False),
            (32, 32, True),
            (32, 40, True),
            (32, 31, True),
            (32, 30, True),
            (32, 29, False),
            (16, 8, False),
            (16, 12, False),
            (32, 16, False),
        ):
            with self.subTest(depth=depth_val, height=height_val):
                lay = f"""
carve((-256, -256, 256, 256), 0, 256, 'room', sym=False)
spawn(-192, 0, 0, 0, 's1', sym=False)
tele_pit((-48, -48, 48, 48), 0, 128, 0, 0, 0, depth={depth_val}, height={height_val}, sym=False)
"""
                d_h = _dump_template_data(_load_template('none', layout_src=lay, items_src='', bounds='auto'))
                f_h = check.check_mechanics(d_h)
                hit = [f for f in f_h if 'recessed tele_pit' in f and 'rim_z' in f]
                self.assertEqual(bool(hit), expect_err, f_h)

        # Narrow 64x64 recessed pit passes mechanics (hard=[]) and emits advisory mechanics_notes
        lay_64 = """
carve((-256, -256, 256, 256), 0, 256, 'room', sym=False)
spawn(-192, 0, 0, 0, 's1', sym=False)
tele_pit((-32, -32, 32, 32), 0, 128, 0, 0, 0, depth=32, sym=False)
"""
        res_64 = check.check_map(_dump_template_data(_load_template('none', layout_src=lay_64, items_src='', bounds='auto')), quiet=True)
        self.assertEqual(res_64['mechanics'], [])
        self.assertEqual(len(res_64['mechanics_notes']), 1)
        self.assertIn('64x64', res_64['mechanics_notes'][0])
        self.assertIn('96x96', res_64['mechanics_notes'][0])

        # Q2 recessed tele_pit ignores Q1 trigger height check and narrow-pit note (fixed 64x64 dmspot pad)
        lay_q2 = """
GAME = 'q2'
carve((-256, -256, 256, 256), 0, 256, 'room', sym=False)
spawn(-192, 0, 0, 0, 's1', sym=False)
tele_pit((-32, -32, 32, 32), 0, 128, 0, 0, 0, depth=16, height=16, sym=False)
"""
        res_q2 = check.check_map(_dump_template_data(_load_template('none', layout_src=lay_q2, items_src='', bounds='auto')), quiet=True)
        self.assertEqual(res_q2['mechanics'], [])
        self.assertEqual(res_q2['mechanics_notes'], [])

        # 4. Validation errors on height and inset
        tpl_v = _load_template('none', layout_src="carve((-256, -256, 256, 256), 0, 256, 'room', sym=False)\n", items_src='', bounds='auto')
        tpl_v['tele_dest']('ok_dest', 128, 0, 0, 0, sym=False)
        for bad_call in (
            lambda: tpl_v['tele_pit']((-48, -48, 48, 48), 0, dest='ok_dest', depth=0, height=8, sym=False),
            lambda: tpl_v['tele_pit']((-48, -48, 48, 48), 0, dest='ok_dest', depth=16, height=4, sym=False),
            lambda: tpl_v['tele_pit']((-48, -48, 48, 48), 0, dest='ok_dest', depth=32, inset=-8, sym=False),
            lambda: tpl_v['tele_pit']((-48, -48, 48, 48), 0, dest='ok_dest', depth=32, inset=8.5, sym=False),
            lambda: tpl_v['tele_pit']((-48, -48, 48, 48), 0, dest='ok_dest', depth=32, inset=True, sym=False),
            lambda: tpl_v['tele_pit']((-32, -32, 32, 32), 0, dest='ok_dest', depth=32, inset=24, sym=False),
            lambda: tpl_v['tele_pit']((-48, -48, 32, 32), 0, dest='ok_dest', depth=32, inset=32, sym=False),
        ):
            with self.assertRaises(ValueError):
                bad_call()

    def test_mover_profile_brush_no_horizontal_mirror_on_neg_x_and_pos_y(self):
        """Regression test for CDEFG-177: fit=True and center= orient U along viewer-right on all 4 vertical faces."""
        layout = """
carve((-512, -512, 512, 512), 0, 256, 'room', sym=False)
# Two-sided doors (Y-thin like tdm_lockhouse_b2 and X-thin) with fit=True and center=
door((-64, 16, 64, 32), 32, 160, tex='d_fit_y', fit=True, tex_px=128, sym=False)
door((128, -64, 144, 64), 32, 160, tex='d_fit_x', fit=True, tex_px=128, sym=False)
door((-80, -144, 80, -128), 0, 128, tex='d_ctr_y', center=(256, 128), sym=False)
door((-144, -80, -128, 80), 0, 128, tex='d_ctr_x', center=(256, 128), sym=False)
# All 4 cardinal buttons with fit=True and center=64 (angles 0/-x and 270/+y previously mirrored)
button((496, -240, 512, -176), 32, 96, angle=0, target='t1', tex='bf_nx', fit=True, tex_px=64, sym=False)
button((-240, 496, -176, 512), 32, 96, angle=90, target='t1', tex='bf_ny', fit=True, tex_px=64, sym=False)
button((-512, -240, -496, -176), 32, 96, angle=180, target='t1', tex='bf_px', fit=True, tex_px=64, sym=False)
button((-240, -512, -176, -496), 32, 96, angle=270, target='t1', tex='bf_py', fit=True, tex_px=64, sym=False)
button((496, 176, 512, 240), 32, 96, angle=0, target='t1', tex='bc_nx', center=64, sym=False)
button((176, 496, 240, 512), 32, 96, angle=90, target='t1', tex='bc_ny', center=64, sym=False)
button((-512, 176, -496, 240), 32, 96, angle=180, target='t1', tex='bc_px', center=64, sym=False)
button((176, -512, 240, -496), 32, 96, angle=270, target='t1', tex='bc_py', center=64, sym=False)
# Wall-disguised doors (world_u=True) must stay unflipped and phase-locked to world masonry
door((256, 256, 384, 272), 0, 128, targetname='t1', tex='d_world_y', world_u=True, sym=False)
secret_door((256, -384, 272, -256), 0, 128, angle=90, tex='d_world_x', sym=False)
spawn(0, 0, 0, 0, 's1', sym=False)
"""
        oriented_tex = {
            'd_fit_y': ('fit', 128.0, 128.0),
            'd_fit_x': ('fit', 128.0, 128.0),
            'd_ctr_y': ('center', 256.0, 128.0),
            'd_ctr_x': ('center', 256.0, 128.0),
            'bf_nx': ('fit', 64.0, 64.0),
            'bf_ny': ('fit', 64.0, 64.0),
            'bf_px': ('fit', 64.0, 64.0),
            'bf_py': ('fit', 64.0, 64.0),
            'bc_nx': ('center', 64.0, 64.0),
            'bc_ny': ('center', 64.0, 64.0),
            'bc_px': ('center', 64.0, 64.0),
            'bc_py': ('center', 64.0, 64.0),
        }
        for game_mode in ('q1', 'q2'):
            with self.subTest(game=game_mode), tempfile.TemporaryDirectory() as td:
                extra = "GAME = 'q2'\n" if game_mode == 'q2' else ''
                ns = _load_template('none', layout_src=extra + layout, items_src='', bounds='auto')
                mp, _, _ = _build_and_dump(ns, td, f'mover_uv_orient_{game_mode}')
                _, brushes, _ = texcheck.map_data(mp)
                checked_faces = 0
                for b in brushes:
                    if b['classname'] not in ('func_door', 'func_button', 'func_door_secret'):
                        continue
                    for f in b['faces']:
                        if abs(f.normal[2]) > 0.5:
                            continue
                        leaf = f.texture.rsplit('/', 1)[-1]
                        if leaf in oriented_tex:
                            checked_faces += 1
                            mode_t, pw, ph = oriented_tex[leaf]
                            # Viewer standing in front of face looking at it: view_dir = -normal, up = +z
                            # viewer_right = (-normal) x (0, 0, 1) = (-ny, nx, 0)
                            vr_x, vr_y = -float(f.normal[1]), float(f.normal[0])
                            verts = f.vertices
                            uv = f.uv(verts)
                            proj = verts[:, 0] * vr_x + verts[:, 1] * vr_y
                            w_span = float(proj.max() - proj.min())
                            h_span = float(verts[:, 2].max() - verts[:, 2].min())
                            left_mask = proj <= proj.min() + 1e-3
                            right_mask = proj >= proj.max() - 1e-3
                            top_mask = verts[:, 2] >= verts[:, 2].max() - 1e-3
                            bot_mask = verts[:, 2] <= verts[:, 2].min() + 1e-3
                            u_left = float(uv[left_mask, 0].mean())
                            u_right = float(uv[right_mask, 0].mean())
                            v_top = float(uv[top_mask, 1].mean())
                            v_bot = float(uv[bot_mask, 1].mean())
                            # U axis points strictly along viewer-right (dot > 0, never mirrored)
                            self.assertGreater(float(f.axes[0][0] * vr_x + f.axes[0][1] * vr_y), 0.0,
                                               f'{leaf} {f.normal}: U axis must point along viewer-right')
                            if mode_t == 'fit':
                                self.assertAlmostEqual(u_left, 0.0, places=2, msg=f'{leaf} {f.normal}')
                                self.assertAlmostEqual(u_right, pw, places=2, msg=f'{leaf} {f.normal}')
                                self.assertAlmostEqual(v_top, 0.0, places=2, msg=f'{leaf} {f.normal}')
                                self.assertAlmostEqual(v_bot, ph, places=2, msg=f'{leaf} {f.normal}')
                            else:
                                self.assertAlmostEqual(u_left, (pw - w_span) / 2.0, places=2, msg=f'{leaf} {f.normal}')
                                self.assertAlmostEqual(u_right, (pw + w_span) / 2.0, places=2, msg=f'{leaf} {f.normal}')
                                self.assertAlmostEqual(v_top, (ph - h_span) / 2.0, places=2, msg=f'{leaf} {f.normal}')
                                self.assertAlmostEqual(v_bot, (ph + h_span) / 2.0, places=2, msg=f'{leaf} {f.normal}')
                        elif leaf in ('d_world_y', 'd_world_x'):
                            # world_u=True stays unflipped: U along +x (on +-y) or +y (on +-x), shift_u == 0
                            self.assertAlmostEqual(float(f.shifts[0]), 0.0, places=3)
                            exp_u = (0.0, 1.0, 0.0) if abs(f.normal[0]) > 0.9 else (1.0, 0.0, 0.0)
                            for c_idx in range(3):
                                self.assertAlmostEqual(float(f.axes[0][c_idx]), exp_u[c_idx], places=3)
                # 4 two-sided doors (8 broad faces) + 8 buttons (8 front faces) = 16 oriented faces
                self.assertEqual(checked_faces, 16)
                # Confirm all Valve 220 faces on movers emit positive scale (su > 0, never negative scale)
                map_text = mp.read_text()
                for line in map_text.splitlines():
                    if any(tok in line for tok in oriented_tex) and '[' in line:
                        parts = line.rsplit(']', 1)[1].split()
                        self.assertGreater(float(parts[1]), 0.0, line)
                        self.assertGreater(float(parts[2]), 0.0, line)
                if game_mode == 'q1':
                    non_bk = [f for f in texcheck.audit(mp, wad_paths=[])['findings'] if f['code'] != 'leftover-blockout']
                    self.assertEqual(non_bk, [])

    def test_tele_dest_shared_destinations_symmetry_and_wiring(self):
        # 1. Multiple triggers (2 pits + 1 wall gate + 1 raw teleporter) share ONE info_teleport_destination
        layout = """
carve((-512, -384, 512, 384), 0, 256, 'hall', sym=False)
carve((-384, -320, -256, -192), -64, 0, 'lava_pit', door=True, sym=False)
carve((-384, 192, -256, 320), -64, 0, 'lava_pit', door=True, sym=False)
liquid((-384, -320, -256, -192), -64, -32, '*lava1', sym=False)
liquid((-384, 192, -256, 320), -64, -32, '*lava1', sym=False)
spawn(0, 0, 0, 0, 's0', sym=False)
esc = tele_dest('lava_esc', 256, 0, 0, 180, mat='bk_telemat', sym=False)
tele_pit((-352, -288, -288, -224), -64, dest=esc, frame=None, sym=False)
tele_pit((-352, 224, -288, 288), -64, dest='lava_esc', frame=None, sym=False)
tele_gate(-512, 32, 0, side='-x', dest='lava_esc', sym=False)
teleporter((-128, -32, -64, 32), 0, dest='lava_esc', sym=False)
"""
        with tempfile.TemporaryDirectory() as temporary:
            tpl = _load_template('none', layout_src=layout, items_src='', bounds='auto')
            source, _, data = _build_and_dump(tpl, temporary)
            _, warnings, _ = _parse_map_clean(source)
            self.assertEqual(warnings, [])
            entities = list(collide_cmp.entities(source.read_text(), with_keys=True))
            trigs = [k for _, c, k in entities if c == 'trigger_teleport']
            dests = [k for _, c, k in entities if c == 'info_teleport_destination']
            self.assertEqual(len(trigs), 4)
            self.assertTrue(all(t['target'] == 'lava_esc' for t in trigs))
            self.assertEqual(len(dests), 1)
            self.assertEqual(dests[0]['targetname'], 'lava_esc')
            self.assertEqual(dests[0]['origin'], '256 0 32')
            # 1 exit mat (from tele_dest) + 1 threshold mat (from tele_gate) = 2 decals (no duplicate exit mats)
            self.assertEqual(len(tpl['FLOOR_DECALS']), 2)
            res = check.check_map(data, quiet=True)
            self.assertEqual(res['problems'], [])
            self.assertEqual(res['mechanics'], [])
            self.assertEqual(res['wiring_warnings'], [])

        # 2. Symmetry: off-axis tele_dest registers _sym pair; center/sym=False deduplicates to single shared dest
        for sym_mode in ('rotate', 'mirror'):
            with self.subTest(sym=sym_mode), tempfile.TemporaryDirectory() as temporary:
                layout_sym = """
carve((-512, -384, 512, 384), 0, 256, 'hall', sym=False)
carve_pair((128, -320, 448, 320), 0, 256, 'blue_bay', 'red_bay')
spawn(256, 0, 0, 180, 'sB')
tele_dest('bay_esc', 320, 128, 0, 180, mat='bk_telemat', sym=True)
tele_dest('mid_esc', 0, 0, 0, 90, mat='bk_telemat', sym=True)
tele_pit((256, -256, 320, -192), 0, th='blue_bay', depth=32, dest='bay_esc', sym=True)
tele_pit((160, 192, 224, 256), 0, th='blue_bay', depth=0, dest='mid_esc', sym=True)
"""
                tpl = _load_template(sym_mode, layout_src=layout_sym, items_src='', bounds='auto')
                source, _, data = _build_and_dump(tpl, temporary)
                entities = list(collide_cmp.entities(source.read_text(), with_keys=True))
                dests = {k['targetname']: k for _, c, k in entities if c == 'info_teleport_destination'}
                trigs = [k['target'] for _, c, k in entities if c == 'trigger_teleport']
                self.assertEqual(set(dests.keys()), {'bay_esc', 'bay_esc_sym', 'mid_esc'})
                self.assertEqual(sorted(trigs), ['bay_esc', 'bay_esc_sym', 'mid_esc', 'mid_esc'])
                res = check.check_map(data, quiet=True)
                self.assertEqual(res['mechanics'], [])
                self.assertEqual(res['team_symmetry'], [])
                self.assertEqual(res['wiring_warnings'], [])

        # 3. Unreferenced tele_dest produces a wiring warning
        layout_unused = """
carve((-256, -256, 256, 256), 0, 256, 'room', sym=False)
tele_dest('orphan_exit', 0, 0, 0, 0, sym=False)
"""
        d_unused = _dump_template_data(_load_template('none', layout_src=layout_unused, items_src='', bounds='auto'))
        self.assertTrue(any('orphan_exit' in w for w in d_unused['wiring_warnings']), d_unused['wiring_warnings'])

        # 4. Validation errors fail loudly
        tpl_v = _load_template('none', layout_src="carve((-256, -256, 256, 256), 0, 256, 'room', sym=False)\n", items_src='', bounds='auto')
        tpl_v['tele_dest']('ok_dest', 0, 0, 0, 0, sym=False)
        with self.assertRaises(ValueError):
            tpl_v['tele_dest']('ok_dest', 64, 0, 0, 0, sym=False)  # duplicate
        with self.assertRaises(ValueError):
            tpl_v['tele_dest']('tele0', 64, 0, 0, 0, sym=False)    # reserved auto name
        with self.assertRaises(ValueError):
            tpl_v['tele_dest']('bad_mat', 64, 0, 128, 0, mat='bk_telemat', drop_in=True, sym=False)
        with self.assertRaises(ValueError):
            tpl_v['teleporter']((-64, -64, 0, 0), 0, dest='missing', sym=False)
        with self.assertRaises(ValueError):
            tpl_v['teleporter']((-64, -64, 0, 0), 0, 64, 0, 0, 0, dest='ok_dest', sym=False)
        with self.assertRaises(ValueError):
            tpl_v['tele_pit']((-32, -32, 0, 0), 0, dest='ok_dest', sym=False)  # < 64x64
        with self.assertRaises(ValueError):
            tpl_v['tele_pit']((-64, -64, 0, 0), 0, dest='ok_dest', depth=-16, sym=False)
        with self.assertRaises(ValueError):
            tpl_v['tele_pit']((-64, -64, 0, 0), 0, dest='ok_dest', depth=24, sym=False)

    def test_elevated_drop_in_exits_clearance_reachability_and_failures(self):
        # 1. Valid elevated drop-in exit (128u above dry floor) links two rooms cleanly with zero traps
        layout_ok = """
carve((-512, -256, -128, 256), 0, 256, 'west', sym=False)
carve((128, -256, 512, 256), 0, 320, 'east', sym=False)
spawn(-416, 0, 0, 0, 'sW', sym=False)
spawn(448, 0, 0, 180, 'sE', sym=False)
tele_dest('drop_east', 256, 0, 128, 0, drop_in=True, sym=False)
tele_pit((-320, -32, -256, 32), 0, depth=32, dest='drop_east', sym=False)
tele_recess(512, 32, 0, -256, 128, 96, 180, side='+x', th='east', drop_in=True, sym=False)
"""
        with tempfile.TemporaryDirectory() as temporary:
            tpl = _load_template('none', layout_src=layout_ok, items_src='', bounds='auto')
            source, _, data = _build_and_dump(tpl, temporary)
            _, warnings, _ = _parse_map_clean(source)
            self.assertEqual(warnings, [])
            # Only 1 threshold mat (from tele_recess); zero mid-air exit mats
            self.assertEqual(len(tpl['FLOOR_DECALS']), 1)
            res = check.check_map(data, quiet=True)
            self.assertEqual(res['problems'], [])
            self.assertEqual(res['traps'], [])
            self.assertEqual(res['mechanics'], [])
            self.assertEqual(res['wiring_warnings'], [])

        # 2. >224u drop INTO WATER passes cleanly; >224u drop onto DRY floor is flagged
        for with_water, expect_err in ((True, False), (False, True)):
            with self.subTest(water=with_water):
                liq_line = "liquid((128, -256, 512, 256), 0, 64, '*water_bk', sym=False)\n" if with_water else ""
                layout_fall = f"""
carve((-512, -256, 512, 256), 0, 448, 'hall', sym=False)
{liq_line}teleporter((-320, -32, -256, 32), 0, 256, 0, 256, 0, drop_in=True, sym=False)
"""
                d_fall = _dump_template_data(_load_template('none', layout_src=layout_fall, items_src='', bounds='auto'))
                f_fall = check.check_mechanics(d_fall)
                hit = [f for f in f_fall if 'fall damage' in f]
                self.assertEqual(bool(hit), expect_err, f_fall)

        # 3. Q1 drop_in arrival headroom: origin dz+32, QuakeC +27 -> player hull spans dz+35..dz+91
        for ceil_z, expect_bad in ((176, True), (192, True), (208, True), (224, False)):
            with self.subTest(ceil_z=ceil_z):
                layout_hd = f"""
carve((-512, -256, 512, 256), 0, {ceil_z}, 'hall', sym=False)
teleporter((-320, -32, -256, 32), 0, 256, 0, 128, 0, drop_in=True, sym=False)
"""
                d_hd = _dump_template_data(_load_template('none', layout_src=layout_hd, items_src='', bounds='auto'))
                f_hd = check.check_mechanics(d_hd)
                hit = [f for f in f_hd if 'mid-air player clearance' in f]
                self.assertEqual(bool(hit), expect_bad, f_hd)
        # Sloped ceiling dipping to z=219 over dz=128 (head at 219) is flagged
        layout_slope_hd = """
carve((-512, -256, 512, 256), 0, 256, 'hall', sym=False)
sloped_ceil((192, -128, 320, 128), 'x', -1, 212, 240, 256, sym=False)
teleporter((-320, -32, -256, 32), 0, 256, 0, 128, 0, drop_in=True, sym=False)
"""
        d_shd = _dump_template_data(_load_template('none', layout_src=layout_slope_hd, items_src='', bounds='auto'))
        f_shd = check.check_mechanics(d_shd)
        self.assertTrue(any('mid-air player clearance' in f for f in f_shd), f_shd)

        # 4. Failure modes: clipped ceiling, lava drop, forward-kick into lava, trigger loop, spawn telefrag, non-drop_in midair
        bad_cases = [
            ('clipped_ceil', """
carve((-512, -256, 512, 256), 0, 192, 'hall', sym=False)
teleporter((-320, -32, -256, 32), 0, 256, 0, 128, 0, drop_in=True, sym=False)
""", 'mid-air player clearance'),
            ('lava_under', """
carve((-512, -256, 512, 256), 0, 320, 'hall', sym=False)
liquid((192, -64, 320, 64), 0, 32, '*lava1', sym=False)
teleporter((-320, -32, -256, 32), 0, 256, 0, 128, 0, drop_in=True, sym=False)
""", 'drops into lava/slime'),
            ('kick_into_lava', """
carve((-512, -256, 512, 256), 0, 320, 'hall', sym=False)
liquid((304, -64, 448, 64), 0, 32, '*lava1', sym=False)
teleporter((-320, -32, -256, 32), 0, 256, 0, 128, 0, drop_in=True, sym=False)
""", 'forward kick carries player into lava/slime'),
            ('kick_into_lava_past_96u', """
carve((-512, -256, 640, 256), 0, 320, 'hall', sym=False)
liquid((384, -64, 512, 64), 0, 32, '*lava1', sym=False)
teleporter((-320, -32, -256, 32), 0, 256, 0, 128, 0, drop_in=True, sym=False)
""", 'forward kick carries player into lava/slime'),
            ('slide_into_lava_past_touchdown', """
carve((-512, -256, 768, 256), 0, 320, 'hall', sym=False)
liquid((480, -64, 640, 64), 0, 32, '*lava1', sym=False)
teleporter((-320, -32, -256, 32), 0, 256, 0, 128, 0, drop_in=True, sym=False)
""", 'landing runway carries player into lava/slime'),
            ('slide_off_ledge_past_touchdown', """
carve((-512, -256, 768, 256), 0, 384, 'hall', sym=False)
fill((128, -256, 480, 256), 0, 96, None, sym=False)
teleporter((-320, -32, -256, 32), 0, 256, 0, 192, 0, drop_in=True, sym=False)
""", 'landing runway drops'),
            ('overshoot_water_pool_dry_fall', """
carve((-512, -256, 640, 256), 0, 448, 'hall', sym=False)
liquid((192, -128, 384, 128), 0, 64, '*water_bk', sym=False)
teleporter((-320, -32, -256, 32), 0, 256, 0, 256, 0, drop_in=True, sym=False)
""", 'fall damage'),
            ('shallow_16u_water_slides_into_lava', """
carve((-512, -256, 768, 256), 0, 320, 'hall', sym=False)
liquid((352, -64, 480, 64), 0, 16, '*water_bk', sym=False)
liquid((480, -64, 640, 64), 0, 32, '*lava1', sym=False)
teleporter((-320, -32, -256, 32), 0, 256, 0, 128, 0, drop_in=True, sym=False)
""", 'landing runway carries player into lava/slime'),
            ('shallow_8u_water_slides_into_lava', """
carve((-512, -256, 768, 256), 0, 320, 'hall', sym=False)
liquid((352, -64, 480, 64), 0, 8, '*water_bk', sym=False)
liquid((480, -64, 640, 64), 0, 32, '*lava1', sym=False)
teleporter((-320, -32, -256, 32), 0, 256, 0, 128, 0, drop_in=True, sym=False)
""", 'landing runway carries player into lava/slime'),
            ('shallow_16u_water_slides_off_ledge', """
carve((-512, -256, 768, 256), 0, 384, 'hall', sym=False)
fill((128, -256, 496, 256), 0, 64, None, sym=False)
liquid((352, -64, 496, 64), 64, 80, '*water_bk', sym=False)
teleporter((-320, -32, -256, 32), 0, 256, 0, 192, 0, drop_in=True, sym=False)
""", 'landing runway drops'),
            ('drop_onto_trigger', """
carve((-512, -256, 512, 256), 0, 320, 'hall', sym=False)
teleporter((-320, -32, -256, 32), 0, -288, 0, 128, 0, drop_in=True, sym=False)
""", 'overlaps own trigger_teleport'),
            ('drop_onto_spawn', """
carve((-512, -256, 512, 256), 0, 320, 'hall', sym=False)
spawn(256, 0, 0, 180, 's_land', sym=False)
teleporter((-320, -32, -256, 32), 0, 256, 0, 128, 0, drop_in=True, sym=False)
""", 'telefrag risk'),
            ('non_drop_in_midair', """
carve((-512, -256, 512, 256), 0, 320, 'hall', sym=False)
teleporter((-320, -32, -256, 32), 0, 256, 0, 128, 0, drop_in=False, sym=False)
""", 'lacks supported 32x32 / 56-unit player clearance'),
        ]
        for label, layout_bad, expected_sub in bad_cases:
            with self.subTest(case=label):
                d_bad = _dump_template_data(_load_template('none', layout_src=layout_bad, items_src='', bounds='auto'))
                f_bad = check.check_mechanics(d_bad)
                self.assertTrue(any(expected_sub in f for f in f_bad), f_bad)

        # Lava placed past full airborne arc (~192u) + 96u ground slide (>288u ahead) is clean
        layout_far_lava = """
carve((-512, -256, 768, 256), 0, 320, 'hall', sym=False)
liquid((576, -64, 704, 64), 0, 32, '*lava1', sym=False)
teleporter((-320, -32, -256, 32), 0, 256, 0, 128, 0, drop_in=True, sym=False)
"""
        d_far = _dump_template_data(_load_template('none', layout_src=layout_far_lava, items_src='', bounds='auto'))
        self.assertEqual(check.check_mechanics(d_far), [])

        # Deep (>=28u, waterlevel 2) water pool at landing damps forward drift before lava
        layout_deep_water = """
carve((-512, -256, 768, 256), 0, 320, 'hall', sym=False)
liquid((352, -64, 480, 64), 0, 64, '*water_bk', sym=False)
liquid((480, -64, 640, 64), 0, 32, '*lava1', sym=False)
teleporter((-320, -32, -256, 32), 0, 256, 0, 128, 0, drop_in=True, sym=False)
"""
        d_deep = _dump_template_data(_load_template('none', layout_src=layout_deep_water, items_src='', bounds='auto'))
        self.assertEqual(check.check_mechanics(d_deep), [])

        # Shallow 16u water still prevents >224u fall damage (QuakeC checks watertype) when runout is safe
        layout_shallow_safe = """
carve((-512, -256, 768, 256), 0, 448, 'hall', sym=False)
liquid((192, -128, 640, 128), 0, 16, '*water_bk', sym=False)
teleporter((-320, -32, -256, 32), 0, 256, 0, 256, 0, drop_in=True, sym=False)
"""
        d_sh_safe = _dump_template_data(_load_template('none', layout_src=layout_shallow_safe, items_src='', bounds='auto'))
        self.assertEqual(check.check_mechanics(d_sh_safe), [])

    def test_check_mechanics_and_check_map_catch_spawns_in_movers_and_trigger_hurt(self):
        # 1. Q1 MP spawns inside an untargeted func_plat pit/shaft, straddling a closed func_door,
        #    and inside a swept door pocket must be flagged by check_mechanics().
        layout_q1_bad = """
carve((-512, -384, 512, 384), 0, 320, 'hall', sym=False)
carve((-256, -64, -128, 64), -16, 320, 'pit', sym=False)
plat((-256, -64, -128, 64), 0, 192, thickness=16, sym=False)
door((64, -64, 80, 64), 0, 128, angle=90, sym=False)
spawn(-192, 0, -16, 0, 'in_plat_pit', sym=False)
spawn(-192, 0, 208, 0, 'in_plat_headroom', sym=False)
spawn(64, 0, 0, 180, 'in_closed_door', sym=False)
spawn(64, 96, 0, 180, 'in_door_sweep', sym=False)
spawn(-416, -256, 0, 0, 'clean_a', sym=False)
spawn(384, -256, 0, 180, 'clean_b', sym=False)
"""
        d_q1_bad = _dump_template_data(_load_template('none', layout_src=layout_q1_bad, items_src='', bounds='auto'))
        f_q1 = check.check_mechanics(d_q1_bad)
        self.assertTrue(any('func_plat #0' in f and 'in_plat_pit' in f for f in f_q1), f_q1)
        self.assertTrue(any('func_plat #0' in f and 'in_plat_headroom' in f for f in f_q1), f_q1)
        self.assertTrue(any('func_door #1' in f and 'in_closed_door' in f for f in f_q1), f_q1)
        self.assertTrue(any('func_door #1' in f and 'in_door_sweep' in f for f in f_q1), f_q1)
        self.assertFalse(any('clean_a' in f or 'clean_b' in f for f in f_q1), f_q1)

        # Clean spawns sitting 16u outside mover bounds (touching edge cleanly), cleanly above an
        # untargeted func_plat rider shaft (sz == z_high + 56), and standing directly ON TOP of a
        # horizontal closed func_door (sz == z1) must NOT be falsely flagged.
        layout_q1_ok = """
carve((-512, -384, 512, 384), 0, 320, 'hall', sym=False)
carve((-256, -64, -128, 64), -16, 320, 'pit', sym=False)
plat((-256, -64, -128, 64), 0, 192, thickness=16, sym=False)
door((64, -64, 80, 64), 0, 128, angle=90, sym=False)
spawn(-112, 0, 0, 0, 'beside_plat', sym=False)
spawn(-192, 0, 248, 0, 'above_plat_headroom', sym=False)
spawn(48, 0, 0, 180, 'beside_door', sym=False)
spawn(72, 0, 128, 180, 'on_top_of_door', sym=False)
"""
        d_q1_ok = _dump_template_data(_load_template('none', layout_src=layout_q1_ok, items_src='', bounds='auto'))
        self.assertEqual(check.check_mechanics(d_q1_ok), [])

        # NOT_DEATHMATCH (2048) mover is ignored for DM spawns, while DM-only (1792) mover is ignored for player_start.
        d_sf = _dump_template_data(_load_template('none', layout_src=layout_q1_ok, items_src='', bounds='auto'))
        d_sf['movers'] = [
            {'classname': 'func_door', 'rect': [-128, -16, -96, 16], 'z0': 0, 'z1': 96,
             'delta': [0, 96, 0], 'keys': {'spawnflags': 2048}},
            {'classname': 'func_door', 'rect': [32, -16, 64, 16], 'z0': 0, 'z1': 96,
             'delta': [0, 96, 0], 'keys': {'spawnflags': 1792}},
        ]
        d_sf['spawns'] = [(-112, 0, 0, 0, 'dm_ok')]
        d_sf['player_start'] = (48, 0, 0, 0)
        self.assertEqual(check.check_mechanics(d_sf), [])

        # 2. Q1 & Q2 MP trigger_hurt overlap flagged in check_map() problems (respecting NOT_DEATHMATCH & Q2 START_OFF).
        layout_hurt = """
carve((-384, -256, 384, 256), 0, 256, 'hall', sym=False)
trigger_hurt((-64, -64, 64, 64), 0, 96, dmg=20, sym=False)
trigger_hurt((128, -64, 256, 64), 0, 96, dmg=50, spawnflags=2048, sym=False)
spawn(0, 0, 0, 0, 'in_hurt', sym=False)
spawn(192, 0, 0, 180, 'in_nodm_hurt', sym=False)
spawn(-256, 0, 0, 0, 'safe_s', sym=False)
"""
        d_hurt = _dump_template_data(_load_template('none', layout_src=layout_hurt, items_src='', bounds='auto'))
        res_hurt = check.check_map(d_hurt, quiet=True)
        self.assertTrue(any('in_hurt' in p and 'trigger_hurt' in p for p in res_hurt['problems']), res_hurt['problems'])
        self.assertFalse(any('in_nodm_hurt' in p or 'safe_s' in p for p in res_hurt['problems']), res_hurt['problems'])

        # 3. Q2: spawns, team_spawns, and player_starts in mover volumes + Q2 64x64 dmspot pad overlap + START_OFF hurt.
        d_q2 = _dump_template_data(_load_template('none', layout_src=layout_q1_ok, items_src='', bounds='auto'))
        d_q2['game'] = 'q2'
        d_q2['spawns'] = [
            (-192, 0, -16, 0, 'q2_pit'),
            (40, 0, 0, 180, 'q2_pad_only'),  # 24u from door x=64 -> 32x32 hull clear, 64x64 dmspot hits [8..72]
            (-416, -256, 0, 0, 'q2_ok'),
        ]
        d_q2['team_spawns'] = [
            (64, 0, 0, 180, 1),   # player hull overlaps closed door -> flagged
            (40, 0, 0, 180, 2),   # 24u from door: info_player_team1/2 have NO 64x64 dmspot pad -> clean
        ]
        d_q2['player_starts'] = [
            (40, 0, 0, 180),    # info_player_start has no dmspot pad -> 24u from door is clear
            (-192, 0, -16, 0),  # inside plat pit -> flagged
        ]
        d_q2['triggers'] = [
            {'classname': 'trigger_hurt', 'rect': [-448, -288, -384, -224], 'z0': 0, 'z1': 64,
             'keys': {'dmg': 25, 'spawnflags': 1}},  # Q2 START_OFF -> ignored
            {'classname': 'trigger_hurt', 'rect': [-256, -64, -128, 64], 'z0': -16, 'z1': 64,
             'keys': {'dmg': 25, 'spawnflags': 0}},  # active -> flagged
        ]
        f_q2 = check.check_mechanics(d_q2, game='q2')
        self.assertTrue(any('func_plat #0' in f and 'q2_pit' in f for f in f_q2), f_q2)
        self.assertTrue(any('func_door #1' in f and 'q2_pad_only' in f and 'dmspot' in f for f in f_q2), f_q2)
        self.assertTrue(any('func_door #1' in f and 'team spawn #0' in f for f in f_q2), f_q2)
        self.assertTrue(any('func_plat #0' in f and 'player_start #1' in f for f in f_q2), f_q2)
        self.assertFalse(any('player_start #0' in f or 'team spawn #1' in f or 'q2_ok' in f for f in f_q2), f_q2)

        res_q2 = check.check_map(d_q2, game='q2', quiet=True)
        self.assertTrue(any('q2_pit' in p and 'trigger_hurt' in p for p in res_q2['problems']), res_q2['problems'])
        self.assertTrue(any('info_player_start #1' in p and 'trigger_hurt' in p for p in res_q2['problems']), res_q2['problems'])
        self.assertFalse(any('q2_ok' in p and 'trigger_hurt' in p for p in res_q2['problems']), res_q2['problems'])

    def test_check_mechanics_sp_mode_allows_sp_starts_on_lifts_but_checks_dm_spawns(self):
        # Single-player maps that open on a lowered func_plat or on top of a rising-lift
        # func_door (angle=-1) are valid SP starts (handled by SP spawn resolution), while
        # deathmatch spawns on hybrid SP+DM maps must still be checked against movers.
        layout_plat_start = """
carve((-256, -256, 256, 256), 0, 256, 'room', sym=False)
carve((-64, -64, 64, 64), -16, 256, 'pit', sym=False)
plat((-64, -64, 64, 64), 0, 128, thickness=16, sym=False)
player_start(0, 0, 0, 0)
player_start2(16, 16, 0, 0)
coop_spawn(-16, -16, 0, 0)
trigger_changelevel((128, -64, 192, 64), 0, 96, map='e1m2', sym=False)
"""
        d_plat = _dump_template_data(_load_template('none', layout_src=layout_plat_start, items_src='', bounds='auto'))
        self.assertEqual(check.check_mechanics(d_plat, mode='sp'), [])
        res_plat = check.check_map(d_plat, mode='sp', quiet=True)
        self.assertEqual(res_plat['mechanics'], [], res_plat['mechanics'])

        layout_door_lift = """
carve((-256, -256, 256, 256), 0, 256, 'room', sym=False)
carve((-64, -64, 64, 64), -128, 256, 'shaft', sym=False)
door((-64, -64, 64, 64), -128, 0, angle=-1, lip=8, sym=False)
player_start(0, 0, 0, 0)
coop_spawn(16, 0, 0, 0)
trigger_changelevel((128, -64, 192, 64), 0, 96, map='e1m2', sym=False)
"""
        d_door = _dump_template_data(_load_template('none', layout_src=layout_door_lift, items_src='', bounds='auto'))
        self.assertEqual(check.check_mechanics(d_door, mode='sp'), [])
        res_door = check.check_map(d_door, mode='sp', quiet=True)
        self.assertEqual(res_door['mechanics'], [], res_door['mechanics'])
        self.assertEqual(res_door['sp_problems'], [], res_door['sp_problems'])

        # Hybrid SP+DM map: player_start on the lowered plat is exempt in --mode sp,
        # but a DM spawn overlapping the same plat is still flagged.
        d_hybrid = _dump_template_data(_load_template('none', layout_src=layout_plat_start, items_src='', bounds='auto'))
        d_hybrid['spawns'] = [(0, 0, 0, 0, 'dm_on_plat'), (-176, 0, 0, 0, 'dm_clean')]
        f_sp = check.check_mechanics(d_hybrid, mode='sp')
        self.assertTrue(any('func_plat #0' in f and 'dm_on_plat' in f for f in f_sp), f_sp)
        self.assertFalse(any('player_start' in f or 'coop_spawn' in f or 'dm_clean' in f for f in f_sp), f_sp)
        res_hybrid = check.check_map(d_hybrid, mode='sp', quiet=True)
        self.assertTrue(any('dm_on_plat' in f for f in res_hybrid['mechanics']), res_hybrid['mechanics'])
        self.assertFalse(any('player_start' in f or 'coop_spawn' in f for f in res_hybrid['mechanics']), res_hybrid['mechanics'])

        # SP start buried INSIDE a lowered func_plat slab (pit floor z=-16, slab -16..0)
        # or inside a closed func_door (-128..0) must still be flagged in --mode sp, while
        # standing in the cleared doorway of a START_OPEN func_door passes.
        d_buried_plat = _dump_template_data(_load_template('none', layout_src=layout_plat_start, items_src='', bounds='auto'))
        d_buried_plat['player_start'] = [0, 0, -16, 0]
        f_bp = check.check_mechanics(d_buried_plat, mode='sp')
        self.assertTrue(any('func_plat #0' in f and 'player_start at (0,0,-16)' in f for f in f_bp), f_bp)
        self.assertFalse(any('player_start2' in f or 'coop_spawn' in f for f in f_bp), f_bp)
        res_bp = check.check_map(d_buried_plat, mode='sp', quiet=True)
        self.assertTrue(any('func_plat #0' in f and 'player_start at (0,0,-16)' in f for f in res_bp['mechanics']), res_bp['mechanics'])

        d_buried_door = _dump_template_data(_load_template('none', layout_src=layout_door_lift, items_src='', bounds='auto'))
        d_buried_door['player_start'] = [0, 0, -64, 0]
        f_bd = check.check_mechanics(d_buried_door, mode='sp')
        self.assertTrue(any('func_door #0' in f and 'player_start at (0,0,-64)' in f for f in f_bd), f_bd)
        self.assertFalse(any('coop_spawn' in f for f in f_bd), f_bd)

        layout_start_open = """
carve((-256, -256, 256, 256), 0, 256, 'room', sym=False)
door((-32, -32, 32, 32), 0, 96, angle=-1, lip=8, spawnflags=1, sym=False)
player_start(0, 0, 0, 0)
trigger_changelevel((128, -64, 192, 64), 0, 96, map='e1m2', sym=False)
"""
        d_open = _dump_template_data(_load_template('none', layout_src=layout_start_open, items_src='', bounds='auto'))
        self.assertEqual(check.check_mechanics(d_open, mode='sp'), [])
        d_open['player_start'] = [0, 0, 112, 0]  # inside START_OPEN door's initial open position (88..184)
        f_open_bad = check.check_mechanics(d_open, mode='sp')
        self.assertTrue(any('func_door #0' in f and 'player_start at (0,0,112)' in f for f in f_open_bad), f_open_bad)

    def test_pick_spawns_and_sym_exclude_movers_trigger_hurt_and_tele_runway(self):
        import json
        import pathlib
        import tempfile
        import pick_spawns
        import pick_spawns_sym

        # Compact symmetric Q1 map with untargeted func_plat pits, closed/swept func_door shutters,
        # active trigger_hurt zones, and a teleporter whose forward 96u exit runway extends to +128u.
        layout = """
carve((-448, -320, 448, 320), 0, 320, 'arena', sym=False)
# Sightline-blocking baffles so both pick_spawns and pick_spawns_sym find multiple spawns quickly
fill((-64, -320, 64, -96), 0, 320, None, sym=False)
fill((-64, 96, 64, 320), 0, 320, None, sym=False)
fill((160, -32, 384, 32), 0, 320, None, sym=False)
fill((-384, -32, -160, 32), 0, 320, None, sym=False)
# Symmetric func_plat pits on both halves (reproducing CDEFG-176 / CDEFG-183)
carve((128, 128, 224, 224), -16, 320, 'lift', sym=True)
plat((128, 128, 224, 224), 0, 192, thickness=16, sym=True)
# Symmetric closed/swept func_door shutters
door((160, -256, 176, -160), 0, 128, angle=90, sym=True)
# Symmetric active trigger_hurt volumes
trigger_hurt((288, 128, 416, 256), 0, 96, dmg=20, sym=True)
# Teleporter exiting at (-96, 0, 0) facing +X (angle=0) -> runway extends along x=-96..32, y=-32..32
teleporter((-416, -288, -352, -224), 0, -96, 0, 0, 0, sym=False)
spawn(-320, 160, 0, 0, 'seed', sym=False)
"""
        d = _dump_template_data(_load_template('rotate', layout_src=layout, items_src='', bounds='auto'))
        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / 'movers_map.json'
            jp.write_text(json.dumps(d), encoding='utf-8')

            res_max = pick_spawns.solve_spawns(str(jp), mode='max', min_dist=160, seeds=20)
            res_sym = pick_spawns_sym.solve_sym_spawns(str(jp), sym='rotate', mind=160, seeds=20)
            self.assertGreaterEqual(len(res_max['spawns']), 2, res_max)
            self.assertGreaterEqual(len(res_sym['spawns']), 2, res_sym)

            # Verify every single emitted candidate from _build_candidates avoids movers, hurt, and runway
            g = pick_spawns._load_check_env(str(jp))
            cands, _ = pick_spawns._build_candidates(g, item_radius=192)
            self.assertTrue(cands)
            for cx, cy, cz, _th, _node in cands:
                # Never inside either plat pit (z=-16) or plat XY + 8u margin
                self.assertEqual(cz, 0, f'candidate landed in plat pit at ({cx},{cy},{cz})')
                self.assertFalse(104 < cx < 248 and 104 < cy < 248, f'candidate hit +X plat: ({cx},{cy})')
                self.assertFalse(-248 < cx < -104 and -248 < cy < -104, f'candidate hit -X plat: ({cx},{cy})')
                # Never inside +X trigger_hurt (288..416, 128..256) or rotated copy (-416..-288, -256..-128)
                self.assertFalse(272 < cx < 432 and 112 < cy < 272, f'candidate hit +X trigger_hurt: ({cx},{cy})')
                # Never in the Q1 teleporter forward exit runway (x=-96..32, y=-32..32)
                self.assertFalse(-112 < cx < 32 and -32 < cy < 32, f'candidate hit tele runway: ({cx},{cy})')

            # Pasting solver-emitted spawns back into the map must pass check_map() with 0 problems & 0 mechanics findings
            for label, sp_list in (
                ('pick_spawns', res_max['spawns']),
                ('pick_spawns_sym', res_sym['spawns']),
            ):
                with self.subTest(solver=label):
                    d_test = json.loads(json.dumps(d))
                    d_test['spawns'] = [
                        (s['x'], s['y'], s['z'], s['angle'], f"{label}_{idx}")
                        for idx, s in enumerate(sp_list)
                    ]
                    chk = check.check_map(d_test, quiet=True)
                    self.assertEqual(chk['problems'], [], chk['problems'])
                    self.assertEqual(chk['mechanics'], [], chk['mechanics'])

            # Q2 mode: pick_spawns & pick_spawns_sym exclude Q2 movers & active trigger_hurt
            d_q2 = json.loads(json.dumps(d))
            d_q2['game'] = 'q2'
            d_q2['teleports'] = []
            d_q2['tele_fixtures'] = []
            d_q2['player_starts'] = [(-320, 160, 0, 0)]
            jp_q2 = pathlib.Path(td) / 'movers_q2.json'
            jp_q2.write_text(json.dumps(d_q2), encoding='utf-8')
            res_q2_max = pick_spawns.solve_spawns(str(jp_q2), mode='max', min_dist=160, seeds=20)
            res_q2_sym = pick_spawns_sym.solve_sym_spawns(str(jp_q2), sym='rotate', mind=160, seeds=20)
            self.assertGreaterEqual(len(res_q2_max['spawns']), 2, res_q2_max)
            self.assertGreaterEqual(len(res_q2_sym['spawns']), 2, res_q2_sym)
            for label, sp_list in (('q2_max', res_q2_max['spawns']), ('q2_sym', res_q2_sym['spawns'])):
                with self.subTest(solver=label):
                    d_t2 = json.loads(json.dumps(d_q2))
                    d_t2['spawns'] = [
                        (s['x'], s['y'], s['z'], s['angle'], f"{label}_{idx}")
                        for idx, s in enumerate(sp_list)
                    ]
                    chk2 = check.check_map(d_t2, game='q2', quiet=True)
                    self.assertEqual(chk2['problems'], [], chk2['problems'])
                    self.assertEqual(chk2['mechanics'], [], chk2['mechanics'])

            # Mirrored-copy check in pick_spawns_sym.py: when the written +x half is clear
            # but an asymmetric mover/hurt sits on the mirrored -x half, candidates whose
            # mirror copy would land in it must be rejected.
            layout_asym_base = """
carve((-256, -128, 256, 128), 0, 256, 'hall', sym=False)
fill((-16, -128, 16, 64), 0, 256, None, sym=False)
spawn(128, 0, 0, 180, 'seed', sym=False)
"""
            d_asym_clean = _dump_template_data(_load_template('none', layout_src=layout_asym_base, items_src='', bounds='auto'))
            jp_asym_clean = pathlib.Path(td) / 'asym_clean.json'
            jp_asym_clean.write_text(json.dumps(d_asym_clean), encoding='utf-8')
            res_asym_clean = pick_spawns_sym.solve_sym_spawns(
                str(jp_asym_clean), sym='mirror', mind=128, half_x0=64, half_x1=224,
                exclude=[(64, 32, 256, 128)], seeds=10,
            )
            self.assertGreater(res_asym_clean['candidates'], 0, res_asym_clean)
            self.assertGreaterEqual(len(res_asym_clean['spawns']), 1, res_asym_clean)

            d_asym_blocked = json.loads(json.dumps(d_asym_clean))
            # Asymmetric func_door on the mirrored -x half only (written +x half stays untouched)
            d_asym_blocked['movers'] = [{
                'classname': 'func_door',
                'rect': [-224, -128, -64, 64],
                'z0': 0, 'z1': 128, 'delta': [0, 0, 120], 'keys': {},
            }]
            jp_asym_blocked = pathlib.Path(td) / 'asym_blocked.json'
            jp_asym_blocked.write_text(json.dumps(d_asym_blocked), encoding='utf-8')
            res_asym_blocked = pick_spawns_sym.solve_sym_spawns(
                str(jp_asym_blocked), sym='mirror', mind=128, half_x0=64, half_x1=224,
                exclude=[(64, 32, 256, 128)], seeds=10,
            )
            self.assertEqual(res_asym_blocked['candidates'], 0, res_asym_blocked)
            self.assertEqual(res_asym_blocked['spawns'], [], res_asym_blocked)

    def test_item_overlap_teleporter_pads_collars_frames_and_dests(self):
        # 1. Q2: reproduce q2_ffa_silo case (ammo_cells 32u from tele_pad center clips 16u collar/pad),
        #    plus item on Q2 misc_teleporter_dest (64x64 dmspot) vs clear items just outside footprint.
        q2_layout = """
GAME = 'q2'
carve((-384, -256, 384, 256), 0, 256, 'hall', sym=False)
tele_dest('exit_a', 192, 0, 0, 180, sym=False)
tele_pad(-160, 0, 0, dest='exit_a', sym=False)
spawn(0, -192, 0, 90, 's1', sym=False)
"""
        q2_bad_items = """
item('ammo_cells', -192, 0, 0, sym=False)        # 32u from pad center (-160, 0): clips pad + 16u collar
item('ammo_shells', -112, 0, 0, sym=False)       # 48u from pad center (-160, 0): clips +x 16u collar (-128..-112)
item('item_health', 224, 0, 0, sym=False)        # 32u from Q2 64x64 dmspot at (192, 0): overlaps (160..224)
"""
        ns_q2_bad = _load_template('none', layout_src=q2_layout, items_src=q2_bad_items, bounds='auto')
        res_q2_bad = check.check_map(_dump_template_data(ns_q2_bad), game='q2', quiet=True)
        ip_q2 = res_q2_bad['item_problems']
        self.assertEqual(len(ip_q2), 3, ip_q2)
        self.assertTrue(any('(-192,0,0)' in m and 'tele_pad #0' in m for m in ip_q2), ip_q2)
        self.assertTrue(any('(-112,0,0)' in m and 'collar' in m for m in ip_q2), ip_q2)
        self.assertTrue(any('(224,0,0)' in m and "tele_dest 'exit_a'" in m and '64x64 Q2 dmspot' in m for m in ip_q2), ip_q2)

        q2_ok_items = """
item('ammo_cells', -224, 0, 0, sym=False)        # [-239, -209] clears collar edge -208
item('item_health', 240, 0, 0, sym=False)        # [225, 255] clears dmspot edge 224
"""
        ns_q2_ok = _load_template('none', layout_src=q2_layout, items_src=q2_ok_items, bounds='auto')
        res_q2_ok = check.check_map(_dump_template_data(ns_q2_ok), game='q2', quiet=True)
        self.assertEqual(res_q2_ok['item_problems'], [], res_q2_ok['item_problems'])

        # 2. Q1: tele_pit 16u rim collar, tele_gate outer frame, and Q1 32x32 landing hull destination.
        q1_layout = """
carve((-384, -256, 384, 256), 0, 256, 'hall', sym=False)
tele_pit((-192, -32, -96, 64), 0, 192, 0, 0, 180, depth=32, sym=False)
tele_gate(384, -96, 0, 0, 192, 0, 270, side='+x', sym=False)
spawn(-256, -192, 0, 0, 's1', sym=False)
"""
        q1_bad_items = """
item('item_shells', -208, 16, 0, sym=False)      # clips tele_pit #0 16u rim collar (-208..-192)
item('item_rockets', 360, -128, 0, sym=False)    # clips tele_gate #1 outer frame (x=368..384, y=-144..-48)
item('item_health', 192, 0, 0, sym=False)        # sits on teleporter #0 Q1 landing hull (192, 0, 0)
"""
        ns_q1_bad = _load_template('none', layout_src=q1_layout, items_src=q1_bad_items, bounds='auto')
        res_q1_bad = check.check_map(_dump_template_data(ns_q1_bad), game='q1', quiet=True)
        ip_q1 = [m for m in res_q1_bad['item_problems'] if 'overlaps' in m]
        self.assertEqual(len(ip_q1), 3, res_q1_bad['item_problems'])
        self.assertTrue(any('(-208,16,0)' in m and 'tele_pit #0' in m for m in ip_q1), ip_q1)
        self.assertTrue(any('(360,-128,0)' in m and 'tele_gate #1' in m for m in ip_q1), ip_q1)
        self.assertTrue(any('(192,0,0)' in m and 'destination' in m and '32x32' in m for m in ip_q1), ip_q1)

        q1_ok_items = """
item('item_shells', -224, 16, 0, sym=False)      # [-240, -208] flush outside collar (-208)
item('item_rockets', 352, -128, 0, sym=False)    # [336, 368] flush outside tele_gate outer frame (368..384)
item('item_health', 224, 0, 0, sym=False)        # [208, 240] flush outside Q1 32x32 landing hull (176..208)
"""
        ns_q1_ok = _load_template('none', layout_src=q1_layout, items_src=q1_ok_items, bounds='auto')
        res_q1_ok = check.check_map(_dump_template_data(ns_q1_ok), game='q1', quiet=True)
        self.assertEqual(res_q1_ok['item_problems'], [], res_q1_ok['item_problems'])

    def test_replacing_textures_block_eliminates_all_primitive_blockout_defaults(self):
        # Replacing only the top TEXTURES block (textures(), fixture_tex(), EDGE_TEX, LIQUID_TEX,
        # TELE_WARP_TEX, TELE_MAT_TEX, PLAT_TEX, BUTTON_TEX, DOOR_TEX, SECRET_DOOR_TEX) must leave
        # zero bk_* / *water_bk defaults on any primitive even when _layout.py uses default texture args.
        custom_textures = """
EDGE_TEX = 'st_trim'
LIQUID_TEX = '*water_st'
TELE_WARP_TEX = '*st_tele'
TELE_MAT_TEX = 'st_telemat'
PLAT_TEX = 'st_plat'
BUTTON_TEX = 'st_button'
DOOR_TEX = 'st_door'
SECRET_DOOR_TEX = 'st_secret'

def textures(kind, th, role):
    trio = ('st_flr', 'st_ceil', 'st_wall') if kind != 'sky' else ('sky_st',) * 3
    return tuple(map_tex(t) for t in trio)

def fixture_tex(th):
    return map_tex('st_wlamp')
"""
        q1_layout = custom_textures + """
carve((-512, -512, 512, 512), -64, 384, 'hall', sym=False)
liquid((-448, -448, -320, -320), -64, -16, sym=False)
tele_gate(-512, 32, 0, 0, 0, 0, 0, side='-x', sym=False)
tele_recess(512, 32, 0, 0, 64, 0, 180, side='+x', sym=False)
tele_pit((-192, -320, -96, -224), 0, 0, 128, 0, 0, depth=32, sym=False)
tele_pad(160, -256, 0, 0, 192, 0, 0, sym=False)
tele_pair((-512, -160, 0, '-x'), (512, -160, 0, '+x'), recess=False, sym=False)
plat((-256, 128, -128, 256), 0, 128, sym=False)
button((-512, 224, -504, 256), 32, 64, 180, 'd_btn', sym=False)
door((128, 128, 256, 144), 0, 128, targetname='d_btn',
     button={'rect': (256, 160, 264, 192), 'z0': 32, 'z1': 64, 'angle': 0}, sym=False)
secret_door((-64, 496, 64, 512), 0, 128, angle=0, sym=False)
episode_gate((-320, 320, -192, 336), 0, 128, episode=1, sym=False)
boss_gate((192, 320, 320, 336), 0, 128, sym=False)
# Explicit None opt-outs (frame=None / mat=None) and explicit per-call overrides still work
tele_pit((288, -320, 384, -224), 0, 0, 256, 0, 0, depth=0, frame=None, mat=None, sym=False)
door((-320, -128, -192, -112), 0, 128, tex='st_override', sym=False)
spawn(0, 0, 0, 0, 's1', sym=False)
"""
        ns_q1 = _load_template('none', layout_src=q1_layout, items_src='', bounds='auto')
        with tempfile.TemporaryDirectory() as td:
            mp, _, data = _build_and_dump(ns_q1, td, 'custom_b2_q1')
            faces, brushes, _ = texcheck.map_data(mp)
        owner_cls = {idx: b['classname'] for idx, b in enumerate(brushes)}
        self.assertEqual(check.check_blockout_textures(data), [])
        self.assertEqual(texcheck.blockout_texture_checks(faces, owner_class=owner_cls), [])
        # Confirm every primitive picked up its custom default and explicit opt-outs/overrides held
        self.assertEqual(data['liquids'][0][3], '*water_st')
        pit_no_collar = [fx for fx in data['tele_fixtures'] if fx.get('shape') == 'pit' and fx['depth'] == 0][0]
        self.assertIsNone(pit_no_collar['frame'])
        mover_texs = {(m['classname'], m['tex']) for m in data['movers']}
        self.assertIn(('func_plat', 'st_plat'), mover_texs)
        self.assertIn(('func_button', 'st_button'), mover_texs)
        self.assertIn(('func_door', 'st_door'), mover_texs)
        self.assertIn(('func_door', 'st_override'), mover_texs)
        self.assertIn(('func_door_secret', 'st_secret'), mover_texs)
        self.assertIn(('func_episodegate', 'st_door'), mover_texs)
        self.assertIn(('func_bossgate', 'st_door'), mover_texs)
        self.assertTrue(all(
            fx['frame'] in (None, 'st_trim') and fx['warp'] == '*st_tele'
            for fx in data['tele_fixtures']
        ), data['tele_fixtures'])

        # Q2 mode: train() uses PLAT_TEX, tele_gate(..., warp=None) still omits backdrop cleanly
        q2_layout = "GAME = 'q2'\nTEXSET = 'sttex'\n" + custom_textures + """
carve((-512, -512, 512, 512), -64, 384, 'hall', sym=False)
liquid((-448, -448, -320, -320), -64, -16, sym=False)
tele_gate(-512, 32, 0, 0, 0, 0, 0, side='-x', warp=None, sym=False)
tele_pad(160, -256, 0, 0, 192, 0, 0, frame=None, sym=False)
train((-128, -128, -64, -64), 0, 16, [(-128, -128, 0), (128, -128, 0)], sym=False)
plat((-256, 128, -128, 256), 0, 128, sym=False)
door((128, 128, 256, 144), 0, 128, sym=False)
spawn(0, 0, 0, 0, 's1', sym=False)
"""
        ns_q2 = _load_template('none', layout_src=q2_layout, items_src='', bounds='auto')
        with tempfile.TemporaryDirectory() as td:
            mp2, _, data2 = _build_and_dump(ns_q2, td, 'custom_b2_q2')
            faces2, brushes2, _ = texcheck.map_data(mp2, game='q2')
        owner_cls2 = {idx: b['classname'] for idx, b in enumerate(brushes2)}
        self.assertEqual(check.check_blockout_textures(data2), [])
        self.assertEqual(texcheck.blockout_texture_checks(faces2, owner_class=owner_cls2), [])
        self.assertIsNone(data2['tele_fixtures'][0]['warp'])
        self.assertIsNone(data2['tele_fixtures'][1]['frame'])
        train_movers = [m for m in data2['movers'] if m['classname'] == 'func_train']
        self.assertEqual([m['tex'] for m in train_movers], ['st_plat'])

    def test_default_door_uses_bk_door_and_avoids_flush_wall_u_phase(self):
        import subprocess
        import sys
        from PIL import Image

        texgen_script = Path(__file__).resolve().parent.parent / 'template' / 'texgen_blockout.py'
        # 1. texgen_blockout.py emits 64x64 bk_door in both Q1 and Q2 modes
        with tempfile.TemporaryDirectory() as td:
            q1_dir = Path(td) / 'q1'
            q1_dir.mkdir()
            subprocess.run(
                [sys.executable, str(texgen_script), 'bktex'],
                cwd=q1_dir, check=True, capture_output=True, text=True,
            )
            wad_entries = dict(
                line.split('=', 1)
                for line in (q1_dir / 'wad_args.txt').read_text(encoding='utf-8').splitlines()
                if '=' in line
            )
            self.assertIn('bk_door', wad_entries)
            with Image.open(q1_dir / wad_entries['bk_door']) as im:
                self.assertEqual(im.size, (64, 64))

            q2_dir = Path(td) / 'textures' / 'bktex'
            subprocess.run(
                [sys.executable, str(texgen_script), str(q2_dir), '--game', 'q2'],
                cwd=td, check=True, capture_output=True, text=True,
            )
            self.assertTrue((q2_dir / 'bk_door.png').is_file())
            self.assertTrue((q2_dir / 'bk_door.wal_json').is_file())
            with Image.open(q2_dir / 'bk_door.png') as im:
                self.assertEqual(im.size, (64, 64))

        # 2. Flush 16u-grid doorway off a 64u boundary (CDEFG-179 repro):
        #    default door() uses bk_door -> 0 wall-u-phase findings; explicit bk_base with
        #    world_u=False still reproduces wall-u-phase against coplanar bk_base wall kickplate.
        def _run_flush_door(door_extra=''):
            layout = f"""
carve((-256, -320, 256, -96), 32, 256, 'south', sym=False)
carve((-256, -80, 256, 192), 32, 256, 'north', sym=False)
carve((-80, -96, 48, -80), 32, 160, 'north', door=True, sym=False)
door((-80, -96, 48, -80), 32, 160, angle=-1, speed=320, wait=2{door_extra}, sym=False)
spawn(0, 64, 32, 0, 's1', sym=False)
"""
            ns = _load_template('none', layout_src=layout, items_src='', bounds='auto')
            periods = {
                'bk_base': (64, 32), 'bk_door': (64, 64), 'bk_trim': (64, 16),
                'bk_z1_wall': (128, 128), 'bk_z2_wall': (128, 128),
                'bk_z1_flr': (64, 64), 'bk_z2_flr': (64, 64),
                'bk_z1_ceil': (64, 64), 'bk_z2_ceil': (64, 64),
                'bk_z1_strp': (64, 16), 'bk_z2_strp': (64, 16),
            }
            with tempfile.TemporaryDirectory() as td:
                mp, _, data = _build_and_dump(ns, td, 'flush_door')
                faces, brushes, _ = texcheck.map_data(mp)
            for face in faces:
                face.period = periods.get(face.texture.lower())
            vis = texcheck.source_visibility(faces, brushes)
            findings = texcheck.alignment_checks(vis)
            return data, [f for f in findings if f['code'] == 'wall-u-phase']

        data_default, u_default = _run_flush_door()
        self.assertEqual(data_default['movers'][0]['tex'], 'bk_door')
        self.assertEqual(u_default, [], u_default)

        _, u_legacy = _run_flush_door(", tex='bk_base'")
        self.assertTrue(u_legacy, 'Expected flush bk_base door with world_u=False to trip wall-u-phase')

        # 3. secret_door() keeps SECRET_DOOR_TEX = 'bk_base' with world_u=True so it stays
        #    visually disguised as a wall (not bk_door) and produces 0 wall-u-phase findings
        #    even when placed flush off a 64u boundary.
        secret_layout = """
carve((-256, -320, 256, -96), 32, 256, 'south', sym=False)
carve((-256, -80, 256, 192), 32, 256, 'north', sym=False)
carve((-80, -96, 48, -80), 32, 160, 'north', door=True, sym=False)
secret_door((-80, -96, 48, -80), 32, 160, angle=0, sym=False)
spawn(0, 64, 32, 0, 's1', sym=False)
"""
        ns_sec = _load_template('none', layout_src=secret_layout, items_src='', bounds='auto')
        periods = {
            'bk_base': (64, 32), 'bk_door': (64, 64), 'bk_trim': (64, 16),
            'bk_z1_wall': (128, 128), 'bk_z2_wall': (128, 128),
            'bk_z1_flr': (64, 64), 'bk_z2_flr': (64, 64),
            'bk_z1_ceil': (64, 64), 'bk_z2_ceil': (64, 64),
            'bk_z1_strp': (64, 16), 'bk_z2_strp': (64, 16),
        }
        with tempfile.TemporaryDirectory() as td:
            mp_sec, _, data_sec = _build_and_dump(ns_sec, td, 'flush_secret_door')
            faces_sec, brushes_sec, _ = texcheck.map_data(mp_sec)
        for face in faces_sec:
            face.period = periods.get(face.texture.lower())
        vis_sec = texcheck.source_visibility(faces_sec, brushes_sec)
        u_sec = [f for f in texcheck.alignment_checks(vis_sec) if f['code'] == 'wall-u-phase']
        self.assertEqual(data_sec['movers'][0]['tex'], 'bk_base')
        self.assertTrue(data_sec['movers'][0]['world_u'])
        self.assertEqual(u_sec, [], u_sec)


if __name__ == '__main__':
    unittest.main()
