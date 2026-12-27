"""Tests for Quake 2 .map writer mode (template/_core, _items, _out), sidecar override
preservation (qmap/q2tex.py), and Quake 2 checks in qmap/check.py.

Self-contained: requires no ericw-tools binaries, no external BSPs, and no network access.

Run from the repository root:
    python3 -m unittest tests/test_q2_writer_check.py -v
"""
import copy
import dataclasses
import importlib.util
import io
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
QMAP_DIR = REPO_ROOT / 'qmap'
TEMPLATE_DIR = REPO_ROOT / 'template'
for _p in (str(QMAP_DIR), str(REPO_ROOT / 'tests')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import check  # noqa: E402
import games  # noqa: E402
import q2tex  # noqa: E402
import texcheck  # noqa: E402

# Valve 220 brush face line: 3 plane pts + tex + [ u ] [ v ] rot sx sy [contents flags value]
VALVE220_FACE_RE = re.compile(
    r'^\(\s*[-\d.]+\s+[-\d.]+\s+[-\d.]+\s*\)\s*'
    r'\(\s*[-\d.]+\s+[-\d.]+\s+[-\d.]+\s*\)\s*'
    r'\(\s*[-\d.]+\s+[-\d.]+\s+[-\d.]+\s*\)\s*'
    r'(\S+)\s+'
    r'\[\s*([^\]]+)\]\s+\[\s*([^\]]+)\]\s+'
    r'([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)(.*)$'
)


def _parse_v220_entities(text):
    """Parse a Q2 Valve 220 .map into [(props_dict, [brush_faces])]; fail on any non-Valve-220 face."""
    entities = []
    depth = 0
    props = None
    brushes = None
    brush = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith('//'):
            continue
        if line == '{':
            depth += 1
            if depth == 1:
                props = {}
                brushes = []
            elif depth == 2:
                brush = []
        elif line == '}':
            if depth == 2:
                brushes.append(brush)
                brush = None
            elif depth == 1:
                entities.append((props, brushes))
                props = None
                brushes = None
            depth -= 1
        elif depth == 1:
            m = re.match(r'^"([^"]+)"\s+"([^"]*)"$', line)
            if m:
                props[m.group(1)] = m.group(2)
        elif depth == 2:
            m = VALVE220_FACE_RE.match(line)
            if not m:
                raise AssertionError(f'Non-Valve-220 brush face line: {line!r}')
            extra_raw = m.group(7).strip()
            extra_ints = tuple(int(x) for x in extra_raw.split()) if extra_raw else ()
            brush.append({
                'texture': m.group(1),
                'u_axis': [float(x) for x in m.group(2).split()],
                'v_axis': [float(x) for x in m.group(3).split()],
                'rot': float(m.group(4)),
                'sx': float(m.group(5)),
                'sy': float(m.group(6)),
                'extra': extra_ints,
            })
    if depth != 0:
        raise AssertionError(f'Unbalanced braces (depth={depth})')
    return entities


def _run_template(layout_src=None, items_src=None, *, game='q2', sym='none', work_dir=None):
    """Execute concatenated template files in an isolated namespace and return (map_text, json_dict)."""
    core_src = (TEMPLATE_DIR / '_core.py').read_text(encoding='utf-8')
    if sym != 'none':
        core_src = core_src.replace("SYM = 'none'", f"SYM = '{sym}'", 1)
    if layout_src is None:
        layout_src = (TEMPLATE_DIR / '_layout.py').read_text(encoding='utf-8')
    itemh_src = (TEMPLATE_DIR / '_itemh.py').read_text(encoding='utf-8')
    if items_src is None:
        items_src = (TEMPLATE_DIR / '_items.py').read_text(encoding='utf-8')
    out_src = (TEMPLATE_DIR / '_out.py').read_text(encoding='utf-8')

    ns = {'__name__': 'template_q2_test'}
    if game is not None:
        ns['GAME'] = game
    src = '\n'.join([core_src, layout_src, itemh_src, items_src, out_src])
    exec(compile(src, '<template_q2_test>', 'exec'), ns)

    def _emit(out_dir):
        mp = pathlib.Path(out_dir) / f"{ns['NAME']}.map"
        jp = pathlib.Path(out_dir) / f"{ns['NAME']}.json"
        ns['write_map'](str(mp))
        ns['dump'](str(jp))
        return mp.read_text(encoding='utf-8'), json.loads(jp.read_text(encoding='utf-8'))

    if work_dir is not None:
        return _emit(work_dir)
    with tempfile.TemporaryDirectory() as td:
        return _emit(td)


def _mini_q2_grid(x0=-256, y0=-256, x1=256, y1=256, z0=0, z1=256, **extra):
    """Build a minimal valid Q2 generator JSON dict with a single carved room."""
    c = 16
    xmin, xmax = x0 - 64, x1 + 64
    ymin, ymax = y0 - 64, y1 + 64
    bot, top = -128, 384
    nx, ny = (xmax - xmin) // c, (ymax - ymin) // c
    cols = [[[[bot, top, None]] for _ in range(ny)] for _ in range(nx)]
    theme = [[None] * ny for _ in range(nx)]
    for i in range((x0 - xmin) // c, (x1 - xmin) // c):
        for j in range((y0 - ymin) // c, (y1 - ymin) // c):
            cols[i][j] = [[bot, z0, None], [z1, top, None]]
            theme[i][j] = 'room'
    d = {
        'game': 'q2',
        'C': c,
        'XMIN': xmin,
        'YMIN': ymin,
        'NX': nx,
        'NY': ny,
        'BOT': bot,
        'TOP': top,
        'cols': cols,
        'theme': theme,
        'feet': [],
        'stairs': [],
        'spawns': [(-128, 0, z0, 0, 's1'), (128, 0, z0, 180, 's2')],
        'player_starts': [(-128, 0, z0, 0)],
        'team_spawns': [],
        'perches': [],
        'items': [],
        'lights': [],
        'labels': [],
        'teleports': [],
        'liquids': [],
        'decals': [],
        'ramps': [],
        'prisms': [],
        'movers': [],
        'tele_fixtures': [],
        'pushes': [],
    }
    d.update(extra)
    return d


class TestQ2SidecarOverrideHelper(unittest.TestCase):
    def test_face_override_ints_preserves_disk_sidecar_and_omits_native_mist(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            texdir = root / 'textures' / 'bktex'
            texdir.mkdir(parents=True)
            # Custom dual-use emissive sidecar (SOLID + LIGHT 375)
            (texdir / 'bk_wlamp.wal_json').write_text(
                json.dumps({'contents': 'SOLID', 'flags': ['LIGHT'], 'value': 375}),
                encoding='utf-8',
            )
            # Native MIST + WARP sidecar -> no trailing ints needed
            (texdir / 'bk_tele.wal_json').write_text(
                json.dumps({'contents': 'MIST', 'flags': ['WARP'], 'value': 0}),
                encoding='utf-8',
            )
            # Ordinary solid trim sidecar
            (texdir / 'bk_trim.wal_json').write_text(
                json.dumps({'contents': 'SOLID', 'flags': [], 'value': 0}),
                encoding='utf-8',
            )
            self.assertEqual(
                q2tex.face_override_ints('bktex/bk_wlamp', search_paths=(root,)),
                (q2tex.CONTENTS_MIST_DETAIL, q2tex.SURF_BITS['LIGHT'], 375),
            )
            self.assertIsNone(q2tex.face_override_ints('bktex/bk_tele', search_paths=(root,)))
            self.assertEqual(
                q2tex.face_override_ints('bktex/bk_trim', search_paths=(root,)),
                (q2tex.CONTENTS_MIST_DETAIL, 0, 0),
            )

    def test_face_override_ints_blockout_fallback_without_disk_sidecars(self):
        self.assertEqual(
            q2tex.face_override_ints('bktex/bk_wlamp'),
            (q2tex.CONTENTS_MIST_DETAIL, q2tex.SURF_BITS['LIGHT'], 200),
        )
        self.assertEqual(
            q2tex.face_override_ints('bktex/bk_light'),
            (q2tex.CONTENTS_MIST_DETAIL, q2tex.SURF_BITS['LIGHT'], 300),
        )
        self.assertEqual(
            q2tex.face_override_ints('bktex/bk_z0_strp'),
            (q2tex.CONTENTS_MIST_DETAIL, q2tex.SURF_BITS['LIGHT'], 100),
        )
        self.assertIsNone(q2tex.face_override_ints('bktex/bk_tele'))
        self.assertIsNone(q2tex.face_override_ints('bktex/bk_mist'))
        self.assertEqual(
            q2tex.face_override_ints('bktex/bk_trim'),
            (q2tex.CONTENTS_MIST_DETAIL, 0, 0),
        )


class TestQ2MapWriter(unittest.TestCase):
    def test_template_demo_q2_format_entities_and_sidecar_preservation(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            # Put a custom bk_wlamp sidecar on disk to prove write_map reads on-disk .wal_json
            texdir = root / 'textures' / 'bktex'
            texdir.mkdir(parents=True)
            (texdir / 'bk_wlamp.wal_json').write_text(
                json.dumps({'contents': 'SOLID', 'flags': ['LIGHT'], 'value': 240}),
                encoding='utf-8',
            )
            (texdir / 'bk_light.wal_json').write_text(
                json.dumps({'contents': 'SOLID', 'flags': ['LIGHT'], 'value': 300}),
                encoding='utf-8',
            )
            (texdir / 'bk_tele.wal_json').write_text(
                json.dumps({'contents': 'MIST', 'flags': ['WARP'], 'value': 0}),
                encoding='utf-8',
            )
            map_text, data = _run_template(game='q2', work_dir=root)

        entities = _parse_v220_entities(map_text)
        world_props, world_brushes = entities[0]

        # worldspawn: Q2 keys only (no wad, worldtype, sounds, syntax)
        self.assertEqual(world_props.get('classname'), 'worldspawn')
        self.assertEqual(world_props.get('sky'), 'unit1_')
        self.assertIn('message', world_props)
        for forbidden in ('wad', 'worldtype', 'sounds', 'syntax'):
            self.assertNotIn(forbidden, world_props)

        # No Q1-only entities emitted in Q2 mode
        classnames = [p.get('classname') for p, _ in entities]
        for forbidden_cls in (
            'func_illusionary',
            'func_detail_illusionary',
            'trigger_teleport',
            'info_teleport_destination',
            'info_intermission',
        ):
            self.assertNotIn(forbidden_cls, classnames)

        # Required Q2 entities present
        self.assertIn('info_player_start', classnames)
        self.assertIn('info_player_deathmatch', classnames)
        self.assertIn('info_player_intermission', classnames)
        self.assertIn('misc_teleporter', classnames)
        self.assertIn('misc_teleporter_dest', classnames)
        self.assertIn('func_plat', classnames)
        self.assertIn('func_door', classnames)

        # info_player_intermission uses angles, not mangle
        inter = [p for p, _ in entities if p.get('classname') == 'info_player_intermission'][0]
        self.assertIn('angles', inter)
        self.assertNotIn('mangle', inter)

        # func_group _minlight is scaled into Q2's 0..1 range
        fgroups = [p for p, _ in entities if p.get('classname') == 'func_group']
        self.assertTrue(fgroups)
        ml = float(fgroups[0]['_minlight'])
        self.assertGreater(ml, 0.0)
        self.assertLessEqual(ml, 1.0)

        # Every texture in the entire .map is valid textures/-relative Q2 name (no '*', no bare names)
        ordinary_face_count = 0
        mist_brush_count = 0
        clip_brush_count = 0
        wlamp_override_seen = False
        pendant_light_override_seen = False
        tele_curtain_seen = False
        playerclip_detail = q2tex.CONTENTS_BITS['PLAYERCLIP'] | q2tex.CONTENTS_BITS['DETAIL']
        for props, brushes in entities:
            for brush in brushes:
                override_contents = set()
                for face in brush:
                    tex = face['texture']
                    self.assertIn('/', tex, f'Bare Q1 texture name in Q2 .map: {tex!r}')
                    self.assertFalse(tex.startswith('*'), f'Q1 "*" texture in Q2 .map: {tex!r}')
                    q2tex.validate_map_tex_name(tex)
                    if face['extra']:
                        self.assertEqual(len(face['extra']), 3, f'Expected 3 Q2 trailing ints: {face}')
                        c_val, f_val, v_val = face['extra']
                        override_contents.add(c_val)
                        if tex == 'bktex/bk_wlamp':
                            self.assertEqual((c_val, f_val, v_val), (q2tex.CONTENTS_MIST_DETAIL, 1, 240))
                            wlamp_override_seen = True
                        if tex == 'bktex/bk_light':
                            self.assertEqual((c_val, f_val, v_val), (q2tex.CONTENTS_MIST_DETAIL, 1, 300))
                            pendant_light_override_seen = True
                        if tex == 'bktex/bk_clip':
                            self.assertEqual((c_val, f_val, v_val), (playerclip_detail, q2tex.SURF_BITS['NODRAW'], 0))
                    else:
                        ordinary_face_count += 1
                        if tex == 'bktex/bk_tele':
                            tele_curtain_seen = True
                # Never mix ordinary (no override), MIST, and PLAYERCLIP faces on one brush
                if override_contents:
                    self.assertIn(override_contents, ({q2tex.CONTENTS_MIST_DETAIL}, {playerclip_detail}))
                    self.assertTrue(all(f['extra'] for f in brush), 'Mixed solid and override faces on one brush')
                    if override_contents == {q2tex.CONTENTS_MIST_DETAIL}:
                        mist_brush_count += 1
                    else:
                        clip_brush_count += 1

        self.assertGreater(ordinary_face_count, 1000)
        self.assertGreater(mist_brush_count, 20)
        self.assertEqual(clip_brush_count, 5)
        self.assertTrue(wlamp_override_seen, 'Expected MIST|DETAIL wall lamp preserving on-disk bk_wlamp LIGHT/240')
        self.assertTrue(pendant_light_override_seen, 'Expected MIST|DETAIL pendant lamp preserving bk_light LIGHT/300')
        self.assertTrue(
            tele_curtain_seen,
            'Expected flush back-wall bktex/bk_tele backdrop inheriting native MIST+WARP from .wal_json',
        )

        # Teleporter wiring: every misc_teleporter targets a matching misc_teleporter_dest
        # (demo has 1 two-way tele_pair + 1 one-way tele_gate = 3 misc_teleporters)
        teles = [p for p, _ in entities if p.get('classname') == 'misc_teleporter']
        dests = {p['targetname']: p for p, _ in entities if p.get('classname') == 'misc_teleporter_dest'}
        self.assertEqual(len(teles), 3)
        for tp in teles:
            self.assertIn(tp['target'], dests)

        # JSON carries game='q2', player_starts, and Q2 items, and passes check.py cleanly
        self.assertEqual(data.get('game'), 'q2')
        self.assertTrue(data.get('player_starts'))
        res = check.check_map(data, quiet=True)
        self.assertEqual(res['game'], 'q2')
        self.assertEqual(res['problems'], [])
        self.assertEqual(res['item_problems'], [])
        self.assertEqual(res['traps'], [])
        self.assertEqual(res['mechanics'], [])

    def test_q2_jumppad_button_door_ribs_liquids_and_team_spawns(self):
        layout = """
NAME = 'q2feat'
WALL_GRAMMAR = 'ribbed'
carve((-384, -384, 384, 384), 0, 288, 'main', sym=False)
oculus((-64, -64, 64, 64), 288, sym=False)
carve((-384, -384, -256, -256), -64, 0, 'main', sym=False)
liquid((-384, -384, -256, -256), -64, -16, 'water_bk', sym=False)
fill((192, 192, 384, 384), BOT, 128, None, sym=False)
jumppad((64, 256, 128, 320), 0, 288, 288, 128, sym=False)
carve((384, -64, 512, 64), 0, 128, 'main', door=True, sym=False)
carve((512, -128, 768, 128), 0, 192, 'side', sym=False)
door((432, -64, 448, 64), 0, 128, button=dict(rect=(376, 80, 384, 112), z0=40, z1=72, angle=0), sym=False)
spawn(-128, 128, 0, 0, 's1', sym=False)
team_spawn(-128, -128, 0, 90, team=2, sym=False)
"""
        items_src = (
            "item('weapon_rocketlauncher', 0, 0, 0, sym=False)\n"
            "item('weapon_railgun', 288, 288, 128, sym=False)\n"
            "item('item_health_mega', 640, 0, 0, sym=False)\n"
        )
        map_text, data = _run_template(layout, items_src, game='q2')
        entities = _parse_v220_entities(map_text)
        by_cls = {}
        for p, b in entities:
            by_cls.setdefault(p.get('classname'), []).append((p, b))

        # trigger_push has full "pitch yaw 0" angles and speed (launch / 10)
        self.assertEqual(len(by_cls.get('trigger_push', [])), 1)
        push_props, push_brushes = by_cls['trigger_push'][0]
        ang_parts = [float(x) for x in push_props['angles'].split()]
        self.assertEqual(len(ang_parts), 3)
        self.assertLess(ang_parts[0], 0.0)
        self.assertEqual(ang_parts[2], 0.0)
        self.assertGreater(float(push_props['speed']), 0.0)
        self.assertEqual(len(push_brushes), 1)
        self.assertTrue(all(f['extra'] == () for f in push_brushes[0]))

        # func_door + func_button: no Q1 DOOR_DONT_LINK=4 (which is DOOR_CRUSHER in Q2)
        door_props, _ = by_cls['func_door'][0]
        self.assertNotEqual(door_props.get('spawnflags'), '4')
        btn_props, btn_brushes = by_cls['func_button'][0]
        self.assertEqual(btn_props['target'], door_props['targetname'])
        # Button uses solid bk_wlamp on front activation face and EDGE_TEX (bk_trim) on housing sides/back (no MIST!)
        self.assertTrue(all(f['extra'] == () for f in btn_brushes[0]))
        btn_texs = [f['texture'] for f in btn_brushes[0]]
        self.assertEqual(btn_texs.count('bktex/bk_wlamp'), 1, btn_texs)
        self.assertEqual(btn_texs.count('bktex/bk_trim'), 5, btn_texs)

        # Q2 team_spawn emits info_player_team2 only (never KTX info_player_team2_deathmatch)
        self.assertIn('info_player_team2', by_cls)
        self.assertNotIn('info_player_team2_deathmatch', by_cls)

        # Centered Q2 items: no CORNER shift, origin z = floor + 16
        rl_props, _ = by_cls['weapon_rocketlauncher'][0]
        rg_props, _ = by_cls['weapon_railgun'][0]
        mh_props, _ = by_cls['item_health_mega'][0]
        self.assertEqual(rl_props['origin'], '0 0 16')
        self.assertEqual(rg_props['origin'], '288 288 144')
        self.assertEqual(mh_props['origin'], '640 0 16')

        # check.py runs cleanly on JSON (including water, jumppad, team_spawn, Q2 items)
        res = check.check_map(data, quiet=True)
        self.assertEqual(res['problems'], [])
        self.assertEqual(res['item_problems'], [])
        self.assertEqual(res['traps'], [])

    def test_q2_template_demo_across_all_sym_modes(self):
        for sym in ('none', 'rotate', 'mirror'):
            map_text, data = _run_template(game='q2', sym=sym)
            entities = _parse_v220_entities(map_text)
            classnames = {p.get('classname') for p, _ in entities}
            self.assertNotIn('func_illusionary', classnames)
            self.assertNotIn('func_detail_illusionary', classnames)
            self.assertIn('info_player_start', classnames)
            self.assertIn('misc_teleporter', classnames)
            res = check.check_map(data, quiet=True)
            self.assertEqual(res['problems'], [], f'SYM={sym} problems: {res["problems"]}')
            self.assertEqual(res['item_problems'], [], f'SYM={sym} item_problems: {res["item_problems"]}')
            self.assertEqual(res['traps'], [], f'SYM={sym} traps: {res["traps"]}')

    def test_q1_template_output_unchanged(self):
        map_text, data = _run_template(game='q1')
        self.assertIn('"wad" "mymap_b1.wad"', map_text)
        self.assertIn('"classname" "func_detail_illusionary"', map_text)
        self.assertIn('"classname" "trigger_teleport"', map_text)
        self.assertIn('"classname" "info_intermission"', map_text)
        self.assertNotIn('game', data)
        self.assertNotIn('player_starts', data)


class TestCheckPyQ2(unittest.TestCase):
    def test_q2_items_labels_and_rejections(self):
        d = _mini_q2_grid(
            items=[
                ('weapon_rocketlauncher', 0, 128, 0, 0, 'RL'),
                ('weapon_railgun', 0, -128, 0, 0, 'RG'),
                ('item_armor_body', -128, 128, 0, 0, 'BA'),
                ('item_armor_combat', 128, 128, 0, 0, 'CA'),
                ('item_health_mega', 128, -128, 0, 0, 'MH'),
            ],
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            res = check.check_map(d)
        out = buf.getvalue()
        self.assertEqual(res['game'], 'q2')
        self.assertEqual(res['problems'], [])
        self.assertEqual(res['item_problems'], [])
        # Walk-distance header includes BA, CA, MH, RG, RL and no LG
        header_line = next(line for line in out.splitlines() if 'spawn' in line and 'RL' in line)
        for label in ('BA', 'CA', 'MH', 'RG', 'RL'):
            self.assertIn(label, header_line)
        self.assertNotIn('LG', header_line)

        # Reject Q1-only items, weapon_blaster, and non-zero spawnflags in Q2 mode
        d_bad = _mini_q2_grid(
            items=[
                ('weapon_lightning', 0, 128, 0, 0, 'LG'),
                ('weapon_blaster', 0, -128, 0, 0, 'BL'),
                ('item_health', -128, 128, 0, 2, 'MH'),
            ],
        )
        res_bad = check.check_map(d_bad, quiet=True)
        joined = '\n'.join(res_bad['item_problems'])
        self.assertIn('unknown Q2 item classname', joined)
        self.assertIn('weapon_blaster', joined)
        self.assertIn('zeroes spawnflags', joined)

    def test_q2_spawns_player_start_and_team_spawns(self):
        # Missing info_player_start (empty player_starts) is flagged
        d_no_start = _mini_q2_grid(player_starts=[])
        res = check.check_map(d_no_start, quiet=True)
        self.assertTrue(any('info_player_start' in p for p in res['problems']))

        # Blocked info_player_start is flagged
        d_bad_start = _mini_q2_grid(player_starts=[(0, 0, 320, 0)])
        res2 = check.check_map(d_bad_start, quiet=True)
        self.assertTrue(any('info_player_start' in p and 'clearance' in p for p in res2['problems']))

        # Valid team spawn passes; blocked team spawn is flagged
        d_team_ok = _mini_q2_grid(team_spawns=[(0, 128, 0, 270, 1)])
        self.assertEqual(check.check_map(d_team_ok, quiet=True)['problems'], [])
        d_team_bad = _mini_q2_grid(team_spawns=[(0, 128, 320, 270, 1)])
        res3 = check.check_map(d_team_bad, quiet=True)
        self.assertTrue(any('info_player_team1' in p for p in res3['problems']))

    def test_q2_misc_teleporter_reachability_traps_and_exit_rules(self):
        # Two disconnected rooms connected one-way by a Q2 misc_teleporter -> trap in room B
        c = 16
        xmin, xmax, ymin, ymax, bot, top = -512, 512, -256, 256, -128, 384
        nx, ny = (xmax - xmin) // c, (ymax - ymin) // c
        cols = [[[[bot, top, None]] for _ in range(ny)] for _ in range(nx)]
        theme = [[None] * ny for _ in range(nx)]

        def carve_box(x0, y0, x1, y1):
            for i in range((x0 - xmin) // c, (x1 - xmin) // c):
                for j in range((y0 - ymin) // c, (y1 - ymin) // c):
                    cols[i][j] = [[bot, 0, None], [256, top, None]]
                    theme[i][j] = 'room'

        carve_box(-384, -128, -128, 128)  # Room A
        carve_box(128, -128, 384, 128)    # Room B

        base = {
            'game': 'q2',
            'C': c, 'XMIN': xmin, 'YMIN': ymin, 'NX': nx, 'NY': ny, 'BOT': bot, 'TOP': top,
            'cols': cols, 'theme': theme, 'feet': [], 'stairs': [],
            'spawns': [(-256, 0, 0, 0, 'sA'), (256, 0, 0, 180, 'sB')],
            'player_starts': [(-256, 0, 0, 0)],
            'team_spawns': [], 'perches': [], 'items': [], 'lights': [], 'labels': [],
            'teleports': [], 'liquids': [], 'decals': [], 'ramps': [], 'prisms': [],
            'movers': [], 'tele_fixtures': [], 'pushes': [],
        }
        # One-way misc_teleporter A -> B: sB cannot return to sA, Room B is a trap
        d_oneway = dict(base, misc_teleporters=[(-192, 0, 0, 192, 0, 0, 0)])
        res1 = check.check_map(d_oneway, quiet=True)
        self.assertTrue(any('sB' in p and 'sA' in p for p in res1['problems']))
        self.assertTrue(res1['traps'], 'Expected one-way Q2 misc_teleporter destination room to be flagged as a trap')

        # Two-way misc_teleporters A <-> B: fully connected, zero traps
        # Notice exit at (320, 0, 0) faces +x (only 64u from east wall x=384) -- valid in Q2 (no 300 u/s kick!)
        d_twoway = dict(base, misc_teleporters=[
            (-192, 0, 0, 320, 0, 0, 0),
            (192, 0, 0, -320, 0, 0, 180),
        ])
        res2 = check.check_map(d_twoway, quiet=True)
        self.assertEqual(res2['problems'], [])
        self.assertEqual(res2['traps'], [])
        self.assertEqual(res2['mechanics'], [])

    def test_q2_liquids_classified_without_star_prefix(self):
        self.assertEqual(check.liquid_kind('bktex/water_bk', game='q2'), 'water')
        self.assertEqual(check.liquid_kind('bktex/lava_bk', game='q2'), 'lava')
        self.assertEqual(check.liquid_kind('bktex/slime_bk', game='q2'), 'slime')
        # Q1 default unchanged
        self.assertIsNone(check.liquid_kind('bktex/water_bk'))
        self.assertEqual(check.liquid_kind('*lava_bk'), 'lava')

        d = _mini_q2_grid(liquids=[((160, 160, 224, 224), 0, 32, 'bktex/lava_bk')])
        res = check.check_map(d, quiet=True)
        self.assertEqual(res['problems'], [])
        # Lava cells are excluded from walkable nodes
        ci, cj = (160 - d['XMIN']) // d['C'], (160 - d['YMIN']) // d['C']
        self.assertNotIn((ci, cj, 0), res['env']['nodes'])

    def test_check_py_auto_detects_q2_from_items_and_cli_game_flag(self):
        d = _mini_q2_grid(items=[('weapon_railgun', 0, 128, 0, 0, 'RG')])
        del d['game']
        del d['player_starts']
        res = check.check_map(d, quiet=True)
        self.assertEqual(res['game'], 'q2')
        self.assertEqual(res['item_problems'], [])

        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / 'q2.json'
            jp.write_text(json.dumps(d), encoding='utf-8')
            buf = io.StringIO()
            with redirect_stdout(buf):
                res_cli = check.main([str(jp), '--game', 'q2'])
            self.assertEqual(res_cli['game'], 'q2')
            self.assertEqual(res_cli['problems'], [])

    def test_q2_spawns_and_teleporter_exits_require_66u_headroom(self):
        # 64u room: walkable (56u) in Q2, but Q2 places players +10u above floor at spawns
        # and misc_teleporter_dest (56 + 10 = 66u), so player starts stuck in ceiling.
        d64 = _mini_q2_grid(
            z0=0, z1=64,
            team_spawns=[(0, 128, 0, 270, 1)],
            teleports=[((-192, -192, -128, -128), 0, 128, -128, 0, 180)],
            misc_teleporters=[(-160, 128, 0, 160, 128, 0, 180)],
        )
        res64 = check.check_map(d64, quiet=True)
        self.assertTrue(any('info_player_start #0' in p and '66u' in p for p in res64['problems']), res64['problems'])
        self.assertTrue(any('spawn s1' in p and '66u' in p for p in res64['problems']), res64['problems'])
        self.assertTrue(any('spawn s2' in p and '66u' in p for p in res64['problems']), res64['problems'])
        self.assertTrue(any('info_player_team1' in p and '66u' in p for p in res64['problems']), res64['problems'])
        self.assertTrue(any('teleporter #0' in m and '66-unit' in m for m in res64['mechanics']), res64['mechanics'])
        self.assertTrue(any('misc_teleporter #0' in m and '66-unit' in m for m in res64['mechanics']), res64['mechanics'])

        # 66u (and 80u) room passes all five cleanly in Q2
        for ceil_z in (66, 80):
            d_ok = _mini_q2_grid(
                z0=0, z1=ceil_z,
                team_spawns=[(0, 128, 0, 270, 1)],
                teleports=[((-192, -192, -128, -128), 0, 128, -128, 0, 180)],
                misc_teleporters=[(-160, 128, 0, 160, 128, 0, 180)],
            )
            res_ok = check.check_map(d_ok, quiet=True)
            self.assertEqual(res_ok['problems'], [], f'ceil_z={ceil_z}: {res_ok["problems"]}')
            self.assertEqual(res_ok['mechanics'], [], f'ceil_z={ceil_z}: {res_ok["mechanics"]}')

        # Q1 still only requires 56u clearance at spawns and teleporter exits
        d_q1 = _mini_q2_grid(
            z0=0, z1=64,
            teleports=[((-192, -192, -128, -128), 0, 0, -128, 0, 180)],
        )
        del d_q1['game']
        del d_q1['player_starts']
        res_q1 = check.check_map(d_q1, quiet=True, game='q1')
        self.assertEqual(res_q1['problems'], [])
        self.assertEqual(res_q1['mechanics'], [])

    def test_q2_liquids_use_wal_json_contents_and_warn_on_non_liquid(self):
        # Unit checks: contents overrides name; unknown name without contents is None
        self.assertEqual(check.liquid_kind('bktex/magma', game='q2', contents='LAVA'), 'lava')
        self.assertEqual(check.liquid_kind('bktex/acid', game='q2', contents=['SLIME', 'CURRENT_90']), 'slime')
        self.assertEqual(check.liquid_kind('bktex/pool', game='q2', contents='WATER'), 'water')
        self.assertIsNone(check.liquid_kind('bktex/bk_base', game='q2', contents='SOLID'))
        self.assertIsNone(check.liquid_kind('bktex/bk_base', game='q2'))

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            texdir = root / 'textures' / 'bktex'
            texdir.mkdir(parents=True)
            (texdir / 'magma.wal_json').write_text(
                json.dumps({'contents': 'LAVA', 'flags': ['WARP', 'LIGHT'], 'value': 150}),
                encoding='utf-8',
            )
            (texdir / 'acid.wal_json').write_text(
                json.dumps({'contents': ['SLIME', 'CURRENT_90'], 'flags': ['WARP'], 'value': 80}),
                encoding='utf-8',
            )
            (texdir / 'bk_base.wal_json').write_text(
                json.dumps({'contents': 'SOLID', 'flags': [], 'value': 0}),
                encoding='utf-8',
            )
            self.assertEqual(q2tex.texture_contents('bktex/magma', search_paths=(root,)), 'LAVA')
            self.assertEqual(
                q2tex.texture_contents('bktex/acid', search_paths=(root,)),
                ['SLIME', 'CURRENT_90'],
            )
            self.assertEqual(q2tex.texture_contents('bktex/bk_base', search_paths=(root,)), 'SOLID')
            self.assertEqual(q2tex.texture_contents('bktex/lava_bk', search_paths=(root,)), 'LAVA')
            self.assertEqual(q2tex.texture_contents('bktex/unknown_wall', search_paths=(root,)), 'SOLID')

            # End-to-end dump() -> check.py:
            # 1) Custom lava texture named 'magma' excludes floor and flags railgun sitting in it
            layout_magma = """
NAME = 'q2magma'
XMIN, XMAX = -384, 384
YMIN, YMAX = -384, 384
NX, NY = (XMAX - XMIN) // C, (YMAX - YMIN) // C
cols = [[[[BOT, TOP, None]] for _ in range(NY)] for _ in range(NX)]
theme = [[None] * NY for _ in range(NX)]
carve((-256, -256, 256, 256), 0, 256, 'room', sym=False)
liquid((96, 96, 224, 224), 0, 32, 'magma', sym=False)
liquid((-224, 96, -96, 224), 0, 32, 'acid', sym=False)
spawn(-128, -128, 0, 0, 's1', sym=False)
spawn(128, -128, 0, 180, 's2', sym=False)
"""
            items_magma = "item('weapon_railgun', 160, 160, 0, sym=False)\n"
            _, json_magma = _run_template(
                layout_src=layout_magma,
                items_src=items_magma,
                game='q2',
                work_dir=root,
            )
            self.assertEqual(json_magma['liquid_contents'].get('bktex/magma'), 'LAVA')
            self.assertEqual(json_magma['liquid_contents'].get('bktex/acid'), ['SLIME', 'CURRENT_90'])
            res_magma = check.check_map(json_magma, quiet=True)
            self.assertEqual(res_magma['problems'], [])
            self.assertTrue(
                any('RG' in p and 'no floor/clearance' in p for p in res_magma['item_problems']),
                f'Expected RG inside magma lava to be flagged: {res_magma["item_problems"]}',
            )
            # Both magma (LAVA) and acid (SLIME) cells excluded from walkable nodes
            ci_a = (-160 - json_magma['XMIN']) // json_magma['C']
            cj_a = (160 - json_magma['YMIN']) // json_magma['C']
            self.assertNotIn((ci_a, cj_a, 0), res_magma['env']['nodes'])

            # 2) Solid texture 'bk_base' passed to liquid() warns instead of being treated as water
            layout_solid = """
NAME = 'q2solidliq'
XMIN, XMAX = -384, 384
YMIN, YMAX = -384, 384
NX, NY = (XMAX - XMIN) // C, (YMAX - YMIN) // C
cols = [[[[BOT, TOP, None]] for _ in range(NY)] for _ in range(NX)]
theme = [[None] * NY for _ in range(NX)]
carve((-256, -256, 256, 256), 0, 256, 'room', sym=False)
liquid((96, 96, 224, 224), 0, 32, 'bk_base', sym=False)
spawn(-128, -128, 0, 0, 's1', sym=False)
spawn(128, -128, 0, 180, 's2', sym=False)
"""
            _, json_solid = _run_template(
                layout_src=layout_solid,
                items_src='',
                game='q2',
                work_dir=root,
            )
            self.assertEqual(json_solid['liquid_contents'].get('bktex/bk_base'), 'SOLID')
            res_solid = check.check_map(json_solid, quiet=True)
            self.assertTrue(
                any('bktex/bk_base' in p and 'SOLID' in p for p in res_solid['problems']),
                f'Expected warning for non-liquid bk_base: {res_solid["problems"]}',
            )
            self.assertEqual(res_solid['env']['water_nodes'], {})

    def test_plan_py_draws_q2_lava_and_slime_distinct_from_water(self):
        try:
            import matplotlib  # noqa: F401
            from PIL import Image
            import numpy as np
        except ImportError:
            self.skipTest('matplotlib/PIL/numpy required for plan.py PNG test')
        import subprocess
        # Three distinct basins: lava (via Q2 name), custom magma (via liquid_contents), slime, and water
        d = _mini_q2_grid(
            liquids=[
                ((-224, -224, -96, -96), 0, 32, 'bktex/lava_bk'),
                ((96, -224, 224, -96), 0, 32, 'bktex/magma'),
                ((-224, 96, -96, 224), 0, 32, 'bktex/slime_bk'),
                ((96, 96, 224, 224), 0, 32, 'bktex/water_bk'),
            ],
            liquid_contents={
                'bktex/magma': 'LAVA',
                'bktex/water_bk': 'WATER',
            },
        )
        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / 'q2plan.json'
            out_png = pathlib.Path(td) / 'q2plan.png'
            jp.write_text(json.dumps(d), encoding='utf-8')
            proc = subprocess.run(
                [sys.executable, str(TEMPLATE_DIR / 'plan.py'), str(jp), str(out_png), 'Q2 liquids'],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, msg=f'stdout={proc.stdout!r}\nstderr={proc.stderr!r}')
            arr = np.asarray(Image.open(out_png).convert('RGB'))
            # Lava (#d94f1e -> red-dominant) must appear in both left half (bktex/lava_bk leaf fallback)
            # and right half (bktex/magma via liquid_contents); slime (#58a832) and water (#2f8fc0) too.
            r, g, b = arr[:, :, 0].astype(int), arr[:, :, 1].astype(int), arr[:, :, 2].astype(int)
            lava_mask = (r > 160) & (r - b > 80) & (r - g > 50)
            mid_x = arr.shape[1] // 2
            lava_left = int(np.sum(lava_mask[:, :mid_x]))
            lava_right = int(np.sum(lava_mask[:, mid_x:]))
            slime_px = int(np.sum((g > 130) & (g - r > 30) & (g - b > 30)))
            water_px = int(np.sum((b > 150) & (b - r > 60)))
            self.assertGreater(lava_left, 500, f'Expected bktex/lava_bk pixels on left half, got {lava_left}')
            self.assertGreater(lava_right, 500, f'Expected bktex/magma pixels on right half, got {lava_right}')
            self.assertGreater(slime_px, 500, f'Expected Q2 slime pixels on plan, got {slime_px}')
            self.assertGreater(water_px, 500, f'Expected Q2 water pixels on plan, got {water_px}')

    def test_q2_numeric_wal_json_contents_in_fallback_and_plan_py(self):
        """Standalone _out.py fallback (without qmap/q2tex.py) and plan.py handle numeric .wal_json contents."""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            tex_dir = root / 'textures' / 'bktex'
            tex_dir.mkdir(parents=True)
            (tex_dir / 'magma_int.wal_json').write_text(
                json.dumps({'contents': 8, 'flags': ['WARP', 'LIGHT'], 'value': 150}),
                encoding='utf-8',
            )
            (tex_dir / 'lava_detail_int.wal_json').write_text(
                json.dumps({'contents': 8 | (1 << 27)}),
                encoding='utf-8',
            )
            (tex_dir / 'zero_int.wal_json').write_text(
                json.dumps({'contents': 0}),
                encoding='utf-8',
            )
            (tex_dir / 'mist_int.wal_json').write_text(
                json.dumps({'contents': 64}),
                encoding='utf-8',
            )
            (tex_dir / 'lamp_int.wal_json').write_text(
                json.dumps({'contents': 1, 'flags': 1, 'value': 250}),
                encoding='utf-8',
            )

            core_src = (TEMPLATE_DIR / '_core.py').read_text(encoding='utf-8')
            layout_src = """
carve((-256, -256, 256, 256), 0, 256, 'mid', sym=False)
liquid((-224, -224, -96, -96), 0, 32, 'magma_int', sym=False)
liquid((96, -224, 224, -96), 0, 32, 'lava_detail_int', sym=False)
spawn(-128, 128, 0, 0, 's1', sym=False)
spawn(128, 128, 0, 180, 's2', sym=False)
"""
            itemh_src = (TEMPLATE_DIR / '_itemh.py').read_text(encoding='utf-8')
            out_src = (TEMPLATE_DIR / '_out.py').read_text(encoding='utf-8')
            ns = {'__name__': 'template_q2_fallback_test', 'GAME': 'q2'}
            exec(compile('\n'.join([core_src, layout_src, itemh_src, '', out_src]), '<fallback_test>', 'exec'), ns)
            # Simulate running template standalone without qmap/ beside it
            ns['_load_q2tex'] = lambda: None
            mp = root / f"{ns['NAME']}.map"
            jp = root / f"{ns['NAME']}.json"
            ns['write_map'](str(mp))
            ns['dump'](str(jp))
            jd = json.loads(jp.read_text(encoding='utf-8'))

            self.assertEqual(jd['liquid_contents'].get('bktex/magma_int'), 'LAVA')
            self.assertEqual(jd['liquid_contents'].get('bktex/lava_detail_int'), ['LAVA', 'DETAIL'])
            self.assertEqual(ns['_q2_tex_contents']('bktex/zero_int'), 'SOLID')
            self.assertEqual(ns['_q2_mist_override_suffix']('bktex/mist_int', mist=True), '')
            self.assertEqual(
                ns['_q2_mist_override_suffix']('bktex/lamp_int', mist=True),
                f' {(1 << 6) | (1 << 27)} 1 250',
            )

            try:
                import matplotlib  # noqa: F401
                from PIL import Image
                import numpy as np
            except ImportError:
                return
            import subprocess
            # Also verify plan.py directly accepts numeric bitmask contents without crashing
            d_num = _mini_q2_grid(
                liquids=[
                    ((-224, -224, -96, -96), 0, 32, 'bktex/magma_int'),
                    ((-224, 96, -96, 224), 0, 32, 'bktex/ooze_int'),
                    ((96, 96, 224, 224), 0, 32, 'bktex/pool_int'),
                ],
                liquid_contents={
                    'bktex/magma_int': 8,
                    'bktex/ooze_int': 16,
                    'bktex/pool_int': 32,
                },
            )
            jp_num = root / 'q2plan_num.json'
            out_png = root / 'q2plan_num.png'
            jp_num.write_text(json.dumps(d_num), encoding='utf-8')
            proc = subprocess.run(
                [sys.executable, str(TEMPLATE_DIR / 'plan.py'), str(jp_num), str(out_png), 'Numeric Q2 liquids'],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, msg=f'stdout={proc.stdout!r}\nstderr={proc.stderr!r}')
            arr = np.asarray(Image.open(out_png).convert('RGB'))
            r, g, b = arr[:, :, 0].astype(int), arr[:, :, 1].astype(int), arr[:, :, 2].astype(int)
            self.assertGreater(int(np.sum((r > 160) & (r - b > 80) & (r - g > 50))), 500)
            self.assertGreater(int(np.sum((g > 130) & (g - r > 30) & (g - b > 30))), 500)
            self.assertGreater(int(np.sum((b > 150) & (b - r > 60))), 500)

    def test_q2_numeric_elements_in_wal_json_lists(self):
        """Numbers inside .wal_json contents/flags lists work in q2tex, _out.py fallback, check.py, and plan.py."""
        self.assertEqual(q2tex.contents_mask([8]), 8)
        self.assertEqual(q2tex.contents_mask([8, 'DETAIL']), 8 | (1 << 27))
        self.assertEqual(q2tex.flags_mask([1]), 1)
        self.assertEqual(q2tex.flags_mask([1, 'WARP']), 9)
        self.assertEqual(q2tex.flags_mask([512]), 512)
        self.assertEqual(check.liquid_kind('bktex/magma', game='q2', contents=[8]), 'lava')
        self.assertEqual(check.liquid_kind('bktex/acid', game='q2', contents=[16, 'DETAIL']), 'slime')
        self.assertEqual(check.liquid_kind('bktex/pool', game='q2', contents=[32]), 'water')

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            tex_dir = root / 'textures' / 'bktex'
            tex_dir.mkdir(parents=True)
            (tex_dir / 'magma_list.wal_json').write_text(
                json.dumps({'contents': [8], 'flags': [1, 'WARP'], 'value': 150}),
                encoding='utf-8',
            )
            (tex_dir / 'lava_det_list.wal_json').write_text(
                json.dumps({'contents': [8, 'DETAIL']}),
                encoding='utf-8',
            )
            (tex_dir / 'lava_dup_list.wal_json').write_text(
                json.dumps({'contents': ['LAVA', 8]}),
                encoding='utf-8',
            )
            (tex_dir / 'zero_list.wal_json').write_text(
                json.dumps({'contents': [0]}),
                encoding='utf-8',
            )
            (tex_dir / 'mist_list.wal_json').write_text(
                json.dumps({'contents': [64]}),
                encoding='utf-8',
            )
            (tex_dir / 'bk_wlamp.wal_json').write_text(
                json.dumps({'contents': [1], 'flags': [1], 'value': 275}),
                encoding='utf-8',
            )
            (tex_dir / 'lamp_mixed.wal_json').write_text(
                json.dumps({'contents': [1], 'flags': [1, 'WARP'], 'value': 210}),
                encoding='utf-8',
            )
            (tex_dir / 'skip_list.wal_json').write_text(
                json.dumps({'contents': [1], 'flags': [512], 'value': 0}),
                encoding='utf-8',
            )

            # Normal qmap/q2tex.py path
            self.assertEqual(q2tex.texture_contents('bktex/magma_list', search_paths=(root,)), 'LAVA')
            self.assertEqual(q2tex.texture_contents('bktex/lava_det_list', search_paths=(root,)), ['LAVA', 'DETAIL'])
            self.assertEqual(q2tex.texture_contents('bktex/lava_dup_list', search_paths=(root,)), 'LAVA')
            self.assertEqual(q2tex.texture_contents('bktex/zero_list', search_paths=(root,)), 'SOLID')
            self.assertIsNone(q2tex.face_override_ints('bktex/mist_list', search_paths=(root,)))
            self.assertEqual(
                q2tex.face_override_ints('bktex/bk_wlamp', search_paths=(root,)),
                (q2tex.CONTENTS_MIST_DETAIL, 1, 275),
            )
            self.assertEqual(
                q2tex.face_override_ints('bktex/lamp_mixed', search_paths=(root,)),
                (q2tex.CONTENTS_MIST_DETAIL, 9, 210),
            )
            self.assertEqual(
                q2tex.face_override_ints('bktex/skip_list', search_paths=(root,)),
                (q2tex.CONTENTS_MIST_DETAIL, 512, 0),
            )

            # End-to-end template build + check.py: [8] magma flags RG, [1] bk_wlamp preserves LIGHT + 275
            layout_src = """
NAME = 'q2listint'
XMIN, XMAX = -384, 384
YMIN, YMAX = -384, 384
NX, NY = (XMAX - XMIN) // C, (YMAX - YMIN) // C
cols = [[[[BOT, TOP, None]] for _ in range(NY)] for _ in range(NX)]
theme = [[None] * NY for _ in range(NX)]
carve((-256, -256, 256, 256), 0, 256, 'room', sym=False)
liquid((96, 96, 224, 224), 0, 32, 'magma_list', sym=False)
spawn(-128, -128, 0, 0, 's1', sym=False)
spawn(128, -128, 0, 180, 's2', sym=False)
"""
            items_src = "item('weapon_railgun', 160, 160, 0, sym=False)\n"
            map_text, jd = _run_template(
                layout_src=layout_src,
                items_src=items_src,
                game='q2',
                work_dir=root,
            )
            self.assertEqual(jd['liquid_contents'].get('bktex/magma_list'), 'LAVA')
            res = check.check_map(jd, quiet=True)
            self.assertEqual(res['problems'], [])
            self.assertTrue(
                any('RG' in p and 'no floor/clearance' in p for p in res['item_problems']),
                f'Expected RG inside [8] lava to be flagged: {res["item_problems"]}',
            )
            entities = _parse_v220_entities(map_text)
            wlamp_faces = [
                f for _, brushes in entities for br in brushes for f in br
                if f['texture'] == 'bktex/bk_wlamp'
            ]
            self.assertTrue(wlamp_faces, 'Expected wall lamp brushes with bktex/bk_wlamp')
            self.assertTrue(
                all(f['extra'] == (q2tex.CONTENTS_MIST_DETAIL, 1, 275) for f in wlamp_faces),
                f'Expected (MIST|DETAIL, 1, 275) on bk_wlamp faces, got {[f["extra"] for f in wlamp_faces[:3]]}',
            )

            # Standalone _out.py fallback matches qmap/q2tex.py for int-in-list contents and flags
            core_src = (TEMPLATE_DIR / '_core.py').read_text(encoding='utf-8')
            itemh_src = (TEMPLATE_DIR / '_itemh.py').read_text(encoding='utf-8')
            out_src = (TEMPLATE_DIR / '_out.py').read_text(encoding='utf-8')
            ns = {'__name__': 'template_q2_list_fallback_test', 'GAME': 'q2'}
            exec(compile('\n'.join([core_src, layout_src, itemh_src, '', out_src]), '<list_fallback_test>', 'exec'), ns)
            ns['_load_q2tex'] = lambda: None
            ns['_q2_init_search_paths'](str(root / 'q2listint.map'))
            self.assertEqual(ns['_q2_tex_contents']('bktex/magma_list'), 'LAVA')
            self.assertEqual(ns['_q2_tex_contents']('bktex/lava_det_list'), ['LAVA', 'DETAIL'])
            self.assertEqual(ns['_q2_tex_contents']('bktex/lava_dup_list'), 'LAVA')
            self.assertEqual(ns['_q2_tex_contents']('bktex/zero_list'), 'SOLID')
            self.assertEqual(ns['_q2_mist_override_suffix']('bktex/mist_list', mist=True), '')
            self.assertEqual(
                ns['_q2_mist_override_suffix']('bktex/bk_wlamp', mist=True),
                f' {q2tex.CONTENTS_MIST_DETAIL} 1 275',
            )
            self.assertEqual(
                ns['_q2_mist_override_suffix']('bktex/lamp_mixed', mist=True),
                f' {q2tex.CONTENTS_MIST_DETAIL} 9 210',
            )
            self.assertEqual(
                ns['_q2_mist_override_suffix']('bktex/skip_list', mist=True),
                f' {q2tex.CONTENTS_MIST_DETAIL} 512 0',
            )

            try:
                import matplotlib  # noqa: F401
                from PIL import Image
                import numpy as np
            except ImportError:
                return
            import subprocess
            d_list = _mini_q2_grid(
                liquids=[
                    ((-224, -224, -96, -96), 0, 32, 'bktex/magma_list'),
                    ((-224, 96, -96, 224), 0, 32, 'bktex/ooze_list'),
                    ((96, 96, 224, 224), 0, 32, 'bktex/pool_list'),
                ],
                liquid_contents={
                    'bktex/magma_list': [8],
                    'bktex/ooze_list': [16, 'DETAIL'],
                    'bktex/pool_list': [32],
                },
            )
            jp_list = root / 'q2plan_list.json'
            out_png = root / 'q2plan_list.png'
            jp_list.write_text(json.dumps(d_list), encoding='utf-8')
            proc = subprocess.run(
                [sys.executable, str(TEMPLATE_DIR / 'plan.py'), str(jp_list), str(out_png), 'List-int Q2 liquids'],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, msg=f'stdout={proc.stdout!r}\nstderr={proc.stderr!r}')
            arr = np.asarray(Image.open(out_png).convert('RGB'))
            r, g, b = arr[:, :, 0].astype(int), arr[:, :, 1].astype(int), arr[:, :, 2].astype(int)
            self.assertGreater(int(np.sum((r > 160) & (r - b > 80) & (r - g > 50))), 500)
            self.assertGreater(int(np.sum((g > 130) & (g - r > 30) & (g - b > 30))), 500)
            self.assertGreater(int(np.sum((b > 150) & (b - r > 60))), 500)

    def test_q2_jump_height_56u_traps_items_and_q1_48u_unchanged(self):
        """Q2 check.py uses games.Q2.jump_height (56u) for traps and items; Q1 keeps 40u."""
        def _ledge_arena(ledge, game_name):
            c = 16
            xmin, xmax, ymin, ymax, bot, top = -384, 384, -320, 320, -128, 384
            nx, ny = (xmax - xmin) // c, (ymax - ymin) // c
            cols = [[[[bot, top, None]] for _ in range(ny)] for _ in range(nx)]
            theme = [[None] * ny for _ in range(nx)]

            def set_floor(x0, y0, x1, y1, fz, cz=256):
                for i in range((x0 - xmin) // c, (x1 - xmin) // c):
                    for j in range((y0 - ymin) // c, (y1 - ymin) // c):
                        cols[i][j] = [[bot, fz, None], [cz, top, None]]
                        theme[i][j] = 'room'

            # Main floor at z=0 with spawns
            set_floor(-320, -256, 320, 256, 0)
            # Sunken pit at z=-ledge (drop in from z=0; must jump +ledge to escape)
            set_floor(64, 32, 256, 224, -ledge)
            # Raised ledge at z=+ledge holding a key weapon (must jump +ledge to reach)
            set_floor(-256, 32, -64, 224, ledge)

            item_entry = (
                ('weapon_railgun', -160, 128, ledge, 0, 'RG')
                if game_name == 'q2'
                else ('weapon_rocketlauncher', -160, 128, ledge, 0, 'RL')
            )
            d = {
                'C': c, 'XMIN': xmin, 'YMIN': ymin, 'NX': nx, 'NY': ny, 'BOT': bot, 'TOP': top,
                'cols': cols, 'theme': theme, 'feet': [], 'stairs': [],
                'spawns': [(-160, -128, 0, 0, 's1'), (160, -128, 0, 180, 's2')],
                'team_spawns': [], 'perches': [], 'items': [item_entry], 'lights': [],
                'labels': [], 'teleports': [], 'liquids': [], 'decals': [], 'ramps': [],
                'prisms': [], 'movers': [], 'tele_fixtures': [], 'pushes': [],
            }
            if game_name == 'q2':
                d['game'] = 'q2'
                d['player_starts'] = [(-160, -128, 0, 0)]
            return d

        # Q2: 48u and 56u pits are escapable and raised items are reachable with a jump
        for ledge in (48, 56):
            buf = io.StringIO()
            with redirect_stdout(buf):
                res = check.check_map(_ledge_arena(ledge, 'q2'))
            self.assertEqual(res['problems'], [], f'Q2 ledge={ledge}: {res["problems"]}')
            self.assertEqual(res['traps'], [], f'Q2 ledge={ledge} should not be a trap')
            self.assertEqual(res['item_problems'], [], f'Q2 ledge={ledge}: {res["item_problems"]}')
            s1_row = next(line for line in buf.getvalue().splitlines() if line.strip().startswith('s1'))
            self.assertRegex(s1_row, r's1\s+\d+', f'Q2 ledge={ledge} walk distance row: {s1_row!r}')

        # Q2: 64u pit is still a trap and +64u item is unreachable
        buf64 = io.StringIO()
        with redirect_stdout(buf64):
            res64 = check.check_map(_ledge_arena(64, 'q2'))
        self.assertTrue(res64['traps'], 'Q2 64u pit must still be flagged as a trap')
        self.assertEqual(res64['traps'][0][0][2], -64)
        self.assertTrue(
            any('unreachable even with jumps' in p for p in res64['item_problems']),
            f'Expected unreachable item at +64u in Q2, got {res64["item_problems"]}',
        )
        s1_row64 = next(line for line in buf64.getvalue().splitlines() if line.strip().startswith('s1'))
        self.assertIn('-', s1_row64)

        # Q1: keeps 40u threshold (44u == games.QW.jump_height and 48u both flag trap + unreachable item)
        self.assertEqual(int(games.QW.jump_height), 44)
        for ledge in (44, 48):
            res_q1_hi = check.check_map(_ledge_arena(ledge, 'q1'), quiet=True, game='q1')
            self.assertTrue(res_q1_hi['traps'], f'Q1 {ledge}u pit must remain a trap')
            self.assertEqual(res_q1_hi['traps'][0][0][2], -ledge)
            self.assertTrue(
                any('unreachable even with jumps' in p for p in res_q1_hi['item_problems']),
                f'Expected unreachable item at +{ledge}u in Q1, got {res_q1_hi["item_problems"]}',
            )
        res_q1_40 = check.check_map(_ledge_arena(40, 'q1'), quiet=True, game='q1')
        self.assertEqual(res_q1_40['traps'], [])
        self.assertEqual(res_q1_40['item_problems'], [])

    def test_q2_blind_pocket_uses_56u_jump_exit(self):
        """check_pockets() uses Q2's 56u jump height so a 56u climb-out counts as a second exit."""
        c = 16
        xmin, xmax, ymin, ymax, bot, top = -320, 320, -192, 576, -128, 384
        nx, ny = (xmax - xmin) // c, (ymax - ymin) // c
        cols = [[[[bot, top, None]] for _ in range(ny)] for _ in range(nx)]
        theme = [[None] * ny for _ in range(nx)]

        def set_floor(x0, y0, x1, y1, fz, cz=256):
            for i in range((x0 - xmin) // c, (x1 - xmin) // c):
                for j in range((y0 - ymin) // c, (y1 - ymin) // c):
                    cols[i][j] = [[bot, fz, None], [cz, top, None]]
                    theme[i][j] = 'room'

        # Main room at z=0
        set_floor(-256, -128, 256, 128, 0)
        # Alcove at z=0: 128u wide, 256u deep (blind pocket if north jump-out is ignored)
        set_floor(-64, 128, 64, 384, 0)
        # Upper gallery at z=+56: entered only by a 56u jump at y=384, drops back to main room at y=128
        set_floor(-64, 384, 256, 512, 56)
        set_floor(128, 128, 256, 384, 56)

        d = {
            'game': 'q2',
            'C': c, 'XMIN': xmin, 'YMIN': ymin, 'NX': nx, 'NY': ny, 'BOT': bot, 'TOP': top,
            'cols': cols, 'theme': theme, 'feet': [], 'stairs': [],
            'spawns': [(-160, 0, 0, 0, 's1'), (160, 0, 0, 180, 's2')],
            'player_starts': [(-160, 0, 0, 0)],
            'team_spawns': [], 'perches': [], 'items': [], 'lights': [], 'labels': [],
            'teleports': [], 'liquids': [], 'decals': [], 'ramps': [], 'prisms': [],
            'movers': [], 'tele_fixtures': [], 'pushes': [],
        }
        res_q2 = check.check_map(d, quiet=True)
        self.assertEqual(res_q2['traps'], [])
        self.assertEqual(res_q2['pockets'], [], f'56u climb-out should clear Q2 blind pocket: {res_q2["pockets"]}')

        # In Q1 mode (jump=40), the +56u gallery is unreachable so the alcove is a blind pocket
        d_q1 = dict(d)
        del d_q1['game']
        del d_q1['player_starts']
        res_q1 = check.check_map(d_q1, quiet=True, game='q1')
        self.assertEqual(len(res_q1['pockets']), 1, f'Expected 1 blind pocket in Q1, got {res_q1["pockets"]}')

    def test_check_map_helpers_use_resolved_step_h_and_head_h(self):
        """_neighbours_walk/_neighbours_swim/neighbours/bfs inside check_map() honor GameSpec step_height and standing_height."""
        c = 16
        xmin, xmax, ymin, ymax, bot, top = -320, 320, -192, 192, -128, 384
        nx, ny = (xmax - xmin) // c, (ymax - ymin) // c

        # 1) 24u step between s1 (z=0) and s2 (z=24): blocked on foot at step_height=18, walkable at step_height=24
        cols_step = [[[[bot, top, None]] for _ in range(ny)] for _ in range(nx)]
        theme_step = [[None] * ny for _ in range(nx)]
        for i in range((-256 - xmin) // c, (256 - xmin) // c):
            x = xmin + i * c
            fz = 0 if x < 0 else 24
            for j in range((-128 - ymin) // c, (128 - ymin) // c):
                cols_step[i][j] = [[bot, fz, None], [256, top, None]]
                theme_step[i][j] = 'room'
        d_step = {
            'game': 'q2',
            'C': c, 'XMIN': xmin, 'YMIN': ymin, 'NX': nx, 'NY': ny, 'BOT': bot, 'TOP': top,
            'cols': cols_step, 'theme': theme_step, 'feet': [], 'stairs': [],
            'spawns': [(-128, 0, 0, 0, 's1'), (128, 0, 24, 180, 's2')],
            'player_starts': [(-128, 0, 0, 0)],
            'team_spawns': [], 'perches': [], 'items': [], 'lights': [], 'labels': [],
            'teleports': [], 'liquids': [], 'decals': [], 'ramps': [], 'prisms': [],
            'movers': [], 'tele_fixtures': [], 'pushes': [],
        }
        res_default_step = check.check_map(d_step, quiet=True, game=games.Q2)
        self.assertTrue(any('cannot walk to' in p for p in res_default_step['problems']))
        custom_step = dataclasses.replace(games.Q2, step_height=24)
        res_custom_step = check.check_map(d_step, quiet=True, game=custom_step)
        self.assertEqual(res_custom_step['problems'], [])

        custom_head = dataclasses.replace(
            games.Q2,
            standing_box=dataclasses.replace(games.Q2.standing_box, mins=(-16.0, -16.0, -24.0), maxs=(16.0, 16.0, 48.0)),
        )
        self.assertEqual(int(custom_head.standing_height), 72)

        # 2) _neighbours_walk head_h: 16u step with 80u headroom on both sides (all cells stay in nodes for head_h=72,
        # step-up leaves 64u clearance for standing_height=56 (>56u for Q2) while blocking standing_height=72 (88 > 80))
        cols_head = [[[[bot, top, None]] for _ in range(ny)] for _ in range(nx)]
        theme_head = [[None] * ny for _ in range(nx)]
        for i in range((-256 - xmin) // c, (256 - xmin) // c):
            x = xmin + i * c
            fz, cz = (0, 80) if x < 0 else (16, 96)
            for j in range((-128 - ymin) // c, (128 - ymin) // c):
                cols_head[i][j] = [[bot, fz, None], [cz, top, None]]
                theme_head[i][j] = 'room'
        d_head = dict(
            d_step,
            cols=cols_head,
            theme=theme_head,
            spawns=[(-128, 0, 0, 0, 's1'), (128, 0, 16, 180, 's2')],
        )
        res_default_head = check.check_map(d_head, quiet=True, game=games.Q2)
        self.assertEqual(res_default_head['problems'], [])
        res_custom_head = check.check_map(d_head, quiet=True, game=custom_head)
        self.assertTrue(any('from s1 cannot walk to' in p for p in res_custom_head['problems']))

        # 3) _neighbours_swim head_h: 64u water swim-out (exceeds walk/jump) with >=72u headroom everywhere
        # (water ceiling z=128 clears 64+56=120 for standing_height=56, but blocks 64+72=136 for standing_height=72)
        cols_swim = [[[[bot, top, None]] for _ in range(ny)] for _ in range(nx)]
        theme_swim = [[None] * ny for _ in range(nx)]
        for i in range((-256 - xmin) // c, (256 - xmin) // c):
            x = xmin + i * c
            fz, cz = (0, 128) if x < 0 else (64, 136)
            for j in range((-128 - ymin) // c, (128 - ymin) // c):
                cols_swim[i][j] = [[bot, fz, None], [cz, top, None]]
                theme_swim[i][j] = 'room'
        d_swim = dict(
            d_step,
            cols=cols_swim,
            theme=theme_swim,
            spawns=[(-192, 0, 0, 0, 's1'), (128, 0, 64, 180, 's2')],
            player_starts=[(-192, 0, 0, 0)],
            liquids=[((-128, -128, 0, 128), 0, 96, 'bktex/water')],
            liquid_contents={'bktex/water': 'WATER'},
        )
        res_default_swim = check.check_map(d_swim, quiet=True, game=games.Q2)
        self.assertEqual(res_default_swim['problems'], [])
        res_custom_swim = check.check_map(d_swim, quiet=True, game=custom_head)
        self.assertTrue(any('from s1 cannot walk to' in p for p in res_custom_swim['problems']))

    def test_q2_sp_mode_refused_with_clear_message(self):
        d = {
            'game': 'q2',
            'C': 16, 'XMIN': -128, 'YMIN': -128, 'NX': 16, 'NY': 16, 'BOT': -64, 'TOP': 256,
            'cols': [[[[(-64), 0, None], [192, 256, None]] for _ in range(16)] for _ in range(16)],
            'theme': [['room'] * 16 for _ in range(16)], 'feet': [], 'stairs': [],
            'spawns': [(0, 0, 0, 0, 's1')], 'player_starts': [(0, 0, 0, 0)],
            'team_spawns': [], 'perches': [], 'items': [], 'lights': [], 'labels': [],
            'teleports': [], 'liquids': [], 'decals': [], 'ramps': [], 'prisms': [],
            'movers': [], 'tele_fixtures': [], 'pushes': [],
        }
        with self.assertRaises(NotImplementedError) as ctx:
            check.check_map(d, quiet=True, mode='sp')
        self.assertIn('--mode sp', str(ctx.exception))
        self.assertIn('Quake 2', str(ctx.exception))

        with tempfile.TemporaryDirectory() as td:
            jpath = pathlib.Path(td) / 'q2_sp.json'
            jpath.write_text(json.dumps(d), encoding='utf-8')
            proc = subprocess.run(
                [sys.executable, str(QMAP_DIR / 'check.py'), str(jpath), '--mode', 'sp'],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 2, msg=f'stdout={proc.stdout!r}\nstderr={proc.stderr!r}')
            self.assertIn('--mode sp', proc.stderr)
            self.assertIn('Quake 2', proc.stderr)
            self.assertNotIn('Traceback', proc.stderr)

    def test_q2_race_mode_refused_with_clear_message(self):
        d = {
            'game': 'q2',
            'C': 16, 'XMIN': -128, 'YMIN': -128, 'NX': 16, 'NY': 16, 'BOT': -64, 'TOP': 256,
            'cols': [[[[(-64), 0, None], [192, 256, None]] for _ in range(16)] for _ in range(16)],
            'theme': [['room'] * 16 for _ in range(16)], 'feet': [], 'stairs': [],
            'spawns': [(0, 0, 0, 0, 's1')], 'player_starts': [(0, 0, 0, 0)],
            'team_spawns': [], 'perches': [], 'items': [], 'lights': [], 'labels': [],
            'teleports': [], 'liquids': [], 'decals': [], 'ramps': [], 'prisms': [],
            'movers': [], 'tele_fixtures': [], 'pushes': [],
        }
        with self.assertRaises(NotImplementedError) as ctx:
            check.check_map(d, quiet=True, mode='race')
        self.assertIn('--mode race', str(ctx.exception))
        self.assertIn('Quake 2', str(ctx.exception))

        with tempfile.TemporaryDirectory() as td:
            jpath = pathlib.Path(td) / 'q2_race.json'
            jpath.write_text(json.dumps(d), encoding='utf-8')
            proc = subprocess.run(
                [sys.executable, str(QMAP_DIR / 'check.py'), str(jpath), '--mode', 'race'],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 2, msg=f'stdout={proc.stdout!r}\nstderr={proc.stderr!r}')
            self.assertIn('--mode race', proc.stderr)
            self.assertIn('Quake 2', proc.stderr)
            self.assertNotIn('Traceback', proc.stderr)

    def test_q2_pick_spawns_mega_health_uses_full_item_radius(self):
        import pick_spawns

        nx, ny = 32, 32
        cols = [[[[(-64), 0, None], [192, 256, None]] for _ in range(ny)] for _ in range(nx)]
        d = {
            'game': 'q2',
            'C': 16, 'XMIN': -256, 'YMIN': -256, 'NX': nx, 'NY': ny, 'BOT': -64, 'TOP': 256,
            'cols': cols, 'theme': [['room'] * ny for _ in range(nx)],
            'feet': [], 'stairs': [],
            'spawns': [(-192, -192, 0, 0, 's1')], 'player_starts': [(-192, -192, 0, 0)],
            'team_spawns': [], 'perches': [],
            'items': [('item_health_mega', 0, 0, 0, 0, 'MH')],
            'lights': [], 'labels': [], 'teleports': [], 'liquids': [], 'decals': [],
            'ramps': [], 'prisms': [], 'movers': [], 'tele_fixtures': [], 'pushes': [],
        }
        with tempfile.TemporaryDirectory() as td:
            jpath = pathlib.Path(td) / 'q2_mh.json'
            jpath.write_text(json.dumps(d), encoding='utf-8')
            g = pick_spawns._load_check_env(jpath)
        cand, _ = pick_spawns._build_candidates(g, item_radius=192)
        self.assertTrue(cand)
        for x, y, _z, _th, _node in cand:
            self.assertGreaterEqual(
                (x * x + y * y) ** 0.5, 192.0,
                f'Candidate ({x}, {y}) violated 192u clearance around Q2 item_health_mega',
            )

    @unittest.skipUnless(
        importlib.util.find_spec('matplotlib') is not None,
        'matplotlib required for template/plan.py test',
    )
    def test_q2_plan_styles_mega_and_powerups_and_keeps_arena_legend(self):
        d = {
            'game': 'q2', 'mode': 'arena',
            'C': 16, 'XMIN': -128, 'YMIN': -128, 'NX': 16, 'NY': 16, 'BOT': -64, 'TOP': 256,
            'cols': [[[[(-64), 0, None], [192, 256, None]] for _ in range(16)] for _ in range(16)],
            'theme': [['room'] * 16 for _ in range(16)], 'feet': [], 'stairs': [],
            'spawns': [(-64, 0, 0, 0, 's1')], 'player_start': [-64, 0, 0, 0],
            'player_starts': [(-64, 0, 0, 0)], 'team_spawns': [], 'perches': [],
            'items': [
                ('item_health_mega', 0, 0, 0, 0, 'MH'),
                ('item_quad', 64, 0, 0, 0, 'QUAD'),
                ('item_adrenaline', 64, 64, 0, 0, 'ADREN'),
                ('item_power_screen', -64, 64, 0, 0, 'PSCREEN'),
                ('item_power_shield', 0, 64, 0, 0, 'PSHIELD'),
            ],
            'lights': [], 'labels': [], 'teleports': [], 'liquids': [], 'decals': [],
            'ramps': [], 'prisms': [], 'movers': [], 'tele_fixtures': [], 'pushes': [],
        }
        with tempfile.TemporaryDirectory() as td:
            jpath = pathlib.Path(td) / 'q2_plan.json'
            out_png = pathlib.Path(td) / 'plan.png'
            jpath.write_text(json.dumps(d), encoding='utf-8')
            old_argv = sys.argv
            try:
                sys.argv = ['plan.py', str(jpath), str(out_png), 'Q2 Plan']
                ns = {'__name__': '__main__'}
                exec((TEMPLATE_DIR / 'plan.py').read_text(encoding='utf-8'), ns)
            finally:
                sys.argv = old_argv
            self.assertFalse(ns['is_sp'], 'Q2 arena map with player_start should not switch plan legend to SP')
            by_lab = {lab: col for _x, _y, col, lab in ns['labeled']}
            self.assertEqual(by_lab['MH'], ns['STY']['h'][0])
            self.assertEqual(by_lab['QUAD'], ns['STY']['q'][0])
            self.assertEqual(by_lab['ADREN'], ns['STY']['q'][0])
            self.assertEqual(by_lab['PSCREEN'], ns['STY']['a'][0])
            self.assertEqual(by_lab['PSHIELD'], ns['STY']['a'][0])
            self.assertIsNotNone(ns['_games'])
            self.assertTrue(out_png.is_file() and out_png.stat().st_size > 0)

    def test_q2_tele_pair_pad_clearance_and_dest_overlap_checks(self):
        # 1. Q2 tele_pair works cleanly for both recessed (recess=True) and flush (recess=False)
        #    with abutting 64x64 dmspot pads (zero pad collision, zero trigger overlap, zero traps).
        for recess in (True, False):
            with self.subTest(recess=recess):
                layout = f"""
carve((-512, -256, -128, 256), 0, 256, 'west', sym=False)
carve((128, -256, 512, 256), 0, 256, 'east', sym=False)
player_start(-320, 0, 0, 0)
spawn(-320, 64, 0, 0, 'sW', sym=False)
spawn(320, 64, 0, 180, 'sE', sym=False)
tele_pair((-512, 32, 0, '-x', 'west'), (512, 32, 0, '+x', 'east'), recess={recess!r}, sym=False)
"""
                map_text, data = _run_template(layout_src=layout, items_src='', game='q2')
                entities = _parse_v220_entities(map_text)
                teles = [p for p, _ in entities if p.get('classname') == 'misc_teleporter']
                dests = {p['targetname']: p for p, _ in entities if p.get('classname') == 'misc_teleporter_dest'}
                self.assertEqual(len(teles), 2)
                for tp in teles:
                    self.assertIn(tp['target'], dests)
                res = check.check_map(data, quiet=True)
                self.assertEqual(res['problems'], [])
                self.assertEqual(res['traps'], [])
                self.assertEqual(res['mechanics'], [])

        # 2. Q2 check_mechanics catches trigger overlap (<=24u XY) and 64x64 pad overlap (<64u XY),
        #    while 64u center-to-center abutting pads pass cleanly.
        for dx, expected_sub in (
            (192, 'misc_teleporter trigger'),    # directly on top of partner trigger
            (168, 'misc_teleporter trigger'),    # 24u away -> player edge touches +/-8u trigger
            (144, '64x64 dmspot collision'),     # 48u away -> clears trigger, overlaps 64x64 pad
            (128, None),                         # 64u away -> pads abut cleanly
        ):
            with self.subTest(q2_dx=dx):
                d = _mini_q2_grid(
                    misc_teleporters=[
                        (-192, 128, 0, dx, 128, 0, 180),
                        (192, 128, 0, -128, 128, 0, 0),
                    ],
                )
                findings = check.check_mechanics(d, game='q2')
                if expected_sub is None:
                    self.assertEqual(findings, [])
                else:
                    self.assertTrue(any(expected_sub in f for f in findings), findings)

    def test_ambient_q2_target_speaker_presets_paths_modes_and_validation(self):
        layout = """
carve((-512, -256, 512, 256), 0, 256, 'hall', sym=False)
ambient('drip', 128, 64, 48)
ambient('drone', 0, 0, 96, sym=True)
ambient('comp_hum', 64, -64, 64, sym=False)
ambient('fluoro_buzz', -64, 64, 96, sym=False)
ambient('light_buzz', -96, 64, 96, sym=False)
ambient('wind', -128, 64, 96, sym=False)
ambient('water', -160, 64, 96, sym=False)
ambient('stream', -288, 64, 96, sym=False)
ambient('fan', -192, 64, 96, sym=False)
ambient('lava', -224, 64, 96, sym=False)
ambient('machinery', -256, 64, 96, sym=False)
ambient('world/amb10.wav', 192, -64, 96, sym=False, attenuation=3, volume=1.0)
ambient('world/curnt1', 224, -64, 96, sym=False)
ambient('world/amb15.wav', 256, -64, 96, sym=False, looped='off', targetname='hum_toggle')
ambient('world/airhiss1.wav', 288, -64, 96, sym=False, looped=False, volume=0.6, attenuation=2, reliable=True, targetname='steam_shot')
ambient('world/amb18.wav', 320, -64, 96, sym=False, looped=False, attenuation=-1, targetname='global_cue')
ambient('world/amb18.wav', 352, -64, 96, sym=False, spawnflags=1 | 8 | 4096)
button((-512, -32, -504, 32), 32, 64, 0, target='hum_toggle', sym=False)
button((-512, 64, -504, 128), 32, 64, 0, target='steam_shot', sym=False)
button((-512, -128, -504, -64), 32, 64, 0, target='global_cue', sym=False)
player_start(-384, 0, 0, 0)
spawn(-384, 64, 0, 0, 's1', sym=False)
spawn(384, 64, 0, 180, 's2', sym=False)
"""
        map_text, data = _run_template(layout_src=layout, items_src='', game='q2', sym='rotate')
        entities = _parse_v220_entities(map_text)
        speakers = [p for p, _ in entities if p.get('classname') == 'target_speaker']
        # 2x drip(128,64)/(-128,-64) + 1x deduped drone(0,0) + 15x sym=False = 18
        self.assertEqual(len(speakers), 18)
        self.assertEqual(len(data['ambients']), 18)
        self.assertEqual(data['wiring_warnings'], [])
        by_org = {p['origin']: p for p in speakers}
        self.assertEqual(by_org['128 64 48'], {'classname': 'target_speaker', 'origin': '128 64 48', 'noise': 'world/drip_amb.wav', 'spawnflags': '1'})
        self.assertEqual(by_org['-128 -64 48'], {'classname': 'target_speaker', 'origin': '-128 -64 48', 'noise': 'world/drip_amb.wav', 'spawnflags': '1'})
        self.assertEqual(by_org['0 0 96']['noise'], 'world/amb18.wav')
        self.assertEqual(by_org['64 -64 64']['noise'], 'world/comp_hum1.wav')
        self.assertEqual(by_org['-64 64 96']['noise'], 'world/amb2.wav')
        self.assertEqual(by_org['-96 64 96']['noise'], 'world/amb7.wav')
        self.assertEqual(by_org['-128 64 96']['noise'], 'world/wind2.wav')
        self.assertEqual(by_org['-160 64 96']['noise'], 'world/water1.wav')
        self.assertEqual(by_org['-288 64 96']['noise'], 'world/curnt2.wav')
        self.assertEqual(by_org['-192 64 96']['noise'], 'world/fan1.wav')
        self.assertEqual(by_org['-224 64 96']['noise'], 'world/lava1.wav')
        self.assertEqual(by_org['-256 64 96']['noise'], 'world/amb9.wav')
        self.assertEqual(by_org['192 -64 96']['noise'], 'world/amb10.wav')
        self.assertEqual(by_org['192 -64 96']['attenuation'], '3')
        self.assertEqual(by_org['192 -64 96']['volume'], '1')
        self.assertEqual(by_org['224 -64 96']['noise'], 'world/curnt1.wav')
        self.assertEqual(by_org['256 -64 96'], {'classname': 'target_speaker', 'origin': '256 -64 96', 'noise': 'world/amb15.wav', 'spawnflags': '2', 'targetname': 'hum_toggle'})
        self.assertEqual(by_org['288 -64 96'], {'classname': 'target_speaker', 'origin': '288 -64 96', 'noise': 'world/airhiss1.wav', 'spawnflags': '4', 'volume': '0.6', 'attenuation': '2', 'targetname': 'steam_shot'})
        self.assertEqual(by_org['320 -64 96'], {'classname': 'target_speaker', 'origin': '320 -64 96', 'noise': 'world/amb18.wav', 'attenuation': '-1', 'targetname': 'global_cue'})
        self.assertEqual(by_org['352 -64 96'], {'classname': 'target_speaker', 'origin': '352 -64 96', 'noise': 'world/amb18.wav', 'spawnflags': str(1 | 8 | 4096)})

        # Mirror symmetry deduplicates x == 0 points
        mirror_layout = """
carve((-384, -256, 384, 256), 0, 256, 'hall', sym=False)
ambient('drip', 0, 128, 64, sym=True)
ambient('fan', 128, 64, 64, sym=True)
player_start(-256, 0, 0, 0)
spawn(-256, 64, 0, 0, 's1', sym=False)
"""
        _, data_mir = _run_template(layout_src=mirror_layout, items_src='', game='q2', sym='mirror')
        self.assertEqual(len(data_mir['ambients']), 3)
        self.assertIn([-128, 64, 64], [a['origin'] for a in data_mir['ambients']])

        # Unreferenced target_speaker targetname triggers wiring_warnings()
        unwired_layout = """
carve((-256, -256, 256, 256), 0, 256, 'hall', sym=False)
ambient('world/airhiss1.wav', 0, 0, 64, sym=False, looped=False, targetname='orphan_spk')
player_start(-128, 0, 0, 0)
spawn(-128, 64, 0, 0, 's1', sym=False)
"""
        _, data_unwired = _run_template(layout_src=unwired_layout, items_src='', game='q2')
        self.assertTrue(any('orphan_spk' in w for w in data_unwired['wiring_warnings']), data_unwired['wiring_warnings'])

        # Default template/_layout.py in Q2 emits target_speaker cleanly across all SYM modes
        for sym, expected_n in (('none', 2), ('rotate', 3), ('mirror', 3)):
            m_demo, d_demo = _run_template(game='q2', sym=sym)
            demo_spks = [p for p, _ in _parse_v220_entities(m_demo) if p.get('classname') == 'target_speaker']
            self.assertEqual(len(demo_spks), expected_n, sym)
            self.assertEqual(len(d_demo['ambients']), expected_n, sym)
            self.assertEqual({p['noise'] for p in demo_spks}, {'world/drip_amb.wav', 'world/amb18.wav'}, sym)

        # Validation errors in Q2 mode
        core_src = (TEMPLATE_DIR / '_core.py').read_text(encoding='utf-8')
        ns_q2 = {'__name__': 'q2_amb_val', 'GAME': 'q2'}
        exec(compile(core_src, '<_core.py>', 'exec'), ns_q2)
        for args, kwargs in (
            (('ambient_drip', 0, 0, 64), {}),
            (('swamp1', 0, 0, 64), {}),
            (('thunder', 0, 0, 64), {}),
            (('fire', 0, 0, 64), {}),
            (('unknown_preset', 0, 0, 64), {}),
            (('sound/world/amb18.wav', 0, 0, 64), {}),
            (('/world/amb18.wav', 0, 0, 64), {}),
            (('world\\amb18.wav', 0, 0, 64), {}),
            (('world/../amb18.wav', 0, 0, 64), {}),
            (('world//amb18.wav', 0, 0, 64), {}),
            (('world/./amb18.wav', 0, 0, 64), {}),
            (('world/amb18.WAV', 0, 0, 64), {}),
            (('world/amb18.ogg', 0, 0, 64), {}),
            (('world/', 0, 0, 64), {}),
            (('.wav', 0, 0, 64), {}),
            (('drip', 0, 0, 64), {'volume': 0}),
            (('drip', 0, 0, 64), {'volume': 1.2}),
            (('drip', 0, 0, 64), {'volume': 0.5}),                       # looped ignores non-1.0 volume
            (('drip', 0, 0, 64), {'attenuation': 0}),
            (('drip', 0, 0, 64), {'attenuation': 1}),                    # looped ignores non-3 attenuation
            (('drip', 0, 0, 64), {'attenuation': True}),
            (('drip', 0, 0, 64), {'reliable': True}),                    # reliable only for non-looped
            (('drip', 0, 0, 64), {'looped': False}),                     # missing targetname
            (('drip', 0, 0, 64), {'looped': 'off'}),                     # missing targetname
            (('drip', 0, 0, 64), {'looped': 'maybe'}),
            (('drip', 0, 0, 64), {'spawnflags': 3, 'targetname': 's1'}), # looped-on + looped-off
            (('drip', 0, 0, 64), {'spawnflags': 16}),                    # invalid bit
            (('drip', 0, 0, 64), {'spawnflags': 1, 'looped': False, 'targetname': 's1'}),
            (('drip', 0, 0, 64), {'spawnflags': 0, 'reliable': True, 'targetname': 's1'}),
        ):
            with self.subTest(args=args, kwargs=kwargs):
                with self.assertRaises(ValueError):
                    ns_q2['ambient'](*args, **kwargs)

    def test_ambient_q2_in_solid_stderr_note(self):
        core_src = (TEMPLATE_DIR / '_core.py').read_text(encoding='utf-8')
        ns_q2 = {'__name__': 'q2_amb_solid', 'GAME': 'q2', 'SYM': 'none'}
        exec(compile(core_src, '<_core.py>', 'exec'), ns_q2)
        ns_q2['carve']((-256, -256, 256, 256), 0, 256, 'hall', sym=False)
        ns_q2['fill']((64, 64, 128, 128), 0, 256, 'pillar', sym=False)

        # Open air produces no stderr note
        err_ok = io.StringIO()
        with redirect_stderr(err_ok):
            ns_q2['ambient']('drip', 0, 0, 64, sym=False)
            ns_q2['ambient']('drone', -128, 32, 128, sym=False)
        self.assertEqual(err_ok.getvalue(), '')

        # Floor plane, ceiling plane, wall plane, uncarved solid, and inside pillar each warn
        for label, pt in (
            ('floor', (0, 0, 0)),
            ('below_floor', (0, 0, -16)),
            ('ceiling', (0, 0, 256)),
            ('wall_face', (256, 0, 64)),
            ('solid_void', (300, 0, 64)),
            ('pillar', (96, 96, 64)),
        ):
            with self.subTest(case=label, pt=pt):
                err = io.StringIO()
                with redirect_stderr(err):
                    ns_q2['ambient']('drip', *pt, sym=False)
                self.assertIn('sits in/on solid geometry', err.getvalue())

        # Default template/_layout.py in Q2 emits zero ambient solid notes across all SYM modes
        for sym in ('none', 'rotate', 'mirror'):
            err_demo = io.StringIO()
            with redirect_stderr(err_demo):
                _run_template(game='q2', sym=sym)
            self.assertNotIn('ambient(', err_demo.getvalue(), sym)

        # Q1 ambient_* entities do not emit the Q2 in-solid culling note
        ns_q1 = {'__name__': 'q1_amb_solid', 'GAME': 'q1', 'SYM': 'none'}
        exec(compile(core_src, '<_core.py>', 'exec'), ns_q1)
        err_q1 = io.StringIO()
        with redirect_stderr(err_q1):
            ns_q1['ambient']('drip', 0, 0, 0, sym=False)
        self.assertEqual(err_q1.getvalue(), '')

    def test_q2_tele_pit_shared_tele_dest_and_drop_in_rejection(self):
        # 1. Q2 tele_pit (flush & recessed) targeting ONE shared tele_dest emits 2 misc_teleporters
        #    pointing at 1 misc_teleporter_dest (no duplicate 64x64 dmspot models) and passes check_map.
        layout = """
carve((-512, -256, -128, 256), 0, 256, 'west', sym=False)
carve((128, -256, 512, 256), 0, 256, 'east', sym=False)
player_start(-416, 0, 0, 0)
spawn(-416, 64, 0, 0, 'sW', sym=False)
spawn(416, 64, 0, 180, 'sE', sym=False)
tele_dest('q2_east', 256, 0, 0, 0, mat='bk_telemat', sym=False)
tele_pit((-320, -160, -256, -96), 0, depth=0, dest='q2_east', sym=False)
tele_pit((-320, 96, -256, 160), 0, th='west', depth=32, dest='q2_east', sym=False)
tele_pit((320, -32, 384, 32), 0, -256, 0, 0, 180, th='east', depth=32, sym=False)
"""
        map_text, data = _run_template(layout_src=layout, items_src='', game='q2')
        entities = _parse_v220_entities(map_text)
        teles = [p for p, _ in entities if p.get('classname') == 'misc_teleporter']
        dests = [p for p, _ in entities if p.get('classname') == 'misc_teleporter_dest']
        self.assertEqual(len(teles), 3)
        self.assertEqual([t['target'] for t in teles].count('q2_east'), 2)
        self.assertEqual(len(dests), 2)  # 1 shared 'q2_east' + 1 inline 'tele2'
        self.assertEqual([d_['targetname'] for d_ in dests].count('q2_east'), 1)
        res = check.check_map(data, quiet=True)
        self.assertEqual(res['problems'], [])
        self.assertEqual(res['traps'], [])
        self.assertEqual(res['mechanics'], [])
        self.assertEqual(res['wiring_warnings'], [])

        # 2. Q2 rejects elevated drop_in=True at generator call time and in check_mechanics()
        core_src = (TEMPLATE_DIR / '_core.py').read_text(encoding='utf-8')
        ns_q2 = {'__name__': 'q2_drop_in_err', 'GAME': 'q2', 'SYM': 'none'}
        exec(compile(core_src, '<_core.py>', 'exec'), ns_q2)
        ns_q2['carve']((-256, -256, 256, 256), 0, 256, 'room', sym=False)
        with self.assertRaises(ValueError):
            ns_q2['tele_dest']('q2_air', 64, 0, 128, 0, drop_in=True, sym=False)
        with self.assertRaises(ValueError):
            ns_q2['teleporter']((-128, -32, -64, 32), 0, 64, 0, 128, 0, drop_in=True, sym=False)
        with self.assertRaises(ValueError):
            ns_q2['tele_pit']((-128, -32, -64, 32), 0, 64, 0, 128, 0, drop_in=True, sym=False)
        with self.assertRaises(ValueError):
            ns_q2['tele_gate'](-256, 32, 0, 64, 0, 128, 0, side='-x', drop_in=True, sym=False)

        d_q2_drop = _mini_q2_grid(
            teleports=[((-192, -32, -128, 32), 0, 128, 0, 128, 180)],
        )
        d_q2_drop['tele_meta'] = {'0': {'drop_in': True}}
        findings = check.check_mechanics(d_q2_drop, game='q2')
        self.assertTrue(any('not supported in Quake 2' in f for f in findings), findings)

    def test_q2_tele_pit_centers_64x64_mat_on_all_pit_sizes_with_clean_texcheck(self):
        # Q2 misc_teleporter always places a fixed 64x64 dmspot pad at the pit center;
        # tele_pit() must center a single 64x64 mat inlay under the pad regardless of pit size
        # (including non-multiple-of-64 sizes like 80x80 and 96x96) so the ringed mat texture
        # is never cropped and texcheck.py reports zero panel-tile-fraction findings.
        import numpy as np

        cases = [
            # (rect, depth, expected_mat_rect)
            ((-416, -224, -352, -160), 0,  [-416, -224, -352, -160]),  # 64x64 flush
            ((-416,  -96, -336,  -16), 32, [-408,  -88, -344,  -24]),  # 80x80 recessed (off-16-grid mat)
            ((-416,   48, -320,  144), 32, [-400,   64, -336,  128]),  # 96x96 recessed
            ((-224, -224, -112, -112), 0,  [-200, -200, -136, -136]),  # 112x112 flush (off-16-grid mat)
            ((-224,   16,  -96,  144), 32, [-192,   48, -128,  112]),  # 128x128 recessed
            ((  96,  -32,  192,   32), 32, [ 112,  -32,  176,   32]),  # 96x64 rectangular recessed
        ]
        pit_lines = [
            f"tele_pit({rect!r}, 0, th='room', depth={depth}, dest='q2_exit', sym=False)"
            for rect, depth, _ in cases
        ]
        layout = "\n".join([
            "carve((-512, -320, 512, 320), 0, 256, 'room', sym=False)",
            "player_start(384, -192, 0, 180)",
            "spawn(384, -192, 0, 180, 's1', sym=False)",
            "spawn(384, 192, 0, 180, 's2', sym=False)",
            "tele_dest('q2_exit', 320, 0, 0, 180, mat='bk_telemat', sym=False)",
            *pit_lines,
        ])
        with tempfile.TemporaryDirectory() as td:
            # Generate minimal 64x64 Q2 PNGs + sidecars so texcheck knows exact texture dimensions.
            tex_dir = pathlib.Path(td) / 'textures' / 'bktex'
            img64 = np.full((64, 64, 3), 128, dtype=np.uint8)
            img128 = np.full((128, 128, 3), 128, dtype=np.uint8)
            for name in ('bk_telemat', 'bk_flr', 'bk_ceil', 'bk_trim', 'bk_light', 'bk_z0_flr', 'bk_z0_ceil'):
                q2tex.save_q2(tex_dir, name, img64, preset='floor')
            for name in ('bk_base', 'bk_z0_wall'):
                q2tex.save_q2(tex_dir, name, img128, preset='solid_wall')

            _map_text, data = _run_template(layout_src=layout, items_src='', game='q2', work_dir=td)
            res = check.check_map(data, quiet=True)
            self.assertEqual(res['problems'], [])
            self.assertEqual(res['traps'], [])
            self.assertEqual(res['mechanics'], [])

            mat_inlays = [
                (inlay['rect'], inlay['z'])
                for inlay in data['inlays']
                if inlay['tex'].endswith('bk_telemat')
            ]
            # 1 exit mat from tele_dest + 6 centered 64x64 pit mats
            expected = [([288, -32, 352, 32], 0)] + [
                (exp_rect, -depth) for _rect, depth, exp_rect in cases
            ]
            self.assertEqual(mat_inlays, expected)
            for mrect, _mz in mat_inlays:
                self.assertEqual(mrect[2] - mrect[0], 64)
                self.assertEqual(mrect[3] - mrect[1], 64)

            map_path = pathlib.Path(td) / 'mymap_b1.map'
            report = texcheck.audit(map_path, search_paths=[td])
            frac_findings = [f for f in report['findings'] if f['code'] == 'panel-tile-fraction']
            self.assertEqual(frac_findings, [], frac_findings)

        # Also verify symmetry modes (rotate & mirror) place centered 64x64 mats on both copies.
        for sym_mode in ('rotate', 'mirror'):
            sym_layout = "\n".join([
                "carve((-448, -256, -64, 256), 0, 256, 'west', sym=True)",
                "carve((-64, -96, 64, 96), 0, 256, 'mid', sym=False)",
                "player_start(-384, 0, 0, 0)",
                "spawn(-384, -128, 0, 0, 's1', sym=True)",
                "tele_dest('sym_exit', -320, 128, 0, 0, mat='bk_telemat', sym=True)",
                "tele_pit((-256, -64, -160, 32), 0, th='west', depth=32, dest='sym_exit', sym=True)",
            ])
            _mt, sym_data = _run_template(layout_src=sym_layout, items_src='', game='q2', sym=sym_mode)
            pit_mats = [
                inlay['rect'] for inlay in sym_data['inlays']
                if inlay['tex'].endswith('bk_telemat') and inlay['z'] == -32
            ]
            self.assertEqual(len(pit_mats), 2, (sym_mode, pit_mats))
            for mrect in pit_mats:
                self.assertEqual(mrect[2] - mrect[0], 64, (sym_mode, mrect))
                self.assertEqual(mrect[3] - mrect[1], 64, (sym_mode, mrect))

    def test_q2_check_mover_keys_and_spawnflags_from_g_func(self):
        # 1. Valid Q2 movers: func_plat (speed/accel/decel/lip/height/PLAT_LOW_TRIGGER=1),
        #    func_door (speed/accel/decel/lip/wait/angle/START_OPEN=1/CRUSHER=4/NOMONSTER=8/ANIMATED=16/TOGGLE=32/ANIMATED_FAST=64),
        #    func_door_rotating (distance/speed/accel/decel/wait/origin/REVERSE=2/X_AXIS=64),
        #    func_door_secret (SECRET_ALWAYS_SHOOT=1/1ST_LEFT=2), func_button (speed/accel/decel/lip/wait),
        #    func_train + path_corner (TRAIN_START_ON=1, PATH_CORNER_TELEPORT=1).
        d_ok = _mini_q2_grid(
            movers=[
                {
                    'classname': 'func_plat',
                    'rect': (-224, -224, -160, -160), 'z0': 112, 'z1': 128,
                    'keys': {'height': 112, 'speed': 200, 'accel': 50, 'decel': 50, 'lip': 8, 'spawnflags': 1},
                },
                {
                    'classname': 'func_door',
                    'rect': (128, -224, 144, -160), 'z0': 0, 'z1': 96,
                    'keys': {'angle': -1, 'speed': 150, 'lip': 8, 'wait': 3,
                             'spawnflags': 1 | 4 | 8 | 16 | 32 | 64},
                },
                {
                    'classname': 'func_door_rotating',
                    'rect': (160, 128, 224, 144), 'z0': 0, 'z1': 96,
                    'origin': (160, 136, 0),
                    'keys': {'distance': 90, 'speed': 100, 'accel': 100, 'decel': 100, 'wait': 3, 'spawnflags': 2 | 32},
                },
                {
                    'classname': 'func_door_secret',
                    'rect': (-224, 128, -160, 144), 'z0': 0, 'z1': 96,
                    'keys': {'angle': 0, 'wait': -1, 'spawnflags': 1 | 2},
                },
                {
                    'classname': 'func_train',
                    'rect': (-32, -32, 32, 32), 'z0': 0, 'z1': 16,
                    'keys': {'target': 'pc1', 'speed': 120, 'spawnflags': 1 | 4},
                },
            ],
            path_corners=[
                {'targetname': 'pc1', 'origin': (-32, -32, 0), 'target': 'pc2', 'wait': 2, 'spawnflags': 0},
                {'targetname': 'pc2', 'origin': (-32, -32, 96), 'target': 'pc1', 'wait': 0, 'spawnflags': 0},
            ],
        )
        self.assertEqual(check.check_mechanics(d_ok, game='q2'), [])

        # 2. Invalid Q2 mover keys & spawnflag bits caught cleanly
        d_bad = _mini_q2_grid(
            movers=[
                # Unknown bit 2 on func_plat + negative accel
                {
                    'classname': 'func_plat',
                    'rect': (-224, -224, -160, -160), 'z0': 112, 'z1': 128,
                    'keys': {'height': 128, 'speed': 200, 'accel': -10, 'spawnflags': 2},
                },
                # Unknown bit 2 on sliding func_door + ignored 'distance' key + bad wait=-2 + lip>=extent + DM-breaking accel
                {
                    'classname': 'func_door',
                    'rect': (128, -224, 144, -160), 'z0': 0, 'z1': 96,
                    'keys': {'angle': 0, 'lip': 32, 'wait': -2, 'distance': 64, 'accel': 100, 'spawnflags': 2},
                },
                # Contradictory DOOR_X_AXIS | DOOR_Y_AXIS + missing origin + distance > 360
                {
                    'classname': 'func_door_rotating',
                    'rect': (160, 128, 224, 144), 'z0': 0, 'z1': 96,
                    'keys': {'distance': 400, 'spawnflags': 64 | 128},
                },
                # Q1 SECRET_NO_SHOOT (8) and ignored t_width/t_length invalid in Q2 func_door_secret
                {
                    'classname': 'func_door_secret',
                    'rect': (-224, 128, -160, 144), 'z0': 0, 'z1': 96,
                    'keys': {'angle': 0, 'spawnflags': 8, 't_width': 32, 't_length': 64},
                },
                # func_train with missing path_corner target
                {
                    'classname': 'func_train',
                    'rect': (-32, -32, 32, 32), 'z0': 0, 'z1': 16,
                    'keys': {'target': 'missing_pc', 'speed': -50},
                },
            ],
        )
        bad_findings = '\n'.join(check.check_mechanics(d_bad, game='q2'))
        self.assertIn('unknown Q2 spawnflags', bad_findings)
        self.assertIn('invalid Q2 accel=-10', bad_findings)
        self.assertIn('ignores "distance" key', bad_findings)
        self.assertIn('invalid Q2 wait=-2', bad_findings)
        self.assertIn('travel <= 0', bad_findings)
        self.assertIn('DOOR_X_AXIS (64) and DOOR_Y_AXIS (128)', bad_findings)
        self.assertIn('origin brush/pivot', bad_findings)
        self.assertIn('invalid Q2 distance=400', bad_findings)
        self.assertIn("target 'missing_pc' not found", bad_findings)
        self.assertIn('invalid Q2 speed=-50', bad_findings)
        self.assertIn('explicit accel breaks in deathmatch', bad_findings)
        self.assertIn('ignores t_width/t_length', bad_findings)

        # 3. func_train rider headroom failure caught when leg rises too close to ceiling
        d_train_low = _mini_q2_grid(
            movers=[{
                'classname': 'func_train',
                'rect': (-32, -32, 32, 32), 'z0': 0, 'z1': 16,
                'keys': {'target': 'p1', 'speed': 100},
            }],
            path_corners=[
                {'targetname': 'p1', 'origin': (-32, -32, 0), 'target': 'p2'},
                {'targetname': 'p2', 'origin': (-32, -32, 208), 'target': 'p1'},  # deck at 224 -> 32u headroom < 56
            ],
        )
        train_findings = check.check_mechanics(d_train_low, game='q2')
        self.assertTrue(any('rider headroom' in f for f in train_findings), train_findings)

        # 4. Q2 +/-1 brush-model spread adds +2 to sliding door travel: 128u door with lip=8
        #    travels 122u (reaches z=250), so TOP=249 catches it leaving map bounds.
        d_spread = _mini_q2_grid(
            movers=[{
                'classname': 'func_door',
                'rect': (128, -64, 144, 64), 'z0': 0, 'z1': 128,
                'keys': {'angle': -1, 'lip': 8, 'wait': 3},
            }],
        )
        d_spread['TOP'] = 249
        spread_findings = check.check_mechanics(d_spread, game='q2')
        self.assertTrue(any('leaves map bounds' in f for f in spread_findings), spread_findings)

        # 5. Q2 func_plat with effective accel == decel == speed hits Move_Begin unscaled at 0.1 * speed u/s
        d_plat_const = _mini_q2_grid(
            movers=[
                {
                    'classname': 'func_plat',
                    'rect': (-224, -224, -160, -160), 'z0': 112, 'z1': 128,
                    'keys': {'height': 112, 'speed': 200, 'accel': 200, 'decel': 200},
                },
                {
                    'classname': 'func_plat',
                    'rect': (160, -224, 224, -160), 'z0': 112, 'z1': 128,
                    'keys': {'height': 112, 'speed': 50},
                },
            ],
        )
        plat_const_findings = check.check_mechanics(d_plat_const, game='q2')
        self.assertTrue(any('20 u/s' in f and '10x slower' in f for f in plat_const_findings), plat_const_findings)
        self.assertTrue(any('5 u/s' in f and '10x slower' in f for f in plat_const_findings), plat_const_findings)

    def test_q2_template_mover_helpers_and_teleporter_pad_visuals(self):
        layout = """
NAME = 'q2movers'
carve((-384, -384, 512, 384), 0, 320, 'hall', sym=False)
fill((256, -384, 512, -128), BOT, 128, None, sym=False)
carve((160, -256, 256, -160), -16, 320, 'hall', door=True, sym=False)
plat((160, -256, 256, -160), 0, 128, accel=40, decel=60, lip=8, dmg=4, sym=False)
carve((-512, -64, -384, 64), 0, 128, 'hall', door=True, sym=False)
carve((-768, -128, -512, 128), 0, 192, 'side', sym=False)
door((-464, -64, -448, 64), 0, 128, speed=120, crusher=True, team='sidegate',
     button=dict(rect=(-384, 80, -376, 112), z0=40, z1=72, angle=180), sym=False)
train((-64, -64, 0, 0), 0, 16, [(-64, -64, 0, 2), (-64, -64, 112, 1)], speed=120, start_on=True, sym=False)
jumppad((-192, 192, -128, 256), 0, 288, -224, 128, push_once=True, sym=False)
tele_recess(-384, 224, 0, -256, 224, 0, 0, side='-x', th='hall', sym=False)
tele_gate(512, 224, 0, 320, 224, 0, 180, side='+x', th='hall', sym=False)
tele_pad(0, 256, 0, 128, 256, 0, 0, plinth=8, sym=False)
player_start(-256, 0, 0, 0)
spawn(-256, 0, 0, 0, 's1', sym=False)
spawn(-640, 0, 0, 0, 's2', sym=False)
"""
        map_text, data = _run_template(layout_src=layout, items_src='', game='q2')
        entities = _parse_v220_entities(map_text)
        by_cls = {}
        for p, b in entities:
            by_cls.setdefault(p.get('classname'), []).append((p, b))

        # 1. Q2 plat helper uses default speed=200 and emits accel/decel/lip/dmg
        plat_props, _ = by_cls['func_plat'][0]
        self.assertEqual(plat_props['speed'], '200')
        self.assertEqual(plat_props['accel'], '40')
        self.assertEqual(plat_props['decel'], '60')
        self.assertEqual(plat_props['lip'], '8')
        self.assertEqual(plat_props['dmg'], '4')

        # 2. Q2 door helper emits team/DOOR_CRUSHER(4) and Q2 button default wait=3
        door_props, _ = by_cls['func_door'][0]
        self.assertNotIn('accel', door_props)
        self.assertEqual(door_props['team'], 'sidegate')
        self.assertEqual(door_props['spawnflags'], '4')
        btn_props, _ = by_cls['func_button'][0]
        self.assertEqual(btn_props['wait'], '3')
        self.assertNotIn('accel', btn_props)

        # 3. Q2 train emits func_train + linked path_corners
        train_props, _ = by_cls['func_train'][0]
        self.assertEqual(train_props['speed'], '120')
        self.assertEqual(train_props['spawnflags'], '1')
        pcs = [p for p, _ in by_cls.get('path_corner', [])]
        self.assertEqual(len(pcs), 2)
        self.assertEqual(pcs[0]['targetname'], train_props['target'])
        self.assertEqual(pcs[0]['target'], pcs[1]['targetname'])
        self.assertEqual(pcs[1]['target'], pcs[0]['targetname'])

        # 4. Q2 jumppad emits trigger_push with PUSH_ONCE=1
        push_props, _ = by_cls['trigger_push'][0]
        self.assertEqual(push_props['spawnflags'], '1')

        # 5. Q2 teleporter pad visuals: tele_recess and tele_gate emit flush 2u back-wall
        #    non-solid bk_tele backdrops starting at z+8 (clear of the 8u dmspot pads), tele_pad
        #    emits no bk_tele brush, tele_recess adds an interior light over the pad, and every
        #    misc_teleporter & misc_teleporter_dest sits centered on a matching 64x64 bk_telemat inlay
        self.assertNotIn('func_illusionary', by_cls)
        world_brushes = by_cls['worldspawn'][0][1]
        tele_brushes = [br for br in world_brushes if any(f['texture'] == 'bktex/bk_tele' for f in br)]
        self.assertEqual(len(tele_brushes), 2)
        # Verify the two bk_tele backdrop brushes sit flush on x=-448..-446 (recess) and x=510..512
        # (gate), both starting at z=8 above the 8u dmspot pads (zero clipping into z in [0, 8]).
        tele_brush_blocks = [
            blk for blk in re.findall(r'\{[^{}]*bktex/bk_tele(?:\s|$)[^{}]*\}', map_text)
        ]
        self.assertEqual(len(tele_brush_blocks), 2)
        x_spans = []
        for blk in tele_brush_blocks:
            x_planes, z_bottoms = [], []
            for ln in blk.splitlines():
                pts = [
                    tuple(float(v) for v in m.groups())
                    for m in re.finditer(r'\(\s*([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s*\)', ln)
                ]
                if len(pts) != 3:
                    continue
                p0, p1, p2 = pts
                ax, ay, az = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
                bx, by, bz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
                nx, ny, nz = ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx
                if abs(nx) > 1e-6 and abs(ny) < 1e-6 and abs(nz) < 1e-6:
                    x_planes.append(p0[0])
                elif abs(nz) > 1e-6 and abs(nx) < 1e-6 and abs(ny) < 1e-6:
                    z_bottoms.append(p0[2])
            self.assertEqual(len(x_planes), 2)
            x_planes.sort()
            self.assertEqual(x_planes[1] - x_planes[0], 2.0)
            x_spans.append((x_planes[0], x_planes[1]))
            self.assertEqual(min(z_bottoms), 8.0, f'Q2 bk_tele backdrop must start at floor+8: {z_bottoms}')
        self.assertEqual(sorted(x_spans), [(-448.0, -446.0), (510.0, 512.0)])
        light_origins = {p['origin'] for p, _ in by_cls.get('light', [])}
        self.assertIn('-416 224 104', light_origins)

        teles = [p for p, _ in by_cls['misc_teleporter']]
        dests = [p for p, _ in by_cls['misc_teleporter_dest']]
        self.assertEqual(len(teles), 3)
        self.assertEqual(len(dests), 3)
        # tele_recess at x=-384 (-x): pad centered at (-416, 224, 24) inside [-448..-384] recess
        # tele_gate at x=512 (+x): pad centered at (480, 224, 24) flush in front of +x wall [448..512]
        # tele_pad at (0, 256, plinth=8): pad centered at (0, 256, 32) on top of 8u plinth (16u total step <= 18u)
        tele_origins = {p['origin'] for p in teles}
        self.assertEqual(tele_origins, {'-416 224 24', '480 224 24', '0 256 32'})

        # Q2 warp=None opts out of the flush back-wall backdrop cleanly
        layout_nowarp = """
NAME = 'q2nowarp'
carve((-256, -256, 256, 256), 0, 256, 'hall', sym=False)
tele_recess(-256, 32, 0, 0, 32, 0, 0, side='-x', th='hall', warp=None, sym=False)
tele_gate(256, 32, 0, 0, 32, 0, 180, side='+x', th='hall', warp=None, sym=False)
player_start(0, -128, 0, 90)
spawn(0, -128, 0, 90, 's1', sym=False)
"""
        nowarp_map, nowarp_data = _run_template(layout_src=layout_nowarp, items_src='', game='q2')
        self.assertNotIn('bktex/bk_tele ', nowarp_map)
        self.assertEqual(check.check_map(nowarp_data, quiet=True)['mechanics'], [])

        # Verify every teleporter mat rect matches the 64x64 footprint centered on each pad
        res = check.check_map(data, quiet=True)
        self.assertEqual(res['problems'], [])
        self.assertEqual(res['mechanics'], [])
        self.assertEqual(res['wiring_warnings'], [])

        # 6. Q2 template helpers reject Q1-only door/secret_door flags
        core_src = (TEMPLATE_DIR / '_core.py').read_text(encoding='utf-8')
        ns_q2 = {'__name__': 'q2_mover_err', 'GAME': 'q2', 'SYM': 'none'}
        exec(compile(core_src, '<_core.py>', 'exec'), ns_q2)
        ns_q2['carve']((-256, -256, 256, 256), 0, 256, 'room', sym=False)
        with self.assertRaises(ValueError):
            ns_q2['door']((-16, -64, 16, 64), 0, 128, key='silver', sym=False)
        with self.assertRaises(ValueError):
            ns_q2['door']((-16, -64, 16, 64), 0, 128, dont_link=True, sym=False)
        with self.assertRaises(ValueError):
            ns_q2['door']((-16, -64, 16, 64), 0, 128, accel=50, sym=False)
        with self.assertRaises(ValueError):
            ns_q2['button']((-16, -64, 0, -32), 32, 64, 0, 't1', accel=20, sym=False)
        with self.assertRaises(ValueError):
            ns_q2['plat']((-32, -32, 32, 32), 0, 128, speed=200, accel=200, decel=200, sym=False)
        with self.assertRaises(ValueError):
            ns_q2['plat']((-32, -32, 32, 32), 0, 128, speed=50, sym=False)
        with self.assertRaises(ValueError):
            ns_q2['secret_door']((-16, -64, 16, 64), 0, 128, 0, open_once=True, sym=False)
        with self.assertRaises(ValueError):
            ns_q2['secret_door']((-16, -64, 16, 64), 0, 128, 0, no_shoot=True, sym=False)
        with self.assertRaises(ValueError):
            ns_q2['secret_door']((-16, -64, 16, 64), 0, 128, 0, t_width=32, sym=False)
        with self.assertRaises(ValueError):
            ns_q2['secret_door']((-16, -64, 16, 64), 0, 128, 0, t_length=64, sym=False)
        with self.assertRaises(ValueError):
            ns_q2['tele_pad'](0, 0, 0, 128, 0, 0, 0, plinth=16, sym=False)

        # Preserve 4.7.0 Q2 exit_offset reference point (wall +/- 16):
        # recess exit_offset=48 -> wall - sign*32; gate exit_offset=80 -> wall - sign*96
        self.assertEqual(ns_q2['_tele_exit_point']((256, 32), 0, '+x', True, exit_offset=48), (224, 32, 0, 180))
        self.assertEqual(ns_q2['_tele_exit_point']((256, 32), 0, '+x', False, exit_offset=80), (160, 32, 0, 180))

        # train() rejects GAME=q1 (Q2-only spawnflags and check.py/vprofile.py modeling)
        ns_q1 = {'__name__': 'q1_train_err', 'GAME': 'q1', 'SYM': 'none'}
        exec(compile(core_src, '<_core.py>', 'exec'), ns_q1)
        ns_q1['carve']((-256, -256, 256, 256), 0, 256, 'room', sym=False)
        with self.assertRaises(ValueError):
            ns_q1['train']((-32, -32, 32, 32), 0, 16, [(-32, -32, 0), (-32, -32, 64)], sym=False)

        # check.py also flags Q2 tele_pad fixtures with plinth > 8 (plinth + 8u dmspot > 18u step)
        bad_pad_data = copy.deepcopy(data)
        for fx in bad_pad_data['tele_fixtures']:
            if fx.get('shape') == 'pad':
                fx['plinth'] = 16
        pad_findings = check.check_mechanics(bad_pad_data, game='q2')
        self.assertTrue(any('unwalkable' in f or 'dmspot pad' in f for f in pad_findings), pad_findings)


if __name__ == '__main__':
    unittest.main()
