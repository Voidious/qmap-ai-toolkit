"""Tests for Quake 2 mode profiles (Duel, TDM, FFA, RA2, Instagib, Freeze Tag),
OpenTDM/OpenFFA/OpenRA2/Freeze Tag entity & geometry checks, template RA2 emission,
and Q2 support in qmap/contact.py.

Run from the repository root:
    python3 -m unittest tests/test_q2modes.py -v
"""
import importlib.util
import io
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
QMAP_DIR = REPO_ROOT / 'qmap'
TEMPLATE_DIR = REPO_ROOT / 'template'
TESTS_DIR = REPO_ROOT / 'tests'
for _d in (str(QMAP_DIR), str(TESTS_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import check as mapcheck  # noqa: E402
import contact  # noqa: E402
import q2modes  # noqa: E402

HAS_NUMBA = importlib.util.find_spec('numba') is not None
if HAS_NUMBA:
    import combatprofile  # noqa: E402
    import trace  # noqa: E402
    import vprofile  # noqa: E402
    from test_trace import build_synthetic_q2_world  # noqa: E402


def _write_synthetic_q2_bsp(
    path,
    *,
    rooms,
    world_boxes=(),
    dm_spawns=(),
    player_starts=(),
    intermissions=(),
    extra_ents=(),
    world_keys=None,
    sky_all=False,
    qbism=False,
):
    """Build a self-contained synthetic Q2 IBSP:38 or QBSP:38 map with one or more rooms."""
    wall = 16.0

    def _box(ax, ay, az, bx, by, bz, *, is_sky=False):
        return {
            'mins': (float(ax), float(ay), float(az)),
            'maxs': (float(bx), float(by), float(bz)),
            'contents': trace.CONTENTS_SOLID,
            'texinfo': 1 if is_sky else 0,
        }

    brushes = []
    for room in rooms:
        x0, y0, z0, x1, y1, z1 = [float(v) for v in room]
        brushes.extend([
            _box(x0 - wall, y0 - wall, z0 - wall, x1 + wall, y1 + wall, z0, is_sky=sky_all),
            _box(x0 - wall, y0 - wall, z1, x1 + wall, y1 + wall, z1 + wall, is_sky=sky_all),
            _box(x0 - wall, y0 - wall, z0, x0, y1 + wall, z1, is_sky=sky_all),
            _box(x1, y0 - wall, z0, x1 + wall, y1 + wall, z1, is_sky=sky_all),
            _box(x0, y0 - wall, z0, x1, y0, z1, is_sky=sky_all),
            _box(x0, y1, z0, x1, y1 + wall, z1, is_sky=sky_all),
        ])
    for box in world_boxes:
        if len(box) == 7:
            brushes.append(_box(*box[:6], is_sky=bool(box[6])))
        else:
            brushes.append(_box(*box))

    ws = {'classname': 'worldspawn', 'message': 'Synthetic Q2 Mode Map'}
    if world_keys:
        ws.update(world_keys)

    def _ent_str(kv):
        body = '\n'.join(f'"{k}" "{v}"' for k, v in kv.items())
        return '{\n' + body + '\n}'

    ent_blocks = [_ent_str(ws)]
    for sp in dm_spawns:
        kv = {'classname': 'info_player_deathmatch', 'origin': f'{sp[0]:g} {sp[1]:g} {sp[2]:g}'}
        if len(sp) > 3 and sp[3] is not None:
            kv['arena'] = str(sp[3])
        ent_blocks.append(_ent_str(kv))
    for ps in player_starts:
        ent_blocks.append(_ent_str({'classname': 'info_player_start', 'origin': f'{ps[0]:g} {ps[1]:g} {ps[2]:g}'}))
    for im in intermissions:
        kv = {'classname': 'info_player_intermission', 'origin': im['origin'], 'angles': im.get('angles', '0 0 0')}
        if 'arena' in im and im['arena'] is not None:
            kv['arena'] = str(im['arena'])
        if 'message' in im and im['message'] is not None:
            kv['message'] = str(im['message'])
        ent_blocks.append(_ent_str(kv))
    for raw in extra_ents:
        ent_blocks.append(raw.strip())

    ents_text = '\n'.join(ent_blocks) + '\n\x00'
    texinfos = [('bktex/solid', 0), ('bktex/sky', trace.SURF_SKY)]
    bf = build_synthetic_q2_world(brushes, texinfos=texinfos, entities_text=ents_text, qbism=qbism)
    pathlib.Path(path).write_bytes(bytes(bf._data))
    return pathlib.Path(path)


def _minimal_q2_json_arena(spawns, *, ra2_arenas=None, spawn_meta=None, ra2_default_arena=None):
    """Build a small valid Q2 generator JSON dict (512x512x192 open room) for check/contact tests."""
    C = 16
    nx, ny = 32, 32
    xmin, ymin = 0, 0
    # cols stores SOLID z-intervals: floor slab [-32, 0] + ceiling slab [192, 224], solid walls on border
    cols = [
        [
            [[-32, 224, None]] if (i in (0, nx - 1) or j in (0, ny - 1)) else [[-32, 0, None], [192, 224, None]]
            for j in range(ny)
        ]
        for i in range(nx)
    ]
    theme = [['room' for _ in range(ny)] for _ in range(nx)]
    payload = {
        'game': 'q2',
        'mode': 'arena',
        'C': C, 'XMIN': xmin, 'YMIN': ymin, 'NX': nx, 'NY': ny, 'BOT': -32, 'TOP': 224,
        'cols': cols, 'theme': theme,
        'feet': [], 'stairs': [],
        'spawns': list(spawns),
        'team_spawns': [],
        'player_starts': [(spawns[0][0], spawns[0][1], spawns[0][2], spawns[0][3])] if spawns else [],
        'perches': [], 'items': [], 'item_meta': {},
        'monsters': [], 'triggers': [], 'ambients': [],
        'lights': [], 'labels': [],
        'teleports': [], 'tele_meta': {}, 'tele_dests': {},
        'race_routes': [], 'liquids': [], 'liquid_contents': {},
        'decals': [], 'ramps': [], 'prisms': [], 'movers': [], 'tele_fixtures': [],
        'path_corners': [], 'prism_groups': [], 'sloped_ceils': [],
        'arch_trims': [], 'trusses': [], 'buttresses': [], 'diag_ramps': [], 'clips': [],
        'pushes': [],
    }
    if ra2_arenas is not None:
        payload['ra2_arenas'] = ra2_arenas
    if spawn_meta is not None:
        payload['spawn_meta'] = spawn_meta
    if ra2_default_arena is not None:
        payload['ra2_default_arena'] = ra2_default_arena
    return payload


class TestQ2ModeProfilesAndEntities(unittest.TestCase):
    def test_guide_md_documents_all_six_q2_modes_and_reference_mods(self):
        guide = (REPO_ROOT / 'GUIDE.md').read_text(encoding='utf-8')
        self.assertIn('### Quake 2 mode profiles (Duel, TDM, FFA, RA2, Instagib, Freeze Tag)', guide)
        for token in (
            'OpenTDM', 'OpenFFA', 'OpenRA2', 'Rocket Arena 2',
            'Instagib', 'Freeze Tag', 'dbircsak/freeze-tag-quake2-rerelease',
            'MELEE_DISTANCE = 50u', 'combatprofile.py', 'contact.py', 'qmap/q2modes.py',
        ):
            self.assertIn(token, guide, f'GUIDE.md missing {token!r}')
        self.assertEqual(set(q2modes.MODE_PROFILES.keys()), {'duel', 'tdm', 'ffa', 'ra2', 'instagib', 'freezetag'})

    def test_opentdm_and_openffa_entity_checks(self):
        base_ents = [
            {'classname': 'worldspawn', 'message': 'Test DM'},
            {'classname': 'info_player_start', 'origin': '64 64 24'},
            {'classname': 'info_player_intermission', 'origin': '0 0 128', 'angles': '0 0 0'},
            *[{'classname': 'info_player_deathmatch', 'origin': f'{64 + i * 64} 64 24'} for i in range(8)],
        ]
        for mode in ('duel', 'tdm', 'ffa', 'instagib'):
            r = q2modes.check_mode_entities(base_ents, mode)
            self.assertEqual(r['problems'], [], f'{mode}: {r["problems"]}')
            self.assertEqual(r['warnings'], [], f'{mode}: {r["warnings"]}')

        # Missing info_player_start & weapon_blaster are hard problems; >64 spawns warns
        bad_ents = [
            {'classname': 'worldspawn'},
            {'classname': 'weapon_blaster', 'origin': '64 64 16'},
            *[{'classname': 'info_player_deathmatch', 'origin': f'{i} 0 24'} for i in range(65)],
        ]
        r_bad = q2modes.check_mode_entities(bad_ents, 'tdm')
        self.assertTrue(any('info_player_start' in p for p in r_bad['problems']))
        self.assertTrue(any('weapon_blaster' in p for p in r_bad['problems']))
        self.assertTrue(any('64' in w for w in r_bad['warnings']))

        # Excess DM spawns above recommended band (<=64 cap) warns too
        many_ents = [
            {'classname': 'worldspawn', 'message': 'Crowded Duel'},
            {'classname': 'info_player_start', 'origin': '64 64 24'},
            {'classname': 'info_player_intermission', 'origin': '0 0 128', 'angles': '0 0 0'},
            *[{'classname': 'info_player_deathmatch', 'origin': f'{i * 32} 64 24'} for i in range(14)],
        ]
        r_many = q2modes.check_mode_entities(many_ents, 'duel')
        self.assertEqual(r_many['problems'], [])
        self.assertTrue(any('above recommended 5..8' in w for w in r_many['warnings']), r_many['warnings'])

    def test_ra2_entity_single_arena_fallback_and_multi_arena_validation(self):
        # 1. No `arena` key -> OpenRA2 emulates single arena #1 cleanly
        single_ents = [
            {'classname': 'worldspawn', 'message': 'Plain Q2 Arena'},
            {'classname': 'info_player_start', 'origin': '64 64 24'},
            {'classname': 'info_player_intermission', 'origin': '0 0 128', 'angles': '0 0 0'},
            *[{'classname': 'info_player_deathmatch', 'origin': f'{64 + i * 32} 64 24'} for i in range(8)],
        ]
        r_single = q2modes.check_mode_entities(single_ents, 'ra2')
        self.assertEqual(r_single['problems'], [])
        self.assertEqual(r_single['ra2']['variant'], 'single_arena_emulated')
        self.assertEqual(r_single['ra2']['arena_count'], 1)
        self.assertEqual(r_single['ra2']['arenas'][0]['dm_spawns'], 8)

        # 2. Native multi-arena RA2 map (arenas 1 & 2, worldspawn default=1)
        multi_ents = [
            {'classname': 'worldspawn', 'message': 'Dual RA2', 'arena': '1'},
            {'classname': 'info_player_start', 'origin': '64 64 24'},
            {'classname': 'info_player_intermission', 'origin': '0 0 128', 'angles': '0 0 0', 'arena': '1', 'message': 'Pit'},
            {'classname': 'info_player_intermission', 'origin': '500 0 128', 'angles': '0 0 0', 'arena': '2', 'message': 'Tower'},
            *[{'classname': 'info_player_deathmatch', 'origin': f'{i * 32} 0 24', 'arena': '1'} for i in range(8)],
            *[{'classname': 'info_player_deathmatch', 'origin': f'{500 + i * 32} 0 24', 'arena': '2'} for i in range(8)],
        ]
        r_multi = q2modes.check_mode_entities(multi_ents, 'ra2')
        self.assertEqual(r_multi['problems'], [])
        self.assertEqual(r_multi['warnings'], [])
        self.assertEqual(r_multi['ra2']['variant'], 'multi_arena_native')
        self.assertEqual(r_multi['ra2']['arena_count'], 2)
        self.assertEqual(r_multi['ra2']['default_arena'], 1)

        # 3. Invalid arena keys: out-of-range (>=9), missing message, undeclared spawn arena, bad worldspawn
        broken_ents = [
            {'classname': 'worldspawn', 'arena': '5'},
            {'classname': 'info_player_start', 'origin': '64 64 24'},
            {'classname': 'info_player_intermission', 'origin': '0 0 128', 'arena': '1'},  # missing message
            {'classname': 'info_player_intermission', 'origin': '0 0 128', 'arena': '9', 'message': 'Too High'},
            {'classname': 'info_player_deathmatch', 'origin': '64 64 24', 'arena': '1'},
            {'classname': 'info_player_deathmatch', 'origin': '96 64 24', 'arena': '3'},  # undeclared
            {'classname': 'info_player_deathmatch', 'origin': '128 64 24'},  # missing arena
        ]
        r_bad = q2modes.check_mode_entities(broken_ents, 'ra2')
        joined = '\n'.join(r_bad['problems'])
        self.assertIn('missing non-empty message', joined)
        self.assertIn('invalid arena key', joined)
        self.assertIn('undeclared RA2 arena 3', joined)
        self.assertIn('missing arena key', joined)
        self.assertIn('worldspawn arena key', joined)

        # 4. Gaps in arena numbers (1 and 3, skipping 2) -> rejected by both q2modes and check.py
        gapped_ents = [
            {'classname': 'worldspawn', 'message': 'Gapped RA2', 'arena': '1'},
            {'classname': 'info_player_start', 'origin': '64 64 24'},
            {'classname': 'info_player_intermission', 'origin': '0 0 128', 'arena': '1', 'message': 'One'},
            {'classname': 'info_player_intermission', 'origin': '500 0 128', 'arena': '3', 'message': 'Three'},
            {'classname': 'info_player_deathmatch', 'origin': '32 0 24', 'arena': '1'},
            {'classname': 'info_player_deathmatch', 'origin': '64 0 24', 'arena': '1'},
            {'classname': 'info_player_deathmatch', 'origin': '532 0 24', 'arena': '3'},
            {'classname': 'info_player_deathmatch', 'origin': '564 0 24', 'arena': '3'},
        ]
        r_gap = q2modes.check_mode_entities(gapped_ents, 'ra2')
        self.assertTrue(any('contiguous' in p for p in r_gap['problems']), r_gap['problems'])

        gapped_json = _minimal_q2_json_arena(
            [(64, 64, 0, 0, 's1'), (128, 64, 0, 0, 's2'), (320, 64, 0, 0, 's3'), (384, 64, 0, 0, 's4')],
            ra2_arenas=[
                {'arena': 1, 'message': 'One', 'origin': '64 256 128', 'angles': '0 0 0'},
                {'arena': 3, 'message': 'Three', 'origin': '384 256 128', 'angles': '0 180 0'},
            ],
            spawn_meta={'0': {'arena': 1}, '1': {'arena': 1}, '2': {'arena': 3}, '3': {'arena': 3}},
            ra2_default_arena=1,
        )
        with redirect_stdout(io.StringIO()):
            chk_gap = mapcheck.check_map(gapped_json, game='q2')
        self.assertTrue(any('contiguous' in p for p in chk_gap['problems']), chk_gap['problems'])

    def test_template_ra2_arena_emission_and_check_py_validation(self):
        # Run concatenated template/_core.py + _out.py in Q2 mode with ra2_arena() & spawn(..., arena=...)
        core_src = (TEMPLATE_DIR / '_core.py').read_text(encoding='utf-8')
        out_src = (TEMPLATE_DIR / '_out.py').read_text(encoding='utf-8')
        ns = {'__name__': 'gen_ra2_test'}
        exec(compile(core_src, str(TEMPLATE_DIR / '_core.py'), 'exec'), ns)
        ns['GAME'] = 'q2'
        ns['NAME'] = 'ra2_test'
        ns['TITLE'] = 'RA2 Test'
        ns['SYM'] = 'none'
        ns['XMIN'] = 0
        ns['YMIN'] = 0
        ns['XMAX'] = 512
        ns['YMAX'] = 512
        ns['NX'] = 32
        ns['NY'] = 32
        ns['BOT'] = -32
        ns['TOP'] = 224
        ns['cols'] = [[[[ -32, 224, None ]] for _ in range(32)] for _ in range(32)]
        ns['theme'] = [[None] * 32 for _ in range(32)]
        ns['carve']((16, 16, 496, 496), 0, 192, 'room')
        ns['ra2_arena'](1, 'Main Pit', (256, 256, 128), '15 0 0', default=True)
        ns['spawn'](64, 64, 0, 0, 's1', sym=False, arena=1)
        ns['spawn'](448, 448, 0, 180, 's2', sym=False, arena=1)
        exec(compile(out_src, str(TEMPLATE_DIR / '_out.py'), 'exec'), ns)

        with tempfile.TemporaryDirectory() as td:
            map_path = pathlib.Path(td) / 'ra2_test.map'
            ns['write_map'](str(map_path))
            map_txt = map_path.read_text(encoding='utf-8')
            self.assertIn('"classname" "info_player_intermission"', map_txt)
            self.assertIn('"message" "Main Pit"', map_txt)
            self.assertIn('"arena" "1"', map_txt)

            data = ns['dump_data'](str(map_path))
            self.assertEqual(data['ra2_default_arena'], 1)
            self.assertEqual(len(data['ra2_arenas']), 1)
            self.assertEqual(data['spawn_meta']['0']['arena'], 1)
            with redirect_stdout(io.StringIO()):
                res_ok = mapcheck.check_map(data, game='q2')
            ra2_probs = [p for p in res_ok['problems'] if 'RA2' in p]
            self.assertEqual(ra2_probs, [])

            # Corrupt a spawn's arena to an undeclared ID -> check.py flags it
            data['spawn_meta']['1']['arena'] = 4
            with redirect_stdout(io.StringIO()):
                res_bad = mapcheck.check_map(data, game='q2')
            self.assertTrue(any('undeclared arena 4' in p for p in res_bad['problems']), res_bad['problems'])

    def test_check_py_multi_arena_ra2_connectivity_and_traps_are_per_arena(self):
        # Two completely sealed RA2 arenas in one template map:
        # Arena 1: x in [16, 496], y in [16, 496]; Arena 2: x in [528, 1008], y in [16, 496]
        core_src = (TEMPLATE_DIR / '_core.py').read_text(encoding='utf-8')
        out_src = (TEMPLATE_DIR / '_out.py').read_text(encoding='utf-8')

        def _build_two_arena(*, extra_trap=False, extra_isolated_spawn=False):
            ns = {'__name__': 'gen_ra2_two'}
            exec(compile(core_src, str(TEMPLATE_DIR / '_core.py'), 'exec'), ns)
            ns['GAME'] = 'q2'
            ns['NAME'] = 'ra2_two'
            ns['TITLE'] = 'RA2 Two Arenas'
            ns['SYM'] = 'none'
            ns['XMIN'] = 0
            ns['YMIN'] = 0
            ns['XMAX'] = 1024
            ns['YMAX'] = 512
            ns['NX'] = 64
            ns['NY'] = 32
            ns['BOT'] = -160
            ns['TOP'] = 224
            ns['cols'] = [[[[ -160, 224, None ]] for _ in range(32)] for _ in range(64)]
            ns['theme'] = [[None] * 32 for _ in range(64)]
            ns['carve']((16, 16, 496, 496), 0, 192, 'a1')
            ns['carve']((528, 16, 1008, 496), 0, 192, 'a2')
            if extra_trap:
                # 128u-deep pit inside arena 2 (cannot jump out: Q2 jump = 56u)
                ns['carve']((704, 192, 832, 320), -128, 192, 'a2')
            if extra_isolated_spawn:
                # Tiny sealed pocket carved inside wall space, tagged arena=2
                ns['carve']((528, 400, 624, 496), 0, 192, 'a2')
                ns['fill']((528, 384, 640, 400), 0, 192, None)
                ns['fill']((624, 384, 640, 496), 0, 192, None)
            ns['ra2_arena'](1, 'Arena One', (256, 256, 128), '0 0 0', default=True)
            ns['ra2_arena'](2, 'Arena Two', (768, 256, 128), '0 180 0')
            ns['spawn'](80, 80, 0, 0, 'a1_s1', sym=False, arena=1)
            ns['spawn'](432, 432, 0, 180, 'a1_s2', sym=False, arena=1)
            ns['spawn'](592, 80, 0, 0, 'a2_s1', sym=False, arena=2)
            ns['spawn'](944, 432, 0, 180, 'a2_s2', sym=False, arena=2)
            if extra_isolated_spawn:
                ns['spawn'](576, 448, 0, 0, 'a2_iso', sym=False, arena=2)
            exec(compile(out_src, str(TEMPLATE_DIR / '_out.py'), 'exec'), ns)
            with tempfile.TemporaryDirectory() as td:
                return ns['dump_data'](str(pathlib.Path(td) / 'ra2_two.map'))

        data_ok = _build_two_arena()
        with redirect_stdout(io.StringIO()):
            res_ok = mapcheck.check_map(data_ok, game='q2')
        self.assertEqual(res_ok['problems'], [], res_ok['problems'])
        self.assertEqual(res_ok['traps'], [], res_ok['traps'])

        # An actual pit trap inside arena 2 is still caught
        data_trap = _build_two_arena(extra_trap=True)
        with redirect_stdout(io.StringIO()):
            res_trap = mapcheck.check_map(data_trap, game='q2')
        self.assertGreater(len(res_trap['traps']), 0)

        # An isolated spawn tagged arena=2 is still caught within arena 2
        data_iso = _build_two_arena(extra_isolated_spawn=True)
        with redirect_stdout(io.StringIO()):
            res_iso = mapcheck.check_map(data_iso, game='q2')
        self.assertTrue(
            any('cannot walk to' in p and 'arena 2' in p for p in res_iso['problems']),
            res_iso['problems'],
        )

    def test_contact_py_works_on_q2_generator_json_and_ra2_multi_arena(self):
        spawns = [
            (64, 64, 0, 0, 'a1'), (64, 448, 0, 0, 'a2'),
            (448, 64, 0, 180, 'a3'), (448, 448, 0, 180, 'a4'),
        ]
        # Single-arena Q2 JSON
        data_single = _minimal_q2_json_arena(spawns)
        # Multi-arena RA2 JSON (arena 1 on west wall, arena 2 on east wall)
        data_ra2 = _minimal_q2_json_arena(
            spawns,
            ra2_arenas=[
                {'arena': 1, 'message': 'West', 'origin': '64 256 128', 'angles': '0 0 0'},
                {'arena': 2, 'message': 'East', 'origin': '448 256 128', 'angles': '0 180 0'},
            ],
            spawn_meta={'0': {'arena': 1}, '1': {'arena': 1}, '2': {'arena': 2}, '3': {'arena': 2}},
            ra2_default_arena=1,
        )
        with tempfile.TemporaryDirectory() as td:
            jp1 = pathlib.Path(td) / 'q2_single.json'
            jp2 = pathlib.Path(td) / 'q2_ra2.json'
            jp1.write_text(json.dumps(data_single), encoding='utf-8')
            jp2.write_text(json.dumps(data_ra2), encoding='utf-8')

            r1 = contact.contact_proxy(str(jp1), players=(4,), trials=200, seed=7)
            self.assertEqual(r1['game'], 'q2')
            self.assertEqual(r1['walk_speed'], 300.0)
            self.assertFalse(r1['multi_arena'])
            row = r1['arenas'][0]['rows'][0]
            self.assertGreater(row['median_u'], 300.0)
            self.assertAlmostEqual(row['median_s'], round(row['median_u'] / 300.0, 2), places=2)
            txt1 = contact.format_report(r1)
            self.assertTrue(txt1.startswith('game: q2\n'))
            self.assertIn('at 300 u/s', txt1)

            # Multi-arena grouping reports arena 1 and arena 2 separately
            r2 = contact.contact_proxy(str(jp2), players=(2,), trials=50, seed=7)
            self.assertTrue(r2['multi_arena'])
            self.assertEqual([a['arena'] for a in r2['arenas']], [1, 2])
            self.assertEqual([a['name'] for a in r2['arenas']], ['West', 'East'])

            # CLI subprocess with --arena 2 and --seed
            proc = subprocess.run(
                [sys.executable, str(QMAP_DIR / 'contact.py'), str(jp2), '--arena', '2', '--players', '2', '--trials', '50', '--seed', '7'],
                capture_output=True, text=True, check=True,
            )
            self.assertIn('game: q2', proc.stdout)
            self.assertIn('arena 2 (East)', proc.stdout)

    def test_contact_py_excludes_unreachable_pairs_from_averages(self):
        # Split the 512x512 Q2 room into two completely sealed halves with a solid wall at column i=16 (x in [256, 272]).
        def _split_arena(spawns):
            data = _minimal_q2_json_arena(spawns)
            for j in range(data['NY']):
                data['cols'][16][j] = [[-32, 224, None]]
            return data

        with tempfile.TemporaryDirectory() as td:
            # 1. Mixed reachable + unreachable splits: 2 spawns in West (256u apart) + 1 sealed spawn in East.
            #    With 2 players, ~1/3 of splits pit West vs West (256u) and ~2/3 cross the wall (unreachable).
            jp_mix = pathlib.Path(td) / 'q2_unreach_mix.json'
            jp_mix.write_text(json.dumps(_split_arena([
                (64, 64, 0, 0, 'w1'), (64, 320, 0, 0, 'w2'), (400, 192, 0, 180, 'e1'),
            ])), encoding='utf-8')
            r_mix = contact.contact_proxy(str(jp_mix), players=(2,), trials=200, seed=7)
            row_mix = r_mix['arenas'][0]['rows'][0]
            self.assertGreater(row_mix['unreachable_trials'], 0)
            self.assertLess(row_mix['unreachable_trials'], 200)
            self.assertEqual(row_mix['median_u'], 256.0)
            self.assertEqual(row_mix['mean_u'], 256.0)
            self.assertAlmostEqual(row_mix['median_s'], round(256.0 / 300.0, 2), places=2)
            self.assertAlmostEqual(row_mix['mean_s'], round(256.0 / 300.0, 2), places=2)
            txt_mix = contact.format_report(r_mix)
            self.assertIn(f"[{row_mix['unreachable_trials']}/200 unreachable]", txt_mix)

            # 2. All splits unreachable: 1 spawn in West, 1 spawn in East.
            jp_all = pathlib.Path(td) / 'q2_unreach_all.json'
            jp_all.write_text(json.dumps(_split_arena([
                (64, 192, 0, 0, 'w1'), (400, 192, 0, 180, 'e1'),
            ])), encoding='utf-8')
            r_all = contact.contact_proxy(str(jp_all), players=(2,), trials=50, seed=7)
            row_all = r_all['arenas'][0]['rows'][0]
            self.assertEqual(row_all['unreachable_trials'], 50)
            self.assertEqual(row_all['median_u'], float(contact.UNREACHABLE_DIST))
            self.assertEqual(row_all['mean_u'], float(contact.UNREACHABLE_DIST))
            self.assertIsNone(row_all['median_s'])
            self.assertIsNone(row_all['mean_s'])
            txt_all = contact.format_report(r_all)
            self.assertIn('(unreachable)', txt_all)
            self.assertIn('[50/50 unreachable]', txt_all)


@unittest.skipUnless(HAS_NUMBA, 'numba required for compiled Q2 BSP38 mode checks')
class TestQ2ModesBsp(unittest.TestCase):
    def test_contact_py_works_on_compiled_q2_bsp38_and_multi_arena_ra2(self):
        # Two completely sealed disconnected RA2 arenas in one IBSP:38:
        # Arena 1: x in [-448, -64], y in [-192, 192], z in [0, 192]
        # Arena 2: x in [64, 448],   y in [-192, 192], z in [0, 192]
        with tempfile.TemporaryDirectory() as td:
            for qbism, fname in ((False, 'ra2_ibsp.bsp'), (True, 'ra2_qbsp.bsp')):
                with self.subTest(qbism=qbism):
                    bp = _write_synthetic_q2_bsp(
                        pathlib.Path(td) / fname,
                        rooms=[
                            (-448.0, -192.0, 0.0, -64.0, 192.0, 192.0),
                            (64.0, -192.0, 0.0, 448.0, 192.0, 192.0),
                        ],
                        dm_spawns=[
                            (-384, -128, 24, 1), (-384, 128, 24, 1), (-128, -128, 24, 1), (-128, 128, 24, 1),
                            (128, -128, 24, 2), (128, 128, 24, 2), (384, -128, 24, 2), (384, 128, 24, 2),
                        ],
                        player_starts=[(-384, 0, 24)],
                        intermissions=[
                            {'origin': '-256 0 128', 'angles': '0 0 0', 'arena': 1, 'message': 'West Box'},
                            {'origin': '256 0 128', 'angles': '0 180 0', 'arena': 2, 'message': 'East Box'},
                        ],
                        world_keys={'arena': '1'},
                        qbism=qbism,
                    )
                    res = contact.contact_proxy(str(bp), players=(4,), trials=200, seed=11)
                    self.assertEqual(res['source'], 'bsp')
                    self.assertEqual(res['game'], 'q2')
                    self.assertEqual(res['walk_speed'], 300.0)
                    self.assertTrue(res['multi_arena'])
                    self.assertEqual(len(res['arenas']), 2)
                    for ar in res['arenas']:
                        self.assertEqual(ar['spawns'], 4)
                        row = ar['rows'][0]
                        self.assertLess(row['median_u'], 500.0)
                        self.assertGreater(row['median_u'], 200.0)
                        self.assertIsNotNone(row['median_s'])

                    # Verify q2modes RA2 check passes with zero disconnected pairs and reports per-arena area
                    mres = q2modes.check_q2_mode(str(bp), mode='ra2')
                    self.assertEqual(mres['problems'], [])
                    self.assertEqual(mres['ra2']['arena_count'], 2)
                    self.assertEqual(mres['ra2']['default_arena'], 1)
                    for ar in mres['ra2']['arenas']:
                        self.assertEqual(ar['disconnected_spawn_pairs'], 0)
                        self.assertGreater(ar['floor_area_k'], 100)
                        self.assertLess(ar['floor_area_k'], mres['floor_area_k'])
                    rtxt = q2modes.format_report(mres)
                    self.assertIn('per arena)', rtxt)
                    self.assertIn('floor ', rtxt)

                    # Verify vprofile --check also scopes connectivity & traps per RA2 arena
                    vres = vprofile.profile(str(bp), check_only=True)
                    self.assertEqual(vres['_check']['spawn_pairs_cut'], [])
                    self.assertEqual(vres['_check']['trapped'], [])

    def test_q2modes_ra2_unresolved_off_map_spawns_reported_as_problem(self):
        with tempfile.TemporaryDirectory() as td:
            bp = _write_synthetic_q2_bsp(
                pathlib.Path(td) / 'ra2_offmap.bsp',
                rooms=[(-448.0, -192.0, 0.0, -64.0, 192.0, 192.0)],
                dm_spawns=[
                    (-384, -128, 24, 1), (-128, 128, 24, 1),
                    (300, -100, 24, 2), (350, 100, 24, 2),  # outside any carved room -> 0 resolved
                ],
                player_starts=[(-384, 0, 24)],
                intermissions=[
                    {'origin': '-256 0 128', 'angles': '0 0 0', 'arena': 1, 'message': 'Inside'},
                    {'origin': '300 0 128', 'angles': '0 180 0', 'arena': 2, 'message': 'Void'},
                ],
                world_keys={'arena': '1'},
            )
            mres = q2modes.check_q2_mode(str(bp), mode='ra2')
            a2 = [a for a in mres['ra2']['arenas'] if a['arena'] == 2][0]
            self.assertEqual(a2['resolved_spawns'], 0)
            self.assertEqual(a2['unresolved_spawns'], 2)
            self.assertTrue(
                any('arena 2' in p and 'could not be resolved' in p for p in mres['problems']),
                mres['problems'],
            )

    def test_vprofile_check_catches_intra_arena_cut_spawn_and_trap_on_multi_arena_ra2(self):
        with tempfile.TemporaryDirectory() as td:
            # Arena 1: [-448, -64] x [-192, 192]
            # Arena 2: [64, 448] x [-192, 192] with a sealed closet [64, 224] x [240, 384] holding a cut-off arena-2 spawn
            bp = _write_synthetic_q2_bsp(
                pathlib.Path(td) / 'ra2_bad_a2.bsp',
                rooms=[
                    (-448.0, -192.0, 0.0, -64.0, 192.0, 192.0),
                    (64.0, -192.0, 0.0, 448.0, 192.0, 192.0),
                    (64.0, 240.0, 0.0, 224.0, 384.0, 192.0),
                ],
                dm_spawns=[
                    (-384, -128, 24, 1), (-128, 128, 24, 1),
                    (128, -128, 24, 2), (384, 128, 24, 2),
                    (144, 312, 24, 2),  # sealed off from arena 2's main room
                ],
                player_starts=[(-384, 0, 24)],
                intermissions=[
                    {'origin': '-256 0 128', 'angles': '0 0 0', 'arena': 1, 'message': 'West'},
                    {'origin': '256 0 128', 'angles': '0 180 0', 'arena': 2, 'message': 'East'},
                ],
                world_keys={'arena': '1'},
            )
            vres = vprofile.profile(str(bp), check_only=True)
            self.assertEqual(vres['_check']['spawn_pairs_cut'], [(144, 312, 24)])

    def test_q2modes_instagib_and_opentdm_on_q2_bsp38(self):
        with tempfile.TemporaryDirectory() as td:
            bp = _write_synthetic_q2_bsp(
                pathlib.Path(td) / 'q2_insta.bsp',
                rooms=[(-384.0, -192.0, 0.0, 384.0, 192.0, 192.0)],
                dm_spawns=[
                    (-320, -128, 24), (-320, 128, 24),
                    (320, -128, 24), (320, 128, 24),
                    (0, -128, 24), (0, 128, 24),
                ],
                player_starts=[(-320, 0, 24)],
                intermissions=[{'origin': '0 0 128', 'angles': '0 0 0'}],
            )
            r_duel = q2modes.check_q2_mode(str(bp), mode='duel')
            self.assertEqual(r_duel['game'], 'q2')
            self.assertEqual(r_duel['problems'], [])
            self.assertIn('OpenTDM', r_duel['server_mod'])
            self.assertIsNotNone(r_duel['travel_median_u'])
            vp_duel = vprofile.profile(str(bp))
            self.assertEqual(round(r_duel['travel_median_u']), vp_duel['travel_median'])
            self.assertTrue(any('median travel' in w for w in r_duel['warnings']), r_duel['warnings'])
            self.assertTrue(any('tight median spawn spacing' in w for w in r_duel['warnings']), r_duel['warnings'])

            r_ig = q2modes.check_q2_mode(str(bp), mode='instagib')
            self.assertEqual(r_ig['problems'], [])
            self.assertGreater(r_ig['instagib']['cross_arena_count'], 0)
            self.assertGreater(r_ig['instagib']['spawn_sightlines']['exposed_pairs'], 0)
            txt = q2modes.format_report(r_ig)
            self.assertTrue(txt.startswith('game: q2\n'))
            self.assertIn('instagib rail sightlines:', txt)

            # Direct combatprofile --instagib on Q2 BSP38 prints game: q2 header + rail-only report
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = combatprofile.main([str(bp), '--instagib'])
            self.assertEqual(rc, 0)
            self.assertTrue(buf.getvalue().startswith('game: q2\n'))
            self.assertIn('instagib rail-only sightline report', buf.getvalue())

    def test_q2modes_freezetag_thaw_spots_and_grapple_routes(self):
        # 1. Open solid-wall room: every cell has open thaw space (thaw_spot_share == 1.0,
        #    no_thaw_spot_cells == 0), and non-sky solid walls/floor produce grapple edges.
        # 2. Room with an isolated 32x32 jumpable pillar (48u high -> within Q2 56u jump,
        #    surrounded by > 64u gap from other platforms on top, wait: floor is 48u below so
        #    dz_thaw = 48 - 4 = 44u, sqrt(32^2 + 44^2) = 54.4u > 50u MELEE_DISTANCE!):
        #    anyone frozen on top of that 32x32 pillar has ZERO valid standing thaw spots within 50u!
        # 3. Same open room with all-sky surfaces (`sky_all=True`): grapple_edges drops to 0!
        with tempfile.TemporaryDirectory() as td:
            p_open = _write_synthetic_q2_bsp(
                pathlib.Path(td) / 'ft_open.bsp',
                rooms=[(-384.0, -192.0, 0.0, 384.0, 192.0, 224.0)],
                dm_spawns=[(-320, 0, 24), (320, 0, 24), (0, -128, 24), (0, 128, 24)],
                player_starts=[(-320, 0, 24)],
                intermissions=[{'origin': '0 0 160', 'angles': '0 0 0'}],
            )
            p_pillar = _write_synthetic_q2_bsp(
                pathlib.Path(td) / 'ft_pillar.bsp',
                rooms=[(-384.0, -192.0, 0.0, 384.0, 192.0, 224.0)],
                # Walled 48u x 36u raised sniper cubby at z=48 (reachable by Q2 56u jump):
                # side walls at x <= -24 and x >= 24 confine lateral centers to -8/+8 (16u < 32u);
                # back wall at y=192 & lip at y=156 confine depth to y=152/168 (16u < 32u), while
                # ground cells at y <= 136 (z=0) are >= sqrt(32^2 + 44^2) = 54.4u > 50u MELEE_DISTANCE.
                world_boxes=[
                    (-24.0, 156.0, 0.0, 24.0, 192.0, 48.0),
                    (-64.0, 156.0, 0.0, -24.0, 192.0, 224.0),
                    (24.0, 156.0, 0.0, 64.0, 192.0, 224.0),
                ],
                dm_spawns=[(-320, 0, 24), (320, 0, 24), (0, -128, 24), (0, 64, 24)],
                player_starts=[(-320, 0, 24)],
                intermissions=[{'origin': '0 0 160', 'angles': '0 0 0'}],
            )
            p_sky = _write_synthetic_q2_bsp(
                pathlib.Path(td) / 'ft_sky.bsp',
                rooms=[(-384.0, -192.0, 0.0, 384.0, 192.0, 224.0)],
                dm_spawns=[(-320, 0, 24), (320, 0, 24), (0, -128, 24), (0, 128, 24)],
                player_starts=[(-320, 0, 24)],
                intermissions=[{'origin': '0 0 160', 'angles': '0 0 0'}],
                sky_all=True,
            )

            r_open = q2modes.check_q2_mode(str(p_open), mode='freezetag')
            self.assertEqual(r_open['problems'], [])
            th_open = r_open['freezetag']['thaw']
            gr_open = r_open['freezetag']['grapple']
            self.assertEqual(th_open['thaw_dist_u'], 50.0)
            self.assertEqual(th_open['no_thaw_spot_cells'], 0)
            self.assertEqual(th_open['thaw_spot_share'], 1.0)
            self.assertEqual(th_open['spawns_without_thaw_spot'], 0)
            self.assertEqual(gr_open['tick_rate_hz'], 40.0)
            self.assertEqual(gr_open['hook_pull_speed_u_s'], 2000.0)
            self.assertGreater(gr_open['grapple_edges'], 0)
            self.assertGreater(gr_open['grapple_speedup'], 1.35)
            self.assertLess(gr_open['spawn_grapple_median_s'], gr_open['spawn_walk_median_s'])
            # Direct 40 Hz straight-line pull simulation checks (500u pull ~0.42s, not 1.0s at 500 u/s)
            t_500 = q2modes.freezetag_hook_pull_time(500.0, 500.0)
            t_1000 = q2modes.freezetag_hook_pull_time(1000.0, 1000.0)
            self.assertGreater(t_500, 0.35)
            self.assertLess(t_500, 0.50)
            self.assertGreater(t_1000, t_500)
            self.assertLess(t_1000, 0.80)

            r_pil = q2modes.check_q2_mode(str(p_pillar), mode='freezetag')
            th_pil = r_pil['freezetag']['thaw']
            self.assertGreater(th_pil['no_thaw_spot_cells'], 0)
            self.assertGreater(len(th_pil['no_thaw_clusters']), 0)
            self.assertTrue(any('no standing thaw spot' in w for w in r_pil['warnings']), r_pil['warnings'])

            r_sky = q2modes.check_q2_mode(str(p_sky), mode='freezetag')
            self.assertEqual(r_sky['freezetag']['grapple']['grapple_edges'], 0)
            self.assertTrue(any('0 valid grapple edges' in w for w in r_sky['warnings']), r_sky['warnings'])

            # CLI smoke test + JSON output
            out_json = pathlib.Path(td) / 'ft.json'
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = q2modes.main([str(p_open), '--mode', 'freezetag', '--json', str(out_json)])
            self.assertEqual(rc, 0)
            self.assertTrue(buf.getvalue().startswith('game: q2\n'))
            self.assertIn('freeze tag thaw spots', buf.getvalue())
            self.assertIn('freeze tag grapple', buf.getvalue())
            self.assertEqual(json.loads(out_json.read_text(encoding='utf-8'))['mode'], 'freezetag')

    def test_q2modes_spacing_area_and_travel_warnings_both_directions(self):
        with tempfile.TemporaryDirectory() as td:
            # 1. Small room (384x384 -> ~147k < 1000k) with spawns 128u apart (< 200u min & < 600u median)
            p_small = _write_synthetic_q2_bsp(
                pathlib.Path(td) / 'small.bsp',
                rooms=[(-192.0, -192.0, 0.0, 192.0, 192.0, 192.0)],
                dm_spawns=[
                    (-64, 0, 24), (64, 0, 24),
                    (-64, 128, 24), (64, 128, 24),
                    (0, -128, 24),
                ],
                player_starts=[(-64, 0, 24)],
                intermissions=[{'origin': '0 0 128', 'angles': '0 0 0'}],
            )
            r_small = q2modes.check_q2_mode(str(p_small), mode='duel')
            self.assertTrue(any('tight spawn spacing' in w for w in r_small['warnings']), r_small['warnings'])
            self.assertTrue(any('tight median spawn spacing' in w for w in r_small['warnings']), r_small['warnings'])
            self.assertTrue(any('floor area' in w and 'below recommended' in w for w in r_small['warnings']), r_small['warnings'])
            self.assertTrue(any('median travel' in w and 'below recommended' in w for w in r_small['warnings']), r_small['warnings'])

            # 2. Oversized hall (2880x1024 -> ~2,949k > 2,200k duel max; corner spawns median > 1250u; travel > 1350u?
            #    Use 3200x800 -> area ~2,560k > 2,200k and median travel ~1100u; for travel > 1350u use 3600x768 -> ~2,764k,
            #    average random 1D distance on 3600 is 1200u, median ~1055u; use 4800x512 -> ~2,457k > 2,200k, travel med ~1405u > 1350u!)
            p_big = _write_synthetic_q2_bsp(
                pathlib.Path(td) / 'big.bsp',
                rooms=[(-2400.0, -256.0, 0.0, 2400.0, 256.0, 192.0)],
                dm_spawns=[
                    (-2304, -192, 24), (-2304, 192, 24),
                    (2304, -192, 24), (2304, 192, 24),
                    (0, 0, 24),
                ],
                player_starts=[(0, 0, 24)],
                intermissions=[{'origin': '0 0 128', 'angles': '0 0 0'}],
            )
            r_big = q2modes.check_q2_mode(str(p_big), mode='duel')
            self.assertGreater(r_big['floor_area_k'], 2200)
            self.assertTrue(any('floor area' in w and 'above recommended' in w for w in r_big['warnings']), r_big['warnings'])
            self.assertTrue(any('wide median spawn spacing' in w for w in r_big['warnings']), r_big['warnings'])
            self.assertGreater(r_big['travel_median_u'], 1350.0)
            self.assertTrue(any('median travel' in w and 'above recommended' in w for w in r_big['warnings']), r_big['warnings'])

    def test_q2modes_ra2_unreachable_spawn_within_arena_flagged_as_problem(self):
        with tempfile.TemporaryDirectory() as td:
            # Two spawns tagged arena=1 placed in separate sealed rooms -> mutually unreachable -> problem!
            bp = _write_synthetic_q2_bsp(
                pathlib.Path(td) / 'ra2_unreach.bsp',
                rooms=[
                    (-448.0, -192.0, 0.0, -64.0, 192.0, 192.0),
                    (64.0, -192.0, 0.0, 448.0, 192.0, 192.0),
                ],
                dm_spawns=[
                    (-256, 0, 24, 1), (256, 0, 24, 1),
                ],
                player_starts=[(-256, 0, 24)],
                intermissions=[{'origin': '-256 0 128', 'angles': '0 0 0', 'arena': 1, 'message': 'Split'}],
                world_keys={'arena': '1'},
            )
            mres = q2modes.check_q2_mode(str(bp), mode='ra2')
            a1 = mres['ra2']['arenas'][0]
            self.assertGreater(a1['disconnected_spawn_pairs'], 0)
            self.assertTrue(
                any('arena 1' in p and 'unreachable spawn' in p for p in mres['problems']),
                mres['problems'],
            )

            # One-way drop-in ledge spawn (z=128 dropping to z=0 ground floor): warning naming spawn, NOT a problem
            bp_ledge = _write_synthetic_q2_bsp(
                pathlib.Path(td) / 'ra2_ledge.bsp',
                rooms=[(-384.0, -192.0, 0.0, 384.0, 192.0, 288.0)],
                world_boxes=[(-384.0, -128.0, 0.0, -192.0, 128.0, 128.0)],  # 128u-high drop-in ledge
                dm_spawns=[(192, -128, 24), (192, 128, 24), (-288, 0, 152)],
                player_starts=[(192, 0, 24)],
                intermissions=[{'origin': '0 0 192', 'angles': '0 0 0'}],
            )
            r_ledge = q2modes.check_q2_mode(str(bp_ledge), mode='ra2')
            self.assertEqual(r_ledge['problems'], [], r_ledge['problems'])
            a1_l = r_ledge['ra2']['arenas'][0]
            self.assertEqual(a1_l['disconnected_spawn_pairs'], 0)
            self.assertEqual(len(a1_l['one_way_spawns']), 1)
            self.assertTrue(
                any('one-way ledge spawn' in w and '-288' in w for w in r_ledge['warnings']),
                r_ledge['warnings'],
            )

            # contact.py 2-player mean stays finite and realistic on one-way drop-in ledge spawns
            c_ledge = contact.contact_proxy(str(bp_ledge), players=(2,), trials=200, seed=5)
            row2 = c_ledge['arenas'][0]['rows'][0]
            self.assertEqual(row2['unreachable_trials'], 0)
            self.assertLess(row2['mean_u'], 1500.0)
            self.assertIsNotNone(row2['mean_s'])

    def test_q2modes_freezetag_blocked_spawn_los_wall_and_long_grapple(self):
        with tempfile.TemporaryDirectory() as td:
            # 1. Blocked spawn inside unthawable sniper cubby -> spawns_without_thaw_spot > 0 & hard problem
            p_bspawn = _write_synthetic_q2_bsp(
                pathlib.Path(td) / 'ft_blocked_spawn.bsp',
                rooms=[(-384.0, -192.0, 0.0, 384.0, 192.0, 224.0)],
                world_boxes=[
                    (-24.0, 156.0, 0.0, 24.0, 192.0, 48.0),
                    (-64.0, 156.0, 0.0, -24.0, 192.0, 224.0),
                    (24.0, 156.0, 0.0, 64.0, 192.0, 224.0),
                ],
                dm_spawns=[(-320, 0, 24), (320, 0, 24), (0, 168, 72)],  # (0, 168, 72) sits on z=48 cubby!
                player_starts=[(-320, 0, 24)],
                intermissions=[{'origin': '0 0 160', 'angles': '0 0 0'}],
            )
            r_bs = q2modes.check_q2_mode(str(p_bspawn), mode='freezetag')
            self.assertGreaterEqual(r_bs['freezetag']['thaw']['spawns_without_thaw_spot'], 1)
            self.assertTrue(
                any('lack clear thaw space' in p for p in r_bs['problems']),
                r_bs['problems'],
            )

            # 2. LOS wall rule: two side-by-side narrow raised booths at x=-24 and x=+24 (dx=48u <= 50u
            #    MELEE_DISTANCE) separated by a thin 12u solid divider wall x in [-6, 6]. Without the
            #    MASK_SOLID LOS check each booth would count the other as a thaw spot; with LOS, 0 spots.
            p_los = _write_synthetic_q2_bsp(
                pathlib.Path(td) / 'ft_thaw_los.bsp',
                rooms=[(-384.0, -192.0, 0.0, 384.0, 192.0, 224.0)],
                world_boxes=[
                    (-50.0, 156.0, 0.0, 50.0, 192.0, 48.0),      # raised floor for both booths
                    (-80.0, 156.0, 0.0, -50.0, 192.0, 224.0),    # outer west wall
                    (-6.0, 156.0, 0.0, 6.0, 192.0, 224.0),       # thin 12u solid wall between booths (dx=48u)
                    (50.0, 156.0, 0.0, 80.0, 192.0, 224.0),      # outer east wall
                ],
                dm_spawns=[(-320, 0, 24), (320, 0, 24)],
                player_starts=[(-320, 0, 24)],
                intermissions=[{'origin': '0 0 160', 'angles': '0 0 0'}],
            )
            r_los = q2modes.check_q2_mode(str(p_los), mode='freezetag')
            self.assertGreaterEqual(r_los['freezetag']['thaw']['no_thaw_spot_cells'], 2)

            # 3. Long 896u hall with spawns 800u apart: verifies hook_max_len=1000u (fails if cut to 300u)
            #    and 40 Hz fast pull (800u grapple takes ~1.4s vs ~2.7s walk -> speedup > 1.6x; fails at 500 u/s).
            p_long = _write_synthetic_q2_bsp(
                pathlib.Path(td) / 'ft_long_hook.bsp',
                rooms=[(-448.0, -128.0, 0.0, 448.0, 128.0, 224.0)],
                dm_spawns=[(-400, 0, 24), (400, 0, 24)],
                player_starts=[(-400, 0, 24)],
                intermissions=[{'origin': '0 0 160', 'angles': '0 0 0'}],
            )
            r_long = q2modes.check_q2_mode(str(p_long), mode='freezetag')
            gr_long = r_long['freezetag']['grapple']
            self.assertGreater(gr_long['max_edge_pull_u'], 550.0)
            self.assertLess(gr_long['spawn_grapple_median_s'], 1.75)
            self.assertGreater(gr_long['grapple_speedup'], 1.60)

    def test_q2modes_non_ra2_unresolved_off_map_spawns_reported_as_problem(self):
        with tempfile.TemporaryDirectory() as td:
            bp = _write_synthetic_q2_bsp(
                pathlib.Path(td) / 'duel_offmap.bsp',
                rooms=[(-192.0, -192.0, 0.0, 192.0, 192.0, 192.0)],
                dm_spawns=[
                    (-128, -128, 24), (-128, 128, 24),
                    (128, -128, 24), (128, 128, 24),
                    (800, 800, 24),  # outside any walkable floor -> unresolved
                ],
                player_starts=[(-128, 0, 24)],
                intermissions=[{'origin': '0 0 128', 'angles': '0 0 0'}],
            )
            for mode in ('duel', 'ffa'):
                with self.subTest(mode=mode):
                    res = q2modes.check_q2_mode(str(bp), mode=mode)
                    self.assertEqual(res['unresolved_spawns'], 1)
                    self.assertTrue(
                        any('1 of 5 info_player_deathmatch spawn(s) could not be resolved' in p for p in res['problems']),
                        res['problems'],
                    )

    def test_q2modes_ra2_per_arena_area_travel_and_spacing_warnings(self):
        # Two sealed RA2 arenas exercising all per-arena warning paths in both directions:
        # - Arena 1 ('Small Box'): 384x384 (~147k < 1200k), travel < 850u, spawns 128u apart (< 256u min & < 800u med)
        # - Arena 2 ('Huge Hall'): 4800x640 (~2899k walkable > 2600k), travel > 1350u, end-spawns > 1200u med (min 384u >= 256u)
        with tempfile.TemporaryDirectory() as td:
            bp = _write_synthetic_q2_bsp(
                pathlib.Path(td) / 'ra2_per_arena_warn.bsp',
                rooms=[
                    (-512.0, -192.0, 0.0, -128.0, 192.0, 192.0),
                    (128.0, -320.0, 0.0, 4928.0, 320.0, 192.0),
                ],
                dm_spawns=[
                    (-448, -64, 24, 1), (-320, -64, 24, 1), (-448, 64, 24, 1), (-320, 64, 24, 1),
                    (224, -192, 24, 2), (224, 192, 24, 2), (4832, -192, 24, 2), (4832, 192, 24, 2),
                ],
                player_starts=[(-448, 0, 24)],
                intermissions=[
                    {'origin': '-320 0 128', 'angles': '0 0 0', 'arena': 1, 'message': 'Small Box'},
                    {'origin': '2528 0 128', 'angles': '0 180 0', 'arena': 2, 'message': 'Huge Hall'},
                ],
                world_keys={'arena': '1'},
            )
            res = q2modes.check_q2_mode(str(bp), mode='ra2')
            self.assertEqual(res['problems'], [], res['problems'])
            warns = res['warnings']
            by_num = {ar['arena']: ar for ar in res['ra2']['arenas']}

            # Arena 1: below area, below travel, tight min spacing, tight median spacing
            self.assertLess(by_num[1]['floor_area_k'], 1200)
            self.assertLess(by_num[1]['travel_median_u'], 850.0)
            self.assertLess(by_num[1]['spacing']['min_3d_u'], 256.0)
            self.assertLess(by_num[1]['spacing']['median_3d_u'], 800.0)
            self.assertTrue(any('RA2 arena 1' in w and 'floor area' in w and 'below recommended' in w for w in warns), warns)
            self.assertTrue(any('RA2 arena 1' in w and 'median travel' in w and 'below recommended' in w for w in warns), warns)
            self.assertTrue(any('RA2 arena 1' in w and 'tight spawn spacing' in w for w in warns), warns)
            self.assertTrue(any('RA2 arena 1' in w and 'tight median spawn spacing' in w for w in warns), warns)

            # Arena 2: above area, above travel, wide median spacing (and no tight min spacing warning)
            self.assertGreater(by_num[2]['floor_area_k'], 2600)
            self.assertGreater(by_num[2]['travel_median_u'], 1350.0)
            self.assertGreaterEqual(by_num[2]['spacing']['min_3d_u'], 256.0)
            self.assertGreater(by_num[2]['spacing']['median_3d_u'], 1200.0)
            self.assertTrue(any('RA2 arena 2' in w and 'floor area' in w and 'above recommended' in w for w in warns), warns)
            self.assertTrue(any('RA2 arena 2' in w and 'median travel' in w and 'above recommended' in w for w in warns), warns)
            self.assertTrue(any('RA2 arena 2' in w and 'wide median spawn spacing' in w for w in warns), warns)
            self.assertFalse(any('RA2 arena 2' in w and 'tight spawn spacing' in w for w in warns), warns)


if __name__ == '__main__':
    unittest.main()
