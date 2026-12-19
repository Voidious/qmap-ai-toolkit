"""Self-contained unit & regression tests for Quake 1 SP episodes & hub support:
- template/ hub & episode primitives:
  - player_start2() (info_player_start2), sigil() (item_sigil), trigger_setskill(),
    episode_gate() (func_episodegate), boss_gate() (func_bossgate), optional WAD override
  - wiring_warnings() for trigger_setskill (no .use handler), plan.py hub rendering,
    and collide_cmp.py runtime inventory
- qmap/check.py --mode sp & numba-gated qmap/vprofile.py --check --mode sp:
  - info_player_start2 placement/reachability/monster-overlap checks, trigger_setskill
    blind-pocket exemption, and func_episodegate/func_bossgate mechanics clearance
- qmap/episode.py:
  - init scaffolding (linear & --hub & --shared-wad) producing check-clean SP maps
  - chain & hub validation across JSON, synthetic BSP29/BSP2, and bare maps directories
  - broken trigger_changelevel targets, .bsp suffix, self-loops, orphan maps, dead ends,
    terminal_maps & monster_oldone finales, external_maps allowlist, non-hub cycles
  - hub checks: trigger_setskill messages/core skills, info_player_start2 warning,
    item_sigil / func_episodegate / func_bossgate consistency, duplicate sigils
  - cross-map carry-over vs. pistol-start fallback notes
  - Quake 1 PACK (.pak) binary writer/reader and -game <mod>/maps/ + pak0.pak packaging

Run from the repository root:
    python3 -m unittest discover -s tests -v
"""
import contextlib
import importlib.util
import io
import json
import pathlib
import struct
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
import episode  # noqa: E402
from _helpers import (  # noqa: E402
    _build_and_dump,
    _dump_template_data,
    _entities_by_class,
    _load_sp_template,
    _parse_map_clean,
)
from test_sp_verification import _write_synthetic_sp_bsp  # noqa: E402

HAS_NUMBA = importlib.util.find_spec('numba') is not None
if HAS_NUMBA:
    import vprofile  # noqa: E402


def _make_minimal_bsp(path, ent_text, *, magic=b'\x1d\x00\x00\x00', models=()):
    """Write a minimal valid BSP29/BSP2/BSP2rmq header + LUMP_ENTITIES (+ optional LUMP_MODELS)."""
    ent_bytes = ent_text.encode('latin1') + b'\x00'
    header_size = 4 + 15 * 8
    model_bytes = bytearray()
    for mn, mx in models:
        model_bytes.extend(struct.pack('<6f3f4i3i', mn[0], mn[1], mn[2], mx[0], mx[1], mx[2],
                                       0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0))
    lumps = [(header_size, len(ent_bytes))] + [(0, 0)] * 13 + [
        (header_size + len(ent_bytes), len(model_bytes)) if model_bytes else (0, 0)
    ]
    buf = bytearray(magic)
    for ofs, length in lumps:
        buf.extend(struct.pack('<II', ofs, length))
    buf.extend(ent_bytes)
    buf.extend(model_bytes)
    pathlib.Path(path).write_bytes(buf)


def _ent_str(ents):
    blocks = []
    for e in ents:
        lines = ['{']
        for k, v in e.items():
            lines.append(f'"{k}" "{v}"')
        lines.append('}')
        blocks.append('\n'.join(lines))
    return '\n'.join(blocks) + '\n'


class TestHubAndEpisodePrimitives(unittest.TestCase):
    def test_player_start2_sigil_setskill_gates_and_wad_override(self):
        layout = """
WAD = '../episode.wad'
carve((-512, -320, 512, 320), 0, 224, 'hub', sym=False, primary=True)
player_start(-384, 0, 0, 0)
player_start2(0, 0, 0, 90)
trigger_setskill((-256, -240, -192, -144), 0, 128, 'easy')
trigger_setskill((-256, -48, -192, 48), 0, 128, 1)
trigger_setskill((-256, 144, -192, 240), 0, 128, 'hard')
trigger_setskill((-128, 144, -64, 240), 0, 128, 'nightmare')
episode_gate((256, -96, 272, 96), 0, 128, episode=1, tex='bk_trim')
episode_gate((256, 128, 272, 224), 0, 128, episode=('e2', 3), tex='bk_trim')
boss_gate((256, -224, 272, -128), 0, 128, tex='bk_trim')
sigil(1, -64, -128, 0)
sigil('e4', -64, 128, 0, target='after_sigil')
trigger_relay(0, 128, 64, targetname='after_sigil', message='Rune collected!')
trigger_changelevel((352, -64, 432, 64), 0, 128, 'ep1m1')
"""
        with tempfile.TemporaryDirectory() as td:
            ns = _load_sp_template(layout_src=layout)
            mp, jp, data = _build_and_dump(ns, td)
            self.assertEqual(data['wiring_warnings'], [])
            self.assertEqual(check.check_mechanics(data), [])
            _, warns, _ = _parse_map_clean(mp)
            self.assertEqual(warns, [])

            ents = _entities_by_class(mp)
            self.assertEqual(ents['worldspawn'][0][1]['wad'], '../episode.wad')
            self.assertEqual(ents['info_player_start2'][0][1]['origin'], '0 0 24')
            self.assertEqual(ents['info_player_start2'][0][1]['angle'], '90')
            self.assertEqual(data['player_start2'], [0, 0, 0, 90])

            ss_msgs = sorted(kv['message'] for _, kv in ents['trigger_setskill'])
            self.assertEqual(ss_msgs, ['0', '1', '2', '3'])

            ep_sfs = sorted(int(kv['spawnflags']) for _, kv in ents['func_episodegate'])
            self.assertEqual(ep_sfs, [1, 2 | 4])
            self.assertEqual(len(ents['func_bossgate']), 1)
            self.assertNotIn('spawnflags', ents['func_bossgate'][0][1])

            sigils = sorted((int(kv['spawnflags']), kv['origin']) for _, kv in ents['item_sigil'])
            self.assertEqual(sigils, [(1, '-64 -128 32'), (8, '-64 128 32')])

            # collide_cmp runtime inventory tracks hub entities
            rt = collide_cmp.runtime_entities(mp)
            rt_classes = {rec[0] for rec in rt}
            self.assertTrue({'func_episodegate', 'func_bossgate', 'trigger_setskill', 'item_sigil'} <= rt_classes)

            # check.py --mode sp passes cleanly with hub entities
            res = check.check_map(data, quiet=True, mode='sp')
            self.assertEqual(res['sp_problems'], [])
            self.assertEqual(res['monster_problems'], [])

            # plan.py renders hub entities (player_start2, trigger_setskill, item_sigil) cleanly
            if importlib.util.find_spec('matplotlib') is not None:
                png = pathlib.Path(td) / 'hub_plan.png'
                subprocess.run(
                    [sys.executable, str(TEMPLATE_DIR / 'plan.py'), str(jp), str(png), 'Start Hub'],
                    check=True, capture_output=True, text=True,
                )
                self.assertTrue(png.is_file() and png.stat().st_size > 0)

    def test_hub_primitive_validation_guards(self):
        ns = _load_sp_template(layout_src="carve((-256,-256,256,256),0,256,'r',sym=False)")
        ns['player_start2'](0, 0, 0, 0)
        with self.assertRaises(ValueError):
            ns['player_start2'](64, 0, 0, 0)  # duplicate
        with self.assertRaises(ValueError):
            ns['sigil'](5, 0, 0, 0)
        with self.assertRaises(ValueError):
            ns['sigil'](True, 0, 0, 0)
        with self.assertRaises(ValueError):
            ns['sigil'](1, 0, 0, 0, spawnflags=2)
        with self.assertRaises(ValueError):
            ns['trigger_setskill']((-64, -64, 64, 64), 0, 128, 4)
        with self.assertRaises(ValueError):
            ns['trigger_setskill']((-64, -64, 64, 64), 0, 128, True)
        with self.assertRaises(TypeError):
            ns['trigger_setskill']((-64, -64, 64, 64), 0, 128, 1, target='x')
        with self.assertRaises(ValueError):
            ns['episode_gate']((0, -32, 16, 32), 0, 128, episode=0)
        with self.assertRaises(ValueError):
            ns['episode_gate']((0, -32, 16, 32), 0, 128, episode=1, spawnflags=2)
        with self.assertRaises(ValueError):
            ns['boss_gate']((0, -32, 16, 32), 0, 128, spawnflags=1)

    def test_trigger_setskill_wiring_no_use_and_killtarget_allowed(self):
        layout = """
carve((-256, -256, 256, 256), 0, 256, 'r', sym=False)
trigger_setskill((-128, -64, -64, 64), 0, 128, 'hard', targetname='bad_use')
trigger_once((-192, -64, -128, 64), 0, 128, target='bad_use')
trigger_setskill((64, -64, 128, 64), 0, 128, 'easy', targetname='ok_kill')
trigger_once((0, -64, 64, 64), 0, 128, killtarget='ok_kill')
"""
        ns = _load_sp_template(layout_src=layout, bounds='auto')
        data = _dump_template_data(ns)
        self.assertEqual(len(data['wiring_warnings']), 1)
        self.assertIn('bad_use', data['wiring_warnings'][0])
        self.assertIn('.use handler', data['wiring_warnings'][0])


class TestHubVerification(unittest.TestCase):
    def test_check_sp_flags_trapped_start2_and_solid_gate(self):
        layout = """
carve((-384, -192, 192, 192), 0, 192, 'main', sym=False, primary=True)
carve((320, -128, 512, 128), 0, 192, 'isolated', sym=False)
player_start(-256, 0, 0, 0)
player_start2(416, 0, 0, 180)
episode_gate((-384, 176, -320, 224), 0, 128, episode=1, tex='bk_trim')
trigger_changelevel((64, -64, 128, 64), 0, 128, 'ep1m1')
"""
        ns = _load_sp_template(layout_src=layout, bounds='auto')
        data = _dump_template_data(ns)
        res = check.check_map(data, quiet=True, mode='sp')
        self.assertTrue(any('player_start2' in p and 'cannot reach trigger_changelevel' in p for p in res['sp_problems']))
        mech = check.check_mechanics(data)
        self.assertTrue(any('func_episodegate' in m and 'gate brush' in m for m in mech))

    def test_check_sp_skill_alcove_not_blind_pocket_and_start2_monster_overlap(self):
        layout = """
carve((-384, -256, 384, 256), 0, 192, 'hub', sym=False, primary=True)
carve((-128, 256, 128, 512), 0, 192, 'skill_alcove', sym=False)
player_start(-256, 0, 0, 0)
player_start2(0, 0, 0, 0)
trigger_setskill((-64, 416, 64, 496), 0, 128, 'nightmare')
monster('monster_knight', 0, 0, 0)
trigger_changelevel((256, -64, 336, 64), 0, 128, 'ep1m1')
"""
        ns = _load_sp_template(layout_src=layout, bounds='auto')
        data = _dump_template_data(ns)
        res = check.check_map(data, quiet=True, mode='sp')
        self.assertEqual(res['sp_problems'], [])
        self.assertTrue(any('overlaps player_start2' in p for p in res['monster_problems']))

    @unittest.skipUnless(HAS_NUMBA, 'numba not installed')
    def test_vprofile_sp_validates_start2_and_trigger_setskill(self):
        with tempfile.TemporaryDirectory() as td:
            bsp_ok = pathlib.Path(td) / 'hub_ok.bsp'
            _write_synthetic_sp_bsp(
                bsp_ok,
                room=(0.0, 0.0, 0.0, 768.0, 512.0, 256.0),
                submodels=[
                    {'classname': 'trigger_setskill', 'box': (128, 384, 0, 256, 480, 128), 'keys': {'message': '2'}},
                    {'classname': 'func_episodegate', 'box': (512, 192, 0, 528, 320, 128), 'keys': {'spawnflags': '1'}},
                    {'classname': 'trigger_changelevel', 'box': (608, 192, 0, 704, 320, 128), 'keys': {'map': 'ep1m1'}},
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 256 24', 'angle': '0'},
                    {'classname': 'info_player_start2', 'origin': '288 256 24', 'angle': '0'},
                ],
            )
            res = vprofile.profile(str(bsp_ok), mode='sp', map_json=False, check_only=True)
            chk = res['_check']
            self.assertEqual(chk['sp_problems'], [])
            self.assertEqual(chk['sp_wiring_warnings'], [])

            # Trapped info_player_start2 behind a solid partition wall is caught
            bsp_bad = pathlib.Path(td) / 'hub_bad.bsp'
            _write_synthetic_sp_bsp(
                bsp_bad,
                room=(0.0, 0.0, 0.0, 768.0, 512.0, 256.0),
                world_boxes=[(384.0, 0.0, 0.0, 416.0, 512.0, 256.0)],
                submodels=[
                    {'classname': 'trigger_changelevel', 'box': (224, 192, 0, 320, 320, 128), 'keys': {'map': 'ep1m1'}},
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 256 24', 'angle': '0'},
                    {'classname': 'info_player_start2', 'origin': '576 256 24', 'angle': '180'},
                ],
            )
            res2 = vprofile.profile(str(bsp_bad), mode='sp', map_json=False, check_only=True)
            chk2 = res2['_check']
            self.assertTrue(any('info_player_start2' in p and 'cannot reach trigger_changelevel' in p for p in chk2['sp_problems']))

    def test_check_sp_models_bossgate_and_episodegate_reachability(self):
        # 1. boss_gate across the sole hub portal traps fresh New Game (serverflags=0)
        layout_boss_trap = """
carve((-384, -256, 384, 256), 0, 192, 'hub', sym=False, primary=True)
carve((384, -96, 512, 96), 0, 160, 'portal', sym=False)
player_start(-256, 0, 0, 0)
player_start2(0, 0, 0, 0)
boss_gate((384, -96, 400, 96), 0, 160, tex='bk_trim')
trigger_changelevel((432, -64, 496, 64), 0, 128, 'ep1m1')
"""
        # 2. episode_gate(1) across the sole hub portal traps returning player_start2 with E1 rune
        layout_ep1_trap = """
carve((-384, -256, 384, 256), 0, 192, 'hub', sym=False, primary=True)
carve((384, -96, 512, 96), 0, 160, 'portal', sym=False)
player_start(-256, 0, 0, 0)
player_start2(0, 0, 0, 0)
episode_gate((384, -96, 400, 96), 0, 160, episode=1, tex='bk_trim')
trigger_changelevel((432, -64, 496, 64), 0, 128, 'ep1m1')
"""
        # 3. Broken 2-episode hub: every portal is gated (E1 and E2), so serverflags=3 softlocks
        layout_2ep_all_gated_trap = """
carve((-384, -256, 384, 256), 0, 192, 'hub', sym=False, primary=True)
carve((384, -224, 512, -64), 0, 160, 'p1', sym=False)
carve((384, 64, 512, 224), 0, 160, 'p2', sym=False)
player_start(-256, 0, 0, 0)
player_start2(0, 0, 0, 0)
episode_gate((384, -224, 400, -64), 0, 160, episode=1, tex='bk_trim')
trigger_changelevel((432, -192, 496, -96), 0, 128, 'e1m1')
episode_gate((384, 64, 400, 224), 0, 160, episode=2, tex='bk_trim')
trigger_changelevel((432, 96, 496, 192), 0, 128, 'e2m1')
"""
        # 4. Valid 2-episode hub: E1 & E2 gated plus an ungated replay/finale portal stays open at serverflags=3
        layout_2ep_ok = layout_2ep_all_gated_trap + """
carve((-96, 256, 96, 384), 0, 160, 'pfree', sym=False)
trigger_changelevel((-64, 304, 64, 368), 0, 128, 'bonus')
"""
        # 5. Valid 4-episode hub with boss_gate guarding the 'end' portal
        layout_4ep_ok = """
carve((-384, -384, 384, 384), 0, 192, 'hub', sym=False, primary=True)
carve((384, -352, 512, -224), 0, 160, 'p1', sym=False)
carve((384, -160, 512, -32), 0, 160, 'p2', sym=False)
carve((384, 32, 512, 160), 0, 160, 'p3', sym=False)
carve((384, 224, 512, 352), 0, 160, 'p4', sym=False)
carve((-96, 384, 96, 512), 0, 160, 'pend', sym=False)
player_start(-256, 0, 0, 0)
player_start2(0, 0, 0, 0)
episode_gate((384, -352, 400, -224), 0, 160, episode=1, tex='bk_trim')
trigger_changelevel((432, -320, 496, -256), 0, 128, 'e1m1')
episode_gate((384, -160, 400, -32), 0, 160, episode=2, tex='bk_trim')
trigger_changelevel((432, -128, 496, -64), 0, 128, 'e2m1')
episode_gate((384, 32, 400, 160), 0, 160, episode=3, tex='bk_trim')
trigger_changelevel((432, 64, 496, 128), 0, 128, 'e3m1')
episode_gate((384, 224, 400, 352), 0, 160, episode=4, tex='bk_trim')
trigger_changelevel((432, 256, 496, 320), 0, 128, 'e4m1')
boss_gate((-96, 384, 96, 400), 0, 160, tex='bk_trim')
trigger_changelevel((-64, 432, 64, 496), 0, 128, 'end')
"""
        # 6. Broken 4-episode hub: boss_gate opens on 4 runes, but has no exit behind it
        layout_4ep_broken_end = layout_4ep_ok.replace(
            "trigger_changelevel((-64, 432, 64, 496), 0, 128, 'end')\n", ""
        )
        # 7. Broken 4-episode hub: E4 portal accidentally checks E1 too, softlocking at E1+E2+E3 (serverflags=7)
        layout_4ep_3rune_trap = layout_4ep_ok.replace(
            "episode_gate((384, 224, 400, 352), 0, 160, episode=4, tex='bk_trim')",
            "episode_gate((384, 224, 400, 352), 0, 160, episode=(1, 4), tex='bk_trim')",
        )
        for name, src in (
            ('boss_trap', layout_boss_trap),
            ('ep1_trap', layout_ep1_trap),
            ('ep2_trap', layout_2ep_all_gated_trap),
            ('ep2_ok', layout_2ep_ok),
            ('ep4_ok', layout_4ep_ok),
            ('ep4_bad', layout_4ep_broken_end),
            ('ep4_3rune_trap', layout_4ep_3rune_trap),
        ):
            ns = _load_sp_template(layout_src=src, bounds='auto')
            data = _dump_template_data(ns)
            res = check.check_map(data, quiet=True, mode='sp')
            if name == 'boss_trap':
                self.assertTrue(any('unreachable from player_start' in p and 'func_bossgate' in p for p in res['sp_problems']), res['sp_problems'])
            elif name == 'ep1_trap':
                self.assertTrue(any('E1 rune' in p and 'func_episodegate' in p for p in res['sp_problems']), res['sp_problems'])
            elif name == 'ep2_trap':
                self.assertTrue(any('E1+E2 runes' in p and 'func_episodegate' in p for p in res['sp_problems']), res['sp_problems'])
            elif name in ('ep2_ok', 'ep4_ok'):
                self.assertEqual(res['sp_problems'], [], f'{name}: {res["sp_problems"]}')
            elif name == 'ep4_bad':
                self.assertTrue(any('all 4 runes' in p and 'func_bossgate' in p for p in res['sp_problems']), res['sp_problems'])
            elif name == 'ep4_3rune_trap':
                self.assertTrue(any('E1+E2+E3 runes' in p and 'func_episodegate' in p for p in res['sp_problems']), res['sp_problems'])

    @unittest.skipUnless(HAS_NUMBA, 'numba not installed')
    def test_vprofile_sp_models_bossgate_and_episodegate_reachability(self):
        # Room (0..768, 0..512, 0..256) split at x=512 with a 128u doorway (y=192..320)
        wall_split = [
            (512.0, 0.0, 0.0, 528.0, 192.0, 256.0),
            (512.0, 320.0, 0.0, 528.0, 512.0, 256.0),
        ]
        # Two separate doorways at x=512: y=64..192 and y=320..448
        wall_two_doors = [
            (512.0, 0.0, 0.0, 528.0, 64.0, 256.0),
            (512.0, 192.0, 0.0, 528.0, 320.0, 256.0),
            (512.0, 448.0, 0.0, 528.0, 512.0, 256.0),
            (528.0, 240.0, 0.0, 768.0, 272.0, 256.0),  # divider between portal alcoves
        ]
        with tempfile.TemporaryDirectory() as td:
            # 1. func_bossgate across sole portal traps fresh New Game (serverflags=0)
            bsp_boss = pathlib.Path(td) / 'hub_boss_trap.bsp'
            _write_synthetic_sp_bsp(
                bsp_boss,
                room=(0.0, 0.0, 0.0, 768.0, 512.0, 256.0),
                world_boxes=wall_split,
                submodels=[
                    {'classname': 'func_bossgate', 'box': (512, 192, 0, 528, 320, 256)},
                    {'classname': 'trigger_changelevel', 'box': (608, 192, 0, 704, 320, 128), 'keys': {'map': 'ep1m1'}},
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 256 24', 'angle': '0'},
                    {'classname': 'info_player_start2', 'origin': '288 256 24', 'angle': '0'},
                ],
            )
            chk_boss = vprofile.profile(str(bsp_boss), mode='sp', map_json=False, check_only=True)['_check']
            self.assertTrue(any('unreachable from info_player_start' in p and 'func_bossgate' in p for p in chk_boss['sp_problems']), chk_boss['sp_problems'])

            # 2. func_episodegate(1) across sole portal traps info_player_start2 on E1 return
            bsp_ep1 = pathlib.Path(td) / 'hub_ep1_trap.bsp'
            _write_synthetic_sp_bsp(
                bsp_ep1,
                room=(0.0, 0.0, 0.0, 768.0, 512.0, 256.0),
                world_boxes=wall_split,
                submodels=[
                    {'classname': 'func_episodegate', 'box': (512, 192, 0, 528, 320, 256), 'keys': {'spawnflags': '1'}},
                    {'classname': 'trigger_changelevel', 'box': (608, 192, 0, 704, 320, 128), 'keys': {'map': 'ep1m1'}},
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 256 24', 'angle': '0'},
                    {'classname': 'info_player_start2', 'origin': '288 256 24', 'angle': '0'},
                ],
            )
            chk_ep1 = vprofile.profile(str(bsp_ep1), mode='sp', map_json=False, check_only=True)['_check']
            self.assertTrue(any('E1 rune' in p and 'func_episodegate' in p for p in chk_ep1['sp_problems']), chk_ep1['sp_problems'])

            # 3. Broken 2-episode hub: every portal is gated (E1 & E2), softlocking once serverflags=3
            bsp_2ep_trap = pathlib.Path(td) / 'hub_2ep_trap.bsp'
            _write_synthetic_sp_bsp(
                bsp_2ep_trap,
                room=(0.0, 0.0, 0.0, 768.0, 512.0, 256.0),
                world_boxes=wall_two_doors,
                submodels=[
                    {'classname': 'func_episodegate', 'box': (512, 64, 0, 528, 192, 256), 'keys': {'spawnflags': '1'}},
                    {'classname': 'trigger_changelevel', 'box': (608, 64, 0, 704, 192, 128), 'keys': {'map': 'e1m1'}},
                    {'classname': 'func_episodegate', 'box': (512, 320, 0, 528, 448, 256), 'keys': {'spawnflags': '2'}},
                    {'classname': 'trigger_changelevel', 'box': (608, 320, 0, 704, 448, 128), 'keys': {'map': 'e2m1'}},
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 256 24', 'angle': '0'},
                    {'classname': 'info_player_start2', 'origin': '288 256 24', 'angle': '0'},
                ],
            )
            chk_2ep_trap = vprofile.profile(str(bsp_2ep_trap), mode='sp', map_json=False, check_only=True)['_check']
            self.assertTrue(any('E1+E2 runes' in p and 'func_episodegate' in p for p in chk_2ep_trap['sp_problems']), chk_2ep_trap['sp_problems'])

            # 4. Valid 2-episode hub: E1 & E2 gated plus an ungated replay portal stays open at serverflags=3
            bsp_2ep_ok = pathlib.Path(td) / 'hub_2ep_ok.bsp'
            _write_synthetic_sp_bsp(
                bsp_2ep_ok,
                room=(0.0, 0.0, 0.0, 768.0, 512.0, 256.0),
                world_boxes=wall_two_doors,
                submodels=[
                    {'classname': 'func_episodegate', 'box': (512, 64, 0, 528, 192, 256), 'keys': {'spawnflags': '1'}},
                    {'classname': 'trigger_changelevel', 'box': (608, 64, 0, 704, 192, 128), 'keys': {'map': 'e1m1'}},
                    {'classname': 'func_episodegate', 'box': (512, 320, 0, 528, 448, 256), 'keys': {'spawnflags': '2'}},
                    {'classname': 'trigger_changelevel', 'box': (608, 320, 0, 704, 448, 128), 'keys': {'map': 'e2m1'}},
                    {'classname': 'trigger_changelevel', 'box': (256, 384, 0, 352, 480, 128), 'keys': {'map': 'bonus'}},
                ],
                point_ents=[
                    {'classname': 'info_player_start', 'origin': '96 256 24', 'angle': '0'},
                    {'classname': 'info_player_start2', 'origin': '288 256 24', 'angle': '0'},
                ],
            )
            chk_2ep_ok = vprofile.profile(str(bsp_2ep_ok), mode='sp', map_json=False, check_only=True)['_check']
            self.assertEqual(chk_2ep_ok['sp_problems'], [], chk_2ep_ok['sp_problems'])

            # 5-7. 4-episode hub with func_bossgate: valid, broken all-4-runes finale, and 3-rune subset trap
            # Compact room (0..512, 0..384, 0..128): east wall (x=352..368) has 4 isolated 64u alcoves
            # (y=16..80, 112..176, 208..272, 304..368); west wall (x=144..160) has the func_bossgate doorway (y=144..240).
            room_4ep = (0.0, 0.0, 0.0, 512.0, 384.0, 128.0)
            wall_four_doors = [
                (352.0, 0.0, 0.0, 512.0, 16.0, 128.0),
                (352.0, 80.0, 0.0, 512.0, 112.0, 128.0),
                (352.0, 176.0, 0.0, 512.0, 208.0, 128.0),
                (352.0, 272.0, 0.0, 512.0, 304.0, 128.0),
                (352.0, 368.0, 0.0, 512.0, 384.0, 128.0),
                (144.0, 0.0, 0.0, 160.0, 144.0, 128.0),
                (144.0, 240.0, 0.0, 160.0, 384.0, 128.0),
            ]
            spawns_4ep = [
                {'classname': 'info_player_start', 'origin': '224 144 24', 'angle': '0'},
                {'classname': 'info_player_start2', 'origin': '256 240 24', 'angle': '0'},
            ]
            submodels_4ep_base = [
                {'classname': 'func_episodegate', 'box': (352, 16, 0, 368, 80, 128), 'keys': {'spawnflags': '1'}},
                {'classname': 'trigger_changelevel', 'box': (400, 16, 0, 480, 80, 96), 'keys': {'map': 'e1m1'}},
                {'classname': 'func_episodegate', 'box': (352, 112, 0, 368, 176, 128), 'keys': {'spawnflags': '2'}},
                {'classname': 'trigger_changelevel', 'box': (400, 112, 0, 480, 176, 96), 'keys': {'map': 'e2m1'}},
                {'classname': 'func_episodegate', 'box': (352, 208, 0, 368, 272, 128), 'keys': {'spawnflags': '4'}},
                {'classname': 'trigger_changelevel', 'box': (400, 208, 0, 480, 272, 96), 'keys': {'map': 'e3m1'}},
                {'classname': 'func_episodegate', 'box': (352, 304, 0, 368, 368, 128), 'keys': {'spawnflags': '8'}},
                {'classname': 'trigger_changelevel', 'box': (400, 304, 0, 480, 368, 96), 'keys': {'map': 'e4m1'}},
                {'classname': 'func_bossgate', 'box': (144, 144, 0, 160, 240, 128)},
            ]
            end_portal = {'classname': 'trigger_changelevel', 'box': (32, 160, 0, 112, 224, 96), 'keys': {'map': 'end'}}

            # 5. Valid 4-episode hub with func_bossgate guarding the 'end' portal
            bsp_4ep_ok = pathlib.Path(td) / 'hub_4ep_ok.bsp'
            _write_synthetic_sp_bsp(
                bsp_4ep_ok,
                room=room_4ep,
                world_boxes=wall_four_doors,
                submodels=submodels_4ep_base + [end_portal],
                point_ents=spawns_4ep,
            )
            chk_4ep_ok = vprofile.profile(str(bsp_4ep_ok), mode='sp', map_json=False, check_only=True)['_check']
            self.assertEqual(chk_4ep_ok['sp_problems'], [], chk_4ep_ok['sp_problems'])

            # 6. Broken 4-episode hub: func_bossgate opens at 4 runes, but has no exit behind it
            bsp_4ep_bad = pathlib.Path(td) / 'hub_4ep_bad.bsp'
            _write_synthetic_sp_bsp(
                bsp_4ep_bad,
                room=room_4ep,
                world_boxes=wall_four_doors,
                submodels=submodels_4ep_base,
                point_ents=spawns_4ep,
            )
            chk_4ep_bad = vprofile.profile(str(bsp_4ep_bad), mode='sp', map_json=False, check_only=True)['_check']
            self.assertTrue(any('all 4 runes' in p and 'func_bossgate' in p for p in chk_4ep_bad['sp_problems']), chk_4ep_bad['sp_problems'])

            # 7. Broken 4-episode hub: E4 portal checks E1 too (spawnflags=9), softlocking at E1+E2+E3 (serverflags=7)
            submodels_4ep_3rune_trap = [
                dict(sm, keys={'spawnflags': '9'}) if sm.get('keys', {}).get('spawnflags') == '8' else sm
                for sm in submodels_4ep_base
            ] + [end_portal]
            bsp_4ep_3rune = pathlib.Path(td) / 'hub_4ep_3rune_trap.bsp'
            _write_synthetic_sp_bsp(
                bsp_4ep_3rune,
                room=room_4ep,
                world_boxes=wall_four_doors,
                submodels=submodels_4ep_3rune_trap,
                point_ents=spawns_4ep,
            )
            chk_4ep_3rune = vprofile.profile(str(bsp_4ep_3rune), mode='sp', map_json=False, check_only=True)['_check']
            self.assertTrue(any('E1+E2+E3 runes' in p and 'func_episodegate' in p for p in chk_4ep_3rune['sp_problems']), chk_4ep_3rune['sp_problems'])


class TestEpisodeScaffoldingAndValidation(unittest.TestCase):
    def _run_gen(self, map_dir):
        parts = ['_core.py', '_layout.py', '_itemh.py', '_items.py', '_out.py']
        gen = map_dir / 'gen_map.py'
        gen.write_text(''.join((map_dir / p).read_text(encoding='utf-8') for p in parts), encoding='utf-8')
        subprocess.run([sys.executable, str(gen), str(map_dir)], check=True, capture_output=True, text=True)

    def test_init_hub_episode_builds_and_validates_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            ep_dir = pathlib.Path(td) / 'my_ep'
            mp = episode.init_episode(ep_dir, mod='my_ep', map_names=['ep1m1', 'ep1m2'], hub=True, worldtype=0)
            self.assertTrue(mp.is_file())
            self.assertTrue((ep_dir / 'build_episode.sh').is_file())

            for m in ('start', 'ep1m1', 'ep1m2'):
                mdir = ep_dir / m
                self._run_gen(mdir)
                data = json.loads((mdir / f'{m}.json').read_text(encoding='utf-8'))
                res = check.check_map(data, quiet=True, mode='sp')
                self.assertEqual(res['sp_problems'], [], f'{m} sp_problems: {res["sp_problems"]}')
                self.assertEqual(check.check_mechanics(data), [], f'{m} mechanics')
                self.assertEqual(data['wiring_warnings'], [], f'{m} wiring')
                if m == 'start':
                    self.assertGreaterEqual(len(data['spawns']), 1)
                    ents = _entities_by_class(mdir / 'start.map')
                    self.assertGreaterEqual(len(ents.get('info_player_deathmatch', ())), 1)
                    res_dm = check.check_map(data, quiet=True)
                    self.assertEqual(res_dm['problems'], [], f'start dm problems: {res_dm["problems"]}')

            rep = episode.check_episode(mp, source='json')
            self.assertEqual(rep['problems'], [])
            self.assertEqual(rep['warnings'], [])
            self.assertEqual(rep['reachable'], ['start', 'ep1m1', 'ep1m2'])
            self.assertEqual(rep['unreachable'], [])
            start_rep = next(m for m in rep['maps'] if m['name'] == 'start')
            self.assertGreaterEqual(start_rep['dm_count'], 1)

    def test_init_linear_shared_wad_episode(self):
        with tempfile.TemporaryDirectory() as td:
            ep_dir = pathlib.Path(td) / 'lin_ep'
            mp = episode.init_episode(ep_dir, mod='lin_ep', map_names=['m1', 'm2'], hub=False, shared_wad=True)
            for m in ('m1', 'm2'):
                mdir = ep_dir / m
                self._run_gen(mdir)
                ents = _entities_by_class(mdir / f'{m}.map')
                self.assertEqual(ents['worldspawn'][0][1]['wad'], '../episode.wad')
            rep = episode.check_episode(mp, source='json')
            self.assertEqual(rep['problems'], [])
            self.assertEqual(rep['warnings'], [])
            self.assertIn(('m2', 'start', True), rep['edges'])

    def test_chain_and_hub_error_and_warning_detection_on_bsp29_and_bsp2(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            # Build a 4-map BSP set (mixing BSP29 and BSP2) with deliberate faults
            _make_minimal_bsp(
                root / 'start.bsp',
                _ent_str([
                    {'classname': 'worldspawn', 'message': 'Hub'},
                    {'classname': 'info_player_start', 'origin': '0 0 24'},
                    {'classname': 'trigger_setskill', 'message': '0'},
                    {'classname': 'trigger_setskill', 'message': '9'},  # invalid skill message
                    {'classname': 'func_episodegate', 'spawnflags': '1'},
                    {'classname': 'func_episodegate', 'spawnflags': '2'},  # E2 never awarded
                    {'classname': 'func_episodegate', 'spawnflags': '0'},  # 0 bits = problem
                    {'classname': 'func_bossgate', 'spawnflags': '1'},     # warns on bits + <4 sigils
                    {'classname': 'trigger_changelevel', 'map': 'ep1m1'},
                ]),
                magic=b'\x1d\x00\x00\x00',
            )
            _make_minimal_bsp(
                root / 'ep1m1.bsp',
                _ent_str([
                    {'classname': 'worldspawn', 'message': 'Map 1'},
                    {'classname': 'info_player_start', 'origin': '0 0 24'},
                    {'classname': 'item_sigil', 'spawnflags': '1', 'origin': '64 0 32'},
                    {'classname': 'trigger_changelevel', 'map': 'ep1m2'},
                    {'classname': 'trigger_changelevel', 'map': 'missing_map'},  # broken link
                    {'classname': 'trigger_changelevel', 'map': 'ep1m2.bsp'},    # .bsp suffix
                ]),
                magic=b'BSP2',
            )
            _make_minimal_bsp(
                root / 'ep1m2.bsp',
                _ent_str([
                    {'classname': 'worldspawn', 'message': 'Map 2'},
                    {'classname': 'info_player_start', 'origin': '0 0 24'},
                    {'classname': 'item_sigil', 'spawnflags': '1', 'origin': '64 0 32'},  # duplicate E1
                    {'classname': 'monster_zombie', 'origin': '128 0 24'},
                    {'classname': 'monster_shambler', 'origin': '256 0 24'},
                    {'classname': 'trigger_changelevel', 'map': 'start'},
                ]),
                magic=b'2PSB',
            )
            _make_minimal_bsp(
                root / 'orphan.bsp',
                _ent_str([
                    {'classname': 'worldspawn', 'message': 'Orphan'},
                    {'classname': 'info_player_start', 'origin': '0 0 24'},
                ]),
            )
            manifest = {
                'mod': 'broken_ep',
                'title': 'Broken Ep',
                'entry': 'start',
                'maps': [
                    {'name': 'start', 'dir': '.', 'hub': True},
                    {'name': 'ep1m1', 'dir': '.'},
                    {'name': 'ep1m2', 'dir': '.'},
                    {'name': 'orphan', 'dir': '.'},
                ],
            }
            mpath = root / 'episode.json'
            mpath.write_text(json.dumps(manifest), encoding='utf-8')
            rep = episode.check_episode(mpath, source='bsp')

            # Hard problems
            self.assertTrue(any('missing_map' in p for p in rep['problems']))
            self.assertTrue(any('ep1m2.bsp' in p for p in rep['problems']))
            self.assertTrue(any("unreachable map 'orphan'" in p for p in rep['problems']))
            self.assertTrue(any("dead-end map 'orphan'" in p for p in rep['problems']))
            self.assertTrue(any('trigger_setskill' in p and "'9'" in p for p in rep['problems']))
            self.assertTrue(any('func_episodegate' in p and 'no episode spawnflag' in p for p in rep['problems']))

            # Hub warnings
            self.assertTrue(any('omits core difficulty' in w for w in rep['warnings']))
            self.assertTrue(any('no info_player_start2' in w for w in rep['warnings']))
            self.assertTrue(any('func_bossgate' in w and 'all 4 sigils' in w for w in rep['warnings']))
            self.assertTrue(any('duplicate E1 sigil' in w for w in rep['warnings']))
            self.assertTrue(any('checks E2' in w and 'no map' in w for w in rep['warnings']))

            # Pistol-start notes (should not misstate SP death/respawn as pistol-start)
            self.assertTrue(any('monster_zombie' in n and 'GL/RL' in n for n in rep['notes']))
            self.assertTrue(any('monster_shambler' in n for n in rep['notes']))
            self.assertTrue(any('places no weapons locally' in n for n in rep['notes']))
            self.assertFalse(any('respawn' in n.lower() for n in rep['notes']))

    def test_secret_branch_and_oldone_finale_and_bare_dir_discovery(self):
        with tempfile.TemporaryDirectory() as td:
            maps_dir = pathlib.Path(td) / 'maps'
            maps_dir.mkdir()
            _make_minimal_bsp(maps_dir / 'e1m1.bsp', _ent_str([
                {'classname': 'worldspawn'}, {'classname': 'info_player_start', 'origin': '0 0 24'},
                {'classname': 'weapon_supershotgun', 'origin': '32 0 8'},
                {'classname': 'trigger_changelevel', 'map': 'e1m2'},
                {'classname': 'trigger_changelevel', 'map': 'e1m9'},
            ]))
            _make_minimal_bsp(maps_dir / 'e1m9.bsp', _ent_str([
                {'classname': 'worldspawn'}, {'classname': 'info_player_start', 'origin': '0 0 24'},
                {'classname': 'trigger_changelevel', 'map': 'e1m2'},
            ]))
            _make_minimal_bsp(maps_dir / 'e1m2.bsp', _ent_str([
                {'classname': 'worldspawn'}, {'classname': 'info_player_start', 'origin': '0 0 24'},
                {'classname': 'monster_oldone', 'origin': '128 0 24'},
            ]))
            rep = episode.check_episode(maps_dir, source='bsp')
            self.assertEqual(rep['problems'], [])
            self.assertEqual(rep['warnings'], [])
            self.assertEqual(set(rep['reachable']), {'e1m1', 'e1m9', 'e1m2'})

    def test_warns_on_non_hub_start2_and_skill_flagged_sigil(self):
        with tempfile.TemporaryDirectory() as td:
            maps_dir = pathlib.Path(td) / 'maps'
            maps_dir.mkdir()
            # Non-hub map with info_player_start2 + skill-excluded sigil (256=NOT_EASY)
            _make_minimal_bsp(maps_dir / 'ep1m1.bsp', _ent_str([
                {'classname': 'worldspawn'},
                {'classname': 'info_player_start', 'origin': '0 0 24'},
                {'classname': 'info_player_start2', 'origin': '64 0 24'},
                {'classname': 'item_sigil', 'spawnflags': str(1 | 256), 'origin': '128 0 32'},
                {'classname': 'trigger_changelevel', 'map': 'ep1m2'},
            ]))
            # NOT_DEATHMATCH (2048) on item_sigil should NOT trigger an SP skill warning
            _make_minimal_bsp(maps_dir / 'ep1m2.bsp', _ent_str([
                {'classname': 'worldspawn'},
                {'classname': 'info_player_start', 'origin': '0 0 24'},
                {'classname': 'item_sigil', 'spawnflags': str(2 | 2048), 'origin': '128 0 32'},
                {'classname': 'monster_oldone', 'origin': '256 0 24'},
            ]))
            rep = episode.check_episode(maps_dir, source='bsp')
            self.assertEqual(rep['problems'], [])
            self.assertTrue(any('non-hub map' in w and 'info_player_start2' in w for w in rep['warnings']), rep['warnings'])
            self.assertTrue(any('item_sigil' in w and 'Easy' in w for w in rep['warnings']), rep['warnings'])
            self.assertFalse(any('ep1m2' in w and 'item_sigil' in w for w in rep['warnings']), rep['warnings'])

    def test_hub_dm_spawn_warning_when_siblings_have_dm_spawns(self):
        # 1. Hub without DM spawns + sibling with DM spawns -> warns across BSP, MAP, and JSON
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            start_ents = [
                {'classname': 'worldspawn'},
                {'classname': 'info_player_start', 'origin': '0 0 24'},
                {'classname': 'info_player_start2', 'origin': '64 0 24'},
                {'classname': 'trigger_setskill', 'message': '0'},
                {'classname': 'trigger_setskill', 'message': '1'},
                {'classname': 'trigger_setskill', 'message': '2'},
                {'classname': 'trigger_changelevel', 'map': 'ep1m1'},
            ]
            ep1m1_ents = [
                {'classname': 'worldspawn'},
                {'classname': 'info_player_start', 'origin': '0 0 24'},
                {'classname': 'info_player_deathmatch', 'origin': '64 0 24'},
                {'classname': 'trigger_changelevel', 'map': 'ep1m2'},
            ]
            ep1m2_ents = [
                {'classname': 'worldspawn'},
                {'classname': 'info_player_start', 'origin': '0 0 24'},
                {'classname': 'trigger_changelevel', 'map': 'start'},
            ]
            _make_minimal_bsp(root / 'start.bsp', _ent_str(start_ents))
            _make_minimal_bsp(root / 'ep1m1.bsp', _ent_str(ep1m1_ents))
            _make_minimal_bsp(root / 'ep1m2.bsp', _ent_str(ep1m2_ents))
            (root / 'start.map').write_text(_ent_str(start_ents), encoding='utf-8')
            (root / 'ep1m1.map').write_text(_ent_str(ep1m1_ents), encoding='utf-8')
            (root / 'ep1m2.map').write_text(_ent_str(ep1m2_ents), encoding='utf-8')
            (root / 'start.json').write_text(json.dumps({
                'mode': 'sp',
                'player_start': [0, 0, 0, 0],
                'player_start2': [64, 0, 0, 0],
                'spawns': [],
                'triggers': [
                    {'classname': 'trigger_setskill', 'keys': {'message': '0'}},
                    {'classname': 'trigger_setskill', 'keys': {'message': '1'}},
                    {'classname': 'trigger_setskill', 'keys': {'message': '2'}},
                    {'classname': 'trigger_changelevel', 'keys': {'map': 'ep1m1'}},
                ],
                'movers': [],
                'items': [],
                'monsters': [],
            }), encoding='utf-8')
            (root / 'ep1m1.json').write_text(json.dumps({
                'mode': 'sp',
                'player_start': [0, 0, 0, 0],
                'spawns': [[64, 0, 0, 0, 'dm1']],
                'triggers': [{'classname': 'trigger_changelevel', 'keys': {'map': 'ep1m2'}}],
                'movers': [],
                'items': [],
                'monsters': [],
            }), encoding='utf-8')
            (root / 'ep1m2.json').write_text(json.dumps({
                'mode': 'sp',
                'player_start': [0, 0, 0, 0],
                'spawns': [],
                'triggers': [{'classname': 'trigger_changelevel', 'keys': {'map': 'start'}}],
                'movers': [],
                'items': [],
                'monsters': [],
            }), encoding='utf-8')
            mpath = root / 'episode.json'
            mpath.write_text(json.dumps({
                'mod': 'dm_warn_ep',
                'entry': 'start',
                'maps': [
                    {'name': 'start', 'dir': '.', 'hub': True},
                    {'name': 'ep1m1', 'dir': '.'},
                    {'name': 'ep1m2', 'dir': '.'},
                ],
            }), encoding='utf-8')

            for src in ('bsp', 'map', 'json'):
                with self.subTest(source=src):
                    rep = episode.check_episode(mpath, source=src)
                    self.assertEqual(rep['problems'], [])
                    dm_warns = [w for w in rep['warnings'] if 'info_player_deathmatch' in w]
                    self.assertEqual(len(dm_warns), 1, rep['warnings'])
                    self.assertIn('start:', dm_warns[0])
                    self.assertIn('ep1m1', dm_warns[0])
                    self.assertNotIn('ep1m2', dm_warns[0])  # non-hub ep1m2 is not flagged

            # 2. Hub with only NOT_DEATHMATCH (2048) DM spawn still warns
            _make_minimal_bsp(root / 'start.bsp', _ent_str(start_ents + [
                {'classname': 'info_player_deathmatch', 'origin': '128 0 24', 'spawnflags': '2048'},
            ]))
            rep_2048 = episode.check_episode(mpath, source='bsp')
            self.assertTrue(any('info_player_deathmatch' in w for w in rep_2048['warnings']), rep_2048['warnings'])

            # 3. Hub with an active DM spawn clears the warning
            _make_minimal_bsp(root / 'start.bsp', _ent_str(start_ents + [
                {'classname': 'info_player_deathmatch', 'origin': '128 0 24'},
            ]))
            rep_ok = episode.check_episode(mpath, source='bsp')
            self.assertEqual(rep_ok['problems'], [])
            self.assertEqual(rep_ok['warnings'], [])
            self.assertIn('dm x1', episode.format_report(rep_ok))

            # 4. Pure SP episode (no DM spawns on hub or siblings) emits no DM spawn warning
            _make_minimal_bsp(root / 'start.bsp', _ent_str(start_ents))
            _make_minimal_bsp(root / 'ep1m1.bsp', _ent_str([
                e for e in ep1m1_ents if e['classname'] != 'info_player_deathmatch'
            ]))
            rep_pure_sp = episode.check_episode(mpath, source='bsp')
            self.assertEqual(rep_pure_sp['problems'], [])
            self.assertEqual(rep_pure_sp['warnings'], [])

    def test_episode_per_skill_budget_parity_across_bsp_map_json_and_carryover_bands(self):
        # Hub -> ep1m1 (standalone) -> ep1m2 (carryover, even with a hub replay portal start -> ep1m2) -> start
        def _box_brush(x0, y0, z0, x1, y1, z1):
            f = lambda a, b, c: f'( {a[0]} {a[1]} {a[2]} ) ( {b[0]} {b[1]} {b[2]} ) ( {c[0]} {c[1]} {c[2]} ) trigger 0 0 0 1 1'
            return '\n'.join([
                '{',
                f((x0, y0, z0), (x0, y0 + 1, z0), (x0, y0, z0 + 1)),
                f((x0, y0, z0), (x0, y0, z0 + 1), (x0 + 1, y0, z0)),
                f((x0, y0, z0), (x0 + 1, y0, z0), (x0, y0 + 1, z0)),
                f((x1, y1, z1), (x1, y1 + 1, z1), (x1 + 1, y1, z1)),
                f((x1, y1, z1), (x1 + 1, y1, z1), (x1, y1, z1 + 1)),
                f((x1, y1, z1), (x1, y1, z1 + 1), (x1, y1 + 1, z1)),
                '}',
            ])

        def _map_str(ents, brush_ents=()):
            blocks = []
            for e in ents:
                lines = ['{'] + [f'"{k}" "{v}"' for k, v in e.items()] + ['}']
                blocks.append('\n'.join(lines))
            for kv, boxes in brush_ents:
                lines = ['{'] + [f'"{k}" "{v}"' for k, v in kv.items()]
                for b in boxes:
                    lines.append(_box_brush(*b))
                lines.append('}')
                blocks.append('\n'.join(lines))
            return '\n'.join(blocks) + '\n'

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            start_ents = [
                {'classname': 'worldspawn'},
                {'classname': 'info_player_start', 'origin': '0 0 24'},
                {'classname': 'info_player_start2', 'origin': '64 0 24'},
                {'classname': 'trigger_setskill', 'message': '0'},
                {'classname': 'trigger_setskill', 'message': '1'},
                {'classname': 'trigger_setskill', 'message': '2'},
                {'classname': 'trigger_changelevel', 'map': 'ep1m1'},
                {'classname': 'trigger_changelevel', 'map': 'ep1m2'},  # replay portal should NOT override ep1m2 carryover
            ]
            # ep1m1 (standalone): Easy=200HP, Normal=500HP, Hard=800HP
            # Main ammo: 25 start + 5 SSG + 20 shells = 50*28 = 1400 dmg (N=2.80x [ok], H=1.75x [low < 1.8x])
            # Secret cache inside (256..384, -64..64, 0..128): big rockets (excluded) + MH (excluded)
            ep1m1_common = [
                {'classname': 'worldspawn'},
                {'classname': 'info_player_start', 'origin': '0 0 24'},
                {'classname': 'monster_ogre', 'origin': '64 0 24'},
                {'classname': 'monster_demon1', 'origin': '128 0 24', 'spawnflags': '256'},
                {'classname': 'monster_demon1', 'origin': '192 0 24', 'spawnflags': str(256 | 512)},
                {'classname': 'weapon_supershotgun', 'origin': '32 64 8'},
                {'classname': 'item_shells', 'origin': '48 48 8'},           # CORNER: center (64,64,0)
                {'classname': 'item_health', 'origin': '80 48 8'},           # CORNER: 25 HP
                {'classname': 'item_armor2', 'origin': '128 64 8'},          # YA
                {'classname': 'item_rockets', 'origin': '304 -16 8', 'spawnflags': '1'},  # CORNER center (320,0,0) in secret
                {'classname': 'item_health', 'origin': '336 -16 8', 'spawnflags': '2'},   # MH in secret
                {'classname': 'trigger_changelevel', 'map': 'ep1m2'},
            ]
            # ep1m2 (carryover): Easy=300HP, Normal=600HP, Hard=700HP
            # Main ammo: 25 start + 5 SSG + 20 shells = 1400 dmg (N=2.33x [ok in 2.0-2.5x], H=2.00x [ok in 1.6-2.0x])
            ep1m2_common = [
                {'classname': 'worldspawn'},
                {'classname': 'info_player_start', 'origin': '0 0 24'},
                {'classname': 'monster_demon1', 'origin': '64 0 24'},
                {'classname': 'monster_demon1', 'origin': '128 0 24', 'spawnflags': '256'},
                {'classname': 'monster_army', 'origin': '160 0 24', 'spawnflags': str(256 | 512)},
                {'classname': 'monster_knight', 'origin': '192 0 24', 'spawnflags': str(256 | 512)},
                {'classname': 'weapon_supershotgun', 'origin': '32 64 8'},
                {'classname': 'item_shells', 'origin': '48 48 8'},
                {'classname': 'trigger_changelevel', 'map': 'start'},
            ]

            # Write BSPs (model *1 = trigger_secret AABB)
            _make_minimal_bsp(root / 'start.bsp', _ent_str(start_ents))
            _make_minimal_bsp(
                root / 'ep1m1.bsp',
                _ent_str(ep1m1_common + [{'classname': 'trigger_secret', 'model': '*1'}]),
                models=[((0, -128, 0), (512, 128, 256)), ((256, -64, 0), (384, 64, 128))],
            )
            _make_minimal_bsp(root / 'ep1m2.bsp', _ent_str(ep1m2_common))

            # Write .map files (with trigger_secret brush planes)
            (root / 'start.map').write_text(_map_str(start_ents), encoding='utf-8')
            (root / 'ep1m1.map').write_text(
                _map_str(ep1m1_common, brush_ents=[({'classname': 'trigger_secret'}, [(256, -64, 0, 384, 64, 128)])]),
                encoding='utf-8',
            )
            (root / 'ep1m2.map').write_text(_map_str(ep1m2_common), encoding='utf-8')

            # Write .json files
            (root / 'start.json').write_text(json.dumps({
                'mode': 'sp', 'player_start': [0, 0, 0, 0], 'player_start2': [64, 0, 0, 0], 'spawns': [],
                'triggers': [
                    {'classname': 'trigger_setskill', 'keys': {'message': '0'}},
                    {'classname': 'trigger_setskill', 'keys': {'message': '1'}},
                    {'classname': 'trigger_setskill', 'keys': {'message': '2'}},
                    {'classname': 'trigger_changelevel', 'keys': {'map': 'ep1m1'}},
                    {'classname': 'trigger_changelevel', 'keys': {'map': 'ep1m2'}},
                ],
                'movers': [], 'items': [], 'monsters': [],
            }), encoding='utf-8')
            (root / 'ep1m1.json').write_text(json.dumps({
                'mode': 'sp', 'player_start': [0, 0, 0, 0], 'spawns': [],
                'triggers': [
                    {'classname': 'trigger_secret', 'rect': [256, -64, 384, 64], 'z0': 0, 'z1': 128, 'keys': {}},
                    {'classname': 'trigger_changelevel', 'keys': {'map': 'ep1m2'}},
                ],
                'movers': [],
                'items': [
                    ['weapon_supershotgun', 32, 64, 0, 0, 'SSG'],
                    ['item_shells', 64, 64, 0, 0, 's'],
                    ['item_health', 96, 64, 0, 0, 'H25'],
                    ['item_armor2', 128, 64, 0, 0, 'YA'],
                    ['item_rockets', 320, 0, 0, 1, 'R'],
                    ['item_health', 352, 0, 0, 2, 'MH'],
                ],
                'monsters': [
                    {'classname': 'monster_ogre', 'spawnflags': 0},
                    {'classname': 'monster_demon1', 'spawnflags': 256},
                    {'classname': 'monster_demon1', 'spawnflags': 256 | 512},
                ],
            }), encoding='utf-8')
            (root / 'ep1m2.json').write_text(json.dumps({
                'mode': 'sp', 'player_start': [0, 0, 0, 0], 'spawns': [],
                'triggers': [{'classname': 'trigger_changelevel', 'keys': {'map': 'start'}}],
                'movers': [],
                'items': [
                    ['weapon_supershotgun', 32, 64, 0, 0, 'SSG'],
                    ['item_shells', 64, 64, 0, 0, 's'],
                ],
                'monsters': [
                    {'classname': 'monster_demon1', 'spawnflags': 0},
                    {'classname': 'monster_demon1', 'spawnflags': 256},
                    {'classname': 'monster_army', 'spawnflags': 256 | 512},
                    {'classname': 'monster_knight', 'spawnflags': 256 | 512},
                ],
            }), encoding='utf-8')

            mpath = root / 'episode.json'
            mpath.write_text(json.dumps({
                'mod': 'budget_ep',
                'entry': 'start',
                'maps': [
                    {'name': 'start', 'dir': '.', 'hub': True},
                    {'name': 'ep1m1', 'dir': '.'},
                    {'name': 'ep1m2', 'dir': '.'},
                ],
            }), encoding='utf-8')

            budgets_by_src = {}
            for src in ('bsp', 'map', 'json'):
                with self.subTest(source=src):
                    rep = episode.check_episode(mpath, source=src)
                    self.assertEqual(rep['problems'], [])
                    self.assertEqual(rep['warnings'], [])
                    # Report is cleanly JSON-serializable (no private _budget_raw leaks)
                    json.dumps(rep)
                    by_name = {m['name']: m for m in rep['maps']}
                    self.assertNotIn('_budget_raw', by_name['ep1m1'])
                    self.assertFalse(by_name['start']['sp_budget']['has_combat_monsters'])

                    b1 = by_name['ep1m1']['sp_budget']
                    self.assertEqual(b1['target_profile'], 'standalone')
                    self.assertEqual(b1['skills']['easy']['monster_hp'], 200)
                    self.assertEqual(b1['skills']['normal']['monster_hp'], 500)
                    self.assertEqual(b1['skills']['normal']['usable_dmg'], 1400)
                    self.assertEqual(b1['skills']['normal']['ratio'], 2.8)
                    self.assertEqual(b1['skills']['normal']['status'], 'ok')
                    self.assertEqual(b1['skills']['normal']['health_ordinary'], 25)
                    self.assertEqual(b1['skills']['normal']['health_mega'], 0)
                    self.assertEqual(b1['skills']['normal']['armors'], ['YA'])
                    self.assertEqual(len(b1['skills']['normal']['secret_items']), 2)
                    self.assertEqual(b1['skills']['hard']['monster_hp'], 800)
                    self.assertEqual(b1['skills']['hard']['ratio'], 1.75)
                    self.assertEqual(b1['skills']['hard']['status'], 'low')

                    b2 = by_name['ep1m2']['sp_budget']
                    self.assertEqual(b2['target_profile'], 'carryover')
                    self.assertEqual(b2['skills']['normal']['ratio'], 2.33)
                    self.assertEqual(b2['skills']['normal']['status'], 'ok')
                    self.assertEqual(b2['skills']['hard']['monster_hp'], 705)
                    self.assertEqual(b2['skills']['hard']['ratio'], 1.99)
                    self.assertEqual(b2['skills']['hard']['status'], 'ok')

                    # Only ep1m1 Hard emits an advisory ammo budget note (never blocks --strict)
                    budget_notes = [n for n in rep['notes'] if n.startswith('ammo budget note:')]
                    self.assertEqual(len(budget_notes), 1, budget_notes)
                    self.assertIn('ep1m1 hard', budget_notes[0])
                    txt = episode.format_report(rep)
                    self.assertIn('budget (standalone non-secret ammo; targets Normal 2.5-3.5x, Hard 1.8-2.5x):', txt)
                    self.assertIn('budget (carryover non-secret ammo; targets Normal 2.0-2.5x, Hard 1.6-2.0x):', txt)
                    budgets_by_src[src] = (b1, b2)

            self.assertEqual(budgets_by_src['bsp'], budgets_by_src['map'])
            self.assertEqual(budgets_by_src['bsp'], budgets_by_src['json'])

            # Advisory ammo budget notes do not fail `episode.py check --strict`
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(episode.main(['check', str(mpath), '--source', 'bsp', '--strict']), 0)

            # .map plane parser handles -.5 / 1. / scientific floats and non-axial convex brushes
            # (with plane-definition points far outside the brush) without inflating the secret AABB
            rot_map = root / 'rot_secret.map'
            rot_map.write_text(
                '{\n"classname" "worldspawn"\n}\n'
                '{\n"classname" "trigger_secret"\n{\n'
                '( 64. 0 0 ) ( 64. 0 1e2 ) ( 0 64. 0 ) trigger 0 0 0 1 1\n'
                '( 0 64. 0 ) ( 0 64. 1e2 ) ( -64. 0 0 ) trigger 0 0 0 1 1\n'
                '( -64. 0 0 ) ( -64. 0 1e2 ) ( 0 -64. 0 ) trigger 0 0 0 1 1\n'
                '( 0 -64. 0 ) ( 0 -64. 1e2 ) ( 64. 0 0 ) trigger 0 0 0 1 1\n'
                '( 0 0 -.5 ) ( 1e3 0 -.5 ) ( 0 1e3 -.5 ) trigger 0 0 0 1 1\n'
                '( 0 0 1.28e2 ) ( 0 1e3 1.28e2 ) ( 1e3 0 1.28e2 ) trigger 0 0 0 1 1\n'
                '}\n}\n',
                encoding='utf-8',
            )
            _ents_rot, sec_rot = episode._read_map_entities_and_secrets(rot_map)
            self.assertEqual(len(sec_rot), 1)
            (rx0, ry0, rx1, ry1), rz0, rz1, _rsf = sec_rot[0]
            self.assertAlmostEqual(rx0, -64.0, places=3)
            self.assertAlmostEqual(ry0, -64.0, places=3)
            self.assertAlmostEqual(rx1, 64.0, places=3)
            self.assertAlmostEqual(ry1, 64.0, places=3)
            self.assertAlmostEqual(rz0, -0.5, places=3)
            self.assertAlmostEqual(rz1, 128.0, places=3)


class TestEpisodePackagingAndPak(unittest.TestCase):
    def test_pak_roundtrip_and_validation(self):
        with tempfile.TemporaryDirectory() as td:
            pak = pathlib.Path(td) / 'pak0.pak'
            payloads = [
                ('maps/start.bsp', b'BSPDATA_START_12345'),
                ('maps/start.lit', b'QLIT\x01\x00\x00\x00\xff\x80\x40'),
                ('maps/ep1m1.bsp', b'BSPDATA_EP1M1_67890'),
            ]
            entries = episode.write_pak(pak, payloads)
            self.assertEqual(len(entries), 3)
            raw = pak.read_bytes()
            self.assertEqual(raw[:4], b'PACK')
            read_back = episode.read_pak(pak)
            self.assertEqual([e['name'] for e in read_back], [p[0] for p in payloads])
            for name, expected in payloads:
                self.assertEqual(episode.read_pak_member(pak, name), expected)

            # Security & Quake format guards
            with self.assertRaises(ValueError):
                episode.write_pak(pak, [('../escape.bsp', b'x')])
            with self.assertRaises(ValueError):
                episode.write_pak(pak, [('maps/' + 'a' * 55 + '.bsp', b'x')])
            with self.assertRaises(ValueError):
                episode.write_pak(pak, [('maps/E1M1.bsp', b'a'), ('maps/e1m1.bsp', b'b')])

    def test_package_dir_and_pak_and_refuses_broken_chain(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            for m in ('start', 'ep1m1'):
                (root / m).mkdir()
            _make_minimal_bsp(root / 'start' / 'start.bsp', _ent_str([
                {'classname': 'worldspawn'}, {'classname': 'info_player_start', 'origin': '0 0 24'},
                {'classname': 'info_player_start2', 'origin': '64 0 24'},
                {'classname': 'trigger_setskill', 'message': '0'},
                {'classname': 'trigger_setskill', 'message': '1'},
                {'classname': 'trigger_setskill', 'message': '2'},
                {'classname': 'func_episodegate', 'spawnflags': '1'},
                {'classname': 'trigger_changelevel', 'map': 'ep1m1'},
            ]))
            (root / 'start' / 'start.lit').write_bytes(b'QLIT\x01\x00\x00\x00\x10\x20\x30')
            _make_minimal_bsp(root / 'ep1m1' / 'ep1m1.bsp', _ent_str([
                {'classname': 'worldspawn'}, {'classname': 'info_player_start', 'origin': '0 0 24'},
                {'classname': 'item_sigil', 'spawnflags': '1', 'origin': '32 0 32'},
                {'classname': 'trigger_changelevel', 'map': 'start'},
            ]))
            (root / 'README.txt').write_text('Play with ironwail -game demo_ep\n', encoding='utf-8')
            mpath = root / 'episode.json'
            mpath.write_text(json.dumps({
                'mod': 'demo_ep',
                'title': 'Demo Episode',
                'entry': 'start',
                'maps': [
                    {'name': 'start', 'dir': 'start', 'hub': True},
                    {'name': 'ep1m1', 'dir': 'ep1m1'},
                ],
                'extra_files': ['README.txt'],
            }), encoding='utf-8')

            # Loose -game <mod>/maps/ staging
            res_dir = episode.package_episode(mpath, root / 'dist_dir', fmt='dir')
            self.assertEqual(res_dir['launch_cmd'], 'ironwail -game demo_ep')
            self.assertTrue((root / 'dist_dir' / 'demo_ep' / 'maps' / 'start.bsp').is_file())
            self.assertTrue((root / 'dist_dir' / 'demo_ep' / 'maps' / 'start.lit').is_file())
            self.assertTrue((root / 'dist_dir' / 'demo_ep' / 'maps' / 'ep1m1.bsp').is_file())
            self.assertTrue((root / 'dist_dir' / 'demo_ep' / 'README.txt').is_file())

            # Quake 1 pak0.pak staging
            res_pak = episode.package_episode(mpath, root / 'dist_pak', fmt='pak')
            pak_file = pathlib.Path(res_pak['pak_path'])
            self.assertTrue(pak_file.is_file())
            names = [e['name'] for e in episode.read_pak(pak_file)]
            self.assertEqual(names, ['maps/start.bsp', 'maps/start.lit', 'maps/ep1m1.bsp', 'README.txt'])

            # Switching formats in the same --out cleans stale counterpart files so pak0.pak cannot shadow loose maps
            shared_out = root / 'dist_shared'
            episode.package_episode(mpath, shared_out, fmt='pak')
            self.assertTrue((shared_out / 'demo_ep' / 'pak0.pak').is_file())
            res_to_dir = episode.package_episode(mpath, shared_out, fmt='dir')
            self.assertEqual(res_to_dir['cleaned'], ['pak0.pak'])
            self.assertFalse((shared_out / 'demo_ep' / 'pak0.pak').exists())
            self.assertTrue((shared_out / 'demo_ep' / 'maps' / 'start.bsp').is_file())
            self.assertTrue((shared_out / 'demo_ep' / 'maps' / 'start.lit').is_file())
            res_to_pak = episode.package_episode(mpath, shared_out, fmt='pak')
            self.assertEqual(sorted(res_to_pak['cleaned']), ['maps/ep1m1.bsp', 'maps/start.bsp', 'maps/start.lit'])
            self.assertTrue((shared_out / 'demo_ep' / 'pak0.pak').is_file())
            self.assertFalse((shared_out / 'demo_ep' / 'maps').exists())

            # CLI smoke check: check, package, inspect-pak
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(episode.main(['check', str(mpath), '--source', 'bsp', '--strict']), 0)
                self.assertEqual(episode.main(['inspect-pak', str(pak_file)]), 0)
            self.assertIn('EPISODE CHECK: OK', buf.getvalue())
            self.assertIn('maps/ep1m1.bsp', buf.getvalue())

            # Refuses to package if a changelevel link is broken
            _make_minimal_bsp(root / 'ep1m1' / 'ep1m1.bsp', _ent_str([
                {'classname': 'worldspawn'}, {'classname': 'info_player_start', 'origin': '0 0 24'},
                {'classname': 'trigger_changelevel', 'map': 'nonexistent'},
            ]))
            with self.assertRaises(ValueError):
                episode.package_episode(mpath, root / 'dist_fail', fmt='dir')

            # Rejects mod == 'id1'
            bad_m = root / 'bad_id1.json'
            bad_m.write_text(json.dumps({'mod': 'id1', 'maps': ['start']}), encoding='utf-8')
            with self.assertRaises(ValueError):
                episode.package_episode(bad_m, root / 'dist_id1', fmt='dir', run_check=False)

    def test_rejects_q2_bsp38_and_q2_json_clearly(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            for magic in (b'IBSP', b'QBSP'):
                p = root / f'q2_{magic.decode().lower()}.bsp'
                p.write_bytes(magic + struct.pack('<I', 38) + b'\x00' * 16)
                with self.assertRaises(ValueError) as ctx:
                    episode.read_bsp_entities(p)
                self.assertIn(f'{magic.decode()}:38', str(ctx.exception))
                self.assertIn('Quake 2', str(ctx.exception))

            q2_dir = root / 'q2m1'
            q2_dir.mkdir()
            (q2_dir / 'q2m1.json').write_text(json.dumps({'game': 'q2', 'triggers': [], 'movers': [], 'items': []}), encoding='utf-8')
            (q2_dir / 'q2m1.bsp').write_bytes(b'IBSP' + struct.pack('<I', 38) + b'\x00' * 16)
            mpath = root / 'episode.json'
            mpath.write_text(json.dumps({'mod': 'q2test', 'maps': ['q2m1']}), encoding='utf-8')
            rep_json = episode.check_episode(mpath, source='json')
            self.assertTrue(any('Quake 2' in p and 'game=q2' in p for p in rep_json['problems']), rep_json['problems'])
            rep_bsp = episode.check_episode(mpath, source='bsp')
            self.assertTrue(any('IBSP:38' in p and 'Quake 2' in p for p in rep_bsp['problems']), rep_bsp['problems'])


if __name__ == '__main__':
    unittest.main()
