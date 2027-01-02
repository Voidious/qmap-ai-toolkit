"""Regression tests for qmap/check.py and qmap/vprofile.py layout checks (CDEFG-21).

Run from the repository root:
    python3 -m unittest discover -s tests
"""
import contextlib
import importlib.util
import io
import json
import math
import pathlib
import re
import struct
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TESTS_DIR = pathlib.Path(__file__).resolve().parent
QMAP_DIR = REPO_ROOT / 'qmap'
for _d in (str(QMAP_DIR), str(TESTS_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import check  # noqa: E402

HAS_NUMBA = importlib.util.find_spec('numba') is not None
if HAS_NUMBA:
    import numpy as np  # noqa: E402
    import vprofile  # noqa: E402


# ------------------------------------------------------------------ synthetic map builder for check.py
class MiniGrid:
    """Minimal replica of template/_core.py's column grid for self-contained unit tests."""

    def __init__(self, xmin=-512, xmax=512, ymin=-512, ymax=512, bot=-128, top=384, c=16):
        self.C = c
        self.XMIN, self.XMAX = xmin, xmax
        self.YMIN, self.YMAX = ymin, ymax
        self.BOT, self.TOP = bot, top
        self.NX = (xmax - xmin) // c
        self.NY = (ymax - ymin) // c
        self.cols = [[[[bot, top, None]] for _ in range(self.NY)] for _ in range(self.NX)]
        self.spawns = []
        self.items = []
        self.prisms = []
        self.teleports = []
        self.pushes = []
        self.feet = []
        self.stairs_list = []
        self.perches = []
        self.liquids = []
        self.theme = [['hall' for _ in range(self.NY)] for _ in range(self.NX)]

    @staticmethod
    def _sub(col, z0, z1):
        out = []
        for a, b, m in col:
            if b <= z0 or a >= z1:
                out.append([a, b, m])
                continue
            if a < z0:
                out.append([a, z0, m])
            if b > z1:
                out.append([z1, b, m])
        return out

    def _cells(self, r):
        x0, y0, x1, y1 = r
        for i in range((x0 - self.XMIN) // self.C, (x1 - self.XMIN) // self.C):
            for j in range((y0 - self.YMIN) // self.C, (y1 - self.YMIN) // self.C):
                yield i, j

    def carve(self, r, z0, z1):
        for i, j in self._cells(r):
            self.cols[i][j] = self._sub(self.cols[i][j], z0, z1)

    def fill(self, r, z0, z1, mat=None):
        for i, j in self._cells(r):
            col = self._sub(self.cols[i][j], z0, z1)
            col.append([z0, z1, mat])
            col.sort()
            self.cols[i][j] = col

    def prism(self, pts, z0, z1, kind=None):
        pts = [tuple(p) for p in pts]
        self.prisms.append([pts, z0, z1, kind])
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        C, XMIN, YMIN = self.C, self.XMIN, self.YMIN
        for i in range(max(0, int((min(xs) - XMIN) // C)), min(self.NX, int((max(xs) - XMIN) // C) + 1)):
            for j in range(max(0, int((min(ys) - YMIN) // C)), min(self.NY, int((max(ys) - YMIN) // C) + 1)):
                x, y = XMIN + i * C, YMIN + j * C
                box = [(x, y), (x + C, y), (x + C, y + C), (x, y + C)]
                if kind not in (None, 'ledge') and all(check.poly_pt_dist(pts, u, v) == 0.0 for u, v in box):
                    m = kind
                elif check.poly_poly_dist(pts, box) == 0.0 and check.poly_clip_area(pts, box) > 0.5:
                    m = 'diag'
                else:
                    continue
                col, z = self.cols[i][j], z0
                for a, b, _m in sorted(col):
                    if b <= z or a >= z1:
                        continue
                    if a > z:
                        col.append([z, a, m])
                    z = max(z, b)
                if z < z1:
                    col.append([z, z1, m])
                col.sort()

    def octagon(self, cx, cy, r=64, z0=None, z1=None, kind='pillar'):
        z0 = self.BOT if z0 is None else z0
        z1 = self.TOP if z1 is None else z1
        pts = [
            (round(cx + r * math.cos(math.radians(22.5 + 45 * k))),
             round(cy + r * math.sin(math.radians(22.5 + 45 * k))))
            for k in range(8)
        ]
        self.prism(pts, z0, z1, kind=kind)

    def chamfer(self, r, corner, size, z0, z1):
        x = r[2] if 'e' in corner else r[0]
        y = r[3] if 'n' in corner else r[1]
        sx = -1 if 'e' in corner else 1
        sy = -1 if 'n' in corner else 1
        tri = [(x, y), (x + sx * size, y), (x, y + sy * size)]
        if sx * sy < 0:
            tri = tri[::-1]
        self.prism(tri, z0, z1, kind=None)

    def spawn(self, x, y, z, label='s'):
        self.spawns.append([x, y, z, 0, label])

    def item(self, cls, x, y, z, label='it'):
        self.items.append([cls, x, y, z, 0, label])

    def liquid(self, r, z0, z1, tex='*water_bk'):
        self.liquids.append([list(r), z0, z1, tex])

    def stairs(self, x0, y0, x1, y1, axis, z_from, z_to, run=32, rev=False, base=None):
        n = (z_to - z_from) // 16
        lo = ('-' if not rev else '+') + axis
        ft = {'-x': (x0 - 32, y0, x0, y1), '+x': (x1, y0, x1 + 32, y1),
              '-y': (x0, y0 - 32, x1, y0), '+y': (x0, y1, x1, y1 + 32)}[lo]
        self.feet.append([list(ft), z_from])
        self.stairs_list.append([[x0, y0, x1, y1], axis, z_from, z_to, bool(rev), run])
        for k in range(n):
            h = z_from + 16 * ((n - k) if rev else (k + 1))
            if axis == 'x':
                r = (x0 + run * k, y0, x0 + run * (k + 1), y1)
            else:
                r = (x0, y0 + run * k, x1, y0 + run * (k + 1))
            self.fill(r, self.BOT if base is None else base, h, 'stair')

    def to_dict(self):
        return {
            'C': self.C, 'XMIN': self.XMIN, 'YMIN': self.YMIN,
            'NX': self.NX, 'NY': self.NY, 'BOT': self.BOT, 'TOP': self.TOP,
            'cols': self.cols, 'spawns': self.spawns, 'items': self.items,
            'prisms': self.prisms, 'teleports': self.teleports, 'pushes': self.pushes,
            'feet': self.feet, 'stairs': self.stairs_list, 'perches': self.perches, 'team_spawns': [],
            'liquids': self.liquids, 'theme': self.theme,
        }


class TestCheckDocstring(unittest.TestCase):
    def test_docstring_describes_traps_and_pockets_accurately(self):
        doc = (check.__doc__ or '').lower()
        self.assertIn('trap', doc)
        self.assertIn('pocket', doc)
        self.assertIn('prism', doc)

    def test_large_reference_profiles_dataset(self):
        p = REPO_ROOT / 'gallery' / 'profiles' / 'large_refs.json'
        self.assertTrue(p.is_file(), 'Missing gallery/profiles/large_refs.json')
        rows = json.loads(p.read_text(encoding='utf-8'))
        names = {r['map'] for r in rows}
        self.assertEqual(
            names,
            {'skull', 'bravado', 'spinev2', 'ultrav', 'schloss', 'cmt4', 'dm3', 'e2m2tdm', 'cmt3', 'e1m2'},
        )
        for r in rows:
            self.assertLessEqual(r['dominant_level'], 0.44)
            self.assertGreaterEqual(r['eff_levels'], 4.3)
            self.assertGreaterEqual(r['teleporters'], 2)

    def test_q2_reference_profiles_dataset(self):
        p = REPO_ROOT / 'gallery' / 'profiles' / 'q2_refs.json'
        self.assertTrue(p.is_file(), 'Missing gallery/profiles/q2_refs.json')
        doc = json.loads(p.read_text(encoding='utf-8'))
        self.assertEqual(doc['schema_version'], 1)
        self.assertEqual(doc['game'], 'q2')

        expected_q2duel = {f'q2duel{i}' for i in range(1, 9)} | {'koldduel1'}
        expected_q2dm = {'q2dm1', 'q2dm3', 'q2rdm2'}
        expected_all = expected_q2duel | expected_q2dm

        maps = doc['maps']
        self.assertEqual(len(maps), 12)
        self.assertEqual({m['map'] for m in maps}, expected_all)
        self.assertEqual({m['map'] for m in maps if m['pool'] == 'q2duel'}, expected_q2duel)
        self.assertEqual({m['map'] for m in maps if m['pool'] == 'q2dm'}, expected_q2dm)

        qh_table = doc['quakehub_mode_splits']
        self.assertEqual(qh_table['date_taken'], '2026-11-30')
        self.assertIn('quakehub.net', qh_table['source'])
        qh_by_map = {r['map']: r for r in qh_table['rows']}
        self.assertEqual(set(qh_by_map), expected_all)
        self.assertEqual(qh_by_map['q2dm1']['rank'], 1)
        self.assertEqual(qh_by_map['q2dm1']['share_pct'], 25.7)
        self.assertEqual(qh_by_map['q2dm1']['mode_split'], {'tdm': 56, 'dm': 31, 'duel': 13})
        self.assertEqual(qh_by_map['q2duel5']['rank'], 2)
        self.assertEqual(qh_by_map['koldduel1']['rank'], 10)

        for entry in maps:
            name = entry['map']
            self.assertEqual(entry['bsp_format'], 'ibsp38', name)
            self.assertIsInstance(entry['bsp_bytes'], int, name)
            self.assertGreater(entry['bsp_bytes'], 100_000, name)
            self.assertEqual(len(entry['bsp_sha256']), 64, name)
            int(entry['bsp_sha256'], 16)

            spw = entry['spawns']
            self.assertGreaterEqual(spw['deathmatch'], 5, name)
            self.assertEqual(spw['deathmatch'] + spw['player_start'], spw['total'], name)

            b = entry['bounds']
            self.assertEqual(len(b['mins']), 3, name)
            self.assertEqual(len(b['maxs']), 3, name)
            self.assertEqual(len(b['size']), 3, name)
            for i in range(3):
                self.assertAlmostEqual(b['size'][i], b['maxs'][i] - b['mins'][i], places=1, msg=name)
                self.assertGreater(b['size'][i], 0, name)

            fc = entry['floor_count']
            self.assertGreaterEqual(fc['bands_64u'], 3, name)
            self.assertEqual(fc['eff_levels'], entry['verticality']['eff_levels'], name)
            self.assertGreaterEqual(fc['combat_slices'], 2, name)
            self.assertGreater(fc['floor_cells'], 0, name)

            note = entry['player_count_note']
            self.assertIsInstance(note, str, name)
            self.assertIn(f"{spw['deathmatch']} DM spawns", note, name)
            self.assertIn(f"{entry['verticality']['floor_area_k']}k", note, name)
            self.assertIn(f"{entry['verticality']['travel_median']}u travel median", note, name)

            pc = entry['player_count']
            area_k = entry['verticality']['floor_area_k']
            tm = entry['verticality']['travel_median']
            expected_sc = 10 if (area_k >= 3000 and tm >= 1500) else (8 if (area_k >= 2000 or tm >= 1400) else (6 if area_k >= 1500 else 4))
            expected_max = min(spw['deathmatch'], expected_sc)
            expected_lim = 'spawns' if spw['deathmatch'] < expected_sc else ('space' if expected_sc < spw['deathmatch'] else 'matched')
            self.assertEqual(pc['spawn_cap'], spw['deathmatch'], name)
            self.assertEqual(pc['space_cap'], expected_sc, name)
            self.assertEqual(pc['recommended_max'], expected_max, name)
            self.assertEqual(pc['tdm_max_per_team'], min(4, expected_max // 2), name)
            self.assertEqual(pc['limiting_factor'], expected_lim, name)
            self.assertIn(f'FFA 2-{expected_max}', note, name)

            self.assertEqual(entry['quakehub']['date_taken'], qh_table['date_taken'], name)
            self.assertEqual(entry['quakehub']['mode_split'], qh_by_map[name]['mode_split'], name)

            cm = entry['combat']['metrics']
            for k in ('sightline_3d_p50', 'exposure_median', 'disengage_p90_s', 'rail_sightline_share'):
                self.assertIn(k, cm, f'{name} missing combat metric {k}')

            items = entry['items']
            self.assertIn('supply', items, name)
            self.assertIn('route_matrix', items, name)
            self.assertIn('rl_rg_resource_groups', items, name)
            rm = items['route_matrix']
            self.assertGreater(len(rm), 0, name)
            ok_cells = 0
            tot_cells = 0
            for src, targets_map in rm.items():
                self.assertNotIn(src, targets_map, f'{name} self-pair in route_matrix')
                for dst, cell in targets_map.items():
                    self.assertIn('model_cost', cell, f'{name} {src}->{dst}')
                    self.assertIn('est_walk_s', cell, f'{name} {src}->{dst}')
                    tot_cells += 1
                    if cell['model_cost'] is not None:
                        ok_cells += 1

            rc = items['route_coverage']
            self.assertEqual(rc['resolved_cells'], ok_cells, name)
            self.assertEqual(rc['total_cells'], tot_cells, name)
            self.assertEqual(rc['coverage_pct'], round(100.0 * ok_cells / tot_cells, 1), name)
            unr_set = set(items.get('unresolved_stances', []))
            self.assertEqual(rc['unresolved_key_items'], [k for k in rm if k in unr_set], name)
            self.assertEqual(
                rc['unreachable_targets'],
                [k for k in rm if k not in unr_set and all(rm[s][k]['model_cost'] is None for s in rm if s != k)],
                name,
            )

        rcs = doc['route_coverage_summary']
        self.assertEqual(rcs['resolved_cells'], sum(m['items']['route_coverage']['resolved_cells'] for m in maps))
        self.assertEqual(rcs['total_cells'], sum(m['items']['route_coverage']['total_cells'] for m in maps))
        self.assertEqual(rcs['null_cells'], rcs['total_cells'] - rcs['resolved_cells'])
        self.assertEqual(rcs['coverage_pct'], round(100.0 * rcs['resolved_cells'] / rcs['total_cells'], 1))
        self.assertIn('q2dm3', rcs['note'])

        # Verify pools.*.targets match exact min/max of maps entries and carry pool notes
        for pool in ('q2duel', 'q2dm'):
            pool_rows = [m for m in maps if m['pool'] == pool]
            self.assertEqual(doc['pools'][pool]['maps'], [m['map'] for m in pool_rows])
            self.assertTrue(doc['pools'][pool].get('note'), f'{pool} missing pool note')
            for metric, spec in doc['pools'][pool]['targets'].items():
                vals = [m['verticality'][metric] for m in pool_rows]
                self.assertEqual(spec['min'], min(vals), f'{pool} {metric} min')
                self.assertEqual(spec['max'], max(vals), f'{pool} {metric} max')
        self.assertIn('q2dm3', doc['pools']['q2dm']['note'])


class TestPrismSeparation(unittest.TestCase):
    def _arena(self):
        g = MiniGrid(-512, 512, -512, 512)
        g.carve((-384, -384, 384, 384), 0, 256)
        g.spawn(-256, -256, 0, 's1')
        g.spawn(256, 256, 0, 's2')
        return g

    def test_well_separated_pillars_and_chamfers_pass(self):
        g = self._arena()
        g.octagon(-96, 0, r=48)   # >= 144 from walls, >= 96 from other pillar
        g.octagon(96, 0, r=48)
        g.chamfer((-384, -384, 384, 384), 'nw', 96, 0, 256)
        g.chamfer((-384, -384, 384, 384), 'ne', 96, 0, 256)
        g.prism([(-384, -64), (384, -64), (384, 64), (-384, 64)], 96, 128, kind='bridge')
        res = check.check_map(g.to_dict(), quiet=True)
        self.assertEqual(res['prism_separation'], [])

    def test_overlapping_and_close_pillars_fail(self):
        g = self._arena()
        g.octagon(0, 0, r=64)
        g.octagon(48, 112, r=64)   # overlaps (centre dist 121.8 < 2*64)
        g.octagon(48, 240, r=64)   # 10u from (48, 112)
        res = check.check_map(g.to_dict(), quiet=True)
        probs = res['prism_separation']
        self.assertTrue(any('prism #0' in p and 'prism #1' in p and 'dist 0.0' in p for p in probs), probs)
        self.assertTrue(any('prism #1' in p and 'prism #2' in p and 'dist 10.0' in p for p in probs), probs)

    def test_pillar_sealing_hall_mouth_fails(self):
        # Reproduce ca_mesas_b1 hall mouth: 128-wide hall opening into room, r64 pillar 5u off wall
        g = MiniGrid(-640, 512, -512, 512)
        g.carve((-384, -384, 384, 384), 0, 256)
        g.carve((-576, -64, -384, 64), 0, 256)  # 128-wide hall ending at x = -384
        g.octagon(-320, 0, r=64)                # spans x=-379..-261, 5u from x=-384
        g.spawn(256, 256, 0, 's1')
        g.spawn(256, -256, 0, 's2')
        res = check.check_map(g.to_dict(), quiet=True)
        probs = res['prism_separation']
        self.assertEqual(len(probs), 1, probs)
        self.assertIn('wall', probs[0])
        self.assertIn('31.8', probs[0])

    def test_pillar_overlapping_step_wall_fails(self):
        g = MiniGrid(-512, 512, -512, 512)
        g.carve((-384, -384, 384, 0), 0, 256)    # lower shelf z=0
        g.carve((-384, 0, 384, 384), 128, 384)   # upper mesa z=128 (cliff wall at y=0)
        g.octagon(0, 48, r=64)                   # reaches y=-11, overlapping y=0 cliff wall!
        g.spawn(-256, 256, 128, 's1')
        g.spawn(256, 256, 128, 's2')
        res = check.check_map(g.to_dict(), quiet=True)
        self.assertTrue(any('dist 0.0' in p and 'z=0' in p for p in res['prism_separation']), res['prism_separation'])

    def test_pillar_too_close_to_fill_crate_fails(self):
        g = self._arena()
        g.fill((64, -64, 192, 64), 0, 128, 'crate')
        g.octagon(-32, 0, r=64)  # x=-91..27 -> 37u from crate at x=64
        res = check.check_map(g.to_dict(), quiet=True)
        self.assertTrue(any('crate' in p and '37.0' in p for p in res['prism_separation']), res['prism_separation'])

    def test_chamfer_leaving_narrow_gap_to_unattached_wall_fails(self):
        g = self._arena()
        g.chamfer((-384, -384, 384, 384), 'nw', 128, 0, 256)  # ends at x=-256, y=384
        g.fill((-224, 256, -160, 384), 0, 128, 'crate')       # 32u east of chamfer vertex
        res = check.check_map(g.to_dict(), quiet=True)
        self.assertTrue(any('crate' in p and '32.0' in p for p in res['prism_separation']), res['prism_separation'])

    def test_crate_overlapping_chamfer_exposed_face_fails(self):
        g = self._arena()
        g.chamfer((-384, -384, 384, 384), 'nw', 128, 0, 256)
        g.fill((-336, 288, -272, 352), 0, 128, 'crate')       # 32u off N/W walls, crosses diagonal face
        res = check.check_map(g.to_dict(), quiet=True)
        self.assertTrue(any('crate' in p and 'dist 0.0' in p for p in res['prism_separation']), res['prism_separation'])

    def test_unnamed_fill_crossing_or_touching_chamfer_exposed_face_fails(self):
        # Unnamed fill(..., None) crossing the exposed diagonal face must still fail
        g = self._arena()
        g.chamfer((-384, -384, 384, 384), 'nw', 128, 0, 256)
        g.fill((-336, 288, -272, 352), 0, 128, None)
        res = check.check_map(g.to_dict(), quiet=True)
        self.assertTrue(any('wall' in p and 'dist 0.0' in p for p in res['prism_separation']), res['prism_separation'])

        # Corner contact on the exposed diagonal face (zero interior overlap) must also fail
        g2 = self._arena()
        g2.chamfer((-384, -384, 384, 384), 'nw', 128, 0, 256)
        g2.fill((-320, 256, -256, 320), 0, 128, 'crate')      # NW corner (-320,320) touches hypotenuse
        res2 = check.check_map(g2.to_dict(), quiet=True)
        self.assertTrue(any('crate' in p and 'dist 0.0' in p for p in res2['prism_separation']), res2['prism_separation'])

        # Room-side crate touching the chamfer's east vertex (-256, 384) must fail
        g3 = self._arena()
        g3.chamfer((-384, -384, 384, 384), 'nw', 128, 0, 256)
        g3.fill((-256, 352, -192, 384), 0, 128, 'crate')
        res3 = check.check_map(g3.to_dict(), quiet=True)
        self.assertTrue(any('crate' in p and 'dist 0.0' in p for p in res3['prism_separation']), res3['prism_separation'])

    def test_freestanding_structural_prism_below_floor_flags_touching_crate(self):
        # A freestanding kind=None prism starting at BOT must not treat the floor slab below
        # z=0 as a mounting wall that exempts obstacles touching or near it at floor height.
        g = self._arena()
        g.prism([(-64, -64), (64, -64), (64, 64), (-64, 64)], g.BOT, 256, kind=None)
        g.fill((64, -32, 128, 32), 0, 128, 'crate')
        res = check.check_map(g.to_dict(), quiet=True)
        self.assertTrue(any('crate' in p and 'dist 0.0' in p for p in res['prism_separation']), res['prism_separation'])

        g2 = self._arena()
        g2.prism([(-64, -64), (64, -64), (64, 64), (-64, 64)], g2.BOT, 256, kind=None)
        g2.fill((80, -32, 128, 32), 0, 128, None)             # 16u gap to unnamed wall
        res2 = check.check_map(g2.to_dict(), quiet=True)
        self.assertTrue(any('wall' in p and '16.0' in p for p in res2['prism_separation']), res2['prism_separation'])

    def test_mounting_plane_is_scoped_to_each_floor_band(self):
        # Lower-floor mounting against a raised platform (z=0..128) must not exempt
        # an unrelated upper-floor wall (z=128..256) separated by a 32u gap at z=128.
        g = MiniGrid(-512, 512, -512, 512)
        g.carve((-384, -384, 384, 384), 0, 384)
        g.fill((64, -128, 256, 128), 0, 128, None)
        g.prism([(-64, -64), (64, -64), (64, 64), (-64, 64)], 0, 256, kind=None)
        g.fill((96, -32, 128, 32), 128, 256, None)
        g.spawn(-256, -256, 0, 's1')
        g.spawn(224, 96, 128, 's2')
        res = check.check_map(g.to_dict(), quiet=True)
        self.assertTrue(
            any('wall' in p and 'z=128' in p and '32.0' in p for p in res['prism_separation']),
            res['prism_separation'],
        )

        # Conversely, upper-floor mounting (z=128..256) must not exempt a lower-floor
        # wall (z=0..128) separated by a 32u gap at z=0.
        g2 = MiniGrid(-512, 512, -512, 512)
        g2.carve((-384, -384, 384, 384), 0, 384)
        g2.fill((-256, -128, -128, 128), 112, 128, None)      # nearby z=128 floor, 64u west of prism
        g2.fill((64, -128, 256, 128), 128, 256, None)         # valid upper mounting wall on x=64
        g2.prism([(-64, -64), (64, -64), (64, 64), (-64, 64)], 0, 256, kind=None)
        g2.fill((96, -32, 128, 32), 0, 128, None)             # unrelated 32u gap at z=0
        g2.spawn(-256, -256, 0, 's1')
        g2.spawn(-192, 0, 128, 's2')
        res2 = check.check_map(g2.to_dict(), quiet=True)
        self.assertTrue(
            any('wall' in p and 'z=0' in p and '32.0' in p for p in res2['prism_separation']),
            res2['prism_separation'],
        )

        # Control: valid mounting on both floors (full-height backing wall) still passes.
        g3 = MiniGrid(-512, 512, -512, 512)
        g3.carve((-384, -384, 384, 384), 0, 384)
        g3.fill((-256, -128, -128, 128), 112, 128, None)
        g3.fill((64, -128, 256, 128), 0, 256, None)
        g3.prism([(-64, -64), (64, -64), (64, 64), (-64, 64)], 0, 256, kind=None)
        g3.spawn(-256, -256, 0, 's1')
        g3.spawn(-192, 0, 128, 's2')
        res3 = check.check_map(g3.to_dict(), quiet=True)
        self.assertEqual(res3['prism_separation'], [])

    def test_custom_min_prism_sep_threshold(self):
        g = self._arena()
        g.octagon(-256, 0, r=48)  # x=-300..-212 -> 84u from west wall x=-384
        res64 = check.check_map(g.to_dict(), min_prism_sep=64, quiet=True)
        res96 = check.check_map(g.to_dict(), min_prism_sep=96, quiet=True)
        self.assertEqual(res64['prism_separation'], [])
        self.assertEqual(len(res96['prism_separation']), 1)

    @staticmethod
    def _add_curved_stair(g, cx=-128, cy=-128, r_in=128, r_out=224, steps=8, z0=0, step_h=16,
                          a_start=0.0, a_end=90.0):
        for k in range(steps):
            a0 = math.radians(a_start + (a_end - a_start) * k / steps)
            a1 = math.radians(a_start + (a_end - a_start) * (k + 1) / steps)
            pts = [
                (round(cx + r_in * math.cos(a0), 2), round(cy + r_in * math.sin(a0), 2)),
                (round(cx + r_out * math.cos(a0), 2), round(cy + r_out * math.sin(a0), 2)),
                (round(cx + r_out * math.cos(a1), 2), round(cy + r_out * math.sin(a1), 2)),
                (round(cx + r_in * math.cos(a1), 2), round(cy + r_in * math.sin(a1), 2)),
            ]
            g.prism(pts, z0, z0 + (k + 1) * step_h, kind='stair')

    def test_curved_prism_stair_gives_zero_separation_warnings(self):
        # 8-step curved stair built from prism(..., kind='stair') -> 0 warnings (5.1.0 gave 15)
        g = self._arena()
        self._add_curved_stair(g)
        res = check.check_map(g.to_dict(), quiet=True)
        self.assertEqual(res['prism_separation'], [])

        # Same 8-step curved stair abutting an upper landing platform at z=128 -> still 0 warnings
        g2 = self._arena()
        g2.fill((-256, 0, -128, 96), 0, 128, None)
        self._add_curved_stair(g2)
        res2 = check.check_map(g2.to_dict(), quiet=True)
        self.assertEqual(res2['prism_separation'], [])

        # Non-axial (60 deg) curved stair abutting an axial upper landing at z=128 -> 0 warnings
        g3 = self._arena()
        g3.fill((-128, 128, 64, 256), 0, 128, None)
        self._add_curved_stair(g3, cx=-128, cy=-64, r_in=128, r_out=224, steps=8, a_start=0.0, a_end=60.0)
        res3 = check.check_map(g3.to_dict(), quiet=True)
        self.assertEqual(res3['prism_separation'], [])

    def test_pillar_near_curved_prism_stair_is_still_flagged(self):
        # Pillar prism 40u from the outer curve of the 8-step stair is flagged (both orderings)
        pillar_pts = [(136, -128), (168, -128), (168, -96), (136, -96)]  # 40u east of step 0/1 outer edge x=96
        g_after = self._arena()
        self._add_curved_stair(g_after)
        g_after.prism(pillar_pts, 0, 256, kind='pillar')
        res_after = check.check_map(g_after.to_dict(), quiet=True)
        self.assertTrue(
            any('stair' in p and 'pillar' in p for p in res_after['prism_separation']),
            res_after['prism_separation'],
        )

        g_before = self._arena()
        g_before.prism(pillar_pts, 0, 256, kind='pillar')
        self._add_curved_stair(g_before)
        res_before = check.check_map(g_before.to_dict(), quiet=True)
        self.assertTrue(
            any('stair' in p and 'pillar' in p for p in res_before['prism_separation']),
            res_before['prism_separation'],
        )

        # Grid fill(..., 'pillar') ~38u from the stair is also flagged
        g_fill = self._arena()
        self._add_curved_stair(g_fill)
        g_fill.fill((128, -128, 160, -96), 0, 256, 'pillar')
        res_fill = check.check_map(g_fill.to_dict(), quiet=True)
        self.assertTrue(
            any('stair' in p and 'pillar' in p for p in res_fill['prism_separation']),
            res_fill['prism_separation'],
        )

    def test_two_separate_prism_staircases_too_close_are_flagged(self):
        # Two independent prism staircases separated by a 40u gap must still warn
        g = self._arena()
        for k in range(4):
            x0 = -128 + k * 32
            g.prism([(x0, -128), (x0 + 32, -128), (x0 + 32, -64), (x0, -64)], 0, (k + 1) * 16, kind='stair')
        for k in range(4):
            x0 = -128 + k * 32
            g.prism([(x0, -24), (x0 + 32, -24), (x0 + 32, 40), (x0, 40)], 0, (k + 1) * 16, kind='stair')
        res = check.check_map(g.to_dict(), quiet=True)
        self.assertTrue(
            any('stair' in p and '40.0' in p for p in res['prism_separation']),
            res['prism_separation'],
        )

    def test_wall_gap_beside_prism_stair_is_still_flagged(self):
        # 1. Short ordinary wall 16, 32, or 48u beside any of the first five steps of an 8-step
        # straight prism stair must be flagged (own 'stair' cells must not count as a backing wall).
        for step_idx in range(5):
            for gap in (16, 32, 48):
                g = self._arena()
                for k in range(8):
                    x0 = -128 + k * 32
                    g.prism([(x0, -32), (x0 + 32, -32), (x0 + 32, 32), (x0, 32)], 0, (k + 1) * 16, kind='stair')
                wx0 = -128 + step_idx * 32
                g.fill((wx0, 32 + gap, wx0 + 32, 32 + gap + 32), 0, 128, None)
                res = check.check_map(g.to_dict(), quiet=True)
                self.assertTrue(
                    any('stair' in p and 'wall' in p for p in res['prism_separation']),
                    f'step={step_idx} gap={gap}: {res["prism_separation"]}',
                )

        # Flush backing wall along the side of the stair gives 0 warnings
        g_flush = self._arena()
        for k in range(8):
            x0 = -128 + k * 32
            g_flush.prism([(x0, -32), (x0 + 32, -32), (x0 + 32, 32), (x0, 32)], 0, (k + 1) * 16, kind='stair')
        g_flush.fill((-128, 32, 128, 64), 0, 128, None)
        self.assertEqual(check.check_map(g_flush.to_dict(), quiet=True)['prism_separation'], [])

        # 2. Stair in a room under a wrap-around gallery (room side wall shares landing top z=128):
        # 32u and 48u gaps from the room side wall must still be flagged, while 0u flush passes.
        for gap in (32, 48):
            g = MiniGrid(-512, 512, -512, 512, bot=-128, top=384)
            g.carve((-256, -128, 128, 128), 0, 256)
            g.carve((-256, -256, 256, 256), 128, 256)
            g.spawn(-192, 0, 0, 's1')
            g.spawn(192, 0, 128, 's2')
            sy0 = -128 + gap
            for k in range(8):
                x0 = -128 + k * 32
                g.prism([(x0, sy0), (x0 + 32, sy0), (x0 + 32, sy0 + 64), (x0, sy0 + 64)], 0, (k + 1) * 16, kind='stair')
            res = check.check_map(g.to_dict(), quiet=True)
            self.assertTrue(
                any('stair' in p and 'wall' in p for p in res['prism_separation']),
                f'gallery side-wall gap={gap}: {res["prism_separation"]}',
            )

        g_gal_flush = MiniGrid(-512, 512, -512, 512, bot=-128, top=384)
        g_gal_flush.carve((-256, -128, 128, 128), 0, 256)
        g_gal_flush.carve((-256, -256, 256, 256), 128, 256)
        g_gal_flush.spawn(-192, 0, 0, 's1')
        g_gal_flush.spawn(192, 0, 128, 's2')
        for k in range(8):
            x0 = -128 + k * 32
            g_gal_flush.prism([(x0, -128), (x0 + 32, -128), (x0 + 32, -64), (x0, -64)], 0, (k + 1) * 16, kind='stair')
        self.assertEqual(check.check_map(g_gal_flush.to_dict(), quiet=True)['prism_separation'], [])

    def test_curved_stair_flush_against_curved_wall_passes_and_gapped_warns(self):
        def _add_curved_wall(g, cx, cy, r_in, r_out, segs=8, z0=0, z1=256, a_start=0.0, a_end=90.0):
            for k in range(segs):
                a0 = math.radians(a_start + (a_end - a_start) * k / segs)
                a1 = math.radians(a_start + (a_end - a_start) * (k + 1) / segs)
                pts = [
                    (round(cx + r_in * math.cos(a0), 2), round(cy + r_in * math.sin(a0), 2)),
                    (round(cx + r_out * math.cos(a0), 2), round(cy + r_out * math.sin(a0), 2)),
                    (round(cx + r_out * math.cos(a1), 2), round(cy + r_out * math.sin(a1), 2)),
                    (round(cx + r_in * math.cos(a1), 2), round(cy + r_in * math.sin(a1), 2)),
                ]
                g.prism(pts, z0, z1, kind=None)

        # Flush 8-step curved stair against 8-segment curved_wall in both orderings -> 0 warnings
        for wall_first in (True, False):
            g = self._arena()
            if wall_first:
                _add_curved_wall(g, -128, -128, 224, 256)
                self._add_curved_stair(g, cx=-128, cy=-128, r_in=128, r_out=224)
            else:
                self._add_curved_stair(g, cx=-128, cy=-128, r_in=128, r_out=224)
                _add_curved_wall(g, -128, -128, 224, 256)
            d = g.to_dict()
            d['prism_groups'] = ([1] * 8 + [None] * 8) if wall_first else ([None] * 8 + [1] * 8)
            res = check.check_map(d, quiet=True)
            self.assertEqual(res['prism_separation'], [], f'wall_first={wall_first}: {res["prism_separation"]}')

        # Mismatched step vs wall segment counts on the same arc -> 0 warnings
        for steps, segs in ((6, 3), (6, 12), (8, 6), (8, 12), (10, 6), (12, 8), (12, 16)):
            g_mm = self._arena()
            _add_curved_wall(g_mm, -128, -128, 224, 256, segs=segs)
            self._add_curved_stair(g_mm, cx=-128, cy=-128, r_in=128, r_out=224, steps=steps)
            d_mm = g_mm.to_dict()
            d_mm['prism_groups'] = [1] * segs + [None] * steps
            res_mm = check.check_map(d_mm, quiet=True)
            self.assertEqual(
                res_mm['prism_separation'], [],
                f'steps={steps} segs={segs}: {res_mm["prism_separation"]}',
            )

        # Curved stair inside a 12-sided rotunda() (perimeter wedges backing onto carved box walls)
        # passes with 0 warnings across radii, while a 16u gap inside the rotunda is still flagged.
        core_src = (REPO_ROOT / 'template' / '_core.py').read_text(encoding='utf-8')
        def _rotunda_stair_dict(sides, r, gap=0):
            ns = {}
            exec(core_src, ns)
            ns['SYM'] = 'none'
            ns['rotunda'](0, 0, r, 0, 256, 'hub', sides=sides, sym=False)
            ns['spawn'](0, 0, 0, 's1', sym=False)
            ns['spawn'](48, 0, 0, 's2', sym=False)
            rout = r - gap
            for k in range(8):
                a0 = math.radians(90.0 * k / 8)
                a1 = math.radians(90.0 * (k + 1) / 8)
                ns['prism']([
                    (round((rout - 96) * math.cos(a0), 2), round((rout - 96) * math.sin(a0), 2)),
                    (round(rout * math.cos(a0), 2), round(rout * math.sin(a0), 2)),
                    (round(rout * math.cos(a1), 2), round(rout * math.sin(a1), 2)),
                    (round((rout - 96) * math.cos(a1), 2), round((rout - 96) * math.sin(a1), 2)),
                ], 0, (k + 1) * 16, kind='stair', sym=False)
            return {
                'C': ns['C'], 'XMIN': ns['XMIN'], 'YMIN': ns['YMIN'],
                'NX': ns['NX'], 'NY': ns['NY'], 'BOT': ns['BOT'], 'TOP': ns['TOP'],
                'cols': ns['cols'], 'prisms': ns['PRISMS'],
                'prism_groups': [m.get('group') for m in ns['PRISM_META']],
                'spawns': ns['spawns'], 'items': ns['items'],
            }

        for sides, radii in ((12, (192, 256, 320)), (16, (192, 256, 320)), (32, (192, 256, 320))):
            for r in radii:
                res_rot = check.check_map(_rotunda_stair_dict(sides, r), quiet=True)
                self.assertEqual(
                    res_rot['prism_separation'], [],
                    f'rotunda sides={sides} r={r}: {res_rot["prism_separation"]}',
                )
        for sides in (12, 32):
            res_rot_gap = check.check_map(_rotunda_stair_dict(sides, 256, gap=16), quiet=True)
            self.assertTrue(
                any('stair' in p and 'wall' in p for p in res_rot_gap['prism_separation']),
                f'rotunda gap sides={sides}: {res_rot_gap["prism_separation"]}',
            )

        # Negative control for smooth continuation: a 90-degree corner in the same prism_group
        # 32u past the end of a flush stair must still be flagged.
        g_corner = self._arena()
        g_corner.prism([(256, -256), (288, -256), (288, 256), (256, 256)], 0, 256, kind=None)
        g_corner.prism([(-256, 256), (288, 256), (288, 288), (-256, 288)], 0, 256, kind=None)
        for k in range(8):
            y0 = -32 + k * 32
            g_corner.prism([(160, y0), (256, y0), (256, y0 + 32), (160, y0 + 32)], 0, (k + 1) * 16, kind='stair')
        d_corner = g_corner.to_dict()
        d_corner['prism_groups'] = [1, 1] + [None] * 8
        res_corner = check.check_map(d_corner, quiet=True)
        self.assertTrue(
            any('stair' in p and '32.0' in p for p in res_corner['prism_separation']),
            res_corner['prism_separation'],
        )

        # Curved wall 8u, 16u, or 40u away from the curved stair must still be flagged
        for gap in (8, 16, 40):
            g_gap = self._arena()
            _add_curved_wall(g_gap, -128, -128, 224 + gap, 256 + gap)
            self._add_curved_stair(g_gap, cx=-128, cy=-128, r_in=128, r_out=224)
            d_gap = g_gap.to_dict()
            d_gap['prism_groups'] = [1] * 8 + [None] * 8
            res_gap = check.check_map(d_gap, quiet=True)
            self.assertTrue(
                any('stair' in p and 'wall' in p for p in res_gap['prism_separation']),
                f'curved_wall gap={gap}: {res_gap["prism_separation"]}',
            )

        # Stair whose first step touches a straight prism wall and then curves away must flag the
        # gaps beside the subsequent steps.
        g_away = self._arena()
        g_away.prism([(-128, 0), (192, 0), (192, 32), (-128, 32)], 0, 256, kind=None)
        for k in range(6):
            t0 = math.radians(90.0 - 10.0 * k)
            t1 = math.radians(90.0 - 10.0 * (k + 1))
            g_away.prism([
                (round(128 * math.cos(t1), 2), round(-224 + 128 * math.sin(t1), 2)),
                (round(224 * math.cos(t1), 2), round(-224 + 224 * math.sin(t1), 2)),
                (round(224 * math.cos(t0), 2), round(-224 + 224 * math.sin(t0), 2)),
                (round(128 * math.cos(t0), 2), round(-224 + 128 * math.sin(t0), 2)),
            ], 0, (k + 1) * 16, kind='stair')
        res_away = check.check_map(g_away.to_dict(), quiet=True)
        self.assertGreaterEqual(len(res_away['prism_separation']), 3, res_away['prism_separation'])

        # Straight stair touching an angled prism wall at step 0 only must flag the widening gap
        # beside the remaining steps.
        g_ang = self._arena()
        g_ang.prism([(-128, 32), (128, 80), (128, 112), (-128, 64)], 0, 256, kind=None)
        for k in range(8):
            x0 = -128 + k * 32
            g_ang.prism([(x0, -32), (x0 + 32, -32), (x0 + 32, 32), (x0, 32)], 0, (k + 1) * 16, kind='stair')
        res_ang = check.check_map(g_ang.to_dict(), quiet=True)
        self.assertEqual(len(res_ang['prism_separation']), 7, res_ang['prism_separation'])

        # Wall prism in the same prism_group as a touched segment, but itself 32u away -> flagged
        g_sep = self._arena()
        # Straight 4-step stair touching wall A on +x, with wall B (same prism_group) 32u north
        g_sep.prism([(0, -32), (32, -32), (32, 32), (0, 32)], 0, 256, kind=None)
        g_sep.prism([(-128, 64), (0, 64), (0, 96), (-128, 96)], 0, 256, kind=None)
        for k in range(4):
            x0 = -128 + k * 32
            g_sep.prism([(x0, -32), (x0 + 32, -32), (x0 + 32, 32), (x0, 32)], 0, (k + 1) * 16, kind='stair')
        d_sep = g_sep.to_dict()
        d_sep['prism_groups'] = [1, 1] + [None] * 4
        res_sep = check.check_map(d_sep, quiet=True)
        self.assertTrue(
            any('stair' in p and '32.0' in p for p in res_sep['prism_separation']),
            res_sep['prism_separation'],
        )

    def test_prism_wall_room_wall_gap_and_offset_rotunda_stair(self):
        # 1. Partition prism running into a room wall must NOT exempt exposed room wall cells
        # beyond the partition: 8/16/32/48u gaps from the top step to the room wall must match
        # a fill() partition (2 warns for 8/16u, 1 warn for 32/48u; 0 when flush at 0u).
        for gap, expected in ((8, 2), (16, 2), (32, 1), (48, 1), (0, 0)):
            g_p = MiniGrid(-512, 512, -512, 512)
            g_p.carve((-256, -256, 256, 256), 0, 256)
            g_p.spawn(-192, -192, 0, 's1')
            g_p.spawn(-192, 192, 0, 's2')
            g_p.prism([(0, -32), (256, -32), (256, 0), (0, 0)], 0, 256, kind=None)
            x_end = 256 - gap
            for k in range(8):
                x0 = x_end - (8 - k) * 32
                g_p.prism([(x0, 0), (x0 + 32, 0), (x0 + 32, 64), (x0, 64)], 0, (k + 1) * 16, kind='stair')
            res_p = check.check_map(g_p.to_dict(), quiet=True)['prism_separation']

            g_f = MiniGrid(-512, 512, -512, 512)
            g_f.carve((-256, -256, 256, 256), 0, 256)
            g_f.spawn(-192, -192, 0, 's1')
            g_f.spawn(-192, 192, 0, 's2')
            g_f.fill((0, -32, 256, 0), 0, 256, None)
            for k in range(8):
                x0 = x_end - (8 - k) * 32
                g_f.prism([(x0, 0), (x0 + 32, 0), (x0 + 32, 64), (x0, 64)], 0, (k + 1) * 16, kind='stair')
            res_f = check.check_map(g_f.to_dict(), quiet=True)['prism_separation']

            self.assertEqual(len(res_p), expected, f'partition gap={gap}: {res_p}')
            self.assertEqual(len(res_p), len(res_f), f'partition gap={gap}: prism={res_p} fill={res_f}')

        # Stub 16u wall right on the partition boundary y=[0,16] must still be flagged (no grazing exemption)
        g_stub = MiniGrid(-512, 512, -512, 512)
        g_stub.carve((-256, -256, 384, 256), 0, 256)
        g_stub.spawn(-192, -192, 0, 's1')
        g_stub.spawn(-192, 192, 0, 's2')
        g_stub.prism([(0, -32), (256, -32), (256, 0), (0, 0)], 0, 256, kind=None)
        g_stub.fill((256, 0, 272, 16), 0, 256, None)
        g_stub.prism([(208, 0), (240, 0), (240, 64), (208, 64)], 0, 64, kind='stair')
        res_stub = check.check_map(g_stub.to_dict(), quiet=True)['prism_separation']
        self.assertTrue(
            any('stair' in p and '16.0' in p for p in res_stub),
            res_stub,
        )

        # Freestanding partition prism must not exempt a grid wall 32u across open air on the stair side
        g_free = self._arena()
        g_free.prism([(0, -128), (32, -128), (32, 128), (0, 128)], 0, 256, kind=None)
        g_free.fill((128, -64, 160, 64), 0, 256, None)
        for k in range(8):
            y0 = -128 + k * 32
            g_free.prism([(32, y0), (96, y0), (96, y0 + 32), (32, y0 + 32)], 0, (k + 1) * 16, kind='stair')
        res_free = check.check_map(g_free.to_dict(), quiet=True)['prism_separation']
        self.assertTrue(
            any('stair' in p and '32.0' in p for p in res_free),
            res_free,
        )

        # 2. Step touching a chamfer() must still flag 16/32/48u gaps to the room's exposed side wall
        for gap in (16, 32, 48):
            g_ch = MiniGrid(-512, 512, -512, 512)
            g_ch.carve((-256, -256, 256, 256), 0, 256)
            g_ch.spawn(-192, -192, 0, 's1')
            g_ch.spawn(-192, 192, 0, 's2')
            g_ch.chamfer((-256, -256, 256, 256), 'ne', 128, 0, 256)
            x1 = 256 - gap
            y1 = 128 + gap
            g_ch.prism([(x1 - 32, y1 - 64), (x1, y1 - 64), (x1, y1), (x1 - 32, y1)], 0, 64, kind='stair')
            res_ch = check.check_map(g_ch.to_dict(), quiet=True)['prism_separation']
            self.assertTrue(
                any('stair' in p and f'{gap:.1f}' in p for p in res_ch),
                f'chamfer gap={gap}: {res_ch}',
            )

        # 3. 6-step stair beside an 8-segment curved_wall mounted on a room wall, stopping short
        # of the room wall -> exposed room wall gap is still flagged.
        g_cw = MiniGrid(-512, 512, -512, 512)
        g_cw.carve((-256, 0, 256, 256), 0, 256)
        g_cw.spawn(-192, 64, 0, 's1')
        g_cw.spawn(-192, 192, 0, 's2')
        for k in range(8):
            a0 = math.radians(90.0 * k / 8)
            a1 = math.radians(90.0 * (k + 1) / 8)
            g_cw.prism([
                (round(192 * math.cos(a0), 2), round(192 * math.sin(a0), 2)),
                (round(224 * math.cos(a0), 2), round(224 * math.sin(a0), 2)),
                (round(224 * math.cos(a1), 2), round(224 * math.sin(a1), 2)),
                (round(192 * math.cos(a1), 2), round(192 * math.sin(a1), 2)),
            ], 0, 256, kind=None)
        for k in range(6):
            a0 = math.radians(15.0 + 75.0 * k / 6)
            a1 = math.radians(15.0 + 75.0 * (k + 1) / 6)
            g_cw.prism([
                (round(128 * math.cos(a0), 2), round(128 * math.sin(a0), 2)),
                (round(192 * math.cos(a0), 2), round(192 * math.sin(a0), 2)),
                (round(192 * math.cos(a1), 2), round(192 * math.sin(a1), 2)),
                (round(128 * math.cos(a1), 2), round(128 * math.sin(a1), 2)),
            ], 0, (k + 1) * 16, kind='stair')
        d_cw = g_cw.to_dict()
        d_cw['prism_groups'] = [1] * 8 + [None] * 6
        res_cw = check.check_map(d_cw, quiet=True)['prism_separation']
        self.assertTrue(
            any('stair' in p and 'wall @' in p for p in res_cw),
            res_cw,
        )

        # 4. 12-sided rotunda() at r=160 and r=192 with offset stair start angles (20..110, 35..125)
        # gives 0 warnings because the carved box walls are sealed behind the rotunda's prism_group.
        import re
        core_src = (REPO_ROOT / 'template' / '_core.py').read_text(encoding='utf-8')
        core_src = re.sub(r'XMIN,\s*XMAX\s*=\s*-?\d+,\s*\d+', 'XMIN, XMAX = -512, 512', core_src)
        core_src = re.sub(r'YMIN,\s*YMAX\s*=\s*-?\d+,\s*\d+', 'YMIN, YMAX = -512, 512', core_src)
        for r in (160, 192):
            for a_start in (20.0, 35.0):
                ns = {}
                exec(core_src, ns)
                ns['SYM'] = 'none'
                ns['rotunda'](0, 0, r, 0, 256, 'hub', sides=12, sym=False)
                ns['spawn'](0, 0, 0, 's1', sym=False)
                ns['spawn'](32, 0, 0, 's2', sym=False)
                for k in range(8):
                    t0 = math.radians(a_start + 90.0 * k / 8)
                    t1 = math.radians(a_start + 90.0 * (k + 1) / 8)
                    ns['prism']([
                        (round((r - 64) * math.cos(t0), 2), round((r - 64) * math.sin(t0), 2)),
                        (round(r * math.cos(t0), 2), round(r * math.sin(t0), 2)),
                        (round(r * math.cos(t1), 2), round(r * math.sin(t1), 2)),
                        (round((r - 64) * math.cos(t1), 2), round((r - 64) * math.sin(t1), 2)),
                    ], 0, (k + 1) * 16, kind='stair', sym=False)
                d_rot = {
                    'C': ns['C'], 'XMIN': ns['XMIN'], 'YMIN': ns['YMIN'],
                    'NX': ns['NX'], 'NY': ns['NY'], 'BOT': ns['BOT'], 'TOP': ns['TOP'],
                    'cols': ns['cols'], 'prisms': ns['PRISMS'],
                    'prism_groups': [m.get('group') for m in ns['PRISM_META']],
                    'spawns': ns['spawns'], 'items': ns['items'],
                }
                res_rot = check.check_map(d_rot, quiet=True)['prism_separation']
                self.assertEqual(res_rot, [], f'rotunda 12 r={r} a0={a_start}: {res_rot}')

    def test_spiral_stair_around_low_sided_structural_column(self):
        # Spiral prism stair wrapped flush around a 6-, 8-, or 12-sided cylinder(..., kind=None):
        # interior steps spanning flat faces (up to 16u sagitta) are exempt when bracketed by
        # lower and higher touching steps, while gapped columns and kind='pillar' stay flagged.
        def _spiral_col(sides, r_col, steps=12, gap=0, kind=None, a_start=None):
            g = self._arena()
            a0 = (180.0 / sides) if a_start is None else a_start
            col_pts = [
                (round(r_col * math.cos(math.radians(a0 + 360.0 * k / sides)), 2),
                 round(r_col * math.sin(math.radians(a0 + 360.0 * k / sides)), 2))
                for k in range(sides)
            ]
            g.prism(col_pts, 0, 256, kind=kind)
            rin = r_col + gap
            for k in range(steps):
                t0 = math.radians(a0 + 180.0 * k / steps)
                t1 = math.radians(a0 + 180.0 * (k + 1) / steps)
                g.prism([
                    (round(rin * math.cos(t0), 2), round(rin * math.sin(t0), 2)),
                    (round((rin + 80) * math.cos(t0), 2), round((rin + 80) * math.sin(t0), 2)),
                    (round((rin + 80) * math.cos(t1), 2), round((rin + 80) * math.sin(t1), 2)),
                    (round(rin * math.cos(t1), 2), round(rin * math.sin(t1), 2)),
                ], 0, (k + 1) * 16, kind='stair')
            return check.check_map(g.to_dict(), quiet=True)['prism_separation']

        for sides, r_col in ((6, 64), (6, 96), (8, 64), (8, 96), (12, 96)):
            warns = _spiral_col(sides, r_col, steps=12, gap=0, kind=None)
            self.assertEqual(warns, [], f'sides={sides} r={r_col}: {warns}')

        # 16u gap around 8-sided kind=None column (no step touches) -> still flagged
        warns_gap = _spiral_col(8, 64, steps=12, gap=16, kind=None)
        self.assertGreaterEqual(len(warns_gap), 10, warns_gap)

        # Flush around freestanding kind='pillar' column -> still flagged
        warns_pil = _spiral_col(8, 64, steps=12, gap=0, kind='pillar')
        self.assertGreaterEqual(len(warns_pil), 10, warns_pil)

        # Disjoint wall B in the same prism_group 12u from an interior step -> still flagged
        g_disj = self._arena()
        g_disj.prism([(-128, -64), (0, -64), (0, -32), (-128, -32)], 0, 256, kind=None)
        g_disj.prism([(-96, 44), (-32, 44), (-32, 76), (-96, 76)], 0, 256, kind=None)
        for k in range(4):
            x0 = -128 + k * 32
            g_disj.prism([(x0, -32), (x0 + 32, -32), (x0 + 32, 32), (x0, 32)], 0, (k + 1) * 16, kind='stair')
        d_disj = g_disj.to_dict()
        d_disj['prism_groups'] = [1, 1] + [None] * 4
        res_disj = check.check_map(d_disj, quiet=True)['prism_separation']
        self.assertTrue(
            any('stair' in p and '12.0' in p for p in res_disj),
            res_disj,
        )

    def test_prism_stair_running_past_wall_end(self):
        # 1. Straight stair running 1..4 steps past either end of a prism() partition gives 0
        # warnings (matching a fill() partition), because the stair's own steps fill the space.
        for past in (1, 2, 3, 4):
            for end in ('top', 'bottom'):
                g_p = MiniGrid(-512, 512, -512, 512)
                g_p.carve((-384, -256, 384, 256), 0, 256)
                g_p.spawn(-320, -192, 0, 's1')
                g_p.spawn(-320, 192, 0, 's2')
                g_p.prism([(-128, -32), (0, -32), (0, 0), (-128, 0)], 0, 256, kind=None)
                x_start = -(8 - past) * 32 if end == 'top' else -128 - past * 32
                for k in range(8):
                    x0 = x_start + k * 32
                    g_p.prism([(x0, 0), (x0 + 32, 0), (x0 + 32, 64), (x0, 64)], 0, (k + 1) * 16, kind='stair')
                res_p = check.check_map(g_p.to_dict(), quiet=True)['prism_separation']

                g_f = MiniGrid(-512, 512, -512, 512)
                g_f.carve((-384, -256, 384, 256), 0, 256)
                g_f.spawn(-320, -192, 0, 's1')
                g_f.spawn(-320, 192, 0, 's2')
                g_f.fill((-128, -32, 0, 0), 0, 256, None)
                for k in range(8):
                    x0 = x_start + k * 32
                    g_f.prism([(x0, 0), (x0 + 32, 0), (x0 + 32, 64), (x0, 64)], 0, (k + 1) * 16, kind='stair')
                res_f = check.check_map(g_f.to_dict(), quiet=True)['prism_separation']

                self.assertEqual(res_p, [], f'straight past={past} end={end}: {res_p}')
                self.assertEqual(res_f, [], f'fill past={past} end={end}: {res_f}')

        # 2. Curved 90-deg stair running past a shorter 45/60/75-deg curved_wall() (and 120/150-deg
        # stair running past a 90-deg curved_wall()) gives 0 warnings.
        for r, wdeg, segs, sdeg, steps in (
            (160, 45, 4, 90, 8),
            (192, 60, 6, 90, 8),
            (256, 75, 6, 90, 8),
            (192, 90, 8, 120, 10),
            (256, 90, 8, 150, 12),
        ):
            g_c = MiniGrid(-512, 512, -512, 512)
            g_c.carve((-448, -448, 448, 448), 0, 256)
            g_c.spawn(-384, -384, 0, 's1')
            g_c.spawn(-384, 384, 0, 's2')
            for k in range(segs):
                a0 = math.radians(wdeg * k / segs)
                a1 = math.radians(wdeg * (k + 1) / segs)
                g_c.prism([
                    (round(r * math.cos(a0), 2), round(r * math.sin(a0), 2)),
                    (round((r + 32) * math.cos(a0), 2), round((r + 32) * math.sin(a0), 2)),
                    (round((r + 32) * math.cos(a1), 2), round((r + 32) * math.sin(a1), 2)),
                    (round(r * math.cos(a1), 2), round(r * math.sin(a1), 2)),
                ], 0, 256, kind=None)
            for k in range(steps):
                a0 = math.radians(sdeg * k / steps)
                a1 = math.radians(sdeg * (k + 1) / steps)
                g_c.prism([
                    (round((r - 64) * math.cos(a0), 2), round((r - 64) * math.sin(a0), 2)),
                    (round(r * math.cos(a0), 2), round(r * math.sin(a0), 2)),
                    (round(r * math.cos(a1), 2), round(r * math.sin(a1), 2)),
                    (round((r - 64) * math.cos(a1), 2), round((r - 64) * math.sin(a1), 2)),
                ], 0, (k + 1) * 16, kind='stair')
            d_c = g_c.to_dict()
            d_c['prism_groups'] = [1] * segs + [None] * steps
            res_c = check.check_map(d_c, quiet=True)['prism_separation']
            self.assertEqual(res_c, [], f'curved r={r} wdeg={wdeg} sdeg={sdeg}: {res_c}')

        # 3. Real gaps remain flagged:
        # (a) 16u gap beside a prism partition (no step touches)
        g_gap = MiniGrid(-512, 512, -512, 512)
        g_gap.carve((-384, -256, 384, 256), 0, 256)
        g_gap.spawn(-320, -192, 0, 's1')
        g_gap.spawn(-320, 192, 0, 's2')
        g_gap.prism([(-128, -32), (0, -32), (0, 0), (-128, 0)], 0, 256, kind=None)
        for k in range(8):
            x0 = -128 + k * 32
            g_gap.prism([(x0, 16), (x0 + 32, 16), (x0 + 32, 80), (x0, 80)], 0, (k + 1) * 16, kind='stair')
        res_gap = check.check_map(g_gap.to_dict(), quiet=True)['prism_separation']
        self.assertTrue(any('stair' in p and '16.0' in p for p in res_gap), res_gap)

        # (b) Straight stair touching an angled wall at step 0, diverging at 15 deg
        g_ang = MiniGrid(-512, 512, -512, 512)
        g_ang.carve((-384, -256, 384, 256), 0, 256)
        g_ang.spawn(-320, -192, 0, 's1')
        g_ang.spawn(-320, 192, 0, 's2')
        rad = math.radians(15.0)
        dx, dy = 256 * math.cos(-rad), 256 * math.sin(-rad)
        nx, ny = math.sin(-rad) * 32, -math.cos(-rad) * 32
        g_ang.prism([(0, 0), (nx, ny), (dx + nx, dy + ny), (dx, dy)], 0, 256, kind=None)
        for k in range(8):
            x0 = k * 32
            g_ang.prism([(x0, 0), (x0 + 32, 0), (x0 + 32, 64), (x0, 64)], 0, (k + 1) * 16, kind='stair')
        res_ang = check.check_map(g_ang.to_dict(), quiet=True)['prism_separation']
        self.assertGreaterEqual(len(res_ang), 4, res_ang)

        # (c) Upper-story step with a real 32u gap to a full-height wall directly over a lower
        # story step (>= 128u below) must NOT be exempted by the distant lower step.
        g_story = MiniGrid(-512, 512, -512, 512, bot=-64, top=384)
        g_story.carve((-384, -256, 384, 256), 0, 160)
        g_story.carve((-384, -256, 384, 256), 192, 320)
        g_story.spawn(-320, -192, 0, 's1')
        g_story.spawn(-320, 192, 192, 's2')
        g_story.prism([(0, -64), (32, -64), (32, 64), (0, 64)], 0, 320, kind=None)
        # Lower flight touching wall at x=0, upper flight in same prism_group 32u away at z=192..224
        g_story.prism([(-64, -32), (0, -32), (0, 32), (-64, 32)], 0, 32, kind='stair')
        g_story.prism([(-96, -32), (-32, -32), (-32, 32), (-96, 32)], 192, 224, kind='stair')
        d_story = g_story.to_dict()
        d_story['prism_groups'] = [None, 1, 1]
        res_story = check.check_map(d_story, quiet=True)['prism_separation']
        self.assertTrue(any('stair' in p and '32.0' in p for p in res_story), res_story)

    def test_prism_stair_setback_step_or_landing_flagged_all_orientations(self):
        # All 8 dihedral symmetries (4 rotations x 2 mirrors); ensure CCW vertex order after mirror.
        def _xform_poly(pts, rot, mirror):
            out = []
            for x, y in pts:
                if mirror:
                    x = -x
                for _ in range(rot):
                    x, y = -y, x
                out.append((x, y))
            area2 = sum(
                out[i][0] * out[(i + 1) % len(out)][1] - out[(i + 1) % len(out)][0] * out[i][1]
                for i in range(len(out))
            )
            if area2 < 0:
                out.reverse()
            return out

        def _rect(x0, y0, x1, y1):
            return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

        # 1. 3 steps touch a prism() wall, then a 128u top landing set back 16, 32, or 48u:
        # must be flagged in all 8 orientations.
        for gap in (16, 32, 48):
            for rot in range(4):
                for mirror in (False, True):
                    g = MiniGrid(-512, 512, -512, 512)
                    g.carve((-384, -384, 384, 384), 0, 256)
                    g.spawn(-320, -320, 0, 's1')
                    g.spawn(320, 320, 0, 's2')
                    g.prism(_xform_poly(_rect(-128, -32, 160, 0), rot, mirror), 0, 256, kind=None)
                    for k in range(3):
                        x0 = -128 + k * 32
                        g.prism(
                            _xform_poly(_rect(x0, 0, x0 + 32, 64), rot, mirror),
                            0, (k + 1) * 16, kind='stair',
                        )
                    g.prism(
                        _xform_poly(_rect(-32, gap, 96, gap + 64), rot, mirror),
                        0, 64, kind='stair',
                    )
                    res = check.check_map(g.to_dict(), quiet=True)['prism_separation']
                    self.assertTrue(
                        any('stair' in p and f'{gap:.1f}' in p for p in res),
                        f'landing gap={gap} rot={rot} mirror={mirror}: {res}',
                    )

        # 2. One 32u step mid-stair set back 32 or 48u between wall-touching steps
        # (<= 16u bracketed interior steps are intentionally allowed by _step_wall_hits for
        # low-sided spiral column sagitta): must be flagged in all 8 orientations.
        for gap in (32, 48):
            for rot in range(4):
                for mirror in (False, True):
                    g = MiniGrid(-512, 512, -512, 512)
                    g.carve((-384, -384, 384, 384), 0, 256)
                    g.spawn(-320, -320, 0, 's1')
                    g.spawn(320, 320, 0, 's2')
                    g.prism(_xform_poly(_rect(-128, -32, 128, 0), rot, mirror), 0, 256, kind=None)
                    for k in range(5):
                        x0 = -128 + k * 32
                        y0 = gap if k == 2 else 0
                        g.prism(
                            _xform_poly(_rect(x0, y0, x0 + 32, y0 + 64), rot, mirror),
                            0, (k + 1) * 16, kind='stair',
                        )
                    res = check.check_map(g.to_dict(), quiet=True)['prism_separation']
                    self.assertTrue(
                        any('stair' in p and f'{gap:.1f}' in p for p in res),
                        f'mid-step gap={gap} rot={rot} mirror={mirror}: {res}',
                    )

        # 3. Narrow 16u mid-stair step set back 32u with a wall vertex aligned on one step edge:
        # duplicate vertex-to-vertex shortest lines must not skew the midpoint toward that edge.
        g_dup = MiniGrid(-512, 512, -512, 512)
        g_dup.carve((-384, -384, 384, 384), 0, 256)
        g_dup.spawn(-320, -320, 0, 's1')
        g_dup.spawn(320, 320, 0, 's2')
        g_dup.prism(_rect(0, -32, 160, 0), 0, 256, kind=None)
        g_dup.prism(_rect(-32, 0, 0, 64), 0, 16, kind='stair')
        g_dup.prism(_rect(0, 32, 16, 96), 0, 32, kind='stair')
        g_dup.prism(_rect(16, 0, 48, 64), 0, 48, kind='stair')
        g_dup.prism(_rect(48, 0, 80, 64), 0, 64, kind='stair')
        res_dup = check.check_map(g_dup.to_dict(), quiet=True)['prism_separation']
        self.assertTrue(any('stair' in p and '32.0' in p for p in res_dup), res_dup)

        # 4. Same set-back top landing (16/32/48u) and mid-stair step (16/32/48u) beside a fill()
        # wall must also be flagged in all 8 orientations, while a straight stair ending flush
        # against a perpendicular room wall (top or bottom) still gives 0 warnings.
        def _xform_box(x0, y0, x1, y1, rot, mirror):
            pts = _xform_poly(_rect(x0, y0, x1, y1), rot, mirror)
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            return (min(xs), min(ys), max(xs), max(ys))

        def _sep_only(d_):
            cols_ = d_['cols']
            nx_, ny_, bot_, top_ = d_['NX'], d_['NY'], d_['BOT'], d_['TOP']
            air_ = []
            for ii in range(nx_):
                row_ = []
                for jj in range(ny_):
                    spans_ = []
                    cur_ = bot_
                    for aa, bb, _mm in sorted(cols_[ii][jj]):
                        if aa > cur_:
                            spans_.append((cur_, aa))
                        if bb > cur_:
                            cur_ = bb
                    if cur_ < top_:
                        spans_.append((cur_, top_))
                    row_.append(spans_)
                air_.append(row_)
            return check.check_prism_separation(d_, air_)

        for gap in (16, 32, 48):
            for rot in range(4):
                for mirror in (False, True):
                    g_fl = MiniGrid(-512, 512, -512, 512)
                    g_fl.carve((-384, -384, 384, 384), 0, 256)
                    g_fl.spawn(-320, -320, 0, 's1')
                    g_fl.spawn(320, 320, 0, 's2')
                    g_fl.fill(_xform_box(-128, -32, 160, 0, rot, mirror), 0, 256, None)
                    for k in range(3):
                        x0 = -128 + k * 32
                        g_fl.prism(
                            _xform_poly(_rect(x0, 0, x0 + 32, 64), rot, mirror),
                            0, (k + 1) * 16, kind='stair',
                        )
                    g_fl.prism(
                        _xform_poly(_rect(-32, gap, 96, gap + 64), rot, mirror),
                        0, 64, kind='stair',
                    )
                    res_fl = (
                        check.check_map(g_fl.to_dict(), quiet=True)['prism_separation']
                        if (rot == 0 and not mirror) else _sep_only(g_fl.to_dict())
                    )
                    self.assertTrue(
                        any('stair' in p and f'{gap:.1f}' in p for p in res_fl),
                        f'fill landing gap={gap} rot={rot} mirror={mirror}: {res_fl}',
                    )

                    g_fm = MiniGrid(-512, 512, -512, 512)
                    g_fm.carve((-384, -384, 384, 384), 0, 256)
                    g_fm.spawn(-320, -320, 0, 's1')
                    g_fm.spawn(320, 320, 0, 's2')
                    g_fm.fill(_xform_box(-128, -32, 128, 0, rot, mirror), 0, 256, None)
                    for k in range(5):
                        x0 = -128 + k * 32
                        y0 = gap if k == 2 else 0
                        g_fm.prism(
                            _xform_poly(_rect(x0, y0, x0 + 32, y0 + 64), rot, mirror),
                            0, (k + 1) * 16, kind='stair',
                        )
                    res_fm = (
                        check.check_map(g_fm.to_dict(), quiet=True)['prism_separation']
                        if (rot == 0 and not mirror) else _sep_only(g_fm.to_dict())
                    )
                    self.assertTrue(
                        any('stair' in p and f'{gap:.1f}' in p for p in res_fm),
                        f'fill mid-step gap={gap} rot={rot} mirror={mirror}: {res_fm}',
                    )

        # Curved stair touching a straight fill() or prism() wall tangentially and curving away -> flagged
        for wall_kind in ('fill', 'prism'):
            g_faway = MiniGrid(-512, 512, -512, 512)
            g_faway.carve((-384, -384, 384, 384), 0, 256)
            g_faway.spawn(-320, -320, 0, 's1')
            g_faway.spawn(320, 320, 0, 's2')
            if wall_kind == 'fill':
                g_faway.fill((-128, 0, 192, 32), 0, 256, None)
            else:
                g_faway.prism(_rect(-128, 0, 192, 32), 0, 256, kind=None)
            for k in range(6):
                t0 = math.radians(90.0 - 10.0 * k)
                t1 = math.radians(90.0 - 10.0 * (k + 1))
                g_faway.prism([
                    (round(128 * math.cos(t1), 2), round(-224 + 128 * math.sin(t1), 2)),
                    (round(224 * math.cos(t1), 2), round(-224 + 224 * math.sin(t1), 2)),
                    (round(224 * math.cos(t0), 2), round(-224 + 224 * math.sin(t0), 2)),
                    (round(128 * math.cos(t0), 2), round(-224 + 128 * math.sin(t0), 2)),
                ], 0, (k + 1) * 16, kind='stair')
            res_faway = check.check_map(g_faway.to_dict(), quiet=True)['prism_separation']
            self.assertGreaterEqual(len(res_faway), 3, f'{wall_kind}: {res_faway}')

        # Straight stair ending flush against a full perpendicular room wall -> 0 warnings
        g_perp = MiniGrid(-512, 512, -512, 512)
        g_perp.carve((-256, -256, 128, 256), 0, 256)
        g_perp.spawn(-192, -192, 0, 's1')
        g_perp.spawn(-192, 192, 0, 's2')
        for k in range(8):
            x0 = -128 + k * 32
            g_perp.prism(_rect(x0, 0, x0 + 32, 64), 0, (k + 1) * 16, kind='stair')
        self.assertEqual(check.check_map(g_perp.to_dict(), quiet=True)['prism_separation'], [])

        # Separate collinear fill() wall across a 64u doorway (untouched by any step) -> flagged
        g_door = MiniGrid(-512, 512, -512, 512)
        g_door.carve((-384, -384, 384, 384), 0, 256)
        g_door.spawn(-320, -320, 0, 's1')
        g_door.spawn(320, 320, 0, 's2')
        g_door.fill((-128, -32, -32, 0), 0, 256, None)
        g_door.fill((32, -32, 160, 0), 0, 256, None)
        for k in range(3):
            x0 = -128 + k * 32
            g_door.prism(_rect(x0, 0, x0 + 32, 64), 0, (k + 1) * 16, kind='stair')
        g_door.prism(_rect(-32, 16, 128, 80), 0, 64, kind='stair')
        res_door = check.check_map(g_door.to_dict(), quiet=True)['prism_separation']
        self.assertTrue(any('stair' in p and '16.0' in p for p in res_door), res_door)

        # Upper-story step with a real 32u gap to a full-height fill() wall over a lower touching
        # flight in the same prism_group -> flagged
        g_fstory = MiniGrid(-512, 512, -512, 512, bot=-64, top=384)
        g_fstory.carve((-384, -256, 384, 256), 0, 160)
        g_fstory.carve((-384, -256, 384, 256), 192, 320)
        g_fstory.spawn(-320, -192, 0, 's1')
        g_fstory.spawn(-320, 192, 192, 's2')
        g_fstory.fill((0, -64, 32, 64), 0, 320, None)
        g_fstory.prism(_rect(-64, -32, 0, 32), 0, 32, kind='stair')
        g_fstory.prism(_rect(-96, -32, -32, 32), 192, 224, kind='stair')
        d_fstory = g_fstory.to_dict()
        d_fstory['prism_groups'] = [1, 1]
        res_fstory = check.check_map(d_fstory, quiet=True)['prism_separation']
        self.assertTrue(any('stair' in p and '32.0' in p for p in res_fstory), res_fstory)

        # 5. Real gaps on curved/dogleg stairs leaving an end-on wall stay flagged on both
        # prism() and fill() walls: (a) quarter-turn stopping 32u short of the second corner wall,
        # (b) 150-deg curve turning back to stop 32u shy of the anchor wall, and (c) dogleg
        # turning 90 deg into a parallel run 32u off the anchor wall.
        for wall_kind in ('prism', 'fill'):
            g_short = MiniGrid(-512, 512, -512, 512)
            g_short.carve((-448, -448, 448, 448), 0, 256)
            if wall_kind == 'prism':
                g_short.prism(_rect(0, -32, 448, 0), 0, 256, kind=None)
                g_short.prism(_rect(-32, 0, 0, 448), 0, 256, kind=None)
            else:
                g_short.fill((0, -32, 448, 0), 0, 256, None)
                g_short.fill((-32, 0, 0, 448), 0, 256, None)
            for k in range(8):
                a0 = math.radians(90.0 * k / 8)
                a1 = math.radians(90.0 * (k + 1) / 8)
                g_short.prism([
                    (round(32 + 64 * math.cos(a0), 2), round(64 * math.sin(a0), 2)),
                    (round(32 + 160 * math.cos(a0), 2), round(160 * math.sin(a0), 2)),
                    (round(32 + 160 * math.cos(a1), 2), round(160 * math.sin(a1), 2)),
                    (round(32 + 64 * math.cos(a1), 2), round(64 * math.sin(a1), 2)),
                ], 0, (k + 1) * 16, kind='stair')
            res_short = _sep_only(g_short.to_dict())
            self.assertTrue(any('32.0' in p for p in res_short), f'short {wall_kind}: {res_short}')

            g_ret = MiniGrid(-512, 512, -512, 512)
            g_ret.carve((-448, -448, 448, 448), 0, 256)
            if wall_kind == 'prism':
                g_ret.prism(_rect(-448, -32, 448, 0), 0, 256, kind=None)
            else:
                g_ret.fill((-448, -32, 448, 0), 0, 256, None)
            for k in range(10):
                a0 = math.radians(150.0 * k / 10)
                a1 = math.radians(150.0 * (k + 1) / 10)
                g_ret.prism([
                    (round(64 * math.cos(a0), 2), round(64 * math.sin(a0), 2)),
                    (round(160 * math.cos(a0), 2), round(160 * math.sin(a0), 2)),
                    (round(160 * math.cos(a1), 2), round(160 * math.sin(a1), 2)),
                    (round(64 * math.cos(a1), 2), round(64 * math.sin(a1), 2)),
                ], 0, (k + 1) * 16, kind='stair')
            res_ret = _sep_only(g_ret.to_dict())
            self.assertTrue(len(res_ret) > 0, f'150-deg return {wall_kind}: {res_ret}')

            g_dog = MiniGrid(-512, 512, -512, 512)
            g_dog.carve((-448, -448, 448, 448), 0, 256)
            if wall_kind == 'prism':
                g_dog.prism(_rect(-448, -32, 448, 0), 0, 256, kind=None)
            else:
                g_dog.fill((-448, -32, 448, 0), 0, 256, None)
            g_dog.prism(_rect(64, 0, 128, 32), 0, 16, kind='stair')
            g_dog.prism(_rect(64, 32, 128, 96), 0, 32, kind='stair')
            g_dog.prism(_rect(0, 32, 64, 96), 0, 48, kind='stair')
            g_dog.prism(_rect(-64, 32, 0, 96), 0, 64, kind='stair')
            res_dog = _sep_only(g_dog.to_dict())
            self.assertTrue(any('32.0' in p for p in res_dog), f'dogleg {wall_kind}: {res_dog}')

    def test_prism_stair_quarter_turn_corner_and_sunk_no_false_warnings(self):
        """Quarter-turn curved stairs starting/ending flush on room, fill(), or prism() walls
        (including tight 64u inner radius, odd step counts, narrower walls, 45-deg walls, and
        curved_stairs() thick=16/None) and straight stairs sunk 1-16u into a wall must produce 0
        warnings while still catching real gaps opposite sunk steps or set back beside them."""
        def _sep_only(d_):
            cols_ = d_['cols']
            nx_, ny_, bot_, top_ = d_['NX'], d_['NY'], d_['BOT'], d_['TOP']
            air_ = []
            for ii in range(nx_):
                row_ = []
                for jj in range(ny_):
                    spans_ = []
                    cur_ = bot_
                    for aa, bb, _mm in sorted(cols_[ii][jj]):
                        if aa > cur_:
                            spans_.append((cur_, aa))
                        if bb > cur_:
                            cur_ = bb
                    if cur_ < top_:
                        spans_.append((cur_, top_))
                    row_.append(spans_)
                air_.append(row_)
            return check.check_prism_separation(d_, air_)

        for wall_type in ('room', 'fill', 'prism'):
            for corner in (True, False):
                for r_in in (64, 96, 128, 192, 256):
                    for n_steps in (6, 7, 8, 9, 11, 12):
                        g = MiniGrid(-512, 512, -512, 512)
                        if wall_type == 'room':
                            if corner:
                                g.carve((0, 0, 448, 448), 0, 256)
                            else:
                                g.carve((-448, 0, 448, 448), 0, 256)
                        elif wall_type == 'fill':
                            g.carve((-448, -448, 448, 448), 0, 256)
                            g.fill((0, -32, 448, 0), 0, 256, None)
                            if corner:
                                g.fill((-32, 0, 0, 448), 0, 256, None)
                        else:
                            g.carve((-448, -448, 448, 448), 0, 256)
                            g.prism([(0, -32), (448, -32), (448, 0), (0, 0)], 0, 256, kind=None)
                            if corner:
                                g.prism([(-32, 0), (0, 0), (0, 448), (-32, 448)], 0, 256, kind=None)
                        g.spawn(384, 384, 0, 's1')
                        g.spawn(384, 320, 0, 's2')
                        r_out = r_in + 96
                        for k in range(n_steps):
                            a0 = math.radians(90.0 * k / n_steps)
                            a1 = math.radians(90.0 * (k + 1) / n_steps)
                            g.prism([
                                (round(r_in * math.cos(a0), 2), round(r_in * math.sin(a0), 2)),
                                (round(r_out * math.cos(a0), 2), round(r_out * math.sin(a0), 2)),
                                (round(r_out * math.cos(a1), 2), round(r_out * math.sin(a1), 2)),
                                (round(r_in * math.cos(a1), 2), round(r_in * math.sin(a1), 2)),
                            ], 0, (k + 1) * 16, kind='stair')
                        res = (
                            check.check_map(g.to_dict(), quiet=True)['prism_separation']
                            if (r_in in (64, 96) and n_steps in (7, 12)) else _sep_only(g.to_dict())
                        )
                        self.assertEqual(
                            res, [],
                            f'wall={wall_type} corner={corner} r_in={r_in} n_steps={n_steps}: {res}',
                        )

        # Narrower 64u prism()/fill() wall meeting a 96u quarter-turn foot, and diagonal 45-deg prism() wall
        for wall_type in ('prism', 'fill'):
            g_nar = MiniGrid(-512, 512, -512, 512)
            g_nar.carve((-448, -448, 448, 448), 0, 256)
            if wall_type == 'prism':
                g_nar.prism([(64, -32), (128, -32), (128, 0), (64, 0)], 0, 256, kind=None)
            else:
                g_nar.fill((64, -32, 128, 0), 0, 256, None)
            for k in range(8):
                a0 = math.radians(90.0 * k / 8)
                a1 = math.radians(90.0 * (k + 1) / 8)
                g_nar.prism([
                    (round(64 * math.cos(a0), 2), round(64 * math.sin(a0), 2)),
                    (round(160 * math.cos(a0), 2), round(160 * math.sin(a0), 2)),
                    (round(160 * math.cos(a1), 2), round(160 * math.sin(a1), 2)),
                    (round(64 * math.cos(a1), 2), round(64 * math.sin(a1), 2)),
                ], 0, (k + 1) * 16, kind='stair')
            self.assertEqual(_sep_only(g_nar.to_dict()), [], wall_type)

        # Template curved_stairs() (default floating thick=16 and solid thick=None) on room/fill/prism
        from _helpers import _dump_template_data, _load_template
        for wall_type in ('room', 'fill', 'prism'):
            if wall_type == 'room':
                walls = "carve((0, 0, 448, 448), 0, 256, 'r', sym=False)"
            elif wall_type == 'fill':
                walls = (
                    "carve((-448, -448, 448, 448), 0, 256, 'r', sym=False)\n"
                    "fill((0, -32, 448, 0), 0, 256, None, sym=False)\n"
                    "fill((-32, 0, 0, 448), 0, 256, None, sym=False)"
                )
            else:
                walls = (
                    "carve((-448, -448, 448, 448), 0, 256, 'r', sym=False)\n"
                    "prism([(0, -32), (448, -32), (448, 0), (0, 0)], 0, 256, kind=None, sym=False)\n"
                    "prism([(-32, 0), (0, 0), (0, 448), (-32, 448)], 0, 256, kind=None, sym=False)"
                )
            for thick in (16, None):
                src = (
                    f"{walls}\n"
                    f"curved_stairs(0, 0, 64, 160, 0, 90, 0, 128, steps=8, thick={thick!r}, sym=False)\n"
                    "spawn(384, 384, 0, 180, 's1', sym=False)\n"
                    "spawn(384, 320, 0, 180, 's2', sym=False)\n"
                )
                d_cs = _dump_template_data(_load_template('none', layout_src=src, items_src='', bounds='auto'))
                res_cs = check.check_map(d_cs, quiet=True)['prism_separation']
                self.assertEqual(res_cs, [], f'curved_stairs {wall_type} thick={thick}: {res_cs}')

        # Straight stairs sunk 1-16u into room (grid-aligned & off-grid X) and prism() walls -> 0
        # warnings; real gaps opposite sunk steps or set back beside them are still flagged.
        for sink in (1, 4, 8, 16):
            for x_start in (-128, -124):
                g = MiniGrid(-512, 512, -512, 512)
                g.carve((-256, 0, 256, 256), 0, 256)
                g.spawn(-192, 192, 0, 's1')
                g.spawn(192, 192, 0, 's2')
                for k in range(6):
                    x0 = x_start + k * 32
                    g.prism(
                        [(x0, -sink), (x0 + 32, -sink), (x0 + 32, 64 - sink), (x0, 64 - sink)],
                        0, (k + 1) * 16, kind='stair',
                    )
                res = check.check_map(g.to_dict(), quiet=True)['prism_separation']
                self.assertEqual(res, [], f'sink={sink} x_start={x_start}: {res}')

            gp = MiniGrid(-512, 512, -512, 512)
            gp.carve((-256, -256, 256, 256), 0, 256)
            gp.prism([(-256, -32), (256, -32), (256, 0), (-256, 0)], 0, 256, kind=None)
            for k in range(6):
                x0 = -128 + k * 32
                gp.prism(
                    [(x0, -sink), (x0 + 32, -sink), (x0 + 32, 64 - sink), (x0, 64 - sink)],
                    0, (k + 1) * 16, kind='stair',
                )
            self.assertEqual(_sep_only(gp.to_dict()), [], f'prism sink={sink}')

        # Sunk 4u into south wall, with a real 36u gap to a north fill() wall -> must be flagged
        g_opp = MiniGrid(-512, 512, -512, 512)
        g_opp.carve((-256, 0, 256, 256), 0, 256)
        g_opp.spawn(-192, 192, 0, 's1')
        g_opp.spawn(192, 192, 0, 's2')
        g_opp.fill((-128, 96, 64, 128), 0, 256, None)
        for k in range(6):
            x0 = -128 + k * 32
            g_opp.prism([(x0, -4), (x0 + 32, -4), (x0 + 32, 60), (x0, 60)], 0, (k + 1) * 16, kind='stair')
        res_opp = check.check_map(g_opp.to_dict(), quiet=True)['prism_separation']
        self.assertTrue(any('36.0' in p for p in res_opp), res_opp)

        # Sunk 4u steps + 32u set-back landing beside the same fill() wall -> must be flagged
        g_sb = MiniGrid(-512, 512, -512, 512)
        g_sb.carve((-384, -384, 384, 384), 0, 256)
        g_sb.fill((-160, -32, 160, 0), 0, 256, None)
        for k in range(3):
            x0 = -128 + k * 32
            g_sb.prism([(x0, -4), (x0 + 32, -4), (x0 + 32, 60), (x0, 60)], 0, (k + 1) * 16, kind='stair')
        g_sb.prism([(-32, 32), (96, 32), (96, 96), (-32, 96)], 0, 64, kind='stair')
        res_sb = _sep_only(g_sb.to_dict())
        self.assertTrue(any('32.0' in p for p in res_sb), res_sb)

    def test_prism_stair_half_turn_and_edge_cases(self):
        """Half-turn curved stairs with both ends flush on one wall (including odd step counts
        whose middle step's tied closest corners sit on opposite neighbours) give 0 warnings, while
        a landing bridging two flights or a 32u step straddling two parallel flights stays flagged."""
        def _seps(wall_type, wall_rects, steps):
            g = MiniGrid(-512, 512, -512, 512)
            if wall_type == 'room':
                g.carve((-448, 0, 448, 448), 0, 256)
            else:
                g.carve((-448, -448, 448, 448), 0, 256)
                for x0, y0, x1, y1 in wall_rects:
                    if wall_type == 'fill':
                        g.fill((x0, y0, x1, y1), 0, 256, None)
                    else:
                        g.prism([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], 0, 256, kind=None)
            for pts, top in steps:
                g.prism(pts, 0, top, kind='stair')
            d = g.to_dict()
            air = check.build_air(d['cols'], d['NX'], d['NY'], d['BOT'], d['TOP'])
            return check.check_prism_separation(d, air)

        def _arc(r_in, r_out, sweep, n_steps, rise):
            out = []
            for k in range(n_steps):
                a0, a1 = (math.radians(sweep * q / n_steps) for q in (k, k + 1))
                out.append(([
                    (round(r * math.cos(a), 2), round(r * math.sin(a), 2))
                    for r, a in ((r_in, a0), (r_out, a0), (r_out, a1), (r_in, a1))
                ], (k + 1) * rise))
            return out

        def _box(x0, y0, x1, y1):
            return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

        south = [(-448, -32, 448, 0)]
        for wall_type in ('room', 'fill', 'prism'):
            for r_in in (32, 48, 64):
                for n_steps in (7, 8, 9, 11):
                    res = _seps(wall_type, south, _arc(r_in, r_in + 96, 180.0, n_steps, 16))
                    self.assertEqual(res, [], f'{wall_type} half-turn r_in={r_in} n={n_steps}: {res}')
            for r_in in (8, 16):
                for n_steps in (16, 18, 24):
                    res = _seps(wall_type, south, _arc(r_in, r_in + 96, 90.0, n_steps, 8))
                    self.assertEqual(res, [], f'{wall_type} tight r_in={r_in} n={n_steps}: {res}')
            # Two flights leave the wall end-on and a landing bridges them 32u off the wall
            steps = []
            for x0 in (0, 160):
                steps += [(_box(x0, 0, x0 + 64, 16), 16), (_box(x0, 16, x0 + 64, 32), 32)]
            steps.append((_box(0, 32, 224, 96), 48))
            res = _seps(wall_type, south, steps)
            self.assertTrue(any('32.0' in p for p in res), f'{wall_type} bridging landing: {res}')
            # Two parallel straight flights 16u apart straddled by a 32u step (same approach dir)
            steps_par = []
            for x0 in (0, 48):
                steps_par += [(_box(x0, 0, x0 + 32, 16), 16), (_box(x0, 16, x0 + 32, 32), 32)]
            steps_par.append((_box(24, 32, 56, 64), 48))
            res_par = _seps(wall_type, south, steps_par)
            self.assertTrue(any('32.0' in p for p in res_par), f'{wall_type} parallel straddle: {res_par}')

        # Half-turn with a flat middle landing (two quarter-turns joined by a straight piece): exempt up
        # to 32u wide like an odd-step half-turn's middle step, flagged when wider
        for wall_type in ('room', 'fill', 'prism'):
            for width in (8, 16, 32, 40, 64):
                arc = _arc(48, 144, 180.0, 8, 16)
                steps_f = [([(x + width / 2, y) for x, y in pts], top) for pts, top in arc[:4]]
                steps_f.append((_box(-width / 2, 48, width / 2, 144), 80))
                steps_f += [([(x - width / 2, y) for x, y in pts], top + 16) for pts, top in arc[4:]]
                res_f = _seps(wall_type, south, steps_f)
                if width <= 32:
                    self.assertEqual(res_f, [], f'{wall_type} flat landing {width}u: {res_f}')
                else:
                    self.assertTrue(any('48.0' in p for p in res_f), f'{wall_type} flat landing {width}u: {res_f}')
            # One-sided landing entered square to the wall (inner edge slanted 4u so its unique
            # closest corner sits on the previous step, isolating the outward <= 1e-3 two-sided rule)
            arc = _arc(48, 144, 180.0, 8, 16)
            steps_one = [([(x + 8, y) for x, y in pts], top) for pts, top in arc[:4]]
            steps_one.append(([(-8, 52), (8, 48), (8, 144), (-8, 148)], 80))
            res_one = _seps(wall_type, south, steps_one)
            self.assertTrue(any('48.0' in p for p in res_one), f'{wall_type} one-sided flat landing: {res_one}')

        # Non-receding step dipping 1.5u back toward the wall (within 2u seam tolerance) stays flagged
        def _wedge(r0, r1, t0_deg, t1_deg):
            t0, t1 = math.radians(t0_deg), math.radians(t1_deg)
            return [
                (round(r * math.cos(t), 2), round(r * math.sin(t), 2))
                for r, t in ((r0, t0), (r1, t0), (r1, t1), (r0, t1))
            ]

        steps_dip = _arc(48, 144, 80.0, 4, 16)
        steps_dip.append((_wedge(48, 144, 80.0, 82.0), 80))
        steps_dip.append(([(x, round(y - 1.5, 2)) for x, y in _wedge(48, 144, 82.0, 88.0)], 96))
        for wall_type in ('fill', 'prism'):
            res_dip = _seps(wall_type, south, steps_dip)
            self.assertTrue(len(res_dip) > 0, f'{wall_type} non-receding dip: {res_dip}')

        # Template curved_stairs() 7-step half-turn (r_in=64, 0..180, z=0..112) in a plain room
        from _helpers import _dump_template_data, _load_template
        src_ht = (
            "carve((-448, 0, 448, 448), 0, 256, 'r', sym=False)\n"
            "curved_stairs(0, 0, 64, 160, 0, 180, 0, 112, sym=False)\n"
            "spawn(384, 384, 0, 180, 's1', sym=False)\n"
            "spawn(-384, 384, 0, 0, 's2', sym=False)\n"
        )
        d_ht = _dump_template_data(_load_template('none', layout_src=src_ht, items_src='', bounds='auto'))
        self.assertEqual(check.check_map(d_ht, quiet=True)['prism_separation'], [])

        # Two flights joined by a landing: wall run between them ending at the far foot's corner
        steps_u = [(_box(0, 24 * k, 96, 24 * k + 24), 16 * (k + 1)) for k in range(5)]
        steps_u.append((_box(0, 120, 384, 216), 96))
        steps_u += [(_box(288, 96 - 24 * k, 384, 120 - 24 * k), 112 + 16 * k) for k in range(5)]
        for wall_type in ('fill', 'prism'):
            res_u = _seps(wall_type, [(48, -32, 288, 0)], steps_u)
            self.assertEqual(res_u, [], f'{wall_type} run ending at far foot corner: {res_u}')

        # Flush L-turn landing with a side-mounted neighbour along the wall and a curved flight
        # departing end-on from its back must still seed an anchor (0 warnings).
        steps_l = [(_box(128, 0, 192, 24), 16), (_box(32, 0, 128, 24), 32)]
        for k in range(6):
            a0, a1 = math.radians(90.0 * k / 6), math.radians(90.0 * (k + 1) / 6)
            steps_l.append(([
                (round(r * math.cos(a), 2), round(24.0 + r * math.sin(a), 2))
                for r, a in ((32, a0), (128, a0), (128, a1), (32, a1))
            ], 48 + k * 16))
        for wall_type in ('room', 'fill', 'prism'):
            res_l = _seps(wall_type, south, steps_l)
            self.assertEqual(res_l, [], f'{wall_type} L-turn departing curve: {res_l}')

    def test_prism_stair_wall_entry_guard_coverage(self):
        """Regression tests pinning each guard in _stair_leaves_end_on() and per-step fill()
        mounting: overhanging T-landing (closest-points-on-prev), sharp 60-deg kink (35-deg turn
        limit), sunk-foot curved stair (peer sunk planes), south-sunk stair beside a west fill()
        wall (interior-wall seam skip), and long 80-deg departure (wall-run extension)."""
        def _seps(wall_type, wall_rects, steps):
            g = MiniGrid(-512, 512, -512, 512)
            if wall_type == 'room':
                g.carve((-448, 0, 448, 448), 0, 256)
                for x0, y0, x1, y1 in wall_rects:
                    g.fill((x0, y0, x1, y1), 0, 256, None)
            else:
                g.carve((-448, -448, 448, 448), 0, 256)
                for x0, y0, x1, y1 in wall_rects:
                    if wall_type == 'fill':
                        g.fill((x0, y0, x1, y1), 0, 256, None)
                    else:
                        g.prism([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], 0, 256, kind=None)
            for pts, top in steps:
                g.prism(pts, 0, top, kind='stair')
            d = g.to_dict()
            air = check.build_air(d['cols'], d['NX'], d['NY'], d['BOT'], d['TOP'])
            return check.check_prism_separation(d, air)

        def _box(x0, y0, x1, y1):
            return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

        def _wedge(r0, r1, t0_deg, t1_deg, cx=0.0, y_off=0.0):
            t0, t1 = math.radians(t0_deg), math.radians(t1_deg)
            return [
                (round(cx + r * math.cos(t), 2), round(y_off + r * math.sin(t), 2))
                for r, t in ((r0, t0), (r1, t0), (r1, t1), (r0, t1))
            ]

        south = [(-448, -32, 448, 0)]

        # 1. Closest-points-on-previous-step guard: narrow flight leaving wall into a wide
        #    overhanging T-landing 32u off the wall must stay flagged.
        steps_t = [(_box(0, 0, 64, 16), 16), (_box(0, 16, 64, 32), 32), (_box(-64, 32, 128, 96), 48)]
        for wall_type in ('fill', 'prism'):
            res_t = _seps(wall_type, south, steps_t)
            self.assertTrue(any('32.0' in p for p in res_t), f'{wall_type} wide T-landing: {res_t}')

        # 2. 35-deg turn limit guard: smooth 15-deg first step followed by a sharp 60-deg kink
        #    (15 -> 75 -> 85 deg, receding with closest corner anchored) must stay flagged.
        steps_kink = [
            (_wedge(48, 144, 0.0, 15.0), 16),
            (_wedge(48, 144, 15.0, 75.0), 32),
            (_wedge(48, 144, 75.0, 85.0), 48),
        ]
        for wall_type in ('fill', 'prism'):
            res_k = _seps(wall_type, south, steps_kink)
            self.assertTrue(len(res_k) > 0, f'{wall_type} 60-deg BFS kink: {res_k}')

        # 3. Peer sunk-plane guard: quarter-turn curved stair with its foot sunk 4u into a room,
        #    fill(), or prism() wall must give 0 warnings.
        steps_sunk = [
            (_wedge(64, 160, 90.0 * k / 8, 90.0 * (k + 1) / 8, y_off=-4.0), (k + 1) * 16)
            for k in range(8)
        ]
        for wall_type, rects in (('room', []), ('fill', south), ('prism', south)):
            res_s = _seps(wall_type, rects, steps_sunk)
            self.assertEqual(res_s, [], f'{wall_type} sunk-foot quarter-turn: {res_s}')

        # 4. Interior-wall seam skip guard: stair sunk 4u into south room wall must not falsely
        #    treat its grid-aligned west seam inside the south wall as a west wall mount, so a
        #    real 32u gap to a west fill() wall stays flagged.
        steps_sw = [(_box(-128 + k * 32, -4, -96 + k * 32, 60), (k + 2) * 16) for k in range(4)]
        res_sw = _seps('room', [(-192, 0, -160, 96)], steps_sw)
        self.assertTrue(any('32.0' in p for p in res_sw), f'south-sunk + west fill: {res_sw}')

        # 5. Wall-run extension guard: curved stair turning smoothly to 80 deg and continuing
        #    straight along 80 deg past the local pad window of its anchor step -> 0 warnings on
        #    fill() matching prism().
        cx0 = 128.0
        steps_ext = [
            (_wedge(48, 112, 80.0 * k / 8, 80.0 * (k + 1) / 8, cx=cx0), (k + 1) * 8)
            for k in range(8)
        ]
        ux, uy = -math.sin(math.radians(80.0)), math.cos(math.radians(80.0))
        rx, ry = math.cos(math.radians(80.0)), math.sin(math.radians(80.0))
        for k in range(6):
            d0, d1 = k * 24.0, (k + 1) * 24.0
            steps_ext.append(([
                (round(cx0 + 48 * rx + d0 * ux, 2), round(48 * ry + d0 * uy, 2)),
                (round(cx0 + 112 * rx + d0 * ux, 2), round(112 * ry + d0 * uy, 2)),
                (round(cx0 + 112 * rx + d1 * ux, 2), round(112 * ry + d1 * uy, 2)),
                (round(cx0 + 48 * rx + d1 * ux, 2), round(48 * ry + d1 * uy, 2)),
            ], 64 + (k + 1) * 8))
        for wall_type in ('fill', 'prism'):
            res_ext = _seps(wall_type, south, steps_ext)
            self.assertEqual(res_ext, [], f'{wall_type} long 80-deg departure: {res_ext}')

    def test_rail_flush_into_chamfer_no_false_warning_but_detached_flagged(self):
        """A rail running flush into a chamfer() wall (tdm_bellows_b1 East Arcade repro) or
        meeting a chamfer perpendicularly must produce 0 prism separation warnings, while a
        detached rail or a U-shaped rail returning 32u away must still be flagged."""
        # 1. Exact tdm_bellows_b1 East Arcade repro: SE chamfer in Quench Court (z=64..512)
        #    with East Arcade (z=192..320) rail starting at y=-448 flush into the chamfer.
        g = MiniGrid(256, 1216, -576, 128, bot=-128, top=640)
        g.carve((352, -448, 896, 0), 64, 512)
        g.carve((896, -448, 1088, 0), 192, 320)
        g.prism([(896, -320), (768, -448), (896, -448)], 64, 512, kind=None)
        g.fill((896, -448, 912, -128), 192, 224, 'rail')
        g.spawn(512, -128, 64, 's1')
        g.spawn(992, -128, 192, 's2')
        res = check.check_map(g.to_dict(), quiet=True)['prism_separation']
        self.assertEqual(res, [], f'flush chamfer rail should not warn: {res}')

        # Also 24u flush rail on the same chamfer
        g24 = MiniGrid(256, 1216, -576, 128, bot=-128, top=640)
        g24.carve((352, -448, 896, 0), 64, 512)
        g24.carve((896, -448, 1088, 0), 192, 320)
        g24.prism([(896, -320), (768, -448), (896, -448)], 64, 512, kind=None)
        g24.fill((896, -448, 912, -128), 192, 216, 'rail')
        g24.spawn(512, -128, 64, 's1')
        g24.spawn(992, -128, 192, 's2')
        res24 = check.check_map(g24.to_dict(), quiet=True)['prism_separation']
        self.assertEqual(res24, [], f'24u flush chamfer rail should not warn: {res24}')

        # 2. Perpendicular T-junction rail running straight out of the chamfer's east face
        g_t = MiniGrid(256, 1216, -576, 128, bot=-128, top=640)
        g_t.carve((352, -448, 896, 0), 64, 512)
        g_t.carve((896, -448, 1088, 0), 192, 320)
        g_t.prism([(896, -320), (768, -448), (896, -448)], 64, 512, kind=None)
        g_t.fill((896, -384, 1024, -368), 192, 224, 'rail')
        g_t.spawn(512, -128, 64, 's1')
        g_t.spawn(992, -128, 192, 's2')
        self.assertEqual(check.check_map(g_t.to_dict(), quiet=True)['prism_separation'], [])

        # 3. Detached rail 32u away from the chamfer's east face is still flagged
        g_det = MiniGrid(256, 1216, -576, 128, bot=-128, top=640)
        g_det.carve((352, -448, 896, 0), 64, 512)
        g_det.carve((896, -448, 1088, 0), 192, 320)
        g_det.prism([(896, -320), (768, -448), (896, -448)], 64, 512, kind=None)
        g_det.fill((928, -432, 944, -256), 192, 224, 'rail')
        g_det.spawn(512, -128, 64, 's1')
        g_det.spawn(992, -128, 192, 's2')
        res_det = check.check_map(g_det.to_dict(), quiet=True)['prism_separation']
        self.assertTrue(any('rail' in p and '32.0' in p for p in res_det), res_det)

        # 4. U-shaped rail touching at y=-448 and looping back 32u away at x=928 is still flagged
        g_u = MiniGrid(256, 1216, -576, 128, bot=-128, top=640)
        g_u.carve((352, -448, 896, 0), 64, 512)
        g_u.carve((896, -448, 1088, 0), 192, 320)
        g_u.prism([(896, -320), (768, -448), (896, -448)], 64, 512, kind=None)
        g_u.fill((896, -448, 944, -432), 192, 224, 'rail')
        g_u.fill((928, -432, 944, -320), 192, 224, 'rail')
        g_u.spawn(512, -128, 64, 's1')
        g_u.spawn(992, -128, 192, 's2')
        res_u = check.check_map(g_u.to_dict(), quiet=True)['prism_separation']
        self.assertTrue(any('rail' in p and '32.0' in p for p in res_u), res_u)

    def test_pillar_below_high_bridge_with_nearby_ramp_and_same_level_pillar_checks(self):
        """A pillar far below a bridge deck must not borrow a floor height from an unrelated
        nearby ramp (tdm_cleft_b1 repro), while a pillar 40u from a rail or deck on the same
        walkable level must still be flagged."""
        # 1. tdm_cleft_b1 repro via template primitives: cylinder(-336, 320, 36, -32, 384)
        #    standing on z=-32 beside a z=176..192 bridge deck with an unrelated diag_ramp nearby.
        env = {'__name__': 'cleft_repro'}
        for fname in ('_core.py', '_out.py'):
            src_path = REPO_ROOT / 'template' / fname
            exec(compile(src_path.read_text(), str(src_path), 'exec'), env)
        env['SYM'] = 'none'
        env['carve']((-960, 128, -224, 640), -32, 512, 'keep', primary=True, sym=False)
        env['fill']((-832, 480, -448, 592), 112, 128, 'bridge', sym=False)
        env['diag_ramp'](-512, 480, -512, 224, 128, 128, 192, thick=16, sym=False)
        env['fill']((-576, 128, -224, 224), 176, 192, 'bridge', sym=False)
        env['fill']((-432, 208, -224, 224), 192, 512, None, sym=False)
        env['cylinder'](-336, 320, 36, -32, 384, sides=12, kind='pillar', sym=False)
        env['spawn'](-640, 320, -32, 0, 's1', sym=False)
        env['spawn'](-320, 512, -32, 180, 's2', sym=False)
        with tempfile.TemporaryDirectory() as td:
            jpath = pathlib.Path(td) / 'cleft_repro.json'
            env['dump'](str(jpath))
            d_cleft = json.loads(jpath.read_text())
        res_cleft = check.check_map(d_cleft, quiet=True)['prism_separation']
        self.assertEqual(res_cleft, [], f'pillar below high bridge should not warn: {res_cleft}')

        # 2. Positive control: a pillar 40u from a rail on the same walkable level is still flagged
        g_rail = MiniGrid(-256, 256, -256, 256)
        g_rail.carve((-192, -192, 192, 192), 0, 256)
        g_rail.fill((0, -96, 16, 96), 0, 32, 'rail')
        g_rail.prism([(-72, -16), (-40, -16), (-40, 16), (-72, 16)], 0, 256, kind='pillar')
        g_rail.spawn(-128, 0, 0, 's1')
        g_rail.spawn(128, 0, 0, 's2')
        res_rail = check.check_map(g_rail.to_dict(), quiet=True)['prism_separation']
        self.assertTrue(any('pillar' in p and 'rail' in p and '40.0' in p for p in res_rail), res_rail)

        # 3. Positive control: a pillar 40u from a bridge deck on the same walkable level is flagged
        g_deck = MiniGrid(-256, 256, -256, 256)
        g_deck.carve((-192, -192, 192, 192), 0, 256)
        g_deck.fill((0, -96, 192, 96), 16, 32, 'bridge')
        g_deck.prism([(-72, -16), (-40, -16), (-40, 16), (-72, 16)], 0, 256, kind='pillar')
        g_deck.spawn(-128, 0, 0, 's1')
        g_deck.spawn(128, 0, 32, 's2')
        res_deck = check.check_map(g_deck.to_dict(), quiet=True)['prism_separation']
        self.assertTrue(any('pillar' in p and 'bridge' in p and '40.0' in p for p in res_deck), res_deck)

    def test_gaps_on_raised_polygon_platforms_still_flagged(self):
        """Walkable tops of kind=None polygon platforms (cylinder dais, octagonal platform,
        curved_wall balcony) are backed by 'diag' stand-ins and must still be counted as
        walkable floors for prism separation checks (both prism-vs-prism and prism-vs-rail)."""
        def _run(build_fn):
            env = {'__name__': 'dais_test'}
            for fname in ('_core.py', '_out.py'):
                src_path = REPO_ROOT / 'template' / fname
                exec(compile(src_path.read_text(), str(src_path), 'exec'), env)
            env['SYM'] = 'none'
            env['carve']((-384, -384, 384, 384), 0, 384, 'room', sym=False)
            build_fn(env)
            env['spawn'](-288, 0, 0, 0, 's1', sym=False)
            env['spawn'](288, 0, 0, 180, 's2', sym=False)
            with tempfile.TemporaryDirectory() as td:
                jpath = pathlib.Path(td) / 'dais.json'
                env['dump'](str(jpath))
                return check.check_map(json.loads(jpath.read_text()), quiet=True)['prism_separation']

        # 1. Two pillars 40u apart standing on a 128u-tall cylinder dais
        def _two_pillars_on_dais(env):
            env['cylinder'](0, 0, 192, 0, 128, kind=None, sym=False)
            env['cylinder'](-44, 0, 24, 128, 384, kind='pillar', sym=False)
            env['cylinder'](44, 0, 24, 128, 384, kind='pillar', sym=False)

        res_dais = _run(_two_pillars_on_dais)
        self.assertTrue(
            any('pillar' in p and 'z=128' in p and 'dist 4' in p for p in res_dais),
            res_dais,
        )

        # 2. Pillar 40u from a rail on an octagonal raised platform (z=0..128)
        def _pillar_rail_on_octagon(env):
            env['cylinder'](0, 0, 192, 0, 128, sides=8, kind=None, sym=False)
            env['fill']((0, -96, 16, 96), 128, 160, 'rail', sym=False)
            env['prism']([(-72, -16), (-40, -16), (-40, 16), (-72, 16)], 128, 384, kind='pillar', sym=False)

        res_oct = _run(_pillar_rail_on_octagon)
        self.assertTrue(
            any('pillar' in p and 'rail' in p and 'z=128' in p and '40.0' in p for p in res_oct),
            res_oct,
        )

        # 3. Two pillars 40u apart standing on a raised curved_wall() balcony (z=0..96)
        def _pillars_on_curved_balcony(env):
            env['curved_wall'](0, -128, 160, 288, 30, 150, 0, 96, segs=6, sym=False)
            env['prism']([(-44, 80), (-20, 80), (-20, 104), (-44, 104)], 96, 384, kind='pillar', sym=False)
            env['prism']([(20, 80), (44, 80), (44, 104), (20, 104)], 96, 384, kind='pillar', sym=False)

        res_curv = _run(_pillars_on_curved_balcony)
        self.assertTrue(
            any('pillar' in p and 'z=96' in p and '40.0' in p for p in res_curv),
            res_curv,
        )

        # 4. Control: pillars 72u apart on the same 128u dais pass cleanly
        def _wide_pillars_on_dais(env):
            env['cylinder'](0, 0, 192, 0, 128, kind=None, sym=False)
            env['cylinder'](-60, 0, 24, 128, 384, kind='pillar', sym=False)
            env['cylinder'](60, 0, 24, 128, 384, kind='pillar', sym=False)

        self.assertEqual(_run(_wide_pillars_on_dais), [])

    def test_bridge_meeting_rotunda_wall_and_spiral_stair_top(self):
        """A bridge deck meeting a rotunda() wall or the top of a spiral stair (Spillway probe
        repro) must produce 0 prism separation warnings, while a detached low bridge 32u from a
        rotunda wall on a walkable floor is still flagged."""
        # 1. Exact Spillway probe repro: 12-sided rotunda + 24-sided drum + 14-step spiral stair
        #    + bridge landing prism + axial rim bridge deck.
        env = {'__name__': 'spill_repro'}
        for fname in ('_core.py', '_out.py'):
            src_path = REPO_ROOT / 'template' / fname
            exec(compile(src_path.read_text(), str(src_path), 'exec'), env)
        env['SYM'] = 'none'
        env['XMIN'], env['XMAX'] = -256, 1280
        env['YMIN'], env['YMAX'] = -1280, 256
        env['NX'] = (env['XMAX'] - env['XMIN']) // env['C']
        env['NY'] = (env['YMAX'] - env['YMIN']) // env['C']
        env['cols'] = [[[[env['BOT'], env['TOP'], None]] for _ in range(env['NY'])] for _ in range(env['NX'])]
        env['theme'] = [[None] * env['NY'] for _ in range(env['NX'])]
        cx, cy, r = 672, -672, 416
        env['carve']((960, -992, 1184, -352), 128, 256, 'rim', sym=False, strip=10**6)
        env['rotunda'](cx, cy, r, -96, 384, 'rot', sides=12, sym=False, openings=(
            (0.0, 640, 128, 256),
        ))
        env['cylinder'](cx, cy, 128, -96, 384, sides=24, kind=None, angle0=0.0, sym=False)
        def _pt(rad, ang):
            return (round(cx + rad * math.cos(math.radians(ang)), 2),
                    round(cy + rad * math.sin(math.radians(ang)), 2))
        for k in range(14):
            a, b, z = 135 + 15 * k, 150 + 15 * k, -96 + 16 * (k + 1)
            env['prism']([_pt(128, a), _pt(288, a), _pt(288, b), _pt(128, b)],
                         -96 if z <= -16 else z - 16, z, 'stair', sym=False)
        env['prism']([_pt(128, 345), _pt(288, 345), (960, -746.5), (960, -597.5),
                      _pt(288, 15), _pt(128, 15)], 112, 128, 'bridge', sym=False)
        env['fill']((960, -992, 1088, -352), 112, 128, 'bridge', sym=False)
        env['spawn'](928, -400, -96, 225, 'pit', sym=False)
        env['spawn'](1136, -900, 128, 180, 'rim', sym=False)
        with tempfile.TemporaryDirectory() as td:
            jpath = pathlib.Path(td) / 'spill_repro.json'
            env['dump'](str(jpath))
            d_spill = json.loads(jpath.read_text())
        res_spill = check.check_map(d_spill, quiet=True)['prism_separation']
        self.assertEqual(res_spill, [], f'Spillway bridge/rotunda/spiral should not warn: {res_spill}')

        # 2. Negative control: detached low bridge deck 32u from a rotunda wall on walkable floor
        env_bad = {'__name__': 'rot_bad'}
        for fname in ('_core.py', '_out.py'):
            src_path = REPO_ROOT / 'template' / fname
            exec(compile(src_path.read_text(), str(src_path), 'exec'), env_bad)
        env_bad['SYM'] = 'none'
        env_bad['rotunda'](0, 0, 256, 0, 256, 'rot', sides=12, sym=False)
        env_bad['fill']((160, -64, 224, 64), 16, 32, 'bridge', sym=False)
        env_bad['spawn'](-128, 0, 0, 0, 's1', sym=False)
        env_bad['spawn'](0, 128, 0, 270, 's2', sym=False)
        with tempfile.TemporaryDirectory() as td:
            jpath = pathlib.Path(td) / 'rot_bad.json'
            env_bad['dump'](str(jpath))
            d_bad = json.loads(jpath.read_text())
        res_bad = check.check_map(d_bad, quiet=True)['prism_separation']
        self.assertTrue(any('bridge' in p for p in res_bad), res_bad)

        # 3. Negative control: a bridge prism landing must NOT exempt a returning ledge that
        #    runs back beside the stair across an open 16u, 32u, or 48u air gap.
        for gap in (16, 32, 48):
            with self.subTest(returning_ledge_gap=gap):
                env_ret = {'__name__': f'ret_ledge_{gap}'}
                for fname in ('_core.py', '_out.py'):
                    src_path = REPO_ROOT / 'template' / fname
                    exec(compile(src_path.read_text(), str(src_path), 'exec'), env_ret)
                env_ret['SYM'] = 'none'
                env_ret['carve']((-384, -384, 384, 384), 0, 384, 'room', sym=False)
                for k in range(8):
                    x0 = -128 + 16 * k
                    env_ret['prism'](
                        [(x0, 0), (x0 + 16, 0), (x0 + 16, 64), (x0, 64)],
                        0, 16 * (k + 1), 'stair', sym=False,
                    )
                env_ret['prism'](
                    [(0, -gap), (64, -gap), (64, 64), (0, 64)],
                    112, 128, 'bridge', sym=False,
                )
                env_ret['fill']((-128, -gap - 64, 64, -gap), 0, 128, 'wall', sym=False)
                env_ret['spawn'](-256, 0, 0, 0, 's1', sym=False)
                env_ret['spawn'](256, 0, 0, 180, 's2', sym=False)
                with tempfile.TemporaryDirectory() as td:
                    jpath = pathlib.Path(td) / f'ret_{gap}.json'
                    env_ret['dump'](str(jpath))
                    res_ret = check.check_map(json.loads(jpath.read_text()), quiet=True)['prism_separation']
                self.assertTrue(
                    any('stair' in p and f'dist {gap:.1f}' in p for p in res_ret),
                    f'returning ledge at gap={gap}u should still warn: {res_ret}',
                )

        # 4. Negative control: an overhead thin bridge prism landing (z=112..128) must NOT mask
        #    a 32u narrow gap on the lower floor (z=0) between a low step and a full-height wall
        #    connected to the landing at z=128.
        env_under = {'__name__': 'under_bridge_gap'}
        for fname in ('_core.py', '_out.py'):
            src_path = REPO_ROOT / 'template' / fname
            exec(compile(src_path.read_text(), str(src_path), 'exec'), env_under)
        env_under['SYM'] = 'none'
        env_under['carve']((-384, -384, 384, 384), 0, 384, 'room', sym=False)
        # 8-step stair wrapping around so step 0 (z=0..16) sits under a bridge prism at z=112..128
        # Step 0..3 heading +X (x=-128..-64, y=0..64), Step 4..7 heading -X (x=-64..-128, y=64..128)
        for k in range(4):
            x0 = -128 + 16 * k
            env_under['prism']([(x0, 0), (x0 + 16, 0), (x0 + 16, 64), (x0, 64)], 0, 16 * (k + 1), 'stair', sym=False)
        for k in range(4):
            x0 = -64 - 16 * (k + 1)
            env_under['prism']([(x0, 64), (x0 + 16, 64), (x0 + 16, 128), (x0, 128)], 16 * (k + 4) - 16, 16 * (k + 5), 'stair', sym=False)
        # Overhead thin bridge prism landing (z=112..128) covering x=-192..-128, y=-32..128
        env_under['prism']([(-192, -32), (-128, -32), (-128, 128), (-192, 128)], 112, 128, 'bridge', sym=False)
        # Full-height ledge/wall at y=-96..-32, x=-192..-64 (32u gap to step 0 on lower floor z=0)
        env_under['fill']((-192, -96, -64, -32), 0, 128, 'wall', sym=False)
        env_under['spawn'](256, 0, 0, 180, 's1', sym=False)
        env_under['spawn'](-288, 0, 0, 0, 's2', sym=False)
        with tempfile.TemporaryDirectory() as td:
            jpath = pathlib.Path(td) / 'under_bridge.json'
            env_under['dump'](str(jpath))
            res_under = check.check_map(json.loads(jpath.read_text()), quiet=True)['prism_separation']
        self.assertTrue(
            any('stair' in p and 'z=0' in p and '32.0' in p for p in res_under),
            f'lower-level 32u gap under thin bridge prism should still warn: {res_under}',
        )

    def test_stair_landing_exemption_keeps_lower_floor_gaps(self):
        """The stair landing exemption must not hide a floor-level gap that runs underneath the
        landing (whether level or stepped), and must still cover a deck met through an angled
        bridge prism landing."""
        def _run(build_fn):
            env = {'__name__': 'landing_test'}
            for fname in ('_core.py', '_out.py'):
                src_path = REPO_ROOT / 'template' / fname
                exec(compile(src_path.read_text(), str(src_path), 'exec'), env)
            env['SYM'] = 'none'
            env['carve']((-384, -384, 384, 384), 0, 384, 'room', sym=False)
            build_fn(env)
            env['spawn'](-320, -320, 0, 0, 's1', sym=False)
            env['spawn'](352, 352, 0, 180, 's2', sym=False)
            with tempfile.TemporaryDirectory() as td:
                jpath = pathlib.Path(td) / 'landing.json'
                env['dump'](str(jpath))
                return check.check_map(json.loads(jpath.read_text()), quiet=True)['prism_separation']

        # An L-shaped stair climbs to a thin landing (z=64..80) that crosses the 48u gap between
        # its low steps and a ledge. The gap is open at z=0 whether or not the ledge is level.
        def _under_landing(landing, ledge_top, mirror_x=False):
            def _poly(pts):
                if not mirror_x:
                    return pts
                return [(-x, y) for x, y in reversed(pts)]

            def _rect(x0, y0, x1, y1):
                return (-x1, y0, -x0, y1) if mirror_x else (x0, y0, x1, y1)

            def build(env):
                for k in range(5):
                    x, y = -160 + 16 * k, -64 + 16 * k
                    env['prism'](_poly([(x, -64), (x + 16, -64), (x + 16, 32), (x, 32)]),
                                 8 * k, 8 * k + 8, 'stair', sym=False)
                    env['prism'](_poly([(-80, y), (16, y), (16, y + 16), (-80, y + 16)]),
                                 8 * k + 32, 8 * k + 48, 'stair', sym=False)
                if landing == 'prism':
                    env['prism'](_poly([(-160, 16), (16, 16), (16, 80), (-160, 80)]), 64, 80, 'bridge', sym=False)
                else:
                    env['fill'](_rect(-160, 16, 16, 80), 64, 80, landing, sym=False)
                env['fill'](_rect(-224, 80, 32, 144), 0, ledge_top, 'wall', sym=False)
            return build

        for landing, ledge_top, mirror_x in (
            ('prism', 72, False),
            ('prism', 80, False),
            ('bridge', 80, False),
            ('wall', 80, False),
            ('prism', 80, True),
        ):
            with self.subTest(landing=landing, ledge_top=ledge_top, mirror_x=mirror_x):
                res = _run(_under_landing(landing, ledge_top, mirror_x=mirror_x))
                self.assertTrue(any('stair' in p and 'z=0' in p and 'dist 48.0' in p for p in res), res)

        # Also check a single-step outer +X landing edge (z=0..32) where naive vertex tie-breaking
        # would sample the cell just outside the +X boundary of the landing.
        def _outer_pos_x_edge(env):
            env['prism']([(144, -64), (160, -64), (160, 32), (144, 32)], 0, 32, 'stair', sym=False)
            env['prism']([(80, -64), (144, -64), (144, 16), (80, 16)], 32, 48, 'stair', sym=False)
            env['prism']([(80, -48), (144, -48), (144, 16), (80, 16)], 48, 64, 'stair', sym=False)
            env['prism']([(80, 0), (144, 0), (144, 16), (80, 16)], 64, 80, 'stair', sym=False)
            env['prism']([(80, 16), (160, 16), (160, 80), (80, 80)], 64, 80, 'bridge', sym=False)
            env['fill']((144, 80, 160, 144), 0, 80, 'wall', sym=False)

        res_edge = _run(_outer_pos_x_edge)
        self.assertTrue(any('stair' in p and 'z=0' in p and 'dist 48.0' in p for p in res_edge), res_edge)

        # A curved stair meets an axial deck through an angled bridge prism landing: no gap.
        def _angled_landing(env):
            def pt(r, a):
                return (round(r * math.cos(math.radians(a)), 2), round(r * math.sin(math.radians(a)), 2))
            for k in range(6):
                a = 10 * k - 40
                env['prism']([pt(160, a), pt(320, a), pt(320, a + 10), pt(160, a + 10)],
                             max(0, 8 * k - 8), 8 * k + 8, 'stair', sym=False)
            env['prism']([pt(160, 20), pt(320, 20), pt(368, 35), pt(160, 35)], 32, 48, 'bridge', sym=False)
            env['fill']((192, 128, 320, 320), 32, 48, 'bridge', sym=False)

        self.assertEqual(_run(_angled_landing), [])

    def test_16_unit_slot_false_warning_on_angled_prism_corner_and_real_slots_kept(self):
        def _new_env(name, game='q1'):
            env = {'__name__': name, 'GAME': game}
            for fname in ('_core.py', '_out.py'):
                src_path = REPO_ROOT / 'template' / fname
                exec(compile(src_path.read_text(), str(src_path), 'exec'), env)
            env['SYM'] = 'none'
            return env

        def _dump(env):
            with tempfile.TemporaryDirectory() as td:
                jpath = pathlib.Path(td) / 'out.json'
                env['dump'](str(jpath))
                return json.loads(jpath.read_text())

        # Spillway repro: drum + 14-step curved_stairs inside rotunda previously triggered a false
        # 16-unit slot at (544, -768, -96) where two 'diag' stand-ins pinched a 60u-wide 97.5 deg
        # corner between the drum and the last solid step. Both Q1 and Q2 must give 0 warnings.
        for game in ('q1', 'q2'):
            env = _new_env(f'spill_slot_{game}', game=game)
            cx, cy, r = 672, -672, 416
            env['carve']((960, -992, 1184, -352), 128, 256, 'rim', sym=False, strip=10 ** 6)
            env['carve']((416, -224, 832, 160), 32, 160, 'valve', sym=False, strip=10 ** 6)
            env['carve']((-96, -768, 256, -576), -32, 96, 'link', sym=False, strip=10 ** 6)
            env['rotunda'](cx, cy, r, -96, 384, 'rot', sides=12, sym=False, openings=(
                (0.0, 640, 128, 256), (90.0, 192, -96, 160), (180.0, 192, -96, 96),
            ))
            env['carve']((576, -256, 768, 0), -96, 160, 'valve', sym=False, strip=10 ** 6)
            env['stairs'](576, -256, 768, 0, 'y', -96, 32, sym=False)
            env['carve']((128, -768, 256, -576), -96, 96, 'link', sym=False, strip=10 ** 6)
            env['stairs'](128, -768, 256, -576, 'x', -96, -32, rev=True, sym=False)
            env['cylinder'](cx, cy, 128, -96, 384, sides=24, kind=None, angle0=0.0, sym=False)
            env['curved_stairs'](cx, cy, 128, 288, 135, 345, -96, 128, sym=False)
            def _pt(rad, ang):
                return (round(cx + rad * math.cos(math.radians(ang)), 2),
                        round(cy + rad * math.sin(math.radians(ang)), 2))
            env['prism'](
                [_pt(128, 345), _pt(288, 345), (960, -746.5), (960, -597.5), _pt(288, 15), _pt(128, 15)],
                112, 128, 'bridge', sym=False,
            )
            env['fill']((960, -992, 1088, -352), 112, 128, 'bridge', sym=False)
            env['spawn'](928, -400, -96, 225, 'pit', sym=False)
            env['spawn'](1136, -900, 128, 180, 'rim', sym=False)
            env['spawn'](640, 64, 32, 270, 'valve', sym=False)
            env['spawn'](0, -672, -32, 0, 'link', sym=False)
            res = check.check_map(_dump(env), game=game, quiet=True)
            self.assertEqual(res['slots'], [], (game, res['slots']))
            self.assertEqual(res['prism_separation'], [], (game, res['prism_separation']))
            self.assertEqual(res['vertical_openings'], [], (game, res['vertical_openings']))
            self.assertEqual(res['problems'], [], (game, res['problems']))
            self.assertEqual(res['traps'], [], (game, res['traps']))

        # Positive controls: real < 32u slots stay flagged (axial, prism-vs-prism, prism-vs-wall)
        env_ax = _new_env('slot_ax')
        env_ax['carve']((-256, -256, 256, 256), 0, 256, 'hall', sym=False)
        env_ax['fill']((-32, -64, 0, 64), 0, 128, 'crate', sym=False)
        env_ax['fill']((16, -64, 48, 64), 0, 128, 'crate', sym=False)
        env_ax['spawn'](-160, 0, 0, 0, 's1', sym=False)
        env_ax['spawn'](160, 0, 0, 180, 's2', sym=False)
        res_ax = check.check_map(_dump(env_ax), quiet=True)
        self.assertTrue(any(s[0] == 0 for s in res_ax['slots']), res_ax['slots'])

        env_pp = _new_env('slot_pp')
        env_pp['carve']((-256, -256, 256, 256), 0, 256, 'hall', sym=False)
        # Two prisms leaving a genuine 24u slot (x = -4..20, straddling cell [0, 16])
        env_pp['prism']([(-36, -64), (-4, -64), (-4, 64), (-36, 64)], 0, 128, 'crate', sym=False)
        env_pp['prism']([(20, -64), (52, -64), (52, 64), (20, 64)], 0, 128, 'crate', sym=False)
        env_pp['spawn'](-160, 0, 0, 0, 's1', sym=False)
        env_pp['spawn'](160, 0, 0, 180, 's2', sym=False)
        res_pp = check.check_map(_dump(env_pp), quiet=True)
        self.assertTrue(any(s[0] == 0 for s in res_pp['slots']), res_pp['slots'])

        env_pw = _new_env('slot_pw')
        env_pw['carve']((-256, -256, 256, 256), 0, 256, 'hall', sym=False)
        # Axial wall at x<=0 and prism starting at x=24 -> genuine 24u slot
        env_pw['fill']((-32, -64, 0, 64), 0, 128, 'crate', sym=False)
        env_pw['prism']([(24, -64), (56, -64), (56, 64), (24, 64)], 0, 128, 'crate', sym=False)
        env_pw['spawn'](-160, 0, 0, 0, 's1', sym=False)
        env_pw['spawn'](160, 0, 0, 180, 's2', sym=False)
        res_pw = check.check_map(_dump(env_pw), quiet=True)
        self.assertTrue(any(s[0] == 0 for s in res_pw['slots']), res_pw['slots'])

        # Narrow 45-degree corridors (< 32*sqrt(2) ~= 45.25u) span >= 32u along x/y individually
        # yet still block an axis-aligned 32x32 player hull; a 52u diagonal corridor clears it.
        for width, expect_slots in ((28, True), (40, True), (52, False)):
            env_dg = _new_env(f'slot_dg_{width}')
            env_dg['carve']((-256, -256, 256, 256), 0, 256, 'hall', sym=False)
            off = width * math.sqrt(2) / 2
            env_dg['prism']([(-90 + off, -90), (-10 + off, -90), (90 + off, 10), (90 + off, 90)], 0, 128, 'crate', sym=False)
            env_dg['prism']([(-90 - off, -90), (90 - off, 90), (10 - off, 90), (-90 - off, -10)], 0, 128, 'crate', sym=False)
            env_dg['spawn'](-160, 160, 0, 0, 's1', sym=False)
            env_dg['spawn'](160, -160, 0, 180, 's2', sym=False)
            res_dg = check.check_map(_dump(env_dg), quiet=True)
            if expect_slots:
                self.assertGreaterEqual(len(res_dg['slots']), 4, (width, res_dg['slots']))
            else:
                self.assertEqual(res_dg['slots'], [], (width, res_dg['slots']))


class TestTriggerPushReachability(unittest.TestCase):
    def _gallery_map(self, gallery_x0=128, ceil_z=320, gallery_z=128):
        g = MiniGrid(-512, 512, -512, 512, bot=-128, top=384)
        g.carve((-384, -256, gallery_x0, 256), 0, ceil_z)
        g.carve((gallery_x0, -256, 384, 256), gallery_z, ceil_z)
        g.spawn(-256, 0, 0, 's1')
        g.spawn(256, 0, gallery_z, 's2')
        g.item('weapon_rocketlauncher', 256, 128, gallery_z, label='RL')
        return g

    def test_vertical_trigger_push_makes_gallery_reachable_and_weak_push_fails(self):
        # Strong vertical trigger_push (angle=-1, speed=55) lifts player onto z=128 gallery
        d_ok = self._gallery_map().to_dict()
        d_ok['triggers'] = [{
            'classname': 'trigger_push',
            'rect': [64, -32, 128, 32],
            'z0': 0,
            'z1': 48,
            'keys': {'angle': -1, 'speed': 55},
        }]
        res_ok = check.check_map(d_ok, quiet=True)
        self.assertEqual(res_ok['problems'], [])
        self.assertEqual(res_ok['item_problems'], [])
        self.assertEqual(res_ok['traps'], [])
        gallery_nodes = [n for n in res_ok['env']['nodes'] if n[2] == 128]
        self.assertTrue(gallery_nodes)
        self.assertTrue(all(n in res_ok['env']['r0'] for n in gallery_nodes))

        # Too weak vertical trigger_push (speed=20 -> apex ~73u < 128u): gallery stays unreachable
        d_weak = self._gallery_map().to_dict()
        d_weak['triggers'] = [{
            'classname': 'trigger_push',
            'rect': [64, -32, 128, 32],
            'z0': 0,
            'z1': 48,
            'keys': {'angle': -1, 'speed': 20},
        }]
        res_weak = check.check_map(d_weak, quiet=True)
        self.assertTrue(any('cannot walk to' in p for p in res_weak['problems']), res_weak['problems'])
        self.assertTrue(any('unreachable' in p for p in res_weak['item_problems']), res_weak['item_problems'])
        self.assertFalse(any(n in res_weak['env']['r0'] for n in res_weak['env']['nodes'] if n[2] == 128))

        # Low ceiling over shaft (z=160 -> max feet 104u < 128u) blocks even a strong push
        g_low = self._gallery_map()
        g_low.fill((48, -48, 128, 48), 160, 320, None)
        d_low = g_low.to_dict()
        d_low['triggers'] = [{
            'classname': 'trigger_push',
            'rect': [64, -32, 128, 32],
            'z0': 0,
            'z1': 48,
            'keys': {'angle': -1, 'speed': 80},
        }]
        res_low = check.check_map(d_low, quiet=True)
        self.assertTrue(any('cannot walk to' in p for p in res_low['problems']), res_low['problems'])

        # 32u-wide narrow doorway opening onto the gallery still works for a strong vertical lift
        g_door = self._gallery_map()
        g_door.fill((128, -256, 144, -16), 128, 320, None)
        g_door.fill((128, 16, 144, 256), 128, 320, None)
        d_door = g_door.to_dict()
        d_door['triggers'] = [{
            'classname': 'trigger_push',
            'rect': [64, -32, 128, 32],
            'z0': 0,
            'z1': 48,
            'keys': {'angle': -1, 'speed': 55},
        }]
        res_door = check.check_map(d_door, quiet=True)
        self.assertEqual(res_door['problems'], [])

    def test_angled_trigger_push_simulation_reaches_or_fails_gallery(self):
        # Single angled trigger_push launching across a gap onto z=128 gallery
        d_ok = self._gallery_map(gallery_x0=192).to_dict()
        d_ok['triggers'] = [{
            'classname': 'trigger_push',
            'rect': [0, -32, 64, 32],
            'z0': 0,
            'z1': 48,
            'keys': {'angles': '-68 0 0', 'speed': 70},
        }]
        res_ok = check.check_map(d_ok, quiet=True)
        self.assertEqual(res_ok['problems'], [])
        self.assertEqual(res_ok['item_problems'], [])
        self.assertEqual(res_ok['traps'], [])

        # Same angled push with speed too weak (25 -> hits cliff face and falls back to z=0)
        d_weak = self._gallery_map(gallery_x0=192).to_dict()
        d_weak['triggers'] = [{
            'classname': 'trigger_push',
            'rect': [0, -32, 64, 32],
            'z0': 0,
            'z1': 48,
            'keys': {'angles': '-68 0 0', 'speed': 25},
        }]
        res_weak = check.check_map(d_weak, quiet=True)
        self.assertTrue(any('cannot walk to' in p for p in res_weak['problems']), res_weak['problems'])

    def test_chained_trigger_push_lift_and_redirect(self):
        # Aerowalk-style vertical shaft + horizontal east redirect (angle=360, since angle=0
        # leaves movedir=(0,0,0) in Q1/KTX/Q2 InitTrigger) crossing a 128u gap to z=128 gallery
        d_ok = self._gallery_map(gallery_x0=192).to_dict()
        d_ok['triggers'] = [
            {'classname': 'trigger_push', 'rect': [0, -32, 64, 32], 'z0': 0, 'z1': 208,
             'keys': {'angle': -1, 'speed': 50}},
            {'classname': 'trigger_push', 'rect': [0, -32, 64, 32], 'z0': 208, 'z1': 256,
             'keys': {'angle': 360, 'speed': 50}},
        ]
        res_ok = check.check_map(d_ok, quiet=True)
        self.assertEqual(res_ok['problems'], [])
        self.assertEqual(res_ok['item_problems'], [])
        self.assertEqual(res_ok['traps'], [])

        # angle=0 or angles='0 0 0' redirect stops the player in game (zero movedir) -> unreachable
        for zero_keys in ({'angle': 0, 'speed': 50}, {'angles': '0 0 0', 'speed': 50}, {'speed': 50}):
            d_zero = self._gallery_map(gallery_x0=192).to_dict()
            d_zero['triggers'] = [
                {'classname': 'trigger_push', 'rect': [0, -32, 64, 32], 'z0': 0, 'z1': 208,
                 'keys': {'angle': -1, 'speed': 50}},
                {'classname': 'trigger_push', 'rect': [0, -32, 64, 32], 'z0': 208, 'z1': 256,
                 'keys': zero_keys},
            ]
            res_zero = check.check_map(d_zero, quiet=True)
            self.assertTrue(
                any('cannot walk to' in p for p in res_zero['problems']),
                f'zero_keys={zero_keys}: {res_zero["problems"]}',
            )

        # Weak redirect fails to cross the gap
        d_weak_redir = self._gallery_map(gallery_x0=192).to_dict()
        d_weak_redir['triggers'] = [
            {'classname': 'trigger_push', 'rect': [0, -32, 64, 32], 'z0': 0, 'z1': 208,
             'keys': {'angle': -1, 'speed': 50}},
            {'classname': 'trigger_push', 'rect': [0, -32, 64, 32], 'z0': 208, 'z1': 256,
             'keys': {'angle': 360, 'speed': 20}},
        ]
        res_weak_redir = check.check_map(d_weak_redir, quiet=True)
        self.assertTrue(any('cannot walk to' in p for p in res_weak_redir['problems']), res_weak_redir['problems'])

        # Weak first stage never reaches the elevated redirect volume
        d_weak_lift = self._gallery_map(gallery_x0=192).to_dict()
        d_weak_lift['triggers'] = [
            {'classname': 'trigger_push', 'rect': [0, -32, 64, 32], 'z0': 0, 'z1': 48,
             'keys': {'angle': -1, 'speed': 20}},
            {'classname': 'trigger_push', 'rect': [0, -32, 64, 32], 'z0': 208, 'z1': 256,
             'keys': {'angle': 360, 'speed': 50}},
        ]
        res_weak_lift = check.check_map(d_weak_lift, quiet=True)
        self.assertTrue(any('cannot walk to' in p for p in res_weak_lift['problems']), res_weak_lift['problems'])

    def test_trigger_push_explicit_landing_and_pit_rescue_and_flags(self):
        # Explicit landing point ('dest' or 'landing') is used directly when present, including
        # slightly elevated coords (e.g. +2u or +24u player-origin Z) over a walkable floor.
        for key_name in ('dest', 'landing'):
            for dz_ofs in (0, 2, 24):
                d_exp = self._gallery_map(gallery_x0=192).to_dict()
                d_exp['triggers'] = [{
                    'classname': 'trigger_push',
                    'rect': [0, -32, 64, 32],
                    'z0': 0,
                    'z1': 48,
                    'keys': {'angle': -1, 'speed': 10},
                    key_name: [256, 0, 128 + dz_ofs],
                }]
                res_exp = check.check_map(d_exp, quiet=True)
                self.assertEqual(res_exp['problems'], [], f'{key_name} +{dz_ofs}: {res_exp["problems"]}')

        # Unresolvable explicit dest (inside solid wall) falls back to simulating the push
        d_fallback = self._gallery_map().to_dict()
        d_fallback['triggers'] = [{
            'classname': 'trigger_push',
            'rect': [64, -32, 128, 32],
            'z0': 0,
            'z1': 48,
            'keys': {'angle': -1, 'speed': 55},
            'dest': [480, 480, 128],
        }]
        res_fallback = check.check_map(d_fallback, quiet=True)
        self.assertEqual(res_fallback['problems'], [])

        # NOT_DEATHMATCH (2048) and PUSH_ONCE (1) trigger_push are not permanent routes in arena mode
        for sf_val in (1, 2048):
            d_sf = self._gallery_map().to_dict()
            d_sf['triggers'] = [{
                'classname': 'trigger_push',
                'rect': [64, -32, 128, 32],
                'z0': 0,
                'z1': 48,
                'keys': {'angle': -1, 'speed': 55, 'spawnflags': sf_val},
            }]
            res_sf = check.check_map(d_sf, quiet=True)
            self.assertTrue(
                any('cannot walk to' in p for p in res_sf['problems']),
                f'spawnflags={sf_val}: {res_sf["problems"]}',
            )

        # Pit rescued only by a vertical trigger_push in triggers has 0 traps
        g_pit = MiniGrid(-512, 512, -512, 512, bot=-128, top=384)
        g_pit.carve((-384, -256, 384, 256), 128, 320)
        g_pit.carve((-64, -64, 64, 64), 0, 128)  # 128u pit in center
        g_pit.spawn(-256, 0, 128, 's1')
        g_pit.spawn(256, 0, 128, 's2')
        d_pit_bad = g_pit.to_dict()
        self.assertTrue(check.check_map(d_pit_bad, quiet=True)['traps'])
        d_pit_ok = g_pit.to_dict()
        d_pit_ok['triggers'] = [{
            'classname': 'trigger_push',
            'rect': [-32, -32, 32, 32],
            'z0': 0,
            'z1': 128,
            'keys': {'angle': -1, 'speed': 50},
        }]
        res_pit = check.check_map(d_pit_ok, quiet=True)
        self.assertEqual(res_pit['traps'], [])
        self.assertEqual(res_pit['problems'], [])

        # Q2 mode: vertical trigger_push reaches gallery cleanly
        d_q2 = self._gallery_map().to_dict()
        d_q2['game'] = 'q2'
        d_q2['player_starts'] = [(-256, 0, 0, 0)]
        d_q2['items'] = [['weapon_rocketlauncher', 256, 128, 128, 0, 'RL']]
        d_q2['triggers'] = [{
            'classname': 'trigger_push',
            'rect': [64, -32, 128, 32],
            'z0': 0,
            'z1': 48,
            'keys': {'angle': -1, 'speed': 55},
        }]
        res_q2 = check.check_map(d_q2, game='q2', quiet=True)
        self.assertEqual(res_q2['problems'], [])
        self.assertEqual(res_q2['item_problems'], [])

    def test_push_volume_tall_shaft_drop_in_step_offs_and_weak_push(self):
        def _new_env(name, game='q1'):
            env = {'__name__': name, 'GAME': game}
            for fname in ('_core.py', '_out.py'):
                src_path = REPO_ROOT / 'template' / fname
                exec(compile(src_path.read_text(), str(src_path), 'exec'), env)
            env['SYM'] = 'none'
            return env

        def _dump(env):
            with tempfile.TemporaryDirectory() as td:
                jpath = pathlib.Path(td) / 'out.json'
                env['dump'](str(jpath))
                return json.loads(jpath.read_text())

        # Tall push_volume shaft from -64 to +240: catches a player dropping in from a mid-height
        # ledge (+64), finds step-offs to both +64 and +256, and reports weak pushes even when dest=
        # is provided. Works with walkable floor or lava at -64, and on Q1 and Q2.
        for game in ('q1', 'q2'):
            for lava_bottom in (False, True):
                env = _new_env(f'pv_shaft_{game}_{lava_bottom}', game=game)
                env['carve']((-256, -192, 256, 192), -64, 448, 'shaft', sym=False, strip=10 ** 6)
                env['fill']((-256, -192, -32, 192), -64, 64, None, sym=False)
                env['fill']((32, -192, 256, 192), -64, 256, None, sym=False)
                # One-way drop shelf (+256 -> +160 -> +64) on north side so top returns to mid
                # even when shaft bottom is lava, while mid -> top requires the -64..240 shaft
                env['fill']((-32, 96, 32, 192), -64, 160, None, sym=False)
                if lava_bottom:
                    env['liquid']((-32, -192, 32, 96), -64, -32, '*lava_bk', sym=False)
                env['push_volume']((-32, -32, 32, 32), -64, 240, -1, 500, dest=(96, 0, 256), sym=False)
                env['spawn'](-144, 0, 64, 0, 'mid', sym=False)
                env['spawn'](144, 0, 256, 180, 'top', sym=False)
                d_s = _dump(env)
                if lava_bottom and game == 'q2':
                    d_s['liquid_contents'] = {'bktex/lava_bk': 'LAVA'}
                res = check.check_map(d_s, game=game, quiet=True)
                self.assertEqual(res['problems'], [], (game, lava_bottom, res['problems']))
                self.assertEqual(res['traps'], [], (game, lava_bottom, res['traps']))

            # Weak push_volume (speed=150 -> apex ~254u < 256u) with dest= is NOT bypassed in check.py
            env_w = _new_env(f'pv_shaft_weak_{game}', game=game)
            env_w['carve']((-256, -192, 256, 192), -64, 448, 'shaft', sym=False, strip=10 ** 6)
            env_w['fill']((-256, -192, -32, 192), -64, 64, None, sym=False)
            env_w['fill']((32, -192, 256, 192), -64, 256, None, sym=False)
            env_w['push_volume']((-32, -32, 32, 32), -64, 240, -1, 150, dest=(96, 0, 256), sym=False)
            env_w['spawn'](-144, 0, 64, 0, 'mid', sym=False)
            env_w['spawn'](144, 0, 256, 180, 'top', sym=False)
            res_w = check.check_map(_dump(env_w), game=game, quiet=True)
            self.assertTrue(any('cannot walk to' in p for p in res_w['problems']), (game, res_w['problems']))

            # Angled redirect into a ledge face slides laterally along the face as well as up:
            # (-30, 30) @ 300 slips off the brush before clearing z=192, (-60, 30) @ 300 makes it.
            for ang_r, should_reach in (((-30, 30), False), ((-60, 30), True)):
                env_a = _new_env(f'pv_angled_{game}_{should_reach}', game=game)
                env_a['carve']((-256, -192, 384, 192), 0, 448, 'shaft', sym=False, strip=10 ** 6)
                env_a['fill']((32, -192, 384, 192), 0, 192, None, sym=False)
                env_a['push_volume']((-32, -32, 32, 32), 0, 160, -1, 600, sym=False)
                env_a['push_volume']((-32, -32, 32, 32), 160, 208, ang_r, 300,
                                     dest=(136, 88, 192), sym=False)
                env_a['spawn'](-128, 0, 0, 0, 'lo', sym=False)
                env_a['spawn'](272, 0, 192, 180, 'hi', sym=False)
                res_a = check.check_map(_dump(env_a), game=game, quiet=True)
                has_unreach = any('cannot walk to' in p for p in res_a['problems'])
                self.assertEqual(has_unreach, not should_reach, (game, ang_r, res_a['problems']))

    def test_check_push_dropoff_snag_180_threshold_q2_stepup_and_wall_lava(self):
        # CDEFG-252: straight-up push_volume within < 32u of an elevated drop-off ledge (z_ledge in (z0+48, z1])
        def _snag_map(rect, z0, z1, ang='-90 0 0', spd=60, wall_between=False, extra_triggers=()):
            g = MiniGrid(-256, 256, -128, 192, bot=-128, top=448)
            g.carve((-256, -128, 256, 192), -64, 384)
            g.fill((-256, 64, 256, 192), -64, 128, None)  # elevated drop-off ledge at y=64, z=128
            if wall_between:
                g.fill((-256, 48, 256, 64), 128, 384, None)
            g.spawn(-128, -64, -64, 'lo')
            g.spawn(0, 128, 128, 'hi')
            d = g.to_dict()
            d['triggers'] = [{
                'classname': 'trigger_push',
                'rect': list(rect), 'z0': z0, 'z1': z1,
                'keys': {'angles': ang, 'speed': spd},
            }] + list(extra_triggers)
            return check.check_map(d, quiet=True)

        # Flush (0u) and 16u away with z_ledge=128 in (-16, 224] or standalone z_ledge == z1=128 -> warned
        self.assertTrue(_snag_map((-48, -32, 48, 64), -64, 224)['push_warnings'])
        self.assertTrue(_snag_map((-48, -32, 48, 48), -64, 128)['push_warnings'])
        # Safe: 32u setback (y1=32 vs ledge y=64), z1 lowered below z_ledge, solid wall, horizontal push,
        # angled redirect/jumppad onto flush deck, or flush z1 == z_ledge topped by an angled redirect brush
        self.assertEqual(_snag_map((-48, -32, 48, 32), -64, 224)['push_warnings'], [])
        self.assertEqual(_snag_map((-48, -32, 48, 64), -64, 112)['push_warnings'], [])
        self.assertEqual(_snag_map((-48, -32, 48, 48), -64, 224, wall_between=True)['push_warnings'], [])
        self.assertEqual(_snag_map((-48, -32, 48, 64), -64, 224, ang='0 360 0')['push_warnings'], [])
        self.assertEqual(_snag_map((-48, -32, 48, 64), -64, 224, ang='-45 90 0')['push_warnings'], [])
        top_redirect = {
            'classname': 'trigger_push',
            'rect': [-48, -32, 48, 64], 'z0': 128, 'z1': 176,
            'keys': {'angles': '-45 90 0', 'speed': 45},
        }
        self.assertEqual(_snag_map((-48, -32, 48, 64), -64, 128, extra_triggers=[top_redirect])['push_warnings'], [])
        # Mid-height ledge (z_ledge=128 < z1=224) still warns even with a redirect at z=224..272
        high_redirect = {
            'classname': 'trigger_push',
            'rect': [-48, -32, 48, 64], 'z0': 224, 'z1': 272,
            'keys': {'angles': '-45 90 0', 'speed': 45},
        }
        self.assertTrue(_snag_map((-48, -32, 48, 64), -64, 224, extra_triggers=[high_redirect])['push_warnings'])

        # CDEFG-229: 180 u/s grounded unground threshold (speed=180 fails, 190 lifts)
        for spd, exp_reach in ((18, False), (19, True)):
            g_v = MiniGrid(-256, 256, -192, 192, bot=-64, top=320)
            g_v.carve((-256, -192, 256, 192), 0, 320)
            g_v.fill((64, -192, 256, 192), 0, 64, None)
            g_v.spawn(-128, 0, 0, 's1')
            g_v.spawn(160, 0, 64, 's2')
            d_v = g_v.to_dict()
            d_v['triggers'] = [{
                'classname': 'trigger_push',
                'rect': [0, -32, 64, 32], 'z0': 0, 'z1': 64,
                'keys': {'angles': '-90 0 0', 'speed': spd},
            }]
            res_v = check.check_map(d_v, quiet=True)
            self.assertEqual(not any('cannot walk to' in p for p in res_v['problems']), exp_reach, spd)

        # CDEFG-229: Q2-only 18u airborne step-up on level pitch=0 gap-crossing tunnels (64u, 96u, 192u);
        # -5 deg clears both Q1 and Q2 cleanly across short and long gaps.
        for gap_w, spd_k in ((64, 80), (96, 60), (192, 45)):
            for pitch, exp_q1, exp_q2 in ((0, False, True), (-5, True, True)):
                for gm, exp in (('q1', exp_q1), ('q2', exp_q2)):
                    g_t = MiniGrid(-128, gap_w + 128, -96, 96, bot=-64, top=256)
                    g_t.carve((-128, -96, gap_w + 128, 96), 0, 256)
                    g_t.fill((-128, -96, 0, 96), 0, 128, None)
                    g_t.fill((gap_w, -96, gap_w + 128, 96), 0, 128, None)
                    g_t.spawn(-64, 0, 128, 's1')
                    g_t.spawn(gap_w + 64, 0, 128, 's2')
                    d_t = g_t.to_dict()
                    if gm == 'q2':
                        d_t['game'] = 'q2'
                        d_t['player_starts'] = [(-64, 0, 128, 0)]
                    d_t['triggers'] = [{
                        'classname': 'trigger_push',
                        'rect': [-32, -32, gap_w, 32], 'z0': 128, 'z1': 192,
                        'keys': {'angles': f'{pitch} 360 0', 'speed': spd_k},
                    }]
                    res_t = check.check_map(d_t, game=gm, quiet=True)
                    self.assertEqual(bool(res_t['env']['TELEPORTS']), exp, (gap_w, spd_k, pitch, gm))

        # Gap tunnels start from the near ledge even when the far ledge is lower (the lower floor sets
        # f_start), a shallow trench under the gap is itself a source floor (including z0 reaching the
        # trench with yaw=0), or the trigger ends short of the far wall over a head-grazing trench.
        for lbl, far_z, trench_z, trig_x1, trig_z0, pitch, yaw in (
            ('down16', 112, 0, 160, 112, 0, 360),
            ('trench32', 128, 96, 160, 128, -5, 360),
            ('trench32_z0_96_yaw0', 128, 96, 160, 96, -5, 0),
            ('trench32_short112', 128, 96, 112, 128, -5, 360),
        ):
            for gm in ('q1', 'q2'):
                g_u = MiniGrid(-128, 288, -96, 96, bot=-64, top=256)
                g_u.carve((-128, -96, 288, 96), 0, 256)
                g_u.fill((-128, -96, 0, 96), 0, 128, None)
                g_u.fill((160, -96, 288, 96), 0, far_z, None)
                if trench_z:
                    g_u.fill((0, -96, 160, 96), 0, trench_z, None)
                g_u.spawn(-64, 0, 128, 's1')
                d_u = g_u.to_dict()
                if gm == 'q2':
                    d_u['game'] = 'q2'
                    d_u['player_starts'] = [(-64, 0, 128, 0)]
                d_u['triggers'] = [{
                    'classname': 'trigger_push',
                    'rect': [-32, -32, trig_x1, 32], 'z0': trig_z0, 'z1': 192,
                    'keys': {'angles': f'{pitch} {yaw} 0', 'speed': 45},
                }]
                dests = check.check_map(d_u, game=gm, quiet=True)['env']['TELEPORTS'].values()
                self.assertTrue(any(-128 + 16 * q[0] >= 160 and q[2] == far_z for q in dests), (lbl, gm))

        # Launch pad overhanging its ledge by 8-16u: the lower floor sets f_start but has no room to stand
        # inside the trigger, so the push must still launch from the ledge instead of being dropped
        # (including 64u-wide chutes and 64u-wide far doorways).
        for ov, drop, pitch, spd_k, half_y, far_door in (
            (8, 16, -60, 80, 96, False),
            (16, 32, -60, 80, 96, False),
            (16, 48, -45, 70, 96, False),
            (8, 32, -60, 80, 32, False),
            (8, 32, -45, 70, 96, True),
        ):
            for gm in ('q1', 'q2'):
                g_o = MiniGrid(-256, 704, -96, 96, bot=-64, top=768)
                g_o.carve((-256, -half_y, 704, half_y), 0, 704)
                g_o.fill((-256, -half_y, 0, half_y), 0, 128, None)
                g_o.fill((0, -half_y, 256, half_y), 0, 128 - drop, None)
                g_o.fill((256, -half_y, 704, half_y), 0, 128, None)
                if far_door:
                    g_o.fill((256, -96, 304, -32), 128, 704, None)
                    g_o.fill((256, 32, 304, 96), 128, 704, None)
                g_o.spawn(-128, 0, 128, 's1')
                d_o = g_o.to_dict()
                if gm == 'q2':
                    d_o['game'] = 'q2'
                    d_o['player_starts'] = [(-128, 0, 128, 0)]
                pad_hy = min(32, half_y)
                d_o['triggers'] = [{
                    'classname': 'trigger_push',
                    'rect': [-64, -pad_hy, ov, pad_hy], 'z0': 128, 'z1': 144,
                    'keys': {'angles': f'{pitch} 360 0', 'speed': spd_k},
                }]
                dests = check.check_map(d_o, game=gm, quiet=True)['env']['TELEPORTS'].values()
                far_x = 304 if far_door else 256
                self.assertTrue(any(-256 + 16 * q[0] >= far_x and q[2] == 128 for q in dests), (ov, drop, half_y, far_door, gm))

        # CDEFG-241: check.py parity — vertical wall over narrow 48u lava pool does not snap to rim
        g_l = MiniGrid(-512, 704, -192, 192, bot=-64, top=768)
        g_l.carve((-512, -192, 704, 192), 0, 768)
        g_l.fill((384, -192, 608, 192), 0, 192, None)
        g_l.fill((608, -192, 656, 192), 0, 176, None)
        g_l.fill((656, -192, 704, 192), 0, 448, None)
        g_l.spawn(-400, 0, 0, 's1')
        g_l.spawn(416, 0, 192, 's2')
        d_l = g_l.to_dict()
        d_l['liquids'] = [([608, -192, 656, 192], 176, 192, '*lava_bk')]
        d_l['triggers'] = [{
            'classname': 'trigger_push',
            'rect': [-64, -32, 0, 32], 'z0': 0, 'z1': 16,
            'keys': {'angles': '-45 360 0', 'speed': 95},
        }]
        res_l = check.check_map(d_l, quiet=True)
        self.assertEqual(res_l['env']['TELEPORTS'], {})


class TestBlindPockets(unittest.TestCase):
    def _arena_with_corridor(self, length=320, width=128):
        g = MiniGrid(-512, 768, -512, 512)
        g.carve((-384, -384, 256, 384), 0, 256)
        half = width // 2
        g.carve((256, -half, 256 + length, half), 0, 256)
        g.spawn(-256, -256, 0, 's1')
        g.spawn(-256, 256, 0, 's2')
        return g

    def test_deep_empty_corridor_fails(self):
        g = self._arena_with_corridor(length=320, width=128)
        res = check.check_map(g.to_dict(), quiet=True)
        self.assertEqual(len(res['pockets']), 1, res['pockets'])
        pk = res['pockets'][0]
        self.assertGreater(pk['depth'], pk['width'])
        self.assertEqual(pk['width'], 128)
        self.assertGreaterEqual(pk['depth'], 304)

    def test_shallow_empty_alcove_passes(self):
        g = self._arena_with_corridor(length=96, width=128)
        res = check.check_map(g.to_dict(), quiet=True)
        self.assertEqual(res['pockets'], [])

    def test_narrow_gutter_no_wider_than_player_not_reported_as_pocket(self):
        # Reproduce ca_offset_b3 gutter: a 32-wide, 16-deep strip along a wall beside a floor-16
        # room. The 32-wide hull step rule disconnects the sideways step up onto floor 16, leaving
        # a dead-end strip <= 32 wide that a 32-wide player cannot enter; must not report a pocket.
        g = MiniGrid(-512, 512, -512, 512)
        g.carve((-384, -384, 384, 384), 0, 256)
        g.fill((-192, -384, 384, 352), -128, 16, None)  # raises y < 352 to z=16, leaving 32u gutter y=352..384
        g.spawn(-288, -256, 0, 's1')
        g.spawn(256, 0, 16, 's2')
        res = check.check_map(g.to_dict(), quiet=True)
        self.assertEqual(res['pockets'], [], res['pockets'])

        # Control: a 48-wide empty dead-end corridor (> 32u) is still flagged as a blind pocket.
        g_wide = self._arena_with_corridor(length=256, width=48)
        res_wide = check.check_map(g_wide.to_dict(), quiet=True)
        self.assertEqual(len(res_wide['pockets']), 1, res_wide['pockets'])

    def test_deep_corridor_with_item_at_far_end_passes(self):
        g = self._arena_with_corridor(length=320, width=128)
        g.item('weapon_supernailgun', 512, 0, 0, 'SNG')
        res = check.check_map(g.to_dict(), quiet=True)
        self.assertEqual(res['pockets'], [])

    def test_deep_corridor_with_spawn_at_mouth_flags_empty_tail(self):
        g = self._arena_with_corridor(length=320, width=128)
        g.spawn(304, 0, 0, 'mouth')  # 272u of empty corridor left past spawn!
        res = check.check_map(g.to_dict(), quiet=True)
        self.assertEqual(len(res['pockets']), 1)
        self.assertGreater(res['pockets'][0]['depth'], 128)

    def test_corridor_connected_into_loop_passes(self):
        g = self._arena_with_corridor(length=320, width=128)
        # Add second arm back to the main room -> loop, not a pocket
        g.carve((448, 64, 576, 320), 0, 256)
        g.carve((256, 192, 448, 320), 0, 256)
        res = check.check_map(g.to_dict(), quiet=True)
        self.assertEqual(res['pockets'], [])

    def test_corridor_with_teleporter_exit_passes(self):
        g = self._arena_with_corridor(length=320, width=128)
        g.teleports.append([(512, -32, 576, 32), 0, 0, 0, 0, 0])
        res = check.check_map(g.to_dict(), quiet=True)
        self.assertEqual(res['pockets'], [])

    def test_root_swapping_merge_in_loop_not_reported_as_pocket(self):
        # Three parallel paths between cut node 14 and junction 6:
        #   14 -- 6
        #   14 -- 34 -- 32 -- 6
        #   14 -- 8 -- 21 -- 17 -- 31 -- 29 -- 20 -- 28 -- 23 -- 6
        # Removing {14} leaves all 11 remaining nodes in one connected component;
        # a size-swapping union-find merge must keep newly discovered nodes on
        # the surviving root's queue rather than dropping them onto a merged root.
        graph = {
            6: (32, 14, 23), 8: (21, 14), 14: (8, 34, 6), 17: (21, 31),
            20: (28, 29), 21: (8, 17), 23: (28, 6), 28: (20, 23),
            29: (20, 31), 31: (17, 29), 32: (34, 6), 34: (32, 14),
        }
        d = {'C': 16, 'XMIN': 0, 'YMIN': 0, 'spawns': [], 'team_spawns': [], 'items': []}
        for offset in range(4):
            coords = {v: (offset + idx * 2, 0, 0) for idx, v in enumerate(sorted(graph))}
            inv = {c: v for v, c in coords.items()}
            pks = check.check_pockets(
                d, set(coords.values()),
                lambda n, _s=40, _c=coords, _inv=inv: [_c[m] for m in graph[_inv[n]]],
            )
            self.assertEqual(pks, [], f'false pocket at offset={offset}: {pks}')

    def test_cli_reports_prism_and_pocket_problems(self):
        g = self._arena_with_corridor(length=320, width=128)
        g.octagon(0, 0, r=64)
        g.octagon(48, 112, r=64)
        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / 'test.json'
            jp.write_text(json.dumps(g.to_dict()), encoding='utf-8')
            proc = subprocess.run(
                [sys.executable, str(QMAP_DIR / 'check.py'), str(jp), '--min-prism-sep', '64'],
                capture_output=True, text=True, check=True,
            )
        self.assertIn('prism separation (< 64): 1 PROBLEMS', proc.stdout)
        self.assertIn('BLIND POCKETS: 1', proc.stdout)

    def test_exec_compat_for_contact_sightlines_and_routes(self):
        # contact.py, sightlines.py, routes.py, and pick_spawns*.py load check.py via exec()
        # and rely on its module-level globals (spawns, snodes, nodes, C, XMIN, bfs, etc.).
        g = self._arena_with_corridor(length=96, width=128)
        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / 'test.json'
            jp.write_text(json.dumps(g.to_dict()), encoding='utf-8')
            for script, extra in (
                ('contact.py', []),
                ('sightlines.py', []),
                ('routes.py', ['--from', '-256,-256,0', '--to', '-256,256,0']),
            ):
                proc = subprocess.run(
                    [sys.executable, str(QMAP_DIR / script), str(jp), *extra],
                    capture_output=True, text=True, check=True,
                )
                self.assertTrue(proc.stdout.strip(), f'{script} produced no output')


class TestThinTeleporterOverlapFallback(unittest.TestCase):
    """Thin (< C) teleporter triggers fall back to max-overlap cell(s) symmetrically."""

    @staticmethod
    def _symmetric_two_alcove_grid(trig_pos, sym='mirror'):
        """Central room with two symmetric spawns and two isolated alcoves reached via
        symmetric triggers (`trig_pos` and its mirror/rotate image), with wide return
        teleporters so alcoves are not traps."""
        g = MiniGrid(xmin=-512, xmax=512, ymin=-512, ymax=512, bot=-128, top=384, c=16)
        # Main hall: x in [-256, 256], y in [-128, 128]
        g.carve((-256, -128, 256, 128), 0, 256)
        # Two isolated alcoves (no walk connection from main hall)
        # Positive alcove: x in [288, 448], y in [-64, 64]
        # Negative alcove: x in [-448, -288], y in [-64, 64]
        g.carve((288, -64, 448, 64), 0, 256)
        g.carve((-448, -64, -288, 64), 0, 256)
        x0, y0, x1, y1 = trig_pos
        if sym == 'mirror':
            trig_neg = (-x1, y0, -x0, y1)
            spawns = [(-200, 8, 0, 0, 'S1'), (200, 8, 0, 180, 'S2')]
            dst_pos_xy, dst_neg_xy = (376, 8), (-376, 8)
            ret_pos_xy, ret_neg_xy = (8, 8), (-8, 8)
        else:
            trig_neg = (-x1, -y1, -x0, -y0)
            spawns = [(-200, -72, 0, 0, 'S1'), (200, 72, 0, 180, 'S2')]
            dst_pos_xy, dst_neg_xy = (376, 8), (-376, -8)
            ret_pos_xy, ret_neg_xy = (8, 8), (-8, -8)
        g.spawns = spawns
        # Forward thin triggers from main hall into each isolated alcove
        g.teleports.append([list(trig_pos), 0, dst_pos_xy[0], dst_pos_xy[1], 0, 0])
        g.teleports.append([list(trig_neg), 0, dst_neg_xy[0], dst_neg_xy[1], 0, 180])
        # Wide return triggers from each alcove back to main hall center
        g.teleports.append([[304, -32, 336, 32], 0, ret_pos_xy[0], ret_pos_xy[1], 0, 180])
        g.teleports.append([[-336, -32, -304, 32], 0, ret_neg_xy[0], ret_neg_xy[1], 0, 0])
        return g, dst_pos_xy, dst_neg_xy

    def test_thin_8u_straddling_trigger_registers_tied_cells_symmetrically(self):
        # 8u-wide trigger [124, -16, 132, 16] straddles x=128 evenly (4u in [112,128), 4u in [128,144))
        for sym in ('mirror', 'rotate'):
            with self.subTest(sym=sym):
                g, dst_pos_xy, dst_neg_xy = self._symmetric_two_alcove_grid((124, -16, 132, 16), sym=sym)
                res = check.check_map(g.to_dict(), quiet=True)
                self.assertEqual(res['problems'], [])
                self.assertEqual(res['traps'], [])
                env = res['env']
                C, XMIN, YMIN = env['C'], env['XMIN'], env['YMIN']
                dst_pos = (int((dst_pos_xy[0] - XMIN) // C), int((dst_pos_xy[1] - YMIN) // C), 0)
                dst_neg = (int((dst_neg_xy[0] - XMIN) // C), int((dst_neg_xy[1] - YMIN) // C), 0)
                # Both isolated alcoves must be reachable from spawns
                self.assertIn(dst_pos, env['reach'])
                self.assertIn(dst_neg, env['reach'])
                # Tied 4u/4u straddling cells on both sides must both be registered
                pos_cells = {k for k, v in env['TELEPORTS'].items() if v == dst_pos}
                neg_cells = {k for k, v in env['TELEPORTS'].items() if v == dst_neg}
                i_112 = int((112 - XMIN) // C)
                i_128 = int((128 - XMIN) // C)
                i_m144 = int((-144 - XMIN) // C)
                i_m128 = int((-128 - XMIN) // C)
                j_m16 = int((-16 - YMIN) // C)
                j_0 = int((0 - YMIN) // C)
                self.assertEqual(
                    pos_cells,
                    {(i_112, j_m16, 0), (i_112, j_0, 0), (i_128, j_m16, 0), (i_128, j_0, 0)},
                )
                self.assertEqual(
                    neg_cells,
                    {(i_m144, j_m16, 0), (i_m144, j_0, 0), (i_m128, j_m16, 0), (i_m128, j_0, 0)},
                )
                # Walk-distance symmetry from mirrored/rotated spawns to each alcove
                d0 = env['bfs'](env['snodes'][0])
                d1 = env['bfs'](env['snodes'][1])
                self.assertIn(dst_pos, d0)
                self.assertIn(dst_neg, d0)
                self.assertEqual(d0[dst_neg], d1[dst_pos])
                self.assertEqual(d0[dst_pos], d1[dst_neg])

    def test_thin_under_8u_centered_trigger_registers_max_overlap_cell_symmetrically(self):
        # 4u x 4u trigger [118, 6, 122, 10] centered inside single cell [112,128) x [0,16)
        for sym in ('mirror', 'rotate'):
            with self.subTest(sym=sym):
                g, dst_pos_xy, dst_neg_xy = self._symmetric_two_alcove_grid((118, 6, 122, 10), sym=sym)
                res = check.check_map(g.to_dict(), quiet=True)
                self.assertEqual(res['problems'], [])
                self.assertEqual(res['traps'], [])
                env = res['env']
                C, XMIN, YMIN = env['C'], env['XMIN'], env['YMIN']
                dst_pos = (int((dst_pos_xy[0] - XMIN) // C), int((dst_pos_xy[1] - YMIN) // C), 0)
                dst_neg = (int((dst_neg_xy[0] - XMIN) // C), int((dst_neg_xy[1] - YMIN) // C), 0)
                self.assertIn(dst_pos, env['reach'])
                self.assertIn(dst_neg, env['reach'])
                pos_cells = {k for k, v in env['TELEPORTS'].items() if v == dst_pos}
                neg_cells = {k for k, v in env['TELEPORTS'].items() if v == dst_neg}
                i_112 = int((112 - XMIN) // C)
                i_m128 = int((-128 - XMIN) // C)
                j_0 = int((0 - YMIN) // C)
                j_m16 = int((-16 - YMIN) // C)
                self.assertEqual(pos_cells, {(i_112, j_0, 0)})
                expected_neg_j = j_0 if sym == 'mirror' else j_m16
                self.assertEqual(neg_cells, {(i_m128, expected_neg_j, 0)})
                # Symmetric spawn-to-alcove walk distances
                d0 = env['bfs'](env['snodes'][0])
                d1 = env['bfs'](env['snodes'][1])
                self.assertEqual(d0[dst_neg], d1[dst_pos])
                self.assertEqual(d0[dst_pos], d1[dst_neg])

    def test_thin_uneven_3u_5u_straddling_trigger_picks_only_max_overlap_cell(self):
        # 8u x 8u trigger [125, 13, 133, 21] splits 3u/5u across x=128 and y=16:
        # 3u in [112,128) vs 5u in [128,144), and 3u in [0,16) vs 5u in [16,32).
        # Fallback must register ONLY the 5u cell on each axis (never the 3u cell).
        for sym in ('mirror', 'rotate'):
            with self.subTest(sym=sym):
                g, dst_pos_xy, dst_neg_xy = self._symmetric_two_alcove_grid((125, 13, 133, 21), sym=sym)
                res = check.check_map(g.to_dict(), quiet=True)
                self.assertEqual(res['problems'], [])
                self.assertEqual(res['traps'], [])
                env = res['env']
                C, XMIN, YMIN = env['C'], env['XMIN'], env['YMIN']
                dst_pos = (int((dst_pos_xy[0] - XMIN) // C), int((dst_pos_xy[1] - YMIN) // C), 0)
                dst_neg = (int((dst_neg_xy[0] - XMIN) // C), int((dst_neg_xy[1] - YMIN) // C), 0)
                self.assertIn(dst_pos, env['reach'])
                self.assertIn(dst_neg, env['reach'])
                pos_cells = {k for k, v in env['TELEPORTS'].items() if v == dst_pos}
                neg_cells = {k for k, v in env['TELEPORTS'].items() if v == dst_neg}
                i_128 = int((128 - XMIN) // C)
                i_m144 = int((-144 - XMIN) // C)
                j_16 = int((16 - YMIN) // C)
                j_m32 = int((-32 - YMIN) // C)
                self.assertEqual(pos_cells, {(i_128, j_16, 0)})
                expected_neg_j = j_16 if sym == 'mirror' else j_m32
                self.assertEqual(neg_cells, {(i_m144, expected_neg_j, 0)})
                # Symmetric spawn-to-alcove walk distances
                d0 = env['bfs'](env['snodes'][0])
                d1 = env['bfs'](env['snodes'][1])
                self.assertIn(dst_pos, d0)
                self.assertIn(dst_neg, d0)
                self.assertEqual(d0[dst_neg], d1[dst_pos])
                self.assertEqual(d0[dst_pos], d1[dst_neg])

    def test_wide_trigger_still_excludes_sub_half_cell_sliver(self):
        # 32u-wide trigger [12, 0, 44, 32] has 4u sliver in [0,16), 16u in [16,32), 12u in [32,48).
        # Existing >= C/2 rule must still exclude the 4u sliver cell [0,16).
        g = MiniGrid(xmin=-256, xmax=256, ymin=-256, ymax=256, bot=-128, top=384, c=16)
        g.carve((-192, -192, 192, 192), 0, 256)
        g.spawns = [(-128, 0, 0, 0, 'S1')]
        g.teleports.append([[12, 0, 44, 32], 0, -128, 0, 0, 0])
        res = check.check_map(g.to_dict(), quiet=True)
        env = res['env']
        C, XMIN, YMIN = env['C'], env['XMIN'], env['YMIN']
        xs = sorted({i for i, _j, _z in env['TELEPORTS']})
        self.assertEqual(xs, [int((16 - XMIN) // C), int((32 - XMIN) // C)])


# ------------------------------------------------------------------ synthetic clipnode tests for vprofile.py
def _build_convex_room_clipnodes(planes):
    """Build a clipnode tree for a convex empty room bounded by inward-pointing half-spaces
    (nx, ny, nz, d) where n . p >= d is INSIDE (empty) and n . p < d is OUTSIDE (solid)."""
    pn = np.array([[nx, ny, nz] for nx, ny, nz, _ in planes], dtype=np.float64)
    pd = np.array([d for _, _, _, d in planes], dtype=np.float64)
    k = len(planes)
    cplane = np.arange(k, dtype=np.int64)
    cchild = np.zeros((k, 2), dtype=np.int64)
    for i in range(k):
        cchild[i, 0] = (i + 1) if i + 1 < k else -1   # front (>= 0): inside empty
        cchild[i, 1] = -2                            # back (< 0): solid
    return np.array([0], dtype=np.int64), cplane, cchild, pn, pd


@unittest.skipUnless(HAS_NUMBA, 'numba required for vprofile tests')
class TestVprofilePassageWidth(unittest.TestCase):
    def test_narrow_axial_corridor_detected_and_64_passes(self):
        # 48-wide physical axial corridor in X: real walls at x=0 and x=48 -> hull-1 planes at x=16, x=32
        # Inward normals: (+1, 0, 0) d=16 and (-1, 0, 0) d=-32; floor z >= 24, ceiling z <= 200
        roots, cp, cc, pn, pd = _build_convex_room_clipnodes([
            (1, 0, 0, 16), (-1, 0, 0, -32),
            (0, 1, 0, -200), (0, -1, 0, -200),
            (0, 0, 1, 24), (0, 0, -1, -200),
        ])
        xs = np.array([24.0])
        ys = np.array([0.0])
        fs = np.array([0.0])
        # Threshold 64 -> max_spare = 31.5 -> spare=16 MUST be caught
        idx, spare, phys, h1, h2, n1, n2 = vprofile._scan_passages(roots, cp, cc, pn, pd, xs, ys, fs, 31.5)
        self.assertEqual(len(idx), 1)
        self.assertAlmostEqual(spare[0], 16.0, delta=0.2)
        self.assertAlmostEqual(phys[0], 48.0, delta=0.2)

        # 64-wide physical corridor: hull-1 planes at x=16 and x=48 -> spare=32
        roots2, cp2, cc2, pn2, pd2 = _build_convex_room_clipnodes([
            (1, 0, 0, 16), (-1, 0, 0, -48),
            (0, 1, 0, -200), (0, -1, 0, -200),
            (0, 0, 1, 24), (0, 0, -1, -200),
        ])
        xs2 = np.array([32.0])
        idx64, _, _, _, _, _, _ = vprofile._scan_passages(roots2, cp2, cc2, pn2, pd2, xs2, ys, fs, 31.5)
        self.assertEqual(len(idx64), 0)
        # Same 64-wide corridor caught when threshold raised to 88 (max_spare = 55.5)
        idx88, sp88, _, _, _, _, _ = vprofile._scan_passages(roots2, cp2, cc2, pn2, pd2, xs2, ys, fs, 55.5)
        self.assertEqual(len(idx88), 1)
        self.assertAlmostEqual(sp88[0], 32.0, delta=0.2)

    def test_open_90_degree_room_corner_not_flagged(self):
        # Huge 1000x1000 room; player standing tight in the SW corner (x=24, y=24, 8u from both hull-1 walls)
        roots, cp, cc, pn, pd = _build_convex_room_clipnodes([
            (1, 0, 0, 16), (-1, 0, 0, -1000),
            (0, 1, 0, 16), (0, -1, 0, -1000),
            (0, 0, 1, 24), (0, 0, -1, -200),
        ])
        xs = np.array([24.0, 20.0, 32.0])
        ys = np.array([24.0, 20.0, 24.0])
        fs = np.array([0.0, 0.0, 0.0])
        idx, _, _, _, _, _, _ = vprofile._scan_passages(roots, cp, cc, pn, pd, xs, ys, fs, 64.0)
        self.assertEqual(len(idx), 0)

    def test_diagonal_45_corridor_penalizes_axis_aligned_player_box(self):
        # 64-wide physical corridor at 45 degrees: +/-16 box expands each 45-deg plane by 16*sqrt(2) = 22.63
        # So hull-1 free width is 64 - 45.25 = 18.75 (< 31.5!), caught at min_passage=64!
        s = math.sqrt(0.5)
        half_hull1 = (64.0 - 32.0 * math.sqrt(2.0)) / 2.0  # ~9.37u each side of origin
        roots, cp, cc, pn, pd = _build_convex_room_clipnodes([
            (s, s, 0, -half_hull1), (-s, -s, 0, -half_hull1),
            (s, -s, 0, -200), (-s, s, 0, -200),
            (0, 0, 1, 24), (0, 0, -1, -200),
        ])
        xs = np.array([0.0])
        ys = np.array([0.0])
        fs = np.array([0.0])
        idx, spare, phys, _, _, _, _ = vprofile._scan_passages(roots, cp, cc, pn, pd, xs, ys, fs, 31.5)
        self.assertEqual(len(idx), 1)
        self.assertAlmostEqual(spare[0], 64.0 - 32.0 * math.sqrt(2.0), delta=0.3)
        self.assertAlmostEqual(phys[0], 64.0, delta=0.5)

    def test_bsp_pockets_detects_sealed_corridor_and_ignores_loop(self):
        class DummyBSP:
            ents = [{'classname': 'info_player_deathmatch', 'origin': '64 64 24'}]

        # Main 256x256 room (i=0..15, j=0..15) + 320-long 96-wide (6 hull-1 cells = 96 + 32 = 128u) blind hall
        nodes = []
        nid = {}
        for i in range(16):
            for j in range(16):
                nid[(i, j)] = len(nodes)
                nodes.append((i, j, 0.0))
        for i in range(16, 36):
            for j in range(4, 10):
                nid[(i, j)] = len(nodes)
                nodes.append((i, j, 0.0))
        adj = {n: [] for n in range(len(nodes))}
        for (i, j), u in nid.items():
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                v = nid.get((i + di, j + dj))
                if v is not None:
                    adj[u].append((v, 16.0, 'walk'))
        R = np.ones(len(nodes), dtype=bool)
        pks = vprofile._bsp_pockets(DummyBSP(), nodes, R, adj, 0.0, 0.0)
        self.assertEqual(len(pks), 1, pks)
        self.assertGreater(pks[0]['depth'], pks[0]['width'])

        # Connect far end of hall back to main room via teleport -> no longer a pocket!
        adj[nid[(35, 6)]].append((nid[(2, 2)], 0.0, 'tele'))
        pks2 = vprofile._bsp_pockets(DummyBSP(), nodes, R, adj, 0.0, 0.0)
        self.assertEqual(pks2, [])

    def test_bsp_pockets_root_swapping_merge_in_loop_not_reported(self):
        # 2-connected looping graph (3 paths between 0 and 3 plus a 2-connected ear
        # between 1 and 4 so any truncated component has depth 64 > width 48).
        # No single-node cut disconnects this graph, so _bsp_pockets must return [].
        class DummyBSP:
            ents = []

        adj = {u: [] for u in range(18)}

        def add_edge(u, v):
            adj[u].append((v, 16.0, 'walk'))
            adj[v].append((u, 16.0, 'walk'))

        add_edge(0, 3)
        add_edge(0, 1)
        add_edge(1, 4)
        add_edge(4, 3)
        add_edge(0, 2)
        for a, b in ((2, 5), (5, 6), (6, 7), (7, 8), (8, 9), (9, 10), (10, 11), (11, 12), (12, 3)):
            add_edge(a, b)
        for a, b in ((1, 13), (13, 14), (14, 15), (15, 16), (16, 4)):
            add_edge(a, b)

        nodes = [(u * 2, 0, 0.0) for u in range(18)]
        R = np.ones(len(nodes), dtype=bool)
        pks = vprofile._bsp_pockets(DummyBSP(), nodes, R, adj, 0.0, 0.0)
        self.assertEqual(pks, [], pks)

    def test_targets_supports_duel_and_large_reference_pools(self):
        large_rows = json.loads((REPO_ROOT / 'gallery' / 'profiles' / 'large_refs.json').read_text(encoding='utf-8'))
        sample = large_rows[0]
        import io
        import contextlib
        buf_duel = io.StringIO()
        with contextlib.redirect_stdout(buf_duel):
            vprofile.targets(sample, ref='duel')
        self.assertIn('five compact QW classics', buf_duel.getvalue())
        buf_large = io.StringIO()
        with contextlib.redirect_stdout(buf_large):
            vprofile.targets(sample, ref='large')
        self.assertIn('ten larger QW classics', buf_large.getvalue())
        self.assertNotIn('LOW', buf_large.getvalue())

        # --ref auto selects 'duel' up to AUTO_REF_LARGE_TRAVEL (1160u) and 'large' above it
        self.assertEqual(vprofile.resolve_ref({'travel_median': 900}, 'auto'), 'duel')
        self.assertEqual(vprofile.resolve_ref({'travel_median': vprofile.AUTO_REF_LARGE_TRAVEL}, 'auto'), 'duel')
        self.assertEqual(vprofile.resolve_ref({'travel_median': vprofile.AUTO_REF_LARGE_TRAVEL + 1}, 'auto'), 'large')
        self.assertEqual(vprofile.resolve_ref({'travel_median': 2200}, 'duel'), 'duel')
        self.assertEqual(vprofile.resolve_ref({'travel_median': 800}, 'large'), 'large')

        large_dm = next(r for r in large_rows if r['map'] == 'dm3')
        buf_auto_large = io.StringIO()
        with contextlib.redirect_stdout(buf_auto_large):
            vprofile.targets(large_dm, ref='auto')
        self.assertIn('ten larger QW classics, auto-selected --ref large', buf_auto_large.getvalue())
        self.assertNotIn('LOW', buf_auto_large.getvalue())

        compact = dict(sample, travel_median=918)
        buf_auto_duel = io.StringIO()
        with contextlib.redirect_stdout(buf_auto_duel):
            vprofile.targets(compact, ref='auto')
        self.assertIn('five compact QW classics, auto-selected --ref duel', buf_auto_duel.getvalue())

        # Q2 reference pools: default (None -> q2duel), explicit q2duel/q2dm, and auto
        q2_doc = json.loads((REPO_ROOT / 'gallery' / 'profiles' / 'q2_refs.json').read_text(encoding='utf-8'))
        q2_by_map = {m['map']: m['verticality'] for m in q2_doc['maps']}

        self.assertEqual(vprofile.AUTO_REF_Q2DM_TRAVEL, 1400)
        self.assertEqual(vprofile.resolve_ref({'travel_median': 900}, None), 'duel')
        self.assertEqual(vprofile.resolve_ref({'game': 'q2', 'travel_median': 900}, None), 'q2duel')
        self.assertEqual(vprofile.resolve_ref({'game': 'q2', 'travel_median': 900}, 'auto'), 'q2duel')
        self.assertEqual(vprofile.resolve_ref({'game': 'q2', 'travel_median': vprofile.AUTO_REF_Q2DM_TRAVEL}, 'auto'), 'q2duel')
        self.assertEqual(vprofile.resolve_ref({'game': 'q2', 'travel_median': vprofile.AUTO_REF_Q2DM_TRAVEL + 1}, 'auto'), 'q2dm')
        self.assertEqual(vprofile.resolve_ref({'game': 'q2', 'travel_median': 1800}, 'q2duel'), 'q2duel')
        self.assertEqual(vprofile.resolve_ref({'game': 'q2', 'travel_median': 800}, 'q2dm'), 'q2dm')

        # CDEFG-258: Q2 --ref auto routes multi-player TDM/RA2/DM layouts (e.g. q2rdm2, q2_pendulum,
        # and compact-travel TDM/RA2 maps like q2_spindle_b2/q2_trestle_b3/q2_stepwell_b4) to q2dm
        # via area + spawn capacity while keeping all 9 q2duel maps on q2duel.
        self.assertEqual(
            vprofile.resolve_ref({'game': 'q2', 'travel_median': 1108, 'floor_area_k': 2024, 'spawns': 11}, 'auto'),
            'q2dm',
        )
        self.assertEqual(
            vprofile.resolve_ref({'game': 'q2', 'travel_median': 1314, 'floor_area_k': 2501, 'spawns': 13}, 'auto'),
            'q2dm',
        )
        self.assertEqual(
            vprofile.resolve_ref({'game': 'q2', 'travel_median': 1200, 'floor_area_k': 2100, 'spawns': 9}, 'auto'),
            'q2dm',
        )
        for tm, area_k in ((838, 2597), (994, 2481), (1084, 2578)):
            self.assertEqual(
                vprofile.resolve_ref({'game': 'q2', 'travel_median': tm, 'floor_area_k': area_k, 'spawns': 13}, 'auto'),
                'q2dm',
            )
        self.assertEqual(
            vprofile.resolve_ref({'game': 'q2', 'travel_median': 1395, 'floor_area_k': 1855, 'spawns': 9}, 'auto'),
            'q2duel',
        )
        self.assertEqual(
            vprofile.resolve_ref({'game': 'q2', 'travel_median': 1301, 'floor_area_k': 2664, 'spawns': 6}, 'auto'),
            'q2duel',
        )

        # All 12 Q2 reference maps grade clean under ref='auto' (no false LOW/HIGH flags on
        # larger duel maps like q2duel4/q2duel6/q2duel8), with every q2duel map routing to q2duel
        # and q2dm1/q2rdm2 routing to q2dm.
        for entry in q2_doc['maps']:
            name = entry['map']
            row = entry['verticality']
            resolved = vprofile.resolve_ref(row, 'auto')
            if entry['pool'] == 'q2duel':
                self.assertEqual(resolved, 'q2duel', f'{name} should auto-select q2duel')
            if name in ('q2dm1', 'q2rdm2'):
                self.assertEqual(resolved, 'q2dm', f'{name} should auto-select q2dm')
            buf_auto = io.StringIO()
            with contextlib.redirect_stdout(buf_auto):
                vprofile.targets(row, ref='auto')
            out_auto = buf_auto.getvalue()
            self.assertNotIn('LOW', out_auto, f'{name} flagged LOW under ref=auto:\n{out_auto}')
            self.assertNotIn('HIGH', out_auto, f'{name} flagged HIGH under ref=auto:\n{out_auto}')

        buf_q2_duel = io.StringIO()
        with contextlib.redirect_stdout(buf_q2_duel):
            vprofile.targets(q2_by_map['q2duel5'], ref='q2duel')
        self.assertIn('nine Q2 duel reference maps', buf_q2_duel.getvalue())
        self.assertNotIn('LOW', buf_q2_duel.getvalue())
        self.assertNotIn('HIGH', buf_q2_duel.getvalue())

        buf_q2_dm = io.StringIO()
        with contextlib.redirect_stdout(buf_q2_dm):
            vprofile.targets(q2_by_map['q2dm1'], ref='q2dm')
        self.assertIn('three Q2 DM/TDM reference maps', buf_q2_dm.getvalue())
        self.assertNotIn('LOW', buf_q2_dm.getvalue())
        self.assertNotIn('HIGH', buf_q2_dm.getvalue())

        buf_q2_auto = io.StringIO()
        with contextlib.redirect_stdout(buf_q2_auto):
            vprofile.targets(q2_by_map['q2dm1'], ref='auto')
        self.assertIn(
            'three Q2 DM/TDM reference maps (q2dm1, q2dm3, q2rdm2), auto-selected --ref q2dm',
            buf_q2_auto.getvalue(),
        )
        self.assertNotIn('planned for 5.0.0', buf_q2_auto.getvalue())

        # Every Q2 reference map should land in the Q2_SIZE_BANDS label that names it
        # (regression: q2duel8 at 1451u previously overflowed the 1450u band into q2dm1's band),
        # and Q2_SIZE_BANDS stays travel-size-only without player-count claims that could disagree
        # with per-map spawn/area player_count_note values in q2_refs.json.
        for name, row in q2_by_map.items():
            line = vprofile.size_line(row)
            self.assertIn(name, line, f'{name} (travel_median={row["travel_median"]}) mislabeled: {line}')
            self.assertNotIn('FFA', line)
            self.assertNotIn('TDM', line)

        # Standalone qmap/ copies without gallery/profiles/q2_refs.json degrade gracefully
        # instead of crashing build.sh with FileNotFoundError.
        orig_q2_refs = vprofile.Q2_REFS_PATH
        try:
            vprofile.Q2_REFS_PATH = str(REPO_ROOT / 'gallery' / 'profiles' / '__missing_q2_refs__.json')
            buf_missing = io.StringIO()
            with contextlib.redirect_stdout(buf_missing):
                vprofile.targets(q2_by_map['q2duel5'], ref='q2duel')
            out_missing = buf_missing.getvalue()
            self.assertIn('targets unavailable', out_missing)
            self.assertIn('__missing_q2_refs__.json', out_missing)
            self.assertIn('size: travel median', out_missing)
        finally:
            vprofile.Q2_REFS_PATH = orig_q2_refs

        with self.assertRaises(ValueError):
            vprofile.targets(sample, ref='unknown')

    def test_travel_estimator_spatial_stability_and_rj_paired_consistency(self):
        # CDEFG-240: removing a handful of edge cells or reindexing the node list must not
        # reshuffle sources or cause a large jump in travel_median / travel_p90, and paired
        # RJ travel must stay consistent and report travel_pairs_unlocked_share.
        nx, ny = 50, 20  # 1,000 floor cells (> source_cap=120 to exercise spatial bucketing)
        nodes = [(i, j, 0.0) for i in range(nx) for j in range(ny)]
        idx_of = {(i, j): k for k, (i, j, _) in enumerate(nodes)}
        adj = {k: [] for k in range(len(nodes))}
        d8 = (
            (1, 0, 16.0), (-1, 0, 16.0), (0, 1, 16.0), (0, -1, 16.0),
            (1, 1, 16.0 * (2.0 ** 0.5)), (1, -1, 16.0 * (2.0 ** 0.5)),
            (-1, 1, 16.0 * (2.0 ** 0.5)), (-1, -1, 16.0 * (2.0 ** 0.5)),
        )
        for i in range(nx):
            for j in range(ny):
                u = idx_of[(i, j)]
                for di, dj, c in d8:
                    v = idx_of.get((i + di, j + dj))
                    if v is not None:
                        adj[u].append((v, c, 'walk'))

        all_ids = list(range(len(nodes)))
        base = vprofile.estimate_travel_stats(adj, nodes, 0.0, 0.0, 16.0, all_ids, source_cap=120)
        exact = vprofile.estimate_travel_stats(adj, nodes, 0.0, 0.0, 16.0, all_ids, source_cap=len(nodes))
        self.assertTrue(base['has_pairs'])
        self.assertLessEqual(abs(base['travel_median'] - exact['travel_median']), 16.0)
        self.assertLessEqual(abs(base['travel_p90'] - exact['travel_p90']), 24.0)

        # Removing 6 edge cells at i=0 must barely move travel_median / travel_p90
        dropped = {idx_of[(0, j)] for j in range(6)}
        kept_ids = [u for u in all_ids if u not in dropped]
        adj_pert = {
            u: [(v, c, k) for v, c, k in es if v not in dropped]
            for u, es in adj.items() if u not in dropped
        }
        pert = vprofile.estimate_travel_stats(
            adj_pert, nodes, 0.0, 0.0, 16.0, kept_ids, source_cap=120, n_nodes=len(nodes),
        )
        self.assertLessEqual(abs(pert['travel_median'] - base['travel_median']), 12.0)
        self.assertLessEqual(abs(pert['travel_p90'] - base['travel_p90']), 16.0)

        # Reversing node order (index permutation) must yield identical travel metrics
        perm = list(reversed(range(len(nodes))))
        inv_perm = {old: new for new, old in enumerate(perm)}
        nodes_perm = [nodes[old] for old in perm]
        adj_perm = {
            inv_perm[u]: [(inv_perm[v], c, k) for v, c, k in es]
            for u, es in adj.items()
        }
        reindexed = vprofile.estimate_travel_stats(
            adj_perm, nodes_perm, 0.0, 0.0, 16.0, list(range(len(nodes_perm))), source_cap=120,
        )
        self.assertAlmostEqual(reindexed['travel_median'], base['travel_median'], places=4)
        self.assertAlmostEqual(reindexed['travel_p90'], base['travel_p90'], places=4)

        # Paired RJ shortcut + unlocked one-way direction: RJ shortens paired median and
        # reports unlocked share cleanly in (0, 1).
        adj_oneway = {u: list(es) for u, es in adj.items()}
        # Block walk from east half (i>=25) back to west half (i<25), keep west->east
        for j in range(ny):
            u_east = idx_of[(25, j)]
            adj_oneway[u_east] = [(v, c, k) for v, c, k in adj_oneway[u_east] if nodes[v][0] >= 25]
        adj_rj = {u: list(es) for u, es in adj_oneway.items()}
        # Add RJ return bridge and shortcut across the room
        for j in range(ny):
            adj_rj[idx_of[(25, j)]].append((idx_of[(24, j)], 32.0, 'rj'))
        adj_rj[idx_of[(5, 10)]].append((idx_of[(45, 10)], 64.0, 'rj'))
        adj_rj[idx_of[(45, 10)]].append((idx_of[(5, 10)], 64.0, 'rj'))
        rj_res = vprofile.estimate_travel_stats(
            adj_oneway, nodes, 0.0, 0.0, 16.0, all_ids, adj_rj=adj_rj, source_cap=120,
        )
        self.assertLess(rj_res['rj_travel_median'], rj_res['travel_median'])
        self.assertGreater(rj_res['travel_pairs_unlocked'], 0)
        self.assertGreater(rj_res['travel_pairs_unlocked_share'], 0.20)
        self.assertLess(rj_res['travel_pairs_unlocked_share'], 0.30)

    def test_reference_tables_match_profile_jsons_min_max(self):
        import contextlib
        import io

        duel_names = {'aerowalk', 'ztndm3', 'dapak12', 'naked3', 'naked4'}
        profiles = json.loads(
            (REPO_ROOT / 'gallery' / 'profiles' / 'profiles.json').read_text(encoding='utf-8')
        )
        duel_rows = [r for r in profiles if r['map'] in duel_names]
        self.assertEqual({r['map'] for r in duel_rows}, duel_names)

        large_rows = json.loads(
            (REPO_ROOT / 'gallery' / 'profiles' / 'large_refs.json').read_text(encoding='utf-8')
        )
        self.assertEqual(len(large_rows), 10)

        q2_doc = json.loads(
            (REPO_ROOT / 'gallery' / 'profiles' / 'q2_refs.json').read_text(encoding='utf-8')
        )
        q2_tables = vprofile.load_q2_ref_targets()
        q2duel_rows = [m['verticality'] for m in q2_doc['maps'] if m['pool'] == 'q2duel']
        q2dm_rows = [m['verticality'] for m in q2_doc['maps'] if m['pool'] == 'q2dm']
        self.assertEqual(len(q2duel_rows), 9)
        self.assertEqual(len(q2dm_rows), 3)

        for ref, rows, table in (
            ('duel', duel_rows, vprofile.REFERENCE),
            ('large', large_rows, vprofile.REFERENCE_LARGE),
            ('q2duel', q2duel_rows, q2_tables['q2duel'][0]),
            ('q2dm', q2dm_rows, q2_tables['q2dm'][0]),
        ):
            for metric, (lo, hi, _, _) in table.items():
                vals = [r[metric] for r in rows]
                self.assertEqual(lo, min(vals), f'{ref} {metric} lo mismatch vs reference JSON')
                self.assertEqual(hi, max(vals), f'{ref} {metric} hi mismatch vs reference JSON')
            for row in rows:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    vprofile.targets(row, ref=ref)
                out = buf.getvalue()
                self.assertNotIn('LOW', out, f"{row['map']} flagged LOW against {ref} ref:\n{out}")
                self.assertNotIn('HIGH', out, f"{row['map']} flagged HIGH against {ref} ref:\n{out}")
                self.assertIn('advisory shape (not pass/fail):', out)
                for sk, _ in vprofile.ADVISORY_SHAPE_SPECS:
                    self.assertIn(sk, out)

        # Backfilled advisory shape fields and reference tables across all 5 profile JSONs
        ctf_rows = json.loads(
            (REPO_ROOT / 'gallery' / 'profiles' / 'ctf_refs.json').read_text(encoding='utf-8')
        )
        q2_ctf_rows = json.loads(
            (REPO_ROOT / 'gallery' / 'profiles' / 'q2_ctf_refs.json').read_text(encoding='utf-8')
        )['maps']
        shape_keys = [k for k, _ in vprofile.ADVISORY_SHAPE_SPECS]
        for label, all_rows in (
            ('profiles.json', profiles),
            ('large_refs.json', large_rows),
            ('ctf_refs.json', ctf_rows),
            ('q2_ctf_refs.json', q2_ctf_rows),
            ('q2_refs.json', q2duel_rows + q2dm_rows),
        ):
            for row in all_rows:
                for sk in shape_keys:
                    self.assertIn(sk, row, f"{label} {row.get('map')} missing {sk}")
                    self.assertGreater(row[sk], 0, f"{label} {row.get('map')} {sk}={row[sk]}")
                self.assertLessEqual(row['footprint_fill'], 1.0)
                self.assertLessEqual(row['headroom_p25'], row['headroom_p50'])
                self.assertLessEqual(row['headroom_p50'], row['headroom_p90'])

        q2_shape_tables = vprofile.load_q2_ref_shape_targets()
        for ref, rows, stable in (
            ('duel', duel_rows, vprofile.REFERENCE_SHAPE),
            ('large', large_rows, vprofile.REFERENCE_LARGE_SHAPE),
            ('q2duel', q2duel_rows, q2_shape_tables['q2duel']),
            ('q2dm', q2dm_rows, q2_shape_tables['q2dm']),
        ):
            for sk in shape_keys:
                lo, hi, _ = stable[sk]
                vals = [r[sk] for r in rows]
                self.assertEqual(lo, min(vals), f'{ref} shape {sk} lo mismatch')
                self.assertEqual(hi, max(vals), f'{ref} shape {sk} hi mismatch')
            if ref in ('q2duel', 'q2dm'):
                adv_doc = q2_doc['pools'][ref]['advisory_shape']
                for sk in shape_keys:
                    lo, hi, _ = stable[sk]
                    self.assertEqual(adv_doc[sk]['min'], lo, f'{ref} advisory_shape {sk} min')
                    self.assertEqual(adv_doc[sk]['max'], hi, f'{ref} advisory_shape {sk} max')


class TestItemPrismClearance(unittest.TestCase):
    def _arena(self):
        g = MiniGrid(-512, 512, -512, 512)
        g.carve((-384, -384, 384, 384), 0, 256)
        g.spawn(-256, -256, 0, 's1')
        g.spawn(256, -256, 0, 's2')
        return g

    def test_item_clipping_prism_caught_even_when_later_carve_strips_diag(self):
        # Reproduce CDEFG-56 gap #3: prism() places 'diag' stand-ins, then a later carve()
        # overlapping the prism erases 'diag' from cols[][] while the solid brush stays in PRISMS[].
        g = self._arena()
        g.chamfer((-384, -384, 384, 384), 'ne', 192, 0, 256)  # hypotenuse x + y = 576
        # Later carve strips 'diag' across the NE quadrant
        g.carve((128, 128, 384, 384), 0, 256)
        # Item centered at (288, 288): NE corner (304, 304) has x + y = 608 > 576 -> clips prism #0
        g.item('item_spikes', 288, 288, 0, 'n')
        res = check.check_map(g.to_dict(), quiet=True)
        self.assertTrue(
            any('clips prism #0' in p for p in res['item_problems']),
            res['item_problems'],
        )

        # Exact flush contact (zero intersection area): center (272, 272) -> NE corner (288, 288)
        # lies right on x + y = 576 -> reports "touches prism #0" rather than "clips".
        g_touch = self._arena()
        g_touch.chamfer((-384, -384, 384, 384), 'ne', 192, 0, 256)
        g_touch.carve((128, 128, 384, 384), 0, 256)
        g_touch.item('item_spikes', 272, 272, 0, 'n')
        res_touch = check.check_map(g_touch.to_dict(), quiet=True)
        self.assertTrue(
            any('touches prism #0' in p for p in res_touch['item_problems']),
            res_touch['item_problems'],
        )

        # Item within 16u of the prism face (not touching, 'diag' stripped): center (264, 264) ->
        # NE corner (280, 280) has x+y=560, perp distance to x+y=576 is 16/sqrt(2) ~= 11.3u < 16u
        g2 = self._arena()
        g2.chamfer((-384, -384, 384, 384), 'ne', 192, 0, 256)
        g2.carve((128, 128, 384, 384), 0, 256)
        g2.item('item_spikes', 264, 264, 0, 'n')
        res2 = check.check_map(g2.to_dict(), quiet=True)
        self.assertTrue(
            any('of prism #0' in p for p in res2['item_problems']),
            res2['item_problems'],
        )

        # Control: item moved clear of the chamfer (> 16u away) passes cleanly
        g3 = self._arena()
        g3.chamfer((-384, -384, 384, 384), 'ne', 192, 0, 256)
        g3.carve((128, 128, 384, 384), 0, 256)
        g3.item('item_spikes', 224, 224, 0, 'n')
        res3 = check.check_map(g3.to_dict(), quiet=True)
        self.assertEqual(res3['item_problems'], [])

    def test_item_on_or_under_bridge_prism_not_flagged(self):
        g = self._arena()
        # Elevated walkable bridge slab z=96..128 (items under at z=0 have z+56=56 <= 96)
        g.prism([(-128, -64), (128, -64), (128, 64), (-128, 64)], 96, 128, kind='bridge')
        g.item('item_health', 0, 0, 0, 'h')
        res = check.check_map(g.to_dict(), quiet=True)
        self.assertEqual(res['item_problems'], [])


# ------------------------------------------------------------------ synthetic BSP29 item clearance tests
def _expand_inward_planes_hull1(hull0_planes):
    """Expand inward-pointing hull-0 half-spaces (nx, ny, nz, d) (n . p >= d inside empty)
    by the Quake player hull-1 AABB (-16,-16,-24)..(+16,+16,+32)."""
    out = []
    for nx, ny, nz, d in hull0_planes:
        L = math.sqrt(nx * nx + ny * ny + nz * nz)
        ux, uy, uz, ud = nx / L, ny / L, nz / L, d / L
        # Supporting distance of hull-1 box in the outward direction (-u):
        # max_{v in [-16..16]x[-16..16]x[-24..32]} (-u . v)
        shift = abs(ux) * 16.0 + abs(uy) * 16.0 + (24.0 * uz if uz > 0 else -32.0 * uz)
        out.append((ux, uy, uz, ud + shift))
    return out


def _write_convex_room_bsp(path, *, hull0_planes, hull1_planes=None, bounds=(0, 0, 0, 384, 384, 256),
                           spawns=(), items=(), slab_z=None):
    """Write a minimal self-contained BSP29 file for a convex empty room bounded by inward
    half-spaces (nx, ny, nz, d) where n . p >= d is EMPTY and n . p < d is SOLID.
    Optional slab_z=(z0, z1) inserts a horizontal solid floor/bridge slab across the room
    (hull-0 solid for z0 < z < z1; hull-1 solid for z0 - 32 < z < z1 + 24)."""
    if hull1_planes is None:
        hull1_planes = _expand_inward_planes_hull1(hull0_planes)

    planes = []

    def add_plane(nx, ny, nz, d):
        L = math.sqrt(nx * nx + ny * ny + nz * nz)
        ux, uy, uz, ud = nx / L, ny / L, nz / L, d / L
        ptype = 0 if abs(ux) == 1.0 else (1 if abs(uy) == 1.0 else (2 if abs(uz) == 1.0 else 3))
        idx = len(planes)
        planes.append((float(ux), float(uy), float(uz), float(ud), ptype))
        return idx

    nodes = []
    for i, (nx, ny, nz, d) in enumerate(hull0_planes):
        p = add_plane(nx, ny, nz, d)
        if i + 1 < len(hull0_planes):
            front = i + 1
        else:
            front = len(hull0_planes) if slab_z is not None else -1  # leaf 0 -> CONTENTS_EMPTY (-1)
        back = -2                                                    # leaf 1 -> CONTENTS_SOLID (-2)
        nodes.append((p, front, back))
    if slab_z is not None:
        sz0, sz1 = slab_z
        p_hi = add_plane(0, 0, 1, sz1)
        p_lo = add_plane(0, 0, -1, -sz0)
        nodes.append((p_hi, -1, len(nodes) + 1))
        nodes.append((p_lo, -1, -2))

    clipnodes = []
    for i, (nx, ny, nz, d) in enumerate(hull1_planes):
        p = add_plane(nx, ny, nz, d)
        if i + 1 < len(hull1_planes):
            front = i + 1
        else:
            front = len(hull1_planes) if slab_z is not None else -1  # CONTENTS_EMPTY (-1)
        back = -2                                                    # CONTENTS_SOLID (-2)
        clipnodes.append((p, front, back))
    if slab_z is not None:
        sz0, sz1 = slab_z
        p_hi = add_plane(0, 0, 1, sz1 + 24.0)
        p_lo = add_plane(0, 0, -1, -(sz0 - 32.0))
        clipnodes.append((p_hi, -1, len(clipnodes) + 1))
        clipnodes.append((p_lo, -1, -2))

    ents = ['{\n"classname" "worldspawn"\n}\n']
    for sx, sy, sz in spawns:
        ents.append(f'{{\n"classname" "info_player_deathmatch"\n"origin" "{sx:g} {sy:g} {sz:g}"\n}}\n')
    for it in items:
        cl, ix, iy, iz = it[:4]
        sf = it[4] if len(it) > 4 else 0
        body = f'"classname" "{cl}"\n"origin" "{ix:g} {iy:g} {iz:g}"\n'
        if sf:
            body += f'"spawnflags" "{sf}"\n'
        ents.append('{\n' + body + '}\n')

    lump_ents = ''.join(ents).encode('latin1') + b'\x00'
    lump_planes = b''.join(struct.pack('<3ffi', *p) for p in planes)
    lump_miptex = struct.pack('<ii', 1, 8) + b'solid\x00' + b'\x00' * 10
    lump_nodes = b''.join(struct.pack('<ihh3h3hHH', p, f, b, 0, 0, 0, 0, 0, 0, 0, 0) for p, f, b in nodes)
    lump_clipnodes = b''.join(struct.pack('<ihh', p, f, b) for p, f, b in clipnodes)
    # Leaf 0 = CONTENTS_EMPTY (-1), leaf 1 = CONTENTS_SOLID (-2)
    lump_leaves = (
        struct.pack('<ii3h3hHH4B', -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        + struct.pack('<ii3h3hHH4B', -2, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    )
    bx0, by0, bz0, bx1, by1, bz1 = bounds
    lump_models = struct.pack(
        '<3f3f3f4i3i',
        float(bx0), float(by0), float(bz0),
        float(bx1), float(by1), float(bz1),
        0.0, 0.0, 0.0,
        0, 0, 0, 0,
        2, 0, 0,
    )

    lumps = [b''] * 15
    lumps[0] = lump_ents
    lumps[1] = lump_planes
    lumps[2] = lump_miptex
    lumps[5] = lump_nodes
    lumps[9] = lump_clipnodes
    lumps[10] = lump_leaves
    lumps[14] = lump_models

    header_size = 4 + 15 * 8
    offset = header_size
    directory = []
    body = bytearray()
    for data in lumps:
        directory.append((offset, len(data)))
        body.extend(data)
        pad = (-len(data)) % 4
        if pad:
            body.extend(b'\x00' * pad)
        offset += len(data) + pad

    header = bytearray(struct.pack('<i', 29))
    for off, length in directory:
        header.extend(struct.pack('<ii', off, length))
    pathlib.Path(path).write_bytes(bytes(header) + bytes(body))


@unittest.skipUnless(HAS_NUMBA, 'numba required for vprofile tests')
class TestVprofileItemClearance(unittest.TestCase):
    def _run_check(self, bsp_path):
        res = vprofile.profile(str(bsp_path))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            vprofile.check_report(res)
        return res, buf.getvalue()

    def test_corner_origin_vs_center_origin_classes(self):
        # Match QuakeWorld items.qc & template/_out.py CORNER set (not item_armor*)
        self.assertEqual(
            vprofile.ITEM_CORNER_CLASSES,
            frozenset({'item_health', 'item_shells', 'item_spikes', 'item_rockets', 'item_cells'}),
        )
        room = [
            (1, 0, 0, 0), (-1, 0, 0, -256),
            (0, 1, 0, 0), (0, -1, 0, -256),
            (0, 0, 1, 0), (0, 0, -1, -256),
        ]
        with tempfile.TemporaryDirectory() as td:
            # Center-origin armor at x=236 (box [220..252], 4u clear of x=256 wall):
            # the old buggy +16 armor offset would shift it to x=252 (inside wall).
            p_ok = pathlib.Path(td) / 'armor_ok.bsp'
            _write_convex_room_bsp(
                p_ok, hull0_planes=room, bounds=(0, 0, 0, 256, 256, 256),
                spawns=[(64, 64, 24), (64, 192, 24)],
                items=[('item_armor2', 236, 128, 8)],
            )
            res_ok, out_ok = self._run_check(p_ok)
            self.assertEqual(res_ok['_check']['items_clipped'], [])
            self.assertEqual(res_ok['_check']['items_unreached'], [])
            self.assertIn('every item reachable and clear of solid', out_ok)

            # Corner-origin ammo box (item_spikes) at origin x=232 -> actual center x=248
            # (box [232..264] clips 8u into east wall x=256). Old code skipped +16 on ammo!
            p_bad = pathlib.Path(td) / 'ammo_clip.bsp'
            _write_convex_room_bsp(
                p_bad, hull0_planes=room, bounds=(0, 0, 0, 256, 256, 256),
                spawns=[(64, 64, 24), (64, 192, 24)],
                items=[('item_spikes', 232, 128, 8, 1)],
            )
            res_bad, out_bad = self._run_check(p_bad)
            clipped = res_bad['_check']['items_clipped']
            self.assertEqual(len(clipped), 1, clipped)
            self.assertEqual(clipped[0]['classname'], 'item_spikes')
            self.assertEqual(clipped[0]['center'], (248.0, 144.0))
            self.assertTrue(clipped[0]['hull1_solid'])
            self.assertGreater(clipped[0]['hull0_hits'], 0)
            self.assertIn('ITEM item_spikes', out_bad)
            self.assertNotIn('every item reachable and clear of solid', out_bad)

    def test_ammo_box_clipping_angled_prism_wall_flagged(self):
        # 384x384x256 room with a 45-degree NE spandrel prism (x + y <= 512).
        # Hull-1 safe limit is cx + cy <= 480; hull-0 wall starts at x + y = 512.
        s = math.sqrt(0.5)
        angled_room = [
            (1, 0, 0, 0), (-1, 0, 0, -384),
            (0, 1, 0, 0), (0, -1, 0, -384),
            (0, 0, 1, 0), (0, 0, -1, -256),
            (-s, -s, 0, -512.0 * s),
        ]
        with tempfile.TemporaryDirectory() as td:
            # item_spikes (flags=1) at origin (232, 232, 8) -> center (248, 248), cx+cy=496 > 480,
            # NE box corner (263, 263) has x+y=526 > 512 (embedded in angled prism!).
            # Open reachable floor sits right beside it (node_near succeeds -> items_unreached=[]).
            p_clip = pathlib.Path(td) / 'angled_clip.bsp'
            _write_convex_room_bsp(
                p_clip, hull0_planes=angled_room, bounds=(0, 0, 0, 384, 384, 256),
                spawns=[(64, 64, 24), (64, 304, 24)],
                items=[('item_spikes', 232, 232, 8, 1)],
            )
            res_clip, out_clip = self._run_check(p_clip)
            self.assertEqual(res_clip['_check']['items_unreached'], [])
            clipped = res_clip['_check']['items_clipped']
            self.assertEqual(len(clipped), 1, clipped)
            self.assertEqual(clipped[0]['classname'], 'item_spikes')
            self.assertEqual(clipped[0]['origin'], (232, 232, 8))
            self.assertEqual(clipped[0]['center'], (248.0, 248.0))
            self.assertTrue(clipped[0]['hull1_solid'])
            self.assertGreater(clipped[0]['hull0_hits'], 0)
            self.assertIn('trapped in hull-1 solid (droptofloor allsolid)', out_clip)
            self.assertIn('clips hull-0 solid', out_clip)

            # Moving item_spikes back to origin (200, 200, 8) -> center (216, 216), cx+cy=432 <= 480
            p_clear = pathlib.Path(td) / 'angled_clear.bsp'
            _write_convex_room_bsp(
                p_clear, hull0_planes=angled_room, bounds=(0, 0, 0, 384, 384, 256),
                spawns=[(64, 64, 24), (64, 304, 24)],
                items=[('item_spikes', 200, 200, 8, 1)],
            )
            res_clear, out_clear = self._run_check(p_clear)
            self.assertEqual(res_clear['_check']['items_clipped'], [])
            self.assertIn('every item reachable and clear of solid', out_clear)

    def test_item_starting_in_hull1_solid_and_hull0_only_and_no_floor(self):
        with tempfile.TemporaryDirectory() as td:
            # 1a. Startsolid-then-empty under a low 60u ceiling: item at origin z=8 -> droptofloor
            #     start z_h1+6=38 enters the ceiling (38+32=70 > 60), so startsolid=True, but the
            #     trace drops into empty space [28..24] and lands at floor z~0.03 (allsolid=False).
            #     Matches real QW SV_RecursiveHullCheck / PF_droptofloor -> must NOT be flagged!
            low_room = [
                (1, 0, 0, 0), (-1, 0, 0, -256),
                (0, 1, 0, 0), (0, -1, 0, -256),
                (0, 0, 1, 0), (0, 0, -1, -60),
            ]
            p_low = pathlib.Path(td) / 'low_ceil_ok.bsp'
            _write_convex_room_bsp(
                p_low, hull0_planes=low_room, bounds=(0, 0, 0, 256, 256, 60),
                spawns=[(64, 64, 24), (192, 192, 24)],
                items=[('weapon_rocketlauncher', 128, 128, 8)],
            )
            res_low, out_low = self._run_check(p_low)
            self.assertEqual(res_low['_check']['items_clipped'], [], res_low['_check']['items_clipped'])
            self.assertIn('every item reachable and clear of solid', out_low)

            # 1b. Genuinely buried item (origin below floor -> allsolid across entire 256u drop)
            normal_room = [
                (1, 0, 0, 0), (-1, 0, 0, -256),
                (0, 1, 0, 0), (0, -1, 0, -256),
                (0, 0, 1, 0), (0, 0, -1, -256),
            ]
            p_buried = pathlib.Path(td) / 'buried_allsolid.bsp'
            _write_convex_room_bsp(
                p_buried, hull0_planes=normal_room, bounds=(0, 0, 0, 256, 256, 256),
                spawns=[(64, 64, 24), (192, 192, 24)],
                items=[('weapon_rocketlauncher', 128, 128, -40)],
            )
            res_buried, out_buried = self._run_check(p_buried)
            clipped_buried = res_buried['_check']['items_clipped']
            self.assertEqual(len(clipped_buried), 1, clipped_buried)
            self.assertTrue(clipped_buried[0]['hull1_solid'])
            self.assertIn('trapped in hull-1 solid (droptofloor allsolid)', out_buried)

            # 1c. Hull-1-only allsolid (e.g. CLIP-only wall at x<=224 while hull-0 extends to x=256):
            #     item at x=232 is clear in hull-0 (+2..+30) but allsolid in hull-1 across all Z.
            clip_wall_h1 = _expand_inward_planes_hull1([
                (1, 0, 0, 0), (-1, 0, 0, -224),
                (0, 1, 0, 0), (0, -1, 0, -256),
                (0, 0, 1, 0), (0, 0, -1, -256),
            ])
            p_h1 = pathlib.Path(td) / 'hull1_allsolid_only.bsp'
            _write_convex_room_bsp(
                p_h1, hull0_planes=normal_room, hull1_planes=clip_wall_h1,
                bounds=(0, 0, 0, 256, 256, 256),
                spawns=[(64, 64, 24), (160, 192, 24)],
                items=[('weapon_rocketlauncher', 232, 128, 8)],
            )
            res_h1, out_h1 = self._run_check(p_h1)
            clipped_h1 = res_h1['_check']['items_clipped']
            self.assertEqual(len(clipped_h1), 1, clipped_h1)
            self.assertTrue(clipped_h1[0]['hull1_solid'])
            self.assertEqual(clipped_h1[0]['hull0_hits'], 0)
            self.assertIn('trapped in hull-1 solid (droptofloor allsolid)', out_h1)

            # 2. Hull-0 box intrusion while hull-1 is clear (explicitly decoupled hulls)
            wide_room = [
                (1, 0, 0, 0), (-1, 0, 0, -384),
                (0, 1, 0, 0), (0, -1, 0, -384),
                (0, 0, 1, 0), (0, 0, -1, -256),
            ]
            s = math.sqrt(0.5)
            h0_with_clip = wide_room + [(-s, -s, 0, -400.0 * s)]
            p_h0 = pathlib.Path(td) / 'hull0_only.bsp'
            _write_convex_room_bsp(
                p_h0,
                hull0_planes=h0_with_clip,
                hull1_planes=_expand_inward_planes_hull1(wide_room),
                bounds=(0, 0, 0, 384, 384, 256),
                spawns=[(64, 64, 24), (64, 256, 24)],
                items=[('item_cells', 192, 192, 8)],  # center (208,208), NE corner (223,223): 446 > 400
            )
            res_h0, out_h0 = self._run_check(p_h0)
            clipped_h0 = res_h0['_check']['items_clipped']
            self.assertEqual(len(clipped_h0), 1, clipped_h0)
            self.assertFalse(clipped_h0[0]['hull1_solid'])
            self.assertGreater(clipped_h0[0]['hull0_hits'], 0)
            self.assertIn('clips hull-0 solid', out_h0)

            # 3. Missing floor support underneath (> 256u drop -> droptofloor fails)
            tall_room = [
                (1, 0, 0, 0), (-1, 0, 0, -256),
                (0, 1, 0, 0), (0, -1, 0, -256),
                (0, 0, 1, 0), (0, 0, -1, -512),
            ]
            p_nf = pathlib.Path(td) / 'no_floor.bsp'
            _write_convex_room_bsp(
                p_nf, hull0_planes=tall_room, bounds=(0, 0, 0, 256, 256, 512),
                spawns=[(64, 64, 24), (192, 192, 24)],
                items=[('item_shells', 112, 112, 320)],
            )
            res_nf, out_nf = self._run_check(p_nf)
            clipped_nf = res_nf['_check']['items_clipped']
            self.assertEqual(len(clipped_nf), 1, clipped_nf)
            self.assertFalse(clipped_nf[0]['hull1_solid'])
            self.assertTrue(clipped_nf[0]['no_floor'])
            self.assertIn('no solid floor support underneath', out_nf)

    def test_item_on_clip_or_edge_support_is_non_failing_note(self):
        # Hull-1 floor sits at z=0 (e.g. a clip brush), while hull-0 floor is at z=-16:
        # droptofloor() succeeds cleanly at floor_z ~= 0, so it must NOT be flagged as a
        # droptofloor failure — only reported as a non-failing note.
        h0_room = [
            (1, 0, 0, 0), (-1, 0, 0, -256),
            (0, 1, 0, 0), (0, -1, 0, -256),
            (0, 0, 1, -16), (0, 0, -1, -256),
        ]
        h1_room = _expand_inward_planes_hull1([
            (1, 0, 0, 0), (-1, 0, 0, -256),
            (0, 1, 0, 0), (0, -1, 0, -256),
            (0, 0, 1, 0), (0, 0, -1, -256),
        ])
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / 'clip_floor.bsp'
            _write_convex_room_bsp(
                p, hull0_planes=h0_room, hull1_planes=h1_room,
                bounds=(0, 0, -16, 256, 256, 256),
                spawns=[(64, 64, 24), (192, 192, 24)],
                items=[('weapon_rocketlauncher', 128, 128, 8)],
            )
            res, out = self._run_check(p)
            self.assertEqual(res['_check']['items_clipped'], [])
            notes = res['_check']['items_notes']
            self.assertEqual(len(notes), 1, notes)
            self.assertFalse(notes[0]['no_floor'])
            self.assertTrue(notes[0]['thin_floor'])
            self.assertIn('note: ITEM weapon_rocketlauncher', out)
            self.assertIn('rests on <1u hull-0 support', out)
            self.assertNotIn('droptofloor fails', out)
            self.assertIn('every item reachable and clear of solid', out)

    def test_item_slab_drop_through_flagged_and_high_open_air_drop_passes(self):
        # Two-story room [0..256]^2 x [0..288] with a solid floor/bridge slab at z=128..144.
        # Hull-1 slab spans z=96..168; lower floor is at z=0, upper floor is at z=144.
        stacked_room = [
            (1, 0, 0, 0), (-1, 0, 0, -256),
            (0, 1, 0, 0), (0, -1, 0, -256),
            (0, 0, 1, 0), (0, 0, -1, -288),
        ]
        with tempfile.TemporaryDirectory() as td:
            # 1. Item embedded in the upper slab (origin z=136 -> droptofloor start z_h1+6=166
            #    starts in solid inside [96..168], exits underside, and lands cleanly on the
            #    lower floor z~=0 with clear landed hull-0 box): must be flagged as slab drop-through.
            p_drop = pathlib.Path(td) / 'slab_drop_through.bsp'
            _write_convex_room_bsp(
                p_drop, hull0_planes=stacked_room, bounds=(0, 0, 0, 256, 256, 288),
                spawns=[(64, 64, 24), (192, 192, 24)],
                items=[('weapon_rocketlauncher', 128, 128, 136)],
                slab_z=(128, 144),
            )
            res_drop, out_drop = self._run_check(p_drop)
            clipped = res_drop['_check']['items_clipped']
            self.assertEqual(len(clipped), 1, clipped)
            self.assertEqual(clipped[0]['classname'], 'weapon_rocketlauncher')
            self.assertFalse(clipped[0]['hull1_solid'])
            self.assertFalse(clipped[0]['no_floor'])
            self.assertEqual(clipped[0]['hull0_hits'], 0)
            self.assertTrue(clipped[0]['dropped_through'])
            self.assertAlmostEqual(clipped[0]['floor_z'], 0.0, delta=0.2)
            self.assertIn('drops through solid slab (authored base z=136 -> landed floor z=0, 136u drop)', out_drop)
            self.assertEqual(res_drop['_check']['items_unreached'], [])
            self.assertNotIn('need the hook or a rocket jump', out_drop)
            self.assertNotIn('unreachable on foot', out_drop)
            self.assertNotIn('every item reachable and clear of solid', out_drop)

            # 2. Control: item cleanly placed on top of the upper slab (origin z=152 -> floor z~=144)
            p_top = pathlib.Path(td) / 'slab_top_ok.bsp'
            _write_convex_room_bsp(
                p_top, hull0_planes=stacked_room, bounds=(0, 0, 0, 256, 256, 288),
                spawns=[(64, 64, 168), (192, 192, 168)],
                items=[('weapon_rocketlauncher', 128, 128, 152)],
                slab_z=(128, 144),
            )
            res_top, out_top = self._run_check(p_top)
            self.assertEqual(res_top['_check']['items_clipped'], [], res_top['_check']['items_clipped'])
            self.assertEqual(res_top['_check']['items_notes'], [], res_top['_check']['items_notes'])
            self.assertIn('every item reachable and clear of solid', out_top)

            # 3. High-placed item near a low ceiling (z=128) dropping >32u in open air to floor z=0:
            #    origin z=72 -> z_h1+6=102 > hull-1 ceiling 96 (startsolid=True) and drop=72u > 32u,
            #    but no hull-0 solid intervenes between base_z+2=74 and floor_z+2~=2 -> passes cleanly.
            low_ceil_room = [
                (1, 0, 0, 0), (-1, 0, 0, -256),
                (0, 1, 0, 0), (0, -1, 0, -256),
                (0, 0, 1, 0), (0, 0, -1, -128),
            ]
            p_air = pathlib.Path(td) / 'high_open_air_drop_ok.bsp'
            _write_convex_room_bsp(
                p_air, hull0_planes=low_ceil_room, bounds=(0, 0, 0, 256, 256, 128),
                spawns=[(64, 64, 24), (192, 192, 24)],
                items=[('weapon_rocketlauncher', 128, 128, 72)],
            )
            bsp_air = vprofile.BSP(str(p_air))
            status, startsolid, frac = vprofile._droptofloor_tree1(
                int(bsp_air.models[0]['h'][1]), bsp_air.cplane, bsp_air.cchild, bsp_air.pn, bsp_air.pd,
                128.0, 128.0, 102.0, 102.0 - 256.0,
            )
            self.assertEqual(status, 0)
            self.assertTrue(startsolid)
            landed_floor = (102.0 - frac * 256.0) - 24.0
            self.assertGreater(72.0 - landed_floor, 32.0)

            res_air, out_air = self._run_check(p_air)
            self.assertEqual(res_air['_check']['items_clipped'], [], res_air['_check']['items_clipped'])
            self.assertEqual(res_air['_check']['items_notes'], [], res_air['_check']['items_notes'])
            self.assertIn('every item reachable and clear of solid', out_air)

    def test_droptofloor_stack_overflow_returns_unknown_not_trapped(self):
        # 260 nested horizontal planes (> MAXD=256) all crossed by the vertical drop
        # z=256 -> z=0; previously returned allsolid=True (false "trapped" failure).
        depth = 260
        pn = np.zeros((depth, 3), dtype=np.float64)
        pn[:, 2] = 1.0
        pd = np.array([1.0 + 0.5 * k for k in range(depth)], dtype=np.float64)
        cplane = np.arange(depth, dtype=np.int64)
        cchild = np.full((depth, 2), -2, dtype=np.int64)
        cchild[:-1, 0] = np.arange(1, depth, dtype=np.int64)
        cchild[-1, 0] = -1

        status, _, _ = vprofile._droptofloor_tree1(0, cplane, cchild, pn, pd, 0.0, 0.0, 256.0, 0.0)
        self.assertEqual(status, -1)

        roots = np.array([0], dtype=np.int64)
        drop_code, _ = vprofile._droptofloor1(roots, cplane, cchild, pn, pd, 0.0, 0.0, 256.0, 256.0)
        self.assertEqual(drop_code, -1)

        class DummyOverflowBSP:
            ents = [{'classname': 'weapon_rocketlauncher', 'origin': '0 0 226'}]
            nplane = np.zeros(1, dtype=np.int64)
            nchild = np.full((1, 2), -1, dtype=np.int64)
            lcont = np.array([-1], dtype=np.int64)

        b = DummyOverflowBSP()
        b.cplane, b.cchild, b.pn, b.pd = cplane, cchild, pn, pd
        roots0 = np.array([-1], dtype=np.int64)
        issues, notes = vprofile._check_items_solid(b, roots, roots0)
        self.assertEqual(issues, [])
        self.assertEqual(len(notes), 1, notes)
        self.assertFalse(notes[0]['hull1_solid'])
        self.assertFalse(notes[0]['no_floor'])
        self.assertIn('depth limit (unknown)', notes[0]['reasons'][0])

    def test_clean_all_item_classes_pass(self):
        room = [
            (1, 0, 0, 0), (-1, 0, 0, -512),
            (0, 1, 0, 0), (0, -1, 0, -512),
            (0, 0, 1, 0), (0, 0, -1, -256),
        ]
        all_items = [
            ('item_health', 64, 128, 8),
            ('item_shells', 128, 128, 8),
            ('item_spikes', 192, 128, 8, 1),
            ('item_rockets', 256, 128, 8),
            ('item_cells', 320, 128, 8),
            ('item_armor1', 96, 256, 8),
            ('item_armor2', 192, 256, 8),
            ('item_armorInv', 288, 256, 8),
            ('item_artifact_super_damage', 384, 256, 32),
            ('weapon_rocketlauncher', 256, 384, 8),
        ]
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / 'all_clean.bsp'
            _write_convex_room_bsp(
                p, hull0_planes=room, bounds=(0, 0, 0, 512, 512, 256),
                spawns=[(64, 64, 24), (448, 448, 24)],
                items=all_items,
            )
            res, out = self._run_check(p)
            self.assertEqual(res['_check']['items_clipped'], [])
            self.assertEqual(res['_check']['items_unreached'], [])
            self.assertIn('every item reachable and clear of solid', out)

    def test_bsp_pockets_uses_corrected_corner_origin_for_ammo(self):
        # Main 256x256 room (i=0..15, j=0..15) + 320-long blind hall (i=16..35, j=4..9,
        # cell centers y=72..152).
        nodes = []
        nid = {}
        for i in range(16):
            for j in range(16):
                nid[(i, j)] = len(nodes)
                nodes.append((i, j, 0.0))
        for i in range(16, 36):
            for j in range(4, 10):
                nid[(i, j)] = len(nodes)
                nodes.append((i, j, 0.0))
        adj = {n: [] for n in range(len(nodes))}
        for (i, j), u in nid.items():
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                v = nid.get((i + di, j + dj))
                if v is not None:
                    adj[u].append((v, 16.0, 'walk'))
        R = np.ones(len(nodes), dtype=bool)

        # 0. Control: with no item in the blind hall, _bsp_pockets detects 1 pocket.
        class DummyEmptyBSP:
            ents = [
                {'classname': 'info_player_deathmatch', 'origin': '64 64 24'},
            ]

        self.assertEqual(len(vprofile._bsp_pockets(DummyEmptyBSP(), nodes, R, adj, 0.0, 0.0)), 1)

        # 1. Corner-origin item_spikes at origin y=40: actual center y=56 (16u from j=4 center
        #    y=72, within 24u POI radius -> suppresses pocket). By contrast, center-origin
        #    item_armor2 at the same y=40 stays 32u away and leaves the pocket flagged.
        class DummyAmmoBSP:
            ents = [
                {'classname': 'info_player_deathmatch', 'origin': '64 64 24'},
                {'classname': 'item_spikes', 'origin': '536 40 8'},
            ]

        class DummyArmorFarBSP:
            ents = [
                {'classname': 'info_player_deathmatch', 'origin': '64 64 24'},
                {'classname': 'item_armor2', 'origin': '536 40 8'},
            ]

        self.assertEqual(vprofile._bsp_pockets(DummyAmmoBSP(), nodes, R, adj, 0.0, 0.0), [])
        self.assertEqual(len(vprofile._bsp_pockets(DummyArmorFarBSP(), nodes, R, adj, 0.0, 0.0)), 1)

        # 2. Center-origin item_armor2 at origin y=168: actual center y=168 (16u from j=9 center
        #    y=152, within 24u -> suppresses pocket). By contrast, corner-origin item_spikes at
        #    y=168 shifts to center y=184 (32u away) and leaves the pocket flagged.
        class DummyArmorBSP:
            ents = [
                {'classname': 'info_player_deathmatch', 'origin': '64 64 24'},
                {'classname': 'item_armor2', 'origin': '536 168 8'},
            ]

        class DummyAmmoFarBSP:
            ents = [
                {'classname': 'info_player_deathmatch', 'origin': '64 64 24'},
                {'classname': 'item_spikes', 'origin': '536 168 8'},
            ]

        self.assertEqual(vprofile._bsp_pockets(DummyArmorBSP(), nodes, R, adj, 0.0, 0.0), [])
        self.assertEqual(len(vprofile._bsp_pockets(DummyAmmoFarBSP(), nodes, R, adj, 0.0, 0.0)), 1)


def _write_push_room_bsp(path, *, bounds=(0, 0, 0, 512, 384, 384), ledge_x=320, ledge_z=128,
                         balcony_bottom=None, spawns=(), pushes=()):
    """Write a minimal synthetic BSP29 room [0..bx1] x [0..by1] x [0..bz1] with an east raised
    ledge/balcony at x >= ledge_x (top floor z = ledge_z) and optional trigger_push submodels.
    If `balcony_bottom` is given (e.g. 96), the ledge is a floating slab [balcony_bottom..ledge_z]
    with open walkable floor at z = 0 underneath it.
    Each push in `pushes` is (mn_xyz, mx_xyz, angles_str, speed_key).
    """
    bx0, by0, bz0, bx1, by1, bz1 = bounds
    hull0_outer = [
        (1, 0, 0, bx0), (-1, 0, 0, -bx1),
        (0, 1, 0, by0), (0, -1, 0, -by1),
        (0, 0, 1, bz0), (0, 0, -1, -bz1),
    ]
    hull1_outer = _expand_inward_planes_hull1(hull0_outer)
    planes = []

    def add_plane(nx, ny, nz, d):
        L = math.sqrt(nx * nx + ny * ny + nz * nz)
        ux, uy, uz, ud = nx / L, ny / L, nz / L, d / L
        ptype = 0 if abs(ux) == 1.0 else (1 if abs(uy) == 1.0 else (2 if abs(uz) == 1.0 else 3))
        idx = len(planes)
        planes.append((float(ux), float(uy), float(uz), float(ud), ptype))
        return idx

    nodes = []
    for i, (nx, ny, nz, d) in enumerate(hull0_outer):
        p = add_plane(nx, ny, nz, d)
        front = i + 1 if i + 1 < len(hull0_outer) else (len(hull0_outer) if ledge_x is not None else -1)
        nodes.append((p, front, -2))
    if ledge_x is not None:
        # Empty if x <= ledge_x, else empty if z >= ledge_z (or z <= balcony_bottom if slab)
        p_lx = add_plane(-1, 0, 0, -ledge_x)
        p_lz = add_plane(0, 0, 1, ledge_z)
        base = len(nodes)
        nodes.append((p_lx, -1, base + 1))
        if balcony_bottom is not None:
            p_lb = add_plane(0, 0, -1, -balcony_bottom)
            nodes.append((p_lz, -1, base + 2))
            nodes.append((p_lb, -1, -2))
        else:
            nodes.append((p_lz, -1, -2))

    clipnodes = []
    for i, (nx, ny, nz, d) in enumerate(hull1_outer):
        p = add_plane(nx, ny, nz, d)
        front = i + 1 if i + 1 < len(hull1_outer) else (len(hull1_outer) if ledge_x is not None else -1)
        clipnodes.append((p, front, -2))
    if ledge_x is not None:
        # Hull-1 expansion of solid block x >= ledge_x, z in [bz0/balcony_bottom .. ledge_z]
        p_lx1 = add_plane(-1, 0, 0, -(ledge_x - 16.0))
        p_lz1 = add_plane(0, 0, 1, ledge_z + 24.0)
        base = len(clipnodes)
        clipnodes.append((p_lx1, -1, base + 1))
        if balcony_bottom is not None:
            p_lb1 = add_plane(0, 0, -1, -(balcony_bottom - 32.0))
            clipnodes.append((p_lz1, -1, base + 2))
            clipnodes.append((p_lb1, -1, -2))
        else:
            clipnodes.append((p_lz1, -1, -2))

    ents = ['{\n"classname" "worldspawn"\n}\n']
    for sx, sy, sz in spawns:
        ents.append(f'{{\n"classname" "info_player_deathmatch"\n"origin" "{sx:g} {sy:g} {sz:g}"\n}}\n')
    models = [(
        (float(bx0), float(by0), float(bz0)),
        (float(bx1), float(by1), float(bz1)),
        (0.0, 0.0, 0.0),
        (0, 0, 0, 0),
        2, 0, 0,
    )]
    for mn, mx, angles_str, speed_key in pushes:
        mi = len(models)
        models.append((
            tuple(float(v) for v in mn),
            tuple(float(v) for v in mx),
            (0.0, 0.0, 0.0),
            (-1, -1, -1, 0),
            1, 0, 0,
        ))
        ents.append(
            f'{{\n"classname" "trigger_push"\n"model" "*{mi}"\n'
            f'"angles" "{angles_str}"\n"speed" "{speed_key:g}"\n}}\n'
        )

    lump_ents = ''.join(ents).encode('latin1') + b'\x00'
    lump_planes = b''.join(struct.pack('<3ffi', *p) for p in planes)
    lump_miptex = struct.pack('<ii', 1, 8) + b'solid\x00' + b'\x00' * 10
    lump_nodes = b''.join(struct.pack('<ihh3h3hHH', p, f, b, 0, 0, 0, 0, 0, 0, 0, 0) for p, f, b in nodes)
    lump_clipnodes = b''.join(struct.pack('<ihh', p, f, b) for p, f, b in clipnodes)
    lump_leaves = (
        struct.pack('<ii3h3hHH4B', -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        + struct.pack('<ii3h3hHH4B', -2, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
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
    lumps[10] = lump_leaves
    lumps[14] = lump_models

    header_size = 4 + 15 * 8
    offset = header_size
    directory = []
    body = bytearray()
    for data in lumps:
        directory.append((offset, len(data)))
        body.extend(data)
        pad = (-len(data)) % 4
        if pad:
            body.extend(b'\x00' * pad)
        offset += len(data) + pad

    header = bytearray(struct.pack('<i', 29))
    for off, length in directory:
        header.extend(struct.pack('<ii', off, length))
    pathlib.Path(path).write_bytes(bytes(header) + bytes(body))


@unittest.skipUnless(HAS_NUMBA, 'numba required for vprofile tests')
class TestVprofilePushPads(unittest.TestCase):
    def _run_check(self, bsp_path, map_json=None):
        res = vprofile.profile(str(bsp_path), map_json=map_json)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            vprofile.check_report(res)
        return res, buf.getvalue()

    def test_auto_computed_jumppad_lands_on_target_and_passes_check(self):
        from test_primitives import _load_template
        tpl = _load_template('none', layout_src='', items_src='')
        pad_r = (96, 160, 160, 224)
        dest = (384, 192, 128)
        sp_key, pitch, yaw = tpl['_jumppad_params'](pad_r, 0, *dest)
        with tempfile.TemporaryDirectory() as td:
            bsp_p = pathlib.Path(td) / 'pad_ok.bsp'
            json_p = pathlib.Path(td) / 'pad_ok.json'
            _write_push_room_bsp(
                bsp_p,
                spawns=[(64, 64, 24), (448, 192, 152)],
                pushes=[((pad_r[0], pad_r[1], 0), (pad_r[2], pad_r[3], 48), f'{pitch:g} {yaw:g} 0', sp_key)],
            )
            json_p.write_text(json.dumps({'pushes': [[list(pad_r), 0, *dest, 90]]}), encoding='utf-8')
            res, out = self._run_check(bsp_p)
            self.assertEqual(res['_check']['pads_checked'], 1)
            self.assertEqual(res['_check']['pad_misses'], [])
            self.assertIn('every item reachable and clear of solid; push pads on target', out)

    def test_push_into_wall_while_falling_lands_at_its_foot(self):
        # An 800 u/s launch at 45 degrees meets the wall face at x=640 about 190u up, already
        # falling: the player drops down the face to the floor instead of never landing.
        pad_r = (96, 160, 160, 224)
        with tempfile.TemporaryDirectory() as td:
            bsp_p = pathlib.Path(td) / 'wall_hit.bsp'
            json_p = pathlib.Path(td) / 'wall_hit.json'
            _write_push_room_bsp(
                bsp_p, bounds=(0, 0, 0, 768, 384, 512), ledge_x=640, ledge_z=480,
                spawns=[(64, 64, 24), (448, 320, 24)],
                pushes=[((pad_r[0], pad_r[1], 0), (pad_r[2], pad_r[3], 48), '-45 0 0', 80)],
            )
            json_p.write_text(json.dumps({'pushes': [[list(pad_r), 0, 616, 192, 0, 0]]}), encoding='utf-8')
            res, _out = self._run_check(bsp_p)
            self.assertEqual(res['_check']['pads_checked'], 1)
            self.assertEqual(res['_check']['pad_misses'], [])

    def test_setback_clears_recessed_ledge_face_in_vprofile(self):
        # Mirror of Opus 5.5's setback repro: pad at x=160..224 (center 192, z=8) aiming east
        # at dest (416, 192, 224), with solid ledge edge at x=288 (128u in front of dest).
        # Without setback, auto-pitch aims into the ledge face and vprofile flags the miss;
        # with setback=128, the solver steepens the arc so the 32x32 hull clears the lip.
        from test_primitives import _load_template
        tpl = _load_template('none', layout_src='', items_src='')
        pad_r = (160, 160, 224, 224)
        dest = (416, 192, 224)
        sp_no, p_no, y_no = tpl['_jumppad_params'](pad_r, 8, *dest)
        sp_sb, p_sb, y_sb = tpl['_jumppad_params'](pad_r, 8, *dest, setback=128)
        with tempfile.TemporaryDirectory() as td:
            bsp_miss = pathlib.Path(td) / 'ledge_miss.bsp'
            _write_push_room_bsp(
                bsp_miss,
                bounds=(0, 0, 8, 576, 384, 512),
                ledge_x=288,
                ledge_z=224,
                spawns=[(64, 64, 32), (480, 192, 248)],
                pushes=[((pad_r[0], pad_r[1], 8), (pad_r[2], pad_r[3], 56), f'{p_no:g} {y_no:g} 0', sp_no)],
            )
            res_miss, _ = self._run_check(bsp_miss, map_json={'pushes': [[list(pad_r), 8, *dest, 90]]})
            self.assertEqual(len(res_miss['_check']['pad_misses']), 1, res_miss['_check']['pad_misses'])

            bsp_ok = pathlib.Path(td) / 'ledge_ok.bsp'
            _write_push_room_bsp(
                bsp_ok,
                bounds=(0, 0, 8, 576, 384, 512),
                ledge_x=288,
                ledge_z=224,
                spawns=[(64, 64, 32), (480, 192, 248)],
                pushes=[((pad_r[0], pad_r[1], 8), (pad_r[2], pad_r[3], 56), f'{p_sb:g} {y_sb:g} 0', sp_sb)],
            )
            res_ok, out_ok = self._run_check(bsp_ok, map_json={'pushes': [[list(pad_r), 8, *dest, 90]]})
            self.assertEqual(res_ok['_check']['pad_misses'], [], res_ok['_check']['pad_misses'])
            self.assertIn('push pads on target', out_ok)

            # Explicit pitch near zero clearance (gap=160, setback=128, pitch=-61 -> ~1.9u analytic)
            # is rejected with 16u margin, and following the advised pitch passes vprofile.
            dest2 = (480, 192, 224)  # ledge_x=352 (gap=160), setback=128
            with self.assertRaisesRegex(ValueError, r'steeper than -(\d+\.\d+)') as ctx:
                tpl['_jumppad_params'](pad_r, 8, *dest2, pitch=-61.0, setback=128)
            advised = -round(float(re.search(r'steeper than -(\d+\.\d+)', str(ctx.exception)).group(1)) + 0.1, 1)
            sp_adv, p_adv, y_adv = tpl['_jumppad_params'](pad_r, 8, *dest2, pitch=advised, setback=128)
            bsp_adv = pathlib.Path(td) / 'ledge_adv.bsp'
            _write_push_room_bsp(
                bsp_adv,
                bounds=(0, 0, 8, 640, 384, 512),
                ledge_x=352,
                ledge_z=224,
                spawns=[(64, 64, 32), (544, 192, 248)],
                pushes=[((pad_r[0], pad_r[1], 8), (pad_r[2], pad_r[3], 56), f'{p_adv:g} {y_adv:g} 0', sp_adv)],
            )
            res_adv, out_adv = self._run_check(bsp_adv, map_json={'pushes': [[list(pad_r), 8, *dest2, 90]]})
            self.assertEqual(res_adv['_check']['pad_misses'], [], res_adv['_check']['pad_misses'])
            self.assertIn('push pads on target', out_adv)

            # 64x64 pad at z=8, 8u gap to a 48u ledge (top z=56), auto with setback 64/128/192:
            # auto scan picks a self-consistent pitch that clears the lip in vprofile.
            for sb in (64, 128, 192):
                dest_low = (232 + sb, 192, 56)
                sp_l, p_l, y_l = tpl['_jumppad_params'](pad_r, 8, *dest_low, setback=sb)
                bsp_low = pathlib.Path(td) / f'ledge_low_{sb}.bsp'
                _write_push_room_bsp(
                    bsp_low,
                    bounds=(0, 0, 8, 232 + sb + 160, 384, 512),
                    ledge_x=232,
                    ledge_z=56,
                    spawns=[(64, 64, 32), (232 + sb + 64, 192, 80)],
                    pushes=[((pad_r[0], pad_r[1], 8), (pad_r[2], pad_r[3], 56), f'{p_l:g} {y_l:g} 0', sp_l)],
                )
                res_l, out_l = self._run_check(bsp_low, map_json={'pushes': [[list(pad_r), 8, *dest_low, 90]]})
                self.assertEqual(res_l['_check']['pad_misses'], [], (sb, res_l['_check']['pad_misses']))
                self.assertIn('push pads on target', out_l)

    def test_overspeed_10x_pad_hits_ceiling_and_is_flagged_as_miss(self):
        # Reproduce CDEFG-62: passing launch speed (~580 u/s) as raw trigger_push speed key
        # launches at 5,800 u/s (capped at 2,000), slams into ceiling, and misses the ledge.
        pad_r = (96, 160, 160, 224)
        dest = (384, 192, 128)
        with tempfile.TemporaryDirectory() as td:
            bsp_p = pathlib.Path(td) / 'pad_10x.bsp'
            json_p = pathlib.Path(td) / 'pad_10x.json'
            _write_push_room_bsp(
                bsp_p,
                spawns=[(64, 64, 24), (448, 192, 152)],
                pushes=[((pad_r[0], pad_r[1], 0), (pad_r[2], pad_r[3], 48), '-75 0 0', 914)],
            )
            json_p.write_text(json.dumps({'pushes': [[list(pad_r), 0, *dest, 90]]}), encoding='utf-8')
            res, out = self._run_check(bsp_p)
            misses = res['_check']['pad_misses']
            self.assertEqual(len(misses), 1, misses)
            self.assertEqual(misses[0]['speed_key'], 914.0)
            self.assertIn('PUSH PAD at (128, 192, 0)', out)
            self.assertIn('intended (384, 192, 128)', out)
            self.assertNotIn('push pads on target', out)

    def test_same_floor_far_landing_and_different_floor_under_balcony_both_flagged(self):
        from test_primitives import _load_template
        tpl = _load_template('none', layout_src='', items_src='')
        pad_r = (96, 160, 160, 224)
        with tempfile.TemporaryDirectory() as td:
            # 1. Lands on right floor (z=128) near x=368, but intended dest is x=480 (> 64u away)
            sp_key, pitch, yaw = tpl['_jumppad_params'](pad_r, 0, 368, 192, 128)
            bsp_far = pathlib.Path(td) / 'pad_far.bsp'
            _write_push_room_bsp(
                bsp_far,
                spawns=[(64, 64, 24), (448, 192, 152)],
                pushes=[((pad_r[0], pad_r[1], 0), (pad_r[2], pad_r[3], 48), f'{pitch:g} {yaw:g} 0', sp_key)],
            )
            res_far, out_far = self._run_check(
                bsp_far,
                map_json={'pushes': [[list(pad_r), 0, 480, 192, 128, 90]]},
            )
            misses_far = res_far['_check']['pad_misses']
            self.assertEqual(len(misses_far), 1, misses_far)
            self.assertGreater(misses_far[0]['dist_xy'], 64.0)
            self.assertEqual(misses_far[0]['dz'], 0.0)
            self.assertIn('> 64u', out_far)

            # 2. Lands within 64u horizontally (x~384) but on lower floor z=0 under a z=192 balcony
            sp_low, p_low, y_low = tpl['_jumppad_params'](pad_r, 0, 384, 192, 0, pitch=-40)
            bsp_under = pathlib.Path(td) / 'pad_under.bsp'
            _write_push_room_bsp(
                bsp_under,
                ledge_z=192,
                balcony_bottom=160,
                spawns=[(64, 64, 24), (448, 192, 216)],
                pushes=[((pad_r[0], pad_r[1], 0), (pad_r[2], pad_r[3], 48), f'{p_low:g} {y_low:g} 0', sp_low)],
            )
            res_under, out_under = self._run_check(
                bsp_under,
                map_json={'pushes': [[list(pad_r), 0, 384, 192, 192, 90]]},
            )
            misses_under = res_under['_check']['pad_misses']
            self.assertEqual(len(misses_under), 1, misses_under)
            self.assertLessEqual(misses_under[0]['dist_xy'], 64.0)
            self.assertEqual(misses_under[0]['dz'], -192.0)
            self.assertIn('on another floor', out_under)

    def test_missing_entity_and_non_generator_sibling_json_behavior(self):
        pad_r = (96, 160, 160, 224)
        with tempfile.TemporaryDirectory() as td:
            bsp_p = pathlib.Path(td) / 'no_pad.bsp'
            _write_push_room_bsp(
                bsp_p,
                spawns=[(64, 64, 24), (224, 192, 24)],
                pushes=[],
            )
            # 1. No sibling JSON -> 0 checked, 0 misses (no false positives on classic BSPs)
            res_none, out_none = self._run_check(bsp_p)
            self.assertEqual(res_none['_check']['pads_checked'], 0)
            self.assertEqual(res_none['_check']['pad_misses'], [])
            self.assertNotIn('push pads on target', out_none)

            # 2. Sibling JSON is a vprofile result list (not generator dict) -> gracefully ignored
            (pathlib.Path(td) / 'no_pad.json').write_text('[{"map": "no_pad"}]', encoding='utf-8')
            res_list, _ = self._run_check(bsp_p)
            self.assertEqual(res_list['_check']['pads_checked'], 0)
            self.assertEqual(res_list['_check']['pad_misses'], [])

            # 3. Explicit map_json with push entry missing from BSP -> flagged as miss
            res_miss, out_miss = self._run_check(
                bsp_p,
                map_json={'pushes': [[list(pad_r), 0, 384, 192, 128, 90]]},
            )
            self.assertEqual(res_miss['_check']['pads_checked'], 1)
            self.assertEqual(len(res_miss['_check']['pad_misses']), 1)
            self.assertIn('no matching trigger_push entity in BSP', out_miss)

    def test_step_tolerance_no_landing_and_cli_map_json(self):
        pad_r = (96, 160, 160, 224)
        # 1. Step-height tolerance (16u <= STEP 18u) passes; > STEP (24u) fails
        spec = [dict(
            mn=(96.0, 160.0, 0.0), mx=(160.0, 224.0, 48.0), center=(128.0, 192.0),
            speed_key=58.0, angles=(-70.0, 0.0), src=16, land=42,
            land_pos=(384.0, 192.0, 144.0), status='landed',
        )]
        misses_step, n_step = vprofile._check_push_pads(spec, [[list(pad_r), 0, 384, 192, 128, 90]])
        self.assertEqual((misses_step, n_step), ([], 1))
        misses_floor, _ = vprofile._check_push_pads(spec, [[list(pad_r), 0, 384, 192, 120, 90]])
        self.assertEqual(len(misses_floor), 1)
        self.assertIn('on another floor', misses_floor[0]['reason'])

        # 2. Straight-up pad (-90 deg) bounces on itself forever (no_landing) -> flagged via CLI --map-json
        with tempfile.TemporaryDirectory() as td:
            bsp_p = pathlib.Path(td) / 'bounce.bsp'
            custom_json = pathlib.Path(td) / 'custom_meta.json'
            _write_push_room_bsp(
                bsp_p,
                spawns=[(64, 64, 24), (448, 192, 152)],
                pushes=[((pad_r[0], pad_r[1], 0), (pad_r[2], pad_r[3], 48), '-90 0 0', 80)],
            )
            custom_json.write_text(json.dumps({'pushes': [[list(pad_r), 0, 384, 192, 128, 90]]}), encoding='utf-8')
            proc = subprocess.run(
                [sys.executable, str(QMAP_DIR / 'vprofile.py'), str(bsp_p), '--check', '--map-json', str(custom_json)],
                capture_output=True, text=True, check=True,
            )
            self.assertIn('PUSH PAD at (128, 192, 0): no landing', proc.stdout)
            self.assertIn('did not land within 6s', proc.stdout)

            # 3. --map-json with multiple .bsp paths fails fast rather than applying one JSON to all maps
            bsp_p2 = pathlib.Path(td) / 'other.bsp'
            bsp_p2.write_bytes(bsp_p.read_bytes())
            proc_multi = subprocess.run(
                [sys.executable, str(QMAP_DIR / 'vprofile.py'), str(bsp_p), str(bsp_p2),
                 '--check', '--map-json', str(custom_json)],
                capture_output=True, text=True,
            )
            self.assertEqual(proc_multi.returncode, 2)
            self.assertIn('--map-json cannot be used with multiple .bsp files', proc_multi.stderr)

    def test_zero_angles_trigger_push_does_not_push_east(self):
        # Vertical lift + horizontal redirect: angles '0 360 0' pushes east onto the ledge,
        # while angles '0 0 0' leaves movedir=(0,0,0) in InitTrigger so the ledge stays unreachable.
        with tempfile.TemporaryDirectory() as td:
            bsp_360 = pathlib.Path(td) / 'redir360.bsp'
            _write_push_room_bsp(
                bsp_360,
                spawns=[(64, 64, 24), (448, 192, 152)],
                pushes=[
                    ((96, 160, 0), (160, 224, 208), '-90 0 0', 50),
                    ((96, 160, 208), (160, 224, 256), '0 360 0', 60),
                ],
            )
            res_360, _ = self._run_check(bsp_360, map_json=False)
            self.assertEqual(res_360['_check']['spawn_pairs_cut'], [])
            self.assertEqual(res_360['_check']['trapped'], [])

            bsp_0 = pathlib.Path(td) / 'redir0.bsp'
            _write_push_room_bsp(
                bsp_0,
                spawns=[(64, 64, 24), (448, 192, 152)],
                pushes=[
                    ((96, 160, 0), (160, 224, 208), '-90 0 0', 50),
                    ((96, 160, 208), (160, 224, 256), '0 0 0', 60),
                ],
            )
            res_0, _ = self._run_check(bsp_0, map_json=False)
            self.assertTrue(
                res_0['_check']['spawn_pairs_cut'] or res_0['_check']['trapped'],
                'angles 0 0 0 must not push east onto ledge',
            )

    def test_vertical_trigger_push_shaft_step_off_q1(self):
        # Standalone vertical trigger_push (angle=-1 / angles='-90 0 0', no redirect) bordering
        # a z=128 east gallery: strong lift passes with 0 cut spawns/traps/items/pad_misses,
        # while weak, ceiling-blocked, sealed-wall, or mismatched-destination lifts still fail.
        bounds = (0, 0, 0, 512, 384, 384)
        ledge = (256, 0, 0, 512, 384, 128)
        pad_box = (192, 160, 0, 256, 224, 48)
        pad_r = [192, 160, 256, 224]
        spawns = [(96, 192, 24), (384, 192, 152)]
        item_ent = {'classname': 'weapon_rocketlauncher', 'origin': '416 192 144'}
        good_json = {'pushes': [[pad_r, 0, 288, 192, 128, 0]]}

        with tempfile.TemporaryDirectory() as td:
            # 1. Strong standalone vertical lift with angle=-1 and angles="-90 0 0"
            for label, dir_kv in (('angle_m1', {'angle': '-1'}), ('angles_m90', {'angles': '-90 0 0'})):
                bsp_ok = pathlib.Path(td) / f'vert_{label}.bsp'
                meta_ok = pathlib.Path(td) / f'vert_{label}.json'
                meta_ok.write_text(json.dumps(good_json), encoding='utf-8')
                push_ent = {'classname': 'trigger_push', 'model': '*1', 'speed': '55', **dir_kv}
                _write_boxes_room_bsp(
                    bsp_ok, bounds=bounds, solid_boxes=[ledge], spawns=spawns,
                    extra_ents=[item_ent, push_ent], submodel_boxes=[pad_box],
                )
                G = vprofile.build_floor_graph(str(bsp_ok))
                self.assertEqual(G['pads'], 1, label)
                self.assertEqual(G['pad_specs'][0]['status'], 'vertical_lift', label)
                res, _ = self._run_check(bsp_ok, map_json=str(meta_ok))
                self.assertEqual(res['_check']['spawn_pairs_cut'], [], label)
                self.assertEqual(res['_check']['trapped'], [], label)
                self.assertEqual(res['_check']['items_unreached'], [], label)
                self.assertEqual(res['_check']['pad_misses'], [], label)

                # Distant or wrong-floor intended destination still flags a pad miss
                misses_far, _ = vprofile._check_push_pads(
                    G['pad_specs'], [[pad_r, 0, 480, 192, 128, 0]], max_z=18.0,
                )
                self.assertEqual(len(misses_far), 1, label)
                self.assertIn('away', misses_far[0]['reason'])
                misses_z, _ = vprofile._check_push_pads(
                    G['pad_specs'], [[pad_r, 0, 288, 192, 256, 0]], max_z=18.0,
                )
                self.assertEqual(len(misses_z), 1, label)
                self.assertIn('on another floor', misses_z[0]['reason'])

            # 2. Weak vertical lift cannot reach z=128
            bsp_weak = pathlib.Path(td) / 'vert_weak.bsp'
            meta_weak = pathlib.Path(td) / 'vert_weak.json'
            meta_weak.write_text(json.dumps(good_json), encoding='utf-8')
            _write_boxes_room_bsp(
                bsp_weak, bounds=bounds, solid_boxes=[ledge], spawns=spawns,
                extra_ents=[item_ent, {'classname': 'trigger_push', 'model': '*1', 'angle': '-1', 'speed': '20'}],
                submodel_boxes=[pad_box],
            )
            res_weak, _ = self._run_check(bsp_weak, map_json=str(meta_weak))
            self.assertTrue(res_weak['_check']['spawn_pairs_cut'])
            self.assertTrue(res_weak['_check']['trapped'])
            self.assertEqual(len(res_weak['_check']['pad_misses']), 1)

            # 3. Ceiling-blocked shaft (soffit at z=160 leaves only 32u above z=128 ledge)
            bsp_ceil = pathlib.Path(td) / 'vert_ceil.bsp'
            meta_ceil = pathlib.Path(td) / 'vert_ceil.json'
            meta_ceil.write_text(json.dumps(good_json), encoding='utf-8')
            _write_boxes_room_bsp(
                bsp_ceil, bounds=bounds,
                solid_boxes=[ledge, (160, 128, 160, 256, 256, 384)],
                spawns=spawns,
                extra_ents=[item_ent, {'classname': 'trigger_push', 'model': '*1', 'angle': '-1', 'speed': '55'}],
                submodel_boxes=[pad_box],
            )
            res_ceil, _ = self._run_check(bsp_ceil, map_json=str(meta_ceil))
            self.assertTrue(res_ceil['_check']['spawn_pairs_cut'])
            self.assertTrue(res_ceil['_check']['trapped'])
            self.assertEqual(len(res_ceil['_check']['pad_misses']), 1)

            # 4. Sealed wall between shaft and ledge blocks step-off even with high apex
            bsp_wall = pathlib.Path(td) / 'vert_wall.bsp'
            meta_wall = pathlib.Path(td) / 'vert_wall.json'
            meta_wall.write_text(json.dumps(good_json), encoding='utf-8')
            _write_boxes_room_bsp(
                bsp_wall, bounds=bounds,
                solid_boxes=[ledge, (256, 0, 128, 272, 384, 384)],
                spawns=spawns,
                extra_ents=[item_ent, {'classname': 'trigger_push', 'model': '*1', 'angle': '-1', 'speed': '55'}],
                submodel_boxes=[pad_box],
            )
            res_wall, _ = self._run_check(bsp_wall, map_json=str(meta_wall))
            self.assertTrue(res_wall['_check']['spawn_pairs_cut'])
            self.assertTrue(res_wall['_check']['trapped'])
            self.assertEqual(len(res_wall['_check']['pad_misses']), 1)

            # 5. Multi-ledge shaft reaches two disconnected ledges (west z=96 and east z=128)
            bsp_multi = pathlib.Path(td) / 'vert_multi.bsp'
            _write_boxes_room_bsp(
                bsp_multi, bounds=bounds,
                solid_boxes=[(0, 0, 0, 192, 384, 96), (256, 0, 0, 512, 384, 128)],
                spawns=[(96, 192, 120), (384, 192, 152)],
                extra_ents=[{'classname': 'trigger_push', 'model': '*1', 'angle': '-1', 'speed': '55'}],
                submodel_boxes=[(192, 160, 0, 256, 224, 48)],
            )
            G_multi = vprofile.build_floor_graph(str(bsp_multi))
            self.assertEqual(len(G_multi['pad_specs'][0]['step_off_nodes']), 2)
            res_multi, _ = self._run_check(bsp_multi, map_json=False)
            self.assertEqual(res_multi['_check']['spawn_pairs_cut'], [])
            self.assertEqual(res_multi['_check']['trapped'], [])

    def test_vertical_trigger_push_pit_rescue_and_spawnflags_q1(self):
        # 128u deep central pit surrounded by z=128 deck (no stairs)
        bounds = (0, 0, 0, 512, 384, 384)
        pit_walls = [
            (0, 0, 0, 192, 384, 128),
            (320, 0, 0, 512, 384, 128),
            (192, 0, 0, 320, 128, 128),
            (192, 256, 0, 320, 384, 128),
        ]
        spawns = [(96, 192, 152), (416, 192, 152)]
        with tempfile.TemporaryDirectory() as td:
            # Without push: pit is a trap
            bsp_trap = pathlib.Path(td) / 'pit_trap.bsp'
            _write_boxes_room_bsp(bsp_trap, bounds=bounds, solid_boxes=pit_walls, spawns=spawns)
            res_trap, _ = self._run_check(bsp_trap, map_json=False)
            self.assertTrue(res_trap['_check']['trapped'])

            # Rescued by both centered and wall-to-wall full-pit vertical trigger_push
            for label, pbox in (
                ('centered', (224, 160, 0, 288, 224, 128)),
                ('full_pit', (192, 128, 0, 320, 256, 128)),
            ):
                bsp_ok = pathlib.Path(td) / f'pit_{label}.bsp'
                _write_boxes_room_bsp(
                    bsp_ok, bounds=bounds, solid_boxes=pit_walls, spawns=spawns,
                    extra_ents=[{'classname': 'trigger_push', 'model': '*1', 'angle': '-1', 'speed': '50'}],
                    submodel_boxes=[pbox],
                )
                res_ok, _ = self._run_check(bsp_ok, map_json=False)
                self.assertEqual(res_ok['_check']['trapped'], [], label)
                self.assertEqual(res_ok['_check']['spawn_pairs_cut'], [], label)

            # NOT_DEATHMATCH (2048) and PUSH_ONCE (1) are ignored in non-SP modes, active in SP mode;
            # companion JSON `pushes` reports the skip reason (not "no matching trigger_push entity in BSP").
            pit_json = {'pushes': [[[224, 160, 288, 224], 0, 160, 192, 128, 90]]}
            for sf_val, exp_tag in ((1, 'PUSH_ONCE'), (2048, 'NOT_DEATHMATCH'), (2049, 'PUSH_ONCE/NOT_DEATHMATCH')):
                bsp_sf = pathlib.Path(td) / f'pit_sf_{sf_val}.bsp'
                _write_boxes_room_bsp(
                    bsp_sf, bounds=bounds, solid_boxes=pit_walls,
                    spawns=spawns,
                    extra_ents=[
                        {'classname': 'info_player_start', 'origin': '256 192 24'},
                        {'classname': 'trigger_push', 'model': '*1', 'angle': '-1', 'speed': '50',
                         'spawnflags': str(sf_val)},
                    ],
                    submodel_boxes=[(224, 160, 0, 288, 224, 128)],
                )
                meta_sf = pathlib.Path(td) / f'pit_sf_{sf_val}.json'
                meta_sf.write_text(json.dumps(pit_json), encoding='utf-8')
                G_arena = vprofile.build_floor_graph(str(bsp_sf))
                self.assertEqual(G_arena['pads'], 0, f'arena sf={sf_val}')
                res_arena, out_arena = self._run_check(bsp_sf, map_json=str(meta_sf))
                self.assertTrue(res_arena['_check']['trapped'], f'arena sf={sf_val}')
                self.assertEqual(res_arena['_check']['pads_checked'], 0, f'arena sf={sf_val}')
                misses_sf = res_arena['_check']['pad_misses']
                self.assertEqual(len(misses_sf), 1, f'arena sf={sf_val}')
                self.assertTrue(misses_sf[0].get('skipped'), f'arena sf={sf_val}')
                self.assertEqual(misses_sf[0]['reason'], f'skipped in non-SP mode ({exp_tag})')
                self.assertNotIn('no matching trigger_push entity in BSP', out_arena)
                self.assertIn(f'note: PUSH PAD at (256, 192, 0): skipped in non-SP mode ({exp_tag})', out_arena)
                self.assertNotIn('every spawn reaches every other', out_arena)

                G_race = vprofile.build_floor_graph(str(bsp_sf), exclusive_tele=True)
                self.assertEqual(G_race['pads'], 0, f'race sf={sf_val}')

                G_sp = vprofile.build_floor_graph(str(bsp_sf), gated_tele=True, allow_spawn_drop=True)
                self.assertEqual(G_sp['pads'], 1, f'sp sf={sf_val}')
                self.assertEqual(G_sp['pad_specs'][0]['status'], 'vertical_lift', f'sp sf={sf_val}')

            # Bonus skipped pad in a fully connected room: prints advisory `note: PUSH PAD ...`,
            # preserves the all-clear line, and omits `push pads on target` when no active pad ran.
            bsp_bonus = pathlib.Path(td) / 'bonus_sf.bsp'
            _write_boxes_room_bsp(
                bsp_bonus, bounds=(0, 0, 0, 512, 384, 384), solid_boxes=[],
                spawns=[(96, 192, 24), (416, 192, 24)],
                extra_ents=[
                    {'classname': 'trigger_push', 'model': '*1', 'angle': '-1', 'speed': '50', 'spawnflags': '1'},
                ],
                submodel_boxes=[(224, 160, 0, 288, 224, 128)],
            )
            meta_bonus = pathlib.Path(td) / 'bonus_sf.json'
            meta_bonus.write_text(json.dumps(pit_json), encoding='utf-8')
            res_bonus, out_bonus = self._run_check(bsp_bonus, map_json=str(meta_bonus))
            self.assertEqual(res_bonus['_check']['spawn_pairs_cut'], [])
            self.assertEqual(res_bonus['_check']['trapped'], [])
            self.assertEqual(res_bonus['_check']['pads_checked'], 0)
            self.assertIn('note: PUSH PAD at (256, 192, 0): skipped in non-SP mode (PUSH_ONCE)', out_bonus)
            self.assertIn('every spawn reaches every other', out_bonus)
            self.assertNotIn('push pads on target', out_bonus)

            # One active vertical lift (on target) + one bonus skipped pad: prints note AND `push pads on target`.
            bsp_mix = pathlib.Path(td) / 'mix_sf.bsp'
            _write_boxes_room_bsp(
                bsp_mix, bounds=bounds, solid_boxes=pit_walls, spawns=spawns,
                extra_ents=[
                    {'classname': 'trigger_push', 'model': '*1', 'angle': '-1', 'speed': '50'},
                    {'classname': 'trigger_push', 'model': '*2', 'angle': '-1', 'speed': '50', 'spawnflags': '2048'},
                ],
                submodel_boxes=[(224, 160, 0, 288, 224, 128), (64, 64, 128, 128, 128, 256)],
            )
            mix_json = {'pushes': [
                [[224, 160, 288, 224], 0, 160, 192, 128, 90],
                [[64, 64, 128, 128], 128, 96, 192, 128, 90],
            ]}
            meta_mix = pathlib.Path(td) / 'mix_sf.json'
            meta_mix.write_text(json.dumps(mix_json), encoding='utf-8')
            res_mix, out_mix = self._run_check(bsp_mix, map_json=str(meta_mix))
            self.assertEqual(res_mix['_check']['trapped'], [])
            self.assertEqual(res_mix['_check']['pads_checked'], 1)
            self.assertIn('note: PUSH PAD at (96, 96, 128): skipped in non-SP mode (NOT_DEATHMATCH)', out_mix)
            self.assertIn('every spawn reaches every other', out_mix)
            self.assertIn('push pads on target', out_mix)

    def test_push_volume_tall_shaft_drop_in_and_chain_validation_q1(self):
        # Tall push_volume shaft (-64..240) between a mid-height drop-in ledge (+64) and an upper
        # ledge (+256): finds both step-offs, validates dest in triggers, reports weak push even
        # when another route exists, and validates a 2-brush chain with dest only on the top brush.
        bounds = (-256, -192, -64, 256, 192, 448)
        west_mid = (-256, -192, -64, -32, 192, 64)
        east_top = (32, -192, -64, 256, 192, 256)
        shaft_box = (-32, -32, -64, 32, 32, 240)
        spawns = [(-144, 0, 88), (144, 0, 280)]
        trig_meta = {'triggers': [{
            'classname': 'trigger_push',
            'rect': [-32, -32, 32, 32],
            'z0': -64,
            'z1': 240,
            'keys': {'angles': '-90 0 0', 'speed': 50},
            'dest': [96, 0, 256],
            'simulate': True,
        }]}

        with tempfile.TemporaryDirectory() as td:
            # 1. Strong -64..240 shaft: reaches both +64 and +256 step-offs, 0 pad_misses
            bsp_ok = pathlib.Path(td) / 'pv_shaft_ok.bsp'
            meta_ok = pathlib.Path(td) / 'pv_shaft_ok.json'
            meta_ok.write_text(json.dumps(trig_meta), encoding='utf-8')
            _write_boxes_room_bsp(
                bsp_ok, bounds=bounds, solid_boxes=[west_mid, east_top], spawns=spawns,
                extra_ents=[{'classname': 'trigger_push', 'model': '*1', 'angles': '-90 0 0', 'speed': '50'}],
                submodel_boxes=[shaft_box],
            )
            G_ok = vprofile.build_floor_graph(str(bsp_ok))
            self.assertEqual(G_ok['pad_specs'][0]['status'], 'vertical_lift')
            step_zs = {round(p[2]) for p in G_ok['pad_specs'][0]['step_off_positions']}
            self.assertTrue({64, 256}.issubset(step_zs), step_zs)
            res_ok, _ = self._run_check(bsp_ok, map_json=str(meta_ok))
            self.assertEqual(res_ok['_check']['spawn_pairs_cut'], [])
            self.assertEqual(res_ok['_check']['trapped'], [])
            self.assertEqual(res_ok['_check']['pad_misses'], [])
            self.assertEqual(res_ok['_check']['pads_checked'], 1)

            # 2. Weak -64..240 shaft (speed=15 -> apex ~254 < 256): reported in pad_misses & cut spawns
            bsp_wk = pathlib.Path(td) / 'pv_shaft_weak.bsp'
            meta_wk = pathlib.Path(td) / 'pv_shaft_weak.json'
            meta_wk.write_text(json.dumps(trig_meta), encoding='utf-8')
            _write_boxes_room_bsp(
                bsp_wk, bounds=bounds, solid_boxes=[west_mid, east_top], spawns=spawns,
                extra_ents=[{'classname': 'trigger_push', 'model': '*1', 'angles': '-90 0 0', 'speed': '15'}],
                submodel_boxes=[shaft_box],
            )
            res_wk, _ = self._run_check(bsp_wk, map_json=str(meta_wk))
            self.assertTrue(res_wk['_check']['spawn_pairs_cut'])
            self.assertEqual(len(res_wk['_check']['pad_misses']), 1)

            # 3. 2-brush chain: lower vertical lift (dest=None) + upper east kick (dest on top brush)
            c_bounds = (-256, -192, 0, 384, 192, 448)
            c_ledge = (160, -192, 0, 384, 192, 128)
            c_spawns = [(-128, 0, 24), (272, 0, 152)]
            c_lower = (-32, -32, 0, 32, 32, 208)
            c_upper = (-32, -32, 208, 32, 32, 256)
            c_meta = {'triggers': [
                {'classname': 'trigger_push', 'rect': [-32, -32, 32, 32], 'z0': 0, 'z1': 208,
                 'keys': {'angles': '-90 0 0', 'speed': 50}},
                {'classname': 'trigger_push', 'rect': [-32, -32, 32, 32], 'z0': 208, 'z1': 256,
                 'keys': {'angles': '0 360 0', 'speed': 50}, 'dest': [224, 0, 128], 'simulate': True},
            ]}
            bsp_ch_ok = pathlib.Path(td) / 'pv_chain_ok.bsp'
            meta_ch_ok = pathlib.Path(td) / 'pv_chain_ok.json'
            meta_ch_ok.write_text(json.dumps(c_meta), encoding='utf-8')
            _write_boxes_room_bsp(
                bsp_ch_ok, bounds=c_bounds, solid_boxes=[c_ledge], spawns=c_spawns,
                extra_ents=[
                    {'classname': 'trigger_push', 'model': '*1', 'angles': '-90 0 0', 'speed': '50'},
                    {'classname': 'trigger_push', 'model': '*2', 'angles': '0 360 0', 'speed': '50'},
                ],
                submodel_boxes=[c_lower, c_upper],
            )
            res_ch_ok, _ = self._run_check(bsp_ch_ok, map_json=str(meta_ch_ok))
            self.assertEqual(res_ch_ok['_check']['spawn_pairs_cut'], [])
            self.assertEqual(res_ch_ok['_check']['pad_misses'], [])
            self.assertEqual(res_ch_ok['_check']['pads_checked'], 1)

            # Weak upper kick in chain -> pad_misses reported on upper brush's dest
            bsp_ch_wk = pathlib.Path(td) / 'pv_chain_wk.bsp'
            meta_ch_wk = pathlib.Path(td) / 'pv_chain_wk.json'
            meta_ch_wk.write_text(json.dumps(c_meta), encoding='utf-8')
            _write_boxes_room_bsp(
                bsp_ch_wk, bounds=c_bounds, solid_boxes=[c_ledge], spawns=c_spawns,
                extra_ents=[
                    {'classname': 'trigger_push', 'model': '*1', 'angles': '-90 0 0', 'speed': '50'},
                    {'classname': 'trigger_push', 'model': '*2', 'angles': '0 360 0', 'speed': '15'},
                ],
                submodel_boxes=[c_lower, c_upper],
            )
            res_ch_wk, _ = self._run_check(bsp_ch_wk, map_json=str(meta_ch_wk))
            self.assertTrue(res_ch_wk['_check']['spawn_pairs_cut'])
            self.assertEqual(len(res_ch_wk['_check']['pad_misses']), 1)

            # Weak lower lift in chain (never reaches upper kick brush) -> pad_misses reported
            bsp_ch_wl = pathlib.Path(td) / 'pv_chain_wl.bsp'
            meta_ch_wl = pathlib.Path(td) / 'pv_chain_wl.json'
            meta_ch_wl.write_text(json.dumps(c_meta), encoding='utf-8')
            _write_boxes_room_bsp(
                bsp_ch_wl, bounds=c_bounds, solid_boxes=[c_ledge], spawns=c_spawns,
                extra_ents=[
                    {'classname': 'trigger_push', 'model': '*1', 'angles': '-90 0 0', 'speed': '15'},
                    {'classname': 'trigger_push', 'model': '*2', 'angles': '0 360 0', 'speed': '50'},
                ],
                submodel_boxes=[(-32, -32, 0, 32, 32, 48), c_upper],
            )
            res_ch_wl, _ = self._run_check(bsp_ch_wl, map_json=str(meta_ch_wl))
            self.assertTrue(res_ch_wl['_check']['spawn_pairs_cut'])
            self.assertEqual(len(res_ch_wl['_check']['pad_misses']), 1)

            # Same weak lower lift with the target ledge flush beside the upper brush: standing on
            # the destination touches the brush, which must not count as the chain delivering the
            # player (both near dest x=80 and deeper on the flush ledge x=128).
            flush_ledge = (32, -192, 0, 384, 192, 192)
            for tag_fl, dest_fl in (('near', [80, 0, 192]), ('far', [128, 0, 192])):
                f_meta = json.loads(json.dumps(c_meta))
                f_meta['triggers'][1]['dest'] = dest_fl
                bsp_fl = pathlib.Path(td) / f'pv_chain_flush_{tag_fl}.bsp'
                meta_fl = pathlib.Path(td) / f'pv_chain_flush_{tag_fl}.json'
                meta_fl.write_text(json.dumps(f_meta), encoding='utf-8')
                _write_boxes_room_bsp(
                    bsp_fl, bounds=c_bounds, solid_boxes=[flush_ledge],
                    spawns=[(-128, 0, 24), (272, 0, 216)],
                    extra_ents=[
                        {'classname': 'trigger_push', 'model': '*1', 'angles': '-90 0 0', 'speed': '15'},
                        {'classname': 'trigger_push', 'model': '*2', 'angles': '0 360 0', 'speed': '50'},
                    ],
                    submodel_boxes=[(-32, -32, 0, 32, 32, 48), c_upper],
                )
                res_fl, _ = self._run_check(bsp_fl, map_json=str(meta_fl))
                self.assertEqual(len(res_fl['_check']['pad_misses']), 1, (tag_fl, res_fl['_check']['pad_misses']))
                self.assertIn('own destination floor', res_fl['_check']['pad_misses'][0]['reason'])

            # Working chain onto the same flush ledge passes via fed_by (lower brush delivers
            # player into an upward-east redirect brush that clears the flush z=192 lip)
            f_ok_meta = {'triggers': [
                {'classname': 'trigger_push', 'rect': [-32, -32, 32, 32], 'z0': 0, 'z1': 224,
                 'keys': {'angles': '-90 0 0', 'speed': 50}},
                {'classname': 'trigger_push', 'rect': [-32, -32, 32, 32], 'z0': 224, 'z1': 272,
                 'keys': {'angles': '-60 360 0', 'speed': 40}, 'dest': [248, 0, 192], 'simulate': True},
            ]}
            bsp_fl_ok = pathlib.Path(td) / 'pv_chain_flush_ok.bsp'
            meta_fl_ok = pathlib.Path(td) / 'pv_chain_flush_ok.json'
            meta_fl_ok.write_text(json.dumps(f_ok_meta), encoding='utf-8')
            _write_boxes_room_bsp(
                bsp_fl_ok, bounds=c_bounds, solid_boxes=[flush_ledge],
                spawns=[(-128, 0, 24), (272, 0, 216)],
                extra_ents=[
                    {'classname': 'trigger_push', 'model': '*1', 'angles': '-90 0 0', 'speed': '50'},
                    {'classname': 'trigger_push', 'model': '*2', 'angles': '-60 360 0', 'speed': '40'},
                ],
                submodel_boxes=[(-32, -32, 0, 32, 32, 224), (-32, -32, 224, 32, 32, 272)],
            )
            res_fl_ok, _ = self._run_check(bsp_fl_ok, map_json=str(meta_fl_ok))
            self.assertEqual(res_fl_ok['_check']['pad_misses'], [])
            self.assertEqual(res_fl_ok['_check']['pads_checked'], 1)

            # Standalone flat-floor push_volume with a short dest (96u from center, within 64u of
            # the pad's +x edge at x=40) has source floor inside/upstream of the brush and must NOT
            # be falsely rejected as dest_only_source.
            flat_meta = {'triggers': [
                {'classname': 'trigger_push', 'rect': [-32, -32, 32, 32], 'z0': 0, 'z1': 48,
                 'keys': {'angles': '-20 360 0', 'speed': 20}, 'dest': [96, 0, 0], 'simulate': True},
            ]}
            bsp_flat = pathlib.Path(td) / 'pv_flat_boost.bsp'
            meta_flat = pathlib.Path(td) / 'pv_flat_boost.json'
            meta_flat.write_text(json.dumps(flat_meta), encoding='utf-8')
            _write_boxes_room_bsp(
                bsp_flat, bounds=c_bounds, solid_boxes=[],
                spawns=[(-128, 0, 24), (256, 0, 24)],
                extra_ents=[{'classname': 'trigger_push', 'model': '*1', 'angles': '-20 360 0', 'speed': '20'}],
                submodel_boxes=[(-32, -32, 0, 32, 32, 48)],
            )
            res_flat, _ = self._run_check(bsp_flat, map_json=str(meta_flat))
            self.assertEqual(res_flat['_check']['pad_misses'], [])
            self.assertEqual(res_flat['_check']['pads_checked'], 1)

            def _pads(tag, solids, brushes, spawns):
                meta = {'triggers': []}
                for (x0, y0, z0, x1, y1, z1), ang, spd, dst, *flags in brushes:
                    tr = {'classname': 'trigger_push', 'rect': [x0, y0, x1, y1], 'z0': z0, 'z1': z1,
                          'keys': {'angles': ang, 'speed': spd}}
                    if dst is not None:
                        tr.update(dest=dst, simulate=True)
                    meta['triggers'].append(tr)
                bsp = pathlib.Path(td) / f'pv_{tag}.bsp'
                mj = pathlib.Path(td) / f'pv_{tag}.json'
                mj.write_text(json.dumps(meta), encoding='utf-8')
                _write_boxes_room_bsp(
                    bsp, bounds=c_bounds, solid_boxes=solids, spawns=spawns,
                    extra_ents=[{'classname': 'trigger_push', 'model': f'*{k + 1}', 'angles': b[1], 'speed': str(b[2]),
                                 'spawnflags': str(b[4] if len(b) > 4 else 0)}
                                for k, b in enumerate(brushes)],
                    submodel_boxes=[b[0] for b in brushes],
                )
                return self._run_check(bsp, map_json=str(mj))[0]['_check']

            # Standalone wall vents (flush 16/24/32u deep) and fans sunk 16u into a wall can only
            # be entered from their front, which is also their destination side. With no active
            # push brush below them, their direct launch counts.
            wall_west = [(-256, -192, 0, 0, 192, 448)]
            vent_spawns = [(60, -150, 24), (340, 150, 24)]
            for tag_v, x0_v, x1_v in (('vent16', 0, 16), ('vent24', 0, 24), ('vent32', 0, 32), ('sunk16', -16, 16)):
                chk_v = _pads(tag_v, wall_west,
                              [((x0_v, -32, 0, x1_v, 32, 64), '-30 360 0', 40, [216, 0, 0])],
                              vent_spawns)
                self.assertEqual((chk_v['pads_checked'], chk_v['pad_misses']), (1, []), tag_v)

            # Three-brush chain: a dead lower lift is a miss even though the middle brush, itself
            # only entered from the destination ledge, feeds the top one (both when the top brush
            # touches the flush ledge at z=224..272 and when the top brush sits higher with
            # no_source_floor at z=256..304 and relies on chained_from); a strong lift passes.
            for tag_hi, mid_z1, top_z0, top_z1, top_ang, dst_hi in (
                ('flush_top', 224, 224, 272, '-60 360 0', [248, 0, 192]),
                ('elev_top', 256, 256, 304, '-45 360 0', [264, 0, 192]),
            ):
                for spd_lo, z_lo, n_miss in ((15, 48, 1), (50, 160, 0)):
                    chk3 = _pads(f'chain3_{tag_hi}_{spd_lo}', [flush_ledge], [
                        ((-32, -32, 0, 32, 32, z_lo), '-90 0 0', spd_lo, None),
                        ((-32, -32, 160, 32, 32, mid_z1), '-90 0 0', 50, None),
                        ((-32, -32, top_z0, 32, 32, top_z1), top_ang, 40, dst_hi),
                    ], [(-128, 0, 24), (272, 0, 216)])
                    self.assertEqual(len(chk3['pad_misses']), n_miss, (tag_hi, spd_lo, chk3['pad_misses']))
                    if n_miss:
                        self.assertIn('own destination floor', chk3['pad_misses'][0]['reason'])

            # A redirect that pushes up and sideways into the ledge slides the player up its face.
            # At speed=25 (vz=176.8 <= 180), QW PM_CatagorizePosition grounds the player once they
            # clear the z=192 lip (coasting to ~72u under floor friction); at speed=26 (vz=183.8 > 180),
            # they unground and arc out to ~152u.
            chk_face_g = _pads('ledge_face_grounded', [flush_ledge], [
                ((-32, -32, 0, 32, 32, 192), '-90 0 0', 60, None),
                ((-32, -32, 192, 32, 32, 240), '-45 360 0', 25, [80, 0, 192]),
            ], [(-128, 0, 24), (272, 0, 216)])
            self.assertEqual((chk_face_g['pads_checked'], chk_face_g['pad_misses']), (1, []))
            self.assertEqual(chk_face_g['spawn_pairs_cut'], [])
            chk_face = _pads('ledge_face', [flush_ledge], [
                ((-32, -32, 0, 32, 32, 192), '-90 0 0', 60, None),
                ((-32, -32, 192, 32, 32, 240), '-45 360 0', 26, [148, 0, 192]),
            ], [(-128, 0, 24), (272, 0, 216)])
            self.assertEqual((chk_face['pads_checked'], chk_face['pad_misses']), (1, []))
            self.assertEqual(chk_face['spawn_pairs_cut'], [])

            # A vent (or jump pad) on the storey below is separated by the floor slab and is not
            # part of the upper vent's chain.
            storey_solids = wall_west + [(-256, -192, 208, 384, 192, 224)]
            storey_spawns = [(60, -150, 24), (340, 150, 24), (60, -150, 248), (340, 150, 248)]
            chk_storey = _pads('storeys', storey_solids, [
                ((0, -32, z_s, 32, 32, z_s + 64), '-30 360 0', 40, [216, 0, z_s]) for z_s in (0, 224)
            ], storey_spawns)
            self.assertEqual((chk_storey['pads_checked'], chk_storey['pad_misses']), (2, []))

            chk_pad_below = _pads('storey_pad_below', storey_solids, [
                ((0, -32, 0, 64, 32, 48), '-45 360 0', 40, [312, 0, 0]),
                ((0, -32, 224, 32, 32, 288), '-30 360 0', 40, [216, 0, 224]),
            ], storey_spawns)
            self.assertEqual((chk_pad_below['pads_checked'], chk_pad_below['pad_misses']), (2, []))

            # A narrow 24u wall-hugging lift chain has its geometric center inside the west wall's
            # hull expansion; shaft_below still detects the lower brush via overlap edge probes.
            north_ledge = (0, 32, 0, 384, 192, 192)
            chk_wall_dead = _pads('wall_lift_dead', wall_west + [north_ledge], [
                ((0, -32, 0, 24, 32, 48), '-90 0 0', 15, None),
                ((0, -32, 192, 24, 32, 240), '-60 90 0', 40, [16, 148, 192]),
            ], [(128, -128, 24), (128, 128, 216)])
            self.assertEqual(len(chk_wall_dead['pad_misses']), 1, chk_wall_dead['pad_misses'])
            self.assertIn('own destination floor', chk_wall_dead['pad_misses'][0]['reason'])

            # A chain whose lift is PUSH_ONCE / NOT_DEATHMATCH is dead outside SP, while an
            # inactive brush on a separated lower storey still does not interfere with an upper vent.
            for sf_lo, n_miss in ((0, 0), (1, 1), (2048, 1)):
                chk_once = _pads(f'chain_once_{sf_lo}', [flush_ledge], [
                    ((-32, -32, 0, 32, 32, 224), '-90 0 0', 50, None, sf_lo),
                    ((-32, -32, 224, 32, 32, 272), '-60 360 0', 40, [248, 0, 192]),
                ], [(-128, 0, 24), (272, 0, 216)])
                self.assertEqual(len(chk_once['pad_misses']), n_miss, (sf_lo, chk_once['pad_misses']))
            chk_storey_once = _pads('storey_once_below', storey_solids, [
                ((0, -32, 0, 32, 32, 64), '-30 360 0', 40, None, 1),
                ((0, -32, 224, 32, 32, 288), '-30 360 0', 40, [216, 0, 224]),
            ], storey_spawns)
            self.assertEqual((chk_storey_once['pads_checked'], chk_storey_once['pad_misses']), (1, []))

            # A push that presses the player onto the floor (level or downward wind tunnel) or a low
            # ceiling still carries them along it.
            for ang_t in ('0 360 0', '10 360 0'):
                chk_t = _pads('floor_tunnel', [], [((-64, -32, 0, 64, 32, 64), ang_t, 40, [112, 0, 0])],
                              [(-200, -100, 24), (300, -100, 24)])
                self.assertEqual((chk_t['pads_checked'], chk_t['pad_misses']), (1, []), ang_t)
            chk_ceil = _pads('low_ceiling', [flush_ledge, (-256, -192, 272, 384, 192, 448)], [
                ((-32, -32, 0, 32, 32, 192), '-90 0 0', 60, None),
                ((-32, -32, 192, 32, 32, 240), '-60 360 0', 40, [144, 0, 192]),
            ], [(-128, 0, 24), (272, 0, 216)])
            self.assertEqual((chk_ceil['pads_checked'], chk_ceil['pad_misses']), (1, []))
            self.assertEqual(chk_ceil['spawn_pairs_cut'], [])

            # An angled redirect also slides the player sideways along the ledge face: too shallow a
            # push slips off the end of the brush and back to the floor, a steeper one makes the ledge;
            # an angled floor wind tunnel brushing a side wall also slides out cleanly.
            for ang_s, dst_s, n_miss in (('-30 30 0', [136, 88, 192], 1), ('-60 30 0', [136, 88, 192], 0)):
                chk_s = _pads('angled_face', [flush_ledge], [
                    ((-32, -32, 0, 32, 32, 160), '-90 0 0', 60, None),
                    ((-32, -32, 160, 32, 32, 208), ang_s, 30, dst_s),
                ], [(-128, 0, 24), (272, 0, 216)])
                self.assertEqual(bool(chk_s['spawn_pairs_cut']), bool(n_miss), (ang_s, chk_s['spawn_pairs_cut']))
                self.assertEqual(len(chk_s['pad_misses']), n_miss, (ang_s, chk_s['pad_misses']))
            north_sidewall = (-256, 32, 0, 384, 192, 448)
            chk_t_wall = _pads('floor_tunnel_wall', [north_sidewall],
                               [((-64, -32, 0, 64, 32, 64), '0 30 0', 40, [112, 16, 0])],
                               [(-200, -100, 24), (300, -100, 24)])
            self.assertEqual((chk_t_wall['pads_checked'], chk_t_wall['pad_misses']), (1, []))

            # A dead lift under a 45-degree redirect onto an axial ledge (either X or Y) is a miss;
            # a strong lift passes.
            north_flush = (-256, 32, 0, 384, 192, 192)
            for tag_l, ledge_l, spawns_l in (
                ('x', flush_ledge, [(-128, 0, 24), (272, 0, 216)]),
                ('y', north_flush, [(0, -128, 24), (160, 128, 216)]),
            ):
                for spd_lo, z_lo, n_miss in ((15, 48, 1), (60, 208, 0)):
                    chk_a = _pads(f'angled_{tag_l}_{spd_lo}', [ledge_l], [
                        ((-32, -32, 0, 32, 32, z_lo), '-90 0 0', spd_lo, None),
                        ((-32, -32, 208, 32, 32, 256), '-45 45 0', 30, [150, 150, 192]),
                    ], spawns_l)
                    self.assertEqual(len(chk_a['pad_misses']), n_miss, (tag_l, spd_lo, chk_a['pad_misses']))


# ------------------------------------------------------------------ blocked stair tests (CDEFG-61)
def _convex_poly_hulls(faces, bbox):
    """Build exact (hull0_planes, hull1_planes) for a convex solid polyhedron defined by outward
    half-spaces `[(nx, ny, nz, d), ...]` (inside iff n.p <= d) and axis-aligned `bbox`.
    Applies Quake's exact player-box Minkowski expansion ([-16,16] x [-16,16] x [-24,32]) plus
    axial bevel planes."""
    h0 = []
    h1 = []
    for nx, ny, nz, d in faces:
        L = math.sqrt(nx * nx + ny * ny + nz * nz)
        ux, uy, uz, ud = nx / L, ny / L, nz / L, d / L
        h0.append((ux, uy, uz, ud))
        pad = 16.0 * abs(ux) + 16.0 * abs(uy) + (24.0 * uz if uz > 0.0 else -32.0 * uz)
        h1.append((ux, uy, uz, ud + pad))
    x0, y0, z0, x1, y1, z1 = bbox
    h1.extend([
        (-1.0, 0.0, 0.0, -(x0 - 16.0)),
        (1.0, 0.0, 0.0, x1 + 16.0),
        (0.0, -1.0, 0.0, -(y0 - 16.0)),
        (0.0, 1.0, 0.0, y1 + 16.0),
        (0.0, 0.0, -1.0, -(z0 - 32.0)),
        (0.0, 0.0, 1.0, z1 + 24.0),
    ])
    return h0, h1


def _wedge_ramp_hulls(x0, y0, x1, y1, z0, z1, *, axis='x', rev=False):
    """Build exact (hull0_planes, hull1_planes) for an axial sloped wedge ramp over
    `[x0, x1] x [y0, y1]` rising from `z0` at its low edge to `z1` at its high edge."""
    faces = [
        (-1.0, 0.0, 0.0, -float(x0)),
        (1.0, 0.0, 0.0, float(x1)),
        (0.0, -1.0, 0.0, -float(y0)),
        (0.0, 1.0, 0.0, float(y1)),
        (0.0, 0.0, -1.0, -float(z0)),
    ]
    dz = float(z1 - z0)
    if axis == 'x':
        dx = float(x1 - x0)
        if not rev:
            # z <= z0 + dz * (x - x0) / dx  <=>  -dz*x + dx*z <= dx*z0 - dz*x0
            faces.append((-dz, 0.0, dx, dx * z0 - dz * x0))
        else:
            # z <= z0 + dz * (x1 - x) / dx  <=>  dz*x + dx*z <= dx*z0 + dz*x1
            faces.append((dz, 0.0, dx, dx * z0 + dz * x1))
    else:
        dy = float(y1 - y0)
        if not rev:
            # z <= z0 + dz * (y - y0) / dy  <=>  -dz*y + dy*z <= dy*z0 - dz*y0
            faces.append((0.0, -dz, dy, dy * z0 - dz * y0))
        else:
            # z <= z0 + dz * (y1 - y) / dy  <=>  dz*y + dy*z <= dy*z0 + dz*y1
            faces.append((0.0, dz, dy, dy * z0 + dz * y1))
    return _convex_poly_hulls(faces, (x0, y0, z0, x1, y1, z1))


def _write_boxes_room_bsp(path, *, bounds, solid_boxes=(), solid_hulls=(), spawns=(),
                          liquid_boxes=(), extra_ents=(), submodel_boxes=()):
    """Write a self-contained BSP29 room `bounds=(bx0,by0,bz0,bx1,by1,bz1)` containing axis-aligned
    `solid_boxes=[(x0,y0,z0,x1,y1,z1), ...]`, optional convex `solid_hulls=[(h0_faces, h1_faces), ...]`,
    and optional `liquid_boxes=[(box, contents), ...]` (contents: -3 water, -4 slime, -5 lava; hull 0 only),
    with exact Minkowski-expanded player hull-1 clipnodes."""
    bx0, by0, bz0, bx1, by1, bz1 = bounds
    hull0_outer = [
        (1, 0, 0, bx0), (-1, 0, 0, -bx1),
        (0, 1, 0, by0), (0, -1, 0, -by1),
        (0, 0, 1, bz0), (0, 0, -1, -bz1),
    ]
    hull1_outer = _expand_inward_planes_hull1(hull0_outer)
    planes = []

    def add_plane(nx, ny, nz, d):
        L = math.sqrt(nx * nx + ny * ny + nz * nz)
        ux, uy, uz, ud = nx / L, ny / L, nz / L, d / L
        ptype = 0 if abs(ux) == 1.0 else (1 if abs(uy) == 1.0 else (2 if abs(uz) == 1.0 else 3))
        idx = len(planes)
        planes.append((float(ux), float(uy), float(uz), float(ud), ptype))
        return idx

    def _box_faces(b):
        x0, y0, z0, x1, y1, z1 = b
        return [
            (-1, 0, 0, -x0), (1, 0, 0, x1),
            (0, -1, 0, -y0), (0, 1, 0, y1),
            (0, 0, -1, -z0), (0, 0, 1, z1),
        ]

    def build_tree(outer_planes, poly_face_lists):
        tree = []
        # Outer room shell: front -> next plane (or first solid), back -> solid (-2)
        first_solid = len(outer_planes) if poly_face_lists else -1
        for i, (nx, ny, nz, d) in enumerate(outer_planes):
            p = add_plane(nx, ny, nz, d)
            front = (i + 1) if i + 1 < len(outer_planes) else first_solid
            tree.append((p, front, -2))
        # Chain of convex regions: outside -> next region (or -1), inside -> next face (or inside_leaf)
        for pi, (faces, inside_leaf) in enumerate(poly_face_lists):
            base = len(tree)
            nxt = (base + len(faces)) if pi + 1 < len(poly_face_lists) else -1
            for fi, (nx, ny, nz, d) in enumerate(faces):
                p = add_plane(nx, ny, nz, d)
                inside_child = (base + fi + 1) if fi + 1 < len(faces) else inside_leaf
                tree.append((p, nxt, inside_child))
        return tree

    h0_polys = (
        [(_box_faces(b), -2) for b in solid_boxes]
        + [(h0, -2) for h0, _ in solid_hulls]
        + [(_box_faces(b), int(c)) for b, c in liquid_boxes]
    )
    h1_polys = [
        (_box_faces((x0 - 16.0, y0 - 16.0, z0 - 32.0, x1 + 16.0, y1 + 16.0, z1 + 24.0)), -2)
        for x0, y0, z0, x1, y1, z1 in solid_boxes
    ] + [(h1, -2) for _, h1 in solid_hulls]
    nodes = build_tree(hull0_outer, h0_polys)
    clipnodes = build_tree(hull1_outer, h1_polys)

    ents = ['{\n"classname" "worldspawn"\n}\n']
    for sx, sy, sz in spawns:
        ents.append(f'{{\n"classname" "info_player_deathmatch"\n"origin" "{sx:g} {sy:g} {sz:g}"\n}}\n')
    for ent in extra_ents:
        lines = ['{'] + [f'"{k}" "{v}"' for k, v in ent.items()] + ['}\n']
        ents.append('\n'.join(lines))

    lump_ents = ''.join(ents).encode('latin1') + b'\x00'
    lump_planes = b''.join(struct.pack('<3ffi', *p) for p in planes)
    lump_miptex = struct.pack('<ii', 1, 8) + b'solid\x00' + b'\x00' * 10
    lump_nodes = b''.join(struct.pack('<ihh3h3hHH', p, f, b, 0, 0, 0, 0, 0, 0, 0, 0) for p, f, b in nodes)
    lump_clipnodes = b''.join(struct.pack('<ihh', p, f, b) for p, f, b in clipnodes)
    lump_leaves = b''.join(
        struct.pack('<ii3h3hHH4B', cont, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        for cont in (-1, -2, -3, -4, -5)
    )
    model_recs = [struct.pack(
        '<3f3f3f4i3i',
        float(bx0), float(by0), float(bz0),
        float(bx1), float(by1), float(bz1),
        0.0, 0.0, 0.0,
        0, 0, 0, 0,
        5, 0, 0,
    )]
    for sb in submodel_boxes:
        sx0, sy0, sz0, sx1, sy1, sz1 = sb
        model_recs.append(struct.pack(
            '<3f3f3f4i3i',
            float(sx0), float(sy0), float(sz0),
            float(sx1), float(sy1), float(sz1),
            0.0, 0.0, 0.0,
            -1, -1, -1, -1,
            0, 0, 0,
        ))
    lump_models = b''.join(model_recs)

    lumps = [b''] * 15
    lumps[0] = lump_ents
    lumps[1] = lump_planes
    lumps[2] = lump_miptex
    lumps[5] = lump_nodes
    lumps[9] = lump_clipnodes
    lumps[10] = lump_leaves
    lumps[14] = lump_models

    header_size = 4 + 15 * 8
    offset = header_size
    directory = []
    body = bytearray()
    for data in lumps:
        directory.append((offset, len(data)))
        body.extend(data)
        pad = (-len(data)) % 4
        if pad:
            body.extend(b'\x00' * pad)
        offset += len(data) + pad

    header = bytearray(struct.pack('<i', 29))
    for off, length in directory:
        header.extend(struct.pack('<ii', off, length))
    pathlib.Path(path).write_bytes(bytes(header) + bytes(body))


class TestCheckBlockedStairs(unittest.TestCase):
    def _stair_under_slab(self, slab_end_x, *, with_detour=False):
        # Reproduce ca_drydock_b1 geometry: lower quay z=-32 under slab bottom z=+48,
        # stair rising +x from x=192..384 (6 steps, run=32, length=192) to upper gallery z=+64.
        ymax = 896 if with_detour else 384
        g = MiniGrid(-128, 768, -128, ymax, bot=-128, top=384)
        # Lower quay under slab (x in [0, slab_end_x]) + open stairwell (x in [slab_end_x, 384])
        g.carve((0, 0, slab_end_x, 256), -32, 48)
        g.carve((slab_end_x, 0, 384, 256), -32, 256)
        # Upper gallery (x in [384, 640], z=64..256) and upper floor over the slab
        g.carve((0, 0, slab_end_x, 256), 64, 256)
        g.carve((384, 0, 640, 256), 64, 256)
        g.stairs(192, 64, 384, 192, 'x', -32, 64, run=32)
        if with_detour:
            # Long second route (> 2 * (192 + 64) = 512u) connecting quay and gallery cleanly
            g.carve((0, 256, 128, 768), -32, 256)
            g.carve((128, 640, 640, 768), -32, 256)
            g.carve((512, 256, 640, 640), 64, 256)
            g.fill((384, 640, 640, 768), -128, 64, None)
            g.stairs(192, 640, 384, 768, 'x', -32, 64, run=32)
        g.spawn(64, 128, -32, 'quay')
        g.spawn(544, 128, 64, 'gallery')
        return g

    def test_slab_flush_with_bottom_step_is_blocked_and_one_step_back_is_clear(self):
        # 1. Slab ends at x=192, flush with the bottom step (x=192..224): zero hull clearance
        #    between slab edge and step-2 riser (x=224). Both connectivity and BLOCKED STAIRS fail.
        g_blocked = self._stair_under_slab(slab_end_x=192)
        buf_b = io.StringIO()
        with contextlib.redirect_stdout(buf_b):
            res_b = check.check_map(g_blocked.to_dict(), quiet=False)
        self.assertTrue(res_b['problems'], 'flush slab must break walk connectivity in check.py')
        self.assertEqual(len(res_b['blocked_stairs']), 1, res_b['blocked_stairs'])
        self.assertIn('BLOCKED STAIRS', buf_b.getvalue())
        self.assertIn('no walk path foot -> top', res_b['blocked_stairs'][0])
        self.assertIn('no walk path top -> foot', res_b['blocked_stairs'][0])

        # 2. Slab ends one step further back (x=160): >32u clear behind step-2 riser -> passes.
        g_clear = self._stair_under_slab(slab_end_x=160)
        buf_c = io.StringIO()
        with contextlib.redirect_stdout(buf_c):
            res_c = check.check_map(g_clear.to_dict(), quiet=False)
        self.assertEqual(res_c['problems'], [], res_c['problems'])
        self.assertEqual(res_c['traps'], [], res_c['traps'])
        self.assertEqual(res_c['blocked_stairs'], [], res_c['blocked_stairs'])
        self.assertIn('stairs: all 1 walkable', buf_c.getvalue())

    def test_dual_route_still_flags_blocked_stair_detour_in_check(self):
        # Mirror ca_drydock_b1: quay & gallery connect via a distant second stair, so spawns reach
        # each other, yet check.py still flags the flush-slab stair as a BLOCKED STAIR detour.
        g = self._stair_under_slab(slab_end_x=192, with_detour=True)
        res = check.check_map(g.to_dict(), quiet=True)
        self.assertEqual(res['problems'], [], res['problems'])
        self.assertEqual(len(res['blocked_stairs']), 1, res['blocked_stairs'])
        self.assertIn('detour', res['blocked_stairs'][0])

        g_ok = self._stair_under_slab(slab_end_x=160, with_detour=True)
        res_ok = check.check_map(g_ok.to_dict(), quiet=True)
        self.assertEqual(res_ok['blocked_stairs'], [], res_ok['blocked_stairs'])


class TestCheckBlockedRamps(unittest.TestCase):
    def _build_vault_ramp_data(self, *, vault_x0):
        """Reproduce fulcrum_b1: an axial ramp (+y, z=-96->0) opening out of a barrel-vaulted
        underpass whose springline drops to z=-32 right at the ramp mouth (y=-416), while a
        distant clear bypass ramp connects the same lower and upper levels so spawns stay linked.
        Setting vault_x0=-320 clips the ramp mouth; pulling it back to vault_x0=-224 clears it."""
        from _helpers import _dump_template_data, _load_template

        layout = f"""
# Lower underpass at z=-96..+32 across x in [-384, 384], y in [-544, -416]
carve((-384, -544, 384, -416), -96, 32, 'underpass', sym=False)
# Clipped main ramp bay (+y, z=-96 -> 0, len=160) at x in [-320, -224], y in [-416, -256]
carve((-320, -416, -224, -256), -96, 160, 'underpass', sym=False)
ramp((-320, -416, -224, -256), 'y', -96, 0, sym=False)
# Upper gallery at z=0..160 connecting west vestibule to east bypass ramp head
carve((-320, -256, 384, -128), 0, 160, 'gallery', sym=False)
# Open bypass ramp (+y, z=-96 -> 0, len=160) on east side x in [224, 320], y in [-416, -256]
carve((224, -416, 320, -256), -96, 160, 'bypass', sym=False)
ramp((224, -416, 320, -256), 'y', -96, 0, sym=False)
# Barrel vault in underpass: springline at z=-32 (64u above -96 floor -> passes stair_feet,
# but blocks the 32x32x56 hull as soon as the player steps onto the slope at y=-416!).
barrel_vault(({vault_x0}, -544, 160, -416), 'y', -32, 32, segs=6, sym=False)
spawn(-352, -480, -96, 0, 'low', sym=False)
spawn(0, -192, 0, 0, 'high', sym=False)
"""
        ns = _load_template('none', layout_src=layout, items_src='', bounds='auto')
        return _dump_template_data(ns)

    def test_barrel_vault_overhang_clips_ramp_mouth_flagged_in_check_and_clears_when_pulled_back(self):
        # 1. Vault extends over the ramp mouth (x0=-320): spawns connect via east bypass ramp and
        #    stair_feet still passes (64u > 56u over flat -96 floor), yet check.py flags BLOCKED RAMPS.
        d_bad = self._build_vault_ramp_data(vault_x0=-320)
        buf_b = io.StringIO()
        with contextlib.redirect_stdout(buf_b):
            res_b = check.check_map(d_bad, quiet=False)
        self.assertEqual(res_b['problems'], [], res_b['problems'])
        self.assertEqual(res_b['traps'], [], res_b['traps'])
        self.assertEqual(res_b['stair_feet'], [], res_b['stair_feet'])
        self.assertEqual(len(res_b['blocked_ramps']), 1, res_b['blocked_ramps'])
        self.assertIn('(-320, -416)..(-224, -256)', res_b['blocked_ramps'][0])
        self.assertIn('detour', res_b['blocked_ramps'][0])
        self.assertIn('BLOCKED RAMPS: 1 of 2', buf_b.getvalue())

        # 2. Pulling the barrel vault back east of the ramp mouth (x0=-224) clears both ramps.
        d_ok = self._build_vault_ramp_data(vault_x0=-224)
        buf_ok = io.StringIO()
        with contextlib.redirect_stdout(buf_ok):
            res_ok = check.check_map(d_ok, quiet=False)
        self.assertEqual(res_ok['problems'], [], res_ok['problems'])
        self.assertEqual(res_ok['traps'], [], res_ok['traps'])
        self.assertEqual(res_ok['blocked_ramps'], [], res_ok['blocked_ramps'])
        self.assertIn('ramps: all 2 walkable', buf_ok.getvalue())

    def test_ramp_missing_end_floor_flagged_in_check(self):
        g = MiniGrid(-256, 256, -192, 192, bot=-128, top=256)
        g.carve((-192, -128, 192, 128), 0, 192)
        g.spawn(-128, 0, 0, 's1')
        d = g.to_dict()
        d['ramps'] = [[(-64, -32, 64, 32), 'x', 1, 0, 64, True]]
        res = check.check_map(d, quiet=True)
        self.assertEqual(len(res['blocked_ramps']), 1, res['blocked_ramps'])
        self.assertIn('no walkable floor at top (z=64)', res['blocked_ramps'][0])

    def test_side_exit_ramps_pass_in_check_and_top_overhang_still_fails(self):
        from _helpers import _dump_template_data, _load_template

        # Side-exit ramp 1 (+y, z=128->160, len=128) whose high edge at y=448 runs into a solid wall
        # (like ca_splitlock) and exits east onto a z=160 ledge; plus side-exit ramp 2
        # (-x, z=128->256, len=256) in a separate bay whose high edge at x=128 faces a z=128 drop
        # (like ca_cascade) and exits north onto a z=256 ledge. Both must pass check.py.
        layout_ok = """
carve((-384, 128, 448, 448), 128, 448, 'lo', sym=False)
carve((-192, 320, 0, 448), 160, 448, 'mid', sym=False)
ramp((-320, 320, -192, 448), 'y', 128, 160, sym=False)
carve((128, 448, 384, 640), 256, 448, 'hi', sym=False)
ramp((128, 288, 384, 448), 'x', 128, 256, rev=True, sym=False)
spawn(-256, 224, 128, 0, 's_lo', sym=False)
spawn(-96, 384, 160, 0, 's_mid', sym=False)
spawn(256, 544, 256, 0, 's_hi', sym=False)
"""
        d_ok = _dump_template_data(_load_template('none', layout_src=layout_ok, items_src='', bounds='auto'))
        res_ok = check.check_map(d_ok, quiet=True)
        self.assertEqual(res_ok['blocked_ramps'], [], res_ok['blocked_ramps'])

        # Side-exit ramp with a 16u-deep low floor-level recess (32u tall) in the wall behind
        # its high edge, or with an unrelated z1 gallery behind a 16u wall, must still pass
        # because neither forms a continuous 32u-deep z1 outer landing.
        for label, extra in (
            ('low_16u_recess', "\ncarve((-288, 448, -224, 464), 160, 192, 'recess', sym=False)\n"),
            ('gallery_behind_16u_wall', "\ncarve((-320, 464, -192, 576), 160, 448, 'gallery', sym=False)\n"),
        ):
            with self.subTest(case=label):
                d_extra = _dump_template_data(_load_template('none', layout_src=layout_ok + extra, items_src='', bounds='auto'))
                res_extra = check.check_map(d_extra, quiet=True)
                self.assertEqual(res_extra['blocked_ramps'], [], res_extra['blocked_ramps'])

        # Negative control: a low ceiling clipping the top 16u row of the side-exit ramp
        # at z = 216 (56u above real crest z1=160, even though the stepped stand-in cell is at
        # z=156 -> 60u > 56u!) must still flag BLOCKED RAMPS because headroom is checked vs z1.
        layout_bad = layout_ok + "\nfill((-320, 432, -192, 448), 216, 448, None, sym=False)\n"
        d_bad = _dump_template_data(_load_template('none', layout_src=layout_bad, items_src='', bounds='auto'))
        res_bad = check.check_map(d_bad, quiet=True)
        self.assertEqual(len(res_bad['blocked_ramps']), 1, res_bad['blocked_ramps'])
        self.assertIn('(-320, 320)..(-192, 448)', res_bad['blocked_ramps'][0])

    def test_low_header_at_top_of_straight_through_ramp_flagged_in_check(self):
        from _helpers import _dump_template_data, _load_template

        # Straight-through ramp (+y, z=-96->0, len=160; top grid cell z=-9) with a bypass ramp
        # so global connectivity stays clean. A low header at z=48 (48u above z1=0, yet 57u > 56u
        # above the z=-9 grid stand-in cell) must be flagged in all top-overhang placements.
        base_layout = """
carve((-384, -544, 384, -416), -96, 160, 'lower', sym=False)
carve((-320, -416, -224, -256), -96, 160, 'lower', sym=False)
ramp((-320, -416, -224, -256), 'y', -96, 0, sym=False)
carve((-320, -256, 384, -128), 0, 160, 'upper', sym=False)
carve((224, -416, 320, -256), -96, 160, 'bypass', sym=False)
ramp((224, -416, 320, -256), 'y', -96, 0, sym=False)
spawn(-352, -480, -96, 0, 'low', sym=False)
spawn(0, -192, 0, 0, 'high', sym=False)
"""
        for label, header_y0, header_y1, expect_blocked in (
            ('clear', None, None, False),
            ('header_outer_16u', -256, -240, True),
            ('header_outer_32u', -256, -224, True),
            ('header_outer_64u', -256, -192, True),
            ('header_inner_16u_and_outer', -272, -224, True),
        ):
            with self.subTest(case=label):
                src = base_layout
                if header_y0 is not None:
                    src += f"\nfill((-320, {header_y0}, -224, {header_y1}), 48, 160, None, sym=False)\n"
                d = _dump_template_data(_load_template('none', layout_src=src, items_src='', bounds='auto'))
                res = check.check_map(d, quiet=True)
                self.assertEqual(res['problems'], [], res['problems'])
                self.assertEqual(res['traps'], [], res['traps'])
                if expect_blocked:
                    self.assertEqual(len(res['blocked_ramps']), 1, res['blocked_ramps'])
                    self.assertIn('(-320, -416)..(-224, -256)', res['blocked_ramps'][0])
                else:
                    self.assertEqual(res['blocked_ramps'], [], res['blocked_ramps'])

    def test_carve_after_ramp_reports_overwritten_standin_not_detour(self):
        from _helpers import _dump_template_data, _load_template

        # Reproduce ca_saddle: a later carve() over the ramp rect wipes its grid 'ramp' stand-in
        # while both ends remain connected via a distant bypass ramp. check.py should diagnose
        # the overwritten stand-in directly instead of reporting a misleading detour.
        layout = """
carve((-256, -320, 192, 320), -64, 128, 'upper', sym=False)
carve((192, -320, 352, -192), -128, 128, 'under', sym=False)
ramp((192, -320, 352, -192), 'x', -128, -64, rev=True, sym=False)
# Overwrite the ramp's grid stand-in with a later carve (like ca_saddle _layout.py:94)
carve((192, -384, 512, 320), -128, 192, 'pit', sym=False)
# Valid bypass ramp far to the north so both ends stay walkable in the graph
ramp((192, 192, 352, 320), 'x', -128, -64, rev=True, sym=False)
spawn(0, 0, -64, 0, 's_hi', sym=False)
spawn(448, 0, -128, 0, 's_lo', sym=False)
"""
        d = _dump_template_data(_load_template('none', layout_src=layout, items_src='', bounds='auto'))
        res = check.check_map(d, quiet=True)
        self.assertEqual(len(res['blocked_ramps']), 1, res['blocked_ramps'])
        msg = res['blocked_ramps'][0]
        self.assertIn('(192, -320)..(352, -192)', msg)
        self.assertIn('ramp stand-in overwritten (carve after ramp?)', msg)
        self.assertNotIn('detour', msg)


@unittest.skipUnless(HAS_NUMBA, 'numba required for vprofile tests')
class TestVprofileBlockedRamps(unittest.TestCase):
    def _build_ramp_bsp(self, path, *, overhang_end_x, with_detour=True):
        # Lower floor z=-96 across x in [0, 192], real sloped axial wedge ramp rising +x over
        # x in [192, 352] (length 160u, rise 96u, slope 0.6 -> z=-96..0) into upper deck z=0 at
        # x >= 352. Low overhang at z=-32 leaves 64u over flat -96 floor (foot stays walkable)
        # but clips the player hull as soon as it steps onto the wedge mouth.
        ymax = 896 if with_detour else 256
        boxes = [(352, 0, -96, 640, 256, 0)]
        hulls = [_wedge_ramp_hulls(192, 0, 352, 256, -96, 0, axis='x', rev=False)]
        if overhang_end_x > 0:
            boxes.append((0, 0, -32, overhang_end_x, 256, 160))
        ramps_meta = [[[192, 0, 352, 256], 'x', 1, -96, 0, True]]
        if with_detour:
            # Divider wall between main ramp bay (y<=256) and distant open bypass ramp (y in [704, 896])
            boxes.append((128, 256, -96, 512, 704, 160))
            boxes.append((512, 256, -96, 640, 896, 0))
            boxes.append((352, 704, -96, 512, 896, 0))
            hulls.append(_wedge_ramp_hulls(192, 704, 352, 896, -96, 0, axis='x', rev=False))
            ramps_meta.append([[192, 704, 352, 896], 'x', 1, -96, 0, True])
        _write_boxes_room_bsp(
            path,
            bounds=(0, 0, -96, 640, ymax, 160),
            solid_boxes=boxes,
            solid_hulls=hulls,
            spawns=[(64, 128, -72), (544, 128, 24)],
        )
        return ramps_meta

    def _run_check(self, bsp_path, map_json=None):
        res = vprofile.profile(str(bsp_path), map_json=map_json, check_only=True)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            vprofile.check_report(res)
        return res, buf.getvalue()

    def test_dual_route_overhang_flags_blocked_ramp_and_clears_when_pulled_back(self):
        with tempfile.TemporaryDirectory() as td:
            # 1. Overhang flush at ramp mouth (x <= 192, z = -32): spawns stay connected via
            #    the east/north bypass ramp (0 traps, 0 cut spawns), yet _check_ramps flags detour.
            bsp_bad = pathlib.Path(td) / 'ramp_blocked.bsp'
            ramps_bad = self._build_ramp_bsp(bsp_bad, overhang_end_x=192, with_detour=True)
            res_bad, out_bad = self._run_check(bsp_bad, map_json={'ramps': ramps_bad})
            self.assertEqual(res_bad['_check']['spawn_pairs_cut'], [])
            self.assertEqual(res_bad['_check']['trapped'], [])
            self.assertEqual(res_bad['_check']['ramps_checked'], 2)
            blocked = res_bad['_check']['blocked_ramps']
            self.assertEqual(len(blocked), 1, blocked)
            self.assertEqual(blocked[0]['rect'], (192.0, 0.0, 352.0, 256.0))
            self.assertIsNotNone(blocked[0]['up_dist'])
            self.assertGreater(blocked[0]['up_dist'], blocked[0]['max_dist'])
            self.assertIsNotNone(blocked[0]['down_dist'])
            self.assertGreater(blocked[0]['down_dist'], blocked[0]['max_dist'])
            self.assertIn('BLOCKED RAMPS (1):', out_bad)
            self.assertIn('detour', out_bad)
            self.assertNotIn('ramps walkable', out_bad)

            # 2. Pulling overhang back clear of hull-1 mouth (x <= 144) makes both ramps pass.
            bsp_ok = pathlib.Path(td) / 'ramp_clear.bsp'
            ramps_ok = self._build_ramp_bsp(bsp_ok, overhang_end_x=144, with_detour=True)
            res_ok, out_ok = self._run_check(bsp_ok, map_json={'ramps': ramps_ok})
            self.assertEqual(res_ok['_check']['ramps_checked'], 2)
            self.assertEqual(res_ok['_check']['blocked_ramps'], [], res_ok['_check']['blocked_ramps'])
            self.assertIn('ramps walkable', out_ok)

    def test_no_json_ramps_and_missing_end_cli(self):
        with tempfile.TemporaryDirectory() as td:
            bsp_p = pathlib.Path(td) / 'ramp_clear.bsp'
            self._build_ramp_bsp(bsp_p, overhang_end_x=144, with_detour=False)
            res_none, out_none = self._run_check(bsp_p)
            self.assertEqual(res_none['_check']['ramps_checked'], 0)
            self.assertEqual(res_none['_check']['blocked_ramps'], [])
            self.assertNotIn('ramps walkable', out_none)

            bad_json = pathlib.Path(td) / 'bad_ramp.json'
            bad_json.write_text(
                json.dumps({'ramps': [[[192, 0, 352, 256], 'x', 1, -96, 96, True]]}),
                encoding='utf-8',
            )
            proc = subprocess.run(
                [sys.executable, str(QMAP_DIR / 'vprofile.py'), str(bsp_p), '--check', '--map-json', str(bad_json)],
                capture_output=True, text=True, check=True,
            )
            self.assertIn('BLOCKED RAMPS (1):', proc.stdout)
            self.assertIn('no walkable floor at top', proc.stdout)

    def test_side_exit_sloped_wedge_ramp_passes_in_vprofile(self):
        # Side-exit sloped wedge ramp (+x, x in [128, 256], y in [0, 128], z=0->64):
        # high edge at x=256 runs straight into the solid east wall (no outer head landing),
        # and the player exits north (+y) onto a z=64 ledge at x in [128, 256], y in [128, 256].
        # Directly exercises the "top 32u inside the ramp" head-node collection on a real wedge.
        with tempfile.TemporaryDirectory() as td:
            bsp_p = pathlib.Path(td) / 'side_exit_wedge.bsp'
            wedge = _wedge_ramp_hulls(128, 0, 256, 128, 0, 64, axis='x', rev=False)
            _write_boxes_room_bsp(
                bsp_p,
                bounds=(0, 0, 0, 256, 256, 224),
                solid_boxes=[(128, 128, 0, 256, 256, 64)],
                solid_hulls=[wedge],
                spawns=[(64, 64, 24), (192, 192, 88)],
            )
            ramps_meta = [[[128, 0, 256, 128], 'x', 1, 0, 64, True]]
            # Confirm no outer head landing exists past x=256 so the test strictly relies on
            # the "top 32u inside the ramp" head-node lookup.
            G = vprofile.build_floor_graph(str(bsp_p))
            outer_head = [
                n for n, (i, j, _) in enumerate(G['nodes'])
                if G['cxy'](i, j)[0] > 256.0 and 0.0 <= G['cxy'](i, j)[1] <= 128.0
            ]
            self.assertEqual(outer_head, [])
            res, out = self._run_check(bsp_p, map_json={'ramps': ramps_meta})
            self.assertEqual(res['_check']['ramps_checked'], 1)
            self.assertEqual(res['_check']['blocked_ramps'], [], res['_check']['blocked_ramps'])
            self.assertIn('ramps walkable', out)

    def test_side_entered_steep_wedge_exercises_foot_fallback_in_vprofile(self):
        # Steep 45-degree sloped wedge ramp (+x, x in [32, 160], y in [0, 128], z=0->128) with
        # its 32u foot landing strip (x in [0, 32]) flush against the solid west wall at x=0
        # (entered sideways from y >= 128). In hull 1, the west wall expands to x=16, so the only
        # valid centers in foot_rect sit at x=24 where the 32x32 hull overlaps the 45-deg wedge
        # mouth by 8u (z = 8.0 > z0 + 4.0), exercising the z0..z0+STEP foot fallback.
        with tempfile.TemporaryDirectory() as td:
            bsp_p = pathlib.Path(td) / 'steep_side_foot.bsp'
            wedge = _wedge_ramp_hulls(32, 0, 160, 128, 0, 128, axis='x', rev=False)
            _write_boxes_room_bsp(
                bsp_p,
                bounds=(0, 0, 0, 320, 256, 288),
                solid_boxes=[(160, 0, 0, 320, 256, 128)],
                solid_hulls=[wedge],
                spawns=[(64, 192, 24), (240, 64, 152)],
            )
            G = vprofile.build_floor_graph(str(bsp_p))
            foot_strict = []
            foot_fallback = []
            for n, (i, j, _) in enumerate(G['nodes']):
                cx, cy = G['cxy'](i, j)
                if 0.0 <= cx <= 32.0 and 0.0 <= cy <= 128.0:
                    fz = float(G['F'][n])
                    if -4.0 <= fz <= 4.0:
                        foot_strict.append(fz)
                    elif 4.0 < fz <= 18.0:
                        foot_fallback.append(fz)
            self.assertEqual(foot_strict, [], f'expected strict z0+-4 foot to be empty, got {foot_strict}')
            self.assertTrue(foot_fallback, 'expected hull-overlap nodes in (z0+4, z0+STEP] inside foot_rect')

            ramps_meta = [[[32, 0, 160, 128], 'x', 1, 0, 128, True]]
            res, out = self._run_check(bsp_p, map_json={'ramps': ramps_meta})
            self.assertEqual(res['_check']['ramps_checked'], 1)
            self.assertEqual(res['_check']['blocked_ramps'], [], res['_check']['blocked_ramps'])
            self.assertIn('ramps walkable', out)


@unittest.skipUnless(HAS_NUMBA, 'numba required for vprofile tests')
class TestVprofileBlockedStairs(unittest.TestCase):
    def _build_stair_bsp(self, path, *, slab_end_x, with_detour=False):
        # Lower floor z=-32 across x in [0, 192], 6-step stair rising +x from x=192..384 (run=32)
        # to upper floor z=+64 at x in [384, 640], overhead slab z=[48, 64] across x in [0, slab_end_x].
        ymax = 896 if with_detour else 256
        boxes = []
        # Main stair steps (y in [0, 256] when single-route; y in [0, 256] beside a walled bypass when dual-route)
        for k in range(6):
            h = -32 + 16 * (k + 1)
            boxes.append((192 + 32 * k, 0, -32, 192 + 32 * (k + 1), 256, h))
        # Upper gallery solid under z=64 for x >= 384 (main room)
        boxes.append((384, 0, -32, 640, 256, 64))
        # Overhead slab z=48..64 over x in [0, slab_end_x], y in [0, 256]
        if slab_end_x > 0:
            boxes.append((0, 0, 48, slab_end_x, 256, 64))
        stairs_meta = [[[192, 0, 384, 256], 'x', -32, 64, False, 32]]
        if with_detour:
            # Divider wall between main room (y<=256) and distant bypass stair (y in [704, 896])
            # leaving openings at x in [0, 128] (quay side) and x in [512, 640] (gallery side).
            boxes.append((128, 256, -32, 512, 704, 256))
            # Elevated connector on the gallery side (x in [512, 640], y in [256, 896]) at z=64
            boxes.append((512, 256, -32, 640, 896, 64))
            boxes.append((384, 704, -32, 512, 896, 64))
            # Open bypass stair along +x in x=192..384, y=704..896 (no overhead slab -> walkable)
            for k in range(6):
                h = -32 + 16 * (k + 1)
                boxes.append((192 + 32 * k, 704, -32, 192 + 32 * (k + 1), 896, h))
            stairs_meta.append([[192, 704, 384, 896], 'x', -32, 64, False, 32])
        _write_boxes_room_bsp(
            path,
            bounds=(0, 0, -32, 640, ymax, 256),
            solid_boxes=boxes,
            spawns=[(64, 128, -8), (544, 128, 88)],
        )
        return stairs_meta

    def _run_check(self, bsp_path, map_json=None):
        res = vprofile.profile(str(bsp_path), map_json=map_json)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            vprofile.check_report(res)
        return res, buf.getvalue()

    def test_slab_flush_with_bottom_step_flagged_and_one_step_back_passes(self):
        with tempfile.TemporaryDirectory() as td:
            # 1. Flush slab (x <= 192): step 1 -> step 2 has zero hull clearance -> BLOCKED STAIRS
            bsp_bad = pathlib.Path(td) / 'stair_blocked.bsp'
            stairs_bad = self._build_stair_bsp(bsp_bad, slab_end_x=192)
            (pathlib.Path(td) / 'stair_blocked.json').write_text(
                json.dumps({'stairs': stairs_bad}), encoding='utf-8'
            )
            res_bad, out_bad = self._run_check(bsp_bad)
            self.assertEqual(res_bad['_check']['stairs_checked'], 1)
            blocked = res_bad['_check']['blocked_stairs']
            self.assertEqual(len(blocked), 1, blocked)
            self.assertIsNone(blocked[0]['up_dist'])
            self.assertIsNone(blocked[0]['down_dist'])
            self.assertIn('BLOCKED STAIRS', out_bad)
            self.assertNotIn('stairs walkable', out_bad)

            # 2. Slab one step further back (x <= 160): player hull clears slab before step-2 riser
            bsp_ok = pathlib.Path(td) / 'stair_clear.bsp'
            stairs_ok = self._build_stair_bsp(bsp_ok, slab_end_x=160)
            (pathlib.Path(td) / 'stair_clear.json').write_text(
                json.dumps({'stairs': stairs_ok}), encoding='utf-8'
            )
            res_ok, out_ok = self._run_check(bsp_ok)
            self.assertEqual(res_ok['_check']['stairs_checked'], 1)
            self.assertEqual(res_ok['_check']['blocked_stairs'], [], res_ok['_check']['blocked_stairs'])
            self.assertEqual(res_ok['_check']['spawn_pairs_cut'], [])
            self.assertIn('stairs walkable', out_ok)

    def test_dual_route_detour_flags_only_blocked_stair_even_when_spawns_connect(self):
        # Exact ca_drydock_b1 failure mode: spawns connect via the open bypass stair so
        # spawn_pairs_cut and traps are empty, while the flush-slab stair forces a >512u detour.
        with tempfile.TemporaryDirectory() as td:
            bsp_p = pathlib.Path(td) / 'drydock_repro.bsp'
            stairs_meta = self._build_stair_bsp(bsp_p, slab_end_x=192, with_detour=True)
            res, out = self._run_check(bsp_p, map_json={'stairs': stairs_meta})
            self.assertEqual(res['_check']['spawn_pairs_cut'], [])
            self.assertEqual(res['_check']['trapped'], [])
            self.assertEqual(res['_check']['stairs_checked'], 2)
            blocked = res['_check']['blocked_stairs']
            self.assertEqual(len(blocked), 1, blocked)
            self.assertEqual(blocked[0]['rect'], (192.0, 0.0, 384.0, 256.0))
            self.assertIsNotNone(blocked[0]['up_dist'])
            self.assertGreater(blocked[0]['up_dist'], blocked[0]['max_dist'])
            self.assertIn('BLOCKED STAIRS (1):', out)
            self.assertIn('detour', out)

            # Moving slab back one step makes both stairs pass cleanly
            bsp_ok = pathlib.Path(td) / 'drydock_fixed.bsp'
            stairs_ok = self._build_stair_bsp(bsp_ok, slab_end_x=160, with_detour=True)
            res_ok, out_ok = self._run_check(bsp_ok, map_json={'stairs': stairs_ok})
            self.assertEqual(res_ok['_check']['stairs_checked'], 2)
            self.assertEqual(res_ok['_check']['blocked_stairs'], [], res_ok['_check']['blocked_stairs'])
            self.assertIn('stairs walkable', out_ok)

    def test_no_json_stairs_has_no_false_positives_and_missing_end_flagged(self):
        with tempfile.TemporaryDirectory() as td:
            bsp_p = pathlib.Path(td) / 'stair_clear.bsp'
            self._build_stair_bsp(bsp_p, slab_end_x=160)
            # 1. No companion JSON -> 0 stairs checked, no suffix, no false positives
            res_none, out_none = self._run_check(bsp_p)
            self.assertEqual(res_none['_check']['stairs_checked'], 0)
            self.assertEqual(res_none['_check']['blocked_stairs'], [])
            self.assertNotIn('stairs walkable', out_none)

            # 2. Bogus stair entry pointing into solid wall (wrong z) -> flagged via CLI --map-json
            bad_json = pathlib.Path(td) / 'bad_stair.json'
            bad_json.write_text(json.dumps({'stairs': [[[192, 0, 384, 256], 'x', -32, 128, False, 32]]}), encoding='utf-8')
            proc = subprocess.run(
                [sys.executable, str(QMAP_DIR / 'vprofile.py'), str(bsp_p), '--check', '--map-json', str(bad_json)],
                capture_output=True, text=True, check=True,
            )
            self.assertIn('BLOCKED STAIRS (1):', proc.stdout)
            self.assertIn('no walkable floor at top step', proc.stdout)

    def test_side_entered_stair_with_32_deep_foot_against_wall_passes_and_flush_slab_still_blocks(self):
        # Reproduce ca_drydock_b2 dock/pond flights: stair rising +x from x=192..384 (y=128..256)
        # with a solid wall at x <= 160 leaving an exactly 32-deep foot strip (x=160..192) entered
        # from the open lower floor to the south (y=0..128, x=160..384 at z=-32). No player hull
        # center rests at z=-32 inside the 32-deep foot strip, so _check_stairs falls back to step 1
        # (z=-16) and passes when clear while still catching a flush slab over step 1.
        def build_side_entered(path, *, with_flush_slab=False):
            boxes = [
                # Solid wall bounding the 32-deep foot strip at x <= 160
                (0, 0, -32, 160, 256, 256),
                # Upper gallery solid under z=64 for x >= 384
                (384, 0, -32, 640, 256, 64),
            ]
            for k in range(6):
                h = -32 + 16 * (k + 1)
                boxes.append((192 + 32 * k, 128, -32, 192 + 32 * (k + 1), 256, h))
            if with_flush_slab:
                # Slab z=48..64 ending flush with bottom step at x=192
                boxes.append((160, 128, 48, 192, 256, 64))
            _write_boxes_room_bsp(
                path,
                bounds=(0, 0, -32, 640, 256, 256),
                solid_boxes=boxes,
                spawns=[(256, 64, -8), (544, 192, 88)],
            )
            return [[[192, 128, 384, 256], 'x', -32, 64, False, 32]]

        with tempfile.TemporaryDirectory() as td:
            bsp_ok = pathlib.Path(td) / 'side_ok.bsp'
            stairs_ok = build_side_entered(bsp_ok, with_flush_slab=False)
            res_ok, out_ok = self._run_check(bsp_ok, map_json={'stairs': stairs_ok})
            self.assertEqual(res_ok['_check']['stairs_checked'], 1)
            self.assertEqual(res_ok['_check']['blocked_stairs'], [], res_ok['_check']['blocked_stairs'])
            self.assertEqual(res_ok['_check']['spawn_pairs_cut'], [])
            self.assertIn('stairs walkable', out_ok)

            # With a flush slab at x=160..192, step 1 -> step 2 is still blocked even via step-1 fallback
            bsp_bad = pathlib.Path(td) / 'side_blocked.bsp'
            stairs_bad = build_side_entered(bsp_bad, with_flush_slab=True)
            res_bad, out_bad = self._run_check(bsp_bad, map_json={'stairs': stairs_bad})
            self.assertEqual(res_bad['_check']['stairs_checked'], 1)
            self.assertEqual(len(res_bad['_check']['blocked_stairs']), 1, res_bad['_check']['blocked_stairs'])
            self.assertIn('BLOCKED STAIRS (1):', out_bad)
            self.assertIn('no walk path foot -> top', out_bad)


@unittest.skipUnless(HAS_NUMBA, 'numba required for vprofile tests')
class TestVprofileDiagRamps(unittest.TestCase):
    def _build_ramp_bsp(
        self,
        path,
        *,
        head_gap=0,
        foot_gap=0,
        partial_head_only=False,
        block_head=False,
    ):
        # Room bounds x=[0, 768], y=[0, 320], z=[0, 320].
        # Lower deck at z=40 (jumpable back from the z=0 pit since 40 <= JUMP=44, so no traps)
        # for x in [0, 192 - foot_gap], stepped ramp from x=192..320 (4 steps of 16u up from z=40
        # to z=104 across y in [96, 224], width=128), and upper deck at z=104 for
        # x in [320 + head_gap, 768]. Keeping head_gap=40/64 < 128u ensures vprofile's running-jump
        # 'gap' edges still connect the spawns (exact CDEFG-64 masking scenario).
        boxes = []
        if 192 - foot_gap > 0:
            boxes.append((0, 0, 0, 192 - foot_gap, 320, 40))
        for k in range(4):
            h = 40 + 16 * (k + 1)
            boxes.append((192 + 32 * k, 96, 0, 192 + 32 * (k + 1), 224, h))
        if partial_head_only:
            # Deck covers only one edge (y in [0, 128]) at x >= 320 while the rest of the ramp's
            # top edge (y in [128, 224]) drops straight into the z=0 pit — mirrors ca_splitlock_b1
            # where a single touching corner still yields a short walk-only path!
            boxes.append((320, 0, 0, 768, 128, 104))
        else:
            boxes.append((320 + head_gap, 0, 0, 768, 320, 104))
        if block_head:
            boxes.append((320, 96, 104, 352, 224, 256))
        _write_boxes_room_bsp(
            path,
            bounds=(0, 0, 0, 768, 320, 320),
            solid_boxes=boxes,
            spawns=[(64, 160, 64), (640, 64, 128)],
        )
        return [192, 160, 320, 160, 128, 40, 104, 0, None]

    def _run_check(self, bsp_path, map_json=None):
        res = vprofile.profile(str(bsp_path), map_json=map_json)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            vprofile.check_report(res)
        return res, buf.getvalue()

    def test_head_gap_under_128u_caught_despite_gap_jump_edges_and_flush_passes(self):
        with tempfile.TemporaryDirectory() as td:
            # 1a. 40u head gap (< 128u running-jump limit): deck overhang node sits in [L+16, L+40]
            #     and spawns connect via 'gap' edges, yet _check_diag_ramps flags BOTH hull-0 gap
            #     and missing walk-only path foot <-> head.
            bsp_gap40 = pathlib.Path(td) / 'ramp_gap40.bsp'
            dr40 = self._build_ramp_bsp(bsp_gap40, head_gap=40)
            res_gap40, out_gap40 = self._run_check(bsp_gap40, map_json={'diag_ramps': [dr40 + [False]]})
            self.assertEqual(res_gap40['_check']['spawn_pairs_cut'], [])
            self.assertEqual(res_gap40['_check']['diag_ramps_checked'], 1)
            issues40 = res_gap40['_check']['diag_ramp_issues']
            self.assertEqual(len(issues40), 1, issues40)
            self.assertIn('head unsupported/gap', issues40[0]['reason'])
            self.assertIn('no walk path', issues40[0]['reason'])
            self.assertIn('DIAG RAMPS (1):', out_gap40)
            self.assertNotIn('diag ramps continuous', out_gap40)

            # 1b. 64u head gap (< 128u running-jump limit): spawns still connect via 'gap' edges,
            #     yet no walkable floor exists in [L+16, L+40].
            bsp_gap = pathlib.Path(td) / 'ramp_gap.bsp'
            dr = self._build_ramp_bsp(bsp_gap, head_gap=64)
            res_gap, out_gap = self._run_check(bsp_gap, map_json={'diag_ramps': [dr + [False]]})
            self.assertEqual(res_gap['_check']['spawn_pairs_cut'], [])
            self.assertEqual(res_gap['_check']['diag_ramps_checked'], 1)
            issues = res_gap['_check']['diag_ramp_issues']
            self.assertEqual(len(issues), 1, issues)
            self.assertIn('head unsupported/gap', issues[0]['reason'])
            self.assertIn('no walkable floor at head', issues[0]['reason'])
            self.assertIn('DIAG RAMPS (1):', out_gap)
            self.assertNotIn('diag ramps continuous', out_gap)

            # 2. Opting in with gap_ok=True clears the intentional jump-gap
            res_opt, out_opt = self._run_check(bsp_gap, map_json={'diag_ramps': [dr + [True]]})
            self.assertEqual(res_opt['_check']['diag_ramps_checked'], 1)
            self.assertEqual(res_opt['_check']['diag_ramp_issues'], [], res_opt['_check']['diag_ramp_issues'])
            self.assertIn('diag ramps continuous', out_opt)

            # 3. Flush deck (head_gap=0): passes cleanly and prints 'diag ramps continuous'
            bsp_ok = pathlib.Path(td) / 'ramp_flush.bsp'
            dr_ok = self._build_ramp_bsp(bsp_ok, head_gap=0)
            res_ok, out_ok = self._run_check(bsp_ok, map_json={'diag_ramps': [dr_ok + [False]]})
            self.assertEqual(res_ok['_check']['diag_ramps_checked'], 1)
            self.assertEqual(res_ok['_check']['diag_ramp_issues'], [], res_ok['_check']['diag_ramp_issues'])
            self.assertIn('diag ramps continuous', out_ok)

            # 4. No companion JSON -> 0 checked, no issues, no suffix
            res_none, out_none = self._run_check(bsp_ok)
            self.assertEqual(res_none['_check']['diag_ramps_checked'], 0)
            self.assertEqual(res_none['_check']['diag_ramp_issues'], [])
            self.assertNotIn('diag ramps continuous', out_none)

    def test_partial_edge_drop_foot_gap_and_solid_block_with_gap_ok(self):
        with tempfile.TemporaryDirectory() as td:
            # 1. Partial head support (corner touches deck so walk-only path exists, rest drops off)
            bsp_part = pathlib.Path(td) / 'ramp_partial.bsp'
            dr_part = self._build_ramp_bsp(bsp_part, partial_head_only=True)
            res_part, out_part = self._run_check(bsp_part, map_json={'diag_ramps': [dr_part + [False]]})
            issues_p = res_part['_check']['diag_ramp_issues']
            self.assertEqual(len(issues_p), 1, issues_p)
            self.assertIn('head unsupported/gap', issues_p[0]['reason'])
            self.assertIn('DIAG RAMPS (1):', out_part)

            # 2. Foot gap (64u drop before bottom edge) is flagged
            bsp_fg = pathlib.Path(td) / 'ramp_foot_gap.bsp'
            dr_fg = self._build_ramp_bsp(bsp_fg, foot_gap=64)
            res_fg, _ = self._run_check(bsp_fg, map_json={'diag_ramps': [dr_fg + [False]]})
            issues_fg = res_fg['_check']['diag_ramp_issues']
            self.assertEqual(len(issues_fg), 1, issues_fg)
            self.assertIn('foot unsupported/gap', issues_fg[0]['reason'])

            # 3. Solid wall blocking the head STILL fails even when gap_ok=True
            bsp_blk = pathlib.Path(td) / 'ramp_blocked.bsp'
            dr_blk = self._build_ramp_bsp(bsp_blk, block_head=True)
            res_blk, _ = self._run_check(bsp_blk, map_json={'diag_ramps': [dr_blk + [True]]})
            issues_blk = res_blk['_check']['diag_ramp_issues']
            self.assertEqual(len(issues_blk), 1, issues_blk)
            self.assertIn('head blocked', issues_blk[0]['reason'])

    def test_apron_outer_legs_catch_deck_48_out_gap_and_pass_when_flush(self):
        # Self-contained oblique Sky-Bridge BSP matching the PR #27 fixture:
        # diag_ramp(-96, 96, 256, -256, 112, 160, 192, thick=16, apron='head')
        # Apron corner is (295.6, -295.6). Moving both decks 48u out from 288 to 336 leaves a
        # 40.4u slit between the apron's outer legs and the decks (< 128u so running-jump 'gap'
        # edges still connect spawns). vprofile must flag BOTH hull-0 apron-leg gaps and missing
        # walk-only paths when decks=336, and pass cleanly when decks=288 (or on a single flush leg).
        def build_skybridge_bsp(path, *, deck_x=288.0, deck_y=-288.0):
            ax0, ay0, ax1, ay1, w, z0, z1, thick = -96.0, 96.0, 256.0, -256.0, 112.0, 160.0, 192.0, 16.0
            dx, dy = ax1 - ax0, ay1 - ay0
            run = math.hypot(dx, dy)
            rise = z1 - z0
            fx, fy = dx / run, dy / run
            lx, ly = -fy, fx
            hw = w / 2.0
            # Exact oblique ramp brush (6 faces)
            tn = (-rise * fx, -rise * fy, run)
            ramp_faces = [
                (tn[0], tn[1], tn[2], tn[0] * ax0 + tn[1] * ay0 + tn[2] * z0),
                (-tn[0], -tn[1], -tn[2], -(tn[0] * ax0 + tn[1] * ay0 + tn[2] * (z0 - thick))),
                (fx, fy, 0.0, fx * ax1 + fy * ay1),
                (-fx, -fy, 0.0, -fx * ax0 - fy * ay0),
                (lx, ly, 0.0, lx * (ax0 + lx * hw) + ly * (ay0 + ly * hw)),
                (-lx, -ly, 0.0, -lx * (ax0 - lx * hw) - ly * (ay0 - ly * hw)),
            ]
            r_pts = [
                (ax0 - lx * hw, ay0 - ly * hw), (ax0 + lx * hw, ay0 + ly * hw),
                (ax1 - lx * hw, ay1 - ly * hw), (ax1 + lx * hw, ay1 + ly * hw),
            ]
            ramp_bbox = (
                min(p[0] for p in r_pts), min(p[1] for p in r_pts), z0 - thick,
                max(p[0] for p in r_pts), max(p[1] for p in r_pts), z1,
            )
            # Exact flush triangular head apron brush (5 faces)
            p_a = (round(ax1 - lx * hw, 2), round(ay1 - ly * hw, 2))
            p_b = (round(ax1 + lx * hw, 2), round(ay1 + ly * hw, 2))
            cx_a = max(p_a[0], p_b[0])
            cy_a = min(p_a[1], p_b[1])
            apron_faces = [
                (0.0, 0.0, 1.0, z1),
                (0.0, 0.0, -1.0, -(z1 - thick)),
                (1.0, 0.0, 0.0, cx_a),
                (0.0, -1.0, 0.0, -cy_a),
                (-fx, -fy, 0.0, -fx * ax1 - fy * ay1),
            ]
            apron_bbox = (min(p_a[0], p_b[0]), cy_a, z1 - thick, cx_a, max(p_a[1], p_b[1]), z1)
            # Lower deck at z=160 (16u above z=144 floor -> walkable back from any side, zero traps,
            # and <=32u under the ramp/deck soffits so no deceptive 38..56u sub-hull gap is created).
            boxes = [(-512.0, 64.0, 144.0, -64.0, 512.0, 160.0)]
            if deck_x is not None:
                boxes.append((deck_x, -512.0, 176.0, 512.0, -192.0, 192.0))
            if deck_y is not None:
                boxes.append((192.0, -512.0, 176.0, 512.0, deck_y, 192.0))
            _write_boxes_room_bsp(
                path,
                bounds=(-512, -512, 144, 512, 512, 320),
                solid_boxes=boxes,
                solid_hulls=[
                    _convex_poly_hulls(ramp_faces, ramp_bbox),
                    _convex_poly_hulls(apron_faces, apron_bbox),
                ],
                spawns=[(-224, 224, 184), (448, -448, 216)],
            )
            return [ax0, ay0, ax1, ay1, w, z0, z1, None, thick]

        with tempfile.TemporaryDirectory() as td:
            # 1. Flush decks at 288: apron legs overlap decks -> passes cleanly
            bsp_ok = pathlib.Path(td) / 'apron_flush.bsp'
            dr = build_skybridge_bsp(bsp_ok, deck_x=288.0, deck_y=-288.0)
            res_ok, out_ok = self._run_check(bsp_ok, map_json={'diag_ramps': [dr + [False, 'head']]})
            self.assertEqual(res_ok['_check']['diag_ramps_checked'], 1)
            self.assertEqual(res_ok['_check']['diag_ramp_issues'], [], res_ok['_check']['diag_ramp_issues'])
            self.assertEqual(res_ok['_check']['spawn_pairs_cut'], [])
            self.assertIn('diag ramps continuous', out_ok)

            # 2. Decks moved 48u out to 336 (40.4u slit past apron legs at 295.6): spawns still
            #    connect via running-jump 'gap' edges, yet vprofile flags apron-leg gaps + no walk path.
            bsp_slit = pathlib.Path(td) / 'apron_slit336.bsp'
            dr_s = build_skybridge_bsp(bsp_slit, deck_x=336.0, deck_y=-336.0)
            res_s, out_s = self._run_check(bsp_slit, map_json={'diag_ramps': [dr_s + [False, 'head']]})
            self.assertEqual(res_s['_check']['spawn_pairs_cut'], [])
            issues_s = res_s['_check']['diag_ramp_issues']
            self.assertEqual(len(issues_s), 1, issues_s)
            self.assertIn('head apron legs unsupported/blocked', issues_s[0]['reason'])
            self.assertIn('no walk path', issues_s[0]['reason'])
            self.assertIn('DIAG RAMPS (1):', out_s)
            self.assertNotIn('diag ramps continuous', out_s)

            # 3. Same 336 slit with gap_ok=True opts out cleanly
            res_opt = vprofile.profile(str(bsp_slit), map_json={'diag_ramps': [dr_s + [True, 'head']]}, min_passage=0)
            buf_opt = io.StringIO()
            with contextlib.redirect_stdout(buf_opt):
                vprofile.check_report(res_opt)
            out_opt = buf_opt.getvalue()
            self.assertEqual(res_opt['_check']['diag_ramp_issues'], [], res_opt['_check']['diag_ramp_issues'])
            self.assertIn('diag ramps continuous', out_opt)

            # 4. Single straight orthogonal deck on X-leg only (Y-side open drop-off) still passes
            bsp_1leg = pathlib.Path(td) / 'apron_1leg.bsp'
            dr_1 = build_skybridge_bsp(bsp_1leg, deck_x=288.0, deck_y=None)
            res_1, out_1 = self._run_check(bsp_1leg, map_json={'diag_ramps': [dr_1 + [False, 'head']]})
            self.assertEqual(res_1['_check']['diag_ramp_issues'], [], res_1['_check']['diag_ramp_issues'])
            self.assertIn('diag ramps continuous', out_1)


class TestFloatingSolids(unittest.TestCase):
    def test_undercut_sky_pier_repro_flagged_and_grounded_passes(self):
        # Reproduce ca_splitlock_b1: an adjacent carve() undercuts an abutment beneath a framing
        # pier, leaving mat=None hanging in midair above +32 court under open 'sky'.
        g = MiniGrid(-256, 256, -256, 256, bot=-128, top=640)
        g.carve((-192, -192, 192, 192), 32, 480)
        g.fill((-192, -192, 192, 192), 480, 640, 'sky')
        g.fill((32, -64, 128, 0), 192, 480, None)
        g.spawn(-128, 0, 32, 's1')
        g.spawn(-128, 128, 32, 's2')
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res = check.check_map(g.to_dict(), quiet=False)
        fs = res['floating_solids']
        self.assertEqual(len(fs), 1, fs)
        self.assertEqual((fs[0]['x0'], fs[0]['y0'], fs[0]['x1'], fs[0]['y1']), (32, -64, 128, 0))
        self.assertEqual((fs[0]['z0'], fs[0]['z1']), (192, 480))
        self.assertEqual(fs[0]['mats'], ['None'])
        self.assertIn('FLOATING SOLIDS: 1', buf.getvalue())

        # Grounding the pier down to the +32 floor resolves the finding cleanly
        g.fill((32, -64, 128, 0), 32, 192, None)
        buf_ok = io.StringIO()
        with contextlib.redirect_stdout(buf_ok):
            res_ok = check.check_map(g.to_dict(), quiet=False)
        self.assertEqual(res_ok['floating_solids'], [])
        self.assertIn('floating structural solids: none', buf_ok.getvalue())

    def test_floating_pillars_and_ceiling_undercuts_flagged(self):
        # 1. Midair pillar (including pbase/pillar/pcap parts) and ceiling-hung pillar
        g = MiniGrid(-384, 384, -256, 256, bot=-64, top=320)
        g.carve((-320, -192, 320, 192), 0, 256)
        # Midair 3-part pillar (96..192)
        g.fill((-256, -32, -192, 32), 96, 128, 'pbase')
        g.fill((-256, -32, -192, 32), 128, 160, 'pillar')
        g.fill((-256, -32, -192, 32), 160, 192, 'pcap')
        # Ceiling-hung pillar (128..256) with open air below and on all 4 sides
        g.fill((-64, -32, 0, 32), 128, 256, 'pillar')
        # Grounded pillar (0..256) -> must NOT be flagged
        g.fill((128, -32, 192, 32), 0, 256, 'pillar')
        fs = check.check_floating_solids(g.to_dict())
        self.assertEqual(len(fs), 2, fs)
        self.assertEqual((fs[0]['x0'], fs[0]['x1'], fs[0]['z0'], fs[0]['z1'], fs[0]['mats']),
                         (-256, -192, 96, 192, ['pillar']))
        self.assertEqual((fs[1]['x0'], fs[1]['x1'], fs[1]['z0'], fs[1]['z1'], fs[1]['mats']),
                         (-64, 0, 128, 256, ['pillar']))

        # 2. Ceiling-merged undercut pier: uncarved [BOT, TOP, None] undercut by carve(0..128)
        #    leaving [128, TOP, None] hanging below a z=256 ceiling
        g2 = MiniGrid(-256, 256, -256, 256, bot=-64, top=320)
        g2.carve((-192, -192, 192, 192), 0, 256)
        g2.fill((-32, -32, 32, 32), -64, 320, None)   # full-height uncarved pier
        g2.carve((-64, -64, 64, 64), 0, 128)          # undercuts pier -> [128, 320, None]
        fs2 = check.check_floating_solids(g2.to_dict())
        self.assertEqual(len(fs2), 1, fs2)
        self.assertEqual((fs2[0]['x0'], fs2[0]['y0'], fs2[0]['x1'], fs2[0]['y1']), (-32, -32, 32, 32))
        self.assertEqual((fs2[0]['z0'], fs2[0]['z1']), (128, 256))

        # 3. Stepped multi-level floating mat=None block merges into a single component
        g3 = MiniGrid(-256, 256, -256, 256, bot=-64, top=320)
        g3.carve((-192, -192, 192, 192), 0, 256)
        g3.fill((-64, -32, 0, 32), 96, 176, None)
        g3.fill((0, -32, 64, 32), 128, 224, None)
        fs3 = check.check_floating_solids(g3.to_dict())
        self.assertEqual(len(fs3), 1, fs3)
        self.assertEqual((fs3[0]['x0'], fs3[0]['x1'], fs3[0]['z0'], fs3[0]['z1']), (-64, 64, 96, 224))

    def test_bridged_lintels_and_anchored_slabs_pass_while_unanchored_slabs_flag_with_optouts(self):
        # 1. Anchored slabs (wall-bridged None/bridge/overhang/perch, pier-supported canopy) and
        #    explicit mat='float' void islands pass in arena mode.
        g = MiniGrid(-384, 384, -384, 384, bot=-64, top=320)
        g.carve((-320, -320, 320, 320), 0, 256)
        # Wall-bridged mat=None header/lintel spanning across the room (touches walls at x=+-320)
        g.fill((-320, 192, 320, 256), 144, 256, None)
        # Pillar resting on a wall-bridged 'bridge' slab
        g.fill((-320, -256, 320, -192), 112, 128, 'bridge')
        g.fill((-32, -256, 32, -192), 128, 256, 'pillar')
        # Wall-mounted 'perch' and 'overhang' touching room perimeter walls
        g.fill((-320, -32, -256, 32), 128, 144, 'perch')
        g.fill((256, -32, 320, 32), 96, 112, 'overhang')
        # Pier-supported 'canopy' resting on a grounded pillar
        g.fill((-32, -32, 32, 32), 0, 144, 'pillar')
        g.fill((-64, -64, 64, 64), 144, 160, 'canopy')
        # Explicit opt-out mat='float' hovering in mid-air -> passes
        g.fill((96, -128, 160, -64), 112, 128, 'float')
        self.assertEqual(check.check_floating_solids(g.to_dict()), [])

        # 2. Completely unanchored mid-air 'bridge', 'canopy', 'overhang', and 'perch' blocks
        #    (including the tdm_canal Mid Weir bridge repro) are flagged in arena mode, while
        #    mode='race' exempts slab mats (still flagging unanchored mat=None / pillar).
        g_bad = MiniGrid(-512, 512, -384, 384, bot=-64, top=320)
        g_bad.carve((-448, -320, 448, 320), 0, 256)
        g_bad.fill((-384, -32, -320, 32), 96, 112, 'bridge')
        g_bad.fill((-224, -32, -160, 32), 128, 144, 'perch')
        g_bad.fill((-64, -32, 0, 32), 96, 112, 'overhang')
        g_bad.fill((96, -32, 160, 32), 144, 160, 'canopy')
        # tdm_canal Mid Weir repro: thick 'bridge' block stopping short of walls with sky above
        g_bad.fill((208, -128, 336, 96), 256, 320, 'sky')
        g_bad.fill((208, -128, 336, 96), 136, 240, 'bridge')
        # Intentional opt-out mat='float' next to them must NOT be flagged
        g_bad.fill((-384, 128, -320, 192), 96, 112, 'float')
        # Unanchored mat=None must still be flagged in BOTH arena and race modes
        g_bad.fill((208, 160, 272, 224), 96, 160, None)

        d_bad = g_bad.to_dict()
        fs_arena = check.check_floating_solids(d_bad)
        self.assertEqual(
            [(r['x0'], r['z0'], r['z1'], r['mats']) for r in fs_arena],
            [
                (-384, 96, 112, ['bridge']),
                (-224, 128, 144, ['perch']),
                (-64, 96, 112, ['overhang']),
                (96, 144, 160, ['canopy']),
                (208, 136, 240, ['bridge']),
                (208, 96, 160, ['None']),
            ],
        )
        fs_race = check.check_floating_solids(d_bad, mode='race')
        self.assertEqual(
            [(r['x0'], r['z0'], r['z1'], r['mats']) for r in fs_race],
            [(208, 96, 160, ['None'])],
        )
        g_bad.spawn(-384, -256, 0, 's1')
        res_race = check.check_map(g_bad.to_dict(), mode='race', quiet=True)
        self.assertEqual(
            [(r['x0'], r['z0'], r['z1'], r['mats']) for r in res_race['floating_solids']],
            [(208, 96, 160, ['None'])],
        )

    def test_shallow_ceiling_coffer_allowed_while_deep_hang_midair_and_pillar_flagged(self):
        # 1. Shallow (<64u) mat=None, canopy, and overhang drops flush to a solid z=256 ceiling
        #    (both via fill() and via a lower carve() leaving [224, TOP, None]) pass as decorative
        #    ceiling coffers.
        g_ok = MiniGrid(-512, 512, -256, 256, bot=-64, top=320)
        g_ok.carve((-448, -192, 448, 192), 0, 256)
        g_ok.fill((-384, -64, -256, 64), 224, 256, None)     # 32u drop via fill() (Pass 1)
        g_ok.fill((-192, -64, -64, 64), 224, 256, 'overhang')  # 32u flush overhang soffit (Pass 1)
        g_ok.fill((0, -64, 128, 64), 224, 256, 'canopy')       # 32u flush canopy soffit (Pass 1)
        g_ok.fill((192, -64, 320, 64), -64, 320, None)         # full-height column, then undercut to 224
        g_ok.carve((160, -96, 352, 96), 0, 224)                # 32u drop merged into ceiling (Pass 2)
        self.assertEqual(check.check_floating_solids(g_ok.to_dict()), [])

        # 2. Deep (>=64u) ceiling drops (None/overhang/canopy), thin 32u midair or sky-topped
        #    slabs, and 32u ceiling-hung pillar/bridge/perch blocks are ALL still flagged.
        g_bad = MiniGrid(-640, 640, -384, 384, bot=-64, top=320)
        g_bad.carve((-576, -320, 576, 320), 0, 256)
        # a) 64u deep ceiling drop via fill() (192..256)
        g_bad.fill((-512, -32, -448, 32), 192, 256, None)
        # b) 64u deep ceiling-merged undercut via carve() ([192, TOP, None])
        g_bad.fill((-352, -32, -288, 32), -64, 320, None)
        g_bad.carve((-384, -64, -256, 64), 0, 192)
        # c) 32u thin mat=None slab floating in midair (air above AND below: 160..192)
        g_bad.fill((-192, -32, -128, 32), 160, 192, None)
        # d) 32u mat=None slab under open 'sky' (224..256 under sky 256..320)
        g_bad.fill((-32, -32, 32, 32), 256, 320, 'sky')
        g_bad.fill((-32, -32, 32, 32), 224, 256, None)
        # e) 32u shallow ceiling-hung 'pillar' (224..256)
        g_bad.fill((128, -32, 192, 32), 224, 256, 'pillar')
        # f) 64u deep ceiling-hung 'overhang' (192..256)
        g_bad.fill((288, -32, 352, 32), 192, 256, 'overhang')
        # g) 32u 'canopy' under open 'sky' (224..256 under sky 256..320)
        g_bad.fill((448, -32, 512, 32), 256, 320, 'sky')
        g_bad.fill((448, -32, 512, 32), 224, 256, 'canopy')
        # h) 32u ceiling-hung 'bridge' and 'perch' (walkable slabs, not ceiling coffers)
        g_bad.fill((-512, 160, -448, 224), 224, 256, 'bridge')
        g_bad.fill((-352, 160, -288, 224), 224, 256, 'perch')
        fs = check.check_floating_solids(g_bad.to_dict())
        self.assertEqual(len(fs), 9, fs)
        self.assertEqual([(r['x0'], r['y0'], r['z0'], r['z1'], r['mats']) for r in fs], [
            (-512, -32, 192, 256, ['None']),
            (-512, 160, 224, 256, ['bridge']),
            (-352, -32, 192, 256, ['None']),
            (-352, 160, 224, 256, ['perch']),
            (-192, -32, 160, 192, ['None']),
            (-32, -32, 224, 256, ['None']),
            (128, -32, 224, 256, ['pillar']),
            (288, -32, 192, 256, ['overhang']),
            (448, -32, 224, 256, ['canopy']),
        ])

        # 3. Mixed-ceiling pier: hangs 288u below a 480 hall on three sides (west/north/south) and
        #    48u below a 240 room on the east -> must NOT be exempted by the low eastern ceiling.
        g_mix = MiniGrid(-384, 384, -384, 384, bot=-64, top=640)
        g_mix.carve((-320, -320, 64, 320), 0, 480)      # tall 480 hall on W/N/S
        g_mix.carve((64, -320, 320, 320), 0, 240)       # lower 240 room on E
        g_mix.fill((-64, -64, 64, 64), -64, 640, None)  # full-height 128x128 square at boundary
        g_mix.carve((-64, -64, 64, 64), 0, 192)         # undercut -> [192, TOP, None]
        fs_mix = check.check_floating_solids(g_mix.to_dict())
        self.assertEqual(len(fs_mix), 1, fs_mix)
        self.assertEqual((fs_mix[0]['x0'], fs_mix[0]['y0'], fs_mix[0]['x1'], fs_mix[0]['y1']), (-64, -64, 64, 64))
        self.assertEqual((fs_mix[0]['z0'], fs_mix[0]['z1']), (192, 480))

    def test_floating_and_open_sky_lamp_brushes_flagged_while_flush_lamps_pass(self):
        # 1. Flush 'lamp' fixtures under solid non-sky ceilings (mat=None, wall-bridged bridge,
        #    shallow ceiling coffer, and ceil_slope) pass cleanly.
        g_ok = MiniGrid(-512, 512, -256, 256, bot=-64, top=320)
        g_ok.carve((-448, -192, 448, 192), 0, 256)
        g_ok.fill((-384, -16, -352, 16), 248, 256, 'lamp')             # flush under [256, TOP, None]
        g_ok.fill((-448, 96, 448, 160), 144, 160, 'bridge')            # wall-bridged deck
        g_ok.fill((-16, 112, 16, 144), 136, 144, 'lamp')               # flush under bridge
        g_ok.fill((96, -64, 192, 64), 224, 256, None)                  # 32u decorative coffer
        g_ok.fill((128, -16, 160, 16), 216, 224, 'lamp')               # flush under coffer
        g_ok.fill((256, -64, 352, 64), 208, 256, 'ceil_slope')         # sloped ceiling stand-in
        g_ok.fill((288, -16, 320, 16), 200, 208, 'lamp')               # flush under ceil_slope
        self.assertEqual(check.check_floating_solids(g_ok.to_dict()), [])

        # 2. Mid-air, open-sky, oculus-straddling, and below-slope-gap 'lamp' brushes are flagged
        #    in BOTH arena/SP and race modes; 'lamp' also remains non-load-bearing (cannot support
        #    a pillar sitting on top of it).
        g_bad = MiniGrid(-512, 512, -256, 256, bot=-64, top=320)
        g_bad.carve((-448, -192, 448, 192), 0, 256)
        # a) Mid-air floating lamp (air above: 184..192 in z=256 room)
        g_bad.fill((-384, -16, -352, 16), 184, 192, 'lamp')
        # b) Open-sky lamp directly under [256, 320, 'sky']
        g_bad.fill((-224, -64, -128, 64), 256, 320, 'sky')
        g_bad.fill((-192, -16, -160, 16), 248, 256, 'lamp')
        # c) Oculus-straddling lamp (west half under solid, east half under sky)
        g_bad.fill((0, -64, 96, 64), 256, 320, 'sky')
        g_bad.fill((-16, -16, 16, 16), 248, 256, 'lamp')
        # d) Lamp floating below a ceil_slope (air gap 176..208)
        g_bad.fill((160, -64, 256, 64), 208, 256, 'ceil_slope')
        g_bad.fill((192, -16, 224, 16), 168, 176, 'lamp')
        # e) Grounded floor -> 'lamp' -> 'pillar': 'lamp' remains non-load-bearing so ground
        #    support does NOT propagate through 'lamp' to the pillar above it.
        g_bad.fill((320, -16, 352, 16), 0, 8, 'lamp')
        g_bad.fill((320, -16, 352, 16), 8, 128, 'pillar')

        d_bad = g_bad.to_dict()
        expected = [
            (-384, -16, 184, 192, ['lamp']),
            (-192, -16, 248, 256, ['lamp']),
            (-16, -16, 248, 256, ['lamp']),
            (192, -16, 168, 176, ['lamp']),
            (320, -16, 8, 128, ['pillar']),
        ]
        for mode in ('arena', 'sp', 'race'):
            fs = check.check_floating_solids(d_bad, mode=mode)
            self.assertEqual(
                [(r['x0'], r['y0'], r['z0'], r['z1'], r['mats']) for r in fs],
                expected,
                mode,
            )


class TestArchBacking(unittest.TestCase):
    def test_floating_truss_in_open_sky_and_doorway_buttress_truss_repros(self):
        # 1. Reproduce tdm_canal_b2 floating truss above Lift L1 in open-sky parapet room
        g_sky = MiniGrid(-1152, -768, -512, -256, bot=-64, top=448)
        g_sky.carve((-1088, -448, -832, -320), 224, 416)
        g_sky.fill((-1088, -448, -832, -320), 416, 448, 'sky')
        d_sky = g_sky.to_dict()
        d_sky['trusses'] = [
            [[-1024, -416, -896, -384], 'x', 352, 384, 16, 0, True, None, False],
        ]
        bad_sky = check.check_arch_backing(d_sky)
        self.assertEqual(len(bad_sky), 1, bad_sky)
        self.assertIn('truss #0', bad_sky[0])
        self.assertIn('-x, +x end', bad_sky[0])

        # Even raised flush under 'sky' at z_top=416, sky is non-load-bearing -> still flagged
        d_sky['trusses'] = [
            [[-1024, -416, -896, -384], 'x', 400, 416, 16, 0, True, None, False],
        ]
        self.assertEqual(len(check.check_arch_backing(d_sky)), 1)

        # 2. Reproduce tdm_canal_b2 North Munitions Hall doorway overlap:
        #    buttress + knee truss at y=576 land inside the [0, 160] doorway opening (y=448..576, z=96..320)
        g_door = MiniGrid(-128, 384, 384, 1088, bot=0, top=512)
        g_door.carve((0, 576, 320, 1024), 96, 448)       # North Munitions Hall
        g_door.carve((0, 448, 160, 576), 96, 320)        # North Gate stair opening (removes -y wall)
        g_door.spawn(64, 704, 96, 's1')
        g_door.spawn(256, 896, 96, 's2')
        d_door = g_door.to_dict()
        d_door['buttresses'] = [
            [[96, 576, 120, 608], '-y', 160, 304, 8, 'top', None, False],
        ]
        d_door['trusses'] = [
            [[96, 576, 120, 1024], 'y', 304, 416, 16, 32, True, None, True],
        ]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res = check.check_map(d_door, quiet=False)
        self.assertEqual(len(res['arch_backing']), 2, res['arch_backing'])
        self.assertTrue(any('buttress #0' in m and 'behind -y face' in m for m in res['arch_backing']), res['arch_backing'])
        self.assertTrue(any('truss #0' in m and '-y end' in m for m in res['arch_backing']), res['arch_backing'])
        self.assertIn('TRUSSES/BUTTRESSES: 2 PROBLEM(s):', buf.getvalue())

        # Shifting both clear of the [0, 160] doorway into x=192..216 (backed by solid -y wall) passes
        d_door['buttresses'] = [
            [[192, 576, 216, 608], '-y', 160, 304, 8, 'top', None, False],
        ]
        d_door['trusses'] = [
            [[192, 576, 216, 1024], 'y', 304, 416, 16, 32, True, None, True],
        ]
        buf_ok = io.StringIO()
        with contextlib.redirect_stdout(buf_ok):
            res_ok = check.check_map(d_door, quiet=False)
        self.assertEqual(res_ok['arch_backing'], [])
        self.assertIn('trusses/buttresses: all 1 truss(es), 1 buttress(es) backed', buf_ok.getvalue())

    def test_buttress_all_sides_parapet_overflow_and_truss_pillar_or_ceiling_contact(self):
        # 1. Buttresses/corbels backed on all four sides pass; rising above a parapet wall is flagged
        g = MiniGrid(-320, 320, -320, 320, bot=-64, top=320)
        g.carve((-256, -256, 256, 256), 0, 256)
        d = g.to_dict()
        d['buttresses'] = [
            [[-256, -32, -224, 32], '-x', 0, 192, 8, 'top', None, True],
            [[224, -32, 256, 32], '+x', 128, 256, 0, 'bottom', None, True],
            [[-32, -256, 32, -224], '-y', 0, 192, 8, 'top', None, True],
            [[-32, 224, 32, 256], '+y', 128, 256, 0, 'bottom', None, True],
        ]
        self.assertEqual(check.check_arch_backing(d), [])

        # Carve an adjacent open court behind +x wall above z=160 -> corbel 128..256 rises above parapet
        g.carve((256, -64, 304, 64), 160, 256)
        d_para = g.to_dict()
        d_para['buttresses'] = [[[224, -32, 256, 32], '+x', 128, 256, 0, 'bottom', None, True]]
        bad_para = check.check_arch_backing(d_para)
        self.assertEqual(len(bad_para), 1, bad_para)
        self.assertIn('behind +x face', bad_para[0])

        # 2. Truss spanning between two interior pillars passes; knee=0 ceiling beam flush with solid
        #    ceiling passes without wall ends, while knee>0 requires wall/pillar backing at both ends.
        g2 = MiniGrid(-384, 384, -384, 384, bot=-64, top=320)
        g2.carve((-320, -320, 320, 320), 0, 256)
        g2.fill((-192, -32, -160, 32), 0, 256, 'pillar')
        g2.fill((160, -32, 192, 32), 0, 256, 'pillar')
        d2 = g2.to_dict()
        d2['trusses'] = [
            # Spans between the two pillars (-160..160) with knees -> backed at both ends
            [[-160, -16, 160, 16], 'x', 192, 256, 16, 32, True, None, True],
            # knee=0 ceiling beam floating away from walls but flush with solid ceiling z=256 -> passes
            [[-128, 128, 128, 160], 'x', 240, 256, 16, 0, True, None, True],
        ]
        self.assertEqual(check.check_arch_backing(d2), [])

        # Same ceiling beam dropped 16u below ceiling (z_top=240 < 256) -> floating, flagged!
        d2['trusses'] = [
            [[-128, 128, 128, 160], 'x', 224, 240, 16, 0, True, None, True],
            # knee>0 flush with ceiling z=256 still requires wall/pillar end backing -> flagged!
            [[-128, -160, 128, -128], 'x', 240, 256, 16, 16, True, None, True],
        ]
        bad_t = check.check_arch_backing(d2)
        self.assertEqual(len(bad_t), 2, bad_t)
        self.assertIn('ceiling contact at z_top', bad_t[0])
        self.assertNotIn('ceiling contact', bad_t[1])

    def test_solid_tapered_buttress_no_false_unreached_floor_cells(self):
        from _helpers import _dump_template_data, _load_template

        def _unreached(d, **kw):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                res = check.check_map(d, quiet=False, **kw)
            env = res['env']
            unr = [n for n in env['nodes'] if n not in env['r0'] and n[2] > d['BOT']]
            return res, unr, buf.getvalue()

        # 1. Floor-to-ceiling & mid-wall top_depth=0 solid buttresses across all 4 sides,
        #    48u multi-cell depth, and elevated ('ceil_slope') tapered buttress -> 0 unreached,
        #    while still blocking z=0 floor walkability & sightlines inside the buttress.
        layout_zero = """
carve((-256, -256, 256, 256), 0, 384, 'hall', sym=False)
buttress((-256, -64, -224, 64), '-x', 0, 240, top_depth=0, solid=True, sym=False)
buttress((208, -64, 256, 64), '+x', 0, 384, top_depth=0, solid=True, sym=False)
buttress((-64, -256, 64, -224), '-y', 0, 240, top_depth=0, solid=True, sym=False)
buttress((-64, 224, 64, 256), '+y', 128, 320, top_depth=0, solid=True, sym=False)
spawn(-128, -128, 0, 45, 's1', sym=False)
spawn(128, 128, 0, 225, 's2', sym=False)
"""
        for game in ('q1', 'q2'):
            d0 = _dump_template_data(
                _load_template('none', layout_src=f"GAME = {game!r}\n" + layout_zero, items_src='', bounds='auto')
            )
            res0, unr0, out0 = _unreached(d0, game=game)
            self.assertEqual(unr0, [], f'{game} unexpected unreached: {unr0}\n{out0}')
            self.assertIn('unreached floor cells: 0', out0)
            self.assertEqual(res0['problems'], [])
            self.assertEqual(res0['traps'], [])
            # Solid buttress still blocks floor nodes and sightlines at z=0 inside its footprint
            env0 = res0['env']
            ci_bt = int((-248 - d0['XMIN']) // d0['C'])
            cj_bt = int((0 - d0['YMIN']) // d0['C'])
            self.assertNotIn((ci_bt, cj_bt, 0), env0['nodes'])
            self.assertTrue(env0['solid_at'](-248, 0, 46))
            # Floor underneath the elevated +y buttress (z0=128) remains walkable at z=0
            ci_el = int((0 - d0['XMIN']) // d0['C'])
            cj_el = int((232 - d0['YMIN']) // d0['C'])
            self.assertIn((ci_el, cj_el, 0), env0['r0'])

        # Symmetry parity ('rotate' and 'mirror') on floor-to-ceiling top_depth=0 and top_depth=8
        for sym in ('rotate', 'mirror'):
            layout_sym = """
carve((-256, -256, 256, 256), 0, 240, 'hall')
buttress((224, -64, 256, 64), '+x', 0, 240, top_depth=0, solid=True)
buttress((64, 224, 128, 256), '+y', 0, 240, top_depth=8, solid=True)
spawn(128, -128, 0, 135, 's1')
"""
            ds = _dump_template_data(_load_template(sym, layout_src=layout_sym, items_src='', bounds='auto'))
            _, unrs, outs = _unreached(ds)
            self.assertEqual(unrs, [], f'sym={sym} unexpected unreached: {unrs}\n{outs}')

        # 2. Mid-wall top_depth=8 and top_depth=16 keep ONLY the real flat cap cells at z1=240
        #    (c_near < d_top), excluding outer sloped cells (z=160 for td=8, cell 1 z=240 for td=16).
        for td in (8, 16):
            layout_td = f"""
carve((-256, -256, 256, 256), 0, 384, 'hall', sym=False)
buttress((-256, -64, -224, 64), '-x', 0, 240, top_depth={td}, solid=True, sym=False)
spawn(-128, -128, 0, 45, 's1', sym=False)
spawn(128, 128, 0, 225, 's2', sym=False)
"""
            dtd = _dump_template_data(_load_template('none', layout_src=layout_td, items_src='', bounds='auto'))
            _, unr_td, _ = _unreached(dtd)
            self.assertEqual(len(unr_td), 8, f'top_depth={td}: {unr_td}')
            self.assertEqual({n[2] for n in unr_td}, {240})

        # 3. Positive controls:
        #    a) Shallow walkable 26-deg buttress (nz >= 0.7) keeps its stepped nodes and is reachable.
        layout_walk = """
carve((-256, -256, 256, 256), 0, 384, 'hall', sym=False)
buttress((-256, -64, 0, 64), '-x', 0, 128, top_depth=0, solid=True, sym=False)
spawn(128, -128, 0, 135, 's1', sym=False)
spawn(128, 128, 0, 225, 's2', sym=False)
"""
        dw = _dump_template_data(_load_template('none', layout_src=layout_walk, items_src='', bounds='auto'))
        resw, unrw, _ = _unreached(dw)
        self.assertEqual(unrw, [])
        self.assertTrue(any(n[2] == 128 for n in resw['env']['r0']))

        #    b) Mid-wall taper='bottom' corbel keeps its real 32u-deep flat top at z=240.
        layout_corbel = """
carve((-256, -256, 256, 256), 0, 384, 'hall', sym=False)
buttress((-256, -64, -224, 64), '-x', 128, 240, top_depth=0, taper='bottom', solid=True, sym=False)
spawn(-128, -128, 0, 45, 's1', sym=False)
spawn(128, 128, 0, 225, 's2', sym=False)
"""
        dc = _dump_template_data(_load_template('none', layout_src=layout_corbel, items_src='', bounds='auto'))
        _, unrc, _ = _unreached(dc)
        self.assertEqual(len(unrc), 16)
        self.assertEqual({n[2] for n in unrc}, {240})

        #    c) Real fill() or prism() top coinciding with a buttress cell's zb=120 is preserved.
        layout_overlap = """
carve((-256, -256, 256, 256), 0, 384, 'hall', sym=False)
buttress((-256, -64, -224, 64), '-x', 0, 240, top_depth=0, solid=True, sym=False)
fill((-240, 32, -224, 64), 0, 120, 'ledge', sym=False)
prism([(-240, -64), (-224, -64), (-224, -32), (-240, -32)], 0, 120, kind=None, sym=False)
spawn(-128, -128, 0, 45, 's1', sym=False)
spawn(128, 128, 0, 225, 's2', sym=False)
"""
        do = _dump_template_data(_load_template('none', layout_src=layout_overlap, items_src='', bounds='auto'))
        _, unro, _ = _unreached(do)
        self.assertEqual(len(unro), 4, unro)  # 2 cells from fill + 2 cells from prism at z=120
        self.assertEqual({n[2] for n in unro}, {120})

        #    d) check_prism_separation() does not treat a buttress's synthetic z=120 step as a floor.
        layout_prism = """
carve((-256, -256, 256, 256), 0, 240, 'hall', sym=False)
buttress((-256, -64, -224, 64), '-x', 0, 240, top_depth=0, solid=True, sym=False)
prism([(-208, -32), (-192, -32), (-192, 32), (-208, 32)], 128, 240, kind='pillar', sym=False)
spawn(128, -128, 0, 135, 's1', sym=False)
spawn(128, 128, 0, 225, 's2', sym=False)
"""
        dp = _dump_template_data(_load_template('none', layout_src=layout_prism, items_src='', bounds='auto'))
        resp, unrp, _ = _unreached(dp)
        self.assertEqual(unrp, [])
        self.assertEqual(resp['prism_separation'], [])

        #    e) Real flat top from sloped_ceil() or solid truss(..., tie=True) coinciding with a
        #       buttress cell's 'ceil_slope' stand-in is preserved in nodes, while tie=False
        #       (no horizontal tie beam) does not preserve the buttress's synthetic top.
        layout_sc = """
carve((-256, -128, 256, 128), 0, 384, 'hall', sym=False)
sloped_ceil((-256, -128, -128, 128), 'x', 128, 192, top_z=192, sym=False)
buttress((-256, -64, -224, 64), '-x', 0, 192, top_depth=0, solid=True, sym=False)
spawn(0, 0, 0, 0, 's1', sym=False)
spawn(-160, 0, 192, 0, 's2', sym=False)
"""
        dsc = _dump_template_data(_load_template('none', layout_src=layout_sc, items_src='', bounds='auto'))
        ressc, _, _ = _unreached(dsc)
        fakesc = check._buttress_synthetic_floor_tops(dsc)
        self.assertFalse(any(z == 192 for _i, _j, z in fakesc), fakesc)
        self.assertEqual(len([n for n in ressc['env']['nodes'] if n[2] == 192]), 128)

        for tie_flag, expect_preserved in ((True, True), (False, False)):
            layout_tr = f"""
carve((-256, -128, 256, 128), 0, 384, 'hall', sym=False)
truss((-256, -16, 256, 16), 'x', 176, 256, beam_h=16, tie={tie_flag}, solid=True, sym=False)
buttress((-256, -64, -224, 64), '-x', 0, 192, top_depth=0, solid=True, sym=False)
spawn(0, 0, 0, 0, 's1', sym=False)
"""
            dtr = _dump_template_data(_load_template('none', layout_src=layout_tr, items_src='', bounds='auto'))
            restr, _, _ = _unreached(dtr)
            faketr = check._buttress_synthetic_floor_tops(dtr)
            tr_i = int((-256 - dtr['XMIN']) // dtr['C'])
            tr_j = int((0 - dtr['YMIN']) // dtr['C'])
            self.assertEqual((tr_i, tr_j, 192) in restr['env']['nodes'], expect_preserved, f'tie={tie_flag}')
            self.assertEqual((tr_i, tr_j, 192) not in faketr, expect_preserved, f'tie={tie_flag}')

    def test_solid_tapered_buttress_one_way_slide_drops(self):
        from _helpers import _dump_template_data, _load_template

        def _check(layout_src, game='q1'):
            src = f'GAME = {game!r}\n' + layout_src
            d = _dump_template_data(_load_template('none', layout_src=src, items_src='', bounds='auto'))
            res = check.check_map(d, quiet=True, game=game)
            unr = sorted(res['env']['nodes'] - set(res['env']['r0']))
            return d, res, unr

        # 1. Fully buttressed ledge over a pit (heights 96/128/240, depths 32/48, top_depth 0/8/16):
        #    players slide one-way down the steep face into the pit; teleporter returns up.
        for h, depth, td in ((96, 32, 0), (128, 32, 0), (128, 32, 8), (128, 32, 16), (128, 48, 0), (240, 48, 8)):
            layout_pit = f"""
carve((-256, -256, 0, 256), {h}, {h + 128}, 'plat', sym=False)
carve((0, -256, 256, 256), 0, {h + 128}, 'pit', sym=False)
buttress((0, -256, {depth}, 256), '-x', 0, {h}, top_depth={td}, solid=True, sym=False)
teleporter((160, -32, 224, 32), 0, -128, 0, {h}, 180, sym=False)
spawn(-128, -128, {h}, 0, 's1', sym=False)
spawn(-128, 128, {h}, 0, 's2', sym=False)
spawn(128, -128, 0, 0, 's3', sym=False)
"""
            _, res, unr = _check(layout_pit, game='q1')
            self.assertEqual(unr, [], f'h={h} depth={depth} td={td}: {unr[:5]}')
            self.assertEqual(res['problems'], [], f'h={h} depth={depth} td={td}: {res["problems"]}')
            self.assertEqual(res['traps'], [], f'h={h} depth={depth} td={td}: {res["traps"]}')
            # Synthetic slope heights remain excluded from nodes
            self.assertEqual({n[2] for n in res['env']['nodes']}, {0, h})

        # Q2 parity on buttressed pit
        layout_q2_pit = """
carve((-256, -256, 0, 256), 128, 256, 'plat', sym=False)
carve((0, -256, 256, 256), 0, 256, 'pit', sym=False)
buttress((0, -256, 32, 256), '-x', 0, 128, top_depth=0, solid=True, sym=False)
tele_pad(160, 0, 0, -128, 0, 128, 180, sym=False)
player_start(-128, 0, 128, 0)
spawn(-128, -128, 128, 0, 's1', sym=False)
spawn(-128, 128, 128, 0, 's2', sym=False)
spawn(128, -128, 0, 0, 's3', sym=False)
"""
        _, res_q2, unr_q2 = _check(layout_q2_pit, game='q2')
        self.assertEqual(unr_q2, [])
        self.assertEqual(res_q2['problems'], [])
        self.assertEqual(res_q2['traps'], [])

        # 2. Both spawns in pit, teleporter up to platform, buttressed edge back down -> no TRAP.
        layout_no_trap = """
carve((-256, -256, 0, 256), 128, 256, 'plat', sym=False)
carve((0, -256, 256, 256), 0, 256, 'pit', sym=False)
buttress((0, -256, 32, 256), '-x', 0, 128, top_depth=0, solid=True, sym=False)
teleporter((160, -32, 224, 32), 0, -128, 0, 128, 180, sym=False)
spawn(128, -128, 0, 0, 's1', sym=False)
spawn(128, 128, 0, 0, 's2', sym=False)
"""
        _, res_nt, unr_nt = _check(layout_no_trap)
        self.assertEqual(unr_nt, [])
        self.assertEqual(res_nt['problems'], [])
        self.assertEqual(res_nt['traps'], [])

        # 3. One-way only: climbing UP a steep buttress stays forbidden (even when front cell zb=18 <= STEP).
        layout_no_climb = """
carve((-256, -256, 0, 256), 36, 256, 'plat', sym=False)
carve((0, -256, 256, 256), 0, 256, 'pit', sym=False)
buttress((0, -256, 32, 256), '-x', 0, 36, top_depth=0, solid=True, sym=False)
spawn(128, -128, 0, 0, 's1', sym=False)
spawn(128, 128, 0, 0, 's2', sym=False)
"""
        _, _, unr_nc = _check(layout_no_climb)
        self.assertGreater(len(unr_nc), 0)
        self.assertEqual({n[2] for n in unr_nc}, {36})

        # 4. All 4 sides + overlapping corners around a recessed central pit.
        layout_4sides = """
carve((-256, -256, 256, 256), 128, 256, 'rim', sym=False)
carve((-128, -128, 128, 128), 0, 256, 'pit', sym=False)
buttress((-128, -128, -96, 128), '-x', 0, 128, top_depth=0, solid=True, sym=False)
buttress((96, -128, 128, 128), '+x', 0, 128, top_depth=0, solid=True, sym=False)
buttress((-128, -128, 128, -96), '-y', 0, 128, top_depth=0, solid=True, sym=False)
buttress((-128, 96, 128, 128), '+y', 0, 128, top_depth=0, solid=True, sym=False)
teleporter((-32, -32, 32, 32), 0, -192, 0, 128, 0, sym=False)
spawn(-192, -192, 128, 0, 's1', sym=False)
spawn(192, 192, 128, 0, 's2', sym=False)
spawn(0, -64, 0, 0, 's3', sym=False)
"""
        _, res_4s, unr_4s = _check(layout_4sides)
        self.assertEqual(unr_4s, [])
        self.assertEqual(res_4s['problems'], [])
        self.assertEqual(res_4s['traps'], [])

        # 5. Low ceiling z=160 starting at x=32 blocks 32u hull leaving z=128 ledge (head=184 > 160),
        #    while starting 16u further out at x=48 clears once feet have slid to z=64 (head=120 < 160).
        layout_ceil_blocked = """
carve((-256, -256, 0, 256), 128, 256, 'plat', sym=False)
carve((0, -256, 32, 256), 0, 256, 'slope', sym=False)
carve((32, -256, 256, 256), 0, 160, 'pit', sym=False)
buttress((0, -256, 32, 256), '-x', 0, 128, top_depth=0, solid=True, sym=False)
teleporter((160, -32, 224, 32), 0, -128, 0, 128, 180, sym=False)
spawn(-128, -128, 128, 0, 's1', sym=False)
spawn(128, 128, 0, 0, 's2', sym=False)
"""
        _, res_cb, unr_cb = _check(layout_ceil_blocked)
        self.assertGreater(len(unr_cb), 0)
        self.assertTrue(any('cannot walk to' in p for p in res_cb['problems']), res_cb['problems'])

        layout_ceil_clear = layout_ceil_blocked.replace(
            "carve((0, -256, 32, 256), 0, 256, 'slope', sym=False)\ncarve((32, -256, 256, 256), 0, 160, 'pit', sym=False)",
            "carve((0, -256, 48, 256), 0, 256, 'slope', sym=False)\ncarve((48, -256, 256, 256), 0, 160, 'pit', sym=False)",
        )
        _, res_cc, unr_cc = _check(layout_ceil_clear)
        self.assertEqual(unr_cc, [])
        self.assertEqual(res_cc['problems'], [])

        # 6. 16u-wide trench between buttress foot and opposite wall is impassable to a 32u hull.
        layout_trench = """
carve((-256, -256, 0, 256), 128, 256, 'plat', sym=False)
carve((0, -256, 48, 256), 0, 256, 'trench', sym=False)
buttress((0, -256, 32, 256), '-x', 0, 128, top_depth=0, solid=True, sym=False)
spawn(-128, -128, 128, 0, 's1', sym=False)
spawn(-128, 128, 128, 0, 's2', sym=False)
"""
        _, _, unr_tr = _check(layout_trench)
        self.assertEqual(len(unr_tr), 32)
        self.assertEqual({n[2] for n in unr_tr}, {0})

        # 7. Opposing buttresses meeting in a V-trench terminate cleanly without looping,
        #    and lava at the foot of a buttress is never yielded or slid across.
        layout_v = """
carve((-256, -256, 0, 256), 128, 256, 'platL', sym=False)
carve((0, -256, 64, 256), 0, 256, 'vpit', sym=False)
carve((64, -256, 256, 256), 128, 256, 'platR', sym=False)
buttress((0, -256, 32, 256), '-x', 0, 128, top_depth=0, solid=True, sym=False)
buttress((32, -256, 64, 256), '+x', 0, 128, top_depth=0, solid=True, sym=False)
spawn(-128, -128, 128, 0, 's1', sym=False)
spawn(-128, 128, 128, 0, 's2', sym=False)
"""
        _, _, unr_v = _check(layout_v)
        self.assertEqual(len(unr_v), 384)  # opposite platform remains unreachable across V-trench

        layout_lava = """
carve((-256, -256, 0, 256), 128, 256, 'plat', sym=False)
carve((0, -256, 256, 256), 0, 256, 'pit', sym=False)
buttress((0, -256, 32, 256), '-x', 0, 128, top_depth=0, solid=True, sym=False)
liquid((32, -256, 128, 256), 0, 32, '*lava1', sym=False)
spawn(-128, -128, 128, 0, 's1', sym=False)
spawn(-128, 128, 128, 0, 's2', sym=False)
"""
        _, _, unr_lv = _check(layout_lava)
        self.assertGreater(len(unr_lv), 0)  # dry floor past lava stays unreachable

        # 8. Elevated buttress (z0=64, z1=128) on z=128 ledge slides to z=0 and keeps floor underneath.
        layout_elev = """
carve((-256, -256, 0, 256), 128, 256, 'plat', sym=False)
carve((0, -256, 256, 256), 0, 256, 'pit', sym=False)
buttress((0, -256, 32, 256), '-x', 64, 128, top_depth=0, solid=True, sym=False)
teleporter((160, -32, 224, 32), 0, -128, 0, 128, 180, sym=False)
spawn(-128, -128, 128, 0, 's1', sym=False)
spawn(-128, 128, 128, 0, 's2', sym=False)
spawn(128, -128, 0, 0, 's3', sym=False)
"""
        _, res_el, unr_el = _check(layout_elev)
        self.assertEqual(unr_el, [])
        self.assertEqual(res_el['problems'], [])
        self.assertEqual(res_el['traps'], [])

    def test_solid_tapered_buttress_running_jumps_over_sloped_edges(self):
        from _helpers import _dump_template_data, _load_template

        def _check(layout_src, *, game='q1', mode='sp', gravity=None):
            src = f'GAME = {game!r}\n' + layout_src
            d = _dump_template_data(_load_template('none', layout_src=src, items_src='', bounds='auto'))
            kw = {'quiet': True, 'game': game, 'mode': mode}
            if gravity is not None:
                kw['gravity'] = gravity
            return d, check.check_map(d, **kw)

        # 1. Single-player lava gap (64u/80u jumpable, 96u unreachable) with 32u solid buttress
        #    (top_depth=0) on takeoff, landing, or both sides matches plain walls.
        for gap, expect_ok in ((64, True), (80, True), (96, False)):
            for sides in ('plain', 'takeoff', 'landing', 'both'):
                bt = ''
                if sides in ('takeoff', 'both'):
                    bt += "buttress((0, -128, 32, 128), '-x', 0, 128, top_depth=0, solid=True, sym=False)\n"
                if sides in ('landing', 'both'):
                    bt += f"buttress(({gap - 32}, -128, {gap}, 128), '+x', 0, 128, top_depth=0, solid=True, sym=False)\n"
                layout_sp = f"""
carve((-256, -128, 0, 128), 128, 256, 'start', sym=False)
carve((0, -128, {gap}, 128), 0, 256, 'gap', sym=False)
carve(({gap}, -128, {gap + 384}, 128), 128, 256, 'end', sym=False)
liquid((0, -128, {gap}, 128), 0, 64, '*lava1', sym=False)
{bt}
player_start(-128, 0, 128, 0)
trigger_changelevel(({gap + 256}, -32, {gap + 320}, 32), 128, 224, 'e1m2')
"""
                _, res = _check(layout_sp, game='q1', mode='sp')
                if expect_ok:
                    self.assertEqual(res['sp_problems'], [], f'gap={gap} sides={sides}: {res["sp_problems"]}')
                else:
                    self.assertTrue(
                        any('unreachable' in p for p in res['sp_problems']),
                        f'gap={gap} sides={sides} expected unreachable, got {res["sp_problems"]}',
                    )

        # 2. Ascending (+8u) jump across 64u gap onto a sloped landing ledge matches plain walls.
        layout_asc = """
carve((-256, -128, 0, 128), 128, 256, 'start', sym=False)
carve((0, -128, 64, 128), 0, 256, 'gap', sym=False)
carve((64, -128, 448, 128), 136, 256, 'end', sym=False)
liquid((0, -128, 64, 128), 0, 64, '*lava1', sym=False)
buttress((0, -128, 32, 128), '-x', 0, 128, top_depth=0, solid=True, sym=False)
buttress((32, -128, 64, 128), '+x', 0, 136, top_depth=0, solid=True, sym=False)
player_start(-128, 0, 128, 0)
trigger_changelevel((320, -32, 384, 32), 136, 224, 'e1m2')
"""
        _, res_asc = _check(layout_asc, game='q1', mode='sp')
        self.assertEqual(res_asc['sp_problems'], [])

        # 3. Custom gravity (low-g 400 over 128u gap; high-g 1200 over 48u OK, 64u unreachable):
        #    both-sided sloped edges match plain walls.
        for g, gap, expect_ok in ((400, 128, True), (1200, 48, True), (1200, 64, False)):
            d_bt = 16 if gap == 48 else 32
            for sloped in (False, True):
                bt = ''
                if sloped:
                    bt = (
                        f"buttress((0, -128, {d_bt}, 128), '-x', 0, 128, top_depth=0, solid=True, sym=False)\n"
                        f"buttress(({gap - d_bt}, -128, {gap}, 128), '+x', 0, 128, top_depth=0, solid=True, sym=False)\n"
                    )
                layout_cg = f"""
carve((-256, -128, 0, 128), 128, 384, 'start', sym=False)
carve((0, -128, {gap}, 128), 0, 384, 'gap', sym=False)
carve(({gap}, -128, {gap + 1024}, 128), 128, 384, 'end', sym=False)
liquid((0, -128, {gap}, 128), 0, 64, '*lava1', sym=False)
{bt}
player_start(-128, 0, 128, 0)
trigger_changelevel(({gap + 896}, -32, {gap + 960}, 32), 128, 224, 'e1m2')
"""
                d_cg, res_cg = _check(layout_cg, game='q1', mode='sp', gravity=g)
                reached_end = any((d_cg['XMIN'] + n[0] * d_cg['C']) >= gap for n in res_cg['env']['r0'])
                self.assertEqual(reached_end, expect_ok, f'g={g} gap={gap} sloped={sloped}')
                self.assertEqual(res_cg['sp_problems'] == [], expect_ok, f'g={g} gap={gap} sloped={sloped}')

        # 4. Arena platform with top_depth=16 buttresses whose only return is a 64u jump over lava -> no TRAP (Q1 & Q2).
        layout_arena = """
carve((-256, -128, 0, 128), 128, 256, 'a', sym=False)
carve((0, -128, 96, 128), 0, 256, 'gap', sym=False)
carve((96, -128, 352, 128), 128, 256, 'b', sym=False)
liquid((0, -128, 96, 128), 0, 64, '*lava1', sym=False)
buttress((0, -128, 32, 128), '-x', 0, 128, top_depth=16, solid=True, sym=False)
buttress((64, -128, 96, 128), '+x', 0, 128, top_depth=16, solid=True, sym=False)
spawn(-128, -64, 128, 0, 's1', sym=False)
spawn(-128, 64, 128, 0, 's2', sym=False)
teleporter((-192, -32, -128, 32), 128, 224, 0, 128, 0, sym=False)
"""
        _, res_ar = _check(layout_arena, game='q1', mode='arena')
        self.assertEqual(res_ar['traps'], [])
        self.assertEqual(res_ar['problems'], [])

        layout_arena_q2 = """
carve((-256, -128, 0, 128), 128, 256, 'a', sym=False)
carve((0, -128, 96, 128), 0, 256, 'gap', sym=False)
carve((96, -128, 352, 128), 128, 256, 'b', sym=False)
liquid((0, -128, 96, 128), 0, 64, 'bktex/lava_bk', sym=False)
buttress((0, -128, 32, 128), '-x', 0, 128, top_depth=16, solid=True, sym=False)
buttress((64, -128, 96, 128), '+x', 0, 128, top_depth=16, solid=True, sym=False)
player_start(-128, 0, 128, 0)
spawn(-128, -64, 128, 0, 's1', sym=False)
spawn(-128, 64, 128, 0, 's2', sym=False)
tele_pad(-192, 0, 128, 224, 0, 128, 0, sym=False)
"""
        _, res_ar_q2 = _check(layout_arena_q2, game='q2', mode='arena')
        self.assertEqual(res_ar_q2['traps'], [])
        self.assertEqual(res_ar_q2['problems'], [])

        # 5. Tall solid buttress rising above the jump arc (z1=256) in the gap still blocks jumping.
        layout_blocked = """
carve((-256, -128, 0, 128), 128, 384, 'start', sym=False)
carve((0, -128, 64, 128), 0, 384, 'gap', sym=False)
carve((64, -128, 448, 128), 128, 384, 'end', sym=False)
liquid((0, -128, 64, 128), 0, 64, '*lava1', sym=False)
buttress((0, -128, 32, 128), '-x', 0, 256, top_depth=0, solid=True, sym=False)
player_start(-128, 0, 128, 0)
trigger_changelevel((320, -32, 384, 32), 128, 224, 'e1m2')
"""
        _, res_blk = _check(layout_blocked, game='q1', mode='sp')
        self.assertTrue(any('unreachable' in p for p in res_blk['sp_problems']), res_blk['sp_problems'])

    def test_solid_tapered_buttress_jump_up_low_sloped_ledges(self):
        from _helpers import _dump_template_data, _load_template

        def _check(layout_src, *, game='q1', mode='arena', gravity=None):
            src = f'GAME = {game!r}\n' + layout_src
            d = _dump_template_data(_load_template('none', layout_src=src, items_src='', bounds='auto'))
            kw = {'quiet': True, 'game': game, 'mode': mode}
            if gravity is not None:
                kw['gravity'] = gravity
            return d, check.check_map(d, **kw)

        # 1. Pit with all four sides sloped: 20..40u jumpable in Q1 (16u-deep and 32u-deep at 40u),
        #    20..56u jumpable in Q2; 48u stays a trap in Q1 and 64u stays a trap in Q2.
        pit_cases = (
            ('q1', 20, 16, False),
            ('q1', 32, 16, False),
            ('q1', 40, 16, False),
            ('q1', 40, 32, False),
            ('q1', 48, 16, True),
            ('q1', 48, 32, True),
            ('q2', 32, 16, False),
            ('q2', 40, 32, False),
            ('q2', 48, 32, False),
            ('q2', 56, 32, False),
            ('q2', 64, 32, True),
        )
        for game, h, depth, expect_trap in pit_cases:
            layout_pit = f"""
carve((-256, -256, 256, 256), {h}, 256, 'rim', sym=False)
carve((-128, -128, 128, 128), 0, 256, 'pit', sym=False)
buttress((-128, -128, {-128 + depth}, 128), '-x', 0, {h}, top_depth=0, solid=True, sym=False)
buttress(({128 - depth}, -128, 128, 128), '+x', 0, {h}, top_depth=0, solid=True, sym=False)
buttress((-128, -128, 128, {-128 + depth}), '-y', 0, {h}, top_depth=0, solid=True, sym=False)
buttress((-128, {128 - depth}, 128, 128), '+y', 0, {h}, top_depth=0, solid=True, sym=False)
player_start(-192, 0, {h}, 0)
spawn(-192, -192, {h}, 0, 's1', sym=False)
spawn(192, 192, {h}, 0, 's2', sym=False)
"""
            _, res = _check(layout_pit, game=game, mode='arena')
            self.assertEqual(len(res['traps']) > 0, expect_trap, f'pit {game} h={h} d={depth}: {res["traps"]}')
            self.assertEqual(res['problems'], [], f'pit {game} h={h} d={depth}: {res["problems"]}')

        # 2. Single-player exit up a 20..40u sloped ledge (incl. 32u d=16 and 40u d=32) is reachable;
        #    48u stays unreachable.
        for h, depth, expect_ok in ((20, 16, True), (32, 16, True), (40, 32, True), (48, 32, False)):
            layout_ledge = f"""
carve((-256, -128, 0, 128), 0, 256, 'start', sym=False)
carve((0, -128, 256, 128), {h}, 256, 'end', sym=False)
buttress(({-depth}, -128, 0, 128), '+x', 0, {h}, top_depth=0, solid=True, sym=False)
player_start(-128, 0, 0, 0)
trigger_changelevel((128, -32, 192, 32), {h}, {h + 96}, 'e1m2')
"""
            _, res = _check(layout_ledge, game='q1', mode='sp')
            self.assertEqual(res['sp_problems'] == [], expect_ok, f'ledge h={h} d={depth}: {res["sp_problems"]}')

        # 3. Single-player exit behind a 24..40u sloped barrier (one side, both sides, or A-frame)
        #    is reachable; 48u stays unreachable.
        for h, expect_ok in ((24, True), (32, True), (40, True), (48, False)):
            variants = (
                f"fill((0, -128, 16, 128), 0, {h}, 'bar', sym=False)\n"
                f"buttress((-16, -128, 0, 128), '+x', 0, {h}, top_depth=0, solid=True, sym=False)",
                f"fill((0, -128, 16, 128), 0, {h}, 'bar', sym=False)\n"
                f"buttress((-16, -128, 0, 128), '+x', 0, {h}, top_depth=0, solid=True, sym=False)\n"
                f"buttress((16, -128, 32, 128), '-x', 0, {h}, top_depth=0, solid=True, sym=False)",
                f"buttress((-16, -128, 0, 128), '+x', 0, {h}, top_depth=0, solid=True, sym=False)\n"
                f"buttress((0, -128, 16, 128), '-x', 0, {h}, top_depth=0, solid=True, sym=False)",
            )
            if h >= 40:
                variants += (
                    f"buttress((-32, -128, 0, 128), '+x', 0, {h}, top_depth=0, solid=True, sym=False)\n"
                    f"buttress((0, -128, 32, 128), '-x', 0, {h}, top_depth=0, solid=True, sym=False)",
                )
            for idx, bt in enumerate(variants):
                layout_bar = f"""
carve((-256, -128, 256, 128), 0, 256, 'room', sym=False)
{bt}
player_start(-160, 0, 0, 0)
trigger_changelevel((128, -32, 192, 32), 0, 96, 'e1m2')
"""
                _, res = _check(layout_bar, game='q1', mode='sp')
                self.assertEqual(res['sp_problems'] == [], expect_ok, f'barrier h={h} v={idx}: {res["sp_problems"]}')

        # 4. Headroom & hull guards: low ceiling blocks climbing a 40u sloped ledge, a 16u trench
        #    behind a 32u sloped barrier stays unreachable, and multi-ridge sawtooths / sideways
        #    walks along a long buttress stay blocked.
        for ceil_z, expect_ok in ((88, False), (96, False), (112, True)):
            layout_ceil = f"""
carve((-256, -128, -32, 128), 0, {ceil_z}, 'start', sym=False)
carve((-32, -128, 0, 128), 0, 256, 'slope', sym=False)
carve((0, -128, 256, 128), 40, 256, 'end', sym=False)
buttress((-32, -128, 0, 128), '+x', 0, 40, top_depth=0, solid=True, sym=False)
player_start(-128, 0, 0, 0)
trigger_changelevel((128, -32, 192, 32), 40, 136, 'e1m2')
"""
            _, res = _check(layout_ceil, game='q1', mode='sp')
            self.assertEqual(res['sp_problems'] == [], expect_ok, f'ceil={ceil_z}: {res["sp_problems"]}')

        layout_trench = """
carve((-256, -128, 32, 128), 0, 256, 'room', sym=False)
buttress((0, -128, 16, 128), '-x', 0, 32, top_depth=0, solid=True, sym=False)
spawn(-128, -64, 0, 0, 's1', sym=False)
spawn(-128, 64, 0, 0, 's2', sym=False)
"""
        _, res_tr = _check(layout_trench)
        self.assertEqual(len(res_tr['env']['nodes'] - set(res_tr['env']['reach'])), 16)

        layout_saw = """
carve((-256, -128, 256, 128), 0, 256, 'room', sym=False)
buttress((-48, -128, -32, 128), '+x', 0, 32, top_depth=0, solid=True, sym=False)
buttress((-32, -128, -16, 128), '-x', 0, 32, top_depth=0, solid=True, sym=False)
buttress((-16, -128, 0, 128), '+x', 0, 32, top_depth=0, solid=True, sym=False)
buttress((0, -128, 16, 128), '-x', 0, 32, top_depth=0, solid=True, sym=False)
buttress((16, -128, 32, 128), '+x', 0, 32, top_depth=0, solid=True, sym=False)
buttress((32, -128, 48, 128), '-x', 0, 32, top_depth=0, solid=True, sym=False)
player_start(-160, 0, 0, 0)
trigger_changelevel((128, -32, 192, 32), 0, 96, 'e1m2')
"""
        _, res_saw = _check(layout_saw, game='q1', mode='sp')
        self.assertTrue(any('unreachable' in p for p in res_saw['sp_problems']), res_saw['sp_problems'])

        layout_side = """
carve((-256, -128, 256, 128), 0, 256, 'room', sym=False)
fill((-64, -128, 64, 0), 0, 256, 'w1', sym=False)
fill((-64, 16, 64, 128), 0, 256, 'w2', sym=False)
buttress((-64, 0, 64, 16), '-y', 0, 32, top_depth=0, solid=True, sym=False)
player_start(-160, 0, 0, 0)
trigger_changelevel((128, -32, 192, 32), 0, 96, 'e1m2')
"""
        _, res_side = _check(layout_side, game='q1', mode='sp')
        self.assertTrue(any('unreachable' in p for p in res_side['sp_problems']), res_side['sp_problems'])

        # 5. Mid-floor meeting a taller buttress whose front cell is <= z still jumps up to z=48,
        #    and custom gravity (400 / 1200) matches plain walls.
        for z_lo in (24, 28):
            layout_mid = f"""
carve((-256, -128, -32, 128), {z_lo}, 256, 'start', sym=False)
carve((-32, -128, 0, 128), 0, 256, 'slot', sym=False)
carve((0, -128, 256, 128), 48, 256, 'end', sym=False)
buttress((-32, -128, 0, 128), '+x', 0, 48, top_depth=0, solid=True, sym=False)
player_start(-128, 0, {z_lo}, 0)
trigger_changelevel((128, -32, 192, 32), 48, 144, 'e1m2')
"""
            _, res_mid = _check(layout_mid, game='q1', mode='sp')
            self.assertEqual(res_mid['sp_problems'], [], f'mid z_lo={z_lo}: {res_mid["sp_problems"]}')

        for g, h, depth, expect_ok in ((400, 64, 32, True), (1200, 24, 16, True), (1200, 32, 16, False)):
            layout_cg = f"""
carve((-256, -128, 0, 128), 0, 384, 'start', sym=False)
carve((0, -128, 256, 128), {h}, 384, 'end', sym=False)
buttress(({-depth}, -128, 0, 128), '+x', 0, {h}, top_depth=0, solid=True, sym=False)
player_start(-128, 0, 0, 0)
trigger_changelevel((128, -32, 192, 32), {h}, {h + 96}, 'e1m2')
"""
            _, res_cg = _check(layout_cg, game='q1', mode='sp', gravity=g)
            self.assertEqual(res_cg['sp_problems'] == [], expect_ok, f'g={g} h={h}: {res_cg["sp_problems"]}')

        # 6. Walking-only (r0) stays blocked on a 36u/32u slope (front zb=18 <= STEP) while jumping
        #    (reach) climbs it; 54u/48u (zb=18, 36, 54) stays blocked for both walking and jumping.
        layout_54 = """
carve((-256, -256, 0, 256), 54, 256, 'plat', sym=False)
carve((0, -256, 256, 256), 0, 256, 'pit', sym=False)
buttress((0, -256, 48, 256), '-x', 0, 54, top_depth=0, solid=True, sym=False)
spawn(128, -128, 0, 0, 's1', sym=False)
spawn(128, 128, 0, 0, 's2', sym=False)
"""
        _, res_54 = _check(layout_54)
        self.assertEqual({n[2] for n in res_54['env']['r0']}, {0})
        self.assertEqual({n[2] for n in res_54['env']['reach']}, {0})

        # 8. Intermediate hazards on buttress stand-in cells must block both _slide_down_buttress
        #    (lava waterfall over a 112u-deep slope wider than the 96u running jump, with dry
        #    floor past its foot) and _jump_up_buttress (lava-covered 40u sloped ledge where
        #    rise_hi=8 precludes gap-jumping, while the same dry ledge stays climbable).
        _, res_slide_lava = _check("""
carve((-256, -128, 0, 128), 192, 384, 'start', sym=False)
carve((0, -128, 384, 128), 0, 384, 'end', sym=False)
buttress((0, -128, 112, 128), '-x', 0, 192, top_depth=0, solid=True, sym=False)
liquid((0, -128, 112, 128), 0, 192, '*lava_bk', waterfall=True, sym=False)
player_start(-192, 0, 192, 0)
trigger_changelevel((256, -32, 320, 32), 0, 96, 'e1m2')
""", mode='sp')
        self.assertTrue(
            any('unreachable' in p for p in res_slide_lava['sp_problems']),
            res_slide_lava['sp_problems'],
        )

        for has_lava in (False, True):
            lava = "liquid((0, -128, 32, 128), 0, 40, '*lava_bk', waterfall=True, sym=False)" if has_lava else ''
            _, res_jump_lava = _check(f"""
carve((-256, -128, 32, 128), 0, 256, 'low', sym=False)
carve((32, -128, 256, 128), 40, 256, 'high', sym=False)
buttress((0, -128, 32, 128), '+x', 0, 40, top_depth=0, solid=True, sym=False)
{lava}
player_start(-192, 0, 0, 0)
trigger_changelevel((160, -32, 224, 32), 40, 136, 'e1m2')
""", mode='sp')
            self.assertEqual(
                any('unreachable' in p for p in res_jump_lava['sp_problems']),
                has_lava,
                f'has_lava={has_lava}: {res_jump_lava["sp_problems"]}',
            )

    def test_solid_tapered_buttress_swim_out_over_sloped_banks(self):
        from _helpers import _dump_template_data, _load_template

        def _check(layout_src, *, game='q1', mode='arena'):
            src = f'GAME = {game!r}\n' + layout_src
            d = _dump_template_data(_load_template('none', layout_src=src, items_src='', bounds='auto'))
            return check.check_map(d, quiet=True, game=game, mode=mode)

        # 1. Pool with all four banks sloped: swimmable out up to 32u below the lip (like plain
        #    walls), a trap at 40u; the submerged slope never adds floor cells of its own.
        for game, h, depth, top_depth, below, expect_trap in (
            ('q1', 128, 0, 0, 8, False),
            ('q1', 128, 16, 0, 8, False),
            ('q1', 128, 32, 0, 0, False),
            ('q1', 128, 32, 16, 8, False),
            ('q1', 192, 64, 0, 32, False),
            ('q2', 128, 32, 0, 8, False),
            ('q1', 128, 0, 0, 40, True),
            ('q1', 128, 32, 0, 40, True),
            ('q2', 128, 32, 0, 40, True),
        ):
            banks = '' if not depth else f"""
buttress((-192, -192, {-192 + depth}, 192), '-x', 0, {h}, top_depth={top_depth}, solid=True, sym=False)
buttress(({192 - depth}, -192, 192, 192), '+x', 0, {h}, top_depth={top_depth}, solid=True, sym=False)
buttress((-192, -192, 192, {-192 + depth}), '-y', 0, {h}, top_depth={top_depth}, solid=True, sym=False)
buttress((-192, {192 - depth}, 192, 192), '+y', 0, {h}, top_depth={top_depth}, solid=True, sym=False)
"""
            res = _check(f"""
carve((-384, -384, 384, 384), {h}, {h + 256}, 'rim', sym=False)
carve((-192, -192, 192, 192), 0, {h + 256}, 'pool', sym=False)
{banks}
liquid((-192, -192, 192, 192), 0, {h - below}, sym=False)
spawn(-288, -288, {h}, 90, 's1', sym=False)
spawn(288, 288, {h}, 270, 's2', sym=False)
""", game=game)
            label = f'pool {game} h={h} d={depth}/{top_depth} below={below}'
            self.assertEqual(len(res['traps']) > 0, expect_trap, f'{label}: {res["traps"]}')
            self.assertEqual(res['problems'], [], label)
            self.assertEqual({n[2] for n in res['env']['nodes']}, {0, h}, label)
            self.assertEqual(res['env']['nodes'] - set(res['env']['r0']), set(), label)

        # 2. Single-player moat between start and exit: 256u wide with a flat bed, 112u wide with a
        #    16u bed, and 128u wide with no flat bed at all (banks meet in a V). Dry V stays blocked.
        for width, depth, below, wet, expect_ok in (
            (256, 0, 8, True, True),
            (256, 32, 8, True, True),
            (256, 48, 32, True, True),
            (112, 48, 8, True, True),
            (128, 64, 8, True, True),
            (256, 32, 40, True, False),
            (128, 64, 40, True, False),
            (128, 64, 8, False, False),
        ):
            banks = '' if not depth else f"""
buttress((0, -128, {depth}, 128), '-x', 0, 128, top_depth=0, solid=True, sym=False)
buttress(({width - depth}, -128, {width}, 128), '+x', 0, 128, top_depth=0, solid=True, sym=False)
"""
            water = f'liquid((0, -128, {width}, 128), 0, {128 - below}, sym=False)' if wet else ''
            res = _check(f"""
carve((-256, -128, 0, 128), 128, 384, 'start', sym=False)
carve((0, -128, {width}, 128), 0, 384, 'moat', sym=False)
carve(({width}, -128, {width + 256}, 128), 128, 384, 'end', sym=False)
{banks}
{water}
player_start(-128, 0, 128, 0)
trigger_changelevel(({width + 160}, -32, {width + 224}, 32), 128, 224, 'e1m2')
""", mode='sp')
            self.assertEqual(res['sp_problems'] == [], expect_ok,
                             f'moat w={width} d={depth} below={below} wet={wet}: {res["sp_problems"]}')

        # 3. Stale w_top / z_max must not carry across a dam into a dry or lava-filled V-chasm,
        #    and swimming must respect buttress axis orientation (no sideways traversal along a
        #    perpendicular dry wall buttress from water at one end).
        for has_lava in (False, True):
            lava = "liquid((16, -128, 272, 128), 0, 128, '*lava_bk', sym=False)" if has_lava else ''
            res_chasm = _check(f"""
carve((-384, -128, -256, 128), 176, 384, 'start_ledge', sym=False)
carve((-256, -128, 0, 128), 0, 384, 'pool', sym=False)
liquid((-256, -128, 0, 128), 0, 176, '*water_bk', sym=False)
carve((0, -128, 16, 128), 176, 384, 'dam_top', sym=False)
buttress((-64, -128, 16, 128), '+x', 0, 200, top_depth=0, solid=True, sym=False)
carve((16, -128, 272, 128), 0, 384, 'chasm', sym=False)
buttress((16, -128, 144, 128), '-x', 0, 200, top_depth=0, solid=True, sym=False)
buttress((144, -128, 272, 128), '+x', 0, 200, top_depth=0, solid=True, sym=False)
{lava}
carve((272, -128, 512, 128), 200, 384, 'exit', sym=False)
player_start(-320, 0, 176, 0)
trigger_changelevel((384, -32, 448, 32), 200, 296, 'e1m2')
""", mode='sp')
            self.assertEqual(res_chasm['uncontained_liquids'], [], f'has_lava={has_lava}')
            self.assertTrue(
                any('unreachable' in p for p in res_chasm['sp_problems']),
                f'has_lava={has_lava}: {res_chasm["sp_problems"]}',
            )

        # Sideways along a dry north-wall buttress from a water pool at its west end to an exit
        # ledge at its east end: perpendicular buttress axis must block swimming along the face.
        res_sideways = _check("""
carve((-256, -128, -128, 128), 128, 384, 'start', sym=False)
carve((-128, -128, 0, 128), 0, 384, 'pool', sym=False)
liquid((-128, -128, 0, 128), 0, 120, '*water_bk', sym=False)
carve((0, 0, 128, 128), 0, 384, 'pit', sym=False)
buttress((0, 80, 128, 128), '+y', 0, 128, top_depth=0, solid=True, sym=False)
carve((128, 0, 256, 128), 128, 384, 'exit', sym=False)
player_start(-192, 0, 128, 0)
trigger_changelevel((176, 32, 224, 96), 128, 224, 'e1m2')
""", mode='sp')
        self.assertTrue(
            any('unreachable' in p for p in res_sideways['sp_problems']),
            res_sideways['sp_problems'],
        )

        # 4. Flooded canal joining two pools with sloped sides and no flat bed: players swim down
        #    the canal perpendicular to the side buttress normals (Q1 & Q2, SP & arena, water 8u
        #    or 24u below the ledge), while lava-filled, too-low-water, and dry canals stay blocked.
        for width, depth, below, liq, mode, game, expect_ok in (
            (64, 0, 8, '*water_bk', 'sp', 'q1', True),
            (64, 16, 8, '*water_bk', 'sp', 'q1', True),
            (64, 32, 8, '*water_bk', 'sp', 'q1', True),
            (64, 32, 24, '*water_bk', 'sp', 'q1', True),
            (96, 48, 8, '*water_bk', 'sp', 'q1', True),
            (128, 64, 8, '*water_bk', 'sp', 'q1', True),
            (128, 64, 24, '*water_bk', 'sp', 'q1', True),
            (64, 32, 8, '*water_bk', 'arena', 'q1', True),
            (64, 32, 8, 'bktex/water_bk', 'arena', 'q2', True),
            (64, 32, 8, '*lava_bk', 'sp', 'q1', False),
            (64, 32, 40, '*water_bk', 'sp', 'q1', False),
            (64, 32, 8, None, 'sp', 'q1', False),
        ):
            hy = width // 2
            banks = '' if not depth else f"""
buttress((-128, -{hy}, 128, {-hy + depth}), '-y', 0, 128, top_depth=0, solid=True, sym=False)
buttress((-128, {hy - depth}, 128, {hy}), '+y', 0, 128, top_depth=0, solid=True, sym=False)
"""
            water = '' if liq is None else f"""
liquid((-384, -128, -128, 128), 0, {128 - below}, {liq!r}, sym=False)
liquid((-128, -{hy}, 128, {hy}), 0, {128 - below}, {liq!r}, sym=False)
liquid((128, -128, 384, 128), 0, {128 - below}, {liq!r}, sym=False)
"""
            ents = (
                """
player_start(-448, 0, 128, 0)
trigger_changelevel((432, -32, 496, 32), 128, 224, 'e1m2')
""" if mode == 'sp' else """
spawn(-448, 0, 128, 0, 's1', sym=False)
spawn(448, 0, 128, 180, 's2', sym=False)
"""
            )
            res_canal = _check(f"""
carve((-512, -128, -384, 128), 128, 384, 'start_ledge', sym=False)
carve((-384, -128, -128, 128), 0, 384, 'pool1', sym=False)
carve((-128, -{hy}, 128, {hy}), 0, 384, 'canal', sym=False)
carve((128, -128, 384, 128), 0, 384, 'pool2', sym=False)
carve((384, -128, 512, 128), 128, 384, 'end_ledge', sym=False)
{banks}
{water}
{ents}
""", game=game, mode=mode)
            probs = res_canal['sp_problems'] if mode == 'sp' else res_canal['problems']
            label = f'canal w={width} d={depth} below={below} liq={liq} {mode}/{game}'
            self.assertEqual(probs == [], expect_ok, f'{label}: {probs}')
            if expect_ok:
                self.assertEqual(res_canal['traps'], [], f'{label}: {res_canal["traps"]}')

        # Dry ledge stepping directly into a flooded sloped canal (no flat entry pool) -> ok.
        res_direct_canal = _check("""
carve((-256, -128, -128, 128), 128, 384, 'start', sym=False)
carve((-128, -32, 128, 32), 0, 384, 'canal', sym=False)
buttress((-128, -32, 128, 0), '-y', 0, 128, top_depth=0, solid=True, sym=False)
buttress((-128, 0, 128, 32), '+y', 0, 128, top_depth=0, solid=True, sym=False)
liquid((-128, -32, 128, 32), 0, 120, '*water_bk', sym=False)
carve((128, -128, 256, 128), 128, 384, 'end', sym=False)
player_start(-192, 0, 128, 0)
trigger_changelevel((176, -32, 224, 32), 128, 224, 'e1m2')
""", mode='sp')
        self.assertEqual(res_direct_canal['sp_problems'], [], res_direct_canal['sp_problems'])

    def test_push_volume_into_steep_solid_buttress_slides_to_floor(self):
        from _helpers import _dump_template_data, _load_template

        def _check(layout_src, *, game='q1', mode='arena'):
            src = f'GAME = {game!r}\n' + layout_src
            d = _dump_template_data(_load_template('none', layout_src=src, items_src='', bounds='auto'))
            return check.check_map(d, quiet=True, game=game, mode=mode)

        # A launch over a lava pit into a steep battered wall slides down to the floor at its foot,
        # like a plain wall. At 450 u/s the player lands short of the wall; faster launches hit it.
        for h, depth, pit, speed in (
            (240, 0, 256, 650),
            (240, 32, 256, 450),
            (240, 32, 256, 650),
            (240, 64, 256, 750),
            (192, 32, 192, 850),
            (320, 64, 320, 850),
        ):
            x1 = 320 + pit
            wall = '' if not depth else (
                f"buttress(({x1 - depth}, -128, {x1}, 128), '+x', 0, {h}, top_depth=0, solid=True, sym=False)")
            res = _check(f"""
carve((-256, -128, {x1}, 128), 0, 384, 'room', sym=False)
carve((128, -128, {128 + pit}, 128), -128, 384, 'pit', sym=False)
liquid((128, -128, {128 + pit}, 128), -128, -64, '*lava1', sym=False)
{wall}
push_volume((64, -64, 128, 64), 0, 64, (-45, 0), {speed}, sym=False)
player_start(-200, 0, 0, 0)
trigger_changelevel(({x1 - depth - 48}, 80, {x1 - depth - 16}, 120), 0, 96, 'e1m2')
""", mode='sp')
            self.assertEqual(res['sp_problems'], [], f'wall h={h} d={depth} pit={pit} speed={speed}')

        # When a push hits a steep buttress whose foot is blocked (e.g. an impassable 16u-wide
        # trench between two buttresses within 96u below), _push_land_near must return None rather
        # than falling back to the adjacent lower floor cell.
        res_trench = _check("""
carve((-256, -128, 384, 128), 0, 384, 'room', sym=False)
carve((128, -128, 384, 128), -128, 384, 'pit', sym=False)
liquid((128, -128, 320, 128), -128, 32, '*lava1', sym=False)
fill((320, -128, 384, 128), -128, 16, 'base', sym=False)
buttress((320, -128, 336, 128), '-x', 16, 96, top_depth=0, solid=True, sym=False)
buttress((352, -128, 384, 128), '+x', 16, 176, top_depth=0, solid=True, sym=False)
carve((336, 128, 384, 256), 16, 256, 'exit_room', sym=False)
push_volume((64, -64, 128, 64), 0, 64, (-45, 0), 550, sym=False)
player_start(-200, 0, 0, 0)
trigger_changelevel((336, 160, 384, 224), 16, 112, 'e1m2')
""", mode='sp')
        self.assertTrue(
            any('unreachable' in p for p in res_trench['sp_problems']),
            res_trench['sp_problems'],
        )

    def test_solid_tapered_buttress_race_teleporters_on_slide_and_swim(self):
        from _helpers import _dump_template_data, _load_template

        def _check_race(layout_src):
            src = "MODE = 'race'\n" + layout_src
            d = _dump_template_data(_load_template('none', layout_src=src, items_src='', bounds='auto'))
            return check.check_map(d, quiet=True, mode='race')

        # 1. Floor-to-ceiling reset portal covering a steep buttress slide blocks start -> finish.
        res_reset = _check_race("""
carve((-256, -128, 0, 128), 128, 384, 'start', sym=False)
carve((0, -128, 256, 128), 0, 384, 'finish', sym=False)
buttress((0, -128, 48, 128), '-x', 0, 128, top_depth=0, solid=True, sym=False)
teleporter((0, -128, 48, 128), 0, -192, 0, 128, 0, height=256, sym=False)
spawn(-192, 0, 128, 0, 's1', sym=False)
race_route('main', [(-192, 0, 128, 0), (192, 0, 0, 0)])
""")
        self.assertTrue(
            any('segment' in p and 'unreachable' in p for p in res_reset['race_problems']),
            res_reset['race_problems'],
        )

        # 2. Mid-slope reset portal covering only the middle buttress cell (x=16..32) also blocks
        #    the slide (and a tall height blocks jumping over it too).
        res_mid = _check_race("""
carve((-256, -128, 0, 128), 128, 384, 'start', sym=False)
carve((0, -128, 256, 128), 0, 384, 'finish', sym=False)
buttress((0, -128, 48, 128), '-x', 0, 128, top_depth=0, solid=True, sym=False)
teleporter((16, -128, 32, 128), 0, -192, 0, 128, 0, height=256, sym=False)
spawn(-192, 0, 128, 0, 's1', sym=False)
race_route('main', [(-192, 0, 128, 0), (192, 0, 0, 0)])
""")
        self.assertTrue(
            any('segment' in p and 'unreachable' in p for p in res_mid['race_problems']),
            res_mid['race_problems'],
        )

        # 3. Forward portal covering the buttress slope redirects the player to an isolated finish.
        res_fwd = _check_race("""
carve((-256, -128, 0, 128), 128, 384, 'start', sym=False)
carve((0, -128, 256, 128), 0, 384, 'pit', sym=False)
buttress((0, -128, 48, 128), '-x', 0, 128, top_depth=0, solid=True, sym=False)
carve((384, -128, 640, 128), 128, 384, 'finish_room', sym=False)
teleporter((0, -128, 48, 128), 0, 448, 0, 128, 0, height=256, sym=False)
spawn(-192, 0, 128, 0, 's1', sym=False)
race_route('main', [(-192, 0, 128, 0), (576, 0, 128, 0)])
""")
        self.assertEqual(res_fwd['race_problems'], [], res_fwd['race_problems'])

        # 4. Elevated portal high above the slide (z=256..352) does not block sliding underneath.
        res_high = _check_race("""
carve((-256, -128, 0, 128), 128, 384, 'start', sym=False)
carve((0, -128, 256, 128), 0, 384, 'finish', sym=False)
buttress((0, -128, 48, 128), '-x', 0, 128, top_depth=0, solid=True, sym=False)
teleporter((0, -128, 48, 128), 256, -192, 0, 128, 0, height=96, sym=False)
spawn(-192, 0, 128, 0, 's1', sym=False)
race_route('main', [(-192, 0, 128, 0), (192, 0, 0, 0)])
""")
        self.assertFalse(
            any('segment' in p for p in res_high['race_problems']),
            res_high['race_problems'],
        )

        # 5. Reset portal covering a flooded sloped swim-out bank blocks start -> finish.
        res_swim = _check_race("""
carve((-256, -128, 0, 128), 0, 384, 'pool', sym=False)
liquid((-256, -128, 0, 128), 0, 120, '*water_bk', sym=False)
buttress((-48, -128, 0, 128), '+x', 0, 128, top_depth=0, solid=True, sym=False)
carve((0, -128, 256, 128), 128, 384, 'finish', sym=False)
teleporter((-48, -128, 0, 128), 0, -192, 0, 0, 0, height=256, sym=False)
spawn(-192, 0, 0, 0, 's1', sym=False)
race_route('main', [(-192, 0, 0, 0), (192, 0, 128, 0)])
""")
        self.assertTrue(
            any('segment' in p and 'unreachable' in p for p in res_swim['race_problems']),
            res_swim['race_problems'],
        )

        # 6. Reset portal spanning a flooded sloped canal (no flat bed) blocks swimming across it,
        #    while a forward portal on an unreachable sideways dry buttress cannot be triggered.
        res_canal_reset = _check_race("""
carve((-384, -128, -128, 128), 0, 384, 'pool1', sym=False)
carve((-128, -32, 128, 32), 0, 384, 'canal', sym=False)
carve((128, -128, 384, 128), 0, 384, 'pool2', sym=False)
buttress((-128, -32, 128, 0), '-y', 0, 128, top_depth=0, solid=True, sym=False)
buttress((-128, 0, 128, 32), '+y', 0, 128, top_depth=0, solid=True, sym=False)
liquid((-384, -128, -128, 128), 0, 120, '*water_bk', sym=False)
liquid((-128, -32, 128, 32), 0, 120, '*water_bk', sym=False)
liquid((128, -128, 384, 128), 0, 120, '*water_bk', sym=False)
teleporter((-16, -32, 16, 32), 0, -256, 0, 0, 0, height=256, sym=False)
spawn(-256, 0, 0, 0, 's1', sym=False)
race_route('main', [(-256, 0, 0, 0), (256, 0, 0, 0)])
""")
        self.assertTrue(
            any('segment' in p and 'unreachable' in p for p in res_canal_reset['race_problems']),
            res_canal_reset['race_problems'],
        )

        res_dry_side_fwd = _check_race("""
carve((-128, -128, 0, 128), 0, 384, 'pool', sym=False)
liquid((-128, -128, 0, 128), 0, 120, '*water_bk', sym=False)
carve((0, 0, 128, 128), 0, 384, 'pit', sym=False)
buttress((0, 80, 128, 128), '+y', 0, 128, top_depth=0, solid=True, sym=False)
carve((384, -128, 512, 128), 128, 384, 'finish_room', sym=False)
teleporter((0, 80, 64, 128), 64, 448, 0, 128, 0, height=128, sym=False)
spawn(-64, 0, 0, 0, 's1', sym=False)
race_route('main', [(-64, 0, 0, 0), (448, 0, 128, 0)])
""")
        self.assertTrue(
            any('segment' in p and 'unreachable' in p for p in res_dry_side_fwd['race_problems']),
            res_dry_side_fwd['race_problems'],
        )

    def test_check_panels_flags_sloped_ceil_flat_ceil_grid_solid_and_prism_clips(self):
        from _helpers import _dump_template_data, _load_template
        # 1. Valid panels: below flat ceiling, cleanly below a gable_ceil eave (despite coarse
        #    'ceil_slope' grid stand-in), clear of a nearby chamfer prism (despite 'diag' stand-in),
        #    and on an upper floor above a lower room's sloped ceiling -> 0 findings.
        ok_layout = """
carve((-256, -256, 256, 256), 0, 224, 'entry', sym=False)
gable_ceil((-256, -256, 256, 256), 'y', 160, 224, sym=False)
chamfer((-256, -256, 256, 256), 'ne', 64, 0, 224, sym=False)
carve((-256, -256, 256, 256), 256, 384, 'loft', sym=False)
spawn(0, 0, 0, 0, 's1', sym=False)
panel((-64, -256, 64, -252), 96, 144, 'sg_ok_eave', tex_px=128, sym=False)
panel((252, -64, 256, 64), 96, 176, 'sg_ok_gable', tex_px=128, sym=False)
panel((252, 128, 256, 188), 64, 144, 'sg_ok_near_chamfer', tex_px=128, sym=False)
panel((-64, -256, 64, -252), 272, 336, 'sg_ok_loft', tex_px=128, sym=False)
"""
        ns_ok = _load_template('none', layout_src=ok_layout, items_src='', bounds='auto')
        d_ok = _dump_template_data(ns_ok)
        self.assertEqual(check.check_panels(d_ok), [])
        self.assertEqual(check.check_map(d_ok, quiet=True)['panel_problems'], [])

        # 2. Clipped panels: gable eave burial (start v1 NIGHTMARE plaque / tdm_bellwell pattern),
        #    flat ceiling burial, and chamfer prism intersection (ca_cascade_b2 pattern).
        bad_layout = """
carve((-256, -256, 256, 256), 0, 224, 'entry', sym=False)
gable_ceil((-256, -256, 256, 256), 'y', 160, 224, sym=False)
chamfer((-256, -256, 256, 256), 'ne', 64, 0, 224, sym=False)
spawn(0, 0, 0, 0, 's1', sym=False)
panel((-64, -256, 64, -252), 120, 176, 'sg_night', tex_px=128, sym=False)
panel((-64, -256, 64, -252), 200, 240, 'sg_flat_clip', tex_px=128, sym=False)
panel((252, 176, 256, 224), 64, 144, 'sg_prism_clip', tex_px=128, sym=False)
"""
        ns_bad = _load_template('none', layout_src=bad_layout, items_src='', bounds='auto')
        d_bad = _dump_template_data(ns_bad)
        res_bad = check.check_map(d_bad, quiet=True)
        pp = res_bad['panel_problems']
        self.assertEqual(len(pp), 3, pp)
        self.assertTrue(any('sg_night' in m and 'clipped by sloped ceiling' in m for m in pp), pp)
        self.assertTrue(any('sg_flat_clip' in m and 'intersects grid solid' in m for m in pp), pp)
        self.assertTrue(any('sg_prism_clip' in m and 'clips prism' in m for m in pp), pp)

    def test_check_panels_requires_solid_wall_backing_unless_freestanding(self):
        from _helpers import _dump_template_data, _load_template
        # 1. Valid backed panels: grid solid wall, axis-aligned prism wall, and explicit freestanding=True.
        ok_layout = """
carve((-256, -256, 256, 256), 0, 256, 'hall', sym=False)
carve((-64, 256, 64, 384), 0, 192, 'north_door', door=True, sym=False)
prism([(96, -64), (112, -64), (112, 64), (96, 64)], 0, 256, 'pillar', sym=False)
spawn(0, 0, 0, 0, 's1', sym=False)
# Flush on north solid wall clear of the doorway (x=-224..-96)
panel((-224, 252, -96, 256), 64, 160, 'sg_wall', tex_px=128, sym=False)
# Flush on -x face of the prism pillar
panel((92, -48, 96, 48), 64, 160, 'sg_prism_backed', tex_px=128, sym=False)
# Intentional mid-air hanging banner with freestanding=True
panel((-48, -4, 48, 4), 128, 192, 'sg_hang', tex_px=128, sym=False, freestanding=True)
# Repeating wall panel with seamless=True (backed) and freestanding+seamless (unbacked)
panel((-224, -256, -96, -252), 0, 160, 'sg_gate_rep', tex_px=16, sym=False, seamless=True)
panel((-48, 60, 48, 64), 128, 192, 'sg_hang_rep', tex_px=16, sym=False, freestanding=True, seamless=True)
"""
        ns_ok = _load_template('none', layout_src=ok_layout, items_src='', bounds='auto')
        d_ok = _dump_template_data(ns_ok)
        self.assertEqual(check.check_panels(d_ok), [])
        self.assertEqual(check.check_map(d_ok, quiet=True)['panel_problems'], [])
        self.assertEqual(d_ok.get('decal_meta'), {'3': {'seamless': True}, '4': {'seamless': True}})
        # Verify freestanding=True panel serializes cleanly to Q1 and Q2 .map output.
        with tempfile.TemporaryDirectory() as td:
            q1_map = pathlib.Path(td) / 'panel_q1.map'
            ns_ok['write_map'](str(q1_map))
            self.assertIn('sg_hang', q1_map.read_text(encoding='utf-8'))
            ns_ok['GAME'] = 'q2'
            q2_map = pathlib.Path(td) / 'panel_q2.map'
            ns_ok['write_map'](str(q2_map))
            self.assertIn('sg_hang', q2_map.read_text(encoding='utf-8'))

        # 2. Unbacked panels: banner hanging across open doorway (tdm_gantry_b2 / tdm_triptych_b2),
        #    partial doorway overlap, floating mid-air banner without freestanding=True,
        #    and panel backed only by open sky.
        bad_layout = """
carve((-256, -256, 256, 256), 0, 256, 'hall', sym=False)
carve((-64, 256, 64, 384), 0, 192, 'north_door', door=True, sym=False)
carve((256, -128, 384, 128), 0, 192, 'sky_yard', sky=True, sym=False)
spawn(0, 0, 0, 0, 's1', sym=False)
panel((-48, 252, 48, 256), 64, 160, 'sg_full_door', tex_px=128, sym=False)
panel((-128, 252, 0, 256), 64, 160, 'sg_part_door', tex_px=128, sym=False)
panel((-48, -4, 48, 4), 128, 192, 'sg_float', tex_px=128, sym=False)
panel((252, -64, 256, 64), 192, 240, 'sg_sky_back', tex_px=128, sym=False)
"""
        ns_bad = _load_template('none', layout_src=bad_layout, items_src='', bounds='auto')
        d_bad = _dump_template_data(ns_bad)
        pp = check.check_map(d_bad, quiet=True)['panel_problems']
        self.assertEqual(len(pp), 4, pp)
        for name in ('sg_full_door', 'sg_part_door', 'sg_float', 'sg_sky_back'):
            self.assertTrue(
                any(name in m and 'lacks continuous solid wall backing' in m for m in pp),
                (name, pp),
            )

        # 3. freestanding=True still catches solid/ceiling clips.
        clip_layout = """
carve((-256, -256, 256, 256), 0, 192, 'hall', sym=False)
spawn(0, 0, 0, 0, 's1', sym=False)
panel((-48, -4, 48, 4), 160, 208, 'sg_hang_clip', tex_px=128, sym=False, freestanding=True)
"""
        ns_clip = _load_template('none', layout_src=clip_layout, items_src='', bounds='auto')
        pp_clip = check.check_panels(_dump_template_data(ns_clip))
        self.assertEqual(len(pp_clip), 1, pp_clip)
        self.assertIn('intersects grid solid', pp_clip[0])
        self.assertNotIn('wall backing', pp_clip[0])

    def test_check_liquids_detects_uncontained_vertical_faces_and_opt_outs(self):
        from _helpers import _dump_template_data, _load_template
        # 1. Sealed wall-to-wall basin (with solid island inside + adjacent coplanar same-kind pool) -> clean.
        ok_layout = """
carve((-256, -256, 256, 256), 0, 256, 'hall', sym=False)
carve((-192, -192, 192, 192), -64, 0, 'basin', sym=False)
fill((-64, -64, 64, 64), -64, 32, None, sym=False)   # solid island inside basin
liquid((-192, -192, 0, 192), -64, -16, '*water_bk', sym=False)
liquid((0, -192, 192, 192), -64, -16, '*water_bk', sym=False)
spawn(-224, 0, 0, 0, 's1', sym=False)
"""
        d_ok = _dump_template_data(_load_template('none', layout_src=ok_layout, items_src='', bounds='auto'))
        self.assertEqual(check.check_liquids(d_ok), [])
        self.assertEqual(check.check_map(d_ok, quiet=True)['uncontained_liquids'], [])

        # 2. Partial liquid stopping short of basin wall -> aquarium wall flagged on +x edge.
        bad_layout = """
carve((-256, -256, 256, 256), 0, 256, 'hall', sym=False)
carve((-192, -192, 192, 192), -64, 0, 'basin', sym=False)
liquid((-192, -192, 64, 192), -64, -16, '*water_bk', sym=False)
spawn(-224, 0, 0, 0, 's1', sym=False)
"""
        d_bad = _dump_template_data(_load_template('none', layout_src=bad_layout, items_src='', bounds='auto'))
        ul = check.check_map(d_bad, quiet=True)['uncontained_liquids']
        self.assertEqual(len(ul), 1, ul)
        self.assertIn('uncontained +x face', ul[0])
        self.assertIn('x=64', ul[0])

        # 3. Opt-out via open_sides (including symmetric copy rotation!) and waterfall=True.
        opt_layout = """
carve((-256, -256, 256, 256), -64, 256, 'hall', sym=False)
liquid((-256, -64, -128, 64), -64, 0, '*water_bk', sym=True, open_sides=('+x', '-y', '+y'))
liquid((-64, -64, 64, 64), 0, 64, '*water_bk', sym=False, waterfall=True)
spawn(-192, -192, -64, 0, 's1', sym=False)
"""
        d_opt = _dump_template_data(_load_template('rotate', layout_src=opt_layout, items_src='', bounds='auto'))
        self.assertEqual(check.check_liquids(d_opt), [])
        self.assertEqual(d_opt['liquid_meta']['0']['open_sides'], ['+x', '+y', '-y'])
        self.assertEqual(d_opt['liquid_meta']['1']['open_sides'], ['+y', '-x', '-y'])
        self.assertTrue(d_opt['liquid_meta']['2']['waterfall'])

    def test_arch_door_trim_upper_floor_protrusion_warned_and_flagged(self):
        from _helpers import _dump_template_data, _load_template
        # 1. arch_door(..., trim=True) with z1=144 (trim top 154 <= gallery floor 160) -> clean & silent.
        ok_layout = """
carve((-384, -256, -256, 256), 0, 256, 'wing', sym=False)
carve((-240, -256, 256, 256), 0, 320, 'spire', sym=False)
fill((-240, -192, -128, 192), 144, 160, 'bridge', sym=False)
arch_door((-256, -64, -240, 64), 'y', 0, 144, 'spire', arch_h=24, trim=True, sym=False)
spawn(0, 0, 0, 0, 's1', sym=False)
"""
        err_ok = io.StringIO()
        with contextlib.redirect_stderr(err_ok):
            ns_ok = _load_template('none', layout_src=ok_layout, items_src='', bounds='auto')
        self.assertEqual(err_ok.getvalue(), '')
        d_ok = _dump_template_data(ns_ok)
        self.assertEqual(len(d_ok['arch_trims']), 1)
        self.assertEqual(check.check_map(d_ok, quiet=True)['arch_trims'], [])

        # 2. z1=160 (trim top 170 > gallery floor 160): warns on stderr at call time AND check.py flags it.
        bad_layout = """
carve((-384, -256, -256, 256), 0, 256, 'wing', sym=False)
carve((-240, -256, 256, 256), 0, 320, 'spire', sym=False)
fill((-240, -192, -128, 192), 144, 160, 'bridge', sym=False)
arch_door((-256, -64, -240, 64), 'y', 0, 160, 'spire', arch_h=24, trim=True, sym=False)
spawn(0, 0, 0, 0, 's1', sym=False)
"""
        err_bad = io.StringIO()
        with contextlib.redirect_stderr(err_bad):
            ns_bad = _load_template('none', layout_src=bad_layout, items_src='', bounds='auto')
        self.assertIn('ring reaches z=169.9 (up to 170)', err_bad.getvalue())
        self.assertIn('protrudes above walkable floor z=160 (+9.9u)', err_bad.getvalue())
        res_bad = check.check_map(_dump_template_data(ns_bad), quiet=True)
        self.assertEqual(len(res_bad['arch_trims']), 1, res_bad['arch_trims'])
        self.assertIn('z=160 (+9.9u)', res_bad['arch_trims'][0])

        # Verify emitted .map ARCH_TRIMS brush geometry stays in sync with check_arch_trims()
        from _helpers import _build_and_dump, collide_cmp
        with tempfile.TemporaryDirectory() as td:
            mp_bad, _, _ = _build_and_dump(ns_bad, td, 'arch_trim_sync')
            trim_boxes = [
                (lo, hi)
                for brushes, cls in collide_cmp.entities(mp_bad.read_text(encoding='utf-8'))
                if cls == 'func_detail_illusionary'
                for br in brushes
                for lo, hi in [collide_cmp.parse_brush(br)[:2]]
                if float(lo[0]) >= -262.0 and float(hi[0]) <= -234.0
                and float(lo[1]) >= -76.0 and float(hi[1]) <= 76.0
            ]
        self.assertEqual(len(trim_boxes), 12)
        emitted_max_z = max(float(hi[2]) for _lo, hi in trim_boxes)
        self.assertAlmostEqual(emitted_max_z - 160.0, 9.9, delta=0.1)
        self.assertAlmostEqual(min(float(lo[0]) for lo, _hi in trim_boxes), -260.0, places=2)
        self.assertAlmostEqual(max(float(hi[0]) for _lo, hi in trim_boxes), -236.0, places=2)

        # 3. Call-order independence: gallery added AFTER arch_door(..., trim=True) gets no call-time
        #    note, but check.py is authoritative and still flags the protrusion.
        late_layout = """
carve((-384, -256, -256, 256), 0, 256, 'wing', sym=False)
carve((-240, -256, 256, 256), 0, 320, 'spire', sym=False)
arch_door((-256, -64, -240, 64), 'y', 0, 160, 'spire', arch_h=24, trim=True, sym=False)
fill((-240, -192, -128, 192), 144, 160, 'bridge', sym=False)
spawn(0, 0, 0, 0, 's1', sym=False)
"""
        err_late = io.StringIO()
        with contextlib.redirect_stderr(err_late):
            ns_late = _load_template('none', layout_src=late_layout, items_src='', bounds='auto')
        self.assertEqual(err_late.getvalue(), '')
        res_late = check.check_map(_dump_template_data(ns_late), quiet=True)
        self.assertEqual(len(res_late['arch_trims']), 1, res_late['arch_trims'])
        self.assertIn('z=160 (+9.9u)', res_late['arch_trims'][0])

        # 4. trim=False under the same z1=160 opening emits no arch_trims and stays clean.
        notrim_layout = bad_layout.replace('trim=True', 'trim=False')
        err_nt = io.StringIO()
        with contextlib.redirect_stderr(err_nt):
            ns_nt = _load_template('none', layout_src=notrim_layout, items_src='', bounds='auto')
        self.assertEqual(err_nt.getvalue(), '')
        self.assertEqual(check.check_map(_dump_template_data(ns_nt), quiet=True)['arch_trims'], [])


class TestSkyCurtains(unittest.TestCase):
    def test_ctf_lantern_b1_sky_curtain_lintel_and_parapet_cases(self):
        # 1. ctf_lantern_b1 repro: sky=True shoulder (z1=416) directly borders taller indoor Crown Ramp
        #    (z1=480, non-sky) AND taller outdoor ridge (z1=480, sky=True) -> both curtains caught.
        g = MiniGrid(-256, 256, 0, 512, bot=0, top=512)
        g.carve((-128, 128, 128, 256), 0, 416)            # shoulder (outdoor z1=416)
        g.fill((-128, 128, 128, 256), 416, 512, 'sky')
        g.carve((-128, 256, 128, 384), 0, 480)            # indoor Crown Ramp (z1=480, non-sky)
        g.carve((128, 128, 224, 256), 0, 480)             # taller outdoor ridge (z1=480, sky)
        g.fill((128, 128, 224, 256), 480, 512, 'sky')
        g.spawn(0, 192, 0, 's1')
        g.spawn(0, 320, 0, 's2')
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res = check.check_map(g.to_dict(), quiet=False)
        curtains = res['sky_curtains']
        self.assertEqual(len(curtains), 2, curtains)
        by_axis = {c['axis']: c for c in curtains}
        self.assertEqual(by_axis['y']['plane'], 256)
        self.assertEqual(by_axis['y']['facing'], '+y')
        self.assertEqual((by_axis['y']['z0'], by_axis['y']['z1']), (416, 480))
        self.assertFalse(by_axis['y']['adj_sky'])
        self.assertEqual(by_axis['x']['plane'], 128)
        self.assertEqual(by_axis['x']['facing'], '+x')
        self.assertTrue(by_axis['x']['adj_sky'])
        self.assertIn('SKY CURTAINS: 2 vertical sky step(s)', buf.getvalue())

        # 2. Separating shoulder from the taller rooms with a solid 16u lintel lip over z=416..480
        #    (or matching ceiling height z=480) eliminates the curtains cleanly.
        g_ok = MiniGrid(-256, 256, 0, 512, bot=0, top=512)
        g_ok.carve((-128, 128, 128, 240), 0, 416)
        g_ok.fill((-128, 128, 128, 240), 416, 512, 'sky')
        g_ok.carve((-128, 240, 128, 256), 0, 416)         # 16u solid non-sky lintel over 416..512
        g_ok.carve((-128, 256, 128, 384), 0, 480)
        g_ok.spawn(0, 192, 0, 's1')
        g_ok.spawn(0, 320, 0, 's2')
        buf_ok = io.StringIO()
        with contextlib.redirect_stdout(buf_ok):
            res_ok = check.check_map(g_ok.to_dict(), quiet=False)
        self.assertEqual(res_ok['sky_curtains'], [], res_ok['sky_curtains'])
        self.assertIn('sky curtains: none', buf_ok.getvalue())

        # 3. Legitimate perimeter skybox wall sitting on top of a solid parapet (no air beneath
        #    the sky segment) facing a sky-topped courtyard passes, while facing an indoor ceiling fails.
        g_para = MiniGrid(-192, 192, -192, 192, bot=0, top=512)
        g_para.carve((-128, 0, 128, 128), 0, 480)
        g_para.fill((-128, 0, 128, 128), 480, 512, 'sky')  # sky courtyard
        g_para.fill((-128, -32, 128, 0), 256, 512, 'sky')  # perimeter sky wall above solid parapet [0, 256]
        self.assertEqual(check.check_sky_curtains(g_para.to_dict()), [])

        g_para_in = MiniGrid(-192, 192, -192, 192, bot=0, top=512)
        g_para_in.carve((-128, 0, 128, 128), 0, 480)       # indoor non-sky ceiling at z=480
        g_para_in.fill((-128, -32, 128, 0), 256, 512, 'sky')
        bad_in = check.check_sky_curtains(g_para_in.to_dict())
        self.assertEqual(len(bad_in), 1, bad_in)
        self.assertFalse(bad_in[0]['adj_sky'])


class TestTeamSymmetry(unittest.TestCase):
    def _base_grid(self, sym='rotate'):
        g = MiniGrid(-256, 256, -128, 128, bot=0, top=256)
        g.carve((-224, -64, 224, 64), 0, 192)
        g.spawn(160, 0, 0, 's_b')
        g.spawn(-160, 0, 0, 's_r')
        d = g.to_dict()
        d['sym'] = sym
        d['team_spawns'] = [(160, 0, 0, 180, 2), (-160, 0, 0, 0, 1)]
        return d

    def _paint_theme(self, d, rect, th):
        C, XMIN, YMIN = d['C'], d['XMIN'], d['YMIN']
        for i in range((rect[0] - XMIN) // C, (rect[2] - XMIN) // C):
            for j in range((rect[1] - YMIN) // C, (rect[3] - YMIN) // C):
                d['theme'][i][j] = th

    def test_detects_team_pair_and_blue_red_doorway_and_room_leaks(self):
        # 1. Clean paired blue_flag / red_flag bases + neutral mid pass cleanly
        d = self._base_grid('rotate')
        d['team_pair'] = {'blue_flag': 'red_flag', 'red_flag': 'blue_flag'}
        self._paint_theme(d, (64, -64, 224, 64), 'blue_flag')
        self._paint_theme(d, (-224, -64, -64, 64), 'red_flag')
        self._paint_theme(d, (-64, -64, 64, 64), 'mid')
        buf_ok = io.StringIO()
        with contextlib.redirect_stdout(buf_ok):
            res_ok = check.check_map(d, quiet=False)
        self.assertEqual(res_ok['team_symmetry'], [])
        self.assertIn('team symmetry: clean', buf_ok.getvalue())

        # 2. Doorway-only leak (ctf_lantern_b2: theme grid clean on x < 0, but arch_door
        #    stamped 'blue_flag' into room_themes on the Red half) -> flagged!
        d['room_themes'] = [
            {'rect': [-96, -32, -64, 32], 'z0': 0, 'z1': 160, 'th': 'blue_flag', 'door': True, 'cells': 8},
        ]
        buf_bad = io.StringIO()
        with contextlib.redirect_stdout(buf_bad):
            res_bad = check.check_map(d, quiet=False)
        self.assertEqual(len(res_bad['team_symmetry']), 1, res_bad['team_symmetry'])
        self.assertIn('blue_flag', res_bad['team_symmetry'][0])
        self.assertIn('doorway', res_bad['team_symmetry'][0])
        self.assertIn('TEAM SYMMETRY: 1 cross-team theme leak(s):', buf_bad.getvalue())

        # 3. Custom non-blue/red team_pair ('corridor_b' / 'corridor_r') leaked onto wrong half
        d_custom = self._base_grid('mirror')
        d_custom['team_pair'] = {'corridor_b': 'corridor_r', 'corridor_r': 'corridor_b'}
        self._paint_theme(d_custom, (64, -64, 224, 64), 'corridor_b')
        self._paint_theme(d_custom, (-224, -64, -64, 64), 'corridor_r')
        d_custom['room_themes'] = [
            {'rect': [-128, -32, -96, 32], 'z0': 0, 'z1': 160, 'th': 'corridor_b', 'door': True, 'cells': 8},
        ]
        leaks_c = check.check_team_symmetry(d_custom)
        self.assertEqual(len(leaks_c), 1, leaks_c)
        self.assertIn('corridor_b', leaks_c[0])

        # 4. Unpaired blue*/red* leak (author forgot carve_pair completely, leaving 'red_keep' on both halves)
        d_unpaired = self._base_grid('rotate')
        self._paint_theme(d_unpaired, (64, -64, 224, 64), 'red_keep')
        self._paint_theme(d_unpaired, (-224, -64, -64, 64), 'red_keep')
        leaks_u = check.check_team_symmetry(d_unpaired)
        self.assertEqual(len(leaks_u), 1, leaks_u)
        self.assertIn("red theme 'red_keep' on blue half", leaks_u[0])

    def test_neutral_variant_names_reversed_halves_and_asymmetric_maps_avoid_false_positives(self):
        # 1. Neutral variant names like 'wall_b', 'redoubt', 'mid_b' across both halves -> zero findings
        d_neutral = self._base_grid('mirror')
        self._paint_theme(d_neutral, (0, -64, 224, 64), 'wall_b')
        self._paint_theme(d_neutral, (-224, -64, 0, 64), 'wall_b')
        d_neutral['room_themes'] = [
            {'rect': [-64, -32, -32, 32], 'z0': 0, 'z1': 160, 'th': 'redoubt', 'door': True, 'cells': 4},
            {'rect': [32, -32, 64, 32], 'z0': 0, 'z1': 160, 'th': 'redoubt', 'door': True, 'cells': 4},
        ]
        self.assertEqual(check.check_team_symmetry(d_neutral), [])

        # 2. Reversed team halves (Blue team 2 on x < 0, Red team 1 on x >= 0) -> clean when matching
        d_rev = self._base_grid('rotate')
        d_rev['team_spawns'] = [(-160, 0, 0, 0, 2), (160, 0, 0, 180, 1)]
        self._paint_theme(d_rev, (-224, -64, -64, 64), 'blue_keep')
        self._paint_theme(d_rev, (64, -64, 224, 64), 'red_keep')
        self.assertEqual(check.check_team_symmetry(d_rev), [])

        # 3. Asymmetric map (sym='none') with arbitrary theme placement -> skipped cleanly
        d_asym = self._base_grid('none')
        self._paint_theme(d_asym, (-224, -64, 224, 64), 'blue_flag')
        self.assertEqual(check.check_team_symmetry(d_asym), [])

        # 4. split_halves() twin convention ('red' on x >= 0, 'red_r' on x < 0, e.g. ctf_knot) -> clean
        d_split = self._base_grid('rotate')
        self._paint_theme(d_split, (64, -64, 224, 64), 'red')
        self._paint_theme(d_split, (-224, -64, -64, 64), 'red_r')
        self.assertEqual(check.check_team_symmetry(d_split), [])
        # Explicit team_pair still catches a real leak without duplicate split_halves findings
        d_split['team_pair'] = {'red': 'red_r', 'red_r': 'red'}
        d_split['room_themes'] = [
            {'rect': [-96, -32, -64, 32], 'z0': 0, 'z1': 160, 'th': 'red', 'door': True, 'cells': 8},
        ]
        leaks_sp = check.check_team_symmetry(d_split)
        self.assertEqual(len(leaks_sp), 1, leaks_sp)
        self.assertIn("theme 'red' (paired with 'red_r') leaked onto x < 0 half", leaks_sp[0])

    def test_split_halves_twins_flag_post_split_and_wrong_half_placements(self):
        # 1. Doorway (e.g. arch_door(..., 'red')) added after split_halves(['red']) -> 'red' on x < 0
        d_door = self._base_grid('rotate')
        self._paint_theme(d_door, (64, -64, 224, 64), 'red')
        self._paint_theme(d_door, (-224, -64, -64, 64), 'red_r')
        d_door['room_themes'] = [
            {'rect': [-96, -32, -64, 32], 'z0': 0, 'z1': 160, 'th': 'red', 'door': True, 'cells': 8},
        ]
        leaks_door = check.check_team_symmetry(d_door)
        self.assertEqual(len(leaks_door), 1, leaks_door)
        self.assertIn("split_halves theme 'red' (twin 'red_r') on x < 0 half", leaks_door[0])
        self.assertIn('doorway', leaks_door[0])

        # 2. Plain room carve with 'red' after split_halves(['red']) onto x < 0
        d_room = self._base_grid('rotate')
        self._paint_theme(d_room, (64, -64, 224, 64), 'red')
        self._paint_theme(d_room, (-224, -64, -64, 64), 'red_r')
        self._paint_theme(d_room, (-128, -32, -96, 32), 'red')
        leaks_room = check.check_team_symmetry(d_room)
        self.assertEqual(len(leaks_room), 1, leaks_room)
        self.assertIn("split_halves theme 'red' (twin 'red_r') on x < 0 half", leaks_room[0])

        # 3. 'blue_flag' in split_halves() carved onto x < 0 after the split (e.g. ctf_lantern)
        d_blue = self._base_grid('rotate')
        self._paint_theme(d_blue, (64, -64, 224, 64), 'blue_flag')
        self._paint_theme(d_blue, (-224, -64, -64, 64), 'blue_flag_r')
        self._paint_theme(d_blue, (-128, -32, -96, 32), 'blue_flag')
        leaks_blue = check.check_team_symmetry(d_blue)
        self.assertEqual(len(leaks_blue), 1, leaks_blue)
        self.assertIn("split_halves theme 'blue_flag' (twin 'blue_flag_r') on x < 0 half", leaks_blue[0])

        # 4. Hand-placed 'red_r' on x >= 0 when 'red' also exists
        d_hand = self._base_grid('rotate')
        self._paint_theme(d_hand, (64, -64, 224, 64), 'red')
        self._paint_theme(d_hand, (-224, -64, -64, 64), 'red_r')
        self._paint_theme(d_hand, (64, -32, 96, 32), 'red_r')
        leaks_hand = check.check_team_symmetry(d_hand)
        self.assertEqual(len(leaks_hand), 1, leaks_hand)
        self.assertIn("split_halves theme 'red_r' (twin 'red') on x >= 0 half", leaks_hand[0])


class TestVerticalOpenings(unittest.TestCase):
    def test_tdm_canal_water_overhang_pinch_and_raised_soffit_fix(self):
        # Repro of tdm_canal_b1: East GL (-48) <-> Canal water (-128 bed, -64 surface) under +8
        # Mid Weir soffit (160u wide, 56u clearance over -48 lip), plus open north bypass so
        # connectivity and traps are completely clean.
        def _build(soffit_z, inset_16=False):
            g = MiniGrid(-256, 256, -128, 256, bot=-160, top=192)
            # East GL floor at -48
            g.carve((0, -80, 192, 80), -48, 128)
            # Canal water basin: bed -128, water -128..-64, low soffit at soffit_z
            if inset_16:
                g.carve((-16, -80, 0, 80), -128, 128)
                g.carve((-192, -80, -16, 80), -128, soffit_z)
            else:
                g.carve((-192, -80, 0, 80), -128, soffit_z)
            g.liquid((-192, -80, 0, 80), -128, -64, '*water_bk')
            # Open north bypass connecting East GL (-48) to Canal west dry dock (-48) + swim-out well
            g.carve((-192, 80, -96, 144), -128, 128)
            g.liquid((-192, 80, -96, 144), -128, -64, '*water_bk')
            g.carve((-192, 144, 192, 208), -48, 128)
            g.carve((96, 80, 192, 144), -48, 128)
            g.spawn(128, 0, -48, 's_east')
            g.spawn(-144, 176, -48, 's_west')
            return g.to_dict()

        buf_bad = io.StringIO()
        with contextlib.redirect_stdout(buf_bad):
            res_bad = check.check_map(_build(8), quiet=False)
        self.assertEqual(res_bad['problems'], [], res_bad['problems'])
        self.assertEqual(res_bad['traps'], [], res_bad['traps'])
        vos = res_bad['vertical_openings']
        self.assertEqual(len(vos), 1, vos)
        self.assertEqual(vos[0]['kind'], 'overhang')
        self.assertEqual(vos[0]['clearance'], 56)
        self.assertEqual(vos[0]['span'], 160)
        self.assertEqual((vos[0]['x0'], vos[0]['z0'], vos[0]['z1']), (0, -48, 8))
        out_bad = buf_bad.getvalue()
        self.assertIn('DECEPTIVE VERTICAL OPENINGS:', out_bad)
        self.assertIn('raise headroom to >=64u or lower lintel/sill to <=36u', out_bad)

        # 16u-inset overhang still pinches the 32u player hull
        res_inset = check.check_map(_build(8, inset_16=True), quiet=True)
        self.assertEqual(len(res_inset['vertical_openings']), 1, res_inset['vertical_openings'])
        self.assertEqual(res_inset['vertical_openings'][0]['clearance'], 56)

        # Raising Mid Weir soffit to +24 (72u over -48) clears the deceptive opening
        buf_ok = io.StringIO()
        with contextlib.redirect_stdout(buf_ok):
            res_ok = check.check_map(_build(24), quiet=False)
        self.assertEqual(res_ok['vertical_openings'], [], res_ok['vertical_openings'])
        self.assertIn('vertical openings (38..56u): none', buf_ok.getvalue())

    def test_lintel_openings_and_non_deceptive_exemptions(self):
        def _two_rooms_with_opening(open_y0, open_y1, z0, z1, *, lava_under=False):
            g = MiniGrid(-256, 256, -128, 256, bot=-160, top=256)
            g.carve((-192, -80, -32, 80), 0, 192)
            g.carve((32, -80, 192, 80), 0, 192)
            # Open north bypass so both rooms are mutually reachable
            g.carve((-192, 128, 192, 208), 0, 192)
            g.carve((-192, 80, -96, 128), 0, 192)
            g.carve((96, 80, 192, 128), 0, 192)
            # Candidate vertical opening through the central 64u wall [-32, 32]
            g.carve((-32, open_y0, 32, open_y1), z0, z1)
            if lava_under:
                g.liquid((-32, open_y0, 32, open_y1), z0, z0 + 16, '*lava_bk')
            g.spawn(-128, 0, 0, 's1')
            g.spawn(128, 0, 0, 's2')
            return g.to_dict()

        # 1. 96u-wide, 48u-tall doorway lintel -> flagged
        res_48 = check.check_map(_two_rooms_with_opening(-48, 48, 0, 48), quiet=True)
        self.assertEqual(len(res_48['vertical_openings']), 1, res_48['vertical_openings'])
        self.assertEqual(res_48['vertical_openings'][0]['kind'], 'lintel')
        self.assertEqual(res_48['vertical_openings'][0]['clearance'], 48)
        self.assertEqual(res_48['vertical_openings'][0]['span'], 96)

        # 2. 32u sight/grenade window -> exempt
        self.assertEqual(check.check_map(_two_rooms_with_opening(-48, 48, 0, 32), quiet=True)['vertical_openings'], [])
        # 3. 64u passable opening -> exempt
        self.assertEqual(check.check_map(_two_rooms_with_opening(-48, 48, 0, 64), quiet=True)['vertical_openings'], [])
        # 4. Narrow 32u arrow slit (< 48u span) -> exempt
        self.assertEqual(check.check_map(_two_rooms_with_opening(-16, 16, 0, 48), quiet=True)['vertical_openings'], [])
        # 5. High clerestory window (z=96..144 above z=0 floor, > jump height) -> exempt
        self.assertEqual(check.check_map(_two_rooms_with_opening(-48, 48, 96, 144), quiet=True)['vertical_openings'], [])
        # 6. Lava-bottomed opening -> exempt
        self.assertEqual(
            check.check_map(_two_rooms_with_opening(-48, 48, 0, 48, lava_under=True), quiet=True)['vertical_openings'],
            [],
        )
        # 7. Quake 2 (28u crouch box) skips Q1 sub-hull vertical-opening warnings
        d_q2 = _two_rooms_with_opening(-48, 48, 0, 48)
        d_q2['game'] = 'q2'
        self.assertEqual(check.check_map(d_q2, game='q2', quiet=True)['vertical_openings'], [])


class TestCheckLiquids(unittest.TestCase):
    def test_liquid_kind_matches_collide_cmp_and_check_exec_is_standalone(self):
        import collide_cmp

        names = (
            '*lava1', '*LAVA_BK', '*slime0', '*SLIME_TOX',
            '*rv_lava', '*bk_lava', '*toxic_slime',
            '*water_bk', '*04water', '*',
            'lava_plain', 'sky1', 'clip', 'hint', '!water', '',
        )
        for name in names:
            with self.subTest(tex=name):
                cls = collide_cmp.face_class(name)
                expected = cls if cls in collide_cmp.LIQUID_TYPES else None
                self.assertEqual(check.liquid_kind(name), expected)
        self.assertIsNone(check.liquid_kind(None))

        # Scripts like examples/ctf_circuit/routes.py exec(open(.../check.py).read()) from
        # outside qmap/ without qmap/ on sys.path; check.py must stay stdlib-only and runnable.
        g = MiniGrid(-256, 256, -256, 256, bot=-128, top=320)
        g.carve((-192, -192, 192, 192), 0, 256)
        g.carve((-64, -64, 64, 64), -64, 256)
        g.liquid((-64, -64, 64, 64), -64, -16, '*water_bk')
        g.spawn(-128, 0, 0, 's1')
        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / 'exec_standalone.json'
            jp.write_text(json.dumps(g.to_dict()), encoding='utf-8')
            driver = (
                "import io, contextlib, sys\n"
                "json_path, check_py = sys.argv[1], sys.argv[2]\n"
                "sys.argv = ['check.py', json_path]\n"
                "ns = {}\n"
                "with contextlib.redirect_stdout(io.StringIO()):\n"
                "    exec(open(check_py, encoding='utf-8').read(), ns)\n"
                "assert 'numpy' not in sys.modules\n"
                "assert ns['liquid_kind']('*lava_bk') == 'lava'\n"
                "assert ns['liquid_kind']('*water_bk') == 'water'\n"
                "assert ns['_res']['problems'] == []\n"
                "assert ns['water_nodes']\n"
            )
            proc = subprocess.run(
                [sys.executable, '-I', '-S', '-c', driver, str(jp), str(QMAP_DIR / 'check.py')],
                cwd=td,
                capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)

    def test_lava_and_slime_pits_excluded_without_false_traps_and_bridge_above_walkable(self):
        # Room at z=0 with a -64 lava basin bridged by a solid walkway at z=0, plus a -64 slime basin
        g = MiniGrid(-512, 512, -384, 384, bot=-128, top=320)
        g.carve((-448, -320, 448, 320), 0, 256)
        # Sunken lava moat x in [-96, 96], y in [-256, 256], floor -64, lava -64..-16
        g.carve((-96, -256, 96, 256), -64, 256)
        g.liquid((-96, -256, 96, 256), -64, -16, '*lava_bk')
        # Solid bridge over the lava at z=-16..0 (walkable floor z=0 above lava)
        g.fill((-96, -64, 96, 64), -16, 0, 'bridge')
        # Sunken slime pit on the east side
        g.carve((256, -256, 384, -128), -64, 256)
        g.liquid((256, -256, 384, -128), -64, -16, '*slime_0')
        g.spawn(-320, 0, 0, 's1')
        g.spawn(224, 160, 0, 's2')
        res = check.check_map(g.to_dict(), quiet=True)
        self.assertEqual(res['problems'], [], res['problems'])
        self.assertEqual(res['traps'], [], res['traps'])
        # Confirm lava/slime floor cells at -64 were excluded from nodes, while bridge cells at 0 remain
        nodes = res['env']['nodes']
        self.assertFalse(any(n[2] == -64 for n in nodes))
        self.assertIn(((-32 - g.XMIN) // g.C, (0 - g.YMIN) // g.C, 0), nodes)

    def test_spawns_and_items_in_lava_or_deep_water_flagged(self):
        g = MiniGrid(-384, 384, -256, 256, bot=-128, top=320)
        g.carve((-320, -192, 320, 192), 0, 256)
        # Lava basin on the west, deep swimmable water pool on the east
        g.carve((-256, -128, -128, 128), -64, 256)
        g.liquid((-256, -128, -128, 128), -64, -16, '*lava_bk')
        g.carve((128, -128, 256, 128), -64, 256)
        g.liquid((128, -128, 256, 128), -64, -16, '*water_bk')
        g.spawn(0, 0, 0, 'dry')
        g.spawn(-192, -64, -64, 'in_lava')
        g.spawn(192, -64, -64, 'in_water')
        g.item('item_health', -192, 64, -64, 'bad_hp')
        g.item('item_health', 192, 64, -64, 'wet_hp')
        res = check.check_map(g.to_dict(), quiet=True)
        self.assertTrue(any('in_lava' in p and 'lava/slime' in p for p in res['problems']), res['problems'])
        self.assertTrue(any('in_water' in p and 'submerged in water' in p for p in res['problems']), res['problems'])
        self.assertTrue(any('bad_hp' in p for p in res['item_problems']), res['item_problems'])
        self.assertFalse(any('wet_hp' in p for p in res['item_problems']), res['item_problems'])

    def test_misnamed_lava_and_slime_liquid_textures_flagged(self):
        # qbsp reads only the prefix right after '*': *rv_lava and *toxic_slime silently compile as WATER,
        # and a liquid brush without leading '*' compiles as SOLID.
        for bad_tex, needle in (
            ('*rv_lava', 'compiles as WATER'),
            ('*bk_lava', 'compiles as WATER'),
            ('*toxic_slime', 'compiles as WATER'),
            ('lava_plain', "does not start with '*'"),
        ):
            with self.subTest(bad_tex=bad_tex):
                g = MiniGrid(-256, 256, -256, 256, bot=-128, top=320)
                g.carve((-192, -192, 192, 192), 0, 256)
                g.carve((-64, -64, 64, 64), -64, 256)
                g.liquid((-64, -64, 64, 64), -64, -16, bad_tex)
                g.spawn(-128, 0, 0, 's1')
                res = check.check_map(g.to_dict(), quiet=True)
                self.assertTrue(
                    any(bad_tex in p and needle in p for p in res['problems']),
                    res['problems'],
                )

        # Properly prefixed names (*lava_*, *slime_*, and non-hazard *rv_water) emit zero naming warnings
        for good_tex in ('*lava_bk', '*slime_0', '*rv_water'):
            with self.subTest(good_tex=good_tex):
                g = MiniGrid(-256, 256, -256, 256, bot=-128, top=320)
                g.carve((-192, -192, 192, 192), 0, 256)
                g.carve((-64, -64, 64, 64), -64, 256)
                g.liquid((-64, -64, 64, 64), -64, -16, good_tex)
                g.spawn(-128, 0, 0, 's1')
                res = check.check_map(g.to_dict(), quiet=True)
                self.assertEqual(res['problems'], [], res['problems'])

    def test_water_swim_out_connects_deep_pool_and_respects_lip_and_ceiling(self):
        # 1. Deep -96 water pool (waterline -16 -> 16u lip <= 32u) separating two spawns + underwater MH
        g = MiniGrid(-512, 512, -256, 256, bot=-192, top=320)
        g.carve((-448, -192, 448, 192), 0, 256)
        g.carve((-96, -192, 96, 192), -96, 256)
        g.liquid((-96, -192, 96, 192), -96, -16, '*water_bk')
        g.spawn(-320, 0, 0, 'west')
        g.spawn(320, 0, 0, 'east')
        g.item('item_health', 0, 0, -96, 'MH')
        res = check.check_map(g.to_dict(), quiet=True)
        self.assertEqual(res['problems'], [], res['problems'])
        self.assertEqual(res['traps'], [], res['traps'])
        self.assertEqual(res['item_problems'], [], res['item_problems'])
        self.assertEqual(res['pockets'], [], res['pockets'])

        # 2. Negative control: waterline at -48 (48u lip > 32u) cannot be swum out -> flagged as TRAP
        g_deep = MiniGrid(-512, 512, -256, 256, bot=-192, top=320)
        g_deep.carve((-448, -192, 448, 192), 0, 256)
        g_deep.carve((-96, -192, 96, 192), -128, 256)
        g_deep.liquid((-96, -192, 96, 192), -128, -48, '*water_bk')
        g_deep.spawn(-320, 0, 0, 'west')
        res_deep = check.check_map(g_deep.to_dict(), quiet=True)
        self.assertTrue(res_deep['traps'], 'waterline 48u below rim should be flagged as a trap')

        # 3. Flooded tunnel (-128..-16) directly under a ceiling (-16..0) must NOT swim through the ceiling to z=0
        g_ceil = MiniGrid(-512, 512, -256, 256, bot=-192, top=320)
        g_ceil.carve((-448, -192, 448, 192), 0, 256)
        # Drop-in shaft on west (-160..-96) into flooded dead-end tunnel (-96..96, ceiling -16)
        g_ceil.carve((-160, -96, -96, 96), -128, 256)
        g_ceil.carve((-96, -96, 96, 96), -128, -16)
        g_ceil.liquid((-96, -96, 96, 96), -128, -16, '*water_bk')
        g_ceil.spawn(-320, 0, 0, 'west')
        res_ceil = check.check_map(g_ceil.to_dict(), quiet=True)
        # West shaft has no water, tunnel has ceiling at -16 -> no swim-out up through the ceiling
        self.assertTrue(res_ceil['traps'], 'flooded tunnel under ceiling must not bypass ceiling into upper room')

        # 4. Swim-up shaft width: 64x64 shaft connects cleanly, whereas a 32-wide shaft (exact 32u
        #    player hull with zero margin) is rejected just like _neighbours_walk's step-up rule.
        for shaft_w, expect_ok in ((64, True), (32, False)):
            with self.subTest(shaft_w=shaft_w):
                g_sh = MiniGrid(-384, 384, -256, 256, bot=-192, top=320)
                # West upper room (-320..0) at z=0, east upper room (shaft_w..320) at z=0
                g_sh.carve((-320, -128, -64, 128), 0, 256)
                g_sh.carve((shaft_w, -128, 320, 128), 0, 256)
                # Lower flooded tunnel (-192..shaft_w) at z=-128..-64 connecting into vertical shaft (0..shaft_w)
                g_sh.carve((-192, -64, 0, 64), -128, 256)   # drop-in basin on west
                g_sh.carve((0, -64, shaft_w, 64), -128, 256)  # vertical shaft up to east room
                g_sh.fill((-64, -128, 0, 128), -64, 256)    # wall separating west room from shaft
                g_sh.liquid((-192, -64, shaft_w, 64), -128, -16, '*water_bk')
                g_sh.spawn(-256, 0, 0, 'west')
                g_sh.spawn(224, 0, 0, 'east')
                res_sh = check.check_map(g_sh.to_dict(), quiet=True)
                if expect_ok:
                    self.assertEqual(res_sh['problems'], [], res_sh['problems'])
                    self.assertEqual(res_sh['traps'], [], res_sh['traps'])
                else:
                    self.assertTrue(
                        any("from west cannot walk to: ['east']" in p for p in res_sh['problems']),
                        f'32-wide shaft should not connect west->east: {res_sh["problems"]}',
                    )

    def test_exact_56u_head_gap_rejected_and_waterjump_headroom_enforced(self):
        # 1. Exact 56u vertical tunnel (0..56) compiles solid in qbsp hull 1 -> impassable,
        #    while 57u (and 64u) connects cleanly.
        for ceil_z, expect_ok in ((56, False), (57, True), (64, True)):
            with self.subTest(tunnel_ceil=ceil_z):
                g = MiniGrid(-384, 384, -192, 192, bot=-128, top=256)
                g.carve((-320, -128, -64, 128), 0, 192)
                g.carve((64, -128, 320, 128), 0, 192)
                g.carve((-64, -64, 64, 64), 0, ceil_z)
                g.spawn(-192, 0, 0, 'west')
                g.spawn(192, 0, 0, 'east')
                res = check.check_map(g.to_dict(), quiet=True)
                if expect_ok:
                    self.assertEqual(res['problems'], [], res['problems'])
                else:
                    self.assertTrue(
                        any("from west cannot walk to: ['east']" in p for p in res['problems']),
                        f'exact 56u tunnel must block walk: {res["problems"]}',
                    )

        # 2. tdm_canal_b1 repro: East dry ledge at -48 meeting West canal (-128..-64 water)
        #    under a bridge underside at z_under:
        #    - z_under = +8 (56u above -48): blocks BOTH east->west drop AND west->east swim.
        #    - z_under = +9 (57u above -48): allows east->west drop, STILL blocks dry-lip
        #      west->east waterjump (< 64u headroom for PM_CheckWaterJump).
        #    - z_under = +16 (64u above -48): allows BOTH east->west drop AND west->east swim.
        for z_under, expect_ew, expect_we in (
            (8, False, False),
            (9, True, False),
            (16, True, True),
        ):
            with self.subTest(weir_underside=z_under):
                g = MiniGrid(-384, 384, -192, 192, bot=-192, top=256)
                g.carve((-320, -128, 0, 128), -128, 192)
                g.carve((0, -128, 320, 128), -48, 192)
                g.fill((-128, -128, 0, 128), z_under, 64)
                g.liquid((-320, -128, 0, 128), -128, -64, '*water_bk')
                g.spawn(-224, 0, -128, 'west')
                g.spawn(192, 0, -48, 'east')
                res = check.check_map(g.to_dict(), quiet=True)
                env = res['env']
                s_w = next(n for n in env['snodes'] if n[2] == -128)
                s_e = next(n for n in env['snodes'] if n[2] == -48)
                r_w = env['bfs'](s_w)
                r_e = env['bfs'](s_e)
                self.assertEqual(s_w in r_e, expect_ew, f'z_under={z_under} east->west')
                self.assertEqual(s_e in r_w, expect_we, f'z_under={z_under} west->east')

        # 3. Submerged swim-up ledge (ledge < water_top) uses strict > 56u clearance, NOT
        #    extra dry-lip waterjump headroom: 56u fails, 57u passes.
        for ceil_z, expect_ok in ((8, False), (9, True)):
            with self.subTest(submerged_ceil=ceil_z):
                g = MiniGrid(-384, 384, -192, 192, bot=-192, top=256)
                g.carve((-320, -128, 0, 128), -128, 192)
                g.carve((0, -128, 320, 128), -48, 192)
                g.fill((-128, -128, 0, 128), ceil_z, 64)
                g.liquid((-320, -128, 0, 128), -128, 0, '*water_bk')
                g.spawn(-224, 0, -128, 'west')
                g.spawn(192, 0, -48, 'east')
                res = check.check_map(g.to_dict(), quiet=True)
                env = res['env']
                s_w = next(n for n in env['snodes'] if n[2] == -128)
                s_e = next(n for n in env['snodes'] if n[2] == -48)
                self.assertEqual(s_e in env['bfs'](s_w), expect_ok, f'ceil_z={ceil_z}')

        # 4. stair_feet and diag_ramps ends reject exact 56u ceiling and pass at 57u.
        for ceil_z, expect_ok in ((56, False), (57, True)):
            with self.subTest(foot_ceil=ceil_z):
                g = MiniGrid(-256, 256, -192, 192, bot=-128, top=256)
                g.carve((-192, -128, 192, 128), 0, ceil_z)
                g.spawn(-128, 0, 0, 's1')
                d = g.to_dict()
                d['feet'] = [[(-64, -32, -32, 32), 0]]
                d['diag_ramps'] = [[0, 0, 64, 64, 64, 0, 0, False, None, False, None]]
                res = check.check_map(d, quiet=True)
                if expect_ok:
                    self.assertEqual(res['stair_feet'], [], res['stair_feet'])
                    self.assertEqual(res['diag_ramps'], [], res['diag_ramps'])
                else:
                    self.assertTrue(res['stair_feet'], 'exact 56u ceiling must fail stair_feet')
                    self.assertTrue(res['diag_ramps'], 'exact 56u ceiling must fail diag_ramps')

    def test_pick_spawns_and_pick_spawns_sym_skip_lava_and_water(self):
        # Symmetric map with a central water pool and outer lava pits so plenty of dry ground remains
        g = MiniGrid(-768, 768, -512, 512, bot=-128, top=320)
        g.carve((-704, -448, 704, 448), 0, 256)
        # Central water pool on z=0 floor (water 0..48) and sunken lava pools on both halves
        g.liquid((-192, -192, 192, 192), 0, 48, '*water_bk')
        g.carve((256, -128, 448, 128), -64, 256)
        g.liquid((256, -128, 448, 128), -64, -16, '*lava_bk')
        g.carve((-448, -128, -256, 128), -64, 256)
        g.liquid((-448, -128, -256, 128), -64, -16, '*lava_bk')
        # Add sightline-blocking baffles on both halves so pick_spawns_sym finds >= 2 spawns on x > 64
        g.fill((-64, -448, 64, -224), 0, 256)
        g.fill((-64, 224, 64, 448), 0, 256)
        g.fill((448, -64, 640, 64), 0, 256)
        g.fill((-640, -64, -448, 64), 0, 256)
        g.spawn(-576, -320, 0, 'seed')

        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / 'liq.json'
            jp.write_text(json.dumps(g.to_dict()), encoding='utf-8')
            for script in ('pick_spawns.py', 'pick_spawns_sym.py'):
                with self.subTest(script=script):
                    proc = subprocess.run(
                        [sys.executable, str(QMAP_DIR / script), str(jp)],
                        capture_output=True, text=True, check=True,
                    )
                    coords = [
                        (int(m.group(1)), int(m.group(2)), int(m.group(3)))
                        for m in re.finditer(r'\((-?\d+),\s*(-?\d+),\s*(-?\d+),', proc.stdout)
                    ]
                    self.assertTrue(coords, proc.stdout)
                    for sx, sy, sz in coords:
                        # Must never pick lava (-64) or inside the water pool (-192..192, -192..192)
                        self.assertEqual(sz, 0, f'{script} picked non-dry z={sz} at ({sx},{sy})')
                        self.assertFalse(
                            -192 <= sx < 192 and -192 <= sy < 192,
                            f'{script} picked spawn inside water pool at ({sx},{sy},{sz})',
                        )


class TestLeftoverBlockoutTextures(unittest.TestCase):
    @staticmethod
    def _run_template(extra_src, *, q2=False):
        ns = {'__name__': 'template_bk_test'}
        if q2:
            ns['GAME'] = 'q2'
        for fname in ('_core.py', '_out.py'):
            p = REPO_ROOT / 'template' / fname
            exec(compile(p.read_text(encoding='utf-8'), str(p), 'exec'), ns)
        if q2:
            ns['GAME'] = 'q2'
        exec(compile(extra_src, '<test_layout>', 'exec'), ns)
        return ns['dump_data']()

    def test_blockout_and_tool_texture_classification(self):
        for bk in (
            'bk_tread', 'BK_BASE', 'bk_trim', 'bk_wlamp', 'bk_z0_wall', '*bk_tele',
            'sky_bk', '*water_bk', '*lava_bk', '*slime_bk',
            'bktex/bk_tread', 'mytheme/bk_trim', 'mytheme/water_bk', 'bktex/sky_bk',
        ):
            self.assertTrue(check.is_blockout_texture(bk), bk)
            self.assertFalse(check.is_tool_texture(bk), bk)

        for tool in ('clip', 'TRIGGER', 'skip', 'hint', 'hintskip', 'origin', 'bk_clip', 'mytheme/bk_clip', ''):
            self.assertTrue(check.is_tool_texture(tool), tool)
            self.assertFalse(check.is_blockout_texture(tool), tool)

        for custom in ('md_tread', 'md_mill_wall', '*water_md', 'sky_med', 'brick_bk', 'mytheme/floor_a'):
            self.assertFalse(check.is_blockout_texture(custom), custom)
            self.assertFalse(check.is_tool_texture(custom), custom)

    def test_pure_blockout_clean_visual_and_mixed_maps(self):
        import io
        from contextlib import redirect_stdout

        _run_template = self._run_template

        # 1. Pure blockout map -> zero blockout warnings
        d_bk = _run_template("""
carve((-256, -256, 256, 256), 0, 256, 'main', sym=False)
carve((-128, -128, 0, 0), -16, 256, 'main', sym=False)
plat((-128, -128, 0, 0), 0, 128, sym=False)
carve((128, -128, 224, 128), -64, 256, 'main', sym=False)
liquid((128, -128, 224, 128), -64, -16, sym=False)
spawn(-192, 0, 0, 0, 's1', sym=False)
""")
        buf_bk = io.StringIO()
        with redirect_stdout(buf_bk):
            res_bk = check.check_map(d_bk, quiet=False)
        self.assertEqual(res_bk['blockout_warnings'], [])
        self.assertNotIn('LEFTOVER BLOCKOUT TEXTURES', buf_bk.getvalue())

        # 2. Clean visual pass (including Q2 clip() using bk_clip) -> zero warnings
        clean_vis_src = """
TEXSET = 'custom'
EDGE_TEX = 'md_trim'
def textures(kind, th, role):
    return tuple(map_tex(t) for t in ('md_flr', 'md_ceil', 'md_wall'))
def fixture_tex(th):
    return map_tex('md_wlamp')
carve((-256, -256, 256, 256), 0, 256, 'main', sym=False)
carve((-128, -128, 0, 0), -16, 256, 'main', sym=False)
plat((-128, -128, 0, 0), 0, 128, tex='md_lift', sym=False)
carve((128, -128, 224, 128), -64, 256, 'main', sym=False)
liquid((128, -128, 224, 128), -64, -16, tex='*water_md', sym=False)
clip((-192, -64, -160, 64), 0, 32, sym=False)
spawn(-192, 128, 0, 0, 's1', sym=False)
"""
        for q2_flag in (False, True):
            with self.subTest(q2=q2_flag):
                d_vis = _run_template(clean_vis_src, q2=q2_flag)
                res_vis = check.check_map(d_vis, quiet=True)
                self.assertEqual(res_vis['blockout_warnings'], [], res_vis['blockout_warnings'])

        # 3. Visual pass with forgotten mover tex=, liquid tex=, EDGE_TEX, fixture_tex, panel & tele mat
        mixed_src = """
def textures(kind, th, role):
    return tuple(map_tex(t) for t in ('md_flr', 'md_ceil', 'md_wall'))
carve((-320, -256, 320, 256), 0, 256, 'main', sym=False)
carve((-128, -128, 0, 0), -16, 256, 'main', sym=False)
plat((-128, -128, 0, 0), 0, 128, sym=False)                 # forgot tex= -> bk_tread
carve((128, -128, 224, 128), -64, 256, 'main', sym=False)
liquid((128, -128, 224, 128), -64, -16, sym=False)          # forgot tex= -> *water_bk
panel((-320, -64, -316, 64), 32, 160, 'bk_panel', sym=False)
inlay((-256, -64, -192, 64), 0, 'bk_telemat', sym=False)
spawn(-224, 128, 0, 0, 's1', sym=False)
"""
        d_mix = _run_template(mixed_src)
        buf_mix = io.StringIO()
        with redirect_stdout(buf_mix):
            res_mix = check.check_map(d_mix, quiet=False)
        warns = res_mix['blockout_warnings']
        self.assertTrue(any('func_plat' in w and 'bk_tread' in w for w in warns), warns)
        self.assertTrue(any('liquid' in w and '*water_bk' in w for w in warns), warns)
        self.assertTrue(any('panel' in w and 'bk_panel' in w for w in warns), warns)
        self.assertTrue(any('EDGE_TEX' in w and 'bk_trim' in w for w in warns), warns)
        self.assertTrue(any('fixture_tex' in w and 'bk_wlamp' in w for w in warns), warns)
        self.assertTrue(any('inlays' in w and 'bk_telemat' in w for w in warns), warns)
        self.assertIn('LEFTOVER BLOCKOUT TEXTURES', buf_mix.getvalue())

        # 4. Legacy JSON without surface_textures still catches mixed movers/liquids/decals
        legacy = {
            'movers': [
                {'classname': 'func_door', 'rect': [0, 0, 64, 16], 'z0': 0, 'z1': 128, 'tex': 'md_door'},
                {'classname': 'func_plat', 'rect': [64, 0, 192, 128], 'z0': 112, 'z1': 128, 'tex': 'bk_tread'},
            ],
            'liquids': [[[0, 128, 64, 192], -64, -16, '*water_bk']],
            'decals': [[0, 0, 32, 4, 64, 96, 'bk_panel', 64]],
        }
        lwarns = check.check_blockout_textures(legacy)
        self.assertEqual(len(lwarns), 3, lwarns)
        self.assertTrue(any('func_plat' in w and 'bk_tread' in w for w in lwarns), lwarns)
        self.assertTrue(any('liquid' in w and '*water_bk' in w for w in lwarns), lwarns)
        self.assertTrue(any('panel' in w and 'bk_panel' in w for w in lwarns), lwarns)

    def test_arch_door_trim_leftover_blockout(self):
        # Custom visual pass with only an arch_door(trim=True) and EDGE_TEX left at default bk_trim
        base_src = """
def textures(kind, th, role):
    return tuple(map_tex(t) for t in ('md_flr', 'md_ceil', 'md_wall'))
def fixture_tex(th):
    return map_tex('md_wlamp')
carve((-256, -128, -32, 128), 0, 256, 'west', sym=False)
carve((32, -128, 256, 128), 0, 256, 'east', sym=False)
arch_door((-32, -64, 32, 64), 'y', 0, 144, 'west', trim=True, sym=False)
spawn(-160, 0, 0, 0, 's1', sym=False)
"""
        d_leftover = self._run_template(base_src)
        warns = check.check_blockout_textures(d_leftover)
        self.assertTrue(any('arch_door trim' in w and 'bk_trim' in w for w in warns), warns)

        d_clean = self._run_template("EDGE_TEX = 'md_trim'\n" + base_src)
        self.assertEqual(check.check_blockout_textures(d_clean), [])

    def test_stacked_storey_and_doorway_only_themes_leftover_blockout(self):
        # Lower storey ('cellar') overwritten in theme[][] by upper 'hall', plus a doorway-only theme
        stacked_src = """
EDGE_TEX = 'md_trim'
_orig_textures = textures
def textures(kind, th, role):
    if th == 'hall':
        return tuple(map_tex(t) for t in ('md_flr', 'md_ceil', 'md_wall'))
    return _orig_textures(kind, th, role)
def fixture_tex(th):
    return map_tex('md_wlamp')
carve((-192, -192, 192, 192), 0, 128, 'cellar', sym=False)
carve((-192, -192, 192, 192), 160, 320, 'hall', sym=False)
spawn(0, 0, 160, 0, 's1', sym=False)
"""
        d_stacked = self._run_template(stacked_src)
        warns_stacked = check.check_blockout_textures(d_stacked)
        self.assertTrue(any('world (textures())' in w and 'bk_' in w for w in warns_stacked), warns_stacked)

        doorway_src = """
EDGE_TEX = 'md_trim'
_orig_textures = textures
def textures(kind, th, role):
    if th in ('west', 'east'):
        return tuple(map_tex(t) for t in ('md_flr', 'md_ceil', 'md_wall'))
    return _orig_textures(kind, th, role)
def fixture_tex(th):
    return map_tex('md_wlamp')
carve((-256, -128, -32, 128), 0, 256, 'west', sym=False)
carve((32, -128, 256, 128), 0, 256, 'east', sym=False)
carve((-32, -64, 32, 64), 0, 128, 'archway', door=True, sym=False)
spawn(-160, 0, 0, 0, 's1', sym=False)
"""
        d_door = self._run_template(doorway_src)
        warns_door = check.check_blockout_textures(d_door)
        self.assertTrue(any('world (textures())' in w and 'bk_' in w for w in warns_door), warns_door)

        # Completely re-carved theme ('scrap' overwritten by 'hall') must NOT false-positive,
        # nor should a doorway theme completely covered by a room carve.
        recarved_src = """
EDGE_TEX = 'md_trim'
_orig_textures = textures
def textures(kind, th, role):
    if th == 'hall':
        return tuple(map_tex(t) for t in ('md_flr', 'md_ceil', 'md_wall'))
    return _orig_textures(kind, th, role)
def fixture_tex(th):
    return map_tex('md_wlamp')
carve((-192, -192, 192, 192), 0, 256, 'scrap', sym=False)
carve((-192, -192, 192, 192), 0, 128, 'archway', door=True, sym=False)
carve((-192, -192, 192, 192), 0, 256, 'hall', sym=False)
spawn(0, 0, 0, 0, 's1', sym=False)
"""
        self.assertEqual(check.check_blockout_textures(self._run_template(recarved_src)), [])

        # Partial re-carve where an upper storey of 'scrap' still survives above a slab IS caught.
        partial_src = """
EDGE_TEX = 'md_trim'
_orig_textures = textures
def textures(kind, th, role):
    if th == 'hall':
        return tuple(map_tex(t) for t in ('md_flr', 'md_ceil', 'md_wall'))
    return _orig_textures(kind, th, role)
def fixture_tex(th):
    return map_tex('md_wlamp')
carve((-192, -192, 192, 192), 0, 256, 'scrap', sym=False)
fill((-192, -192, 192, 192), 128, 144, None, sym=False)
carve((-192, -192, 192, 192), 0, 128, 'hall', sym=False)
spawn(0, 0, 0, 0, 's1', sym=False)
"""
        warns_partial = check.check_blockout_textures(self._run_template(partial_src))
        self.assertTrue(any('world (textures())' in w and 'bk_' in w for w in warns_partial), warns_partial)

    def test_active_wall_roles_band_wall_lo_glass(self):
        # Inactive band/wall_lo/glass/frame roles left at bk_* should NOT false-positive,
        # while activating TRIM_Z / ribbed band_offset, SPLIT_Z, or GLASS_Z catches leftover bk_*.
        header = """
EDGE_TEX = 'md_trim'
def fixture_tex(th):
    return map_tex('md_wlamp')
def textures(kind, th, role):
    if kind == 'wall':
        side = {
            'wall': 'md_wall', 'base': 'md_base', 'strp': 'md_strp', 'trim': 'md_trim',
            'band': 'bk_trim', 'wall_lo': 'bk_z0_wall', 'glass': 'bk_z1_wall', 'frame': 'bk_z2_wall',
        }[role]
        return tuple(map_tex(t) for t in ('md_flr', 'md_ceil', side))
    return tuple(map_tex(t) for t in ('md_flr', 'md_ceil', 'md_wall'))
"""
        body = """
carve((-192, -192, 192, 192), 0, 256, 'main', sym=False)
spawn(0, 0, 0, 0, 's1', sym=False)
"""
        # Default banded grammar without TRIM_Z / SPLIT_Z / GLASS_Z -> clean (no false positives)
        self.assertEqual(check.check_blockout_textures(self._run_template(header + body)), [])

        # WALL_GRAMMAR='ribbed' activates 'band' on tall (>=192u) rooms -> catches bk_trim
        d_ribbed = self._run_template(header + "WALL_GRAMMAR = 'ribbed'\n" + body)
        w_ribbed = check.check_blockout_textures(d_ribbed)
        self.assertTrue(any('world (textures())' in w and 'bk_trim' in w for w in w_ribbed), w_ribbed)

        # SPLIT_Z activates 'wall_lo' -> catches bk_z0_wall
        d_split = self._run_template(header + "SPLIT_Z['main'] = 128\n" + body)
        w_split = check.check_blockout_textures(d_split)
        self.assertTrue(any('world (textures())' in w and 'bk_z0_wall' in w for w in w_split), w_split)

        # GLASS_Z activates 'glass' -> catches bk_z1_wall
        d_glass = self._run_template(header + "GLASS_Z['main'] = 96\n" + body)
        w_glass = check.check_blockout_textures(d_glass)
        self.assertTrue(any('world (textures())' in w and 'bk_z1_wall' in w for w in w_glass), w_glass)


@unittest.skipUnless(HAS_NUMBA, 'numba required for vprofile tests')
class TestVprofileWaterSwim(unittest.TestCase):
    def test_vprofile_build_floor_graph_swims_out_of_deep_water_and_avoids_false_trap(self):
        # Room x in [0, 640], y in [0, 256], z in [-64, 256]:
        # West shelf x in [0, 224] at z=0, east shelf x in [416, 640] at z=0,
        # central basin x in [224, 416] floor z=-64 (64u lip > JUMP=44u).
        shelves = [
            (0, 0, -64, 224, 256, 0),
            (416, 0, -64, 640, 256, 0),
        ]
        spawns = [(96, 128, 24), (544, 128, 24)]
        extra_ents = [
            {'classname': 'item_health', 'spawnflags': '2', 'origin': '320 128 -64'},
        ]
        with tempfile.TemporaryDirectory() as td:
            # 1. With water filling [-64, 0] -> swim edges bridge the 64u basin, 0 traps, item reached
            bsp_wet = pathlib.Path(td) / 'wet_pool.bsp'
            _write_boxes_room_bsp(
                bsp_wet,
                bounds=(0, 0, -64, 640, 256, 256),
                solid_boxes=shelves,
                liquid_boxes=[((224, 0, -64, 416, 256, 0), -3)],
                spawns=spawns,
                extra_ents=extra_ents,
            )
            g_wet = vprofile.build_floor_graph(str(bsp_wet))
            self.assertGreater(g_wet['swim_edges'], 0)
            res_wet = vprofile.profile(str(bsp_wet), with_navigation=True)
            self.assertEqual(res_wet['_navigation']['swim_edges'], g_wet['swim_edges'])
            self.assertEqual(res_wet['_check']['trapped'], [], res_wet['_check']['trapped'])
            self.assertEqual(res_wet['_check']['spawn_pairs_cut'], [], res_wet['_check']['spawn_pairs_cut'])
            self.assertEqual(res_wet['_check']['items_unreached'], [], res_wet['_check']['items_unreached'])

            # 2. Negative control: identical dry 64u pit -> 0 swim edges, basin trapped, spawns cut
            bsp_dry = pathlib.Path(td) / 'dry_pit.bsp'
            _write_boxes_room_bsp(
                bsp_dry,
                bounds=(0, 0, -64, 640, 256, 256),
                solid_boxes=shelves,
                spawns=spawns,
            )
            g_dry = vprofile.build_floor_graph(str(bsp_dry))
            self.assertEqual(g_dry['swim_edges'], 0)
            res_dry = vprofile.profile(str(bsp_dry))
            self.assertTrue(res_dry['_check']['trapped'], 'dry 64u pit should still report a trap')
            self.assertTrue(res_dry['_check']['spawn_pairs_cut'], 'dry 64u pit should cut west/east spawns')

    def test_vprofile_waterjump_headroom_blocks_60u_dry_lip_and_allows_64u_and_submerged(self):
        # Water pool x in [224, 416] floor z=-64, water [-64, 0], dry ledges at z=0 on west/east.
        # Overhanging ceiling across pool + lips at z=ceil_z:
        # - ceil_z=60 (60u above dry lip z=0, >56u hull 1 but <64u waterjump headroom) -> 0 swim edges
        # - ceil_z=64 (64u above dry lip z=0) -> valid swim edges, 0 traps
        shelves = [
            (0, 0, -64, 224, 256, 0),
            (416, 0, -64, 640, 256, 0),
        ]
        spawns = [(96, 128, 24), (544, 128, 24)]
        with tempfile.TemporaryDirectory() as td:
            for ceil_z, expect_swim in ((60, False), (64, True)):
                with self.subTest(dry_lip_ceil=ceil_z):
                    bsp_p = pathlib.Path(td) / f'wj_{ceil_z}.bsp'
                    _write_boxes_room_bsp(
                        bsp_p,
                        bounds=(0, 0, -64, 640, 256, 256),
                        solid_boxes=shelves + [(192, 0, ceil_z, 448, 256, 256)],
                        liquid_boxes=[((224, 0, -64, 416, 256, 0), -3)],
                        spawns=spawns,
                    )
                    G = vprofile.build_floor_graph(str(bsp_p))
                    if expect_swim:
                        self.assertGreater(G['swim_edges'], 0, '64u headroom should allow waterjump swim-out')
                    else:
                        self.assertEqual(G['swim_edges'], 0, '60u headroom (< 64u) must block dry-lip waterjump')

            # Submerged ledge (z=-16 inside water [-64, 0]) under 60u headroom (ceil_z=44, 44-(-16)=60u)
            # does NOT trigger PM_CheckWaterJump and must still get swim edges.
            bsp_sub = pathlib.Path(td) / 'wj_submerged.bsp'
            _write_boxes_room_bsp(
                bsp_sub,
                bounds=(0, 0, -64, 640, 256, 256),
                solid_boxes=[
                    (0, 0, -64, 224, 256, -16),
                    (416, 0, -64, 640, 256, -16),
                    (192, 0, 44, 448, 256, 256),
                ],
                liquid_boxes=[((0, 0, -64, 640, 256, 0), -3)],
                spawns=[(96, 128, 8), (544, 128, 8)],
            )
            G_sub = vprofile.build_floor_graph(str(bsp_sub))
            self.assertGreater(G_sub['swim_edges'], 0, 'submerged 60u swim-up should not require dry-lip waterjump extra')

    def test_ctfprofile_does_not_duplicate_vprofile_swim_edges(self):
        import ctfprofile

        shelves = [
            (0, 0, -64, 224, 256, 0),
            (416, 0, -64, 640, 256, 0),
        ]
        spawns = [(96, 128, 24), (544, 128, 24)]
        extra_ents = [
            {'classname': 'item_flag_team1', 'origin': '64 128 24'},
            {'classname': 'item_flag_team2', 'origin': '576 128 24'},
            {'classname': 'info_player_team1', 'origin': '96 128 24'},
            {'classname': 'info_player_team2', 'origin': '544 128 24'},
        ]
        with tempfile.TemporaryDirectory() as td:
            bsp = pathlib.Path(td) / 'ctf_wet.bsp'
            _write_boxes_room_bsp(
                bsp,
                bounds=(0, 0, -64, 640, 256, 256),
                solid_boxes=shelves,
                liquid_boxes=[((224, 0, -64, 416, 256, 0), -3)],
                spawns=spawns,
                extra_ents=extra_ents,
            )
            g = vprofile.build_floor_graph(str(bsp))
            res = ctfprofile.ctf_profile(str(bsp), name='ctf_wet', with_hook=False)
            self.assertGreater(g['swim_edges'], 0)
            self.assertEqual(res['swim_edges'], g['swim_edges'])
            self.assertTrue(res['walk']['connected'])

    def test_vprofile_q1_deep_horizontal_dropoff_under_lintel_and_blocked(self):
        # Q1 BSP29 analog of a drop-in alcove under a low lintel:
        # Upper balcony x in [0, 128] at z=0 -> lava pit x in [128, 240] at z=-320 ->
        # recessed alcove x in [240, 384] at z=-256 under lintel z in [-128, 128].
        def _alcove_nodes(G, x_min=240.0, z_target=-256.0):
            return [
                n for n, (i, j, f) in enumerate(G['nodes'])
                if G['cxy'](i, j)[0] >= x_min and abs(f - z_target) < 2.0
            ]

        base_solids = [
            (0, 0, -320, 128, 192, 0),       # upper balcony
            (240, 0, -320, 384, 192, -256),  # lower alcove floor
            (240, 0, -128, 384, 192, 128),   # overhanging lintel above alcove
            (384, 0, -320, 512, 192, 128),   # east back wall
        ]
        lava = [((128, 0, -320, 240, 192, -304), -5)]
        spawns = [(64, 96, 24)]
        with tempfile.TemporaryDirectory() as td:
            # 1) Valid Q1 horizontal drop-off under -128 lintel
            p_ok = pathlib.Path(td) / 'q1_drop_ok.bsp'
            _write_boxes_room_bsp(
                p_ok, bounds=(0, 0, -320, 512, 192, 128),
                solid_boxes=base_solids, liquid_boxes=lava, spawns=spawns,
            )
            G_ok = vprofile.build_floor_graph(str(p_ok))
            alc_ok = _alcove_nodes(G_ok)
            self.assertTrue(alc_ok)
            self.assertTrue(
                any(G_ok['R'][n] for n in alc_ok),
                'Q1 deep horizontal drop-off under -128 lintel must reach lower z=-256 alcove',
            )

            # 2a) Blocked by low lintel clipping descending arc
            p_blk = pathlib.Path(td) / 'q1_drop_blocked.bsp'
            _write_boxes_room_bsp(
                p_blk, bounds=(0, 0, -320, 512, 192, 128),
                solid_boxes=base_solids + [(208, 0, -160, 240, 192, 128)],
                liquid_boxes=lava, spawns=spawns,
            )
            G_blk = vprofile.build_floor_graph(str(p_blk))
            self.assertFalse(
                any(G_blk['R'][n] for n in _alcove_nodes(G_blk)),
                'Q1 low lintel clipping descending arc must block the drop-off',
            )

            # 2b) Parabola vs straight-line discriminator: overhang bottom at z=-56 clears a straight
            # line from rim (x_off=136, z=0) to alcove (x=232, z=-256) by >30u, but clips the higher
            # v_z0=0 parabola f - u^2 * drop (head reaches z=-31 at x=192).
            p_parab = pathlib.Path(td) / 'q1_drop_parabola_lintel.bsp'
            _write_boxes_room_bsp(
                p_parab, bounds=(0, 0, -320, 512, 192, 128),
                solid_boxes=base_solids + [(208, 0, -56, 240, 192, 128)],
                liquid_boxes=lava, spawns=spawns,
            )
            G_parab = vprofile.build_floor_graph(str(p_parab))
            self.assertTrue(_alcove_nodes(G_parab))
            self.assertFalse(
                any(G_parab['R'][n] for n in _alcove_nodes(G_parab)),
                'Q1 overhang clearing a straight line but clipping the v_z0=0 parabola must block',
            )

            # 2c) Blocked by thin 8u mid-shaft wall (verifies swept hull-1 trace vs discrete samples)
            p_wall = pathlib.Path(td) / 'q1_drop_thin_wall.bsp'
            _write_boxes_room_bsp(
                p_wall, bounds=(0, 0, -320, 512, 192, 128),
                solid_boxes=base_solids + [(176, 0, -320, 184, 192, 128)],
                liquid_boxes=lava, spawns=spawns,
            )
            G_wall = vprofile.build_floor_graph(str(p_wall))
            self.assertFalse(
                any(G_wall['R'][n] for n in _alcove_nodes(G_wall)),
                'Q1 thin 8u mid-shaft wall must block the swept descending drop arc',
            )

            # 2d) Blocked by suspended mid-air lava volume in shaft above a dry lower alcove
            p_mid_lava = pathlib.Path(td) / 'q1_drop_mid_lava.bsp'
            _write_boxes_room_bsp(
                p_mid_lava, bounds=(0, 0, -320, 512, 192, 128),
                solid_boxes=base_solids,
                liquid_boxes=lava + [((160, 0, -128, 224, 192, -32), -5)],
                spawns=spawns,
            )
            G_mid_lava = vprofile.build_floor_graph(str(p_mid_lava))
            self.assertTrue(_alcove_nodes(G_mid_lava))
            self.assertFalse(
                any(G_mid_lava['R'][n] for n in _alcove_nodes(G_mid_lava)),
                'Q1 suspended mid-air lava in drop shaft must block drop onto dry alcove',
            )

            # 2e) Blocked by lethal trigger_hurt (dmg=200), allowed by non-lethal (dmg=20) & NOT_DEATHMATCH
            p_hurt = pathlib.Path(td) / 'q1_drop_lethal_hurt.bsp'
            _write_boxes_room_bsp(
                p_hurt, bounds=(0, 0, -320, 512, 192, 128),
                solid_boxes=base_solids, liquid_boxes=lava, spawns=spawns,
                extra_ents=[{'classname': 'trigger_hurt', 'model': '*1', 'dmg': '200'}],
                submodel_boxes=[(160, 0, -192, 224, 192, -64)],
            )
            G_hurt = vprofile.build_floor_graph(str(p_hurt))
            self.assertFalse(
                any(G_hurt['R'][n] for n in _alcove_nodes(G_hurt)),
                'Q1 lethal trigger_hurt in drop shaft must block horizontal drop-off edge',
            )
            p_hurt_nonlethal = pathlib.Path(td) / 'q1_drop_nonlethal_hurt.bsp'
            _write_boxes_room_bsp(
                p_hurt_nonlethal, bounds=(0, 0, -320, 512, 192, 128),
                solid_boxes=base_solids, liquid_boxes=lava, spawns=spawns,
                extra_ents=[{'classname': 'trigger_hurt', 'model': '*1', 'dmg': '20'}],
                submodel_boxes=[(160, 0, -192, 224, 192, -64)],
            )
            G_hurt_nonlethal = vprofile.build_floor_graph(str(p_hurt_nonlethal))
            self.assertTrue(
                any(G_hurt_nonlethal['R'][n] for n in _alcove_nodes(G_hurt_nonlethal)),
                'Q1 non-lethal trigger_hurt (dmg=20 < 100) must not block horizontal drop-off',
            )
            p_hurt_nodm = pathlib.Path(td) / 'q1_drop_nodm_hurt.bsp'
            _write_boxes_room_bsp(
                p_hurt_nodm, bounds=(0, 0, -320, 512, 192, 128),
                solid_boxes=base_solids, liquid_boxes=lava, spawns=spawns,
                extra_ents=[{'classname': 'trigger_hurt', 'model': '*1', 'dmg': '200', 'spawnflags': '2048'}],
                submodel_boxes=[(160, 0, -192, 224, 192, -64)],
            )
            G_hurt_nodm = vprofile.build_floor_graph(str(p_hurt_nodm))
            self.assertTrue(
                any(G_hurt_nodm['R'][n] for n in _alcove_nodes(G_hurt_nodm)),
                'Q1 NOT_DEATHMATCH trigger_hurt must not block arena horizontal drop-off',
            )

            # 3) Over-wide gap beyond QW drop physics (drop=256u, h>=256u > 220.8u)
            p_wide = pathlib.Path(td) / 'q1_drop_wide.bsp'
            _write_boxes_room_bsp(
                p_wide, bounds=(0, 0, -320, 512, 192, 128),
                solid_boxes=[(0, 0, -320, 128, 192, 0), (384, 0, -320, 512, 192, -256)],
                liquid_boxes=[((128, 0, -320, 384, 192, -304), -5)],
                spawns=spawns,
            )
            G_wide = vprofile.build_floor_graph(str(p_wide))
            wide_alc = _alcove_nodes(G_wide, x_min=384.0, z_target=-256.0)
            self.assertTrue(wide_alc)
            self.assertFalse(
                any(G_wide['R'][n] for n in wide_alc),
                'Q1 over-wide horizontal drop gap must remain unreachable',
            )

            # 4) Vertical drop exceeding ARENA_DROP_MAX (576u > 512u)
            p_deep = pathlib.Path(td) / 'q1_drop_deep.bsp'
            _write_boxes_room_bsp(
                p_deep, bounds=(0, 0, -640, 512, 192, 128),
                solid_boxes=[
                    (0, 0, -640, 128, 192, 0),
                    (240, 0, -640, 384, 192, -576),
                    (384, 0, -640, 512, 192, 128),
                ],
                liquid_boxes=[((128, 0, -640, 240, 192, -624), -5)],
                spawns=spawns,
            )
            G_deep = vprofile.build_floor_graph(str(p_deep))
            deep_alc = _alcove_nodes(G_deep, x_min=240.0, z_target=-576.0)
            self.assertTrue(deep_alc)
            self.assertFalse(
                any(G_deep['R'][n] for n in deep_alc),
                'Q1 drop exceeding ARENA_DROP_MAX (512u) must remain unreachable',
            )

    def test_vprofile_q1_drop_does_not_penetrate_hazard_floor_slab(self):
        # Verify adjacent 1-cell drops and running gap landings cannot pass through the solid slab
        # underneath an excluded slime (-4) or lava (-5) floor into a stacked dry room below,
        # while normal drops, drops onto dry bridges above lava, drops inside a lower room under
        # an overhead lava pool, and gap jumps over lava onto a far dry ledge all still work.
        def _nodes_in(G, x0, x1, z_target):
            return [
                n for n, (i, j, f) in enumerate(G['nodes'])
                if x0 <= G['cxy'](i, j)[0] <= x1 and abs(f - z_target) < 2.0
            ]

        with tempfile.TemporaryDirectory() as td:
            # 1) Stacked dry room (z=0..80) directly beneath lava (-5) and slime (-4) pools
            #    (solid pool floor slab z=80..96, liquid z=96..120), adjacent to dry rim z=128.
            for contents, tag in ((-5, 'lava'), (-4, 'slime')):
                p_blk = pathlib.Path(td) / f'q1_drop_{tag}_slab.bsp'
                _write_boxes_room_bsp(
                    p_blk,
                    bounds=(0, 0, 0, 256, 128, 256),
                    solid_boxes=[
                        (0, 0, 0, 112, 128, 128),    # west rim floor at z=128
                        (112, 0, 80, 256, 128, 96),  # solid slab separating pool from lower room
                    ],
                    liquid_boxes=[((112, 0, 96, 256, 128, 120), contents)],
                    spawns=[(48, 64, 152)],
                )
                G_blk = vprofile.build_floor_graph(str(p_blk))
                lower = _nodes_in(G_blk, 0, 256, 0.0)
                upper = _nodes_in(G_blk, 0, 256, 128.0)
                self.assertTrue(lower, f'{tag}: expected scanned lower dry room nodes')
                self.assertTrue(any(G_blk['R'][n] for n in upper), f'{tag}: upper rim must be reachable')
                lower_set = set(lower)
                cross = [
                    (u, v, k) for u in upper for v, _c, k in G_blk['adj'][u] if v in lower_set
                ]
                self.assertEqual(
                    cross, [],
                    f'{tag}: no edge may penetrate solid {tag} pool floor into lower room: {cross}',
                )
                self.assertFalse(
                    any(G_blk['R'][n] for n in lower),
                    f'{tag}: enclosed dry room beneath {tag} pool must stay unreachable',
                )

            # 1b) Flush lava pool (pool floor hf == rim f == 128, slab z=112..128) above a lower dry
            #     room extending beneath the rim slab so column x=120 has both the lower dry floor
            #     (z=0) and the flush lava floor (z=128) adjacent to the rim node at x=104.
            p_flush = pathlib.Path(td) / 'q1_drop_flush_lava_slab.bsp'
            _write_boxes_room_bsp(
                p_flush,
                bounds=(0, 0, 0, 256, 128, 256),
                solid_boxes=[
                    (0, 0, 112, 112, 128, 128),
                    (112, 0, 112, 256, 128, 128),
                ],
                liquid_boxes=[((112, 0, 128, 256, 128, 144), -5)],
                spawns=[(48, 64, 152)],
            )
            G_flush = vprofile.build_floor_graph(str(p_flush))
            lower_fl = _nodes_in(G_flush, 120, 248, 0.0)
            self.assertTrue(lower_fl)
            self.assertFalse(
                any(G_flush['R'][n] for n in lower_fl),
                'Flush lava pool slab (hf == f) must block drop into lower dry room',
            )

            # 1c) Deep flush lava pool (pool bottom 8u and 48u below rim z=128, lava surface at
            #     z=144 above rim feet probe, solid pool bottom slab above a closed lower dry room
            #     at z=0). On the lip column x=120, S0(120, y, 126) is still in lava, so a single
            #     probe 2u below hf would miss the deeper bottom slab and allow phantom drops into
            #     the room below (e1m7 pattern).
            for depth, slab_h in ((8, 2), (48, 16)):
                bot_z = 128 - depth
                p_deep_haz = pathlib.Path(td) / f'q1_drop_deep_flush_lava_{depth}.bsp'
                _write_boxes_room_bsp(
                    p_deep_haz,
                    bounds=(0, 0, 0, 256, 128, 256),
                    solid_boxes=[
                        (0, 0, 112, 112, 128, 128),                  # west rim slab z=112..128
                        (112, 0, bot_z - slab_h, 256, 128, bot_z),   # solid bottom slab of deep pool
                    ],
                    liquid_boxes=[((112, 0, bot_z, 256, 128, 144), -5)],
                    spawns=[(48, 64, 152)],
                )
                G_dh = vprofile.build_floor_graph(str(p_deep_haz))
                lower_dh = _nodes_in(G_dh, 0, 256, 0.0)
                self.assertTrue(lower_dh, f'depth={depth}: expected scanned lower dry room nodes')
                self.assertFalse(
                    any(G_dh['R'][n] for n in lower_dh),
                    f'Deep flush lava pool (depth={depth}u, slab={slab_h}u) must block drop into lower dry room',
                )

            # 2) Shallow lava trough (f=64, 64u wide x in [96, 160], slab z=60..64, lava z=64..72)
            #    above lower dry room (z=0..60, f - F[m] == 64 <= drop_lo) with far dry ledge at x>=160:
            #    neither 1-cell drop nor s=2 gap landing may enter lower room, while jumping over the
            #    lava trough onto the far dry ledge must still succeed.
            p_gap = pathlib.Path(td) / 'q1_gap_over_lava_slab.bsp'
            _write_boxes_room_bsp(
                p_gap,
                bounds=(0, 0, 0, 288, 128, 256),
                solid_boxes=[
                    (0, 0, 0, 96, 128, 64),       # west dry rim z=64
                    (96, 0, 60, 160, 128, 64),    # thin solid slab under 64u lava trough
                    (160, 0, 0, 288, 128, 64),    # east far dry ledge z=64
                ],
                liquid_boxes=[((96, 0, 64, 160, 128, 72), -5)],
                spawns=[(48, 64, 88)],
            )
            G_gap = vprofile.build_floor_graph(str(p_gap))
            lower_gap = _nodes_in(G_gap, 104, 152, 0.0)
            far_gap = _nodes_in(G_gap, 168, 280, 64.0)
            self.assertTrue(lower_gap, 'Expected scanned lower dry room under 64u lava trough')
            self.assertTrue(far_gap, 'Expected scanned far dry ledge across lava trough')
            self.assertFalse(
                any(G_gap['R'][n] for n in lower_gap),
                'Neither drop nor gap landing may penetrate shallow lava trough floor into room below',
            )
            self.assertTrue(
                any(G_gap['R'][n] for n in far_gap),
                'Gap jump over lava trough onto far dry ledge must still succeed',
            )

            # 3a) Positive control: removing the hazard slab restores normal open drop into lower room
            p_open = pathlib.Path(td) / 'q1_drop_open.bsp'
            _write_boxes_room_bsp(
                p_open,
                bounds=(0, 0, 0, 256, 128, 256),
                solid_boxes=[(0, 0, 0, 112, 128, 128)],
                spawns=[(48, 64, 152)],
            )
            G_open = vprofile.build_floor_graph(str(p_open))
            lower_open = _nodes_in(G_open, 0, 256, 0.0)
            self.assertTrue(lower_open)
            self.assertTrue(
                any(G_open['R'][n] for n in lower_open),
                'Normal open drop without hazard slab must still reach lower floor',
            )
            upper_open = _nodes_in(G_open, 0, 256, 128.0)
            lower_open_set = set(lower_open)
            self.assertTrue(
                any(
                    k == 'drop' and v in lower_open_set
                    and max(
                        abs(G_open['nodes'][v][0] - G_open['nodes'][u][0]),
                        abs(G_open['nodes'][v][1] - G_open['nodes'][u][1]),
                    ) == 1
                    for u in upper_open for v, _c, k in G_open['adj'][u]
                ),
                'Expected 1-cell drop edge into open lower floor',
            )

            # 3b) Positive control: dropping onto a dry bridge (z=96) above a lava pit (z=0..16)
            p_bridge = pathlib.Path(td) / 'q1_drop_bridge_over_lava.bsp'
            _write_boxes_room_bsp(
                p_bridge,
                bounds=(0, 0, 0, 256, 128, 288),
                solid_boxes=[
                    (0, 0, 0, 112, 128, 192),     # upper rim z=192
                    (112, 0, 80, 256, 128, 96),   # dry bridge z=96 over lava pit
                ],
                liquid_boxes=[((112, 0, 0, 256, 128, 16), -5)],
                spawns=[(48, 64, 216)],
            )
            G_br = vprofile.build_floor_graph(str(p_bridge))
            bridge_nodes = _nodes_in(G_br, 120, 248, 96.0)
            self.assertTrue(bridge_nodes)
            self.assertTrue(
                any(G_br['R'][n] for n in bridge_nodes),
                'Drop onto dry bridge above lava pit (hf < F[m]) must still succeed',
            )

            # 3c) Positive control: dropping inside lower room (z=48 -> z=0) under overhead lava pool (z=144)
            p_under = pathlib.Path(td) / 'q1_drop_under_overhead_lava.bsp'
            _write_boxes_room_bsp(
                p_under,
                bounds=(0, 0, 0, 256, 128, 256),
                solid_boxes=[
                    (0, 0, 0, 112, 128, 48),       # lower-room ledge z=48
                    (0, 0, 128, 256, 128, 144),    # overhead slab above lower room
                ],
                liquid_boxes=[((0, 0, 144, 256, 128, 160), -5)],
                spawns=[(48, 64, 72)],
            )
            G_un = vprofile.build_floor_graph(str(p_under))
            low_un = _nodes_in(G_un, 120, 248, 0.0)
            self.assertTrue(low_un)
            self.assertTrue(
                any(G_un['R'][n] for n in low_un),
                'Drop inside lower room beneath overhead lava pool (hf > f) must still succeed',
            )

            # 3d) Positive control: slab-free lava shaft hanging directly over a lower dry room
            #     (ctf5 Quad room pattern). The 32u hull catches the rim wall lip at x=120 inside
            #     lava, but there is no solid slab under (x=120, y) between the lip and lower floor
            #     so dropping through the lava shaft into the lower room must remain reachable.
            p_shaft = pathlib.Path(td) / 'q1_drop_lava_shaft_no_slab.bsp'
            _write_boxes_room_bsp(
                p_shaft,
                bounds=(0, 0, 0, 256, 128, 256),
                solid_boxes=[(0, 0, 112, 112, 128, 128)],
                liquid_boxes=[((112, 0, 96, 256, 128, 144), -5)],
                spawns=[(48, 64, 152)],
            )
            G_sh = vprofile.build_floor_graph(str(p_shaft))
            low_sh = _nodes_in(G_sh, 0, 256, 0.0)
            self.assertTrue(low_sh, 'Expected scanned lower room under slab-free lava shaft')
            self.assertTrue(
                any(G_sh['R'][n] for n in low_sh),
                'Slab-free lava shaft hanging over lower room must stay reachable via drop',
            )


@unittest.skipUnless(HAS_NUMBA, 'numba required for vprofile tests')
class TestVprofileSteepSlopes(unittest.TestCase):
    """Regression tests for CDEFG-232: normal.z < 0.7 steep slopes in vprofile.build_floor_graph()."""

    @staticmethod
    def _wedge_hull(x_foot, x_top, y0, y1, z0, z1):
        """Return (h0_faces, h1_faces) for a solid sloped wedge rising from (x_foot, z0) to (x_top, z1)."""
        x_lo, x_hi = min(float(x_foot), float(x_top)), max(float(x_foot), float(x_top))
        dx = float(x_top - x_foot)
        dz = float(z1 - z0)
        # Normal pointing out of the sloped face (+Z upward, toward x_foot):
        # dx > 0 -> (-dz, 0, +dx); dx < 0 -> (+dz, 0, -dx)
        if dx > 0.0:
            snx, snz = -dz, dx
        else:
            snx, snz = dz, -dx
        h0 = [
            (-1.0, 0.0, 0.0, -x_lo),
            (1.0, 0.0, 0.0, x_hi),
            (0.0, -1.0, 0.0, -float(y0)),
            (0.0, 1.0, 0.0, float(y1)),
            (0.0, 0.0, -1.0, -float(z0)),
            (0.0, 0.0, 1.0, float(z1)),
            (snx, 0.0, snz, snx * float(x_foot) + snz * float(z0)),
        ]
        return h0, _expand_inward_planes_hull1(h0)

    def _build_slope_pit(self, path, *, slope_run, height, spawns=None,
                         extra_boxes=(), extra_hulls=(), liquid_boxes=(), ceil_z=None):
        z_ceil = (height + 192) if ceil_z is None else ceil_z
        sp = spawns if spawns is not None else [(slope_run + 96, 0, height + 24), (slope_run + 160, 0, height + 24)]
        _write_boxes_room_bsp(
            path,
            bounds=(-256, -128, 0, 384, 128, z_ceil),
            solid_boxes=[(slope_run, -128, 0, 384, 128, height), *extra_boxes],
            solid_hulls=[self._wedge_hull(0, slope_run, -128, 128, 0, height), *extra_hulls],
            liquid_boxes=liquid_boxes,
            spawns=sp,
        )

    def test_steep_buttress_pit_traps_and_one_way_sp_slide_q1(self):
        with tempfile.TemporaryDirectory() as td:
            # 160u-high, 64u-deep steep buttress (~68.2 deg, normal.z = 0.371 < 0.7):
            # consecutive 16u cells rise 40u <= Q1 jump_h (44u), which previously chained jumps up.
            p_top = pathlib.Path(td) / 'buttress_160_64_top.bsp'
            self._build_slope_pit(p_top, slope_run=64, height=160)
            res = vprofile.profile(str(p_top), map_json=False, check_only=True)
            G = vprofile.build_floor_graph(str(p_top))
            self.assertTrue(G['steep_cols'], 'Steep buttress cells should be tracked in steep_cols')
            pit_nodes = [n for n, (_i, _j, f) in enumerate(G['nodes']) if f < 4.0]
            top_nodes = [n for n, (_i, _j, f) in enumerate(G['nodes']) if abs(f - 160.0) < 4.0]
            self.assertTrue(pit_nodes and top_nodes)
            self.assertTrue(all(G['R'][n] for n in pit_nodes), 'Pit must be reachable one-way from top')
            self.assertEqual(len(res['_check']['trapped']), 1, 'Buttressed dead pit must report 1 trap')

            # SP mode (arena_drop_mode == False): top spawn must still slide one-way down into pit,
            # while bottom spawn must NOT be able to climb back up to the z=160 top deck.
            G_sp_top = vprofile.build_floor_graph(str(p_top), gated_tele=True, allow_spawn_drop=True)
            self.assertTrue(
                any(G_sp_top['R'][n] for n, (_i, _j, f) in enumerate(G_sp_top['nodes']) if f < 4.0),
                'SP mode must slide one-way downhill down steep buttress into pit',
            )
            p_bot = pathlib.Path(td) / 'buttress_160_64_bot.bsp'
            self._build_slope_pit(p_bot, slope_run=64, height=160, spawns=[(-128, 0, 24)])
            G_sp_bot = vprofile.build_floor_graph(str(p_bot), gated_tele=True, allow_spawn_drop=True)
            self.assertFalse(
                any(G_sp_bot['R'][n] for n, (_i, _j, f) in enumerate(G_sp_bot['nodes']) if abs(f - 160.0) < 4.0),
                'SP mode must not climb back up steep buttress from pit',
            )

    def test_47_deg_slope_blocks_walk_climb_while_45_deg_ramp_walkable_q1(self):
        with tempfile.TemporaryDirectory() as td:
            # 160u high / 150u deep (~46.8 deg, normal.z = 0.684 < 0.7, dz ~= 17.1u <= 18u STEP):
            # must NOT chain 'walk' edges up the slope.
            p_47 = pathlib.Path(td) / 'slope_47.bsp'
            self._build_slope_pit(p_47, slope_run=150, height=160)
            res_47 = vprofile.profile(str(p_47), map_json=False, check_only=True)
            self.assertEqual(len(res_47['_check']['trapped']), 1)

            # 160u high / 160u deep (exact 45.0 deg, normal.z = 0.707 >= 0.7):
            # fully standable and walkable both ways -> 0 traps, no steep_cols.
            p_45 = pathlib.Path(td) / 'ramp_45.bsp'
            self._build_slope_pit(p_45, slope_run=160, height=160)
            res_45 = vprofile.profile(str(p_45), map_json=False, check_only=True)
            G_45 = vprofile.build_floor_graph(str(p_45))
            self.assertEqual(res_45['_check']['trapped'], [])
            self.assertEqual(len(G_45['steep_cols']), 0)

    def test_low_steep_buttress_single_jump_respects_q1_jump_height(self):
        with tempfile.TemporaryDirectory() as td:
            # 32u high / 16u deep (63.4 deg, normal.z = 0.447): total height 32u <= Q1 jump_h (44u) -> jumpable (0 traps).
            p_low = pathlib.Path(td) / 'low_buttress_32.bsp'
            self._build_slope_pit(p_low, slope_run=16, height=32)
            res_low = vprofile.profile(str(p_low), map_json=False, check_only=True)
            self.assertEqual(res_low['_check']['trapped'], [])

            # 52u high / 24u deep (65.2 deg, normal.z = 0.419): total height 52u > Q1 jump_h (44u) -> 1 trap.
            p_mid = pathlib.Path(td) / 'mid_buttress_52.bsp'
            self._build_slope_pit(p_mid, slope_run=24, height=52)
            res_mid = vprofile.profile(str(p_mid), map_json=False, check_only=True)
            self.assertEqual(len(res_mid['_check']['trapped']), 1)

            # Low shallow slope (44u high @ 46.5 deg, run ~= 41.75u) across grid offsets:
            # must bridge all grid alignments without false traps (previously failed at 48u reach),
            # while 48u high @ 46.5 deg (> Q1 jump_h = 44u) still traps.
            run_44 = 44.0 / math.tan(math.radians(46.5))
            for ofs in (0, 4, 8, 12):
                with self.subTest(case='q1_shallow_44', ofs=ofs):
                    p_s44 = pathlib.Path(td) / f'shallow_44_{ofs}.bsp'
                    _write_boxes_room_bsp(
                        p_s44,
                        bounds=(-256, -128, 0, 384, 128, 256),
                        solid_boxes=[(ofs + run_44, -128, 0, 384, 128, 44)],
                        solid_hulls=[self._wedge_hull(ofs, ofs + run_44, -128, 128, 0, 44)],
                        spawns=[(224, 0, 68), (288, 0, 68)],
                    )
                    res_s44 = vprofile.profile(str(p_s44), map_json=False, check_only=True)
                    self.assertEqual(res_s44['_check']['trapped'], [])

            run_48 = 48.0 / math.tan(math.radians(46.5))
            p_s48 = pathlib.Path(td) / 'shallow_48.bsp'
            _write_boxes_room_bsp(
                p_s48,
                bounds=(-256, -128, 0, 384, 128, 256),
                solid_boxes=[(4 + run_48, -128, 0, 384, 128, 48)],
                solid_hulls=[self._wedge_hull(4, 4 + run_48, -128, 128, 0, 48)],
                spawns=[(224, 0, 72), (288, 0, 72)],
            )
            self.assertEqual(len(vprofile.profile(str(p_s48), map_json=False, check_only=True)['_check']['trapped']), 1)

    def test_low_ceiling_steep_chute_and_water_swim_over_steep_bank_q1(self):
        with tempfile.TemporaryDirectory() as td:
            # 1) Low-ceiling 55-deg slide chute: sloped ceiling parallel to slope with 128u vertical clearance
            #    (32u-wide x 56u-tall hull needs 56 + 32*160/112 ~= 101.7u vertical separation, leaving ~26u
            #    headroom along the chute while blocking free-fall parabolic drops from z=160).
            dx, dz = 112.0, 160.0
            h0_ceil = [
                (-1.0, 0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0, 112.0),
                (0.0, -1.0, 0.0, 128.0),
                (0.0, 1.0, 0.0, 128.0),
                (0.0, 0.0, -1.0, -128.0),
                (0.0, 0.0, 1.0, 352.0),
                (dz, 0.0, -dx, -dx * 128.0),  # bottom face of ceiling wedge: z <= 128 + (160/112)*x
            ]
            p_chute = pathlib.Path(td) / 'low_ceil_chute.bsp'
            self._build_slope_pit(
                p_chute,
                slope_run=112,
                height=160,
                extra_hulls=[(h0_ceil, _expand_inward_planes_hull1(h0_ceil))],
            )
            G_chute = vprofile.build_floor_graph(str(p_chute))
            res_chute = vprofile.profile(str(p_chute), map_json=False, check_only=True)
            self.assertTrue(
                any(G_chute['R'][n] for n, (_i, _j, f) in enumerate(G_chute['nodes']) if f < 4.0),
                'Low-ceiling steep chute must still slide one-way downhill to pit floor',
            )
            self.assertEqual(len(res_chute['_check']['trapped']), 1)

            # 2) Water-filled steep-banked pool: player swims up over submerged 68-deg buttress onto deck (0 traps).
            p_pool = pathlib.Path(td) / 'steep_water_pool.bsp'
            self._build_slope_pit(
                p_pool,
                slope_run=64,
                height=160,
                liquid_boxes=[((-256, -128, 0, 64, 128, 160), -3)],
            )
            res_pool = vprofile.profile(str(p_pool), map_json=False, check_only=True)
            self.assertEqual(res_pool['_check']['trapped'], [])

    def test_steep_banked_pool_water_below_rim_and_v_canal_q1(self):
        with tempfile.TemporaryDirectory() as td:
            # 1) 96u-deep steep-banked pool (48u buttresses, 63.4 deg) with water 16u or 32u
            #    below the rim (32u is the documented swim-out limit; upper bank cells dry):
            #    must swim out cleanly with 0 traps & 0 cuts.
            for wz in (80, 64):
                with self.subTest(pool_water_z=wz):
                    p_ok = pathlib.Path(td) / f'pool_96_48_{wz}.bsp'
                    _write_boxes_room_bsp(
                        p_ok,
                        bounds=(-320, -128, 0, 320, 128, 288),
                        solid_boxes=[
                            (-320, -128, 0, -128, 128, 96),
                            (128, -128, 0, 320, 128, 96),
                        ],
                        solid_hulls=[
                            self._wedge_hull(-80, -128, -128, 128, 0, 96),
                            self._wedge_hull(80, 128, -128, 128, 0, 96),
                        ],
                        liquid_boxes=[((-128, -128, 0, 128, 128, wz), -3)],
                        spawns=[(-224, 0, 120), (224, 0, 120)],
                    )
                    res_ok = vprofile.profile(str(p_ok), map_json=False, check_only=True)
                    self.assertEqual(res_ok['_check']['trapped'], [])
                    self.assertEqual(res_ok['_check']['spawn_pairs_cut'], [])

            # Negative control: water 48u below rim (z=48) is too low to waterjump onto z=96 rim.
            p_sub48 = pathlib.Path(td) / 'pool_96_48_sub48.bsp'
            _write_boxes_room_bsp(
                p_sub48,
                bounds=(-320, -128, 0, 320, 128, 288),
                solid_boxes=[
                    (-320, -128, 0, -128, 128, 96),
                    (128, -128, 0, 320, 128, 96),
                ],
                solid_hulls=[
                    self._wedge_hull(-80, -128, -128, 128, 0, 96),
                    self._wedge_hull(80, 128, -128, 128, 0, 96),
                ],
                liquid_boxes=[((-128, -128, 0, 128, 128, 48), -3)],
                spawns=[(-224, 0, 120), (224, 0, 120)],
            )
            res_sub48 = vprofile.profile(str(p_sub48), map_json=False, check_only=True)
            self.assertTrue(res_sub48['_check']['trapped'])
            self.assertTrue(res_sub48['_check']['spawn_pairs_cut'])

            # 2) Wide V-bottom canal (192u wide > 128u gap jump, depth=128, 53.1-deg banks meeting at x=0):
            #    water 16u below rim (z=112) must let player swim across the V to the far side cleanly.
            p_v_ok = pathlib.Path(td) / 'v_canal_ok.bsp'
            _write_boxes_room_bsp(
                p_v_ok,
                bounds=(-320, -128, 0, 320, 128, 320),
                solid_boxes=[
                    (-320, -128, 0, -96, 128, 128),
                    (96, -128, 0, 320, 128, 128),
                ],
                solid_hulls=[
                    self._wedge_hull(0, -96, -128, 128, 0, 128),
                    self._wedge_hull(0, 96, -128, 128, 0, 128),
                ],
                liquid_boxes=[((-96, -128, 0, 96, 128, 112), -3)],
                spawns=[(-224, 0, 152), (224, 0, 152)],
            )
            res_v_ok = vprofile.profile(str(p_v_ok), map_json=False, check_only=True)
            self.assertEqual(res_v_ok['_check']['trapped'], [])
            self.assertEqual(res_v_ok['_check']['spawn_pairs_cut'], [])

            # Negative control: V-bottom canal with water 64u below rim traps players in the canal.
            p_v_trap = pathlib.Path(td) / 'v_canal_trap.bsp'
            _write_boxes_room_bsp(
                p_v_trap,
                bounds=(-320, -128, 0, 320, 128, 320),
                solid_boxes=[
                    (-320, -128, 0, -96, 128, 128),
                    (96, -128, 0, 320, 128, 128),
                ],
                solid_hulls=[
                    self._wedge_hull(0, -96, -128, 128, 0, 128),
                    self._wedge_hull(0, 96, -128, 128, 0, 128),
                ],
                liquid_boxes=[((-96, -128, 0, 96, 128, 64), -3)],
                spawns=[(-224, 0, 152), (224, 0, 152)],
            )
            res_v_trap = vprofile.profile(str(p_v_trap), map_json=False, check_only=True)
            self.assertTrue(res_v_trap['_check']['trapped'])
            self.assertTrue(res_v_trap['_check']['spawn_pairs_cut'])

    def test_narrow_flooded_v_canal_64u_q1(self):
        # 64u-wide longitudinal V-bottom canal (76-deg banks meeting at x=0, depth=128) is the
        # only route between south and north decks at z=128. Cell centers x=-8/+8 sit 32u above
        # the crease (f=96 vs crease f=64), so water at z=112..120 is 48-56u deep over the
        # player's feet at the crease even though f+24 >= waterline at the cell center.
        with tempfile.TemporaryDirectory() as td:
            for wz, expect_trap in ((120, False), (112, False), (80, True)):
                with self.subTest(wz=wz):
                    p = pathlib.Path(td) / f'narrow_v64_q1_{wz}.bsp'
                    _write_boxes_room_bsp(
                        p,
                        bounds=(-192, -256, 0, 192, 256, 320),
                        solid_boxes=[
                            (-192, -256, 0, 192, -96, 128),  # south deck
                            (-192, 96, 0, 192, 256, 128),    # north deck
                            (-192, -96, 0, -32, 96, 320),    # west flanking wall
                            (32, -96, 0, 192, 96, 320),      # east flanking wall
                        ],
                        solid_hulls=[
                            self._wedge_hull(0, -32, -96, 96, 0, 128),
                            self._wedge_hull(0, 32, -96, 96, 0, 128),
                        ],
                        liquid_boxes=[((-32, -96, 0, 32, 96, wz), -3)],
                        spawns=[(0, -176, 152), (0, 176, 152)],
                    )
                    res = vprofile.profile(str(p), map_json=False, check_only=True)
                    if expect_trap:
                        self.assertTrue(res['_check']['trapped'])
                        self.assertTrue(res['_check']['spawn_pairs_cut'])
                    else:
                        self.assertEqual(res['_check']['trapped'], [])
                        self.assertEqual(res['_check']['spawn_pairs_cut'], [])

    def test_water_swim_equal_height_floors_across_steep_notch_q1(self):
        # Two equal-height submerged decks (z=48, water z=58) under a low ceiling (z=110, blocking
        # dry gap-jumps) separated by a 56u-wide steep-sided notch (47.0-deg banks dipping to z=18).
        # The steep notch cells sit in steep_cols (< 24u water even at the crease), so connecting
        # the two equal-height decks requires _add_water_swim_edges()'s f - step_h <= g rule.
        with tempfile.TemporaryDirectory() as td:
            p_wet = pathlib.Path(td) / 'eq_height_steep_notch_wet_q1.bsp'
            _write_boxes_room_bsp(
                p_wet,
                bounds=(-256, -128, 0, 256, 128, 110),
                solid_boxes=[
                    (-256, -128, 0, -28, 128, 48),
                    (28, -128, 0, 256, 128, 48),
                ],
                solid_hulls=[
                    self._wedge_hull(0, -28, -128, 128, 18, 48),
                    self._wedge_hull(0, 28, -128, 128, 18, 48),
                ],
                liquid_boxes=[((-256, -128, 0, 256, 128, 58), -3)],
                spawns=[(-160, 0, 72), (160, 0, 72)],
            )
            res_wet = vprofile.profile(str(p_wet), map_json=False, check_only=True)
            self.assertEqual(res_wet['_check']['trapped'], [])
            self.assertEqual(res_wet['_check']['spawn_pairs_cut'], [])

            # Dry, the same 56u notch is only 24u wide in hull space: a running player crosses it
            # without jumping under a low ceiling. A 96u-wide, 112u-deep ditch is a real barrier.
            for hw, z0, zb, expect_cut in ((28, 18, 0, False), (48, -64, -64, True)):
                with self.subTest(dry_half_width=hw):
                    p_dry = pathlib.Path(td) / f'eq_height_steep_notch_dry_q1_{hw}.bsp'
                    _write_boxes_room_bsp(
                        p_dry,
                        bounds=(-256, -128, zb, 256, 128, 110),
                        solid_boxes=[
                            (-256, -128, zb, -hw, 128, 48),
                            (hw, -128, zb, 256, 128, 48),
                        ],
                        solid_hulls=[
                            self._wedge_hull(0, -hw, -128, 128, z0, 48),
                            self._wedge_hull(0, hw, -128, 128, z0, 48),
                        ],
                        spawns=[(-160, 0, 72), (160, 0, 72)],
                    )
                    res_dry = vprofile.profile(str(p_dry), map_json=False, check_only=True)
                    self.assertEqual(bool(res_dry['_check']['spawn_pairs_cut']), expect_cut)

            # Step-height (z=48 -> z=64, dz=+16 <= step_h=18) under low ceiling z=122:
            # vprofile's dry run_over heuristic currently caps at lf <= f + 1 (a conservative tool
            # limit — real QW/Q2 players can step across this 56u dry notch), and dry jump needs
            # 124u headroom, so the dry half confirms wet (water z=66) strictly exercises
            # _add_water_swim_edges()'s f - step_h <= g rule across steep_cols. If dry run_over is
            # later expanded to uphill step-height ditches, widen this notch to keep isolating swim.
            for wet, expect_cut in ((True, False), (False, True)):
                with self.subTest(step_notch_wet=wet):
                    p_step = pathlib.Path(td) / f'step_steep_notch_q1_{wet}.bsp'
                    _write_boxes_room_bsp(
                        p_step,
                        bounds=(-256, -128, 0, 256, 128, 122),
                        solid_boxes=[
                            (-256, -128, 0, -28, 128, 48),
                            (28, -128, 0, 256, 128, 64),
                        ],
                        solid_hulls=[
                            self._wedge_hull(0, -28, -128, 128, 18, 48),
                            self._wedge_hull(0, 28, -128, 128, 34, 64),
                        ],
                        liquid_boxes=[((-256, -128, 0, 256, 128, 66), -3)] if wet else [],
                        spawns=[(-160, 0, 72), (160, 0, 88)],
                    )
                    res_step = vprofile.profile(str(p_step), map_json=False, check_only=True)
                    self.assertEqual(bool(res_step['_check']['spawn_pairs_cut']), expect_cut)
                    if not expect_cut:
                        self.assertEqual(res_step['_check']['trapped'], [])

    def test_flooded_canal_with_narrow_flat_bottom_q1(self):
        # 76-deg banks either side of a 40u-wide flat strip: the strip is only 8u wide in hull
        # space (x=-4..4), so no cell center lands on it and flooded_v_bottom() must look past it.
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / 'narrow_flat_bottom_canal_q1.bsp'
            _write_boxes_room_bsp(
                p,
                bounds=(-192, -256, 0, 192, 256, 256),
                solid_boxes=[
                    (-192, -256, 0, 192, -96, 48),
                    (-192, 96, 0, 192, 256, 48),
                    (-192, -96, 0, -32, 96, 256),
                    (32, -96, 0, 192, 96, 256),
                ],
                solid_hulls=[
                    self._wedge_hull(20, 32, -96, 96, 0, 48),
                    self._wedge_hull(-20, -32, -96, 96, 0, 48),
                ],
                liquid_boxes=[((-32, -96, 0, 32, 96, 32), -3)],
                spawns=[(0, -176, 72), (0, 176, 72)],
            )
            res = vprofile.profile(str(p), map_json=False, check_only=True)
            self.assertEqual(res['_check']['trapped'], [])
            self.assertEqual(res['_check']['spawn_pairs_cut'], [])

    def test_overhanging_steep_buttress_does_not_drop_through_solid_q1(self):
        # Upper deck z=160 at x>=64, overhanging steep buttress z=96..160 at x=32..64
        # directly above a sealed lower room z=0..80 at x in [32, 384] (walled off at x=32).
        # Player on upper deck must NOT drop vertically through the steep solid into the sealed room.
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / 'overhang_buttress.bsp'
            _write_boxes_room_bsp(
                p,
                bounds=(-256, -128, 0, 384, 128, 352),
                solid_boxes=[
                    (64, -128, 80, 384, 128, 160),  # upper deck slab (z=80..160), open room below z=0..80
                    (16, -128, 0, 32, 128, 96),     # wall sealing lower room x in [32, 384] from pit x<16
                ],
                solid_hulls=[self._wedge_hull(32, 64, -128, 128, 96, 160)],
                spawns=[(160, 0, 184)],
            )
            G = vprofile.build_floor_graph(str(p))
            sealed_room = [
                n for n, (i, _j, f) in enumerate(G['nodes'])
                if f < 4.0 and G['cxy'](i, 0)[0] > 48.0
            ]
            self.assertTrue(sealed_room, 'Expected floor nodes inside sealed lower room')
            self.assertFalse(
                any(G['R'][n] for n in sealed_room),
                'Overhanging steep buttress must block drops through its solid volume into sealed lower room',
            )

    def test_q1_push_onto_steep_slope_slides_to_its_foot(self):
        # Q1 parity with Q2: a trigger_push overshooting a ledge into a steep (normal.z < 0.7)
        # buttress slides down the face to the ledge foot instead of reporting no landing.
        def _pad(td, name, extra_hulls, speed, spawns, *, liquid_boxes=()):
            p = pathlib.Path(td) / name
            _write_boxes_room_bsp(
                p,
                bounds=(-512, -192, 0, 704, 192, 768),
                solid_boxes=[(384, -192, 0, 704, 192, 192)],
                solid_hulls=list(extra_hulls),
                liquid_boxes=list(liquid_boxes),
                spawns=list(spawns),
                extra_ents=[{'classname': 'trigger_push', 'model': '*1', 'angles': '-45 360 0', 'speed': str(speed)}],
                submodel_boxes=[(-64, -32, 0, 0, 32, 16)],
            )
            return str(p)

        with tempfile.TemporaryDirectory() as td:
            for depth, speed in ((48, 95), (64, 100), (96, 90)):
                with self.subTest(depth=depth, speed=speed):
                    p = _pad(
                        td, f'q1_slide{depth}_{speed}.bsp',
                        [self._wedge_hull(704 - depth, 704, -192, 192, 192, 448)],
                        speed, [(-400, 0, 24), (420, -160, 216)],
                    )
                    spec = vprofile.build_floor_graph(p)['pad_specs'][0]
                    self.assertEqual(spec['status'], 'landed')
                    self.assertAlmostEqual(spec['land_pos'][2], 192.0, delta=1.0)
                    self.assertLessEqual(abs(spec['land_pos'][0] - (704 - depth - 16)), 24.0)
                    self.assertFalse(vprofile.profile(p, map_json=False, check_only=True)['_check']['spawn_pairs_cut'])
            # Facing steep slopes 16u apart at the foot leave no hull room: still no landing.
            p = _pad(
                td, 'q1_wedged.bsp',
                [
                    self._wedge_hull(640, 704, -192, 192, 192, 448),
                    self._wedge_hull(624, 600, -192, 192, 192, 272),
                ],
                100, [(-400, 0, 24)],
            )
            self.assertNotEqual(vprofile.build_floor_graph(p)['pad_specs'][0]['status'], 'landed')
            # Steep slope ending in lava must stop as no_landing_floor instead of sliding across lava.
            p = _pad(
                td, 'q1_lava_foot.bsp',
                [self._wedge_hull(640, 704, -192, 192, 192, 448)],
                100, [(-400, 0, 24), (416, 0, 216)],
                liquid_boxes=[((448, -192, 192, 640, 192, 224), -5)],
            )
            self.assertNotEqual(vprofile.build_floor_graph(p)['pad_specs'][0]['status'], 'landed')
            # Sunk 48u-wide, 16u-deep lava pool (x=592..640, z=176..192) in front of a 64u buttress
            # (z=176..320) whose slope extends into the lava: the hazard guard must stop the slide
            # before it reaches the dry rim at x<=592.
            p_sunk = pathlib.Path(td) / 'q1_sunk_lava_buttress.bsp'
            _write_boxes_room_bsp(
                p_sunk,
                bounds=(-512, -192, 0, 704, 192, 768),
                solid_boxes=[(384, -192, 0, 592, 192, 192), (592, -192, 0, 704, 192, 176)],
                solid_hulls=[self._wedge_hull(640, 704, -192, 192, 176, 320)],
                liquid_boxes=[((592, -192, 176, 704, 192, 192), -5)],
                spawns=[(-400, 0, 24), (416, 0, 216)],
                extra_ents=[{'classname': 'trigger_push', 'model': '*1', 'angles': '-45 360 0', 'speed': '100'}],
                submodel_boxes=[(-64, -32, 0, 0, 32, 16)],
            )
            self.assertNotEqual(vprofile.build_floor_graph(str(p_sunk))['pad_specs'][0]['status'], 'landed')

    def test_q1_push_steep_slope_narrow_lava_pool_does_not_snap_to_rim(self):
        # Q1 parity with Q2: narrow (<= 48u) sunk or raised lava pools at the foot of a steep
        # buttress must report no_landing_floor instead of snapping onto the adjacent dry rim.
        with tempfile.TemporaryDirectory() as td:
            # 48u sunk lava pool in front of 48u buttress (speed=95)
            p1 = pathlib.Path(td) / 'q1_sunk48_b48_s95.bsp'
            _write_boxes_room_bsp(
                p1,
                bounds=(-512, -192, 0, 704, 192, 768),
                solid_boxes=[
                    (384, -192, 0, 608, 192, 192),
                    (608, -192, 0, 656, 192, 176),
                    (656, -192, 0, 704, 192, 192),
                ],
                solid_hulls=[self._wedge_hull(656, 704, -192, 192, 192, 448)],
                liquid_boxes=[((608, -192, 176, 656, 192, 192), -5)],
                spawns=[(-400, 0, 24), (416, 0, 216)],
                extra_ents=[{'classname': 'trigger_push', 'model': '*1', 'angles': '-45 360 0', 'speed': '95'}],
                submodel_boxes=[(-64, -32, 0, 0, 32, 16)],
            )
            self.assertNotEqual(vprofile.build_floor_graph(str(p1))['pad_specs'][0]['status'], 'landed')
            # 32u raised lava strip at buttress foot (x=608..640, z=192..208, speed=100)
            p2 = pathlib.Path(td) / 'q1_raised32_b64_s100.bsp'
            _write_boxes_room_bsp(
                p2,
                bounds=(-512, -192, 0, 704, 192, 768),
                solid_boxes=[(384, -192, 0, 704, 192, 192)],
                solid_hulls=[self._wedge_hull(640, 704, -192, 192, 192, 448)],
                liquid_boxes=[((608, -192, 192, 640, 192, 208), -5)],
                spawns=[(-400, 0, 24), (416, 0, 216)],
                extra_ents=[{'classname': 'trigger_push', 'model': '*1', 'angles': '-45 360 0', 'speed': '100'}],
                submodel_boxes=[(-64, -32, 0, 0, 32, 16)],
            )
            self.assertNotEqual(vprofile.build_floor_graph(str(p2))['pad_specs'][0]['status'], 'landed')

    def test_q1_push_vertical_wall_narrow_lava_pool_does_not_snap_to_rim(self):
        # CDEFG-241: Q1 (BSP29) push hitting a vertical wall above a narrow (<= 48u) sunk or
        # raised lava/slime pool must report no_landing_floor instead of snapping sideways onto
        # the adjacent dry rim; dry floor at the wall foot and genuine lip grazes still land.
        with tempfile.TemporaryDirectory() as td:
            cases = [
                # 48u sunk lava pool at vertical wall foot (x=608..656, wall x=656..704)
                ('sunk48_lava', [
                    (384, -192, 0, 608, 192, 192),
                    (608, -192, 0, 656, 192, 176),
                    (656, -192, 0, 704, 192, 448),
                ], [((608, -192, 176, 656, 192, 192), -5)], '95'),
                # 40u sunk lava pool at vertical wall foot (x=616..656, wall x=656..704; >32u hull fits)
                ('sunk40_lava', [
                    (384, -192, 0, 616, 192, 192),
                    (616, -192, 0, 656, 192, 176),
                    (656, -192, 0, 704, 192, 448),
                ], [((616, -192, 176, 656, 192, 192), -5)], '95'),
                # 32u raised lava strip at vertical wall foot (x=624..656, z=192..208)
                ('raised32_lava', [
                    (384, -192, 0, 656, 192, 192),
                    (656, -192, 0, 704, 192, 448),
                ], [((624, -192, 192, 656, 192, 208), -5)], '95'),
                # 48u sunk slime pool at vertical wall foot (contents=-4)
                ('sunk48_slime', [
                    (384, -192, 0, 608, 192, 192),
                    (608, -192, 0, 656, 192, 176),
                    (656, -192, 0, 704, 192, 448),
                ], [((608, -192, 176, 656, 192, 192), -4)], '95'),
            ]
            for label, sboxes, lboxes, spd in cases:
                with self.subTest(case=label):
                    p = pathlib.Path(td) / f'q1_vwall_{label}.bsp'
                    _write_boxes_room_bsp(
                        p,
                        bounds=(-512, -192, 0, 704, 192, 768),
                        solid_boxes=sboxes,
                        liquid_boxes=lboxes,
                        spawns=[(-400, 0, 24), (416, 0, 216)],
                        extra_ents=[{'classname': 'trigger_push', 'model': '*1', 'angles': '-45 360 0', 'speed': spd}],
                        submodel_boxes=[(-64, -32, 0, 0, 32, 16)],
                    )
                    self.assertEqual(
                        vprofile.build_floor_graph(str(p))['pad_specs'][0]['status'],
                        'no_landing_floor',
                        label,
                    )
            # Control: dry floor at the vertical wall foot still drops down and lands cleanly
            p_dry = pathlib.Path(td) / 'q1_vwall_dry.bsp'
            _write_boxes_room_bsp(
                p_dry,
                bounds=(-512, -192, 0, 704, 192, 768),
                solid_boxes=[(384, -192, 0, 656, 192, 192), (656, -192, 0, 704, 192, 448)],
                spawns=[(-400, 0, 24), (416, 0, 216)],
                extra_ents=[{'classname': 'trigger_push', 'model': '*1', 'angles': '-45 360 0', 'speed': '95'}],
                submodel_boxes=[(-64, -32, 0, 0, 32, 16)],
            )
            self.assertEqual(vprofile.build_floor_graph(str(p_dry))['pad_specs'][0]['status'], 'landed')

    def test_q1_push_180_unground_threshold_and_gap_tunnel_no_airborne_stepup(self):
        # CDEFG-229: grounded trigger_push with 0 < vz <= 180 stays grounded (never ungrounds),
        # shallow floor vents slide with floor friction, and Q1 level pitch=0 gap tunnels do NOT
        # step up onto the far lip while pitch=-5 clears cleanly.
        with tempfile.TemporaryDirectory() as td:
            # 1. Straight-up lift on floor: speed=180 stays pinned, speed=190 lifts
            for spd, exp_status in (('18', 'no_landing_floor'), ('19', 'vertical_lift')):
                p = pathlib.Path(td) / f'q1_v180_{spd}.bsp'
                _write_boxes_room_bsp(
                    p,
                    bounds=(-256, -192, 0, 256, 192, 320),
                    solid_boxes=[(64, -192, 0, 256, 192, 64)],
                    spawns=[(-128, 0, 24), (160, 0, 88)],
                    extra_ents=[{'classname': 'trigger_push', 'model': '*1', 'angles': '-90 0 0', 'speed': spd}],
                    submodel_boxes=[(0, -32, 0, 64, 32, 64)],
                )
                self.assertEqual(vprofile.build_floor_graph(str(p))['pad_specs'][0]['status'], exp_status, spd)

            # 2. Shallow floor vent (-30, 0) @ 300 u/s (vz=150 <= 180): stays grounded & stops early
            p_vent = pathlib.Path(td) / 'q1_vent30.bsp'
            _write_boxes_room_bsp(
                p_vent,
                bounds=(-128, -128, 0, 512, 128, 256),
                solid_boxes=[],
                spawns=[(-64, 0, 24), (384, 0, 24)],
                extra_ents=[{'classname': 'trigger_push', 'model': '*1', 'angles': '-30 360 0', 'speed': '30'}],
                submodel_boxes=[(0, -32, 0, 64, 32, 64)],
            )
            sp_v = vprofile.build_floor_graph(str(p_vent))['pad_specs'][0]
            self.assertEqual(sp_v['status'], 'landed')
            # Under QW ground friction (4.0) from exit x=80, stops around ~120..136u (well short of ~184u flight)
            self.assertLess(sp_v['land_pos'][0], 150.0)

            # 3. Level gap-crossing tunnels (64u, 96u, 192u): Q1 pitch=0 sinks and drops into the
            # gap (never crossing onto z=128); pitch=-5 clears cleanly onto the z=128 far ledge.
            for gap_w, spd_k in ((64, '80'), (96, '60'), (192, '45')):
                for pitch, exp_cross in ((0, False), (-5, True)):
                    p_gap = pathlib.Path(td) / f'q1_gap_{gap_w}_{pitch}.bsp'
                    _write_boxes_room_bsp(
                        p_gap,
                        bounds=(-128, -96, 0, gap_w + 128, 96, 256),
                        solid_boxes=[(-128, -96, 0, 0, 96, 128), (gap_w, -96, 0, gap_w + 128, 96, 128)],
                        spawns=[(-64, 0, 152), (gap_w + 64, 0, 152)],
                        extra_ents=[{'classname': 'trigger_push', 'model': '*1', 'angles': f'{pitch} 360 0', 'speed': spd_k}],
                        submodel_boxes=[(-32, -32, 128, gap_w, 32, 192)],
                    )
                    sp_g = vprofile.build_floor_graph(str(p_gap))['pad_specs'][0]
                    crossed = (sp_g['status'] == 'landed' and sp_g['land_pos'] is not None
                               and sp_g['land_pos'][2] >= 120.0)
                    self.assertEqual(crossed, exp_cross, (gap_w, spd_k, pitch, sp_g))

    def test_q1_push_gap_tunnel_lower_far_ledge_and_shallow_trench_start_on_near_ledge(self):
        with tempfile.TemporaryDirectory() as td:
            for lbl, far_z, trench_z, trig_x1, trig_z0, pitch, yaw in (
                ('down16', 112, 0, 160, 112, 0, 360),
                ('trench32', 128, 96, 160, 128, -5, 360),
                ('trench32_z0_96_yaw0', 128, 96, 160, 96, -5, 0),
                ('trench32_short112', 128, 96, 112, 128, -5, 360),
            ):
                p = pathlib.Path(td) / f'q1_gap_{lbl}.bsp'
                boxes = [(-128, -96, 0, 0, 96, 128), (160, -96, 0, 288, 96, far_z)]
                if trench_z:
                    boxes.append((0, -96, 0, 160, 96, trench_z))
                _write_boxes_room_bsp(
                    p,
                    bounds=(-128, -96, 0, 288, 96, 256),
                    solid_boxes=boxes,
                    spawns=[(-64, 0, 152), (224, 0, far_z + 24)],
                    extra_ents=[{'classname': 'trigger_push', 'model': '*1', 'angles': f'{pitch} {yaw} 0', 'speed': '45'}],
                    submodel_boxes=[(-32, -32, trig_z0, trig_x1, 32, 192)],
                )
                sp = vprofile.build_floor_graph(str(p))['pad_specs'][0]
                self.assertEqual(sp['status'], 'landed', lbl)
                self.assertGreater(sp['land_pos'][0], 160.0, lbl)
                self.assertAlmostEqual(sp['land_pos'][2], far_z, delta=1.0, msg=lbl)

    def test_q1_push_multi_offset_eave_clip_and_standalone_shaft_warnings(self):
        # CDEFG-252: vprofile.py --check catches off-center entries clipping an eave / missing
        # an upper redirect brush, and warns on wide/tall standalone angles=-1 shafts lacking a
        # top redirect or clean exit margin above z1.
        with tempfile.TemporaryDirectory() as td:
            # 1. Wide 96x128 two-brush chain (flume-style): center hits dest, north side clips an
            # eave at y=48..128, z=256..320 (falling short onto z=0) -> caught by multi-offset check.
            bounds = (-256, -192, 0, 384, 192, 448)
            deck = (160, -192, 0, 384, 192, 128)
            eave = (64, 32, 128, 160, 192, 320)
            lower_box = (-48, -64, 0, 48, 64, 192)
            upper_box = (-48, -64, 192, 48, 64, 240)
            meta = {'triggers': [
                {'classname': 'trigger_push', 'rect': [-48, -64, 48, 64], 'z0': 0, 'z1': 192,
                 'keys': {'angles': '-90 0 0', 'speed': 55}},
                {'classname': 'trigger_push', 'rect': [-48, -64, 48, 64], 'z0': 192, 'z1': 240,
                 'keys': {'angles': '-35 360 0', 'speed': 45}, 'dest': [360, 0, 128], 'simulate': True},
            ]}
            mj = pathlib.Path(td) / 'chain_off.json'
            mj.write_text(json.dumps(meta), encoding='utf-8')
            p_clip = pathlib.Path(td) / 'chain_off_clip.bsp'
            _write_boxes_room_bsp(
                p_clip, bounds=bounds, solid_boxes=[deck, eave],
                spawns=[(-128, 0, 24), (272, 0, 152)],
                extra_ents=[
                    {'classname': 'trigger_push', 'model': '*1', 'angles': '-90 0 0', 'speed': '55'},
                    {'classname': 'trigger_push', 'model': '*2', 'angles': '-35 360 0', 'speed': '45'},
                ],
                submodel_boxes=[lower_box, upper_box],
            )
            chk_clip = vprofile.profile(str(p_clip), map_json=str(mj))['_check']
            self.assertEqual(chk_clip['pad_misses'], [])
            self.assertEqual(len(chk_clip['push_warnings']), 1)
            self.assertEqual(chk_clip['push_warnings'][0]['kind'], 'off_center')
            self.assertIn('off-center', chk_clip['push_warnings'][0]['reasons'][0])
            # Removing the side eave clears the multi-offset check (and top redirect avoids shaft warning)
            p_clear = pathlib.Path(td) / 'chain_off_clear.bsp'
            _write_boxes_room_bsp(
                p_clear, bounds=bounds, solid_boxes=[deck],
                spawns=[(-128, 0, 24), (272, 0, 152)],
                extra_ents=[
                    {'classname': 'trigger_push', 'model': '*1', 'angles': '-90 0 0', 'speed': '55'},
                    {'classname': 'trigger_push', 'model': '*2', 'angles': '-35 360 0', 'speed': '45'},
                ],
                submodel_boxes=[lower_box, upper_box],
            )
            chk_clear = vprofile.profile(str(p_clear), map_json=str(mj))['_check']
            self.assertEqual(chk_clear['pad_misses'], [])
            self.assertEqual(chk_clear['push_warnings'], [])

            # 2. Standalone angles=-1 shaft flush with z=128 ledge & tight ceiling (< 32u above z1)
            p_warn = pathlib.Path(td) / 'shaft_warn.bsp'
            _write_boxes_room_bsp(
                p_warn,
                bounds=(0, 0, 0, 512, 384, 240),
                solid_boxes=[(256, 0, 0, 512, 384, 128)],
                spawns=[(96, 192, 24), (384, 192, 152)],
                extra_ents=[{'classname': 'trigger_push', 'model': '*1', 'angles': '-90 0 0', 'speed': '55'}],
                submodel_boxes=[(160, 128, 0, 256, 256, 176)],
            )
            chk_warn = vprofile.profile(str(p_warn), map_json=False)['_check']
            self.assertEqual(len(chk_warn['push_warnings']), 1)
            joined = ' '.join(chk_warn['push_warnings'][0]['reasons'])
            self.assertIn('exit margin', joined)
            self.assertIn('snags walk-offs', joined)
            self.assertIn('lacking a top redirect', joined)

            # 3. Clean tall (64x64x208 with ample exit margin) and wide flat (128x128x16) standalone
            # angles=-1 shafts without exit-margin or ledge-snag hazards must not warn on size alone.
            p_tall_ok = pathlib.Path(td) / 'shaft_tall_ok.bsp'
            _write_boxes_room_bsp(
                p_tall_ok,
                bounds=(0, 0, 0, 512, 384, 512),
                solid_boxes=[(320, 0, 0, 512, 384, 224)],
                spawns=[(96, 192, 24), (416, 192, 248)],
                extra_ents=[{'classname': 'trigger_push', 'model': '*1', 'angles': '-90 0 0', 'speed': '70'}],
                submodel_boxes=[(192, 160, 0, 256, 224, 208)],
            )
            chk_tall_ok = vprofile.profile(str(p_tall_ok), map_json=False)['_check']
            self.assertEqual(chk_tall_ok['push_warnings'], [])

            p_flat_ok = pathlib.Path(td) / 'pad_wide_flat_ok.bsp'
            _write_boxes_room_bsp(
                p_flat_ok,
                bounds=(0, 0, 0, 512, 384, 512),
                solid_boxes=[(320, 0, 0, 512, 384, 128)],
                spawns=[(96, 192, 24), (416, 192, 152)],
                extra_ents=[{'classname': 'trigger_push', 'model': '*1', 'angles': '-90 0 0', 'speed': '60'}],
                submodel_boxes=[(160, 128, 0, 288, 256, 16)],
            )
            chk_flat_ok = vprofile.profile(str(p_flat_ok), map_json=False)['_check']
            self.assertEqual(chk_flat_ok['push_warnings'], [])


@unittest.skipUnless(HAS_NUMBA, 'numba required for vprofile tests')
class TestVprofileVerticalOpenings(unittest.TestCase):
    def test_vprofile_flags_tdm_canal_overhang_and_clears_when_raised(self):
        # Room x in [-256, 256], y in [-96, 256], z in [-128, 192]:
        # - South half y in [-96, 64] (160u wide): East GL floor at z=-48 (x>=0), Canal water at
        #   z=-128..-64 (x<0) under a Mid Weir soffit at z=soffit_z (x in [-128, 0]).
        # - North half y in [64, 256]: open dry bypass at z=-48 (x in [-256, 256]) separated from
        #   the south opening by a short pillar/wall only where needed so spawns connect freely.
        def _build_bsp(path, soffit_z):
            solid_boxes = [
                # East GL floor slab (x in [0, 256], y in [-96, 256], z in [-128, -48])
                (0, -96, -128, 256, 256, -48),
                # West north bypass deck (x in [-256, 0], y in [128, 256], z in [-128, -48])
                (-256, 128, -128, 0, 256, -48),
                # Mid Weir soffit over Canal water (x in [-128, 0], y in [-96, 64], z in [soffit_z, 192])
                (-128, -96, soffit_z, 0, 64, 192),
            ]
            liquid_boxes = [
                # Canal water (x in [-256, 0], y in [-96, 128], z in [-128, -64])
                ((-256, -96, -128, 0, 128, -64), -3),
            ]
            spawns = [(128, 0, -24), (-160, 192, -24)]
            _write_boxes_room_bsp(
                path,
                bounds=(-256, -96, -128, 256, 256, 192),
                solid_boxes=solid_boxes,
                liquid_boxes=liquid_boxes,
                spawns=spawns,
            )

        with tempfile.TemporaryDirectory() as td:
            bsp_bad = pathlib.Path(td) / 'canal_b1.bsp'
            _build_bsp(bsp_bad, soffit_z=8)
            res_bad = vprofile.profile(str(bsp_bad), check_only=True, map_json=False)
            chk_bad = res_bad['_check']
            self.assertEqual(chk_bad['spawn_pairs_cut'], [], chk_bad['spawn_pairs_cut'])
            self.assertEqual(chk_bad['trapped'], [], chk_bad['trapped'])
            vos = chk_bad['vertical_openings']
            self.assertEqual(len(vos), 1, vos)
            self.assertEqual(vos[0]['kind'], 'overhang')
            self.assertAlmostEqual(vos[0]['clearance'], 56.0, delta=0.5)
            self.assertEqual(vos[0]['span'], 160)
            self.assertEqual(vos[0]['x0'], 0)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                vprofile.check_report(res_bad)
            rep = buf.getvalue()
            self.assertIn('VERTICAL OPENING', rep)
            self.assertIn('raise headroom to >=64u or lower lintel/sill to <=36u', rep)
            self.assertNotIn('every spawn reaches every other', rep)

            bsp_ok = pathlib.Path(td) / 'canal_b2.bsp'
            _build_bsp(bsp_ok, soffit_z=24)
            res_ok = vprofile.profile(str(bsp_ok), check_only=True, map_json=False)
            self.assertEqual(res_ok['_check']['vertical_openings'], [], res_ok['_check']['vertical_openings'])
            buf_ok = io.StringIO()
            with contextlib.redirect_stdout(buf_ok):
                vprofile.check_report(res_ok)
            self.assertIn('no deceptive vertical openings', buf_ok.getvalue())

    def test_vprofile_flags_lintel_sloped_ceiling_and_exempts_windows_slits_lava(self):
        # Two rooms x in [-256, -32] and [32, 256] (y in [-128, 256], z in [0, 192]) separated by a
        # 64u central wall x in [-32, 32] on y in [-128, 96], with an open north bypass y in [96, 256].
        def _build_opening(path, open_y0, open_y1, z0, z1, *, sloped_ceil=False):
            solid_boxes = [
                # Wall south of opening
                (-32, -128, 0, 32, open_y0, 192),
                # Wall north of opening up to bypass
                (-32, open_y1, 0, 32, 96, 192),
            ]
            if z0 > 0:
                solid_boxes.append((-32, open_y0, 0, 32, open_y1, z0))
            solid_hulls = []
            if sloped_ceil:
                # Sloped wedge across x in [-32, 32] dropping from z=z1+32 at x=-32 to z=z1 at x=+32:
                # inside iff z >= z1 + (32 - x) / 2  <=>  -x - 2*z <= -(2*z1 + 32)
                h0_wedge = [
                    (-1.0, 0.0, 0.0, 32.0),         # x >= -32
                    (1.0, 0.0, 0.0, 32.0),          # x <= 32
                    (0.0, -1.0, 0.0, float(-open_y0)),  # y >= open_y0
                    (0.0, 1.0, 0.0, float(open_y1)),    # y <= open_y1
                    (0.0, 0.0, 1.0, 192.0),         # z <= 192
                    (-1.0, 0.0, -2.0, -(2.0 * float(z1) + 32.0)),
                ]
                solid_hulls.append(_convex_poly_hulls(h0_wedge, (-32.0, float(open_y0), float(z1), 32.0, float(open_y1), 192.0)))
            else:
                solid_boxes.append((-32, open_y0, z1, 32, open_y1, 192))
            _write_boxes_room_bsp(
                path,
                bounds=(-256, -128, 0, 256, 256, 192),
                solid_boxes=solid_boxes,
                solid_hulls=solid_hulls,
                spawns=[(-144, 0, 24), (144, 0, 24)],
            )

        with tempfile.TemporaryDirectory() as td:
            # 1. 64u-wide, 48u-tall doorway flanked by solid jambs -> flagged (tests jamb fallback!)
            p_48 = pathlib.Path(td) / 'lintel_48.bsp'
            _build_opening(p_48, -32, 32, 0, 48)
            vos_48 = vprofile.profile(str(p_48), check_only=True, map_json=False)['_check']['vertical_openings']
            self.assertEqual(len(vos_48), 1, vos_48)
            self.assertEqual(vos_48[0]['kind'], 'lintel')
            self.assertAlmostEqual(vos_48[0]['clearance'], 48.0, delta=0.5)
            self.assertEqual(vos_48[0]['span'], 64)

            # 2. 32u sight/grenade window -> clean
            p_32 = pathlib.Path(td) / 'window_32.bsp'
            _build_opening(p_32, -32, 32, 0, 32)
            self.assertEqual(vprofile.profile(str(p_32), check_only=True, map_json=False)['_check']['vertical_openings'], [])

            # 3. Narrow 32u arrow slit -> clean
            p_slit = pathlib.Path(td) / 'slit_32w.bsp'
            _build_opening(p_slit, -16, 16, 0, 48)
            self.assertEqual(vprofile.profile(str(p_slit), check_only=True, map_json=False)['_check']['vertical_openings'], [])

            # 4. High clerestory window (z=96..144 above z=0) -> clean
            p_high = pathlib.Path(td) / 'high_win.bsp'
            _build_opening(p_high, -48, 48, 96, 144)
            self.assertEqual(vprofile.profile(str(p_high), check_only=True, map_json=False)['_check']['vertical_openings'], [])

            # 5. Sloped ceiling dropping to 48u across 96u doorway -> flagged; raised to 64u -> clean
            p_slope_bad = pathlib.Path(td) / 'slope_48.bsp'
            _build_opening(p_slope_bad, -48, 48, 0, 48, sloped_ceil=True)
            vos_sl = vprofile.profile(str(p_slope_bad), check_only=True, map_json=False)['_check']['vertical_openings']
            self.assertEqual(len(vos_sl), 1, vos_sl)
            self.assertEqual(vos_sl[0]['kind'], 'lintel')
            self.assertLessEqual(vos_sl[0]['clearance'], 56.5)
            self.assertGreaterEqual(vos_sl[0]['span'], 64)

            p_slope_ok = pathlib.Path(td) / 'slope_64.bsp'
            _build_opening(p_slope_ok, -48, 48, 0, 64, sloped_ceil=True)
            self.assertEqual(vprofile.profile(str(p_slope_ok), check_only=True, map_json=False)['_check']['vertical_openings'], [])

            # 6. 48u air gap over lava (-5) under a bridge (d1m3 repro) -> clean
            p_lava = pathlib.Path(td) / 'lava_bridge.bsp'
            _write_boxes_room_bsp(
                p_lava,
                bounds=(-256, -128, -128, 256, 128, 192),
                solid_boxes=[
                    (-256, -128, -128, -128, 128, 0),
                    (128, -128, -128, 256, 128, 0),
                    (-128, -128, -16, 128, 128, 0),
                ],
                liquid_boxes=[((-128, -128, -128, 128, 128, -64), -5)],
                spawns=[(-192, 0, 24), (192, 0, 24)],
            )
            self.assertEqual(vprofile.profile(str(p_lava), check_only=True, map_json=False)['_check']['vertical_openings'], [])

    def test_vprofile_flags_offgrid_and_thin_partition_openings(self):
        # Thin and grid-line-straddling partitions (e.g. 16u wall at x[-8, 8], 8u wall at x[-4, 4]
        # or x[0, 8], 4u wall at x[-2, 2], and Y-aligned y[-4, 4]) do not cover 16u cell centers;
        # sub-cell hull-0 sampling must still flag 48u openings while keeping 64u openings clean.
        bounds = (-256, -256, 0, 256, 256, 256)
        with tempfile.TemporaryDirectory() as td:
            for axis, w0, w1 in (('x', -8, 8), ('x', -4, 4), ('x', -2, 2), ('x', 0, 8), ('y', -4, 4)):
                for z_top, expect in ((48, 1), (64, 0)):
                    with self.subTest(axis=axis, wall=(w0, w1), z_top=z_top):
                        if axis == 'x':
                            boxes = [
                                (w0, -256, 0, w1, -48, 256),
                                (w0, 48, 0, w1, 160, 256),
                                (w0, -48, z_top, w1, 48, 256),
                            ]
                            spawns = [(-128, 0, 24), (128, 0, 24)]
                        else:
                            boxes = [
                                (-256, w0, 0, -48, w1, 256),
                                (48, w0, 0, 160, w1, 256),
                                (-48, w0, z_top, 48, w1, 256),
                            ]
                            spawns = [(0, -128, 24), (0, 128, 24)]
                        p = pathlib.Path(td) / f'thin_{axis}_{w0}_{w1}_{z_top}.bsp'
                        _write_boxes_room_bsp(p, bounds=bounds, solid_boxes=boxes, spawns=spawns)
                        chk = vprofile.profile(str(p), check_only=True, map_json=False)['_check']
                        self.assertEqual(chk['spawn_pairs_cut'], [], chk['spawn_pairs_cut'])
                        vos = chk['vertical_openings']
                        self.assertEqual(len(vos), expect, vos)
                        if expect:
                            self.assertEqual(vos[0]['kind'], 'lintel')
                            self.assertAlmostEqual(vos[0]['clearance'], 48.0, delta=0.5)
                            self.assertEqual(vos[0]['span'], 96)

    def test_vprofile_exempts_freestanding_ramp_taper_but_flags_flat_slab_and_walled_slope(self):
        bounds = (-256, -256, 0, 256, 256, 256)
        spawns = [(-128, -160, 24), (128, 160, 24)]
        # Shallow freestanding ramp (slope 0.25, underside rising z = 0.25*x + 56 from 8u to 104u)
        ramp_faces = [
            (-0.25, 0.0, 1.0, 72.0),
            (0.25, 0.0, -1.0, -56.0),
            (-1.0, 0.0, 0.0, 192.0),
            (1.0, 0.0, 0.0, 192.0),
            (0.0, -1.0, 0.0, 48.0),
            (0.0, 1.0, 0.0, 48.0),
        ]
        ramp_hull = _convex_poly_hulls(ramp_faces, (-192.0, -48.0, 8.0, 192.0, 48.0, 120.0))

        with tempfile.TemporaryDirectory() as td:
            # 1. Freestanding shallow ramp: its 38..56u taper opens smoothly into >56u -> exempt
            p_ramp = pathlib.Path(td) / 'shallow_ramp.bsp'
            _write_boxes_room_bsp(p_ramp, bounds=bounds, solid_hulls=[ramp_hull], spawns=spawns)
            self.assertEqual(
                vprofile.profile(str(p_ramp), check_only=True, map_json=False)['_check']['vertical_openings'],
                [],
            )

            # 2. Same ramp capped by a solid wall at x >= 0 (never opens past 56u) -> still flagged
            p_walled = pathlib.Path(td) / 'walled_ramp.bsp'
            _write_boxes_room_bsp(
                p_walled,
                bounds=bounds,
                solid_boxes=[(0, -48, 0, 192, 48, 256)],
                solid_hulls=[ramp_hull],
                spawns=spawns,
            )
            vos_w = vprofile.profile(str(p_walled), check_only=True, map_json=False)['_check']['vertical_openings']
            self.assertEqual(len(vos_w), 1, vos_w)
            self.assertEqual(vos_w[0]['kind'], 'lintel')
            self.assertLessEqual(vos_w[0]['clearance'], 56.5)

            # 3. Flat floating 48u slab over open floor -> still flagged; 64u slab -> clean
            p_s48 = pathlib.Path(td) / 'slab48.bsp'
            _write_boxes_room_bsp(p_s48, bounds=bounds, solid_boxes=[(-48, -64, 48, 48, 64, 64)], spawns=spawns)
            vos_s48 = vprofile.profile(str(p_s48), check_only=True, map_json=False)['_check']['vertical_openings']
            self.assertEqual(len(vos_s48), 1, vos_s48)
            self.assertAlmostEqual(vos_s48[0]['clearance'], 48.0, delta=0.5)

            p_s64 = pathlib.Path(td) / 'slab64.bsp'
            _write_boxes_room_bsp(p_s64, bounds=bounds, solid_boxes=[(-48, -64, 64, 48, 64, 80)], spawns=spawns)
            self.assertEqual(
                vprofile.profile(str(p_s64), check_only=True, map_json=False)['_check']['vertical_openings'],
                [],
            )

    def test_vprofile_trims_sloped_taper_tail_without_hiding_adjacent_flat_soffit(self):
        # A 192u doorway with a 128u flat 48u soffit followed by a gentle 0.25 sloped tail (48 -> 64)
        # must only trim the sloped tail and still flag the 128u flat soffit, while a full continuous
        # slope (40 -> 88) and a freestanding stepped staircase underside (24 -> 40 -> 56 -> 72) remain exempt.
        bounds = (-256, -256, 0, 256, 256, 256)
        spawns = [(-128, 0, 24), (160, 0, 24)]
        jambs = [(0, -256, 0, 32, -96, 256), (0, 96, 0, 32, 160, 256)]

        def slope_lintel(y0, y1, z0, k):
            faces = [
                (0.0, k, -1.0, k * y0 - z0),
                (0.0, 0.0, 1.0, 256.0),
                (-1.0, 0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0, 32.0),
                (0.0, -1.0, 0.0, -y0),
                (0.0, 1.0, 0.0, y1),
            ]
            return _convex_poly_hulls(faces, (0.0, y0, z0, 32.0, y1, 256.0))

        with tempfile.TemporaryDirectory() as td:
            # 1. Flat 128u @ 48u + gentle 0.25 slope tail (48 -> 64): trim tail, flag 128u flat part
            p_flat_tail = pathlib.Path(td) / 'flat128_slope025.bsp'
            _write_boxes_room_bsp(
                p_flat_tail,
                bounds=bounds,
                solid_boxes=jambs + [(0, -96, 48, 32, 32, 256)],
                solid_hulls=[slope_lintel(32.0, 96.0, 48.0, 0.25)],
                spawns=spawns,
            )
            vos_b = vprofile.profile(str(p_flat_tail), check_only=True, map_json=False)['_check']['vertical_openings']
            self.assertEqual(len(vos_b), 1, vos_b)
            self.assertEqual(vos_b[0]['kind'], 'lintel')
            self.assertAlmostEqual(vos_b[0]['clearance'], 48.0, delta=0.5)
            self.assertEqual((vos_b[0]['y0'], vos_b[0]['y1'], vos_b[0]['span']), (-96, 32, 128))

            # 2. Full continuous slope 40 -> 88 across the entire 192u opening -> exempt
            p_full_slope = pathlib.Path(td) / 'full_slope_40_88.bsp'
            _write_boxes_room_bsp(
                p_full_slope,
                bounds=bounds,
                solid_boxes=jambs,
                solid_hulls=[slope_lintel(-96.0, 96.0, 40.0, 0.25)],
                spawns=spawns,
            )
            self.assertEqual(
                vprofile.profile(str(p_full_slope), check_only=True, map_json=False)['_check']['vertical_openings'],
                [],
            )

            # 3. Freestanding stepped staircase underside (32u treads rising 24 -> 40 -> 56 -> 72) -> exempt
            stairs = [
                (-32, -96, 24, 32, -64, 32),
                (-32, -64, 40, 32, -32, 48),
                (-32, -32, 56, 32, 0, 64),
                (-32, 0, 72, 32, 32, 80),
            ]
            p_stairs = pathlib.Path(td) / 'floating_stairs.bsp'
            _write_boxes_room_bsp(
                p_stairs,
                bounds=bounds,
                solid_boxes=stairs,
                spawns=[(-128, -128, 24), (128, 128, 24)],
            )
            self.assertEqual(
                vprofile.profile(str(p_stairs), check_only=True, map_json=False)['_check']['vertical_openings'],
                [],
            )

    def test_vprofile_flags_nearly_flat_tilted_soffits_and_shallow_risers(self):
        # Taper trimming requires a real ramp/stair rise (~1:4 = 4u per 16u cell): nearly-flat
        # tilted soffits (1:48, 1:16) and ultra-shallow 4u-riser/32u-tread steps must stay flagged,
        # while 1:4 stairs (8u-riser/32u-tread) remain exempt and double-tapered flat soffits trim
        # only their 1:4 shoulders.
        bounds_wide = (-256, -512, 0, 256, 512, 256)
        spawns = [(-128, 0, 24), (160, 0, 24)]
        jambs_wide = [(0, -512, 0, 32, -320, 256), (0, 320, 0, 32, 416, 256)]
        bounds_std = (-256, -256, 0, 256, 256, 256)
        jambs_std = [(0, -256, 0, 32, -96, 256), (0, 96, 0, 32, 160, 256)]

        def slope_lintel(y0, y1, z0, k):
            faces = [
                (0.0, k, -1.0, k * y0 - z0),
                (0.0, 0.0, 1.0, 256.0),
                (-1.0, 0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0, 32.0),
                (0.0, -1.0, 0.0, -y0),
                (0.0, 1.0, 0.0, y1),
            ]
            return _convex_poly_hulls(faces, (0.0, y0, min(z0, z0 + k * (y1 - y0)), 32.0, y1, 256.0))

        def slope_lintel_down(y0, y1, z1, k):
            faces = [
                (0.0, -k, -1.0, -(z1 + k * y1)),
                (0.0, 0.0, 1.0, 256.0),
                (-1.0, 0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0, 32.0),
                (0.0, -1.0, 0.0, -y0),
                (0.0, 1.0, 0.0, y1),
            ]
            return _convex_poly_hulls(faces, (0.0, y0, z1, 32.0, y1, 256.0))

        with tempfile.TemporaryDirectory() as td:
            # 1. Nearly-flat 1:48 soffit (48 -> 61.3 over 640u) -> flagged
            p_h = pathlib.Path(td) / 'slope_1_48.bsp'
            _write_boxes_room_bsp(
                p_h,
                bounds=bounds_wide,
                solid_boxes=jambs_wide,
                solid_hulls=[slope_lintel(-320.0, 320.0, 48.0, 1.0 / 48.0)],
                spawns=spawns,
            )
            vos_h = vprofile.profile(str(p_h), check_only=True, map_json=False)['_check']['vertical_openings']
            self.assertEqual(len(vos_h), 1, vos_h)
            self.assertEqual(vos_h[0]['kind'], 'lintel')
            self.assertGreaterEqual(vos_h[0]['span'], 384)
            self.assertAlmostEqual(vos_h[0]['clearance'], 48.0, delta=0.5)

            # 2. Shallow 1:16 soffit (40 -> 80 over 640u) -> flagged
            p_g = pathlib.Path(td) / 'slope_1_16.bsp'
            _write_boxes_room_bsp(
                p_g,
                bounds=bounds_wide,
                solid_boxes=jambs_wide,
                solid_hulls=[slope_lintel(-320.0, 320.0, 40.0, 1.0 / 16.0)],
                spawns=spawns,
            )
            vos_g = vprofile.profile(str(p_g), check_only=True, map_json=False)['_check']['vertical_openings']
            self.assertEqual(len(vos_g), 1, vos_g)
            self.assertGreaterEqual(vos_g[0]['span'], 256)

            # 3. Shallow 32u-tread 4u-riser steps (1:8 average: 44/48/52/56 -> 72) -> flagged
            p_i = pathlib.Path(td) / 'treads_4u_risers.bsp'
            _write_boxes_room_bsp(
                p_i,
                bounds=bounds_std,
                solid_boxes=jambs_std + [
                    (0, -96, 44, 32, -64, 256),
                    (0, -64, 48, 32, -32, 256),
                    (0, -32, 52, 32, 0, 256),
                    (0, 0, 56, 32, 32, 256),
                    (0, 32, 72, 32, 96, 256),
                ],
                spawns=spawns,
            )
            vos_i = vprofile.profile(str(p_i), check_only=True, map_json=False)['_check']['vertical_openings']
            self.assertEqual(len(vos_i), 1, vos_i)
            self.assertEqual(vos_i[0]['span'], 128)

            # 4. Genuine 1:4 stairs (32u treads, 8u risers: 40/48/56 -> 72) -> exempt
            p_i2 = pathlib.Path(td) / 'treads_8u_risers.bsp'
            _write_boxes_room_bsp(
                p_i2,
                bounds=bounds_std,
                solid_boxes=jambs_std + [
                    (0, -96, 40, 32, -64, 256),
                    (0, -64, 48, 32, -32, 256),
                    (0, -32, 56, 32, 0, 256),
                    (0, 0, 72, 32, 96, 256),
                ],
                spawns=spawns,
            )
            self.assertEqual(
                vprofile.profile(str(p_i2), check_only=True, map_json=False)['_check']['vertical_openings'],
                [],
            )

            # 5. Double-tapered soffit (0.25 slope + flat 64u @ 48u + 0.25 slope) -> exact 64u flat part
            p_j = pathlib.Path(td) / 'slope_flat64_slope.bsp'
            _write_boxes_room_bsp(
                p_j,
                bounds=bounds_std,
                solid_boxes=jambs_std + [(0, -32, 48, 32, 32, 256)],
                solid_hulls=[slope_lintel_down(-96.0, -32.0, 48.0, 0.25), slope_lintel(32.0, 96.0, 48.0, 0.25)],
                spawns=spawns,
            )
            vos_j = vprofile.profile(str(p_j), check_only=True, map_json=False)['_check']['vertical_openings']
            self.assertEqual(len(vos_j), 1, vos_j)
            self.assertEqual((vos_j[0]['y0'], vos_j[0]['y1'], vos_j[0]['span']), (-32, 32, 64))

    @staticmethod
    def _rotated_ramp_hull(slope, angle_deg, *, half_w=48.0, half_l=192.0, z_center=56.0, thickness=16.0):
        th = math.radians(angle_deg)
        ca, sa = math.cos(th), math.sin(th)
        faces = [
            (-slope * ca, -slope * sa, 1.0, z_center + thickness),
            (slope * ca, slope * sa, -1.0, -z_center),
            (-ca, -sa, 0.0, half_l),
            (ca, sa, 0.0, half_l),
            (sa, -ca, 0.0, half_w),
            (-sa, ca, 0.0, half_w),
        ]
        xs, ys, zs = [], [], []
        for su in (-half_l, half_l):
            for sv in (-half_w, half_w):
                xs.append(su * ca - sv * sa)
                ys.append(su * sa + sv * ca)
                zs.append(slope * su + z_center)
                zs.append(slope * su + z_center + thickness)
        return _convex_poly_hulls(faces, (min(xs), min(ys), min(zs), max(xs), max(ys), max(zs)))

    @staticmethod
    def _rotated_box_hull(angle_deg, u0, u1, v0, v1, z0, z1):
        th = math.radians(angle_deg)
        ca, sa = math.cos(th), math.sin(th)
        faces = [
            (-ca, -sa, 0.0, -u0),
            (ca, sa, 0.0, u1),
            (sa, -ca, 0.0, -v0),
            (-sa, ca, 0.0, v1),
            (0.0, 0.0, -1.0, -z0),
            (0.0, 0.0, 1.0, z1),
        ]
        xs, ys = [], []
        for su in (u0, u1):
            for sv in (v0, v1):
                xs.append(su * ca - sv * sa)
                ys.append(su * sa + sv * ca)
        return _convex_poly_hulls(faces, (min(xs), min(ys), float(z0), max(xs), max(ys), float(z1)))

    @staticmethod
    def _rotated_taper_wing_hull(angle_deg, u0, u1, v0, v1, z_at_u0, slope, thickness=16.0):
        th = math.radians(angle_deg)
        ca, sa = math.cos(th), math.sin(th)
        faces = [
            (-slope * ca, -slope * sa, 1.0, z_at_u0 + thickness - slope * u0),
            (slope * ca, slope * sa, -1.0, slope * u0 - z_at_u0),
            (-ca, -sa, 0.0, -u0),
            (ca, sa, 0.0, u1),
            (sa, -ca, 0.0, -v0),
            (-sa, ca, 0.0, v1),
        ]
        xs, ys, zs = [], [], []
        for su in (u0, u1):
            for sv in (v0, v1):
                xs.append(su * ca - sv * sa)
                ys.append(su * sa + sv * ca)
                zb = z_at_u0 + slope * (su - u0)
                zs.append(zb)
                zs.append(zb + thickness)
        return _convex_poly_hulls(faces, (min(xs), min(ys), min(zs), max(xs), max(ys), max(zs)))

    @staticmethod
    def _bevelled_slab_hull(angle_deg, flat_size, z_flat=48.0, slope=0.25, bevel_len=96.0, thickness=16.0):
        th = math.radians(angle_deg)
        ca, sa = math.cos(th), math.sin(th)
        hf = flat_size / 2.0
        outer = hf + bevel_len
        z_top = z_flat + bevel_len * slope + thickness
        faces = [
            (0.0, 0.0, 1.0, z_top),
            (0.0, 0.0, -1.0, -z_flat),
            (slope * ca, slope * sa, -1.0, slope * hf - z_flat),
            (-slope * ca, -slope * sa, -1.0, slope * hf - z_flat),
            (-slope * sa, slope * ca, -1.0, slope * hf - z_flat),
            (slope * sa, -slope * ca, -1.0, slope * hf - z_flat),
            (-ca, -sa, 0.0, outer),
            (ca, sa, 0.0, outer),
            (sa, -ca, 0.0, outer),
            (-sa, ca, 0.0, outer),
        ]
        xs, ys = [], []
        for su in (-outer, outer):
            for sv in (-outer, outer):
                xs.append(su * ca - sv * sa)
                ys.append(su * sa + sv * ca)
        return _convex_poly_hulls(faces, (min(xs), min(ys), float(z_flat), max(xs), max(ys), float(z_top)))

    def test_vprofile_exempts_freestanding_rotated_and_wide_diagonal_ramps(self):
        # CDEFG-157: freestanding 1:2 / 1:3 / 1:4 ramps rotated off-axis (0..82.5 deg, incl. 27-33
        # and 60 deg) and wide diagonal ramps (half_w >= 80u at 45 deg) must not produce false
        # lintel findings when their 2D clearance gradient rises smoothly into >=32u-wide >56u space.
        bounds = (-384, -384, 0, 384, 384, 256)
        spawns = [(-300, -300, 24), (300, 300, 24)]
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            for sname, slope in (('1:2', 0.5), ('1:3', 1.0 / 3.0), ('1:4', 0.25)):
                for ang in (0.0, 15.0, 27.0, 30.0, 33.0, 45.0, 60.0, 75.0, 82.5):
                    with self.subTest(slope=sname, angle=ang, half_w=48.0):
                        p = tdp / f'rot_{sname.replace(":", "_")}_{ang}.bsp'
                        _write_boxes_room_bsp(
                            p,
                            bounds=bounds,
                            solid_hulls=[self._rotated_ramp_hull(slope, ang, half_w=48.0)],
                            spawns=spawns,
                        )
                        vos = vprofile.profile(str(p), check_only=True, map_json=False)['_check']['vertical_openings']
                        self.assertEqual(vos, [], vos)

            for sname, slope, ang, hw in (
                ('1:4', 0.25, 45.0, 80.0),
                ('1:4', 0.25, 45.0, 128.0),
                ('1:3', 1.0 / 3.0, 45.0, 80.0),
                ('1:3', 1.0 / 3.0, 45.0, 128.0),
                ('1:4', 0.25, 30.0, 80.0),
            ):
                with self.subTest(slope=sname, angle=ang, half_w=hw):
                    p = tdp / f'wide_{sname.replace(":", "_")}_{ang}_{hw}.bsp'
                    _write_boxes_room_bsp(
                        p,
                        bounds=bounds,
                        solid_hulls=[self._rotated_ramp_hull(slope, ang, half_w=hw)],
                        spawns=spawns,
                    )
                    vos = vprofile.profile(str(p), check_only=True, map_json=False)['_check']['vertical_openings']
                    self.assertEqual(vos, [], vos)

    def test_vprofile_flags_rotated_negative_controls_walled_shallow_slab_and_hybrids(self):
        # Negative controls for 2D ramp taper exemption: rotated walled ramps, rotated shallow
        # 1:8 / 1:16 soffits, rotated flat 48u slabs, rotated flat+taper hybrids, crossing-sloped
        # 1:4 doorways (open air on downhill lip), and flat-step ceilings must all remain flagged.
        bounds = (-384, -384, 0, 384, 384, 256)
        spawns = [(-300, -300, 24), (300, 300, 24)]
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)

            # 1. Rotated walled ramps (solid wall capping u >= 0, plus 16u < 32u slit before wall)
            for ang, wall_u0 in ((15.0, 0.0), (75.0, 0.0), (0.0, 16.0)):
                with self.subTest(case='walled_ramp', angle=ang, wall_u0=wall_u0):
                    p = tdp / f'walled_{ang}_{wall_u0}.bsp'
                    _write_boxes_room_bsp(
                        p,
                        bounds=bounds,
                        solid_hulls=[
                            self._rotated_ramp_hull(0.25, ang, half_w=48.0),
                            self._rotated_box_hull(ang, wall_u0, 192.0, -48.0, 48.0, 0.0, 256.0),
                        ],
                        spawns=spawns,
                    )
                    vos = vprofile.profile(str(p), check_only=True, map_json=False)['_check']['vertical_openings']
                    self.assertTrue(vos, f'expected walled ramp ang={ang} u0={wall_u0} to be flagged')
                    self.assertEqual(vos[0]['kind'], 'lintel')
                    self.assertLessEqual(vos[0]['clearance'], 56.5)

            # 2. Rotated shallow tilted soffits (1:8 and 1:16)
            for sname, slope in (('1:8', 0.125), ('1:16', 0.0625)):
                for ang in (30.0, 45.0, 60.0):
                    with self.subTest(case='shallow_soffit', slope=sname, angle=ang):
                        p = tdp / f'shallow_{sname.replace(":", "_")}_{ang}.bsp'
                        _write_boxes_room_bsp(
                            p,
                            bounds=bounds,
                            solid_hulls=[self._rotated_ramp_hull(slope, ang, half_w=48.0, half_l=256.0)],
                            spawns=spawns,
                        )
                        vos = vprofile.profile(str(p), check_only=True, map_json=False)['_check']['vertical_openings']
                        self.assertTrue(vos, f'expected shallow {sname} ang={ang} to be flagged')
                        self.assertEqual(vos[0]['kind'], 'lintel')

            # 3. Rotated flat 48u floating slabs
            for ang in (30.0, 45.0):
                with self.subTest(case='flat_slab', angle=ang):
                    p = tdp / f'slab_{ang}.bsp'
                    _write_boxes_room_bsp(
                        p,
                        bounds=bounds,
                        solid_hulls=[self._rotated_box_hull(ang, -48.0, 48.0, -64.0, 64.0, 48.0, 64.0)],
                        spawns=spawns,
                    )
                    vos = vprofile.profile(str(p), check_only=True, map_json=False)['_check']['vertical_openings']
                    self.assertTrue(vos, f'expected flat slab ang={ang} to be flagged')
                    self.assertAlmostEqual(vos[0]['clearance'], 48.0, delta=0.5)

            # 4. Rotated flat (48u) + 1:4 taper hybrids -> flat portion remains flagged
            for ang in (30.0, 45.0, 60.0):
                with self.subTest(case='flat_plus_taper', angle=ang):
                    th = math.radians(ang)
                    ca, sa = math.cos(th), math.sin(th)
                    flat_box = self._rotated_box_hull(ang, -128.0, 0.0, -48.0, 48.0, 48.0, 64.0)
                    taper_faces = [
                        (-0.25 * ca, -0.25 * sa, 1.0, 64.0),
                        (0.25 * ca, 0.25 * sa, -1.0, -48.0),
                        (-ca, -sa, 0.0, 0.0),
                        (ca, sa, 0.0, 128.0),
                        (sa, -ca, 0.0, 48.0),
                        (-sa, ca, 0.0, 48.0),
                    ]
                    xs, ys, zs = [], [], []
                    for su in (0.0, 128.0):
                        for sv in (-48.0, 48.0):
                            xs.append(su * ca - sv * sa)
                            ys.append(su * sa + sv * ca)
                            zs.append(48.0 + 0.25 * su)
                            zs.append(64.0 + 0.25 * su)
                    taper_hull = _convex_poly_hulls(
                        taper_faces, (min(xs), min(ys), min(zs), max(xs), max(ys), max(zs))
                    )
                    p = tdp / f'flat_taper_{ang}.bsp'
                    _write_boxes_room_bsp(
                        p, bounds=bounds, solid_hulls=[flat_box, taper_hull], spawns=spawns
                    )
                    vos = vprofile.profile(str(p), check_only=True, map_json=False)['_check']['vertical_openings']
                    self.assertTrue(vos, f'expected rotated flat+taper ang={ang} to stay flagged')
                    self.assertAlmostEqual(vos[0]['clearance'], 48.0, delta=0.5)

            # 5. Crossing-sloped 1:4 doorway (44 -> 60 across 64u wall, open air on downhill side)
            h0_cross = [
                (-1.0, 0.0, 0.0, 32.0), (1.0, 0.0, 0.0, 32.0),
                (0.0, -1.0, 0.0, 48.0), (0.0, 1.0, 0.0, 48.0),
                (0.0, 0.0, 1.0, 192.0), (-0.25, 0.0, -1.0, -52.0),
            ]
            p_cross = tdp / 'cross_sloped_1_4.bsp'
            _write_boxes_room_bsp(
                p_cross,
                bounds=(-256, -128, 0, 256, 256, 192),
                solid_boxes=[(-32, -128, 0, 32, -48, 192), (-32, 48, 0, 32, 96, 192)],
                solid_hulls=[_convex_poly_hulls(h0_cross, (-32.0, -48.0, 44.0, 32.0, 48.0, 192.0))],
                spawns=[(-144, 0, 24), (144, 0, 24)],
            )
            vos_cross = vprofile.profile(str(p_cross), check_only=True, map_json=False)['_check']['vertical_openings']
            self.assertEqual(len(vos_cross), 1, vos_cross)
            self.assertLessEqual(vos_cross[0]['clearance'], 48.5)

            # 6. Flat 48u soffit adjacent to a 64u flat ceiling step (not a ramp)
            p_step = tdp / 'step_48_64.bsp'
            _write_boxes_room_bsp(
                p_step,
                bounds=(-256, -256, 0, 256, 256, 256),
                solid_boxes=[
                    (0, -256, 0, 32, -96, 256),
                    (0, 96, 0, 32, 160, 256),
                    (0, -96, 48, 32, -48, 256),
                    (0, -48, 64, 32, 96, 256),
                ],
                spawns=[(-128, 0, 24), (128, 0, 24)],
            )
            vos_step = vprofile.profile(str(p_step), check_only=True, map_json=False)['_check']['vertical_openings']
            self.assertEqual(len(vos_step), 1, vos_step)
            self.assertAlmostEqual(vos_step[0]['clearance'], 48.0, delta=0.5)
            self.assertEqual(vos_step[0]['span'], 48)

            # 7. Double-tapered soffits (taper / flat / taper, J-style) rotated off-axis and 2-sided squares
            for ang in (0.0, 30.0, 45.0, 60.0, 135.0, 210.0):
                with self.subTest(case='double_taper_j', angle=ang):
                    p = tdp / f'double_taper_j_{ang}.bsp'
                    _write_boxes_room_bsp(
                        p,
                        bounds=bounds,
                        solid_hulls=[
                            self._rotated_box_hull(ang, -32.0, 32.0, -48.0, 48.0, 48.0, 64.0),
                            self._rotated_taper_wing_hull(ang, 32.0, 128.0, -48.0, 48.0, 48.0, 0.25),
                            self._rotated_taper_wing_hull(ang, -128.0, -32.0, -48.0, 48.0, 72.0, -0.25),
                        ],
                        spawns=spawns,
                    )
                    vos = vprofile.profile(str(p), check_only=True, map_json=False)['_check']['vertical_openings']
                    self.assertTrue(vos, f'expected double-tapered J hybrid ang={ang} to stay flagged')
                    self.assertAlmostEqual(vos[0]['clearance'], 48.0, delta=0.5)

            for flat_sz in (64.0, 96.0, 128.0):
                with self.subTest(case='two_sided_taper_square', size=flat_sz, angle=45.0):
                    hf = flat_sz / 2.0
                    p = tdp / f'two_sided_sq_{flat_sz}.bsp'
                    _write_boxes_room_bsp(
                        p,
                        bounds=bounds,
                        solid_hulls=[
                            self._rotated_box_hull(45.0, -hf, hf, -hf, hf, 48.0, 64.0),
                            self._rotated_taper_wing_hull(45.0, hf, hf + 96.0, -hf, hf, 48.0, 0.25),
                            self._rotated_taper_wing_hull(45.0, -hf - 96.0, -hf, -hf, hf, 72.0, -0.25),
                        ],
                        spawns=spawns,
                    )
                    vos = vprofile.profile(str(p), check_only=True, map_json=False)['_check']['vertical_openings']
                    self.assertTrue(vos, f'expected 2-sided tapered square size={flat_sz} ang=45 to stay flagged')
                    self.assertAlmostEqual(vos[0]['clearance'], 48.0, delta=0.5)

            # 8. 4-sided bevelled floating slabs (flat 48u underside with 1:4 tapers on all 4 edges)
            for flat_sz in (64.0, 96.0, 128.0):
                for ang in (0.0, 30.0, 45.0):
                    with self.subTest(case='four_sided_bevelled_slab', size=flat_sz, angle=ang):
                        p = tdp / f'bevel_slab_{flat_sz}_{ang}.bsp'
                        _write_boxes_room_bsp(
                            p,
                            bounds=bounds,
                            solid_hulls=[self._bevelled_slab_hull(ang, flat_sz)],
                            spawns=spawns,
                        )
                        vos = vprofile.profile(str(p), check_only=True, map_json=False)['_check']['vertical_openings']
                        self.assertTrue(vos, f'expected 4-sided bevelled slab size={flat_sz} ang={ang} to stay flagged')
                        self.assertAlmostEqual(vos[0]['clearance'], 48.0, delta=0.5)


@unittest.skipUnless(HAS_NUMBA, 'numba required for vprofile tests')
class TestVprofileOverlookAndCheckOnly(unittest.TestCase):
    def test_overlook_sight_batch_matches_reference_los_and_check_only_parity(self):
        import numpy as np

        # Multi-level synthetic BSP29: upper west ledge (z=128), upper east ledge (z=128),
        # central partition baffle (z=0..96) creating mixed visible/occluded sightlines,
        # lower pit floor (z=0), spawns, and key items.
        solids = [
            (0, 0, 0, 160, 320, 128),
            (384, 0, 0, 512, 160, 128),
            (224, 96, 0, 272, 224, 96),
        ]
        spawns = [(80, 80, 152), (320, 64, 24)]
        extra_ents = [
            {'classname': 'item_armorInv', 'origin': '448 80 136'},
            {'classname': 'weapon_rocketlauncher', 'origin': '80 240 136'},
            {'classname': 'info_player_start', 'origin': '80 80 152'},
        ]
        with tempfile.TemporaryDirectory() as td:
            bsp = pathlib.Path(td) / 'multi_level.bsp'
            _write_boxes_room_bsp(
                bsp,
                bounds=(0, 0, 0, 512, 320, 288),
                solid_boxes=solids,
                spawns=spawns,
                extra_ents=extra_ents,
            )
            G = vprofile.build_floor_graph(str(bsp))
            B, nodes, F, R, cxy, root0 = G['bsp'], G['nodes'], G['F'], G['R'], G['cxy'], G['root0']
            reach = np.nonzero(R)[0]
            rng = np.random.default_rng(1)
            smp = reach if len(reach) <= 900 else rng.choice(reach, 900, replace=False)
            P = np.array(
                [(cxy(nodes[n][0], nodes[n][1])[0], cxy(nodes[n][0], nodes[n][1])[1], F[n]) for n in smp],
                dtype=np.float64,
            ).reshape(-1, 3)

            over_nb, vis_all_nb, vis_x_nb = vprofile._overlook_sight_batch(
                root0, B.nplane, B.nchild, B.lcont, B.pn, B.pd, P
            )
            over_py = np.zeros(len(smp), bool)
            vis_all_py = vis_x_py = 0
            for a in range(len(smp)):
                d = np.hypot(P[:, 0] - P[a, 0], P[:, 1] - P[a, 1])
                for b in np.nonzero((d <= 1200) & (d > 0))[0]:
                    if vprofile._los(
                        root0, B.nplane, B.nchild, B.lcont, B.pn, B.pd,
                        P[a, 0], P[a, 1], P[a, 2] + vprofile.EYE,
                        P[b, 0], P[b, 1], P[b, 2] + vprofile.BODY,
                    ):
                        vis_all_py += 1
                        dz = P[b, 2] - P[a, 2]
                        if abs(dz) >= 64:
                            vis_x_py += 1
                        if dz <= -64:
                            over_py[a] = True

            self.assertTrue(np.array_equal(over_nb, over_py))
            self.assertEqual(int(vis_all_nb), vis_all_py)
            self.assertEqual(int(vis_x_nb), vis_x_py)
            self.assertGreater(vis_x_py, 0)

            for kwargs in (
                dict(mode='arena', rj=False),
                dict(mode='arena', rj=True),
                dict(mode='race', rj=False),
                dict(mode='sp', map_json=False),
            ):
                with self.subTest(**kwargs):
                    full = vprofile.profile(str(bsp), check_only=False, **kwargs)
                    fast = vprofile.profile(str(bsp), check_only=True, **kwargs)
                    self.assertEqual(fast['_check'], full['_check'])
                    for k in (
                        'map', 'bsp_format', 'spawns', 'floor_area_k', 'footprint_k',
                        'stacking', 'stacked_share', 'height_span', 'height_full',
                        'eff_levels', 'dominant_level', 'stair_runs', 'drop_sites',
                        'jump_sites', 'teleporters', 'pads', 'plats',
                    ):
                        self.assertEqual(fast[k], full[k], k)
                    self.assertIsNotNone(full['overlook_share'])
                    self.assertIsNotNone(full['cross_level_sight'])
                    self.assertIsNotNone(full['travel_median'])
                    self.assertIsNone(fast['overlook_share'])
                    self.assertIsNone(fast['cross_level_sight'])
                    self.assertIsNone(fast['travel_median'])
                    self.assertIsNone(fast['travel_p90'])
                    self.assertNotIn('rj_routing', fast)
                    self.assertNotIn('high_ground_counterability', fast)


class TestCliAllowAbbrev(unittest.TestCase):
    def test_all_qmap_argument_parsers_disable_allow_abbrev(self):
        import ast

        missing = []
        found = 0
        for p in sorted(QMAP_DIR.glob('*.py')):
            tree = ast.parse(p.read_text(encoding='utf-8'), str(p))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    fn = node.func
                    name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else '')
                    if name in ('ArgumentParser', 'add_parser'):
                        found += 1
                        kw = {k.arg: k.value for k in node.keywords}
                        val = kw.get('allow_abbrev')
                        if not (isinstance(val, ast.Constant) and val.value is False):
                            missing.append(f'{p.name}:{node.lineno} {name}()')
        self.assertGreaterEqual(found, 15)
        self.assertEqual(missing, [], f'Parsers missing allow_abbrev=False: {missing}')

    def test_non_numba_qmap_clis_reject_abbreviated_flags(self):
        cases = (
            ('episode.py', ['init', 'out', '--mod', 'ep1', '--maps', 'e1m1', '--shar']),
            ('texcheck.py', ['dummy.map', '--rep', 'out.json']),
            ('pick_spawns.py', ['dummy.json', '--mod', 'duel']),
            ('itemcheck.py', ['g.json', 'd.txt', '--js', 'out.json']),
        )
        for script, argv in cases:
            with self.subTest(script=script, argv=argv):
                proc = subprocess.run(
                    [sys.executable, str(QMAP_DIR / script), *argv],
                    capture_output=True, text=True,
                )
                self.assertEqual(proc.returncode, 2, msg=f'stdout={proc.stdout!r}\nstderr={proc.stderr!r}')
                self.assertIn('unrecognized arguments', proc.stderr)


@unittest.skipUnless(HAS_NUMBA, 'profile tools require numba')
class TestProfileCliPngFlags(unittest.TestCase):
    def test_all_profile_tools_reject_abbreviated_conflicting_and_multi_bsp_png_flags(self):
        import combatprofile
        import ctfprofile
        import duelprofile
        import itemprofile
        import trafficprofile
        import io
        from contextlib import redirect_stderr

        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            a = str(td_p / 'a.bsp')
            b = str(td_p / 'b.bsp')
            out_png = td_p / 'figs' / 'out.png'
            out_dir = str(td_p / 'figs_dir')

            tools = (
                ('vprofile', vprofile.main, ['--png-d', out_dir], ['--targ'],
                 '--png supports a single input map', 'mutually exclusive'),
                ('ctfprofile', ctfprofile.main, ['--png-d', out_dir], ['--no-ho'],
                 '--png supports a single input map', 'mutually exclusive'),
                ('itemprofile', itemprofile.main, ['--png-d', out_dir], ['--inv'],
                 '--png requires a single map', 'mutually exclusive'),
                ('combatprofile', combatprofile.main, ['--png-d', out_dir], ['--slic', '2'],
                 '--png supports a single input map', 'mutually exclusive'),
                ('duelprofile', duelprofile.main, ['--png-d', out_dir], ['--no-r'],
                 '--png requires a single map', 'mutually exclusive'),
                ('trafficprofile', trafficprofile.main, ['--png-d', out_dir], ['--max-p', '16'],
                 '--png requires one analysis', 'choose --png or --png-dir'),
            )
            for name, fn, abbrev_png, extra_abbrev, multi_err, excl_err in tools:
                for label, argv, expected_err in (
                    ('abbrev_png_dir', [a, *abbrev_png], 'unrecognized arguments'),
                    ('extra_abbrev', [a, *extra_abbrev], 'unrecognized arguments'),
                    ('multi_bsp_png', [a, b, '--png', str(out_png)], multi_err),
                    ('png_and_png_dir', [a, '--png', str(out_png), '--png-dir', out_dir], excl_err),
                ):
                    with self.subTest(tool=name, case=label):
                        err = io.StringIO()
                        with redirect_stderr(err):
                            with self.assertRaises(SystemExit) as cm:
                                fn(argv)
                        self.assertEqual(cm.exception.code, 2, msg=err.getvalue())
                        err_lines = '\n'.join(ln for ln in err.getvalue().splitlines() if 'error:' in ln)
                        self.assertIn(expected_err, err_lines, msg=err.getvalue())
                        self.assertFalse(out_png.exists(), f'{name} created {out_png} on error')

            # vprofile must also reject completely unknown flags (old manual argv loop ignored them)
            with self.subTest(tool='vprofile', case='unknown_flag'):
                err = io.StringIO()
                with redirect_stderr(err):
                    with self.assertRaises(SystemExit) as cm:
                        vprofile.main([a, '--bogus-flag'])
                self.assertEqual(cm.exception.code, 2, msg=err.getvalue())
                self.assertIn('unrecognized arguments', err.getvalue())

            # itemprofile --inventory-only + --png and --rj must fail with exit code 2
            for extra_args, expected_msg in (
                (['--inventory-only', '--png', str(out_png)], '--png and --png-dir require movement modeling'),
                (['--rj', '--inventory-only'], '--rj requires movement modeling'),
            ):
                with self.subTest(tool='itemprofile', extra_args=extra_args):
                    err = io.StringIO()
                    with redirect_stderr(err):
                        with self.assertRaises(SystemExit) as cm:
                            itemprofile.main([a, *extra_args])
                    self.assertEqual(cm.exception.code, 2, msg=err.getvalue())
                    self.assertIn(expected_msg, err.getvalue())
                    self.assertFalse(out_png.exists())

    def test_vprofile_cli_png_writes_file_not_directory_and_png_dir_writes_stem_png(self):
        import importlib.util
        if importlib.util.find_spec('matplotlib') is None:
            self.skipTest('matplotlib required for PNG output test')
        import io
        from contextlib import redirect_stdout

        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            bsp_p = td_p / 'mini_room.bsp'
            _write_boxes_room_bsp(
                bsp_p,
                bounds=(0.0, 0.0, 0.0, 256.0, 256.0, 192.0),
                spawns=[(128, 128, 24)],
            )
            out_png = td_p / 'figs' / 'custom_vprofile.png'
            out_dir = td_p / 'dir_out'

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc1 = vprofile.main([str(bsp_p), '--check', '--png', str(out_png)])
                rc2 = vprofile.main([str(bsp_p), '--check', '--png-dir', str(out_dir)])
            self.assertEqual(rc1, 0)
            self.assertEqual(rc2, 0)
            self.assertTrue(out_png.is_file(), f'--png must write a file, not dir: {out_png}')
            self.assertEqual(out_png.read_bytes()[:8], b'\x89PNG\r\n\x1a\n')
            dir_png = out_dir / 'mini_room.png'
            self.assertTrue(dir_png.is_file())
            self.assertEqual(dir_png.read_bytes()[:8], b'\x89PNG\r\n\x1a\n')

    def test_vprofile_cli_ref_defaults_to_duel_and_supports_auto(self):
        import io
        from contextlib import redirect_stdout

        with tempfile.TemporaryDirectory() as td:
            bsp_p = pathlib.Path(td) / 'small_cli.bsp'
            _write_boxes_room_bsp(
                bsp_p,
                bounds=(0.0, 0.0, 0.0, 256.0, 256.0, 192.0),
                spawns=[(128, 128, 24)],
            )
            buf_def = io.StringIO()
            with redirect_stdout(buf_def):
                rc_def = vprofile.main([str(bsp_p), '--targets'])
            self.assertEqual(rc_def, 0)
            self.assertIn('five compact QW classics)', buf_def.getvalue())
            self.assertNotIn('auto-selected', buf_def.getvalue())

            buf_auto = io.StringIO()
            with redirect_stdout(buf_auto):
                rc_auto = vprofile.main([str(bsp_p), '--targets', '--ref', 'auto'])
            self.assertEqual(rc_auto, 0)
            self.assertIn('five compact QW classics, auto-selected --ref duel)', buf_auto.getvalue())

    def test_vprofile_cli_accepts_interleaved_positional_maps(self):
        import io
        from contextlib import redirect_stdout

        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            bsp_a = td_p / 'map_a.bsp'
            bsp_b = td_p / 'map_b.bsp'
            for bsp_p in (bsp_a, bsp_b):
                _write_boxes_room_bsp(
                    bsp_p,
                    bounds=(0.0, 0.0, 0.0, 256.0, 256.0, 192.0),
                    spawns=[(128, 128, 24)],
                )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = vprofile.main([str(bsp_a), '--check', str(bsp_b)])
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn('map_a', out)
            self.assertIn('map_b', out)

    def test_vprofile_footprint_fill_and_headroom_shape_diagnostics(self):
        import io
        from contextlib import redirect_stdout

        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)

            # 1. Compact square (512x512, uniform 256u ceiling) vs L-shape vs horseshoe
            p_sq = td_p / 'compact_square.bsp'
            _write_boxes_room_bsp(
                p_sq,
                bounds=(0.0, 0.0, 0.0, 512.0, 512.0, 256.0),
                spawns=[(128, 128, 24)],
            )
            p_l = td_p / 'l_shape.bsp'
            _write_boxes_room_bsp(
                p_l,
                bounds=(0.0, 0.0, 0.0, 512.0, 512.0, 256.0),
                solid_boxes=[(160.0, 160.0, 0.0, 512.0, 512.0, 256.0)],
                spawns=[(80, 80, 24)],
            )
            p_u = td_p / 'horseshoe.bsp'
            _write_boxes_room_bsp(
                p_u,
                bounds=(0.0, 0.0, 0.0, 640.0, 512.0, 256.0),
                solid_boxes=[(160.0, 160.0, 0.0, 480.0, 512.0, 256.0)],
                spawns=[(80, 80, 24)],
            )

            r_sq = vprofile.profile(str(p_sq), map_json=False)
            r_l = vprofile.profile(str(p_l), map_json=False)
            r_u = vprofile.profile(str(p_u), map_json=False)

            self.assertEqual(r_sq['footprint_fill'], 1.0)
            self.assertLess(r_l['footprint_fill'], 0.60)
            self.assertLess(r_u['footprint_fill'], 0.70)
            self.assertGreater(r_sq['footprint_fill'], r_u['footprint_fill'])
            self.assertGreater(r_u['footprint_fill'], r_l['footprint_fill'])

            # 2. Uniform ceiling (256u) vs mixed ceiling (128u gallery + 512u hall)
            self.assertEqual(r_sq['headroom_p25'], 256)
            self.assertEqual(r_sq['headroom_p50'], 256)
            self.assertEqual(r_sq['headroom_p90'], 256)
            self.assertEqual(r_sq['headroom_ratio'], 1.0)

            p_mix = td_p / 'mixed_ceil.bsp'
            _write_boxes_room_bsp(
                p_mix,
                bounds=(0.0, 0.0, 0.0, 512.0, 256.0, 512.0),
                solid_boxes=[(0.0, 0.0, 128.0, 256.0, 256.0, 512.0)],
                spawns=[(128, 128, 24)],
            )
            r_mix = vprofile.profile(str(p_mix), map_json=False)
            self.assertEqual(r_mix['headroom_p25'], 128)
            self.assertEqual(r_mix['headroom_p90'], 512)
            self.assertEqual(r_mix['headroom_ratio'], 4.0)

            # 3. --targets prints both measures with reference ranges as advisory info (never LOW/HIGH)
            for ref in ('duel', 'large'):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    vprofile.targets(r_sq, ref=ref)
                out = buf.getvalue()
                self.assertIn('advisory shape (not pass/fail):', out)
                adv_block = out.split('advisory shape (not pass/fail):', 1)[1]
                for sk, _ in vprofile.ADVISORY_SHAPE_SPECS:
                    self.assertIn(sk, adv_block)
                    line = next(ln for ln in adv_block.splitlines() if sk in ln)
                    self.assertIn('ref ', line)
                    self.assertIn(' info ', line)
                    self.assertNotIn('LOW', line)
                    self.assertNotIn('HIGH', line)


if __name__ == '__main__':
    unittest.main()
