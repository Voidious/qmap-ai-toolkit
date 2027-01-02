"""Regression tests for qmap/collide_cmp.py (hull-0 rules, ROI merging/masking, parser hardening).

Run from the repository root:
    python3 -m unittest discover -s tests
or directly:
    python3 tests/test_collide_cmp.py
"""
import contextlib
import io
import json
import math
import pathlib
import random
import subprocess
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
QMAP_DIR = REPO_ROOT / 'qmap'
COLLIDE_CMP = QMAP_DIR / 'collide_cmp.py'
sys.path.insert(0, str(QMAP_DIR))

import collide_cmp as cc  # noqa: E402


def box_faces(x0, y0, z0, x1, y1, z1, tex='wall1', fmt='quaked', q2=''):
    if fmt == 'quaked':
        return [
            f'( {x0} {y0} {z0} ) ( {x0} {y1} {z0} ) ( {x0} {y1} {z1} ) {tex} 0 0 0 1 1{q2}',
            f'( {x1} {y0} {z0} ) ( {x1} {y0} {z1} ) ( {x1} {y1} {z1} ) {tex} 0 0 0 1 1{q2}',
            f'( {x0} {y0} {z0} ) ( {x0} {y0} {z1} ) ( {x1} {y0} {z1} ) {tex} 0 0 0 1 1{q2}',
            f'( {x0} {y1} {z0} ) ( {x1} {y1} {z0} ) ( {x1} {y1} {z1} ) {tex} 0 0 0 1 1{q2}',
            f'( {x0} {y0} {z0} ) ( {x1} {y0} {z0} ) ( {x1} {y1} {z0} ) {tex} 0 0 0 1 1{q2}',
            f'( {x0} {y0} {z1} ) ( {x0} {y1} {z1} ) ( {x1} {y1} {z1} ) {tex} 0 0 0 1 1{q2}',
        ]
    if fmt == 'valve':
        return [
            f'( {x0} {y0} {z0} ) ( {x0} {y1} {z0} ) ( {x0} {y1} {z1} ) {tex} [ 0 1 0 0 ] [ 0 0 -1 0 ] 0 1 1{q2}',
            f'( {x1} {y0} {z0} ) ( {x1} {y0} {z1} ) ( {x1} {y1} {z1} ) {tex} [ 0 1 0 0 ] [ 0 0 -1 0 ] 0 1 1{q2}',
            f'( {x0} {y0} {z0} ) ( {x0} {y0} {z1} ) ( {x1} {y0} {z1} ) {tex} [ 1 0 0 0 ] [ 0 0 -1 0 ] 0 1 1{q2}',
            f'( {x0} {y1} {z0} ) ( {x1} {y1} {z0} ) ( {x1} {y1} {z1} ) {tex} [ 1 0 0 0 ] [ 0 0 -1 0 ] 0 1 1{q2}',
            f'( {x0} {y0} {z0} ) ( {x1} {y0} {z0} ) ( {x1} {y1} {z0} ) {tex} [ 1 0 0 0 ] [ 0 -1 0 0 ] 0 1 1{q2}',
            f'( {x0} {y0} {z1} ) ( {x0} {y1} {z1} ) ( {x1} {y1} {z1} ) {tex} [ 1 0 0 0 ] [ 0 -1 0 0 ] 0 1 1{q2}',
        ]
    m = '( ( 0.015625 0 0 ) ( 0 0.015625 0 ) )'
    return [
        f'( {x0} {y0} {z0} ) ( {x0} {y1} {z0} ) ( {x0} {y1} {z1} ) {m} {tex} 0 0 0',
        f'( {x1} {y0} {z0} ) ( {x1} {y0} {z1} ) ( {x1} {y1} {z1} ) {m} {tex} 0 0 0',
        f'( {x0} {y0} {z0} ) ( {x0} {y0} {z1} ) ( {x1} {y0} {z1} ) {m} {tex} 0 0 0',
        f'( {x0} {y1} {z0} ) ( {x1} {y1} {z0} ) ( {x1} {y1} {z1} ) {m} {tex} 0 0 0',
        f'( {x0} {y0} {z0} ) ( {x1} {y0} {z0} ) ( {x1} {y1} {z0} ) {m} {tex} 0 0 0',
        f'( {x0} {y0} {z1} ) ( {x0} {y1} {z1} ) ( {x1} {y1} {z1} ) {m} {tex} 0 0 0',
    ]


def brush_block(faces, open_tok='{', close_tok='}'):
    return f'{open_tok}\n' + '\n'.join(faces) + f'\n{close_tok}'


def bp_brush(faces, header='brushDef', o1='{', o2='{', c2='}', c1='}'):
    hdr = f'{header}\n' if header else ''
    return f'{o1}\n{hdr}{o2}\n' + '\n'.join(faces) + f'\n{c2}\n{c1}'


def sealed_room():
    walls = [
        brush_block(box_faces(-272, -272, -272, -256, 272, 272)),
        brush_block(box_faces(256, -272, -272, 272, 272, 272)),
        brush_block(box_faces(-256, -272, -272, 256, -256, 272)),
        brush_block(box_faces(-256, 256, -272, 256, 272, 272)),
        brush_block(box_faces(-256, -256, -272, 256, 256, -256)),
        brush_block(box_faces(-256, -256, 256, 256, 256, 272)),
    ]
    return (
        '{\n"classname" "worldspawn"\n' + '\n'.join(walls) + '\n}\n'
        '{\n"classname" "info_player_start"\n"origin" "128 128 0"\n}\n'
    )


def entity_block(classname, *brushes, extra_epairs=''):
    body = f'"classname" "{classname}"\n' if classname is not None else ''
    return '{\n' + body + extra_epairs + '\n'.join(brushes) + '\n}\n'


def parse_map_text(txt):
    with tempfile.TemporaryDirectory() as td:
        mp = pathlib.Path(td) / 't.map'
        mp.write_text(txt, encoding='utf-8', newline='\n')
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            out = cc.brushes(str(mp))
        return {k: len(v) for k, v in out.items() if v}, err.getvalue().strip()


def run_cli(txt_a, txt_b, extra_args=()):
    with tempfile.TemporaryDirectory() as td:
        pa, pb = pathlib.Path(td) / 'a.map', pathlib.Path(td) / 'b.map'
        pa.write_text(txt_a, encoding='utf-8', newline='\n')
        pb.write_text(txt_b, encoding='utf-8', newline='\n')
        r = subprocess.run(
            [sys.executable, str(COLLIDE_CMP), str(pa), str(pb), *extra_args],
            capture_output=True, text=True,
        )
        return r.returncode, r.stdout.strip(), r.stderr.strip()


def brute_diff_aabb(A, B, step):
    """Independent whole-grid occupancy symmetric difference for axis-aligned boxes."""
    all_b = A + B
    if not all_b:
        return 0
    lo = np.min([b[0] for b in all_b], axis=0)
    hi = np.max([b[1] for b in all_b], axis=0)
    ilo = [math.floor(float(v) / step) for v in lo]
    ihi = [max(l + 1, math.ceil(float(v) / step)) for l, v in zip(ilo, hi)]
    nx, ny, nz = ihi[0] - ilo[0], ihi[1] - ilo[1], ihi[2] - ilo[2]
    xs = (ilo[0] + np.arange(nx) + 0.5) * step
    ys = (ilo[1] + np.arange(ny) + 0.5) * step
    zs = (ilo[2] + np.arange(nz) + 0.5) * step

    def occ(bs):
        g = np.zeros((nx, ny, nz), bool)
        for blo, bhi, _, _, _ in bs:
            mx = (xs >= blo[0] - 1e-4) & (xs <= bhi[0] + 1e-4)
            my = (ys >= blo[1] - 1e-4) & (ys <= bhi[1] + 1e-4)
            mz = (zs >= blo[2] - 1e-4) & (zs <= bhi[2] + 1e-4)
            g |= mx[:, None, None] & my[None, :, None] & mz[None, None, :]
        return g

    return int((occ(A) ^ occ(B)).sum())


class TestHull0AndEntityRules(unittest.TestCase):
    def test_entity_texture_matrix(self):
        """Full 7x11 (entity x texture) matrix matching live-qbsp player + hull-0 rules."""
        solid_ents = ('worldspawn', 'func_group', 'func_detail', 'func_detail_wall', 'func_detail_fence')
        # Expected added brush counts per class for a single cube of each texture.
        expected_by_ent = {}
        for ent in solid_ents:
            expected_by_ent[ent] = {
                'wall1':    {'solid': 1, 'proj': 1},
                'skip':     {'solid': 1, 'proj': 1},
                'trigger':  {'solid': 1, 'proj': 1},
                'clip':     {'solid': 1},
                'sky1':     {'solid': 1, 'sky': 1},
                '*water':   {'water': 1},
                '*slime':   {'slime': 1},
                '*lava':    {'lava': 1},
                'hint':     {},
                'hintskip': {},
                'origin':   {},
            }
        expected_by_ent['func_detail_illusionary'] = {
            'wall1':    {},
            'skip':     {},
            'trigger':  {},
            'clip':     {},
            'sky1':     {'sky': 1},
            '*water':   {'water': 1},
            '*slime':   {'slime': 1},
            '*lava':    {'lava': 1},
            'hint':     {},
            'hintskip': {},
            'origin':   {},
        }
        expected_by_ent['func_illusionary_visblocker'] = {
            'wall1':    {},
            'skip':     {},
            'trigger':  {},
            'clip':     {'solid': 1},
            'sky1':     {},
            '*water':   {},
            '*slime':   {},
            '*lava':    {},
            'hint':     {},
            'hintskip': {},
            'origin':   {},
        }
        for ent, tex_map in expected_by_ent.items():
            for tex, exp in tex_map.items():
                with self.subTest(entity=ent, texture=tex):
                    txt = entity_block(ent, brush_block(box_faces(-64, -64, -64, 64, 64, 64, tex)))
                    got, _ = parse_map_text(txt)
                    self.assertEqual(got, exp)

    def test_hull0_cli_scenarios(self):
        base = entity_block('worldspawn', brush_block(box_faces(-256, -256, -256, 256, 256, -240, 'wall1')))
        cube = lambda tex: brush_block(box_faces(0, 0, 0, 64, 64, 64, tex))

        scenarios = [
            ('wall -> clip',
             base + entity_block('worldspawn', cube('wall1')),
             base + entity_block('worldspawn', cube('clip')),
             1, ('collision identical', 'PROJECTILE COLLISION DIFFERS')),
            ('wall -> sky1',
             base + entity_block('worldspawn', cube('wall1')),
             base + entity_block('worldspawn', cube('sky1')),
             1, ('collision identical', 'PROJECTILE COLLISION DIFFERS', 'SKY CONTENTS DIFFER')),
            ('wall -> skip',
             base + entity_block('worldspawn', cube('wall1')),
             base + entity_block('worldspawn', cube('skip')),
             0, ('collision identical', 'hull-0/contents identical: projectile collision')),
            ('wall -> trigger',
             base + entity_block('worldspawn', cube('wall1')),
             base + entity_block('worldspawn', cube('trigger')),
             0, ('collision identical',)),
            ('clip -> sky1',
             base + entity_block('worldspawn', cube('clip')),
             base + entity_block('worldspawn', cube('sky1')),
             1, ('collision identical', 'SKY CONTENTS DIFFER')),
            ('func_detail wall -> clip',
             base + entity_block('func_detail', cube('wall1')),
             base + entity_block('func_detail', cube('clip')),
             1, ('PROJECTILE COLLISION DIFFERS',)),
            ('func_detail_illusionary sky1',
             base,
             base + entity_block('func_detail_illusionary', cube('sky1')),
             1, ('collision identical', 'SKY CONTENTS DIFFER')),
            ('func_detail_illusionary sky1+hint',
             base,
             base + entity_block('func_detail_illusionary', cube('sky1').replace('sky1', 'hint', 1)),
             0, ('collision identical',)),
            ('func_detail_illusionary wall1',
             base,
             base + entity_block('func_detail_illusionary', cube('wall1')),
             0, ('collision identical',)),
            ('func_detail_illusionary clip',
             base,
             base + entity_block('func_detail_illusionary', cube('clip')),
             0, ('collision identical',)),
            ('visblocker clip added',
             base,
             base + entity_block('func_illusionary_visblocker', cube('clip')),
             1, ('COLLISION DIFFERS',)),
            ('visblocker sky1 added',
             base,
             base + entity_block('func_illusionary_visblocker', cube('sky1')),
             0, ('collision identical',)),
            ('visblocker clip == world clip',
             base + entity_block('func_illusionary_visblocker', cube('clip')),
             base + entity_block('worldspawn', cube('clip')),
             0, ('collision identical',)),
            ('visblocker clip != world wall',
             base + entity_block('func_illusionary_visblocker', cube('clip')),
             base + entity_block('worldspawn', cube('wall1')),
             1, ('collision identical', 'PROJECTILE COLLISION DIFFERS')),
            ('wall removed inside unchanged clip',
             base + entity_block('worldspawn',
                                 brush_block(box_faces(0, 0, 0, 128, 128, 128, 'clip')),
                                 brush_block(box_faces(32, 32, 32, 96, 96, 96, 'wall1'))),
             base + entity_block('worldspawn',
                                 brush_block(box_faces(0, 0, 0, 128, 128, 128, 'clip'))),
             1, ('collision identical', 'PROJECTILE COLLISION DIFFERS')),
        ]
        for name, map_a, map_b, exp_rc, substrings in scenarios:
            with self.subTest(name=name):
                rc, out, _ = run_cli(map_a, map_b)
                self.assertEqual(rc, exp_rc, f'{name}: stdout={out}')
                for sub in substrings:
                    self.assertIn(sub, out)

    def test_proj_reuse_matches_independent_compare(self):
        """Main-loop proj reuse optimization must match running solid and proj separately."""
        rng = random.Random(1337)
        with tempfile.TemporaryDirectory() as td:
            pa, pb = pathlib.Path(td) / 'a.map', pathlib.Path(td) / 'b.map'
            for seed in range(40):
                def gen_brushes():
                    out = []
                    for _ in range(rng.randint(2, 6)):
                        x0 = rng.randint(-2, 4) * 16
                        y0 = rng.randint(-2, 4) * 16
                        z0 = rng.randint(0, 2) * 16
                        dx = rng.choice([16, 32, 48])
                        dy = rng.choice([16, 32, 48])
                        dz = rng.choice([16, 32])
                        tex = rng.choice(['wall1', 'wall1', 'clip', 'sky1'])
                        out.append(brush_block(box_faces(x0, y0, z0, x0 + dx, y0 + dy, z0 + dz, tex)))
                    return out

                shared = gen_brushes()[:2]
                mA = entity_block('worldspawn', *(shared + gen_brushes()))
                mB = entity_block('worldspawn', *(shared + gen_brushes()))
                pa.write_text(mA, encoding='utf-8')
                pb.write_text(mB, encoding='utf-8')
                A, B = cc.brushes(str(pa)), cc.brushes(str(pb))
                indep_diff = False
                for kind, label, banner, space in cc.CLASSES:
                    if kind not in ('solid', 'proj') and not A[kind] and not B[kind]:
                        continue
                    d, _, _, _ = cc.compare(A[kind], B[kind], 8.0, kind, label, banner, space)
                    indep_diff |= d
                old_argv = sys.argv
                buf = io.StringIO()
                try:
                    sys.argv = ['collide_cmp.py', str(pa), str(pb), '--step', '8']
                    with contextlib.redirect_stdout(buf):
                        try:
                            cc.main()
                            main_diff = False
                        except SystemExit as e:
                            main_diff = (e.code != 0)
                finally:
                    sys.argv = old_argv
                self.assertEqual(main_diff, indep_diff, f'seed={seed}: out={buf.getvalue()}')


class TestRoiMergeAndMasking(unittest.TestCase):
    def test_l_shape_does_not_inflate(self):
        l_boxes = [
            ([0.0, 0.0, 0.0], [2000.0, 32.0, 256.0]),
            ([0.0, 0.0, 0.0], [32.0, 2000.0, 256.0]),
            ([1968.0, 0.0, 0.0], [2000.0, 2000.0, 256.0]),
        ]
        comps = cc.merge_boxes(l_boxes)
        self.assertEqual(len(comps), 3)
        _, vox, max_sl = cc.roi_grid(comps, 0.25)
        self.assertLessEqual(vox, cc.MAX_TOTAL_VOXELS)
        self.assertLessEqual(max_sl, cc.MAX_SLICE)
        self.assertLess(vox, 3.5e9)

    def test_bounded_bloat_random_configs(self):
        rng = random.Random(42)
        for _ in range(500):
            n = rng.randint(2, 10)
            boxes = []
            for _ in range(n):
                x0, y0, z0 = rng.randint(0, 60), rng.randint(0, 60), rng.randint(0, 40)
                dx = rng.choice([2, 4, 8, 32, 64])
                dy = rng.choice([2, 4, 8, 32, 64])
                dz = rng.choice([2, 4, 16, 32])
                boxes.append(([float(x0), float(y0), float(z0)],
                              [float(x0 + dx), float(y0 + dy), float(z0 + dz)]))
            raw_sum = sum((b[1][0] - b[0][0]) * (b[1][1] - b[0][1]) * (b[1][2] - b[0][2]) for b in boxes)
            _, vox, _ = cc.roi_grid(cc.merge_boxes(boxes), 1.0)
            self.assertLessEqual(vox, raw_sum * 1.5 + 1e-6)

    def test_overlap_masking_exact_vs_brute_force(self):
        for seed in range(60):
            r = random.Random(seed)
            step = (0.25, 0.5, 1.0, 2.0, 4.0)[seed % 5]
            scale = max(1, int(step)) if step >= 1 else 1

            def mk_set():
                bs = []
                for _ in range(r.randint(2, 7)):
                    x0 = r.randint(-8, 8) * scale
                    y0 = r.randint(-8, 8) * scale
                    z0 = r.randint(-4, 4) * scale
                    dx = r.choice([1, 2, 4, 8]) * scale
                    dy = r.choice([1, 2, 4, 8]) * scale
                    dz = r.choice([1, 2, 4]) * scale
                    pb = cc.parse_brush(brush_block(box_faces(x0, y0, z0, x0 + dx, y0 + dy, z0 + dz)))
                    bs.append(tuple(pb[:5]))
                return bs

            A, B = mk_set(), mk_set()
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                diff, _, msg, _ = cc.compare(A, B, step, 'solid', 'collision', 'COLLISION DIFFERS', 'solid space')
            got = int(msg.split('COLLISION DIFFERS: ')[1].split(' voxels')[0]) if diff else 0
            exp = brute_diff_aabb(A, B, step)
            self.assertEqual(got, exp, f'seed={seed} step={step}: msg={msg}')


class TestParserHardening(unittest.TestCase):
    def test_optional_brush_spans_preserve_the_default_token_walk(self):
        brush = brush_block(box_faces(0, 0, 0, 64, 64, 64))
        primitive = bp_brush(box_faces(0, 0, 0, 64, 64, 64, fmt='bp'))
        text = entity_block('worldspawn', '{ }', brush, primitive,
                            extra_epairs=f'"message" "{brush}"\n')
        original = list(cc.entities(text))
        positioned = list(cc.entities(text, spans=True))
        self.assertEqual(len(positioned), len(original))
        for (blocks, classname), (spans, positioned_classname) in zip(original, positioned):
            self.assertEqual(classname, positioned_classname)
            self.assertEqual(blocks, [text[start:end] for start, end in spans])
            self.assertEqual(blocks, ['{ }', brush, primitive])
            self.assertGreater(spans[1][0], text.index('"message"') + len(brush))

    def setUp(self):
        self.room = sealed_room()
        self.cube = box_faces(-64, -64, -64, 64, 64, 64, 'wall1')
        self.valve_cube = box_faces(-64, -64, -64, 64, 64, 64, 'wall1', fmt='valve')

    def test_brace_texture_names_do_not_hide_collision(self):
        """Quoted and unquoted '{'/' }' texture names are face data, never structural braces."""
        cases = [
            ('quaked quoted {',  brush_block([self.cube[0].replace('wall1', '"{"')] + self.cube[1:])),
            ('quaked quoted }',  brush_block([self.cube[0].replace('wall1', '"}"')] + self.cube[1:])),
            ('quaked bare {',    brush_block([self.cube[0].replace('wall1', '{')] + self.cube[1:])),
            ('quaked bare }',    brush_block([self.cube[0].replace('wall1', '}')] + self.cube[1:])),
            ('valve quoted {',   brush_block([self.valve_cube[0].replace('wall1', '"{"')] + self.valve_cube[1:])),
            ('valve quoted }',   brush_block([self.valve_cube[0].replace('wall1', '"}"')] + self.valve_cube[1:])),
            ('valve bare {',     brush_block([self.valve_cube[0].replace('wall1', '{')] + self.valve_cube[1:])),
            ('valve bare }',     brush_block([self.valve_cube[0].replace('wall1', '}')] + self.valve_cube[1:])),
            ('bp quoted {',      bp_brush(box_faces(-64, -64, -64, 64, 64, 64, '"{"', fmt='bp'))),
            ('bp quoted }',      bp_brush(box_faces(-64, -64, -64, 64, 64, 64, '"}"', fmt='bp'))),
            ('bp bare {',        bp_brush(box_faces(-64, -64, -64, 64, 64, 64, '{', fmt='bp'))),
            ('bp bare }',        bp_brush(box_faces(-64, -64, -64, 64, 64, 64, '}', fmt='bp'))),
        ]
        for name, br in cases:
            with self.subTest(name=name):
                added = self.room + entity_block('func_detail', br)
                counts, err = parse_map_text(added)
                self.assertEqual(counts, {'solid': 7, 'proj': 7})
                self.assertEqual(err, '')
                rc, out, cli_err = run_cli(self.room, added)
                self.assertEqual(rc, 1, f'{name}: stdout={out} stderr={cli_err}')
                self.assertIn('COLLISION DIFFERS', out)
                self.assertIn('PROJECTILE COLLISION DIFFERS', out)

    def test_brace_texture_does_not_swallow_following_entity(self):
        first = entity_block('func_detail',
                             brush_block([self.cube[0].replace('wall1', '"{"')] + self.cube[1:]))
        second = entity_block('func_detail',
                              brush_block(box_faces(80, 0, 0, 144, 64, 64, 'wall1')))
        counts, err = parse_map_text(self.room + first + second)
        self.assertEqual(counts, {'solid': 8, 'proj': 8})
        self.assertEqual(err, '')

    def test_quoted_brush_delimiters_and_layouts(self):
        cases = [
            ('quoted quaked braces',
             brush_block(self.cube, '"{"', '"}"')),
            ('quoted brushDef braces',
             bp_brush(box_faces(-64, -64, -64, 64, 64, 64, 'wall1', fmt='bp'),
                      header='"brushDef"', o1='"{"', o2='"{"', c2='"}"', c1='"}"')),
            ('quoted brushDef no header',
             bp_brush(box_faces(-64, -64, -64, 64, 64, 64, 'wall1', fmt='bp'),
                      header='', o1='"{"', o2='"{"', c2='"}"', c1='"}"')),
            ('same-line face after open brace',
             '{ ' + '\n'.join(self.cube) + '\n}'),
            ('same-line brushDef close',
             '{\nbrushDef\n{\n' + '\n'.join(box_faces(-64, -64, -64, 64, 64, 64, 'wall1', fmt='bp')) + '\n} }'),
            ('q2 extended ints same-line close',
             '{\n' + '\n'.join(box_faces(-64, -64, -64, 64, 64, 64, 'wall1', q2=' 0 0 0')) + ' }'),
        ]
        for name, br in cases:
            with self.subTest(name=name):
                counts, err = parse_map_text(self.room + entity_block('func_detail', br))
                self.assertEqual(counts, {'solid': 7, 'proj': 7})
                self.assertEqual(err, '')

    def test_quoted_special_textures(self):
        cases = [
            ('quoted *lava',       brush_block(box_faces(-64, -64, -64, 64, 64, 64, '"*lava"')),      {'solid': 6, 'proj': 6, 'lava': 1}, ''),
            ('quoted hint',        brush_block([self.cube[0].replace('wall1', '"hint"')] + self.cube[1:]), {'solid': 6, 'proj': 6}, 'hint x1'),
            ('quoted clip',        brush_block(box_faces(-64, -64, -64, 64, 64, 64, '"clip"')),       {'solid': 7, 'proj': 6}, ''),
            ('quoted sky1',        brush_block(box_faces(-64, -64, -64, 64, 64, 64, '"sky1"')),       {'solid': 7, 'proj': 6, 'sky': 1}, ''),
            ('quoted *lava //x',   brush_block(box_faces(-64, -64, -64, 64, 64, 64, '"*lava //x"')),  {'solid': 6, 'proj': 6, 'lava': 1}, ''),
            ('bp quoted *lava',    bp_brush(box_faces(-64, -64, -64, 64, 64, 64, '"*lava"', fmt='bp')), {'solid': 6, 'proj': 6, 'lava': 1}, ''),
        ]
        for name, br, exp_counts, exp_err_sub in cases:
            with self.subTest(name=name):
                counts, err = parse_map_text(self.room + entity_block('func_detail', br))
                self.assertEqual(counts, exp_counts)
                if exp_err_sub:
                    self.assertIn(exp_err_sub, err)
                else:
                    self.assertEqual(err, '')

    def test_brush_comments_and_brushdef_textures(self):
        lava_face = box_faces(-64, -64, -64, 64, 64, 64, '*lava')[0]
        hint_face = self.cube[0].replace('wall1', 'hint')
        cases = [
            ('commented // *lava face',  '{\n// ' + lava_face + '\n' + '\n'.join(self.cube) + '\n}', {'solid': 7, 'proj': 7}, ''),
            ('commented // hint face',   '{\n// ' + hint_face + '\n' + '\n'.join(self.cube) + '\n}', {'solid': 7, 'proj': 7}, ''),
            ('commented ; hint face',    '{\n; ' + hint_face + '\n' + '\n'.join(self.cube) + '\n}',  {'solid': 7, 'proj': 7}, ''),
            ('commented empty brush',    '{\n// ' + self.cube[0] + '\n}',                            {'solid': 6, 'proj': 6}, ''),
            ('trailing face comment',    '{\n' + '\n'.join(f + ' // hi' for f in self.cube) + '\n}', {'solid': 7, 'proj': 7}, ''),
            ('mid-token // in texture',  brush_block(box_faces(-64, -64, -64, 64, 64, 64, '*lava//x')), {'solid': 6, 'proj': 6, 'lava': 1}, ''),
            ('bp wall1',                 bp_brush(box_faces(-64, -64, -64, 64, 64, 64, 'wall1', fmt='bp')), {'solid': 7, 'proj': 7}, ''),
            ('bp *lava',                 bp_brush(box_faces(-64, -64, -64, 64, 64, 64, '*lava', fmt='bp')), {'solid': 6, 'proj': 6, 'lava': 1}, ''),
            ('bp hint',                  bp_brush(box_faces(-64, -64, -64, 64, 64, 64, 'hint', fmt='bp')),  {'solid': 6, 'proj': 6}, 'hint x1'),
            ('bp clip',                  bp_brush(box_faces(-64, -64, -64, 64, 64, 64, 'clip', fmt='bp')),  {'solid': 7, 'proj': 6}, ''),
            ('bp sky1',                  bp_brush(box_faces(-64, -64, -64, 64, 64, 64, 'sky1', fmt='bp')),  {'solid': 7, 'proj': 6, 'sky': 1}, ''),
        ]
        for name, br, exp_counts, exp_err_sub in cases:
            with self.subTest(name=name):
                counts, err = parse_map_text(self.room + entity_block('func_detail', br))
                self.assertEqual(counts, exp_counts)
                if exp_err_sub:
                    self.assertIn(exp_err_sub, err)
                else:
                    self.assertEqual(err, '')

    def test_bare_token_embedded_quote_before_commented_face(self):
        """A quote inside a bare texture token (e.g. wall"mark) must not swallow a following comment."""
        hint_face = self.cube[0].replace('wall1', 'hint')
        lava_face = self.cube[0].replace('wall1', '*lava')
        quote_wall_face = self.cube[0].replace('wall1', 'wall"mark')
        quote_lava_cube = box_faces(-64, -64, -64, 64, 64, 64, '*lava"mark')
        cases = [
            ('wall"mark before // hint "removed"',
             '{\n' + quote_wall_face + '\n// ' + hint_face + ' "removed"\n' + '\n'.join(self.cube[1:]) + '\n}',
             {'solid': 7, 'proj': 7}, True),
            ('wall"mark before ; hint "removed"',
             '{\n' + quote_wall_face + '\n; ' + hint_face + ' "removed"\n' + '\n'.join(self.cube[1:]) + '\n}',
             {'solid': 7, 'proj': 7}, True),
            ('wall"mark before // *lava "removed"',
             '{\n' + quote_wall_face + '\n// ' + lava_face + ' "removed"\n' + '\n'.join(self.cube[1:]) + '\n}',
             {'solid': 7, 'proj': 7}, True),
            ('*lava"mark before // hint "removed"',
             '{\n' + quote_lava_cube[0] + '\n// ' + hint_face + ' "removed"\n' + '\n'.join(quote_lava_cube[1:]) + '\n}',
             {'solid': 6, 'proj': 6, 'lava': 1}, False),
        ]
        for name, br, exp_counts, check_solid_cli in cases:
            with self.subTest(name=name):
                added = self.room + entity_block('func_detail', br)
                counts, err = parse_map_text(added)
                self.assertEqual(counts, exp_counts)
                self.assertEqual(err, '')
                if check_solid_cli:
                    rc, out, cli_err = run_cli(self.room, added)
                    self.assertEqual(rc, 1, f'{name}: stdout={out} stderr={cli_err}')
                    self.assertIn('COLLISION DIFFERS', out)
                    self.assertIn('PROJECTILE COLLISION DIFFERS', out)
                    self.assertEqual(cli_err, '')

    def test_entity_token_and_face_precedence_rules(self):
        cube_br = brush_block(self.cube)
        # Value decoy '"target" "classname"' must not hijack next epair
        txt = self.room + '{\n"target" "classname"\n"origin" "0 0 0"\n"classname" "func_detail"\n' + cube_br + '\n}\n'
        self.assertEqual(parse_map_text(txt)[0], {'solid': 7, 'proj': 7})

        # Comments with quotes, backslash parity, bare epair, repeated key keeps last, case sensitivity
        txt = (
            self.room +
            '{\n'
            '// a "quoted" comment\n'
            '"wad" "c:\\foo\\"\n'
            '"msg" "say \\"hi\\" \\\\"\n'
            '"CLASSNAME" "func_illusionary"\n'
            'classname func_illusionary\n'
            '" classname " "FUNC_DETAIL"\n'
            + cube_br + '\n}\n'
        )
        self.assertEqual(parse_map_text(txt)[0], {'solid': 7, 'proj': 7})

        # Degenerate no-normal *lava face in slot 1 is dropped before contents -> cube stays solid
        degen_lava = '( 0 0 0 ) ( 1 0 0 ) ( 2 0 0 ) *lava 0 0 0 1 1'
        txt = self.room + entity_block('func_detail', '{\n' + degen_lava + '\n' + '\n'.join(self.cube) + '\n}')
        counts, err = parse_map_text(txt)
        self.assertEqual(counts, {'solid': 7, 'proj': 7})
        self.assertIn('no normal', err)

        # Mixed face contents: *lava in slot 1 wins (lava + warning); *lava in slot 6 loses (solid + warning)
        slot1 = [self.cube[0].replace('wall1', '*lava')] + self.cube[1:]
        slot6 = self.cube[:-1] + [self.cube[-1].replace('wall1', '*lava')]
        c1, e1 = parse_map_text(self.room + entity_block('func_detail', brush_block(slot1)))
        c6, e6 = parse_map_text(self.room + entity_block('func_detail', brush_block(slot6)))
        self.assertEqual(c1, {'solid': 6, 'proj': 6, 'lava': 1})
        self.assertIn('mix face content types', e1)
        self.assertEqual(c6, {'solid': 7, 'proj': 7})
        self.assertIn('mix face content types', e6)


def q2_box_faces(x0, y0, z0, x1, y1, z1, tex='bktex/wall', ext='', fmt='valve'):
    """Six outward-facing Q2 face lines (Valve 220 or QuakeEd) with optional trailing Q2 ints."""
    planes = (
        ((x0, y0, z0), (x0, y1, z0), (x0, y0, z1), '[ 0 1 0 0 ] [ 0 0 -1 0 ]'),
        ((x1, y0, z0), (x1, y0, z1), (x1, y1, z0), '[ 0 1 0 0 ] [ 0 0 -1 0 ]'),
        ((x0, y0, z0), (x0, y0, z1), (x1, y0, z0), '[ 1 0 0 0 ] [ 0 0 -1 0 ]'),
        ((x0, y1, z0), (x1, y1, z0), (x0, y1, z1), '[ 1 0 0 0 ] [ 0 0 -1 0 ]'),
        ((x0, y0, z0), (x1, y0, z0), (x0, y1, z0), '[ 1 0 0 0 ] [ 0 -1 0 0 ]'),
        ((x0, y0, z1), (x0, y1, z1), (x1, y0, z1), '[ 1 0 0 0 ] [ 0 -1 0 0 ]'),
    )
    suffix = f' {ext}' if ext else ''
    lines = []
    for p1, p2, p3, axes in planes:
        pts = ' '.join(f'( {p[0]} {p[1]} {p[2]} )' for p in (p1, p2, p3))
        if fmt == 'valve':
            lines.append(f'{pts} {tex} {axes} 0 1 1{suffix}')
        else:
            lines.append(f'{pts} {tex} 0 0 0 1 1{suffix}')
    return lines


def parse_q2_map(txt, *, game='q2', wal_jsons=None):
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        if wal_jsons:
            for rel, body in wal_jsons.items():
                p = root / 'textures' / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(body, encoding='utf-8')
        mp = root / 't.map'
        mp.write_text(txt, encoding='utf-8')
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            res = cc.brushes(str(mp), game=game)
        return {k: len(v) for k, v in res.items() if v}, buf.getvalue()


def run_q2_cli(txt_a, txt_b, extra_args=(), wal_jsons=None):
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        if wal_jsons:
            for rel, body in wal_jsons.items():
                p = root / 'textures' / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(body, encoding='utf-8')
        pa, pb = root / 'a.map', root / 'b.map'
        pa.write_text(txt_a, encoding='utf-8')
        pb.write_text(txt_b, encoding='utf-8')
        p = subprocess.run(
            [sys.executable, str(COLLIDE_CMP), str(pa), str(pb), *extra_args],
            capture_output=True, text=True, check=False,
        )
        return p.returncode, p.stdout, p.stderr


class TestQuake2CollisionRules(unittest.TestCase):
    def setUp(self):
        self.q2_cube = lambda ext='', tex='bktex/wall', fmt='valve': brush_block(
            q2_box_faces(-64, -64, -64, 64, 64, 64, tex=tex, ext=ext, fmt=fmt)
        )
        self.q2_room = (
            '{\n"classname" "worldspawn"\n"sky" "unit1_"\n'
            + brush_block(q2_box_faces(-544, -544, -544, -512, 544, 544)) + '\n'
            + brush_block(q2_box_faces(512, -544, -544, 544, 544, 544)) + '\n'
            + '}\n'
        )

    def test_q2_entity_contents_matrix_matches_live_qbsp(self):
        """Full 8x16 Q2 (entity x contents/flags) matrix calibrated against live qbsp -q2bsp."""
        self.assertIn('worldspawn', cc.ENTITY_CLASSIFICATION)
        self.assertIn('q1', cc.ENTITY_CLASSIFICATION['worldspawn'])
        self.assertIn('q2', cc.ENTITY_CLASSIFICATION['worldspawn'])
        self.assertIn('func_areaportal', cc.ENTITY_CLASSIFICATION)
        self.assertIsNone(cc.ENTITY_CLASSIFICATION['func_areaportal']['q1'])
        self.assertIsNotNone(cc.ENTITY_CLASSIFICATION['func_areaportal']['q2'])

        cases = (
            ('solid_default',   ''),
            ('solid',           '1 0 0'),
            ('window',          '2 0 0'),
            ('aux',             '4 0 0'),
            ('lava',            '8 0 0'),
            ('slime',           '16 0 0'),
            ('water',           '32 0 0'),
            ('mist',            '64 0 0'),
            ('playerclip',      '65536 0 0'),
            ('monsterclip',     '131072 0 0'),
            ('ladder',          '536870912 0 0'),
            ('sky',             '1 4 0'),
            ('trans33',         '1 16 0'),
            ('alphatest',       '1 33554432 0'),
            ('hint',            '1 256 0'),
            ('all_skip',        '1 512 0'),
            ('origin',          '16777216 0 0'),
            ('water_pclip',     '65568 0 0'),
        )
        world_like = {
            'solid_default': {'solid': 1, 'proj': 1},
            'solid':         {'solid': 1, 'proj': 1},
            'window':        {'solid': 1, 'proj': 1},
            'aux':           {},
            'lava':          {'lava': 1},
            'slime':         {'slime': 1},
            'water':         {'water': 1},
            'mist':          {},
            'playerclip':    {'solid': 1},
            'monsterclip':   {},
            'ladder':        {'solid': 1, 'proj': 1, 'ladder': 1},
            'sky':           {'solid': 1, 'sky': 1},
            'trans33':       {'solid': 1, 'proj': 1},
            'alphatest':     {'solid': 1, 'proj': 1},
            'hint':          {},
            'all_skip':      {'solid': 1, 'proj': 1},
            'origin':        {},
            'water_pclip':   {'solid': 1, 'water': 1},
        }
        expected = {
            **{ent: world_like for ent in ('worldspawn', 'func_group', 'func_detail',
                                           'func_detail_wall', 'func_detail_fence')},
            'func_detail_illusionary': {
                'solid_default': {},
                'solid':         {},
                'window':        {'solid': 1, 'proj': 1},
                'aux':           {},
                'lava':          {'lava': 1},
                'slime':         {'slime': 1},
                'water':         {'water': 1},
                'mist':          {},
                'playerclip':    {'solid': 1},
                'monsterclip':   {},
                'ladder':        {'ladder': 1},
                'sky':           {},
                'trans33':       {'solid': 1, 'proj': 1},
                'alphatest':     {'solid': 1, 'proj': 1},
                'hint':          {},
                'all_skip':      {},
                'origin':        {},
                'water_pclip':   {'solid': 1, 'water': 1},
            },
            'func_illusionary_visblocker': {
                'solid_default': {},
                'solid':         {},
                'window':        {},
                'aux':           {},
                'lava':          {},
                'slime':         {},
                'water':         {},
                'mist':          {},
                'playerclip':    {'solid': 1},
                'monsterclip':   {},
                'ladder':        {'ladder': 1},
                'sky':           {},
                'trans33':       {},
                'alphatest':     {},
                'hint':          {},
                'all_skip':      {},
                'origin':        {},
                'water_pclip':   {'solid': 1},
            },
            'func_areaportal': {name: {} for name, _ in cases},
        }
        for ent, table in expected.items():
            for cname, ext in cases:
                with self.subTest(entity=ent, case=cname):
                    counts, _err = parse_q2_map(entity_block(ent, self.q2_cube(ext)))
                    self.assertEqual(counts, table[cname])

    def test_q2_wal_json_precedence_mixed_faces_and_q1_names_ignored(self):
        wal_jsons = {
            'custom/water.wal_json': '{"contents": "WATER", "flags": ["WARP"], "value": 0}\n',
            'custom/sky.wal_json': '{"contents": "SOLID", "flags": ["SKY"], "value": 0}\n',
            'custom/mist.wal_json': '{"contents": "MIST", "flags": [], "value": 0}\n',
            'custom/clip.wal_json': '{"contents": "PLAYERCLIP", "flags": ["NODRAW"], "value": 0}\n',
        }
        # Omitted ints read from .wal_json
        self.assertEqual(
            parse_q2_map(entity_block('worldspawn', self.q2_cube('', 'custom/water')), wal_jsons=wal_jsons)[0],
            {'water': 1},
        )
        self.assertEqual(
            parse_q2_map(entity_block('worldspawn', self.q2_cube('', 'custom/sky')), wal_jsons=wal_jsons)[0],
            {'solid': 1, 'sky': 1},
        )
        self.assertEqual(
            parse_q2_map(entity_block('worldspawn', self.q2_cube('', 'custom/mist')), wal_jsons=wal_jsons)[0],
            {},
        )
        self.assertEqual(
            parse_q2_map(entity_block('worldspawn', self.q2_cube('', 'custom/clip')), wal_jsons=wal_jsons)[0],
            {'solid': 1},
        )
        # Explicit 0 0 0 overrides .wal_json (matching qbsp/map.cc:857-859)
        self.assertEqual(
            parse_q2_map(entity_block('worldspawn', self.q2_cube('0 0 0', 'custom/water')), wal_jsons=wal_jsons)[0],
            {'solid': 1, 'proj': 1},
        )
        # Q1 texture names without Q2 ints/.wal_json compile as plain SOLID in Q2
        for q1_name in ('*water', '*lava', 'clip', 'hint', 'origin', 'sky1'):
            self.assertEqual(
                parse_q2_map(entity_block('worldspawn', self.q2_cube('', q1_name)))[0],
                {'solid': 1, 'proj': 1},
                msg=f'Q1 texture name {q1_name!r} should be plain SOLID in Q2',
            )
        # Mixed face contents: first non-empty face wins and warns; single HINT drops whole brush; single SKIP skipped
        faces = q2_box_faces(-64, -64, -64, 64, 64, 64, tex='bktex/wall', ext='1 0 0')
        water_first = [faces[0].replace('1 0 0', '32 0 0')] + faces[1:]
        c_wf, e_wf = parse_q2_map(entity_block('worldspawn', brush_block(water_first)))
        self.assertEqual(c_wf, {'water': 1})
        self.assertIn('mix Q2 face content types', e_wf)

        hint_third = faces[:2] + [faces[2].replace('1 0 0', '1 256 0')] + faces[3:]
        self.assertEqual(parse_q2_map(entity_block('worldspawn', brush_block(hint_third)))[0], {})

        skip_first = [faces[0].replace('1 0 0', '1 512 0')] + faces[1:]
        c_sf, e_sf = parse_q2_map(entity_block('worldspawn', brush_block(skip_first)))
        self.assertEqual(c_sf, {'solid': 1, 'proj': 1})
        self.assertNotIn('mix Q2 face content types', e_sf)

        # Q2 re-release PROJECTILECLIP (1 << 14) is in ericw-tools EWT_ALL_INVISCONTENTS, so
        # qbsp does NOT add SOLID to a face that only sets it.
        pc = cc.q2_face_get_contents(cc.Q2_CONTENTS_PROJECTILECLIP, 0)
        self.assertEqual(pc, cc.Q2_CONTENTS_PROJECTILECLIP)
        self.assertFalse(pc & cc.Q2_CONTENTS_SOLID)
        c_pc, e_pc = parse_q2_map(entity_block('worldspawn', self.q2_cube('16384 0 0')))
        self.assertEqual(c_pc, {})
        self.assertIn('projectileclip', e_pc)

    def test_q2_cli_auto_detect_and_runtime_entity_inventory(self):
        wal_jsons = {
            'custom/wall_a.wal_json': '{"contents": "SOLID", "flags": [], "value": 0}\n',
            'custom/wall_b.wal_json': '{"contents": "SOLID", "flags": [], "value": 0}\n',
            'custom/mist.wal_json': '{"contents": "MIST", "flags": [], "value": 0}\n',
            'custom/clip.wal_json': '{"contents": "PLAYERCLIP", "flags": ["NODRAW"], "value": 0}\n',
            'custom/sky.wal_json': '{"contents": "SOLID", "flags": ["SKY"], "value": 0}\n',
            'custom/water.wal_json': '{"contents": "WATER", "flags": ["WARP"], "value": 0}\n',
            'custom/lava.wal_json': '{"contents": "LAVA", "flags": ["WARP", "LIGHT"], "value": 150}\n',
        }
        # Visual-only Q2 texture swap (wall_a -> wall_b) + Q2 runtime entities unchanged -> exit 0
        q2_runtime = (
            '{\n"classname" "misc_teleporter"\n"origin" "0 0 0"\n"target" "t1"\n}\n'
            '{\n"classname" "misc_teleporter_dest"\n"origin" "128 0 0"\n"targetname" "t1"\n}\n'
            '{\n"classname" "func_door_rotating"\n"distance" "90"\n' + self.q2_cube('', 'custom/wall_a') + '\n}\n'
            '{\n"classname" "func_areaportal"\n"style" "1"\n' + self.q2_cube('', 'custom/wall_a') + '\n}\n'
            '{\n"classname" "key_blue_key"\n"origin" "64 64 0"\n}\n'
            '{\n"classname" "trigger_push"\n"angle" "90"\n' + self.q2_cube('', 'custom/wall_a') + '\n}\n'
        )
        q2_runtime_retex = q2_runtime.replace('custom/wall_a', 'custom/wall_b')
        map_a = self.q2_room + entity_block('worldspawn', self.q2_cube('', 'custom/wall_a')) + q2_runtime
        map_b = self.q2_room + entity_block('worldspawn', self.q2_cube('', 'custom/wall_b')) + q2_runtime_retex
        rc, out, err = run_q2_cli(map_a, map_b, wal_jsons=wal_jsons)
        self.assertEqual(rc, 0, msg=f'stdout={out}\nstderr={err}')
        self.assertIn('collision identical', out)
        self.assertIn('misc_teleporter x1', out)
        self.assertIn('misc_teleporter_dest x1', out)
        self.assertIn('func_door_rotating x1', out)
        self.assertIn('func_areaportal x1', out)
        self.assertIn('key_blue_key x1', out)
        self.assertIn('trigger_push x1', out)
        self.assertIn('RUNTIME DECLARATIONS identical', out)

        # Changing Q2 runtime mover speed surfaces RUNTIME DECLARATIONS CHANGED
        map_c = map_b.replace('"distance" "90"', '"distance" "120"')
        rc_rt, out_rt, _ = run_q2_cli(map_a, map_c, wal_jsons=wal_jsons)
        self.assertEqual(rc_rt, 0)
        self.assertIn('RUNTIME DECLARATIONS CHANGED', out_rt)
        self.assertIn('func_door_rotating +1/-1', out_rt)

        # Solid -> MIST, Solid -> PLAYERCLIP, Solid -> SKY, Water -> Lava all caught with exit 1
        for label, body_a, body_b, expected_banners in (
            ('solid->mist', self.q2_cube('', 'custom/wall_a'), self.q2_cube('', 'custom/mist'),
             ('COLLISION DIFFERS', 'PROJECTILE COLLISION DIFFERS')),
            ('solid->clip', self.q2_cube('', 'custom/wall_a'), self.q2_cube('', 'custom/clip'),
             ('collision identical', 'PROJECTILE COLLISION DIFFERS')),
            ('solid->sky', self.q2_cube('', 'custom/wall_a'), self.q2_cube('', 'custom/sky'),
             ('collision identical', 'PROJECTILE COLLISION DIFFERS', 'SKY CONTENTS DIFFER')),
            ('water->lava', self.q2_cube('', 'custom/water'), self.q2_cube('', 'custom/lava'),
             ('WATER CONTENTS DIFFER', 'LAVA CONTENTS DIFFER')),
            ('ladder_added', self.q2_cube('1 0 0'), self.q2_cube('536870912 0 0'),
             ('collision identical', 'LADDER CONTENTS DIFFER')),
        ):
            with self.subTest(case=label):
                rc_x, out_x, err_x = run_q2_cli(
                    self.q2_room + entity_block('worldspawn', body_a),
                    self.q2_room + entity_block('worldspawn', body_b),
                    wal_jsons=wal_jsons,
                )
                self.assertEqual(rc_x, 1, msg=f'{label}: stdout={out_x}\nstderr={err_x}')
                for banner in expected_banners:
                    self.assertIn(banner, out_x, msg=f'{label}: missing {banner!r} in {out_x!r}')

    def test_detect_map_game_and_q1_ctf_regression(self):
        """Q1 KTX/ThreeWave CTF maps (info_player_team1/2) and worldspawn wad stay Q1."""
        q1_ctf_spawns = (
            '{\n"classname" "info_player_team1"\n"origin" "-128 0 0"\n}\n'
            '{\n"classname" "info_player_team2"\n"origin" "128 0 0"\n}\n'
        )
        q1_ctf_with_wad = (
            entity_block(
                'worldspawn',
                brush_block(box_faces(-64, -64, -64, 64, 64, 0, tex='wall1', fmt='valve')),
                extra_epairs='"wad" "ctf.wad"\n',
            )
            + q1_ctf_spawns
        )
        q1_ctf_no_wad = (
            entity_block(
                'worldspawn',
                brush_block(box_faces(-64, -64, -64, 64, 64, 0, tex='wall1', fmt='valve')),
            )
            + q1_ctf_spawns
        )
        self.assertEqual(cc.detect_map_game(q1_ctf_with_wad), 'q1')
        self.assertEqual(cc.detect_map_game(q1_ctf_no_wad), 'q1')

        # worldspawn wad decides Q1 before any classname/path guess
        q1_wad_with_overlap_cls = (
            entity_block(
                'worldspawn',
                brush_block(box_faces(-64, -64, -64, 64, 64, 0, tex='wall1', fmt='valve')),
                extra_epairs='"wad" "custom.wad"\n"sky" "night_"\n',
            )
            + '{\n"classname" "func_water"\n}\n'
        )
        self.assertEqual(cc.detect_map_game(q1_wad_with_overlap_cls), 'q1')

        # Fitz/QS/ezQuake Q1 skybox key without wad must not misclassify as Q2
        q1_skybox_no_wad = entity_block(
            'worldspawn',
            brush_block(box_faces(-64, -64, -64, 64, 64, 0, tex='wall1', fmt='valve')),
            brush_block(box_faces(-64, -64, 128, 64, 64, 144, tex='sky1', fmt='valve')),
            extra_epairs='"sky" "night_"\n',
        )
        self.assertEqual(cc.detect_map_game(q1_skybox_no_wad), 'q1')

        # Explicit Q2 signals still detect Q2
        self.assertEqual(
            cc.detect_map_game(entity_block('worldspawn', self.q2_cube('1 0 0', tex='wall1'))),
            'q2',
        )
        self.assertEqual(
            cc.detect_map_game(entity_block('worldspawn', self.q2_cube('', tex='e1u1/wall1'))),
            'q2',
        )
        self.assertEqual(
            cc.detect_map_game(
                entity_block('worldspawn', brush_block(box_faces(0, 0, 0, 64, 64, 64, tex='wall1')))
                + '{\n"classname" "weapon_railgun"\n"origin" "0 0 0"\n}\n'
            ),
            'q2',
        )

        # CLI auto-detect regression: Q1 CTF map swapping *lava_ob -> *water_ob and sky_ob -> wall1
        room_base = (
            entity_block(
                'worldspawn',
                brush_block(box_faces(-256, -256, -64, 256, 256, -48, tex='wall1', fmt='valve')),
                brush_block(box_faces(-64, -64, -48, 64, 64, 0, tex='*lava_ob', fmt='valve')),
                brush_block(box_faces(-64, -64, 128, 64, 64, 144, tex='sky_ob', fmt='valve')),
                extra_epairs='"wad" "ctf.wad"\n',
            )
            + q1_ctf_spawns
        )
        room_swapped = (
            entity_block(
                'worldspawn',
                brush_block(box_faces(-256, -256, -64, 256, 256, -48, tex='wall1', fmt='valve')),
                brush_block(box_faces(-64, -64, -48, 64, 64, 0, tex='*water_ob', fmt='valve')),
                brush_block(box_faces(-64, -64, 128, 64, 64, 144, tex='wall1', fmt='valve')),
                extra_epairs='"wad" "ctf.wad"\n',
            )
            + q1_ctf_spawns
        )
        rc, out, err = run_cli(room_base, room_swapped)
        self.assertEqual(rc, 1, msg=f'stdout={out}\nstderr={err}')
        for banner in (
            'PROJECTILE COLLISION DIFFERS',
            'SKY CONTENTS DIFFER',
            'WATER CONTENTS DIFFER',
            'LAVA CONTENTS DIFFER',
        ):
            self.assertIn(banner, out, msg=f'missing {banner!r} in {out!r}')
        self.assertIn('2 solid brushes', out)  # floor + sky only; lava/water are NOT player-solid

    def test_rejects_bsp_and_binary_inputs_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            map_ok = tdp / 'ok.map'
            map_ok.write_text(sealed_room(), encoding='utf-8')
            bsp_a = tdp / 'a.bsp'
            bsp_b = tdp / 'b.bsp'
            bsp_a.write_bytes(b'\x1d\x00\x00\x00\xff\xfe\xfd' + b'\x00' * 32)
            bsp_b.write_bytes(b'IBSP\x26\x00\x00\x00\xff\xfe' + b'\x00' * 32)
            disguised_bsp = tdp / 'disguised.map'
            disguised_bsp.write_bytes(b'IBSP\x26\x00\x00\x00\xff\xfe' + b'\x00' * 32)
            bad_utf8 = tdp / 'bad_utf8.map'
            bad_utf8.write_bytes(b'\x80\xff\xfe invalid utf8')

            # API calls raise ValueError rather than raw UnicodeDecodeError
            for bad in (bsp_a, disguised_bsp, bad_utf8):
                with self.subTest(api_path=bad.name):
                    with self.assertRaisesRegex(ValueError, r'compares \.map source files'):
                        cc.brushes(str(bad))
                    with self.assertRaisesRegex(ValueError, r'compares \.map source files'):
                        cc.runtime_entities(str(bad))

            # CLI calls exit 2 cleanly with a helpful stderr message (both --game auto and explicit)
            for label, args in (
                ('two_bsps_auto', [str(bsp_a), str(bsp_b)]),
                ('second_bsp_q1', [str(map_ok), str(bsp_b), '--game', 'q1']),
                ('disguised_q2_bsp', [str(map_ok), str(disguised_bsp)]),
                ('bad_utf8', [str(bad_utf8), str(map_ok)]),
            ):
                with self.subTest(cli=label):
                    proc = subprocess.run(
                        [sys.executable, str(COLLIDE_CMP), *args],
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(proc.returncode, 2, msg=f'stdout={proc.stdout!r} stderr={proc.stderr!r}')
                    self.assertNotIn('Traceback', proc.stderr)
                    self.assertNotIn('UnicodeDecodeError', proc.stderr)
                    self.assertIn('compares .map source files, not compiled .bsp files', proc.stderr)


def rotated_prism_faces(cx, cy, z0, z1, r, angle_deg, n_sides=6, tex='wall1', digits=2):
    """Build a vertical regular prism with vertices rounded to `digits` decimals (mimicking curved primitives)."""
    verts = []
    for k in range(n_sides):
        ang = math.radians(angle_deg + k * (360.0 / n_sides))
        verts.append((round(cx + r * math.cos(ang), digits), round(cy + r * math.sin(ang), digits)))
    faces = [
        f'( {verts[0][0]} {verts[0][1]} {z0} ) ( {verts[1][0]} {verts[1][1]} {z0} ) ( {verts[2][0]} {verts[2][1]} {z0} ) {tex} 0 0 0 1 1',
        f'( {verts[0][0]} {verts[0][1]} {z1} ) ( {verts[2][0]} {verts[2][1]} {z1} ) ( {verts[1][0]} {verts[1][1]} {z1} ) {tex} 0 0 0 1 1',
    ]
    for k in range(n_sides):
        x0, y0 = verts[k]
        x1, y1 = verts[(k + 1) % n_sides]
        # Outward normal for CCW polygon in XY: (p3 - p1) x (p2 - p1)
        faces.append(
            f'( {x0} {y0} {z0} ) ( {x0} {y0} {z1} ) ( {x1} {y1} {z0} ) {tex} 0 0 0 1 1'
        )
    return faces


class TestDeclaredAuditAndPlaneGapNoise(unittest.TestCase):
    def setUp(self):
        self.base = entity_block('worldspawn', brush_block(box_faces(-256, -256, -256, 256, 256, -240, 'wall1')))

    def _run_declared_cli(self, map_a, map_b, declared_obj, extra_args=(), *, eq_flag=False):
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            pa, pb = tdp / 'a.map', tdp / 'b.map'
            pd = tdp / 'changes.json'
            pa.write_text(map_a, encoding='utf-8', newline='\n')
            pb.write_text(map_b, encoding='utf-8', newline='\n')
            if isinstance(declared_obj, str):
                pd.write_text(declared_obj, encoding='utf-8', newline='\n')
            else:
                pd.write_text(json.dumps(declared_obj), encoding='utf-8', newline='\n')
            decl_args = [f'--declared={pd}'] if eq_flag else ['--declared', str(pd)]
            proc = subprocess.run(
                [sys.executable, str(COLLIDE_CMP), str(pa), str(pb), *decl_args, *extra_args],
                capture_output=True, text=True,
            )
            return proc.returncode, proc.stdout, proc.stderr

    def test_declared_boxes_pass_and_report_added_removed_per_box(self):
        # Old has a 32x32x32 block at [128..160]; new removes it and adds a 32x32x16 plinth at [0..32].
        # At step=8: added = 4*4*2 = 32 voxels, removed = 4*4*4 = 64 voxels.
        old_map = self.base + entity_block(
            'worldspawn',
            brush_block(box_faces(128, 0, 0, 160, 32, 32, 'wall1')),
        )
        new_map = self.base + entity_block(
            'worldspawn',
            brush_block(box_faces(0, 0, 0, 32, 32, 16, 'wall1')),
        )
        schemas = (
            ('flat_dict', {
                'add_plinth': [0, 0, 0, 32, 32, 16],
                'remove_block': [128, 0, 0, 160, 32, 32],
                'untouched': [-128, -128, 0, -96, -96, 32],
            }, False),
            ('nested_dict', {
                'add_plinth': [[0, 0, 0], [32, 32, 16]],
                'remove_block': {'min': [128, 0, 0], 'max': [160, 32, 32]},
                'untouched': {'box': [-128, -128, 0, -96, -96, 32]},
            }, True),
            ('named_list', [
                {'name': 'add_plinth', 'box': [0, 0, 0, 32, 32, 16]},
                {'name': 'remove_block', 'min': [128, 0, 0], 'max': [160, 32, 32]},
                {'name': 'untouched', 'aabb': [[-128, -128, 0], [-96, -96, 32]]},
            ], False),
        )
        for label, payload, eq_flag in schemas:
            with self.subTest(schema=label):
                rc, out, err = self._run_declared_cli(old_map, new_map, payload, eq_flag=eq_flag)
                self.assertEqual(rc, 0, msg=f'{label}: stdout={out}\nstderr={err}')
                self.assertIn('COLLISION DIFFERS (all declared): 96 voxels (+32/-64', out)
                self.assertIn('PROJECTILE COLLISION DIFFERS (all declared): 96 voxels (+32/-64', out)
                self.assertIn('declared [add_plinth]: +32/-0 voxels (32 total)', out)
                self.assertIn('declared [remove_block]: +0/-64 voxels (64 total)', out)
                self.assertIn('declared [untouched]: +0/-0 voxels (0 total)', out)
                self.assertIn('undeclared: 0 voxels', out)
                self.assertNotIn('UNDECLARED:', out)

    def test_declared_boxes_fail_when_any_diff_outside_declared_boxes(self):
        old_map = self.base + entity_block(
            'worldspawn',
            brush_block(box_faces(-64, 0, 0, -48, 16, 16, 'wall1')),
        )
        new_map = self.base + entity_block(
            'worldspawn',
            brush_block(box_faces(0, 0, 0, 32, 32, 16, 'wall1')),       # declared (+32)
            brush_block(box_faces(128, 128, 0, 144, 144, 16, 'wall1')),  # undeclared (+8)
        )
        # Old block at [-64..-48, 0..16, 0..16] is also undeclared (-8).
        rc, out, err = self._run_declared_cli(
            old_map, new_map,
            {'declared_plinth': [0, 0, 0, 32, 32, 16]},
        )
        self.assertEqual(rc, 1, msg=f'stdout={out}\nstderr={err}')
        self.assertIn('COLLISION DIFFERS: 48 voxels (+40/-8, step=8, 3 ROI(s), 16 undeclared)', out)
        self.assertIn('declared [declared_plinth]: +32/-0 voxels (32 total)', out)
        self.assertIn('UNDECLARED: 16 voxels (+8/-8)', out)
        # Sample points on the UNDECLARED line must come from the undeclared regions, not [0..32]
        undec_line = [ln for ln in out.splitlines() if 'UNDECLARED:' in ln][0]
        self.assertTrue('(-60.0,' in undec_line or '(132.0,' in undec_line, msg=undec_line)
        self.assertNotIn('(4.0, 4.0, 4.0)', undec_line)

    def test_declared_partial_box_coverage_within_single_roi_xy_and_z(self):
        # Single 64x64x64 brush (512 voxels at step=8, 1 ROI): verify partial coverage in XY,
        # Z, both XY+Z, and disjoint Z within the same ROI.
        big_cube = self.base + entity_block(
            'worldspawn',
            brush_block(box_faces(0, 0, 0, 64, 64, 64, 'wall1')),
        )
        cases = (
            ('partial_xy', [0, 0, 0, 32, 32, 64], 128, 384),
            ('partial_z', [0, 0, 0, 64, 64, 32], 256, 256),
            ('partial_xy_and_z', [0, 0, 16, 32, 48, 48], 96, 416),
            ('disjoint_z', [0, 0, 64, 64, 64, 128], 0, 512),
        )
        for label, box, exp_decl, exp_undec in cases:
            with self.subTest(case=label):
                rc, out, err = self._run_declared_cli(self.base, big_cube, {'part': box})
                self.assertEqual(rc, 1, msg=f'{label}: stdout={out}\nstderr={err}')
                self.assertIn(
                    f'COLLISION DIFFERS: 512 voxels (+512/-0, step=8, 1 ROI(s), {exp_undec} undeclared)',
                    out,
                )
                self.assertIn(f'declared [part]: +{exp_decl}/-0 voxels ({exp_decl} total)', out)
                self.assertIn(f'UNDECLARED: {exp_undec} voxels (+{exp_undec}/-0)', out)

    def test_declared_overlapping_boxes_and_class_scoped_declarations(self):
        old_map = self.base
        new_solid = self.base + entity_block(
            'worldspawn',
            brush_block(box_faces(0, 0, 0, 32, 32, 16, 'wall1')),
        )
        # Two overlapping boxes both covering the added 32-voxel plinth -> total stays 32, undeclared 0
        rc, out, err = self._run_declared_cli(
            old_map, new_solid,
            {
                'box_a': [0, 0, 0, 32, 32, 16],
                'box_b': [16, 0, 0, 48, 32, 16],
            },
        )
        self.assertEqual(rc, 0, msg=f'stdout={out}\nstderr={err}')
        self.assertIn('COLLISION DIFFERS (all declared): 32 voxels (+32/-0', out)
        self.assertIn('declared [box_a]: +32/-0 voxels (32 total)', out)
        self.assertIn('declared [box_b]: +16/-0 voxels (16 total)', out)
        self.assertIn('undeclared: 0 voxels', out)

        # Box scoped to ["solid"] catches unexpected projectile-solid diff on a wall brush (no bogus proj reuse)
        rc_s, out_s, _ = self._run_declared_cli(
            old_map, new_solid,
            [{'name': 'clip_only', 'box': [0, 0, 0, 32, 32, 16], 'classes': ['solid']}],
        )
        self.assertEqual(rc_s, 1, msg=out_s)
        self.assertIn('COLLISION DIFFERS (all declared): 32 voxels (+32/-0', out_s)
        self.assertIn('PROJECTILE COLLISION DIFFERS: 32 voxels (+32/-0, step=8, 1 ROI(s), 32 undeclared)', out_s)

        # Same solid-only declaration passes when the added brush is actually a clip bevel
        new_clip = self.base + entity_block(
            'worldspawn',
            brush_block(box_faces(0, 0, 0, 32, 32, 16, 'clip')),
        )
        rc_c, out_c, _ = self._run_declared_cli(
            old_map, new_clip,
            [{'name': 'clip_only', 'box': [0, 0, 0, 32, 32, 16], 'classes': ['solid']}],
        )
        self.assertEqual(rc_c, 0, msg=out_c)
        self.assertIn('COLLISION DIFFERS (all declared): 32 voxels (+32/-0', out_c)
        self.assertIn('hull-0/contents identical: projectile collision', out_c)

        # Non-solid class diff (water -> lava) must fail if undeclared and pass if declared
        water_map = self.base + entity_block('worldspawn', brush_block(box_faces(0, 0, 0, 32, 32, 16, '*water')))
        lava_map = self.base + entity_block('worldspawn', brush_block(box_faces(0, 0, 0, 32, 32, 16, '*lava')))
        rc_wl_fail, out_wl_fail, _ = self._run_declared_cli(water_map, lava_map, {})
        self.assertEqual(rc_wl_fail, 1, msg=out_wl_fail)
        self.assertIn('WATER CONTENTS DIFFER: 32 voxels (+0/-32', out_wl_fail)
        self.assertIn('LAVA CONTENTS DIFFER: 32 voxels (+32/-0', out_wl_fail)
        rc_wl_ok, out_wl_ok, _ = self._run_declared_cli(
            water_map, lava_map, {'pool_swap': [0, 0, 0, 32, 32, 16]},
        )
        self.assertEqual(rc_wl_ok, 0, msg=out_wl_ok)
        self.assertIn('WATER CONTENTS DIFFER (all declared): 32 voxels (+0/-32', out_wl_ok)
        self.assertIn('LAVA CONTENTS DIFFER (all declared): 32 voxels (+32/-0', out_wl_ok)

    def test_declared_identical_maps_and_invalid_inputs(self):
        rc_id, out_id, err_id = self._run_declared_cli(
            self.base, self.base, {'unused': [0, 0, 0, 32, 32, 32]},
        )
        self.assertEqual(rc_id, 0, msg=f'stdout={out_id}\nstderr={err_id}')
        self.assertIn('declared audit (1 box(es)): 0 diff voxels (0 undeclared)', out_id)

        rc_empty_ok, _, _ = self._run_declared_cli(self.base, self.base, [])
        self.assertEqual(rc_empty_ok, 0)

        bad_payloads = (
            ('bad_json', '{not json'),
            ('top_int', '42'),
            ('empty_name', {'': [0, 0, 0, 16, 16, 16]}),
            ('dup_name', [
                {'name': 'dup', 'box': [0, 0, 0, 16, 16, 16]},
                {'name': 'dup', 'box': [16, 0, 0, 32, 16, 16]},
            ]),
            ('inverted_bounds', {'bad': [32, 0, 0, 0, 16, 16]}),
            ('zero_thick', {'bad': [0, 0, 0, 0, 16, 16]}),
            ('bool_coord', {'bad': [False, 0, 0, 16, 16, 16]}),
            ('wrong_arity', {'bad': [0, 0, 0, 16]}),
            ('bad_class', {'bad': {'box': [0, 0, 0, 16, 16, 16], 'classes': ['bogus']}}),
            ('empty_classes', {'bad': {'box': [0, 0, 0, 16, 16, 16], 'classes': []}}),
            ('typo_class_key', {'bad': {'box': [0, 0, 0, 16, 16, 16], 'class': ['sky']}}),
            ('typo_list_key', [{'name': 'bad', 'box': [0, 0, 0, 16, 16, 16], 'class': ['solid']}]),
            ('name_in_dict_value', {'bad': {'name': 'bad', 'box': [0, 0, 0, 16, 16, 16]}}),
            ('mixed_geom_keys', {'bad': {'box': [0, 0, 0, 16, 16, 16], 'min': [0, 0, 0], 'max': [16, 16, 16]}}),
        )
        for label, payload in bad_payloads:
            with self.subTest(bad=label):
                rc, _, err = self._run_declared_cli(self.base, self.base, payload)
                self.assertEqual(rc, 2, msg=f'{label}: stderr={err}')
                self.assertNotIn('Traceback', err)

        # Optional documentation keys (note/reason/description) remain accepted
        rc_note, _, err_note = self._run_declared_cli(
            self.base, self.base,
            [{'name': 'documented', 'box': [0, 0, 0, 16, 16, 16], 'note': 'plinth', 'reason': 'visual pass'}],
        )
        self.assertEqual(rc_note, 0, msg=err_note)

        # UTF-8 BOM in changes.json (e.g. from Windows editors) is accepted cleanly
        rc_bom, out_bom, err_bom = self._run_declared_cli(
            self.base, self.base,
            '\ufeff' + json.dumps({'bom_box': [0, 0, 0, 16, 16, 16]}),
        )
        self.assertEqual(rc_bom, 0, msg=f'stdout={out_bom}\nstderr={err_bom}')
        self.assertIn('declared audit (1 box(es)): 0 diff voxels (0 undeclared)', out_bom)

        # Missing declared file exits 2 cleanly
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            pa = tdp / 'a.map'
            pa.write_text(self.base, encoding='utf-8')
            proc = subprocess.run(
                [sys.executable, str(COLLIDE_CMP), str(pa), str(pa), '--declared', str(tdp / 'missing.json')],
                capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 2)
            self.assertNotIn('Traceback', proc.stderr)
            self.assertIn('cannot read declared file', proc.stderr)

    def test_curved_primitive_sub_rounding_deltas_do_not_trigger_spurious_warning(self):
        # Two overlapping curved-style prisms whose vertices are rounded to 0.01u produce
        # sub-0.05u parallel-plane drift (~0.001-0.02u) on matching angled facets.
        p_old = brush_block(rotated_prism_faces(0.0, 0.0, 0, 64, 48.0, 15.0, n_sides=12, digits=2))
        p_new = brush_block(rotated_prism_faces(0.0, 0.0, 0, 64, 48.01, 15.0, n_sides=12, digits=2))
        map_a = self.base + entity_block('worldspawn', p_old)
        map_b = self.base + entity_block('worldspawn', p_new)
        rc, out, err = run_cli(map_a, map_b, extra_args=('--step', '8'))
        self.assertEqual(rc, 0, msg=f'stdout={out}\nstderr={err}')
        self.assertNotIn('parallel planes as close as', err)
        self.assertNotIn('MiB/slice', err)
        self.assertNotIn('unresolved', out)

    def test_distant_non_overlapping_rois_do_not_pair_parallel_planes(self):
        # Two 64-unit cubes 1000 units apart in Y whose X planes differ globally by 0.5u:
        # neither ROI has any sub-64u feature, so --step 8 must not warn about a 0.5u gap.
        map_a = self.base + entity_block(
            'worldspawn',
            brush_block(box_faces(0, 0, 0, 64, 64, 64, 'wall1')),
        )
        map_b = self.base + entity_block(
            'worldspawn',
            brush_block(box_faces(0.5, 1000, 0, 64.5, 1064, 64, 'wall1')),
        )
        rc, out, err = run_cli(map_a, map_b, extra_args=('--step', '8'))
        self.assertEqual(rc, 1, msg=f'stdout={out}\nstderr={err}')
        self.assertNotIn('parallel planes as close as', err)
        self.assertNotIn('not examined', out)

    def test_real_local_thin_gap_and_bridged_crack_still_warn(self):
        # 1) Shifted overlapping wall by 1u -> must warn about 1 unit gap
        map_a = self.base + entity_block('worldspawn', brush_block(box_faces(0, 0, 0, 16, 64, 64, 'wall1')))
        map_b = self.base + entity_block('worldspawn', brush_block(box_faces(1, 0, 0, 17, 64, 64, 'wall1')))
        rc, out, err = run_cli(map_a, map_b, extra_args=('--step', '8'))
        self.assertIn('parallel planes as close as 1 unit', err)
        self.assertIn('try --step 0.5', err)

        # 2) Solid wall split into two halves with a 1u crack between x=16 and x=17 (bridged in same ROI)
        whole = self.base + entity_block('worldspawn', brush_block(box_faces(0, 0, 0, 32, 64, 64, 'wall1')))
        cracked = self.base + entity_block(
            'worldspawn',
            brush_block(box_faces(0, 0, 0, 16, 64, 64, 'wall1')),
            brush_block(box_faces(17, 0, 0, 32, 64, 64, 'wall1')),
        )
        _, _, err_crack = run_cli(whole, cracked, extra_args=('--step', '8'))
        self.assertIn('parallel planes as close as 1 unit', err_crack)
        self.assertIn('try --step 0.5', err_crack)

        # 3) Real 0.1u shift (>= MIN_PLANE_GAP = 0.05u) on overlapping brushes still warns
        map_c = self.base + entity_block('worldspawn', brush_block(box_faces(0.1, 0, 0, 16.1, 64, 64, 'wall1')))
        _, _, err_tenth = run_cli(map_a, map_c, extra_args=('--step', '8'))
        self.assertIn('parallel planes as close as 0.1 units', err_tenth)

        # 4) Unresolved thin shift outside declared boxes must refuse to certify (exit 2)
        rc_unr, out_unr, err_unr = self._run_declared_cli(
            map_a, map_b, {'unused': [100, 100, 0, 132, 132, 32]}, extra_args=('--step', '8'),
        )
        self.assertEqual(rc_unr, 2, msg=f'stdout={out_unr}\nstderr={err_unr}')
        self.assertIn('cannot certify --declared', out_unr)
        self.assertNotIn('0 diff voxels (0 undeclared)', out_unr)

    def test_declared_refuses_to_certify_unresolved_geometry_outside_boxes(self):
        # 1) Declared plinth + undeclared 3u-thick clip wall placed strictly between step=8 voxel
        #    centers (x in [125, 128], between 124 and 132): must exit 2 at step 8, exit 1 at step 1.
        plinth = brush_block(box_faces(0, 0, 0, 32, 32, 16, 'wall1'))
        thin_clip = brush_block(box_faces(125, 0, 0, 128, 64, 64, 'clip'))
        map_a = self.base
        map_b = self.base + entity_block('worldspawn', plinth, thin_clip)
        decl_plinth = {'plinth': [0, 0, 0, 32, 32, 16]}
        rc8, out8, err8 = self._run_declared_cli(map_a, map_b, decl_plinth, extra_args=('--step', '8'))
        self.assertEqual(rc8, 2, msg=f'stdout={out8}\nstderr={err8}')
        solid_section = out8.split('PROJECTILE COLLISION DIFFERS')[0]
        self.assertIn('COLLISION DIFFERS (cannot certify declared):', solid_section)
        self.assertIn('UNRESOLVED outside declared boxes: features down to 3 units', solid_section)
        self.assertNotIn('(all declared)', solid_section)
        self.assertNotIn('undeclared: 0 voxels', solid_section)
        # Clip does not affect projectile hull, so proj remains cleanly certified
        self.assertIn('PROJECTILE COLLISION DIFFERS (all declared):', out8)
        rc1, out1, err1 = self._run_declared_cli(map_a, map_b, decl_plinth, extra_args=('--step', '1'))
        self.assertEqual(rc1, 1, msg=f'stdout={out1}\nstderr={err1}')
        self.assertIn('UNDECLARED:', out1)

        # 2) Declared solid block + undeclared 4u water-surface drop strictly between step=8 centers
        #    (z=5..9, between z=4 and z=12): must exit 2 at step 8, exit 1 at step 2.
        w_old = self.base + entity_block(
            'worldspawn',
            brush_block(box_faces(-128, -128, -32, -64, -64, 9, '*water')),
        )
        w_new = self.base + entity_block(
            'worldspawn',
            plinth,
            brush_block(box_faces(-128, -128, -32, -64, -64, 5, '*water')),
        )
        rc_w8, out_w8, err_w8 = self._run_declared_cli(w_old, w_new, decl_plinth, extra_args=('--step', '8'))
        self.assertEqual(rc_w8, 2, msg=f'stdout={out_w8}\nstderr={err_w8}')
        self.assertIn('cannot certify --declared', out_w8)
        rc_w2, out_w2, err_w2 = self._run_declared_cli(w_old, w_new, decl_plinth, extra_args=('--step', '2'))
        self.assertEqual(rc_w2, 1, msg=f'stdout={out_w2}\nstderr={err_w2}')
        self.assertIn('WATER CONTENTS DIFFER:', out_w2)
        self.assertIn('UNDECLARED:', out_w2)

        # 3) Protrusion < step past declared box: 19u-tall plinth vs 16u-tall box (z=16..19 sits
        #    between step=8 centers 12 and 20): must exit 2 at step 8, exit 1 at step 1.
        tall_plinth = self.base + entity_block(
            'worldspawn',
            brush_block(box_faces(0, 0, 0, 32, 32, 19, 'wall1')),
        )
        rc_p8, out_p8, err_p8 = self._run_declared_cli(self.base, tall_plinth, decl_plinth, extra_args=('--step', '8'))
        self.assertEqual(rc_p8, 2, msg=f'stdout={out_p8}\nstderr={err_p8}')
        self.assertIn('cannot certify declared', out_p8)
        self.assertIn('features down to 3 units', out_p8)
        self.assertIn('cannot certify --declared', err_p8)
        rc_p1, out_p1, err_p1 = self._run_declared_cli(self.base, tall_plinth, decl_plinth, extra_args=('--step', '1'))
        self.assertEqual(rc_p1, 1, msg=f'stdout={out_p1}\nstderr={err_p1}')
        self.assertIn('UNDECLARED:', out_p1)

        # 4) Strict '<' (not '<='): unchanged re-split 8u-thick brush outside boxes exits 0 at step 8,
        #    and thin 2u brush fully covered by declared boxes (including touching boxes) exits 0.
        lamp_a = self.base + entity_block(
            'worldspawn',
            brush_block(box_faces(128, 0, 0, 192, 32, 8, 'wall1')),
        )
        lamp_b = self.base + entity_block(
            'worldspawn',
            plinth,
            brush_block(box_faces(128, 0, 0, 160, 32, 8, 'wall1')),
            brush_block(box_faces(160, 0, 0, 192, 32, 8, 'wall1')),
        )
        rc_lamp, out_lamp, err_lamp = self._run_declared_cli(lamp_a, lamp_b, decl_plinth, extra_args=('--step', '8'))
        self.assertEqual(rc_lamp, 0, msg=f'stdout={out_lamp}\nstderr={err_lamp}')

        thin_inside = self.base + entity_block(
            'worldspawn',
            brush_block(box_faces(0, 0, 0, 64, 32, 2, 'wall1')),
        )
        rc_in, out_in, err_in = self._run_declared_cli(
            self.base, thin_inside,
            {
                'left': [0, 0, 0, 32, 32, 16],
                'right': [32, 0, 0, 64, 32, 16],
            },
            extra_args=('--step', '8'),
        )
        self.assertEqual(rc_in, 0, msg=f'stdout={out_in}\nstderr={err_in}')

        # 5) Slightly oversized declared boxes (grown by 1u or 4u) nicking an adjacent re-split
        #    unchanged floor/wall brush must still exit 0 at step 8 (artificial box-cut strips
        #    widen cleanly into the larger brush), while a real 3u pinched gap still exits 2.
        resplit_a = self.base + entity_block(
            'worldspawn',
            brush_block(box_faces(32, -64, -16, 160, 128, 64, 'wall1')),
        )
        resplit_b = self.base + entity_block(
            'worldspawn',
            plinth,
            brush_block(box_faces(32, -64, -16, 96, 128, 64, 'wall1')),
            brush_block(box_faces(96, -64, -16, 160, 128, 64, 'wall1')),
        )
        for pad in (1, 4):
            with self.subTest(oversized_pad=pad):
                rc_ov, out_ov, err_ov = self._run_declared_cli(
                    resplit_a, resplit_b,
                    {'plinth': [-pad, -pad, -pad, 32 + pad, 32 + pad, 16 + pad]},
                    extra_args=('--step', '8'),
                )
                self.assertEqual(rc_ov, 0, msg=f'pad={pad}: stdout={out_ov}\nstderr={err_ov}')
                self.assertIn('(all declared)', out_ov)

        # Real 3u pinched gap between two declared boxes across a differing brush must exit 2
        # at step 8 (x=25..28 lies strictly between step=8 voxel centers 20 and 28? Use x=21..24,
        # strictly between 20 and 28!).
        wide_bar = self.base + entity_block(
            'worldspawn',
            brush_block(box_faces(0, 0, 0, 64, 32, 16, 'wall1')),
        )
        rc_pinch, out_pinch, err_pinch = self._run_declared_cli(
            self.base, wide_bar,
            {
                'left': [0, 0, 0, 21, 32, 16],
                'right': [24, 0, 0, 64, 32, 16],
            },
            extra_args=('--step', '8'),
        )
        self.assertEqual(rc_pinch, 2, msg=f'stdout={out_pinch}\nstderr={err_pinch}')
        self.assertIn('features down to 3 units', out_pinch)

        # 6) Thin undeclared angled wedge ramp (64u long, 6u tall in z=5..11, strictly between
        #    step=8 centers 4 and 12; no close parallel planes): exits 2 at step 8, 1 at step 2,
        #    and 0 at step 8 when covered by a declared box.
        x0, x1, y0, y1, z0, z1 = 128, 192, 0, 64, 5, 11
        wedge_faces = [
            f'( {x0} {y0} {z0} ) ( {x1} {y0} {z0} ) ( {x1} {y1} {z0} ) wall1 0 0 0 1 1',   # bottom (-z)
            f'( {x1} {y0} {z0} ) ( {x1} {y0} {z1} ) ( {x1} {y1} {z1} ) wall1 0 0 0 1 1',   # back (+x)
            f'( {x0} {y0} {z0} ) ( {x0} {y0} {z1} ) ( {x1} {y0} {z1} ) wall1 0 0 0 1 1',   # side (-y)
            f'( {x0} {y1} {z0} ) ( {x1} {y1} {z0} ) ( {x1} {y1} {z1} ) wall1 0 0 0 1 1',   # side (+y)
            f'( {x0} {y0} {z0} ) ( {x0} {y1} {z0} ) ( {x1} {y1} {z1} ) wall1 0 0 0 1 1',   # sloped top
        ]
        ramp_map = self.base + entity_block('worldspawn', plinth, brush_block(wedge_faces))
        rc_r8, out_r8, err_r8 = self._run_declared_cli(self.base, ramp_map, decl_plinth, extra_args=('--step', '8'))
        self.assertEqual(rc_r8, 2, msg=f'stdout={out_r8}\nstderr={err_r8}')
        self.assertIn('features down to 6 units', out_r8)
        rc_r2, out_r2, err_r2 = self._run_declared_cli(self.base, ramp_map, decl_plinth, extra_args=('--step', '2'))
        self.assertEqual(rc_r2, 1, msg=f'stdout={out_r2}\nstderr={err_r2}')
        self.assertIn('UNDECLARED:', out_r2)
        rc_r_ok, out_r_ok, err_r_ok = self._run_declared_cli(
            self.base, ramp_map,
            {'plinth': [0, 0, 0, 32, 32, 16], 'ramp': [128, 0, 5, 192, 64, 11]},
            extra_args=('--step', '8'),
        )
        self.assertEqual(rc_r_ok, 0, msg=f'stdout={out_r_ok}\nstderr={err_r_ok}')

    def test_declared_step_advice_falls_back_to_gap_when_half_gap_over_budget(self):
        # 2000 x 2000 x 1000 ROI: at step=0.5 it is 32G voxels (over 10G limit), while at step=1
        # it is 4G voxels (4M slice, fits budget). Advice should suggest --step 1 instead of dead-ending.
        comps = [([0.0, 0.0, 0.0], [2000.0, 2000.0, 1000.0])]
        advice = cc._declared_step_advice(comps, 1.0)
        self.assertIn('rerun with --step 1 or extend the declared box', advice)
        self.assertNotIn('compare a narrower pair', advice)

        # Tiny ROI: half-gap (0.5) fits comfortably
        small_comps = [([0.0, 0.0, 0.0], [64.0, 64.0, 64.0])]
        self.assertIn('rerun with --step 0.5 or extend the declared box', cc._declared_step_advice(small_comps, 1.0))

        # Huge ROI with tiny gap (0.05): both 0.025 and 0.05 exceed budget
        over_advice = cc._declared_step_advice(comps, 0.05)
        self.assertIn('resolving at --step 0.05 needs', over_advice)
        self.assertIn('extend the declared box', over_advice)
        self.assertIn('compare a narrower pair', over_advice)

        # Rounding down: 1.1265889u gap must suggest --step 1.12658 (never 1.12659 which exceeds
        # the 1e-6 certification tolerance), while float drift a hair below a clean step (like
        # 1.15 - 1e-8 -> half=0.574999995) keeps the clean number 0.575 within 1e-7.
        round_advice = cc._declared_step_advice(comps, 1.1265889)
        self.assertIn('rerun with --step 1.12658 or extend the declared box', round_advice)
        self.assertNotIn('1.12659', round_advice)
        self.assertEqual(cc._floor_step_str(1.14999999 / 2.0), '0.575')
        self.assertEqual(cc._floor_step_str(1.15 - 1e-14), '1.15')
        for val in (1.1265889, 0.9999999, 9.999999, 0.05, 0.5, 1.0, 1.14999999 / 2.0, 2.730000000000018):
            s = cc._floor_step_str(val)
            self.assertLessEqual(float(s), val + 1e-7, msg=f'val={val} -> {s}')
            self.assertFalse(val < float(s) - 1e-6, msg=f'val={val} -> {s} would re-trigger exit 2')


if __name__ == '__main__':
    unittest.main()
