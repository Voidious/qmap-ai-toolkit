"""Spawn solver for SYMMETRIC maps: picks spots on the written half so that no spot - and no
spot's symmetric copy - can see any other at eye level; spread out, clear of items, stairs, pads.
Supports QuakeWorld (default) and Quake 2 (`game='q2'`, enforcing `66u` spawn headroom,
`64x64` `dmspot` floor-pad footprint clearance, and `misc_teleporters` / `item_health_mega`
exclusion). Prints spawn() lines for the written half (the generator adds the copies).

  SYM=rotate (default, 180-degree rotation: (x, y) -> (-x, -y))  or  SYM=mirror ((x, y) -> (-x, y))
  MIND=224   minimum spacing      ITEMR=192   clearance round weapons / armour / Mega
  HALF_X0=64, HALF_X1=1e9   the written half is HALF_X0 < x < HALF_X1 (x > 0 side)
  FLAGR=448  keep this far from flags (read from the JSON)
  EXCLUDE="x0,y0,x1,y1;..."  extra no-spawn rectangles (e.g. a back tunnel)
Flag rooms (themes containing 'flag') are always excluded."""
import itertools
import math
import os
import random
import sys

_QMAP_DIR = os.path.dirname(os.path.abspath(__file__))
if _QMAP_DIR not in sys.path:
    sys.path.insert(0, _QMAP_DIR)
import pick_spawns


def solve_sym_spawns(json_path, *, sym=None, mind=None, item_radius=None,
                     half_x0=None, half_x1=None, flag_radius=None,
                     exclude=None, seeds=None):
    """Solve mutually invisible symmetric spawns on the written half of a generator JSON."""
    g = pick_spawns._load_check_env(json_path)
    d = g['d']
    C = g['C']
    XMIN, YMIN = g['XMIN'], g['YMIN']
    cols = g['cols']
    water_nodes = g['water_nodes']
    gname, _gspec = pick_spawns._resolve_game_spec(g)
    is_q2 = (gname == 'q2')
    reach = g['bfs'](g['snodes'][0], step=18)
    items_ = d['items']
    theme = d['theme']
    pad_centers = pick_spawns._collect_q2_dmspot_pads(d, g) if is_q2 else ()
    mover_boxes, hurt_boxes = pick_spawns._collect_mp_mover_and_hurt_boxes(g, d, is_q2=is_q2)

    def mat_under(i, j, z):
        return next((m for a, b, m in cols[i][j] if b == z), None)

    sym_mode = sym if sym is not None else os.environ.get('SYM', 'rotate')
    copy_fn = (lambda p: (-p[0], -p[1], p[2])) if sym_mode == 'rotate' else (lambda p: (-p[0], p[1], p[2]))
    hx0 = float(half_x0 if half_x0 is not None else os.environ.get('HALF_X0', 64))
    hx1 = float(half_x1 if half_x1 is not None else os.environ.get('HALF_X1', 1e9))
    flagr = float(flag_radius if flag_radius is not None else os.environ.get('FLAGR', 448))
    itemr = int(item_radius if item_radius is not None else os.environ.get('ITEMR', 192))
    min_dist = int(mind if mind is not None else os.environ.get('MIND', 224))
    n_seeds = int(seeds if seeds is not None else os.environ.get('SEEDS', 600))
    flags = [(it[1], it[2]) for it in items_ if it[0].startswith('item_flag')]
    if exclude is None:
        excl = [tuple(float(v) for v in r.split(',')) for r in os.environ.get('EXCLUDE', '').split(';') if r.strip()]
    else:
        excl = list(exclude)

    cand = []
    for (i, j, z) in reach:
        if i % 2 or j % 2:
            continue
        ok = all(
            (i + di, j + dj, z) in reach
            and (i + di, j + dj, z) not in water_nodes
            and mat_under(i + di, j + dj, z) in (None, 'ledge')
            for di in (-2, -1, 0, 1)
            for dj in (-2, -1, 0, 1)
        )
        if not ok:
            continue
        x, y = XMIN + i * C, YMIN + j * C
        if is_q2 and not pick_spawns._q2_spawn_clearance_ok(g, i, j, x, y, z, pad_centers):
            continue
        if pick_spawns._spawn_blocked_by_mover_or_hurt(x, y, z, mover_boxes, hurt_boxes, is_q2=is_q2):
            continue
        cx_s, cy_s, cz_s = copy_fn((x, y, z))
        if pick_spawns._spawn_blocked_by_mover_or_hurt(cx_s, cy_s, cz_s, mover_boxes, hurt_boxes, is_q2=is_q2):
            continue
        if any(
            math.dist((x, y), it[1:3]) < (itemr if pick_spawns._is_major_item(it, is_q2=is_q2) else 96)
            and abs(it[3] - z) < 64
            for it in items_
        ):
            continue
        if pick_spawns._tele_push_too_close(d, x, y, z, is_q2=is_q2, pad_centers=pad_centers):
            continue
        th = theme[i][j] or 'passage'
        if 'flag' in th or not (hx0 < x < hx1):
            continue
        if any(r[0] <= x < r[2] and r[1] <= y < r[3] for r in excl):
            continue
        if any(math.dist((x, y), f) < flagr for f in flags):
            continue
        cand.append((x, y, z, th))

    los = pick_spawns._los_fn(g)
    cand = [c for c in cand if math.dist(c[:3], copy_fn(c)) >= min_dist and not los(c, copy_fn(c))]
    n = len(cand)
    if n == 0:
        return dict(game=gname, sym=sym_mode, best_key=None, count=0, candidates=0, spawns=[])

    conf = [set() for _ in range(n)]
    for a_, b_ in itertools.combinations(range(n), 2):
        A, B = cand[a_], cand[b_]
        RB = copy_fn(B)
        if math.dist(A[:3], B[:3]) < min_dist or los(A, B) or math.dist(A[:3], RB) < min_dist or los(A, RB):
            conf[a_].add(b_)
            conf[b_].add(a_)

    best = None
    for seed in range(n_seeds):
        rnd = random.Random(seed)
        alive = set(range(n))
        sel = []
        while alive:
            m = min(len(conf[v] & alive) for v in alive)
            pool = [v for v in alive if len(conf[v] & alive) <= m + 1]
            v = rnd.choice(pool)
            sel.append(v)
            alive -= conf[v] | {v}
        zones_hit = len({cand[v][3] for v in sel})
        dmin = (min(math.dist(cand[a_][:3], cand[b_][:3]) for a_, b_ in itertools.combinations(sel, 2))
                if len(sel) >= 2 else 0.0)
        key = (len(sel), zones_hit, dmin)
        if best is None or key > best[0]:
            best = (key, sel)

    spawns_out = [
        dict(x=int(cand[v][0]), y=int(cand[v][1]), z=cand[v][2],
             angle=pick_spawns._openness(g, cand[v]), zone=cand[v][3])
        for v in best[1]
    ]
    return dict(
        game=gname,
        sym=sym_mode,
        best_key=best[0],
        count=len(spawns_out),
        candidates=n,
        spawns=spawns_out,
    )


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    usage = 'usage: pick_spawns_sym.py map.json'
    if any(a in ('-h', '--help') for a in args):
        print(usage)
        if __doc__:
            print()
            print(__doc__.strip())
        return 0
    if len(args) != 1:
        print(usage, file=sys.stderr)
        return 2
    res = solve_sym_spawns(args[0])
    if res['game'] == 'q2':
        print('game: q2')
    print('best (count, zones, min spacing):', res['best_key'], 'from', res['candidates'], 'candidates')
    for s in res['spawns']:
        print(f"    ({s['x']}, {s['y']}, {s['z']}, {s['angle']}, '{s['zone']}'),")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
