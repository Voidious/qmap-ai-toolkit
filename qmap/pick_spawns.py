"""Spawn solver on generator JSON: finds mutually invisible, well-spaced dry-floor spots.

Modes:
  --mode max   (default) Maximizes spawn count (up to ~16+) with zero mutual eye-level
               LOS, zone coverage, and minimum spacing (MIND=224, ITEMR=192).
  --mode duel  Selects a classic duel set (default --count 7, matching the 5-7 DM spawns
               of classic duel maps) balancing zero mutual LOS, wide 3D/zone/height spread,
               avoiding RA/MH direct LOS and instant-rush spawns, fast viable weapon +
               YA/GA recovery with positive weapon-race margin, and 1,000u sound diversity.

Usage:
    python3 qmap/pick_spawns.py map.json
    python3 qmap/pick_spawns.py map.json --mode duel [--count 7] [--min-dist 320] [--json out.json]
"""
import argparse
import contextlib
import heapq
import io
import itertools
import json
import math
import os
import random
import sys

WALK_SPEED = 320.0
SOUND_HEAR_DIST = 1000.0
TELE_COST = 48.0  # 0.15s teleporter transit equivalent in walk units

VIABLE_WEAPON_CLASSES = frozenset({
    'weapon_rocketlauncher',
    'weapon_lightning',
    'weapon_grenadelauncher',
    'weapon_supernailgun',
    'weapon_supershotgun',
})
RECOVERY_ARMOR_CLASSES = frozenset({'item_armor2', 'item_armor1'})


def _load_check_env(json_path):
    """Load check.py via exec() into a clean namespace (preserves check.py exec contract)."""
    old_argv = sys.argv
    g = {}
    try:
        sys.argv = ['check.py', str(json_path)]
        check_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'check.py')
        with contextlib.redirect_stdout(io.StringIO()):
            with open(check_path, 'r', encoding='utf-8') as f:
                exec(f.read(), g)
    finally:
        sys.argv = old_argv
    return g


def _build_candidates(g, item_radius, *, sort_candidates=False):
    """Collect dry, level, obstacle-free candidate spawn spots from check.py globals."""
    d = g['d']
    C = g['C']
    XMIN, YMIN = g['XMIN'], g['YMIN']
    cols = g['cols']
    water_nodes = g['water_nodes']
    reach = g['bfs'](g['snodes'][0], step=18)
    items_ = d['items']
    theme = d['theme']

    def mat_under(i, j, z):
        return next((m for a, b, m in cols[i][j] if b == z), None)

    cand = []
    nodes_iter = sorted(reach) if sort_candidates else reach
    for (i, j, z) in nodes_iter:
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
        if any(
            math.dist((x, y), it[1:3]) < (item_radius if it[0].startswith(('weapon', 'item_armor')) or it[4] & 2 else 96)
            and abs(it[3] - z) < 64
            for it in items_
        ):
            continue
        if any(
            math.dist((x, y), ((t[0][0] + t[0][2]) / 2, (t[0][1] + t[0][3]) / 2)) < 96
            or math.dist((x, y), (t[2], t[3])) < 96
            for t in d.get('teleports', []) + d.get('pushes', [])
        ):
            continue
        cand.append((x, y, z, theme[i][j] or 'passage', (i, j, z)))
    return cand, reach


def _los_fn(g):
    solid_at = g['solid_at']

    def los(a, b, eye_a=46, eye_b=46):
        xa, ya, za = a[0], a[1], a[2] + eye_a
        xb, yb, zb = b[0], b[1], b[2] + eye_b
        n = int(math.dist((xa, ya, za), (xb, yb, zb)) // 4)
        if n <= 1:
            return True
        return all(
            not solid_at(xa + (xb - xa) * t / n, ya + (yb - ya) * t / n, za + (zb - za) * t / n)
            for t in range(1, n)
        )

    return los


def _openness(g, p):
    solid_at = g['solid_at']
    best, ang = -1, 0
    for a in range(0, 360, 45):
        r = 0
        ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
        while r < 800 and not solid_at(p[0] + ca * r, p[1] + sa * r, p[2] + 46):
            r += 16
        if r > best:
            best, ang = r, a
    return ang


def _build_weighted_graph(g, reach):
    """Build directed & reversed weighted floor adjacency over check.py's reachable grid."""
    C = g['C']
    neighbours = g['neighbours']
    fwd = {u: [] for u in reach}
    rev = {u: [] for u in reach}
    for u in reach:
        ui, uj, uz = u
        nbs = list(neighbours(u))
        nb_set = set(nbs)
        # Add 8-way flat diagonals when both cardinal sides are passable (matching routes.py)
        for di, dj in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            m = (ui + di, uj + dj, uz)
            if m in reach and (ui + di, uj, uz) in nb_set and (ui, uj + dj, uz) in nb_set:
                nbs.append(m)
        for v in nbs:
            if v not in reach:
                continue
            di, dj = v[0] - ui, v[1] - uj
            if abs(di) > 4 or abs(dj) > 4:
                w = TELE_COST
            else:
                w = C * math.hypot(di, dj) + abs(v[2] - uz) * 0.5
            fwd[u].append((v, w))
            rev[v].append((u, w))
    return fwd, rev


def _dijkstra(adj, start):
    dist = {start: 0.0}
    pq = [(0.0, start)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, 1e18):
            continue
        for v, w in adj.get(u, ()):
            nd = d + w
            if nd < dist.get(v, 1e18):
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist


def _snap_item_node(g, reach, it):
    """Map a generator JSON item tuple (cls, x, y, z, flags) to its nearest reachable floor node."""
    C, XMIN, YMIN = g['C'], g['XMIN'], g['YMIN']
    ix, iy, iz = float(it[1]), float(it[2]), float(it[3])
    ci = int(round((ix - XMIN) / C))
    cj = int(round((iy - YMIN) / C))
    best = None
    for di in range(-3, 4):
        for dj in range(-3, 4):
            for n in ((ci + di, cj + dj, z) for z in range(int(iz) - 64, int(iz) + 33, 8)):
                if n in reach:
                    score = (math.hypot(di, dj), abs(n[2] - iz))
                    if best is None or score < best[0]:
                        best = (score, n)
    if best is not None:
        return best[1]
    # Fallback: closest reachable node within 64u XY and 96u Z
    for n in reach:
        nx = XMIN + n[0] * C
        ny = YMIN + n[1] * C
        if abs(nx - ix) <= 64 and abs(ny - iy) <= 64 and -96 <= n[2] - iz <= 32:
            score = (math.hypot(nx - ix, ny - iy), abs(n[2] - iz))
            if best is None or score < best[0]:
                best = (score, n)
    return best[1] if best is not None else None


def _item_label(cls, flags):
    if cls == 'item_armorInv':
        return 'RA'
    if cls == 'item_armor2':
        return 'YA'
    if cls == 'item_armor1':
        return 'GA'
    if cls == 'item_health':
        return 'MH' if (flags & 2) else ('H15' if (flags & 1) else 'H25')
    short = {
        'weapon_rocketlauncher': 'RL',
        'weapon_lightning': 'LG',
        'weapon_grenadelauncher': 'GL',
        'weapon_supernailgun': 'SNG',
        'weapon_supershotgun': 'SSG',
    }
    return short.get(cls, cls)


def _evaluate_duel_candidates(g, cand, reach, los):
    """Compute per-candidate duel vulnerability and recovery metrics on check.py's grid."""
    fwd, rev = _build_weighted_graph(g, reach)
    items_ = g['d']['items']
    C, XMIN, YMIN = g['C'], g['XMIN'], g['YMIN']

    # Classify items and snap to reachable nodes
    ra_items, mh_items, weap_items, armor_items, health_items = [], [], [], [], []
    for idx, it in enumerate(items_):
        cls, ix, iy, iz, flags = it[0], it[1], it[2], it[3], it[4]
        if flags & 2048:
            continue
        node = _snap_item_node(g, reach, it)
        if node is None:
            continue
        pos = (XMIN + node[0] * C, YMIN + node[1] * C, node[2])
        rec = dict(idx=idx, cls=cls, label=_item_label(cls, flags), node=node, pos=pos)
        if cls == 'item_armorInv':
            ra_items.append(rec)
        elif cls == 'item_health' and (flags & 2):
            mh_items.append(rec)
        if cls in VIABLE_WEAPON_CLASSES:
            weap_items.append(rec)
        if cls in RECOVERY_ARMOR_CLASSES:
            armor_items.append(rec)
        if cls == 'item_health':
            health_items.append(rec)

    ctrl_items = ra_items + mh_items
    # Forward Dijkstra from RA and MH (interception times to candidates & recovery items)
    ctrl_fwd = {r['idx']: _dijkstra(fwd, r['node']) for r in ctrl_items}
    # Reverse Dijkstra from every viable weapon, recovery armor, and health (candidate -> item times)
    weap_rev = {r['idx']: _dijkstra(rev, r['node']) for r in weap_items}
    armor_rev = {r['idx']: _dijkstra(rev, r['node']) for r in armor_items}
    health_rev = {r['idx']: _dijkstra(rev, r['node']) for r in health_items}

    # Controller arrival times at each viable weapon (for weapon-race margin)
    ctrl_to_weap = {}
    for w in weap_items:
        arr = [ctrl_fwd[c['idx']][w['node']] / WALK_SPEED
               for c in ctrl_items if w['node'] in ctrl_fwd[c['idx']]]
        ctrl_to_weap[w['idx']] = min(arr) if arr else None

    metrics = []
    for c in cand:
        cpos = c[:3]
        cnode = c[4]
        d_ra = min((math.dist(cpos, r['pos']) for r in ra_items), default=None)
        d_mh = min((math.dist(cpos, r['pos']) for r in mh_items), default=None)
        los_ra = any(math.dist(cpos, r['pos']) <= 1200.0 and los(r['pos'], cpos, 46, 32) for r in ra_items)
        los_mh = any(math.dist(cpos, r['pos']) <= 1200.0 and los(r['pos'], cpos, 46, 32) for r in mh_items)

        int_ra = min((ctrl_fwd[r['idx']][cnode] / WALK_SPEED for r in ra_items if cnode in ctrl_fwd[r['idx']]), default=None)
        int_mh = min((ctrl_fwd[r['idx']][cnode] / WALK_SPEED for r in mh_items if cnode in ctrl_fwd[r['idx']]), default=None)
        int_vals = [t for t in (int_ra, int_mh) if t is not None]
        int_min = min(int_vals) if int_vals else None

        # Nearest viable weapon & race margin
        best_w = None
        for w in weap_items:
            if cnode in weap_rev[w['idx']]:
                t_w = weap_rev[w['idx']][cnode] / WALK_SPEED
                if best_w is None or t_w < best_w[0]:
                    best_w = (t_w, w)
        if best_w is not None:
            rec_w_s, w_obj = best_w
            rec_w_lbl = w_obj['label']
            cw = ctrl_to_weap[w_obj['idx']]
            w_margin = (cw - rec_w_s) if cw is not None else None
        else:
            rec_w_s, rec_w_lbl, w_margin = None, None, None

        # Nearest recovery armor (YA/GA)
        best_a = None
        for a in armor_items:
            if cnode in armor_rev[a['idx']]:
                t_a = armor_rev[a['idx']][cnode] / WALK_SPEED
                if best_a is None or t_a < best_a[0]:
                    best_a = (t_a, a['label'])
        rec_a_s, rec_a_lbl = best_a if best_a is not None else (None, None)

        # Nearest health
        best_h = None
        for h in health_items:
            if cnode in health_rev[h['idx']]:
                t_h = health_rev[h['idx']][cnode] / WALK_SPEED
                if best_h is None or t_h < best_h[0]:
                    best_h = (t_h, h['label'])
        rec_h_s, rec_h_lbl = best_h if best_h is not None else (None, None)

        hot = bool(los_ra or los_mh or (int_min is not None and int_min < 1.0))
        trapped = bool(
            (rec_a_s is not None and rec_a_s > 3.5)
            or (rec_w_s is not None and rec_w_s > 2.2)
            or (w_margin is not None and w_margin < 0.0 and int_min is not None and int_min < 1.5)
        )

        # Scalar individual quality score (higher = healthier duel spawn)
        score = 0.0
        if los_ra or los_mh:
            score -= 8.0
        if int_min is not None:
            if int_min < 1.0:
                score -= 6.0
            elif int_min < 1.5:
                score -= 2.0
            elif 1.8 <= int_min <= 4.0:
                score += 2.0
            elif int_min > 4.0:
                score += 1.0
        if rec_w_s is not None:
            score += max(-4.0, 2.2 - rec_w_s) * 1.5
        if w_margin is not None:
            score += 2.0 if w_margin > 0.3 else (-2.5 if w_margin < 0.0 else 0.5)
        if rec_a_s is not None:
            score += max(-4.0, 3.0 - rec_a_s) * 1.0
        if d_ra is not None and d_ra > SOUND_HEAR_DIST:
            score += 0.75

        metrics.append(dict(
            dist_ra_3d=round(d_ra, 1) if d_ra is not None else None,
            dist_mh_3d=round(d_mh, 1) if d_mh is not None else None,
            los_ra=los_ra,
            los_mh=los_mh,
            intercept_ra_s=round(int_ra, 2) if int_ra is not None else None,
            intercept_mh_s=round(int_mh, 2) if int_mh is not None else None,
            intercept_min_s=round(int_min, 2) if int_min is not None else None,
            rec_weapon=rec_w_lbl,
            rec_weapon_s=round(rec_w_s, 2) if rec_w_s is not None else None,
            weapon_race_margin_s=round(w_margin, 2) if w_margin is not None else None,
            rec_armor=rec_a_lbl,
            rec_armor_s=round(rec_a_s, 2) if rec_a_s is not None else None,
            rec_health=rec_h_lbl,
            rec_health_s=round(rec_h_s, 2) if rec_h_s is not None else None,
            hot=hot,
            trapped=trapped,
            score=round(score, 3),
        ))
    return metrics


def solve_spawns(json_path, *, mode='max', count=7, min_dist=None, item_radius=None, seeds=600):
    """Solve spawn placement on a generator JSON in 'max' or 'duel' mode."""
    if mode not in ('max', 'duel'):
        raise ValueError(f'Unknown mode: {mode!r}')
    if mode == 'duel' and count < 1:
        raise ValueError('--count must be >= 1')

    g = _load_check_env(json_path)
    if item_radius is None:
        item_radius = int(os.environ.get('ITEMR', 192))
    if min_dist is None:
        default_mind = 320 if mode == 'duel' else 224
        min_dist = int(os.environ.get('MIND', default_mind))

    cand, reach = _build_candidates(g, item_radius, sort_candidates=(mode == 'duel'))
    los = _los_fn(g)
    n = len(cand)
    if n == 0:
        return dict(mode=mode, count=0, candidates=0, spawns=[], metrics_summary={})

    if mode == 'max':
        conf = [set() for _ in range(n)]
        for a_, b_ in itertools.combinations(range(n), 2):
            if math.dist(cand[a_][:3], cand[b_][:3]) < min_dist or los(cand[a_], cand[b_]):
                conf[a_].add(b_)
                conf[b_].add(a_)
        best = None
        for seed in range(seeds):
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
        sel = best[1]
        spawns_out = [
            dict(x=int(cand[v][0]), y=int(cand[v][1]), z=cand[v][2],
                 angle=_openness(g, cand[v]), zone=cand[v][3])
            for v in sel
        ]
        return dict(
            mode='max',
            best_key=best[0],
            count=len(sel),
            candidates=n,
            spawns=spawns_out,
        )

    # Duel mode: use 64u stride when plenty of candidates exist, and evaluate pairwise LOS
    # lazily with memoization so duel solving stays fast (<2s) even on large arenas.
    cand_64 = [c for c in cand if c[4][0] % 4 == 0 and c[4][1] % 4 == 0]
    if len(cand_64) >= max(48, count * 8):
        cand = cand_64
        n = len(cand)

    cmetrics = _evaluate_duel_candidates(g, cand, reach, los)

    conflict_cache = {}

    def conflicts(a_, b_):
        if a_ == b_:
            return True
        pair = (a_, b_) if a_ < b_ else (b_, a_)
        res = conflict_cache.get(pair)
        if res is None:
            res = (math.dist(cand[a_][:3], cand[b_][:3]) < min_dist) or los(cand[a_], cand[b_])
            conflict_cache[pair] = res
        return res

    def compatible(v, chosen):
        return all(not conflicts(v, u) for u in chosen)

    def _set_key(sel):
        k = len(sel)
        los_bad = sum(1 for v in sel if cmetrics[v]['los_ra'] or cmetrics[v]['los_mh'])
        trapped_cnt = sum(1 for v in sel if cmetrics[v]['trapped'])
        hot_cnt = sum(1 for v in sel if cmetrics[v]['hot'])
        zones_hit = len({cand[v][3] for v in sel})
        z_levels = len({round(cand[v][2] / 64.0) for v in sel})
        safe_races = sum(
            1 for v in sel
            if cmetrics[v]['weapon_race_margin_s'] is not None and cmetrics[v]['weapon_race_margin_s'] > 0.0
        )
        ra_quiet = sum(
            1 for v in sel
            if cmetrics[v]['dist_ra_3d'] is not None and cmetrics[v]['dist_ra_3d'] > SOUND_HEAR_DIST
        )
        dmin = (min(math.dist(cand[a_][:3], cand[b_][:3]) for a_, b_ in itertools.combinations(sel, 2))
                if k >= 2 else 0.0)
        mean_score = sum(cmetrics[v]['score'] for v in sel) / max(1, k)
        # Allow at most 1 hot spawn gently; strongly prefer 0 RA/MH direct-LOS & 0 trapped
        hot_excess = max(0, hot_cnt - 1)
        return (
            k,                       # reach requested duel target count (capped at count)
            -los_bad,                # avoid spawns in direct LOS of RA/MH
            -trapped_cnt,            # avoid trapped recovery spawns
            -hot_excess,             # at most 1 hot spawn
            zones_hit,               # spread across distinct zones
            z_levels,                # spread across height tiers
            safe_races,              # spawns beating RA/MH to nearest viable weapon
            min(2, ra_quiet),        # at least 1-2 spawns outside RA's 1,000u sound clip when possible
            round(mean_score + min(dmin, 800.0) / 200.0, 4),
            round(dmin, 2),
        )

    ranked = sorted(range(n), key=lambda v: -cmetrics[v]['score'])
    duel_seeds = min(seeds, 250)
    best = None
    for seed in range(duel_seeds):
        rnd = random.Random(seed)
        sel = []
        pool = list(ranked)
        while pool and len(sel) < count:
            if seed % 3 == 0:
                # Quality + separation + zone-diversity biased pick
                used_zones = {cand[u][3] for u in sel}
                scored = []
                for v in pool:
                    sep = (min(math.dist(cand[v][:3], cand[u][:3]) for u in sel)
                           if sel else 0.0)
                    zone_bonus = 1.5 if cand[v][3] not in used_zones else 0.0
                    scored.append((cmetrics[v]['score'] + zone_bonus + min(sep, 900.0) / 300.0, v))
                scored.sort(reverse=True)
                top = [v for _, v in scored[:min(8, len(scored))]]
                v = rnd.choice(top)
            elif seed % 3 == 1:
                # Top quality pool with light randomization
                top = pool[:min(12, len(pool))]
                v = rnd.choice(top)
            else:
                # Broad randomized pick to discover independent sets in tighter layouts
                v = rnd.choice(pool)
            sel.append(v)
            pool = [u for u in pool if u != v and not conflicts(u, v)]

        key = _set_key(sel)
        if best is None or key > best[0]:
            best = (key, sel)

    # Local 1-swap polish on the best set (bounded top-120 candidate check for speed)
    sel = list(best[1])
    best_key = best[0]
    polish_pool = ranked[:min(120, n)]
    for _pass in range(3):
        improved = False
        for pos_idx in range(len(sel)):
            others = sel[:pos_idx] + sel[pos_idx + 1:]
            for v in polish_pool:
                if v == sel[pos_idx] or v in others:
                    continue
                if not compatible(v, others):
                    continue
                trial = others + [v]
                tkey = _set_key(trial)
                if tkey > best_key:
                    sel = trial
                    best_key = tkey
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break

    spawns_out = []
    for idx, v in enumerate(sel):
        cm = cmetrics[v]
        spawns_out.append(dict(
            id=f'S{idx}',
            x=int(cand[v][0]),
            y=int(cand[v][1]),
            z=cand[v][2],
            angle=_openness(g, cand[v]),
            zone=cand[v][3],
            duel=cm,
        ))

    dmin = (round(min(math.dist((a['x'], a['y'], a['z']), (b['x'], b['y'], b['z']))
                      for a, b in itertools.combinations(spawns_out, 2)), 1)
            if len(spawns_out) >= 2 else 0.0)
    int_vals = [s['duel']['intercept_min_s'] for s in spawns_out if s['duel']['intercept_min_s'] is not None]
    rw_vals = [s['duel']['rec_weapon_s'] for s in spawns_out if s['duel']['rec_weapon_s'] is not None]
    ra_vals = [s['duel']['rec_armor_s'] for s in spawns_out if s['duel']['rec_armor_s'] is not None]
    summary = dict(
        target_count=count,
        selected_count=len(spawns_out),
        zones_hit=len({s['zone'] for s in spawns_out}),
        min_spacing_3d=dmin,
        direct_los_ctrl=sum(1 for s in spawns_out if s['duel']['los_ra'] or s['duel']['los_mh']),
        hot_spawns=sum(1 for s in spawns_out if s['duel']['hot']),
        trapped_recovery=sum(1 for s in spawns_out if s['duel']['trapped']),
        audible_from_ra=sum(1 for s in spawns_out if s['duel']['dist_ra_3d'] is not None and s['duel']['dist_ra_3d'] <= SOUND_HEAR_DIST),
        safe_weapon_race=sum(1 for s in spawns_out if s['duel']['weapon_race_margin_s'] is not None and s['duel']['weapon_race_margin_s'] > 0.0),
        intercept_min_s=min(int_vals) if int_vals else None,
        rec_weapon_max_s=max(rw_vals) if rw_vals else None,
        rec_armor_max_s=max(ra_vals) if ra_vals else None,
    )
    return dict(
        mode='duel',
        count=len(spawns_out),
        candidates=n,
        spawns=spawns_out,
        summary=summary,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('json_path', help='generator JSON path')
    parser.add_argument('--mode', choices=('max', 'duel'), default='max',
                        help='max (default, maximize spawns) or duel (6-7 duel-scored spawns)')
    parser.add_argument('--count', type=int, default=7,
                        help='target spawn count in --mode duel (default 7; classics use 5-7 DM spawns)')
    parser.add_argument('--min-dist', type=int, default=None,
                        help='minimum 3D spawn spacing in units (default MIND env or 224 max / 320 duel)')
    parser.add_argument('--item-radius', type=int, default=None,
                        help='minimum horizontal clearance from major items (default ITEMR env or 192)')
    parser.add_argument('--seeds', type=int, default=600,
                        help='random solver trials (default 600)')
    parser.add_argument('--json', dest='out_json', default=None,
                        help='optional JSON output path for selected spawns and diagnostics')
    args = parser.parse_args()

    res = solve_spawns(
        args.json_path,
        mode=args.mode,
        count=args.count,
        min_dist=args.min_dist,
        item_radius=args.item_radius,
        seeds=args.seeds,
    )

    if res['mode'] == 'max':
        print('best (count, zones, min spacing):', res.get('best_key'), 'from', res['candidates'], 'candidates')
        for s in res['spawns']:
            print(f"    ({s['x']}, {s['y']}, {s['z']}, {s['angle']}, '{s['zone']}'),")
    else:
        sm = res['summary']
        print(f"duel spawns: {sm['selected_count']}/{sm['target_count']} selected from {res['candidates']} candidates "
              f"(zones {sm['zones_hit']}, min 3D {sm['min_spacing_3d']}u, "
              f"RA/MH LOS {sm['direct_los_ctrl']}, hot {sm['hot_spawns']}, trapped {sm['trapped_recovery']}, "
              f"audible RA {sm['audible_from_ra']}/{sm['selected_count']}, "
              f"safe weapon race {sm['safe_weapon_race']}/{sm['selected_count']}, "
              f"max rec weap {sm['rec_weapon_max_s']}s / arm {sm['rec_armor_max_s']}s)")
        for s in res['spawns']:
            print(f"    ({s['x']}, {s['y']}, {s['z']}, {s['angle']}, '{s['zone']}'),")
        print("duel per-spawn diagnostics:")
        for s in res['spawns']:
            dm = s['duel']
            m_str = f"{dm['weapon_race_margin_s']:+.2f}s" if dm['weapon_race_margin_s'] is not None else 'n/a'
            dra_str = f"{dm['dist_ra_3d']}u" if dm['dist_ra_3d'] is not None else 'n/a'
            dmh_str = f"{dm['dist_mh_3d']}u" if dm['dist_mh_3d'] is not None else 'n/a'
            print(f"  {s['id']} ({s['x']}, {s['y']}, {s['z']}) [{s['zone']}]: "
                  f"dRA={dra_str} dMH={dmh_str} "
                  f"los(RA={dm['los_ra']},MH={dm['los_mh']}) int={dm['intercept_min_s']}s | "
                  f"weap={dm['rec_weapon']}({dm['rec_weapon_s']}s, race {m_str}) "
                  f"arm={dm['rec_armor']}({dm['rec_armor_s']}s) hp={dm['rec_health']}({dm['rec_health_s']}s)")

    if args.out_json:
        with open(args.out_json, 'w', encoding='utf-8') as f:
            json.dump(res, f, indent=2)
            f.write('\n')


if __name__ == '__main__':
    main()
