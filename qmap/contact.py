"""Clan Arena / Rocket Arena 2 / team-mode spawn-spread pacing proxy.

Random team splits over the spawn set; for each split, measures the closest
opposing pair by walking distance. Use it to COMPARE a new map with a known-good
one (e.g. a classic Q1 CA map or a compiled Q2 map like q2dm1.bsp), not as an
absolute first-contact time.

Supports both generator JSON (via check.py, Q1 and Q2) and compiled BSP files
(BSP29/BSP2/BSP2rmq and Quake 2 IBSP:38/QBSP:38 via vprofile.py), including
per-arena grouping for multi-arena Rocket Arena 2 maps (`arena` key on
`info_player_deathmatch` and `info_player_intermission`).

Usage:
    python3 qmap/contact.py map.json [--players 4,8,10,12] [--arena N] [--seed S]
    python3 qmap/contact.py q2map.bsp [--players 4,8,10,12] [--arena N] [--json out.json]
"""
import argparse
import contextlib
import heapq
import io
import json
import math
import os
import random
import statistics
import sys

_QMAP_DIR = os.path.dirname(os.path.abspath(__file__))
if _QMAP_DIR not in sys.path:
    sys.path.insert(0, _QMAP_DIR)

try:
    import games as _games
except ImportError:
    _games = None

DEFAULT_PLAYERS_QW = (8, 10, 12)
DEFAULT_PLAYERS_Q2 = (4, 6, 8, 10, 12)
DEFAULT_TRIALS = 4000
UNREACHABLE_DIST = 10 ** 6
TELE_COST = 48.0


def _parse_int(val):
    if val is None:
        return None
    try:
        return int(str(val).strip())
    except (TypeError, ValueError):
        return None


def _load_json_spawns(path):
    """Load spawn graph from generator JSON by exec()'ing check.py (preserves check.py compat)."""
    saved_argv = list(sys.argv)
    try:
        sys.argv = ['check.py', str(path)]
        with contextlib.redirect_stdout(io.StringIO()):
            g = {}
            check_path = os.path.join(_QMAP_DIR, 'check.py')
            with open(check_path, encoding='utf-8') as fh:
                exec(fh.read(), g)
    finally:
        sys.argv = saved_argv

    d = g['d']
    sp, sn, C = g['spawns'], g['snodes'], g['C']
    if 'resolve_game' in g:
        gname, gspec = g['resolve_game'](d)
    else:
        gname = 'q2' if str(d.get('game', '')).strip().lower() in ('q2', 'quake2') else 'qw'
        gspec = (_games.Q2 if gname == 'q2' else _games.QW) if _games is not None else None
    is_q2 = (gname == 'q2')
    walk_speed = float(gspec.max_speed) if gspec is not None else (300.0 if is_q2 else 320.0)

    reach = [g['bfs'](s) for s in sn]
    n = len(sp)
    dist_matrix = [
        [float(reach[a].get(sn[b], UNREACHABLE_DIST)) * float(C) for b in range(n)]
        for a in range(n)
    ]

    spawn_meta = d.get('spawn_meta') or {}
    spawn_arenas = []
    for idx in range(n):
        meta = spawn_meta.get(str(idx)) or spawn_meta.get(idx) or {}
        spawn_arenas.append(_parse_int(meta.get('arena')))

    arena_names = {}
    for entry in (d.get('ra2_arenas') or ()):
        num = _parse_int(entry.get('arena'))
        if num is not None and num > 0:
            arena_names[num] = str(entry.get('message') or entry.get('name') or f'arena {num}')

    return dict(
        source='json',
        map=os.path.splitext(os.path.basename(str(path)))[0],
        game='q2' if is_q2 else 'qw',
        walk_speed=walk_speed,
        n_spawns=n,
        dist_matrix=dist_matrix,
        spawn_arenas=spawn_arenas,
        arena_names=arena_names,
    )


def _dijkstra_adj(adj, start):
    dist = {start: 0.0}
    pq = [(0.0, start)]
    while pq:
        dd, u = heapq.heappop(pq)
        if dd > dist[u] + 1e-9:
            continue
        for v, cost, kind in adj.get(u, ()):
            w = TELE_COST if kind == 'tele' else float(cost)
            nd = dd + max(w, 0.0)
            if nd < dist.get(v, math.inf):
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist


def _load_bsp_spawns(path):
    """Load spawn graph from a compiled BSP29/BSP2/BSP38 via vprofile.build_floor_graph()."""
    import bsp as bspfile
    import vprofile

    allowed = (
        bspfile.FORMAT_BSP29,
        bspfile.FORMAT_BSP2,
        bspfile.FORMAT_BSP2RMQ,
        bspfile.FORMAT_IBSP38,
        bspfile.FORMAT_QBSP38,
    )
    if os.path.isfile(str(path)):
        bspfile.require_version(str(path), allowed=allowed)
    G = vprofile.build_floor_graph(str(path))
    B = G['bsp']
    is_q2 = bool(B.is_q2)
    gspec = G.get('game') or ((_games.Q2 if is_q2 else _games.QW) if _games is not None else None)
    walk_speed = float(gspec.max_speed) if gspec is not None else (300.0 if is_q2 else 320.0)

    nodes = G['nodes']
    x0, y0 = float(G['x0']), float(G['y0'])
    cell = float(vprofile.C)
    adj = G['adj']
    N_all = len(nodes)

    arena_names = {}
    dm_ents = []
    for ent in B.ents:
        cls = ent.get('classname')
        if cls == 'info_player_intermission':
            anum = _parse_int(ent.get('arena'))
            if anum is not None and anum > 0:
                arena_names[anum] = str(ent.get('message') or f'arena {anum}')
        elif cls == 'info_player_deathmatch' and 'origin' in ent:
            parts = str(ent['origin']).split()
            if len(parts) >= 3:
                try:
                    ox, oy, oz = float(parts[0]), float(parts[1]), float(parts[2])
                except ValueError:
                    continue
                dm_ents.append((ox, oy, oz, _parse_int(ent.get('arena'))))

    # Snap each DM spawn to its closest floor node on vprofile's graph
    snapped = []
    spawn_arenas = []
    node_coords = [(x0 + gi * cell + 8.0, y0 + gj * cell + 8.0, float(f)) for gi, gj, f in nodes]
    for ox, oy, oz, anum in dm_ents:
        best_u = -1
        best_score = math.inf
        floor_guess = oz - 24.0
        for u in range(N_all):
            nx_, ny_, nz_ = node_coords[u]
            dxy = math.hypot(nx_ - ox, ny_ - oy)
            if dxy > 64.0:
                continue
            dz = abs(nz_ - floor_guess)
            if dz > 96.0:
                continue
            score = dxy + 0.5 * dz
            if score < best_score:
                best_score = score
                best_u = u
        if best_u >= 0:
            snapped.append(best_u)
            spawn_arenas.append(anum)

    n = len(snapped)
    reach = [_dijkstra_adj(adj, u) for u in snapped]
    dist_matrix = [
        [float(reach[a].get(snapped[b], UNREACHABLE_DIST)) for b in range(n)]
        for a in range(n)
    ]

    return dict(
        source='bsp',
        map=os.path.splitext(os.path.basename(str(path)))[0],
        game='q2' if is_q2 else 'qw',
        walk_speed=walk_speed,
        n_spawns=n,
        dist_matrix=dist_matrix,
        spawn_arenas=spawn_arenas,
        arena_names=arena_names,
    )


def _sample_group(dist_matrix, indices, player_counts, walk_speed, trials, rng):
    m = len(indices)
    rows = []
    if m < 2:
        return rows
    for players in player_counts:
        eff = min(int(players), m)
        if eff < 2:
            continue
        ts = []
        for _ in range(trials):
            picked = rng.sample(indices, eff)
            half = eff // 2
            team_a = picked[:half]
            team_b = picked[half:]
            # Contact occurs as soon as either opposing player can reach the other (handles one-way drop ledges)
            ts.append(min(min(dist_matrix[a][b], dist_matrix[b][a]) for a in team_a for b in team_b))
        finite = [d for d in ts if d < UNREACHABLE_DIST]
        unreachable = len(ts) - len(finite)
        if finite:
            med = float(statistics.median(finite))
            mean = float(statistics.mean(finite))
        else:
            med = float(UNREACHABLE_DIST)
            mean = float(UNREACHABLE_DIST)
        rows.append(dict(
            players=int(players),
            effective_players=eff,
            median_u=round(med, 1),
            mean_u=round(mean, 1),
            median_s=round(med / walk_speed, 2) if med < UNREACHABLE_DIST else None,
            mean_s=round(mean / walk_speed, 2) if mean < UNREACHABLE_DIST else None,
            unreachable_trials=unreachable,
        ))
    return rows


def contact_proxy(path, *, players=None, arena=None, trials=DEFAULT_TRIALS, seed=None):
    """Compute random team-split closest opposing spawn walking distance on Q1/Q2 JSON or BSP."""
    if trials <= 0:
        raise ValueError('trials must be positive')
    if str(path).lower().endswith('.bsp'):
        data = _load_bsp_spawns(path)
    else:
        data = _load_json_spawns(path)

    is_q2 = (data['game'] == 'q2')
    if players is None:
        player_counts = DEFAULT_PLAYERS_Q2 if is_q2 else DEFAULT_PLAYERS_QW
    else:
        player_counts = tuple(int(p) for p in players)
        if not player_counts or any(p < 2 for p in player_counts):
            raise ValueError('player counts must all be >= 2')

    rng = random.Random(seed) if seed is not None else random
    n = data['n_spawns']
    spawn_arenas = data['spawn_arenas']
    arena_names = data['arena_names']
    distinct_arenas = sorted({a for a in spawn_arenas if a is not None and a > 0})

    groups = []
    if arena is not None:
        target = int(arena)
        if distinct_arenas:
            idxs = [i for i, a in enumerate(spawn_arenas) if a == target]
            if not idxs:
                raise ValueError(f'arena {target} has no spawns (available arenas: {distinct_arenas})')
            groups.append((target, arena_names.get(target, f'arena {target}'), idxs))
        elif target == 1:
            groups.append((1, data['map'], list(range(n))))
        else:
            raise ValueError(f'map has no RA2 arena keys (emulated as single arena 1); arena {target} not found')
    elif len(distinct_arenas) > 1:
        for anum in distinct_arenas:
            idxs = [i for i, a in enumerate(spawn_arenas) if a == anum]
            groups.append((anum, arena_names.get(anum, f'arena {anum}'), idxs))
    else:
        anum = distinct_arenas[0] if len(distinct_arenas) == 1 else None
        aname = arena_names.get(anum, data['map']) if anum is not None else None
        groups.append((anum, aname, list(range(n))))

    arena_reports = []
    for anum, aname, idxs in groups:
        rows = _sample_group(data['dist_matrix'], idxs, player_counts, data['walk_speed'], trials, rng)
        arena_reports.append(dict(
            arena=anum,
            name=aname,
            spawns=len(idxs),
            rows=rows,
        ))

    return dict(
        map=data['map'],
        source=data['source'],
        game=data['game'],
        walk_speed=data['walk_speed'],
        spawns=n,
        trials=int(trials),
        multi_arena=len(arena_reports) > 1,
        arenas=arena_reports,
    )


def format_report(res):
    is_q2 = (res['game'] == 'q2')
    ws = res['walk_speed']
    lines = []
    if is_q2:
        lines.append('game: q2')
    show_time = is_q2 or (res['source'] == 'bsp')
    for grp in res['arenas']:
        if res['multi_arena'] or grp['arena'] is not None:
            label = f" ({grp['name']})" if grp.get('name') else ''
            lines.append(f"arena {grp['arena']}{label} ({grp['spawns']} spawns):")
        if grp['spawns'] < 2:
            lines.append(f"  fewer than 2 reachable spawns ({grp['spawns']}); cannot split teams")
            continue
        for row in grp['rows']:
            cap_note = f" [capped at {row['effective_players']}]" if row['effective_players'] < row['players'] else ''
            unreach_note = (
                f" [{row['unreachable_trials']}/{res['trials']} unreachable]"
                if row.get('unreachable_trials') else ''
            )
            if show_time:
                t_str = f" ({row['median_s']:.1f} s at {ws:g} u/s)" if row['median_s'] is not None else ' (unreachable)'
                lines.append(
                    f"{row['players']:2d} players{cap_note}: closest opposing pair, walking distance: "
                    f"median {row['median_u']:.0f}{t_str}, mean {row['mean_u']:.0f} units{unreach_note}"
                )
            else:
                lines.append(
                    f"{row['players']:2d} players: closest opposing pair, walking distance: "
                    f"median {row['median_u']:.0f}, mean {row['mean_u']:.0f} units{unreach_note}"
                )
    return '\n'.join(lines)


def _parse_players_arg(raw):
    parts = [p.strip() for p in raw.split(',') if p.strip()]
    if not parts:
        raise ValueError('--players requires comma-separated integers >= 2')
    vals = [int(p) for p in parts]
    if any(v < 2 for v in vals):
        raise ValueError('--players values must be >= 2')
    return tuple(vals)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Spawn-spread pacing proxy for CA / RA2 / team modes (Q1/Q2 JSON or compiled BSP).',
        allow_abbrev=False,
    )
    ap.add_argument('path', help='Generator .json or compiled .bsp (BSP29/BSP2/BSP38)')
    ap.add_argument('--players', default=None,
                    help='Comma-separated player counts (default: 8,10,12 for QW; 4,6,8,10,12 for Q2)')
    ap.add_argument('--arena', type=int, default=None,
                    help='Filter to a specific Rocket Arena 2 arena number (1..8)')
    ap.add_argument('--trials', type=int, default=DEFAULT_TRIALS,
                    help=f'Random team-split trials per player count (default: {DEFAULT_TRIALS})')
    ap.add_argument('--seed', type=int, default=None,
                    help='Optional RNG seed for deterministic results')
    ap.add_argument('--json', dest='json_out', default=None,
                    help='Write structured JSON summary to path')
    args = ap.parse_args(argv)

    try:
        players = _parse_players_arg(args.players) if args.players is not None else None
        res = contact_proxy(
            args.path,
            players=players,
            arena=args.arena,
            trials=args.trials,
            seed=args.seed,
        )
        print(format_report(res))
        if args.json_out:
            with open(args.json_out, 'w', encoding='utf-8') as fh:
                json.dump(res, fh, indent=1)
                fh.write('\n')
        return 0
    except (OSError, ValueError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
