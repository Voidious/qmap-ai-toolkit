"""Inventory and relative pickup placement on BSP29 maps; diagnostics, not balance scores."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

import bsp as bspfile
import games
from vprofile import (
    BSP,
    DEFAULT_RJ_HEALTH_COST,
    DEFAULT_RJ_HEALTH_WEIGHT,
    DEFAULT_RJ_MAX_HORIZ,
    DEFAULT_RJ_MAX_Z,
    DEFAULT_RJ_TIME_COST,
    JUMP,
    WALK_SPEED,
    _los,
    origin,
    profile,
)

_GAME = games.QW

EYE = float(_GAME.eye_height)
KINDS = dict(_GAME.item_kinds)
CORNER = set(_GAME.corner_origin_classes)
AMMO = dict(_GAME.ammo_quantities)
MATCHING = {ammo: set(weapons) for ammo, weapons in _GAME.ammo_matching_weapons.items()}
KEYS = set(_GAME.key_labels)
ARMOR_HEALTH = set(_GAME.armor_health_labels)
MAJOR_RESOURCES = set(_GAME.major_resource_labels)
SOUND_HEAR_DIST = _GAME.sound_hear_dist  # stock QW ATTN_NORM linear clip distance in 3D units (within server PHS)
SOUND_EDGE_BAND = 100.0   # +/- uncertainty band around SOUND_HEAR_DIST for item-center proxy


def inventory(entities, game=_GAME):
    counts = Counter()
    items, excluded = [], []
    prefixes = ('item_', 'weapon_') if game.name == 'qw' else ('item_', 'weapon_', 'ammo_')
    for entity_index, entity in enumerate(entities):
        classname = entity.get('classname', '')
        if not classname.startswith(prefixes):
            continue
        flags = int(entity.get('spawnflags', 0))
        spec = game.resolve_item(classname, flags, include_ctf=False)
        kind = spec.label if spec is not None else classname
        coordinates = origin(entity)
        if coordinates.shape != (3,) or not np.isfinite(coordinates).all():
            raise ValueError(f'Invalid item origin at entity {entity_index}')
        cx, cy = game.item_center_xy(classname, coordinates)
        center = np.array([cx, cy], dtype=float)
        record = dict(entity_index=entity_index, classname=classname, kind=kind, spawnflags=flags,
                      origin=coordinates.tolist(), center_xy=center.tolist(),
                      override_fields={key: entity[key] for key in ('count', 'aflag', 'healamount', 'armorvalue') if key in entity})
        if game.spawnflags_on_items and (flags & 2048):
            excluded.append(record)
            continue
        counts[kind] += 1
        record['id'] = f'{kind}{counts[kind]}'
        items.append(record)
    return items, excluded


def prepare(path, inventory_only=False, *, rj=False, rj_max_z=DEFAULT_RJ_MAX_Z,
            rj_max_horiz=DEFAULT_RJ_MAX_HORIZ,
            rj_time_cost=DEFAULT_RJ_TIME_COST, rj_health_cost=DEFAULT_RJ_HEALTH_COST,
            rj_health_weight=DEFAULT_RJ_HEALTH_WEIGHT):
    path = Path(path)
    encoded = path.read_bytes()
    bspfile.require_version(encoded, allowed=(bspfile.FORMAT_BSP29,), path=path)
    if inventory_only:
        result = dict(path=path, sha256=hashlib.sha256(encoded).hexdigest(), bsp=BSP(str(path)))
        if path.read_bytes() != encoded:
            raise ValueError(f'{path}: BSP changed while reading; rerun on a stable build')
        return result
    measured = profile(
        str(path), with_navigation=True, rj=rj,
        rj_max_z=rj_max_z, rj_max_horiz=rj_max_horiz, rj_time_cost=rj_time_cost,
        rj_health_cost=rj_health_cost, rj_health_weight=rj_health_weight,
    )
    if path.read_bytes() != encoded:
        raise ValueError(f'{path}: BSP changed while profiling; rerun on a stable build')
    navigation = measured.pop('_navigation')
    drawing = measured.pop('_draw')
    measured.pop('_check')
    points = np.array([[drawing['x0'] + column * 16 + 8, drawing['y0'] + row * 16 + 8, floor]
                       for column, row, floor in drawing['nodes']], dtype=float)
    prepared = dict(path=path, sha256=hashlib.sha256(encoded).hexdigest(), bsp=navigation['bsp'],
                    navigation=navigation, profile=measured, points=points,
                    reachable=np.asarray(drawing['R'], dtype=bool), rj=bool(rj))
    if rj:
        prepared['reachable_rj'] = np.asarray(navigation['reachable_rj'], dtype=bool)
    return prepared


def world_visible(bsp, first, second):
    return bool(_los(int(bsp.models[0]['h'][0]), bsp.nplane, bsp.nchild, bsp.lcont,
                     bsp.pn, bsp.pd, *map(float, first), *map(float, second)))


def project(item, prepared, reachable_mask=None, game=_GAME):
    points = prepared['points']
    reachable = prepared['reachable'] if reachable_mask is None else reachable_mask
    center = np.array(item['center_xy'])
    bottom = game.item_hull1_z(item['classname'], item['origin'][2]) + game.standing_box.mins[2]
    horizontal = np.abs(points[:, :2] - center)
    candidates = np.nonzero((horizontal.max(axis=1) <= 24) & (points[:, 2] <= bottom + 6)
                            & (points[:, 2] >= bottom - 256))[0]
    if not len(candidates):
        return dict(status='unresolved', reason='no nearby supported floor below the spawn origin'), None
    support = min(candidates, key=lambda index: (np.linalg.norm(points[index, :2] - center), -points[index, 2]))
    floor = points[support, 2]
    result = dict(floor=round(float(floor), 2), support_point=points[support].tolist())
    if reachable[support]:
        result.update(status='center_stance', stance=points[support].tolist())
        return result, int(support)
    candidates = np.nonzero(reachable & (horizontal.max(axis=1) < 47) & (np.abs(points[:, 2] - floor) < game.standing_height))[0]
    candidates = sorted(candidates, key=lambda index: (abs(points[index, 2] - floor), np.linalg.norm(points[index, :2] - center)))
    for candidate in candidates:
        if world_visible(prepared['bsp'], points[candidate] + [0, 0, 28], np.r_[center, floor + 28]):
            result.update(status='nearby_touch_stance', stance=points[candidate].tolist())
            return result, int(candidate)
    result.update(status='unresolved', reason='support has no modeled reachable center or nearby clear touch stance')
    return result, None


def apply_moves(items, moves, game=_GAME):
    identifiers = {item['id']: item for item in items}
    applied = []
    for identifier, coordinates in moves.items():
        if identifier not in identifiers:
            raise ValueError(f'Unknown pickup ID for --move: {identifier}')
        if len(coordinates) != 3 or not np.isfinite(coordinates).all():
            raise ValueError(f'Invalid candidate coordinates for {identifier}')
        item = identifiers[identifier]
        horizontal, vertical, floor = coordinates
        ox, oy, oz = game.item_write_origin(item['classname'], horizontal, vertical, floor)
        applied.append(dict(id=identifier, old_origin=item['origin'], proposed_center_floor=list(coordinates)))
        item['origin'] = [ox, oy, oz]
        item['center_xy'] = [horizontal, vertical]
        item['requested_floor'] = floor
    return applied


_HEALTH_ROTTEN_AMT = _GAME.resolve_item('item_health', 1).amount
_HEALTH_REG_AMT = _GAME.resolve_item('item_health', 0).amount


def supply(items):
    loose_ammo_boxes = {
        kind: {
            'small': sum(1 for item in items if item['kind'] == kind and not (item['spawnflags'] & 1)),
            'big': sum(1 for item in items if item['kind'] == kind and (item['spawnflags'] & 1)),
        }
        for kind in AMMO
    }
    return dict(counts=dict(Counter(item['kind'] for item in items)),
                regular_health=sum(_HEALTH_ROTTEN_AMT if item['kind'] == 'H15' else _HEALTH_REG_AMT if item['kind'] == 'H25' else 0 for item in items),
                loose_ammo={kind: sum(quantities[bool(item['spawnflags'] & 1)] for item in items if item['kind'] == kind)
                            for kind, quantities in AMMO.items()},
                loose_ammo_boxes=loose_ammo_boxes,
                unknown_kinds=sorted({item['kind'] for item in items if item['kind'] not in set(KINDS.values()) | {'MH', 'H15', 'H25'}}),
                overrides_present=[item['id'] for item in items if item['override_fields']])


def _trace_route(source, target, routes_entry, adjacency, all_points, median, include_paths):
    distances, previous = routes_entry
    if target not in distances:
        return dict(model_cost=None, reason='no directed route in the movement model')
    route = [target]
    while route[-1] != source:
        route.append(previous[route[-1]])
    route.reverse()
    points = all_points[route]
    changes = np.diff(points[:, 2])
    kinds = Counter()
    for start, end in zip(route, route[1:]):
        options = [(cost, kind) for neighbor, cost, kind in adjacency[start] if neighbor == end]
        kinds[min(options)[1]] += 1
    cost = float(distances[target])
    out = dict(model_cost=round(cost, 2), relative_to_map_median=round(cost / median, 3) if median else None,
               ascent=round(float(changes[changes > 0].sum()), 2),
               descent=round(float(-changes[changes < 0].sum()), 2), edge_kinds=dict(kinds))
    if include_paths:
        out['path'] = points.tolist()
    return out


def pair_route(first, second, nodes, routes, prepared, include_paths):
    result = dict(from_id=first['id'], to_id=second['id'], model_cost=None, est_walk_s=None, world_eye_los=None)
    source, target = nodes.get(first['id']), nodes.get(second['id'])
    if source is None or target is None:
        result['reason'] = 'unresolved pickup stance'
        return result
    endpoints = prepared['points'][[source, target]]
    result.update(direct_3d=round(float(np.linalg.norm(endpoints[1] - endpoints[0])), 2),
                  world_eye_los=world_visible(prepared['bsp'], endpoints[0] + [0, 0, EYE], endpoints[1] + [0, 0, EYE]))
    traced = _trace_route(source, target, routes[first['id']],
                          prepared['navigation']['adjacency'], prepared['points'],
                          prepared['profile']['travel_median'], include_paths)
    result.update(traced)
    if result['model_cost'] is not None:
        result['est_walk_s'] = round(result['model_cost'] / WALK_SPEED, 2)
    return result


def clusters(items, pairs, visible, vantage_points, median, *, rj_enabled=False):
    result = []
    lookup = {(pair['from_id'], pair['to_id']): pair for pair in pairs}
    rockets = [item for item in items if item['kind'] == 'RL']
    lightning = [item for item in items if item['kind'] == 'LG']
    resources = [item for item in items if item['kind'] in ARMOR_HEALTH]
    for rocket, gun, resource in itertools.product(rockets, lightning, resources):
        identifiers = [rocket['id'], gun['id'], resource['id']]
        options = []
        for order in itertools.permutations(identifiers):
            legs = [lookup[(order[index], order[index + 1])]['model_cost'] for index in range(2)]
            if all(cost is not None for cost in legs):
                options.append((sum(legs), order))
        cycles = []
        for order in itertools.permutations(identifiers):
            legs = [lookup[(order[index], order[(index + 1) % 3])]['model_cost'] for index in range(3)]
            if all(cost is not None for cost in legs):
                cycles.append(sum(legs))
        minimum, order = min(options) if options else (None, None)
        common = None
        if all(visible[identifier] is not None for identifier in identifiers):
            common = np.ones(len(vantage_points), dtype=bool)
            for identifier in identifiers:
                common &= visible[identifier]
        cycle_min = min(cycles) if cycles else None
        record = dict(ids=identifiers, minimum_visit_cost=round(minimum, 2) if minimum is not None else None,
                      minimum_visit_walk_s=round(minimum / WALK_SPEED, 2) if minimum is not None else None,
                      visit_order=order, cycle_cost=round(cycle_min, 2) if cycle_min is not None else None,
                      cycle_walk_s=round(cycle_min / WALK_SPEED, 2) if cycle_min is not None else None,
                      visit_relative_to_map_median=round(minimum / median, 3) if minimum is not None and median else None,
                      common_world_eye_samples=int(common.sum()) if common is not None else None,
                      tested_samples=len(vantage_points),
                      example_common_vantages=vantage_points[common][:3].tolist() if common is not None else [])
        if rj_enabled:
            rj_options = []
            for rorder in itertools.permutations(identifiers):
                rlegs = [(lookup[(rorder[idx], rorder[idx + 1])].get('rj') or {}).get('model_cost') for idx in range(2)]
                if all(cost is not None for cost in rlegs):
                    rj_options.append((sum(rlegs), rorder))
            rj_cycles = []
            for rorder in itertools.permutations(identifiers):
                rlegs = [(lookup[(rorder[idx], rorder[(idx + 1) % 3])].get('rj') or {}).get('model_cost') for idx in range(3)]
                if all(cost is not None for cost in rlegs):
                    rj_cycles.append(sum(rlegs))
            rj_min, rj_order = min(rj_options) if rj_options else (None, None)
            record.update(
                rj_minimum_visit_cost=round(rj_min, 2) if rj_min is not None else None,
                rj_visit_order=rj_order,
                rj_cycle_cost=round(min(rj_cycles), 2) if rj_cycles else None,
                rj_visit_savings=round(max(0.0, minimum - rj_min), 2) if (minimum is not None and rj_min is not None) else None,
            )
        result.append(record)
    return result


def analyze(prepared, moves=None, include_paths=False, vantage_samples=256):
    items, excluded = inventory(prepared['bsp'].ents)
    applied = apply_moves(items, moves or {})
    report = dict(map=prepared['path'].stem, bsp_sha256=prepared['sha256'], hypothetical=bool(applied),
                  proposed_moves=applied, supply=supply(items), items=items,
                  excluded_not_deathmatch=excluded, pairs=[], rl_lg_resource_groups=[])
    if 'navigation' not in prepared:
        return report
    report['geometry_profile'] = {key: value for key, value in prepared['profile'].items()
                                  if key not in ('route_vert_per_1000', 'route_level_pairs', 'item_height_spread', 'key_items')}
    rj_enabled = bool(prepared.get('rj') and 'adjacency_rj' in prepared['navigation'])
    nodes = {}
    nodes_rj = {}
    for item in items:
        item['projection'], node = project(item, prepared)
        if 'requested_floor' in item and abs(item['projection'].get('floor', float('inf')) - item['requested_floor']) > 1:
            item['projection'].update(status='unresolved', reason='candidate does not settle on the requested floor')
            node = None
        if node is not None:
            nodes[item['id']] = node
            if rj_enabled:
                nodes_rj[item['id']] = node
        elif rj_enabled:
            rj_proj, rj_node = project(item, prepared, reachable_mask=prepared['reachable_rj'])
            if 'requested_floor' in item and abs(rj_proj.get('floor', float('inf')) - item['requested_floor']) > 1:
                rj_proj.update(status='unresolved', reason='candidate does not settle on the requested floor')
                rj_node = None
            if rj_node is not None:
                rj_proj['status'] = 'rj_only_' + rj_proj['status']
                item['rj_projection'] = rj_proj
                nodes_rj[item['id']] = rj_node
    key_items = [item for item in items if item['kind'] in KEYS]
    sources = [item for item in items if item['kind'] in KEYS or item['classname'].startswith('weapon_')]
    routes = {item['id']: prepared['navigation']['shortest_paths'](nodes[item['id']])
              for item in sources if item['id'] in nodes}
    routes_rj = ({item['id']: prepared['navigation']['shortest_paths_rj'](nodes_rj[item['id']])
                  for item in sources if item['id'] in nodes_rj} if rj_enabled else None)
    rj_median = (prepared['profile'].get('rj_routing', {}).get('rj_travel_median')
                 or prepared['profile']['travel_median']) if rj_enabled else None
    health_cost = prepared['navigation']['rj_config']['health_cost'] if rj_enabled else 0.0
    shortcuts = []
    for first, second in itertools.permutations(key_items, 2):
        pair = pair_route(first, second, nodes, routes, prepared, include_paths)
        if rj_enabled:
            src_r, dst_r = nodes_rj.get(first['id']), nodes_rj.get(second['id'])
            if src_r is None or dst_r is None:
                pair['rj'] = dict(model_cost=None, rj_hops=0, rj_health_cost=None, cost_delta=None,
                                  time_saved_s=None, cost_reduction_pct=None, unlocked_by_rj=False,
                                  reason='unresolved pickup stance')
            else:
                if pair.get('direct_3d') is None:
                    endpoints = prepared['points'][[src_r, dst_r]]
                    pair['direct_3d'] = round(float(np.linalg.norm(endpoints[1] - endpoints[0])), 2)
                    pair['world_eye_los'] = world_visible(prepared['bsp'], endpoints[0] + [0, 0, EYE], endpoints[1] + [0, 0, EYE])
                traced_r = _trace_route(src_r, dst_r, routes_rj[first['id']],
                                        prepared['navigation']['adjacency_rj'], prepared['points'],
                                        rj_median, include_paths)
                rj_cost = traced_r['model_cost']
                rj_hops = traced_r.get('edge_kinds', {}).get('rj', 0) if rj_cost is not None else 0
                rj_hp = round(rj_hops * health_cost, 1) if rj_cost is not None else None
                walk_cost = pair['model_cost']
                unlocked = (walk_cost is None and rj_cost is not None)
                if walk_cost is not None and rj_cost is not None:
                    delta = round(max(0.0, walk_cost - rj_cost), 2)
                    saved_s = round(delta / WALK_SPEED, 2)
                    pct = round(100.0 * delta / walk_cost, 1) if walk_cost > 0 else 0.0
                else:
                    delta = saved_s = pct = None
                traced_r.update(rj_hops=rj_hops, rj_health_cost=rj_hp, cost_delta=delta,
                                time_saved_s=saved_s, cost_reduction_pct=pct, unlocked_by_rj=unlocked)
                pair['rj'] = traced_r
                if unlocked or (delta is not None and delta > 0 and rj_hops > 0):
                    shortcuts.append(dict(
                        from_id=first['id'], to_id=second['id'],
                        walk_cost=walk_cost, rj_cost=rj_cost,
                        cost_delta=delta, time_saved_s=saved_s, cost_reduction_pct=pct,
                        rj_hops=rj_hops, rj_health_cost=rj_hp, unlocked_by_rj=unlocked,
                    ))
        report['pairs'].append(pair)
    for item in items:
        if item['kind'] not in MATCHING or item['id'] not in nodes:
            continue
        options = [(routes[weapon['id']][0].get(nodes[item['id']], float('inf')), weapon['id'])
                   for weapon in sources if weapon['kind'] in MATCHING[item['kind']] and weapon['id'] in routes]
        if options:
            distance, weapon = min(options)
            item['nearest_matching_weapon'] = dict(id=weapon, weapon_to_ammo_cost=round(distance, 2) if math.isfinite(distance) else None)
    reachable = np.nonzero(prepared['reachable'])[0]
    randomizer = np.random.default_rng(7)
    sample = randomizer.choice(reachable, min(vantage_samples, len(reachable)), replace=False)
    vantage_points = prepared['points'][sample]
    visible = {}
    for item in key_items:
        flags = None
        if item['id'] in nodes:
            flags = np.zeros(len(sample), dtype=bool)
            target = prepared['points'][nodes[item['id']]] + [0, 0, EYE]
            for index, point in enumerate(vantage_points):
                if np.linalg.norm(point - prepared['points'][nodes[item['id']]]) <= 1200:
                    flags[index] = world_visible(prepared['bsp'], point + [0, 0, EYE], target)
        visible[item['id']] = flags
    report['vantage_sampling'] = dict(seed=7, count=len(sample), radius=1200, world_only=True)
    report['rl_lg_resource_groups'] = clusters(key_items, report['pairs'], visible, vantage_points,
                                               prepared['profile']['travel_median'], rj_enabled=rj_enabled)
    report['unresolved_stances'] = [item['id'] for item in items if item['id'] not in nodes]
    if rj_enabled:
        improved = [s for s in shortcuts if not s['unlocked_by_rj'] and (s['cost_delta'] or 0) > 0]
        unlocked_list = [s for s in shortcuts if s['unlocked_by_rj']]
        shortcuts.sort(key=lambda s: (not s['unlocked_by_rj'], -(s['cost_delta'] or 0.0), s['from_id'], s['to_id']))
        report['rj_shortcuts'] = dict(
            rj_config=prepared['navigation']['rj_config'],
            pairs_total=len(report['pairs']),
            pairs_improved=len(improved),
            pairs_unlocked=len(unlocked_list),
            rj_only_items=[item['id'] for item in items if item['id'] not in nodes and item['id'] in nodes_rj],
            unresolved_stances_rj=[item['id'] for item in items if item['id'] not in nodes_rj],
            median_savings_cost=round(float(np.median([s['cost_delta'] for s in improved])), 2) if improved else 0.0,
            median_savings_pct=round(float(np.median([s['cost_reduction_pct'] for s in improved])), 1) if improved else 0.0,
            max_savings_cost=round(max(s['cost_delta'] for s in improved), 2) if improved else 0.0,
            top_shortcuts=shortcuts[:15],
        )
    return report


def draw(report, prepared, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(15, 7), facecolor='#181c22')
    for axis in axes:
        axis.set_facecolor('#252c36')
        axis.tick_params(colors='#c8d0dc', labelsize=8)
    points = prepared['points'][prepared['reachable']]
    axes[0].scatter(points[:, 0], points[:, 1], c=points[:, 2], cmap='viridis', marker='s', s=3, alpha=.65)
    keys = [item for item in report['items'] if item['kind'] in KEYS]
    for item in keys:
        color = '#ffe27a' if item['kind'] in {'RA', 'YA', 'GA'} else '#bc9cff' if item['kind'] in {'MH', 'QUAD', 'PENT', 'RING'} else '#ff7c8b'
        horizontal, vertical = item['center_xy']
        supported = item['projection']['status'] != 'unresolved'
        axes[0].scatter([horizontal], [vertical], marker='D' if supported else 'x', c=color, s=40, zorder=3)
        axes[0].annotate(item['id'], (horizontal, vertical), xytext=(4, 4), textcoords='offset points', color=color, fontsize=8,
                         bbox=dict(fc='#10141acc', ec='none', pad=1), zorder=4)
    axes[0].set_aspect('equal')
    axes[0].set_title('Pickup locations; color = floor; x = unresolved stance', color='white', fontsize=10)
    identifiers = [item['id'] for item in keys]
    values = np.full((len(keys), len(keys)), np.nan)
    for index in range(len(keys)):
        values[index, index] = 0
    for pair in report['pairs']:
        if pair['model_cost'] is not None:
            values[identifiers.index(pair['from_id']), identifiers.index(pair['to_id'])] = pair['model_cost']
    if len(keys):
        palette = plt.get_cmap('magma').copy()
        palette.set_bad('#747b83')
        plotted = axes[1].imshow(values, cmap=palette, interpolation='nearest')
        axes[1].set_xticks(range(len(keys)), identifiers, rotation=90)
        axes[1].set_yticks(range(len(keys)), identifiers)
        bar = figure.colorbar(plotted, ax=axes[1], shrink=.7)
        bar.ax.tick_params(colors='white')
    axes[1].set_xlabel('To pickup', color='white')
    axes[1].set_ylabel('From pickup', color='white')
    axes[1].set_title('Directed model cost, not seconds; gray = unknown', color='white', fontsize=10)
    label = 'HYPOTHETICAL MOVES' if report['hypothetical'] else 'embedded placement'
    figure.suptitle(f"{report['map']} / {label}", color='white')
    figure.tight_layout()
    figure.savefig(destination, dpi=110)
    plt.close(figure)


def _fmt_walk_cost(cost):
    if cost is None:
        return 'None'
    return f"{cost} (~{cost / WALK_SPEED:.1f}s)"


def _sound_band(distance_3d):
    if distance_3d < SOUND_HEAR_DIST - SOUND_EDGE_BAND:
        return f"within {SOUND_HEAR_DIST:g}u"
    if distance_3d <= SOUND_HEAR_DIST + SOUND_EDGE_BAND:
        return f"near {SOUND_HEAR_DIST:g}u clip"
    return f"beyond {SOUND_HEAR_DIST:g}u"


def _rj_phys_cost(pair, hp_pen):
    rj = pair.get('rj') or {}
    rc = rj.get('model_cost')
    if rc is None:
        return None, 0
    hops = int(rj.get('rj_hops', 0))
    return max(0.0, rc - hops * hp_pen), hops


def _format_major_leg(pair, hp_pen):
    """Format a directed major-resource leg; return (label, walk_cost, best_phys_cost, best_hops)."""
    wc = pair.get('model_cost')
    rc_phys, hops = _rj_phys_cost(pair, hp_pen)
    if wc is not None:
        if rc_phys is not None and hops > 0 and rc_phys < wc - 1e-6:
            return (f"{round(wc)} (~{wc / WALK_SPEED:.1f}s; {rc_phys / WALK_SPEED:.1f}s w/ {hops}RJ)",
                    wc, rc_phys, hops)
        return f"{round(wc)} (~{wc / WALK_SPEED:.1f}s)", wc, wc, 0
    if rc_phys is not None:
        if hops > 0:
            return f"{round(rc_phys)} (~{rc_phys / WALK_SPEED:.1f}s, {hops}RJ)", None, rc_phys, hops
        return f"{round(rc_phys)} (~{rc_phys / WALK_SPEED:.1f}s, via RJ stance)", None, rc_phys, 0
    return 'None', None, None, 0


def _format_loose_ammo(supply_info):
    loose = supply_info.get('loose_ammo')
    boxes = supply_info.get('loose_ammo_boxes')
    if isinstance(loose, dict) and isinstance(boxes, dict):
        parts = []
        for kind, total in loose.items():
            bk = boxes.get(kind)
            if isinstance(bk, dict):
                parts.append(f"{kind} {total} ({bk.get('small', 0)}sm+{bk.get('big', 0)}big)")
            else:
                parts.append(f"{kind} {total}")
        return ', '.join(parts)
    return str(loose)


def print_report(report):
    supply_info = report['supply']
    counts = supply_info['counts']
    h15_n, h25_n = counts.get('H15', 0), counts.get('H25', 0)
    print(f"{report['map']}{' (hypothetical)' if report['hypothetical'] else ''}: {counts}")
    print(f"  regular health {supply_info['regular_health']} ({h15_n}xH15 + {h25_n}xH25); standard loose ammo {_format_loose_ammo(supply_info)}")
    if 'geometry_profile' not in report:
        return
    pairs = report['pairs']
    pair_map = {(pair['from_id'], pair['to_id']): pair for pair in pairs}
    kind_by_id = {item['id']: item['kind'] for item in report['items']}
    for item in report['items']:
        if item['kind'] not in ARMOR_HEALTH:
            continue
        parts = []
        for weapon in ('RL', 'LG'):
            options = [pair['model_cost'] for pair in pairs if pair['from_id'] == item['id']
                       and kind_by_id[pair['to_id']] == weapon
                       and pair['model_cost'] is not None]
            if options:
                best = min(options)
                parts.append(f"{weapon}: {round(best)} (~{best / WALK_SPEED:.1f}s)")
            else:
                parts.append(f"{weapon}: None")
        print(f"  {item['id']} -> nearest RL/LG: {', '.join(parts)}; {item['projection']['status']}")
    majors = [item for item in report['items'] if item['kind'] in MAJOR_RESOURCES]
    rjs = report.get('rj_shortcuts')
    if len(majors) >= 2:
        rj_cfg = (rjs or {}).get('rj_config') or {}
        hp_pen = float(rj_cfg.get('health_cost', 0.0)) * float(rj_cfg.get('health_weight', 0.0))
        print(f"  major resource transit (est. walk s at {WALK_SPEED:g} u/s; 3D vs {SOUND_HEAR_DIST:g}u ATTN_NORM clip, PHS-gated):")
        for first, second in itertools.combinations(majors, 2):
            p_ab = pair_map.get((first['id'], second['id']), {})
            p_ba = pair_map.get((second['id'], first['id']), {})
            d3 = p_ab.get('direct_3d')
            if d3 is None:
                d3 = round(math.dist([*first['center_xy'], first['origin'][2]],
                                     [*second['center_xy'], second['origin'][2]]))
            else:
                d3 = round(d3)
            band = _sound_band(d3)
            s_ab, w_ab, b_ab, h_ab = _format_major_leg(p_ab, hp_pen)
            s_ba, w_ba, b_ba, h_ba = _format_major_leg(p_ba, hp_pen)
            cyc_parts = []
            if w_ab is not None and w_ba is not None:
                w_cyc = w_ab + w_ba
                cyc_parts.append(f"walk cycle {round(w_cyc)} (~{w_cyc / WALK_SPEED:.1f}s)")
            if rjs and b_ab is not None and b_ba is not None:
                b_cyc = b_ab + b_ba
                b_hops = h_ab + h_ba
                if w_ab is None or w_ba is None or b_cyc < (w_ab + w_ba) - 1e-6:
                    hop_note = f", {b_hops}RJ" if b_hops > 0 else ", via RJ stance"
                    cyc_parts.append(f"RJ cycle {round(b_cyc)} (~{b_cyc / WALK_SPEED:.1f}s{hop_note})")
            cyc = (', ' + ', '.join(cyc_parts)) if cyc_parts else ''
            print(f"    {first['id']} <-> {second['id']}: -> {s_ab} | <- {s_ba}{cyc}; 3D {d3}u ({band})")
        ras = [item['id'] for item in majors if item['kind'] == 'RA']
        yas = [item['id'] for item in majors if item['kind'] == 'YA']
        mhs = [item['id'] for item in majors if item['kind'] == 'MH']
        for ra_id, ya_id, mh_id in itertools.product(ras, yas, mhs):
            w_best = None
            r_best = None
            for order in itertools.permutations((ra_id, ya_id, mh_id)):
                legs = [pair_map.get((order[i], order[(i + 1) % 3]), {}) for i in range(3)]
                w_costs = [leg.get('model_cost') for leg in legs]
                if all(c is not None for c in w_costs):
                    total = sum(w_costs)
                    if w_best is None or total < w_best[0]:
                        w_best = (total, order)
                if rjs:
                    r_legs = []
                    uses_rj_stance = False
                    for leg in legs:
                        _, walk_cost, best_cost, best_hops = _format_major_leg(leg, hp_pen)
                        if best_cost is None:
                            r_legs = None
                            break
                        if walk_cost is None:
                            uses_rj_stance = True
                        r_legs.append((best_cost, best_hops))
                    if r_legs is not None:
                        total = sum(c for c, _ in r_legs)
                        hops_sum = sum(h for _, h in r_legs)
                        if r_best is None or total < r_best[0]:
                            r_best = (total, hops_sum, uses_rj_stance, order)
            parts_3 = [f"walk {round(w_best[0])} (~{w_best[0] / WALK_SPEED:.1f}s, {'->'.join(w_best[1])})"
                       if w_best is not None else "walk None"]
            if rjs:
                if r_best is not None:
                    if r_best[1] > 0:
                        hop_note = f", {r_best[1]}RJ"
                    elif r_best[2]:
                        hop_note = ", via RJ stance"
                    else:
                        hop_note = ""
                    parts_3.append(f"RJ {round(r_best[0])} (~{r_best[0] / WALK_SPEED:.1f}s{hop_note}, {'->'.join(r_best[3])})")
                else:
                    parts_3.append("RJ None")
            print(f"    3-item cycle ({ra_id}/{ya_id}/{mh_id}): {', '.join(parts_3)}")
    if rjs:
        print(f"  unresolved pickup stances: walk {report['unresolved_stances']}, --rj {rjs['unresolved_stances_rj']} (model limits, not proof of unavailable items)")
    else:
        print(f"  unresolved pickup stances: {report['unresolved_stances']} (model limits, not proof of unavailable items)")
    print(f"  RL + LG + armor/MH location sweeps (model cost / est. walk s at {WALK_SPEED:g} u/s, not pickup timing or a balance grade):")
    for group in sorted(report['rl_lg_resource_groups'], key=lambda record: record['minimum_visit_cost'] if record['minimum_visit_cost'] is not None else float('inf'))[:6]:
        rj_note = ''
        if group.get('rj_minimum_visit_cost') is not None:
            sav = group.get('rj_visit_savings')
            rj_note = f", RJ visit {group['rj_minimum_visit_cost']}" + (f" (-{sav})" if sav else '')
        print(f"    {group['ids']}: visit {_fmt_walk_cost(group['minimum_visit_cost'])}, cycle {_fmt_walk_cost(group['cycle_cost'])}{rj_note}, common eyes {group['common_world_eye_samples']}/{group['tested_samples']}")
    if rjs:
        cfg = rjs['rj_config']
        print(f"  RJ shortcut deltas (max_z {cfg['max_z']:g}u, max_horiz {cfg['max_horiz']:g}u, +{cfg['time_cost_s']:g}s, {cfg['health_cost']:g} HP x {cfg['health_weight']:g}u): "
              f"{rjs['pairs_improved']}/{rjs['pairs_total']} improved, {rjs['pairs_unlocked']} unlocked, "
              f"median -{rjs['median_savings_cost']}u (-{rjs['median_savings_pct']}%), max -{rjs['max_savings_cost']}u")
        if rjs['rj_only_items']:
            print(f"    RJ-only resolved pickups: {rjs['rj_only_items']}")
        for sc in rjs['top_shortcuts'][:6]:
            if sc['unlocked_by_rj']:
                print(f"    {sc['from_id']} -> {sc['to_id']}: walk none -> RJ {sc['rj_cost']} "
                      f"[unlocked, {sc['rj_hops']} RJ, {sc['rj_health_cost']:g} HP]")
            else:
                print(f"    {sc['from_id']} -> {sc['to_id']}: walk {sc['walk_cost']} -> RJ {sc['rj_cost']} "
                      f"(-{sc['cost_delta']}u / -{sc['cost_reduction_pct']}%, -{sc['time_saved_s']}s, {sc['rj_hops']} RJ, {sc['rj_health_cost']:g} HP)")
        hgc = report['geometry_profile'].get('high_ground_counterability')
        if hgc and hgc['platforms_total']:
            print(f"  high-ground counterability: {hgc['platforms_total']} platforms "
                  f"({hgc['walk_counterable']} walk, {hgc['rj_accelerated']} RJ-accelerated, {hgc['rj_only']} RJ-only), "
                  f"inversion median {hgc['walk_inversion_median_s']}s -> {hgc['rj_inversion_median_s']}s")


def parse_move(value):
    try:
        identifier, coordinates = value.split('=', 1)
        position = tuple(map(float, coordinates.split(',')))
        if len(position) != 3 or not np.isfinite(position).all() or not identifier:
            raise ValueError()
        return identifier, position
    except ValueError as error:
        raise argparse.ArgumentTypeError('use ID=x,y,floor, for example LG1=512,768,192') from error


def main(argv=None):
    source_hashes = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                     for name in ('itemprofile.py', 'vprofile.py', 'games.py')}
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('maps', type=Path, nargs='+')
    parser.add_argument('--inventory-only', action='store_true', help='skip movement and visibility modeling')
    parser.add_argument('--json', type=Path, help='write a schema-versioned report')
    parser.add_argument('--png', type=Path, help='write location/matrix figure to file path (single map)')
    parser.add_argument('--png-dir', type=Path, help='write per-map location/matrix figures')
    parser.add_argument('--paths', action='store_true', help='include route coordinates in JSON')
    parser.add_argument('--move', type=parse_move, action='append', default=[], help='hypothetical pickup move; never edits a BSP')
    parser.add_argument('--rj', action='store_true', help='augment movement graph with hull-1 ceiling-checked rocket jumps and report shortcut deltas')
    parser.add_argument('--rj-max-z', type=float, default=DEFAULT_RJ_MAX_Z, help='maximum vertical RJ climb in units (default 240)')
    parser.add_argument('--rj-max-horiz', type=float, default=DEFAULT_RJ_MAX_HORIZ, help='maximum horizontal RJ reach in units (default 192)')
    parser.add_argument('--rj-time-cost', type=float, default=DEFAULT_RJ_TIME_COST, help='extra RJ setup/recovery time penalty in seconds (default 0.25)')
    parser.add_argument('--rj-health-cost', type=float, default=DEFAULT_RJ_HEALTH_COST, help='self-damage HP per RJ (default 40; set 0 for CA)')
    parser.add_argument('--rj-health-weight', type=float, default=DEFAULT_RJ_HEALTH_WEIGHT, help='walk-equivalent distance units per HP spent (default 4.0)')
    arguments = parser.parse_args(argv)
    if arguments.move and (len(arguments.maps) != 1 or arguments.inventory_only):
        parser.error('--move requires one map and movement modeling')
    if arguments.png and arguments.png_dir:
        parser.error('--png and --png-dir are mutually exclusive')
    if arguments.png and len(arguments.maps) != 1:
        parser.error('--png requires a single map; use --png-dir for multiple maps')
    if (arguments.png or arguments.png_dir) and arguments.inventory_only:
        parser.error('--png and --png-dir require movement modeling')
    if arguments.rj and arguments.inventory_only:
        parser.error('--rj requires movement modeling')
    if (arguments.rj_max_z <= JUMP or arguments.rj_max_horiz <= 0 or arguments.rj_time_cost < 0
            or arguments.rj_health_cost < 0 or arguments.rj_health_weight < 0):
        parser.error('invalid --rj parameters')
    moves = dict(arguments.move)
    if len(moves) != len(arguments.move):
        parser.error('each --move ID may appear only once')
    reports = []
    for path in arguments.maps:
        try:
            prepared = prepare(
                path, arguments.inventory_only,
                rj=arguments.rj, rj_max_z=arguments.rj_max_z,
                rj_max_horiz=arguments.rj_max_horiz,
                rj_time_cost=arguments.rj_time_cost,
                rj_health_cost=arguments.rj_health_cost,
                rj_health_weight=arguments.rj_health_weight,
            )
            report = analyze(prepared, moves=moves, include_paths=arguments.paths)
        except (OSError, ValueError, AssertionError) as error:
            parser.error(str(error))
        print_report(report)
        if arguments.png:
            arguments.png.parent.mkdir(parents=True, exist_ok=True)
            draw(report, prepared, arguments.png)
        elif arguments.png_dir:
            arguments.png_dir.mkdir(parents=True, exist_ok=True)
            draw(report, prepared, arguments.png_dir / (path.stem + '.items.png'))
        reports.append(report)
    if arguments.json:
        if any(hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() != digest
               for name, digest in source_hashes.items()):
            parser.error('tool source changed during analysis; rerun with a stable checkout')
        output = dict(schema_version=1, quantity_basis='standard QW items.qc; no mod overrides or respawn-rate simulation',
                      tool_sha256=source_hashes, maps=reports)
        arguments.json.write_text(json.dumps(output, indent=2) + '\n')


if __name__ == '__main__':
    main()
