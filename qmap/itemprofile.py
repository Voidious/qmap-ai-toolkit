"""Inventory and relative pickup placement on BSP29/BSP38 maps; diagnostics, not balance scores."""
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
import trace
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

_ALLOWED_BSP_FORMATS = (
    bspfile.FORMAT_BSP29,
    bspfile.FORMAT_BSP2,
    bspfile.FORMAT_BSP2RMQ,
    bspfile.FORMAT_IBSP38,
    bspfile.FORMAT_QBSP38,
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
DEFAULT_DIFF_MATCH_DIST = 64.0  # max 3D pickup-center distance (u) to pair same-kind items across builds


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
        if flags & 2048:
            excluded.append(record)
            continue
        counts[kind] += 1
        record['id'] = f'{kind}{counts[kind]}'
        items.append(record)
    return items, excluded


def prepare(path, inventory_only=False, *, rj=False, rj_max_z=None,
            rj_max_horiz=None, rj_time_cost=None, rj_health_cost=None,
            rj_health_weight=None):
    path = Path(path)
    encoded = path.read_bytes()
    bspfile.require_version(encoded, allowed=_ALLOWED_BSP_FORMATS, path=path)
    if inventory_only:
        bsp_obj = BSP(str(path))
        if path.read_bytes() != encoded:
            raise ValueError(f'{path}: BSP changed while reading; rerun on a stable build')
        return dict(path=path, sha256=hashlib.sha256(encoded).hexdigest(), bsp=bsp_obj, game=bsp_obj.game)
    if rj and rj_max_z is not None:
        raw_hdr = bspfile.read_bsp(path, allowed=_ALLOWED_BSP_FORMATS)
        g_hdr = games.Q2 if raw_hdr.spec.is_q2 else games.QW
        if rj_max_z <= g_hdr.jump_height:
            raise ValueError(f'rj_max_z ({rj_max_z:g}) must exceed {g_hdr.name} jump_height ({g_hdr.jump_height})')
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
    bsp_obj = navigation['bsp']
    prepared = dict(path=path, sha256=hashlib.sha256(encoded).hexdigest(), bsp=bsp_obj,
                    game=bsp_obj.game, navigation=navigation, profile=measured, points=points,
                    reachable=np.asarray(drawing['R'], dtype=bool), rj=bool(rj))
    if rj:
        prepared['reachable_rj'] = np.asarray(navigation['reachable_rj'], dtype=bool)
    return prepared


def world_visible(bsp, first, second, *, mask=None):
    if getattr(bsp, 'is_q2', False):
        tr = bsp.tracer.box_trace(
            tuple(map(float, first)),
            tuple(map(float, second)),
            box='point',
            mask=trace.MASK_OPAQUE if mask is None else mask,
            include_submodels=False,
        )
        return (not tr.startsolid) and (tr.fraction >= 1.0)
    return bool(_los(int(bsp.models[0]['h'][0]), bsp.nplane, bsp.nchild, bsp.lcont,
                     bsp.pn, bsp.pd, *map(float, first), *map(float, second)))


def _resolve_game(prepared=None, game=None):
    if game is not None:
        return games.get_game(game) if isinstance(game, str) else game
    if prepared is not None:
        if prepared.get('game') is not None:
            g = prepared['game']
            return games.get_game(g) if isinstance(g, str) else g
        bsp_obj = prepared.get('bsp')
        if bsp_obj is not None and getattr(bsp_obj, 'is_q2', False):
            return games.Q2
    return _GAME


def project(item, prepared, reachable_mask=None, game=None):
    game = _resolve_game(prepared, game)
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
        if world_visible(prepared['bsp'], points[candidate] + [0, 0, 28], np.r_[center, floor + 28],
                         mask=trace.MASK_SOLID):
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


def supply(items, game=_GAME):
    ammo_map = game.ammo_quantities
    known_kinds = set(game.item_kinds.values()) | ({'MH', 'H15', 'H25'} if game.spawnflags_on_items else set())
    if game.spawnflags_on_items:
        loose_ammo_boxes = {
            kind: {
                'small': sum(1 for item in items if item['kind'] == kind and not (item['spawnflags'] & 1)),
                'big': sum(1 for item in items if item['kind'] == kind and (item['spawnflags'] & 1)),
            }
            for kind in ammo_map
        }
        loose_ammo = {
            kind: sum(quantities[bool(item['spawnflags'] & 1)] for item in items if item['kind'] == kind)
            for kind, quantities in ammo_map.items()
        }
        regular_health = sum(
            _HEALTH_ROTTEN_AMT if item['kind'] == 'H15' else _HEALTH_REG_AMT if item['kind'] == 'H25' else 0
            for item in items
        )
    else:
        loose_ammo_boxes = {
            kind: {'boxes': sum(1 for item in items if item['kind'] == kind)}
            for kind in ammo_map
        }
        loose_ammo = {
            kind: sum(quantities[0] for item in items if item['kind'] == kind)
            for kind, quantities in ammo_map.items()
        }
        health_amounts = {
            spec.label: spec.amount
            for spec in game.items.values()
            if spec.kind == 'health' and spec.label != 'MH'
        }
        regular_health = sum(health_amounts.get(item['kind'], 0) for item in items)
    return dict(counts=dict(Counter(item['kind'] for item in items)),
                regular_health=regular_health,
                loose_ammo=loose_ammo,
                loose_ammo_boxes=loose_ammo_boxes,
                unknown_kinds=sorted({item['kind'] for item in items if item['kind'] not in known_kinds}),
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


def pair_route(first, second, nodes, routes, prepared, include_paths, game=None):
    game = _resolve_game(prepared, game)
    eye = float(game.eye_height)
    walk_speed = float(game.max_speed)
    result = dict(from_id=first['id'], to_id=second['id'], model_cost=None, est_walk_s=None, world_eye_los=None)
    source, target = nodes.get(first['id']), nodes.get(second['id'])
    if source is None or target is None:
        result['reason'] = 'unresolved pickup stance'
        return result
    endpoints = prepared['points'][[source, target]]
    result.update(direct_3d=round(float(np.linalg.norm(endpoints[1] - endpoints[0])), 2),
                  world_eye_los=world_visible(prepared['bsp'], endpoints[0] + [0, 0, eye], endpoints[1] + [0, 0, eye]))
    traced = _trace_route(source, target, routes[first['id']],
                          prepared['navigation']['adjacency'], prepared['points'],
                          prepared['profile']['travel_median'], include_paths)
    result.update(traced)
    if result['model_cost'] is not None:
        result['est_walk_s'] = round(result['model_cost'] / walk_speed, 2)
    return result


def clusters(items, pairs, visible, vantage_points, median, *, rj_enabled=False, game=_GAME):
    result = []
    lookup = {(pair['from_id'], pair['to_id']): pair for pair in pairs}
    walk_speed = float(game.max_speed)
    secondary_weapon = 'RG' if game.name == 'q2' else 'LG'
    rockets = [item for item in items if item['kind'] == 'RL']
    secondary = [item for item in items if item['kind'] == secondary_weapon]
    resources = [item for item in items if item['kind'] in game.armor_health_labels]
    for rocket, gun, resource in itertools.product(rockets, secondary, resources):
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
                      minimum_visit_walk_s=round(minimum / walk_speed, 2) if minimum is not None else None,
                      visit_order=order, cycle_cost=round(cycle_min, 2) if cycle_min is not None else None,
                      cycle_walk_s=round(cycle_min / walk_speed, 2) if cycle_min is not None else None,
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
    game = _resolve_game(prepared)
    is_q2 = (game.name == 'q2')
    eye = float(game.eye_height)
    walk_speed = float(game.max_speed)
    key_labels = game.key_labels
    matching = {ammo: set(weapons) for ammo, weapons in game.ammo_matching_weapons.items()}
    group_key = 'rl_rg_resource_groups' if is_q2 else 'rl_lg_resource_groups'

    items, excluded = inventory(prepared['bsp'].ents, game=game)
    applied = apply_moves(items, moves or {}, game=game)
    report = dict(map=prepared['path'].stem, game=game.name, bsp_sha256=prepared['sha256'],
                  hypothetical=bool(applied), proposed_moves=applied, supply=supply(items, game=game),
                  items=items, excluded_not_deathmatch=excluded, pairs=[], **{group_key: []})
    if 'navigation' not in prepared:
        return report
    report['geometry_profile'] = {key: value for key, value in prepared['profile'].items()
                                  if key not in ('route_vert_per_1000', 'route_level_pairs', 'item_height_spread', 'key_items')}
    rj_enabled = bool(prepared.get('rj') and 'adjacency_rj' in prepared['navigation'])
    nodes = {}
    nodes_rj = {}
    for item in items:
        item['projection'], node = project(item, prepared, game=game)
        if 'requested_floor' in item and abs(item['projection'].get('floor', float('inf')) - item['requested_floor']) > 1:
            item['projection'].update(status='unresolved', reason='candidate does not settle on the requested floor')
            node = None
        if node is not None:
            nodes[item['id']] = node
            if rj_enabled:
                nodes_rj[item['id']] = node
        elif rj_enabled:
            rj_proj, rj_node = project(item, prepared, reachable_mask=prepared['reachable_rj'], game=game)
            if 'requested_floor' in item and abs(rj_proj.get('floor', float('inf')) - item['requested_floor']) > 1:
                rj_proj.update(status='unresolved', reason='candidate does not settle on the requested floor')
                rj_node = None
            if rj_node is not None:
                rj_proj['status'] = 'rj_only_' + rj_proj['status']
                item['rj_projection'] = rj_proj
                nodes_rj[item['id']] = rj_node
    key_items = [item for item in items if item['kind'] in key_labels]
    sources = [item for item in items if item['kind'] in key_labels or item['classname'].startswith('weapon_')]
    routes = {item['id']: prepared['navigation']['shortest_paths'](nodes[item['id']])
              for item in sources if item['id'] in nodes}
    routes_rj = ({item['id']: prepared['navigation']['shortest_paths_rj'](nodes_rj[item['id']])
                  for item in sources if item['id'] in nodes_rj} if rj_enabled else None)
    rj_median = (prepared['profile'].get('rj_routing', {}).get('rj_travel_median')
                 or prepared['profile']['travel_median']) if rj_enabled else None
    health_cost = prepared['navigation']['rj_config']['health_cost'] if rj_enabled else 0.0
    shortcuts = []
    for first, second in itertools.permutations(key_items, 2):
        pair = pair_route(first, second, nodes, routes, prepared, include_paths, game=game)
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
                    pair['world_eye_los'] = world_visible(prepared['bsp'], endpoints[0] + [0, 0, eye], endpoints[1] + [0, 0, eye])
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
                    saved_s = round(delta / walk_speed, 2)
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
        if item['kind'] not in matching or item['id'] not in nodes:
            continue
        options = [(routes[weapon['id']][0].get(nodes[item['id']], float('inf')), weapon['id'])
                   for weapon in sources if weapon['kind'] in matching[item['kind']] and weapon['id'] in routes]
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
            target = prepared['points'][nodes[item['id']]] + [0, 0, eye]
            for index, point in enumerate(vantage_points):
                if np.linalg.norm(point - prepared['points'][nodes[item['id']]]) <= 1200:
                    flags[index] = world_visible(prepared['bsp'], point + [0, 0, eye], target)
        visible[item['id']] = flags
    report['vantage_sampling'] = dict(seed=7, count=len(sample), radius=1200, world_only=True)
    report[group_key] = clusters(key_items, report['pairs'], visible, vantage_points,
                                 prepared['profile']['travel_median'], rj_enabled=rj_enabled, game=game)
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


def _item_pos3d(item):
    cx, cy = item['center_xy']
    oz = item['origin'][2] if item.get('origin') is not None else 0.0
    return (float(cx), float(cy), float(oz))


def _match_items(before_items, after_items, max_dist=DEFAULT_DIFF_MATCH_DIST):
    """Pair pickups across builds by kind and nearest 3D center within max_dist.

    After the proximity pass, if a kind has exactly one unmatched pickup on each
    side (for example, moving the only BA/MH/RL more than 64u across a room),
    pair that leftover as a move so its route deltas stay attached.
    """
    before_by_kind = {}
    after_by_kind = {}
    for idx, item in enumerate(before_items):
        before_by_kind.setdefault(item['kind'], []).append((idx, item))
    for idx, item in enumerate(after_items):
        after_by_kind.setdefault(item['kind'], []).append((idx, item))

    matched_b = set()
    matched_a = set()
    matches = []
    for kind in sorted(set(before_by_kind) & set(after_by_kind)):
        candidates = []
        for bi, b_item in before_by_kind[kind]:
            bp = _item_pos3d(b_item)
            for ai, a_item in after_by_kind[kind]:
                ap = _item_pos3d(a_item)
                dist = math.dist(bp, ap)
                if dist <= max_dist + 1e-9:
                    candidates.append((dist, b_item['id'], a_item['id'], bi, ai, b_item, a_item))
        candidates.sort(key=lambda row: (row[0], row[1], row[2]))
        for dist, _bid, _aid, bi, ai, b_item, a_item in candidates:
            if bi in matched_b or ai in matched_a:
                continue
            matched_b.add(bi)
            matched_a.add(ai)
            matches.append(dict(
                kind=kind,
                before_id=b_item['id'],
                after_id=a_item['id'],
                distance=round(float(dist), 2),
                before_center_xy=list(b_item['center_xy']),
                after_center_xy=list(a_item['center_xy']),
                before_origin=list(b_item['origin']),
                after_origin=list(a_item['origin']),
            ))
        unmatched_b = [(bi, b_item) for bi, b_item in before_by_kind[kind] if bi not in matched_b]
        unmatched_a = [(ai, a_item) for ai, a_item in after_by_kind[kind] if ai not in matched_a]
        if len(unmatched_b) == 1 and len(unmatched_a) == 1:
            bi, b_item = unmatched_b[0]
            ai, a_item = unmatched_a[0]
            dist = math.dist(_item_pos3d(b_item), _item_pos3d(a_item))
            matched_b.add(bi)
            matched_a.add(ai)
            matches.append(dict(
                kind=kind,
                before_id=b_item['id'],
                after_id=a_item['id'],
                distance=round(float(dist), 2),
                before_center_xy=list(b_item['center_xy']),
                after_center_xy=list(a_item['center_xy']),
                before_origin=list(b_item['origin']),
                after_origin=list(a_item['origin']),
            ))
    matches.sort(key=lambda m: (m['after_id'], m['before_id']))
    added = [
        dict(id=item['id'], kind=item['kind'], center_xy=list(item['center_xy']), origin=list(item['origin']))
        for idx, item in enumerate(after_items) if idx not in matched_a
    ]
    removed = [
        dict(id=item['id'], kind=item['kind'], center_xy=list(item['center_xy']), origin=list(item['origin']))
        for idx, item in enumerate(before_items) if idx not in matched_b
    ]
    return matches, added, removed


def compare(before, after, match_dist=DEFAULT_DIFF_MATCH_DIST):
    """Compare two itemprofile reports (e.g. _b1 vs _b2) of the same game."""
    g_before = before.get('game', 'qw')
    g_after = after.get('game', 'qw')
    if g_before != g_after:
        raise ValueError(f'item diffs require matching games (got {g_before!r} vs {g_after!r})')
    game = games.get_game(g_after)
    walk_speed = float(game.max_speed)

    c1 = (before.get('supply') or {}).get('counts') or {}
    c2 = (after.get('supply') or {}).get('counts') or {}
    all_kinds = sorted(set(c1) | set(c2))
    count_deltas = {k: c2.get(k, 0) - c1.get(k, 0) for k in all_kinds if c2.get(k, 0) != c1.get(k, 0)}

    a1 = (before.get('supply') or {}).get('loose_ammo') or {}
    a2 = (after.get('supply') or {}).get('loose_ammo') or {}
    ammo_deltas = {k: a2.get(k, 0) - a1.get(k, 0) for k in sorted(set(a1) | set(a2)) if a2.get(k, 0) != a1.get(k, 0)}

    before_items = before.get('items', ())
    after_items = after.get('items', ())
    matched_items, added_items, removed_items = _match_items(before_items, after_items, max_dist=match_dist)
    if before_items or after_items:
        after_to_before = {m['after_id']: m['before_id'] for m in matched_items}
    else:
        ids_1 = {p['from_id'] for p in before.get('pairs', ())} | {p['to_id'] for p in before.get('pairs', ())}
        ids_2 = {p['from_id'] for p in after.get('pairs', ())} | {p['to_id'] for p in after.get('pairs', ())}
        after_to_before = {item_id: item_id for item_id in ids_1 & ids_2}

    p1 = {(p['from_id'], p['to_id']): p for p in before.get('pairs', ())}
    p2 = {(p['from_id'], p['to_id']): p for p in after.get('pairs', ())}
    matched_b_pair_keys = set()
    pair_deltas = []
    added_pairs = []
    for a_key in sorted(p2.keys()):
        a_from, a_to = a_key
        b_from = after_to_before.get(a_from)
        b_to = after_to_before.get(a_to)
        if b_from is not None and b_to is not None and (b_from, b_to) in p1:
            b_key = (b_from, b_to)
            matched_b_pair_keys.add(b_key)
            m1 = p1[b_key].get('model_cost')
            m2 = p2[a_key].get('model_cost')
            dc = round(m2 - m1, 2) if (m1 is not None and m2 is not None) else None
            ds = round(dc / walk_speed, 2) if dc is not None else None
            status_change = (
                'lost' if (m1 is not None and m2 is None)
                else 'gained' if (m1 is None and m2 is not None)
                else None
            )
            pair_deltas.append(dict(
                from_id=a_from, to_id=a_to,
                before_from_id=b_from, before_to_id=b_to,
                before_cost=m1, after_cost=m2, delta_cost=dc, delta_walk_s=ds,
                status_change=status_change,
                before_los=p1[b_key].get('world_eye_los'), after_los=p2[a_key].get('world_eye_los'),
            ))
        else:
            added_pairs.append(dict(from_id=a_from, to_id=a_to, model_cost=p2[a_key].get('model_cost')))
    removed_pairs = [
        dict(from_id=k[0], to_id=k[1], model_cost=p1[k].get('model_cost'))
        for k in sorted(p1.keys() - matched_b_pair_keys)
    ]

    group_key = 'rl_rg_resource_groups' if game.name == 'q2' else 'rl_lg_resource_groups'
    g1 = {tuple(g['ids']): g for g in before.get(group_key, ())}
    g2 = {tuple(g['ids']): g for g in after.get(group_key, ())}
    group_deltas = []
    for a_gid in sorted(g2.keys()):
        b_gid = tuple(after_to_before.get(item_id) for item_id in a_gid)
        if any(bid is None for bid in b_gid) or b_gid not in g1:
            continue
        v1, v2 = g1[b_gid].get('minimum_visit_cost'), g2[a_gid].get('minimum_visit_cost')
        cy1, cy2 = g1[b_gid].get('cycle_cost'), g2[a_gid].get('cycle_cost')
        group_deltas.append(dict(
            ids=list(a_gid),
            before_ids=list(b_gid),
            before_visit=v1, after_visit=v2,
            delta_visit=round(v2 - v1, 2) if (v1 is not None and v2 is not None) else None,
            before_cycle=cy1, after_cycle=cy2,
            delta_cycle=round(cy2 - cy1, 2) if (cy1 is not None and cy2 is not None) else None,
        ))

    rh1 = (before.get('supply') or {}).get('regular_health', 0)
    rh2 = (after.get('supply') or {}).get('regular_health', 0)
    return dict(
        game=game.name,
        before_map=before['map'],
        after_map=after['map'],
        before_sha256=before.get('bsp_sha256'),
        after_sha256=after.get('bsp_sha256'),
        match_distance=float(match_dist),
        matched_items=matched_items,
        added_items=added_items,
        removed_items=removed_items,
        supply_delta=dict(
            counts=count_deltas,
            regular_health=rh2 - rh1,
            loose_ammo=ammo_deltas,
        ),
        matched_pairs=len(pair_deltas),
        added_pairs=added_pairs,
        removed_pairs=removed_pairs,
        pair_deltas=pair_deltas,
        group_deltas=group_deltas,
        unresolved_before=before.get('unresolved_stances', []),
        unresolved_after=after.get('unresolved_stances', []),
    )


def draw(report, prepared, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    game = _resolve_game(prepared, report.get('game'))
    key_labels = game.key_labels
    armor_kinds = {'RA', 'YA', 'GA', 'BA', 'CA', 'JA'}
    power_kinds = {'MH', 'QUAD', 'PENT', 'RING', 'INVULN', 'PSHIELD', 'PSCREEN'}

    figure, axes = plt.subplots(1, 2, figsize=(15, 7), facecolor='#181c22')
    for axis in axes:
        axis.set_facecolor('#252c36')
        axis.tick_params(colors='#c8d0dc', labelsize=8)
    points = prepared['points'][prepared['reachable']]
    axes[0].scatter(points[:, 0], points[:, 1], c=points[:, 2], cmap='viridis', marker='s', s=3, alpha=.65)
    keys = [item for item in report['items'] if item['kind'] in key_labels]
    for item in keys:
        color = '#ffe27a' if item['kind'] in armor_kinds else '#bc9cff' if item['kind'] in power_kinds else '#ff7c8b'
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
        if pair['model_cost'] is not None and pair['from_id'] in identifiers and pair['to_id'] in identifiers:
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
    game_tag = f" [{game.name}]" if game.name != 'qw' else ''
    figure.suptitle(f"{report['map']}{game_tag} / {label}", color='white')
    figure.tight_layout()
    figure.savefig(destination, dpi=110)
    plt.close(figure)


def draw_diff(before, after, diff, prepared_before, prepared_after, destination):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.colors import TwoSlopeNorm
    import matplotlib.pyplot as plt

    game = _resolve_game(prepared_after, diff.get('game'))
    key_labels = game.key_labels
    armor_kinds = {'RA', 'YA', 'GA', 'BA', 'CA', 'JA'}
    power_kinds = {'MH', 'QUAD', 'PENT', 'RING', 'INVULN', 'PSHIELD', 'PSCREEN'}

    figure, axes = plt.subplots(1, 2, figsize=(15, 7), facecolor='#181c22')
    for axis in axes:
        axis.set_facecolor('#252c36')
        axis.tick_params(colors='#c8d0dc', labelsize=8)
    points = prepared_after['points'][prepared_after['reachable']]
    axes[0].scatter(points[:, 0], points[:, 1], c=points[:, 2], cmap='viridis', marker='s', s=3, alpha=.65)
    match_by_after = {m['after_id']: m for m in diff.get('matched_items', ())}
    removed_ids = {it['id'] for it in diff.get('removed_items', ())}
    after_keys = [item for item in after['items'] if item['kind'] in key_labels]
    removed_keys = [item for item in before['items'] if item['kind'] in key_labels and item['id'] in removed_ids]
    for item in removed_keys:
        rx, ry = item['center_xy']
        axes[0].scatter([rx], [ry], marker='o', facecolors='none', edgecolors='#ff6b6b', s=44, lw=1.2, zorder=2)
        axes[0].annotate(f"-{item['id']}", (rx, ry), xytext=(4, -10), textcoords='offset points', color='#ff9e9e', fontsize=7.5,
                         bbox=dict(fc='#10141acc', ec='none', pad=1), zorder=3)
    for item in after_keys:
        color = '#ffe27a' if item['kind'] in armor_kinds else '#bc9cff' if item['kind'] in power_kinds else '#ff7c8b'
        hx, hy = item['center_xy']
        matched = match_by_after.get(item['id'])
        if matched is not None and matched['distance'] > 1e-6:
            px, py = matched['before_center_xy']
            axes[0].plot([px, hx], [py, hy], '--', color='#00f0ff', lw=1.2, zorder=2)
            axes[0].scatter([px], [py], marker='o', facecolors='none', edgecolors='#00f0ff', s=36, zorder=2)
        elif matched is None:
            axes[0].scatter([hx], [hy], marker='o', facecolors='none', edgecolors='#5ef28c', s=76, lw=1.4, zorder=2)
        supported = item['projection']['status'] != 'unresolved'
        axes[0].scatter([hx], [hy], marker='D' if supported else 'x', c=color, s=40, zorder=3)
        label_txt = item['id'] if matched is not None else f"+{item['id']}"
        axes[0].annotate(label_txt, (hx, hy), xytext=(4, 4), textcoords='offset points', color=color, fontsize=8,
                         bbox=dict(fc='#10141acc', ec='none', pad=1), zorder=4)
    axes[0].set_aspect('equal')
    axes[0].set_title(f"{after['map']} pickups (cyan=moved, +green=added, -red=removed)", color='white', fontsize=10)

    identifiers = [item['id'] for item in after_keys if item['id'] in match_by_after]
    values = np.full((len(identifiers), len(identifiers)), np.nan)
    for index in range(len(identifiers)):
        values[index, index] = 0.0
    for d in diff['pair_deltas']:
        if d['delta_cost'] is not None and d['from_id'] in identifiers and d['to_id'] in identifiers:
            values[identifiers.index(d['from_id']), identifiers.index(d['to_id'])] = d['delta_cost']
    if identifiers:
        finite = values[np.isfinite(values)]
        vlim = max(float(np.max(np.abs(finite))) if len(finite) else 0.0, 16.0)
        palette = plt.get_cmap('coolwarm').copy()
        palette.set_bad('#747b83')
        plotted = axes[1].imshow(values, cmap=palette, norm=TwoSlopeNorm(vcenter=0.0, vmin=-vlim, vmax=vlim),
                                 interpolation='nearest')
        axes[1].set_xticks(range(len(identifiers)), identifiers, rotation=90)
        axes[1].set_yticks(range(len(identifiers)), identifiers)
        bar = figure.colorbar(plotted, ax=axes[1], shrink=.7)
        bar.ax.tick_params(colors='white')
    axes[1].set_xlabel('To pickup', color='white')
    axes[1].set_ylabel('From pickup', color='white')
    axes[1].set_title('Route-cost delta (after minus before; blue = shorter, red = longer)', color='white', fontsize=10)
    game_tag = f" [{game.name}]" if game.name != 'qw' else ''
    figure.suptitle(f"Item diff{game_tag}: {before['map']} -> {after['map']}", color='white')
    figure.tight_layout()
    figure.savefig(destination, dpi=110)
    plt.close(figure)


def _fmt_walk_cost(cost, walk_speed=WALK_SPEED):
    if cost is None:
        return 'None'
    return f"{cost} (~{cost / walk_speed:.1f}s)"


def _sound_band(distance_3d, hear_dist=SOUND_HEAR_DIST):
    if distance_3d < hear_dist - SOUND_EDGE_BAND:
        return f"within {hear_dist:g}u"
    if distance_3d <= hear_dist + SOUND_EDGE_BAND:
        return f"near {hear_dist:g}u clip"
    return f"beyond {hear_dist:g}u"


def _rj_phys_cost(pair, hp_pen):
    rj = pair.get('rj') or {}
    rc = rj.get('model_cost')
    if rc is None:
        return None, 0
    hops = int(rj.get('rj_hops', 0))
    return max(0.0, rc - hops * hp_pen), hops


def _format_major_leg(pair, hp_pen, walk_speed=WALK_SPEED):
    """Format a directed major-resource leg; return (label, walk_cost, best_phys_cost, best_hops)."""
    wc = pair.get('model_cost')
    rc_phys, hops = _rj_phys_cost(pair, hp_pen)
    if wc is not None:
        if rc_phys is not None and hops > 0 and rc_phys < wc - 1e-6:
            return (f"{round(wc)} (~{wc / walk_speed:.1f}s; {rc_phys / walk_speed:.1f}s w/ {hops}RJ)",
                    wc, rc_phys, hops)
        return f"{round(wc)} (~{wc / walk_speed:.1f}s)", wc, wc, 0
    if rc_phys is not None:
        if hops > 0:
            return f"{round(rc_phys)} (~{rc_phys / walk_speed:.1f}s, {hops}RJ)", None, rc_phys, hops
        return f"{round(rc_phys)} (~{rc_phys / walk_speed:.1f}s, via RJ stance)", None, rc_phys, 0
    return 'None', None, None, 0


def _format_loose_ammo(supply_info):
    loose = supply_info.get('loose_ammo')
    boxes = supply_info.get('loose_ammo_boxes')
    if isinstance(loose, dict) and isinstance(boxes, dict):
        parts = []
        for kind, total in loose.items():
            bk = boxes.get(kind)
            if isinstance(bk, dict) and 'small' in bk:
                parts.append(f"{kind} {total} ({bk.get('small', 0)}sm+{bk.get('big', 0)}big)")
            elif isinstance(bk, dict) and 'boxes' in bk:
                parts.append(f"{kind} {total} ({bk.get('boxes', 0)} box)")
            else:
                parts.append(f"{kind} {total}")
        return ', '.join(parts)
    return str(loose)


def print_report(report):
    game = games.get_game(report.get('game', 'qw'))
    is_q2 = (game.name == 'q2')
    walk_speed = float(game.max_speed)
    hear_dist = float(game.sound_hear_dist)
    armor_health = game.armor_health_labels
    major_resources = game.major_resource_labels
    primary_weapons = ('RL', 'RG') if is_q2 else ('RL', 'LG')
    weapon_pair_label = 'RL/RG' if is_q2 else 'RL/LG'
    group_key = 'rl_rg_resource_groups' if is_q2 else 'rl_lg_resource_groups'

    if is_q2:
        print('game: q2')
    supply_info = report['supply']
    counts = supply_info['counts']
    print(f"{report['map']}{' (hypothetical)' if report['hypothetical'] else ''}: {counts}")
    if is_q2:
        h2_n, h10_n, h25_n = counts.get('H2', 0), counts.get('H10', 0), counts.get('H25', 0)
        print(f"  regular health {supply_info['regular_health']} ({h2_n}xH2 + {h10_n}xH10 + {h25_n}xH25); standard loose ammo {_format_loose_ammo(supply_info)}")
    else:
        h15_n, h25_n = counts.get('H15', 0), counts.get('H25', 0)
        print(f"  regular health {supply_info['regular_health']} ({h15_n}xH15 + {h25_n}xH25); standard loose ammo {_format_loose_ammo(supply_info)}")
    if 'geometry_profile' not in report:
        return
    pairs = report['pairs']
    pair_map = {(pair['from_id'], pair['to_id']): pair for pair in pairs}
    kind_by_id = {item['id']: item['kind'] for item in report['items']}
    for item in report['items']:
        if item['kind'] not in armor_health:
            continue
        parts = []
        for weapon in primary_weapons:
            options = [pair['model_cost'] for pair in pairs if pair['from_id'] == item['id']
                       and kind_by_id[pair['to_id']] == weapon
                       and pair['model_cost'] is not None]
            if options:
                best = min(options)
                parts.append(f"{weapon}: {round(best)} (~{best / walk_speed:.1f}s)")
            else:
                parts.append(f"{weapon}: None")
        print(f"  {item['id']} -> nearest {weapon_pair_label}: {', '.join(parts)}; {item['projection']['status']}")
    majors = [item for item in report['items'] if item['kind'] in major_resources]
    rjs = report.get('rj_shortcuts')
    if len(majors) >= 2:
        rj_cfg = (rjs or {}).get('rj_config') or {}
        hp_pen = float(rj_cfg.get('health_cost', 0.0)) * float(rj_cfg.get('health_weight', 0.0))
        print(f"  major resource transit (est. walk s at {walk_speed:g} u/s; 3D vs {hear_dist:g}u ATTN_NORM clip, PHS-gated):")
        for first, second in itertools.combinations(majors, 2):
            p_ab = pair_map.get((first['id'], second['id']), {})
            p_ba = pair_map.get((second['id'], first['id']), {})
            d3 = p_ab.get('direct_3d')
            if d3 is None:
                d3 = round(math.dist([*first['center_xy'], first['origin'][2]],
                                     [*second['center_xy'], second['origin'][2]]))
            else:
                d3 = round(d3)
            band = _sound_band(d3, hear_dist)
            s_ab, w_ab, b_ab, h_ab = _format_major_leg(p_ab, hp_pen, walk_speed)
            s_ba, w_ba, b_ba, h_ba = _format_major_leg(p_ba, hp_pen, walk_speed)
            cyc_parts = []
            if w_ab is not None and w_ba is not None:
                w_cyc = w_ab + w_ba
                cyc_parts.append(f"walk cycle {round(w_cyc)} (~{w_cyc / walk_speed:.1f}s)")
            if rjs and b_ab is not None and b_ba is not None:
                b_cyc = b_ab + b_ba
                b_hops = h_ab + h_ba
                if w_ab is None or w_ba is None or b_cyc < (w_ab + w_ba) - 1e-6:
                    hop_note = f", {b_hops}RJ" if b_hops > 0 else ", via RJ stance"
                    cyc_parts.append(f"RJ cycle {round(b_cyc)} (~{b_cyc / walk_speed:.1f}s{hop_note})")
            cyc = (', ' + ', '.join(cyc_parts)) if cyc_parts else ''
            print(f"    {first['id']} <-> {second['id']}: -> {s_ab} | <- {s_ba}{cyc}; 3D {d3}u ({band})")
        top_armor_kind = 'BA' if is_q2 else 'RA'
        mid_armor_kind = 'CA' if is_q2 else 'YA'
        top_armors = [item['id'] for item in majors if item['kind'] == top_armor_kind]
        mid_armors = [item['id'] for item in majors if item['kind'] == mid_armor_kind]
        mhs = [item['id'] for item in majors if item['kind'] == 'MH']
        for a1_id, a2_id, mh_id in itertools.product(top_armors, mid_armors, mhs):
            w_best = None
            r_best = None
            for order in itertools.permutations((a1_id, a2_id, mh_id)):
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
                        _, walk_cost, best_cost, best_hops = _format_major_leg(leg, hp_pen, walk_speed)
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
            parts_3 = [f"walk {round(w_best[0])} (~{w_best[0] / walk_speed:.1f}s, {'->'.join(w_best[1])})"
                       if w_best is not None else "walk None"]
            if rjs:
                if r_best is not None:
                    if r_best[1] > 0:
                        hop_note = f", {r_best[1]}RJ"
                    elif r_best[2]:
                        hop_note = ", via RJ stance"
                    else:
                        hop_note = ""
                    parts_3.append(f"RJ {round(r_best[0])} (~{r_best[0] / walk_speed:.1f}s{hop_note}, {'->'.join(r_best[3])})")
                else:
                    parts_3.append("RJ None")
            print(f"    3-item cycle ({a1_id}/{a2_id}/{mh_id}): {', '.join(parts_3)}")
    if rjs:
        print(f"  unresolved pickup stances: walk {report['unresolved_stances']}, --rj {rjs['unresolved_stances_rj']} (model limits, not proof of unavailable items)")
    else:
        print(f"  unresolved pickup stances: {report['unresolved_stances']} (model limits, not proof of unavailable items)")
    sweep_label = 'RL + RG + armor/MH' if is_q2 else 'RL + LG + armor/MH'
    print(f"  {sweep_label} location sweeps (model cost / est. walk s at {walk_speed:g} u/s, not pickup timing or a balance grade):")
    groups = report.get(group_key) or []
    for group in sorted(groups, key=lambda record: record['minimum_visit_cost'] if record['minimum_visit_cost'] is not None else float('inf'))[:6]:
        rj_note = ''
        if group.get('rj_minimum_visit_cost') is not None:
            sav = group.get('rj_visit_savings')
            rj_note = f", RJ visit {group['rj_minimum_visit_cost']}" + (f" (-{sav})" if sav else '')
        print(f"    {group['ids']}: visit {_fmt_walk_cost(group['minimum_visit_cost'], walk_speed)}, cycle {_fmt_walk_cost(group['cycle_cost'], walk_speed)}{rj_note}, common eyes {group['common_world_eye_samples']}/{group['tested_samples']}")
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


def _diff_item_label(after_id, before_id):
    if before_id is not None and before_id != after_id:
        return f"{after_id}(was {before_id})"
    return after_id


def _diff_pair_label(delta):
    src_s = _diff_item_label(delta['from_id'], delta.get('before_from_id', delta['from_id']))
    dst_s = _diff_item_label(delta['to_id'], delta.get('before_to_id', delta['to_id']))
    return f"{src_s} -> {dst_s}"


def _format_unresolved_diff(diff):
    ub = list(diff.get('unresolved_before') or ())
    ua = list(diff.get('unresolved_after') or ())
    if not ub and not ua:
        return None
    matched = diff.get('matched_items') or ()
    has_item_matching = bool(matched or diff.get('added_items') or diff.get('removed_items'))
    if has_item_matching:
        after_to_before = {m['after_id']: m['before_id'] for m in matched}
        before_to_after = {m['before_id']: m['after_id'] for m in matched}
    else:
        shared = set(ub) | set(ua)
        after_to_before = {item_id: item_id for item_id in shared}
        before_to_after = {item_id: item_id for item_id in shared}

    ub_set = set(ub)
    ua_set = set(ua)
    unchanged = []
    newly_unresolved = []
    resolved = []
    removed = []

    for a_id in ua:
        b_id = after_to_before.get(a_id)
        label = _diff_item_label(a_id, b_id)
        if b_id is not None and b_id in ub_set:
            unchanged.append(label)
        else:
            newly_unresolved.append(label)

    for b_id in ub:
        a_id = before_to_after.get(b_id)
        if a_id is not None:
            if a_id not in ua_set:
                resolved.append(_diff_item_label(a_id, b_id))
        else:
            removed.append(b_id)

    if not newly_unresolved and not resolved and not removed:
        return f"unchanged ({', '.join(unchanged)})"
    parts = []
    if newly_unresolved:
        parts.append('newly unresolved ' + ', '.join(newly_unresolved))
    if resolved:
        parts.append('resolved ' + ', '.join(resolved))
    if removed:
        parts.append('removed ' + ', '.join(removed))
    if unchanged:
        parts.append('still unresolved ' + ', '.join(unchanged))
    return '; '.join(parts)


def format_diff_report(diff):
    lines = []
    if diff.get('game') == 'q2':
        lines.append('game: q2')
    lines.append(
        f"item diff: {diff['before_map']} -> {diff['after_map']} "
        f"(matched pairs {diff['matched_pairs']}, +{len(diff['added_pairs'])}/-{len(diff['removed_pairs'])})"
    )
    sd = diff['supply_delta']
    if sd['counts'] or sd['regular_health'] or sd['loose_ammo']:
        lines.append(
            f"  supply delta: counts {sd['counts']}, regular_health {sd['regular_health']:+d}, "
            f"loose_ammo {sd['loose_ammo']}"
        )
    else:
        lines.append('  supply delta: unchanged')
    moved_items = [m for m in diff.get('matched_items', ()) if m['distance'] > 1e-6]
    added_items = diff.get('added_items', ())
    removed_items = diff.get('removed_items', ())
    if moved_items or added_items or removed_items:
        parts = []
        if moved_items:
            parts.append('moved ' + ', '.join(
                f"{_diff_item_label(m['after_id'], m['before_id'])} {m['distance']}u"
                for m in moved_items[:6]
            ))
        if added_items:
            parts.append('added ' + ', '.join(it['id'] for it in added_items[:6]))
        if removed_items:
            parts.append('removed ' + ', '.join(it['id'] for it in removed_items[:6]))
        lines.append('  item changes: ' + '; '.join(parts))
    status_changed = [
        d for d in diff['pair_deltas']
        if (d['before_cost'] is None) != (d['after_cost'] is None)
    ]
    status_changed.sort(key=lambda d: (d['from_id'], d['to_id']))
    moved = [d for d in diff['pair_deltas'] if d['delta_cost'] is not None and abs(d['delta_cost']) >= 1.0]
    moved.sort(key=lambda d: (-abs(d['delta_cost']), d['from_id'], d['to_id']))
    if status_changed:
        lines.append('  route availability changes:')
        for d in status_changed[:8]:
            tag = 'lost' if d['after_cost'] is None else 'gained'
            lines.append(f"    {_diff_pair_label(d)}: {d['before_cost']} -> {d['after_cost']} [{tag}]")
    if moved:
        lines.append('  largest route shifts:')
        for d in moved[:8]:
            sign = '+' if d['delta_cost'] > 0 else ''
            s_sign = '+' if d['delta_walk_s'] > 0 else ''
            lines.append(
                f"    {_diff_pair_label(d)}: {d['before_cost']} -> {d['after_cost']} "
                f"({sign}{d['delta_cost']}u, {s_sign}{d['delta_walk_s']}s)"
            )
    if not status_changed and not moved:
        lines.append('  route shifts: unchanged across matched pairs')
    unresolved_line = _format_unresolved_diff(diff)
    if unresolved_line is not None:
        lines.append(f"  unresolved stances: {unresolved_line}")
    return '\n'.join(lines)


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
                     for name in ('itemprofile.py', 'vprofile.py', 'games.py', 'trace.py')}
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('maps', type=Path, nargs='*')
    parser.add_argument('--diff', type=Path, nargs='+', metavar='BSP',
                        help='compare two builds: --diff b1.bsp b2.bsp (or pass b1.bsp --diff b2.bsp)')
    parser.add_argument('--inventory-only', action='store_true', help='skip movement and visibility modeling')
    parser.add_argument('--json', type=Path, help='write a schema-versioned report')
    parser.add_argument('--png', type=Path, help='write location/matrix figure to file path (single map or diff)')
    parser.add_argument('--png-dir', type=Path, help='write per-map location/matrix figures')
    parser.add_argument('--paths', action='store_true', help='include route coordinates in JSON')
    parser.add_argument('--move', type=parse_move, action='append', default=[], help='hypothetical pickup move; never edits a BSP')
    parser.add_argument('--rj', action='store_true', help='augment movement graph with ceiling-checked rocket jumps and report shortcut deltas')
    parser.add_argument('--rj-max-z', type=float, default=None, help='maximum vertical RJ climb in units (default: per-game; QW 240, Q2 ~244.5)')
    parser.add_argument('--rj-max-horiz', type=float, default=None, help='maximum horizontal RJ reach in units (default: 192)')
    parser.add_argument('--rj-time-cost', type=float, default=None, help='extra RJ setup/recovery time penalty in seconds (default: 0.25)')
    parser.add_argument('--rj-health-cost', type=float, default=None, help='self-damage HP per RJ (default: per-game; QW 40, Q2 ~48.7; set 0 for CA)')
    parser.add_argument('--rj-health-weight', type=float, default=None, help='walk-equivalent distance units per HP spent (default: 4.0)')
    arguments = parser.parse_args(argv)
    if arguments.png and arguments.png_dir:
        parser.error('--png and --png-dir are mutually exclusive')
    if (arguments.png or arguments.png_dir) and arguments.inventory_only:
        parser.error('--png and --png-dir require movement modeling')
    if arguments.rj and arguments.inventory_only:
        parser.error('--rj requires movement modeling')
    if ((arguments.rj_max_z is not None and arguments.rj_max_z <= JUMP)
            or (arguments.rj_max_horiz is not None and arguments.rj_max_horiz <= 0)
            or (arguments.rj_time_cost is not None and arguments.rj_time_cost < 0)
            or (arguments.rj_health_cost is not None and arguments.rj_health_cost < 0)
            or (arguments.rj_health_weight is not None and arguments.rj_health_weight < 0)):
        parser.error('invalid --rj parameters')

    def _quantity_basis(reps):
        game_names = {r.get('game', 'qw') for r in reps}
        if game_names == {'q2'}:
            return 'standard Q2 g_items.c; no mod overrides or respawn-rate simulation'
        if game_names == {'qw'}:
            return 'standard QW items.qc; no mod overrides or respawn-rate simulation'
        return 'per-map (see maps[*].game); no mod overrides or respawn-rate simulation'

    if arguments.diff is not None:
        if len(arguments.diff) == 2 and not arguments.maps:
            p1, p2 = arguments.diff
        elif len(arguments.diff) == 1 and len(arguments.maps) == 1:
            p1, p2 = arguments.maps[0], arguments.diff[0]
        else:
            parser.error('--diff requires exactly two BSP paths (e.g. --diff b1.bsp b2.bsp or b1.bsp --diff b2.bsp)')
        if arguments.move:
            parser.error('--move cannot be combined with --diff')
        try:
            prep1 = prepare(
                p1, arguments.inventory_only,
                rj=arguments.rj, rj_max_z=arguments.rj_max_z,
                rj_max_horiz=arguments.rj_max_horiz,
                rj_time_cost=arguments.rj_time_cost,
                rj_health_cost=arguments.rj_health_cost,
                rj_health_weight=arguments.rj_health_weight,
            )
            prep2 = prepare(
                p2, arguments.inventory_only,
                rj=arguments.rj, rj_max_z=arguments.rj_max_z,
                rj_max_horiz=arguments.rj_max_horiz,
                rj_time_cost=arguments.rj_time_cost,
                rj_health_cost=arguments.rj_health_cost,
                rj_health_weight=arguments.rj_health_weight,
            )
            rep1 = analyze(prep1, include_paths=arguments.paths)
            rep2 = analyze(prep2, include_paths=arguments.paths)
            diff = compare(rep1, rep2)
        except (OSError, ValueError, AssertionError) as error:
            parser.error(str(error))
        print(format_diff_report(diff))
        if arguments.png:
            arguments.png.parent.mkdir(parents=True, exist_ok=True)
            draw_diff(rep1, rep2, diff, prep1, prep2, arguments.png)
        elif arguments.png_dir:
            arguments.png_dir.mkdir(parents=True, exist_ok=True)
            draw_diff(rep1, rep2, diff, prep1, prep2, arguments.png_dir / f"{rep1['map']}_vs_{rep2['map']}.items.diff.png")
        if arguments.json:
            if any(hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() != digest
                   for name, digest in source_hashes.items()):
                parser.error('tool source changed during analysis; rerun with a stable checkout')
            arguments.json.parent.mkdir(parents=True, exist_ok=True)
            output = dict(schema_version=1, game=diff['game'], quantity_basis=_quantity_basis([rep1, rep2]),
                          tool_sha256=source_hashes, before=rep1, after=rep2, diff=diff)
            arguments.json.write_text(json.dumps(output, indent=2) + '\n')
        return

    if not arguments.maps:
        parser.error('provide at least one BSP path or use --diff b1.bsp b2.bsp')
    if arguments.move and (len(arguments.maps) != 1 or arguments.inventory_only):
        parser.error('--move requires one map and movement modeling')
    if arguments.png and len(arguments.maps) != 1:
        parser.error('--png requires a single map; use --png-dir for multiple maps')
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
        arguments.json.parent.mkdir(parents=True, exist_ok=True)
        output = dict(schema_version=1, quantity_basis=_quantity_basis(reports),
                      tool_sha256=source_hashes, maps=reports)
        arguments.json.write_text(json.dumps(output, indent=2) + '\n')


if __name__ == '__main__':
    main()
