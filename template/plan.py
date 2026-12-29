"""Top-down plan image from the generator's JSON (qmap-ai-toolkit, generic).
Two panels when the map has an upper level: LOWER (floors below SPLIT) and UPPER (floors at or above
SPLIT, with the lower level ghosted underneath). Floors are coloured by height (legend), spawns are
white dots with facing arrows (team starts: coloured squares), items are marked and named,
teleports / jump pads are arrows, perches are outlined.
Usage: python3 plan.py map.json out.png "title" [SPLIT]     (SPLIT default 120)"""
import json
import math
import os
import sys

if any(a in ('-h', '--help') for a in sys.argv[1:]):
    print((__doc__ or '').strip())
    sys.exit(0)
if len(sys.argv) < 4:
    print('usage: plan.py map.json out.png "title" [SPLIT]', file=sys.stderr)
    sys.exit(2)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import patheffects as pe  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

with open(sys.argv[1]) as _fh:
    d = json.load(_fh)
out, title = sys.argv[2], sys.argv[3]
SPLIT = int(sys.argv[4]) if len(sys.argv) > 4 else 120
C, XMIN, YMIN, NX, NY, BOT, TOP = (d[k] for k in ('C', 'XMIN', 'YMIN', 'NX', 'NY', 'BOT', 'TOP'))
cols = d['cols']


def _load_games():
    """Import `qmap/games.py` if reachable (stdlib-only)."""
    try:
        import games
        return games
    except ImportError:
        pass
    candidates = []
    if os.environ.get('QMAP_CORE'):
        candidates.append(os.environ['QMAP_CORE'])
    if '__file__' in globals() and globals()['__file__']:
        here = os.path.dirname(os.path.abspath(globals()['__file__']))
        candidates.append(os.path.join(here, '..', 'qmap'))
        candidates.append(os.path.join(here, 'qmap'))
    for cand in candidates:
        if os.path.isfile(os.path.join(cand, 'games.py')):
            if cand not in sys.path:
                sys.path.insert(0, cand)
            try:
                import games
                return games
            except ImportError:
                pass
    return None


Q2_POWER_ARMORS = frozenset({'item_power_screen', 'item_power_shield'})
_games = _load_games()
if _games is not None:
    Q2_POWERUPS = (
        frozenset(
            cls for cls, spec in {**_games.Q2.items, **_games.Q2.ctf_items}.items()
            if spec.kind in ('powerup', 'tech')
        ) - Q2_POWER_ARMORS
        | {'item_adrenaline'}
    )
else:
    Q2_POWERUPS = frozenset({
        'item_quad', 'item_invulnerability', 'item_enviro', 'item_breather',
        'item_silencer', 'item_adrenaline',
        'item_tech1', 'item_tech2', 'item_tech3', 'item_tech4',
    })


def _liquid_color(entry, data):
    """Return fill colour for a liquid entry across Q1 (`*lava`/`*slime`) and Q2 (`.wal_json`/leaf)."""
    tex = entry[3] or ''
    lc_map = data.get('liquid_contents') if isinstance(data.get('liquid_contents'), dict) else {}
    raw_c = entry[4] if len(entry) > 4 else lc_map.get(tex)
    if raw_c is not None:
        raw_list = [raw_c] if isinstance(raw_c, (str, int)) else list(raw_c)
        mask = 0
        tokens = set()
        for c in raw_list:
            if isinstance(c, int) and not isinstance(c, bool):
                mask |= c
            else:
                s = str(c).strip().upper()
                if s:
                    tokens.add(s)
        if 'LAVA' in tokens or (mask & (1 << 3)):
            return '#d94f1e'
        if 'SLIME' in tokens or (mask & (1 << 4)):
            return '#58a832'
        return '#2f8fc0'
    tl = tex.lower()
    if data.get('game') == 'q2' or '/' in tl:
        leaf = tl.lstrip('*').rsplit('/', 1)[-1]
        return '#d94f1e' if 'lava' in leaf else '#58a832' if 'slime' in leaf else '#2f8fc0'
    return '#d94f1e' if tl.startswith('*lava') else '#58a832' if tl.startswith('*slime') else '#2f8fc0'


def air(i, j):
    res, z = [], BOT
    for a, b, m in sorted(cols[i][j]):
        if a > z:
            res.append((z, a))
        z = max(z, b)
    if z < TOP:
        res.append((z, TOP))
    return res


low = np.full((NY, NX), np.nan)
up = np.full((NY, NX), np.nan)
for i in range(NX):
    for j in range(NY):
        fl = [a for a, b in air(i, j) if a > BOT and b - a >= 56]
        lo = [f for f in fl if f < SPLIT]
        hi = [f for f in fl if f >= SPLIT]
        if lo:
            low[j, i] = max(lo)
        if hi:
            up[j, i] = min(hi)
heights = sorted({int(v) for v in np.concatenate([low[~np.isnan(low)], up[~np.isnan(up)]])})
pal = plt.get_cmap('viridis')(np.linspace(0.12, 0.95, max(2, len(heights))))
cmap = ListedColormap(pal[:len(heights)])
norm = BoundaryNorm([h - 0.5 for h in heights] + [heights[-1] + 0.5], cmap.N) if len(heights) > 1 else None
idx = {h: k for k, h in enumerate(heights)}
to_idx = np.vectorize(lambda v: np.nan if np.isnan(v) else idx[int(v)])
two = not np.all(np.isnan(up))
W, H = NX * C, NY * C
fig, axes = (plt.subplots(2, 1, figsize=(16, 16 * 2 * H / W + 2)) if (two and W > 1.3 * H) else
             plt.subplots(1, 2 if two else 1, figsize=(10 * (2 if two else 1) * min(1.6, W / H) + 2, 10)))
axes = np.atleast_1d(axes)
fig.patch.set_facecolor('#1d1f21')
ext = [XMIN, XMIN + W, YMIN, YMIN + H]
STY = {'w': ('#ff4d4d', 'D'), 'a': ('#ffe14d', 's'), 'h': ('#5ee36b', 'P'), 'q': ('#c77dff', '*'),
       'k': ('#00e5ff', 'p'), 'm': ('#cfcfcf', '.')}
panels = [(axes[0], low, f'LOWER: floors below {SPLIT}' if two else 'PLAN')] + ([(axes[1], up, f'UPPER: floors at {SPLIT} and above')] if two else [])
for k, (ax, grid, name) in enumerate(panels):
    upper = k == 1
    ax.set_facecolor('#2a2c2e')
    if upper:
        ax.imshow(np.where(np.isnan(low), np.nan, 0), origin='lower', extent=ext, cmap=ListedColormap(['#3a3d40']),
                  interpolation='nearest')
    ax.imshow(to_idx(grid), origin='lower', extent=ext, cmap=cmap, vmin=-0.5, vmax=len(heights) - 0.5,
              interpolation='nearest')
    for entry in d.get('liquids', []):
        r, z0, z1 = entry[:3]
        if (not two) or ((z0 < SPLIT) if not upper else (z1 >= SPLIT)):
            ax.add_patch(plt.Rectangle((r[0], r[1]), r[2] - r[0], r[3] - r[1],
                                       fc=_liquid_color(entry, d), ec='none', alpha=0.8))
    for kind_, t in [('t', t) for t in d.get('teleports', [])] + [('p', t) for t in d.get('pushes', [])]:
        r, z, dx, dy = t[0], t[1], t[2], t[3]
        if (z >= SPLIT) != upper:
            continue
        pc = '#39f' if kind_ == 't' else '#f0f'
        ax.add_patch(plt.Rectangle((r[0], r[1]), r[2] - r[0], r[3] - r[1], fc=pc, ec='white', lw=1, zorder=6))
        ax.annotate('', xy=(dx, dy), xytext=((r[0] + r[2]) / 2, (r[1] + r[3]) / 2), zorder=7,
                    arrowprops=dict(arrowstyle='-|>', color=pc, lw=1.4, ls='--', connectionstyle='arc3,rad=0.25'))
    for tr in d.get('triggers', []):
        if not isinstance(tr, dict) or tr.get('classname') != 'trigger_push' or 'rect' not in tr:
            continue
        r, z0, z1 = tr['rect'], tr.get('z0', 0), tr.get('z1', 0)
        if (not two) or ((z0 < SPLIT) if not upper else (z1 >= SPLIT)):
            ax.add_patch(plt.Rectangle((r[0], r[1]), r[2] - r[0], r[3] - r[1],
                                       fc='#f0f', ec='white', lw=1, alpha=0.65, zorder=6))
            dst = tr.get('dest')
            if isinstance(dst, (list, tuple)) and len(dst) >= 2:
                ax.annotate('', xy=(dst[0], dst[1]), xytext=((r[0] + r[2]) / 2, (r[1] + r[3]) / 2), zorder=7,
                            arrowprops=dict(arrowstyle='-|>', color='#f0f', lw=1.4, ls='--',
                                            connectionstyle='arc3,rad=0.25'))
    for r, z in d.get('perches', []):
        if (z >= SPLIT) == upper:
            ax.add_patch(plt.Rectangle((r[0], r[1]), r[2] - r[0], r[3] - r[1], fc='none', ec='#ff9ad5', lw=1.5, zorder=6))
    for x, y, z, ang, lab in d['spawns']:
        if (z >= SPLIT) != upper:
            continue
        a = math.radians(ang)
        ax.annotate('', xy=(x + 70 * math.cos(a), y + 70 * math.sin(a)), xytext=(x, y),
                    arrowprops=dict(arrowstyle='-|>', color='white', lw=1.5))
        ax.plot(x, y, 'o', ms=7, mfc='white', mec='black', mew=1.1)
    for x, y, z, ang, team in d.get('team_spawns', []):
        if (z >= SPLIT) == upper:
            ax.plot(x, y, 's', ms=7, mfc='#ff5050' if team == 1 else '#5090ff', mec='white', mew=1.0, zorder=5)
    pstart = d.get('player_start')
    if pstart and ((pstart[2] >= SPLIT) == upper or not two):
        px, py, pz, pang = pstart[:4]
        a = math.radians(pang)
        ax.annotate('', xy=(px + 75 * math.cos(a), py + 75 * math.sin(a)), xytext=(px, py),
                    arrowprops=dict(arrowstyle='-|>', color='#2ecc71', lw=1.8), zorder=8)
        ax.plot(px, py, '*', ms=11, mfc='#2ecc71', mec='black', mew=1.0, zorder=9)
    pstart2 = d.get('player_start2')
    if pstart2 and ((pstart2[2] >= SPLIT) == upper or not two):
        px2, py2, pz2, pang2 = pstart2[:4]
        a2 = math.radians(pang2)
        ax.annotate('', xy=(px2 + 75 * math.cos(a2), py2 + 75 * math.sin(a2)), xytext=(px2, py2),
                    arrowprops=dict(arrowstyle='-|>', color='#ffd43b', lw=1.6), zorder=8)
        ax.plot(px2, py2, '*', ms=11, mfc='#ffd43b', mec='black', mew=1.0, zorder=9)
    for x, y, z, ang in d.get('coop_spawns', []):
        if (z >= SPLIT) == upper or not two:
            a = math.radians(ang)
            ax.annotate('', xy=(x + 55 * math.cos(a), y + 55 * math.sin(a)), xytext=(x, y),
                        arrowprops=dict(arrowstyle='-|>', color='#74c0fc', lw=1.2), zorder=7)
            ax.plot(x, y, 'o', ms=6, mfc='#74c0fc', mec='black', mew=0.9, zorder=8)
    for trig in d.get('triggers', []):
        if 'rect' not in trig:
            continue
        r, tz0, tz1 = trig['rect'], trig['z0'], trig['z1']
        if (tz0 >= SPLIT) != upper and two:
            continue
        cls_t = trig.get('classname', '')
        ec = ('#ff2e93' if cls_t == 'trigger_changelevel' else '#c77dff' if cls_t == 'trigger_secret'
              else '#ff6b6b' if cls_t == 'trigger_hurt' else '#ffd43b' if cls_t == 'trigger_setskill' else '#8ce99a')
        ax.add_patch(plt.Rectangle((r[0], r[1]), r[2] - r[0], r[3] - r[1], fc=ec, ec=ec, alpha=0.22, lw=1.2, ls='--', zorder=5))
    for mon in d.get('monsters', []):
        mx, my, mz = mon['x'], mon['y'], mon['z']
        if (mz >= SPLIT) == upper or not two:
            mk = '^' if mon.get('hull', 1) >= 2 else 'v'
            ax.plot(mx, my, mk, ms=8 if mon.get('hull', 1) >= 2 else 6, mfc='#ff7a00', mec='black', mew=0.8, zorder=8)
    labeled = []
    for cls, x, y, z, flags, lab in d['items']:
        if (z >= SPLIT) != upper:
            continue
        kind = ('k' if cls.startswith(('item_key', 'item_sigil'))
                else 'q' if ('artifact' in cls or cls in Q2_POWERUPS)
                else 'w' if cls.startswith('weapon')
                else 'a' if ('armor' in cls or 'flag' in cls or cls in Q2_POWER_ARMORS)
                else 'h' if (cls == 'item_health_mega' or (cls == 'item_health' and flags & 2)) else 'm')
        c, mk = STY[kind]
        ax.plot(x, y, mk, ms=9 if kind != 'm' else 7, mfc=c, mec='black', mew=0.8, zorder=8)
        if kind != 'm' or lab != 'h':
            labeled.append((x, y, c, lab))
    placed_labels = []
    for x, y, c, lab in sorted(labeled, key=lambda it: (-it[1], it[0])):
        used = {s for px, py, s in placed_labels if math.hypot(x - px, y - py) <= 24}
        slot = 0
        while slot in used:
            slot += 1
        placed_labels.append((x, y, slot))
        ax.annotate(lab, xy=(x, y), xytext=(6, 4 - 10 * slot), textcoords='offset points',
                    color=c, fontsize=8, weight='bold', zorder=9,
                    path_effects=[pe.withStroke(linewidth=1.8, foreground='#111')])
    for rt in d.get('race_routes', []):
        rnodes = rt.get('nodes') or []
        for idx_n, pt in enumerate(rnodes):
            rx, ry, rz = pt[0], pt[1], pt[2]
            if (rz >= SPLIT) == upper or not two:
                nlab = 'S' if idx_n == 0 else ('F' if idx_n == len(rnodes) - 1 else f'C{idx_n}')
                fc = '#2ecc71' if idx_n == 0 else ('#ff9f1c' if idx_n == len(rnodes) - 1 else '#00d2ff')
                ax.plot(rx, ry, 'o', ms=10, mfc=fc, mec='black', mew=1.2, zorder=10)
                ax.text(rx, ry, nlab, color='black', fontsize=6.5, ha='center', va='center', weight='bold', zorder=11)
        for idx_n in range(len(rnodes) - 1):
            p0, p1 = rnodes[idx_n], rnodes[idx_n + 1]
            if not two or (p0[2] >= SPLIT) == upper or (p1[2] >= SPLIT) == upper:
                ax.annotate('', xy=(p1[0], p1[1]), xytext=(p0[0], p0[1]), zorder=8,
                            arrowprops=dict(arrowstyle='-|>', color='#ffbe0b', lw=1.6, ls=':', alpha=0.85))
    for lb in d.get('labels', []):
        x, y, t = lb[:3]
        z = lb[3] if len(lb) > 3 else 0
        if (z >= SPLIT) == upper:
            ax.text(x, y, t, color='white', fontsize=9, ha='center', va='center', weight='bold', zorder=10,
                    bbox=dict(fc='#000a', ec='none', pad=1.5))
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_aspect('equal')
    ax.grid(color='#ffffff22', lw=0.5)
    ax.tick_params(colors='#999', labelsize=7)
    ax.set_title(name, color='white', fontsize=11)
cnt = {h: int(np.sum(low == h) + np.sum(up == h)) for h in heights}
main = sorted(h for h in heights if cnt[h] >= 0.03 * sum(cnt.values()))[:10]
legend = [Patch(color=cmap(idx[h]), label=f'floor {h}') for h in main]
is_sp = (d.get('game') != 'q2' and (
         d.get('mode') == 'sp' or d.get('player_start') is not None
         or d.get('player_start2') is not None
         or bool(d.get('monsters')) or bool(d.get('coop_spawns'))))
def _mk(color, marker, label, ms=7):
    return Line2D([], [], marker=marker, ls='None', mfc=color, mec='black', mew=0.8, ms=ms, label=label)


def _zone(color, label):
    return Patch(fc=color + '44', ec=color, ls='--', lw=1.2, label=label)


if is_sp:
    brush_trigs = {t.get('classname', '') for t in d.get('triggers', []) if 'rect' in t}
    legend += [_mk('#2ecc71', '*', 'player start', 9)]
    if d.get('player_start2') is not None:
        legend.append(_mk('#ffd43b', '*', 'hub return', 9))
    legend += [_mk('#74c0fc', 'o', 'co-op start', 6),
               _mk('#ff7a00', '^', 'monster (▲h2 / ▼h1)', 7), _mk('#00e5ff', 'p', 'key / sigil', 8),
               _zone('#ff2e93', 'exit'), _zone('#c77dff', 'secret')]
    if 'trigger_setskill' in brush_trigs:
        legend.append(_zone('#ffd43b', 'skill'))
    if brush_trigs - {'trigger_changelevel', 'trigger_secret', 'trigger_hurt', 'trigger_setskill'}:
        legend.append(_zone('#8ce99a', 'trigger'))
    if 'trigger_hurt' in brush_trigs:
        legend.append(_zone('#ff6b6b', 'hurt'))
    if d.get('teleports'):
        legend.append(Patch(fc='#39f', ec='white', lw=1.0, label='teleport'))
    legend += [_mk('#ff4d4d', 'D', 'weapon', 7), _mk('#ffe14d', 's', 'armour', 7),
               _mk('#5ee36b', 'P', 'Mega', 7), _mk('#c77dff', '*', 'powerup', 9),
               _mk('#cfcfcf', '.', 'ammo / health', 8)]
else:
    legend += [Patch(color='white', label='spawn (arrow = facing)'), Patch(color='#5090ff', label='team start'),
               Patch(color='#ff4d4d', label='weapon'), Patch(color='#ffe14d', label='armour / flag'),
               Patch(color='#5ee36b', label='Mega'), Patch(color='#c77dff', label='powerup'),
               Patch(color='#cfcfcf', label='ammo / health'), Patch(color='#ff9ad5', label='perch (hook)')]
fig.legend(handles=legend, loc='lower center', ncol=min(8, len(legend)), fontsize=8, facecolor='#2a2c2e',
           labelcolor='white', edgecolor='#555')
fig.suptitle(title, color='white', fontsize=14)
plt.tight_layout(rect=(0, 0.08 if is_sp else 0.06, 1, 0.96))
plt.savefig(out, facecolor=fig.get_facecolor(), dpi=90)
