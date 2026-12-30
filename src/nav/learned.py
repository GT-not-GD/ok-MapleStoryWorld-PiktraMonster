"""学到的地图 — 精简拓扑模型（平台带 + 绳索 + 连通边）。

设计目标（玩家 2026-12-30）：勘探产出的"精简版"地图，运行时不用思考就能
回答三个问题：
  1. 我在哪？  → find_band(foot_y) 平台带 + 锚点（墙/绳）定 x
  2. 哪里有绳？→ ropes 表（世界坐标）
  3. 这块平台怎么上那块？→ plan_route() BFS 图搜索 → 动作序列

世界坐标系：勘探起点镜头左上角 = (0,0)，向右向下为正。
foot y = 玩家包围盒底边（踩的平台面）。
所有纯函数，可沙箱单测。
"""
import json
import os
import time

import numpy as np

BAND_TOL = 45        # 平台带 y 聚类容差 px
ROPE_X_TOL = 45      # 绳 x 聚类容差
ROPE_Y_TOL = 160     # 绳端点 ↔ 平台带吸附距离
JUMP_MAX_DY = 270    # 二段跳可达高度上限（world y 差，下→上）
FALL_MIN_DY = 60     # 判定"掉落换层"的最小 y 差
CHAIN_FALL_DY = 40   # 链式边阈值（标记粗定位 y 误差 ±50px，比 FALL_MIN_DY 宽松）
GROUND_MIN = 5       # 一段连续地面点最少帧数（才算稳定站立）
EDGE_DEDUPE_PX = 120  # 边去重的 x 粒度

# 边通行成本（寻路用；越小越优先）
EDGE_COST = {'fall': 1.0, 'rope': 2.0, 'rope_down': 2.0, 'jump': 2.5}
EDGE_COST_UNVERIFIED = 4.0


def new_map(name, alias):
    return {
        'map': name,
        'alias': alias,
        'built': time.strftime('%Y-%m-%d %H:%M:%S'),
        'platforms': [],   # {'id','y','x0','x1','samples'}
        'ropes': [],       # {'id','x','y_top','y_bot','bottom_plat','top_plat','grab_fail'}
        'edges': [],       # {'from','to','type','x','dir','rope','verified'}
    }


# ---------- 聚类 ----------

def cluster_1d(values, tol):
    """一维链式聚类（排序后相邻 gap ≤ tol 合并）。返回 [成员索引列表]，按均值升序。"""
    idx = sorted(range(len(values)), key=lambda i: values[i])
    out, cur = [], [idx[0]]
    for i in idx[1:]:
        if values[i] - values[cur[-1]] <= tol:
            cur.append(i)
        else:
            out.append(cur)
            cur = [i]
    out.append(cur)
    return out


def _median(v):
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def _percentile(v, p):
    s = sorted(v)
    k = max(0, min(len(s) - 1, int(round((len(s) - 1) * p))))
    return s[k]


# ---------- 建图 ----------

def build_map(track, rope_obs, name='unknown', alias='unknown'):
    """轨迹 + 绳观测 → 精简地图。

    track: [{'t','wx','wy','state'}] state ∈ ground/air/rope（wy = foot 世界 y）
    rope_obs: [{'wx','y_top','y_bot'}]
    """
    m = new_map(name, alias)
    grounds = [p for p in track if p['state'] == 'ground']
    if len(grounds) < GROUND_MIN:
        return m

    # 1. 平台带：脚底 y 聚类（同时记屏幕脚底 y —— 相机竖直落位稳定，
    #    运行时用 y_screen 识别所在平台带，与手动档案 xiaodao.py 同原理）
    clusters = cluster_1d([p['wy'] for p in grounds], BAND_TOL)
    for n, cl in enumerate(clusters):
        pts = [grounds[i] for i in cl]
        xs = [p['wx'] for p in pts]
        m['platforms'].append({
            'id': 'P%d' % (n + 1),
            'y': round(_median([p['wy'] for p in pts]), 1),
            'y_screen': round(_median([p.get('fy', 0) for p in pts]), 1),
            'x0': round(_percentile(xs, 0.02), 1),
            'x1': round(_percentile(xs, 0.98), 1),
            'samples': len(pts),
        })

    def band_by_y(y, tol=BAND_TOL + 25):
        best, bd = None, 1e9
        for p in m['platforms']:
            d = abs(p['y'] - y)
            if d < bd:
                best, bd = p, d
        return best if bd <= tol else None

    # 2. 绳：x 聚类 + 端点合并
    if rope_obs:
        rc = cluster_1d([r['wx'] for r in rope_obs], ROPE_X_TOL)
        for n, cl in enumerate(rc):
            pts = [rope_obs[i] for i in cl]
            y_top = min(p['y_top'] for p in pts)
            y_bot = max(p['y_bot'] for p in pts)
            rope = {
                'id': 'R%d' % (n + 1),
                'x': round(_median([p['wx'] for p in pts]), 1),
                'y_top': round(y_top, 1),
                'y_bot': round(y_bot, 1),
                'bottom_plat': None,
                'top_plat': None,
                'grab_fail': False,
            }
            bp = band_by_y(y_bot, ROPE_Y_TOL)
            tp = band_by_y(y_top + 60, ROPE_Y_TOL + 60)   # 绳顶略高于上层平台脚底
            if bp is not None and tp is not None and bp['id'] != tp['id']:
                rope['bottom_plat'] = bp['id']
                rope['top_plat'] = tp['id']
            m['ropes'].append(rope)

    # 3. 边：从轨迹状态转移提取（fall = 地面→空中→更低地面）
    edges = []
    runs = []   # 连续 ground 段 [(start_i, end_i)]
    prev_state = None
    for i, p in enumerate(track):
        if p['state'] == 'ground' and prev_state != 'ground':
            start = i
        if p['state'] != 'ground' and prev_state == 'ground':
            if i - start >= GROUND_MIN:
                runs.append((start, i - 1))
        prev_state = p['state']
    if prev_state == 'ground' and len(track) - start >= GROUND_MIN:
        runs.append((start, len(track) - 1))

    seen = set()

    def add_edge(frm, to, typ, x=0.0, direction=0, rope=None, verified=True):
        key = (frm, to, typ, int(round(x / EDGE_DEDUPE_PX)))
        if key in seen or frm is None or to is None or frm == to:
            return
        seen.add(key)
        edges.append({'from': frm, 'to': to, 'type': typ, 'x': round(float(x), 1),
                      'dir': int(direction), 'rope': rope, 'verified': bool(verified)})

    for a, b in zip(runs, runs[1:]):
        run_a = [track[i] for i in range(a[0], a[1] + 1)]
        run_b = [track[i] for i in range(b[0], b[1] + 1)]
        ba = band_by_y(_median([p['wy'] for p in run_a]))
        bb = band_by_y(_median([p['wy'] for p in run_b]))
        if ba is None or bb is None:
            continue
        dy = bb['y'] - ba['y']
        mid = track[(a[1] + b[0]) // 2] if b[0] > a[1] + 1 else None
        if dy >= FALL_MIN_DY:
            # 掉落边：x = A 段最后位置；方向 = A 段末尾的水平运动
            tail = run_a[-4:] if len(run_a) >= 4 else run_a
            d = tail[-1]['wx'] - tail[0]['wx']
            direction = 1 if d > 5 else (-1 if d < -5 else 0)
            add_edge(ba['id'], bb['id'], 'fall', x=run_a[-1]['wx'], direction=direction)
        elif abs(dy) <= BAND_TOL and mid is not None and mid['state'] == 'rope':
            # 同带间的 rope 段视为噪声，忽略
            pass

    # 4. 绳边（绳吸附到平台对）
    for rope in m['ropes']:
        if rope['bottom_plat'] and rope['top_plat']:
            add_edge(rope['bottom_plat'], rope['top_plat'], 'rope',
                     x=rope['x'], rope=rope['id'])
            # 下溜默认未验证（勘探里成功滑过会补 verified=True）
            add_edge(rope['top_plat'], rope['bottom_plat'], 'rope_down',
                     x=rope['x'], rope=rope['id'], verified=False)

    # 5. 跳跃候选边（下→上，dy ≤ JUMP_MAX_DY 且 x 重叠 ≥ 120px）
    for lo in m['platforms']:
        for hi in m['platforms']:
            dy = lo['y'] - hi['y']
            if not (0 < dy <= JUMP_MAX_DY):
                continue
            ov0, ov1 = max(lo['x0'], hi['x0']), min(lo['x1'], hi['x1'])
            if ov1 - ov0 >= 120:
                has_rope = any(r['bottom_plat'] == lo['id'] and r['top_plat'] == hi['id']
                               and not r['grab_fail'] for r in m['ropes'])
                if not has_rope:
                    add_edge(lo['id'], hi['id'], 'jump',
                             x=(ov0 + ov1) / 2, verified=False)

    # 3.5 链式转移边：按时间顺序相邻两次落地分属不同带（中途全为 air/rope）
    #     → 下行掉落边。真实数据教训：快速下降时每层只踩 1-3 帧，原来的
    #     GROUND_MIN=5 连续段规则漏掉全部下落边 → 图不连通。
    last_band = None
    tail_pts = []
    for p in grounds:
        b = band_by_y(p['wy'])
        if b is None:
            continue
        tail_pts.append((p['wx'], b['id']))
        if len(tail_pts) > 6:
            tail_pts.pop(0)
        if last_band is not None and b['id'] != last_band['id']:
            dy = b['y'] - last_band['y']
            if dy > CHAIN_FALL_DY:
                # 方向 = 该带末尾几个点的水平运动趋势
                d = 0
                seq = [wx for wx, bid in tail_pts if bid == last_band['id']]
                if len(seq) >= 2:
                    d = 1 if seq[-1] - seq[0] > 5 else (-1 if seq[-1] - seq[0] < -5 else 0)
                add_edge(last_band['id'], b['id'], 'fall', x=last_pt['wx'],
                         direction=d,
                         verified=min(last_band['samples'], b['samples']) >= 4)
            elif dy < -CHAIN_FALL_DY:
                # 上行带变化：多半是绳/跳完成，仅标记（绳边已单独建）
                pass
        last_band = b
        last_pt = p

    m['edges'] = edges
    # 6. 小地图标记 → 世界坐标 仿射标定（外观无关绝对定位的钥匙）
    mm, mm_why = fit_mm(track)
    if mm:
        m['mm'] = mm
    else:
        m['mm_fail'] = mm_why
    return m


def fit_mm(track, min_pts=30, max_err=80):
    """轨迹里的 (mm_x, mm_y) ↔ (world_x, foot world_y) 线性拟合。
    返回 ({'a','b','c','d','n','err'}, 失败原因|None)。"""
    pts = [p for p in track if p.get('mx') is not None and p.get('my') is not None]
    if len(pts) < min_pts:
        return None, f'too_few_points({len(pts)}<{min_pts})'
    mx = np.array([p['mx'] for p in pts], float)
    my = np.array([p['my'] for p in pts], float)
    wx = np.array([p['wx'] for p in pts], float)
    wy = np.array([p['wy'] for p in pts], float)
    if mx.std() < 30 or my.std() < 20:
        return None, f'no_movement(std x={mx.std():.0f} y={my.std():.0f})'
    Ax = np.vstack([mx, np.ones(len(mx))]).T
    a, b = np.linalg.lstsq(Ax, wx, rcond=None)[0]
    Ay = np.vstack([my, np.ones(len(my))]).T
    c, d = np.linalg.lstsq(Ay, wy, rcond=None)[0]
    ex = float(np.abs(Ax @ [a, b] - wx).mean())
    ey = float(np.abs(Ay @ [c, d] - wy).mean())
    if ex > max_err or ey > max_err:
        return None, f'fit_error(x={ex:.0f} y={ey:.0f})'
    return {'a': float(a), 'b': float(b), 'c': float(c), 'd': float(d),
            'n': len(pts), 'err': [round(ex, 1), round(ey, 1)]}, None


def mm_to_world(m, mx, my):
    """小地图标记坐标 → 世界坐标 (wx, wy_foot)。未标定返回 None。"""
    k = m.get('mm')
    if not k or mx is None or my is None:
        return None
    return (k['a'] * mx + k['b'], k['c'] * my + k['d'])


# ---------- 运行时查询 ----------

def find_band(m, y, tol=70):
    """foot 世界 y → 平台带 id；找不到返回 None。"""
    best, bd = None, 1e9
    for p in m['platforms']:
        d = abs(p['y'] - y)
        if d < bd:
            best, bd = p, d
    return best['id'] if bd <= tol else None


def find_band_screen(m, fy, tol=70):
    """屏幕脚底 y → 平台带 id（运行时定位用）。找不到返回 None。"""
    best, bd = None, 1e9
    for p in m['platforms']:
        d = abs(p.get('y_screen', -9999) - fy)
        if d < bd:
            best, bd = p, d
    return best['id'] if bd <= tol else None


def band(m, pid):
    for p in m['platforms']:
        if p['id'] == pid:
            return p
    return None


def rope_by_id(m, rid):
    for r in m['ropes']:
        if r['id'] == rid:
            return r
    return None


def _edge_cost(e):
    return EDGE_COST.get(e['type'], 3.0) if e.get('verified') else EDGE_COST_UNVERIFIED


def plan_route(m, from_id, to_id):
    """Dijkstra：from 平台 → to 平台，返回动作序列（list of dict）或 None。

    动作：walk_world(x, tol) / walk_off(dir) / climb_rope(rope) /
          rope_down(rope) / jump_up(dir)
    """
    if from_id == to_id:
        return []
    ids = {p['id'] for p in m['platforms']}
    if from_id not in ids or to_id not in ids:
        return None
    # 邻接
    adj = {}
    for e in m['edges']:
        if e['from'] not in ids or e['to'] not in ids:
            continue
        if e['type'] == 'rope_down' and not e.get('verified'):
            continue   # 未验证的下溜边不用于寻路（宁可绕路）
        adj.setdefault(e['from'], []).append(e)
    # Dijkstra
    import heapq
    dist = {from_id: 0.0}
    prev = {}
    heap = [(0.0, from_id)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist.get(u, 1e18):
            continue
        for e in adj.get(u, []):
            v = e['to']
            nd = d + _edge_cost(e)
            if nd < dist.get(v, 1e18):
                dist[v] = nd
                prev[v] = (u, e)
                heapq.heappush(heap, (nd, v))
    if to_id not in dist:
        return None
    # 回溯 → 动作（按边分段收集，段序反转、段内保持正序）
    segs = []
    cur = to_id
    while cur != from_id:
        u, e = prev[cur]
        acts = []
        if e['type'] == 'fall':
            acts.append({'do': 'walk_world', 'x': e['x'], 'tol': 70})
            acts.append({'do': 'walk_off', 'dir': e.get('dir') or 0})
        elif e['type'] == 'rope':
            acts.append({'do': 'walk_world', 'x': e['x'], 'tol': 40})
            acts.append({'do': 'climb_rope', 'rope': e['rope']})
            acts.append({'do': 'dismount'})
        elif e['type'] == 'rope_down':
            acts.append({'do': 'walk_world', 'x': e['x'], 'tol': 45})
            acts.append({'do': 'rope_down', 'rope': e['rope']})
        elif e['type'] == 'jump':
            acts.append({'do': 'walk_world', 'x': e['x'], 'tol': 55})
            acts.append({'do': 'jump_up', 'dir': e.get('dir') or 0})
        segs.append(acts)
        cur = u
    path = [a for seg in reversed(segs) for a in seg]
    return path


# ---------- 持久化 ----------

def learned_dir():
    return os.path.join('maps_learned')


def learned_path(alias):
    safe = ''.join(c for c in str(alias) if c.isalnum() or c in '_-')
    return os.path.join(learned_dir(), f'{safe or "unknown"}.json')


def save(m, path=None):
    os.makedirs(learned_dir(), exist_ok=True)
    path = path or learned_path(m.get('alias') or 'unknown')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(m, f, ensure_ascii=False, indent=1)
    return path


def load(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)
