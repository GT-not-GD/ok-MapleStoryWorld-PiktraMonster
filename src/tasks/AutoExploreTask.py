"""自动建图任务 — 全自主勘探：自己移动、自己爬绳、自己拼接全图、自己学出精简地图。

流程（玩家 2026-12-30 需求："全自动，自己校准，自己学爬绳索，画出属于你的地图"）：
  1. 自检按键 → 缺键自动跑「按键校准」（继承 KeybindCalibrationTask）
  2. OCR 小地图 → 地图别名（学到的地图以别名存档 maps_learned/<别名>.json）
  3. 勘探循环（相机世界追踪 + 轨迹记录）：
       sweep    左右扫本平台（撞墙/掉落即停；掉落→落到下层自动开扫）
       probe    屏内绳 → 对齐 → 跳+上抓绳 → 爬顶 → 跳+方向下车 → 新平台
       probe    跳跃候选（dy ≤ 270 且 x 重叠）→ 二段跳验证
     3 轮无新发现或超时 → 收工
  4. build_map（nav/learned.py）→ 平台带 + 绳 + 连通边（掉落/爬绳/跳跃）
  5. 产物：maps_learned/<别名>.json + maps_out/<ts>/atlas.png（+atlas_debug.png 标注
     平台框/绳/轨迹）+ path.csv（原始轨迹）
跑完把 atlas.png / atlas_debug.png / <别名>.json 发回对话即可。
"""
import os
import time

import cv2
import numpy as np

from ok import TaskDisabledException

from src.tasks.KeybindCalibrationTask import KeybindCalibrationTask
from src.nav import learned
from src.nav.moves import MovesMixin
from src.maps import match_map

# 小地图名 OCR 区域（与手动档案同源）
from src.maps.xiaodao import MINIMAP_NAME_HEIGHT, MINIMAP_NAME_ROI

from src.tasks.MapSurveyTask import UI_MASKS

CANVAS_OX, CANVAS_OY = 1600, 900       # 世界→画布偏移（勘探可能先向左/上走）
CANVAS_PAD = 40
PASTE_EVERY = 2                         # 每 2 帧贴一次画布
MAP_CHECK_EVERY = 6.0                   # 换图检测间隔
JUMP_MAX_DY = learned.JUMP_MAX_DY
NEW_Y_FLOOR = 40                        # 上下车后 y 变化小于此 = 同平台


class AutoExploreTask(KeybindCalibrationTask, MovesMixin):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = '自动建图'
        self.description = ('全自主勘探：自己走/跳/爬绳，拼出全图并学习平台/绳索/路线'
                            '（maps_learned/*.json）。建议从任意平台站定后启动')
        self.default_config.update({
            '最长勘探秒': 480,
            '地图别名': '',   # 小地图名 OCR 失败时手动指定（决定存档名）
        })
        self.info_set('状态', '待机')

    # ---------- 主入口 ----------

    def run(self):
        try:
            self._explore()
        except TaskDisabledException:
            raise
        except Exception as e:
            self.log_error('自动建图异常中止', e)
            self.info_set('状态', f'异常中止: {e}')
            for _ in range(3):
                self.send_key('esc')
                self.sleep(0.3)

    def _explore(self):
        self.ensure_in_front()
        # 帧预检
        frame_ok = False
        for _ in range(10):
            if self.next_frame() is not None:
                frame_ok = True
                break
            self.sleep(0.5)
        if not frame_ok:
            self.info_set('状态', '失败：游戏无画面 — 不要最小化游戏（可遮挡）')
            self.log_error('capture produced no frame', Exception('no frame'))
            return

        # 1. 自己校准：缺键 → 自动跑校准流程
        missing = self.keys_missing()
        if missing:
            self.info_set('状态', f'缺键 {missing} → 自动校准')
            self.log_info(f'自动建图：缺 {missing}，先跑按键校准')
            self._run_impl()   # 继承自按键校准任务
            missing = self.keys_missing()
            if missing:
                self.info_set('状态', f'校准后仍缺 {missing} — 中止')
                return

        # 2. 地图别名
        alias = self._map_alias()
        self.info_set('地图', alias)

        # 3. 勘探状态
        self.cam_init()
        self.track_init()
        self._canvas = None
        self._bands = []            # live: {'y','x0','x1','swept','obj_id'}
        self._rope_tried = set()    # int(wx // 60)
        self._jump_tried = set()    # id(lo_band) -> id(hi_band)
        self._edges_verified = []   # 勘探中亲眼验证的边（掉落/跳跃/下溜）
        self._cur_band = None
        self._out_dir = os.path.join('maps_out', time.strftime('%Y%m%d_%H%M%S'))
        os.makedirs(self._out_dir, exist_ok=True)
        # 小地图取证帧（mm 标定失败时发我诊断）
        self.next_frame()
        if self.frame is not None:
            cv2.imwrite(os.path.join(self._out_dir, 'mm_debug.png'), self.frame[:260, :440])

        self.info_set('状态', '落地检测…')
        box = self.wait_landed(timeout=8.0)
        if box is None:
            # 兜底：外观无关级联（模板 → 名牌 → 小地图标记），不再信旧模板分数
            self.next_frame()
            box = self.player_any()
        if box is None:
            self.screenshot('cal_miss_player')
            self.info_set('状态', '失败：模板/名牌/小地图都定位不到玩家 — 走到空地站好，截图发我')
            return
        self._live_band(self.foot_of(box), self._cam[0] + int(box.center()[0]))

        budget = float(self.config['最长勘探秒'])
        t0 = time.time()
        last_map_check = time.time()
        start_alias = alias
        quiet_cycles = 0
        last_stats = (0, 0)
        cycle = 0
        while time.time() - t0 < budget:
            cycle += 1
            self.info_set('状态', f'勘探第 {cycle} 轮')
            new = 0
            new += self._sweep()
            new += self._probe_ropes()
            new += self._probe_jumps()
            stats = (len(self._bands), len({int(r['wx'] // 60) for r in self._rope_obs}))
            quiet_cycles = quiet_cycles + 1 if stats == last_stats else 0
            last_stats = stats
            self.info_set('平台', str(stats[0]))
            self.info_set('绳', str(stats[1]))
            if quiet_cycles >= 3:
                self.info_set('状态', '3 轮无新发现 — 收工')
                break
            # 换图检测
            if time.time() - last_map_check >= MAP_CHECK_EVERY:
                last_map_check = time.time()
                a = self._map_alias()
                if a != start_alias and a != 'unknown':
                    self.info_set('状态', f'换图了（{a}）— 保存当前成果')
                    break
            self.sleep(0.1)

        # 4. 学习 + 产出
        self.info_set('状态', '学习建图中…')
        self._finish(alias)

    # ---------- 地图名 ----------

    def _map_alias(self):
        manual = str(self.config.get('地图别名', '') or '').strip()
        if manual:
            return manual
        try:
            boxes = self.ocr(*MINIMAP_NAME_ROI, target_height=MINIMAP_NAME_HEIGHT)
            text = ' '.join(getattr(b, 'name', '') or '' for b in boxes or []).strip()
        except Exception as e:
            self.log_error('map alias ocr', e)
            return 'unknown'
        if not text:
            # 小 ROI 空（这张图的地图名不在该 ROI）→ 全屏 OCR 找已知地图名
            # 实证：2026-12-30 全屏 OCR 抓到「哼歌羊肠小道」0.98
            try:
                boxes = self.ocr(0.0, 0.0, 1.0, 1.0)
            except Exception as e:
                self.log_error('map alias full ocr', e)
                return 'unknown'
            for b in boxes or []:
                t = str(getattr(b, 'name', '') or '').strip()
                if not t:
                    continue
                mod2 = match_map(t)
                if mod2 is not None:
                    self.log_info(f'地图名(全屏): {t} → {mod2.MAP_ALIASES[0]}')
                    return mod2.MAP_ALIASES[0]
            return 'unknown'
        mod = match_map(text)
        if mod is not None:
            return mod.MAP_ALIASES[0]
        return text[:12]

    # ---------- 实时平台带 ----------

    def _live_band(self, foot_y, wx):
        """增量聚类：落地 y 归入已有带或新建带。返回带 dict。"""
        for b in self._bands:
            if abs(b['y'] - foot_y) <= learned.BAND_TOL:
                b['x0'] = min(b['x0'], wx)
                b['x1'] = max(b['x1'], wx)
                return b
        b = {'y': foot_y, 'x0': wx, 'x1': wx, 'swept': False, 'obj': object()}
        self._bands.append(b)
        self.log_info(f'发现平台 y={foot_y:.0f} @x={wx:.0f}')
        return b

    def _current_foot(self):
        frame, box = self._frame()
        if box is None:
            return None, None
        return self.foot_of(box), self._cam[0] + int(box.center()[0])

    # ---------- 探针 ----------

    def _sweep(self):
        """左右扫当前平台。掉落 → 落地新带（计入发现）。返回新发现数。"""
        new = 0
        if self._cur_band is None:
            foot, wx = self._current_foot()
            if foot is None:
                return 0
            self._cur_band = self._live_band(foot, wx)
        cur = self._cur_band
        for sign in (1, -1):
            fell = self._walk_edge(sign)
            if fell is None:
                continue          # 撞墙停（正常）
            box = self.wait_landed()
            if box is None:
                self.info_set('状态', '掉落后找不到玩家 — 重新定位')
                continue
            foot, wx = self.foot_of(box), self._cam[0] + int(box.center()[0])
            nb = self._live_band(foot, wx)
            if nb is not cur:
                new += 1
            self._cur_band = nb
            cur = nb
        cur['swept'] = True
        return new

    def _walk_edge(self, sign):
        """朝 sign 方向走到墙/掉落。返回 None=撞墙停；box 落点前最后玩家=掉落。"""
        start_foot = None
        ctx = self.walk_feedback(
            sign,
            lambda c: self._stalled(c['px'], n=9, eps=4.0)
            or (len(c['foot']) > 4 and c['foot'][-1] - c['foot'][0] > 60),
            timeout=7.0)
        if not ctx['foot']:
            return None
        if ctx['foot'][-1] - ctx['foot'][0] > 60:
            return ctx   # 掉落中
        return None      # 撞墙/扫完

    def _probe_ropes(self):
        """屏内可见绳逐个尝试：对齐→抓→爬顶→下车。返回新发现数。"""
        new = 0
        try:
            boxes = self.find_feature('rope', horizontal_variance=1.0,
                                      vertical_variance=1.0)
        except Exception:
            boxes = None
        if not boxes:
            return 0
        for rbox in boxes:
            self.track_rope(rbox)
            obs = self._rope_obs[-1]
            bucket = int(obs['wx'] // 60)
            if bucket in self._rope_tried or rbox.height < 50:
                continue
            self._rope_tried.add(bucket)
            self.info_set('状态', f'探绳 @x={obs["wx"]:.0f}')
            # 对齐（绳锚定 cam → 世界目标）
            ctx = self.walk_world(obs['wx'], tol=35, timeout=5.0)
            if ctx is None or not ctx['wx']:
                continue
            sign = 1 if obs['wx'] > ctx['wx'][-1] else (-1 if obs['wx'] < ctx['wx'][-1] - 12 else 0)
            grabbed = self.grab_rope(sign=sign)
            if not grabbed:
                grabbed = self.grab_rope(sign=sign)   # 重试一次
            if not grabbed:
                self.log_info(f'绳 {obs["wx"]:.0f} 抓取失败（跳+上 没挂上）')
                continue
            climbed = self.climb_to_top()
            if not climbed:
                self.hold_key('下键', 0.8)
                self.wait_landed()
                self.log_info(f'绳 {obs["wx"]:.0f} 爬顶超时，放弃')
                continue
            foot_before = self._cur_band['y'] if self._cur_band else None
            # 下车方向：先右后左（没走过的方向优先由 sweep 继续）
            box = self.dismount(1)
            if box is None:
                box = self.dismount(-1)
            if box is None:
                self.log_info('绳顶下车失败')
                continue
            foot, wx = self.foot_of(box), self._cam[0] + int(box.center()[0])
            nb = self._live_band(foot, wx)
            if nb is not self._cur_band:
                new += 1
            self._cur_band = nb
        return new

    def _probe_jumps(self):
        """二段跳探可达上层平台。返回新发现数。"""
        new = 0
        if self._cur_band is None:
            return 0
        lo = self._cur_band
        for hi in self._bands:
            if hi is lo:
                continue
            dy = lo['y'] - hi['y']
            if not (0 < dy <= JUMP_MAX_DY):
                continue
            ov0, ov1 = max(lo['x0'], hi['x0']), min(lo['x1'], hi['x1'])
            if ov1 - ov0 < 120:
                continue
            key = (id(lo), id(hi))
            if key in self._jump_tried:
                continue
            self._jump_tried.add(key)
            self.info_set('状态', f'探跳 dy={dy:.0f}')
            ctx = self.walk_world((ov0 + ov1) / 2, tol=55, timeout=5.0)
            if ctx is None:
                continue
            k_jump = self._key('跳跃键')
            if not k_jump:
                continue
            self.send_key(k_jump, down_time=0.03)
            self.sleep(0.08)
            self.send_key(k_jump, down_time=0.03)
            box = self.wait_landed(timeout=3.0)
            if box is None:
                continue
            foot, wx = self.foot_of(box), self._cam[0] + int(box.center()[0])
            nb = self._live_band(foot, wx)
            if nb is hi:
                new += 1
                self._edges_verified.append({
                    'from': 'lo', 'to': 'hi', 'type': 'jump',
                    'x': (ov0 + ov1) / 2, 'dir': 0, 'rope': None, 'verified': True})
                self._cur_band = nb
            elif nb is not lo:
                self._cur_band = nb   # 跳到别的带也算进展
        return new

    # ---------- 画布（增量拼接） ----------

    def _ensure_canvas(self, wx, wy):
        need_x = int(wx + CANVAS_OX + 1920 + CANVAS_PAD)
        need_y = int(wy + CANVAS_OY + 1080 + CANVAS_PAD)
        if self._canvas is None:
            self._canvas = np.zeros((need_y, need_x, 3), np.uint8)
            return
        h, w = self._canvas.shape[:2]
        nh, nw = h, w
        if need_x > w:
            nw = max(need_x, w * 2)
        if need_y > h:
            nh = max(need_y, h * 2)
        if (nh, nw) != (h, w):
            big = np.zeros((nh, nw, 3), np.uint8)
            big[:h, :w] = self._canvas
            self._canvas = big

    def _paste(self, frame):
        if frame is None:
            return
        cam_x, cam_y = self._cam
        self._ensure_canvas(cam_x, cam_y)
        x0 = int(cam_x + CANVAS_OX)
        y0 = int(cam_y + CANVAS_OY)
        h, w = frame.shape[:2]
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        region = frame[:, :, :3]
        mask = np.ones((h, w), bool)
        for fx1, fy1, fx2, fy2 in UI_MASKS:
            mask[int(fy1 * h):int(fy2 * h), int(fx1 * w):int(fx2 * w)] = False
        ys, xs = np.where(mask)
        ch, cw = self._canvas.shape[:2]
        ok = (y0 + ys >= 0) & (y0 + ys < ch) & (x0 + xs >= 0) & (x0 + xs < cw)
        self._canvas[y0 + ys[ok], x0 + xs[ok]] = region[ys[ok], xs[ok]]

    # ---------- 收工产出 ----------

    def _finish(self, alias):
        m = learned.build_map(self._track, self._rope_obs, name=alias, alias=alias)
        # 定位来源诊断：标记兜底占比过高 = 模板全失配（外观变了）
        n = max(1, len(self._track))
        mm_share = sum(1 for p in self._track if p.get('src') == 'player_mm') / n
        if mm_share > 0.5:
            self.log_info(f'定位诊断: {mm_share:.0%} 的点来自小地图标记（模板全失配）'
                          '—— 外观已变化，建议发一张全屏截图重建模板', notify=True)
        if m.get('mm_fail'):
            self.log_info(f'mm 标定失败: {m["mm_fail"]}（maps_out 里 mm_debug.png 发我）')
        # 合并勘探中验证的边（掉落边已由轨迹提取；这里补跳跃/爬绳实证）
        by_key = {(e['from'], e['to'], e['type'], int(e['x'] // 120)): e for e in m['edges']}
        for e in self._edges_verified:
            k = (e['from'], e['to'], e['type'], int(e['x'] // 120))
            if k in by_key:
                by_key[k]['verified'] = True
            else:
                m['edges'].append(e)
        n_r = sum(1 for r in m['ropes'] if r['bottom_plat'] and r['top_plat'])
        jp = learned.save(m, os.path.join('maps_learned', f'{alias}.json'))
        # 画布收尾
        atlas = None
        if self._canvas is not None:
            mask = self._canvas.any(axis=2)
            ys, xs = np.where(mask)
            if len(xs):
                atlas = self._canvas[max(0, ys.min() - CANVAS_PAD):ys.max() + CANVAS_PAD,
                                     max(0, xs.min() - CANVAS_PAD):xs.max() + CANVAS_PAD]
                cv2.imwrite(os.path.join(self._out_dir, 'atlas.png'), atlas)
        # 原始轨迹
        csv = os.path.join(self._out_dir, 'path.csv')
        with open(csv, 'w') as f:
            f.write('t,wx,wy,state\n')
            for p in self._track:
                f.write(f"{p['t']},{p['wx']},{p['wy']},{p['state']}\n")
        self.info_set('状态', (f'完成：{len(m["platforms"])}平台 {len(m["ropes"])}绳 '
                               f'{len(m["edges"])}边 → {jp}'))
        self.log_info(f'建图完成: {jp}（{len(m["platforms"])}平台/{len(m["ropes"])}绳/'
                      f'{len(m["edges"])}边）；atlas: {self._out_dir}', notify=True)
