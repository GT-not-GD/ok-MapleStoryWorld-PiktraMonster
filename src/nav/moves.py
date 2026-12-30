"""移动/相机/锚点原语 Mixin — 勘探任务与刷怪任务共用。

依赖宿主提供（ok-script BaseTask 均有）：next_frame/frame/find_feature/
send_key/send_key_down/send_key_up/sleep/info_set/log_info/log_error/
get_global_config。所有方法通过 self._key() 读「游戏按键」全局配置，
绝不硬编码键位（用户会改键）。
"""
import time

import cv2
import numpy as np

# 相机位移匹配补丁（1080p 中心区，避开顶部/底部 UI）
PATCH_W, PATCH_H = 700, 420
CAM_CONF_MIN = 0.50    # 低于此分 = 位移不可信（保持上次 cam）
CAM_RETRY_MARGIN = 500  # 低分重试的搜索半径

# 小地图玩家标记（外观无关的绝对定位）：亮黄圆点，与装饰灯（H≈25/S≈210/V≈228）
# 用亮度+色相区分（实测两张图签名一致 H≈28.4 S≈221 V≈246）
MM_BOX = (5, 55, 385, 230)          # 小地图内容区 @1080p
MM_PLAYER_HSV_LO = (20, 215, 235)
MM_PLAYER_HSV_HI = (35, 255, 255)

REQUIRED_KEYS = ('跳跃键', '上键', '下键', '左移键', '右移键')


class MovesMixin:
    """所有坐标：screen = 当前帧像素坐标；world = 勘探世界系（cam 原点 + screen）。"""

    # ---------- 键位 ----------

    def _key(self, name):
        cfg = self.get_global_config('游戏按键')
        v = str(cfg.get(name, 'FILL'))
        return None if ('FILL' in v or not v) else v

    def keys_missing(self):
        return [k for k in REQUIRED_KEYS if not self._key(k)]

    def _dir_key(self, sign):
        return self._key('右移键' if sign > 0 else '左移键')

    # ---------- 玩家 ----------

    def player(self):
        """自适应窗口搜玩家：先在上次位置 ±320px 找（相机跟随 → 屏幕位置稳定，
        ~15ms）；丢了才全屏兜底（~140ms）并更新提示。
        注意 ok-script 具名特征默认只搜标注位置 ±4px —— 移动目标必须用窗口/variance。"""
        try:
            hint = getattr(self, '_player_hint', None)
            if hint is not None:
                x1 = max(0.0, (hint[0] - 320) / self.width)
                y1 = max(0.0, (hint[1] - 320) / self.height)
                x2 = min(1.0, (hint[0] + 320) / self.width)
                y2 = min(1.0, (hint[1] + 320) / self.height)
                boxes = self.find_feature('player', x=x1, y=y1, to_x=x2, to_y=y2)
                if boxes:
                    b = boxes[0]
                    self._player_hint = (int(b.center()[0]), int(b.center()[1]))
                    return b
            boxes = self.find_feature('player', horizontal_variance=1.0,
                                      vertical_variance=1.0)
            if boxes:
                b = boxes[0]
                self._player_hint = (int(b.center()[0]), int(b.center()[1]))
                return b
        except ValueError:
            return None
        except Exception as e:
            self.log_error('find player', e)
        return None

    def player_any(self):
        """外观鲁棒的玩家定位级联：
        player（全身含宠）→ player_head（纯头部，56px，换宠不影响）
        → player_rope（挂绳姿态）→ 小地图黄点标记（完全外观无关）。
        标记兜底返回近似 box（width/height=12）。"""
        for name, hh in (('player', None), ('player_head', 56), ('player_rope', None)):
            try:
                hint = getattr(self, '_player_hint', None)
                if hint is not None:
                    x1 = max(0.0, (hint[0] - 320) / self.width)
                    y1 = max(0.0, (hint[1] - 320) / self.height)
                    x2 = min(1.0, (hint[0] + 320) / self.width)
                    y2 = min(1.0, (hint[1] + 320) / self.height)
                    boxes = self.find_feature(name, x=x1, y=y1, to_x=x2, to_y=y2)
                    if not boxes:
                        boxes = self.find_feature(name, horizontal_variance=1.0,
                                                  vertical_variance=1.0)
                else:
                    boxes = self.find_feature(name, horizontal_variance=1.0,
                                              vertical_variance=1.0)
                if boxes:
                    b = boxes[0]
                    self._player_hint = (int(b.center()[0]), int(b.center()[1]))
                    return b
            except ValueError:
                continue
            except Exception as e:
                self.log_error(f'find {name}', e)
        # 最终兜底：小地图标记（外观无关）
        mm = self.minimap_player()
        if mm is not None:
            self._player_hint = (int(mm[0]), int(mm[1]))
            try:
                from ok.feature.Box import Box
                return Box(int(mm[0] - 6), int(mm[1] - 6), 12, 12, name='player_mm')
            except Exception:
                pass
        return None

    def minimap_player(self, frame=None):
        """小地图玩家标记检测（外观无关）。返回帧坐标 (x, y) 或 None。
        判别：亮黄(H≥27 S≥215 V≥235) 圆点 area≥35 —— 装饰灯更暗(H≈25 S≈210 V≈228)。"""
        if frame is None:
            self.next_frame()
            frame = self.frame
        if frame is None:
            return None
        f = frame[:, :, :3] if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        fh, fw = f.shape[:2]
        x1, y1, x2, y2 = MM_BOX
        if fw != 1920 or fh != 1080:   # 帧尺寸抖动防护
            x1, y1, x2, y2 = int(x1 * fw / 1920), int(y1 * fh / 1080), int(x2 * fw / 1920), int(y2 * fh / 1080)
        roi = f[y1:y2, x1:x2]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, MM_PLAYER_HSV_LO, MM_PLAYER_HSV_HI)
        n, lab, stats, cent = cv2.connectedComponentsWithStats(m)
        best = None
        for i in range(1, n):
            a = int(stats[i, 4])
            if a < 35:
                continue
            w, h = int(stats[i, 2]), int(stats[i, 3])
            if not (0.5 <= w / max(1, h) <= 2.0):
                continue
            if best is None or a > best[0]:
                best = (a, cent[i])
        if best is None:
            return None
        return (x1 + best[1][0], y1 + best[1][1])

    @staticmethod
    def foot_of(box):
        return int(box.y + box.height)

    # ---------- 相机（世界追踪） ----------

    def cam_init(self):
        self._cam = [0.0, 0.0]      # 屏幕原点 (0,0) 的世界坐标
        self._cam_conf = 0.0
        self._prev_frame = None

    def _cam_shift(self, prev, cur):
        """prev→cur 同一内容的屏幕位移 (sx, sy)（补丁中心位置差）。
        双补丁取高分；低分时扩大半径重试一次。"""
        g1 = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY)
        if g1.shape != g2.shape:
            g2 = cv2.resize(g2, (g1.shape[1], g1.shape[0]), interpolation=cv2.INTER_AREA)
        H, W = g1.shape
        py0 = (H - PATCH_H) // 2
        best = (0, 0, 0.0)
        for margin in (180, CAM_RETRY_MARGIN):
            for px0 in (260, W - 260 - PATCH_W):
                ex0, ey0 = px0 + best[0], py0 + best[1]   # 期望位置（首轮=原位）
                x1 = max(0, ex0 - margin)
                y1 = max(0, ey0 - margin)
                x2 = min(W, ex0 + PATCH_W + margin)
                y2 = min(H, ey0 + PATCH_H + margin)
                if x2 - x1 < PATCH_W + 40 or y2 - y1 < PATCH_H + 40:
                    continue
                tpl = g1[py0:py0 + PATCH_H, px0:px0 + PATCH_W]
                res = cv2.matchTemplate(g2[y1:y2, x1:x2], tpl, cv2.TM_CCOEFF_NORMED)
                _, s, _, loc = cv2.minMaxLoc(res)
                if s > best[2]:
                    best = (x1 + loc[0] - px0, y1 + loc[1] - py0, float(s))
            if best[2] >= CAM_CONF_MIN:
                break
        return best

    def cam_update(self, frame):
        """每帧调用：更新相机世界坐标。返回 (sx, sy, score)。"""
        if self._prev_frame is None:
            self._prev_frame = frame
            return (0, 0, self._cam_conf)
        sx, sy, s = self._cam_shift(self._prev_frame, frame)
        self._cam_conf = s
        if s >= CAM_CONF_MIN:
            # 镜头右移 → 内容左移（sx<0）→ 屏幕原点世界坐标 +|sx|
            self._cam[0] -= sx
            self._cam[1] -= sy
        self._prev_frame = frame
        return (sx, sy, s)

    def world_of(self, screen_x, screen_y):
        return (self._cam[0] + screen_x, self._cam[1] + screen_y)

    def screen_x_of(self, world_x):
        return world_x - self._cam[0]

    # ---------- 轨迹记录 ----------

    def track_init(self):
        self._track = []
        self._rope_obs = []

    def track_point(self, box, state):
        if box is None:
            return
        px, py = int(box.center()[0]), self.foot_of(box)
        wx, wy = self.world_of(px, py)
        mm = getattr(self, '_last_mm', None)
        self._track.append({'t': round(time.time(), 3), 'wx': round(wx, 1),
                            'wy': round(wy, 1), 'fy': int(py),
                            'mx': round(mm[0], 1) if mm else None,
                            'my': round(mm[1], 1) if mm else None,
                            'state': state})

    def track_rope(self, rope_box):
        wx, wy_top = self.world_of(rope_box.center()[0], rope_box.y)
        wx2, wy_bot = self.world_of(rope_box.center()[0], rope_box.y + rope_box.height)
        self._rope_obs.append({'wx': round(wx, 1), 'y_top': round(wy_top, 1),
                               'y_bot': round(wy_bot, 1)})

    # ---------- 基础动作 ----------

    def hold_key(self, name, seconds):
        k = self._key(name)
        if not k:
            return False
        self.send_key_down(k)
        self.sleep(seconds)
        self.send_key_up(k)
        return True

    def _frame(self, prev_frame_ref=None):
        """读一帧 + 相机更新 + 小地图标记。返回 (frame, player_box)。"""
        self.next_frame()
        frame = self.frame
        if frame is None:
            self.sleep(0.1)
            return None, None
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        self.cam_update(frame[:, :, :3])
        self._last_mm = self.minimap_player(frame)   # 同帧标记（player_any 兜底复用）
        box = self.player_any()
        return frame, box

    @staticmethod
    def _stalled(xs, n=8, eps=3.0):
        if len(xs) < n + 1:
            return False
        return abs(xs[-1] - xs[-n - 1]) < eps

    def walk_feedback(self, sign, stop_fn, timeout=8.0, track_state='ground'):
        """按住方向键直到 stop_fn(ctx) 为 True 或超时。逐帧追踪 + 轨迹记录。

        ctx: {'px': 屏幕x历史, 'wx': 世界x历史, 'foot': 脚底y历史,
              'player': 最新box, 'frames': n}
        检测到下落（foot 突增）时轨迹状态自动标 air。
        """
        k = self._dir_key(sign)
        ctx = {'px': [], 'wx': [], 'foot': [], 'player': None, 'frames': 0}
        if not k:
            return ctx
        self.send_key_down(k)
        t0 = time.time()
        try:
            while time.time() - t0 < timeout:
                frame, box = self._frame()
                ctx['frames'] += 1
                if box is not None:
                    px = int(box.center()[0])
                    foot = self.foot_of(box)
                    falling = (len(ctx['foot']) >= 2 and foot - ctx['foot'][-1] > 18
                               and ctx['foot'][-1] - ctx['foot'][-2] > 8)
                    state = 'air' if falling else track_state
                    self.track_point(box, state)
                    ctx['px'].append(px)
                    ctx['wx'].append(self._cam[0] + px)
                    ctx['foot'].append(foot)
                    ctx['player'] = box
                if frame is not None:
                    self._probe_rope_frame(frame)
                if ctx['frames'] % 2 == 0:
                    self.sleep(0.02)   # 让出执行器 + 限帧
                if ctx['frames'] > 6 and stop_fn(ctx):
                    break
        finally:
            self.send_key_up(k)
        return ctx

    def world_x_now(self):
        """当前玩家世界 x（读一帧）。玩家不可见返回 None。"""
        frame, box = self._frame()
        if box is None:
            return None
        self.track_point(box, 'ground')
        return self._cam[0] + int(box.center()[0])

    def walk_world(self, wx_target, tol=40, timeout=7.0):
        """沿地面走到世界坐标 wx_target（相机跟随免疫：按世界 x 判停）。
        返回 ctx（含最终 wx）或 None。"""
        wx_now = self.world_x_now()
        if wx_now is None:
            return None
        sign = 1 if wx_target > wx_now else -1
        ctx = self.walk_feedback(
            sign,
            lambda c: len(c['wx']) > 0 and abs(c['wx'][-1] - wx_target) < tol,
            timeout=timeout)
        return ctx

    def _probe_rope_frame(self, frame):
        """行进途中顺手记录可见绳（世界坐标）。"""
        try:
            boxes = self.find_feature('rope', horizontal_variance=1.0,
                                      vertical_variance=1.0)
        except Exception:
            return
        for b in boxes or []:
            self.track_rope(b)

    def wait_landed(self, timeout=4.0, quiet_frames=7):
        """等待落地（foot y 稳定 quiet_frames 帧）。返回最终 player box 或 None。"""
        stable = 0
        last = None
        t0 = time.time()
        while time.time() - t0 < timeout:
            frame, box = self._frame()
            if box is not None:
                foot = self.foot_of(box)
                if last is not None and abs(foot - last) <= 6:
                    state = 'ground'
                    stable += 1
                else:
                    state = 'air' if (last is not None and foot > last + 10) else 'ground'
                    stable = 0
                self.track_point(box, state)
                last = foot
                if stable >= quiet_frames:
                    return box
            elif frame is not None:
                self._probe_rope_frame(frame)
            self.sleep(0.02)
        return None

    # ---------- 绳（用户配方：跳+方向+上 抓绳；绳上 方向+上；上爬 下溜） ----------

    def grab_rope(self, sign=0, timeout=2.2):
        """原地/带方向抓绳：跳+上（sign≠0 时 跳+方向+上）。
        成功判据：player_rope 模板 或 foot y 连续下降。"""
        k_up = self._key('上键')
        k_jump = self._key('跳跃键')
        if not k_up or not k_jump:
            return False
        k_dir = self._dir_key(sign) if sign else None
        grabbed = False
        self.send_key_down(k_up)
        if k_dir:
            self.send_key_down(k_dir)
        try:
            self.send_key(k_jump, down_time=0.04)
            t0 = time.time()
            last_foot = None
            drops = 0
            while time.time() - t0 < timeout:
                frame, box = self._frame()
                if box is not None:
                    foot = self.foot_of(box)
                    if last_foot is not None and foot < last_foot - 6:
                        drops += 1
                    else:
                        drops = 0
                    last_foot = foot
                    self.track_point(box, 'rope' if drops else 'air')
                    if drops >= 3:
                        grabbed = True
                        break
                if frame is not None:
                    try:
                        boxes = self.find_feature('player_rope',
                                                  horizontal_variance=1.0,
                                                  vertical_variance=1.0)
                        if boxes:
                            grabbed = True
                            break
                    except Exception:
                        pass
                self.sleep(0.02)
        finally:
            self.send_key_up(k_up)
            if k_dir:
                self.send_key_up(k_dir)
        return grabbed

    def climb_to_top(self, timeout=7.0, stall=0.7):
        """按住上爬到绳顶（foot y 连续 stall 秒不降）。"""
        k_up = self._key('上键')
        if not k_up:
            return False
        self.send_key_down(k_up)
        ok = False
        t0 = time.time()
        last_foot = None
        last_drop_t = time.time()
        try:
            while time.time() - t0 < timeout:
                frame, box = self._frame()
                if box is not None:
                    foot = self.foot_of(box)
                    self.track_point(box, 'rope')
                    if last_foot is not None and foot < last_foot - 2:
                        last_drop_t = time.time()
                    last_foot = foot
                    if time.time() - last_drop_t >= stall:
                        ok = True
                        break
                self.sleep(0.02)
        finally:
            self.send_key_up(k_up)
        return ok

    def dismount(self, sign):
        """绳顶下车：跳+方向 跃向平台，等落地。"""
        k = self._dir_key(sign)
        if k:
            self.send_key_down(k)
            self.send_key(self._key('跳跃键'), down_time=0.04)
            self.sleep(0.18)
            self.send_key_up(k)
        return self.wait_landed()

    def rope_slide_down(self, timeout=6.0):
        """绳顶下溜：跳+下 抓住绳并滑到底（下+跳=穿落，落中遇绳抓住）。"""
        k_down = self._key('下键')
        k_jump = self._key('跳跃键')
        if not k_down or not k_jump:
            return False
        grabbed = False
        self.send_key_down(k_down)
        try:
            self.send_key(k_jump, down_time=0.04)
            t0 = time.time()
            last_foot = None
            rises = 0
            while time.time() - t0 < timeout:
                frame, box = self._frame()
                if box is not None:
                    foot = self.foot_of(box)
                    if last_foot is not None:
                        if foot > last_foot + 40:      # 快速下滑 = 在绳上
                            rises += 1
                            if rises >= 2:
                                grabbed = True
                        elif grabbed and abs(foot - last_foot) <= 6:
                            self.track_point(box, 'ground')
                            self.send_key_up(k_down)
                            return True     # 落地
                    last_foot = foot
                    self.track_point(box, 'rope' if grabbed else 'air')
                self.sleep(0.02)
        finally:
            self.send_key_up(k_down)
        return False

    # ---------- 锚点（世界坐标定位） ----------

    def anchor_rope(self):
        """可见绳锚定 cam_x：绳世界 x 已知 → cam_x = rope.wx - rope_screen_x。"""
        try:
            boxes = self.find_feature('rope')
        except Exception:
            return None
        if not boxes:
            return None
        r = boxes[0]
        self.track_rope(r)
        self._cam[0] = self._rope_obs[-1]['wx'] - r.center()[0]
        return self._cam[0]

    def anchor_wall(self, band, timeout=5.0):
        """撞墙锚定：走到平台右墙（失败试左墙）→ cam_x = 墙世界x - 玩家屏幕x。
        band: learned.py 的平台 dict（x1/x0 为勘探世界坐标）。返回 cam_x 或 None。"""
        for x_wall, sign in ((band['x1'], 1), (band['x0'], -1)):
            ctx = self.walk_feedback(
                sign,
                lambda c: self._stalled(c['px'], n=9, eps=4.0),
                timeout=timeout)
            if ctx['player'] is None or len(ctx['px']) < 12:
                continue
            if not self._stalled(ctx['px'], n=9, eps=4.0):
                continue   # 超时也没撞墙（可能掉落了）→ 换另一侧
            self._cam[0] = x_wall - ctx['px'][-1]
            self.log_info(f'锚定: {"右" if sign > 0 else "左"}墙 x={x_wall} → cam_x={self._cam[0]:.0f}')
            return self._cam[0]
        return None
