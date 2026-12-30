"""全地图拼接采集 — 你来跑图，工具自动截图、对齐、拼出全图。

用法（游戏机）：
  python main_debug.py 启动 GUI → 手动任务里点「跑图拼接」→ 按提示去跑图 →
  跑完回到 GUI 再点一次（或等 3 分钟超时自动结束）。

原理（帧流对齐，不靠窗口位移）：
  - 后台以 ~10fps 抓帧，缓存环形队列
  - 相邻帧做模板匹配求偏移（dx, dy）——游戏镜头跟随玩家移动
  - 累计偏移得到每帧的"世界坐标"，把画面裁去 UI 后贴到大画布上（去重、取最新）
  - 期间记录玩家模板位置轨迹（供后续刷怪逻辑/路线系统分析）

产物：maps_out/<时间戳>/atlas.png（全图拼接）+ path.csv（玩家轨迹）+ frames/（原始帧备查）
跑完把 atlas.png 发回对话即可分析。
"""
import os
import time

import cv2
import numpy as np

from ok import BaseTask

# 画面中的 UI 区域（拼接时剔除，避免 UI 元素污染画布）
UI_MASKS = [
    (0.000, 0.000, 0.190, 0.190),   # 左上小地图
    (0.820, 0.150, 1.000, 0.560),   # 右侧任务列表
    (0.330, 0.700, 0.700, 1.000),   # 底部技能栏/血球/聊天
    (0.720, 0.000, 1.000, 0.130),   # 右上菜单按钮
]

MATCH_Y_MARGIN = 40     # 纵向匹配带宽（上下各留 40px 重叠判定）
STRIP_H = 240           # 用于横向对齐的中部条带高度
THRESH = 0.55           # 帧间匹配最低置信度
MAX_DURATION = 240      # 最长采集时长（秒）
SNAP_INTERVAL = 0.12    # 抓帧间隔（秒）≈8fps


class MapSurveyTask(BaseTask):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = '跑图拼接'
        self.description = '开启后去跑图，自动截图拼接全图；跑完回到 GUI 再点一次结束'
        self.default_config.update({
            '最长采集秒': MAX_DURATION,
        })
        self.info_set('状态', '待机')

    # ---------- 帧对齐 ----------

    @staticmethod
    def _strip(frame):
        """取画面中部条带（避开上下 UI），统一缩放到 1920×240（实况帧尺寸偶发
        抖动 1-2px 会触发 matchTemplate 尺寸断言，归一化根治）。"""
        h, w = frame.shape[:2]
        y1 = max(0, h // 2 - STRIP_H // 2)
        strip = frame[y1:y1 + STRIP_H, :, :3]
        if strip.shape[0] != STRIP_H or strip.shape[1] != 1920:
            strip = cv2.resize(strip, (1920, STRIP_H), interpolation=cv2.INTER_AREA)
        return strip

    @staticmethod
    def _match_offset(prev, cur):
        """相邻帧镜头偏移（两个输入都必须是 _strip 条带）。
        镜头右移 dx>0 ⇒ 内容左移：prev 右半条带出现在 cur 的 x = w/2 - dx。
        镜头左移 dx<0 ⇒ prev 左半条带出现在 cur 的 x = -dx。
        两个半条带各匹配一次，取高分。返回 (dx, score)。"""
        if prev.shape != cur.shape:   # 防御：尺寸不一致时归一化
            prev = cv2.resize(prev, (1920, STRIP_H), interpolation=cv2.INTER_AREA)
            cur = cv2.resize(cur, (1920, STRIP_H), interpolation=cv2.INTER_AREA)
        g_prev = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
        g_cur = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY)
        h, w = g_prev.shape
        half = w // 2
        if half < 60:
            return None, 0.0
        best_dx, best_score = None, 0.0
        # 右移检测：prev 右半在 cur 中找
        res = cv2.matchTemplate(g_cur, g_prev[:, half:], cv2.TM_CCOEFF_NORMED)
        _, s, _, loc = cv2.minMaxLoc(res)
        dx = half - loc[0]
        if -half <= dx <= half and s > best_score:
            best_dx, best_score = int(dx), s
        # 左移检测：prev 左半在 cur 中找
        res = cv2.matchTemplate(g_cur, g_prev[:, :half], cv2.TM_CCOEFF_NORMED)
        _, s, _, loc = cv2.minMaxLoc(res)
        dx = -loc[0]
        if -half <= dx <= half and s > best_score:
            best_dx, best_score = int(dx), s
        if best_score < 0.30:
            return None, best_score
        return best_dx, best_score

    # ---------- 主流程 ----------

    def run(self):
        out_dir = os.path.join('maps_out', time.strftime('%Y%m%d_%H%M%S'))
        frames_dir = os.path.join(out_dir, 'frames')
        os.makedirs(frames_dir, exist_ok=True)
        duration = float(self.config['最长采集秒'])
        self.log_info(f'跑图采集开始（最长 {duration}s）：现在去跑图！', notify=True)
        self.info_set('状态', '采集中——去跑图')

        frames = []
        offsets = []          # 每帧相对前帧的 dx
        t0 = time.time()
        last = None
        n_saved = 0
        while time.time() - t0 < duration:
            self.next_frame()
            frame = self.frame
            if frame is None:
                self.sleep(0.2)
                continue
            if last is not None:
                dx, score = self._match_offset(self._strip(last), self._strip(frame))
                if score < THRESH:
                    dx = None   # 匹配不上（传送/过图）：标记断点
                offsets.append((dx, round(score, 3)))
            frames.append(frame.copy())
            fn = os.path.join(frames_dir, f'{n_saved:05d}.png')
            cv2.imwrite(fn, frame)
            n_saved += 1
            last = frame
            self.info_set('已采集', str(n_saved))
            self.sleep(SNAP_INTERVAL)

        self.info_set('状态', '拼接中…')
        atlas, path_csv = self._stitch(frames, offsets, out_dir)
        if atlas is not None:
            ap = os.path.join(out_dir, 'atlas.png')
            cv2.imwrite(ap, atlas)
            self.info_set('状态', f'完成：{n_saved} 帧 → atlas.png（宽 {atlas.shape[1]}）')
            self.log_info(f'全图拼接完成: {ap}；轨迹: {path_csv}', notify=True)
        else:
            self.info_set('状态', '拼接失败：帧间偏移不可用（跑图太快？），frames/ 里保留原始帧')
            self.log_error('stitch failed', Exception('no usable offsets'))

    def _stitch(self, frames, offsets, out_dir):
        """横向滚动拼接 + 玩家轨迹导出。纵向探索不做（Phase 1 横向跑图）。"""
        if len(frames) < 2:
            return None, None
        h, w = frames[0].shape[:2]
        # 累计偏移 → 世界坐标
        world_x = [0]
        usable = 0
        for i, (dx, score) in enumerate(offsets):
            if dx is None:
                world_x.append(world_x[-1])   # 断点：不动（帧重复贴）
            else:
                world_x.append(world_x[-1] + dx)
                usable += 1
        if usable < 3:
            return None, None
        min_x, max_x = min(world_x), max(world_x)
        # 画布宽 = 视口宽 + 镜头总移动量
        canvas_w = int(w + (max_x - min_x) + 64)
        canvas = np.full((h, canvas_w, 3), 12, np.uint8)
        # 玩家轨迹（player 模板在各帧的位置 + 世界偏移）
        path = []
        # 贴帧：后帧覆盖前帧（新视野优先），跳过 UI 区
        mask_ui = np.ones((h, w), bool)
        for x1, y1, x2, y2 in UI_MASKS:
            mask_ui[int(y1 * h):int(y2 * h), int(x1 * w):int(x2 * w)] = False
        for i, fr in enumerate(frames):
            ox = int(world_x[i] - min_x)
            src = fr[:, :, :3]
            # 玩家轨迹
            try:
                boxes = self.find_feature('player', frame=fr,
                                          horizontal_variance=1.0,
                                          vertical_variance=1.0)
                if boxes:
                    b = boxes[0]
                    path.append((i, int(b.center()[0]) + ox, int(b.center()[1]), world_x[i]))
            except Exception:
                pass
            ys, xs = np.where(mask_ui)
            canvas[ys, xs + np.int64(ox)] = src[ys, xs]
        # 轨迹 CSV
        csv_path = os.path.join(out_dir, 'path.csv')
        with open(csv_path, 'w') as f:
            f.write('frame,x_screen,y_screen,world_x\n')
            for row in path:
                f.write(','.join(str(v) for v in row) + '\n')
        # 裁掉右侧全空白
        content_w = int(w + (max_x - min_x))
        return canvas[:, :content_w], csv_path
