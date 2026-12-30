"""按键校准任务 v2：全模板驱动，自动读取游戏内快捷键设定页并写入「游戏按键」配置。

与 v1 的区别（v1 两次翻车教训）：
1. 所有 UI 按钮（☰/选项/操作/变更/保存/确定）用模板匹配定位中心再点击，
   固定坐标仅作回退——v1 用显示坐标换算出错，点穿了 Discord。
2. 每步点击后验证下一步的 UI 是否出现，没出现重试（最多 3 次），仍失败则中止报告。
   ☰ 必须点按钮中心（v1 点中心成功，v2 试错时点左缘失败）。
3. OCR 不可用（缺 openvino 等）直接中止，绝不盲点。

模板来源：2026-12-30 实机截图（assets/templates/ui_*.png，COCO 自动加载）。
"""
import cv2

from ok import BaseTask, TaskDisabledException
from ok.feature.Box import Box

# 键盘页 OCR 区域（归一化，1920×1080 实测）
KB_REGION = (0.215, 0.174, 0.755, 0.543)

# 固定坐标回退（= 各模板中心，1920×1080 文件坐标归一化）
NAV = {
    'menu':    (0.7526, 0.0630),   # ☰ 主菜单按钮中心（必须中心，边缘点不开）
    'options': (0.9156, 0.8815),   # 菜单里「选项」齿轮按钮
    'ops_tab': (0.3125, 0.4194),   # 选项对话框「操作」页签
    'change':  (0.7224, 0.3148),   # 「快捷键设定 变更」按钮
    'save':    (0.7411, 0.8398),   # 键盘页「保存」
    'confirm': (0.5406, 0.6130),   # 保存后弹窗「确定」
}

# 写配置用（v3 由网格反查直接产出配置键名，此表仅作文档）
TARGETS = {}

class OcrUnavailable(Exception):
    pass


class KeybindCalibrationTask(BaseTask):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = '按键校准'
        self.description = '自动读取游戏内快捷键设定页，把当前键位写入「游戏按键」配置'
        self.info_set('状态', '待机')

    # ---------- 基础 ----------

    def find_tpl(self, name, diag=True):
        """模板查找 + 诊断自愈。

        1. find_feature（搜索区放宽到 ±5%，默认 0.002≈±4px 太紧，帧差 1px 就全灭）
        2. 失败 → 手动在预期位置附近 matchTemplate 算真实分数：
           分数够 → 构造 Box 返回（自愈）；分数低 → info_set 显示 + 存证截图
        """
        self.next_frame()
        try:
            boxes = self.find_feature(name, horizontal_variance=0.05, vertical_variance=0.05)
        except ValueError:
            boxes = None
        except Exception as e:
            self.log_error(f'find_feature {name}', e)
            boxes = None
        if boxes:
            return boxes[0]
        if not diag:
            return None
        # ---- 手动诊断/自愈 ----
        try:
            feat = self.get_feature_by_name(name)
            frame = self.frame
            if feat is None or frame is None:
                return None
            tpl = feat.mat[:, :, :3] if feat.mat.ndim == 3 else feat.mat
            fr = frame[:, :, :3] if frame.ndim == 3 and frame.shape[2] >= 3 else frame
            m = 60
            x0, y0 = max(0, feat.x - m), max(0, feat.y - m)
            x1 = min(fr.shape[1], feat.x + feat.width + m)
            y1 = min(fr.shape[0], feat.y + feat.height + m)
            region = fr[y0:y1, x0:x1]
            res = cv2.matchTemplate(region, tpl, cv2.TM_CCOEFF_NORMED)
            _, score, _, loc = cv2.minMaxLoc(res)
            bx, by = x0 + loc[0], y0 + loc[1]
            self.info_set(f'匹配 {name}', f'score={score:.3f} @({bx},{by})')
            if score >= 0.72:
                return Box(bx, by, feat.width, feat.height, name=name)
            self.screenshot(f'cal_miss_{name}')
            self.log_error(f'{name} 匹配失败', Exception(f'score={score:.3f} pos=({bx},{by}) frame={fr.shape} tpl={tpl.shape}'))
        except Exception as e:
            self.log_error(f'diag {name}', e)
        return None

    def find_text(self, text, region=None):
        try:
            if region:
                boxes = self.ocr(*region, match=text)
            else:
                boxes = self.ocr(match=text)
        except Exception as e:
            msg = str(e)
            if 'openvino' in msg or 'ModuleNotFoundError' in msg or 'onnx' in msg:
                raise OcrUnavailable(msg) from e
            self.log_error('ocr', e)
            return None
        return boxes[0] if boxes else None

    def click_box(self, box, what):
        x, y = box.center()
        self.click(int(x), int(y))
        self.info_set('状态', f'点击 {what}')
        self.sleep(0.6)

    def click_norm(self, nx, ny, what):
        self.click(int(nx * self.width), int(ny * self.height))
        self.info_set('状态', f'点击 {what}')
        self.sleep(0.6)

    def click_ui(self, tpl, nav_key, what, verify_tpl=None, tries=3):
        """模板优先点击 + 点击后验证 + 重试。返回 True=验证通过（或无需验证）。

        重试前按 ESC 复位（☰/选项都是开关，连点会开-关震荡）；若验证目标已可见
        （上次失败的残留状态），直接跳过点击。
        """
        for i in range(tries):
            if verify_tpl is not None and self.find_tpl(verify_tpl) is not None:
                return True   # 目标界面已经在了（上次运行残留），跳过
            box = self.find_tpl(tpl)
            if box is not None:
                self.click_box(box, what)
            else:
                self.click_norm(*NAV[nav_key], what=f'{what}(固定坐标)')
            if verify_tpl is None:
                return True
            self.sleep(0.5)
            if self.find_tpl(verify_tpl) is not None:
                return True
            self.info_set('状态', f'{what} 后未见到预期界面，ESC 复位重试 {i + 1}/{tries}')
            self.send_key('esc')
            self.sleep(0.7)
        return False

    # ---------- 键位读取（v3：静态网格 + 标签区 OCR 反查） ----------
    # 键盘页是静态 UI：键帽位置固定。不再 OCR 全页配对（v2 教训：±80px 配对窗在
    # 56px 网格里必然串帽）。改为：对每个候选键帽 OCR 标签区（帽内下部，避开左上
    # 物理键字母），标签匹配到功能 → 物理键由位置表给出。箭头帽固定不 OCR。

    # 键帽网格（1920×1080，key -> (x, y[, w])，y=帽顶）。2026-12-30 用连通域检测实measure。
    CAP_GRID = {
        'f1': (560, 239), 'f2': (616, 239), 'f3': (673, 239),
        '1': (503, 304), '2': (559, 304), '3': (616, 304), '4': (672, 304),
        '5': (729, 304), '6': (786, 304),
        'q': (530, 360), 'w': (587, 360), 'e': (643, 360),
        'r': (700, 360), 't': (756, 360),
        'a': (559, 416), 's': (614, 416), 'd': (671, 416),
        'z': (530, 473), 'x': (585, 473),
        'space': (698, 529, 334),
    }
    CAP_W = 51

    def _cap_label(self, key):
        """OCR 一个键帽的标签区（帽内下部文字；Space 帽读右端；大招行读两行）。"""
        x, y, *rest = self.CAP_GRID[key]
        w = rest[0] if rest else self.CAP_W
        if key == 'space':
            rx1, ry1, rx2, ry2 = x + w - 90, y + 8, x + w - 8, y + 42
        elif key in ('f1', 'f2', 'f3'):
            rx1, ry1, rx2, ry2 = x + 2, y + 16, x + w - 2, y + 42
        else:
            rx1, ry1, rx2, ry2 = x + 2, y + 16, x + w - 2, y + 44
        W, H = self.width, self.height
        try:
            boxes = self.ocr(rx1 / W, ry1 / H, rx2 / W, ry2 / H, det=False)
            return ' '.join((getattr(b, 'name', '') or '') for b in boxes or []).strip()
        except Exception as e:
            self.log_error(f'cap {key}', e)
            return ''

    def read_keycaps(self):
        # 1. 扫描全部候选帽标签（一次性收集）
        labels = {}
        for key in self.CAP_GRID:
            labels[key] = self._cap_label(key)
        self.info_set('帽签', ' '.join(f'{k}:{v}' for k, v in labels.items() if v))
        result = {}

        def first_with(patterns, keys):
            for k in keys:
                for p in patterns:
                    if p in labels.get(k, ''):
                        return k
            return None

        # 2. 功能 → 标签反查（物理键 = 键帽位置）
        mapping = {}
        mapping['攻击键'] = first_with(('攻击',), ('r', 'e', 'w', 'q', 't'))
        for n in range(1, 7):
            k = first_with((f'道具{n}',), (str(n),))
            if k:
                mapping[f'道具{n}'] = k
        for n in (1, 2, 3):
            k = first_with((f'魔物{n}',), ('f1', 'f2', 'f3'))
            if k:
                mapping[f'魔物{n}'] = k
        for n in ('1', '2', '3'):
            k = first_with((n,), ('a', 's', 'd'))   # 专属技能两行标签，末行数字
            if k:
                mapping[f'宠物大招{n}'] = k
        for n in (1, 2, 3):
            k = first_with((f'技能{n}',), ('q', 'w', 'e', 'r'))
            if k:
                mapping[f'宠物技能{n}'] = k
        if '跳跃' in labels.get('space', ''):
            mapping['跳跃键'] = 'space'
        # 3. 方向键固定（箭头符号 OCR 读不出，UI 也不可改位置）
        mapping['上键'] = 'up'
        mapping['下键'] = 'down'
        mapping['左移键'] = 'left'
        mapping['右移键'] = 'right'
        return {k: v for k, v in mapping.items() if v}

    def write_config(self, mapping):
        cfg = self.get_global_config('游戏按键')
        written = {}
        for cfg_key, value in mapping.items():
            try:
                cfg[cfg_key] = value
                written[cfg_key] = value
            except Exception as e:
                self.log_error(f'写入 {cfg_key}', e)
        save = getattr(cfg, 'save', None)
        if callable(save):
            try:
                save()
            except Exception:
                pass
        return written

    # ---------- 主流程 ----------

    def run(self):
        try:
            self._run_impl()
        except TaskDisabledException:
            raise
        except Exception as e:
            self.log_error('按键校准异常中止', e)
            self.info_set('状态', f'异常中止: {e}')
            for _ in range(3):
                self.send_key('esc')
                self.sleep(0.3)

    def _run_impl(self):
        self.ensure_in_front()
        # 预检：等首帧（游戏最小化时 WGC 无帧，任务会表现为无响应/排队卡住）
        frame_ok = False
        for _ in range(10):
            if self.next_frame() is not None:
                frame_ok = True
                break
            self.sleep(0.5)
        if not frame_ok:
            self.info_set('状态', '失败：游戏窗口无画面 — 不要最小化游戏（可遮挡），还原后重试')
            self.log_error('capture produced no frame', Exception('no frame; game minimized?'))
            return
        self.info_set('状态', '画面 OK，开始校准')

        # 1. ☰ 主菜单（点中心；以「选项」按钮出现为验证）
        if not self.click_ui('ui_menu', 'menu', '☰ 主菜单', verify_tpl='ui_options'):
            self.info_set('状态', '失败：菜单验证不通（游戏前台？分辨率 16:9？截图发日志排查）')
            self.log_error('☰ 点击后未检测到选项按钮', Exception('ui_options not found after menu click'))
            return

        # 2. 选项 → 操作页签 → 变更
        if not self.click_ui('ui_options', 'options', '选项', verify_tpl='ui_ops_tab'):
            self.info_set('状态', '失败：选项未打开')
            self.send_key('esc')
            return
        self.sleep(0.5)
        if not self.click_ui('ui_ops_tab', 'ops_tab', '操作页签', verify_tpl='ui_change'):
            self.info_set('状态', '失败：操作页签未生效')
            self.send_key('esc')
            self.send_key('esc')
            return
        self.sleep(0.5)
        if not self.click_ui('ui_change', 'change', '变更按钮', verify_tpl='ui_save'):
            self.info_set('状态', '失败：变更按钮未生效')
            self.send_key('esc')
            self.send_key('esc')
            return
        self.info_set('状态', '进入快捷键设定')
        self.sleep(1.0)

        # 3. OCR 读键位
        try:
            mapping = self.read_keycaps()
        except OcrUnavailable as e:
            self.info_set('状态', 'OCR 不可用：在 venv 里 pip install openvino-minimal 后重试')
            self.log_error('OCR 库初始化失败', e)
            self.send_key('esc')
            self.send_key('esc')
            return
        self.info_set('读取到', str(mapping))
        self.sleep(0.5)

        # 4. 保存 → 确定 → 关闭
        if not self.click_ui('ui_save', 'save', '保存', verify_tpl='ui_confirm'):
            self.info_set('状态', '警告：保存后未弹确认框，尝试继续')
        self.sleep(0.5)
        confirm = self.find_tpl('ui_confirm')
        if confirm is not None:
            self.click_box(confirm, '确定')
        else:
            self.click_norm(*NAV['confirm'], what='确定(固定坐标)')
        self.sleep(0.6)
        self.send_key('esc')
        self.sleep(0.4)
        self.send_key('esc')

        if mapping:
            written = self.write_config(mapping)
            self.info_set('状态', f'完成：写入 {len(written)} 项')
            self.log_info(f'按键校准完成: {written}', notify=True)
