"""PIKTRA MONSTER 自动刷怪任务 v3 — 场景感知的平台限定巡逻刷怪。

架构（玩家 2026-12-30 需求）：
1. 场景识别：OCR 小地图名 → 匹配地图档案（src/maps/），不匹配则冻结不动。
2. 平台选择：GUI 下拉选巡逻平台；同层判定以玩家实时位置为锚（±SAME_BAND_PX），
   其他层的怪直接忽略 —— "只刷能刷的怪"。
3. 平台内巡逻：无怪时在选定平台的 x 边界内来回走，替代随机盲走。
4. 战斗循环：攻击+技能轮换 → 喝药（OCR 直读血球数字优先）→ 挂绳恢复。

框架已接管：截屏、窗口定位、键鼠模拟、模板匹配、GUI、日志。
v4（2026-12-30）：接入「自动建图」学到的地图（maps_learned/<别名>.json）：
  - 定位 = 平台带(y_screen) + 墙/绳锚点(x 世界坐标)——不用思考精准定位
  - 换层：本层无怪超时 → BFS 寻路 → 走位/爬绳/下溜/跳跃 自动执行
  - 未建图的地图自动回退 v3 同层逻辑（巡逻平台下拉照常生效）
"""
import re
import time

from ok import TriggerTask

from src.maps import match_map
from src.maps.xiaodao import (
    MINIMAP_NAME_HEIGHT, MINIMAP_NAME_ROI, PLATFORM_ORDER, PLATFORMS, SAME_BAND_PX)
from src.nav import learned
from src.nav.moves import MovesMixin

# ===== 已校准（可微调）=====
HP_ORB_BOX = (0.479, 0.875, 0.521, 0.944)   # 血球区域（UI 固定）
HP_OCR_BOX = (0.470, 0.858, 0.532, 0.952)   # 血球数字 OCR 区域
HP_FILLED_COLOR = {'b': (25, 120), 'g': (25, 115), 'r': (170, 255)}  # 血球充能色 BGR
HP_CAL = 0.546                              # 截图实测占比 @ 真实 89.5%
HP_OCR_INTERVAL = 1.0

MOB_TPLS = ('mob_1', 'mob_2', 'mob_3', 'mob_4')
PLAYER_TPL = 'player'
PLAYER_ROPE_TPL = 'player_rope'

# ===== FILL: 可选 =====
EVADE_COLOR = {'b': ('FILL', 'FILL'), 'g': ('FILL', 'FILL'), 'r': ('FILL', 'FILL')}
EVADE_BOX = (0.3, 0.2, 0.7, 0.7)

_NUM_RE = re.compile(r'(\d+)\s*/\s*(\d+)')
_DIGIT_RE = re.compile(r'\d+')
_MAP_CHECK_INTERVAL = 3.0
_LEVEL_CACHE_TTL = 2.0


def _is_fill(v):
    return 'FILL' in str(v)


class PiktraGrindTask(TriggerTask, MovesMixin):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = '自动刷怪'
        self.description = 'PIKTRA 图导航刷怪：地图校验→同层找怪→走位→攻击+技能→无怪换层（学到的地图）'
        self.default_config.update({
            '巡逻平台': '门口',   # 玩家默认站位（房屋前平台）
            '自动喝药': False,    # 玩家要求暂不启用；启用后按「道具1」
            '最高可刷等级': 0,    # 0=不过滤；>0 时 OCR 怪物名牌等级
            '血量告警比': 0.4,
            '闪避触发占比': 0.02,
            '攻击间隔秒': 0.4,
            '技能轮换间隔秒': 2.0,
            '使用大招': False,
            '走位步长秒': 0.18,
            '无怪换层秒': 15,     # 学到地图后：本层无怪超过 N 秒 → 换下一层
        })
        self.config_description.update({
            '巡逻平台': '只在本平台内移动与攻击；有学到的地图且选「全部(本图)」时无怪自动换层',
            '自动喝药': '血量低于「血量告警比」时按道具1（药水放道具栏1号位后再启用）',
            '最高可刷等级': '怪物名牌等级超过此值不打；0=关闭过滤',
            '血量告警比': '血球剩余低于该比例时触发喝药（需开启自动喝药）',
            '闪避触发占比': '前摇 telegraph 颜色占比超过该值时跳跃（需先填 EVADE_COLOR）',
            '技能轮换间隔秒': '每隔几秒轮按一个宠物技能（Q/W/E）',
            '使用大招': '开启后轮按宠物大招（A/S/D）',
            '无怪换层秒': '本层无怪超过该秒数 → 按学到的地图换层（0=不换层）',
        })
        self.config_type.update({
            '巡逻平台': {'type': 'drop_down', 'options': ['全部(本图)', *PLATFORM_ORDER]},
        })
        self._last_ocr = 0.0
        self._hp_cache = -1.0
        self._last_skill = 0.0
        self._skill_idx = 0
        self._ult_idx = 0
        self._map_ok = None          # None=未验证 / True=匹配 / False=不匹配
        self._last_map_check = 0.0
        self._patrol_dir = 1
        self._level_cache = {}       # (round(x),round(y)) -> (time, level or -1)
        self._nav = None             # 学到的地图 dict（load 后非 None）
        self._cam = [0.0, 0.0]       # MovesMixin 世界追踪（锚定后生效）
        self._cam_conf = 0.0
        self._prev_frame = None
        self._cur_band_id = None
        self._band_visits = {}       # band_id -> ts
        self._no_mob_since = None
        self._route_busy = False
        self.info_set('状态', '待机')

    # ---------- 视觉 ----------

    def _find(self, name):
        try:
            boxes = self.find_feature(name)
        except ValueError:
            return None
        return boxes[0] if boxes else None

    def nearest_mob(self, player):
        """同层判定：以玩家中心 y 为锚 ±SAME_BAND_PX（怪是移动目标：
        搜索窗用 y 带限制代替默认 ±4px 标注窗）；可选等级过滤。返回可打的最近怪。"""
        best, best_d = None, 1e9
        y1, y2 = 0.0, 1.0
        if player is not None:
            cy = player.center()[1]
            y1 = max(0.0, (cy - SAME_BAND_PX - 90) / self.height)
            y2 = min(1.0, (cy + SAME_BAND_PX + 90) / self.height)
        elif self._platform != '全部(本图)' and self._platform in PLATFORMS:
            lo, hi = PLATFORMS[self._platform]['y_band']
            y1 = max(0.0, (lo - 80) / self.height)
            y2 = min(1.0, (hi + 80) / self.height)
        use_band = y2 - y1 > 0.02
        for name in MOB_TPLS:
            try:
                if use_band:
                    boxes = self.find_feature(name, x=0.0, y=y1, to_x=1.0, to_y=y2)
                else:
                    boxes = self.find_feature(name, horizontal_variance=1.0,
                                              vertical_variance=1.0)
            except ValueError:
                continue
            except Exception as e:
                self.log_error(f'find {name}', e)
                continue
            for b in boxes or []:
                cy = b.center()[1]
                if player is not None:
                    if abs(cy - player.center()[1]) > SAME_BAND_PX:
                        continue
                elif self._platform != '全部(本图)':
                    band = PLATFORMS[self._platform]['y_band']
                    if not (band[0] <= cy <= band[1]):
                        continue
                cap = int(self.config['最高可刷等级'])
                if cap > 0:
                    lv = self.mob_level(b)
                    if lv is not None and lv > cap:
                        self.info_set('状态', f'跳过 Lv{lv} 怪（上限 {cap}）')
                        continue
                d = abs(b.center()[0] - self.width / 2)
                if d < best_d:
                    best, best_d = b, d
        return best

    def mob_level(self, mob):
        """OCR 怪物名牌等级（名牌在怪 bbox 上方）；2s 缓存。读不到返回 None。"""
        key = (round(mob.x / 40), round(mob.y / 40))
        now = time.time()
        if key in self._level_cache and now - self._level_cache[key][0] < _LEVEL_CACHE_TTL:
            return self._level_cache[key][1]
        y1 = mob.y - 62
        box = (max(0, mob.x - 20) / self.width, max(0, y1) / self.height,
               min(self.width, mob.x + mob.width + 20) / self.width,
               max(0, y1 + 40) / self.height)
        level = None
        try:
            boxes = self.ocr(*box, match=_DIGIT_RE)
            for b in boxes or []:
                t = getattr(b, 'name', '') or ''
                m = _DIGIT_RE.search(t)
                if m:
                    level = int(m.group())
                    break
        except Exception as e:
            self.log_error('mob level ocr', e)
        self._level_cache[key] = (now, level)
        return level

    def on_rope(self):
        try:
            boxes = self.find_feature(PLAYER_ROPE_TPL, horizontal_variance=1.0,
                                      vertical_variance=1.0)
        except Exception:
            return False
        return bool(boxes)

    def hp_ratio(self) -> float:
        now = time.time()
        if now - self._last_ocr >= HP_OCR_INTERVAL:
            self._last_ocr = now
            self._hp_cache = self._hp_by_ocr()
        if self._hp_cache >= 0:
            return self._hp_cache
        box = self.box_of_screen(*HP_ORB_BOX)
        return min(1.0, self.calculate_color_percentage(HP_FILLED_COLOR, box) / HP_CAL)

    def _hp_by_ocr(self) -> float:
        try:
            boxes = self.ocr(*HP_OCR_BOX, match=_DIGIT_RE)
            texts = [b.name for b in boxes if getattr(b, 'name', '')]
        except Exception as e:
            self.log_error('hp ocr', e)
            return -1.0
        joined = ' '.join(texts)
        m = _NUM_RE.search(joined)
        if m:
            cur, mx = int(m.group(1)), int(m.group(2))
        else:
            nums = _DIGIT_RE.findall(joined)
            if len(nums) < 2:
                return -1.0
            cur, mx = int(nums[-2]), int(nums[-1])
        if mx <= 0 or cur > mx * 1.2:
            return -1.0
        return max(0.0, min(1.0, cur / mx))

    def evade_telegraph(self) -> float:
        if _is_fill(EVADE_COLOR):
            return 0.0
        return self.calculate_color_percentage(EVADE_COLOR, self.box_of_screen(*EVADE_BOX))

    # ---------- 地图校验 ----------

    def check_map(self):
        """节流 OCR 小地图名 → 匹配地图档案。返回 'ok' / 'mismatch' / 'unknown'。"""
        now = time.time()
        if now - self._last_map_check < _MAP_CHECK_INTERVAL:
            return 'ok' if self._map_ok else ('mismatch' if self._map_ok is False else 'unknown')
        self._last_map_check = now
        try:
            boxes = self.ocr(*MINIMAP_NAME_ROI, target_height=MINIMAP_NAME_HEIGHT)
            text = ' '.join(getattr(b, 'name', '') or '' for b in boxes or [])
        except Exception as e:
            self.log_error('map ocr', e)
            return 'ok' if self._map_ok else 'unknown'
        mod = match_map(text)
        if mod is not None:
            self._map_ok = True
            self.info_set('地图', mod.__name__.split('.')[-1])
            return 'ok'
        if text.strip():
            self._map_ok = False
            self.info_set('地图', text.strip()[:12])
            return 'mismatch'
        return 'ok' if self._map_ok else 'unknown'   # OCR 没读到：保持原状态

    # ---------- 动作 ----------

    def press(self, key, down_time=0.05):
        cfg = self.get_global_config('游戏按键')
        value = str(cfg.get(key, 'FILL'))
        if 'FILL' in value or not value:
            self.info_set('状态', f'FILL: 全局配置 [{key}] 未填')
            self.sleep(1)
            return False
        self.send_key(value, down_time=down_time)
        return True

    def walk_toward(self, box, step):
        target = box.center()[0]
        direction = '右移键' if target > self.width / 2 else '左移键'
        self.press(direction, down_time=step)

    def patrol(self, player):
        """平台内来回巡逻。返回是否走了（False=在原地等）。"""
        name = self._platform
        if name == '全部(本图)' or name not in PLATFORMS:
            self.press(self._patrol_dir > 0 and '右移键' or '左移键', down_time=self.config['走位步长秒'])
            self._patrol_dir *= -1
            return True
        x1, x2 = PLATFORMS[name]['patrol_x']
        px1, px2 = x1 * self.width, x2 * self.width
        px = player.center()[0] if player is not None else (px1 + px2) / 2
        margin = 60
        if px <= px1 + margin:
            self._patrol_dir = 1
        elif px >= px2 - margin:
            self._patrol_dir = -1
        self.press(self._patrol_dir > 0 and '右移键' or '左移键', down_time=self.config['走位步长秒'])
        return True

    # ---------- 垂直移动原语（phase 3 路线系统用） ----------

    def double_jump(self, direction_key=None, rise_hold=0.12):
        self.press('跳跃键', down_time=0.03)
        self.sleep(0.06)
        self.press('跳跃键', down_time=0.03)
        if direction_key:
            self.press(direction_key, down_time=rise_hold)

    def climb_rope(self, hold=0.8):
        self.info_set('状态', '攀绳')
        self.press('上键', down_time=hold)

    def drop_down(self, direction_key, hold=0.3):
        self.press('跳跃键', down_time=0.05)
        self.press(direction_key, down_time=hold)

    # ---------- v4 学到的地图导航 ----------

    def _nav_load(self):
        """地图匹配成功后加载 maps_learned/<别名>.json（没有就回退 v3）。"""
        self._nav_tried = True
        try:
            boxes = self.ocr(*MINIMAP_NAME_ROI, target_height=MINIMAP_NAME_HEIGHT)
            text = ' '.join(getattr(b, 'name', '') or '' for b in boxes or [])
        except Exception as e:
            self.log_error('nav map ocr', e)
            return
        mod = match_map(text)
        if mod is None:
            return
        alias = mod.MAP_ALIASES[0]
        import os
        path = learned.learned_path(alias)
        if not os.path.exists(path):
            self.log_info(f'{alias} 还没有学到的地图（跑一次「自动建图」即可）— v3 同层模式')
            return
        self._nav = learned.load(path)
        n_plat = len(self._nav['platforms'])
        n_rope = len(self._nav['ropes'])
        self.log_info(f'加载学到的地图 {alias}: {n_plat}平台/{n_rope}绳/{len(self._nav["edges"])}边',
                      notify=True)
        # 手动档案平台名 → 学到的带 id（按 y_screen 就近）
        self._name2band = {}
        if alias == '羊肠':
            for name, prof in PLATFORMS.items():
                center = sum(prof['y_band']) / 2.0
                bid = learned.find_band_screen(self._nav, center, tol=110)
                if bid:
                    self._name2band[name] = bid
        self.info_set('建图', f'{n_plat}平台/{n_rope}绳')

    def _update_cur_band(self, player):
        if not self._nav:
            return None
        if player is not None:
            bid = learned.find_band_screen(self._nav, self.foot_of(player))
        else:
            # 模板全失效（换装/遮挡）→ 小地图标记绝对定位（外观无关）
            mm = getattr(self, '_last_mm', None)
            pos = learned.mm_to_world(self._nav, *mm) if mm else None
            bid = learned.find_band(self._nav, pos[1]) if pos else None
        if bid and bid != self._cur_band_id:
            self._cur_band_id = bid
            self._band_visits[bid] = time.time()
            self.info_set('所在层', bid)
        return bid

    def _anchor_y_from_band(self):
        """cam_y 锚定：当前带世界 y - 屏幕脚底 y。"""
        player = self.player()
        if player is None or not self._nav or not self._cur_band_id:
            return
        b = learned.band(self._nav, self._cur_band_id)
        if b:
            self._cam[1] = b['y'] - self.foot_of(player)

    def _ensure_anchor(self):
        """定位：绳锚（x）优先，失败撞墙锚（x）；y 用当前带补。"""
        if self.anchor_rope() is not None:
            self._anchor_y_from_band()
            return True
        b = learned.band(self._nav, self._cur_band_id) if self._cur_band_id else None
        if b and self.anchor_wall(b) is not None:
            self._anchor_y_from_band()
            return True
        return False

    def _execute_route(self, route, target_id):
        """执行 plan_route 的动作序列。全做完且落点带=target 才算成功。"""
        self._route_busy = True
        try:
            for act in route:
                do = act['do']
                if do == 'walk_world':
                    if not self._ensure_anchor():
                        self.log_info('路线中断：无法锚定位置')
                        return False
                    if self.walk_world(act['x'], tol=act.get('tol', 45)) is None:
                        return False
                elif do == 'walk_off':
                    if not self._ensure_anchor():
                        return False
                    sign = act.get('dir') or 1
                    self.walk_feedback(sign, lambda c: (len(c['foot']) > 4
                                                        and c['foot'][-1] - c['foot'][0] > 60),
                                       timeout=6.0)
                    if self.wait_landed() is None:
                        return False
                elif do == 'climb_rope':
                    rope = learned.rope_by_id(self._nav, act.get('rope'))
                    if rope is None or self.walk_world(rope['x'], tol=35) is None:
                        return False
                    if not (self.grab_rope() or self.grab_rope()):
                        self.log_info(f"绳 {rope['id']} 抓取失败")
                        return False
                    if not self.climb_to_top():
                        self.hold_key('下键', 0.8)
                        self.wait_landed()
                        return False
                    tb = learned.band(self._nav, target_id)
                    sign = 1 if (tb and tb['x1'] + tb['x0']) / 2 > rope['x'] else -1
                    if self.dismount(sign) is None:
                        return False
                elif do == 'rope_down':
                    rope = learned.rope_by_id(self._nav, act.get('rope'))
                    if rope is None or self.walk_world(rope['x'], tol=45) is None:
                        return False
                    if not self.rope_slide_down():
                        self.log_info(f"绳 {rope['id']} 下溜失败")
                        return False
                elif do == 'jump_up':
                    if self.walk_world(act['x'], tol=55) is None:
                        return False
                    d = act.get('dir') or 0
                    dkey = ('右移键' if d > 0 else '左移键') if d else None
                    self.double_jump(dkey, rise_hold=0.1)
                    if self.wait_landed(timeout=3.0) is None:
                        return False
                self.sleep(0.1)
            # 终检
            player = self.player()
            bid = self._update_cur_band(player) if player else None
            return bid == target_id
        finally:
            self._route_busy = False

    def _rotate_band(self, player):
        """本层无怪超时 → BFS 换层刷怪。"""
        timeout = float(self.config['无怪换层秒'])
        now = time.time()
        if timeout <= 0:
            return
        if self._no_mob_since is None:
            self._no_mob_since = now
            return
        if now - self._no_mob_since < timeout:
            return
        if self._cur_band_id is None:
            return
        # 选目标：除当前带外最久没去过的（弱带=1-2 帧误检，不作为目的地）
        cands = [p['id'] for p in self._nav['platforms']
                 if p['id'] != self._cur_band_id and p.get('samples', 1) >= 3]
        if not cands:
            return
        target = min(cands, key=lambda i: self._band_visits.get(i, 0.0))
        route = learned.plan_route(self._nav, self._cur_band_id, target)
        if not route:
            self._band_visits[target] = now   # 不可达标记，防止反复撞
            self._no_mob_since = now
            self.log_info(f'{self._cur_band_id}→{target} 不可达（边太少？重跑自动建图）')
            return
        self.info_set('状态', f'换层 {self._cur_band_id}→{target}')
        self.log_info(f'换层路线: {" → ".join(str(a) for a in route)}')
        ok = self._execute_route(route, target)
        self._no_mob_since = time.time()
        if ok:
            self.log_info(f'已到 {target}，继续刷怪')
        else:
            self.log_info(f'换层失败，留在当前层')

    # ---------- 主循环 ----------

    def run(self):
        self.log_info('自动刷怪启动', notify=True)
        self.info_set('状态', '运行中')
        self._platform = str(self.config['巡逻平台'])
        self._nav = None
        self._nav_tried = False
        self._name2band = {}
        self.cam_init()
        last_attack = 0.0
        while True:  # GUI 关闭开关 → self.sleep 抛 TaskDisabledException 退出
            # 1. 地图校验：不匹配 → 冻结
            map_state = self.check_map()
            if map_state == 'mismatch':
                self.info_set('状态', '地图不匹配 — 冻结（去任务管理把地图名截图发对话）')
                self.sleep(1.0)
                continue
            if map_state == 'ok' and not self._nav_tried:
                self._nav_load()

            # 2. 玩家定位（外观鲁棒级联）→ 挂绳恢复
            player = self.player_any()
            if player is not None and getattr(player, 'name', '') == 'player_rope':
                self.info_set('状态', '挂绳→下绳')
                self.press('下键', down_time=0.5)
                self.sleep(0.3)
                continue

            # 3. 喝药（默认关：药水槽位定下后再启用；启用后按道具1）
            hp = self.hp_ratio()
            self.info_set('血量', f'{hp:.0%}' if hp >= 0 else '识别中')
            if (hp >= 0 and hp < self.config['血量告警比']
                    and self.config['自动喝药']):
                self.info_set('状态', '喝药')
                self.press('道具1')
                self.sleep(0.4)
                continue

            # 4. 闪避（可选）
            if self.evade_telegraph() > self.config['闪避触发占比']:
                self.info_set('状态', '闪避')
                self.press('跳跃键', down_time=0.08)
                self.sleep(0.25)
                continue

            # 5. 找怪（同层过滤）→ 攻击 / 巡逻 / 换层（player 已在步骤 2 定位）
            if self._nav:
                self._update_cur_band(player)
            mob = self.nearest_mob(player)
            now = time.time()
            if mob is not None:
                self._no_mob_since = None
                self.info_set('状态', '攻击')
                self.walk_toward(mob, self.config['走位步长秒'])
                if now - last_attack >= self.config['攻击间隔秒']:
                    self.press('攻击键')
                    last_attack = now
                if now - self._last_skill >= self.config['技能轮换间隔秒']:
                    self._last_skill = now
                    self._skill_idx = (self._skill_idx + 1) % 3
                    self.press(f'宠物技能{self._skill_idx + 1}')
                if self.config['使用大招'] and now - self._last_skill >= 1.0 and now % 6 < 0.2:
                    self._ult_idx = (self._ult_idx + 1) % 3
                    self.press(f'宠物大招{self._ult_idx + 1}')
            elif (self._nav and self._route_busy is False
                  and str(self.config['巡逻平台']) == '全部(本图)'):
                # v4：无怪换层（学到的地图 + 全图模式）
                self.info_set('状态', '无怪 — 换层评估')
                self._rotate_band(player)
            else:
                self.info_set('状态', f'巡逻[{self._platform}]')
                self.patrol(player)
            self.sleep(0.05)
