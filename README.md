# PIKTRA MONSTER 自动刷怪（基于 ok-script）

纯 CV 自动化：截屏 → 识别 → 模拟键鼠，不碰游戏内存。
底层框架换成 [ok-script](https://github.com/ok-oldking/ok-script)（Vibe Coding 自动化框架，
鸣潮 okww 等十几个上线项目同款），游戏逻辑从手搓版 piktra-bot 移植而来。
按 ok-script 许可要求，本项目在此提及并链接 ok-script 仓库。

## 框架接管了什么（对比手搓版）

| 层 | piktra-bot（手搓） | ok-script |
|---|---|---|
| 截屏 | mss + pygetwindow，前台 | WGC/BitBlt，支持后台截图 |
| 输入 | pyautogui，前台 | Pynput 前台 / PostMessage 后台（可试） |
| 模板匹配 | 裸 matchTemplate，无缩放 | COCO 标注管理 + 分辨率自动缩放 |
| OCR | 无 | 内置 onnxocr（含繁→简） |
| GUI | CLI + 热键 | Qt 桌面界面，配置项自动渲染 |
| 任务开关/调度 | 手写热键 | TriggerTask 开关 + 计划任务 |
| 打包分发 | 无 | PyAppify Windows 安装包 + 在线更新 |
| 调试 | 改码重启 | MCP：截图→跑任务→热重载 |

## 起步（Windows 游戏机）

```bat
cd piktra-ok
run.bat
```

或者手动（Windows cmd 不支持 `#` 行内注释，命令请整行照抄，别带任何后缀）：

```bat
cd piktra-ok
python -m venv .venv
.venv\Scripts\activate
python -c "import sys; print(sys.executable)"
python -m pip install --upgrade pip
pip install ok-opencv-minimal "ok-script[default,qt,ocr,adb]"
python main_debug.py
```

注意（Windows cmd 不支持 `#` 行内注释，命令请整行照抄，别带任何后缀）：

- 第 3 行必须输出 `...\piktra-ok\.venv\Scripts\python.exe`；不是它 = 没在 venv 里，停下排查，别装。
- ok-script 从不捆绑 OpenCV，必须单独装一个变体（官方模板用 `ok-opencv-minimal`，装不上可换 `opencv-python`）；Qt/OCR/ADB 在 extras 里，所以要 `[default,qt,ocr,adb]` 全套。
- ok-script 要求 Python ≥3.11，机器现有的 3.11 直接用；不要 `py -3.12`（没装 3.12 会报 No suitable Python runtime）。
- 若 activate 提示"系统找不到指定的路径"，说明上一步 venv 没建成，先解决 venv 再继续。

## 场景感知刷怪（v3）

- **地图校验**：OCR 小地图名（实测读出率 0.986，呼/哼混淆用「羊肠」子串匹配）→ 匹配 `src/maps/` 档案；**地图不符 → 任务冻结不动**
- **平台限定**：GUI 下拉选巡逻平台（全部/上层/中层/底层）；同层判定以玩家实时位置为锚 ±130px，**其他层的怪直接忽略**（"只刷能刷的怪"）
- **平台内巡逻**：无怪时在选定平台 x 边界内来回走，替代随机盲走
- **等级过滤（可选）**：`最高可刷等级` > 0 时 OCR 怪物名牌（"21 橙蘑菇"），超过不打
- 呼歌羊肠小道档案已建（平台 y 带 + 巡逻边界，按 shot1/7/8 实体真值标定）；**新地图 = 照 `src/maps/xiaodao.py` 加一个文件 + 注册一行，发新图截图即可量**

## FILL 清单

**已按 2026-12-30 实机截图与键位表（快捷键设定页）校准：**

- `windows.exe = msw.exe` ✓
- **22 项按键预填**（校准任务自动回填）：R=攻击、道具1-6、魔物1/2/3（F1/F2/F3 宠物槽）、Tab=替换球、Space=跳跃、↑↓←→、QWE=宠物技能、ASD=宠物大招。冲刺/捡起按玩家要求移除；喝药 = 「自动喝药」开关（默认关，启用后按道具1，药水槽位定下后再开）
- 血球锚点 + OCR 直读 `当前/上限` ✓（颜色回退按真值 89.5% 标定）
- 模板：mob_1/mob_2（橙蘑菇）、mob_3（石头人）、player（坐骑）、player_rope（挂绳）、rope（绳子）✓ 全部零误报
- 战斗模型已按你的说明落地：宠物战斗 / 技能轮换 / 拾荒 / 挂绳恢复；二段跳+攀绳原语已备好（phase 2 路线系统用）

**剩余可选：**

- 「按键校准」一次性任务（v2.1，全模板驱动）：GUI 点一下 → 自动 ☰菜单→选项→操作→变更 → OCR 重读键位 → 保存确定 → 写入配置。每步点击后验证界面、ESC 复位重试、异常兜底不卡死；OCR 缺包直接中止不盲点（换键位后跑这个，不用手填）
- `EVADE_COLOR`：怪物攻击前摇 telegraph 色（可选，不填只是不闪避）
- 低血量截图 → 微调颜色回退标定

**注意**：`player` 模板是坐骑形态；换坐骑/下坐骑作战时在模板管理页重截。模板按 1920×1080 截取，其他 16:9 分辨率自动缩放。

## MCP 开发循环（可选，最省事的调法）

ok-script 自带 MCP 服务，Codex / Claude Code 等本地编程代理可直连它截图、跑任务、热重载：

```bash
python -m ok mcp --config src.config:config
# 读 logs/mcp/connections/<pid>-<port>.json 拿 URL+token，接到代理的 MCP 客户端
```

或者走老路线：GUI 截图发到本对话，我改码，你热重载。

## 运行

GUI 里开「自动刷怪」开关即跑；GUI 关开关随时停。
日志、运行截图在 `logs/`、`screenshots/`。

**硬性条件：任务运行时游戏窗口不能最小化**（被其他窗口遮挡没问题）。
最小化 → WGC 截不出帧 → 任务卡在"排队中"不会执行；还原窗口即恢复。
一次性任务（按键校准等）点了没反应时，先检查游戏是否被最小化。

## 操作风险（事实）

MapleStory Worlds 按运营政策封 botting/macro（概率事件）；本项目纯 CV + 本地运行，
不注入、不读内存、不下来路不明的 exe。ok-script 许可要求提及链接，见文首。
