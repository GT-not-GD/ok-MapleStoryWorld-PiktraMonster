"""启动清理 — 每次启动自动删除过期/陈旧产物（玩家 2026-12-30 要求）。

清理清单：
  1. assets/templates/    旧模板（COCO 加载器会自动重建，防串版本）
  2. cache/ debug/ dist/  运行/构建残留
  3. maps_learned/unknown.json  别名 OCR 失败产生的垃圾存档（不碰有名字的地图！）
  4. configs/游戏按键.json 键名修复：'下 键'→'下键'（去空格），删除不在当前
     键位表里的历史键（喝药键/冲刺键/捡起键/替换球键等旧版本遗留）
  5. screenshots/ logs/   7 天前的旧截图与日志
在 main.py / main_debug.py 里、ok.OK(config) 初始化之前调用。
"""
import json
import os
import shutil
import time

KEEP_DAYS = 7

STALE_DIRS = (
    os.path.join('assets', 'templates'),
    'debug',
    'dist',
    # 注意：cache/ 不能删 —— 里面是 openvino OCR 模型缓存，
    # 删了每次启动都要重编译模型（OCR 初始化 1.5s → 明显变慢）
)

STALE_FILES = (
    os.path.join('maps_learned', 'unknown.json'),
)


def _prune_old_files(root, keep_days, exts=('.png', '.jpg', '.log', '.txt')):
    """删除 root 下超过 keep_days 的文件（递归）。返回删除数。"""
    n = 0
    cutoff = time.time() - keep_days * 86400
    for dirpath, _dirs, files in os.walk(root):
        for fn in files:
            if not fn.lower().endswith(exts):
                continue
            p = os.path.join(dirpath, fn)
            try:
                if os.path.getmtime(p) < cutoff:
                    os.remove(p)
                    n += 1
            except OSError:
                pass
    return n


def _fix_key_config(key_schema):
    """游戏按键.json：键名去空格归一化 + 删除不在当前键位表的旧键。
    返回 (修复的键列表, 删除的键列表)。"""
    path = os.path.join('configs', '游戏按键.json')
    if not os.path.exists(path):
        return [], []
    try:
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return [], []
    except Exception:
        return [], []
    fixed, removed, out = [], [], {}
    schema = set(key_schema)
    for k, v in data.items():
        kk = str(k).replace(' ', '').replace('\u3000', '')
        if kk in schema:
            if kk != k:
                fixed.append(f'{k}→{kk}')
            out[kk] = v
        else:
            removed.append(k)
    if fixed or removed:
        try:
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(out, f, ensure_ascii=False, indent=2)
        except Exception:
            pass
    return fixed, removed


def cleanup_workspace(key_schema=(), keep_days=KEEP_DAYS, verbose=True):
    lines = []
    # 1+2. 陈旧目录
    for d in STALE_DIRS:
        if os.path.isdir(d):
            shutil.rmtree(d, ignore_errors=True)
            lines.append(f'删除目录 {d}/')
    # 3. 垃圾存档
    for f in STALE_FILES:
        if os.path.isfile(f):
            try:
                os.remove(f)
                lines.append(f'删除文件 {f}')
            except OSError:
                pass
    # 4. 键位配置修复/清理
    fixed, removed = _fix_key_config(key_schema)
    if fixed:
        lines.append(f'修复键名: {", ".join(fixed)}')
    if removed:
        lines.append(f'清理旧键: {", ".join(removed)}')
    # 5. 旧截图/日志
    for root in ('screenshots', 'logs'):
        if os.path.isdir(root):
            n = _prune_old_files(root, keep_days)
            if n:
                lines.append(f'清理 {root}/ 过期文件 {n} 个')
    if lines and verbose:
        print('[cleanup] 启动清理: ' + '; '.join(lines))
    return lines
