import os

from ok import ConfigOption

version = "dev"
# GitHub Action 打包时自动改 version，不需要手动改

gui_config = {
    'type': 'qt',
    'window_size': {
        'width': 1200,
        'height': 800,
        'min_width': 600,
        'min_height': 450,
    },
}

# 全局热键配置（GUI 里可视化修改）
key_config_option = ConfigOption('游戏按键', {
    # 默认值 = 玩家当前改键（2026-12-30 快捷键设定页转录 + 校准任务自动回填）。
    '攻击键': 'r',
    '跳跃键': 'space',
    '上键': 'up',          # 攀绳/向上（箭头键不可改位，写死）
    '下键': 'down',
    '左移键': 'left',
    '右移键': 'right',
    '宠物技能1': 'q',
    '宠物技能2': 'w',
    '宠物技能3': 'e',
    '宠物大招1': 'a',
    '宠物大招2': 's',
    '宠物大招3': 'd',
    '道具1': '1',          # 道具栏 1-6；哪个是药水后续再定
    '道具2': '2',
    '道具3': '3',
    '道具4': '4',
    '道具5': '5',
    '道具6': '6',
    '魔物1': 'f1',         # 宠物槽位（F1/F2/F3）
    '魔物2': 'f2',
    '魔物3': 'f3',
}, description='游戏内按键（校准任务自动回填；方向键为固定值不回填）')

# 玩家名牌文字（外观无关定位的锚）：角色脚下黑色名牌上的名字。
# 外观（服装/宠物/发型）全可自定义会变，名牌永远跟着角色 —— 定位终极兜底。
# 注意：ConfigOption 第二参数必须是 dict（ok-script GlobalConfig 硬约束）
name_config_option = ConfigOption('玩家名字', {'玩家名字': 'GT'},
    description='你角色脚下名牌显示的名字（外观无关定位锚；改了名字就同步这里）')


def make_bottom_right_black(frame):
    """可选：截图时遮住右下角 UID，防止 OCR 干扰。PIKTRA 若无 UID 可删。"""
    try:
        height, width = frame.shape[:2]
        black_width = int(0.13 * width)
        black_height = int(0.025 * height)
        start_x = width - black_width
        start_y = height - black_height
        frame[start_y:height, start_x:width] = 0
        return frame
    except Exception as e:
        print(f'screenshot_processor error: {e}')
        return frame


config = {
    'debug': False,
    'gui': gui_config,
    'config_folder': 'configs',
    'global_configs': [key_config_option, name_config_option],
    'screenshot_processor': make_bottom_right_black,
    'gui_icon': 'icons/icon.png',
    'wait_until_before_delay': 0,
    'wait_until_check_delay': 0,
    'wait_until_settle_time': 0,
    'ocr': {
        'lib': 'onnxocr',
        'auto_simplify': True,   # 自动繁体转简体（PIKTRA 支持繁中/简中界面，有用）
        'params': {
            'use_openvino': True,
        }
    },
    'windows': {  # Windows 客户端：MapleStory Worlds
        # 2026-12-30 实机确认：任务管理器显示进程为 msw.exe
        'exe': ['msw.exe'],
        'interaction': ['Pynput', 'PostMessage'],  # Pynput 前台模拟（已验证路线）；PostMessage 后台备选
        'capture_method': ['WGC', 'BitBlt_RenderFull', 'BitBlt'],  # 优先 WGC（支持后台截图）
        'check_hdr': False,
        'force_no_hdr': False,
        'require_bg': False,
    },
    'start_timeout': 120,
    'supported_resolution': {
        'ratio': '16:9',
        'min_size': (1280, 720),
        'resize_to': [(2560, 1440), (1920, 1080), (1600, 900), (1280, 720)],
    },
    'links': {
        'default': {
            # ok-script 许可要求：使用它的项目至少一处提及并链接 ok-script
            'github': 'https://github.com/ok-oldking/ok-script',
            'faq': 'https://ok-script.com/en/docs/',
        }
    },
    'screenshots_folder': 'screenshots',
    'gui_title': 'PIKTRA 自动刷怪',
    'template_matching': {
        # COCO 标注管理怪物模板；debug 模式运行后自动切图瘦身
        'coco_feature_json': os.path.join('assets', 'coco_annotations.json'),
        'default_horizontal_variance': 0.002,
        'default_vertical_variance': 0.002,
        'default_threshold': 0.8,
    },
    'version': version,
    'trigger_tasks': [  # GUI 里可开/关的常驻任务
        ['src.tasks.PiktraGrindTask', 'PiktraGrindTask'],
    ],
    'onetime_tasks': [  # 点击即跑的一次性任务
        ['src.tasks.KeybindCalibrationTask', 'KeybindCalibrationTask'],
        ['src.tasks.MapSurveyTask', 'MapSurveyTask'],
        ['src.tasks.AutoExploreTask', 'AutoExploreTask'],
        ['ok', 'DiagnosisTask'],
    ],
}
