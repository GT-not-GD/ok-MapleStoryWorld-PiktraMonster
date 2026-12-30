"""地图档案注册表：地图别名 → 档案模块。新地图 = 新增一个 .py + 在 MAPS 注册。"""
from src.maps import xiaodao

MAPS = {
    '呼歌羊肠小道': xiaodao,
}


def match_map(ocr_text: str):
    """OCR 文字 → 匹配的档案模块；没匹配返回 None。用稳定子串别名。"""
    if not ocr_text:
        return None
    for name, mod in MAPS.items():
        for alias in mod.MAP_ALIASES:
            if alias in ocr_text:
                return mod
    return None
