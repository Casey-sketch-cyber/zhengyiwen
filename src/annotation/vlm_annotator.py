"""T3 双图提示 VLM 语义角色标注工具与 OCR 字号估计模块。

核心功能：
1. 生成双图视觉提示：图 1 为带高亮红框（加白边轮廓）的全屏上下文图，图 2 为带上下文边距的局部放大裁剪图；
2. 构造确定性、零歧义的 7 类语义角色分类提示词，并提供严格 JSON / 角色名解析器；
3. 基于 UEyes 呈现视口（1920×1200，39.4 px/deg）的 OCR 文字框字号代理估计。
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from src.annotation.benchmark_prep import ROLES_7

ROLE_SET: frozenset[str] = frozenset(ROLES_7)

# 常见别名/大小写容错映射（仅映射明确同义写法，无法识别则返回 None 记为解析失败）
_ROLE_ALIASES: dict[str, str] = {
    "heading_title": "heading_title",
    "heading": "heading_title",
    "title": "heading_title",
    "body_text": "body_text",
    "text": "body_text",
    "statictext": "body_text",
    "paragraph": "body_text",
    "button_cta": "button_cta",
    "button": "button_cta",
    "cta": "button_cta",
    "text button": "button_cta",
    "navigation": "navigation",
    "nav": "navigation",
    "toolbar": "navigation",
    "menu": "navigation",
    "input_control": "input_control",
    "input": "input_control",
    "form": "input_control",
    "icon": "icon",
    "logo": "icon",
    "image_media": "image_media",
    "image": "image_media",
    "media": "image_media",
    "photo": "image_media",
}

ROLE_LETTER_MAP: dict[str, str] = {
    "A": "heading_title",
    "B": "body_text",
    "C": "button_cta",
    "D": "navigation",
    "E": "input_control",
    "F": "icon",
    "G": "image_media",
}

ROLE_3_LETTER_MAP: dict[str, str] = {
    "A": "text",
    "B": "interactive_control",
    "C": "visual_media",
}

_ROLE_3_ALIASES: dict[str, str] = {
    "text": "text",
    "heading_title": "text",
    "body_text": "text",
    "interactive_control": "interactive_control",
    "interactive": "interactive_control",
    "button_cta": "interactive_control",
    "input_control": "interactive_control",
    "navigation": "interactive_control",
    "visual_media": "visual_media",
    "visual": "visual_media",
    "icon": "visual_media",
    "image_media": "visual_media",
}


def resize_keep_aspect(
    img: Image.Image,
    max_side: int = 560,
    min_side: int | None = None,
) -> tuple[Image.Image, float]:
    """保持纵横比缩放图像，返回 `(resized_img, scale_factor)`。"""
    w, h = img.size
    if w <= 0 or h <= 0:
        raise ValueError(f"无效图像尺寸: {(w, h)}")
    scale = 1.0
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
    elif min_side is not None and min(w, h) < min_side:
        scale = min(min_side / float(min(w, h)), max_side / float(max(w, h)))
    new_w = max(28, int(round(w * scale)))
    new_h = max(28, int(round(h * scale)))
    if new_w == w and new_h == h:
        return img.copy(), 1.0
    resample = Image.Resampling.LANCZOS if scale < 1.0 else Image.Resampling.BICUBIC
    return img.resize((new_w, new_h), resample=resample), float(new_w / w)


def build_dual_images(
    img: Image.Image,
    box: tuple[float, float, float, float] | list[float],
    full_max_side: int = 448,
    crop_max_side: int = 224,
    crop_min_side: int = 96,
    crop_margin_ratio: float = 0.45,
) -> tuple[Image.Image, Image.Image]:
    """构造双图提示：图 1（全屏上下文 + 外扩红框）与图 2（宽边距局部放大图 + 外扩细红框）。

    红框刻意向外偏移 2–3 px，避免遮盖输入框下划线、按钮描边等关键视觉线索。
    """
    rgb = img.convert("RGB")
    w, h = rgb.size
    x1 = float(np.clip(box[0], 0.0, w - 1))
    y1 = float(np.clip(box[1], 0.0, h - 1))
    x2 = float(np.clip(box[2], x1 + 1.0, w))
    y2 = float(np.clip(box[3], y1 + 1.0, h))

    # 图 1：先缩放到目标上限再外扩画红框
    full_img, _ = resize_keep_aspect(rgb, max_side=full_max_side)
    fw, fh = full_img.size
    sx = fw / float(w)
    sy = fh / float(h)
    pad_f = 2.0
    fx1 = max(0.0, x1 * sx - pad_f)
    fy1 = max(0.0, y1 * sy - pad_f)
    fx2 = min(fw - 1.0, x2 * sx + pad_f)
    fy2 = min(fh - 1.0, y2 * sy + pad_f)
    draw_f = ImageDraw.Draw(full_img)
    lw = max(2, int(round(min(fw, fh) * 0.006)))
    draw_f.rectangle(
        [max(0.0, fx1 - 1), max(0.0, fy1 - 1), min(fw - 1.0, fx2 + 1), min(fh - 1.0, fy2 + 1)],
        outline=(255, 255, 255),
        width=lw + 2,
    )
    draw_f.rectangle([fx1, fy1, fx2, fy2], outline=(255, 0, 0), width=lw)

    # 图 2：宽上下文边距裁剪（保留上方浮动标签、输入框下划线、相邻标签页），红框外扩 3 px 不压边
    bw = x2 - x1
    bh = y2 - y1
    mx = float(np.clip(bw * crop_margin_ratio, 28.0, 96.0))
    my = float(np.clip(bh * crop_margin_ratio, 28.0, 96.0))
    cx1 = max(0, int(np.floor(x1 - mx)))
    cy1 = max(0, int(np.floor(y1 - my)))
    cx2 = min(w, int(np.ceil(x2 + mx)))
    cy2 = min(h, int(np.ceil(y2 + my)))
    crop_raw = rgb.crop((cx1, cy1, max(cx1 + 1, cx2), max(cy1 + 1, cy2)))
    crop_img, _ = resize_keep_aspect(crop_raw, max_side=crop_max_side, min_side=crop_min_side)
    cw, ch = crop_img.size
    csx = cw / float(max(1, cx2 - cx1))
    csy = ch / float(max(1, cy2 - cy1))
    pad_c = 3.0
    rx1 = max(0.0, (x1 - cx1) * csx - pad_c)
    ry1 = max(0.0, (y1 - cy1) * csy - pad_c)
    rx2 = min(cw - 1.0, (x2 - cx1) * csx + pad_c)
    ry2 = min(ch - 1.0, (y2 - cy1) * csy + pad_c)
    draw_c = ImageDraw.Draw(crop_img)
    draw_c.rectangle([rx1, ry1, rx2, ry2], outline=(255, 0, 0), width=2)
    return full_img, crop_img


def build_role_prompt_texts(
    box: tuple[float, float, float, float] | list[float],
    img_w: int,
    img_h: int,
    output_format: str = "letter",
) -> tuple[str, str]:
    """构造严谨、含清晰边界区分规则的系统与用户提示文本（仅使用基准和 UEyes 均可得的几何坐标）。

    `output_format="letter"` 要求输出单个选项字母 A–G（支持单次前向精确 logit 打分与零解析错误）；
    `output_format="json"` 要求输出严格 JSON `{"role": "<label>"}`。
    """
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    cx = ((x1 + x2) * 0.5) / max(1.0, float(img_w))
    cy = ((y1 + y2) * 0.5) / max(1.0, float(img_h))
    rw = (x2 - x1) / max(1.0, float(img_w))
    rh = (y2 - y1) / max(1.0, float(img_h))

    role_defs = (
        "A. heading_title: Prominent page, screen, section, card, article, or poster title/heading "
        "text (larger or bolder header introducing content, even if clickable as an article headline; "
        "NOT a filled/bordered button).\n"
        "B. body_text: Regular text, paragraph, description, list item text, caption, date/time, "
        "price, static label, or plain inline text hyperlink WITHOUT a button box/fill.\n"
        "C. button_cta: Clickable action button or CTA control with a visible button fill/border OR "
        "an explicit short action command (OK, Cancel, Save, Skip, Next, Sign In, Log In, Buy, "
        "Submit, Allow, Close, Search, Continue) or mobile tab button. Do NOT label plain text "
        "hyperlinks, article headlines, or icon-only glyphs without text as button_cta.\n"
        "D. navigation: Navigation bars/containers (top toolbar, bottom nav bar, tab strip, drawer "
        "menu, breadcrumb), pagination/carousel dot indicators, or top/sidebar site menu items.\n"
        "E. input_control: Interactive form input or state widget: text entry field (including "
        "underlined Material Design inputs with placeholder/entered text and a small label above), "
        "search box, checkbox, radio button, toggle switch, slider, dropdown, stepper, or date picker.\n"
        "F. icon: Small, compact, simple UI graphical symbol or vector glyph with NO body text "
        "(back arrow, hamburger menu, magnifying glass, close X, star, heart, share, gear, social "
        "glyph — even when clickable).\n"
        "G. image_media: Photograph, portrait/avatar, product thumbnail, colorful illustration, "
        "graphic artwork/flag, logo banner, ad image, map view, or video preview (photographic, "
        "detailed, or larger visual media — NOT a small simple monochrome UI glyph)."
    )

    if output_format == "letter":
        system_prompt = (
            "You are an expert UI semantic role classifier. Classify the SINGLE element inside the "
            "RED bounding box in Image 1 (full screen) and Image 2 (zoomed crop) into EXACTLY ONE option:\n"
            f"{role_defs}\n"
            "Reply with ONLY ONE uppercase letter (A, B, C, D, E, F, or G)."
        )
        user_prompt = (
            f"Box relative to screen: center=({cx:.2f}, {cy:.2f}), w={rw:.3f}, h={rh:.3f}.\n"
            "Which single letter (A-G) best classifies the element inside the RED box?"
        )
    else:
        system_prompt = (
            "You are an expert UI semantic role classifier. Classify the SINGLE element inside the "
            "RED bounding box in Image 1 (full screen) and Image 2 (zoomed crop) into EXACTLY ONE role:\n"
            f"{role_defs}\n"
            'Output ONLY valid JSON: {"role": "<label>"}.'
        )
        user_prompt = (
            f"Box relative to screen: center=({cx:.2f}, {cy:.2f}), w={rw:.3f}, h={rh:.3f}.\n"
            'Classify the element inside the RED box. Reply ONLY with JSON: {"role": "<label>"}.'
        )
    return system_prompt, user_prompt


def build_role_prompt_texts_a3(
    box: tuple[float, float, float, float] | list[float],
    img_w: int,
    img_h: int,
    output_format: str = "letter",
) -> tuple[str, str]:
    """冻结版 A3 三类（text / interactive_control / visual_media）双图提示文本构造器。

    本提示词在全新 Rico 留出集验收前冻结并提交记录 commit 哈希，验收期间不得更改。
    """
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    cx = ((x1 + x2) * 0.5) / max(1.0, float(img_w))
    cy = ((y1 + y2) * 0.5) / max(1.0, float(img_h))
    rw = (x2 - x1) / max(1.0, float(img_w))
    rh = (y2 - y1) / max(1.0, float(img_h))

    role_defs = (
        "A. text: Non-button informational or editorial text — page/section/card/poster headings "
        "and titles, paragraphs, descriptions, list-item text, captions, dates/timestamps, prices, "
        "static form labels, or plain inline text links without a button box or action-button role.\n"
        "B. interactive_control: Interactive UI controls, text buttons, form inputs, and navigation "
        "controls — filled/outlined buttons, clickable action/CTA text buttons (e.g., OK, Cancel, "
        "Save, Skip, Next, Sign In, Log In, Buy, Submit, Allow, Close, Continue, More, clickable "
        "tab labels like FAVORITES/CURRENCIES), text input fields (including underlined Material "
        "Design inputs with placeholder/entered text and a small label above), search bars, "
        "checkboxes, radio buttons, toggle switches, sliders, dropdowns, steppers, date pickers, "
        "and navigation bars or pagination/carousel dot indicators.\n"
        "C. visual_media: Non-text graphical or visual elements — small UI icons and vector glyphs "
        "(back arrow, menu hamburger, search magnifying glass, star, heart, share, settings gear, "
        "close X, social icon — even when clickable with no text), brand logos/badges, photographs, "
        "avatars/portraits, product thumbnails, illustrations, colorful graphics/flags, banner ads, "
        "map views, and video previews."
    )

    if output_format == "letter":
        system_prompt = (
            "You are an expert UI semantic role classifier. Classify the SINGLE element strictly "
            "inside the RED bounding box in Image 1 (full screen) and Image 2 (zoomed crop) into "
            "EXACTLY ONE option:\n"
            f"{role_defs}\n"
            "Key boundary rules:\n"
            "- Any standalone icon/glyph with NO text label (even if clickable) is C. visual_media.\n"
            "- Any text entry box (even if it contains text/placeholder) or labeled action/tab button is B. interactive_control.\n"
            "- Static headings, labels, list descriptions, and plain text without button styling are A. text.\n"
            "Reply with ONLY ONE uppercase letter (A, B, or C)."
        )
        user_prompt = (
            f"Box relative to screen: center=({cx:.2f}, {cy:.2f}), w={rw:.3f}, h={rh:.3f}.\n"
            "Which single letter (A, B, or C) best classifies the element inside the RED box?"
        )
    else:
        system_prompt = (
            "You are an expert UI semantic role classifier. Classify the SINGLE element strictly "
            "inside the RED bounding box in Image 1 (full screen) and Image 2 (zoomed crop) into "
            "EXACTLY ONE role:\n"
            f"{role_defs}\n"
            'Output ONLY valid JSON: {"role": "<label>"}.'
        )
        user_prompt = (
            f"Box relative to screen: center=({cx:.2f}, {cy:.2f}), w={rw:.3f}, h={rh:.3f}.\n"
            'Classify the element inside the RED box. Reply ONLY with JSON: {"role": "<label>"}.'
        )
    return system_prompt, user_prompt


def parse_role_output_a3(raw_text: str) -> str | None:
    """确定性解析 A3 三类 VLM 输出（支持单字母 A/B/C、JSON 与标准类名）。"""
    if not raw_text:
        return None
    s = str(raw_text).strip()
    m_let = re.fullmatch(r"[\s\"'`]*([A-C])[\s\"'`.,:]*", s)
    if m_let:
        return ROLE_3_LETTER_MAP[m_let.group(1)]
    json_match = re.search(r"\{[^{}]*\}", s, flags=re.DOTALL)
    if json_match:
        try:
            obj = json.loads(json_match.group(0))
            if isinstance(obj, dict) and "role" in obj:
                val = str(obj["role"]).strip().lower()
                if val in _ROLE_3_ALIASES:
                    return _ROLE_3_ALIASES[val]
        except Exception:
            pass
    low = s.lower()
    for role in ("interactive_control", "visual_media", "text"):
        if re.search(rf"\b{re.escape(role)}\b", low):
            return role
    return None


def parse_role_output(raw_text: str) -> str | None:
    """从 VLM 原始输出中确定性解析 7 类语义角色，无法解析时返回 None。"""
    if not raw_text:
        return None
    s = str(raw_text).strip()
    # 1. 尝试直接解析 JSON 或提取 {...}
    json_match = re.search(r"\{[^{}]*\}", s, flags=re.DOTALL)
    if json_match:
        try:
            obj = json.loads(json_match.group(0))
            if isinstance(obj, dict) and "role" in obj:
                val = str(obj["role"]).strip().lower()
                if val in ROLE_SET:
                    return val
                if val in _ROLE_ALIASES:
                    return _ROLE_ALIASES[val]
        except Exception:
            pass

    # 2. 正则精确匹配 7 类标准标签（按长度降序避免子串误判）
    low = s.lower()
    for role in sorted(ROLES_7, key=len, reverse=True):
        if re.search(rf"\b{re.escape(role)}\b", low):
            return role

    # 3. 单字母兜底（如 A-G）
    m_let = re.fullmatch(r"[\s\"'`]*([A-G])[\s\"'`.,:]*", s)
    if m_let:
        return ROLE_LETTER_MAP[m_let.group(1)]

    # 4. 明确别名匹配
    cleaned = re.sub(r"[^a-z_\s]", " ", low).strip()
    if cleaned in _ROLE_ALIASES:
        return _ROLE_ALIASES[cleaned]
    return None


def estimate_ocr_font_sizes(
    elements_df: pd.DataFrame,
    screen_w: float = 1920.0,
    screen_h: float = 1200.0,
    px_per_deg: float = 39.4,
) -> pd.DataFrame:
    """对元素表中的文字元素基于 RapidOCR 文本行高度估计呈现视口字号代理指标。

    输出列：
    - `has_font_size` (bool): 是否为文字元素；
    - `font_size_raw_px` (float): 原图坐标系文字框高度 `y2 - y1`（非文字为 NaN）；
    - `font_size_screen_px` (float): 等比适配 UEyes `1920×1200` 呈现屏幕后的文字高度像素；
    - `font_size_deg` (float): 换算为视角（度，按 UEyes `39.4 px/deg`）；
    - `font_size_norm` (float): 相对原图高度占比 `(y2 - y1) / img_h`；
    - `font_size_log` (float): `log(max(font_size_screen_px, 1.0))`（供后续建模使用）。
    """
    is_text = elements_df["element_type"].astype(str).to_numpy() == "text"
    bh = np.maximum(
        0.0,
        elements_df["y2"].to_numpy(dtype=np.float64)
        - elements_df["y1"].to_numpy(dtype=np.float64),
    )
    img_w = np.maximum(1.0, elements_df["img_w"].to_numpy(dtype=np.float64))
    img_h = np.maximum(1.0, elements_df["img_h"].to_numpy(dtype=np.float64))
    scale = np.minimum(screen_w / img_w, screen_h / img_h)

    raw_px = np.where(is_text, bh, np.nan)
    screen_px = np.where(is_text, bh * scale, np.nan)
    deg = np.where(is_text, screen_px / float(px_per_deg), np.nan)
    norm_h = np.where(is_text, bh / img_h, np.nan)
    log_px = np.where(is_text, np.log(np.maximum(screen_px, 1.0)), np.nan)

    return pd.DataFrame(
        {
            "has_font_size": is_text,
            "font_size_raw_px": raw_px,
            "font_size_screen_px": screen_px,
            "font_size_deg": deg,
            "font_size_norm": norm_h,
            "font_size_log": log_px,
        },
        index=elements_df.index,
    )
