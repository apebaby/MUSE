#!/usr/bin/env python3
"""Render a cinematic 2027 New Year greeting film from the 五福临门 poster."""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from animate_characters import CharacterAnimator

ROOT = Path(__file__).resolve().parents[1]
POSTER_PATH = ROOT / "assets" / "wufu_poster.jpg"
OUT_W, OUT_H = 1080, 1920
FPS = 24
DURATION = 28.0
NFRAMES = int(round(DURATION * FPS))

# Working canvas is larger than the poster so the camera can travel and hold titles.
POSTER_H = 2880
PAD_Y = 820
PAD_X = 460
CAN_W = 0
CAN_H = 0
POSTER_W = 0
POSTER_X0 = 0
POSTER_Y0 = 0

FONT_CANDIDATES = {
    "calligraphy": [
        ROOT / "assets" / "MaShanZheng-Regular.ttf",
        Path("/tmp/nyfonts/MaShanZheng-Regular.ttf"),
    ],
    "display": [
        ROOT / "assets" / "ZCOOLXiaoWei-Regular.ttf",
        Path("/tmp/nyfonts/ZCOOLXiaoWei-Regular.ttf"),
    ],
    "serif": [
        Path("/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"),
    ],
    "serif_reg": [
        Path("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"),
    ],
}


def first_font(paths: list[Path]) -> Path:
    for p in paths:
        if p.exists():
            return p
    raise FileNotFoundError(paths)


def load_font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    path = first_font(FONT_CANDIDATES[kind])
    if path.suffix == ".ttc":
        return ImageFont.truetype(str(path), size=size, index=2)  # SC
    return ImageFont.truetype(str(path), size=size)


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def smootherstep(t: float) -> float:
    t = clamp(t, 0.0, 1.0)
    return t * t * t * (t * (t * 6 - 15) + 10)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def sample_paper(poster: np.ndarray) -> tuple[int, int, int]:
    h, w = poster.shape[:2]
    patches = [
        poster[8:40, 8:40],
        poster[8:40, w - 40 : w - 8],
        poster[h - 40 : h - 8, 8:40],
        poster[h - 40 : h - 8, w - 40 : w - 8],
    ]
    mean = np.mean(np.concatenate([p.reshape(-1, 3) for p in patches], axis=0), axis=0)
    return tuple(int(x) for x in mean)


def make_paper_canvas(paper_rgb: tuple[int, int, int], w: int, h: int) -> np.ndarray:
    rng = np.random.default_rng(11)
    base = np.zeros((h, w, 3), dtype=np.float32)
    base[..., 0] = paper_rgb[0]
    base[..., 1] = paper_rgb[1]
    base[..., 2] = paper_rgb[2]
    noise = rng.normal(0, 3.2, (h, w, 1)).astype(np.float32)
    grain = rng.normal(0, 1.4, (h, w, 3)).astype(np.float32)
    canvas = np.clip(base + noise + grain, 0, 255).astype(np.uint8)
    return canvas


def build_canvas(poster_bgr: np.ndarray):
    global CAN_W, CAN_H, POSTER_W, POSTER_X0, POSTER_Y0
    poster_rgb = cv2.cvtColor(poster_bgr, cv2.COLOR_BGR2RGB)
    paper = sample_paper(poster_rgb)
    scale = POSTER_H / poster_rgb.shape[0]
    new_w = int(round(poster_rgb.shape[1] * scale))
    new_h = POSTER_H
    fitted = cv2.resize(poster_rgb, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
    CAN_W = new_w + PAD_X * 2
    CAN_H = new_h + PAD_Y * 2
    POSTER_W = new_w
    POSTER_X0 = PAD_X
    POSTER_Y0 = PAD_Y
    canvas = make_paper_canvas(paper, CAN_W, CAN_H)
    canvas[POSTER_Y0 : POSTER_Y0 + new_h, POSTER_X0 : POSTER_X0 + new_w] = fitted
    return canvas, paper, POSTER_X0, new_w


def poster_cy(poster_y_norm: float) -> float:
    return (POSTER_Y0 + poster_y_norm * POSTER_H) / CAN_H


def full_zoom() -> float:
    # Frame the poster with a slim paper margin for titles.
    return CAN_H / (POSTER_H + 220)


def vignette_mask(h: int, w: int) -> np.ndarray:
    y = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
    x = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
    r = np.sqrt((x * 0.92) ** 2 + (y * 0.78) ** 2)
    vig = np.clip(1.0 - 0.38 * np.clip(r - 0.25, 0, 1) ** 1.35, 0.55, 1.0)
    return vig[..., None]


class Particles:
    def __init__(self, n: int = 90, seed: int = 2027):
        rng = np.random.default_rng(seed)
        self.n = n
        self.x = rng.uniform(0, OUT_W, n)
        self.y = rng.uniform(0, OUT_H, n)
        self.r = rng.uniform(1.4, 4.2, n)
        self.spd = rng.uniform(12, 38, n)
        self.phase = rng.uniform(0, math.tau, n)
        self.amp = rng.uniform(6, 22, n)
        self.alpha = rng.uniform(0.28, 0.86, n)
        self.bokeh_n = 16
        self.bx = rng.uniform(0, OUT_W, self.bokeh_n)
        self.by = rng.uniform(0, OUT_H, self.bokeh_n)
        self.br = rng.uniform(10, 28, self.bokeh_n)
        self.bspd = rng.uniform(6, 16, self.bokeh_n)
        self.balpha = rng.uniform(0.04, 0.12, self.bokeh_n)

    def draw(self, frame: np.ndarray, t: float, burst: float) -> None:
        gold = np.array([255, 214, 120], dtype=np.float32)
        warm = np.array([255, 236, 190], dtype=np.float32)
        frame_f = frame.astype(np.float32)
        for i in range(self.bokeh_n):
            x = int((self.bx[i] + 8 * math.sin(t * 0.35 + i)) % OUT_W)
            y = int((self.by[i] - self.bspd[i] * t) % OUT_H)
            rr = int(self.br[i] * (1.0 + 0.45 * burst))
            a = float(self.balpha[i] * (0.65 + 0.9 * burst))
            self._blend_circle(frame_f, x, y, rr, warm, a)
        for i in range(self.n):
            x = (self.x[i] + self.amp[i] * math.sin(t * 0.9 + self.phase[i])) % OUT_W
            y = (self.y[i] - self.spd[i] * t * (1.0 + 1.4 * burst)) % OUT_H
            twinkle = 0.55 + 0.45 * math.sin(t * 3.2 + self.phase[i])
            a = float(self.alpha[i] * twinkle * (0.75 + 0.9 * burst))
            rr = max(1, int(self.r[i] * (1.0 + 0.6 * burst)))
            self._blend_circle(frame_f, int(x), int(y), rr, gold, a)
            if burst > 0.15 and i % 5 == 0:
                self._blend_circle(frame_f, int(x), int(y), rr + 2, warm, a * 0.25)
        np.clip(frame_f, 0, 255, out=frame_f)
        frame[:] = frame_f.astype(np.uint8)

    @staticmethod
    def _blend_circle(frame_f: np.ndarray, x: int, y: int, r: int, color: np.ndarray, alpha: float) -> None:
        if r <= 0 or alpha <= 0:
            return
        h, w = frame_f.shape[:2]
        x0, x1 = max(0, x - r - 1), min(w, x + r + 2)
        y0, y1 = max(0, y - r - 1), min(h, y + r + 2)
        if x0 >= x1 or y0 >= y1:
            return
        yy, xx = np.ogrid[y0:y1, x0:x1]
        dist = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)
        falloff = np.clip(1.0 - dist / (r + 0.6), 0, 1) ** 1.6
        a = (falloff * alpha)[..., None]
        roi = frame_f[y0:y1, x0:x1]
        roi[:] = roi * (1 - a) + color * a


def text_layer(
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int, int],
    glow: tuple[int, int, int, int] | None = None,
    glow_radius: int = 10,
    stroke: int = 0,
    stroke_fill: tuple[int, int, int, int] | None = None,
) -> Image.Image:
    dummy = Image.new("RGBA", (8, 8))
    draw = ImageDraw.Draw(dummy)
    bbox = draw.textbbox((0, 0), text, font=font, stroke_width=stroke)
    pad = glow_radius * 3 + 8
    w = bbox[2] - bbox[0] + pad * 2
    h = bbox[3] - bbox[1] + pad * 2
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    origin = (pad - bbox[0], pad - bbox[1])
    if glow is not None:
        glow_img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow_img)
        gd.text(origin, text, font=font, fill=glow, stroke_width=stroke + 1, stroke_fill=glow)
        glow_img = glow_img.filter(ImageFilter.GaussianBlur(glow_radius))
        layer = Image.alpha_composite(layer, glow_img)
        d = ImageDraw.Draw(layer)
    d.text(origin, text, font=font, fill=fill, stroke_width=stroke, stroke_fill=stroke_fill)
    return layer


def paste_center(base: Image.Image, layer: Image.Image, cx: int, cy: int, alpha: float) -> None:
    if alpha <= 0.01:
        return
    if alpha < 0.999:
        a = layer.split()[-1].point(lambda p: int(p * alpha))
        layer = layer.copy()
        layer.putalpha(a)
    x = int(cx - layer.width / 2)
    y = int(cy - layer.height / 2)
    base.alpha_composite(layer, (x, y))


def ornament_line(draw: ImageDraw.ImageDraw, cx: int, y: int, half: int, alpha: int) -> None:
    color = (232, 196, 112, alpha)
    draw.line((cx - half, y, cx - 18, y), fill=color, width=2)
    draw.line((cx + 18, y, cx + half, y), fill=color, width=2)
    draw.polygon([(cx, y - 6), (cx + 6, y), (cx, y + 6), (cx - 6, y)], fill=color)


# Camera keyframes filled after the canvas is built.
KEYS: list[tuple[float, float, float]] = []


def cy_from_y0(zoom: float, y0: float) -> float:
    win_h = CAN_H / zoom
    y0 = clamp(y0, 0, CAN_H - win_h)
    return (y0 + win_h / 2) / CAN_H


def build_keys() -> None:
    """Stay wide enough to keep the whole painting and its paper margins.

    A tight vertical crop cannot isolate one blessing without cutting the
    right-hand calligraphy, so the journey is a slow drift plus a spotlight.
    """
    global KEYS
    z_full = full_zoom()
    z_tour = z_full * 1.045
    KEYS = [
        (0.00, z_full * 1.02, 0.50),
        (5.00, z_full * 1.01, 0.50),
        (7.30, z_full, 0.50),
        (8.40, z_tour, 0.492),
        (10.40, z_tour, 0.492),
        (13.20, z_tour, 0.500),
        (16.00, z_tour, 0.508),
        (18.80, z_tour, 0.514),
        (21.40, z_tour, 0.508),
        (23.20, z_full * 0.985, 0.50),
        (28.00, z_full, 0.50),
    ]


def camera_at(t: float) -> tuple[float, float]:
    if t <= KEYS[0][0]:
        return KEYS[0][1], KEYS[0][2]
    for i in range(len(KEYS) - 1):
        t0, z0, c0 = KEYS[i]
        t1, z1, c1 = KEYS[i + 1]
        if t0 <= t <= t1:
            u = smootherstep((t - t0) / max(1e-6, t1 - t0))
            return lerp(z0, z1, u), lerp(c0, c1, u)
    return KEYS[-1][1], KEYS[-1][2]


def camera_rect(zoom: float, cy_norm: float) -> tuple[float, float, float, float]:
    win_w = CAN_W / zoom
    win_h = CAN_H / zoom
    cx = CAN_W * 0.5
    cy = CAN_H * cy_norm
    x0 = clamp(cx - win_w / 2, 0, CAN_W - win_w)
    y0 = clamp(cy - win_h / 2, 0, CAN_H - win_h)
    return x0, y0, win_w, win_h


def crop_camera(canvas: np.ndarray, zoom: float, cy_norm: float) -> np.ndarray:
    x0, y0, win_w, win_h = camera_rect(zoom, cy_norm)
    xa, ya = int(math.floor(x0)), int(math.floor(y0))
    xb, yb = int(math.ceil(x0 + win_w)), int(math.ceil(y0 + win_h))
    patch = canvas[ya:yb, xa:xb]
    frame = cv2.resize(patch, (OUT_W, OUT_H), interpolation=cv2.INTER_LANCZOS4)
    return frame


# Original poster y of each blessing, used to place the traveling spotlight.
BLESS_POSTER_Y = (360.0, 780.0, 1200.0, 1600.0, 1980.0)
POSTER_SRC_H = 2491.0


def blessing_focus(t: float) -> tuple[float, float]:
    """Return spotlight strength and original-poster y of the current focus."""
    if t < 7.55 or t > 22.35:
        return 0.0, BLESS_POSTER_Y[0]
    if t < 8.15:
        strength = smootherstep((t - 7.55) / 0.60)
    elif t > 21.55:
        strength = 1.0 - smootherstep((t - 21.55) / 0.80)
    else:
        strength = 1.0

    # Hold on each blessing, then ease to the next.
    holds = [
        (8.15, 10.45, 0),
        (10.95, 13.25, 1),
        (13.75, 16.05, 2),
        (16.55, 18.85, 3),
        (19.35, 21.55, 4),
    ]
    if t <= holds[0][0]:
        return strength, BLESS_POSTER_Y[0]
    for i, (start, end, idx) in enumerate(holds):
        if start <= t <= end:
            return strength, BLESS_POSTER_Y[idx]
        if i + 1 < len(holds) and end < t < holds[i + 1][0]:
            u = smootherstep((t - end) / (holds[i + 1][0] - end))
            y = lerp(BLESS_POSTER_Y[idx], BLESS_POSTER_Y[idx + 1], u)
            return strength, y
    return strength, BLESS_POSTER_Y[-1]


def poster_y_to_frame(poster_y: float, zoom: float, cy_norm: float) -> float:
    _x0, y0, _win_w, win_h = camera_rect(zoom, cy_norm)
    canvas_y = POSTER_Y0 + poster_y * (POSTER_H / POSTER_SRC_H)
    return (canvas_y - y0) / win_h * OUT_H


def apply_spotlight(frame: np.ndarray, focus_y: float, strength: float) -> np.ndarray:
    if strength <= 0.01:
        return frame
    h, w = frame.shape[:2]
    yy = np.arange(h, dtype=np.float32)[:, None]
    xx = np.arange(w, dtype=np.float32)[None, :]
    dy = (yy - focus_y) / 360.0
    dx = (xx - w * 0.48) / 620.0
    radius = np.sqrt(dx * dx + dy * dy)
    focus = np.clip(1.0 - radius, 0.0, 1.0)
    focus = focus * focus * (3.0 - 2.0 * focus)
    shade = 1.0 - strength * 0.46 * (1.0 - focus)
    out = frame.astype(np.float32) * shade[..., None]
    warm = np.array([1.00, 0.82, 0.48], dtype=np.float32)
    out += (focus * strength * 14.0)[..., None] * warm
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_grade(frame: np.ndarray, warmth: float = 1.0) -> np.ndarray:
    f = frame.astype(np.float32)
    # gentle contrast and warm lift
    f = (f - 127.5) * 1.06 + 127.5
    f[..., 0] *= 1.015 * warmth
    f[..., 1] *= 1.005
    f[..., 2] *= 0.975
    return np.clip(f, 0, 255).astype(np.uint8)


def add_grain(frame: np.ndarray, rng: np.random.Generator, amount: float = 5.5) -> np.ndarray:
    noise = rng.normal(0, amount, frame.shape[:2]).astype(np.float32)
    f = frame.astype(np.float32)
    f += noise[..., None]
    return np.clip(f, 0, 255).astype(np.uint8)


def light_sweep(frame: np.ndarray, t: float, start: float, end: float) -> np.ndarray:
    if t < start or t > end:
        return frame
    u = (t - start) / (end - start)
    h, w = frame.shape[:2]
    xs = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    ys = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    pos = -0.18 + 1.36 * u
    band = np.exp(-((xs + 0.16 * ys - pos) ** 2) / 0.0032)
    peak = 26.0 if start < 6.0 else 16.0
    strength = peak * math.sin(math.pi * u)
    gold = np.array([1.00, 0.84, 0.48], dtype=np.float32)
    f = frame.astype(np.float32) + (band * strength)[..., None] * gold
    return np.clip(f, 0, 255).astype(np.uint8)


def fade_alpha(t: float, a: float, b: float, fade: float = 0.35) -> float:
    if t < a or t > b:
        return 0.0
    if t < a + fade:
        return smootherstep((t - a) / fade)
    if t > b - fade:
        return smootherstep((b - t) / fade)
    return 1.0


def title_opacity_open(t: float) -> float:
    # dark title plate during opening
    if t < 5.15:
        return 1.0
    if t < 6.35:
        return 1.0 - smootherstep((t - 5.15) / 1.20)
    return 0.0


def ending_plate(t: float) -> float:
    if t < 22.9:
        return 0.0
    if t < 23.7:
        return smootherstep((t - 22.9) / 0.8) * 0.55
    return 0.55


BLESSINGS = [
    (8.15, 10.45, "福星高照", "岁朝纳福"),
    (10.95, 13.25, "禄运亨通", "加官进禄"),
    (13.75, 16.05, "寿比南山", "松鹤延年"),
    (16.55, 18.85, "喜气盈门", "花开并蒂"),
    (19.35, 21.55, "财源广进", "金玉满堂"),
]


class TitleCache:
    def __init__(self) -> None:
        self.calli_xl = load_font("calligraphy", 168)
        self.calli_lg = load_font("calligraphy", 132)
        self.calli_md = load_font("calligraphy", 96)
        self.display_md = load_font("display", 54)
        self.display_sm = load_font("display", 40)
        self.serif_sm = load_font("serif_reg", 32)
        self.serif_xs = load_font("serif_reg", 26)
        self.year = load_font("display", 78)

        gold = (255, 226, 150, 255)
        cream = (255, 244, 220, 255)
        glow = (255, 186, 70, 180)
        self.kua_nian = text_layer("跨年", self.calli_xl, gold, glow, 16)
        self.gong_he = text_layer("恭贺元旦", self.calli_lg, gold, glow, 14)
        self.year_2027 = text_layer("2027", self.year, cream, glow, 10)
        self.yuan_dan = text_layer("元旦快乐", self.calli_lg, gold, glow, 14)
        self.wu_fu = text_layer("五福临门", self.calli_md, gold, glow, 12)
        self.wan_shi = text_layer("万事亨通   2027", self.serif_sm, cream, (180, 120, 40, 120), 6)
        self.bless = {}
        for _, _, main, sub in BLESSINGS:
            self.bless[main] = (
                text_layer(main, self.calli_md, gold, glow, 12),
                text_layer(sub, self.serif_xs, (255, 236, 200, 230), None, 0),
            )


def draw_titles(frame_rgb: np.ndarray, t: float, cache: TitleCache) -> np.ndarray:
    img = Image.fromarray(frame_rgb).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    open_a = title_opacity_open(t)
    if open_a > 0:
        # cinematic dark plate
        plate = Image.new("RGBA", img.size, (18, 10, 6, int(168 * open_a)))
        overlay = Image.alpha_composite(overlay, plate)
        draw = ImageDraw.Draw(overlay)
        a1 = fade_alpha(t, 0.55, 3.15, 0.40) * open_a
        a2 = fade_alpha(t, 3.05, 5.35, 0.35) * open_a
        if a1 > 0:
            paste_center(overlay, cache.kua_nian, OUT_W // 2, int(OUT_H * 0.42), a1)
            ornament_line(draw, OUT_W // 2, int(OUT_H * 0.50), 160, int(200 * a1))
            sub = text_layer("辞旧迎新", cache.display_sm, (255, 236, 200, 230), None, 0)
            paste_center(overlay, sub, OUT_W // 2, int(OUT_H * 0.545), a1)
        if a2 > 0:
            paste_center(overlay, cache.gong_he, OUT_W // 2, int(OUT_H * 0.40), a2)
            ornament_line(draw, OUT_W // 2, int(OUT_H * 0.475), 190, int(200 * a2))
            paste_center(overlay, cache.year_2027, OUT_W // 2, int(OUT_H * 0.545), a2)

    # blessing lower thirds
    for start, end, main, sub in BLESSINGS:
        a = fade_alpha(t, start, end, 0.32)
        if a <= 0:
            continue
        # bottom gradient
        grad = Image.new("RGBA", img.size, (0, 0, 0, 0))
        gd = ImageDraw.Draw(grad)
        for i in range(360):
            aa = int(188 * a * (i / 359) ** 1.05)
            y = OUT_H - 360 + i
            gd.line((0, y, OUT_W, y), fill=(16, 8, 4, aa))
        overlay = Image.alpha_composite(overlay, grad)
        main_layer, sub_layer = cache.bless[main]
        paste_center(overlay, main_layer, OUT_W // 2, OUT_H - 148, a)
        paste_center(overlay, sub_layer, OUT_W // 2, OUT_H - 72, a)

    # finale
    end_a = fade_alpha(t, 23.15, 27.55, 0.40)
    if end_a > 0:
        plate_a = ending_plate(t)
        if plate_a > 0:
            # top and bottom cinematic bars
            bar = Image.new("RGBA", img.size, (0, 0, 0, 0))
            bd = ImageDraw.Draw(bar)
            for i in range(360):
                aa = int(170 * plate_a * (1 - i / 359) ** 1.05)
                bd.line((0, i, OUT_W, i), fill=(14, 8, 4, aa))
                bd.line((0, OUT_H - 1 - i, OUT_W, OUT_H - 1 - i), fill=(14, 8, 4, aa))
            overlay = Image.alpha_composite(overlay, bar)
        paste_center(overlay, cache.yuan_dan, OUT_W // 2, 118, end_a)
        paste_center(overlay, cache.wu_fu, OUT_W // 2, OUT_H - 168, end_a)
        paste_center(overlay, cache.wan_shi, OUT_W // 2, OUT_H - 88, end_a)

    # global fade in/out
    if t < 0.55:
        fa = 1.0 - smootherstep(t / 0.55)
        overlay = Image.alpha_composite(overlay, Image.new("RGBA", img.size, (0, 0, 0, int(255 * fa))))
    if t > 27.15:
        fa = smootherstep((t - 27.15) / 0.85)
        overlay = Image.alpha_composite(overlay, Image.new("RGBA", img.size, (0, 0, 0, int(255 * fa))))

    out = Image.alpha_composite(img, overlay).convert("RGB")
    return np.array(out)


def paste_animated_poster(canvas: np.ndarray, animator: CharacterAnimator, t: float) -> None:
    poster_rgb = animator.render_rgb(t)
    fitted = cv2.resize(poster_rgb, (POSTER_W, POSTER_H), interpolation=cv2.INTER_LANCZOS4)
    canvas[POSTER_Y0 : POSTER_Y0 + POSTER_H, POSTER_X0 : POSTER_X0 + POSTER_W] = fitted


def render_frame(
    canvas: np.ndarray,
    t: float,
    particles: Particles,
    vig: np.ndarray,
    cache: TitleCache,
    rng: np.random.Generator,
    animator: CharacterAnimator,
) -> np.ndarray:
    paste_animated_poster(canvas, animator, t)
    zoom, cy = camera_at(t)
    # opening: keep poster slightly soft and dim until reveal
    frame = crop_camera(canvas, zoom, cy)
    if t < 6.2:
        blur_amt = 1.0 - smootherstep(clamp((t - 4.9) / 1.3, 0, 1))
        if blur_amt > 0.02:
            k = int(1 + 16 * blur_amt)
            if k % 2 == 0:
                k += 1
            frame = cv2.GaussianBlur(frame, (k, k), 0)
        dim = 0.42 + 0.58 * smootherstep(clamp((t - 4.85) / 1.35, 0, 1))
        frame = np.clip(frame.astype(np.float32) * dim, 0, 255).astype(np.uint8)

    frame = apply_grade(frame)
    frame = light_sweep(frame, t, 5.05, 7.15)
    for beat in (8.15, 10.95, 13.75, 16.55, 19.35):
        frame = light_sweep(frame, t, beat, beat + 0.95)
    spot_a, spot_py = blessing_focus(t)
    if spot_a > 0.01:
        frame = apply_spotlight(frame, poster_y_to_frame(spot_py, zoom, cy), spot_a)

    burst = 0.0
    if 21.6 <= t <= 24.2:
        burst = math.sin(math.pi * clamp((t - 21.6) / 2.6, 0, 1))
    particles.draw(frame, t, burst)

    f = frame.astype(np.float32) * vig
    frame = np.clip(f, 0, 255).astype(np.uint8)
    frame = add_grain(frame, rng, 3.4)
    frame = draw_titles(frame, t, cache)
    return frame


def encode(frames_iter, audio_path: Path, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{OUT_W}x{OUT_H}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-i",
        str(audio_path),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "21",
        "-preset",
        "medium",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    # Drain ffmpeg stderr to a file. A pipe that is only read after encoding
    # fills up and deadlocks the frame writer.
    err_path = out_path.with_suffix(out_path.suffix + ".ffmpeg.log")
    with err_path.open("w", encoding="utf-8") as err_file:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=err_file)
        assert proc.stdin is not None
        try:
            for i, frame in enumerate(frames_iter):
                proc.stdin.write(frame.tobytes())
                if i % 48 == 0:
                    print(f"encoded frame {i}/{NFRAMES}", flush=True)
        finally:
            proc.stdin.close()
            code = proc.wait()
    stderr = err_path.read_text(encoding="utf-8", errors="ignore")
    err_path.unlink(missing_ok=True)
    if code != 0:
        raise RuntimeError(stderr[-2000:])
    print(f"wrote {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--audio", type=Path, default=Path("/tmp/nywork/score.wav"))
    parser.add_argument("--out", type=Path, default=ROOT / "output" / "yuandan_2027_wufu.mp4")
    parser.add_argument("--preview-dir", type=Path, default=Path("/tmp/nywork/previews"))
    args = parser.parse_args()

    poster_bgr = cv2.imread(str(POSTER_PATH), cv2.IMREAD_COLOR)
    if poster_bgr is None:
        raise SystemExit(f"missing poster: {POSTER_PATH}")
    canvas, paper, x0, new_w = build_canvas(poster_bgr)
    animator = CharacterAnimator(poster_bgr)
    build_keys()
    print("canvas", canvas.shape, "paper", paper, "poster_x", x0, new_w, "full_zoom", full_zoom())
    print("figure mask", float((animator.mask > 0).mean()))

    particles = Particles()
    vig = vignette_mask(OUT_H, OUT_W)
    cache = TitleCache()
    rng = np.random.default_rng(99)

    if args.preview:
        args.preview_dir.mkdir(parents=True, exist_ok=True)
        times = [0.2, 1.6, 3.8, 6.0, 7.2, 9.3, 9.7, 12.1, 14.9, 17.7, 20.4, 22.6, 25.4, 27.4]
        for t in times:
            frame = render_frame(canvas, t, particles, vig, cache, rng, animator)
            path = args.preview_dir / f"t{t:04.1f}.jpg"
            Image.fromarray(frame).save(path, quality=90)
            print("preview", path)
        return

    def gen():
        for i in range(NFRAMES):
            t = i / FPS
            yield render_frame(canvas, t, particles, vig, cache, rng, animator)

    encode(gen(), args.audio, args.out)


if __name__ == "__main__":
    main()
