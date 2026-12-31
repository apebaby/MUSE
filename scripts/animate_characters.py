#!/usr/bin/env python3
"""Lift the five blessing figures off the paper and give them a living motion."""

from __future__ import annotations

import math

import cv2
import numpy as np

# Source-poster centers of 福, 禄, 寿, 喜, 财.
CENTERS_Y = (360.0, 780.0, 1200.0, 1600.0, 1980.0)
# Blessing holds, matched to the film timeline.
HOLDS = (
    (8.15, 10.45),
    (10.95, 13.25),
    (13.75, 16.05),
    (16.55, 18.85),
    (19.35, 21.55),
)


def _paper_lab(poster_bgr: np.ndarray) -> np.ndarray:
    h, w = poster_bgr.shape[:2]
    lab = cv2.cvtColor(poster_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    patches = [
        lab[8:40, 8:40],
        lab[8:40, w - 40 : w - 8],
        lab[h - 40 : h - 8, 8:40],
        lab[h - 40 : h - 8, w - 40 : w - 8],
    ]
    return np.mean(np.concatenate([p.reshape(-1, 3) for p in patches], axis=0), axis=0)


def build_figure_mask(poster_bgr: np.ndarray) -> np.ndarray:
    """Return a filled mask of the stacked figures, coins, and held props."""
    h, w = poster_bgr.shape[:2]
    lab = cv2.cvtColor(poster_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    dist = np.linalg.norm(lab - _paper_lab(poster_bgr), axis=2)
    hsv = cv2.cvtColor(poster_bgr, cv2.COLOR_BGR2HSV)
    sat, val = hsv[:, :, 1], hsv[:, :, 2]
    fig = ((dist > 18) & (sat > 28) & (val > 35)).astype(np.uint8) * 255

    # Keep the painting column. Calligraphy on both sides stays still.
    fig[:, :260] = 0
    fig[:, 1022:] = 0
    fig[:120, :] = 0
    fig[2260:, :] = 0

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    closed = cv2.morphologyEx(fig, cv2.MORPH_CLOSE, kernel, iterations=2)
    flooded = closed.copy()
    cv2.floodFill(flooded, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 255)
    filled = cv2.bitwise_or(closed, cv2.bitwise_not(flooded))

    count, labels, stats, cents = cv2.connectedComponentsWithStats((filled > 0).astype(np.uint8), 8)
    keep = np.zeros((h, w), np.uint8)
    for i in range(1, count):
        area = int(stats[i, cv2.CC_STAT_AREA])
        cx, cy = cents[i]
        if area > 20000:
            keep[labels == i] = 255
        elif area > 400 and cy > 1980 and 280 < cx < 1000:
            # Coins, books, and ingots at the feet of 财.
            keep[labels == i] = 255

    keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=1)
    keep[:, :250] = 0
    keep[:, 1026:] = 0
    return keep


def _feature_weight(t: float, index: int) -> float:
    start, end = HOLDS[index]
    if start <= t <= end:
        return 1.0
    if start - 0.35 <= t < start:
        u = (t - (start - 0.35)) / 0.35
        return u * u * (3 - 2 * u)
    if end < t <= end + 0.40:
        u = (end + 0.40 - t) / 0.40
        return u * u * (3 - 2 * u)
    return 0.0


def _finale_weight(t: float) -> float:
    if t < 22.3 or t > 27.0:
        return 0.0
    if t < 23.1:
        u = (t - 22.3) / 0.8
        return u * u * (3 - 2 * u)
    if t > 26.2:
        u = (27.0 - t) / 0.8
        return max(0.0, u * u * (3 - 2 * u))
    return 1.0


class CharacterAnimator:
    def __init__(self, poster_bgr: np.ndarray):
        self.src = poster_bgr
        self.h, self.w = poster_bgr.shape[:2]
        mask = build_figure_mask(poster_bgr)
        self.mask = mask
        self.feather = cv2.GaussianBlur(mask, (0, 0), 2.4).astype(np.float32) / 255.0
        self.bg = cv2.inpaint(poster_bgr, mask, 4, cv2.INPAINT_TELEA)
        self.yy, self.xx = np.mgrid[0 : self.h, 0 : self.w].astype(np.float32)
        # Motion stays rigid inside the painting. The falloff lives outside the
        # silhouette so edges and small props are not sheared.
        # Cover the larger travel so silhouettes stay rigid while they move.
        influence = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (91, 91)))
        self.influence = cv2.GaussianBlur(influence, (0, 0), 9.0).astype(np.float32) / 255.0
        self.weights = []
        for cy in CENTERS_Y:
            band = np.exp(-0.5 * ((self.yy - cy) / 210.0) ** 2).astype(np.float32)
            self.weights.append(band)

    def displacement(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        finale = _finale_weight(t)
        stack_dx = 10.0 * math.sin(t * 1.05) + finale * 6.0 * math.sin(t * 2.1)
        stack_dy = -9.0 * math.sin(t * 1.65) - finale * 14.0 * max(0.0, math.sin(t * 4.6))

        acc_dx = np.zeros((self.h, self.w), np.float32)
        acc_dy = np.zeros((self.h, self.w), np.float32)
        acc_w = np.zeros((self.h, self.w), np.float32)
        cx = 620.0
        for i, weight in enumerate(self.weights):
            phase = i * 0.92
            feature = max(_feature_weight(t, i), finale * 0.85)
            bob = (24.0 + 16.0 * feature) * math.sin(t * 2.35 + phase)
            sway = (16.0 + 10.0 * feature) * math.sin(t * 1.55 + phase)
            hop = feature * 28.0 * max(0.0, math.sin(t * 5.0 + phase * 0.25))
            # A small lean reads as a living figure, not just a sliding cutout.
            lean = (0.045 + 0.025 * feature) * math.sin(t * 1.7 + phase)
            acc_dx += weight * (stack_dx + sway - lean * (self.yy - CENTERS_Y[i]))
            acc_dy += weight * (stack_dy - bob - hop + lean * (self.xx - cx))
            acc_w += weight

        dx = np.zeros((self.h, self.w), np.float32)
        dy = np.zeros((self.h, self.w), np.float32)
        live = acc_w > 0.04
        dx[live] = acc_dx[live] / acc_w[live]
        dy[live] = acc_dy[live] / acc_w[live]

        # Props keep the owner's travel, then add a smaller swing of their own.
        scroll = np.exp(-0.5 * ((self.yy - 400.0) / 70.0) ** 2) * np.exp(
            -0.5 * ((self.xx - 560.0) / 180.0) ** 2
        )
        dy += scroll * (12.0 * math.sin(t * 3.2) * ((self.xx - 560.0) / 180.0))

        staff = np.exp(-0.5 * ((self.xx - 340.0) / 70.0) ** 2) * np.exp(
            -0.5 * ((self.yy - 1280.0) / 170.0) ** 2
        )
        dx += staff * (16.0 * math.sin(t * 2.4))

        basket = np.exp(-0.5 * ((self.xx - 900.0) / 72.0) ** 2) * np.exp(
            -0.5 * ((self.yy - 1700.0) / 90.0) ** 2
        )
        dx += basket * (14.0 * math.sin(t * 2.6 + 1.1))
        dy += basket * (8.0 * math.sin(t * 2.6 + 1.1))

        dx *= self.influence
        dy *= self.influence
        return dx, dy

    def render_bgr(self, t: float) -> np.ndarray:
        dx, dy = self.displacement(t)
        map_x = self.xx - dx
        map_y = self.yy - dy
        warped = cv2.remap(
            self.src, map_x, map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT
        )
        alpha = cv2.remap(
            self.feather, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
        )
        alpha = np.clip(alpha, 0.0, 1.0)[..., None]
        out = self.bg.astype(np.float32) * (1.0 - alpha) + warped.astype(np.float32) * alpha
        # Restore untouched paper and lettering exactly.
        lock = (self.feather < 0.01) & (alpha[..., 0] < 0.01)
        out[lock] = self.src[lock]
        return np.clip(out, 0, 255).astype(np.uint8)

    def render_rgb(self, t: float) -> np.ndarray:
        return cv2.cvtColor(self.render_bgr(t), cv2.COLOR_BGR2RGB)
