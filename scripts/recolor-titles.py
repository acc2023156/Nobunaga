"""
魔王信長 title and tip-banner colours (mahjong green → Nobunaga red / gold / purple).

The mahjong titles are ivory letters on a coloured "tile back" (green, blue for MEGA, red for
SUPER MEGA). This remaps hues only, so the shading, outlines and glow of the art are kept:

  BIG WIN 大奖            green → gold
  MEGA WIN 巨奖           blue  → purple (the key art's sky)
  SUPER MEGA 超级巨奖      red stays
  FREE SPINS WON          green → red
  TOTAL WIN 共赢得         green → gold
  every title's green tile back → dark red lacquer
  msg_* tip banners       yellow-green lettering → gold

Sources come from scripts/mahjong-originals/ (copied there on the first run), so it re-runs.
Run:  python scripts/recolor-titles.py
"""
from __future__ import annotations

import os
import shutil

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SKIN = os.path.join(os.path.dirname(HERE), 'public', 'assets', 'skin')
ORIG = os.path.join(HERE, 'mahjong-originals')

# OpenCV hue is 0..180. Targets: (hue, saturation scale, value scale)
GOLD = (21, 1.0, 1.08)
RED = (176, 1.15, .92)
PURPLE = (138, 1.0, .95)
LACQUER = (2, .95, .62)  # dark red tile back


def original(name: str) -> np.ndarray:
    keep = os.path.join(ORIG, f'{name}.webp')
    os.makedirs(os.path.dirname(keep), exist_ok=True)
    if not os.path.exists(keep):
        shutil.copyfile(os.path.join(SKIN, f'{name}.webp'), keep)
    return np.asarray(Image.open(keep).convert('RGBA'))


def band(h: np.ndarray, lo: float, hi: float, soft: float = 4) -> np.ndarray:
    """1 inside the hue range [lo, hi], fading out over `soft` hue steps."""
    return np.clip(np.minimum(h - lo, hi - h) / soft + 1, 0, 1)


def recolor(rgb: np.ndarray, weight: np.ndarray, target: tuple[float, float, float]) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] = target[0]
    hsv[..., 1] = np.clip(hsv[..., 1] * target[1], 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * target[2], 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
    w = weight[..., None]
    return rgb.astype(np.float32) * (1 - w) + out * w


def title(name: str, letters: tuple[float, float, float] | None, blue_letters: bool = False) -> None:
    """
    Letters: the coloured face. Tile back: the green strip under the letters (lower, darker part
    of the green). For MEGA the face is blue; for SUPER MEGA it is already red (letters=None).
    """
    a = original(name)
    rgb, alpha = a[..., :3].copy(), a[..., 3]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    sat = np.clip((s - 50) / 40, 0, 1)
    green = band(h, 40, 90) * sat
    out = rgb.astype(np.float32)
    if blue_letters:
        out = recolor(out.astype(np.uint8), band(h, 95, 135) * sat, PURPLE)
    if letters is None or blue_letters:
        # Only the tile back is green on these: lacquer it.
        out = recolor(out.astype(np.uint8), green, LACQUER)
    else:
        # Letters and tile back share the green; the back is the darker, lower band of it.
        rows = np.arange(a.shape[0], dtype=np.float32)[:, None] / a.shape[0]
        dark = np.clip((120 - v) / 40, 0, 1) * np.clip((rows - .55) / .15, 0, 1)
        out = recolor(out.astype(np.uint8), green * (1 - dark), letters)
        out = recolor(out.astype(np.uint8), green * dark, LACQUER)
    # Yellow-green glow and rim → gold.
    glow = band(h, 28, 40, 3) * np.clip((s - 40) / 40, 0, 1)
    out = recolor(out.astype(np.uint8), glow, GOLD)
    save(np.dstack([np.clip(out, 0, 255).astype(np.uint8), alpha]), name)


def banner(name: str, current: bool = False) -> None:
    """
    Tip banners: light yellow-green lettering → gold; red plaque and icons untouched.
    current: recolour the file as it is now (msg_scatter / msg_gold already carry the mask and
    crest icons from make-feature-art.py; gold is outside the remapped hues, so re-runs are safe).
    """
    a = np.asarray(Image.open(os.path.join(SKIN, f'{name}.webp')).convert('RGBA')) if current else original(name)
    rgb, alpha = a[..., :3].copy(), a[..., 3]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    weight = band(hsv[..., 0], 26, 90) * np.clip((hsv[..., 1] - 35) / 40, 0, 1)
    out = recolor(rgb, weight, GOLD)
    save(np.dstack([np.clip(out, 0, 255).astype(np.uint8), alpha]), name)


def save(rgba: np.ndarray, name: str) -> None:
    img = Image.fromarray(rgba, 'RGBA')
    img.save(os.path.join(SKIN, f'{name}.webp'), quality=92, method=6)
    img.save(os.path.join(SKIN, f'{name}.png'), optimize=True)


def main() -> None:
    for folder in ('', 'zh/'):
        title(f'{folder}title_big_win', GOLD)
        title(f'{folder}title_mega_win', None, blue_letters=True)
        title(f'{folder}title_super_mega_win', None)
        title(f'{folder}title_free_won', RED)
        title(f'{folder}title_total_win', GOLD)
        for msg in ('msg_ways', 'msg_x5', 'msg_free_x10'):
            banner(f'{folder}{msg}')
        for msg in ('msg_scatter', 'msg_gold'):
            banner(f'{folder}{msg}', current=True)
    print('titles recoloured in', SKIN)


if __name__ == '__main__':
    main()
